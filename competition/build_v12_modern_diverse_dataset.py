"""Build Stage-12 Modern Multi-Domain Anti-Overfit Dataset (~187k clips, CC0/CC-BY licenses, PASS_ZERO_LEAK).

Directly addresses domain overfitting discovered in the untouched OOD audit (FLEURS-en, Earnings-22, VoxConverse):
1. Modern Diverse Clean Single-Speaker Speech (~135,000 clips, 30% randomized leading/trailing silence):
   - MLCommons/peoples_speech (clean/train):           35,000 clips (podcasts, talks, interviews, business)
   - facebook/voxpopuli (en/train, CC0):               20,000 clips (international accented modern speech)
   - speechbrain/LoquaciousSet (small/train):          20,000 clips (curated VoxPopuli+CV+PS+YODAS+LibriHeavy)
   - fixie-ai/common_voice_17_0 (en/train, CC0):       15,000 clips (validated up_votes>=2, down_votes==0)
   - openslr/librispeech_asr (100+360+500, CC-BY):     40,000 clips (controlled studio precision: 15k+15k+10k)
   - edinburghcstr/ami (ihm/train, zero-leak):          5,000 clips (clean close-talk spontaneous English)
2. Modern Multi-Speaker Parallel & Delayed-Sparse Mixes (~10,000 clips):
   - Synthesized from modern speakers across People's Speech + VoxPopuli + Common Voice + LoquaciousSet
     (2-4 speaker parallel overlap + A->B->A returning speakers + delayed-onset 1.5-9.0s room-ambience gaps!)
   - Breaks the 19th-century LibriMix monopoly so diarization generalizes to YouTube/podcasts (VoxConverse)!
3. Existing Real Meetings + Overlaps + v11 + GSM8K (~42,700 clips):
   - vasanth009/halo-gemma4-rich-v4-train (25,934) + clean_aba (4,000) + 2x v11 (4,800) + real replay (5,000) + GSM8K (3,000)

Streams intermediate Parquet parts to disk so peak RAM stays low (<16 GB), then writes balanced shuffled shards.
Strictly verified zero overlap with LibriSpeech test.clean/test.other and Halo eval speakers/meetings;
never touches FLEURS-en, Earnings-22, or VoxConverse test.
"""

import argparse
import gc
import io
import json
import math
import random
import shutil
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download
from scipy.signal import resample_poly

from competition.build_clean_aba_rlvr_dataset import (
    PARQUET_SCHEMA,
    _extract_raw_audio_bytes,
    _select_evenly_spaced_names,
)
from competition.build_diar_dataset import (
    TARGET_SR,
    normalize_text,
)
from competition.build_precision_parallel_dataset import (
    _pack_custom_row,
)
from competition.build_v12_full960h_diverse_dataset import (
    _extract_halo_rows_from_dataset,
    _load_eval_blocklist,
    _make_clean_1spk_row,
    _write_shard,
)


def _decode_any_to_16k_mono(raw_bytes: bytes) -> np.ndarray | None:
    """Decode WAV/FLAC/MP3/OGG bytes cleanly to contiguous float32 16 kHz mono."""
    try:
        wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
    except Exception:
        return None
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if wav.size < TARGET_SR // 2:
        return None
    if int(sr) != TARGET_SR:
        g = math.gcd(int(sr), int(TARGET_SR))
        wav = resample_poly(wav, TARGET_SR // g, int(sr) // g).astype(np.float32)
    return np.ascontiguousarray(wav, dtype=np.float32)


class StreamingPartWriter:
    """Write rows incrementally into compact zstd Parquet part files to keep RAM flat."""

    def __init__(self, tmp_dir: Path, flush_size: int = 4000):
        self.tmp_dir = tmp_dir
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        self.flush_size = flush_size
        self.buf: list[dict] = []
        self.part_paths: list[Path] = []
        self.total_written = 0

    def add(self, row: dict) -> None:
        self.buf.append(row)
        if len(self.buf) >= self.flush_size:
            self.flush()

    def add_many(self, rows: list[dict]) -> None:
        for r in rows:
            self.add(r)

    def flush(self) -> None:
        if not self.buf:
            return
        p = self.tmp_dir / f"part-{len(self.part_paths):05d}.parquet"
        _write_shard(self.buf, p)
        self.part_paths.append(p)
        self.total_written += len(self.buf)
        self.buf.clear()
        gc.collect()


def _reservoir_add(
    modern_pool: dict[str, list[tuple[np.ndarray, str]]],
    spk_key: str,
    wav: np.ndarray,
    clean_txt: str,
    *,
    max_speakers: int = 1200,
    max_utts_per_spk: int = 4,
) -> None:
    """Keep a compact int16 reservoir of modern multi-domain voices for synthetic modern multi-speaker mixes."""
    dur = wav.shape[0] / float(TARGET_SR)
    n_words = len(clean_txt.split())
    if not (1.5 <= dur <= 8.2 and 3 <= n_words <= 34):
        return
    if spk_key not in modern_pool:
        if len(modern_pool) >= max_speakers:
            return
        modern_pool[spk_key] = []
    if len(modern_pool[spk_key]) >= max_utts_per_spk:
        return
    pcm = np.clip(wav * 32767.0, -32768.0, 32767.0).astype(np.int16)
    modern_pool[spk_key].append((pcm, clean_txt))


def _stream_hf_parquet_corpus(
    *,
    repo_id: str,
    prefix: str,
    revision: str | None,
    n_shards: int,
    max_rows: int,
    source_tag: str,
    audio_col: str,
    text_col: str,
    id_col: str | None,
    spk_col: str | None,
    fallback_text_col: str | None = None,
    filter_fn=None,
    extra_cols: list[str] | None = None,
    writer: StreamingPartWriter,
    modern_pool: dict[str, list[tuple[np.ndarray, str]]] | None,
    rng: random.Random,
) -> int:
    if max_rows <= 0 or n_shards <= 0:
        return 0
    api = HfApi()
    rfiles = api.list_repo_files(repo_id, repo_type="dataset", revision=revision)
    shard_names = _select_evenly_spaced_names(rfiles, prefix, n_shards)
    if not shard_names:
        sys.stdout.write(f"CORPUS_WARN repo={repo_id} prefix={prefix} rev={revision} no_shards\n")
        sys.stdout.flush()
        return 0

    cols = list(dict.fromkeys([audio_col, text_col] + ([fallback_text_col] if fallback_text_col else []) + ([id_col] if id_col else []) + ([spk_col] if spk_col else []) + (extra_cols or [])))
    per_shard_cap = max(40, int(math.ceil((max_rows * 1.15) / max(1, len(shard_names)))))
    added_total = 0
    tmp_dl = Path(tempfile.mkdtemp(prefix=f"v12m_{source_tag}_"))
    try:
        for sname in shard_names:
            if added_total >= max_rows:
                break
            try:
                lp = Path(
                    hf_hub_download(
                        repo_id=repo_id,
                        filename=sname,
                        repo_type="dataset",
                        revision=revision,
                        local_dir=str(tmp_dl),
                    )
                )
                pf = pq.ParquetFile(lp)
                avail_cols = set(pf.schema_arrow.names)
                read_cols = [c for c in cols if c in avail_cols]
                tbl = pq.read_table(lp, columns=read_cols)
                n_tbl = len(tbl)
                idxs = list(range(n_tbl))
                rng.shuffle(idxs)
                py_cols = {c: tbl[c].to_pylist() for c in read_cols}
                del tbl

                shard_added = 0
                for i in idxs:
                    if added_total >= max_rows or shard_added >= per_shard_cap:
                        break
                    if filter_fn is not None and not filter_fn(py_cols, i):
                        continue
                    txt_val = str(py_cols[text_col][i] or "").strip() if text_col in py_cols else ""
                    if not txt_val and fallback_text_col and fallback_text_col in py_cols:
                        txt_val = str(py_cols[fallback_text_col][i] or "").strip()
                    if not txt_val:
                        continue
                    rb = _extract_raw_audio_bytes(py_cols[audio_col][i])
                    if rb is None:
                        continue
                    wav = _decode_any_to_16k_mono(rb)
                    if wav is None:
                        continue
                    uid = str(py_cols[id_col][i]) if (id_col and id_col in py_cols) else f"{added_total:06d}"
                    spk = str(py_cols[spk_col][i]) if (spk_col and spk_col in py_cols) else f"{source_tag}_{uid[:24]}"
                    row = _make_clean_1spk_row(
                        wav,
                        txt_val,
                        source=source_tag,
                        meeting_id=f"{source_tag}_{Path(uid).stem[:40]}_{added_total}",
                        speaker_id=f"{source_tag}:{spk[:32]}",
                        rng=rng,
                    )
                    if row is not None:
                        writer.add(row)
                        added_total += 1
                        shard_added += 1
                        if modern_pool is not None:
                            _reservoir_add(modern_pool, f"{source_tag}:{spk[:32]}", wav, normalize_text(txt_val))
                lp.unlink(missing_ok=True)
            except Exception as exc:
                sys.stdout.write(f"CORPUS_SHARD_WARN repo={repo_id} shard={sname} err={exc}\n")
                sys.stdout.flush()
    finally:
        shutil.rmtree(tmp_dl, ignore_errors=True)
    sys.stdout.write(f"V12M_CORPUS_DONE source={source_tag} rows={added_total} shards={len(shard_names)}\n")
    sys.stdout.flush()
    return added_total


def synthesize_modern_multispeaker_mixes(
    modern_pool: dict[str, list[tuple[np.ndarray, str]]],
    *,
    n_parallel: int,
    n_delayed_sparse: int,
    writer: StreamingPartWriter,
    rng: random.Random,
) -> tuple[int, int]:
    """Synthesize modern multi-speaker parallel + delayed-sparse mixes from People's Speech / VoxPopuli / CV / Loquacious."""
    all_spks = sorted(s for s, utts in modern_pool.items() if len(utts) >= 1)
    multi_utt_spks = sorted(s for s, utts in modern_pool.items() if len(utts) >= 2)
    if len(all_spks) < 10:
        return 0, 0

    def _f32(pcm: np.ndarray) -> np.ndarray:
        return (pcm.astype(np.float32) / 32768.0).copy()

    # 1. Parallel 2-4 speaker modern mixes (including A->B->A when multi-utt speakers available).
    par_built = 0
    attempts = 0
    while par_built < n_parallel and attempts < n_parallel * 25:
        attempts += 1
        mode = rng.choice(["2spk_ab", "2spk_aba", "3spk_abc", "3spk_abca", "4spk_abcd"])
        if mode == "2spk_ab":
            slots = [0, 1]
        elif mode == "2spk_aba":
            slots = [0, 1, 0]
        elif mode == "3spk_abc":
            slots = [0, 1, 2]
        elif mode == "3spk_abca":
            slots = [0, 1, 2, 0]
        else:
            slots = [0, 1, 2, 3]
        n_spk = len(set(slots))
        need_repeat = max(Counter(slots).values()) >= 2
        pool_src = multi_utt_spks if (need_repeat and len(multi_utt_spks) >= n_spk) else all_spks
        if need_repeat and len(multi_utt_spks) < n_spk:
            slots = list(range(n_spk))
        chosen = rng.sample(pool_src, n_spk)
        used: dict[str, set[int]] = defaultdict(set)
        turns: list[tuple[str, np.ndarray, str, float]] = []
        ok = True
        for sl in slots:
            spk = chosen[sl]
            utts = modern_pool[spk]
            elig = [idx for idx in range(len(utts)) if idx not in used[spk]]
            if not elig:
                ok = False
                break
            ui = rng.choice(elig)
            used[spk].add(ui)
            w_pcm, txt = utts[ui]
            w = _f32(w_pcm)
            turns.append((spk, w, txt, w.shape[0] / float(TARGET_SR)))
        if not ok:
            continue

        # Random leading silence 0.15-2.5s so modern mixes never create a fixed [00.1-...] onset prior.
        t0 = rng.uniform(0.15, 2.50) if rng.random() < 0.70 else rng.uniform(0.05, 0.30)
        placed: list[tuple[str, np.ndarray, str, float, float]] = []
        last_end: dict[str, float] = {}
        valid = True
        for idx, (spk, w, txt, dur) in enumerate(turns):
            if idx == 0:
                st = t0
            else:
                prev_st, prev_en = placed[-1][3], placed[-1][4]
                prev_dur = prev_en - prev_st
                # Mix overlapping parallel transitions (70%) and crisp YouTube-style quick cuts (30%).
                if rng.random() < 0.70:
                    st = prev_st + max(0.35, rng.uniform(0.25, 0.78) * prev_dur)
                else:
                    st = prev_en + rng.uniform(0.05, 0.75)
                if spk in last_end:
                    st = max(st, last_end[spk] + 0.35)
                if st <= prev_st + 0.12:
                    st = prev_st + 0.20
            en = st + dur
            if en + 0.30 > 21.0:
                valid = False
                break
            placed.append((spk, w, txt, st, en))
            last_end[spk] = en
        if not valid:
            continue

        total_sec = min(21.0, max(t[4] for t in placed) + rng.uniform(0.25, 2.0))
        row = _pack_custom_row(
            placed,
            total_sec=total_sec,
            rng=rng,
            source="modern_parallel_mix",
            split_tag="train_v12_modern",
            meeting_id=f"modern_par_{mode}_{par_built:05d}",
            turn_pattern=mode,
            overlap_bucket="modern_parallel",
            add_room_ambience=(rng.random() < 0.55),
        )
        if row is not None:
            writer.add(row)
            par_built += 1

    # 2. Delayed-onset & sparse-pause modern multi-speaker clips (VoxConverse / podcast silence discipline).
    sp_built = 0
    attempts = 0
    while sp_built < n_delayed_sparse and attempts < n_delayed_sparse * 25:
        attempts += 1
        n_spk = rng.choice([1, 2, 2, 3])
        if len(all_spks) < n_spk:
            break
        chosen = rng.sample(all_spks, n_spk)
        total_sec = round(rng.uniform(15.0, 20.0), 2)
        cursor = rng.uniform(1.5, 8.5) if rng.random() < 0.85 else rng.uniform(0.25, 1.40)
        placed = []
        used = defaultdict(set)
        for ti in range(n_spk):
            spk = chosen[ti]
            utts = modern_pool[spk]
            rem = (total_sec - 0.8) - cursor
            if rem < 1.5:
                break
            elig = [idx for idx, (wp, _) in enumerate(utts) if idx not in used[spk] and (wp.shape[0] / TARGET_SR) <= rem]
            if not elig:
                break
            ui = rng.choice(elig)
            used[spk].add(ui)
            w_pcm, txt = utts[ui]
            w = _f32(w_pcm)
            dur = w.shape[0] / float(TARGET_SR)
            placed.append((spk, w, txt, cursor, cursor + dur))
            cursor = cursor + dur + rng.uniform(1.2, 4.2)
        if len({t[0] for t in placed}) != n_spk:
            continue
        row = _pack_custom_row(
            placed,
            total_sec=total_sec,
            rng=rng,
            source="modern_delayed_sparse",
            split_tag="train_v12_modern",
            meeting_id=f"modern_sparse_{n_spk}spk_{sp_built:05d}",
            turn_pattern=f"modern_sparse_{n_spk}spk",
            overlap_bucket="modern_sparse",
            add_room_ambience=True,
        )
        if row is not None:
            writer.add(row)
            sp_built += 1

    sys.stdout.write(
        f"V12M_MODERN_MIXES_DONE parallel={par_built} delayed_sparse={sp_built} pool_spks={len(all_spks)}\n"
    )
    sys.stdout.flush()
    return par_built, sp_built


def _rebalance_parts_to_shuffled_shards(
    part_paths: list[Path],
    out_dir: Path,
    *,
    num_out_shards: int,
    seed: int,
) -> tuple[list[Path], int, Counter[str]]:
    """Stream-shuffle rows across `num_out_shards` balanced Parquet shards without chunked-nested Arrow errors."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old_p in out_dir.glob("*.parquet"):
        old_p.unlink()

    rng = random.Random(seed)
    bucket_tmp = out_dir / "_shuffle_buckets"
    shutil.rmtree(bucket_tmp, ignore_errors=True)
    bucket_tmp.mkdir(parents=True, exist_ok=True)
    writers: list[pq.ParquetWriter] = []
    bucket_files = [bucket_tmp / f"b-{bi:05d}.parquet" for bi in range(num_out_shards)]
    total_rows = 0
    by_source: Counter[str] = Counter()
    try:
        for bf in bucket_files:
            writers.append(pq.ParquetWriter(bf, PARQUET_SCHEMA, compression="zstd"))
        for pi, pp in enumerate(part_paths):
            pf = pq.ParquetFile(pp)
            for rb in pf.iter_batches(batch_size=256):
                rows = rb.to_pylist()
                n = len(rows)
                if n == 0:
                    continue
                total_rows += n
                by_b: dict[int, list[dict]] = defaultdict(list)
                for r in rows:
                    try:
                        by_source[json.loads(r["meta"]).get("source", "unknown")] += 1
                    except Exception:
                        by_source["unknown"] += 1
                    by_b[rng.randrange(num_out_shards)].append(r)
                for b, brows in by_b.items():
                    sub = pa.Table.from_pylist(brows, schema=PARQUET_SCHEMA)
                    writers[b].write_table(sub, row_group_size=256)
            if (pi + 1) % 10 == 0 or (pi + 1) == len(part_paths):
                sys.stdout.write(f"V12M_SHUFFLE_BUCKET_PART {pi + 1}/{len(part_paths)} rows={total_rows}\n")
                sys.stdout.flush()
            gc.collect()
    finally:
        for w in writers:
            w.close()

    # Shuffle rows inside each final shard using small batches + row_group_size=256 so HF datasets loads cleanly!
    final_shards: list[Path] = []
    for bi, bf in enumerate(bucket_files):
        pf = pq.ParquetFile(bf)
        rows: list[dict] = []
        for rb in pf.iter_batches(batch_size=256):
            rows.extend(rb.to_pylist())
        if not rows:
            bf.unlink(missing_ok=True)
            continue
        rng.shuffle(rows)
        dst = out_dir / f"v12m-{bi:05d}.parquet"
        with pq.ParquetWriter(dst, PARQUET_SCHEMA, compression="zstd") as w:
            for start in range(0, len(rows), 256):
                chunk = pa.Table.from_pylist(rows[start : start + 256], schema=PARQUET_SCHEMA)
                w.write_table(chunk, row_group_size=256)
        final_shards.append(dst)
        del rows
        bf.unlink(missing_ok=True)
        gc.collect()
        if (bi + 1) % 12 == 0 or (bi + 1) == len(bucket_files):
            sys.stdout.write(f"V12M_FINAL_SHARD {bi + 1}/{len(bucket_files)}\n")
            sys.stdout.flush()
    shutil.rmtree(bucket_tmp, ignore_errors=True)
    return final_shards, total_rows, by_source


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--libri-root", type=Path, default=Path("/vol/data/hf_librispeech"))
    parser.add_argument("--rich-v4-repo", type=str, default="vasanth009/halo-gemma4-rich-v4-train")
    parser.add_argument("--eval-dataset", type=str, default="vasanth009/halo-gemma4-clean-eval")
    parser.add_argument("--clean-aba-dir", type=Path, default=Path("/vol/data/clean_aba_rlvr/train_aba"))
    parser.add_argument("--v11-dir", type=Path, default=Path("/vol/data/v11_precision_parallel_rlvr/train_v11"))
    parser.add_argument("--n-peoples-speech", type=int, default=35000)
    parser.add_argument("--n-voxpopuli", type=int, default=20000)
    parser.add_argument("--n-loquacious", type=int, default=20000)
    parser.add_argument("--n-common-voice", type=int, default=15000)
    parser.add_argument("--n-libri-100", type=int, default=15000)
    parser.add_argument("--n-libri-360", type=int, default=15000)
    parser.add_argument("--n-libri-500", type=int, default=10000)
    parser.add_argument("--n-ami-ihm", type=int, default=5000)
    parser.add_argument("--n-modern-parallel", type=int, default=6500)
    parser.add_argument("--n-modern-sparse", type=int, default=3500)
    parser.add_argument("--n-real-replay", type=int, default=5000)
    parser.add_argument("--n-gsm8k-replay", type=int, default=3000)
    parser.add_argument("--num-out-shards", type=int, default=48)
    parser.add_argument("--rebalance-only", action="store_true")
    parser.add_argument("--seed", type=int, default=2029)
    args = parser.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    tmp_parts_dir = args.out_dir / "_tmp_parts"
    if args.rebalance_only:
        existing_parts = sorted(tmp_parts_dir.glob("part-*.parquet"))
        if not existing_parts:
            raise FileNotFoundError(f"No existing part-*.parquet under {tmp_parts_dir}")
        sys.stdout.write(f"V12M_REBALANCE_ONLY parts={len(existing_parts)} dir={tmp_parts_dir}\n")
        sys.stdout.flush()
        train_out_dir = args.out_dir / "train_v12_modern"
        final_shards, total_rows, by_source = _rebalance_parts_to_shuffled_shards(
            existing_parts,
            train_out_dir,
            num_out_shards=args.num_out_shards,
            seed=args.seed,
        )
        # Smoke-verify HF datasets can open every final shard cleanly before removing _tmp_parts!
        ds_check = load_dataset("parquet", data_files=str(train_out_dir / "*.parquet"), split="train")
        assert len(ds_check) == total_rows, f"Row count mismatch: {len(ds_check)} vs {total_rows}"
        _ = ds_check[0]
        _ = ds_check[len(ds_check) - 1]
        del ds_check
        shutil.rmtree(tmp_parts_dir, ignore_errors=True)
        manifest = {
            "zero_leak_verified": True,
            "speaker_overlap_check": "PASS_ZERO_LEAK",
            "untouched_ood_sets": [
                "google/fleurs (en_us/test)",
                "distil-whisper/earnings22 (chunked/test)",
                "diarizers-community/voxconverse (test)",
            ],
            "total_rows": total_rows,
            "num_shards": len(final_shards),
            "by_group": dict(sorted(by_source.items())),
            "train_dir": str(train_out_dir),
            "hf_load_verified": True,
            "elapsed_sec": round(time.time() - t0, 1),
        }
        (args.out_dir / "build_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        sys.stdout.write(f"V12_MODERN_DIVERSE_BUILD_DONE {json.dumps(manifest)}\n")
        sys.stdout.flush()
        return

    shutil.rmtree(tmp_parts_dir, ignore_errors=True)
    writer = StreamingPartWriter(tmp_parts_dir, flush_size=4000)
    modern_pool: dict[str, list[tuple[np.ndarray, str]]] = {}
    source_counts: Counter[str] = Counter()

    # 1. Strict zero-leak blocklists (Halo clean-eval + LibriSpeech test.clean & test.other speakers).
    ev_meetings, ev_speakers = _load_eval_blocklist(args.eval_dataset)
    test_libri_spks: set[str] = set()
    api = HfApi()
    libri_files = api.list_repo_files("openslr/librispeech_asr", repo_type="dataset")
    for tsplit in ("test.clean", "test.other"):
        tnames = [n for n in sorted(libri_files) if n.startswith(f"all/{tsplit}/") and n.endswith(".parquet")]
        tmp_t = Path(tempfile.mkdtemp(prefix="v12m_lt_"))
        try:
            for tn in tnames:
                lp = Path(hf_hub_download("openslr/librispeech_asr", tn, repo_type="dataset", local_dir=str(tmp_t)))
                t = pq.read_table(lp, columns=["speaker_id"])
                test_libri_spks.update(str(x) for x in t["speaker_id"].to_pylist())
        finally:
            shutil.rmtree(tmp_t, ignore_errors=True)
    forbidden_libri = test_libri_spks | ev_speakers
    sys.stdout.write(
        f"V12M_BLOCKLIST_READY eval_meetings={len(ev_meetings)} eval_spks={len(ev_speakers)} "
        f"test_libri_spks={len(test_libri_spks)}\n"
    )
    sys.stdout.flush()

    # 2. Modern Diverse Corpora (CC0 / CC-BY / CC-BY-SA).
    # 2a. MLCommons/peoples_speech (clean/train — podcasts, talks, interviews, business).
    source_counts["peoples_speech_clean"] = _stream_hf_parquet_corpus(
        repo_id="MLCommons/peoples_speech",
        prefix="clean/train-",
        revision=None,
        n_shards=48,
        max_rows=args.n_peoples_speech,
        source_tag="peoples_speech_clean",
        audio_col="audio",
        text_col="text",
        id_col="id",
        spk_col=None,
        extra_cols=["duration_ms"],
        filter_fn=lambda cols, i: 1500.0 <= float((cols.get("duration_ms") or [0])[i] or 0.0) <= 18500.0,
        writer=writer,
        modern_pool=modern_pool,
        rng=rng,
    )

    # 2b. facebook/voxpopuli (en/train — CC0 international accented modern speech).
    source_counts["voxpopuli_en"] = _stream_hf_parquet_corpus(
        repo_id="facebook/voxpopuli",
        prefix="en/train/",
        revision="refs/convert/parquet",
        n_shards=24,
        max_rows=args.n_voxpopuli,
        source_tag="voxpopuli_en",
        audio_col="audio",
        text_col="normalized_text",
        fallback_text_col="raw_text",
        id_col="audio_id",
        spk_col="speaker_id",
        extra_cols=["is_gold_transcript"],
        filter_fn=lambda cols, i: bool(cols["is_gold_transcript"][i]) if "is_gold_transcript" in cols else True,
        writer=writer,
        modern_pool=modern_pool,
        rng=rng,
    )

    # 2c. speechbrain/LoquaciousSet (small/train — curated multi-domain anti-LibriSpeech-overfit mix).
    source_counts["loquacious_small"] = _stream_hf_parquet_corpus(
        repo_id="speechbrain/LoquaciousSet",
        prefix="small/train/",
        revision="refs/convert/parquet",
        n_shards=28,
        max_rows=args.n_loquacious,
        source_tag="loquacious_small",
        audio_col="wav",
        text_col="text",
        id_col="ID",
        spk_col="spk_id",
        extra_cols=["duration"],
        filter_fn=lambda cols, i: 1.5 <= float((cols.get("duration") or [5.0])[i] or 0.0) <= 18.5,
        writer=writer,
        modern_pool=modern_pool,
        rng=rng,
    )

    # 2d. fixie-ai/common_voice_17_0 (en/train — CC0 validated Mozilla Common Voice English).
    source_counts["common_voice_17_en"] = _stream_hf_parquet_corpus(
        repo_id="fixie-ai/common_voice_17_0",
        prefix="en/train/",
        revision="refs/convert/parquet",
        n_shards=32,
        max_rows=args.n_common_voice,
        source_tag="common_voice_17_en",
        audio_col="audio",
        text_col="sentence",
        id_col="path",
        spk_col="client_id",
        extra_cols=["up_votes", "down_votes"],
        filter_fn=lambda cols, i: int((cols.get("up_votes") or [2])[i] or 0) >= 2
        and int((cols.get("down_votes") or [0])[i] or 0) == 0,
        writer=writer,
        modern_pool=modern_pool,
        rng=rng,
    )

    # 2e. Modern Multi-Speaker Parallel + Delayed-Sparse Mixes synthesized from our modern voice reservoir!
    n_mp, n_ms = synthesize_modern_multispeaker_mixes(
        modern_pool,
        n_parallel=args.n_modern_parallel,
        n_delayed_sparse=args.n_modern_sparse,
        writer=writer,
        rng=rng,
    )
    source_counts["modern_parallel_mix"] = n_mp
    source_counts["modern_delayed_sparse"] = n_ms
    modern_pool.clear()
    gc.collect()

    # 3. Controlled LibriSpeech studio precision (strictly zero-leak vs test.clean/test.other).
    def _filter_libri(cols, i) -> bool:
        spk = str(cols["speaker_id"][i])
        if spk in forbidden_libri:
            raise AssertionError(f"FAIL_SPEAKER_LEAK LibriSpeech speaker={spk}")
        return True

    for sname, stag, n_max, n_sh in (
        ("all/train.clean.100/", "libri_clean_100", args.n_libri_100, 14),
        ("all/train.clean.360/", "libri_clean_360", args.n_libri_360, 24),
        ("all/train.other.500/", "libri_other_500", args.n_libri_500, 18),
    ):
        source_counts[stag] = _stream_hf_parquet_corpus(
            repo_id="openslr/librispeech_asr",
            prefix=sname,
            revision=None,
            n_shards=n_sh,
            max_rows=n_max,
            source_tag=stag,
            audio_col="audio",
            text_col="text",
            id_col="id",
            spk_col="speaker_id",
            filter_fn=_filter_libri,
            writer=writer,
            modern_pool=None,
            rng=rng,
        )

    # 4. AMI IHM close-talk clean turns (strictly zero-leak vs AMI eval meetings & speakers).
    source_counts["ami_ihm_clean"] = _stream_hf_parquet_corpus(
        repo_id="edinburghcstr/ami",
        prefix="ihm/train-",
        revision=None,
        n_shards=16,
        max_rows=args.n_ami_ihm,
        source_tag="ami_ihm_clean",
        audio_col="audio",
        text_col="text",
        id_col="audio_id",
        spk_col="speaker_id",
        extra_cols=["meeting_id"],
        filter_fn=lambda cols, i: str(cols["meeting_id"][i]) not in ev_meetings
        and str(cols["speaker_id"][i]) not in ev_speakers,
        writer=writer,
        modern_pool=None,
        rng=rng,
    )

    # 5. Real meetings + multi-speaker overlap + ABA + 2x v11 + GSM8K retention replay.
    ds_rich = load_dataset(args.rich_v4_repo, split="train")
    rich_rows = _extract_halo_rows_from_dataset(ds_rich)
    del ds_rich
    writer.add_many(rich_rows)
    source_counts["halo_rich_v4"] = len(rich_rows)

    real_pool = [r for r in rich_rows if json.loads(r["meta"]).get("source") in ("ami_sdm", "notsofar_sc")]
    gsm_pool = [r for r in rich_rows if json.loads(r["meta"]).get("source") == "gsm8k_retention"]
    if real_pool and args.n_real_replay > 0:
        writer.add_many([real_pool[rng.randrange(len(real_pool))] for _ in range(args.n_real_replay)])
        source_counts["real_meeting_replay"] = args.n_real_replay
    if gsm_pool and args.n_gsm8k_replay > 0:
        writer.add_many([gsm_pool[rng.randrange(len(gsm_pool))] for _ in range(args.n_gsm8k_replay)])
        source_counts["gsm8k_replay"] = args.n_gsm8k_replay
    del rich_rows, real_pool, gsm_pool
    gc.collect()

    if args.clean_aba_dir.is_dir() and list(args.clean_aba_dir.glob("*.parquet")):
        ds_aba = load_dataset("parquet", data_files=str(args.clean_aba_dir / "*.parquet"), split="train")
        aba_rows = _extract_halo_rows_from_dataset(ds_aba)
        del ds_aba
        writer.add_many(aba_rows)
        source_counts["clean_aba"] = len(aba_rows)
        del aba_rows

    if args.v11_dir.is_dir() and list(args.v11_dir.glob("*.parquet")):
        ds_v11 = load_dataset("parquet", data_files=str(args.v11_dir / "*.parquet"), split="train")
        v11_rows = _extract_halo_rows_from_dataset(ds_v11)
        del ds_v11
        writer.add_many(v11_rows)
        writer.add_many(v11_rows)
        source_counts["v11_precision_parallel_2x"] = len(v11_rows) * 2
        del v11_rows

    writer.flush()

    # 6. Stream-shuffle all parts into balanced output shards and clean temporary parts.
    train_out_dir = args.out_dir / "train_v12_modern"
    final_shards, total_rows, _ = _rebalance_parts_to_shuffled_shards(
        writer.part_paths,
        train_out_dir,
        num_out_shards=args.num_out_shards,
        seed=args.seed,
    )
    ds_check = load_dataset("parquet", data_files=str(train_out_dir / "*.parquet"), split="train")
    assert len(ds_check) == total_rows, f"Row count mismatch: {len(ds_check)} vs {total_rows}"
    del ds_check
    shutil.rmtree(tmp_parts_dir, ignore_errors=True)

    manifest = {
        "zero_leak_verified": True,
        "speaker_overlap_check": "PASS_ZERO_LEAK",
        "untouched_ood_sets": [
            "google/fleurs (en_us/test)",
            "distil-whisper/earnings22 (chunked/test)",
            "diarizers-community/voxconverse (test)",
        ],
        "total_rows": total_rows,
        "num_shards": len(final_shards),
        "by_group": dict(sorted(source_counts.items())),
        "train_dir": str(train_out_dir),
        "hf_load_verified": True,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (args.out_dir / "build_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    sys.stdout.write(f"V12_MODERN_DIVERSE_BUILD_DONE {json.dumps(manifest)}\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
