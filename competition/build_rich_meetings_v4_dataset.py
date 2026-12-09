"""Build v4 rich real-meeting speaker-disjoint training dataset (~25k rows, ~85% real far-field AMI SDM + NOTSOFAR).

Streaming O(1)-RAM implementation (<1.5 GB peak RAM on cpu-upgrade):
1. Zero-audio metadata-only disjointness verification against AMI test, NOTSOFAR eval, and LibriSpeech test.clean.
2. Adaptive utterance-boundary-snapped AMI SDM windows (10-22s, zero cut utterances, ~80% overlapping).
3. Multi-mic word-exact NOTSOFAR (max_mics=4, stride=6s, overlap-prioritized, evenly distributed across meetings).
4. Hard multi-speaker conversational LibriSpeech (1-6 spk) + 800 GSM8K general-retention rows.
5. Streams rows into 24 uniformly-shuffled zstd Parquet shards (flushing every 40 rows/shard) so peak RAM stays tiny.
"""

import argparse
import gc
import glob
import json
import random
import re
import shutil
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

from competition.build_clean_v3_dataset import (
    load_gsm8k_retention,
    synthesize_conversational_libri_rows,
)
from competition.build_diar_dataset import (
    BASE_PROMPT,
    CARRYOVER_PROMPT_TMPL,
    TARGET_SR,
    count_overlaps,
    decode_flac_or_wav_bytes,
    encode_pcm16_wav,
    format_segments,
    load_ami_asr_by_meeting,
    load_librispeech_pool,
    match_diar_row_to_meeting,
    normalize_text,
)

TAG_RE = re.compile(r"\b(filllaugh|fill|laugh|unknown|inaudible)\b", re.IGNORECASE)
PARQUET_SCHEMA = pa.schema(
    [
        ("messages", pa.string()),
        ("audios", pa.list_(pa.binary())),
        ("meta", pa.string()),
    ]
)


def _strip_tags_from_row(row: dict) -> dict:
    if not row.get("audios"):
        return row
    for m in row["messages"]:
        if m["role"] == "assistant":
            out_lines = []
            for ln in m["content"].splitlines():
                mm = re.match(r"^(\[[^\]]+\]\s*<spk\d+>\s*)(.*)$", ln.strip())
                if mm:
                    body = re.sub(r"\s+", " ", TAG_RE.sub(" ", mm.group(2))).strip()
                    if body:
                        out_lines.append(mm.group(1) + body)
                elif ln.strip():
                    out_lines.append(ln.strip())
            if out_lines:
                m["content"] = "\n".join(out_lines)
    return row


class ShuffledParquetStreamer:
    """Streams rows into K randomly-assigned zstd Parquet shards with tiny bounded RAM."""

    def __init__(self, out_dir: Path, prefix: str, num_shards: int, rng: random.Random, flush_every: int = 40):
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.num_shards = num_shards
        self.rng = rng
        self.flush_every = flush_every
        self.buffers: list[list[dict]] = [[] for _ in range(num_shards)]
        self.writers: list[pq.ParquetWriter] = [
            pq.ParquetWriter(out_dir / f"{prefix}-{i:05d}.parquet", PARQUET_SCHEMA, compression="zstd")
            for i in range(num_shards)
        ]
        self.total_written = 0

    def add(self, row: dict, strip_tags: bool = False) -> None:
        if strip_tags:
            row = _strip_tags_from_row(row)
        idx = self.rng.randrange(self.num_shards)
        buf = self.buffers[idx]
        buf.append(row)
        if len(buf) >= self.flush_every:
            self._flush_shard(idx)

    def _flush_shard(self, idx: int) -> None:
        buf = self.buffers[idx]
        if not buf:
            return
        self.rng.shuffle(buf)
        table = pa.table(
            {
                "messages": [json.dumps(r["messages"]) for r in buf],
                "audios": [r["audios"] for r in buf],
                "meta": [r["meta"] for r in buf],
            },
            schema=PARQUET_SCHEMA,
        )
        self.writers[idx].write_table(table)
        self.total_written += len(buf)
        buf.clear()

    def close(self) -> int:
        for i in range(self.num_shards):
            self._flush_shard(i)
            self.writers[i].close()
        return self.total_written


def collect_notsofar_eval_ids(root: Path) -> tuple[set[str], set[str]]:
    spks: set[str] = set()
    mids: set[str] = set()
    for gt_p in sorted(glob.glob(str(root / "**" / "gt_transcription.json"), recursive=True)):
        gt_path = Path(gt_p)
        mids.add(gt_path.parent.name)
        for u in json.loads(gt_path.read_text(encoding="utf-8")):
            spk = str(u.get("speaker_id", "")).strip()
            if spk:
                spks.add(spk)
    return spks, mids


def collect_libri_eval_speakers(parquet_dirs: list[Path]) -> set[str]:
    spks: set[str] = set()
    for d in parquet_dirs:
        if not d.exists():
            continue
        for fpath in sorted(d.glob("*.parquet")):
            table = pq.read_table(fpath, columns=["speaker_id"])
            for s in table["speaker_id"].to_pylist():
                spks.add(str(s))
    return spks


def stream_adaptive_noncut_ami(
    asr_dir: Path,
    diar_dir: Path,
    streamer: ShuffledParquetStreamer,
    *,
    max_rows: int,
    eval_speakers: set[str],
    eval_meetings: set[str],
    min_win_sec: float = 10.0,
    max_win_sec: float = 22.0,
    min_step_sec: float = 4.5,
    carryover_prob: float = 0.35,
    strip_tags: bool = False,
    rng: random.Random,
) -> dict:
    asr_by_meeting = load_ami_asr_by_meeting(asr_dir, "train")
    diar_files = sorted(glob.glob(str(diar_dir / "train-*.parquet")))
    rng.shuffle(diar_files)

    ov_target = int(max_rows * 0.80)
    cl_target = max_rows - ov_target
    ov_emitted = 0
    cl_emitted = 0
    pool_total = 0
    used_meetings: set[str] = set()
    seen_speakers: set[str] = set()
    seen_meetings: set[str] = set()

    for fpath in diar_files:
        if ov_emitted + cl_emitted >= max_rows:
            break
        table = pq.read_table(fpath, columns=["audio", "timestamps_start", "speakers"])
        row_order = list(range(len(table)))
        rng.shuffle(row_order)
        for row_idx in row_order:
            if ov_emitted + cl_emitted >= max_rows:
                break
            spks = table["speakers"][row_idx].as_py()
            starts = table["timestamps_start"][row_idx].as_py()
            mid = match_diar_row_to_meeting(spks, starts, asr_by_meeting, used_meetings)
            if mid is None:
                continue
            used_meetings.add(mid)
            if mid in eval_meetings:
                raise AssertionError(f"AMI meeting leak: {mid}")
            seen_meetings.add(mid)
            utts = sorted(asr_by_meeting[mid], key=lambda u: (u["start"], u["end"]))
            for u in utts:
                if u["speaker"] in eval_speakers:
                    raise AssertionError(f"AMI speaker leak: {u['speaker']}")
                seen_speakers.add(u["speaker"])
            if len(utts) < 2:
                continue

            aud_cell = table["audio"][row_idx].as_py()
            raw_bytes = aud_cell["bytes"] if isinstance(aud_cell, dict) else aud_cell
            wav = decode_flac_or_wav_bytes(raw_bytes)
            total_sec = wav.shape[0] / TARGET_SR

            def is_cut(t: float, cur_utts: list[dict] = utts) -> bool:
                return any(u["start"] < t - 0.25 and u["end"] > t + 0.30 for u in cur_utts)

            clean_starts = sorted(
                {max(0.0, round(u["start"] - 0.10, 2)) for u in utts if not is_cut(max(0.0, u["start"] - 0.10))}
            )
            clean_ends = sorted(
                {min(total_sec, round(u["end"] + 0.10, 2)) for u in utts if not is_cut(min(total_sec, u["end"] + 0.10))}
            )

            # Collect candidate windows for this meeting first (metadata only), prioritize overlap, cap per meeting
            mtg_ov: list[tuple[float, float, list[dict], str, dict, list[dict], bool, list[str]]] = []
            mtg_cl: list[tuple[float, float, list[dict], str, dict, list[dict], bool, list[str]]] = []
            prev_map: dict[str, int] | None = None
            prev_tail_lines: list[str] = []
            last_ws = -999.0

            for ws in clean_starts:
                if ws - last_ws < min_step_sec:
                    continue
                cands = [we for we in clean_ends if ws + min_win_sec <= we <= min(total_sec, ws + max_win_sec)]
                if not cands:
                    continue
                we = cands[-1]
                win_utts = [
                    {
                        "speaker": u["speaker"],
                        "start": max(0.0, u["start"] - ws),
                        "end": min(we - ws, u["end"] - ws),
                        "text": u["text"],
                    }
                    for u in utts
                    if u["start"] >= ws - 0.25 and u["end"] <= we + 0.25
                ]
                if len(win_utts) < 2:
                    prev_map = None
                    prev_tail_lines = []
                    continue

                use_carry = prev_map is not None and bool(prev_tail_lines) and (rng.random() < carryover_prob)
                prior_map = prev_map if use_carry else None
                target_text, cur_map, norm_segs = format_segments(win_utts, prior_spk_map=prior_map)
                if norm_segs and len(target_text) < 1150 and (we - ws) >= 4.0:
                    n_ov = count_overlaps(norm_segs)
                    item = (ws, we, win_utts, target_text, cur_map, norm_segs, use_carry, list(prev_tail_lines[-3:]))
                    if n_ov >= 1:
                        mtg_ov.append(item)
                    else:
                        mtg_cl.append(item)
                    pool_total += 1
                    prev_map = cur_map
                    prev_tail_lines = target_text.splitlines()[-3:]
                    last_ws = ws

            rng.shuffle(mtg_ov)
            rng.shuffle(mtg_cl)
            # Keep balanced representation across all ~137 AMI meetings (~100/mtg max)
            take_ov = mtg_ov[: min(95, max(0, ov_target - ov_emitted))]
            take_cl = mtg_cl[: min(25, max(0, cl_target - cl_emitted))]
            # If clean quota is full or sparse, allow extra overlaps to reach max_rows
            rem_room = max_rows - (ov_emitted + cl_emitted + len(take_ov) + len(take_cl))
            if rem_room > 0 and len(mtg_ov) > len(take_ov):
                take_ov += mtg_ov[len(take_ov) : len(take_ov) + min(25, rem_room)]

            for ws, we, _wu, target_text, _cm, norm_segs, use_carry, tail_lines in take_ov + take_cl:
                s0 = int(round(ws * TARGET_SR))
                s1 = int(round(we * TARGET_SR))
                clip = wav[s0:s1]
                if clip.shape[0] < TARGET_SR * 4:
                    continue
                n_ov = count_overlaps(norm_segs)
                prompt = (
                    CARRYOVER_PROMPT_TMPL.format(prior_context="\n".join(tail_lines))
                    if use_carry and tail_lines
                    else BASE_PROMPT
                )
                streamer.add(
                    {
                        "messages": [
                            {"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": prompt}]},
                            {"role": "assistant", "content": target_text},
                        ],
                        "audios": [encode_pcm16_wav(clip)],
                        "meta": json.dumps(
                            {
                                "source": "ami_sdm",
                                "split": "train",
                                "meeting_id": mid,
                                "win_start": round(ws, 2),
                                "duration_sec": round(clip.shape[0] / TARGET_SR, 2),
                                "num_speakers": len({s["speaker"] for s in norm_segs}),
                                "num_overlaps": n_ov,
                                "carryover": use_carry,
                                "segments": norm_segs,
                            }
                        ),
                    },
                    strip_tags=strip_tags,
                )
                if n_ov >= 1:
                    ov_emitted += 1
                else:
                    cl_emitted += 1
            del wav
        del table
        gc.collect()

    assert seen_speakers.isdisjoint(eval_speakers) and seen_meetings.isdisjoint(eval_meetings), "AMI leak!"
    return {
        "pool": pool_total,
        "selected": ov_emitted + cl_emitted,
        "overlaps": ov_emitted,
        "clean": cl_emitted,
        "meetings": len(seen_meetings),
    }


def stream_word_exact_notsofar(
    root: Path,
    streamer: ShuffledParquetStreamer,
    *,
    max_rows: int,
    eval_speakers: set[str],
    eval_meetings: set[str],
    win_sec: float = 20.0,
    stride_sec: float = 6.0,
    carryover_prob: float = 0.35,
    max_mics: int = 4,
    strip_tags: bool = False,
    rng: random.Random,
) -> dict:
    gt_files = sorted(glob.glob(str(root / "**" / "gt_transcription.json"), recursive=True))
    rng.shuffle(gt_files)

    ov_target = int(max_rows * 0.80)
    cl_target = max_rows - ov_target
    ov_emitted = 0
    cl_emitted = 0
    pool_total = 0
    seen_speakers: set[str] = set()
    seen_meetings: set[str] = set()

    for gt_p in gt_files:
        if ov_emitted + cl_emitted >= max_rows:
            break
        gt_path = Path(gt_p)
        mtg_dir = gt_path.parent
        mid = mtg_dir.name
        if mid in eval_meetings:
            raise AssertionError(f"NOTSOFAR meeting leak: {mid}")
        raw_utts = json.loads(gt_path.read_text(encoding="utf-8"))
        utts = []
        for u in raw_utts:
            spk = str(u.get("speaker_id", "")).strip()
            if not spk:
                continue
            if spk in eval_speakers:
                raise AssertionError(f"NOTSOFAR speaker leak: {spk}")
            seen_speakers.add(spk)
            wt = u.get("word_timing") or []
            if wt:
                words = [
                    (normalize_text(w[0]), float(w[1]), float(w[2]))
                    for w in wt
                    if len(w) >= 3 and normalize_text(w[0])
                ]
                if words:
                    utts.append({"speaker": spk, "words": words})
            else:
                txt = normalize_text(u.get("text", ""))
                t0, t1 = float(u.get("start_time", 0.0)), float(u.get("end_time", 0.0))
                if txt and t1 > t0:
                    utts.append({"speaker": spk, "words": [(txt, t0, t1)]})
        if not utts:
            continue
        seen_meetings.add(mid)

        mic_paths = sorted(glob.glob(str(mtg_dir / "sc_*" / "ch0.wav")))
        rng.shuffle(mic_paths)
        for wp in mic_paths[:max_mics]:
            if ov_emitted + cl_emitted >= max_rows:
                break
            wav_path = Path(wp)
            mic_name = wav_path.parent.name
            wav = decode_flac_or_wav_bytes(wav_path.read_bytes())
            total_s = wav.shape[0] / TARGET_SR

            mic_ov = []
            mic_cl = []
            prev_map: dict[str, int] | None = None
            prev_tail_lines: list[str] = []
            ws = 0.0
            while ws + 5.0 < total_s:
                we = min(total_s, ws + win_sec)
                w_utts = []
                for u in utts:
                    in_w = [(w, t0, t1) for (w, t0, t1) in u["words"] if t0 >= ws - 0.05 and t1 <= we + 0.05]
                    if in_w:
                        w_utts.append(
                            {
                                "speaker": u["speaker"],
                                "start": max(0.0, in_w[0][1] - ws),
                                "end": min(we - ws, in_w[-1][2] - ws),
                                "text": " ".join(x[0] for x in in_w),
                            }
                        )
                if len(w_utts) >= 2:
                    use_carry = prev_map is not None and bool(prev_tail_lines) and (rng.random() < carryover_prob)
                    prior_map = prev_map if use_carry else None
                    tgt, cur_map, norm = format_segments(w_utts, prior_spk_map=prior_map)
                    if norm and len(tgt) < 1100 and (we - ws) >= 3.0:
                        n_ov = count_overlaps(norm)
                        item = (ws, we, tgt, norm, use_carry, list(prev_tail_lines[-3:]))
                        if n_ov >= 1:
                            mic_ov.append(item)
                        else:
                            mic_cl.append(item)
                        pool_total += 1
                        prev_map = cur_map
                        prev_tail_lines = tgt.splitlines()[-3:]
                else:
                    prev_map = None
                    prev_tail_lines = []
                ws += stride_sec

            rng.shuffle(mic_ov)
            rng.shuffle(mic_cl)
            take_ov = mic_ov[: min(30, max(0, ov_target - ov_emitted))]
            take_cl = mic_cl[: min(8, max(0, cl_target - cl_emitted))]
            rem_room = max_rows - (ov_emitted + cl_emitted + len(take_ov) + len(take_cl))
            if rem_room > 0 and len(mic_ov) > len(take_ov):
                take_ov += mic_ov[len(take_ov) : len(take_ov) + min(15, rem_room)]

            for ws, we, tgt, norm, use_carry, tail_lines in take_ov + take_cl:
                clip = wav[int(round(ws * TARGET_SR)) : int(round(we * TARGET_SR))]
                if clip.shape[0] < TARGET_SR * 3:
                    continue
                n_ov = count_overlaps(norm)
                prompt = (
                    CARRYOVER_PROMPT_TMPL.format(prior_context="\n".join(tail_lines))
                    if use_carry and tail_lines
                    else BASE_PROMPT
                )
                streamer.add(
                    {
                        "messages": [
                            {"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": prompt}]},
                            {"role": "assistant", "content": tgt},
                        ],
                        "audios": [encode_pcm16_wav(clip)],
                        "meta": json.dumps(
                            {
                                "source": "notsofar_sc",
                                "split": "train",
                                "meeting_id": f"{mid}_{mic_name}",
                                "win_start": round(ws, 2),
                                "duration_sec": round(clip.shape[0] / TARGET_SR, 2),
                                "num_speakers": len({x["speaker"] for x in norm}),
                                "num_overlaps": n_ov,
                                "carryover": use_carry,
                                "segments": norm,
                            }
                        ),
                    },
                    strip_tags=strip_tags,
                )
                if n_ov >= 1:
                    ov_emitted += 1
                else:
                    cl_emitted += 1
            del wav
        gc.collect()

    assert seen_speakers.isdisjoint(eval_speakers) and seen_meetings.isdisjoint(eval_meetings), "NOTSOFAR leak!"
    return {
        "pool": pool_total,
        "selected": ov_emitted + cl_emitted,
        "overlaps": ov_emitted,
        "clean": cl_emitted,
        "meetings": len(seen_meetings),
    }


def _purge_hf_cache() -> None:
    for p in (Path.home() / ".cache" / "huggingface", Path("/root/.cache/huggingface")):
        if p.exists():
            shutil.rmtree(p, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--notsofar-dir", type=Path, required=True)
    parser.add_argument("--ami-asr-dir", type=Path, required=True)
    parser.add_argument("--ami-diar-dir", type=Path, required=True)
    parser.add_argument("--libri-train-dir", type=Path, required=True)
    parser.add_argument("--libri-eval-dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-ami", type=int, default=11000)
    parser.add_argument("--max-notsofar", type=int, default=11000)
    parser.add_argument("--num-shards", type=int, default=24)
    parser.add_argument("--strip-tags", action="store_true", default=False)
    parser.add_argument(
        "--stage-downloads",
        action="store_true",
        default=False,
        help="Download each raw corpus on demand and immediately delete it + HF cache after streaming (keeps disk <17 GB).",
    )
    parser.add_argument("--seed", type=int, default=2030)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    streamer = ShuffledParquetStreamer(args.out_dir / "train", "train", args.num_shards, rng, flush_every=40)

    # 1. AMI SDM: download -> verify test disjointness -> stream -> delete raw
    if args.stage_downloads:
        snapshot_download(
            repo_id="edinburghcstr/ami",
            repo_type="dataset",
            local_dir=str(args.ami_asr_dir.parent),
            allow_patterns=["sdm/train-*.parquet", "sdm/test-*.parquet"],
            max_workers=8,
        )
        snapshot_download(
            repo_id="diarizers-community/ami",
            repo_type="dataset",
            local_dir=str(args.ami_diar_dir.parent),
            allow_patterns=["sdm/train-*.parquet", "sdm/test-*.parquet"],
            max_workers=8,
        )
        _purge_hf_cache()

    ami_ev_by_m = load_ami_asr_by_meeting(args.ami_asr_dir, "test")
    ami_ev_m = set(ami_ev_by_m.keys())
    ami_ev_s = {u["speaker"] for utts in ami_ev_by_m.values() for u in utts}
    del ami_ev_by_m
    sys.stdout.write(f"EVAL_GUARD_AMI ami_ev_spks={len(ami_ev_s)} ami_ev_mtgs={len(ami_ev_m)}\n")
    sys.stdout.flush()

    ami_stats = stream_adaptive_noncut_ami(
        args.ami_asr_dir,
        args.ami_diar_dir,
        streamer,
        max_rows=args.max_ami,
        eval_speakers=ami_ev_s,
        eval_meetings=ami_ev_m,
        strip_tags=args.strip_tags,
        rng=rng,
    )
    sys.stdout.write(f"STREAMED_AMI_OK {json.dumps(ami_stats)}\n")
    sys.stdout.flush()
    if args.stage_downloads:
        shutil.rmtree(args.ami_asr_dir.parent, ignore_errors=True)
        shutil.rmtree(args.ami_diar_dir.parent, ignore_errors=True)
        _purge_hf_cache()
    gc.collect()

    # 2. NOTSOFAR: download -> verify eval disjointness -> stream 4-mic -> delete raw
    if args.stage_downloads:
        snapshot_download(
            repo_id="microsoft/NOTSOFAR",
            repo_type="dataset",
            local_dir=str(args.notsofar_dir),
            allow_patterns=[
                "benchmark-datasets/train_set/240825.1_train/**/gt_transcription.json",
                "benchmark-datasets/train_set/240825.1_train/**/sc_*/ch0.wav",
                "benchmark-datasets/eval_set/240825.1_eval_full_with_GT/**/gt_transcription.json",
            ],
            max_workers=8,
        )
        _purge_hf_cache()

    ns_tr_root = args.notsofar_dir / "benchmark-datasets" / "train_set" / "240825.1_train"
    ns_ev_root = args.notsofar_dir / "benchmark-datasets" / "eval_set" / "240825.1_eval_full_with_GT"
    ns_ev_s, ns_ev_m = collect_notsofar_eval_ids(ns_ev_root)
    sys.stdout.write(f"EVAL_GUARD_NOTSOFAR ns_ev_spks={len(ns_ev_s)} ns_ev_mtgs={len(ns_ev_m)}\n")
    sys.stdout.flush()

    ns_stats = stream_word_exact_notsofar(
        ns_tr_root,
        streamer,
        max_rows=args.max_notsofar,
        eval_speakers=ns_ev_s,
        eval_meetings=ns_ev_m,
        strip_tags=args.strip_tags,
        rng=rng,
    )
    sys.stdout.write(f"STREAMED_NOTSOFAR_OK {json.dumps(ns_stats)}\n")
    sys.stdout.flush()
    if args.stage_downloads:
        shutil.rmtree(args.notsofar_dir, ignore_errors=True)
        _purge_hf_cache()
    gc.collect()

    # 3. LibriSpeech: download -> verify test.clean disjointness -> synthesize & stream -> delete raw
    if args.stage_downloads:
        libri_root = args.libri_train_dir.parent.parent
        snapshot_download(
            repo_id="openslr/librispeech_asr",
            repo_type="dataset",
            local_dir=str(libri_root),
            allow_patterns=["all/train.clean.100/*.parquet", "all/test.clean/*.parquet"],
            max_workers=8,
        )
        _purge_hf_cache()

    libri_ev_s = collect_libri_eval_speakers(args.libri_eval_dirs)
    libri_tr_pool = load_librispeech_pool([args.libri_train_dir], max_utts_per_spk=35)
    assert set(libri_tr_pool).isdisjoint(libri_ev_s), "LibriSpeech speaker leak!"
    libri_counts = {1: 400, 2: 800, 3: 900, 4: 700, 5: 500, 6: 300}
    libri_written = 0
    for k, cnt in libri_counts.items():
        batch_rows = synthesize_conversational_libri_rows(
            libri_tr_pool,
            k_counts={k: cnt},
            rng=rng,
            split_tag="train_v4_rich",
            perturb_max=0.06,
        )
        for r in batch_rows:
            streamer.add(r, strip_tags=args.strip_tags)
        libri_written += len(batch_rows)
        del batch_rows
    del libri_tr_pool
    if args.stage_downloads:
        shutil.rmtree(args.libri_train_dir.parent.parent, ignore_errors=True)
        _purge_hf_cache()
    gc.collect()
    sys.stdout.write(f"STREAMED_LIBRI_OK rows={libri_written}\n")
    sys.stdout.flush()

    # 4. Stream 800 GSM8K general-retention rows
    gsm_rows = load_gsm8k_retention(800, rng)
    for r in gsm_rows:
        streamer.add(r, strip_tags=False)
    gsm_written = len(gsm_rows)
    del gsm_rows
    total_written = streamer.close()
    _purge_hf_cache()

    summary = {
        "train_rows": total_written,
        "train_ami": ami_stats,
        "train_notsofar": ns_stats,
        "train_libri": libri_written,
        "train_gsm8k": gsm_written,
        "num_shards": args.num_shards,
        "strip_tags": args.strip_tags,
        "speaker_overlap_check": "PASS_ZERO_LEAK",
    }
    (args.out_dir / "summary_v4_rich.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
