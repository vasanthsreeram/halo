"""Build clean studio single-speaker + A->B->A returning-speaker + heavy-overlap RLVR dataset and unseen test.clean benchmark.

Generates:
1. 4,000 clean studio RLVR training clips in `<out_dir>/train_aba/aba-00000.parquet`.. (exact Halo parquet schema):
   - 1,200 `libri_clean_1spk` (600 1-turn clean 3-15s clips + 600 2-3 turn same-speaker clips)
   - 1,200 `libri_aba_2spk` (600 spk1->spk2->spk1 + 600 spk1->spk2->spk1->spk2, low 0-15% + moderate 15-35% overlap)
   - 800 `libri_aba_3spk` (400 spk1->spk2->spk3->spk1 + 400 spk1->spk2->spk1->spk3)
   - 800 `libri_heavy_ov_2spk` (400 A->B + 400 A->B->A at 25-45% heavy overlap)
2. 200-clip unseen LibriSpeech `test.clean` studio benchmark (`seed=2026`) in `<out_dir>/eval_studio_test.parquet`:
   - 100 clean single-speaker `test.clean` clips (3-18s)
   - 100 clean 2-speaker studio mixes (50 low-overlap 0-15% + 50 heavy-overlap 25-45%, split 50 A->B + 50 A->B->A)
Verifies strictly 0 speaker overlap between training speakers and `test.clean` (`PASS_ZERO_LEAK`).
"""

import argparse
import json
import random
import shutil
import sys
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Audio, load_dataset
from huggingface_hub import HfApi, snapshot_download

from competition.build_diar_dataset import (
    BASE_PROMPT,
    TARGET_SR,
    count_overlaps,
    decode_flac_or_wav_bytes,
    encode_pcm16_wav,
    format_segments,
    normalize_text,
    write_parquet_shards,
)

PARQUET_SCHEMA = pa.schema(
    [
        ("messages", pa.string()),
        ("audios", pa.list_(pa.binary())),
        ("meta", pa.string()),
    ]
)

SpeakerPool = dict[str, list[tuple[np.ndarray, str]]]


def _as_float32_wav(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.int16:
        return (arr.astype(np.float32) / 32768.0).copy()
    return np.ascontiguousarray(arr, dtype=np.float32)


def _select_evenly_spaced_paths(paths: list[Path], max_shards: int) -> list[Path]:
    ordered = sorted(paths)
    if max_shards <= 0 or len(ordered) <= max_shards:
        return ordered
    if max_shards == 1:
        return [ordered[0]]
    idxs = [round(i * (len(ordered) - 1) / (max_shards - 1)) for i in range(max_shards)]
    seen: set[int] = set()
    picked: list[Path] = []
    for idx in idxs:
        if idx not in seen:
            seen.add(idx)
            picked.append(ordered[idx])
    return picked


def _select_evenly_spaced_names(names: list[str], prefix: str, max_shards: int) -> list[str]:
    matched = sorted(n for n in names if n.startswith(prefix) and n.endswith(".parquet"))
    if max_shards <= 0 or len(matched) <= max_shards:
        return matched
    if max_shards == 1:
        return [matched[0]]
    idxs = [round(i * (len(matched) - 1) / (max_shards - 1)) for i in range(max_shards)]
    seen: set[int] = set()
    picked: list[str] = []
    for idx in idxs:
        if idx not in seen:
            seen.add(idx)
            picked.append(matched[idx])
    return picked


def _extract_raw_audio_bytes(aud: object) -> bytes | None:
    if isinstance(aud, bytes):
        return aud
    if isinstance(aud, dict):
        raw = aud.get("bytes")
        if raw is not None:
            return raw
        path_val = aud.get("path")
        if path_val and Path(str(path_val)).is_file():
            return Path(str(path_val)).read_bytes()
    return None


def _decode_candidates_to_pool(
    candidates: list[tuple[str, bytes, str]],
    *,
    min_dur_sec: float,
    max_dur_sec: float,
    max_workers: int,
) -> SpeakerPool:
    def _decode_one(item: tuple[str, bytes, str]) -> tuple[str, np.ndarray, str] | None:
        spk, raw_bytes, clean = item
        wav = decode_flac_or_wav_bytes(raw_bytes)
        dur = wav.shape[0] / TARGET_SR
        if min_dur_sec <= dur <= max_dur_sec:
            pcm = np.clip(wav * 32767.0, -32768.0, 32767.0).astype(np.int16)
            return spk, pcm, clean
        return None

    pool: SpeakerPool = defaultdict(list)
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as ex:
        for res in ex.map(_decode_one, candidates):
            if res is not None:
                spk, pcm, clean = res
                pool[spk].append((pcm, clean))
    return {k: v for k, v in pool.items() if v}


def _collect_from_parquet_files(
    parquet_files: list[Path],
    *,
    max_short_per_spk: int,
    max_long_per_spk: int,
    short_word_cap: int = 18,
    min_words: int = 3,
    max_words: int = 55,
    seen_short: dict[str, int] | None = None,
    seen_long: dict[str, int] | None = None,
) -> tuple[list[tuple[str, bytes, str]], set[str]]:
    all_speakers: set[str] = set()
    candidates: list[tuple[str, bytes, str]] = []
    if seen_short is None:
        seen_short = defaultdict(int)
    if seen_long is None:
        seen_long = defaultdict(int)

    for fpath in parquet_files:
        table = pq.read_table(fpath, columns=["speaker_id", "audio", "text"])
        for spk_raw, aud, txt in zip(
            table["speaker_id"].to_pylist(),
            table["audio"].to_pylist(),
            table["text"].to_pylist(),
            strict=True,
        ):
            spk = str(spk_raw)
            all_speakers.add(spk)
            clean = normalize_text(txt)
            n_words = len(clean.split())
            if n_words < min_words or n_words > max_words:
                continue
            is_short = n_words <= short_word_cap
            if is_short:
                if max_short_per_spk > 0 and seen_short[spk] >= max_short_per_spk:
                    continue
            elif max_long_per_spk > 0 and seen_long[spk] >= max_long_per_spk:
                continue
            raw_bytes = _extract_raw_audio_bytes(aud)
            if raw_bytes is None:
                continue
            candidates.append((spk, raw_bytes, clean))
            if is_short:
                seen_short[spk] += 1
            else:
                seen_long[spk] += 1
        del table
    return candidates, all_speakers


def _collect_from_hf_split(
    split: str,
    *,
    max_short_per_spk: int,
    max_long_per_spk: int,
    short_word_cap: int = 18,
    min_words: int = 3,
    max_words: int = 55,
    seen_short: dict[str, int] | None = None,
    seen_long: dict[str, int] | None = None,
) -> tuple[list[tuple[str, bytes, str]], set[str]]:
    ds = load_dataset("openslr/librispeech_asr", "clean", split=split)
    ds = ds.cast_column("audio", Audio(decode=False))
    all_speakers: set[str] = set()
    candidates: list[tuple[str, bytes, str]] = []
    if seen_short is None:
        seen_short = defaultdict(int)
    if seen_long is None:
        seen_long = defaultdict(int)

    for row in ds:
        spk = str(row["speaker_id"])
        all_speakers.add(spk)
        clean = normalize_text(row["text"])
        n_words = len(clean.split())
        if n_words < min_words or n_words > max_words:
            continue
        is_short = n_words <= short_word_cap
        if is_short:
            if max_short_per_spk > 0 and seen_short[spk] >= max_short_per_spk:
                continue
        elif max_long_per_spk > 0 and seen_long[spk] >= max_long_per_spk:
            continue
        raw_bytes = _extract_raw_audio_bytes(row["audio"])
        if raw_bytes is None:
            continue
        candidates.append((spk, raw_bytes, clean))
        if is_short:
            seen_short[spk] += 1
        else:
            seen_long[spk] += 1
    return candidates, all_speakers


def load_clean_librispeech_pools(
    *,
    train_100_dir: Path,
    train_360_dir: Path,
    test_clean_dir: Path,
    clean360_shards: int = 16,
    max_utts_per_spk: int = 28,
    max_workers: int = 12,
) -> tuple[SpeakerPool, SpeakerPool, set[str], set[str]]:
    """Load LibriSpeech clean train (100+360) and test.clean pools from local `/vol` or HF Hub."""
    # 1. Load unseen test.clean (all utterances 1.0-18.0s, no per-speaker cap).
    test_parquets = sorted(test_clean_dir.glob("*.parquet")) if test_clean_dir.is_dir() else []
    if test_parquets:
        sys.stdout.write(f"LOAD_TEST_CLEAN source=local dir={test_clean_dir} shards={len(test_parquets)}\n")
        sys.stdout.flush()
        test_cands, test_all_spks = _collect_from_parquet_files(
            test_parquets,
            max_short_per_spk=0,
            max_long_per_spk=0,
            min_words=3,
            max_words=65,
        )
    else:
        sys.stdout.write("LOAD_TEST_CLEAN source=hf_hub repo=openslr/librispeech_asr config=clean split=test\n")
        sys.stdout.flush()
        test_cands, test_all_spks = _collect_from_hf_split(
            "test",
            max_short_per_spk=0,
            max_long_per_spk=0,
            min_words=3,
            max_words=65,
        )
    test_pool = _decode_candidates_to_pool(
        test_cands, min_dur_sec=1.0, max_dur_sec=18.0, max_workers=max_workers
    )
    del test_cands

    # 2. Load train.clean.100 + train.clean.360 (local `/vol` preferred, fallback to HF Hub).
    max_short = max(8, (max_utts_per_spk * 2) // 3)
    max_long = max(4, max_utts_per_spk - max_short)
    seen_short: dict[str, int] = defaultdict(int)
    seen_long: dict[str, int] = defaultdict(int)
    train_cands: list[tuple[str, bytes, str]] = []
    train_all_spks: set[str] = set()

    local_100 = sorted(train_100_dir.glob("*.parquet")) if train_100_dir.is_dir() else []
    local_360 = sorted(train_360_dir.glob("*.parquet")) if train_360_dir.is_dir() else []

    if local_100:
        sys.stdout.write(f"LOAD_TRAIN_100 source=local dir={train_100_dir} shards={len(local_100)}\n")
        sys.stdout.flush()
        c100, s100 = _collect_from_parquet_files(
            local_100,
            max_short_per_spk=max_short,
            max_long_per_spk=max_long,
            seen_short=seen_short,
            seen_long=seen_long,
        )
        train_cands.extend(c100)
        train_all_spks.update(s100)
    else:
        sys.stdout.write("LOAD_TRAIN_100 source=hf_hub repo=openslr/librispeech_asr config=clean split=train.100\n")
        sys.stdout.flush()
        c100, s100 = _collect_from_hf_split(
            "train.100",
            max_short_per_spk=max_short,
            max_long_per_spk=max_long,
            seen_short=seen_short,
            seen_long=seen_long,
        )
        train_cands.extend(c100)
        train_all_spks.update(s100)

    if local_360 and clean360_shards != 0:
        picked_360 = _select_evenly_spaced_paths(local_360, clean360_shards)
        sys.stdout.write(
            f"LOAD_TRAIN_360 source=local dir={train_360_dir} shards={len(picked_360)}/{len(local_360)}\n"
        )
        sys.stdout.flush()
        c360, s360 = _collect_from_parquet_files(
            picked_360,
            max_short_per_spk=max_short,
            max_long_per_spk=max_long,
            seen_short=seen_short,
            seen_long=seen_long,
        )
        train_cands.extend(c360)
        train_all_spks.update(s360)
    elif clean360_shards > 0:
        tmp_360 = Path(tempfile.mkdtemp(prefix="libri_clean360_"))
        try:
            repo_files = HfApi().list_repo_files("openslr/librispeech_asr", repo_type="dataset")
            shard_names = _select_evenly_spaced_names(repo_files, "all/train.clean.360/", clean360_shards)
            if shard_names:
                sys.stdout.write(
                    f"LOAD_TRAIN_360 source=hf_hub shards={len(shard_names)} tmp={tmp_360}\n"
                )
                sys.stdout.flush()
                snapshot_download(
                    repo_id="openslr/librispeech_asr",
                    repo_type="dataset",
                    local_dir=str(tmp_360),
                    allow_patterns=shard_names,
                    max_workers=8,
                )
                dl_files = sorted((tmp_360 / "all" / "train.clean.360").glob("*.parquet"))
                c360, s360 = _collect_from_parquet_files(
                    dl_files,
                    max_short_per_spk=max_short,
                    max_long_per_spk=max_long,
                    seen_short=seen_short,
                    seen_long=seen_long,
                )
                train_cands.extend(c360)
                train_all_spks.update(s360)
        except Exception as exc:
            sys.stdout.write(f"LOAD_TRAIN_360_WARN fallback=train100_only err={exc}\n")
            sys.stdout.flush()
        finally:
            shutil.rmtree(tmp_360, ignore_errors=True)

    # Strict speaker disjointness verification before decoding or writing any clip.
    overlap = train_all_spks & test_all_spks
    if overlap:
        raise AssertionError(
            f"FAIL_SPEAKER_LEAK overlap_count={len(overlap)} sample={sorted(overlap)[:10]}"
        )

    train_pool = _decode_candidates_to_pool(
        train_cands, min_dur_sec=1.0, max_dur_sec=16.0, max_workers=max_workers
    )
    del train_cands
    assert set(train_pool).isdisjoint(test_all_spks), "FAIL_SPEAKER_LEAK post-decode"
    sys.stdout.write(
        f"PASS_ZERO_LEAK train_speakers={len(train_pool)} test_clean_speakers={len(test_pool)} "
        f"train_all_spks={len(train_all_spks)} test_all_spks={len(test_all_spks)} overlap=0\n"
    )
    sys.stdout.flush()
    return train_pool, test_pool, train_all_spks, test_all_spks


def compute_overlap_ratio(segments: list[dict]) -> float:
    """Compute exact fraction of active speech duration with >=2 distinct speakers talking simultaneously."""
    events: list[tuple[float, int, str]] = []
    for seg in segments:
        s0 = float(seg["start"])
        s1 = float(seg["end"])
        if s1 > s0:
            events.append((s0, 1, str(seg["speaker"])))
            events.append((s1, -1, str(seg["speaker"])))
    if not events:
        return 0.0
    events.sort(key=lambda x: (x[0], x[1]))
    active: dict[str, int] = defaultdict(int)
    union_sec = 0.0
    overlap_sec = 0.0
    prev_t = events[0][0]
    for t, delta, spk in events:
        dt = t - prev_t
        if dt > 0.0:
            n_active = len(active)
            if n_active >= 1:
                union_sec += dt
            if n_active >= 2:
                overlap_sec += dt
        active[spk] += delta
        if active[spk] <= 0:
            active.pop(spk, None)
        prev_t = t
    return overlap_sec / max(1e-6, union_sec)


def _schedule_for_u(
    turn_spks: list[str],
    turn_durs: list[float],
    *,
    u: float,
    t0: float,
    seq_gaps: list[float],
    min_step_sec: float = 0.35,
    same_spk_gap_sec: float = 0.25,
    max_simultaneous: int = 2,
) -> list[tuple[float, float]]:
    """Place turns chronologically given overlap aggressiveness u in [0.0, 1.0]."""
    placed: list[tuple[str, float, float]] = []
    last_end_by_spk: dict[str, float] = {}
    for idx, (spk, dur) in enumerate(zip(turn_spks, turn_durs, strict=True)):
        if idx == 0:
            start = t0
        else:
            prev_start, prev_end = placed[-1][1], placed[-1][2]
            seq_start = prev_end + seq_gaps[idx - 1]
            min_start = prev_start + min_step_sec
            if spk in last_end_by_spk:
                min_start = max(min_start, last_end_by_spk[spk] + same_spk_gap_sec)
            seq_start = max(seq_start, min_start)
            start = seq_start * (1.0 - u) + min_start * u
            # Respect max simultaneous speakers constraint cleanly.
            while sum(1 for _ps, ps0, ps1 in placed if ps0 <= start < ps1) >= max_simultaneous:
                earliest_end = min(ps1 for _ps, ps0, ps1 in placed if ps0 <= start < ps1)
                start = max(start, earliest_end + 0.05)
        end = start + dur
        placed.append((spk, start, end))
        last_end_by_spk[spk] = end
    return [(s0, s1) for _spk, s0, s1 in placed]


def place_turns_with_target_overlap(
    turn_spks: list[str],
    turn_durs: list[float],
    *,
    ov_min: float,
    ov_max: float,
    rng: random.Random,
    max_clip_sec: float = 22.0,
    max_simultaneous: int = 2,
) -> tuple[list[tuple[float, float]], float] | None:
    """Solve turn start times via 1D bisection so exact overlap_ratio lands in [ov_min, ov_max]."""
    t0 = rng.uniform(0.10, 0.35)
    seq_gaps = [rng.uniform(0.10, 0.42) for _ in range(max(0, len(turn_spks) - 1))]

    def _eval_u(u_val: float) -> tuple[list[tuple[float, float]], float]:
        spans = _schedule_for_u(
            turn_spks,
            turn_durs,
            u=u_val,
            t0=t0,
            seq_gaps=seq_gaps,
            max_simultaneous=max_simultaneous,
        )
        segs = [
            {"speaker": spk, "start": s0, "end": s1}
            for spk, (s0, s1) in zip(turn_spks, spans, strict=True)
        ]
        return spans, compute_overlap_ratio(segs)

    # Pure sequential clips allowed when ov_min == 0.0 (about 35% of low-overlap clips).
    if ov_min <= 0.0 and rng.random() < 0.35:
        spans, ratio = _eval_u(0.0)
        if max(s1 for _s0, s1 in spans) + 0.25 <= max_clip_sec and ov_min <= ratio <= ov_max:
            return spans, ratio
        return None

    spans_hi, ratio_hi = _eval_u(1.0)
    if ratio_hi < ov_min:
        return None

    target = rng.uniform(ov_min, min(ov_max, ratio_hi))
    lo, hi = 0.0, 1.0
    best_spans, best_ratio = spans_hi, ratio_hi
    best_err = abs(ratio_hi - target)
    for _ in range(16):
        mid = 0.5 * (lo + hi)
        spans_m, ratio_m = _eval_u(mid)
        err = abs(ratio_m - target)
        if err < best_err:
            best_err = err
            best_spans, best_ratio = spans_m, ratio_m
        if ratio_m < target:
            lo = mid
        else:
            hi = mid

    if not (ov_min - 1e-4 <= best_ratio <= ov_max + 1e-4):
        return None
    if max(s1 for _s0, s1 in best_spans) + 0.25 > max_clip_sec:
        return None
    # Verify strictly ascending start times so format_segments keeps exact speaker pattern.
    for i in range(1, len(best_spans)):
        if best_spans[i][0] <= best_spans[i - 1][0] + 0.05:
            return None
    return best_spans, best_ratio


def _pick_utterance(
    utts: list[tuple[np.ndarray, str]],
    used_idxs: set[int],
    *,
    min_dur: float,
    max_dur: float,
    max_words: int,
    rng: random.Random,
) -> tuple[int, np.ndarray, str] | None:
    elig = [
        i
        for i, (w, txt) in enumerate(utts)
        if i not in used_idxs and min_dur <= (w.shape[0] / TARGET_SR) <= max_dur and len(txt.split()) <= max_words
    ]
    if not elig:
        elig = [
            i
            for i, (w, txt) in enumerate(utts)
            if i not in used_idxs and min_dur <= (w.shape[0] / TARGET_SR) <= (max_dur + 1.5) and len(txt.split()) <= max_words + 6
        ]
    if not elig:
        return None
    pick = rng.choice(elig)
    wav_raw, txt = utts[pick]
    return pick, _as_float32_wav(wav_raw), txt


def _mix_and_pack_row(
    placed_turns: list[tuple[str, np.ndarray, str, float, float]],
    *,
    rng: random.Random,
    source: str,
    split_tag: str,
    meeting_id: str,
    turn_pattern: str,
    overlap_bucket: str,
    benchmark_group: str = "",
    max_target_chars: int = 720,
    max_total_words: int = 95,
) -> dict | None:
    """Mix clean studio waveforms with consistent per-speaker RMS and pack into Halo parquet schema."""
    unique_spks = list(dict.fromkeys(t[0] for t in placed_turns))
    spk_base_rms = {s: 0.085 * (10.0 ** (rng.uniform(-3.0, 3.0) / 20.0)) for s in unique_spks}

    total_sec = max(t[4] for t in placed_turns) + rng.uniform(0.15, 0.30)
    total_samples = int(round(total_sec * TARGET_SR))
    mix = np.zeros(total_samples, dtype=np.float32)

    segs: list[dict] = []
    for spk, wav, txt, t0, t1 in placed_turns:
        rms = float(np.sqrt(np.mean(wav * wav)) + 1e-8)
        jitter = 10.0 ** (rng.uniform(-1.0, 1.0) / 20.0)
        scaled = wav * ((spk_base_rms[spk] * jitter) / rms)
        s0 = int(round(t0 * TARGET_SR))
        s1 = min(total_samples, s0 + scaled.shape[0])
        if s1 <= s0:
            return None
        mix[s0:s1] += scaled[: s1 - s0]
        segs.append({"speaker": spk, "start": round(t0, 2), "end": round(t1, 2), "text": txt})

    peak = float(np.max(np.abs(mix)) + 1e-8)
    if peak > 0.92:
        mix = mix * (0.92 / peak)

    target_text, _spk_map, norm_segs = format_segments(segs)
    if len(norm_segs) != len(placed_turns):
        return None
    total_words = sum(len(s["text"].split()) for s in norm_segs)
    if len(target_text) > max_target_chars or total_words > max_total_words:
        return None

    ov_ratio = compute_overlap_ratio(norm_segs)
    meta_dict: dict = {
        "source": source,
        "split": split_tag,
        "meeting_id": meeting_id,
        "duration_sec": round(total_samples / TARGET_SR, 2),
        "num_speakers": len({s["speaker"] for s in norm_segs}),
        "num_turns": len(norm_segs),
        "num_overlaps": count_overlaps(norm_segs),
        "overlap_ratio": round(ov_ratio, 4),
        "overlap_bucket": overlap_bucket,
        "turn_pattern": turn_pattern,
        "speaker_ids": unique_spks,
        "carryover": False,
        "segments": norm_segs,
    }
    if benchmark_group:
        meta_dict["benchmark_group"] = benchmark_group

    return {
        "messages": [
            {"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": BASE_PROMPT}]},
            {"role": "assistant", "content": target_text},
        ],
        "audios": [encode_pcm16_wav(mix)],
        "meta": json.dumps(meta_dict),
    }


def synthesize_clean_single_speaker_rows(
    pool: SpeakerPool,
    *,
    count: int,
    rng: random.Random,
    source: str,
    split_tag: str,
    multi_turn_fraction: float = 0.50,
    min_single_dur: float = 3.0,
    max_single_dur: float = 15.0,
    max_clip_sec: float = 20.0,
    benchmark_group: str = "",
    balanced_speakers: bool = False,
    max_target_chars: int = 720,
    max_total_words: int = 95,
) -> list[dict]:
    """Synthesize clean studio 1-speaker rows (mix of 1-turn and 2-3 turn same-speaker utterances)."""
    speakers = sorted(pool.keys())
    if not speakers or count <= 0:
        return []

    n_multi = int(round(count * multi_turn_fraction))
    n_single = count - n_multi
    turn_targets = [1] * n_single + [2 if i < (n_multi // 2) else 3 for i in range(n_multi)]
    rng.shuffle(turn_targets)

    # Balanced round-robin speaker order for benchmark sets.
    spk_order: list[str] = []
    if balanced_speakers:
        while len(spk_order) < count * 3:
            block = list(speakers)
            rng.shuffle(block)
            spk_order.extend(block)
    spk_cursor = 0
    global_used: dict[str, set[int]] = defaultdict(set)

    rows: list[dict] = []
    for target_turns in turn_targets:
        built: dict | None = None
        for _attempt in range(40):
            if balanced_speakers:
                spk = spk_order[spk_cursor % len(spk_order)]
                spk_cursor += 1
            else:
                spk = rng.choice(speakers)
            utts = pool[spk]
            used_local = set(global_used[spk]) if balanced_speakers else set()
            if len(utts) - len(used_local) < target_turns:
                used_local = set()

            placed: list[tuple[str, np.ndarray, str, float, float]] = []
            picked_idxs: list[int] = []
            cursor = rng.uniform(0.10, 0.30)
            ok = True
            for _t in range(target_turns):
                if target_turns == 1:
                    res = _pick_utterance(
                        utts,
                        used_local,
                        min_dur=min_single_dur,
                        max_dur=max_single_dur,
                        max_words=max_total_words,
                        rng=rng,
                    )
                else:
                    res = _pick_utterance(
                        utts,
                        used_local,
                        min_dur=1.2,
                        max_dur=5.5,
                        max_words=24,
                        rng=rng,
                    )
                if res is None:
                    ok = False
                    break
                p_idx, wav, txt = res
                dur = wav.shape[0] / TARGET_SR
                if cursor + dur + 0.25 > max_clip_sec:
                    ok = False
                    break
                placed.append((spk, wav, txt, cursor, cursor + dur))
                used_local.add(p_idx)
                picked_idxs.append(p_idx)
                cursor = cursor + dur + rng.uniform(0.25, 0.95)
            if not ok or len(placed) != target_turns:
                continue

            pattern = "A" if target_turns == 1 else f"1spk_{target_turns}turn"
            row = _mix_and_pack_row(
                placed,
                rng=rng,
                source=source,
                split_tag=split_tag,
                meeting_id=f"{source}_{split_tag}_{len(rows):05d}",
                turn_pattern=pattern,
                overlap_bucket="none",
                benchmark_group=benchmark_group,
                max_target_chars=max_target_chars,
                max_total_words=max_total_words,
            )
            if row is not None:
                if balanced_speakers:
                    global_used[spk].update(picked_idxs)
                built = row
                break
        if built is not None:
            rows.append(built)
    if len(rows) < count:
        raise RuntimeError(f"Under-generated {source}/{split_tag}: got {len(rows)}/{count}")
    return rows


def synthesize_pattern_mix_rows(
    pool: SpeakerPool,
    *,
    count: int,
    pattern_slots: list[int],
    turn_pattern_label: str,
    ov_min: float,
    ov_max: float,
    overlap_bucket: str,
    rng: random.Random,
    source: str,
    split_tag: str,
    benchmark_group: str = "",
    max_turn_dur: float = 5.5,
    max_words_per_turn: int = 22,
    max_clip_sec: float = 22.0,
    max_target_chars: int = 720,
    max_total_words: int = 95,
) -> list[dict]:
    """Synthesize clean multi-speaker studio mixes following an exact speaker-slot pattern and overlap range."""
    n_spk = len(set(pattern_slots))
    min_utts_needed = Counter(pattern_slots)
    max_need = max(min_utts_needed.values())
    eligible_speakers = sorted(s for s, utts in pool.items() if len(utts) >= max_need)
    if len(eligible_speakers) < n_spk or count <= 0:
        return []

    expected_spk_seq = [f"spk{slot + 1}" for slot in pattern_slots]
    rows: list[dict] = []
    attempts = 0
    max_attempts = max(count * 30, 300)

    while len(rows) < count and attempts < max_attempts:
        attempts += 1
        chosen = rng.sample(eligible_speakers, n_spk)
        turn_spks: list[str] = []
        turn_wavs: list[np.ndarray] = []
        turn_txts: list[str] = []
        turn_durs: list[float] = []
        used_by_spk: dict[str, set[int]] = defaultdict(set)
        ok = True

        for slot in pattern_slots:
            spk = chosen[slot]
            res = _pick_utterance(
                pool[spk],
                used_by_spk[spk],
                min_dur=1.4,
                max_dur=max_turn_dur,
                max_words=max_words_per_turn,
                rng=rng,
            )
            if res is None:
                ok = False
                break
            p_idx, wav, txt = res
            used_by_spk[spk].add(p_idx)
            turn_spks.append(spk)
            turn_wavs.append(wav)
            turn_txts.append(txt)
            turn_durs.append(wav.shape[0] / TARGET_SR)
        if not ok:
            continue

        placed_res = place_turns_with_target_overlap(
            turn_spks,
            turn_durs,
            ov_min=ov_min,
            ov_max=ov_max,
            rng=rng,
            max_clip_sec=max_clip_sec,
            max_simultaneous=2 if n_spk <= 2 else 3,
        )
        if placed_res is None:
            continue
        spans, _ratio = placed_res

        placed_turns = [
            (spk, wav, txt, s0, s1)
            for spk, wav, txt, (s0, s1) in zip(turn_spks, turn_wavs, turn_txts, spans, strict=True)
        ]
        row = _mix_and_pack_row(
            placed_turns,
            rng=rng,
            source=source,
            split_tag=split_tag,
            meeting_id=f"{source}_{turn_pattern_label}_{overlap_bucket}_{len(rows):05d}",
            turn_pattern=turn_pattern_label,
            overlap_bucket=overlap_bucket,
            benchmark_group=benchmark_group,
            max_target_chars=max_target_chars,
            max_total_words=max_total_words,
        )
        if row is None:
            continue

        meta = json.loads(row["meta"])
        actual_seq = [s["speaker"] for s in meta["segments"]]
        if actual_seq != expected_spk_seq:
            continue
        if not (ov_min - 0.01 <= float(meta["overlap_ratio"]) <= ov_max + 0.01):
            continue
        rows.append(row)

    if len(rows) < count:
        raise RuntimeError(
            f"Under-generated {source}/{turn_pattern_label}/{overlap_bucket}: got {len(rows)}/{count}"
        )
    return rows


def build_clean_aba_train_rows(
    train_pool: SpeakerPool,
    *,
    rng: random.Random,
    n_clean_1spk: int = 1200,
    n_aba_2spk: int = 1200,
    n_aba_3spk: int = 800,
    n_heavy_ov_2spk: int = 800,
) -> list[dict]:
    """Build the 4,000-clip clean studio + A->B->A + heavy-overlap RLVR training dataset."""
    rows: list[dict] = []

    # 1. 1,200 libri_clean_1spk (half 1-turn, half 2-3 turn same-speaker).
    rows.extend(
        synthesize_clean_single_speaker_rows(
            train_pool,
            count=n_clean_1spk,
            rng=rng,
            source="libri_clean_1spk",
            split_tag="train_aba",
            multi_turn_fraction=0.50,
            min_single_dur=3.0,
            max_single_dur=15.0,
            max_clip_sec=20.0,
        )
    )

    # 2. 1,200 libri_aba_2spk (600 ABA + 600 ABAB; low 0-15% + moderate 15-35%).
    n_aba = n_aba_2spk // 2
    n_abab = n_aba_2spk - n_aba
    for label, slots, sub_n in (("ABA", [0, 1, 0], n_aba), ("ABAB", [0, 1, 0, 1], n_abab)):
        n_low = sub_n // 2
        n_mod = sub_n - n_low
        rows.extend(
            synthesize_pattern_mix_rows(
                train_pool,
                count=n_low,
                pattern_slots=slots,
                turn_pattern_label=label,
                ov_min=0.0,
                ov_max=0.15,
                overlap_bucket="low_overlap",
                rng=rng,
                source="libri_aba_2spk",
                split_tag="train_aba",
                max_turn_dur=5.2,
                max_words_per_turn=20,
            )
        )
        rows.extend(
            synthesize_pattern_mix_rows(
                train_pool,
                count=n_mod,
                pattern_slots=slots,
                turn_pattern_label=label,
                ov_min=0.15,
                ov_max=0.35,
                overlap_bucket="moderate_overlap",
                rng=rng,
                source="libri_aba_2spk",
                split_tag="train_aba",
                max_turn_dur=5.2,
                max_words_per_turn=20,
            )
        )

    # 3. 800 libri_aba_3spk (400 ABCA + 400 ABAC; low 0-15% + moderate 15-35%).
    n_abca = n_aba_3spk // 2
    n_abac = n_aba_3spk - n_abca
    for label, slots, sub_n in (("ABCA", [0, 1, 2, 0], n_abca), ("ABAC", [0, 1, 0, 2], n_abac)):
        n_low = int(round(sub_n * 0.45))
        n_mod = sub_n - n_low
        rows.extend(
            synthesize_pattern_mix_rows(
                train_pool,
                count=n_low,
                pattern_slots=slots,
                turn_pattern_label=label,
                ov_min=0.0,
                ov_max=0.15,
                overlap_bucket="low_overlap",
                rng=rng,
                source="libri_aba_3spk",
                split_tag="train_aba",
                max_turn_dur=4.8,
                max_words_per_turn=18,
            )
        )
        rows.extend(
            synthesize_pattern_mix_rows(
                train_pool,
                count=n_mod,
                pattern_slots=slots,
                turn_pattern_label=label,
                ov_min=0.15,
                ov_max=0.35,
                overlap_bucket="moderate_overlap",
                rng=rng,
                source="libri_aba_3spk",
                split_tag="train_aba",
                max_turn_dur=4.8,
                max_words_per_turn=18,
            )
        )

    # 4. 800 libri_heavy_ov_2spk (25-45% heavy overlap, half A->B + half A->B->A).
    n_ab_heavy = n_heavy_ov_2spk // 2
    n_aba_heavy = n_heavy_ov_2spk - n_ab_heavy
    for label, slots, sub_n in (("AB", [0, 1], n_ab_heavy), ("ABA", [0, 1, 0], n_aba_heavy)):
        rows.extend(
            synthesize_pattern_mix_rows(
                train_pool,
                count=sub_n,
                pattern_slots=slots,
                turn_pattern_label=label,
                ov_min=0.25,
                ov_max=0.45,
                overlap_bucket="heavy_overlap",
                rng=rng,
                source="libri_heavy_ov_2spk",
                split_tag="train_aba",
                max_turn_dur=5.8,
                max_words_per_turn=22,
            )
        )

    rng.shuffle(rows)
    return rows


def build_eval_studio_test_rows(
    test_pool: SpeakerPool,
    *,
    seed: int = 2026,
    n_eval_1spk: int = 100,
    n_eval_2spk: int = 100,
) -> list[dict]:
    """Build exact 200-clip unseen LibriSpeech test.clean studio benchmark (100 1-spk + 100 2-spk)."""
    rng = random.Random(seed)
    rows: list[dict] = []

    # Test A: 100 single-speaker test.clean clips (3-18s, balanced across all 40 test.clean speakers).
    rows.extend(
        synthesize_clean_single_speaker_rows(
            test_pool,
            count=n_eval_1spk,
            rng=rng,
            source="test_clean_1spk",
            split_tag="test_clean",
            multi_turn_fraction=0.0,
            min_single_dur=3.0,
            max_single_dur=18.0,
            max_clip_sec=20.0,
            benchmark_group="test_a_1spk",
            balanced_speakers=True,
            max_target_chars=1200,
            max_total_words=130,
        )
    )

    # Test B: 100 clean 2-speaker studio mixes: 50 low-overlap (0-15%) + 50 heavy-overlap (25-45%),
    # balanced 2x2 across 50 2-turn (A->B) and 50 3-turn (A->B->A).
    q1 = n_eval_2spk // 4
    q2 = n_eval_2spk // 4
    q3 = n_eval_2spk // 4
    q4 = n_eval_2spk - (q1 + q2 + q3)
    specs = [
        ("2turn_AB", [0, 1], "low_overlap", 0.0, 0.15, q1),
        ("3turn_ABA", [0, 1, 0], "low_overlap", 0.0, 0.15, q2),
        ("2turn_AB", [0, 1], "heavy_overlap", 0.25, 0.45, q3),
        ("3turn_ABA", [0, 1, 0], "heavy_overlap", 0.25, 0.45, q4),
    ]
    for label, slots, ov_bucket, ov_min, ov_max, sub_n in specs:
        rows.extend(
            synthesize_pattern_mix_rows(
                test_pool,
                count=sub_n,
                pattern_slots=slots,
                turn_pattern_label=label,
                ov_min=ov_min,
                ov_max=ov_max,
                overlap_bucket=ov_bucket,
                rng=rng,
                source="test_clean_2spk",
                split_tag="test_clean",
                benchmark_group="test_b_2spk",
                max_turn_dur=6.0,
                max_words_per_turn=24,
                max_clip_sec=22.0,
                max_target_chars=1000,
                max_total_words=110,
            )
        )

    return rows


def write_single_parquet(rows: list[dict], out_path: Path) -> Path:
    """Write rows into a single Halo-schema zstd Parquet file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "messages": [json.dumps(r["messages"]) for r in rows],
            "audios": [r["audios"] for r in rows],
            "meta": [r["meta"] for r in rows],
        },
        schema=PARQUET_SCHEMA,
    )
    pq.write_table(table, out_path, compression="zstd")
    return out_path


def _summarize_rows(rows: list[dict]) -> dict:
    by_source: Counter[str] = Counter()
    by_pattern: Counter[str] = Counter()
    by_ov_bucket: Counter[str] = Counter()
    durs: list[float] = []
    ov_ratios: list[float] = []
    for r in rows:
        meta = json.loads(r["meta"])
        by_source[str(meta.get("source", "unknown"))] += 1
        by_pattern[str(meta.get("turn_pattern", "unknown"))] += 1
        by_ov_bucket[str(meta.get("overlap_bucket", "unknown"))] += 1
        durs.append(float(meta.get("duration_sec", 0.0)))
        if int(meta.get("num_speakers", 0)) >= 2:
            ov_ratios.append(float(meta.get("overlap_ratio", 0.0)))
    return {
        "n": len(rows),
        "by_source": dict(sorted(by_source.items())),
        "by_pattern": dict(sorted(by_pattern.items())),
        "by_overlap_bucket": dict(sorted(by_ov_bucket.items())),
        "mean_duration_sec": round(float(np.mean(durs)), 2) if durs else 0.0,
        "mean_multi_overlap_ratio": round(float(np.mean(ov_ratios)), 4) if ov_ratios else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--libri-root", type=Path, default=Path("/vol/data/hf_librispeech"))
    parser.add_argument("--train-clean-100-dir", type=Path, default=None)
    parser.add_argument("--train-clean-360-dir", type=Path, default=None)
    parser.add_argument("--test-clean-dir", type=Path, default=None)
    parser.add_argument("--clean360-shards", type=int, default=16)
    parser.add_argument("--max-utts-per-spk", type=int, default=28)
    parser.add_argument("--num-shards", type=int, default=4)
    parser.add_argument("--n-clean-1spk", type=int, default=1200)
    parser.add_argument("--n-aba-2spk", type=int, default=1200)
    parser.add_argument("--n-aba-3spk", type=int, default=800)
    parser.add_argument("--n-heavy-ov-2spk", type=int, default=800)
    parser.add_argument("--n-eval-1spk", type=int, default=100)
    parser.add_argument("--n-eval-2spk", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--eval-seed", type=int, default=2026)
    parser.add_argument("--max-workers", type=int, default=12)
    args = parser.parse_args()

    t0 = time.time()
    train_100_dir = args.train_clean_100_dir or (args.libri_root / "all" / "train.clean.100")
    train_360_dir = args.train_clean_360_dir or (args.libri_root / "all" / "train.clean.360")
    test_clean_dir = args.test_clean_dir or (args.libri_root / "all" / "test.clean")

    train_pool, test_pool, train_all_spks, test_all_spks = load_clean_librispeech_pools(
        train_100_dir=train_100_dir,
        train_360_dir=train_360_dir,
        test_clean_dir=test_clean_dir,
        clean360_shards=args.clean360_shards,
        max_utts_per_spk=args.max_utts_per_spk,
        max_workers=args.max_workers,
    )

    train_rng = random.Random(args.seed)
    train_rows = build_clean_aba_train_rows(
        train_pool,
        rng=train_rng,
        n_clean_1spk=args.n_clean_1spk,
        n_aba_2spk=args.n_aba_2spk,
        n_aba_3spk=args.n_aba_3spk,
        n_heavy_ov_2spk=args.n_heavy_ov_2spk,
    )
    shard_size = max(1, (len(train_rows) + max(1, args.num_shards) - 1) // max(1, args.num_shards))
    train_dir = args.out_dir / "train_aba"
    written_shards = write_parquet_shards(train_rows, train_dir, prefix="aba", shard_size=shard_size)

    eval_rows = build_eval_studio_test_rows(
        test_pool,
        seed=args.eval_seed,
        n_eval_1spk=args.n_eval_1spk,
        n_eval_2spk=args.n_eval_2spk,
    )
    eval_path = write_single_parquet(eval_rows, args.out_dir / "eval_studio_test.parquet")

    manifest = {
        "zero_leak_verified": True,
        "train_speakers": len(train_pool),
        "test_clean_speakers": len(test_pool),
        "train_all_speakers": len(train_all_spks),
        "test_all_speakers": len(test_all_spks),
        "speaker_overlap": 0,
        "seed": args.seed,
        "eval_seed": args.eval_seed,
        "train_dir": str(train_dir),
        "train_shards": [str(p) for p in written_shards],
        "eval_parquet": str(eval_path),
        "train_summary": _summarize_rows(train_rows),
        "eval_summary": _summarize_rows(eval_rows),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    manifest_path = args.out_dir / "build_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    sys.stdout.write(f"CLEAN_ABA_BUILD_DONE {json.dumps(manifest)}\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
