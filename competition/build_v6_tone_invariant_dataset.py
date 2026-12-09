"""Build v6.1 formant-preserving balanced compact + multi-turn speaker-disjoint dataset (~31k rows, 28 zstd shards).

Streaming O(1)-RAM (<2 GB peak RAM) and staged-download (<18 GB peak disk) pipeline:
1. 10,000 Real AMI SDM rows: adaptive non-cut windows (75% ov / 25% clean), 35% formant-preserving turn-level
   loudness/EQ/reverb shifts, stripped markup tags, strict zero overlap against AMI test speakers & meetings.
2. 10,000 Real 4-Mic NOTSOFAR rows: word-exact timestamps, 35% formant-preserving turn-level loudness/EQ/reverb shifts,
   stripped markup tags, strict zero overlap against NOTSOFAR eval speakers & meetings.
3. 10,000 Balanced LibriSpeech rows ({1:1400, 2:2400, 3:2400, 4:2200, 5:1600}) streamed across
   train.clean.100 + train.clean.360 (10 evenly-spaced shards) + train.other.500 (10 evenly-spaced shards), verifying
   zero overlap with test.clean & test.other speakers:
   - For k in {2,3,4,5}, 50% (--compact-libri-ratio) are compact k-turn overlapping mixtures (1 turn/spk, 5-14s,
     matching clean-eval duration/turn distribution) with 0% tone shift and natural distinct voices (hard_f0_prob=0.15).
   - The other 50% of k in {2,3,4,5} plus 100% of k=1 (1,400 multi-turn anti-split monologues) are multi-turn
     returning-speaker mixtures (avg_turns_per_spk >= 2.0, hard_f0_prob=0.25, returning_tone_prob=0.45 using 100%
     formant-preserving loudness/EQ/reverb shifts).
4. 1,000 GSM8K general-retention rows.
"""

import argparse
import gc
import glob
import json
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, snapshot_download

from competition.build_clean_v3_dataset import load_gsm8k_retention
from competition.build_diar_dataset import (
    BASE_PROMPT,
    CARRYOVER_PROMPT_TMPL,
    TARGET_SR,
    count_overlaps,
    decode_flac_or_wav_bytes,
    encode_pcm16_wav,
    format_segments,
    load_ami_asr_by_meeting,
    match_diar_row_to_meeting,
    normalize_text,
    speed_perturb_1d,
)
from competition.build_rich_meetings_v4_dataset import (
    collect_libri_eval_speakers,
    collect_notsofar_eval_ids,
)
from competition.tone_augment import (
    apply_turn_tone_shift,
    augment_clip_intra_speaker_turns,
    estimate_median_f0,
)

TAG_RE = re.compile(r"\b(filllaugh|fill|laugh|unknown|inaudible)\b", re.IGNORECASE)
PARQUET_SCHEMA = pa.schema(
    [
        ("messages", pa.string()),
        ("audios", pa.list_(pa.binary())),
        ("meta", pa.string()),
    ]
)

DEFAULT_LIBRI_K_COUNTS = {1: 1400, 2: 2400, 3: 2400, 4: 2200, 5: 1600}


def strip_markup_tags(text: str) -> str:
    """Remove AMI/NOTSOFAR non-speech markup tokens while preserving clean transcript words."""
    return re.sub(r"\s+", " ", TAG_RE.sub(" ", text or "")).strip()


def _strip_tags_from_row(row: dict) -> dict | None:
    """Strip markup tags consistently from assistant messages and meta['segments']."""
    if not row.get("audios"):
        return row
    meta = json.loads(row["meta"])
    segs = meta.get("segments")
    if isinstance(segs, list):
        clean_segs = []
        for s in segs:
            txt = strip_markup_tags(s.get("text", ""))
            if txt:
                ns = dict(s)
                ns["text"] = txt
                clean_segs.append(ns)
        if not clean_segs:
            return None
        meta["segments"] = clean_segs
        meta["num_speakers"] = len({s["speaker"] for s in clean_segs})
        meta["num_overlaps"] = count_overlaps(clean_segs)
        row["meta"] = json.dumps(meta)

    for m in row["messages"]:
        if m["role"] == "assistant":
            out_lines = []
            for ln in m["content"].splitlines():
                mm = re.match(r"^(\[[^\]]+\]\s*<spk\d+>\s*)(.*)$", ln.strip())
                if mm:
                    body = strip_markup_tags(mm.group(2))
                    if body:
                        out_lines.append(mm.group(1) + body)
                elif ln.strip():
                    out_lines.append(ln.strip())
            if not out_lines:
                return None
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

    def add(self, row: dict, strip_tags: bool = True) -> bool:
        if strip_tags:
            cleaned = _strip_tags_from_row(row)
            if cleaned is None:
                return False
            row = cleaned
        idx = self.rng.randrange(self.num_shards)
        buf = self.buffers[idx]
        buf.append(row)
        if len(buf) >= self.flush_every:
            self._flush_shard(idx)
        return True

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


def _purge_hf_cache() -> None:
    for p in (Path.home() / ".cache" / "huggingface", Path("/root/.cache/huggingface")):
        if p.exists():
            shutil.rmtree(p, ignore_errors=True)


def _as_float32_wav(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.int16:
        return (arr.astype(np.float32) / 32768.0).copy()
    return np.ascontiguousarray(arr, dtype=np.float32)


def load_librispeech_pool_compact(
    parquet_dirs: list[Path],
    *,
    eval_speakers: set[str],
    max_utts_per_spk: int = 20,
    max_workers: int = 12,
    min_dur_sec: float = 0.9,
    max_dur_sec: float = 7.5,
) -> dict[str, list[tuple[np.ndarray, str]]]:
    """Load LibriSpeech utterances stored as compact int16 arrays (~50% RAM) with strict eval-speaker exclusion."""
    candidates: list[tuple[str, bytes, str]] = []
    seen_per_spk: dict[str, int] = defaultdict(int)
    for d in parquet_dirs:
        if not d.exists():
            continue
        for fpath in sorted(d.glob("*.parquet")):
            table = pq.read_table(fpath, columns=["speaker_id", "audio", "text"])
            for spk_raw, aud, txt in zip(
                table["speaker_id"].to_pylist(),
                table["audio"].to_pylist(),
                table["text"].to_pylist(),
                strict=True,
            ):
                spk = str(spk_raw)
                if spk in eval_speakers:
                    raise AssertionError(f"LibriSpeech eval speaker leak: {spk}")
                if seen_per_spk[spk] >= max_utts_per_spk:
                    continue
                clean = normalize_text(txt)
                if not clean or len(clean.split()) < 2:
                    continue
                raw_bytes = aud["bytes"] if isinstance(aud, dict) else aud
                candidates.append((spk, raw_bytes, clean))
                seen_per_spk[spk] += 1
            del table

    def decode_one(item: tuple[str, bytes, str]) -> tuple[str, np.ndarray, str] | None:
        spk, raw_bytes, clean = item
        wav = decode_flac_or_wav_bytes(raw_bytes)
        dur = wav.shape[0] / TARGET_SR
        if min_dur_sec <= dur <= max_dur_sec:
            pcm = np.clip(wav * 32767.0, -32768.0, 32767.0).astype(np.int16)
            return spk, pcm, clean
        return None

    pool: dict[str, list[tuple[np.ndarray, str]]] = defaultdict(list)
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for res in ex.map(decode_one, candidates):
            if res is not None:
                spk, pcm, clean = res
                pool[spk].append((pcm, clean))
    return {k: v for k, v in pool.items() if v}


def compute_speaker_f0_map(
    pool: dict[str, list[tuple[np.ndarray, str]]],
    sr: int = TARGET_SR,
    max_utts: int = 2,
) -> dict[str, float]:
    """Precompute median F0 once per speaker using 1-2 utterances for fast close-F0 speaker pairing."""
    f0_map: dict[str, float] = {}
    for spk, utts in pool.items():
        vals = [estimate_median_f0(_as_float32_wav(w), sr=sr) for w, _txt in utts[:max_utts]]
        f0_map[spk] = float(np.median(vals)) if vals else 160.0
    return f0_map


def sample_speakers_with_f0(
    speakers: list[str],
    spk_f0: dict[str, float],
    k: int,
    rng: random.Random,
    *,
    hard_f0_prob: float = 0.50,
    f0_tol_hz: float = 30.0,
) -> tuple[list[str], bool, float]:
    """Sample k unique speakers; on hard_f0_prob of k>=2 clips pick speakers within +/- f0_tol_hz."""
    if k == 1:
        spk = rng.choice(speakers)
        return [spk], False, 0.0

    want_hard = rng.random() < hard_f0_prob
    if want_hard:
        anchor = rng.choice(speakers)
        anchor_f0 = spk_f0.get(anchor, 160.0)
        # Prefer +/- (tol/2) first so pairwise F0 span stays <= tol, then widen to +/- tol around anchor.
        tight = [s for s in speakers if s != anchor and abs(spk_f0.get(s, 160.0) - anchor_f0) <= f0_tol_hz * 0.5]
        if len(tight) >= k - 1:
            chosen = [anchor] + rng.sample(tight, k - 1)
            rng.shuffle(chosen)
            f0s = [spk_f0.get(s, 160.0) for s in chosen]
            return chosen, True, float(max(f0s) - min(f0s))
        wide = [s for s in speakers if s != anchor and abs(spk_f0.get(s, 160.0) - anchor_f0) <= f0_tol_hz]
        if len(wide) >= k - 1:
            chosen = [anchor] + rng.sample(wide, k - 1)
            rng.shuffle(chosen)
            f0s = [spk_f0.get(s, 160.0) for s in chosen]
            return chosen, True, float(max(f0s) - min(f0s))

    chosen = rng.sample(speakers, k)
    f0s = [spk_f0.get(s, 160.0) for s in chosen]
    span = float(max(f0s) - min(f0s))
    return chosen, bool(span <= f0_tol_hz), span


def build_multiturn_plan(chosen: list[str], rng: random.Random) -> list[str]:
    """Build multi-turn conversational speaker plan where speakers return 2-4x across k=1..5."""
    k = len(chosen)
    if k == 1:
        return [chosen[0]] * rng.randint(3, 5)
    if k == 2:
        n_turns = rng.randint(4, 7)
        a, b = chosen[0], chosen[1]
        plan = [a, b, a, b]
        while len(plan) < n_turns:
            nxt = b if plan[-1] == a else a
            if rng.random() < 0.15 and len(plan) < n_turns - 1:
                nxt = plan[-1]
            plan.append(nxt)
        return plan

    if k == 3:
        n_turns = rng.randint(5, 8)
    elif k == 4:
        n_turns = rng.randint(6, 9)
    else:
        n_turns = rng.randint(7, 10)

    order = list(chosen)
    rng.shuffle(order)
    plan = list(order)
    counts = Counter(plan)

    # Add returning turns prioritizing distinct speakers with fewest appearances so >=2-3 speakers repeat!
    extra = n_turns - len(plan)
    for _ in range(extra):
        min_cnt = min(counts.values())
        cands = [s for s in order if counts[s] == min_cnt and s != plan[-1]]
        if not cands:
            cands = [s for s in order if s != plan[-1]]
        nxt = rng.choice(cands)
        plan.append(nxt)
        counts[nxt] += 1
    return plan


def iter_multiturn_tone_libri_rows(
    pool: dict[str, list[tuple[np.ndarray, str]]],
    k_counts: dict[int, int],
    rng: random.Random,
    *,
    split_tag: str,
    spk_f0: dict[str, float] | None = None,
    perturb_max: float = 0.0,
    max_clip_sec: float = 24.0,
    max_target_chars: int = 1250,
    compact_libri_ratio: float = 0.50,
    compact_hard_f0_prob: float = 0.15,
    compact_min_sec: float = 5.0,
    compact_max_sec: float = 14.0,
    hard_f0_prob: float = 0.25,
    returning_tone_prob: float = 0.45,
) -> Iterator[tuple[dict, dict]]:
    """Yield balanced compact (1 turn/spk, 5-14s, 0% shift) + multi-turn formant-preserving LibriSpeech rows."""
    speakers = sorted(pool.keys())
    if spk_f0 is None:
        spk_f0 = compute_speaker_f0_map(pool, sr=TARGET_SR)

    compact_ratio = max(0.0, min(1.0, float(compact_libri_ratio)))
    compact_min_utt_by_k = {2: 2.8, 3: 2.1, 4: 1.6, 5: 1.4}
    compact_max_utt_by_k = {2: 6.2, 3: 5.0, 4: 4.2, 5: 3.6}
    compact_max_words_by_k = {2: 22, 3: 18, 4: 16, 5: 14}

    max_turn_dur_by_k = {1: 5.2, 2: 4.8, 3: 4.2, 4: 3.6, 5: 3.2}
    max_words_by_k = {1: 20, 2: 18, 3: 16, 4: 14, 5: 13}
    min_turns_by_k = {1: 3, 2: 4, 3: 5, 4: 6, 5: 7}

    for k, count in sorted(k_counts.items()):
        if count <= 0 or len(speakers) < k:
            continue

        compact_target = 0 if k == 1 else int(round(count * compact_ratio))
        multiturn_target = count - compact_target

        # Phase A: Compact k-turn overlapping mixtures (1 turn/spk, 5-14s, 0% tone shift, natural distinct voices).
        if compact_target > 0:
            c_min_utt = compact_min_utt_by_k.get(k, 1.4)
            c_max_utt = compact_max_utt_by_k.get(k, 3.6)
            c_max_words = compact_max_words_by_k.get(k, 14)
            c_max_sim = 2 if k <= 4 else 3
            made_compact = 0
            c_attempts = 0
            c_max_attempts = max(compact_target * 12, 120)
            while made_compact < compact_target and c_attempts < c_max_attempts:
                c_attempts += 1
                chosen, is_hard_f0, f0_span = sample_speakers_with_f0(
                    speakers, spk_f0, k, rng, hard_f0_prob=compact_hard_f0_prob, f0_tol_hz=30.0
                )
                raw_compact: list[tuple[str, np.ndarray, str, float, float]] = []
                prev_start = 0.0
                prev_end = 0.0
                overflow = False

                for t_idx, spk in enumerate(chosen):
                    utts = pool[spk]
                    eligible_idxs = [
                        i
                        for i, (w, txt) in enumerate(utts)
                        if c_min_utt <= (w.shape[0] / TARGET_SR) <= c_max_utt and len(txt.split()) <= c_max_words
                    ]
                    if not eligible_idxs:
                        eligible_idxs = [
                            i for i, (w, _txt) in enumerate(utts) if (w.shape[0] / TARGET_SR) <= c_max_utt + 0.8
                        ]
                    if not eligible_idxs:
                        sorted_short = sorted(range(len(utts)), key=lambda i: utts[i][0].shape[0])
                        eligible_idxs = sorted_short[: max(1, min(4, len(sorted_short)))]

                    wav_raw, txt = utts[rng.choice(eligible_idxs)]
                    wav = _as_float32_wav(wav_raw)
                    rms = float(np.sqrt(np.mean(wav * wav)) + 1e-8)
                    gain = 0.08 * (10.0 ** (rng.uniform(-3.5, 3.5) / 20.0))
                    wav = wav * (gain / rms)

                    dur = wav.shape[0] / TARGET_SR
                    if t_idx == 0:
                        start = rng.uniform(0.05, 0.35)
                    else:
                        do_overlap = rng.random() < 0.78
                        if do_overlap:
                            ov = rng.uniform(0.60, min(2.40, max(0.70, (prev_end - prev_start) * 0.65)))
                            start = max(prev_start + 0.40, prev_end - ov)
                        else:
                            start = prev_end + rng.uniform(0.10, 0.45)

                    while sum(1 for t in raw_compact if t[3] <= start < t[4]) >= c_max_sim:
                        earliest = min(t[4] for t in raw_compact if t[3] <= start < t[4])
                        start = earliest + 0.12

                    end = start + dur
                    if end + 0.25 > compact_max_sec:
                        overflow = True
                        break
                    raw_compact.append((spk, wav, txt, start, end))
                    prev_start, prev_end = start, end

                if overflow or len(raw_compact) != k:
                    continue

                total_sec = max(t[4] for t in raw_compact) + 0.25
                if total_sec > compact_max_sec:
                    continue
                if total_sec < compact_min_sec and c_attempts < (c_max_attempts * 3) // 4:
                    continue

                total_samples = int(round(total_sec * TARGET_SR))
                mix = np.zeros(total_samples, dtype=np.float32)
                segs = []
                for spk, wav, txt, t0, t1 in raw_compact:
                    s0 = int(round(t0 * TARGET_SR))
                    s1 = min(total_samples, s0 + wav.shape[0])
                    mix[s0:s1] += wav[: s1 - s0]
                    segs.append({"speaker": spk, "start": round(t0, 2), "end": round(t1, 2), "text": txt})

                peak = float(np.max(np.abs(mix)) + 1e-8)
                if peak > 0.92:
                    mix = mix * (0.92 / peak)

                target_text, _spk_map, norm_segs = format_segments(segs)
                if (
                    len(norm_segs) != k
                    or len({s["speaker"] for s in norm_segs}) != k
                    or len(target_text) >= max_target_chars
                ):
                    continue

                dur_sec = round(total_samples / TARGET_SR, 2)
                row = {
                    "messages": [
                        {"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": BASE_PROMPT}]},
                        {"role": "assistant", "content": target_text},
                    ],
                    "audios": [encode_pcm16_wav(mix)],
                    "meta": json.dumps(
                        {
                            "source": f"libri_{k}spk",
                            "split": split_tag,
                            "libri_style": "compact",
                            "meeting_id": f"libri_v61_{split_tag}_compact_k{k}_{made_compact:05d}",
                            "win_start": 0.0,
                            "duration_sec": dur_sec,
                            "num_speakers": k,
                            "num_turns": len(norm_segs),
                            "num_overlaps": count_overlaps(norm_segs),
                            "hard_f0_pair": bool(is_hard_f0),
                            "f0_span_hz": round(f0_span, 1),
                            "tone_shifted_turns": 0,
                            "carryover": False,
                            "segments": norm_segs,
                        }
                    ),
                }
                stats = {
                    "k": k,
                    "turns": len(norm_segs),
                    "style": "compact",
                    "duration_sec": dur_sec,
                    "hard_f0_pair": bool(is_hard_f0),
                    "tone_shifted": False,
                }
                yield row, stats
                made_compact += 1

        # Phase B: Multi-turn returning-speaker mixtures (100% of k=1 + remaining 50% of k=2..5).
        if multiturn_target <= 0:
            continue

        max_turn_dur = max_turn_dur_by_k.get(k, 3.2)
        max_words = max_words_by_k.get(k, 13)
        min_turns = min_turns_by_k.get(k, k + 2)
        max_sim = 1 if k == 1 else (2 if k <= 3 else 3)

        made = 0
        attempts = 0
        max_attempts = max(multiturn_target * 8, 100)
        while made < multiturn_target and attempts < max_attempts:
            attempts += 1
            chosen, is_hard_f0, f0_span = sample_speakers_with_f0(
                speakers, spk_f0, k, rng, hard_f0_prob=hard_f0_prob, f0_tol_hz=30.0
            )
            turn_plan = build_multiturn_plan(chosen, rng)

            # Assign a baseline RMS (and optional speaker-constant speed) so intra-speaker formants never drift.
            spk_base_rms = {s: 0.08 * (10.0 ** (rng.uniform(-2.5, 2.5) / 20.0)) for s in chosen}
            spk_speed = (
                {s: rng.uniform(1.0 - perturb_max, 1.0 + perturb_max) for s in chosen}
                if perturb_max > 0.0
                else {}
            )

            raw_turns: list[tuple[str, np.ndarray, str, float, float, bool]] = []
            last_end_by_spk: dict[str, float] = {}
            seen_count_by_spk: dict[str, int] = defaultdict(int)
            used_utt_idx: dict[str, set[int]] = defaultdict(set)
            prev_start = 0.0
            prev_end = 0.0

            for t_idx, spk in enumerate(turn_plan):
                utts = pool[spk]
                eligible_idxs = [
                    i
                    for i, (w, txt) in enumerate(utts)
                    if i not in used_utt_idx[spk]
                    and 0.8 <= (w.shape[0] / TARGET_SR) <= max_turn_dur
                    and len(txt.split()) <= max_words
                ]
                if not eligible_idxs:
                    eligible_idxs = [
                        i
                        for i, (w, _txt) in enumerate(utts)
                        if i not in used_utt_idx[spk] and (w.shape[0] / TARGET_SR) <= max_turn_dur + 1.2
                    ]
                if not eligible_idxs:
                    sorted_short = sorted(range(len(utts)), key=lambda i: utts[i][0].shape[0])
                    eligible_idxs = sorted_short[: max(1, min(4, len(sorted_short)))]

                pick_i = rng.choice(eligible_idxs)
                used_utt_idx[spk].add(pick_i)
                wav_raw, txt = utts[pick_i]
                wav = _as_float32_wav(wav_raw)
                if spk in spk_speed:
                    wav = speed_perturb_1d(wav, spk_speed[spk])

                # Normalize to speaker baseline RMS BEFORE applying formant-preserving shift so loudness persists.
                rms = float(np.sqrt(np.mean(wav * wav)) + 1e-8)
                wav = wav * (spk_base_rms[spk] / rms)

                turn_occ = seen_count_by_spk[spk]
                did_tone_shift = False
                if turn_occ >= 1 and rng.random() < returning_tone_prob:
                    wav = apply_turn_tone_shift(wav, TARGET_SR, rng, mode="random")
                    did_tone_shift = True

                dur = wav.shape[0] / TARGET_SR
                if t_idx == 0:
                    start = rng.uniform(0.05, 0.30)
                elif k == 1:
                    start = prev_end + rng.uniform(0.20, 1.20)
                else:
                    ov_prob = 0.78 if k >= 4 else (0.70 if k == 3 else 0.62)
                    do_overlap = rng.random() < ov_prob
                    if do_overlap:
                        ov = rng.uniform(0.45, min(2.2, max(0.55, (prev_end - prev_start) * 0.72)))
                        start = max(prev_start + 0.32, prev_end - ov)
                    else:
                        start = prev_end + rng.uniform(0.08, 0.45)

                if spk in last_end_by_spk:
                    min_gap = 0.20 if k == 1 else 0.30
                    start = max(start, last_end_by_spk[spk] + min_gap)

                while sum(1 for t in raw_turns if t[3] <= start < t[4]) >= max_sim:
                    earliest = min(t[4] for t in raw_turns if t[3] <= start < t[4])
                    start = earliest + 0.10

                if start + dur > max_clip_sec - 0.15:
                    if len(raw_turns) < min_turns:
                        continue
                    break

                end = start + dur
                raw_turns.append((spk, wav, txt, start, end, did_tone_shift))
                last_end_by_spk[spk] = end
                seen_count_by_spk[spk] += 1
                prev_start, prev_end = start, end

            # Validate speaker count and multi-turn re-appearance invariants.
            spk_turn_counts = Counter(t[0] for t in raw_turns)
            if len(spk_turn_counts) != k or len(raw_turns) < min_turns:
                continue
            repeating_spks = sum(1 for c in spk_turn_counts.values() if c >= 2)
            if k == 1 and len(raw_turns) < 3:
                continue
            if k == 2 and repeating_spks < 2:
                continue
            if k >= 3 and repeating_spks < 2:
                continue

            # On k=1 clips, ensure at least 1 shifted turn (turn 0 stays unshifted anchor) for strong contrast.
            if k == 1 and not any(t[5] for t in raw_turns) and len(raw_turns) >= 3:
                idx_s = rng.randrange(1, len(raw_turns))
                spk_i, wav_i, txt_i, s_i, e_i, _ = raw_turns[idx_s]
                raw_turns[idx_s] = (spk_i, apply_turn_tone_shift(wav_i, TARGET_SR, rng, mode="random"), txt_i, s_i, e_i, True)

            total_sec = max(t[4] for t in raw_turns) + 0.20
            if total_sec > max_clip_sec:
                continue
            total_samples = int(round(total_sec * TARGET_SR))
            mix = np.zeros(total_samples, dtype=np.float32)
            segs = []
            for spk, wav, txt, t0, t1, _shifted in raw_turns:
                s0 = int(round(t0 * TARGET_SR))
                s1 = min(total_samples, s0 + wav.shape[0])
                mix[s0:s1] += wav[: s1 - s0]
                segs.append({"speaker": spk, "start": round(t0, 2), "end": round(t1, 2), "text": txt})

            peak = float(np.max(np.abs(mix)) + 1e-8)
            if peak > 0.92:
                mix = mix * (0.92 / peak)

            target_text, _spk_map, norm_segs = format_segments(segs)
            if not norm_segs or len(target_text) >= max_target_chars:
                continue

            n_shifted_turns = sum(1 for t in raw_turns if t[5])
            dur_sec = round(total_samples / TARGET_SR, 2)
            row = {
                "messages": [
                    {"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": BASE_PROMPT}]},
                    {"role": "assistant", "content": target_text},
                ],
                "audios": [encode_pcm16_wav(mix)],
                "meta": json.dumps(
                    {
                        "source": f"libri_{k}spk",
                        "split": split_tag,
                        "libri_style": "multiturn",
                        "meeting_id": f"libri_v61_{split_tag}_multiturn_k{k}_{made:05d}",
                        "win_start": 0.0,
                        "duration_sec": dur_sec,
                        "num_speakers": len({s["speaker"] for s in norm_segs}),
                        "num_turns": len(norm_segs),
                        "num_overlaps": count_overlaps(norm_segs),
                        "hard_f0_pair": bool(is_hard_f0),
                        "f0_span_hz": round(f0_span, 1),
                        "tone_shifted_turns": n_shifted_turns,
                        "carryover": False,
                        "segments": norm_segs,
                    }
                ),
            }
            stats = {
                "k": k,
                "turns": len(norm_segs),
                "style": "multiturn",
                "duration_sec": dur_sec,
                "hard_f0_pair": bool(is_hard_f0),
                "tone_shifted": n_shifted_turns > 0,
            }
            yield row, stats
            made += 1


def synthesize_multiturn_tone_libri_rows(
    pool: dict[str, list[tuple[np.ndarray, str]]],
    k_counts: dict[int, int],
    rng: random.Random,
    *,
    split_tag: str = "train_v61_tone",
    spk_f0: dict[str, float] | None = None,
    perturb_max: float = 0.0,
    max_clip_sec: float = 24.0,
    max_target_chars: int = 1250,
    compact_libri_ratio: float = 0.50,
    compact_hard_f0_prob: float = 0.15,
    compact_min_sec: float = 5.0,
    compact_max_sec: float = 14.0,
    hard_f0_prob: float = 0.25,
    returning_tone_prob: float = 0.45,
) -> list[dict]:
    """Collect synthesized balanced compact + multi-turn formant-preserving LibriSpeech rows into a list."""
    return [
        row
        for row, _st in iter_multiturn_tone_libri_rows(
            pool,
            k_counts,
            rng,
            split_tag=split_tag,
            spk_f0=spk_f0,
            perturb_max=perturb_max,
            max_clip_sec=max_clip_sec,
            max_target_chars=max_target_chars,
            compact_libri_ratio=compact_libri_ratio,
            compact_hard_f0_prob=compact_hard_f0_prob,
            compact_min_sec=compact_min_sec,
            compact_max_sec=compact_max_sec,
            hard_f0_prob=hard_f0_prob,
            returning_tone_prob=returning_tone_prob,
        )
    ]


def stream_adaptive_noncut_ami_v6(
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
    tone_aug_prob: float = 0.35,
    strip_tags: bool = True,
    rng: random.Random,
) -> dict:
    """Stream 75% overlap / 25% clean adaptive non-cut AMI SDM clips with 35% formant-preserving turn shifts."""
    asr_by_meeting = load_ami_asr_by_meeting(asr_dir, "train")
    diar_files = sorted(glob.glob(str(diar_dir / "train-*.parquet")))
    rng.shuffle(diar_files)

    ov_target = int(max_rows * 0.75)
    cl_target = max_rows - ov_target
    ov_emitted = 0
    cl_emitted = 0
    tone_aug_emitted = 0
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
            raw_utts = sorted(asr_by_meeting[mid], key=lambda u: (u["start"], u["end"]))
            utts = []
            for u in raw_utts:
                if u["speaker"] in eval_speakers:
                    raise AssertionError(f"AMI speaker leak: {u['speaker']}")
                seen_speakers.add(u["speaker"])
                txt = strip_markup_tags(u["text"]) if strip_tags else u["text"]
                if txt:
                    utts.append({"speaker": u["speaker"], "start": u["start"], "end": u["end"], "text": txt})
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

            mtg_ov: list[tuple[float, float, str, list[dict], bool, list[str]]] = []
            mtg_cl: list[tuple[float, float, str, list[dict], bool, list[str]]] = []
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
                if norm_segs and len(target_text) < 1200 and (we - ws) >= 4.0:
                    n_ov = count_overlaps(norm_segs)
                    item = (ws, we, target_text, norm_segs, use_carry, list(prev_tail_lines[-3:]))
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
            take_ov = mtg_ov[: min(85, max(0, ov_target - ov_emitted))]
            take_cl = mtg_cl[: min(30, max(0, cl_target - cl_emitted))]
            rem_room = max_rows - (ov_emitted + cl_emitted + len(take_ov) + len(take_cl))
            if rem_room > 0 and len(mtg_ov) > len(take_ov):
                take_ov += mtg_ov[len(take_ov) : len(take_ov) + min(25, rem_room)]

            for ws, we, target_text, norm_segs, use_carry, tail_lines in take_ov + take_cl:
                s0 = int(round(ws * TARGET_SR))
                s1 = int(round(we * TARGET_SR))
                clip = wav[s0:s1]
                if clip.shape[0] < TARGET_SR * 4:
                    continue
                did_tone = False
                if tone_aug_prob > 0.0 and rng.random() < tone_aug_prob:
                    clip = augment_clip_intra_speaker_turns(clip, norm_segs, TARGET_SR, rng, shift_turn_prob=0.45)
                    did_tone = True
                n_ov = count_overlaps(norm_segs)
                prompt = (
                    CARRYOVER_PROMPT_TMPL.format(prior_context="\n".join(tail_lines))
                    if use_carry and tail_lines
                    else BASE_PROMPT
                )
                added = streamer.add(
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
                                "tone_augmented": did_tone,
                                "carryover": use_carry,
                                "segments": norm_segs,
                            }
                        ),
                    },
                    strip_tags=strip_tags,
                )
                if added:
                    if n_ov >= 1:
                        ov_emitted += 1
                    else:
                        cl_emitted += 1
                    if did_tone:
                        tone_aug_emitted += 1
            del wav
        del table
        gc.collect()

    assert seen_speakers.isdisjoint(eval_speakers) and seen_meetings.isdisjoint(eval_meetings), "AMI leak!"
    return {
        "pool": pool_total,
        "selected": ov_emitted + cl_emitted,
        "overlaps": ov_emitted,
        "clean": cl_emitted,
        "tone_augmented": tone_aug_emitted,
        "meetings": len(seen_meetings),
    }


def stream_word_exact_notsofar_v6(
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
    tone_aug_prob: float = 0.35,
    strip_tags: bool = True,
    rng: random.Random,
) -> dict:
    """Stream 4-mic word-exact NOTSOFAR clips with 35% formant-preserving turn shifts and stripped tags."""
    gt_files = sorted(glob.glob(str(root / "**" / "gt_transcription.json"), recursive=True))
    rng.shuffle(gt_files)

    ov_target = int(max_rows * 0.80)
    cl_target = max_rows - ov_target
    ov_emitted = 0
    cl_emitted = 0
    tone_aug_emitted = 0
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
                words = []
                for w in wt:
                    if len(w) >= 3:
                        nw = normalize_text(w[0])
                        if strip_tags:
                            nw = strip_markup_tags(nw)
                        if nw:
                            words.append((nw, float(w[1]), float(w[2])))
                if words:
                    utts.append({"speaker": spk, "words": words})
            else:
                txt = normalize_text(u.get("text", ""))
                if strip_tags:
                    txt = strip_markup_tags(txt)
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
                    if norm and len(tgt) < 1150 and (we - ws) >= 3.0:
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
            take_ov = mic_ov[: min(28, max(0, ov_target - ov_emitted))]
            take_cl = mic_cl[: min(8, max(0, cl_target - cl_emitted))]
            rem_room = max_rows - (ov_emitted + cl_emitted + len(take_ov) + len(take_cl))
            if rem_room > 0 and len(mic_ov) > len(take_ov):
                take_ov += mic_ov[len(take_ov) : len(take_ov) + min(15, rem_room)]

            for ws, we, tgt, norm, use_carry, tail_lines in take_ov + take_cl:
                clip = wav[int(round(ws * TARGET_SR)) : int(round(we * TARGET_SR))]
                if clip.shape[0] < TARGET_SR * 3:
                    continue
                did_tone = False
                if tone_aug_prob > 0.0 and rng.random() < tone_aug_prob:
                    clip = augment_clip_intra_speaker_turns(clip, norm, TARGET_SR, rng, shift_turn_prob=0.45)
                    did_tone = True
                n_ov = count_overlaps(norm)
                prompt = (
                    CARRYOVER_PROMPT_TMPL.format(prior_context="\n".join(tail_lines))
                    if use_carry and tail_lines
                    else BASE_PROMPT
                )
                added = streamer.add(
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
                                "tone_augmented": did_tone,
                                "carryover": use_carry,
                                "segments": norm,
                            }
                        ),
                    },
                    strip_tags=strip_tags,
                )
                if added:
                    if n_ov >= 1:
                        ov_emitted += 1
                    else:
                        cl_emitted += 1
                    if did_tone:
                        tone_aug_emitted += 1
            del wav
        gc.collect()

    assert seen_speakers.isdisjoint(eval_speakers) and seen_meetings.isdisjoint(eval_meetings), "NOTSOFAR leak!"
    return {
        "pool": pool_total,
        "selected": ov_emitted + cl_emitted,
        "overlaps": ov_emitted,
        "clean": cl_emitted,
        "tone_augmented": tone_aug_emitted,
        "meetings": len(seen_meetings),
    }


def _select_evenly_spaced_shards(all_files: list[str], prefix: str, max_shards: int) -> list[str]:
    hits = sorted(f for f in all_files if f.startswith(prefix) and f.endswith(".parquet"))
    if max_shards <= 0 or len(hits) <= max_shards:
        return hits
    idxs = np.linspace(0, len(hits) - 1, max_shards, dtype=np.int64)
    return [hits[int(i)] for i in sorted(set(idxs.tolist()))]


def _split_k_counts_across_subsets(total_k_counts: dict[int, int], weights: list[float]) -> list[dict[int, int]]:
    norm_w = [w / sum(weights) for w in weights]
    out: list[dict[int, int]] = [{} for _ in weights]
    for k, total in sorted(total_k_counts.items()):
        rem = total
        for i, w in enumerate(norm_w):
            if i == len(norm_w) - 1:
                c = rem
            else:
                c = int(round(total * w))
                rem -= c
            out[i][k] = max(0, c)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--notsofar-dir", type=Path, default=Path("/tmp/raw/notsofar"))
    parser.add_argument("--ami-asr-dir", type=Path, default=Path("/tmp/raw/ami_asr/sdm"))
    parser.add_argument("--ami-diar-dir", type=Path, default=Path("/tmp/raw/ami_diar/sdm"))
    parser.add_argument("--libri-root", type=Path, default=Path("/tmp/raw/libri"))
    parser.add_argument("--libri-train-dirs", nargs="*", type=Path, default=None)
    parser.add_argument("--libri-eval-dirs", nargs="*", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-ami", type=int, default=10000)
    parser.add_argument("--max-notsofar", type=int, default=10000)
    parser.add_argument("--max-gsm8k", type=int, default=1000)
    parser.add_argument("--libri-clean360-shards", type=int, default=10)
    parser.add_argument("--libri-other500-shards", type=int, default=10)
    parser.add_argument("--num-shards", type=int, default=28)
    parser.add_argument("--tone-aug-prob", type=float, default=0.35)
    parser.add_argument(
        "--compact-libri-ratio",
        type=float,
        default=0.50,
        help="Fraction of k=2..5 LibriSpeech clips built as compact 1-turn/spk (5-14s, 0%% shift) overlapping mixtures.",
    )
    parser.add_argument("--strip-tags", action="store_true", default=True)
    parser.add_argument("--no-strip-tags", dest="strip_tags", action="store_false")
    parser.add_argument(
        "--stage-downloads",
        action="store_true",
        default=False,
        help="Download each raw corpus/subset on demand and delete it + HF cache right after streaming (<18 GB disk).",
    )
    parser.add_argument("--seed", type=int, default=2032)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    streamer = ShuffledParquetStreamer(args.out_dir / "train", "train", args.num_shards, rng, flush_every=40)

    # 1. Real AMI SDM (10k rows, 75% ov / 25% clean, 40% turn-level tone shifts)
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

    ami_stats = stream_adaptive_noncut_ami_v6(
        args.ami_asr_dir,
        args.ami_diar_dir,
        streamer,
        max_rows=args.max_ami,
        eval_speakers=ami_ev_s,
        eval_meetings=ami_ev_m,
        tone_aug_prob=args.tone_aug_prob,
        strip_tags=args.strip_tags,
        rng=rng,
    )
    sys.stdout.write(f"STREAMED_AMI_V6_OK {json.dumps(ami_stats)}\n")
    sys.stdout.flush()
    if args.stage_downloads:
        shutil.rmtree(args.ami_asr_dir.parent, ignore_errors=True)
        shutil.rmtree(args.ami_diar_dir.parent, ignore_errors=True)
        _purge_hf_cache()
    gc.collect()

    # 2. Real 4-Mic NOTSOFAR (10k rows, word-exact, 40% turn-level tone shifts)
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

    ns_stats = stream_word_exact_notsofar_v6(
        ns_tr_root,
        streamer,
        max_rows=args.max_notsofar,
        eval_speakers=ns_ev_s,
        eval_meetings=ns_ev_m,
        tone_aug_prob=args.tone_aug_prob,
        strip_tags=args.strip_tags,
        rng=rng,
    )
    sys.stdout.write(f"STREAMED_NOTSOFAR_V6_OK {json.dumps(ns_stats)}\n")
    sys.stdout.flush()
    if args.stage_downloads:
        shutil.rmtree(args.notsofar_dir, ignore_errors=True)
        _purge_hf_cache()
    gc.collect()

    # 3. Multi-Turn Tone-Invariant Hard LibriSpeech (10k rows across clean.100 + clean.360 + other.500)
    if args.stage_downloads:
        eval_dl_root = args.libri_root / "eval_guard"
        snapshot_download(
            repo_id="openslr/librispeech_asr",
            repo_type="dataset",
            local_dir=str(eval_dl_root),
            allow_patterns=["all/test.clean/*.parquet", "all/test.other/*.parquet"],
            max_workers=8,
        )
        libri_ev_s = collect_libri_eval_speakers(
            [eval_dl_root / "all" / "test.clean", eval_dl_root / "all" / "test.other"]
        )
        shutil.rmtree(eval_dl_root, ignore_errors=True)
        _purge_hf_cache()
    else:
        eval_dirs = args.libri_eval_dirs or [
            args.libri_root / "all" / "test.clean",
            args.libri_root / "all" / "test.other",
        ]
        libri_ev_s = collect_libri_eval_speakers(eval_dirs)

    sys.stdout.write(f"EVAL_GUARD_LIBRI libri_ev_spks={len(libri_ev_s)}\n")
    sys.stdout.flush()

    libri_total_written = 0
    libri_unique_spks: set[str] = set()
    libri_turns_per_spk_sum = 0.0
    libri_hard_f0_hits = 0
    libri_k2plus_rows = 0
    libri_tone_shifted_rows = 0
    libri_compact_rows = 0
    libri_compact_dur_sum = 0.0
    libri_compact_hard_f0_hits = 0
    libri_compact_tone_shifted = 0
    libri_multiturn_rows = 0
    libri_multiturn_tps_sum = 0.0
    libri_multiturn_k2plus_rows = 0
    libri_multiturn_hard_f0_hits = 0
    libri_multiturn_tone_shifted = 0
    libri_by_subset: dict[str, dict] = {}

    def _record_libri_stat(st: dict) -> None:
        nonlocal libri_total_written, libri_turns_per_spk_sum, libri_hard_f0_hits, libri_k2plus_rows
        nonlocal libri_tone_shifted_rows, libri_compact_rows, libri_compact_dur_sum, libri_compact_hard_f0_hits
        nonlocal libri_compact_tone_shifted, libri_multiturn_rows, libri_multiturn_tps_sum
        nonlocal libri_multiturn_k2plus_rows, libri_multiturn_hard_f0_hits, libri_multiturn_tone_shifted
        libri_total_written += 1
        tps = float(st["turns"]) / float(st["k"])
        libri_turns_per_spk_sum += tps
        if st["k"] >= 2:
            libri_k2plus_rows += 1
            if st["hard_f0_pair"]:
                libri_hard_f0_hits += 1
        if st["tone_shifted"]:
            libri_tone_shifted_rows += 1
        if st["style"] == "compact":
            libri_compact_rows += 1
            libri_compact_dur_sum += float(st["duration_sec"])
            if st["hard_f0_pair"]:
                libri_compact_hard_f0_hits += 1
            if st["tone_shifted"]:
                libri_compact_tone_shifted += 1
        else:
            libri_multiturn_rows += 1
            libri_multiturn_tps_sum += tps
            if st["k"] >= 2:
                libri_multiturn_k2plus_rows += 1
                if st["hard_f0_pair"]:
                    libri_multiturn_hard_f0_hits += 1
            if st["tone_shifted"]:
                libri_multiturn_tone_shifted += 1

    if args.stage_downloads:
        repo_files = HfApi().list_repo_files("openslr/librispeech_asr", repo_type="dataset")
        subset_specs = [
            ("train.clean.100", _select_evenly_spaced_shards(repo_files, "all/train.clean.100/", 0), 0.34),
            (
                "train.clean.360",
                _select_evenly_spaced_shards(repo_files, "all/train.clean.360/", args.libri_clean360_shards),
                0.33,
            ),
            (
                "train.other.500",
                _select_evenly_spaced_shards(repo_files, "all/train.other.500/", args.libri_other500_shards),
                0.33,
            ),
        ]
        subset_k_plans = _split_k_counts_across_subsets(DEFAULT_LIBRI_K_COUNTS, [w for _, _, w in subset_specs])

        for (sub_name, shard_paths, _w), sub_k_counts in zip(subset_specs, subset_k_plans, strict=True):
            sub_dir = args.libri_root / sub_name
            snapshot_download(
                repo_id="openslr/librispeech_asr",
                repo_type="dataset",
                local_dir=str(sub_dir),
                allow_patterns=shard_paths,
                max_workers=8,
            )
            _purge_hf_cache()
            parquet_dir = sub_dir / "all" / sub_name
            pool = load_librispeech_pool_compact([parquet_dir], eval_speakers=libri_ev_s, max_utts_per_spk=20)
            assert set(pool).isdisjoint(libri_ev_s), f"LibriSpeech speaker leak in {sub_name}!"
            spk_f0 = compute_speaker_f0_map(pool, sr=TARGET_SR)
            libri_unique_spks.update(pool.keys())
            sub_written = 0
            for row, st in iter_multiturn_tone_libri_rows(
                pool,
                sub_k_counts,
                rng,
                split_tag=f"v61_{sub_name.replace('.', '_')}",
                spk_f0=spk_f0,
                compact_libri_ratio=args.compact_libri_ratio,
            ):
                if streamer.add(row, strip_tags=args.strip_tags):
                    sub_written += 1
                    _record_libri_stat(st)
            libri_by_subset[sub_name] = {"shards": len(shard_paths), "speakers": len(pool), "rows": sub_written}
            sys.stdout.write(f"STREAMED_LIBRI_SUBSET_OK {sub_name} {json.dumps(libri_by_subset[sub_name])}\n")
            sys.stdout.flush()
            del pool, spk_f0
            shutil.rmtree(sub_dir, ignore_errors=True)
            _purge_hf_cache()
            gc.collect()
    else:
        train_dirs = args.libri_train_dirs or [
            args.libri_root / "all" / "train.clean.100",
            args.libri_root / "all" / "train.clean.360",
            args.libri_root / "all" / "train.other.500",
        ]
        pool = load_librispeech_pool_compact(train_dirs, eval_speakers=libri_ev_s, max_utts_per_spk=20)
        assert set(pool).isdisjoint(libri_ev_s), "LibriSpeech speaker leak!"
        spk_f0 = compute_speaker_f0_map(pool, sr=TARGET_SR)
        libri_unique_spks.update(pool.keys())
        for row, st in iter_multiturn_tone_libri_rows(
            pool,
            DEFAULT_LIBRI_K_COUNTS,
            rng,
            split_tag="v61_local",
            spk_f0=spk_f0,
            compact_libri_ratio=args.compact_libri_ratio,
        ):
            if streamer.add(row, strip_tags=args.strip_tags):
                _record_libri_stat(st)
        del pool, spk_f0
        gc.collect()

    assert libri_unique_spks.isdisjoint(libri_ev_s), "LibriSpeech speaker leak!"

    # 4. Stream 1,000 GSM8K general-retention rows
    gsm_rows = load_gsm8k_retention(args.max_gsm8k, rng)
    gsm_written = 0
    for r in gsm_rows:
        if streamer.add(r, strip_tags=False):
            gsm_written += 1
    del gsm_rows
    total_written = streamer.close()
    _purge_hf_cache()

    libri_stats = {
        "rows": libri_total_written,
        "compact_rows": libri_compact_rows,
        "multiturn_rows": libri_multiturn_rows,
        "compact_k2plus_ratio": round(libri_compact_rows / max(1, libri_k2plus_rows), 3),
        "unique_speakers": len(libri_unique_spks),
        "avg_turns_per_spk": round(libri_turns_per_spk_sum / max(1, libri_total_written), 3),
        "compact_avg_dur_sec": round(libri_compact_dur_sum / max(1, libri_compact_rows), 2),
        "compact_close_f0_rate": round(libri_compact_hard_f0_hits / max(1, libri_compact_rows), 3),
        "compact_tone_shifted_rate": round(libri_compact_tone_shifted / max(1, libri_compact_rows), 3),
        "multiturn_avg_turns_per_spk": round(libri_multiturn_tps_sum / max(1, libri_multiturn_rows), 3),
        "multiturn_close_f0_rate": round(libri_multiturn_hard_f0_hits / max(1, libri_multiturn_k2plus_rows), 3),
        "multiturn_tone_shifted_rate": round(libri_multiturn_tone_shifted / max(1, libri_multiturn_rows), 3),
        "close_f0_pair_rate": round(libri_hard_f0_hits / max(1, libri_k2plus_rows), 3),
        "tone_shifted_clip_rate": round(libri_tone_shifted_rows / max(1, libri_total_written), 3),
        "by_subset": libri_by_subset,
    }
    summary = {
        "dataset_version": "v6.1_formant_preserving",
        "train_rows": total_written,
        "train_ami": ami_stats,
        "train_notsofar": ns_stats,
        "train_libri": libri_stats,
        "train_gsm8k": gsm_written,
        "num_shards": args.num_shards,
        "strip_tags": args.strip_tags,
        "tone_aug_prob": args.tone_aug_prob,
        "compact_libri_ratio": args.compact_libri_ratio,
        "speaker_overlap_check": "PASS_ZERO_LEAK",
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary_v6_tone.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
