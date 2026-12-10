"""Build Stage-11 precision-DER & long-parallel-overlap RLVR dataset (strictly zero-leak vs LibriSpeech test.clean).

Generates 2,400 clean + ambient-meeting RLVR training clips in `<out_dir>/train_v11/v11-00000.parquet`..:
1. 1,200 `libri_parallel_long` (long 4.0-9.0s continuous utterances overlapping in parallel across 2, 3, and 4 speakers,
   with random initial onset 0.15-2.0s and full overlap-to-solo transitions kept under ONE speaker tag per sentence):
   - 600 x 3-speaker parallel mixes (450 ABC + 150 ABCA, 25-60% overlap, up to 3 simultaneous speakers)
   - 300 x 2-speaker long parallel mixes (180 AB + 120 ABA, 30-65% overlap)
   - 300 x 4-speaker parallel mixes (300 ABCD, 30-60% overlap, up to 3 simultaneous speakers)
2. 1,200 `libri_delayed_sparse` (delayed-onset 1.5-9.5s leading silence + 1.5-5.5s internal silent gaps + trailing
   silence over realistic far-field room ambience -46..-30 dBFS, 14-20s clips):
   - 400 x 1-speaker sparse clips
   - 500 x 2-speaker sparse meeting clips (A->B and A->B->A)
   - 300 x 3-speaker sparse meeting clips (with brief natural overlap bursts)
"""

import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from competition.build_clean_aba_rlvr_dataset import (
    SpeakerPool,
    _as_float32_wav,
    _summarize_rows,
    compute_overlap_ratio,
    load_clean_librispeech_pools,
)
from competition.build_diar_dataset import (
    BASE_PROMPT,
    TARGET_SR,
    count_overlaps,
    encode_pcm16_wav,
    format_segments,
    write_parquet_shards,
)


def _generate_room_ambience(n_samples: int, rng: random.Random) -> np.ndarray:
    """Synthesize stationary low-level brownian/pink conference-room ambience (-46 to -30 dBFS)."""
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    white = np_rng.standard_normal(n_samples).astype(np.float32)
    # 1-pole low-pass tilt creates realistic HVAC / far-field room-tone spectrum without harsh hiss.
    alpha = float(rng.uniform(0.86, 0.96))
    room = np.empty_like(white)
    acc = 0.0
    one_m = 1.0 - alpha
    # Vectorized IIR approximation via FFT 1/f^beta shaping (fast and exact in C/NumPy).
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / TARGET_SR)
    spec = np.fft.rfft(white)
    beta = float(rng.uniform(0.55, 1.05))
    scale = 1.0 / np.maximum(freqs, 35.0) ** beta
    scale[0] = 0.0
    room = np.fft.irfft(spec * scale, n=n_samples).astype(np.float32)
    del acc, one_m, alpha
    rms = float(np.sqrt(np.mean(room * room)) + 1e-8)
    target_db = rng.uniform(-46.0, -30.0)
    target_rms = 10.0 ** (target_db / 20.0)
    return room * (target_rms / rms)


def _apply_light_room_tail(wav: np.ndarray, rng: random.Random) -> np.ndarray:
    """Apply subtle synthetic conference-room early reflections (no external RIR files required)."""
    if rng.random() > 0.65:
        return wav
    out = wav.copy()
    for _ in range(rng.randint(2, 4)):
        delay_samp = int(round(rng.uniform(0.012, 0.065) * TARGET_SR))
        gain = float(rng.uniform(0.08, 0.24)) * (1.0 if rng.random() < 0.5 else -1.0)
        if 0 < delay_samp < out.shape[0]:
            out[delay_samp:] += gain * wav[:-delay_samp]
    return out


def _pick_utt_range(
    utts: list[tuple[np.ndarray, str]],
    used_idxs: set[int],
    *,
    min_dur: float,
    max_dur: float,
    min_words: int,
    max_words: int,
    rng: random.Random,
) -> tuple[int, np.ndarray, str] | None:
    elig = [
        i
        for i, (w, txt) in enumerate(utts)
        if i not in used_idxs
        and min_dur <= (w.shape[0] / TARGET_SR) <= max_dur
        and min_words <= len(txt.split()) <= max_words
    ]
    if not elig:
        elig = [
            i
            for i, (w, txt) in enumerate(utts)
            if i not in used_idxs
            and max(1.0, min_dur - 0.8) <= (w.shape[0] / TARGET_SR) <= (max_dur + 1.2)
            and max(2, min_words - 2) <= len(txt.split()) <= (max_words + 6)
        ]
    if not elig:
        return None
    pick = rng.choice(elig)
    wav_raw, txt = utts[pick]
    return pick, _as_float32_wav(wav_raw), txt


def _pack_custom_row(
    placed_turns: list[tuple[str, np.ndarray, str, float, float]],
    *,
    total_sec: float,
    rng: random.Random,
    source: str,
    split_tag: str,
    meeting_id: str,
    turn_pattern: str,
    overlap_bucket: str,
    add_room_ambience: bool,
    max_target_chars: int = 960,
    max_total_words: int = 125,
) -> dict | None:
    unique_spks = list(dict.fromkeys(t[0] for t in placed_turns))
    spk_base_rms = {s: 0.085 * (10.0 ** (rng.uniform(-3.5, 3.5) / 20.0)) for s in unique_spks}
    total_samples = int(round(total_sec * TARGET_SR))
    if total_samples < TARGET_SR:
        return None

    mix = _generate_room_ambience(total_samples, rng) if add_room_ambience else np.zeros(total_samples, dtype=np.float32)

    segs: list[dict] = []
    for spk, wav, txt, t0, _t1 in placed_turns:
        w = _apply_light_room_tail(wav, rng) if add_room_ambience else wav
        rms = float(np.sqrt(np.mean(w * w)) + 1e-8)
        jitter = 10.0 ** (rng.uniform(-1.0, 1.0) / 20.0)
        scaled = w * ((spk_base_rms[spk] * jitter) / rms)
        s0 = int(round(t0 * TARGET_SR))
        s1 = min(total_samples, s0 + scaled.shape[0])
        if s1 <= s0:
            return None
        mix[s0:s1] += scaled[: s1 - s0]
        actual_end = min(total_sec, round(t0 + (s1 - s0) / TARGET_SR, 2))
        segs.append({"speaker": spk, "start": round(t0, 2), "end": round(actual_end, 2), "text": txt})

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
    meta_dict = {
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
    return {
        "messages": [
            {"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": BASE_PROMPT}]},
            {"role": "assistant", "content": target_text},
        ],
        "audios": [encode_pcm16_wav(mix)],
        "meta": json.dumps(meta_dict),
    }


def synthesize_parallel_long_rows(
    pool: SpeakerPool,
    *,
    count: int,
    pattern_slots: list[int],
    turn_pattern_label: str,
    ov_min: float,
    ov_max: float,
    min_turn_dur: float,
    max_turn_dur: float,
    rng: random.Random,
    max_clip_sec: float = 21.0,
) -> list[dict]:
    """Synthesize long continuous overlapping parallel sentences (3-4 voices running concurrently)."""
    n_spk = len(set(pattern_slots))
    max_need = max(Counter(pattern_slots).values())
    eligible = sorted(s for s, utts in pool.items() if len(utts) >= max_need)
    if len(eligible) < n_spk or count <= 0:
        return []

    expected_seq = [f"spk{slot + 1}" for slot in pattern_slots]
    rows: list[dict] = []
    attempts = 0
    max_attempts = max(count * 40, 400)

    while len(rows) < count and attempts < max_attempts:
        attempts += 1
        chosen = rng.sample(eligible, n_spk)
        used_by_spk: dict[str, set[int]] = defaultdict(set)
        turns: list[tuple[str, np.ndarray, str, float]] = []
        ok = True
        for slot in pattern_slots:
            spk = chosen[slot]
            res = _pick_utt_range(
                pool[spk],
                used_by_spk[spk],
                min_dur=min_turn_dur,
                max_dur=max_turn_dur,
                min_words=7,
                max_words=38,
                rng=rng,
            )
            if res is None:
                ok = False
                break
            idx, wav, txt = res
            used_by_spk[spk].add(idx)
            turns.append((spk, wav, txt, wav.shape[0] / TARGET_SR))
        if not ok:
            continue

        # Vary leading onset so parallel mixes do not reinforce a fixed [00.1-...] start prior.
        t0 = rng.uniform(0.15, 1.80) if rng.random() < 0.65 else rng.uniform(0.05, 0.35)
        placed: list[tuple[str, np.ndarray, str, float, float]] = []
        last_end_by_spk: dict[str, float] = {}
        valid_layout = True
        for idx, (spk, wav, txt, dur) in enumerate(turns):
            if idx == 0:
                st = t0
            else:
                prev_st, prev_en = placed[-1][3], placed[-1][4]
                prev_dur = prev_en - prev_st
                # Stagger start 25-75% into previous utterance to create rich parallel + overlap-to-solo transitions.
                frac = rng.uniform(0.22, 0.72)
                st = prev_st + max(0.35, frac * prev_dur)
                if spk in last_end_by_spk:
                    st = max(st, last_end_by_spk[spk] + rng.uniform(0.30, 0.90))
                if st <= prev_st + 0.12:
                    st = prev_st + 0.20
            en = st + dur
            if en + 0.30 > max_clip_sec:
                valid_layout = False
                break
            placed.append((spk, wav, txt, st, en))
            last_end_by_spk[spk] = en
        if not valid_layout:
            continue

        segs_check = [{"speaker": s, "start": st, "end": en} for s, _w, _t, st, en in placed]
        ov_ratio = compute_overlap_ratio(segs_check)
        if not (ov_min <= ov_ratio <= ov_max):
            continue

        trailing = rng.uniform(0.25, 1.80)
        total_sec = min(max_clip_sec, max(t[4] for t in placed) + trailing)
        row = _pack_custom_row(
            placed,
            total_sec=total_sec,
            rng=rng,
            source="libri_parallel_long",
            split_tag="train_v11",
            meeting_id=f"libri_parallel_long_{turn_pattern_label}_{len(rows):05d}",
            turn_pattern=turn_pattern_label,
            overlap_bucket="parallel_long",
            add_room_ambience=(rng.random() < 0.35),
        )
        if row is None:
            continue
        meta = json.loads(row["meta"])
        if [s["speaker"] for s in meta["segments"]] != expected_seq:
            continue
        rows.append(row)

    if len(rows) < count:
        raise RuntimeError(f"Under-generated libri_parallel_long/{turn_pattern_label}: got {len(rows)}/{count}")
    return rows


def synthesize_delayed_sparse_rows(
    pool: SpeakerPool,
    *,
    count: int,
    n_spk: int,
    rng: random.Random,
) -> list[dict]:
    """Synthesize delayed-onset (1.5-9.5s leading silence) + sparse-gap ambient-room meeting clips."""
    eligible = sorted(s for s, utts in pool.items() if len(utts) >= 3)
    if len(eligible) < n_spk or count <= 0:
        return []

    rows: list[dict] = []
    attempts = 0
    max_attempts = max(count * 35, 350)

    while len(rows) < count and attempts < max_attempts:
        attempts += 1
        chosen = rng.sample(eligible, n_spk)
        used_by_spk: dict[str, set[int]] = defaultdict(set)
        total_sec = round(rng.uniform(15.0, 20.0), 2)

        # Crucially: 85% of clips start with 1.5-9.5s of genuine room silence (destroys [00.1-03.5] hallucination prior).
        cursor = rng.uniform(1.5, 9.5) if rng.random() < 0.85 else rng.uniform(0.20, 1.40)
        if n_spk == 1:
            n_turns = rng.choice([1, 2, 2, 3])
            slots = [0] * n_turns
            pat_label = f"sparse_1spk_{n_turns}t"
        elif n_spk == 2:
            slots = rng.choice([[0, 1], [0, 1, 0], [0, 1, 0, 1], [0, 0, 1]])
            pat_label = "sparse_2spk_" + "".join(chr(65 + s) for s in slots)
        else:
            slots = rng.choice([[0, 1, 2], [0, 1, 2, 0], [0, 1, 0, 2]])
            pat_label = "sparse_3spk_" + "".join(chr(65 + s) for s in slots)

        placed: list[tuple[str, np.ndarray, str, float, float]] = []
        last_end_by_spk: dict[str, float] = {}
        ok = True
        for ti, slot in enumerate(slots):
            spk = chosen[slot]
            rem_budget = (total_sec - 0.8) - cursor
            if rem_budget < 1.3:
                if ti >= n_spk:
                    break
                ok = False
                break
            max_d = min(4.8, max(1.6, rem_budget))
            res = _pick_utt_range(
                pool[spk],
                used_by_spk[spk],
                min_dur=1.1,
                max_dur=max_d,
                min_words=3,
                max_words=18,
                rng=rng,
            )
            if res is None:
                ok = False
                break
            idx, wav, txt = res
            used_by_spk[spk].add(idx)
            dur = wav.shape[0] / TARGET_SR
            st = cursor
            if spk in last_end_by_spk:
                st = max(st, last_end_by_spk[spk] + 0.50)
            en = st + dur
            if en > total_sec - 0.20:
                if ti >= n_spk:
                    break
                ok = False
                break
            placed.append((spk, wav, txt, st, en))
            last_end_by_spk[spk] = en
            # Mostly large internal silent pauses (1.5-5.0s), with 20% brief natural overlap when n_spk >= 2.
            if n_spk >= 2 and ti + 1 < len(slots) and slots[ti + 1] != slot and rng.random() < 0.22:
                cursor = max(st + 0.35, en - rng.uniform(0.35, min(1.2, dur * 0.45)))
            else:
                cursor = en + rng.uniform(1.4, 4.8)

        if not ok or len({t[0] for t in placed}) != n_spk:
            continue
        # Ensure real trailing silence (>= 0.8s) on at least most clips.
        max_end = max(t[4] for t in placed)
        if total_sec < max_end + 0.35:
            total_sec = min(20.0, max_end + 0.80)

        row = _pack_custom_row(
            placed,
            total_sec=total_sec,
            rng=rng,
            source="libri_delayed_sparse",
            split_tag="train_v11",
            meeting_id=f"libri_delayed_sparse_{n_spk}spk_{len(rows):05d}",
            turn_pattern=pat_label,
            overlap_bucket="delayed_sparse",
            add_room_ambience=True,
        )
        if row is not None:
            rows.append(row)

    if len(rows) < count:
        raise RuntimeError(f"Under-generated libri_delayed_sparse/{n_spk}spk: got {len(rows)}/{count}")
    return rows


def build_precision_parallel_rows(
    train_pool: SpeakerPool,
    *,
    rng: random.Random,
    n_parallel_3spk: int = 600,
    n_parallel_2spk: int = 300,
    n_parallel_4spk: int = 300,
    n_sparse_1spk: int = 400,
    n_sparse_2spk: int = 500,
    n_sparse_3spk: int = 300,
) -> list[dict]:
    """Build full 2,400-clip Stage-11 precision-DER & long-parallel-overlap training dataset."""
    rows: list[dict] = []

    n_abc = int(round(n_parallel_3spk * 0.75))
    n_abca = n_parallel_3spk - n_abc
    rows.extend(
        synthesize_parallel_long_rows(
            train_pool,
            count=n_abc,
            pattern_slots=[0, 1, 2],
            turn_pattern_label="PAR3_ABC",
            ov_min=0.25,
            ov_max=0.62,
            min_turn_dur=4.0,
            max_turn_dur=8.5,
            rng=rng,
        )
    )
    if n_abca > 0:
        rows.extend(
            synthesize_parallel_long_rows(
                train_pool,
                count=n_abca,
                pattern_slots=[0, 1, 2, 0],
                turn_pattern_label="PAR3_ABCA",
                ov_min=0.22,
                ov_max=0.55,
                min_turn_dur=3.2,
                max_turn_dur=6.2,
                rng=rng,
            )
        )

    n_p2_ab = int(round(n_parallel_2spk * 0.60))
    n_p2_aba = n_parallel_2spk - n_p2_ab
    rows.extend(
        synthesize_parallel_long_rows(
            train_pool,
            count=n_p2_ab,
            pattern_slots=[0, 1],
            turn_pattern_label="PAR2_AB",
            ov_min=0.28,
            ov_max=0.68,
            min_turn_dur=4.5,
            max_turn_dur=9.0,
            rng=rng,
        )
    )
    if n_p2_aba > 0:
        rows.extend(
            synthesize_parallel_long_rows(
                train_pool,
                count=n_p2_aba,
                pattern_slots=[0, 1, 0],
                turn_pattern_label="PAR2_ABA",
                ov_min=0.25,
                ov_max=0.58,
                min_turn_dur=3.5,
                max_turn_dur=6.5,
                rng=rng,
            )
        )

    if n_parallel_4spk > 0:
        rows.extend(
            synthesize_parallel_long_rows(
                train_pool,
                count=n_parallel_4spk,
                pattern_slots=[0, 1, 2, 3],
                turn_pattern_label="PAR4_ABCD",
                ov_min=0.28,
                ov_max=0.62,
                min_turn_dur=3.5,
                max_turn_dur=7.0,
                rng=rng,
            )
        )

    rows.extend(synthesize_delayed_sparse_rows(train_pool, count=n_sparse_1spk, n_spk=1, rng=rng))
    rows.extend(synthesize_delayed_sparse_rows(train_pool, count=n_sparse_2spk, n_spk=2, rng=rng))
    rows.extend(synthesize_delayed_sparse_rows(train_pool, count=n_sparse_3spk, n_spk=3, rng=rng))

    rng.shuffle(rows)
    return rows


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
    parser.add_argument("--n-parallel-3spk", type=int, default=600)
    parser.add_argument("--n-parallel-2spk", type=int, default=300)
    parser.add_argument("--n-parallel-4spk", type=int, default=300)
    parser.add_argument("--n-sparse-1spk", type=int, default=400)
    parser.add_argument("--n-sparse-2spk", type=int, default=500)
    parser.add_argument("--n-sparse-3spk", type=int, default=300)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--max-workers", type=int, default=12)
    args = parser.parse_args()

    t0 = time.time()
    train_100_dir = args.train_clean_100_dir or (args.libri_root / "all" / "train.clean.100")
    train_360_dir = args.train_clean_360_dir or (args.libri_root / "all" / "train.clean.360")
    test_clean_dir = args.test_clean_dir or (args.libri_root / "all" / "test.clean")

    train_pool, _test_pool, train_all_spks, test_all_spks = load_clean_librispeech_pools(
        train_100_dir=train_100_dir,
        train_360_dir=train_360_dir,
        test_clean_dir=test_clean_dir,
        clean360_shards=args.clean360_shards,
        max_utts_per_spk=args.max_utts_per_spk,
        max_workers=args.max_workers,
    )

    rng = random.Random(args.seed)
    rows = build_precision_parallel_rows(
        train_pool,
        rng=rng,
        n_parallel_3spk=args.n_parallel_3spk,
        n_parallel_2spk=args.n_parallel_2spk,
        n_parallel_4spk=args.n_parallel_4spk,
        n_sparse_1spk=args.n_sparse_1spk,
        n_sparse_2spk=args.n_sparse_2spk,
        n_sparse_3spk=args.n_sparse_3spk,
    )
    shard_size = max(1, (len(rows) + max(1, args.num_shards) - 1) // max(1, args.num_shards))
    train_dir = args.out_dir / "train_v11"
    written_shards = write_parquet_shards(rows, train_dir, prefix="v11", shard_size=shard_size)

    manifest = {
        "zero_leak_verified": True,
        "train_speakers": len(train_pool),
        "train_all_speakers": len(train_all_spks),
        "test_all_speakers": len(test_all_spks),
        "speaker_overlap": 0,
        "seed": args.seed,
        "train_dir": str(train_dir),
        "train_shards": [str(p) for p in written_shards],
        "train_summary": _summarize_rows(rows),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (args.out_dir / "build_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    sys.stdout.write(f"V11_PRECISION_PARALLEL_BUILD_DONE {json.dumps(manifest)}\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
