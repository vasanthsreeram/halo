"""Comprehensive CPU unit tests for the v6 tone-invariant data, MCAR v4 RLVR, eval, and SFT config pipeline."""

import ast
import dataclasses
import json
import math
import multiprocessing
import random
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import datasets  # noqa: F401
import numpy as np
import peft  # noqa: F401
import torch
import transformers
import yaml
from ruamel.yaml import YAML
from transformers import AutoProcessor  # noqa: F401
from trl import ModelConfig, SFTConfig

# Host dev environments with transformers 4.x lack transformers 5.x's Gemma 4 AutoModelForMultimodalLM class.
if not hasattr(sys.modules["transformers"], "AutoModelForMultimodalLM"):
    sys.modules["transformers"].__dict__["AutoModelForMultimodalLM"] = transformers.AutoModelForCausalLM

from competition.build_v6_tone_invariant_dataset import (  # noqa: E402
    DEFAULT_LIBRI_K_COUNTS,
    _select_evenly_spaced_shards,
    _split_k_counts_across_subsets,
    _strip_tags_from_row,
    build_multiturn_plan,
    compute_speaker_f0_map,
    sample_speakers_with_f0,
    synthesize_multiturn_tone_libri_rows,
)
from competition.eval_diarization_stt import decode_wav_bytes  # noqa: E402
from competition.eval_tone_invariance import aggregate_counterfactual_scores  # noqa: E402
from competition.tone_augment import (  # noqa: E402
    TARGET_SR,
    apply_turn_tone_shift,
    augment_clip_intra_speaker_turns,
    estimate_median_f0,
)
from competition.train_rlvr_diar import (  # noqa: E402
    _build_curriculum_pool,
    build_completion_mask,
    compute_mcar_reward,
    format_step_log,
    score_rollouts_parallel,
)

# Exact regex from voice-agent-research/src/cloud/halo_dashboard_sync.py
MODAL_RLVR_STEP_RE = re.compile(
    r"\[step\s+(\d+)/(\d+)\s*\(([^)]*)\)\]\s*"
    r"rew=([-\d.]+)\s+"
    r"cpWER=([-\d.]+)%\s+"
    r"DER=([-\d.]+)%\s+"
    r"gWER=([-\d.]+)%\s+"
    r"gDER=([-\d.]+)%\s+"
    r"cnt=([-\d.]+)%\s+"
    r"burst=([-\d.]+)\s+"
    r"kl=([-\d.eE+-]+)\s+"
    r"lr=([-\d.eE+-]+)\s+"
    r"(?:vram=([-\d.]+)GB\s*)?"
    r"\(([-\d.]+)s\)"
)


def _synth_harmonic_voice(f0_hz: float, dur_sec: float, sr: int = TARGET_SR, amp: float = 0.25) -> np.ndarray:
    """Create a realistic periodic voiced complex waveform (fundamental + harmonics)."""
    n = int(round(dur_sec * sr))
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    t = np.arange(n, dtype=np.float32) / float(sr)
    sig = (
        0.55 * np.sin(2.0 * math.pi * f0_hz * t)
        + 0.28 * np.sin(2.0 * math.pi * 2.0 * f0_hz * t + 0.3)
        + 0.14 * np.sin(2.0 * math.pi * 3.0 * f0_hz * t + 0.7)
        + 0.06 * np.sin(2.0 * math.pi * 4.0 * f0_hz * t + 1.1)
    )
    peak = float(np.max(np.abs(sig)) + 1e-8)
    return (sig * (amp / peak)).astype(np.float32)


def test_tone_augment_exact_length_finiteness_and_modes() -> None:
    rng = random.Random(101)
    for n_samples in (0, 40, 255, 16001, 40000):
        wav = _synth_harmonic_voice(150.0, n_samples / TARGET_SR, amp=0.95)[:n_samples]
        if wav.shape[0] < n_samples:
            wav = np.pad(wav, (0, n_samples - wav.shape[0]))
        for mode in ("loudness", "spectral_tilt", "pitch_prosody", "combo", "random"):
            out = apply_turn_tone_shift(wav, TARGET_SR, rng, mode=mode)
            assert out.shape == (n_samples,), f"length drift in {mode}: {out.shape} != {(n_samples,)}"
            assert out.dtype == np.float32
            assert np.all(np.isfinite(out)), f"non-finite in {mode}"
            if n_samples > 0:
                assert float(np.max(np.abs(out))) <= 0.98 + 1e-6, f"peak > 0.98 in {mode}"

    # Verify pitch_prosody measurably shifts F0 while keeping exact sample count.
    voice_150 = _synth_harmonic_voice(150.0, 2.0, amp=0.35)
    shifted_f0s = []
    for s in range(12):
        out = apply_turn_tone_shift(voice_150, TARGET_SR, random.Random(200 + s), mode="pitch_prosody")
        assert out.shape == voice_150.shape
        shifted_f0s.append(estimate_median_f0(out, TARGET_SR))
    assert any(abs(f - 150.0) >= 10.0 for f in shifted_f0s), f"pitch_prosody failed to move F0: {shifted_f0s}"


def test_tone_augment_f0_estimator() -> None:
    male = _synth_harmonic_voice(112.0, 1.5)
    female = _synth_harmonic_voice(224.0, 1.5)
    f0_m = estimate_median_f0(male, TARGET_SR)
    f0_f = estimate_median_f0(female, TARGET_SR)
    assert abs(f0_m - 112.0) <= 3.0, f"male F0 inaccurate: {f0_m}"
    assert abs(f0_f - 224.0) <= 4.0, f"female F0 inaccurate: {f0_f}"

    noise = np.random.default_rng(7).normal(0.0, 0.05, size=TARGET_SR).astype(np.float32)
    f0_n = estimate_median_f0(noise, TARGET_SR)
    assert 75.0 <= f0_n <= 340.0
    assert estimate_median_f0(np.zeros(TARGET_SR, dtype=np.float32), TARGET_SR) == 160.0


def test_tone_augment_non_overlap_safety_and_contrast() -> None:
    dur = 12.0
    n = int(dur * TARGET_SR)
    wav = np.zeros(n, dtype=np.float32)
    # spk1 has 3 turns: turn 0 (0.5-2.0 clean), turn 1 (3.0-5.0 OVERLAPS spk2 at 4.0-5.5), turn 2 (7.0-9.0 clean)
    # spk2 has 2 turns: turn 0 (4.0-5.5 OVERLAPS spk1), turn 1 (9.5-11.0 clean)
    segs = [
        {"speaker": "spk1", "start": 0.5, "end": 2.0, "text": "hello world"},
        {"speaker": "spk1", "start": 3.0, "end": 5.0, "text": "overlapping segment"},
        {"speaker": "spk2", "start": 4.0, "end": 5.5, "text": "interrupting here"},
        {"speaker": "spk1", "start": 7.0, "end": 9.0, "text": "back to clean"},
        {"speaker": "spk2", "start": 9.5, "end": 11.0, "text": "final turn"},
    ]
    for seg in segs:
        s0, s1 = int(seg["start"] * TARGET_SR), int(seg["end"] * TARGET_SR)
        f0 = 120.0 if seg["speaker"] == "spk1" else 220.0
        wav[s0:s1] += _synth_harmonic_voice(f0, (s1 - s0) / TARGET_SR, amp=0.25)[: s1 - s0]

    # Run with p=1.0 -> overlapping segments (3.0-5.5) MUST stay bit-for-bit untouched!
    aug = augment_clip_intra_speaker_turns(wav, segs, TARGET_SR, random.Random(55), shift_turn_prob=1.0)
    assert aug.shape == wav.shape
    assert np.all(np.isfinite(aug))
    assert float(np.max(np.abs(aug))) <= 0.98 + 1e-6

    ov_s0, ov_s1 = int(3.0 * TARGET_SR), int(5.5 * TARGET_SR)
    assert np.array_equal(aug[ov_s0:ov_s1], wav[ov_s0:ov_s1]), "Overlapping speech region was modified!"

    # Verify single-speaker multi-turn clip NEVER shifts every single turn identically (preserves >=1 anchor turn!).
    segs_1spk = [
        {"speaker": "spk1", "start": 0.2, "end": 2.2, "text": "first sentence"},
        {"speaker": "spk1", "start": 3.0, "end": 5.0, "text": "second sentence"},
        {"speaker": "spk1", "start": 6.0, "end": 8.0, "text": "third sentence"},
    ]
    wav1 = np.zeros(int(9.0 * TARGET_SR), dtype=np.float32)
    for seg in segs_1spk:
        s0, s1 = int(seg["start"] * TARGET_SR), int(seg["end"] * TARGET_SR)
        wav1[s0:s1] = _synth_harmonic_voice(140.0, (s1 - s0) / TARGET_SR, amp=0.3)[: s1 - s0]

    aug1 = augment_clip_intra_speaker_turns(wav1, segs_1spk, TARGET_SR, random.Random(77), shift_turn_prob=1.0)
    unchanged_turns = sum(
        1
        for seg in segs_1spk
        if np.array_equal(
            aug1[int(seg["start"] * TARGET_SR) : int(seg["end"] * TARGET_SR)],
            wav1[int(seg["start"] * TARGET_SR) : int(seg["end"] * TARGET_SR)],
        )
    )
    assert unchanged_turns == 1, f"Expected exactly 1 unshifted anchor turn out of 3, got {unchanged_turns}"


def test_mcar_v4_reward_mask_parallel_and_regex() -> None:
    meta = {
        "duration_sec": 10.0,
        "segments": [
            {"speaker": "spk1", "start": 0.5, "end": 3.0, "text": "we should launch the model today"},
            {"speaker": "spk2", "start": 3.2, "end": 6.0, "text": "yes let us check the metrics first"},
            {"speaker": "spk1", "start": 6.5, "end": 9.0, "text": "the results look really strong now"},
        ],
    }
    perfect = (
        "[00.5-03.0] <spk1> we should launch the model today\n"
        "[03.2-06.0] <spk2> yes let us check the metrics first\n"
        "[06.5-09.0] <spk1> the results look really strong now"
    )
    swapped_spk = (
        "[00.5-03.0] <spk1> we should launch the model today\n"
        "[03.2-06.0] <spk1> yes let us check the metrics first\n"
        "[06.5-09.0] <spk2> the results look really strong now"
    )
    phantom_split = (
        "[00.5-03.0] <spk1> we should launch the model today\n"
        "[03.2-06.0] <spk2> yes let us check the metrics first\n"
        "[06.5-09.0] <spk3> the results look really strong now"
    )
    low_recall = "[00.5-03.0] <spk1> we should launch\n[03.2-06.0] <spk2> yes"

    r_perf, s_perf = compute_mcar_reward(perfect, meta)
    r_swap, s_swap = compute_mcar_reward(swapped_spk, meta)
    r_split, s_split = compute_mcar_reward(phantom_split, meta)
    r_rec, s_rec = compute_mcar_reward(low_recall, meta)

    assert s_perf["cp_wer"] == 0.0 and s_perf["agnostic_wer"] == 0.0 and s_perf["spk_attr_gap"] == 0.0
    assert s_perf["word_recall"] == 1.0
    # Swapped speaker: identical words (agnostic_wer == 0) but high speaker-attribution gap!
    assert s_swap["agnostic_wer"] == 0.0
    assert s_swap["spk_attr_gap"] > 0.3, f"expected positive spk_attr_gap, got {s_swap}"
    assert r_perf > r_swap + 0.4
    # Phantom split: over_cnt == 1 heavily penalized!
    assert s_split["count_exact"] == 0.0
    assert r_perf > r_split + 0.8
    # Low recall triggers word_recall < 0.85 penalty!
    assert s_rec["word_recall"] < 0.4
    assert r_perf > r_rec + 1.0

    # Vectorized completion mask bit-for-bit parity vs reference loop across edge cases.
    rng = random.Random(999)
    eos_ids = [1, 106]
    pad_id = 0
    rows = [
        [5, 8, 106, 1, 0, 0],
        [106, 5, 106, 9, 0, 0],
        [0, 5, 6, 7, 8, 9],
        [5, 6, 7, 8, 9, 10],
        [1, 0, 0, 0, 0, 0],
    ]
    for _ in range(30):
        rows.append([rng.choice([0, 1, 2, 5, 10, 106]) for _ in range(12)])
    max_w = max(len(r) for r in rows)
    comp_ids = torch.tensor([r + [0] * (max_w - len(r)) for r in rows], dtype=torch.long)

    vec_mask = build_completion_mask(comp_ids, eos_ids, pad_id)
    ref_mask = torch.ones_like(comp_ids, dtype=torch.float32)
    for i in range(comp_ids.shape[0]):
        seen_eos = False
        for t in range(comp_ids.shape[1]):
            tok = int(comp_ids[i, t].item())
            if seen_eos or tok == pad_id:
                ref_mask[i, t] = 0.0
            if tok in eos_ids:
                seen_eos = True
    assert torch.equal(vec_mask, ref_mask), "Vectorized mask mismatch vs reference loop!"
    assert build_completion_mask(torch.empty((4, 0), dtype=torch.long), eos_ids, pad_id).shape == (4, 0)

    # Multi-core ProcessPoolExecutor parallel scoring exact parity with serial scoring.
    items = [(perfect, meta), (swapped_spk, meta), (phantom_split, meta), (low_recall, meta)] * 4
    serial = [compute_mcar_reward(t, m) for t, m in items]
    par_auto = score_rollouts_parallel(items, max_workers=4)
    ctx = multiprocessing.get_context("fork" if "fork" in multiprocessing.get_all_start_methods() else "spawn")
    with ProcessPoolExecutor(max_workers=4, mp_context=ctx) as pool:
        par_pool = score_rollouts_parallel(items, pool=pool, max_workers=4)
    assert len(par_auto) == len(serial) and len(par_pool) == len(serial)
    for (r0, st0), (r1, st1), (r2, st2) in zip(serial, par_auto, par_pool, strict=True):
        assert abs(r0 - r1) < 1e-9 and abs(r0 - r2) < 1e-9
        assert st0 == st1 == st2

    # Exact MODAL_RLVR_STEP_RE compatibility on v4 stdout line!
    log_line = format_step_log(
        step=25,
        total_steps=240,
        clips_seen=200,
        rew=1.942,
        cp_wer=0.148,
        der=0.112,
        g_wer=0.131,
        g_der=0.098,
        cnt=0.875,
        burst=1.6,
        kl=0.0124,
        lr=1.35e-5,
        vram_gb=68.4,
        elapsed_sec=412.7,
        agnostic_wer=0.089,
        spk_attr_gap=0.059,
        clips_per_sec=0.52,
        gen_s=8.4,
        ppo_s=5.1,
    )
    m = MODAL_RLVR_STEP_RE.search(log_line)
    assert m is not None, f"MODAL_RLVR_STEP_RE failed to match: {log_line}"
    assert m.group(1) == "25" and m.group(2) == "240" and m.group(3) == "200 clips"
    assert m.group(13) == "68.4" and m.group(14) == "412.7"
    assert "aWER=8.9%" in log_line and "gap=5.9%" in log_line and "spd=0.52c/s" in log_line

    # Curriculum pool includes k=1 multi-turn Libri/AMI single-speaker clips at ~14%.
    fake_ds = []
    for i in range(100):
        fake_ds.append(
            {
                "meta": json.dumps(
                    {
                        "source": "libri_1spk" if i % 2 == 0 else "ami_sdm",
                        "num_speakers": 1,
                        "num_overlaps": 0,
                        "segments": [{"speaker": "spk1", "start": 0.0, "end": 2.0, "text": "a"}] * 3,
                    }
                )
            }
        )
    for _ in range(300):
        fake_ds.append(
            {
                "meta": json.dumps(
                    {
                        "source": "ami_sdm",
                        "num_speakers": 3,
                        "num_overlaps": 2,
                        "segments": [{"speaker": "spk1", "start": 0.0, "end": 2.0, "text": "a"}] * 4,
                    }
                )
            }
        )
    for _ in range(200):
        fake_ds.append(
            {
                "meta": json.dumps(
                    {
                        "source": "libri_3spk",
                        "num_speakers": 3,
                        "num_overlaps": 2,
                        "segments": [{"speaker": "spk1", "start": 0.0, "end": 2.0, "text": "a"}] * 6,
                    }
                )
            }
        )
    pool_idxs = _build_curriculum_pool(fake_ds, seed=42, real_meeting_ratio=0.68, real_single_ratio=0.14)
    single_frac = sum(1 for i in pool_idxs if json.loads(fake_ds[i]["meta"])["num_speakers"] == 1) / len(pool_idxs)
    libri_1spk_cnt = sum(1 for i in pool_idxs if json.loads(fake_ds[i]["meta"])["source"] == "libri_1spk")
    assert 0.11 <= single_frac <= 0.17, f"expected ~14% single-speaker clips, got {single_frac:.3f}"
    assert libri_1spk_cnt > 100, f"multi-turn libri_1spk missing from single bucket: {libri_1spk_cnt}"


def test_v6_dataset_multiturn_and_close_f0() -> None:
    # Build synthetic speaker pool with 10 low-F0 male speakers (105..123 Hz) and 10 high-F0 female speakers (210..228 Hz).
    pool: dict[str, list[tuple[np.ndarray, str]]] = {}
    rng = random.Random(314)
    sample_phrases = [
        "the weather looks bright this afternoon",
        "we can finish the prototype before friday",
        "please review the latest benchmark numbers",
        "that acoustic signal is very clear now",
        "let us double check every speaker turn",
        "our audio model handles overlaps cleanly",
        "this meeting room has some mild echo",
        "we should verify all timestamps carefully",
    ]
    for idx in range(20):
        spk_id = f"spk_{idx:02d}"
        f0 = 105.0 + 2.0 * idx if idx < 10 else 210.0 + 2.0 * (idx - 10)
        utts = []
        for u_i in range(8):
            dur = 1.6 + 0.25 * (u_i % 5)
            wav = _synth_harmonic_voice(f0, dur, amp=0.35)
            pcm = np.clip(wav * 32767.0, -32768.0, 32767.0).astype(np.int16)
            utts.append((pcm, sample_phrases[(idx + u_i) % len(sample_phrases)]))
        pool[spk_id] = utts

    spk_f0 = compute_speaker_f0_map(pool, sr=TARGET_SR)
    for idx in range(20):
        expected = 105.0 + 2.0 * idx if idx < 10 else 210.0 + 2.0 * (idx - 10)
        assert abs(spk_f0[f"spk_{idx:02d}"] - expected) <= 4.0

    # Verify plan generator & close-F0 sampling.
    close_hits = 0
    for _ in range(100):
        chosen, is_hard, span = sample_speakers_with_f0(sorted(pool), spk_f0, 3, rng, hard_f0_prob=0.50, f0_tol_hz=30.0)
        assert len(set(chosen)) == 3
        if is_hard:
            close_hits += 1
            assert span <= 30.0 + 1e-6
        plan = build_multiturn_plan(chosen, rng)
        assert 5 <= len(plan) <= 8
    assert close_hits >= 45, f"expected >=45% close-F0 pairings, got {close_hits}%"

    # End-to-end synthesis across k=1..5!
    k_counts = {1: 14, 2: 24, 3: 24, 4: 22, 5: 16}
    rows = synthesize_multiturn_tone_libri_rows(pool, k_counts, random.Random(2032), spk_f0=spk_f0)
    assert len(rows) == 100, f"Expected 100 rows, got {len(rows)}"

    turns_per_spk_vals = []
    k2plus_hard_f0 = 0
    k2plus_total = 0
    tone_shifted_clips = 0
    for row in rows:
        meta = json.loads(row["meta"])
        k = meta["num_speakers"]
        n_turns = len(meta["segments"])
        turns_per_spk_vals.append(float(n_turns) / float(k))
        assert meta["duration_sec"] <= 24.0 + 1e-6
        asst_txt = row["messages"][1]["content"]
        assert len(asst_txt) < 1250
        wav = decode_wav_bytes(row["audios"][0])
        assert float(np.max(np.abs(wav))) <= 0.93
        if k >= 2:
            k2plus_total += 1
            if meta["hard_f0_pair"]:
                k2plus_hard_f0 += 1
        if meta["tone_shifted_turns"] > 0:
            tone_shifted_clips += 1

    avg_tps = float(np.mean(turns_per_spk_vals))
    hard_rate = k2plus_hard_f0 / max(1, k2plus_total)
    assert avg_tps >= 1.8, f"Expected avg turns/spk >= 1.8 across k=1..5, got {avg_tps:.3f}"
    assert hard_rate >= 0.45, f"Expected close-F0 pair rate >= 45%, got {hard_rate:.3f}"
    assert tone_shifted_clips >= 70, f"Expected most multi-turn clips to have tone-shifted turns, got {tone_shifted_clips}"

    # Verify tag stripping syncs messages and meta['segments'].
    tagged_row = {
        "messages": [
            {"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": "p"}]},
            {"role": "assistant", "content": "[00.0-01.0] <spk1> laugh\n[01.2-03.0] <spk2> hello fill world"},
        ],
        "audios": [b"RIFF"],
        "meta": json.dumps(
            {
                "num_speakers": 2,
                "num_overlaps": 0,
                "segments": [
                    {"speaker": "spk1", "start": 0.0, "end": 1.0, "text": "laugh"},
                    {"speaker": "spk2", "start": 1.2, "end": 3.0, "text": "hello fill world"},
                ],
            }
        ),
    }
    cleaned = _strip_tags_from_row(tagged_row)
    assert cleaned is not None
    assert cleaned["messages"][1]["content"] == "[01.2-03.0] <spk2> hello world"
    c_meta = json.loads(cleaned["meta"])
    assert c_meta["num_speakers"] == 1 and c_meta["segments"][0]["text"] == "hello world"

    # Verify shard selector and subset k-count splits sum to exact 10,000 rows.
    fake_shards = [f"all/train.clean.360/{i:04d}.parquet" for i in range(48)]
    picked = _select_evenly_spaced_shards(fake_shards, "all/train.clean.360/", 10)
    assert len(picked) == 10 and picked[0] == "all/train.clean.360/0000.parquet" and picked[-1] == "all/train.clean.360/0047.parquet"
    splits = _split_k_counts_across_subsets(DEFAULT_LIBRI_K_COUNTS, [0.34, 0.33, 0.33])
    for k, expected in DEFAULT_LIBRI_K_COUNTS.items():
        assert sum(s[k] for s in splits) == expected
    assert sum(sum(s.values()) for s in splits) == 10000


def test_eval_tone_invariance_aggregation() -> None:
    metas = [
        {
            "source": "ami_sdm",
            "num_overlaps": 1,
            "duration_sec": 8.0,
            "segments": [
                {"speaker": "spk1", "start": 0.5, "end": 3.0, "text": "hello there friend"},
                {"speaker": "spk1", "start": 4.0, "end": 7.0, "text": "how are you doing"},
            ],
        },
        {
            "source": "notsofar_sc",
            "num_overlaps": 2,
            "duration_sec": 8.0,
            "segments": [
                {"speaker": "spk1", "start": 0.5, "end": 3.5, "text": "first speaker talking"},
                {"speaker": "spk2", "start": 2.5, "end": 6.5, "text": "second speaker replies"},
            ],
        },
    ]
    orig_preds = [
        "[00.5-03.0] <spk1> hello there friend\n[04.0-07.0] <spk1> how are you doing",
        "[00.5-03.5] <spk1> first speaker talking\n[02.5-06.5] <spk2> second speaker replies",
    ]
    # Shifted twin causes a phantom split on clip 0 (spk1 -> spk1 + spk2) while keeping words accurate!
    shifted_preds = [
        "[00.5-03.0] <spk1> hello there friend\n[04.0-07.0] <spk2> how are you doing",
        "[00.5-03.5] <spk1> first speaker talking\n[02.5-06.5] <spk2> second speaker replies",
    ]
    rep = aggregate_counterfactual_scores(orig_preds, shifted_preds, metas)
    assert rep["orig_cpWER"] == 0.0 and rep["shifted_cpWER"] > 0.0 and rep["delta_cpWER"] > 0.0
    assert rep["orig_agnostic_wer"] == 0.0 and rep["shifted_agnostic_wer"] == 0.0
    assert rep["orig_count_acc"] == 100.0 and rep["shifted_count_acc"] == 50.0
    assert rep["phantom_split_rate"] == 50.0 and rep["new_phantom_split_rate"] == 50.0
    assert "ami_sdm_overlap" in rep["by_source"] and "notsofar_sc" in rep["by_source"]


def _extract_dataclass_fields_from_ast(py_files: list[Path]) -> set[str]:
    names: set[str] = set()
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                        names.add(item.target.id)
    return names


def test_v6_sft_yaml_schema_validation() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    v6_path = repo_root / "competition" / "configs" / "gemma4-e2b-diar-v6-tone-fft.yaml"
    v5_path = repo_root / "competition" / "configs" / "gemma4-e2b-diar-v5-rich-hot.yaml"

    # Parse with YAML 1.2 (ruamel.yaml), matching HaloArgumentParser._load_yaml!
    v6_cfg = YAML(typ="safe").load(v6_path)
    v5_cfg = YAML(typ="safe").load(v5_path)
    assert isinstance(v6_cfg, dict) and v6_cfg

    # Verify with standard PyYAML as well.
    assert yaml.safe_load(v6_path.read_text(encoding="utf-8")) == dict(v6_cfg)

    # Every key must exist in SFTConfig, ModelConfig, or Halo's SFT/script/parallelism dataclasses.
    allowed_fields = (
        {f.name for f in dataclasses.fields(SFTConfig) if f.init}
        | {f.name for f in dataclasses.fields(ModelConfig) if f.init}
        | _extract_dataclass_fields_from_ast(
            [
                repo_root / "halo" / "configs" / "sft.py",
                repo_root / "halo" / "configs" / "script_arguments.py",
                repo_root / "halo" / "configs" / "parallelism_arguments.py",
            ]
        )
    )
    unknown = sorted(set(v6_cfg.keys()) - allowed_fields)
    assert not unknown, f"Undeclared Halo SFT config keys in v6 YAML: {unknown}"
    # Exact key-set parity with proven v5-rich-hot config (zero unverified keys, no invalid group_by_length).
    assert set(v6_cfg.keys()) == set(v5_cfg.keys()), f"Key diff vs v5: {set(v6_cfg) ^ set(v5_cfg)}"
    assert "group_by_length" not in v6_cfg

    # Verify required v6 high-GPU-utilization hyperparameters.
    assert v6_cfg["model_name_or_path"] == "/tmp/gemma4-e2b-v5-base"
    assert v6_cfg["dataset"] == ["vasanth009/halo-gemma4-v6-tone-train@train"]
    assert v6_cfg["per_device_train_batch_size"] == 16
    assert v6_cfg["gradient_accumulation_steps"] == 1
    assert v6_cfg["gradient_checkpointing"] is False
    assert v6_cfg["use_liger_kernel"] is True
    assert v6_cfg["optim"] == "adamw_torch_fused"
    assert v6_cfg["tf32"] is True and v6_cfg["bf16"] is True
    assert v6_cfg["dataloader_num_workers"] == 12
    assert v6_cfg["dataloader_pin_memory"] is True
    assert v6_cfg["dataloader_prefetch_factor"] == 4
    assert abs(float(v6_cfg["learning_rate"]) - 7.5e-6) < 1e-12
    assert abs(float(v6_cfg["num_train_epochs"]) - 1.5) < 1e-9
    assert v6_cfg["warmup_steps"] == 120
    assert v6_cfg["save_steps"] == 400 and v6_cfg["eval_steps"] == 400
    assert v6_cfg["save_only_model"] is True and v6_cfg["hub_strategy"] == "end"
    assert "model.language_model.embed_tokens.weight" in v6_cfg["freeze_layers_patterns"]
    assert "model.vision_tower.*" in v6_cfg["freeze_layers_patterns"]


def main() -> None:
    tests = [
        test_tone_augment_exact_length_finiteness_and_modes,
        test_tone_augment_f0_estimator,
        test_tone_augment_non_overlap_safety_and_contrast,
        test_mcar_v4_reward_mask_parallel_and_regex,
        test_v6_dataset_multiturn_and_close_f0,
        test_eval_tone_invariance_aggregation,
        test_v6_sft_yaml_schema_validation,
    ]
    for fn in tests:
        fn()
        sys.stdout.write(f"PASS {fn.__name__}\n")
        sys.stdout.flush()
    sys.stdout.write(f"ALL_{len(tests)}_V6_UNIT_TESTS_PASSED\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
