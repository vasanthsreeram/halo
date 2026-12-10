"""Comprehensive CPU unit tests for the v6 tone-invariant data, MCAR v4 RLVR, eval, and SFT config pipeline."""

import ast
import copy
import dataclasses
import io
import json
import math
import multiprocessing
import random
import re
import sys
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import datasets  # noqa: F401
import numpy as np
import peft  # noqa: F401
import soundfile as sf
import torch
import transformers
import yaml
from peft import LoraConfig, get_peft_model
from ruamel.yaml import YAML
from torch import nn
from transformers import (  # noqa: F401
    AutoProcessor,
    LogitsProcessorList,
    RepetitionPenaltyLogitsProcessor,
    TemperatureLogitsWarper,
    TopPLogitsWarper,
)
from trl import ModelConfig, SFTConfig

# Host dev environments with transformers 4.x lack transformers 5.x's Gemma 4 AutoModelForMultimodalLM class.
if not hasattr(sys.modules["transformers"], "AutoModelForMultimodalLM"):
    sys.modules["transformers"].__dict__["AutoModelForMultimodalLM"] = transformers.AutoModelForCausalLM

from safetensors.torch import load_file as safetensors_load_file  # noqa: E402
from safetensors.torch import save_file as safetensors_save_file  # noqa: E402

from competition.blend_checkpoints import blend_safetensors_models
from competition.build_precision_parallel_dataset import build_precision_parallel_rows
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
from competition.build_v12_full960h_diverse_dataset import _make_clean_1spk_row
from competition.eval_diarization_stt import decode_wav_bytes, score_clip  # noqa: E402
from competition.eval_ood_benchmark import _decode_to_16k_mono  # noqa: E402
from competition.eval_tone_invariance import aggregate_counterfactual_scores  # noqa: E402
from competition.tone_augment import (  # noqa: E402
    TARGET_SR,
    apply_turn_tone_shift,
    augment_clip_intra_speaker_turns,
    estimate_median_f0,
)
from competition.train_rlvr_diar import (  # noqa: E402
    GreedyAnchorMixedLogitsProcessor,
    MaskedPLEAdapter,
    _build_curriculum_pool,
    _build_micro_sft_pools,
    _build_trainable_optim,
    _generate_completions_oom_safe,
    _repeat_batch,
    _sample_micro_sft_schedule,
    attach_ple_adapter,
    build_completion_mask,
    build_completion_only_labels,
    collect_ple_active_ids,
    compute_completion_ce_loss,
    compute_grpo_ppo_loss,
    compute_mcar_reward,
    format_step_log,
    make_greedy_anchor_processor_factory,
    merge_and_reattach_adapters,
    per_token_logprobs,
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
    all_modes = ("loudness", "spectral_tilt", "room_reverb", "combo", "pitch_prosody", "random")
    for n_samples in (0, 40, 255, 16001, 40000):
        wav = _synth_harmonic_voice(150.0, n_samples / TARGET_SR, amp=0.95)[:n_samples]
        if wav.shape[0] < n_samples:
            wav = np.pad(wav, (0, n_samples - wav.shape[0]))
        for mode in all_modes:
            out = apply_turn_tone_shift(wav, TARGET_SR, rng, mode=mode)
            assert out.shape == (n_samples,), f"length drift in {mode}: {out.shape} != {(n_samples,)}"
            assert out.dtype == np.float32
            assert np.all(np.isfinite(out)), f"non-finite in {mode}"
            if n_samples > 0:
                assert float(np.max(np.abs(out))) <= 0.98 + 1e-6, f"peak > 0.98 in {mode}"

    # Verify ALL modes (including backward-compat pitch_prosody alias) preserve biological F0 & vocal-tract formants!
    t = np.arange(2 * TARGET_SR, dtype=np.float32) / float(TARGET_SR)
    voice_150 = _synth_harmonic_voice(150.0, 2.0, amp=0.25)
    # Add 3 distinct formant-band spectral peaks (F1=600 Hz, F2=1650 Hz, F3=2700 Hz, all multiples of 150 Hz).
    formant_sig = (
        voice_150
        + 0.12 * np.sin(2.0 * math.pi * 600.0 * t).astype(np.float32)
        + 0.10 * np.sin(2.0 * math.pi * 1650.0 * t).astype(np.float32)
        + 0.08 * np.sin(2.0 * math.pi * 2700.0 * t).astype(np.float32)
    )
    freqs = np.fft.rfftfreq(formant_sig.shape[0], d=1.0 / float(TARGET_SR))

    for mode in all_modes:
        for s in range(8):
            out = apply_turn_tone_shift(formant_sig, TARGET_SR, random.Random(200 + s), mode=mode)
            assert out.shape == formant_sig.shape
            f0_out = estimate_median_f0(out, TARGET_SR)
            assert abs(f0_out - 150.0) <= 3.5, f"{mode} warped F0: {f0_out} Hz != 150 Hz"
            mag = np.abs(np.fft.rfft(out))
            for f_hz in (600.0, 1650.0, 2700.0):
                band = (freqs >= f_hz - 60.0) & (freqs <= f_hz + 60.0)
                peak_f = float(freqs[band][int(np.argmax(mag[band]))])
                assert abs(peak_f - f_hz) <= 5.0, f"{mode} warped formant {f_hz} Hz -> {peak_f} Hz"

    # Verify each formant-preserving mode produces a genuine acoustic transformation (non-no-op) & determinism.
    in_rms = float(np.sqrt(np.mean(formant_sig * formant_sig)))
    loud_out = apply_turn_tone_shift(formant_sig, TARGET_SR, random.Random(301), mode="loudness")
    loud_db = abs(20.0 * math.log10((float(np.sqrt(np.mean(loud_out * loud_out))) + 1e-8) / (in_rms + 1e-8)))
    assert loud_db >= 2.5, f"loudness shift too small: {loud_db:.2f} dB"

    tilt_out = apply_turn_tone_shift(formant_sig, TARGET_SR, random.Random(302), mode="spectral_tilt")
    in_spec = np.abs(np.fft.rfft(formant_sig)) ** 2
    out_spec = np.abs(np.fft.rfft(tilt_out)) ** 2
    lo_mask = (freqs >= 100.0) & (freqs <= 700.0)
    hi_mask = (freqs >= 1500.0) & (freqs <= 4000.0)
    ratio_in = float(np.sum(in_spec[hi_mask]) / (np.sum(in_spec[lo_mask]) + 1e-12))
    ratio_out = float(np.sum(out_spec[hi_mask]) / (np.sum(out_spec[lo_mask]) + 1e-12))
    tilt_db = abs(10.0 * math.log10((ratio_out + 1e-12) / (ratio_in + 1e-12)))
    assert tilt_db >= 2.0, f"spectral_tilt change too small: {tilt_db:.2f} dB"

    # Room reverb must be deterministic and create a realistic reverberant decay tail after a short burst.
    burst = np.zeros(TARGET_SR, dtype=np.float32)
    burst[: int(0.1 * TARGET_SR)] = _synth_harmonic_voice(180.0, 0.1, amp=0.35)
    rev_a = apply_turn_tone_shift(burst, TARGET_SR, random.Random(303), mode="room_reverb")
    rev_b = apply_turn_tone_shift(burst, TARGET_SR, random.Random(303), mode="room_reverb")
    assert np.array_equal(rev_a, rev_b), "room_reverb is not deterministic for identical RNG seed!"
    tail_rms = float(np.sqrt(np.mean(rev_a[int(0.12 * TARGET_SR) : int(0.28 * TARGET_SR)] ** 2)))
    assert tail_rms > 0.002, f"room_reverb produced negligible decay tail: {tail_rms}"

    alias_out = apply_turn_tone_shift(formant_sig, TARGET_SR, random.Random(304), mode="pitch_prosody")
    assert float(np.max(np.abs(alias_out - formant_sig))) > 0.02, "pitch_prosody alias was a no-op"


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
            dur = 2.0 + 0.55 * (u_i % 5)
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

    # End-to-end v6.1 balanced compact (50% of k=2..5) + multi-turn (50% of k=2..5 + 100% of k=1) synthesis!
    k_counts = {1: 14, 2: 24, 3: 24, 4: 22, 5: 16}
    rows = synthesize_multiturn_tone_libri_rows(pool, k_counts, random.Random(2032), spk_f0=spk_f0)
    assert len(rows) == 100, f"Expected 100 rows, got {len(rows)}"

    compact_rows = []
    multiturn_rows = []
    k1_rows = []
    k2plus_compact_by_k: dict[int, int] = {2: 0, 3: 0, 4: 0, 5: 0}
    k2plus_multiturn_by_k: dict[int, int] = {2: 0, 3: 0, 4: 0, 5: 0}
    for row in rows:
        meta = json.loads(row["meta"])
        k = meta["num_speakers"]
        n_turns = len(meta["segments"])
        style = meta["libri_style"]
        asst_txt = row["messages"][1]["content"]
        assert len(asst_txt) < 1250
        wav = decode_wav_bytes(row["audios"][0])
        assert float(np.max(np.abs(wav))) <= 0.93

        if k == 1:
            k1_rows.append(meta)
            assert style == "multiturn", "k=1 clips must always be multi-turn anti-split monologues!"
            assert n_turns >= 3
            assert 1 <= meta["tone_shifted_turns"] < n_turns
            multiturn_rows.append(meta)
        elif style == "compact":
            compact_rows.append(meta)
            k2plus_compact_by_k[k] += 1
            assert n_turns == k, f"Compact clip must have 1 turn/spk: got {n_turns} turns for k={k}"
            assert 5.0 <= meta["duration_sec"] <= 14.0 + 1e-6, f"Compact duration out of 5-14s: {meta['duration_sec']}"
            assert meta["tone_shifted_turns"] == 0, "Compact clips must have 0% tone shift!"
        else:
            assert style == "multiturn"
            multiturn_rows.append(meta)
            k2plus_multiturn_by_k[k] += 1
            assert n_turns > k, f"Multi-turn clip must have returning speakers: {n_turns} turns for k={k}"
            assert meta["duration_sec"] <= 24.0 + 1e-6

    # Verify exact 50% compact / 50% multi-turn split across every k in {2,3,4,5}, and 100% multi-turn for k=1.
    assert len(k1_rows) == 14
    assert len(compact_rows) == 43 and len(multiturn_rows) == 57
    for k in (2, 3, 4, 5):
        expected_half = k_counts[k] // 2
        assert k2plus_compact_by_k[k] == expected_half, f"k={k} compact={k2plus_compact_by_k[k]} != {expected_half}"
        assert k2plus_multiturn_by_k[k] == k_counts[k] - expected_half

    mt_avg_tps = float(np.mean([len(m["segments"]) / float(m["num_speakers"]) for m in multiturn_rows]))
    assert mt_avg_tps >= 2.0, f"Expected multi-turn avg turns/spk >= 2.0, got {mt_avg_tps:.3f}"
    mt_shifted_rate = sum(1 for m in multiturn_rows if m["tone_shifted_turns"] > 0) / len(multiturn_rows)
    assert mt_shifted_rate >= 0.55, f"Expected most multi-turn clips to have formant-safe shifts, got {mt_shifted_rate:.3f}"
    compact_hard_rate = sum(1 for m in compact_rows if m["hard_f0_pair"]) / len(compact_rows)
    assert compact_hard_rate <= 0.40, f"Compact clips should preserve natural distinct voices, got hard_f0={compact_hard_rate:.3f}"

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


def test_masked_ple_adapter_lifecycle_and_merge() -> None:
    torch.manual_seed(1234)
    vocab_size = 512
    emb_dim = 35 * 8
    embed_scale = 16.0

    class ScaledEmbedding(nn.Embedding):
        def __init__(self, num_embeddings: int, embedding_dim: int, padding_idx: int, scale: float) -> None:
            super().__init__(num_embeddings, embedding_dim, padding_idx=padding_idx)
            self.scalar_embed_scale = scale
            self.embed_scale = nn.Buffer(torch.tensor(scale), persistent=False)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            return super().forward(input_ids) * self.embed_scale.to(self.weight.dtype)

    class MockLanguageModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens_per_layer = ScaledEmbedding(vocab_size, emb_dim, padding_idx=0, scale=embed_scale)

    class MockMultimodalModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.language_model = MockLanguageModel()

    mock_model = MockMultimodalModel()
    base_emb = mock_model.language_model.embed_tokens_per_layer
    orig_weight = base_emb.weight.detach().clone()

    active_ids = [0, 3, 7, 15, 42, 128, 255, 311]
    inactive_ids = [i for i in range(vocab_size) if i not in set(active_ids)]
    all_ids = torch.arange(vocab_size, dtype=torch.long)
    active_t = torch.tensor(active_ids, dtype=torch.long)
    inactive_t = torch.tensor(inactive_ids, dtype=torch.long)

    with torch.no_grad():
        base_out_all = base_emb(all_ids).clone()

    adapter = attach_ple_adapter(mock_model, active_ids=active_ids, r=8, ple_scale=1.0)
    assert mock_model.language_model.embed_tokens_per_layer is adapter
    assert adapter.weight is base_emb.weight
    assert not adapter.weight.requires_grad
    assert adapter.padding_idx == 0
    assert adapter.num_embeddings == vocab_size
    assert adapter.embedding_dim == emb_dim
    assert abs(float(adapter.embed_scale) - embed_scale) < 1e-6

    # 1. Initial output delta must be bit-exact 0.0 across all tokens (active + inactive).
    with torch.no_grad():
        init_out_all = adapter(all_ids)
    assert torch.equal(init_out_all, base_out_all), "Initial MaskedPLEAdapter delta is not bit-exact 0.0!"

    # 2. Backward + optimizer step on mixed active (including pad_token_id=0) and inactive tokens.
    optim = torch.optim.AdamW(adapter.trainable_parameters(), lr=5e-2, weight_decay=0.0)
    batch_ids = torch.tensor([[0, 3, 1, 2, 7, 42, 99, 255], [15, 128, 311, 500, 501, 0, 42, 17]], dtype=torch.long)
    target = torch.randn((batch_ids.shape[0], batch_ids.shape[1], emb_dim), dtype=torch.float32)

    for _ in range(3):
        optim.zero_grad(set_to_none=True)
        out = adapter(batch_ids)
        loss = nn.functional.mse_loss(out, target)
        loss.backward()
        assert base_emb.weight.grad is None
        optim.step()

    assert torch.equal(base_emb.weight.data, orig_weight), "Frozen base_emb.weight mutated during training!"
    with torch.no_grad():
        adapted_out_all = adapter(all_ids)
    assert torch.equal(adapted_out_all[inactive_t], base_out_all[inactive_t]), (
        "Inactive rows drifted from bit-exact 0.0 delta!"
    )
    active_diff = (adapted_out_all[active_t] - base_out_all[active_t]).abs()
    assert float(active_diff.max().item()) > 1e-2, "Active rows failed to update!"
    assert float((adapted_out_all[0] - base_out_all[0]).abs().max().item()) > 1e-2, "pad_token_id=0 failed to update!"

    # Inactive-only backward must produce zero gradient and leave parameters untouched.
    prev_a = adapter.ple_A.detach().clone()
    prev_b = adapter.ple_B.detach().clone()
    optim.zero_grad(set_to_none=True)
    inactive_batch = torch.tensor([[1, 2, 5, 99, 500]], dtype=torch.long)
    out_inact = adapter(inactive_batch)
    assert not out_inact.requires_grad, "CPU inactive-only forward should short-circuit to frozen base_emb"
    assert torch.equal(adapter.ple_A.detach(), prev_a)
    assert torch.equal(adapter.ple_B.detach(), prev_b)

    # 3. disabled() context manager must return bit-exact unmodified base output and restore cleanly on exception.
    with torch.no_grad(), adapter.disabled():
        disabled_out_all = adapter(all_ids)
    assert torch.equal(disabled_out_all, base_out_all), "disabled() output did not match frozen base_emb!"
    with torch.no_grad():
        assert torch.equal(adapter(all_ids), adapted_out_all), "Adapter did not re-enable after disabled()!"
    try:
        with adapter.disabled():
            raise RuntimeError("expected test error")
    except RuntimeError:
        pass
    with torch.no_grad():
        assert torch.equal(adapter(all_ids), adapted_out_all), "Adapter stayed disabled after exception!"

    # 4. Checkpoint save/restore round-trip parity.
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_file = Path(tmpdir) / "ple_adapter.pt"
        torch.save(adapter.checkpoint_state(), ckpt_file)
        loaded_state = torch.load(ckpt_file, map_location="cpu", weights_only=False)
        clone_emb = ScaledEmbedding(vocab_size, emb_dim, padding_idx=0, scale=embed_scale)
        clone_emb.weight.data.copy_(orig_weight)
        restored = MaskedPLEAdapter(clone_emb, active_ids=loaded_state["active_ids"], r=loaded_state["r"])
        restored.load_checkpoint_state(loaded_state)
        with torch.no_grad():
            assert torch.equal(restored(all_ids), adapted_out_all), "Restored PLE checkpoint output mismatch!"

    # 5. merge_into_base() must produce equivalent outputs (<1e-5 active, 0.0 inactive) and unwrap cleanly.
    unwrapped = adapter.merge_into_base()
    assert unwrapped is base_emb
    assert mock_model.language_model.embed_tokens_per_layer is base_emb
    assert isinstance(mock_model.language_model.embed_tokens_per_layer, ScaledEmbedding)
    assert torch.equal(base_emb.weight.data[inactive_t], orig_weight[inactive_t]), (
        "merge_into_base() modified inactive rows!"
    )

    with torch.no_grad():
        merged_out_all = mock_model.language_model.embed_tokens_per_layer(all_ids)
    assert torch.equal(merged_out_all[inactive_t], adapted_out_all[inactive_t]), (
        "Post-merge inactive outputs not bit-exact!"
    )
    max_err_active = float((merged_out_all[active_t] - adapted_out_all[active_t]).abs().max().item())
    max_err_all = float((merged_out_all - adapted_out_all).abs().max().item())
    assert max_err_active < 1e-5, f"Post-merge active max_abs_err too high: {max_err_active}"
    assert max_err_all < 1e-5, f"Post-merge overall max_abs_err too high: {max_err_all}"

    # Second merge_into_base() call must be safely idempotent (no double-adding).
    adapter.merge_into_base()
    with torch.no_grad():
        assert torch.equal(mock_model.language_model.embed_tokens_per_layer(all_ids), merged_out_all)

    # 6. Plain nn.Embedding (without embed_scale) must also work and merge cleanly.
    plain_emb = nn.Embedding(64, 32)
    plain_adapter = MaskedPLEAdapter(plain_emb, active_ids=[0, 5, 10], r=4, ple_scale=0.5)
    assert not hasattr(plain_adapter, "embed_scale")
    with torch.no_grad():
        plain_adapter.ple_B.fill_(0.25)
        pre_plain = plain_adapter(torch.arange(64)).clone()
    plain_adapter.merge_into_base()
    with torch.no_grad():
        post_plain = plain_emb(torch.arange(64))
    assert float((post_plain - pre_plain).abs().max().item()) < 1e-5

    # 7. bfloat16 base embedding with float32 PLE params preserves bf16 dtype, bit-exact inactive rows, and clean merge.
    bf16_emb = ScaledEmbedding(64, 32, padding_idx=0, scale=16.0).to(torch.bfloat16)
    bf16_orig_w = bf16_emb.weight.detach().clone()
    bf16_adapter = MaskedPLEAdapter(bf16_emb, active_ids=[0, 4, 9], r=4, ple_scale=1.0)
    with torch.no_grad():
        assert torch.equal(bf16_adapter(torch.arange(64)), bf16_emb(torch.arange(64)))
        bf16_adapter.ple_B.fill_(0.1)
        pre_bf16 = bf16_adapter(torch.arange(64)).clone()
    assert pre_bf16.dtype == torch.bfloat16
    bf16_inact = torch.tensor([i for i in range(64) if i not in (0, 4, 9)], dtype=torch.long)
    bf16_adapter.merge_into_base()
    with torch.no_grad():
        post_bf16 = bf16_emb(torch.arange(64))
    assert torch.equal(bf16_emb.weight.data[bf16_inact], bf16_orig_w[bf16_inact])
    assert torch.equal(post_bf16[bf16_inact], pre_bf16[bf16_inact])
    assert float((post_bf16.float() - pre_bf16.float()).abs().max().item()) < 5e-2


def test_collect_ple_active_ids_and_gemma4_peft_merge() -> None:
    vocab_size = 256

    class MockTokenizer:
        pad_token_id = 0
        unk_token_id = 1

        def __init__(self) -> None:
            self._tok2id: dict[str, int] = {
                "<pad>": 0,
                "<unk>": 1,
                "[": 2,
                "]": 3,
                "-": 4,
                ".": 5,
                "\n": 6,
            }
            nxt = 10
            for i in range(1, 9):
                self._tok2id[f"<spk{i}>"] = nxt
                nxt += 1
            for d in range(10):
                self._tok2id[str(d)] = nxt
                nxt += 1
            for word in ("hello", "world", "meeting", "rareword", "ultrarare", "oov_high"):
                self._tok2id[word] = nxt
                nxt += 1
            self._tok2id["oov_high"] = vocab_size + 10

        def convert_tokens_to_ids(self, token: str) -> int:
            return self._tok2id.get(token, self.unk_token_id)

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            if text in self._tok2id:
                return [self._tok2id[text]]
            ids = []
            for part in text.replace("\n", " \n ").split(" "):
                if not part:
                    continue
                if part in self._tok2id:
                    ids.append(self._tok2id[part])
                elif part.isdigit():
                    ids.extend(self._tok2id[ch] for ch in part)
            return ids

        def __call__(self, texts: list[str], add_special_tokens: bool = False) -> dict[str, list[list[int]]]:
            return {"input_ids": [self.encode(t, add_special_tokens=add_special_tokens) for t in texts]}

    tok = MockTokenizer()
    fake_ds = [
        {
            "messages": [
                {"role": "user", "content": [{"type": "audio"}]},
                {"role": "assistant", "content": "hello world hello meeting oov_high"},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": [{"type": "audio"}]},
                {"role": "assistant", "content": "hello world meeting rareword"},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": [{"type": "audio"}]},
                {"role": "assistant", "content": "hello ultrarare"},
            ]
        },
    ]
    active = collect_ple_active_ids(tok, fake_ds, vocab_size=vocab_size, ple_vocab_size=3, pad_id=0)
    active_set = set(active)
    assert active == sorted(active)
    assert all(0 <= tid < vocab_size for tid in active)
    assert 0 in active_set  # pad_token_id audio anchor
    for sym in ("<spk1>", "<spk8>", "[", "]", "-", ".", "\n", "0", "9"):
        assert tok.convert_tokens_to_ids(sym) in active_set, f"Missing mandatory symbol {sym}"
    # Top 3 transcript tokens are hello (4), world (2), meeting (2); ultrarare (1) should be excluded.
    assert tok.convert_tokens_to_ids("hello") in active_set
    assert tok.convert_tokens_to_ids("world") in active_set
    assert tok.convert_tokens_to_ids("meeting") in active_set
    assert tok.convert_tokens_to_ids("ultrarare") not in active_set

    # If transformers 5.x Gemma4ForCausalLM is available, verify full PeftModel + MaskedPLEAdapter + save/reload!
    if hasattr(transformers, "Gemma4TextConfig") and hasattr(transformers, "Gemma4ForCausalLM"):
        torch.manual_seed(77)
        tcfg = transformers.Gemma4TextConfig(
            vocab_size=64,
            vocab_size_per_layer_input=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            global_head_dim=8,
            hidden_size_per_layer_input=8,
            layer_types=["sliding_attention", "full_attention"],
            pad_token_id=0,
        )
        base_m = transformers.Gemma4ForCausalLM(tcfg)
        base_m.eval()
        inp = torch.tensor([[0, 2, 5, 11, 20, 31]], dtype=torch.long)
        with torch.no_grad():
            ref_logits_true = base_m(input_ids=inp).logits.clone()

        pm = get_peft_model(
            base_m,
            LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, bias="none", target_modules="all-linear", task_type="CAUSAL_LM"),
        )
        ple = attach_ple_adapter(pm, active_ids=[0, 2, 5, 11], r=4, ple_scale=1.0)
        ple_params = ple.trainable_parameters()
        ple_ids = {id(p) for p in ple_params}
        lora_params = [p for p in pm.parameters() if p.requires_grad and id(p) not in ple_ids]
        opt = torch.optim.AdamW(
            [{"params": lora_params, "weight_decay": 0.01}, {"params": ple_params, "weight_decay": 0.0}],
            lr=1e-2,
        )
        pm.train()
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            loss = pm(input_ids=inp).logits.pow(2).mean()
            loss.backward()
            opt.step()

        pm.eval()
        with torch.no_grad():
            with pm.disable_adapter(), ple.disabled():
                ref_logits_disabled = pm(input_ids=inp).logits.clone()
            adapted_logits = pm(input_ids=inp).logits.clone()

        assert float((ref_logits_disabled - ref_logits_true).abs().max().item()) < 1e-5
        assert float((adapted_logits - ref_logits_true).abs().max().item()) > 1e-4

        ple.merge_into_base()
        merged_m = pm.merge_and_unload()
        merged_m.eval()
        with torch.no_grad():
            merged_logits = merged_m(input_ids=inp).logits.clone()
        assert float((merged_logits - adapted_logits).abs().max().item()) < 1e-4

        with tempfile.TemporaryDirectory() as tmpdir:
            merged_m.save_pretrained(tmpdir)
            reloaded_m = transformers.Gemma4ForCausalLM.from_pretrained(tmpdir)
            reloaded_m.eval()
            state_keys = set(reloaded_m.state_dict().keys())
            assert not any("ple_A" in k or "ple_B" in k or "id_to_slot" in k for k in state_keys)
            with torch.no_grad():
                reloaded_logits = reloaded_m(input_ids=inp).logits.clone()
            assert float((reloaded_logits - merged_logits).abs().max().item()) < 1e-5


def _make_tiny_gemma4_peft(seed: int = 77, *, num_layers: int = 4, num_kv_shared: int = 2):
    torch.manual_seed(seed)
    layer_types = ["sliding_attention" if (i % 2 == 0) else "full_attention" for i in range(num_layers)]
    tcfg = transformers.Gemma4TextConfig(
        vocab_size=64,
        vocab_size_per_layer_input=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=num_layers,
        num_kv_shared_layers=num_kv_shared,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        global_head_dim=8,
        hidden_size_per_layer_input=8,
        layer_types=layer_types,
        pad_token_id=0,
    )
    base_m = transformers.Gemma4ForCausalLM(tcfg)
    pm = get_peft_model(
        base_m,
        LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, bias="none", target_modules="all-linear", task_type="CAUSAL_LM"),
    )
    return pm


def test_greedy_anchor_mixed_logits_processor_and_chunking() -> None:
    torch.manual_seed(2026)
    group_size = 4
    num_clips = 3
    total_b = num_clips * group_size
    vocab_size = 64
    seq_len = 10
    temp = 0.65
    top_p = 0.95
    anc_rp = 1.10
    samp_rp = 1.08

    # Construct input_ids with left padding (0s), repeated tokens, and mixed positive/negative logits.
    pad_lens = torch.tensor([0, 0, 0, 0, 3, 3, 3, 3, 2, 2, 2, 2], dtype=torch.long)
    input_ids = torch.randint(1, vocab_size, (total_b, seq_len), dtype=torch.long)
    for r in range(total_b):
        pl = int(pad_lens[r].item())
        if pl > 0:
            input_ids[r, :pl] = 0
        # Duplicate a real token to verify repetition penalty is applied at most once per unique token.
        input_ids[r, -1] = input_ids[r, -2]
    raw_scores = torch.randn((total_b, vocab_size), dtype=torch.float32) * 3.0

    proc = GreedyAnchorMixedLogitsProcessor(
        group_size=group_size,
        temperature=temp,
        top_p=top_p,
        anchor_repetition_penalty=anc_rp,
        sample_repetition_penalty=samp_rp,
        chunk_start_idx=0,
        prompt_ignore_length=pad_lens.clone(),
    )
    out_full = proc(input_ids, raw_scores)
    assert out_full.shape == raw_scores.shape

    # Exact parity vs HuggingFace reference processors on every single row!
    hf_anc_rp = RepetitionPenaltyLogitsProcessor(anc_rp, prompt_ignore_length=pad_lens.clone())
    hf_samp_rp = RepetitionPenaltyLogitsProcessor(samp_rp, prompt_ignore_length=pad_lens.clone())
    hf_temp = TemperatureLogitsWarper(temp)
    hf_top_p = TopPLogitsWarper(top_p)

    ref_anc_scores = hf_anc_rp(input_ids, raw_scores.clone())
    ref_samp_scores = hf_top_p(input_ids, hf_temp(input_ids, hf_samp_rp(input_ids, raw_scores.clone())))

    for r in range(total_b):
        if r % group_size == 0:
            expected_best = int(ref_anc_scores[r].argmax().item())
            finite_idx = torch.nonzero(torch.isfinite(out_full[r]), as_tuple=False).flatten().tolist()
            assert finite_idx == [expected_best], f"row {r} finite={finite_idx} != [{expected_best}]"
            assert abs(float(out_full[r, expected_best]) - float(ref_anc_scores[r, expected_best])) < 1e-6
            probs = torch.softmax(out_full[r], dim=-1)
            assert abs(float(probs[expected_best]) - 1.0) < 1e-6
            # Repeated multinomial draws must deterministically select expected_best every time.
            draws = torch.multinomial(probs.unsqueeze(0).expand(64, -1), num_samples=1).flatten()
            assert torch.all(draws == expected_best)
        else:
            ref_row = ref_samp_scores[r]
            out_row = out_full[r]
            assert torch.equal(torch.isfinite(out_row), torch.isfinite(ref_row)), f"top_p mask mismatch row {r}"
            fin = torch.isfinite(ref_row)
            assert float((out_row[fin] - ref_row[fin]).abs().max().item()) < 1e-5, f"sampled logit mismatch row {r}"

    # Verify OOM chunk slicing with chunk_start_idx matches full-batch output bit-for-bit across all chunk sizes!
    for chunk_bs in (1, 2, 3, 4, 5, 7):
        chunks = []
        for start in range(0, total_b, chunk_bs):
            end = min(total_b, start + chunk_bs)
            c_proc = GreedyAnchorMixedLogitsProcessor(
                group_size=group_size,
                temperature=temp,
                top_p=top_p,
                anchor_repetition_penalty=anc_rp,
                sample_repetition_penalty=samp_rp,
                chunk_start_idx=start,
                prompt_ignore_length=pad_lens[start:end].clone(),
            )
            chunks.append(c_proc(input_ids[start:end], raw_scores[start:end]))
        merged = torch.cat(chunks, dim=0)
        assert torch.equal(merged, out_full), f"chunk_bs={chunk_bs} diverged from full-batch output!"

    # End-to-end model.generate() verification on tiny Gemma4ForCausalLM + PeftModel with hostile generation_config.
    if hasattr(transformers, "Gemma4TextConfig") and hasattr(transformers, "Gemma4ForCausalLM"):
        pm = _make_tiny_gemma4_peft(seed=108, num_layers=2, num_kv_shared=0)
        pm.eval()
        pm.config.use_cache = True
        # Poison generation_config with stale values to verify top_k=0/temperature=1.0/top_p=1.0/rp=1.0 override cleanly.
        pm.generation_config.top_k = 5
        pm.generation_config.top_p = 0.4
        pm.generation_config.temperature = 2.5
        pm.generation_config.repetition_penalty = 2.0
        pm.generation_config.do_sample = True

        uniq_ids = torch.tensor([[0, 0, 5, 11, 17, 23], [3, 9, 14, 19, 25, 31]], dtype=torch.long)
        uniq_mask = torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]], dtype=torch.long)
        uniq_batch = {"input_ids": uniq_ids, "attention_mask": uniq_mask}
        plen = int(uniq_ids.shape[1])

        # Reference standalone greedy generation (do_sample=False, repetition_penalty=1.10).
        with torch.inference_mode():
            ref_greedy = pm.generate(
                **uniq_batch,
                max_new_tokens=10,
                do_sample=False,
                repetition_penalty=1.10,
                pad_token_id=0,
                eos_token_id=[63],
            )[:, plen:]

        rep_batch = _repeat_batch(uniq_batch, group_size, batch_dim=2)
        factory = make_greedy_anchor_processor_factory(
            group_size=group_size,
            temperature=0.85,
            top_p=0.95,
            anchor_repetition_penalty=1.10,
            sample_repetition_penalty=1.08,
        )
        fused_gen_kwargs = {
            "max_new_tokens": 10,
            "do_sample": True,
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": 0,
            "repetition_penalty": 1.0,
            "pad_token_id": 0,
            "eos_token_id": [63],
        }

        torch.manual_seed(111)
        out_a, used_bs_a = _generate_completions_oom_safe(
            pm, rep_batch, plen, 0, fused_gen_kwargs, max_chunk_bs=8, logits_processor_factory=factory
        )
        torch.manual_seed(999)
        out_b, used_bs_b = _generate_completions_oom_safe(
            pm, rep_batch, plen, 0, fused_gen_kwargs, max_chunk_bs=3, logits_processor_factory=factory
        )
        assert used_bs_a == 8 and used_bs_b == 3
        assert out_a.shape == (8, 10) and out_b.shape == (8, 10)
        # Anchor rows (0, 4) MUST match standalone greedy bit-for-bit across different seeds & OOM chunk splits!
        assert torch.equal(out_a[0], ref_greedy[0]), "Clip 0 anchor mismatch vs standalone greedy!"
        assert torch.equal(out_a[4], ref_greedy[1]), "Clip 1 anchor mismatch vs standalone greedy!"
        assert torch.equal(out_b[0], ref_greedy[0]), "Chunked clip 0 anchor mismatch vs standalone greedy!"
        assert torch.equal(out_b[4], ref_greedy[1]), "Chunked clip 1 anchor mismatch vs standalone greedy!"
        # Sampled rows across different seeds should not all collapse identically to greedy.
        samp_rows_a = torch.cat([out_a[1:4], out_a[5:8]], dim=0)
        samp_rows_b = torch.cat([out_b[1:4], out_b[5:8]], dim=0)
        assert not torch.equal(samp_rows_a, samp_rows_b), "Sampled rollouts unexpectedly deterministic across seeds!"


def test_per_token_logprobs_logits_to_keep_parity() -> None:
    if hasattr(transformers, "Gemma4TextConfig") and hasattr(transformers, "Gemma4ForCausalLM"):
        for grad_ckpt in (False, True):
            pm = _make_tiny_gemma4_peft(seed=512, num_layers=4, num_kv_shared=2)
            ple = attach_ple_adapter(pm, active_ids=[0, 5, 11, 20, 21, 30], r=4, ple_scale=1.0)
            with torch.no_grad():
                ple.ple_B.fill_(0.05)
            pm.config.use_cache = False
            if grad_ckpt:
                pm.enable_input_require_grads()
                pm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

            prompt_ids = torch.tensor(
                [
                    [0, 0, 5, 6, 7, 8, 9, 10, 11, 12],
                    [4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
                ],
                dtype=torch.long,
            )
            prompt_mask = torch.tensor(
                [
                    [0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
                    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
                ],
                dtype=torch.long,
            )
            comp_ids = torch.tensor(
                [
                    [20, 21, 22, 23, 1, 0, 0],
                    [30, 31, 32, 33, 34, 35, 1],
                ],
                dtype=torch.long,
            )
            comp_mask = torch.tensor(
                [
                    [1, 1, 1, 1, 1, 0, 0],
                    [1, 1, 1, 1, 1, 1, 1],
                ],
                dtype=torch.long,
            )
            full_inputs = {
                "input_ids": torch.cat([prompt_ids, comp_ids], dim=1),
                "attention_mask": torch.cat([prompt_mask, comp_mask], dim=1),
            }
            plen = int(prompt_ids.shape[1])
            clen = int(comp_ids.shape[1])

            # Confirm Gemma4 + PeftModel honors logits_to_keep and returns exactly [B, clen + 1, V].
            pm.eval()
            with torch.no_grad():
                sliced_out = pm(**full_inputs, logits_to_keep=clen + 1)
                assert sliced_out.logits.shape == (2, clen + 1, 64), f"Unexpected logits shape: {sliced_out.logits.shape}"

            # Full-sequence reference forward + backward.
            pm.train()
            pm.zero_grad(set_to_none=True)
            full_logits = pm(**full_inputs).logits[:, plen - 1 : -1, :].float()
            ref_lp = -nn.functional.cross_entropy(
                full_logits.reshape(-1, 64),
                comp_ids.reshape(-1),
                reduction="none",
            ).view(comp_ids.shape)
            (ref_lp * comp_mask.float()).sum().backward()
            ref_grads = {n: p.grad.detach().clone() for n, p in pm.named_parameters() if p.requires_grad and p.grad is not None}

            # Optimized per_token_logprobs (with logits_to_keep=comp_len+1) forward + backward.
            pm.zero_grad(set_to_none=True)
            opt_lp = per_token_logprobs(pm, full_inputs, plen, comp_ids, chunk_size=16)
            (opt_lp * comp_mask.float()).sum().backward()
            opt_grads = {n: p.grad.detach().clone() for n, p in pm.named_parameters() if p.requires_grad and p.grad is not None}

            lp_err = float((opt_lp - ref_lp).abs().max().item())
            assert lp_err < 1e-5, f"grad_ckpt={grad_ckpt} logprob max_abs_err={lp_err}"
            assert set(opt_grads.keys()) == set(ref_grads.keys())
            max_grad_err = max(float((opt_grads[n] - ref_grads[n]).abs().max().item()) for n in ref_grads)
            assert max_grad_err < 1e-4, f"grad_ckpt={grad_ckpt} grad max_abs_err={max_grad_err}"

            # Empty completion edge case.
            empty_comp = torch.empty((2, 0), dtype=torch.long)
            empty_lp = per_token_logprobs(pm, full_inputs, plen, empty_comp)
            assert empty_lp.shape == (2, 0)

    # Verify fallback on models that reject or ignore logits_to_keep.
    torch.manual_seed(9)
    full_seq_logits = torch.randn((2, 12, 32), dtype=torch.float32)
    dummy_comp = torch.randint(0, 32, (2, 5), dtype=torch.long)
    dummy_inputs = {"input_ids": torch.randint(0, 32, (2, 12), dtype=torch.long)}

    class NoKeepArgModel:
        def __call__(self, input_ids):
            return type("Out", (), {"logits": full_seq_logits})()

    class IgnoreKeepArgModel:
        def __call__(self, input_ids, logits_to_keep=0):
            return type("Out", (), {"logits": full_seq_logits})()

    class HonorKeepArgModel:
        def __call__(self, input_ids, logits_to_keep=0):
            return type("Out", (), {"logits": full_seq_logits[:, -logits_to_keep:, :]})()

    lp_no_arg = per_token_logprobs(NoKeepArgModel(), dummy_inputs, prompt_len=7, completion_ids=dummy_comp)
    lp_ignored = per_token_logprobs(IgnoreKeepArgModel(), dummy_inputs, prompt_len=7, completion_ids=dummy_comp)
    lp_honored = per_token_logprobs(HonorKeepArgModel(), dummy_inputs, prompt_len=7, completion_ids=dummy_comp)
    assert torch.allclose(lp_no_arg, lp_honored, atol=1e-6)
    assert torch.allclose(lp_ignored, lp_honored, atol=1e-6)


def test_ppo_epoch0_old_lp_detach_parity() -> None:
    if not (hasattr(transformers, "Gemma4TextConfig") and hasattr(transformers, "Gemma4ForCausalLM")):
        return

    pm_ref = _make_tiny_gemma4_peft(seed=303, num_layers=4, num_kv_shared=2)
    pm_ref.config.use_cache = False
    pm_opt = copy.deepcopy(pm_ref)
    pm_oom = copy.deepcopy(pm_ref)

    torch.manual_seed(404)
    active_b, plen, clen = 6, 8, 6
    prompt_ids = torch.randint(1, 60, (active_b, plen), dtype=torch.long)
    comp_ids = torch.randint(1, 60, (active_b, clen), dtype=torch.long)
    prompt_mask = torch.ones((active_b, plen), dtype=torch.long)
    comp_mask = torch.ones((active_b, clen), dtype=torch.float32)
    comp_mask[0, -2:] = 0.0
    comp_mask[3, -1:] = 0.0
    full_cpu = {
        "input_ids": torch.cat([prompt_ids, comp_ids], dim=1),
        "attention_mask": torch.cat([prompt_mask, comp_mask.long()], dim=1),
    }
    adv_flat = torch.tensor([0.8, -0.5, 0.2, -0.3, 0.4, -0.6], dtype=torch.float32)

    # Precompute shared ref_lp once.
    pm_ref.eval()
    with torch.inference_mode(), pm_ref.disable_adapter():
        ref_lp_all = per_token_logprobs(pm_ref, full_cpu, plen, comp_ids, chunk_size=16)

    clip_eps, kl_beta, norm_len = 0.2, 0.035, 64.0
    mb_ref = 3

    # Baseline path: separate precomputed old_lp pass before PPO epochs (same micro-batch size).
    with torch.inference_mode():
        old_lp_precomputed = torch.cat(
            [
                per_token_logprobs(
                    pm_ref,
                    {k: v[s : min(active_b, s + mb_ref)] for k, v in full_cpu.items()},
                    plen,
                    comp_ids[s : min(active_b, s + mb_ref)],
                    chunk_size=16,
                )
                for s in range(0, active_b, mb_ref)
            ],
            dim=0,
        )

    params_ref = [p for p in pm_ref.parameters() if p.requires_grad]
    params_opt = [p for p in pm_opt.parameters() if p.requires_grad]
    params_oom = [p for p in pm_oom.parameters() if p.requires_grad]
    opt_ref = torch.optim.AdamW(params_ref, lr=1e-2, weight_decay=0.01)
    opt_opt = torch.optim.AdamW(params_opt, lr=1e-2, weight_decay=0.01)
    opt_oom = torch.optim.AdamW(params_oom, lr=1e-2, weight_decay=0.01)

    # Run 2 PPO epochs on baseline.
    ref_ep_losses: list[float] = []
    ref_ep0_grads: list[torch.Tensor] = []
    for ppo_ep in range(2):
        opt_ref.zero_grad(set_to_none=True)
        ep_loss = 0.0
        for start in range(0, active_b, mb_ref):
            end = min(active_b, start + mb_ref)
            sub_inp = {k: v[start:end] for k, v in full_cpu.items()}
            pm_ref.train()
            pol_lp = per_token_logprobs(pm_ref, sub_inp, plen, comp_ids[start:end], chunk_size=16)
            mb_loss, _ = compute_grpo_ppo_loss(
                pol_lp,
                old_lp_precomputed[start:end],
                ref_lp_all[start:end],
                adv_flat[start:end].unsqueeze(1),
                comp_mask[start:end],
                clip_eps=clip_eps,
                kl_beta=kl_beta,
                norm_len=norm_len,
                weight_scale=float(end - start) / float(active_b),
            )
            mb_loss.backward()
            ep_loss += float(mb_loss.item())
        if ppo_ep == 0:
            ref_ep0_grads = [p.grad.detach().clone() for p in params_ref]
        torch.nn.utils.clip_grad_norm_(params_ref, 1.0)
        opt_ref.step()
        ref_ep_losses.append(ep_loss)

    # Optimized path (identical micro-batch size): bit-exact loss, grads, old_lp, and post-2-epoch weights.
    opt_ep_losses: list[float] = []
    opt_ep0_grads: list[torch.Tensor] = []
    old_lp_all_opt: torch.Tensor | None = None
    for ppo_ep in range(2):
        opt_opt.zero_grad(set_to_none=True)
        ep_loss = 0.0
        old_lp_chunks: list[torch.Tensor] | None = [] if ppo_ep == 0 else None
        for start in range(0, active_b, mb_ref):
            end = min(active_b, start + mb_ref)
            sub_inp = {k: v[start:end] for k, v in full_cpu.items()}
            pm_opt.train()
            pol_lp = per_token_logprobs(pm_opt, sub_inp, plen, comp_ids[start:end], chunk_size=16)
            if ppo_ep == 0:
                old_lp = pol_lp.detach()
                if old_lp_chunks is not None:
                    old_lp_chunks.append(old_lp.cpu())
            else:
                assert old_lp_all_opt is not None
                old_lp = old_lp_all_opt[start:end]
            mb_loss, _ = compute_grpo_ppo_loss(
                pol_lp,
                old_lp,
                ref_lp_all[start:end],
                adv_flat[start:end].unsqueeze(1),
                comp_mask[start:end],
                clip_eps=clip_eps,
                kl_beta=kl_beta,
                norm_len=norm_len,
                weight_scale=float(end - start) / float(active_b),
            )
            mb_loss.backward()
            ep_loss += float(mb_loss.item())
        if ppo_ep == 0 and old_lp_chunks is not None:
            old_lp_all_opt = torch.cat(old_lp_chunks, dim=0)
            old_lp_chunks.clear()
        if ppo_ep == 0:
            opt_ep0_grads = [p.grad.detach().clone() for p in params_opt]
        torch.nn.utils.clip_grad_norm_(params_opt, 1.0)
        opt_opt.step()
        opt_ep_losses.append(ep_loss)

    assert old_lp_all_opt is not None and old_lp_all_opt.shape == old_lp_precomputed.shape
    assert float((old_lp_all_opt - old_lp_precomputed).abs().max().item()) < 1e-6
    for ep in range(2):
        assert abs(opt_ep_losses[ep] - ref_ep_losses[ep]) < 1e-6, (
            f"PPO epoch {ep} loss mismatch: {opt_ep_losses[ep]} vs {ref_ep_losses[ep]}"
        )
    max_g_err = max(float((g1 - g2).abs().max().item()) for g1, g2 in zip(opt_ep0_grads, ref_ep0_grads, strict=True))
    assert max_g_err < 1e-6, f"PPO epoch 0 grad max_abs_err={max_g_err}"
    max_w_err = max(float((p1 - p2).abs().max().item()) for p1, p2 in zip(params_opt, params_ref, strict=True))
    assert max_w_err < 1e-6, f"Post-2-epoch weight max_abs_err={max_w_err}"

    # Verify OOM retry inside ppo_ep == 0 cleanly resets old_lp_chunks and recovers with zero state corruption!
    old_lp_all_oom: torch.Tensor | None = None
    simulated_oom_once = False
    mb_oom = 3
    oom_ep_losses: list[float] = []
    oom_ep0_grads: list[torch.Tensor] = []
    for ppo_ep in range(2):
        while True:
            opt_oom.zero_grad(set_to_none=True)
            ep_loss = 0.0
            old_lp_chunks_oom: list[torch.Tensor] | None = [] if ppo_ep == 0 else None
            try:
                for start in range(0, active_b, mb_oom):
                    end = min(active_b, start + mb_oom)
                    sub_inp = {k: v[start:end] for k, v in full_cpu.items()}
                    pm_oom.train()
                    pol_lp = per_token_logprobs(pm_oom, sub_inp, plen, comp_ids[start:end], chunk_size=16)
                    if ppo_ep == 0:
                        old_lp = pol_lp.detach()
                        if old_lp_chunks_oom is not None:
                            old_lp_chunks_oom.append(old_lp.cpu())
                        if not simulated_oom_once and start == 0:
                            simulated_oom_once = True
                            raise RuntimeError("SIMULATED_OOM")
                    else:
                        assert old_lp_all_oom is not None
                        old_lp = old_lp_all_oom[start:end]
                    mb_loss, _ = compute_grpo_ppo_loss(
                        pol_lp,
                        old_lp,
                        ref_lp_all[start:end],
                        adv_flat[start:end].unsqueeze(1),
                        comp_mask[start:end],
                        clip_eps=clip_eps,
                        kl_beta=kl_beta,
                        norm_len=norm_len,
                        weight_scale=float(end - start) / float(active_b),
                    )
                    mb_loss.backward()
                    ep_loss += float(mb_loss.item())
                if ppo_ep == 0 and old_lp_chunks_oom is not None:
                    old_lp_all_oom = torch.cat(old_lp_chunks_oom, dim=0)
                    old_lp_chunks_oom.clear()
                if ppo_ep == 0:
                    oom_ep0_grads = [p.grad.detach().clone() for p in params_oom]
                torch.nn.utils.clip_grad_norm_(params_oom, 1.0)
                opt_oom.step()
                oom_ep_losses.append(ep_loss)
                break
            except RuntimeError as exc:
                if str(exc) != "SIMULATED_OOM":
                    raise
                if old_lp_chunks_oom is not None:
                    old_lp_chunks_oom.clear()
                opt_oom.zero_grad(set_to_none=True)
                mb_oom = 2

    assert simulated_oom_once
    assert old_lp_all_oom is not None and old_lp_all_oom.shape == old_lp_precomputed.shape
    assert float((old_lp_all_oom - old_lp_precomputed).abs().max().item()) < 1e-6
    for ep in range(2):
        assert abs(oom_ep_losses[ep] - ref_ep_losses[ep]) < 1e-6
    max_oom_g_err = max(float((g1 - g2).abs().max().item()) for g1, g2 in zip(oom_ep0_grads, ref_ep0_grads, strict=True))
    assert max_oom_g_err < 1e-6, f"OOM-recovered PPO epoch 0 grad max_abs_err={max_oom_g_err}"
    max_oom_w_err = max(float((p1 - p2).abs().max().item()) for p1, p2 in zip(params_oom, params_ref, strict=True))
    assert max_oom_w_err < 1e-5, f"OOM-recovered post-2-epoch weight max_abs_err={max_oom_w_err}"


def test_micro_sft_completion_masking_and_merge_kl_reset() -> None:
    # 1. Verify balanced 5-bucket Micro-SFT sampling pool (30/22/20/13/10 + 5% GSM8K) and k=2..5 stratification.
    fake_rows: list[dict] = []
    source_counts = [
        ("ami_sdm", 80),
        ("notsofar_sc", 80),
        ("libri_2spk", 40),
        ("libri_3spk", 20),
        ("libri_4spk", 15),
        ("libri_5spk", 10),
        ("libri_aba_2spk", 70),
        ("libri_aba_3spk", 50),
        ("libri_clean_1spk", 90),
        ("libri_heavy_ov_2spk", 60),
        ("gsm8k_retention", 40),
    ]
    for src, cnt in source_counts:
        for _ in range(cnt):
            fake_rows.append({"meta": json.dumps({"source": src})})

    buckets, gsm_ids = _build_micro_sft_pools(fake_rows, seed=42)
    assert len(buckets["real"]) == 160
    assert len(buckets["multi_ov"]) == 40 * 4  # stratified round-robin across k=2,3,4,5
    assert len(buckets["aba"]) == 120
    assert len(buckets["clean_1spk"]) == 90
    assert len(buckets["heavy_ov"]) == 60
    assert len(gsm_ids) == 40

    schedule = _sample_micro_sft_schedule(buckets, gsm_ids, total_steps=200, bs=8, grad_accum=2, seed=42)
    assert len(schedule) == 400
    gsm_mbs = [rows for is_txt, rows in schedule if is_txt]
    aud_mbs = [rows for is_txt, rows in schedule if not is_txt]
    assert len(gsm_mbs) == 20 and len(aud_mbs) == 380  # exact 5.0% GSM8K micro-batches
    for rows in gsm_mbs:
        assert all(json.loads(fake_rows[idx]["meta"])["source"] == "gsm8k_retention" for idx in rows)
    bucket_hits: dict[str, int] = {"real": 0, "multi_ov": 0, "aba": 0, "clean_1spk": 0, "heavy_ov": 0}
    multi_k_hits: dict[str, int] = {"libri_2spk": 0, "libri_3spk": 0, "libri_4spk": 0, "libri_5spk": 0}
    total_examples = len(schedule) * 8
    for rows in aud_mbs:
        for idx in rows:
            src = json.loads(fake_rows[idx]["meta"])["source"]
            assert src != "gsm8k_retention", "GSM8K text row leaked into an audio micro-batch!"
            if src in ("ami_sdm", "notsofar_sc"):
                bucket_hits["real"] += 1
            elif src in multi_k_hits:
                bucket_hits["multi_ov"] += 1
                multi_k_hits[src] += 1
            elif src in ("libri_aba_2spk", "libri_aba_3spk"):
                bucket_hits["aba"] += 1
            elif src == "libri_clean_1spk":
                bucket_hits["clean_1spk"] += 1
            elif src == "libri_heavy_ov_2spk":
                bucket_hits["heavy_ov"] += 1
    assert 0.27 <= bucket_hits["real"] / total_examples <= 0.33
    assert 0.19 <= bucket_hits["multi_ov"] / total_examples <= 0.25
    assert 0.17 <= bucket_hits["aba"] / total_examples <= 0.23
    assert 0.10 <= bucket_hits["clean_1spk"] / total_examples <= 0.16
    assert 0.07 <= bucket_hits["heavy_ov"] / total_examples <= 0.13
    # Verify stratified round-robin gave balanced ~25% share each to k=2,3,4,5 even though k=5 had 4x fewer raw rows!
    k_vals = list(multi_k_hits.values())
    k_tot = sum(k_vals)
    assert min(k_vals) > 0 and all(0.21 <= v / k_tot <= 0.29 for v in k_vals), (
        f"Unbalanced multi_ov stratification: {multi_k_hits}"
    )

    # 2. Verify completion-only label masking under BOTH left-padding and right-padding (audio + text).
    class WordTok:
        def __init__(self) -> None:
            self.vocab = {
                "<pad>": 0,
                "<bos>": 1,
                "<|turn>user": 2,
                "<|boa|>": 3,
                "<|audio|>": 4,
                "<|eoa|>": 5,
                "transcribe": 6,
                "<turn|>": 7,
                "<|turn>model": 8,
                "solve": 9,
                "math": 10,
                "spk1": 20,
                "hello": 21,
                "world": 22,
                "spk2": 23,
                "reply": 24,
                "answer": 25,
                "42": 26,
            }

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [self.vocab[tok] for tok in text.split() if tok]

    tok = WordTok()
    p0 = "<bos> <|turn>user <|audio|> transcribe <turn|> <|turn>model"
    f0 = p0 + " spk1 hello world <turn|>"
    p1 = "<bos> <|turn>user solve math <turn|> <|turn>model"
    f1 = p1 + " answer 42 <turn|>"

    # Simulate Gemma4 audio placeholder expansion (<|audio|> -> <|boa|> <|audio|>*4 <|eoa|>) in row 0.
    seq0 = tok.encode("<bos> <|turn>user <|boa|> <|audio|> <|audio|> <|audio|> <|audio|> <|eoa|> transcribe <turn|> <|turn>model spk1 hello world <turn|>")
    seq1 = tok.encode(f1)
    comp0 = tok.encode("spk1 hello world <turn|>")
    comp1 = tok.encode("answer 42 <turn|>")
    max_l = max(len(seq0), len(seq1))

    for pad_side in ("left", "right"):
        if pad_side == "left":
            ids = torch.tensor(
                [[0] * (max_l - len(seq0)) + seq0, [0] * (max_l - len(seq1)) + seq1],
                dtype=torch.long,
            )
            mask = torch.tensor(
                [[0] * (max_l - len(seq0)) + [1] * len(seq0), [0] * (max_l - len(seq1)) + [1] * len(seq1)],
                dtype=torch.long,
            )
        else:
            ids = torch.tensor(
                [seq0 + [0] * (max_l - len(seq0)), seq1 + [0] * (max_l - len(seq1))],
                dtype=torch.long,
            )
            mask = torch.tensor(
                [[1] * len(seq0) + [0] * (max_l - len(seq0)), [1] * len(seq1) + [0] * (max_l - len(seq1))],
                dtype=torch.long,
            )

        labels = build_completion_only_labels(
            ids,
            mask,
            [f0, f1],
            [p0, p1],
            tok,
            audio_token="<|audio|>",
            audio_token_id=4,
            boa_token="<|boa|>",
            eoa_token="<|eoa|>",
            resp_marker="<|turn>model",
        )
        assert labels.shape == ids.shape
        # Pad positions MUST be -100; non-masked tokens MUST equal exact assistant completions.
        assert torch.all(labels[mask == 0] == -100), f"{pad_side}: pad tokens not masked!"
        kept0 = labels[0][labels[0] != -100].tolist()
        kept1 = labels[1][labels[1] != -100].tolist()
        assert kept0 == comp0, f"{pad_side}: row 0 kept {kept0} != {comp0}"
        assert kept1 == comp1, f"{pad_side}: row 1 kept {kept1} != {comp1}"

        # Verify prompt tokens contribute ZERO loss even if prompt-position logits are arbitrarily perturbed!
        torch.manual_seed(77)
        base_logits = torch.randn((2, max_l, 32), dtype=torch.float32)
        perturbed_logits = base_logits.clone()
        # Corrupt every logit position whose next token is masked (-100).
        for r in range(2):
            for t in range(max_l - 1):
                if int(labels[r, t + 1].item()) == -100:
                    perturbed_logits[r, t, :] = 1e4

        class _StaticLogitsModel:
            def __init__(self, logits_t: torch.Tensor) -> None:
                self._logits = logits_t

            def __call__(self, input_ids, attention_mask=None, logits_to_keep=0):
                if logits_to_keep and logits_to_keep > 0:
                    return type("Out", (), {"logits": self._logits[:, -logits_to_keep:, :]})()
                return type("Out", (), {"logits": self._logits})()

        loss_a, n_a = compute_completion_ce_loss(
            _StaticLogitsModel(base_logits), {"input_ids": ids, "attention_mask": mask}, labels, chunk_size=16
        )
        loss_b, n_b = compute_completion_ce_loss(
            _StaticLogitsModel(perturbed_logits), {"input_ids": ids, "attention_mask": mask}, labels, chunk_size=16
        )
        ref_ce = nn.functional.cross_entropy(
            base_logits[:, :-1, :].reshape(-1, 32),
            labels[:, 1:].reshape(-1),
            ignore_index=-100,
            reduction="mean",
        )
        assert n_a == n_b == len(comp0) + len(comp1)
        assert abs(float(loss_a.item()) - float(loss_b.item())) < 1e-6, f"{pad_side}: prompt logits affected loss!"
        assert abs(float(loss_a.item()) - float(ref_ce.item())) < 1e-6, f"{pad_side}: chunked CE diverged from ref!"

    # 3. Verify Micro-SFT -> In-Memory Merge -> Re-Attach resets KL reference to post-SFT merged weights (KL == 0.0)!
    if hasattr(transformers, "Gemma4TextConfig") and hasattr(transformers, "Gemma4ForCausalLM"):
        pm = _make_tiny_gemma4_peft(seed=808, num_layers=2, num_kv_shared=0)
        active_ids = [0, 2, 5, 11, 20, 21, 22, 23]
        ple = attach_ple_adapter(pm, active_ids=active_ids, r=4, ple_scale=1.0)
        pm.config.use_cache = False

        prompt_ids = torch.tensor([[0, 0, 2, 5, 11, 14], [2, 5, 11, 14, 15, 16]], dtype=torch.long)
        prompt_mask = torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]], dtype=torch.long)
        comp_ids = torch.tensor([[20, 21, 22, 23], [21, 22, 23, 20]], dtype=torch.long)
        full_ids = torch.cat([prompt_ids, comp_ids], dim=1)
        full_mask = torch.cat([prompt_mask, torch.ones_like(comp_ids)], dim=1)
        sft_labels = full_ids.clone()
        sft_labels[:, : prompt_ids.shape[1]] = -100
        full_inp = {"input_ids": full_ids, "attention_mask": full_mask}

        pm.eval()
        with torch.no_grad():
            pre_sft_logits = pm(**full_inp).logits.clone()

        # Run 3 Micro-SFT steps updating both LoRA and MaskedPLEAdapter.
        sft_optim, sft_params = _build_trainable_optim(pm, ple, lr=3e-2)
        losses: list[float] = []
        pm.train()
        for _ in range(3):
            sft_optim.zero_grad(set_to_none=True)
            loss, n_toks = compute_completion_ce_loss(pm, full_inp, sft_labels, chunk_size=16)
            assert n_toks == int(comp_ids.numel())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(sft_params, 1.0)
            sft_optim.step()
            losses.append(float(loss.item()))
        assert losses[-1] < losses[0], f"Micro-SFT loss failed to decrease: {losses}"
        del sft_optim, sft_params

        pm.eval()
        with torch.no_grad():
            post_sft_logits = pm(**full_inp).logits.clone()
        assert float((post_sft_logits - pre_sft_logits).abs().max().item()) > 1e-2, "Micro-SFT weights did not move!"

        # Merge Micro-SFT LoRA + PLE into base in-memory and re-attach fresh zero-init RLVR adapters.
        fresh_model, fresh_ple = merge_and_reattach_adapters(
            pm,
            ple,
            lora_r=4,
            lora_alpha=8,
            ple_lora_r=4,
            ple_active_ids=active_ids,
        )
        assert fresh_ple is not None
        assert torch.all(fresh_ple.ple_B == 0)

        fresh_model.eval()
        plen = int(prompt_ids.shape[1])
        with torch.no_grad():
            with fresh_model.disable_adapter(), fresh_ple.disabled():
                ref_logits = fresh_model(**full_inp).logits.clone()
                ref_lp = per_token_logprobs(fresh_model, full_inp, plen, comp_ids, chunk_size=16)
            pol_logits = fresh_model(**full_inp).logits.clone()
            pol_lp = per_token_logprobs(fresh_model, full_inp, plen, comp_ids, chunk_size=16)

        # Disabled KL reference MUST match post-SFT merged weights (NOT old pre-SFT weights)!
        assert float((ref_logits - post_sft_logits).abs().max().item()) < 1e-4, (
            "Post-merge KL reference diverged from post-Micro-SFT logits!"
        )
        assert float((ref_logits - pre_sft_logits).abs().max().item()) > 1e-2, (
            "Post-merge KL reference unexpectedly stayed at old pre-SFT base!"
        )
        # Initial policy vs post-SFT KL reference must have bit-exact 0.0 KL divergence!
        log_ratio = (ref_lp - pol_lp).clamp(-10.0, 10.0)
        init_kl = float((torch.exp(log_ratio) - log_ratio - 1.0).mean().item())
        assert float((pol_logits - ref_logits).abs().max().item()) < 1e-6
        assert init_kl < 1e-6, f"Expected 0.0 initial KL after merge-and-reattach, got {init_kl}"

        # Fresh RLVR adapters train cleanly while leaving the merged post-SFT KL reference frozen.
        rl_optim, rl_params = _build_trainable_optim(fresh_model, fresh_ple, lr=2e-2)
        fresh_model.train()
        rl_optim.zero_grad(set_to_none=True)
        rl_loss, _ = compute_completion_ce_loss(fresh_model, full_inp, sft_labels, chunk_size=16)
        rl_loss.backward()
        torch.nn.utils.clip_grad_norm_(rl_params, 1.0)
        rl_optim.step()

        fresh_model.eval()
        with torch.no_grad():
            with fresh_model.disable_adapter(), fresh_ple.disabled():
                ref_logits_after = fresh_model(**full_inp).logits.clone()
            pol_logits_after = fresh_model(**full_inp).logits.clone()
        assert torch.equal(ref_logits_after, ref_logits), "Merged post-SFT KL reference mutated during RLVR!"
        assert float((pol_logits_after - ref_logits).abs().max().item()) > 1e-3, "Fresh RLVR adapters failed to update!"


def test_score_clip_der_decomposition_and_fa_penalty() -> None:
    """Verify score_clip DER Miss/FA/Conf breakdown and opt-in FA boundary tightness penalty."""
    ref_segs = [{"speaker": "spk1", "start": 2.0, "end": 5.0, "text": "hello world today"}]
    meta = {"duration_sec": 15.0, "segments": ref_segs, "num_speakers": 1, "source": "ami_sdm"}

    tight_pred = "[02.0-05.0] <spk1> hello world today"
    padded_pred = "[00.0-12.0] <spk1> hello world today"

    sc_pad = score_clip(ref_segs, [{"speaker": "spk1", "start": 0.0, "end": 12.0, "text": "hello world today"}], 15.0)
    assert math.isclose(sc_pad["der_miss"] + sc_pad["der_fa"] + sc_pad["der_conf"], sc_pad["der_num"], abs_tol=1e-6)
    assert sc_pad["der_miss"] == 0.0 and sc_pad["der_conf"] == 0.0 and sc_pad["der_fa"] > 80.0

    r_tight_0, st_tight = compute_mcar_reward(tight_pred, meta, fa_penalty=0.0)
    r_tight_fa, _ = compute_mcar_reward(tight_pred, meta, fa_penalty=0.35)
    assert math.isclose(r_tight_0, r_tight_fa, abs_tol=1e-6) and st_tight["der_fa"] == 0.0

    r_pad_0, st_pad = compute_mcar_reward(padded_pred, meta, fa_penalty=0.0)
    r_pad_fa, _ = compute_mcar_reward(padded_pred, meta, fa_penalty=0.35)
    assert st_pad["der_fa"] > 1.0
    assert math.isclose(r_pad_0 - r_pad_fa, 0.35, abs_tol=1e-6), f"Expected exact 0.35 FA drop, got {r_pad_0 - r_pad_fa}"

    # Verify 3-tuple parallel worker parity.
    out_par = score_rollouts_parallel([(tight_pred, meta, 0.35), (padded_pred, meta, 0.35)], max_workers=1)
    assert math.isclose(out_par[0][0], r_tight_fa, abs_tol=1e-6)
    assert math.isclose(out_par[1][0], r_pad_fa, abs_tol=1e-6)


def test_blend_safetensors_models_sharded_and_single() -> None:
    """Verify exact fp32 linear weight blending across single and sharded safetensors checkpoints."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        dir_a = root / "model_a"
        dir_b = root / "model_b"
        out_dir = root / "blended"
        dir_a.mkdir()
        dir_b.mkdir()

        w1_a = torch.full((4, 6), 1.0, dtype=torch.bfloat16)
        w1_b = torch.full((4, 6), 3.0, dtype=torch.bfloat16)
        w2_a = torch.full((3, 5), 10.0, dtype=torch.float32)
        w2_b = torch.full((3, 5), 20.0, dtype=torch.float32)
        idx_buf = torch.tensor([0, 1, 2], dtype=torch.int64)

        safetensors_save_file(
            {"layer1.weight": w1_a, "meta.idx": idx_buf}, str(dir_a / "model-00001-of-00002.safetensors")
        )
        safetensors_save_file({"layer2.weight": w2_a}, str(dir_a / "model-00002-of-00002.safetensors"))
        safetensors_save_file(
            {"layer1.weight": w1_b, "meta.idx": idx_buf}, str(dir_b / "model-00001-of-00002.safetensors")
        )
        safetensors_save_file({"layer2.weight": w2_b}, str(dir_b / "model-00002-of-00002.safetensors"))
        index_json = json.dumps(
            {
                "metadata": {"total_size": 100},
                "weight_map": {
                    "layer1.weight": "model-00001-of-00002.safetensors",
                    "meta.idx": "model-00001-of-00002.safetensors",
                    "layer2.weight": "model-00002-of-00002.safetensors",
                },
            }
        )
        (dir_a / "model.safetensors.index.json").write_text(index_json, encoding="utf-8")
        (dir_b / "model.safetensors.index.json").write_text(index_json, encoding="utf-8")
        (dir_b / "config.json").write_text('{"model_type": "gemma4"}', encoding="utf-8")

        info = blend_safetensors_models(dir_a, dir_b, alpha=0.25, out_dir=out_dir)
        assert info["n_tensors"] == 3 and info["n_float_tensors"] == 2
        assert (out_dir / "config.json").is_file()
        assert (out_dir / "model.safetensors.index.json").is_file()

        s1 = safetensors_load_file(str(out_dir / "model-00001-of-00002.safetensors"))
        s2 = safetensors_load_file(str(out_dir / "model-00002-of-00002.safetensors"))
        assert s1["layer1.weight"].dtype == torch.bfloat16
        assert torch.allclose(s1["layer1.weight"].float(), torch.full((4, 6), 1.5), atol=1e-2)
        assert torch.equal(s1["meta.idx"], idx_buf)
        assert s2["layer2.weight"].dtype == torch.float32
        assert torch.allclose(s2["layer2.weight"], torch.full((3, 5), 12.5), atol=1e-5)


def test_v11_precision_parallel_and_mcar_v5() -> None:
    """Verify Stage-11 parallel/delayed-sparse builder and MCAR v5 smooth-DER/onset/overshoot/conf penalties."""
    # 1. Verify MCAR v5 penalties on delayed-onset hallucination, timestamp overshoot, and speaker confusion.
    meta = {
        "duration_sec": 16.0,
        "segments": [
            {"speaker": "spk1", "start": 6.5, "end": 9.0, "text": "hello world today"},
            {"speaker": "spk2", "start": 12.0, "end": 14.5, "text": "good morning everyone"},
        ],
    }
    clean_pred = "[06.5-09.0] <spk1> hello world today\n[12.0-14.5] <spk2> good morning everyone"
    hall_pred = (
        "[00.1-03.5] <spk1> um okay\n"
        "[06.5-09.0] <spk1> hello world today\n"
        "[12.0-17.2] <spk2> good morning everyone"
    )
    r_clean, st_clean = compute_mcar_reward(clean_pred, meta, fa_penalty=0.65, conf_penalty=0.35, smooth_der=True)
    r_hall, st_hall = compute_mcar_reward(hall_pred, meta, fa_penalty=0.65, conf_penalty=0.35, smooth_der=True)
    assert st_clean["der"] < 0.05 and st_clean["ts_overshoot"] == 0
    assert st_hall["der_fa"] > 0.5 and st_hall["ts_overshoot"] == 1
    assert r_clean - r_hall > 1.0, f"Expected strong smooth_der penalty gap, got {r_clean - r_hall:.3f}"

    # Verify 5-tuple & 6-tuple (clean_mwer_weight) parallel worker parity.
    par = score_rollouts_parallel([(clean_pred, meta, 0.65, 0.35, True), (hall_pred, meta, 0.65, 0.35, True)])
    assert math.isclose(par[0][0], r_clean, abs_tol=1e-6)
    assert math.isclose(par[1][0], r_hall, abs_tol=1e-6)

    meta_1spk = {
        "duration_sec": 6.0,
        "segments": [{"speaker": "spk1", "start": 0.2, "end": 5.5, "text": " ".join(f"w{i}" for i in range(25))}],
    }
    p0 = f"[00.2-05.5] <spk1> {' '.join(f'w{i}' for i in range(25))}"
    p1 = f"[00.2-05.5] <spk1> {' '.join(f'w{i}' for i in range(24))} wrongword"
    r0_mwer, st0 = compute_mcar_reward(p0, meta_1spk, fa_penalty=0.65, conf_penalty=0.35, smooth_der=True, clean_mwer_weight=0.75)
    r1_mwer, st1 = compute_mcar_reward(p1, meta_1spk, fa_penalty=0.65, conf_penalty=0.35, smooth_der=True, clean_mwer_weight=0.75)
    assert st0["r_mwer"] > 0.74 and (st0["r_mwer"] - st1["r_mwer"]) > 0.30, (
        f"Expected sharp MWER delta on 1/25 word error, got {st0['r_mwer'] - st1['r_mwer']:.3f}"
    )
    par6 = score_rollouts_parallel([(p0, meta_1spk, 0.65, 0.35, True, 0.75), (p1, meta_1spk, 0.65, 0.35, True, 0.75)])
    assert math.isclose(par6[0][0], r0_mwer, abs_tol=1e-6)
    assert math.isclose(par6[1][0], r1_mwer, abs_tol=1e-6)

    # 2. Verify Stage-11 synthetic pool builds parallel 2/3/4-spk long mixes + delayed-onset sparse clips cleanly.
    sr = 16000
    rng = random.Random(123)
    fake_pool: dict[str, list[tuple[np.ndarray, str]]] = {}
    for spk_i in range(8):
        utts = []
        for u_i in range(6):
            dur = 2.5 if u_i < 2 else (5.0 + 0.5 * (u_i % 3))
            t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
            sig = (0.15 * np.sin(2 * math.pi * (160 + 25 * spk_i) * t) * 32767.0).astype(np.int16)
            words = " ".join(f"word{spk_i}_{u_i}_{w}" for w in range(10 if dur > 4.0 else 5))
            utts.append((sig, words))
        fake_pool[f"spk_{spk_i}"] = utts

    rows = build_precision_parallel_rows(
        fake_pool,
        rng=rng,
        n_parallel_3spk=4,
        n_parallel_2spk=2,
        n_parallel_4spk=2,
        n_sparse_1spk=2,
        n_sparse_2spk=2,
        n_sparse_3spk=2,
    )
    assert len(rows) == 14
    srcs = Counter(json.loads(r["meta"])["source"] for r in rows)
    assert srcs["libri_parallel_long"] == 8
    assert srcs["libri_delayed_sparse"] == 6
    delayed_starts = [
        min(s["start"] for s in json.loads(r["meta"])["segments"])
        for r in rows
        if json.loads(r["meta"])["source"] == "libri_delayed_sparse"
    ]
    assert max(delayed_starts) >= 1.5, f"Expected delayed leading silence >=1.5s, got {delayed_starts}"


def test_v12_clean_row_and_ood_resampler() -> None:
    """Verify Stage-12 clean 1-spk row builder and OOD audio 16k resampler."""
    sr = 16000
    t = np.linspace(0.0, 4.0, sr * 4, endpoint=False, dtype=np.float32)
    wav = 0.12 * np.sin(2.0 * math.pi * 220.0 * t).astype(np.float32)
    rng = random.Random(42)
    row = _make_clean_1spk_row(
        wav,
        "Hello World, this is a clean test!",
        source="libri_clean_100",
        meeting_id="test_m1",
        speaker_id="spk_99",
        rng=rng,
    )
    assert row is not None
    meta = json.loads(row["meta"])
    assert meta["num_speakers"] == 1 and meta["source"] == "libri_clean_100"
    msgs = json.loads(row["messages"])
    assert "<spk1> hello world this is a clean test" in msgs[1]["content"]
    # Verify OOD resampler handles 24kHz -> 16kHz cleanly.
    t24 = np.linspace(0.0, 1.0, 24000, endpoint=False, dtype=np.float32)
    buf = io.BytesIO()
    sf.write(buf, (0.2 * np.sin(2 * math.pi * 440 * t24)).astype(np.float32), 24000, format="WAV")
    out16 = _decode_to_16k_mono(buf.getvalue())
    assert abs(out16.shape[0] - 16000) <= 16


def main() -> None:
    tests = [
        test_tone_augment_exact_length_finiteness_and_modes,
        test_tone_augment_f0_estimator,
        test_tone_augment_non_overlap_safety_and_contrast,
        test_mcar_v4_reward_mask_parallel_and_regex,
        test_v6_dataset_multiturn_and_close_f0,
        test_eval_tone_invariance_aggregation,
        test_v6_sft_yaml_schema_validation,
        test_masked_ple_adapter_lifecycle_and_merge,
        test_collect_ple_active_ids_and_gemma4_peft_merge,
        test_greedy_anchor_mixed_logits_processor_and_chunking,
        test_per_token_logprobs_logits_to_keep_parity,
        test_ppo_epoch0_old_lp_detach_parity,
        test_micro_sft_completion_masking_and_merge_kl_reset,
        test_score_clip_der_decomposition_and_fa_penalty,
        test_blend_safetensors_models_sharded_and_single,
        test_v11_precision_parallel_and_mcar_v5,
        test_v12_clean_row_and_ood_resampler,
    ]
    for fn in tests:
        fn()
        sys.stdout.write(f"PASS {fn.__name__}\n")
        sys.stdout.flush()
    sys.stdout.write(f"ALL_{len(tests)}_V6_UNIT_TESTS_PASSED\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
