"""Pure numpy/scipy formant-preserving intra-speaker augmentation and fast F0 estimation for diarisation training."""

import math
import random

import numpy as np
from scipy.signal import butter, fftconvolve, sosfiltfilt

TARGET_SR = 16000
MAX_PEAK = 0.98
F0_MIN_HZ = 75.0
F0_MAX_HZ = 340.0
F0_FALLBACK_HZ = 160.0


def _soft_limit(wav: np.ndarray, peak_cap: float = MAX_PEAK) -> np.ndarray:
    """Smoothly limit peaks to <= peak_cap without hard clipping."""
    out = np.nan_to_num(np.asarray(wav, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if out.size == 0:
        return np.zeros(0, dtype=np.float32)
    peak = float(np.max(np.abs(out)))
    if peak <= peak_cap:
        return np.ascontiguousarray(out, dtype=np.float32)
    scale = min(0.96, peak_cap - 0.01)
    limited = (scale * np.tanh(out / scale)).astype(np.float32)
    lim_peak = float(np.max(np.abs(limited)))
    if lim_peak > peak_cap:
        limited = limited * (peak_cap / lim_peak)
    return np.ascontiguousarray(limited, dtype=np.float32)


def _apply_loudness_shift(
    wav: np.ndarray,
    rng: random.Random,
    *,
    min_abs_db: float = 3.0,
    max_down_db: float = 7.0,
    max_up_db: float = 6.0,
) -> np.ndarray:
    """Shift turn loudness between -7 dB (quiet/whisper-like) and +6 dB (loud/emphatic) with soft limiter."""
    lo_down = max(min_abs_db, max_down_db)
    hi_up = max(min_abs_db, max_up_db)
    db = rng.uniform(-lo_down, -min_abs_db) if rng.random() < 0.5 else rng.uniform(min_abs_db, hi_up)
    gain = float(10.0 ** (db / 20.0))
    return _soft_limit(wav * gain)


def _apply_spectral_tilt(
    wav: np.ndarray,
    sr: int,
    rng: random.Random,
    *,
    min_db: float = 3.0,
    max_db: float = 6.0,
) -> np.ndarray:
    """Apply zero-phase 2nd-order Butterworth shelf EQ (+/- 3..6 dB muffled vs bright) preserving formant frequencies."""
    if wav.shape[0] < 32:
        return _soft_limit(wav)
    nyq = 0.5 * float(sr)
    fc = rng.uniform(850.0, 1450.0)
    wn = max(0.02, min(0.95, fc / nyq))
    sos_lp = butter(2, wn, btype="lowpass", output="sos")
    lp = sosfiltfilt(sos_lp, wav.astype(np.float64)).astype(np.float32)
    hp = wav - lp

    lo_db = min(min_db, max_db)
    hi_db = max(min_db, max_db)
    db = rng.uniform(lo_db, hi_db) * (-1.0 if rng.random() < 0.5 else 1.0)
    g_high = float(10.0 ** (db / 20.0))
    g_low = float(10.0 ** ((-0.28 * db) / 20.0))
    shaped = lp * g_low + hp * g_high

    # Keep perceived RMS close to original so tilt changes timbre without collapsing volume.
    orig_rms = float(np.sqrt(np.mean(wav * wav)) + 1e-8)
    new_rms = float(np.sqrt(np.mean(shaped * shaped)) + 1e-8)
    if orig_rms > 1e-5 and new_rms > 1e-5:
        ratio = max(0.75, min(1.30, orig_rms / new_rms))
        shaped = shaped * ratio
    return _soft_limit(shaped)


def _apply_room_reverb(
    wav: np.ndarray,
    sr: int,
    rng: random.Random,
    *,
    rt60_range: tuple[float, float] = (0.15, 0.35),
    wet_range: tuple[float, float] = (0.15, 0.35),
) -> np.ndarray:
    """Apply deterministic early reflections + short diffuse decay via fftconvolve (100% formant-preserving)."""
    n = wav.shape[0]
    if n < 32:
        return _soft_limit(wav)

    rt60 = rng.uniform(rt60_range[0], rt60_range[1])
    wet_mix = rng.uniform(wet_range[0], wet_range[1])
    ir_len = max(32, int(round(min(rt60 * 1.15, 0.40) * sr)))
    tau = max(1e-3, rt60 / math.log(1000.0))

    # Discrete early reflections (5-45 ms) simulating table/wall bounces when turning away from the mic.
    early = np.zeros(ir_len, dtype=np.float32)
    n_early = rng.randint(5, 9)
    max_early_s = max(0.006, min(0.045, (ir_len - 2) / float(sr)))
    for _ in range(n_early):
        delay_s = rng.uniform(0.005, max_early_s)
        tap = max(1, min(ir_len - 1, int(round(delay_s * sr))))
        sign = -1.0 if rng.random() < 0.5 else 1.0
        amp = rng.uniform(0.45, 1.0) * math.exp(-delay_s / tau)
        early[tap] += float(sign * amp)

    # Short diffuse exponential tail starting after ~12 ms with gentle high-frequency room absorption.
    t = np.arange(ir_len, dtype=np.float32) / float(sr)
    env = np.exp(-t / float(tau)).astype(np.float32)
    diffuse_start = min(ir_len - 1, int(round(0.012 * sr)))
    fade_n = max(1, min(ir_len - diffuse_start, int(round(0.008 * sr))))
    env[:diffuse_start] = 0.0
    env[diffuse_start : diffuse_start + fade_n] *= np.linspace(0.0, 1.0, fade_n, dtype=np.float32)

    np_rng = np.random.default_rng(rng.randrange(1 << 31))
    tail = np_rng.standard_normal(ir_len).astype(np.float32) * env
    nyq = 0.5 * float(sr)
    cutoff = min(0.90 * nyq, rng.uniform(3800.0, 6200.0))
    if ir_len > 32 and cutoff / nyq > 0.05:
        sos_lp = butter(2, cutoff / nyq, btype="lowpass", output="sos")
        tail = sosfiltfilt(sos_lp, tail.astype(np.float64)).astype(np.float32) * env

    early_norm = float(np.sqrt(np.sum(early * early)) + 1e-8)
    tail_norm = float(np.sqrt(np.sum(tail * tail)) + 1e-8)
    ir = 0.55 * (early / early_norm) + 0.45 * (tail / tail_norm)
    ir[0] = 0.0
    ir_norm = float(np.sqrt(np.sum(ir * ir)) + 1e-8)
    ir = (ir / ir_norm).astype(np.float32)

    wet = fftconvolve(wav.astype(np.float32), ir, mode="full")[:n].astype(np.float32)
    out = (1.0 - wet_mix) * wav + wet_mix * wet

    orig_rms = float(np.sqrt(np.mean(wav * wav)) + 1e-8)
    new_rms = float(np.sqrt(np.mean(out * out)) + 1e-8)
    if orig_rms > 1e-5 and new_rms > 1e-5:
        ratio = max(0.80, min(1.20, orig_rms / new_rms))
        out = out * ratio
    return _soft_limit(out)


def apply_turn_tone_shift(wav: np.ndarray, sr: int, rng: random.Random, mode: str = "random") -> np.ndarray:
    """Apply vocal-tract/formant-preserving loudness, EQ, or room-reverb shift with exact sample length."""
    arr = np.nan_to_num(np.asarray(wav, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    orig_len = arr.shape[0]
    if orig_len == 0:
        return np.zeros(0, dtype=np.float32)

    chosen = mode
    if chosen == "random":
        roll = rng.random()
        if roll < 0.25:
            chosen = "loudness"
        elif roll < 0.52:
            chosen = "spectral_tilt"
        elif roll < 0.77:
            chosen = "room_reverb"
        else:
            chosen = "combo"

    if chosen == "loudness":
        out = _apply_loudness_shift(arr, rng)
    elif chosen == "spectral_tilt":
        out = _apply_spectral_tilt(arr, sr, rng)
    elif chosen == "room_reverb":
        out = _apply_room_reverb(arr, sr, rng)
    elif chosen == "combo":
        out = _apply_loudness_shift(arr, rng, min_abs_db=2.5)
        if rng.random() < 0.5:
            out = _apply_spectral_tilt(out, sr, rng, min_db=2.5, max_db=5.5)
        else:
            out = _apply_room_reverb(out, sr, rng)
    elif chosen == "pitch_prosody":
        # Backward-compatible vocal-tract-preserving alias: gentle spectral tilt + loudness (zero formant warping).
        out = _apply_spectral_tilt(arr, sr, rng, min_db=2.5, max_db=5.0)
        out = _apply_loudness_shift(out, rng, min_abs_db=2.5, max_down_db=6.0, max_up_db=5.0)
    else:
        raise ValueError(f"Unsupported tone shift mode: {mode!r}")

    if out.shape[0] != orig_len:
        out = out[:orig_len] if out.shape[0] > orig_len else np.pad(out, (0, orig_len - out.shape[0]), mode="constant")
    return _soft_limit(out)


def _find_non_overlapping_indices(segments: list[dict], pad_sec: float = 0.05) -> set[int]:
    """Return indices of segments that have no other segment within [start - pad_sec, end + pad_sec]."""
    non_ov: set[int] = set()
    bounds = [(float(s["start"]), float(s["end"])) for s in segments]
    n = len(bounds)
    for i in range(n):
        s0, s1 = bounds[i]
        lo = s0 - pad_sec
        hi = s1 + pad_sec
        has_ov = False
        for j in range(n):
            if i == j:
                continue
            o0, o1 = bounds[j]
            if o1 > lo and o0 < hi:
                has_ov = True
                break
        if not has_ov:
            non_ov.add(i)
    return non_ov


def augment_clip_intra_speaker_turns(
    wav: np.ndarray,
    segments: list[dict],
    sr: int,
    rng: random.Random,
    shift_turn_prob: float = 0.45,
    *,
    ensure_at_least_one: bool = False,
) -> np.ndarray:
    """Shift loudness/EQ/room-reverb on non-overlapping turns per speaker with 20ms cosine crossfade (formant-safe).

    Preserves exact waveform length, timestamps, biological vocal-tract formants, and speaker identities, and never
    shifts all turns of a speaker identically so intra-speaker contrast is always retained.
    """
    out = np.nan_to_num(np.asarray(wav, dtype=np.float32).reshape(-1).copy(), nan=0.0, posinf=0.0, neginf=0.0)
    total_samples = out.shape[0]
    if total_samples == 0 or len(segments) < 2 or shift_turn_prob <= 0.0:
        return _soft_limit(out)

    non_ov = _find_non_overlapping_indices(segments, pad_sec=0.05)
    if not non_ov:
        return _soft_limit(out)

    by_spk: dict[str, list[int]] = {}
    for idx, seg in enumerate(segments):
        by_spk.setdefault(str(seg["speaker"]), []).append(idx)

    min_seg_samples = max(64, int(round(0.15 * sr)))
    fade_target = max(8, int(round(0.020 * sr)))

    for spk in sorted(by_spk):
        all_idxs = by_spk[spk]
        if len(all_idxs) < 2:
            continue
        eligible: list[tuple[int, int, int]] = []
        for idx in all_idxs:
            if idx not in non_ov:
                continue
            s0 = max(0, min(total_samples, int(round(float(segments[idx]["start"]) * sr))))
            s1 = max(s0, min(total_samples, int(round(float(segments[idx]["end"]) * sr))))
            if s1 - s0 >= min_seg_samples:
                eligible.append((idx, s0, s1))
        if not eligible:
            continue

        chosen = [item for item in eligible if rng.random() < shift_turn_prob]
        if ensure_at_least_one and not chosen:
            chosen = [rng.choice(eligible)]
        # Never shift every single turn of a speaker — keep at least one anchor turn unshifted for contrast.
        if len(chosen) >= len(all_idxs):
            drop_i = rng.randrange(len(chosen))
            chosen.pop(drop_i)

        for _idx, s0, s1 in chosen:
            seg_wav = out[s0:s1].copy()
            shifted = apply_turn_tone_shift(seg_wav, sr, rng, mode="random")
            seg_len = seg_wav.shape[0]
            fade_n = min(fade_target, seg_len // 4)
            if fade_n > 1:
                ramp = 0.5 * (1.0 - np.cos(math.pi * np.arange(fade_n, dtype=np.float32) / float(fade_n)))
                alpha = np.ones(seg_len, dtype=np.float32)
                alpha[:fade_n] = ramp
                alpha[-fade_n:] = ramp[::-1]
                out[s0:s1] = (1.0 - alpha) * seg_wav + alpha * shifted
            else:
                out[s0:s1] = shifted

    return _soft_limit(out)


def estimate_median_f0(wav: np.ndarray, sr: int = TARGET_SR) -> float:
    """Fast vectorized autocorrelation F0 estimator (75-340 Hz) on voiced high-energy frames."""
    arr = np.nan_to_num(np.asarray(wav, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    win = int(round(0.040 * sr))
    hop = int(round(0.020 * sr))
    if arr.shape[0] < win or float(np.max(np.abs(arr))) < 1e-5:
        return F0_FALLBACK_HZ

    arr = arr - float(np.mean(arr))
    n_total = 1 + (arr.shape[0] - win) // hop
    if n_total <= 0:
        return F0_FALLBACK_HZ

    # Subsample at most 80 evenly-spaced frames for <1 ms runtime on any utterance length.
    if n_total > 80:
        frame_idxs = np.linspace(0, n_total - 1, 80, dtype=np.int64)
    else:
        frame_idxs = np.arange(n_total, dtype=np.int64)
    starts = frame_idxs * hop
    idx_mat = starts[:, None] + np.arange(win, dtype=np.int64)[None, :]
    frames = arr[idx_mat]

    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    energy_thr = max(0.012, 0.35 * float(np.percentile(rms, 85)))
    voiced_frames = frames[rms >= energy_thr]
    if voiced_frames.shape[0] == 0:
        return F0_FALLBACK_HZ

    voiced_frames = voiced_frames - np.mean(voiced_frames, axis=1, keepdims=True)
    n_fft = 1 << int(math.ceil(math.log2(2 * win)))
    spec = np.fft.rfft(voiced_frames, n=n_fft, axis=1)
    acf = np.fft.irfft(spec * np.conj(spec), n=n_fft, axis=1)[:, :win]
    r0 = np.maximum(acf[:, 0:1], 1e-12)
    acf_norm = acf / r0

    min_lag = max(2, int(math.floor(float(sr) / F0_MAX_HZ)))
    max_lag = min(win - 2, int(math.ceil(float(sr) / F0_MIN_HZ)))
    if max_lag <= min_lag:
        return F0_FALLBACK_HZ

    search = acf_norm[:, min_lag : max_lag + 1]
    rel_peaks = np.argmax(search, axis=1)
    peak_vals = search[np.arange(search.shape[0]), rel_peaks]
    good = peak_vals >= 0.35
    if not np.any(good):
        return F0_FALLBACK_HZ

    f0s: list[float] = []
    for row_i in np.nonzero(good)[0]:
        lag = min_lag + int(rel_peaks[row_i])
        y_m = float(acf_norm[row_i, lag - 1])
        y_0 = float(acf_norm[row_i, lag])
        y_p = float(acf_norm[row_i, lag + 1])
        denom = y_m - 2.0 * y_0 + y_p
        delta = 0.5 * (y_m - y_p) / denom if abs(denom) > 1e-9 else 0.0
        delta = max(-0.5, min(0.5, delta))
        f0 = float(sr) / max(1.0, float(lag) + delta)
        if F0_MIN_HZ <= f0 <= F0_MAX_HZ:
            f0s.append(f0)

    if not f0s:
        return F0_FALLBACK_HZ
    return float(np.median(f0s))
