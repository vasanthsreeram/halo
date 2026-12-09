"""Pure numpy/scipy intra-speaker tone-shift augmentation and fast F0 estimation for diarisation training."""

import math
import random
from fractions import Fraction

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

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


def _wsola_time_scale_exact(wav: np.ndarray, target_len: int, sr: int = TARGET_SR) -> np.ndarray:
    """Fast vectorized WSOLA time-scale modification returning exact target_len samples."""
    src = np.asarray(wav, dtype=np.float32)
    src_len = src.shape[0]
    if target_len <= 0:
        return np.zeros(0, dtype=np.float32)
    if src_len == 0:
        return np.zeros(target_len, dtype=np.float32)
    if src_len == target_len:
        return np.ascontiguousarray(src.copy(), dtype=np.float32)

    win_len = int(round(0.030 * sr))
    if win_len % 2 == 1:
        win_len += 1
    win_len = max(32, min(win_len, src_len, target_len))
    if win_len % 2 == 1:
        win_len -= 1
    syn_hop = max(16, win_len // 2)

    if src_len <= win_len + 4 or target_len <= win_len + 4:
        src_x = np.linspace(0.0, max(0, src_len - 1), target_len, dtype=np.float32)
        return np.interp(src_x, np.arange(src_len, dtype=np.float32), src).astype(np.float32)

    delta = min(int(round(0.008 * sr)), max(8, (src_len - win_len) // 2))
    # Periodic Hann window has exact Constant Overlap-Add (COLA = 1.0) at 50% hop.
    win = (0.5 - 0.5 * np.cos(2.0 * math.pi * np.arange(win_len, dtype=np.float32) / float(win_len))).astype(
        np.float32
    )

    out = np.zeros(target_len + win_len, dtype=np.float32)
    win_sum = np.zeros(target_len + win_len, dtype=np.float32)

    n_frames = max(1, int(math.ceil(max(0, target_len - win_len) / float(syn_hop))) + 1)
    max_in_pos = max(0, src_len - win_len)
    ana_step = float(max_in_pos) / float(max(1, n_frames - 1))

    prev_in_pos = 0
    for f_idx in range(n_frames):
        out_pos = f_idx * syn_hop
        if out_pos >= target_len:
            break
        if f_idx == 0:
            best_in = 0
        else:
            nom_in = int(round(f_idx * ana_step))
            nom_in = max(0, min(max_in_pos, nom_in))
            nat_pos = prev_in_pos + syn_hop
            if nat_pos + win_len <= src_len and delta > 0:
                ref = src[nat_pos : nat_pos + win_len]
                s_lo = max(0, nom_in - delta)
                s_hi = min(max_in_pos, nom_in + delta)
                if s_hi > s_lo:
                    search_buf = src[s_lo : s_hi + win_len]
                    corr = np.correlate(search_buf, ref, mode="valid")
                    best_in = s_lo + int(np.argmax(corr))
                else:
                    best_in = nom_in
            else:
                best_in = nom_in

        frame = src[best_in : best_in + win_len]
        out[out_pos : out_pos + win_len] += frame * win
        win_sum[out_pos : out_pos + win_len] += win
        prev_in_pos = best_in

    out = out[:target_len]
    win_sum = win_sum[:target_len]
    valid = win_sum > 1e-4
    out[valid] /= win_sum[valid]
    if not np.all(valid):
        # Smoothly fill any trailing uncovered tail from the end of src.
        tail_n = int(np.sum(~valid))
        if tail_n > 0:
            out[~valid] = src[-tail_n:] if tail_n <= src_len else 0.0
    return np.ascontiguousarray(out, dtype=np.float32)


def _apply_loudness_shift(wav: np.ndarray, rng: random.Random, *, min_abs_db: float = 3.0) -> np.ndarray:
    """Shift turn loudness between -8 dB (quiet/whisper) and +7 dB (loud/emphatic) with soft limiter."""
    db = rng.uniform(-8.0, -min_abs_db) if rng.random() < 0.5 else rng.uniform(min_abs_db, 7.0)
    gain = float(10.0 ** (db / 20.0))
    return _soft_limit(wav * gain)


def _apply_spectral_tilt(wav: np.ndarray, sr: int, rng: random.Random, *, max_db: float = 7.0) -> np.ndarray:
    """Apply zero-phase 2nd-order Butterworth shelf EQ (+/- 3.5..7 dB muffled vs bright presence)."""
    if wav.shape[0] < 32:
        return _soft_limit(wav)
    nyq = 0.5 * float(sr)
    fc = rng.uniform(850.0, 1450.0)
    wn = max(0.02, min(0.95, fc / nyq))
    sos_lp = butter(2, wn, btype="lowpass", output="sos")
    lp = sosfiltfilt(sos_lp, wav.astype(np.float64)).astype(np.float32)
    hp = wav - lp

    db = rng.uniform(3.5, max_db) * (-1.0 if rng.random() < 0.5 else 1.0)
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


def _apply_pitch_prosody(
    wav: np.ndarray,
    sr: int,
    rng: random.Random,
    *,
    min_semitones: float = 1.5,
    max_semitones: float = 3.0,
) -> np.ndarray:
    """Shift pitch by +/- 1.5..3.0 semitones while preserving exact sample length via WSOLA."""
    target_len = wav.shape[0]
    if target_len < 64:
        return _soft_limit(wav)
    semitones = rng.uniform(min_semitones, max_semitones) * (-1.0 if rng.random() < 0.5 else 1.0)
    pitch_ratio = float(2.0 ** (semitones / 12.0))
    # Anti-aliased polyphase resample changes pitch by (down / up) ~= pitch_ratio, then WSOLA restores exact duration.
    frac = Fraction(1.0 / pitch_ratio).limit_denominator(48)
    up, down = int(frac.numerator), int(frac.denominator)
    if up == down:
        return _soft_limit(wav)
    resampled = resample_poly(wav.astype(np.float32), up, down).astype(np.float32)
    restored = _wsola_time_scale_exact(resampled, target_len, sr=sr)
    return _soft_limit(restored)


def apply_turn_tone_shift(wav: np.ndarray, sr: int, rng: random.Random, mode: str = "random") -> np.ndarray:
    """Apply tone/prosody/loudness/EQ shift to a speech turn while preserving exact sample length."""
    arr = np.nan_to_num(np.asarray(wav, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    orig_len = arr.shape[0]
    if orig_len == 0:
        return np.zeros(0, dtype=np.float32)

    chosen = mode
    if chosen == "random":
        roll = rng.random()
        if roll < 0.22:
            chosen = "loudness"
        elif roll < 0.44:
            chosen = "spectral_tilt"
        elif roll < 0.72:
            chosen = "pitch_prosody"
        else:
            chosen = "combo"

    if chosen == "loudness":
        out = _apply_loudness_shift(arr, rng)
    elif chosen == "spectral_tilt":
        out = _apply_spectral_tilt(arr, sr, rng)
    elif chosen == "pitch_prosody":
        out = _apply_pitch_prosody(arr, sr, rng)
    elif chosen == "combo":
        out = _apply_pitch_prosody(arr, sr, rng, min_semitones=1.5, max_semitones=2.7)
        if rng.random() < 0.5:
            out = _apply_spectral_tilt(out, sr, rng, max_db=6.0)
        else:
            out = _apply_loudness_shift(out, rng, min_abs_db=3.0)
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
    """Shift tone/pitch/loudness/EQ on a subset of non-overlapping turns per speaker with 20ms cosine crossfade.

    Preserves exact waveform length, timestamps, and speaker identities, and never shifts all turns of a speaker
    identically so intra-speaker contrast is always retained.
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
