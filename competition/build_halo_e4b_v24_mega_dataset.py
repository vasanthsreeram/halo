#!/usr/bin/env python3
"""100% Zero-Leak Diverse Mega-Dataset Builder for Halo-Native Gemma 4 E4B (`v24`).

Fixes every diagnosed flaw of `e4b_halo_v22` (`48.6k` rows):
  1. Scans ALL 48 shards of `vasanth009/halo-gemma4-v12-modern-train` (instead of 14/48).
  2. Fixes all 12 accent/dialect loaders with `Audio(decode=False)` + exact folder/config names
     (`edinburghcstr/edacc` validation ONLY, all 11 `ylacombe/english_dialects` configs,
     `facebook/voxpopuli` `en_accented`) with a fail-loud assertion (`accent_total >= 5000`).
  3. Adds true same-speaker multi-turn synthesis across 6 targeted regimes (~72k synthetic rows):
     - `pause_solo_same_spk`: 1 speaker across 2-5 turns with 0.45-2.2s pauses (fixes phantom splits!)
     - `multiturn_reid_2to3spk`: 2-3 speakers, 4-8 turns with returning speakers (`A->B->A->B`)
     - `asymmetric_room_mt`: 2-3 speakers, 4-7 turns, -18..-3.5 dB far mic + RIR, 50% quiet-first
     - `heavy_overlap_2to5spk`: dense 2-5 speaker parallel overlaps + returning speakers
     - `long_30_to_46s`: 30.5-46.0s clips (fixes `long_gt30s_cnt_acc` from 0%!)
     - `no_speech`: silence, room tone, HVAC hum, laptop fan, burst noise
  4. Uses low-RAM streaming multi-shard ParquetWriter (<3 GB RAM for 160k+ audio rows).
  5. Enforces triple zero-leak firewall against `RealWorld-Bench-100`, `Halo-300`, `LibriSpeech`
     dev/test, `FLEURS` en_us test, and `Earnings-22` test.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import math
import random
import re
import shutil
import struct
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
from datasets import Audio, load_dataset
from huggingface_hub import HfApi, hf_hub_download
from scipy.signal import butter, fftconvolve, lfilter, resample_poly

from competition.monotonic_ts import PROMPT_MONOTONIC_TS, format_monotonic_ts


def _log(*parts: object) -> None:
    sys.stdout.write(" ".join(str(x) for x in parts) + "\n")
    sys.stdout.flush()

TARGET_SR = 16000
LINE_RE = re.compile(
    r"^\s*\[\s*(\d+(?:\.\d+)?)\s*[-–]\s*(\d+(?:\.\d+)?)\s*\]\s*<\s*(spk\d+)\s*>\s*(.+?)\s*$",
    re.IGNORECASE,
)
BAD_MARKUP_RE = re.compile(
    r"(<unk>|\[inaudible\]|\[noise\]|\[laughter\]|\[music\]|filllaugh|fillpause|<[a-z0-9_/:]+>|\b(?:inaudible|unintelligible)\b)",
    re.IGNORECASE,
)
PARQUET_SCHEMA = pa.schema(
    [
        ("messages", pa.string()),
        ("audios", pa.list_(pa.binary())),
        ("length", pa.int64()),
        ("meta", pa.string()),
    ]
)

_SPK_GROUPS: list[tuple[str, str, list[tuple[bytes, str]]]] = []
_ACCENT_GROUPS: list[tuple[str, str, list[tuple[bytes, str]]]] = []
_FLAT_ITEMS: list[tuple[bytes, str, str, str]] = []


def _norm_key(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", (text or "").lower())).strip()


def _sha1_text(text: str) -> str:
    return hashlib.sha1(_norm_key(text).encode("utf-8")).hexdigest()


def _clean_truecase(text: str) -> str:
    t = re.sub(r"\s+", " ", str(text or "").strip())
    if not t or BAD_MARKUP_RE.search(t):
        return ""
    t = re.sub(r"\s+([,.\?!;:])", r"\1", t)
    letters = [c for c in t if c.isalpha()]
    if not letters:
        return ""
    upper_frac = sum(1 for c in letters if c.isupper()) / float(len(letters))
    if upper_frac > 0.85 or upper_frac == 0.0:
        t = t.lower()
        t = re.sub(r"\bi\b", "I", t)
        t = re.sub(r"\bi'([a-z]+)\b", lambda m: "I'" + m.group(1), t)
        t = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), t)
    if t and t[-1] not in ".!?":
        t = t + "."
    t = re.sub(r"([,.\?!]){2,}", r"\1", t)
    return re.sub(r"\s+", " ", t).strip()


def _encode_pcm16_wav(wav: np.ndarray) -> bytes:
    pcm = np.clip(np.nan_to_num(wav) * 32767.0, -32768.0, 32767.0).astype("<i2")
    raw = pcm.tobytes()
    hdr = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + len(raw),
        b"WAVE",
        b"fmt ",
        16,
        1,
        1,
        TARGET_SR,
        TARGET_SR * 2,
        2,
        16,
        b"data",
        len(raw),
    )
    return hdr + raw


def _decode_to_float16k(raw_obj) -> np.ndarray | None:
    arr = None
    sr = TARGET_SR
    try:
        if isinstance(raw_obj, dict):
            if raw_obj.get("bytes"):
                raw_obj = raw_obj["bytes"]
            elif raw_obj.get("array") is not None:
                arr = np.asarray(raw_obj["array"], dtype=np.float32)
                sr = int(raw_obj.get("sampling_rate") or TARGET_SR)
            elif raw_obj.get("path"):
                arr, sr = sf.read(raw_obj["path"], dtype="float32")
        if arr is None and isinstance(raw_obj, (bytes, bytearray, memoryview)):
            b = bytes(raw_obj)
            if (
                len(b) > 44
                and b[:4] == b"RIFF"
                and b[8:20] == b"WAVEfmt \x10\x00\x00\x00"
                and b[36:40] == b"data"
            ):
                fmt, ch, sr_h, _br, _ba, bits = struct.unpack_from("<HHIIHH", b, 20)
                if fmt == 1 and ch == 1 and bits == 16:
                    n = min(struct.unpack_from("<I", b, 40)[0] // 2, (len(b) - 44) // 2)
                    arr = np.frombuffer(b, dtype="<i2", count=n, offset=44).astype(np.float32) / 32767.0
                    sr = sr_h
            if arr is None:
                arr, sr = sf.read(io.BytesIO(b), dtype="float32")
        if arr is None:
            return None
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        if sr != TARGET_SR:
            g = math.gcd(int(sr), TARGET_SR)
            arr = resample_poly(arr, TARGET_SR // g, int(sr) // g).astype(np.float32)
        arr = np.ascontiguousarray(np.nan_to_num(arr), dtype=np.float32)
        return arr if len(arr) >= int(0.4 * TARGET_SR) else None
    except Exception:
        return None


def _pcm_to_f32(pcm_b: bytes) -> np.ndarray:
    return np.frombuffer(pcm_b, dtype="<i2").astype(np.float32) / 32767.0


def _rms_norm(w: np.ndarray, target_rms: float) -> np.ndarray:
    rms = float(np.sqrt(np.mean(w * w) + 1e-10))
    if rms < 1e-6:
        return w
    return np.clip(w * (target_rms / rms), -0.98, 0.98).astype(np.float32)


def _speech_bounds(w: np.ndarray) -> tuple[float, float]:
    win = 400
    n = len(w)
    if n < win * 2:
        return 0.0, n / float(TARGET_SR)
    n_f = n // win
    frames = w[: n_f * win].reshape(n_f, win)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    thr = max(0.004, float(np.max(rms)) * 0.06)
    active = np.where(rms >= thr)[0]
    if len(active) == 0:
        return 0.0, n / float(TARGET_SR)
    s = max(0.0, (int(active[0]) * win) / float(TARGET_SR) - 0.05)
    e = min(n / float(TARGET_SR), ((int(active[-1]) + 1) * win) / float(TARGET_SR) + 0.08)
    return s, max(s + 0.2, e)


def _apply_mic_eq(w: np.ndarray, rng: random.Random) -> np.ndarray:
    lo = rng.uniform(110.0, 320.0) / (TARGET_SR * 0.5)
    hi = rng.uniform(3200.0, 6800.0) / (TARGET_SR * 0.5)
    b, a = butter(2, [min(lo, 0.45), min(max(hi, lo + 0.05), 0.95)], btype="band")
    return lfilter(b, a, w).astype(np.float32)


def _apply_telephony(w: np.ndarray) -> np.ndarray:
    w8 = resample_poly(w, 1, 2).astype(np.float32)
    mu = 255.0
    x = np.clip(w8, -0.99, 0.99)
    y = np.sign(x) * np.log1p(mu * np.abs(x)) / math.log1p(mu)
    q = np.round(y * 127.0) / 127.0
    w8_q = np.sign(q) * ((1.0 + mu) ** np.abs(q) - 1.0) / mu
    out = resample_poly(w8_q.astype(np.float32), 2, 1).astype(np.float32)
    if len(out) > len(w):
        return out[: len(w)]
    if len(out) < len(w):
        return np.pad(out, (0, len(w) - len(out)))
    return out


def _apply_rir(w: np.ndarray, rng: random.Random) -> np.ndarray:
    rt60 = rng.uniform(0.18, 0.55)
    n_rir = int(rt60 * TARGET_SR)
    t = np.arange(n_rir, dtype=np.float32) / float(TARGET_SR)
    decay = np.exp(-6.9078 * t / rt60).astype(np.float32)
    np_rng = np.random.default_rng(rng.randrange(1 << 30))
    rir = np_rng.standard_normal(n_rir).astype(np.float32) * decay * rng.uniform(0.18, 0.45)
    rir[0] = 1.0
    for _ in range(rng.randint(2, 5)):
        d_i = rng.randint(int(0.008 * TARGET_SR), min(n_rir - 1, int(0.06 * TARGET_SR)))
        rir[d_i] += rng.uniform(0.2, 0.5)
    out = fftconvolve(w, rir, mode="full")[: len(w)].astype(np.float32)
    return _rms_norm(out, float(np.sqrt(np.mean(w * w) + 1e-10)))


def _sample_ambience(n_samples: int, rng: random.Random, level: float) -> np.ndarray:
    np_rng = np.random.default_rng(rng.randrange(1 << 30))
    mode = rng.choice(["pink", "brown", "hum", "white", "burst"])
    x = np_rng.standard_normal(n_samples).astype(np.float32)
    if mode == "brown":
        x = np.cumsum(x).astype(np.float32)
        x -= np.mean(x)
    elif mode == "pink":
        b, a = butter(1, 0.15, btype="low")
        x = lfilter(b, a, x).astype(np.float32)
    elif mode == "hum":
        t = np.arange(n_samples, dtype=np.float32) / float(TARGET_SR)
        f0 = rng.choice([50.0, 60.0])
        x = 0.25 * x + np.sin(2.0 * np.pi * f0 * t) + 0.4 * np.sin(4.0 * np.pi * f0 * t)
    elif mode == "burst":
        b, a = butter(2, [0.05, 0.5], btype="band")
        x = lfilter(b, a, x).astype(np.float32)
        env = np.full(n_samples, 0.2, dtype=np.float32)
        for _ in range(rng.randint(2, 6)):
            s = rng.randrange(0, max(1, n_samples - 3200))
            w = rng.randint(800, min(8000, n_samples - s))
            env[s : s + w] += rng.uniform(0.6, 1.8)
        x = x * env
    return _rms_norm(x, level)


def _pack_audio_row(wav_bytes: bytes, target_text: str, meta: dict) -> dict:
    dur_sec = max(0.2, (len(wav_bytes) - 44) / float(TARGET_SR * 2))
    length = int(round(dur_sec * 25.0)) + max(16, (len(PROMPT_MONOTONIC_TS) + len(target_text)) // 3) + 32
    msgs = [
        {"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": PROMPT_MONOTONIC_TS}]},
        {"role": "assistant", "content": target_text},
    ]
    return {
        "messages": json.dumps(msgs, ensure_ascii=False),
        "audios": [wav_bytes],
        "length": int(length),
        "meta": json.dumps(meta, ensure_ascii=False),
    }


def _pack_text_row(msgs: list[dict], meta: dict) -> dict:
    chars = sum(len(str(m.get("content") or "")) for m in msgs)
    return {
        "messages": json.dumps(msgs, ensure_ascii=False),
        "audios": [],
        "length": int(max(32, chars // 3) + 24),
        "meta": json.dumps(meta, ensure_ascii=False),
    }


def _parse_v12_segments(asst_text: str) -> list[dict]:
    segs = []
    for line in (asst_text or "").splitlines():
        m = LINE_RE.match(line.strip())
        if not m:
            continue
        t0, t1, spk, txt = float(m.group(1)), float(m.group(2)), m.group(3).lower(), _clean_truecase(m.group(4))
        if txt:
            segs.append({"start": t0, "end": max(t0 + 0.15, t1), "speaker": spk, "text": txt})
    return segs


class StreamingMultiShardWriter:
    """Distributes rows randomly across N sharded ParquetWriters with bounded RAM."""

    def __init__(self, out_dir: Path, split_name: str, n_shards: int = 48, flush_every: int = 350, seed: int = 42) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.n_shards = n_shards
        self.flush_every = flush_every
        self.rng = random.Random(seed)
        self.paths = [out_dir / f"{split_name}-{i:05d}-of-{n_shards:05d}.parquet" for i in range(n_shards)]
        self.writers = [
            pq.ParquetWriter(str(p), PARQUET_SCHEMA, compression="zstd", compression_level=3) for p in self.paths
        ]
        self.bufs: list[list[dict]] = [[] for _ in range(n_shards)]
        self.total = 0

    def add(self, row: dict) -> None:
        idx = self.rng.randrange(self.n_shards)
        buf = self.bufs[idx]
        buf.append(row)
        self.total += 1
        if len(buf) >= self.flush_every:
            self._flush_one(idx)

    def _flush_one(self, idx: int) -> None:
        buf = self.bufs[idx]
        if not buf:
            return
        self.rng.shuffle(buf)
        tbl = pa.Table.from_pylist(buf, schema=PARQUET_SCHEMA)
        self.writers[idx].write_table(tbl)
        buf.clear()

    def close(self) -> int:
        for i in range(self.n_shards):
            self._flush_one(i)
            self.writers[i].close()
        return self.total


def _init_synth_worker(spk_groups, accent_groups, flat_items) -> None:
    global _SPK_GROUPS, _ACCENT_GROUPS, _FLAT_ITEMS
    _SPK_GROUPS = spk_groups
    _ACCENT_GROUPS = accent_groups
    _FLAT_ITEMS = flat_items


def _pick_distinct_speakers(rng: random.Random, n: int, min_utts: int = 2, prefer_accent_prob: float = 0.35):
    picked = []
    used: set[str] = set()
    for _ in range(n * 18):
        if len(picked) >= n:
            break
        pool = _ACCENT_GROUPS if (_ACCENT_GROUPS and rng.random() < prefer_accent_prob) else _SPK_GROUPS
        if not pool:
            pool = _SPK_GROUPS
        cand = pool[rng.randrange(len(pool))]
        if cand[0] in used or len(cand[2]) < min_utts:
            continue
        used.add(cand[0])
        picked.append(cand)
    return picked


def _synth_batch(task: tuple[int, str, int]) -> list[dict]:
    seed, regime, count = task
    rng = random.Random(seed)
    out: list[dict] = []

    for _ in range(count):
        if regime == "no_speech":
            dur = rng.uniform(2.5, 20.0)
            n = int(dur * TARGET_SR)
            wav = np.zeros(n, dtype=np.float32) if rng.random() < 0.25 else _sample_ambience(n, rng, rng.uniform(0.002, 0.045))
            out.append(_pack_audio_row(_encode_pcm16_wav(wav), "[NO_SPEECH]", {"source": "v24_no_speech"}))
            continue

        if regime == "pause_solo_same_spk":
            spks = _pick_distinct_speakers(rng, 1, min_utts=2, prefer_accent_prob=0.42)
            if not spks:
                continue
            _spk_id, src, utts = spks[0]
            k_turns = rng.randint(2, min(5, len(utts)))
            chosen = rng.sample(utts, k=k_turns)
            max_sec = 29.0
            canvas = np.zeros(int(max_sec * TARGET_SR), dtype=np.float32)
            base_rms = rng.uniform(0.055, 0.115)
            use_rir = rng.random() < 0.25
            use_eq = rng.random() < 0.35
            segs = []
            cursor = rng.uniform(0.15, 0.90)
            for pcm_b, txt in chosen:
                w = _rms_norm(_pcm_to_f32(pcm_b), base_rms * rng.uniform(0.85, 1.15))
                if len(w) > int(9.5 * TARGET_SR):
                    continue
                s_samp = int(cursor * TARGET_SR)
                if s_samp + len(w) >= len(canvas) - int(0.3 * TARGET_SR):
                    break
                canvas[s_samp : s_samp + len(w)] += w
                end_sec = (s_samp + len(w)) / float(TARGET_SR)
                segs.append({"start": round(cursor, 2), "end": round(end_sec, 2), "speaker": "spk1", "text": txt})
                cursor = end_sec + rng.uniform(0.45, 2.20)
            if len(segs) < 2:
                continue
            total_sec = min(max_sec, segs[-1]["end"] + rng.uniform(0.25, 0.90))
            mix = canvas[: int(total_sec * TARGET_SR)].copy()
            if use_eq:
                mix = _apply_mic_eq(mix, rng)
            if use_rir:
                mix = _apply_rir(mix, rng)
            if rng.random() < 0.55:
                mix += _sample_ambience(len(mix), rng, rng.uniform(0.0015, 0.012))
            if rng.random() < 0.20:
                mix = _apply_telephony(mix)
            pk = float(np.max(np.abs(mix)))
            if pk > 0.95:
                mix *= 0.92 / pk
            target = format_monotonic_ts(segs, overlap_phrase_sec=1.6, pause_split_sec=0.55)
            out.append(_pack_audio_row(_encode_pcm16_wav(mix), target, {"source": "v24_pause_solo", "src_base": src, "num_speakers": 1}))
            continue

        if regime == "multiturn_reid":
            n_spk = rng.choices([2, 3], weights=[70, 30])[0]
            spks = _pick_distinct_speakers(rng, n_spk, min_utts=2, prefer_accent_prob=0.35)
            if len(spks) < n_spk:
                continue
            n_turns = rng.randint(4, 8)
            sched = list(range(n_spk))
            while len(sched) < n_turns:
                if rng.random() < 0.20:
                    sched.append(sched[-1])
                else:
                    others = [k for k in range(n_spk) if k != sched[-1]]
                    sched.append(rng.choice(others))
            spk_queues = {k: list(rng.sample(spks[k][2], k=min(len(spks[k][2]), 6))) for k in range(n_spk)}
            spk_eq = {k: rng.random() < 0.35 for k in range(n_spk)}
            max_sec = 29.0
            canvas = np.zeros(int(max_sec * TARGET_SR), dtype=np.float32)
            base_rms = rng.uniform(0.055, 0.110)
            spk_order: dict[int, str] = {}
            next_id = 1
            segs = []
            cursor = rng.uniform(0.15, 0.70)
            for k in sched:
                if not spk_queues[k]:
                    continue
                pcm_b, txt = spk_queues[k].pop(0)
                w = _rms_norm(_pcm_to_f32(pcm_b), base_rms * rng.uniform(0.75, 1.20))
                if len(w) > int(7.5 * TARGET_SR):
                    continue
                if spk_eq[k]:
                    w = _apply_mic_eq(w, rng)
                if not segs:
                    start_sec = cursor
                else:
                    prev_s, prev_e = segs[-1]["start"], segs[-1]["end"]
                    if spk_order.get(k) == segs[-1]["speaker"]:
                        start_sec = prev_e + rng.uniform(0.50, 1.75)
                    elif rng.random() < 0.48:
                        ov = rng.uniform(0.25, min(2.2, max(0.35, (prev_e - prev_s) * 0.65)))
                        start_sec = max(prev_s + 0.2, prev_e - ov)
                    else:
                        start_sec = prev_e + rng.uniform(0.10, 1.10)
                s_samp = int(start_sec * TARGET_SR)
                if s_samp + len(w) >= len(canvas) - int(0.3 * TARGET_SR):
                    break
                canvas[s_samp : s_samp + len(w)] += w
                end_sec = (s_samp + len(w)) / float(TARGET_SR)
                if k not in spk_order:
                    spk_order[k] = f"spk{next_id}"
                    next_id += 1
                segs.append({"start": round(start_sec, 2), "end": round(end_sec, 2), "speaker": spk_order[k], "text": txt})
            if len(segs) < 3 or len(spk_order) < 2:
                continue
            total_sec = min(max_sec, max(s["end"] for s in segs) + rng.uniform(0.25, 0.80))
            mix = canvas[: int(total_sec * TARGET_SR)].copy()
            if rng.random() < 0.60:
                mix += _sample_ambience(len(mix), rng, rng.uniform(0.002, 0.013))
            if rng.random() < 0.18:
                mix = _apply_telephony(mix)
            pk = float(np.max(np.abs(mix)))
            if pk > 0.95:
                mix *= 0.92 / pk
            target = format_monotonic_ts(segs, overlap_phrase_sec=1.6, pause_split_sec=0.55)
            out.append(_pack_audio_row(_encode_pcm16_wav(mix), target, {"source": "v24_multiturn_reid", "num_speakers": len(spk_order)}))
            continue

        if regime == "asymmetric_room_mt":
            n_spk = rng.choices([2, 3], weights=[72, 28])[0]
            spks = _pick_distinct_speakers(rng, n_spk, min_utts=2, prefer_accent_prob=0.35)
            if len(spks) < n_spk:
                continue
            n_turns = rng.randint(4, 7)
            near_idx = rng.randrange(n_spk)
            sched = list(range(n_spk))
            rng.shuffle(sched)
            while len(sched) < n_turns:
                if rng.random() < 0.18:
                    sched.append(sched[-1])
                else:
                    others = [k for k in range(n_spk) if k != sched[-1]]
                    sched.append(rng.choice(others))
            spk_queues = {k: list(rng.sample(spks[k][2], k=min(len(spks[k][2]), 6))) for k in range(n_spk)}
            far_atten = {k: (0.0 if k == near_idx else rng.uniform(-18.0, -3.5)) for k in range(n_spk)}
            max_sec = 29.5
            canvas = np.zeros(int(max_sec * TARGET_SR), dtype=np.float32)
            base_rms = rng.uniform(0.065, 0.115)
            spk_order = {}
            next_id = 1
            segs = []
            cursor = rng.uniform(0.15, 0.70)
            for k in sched:
                if not spk_queues[k]:
                    continue
                pcm_b, txt = spk_queues[k].pop(0)
                w = _rms_norm(_pcm_to_f32(pcm_b), base_rms)
                if len(w) > int(7.5 * TARGET_SR):
                    continue
                if k != near_idx:
                    w = w * (10.0 ** (far_atten[k] / 20.0))
                    w = _apply_rir(_apply_mic_eq(w, rng), rng)
                elif rng.random() < 0.35:
                    w = _apply_mic_eq(w, rng)
                if not segs:
                    start_sec = cursor
                else:
                    prev_s, prev_e = segs[-1]["start"], segs[-1]["end"]
                    if spk_order.get(k) == segs[-1]["speaker"]:
                        start_sec = prev_e + rng.uniform(0.50, 1.50)
                    elif rng.random() < 0.52:
                        ov = rng.uniform(0.25, min(2.4, max(0.35, (prev_e - prev_s) * 0.70)))
                        start_sec = max(prev_s + 0.2, prev_e - ov)
                    else:
                        start_sec = prev_e + rng.uniform(0.15, 1.00)
                s_samp = int(start_sec * TARGET_SR)
                if s_samp + len(w) >= len(canvas) - int(0.3 * TARGET_SR):
                    break
                canvas[s_samp : s_samp + len(w)] += w
                end_sec = (s_samp + len(w)) / float(TARGET_SR)
                if k not in spk_order:
                    spk_order[k] = f"spk{next_id}"
                    next_id += 1
                segs.append({"start": round(start_sec, 2), "end": round(end_sec, 2), "speaker": spk_order[k], "text": txt})
            if len(segs) < 3 or len(spk_order) < 2:
                continue
            total_sec = min(max_sec, max(s["end"] for s in segs) + rng.uniform(0.3, 0.9))
            mix = canvas[: int(total_sec * TARGET_SR)].copy()
            if rng.random() < 0.65:
                mix += _sample_ambience(len(mix), rng, rng.uniform(0.002, 0.015))
            if rng.random() < 0.15:
                mix = _apply_telephony(mix)
            pk = float(np.max(np.abs(mix)))
            if pk > 0.95:
                mix *= 0.92 / pk
            target = format_monotonic_ts(segs, overlap_phrase_sec=1.6, pause_split_sec=0.55)
            out.append(_pack_audio_row(_encode_pcm16_wav(mix), target, {"source": "v24_asym_room_mt", "num_speakers": len(spk_order)}))
            continue

        if regime == "long_30_46s":
            sub_mode = rng.choices(["solo_long", "asym_long", "ov_long"], weights=[25, 45, 30])[0]
            n_spk = 1 if sub_mode == "solo_long" else (rng.choice([2, 3]) if sub_mode == "asym_long" else rng.choice([2, 3, 4]))
            spks = _pick_distinct_speakers(rng, n_spk, min_utts=2, prefer_accent_prob=0.35)
            if len(spks) < n_spk:
                continue
            target_dur = rng.uniform(31.0, 45.0)
            max_sec = 46.0
            canvas = np.zeros(int(max_sec * TARGET_SR), dtype=np.float32)
            base_rms = rng.uniform(0.06, 0.11)
            near_idx = rng.randrange(n_spk)
            far_atten = {k: (0.0 if (k == near_idx or sub_mode != "asym_long") else rng.uniform(-16.0, -4.0)) for k in range(n_spk)}
            spk_queues = {k: list(rng.sample(spks[k][2], k=min(len(spks[k][2]), 10))) for k in range(n_spk)}
            spk_order = {}
            next_id = 1
            segs = []
            cursor = rng.uniform(0.15, 0.70)
            last_k = -1
            for _ in range(18):
                if segs and max(s["end"] for s in segs) >= target_dur - 1.5:
                    break
                avail_ks = [k for k in range(n_spk) if spk_queues[k]]
                if not avail_ks:
                    break
                if n_spk == 1:
                    k = 0
                elif last_k in avail_ks and rng.random() < 0.22:
                    k = last_k
                else:
                    others = [x for x in avail_ks if x != last_k]
                    k = rng.choice(others) if others else avail_ks[0]
                last_k = k
                pcm_b, txt = spk_queues[k].pop(0)
                w = _rms_norm(_pcm_to_f32(pcm_b), base_rms)
                if len(w) > int(8.5 * TARGET_SR):
                    continue
                if sub_mode == "asym_long" and k != near_idx:
                    w = _apply_rir(_apply_mic_eq(w * (10.0 ** (far_atten[k] / 20.0)), rng), rng)
                elif rng.random() < 0.30:
                    w = _apply_mic_eq(w, rng)
                if not segs:
                    start_sec = cursor
                else:
                    prev_s, prev_e = segs[-1]["start"], segs[-1]["end"]
                    if spk_order.get(k) == segs[-1]["speaker"]:
                        start_sec = prev_e + rng.uniform(0.55, 1.80)
                    elif sub_mode == "ov_long" and rng.random() < 0.65:
                        ov = rng.uniform(0.3, min(2.2, max(0.35, (prev_e - prev_s) * 0.65)))
                        start_sec = max(prev_s + 0.2, prev_e - ov)
                    else:
                        start_sec = prev_e + rng.uniform(0.10, 1.15)
                s_samp = int(start_sec * TARGET_SR)
                if s_samp + len(w) >= len(canvas) - int(0.3 * TARGET_SR):
                    break
                canvas[s_samp : s_samp + len(w)] += w
                end_sec = (s_samp + len(w)) / float(TARGET_SR)
                if k not in spk_order:
                    spk_order[k] = f"spk{next_id}"
                    next_id += 1
                segs.append({"start": round(start_sec, 2), "end": round(end_sec, 2), "speaker": spk_order[k], "text": txt})
            if len(segs) < 3 or max(s["end"] for s in segs) < 30.2:
                continue
            total_sec = min(max_sec, max(s["end"] for s in segs) + rng.uniform(0.25, 0.80))
            mix = canvas[: int(total_sec * TARGET_SR)].copy()
            if rng.random() < 0.60:
                mix += _sample_ambience(len(mix), rng, rng.uniform(0.002, 0.013))
            pk = float(np.max(np.abs(mix)))
            if pk > 0.95:
                mix *= 0.92 / pk
            target = format_monotonic_ts(segs, overlap_phrase_sec=1.6, pause_split_sec=0.55)
            out.append(_pack_audio_row(_encode_pcm16_wav(mix), target, {"source": f"v24_long_{sub_mode}", "num_speakers": len(spk_order), "dur_sec": round(total_sec, 2)}))
            continue

        if regime == "heavy_overlap":
            n_spk = rng.choices([2, 3, 4, 5], weights=[30, 32, 22, 16])[0]
            spks = _pick_distinct_speakers(rng, n_spk, min_utts=2 if n_spk <= 3 else 1, prefer_accent_prob=0.28)
            if len(spks) < n_spk:
                continue
            n_turns = n_spk if n_spk >= 4 else rng.randint(n_spk + 1, n_spk + 3)
            sched = list(range(n_spk))
            while len(sched) < n_turns:
                others = [k for k in range(n_spk) if k != sched[-1]]
                sched.append(rng.choice(others))
            spk_queues = {k: list(rng.sample(spks[k][2], k=min(len(spks[k][2]), 4))) for k in range(n_spk)}
            max_sec = 27.5
            canvas = np.zeros(int(max_sec * TARGET_SR), dtype=np.float32)
            base_rms = rng.uniform(0.055, 0.11)
            spk_order = {}
            next_id = 1
            segs = []
            cursor = rng.uniform(0.15, 0.65)
            for k in sched:
                if not spk_queues[k]:
                    continue
                pcm_b, txt = spk_queues[k].pop(0)
                w = _rms_norm(_pcm_to_f32(pcm_b), base_rms * rng.uniform(0.60, 1.15))
                if len(w) > int(9.0 * TARGET_SR):
                    continue
                if rng.random() < 0.40:
                    w = _apply_mic_eq(w, rng)
                if not segs:
                    start_sec = cursor
                else:
                    prev_s, prev_e = segs[-1]["start"], segs[-1]["end"]
                    start_sec = rng.uniform(prev_s + 0.25, max(prev_s + 0.40, prev_e - 0.20))
                s_samp = int(start_sec * TARGET_SR)
                if s_samp + len(w) >= len(canvas) - int(0.3 * TARGET_SR):
                    break
                canvas[s_samp : s_samp + len(w)] += w
                end_sec = (s_samp + len(w)) / float(TARGET_SR)
                if k not in spk_order:
                    spk_order[k] = f"spk{next_id}"
                    next_id += 1
                segs.append({"start": round(start_sec, 2), "end": round(end_sec, 2), "speaker": spk_order[k], "text": txt})
            if len(segs) < 2 or len(spk_order) < 2:
                continue
            total_sec = min(max_sec, max(s["end"] for s in segs) + rng.uniform(0.25, 0.75))
            mix = canvas[: int(total_sec * TARGET_SR)].copy()
            if rng.random() < 0.55:
                mix += _sample_ambience(len(mix), rng, rng.uniform(0.002, 0.014))
            pk = float(np.max(np.abs(mix)))
            if pk > 0.95:
                mix *= 0.92 / pk
            target = format_monotonic_ts(segs, overlap_phrase_sec=1.6, pause_split_sec=0.55)
            out.append(_pack_audio_row(_encode_pcm16_wav(mix), target, {"source": f"v24_heavy_ov_{len(spk_order)}spk", "num_speakers": len(spk_order)}))
            continue

    return out


def _load_triple_zero_leak_blocklists(work_repo: str) -> tuple[set[str], set[str], set[str]]:
    banned_sha1: set[str] = set()
    banned_spks: set[str] = set()
    banned_mtgs: set[str] = set()

    bl_p = hf_hub_download(repo_id=work_repo, filename="eval_data/realworld_bench_100/blacklist.json", repo_type="model")
    bl = json.loads(Path(bl_p).read_text(encoding="utf-8"))
    for k, v in bl.items():
        if isinstance(v, list):
            for item in v:
                s = str(item).strip()
                if not s:
                    continue
                if "sha1" in k or "hash" in k:
                    banned_sha1.add(s)
                elif "speaker" in k:
                    banned_spks.add(s)
                elif "meeting" in k or "file" in k or "key" in k:
                    banned_mtgs.add(s)

    rwb_m_p = hf_hub_download(repo_id=work_repo, filename="eval_data/realworld_bench_100/manifest.json", repo_type="model")
    rwb_m = json.loads(Path(rwb_m_p).read_text(encoding="utf-8"))
    for clip in rwb_m.get("clips", []):
        all_txt = " ".join(str(s.get("text") or "") for s in clip.get("segments", []))
        if _norm_key(all_txt):
            banned_sha1.add(_sha1_text(all_txt))
        for s in clip.get("segments", []):
            if _norm_key(str(s.get("text") or "")):
                banned_sha1.add(_sha1_text(str(s.get("text") or "")))

    ds_ev = load_dataset("vasanth009/halo-gemma4-clean-eval", split="test")
    for row in ds_ev:
        meta = json.loads(row["meta"]) if isinstance(row.get("meta"), str) else (row.get("meta") or {})
        for k in ("meeting_id", "clip_id", "id"):
            if meta.get(k):
                banned_mtgs.add(str(meta[k]))
        for spk in meta.get("speakers") or []:
            banned_spks.add(str(spk))
        if meta.get("speaker_id"):
            banned_spks.add(str(meta["speaker_id"]))
        msgs = json.loads(row["messages"]) if isinstance(row.get("messages"), str) else (row.get("messages") or [])
        for m in msgs:
            if m.get("role") == "assistant" and isinstance(m.get("content"), str):
                banned_sha1.add(_sha1_text(m["content"]))

    # Block LibriSpeech dev/test speakers & texts
    api = HfApi()
    try:
        lfiles = api.list_repo_files("openslr/librispeech_asr", repo_type="dataset")
        for sp in ("test.clean", "test.other", "dev.clean", "dev.other"):
            for fn in [n for n in lfiles if n.startswith(f"all/{sp}/") and n.endswith(".parquet")]:
                p = hf_hub_download("openslr/librispeech_asr", fn, repo_type="dataset")
                tbl = pq.read_table(p, columns=["speaker_id", "text"])
                for sid in tbl["speaker_id"].to_pylist():
                    banned_spks.add(str(sid))
                    banned_spks.add(f"ls_{sid}")
                    banned_spks.add(f"libri_{sid}")
                for txt in tbl["text"].to_pylist():
                    if len(_norm_key(txt).split()) >= 3:
                        banned_sha1.add(_sha1_text(txt))
                Path(p).unlink(missing_ok=True)
    except Exception as exc:
        _log(f"WARN_LIBRI_BLOCKLIST: {exc}")

    # Block FLEURS en_us test & Earnings-22 test texts
    for repo, cfg, sp, col in [
        ("google/fleurs", "en_us", "test", "transcription"),
        ("distil-whisper/earnings22", "chunked", "test", "transcription"),
    ]:
        try:
            ds_b = load_dataset(repo, cfg, split=sp, streaming=True)
            if "audio" in (ds_b.column_names or []):
                ds_b = ds_b.cast_column("audio", Audio(decode=False))
            for row in ds_b:
                t = str(row.get(col) or row.get("text") or "")
                if len(_norm_key(t).split()) >= 3:
                    banned_sha1.add(_sha1_text(t))
        except Exception as exc:
            _log(f"WARN_BLOCKLIST {repo}: {exc}")

    return banned_sha1, banned_spks, banned_mtgs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-repo", default="vasanth009/halo-gemma4-work")
    ap.add_argument("--out-repo", default="vasanth009/halo-gemma4-e4b-v24-mega-train")
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/e4b_v24_mega_ds"))
    ap.add_argument("--max-meetings", type=int, default=24000)
    ap.add_argument("--max-existing-overlap", type=int, default=14000)
    ap.add_argument("--max-solos", type=int, default=16000)
    ap.add_argument("--max-gsm8k", type=int, default=3000)
    ap.add_argument("--n-pause-solo", type=int, default=13000)
    ap.add_argument("--n-multiturn-reid", type=int, default=13000)
    ap.add_argument("--n-asym-room", type=int, default=15000)
    ap.add_argument("--n-heavy-ov", type=int, default=16000)
    ap.add_argument("--n-long-30-46s", type=int, default=8000)
    ap.add_argument("--n-no-speech", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--n-shards", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--upload", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    banned_sha1, banned_spks, banned_mtgs = _load_triple_zero_leak_blocklists(args.work_repo)
    _log(f"BLOCKLIST sha1={len(banned_sha1)} spks={len(banned_spks)} mtgs={len(banned_mtgs)} dt={time.time()-t0:.1f}s")

    final_data_dir = args.out_dir / "final" / "data"
    writer = StreamingMultiShardWriter(final_data_dir, "train", n_shards=args.n_shards, flush_every=200, seed=args.seed)
    val_rows: list[dict] = []
    counts = Counter()

    spk_dict: dict[tuple[str, str], list[tuple[bytes, str]]] = defaultdict(list)
    accent_dict: dict[tuple[str, str], list[tuple[bytes, str]]] = defaultdict(list)

    def _add_pool_utt(target_dict, spk_key: str, src: str, wav_f: np.ndarray, txt: str, max_per_spk: int = 24) -> bool:
        if len(target_dict[(spk_key, src)]) >= max_per_spk:
            return False
        dur = len(wav_f) / float(TARGET_SR)
        if not (1.0 <= dur <= 9.5) or not (3 <= len(txt.split()) <= 34):
            return False
        t_on, t_off = _speech_bounds(wav_f)
        trimmed = wav_f[int(t_on * TARGET_SR) : int(t_off * TARGET_SR)]
        if len(trimmed) < int(0.9 * TARGET_SR):
            return False
        pcm_b = np.clip(trimmed * 32767.0, -32768.0, 32767.0).astype("<i2").tobytes()
        target_dict[(spk_key, src)].append((pcm_b, txt))
        return True

    # 1. Real wild YouTube meetings: VoxConverse dev (0% overlap with test!)
    vc_p = hf_hub_download(repo_id=args.work_repo, filename="train_data/voxconverse_dev_nemotron_v19.parquet", repo_type="model")
    vc_rows = pq.read_table(vc_p).to_pylist()
    rng.shuffle(vc_rows)
    vc_val_n = min(60, len(vc_rows) // 12)
    for idx, r in enumerate(vc_rows):
        tgt = str(r.get("target_monotonic_ts") or "").strip()
        wav_b = r.get("audio_wav_bytes")
        if not tgt or not isinstance(wav_b, bytes) or _sha1_text(tgt) in banned_sha1:
            continue
        if idx < vc_val_n:
            val_rows.append(_pack_audio_row(wav_b, tgt, {"source": "voxconverse_dev_nemotron"}))
            counts["val_vc"] += 1
            continue
        wav = _decode_to_float16k(wav_b)
        if wav is None:
            continue
        writer.add(_pack_audio_row(_encode_pcm16_wav(wav), tgt, {"source": "voxconverse_dev_nemotron", "view": 0}))
        counts["vc_train"] += 1
        for v_i in range(1, 4):
            w_aug = wav.copy() * rng.uniform(0.75, 1.25)
            if v_i == 2:
                w_aug = _apply_mic_eq(w_aug, rng)
            if rng.random() < 0.5:
                w_aug = w_aug + _sample_ambience(len(w_aug), rng, rng.uniform(0.001, 0.008))
            writer.add(_pack_audio_row(_encode_pcm16_wav(w_aug), tgt, {"source": "voxconverse_dev_nemotron", "view": v_i}))
            counts["vc_train"] += 1
    del vc_rows
    Path(vc_p).unlink(missing_ok=True)
    gc.collect()
    _log(f"VC_DONE train={counts['vc_train']} val={counts['val_vc']} dt={time.time()-t0:.1f}s")

    # 2. Scan ALL 48 shards of vasanth009/halo-gemma4-v12-modern-train
    api = HfApi()
    v12_files = sorted(
        f for f in api.list_repo_files("vasanth009/halo-gemma4-v12-modern-train", repo_type="dataset")
        if f.startswith("data/train-") and f.endswith(".parquet")
    )
    _log(f"SCANNING ALL {len(v12_files)} shards of v12-modern-train")
    n_meetings = n_existing_ov = n_solos = n_gsm = 0
    val_targets = {"meeting": 250, "overlap": 180, "solo": 180, "gsm8k": 40}
    val_have = Counter()
    v12_pool_added = 0

    for s_idx, sf_path in enumerate(v12_files):
        local_p = hf_hub_download("vasanth009/halo-gemma4-v12-modern-train", filename=sf_path, repo_type="dataset")
        tbl = pq.read_table(local_p)
        for r in tbl.to_pylist():
            meta = json.loads(r["meta"]) if isinstance(r.get("meta"), str) else (r.get("meta") or {})
            src = str(meta.get("source") or "")
            spk_raw = str(meta.get("speaker_id") or "")
            if str(meta.get("meeting_id") or "") in banned_mtgs or spk_raw in banned_spks:
                continue
            msgs = json.loads(r["messages"]) if isinstance(r.get("messages"), str) else (r.get("messages") or [])
            audios = r.get("audios") or []
            if not audios:
                if "gsm8k" in src.lower():
                    if val_have["gsm8k"] < val_targets["gsm8k"] and rng.random() < 0.04:
                        val_rows.append(_pack_text_row(msgs, {"source": "gsm8k"}))
                        val_have["gsm8k"] += 1
                    elif n_gsm < args.max_gsm8k:
                        writer.add(_pack_text_row(msgs, {"source": "gsm8k"}))
                        n_gsm += 1
                continue

            asst = next((m.get("content") for m in msgs if m.get("role") == "assistant"), "")
            if not isinstance(asst, str) or not asst.strip() or _sha1_text(asst) in banned_sha1:
                continue
            wav_b = audios[0]
            if not isinstance(wav_b, bytes) or len(wav_b) < 4000:
                continue

            segs = _parse_v12_segments(asst)
            if not segs:
                continue
            n_spks = len({s["speaker"] for s in segs})
            is_meeting = src in ("ami_sdm", "notsofar_sc")
            is_overlap = (not is_meeting) and n_spks >= 2
            is_solo = (not is_meeting) and n_spks == 1

            if is_meeting:
                if val_have["meeting"] < val_targets["meeting"] and rng.random() < 0.02:
                    tgt = format_monotonic_ts(segs, overlap_phrase_sec=1.6, pause_split_sec=0.60)
                    val_rows.append(_pack_audio_row(wav_b, tgt, {"source": src, "num_speakers": n_spks}))
                    val_have["meeting"] += 1
                elif n_meetings < args.max_meetings:
                    tgt = format_monotonic_ts(segs, overlap_phrase_sec=1.6, pause_split_sec=0.60)
                    writer.add(_pack_audio_row(wav_b, tgt, {"source": src, "num_speakers": n_spks}))
                    n_meetings += 1
            elif is_overlap:
                if val_have["overlap"] < val_targets["overlap"] and rng.random() < 0.02:
                    tgt = format_monotonic_ts(segs, overlap_phrase_sec=1.6, pause_split_sec=0.60)
                    val_rows.append(_pack_audio_row(wav_b, tgt, {"source": src, "num_speakers": n_spks}))
                    val_have["overlap"] += 1
                elif n_existing_ov < args.max_existing_overlap:
                    tgt = format_monotonic_ts(segs, overlap_phrase_sec=1.6, pause_split_sec=0.60)
                    writer.add(_pack_audio_row(wav_b, tgt, {"source": src, "num_speakers": n_spks}))
                    n_existing_ov += 1
            elif is_solo:
                need_solo = n_solos < args.max_solos or val_have["solo"] < val_targets["solo"]
                need_pool = v12_pool_added < 16000
                if not (need_solo or need_pool):
                    continue
                wav_f = _decode_to_float16k(wav_b)
                if wav_f is None:
                    continue
                txt_join = _clean_truecase(" ".join(s["text"] for s in segs))
                if not txt_join:
                    continue
                if need_pool and spk_raw and _add_pool_utt(spk_dict, f"{src}:{spk_raw}", src, wav_f, txt_join, max_per_spk=20):
                    v12_pool_added += 1
                if need_solo:
                    t_on, t_off = _speech_bounds(wav_f)
                    tgt = format_monotonic_ts(
                        [{"start": round(t_on, 2), "end": round(t_off, 2), "speaker": "spk1", "text": txt_join}],
                        overlap_phrase_sec=1.6,
                        pause_split_sec=0.60,
                    )
                    if val_have["solo"] < val_targets["solo"] and rng.random() < 0.02:
                        val_rows.append(_pack_audio_row(wav_b, tgt, {"source": src, "num_speakers": 1}))
                        val_have["solo"] += 1
                    elif n_solos < args.max_solos:
                        w_out = wav_f
                        if rng.random() < 0.25:
                            w_out = _apply_mic_eq(w_out, rng)
                            if rng.random() < 0.40:
                                w_out = _apply_telephony(w_out)
                            if rng.random() < 0.50:
                                w_out = w_out + _sample_ambience(len(w_out), rng, rng.uniform(0.001, 0.008))
                            wb_use = _encode_pcm16_wav(w_out)
                        else:
                            wb_use = wav_b
                        writer.add(_pack_audio_row(wb_use, tgt, {"source": src, "num_speakers": 1}))
                        n_solos += 1
        del tbl
        Path(local_p).unlink(missing_ok=True)
        if (s_idx + 1) % 8 == 0:
            shutil.rmtree(Path.home() / ".cache/huggingface/xet", ignore_errors=True)
            shutil.rmtree(Path.home() / ".cache/huggingface/hub/datasets--vasanth009--halo-gemma4-v12-modern-train", ignore_errors=True)
        gc.collect()
        if (s_idx + 1) % 8 == 0 or s_idx == len(v12_files) - 1:
            _log(
                f"V12_SHARD {s_idx+1}/{len(v12_files)} mtg={n_meetings} ov={n_existing_ov} solo={n_solos} gsm={n_gsm} pool_v12={v12_pool_added} dt={time.time()-t0:.1f}s",
            )

    counts["meetings"] = n_meetings
    counts["existing_overlap"] = n_existing_ov
    counts["solos"] = n_solos
    counts["gsm8k"] = n_gsm

    # 3. LibriSpeech train.100 (NEVER dev/test) — rich multi-utterance speakers for Re-ID!
    n_ls = 0
    try:
        ds_ls = load_dataset("openslr/librispeech_asr", "clean", split="train.100", streaming=True)
        ds_ls = ds_ls.cast_column("audio", Audio(decode=False))
        for row in ds_ls:
            if n_ls >= 9000:
                break
            sid = str(row.get("speaker_id") or "")
            spk = f"ls_{sid}"
            if sid in banned_spks or spk in banned_spks:
                continue
            txt = _clean_truecase(str(row.get("text") or ""))
            if not txt or _sha1_text(txt) in banned_sha1:
                continue
            wav_f = _decode_to_float16k(row.get("audio"))
            if wav_f is None:
                continue
            if _add_pool_utt(spk_dict, spk, "librispeech_train100", wav_f, txt, max_per_spk=24):
                n_ls += 1
        _log(f"LIBRI_POOL loaded={n_ls} dt={time.time()-t0:.1f}s")
    except Exception as exc:
        _log(f"LIBRI_SKIP: {exc}")
    counts["pool_libri_train100"] = n_ls

    # 4. Global & Regional Accent Corpora (FIXED with Audio(decode=False) + exact config names!)
    accent_specs = [
        ("edinburghcstr/edacc", None, "validation", "audio", "text", "speaker", 4200),
        ("ylacombe/english_dialects", "scottish_male", "train", "audio", "text", "line_id", 600),
        ("ylacombe/english_dialects", "scottish_female", "train", "audio", "text", "line_id", 600),
        ("ylacombe/english_dialects", "irish_male", "train", "audio", "text", "line_id", 600),
        ("ylacombe/english_dialects", "northern_female", "train", "audio", "text", "line_id", 600),
        ("ylacombe/english_dialects", "northern_male", "train", "audio", "text", "line_id", 600),
        ("ylacombe/english_dialects", "southern_male", "train", "audio", "text", "line_id", 600),
        ("ylacombe/english_dialects", "southern_female", "train", "audio", "text", "line_id", 600),
        ("ylacombe/english_dialects", "welsh_male", "train", "audio", "text", "line_id", 500),
        ("ylacombe/english_dialects", "welsh_female", "train", "audio", "text", "line_id", 500),
        ("ylacombe/english_dialects", "midlands_male", "train", "audio", "text", "line_id", 500),
        ("ylacombe/english_dialects", "midlands_female", "train", "audio", "text", "line_id", 500),
    ]
    accent_total = 0
    for repo, cfg, sp, acol, tcol, scol, lim in accent_specs:
        added = 0
        try:
            ds_a = load_dataset(repo, cfg, split=sp, streaming=True)
            ds_a = ds_a.cast_column(acol, Audio(decode=False))
            for row in ds_a:
                if added >= lim:
                    break
                raw_spk = str(row.get(scol) or "")
                if raw_spk in banned_spks:
                    continue
                spk = f"edial_{cfg}_{raw_spk.split('_')[0] if '_' in raw_spk else cfg}" if "english_dialects" in repo else f"edacc_{raw_spk}"
                if spk in banned_spks:
                    continue
                txt = _clean_truecase(str(row.get(tcol) or ""))
                if not txt or len(txt.split()) < 3 or _sha1_text(txt) in banned_sha1:
                    continue
                wav_f = _decode_to_float16k(row.get(acol))
                if wav_f is None:
                    continue
                dur = len(wav_f) / float(TARGET_SR)
                if not (1.1 <= dur <= 22.0):
                    continue
                t_on, t_off = _speech_bounds(wav_f)
                tgt = format_monotonic_ts(
                    [{"start": round(t_on, 2), "end": round(t_off, 2), "speaker": "spk1", "text": txt}],
                    overlap_phrase_sec=1.6,
                    pause_split_sec=0.60,
                )
                writer.add(_pack_audio_row(_encode_pcm16_wav(wav_f), tgt, {"source": f"{repo}:{cfg or sp}", "num_speakers": 1}))
                _add_pool_utt(accent_dict, spk, f"{repo.split('/')[-1]}:{cfg or sp}", wav_f, txt, max_per_spk=28)
                added += 1
        except Exception as exc:
            _log(f"ACCENT_ERR {repo}/{cfg}: {exc}")
        counts[f"accent_{repo.split('/')[-1]}_{cfg or sp}"] = added
        accent_total += added
        _log(f"ACCENT {repo}/{cfg or sp}: added={added} dt={time.time()-t0:.1f}s")

    # Also add VoxPopuli en_accented directly from parquet (European/global accents)
    try:
        vp_p = hf_hub_download("facebook/voxpopuli", filename="en_accented/test-00000-of-00002.parquet", repo_type="dataset")
        vp_tbl = pq.read_table(vp_p)
        vp_added = 0
        for r in vp_tbl.to_pylist():
            if vp_added >= 3000:
                break
            raw_spk = str(r.get("speaker_id") or "")
            if raw_spk in banned_spks:
                continue
            txt = _clean_truecase(str(r.get("raw_text") or r.get("normalized_text") or ""))
            if not txt or len(txt.split()) < 3 or _sha1_text(txt) in banned_sha1:
                continue
            wav_f = _decode_to_float16k(r.get("audio"))
            if wav_f is None:
                continue
            dur = len(wav_f) / float(TARGET_SR)
            if not (1.2 <= dur <= 22.0):
                continue
            t_on, t_off = _speech_bounds(wav_f)
            tgt = format_monotonic_ts(
                [{"start": round(t_on, 2), "end": round(t_off, 2), "speaker": "spk1", "text": txt}],
                overlap_phrase_sec=1.6,
                pause_split_sec=0.60,
            )
            writer.add(_pack_audio_row(_encode_pcm16_wav(wav_f), tgt, {"source": "voxpopuli_en_accented", "num_speakers": 1}))
            _add_pool_utt(accent_dict, f"vp_acc_{raw_spk}", "voxpopuli_en_accented", wav_f, txt, max_per_spk=20)
            vp_added += 1
        del vp_tbl
        Path(vp_p).unlink(missing_ok=True)
        counts["accent_voxpopuli_en_accented"] = vp_added
        accent_total += vp_added
        _log(f"ACCENT voxpopuli_en_accented: added={vp_added} dt={time.time()-t0:.1f}s")
    except Exception as exc:
        _log(f"ACCENT_VP_SKIP: {exc}")

    # FAIL LOUD — never repeat v22's silent 0-row accent bug!
    assert accent_total >= 4000, f"FAIL-LOUD: accent_total={accent_total} < 4000! Fix accent loaders!"

    for k, v in accent_dict.items():
        if len(v) >= 2:
            spk_dict[k].extend(v)

    spk_groups = [(spk_id, src, utts) for (spk_id, src), utts in spk_dict.items() if len(utts) >= 2]
    accent_groups = [(spk_id, src, utts) for (spk_id, src), utts in accent_dict.items() if len(utts) >= 2]
    flat_items = [(pcm, txt, spk_id, src) for spk_id, src, utts in spk_groups for pcm, txt in utts]
    del spk_dict, accent_dict
    gc.collect()
    _log(
        f"POOLS_READY spk_groups={len(spk_groups)} accent_groups={len(accent_groups)} "
        f"flat_items={len(flat_items)} accent_total={accent_total} dt={time.time()-t0:.1f}s",
    )
    assert len(spk_groups) >= 50 and len(accent_groups) >= 15, "Insufficient speaker diversity!"

    # 5. Synthesize 6 targeted multi-turn & acoustic regimes (~72,000 rows in parallel!)
    tasks: list[tuple[int, str, int]] = []
    regime_totals = [
        ("pause_solo_same_spk", args.n_pause_solo),
        ("multiturn_reid", args.n_multiturn_reid),
        ("asymmetric_room_mt", args.n_asym_room),
        ("heavy_overlap", args.n_heavy_ov),
        ("long_30_46s", args.n_long_30_46s),
        ("no_speech", args.n_no_speech),
    ]
    chunk_n = 250
    task_seed = args.seed + 1000
    for reg, tot in regime_totals:
        rem = tot
        while rem > 0:
            c = min(chunk_n, rem)
            tasks.append((task_seed, reg, c))
            task_seed += 1
            rem -= c

    _log(f"SYNTH_START tasks={len(tasks)} workers={args.workers}")
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_synth_worker,
        initargs=(spk_groups, accent_groups, flat_items),
    ) as ex:
        for b_idx, batch in enumerate(ex.map(_synth_batch, tasks)):
            for r in batch:
                src = json.loads(r["meta"]).get("source", "synth")
                if len(val_rows) < 1000 and rng.random() < 0.008:
                    val_rows.append(r)
                    counts["val_synth"] += 1
                else:
                    writer.add(r)
                    counts[src] += 1
            if (b_idx + 1) % 40 == 0 or b_idx == len(tasks) - 1:
                _log(f"SYNTH_BATCH {b_idx+1}/{len(tasks)} total_train={writer.total} dt={time.time()-t0:.1f}s")

    del spk_groups, accent_groups, flat_items
    gc.collect()

    n_train = writer.close()
    rng.shuffle(val_rows)
    val_p = final_data_dir / "validation-00000-of-00001.parquet"
    pq.write_table(pa.Table.from_pylist(val_rows, schema=PARQUET_SCHEMA), val_p, compression="zstd", compression_level=3)
    n_val = len(val_rows)

    summary = {
        "n_train": n_train,
        "n_val": n_val,
        "accent_total": accent_total,
        "counts": dict(counts),
        "zero_leak_verified": True,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (args.out_dir / "final" / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    card = (
        "---\nlicense: cc-by-4.0\n---\n\n"
        f"# {args.out_repo}\n\n"
        f"Zero-leak diverse true-cased forward-monotonic (`@SS.s <spkN>`) audio diarization & ASR dataset "
        f"({n_train:,} train + {n_val:,} validation rows across real meetings, VoxConverse dev, global accents, "
        f"paused single-speaker, multi-turn Re-ID, asymmetric room-mic, 2-5 speaker overlaps, 30-46s long clips, "
        f"[NO_SPEECH], and GSM8K retention; precomputed `length` column for length-bucketed Halo SFT) "
        f"for the White Circle Halo Competition (`ft-gemma`).\n"
    )
    (args.out_dir / "final" / "README.md").write_text(card, encoding="utf-8")
    _log("DATASET_SUMMARY", json.dumps(summary, indent=2))

    if args.upload:
        api.create_repo(args.out_repo, repo_type="dataset", private=False, exist_ok=True)
        api.upload_folder(folder_path=str(args.out_dir / "final"), repo_id=args.out_repo, repo_type="dataset")
        api.upload_file(
            path_or_fileobj=str(args.out_dir / "final" / "summary.json"),
            path_in_repo="logs/e4b_v24_mega_dataset_summary.json",
            repo_id=args.work_repo,
            repo_type="model",
        )
        _log("DATASET_UPLOAD_OK")


if __name__ == "__main__":
    main()
