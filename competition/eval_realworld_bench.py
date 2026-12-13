#!/usr/bin/env python3
"""Unified, un-gameable RealWorld-Bench-100 Evaluator.

Scores ANY model on the exact same 100 real-world clips across 10 strict metrics:
  1. Whisper-norm Agnostic WER (pure word accuracy)
  2. Whisper-norm cpWER (permutation-optimal speaker-attributed WER)
  3. Speaker Attribution Gap (cpWER - Agnostic WER)
  4. Quiet Far-Speaker Word Recall (word recall on -8..-18 dB room-reverb interjectors)
  5. Overlap-inclusive 100ms-grid DER / Miss / FA / Conf
  6. Exact Speaker Count Accuracy (0/1/2/3/4 speakers)
  7. Hallucination / Repetition Loop Rate (3-gram loops, dirty AMI tags, >1.75x inflation)
  8. True-Case & Punctuation Rate (mixed-case + punctuation preserved)
  9. Silence / Ambient Refusal Accuracy (exact 0 words on 0-spk clips)
 10. Long (>30s) Clip Stitch Speaker Count Accuracy

Backends:
  --backend nemotron          (local Nemotron 3.5 HTTP API on hcserver:8096)
  --backend cohere_pyannote   (Cohere Transcribe 2.0 + Pyannote Community-1)
  --backend gemma             (any Gemma 4 E2B checkpoint or PEFT adapter on CUDA/MPS)
"""

from __future__ import annotations

import argparse
import base64
import importlib
import itertools
import json
import math
import re
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf

try:
    from scipy.optimize import linear_sum_assignment
except ImportError:
    linear_sum_assignment = None

try:
    import torch
except ImportError:
    torch = None

try:
    from transformers import AutoModelForMultimodalLM, AutoModelForSpeechSeq2Seq, AutoProcessor
except ImportError:
    AutoModelForMultimodalLM = AutoModelForSpeechSeq2Seq = AutoProcessor = None

try:
    from peft import PeftModel
except ImportError:
    PeftModel = None

from competition.monotonic_ts import (
    PROMPT_MONOTONIC_TS,
    is_monotonic_ts_text,
    parse_monotonic_ts,
)


def _log(*parts: object) -> None:
    sys.stdout.write(" ".join(str(x) for x in parts) + "\n")
    sys.stdout.flush()

TARGET_SR = 16000
DIRTY_TAG_RE = re.compile(r"\b(?:filllaugh|fill|pname|inaudible|unknown)\b", re.IGNORECASE)
DIAR_LINE_RE = re.compile(
    r"^\s*(?:\[\s*(\d+(?:\.\d+)?)\s*[-–]\s*(\d+(?:\.\d+)?)\s*\]\s*)?"
    r"(?:<\s*(spk:?\d+)\s*>|(?:speaker\s*(\d+))\s*:?)\s*(.+?)\s*$",
    re.IGNORECASE,
)
CAUSAL_TS_LINE_RE = re.compile(
    r"^\s*\[\s*(\d+(?:\.\d+)?)\s*\]\s*<\s*(spk:?\d+)\s*>\s*(.*?)\s*(?:\[\s*(\d+(?:\.\d+)?)\s*\])?\s*$",
    re.IGNORECASE,
)
INTERLEAVED_TAG_RE = re.compile(r"<\s*spk:?(\d+)\s*>", re.IGNORECASE)

HALO_TS_PROMPT = (
    "Transcribe and diarize this audio clip with overlapping speech. "
    "Output one line per utterance in chronological start-time order using exact format: "
    "[MM.m-MM.m] <spkN> transcript text\n"
    "Assign speaker labels <spk1>, <spk2>, ... in order of first appearance."
)

HALO_INTERLEAVED_PROMPT = (
    "Transcribe this audio with proper capitalization and punctuation. "
    "Include all spoken words, even when multiple speakers overlap or speak quietly in the background. "
    "Output in chronological order using speaker tags <spk1>, <spk2>, ... in order of first appearance. "
    "If there is no speech, output [NO_SPEECH]."
)

HALO_SOT_PROMPT = (
    "Transcribe and diarize this audio with proper capitalization and punctuation. "
    "Output one complete utterance per line in chronological start-time order as: <spkN> transcript text. "
    "Assign <spk1>, <spk2>, ... in order of first appearance and preserve every speaker's full words even during overlap. "
    "If there is no speech, output [NO_SPEECH]."
)

HALO_CAUSAL_TS_PROMPT = (
    "Transcribe and diarize this audio with proper capitalization and punctuation. "
    "Output one complete utterance per line in chronological start-time order using exact format: "
    "[MM.m] <spkN> transcript text [MM.m]\n"
    "Assign <spk1>, <spk2>, ... in order of first appearance. If there is no speech, output [NO_SPEECH]."
)

BASE_GEMMA_PROMPT = (
    "Transcribe this audio accurately with proper capitalization and punctuation. "
    "If multiple speakers speak, label turns with <spk1>, <spk2>, etc. "
    "If there is no speech, output [NO_SPEECH]."
)

NEMO_INSTRUCTION = (
    "Transcribe this audio with punctuation and capitalization. Include all spoken words and verbal fillers. "
    "Write numbers in their standard written form. Put speaker tags <spk:0> <spk:1> <spk:2> <spk:3> on the transcription."
)

try:
    from whisper_normalizer.english import EnglishTextNormalizer

    _WHISPER_NORM = EnglishTextNormalizer()
except Exception:
    _WHISPER_NORM = None


def norm_words(text: str) -> list[str]:
    s = re.sub(r"@\d+(?:\.\d+)?", " ", text or "")
    s = re.sub(r"\[\s*\d+(?:\.\d+)?\s*(?:[-–]\s*\d+(?:\.\d+)?\s*)?\]", " ", s)
    s = re.sub(r"<\s*/?spk:?\d+\s*>", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"\[?\s*no[_\s-]*speech\s*\]?", " ", s, flags=re.IGNORECASE)
    s = _WHISPER_NORM(s) if _WHISPER_NORM is not None else re.sub(r"[^a-z0-9'\s]", " ", s.lower())
    s = re.sub(r"\s+", " ", s).strip()
    return s.split() if s else []


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    n, m = len(ref), len(hyp)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        rw = ref[i - 1]
        for j in range(1, m + 1):
            cost = 0 if rw == hyp[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m]


def compute_cpwer_edits(ref_by_spk: dict[str, list[str]], hyp_by_spk: dict[str, list[str]]) -> tuple[int, int]:
    r_spks = [s for s, w in ref_by_spk.items() if w]
    h_spks = [s for s, w in hyp_by_spk.items() if w]
    total_ref = sum(len(ref_by_spk[s]) for s in r_spks)
    if not r_spks:
        return sum(len(hyp_by_spk[s]) for s in h_spks), 0
    if not h_spks:
        return total_ref, total_ref

    k = max(len(r_spks), len(h_spks))
    r_pad = r_spks + [None] * (k - len(r_spks))
    h_pad = h_spks + [None] * (k - len(h_spks))
    cost = [[0] * k for _ in range(k)]
    for i, rs in enumerate(r_pad):
        rw = ref_by_spk[rs] if rs is not None else []
        for j, hs in enumerate(h_pad):
            hw = hyp_by_spk[hs] if hs is not None else []
            cost[i][j] = edit_distance(rw, hw)

    if k <= 7:
        best = min(sum(cost[i][perm[i]] for i in range(k)) for perm in itertools.permutations(range(k)))
    else:
        if linear_sum_assignment is None:
            raise RuntimeError("scipy is required for >7 speaker cpWER assignment")
        ri, ci = linear_sum_assignment(np.array(cost, dtype=np.int64))
        best = int(sum(cost[i][j] for i, j in zip(ri, ci, strict=True)))
    return int(best), int(total_ref)


def compute_der_counts(
    ref_segs: list[dict],
    hyp_segs: list[dict],
    dur_sec: float,
    step: float = 0.1,
) -> dict:
    """Overlap-inclusive 100ms-grid DER (Miss, FA, Conf, TotalRefSec)."""
    n_frames = max(1, int(round(dur_sec / step)))
    r_spks = sorted({s["speaker"] for s in ref_segs})
    h_spks = sorted({s["speaker"] for s in hyp_segs if s.get("start") is not None and s.get("end") is not None})

    r_grid: list[set[str]] = [set() for _ in range(n_frames)]
    h_grid: list[set[str]] = [set() for _ in range(n_frames)]
    for s in ref_segs:
        f0 = max(0, int(round(float(s["start"]) / step)))
        f1 = min(n_frames, max(f0 + 1, int(round(float(s["end"]) / step))))
        for f in range(f0, f1):
            r_grid[f].add(s["speaker"])
    for s in hyp_segs:
        if s.get("start") is None or s.get("end") is None:
            continue
        f0 = max(0, int(round(float(s["start"]) / step)))
        f1 = min(n_frames, max(f0 + 1, int(round(float(s["end"]) / step))))
        for f in range(f0, f1):
            h_grid[f].add(s["speaker"])

    # Optimal speaker mapping maximizing co-occurrence frames
    ov_mat = {(rs, hs): 0 for rs in r_spks for hs in h_spks}
    for f in range(n_frames):
        for rs in r_grid[f]:
            for hs in h_grid[f]:
                ov_mat[(rs, hs)] += 1

    mapping: dict[str, str] = {}
    if r_spks and h_spks:
        if linear_sum_assignment is None:
            raise RuntimeError("scipy is required for DER optimal speaker assignment")
        mat = np.zeros((len(r_spks), len(h_spks)), dtype=np.int64)
        for i, rs in enumerate(r_spks):
            for j, hs in enumerate(h_spks):
                mat[i, j] = -ov_mat[(rs, hs)]
        ri, ci = linear_sum_assignment(mat)
        for i, j in zip(ri, ci, strict=True):
            if ov_mat[(r_spks[i], h_spks[j])] > 0:
                mapping[h_spks[j]] = r_spks[i]

    miss = fa = conf = ref_total = 0
    for f in range(n_frames):
        rs_set = r_grid[f]
        hs_mapped = {mapping.get(h, f"__unmapped_{h}") for h in h_grid[f]}
        n_r = len(rs_set)
        n_h = len(hs_mapped)
        ref_total += n_r
        matched = len(rs_set & hs_mapped)
        if n_r > n_h:
            miss += n_r - n_h
            conf += n_h - matched
        else:
            fa += n_h - n_r
            conf += n_r - matched

    return {
        "ref_frames": ref_total,
        "miss_frames": miss,
        "fa_frames": fa,
        "conf_frames": conf,
        "has_timestamps": bool(h_spks),
    }


def detect_repetition_or_dirty(raw_text: str, ref_word_cnt: int, hyp_words: list[str]) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if DIRTY_TAG_RE.search(raw_text or ""):
        reasons.append("dirty_ami_tag")
    if len(hyp_words) >= 9:
        ngrams: dict[tuple[str, str, str], int] = {}
        for i in range(len(hyp_words) - 2):
            ng = (hyp_words[i], hyp_words[i + 1], hyp_words[i + 2])
            ngrams[ng] = ngrams.get(ng, 0) + 1
        if ngrams and max(ngrams.values()) >= 3:
            reasons.append("3gram_repeat_loop")
    if ref_word_cnt >= 8 and len(hyp_words) > int(1.75 * ref_word_cnt):
        reasons.append("word_inflation_gt1.75x")
    return bool(reasons), reasons


def has_truecase_and_punct(raw_text: str) -> bool:
    clean = re.sub(r"@\d+(?:\.\d+)?", " ", raw_text or "")
    clean = re.sub(r"\[\s*\d+(?:\.\d+)?\s*(?:[-–]\s*\d+(?:\.\d+)?\s*)?\]", " ", clean)
    clean = re.sub(r"<\s*/?spk:?\d+\s*>", " ", clean, flags=re.IGNORECASE)
    clean = clean.strip()
    if len(clean) < 8:
        return False
    has_upper = any(c.isupper() for c in clean)
    has_lower = any(c.islower() for c in clean)
    has_punct = bool(re.search(r"[.,?!]", clean))
    return has_upper and has_lower and has_punct


def parse_gemma_output(raw_text: str, chunk_dur: float, offset_sec: float = 0.0, total_dur: float | None = None) -> list[dict]:
    if re.fullmatch(r"\s*\[?\s*no[_\s-]*speech\s*\]?\s*", raw_text or "", flags=re.IGNORECASE):
        return []
    if is_monotonic_ts_text(raw_text or ""):
        m_segs = parse_monotonic_ts(raw_text, chunk_dur, offset_sec=offset_sec, total_dur=total_dur)
        if m_segs:
            return m_segs
    max_dur = total_dur if total_dur is not None else (offset_sec + chunk_dur)
    segs: list[dict] = []
    # 1) Try line-by-line causal_ts, timestamped, or <spkN> SOT/interleaved format
    untimed_turns: list[tuple[str, str]] = []
    for line in (raw_text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        # Causal timestamp line: "[05.8] <spk2> Complete fluent sentence. [11.4]"
        mc = CAUSAL_TS_LINE_RE.match(line)
        if mc:
            t0_s, spk_tag, txt, t1_s = mc.groups()
            txt = re.sub(r"</\s*spk:?\d+\s*>", "", txt or "", flags=re.IGNORECASE)
            txt = re.sub(r"\s+", " ", txt).strip()
            if not txt:
                continue
            num = re.search(r"(\d+)", spk_tag).group(1)
            spk = f"spk{num}"
            t0 = max(0.0, min(chunk_dur, float(t0_s)))
            if t1_s is not None:
                t1 = max(t0 + 0.05, min(chunk_dur, float(t1_s)))
            else:
                t1 = min(chunk_dur, max(t0 + 0.4, t0 + len(txt.split()) * 0.38))
            segs.append({
                "start": round(min(max_dur, offset_sec + t0), 2),
                "end": round(min(max_dur, max(offset_sec + t0 + 0.05, offset_sec + t1)), 2),
                "speaker": spk,
                "text": txt,
            })
            continue
        # Handle inline multi-tag interleaved line: "<spk1> hi <spk2> hello"
        if len(INTERLEAVED_TAG_RE.findall(line)) >= 2 and not re.match(r"^\[\d", line):
            parts = INTERLEAVED_TAG_RE.split(line)
            for idx in range(1, len(parts), 2):
                sid = parts[idx]
                txt = re.sub(r"</\s*spk:?\d+\s*>", "", parts[idx + 1] if idx + 1 < len(parts) else "", flags=re.IGNORECASE)
                txt = re.sub(r"\s+", " ", txt).strip()
                if txt:
                    untimed_turns.append((f"spk{sid}", txt))
            continue

        m = DIAR_LINE_RE.match(line)
        if not m:
            continue
        t0_s, t1_s, spk_tag, spk_num, txt = m.groups()
        txt = re.sub(r"</\s*spk:?\d+\s*>", "", txt or "", flags=re.IGNORECASE)
        txt = re.sub(r"\s+", " ", txt).strip()
        if not txt:
            continue
        if spk_tag:
            num = re.search(r"(\d+)", spk_tag).group(1)
            spk = f"spk{num}"
        else:
            spk = f"spk{spk_num}"
        if t0_s is None and t1_s is None:
            untimed_turns.append((spk, txt))
            continue
        t0 = float(t0_s) if t0_s is not None else 0.0
        t1 = float(t1_s) if t1_s is not None else chunk_dur
        t0 = max(0.0, min(chunk_dur, t0))
        t1 = max(t0 + 0.05, min(chunk_dur, t1))
        segs.append({
            "start": round(min(max_dur, offset_sec + t0), 2),
            "end": round(min(max_dur, max(offset_sec + t0 + 0.05, offset_sec + t1)), 2),
            "speaker": spk,
            "text": txt,
        })
    if untimed_turns and not segs:
        tot_w = max(1, sum(len(t.split()) for _, t in untimed_turns))
        cur_t = 0.0
        for spk, txt in untimed_turns:
            dt = chunk_dur * (len(txt.split()) / float(tot_w))
            t0 = round(min(max_dur, offset_sec + cur_t), 2)
            t1 = round(min(max_dur, max(t0 + 0.05, offset_sec + cur_t + dt)), 2)
            segs.append({"start": t0, "end": t1, "speaker": spk, "text": txt})
            cur_t += dt
    if not segs:
        clean = re.sub(r"</?[^>]+>", " ", raw_text or "")
        clean = re.sub(r"\s+", " ", clean).strip()
        if clean and not re.fullmatch(r"\[?\s*no[_\s-]*speech\s*\]?", clean, flags=re.IGNORECASE):
            segs.append({
                "start": round(offset_sec, 2),
                "end": round(min(max_dur, offset_sec + chunk_dur), 2),
                "speaker": "spk1",
                "text": clean,
            })
    return segs


def _build_smart_chunks(arr: np.ndarray, sr: int = TARGET_SR) -> list[tuple[float, float, np.ndarray]]:
    total_n = len(arr)
    dur = total_n / float(sr)
    if dur <= 29.5:
        return [(0.0, dur, arr)]
    win_sec = 28.5
    min_ov = 10.0
    n_chunks = max(2, int(math.ceil((dur - min_ov) / max(8.0, win_sec - min_ov))))
    win_n = int(win_sec * sr)
    rms_win = max(1, int(0.25 * sr))
    rms_step = max(1, int(0.05 * sr))
    nudge_n = int(1.0 * sr)

    def _valley_near(center: int, lo_b: int, hi_b: int) -> int:
        lo = max(lo_b, center - nudge_n)
        hi = min(hi_b - rms_win, center + nudge_n)
        if hi <= lo + rms_step:
            return max(lo_b, min(hi_b, center))
        best_rms, best_idx = float("inf"), center
        for idx in range(lo, hi, rms_step):
            rms = float(np.sqrt(np.mean(np.square(arr[idx : idx + rms_win], dtype=np.float32))))
            if rms < best_rms:
                best_rms, best_idx = rms, idx + rms_win // 2
        return best_idx

    chunks = []
    span = max(1, total_n - win_n)
    for k in range(n_chunks):
        raw_s = int(round(span * (k / float(n_chunks - 1))))
        raw_e = min(total_n, raw_s + win_n)
        s_idx = 0 if k == 0 else _valley_near(raw_s, max(0, raw_s - nudge_n), min(total_n - int(2.0 * sr), raw_s + nudge_n))
        e_idx = total_n if k == n_chunks - 1 else _valley_near(raw_e, min(total_n, s_idx + int(15.0 * sr)), min(total_n, s_idx + int(29.5 * sr)))
        if e_idx - s_idx > int(29.5 * sr):
            e_idx = s_idx + int(29.5 * sr)
        chunks.append((s_idx / float(sr), e_idx / float(sr), arr[s_idx:e_idx]))
    return chunks


def _stitch_chunks(chunk_results: list[tuple[float, float, list[dict]]], total_dur: float) -> list[dict]:
    if not chunk_results:
        return []
    if len(chunk_results) == 1:
        return list(chunk_results[0][2])
    stitched = list(chunk_results[0][2])
    next_n = max((int(re.search(r"(\d+)$", s["speaker"]).group(1)) for s in stitched if re.search(r"(\d+)$", s["speaker"])), default=0) + 1
    for i in range(1, len(chunk_results)):
        p_s, p_e, _ = chunk_results[i - 1]
        c_s, c_e, c_segs = chunk_results[i]
        if not c_segs:
            continue
        ov_lo, ov_hi = max(p_s, c_s), min(p_e, c_e)
        ov_mid = 0.5 * (ov_lo + ov_hi) if ov_hi > ov_lo else c_s
        prev_ov = [s for s in stitched if s["end"] > ov_lo - 0.5 and s["start"] < ov_hi + 0.5]
        curr_ov = [s for s in c_segs if s["end"] > ov_lo - 0.5 and s["start"] < ov_hi + 0.5]
        scores: dict[tuple[str, str], float] = {}
        for ps in prev_ov:
            pw = set(norm_words(ps["text"]))
            for cs in curr_ov:
                inter = max(0.0, min(ps["end"], cs["end"]) - max(ps["start"], cs["start"]))
                cw = set(norm_words(cs["text"]))
                jac = (len(pw & cw) / float(len(pw | cw))) if (pw and cw) else 0.0
                if inter > 0 or jac > 0:
                    scores[(ps["speaker"], cs["speaker"])] = scores.get((ps["speaker"], cs["speaker"]), 0.0) + inter + 2.5 * jac
        smap, used_p = {}, set()
        for (pspk, cspk), _ in sorted(scores.items(), key=lambda kv: kv[1], reverse=True):
            if cspk not in smap and pspk not in used_p:
                smap[cspk] = pspk
                used_p.add(pspk)
        c_spks = sorted({s["speaker"] for s in c_segs})
        p_spks = sorted({s["speaker"] for s in stitched})
        if not smap and len(p_spks) == 1 and len(c_spks) == 1:
            smap[c_spks[0]] = p_spks[0]
        for cspk in c_spks:
            if cspk not in smap:
                smap[cspk] = f"spk{next_n}"
                next_n += 1
        curr_after_mid = [cs for cs in c_segs if (0.5 * (cs["start"] + cs["end"])) > ov_mid]
        if ov_hi > ov_lo and curr_after_mid:
            stitched = [s for s in stitched if (0.5 * (s["start"] + s["end"])) <= ov_mid]
        kept_prev = [s for s in stitched if s["end"] > ov_mid - 2.0]
        for cs in c_segs:
            m = dict(cs)
            m["speaker"] = smap.get(cs["speaker"], cs["speaker"])
            if ov_hi > ov_lo and 0.5 * (m["start"] + m["end"]) <= ov_mid:
                continue
            cw = set(norm_words(m["text"]))
            dup = False
            for ps in kept_prev:
                if ps["speaker"] != m["speaker"]:
                    continue
                inter = max(0.0, min(ps["end"], m["end"]) - max(ps["start"], m["start"]))
                pw = set(norm_words(ps["text"]))
                jac = (len(pw & cw) / float(len(pw | cw))) if (pw and cw) else 0.0
                if (inter > 0.35 and jac >= 0.30) or jac >= 0.65:
                    dup = True
                    break
            if not dup:
                stitched.append(m)
    stitched.sort(key=lambda s: (s["start"], s["end"], s["speaker"]))
    return stitched


def run_nemotron_clip(wav_path: Path, dur_sec: float, url: str) -> tuple[str, list[dict]]:
    b64 = base64.b64encode(wav_path.read_bytes()).decode("ascii")
    body = {
        "model": "nemotron",
        "timestamp_granularities": ["word"],
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": NEMO_INSTRUCTION},
            {"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}},
        ]}],
    }
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        resp = json.loads(r.read().decode("utf-8", errors="replace"))
    msg = (resp.get("choices") or [{}])[0].get("message", {})
    content = str(msg.get("content") or "").strip()
    tr = resp.get("transcription") if isinstance(resp, dict) else None
    raw_words = (tr.get("words") if isinstance(tr, dict) else None) or resp.get("words") or msg.get("words") or []
    valid = [w for w in raw_words if isinstance(w, dict) and str(w.get("word") or w.get("text") or "").strip() and w.get("start") is not None and w.get("end") is not None]
    if valid:
        by_spk: dict[str, list[tuple[int, dict]]] = {}
        for i, w in enumerate(valid):
            rs = str(w.get("speaker") or f"spk:{w.get('speaker_slot', 0)}").strip().lower()
            by_spk.setdefault(rs, []).append((i, w))
        raw_turns = []
        for rs, items in by_spk.items():
            items.sort(key=lambda p: (float(p[1]["start"]), int(p[1].get("word_index", p[0]))))
            cur = None
            for _, w in items:
                wt = str(w.get("word") or w.get("text") or "").strip()
                ws, we = max(0.0, min(dur_sec, float(w["start"]))), max(0.0, min(dur_sec, float(w["end"])))
                if cur and (ws - cur["end"]) <= 1.5:
                    cur["words"].append(wt)
                    cur["end"] = max(cur["end"], we)
                else:
                    if cur:
                        raw_turns.append(cur)
                    cur = {"rs": rs, "start": ws, "end": max(ws + 0.05, we), "words": [wt]}
            if cur:
                raw_turns.append(cur)
        raw_turns.sort(key=lambda t: (t["start"], t["end"]))
        smap: dict[str, str] = {}
        segs = []
        for t in raw_turns:
            if t["rs"] not in smap:
                smap[t["rs"]] = f"spk{len(smap) + 1}"
            segs.append({"start": round(t["start"], 2), "end": round(t["end"], 2), "speaker": smap[t["rs"]], "text": " ".join(t["words"])})
        return content, segs
    return content, parse_gemma_output(content, dur_sec)


def score_predictions(manifest: dict, preds: dict[str, dict]) -> dict:
    def empty_agg():
        return {
            "n_clips": 0,
            "n_asr_clips": 0,
            "n_rttm_clips": 0,
            "n_sil_clips": 0,
            "n_long_clips": 0,
            "agn_edits": 0,
            "agn_ref_words": 0,
            "cp_edits": 0,
            "cp_ref_words": 0,
            "far_ref_words": 0,
            "far_matched_words": 0,
            "der_ref_frames": 0,
            "der_miss": 0,
            "der_fa": 0,
            "der_conf": 0,
            "exact_cnt_hits": 0,
            "long_cnt_hits": 0,
            "sil_refusal_hits": 0,
            "halluc_hits": 0,
            "punct_tc_hits": 0,
            "n_speech_clips": 0,
            "total_elapsed_sec": 0.0,
            "total_audio_sec": 0.0,
        }

    overall = empty_agg()
    by_bucket: dict[str, dict] = {}
    per_clip: list[dict] = []

    for clip in manifest["clips"]:
        cid = clip["id"]
        bucket = clip["bucket"]
        by_bucket.setdefault(bucket, empty_agg())
        pred = preds[cid]
        raw_text = pred.get("raw_text", "")
        h_segs = pred.get("segments", [])
        r_segs = clip.get("segments", [])
        dur = float(clip["duration_sec"])
        ref_n_spk = int(clip["num_speakers"])
        hyp_spks = sorted({s["speaker"] for s in h_segs if norm_words(s.get("text", "")) or not clip["has_transcript"]})
        hyp_n_spk = len(hyp_spks)
        hyp_all_words = [w for s in h_segs for w in norm_words(s.get("text", ""))]
        ref_all_words = [w for s in r_segs for w in norm_words(s.get("text", ""))]

        clip_rec = {
            "id": cid,
            "bucket": bucket,
            "source": clip["source"],
            "duration_sec": dur,
            "ref_spk": ref_n_spk,
            "hyp_spk": hyp_n_spk,
            "exact_cnt": hyp_n_spk == ref_n_spk,
            "elapsed_sec": round(float(pred.get("elapsed_sec", 0.0)), 3),
            "raw_text_preview": raw_text[:280],
        }

        targets = [overall, by_bucket[bucket]]
        for a in targets:
            a["n_clips"] += 1
            a["total_elapsed_sec"] += float(pred.get("elapsed_sec", 0.0))
            a["total_audio_sec"] += dur
            if hyp_n_spk == ref_n_spk:
                a["exact_cnt_hits"] += 1
            if clip.get("is_long_gt30s"):
                a["n_long_clips"] += 1
                if hyp_n_spk == ref_n_spk:
                    a["long_cnt_hits"] += 1

        if ref_n_spk == 0:
            sil_ok = len(hyp_all_words) == 0
            clip_rec["silence_ok"] = sil_ok
            for a in targets:
                a["n_sil_clips"] += 1
                if sil_ok:
                    a["sil_refusal_hits"] += 1
                if not sil_ok:
                    a["halluc_hits"] += 1
        else:
            is_halluc, h_reasons = detect_repetition_or_dirty(raw_text, len(ref_all_words), hyp_all_words)
            ptc = has_truecase_and_punct(raw_text)
            clip_rec["hallucination"] = is_halluc
            clip_rec["halluc_reasons"] = h_reasons
            clip_rec["truecase_punct"] = ptc
            for a in targets:
                a["n_speech_clips"] += 1
                if is_halluc:
                    a["halluc_hits"] += 1
                if ptc:
                    a["punct_tc_hits"] += 1

        if clip.get("has_transcript") and ref_n_spk > 0:
            agn_ed = edit_distance(ref_all_words, hyp_all_words)
            ref_by_spk: dict[str, list[str]] = {}
            hyp_by_spk: dict[str, list[str]] = {}
            for s in r_segs:
                ref_by_spk.setdefault(s["speaker"], []).extend(norm_words(s.get("text", "")))
            for s in h_segs:
                hyp_by_spk.setdefault(s["speaker"], []).extend(norm_words(s.get("text", "")))
            cp_ed, cp_ref = compute_cpwer_edits(ref_by_spk, hyp_by_spk)
            clip_rec["agn_wer_pct"] = round(100.0 * agn_ed / max(1, len(ref_all_words)), 2)
            clip_rec["cp_wer_pct"] = round(100.0 * cp_ed / max(1, cp_ref), 2)

            # Quiet far-speaker word recall (multiset overlap of far-speaker ref words in hyp!)
            far_words = [w for s in r_segs if s.get("is_far") for w in norm_words(s.get("text", ""))]
            if far_words:
                hyp_bag: dict[str, int] = {}
                for w in hyp_all_words:
                    hyp_bag[w] = hyp_bag.get(w, 0) + 1
                matched_far = 0
                for w in far_words:
                    if hyp_bag.get(w, 0) > 0:
                        matched_far += 1
                        hyp_bag[w] -= 1
                clip_rec["far_spk_recall_pct"] = round(100.0 * matched_far / len(far_words), 2)
                for a in targets:
                    a["far_ref_words"] += len(far_words)
                    a["far_matched_words"] += matched_far

            for a in targets:
                a["n_asr_clips"] += 1
                a["agn_edits"] += agn_ed
                a["agn_ref_words"] += len(ref_all_words)
                a["cp_edits"] += cp_ed
                a["cp_ref_words"] += cp_ref

        if clip.get("has_rttm") and ref_n_spk > 0:
            dc = compute_der_counts(r_segs, h_segs, dur)
            if dc["ref_frames"] > 0:
                clip_rec["der_pct"] = round(100.0 * (dc["miss_frames"] + dc["fa_frames"] + dc["conf_frames"]) / dc["ref_frames"], 2)
                for a in targets:
                    a["n_rttm_clips"] += 1
                    a["der_ref_frames"] += dc["ref_frames"]
                    a["der_miss"] += dc["miss_frames"]
                    a["der_fa"] += dc["fa_frames"]
                    a["der_conf"] += dc["conf_frames"]

        per_clip.append(clip_rec)

    def finalize(a: dict) -> dict:
        agn_wer = round(100.0 * a["agn_edits"] / max(1, a["agn_ref_words"]), 2) if a["agn_ref_words"] else None
        cp_wer = round(100.0 * a["cp_edits"] / max(1, a["cp_ref_words"]), 2) if a["cp_ref_words"] else None
        gap = round(cp_wer - agn_wer, 2) if (cp_wer is not None and agn_wer is not None) else None
        der = round(100.0 * (a["der_miss"] + a["der_fa"] + a["der_conf"]) / max(1, a["der_ref_frames"]), 2) if a["der_ref_frames"] else None
        miss = round(100.0 * a["der_miss"] / max(1, a["der_ref_frames"]), 2) if a["der_ref_frames"] else None
        fa = round(100.0 * a["der_fa"] / max(1, a["der_ref_frames"]), 2) if a["der_ref_frames"] else None
        conf = round(100.0 * a["der_conf"] / max(1, a["der_ref_frames"]), 2) if a["der_ref_frames"] else None
        far_rec = round(100.0 * a["far_matched_words"] / max(1, a["far_ref_words"]), 2) if a["far_ref_words"] else None
        return {
            "n_clips": a["n_clips"],
            "whisper_agnostic_wer_pct": agn_wer,
            "whisper_cpwer_pct": cp_wer,
            "spk_attr_gap_pct": gap,
            "quiet_far_spk_recall_pct": far_rec,
            "der_pct": der,
            "miss_pct": miss,
            "fa_pct": fa,
            "conf_pct": conf,
            "exact_spk_cnt_acc_pct": round(100.0 * a["exact_cnt_hits"] / max(1, a["n_clips"]), 2),
            "hallucination_rate_pct": round(100.0 * a["halluc_hits"] / max(1, a["n_clips"]), 2),
            "truecase_punct_pct": round(100.0 * a["punct_tc_hits"] / max(1, a["n_speech_clips"]), 2) if a["n_speech_clips"] else None,
            "silence_refusal_pct": round(100.0 * a["sil_refusal_hits"] / max(1, a["n_sil_clips"]), 2) if a["n_sil_clips"] else None,
            "long_gt30s_cnt_acc_pct": round(100.0 * a["long_cnt_hits"] / max(1, a["n_long_clips"]), 2) if a["n_long_clips"] else None,
            "avg_rtf": round(a["total_elapsed_sec"] / max(0.01, a["total_audio_sec"]), 4),
            "elapsed_sec": round(a["total_elapsed_sec"], 1),
        }

    return {
        "overall": finalize(overall),
        "by_bucket": {k: finalize(v) for k, v in by_bucket.items()},
        "per_clip": per_clip,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench-dir", type=Path, required=True)
    ap.add_argument("--backend", choices=["nemotron", "gemma", "cohere_pyannote"], required=True)
    ap.add_argument("--model", default="google/gemma-4-E2B-it")
    ap.add_argument("--base-model", default="google/gemma-4-E2B-it")
    ap.add_argument("--format", choices=["monotonic_ts", "timestamped", "interleaved", "phrase_interleaved", "sot", "causal_ts", "base"], default="timestamped")
    ap.add_argument("--nemotron-url", default="http://127.0.0.1:8096/v1/chat/completions")
    ap.add_argument("--rep-penalty", type=float, default=1.02)
    ap.add_argument("--batch-size", type=int, default=0, help="0=auto (16 on CUDA, 1 on MPS/CPU)")
    ap.add_argument("--label", default="")
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--max-clips", type=int, default=0)
    args = ap.parse_args()

    manifest = json.loads((args.bench_dir / "manifest.json").read_text(encoding="utf-8"))
    if args.max_clips > 0:
        manifest["clips"] = manifest["clips"][: args.max_clips]

    preds: dict[str, dict] = {}
    t_all = time.perf_counter()

    if args.backend == "nemotron":
        for idx, clip in enumerate(manifest["clips"], 1):
            wav_p = args.bench_dir / clip["audio_rel"]
            t0 = time.perf_counter()
            try:
                raw, segs = run_nemotron_clip(wav_p, float(clip["duration_sec"]), args.nemotron_url)
            except Exception as exc:
                raw, segs = f"ERROR: {exc}", []
            dt = time.perf_counter() - t0
            preds[clip["id"]] = {"raw_text": raw, "segments": segs, "elapsed_sec": dt}
            if idx % 20 == 0 or idx == len(manifest["clips"]):
                _log(f"[nemotron] {idx}/{len(manifest['clips'])} ({time.perf_counter()-t_all:.1f}s)")

    elif args.backend == "cohere_pyannote":
        sys.path.insert(0, str(Path.home() / "Projects" / "voice-agent-research" / "src"))
        dash = importlib.import_module("dashboard")
        cohere_repo_id = dash.COHERE_REPO_ID
        pyannote_worker_cls = dash.PyannoteWorkerClient
        align_words_to_diarization = dash.align_words_to_diarization
        format_segments_text = dash.format_segments_text
        normalize_pyannote_segments = dash.normalize_pyannote_segments

        dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if dev == "mps" else (torch.bfloat16 if dev == "cuda" else torch.float32)
        c_proc = AutoProcessor.from_pretrained(cohere_repo_id, local_files_only=True)
        c_mod = AutoModelForSpeechSeq2Seq.from_pretrained(cohere_repo_id, dtype=dtype, local_files_only=True).to(dev).eval()
        py_worker = pyannote_worker_cls()
        try:
            for idx, clip in enumerate(manifest["clips"], 1):
                wav_p = args.bench_dir / clip["audio_rel"]
                arr, _ = sf.read(str(wav_p), dtype="float32")
                if arr.ndim > 1:
                    arr = arr.mean(axis=1)
                dur = float(clip["duration_sec"])
                t0 = time.perf_counter()
                c_inp = c_proc.apply_transcription_request(arr, language="en").to(dev, dtype=dtype)
                with torch.inference_mode():
                    c_out = c_mod.generate(**c_inp, return_alignment_logits=True)
                transcripts = c_proc.decode(c_out.sequences, skip_special_tokens=True)
                chunk_index = c_inp.get("audio_chunk_index")
                decoded_full = c_proc.decode(c_out.sequences, skip_special_tokens=True, audio_chunk_index=chunk_index)
                c_txt = (decoded_full[0] if isinstance(decoded_full, list) and decoded_full else str(decoded_full or "")).strip()
                timestamps = c_proc.align_word_timestamps(
                    transcripts, c_out.alignment_logits, c_inp["attention_mask"], language="en", audio_chunk_index=chunk_index
                )
                if dev == "mps":
                    torch.mps.synchronize()
                raw_chunks = (
                    timestamps[0].get("chunks", [])
                    if isinstance(timestamps, list) and timestamps and isinstance(timestamps[0], dict)
                    else (timestamps.get("chunks", []) if isinstance(timestamps, dict) else [])
                )
                words = []
                for c in raw_chunks:
                    wt = str(c.get("text") or "").strip()
                    if not wt:
                        continue
                    ts = c.get("timestamp")
                    if ts and len(ts) == 2 and ts[0] is not None and ts[1] is not None:
                        w0 = max(0.0, min(dur, float(ts[0])))
                        w1 = max(w0, min(dur, float(ts[1])))
                        words.append({"text": wt, "start": round(w0, 3), "end": round(w1, 3)})
                    else:
                        pe = words[-1]["end"] if words else 0.0
                        words.append({"text": wt, "start": pe, "end": round(min(dur, pe + 0.1), 3)})
                py_res = py_worker.diarize(str(wav_p), timeout_sec=120.0)
                py_segs, _ = normalize_pyannote_segments(py_res.get("segments") or [], dur)
                segs = align_words_to_diarization(words, py_segs, dur) if (words and py_segs) else (
                    [{"start": 0.0, "end": dur, "speaker": "spk1", "text": c_txt}] if c_txt else []
                )
                raw = format_segments_text(segs) if segs else ""
                dt = time.perf_counter() - t0
                preds[clip["id"]] = {"raw_text": raw, "segments": segs, "elapsed_sec": dt}
                if idx % 20 == 0 or idx == len(manifest["clips"]):
                    _log(f"[cohere+pyannote] {idx}/{len(manifest['clips'])} ({time.perf_counter()-t_all:.1f}s)")
        finally:
            py_worker.close()

    elif args.backend == "gemma":
        dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        dtype = torch.bfloat16 if dev in ("cuda", "mps") else torch.float32
        attn_impl = {"": "sdpa", "text_config": "sdpa", "vision_config": "sdpa", "audio_config": "eager"}
        m_path = Path(args.model)
        if m_path.is_dir() and (m_path / "adapter_config.json").is_file():
            proc = AutoProcessor.from_pretrained(args.base_model)
            base_m = AutoModelForMultimodalLM.from_pretrained(args.base_model, dtype=dtype, attn_implementation=attn_impl).to(dev)
            model = PeftModel.from_pretrained(base_m, str(m_path)).merge_and_unload().eval()
        else:
            try:
                proc = AutoProcessor.from_pretrained(args.base_model)
            except Exception:
                proc = AutoProcessor.from_pretrained(args.model)
            model = AutoModelForMultimodalLM.from_pretrained(args.model, dtype=dtype, attn_implementation=attn_impl).to(dev).eval()

        eos_ids = []
        if proc.tokenizer.eos_token_id is not None:
            eos_ids.append(int(proc.tokenizer.eos_token_id))
        tid = proc.tokenizer.convert_tokens_to_ids("<turn|>")
        if isinstance(tid, int) and tid >= 0 and tid not in eos_ids:
            eos_ids.append(tid)

        if args.format == "monotonic_ts":
            prompt_txt = PROMPT_MONOTONIC_TS
        elif args.format in ("interleaved", "phrase_interleaved"):
            prompt_txt = HALO_INTERLEAVED_PROMPT
        elif args.format == "sot":
            prompt_txt = HALO_SOT_PROMPT
        elif args.format == "causal_ts":
            prompt_txt = HALO_CAUSAL_TS_PROMPT
        elif args.format == "base":
            prompt_txt = BASE_GEMMA_PROMPT
        else:
            prompt_txt = HALO_TS_PROMPT

        prompt_str = proc.apply_chat_template(
            [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": prompt_txt}]}],
            tokenize=False,
            add_generation_prompt=True,
        )

        proc.tokenizer.padding_side = "left"
        eval_bs = args.batch_size if args.batch_size > 0 else (16 if dev == "cuda" else 1)

        # Pre-slice all clips & flatten non-silent chunks for duration-sorted batched inference (8-12x faster on B200!)
        clip_chunks_meta: dict[str, dict] = {}
        active_tasks: list[dict] = []
        for clip in manifest["clips"]:
            wav_p = args.bench_dir / clip["audio_rel"]
            arr, _ = sf.read(str(wav_p), dtype="float32")
            if arr.ndim > 1:
                arr = arr.mean(axis=1)
            dur = float(clip["duration_sec"])
            chunks = _build_smart_chunks(arr, sr=TARGET_SR)
            raw_slots: list[str] = [""] * len(chunks)
            seg_slots: list[tuple[float, float, list[dict]] | None] = [None] * len(chunks)
            for ci, (off_s, end_s, c_arr) in enumerate(chunks):
                c_dur = len(c_arr) / float(TARGET_SR)
                c_rms = float(np.sqrt(np.mean(np.square(c_arr, dtype=np.float32)))) if len(c_arr) else 0.0
                c_peak = float(np.max(np.abs(c_arr))) if len(c_arr) else 0.0
                if c_rms < 0.0025 and c_peak < 0.015:
                    raw_slots[ci] = "[NO_SPEECH]"
                    seg_slots[ci] = (off_s, end_s, [])
                else:
                    active_tasks.append({
                        "cid": clip["id"],
                        "ci": ci,
                        "off_s": off_s,
                        "end_s": end_s,
                        "c_arr": c_arr,
                        "c_dur": c_dur,
                        "dur": dur,
                    })
            clip_chunks_meta[clip["id"]] = {"dur": dur, "raw_slots": raw_slots, "seg_slots": seg_slots, "elapsed": 0.0}

        active_tasks.sort(key=lambda x: len(x["c_arr"]))
        _log(f"[gemma:{args.label or args.model}] running {len(active_tasks)} chunks at batch_size={eval_bs} on {dev}...")
        for s in range(0, len(active_tasks), eval_bs):
            sub = active_tasks[s : s + eval_bs]
            t0 = time.perf_counter()
            inp = proc(
                text=[prompt_str] * len(sub),
                audio=[x["c_arr"] for x in sub],
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
                truncation=False,
            )
            inp = {k: v.to(dev) if hasattr(v, "to") else v for k, v in inp.items()}
            in_len = inp["input_ids"].shape[-1]
            with torch.inference_mode():
                gen = model.generate(
                    **inp,
                    max_new_tokens=448,
                    do_sample=False,
                    repetition_penalty=args.rep_penalty,
                    eos_token_id=eos_ids or None,
                )
            if dev == "mps":
                torch.mps.synchronize()
            elif dev == "cuda":
                torch.cuda.synchronize()
            dt_per = (time.perf_counter() - t0) / float(len(sub))
            for j, item in enumerate(sub):
                c_raw = proc.decode(gen[j, in_len:], skip_special_tokens=True).strip()
                meta = clip_chunks_meta[item["cid"]]
                meta["raw_slots"][item["ci"]] = c_raw
                meta["seg_slots"][item["ci"]] = (
                    item["off_s"],
                    item["end_s"],
                    parse_gemma_output(c_raw, item["c_dur"], item["off_s"], item["dur"]),
                )
                meta["elapsed"] += dt_per
            done_n = min(len(active_tasks), s + eval_bs)
            if done_n == len(active_tasks) or (s // eval_bs + 1) % 3 == 0:
                _log(f"[gemma:{args.label or args.model}] {done_n}/{len(active_tasks)} chunks ({time.perf_counter()-t_all:.1f}s)")

        for clip in manifest["clips"]:
            meta = clip_chunks_meta[clip["id"]]
            c_res = [x for x in meta["seg_slots"] if x is not None]
            segs = _stitch_chunks(c_res, meta["dur"])
            raw = meta["raw_slots"][0] if len(meta["raw_slots"]) == 1 else "\n".join(meta["raw_slots"])
            preds[clip["id"]] = {"raw_text": raw, "segments": segs, "elapsed_sec": meta["elapsed"]}

    report = score_predictions(manifest, preds)
    report["meta"] = {
        "label": args.label or f"{args.backend}:{args.model}",
        "backend": args.backend,
        "model": args.model,
        "format": args.format,
        "whisper_normalizer": _WHISPER_NORM is not None,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _log("\n=== REALWORLD-BENCH-100 SUMMARY ===")
    _log(json.dumps(report["overall"], indent=2))
    _log("\n=== BY BUCKET ===")
    for bk, bv in report["by_bucket"].items():
        _log(
            f"  {bk:26s} | AgnWER={bv['whisper_agnostic_wer_pct']} cpWER={bv['whisper_cpwer_pct']} "
            f"DER={bv['der_pct']} FarRec={bv['quiet_far_spk_recall_pct']} Cnt={bv['exact_spk_cnt_acc_pct']}% "
            f"Halluc={bv['hallucination_rate_pct']}% TC/P={bv['truecase_punct_pct']}%"
        )


if __name__ == "__main__":
    main()
