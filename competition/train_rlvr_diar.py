"""Verifiable-Reward RL (MCAR v4 + High-GPU-Utilization Dr.GRPO) for joint overlapping speaker diarisation and STT.

High-utilization upgrades in v4:
- Eliminates all 5 GPU utilization bottlenecks on 80-96 GB H100/Blackwell:
  1. Async CPU prefetch thread (ThreadPoolExecutor + dedicated processor) overlaps WAV decode, online intra-speaker
     tone-shift augmentation (--tone-aug-prob), and pad_to_multiple_of=8 feature extraction with GPU execution.
  2. Multi-core ProcessPoolExecutor (--score-workers, created pre-CUDA) parallelizes MCAR v4 reward scoring.
  3. Vectorized PyTorch EOS/pad completion mask + zero per-step torch.cuda.empty_cache() stalls.
  4. Active-group filtering & trailing-pad trimming drop zero-variance clips BEFORE ref/old logprobs & PPO backward.
  5. Automatic OOM self-healing across generate(), ref/old logprobs, and PPO micro-batching (auto-enables grad_ckpt
     and halves micro-batch / logprob chunk cleanly without crashing).
- Auto-disables gradient checkpointing on >=70 GB GPUs unless --grad-ckpt is explicitly passed.
- MCAR v4 reward jointly optimizes cpWER, tcpWER, speaker-agnostic WER, speaker-attribution gap, word recall, DER,
  and anti-phantom-split speaker count accuracy, with multi-turn k=1 single-speaker anti-split curriculum (14%).
"""

import argparse
import contextlib
import gc
import json
import math
import multiprocessing
import random
import re
import shutil
import sys
import time
import weakref
from collections import Counter, defaultdict
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import concatenate_datasets, load_dataset
from huggingface_hub import HfApi, hf_hub_download
from peft import LoraConfig, PeftModel, get_peft_model
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.utils.checkpoint import checkpoint as _torch_ckpt
from transformers import AutoModelForMultimodalLM, AutoProcessor, LogitsProcessor, LogitsProcessorList

from competition.build_diar_dataset import BASE_PROMPT
from competition.dynamic_mixer import build_solo_index, synthesize_dynamic_rlvr_clip
from competition.eval_diarization_stt import (
    LINE_RE,
    _is_peft_adapter,
    decode_wav_bytes,
    normalize_text,
    parse_predicted_segments,
    score_clip,
    word_edit_distance,
)
from competition.tone_augment import TARGET_SR, augment_clip_intra_speaker_turns

MARKUP_LEAK_RE = re.compile(r"\b(filllaugh|fill|laugh|unknown|inaudible|pname|st|ba)\b", re.IGNORECASE)
PURE_BC = frozenset(
    {
        "yeah",
        "yep",
        "yes",
        "um",
        "uh",
        "mm",
        "mmm",
        "hmm",
        "mm hmm",
        "okay",
        "ok",
        "oh",
        "oh yeah",
        "ba",
        "mhm",
        "uh huh",
    }
)


def edit_ops_and_burst(ref_words: list[str], hyp_words: list[str]) -> tuple[int, int, int, int]:
    """Return (longest_error_burst, substitutions, deletions, insertions) via optimal edit-distance DP."""
    n, m = len(ref_words), len(hyp_words)
    if m == 0:
        return 0, 0, n, 0
    if n == 0:
        return m, 0, 0, m
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        rw = ref_words[i - 1]
        row = dp[i]
        prev = dp[i - 1]
        for j in range(1, m + 1):
            cost = 0 if rw == hyp_words[j - 1] else 1
            row[j] = min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + cost)
    i, j = n, m
    cur = 0
    best = 0
    subs = dels = ins = 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref_words[i - 1] == hyp_words[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            cur = 0
            i -= 1
            j -= 1
        elif j > 0 and dp[i][j] == dp[i][j - 1] + 1:
            cur += 1
            best = max(best, cur)
            ins += 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            cur += 1
            best = max(best, cur)
            subs += 1
            i -= 1
            j -= 1
        else:
            cur = 0
            dels += 1
            i -= 1
    return best, subs, dels, ins


def longest_error_burst(ref_words: list[str], hyp_words: list[str]) -> int:
    return edit_ops_and_burst(ref_words, hyp_words)[0]


def compute_mcar_reward(
    pred_text: str,
    meta: dict,
    fa_penalty: float = 0.0,
    conf_penalty: float = 0.0,
    smooth_der: bool = False,
    clean_mwer_weight: float = 0.0,
    anti_hallucination: bool = False,
) -> tuple[float, dict]:
    """MCAR v4/v5 verifiable reward with optional anti-hallucination (ins/sub penalty, no recall bias) & silence refusal."""
    dur = float(meta["duration_sec"])
    ref_segs = meta.get("segments") or []
    hyp_segs = parse_predicted_segments(pred_text, dur)
    hyp_all_words = " ".join(x["text"] for x in sorted(hyp_segs, key=lambda u: u["start"])).split()

    # Pure-silence / non-speech negative clip: strongly reward clean silence refusal, heavily punish hallucination.
    if len(ref_segs) == 0:
        raw_clean = re.sub(r"\[?\s*no[_\s-]*speech\s*\]?", "", (pred_text or ""), flags=re.IGNORECASE).strip()
        n_halluc = len(hyp_all_words) if hyp_all_words else len(normalize_text(raw_clean).split())
        rew = 1.80 if n_halluc == 0 else (-1.50 - 0.12 * min(15, n_halluc))
        return float(rew), {
            "cp_wer": 0.0 if n_halluc == 0 else 1.0,
            "tcp_wer": 0.0 if n_halluc == 0 else 1.0,
            "agnostic_wer": 0.0 if n_halluc == 0 else 1.0,
            "spk_attr_gap": 0.0,
            "word_recall": 1.0,
            "der": 0.0 if n_halluc == 0 else 1.0,
            "der_miss": 0.0,
            "der_fa": 0.0 if n_halluc == 0 else 1.0,
            "der_conf": 0.0,
            "count_exact": 1.0 if n_halluc == 0 else 0.0,
            "max_burst": n_halluc,
            "leak_hits": 0,
            "excess_pbc": 0,
            "bc_rep_hits": 0,
            "ts_overshoot": 0,
            "r_mwer": 0.0,
            "reward": rew,
        }

    sc = score_clip(ref_segs, hyp_segs, dur)

    cp_wer = sc["cp_edits"] / max(1.0, float(sc["ref_words"]))
    tcp_wer = sc["tcp_edits"] / max(1.0, float(sc["ref_words"]))
    der_den = max(1.0, float(sc["der_den"]))
    der = sc["der_num"] / der_den
    der_miss = float(sc.get("der_miss", 0.0)) / der_den
    der_fa = float(sc.get("der_fa", 0.0)) / der_den
    der_conf = float(sc.get("der_conf", 0.0)) / der_den
    cnt_exact = float(sc["count_exact"])

    ref_all_words = " ".join(x["text"] for x in sorted(ref_segs, key=lambda u: u["start"])).split()
    agnostic_wer = word_edit_distance(ref_all_words, hyp_all_words) / max(1.0, float(len(ref_all_words)))
    spk_attr_gap = max(0.0, cp_wer - agnostic_wer)
    word_recall = len(hyp_all_words) / max(1.0, float(len(ref_all_words)))
    # In anti-hallucination mode, NEVER force the model to guess words it cannot hear.
    r_recall = 0.0 if anti_hallucination else -0.18 * max(0.0, 0.85 - word_recall)

    ref_by_spk: dict[str, list[dict]] = defaultdict(list)
    hyp_by_spk: dict[str, list[dict]] = defaultdict(list)
    for s in ref_segs:
        ref_by_spk[s["speaker"]].append(s)
    for s in hyp_segs:
        hyp_by_spk[s["speaker"]].append(s)
    ref_spks = sorted(ref_by_spk.keys())
    hyp_spks = sorted(hyp_by_spk.keys())
    dim = max(len(ref_spks), len(hyp_spks), 1)
    cost = np.zeros((dim, dim), dtype=np.float64)
    rw_map = {s: " ".join(x["text"] for x in sorted(ref_by_spk[s], key=lambda u: u["start"])).split() for s in ref_spks}
    hw_map = {s: " ".join(x["text"] for x in sorted(hyp_by_spk[s], key=lambda u: u["start"])).split() for s in hyp_spks}
    for i in range(dim):
        rw = rw_map[ref_spks[i]] if i < len(ref_spks) else []
        for j in range(dim):
            hw = hw_map[hyp_spks[j]] if j < len(hyp_spks) else []
            cost[i, j] = word_edit_distance(rw, hw)
    r_ind, c_ind = linear_sum_assignment(cost)

    max_burst = 0
    total_subs = 0
    total_ins = 0
    time_scores = []
    for ri, ci in zip(r_ind, c_ind, strict=True):
        rw = rw_map[ref_spks[ri]] if ri < len(ref_spks) else []
        hw = hw_map[hyp_spks[ci]] if ci < len(hyp_spks) else []
        b_len, s_cnt, _d_cnt, i_cnt = edit_ops_and_burst(rw, hw)
        max_burst = max(max_burst, b_len)
        total_subs += s_cnt
        total_ins += i_cnt
        if ri < len(ref_spks) and ci < len(hyp_spks):
            r_list = ref_by_spk[ref_spks[ri]]
            h_list = hyp_by_spk[hyp_spks[ci]]
            for hs in h_list:
                best_te = min(abs(hs["start"] - rs["start"]) + abs(hs["end"] - rs["end"]) for rs in r_list)
                time_scores.append(math.exp(-max(0.0, best_te - 0.3)))

    lines = [ln.strip() for ln in (pred_text or "").splitlines() if ln.strip()]
    bad_time_order = 0
    ts_overshoot = 0
    if lines:
        norm_lines = [
            re.sub(r"\s+", " ", re.sub(r"^\s*\[[^\]]+\]\s*", "", ln.lower())).strip()
            for ln in lines
        ]
        dup_ratio = 1.0 - (len(set(norm_lines)) / len(norm_lines))
        fmt_matches = 0
        for ln in lines:
            m = LINE_RE.match(ln)
            if m:
                fmt_matches += 1
                if m.group(1) is not None and m.group(2) is not None:
                    t_s, t_e = float(m.group(1)), float(m.group(2))
                    if t_s >= t_e:
                        bad_time_order += 1
                    if t_e > dur + 0.35:
                        ts_overshoot += 1
        fmt_ratio = fmt_matches / len(lines)
    else:
        dup_ratio = 1.0
        fmt_ratio = 0.0

    # Only penalize SPURIOUS markup leaks not present in this clip's ground-truth segments.
    ref_full_text = " ".join(s["text"] for s in ref_segs)
    ref_leaks = len(MARKUP_LEAK_RE.findall(ref_full_text))
    hyp_leaks = len(MARKUP_LEAK_RE.findall(pred_text or ""))
    spurious_leaks = max(0, hyp_leaks - ref_leaks)

    # GT-relative pure-backchannel spam & over-segmentation penalty.
    ref_pbc = sum(1 for s in ref_segs if normalize_text(s["text"]) in PURE_BC)
    hyp_pbc = sum(1 for s in hyp_segs if normalize_text(s["text"]) in PURE_BC)
    excess_pbc = max(0, hyp_pbc - ref_pbc)

    bc_rep_hits = 0
    last_bc: dict[str, tuple[str, float]] = {}
    for s in hyp_segs:
        spk = s["speaker"]
        nt = normalize_text(s["text"])
        if nt in PURE_BC:
            prev = last_bc.get(spk)
            if prev is not None and prev[0] == nt and (float(s["start"]) - prev[1]) <= 1.5:
                bc_rep_hits += 1
            last_bc[spk] = (nt, float(s["end"]))
        else:
            last_bc.pop(spk, None)

    excess_turn_ratio = max(0.0, (len(hyp_segs) / max(1.0, float(len(ref_segs)))) - 1.25)
    pbc_w = 0.16 if anti_hallucination else 0.06
    r_bc_seg = (
        -pbc_w * min(6, excess_pbc)
        - 0.10 * min(4, bc_rep_hits)
        - 0.18 * min(1.0, excess_turn_ratio)
    )

    over_cnt = max(0, len(hyp_spks) - len(ref_spks))
    under_cnt = max(0, len(ref_spks) - len(hyp_spks))

    r_sem = (
        0.70 * math.exp(-1.2 * cp_wer)
        + 0.25 * math.exp(-1.2 * tcp_wer)
        + 0.35 * math.exp(-1.5 * agnostic_wer)
        - 0.30 * min(1.0, spk_attr_gap)
    )
    if smooth_der:
        r_der = 0.95 * math.exp(-1.45 * der)
        r_fa = -float(fa_penalty) * min(2.0, der_fa) if fa_penalty > 0.0 else 0.0
    else:
        r_der = 0.65 * max(0.0, 1.0 - der)
        r_fa = -float(fa_penalty) * min(1.0, der_fa) if fa_penalty > 0.0 else 0.0
    r_conf = -float(conf_penalty) * min(1.5, der_conf) if conf_penalty > 0.0 else 0.0
    r_mwer = float(clean_mwer_weight) * math.exp(-16.0 * cp_wer) if (clean_mwer_weight > 0.0 and len(ref_spks) == 1) else 0.0
    r_onset_overshoot = 0.0
    if smooth_der:
        if ts_overshoot > 0:
            r_onset_overshoot -= 0.12 * min(3, ts_overshoot)
        if ref_segs and hyp_segs:
            min_ref_start = min(float(s["start"]) for s in ref_segs)
            min_hyp_start = min(float(s["start"]) for s in hyp_segs)
            if min_ref_start >= 1.2 and min_hyp_start < min_ref_start - 0.8:
                r_onset_overshoot -= 0.22
    r_time = 0.25 * (float(np.mean(time_scores)) if time_scores else 0.0)
    r_cnt = 0.36 * cnt_exact - 0.30 * min(4.0, float(over_cnt)) - 0.16 * min(4.0, float(under_cnt))
    r_burst = -0.06 * max(0, max_burst - 2)
    leak_w = 0.60 if anti_hallucination else 0.18
    r_logic = -0.45 * dup_ratio - 0.15 * min(3, bad_time_order) - leak_w * min(4, spurious_leaks) + 0.10 * fmt_ratio
    r_halluc = 0.0
    if anti_hallucination:
        ref_n_w = max(1.0, float(sc["ref_words"]))
        ins_rate = total_ins / ref_n_w
        sub_rate = total_subs / ref_n_w
        r_halluc = -0.35 * min(1.0, ins_rate) - 0.25 * min(1.0, sub_rate)
        # Crush phantom <spk2> backchannel hallucinations on genuine 1-speaker speech (e.g., talk18.wav).
        if len(ref_spks) == 1 and over_cnt > 0:
            r_halluc -= 0.35 * min(3.0, float(over_cnt))
    reward = (
        r_sem
        + r_der
        + r_fa
        + r_conf
        + r_mwer
        + r_onset_overshoot
        + r_time
        + r_cnt
        + r_burst
        + r_logic
        + r_bc_seg
        + r_recall
        + r_halluc
    )
    return float(reward), {
        "cp_wer": cp_wer,
        "tcp_wer": tcp_wer,
        "agnostic_wer": agnostic_wer,
        "spk_attr_gap": spk_attr_gap,
        "word_recall": word_recall,
        "der": der,
        "der_miss": der_miss,
        "der_fa": der_fa,
        "der_conf": der_conf,
        "count_exact": cnt_exact,
        "max_burst": max_burst,
        "leak_hits": spurious_leaks,
        "excess_pbc": excess_pbc,
        "bc_rep_hits": bc_rep_hits,
        "ts_overshoot": ts_overshoot,
        "r_mwer": r_mwer,
        "reward": reward,
    }


def _score_rollout_worker(item: tuple) -> tuple[float, dict]:
    """Top-level picklable worker for multi-core ProcessPoolExecutor rollout scoring."""
    if len(item) >= 7:
        return compute_mcar_reward(
            item[0],
            item[1],
            fa_penalty=float(item[2]),
            conf_penalty=float(item[3]),
            smooth_der=bool(item[4]),
            clean_mwer_weight=float(item[5]),
            anti_hallucination=bool(item[6]),
        )
    if len(item) >= 6:
        return compute_mcar_reward(
            item[0],
            item[1],
            fa_penalty=float(item[2]),
            conf_penalty=float(item[3]),
            smooth_der=bool(item[4]),
            clean_mwer_weight=float(item[5]),
        )
    if len(item) >= 5:
        return compute_mcar_reward(
            item[0],
            item[1],
            fa_penalty=float(item[2]),
            conf_penalty=float(item[3]),
            smooth_der=bool(item[4]),
        )
    if len(item) >= 3:
        return compute_mcar_reward(item[0], item[1], fa_penalty=float(item[2]))
    return compute_mcar_reward(item[0], item[1])


def score_rollouts_parallel(
    items: list[tuple],
    pool: ProcessPoolExecutor | None = None,
    max_workers: int = 1,
) -> list[tuple[float, dict]]:
    """Score rollout (pred_text, meta) pairs across CPU cores with optional persistent pool."""
    if not items:
        return []
    if pool is not None:
        chunk = max(1, len(items) // max(1, max_workers * 2))
        return list(pool.map(_score_rollout_worker, items, chunksize=chunk))
    if max_workers > 1 and len(items) >= 4:
        methods = multiprocessing.get_all_start_methods()
        method = "spawn" if (torch.cuda.is_initialized() or "fork" not in methods) else "fork"
        ctx = multiprocessing.get_context(method)
        chunk = max(1, len(items) // max(1, max_workers * 2))
        with ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) as tmp_pool:
            return list(tmp_pool.map(_score_rollout_worker, items, chunksize=chunk))
    return [_score_rollout_worker(it) for it in items]


def build_completion_mask(comp_ids: torch.Tensor, eos_ids: list[int], pad_id: int) -> torch.Tensor:
    """Vectorized EOS+pad completion mask: 1.0 up to and including first EOS (unless pad_id), 0.0 after."""
    if comp_ids.numel() == 0:
        return torch.ones_like(comp_ids, dtype=torch.float32)
    if eos_ids:
        eos_t = torch.tensor(eos_ids, dtype=comp_ids.dtype, device=comp_ids.device)
        is_eos = torch.isin(comp_ids, eos_t).to(torch.int32)
        after_first_eos = (is_eos.cumsum(dim=1) - is_eos) > 0
    else:
        after_first_eos = torch.zeros_like(comp_ids, dtype=torch.bool)
    return ((~after_first_eos) & (comp_ids != pad_id)).to(torch.float32)


def format_step_log(
    *,
    step: int,
    total_steps: int,
    clips_seen: int,
    rew: float,
    cp_wer: float,
    der: float,
    g_wer: float | None,
    g_der: float | None,
    cnt: float,
    burst: float,
    kl: float,
    lr: float,
    vram_gb: float,
    elapsed_sec: float,
    agnostic_wer: float,
    spk_attr_gap: float,
    clips_per_sec: float,
    gen_s: float,
    ppo_s: float,
) -> str:
    """Format stdout log line preserving exact MODAL_RLVR_STEP_RE prefix with appended v4 telemetry."""
    g_str = f" gWER={g_wer * 100:.1f}% gDER={g_der * 100:.1f}%" if (g_wer is not None and g_der is not None) else ""
    return (
        f"[step {step}/{total_steps} ({clips_seen} clips)] rew={rew:.3f} "
        f"cpWER={cp_wer * 100:.1f}% DER={der * 100:.1f}%{g_str} "
        f"cnt={cnt * 100:.1f}% burst={burst:.1f} "
        f"kl={kl:.4f} lr={lr:.2e} vram={vram_gb:.1f}GB ({elapsed_sec}s) "
        f"aWER={agnostic_wer * 100:.1f}% gap={spk_attr_gap * 100:.1f}% "
        f"spd={clips_per_sec:.2f}c/s [g={gen_s:.1f}s p={ppo_s:.1f}s]"
    )


def _extract_assistant_text(row_messages) -> str:
    """Extract assistant transcript text from a dataset row's messages field."""
    msgs = json.loads(row_messages) if isinstance(row_messages, str) else row_messages
    if not isinstance(msgs, list):
        return ""
    parts: list[str] = []
    for msg in msgs:
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        content = msg.get("content", "")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
    return "\n".join(parts)


def collect_ple_active_ids(
    tokenizer,
    ds,
    vocab_size: int,
    ple_vocab_size: int = 2048,
    pad_id: int | None = None,
    audio_indices: list[int] | None = None,
) -> list[int]:
    """Collect active PLE token IDs: audio pad anchor, speaker/timestamp symbols, and top transcript tokens."""
    mandatory: set[int] = set()

    def _add_valid(tid) -> None:
        if isinstance(tid, int) and 0 <= tid < vocab_size:
            mandatory.add(tid)

    # Audio placeholder PLE anchor (modeling_gemma4.py maps multimodal soft tokens to pad_token_id for PLE lookup).
    _add_valid(pad_id)
    _add_valid(getattr(tokenizer, "pad_token_id", None))

    # Speaker tags, timestamp delimiters, newlines, and digits 0..9 + 00..99.
    symbol_strings: list[str] = [
        *[f"<spk{i}>" for i in range(1, 9)],
        *[f" <spk{i}>" for i in range(1, 9)],
        "[",
        "]",
        "-",
        ".",
        "\n",
        *[str(d) for d in range(10)],
        *[f"{d:02d}" for d in range(100)],
    ]
    unk_id = getattr(tokenizer, "unk_token_id", None)
    for sym in symbol_strings:
        for tid in tokenizer.encode(sym, add_special_tokens=False):
            _add_valid(int(tid))
        if hasattr(tokenizer, "convert_tokens_to_ids"):
            cid = tokenizer.convert_tokens_to_ids(sym)
            if isinstance(cid, int) and cid != unk_id:
                _add_valid(cid)

    # Top ple_vocab_size most frequent transcript token IDs from the loaded training dataset.
    freq: Counter[int] = Counter()
    if ple_vocab_size > 0 and ds is not None and len(ds) > 0:
        unique_indices = sorted(set(audio_indices)) if audio_indices is not None else list(range(len(ds)))
        texts: list[str] = []
        if hasattr(ds, "column_names") and "messages" in ds.column_names:
            msg_col = ds["messages"]
            for idx in unique_indices:
                txt = _extract_assistant_text(msg_col[idx])
                if txt:
                    texts.append(txt)
        else:
            for idx in unique_indices:
                row = ds[idx]
                txt = _extract_assistant_text(row.get("messages")) if isinstance(row, dict) else ""
                if not txt and isinstance(row, dict) and "meta" in row:
                    meta = json.loads(row["meta"]) if isinstance(row["meta"], str) else row["meta"]
                    segs = meta.get("segments", []) if isinstance(meta, dict) else []
                    txt = " ".join(str(s.get("text", "")) for s in segs)
                if txt:
                    texts.append(txt)

        batch_sz = 512
        for start in range(0, len(texts), batch_sz):
            batch_texts = texts[start : start + batch_sz]
            if callable(tokenizer):
                id_lists = tokenizer(batch_texts, add_special_tokens=False)["input_ids"]
            else:
                id_lists = [tokenizer.encode(t, add_special_tokens=False) for t in batch_texts]
            for ids in id_lists:
                for tid in ids:
                    tid_int = int(tid)
                    if 0 <= tid_int < vocab_size:
                        freq[tid_int] += 1

    active: set[int] = set(mandatory)
    for tid, _cnt in freq.most_common(max(0, int(ple_vocab_size))):
        active.add(tid)
    return sorted(active)


class MaskedPLEAdapter(nn.Module):
    """Active-vocab masked low-rank adapter wrapping embed_tokens_per_layer with lossless base merge."""

    def __init__(
        self,
        base_emb: nn.Module,
        active_ids: list[int] | torch.Tensor,
        r: int,
        ple_scale: float = 1.0,
        parent_module: nn.Module | None = None,
        attr_name: str = "embed_tokens_per_layer",
    ) -> None:
        super().__init__()
        if r <= 0:
            raise ValueError(f"MaskedPLEAdapter requires r > 0, got {r}")
        if not hasattr(base_emb, "weight") or base_emb.weight.ndim != 2:
            raise ValueError("base_emb must expose a 2D weight tensor")

        self.base_emb = base_emb
        for param in self.base_emb.parameters():
            param.requires_grad_(False)

        vocab_size, emb_dim = int(base_emb.weight.shape[0]), int(base_emb.weight.shape[1])
        device = base_emb.weight.device

        raw_ids = active_ids.detach().cpu().tolist() if isinstance(active_ids, torch.Tensor) else list(active_ids)
        clean_ids = sorted({int(tid) for tid in raw_ids if 0 <= int(tid) < vocab_size})
        if not clean_ids:
            raise ValueError(f"MaskedPLEAdapter requires >= 1 valid active token ID in [0, {vocab_size})")

        self.r = int(r)
        self.ple_scale = float(ple_scale)
        self._disabled = False
        self._merged = False
        self._attr_name = attr_name
        self._parent_ref: weakref.ref[nn.Module] | None = (
            weakref.ref(parent_module) if parent_module is not None else None
        )

        active_t = torch.tensor(clean_ids, dtype=torch.long, device=device)
        id_to_slot = torch.full((vocab_size,), -1, dtype=torch.long, device=device)
        id_to_slot[active_t] = torch.arange(len(clean_ids), dtype=torch.long, device=device)
        self.register_buffer("active_ids", active_t)
        self.register_buffer("id_to_slot", id_to_slot)

        self.ple_A = nn.Parameter(torch.empty((len(clean_ids), self.r), dtype=torch.float32, device=device))
        self.ple_B = nn.Parameter(torch.zeros((emb_dim, self.r), dtype=torch.float32, device=device))
        nn.init.normal_(self.ple_A, mean=0.0, std=0.02)

    @property
    def weight(self) -> torch.Tensor:
        return self.base_emb.weight

    @property
    def num_embeddings(self) -> int:
        return int(self.base_emb.weight.shape[0])

    @property
    def embedding_dim(self) -> int:
        return int(self.base_emb.weight.shape[1])

    @property
    def padding_idx(self) -> int | None:
        return getattr(self.base_emb, "padding_idx", None)

    @property
    def embed_scale(self):
        if hasattr(self.base_emb, "embed_scale"):
            return self.base_emb.embed_scale
        raise AttributeError(f"{type(self.base_emb).__name__!r} object has no attribute 'embed_scale'")

    @property
    def scalar_embed_scale(self):
        if hasattr(self.base_emb, "scalar_embed_scale"):
            return self.base_emb.scalar_embed_scale
        raise AttributeError(f"{type(self.base_emb).__name__!r} object has no attribute 'scalar_embed_scale'")

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [self.ple_A, self.ple_B]

    @contextlib.contextmanager
    def disabled(self):
        """Temporarily bypass the PLE low-rank delta so forward returns exact frozen base_emb output."""
        prev = self._disabled
        self._disabled = True
        try:
            yield
        finally:
            self._disabled = prev

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        out = self.base_emb(input_ids)
        if self._disabled or self._merged or input_ids.numel() == 0:
            return out
        slots = self.id_to_slot[input_ids.long()]
        mask = slots >= 0
        if not input_ids.is_cuda and not mask.any():
            return out
        safe_slots = slots.clamp(min=0)
        mask_f = mask.unsqueeze(-1)
        a_emb = F.embedding(safe_slots, self.ple_A) * mask_f.to(self.ple_A.dtype)
        delta = (a_emb @ self.ple_B.T) * self.ple_scale
        delta = delta * mask_f.to(delta.dtype)
        return torch.where(mask_f, out + delta.to(out.dtype), out)

    @torch.no_grad()
    def merge_into_base(
        self,
        parent_module: nn.Module | None = None,
        attr_name: str | None = None,
    ) -> nn.Module:
        """Fold (ple_A @ ple_B.T) * ple_scale / embed_scale into base_emb.weight and unwrap back to base_emb."""
        if not self._merged:
            embed_scale = float(getattr(self.base_emb, "embed_scale", 1.0))
            if embed_scale == 0.0:
                raise ValueError("Cannot merge MaskedPLEAdapter when embed_scale == 0.0")
            delta = (self.ple_A.detach().float() @ self.ple_B.detach().float().T) * (self.ple_scale / embed_scale)
            active_idx = self.active_ids.to(self.base_emb.weight.device)
            base_rows = self.base_emb.weight.data.index_select(0, active_idx).float()
            updated = (base_rows + delta.to(device=base_rows.device, dtype=torch.float32)).to(
                self.base_emb.weight.dtype
            )
            self.base_emb.weight.data.index_copy_(0, active_idx, updated)
            self._merged = True

        target_parent = parent_module
        if target_parent is None and self._parent_ref is not None:
            target_parent = self._parent_ref()
        target_attr = attr_name or self._attr_name
        if target_parent is not None:
            setattr(target_parent, target_attr, self.base_emb)
        return self.base_emb

    def checkpoint_state(self) -> dict:
        return {
            "active_ids": self.active_ids.detach().cpu().tolist(),
            "r": self.r,
            "ple_scale": self.ple_scale,
            "ple_A": self.ple_A.detach().cpu(),
            "ple_B": self.ple_B.detach().cpu(),
        }

    def load_checkpoint_state(self, state: dict) -> None:
        saved_ids = [int(x) for x in state["active_ids"]]
        cur_ids = self.active_ids.detach().cpu().tolist()
        if saved_ids != cur_ids:
            raise ValueError(f"PLE active_ids mismatch on restore: len {len(saved_ids)} vs {len(cur_ids)}")
        with torch.no_grad():
            self.ple_A.copy_(state["ple_A"].to(device=self.ple_A.device, dtype=self.ple_A.dtype))
            self.ple_B.copy_(state["ple_B"].to(device=self.ple_B.device, dtype=self.ple_B.dtype))


def find_ple_embedding_parent(model: nn.Module) -> tuple[nn.Module, str]:
    """Locate the parent module owning the registered `embed_tokens_per_layer` submodule."""
    for _name, mod in model.named_modules():
        sub = mod._modules.get("embed_tokens_per_layer")
        if sub is not None and (
            isinstance(sub, (nn.Embedding, MaskedPLEAdapter))
            or (hasattr(sub, "weight") and isinstance(sub.weight, torch.Tensor) and sub.weight.ndim == 2)
        ):
            return mod, "embed_tokens_per_layer"
    raise RuntimeError("Could not locate registered `embed_tokens_per_layer` submodule on model")


def attach_ple_adapter(
    model: nn.Module,
    active_ids: list[int] | torch.Tensor,
    r: int,
    ple_scale: float = 1.0,
) -> MaskedPLEAdapter:
    """Wrap `embed_tokens_per_layer` in-place with a MaskedPLEAdapter and return it."""
    parent, attr = find_ple_embedding_parent(model)
    base_emb = getattr(parent, attr)
    if isinstance(base_emb, MaskedPLEAdapter):
        raise RuntimeError("embed_tokens_per_layer is already wrapped by MaskedPLEAdapter")
    adapter = MaskedPLEAdapter(
        base_emb=base_emb,
        active_ids=active_ids,
        r=r,
        ple_scale=ple_scale,
        parent_module=parent,
        attr_name=attr,
    )
    setattr(parent, attr, adapter)
    return adapter


def _rlvr_lora_targets(base_model, freeze_audio_tower: bool, freeze_audio_layer_max: int = -1) -> str | list[str]:
    if not freeze_audio_tower and freeze_audio_layer_max < 0:
        return "all-linear"
    targets = []
    for n, m in base_model.named_modules():
        if not isinstance(m, nn.Linear):
            continue
        if "vision_tower" in n or "embed_vision" in n or "lm_head" in n:
            continue
        if "audio_tower" in n:
            if freeze_audio_tower:
                continue
            if "subsample" in n:
                continue
            m_l = re.search(r"layers\.(\d+)\.", n)
            if m_l is not None and int(m_l.group(1)) <= int(freeze_audio_layer_max):
                continue
        targets.append(n)
    if freeze_audio_tower:
        sys.stdout.write(f"RLVR_FROZEN_AUDIO_TOWER target_linear_modules={len(targets)} (audio_tower=0.0% drift)\n")
    else:
        sys.stdout.write(
            f"RLVR_SEAM_HEAL_AUDIO target_linear_modules={len(targets)} "
            f"(audio layers 0..{freeze_audio_layer_max}+subsample=0.0% drift; upper layers trainable!)\n"
        )
    sys.stdout.flush()
    return targets


def load_base_with_sft_and_rl_lora(
    base_model: str,
    sft_adapter: str | None,
    lora_r: int,
    lora_alpha: int,
    resume_adapter_dir: Path | None = None,
    freeze_audio_tower: bool = False,
    freeze_audio_layer_max: int = -1,
    restore_audio_layers_from: str = "",
    restore_audio_layer_max: int = 5,
    restore_audio_alpha: float = 1.0,
):
    if torch.cuda.is_available():
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
    attn_impl = {"": "sdpa", "text_config": "sdpa", "vision_config": "sdpa", "audio_config": "eager"}

    is_adapter = False
    if sft_adapter:
        local_p = Path(sft_adapter)
        if local_p.exists():
            is_adapter = (local_p / "adapter_config.json").is_file()
        else:
            is_adapter = _is_peft_adapter(sft_adapter)
            if not is_adapter:
                try:
                    hf_hub_download(repo_id=sft_adapter, filename="adapter_config.json", repo_type="model")
                    is_adapter = True
                except Exception:
                    is_adapter = False

    if sft_adapter and not is_adapter:
        sys.stdout.write(f"LOAD_MERGED_SFT_BASE model={sft_adapter}\n")
        sys.stdout.flush()
        model = AutoModelForMultimodalLM.from_pretrained(
            sft_adapter,
            dtype=torch.bfloat16,
            device_map="cuda",
            attn_implementation=attn_impl,
        )
        if hasattr(model, "peft_config"):
            sys.stdout.write("DETECTED_AUTO_PEFT_UNMERGED -> merging before RL LoRA!\n")
            sys.stdout.flush()
            model = model.merge_and_unload()
    else:
        model = AutoModelForMultimodalLM.from_pretrained(
            base_model,
            dtype=torch.bfloat16,
            device_map="cuda",
            attn_implementation=attn_impl,
        )
        if sft_adapter:
            sys.stdout.write(f"MERGE_SFT_ADAPTER adapter={sft_adapter}\n")
            sys.stdout.flush()
            model = PeftModel.from_pretrained(model, sft_adapter).merge_and_unload()

    assert not hasattr(model, "peft_config"), "Base SFT model still carries unmerged peft_config!"

    if restore_audio_layers_from and restore_audio_alpha > 0.0:
        sys.stdout.write(
            f"RLVR_RESTORE_AUDIO_LAYERS src={restore_audio_layers_from} "
            f"max_layer={restore_audio_layer_max} alpha={restore_audio_alpha:.2f}\n"
        )
        sys.stdout.flush()
        ref_m = AutoModelForMultimodalLM.from_pretrained(
            restore_audio_layers_from,
            dtype=torch.bfloat16,
            device_map="cpu",
        )
        dst_at = getattr(getattr(model, "model", model), "audio_tower", None)
        src_at = getattr(getattr(ref_m, "model", ref_m), "audio_tower", None)
        assert dst_at is not None and src_at is not None, "Missing audio_tower for selective layer restoration!"
        src_sd = src_at.state_dict()
        n_restored = 0
        a_w = float(restore_audio_alpha)
        with torch.no_grad():
            for k, dst_p in dst_at.named_parameters():
                if k not in src_sd:
                    continue
                is_sub = "subsample" in k
                m_l = re.search(r"layers\.(\d+)\.", k)
                is_low_layer = m_l is not None and int(m_l.group(1)) <= int(restore_audio_layer_max)
                if is_sub or is_low_layer:
                    src_t = src_sd[k].to(device=dst_p.device, dtype=torch.float32)
                    if a_w >= 0.9999:
                        dst_p.copy_(src_t.to(dtype=dst_p.dtype))
                    else:
                        blended = (1.0 - a_w) * dst_p.float() + a_w * src_t
                        dst_p.copy_(blended.to(dtype=dst_p.dtype))
                    n_restored += 1
        del ref_m, src_sd
        gc.collect()
        sys.stdout.write(
            f"RLVR_RESTORE_AUDIO_LAYERS_OK restored_tensors={n_restored} "
            f"(layers 0..{restore_audio_layer_max}+subsample alpha={a_w:.2f}; upper layers kept!)\n"
        )
        sys.stdout.flush()

    if resume_adapter_dir is not None and (resume_adapter_dir / "adapter_config.json").is_file():
        sys.stdout.write(f"HOT_RESUME_RL_ADAPTER from={resume_adapter_dir}\n")
        sys.stdout.flush()
        model = PeftModel.from_pretrained(model, str(resume_adapter_dir), is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=0.0,
            bias="none",
            target_modules=_rlvr_lora_targets(model, freeze_audio_tower, freeze_audio_layer_max),
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)

    model.config.use_cache = True
    if freeze_audio_tower:
        _bm = model.get_base_model() if hasattr(model, "get_base_model") else model
        _at = getattr(getattr(_bm, "model", _bm), "audio_tower", None)
        if _at is not None:
            _orig_at_fwd = _at.forward

            def _nograd_audio_fwd(*f_args, **f_kwargs):
                with torch.no_grad():
                    return _orig_at_fwd(*f_args, **f_kwargs)

            _at.forward = _nograd_audio_fwd
            sys.stdout.write("RLVR_FROZEN_AUDIO_NOGRAD_HOOK attached (0 autograd overhead on 24 Conformer layers)\n")
            sys.stdout.flush()
    return model


class GreedyAnchorMixedLogitsProcessor(LogitsProcessor):
    """Vectorized mixed decoding processor: exact greedy anchor on `i % G == 0`, nucleus sampling elsewhere."""

    def __init__(
        self,
        group_size: int,
        temperature: float = 0.65,
        top_p: float = 0.95,
        anchor_repetition_penalty: float = 1.10,
        sample_repetition_penalty: float = 1.08,
        chunk_start_idx: int = 0,
        prompt_ignore_length: int | torch.Tensor | None = None,
        fast_topk_cap: int = 0,
        in_place: bool = False,
    ) -> None:
        if group_size < 1:
            raise ValueError(f"group_size must be >= 1, got {group_size}")
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        if not (0.0 < top_p <= 1.0):
            raise ValueError(f"top_p must be in (0, 1], got {top_p}")
        if anchor_repetition_penalty <= 0.0 or sample_repetition_penalty <= 0.0:
            raise ValueError("repetition penalties must be strictly positive")
        self.group_size = int(group_size)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.anchor_repetition_penalty = float(anchor_repetition_penalty)
        self.sample_repetition_penalty = float(sample_repetition_penalty)
        self.chunk_start_idx = int(chunk_start_idx)
        self.prompt_ignore_length = prompt_ignore_length
        self.fast_topk_cap = max(0, int(fast_topk_cap))
        self.in_place = bool(in_place)
        # Precompute once per generate() call instead of running .any().item() CUDA sync every decode token!
        if isinstance(prompt_ignore_length, torch.Tensor):
            self._has_tensor_ignore = bool((prompt_ignore_length > 0).any().item())
        else:
            self._has_tensor_ignore = False
        self._layout_cache: dict[
            tuple[int, int, torch.device, torch.dtype],
            tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor, torch.Tensor],
        ] = {}

    def _get_layout(
        self,
        bsz: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor, torch.Tensor]:
        key = (bsz, self.chunk_start_idx, device, dtype)
        cached = self._layout_cache.get(key)
        if cached is not None:
            return cached
        anchor_rows = [i for i in range(bsz) if (self.chunk_start_idx + i) % self.group_size == 0]
        sample_rows = [i for i in range(bsz) if (self.chunk_start_idx + i) % self.group_size != 0]
        anc_idx = torch.tensor(anchor_rows, dtype=torch.long, device=device) if anchor_rows else None
        samp_idx = torch.tensor(sample_rows, dtype=torch.long, device=device) if sample_rows else None
        anc_mask = torch.tensor(
            [(self.chunk_start_idx + i) % self.group_size == 0 for i in range(bsz)],
            dtype=torch.bool,
            device=device,
        ).unsqueeze(1)
        pen_vals = [
            self.anchor_repetition_penalty
            if (self.chunk_start_idx + i) % self.group_size == 0
            else self.sample_repetition_penalty
            for i in range(bsz)
        ]
        penalties = torch.tensor(pen_vals, dtype=dtype, device=device).unsqueeze(1)
        layout = (anc_idx, samp_idx, penalties, anc_mask)
        self._layout_cache[key] = layout
        return layout

    def __call__(self, input_ids: torch.LongTensor, scores: torch.Tensor) -> torch.Tensor:
        bsz, vocab_size = scores.shape
        if bsz == 0:
            return scores if self.in_place else scores.clone()

        anc_idx, samp_idx, penalties, anc_mask = self._get_layout(bsz, scores.device, scores.dtype)
        work = scores if self.in_place else scores.clone()

        # 1. Exact HF repetition penalty via zero-pad vectorized gather/scatter (0 per-token CUDA syncs).
        if (self.anchor_repetition_penalty != 1.0 or self.sample_repetition_penalty != 1.0) and input_ids.shape[1] > 0:
            ids = input_ids
            has_tensor_ignore = False
            ignore_mask: torch.Tensor | None = None
            if isinstance(self.prompt_ignore_length, int):
                ids = ids[:, self.prompt_ignore_length :]
            elif isinstance(self.prompt_ignore_length, torch.Tensor):
                if ids.shape[0] != self.prompt_ignore_length.shape[0]:
                    raise ValueError(
                        f"prompt_ignore_length batch {self.prompt_ignore_length.shape[0]} "
                        f"!= input_ids batch {ids.shape[0]}"
                    )
                if self._has_tensor_ignore:
                    if self.prompt_ignore_length.device != ids.device:
                        self.prompt_ignore_length = self.prompt_ignore_length.to(ids.device)
                    positions = torch.arange(ids.shape[1], device=ids.device)
                    ignore_mask = positions[None, :] < self.prompt_ignore_length[:, None]
                    has_tensor_ignore = True

            if ids.shape[1] > 0:
                if has_tensor_ignore and ignore_mask is not None:
                    # Save col 0, redirect ignored positions to col 0, restore col 0 on rows without valid token 0.
                    col0_saved = work[:, 0].clone()
                    valid_zero = ((ids == 0) & (~ignore_mask)).any(dim=1)
                    safe_ids = ids.masked_fill(ignore_mask, 0).clamp(0, vocab_size - 1)
                    gathered = torch.gather(work, 1, safe_ids)
                    penalized = torch.where(gathered < 0, gathered * penalties, gathered / penalties)
                    work.scatter_(1, safe_ids, penalized)
                    work[:, 0] = torch.where(valid_zero, work[:, 0], col0_saved)
                else:
                    safe_ids = ids.clamp(0, vocab_size - 1)
                    gathered = torch.gather(work, 1, safe_ids)
                    penalized = torch.where(gathered < 0, gathered * penalties, gathered / penalties)
                    work.scatter_(1, safe_ids, penalized)

        # Speed Engine v6 zero-sync single-pass path (0 CUDA syncs, 0 extra [B, V] allocs, exact greedy argmax).
        if self.fast_topk_cap > 0 and self.top_p < 1.0:
            k_fast = min(self.fast_topk_cap, vocab_size)
            top_vals, top_idx = torch.topk(work, k_fast, dim=-1, largest=True, sorted=True)
            scaled = top_vals / self.temperature if self.temperature != 1.0 else top_vals
            probs = torch.softmax(scaled.float(), dim=-1)
            cum_probs = torch.cumsum(probs, dim=-1)
            keep_samp = (cum_probs - probs) < self.top_p
            keep_samp[:, 0] = True
            samp_vals = scaled.masked_fill(~keep_samp, float("-inf"))
            # Anchor rows: bit-exact greedy argmax (col 0 of sorted topk), all other cols -inf.
            anc_vals = torch.full_like(top_vals, float("-inf"))
            best0 = top_vals[:, :1]
            anc_vals[:, :1] = torch.where(torch.isfinite(best0), best0, torch.zeros_like(best0))
            final_vals = torch.where(anc_mask, anc_vals, samp_vals)
            work.fill_(float("-inf"))
            work.scatter_(1, top_idx, final_vals)
            return work

        scores = work

        # 2. Sampled rows: temperature scaling + exact top-p nucleus filtering via O(V) logsumexp + topk(128)
        #    with bit-exact full-sort fallback only on flat-distribution rows where top-128 mass < top_p.
        if samp_idx is not None:
            samp_scores = scores if anc_idx is None else scores.index_select(0, samp_idx)
            if self.temperature != 1.0:
                samp_scores = samp_scores / self.temperature
            if self.top_p < 1.0:
                k_fast = min(128, vocab_size)
                lse = torch.logsumexp(samp_scores, dim=-1, keepdim=True)
                top_vals, top_idx = torch.topk(samp_scores, k_fast, dim=-1, largest=True, sorted=True)
                top_probs = torch.exp(top_vals - lse)
                cum_probs = torch.cumsum(top_probs, dim=-1)
                prior_cum = cum_probs - top_probs
                keep = prior_cum < self.top_p
                keep[:, 0] = True
                need_fb = top_probs.sum(dim=-1) < self.top_p
                filtered = torch.full_like(samp_scores, float("-inf"))
                filtered.scatter_(1, top_idx, top_vals.masked_fill(~keep, float("-inf")))
                if need_fb.any():
                    fb_rows = need_fb.nonzero(as_tuple=True)[0]
                    fb_s = samp_scores.index_select(0, fb_rows)
                    sorted_logits, sorted_indices = torch.sort(fb_s, descending=False)
                    fb_cum = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
                    rm = fb_cum <= (1.0 - self.top_p)
                    rm[..., -1:] = False
                    rm_sc = rm.scatter(1, sorted_indices, rm)
                    filtered.index_copy_(0, fb_rows, fb_s.masked_fill(rm_sc, float("-inf")))
                samp_scores = filtered
            if anc_idx is None:
                scores = samp_scores
            else:
                scores.index_copy_(0, samp_idx, samp_scores)

        # 3. Anchor rows: deterministic exact greedy (mask all logits except argmax to -inf).
        if anc_idx is not None:
            anc_scores = scores if samp_idx is None else scores.index_select(0, anc_idx)
            best_idx = anc_scores.argmax(dim=-1, keepdim=True)
            best_val = anc_scores.gather(1, best_idx)
            safe_best_val = torch.where(torch.isfinite(best_val), best_val, torch.zeros_like(best_val))
            anc_out = torch.full_like(anc_scores, float("-inf"))
            anc_out.scatter_(1, best_idx, safe_best_val)
            if samp_idx is None:
                scores = anc_out
            else:
                scores.index_copy_(0, anc_idx, anc_out)

        return scores


def make_greedy_anchor_processor_factory(
    group_size: int,
    temperature: float,
    top_p: float = 0.95,
    anchor_repetition_penalty: float = 1.10,
    sample_repetition_penalty: float = 1.08,
    fast_topk_cap: int = 0,
    in_place: bool = False,
) -> Callable[[int, dict], LogitsProcessorList]:
    """Create a per-chunk LogitsProcessorList factory for fused greedy-anchor + sampled generation."""

    def _factory(start_idx: int, sub_inp: dict) -> LogitsProcessorList:
        mask = sub_inp.get("attention_mask")
        pad_lens = (mask != 0).to(torch.int32).argmax(dim=1) if mask is not None else None
        return LogitsProcessorList(
            [
                GreedyAnchorMixedLogitsProcessor(
                    group_size=group_size,
                    temperature=temperature,
                    top_p=top_p,
                    anchor_repetition_penalty=anchor_repetition_penalty,
                    sample_repetition_penalty=sample_repetition_penalty,
                    chunk_start_idx=start_idx,
                    prompt_ignore_length=pad_lens,
                    fast_topk_cap=fast_topk_cap,
                    in_place=in_place,
                )
            ]
        )

    return _factory


_RLVR_LIGER_FLCE_NONE_CACHE: dict[float | None, object] = {}


def _get_rlvr_liger_flce_none(
    softcap: float | None,
    lm_head_mod: nn.Module,
    h_probe: torch.Tensor,
    t_probe: torch.Tensor,
):
    """Self-verifying 1-time probe for fused Triton Liger FLCE with reduction='none' and exact softcap parity."""
    sc_key = float(softcap) if softcap is not None else None
    if sc_key in _RLVR_LIGER_FLCE_NONE_CACHE:
        return _RLVR_LIGER_FLCE_NONE_CACHE[sc_key]
    if not (
        h_probe.is_cuda
        and isinstance(lm_head_mod, nn.Linear)
        and lm_head_mod.bias is None
        and not lm_head_mod.weight.requires_grad
        and h_probe.shape[0] >= 1
    ):
        return None
    try:
        from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss  # noqa: PLC0415

        flce = LigerFusedLinearCrossEntropyLoss(softcap=sc_key, reduction="none")
        n_p = min(4, int(h_probe.shape[0]))
        with torch.inference_mode(False), torch.enable_grad():
            w_p = lm_head_mod.weight.detach().clone()
            hp_ref = h_probe[:n_p].detach().clone().requires_grad_(True)
            hp_lig = h_probe[:n_p].detach().clone().requires_grad_(True)
            tp = t_probe[:n_p].detach().clone()
            l_ref = F.linear(hp_ref, w_p)
            if sc_key is not None:
                l_ref = torch.tanh(l_ref / sc_key) * sc_key
            lp_ref = -F.cross_entropy(l_ref.float(), tp, reduction="none")
            lp_lig = -flce(w_p, hp_lig, tp)
            assert lp_lig.shape == lp_ref.shape, f"shape {lp_lig.shape} != {lp_ref.shape}"
            fwd_diff = float((lp_lig.float() - lp_ref.float()).abs().max().item())
            lp_ref.sum().backward()
            lp_lig.sum().backward()
            grad_diff = float((hp_lig.grad.float() - hp_ref.grad.float()).abs().max().item())
        assert fwd_diff < 2.0e-2 and grad_diff < 2.0e-2, f"parity fwd={fwd_diff:.5f} grad={grad_diff:.5f}"
        with torch.inference_mode():
            _inf_out = flce(lm_head_mod.weight, h_probe[:n_p], t_probe[:n_p])
            assert _inf_out.shape == (n_p,), f"inf shape {_inf_out.shape}"
        _RLVR_LIGER_FLCE_NONE_CACHE[sc_key] = flce
        sys.stdout.write(
            f"RLVR_LIGER_FLCE_NONE_ACTIVE softcap={sc_key} fwd_diff={fwd_diff:.2e} grad_diff={grad_diff:.2e}\n"
        )
        sys.stdout.flush()
        return flce
    except Exception as exc:
        _RLVR_LIGER_FLCE_NONE_CACHE[sc_key] = False
        sys.stdout.write(f"RLVR_LIGER_FLCE_NONE_FALLBACK reason={type(exc).__name__}: {exc}\n")
        sys.stdout.flush()
        return None


def _chunked_lm_head_logprobs(
    hs: torch.Tensor,
    completion_ids: torch.Tensor,
    lm_head_mod: nn.Module,
    softcap: float | None,
    chunk_size: int = 32,
    completion_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Bit-exact active-token chunked lm_head + softcap + cross-entropy; skips 100% of dead pad tokens."""
    bsz, seq_len = int(completion_ids.shape[0]), int(completion_ids.shape[1])
    use_ckpt = torch.is_grad_enabled() and hs.requires_grad

    def _chunk_fn_flat(h_c: torch.Tensor, t_c: torch.Tensor) -> torch.Tensor:
        l_c = lm_head_mod(h_c)
        if softcap is not None:
            l_c = torch.tanh(l_c / softcap) * softcap
        return -F.cross_entropy(l_c.float(), t_c, reduction="none")

    if completion_mask is not None:
        active_idx = torch.nonzero(completion_mask.reshape(-1), as_tuple=False).flatten()
        if active_idx.numel() == 0:
            return (hs.sum() * 0.0).float().expand(bsz, seq_len).clone()
        h_act = hs.reshape(-1, hs.shape[-1]).index_select(0, active_idx)
        t_act = completion_ids.reshape(-1).index_select(0, active_idx)
        flce = _get_rlvr_liger_flce_none(softcap, lm_head_mod, h_act, t_act)
        if flce:
            act_lp = (-flce(lm_head_mod.weight, h_act, t_act)).float()
            out = act_lp.new_zeros((bsz * seq_len,))
            return out.scatter(0, active_idx, act_lp).view(bsz, seq_len)
        chunk_toks = max(128, min(512, int(chunk_size) * max(4, bsz)))
        act_chunks = []
        for s in range(0, int(active_idx.numel()), chunk_toks):
            e = min(int(active_idx.numel()), s + chunk_toks)
            h_c, t_c = h_act[s:e], t_act[s:e]
            if use_ckpt:
                act_chunks.append(_torch_ckpt(_chunk_fn_flat, h_c, t_c, use_reentrant=False))
            else:
                act_chunks.append(_chunk_fn_flat(h_c, t_c))
        act_lp = torch.cat(act_chunks, dim=0)
        out = act_lp.new_zeros((bsz * seq_len,))
        return out.scatter(0, active_idx, act_lp).view(bsz, seq_len)

    chunk = max(16, min(int(chunk_size), 32))

    def _chunk_fn(h_c: torch.Tensor, t_c: torch.Tensor) -> torch.Tensor:
        l_c = lm_head_mod(h_c)
        if softcap is not None:
            l_c = torch.tanh(l_c / softcap) * softcap
        return -F.cross_entropy(
            l_c.float().reshape(-1, l_c.shape[-1]),
            t_c.reshape(-1),
            reduction="none",
        ).view(t_c.shape)

    chunks = []
    for s in range(0, seq_len, chunk):
        e = min(seq_len, s + chunk)
        h_c = hs[:, s:e, :]
        t_c = completion_ids[:, s:e]
        if use_ckpt:
            chunks.append(_torch_ckpt(_chunk_fn, h_c, t_c, use_reentrant=False))
        else:
            chunks.append(_chunk_fn(h_c, t_c))
    return torch.cat(chunks, dim=1)


def per_token_logprobs(
    model,
    full_inputs: dict,
    prompt_len: int,
    completion_ids: torch.Tensor,
    chunk_size: int = 128,
    completion_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    seq_len = int(completion_ids.shape[1])
    if seq_len == 0:
        return torch.empty((completion_ids.shape[0], 0), dtype=torch.float32, device=completion_ids.device)
    if prompt_len < 1:
        raise ValueError(f"prompt_len must be >= 1, got {prompt_len}")

    # Fast path: run backbone only (`last_hidden_state` is 170x smaller than 262k vocab logits) +
    # checkpointed active-token chunked lm_head + final_logit_softcapping (verified 0.00e+00 exact on Gemma 4 E2B).
    base_m = model.get_base_model() if hasattr(model, "get_base_model") else model
    if hasattr(base_m, "model") and hasattr(base_m, "lm_head"):
        bb_out = base_m.model(**full_inputs, use_cache=False)
        hs_all = getattr(bb_out, "last_hidden_state", None)
        if hs_all is not None and int(hs_all.shape[1]) >= prompt_len + seq_len:
            hs = hs_all[:, prompt_len - 1 : prompt_len - 1 + seq_len, :]
            cfg = getattr(base_m, "config", None)
            tcfg = getattr(cfg, "text_config", cfg) if cfg is not None else None
            softcap = getattr(tcfg, "final_logit_softcapping", None)
            return _chunked_lm_head_logprobs(
                hs,
                completion_ids,
                base_m.lm_head,
                softcap,
                chunk_size=chunk_size,
                completion_mask=completion_mask,
            )

    keep_n = seq_len + 1
    try:
        out = model(**full_inputs, logits_to_keep=keep_n)
    except TypeError as exc:
        if "logits_to_keep" not in str(exc):
            raise
        out = model(**full_inputs)

    logits_seq = int(out.logits.shape[1])
    if logits_seq == keep_n:
        logits = out.logits[:, :-1, :]
    elif logits_seq >= prompt_len + seq_len:
        logits = out.logits[:, prompt_len - 1 : prompt_len - 1 + seq_len, :]
    else:
        logits = out.logits[:, -keep_n:-1, :]

    chunk = max(16, int(chunk_size))
    chunks = []
    for s in range(0, seq_len, chunk):
        e = min(seq_len, s + chunk)
        c_logits = logits[:, s:e, :].float()
        c_tgt = completion_ids[:, s:e]
        nll = F.cross_entropy(
            c_logits.reshape(-1, c_logits.shape[-1]),
            c_tgt.reshape(-1),
            reduction="none",
        ).view(c_tgt.shape)
        chunks.append(-nll)
    return torch.cat(chunks, dim=1)


def compute_grpo_ppo_loss(
    pol_lp: torch.Tensor,
    old_lp: torch.Tensor,
    ref_lp: torch.Tensor,
    sub_adv: torch.Tensor,
    sub_mask: torch.Tensor,
    *,
    clip_eps: float,
    kl_beta: float,
    norm_len: float,
    weight_scale: float,
) -> tuple[torch.Tensor, float]:
    """Compute clipped Dr.GRPO/PPO surrogate loss and Schulman k3 KL for one micro-batch."""
    ratio = torch.exp((pol_lp - old_lp).clamp(-10.0, 10.0))
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    pg_obj = torch.minimum(ratio * sub_adv, clipped_ratio * sub_adv)

    log_ratio = (ref_lp - pol_lp).clamp(-10.0, 10.0)
    kl = torch.exp(log_ratio) - log_ratio - 1.0
    token_loss = -pg_obj + kl_beta * kl
    mb_loss = ((token_loss * sub_mask).sum(dim=1) / norm_len).mean() * weight_scale
    mean_kl = float((kl * sub_mask).sum().item() / sub_mask.sum().clamp(min=1.0).item()) * weight_scale
    return mb_loss, mean_kl


def _find_latest_checkpoint(out_dir: Path) -> Path | None:
    if not out_dir.exists():
        return None
    ckpts = []
    for p in out_dir.glob("step-*"):
        if p.is_dir() and (p / "adapter_config.json").is_file() and (p / "resume_state.pt").is_file():
            try:
                step_num = int(p.name.split("-")[-1])
                ckpts.append((step_num, p))
            except ValueError:
                pass
    if not ckpts:
        return None
    ckpts.sort(key=lambda x: x[0])
    return ckpts[-1][1]


def _build_curriculum_pool(
    ds,
    seed: int,
    real_meeting_ratio: float,
    real_single_ratio: float = 0.14,
    clips_per_step: int = 8,
    bucket_by_duration: bool = True,
) -> list[int]:
    real_hard: list[int] = []
    real_std: list[int] = []
    single_multi_turn: list[int] = []
    single_other: list[int] = []
    synth_multi: list[int] = []
    synth_v11: list[int] = []
    silence_neg: list[int] = []
    dur_by_idx: dict[int, float] = {}
    for idx in range(len(ds)):
        meta = json.loads(ds[idx]["meta"])
        dur_by_idx[idx] = float(meta.get("duration_sec", 12.0))
        src = meta.get("source", "")
        n_spk = int(meta.get("num_speakers", 0))
        if src == "gsm8k_retention":
            continue
        if n_spk == 0 and (src == "silence_negative" or len(meta.get("segments") or []) == 0):
            silence_neg.append(idx)
            continue
        if n_spk == 1:
            n_segs = len(meta.get("segments", []))
            if n_segs >= 2:
                single_multi_turn.append(idx)
            elif src in (
                "ami_sdm",
                "notsofar_sc",
                "libri_clean_1spk",
                "libri_delayed_sparse",
                "peoples_speech_clean",
                "voxpopuli_en",
                "loquacious_small",
                "common_voice_17_en",
                "libri_clean_100",
                "libri_clean_360",
                "libri_other_500",
                "ami_ihm_clean",
                "modern_delayed_sparse",
                "gigaspeech_biz_tech",
                "gigaspeech_biz_tech_tel8k",
                "tedlium3",
                "tedlium3_tel8k",
                "vystadial_tel_en",
            ):
                single_other.append(idx)
            continue
        if n_spk < 2:
            continue
        if src in ("ami_sdm", "notsofar_sc"):
            if meta.get("num_overlaps", 0) >= 1 or n_spk >= 3:
                real_hard.append(idx)
            else:
                real_std.append(idx)
        elif src in (
            "libri_parallel_long",
            "libri_delayed_sparse",
            "modern_parallel_mix",
            "modern_delayed_sparse",
        ):
            synth_v11.append(idx)
        else:
            synth_multi.append(idx)

    rng = random.Random(seed)
    rng.shuffle(real_hard)
    rng.shuffle(real_std)
    rng.shuffle(single_multi_turn)
    rng.shuffle(single_other)
    rng.shuffle(synth_multi)
    rng.shuffle(synth_v11)

    if synth_v11 and synth_multi:
        strat_len = max(len(synth_multi), len(synth_v11) * 2)
        blended_synth: list[int] = []
        for pos in range(strat_len):
            if pos % 2 == 0:
                blended_synth.append(synth_v11[(pos // 2) % len(synth_v11)])
            else:
                blended_synth.append(synth_multi[(pos // 2) % len(synth_multi)])
        synth_multi = blended_synth
    elif synth_v11:
        synth_multi = synth_v11

    # Combine multi-turn Libri/AMI k=1 clips into the anti-phantom-split single-speaker bucket.
    single_pool = single_multi_turn + single_other
    rng.shuffle(single_pool)

    real_multi = real_hard + real_std
    if real_multi and synth_multi:
        multi_len = max(len(real_multi) + len(synth_multi), 4000)
        multi_pool: list[int] = []
        ri = 0
        si = 0
        for _ in range(multi_len):
            if rng.random() < real_meeting_ratio:
                multi_pool.append(real_multi[ri % len(real_multi)])
                ri += 1
            else:
                multi_pool.append(synth_multi[si % len(synth_multi)])
                si += 1
    else:
        multi_pool = real_multi + synth_multi

    if not multi_pool:
        return single_pool
    if not single_pool or real_single_ratio <= 0.0:
        return multi_pool

    total_len = max(len(multi_pool) + len(single_pool), 4000)
    pool: list[int] = []
    mi = 0
    s1i = 0
    for _ in range(total_len):
        if silence_neg and rng.random() < 0.08:
            pool.append(silence_neg[rng.randrange(len(silence_neg))])
        elif rng.random() < real_single_ratio:
            pool.append(single_pool[s1i % len(single_pool)])
            s1i += 1
        else:
            pool.append(multi_pool[mi % len(multi_pool)])
            mi += 1

    # Duration-bucketed macro-batch packing: reduces audio + completion padding waste ~35-50% with zero math drift.
    if bucket_by_duration and clips_per_step >= 2 and len(pool) >= clips_per_step * 4:
        win = max(clips_per_step * 8, 64)
        packed: list[int] = []
        for start in range(0, len(pool), win):
            chunk = pool[start : start + win]
            chunk.sort(key=lambda ix: dur_by_idx.get(ix, 12.0) + rng.uniform(-0.4, 0.4))
            batches = [chunk[j : j + clips_per_step] for j in range(0, len(chunk), clips_per_step)]
            rng.shuffle(batches)
            for b in batches:
                packed.extend(b)
        return packed
    return pool


def _load_and_concat_extra_dataset(ds, extra_parquet_dir: str):
    """Load one or more comma-separated extra Parquet dirs/files or HF datasets and concatenate with aligned features."""
    specs = [s.strip() for s in (extra_parquet_dir or "").split(",") if s.strip()]
    if not specs:
        return ds
    for extra_spec in specs:
        extra_path = Path(extra_spec)
        if extra_path.is_file():
            extra_ds = load_dataset("parquet", data_files=str(extra_path), split="train")
        elif extra_path.is_dir():
            extra_ds = load_dataset("parquet", data_files=str(extra_path / "*.parquet"), split="train")
        else:
            extra_ds = load_dataset(extra_spec, split="train")
        common_cols = [c for c in ds.column_names if c in extra_ds.column_names]
        if len(common_cols) < len(ds.column_names):
            ds = ds.select_columns(common_cols)
        if extra_ds.column_names != ds.column_names:
            extra_ds = extra_ds.select_columns(ds.column_names)
        if extra_ds.features != ds.features:
            extra_ds = extra_ds.cast(ds.features)
        ds = concatenate_datasets([ds, extra_ds])
    return ds


MICRO_SFT_AUDIO_WEIGHTS: tuple[tuple[str, float], ...] = (
    ("real", 0.30),
    ("multi_ov", 0.22),
    ("parallel_long", 0.18),
    ("delayed_sparse", 0.16),
    ("aba", 0.20),
    ("clean_1spk", 0.13),
    ("heavy_ov", 0.10),
)


def _build_micro_sft_pools(ds, seed: int) -> tuple[dict[str, list[int]], list[int]]:
    """Partition combined dataset into balanced Micro-SFT pools with stratified 2-5 spk multi_ov and v11 pools."""
    meta_col = ds["meta"] if (hasattr(ds, "column_names") and "meta" in ds.column_names) else [row["meta"] for row in ds]

    buckets: dict[str, list[int]] = {
        "real": [],
        "multi_ov": [],
        "parallel_long": [],
        "delayed_sparse": [],
        "aba": [],
        "clean_1spk": [],
        "heavy_ov": [],
    }
    multi_ov_by_k: dict[int, list[int]] = defaultdict(list)
    other_audio: list[int] = []
    gsm8k: list[int] = []

    for idx, raw_meta in enumerate(meta_col):
        meta = json.loads(raw_meta) if isinstance(raw_meta, str) else raw_meta
        src = str(meta.get("source", "")) if isinstance(meta, dict) else ""
        n_spk = int(meta.get("num_speakers", 0)) if isinstance(meta, dict) else 0
        if src == "gsm8k_retention":
            gsm8k.append(idx)
        elif src in ("ami_sdm", "notsofar_sc"):
            buckets["real"].append(idx)
        elif src == "libri_parallel_long":
            buckets["parallel_long"].append(idx)
        elif src == "libri_delayed_sparse":
            buckets["delayed_sparse"].append(idx)
        elif src in ("libri_aba_2spk", "libri_aba_3spk"):
            buckets["aba"].append(idx)
        elif src in ("libri_clean_1spk", "libri_1spk"):
            buckets["clean_1spk"].append(idx)
        elif src == "libri_heavy_ov_2spk":
            buckets["heavy_ov"].append(idx)
        elif src in ("libri_2spk", "libri_3spk", "libri_4spk", "libri_5spk") or n_spk >= 2:
            m_k = re.match(r"^libri_(\d+)spk$", src)
            k_key = int(m_k.group(1)) if m_k else max(2, min(5, n_spk))
            multi_ov_by_k[min(5, max(2, k_key))].append(idx)
        elif n_spk == 1:
            buckets["clean_1spk"].append(idx)
        else:
            other_audio.append(idx)

    rng = random.Random(seed + 104729)
    for idxs in buckets.values():
        rng.shuffle(idxs)
    if multi_ov_by_k:
        for k_idxs in multi_ov_by_k.values():
            rng.shuffle(k_idxs)
        # Round-robin interleave across k=2..5 so 3/4/5-speaker overlaps are equally balanced.
        k_keys = sorted(multi_ov_by_k.keys())
        max_len = max(len(multi_ov_by_k[k]) for k in k_keys)
        stratified: list[int] = []
        for pos in range(max_len):
            for k in k_keys:
                arr = multi_ov_by_k[k]
                stratified.append(arr[pos % len(arr)])
        buckets["multi_ov"] = stratified
    rng.shuffle(other_audio)
    rng.shuffle(gsm8k)

    if other_audio:
        if not any(buckets.values()):
            buckets["real"] = other_audio
        else:
            buckets["real"].extend(other_audio)
            rng.shuffle(buckets["real"])
    return buckets, gsm8k


def _sample_micro_sft_schedule(
    audio_buckets: dict[str, list[int]],
    gsm8k_indices: list[int],
    *,
    total_steps: int,
    bs: int,
    grad_accum: int,
    seed: int,
) -> list[tuple[bool, list[int]]]:
    """Build deterministic per-micro-batch schedule: 95% balanced audio (35/30/18/12) + 5% pure-GSM8K micro-batches."""
    total_mbs = max(0, int(total_steps)) * max(1, int(grad_accum))
    if total_mbs == 0:
        return []
    bs = max(1, int(bs))
    rng = random.Random(seed + 224737)

    active_names: list[str] = []
    active_weights: list[float] = []
    for name, w in MICRO_SFT_AUDIO_WEIGHTS:
        if audio_buckets.get(name):
            active_names.append(name)
            active_weights.append(w)
    if not active_names:
        for name, idxs in audio_buckets.items():
            if idxs:
                active_names.append(name)
                active_weights.append(1.0)
    if not active_names and not gsm8k_indices:
        raise RuntimeError("Micro-SFT dataset has no usable audio or GSM8K rows")

    w_sum = sum(active_weights)
    cum_weights: list[float] = []
    acc = 0.0
    for w in active_weights:
        acc += w / w_sum
        cum_weights.append(acc)

    bucket_copies = {name: list(audio_buckets[name]) for name in active_names}
    bucket_cursors = dict.fromkeys(active_names, 0)
    gsm_copy = list(gsm8k_indices)
    gsm_cursor = 0

    def _next_from_bucket(name: str) -> int:
        arr = bucket_copies[name]
        cur = bucket_cursors[name]
        if cur >= len(arr):
            rng.shuffle(arr)
            cur = 0
        bucket_cursors[name] = cur + 1
        return arr[cur]

    def _next_gsm() -> int:
        nonlocal gsm_cursor
        if gsm_cursor >= len(gsm_copy):
            rng.shuffle(gsm_copy)
            gsm_cursor = 0
        val = gsm_copy[gsm_cursor]
        gsm_cursor += 1
        return val

    schedule: list[tuple[bool, list[int]]] = []
    for mb_idx in range(total_mbs):
        use_gsm = bool(gsm_copy) and (not active_names or (mb_idx % 20 == 19))
        if use_gsm:
            schedule.append((True, [_next_gsm() for _ in range(bs)]))
            continue
        rows: list[int] = []
        for _ in range(bs):
            r = rng.random()
            chosen = active_names[-1]
            for name, cw in zip(active_names, cum_weights, strict=True):
                if r <= cw:
                    chosen = name
                    break
            rows.append(_next_from_bucket(chosen))
        schedule.append((False, rows))
    return schedule


def _tokenize_no_special(tokenizer, text: str) -> list[int]:
    if hasattr(tokenizer, "encode"):
        return [int(x) for x in tokenizer.encode(text, add_special_tokens=False)]
    return [int(x) for x in tokenizer(text, add_special_tokens=False)["input_ids"]]


def build_completion_only_labels(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    full_texts: list[str],
    prompt_texts: list[str],
    tokenizer,
    *,
    audio_token: str | None = None,
    audio_token_id: int | None = None,
    boa_token: str | None = None,
    eoa_token: str | None = None,
    resp_marker: str = "<|turn>model\n",
) -> torch.Tensor:
    """Mask padding and user-prompt tokens to -100 so cross-entropy trains strictly on assistant completion tokens."""
    labels = input_ids.clone()
    bsz, seq_len = int(labels.shape[0]), int(labels.shape[1])
    marker_ids = _tokenize_no_special(tokenizer, resp_marker) if resp_marker else []

    for i in range(bsz):
        if attention_mask is not None:
            valid_mask = attention_mask[i] != 0
            labels[i, ~valid_mask] = -100
            nz = torch.nonzero(valid_mask, as_tuple=False).flatten()
            if nz.numel() == 0:
                labels[i, :] = -100
                continue
            start_pos = int(nz[0].item())
            end_pos = int(nz[-1].item()) + 1
        else:
            start_pos = 0
            end_pos = seq_len

        real_ids = input_ids[i, start_pos:end_pos].tolist()
        real_len = len(real_ids)
        full_t = full_texts[i]
        prompt_t = prompt_texts[i]
        prompt_tok_len: int | None = None

        # Tier 1: exact completion suffix verification (handles audio and text identically without re-running mel FE).
        if full_t.startswith(prompt_t):
            comp_t = full_t[len(prompt_t) :]
            if comp_t:
                comp_ids = _tokenize_no_special(tokenizer, comp_t)
                if 0 < len(comp_ids) < real_len and real_ids[-len(comp_ids) :] == comp_ids:
                    prompt_tok_len = real_len - len(comp_ids)

        # Tier 2: exact prompt prefix verification (with dynamic audio placeholder expansion if present).
        if prompt_tok_len is None:
            p_text = prompt_t
            if audio_token and audio_token_id is not None and audio_token in p_text:
                n_aud = sum(1 for tid in real_ids if tid == audio_token_id)
                if n_aud > 0:
                    if boa_token and boa_token not in p_text:
                        rep = f"{boa_token}{audio_token * n_aud}{eoa_token or ''}"
                    else:
                        rep = audio_token * n_aud
                    p_text = p_text.replace(audio_token, rep, 1)
            p_ids = _tokenize_no_special(tokenizer, p_text)
            if 0 < len(p_ids) <= real_len:
                if real_ids[: len(p_ids)] == p_ids:
                    prompt_tok_len = len(p_ids)
                else:
                    lcp = 0
                    while lcp < len(p_ids) and lcp < real_len and real_ids[lcp] == p_ids[lcp]:
                        lcp += 1
                    if lcp >= max(1, len(p_ids) - 1):
                        prompt_tok_len = lcp

        # Tier 3: last assistant response marker fallback (matches Halo SFT / Gemma 4 `<|turn>model\n`).
        if prompt_tok_len is None and marker_ids:
            m_len = len(marker_ids)
            for pos in range(real_len - m_len, -1, -1):
                if real_ids[pos : pos + m_len] == marker_ids:
                    prompt_tok_len = pos + m_len
                    break

        if prompt_tok_len is None:
            prompt_tok_len = real_len
        prompt_tok_len = max(0, min(real_len, prompt_tok_len))
        labels[i, : start_pos + prompt_tok_len] = -100

    return labels


def compute_completion_ce_loss(
    model,
    batch_inputs: dict,
    labels: torch.Tensor,
    chunk_size: int = 128,
) -> tuple[torch.Tensor, int]:
    """Compute exact completion-only causal-LM cross-entropy using logits_to_keep + chunked fp32 F.cross_entropy."""
    seq_len = int(labels.shape[1])
    if seq_len <= 1:
        return labels.new_zeros((), dtype=torch.float32), 0

    shift_labels = labels[:, 1:]
    valid_cols = torch.nonzero((shift_labels != -100).any(dim=0), as_tuple=False).flatten()
    if valid_cols.numel() == 0:
        return labels.new_zeros((), dtype=torch.float32), 0

    first_col = int(valid_cols[0].item())
    last_col = int(valid_cols[-1].item())
    keep_n = seq_len - first_col
    span_len = last_col - first_col + 1

    try:
        out = model(**batch_inputs, logits_to_keep=keep_n)
    except TypeError as exc:
        if "logits_to_keep" not in str(exc):
            raise
        out = model(**batch_inputs)

    logits_seq = int(out.logits.shape[1])
    if logits_seq == keep_n:
        logits = out.logits[:, :span_len, :]
    elif logits_seq >= seq_len:
        logits = out.logits[:, first_col : last_col + 1, :]
    else:
        offset = logits_seq - keep_n
        logits = out.logits[:, offset : offset + span_len, :]

    target_labels = shift_labels[:, first_col : last_col + 1]
    chunk = max(16, int(chunk_size))
    loss_sum = logits.new_zeros((), dtype=torch.float32)
    tok_count = 0
    for s in range(0, span_len, chunk):
        e = min(span_len, s + chunk)
        c_tgt = target_labels[:, s:e].reshape(-1)
        c_valid = c_tgt != -100
        n_val = int(c_valid.sum().item())
        if n_val == 0:
            continue
        c_logits = logits[:, s:e, :].reshape(-1, logits.shape[-1])[c_valid].float()
        loss_sum = loss_sum + F.cross_entropy(c_logits, c_tgt[c_valid], reduction="sum")
        tok_count += n_val

    if tok_count == 0:
        return logits.sum() * 0.0, 0
    return loss_sum / float(tok_count), tok_count


def _prepare_micro_sft_step_batches(
    ds,
    step_mbs: list[tuple[bool, list[int]]],
    processor,
    tone_aug_prob: float,
    step_seed: int,
) -> list[tuple[dict, torch.Tensor, bool]]:
    """Decode WAVs, apply gentle multi-turn tone aug (never on libri_clean_1spk), and build completion-masked tensors."""
    local_rng = random.Random(step_seed)
    prepared: list[tuple[dict, torch.Tensor, bool]] = []
    audio_tok = getattr(processor, "audio_token", None)
    audio_tok_id = getattr(processor, "audio_token_id", None)
    boa_tok = getattr(processor, "boa_token", None)
    eoa_tok = getattr(processor, "eoa_token", None)

    for is_text_only, row_idxs in step_mbs:
        full_texts: list[str] = []
        prompt_texts: list[str] = []
        audios: list[np.ndarray] = []

        for idx in row_idxs:
            row = ds[idx]
            meta = json.loads(row["meta"]) if isinstance(row["meta"], str) else row["meta"]
            src = str(meta.get("source", "")) if isinstance(meta, dict) else ""
            msgs = json.loads(row["messages"]) if isinstance(row["messages"], str) else row["messages"]
            user_only = [m for m in msgs if m.get("role") != "assistant"]
            full_t = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            prompt_t = processor.apply_chat_template(user_only, tokenize=False, add_generation_prompt=True)

            if not is_text_only:
                row_auds = row.get("audios") or []
                if not row_auds:
                    continue
                wav = decode_wav_bytes(row_auds[0])
                segs = meta.get("segments", []) if isinstance(meta, dict) else []
                if (
                    tone_aug_prob > 0.0
                    and src != "libri_clean_1spk"
                    and len(segs) >= 2
                    and local_rng.random() < tone_aug_prob
                ):
                    wav = augment_clip_intra_speaker_turns(
                        wav,
                        segs,
                        TARGET_SR,
                        local_rng,
                        shift_turn_prob=0.40,
                    )
                audios.append(wav)
            full_texts.append(full_t)
            prompt_texts.append(prompt_t)

        if not full_texts:
            continue

        proc_kwargs: dict = {
            "text": full_texts,
            "return_tensors": "pt",
            "padding": True,
            "pad_to_multiple_of": 8,
            "add_special_tokens": False,
        }
        if not is_text_only:
            proc_kwargs["audio"] = audios
        try:
            batch_cpu = processor(**proc_kwargs)
        except TypeError:
            proc_kwargs.pop("pad_to_multiple_of", None)
            batch_cpu = processor(**proc_kwargs)

        batch_dict = dict(batch_cpu)
        labels_cpu = build_completion_only_labels(
            batch_dict["input_ids"],
            batch_dict.get("attention_mask"),
            full_texts,
            prompt_texts,
            processor.tokenizer,
            audio_token=audio_tok,
            audio_token_id=audio_tok_id,
            boa_token=boa_tok,
            eoa_token=eoa_tok,
        )
        prepared.append((batch_dict, labels_cpu, is_text_only))
    return prepared


def _build_trainable_optim(
    model,
    ple_adapter: MaskedPLEAdapter | None,
    lr: float,
) -> tuple[torch.optim.Optimizer, list[nn.Parameter]]:
    """Build fused AdamW with weight_decay=0.01 on LoRA params and weight_decay=0.0 on PLE params."""
    if ple_adapter is not None:
        ple_params = ple_adapter.trainable_parameters()
        ple_param_ids = {id(p) for p in ple_params}
        lora_params = [p for p in model.parameters() if p.requires_grad and id(p) not in ple_param_ids]
        trainable_params = lora_params + ple_params
        optim = torch.optim.AdamW(
            [
                {"params": lora_params, "weight_decay": 0.01},
                {"params": ple_params, "weight_decay": 0.0},
            ],
            lr=lr,
            fused=torch.cuda.is_available(),
        )
    else:
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optim = torch.optim.AdamW(
            trainable_params,
            lr=lr,
            weight_decay=0.01,
            fused=torch.cuda.is_available(),
        )
    return optim, trainable_params


def merge_and_reattach_adapters(
    model,
    ple_adapter: MaskedPLEAdapter | None,
    *,
    lora_r: int,
    lora_alpha: int,
    ple_lora_r: int,
    ple_active_ids: list[int] | None,
    freeze_audio_tower: bool = False,
) -> tuple[PeftModel, MaskedPLEAdapter | None]:
    """Fold trained PLE + LoRA deltas into base weights in-memory and re-attach fresh zero-init RLVR adapters."""
    if hasattr(model, "gradient_checkpointing_disable"):
        with contextlib.suppress(Exception):
            model.gradient_checkpointing_disable()
    model.eval()
    if ple_adapter is not None:
        ple_adapter.merge_into_base()
    merged_base = model.merge_and_unload()
    assert not hasattr(merged_base, "peft_config"), "Base model still carries unmerged peft_config after merge!"

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.0,
        bias="none",
        target_modules=_rlvr_lora_targets(merged_base, freeze_audio_tower),
        task_type="CAUSAL_LM",
    )
    fresh_model = get_peft_model(merged_base, lora_cfg)
    fresh_ple: MaskedPLEAdapter | None = None
    if ple_lora_r > 0 and ple_active_ids:
        fresh_ple = attach_ple_adapter(fresh_model, active_ids=ple_active_ids, r=ple_lora_r, ple_scale=1.0)
    fresh_model.config.use_cache = True
    return fresh_model, fresh_ple


def _sanitize_adapter_card(adapter_dir: Path, base_model_id: str) -> None:
    """Replace local filesystem paths in PEFT's auto-generated README frontmatter with valid HF base_model ID."""
    readme = adapter_dir / "README.md"
    if not readme.is_file():
        return
    txt = readme.read_text(encoding="utf-8", errors="ignore")
    fixed = re.sub(r"(?m)^base_model:\s*/.*$", f"base_model: {base_model_id}", txt)
    if fixed != txt:
        readme.write_text(fixed, encoding="utf-8")


def _run_micro_sft_warmstart(
    model,
    ple_adapter: MaskedPLEAdapter | None,
    ds,
    prefetch_processor,
    prefetch_pool: ThreadPoolExecutor,
    *,
    steps: int,
    lr: float,
    bs: int,
    grad_accum: int,
    grad_ckpt: bool,
    logprob_chunk: int,
    tone_aug_prob: float,
    seed: int,
) -> float:
    """Run opt-in balanced Micro-SFT warmstart (LoRA + PLE) with completion-only CE and OOM self-healing."""
    audio_buckets, gsm8k_indices = _build_micro_sft_pools(ds, seed)
    schedule = _sample_micro_sft_schedule(
        audio_buckets,
        gsm8k_indices,
        total_steps=steps,
        bs=bs,
        grad_accum=grad_accum,
        seed=seed,
    )
    n_gsm_mbs = sum(1 for is_txt, _ in schedule if is_txt)
    sys.stdout.write(
        f"MICRO_SFT_START steps={steps} lr={lr:.2e} bs={bs} grad_accum={grad_accum} eff_bs={bs * grad_accum} "
        f"real={len(audio_buckets.get('real', []))} multi_ov={len(audio_buckets.get('multi_ov', []))} "
        f"parallel_long={len(audio_buckets.get('parallel_long', []))} "
        f"delayed_sparse={len(audio_buckets.get('delayed_sparse', []))} "
        f"aba={len(audio_buckets.get('aba', []))} "
        f"clean_1spk={len(audio_buckets.get('clean_1spk', []))} heavy_ov={len(audio_buckets.get('heavy_ov', []))} "
        f"gsm8k={len(gsm8k_indices)} gsm_mbs={n_gsm_mbs}/{len(schedule)} tone_aug={tone_aug_prob}\n"
    )
    sys.stdout.flush()

    sft_grad_ckpt = bool(grad_ckpt)
    sft_input_grads = False
    sft_sub_bs = max(1, int(bs))
    sft_chunk = max(16, int(logprob_chunk))
    use_cuda = torch.cuda.is_available()

    model.config.use_cache = False
    if sft_grad_ckpt:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
            sft_input_grads = True
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    sft_optim, sft_params = _build_trainable_optim(model, ple_adapter, lr=lr)
    sft_warmup = min(15, max(1, int(steps)))

    def sft_lr_lambda(cur_step: int) -> float:
        if cur_step < sft_warmup:
            return float(cur_step + 1) / float(max(1, sft_warmup))
        progress = float(cur_step - sft_warmup) / float(max(1, steps - sft_warmup))
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return 0.15 + 0.85 * cosine

    sft_sched = torch.optim.lr_scheduler.LambdaLR(sft_optim, sft_lr_lambda)

    def _step_slice(s_idx: int) -> list[tuple[bool, list[int]]]:
        lo = (s_idx - 1) * grad_accum
        return schedule[lo : lo + grad_accum]

    t_sft0 = time.time()
    loss_hist: list[float] = []
    sanity_logged = False

    prefetch_fut = prefetch_pool.submit(
        _prepare_micro_sft_step_batches,
        ds,
        _step_slice(1),
        prefetch_processor,
        tone_aug_prob,
        seed * 1_000_033 + 1,
    )

    try:
        for sft_step in range(1, steps + 1):
            step_batches = prefetch_fut.result()
            if sft_step < steps:
                prefetch_fut = prefetch_pool.submit(
                    _prepare_micro_sft_step_batches,
                    ds,
                    _step_slice(sft_step + 1),
                    prefetch_processor,
                    tone_aug_prob,
                    seed * 1_000_033 + sft_step + 1,
                )

            if not sanity_logged and step_batches:
                b0, lab0, is_txt0 = step_batches[0]
                n_active0 = int((lab0[:, 1:] != -100).sum().item())
                n_masked0 = int((lab0[:, 1:] == -100).sum().item())
                aud_tok_id = getattr(prefetch_processor, "audio_token_id", None)
                n_aud0 = int((b0["input_ids"] == aud_tok_id).sum().item()) if aud_tok_id is not None else 0
                sys.stdout.write(
                    f"MICRO_SFT_SANITY_CHECK text_only={is_txt0} seq_len={int(lab0.shape[1])} "
                    f"masked_tokens={n_masked0} active_comp_tokens={n_active0} audio_tokens={n_aud0}\n"
                )
                sys.stdout.flush()
                sanity_logged = True

            n_valid_mbs = max(1, len(step_batches))
            while True:
                sft_optim.zero_grad(set_to_none=True)
                step_loss_sum = 0.0
                used_mbs = 0
                try:
                    model.train()
                    for batch_cpu, labels_cpu, _is_txt in step_batches:
                        total_b = int(batch_cpu["input_ids"].shape[0])
                        mb_valid_toks = int((labels_cpu[:, 1:] != -100).sum().item())
                        if mb_valid_toks == 0:
                            continue
                        sub_step = max(1, min(sft_sub_bs, total_b))
                        mb_loss_val = 0.0
                        for start in range(0, total_b, sub_step):
                            end = min(total_b, start + sub_step)
                            sub_inp = _slice_range(batch_cpu, start, end, total_b, to_cuda=use_cuda)
                            sub_lab = labels_cpu[start:end]
                            if use_cuda:
                                sub_lab = sub_lab.to("cuda", non_blocking=True)
                            sub_loss, sub_toks = compute_completion_ce_loss(
                                model, sub_inp, sub_lab, chunk_size=sft_chunk
                            )
                            if sub_toks > 0:
                                weight = (float(sub_toks) / float(mb_valid_toks)) / float(n_valid_mbs)
                                (sub_loss * weight).backward()
                                mb_loss_val += float(sub_loss.item()) * (float(sub_toks) / float(mb_valid_toks))
                            del sub_inp, sub_lab, sub_loss
                        step_loss_sum += mb_loss_val
                        used_mbs += 1

                    grad_norm = float(torch.nn.utils.clip_grad_norm_(sft_params, 1.0))
                    sft_optim.step()
                    sft_sched.step()
                    break
                except torch.cuda.OutOfMemoryError:
                    sft_optim.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    if sft_grad_ckpt and sft_sub_bs <= 1 and sft_chunk <= 32:
                        raise
                    if not sft_grad_ckpt:
                        sft_grad_ckpt = True
                        if not sft_input_grads and hasattr(model, "enable_input_require_grads"):
                            model.enable_input_require_grads()
                            sft_input_grads = True
                        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                    sft_sub_bs = max(1, sft_sub_bs // 2)
                    sft_chunk = max(32, sft_chunk // 2)
                    sys.stdout.write(
                        f"OOM_RECOVER_MICRO_SFT grad_ckpt={sft_grad_ckpt} new_sub_bs={sft_sub_bs} "
                        f"new_chunk={sft_chunk}\n"
                    )
                    sys.stdout.flush()

            step_loss = step_loss_sum / float(max(1, used_mbs))
            loss_hist.append(step_loss)
            del step_batches

            if sft_step == 1 or sft_step % 10 == 0 or sft_step == steps:
                avg_loss = float(np.mean(loss_hist[-10:]))
                cur_lr = float(sft_sched.get_last_lr()[0])
                vram_gb = torch.cuda.max_memory_allocated() / 1e9 if use_cuda else 0.0
                elapsed_s = time.time() - t_sft0
                sys.stdout.write(
                    f"[micro-sft step {sft_step}/{steps}] loss={avg_loss:.4f} "
                    f"(step_loss={step_loss:.4f}) lr={cur_lr:.2e} gnorm={grad_norm:.3f} "
                    f"vram={vram_gb:.1f}GB ({elapsed_s:.1f}s)\n"
                )
                sys.stdout.flush()
    finally:
        del sft_optim, sft_sched, sft_params
        if sft_grad_ckpt and hasattr(model, "gradient_checkpointing_disable"):
            with contextlib.suppress(Exception):
                model.gradient_checkpointing_disable()

    return float(np.mean(loss_hist[-10:])) if loss_hist else 0.0


def _repeat_batch(batch_dict: dict, repeats: int, batch_dim: int) -> dict:
    out = {}
    for k, v in batch_dict.items():
        if isinstance(v, torch.Tensor) and v.ndim > 0 and v.shape[0] == batch_dim:
            out[k] = v.repeat_interleave(repeats, dim=0)
        else:
            out[k] = v
    return out


def _slice_batch(batch_dict: dict, idx_tensor: torch.Tensor, batch_dim: int) -> dict:
    out = {}
    for k, v in batch_dict.items():
        if isinstance(v, torch.Tensor) and v.ndim > 0 and v.shape[0] == batch_dim:
            out[k] = v.index_select(0, idx_tensor)
        else:
            out[k] = v
    return out


def _trim_microbatch_right(
    sub_inputs: dict,
    prompt_len: int,
    full_seq_len: int,
    sub_trim: int,
) -> dict:
    """Bit-exact causal right-trim of completion padding per micro-batch (never touches prompt/audio tokens)."""
    new_len = prompt_len + sub_trim
    if new_len >= full_seq_len:
        return sub_inputs
    trimmed = {}
    for k, v in sub_inputs.items():
        if isinstance(v, torch.Tensor) and v.ndim == 2 and int(v.shape[1]) == full_seq_len:
            trimmed[k] = v[:, :new_len].contiguous()
        else:
            trimmed[k] = v
    return trimmed


def _slice_range(batch_dict: dict, start: int, end: int, total_b: int, *, to_cuda: bool = True) -> dict:
    out = {}
    for k, v in batch_dict.items():
        if isinstance(v, torch.Tensor):
            sub = v[start:end] if (v.ndim > 0 and v.shape[0] == total_b) else v
            out[k] = sub.to("cuda", non_blocking=True) if to_cuda else sub
        else:
            out[k] = v
    return out


class _StepFrozenAudioCacheCtx:
    """Bit-exact step-level cache for 100% frozen audio_tower across generate(), ref_logprobs, and PPO.

    Eliminates 100% of redundant 24-layer Conformer passes in ref_logprobs & PPO (even when mb % G != 0),
    while letting trainable embed_audio LoRA run normally with full autograd gradients.
    """

    def __init__(self, model, enabled: bool = True) -> None:
        self.base_m = model.get_base_model() if hasattr(model, "get_base_model") else model
        self.enabled = bool(enabled)
        self._orig = None
        self._at = None
        self._cache: dict[tuple, list[tuple[torch.Tensor, torch.Tensor, dict]]] = {}
        self._out_type = None
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _row_sig(feat: torch.Tensor, mask: torch.Tensor) -> tuple:
        return (
            tuple(feat.shape),
            int(mask.sum().item()),
            float(feat[0, 0].item()),
            float(feat[-1, -1].item()),
        )

    def __enter__(self):
        if not self.enabled:
            return self
        inner = getattr(self.base_m, "model", None)
        at = getattr(inner, "audio_tower", None) if inner is not None else None
        if at is None:
            return self
        self._at = at
        self._orig = at.forward
        orig = self._orig
        cache = self._cache

        def _cached_at_fwd(input_features: torch.Tensor, input_features_mask: torch.Tensor, **kwargs):
            bsz = int(input_features.shape[0])
            matched_rows: list[dict | None] = [None] * bsz
            miss_idxs: list[int] = []
            # Speed Engine v7: compute all bsz row signatures in 1 batched GPU reduction + 1 D2H transfer
            # (eliminates 3*bsz per-row .item() CUDA pipeline syncs on every generate/ref/PPO call).
            f_shape = tuple(input_features.shape[1:])
            m_sums = input_features_mask.sum(dim=-1).tolist()
            f_head = input_features[:, 0, 0].tolist()
            f_tail = input_features[:, -1, -1].tolist()
            sigs: list[tuple] = [
                (f_shape, int(m_sums[i]), float(f_head[i]), float(f_tail[i])) for i in range(bsz)
            ]
            for i in range(bsz):
                f_i = input_features[i]
                m_i = input_features_mask[i]
                sig = sigs[i]
                found = None
                for cf, cm, cout in cache.get(sig, ()):
                    if torch.equal(cf, f_i) and torch.equal(cm, m_i):
                        found = cout
                        break
                if found is not None:
                    matched_rows[i] = found
                    self.hits += 1
                else:
                    miss_idxs.append(i)
                    self.misses += 1

            if miss_idxs:
                # Deduplicate within missing indices so tiled rollouts compute Conformer once per unique clip.
                uniq_pos: list[int] = []
                miss_to_u: list[int] = []
                for mi in miss_idxs:
                    f_m = input_features[mi]
                    m_m = input_features_mask[mi]
                    u_match = -1
                    for ui, up in enumerate(uniq_pos):
                        if sigs[up] == sigs[mi] and torch.equal(input_features[up], f_m) and torch.equal(input_features_mask[up], m_m):
                            u_match = ui
                            break
                    if u_match < 0:
                        u_match = len(uniq_pos)
                        uniq_pos.append(mi)
                    miss_to_u.append(u_match)
                idx_t = torch.tensor(uniq_pos, dtype=torch.long, device=input_features.device)
                with torch.no_grad():
                    out_u = orig(input_features.index_select(0, idx_t), input_features_mask.index_select(0, idx_t), **kwargs)
                if not hasattr(out_u, "items"):
                    return orig(input_features, input_features_mask, **kwargs)
                self._out_type = type(out_u)
                n_u = len(uniq_pos)
                u_dicts: list[dict] = []
                for ui in range(n_u):
                    rd = {
                        k: (v[ui].detach() if isinstance(v, torch.Tensor) and v.ndim > 0 and v.shape[0] == n_u else v)
                        for k, v in out_u.items()
                    }
                    u_dicts.append(rd)
                    up = uniq_pos[ui]
                    cache.setdefault(sigs[up], []).append(
                        (input_features[up].detach().clone(), input_features_mask[up].detach().clone(), rd)
                    )
                for mi, ui in zip(miss_idxs, miss_to_u, strict=True):
                    matched_rows[mi] = u_dicts[ui]

            assert self._out_type is not None
            first = matched_rows[0]
            assert first is not None
            stacked = {}
            for k, v0 in first.items():
                if isinstance(v0, torch.Tensor):
                    stacked[k] = torch.stack([r[k] for r in matched_rows], dim=0)  # type: ignore[index]
                else:
                    stacked[k] = v0
            return self._out_type(**stacked)

        at.forward = _cached_at_fwd
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._at is not None and self._orig is not None:
            self._at.forward = self._orig
        self._cache.clear()
        self._at = None
        self._orig = None
        return False


class _AudioFeatureDedupCtx:
    """Bit-exact 6x Conformer deduplication when G identical clips are tiled consecutively (generate, ref_lp, PPO)."""

    def __init__(self, model, group_size: int) -> None:
        self.base_m = model.get_base_model() if hasattr(model, "get_base_model") else model
        self.g = int(group_size)
        self._orig = None

    def __enter__(self):
        inner = getattr(self.base_m, "model", None)
        if self.g < 2 or inner is None or not hasattr(inner, "get_audio_features"):
            return self
        orig = inner.get_audio_features
        self._orig = orig
        g = self.g

        def _dedup_gaf(input_features: torch.Tensor, input_features_mask: torch.Tensor, **kwargs):
            bsz = int(input_features.shape[0])
            # Require B//g >= 2 so cuBLAS/cuDNN uses identical batched GEMM kernels (verified 0.0000 diff on CUDA).
            if bsz >= 2 * g and bsz % g == 0 and torch.equal(input_features[0::g], input_features[1::g]):
                out_u = orig(input_features[0::g], input_features_mask[0::g], **kwargs)
                n_u = bsz // g
                if hasattr(out_u, "items"):
                    rep_fields = {
                        k: (v.repeat_interleave(g, dim=0) if isinstance(v, torch.Tensor) and v.ndim > 0 and v.shape[0] == n_u else v)
                        for k, v in out_u.items()
                    }
                    return type(out_u)(**rep_fields)
            return orig(input_features, input_features_mask, **kwargs)

        inner.get_audio_features = _dedup_gaf
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._orig is not None:
            self.base_m.model.get_audio_features = self._orig
            self._orig = None
        return False


class _ShadowLoRAMerger:
    """Zero-drift fast rollout merger: folds PEFT LoRA into base weights for generate(), then bit-exact restores."""

    def __init__(self, peft_model) -> None:
        self.model = peft_model
        self._shadows: list[tuple[object, torch.Tensor]] = []
        total_bytes = 0
        for mod in peft_model.modules():
            if hasattr(mod, "merge") and hasattr(mod, "merged_adapters") and hasattr(mod, "get_base_layer"):
                base = mod.get_base_layer()
                if hasattr(base, "weight") and isinstance(base.weight, torch.Tensor):
                    snap = base.weight.data.detach().clone()
                    self._shadows.append((mod, snap))
                    total_bytes += snap.numel() * snap.element_size()
        self.n_layers = len(self._shadows)
        self.shadow_gb = total_bytes / 1e9

    @contextlib.contextmanager
    def merged_for_generate(self):
        if not self._shadows:
            yield
            return
        self.model.merge_adapter()
        try:
            yield
        finally:
            with torch.no_grad():
                for mod, snap in self._shadows:
                    mod.get_base_layer().weight.data.copy_(snap)
                    if hasattr(mod, "merged_adapters") and isinstance(mod.merged_adapters, list):
                        mod.merged_adapters.clear()


def _prepare_step_batch(
    ds,
    audio_indices: list[int],
    start_cursor: int,
    c_cnt: int,
    processor,
    tone_aug_prob: float,
    step_seed: int,
    *,
    dynamic_mix_prob: float = 0.0,
    solo_all: list[int] | None = None,
    solo_by_spk: dict[str, list[int]] | None = None,
    anti_hallucination: bool = False,
) -> tuple[dict, list[dict], int]:
    """Decode WAVs, optionally synthesize on-the-fly acoustic mixes, silence negatives, or tone shifts on CPU."""
    local_rng = random.Random(step_seed)
    clip_prompts: list[str] = []
    clip_audios: list[np.ndarray] = []
    clip_metas: list[dict] = []
    cur = start_cursor
    n_pool = len(audio_indices)
    can_dyn = bool(dynamic_mix_prob > 0.0 and solo_all and len(solo_all) >= 8 and solo_by_spk is not None)
    default_user_prompt: str | None = None
    _notsofar_scrub_re = re.compile(r"\b(?:filllaugh|fill|unknown|inaudible|pname)\b", re.IGNORECASE)
    for _ in range(c_cnt):
        if anti_hallucination and local_rng.random() < 0.06:
            dur_s = local_rng.uniform(4.0, 14.0)
            n_samp = int(dur_s * TARGET_SR)
            if local_rng.random() < 0.35:
                sil_wav = np.zeros(n_samp, dtype=np.float32)
            else:
                nr = np.random.default_rng(local_rng.randrange(2**31))
                sil_wav = (nr.standard_normal(n_samp).astype(np.float32) * float(local_rng.uniform(0.0008, 0.006)))
            if default_user_prompt is None:
                sample_msgs = [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": BASE_PROMPT}]}]
                default_user_prompt = processor.apply_chat_template(
                    sample_msgs, tokenize=False, add_generation_prompt=True
                )
            clip_prompts.append(default_user_prompt)
            clip_audios.append(np.ascontiguousarray(sil_wav, dtype=np.float32))
            clip_metas.append({"duration_sec": round(dur_s, 2), "segments": [], "source": "silence_neg"})
            continue
        if can_dyn and local_rng.random() < dynamic_mix_prob:
            dyn_res = synthesize_dynamic_rlvr_clip(
                ds,
                solo_all,
                solo_by_spk,
                decode_wav_bytes,
                local_rng,
            )
            if dyn_res is not None:
                dyn_wav, dyn_meta = dyn_res
                if default_user_prompt is None:
                    sample_msgs = [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": BASE_PROMPT}]}]
                    default_user_prompt = processor.apply_chat_template(
                        sample_msgs, tokenize=False, add_generation_prompt=True
                    )
                clip_prompts.append(default_user_prompt)
                clip_audios.append(dyn_wav)
                clip_metas.append(dyn_meta)
                continue
        row = ds[audio_indices[cur % n_pool]]
        cur += 1
        meta = json.loads(row["meta"])
        if anti_hallucination and meta.get("segments"):
            cleaned_segs = []
            for seg in meta["segments"]:
                t_clean = _notsofar_scrub_re.sub(" ", str(seg.get("text", "")))
                t_clean = re.sub(r"\s+", " ", t_clean).strip()
                if t_clean:
                    seg2 = dict(seg)
                    seg2["text"] = t_clean
                    cleaned_segs.append(seg2)
            meta = dict(meta)
            meta["segments"] = cleaned_segs
        msgs = json.loads(row["messages"]) if isinstance(row["messages"], str) else row["messages"]
        user_only = [m for m in msgs if m["role"] != "assistant"]
        prompt_text = processor.apply_chat_template(user_only, tokenize=False, add_generation_prompt=True)
        wav = decode_wav_bytes(row["audios"][0])
        if tone_aug_prob > 0.0 and local_rng.random() < tone_aug_prob:
            wav = augment_clip_intra_speaker_turns(
                wav,
                meta.get("segments", []),
                TARGET_SR,
                local_rng,
                shift_turn_prob=0.45,
            )
        clip_prompts.append(prompt_text)
        clip_audios.append(wav)
        clip_metas.append(meta)

    try:
        uniq_prompt_cpu = processor(
            text=clip_prompts,
            audio=clip_audios,
            return_tensors="pt",
            padding=True,
            pad_to_multiple_of=8,
            add_special_tokens=False,
        )
    except TypeError:
        uniq_prompt_cpu = processor(
            text=clip_prompts,
            audio=clip_audios,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        )
    return dict(uniq_prompt_cpu), clip_metas, cur


def _generate_completions_oom_safe(
    model,
    batch_cpu: dict,
    prompt_len: int,
    pad_id: int,
    gen_kwargs: dict,
    max_chunk_bs: int,
    logits_processor_factory: Callable[[int, dict], LogitsProcessorList] | None = None,
) -> tuple[torch.Tensor, int]:
    """Run model.generate() with automatic chunk-halving on CUDA OOM."""
    total_b = int(batch_cpu["input_ids"].shape[0])
    chunk_bs = max(1, min(max_chunk_bs, total_b))
    first_param = next(model.parameters(), None)
    use_cuda = first_param.is_cuda if first_param is not None else torch.cuda.is_available()
    while True:
        try:
            parts: list[torch.Tensor] = []
            for start in range(0, total_b, chunk_bs):
                end = min(total_b, start + chunk_bs)
                sub_inp = _slice_range(batch_cpu, start, end, total_b, to_cuda=use_cuda)
                call_kwargs = dict(gen_kwargs)
                if logits_processor_factory is not None:
                    call_kwargs["logits_processor"] = logits_processor_factory(start, sub_inp)
                with torch.inference_mode():
                    out = model.generate(**sub_inp, **call_kwargs)
                parts.append(out[:, prompt_len:].cpu())
                del out, sub_inp
            if len(parts) == 1:
                return parts[0], chunk_bs
            max_len = max(p.shape[1] for p in parts)
            merged = torch.full((total_b, max_len), pad_id, dtype=torch.long)
            pos = 0
            for p in parts:
                merged[pos : pos + p.shape[0], : p.shape[1]] = p
                pos += p.shape[0]
            return merged, chunk_bs
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if chunk_bs <= 1:
                raise
            chunk_bs = max(1, chunk_bs // 2)
            sys.stdout.write(f"OOM_RECOVER_GEN new_gen_chunk_bs={chunk_bs}\n")
            sys.stdout.flush()


def _sync_to_hub(api: HfApi | None, hub_repo: str, subdir: str, ckpt_dir: Path, log_path: Path):
    if api is None or not hub_repo:
        return
    try:
        if log_path.exists():
            api.upload_file(
                path_or_fileobj=str(log_path),
                path_in_repo=f"{subdir}/rlvr_metrics.jsonl",
                repo_id=hub_repo,
                repo_type="model",
            )
        api.upload_folder(
            folder_path=str(ckpt_dir),
            path_in_repo=f"{subdir}/latest",
            repo_id=hub_repo,
            repo_type="model",
            ignore_patterns=["resume_state.pt", "optimizer.pt", "scheduler.pt"],
            commit_message=f"Sync RLVR checkpoint {ckpt_dir.name}",
        )
        sys.stdout.write(f"HUB_SYNC_OK repo={hub_repo} path={subdir}/latest ({ckpt_dir.name})\n")
        sys.stdout.flush()
    except Exception as exc:
        sys.stdout.write(f"HUB_SYNC_WARN err={exc}\n")
        sys.stdout.flush()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=str, default="google/gemma-4-E2B-it")
    parser.add_argument("--sft-adapter", type=str, required=True)
    parser.add_argument("--train-parquet-dir", type=str, required=True)
    parser.add_argument("--extra-parquet-dir", type=str, default="")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--clips-per-step", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=6)
    parser.add_argument("--micro-batch-size", type=int, default=8)
    parser.add_argument("--ref-micro-batch-size", type=int, default=16)
    parser.add_argument("--logprob-chunk", type=int, default=128)
    parser.add_argument("--score-workers", type=int, default=8)
    parser.add_argument("--tone-aug-prob", type=float, default=0.35)
    parser.add_argument("--dynamic-mix-prob", type=float, default=0.0)
    parser.add_argument("--fast-merge-gen", action="store_true", default=True)
    parser.add_argument("--no-fast-merge-gen", dest="fast_merge_gen", action="store_false")
    parser.add_argument("--ppo-epochs", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--min-lr-ratio", type=float, default=0.15)
    parser.add_argument("--warmup-steps", type=int, default=12)
    parser.add_argument("--kl-beta", type=float, default=0.035)
    parser.add_argument("--fa-penalty", type=float, default=0.0)
    parser.add_argument("--conf-penalty", type=float, default=0.0)
    parser.add_argument("--smooth-der", action="store_true", default=False)
    parser.add_argument("--clean-mwer-weight", type=float, default=0.0)
    parser.add_argument("--anti-hallucination", action="store_true", default=False)
    parser.add_argument("--freeze-audio-tower", action="store_true", default=False)
    parser.add_argument("--freeze-audio-layer-max", type=int, default=-1)
    parser.add_argument("--restore-audio-layers-from", type=str, default="")
    parser.add_argument("--restore-audio-layer-max", type=int, default=5)
    parser.add_argument("--restore-audio-alpha", type=float, default=1.0)
    parser.add_argument("--bucket-by-duration", action="store_true", default=True)
    parser.add_argument("--no-bucket-by-duration", dest="bucket_by_duration", action="store_false")
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--ple-lora-r", type=int, default=0)
    parser.add_argument("--ple-vocab-size", type=int, default=2048)
    parser.add_argument("--micro-sft-steps", type=int, default=0)
    parser.add_argument("--micro-sft-lr", type=float, default=1.5e-5)
    parser.add_argument("--micro-sft-bs", type=int, default=8)
    parser.add_argument("--micro-sft-grad-accum", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.65)
    parser.add_argument("--greedy-anchor", action="store_true", default=True)
    parser.add_argument("--no-greedy-anchor", dest="greedy_anchor", action="store_false")
    parser.add_argument("--real-meeting-ratio", type=float, default=0.68)
    parser.add_argument("--single-ratio", type=float, default=0.14)
    parser.add_argument("--grad-ckpt", action="store_true", default=None)
    parser.add_argument("--no-grad-ckpt", dest="grad_ckpt", action="store_false")
    parser.add_argument("--save-every", type=int, default=20)
    parser.add_argument("--resume-from", type=str, default="auto")
    parser.add_argument("--hub-sync-repo", type=str, default="")
    parser.add_argument("--hub-sync-subdir", type=str, default="checkpoints/v3_rlvr_h100")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Spawn scoring ProcessPoolExecutor BEFORE touching CUDA so fork stays 100% CUDA-safe and low-RAM.
    score_pool: ProcessPoolExecutor | None = None
    if args.score_workers > 1:
        methods = multiprocessing.get_all_start_methods()
        ctx = multiprocessing.get_context("fork" if "fork" in methods else "spawn")
        score_pool = ProcessPoolExecutor(max_workers=args.score_workers, mp_context=ctx)

    prefetch_pool = ThreadPoolExecutor(max_workers=1)
    try:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        total_vram_gb = (
            torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0.0
        )
        if args.grad_ckpt is None:
            args.grad_ckpt = total_vram_gb < 70.0

        processor = AutoProcessor.from_pretrained(args.base_model)
        processor.tokenizer.padding_side = "left"
        # Dedicated processor for async prefetch thread eliminates tokenizer thread contention with decode().
        prefetch_processor = AutoProcessor.from_pretrained(args.base_model)
        prefetch_processor.tokenizer.padding_side = "left"

        eos_ids = []
        if processor.tokenizer.eos_token_id is not None:
            eos_ids.append(int(processor.tokenizer.eos_token_id))
        turn_id = processor.tokenizer.convert_tokens_to_ids("<turn|>")
        if isinstance(turn_id, int) and turn_id >= 0 and turn_id not in eos_ids:
            eos_ids.append(turn_id)
        pad_id = processor.tokenizer.pad_token_id or 0

        if Path(args.train_parquet_dir).exists():
            ds = load_dataset("parquet", data_files=str(Path(args.train_parquet_dir) / "*.parquet"), split="train")
        else:
            ds = load_dataset(args.train_parquet_dir, split="train")
        if args.extra_parquet_dir:
            base_n = len(ds)
            ds = _load_and_concat_extra_dataset(ds, args.extra_parquet_dir)
            sys.stdout.write(
                f"EXTRA_PARQUET_CONCAT extra={args.extra_parquet_dir} "
                f"base_n={base_n} extra_n={len(ds) - base_n} total_n={len(ds)}\n"
            )
            sys.stdout.flush()

        audio_indices = _build_curriculum_pool(
            ds,
            args.seed,
            args.real_meeting_ratio,
            real_single_ratio=args.single_ratio,
            clips_per_step=args.clips_per_step,
            bucket_by_duration=args.bucket_by_duration,
        )
        sys.stdout.write(
            f"MCAR_DRGRPO_V4_POOL n={len(audio_indices)} / {len(ds)} "
            f"clips_per_step={args.clips_per_step} G={args.group_size} mb={args.micro_batch_size} "
            f"ref_mb={args.ref_micro_batch_size} lp_chunk={args.logprob_chunk} score_workers={args.score_workers} "
            f"tone_aug={args.tone_aug_prob} greedy_anchor={args.greedy_anchor} grad_ckpt={args.grad_ckpt} "
            f"gpu_vram={total_vram_gb:.1f}GB real_ratio={args.real_meeting_ratio} single_ratio={args.single_ratio}\n"
        )
        sys.stdout.flush()

        args.out_dir.mkdir(parents=True, exist_ok=True)
        resume_ckpt: Path | None = None
        if args.resume_from == "auto":
            resume_ckpt = _find_latest_checkpoint(args.out_dir)
        elif args.resume_from and args.resume_from.lower() != "none":
            p = Path(args.resume_from)
            if p.is_dir():
                resume_ckpt = p

        model = load_base_with_sft_and_rl_lora(
            args.base_model,
            args.sft_adapter,
            args.lora_r,
            args.lora_alpha,
            resume_adapter_dir=resume_ckpt,
            freeze_audio_tower=bool(args.freeze_audio_tower),
            freeze_audio_layer_max=int(args.freeze_audio_layer_max),
            restore_audio_layers_from=str(args.restore_audio_layers_from),
            restore_audio_layer_max=int(args.restore_audio_layer_max),
            restore_audio_alpha=float(args.restore_audio_alpha),
        )
        ple_adapter: MaskedPLEAdapter | None = None
        ple_active_ids: list[int] | None = None
        if args.ple_lora_r > 0:
            ple_parent, ple_attr = find_ple_embedding_parent(model)
            base_ple_emb = getattr(ple_parent, ple_attr)
            ple_vocab_total = int(base_ple_emb.weight.shape[0])
            ple_ckpt_path = (resume_ckpt / "ple_adapter.pt") if resume_ckpt is not None else None
            if ple_ckpt_path is not None and ple_ckpt_path.is_file():
                ple_state = torch.load(ple_ckpt_path, map_location="cpu", weights_only=False)
                ple_r = int(ple_state["r"])
                ple_scale = float(ple_state.get("ple_scale", 1.0))
                ple_active_ids = [int(x) for x in ple_state["active_ids"]]
                ple_adapter = attach_ple_adapter(model, active_ids=ple_active_ids, r=ple_r, ple_scale=ple_scale)
                ple_adapter.load_checkpoint_state(ple_state)
                sys.stdout.write(
                    f"HOT_RESUME_PLE_ADAPTER from={ple_ckpt_path} active_vocab={len(ple_active_ids)}/{ple_vocab_total} "
                    f"r={ple_r}\n"
                )
                sys.stdout.flush()
            else:
                ple_active_ids = collect_ple_active_ids(
                    processor.tokenizer,
                    ds,
                    vocab_size=ple_vocab_total,
                    ple_vocab_size=args.ple_vocab_size,
                    pad_id=pad_id,
                    audio_indices=audio_indices,
                )
                ple_adapter = attach_ple_adapter(model, active_ids=ple_active_ids, r=args.ple_lora_r, ple_scale=1.0)
                n_ple_params = sum(p.numel() for p in ple_adapter.trainable_parameters())
                sys.stdout.write(
                    f"ATTACHED_MASKED_PLE_ADAPTER active_vocab={len(ple_active_ids)}/{ple_vocab_total} "
                    f"r={args.ple_lora_r} trainable_params={n_ple_params}\n"
                )
                sys.stdout.flush()

        cur_grad_ckpt = bool(args.grad_ckpt)
        input_grads_enabled = False
        cur_mb = max(1, int(args.micro_batch_size))
        cur_ref_mb = max(1, int(args.ref_micro_batch_size))
        cur_lp_chunk = max(16, int(args.logprob_chunk))
        cur_gen_chunk_bs = max(1, args.clips_per_step * args.group_size)

        if args.micro_sft_steps > 0 and resume_ckpt is None:
            sft_tone_prob = 0.25 if args.tone_aug_prob > 0.0 else 0.0
            final_sft_loss = _run_micro_sft_warmstart(
                model,
                ple_adapter,
                ds,
                prefetch_processor,
                prefetch_pool,
                steps=int(args.micro_sft_steps),
                lr=float(args.micro_sft_lr),
                bs=int(args.micro_sft_bs),
                grad_accum=int(args.micro_sft_grad_accum),
                grad_ckpt=cur_grad_ckpt,
                logprob_chunk=cur_lp_chunk,
                tone_aug_prob=sft_tone_prob,
                seed=args.seed,
            )
            # CRITICAL: fold Micro-SFT LoRA + PLE into base in-memory BEFORE RLVR so disable_adapter() KL reference
            # is the post-Micro-SFT model (not the pre-SFT base weights).
            model, ple_adapter = merge_and_reattach_adapters(
                model,
                ple_adapter,
                lora_r=args.lora_r,
                lora_alpha=args.lora_alpha,
                ple_lora_r=args.ple_lora_r,
                ple_active_ids=ple_active_ids,
                freeze_audio_tower=bool(args.freeze_audio_tower),
            )
            input_grads_enabled = False
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            sys.stdout.write(
                f"MICRO_SFT_MERGED_FOR_RLVR steps={args.micro_sft_steps} final_loss={final_sft_loss:.4f}\n"
            )
            sys.stdout.flush()

        if cur_grad_ckpt and hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
            input_grads_enabled = True
        optim, trainable_params = _build_trainable_optim(model, ple_adapter, lr=args.lr)

        def lr_lambda(cur_step: int) -> float:
            if cur_step < args.warmup_steps:
                return float(cur_step + 1) / float(max(1, args.warmup_steps))
            progress = float(cur_step - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
            progress = min(1.0, max(0.0, progress))
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return args.min_lr_ratio + (1.0 - args.min_lr_ratio) * cosine

        scheduler = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda)

        start_step = 1
        cursor = 0
        best_rolling_rew = -1e9
        hist_rew, hist_wer, hist_der, hist_cnt, hist_burst = [], [], [], [], []
        hist_g_wer, hist_g_der = [], []
        hist_awer, hist_gap = [], []

        if resume_ckpt is not None and (resume_ckpt / "resume_state.pt").is_file():
            st = torch.load(resume_ckpt / "resume_state.pt", map_location="cpu", weights_only=False)
            saved_pgs = len(st["optimizer"].get("param_groups", []))
            if saved_pgs == len(optim.param_groups):
                optim.load_state_dict(st["optimizer"])
                scheduler.load_state_dict(st["scheduler"])
            else:
                sys.stdout.write(
                    f"HOT_RESUME_OPTIM_SKIPPED saved_groups={saved_pgs} cur_groups={len(optim.param_groups)}\n"
                )
                sys.stdout.flush()
                for _ in range(int(st["step"])):
                    scheduler.step()
            start_step = int(st["step"]) + 1
            cursor = int(st["cursor"])
            best_rolling_rew = float(st.get("best_rolling_rew", -1e9))
            hist_rew = list(st.get("hist_rew", []))
            hist_wer = list(st.get("hist_wer", []))
            hist_der = list(st.get("hist_der", []))
            hist_cnt = list(st.get("hist_cnt", []))
            hist_burst = list(st.get("hist_burst", []))
            hist_g_wer = list(st.get("hist_g_wer", []))
            hist_g_der = list(st.get("hist_g_der", []))
            hist_awer = list(st.get("hist_awer", []))
            hist_gap = list(st.get("hist_gap", []))
            if "py_rng" in st:
                random.setstate(st["py_rng"])
            if "np_rng" in st:
                np.random.set_state(st["np_rng"])
            if "torch_rng" in st:
                torch.set_rng_state(st["torch_rng"])
            sys.stdout.write(
                f"HOT_RESUME_STATE_LOADED step={start_step - 1} cursor={cursor} best_rew={best_rolling_rew:.3f}\n"
            )
            sys.stdout.flush()

        hub_api = HfApi() if args.hub_sync_repo else None
        log_path = args.out_dir / "rlvr_metrics.jsonl"
        t0 = time.time()

        solo_all: list[int] = []
        solo_by_spk: dict[str, list[int]] = {}
        if args.dynamic_mix_prob > 0.0:
            solo_all, solo_by_spk = build_solo_index(ds)
            n_multi_spk = sum(1 for v in solo_by_spk.values() if len(v) >= 2)
            sys.stdout.write(
                f"ONLINE_DYNAMIC_MIXER_READY prob={args.dynamic_mix_prob:.2f} "
                f"solo_clips={len(solo_all)} unique_speakers={len(solo_by_spk)} multi_turn_spks={n_multi_spk}\n"
            )
            sys.stdout.flush()

        shadow_merger: _ShadowLoRAMerger | None = None
        if args.fast_merge_gen and total_vram_gb >= 70.0:
            shadow_merger = _ShadowLoRAMerger(model)
            sys.stdout.write(
                f"FAST_MERGE_GEN_READY layers={shadow_merger.n_layers} "
                f"shadow_vram={shadow_merger.shadow_gb:.2f}GB (bit-exact zero drift)\n"
            )
            sys.stdout.flush()

        c_cnt = args.clips_per_step
        g = args.group_size
        prefetch_fut = None
        if start_step <= args.steps:
            prefetch_fut = prefetch_pool.submit(
                _prepare_step_batch,
                ds,
                audio_indices,
                cursor,
                c_cnt,
                prefetch_processor,
                args.tone_aug_prob,
                args.seed * 1_000_003 + start_step,
                dynamic_mix_prob=args.dynamic_mix_prob,
                solo_all=solo_all,
                solo_by_spk=solo_by_spk,
                anti_hallucination=bool(args.anti_hallucination),
            )

        for step in range(start_step, args.steps + 1):
            t_step_start = time.time()
            assert prefetch_fut is not None
            uniq_prompt_cpu, clip_metas, cursor = prefetch_fut.result()
            if step < args.steps:
                prefetch_fut = prefetch_pool.submit(
                    _prepare_step_batch,
                    ds,
                    audio_indices,
                    cursor,
                    c_cnt,
                    prefetch_processor,
                    args.tone_aug_prob,
                    args.seed * 1_000_003 + step + 1,
                    dynamic_mix_prob=args.dynamic_mix_prob,
                    solo_all=solo_all,
                    solo_by_spk=solo_by_spk,
                    anti_hallucination=bool(args.anti_hallucination),
                )
            else:
                prefetch_fut = None

            uniq_plen = int(uniq_prompt_cpu["input_ids"].shape[1])

            # Disable gradient checkpointing during rollout generation so KV cache runs at full speed.
            if cur_grad_ckpt:
                model.gradient_checkpointing_disable()
            model.eval()
            model.config.use_cache = True

            all_metas_flat: list[dict] = []
            for ci in range(c_cnt):
                for _ in range(g):
                    all_metas_flat.append(clip_metas[ci])

            t_gen0 = time.time()
            rep_cpu = _repeat_batch(uniq_prompt_cpu, g, batch_dim=c_cnt)
            step_audio_cache = _StepFrozenAudioCacheCtx(model, enabled=bool(args.freeze_audio_tower))
            step_audio_cache.__enter__()
            merge_ctx = shadow_merger.merged_for_generate() if shadow_merger is not None else contextlib.nullcontext()
            with merge_ctx, _AudioFeatureDedupCtx(model, g):
                if args.greedy_anchor and g >= 2:
                    mixed_proc_factory = make_greedy_anchor_processor_factory(
                        group_size=g,
                        temperature=args.temperature,
                        top_p=0.95,
                        anchor_repetition_penalty=1.03 if args.anti_hallucination else 1.10,
                        sample_repetition_penalty=1.04 if args.anti_hallucination else 1.08,
                        fast_topk_cap=256,
                        in_place=True,
                    )
                    comp_ids_cpu, cur_gen_chunk_bs = _generate_completions_oom_safe(
                        model,
                        rep_cpu,
                        uniq_plen,
                        pad_id,
                        {
                            "max_new_tokens": args.max_new_tokens,
                            "do_sample": True,
                            "temperature": 1.0,
                            "top_p": 1.0,
                            "top_k": 0,
                            "repetition_penalty": 1.0,
                            "eos_token_id": eos_ids,
                        },
                        max_chunk_bs=cur_gen_chunk_bs,
                        logits_processor_factory=mixed_proc_factory,
                    )
                else:
                    comp_ids_cpu, cur_gen_chunk_bs = _generate_completions_oom_safe(
                        model,
                        rep_cpu,
                        uniq_plen,
                        pad_id,
                        {
                            "max_new_tokens": args.max_new_tokens,
                            "do_sample": True,
                            "temperature": args.temperature,
                            "top_p": 0.95,
                            "repetition_penalty": 1.08,
                            "eos_token_id": eos_ids,
                        },
                        max_chunk_bs=cur_gen_chunk_bs,
                    )
            del rep_cpu
            gen_s = time.time() - t_gen0

            t_score0 = time.time()
            total_b = c_cnt * g
            decoded_texts = processor.batch_decode(comp_ids_cpu, skip_special_tokens=True)
            fa_pen = float(args.fa_penalty)
            conf_pen = float(args.conf_penalty)
            s_der = bool(args.smooth_der)
            c_mwer = float(args.clean_mwer_weight)
            anti_h = bool(args.anti_hallucination)
            score_items = [(t, m, fa_pen, conf_pen, s_der, c_mwer, anti_h) for t, m in zip(decoded_texts, all_metas_flat, strict=True)]
            scored = score_rollouts_parallel(score_items, pool=score_pool, max_workers=args.score_workers)
            rewards = [r for r, _st in scored]
            stats_list = [st for _r, st in scored]
            greedy_stats = [stats_list[i] for i in range(0, total_b, g)] if args.greedy_anchor else []
            score_s = time.time() - t_score0

            rew_mat = np.array(rewards, dtype=np.float32).reshape(c_cnt, g)
            hist_rew.append(float(rew_mat.mean()))
            hist_wer.append(float(np.mean([s["cp_wer"] for s in stats_list])))
            hist_der.append(float(np.mean([s["der"] for s in stats_list])))
            hist_cnt.append(float(np.mean([s["count_exact"] for s in stats_list])))
            hist_burst.append(float(np.mean([s["max_burst"] for s in stats_list])))
            hist_awer.append(float(np.mean([s["agnostic_wer"] for s in stats_list])))
            hist_gap.append(float(np.mean([s["spk_attr_gap"] for s in stats_list])))
            if greedy_stats:
                hist_g_wer.append(float(np.mean([s["cp_wer"] for s in greedy_stats])))
                hist_g_der.append(float(np.mean([s["der"] for s in greedy_stats])))

            adv_mat = np.zeros_like(rew_mat)
            active_clip_indices: list[int] = []
            for ci in range(c_cnt):
                std = float(rew_mat[ci].std())
                if std >= 1e-3:
                    # Dr.GRPO: unnormalized mean-centered group advantage (no std difficulty bias).
                    adv_mat[ci] = rew_mat[ci] - rew_mat[ci].mean()
                    active_clip_indices.append(ci)

            if not active_clip_indices or comp_ids_cpu.shape[1] == 0:
                step_audio_cache.__exit__(None, None, None)
                scheduler.step()
                if step % 5 == 0:
                    sys.stdout.write(
                        f"[step {step}/{args.steps}] skipped(zero-var) rew={np.mean(hist_rew[-5:]):.3f} "
                        f"cpWER={np.mean(hist_wer[-5:]) * 100:.1f}% DER={np.mean(hist_der[-5:]) * 100:.1f}%\n"
                    )
                    sys.stdout.flush()
                del uniq_prompt_cpu, comp_ids_cpu
                continue

            # Filter to active clips ONLY before computing ref/old logprobs & PPO backward!
            n_active_clips = len(active_clip_indices)
            active_b = n_active_clips * g
            active_row_t = torch.tensor([ci * g + gi for ci in active_clip_indices for gi in range(g)], dtype=torch.long)

            comp_ids_active = comp_ids_cpu.index_select(0, active_row_t)
            comp_mask_active = build_completion_mask(comp_ids_active, eos_ids, pad_id)
            nz_cols = torch.nonzero(comp_mask_active.any(dim=0), as_tuple=False)
            trim_len = int(nz_cols[-1].item()) + 1 if nz_cols.numel() > 0 else 1
            comp_ids_active = comp_ids_active[:, :trim_len].contiguous()
            comp_mask_active = comp_mask_active[:, :trim_len].contiguous()

            # Speed Engine v6: bit-exact length-bucket sort of active clips so each ref/PPO microbatch
            # groups clips of nearly identical completion length -> _trim_microbatch_right cuts 30-45% padding!
            if n_active_clips > 1:
                clip_max_lens = comp_mask_active.view(n_active_clips, g, -1).sum(dim=-1).max(dim=1).values
                order_clips = torch.argsort(clip_max_lens, stable=True).tolist()
                active_clip_indices = [active_clip_indices[i] for i in order_clips]
                row_perm = torch.tensor([i * g + gi for i in order_clips for gi in range(g)], dtype=torch.long)
                comp_ids_active = comp_ids_active.index_select(0, row_perm).contiguous()
                comp_mask_active = comp_mask_active.index_select(0, row_perm).contiguous()
            active_clip_t = torch.tensor(active_clip_indices, dtype=torch.long)

            gen_tokens_total = int(build_completion_mask(comp_ids_cpu, eos_ids, pad_id).sum().item())

            uniq_active_cpu = _slice_batch(uniq_prompt_cpu, active_clip_t, batch_dim=c_cnt)
            prompt_cpu = _repeat_batch(uniq_active_cpu, g, batch_dim=n_active_clips)
            prompt_len = uniq_plen
            full_ids_cpu = torch.cat([prompt_cpu["input_ids"], comp_ids_active], dim=1)
            full_attn_cpu = torch.cat([prompt_cpu["attention_mask"], comp_mask_active.long()], dim=1)
            full_cpu = dict(prompt_cpu)
            full_cpu["input_ids"] = full_ids_cpu
            full_cpu["attention_mask"] = full_attn_cpu
            adv_flat_cpu = torch.tensor(adv_mat[active_clip_indices].reshape(-1), dtype=torch.float32)

            model.config.use_cache = False
            norm_len = float(max(64, args.max_new_tokens))

            t_ppo0 = time.time()
            # Precompute reference-policy logprobs in inference_mode with OOM self-healing.
            # old_lp is reused bit-exact from ppo_ep == 0 (pol_lp.detach()), eliminating a redundant forward pass.
            model.eval()
            while True:
                ref_mb = max(1, min(cur_ref_mb, active_b))
                ref_lps_cpu: list[torch.Tensor] = []
                try:
                    for start in range(0, active_b, ref_mb):
                        end = min(active_b, start + ref_mb)
                        sub_mask_cpu = comp_mask_active[start:end]
                        nz_sub = torch.nonzero(sub_mask_cpu.any(dim=0), as_tuple=False)
                        sub_trim = int(nz_sub[-1].item()) + 1 if nz_sub.numel() > 0 else 1
                        sub_inputs = _slice_range(full_cpu, start, end, active_b, to_cuda=True)
                        sub_inputs = _trim_microbatch_right(sub_inputs, prompt_len, prompt_len + trim_len, sub_trim)
                        sub_comp = comp_ids_active[start:end, :sub_trim].to("cuda", non_blocking=True)
                        sub_mask_ref = sub_mask_cpu[:, :sub_trim].to("cuda", non_blocking=True)
                        with torch.inference_mode():
                            ple_disable_ctx = (
                                ple_adapter.disabled() if ple_adapter is not None else contextlib.nullcontext()
                            )
                            with model.disable_adapter(), ple_disable_ctx, _AudioFeatureDedupCtx(model, g):
                                lp_chunk = per_token_logprobs(
                                    model,
                                    sub_inputs,
                                    prompt_len,
                                    sub_comp,
                                    chunk_size=cur_lp_chunk,
                                    completion_mask=sub_mask_ref,
                                ).cpu()
                        if sub_trim < trim_len:
                            lp_padded = torch.zeros((end - start, trim_len), dtype=lp_chunk.dtype)
                            lp_padded[:, :sub_trim] = lp_chunk
                            ref_lps_cpu.append(lp_padded)
                        else:
                            ref_lps_cpu.append(lp_chunk)
                        del sub_inputs, sub_comp, sub_mask_ref, lp_chunk
                    break
                except torch.cuda.OutOfMemoryError:
                    ref_lps_cpu.clear()
                    torch.cuda.empty_cache()
                    if cur_ref_mb <= 1 and cur_lp_chunk <= 32:
                        raise
                    cur_ref_mb = max(1, cur_ref_mb // 2)
                    cur_lp_chunk = max(32, cur_lp_chunk // 2)
                    sys.stdout.write(f"OOM_RECOVER_REF new_ref_mb={cur_ref_mb} new_lp_chunk={cur_lp_chunk}\n")
                    sys.stdout.flush()

            ref_lp_all_cpu = torch.cat(ref_lps_cpu, dim=0)
            del ref_lps_cpu

            if cur_grad_ckpt:
                if not input_grads_enabled and hasattr(model, "enable_input_require_grads"):
                    model.enable_input_require_grads()
                    input_grads_enabled = True
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

            total_loss_val = 0.0
            total_kl_val = 0.0
            grad_norm = 0.0
            n_ppo_ep = max(1, args.ppo_epochs)
            old_lp_all_cpu: torch.Tensor | None = None
            for ppo_ep in range(n_ppo_ep):
                while True:
                    mb = max(1, min(cur_mb, active_b))
                    optim.zero_grad(set_to_none=True)
                    ep_loss = 0.0
                    ep_kl = 0.0
                    old_lp_chunks: list[torch.Tensor] | None = [] if (ppo_ep == 0 and n_ppo_ep > 1) else None
                    try:
                        for start in range(0, active_b, mb):
                            end = min(active_b, start + mb)
                            sub_mask_cpu = comp_mask_active[start:end]
                            nz_sub = torch.nonzero(sub_mask_cpu.any(dim=0), as_tuple=False)
                            sub_trim = int(nz_sub[-1].item()) + 1 if nz_sub.numel() > 0 else 1
                            sub_inputs = _slice_range(full_cpu, start, end, active_b, to_cuda=True)
                            sub_inputs = _trim_microbatch_right(sub_inputs, prompt_len, prompt_len + trim_len, sub_trim)
                            sub_comp = comp_ids_active[start:end, :sub_trim].to("cuda", non_blocking=True)
                            sub_mask = sub_mask_cpu[:, :sub_trim].to("cuda", non_blocking=True)
                            sub_adv = adv_flat_cpu[start:end].to("cuda", non_blocking=True).unsqueeze(1)
                            ref_lp = ref_lp_all_cpu[start:end, :sub_trim].to("cuda", non_blocking=True)

                            model.train()
                            with _AudioFeatureDedupCtx(model, g):
                                pol_lp = per_token_logprobs(
                                    model,
                                    sub_inputs,
                                    prompt_len,
                                    sub_comp,
                                    chunk_size=cur_lp_chunk,
                                    completion_mask=sub_mask,
                                )
                            if ppo_ep == 0:
                                old_lp = pol_lp.detach()
                                if old_lp_chunks is not None:
                                    if sub_trim < trim_len:
                                        olp_pad = torch.zeros((end - start, trim_len), dtype=old_lp.dtype)
                                        olp_pad[:, :sub_trim] = old_lp.cpu()
                                        old_lp_chunks.append(olp_pad)
                                    else:
                                        old_lp_chunks.append(old_lp.cpu())
                            else:
                                assert old_lp_all_cpu is not None
                                old_lp = old_lp_all_cpu[start:end, :sub_trim].to("cuda", non_blocking=True)

                            weight_scale = float(end - start) / float(active_b)
                            mb_loss, mb_kl = compute_grpo_ppo_loss(
                                pol_lp,
                                old_lp,
                                ref_lp,
                                sub_adv,
                                sub_mask,
                                clip_eps=args.clip_eps,
                                kl_beta=args.kl_beta,
                                norm_len=norm_len,
                                weight_scale=weight_scale,
                            )
                            mb_loss.backward()

                            ep_loss += float(mb_loss.item())
                            ep_kl += mb_kl
                            del (
                                sub_inputs,
                                sub_comp,
                                sub_mask,
                                sub_adv,
                                ref_lp,
                                pol_lp,
                                old_lp,
                                mb_loss,
                            )

                        if ppo_ep == 0 and old_lp_chunks is not None:
                            old_lp_all_cpu = torch.cat(old_lp_chunks, dim=0)
                            old_lp_chunks.clear()

                        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0))
                        optim.step()
                        total_loss_val = ep_loss
                        total_kl_val = ep_kl
                        break
                    except torch.cuda.OutOfMemoryError:
                        if old_lp_chunks is not None:
                            old_lp_chunks.clear()
                        optim.zero_grad(set_to_none=True)
                        torch.cuda.empty_cache()
                        if cur_grad_ckpt and cur_mb <= 1 and cur_lp_chunk <= 32:
                            raise
                        if not cur_grad_ckpt:
                            cur_grad_ckpt = True
                            if not input_grads_enabled and hasattr(model, "enable_input_require_grads"):
                                model.enable_input_require_grads()
                                input_grads_enabled = True
                            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                            if cur_mb >= g and cur_mb % g != 0:
                                cur_mb = max(g, (cur_mb // g) * g)
                            if cur_ref_mb >= g and cur_ref_mb % g != 0:
                                cur_ref_mb = max(g, (cur_ref_mb // g) * g)
                        else:
                            cur_mb = max(g, ((cur_mb // 2) // g) * g) if cur_mb > g else max(1, cur_mb // 2)
                            cur_ref_mb = max(g if cur_mb >= g else 1, min(cur_ref_mb, cur_mb * 2))
                            cur_lp_chunk = max(32, cur_lp_chunk // 2)
                        sys.stdout.write(
                            f"OOM_RECOVER_PPO grad_ckpt={cur_grad_ckpt} new_mb={cur_mb} "
                            f"new_ref_mb={cur_ref_mb} new_lp_chunk={cur_lp_chunk}\n"
                        )
                        sys.stdout.flush()

            step_audio_cache.__exit__(None, None, None)
            ppo_s = time.time() - t_ppo0
            scheduler.step()
            cur_lr = float(scheduler.get_last_lr()[0])

            del (
                full_cpu,
                prompt_cpu,
                uniq_active_cpu,
                uniq_prompt_cpu,
                full_ids_cpu,
                full_attn_cpu,
                comp_ids_cpu,
                comp_ids_active,
                comp_mask_active,
                ref_lp_all_cpu,
                old_lp_all_cpu,
            )

            step_s = max(1e-3, time.time() - t_step_start)
            clips_per_sec = float(c_cnt) / step_s
            tok_per_sec = float(gen_tokens_total) / step_s
            peak_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
            step_awer = float(np.mean([s["agnostic_wer"] for s in stats_list]))
            step_gap = float(np.mean([s["spk_attr_gap"] for s in stats_list]))
            rec = {
                "step": step,
                "clips_seen": step * c_cnt,
                "active_groups": n_active_clips,
                "lr": round(cur_lr, 8),
                "grad_norm": round(grad_norm, 4),
                "reward_mean": round(float(rew_mat.mean()), 4),
                "reward_max": round(float(rew_mat.max()), 4),
                "cp_wer": round(float(np.mean([s["cp_wer"] for s in stats_list])), 4),
                "tcp_wer": round(float(np.mean([s["tcp_wer"] for s in stats_list])), 4),
                "agnostic_wer": round(step_awer, 4),
                "spk_attr_gap": round(step_gap, 4),
                "der": round(float(np.mean([s["der"] for s in stats_list])), 4),
                "greedy_cp_wer": round(float(np.mean([s["cp_wer"] for s in greedy_stats])), 4) if greedy_stats else None,
                "greedy_der": round(float(np.mean([s["der"] for s in greedy_stats])), 4) if greedy_stats else None,
                "count_exact": round(float(np.mean([s["count_exact"] for s in stats_list])), 4),
                "max_burst": round(float(np.mean([s["max_burst"] for s in stats_list])), 2),
                "kl": round(total_kl_val, 5),
                "loss": round(total_loss_val, 4),
                "vram_gb": round(peak_gb, 2),
                "peak_vram_gb": round(peak_gb, 2),
                "clips_per_sec": round(clips_per_sec, 3),
                "tok_per_sec": round(tok_per_sec, 1),
                "gen_s": round(gen_s, 2),
                "score_s": round(score_s, 2),
                "ppo_s": round(ppo_s, 2),
                "cur_mb": cur_mb,
                "cur_ref_mb": cur_ref_mb,
                "grad_ckpt": cur_grad_ckpt,
                "elapsed_sec": round(time.time() - t0, 1),
            }
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")

            if step % 5 == 0 or step <= 3 or step == start_step:
                line = format_step_log(
                    step=step,
                    total_steps=args.steps,
                    clips_seen=step * c_cnt,
                    rew=float(np.mean(hist_rew[-5:])),
                    cp_wer=float(np.mean(hist_wer[-5:])),
                    der=float(np.mean(hist_der[-5:])),
                    g_wer=float(np.mean(hist_g_wer[-5:])) if hist_g_wer else None,
                    g_der=float(np.mean(hist_g_der[-5:])) if hist_g_der else None,
                    cnt=float(np.mean(hist_cnt[-5:])),
                    burst=float(np.mean(hist_burst[-5:])),
                    kl=rec["kl"],
                    lr=cur_lr,
                    vram_gb=peak_gb,
                    elapsed_sec=rec["elapsed_sec"],
                    agnostic_wer=float(np.mean(hist_awer[-5:])),
                    spk_attr_gap=float(np.mean(hist_gap[-5:])),
                    clips_per_sec=clips_per_sec,
                    gen_s=gen_s,
                    ppo_s=ppo_s,
                )
                sys.stdout.write(line + "\n")
                sys.stdout.flush()

            # Rolling best-checkpoint tracker (after warmup).
            if step >= max(15, args.warmup_steps) and len(hist_rew) >= 10:
                rolling_rew = float(np.mean(hist_rew[-10:]))
                if rolling_rew > best_rolling_rew:
                    best_rolling_rew = rolling_rew
                    best_dir = args.out_dir / "best_adapter"
                    model.save_pretrained(best_dir)
                    _sanitize_adapter_card(best_dir, args.base_model)
                    if ple_adapter is not None:
                        torch.save(ple_adapter.checkpoint_state(), best_dir / "ple_adapter.pt")
                    (best_dir / "best_meta.json").write_text(
                        json.dumps({"step": step, "rolling_rew_10": round(best_rolling_rew, 4)}, indent=2),
                        encoding="utf-8",
                    )

            if step % args.save_every == 0 or step == args.steps:
                ckpt = args.out_dir / f"step-{step}"
                model.save_pretrained(ckpt)
                _sanitize_adapter_card(ckpt, args.base_model)
                if ple_adapter is not None:
                    torch.save(ple_adapter.checkpoint_state(), ckpt / "ple_adapter.pt")
                torch.save(
                    {
                        "step": step,
                        "cursor": cursor,
                        "best_rolling_rew": best_rolling_rew,
                        "optimizer": optim.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "hist_rew": hist_rew[-50:],
                        "hist_wer": hist_wer[-50:],
                        "hist_der": hist_der[-50:],
                        "hist_cnt": hist_cnt[-50:],
                        "hist_burst": hist_burst[-50:],
                        "hist_g_wer": hist_g_wer[-50:],
                        "hist_g_der": hist_g_der[-50:],
                        "hist_awer": hist_awer[-50:],
                        "hist_gap": hist_gap[-50:],
                        "py_rng": random.getstate(),
                        "np_rng": np.random.get_state(),
                        "torch_rng": torch.get_rng_state(),
                    },
                    ckpt / "resume_state.pt",
                )
                all_steps = sorted(
                    [p for p in args.out_dir.glob("step-*") if p.is_dir()],
                    key=lambda p: int(p.name.split("-")[-1]),
                )
                for old_ckpt in all_steps[:-2]:
                    shutil.rmtree(old_ckpt, ignore_errors=True)
                sys.stdout.write(f"CHECKPOINT_SAVED step={step} dir={ckpt}\n")
                sys.stdout.flush()
                _sync_to_hub(hub_api, args.hub_sync_repo, args.hub_sync_subdir, ckpt, log_path)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        merged_dir = args.out_dir / "merged_final"
        if ple_adapter is not None:
            ple_adapter.merge_into_base()
            sys.stdout.write(f"MERGED_MASKED_PLE_ADAPTER active_vocab={int(ple_adapter.active_ids.numel())}\n")
            sys.stdout.flush()
        merged = model.merge_and_unload()
        merged.save_pretrained(merged_dir)
        processor.save_pretrained(merged_dir)
        sys.stdout.write(f"RLVR_COMPLETE_OK saved={merged_dir}\n")
        sys.stdout.flush()
    finally:
        prefetch_pool.shutdown(wait=False)
        if score_pool is not None:
            score_pool.shutdown(wait=False)


if __name__ == "__main__":
    main()
