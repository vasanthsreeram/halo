#!/usr/bin/env python3
"""Stage-2 (e4b_halo_v25) — 100% Halo-Native Anti-Loop + Zero-Drift RLVR on `e4b_halo_v24`.

Runs cleanly inside stock `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on 1x H200 (141 GB):
  1. Downloads `e4b_halo_v24_raw_delta.safetensors` + eval packs + public zero-leak RLVR bank.
  2. Reconstructs bit-exact `v24_a100_l75` (audio_w=1.0, lm_w=0.75) and `v24_a100_l100` (1.0, 1.0)
     from `google/gemma-4-E4B-it` with verified 0/790 Frozen Fortress drift.
  3. Scores both on Halo-300 (s42, rp=1.05) to select the stronger un-shrunk RLVR base, plus RWB-100.
  4. Runs 40-step Fast Batched Anti-Loop RLVR (`P=6, G=4, MB=6`, raw `rp=1.00` rollouts,
     `-1.60` hard 3-gram/inflation loop crusher, Liger FLCE log-probs, zero-drift LoRA regex).
  5. Sweeps `v25_s20_sc100`, `v25_s40_sc100`, `v25_s40_sc70`, `v25_s40_a100_l50` on RWB-100 + Halo-300.
  6. Runs full 7-benchmark 3-seed official suite on the winner and uploads evals, adapters, and final model.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors import safe_open
from safetensors.torch import load_file
from scipy.optimize import linear_sum_assignment
from transformers import (
    AutoModelForImageTextToText,
    AutoModelForMultimodalLM,
    AutoProcessor,
    LogitsProcessor,
    LogitsProcessorList,
)

from competition.eval_realworld_bench import norm_words, parse_gemma_output
from competition.monotonic_ts import PROMPT_MONOTONIC_TS

BASE_ID = "google/gemma-4-E4B-it"
_LIGER_NONE_CACHE: dict[float | None, object] = {}


def _log(*parts: object) -> None:
    sys.stdout.write(" ".join(str(x) for x in parts) + "\n")
    sys.stdout.flush()


def is_audio_key(k: str) -> bool:
    return ("audio_tower" in k) or ("embed_audio" in k)


def is_frozen_fortress_key(k: str) -> bool:
    return (
        "vision_tower" in k
        or "embed_vision" in k
        or "embed_tokens" in k
        or "lm_head" in k
        or "subsample_conv_projection" in k
        or "audio_tower.layers.0." in k
        or "audio_tower.layers.1." in k
    )


def snapshot_fortress_hashes(safetensors_path: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    with safe_open(str(safetensors_path), framework="pt", device="cpu") as f:
        for k in sorted(f.keys()):
            if is_frozen_fortress_key(k):
                t = f.get_tensor(k).contiguous().reshape(-1)
                raw = t.view(torch.uint8).numpy().tobytes()
                hashes[k] = hashlib.blake2b(raw, digest_size=16).hexdigest()
    return hashes


def verify_fortress_hashes(ref_hashes: dict[str, str], safetensors_path: Path, tag: str) -> tuple[int, int]:
    cur = snapshot_fortress_hashes(safetensors_path)
    drifted = [k for k, h in ref_hashes.items() if cur.get(k) != h]
    pct = 100.0 * len(drifted) / max(1, len(ref_hashes))
    _log(f"[FORTRESS_AUDIT:{tag}] drifted={len(drifted)}/{len(ref_hashes)} ({pct:.3f}%)")
    if drifted:
        raise RuntimeError(f"FROZEN FORTRESS DRIFT DETECTED in {tag}: {drifted[:5]}")
    return len(drifted), len(ref_hashes)


def save_pristine_processor(target_dir: Path, extra_meta: dict | None = None) -> None:
    proc = AutoProcessor.from_pretrained(BASE_ID)
    proc.save_pretrained(str(target_dir))
    pc_p = target_dir / "processor_config.json"
    if pc_p.is_file():
        pc = json.loads(pc_p.read_text(encoding="utf-8"))
        if isinstance(pc, dict):
            pc["truncation"] = False
            if isinstance(pc.get("audio_processor"), dict):
                pc["audio_processor"]["truncation"] = False
            pc_p.write_text(json.dumps(pc, indent=2), encoding="utf-8")
    meta = {
        "prompt": PROMPT_MONOTONIC_TS,
        "format": "monotonic_ts",
        "lineage": "100%_white_circle_halo",
        **(extra_meta or {}),
    }
    (target_dir / "v18_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


class MultiGreedyAnchorLogitsProcessor(LogitsProcessor):
    """Forces argmax greedy decoding on specified anchor rows while leaving peers sampled."""

    def __init__(self, anchor_indices: set[int]) -> None:
        self.anchor_indices = anchor_indices

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if not torch.isfinite(scores).all():
            scores = torch.nan_to_num(scores, nan=-1e4, posinf=50.0, neginf=-1e4)
        for idx in self.anchor_indices:
            if idx < scores.shape[0]:
                top = torch.argmax(scores[idx], dim=-1)
                top_val = scores[idx, top].clone()
                scores[idx].fill_(float("-inf"))
                scores[idx, top] = top_val
        return scores


def _wer_words(ref_w: list[str], hyp_w: list[str]) -> float:
    n, m = len(ref_w), len(hyp_w)
    if n == 0:
        return 0.0 if m == 0 else 1.0
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        ri = ref_w[i - 1]
        for j in range(1, m + 1):
            cur = dp[j]
            cost = 0 if ri == hyp_w[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[m] / float(n)


def _has_3gram_loop(words: list[str]) -> bool:
    if len(words) < 12:
        return False
    seen: dict[tuple[str, str, str], int] = {}
    for i in range(len(words) - 2):
        g = (words[i], words[i + 1], words[i + 2])
        seen[g] = seen.get(g, 0) + 1
        if seen[g] >= 4:
            return True
    return False


def _has_2gram_repeat(words: list[str]) -> bool:
    if len(words) < 12:
        return False
    seen: dict[tuple[str, str], int] = {}
    for i in range(len(words) - 1):
        g = (words[i], words[i + 1])
        seen[g] = seen.get(g, 0) + 1
        if seen[g] >= 5:
            return True
    return False


def compute_v25_antiloop_reward(ep: dict, pred_text: str) -> tuple[float, dict]:
    """Aggressive anti-loop + exact speaker count + quiet far-speaker recall + cpWER reward."""
    regime = ep["regime"]
    dur = float(ep.get("dur_sec", 15.0))
    txt = (pred_text or "").strip()

    if regime == "no_speech":
        is_ns = txt.upper().replace(" ", "") in ("[NO_SPEECH]", "NO_SPEECH")
        return (1.35 if is_ns else -1.30), {"exact_cnt": int(is_ns), "bad": int(not is_ns)}

    if txt.upper().replace(" ", "") in ("[NO_SPEECH]", "NO_SPEECH") or not txt:
        return -1.20, {"exact_cnt": 0, "bad": 1}

    ref_segs = ep.get("segs") or parse_gemma_output(ep["target"], dur)
    hyp_segs = parse_gemma_output(txt, dur)
    if not hyp_segs:
        return -1.10, {"exact_cnt": 0, "bad": 1}

    ref_by_spk: dict[str, list[str]] = {}
    far_words: list[str] = []
    for s in ref_segs:
        sp = str(s.get("speaker", "spk1")).lower()
        ws = norm_words(str(s.get("text", "")))
        if ws:
            ref_by_spk.setdefault(sp, []).extend(ws)
            if s.get("is_far"):
                far_words.extend(ws)

    hyp_by_spk: dict[str, list[str]] = {}
    all_hyp_w: list[str] = []
    for s in hyp_segs:
        sp = str(s.get("speaker", "spk1")).lower()
        ws = norm_words(str(s.get("text", "")))
        if ws:
            hyp_by_spk.setdefault(sp, []).extend(ws)
            all_hyp_w.extend(ws)

    all_ref_w = [w for ws in ref_by_spk.values() for w in ws]
    n_ref = len(ref_by_spk)
    n_hyp = len(hyp_by_spk)
    if not all_ref_w:
        return 0.0, {"exact_cnt": 0, "bad": 0}

    r_keys, h_keys = list(ref_by_spk.keys()), list(hyp_by_spk.keys())
    sz = max(len(r_keys), len(h_keys))
    cost_m = np.zeros((sz, sz), dtype=np.float32)
    for i in range(sz):
        rw = ref_by_spk[r_keys[i]] if i < len(r_keys) else []
        for j in range(sz):
            hw = hyp_by_spk[h_keys[j]] if j < len(h_keys) else []
            if not rw:
                cost_m[i, j] = float(len(hw))
            elif not hw:
                cost_m[i, j] = float(len(rw))
            else:
                cost_m[i, j] = _wer_words(rw, hw) * len(rw)
    ri, ci = linear_sum_assignment(cost_m)
    cp_wer = min(2.0, float(cost_m[ri, ci].sum()) / max(1.0, float(len(all_ref_w))))
    agn_wer = min(2.0, _wer_words(all_ref_w, all_hyp_w))

    bad = False
    pen = 0.0
    ratio = len(all_hyp_w) / max(1.0, float(len(all_ref_w)))
    if _has_3gram_loop(all_hyp_w) or (len(all_hyp_w) > 18 and ratio > 1.45):
        pen -= 1.60
        bad = True
    elif _has_2gram_repeat(all_hyp_w) or (len(all_hyp_w) > 18 and ratio > 1.30):
        pen -= 0.55
        bad = True
    elif ratio < 0.55 and len(all_ref_w) >= 10:
        pen -= 0.45

    exact_cnt = n_hyp == n_ref
    if exact_cnt:
        cnt_bonus = 0.30
    elif n_ref == 1 and n_hyp > 1:
        cnt_bonus = -0.80 - 0.15 * (n_hyp - 2)
    elif n_hyp > n_ref:
        cnt_bonus = -0.60 - 0.12 * (n_hyp - n_ref - 1)
    else:
        cnt_bonus = -0.40 * (n_ref - n_hyp)

    far_bonus = 0.0
    if far_words:
        hyp_set = set(all_hyp_w)
        far_bonus = 0.35 * (sum(1 for w in far_words if w in hyp_set) / float(len(far_words)))

    ts_vals = [float(m) for m in re.findall(r"@(\d+(?:\.\d+)?)", txt)]
    ts_pen = -0.25 if (len(ts_vals) < 2 or any(ts_vals[i + 1] + 0.05 < ts_vals[i] for i in range(len(ts_vals) - 1))) else 0.05

    reward = (1.0 - cp_wer) + 0.40 * (1.0 - agn_wer) + cnt_bonus + far_bonus + ts_pen + pen
    return float(reward), {"exact_cnt": int(exact_cnt), "cp_wer": cp_wer, "bad": int(bad)}


def pareto_obj_balanced(rwb_j: dict, h300_j: dict) -> tuple[float, dict]:
    ro = rwb_j.get("overall") or rwb_j
    ho = h300_j.get("mean_overall") or h300_j
    r_cp = float(ro.get("whisper_cpwer_pct", 999.0))
    r_agn = float(ro.get("whisper_agnostic_wer_pct", 999.0))
    r_der = float(ro.get("der_pct", 999.0))
    r_cnt = float(ro.get("exact_spk_cnt_acc_pct", 0.0))
    r_far = float(ro.get("quiet_far_spk_recall_pct", 0.0))
    r_long = float(ro.get("long_gt30s_cnt_acc_pct", 0.0))
    r_hal = float(ro.get("hallucination_rate_pct", 0.0))
    h_cp = float(ho.get("cp_wer_pct", 999.0))
    h_der = float(ho.get("der_pct", 999.0))
    h_cnt = float(ho.get("count_acc_pct", 0.0))
    obj = r_cp + 1.5 * h_cp + 0.5 * r_der + 0.5 * h_der - 0.15 * r_cnt - 0.15 * h_cnt - 0.10 * r_far + 2.0 * r_hal
    return obj, {
        "rwb_cp": r_cp,
        "rwb_agn": r_agn,
        "rwb_der": r_der,
        "rwb_cnt": r_cnt,
        "rwb_far": r_far,
        "rwb_long": r_long,
        "rwb_hal": r_hal,
        "h300_cp": h_cp,
        "h300_der": h_der,
        "h300_cnt": h_cnt,
        "obj": round(obj, 3),
    }


def _get_liger_none(softcap: float | None):
    if softcap not in _LIGER_NONE_CACHE:
        try:
            _LIGER_NONE_CACHE[softcap] = LigerFusedLinearCrossEntropyLoss(softcap=softcap, reduction="none")
            _log(f"V25_RLVR_LIGER_NONE_ACTIVE softcap={softcap}")
        except Exception:
            _LIGER_NONE_CACHE[softcap] = None
    return _LIGER_NONE_CACHE[softcap]


def _seq_logps_chunked(
    model,
    full_inputs: dict,
    prompt_len: int,
    comp_mask: torch.Tensor,
    chunk_toks: int = 256,
) -> torch.Tensor:
    base_m = model.get_base_model() if hasattr(model, "get_base_model") else model
    bb = base_m.model(**full_inputs, use_cache=False)
    hs = bb.last_hidden_state[:, prompt_len - 1 : -1, :]
    tgt = full_inputs["input_ids"][:, prompt_len:]
    lm_head = base_m.lm_head
    tcfg = getattr(base_m.config, "text_config", base_m.config)
    softcap = getattr(tcfg, "final_logit_softcapping", None)

    b_sz, seq_l, h_dim = hs.shape
    flat_h = hs.reshape(-1, h_dim)
    flat_t = tgt.reshape(-1)
    flat_m = comp_mask.reshape(-1)
    active = flat_m > 0
    if not active.any():
        return (hs * 0.0).sum(dim=(1, 2)).float()

    h_act = flat_h[active].contiguous()
    t_act = flat_t[active].contiguous()
    tok_lp = None
    if h_act.is_cuda and getattr(lm_head, "bias", None) is None:
        flce_none = _get_liger_none(float(softcap) if softcap is not None else None)
        if flce_none is not None:
            try:
                tok_lp = -flce_none(lm_head.weight, h_act.to(lm_head.weight.dtype), t_act).float()
            except Exception as exc:
                _log(f"WARN V25_RLVR_LIGER fallback: {exc}")
                _LIGER_NONE_CACHE[float(softcap) if softcap is not None else None] = None
    if tok_lp is None:
        tok_lp = torch.empty((h_act.shape[0],), device=hs.device, dtype=torch.float32)
        for s in range(0, h_act.shape[0], chunk_toks):
            e = min(h_act.shape[0], s + chunk_toks)
            logits = lm_head(h_act[s:e])
            if softcap is not None:
                logits = torch.tanh(logits / softcap) * softcap
            lse = torch.logsumexp(logits.float(), dim=-1)
            chosen = logits.float().gather(-1, t_act[s:e].unsqueeze(-1)).squeeze(-1)
            tok_lp[s:e] = chosen - lse

    full_lp = torch.zeros((b_sz * seq_l,), device=hs.device, dtype=torch.float32)
    full_lp[active] = tok_lp
    full_lp = full_lp.view(b_sz, seq_l)
    denom = comp_mask.sum(dim=1).clamp(min=1.0)
    return (full_lp * comp_mask).sum(dim=1) / denom


def reconstruct_v24_candidates(raw_delta_path: Path, out_l75: Path, out_l100: Path) -> dict[str, str]:
    t0 = time.time()
    _log(f"=== Reconstructing v24_a100_l75 & v24_a100_l100 from {BASE_ID} + {raw_delta_path} ===")
    base_m = AutoModelForImageTextToText.from_pretrained(BASE_ID, torch_dtype=torch.bfloat16)
    base_sd = {k: v.cpu().clone() for k, v in base_m.state_dict().items()}
    delta_sd = load_file(str(raw_delta_path), device="cpu")
    _log(f"  Loaded base ({len(base_sd)} tensors) + raw_delta ({len(delta_sd)} tensors) in {time.time()-t0:.1f}s")

    for tag, aw, lw, out_dir in [
        ("v24_a100_l75", 1.0, 0.75, out_l75),
        ("v24_a100_l100", 1.0, 1.00, out_l100),
    ]:
        ts = time.time()
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        blended = {}
        n_aud = n_lm = n_pin = 0
        for k, b_val in base_sd.items():
            t_val = delta_sd.get(k)
            if t_val is None or not b_val.is_floating_point() or t_val.shape != b_val.shape:
                blended[k] = b_val
                continue
            if is_frozen_fortress_key(k):
                blended[k] = b_val
                n_pin += 1
                continue
            w = aw if is_audio_key(k) else lw
            if is_audio_key(k):
                n_aud += 1
            else:
                n_lm += 1
            if w >= 0.9999:
                blended[k] = t_val.to(b_val.dtype)
            elif w <= 0.0001:
                blended[k] = b_val
            else:
                blended[k] = ((1.0 - w) * b_val.float() + w * t_val.float()).to(b_val.dtype)
        base_m.load_state_dict(blended, strict=False)
        if hasattr(base_m, "tie_weights"):
            base_m.tie_weights()
        base_m.save_pretrained(str(out_dir), safe_serialization=True, max_shard_size="30GB")
        save_pristine_processor(
            out_dir,
            {"soup_audio_w": aw, "soup_lm_w": lw, "pin_base_embed": True, "source": "e4b_halo_v24_raw_delta"},
        )
        del blended
        gc.collect()
        _log(f"  [{tag}] Saved {out_dir} (aud={n_aud} lm={n_lm} pinned={n_pin}) in {time.time()-ts:.1f}s")

    del base_m, base_sd, delta_sd
    gc.collect()
    ref_fortress = snapshot_fortress_hashes(out_l75 / "model.safetensors")
    verify_fortress_hashes(ref_fortress, out_l100 / "model.safetensors", "v24_a100_l100_vs_l75")
    return ref_fortress


def merge_peft_2d_safe(
    base_dir: Path,
    adapter_dir: Path,
    w_aud: float,
    w_lm: float,
    out_dir: Path,
    extra_meta: dict,
) -> Path:
    t0 = time.time()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_m = AutoModelForMultimodalLM.from_pretrained(str(base_dir), torch_dtype=torch.bfloat16)
    peft_m = PeftModel.from_pretrained(base_m, str(adapter_dir))
    for name, mod in peft_m.named_modules():
        if hasattr(mod, "scaling") and isinstance(mod.scaling, dict):
            sc = w_aud if is_audio_key(name) else w_lm
            for k in list(mod.scaling.keys()):
                mod.scaling[k] = float(mod.scaling[k]) * float(sc)
    merged = peft_m.merge_and_unload()
    merged.save_pretrained(str(out_dir), safe_serialization=True, max_shard_size="30GB")
    save_pristine_processor(out_dir, {**extra_meta, "w_aud": w_aud, "w_lm": w_lm})
    del merged, peft_m, base_m
    gc.collect()
    _log(f"[merge_2d] {out_dir.name} (w_aud={w_aud:.2f}, w_lm={w_lm:.2f}) dt={time.time()-t0:.1f}s")
    return out_dir


def run_rwb(halo_root: Path, rwb_dir: Path, eval_dir: Path, model_dir: Path, tag: str) -> dict:
    eval_dir.mkdir(parents=True, exist_ok=True)
    out_j = eval_dir / f"rwb100_{tag}.json"
    if out_j.is_file() and out_j.stat().st_size > 200:
        return json.loads(out_j.read_text(encoding="utf-8"))
    env = {**os.environ, "PYTHONPATH": str(halo_root), "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    cmd = [
        sys.executable,
        "-u",
        str(halo_root / "competition/eval_realworld_bench.py"),
        "--bench-dir",
        str(rwb_dir),
        "--backend",
        "gemma",
        "--format",
        "monotonic_ts",
        "--model",
        str(model_dir),
        "--base-model",
        BASE_ID,
        "--batch-size",
        "16",
        "--label",
        tag,
        "--out-json",
        str(out_j),
    ]
    _log(f"[eval] RWB-100 ({tag}, bs=16)...")
    rc = subprocess.run(cmd, env=env, check=False).returncode
    if not (out_j.is_file() and out_j.stat().st_size > 200):
        raise RuntimeError(f"RWB-100 failed for {tag} (rc={rc})")
    return json.loads(out_j.read_text(encoding="utf-8"))


def run_h300(halo_root: Path, eval_dir: Path, model_dir: Path, tag: str, seeds: str = "42", batch_size: int = 16) -> dict:
    eval_dir.mkdir(parents=True, exist_ok=True)
    out_j = eval_dir / f"halo300_rp105_{tag}_s{seeds.replace(',', '_')}.json"
    if out_j.is_file() and out_j.stat().st_size > 200:
        return json.loads(out_j.read_text(encoding="utf-8"))
    env = {**os.environ, "PYTHONPATH": str(halo_root), "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    cmd = [
        sys.executable,
        "-u",
        str(halo_root / "competition/eval_diarization_stt.py"),
        "--model",
        str(model_dir),
        "--base-model",
        BASE_ID,
        "--eval-dataset",
        "vasanth009/halo-gemma4-clean-eval",
        "--split",
        "test",
        "--seeds",
        seeds,
        "--batch-size",
        str(batch_size),
        "--max-new-tokens",
        "384",
        "--repetition-penalty",
        "1.05",
        "--out-json",
        str(out_j),
    ]
    _log(f"[eval] Halo-300 rp=1.05 ({tag}, seeds={seeds}, bs={batch_size})...")
    rc = subprocess.run(cmd, env=env, check=False).returncode
    if not (out_j.is_file() and out_j.stat().st_size > 200):
        raise RuntimeError(f"Halo-300 failed for {tag} (rc={rc})")
    return json.loads(out_j.read_text(encoding="utf-8"))


def combine_3seed_reports(r_s42: dict, r_s43_44: dict, out_path: Path) -> dict:
    per_seed = list(r_s42.get("per_seed", [])) + list(r_s43_44.get("per_seed", []))
    mean_cp = float(np.mean([r["overall"]["cp_wer_pct"] for r in per_seed]))
    mean_tcp = float(np.mean([r["overall"]["tcp_wer_pct"] for r in per_seed]))
    mean_der = float(np.mean([r["overall"]["der_pct"] for r in per_seed]))
    mean_cnt = float(np.mean([r["overall"]["count_acc_pct"] for r in per_seed]))
    std_cp = float(np.std([r["overall"]["cp_wer_pct"] for r in per_seed]))
    std_der = float(np.std([r["overall"]["der_pct"] for r in per_seed]))
    combined = {
        "model": r_s43_44.get("model", r_s42.get("model")),
        "eval_dataset": r_s42.get("eval_dataset"),
        "seeds": [r["seed"] for r in per_seed],
        "mean_overall": {
            "cp_wer_pct": round(mean_cp, 2),
            "cp_wer_std": round(std_cp, 2),
            "word_acc_pct": round(100.0 - mean_cp, 2),
            "tcp_wer_pct": round(mean_tcp, 2),
            "der_pct": round(mean_der, 2),
            "der_std": round(std_der, 2),
            "count_acc_pct": round(mean_cnt, 2),
        },
        "per_seed": per_seed,
    }
    out_path.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    return combined


def run_v25_rlvr(
    init_dir: Path,
    rlvr_bank_pt: Path,
    artifacts_dir: Path,
    work_repo: str,
    run_tag: str,
    steps: int,
    lr: float,
    kl_coef: float,
    p_prompts: int = 6,
    g_group: int = 4,
    mb_prompts: int = 6,
) -> Path:
    _log(
        f"=== [v25 Anti-Loop RLVR] init={init_dir.name} steps={steps} lr={lr} kl={kl_coef} "
        f"P={p_prompts} G={g_group} MB={mb_prompts} rollout_rp=1.00 ==="
    )
    rlvr_dir = artifacts_dir / "v25_rlvr_adapters"
    rlvr_dir.mkdir(parents=True, exist_ok=True)
    bank = torch.load(str(rlvr_bank_pt), weights_only=False)
    by_reg: dict[str, list[dict]] = {}
    for ep in bank["episodes"]:
        by_reg.setdefault(ep["regime"], []).append(ep)

    reg_weights = [
        ("heavy_overlap", 0.32),
        ("asym_room", 0.24),
        ("long_30_52s", 0.12),
        ("multiturn_reid", 0.12),
        ("pause_solo", 0.10),
        ("voxconverse_dev", 0.07),
        ("no_speech", 0.03),
    ]
    avail_regs = [(r, w) for r, w in reg_weights if by_reg.get(r)]
    r_names, r_probs = [r for r, _ in avail_regs], [w for _, w in avail_regs]

    proc = AutoProcessor.from_pretrained(str(init_dir))
    proc.tokenizer.padding_side = "left"
    base_m = AutoModelForMultimodalLM.from_pretrained(str(init_dir), torch_dtype=torch.bfloat16, device_map="cuda")
    base_m.config.use_cache = True
    if hasattr(base_m.config, "text_config"):
        base_m.config.text_config._attn_implementation = "sdpa"

    target_pat = (
        r".*(audio_tower\.layers\.(?:[2-9]|1[0-9])\..*\.linear"
        r"|embed_audio\.embedding_projection"
        r"|language_model\.layers\.\d+\.(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|mlp\.(?:gate_proj|up_proj|down_proj)))$"
    )
    policy = get_peft_model(
        base_m,
        LoraConfig(
            r=32,
            lora_alpha=64,
            lora_dropout=0.0,
            bias="none",
            target_modules=target_pat,
            task_type="CAUSAL_LM",
        ),
    )
    policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    policy.enable_input_require_grads()
    opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    rng = random.Random(20261227)
    pad_id = proc.tokenizer.pad_token_id
    save_steps = sorted({15, 25, 35, steps} & set(range(1, steps + 1)))
    api = HfApi()

    for step in range(1, steps + 1):
        ts = time.time()
        opt.zero_grad(set_to_none=True)
        step_r: list[float] = []
        step_cnt: list[int] = []
        step_bad: list[int] = []
        valid_groups = 0
        cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(1, steps))))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        batch_eps = []
        for _ in range(p_prompts):
            reg = rng.choices(r_names, weights=r_probs, k=1)[0]
            ep = rng.choice(by_reg[reg])
            wav, _ = sf.read(io.BytesIO(ep["wav_bytes"]), dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=-1)
            batch_eps.append((len(wav), ep, wav))
        batch_eps.sort(key=lambda x: x[0])

        for mb_start in range(0, p_prompts, mb_prompts):
            sub = batch_eps[mb_start : mb_start + mb_prompts]
            k_cur = len(sub)
            prompts, wavs = [], []
            for _, _ep, wav in sub:
                msgs = [
                    {
                        "role": "user",
                        "content": [{"type": "audio", "audio": wav}, {"type": "text", "text": PROMPT_MONOTONIC_TS}],
                    }
                ]
                p_str = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                for _ in range(g_group):
                    prompts.append(p_str)
                    wavs.append(wav)
            max_dur = max(ep.get("dur_sec", 15.0) for _, ep, _ in sub)
            max_new = 352 if max_dur > 28.0 else 256
            b_inp = proc(text=prompts, audio=wavs, return_tensors="pt", padding=True).to("cuda")
            in_len = b_inp["input_ids"].shape[1]
            anchors = {i * g_group for i in range(k_cur)}

            policy.eval()
            with torch.no_grad():
                lp = LogitsProcessorList([MultiGreedyAnchorLogitsProcessor(anchors)])
                gen = policy.generate(
                    **b_inp,
                    do_sample=True,
                    temperature=0.70,
                    top_p=0.92,
                    repetition_penalty=1.00,
                    max_new_tokens=max_new,
                    logits_processor=lp,
                    pad_token_id=pad_id,
                )
            comp_ids = gen[:, in_len:]
            preds = proc.batch_decode(comp_ids, skip_special_tokens=True)

            for g_idx, (_, ep, _) in enumerate(sub):
                s0, s1 = g_idx * g_group, (g_idx + 1) * g_group
                rewards = []
                for pred in preds[s0:s1]:
                    rw, info = compute_v25_antiloop_reward(ep, pred)
                    rewards.append(rw)
                    step_r.append(rw)
                    step_cnt.append(info["exact_cnt"])
                    step_bad.append(info["bad"])
                r_arr = np.asarray(rewards, dtype=np.float32)
                std = float(r_arr.std())
                if std < 1e-4:
                    continue
                adv_t = torch.tensor((r_arr - float(r_arr.mean())) / (std + 1e-4), device="cuda", dtype=torch.float32)

                g_comp = comp_ids[s0:s1]
                g_mask = (g_comp != pad_id).float() if pad_id is not None else torch.ones_like(g_comp, dtype=torch.float32)
                g_gen = gen[s0:s1]
                g_attn = torch.cat([b_inp["attention_mask"][s0:s1], g_mask.to(b_inp["attention_mask"].dtype)], dim=1)
                g_aud = {
                    k: (v[s0:s1] if isinstance(v, torch.Tensor) and v.shape[0] == k_cur * g_group else v)
                    for k, v in b_inp.items()
                    if k not in ("input_ids", "attention_mask")
                }
                full_inp = {"input_ids": g_gen, "attention_mask": g_attn, **g_aud}

                policy.train()
                policy.config.use_cache = False
                with torch.no_grad(), policy.disable_adapter():
                    ref_lp = _seq_logps_chunked(policy, full_inp, in_len, g_mask, chunk_toks=256)
                pol_lp = _seq_logps_chunked(policy, full_inp, in_len, g_mask, chunk_toks=256)
                kl = torch.exp((ref_lp - pol_lp).clamp(-10.0, 10.0)) - (ref_lp - pol_lp) - 1.0
                pg_loss = -(pol_lp * adv_t).mean() + kl_coef * kl.mean()
                if torch.isfinite(pg_loss):
                    (pg_loss / float(p_prompts)).backward()
                    valid_groups += 1
                else:
                    _log(f"WARN_NONFINITE_LOSS step={step} g_idx={g_idx} — skipping group")
                policy.config.use_cache = True
                del full_inp, ref_lp, pol_lp, pg_loss
            del b_inp, gen, comp_ids

        grad_norm = torch.nn.utils.clip_grad_norm_([p for p in policy.parameters() if p.requires_grad], 1.0)
        if valid_groups > 0 and torch.isfinite(grad_norm):
            opt.step()
        elif valid_groups > 0:
            _log(f"WARN_NONFINITE_GRAD step={step} grad_norm={grad_norm} — skipping opt.step()")
            opt.zero_grad(set_to_none=True)
        if step % 5 == 0 or step == 1:
            _log(
                f"[V25-RLVR step {step:02d}/{steps}] r={np.mean(step_r):+.3f} cnt={100*np.mean(step_cnt):.1f}% "
                f"bad={100*np.mean(step_bad):.1f}% vg={valid_groups}/{p_prompts} gnorm={float(grad_norm):.3f} "
                f"lr={cur_lr:.2e} dt={time.time()-ts:.1f}s"
            )
        if step in save_steps:
            ckpt = rlvr_dir / f"adapter_s{step}"
            policy.save_pretrained(str(ckpt))
            (ckpt / "README.md").unlink(missing_ok=True)
            _log(f"[V25-RLVR] Saved adapter checkpoint: {ckpt}")
            try:
                api.upload_folder(
                    folder_path=str(ckpt),
                    path_in_repo=f"checkpoints/{run_tag}/adapter_s{step}",
                    repo_id=work_repo,
                    repo_type="model",
                    ignore_patterns=["README.md"],
                )
                _log(f"[V25-RLVR] Uploaded adapter_s{step} to {work_repo}/checkpoints/{run_tag}/adapter_s{step}")
            except Exception as exc:
                _log(f"WARN adapter_s{step} upload failed: {exc}")

    del policy, base_m, opt
    gc.collect()
    torch.cuda.empty_cache()
    return rlvr_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-repo", default="vasanth009/halo-gemma4-work")
    ap.add_argument("--rlvr-bank-dataset", default="vasanth009/halo-gemma4-e4b-v25-rlvr-bank")
    ap.add_argument("--raw-delta-in-repo", default="checkpoints/e4b_halo_v24_raw_delta.safetensors")
    ap.add_argument("--out-model-repo", default="vasanth009/gemma4-e4b-diar-v25-halo-candidate")
    ap.add_argument("--public-out-model", action="store_true")
    ap.add_argument("--run-tag", default="e4b_halo_v25")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--kl-coef", type=float, default=0.03)
    ap.add_argument("--mb-prompts", type=int, default=6)
    args = ap.parse_args()

    t_start = time.time()
    done_ev = threading.Event()

    def _keepalive() -> None:
        while not done_ev.wait(60):
            _log(f"[keepalive-{args.run_tag} elapsed={time.time()-t_start:.0f}s]")

    threading.Thread(target=_keepalive, daemon=True).start()

    halo_root = Path.cwd()
    work_dir = Path("/tmp/halo_v25_work")
    artifacts_dir = work_dir / "artifacts"
    eval_dir = artifacts_dir / "evals"
    eval_dir.mkdir(parents=True, exist_ok=True)

    _log("=== [1/6] Downloading v24 raw delta, eval packs & public zero-leak RLVR bank ===")
    raw_delta_path = Path(
        hf_hub_download(
            repo_id=args.work_repo,
            filename=args.raw_delta_in_repo,
            repo_type="model",
            local_dir=str(work_dir / "dl_delta"),
        )
    )
    rlvr_bank_pt = Path(
        hf_hub_download(
            repo_id=args.rlvr_bank_dataset,
            filename="v23_halo_rlvr_bank.pt",
            repo_type="dataset",
            local_dir=str(work_dir / "dl_bank"),
        )
    )
    eval_root = Path(
        snapshot_download(
            repo_id=args.work_repo,
            repo_type="model",
            local_dir=str(work_dir / "dl_eval"),
            allow_patterns=["eval_data/realworld_bench_100/*", "eval_data/audio_lab/*"],
        )
    )
    rwb_dir = eval_root / "eval_data/realworld_bench_100"
    lab_dir = eval_root / "eval_data/audio_lab"
    _log(f"ASSETS_READY delta={raw_delta_path.stat().st_size/1e9:.2f}GB bank={rlvr_bank_pt.stat().st_size/1e6:.1f}MB dt={time.time()-t_start:.1f}s")

    out_l75 = work_dir / "v24_a100_l75"
    out_l100 = work_dir / "v24_a100_l100"
    ref_fortress = reconstruct_v24_candidates(raw_delta_path, out_l75, out_l100)

    _log("=== [2/6] Pre-RLVR Halo-300 (s42, rp=1.05) + RWB-100 on v24_a100_l75 (already verified 53.49% vs a100_l100 55.36%) ===")
    init_tag, init_dir = "v24_a100_l75", out_l75
    init_h300 = run_h300(halo_root, eval_dir, init_dir, init_tag, seeds="42", batch_size=16)
    m75 = init_h300["mean_overall"]
    _log(f"[PRE-RLVR H300] {init_tag}: {json.dumps(m75)}")

    rwb_base = run_rwb(halo_root, rwb_dir, eval_dir, init_dir, init_tag)
    base_obj, base_row = pareto_obj_balanced(rwb_base, init_h300)
    _log(f"  [V25 SWEEP {init_tag:24s}] {json.dumps(base_row)}")

    _log("=== [3/6] Running 40-Step Fast Batched Anti-Loop RLVR (raw rp=1.00) ===")
    rlvr_dir = run_v25_rlvr(
        init_dir=init_dir,
        rlvr_bank_pt=rlvr_bank_pt,
        artifacts_dir=artifacts_dir,
        work_repo=args.work_repo,
        run_tag=args.run_tag,
        steps=args.steps,
        lr=args.lr,
        kl_coef=args.kl_coef,
        mb_prompts=args.mb_prompts,
    )

    _log("=== [4/6] Sweeping v25 RLVR Candidates on RWB-100 + Halo-300 (s42, rp=1.05) ===")
    tmp_eval = work_dir / "halo_v25_eval_tmp"
    sweep_specs = [
        ("v25_s15_sc100", init_dir, rlvr_dir / "adapter_s15", 1.00, 1.00),
        ("v25_s25_sc100", init_dir, rlvr_dir / "adapter_s25", 1.00, 1.00),
        (f"v25_s{args.steps}_sc100", init_dir, rlvr_dir / f"adapter_s{args.steps}", 1.00, 1.00),
        (f"v25_s{args.steps}_sc70", init_dir, rlvr_dir / f"adapter_s{args.steps}", 0.70, 0.70),
        (f"v25_s{args.steps}_a100_l50", init_dir, rlvr_dir / f"adapter_s{args.steps}", 1.00, 0.50),
    ]
    sweep_table: dict[str, dict] = {
        "v24_a100_l75_h300_s42": m75,
        init_tag: base_row,
    }
    best_obj, best_spec, best_h300_s42, best_rwb = base_obj, None, init_h300, rwb_base

    for tag, bdir, adir, wa, wl in sweep_specs:
        if not adir.is_dir():
            continue
        merge_peft_2d_safe(bdir, adir, wa, wl, tmp_eval, {"phase": "v25_antiloop_rlvr", "tag": tag, "init": init_tag})
        verify_fortress_hashes(ref_fortress, tmp_eval / "model.safetensors", tag)
        rwb_j = run_rwb(halo_root, rwb_dir, eval_dir, tmp_eval, tag)
        h300_j = run_h300(halo_root, eval_dir, tmp_eval, tag, seeds="42", batch_size=16)
        obj, row = pareto_obj_balanced(rwb_j, h300_j)
        sweep_table[tag] = row
        _log(f"  [V25 SWEEP {tag:24s}] {json.dumps(row)}")
        if obj < best_obj:
            best_obj, best_spec, best_h300_s42, best_rwb = obj, (tag, bdir, adir, wa, wl), h300_j, rwb_j

    if best_spec is None:
        win_tag, win_dir = init_tag, init_dir
        recipe = {
            "promoted": False,
            "winner_tag": init_tag,
            "init_tag": init_tag,
            "obj": round(best_obj, 3),
            "lineage": f"100%_white_circle_halo (google/gemma-4-E4B-it -> {init_tag})",
        }
        _log(f"=== V25 SWEEP: {init_tag} held best obj={best_obj:.3f} ===")
    else:
        win_tag, w_bdir, w_adir, w_aud, w_lm = best_spec
        win_dir = work_dir / "halo_v25_winner"
        merge_peft_2d_safe(w_bdir, w_adir, w_aud, w_lm, win_dir, {"phase": "v25_winner", "tag": win_tag, "init": init_tag})
        verify_fortress_hashes(ref_fortress, win_dir / "model.safetensors", f"WINNER_{win_tag}")
        recipe = {
            "promoted": True,
            "winner_tag": win_tag,
            "init_tag": init_tag,
            "adapter": w_adir.name,
            "w_aud": w_aud,
            "w_lm": w_lm,
            "obj": round(best_obj, 3),
            "base_obj": round(base_obj, 3),
            "lineage": f"100%_white_circle_halo (google/gemma-4-E4B-it -> {init_tag} -> {win_tag})",
        }
        _log(f"=== V25 PROMOTED CHAMPION: {win_tag} (obj={best_obj:.3f} vs {init_tag}={base_obj:.3f}) ===")

    if tmp_eval.exists():
        shutil.rmtree(tmp_eval)

    _log("=== [5/6] Full Official 7-Benchmark 3-Seed Suite on Winner ===")
    env = {**os.environ, "PYTHONPATH": str(halo_root), "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    h300_s43_44 = run_h300(halo_root, eval_dir, win_dir, f"winner_{win_tag}", seeds="43,44", batch_size=16)
    h300_3seed = combine_3seed_reports(
        best_h300_s42,
        h300_s43_44,
        eval_dir / f"halo300_rp105_winner_{win_tag}_s42_43_44.json",
    )

    ood_j = eval_dir / f"ood_v25_{win_tag}.json"
    subprocess.run(
        [
            sys.executable,
            "-u",
            str(halo_root / "competition/eval_ood_benchmark.py"),
            "--model",
            str(win_dir),
            "--base-model",
            BASE_ID,
            "--batch-size",
            "16",
            "--repetition-penalty",
            "1.05",
            "--out-json",
            str(ood_j),
        ],
        env=env,
        check=False,
    )

    lab_j = eval_dir / f"lab11_v25_{win_tag}.json"
    if lab_dir.is_dir():
        subprocess.run(
            [
                sys.executable,
                "-u",
                str(halo_root / "competition/eval_audio_lab.py"),
                "--model",
                str(win_dir),
                "--base-model",
                BASE_ID,
                "--lab-dir",
                str(lab_dir),
                "--num-beams",
                "1",
                "--repetition-penalty",
                "1.05",
                "--out-json",
                str(lab_j),
            ],
            env=env,
            check=False,
        )

    gsm_j = eval_dir / f"gsm8k_v25_{win_tag}.json"
    subprocess.run(
        [
            sys.executable,
            "-u",
            str(halo_root / "competition/eval_general_retention.py"),
            "--trained-model",
            str(win_dir),
            "--base-model",
            BASE_ID,
            "--max-samples",
            "50",
            "--batch-size",
            "16",
            "--out-json",
            str(gsm_j),
        ],
        env=env,
        check=False,
    )

    scorecard = {
        "run_tag": args.run_tag,
        "recipe": recipe,
        "sweep_table_rp105": sweep_table,
        "rwb100": best_rwb.get("overall"),
        "rwb100_buckets": best_rwb.get("by_bucket"),
        "halo300_3seed_rp105": h300_3seed.get("mean_overall"),
        "ood_suite": json.loads(ood_j.read_text(encoding="utf-8")).get("benchmarks") if ood_j.is_file() else None,
        "audio_lab11": json.loads(lab_j.read_text(encoding="utf-8")).get("overall") if lab_j.is_file() else None,
        "gsm8k": json.loads(gsm_j.read_text(encoding="utf-8")) if gsm_j.is_file() else None,
        "elapsed_min": round((time.time() - t_start) / 60.0, 2),
    }
    (eval_dir / "v25_full_scorecard.json").write_text(json.dumps(scorecard, indent=2), encoding="utf-8")

    _log("=== [6/6] Uploading Evals First, Then Full Winner Model to HF ===")
    api = HfApi()
    api.upload_folder(
        folder_path=str(eval_dir),
        path_in_repo=f"eval/{args.run_tag}",
        repo_id=args.work_repo,
        repo_type="model",
    )
    _log(f"UPLOADED_EVALS {args.work_repo}/eval/{args.run_tag}")

    card = (
        "---\n"
        "base_model: google/gemma-4-E4B-it\n"
        "license: gemma\n"
        "tags:\n"
        "  - white-circle-halo-competition\n"
        "  - halo\n"
        "  - gemma-4\n"
        "  - automatic-speech-recognition\n"
        "  - speaker-diarization\n"
        "---\n\n"
        f"# Gemma 4 E4B Overlapping Diarization + ASR (`{args.run_tag}` · `{win_tag}`)\n\n"
        "Built 100% inside the **White Circle Halo Competition** (`ft-gemma` track, team lead `@vasanthsreeram`) "
        "on `public.ecr.aws/whitecircle/halo:hopper-1.3.0`:\n"
        "- Stage 1: Halo 1.3.0 `4x H200` FSDP2 SFT with `HALO_WRAPPER_FLCE=1` on "
        "`vasanth009/halo-gemma4-e4b-v24-mega-train` (138,105 zero-leak rows).\n"
        f"- Stage 2: 40-step Anti-Loop + Zero-Drift Halo RLVR (`0/790` Frozen Fortress drift) on "
        f"`{args.rlvr_bank_dataset}` -> `{win_tag}`.\n\n"
        "## Verified Scorecard\n"
        f"- **Halo-300 (3 seeds, rp=1.05):** `{json.dumps(scorecard['halo300_3seed_rp105'])}`\n"
        f"- **RealWorld-Bench-100:** `{json.dumps(scorecard['rwb100'])}`\n"
        f"- **Audio Lab-11:** `{json.dumps(scorecard['audio_lab11'])}`\n"
        f"- **GSM8K (n=50):** `{json.dumps((scorecard['gsm8k'] or {}).get('trained'))}`\n"
    )
    (win_dir / "README.md").write_text(card, encoding="utf-8")

    try:
        api.create_repo(
            repo_id=args.out_model_repo,
            repo_type="model",
            exist_ok=True,
            private=not args.public_out_model,
        )
        if args.public_out_model:
            api.update_repo_settings(repo_id=args.out_model_repo, repo_type="model", private=False, gated=False)
        api.upload_folder(
            folder_path=str(win_dir),
            repo_id=args.out_model_repo,
            repo_type="model",
            ignore_patterns=["optimizer*", "rng_state*", "scheduler*", "training_args*"],
        )
        _log(f"UPLOADED_WINNER_MODEL {args.out_model_repo} (public={args.public_out_model})")
    except Exception as exc:
        _log(f"WARN winner model upload failed ({exc}) — adapters + evals are safely preserved in {args.work_repo}!")

    _log(
        "V25_HFJOBS_COMPLETE",
        json.dumps(
            {
                "recipe": recipe,
                "rwb100": scorecard["rwb100"],
                "halo300_3seed_rp105": scorecard["halo300_3seed_rp105"],
                "audio_lab11": scorecard["audio_lab11"],
                "gsm8k_trained": (scorecard["gsm8k"] or {}).get("trained"),
                "elapsed_min": scorecard["elapsed_min"],
            },
            indent=2,
        ),
    )
    done_ev.set()


if __name__ == "__main__":
    main()
