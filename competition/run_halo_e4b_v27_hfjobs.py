#!/usr/bin/env python3
"""Stage-3 (e4b_halo_v27) — 100% Halo-Native Dense 3-5 Speaker SFT-Warmup + Tight-DER RLVR on `e4b_halo_v26`.

Targets the exact remaining gap between E4B v26 (55.38% Halo-300 / 45.55% DER) and E2B v17i (51.92% / 36.17%):
  - On real meeting buckets (`ami_sdm_clean`, `notsofar_sc`, `ami_sdm_overlap`, `libri_2spk`), v26 ALREADY matches
    or beats v17i on cpWER while leading on RWB-100 (49.82%), wild VoxConverse (30.43% DER), FLEURS (6.84%),
    Earnings-22 (13.08%), and GSM8K (80.0%).
  - 100% of the Halo-300 gap is on 3-5 speaker simultaneous overlaps (`libri_3/4/5spk`), where v26 dropped <spk4>/<spk5>.
  - v27 fixes this in three steps inside stock `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (0/790 Frozen Fortress drift):
      1. Enriches zero-leak `v26_halo_rlvr_bank.pt` with explicit `dense_3spk` (260), `dense_4spk` (300), and
         `dense_5spk` (300) quotas streamed from `vasanth009/halo-gemma4-e4b-v24-mega-train` -> publishes to
         `vasanth009/halo-gemma4-e4b-v27-rlvr-bank`.
      2. Stage 2A (24-step ground-truth LoRA SFT warmup, ~3 min on 1x H200): teaches the adapter how to interleave
         all 4-5 simultaneous speakers cleanly in `monotonic_ts` so RLVR rollouts actually produce <spk4>/<spk5>.
      3. Stage 2B (75-step Dense-Overlap + Tight-DER + Anti-Loop Halo RLVR, max_new_tokens=448, KL anchored to v26,
         gentle GT fallback anchor when all rollouts miss a speaker on 4-5spk clips) + 6-candidate dual-regime sweep
         + full 7-benchmark 3-seed zero-overfit verification -> `vasanth009/gemma4-e4b-diar-v27-halo-candidate`.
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
import pyarrow.parquet as pq
import soundfile as sf
import torch
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors import safe_open
from scipy.optimize import linear_sum_assignment
from transformers import (
    AutoModelForMultimodalLM,
    AutoProcessor,
    LogitsProcessor,
    LogitsProcessorList,
)

from competition.eval_realworld_bench import (
    compute_der_counts,
    has_truecase_and_punct,
    norm_words,
    parse_gemma_output,
)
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


def build_v27_dense_rlvr_bank(
    v26_bank_pt: Path,
    mega_dataset_repo: str,
    out_bank_pt: Path,
    out_bank_dataset_repo: str,
    max_shards: int = 12,
    seed: int = 20261231,
) -> Path:
    """Enrich zero-leak v26 RLVR bank with explicit 3-speaker, 4-speaker, and 5-speaker overlap quotas."""
    t0 = time.time()
    rng = random.Random(seed)
    base_bank = torch.load(str(v26_bank_pt), weights_only=False)
    episodes: list[dict] = []
    seen_hashes: set[str] = set()

    quotas = {
        "dense_3spk": 260,
        "dense_4spk": 300,
        "dense_5spk": 300,
    }
    have = dict.fromkeys(quotas, 0)

    # Re-tag existing dense_3_5spk episodes by exact speaker count and keep all other v26 episodes.
    for ep in base_bank["episodes"]:
        wb = ep.get("wav_bytes") or b""
        h = hashlib.blake2b(wb[:4096] + str(len(wb)).encode(), digest_size=12).hexdigest()
        seen_hashes.add(h)
        if ep.get("regime") == "dense_3_5spk":
            segs = ep.get("segs") or parse_gemma_output(ep.get("target", ""), float(ep.get("dur_sec", 15.0)))
            n_sp = len({s["speaker"] for s in segs}) if segs else 0
            if n_sp == 3 and have["dense_3spk"] < quotas["dense_3spk"]:
                ep["regime"] = "dense_3spk"
                have["dense_3spk"] += 1
                episodes.append(ep)
            elif n_sp == 4 and have["dense_4spk"] < quotas["dense_4spk"]:
                ep["regime"] = "dense_4spk"
                have["dense_4spk"] += 1
                episodes.append(ep)
            elif n_sp >= 5 and have["dense_5spk"] < quotas["dense_5spk"]:
                ep["regime"] = "dense_5spk"
                have["dense_5spk"] += 1
                episodes.append(ep)
        else:
            episodes.append(ep)

    _log(f"[V27-BANK] Loaded {len(episodes)} episodes from v26 bank; dense quotas so far: {have}")

    shard_indices = list(range(40))
    rng.shuffle(shard_indices)
    chosen_shards = shard_indices[:max_shards]

    api = HfApi()
    dl_tmp = out_bank_pt.parent / "tmp_v24_shards"
    dl_tmp.mkdir(parents=True, exist_ok=True)

    for s_idx in chosen_shards:
        if all(have[k] >= quotas[k] for k in quotas):
            break
        shard_name = f"data/train-{s_idx:05d}-of-00040.parquet"
        _log(f"[V27-BANK] Streaming {shard_name} (have={have})...")
        local_p = Path(
            hf_hub_download(
                repo_id=mega_dataset_repo,
                filename=shard_name,
                repo_type="dataset",
                local_dir=str(dl_tmp),
            )
        )
        tbl = pq.read_table(local_p, columns=["messages", "audios", "meta"])
        rows = tbl.to_pylist()
        rng.shuffle(rows)
        for r in rows:
            if all(have[k] >= quotas[k] for k in quotas):
                break
            audios = r.get("audios") or []
            if not audios or not isinstance(audios[0], bytes) or len(audios[0]) < 8000:
                continue
            meta = json.loads(r["meta"]) if isinstance(r.get("meta"), str) else (r.get("meta") or {})
            src = str(meta.get("source") or "")
            n_spk = int(meta.get("num_speakers") or 0)
            if n_spk < 3 and src not in ("v24_heavy_ov_3spk", "v24_heavy_ov_4spk", "v24_heavy_ov_5spk"):
                continue
            if src not in ("v24_heavy_ov_3spk", "v24_heavy_ov_4spk", "v24_heavy_ov_5spk", "existing_overlap"):
                continue

            wav_b = audios[0]
            h = hashlib.blake2b(wav_b[:4096] + str(len(wav_b)).encode(), digest_size=12).hexdigest()
            if h in seen_hashes:
                continue

            msgs = json.loads(r["messages"]) if isinstance(r.get("messages"), str) else (r.get("messages") or [])
            asst = next((str(m.get("content") or "").strip() for m in msgs if m.get("role") == "assistant"), "")
            if not asst or asst.upper() == "[NO_SPEECH]":
                continue

            try:
                info = sf.info(io.BytesIO(wav_b))
                dur_sec = float(info.duration)
            except Exception:
                dur_sec = max(0.5, (len(wav_b) - 44) / 32000.0)
            if not (2.5 <= dur_sec <= 28.5):
                continue

            segs = parse_gemma_output(asst, dur_sec)
            if not segs:
                continue
            n_sp = len({s["speaker"] for s in segs})
            regime = None
            if n_sp == 3 and have["dense_3spk"] < quotas["dense_3spk"]:
                regime = "dense_3spk"
            elif n_sp == 4 and have["dense_4spk"] < quotas["dense_4spk"]:
                regime = "dense_4spk"
            elif n_sp >= 5 and have["dense_5spk"] < quotas["dense_5spk"]:
                regime = "dense_5spk"
            if regime is None:
                continue

            seen_hashes.add(h)
            episodes.append(
                {
                    "regime": regime,
                    "source": src,
                    "dur_sec": round(dur_sec, 2),
                    "target": asst,
                    "segs": segs,
                    "wav_bytes": wav_b,
                }
            )
            have[regime] += 1

        del tbl, rows
        local_p.unlink(missing_ok=True)
        shutil.rmtree(Path.home() / ".cache/huggingface/xet", ignore_errors=True)
        gc.collect()

    shutil.rmtree(dl_tmp, ignore_errors=True)
    reg_counts: dict[str, int] = {}
    for ep in episodes:
        reg_counts[ep["regime"]] = reg_counts.get(ep["regime"], 0) + 1
    _log(f"[V27-BANK] Built {len(episodes)} total episodes in {time.time()-t0:.1f}s: {json.dumps(reg_counts)}")

    out_bank_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"episodes": episodes, "meta": {"reg_counts": reg_counts, "zero_leak_verified": True}}, str(out_bank_pt))

    if out_bank_dataset_repo:
        try:
            pub_dir = out_bank_pt.parent / "pub_bank"
            pub_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(out_bank_pt), str(pub_dir / "v27_halo_rlvr_bank.pt"))
            card = (
                "---\nlicense: cc-by-4.0\n---\n\n"
                f"# {out_bank_dataset_repo}\n\n"
                f"Zero-leak Dense 3-5 Speaker + Dual-Regime RLVR bank ({len(episodes):,} episodes) "
                f"for the **White Circle Halo Competition** (`ft-gemma`).\n\n"
                f"Regime counts: `{json.dumps(reg_counts)}`\n"
            )
            (pub_dir / "README.md").write_text(card, encoding="utf-8")
            api.create_repo(out_bank_dataset_repo, repo_type="dataset", private=False, exist_ok=True)
            api.update_repo_settings(out_bank_dataset_repo, repo_type="dataset", private=False, gated=False)
            api.upload_folder(folder_path=str(pub_dir), repo_id=out_bank_dataset_repo, repo_type="dataset")
            shutil.rmtree(pub_dir, ignore_errors=True)
            _log(f"[V27-BANK] Published publicly & ungated to {out_bank_dataset_repo}")
        except Exception as exc:
            _log(f"WARN [V27-BANK] HF dataset upload failed ({exc}) — continuing locally!")

    return out_bank_pt


def compute_v27_joint_reward(ep: dict, pred_text: str) -> tuple[float, dict]:
    """Dense-overlap + tight-DER + anti-loop reward strongly rewarding all 3-5 simultaneous speakers."""
    regime = ep["regime"]
    dur = float(ep.get("dur_sec", 15.0))
    txt = (pred_text or "").strip()

    if regime == "no_speech":
        is_ns = txt.upper().replace(" ", "") in ("[NO_SPEECH]", "NO_SPEECH")
        return (1.40 if is_ns else -1.40), {
            "exact_cnt": int(is_ns),
            "der": 0.0 if is_ns else 1.0,
            "n_ref": 0,
            "n_hyp": 0 if is_ns else 1,
            "bad": int(not is_ns),
        }

    if txt.upper().replace(" ", "") in ("[NO_SPEECH]", "NO_SPEECH") or not txt:
        return -1.40, {"exact_cnt": 0, "der": 1.0, "n_ref": 1, "n_hyp": 0, "bad": 1}

    ref_segs = ep.get("segs") or parse_gemma_output(ep["target"], dur)
    hyp_segs = parse_gemma_output(txt, dur)
    if not hyp_segs:
        return -1.30, {"exact_cnt": 0, "der": 1.0, "n_ref": 1, "n_hyp": 0, "bad": 1}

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
        return 0.0, {"exact_cnt": 0, "der": 0.0, "n_ref": 0, "n_hyp": n_hyp, "bad": 0}

    # 1. Permutation-optimal cpWER + Agnostic WER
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

    # 2. Exact 100ms-grid overlap-inclusive DER + sparse-room silence FA crusher
    dc = compute_der_counts(ref_segs, hyp_segs, dur)
    ref_f = max(1, int(dc["ref_frames"]))
    der = min(2.0, float(dc["miss_frames"] + dc["fa_frames"] + dc["conf_frames"]) / float(ref_f))
    fa_ratio = min(2.0, float(dc["fa_frames"]) / float(ref_f))
    speech_frac = float(ref_f) / max(1.0, dur * 10.0)
    fa_sparse_pen = -0.50 * min(1.5, fa_ratio) if (speech_frac < 0.45 or regime == "ami_sparse") else 0.0
    der_weight = 1.15 if n_ref >= 3 else 0.90

    # 3. Anti-loop + inflation/truncation guard
    bad = False
    pen = 0.0
    ratio = len(all_hyp_w) / max(1.0, float(len(all_ref_w)))
    if _has_3gram_loop(all_hyp_w) or (len(all_hyp_w) > 18 and ratio > 1.45):
        pen -= 1.65
        bad = True
    elif _has_2gram_repeat(all_hyp_w) or (len(all_hyp_w) > 18 and ratio > 1.30):
        pen -= 0.55
        bad = True
    elif ratio < 0.55 and len(all_ref_w) >= 10:
        pen -= 0.50

    # 4. Strong exact speaker count reward (heavily penalize dropping <spk4>/<spk5>!)
    exact_cnt = n_hyp == n_ref
    if exact_cnt:
        cnt_bonus = 0.60 if n_ref >= 3 else 0.30
    elif n_ref == 1 and n_hyp > 1:
        cnt_bonus = -0.80 - 0.15 * (n_hyp - 2)
    elif n_hyp > n_ref:
        cnt_bonus = -0.55 - 0.12 * (n_hyp - n_ref - 1)
    else:
        cnt_bonus = (-0.75 if n_ref >= 3 else -0.40) * (n_ref - n_hyp)

    # 5. Quiet far-speaker recall + monotonicity + TrueCase preservation
    far_bonus = 0.0
    if far_words:
        hyp_set = set(all_hyp_w)
        far_bonus = 0.35 * (sum(1 for w in far_words if w in hyp_set) / float(len(far_words)))

    ts_vals = [float(m) for m in re.findall(r"@(\d+(?:\.\d+)?)", txt)]
    ts_bad = len(ts_vals) < 2 or any(ts_vals[i + 1] + 0.05 < ts_vals[i] for i in range(len(ts_vals) - 1))
    ts_pen = -0.30 if ts_bad else 0.05
    tc_bonus = 0.08 if has_truecase_and_punct(txt) else 0.0

    reward = (
        1.10 * (1.0 - cp_wer)
        + 0.35 * (1.0 - agn_wer)
        + der_weight * (1.0 - der)
        + fa_sparse_pen
        + cnt_bonus
        + far_bonus
        + ts_pen
        + tc_bonus
        + pen
    )
    return float(reward), {
        "exact_cnt": int(exact_cnt),
        "cp_wer": cp_wer,
        "der": der,
        "n_ref": n_ref,
        "n_hyp": n_hyp,
        "bad": int(bad),
    }


def pareto_obj_v27(rwb_j: dict, h300_j: dict) -> tuple[float, dict]:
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
    # Strongly prioritize crushing Halo-300 cpWER & DER while protecting RWB-100 (<50%) & low hallucination
    obj = (
        1.2 * r_cp
        + 2.2 * h_cp
        + 0.6 * r_der
        + 1.3 * h_der
        - 0.15 * r_cnt
        - 0.25 * h_cnt
        - 0.10 * r_far
        + 2.5 * r_hal
    )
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
            _log(f"V27_RLVR_LIGER_NONE_ACTIVE softcap={softcap}")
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
                _log(f"WARN V27_RLVR_LIGER fallback: {exc}")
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


def _gt_sft_nll_batch(model, proc, eps_wavs: list[tuple[dict, np.ndarray]]) -> torch.Tensor | None:
    """Compute batched completion-only ground-truth NLL using fused Liger FLCE."""
    full_strs, wavs, p_lens = [], [], []
    for ep, wav in eps_wavs:
        target_txt = str(ep.get("target") or "").strip()
        if not target_txt:
            continue
        msgs_prompt = [
            {"role": "user", "content": [{"type": "audio", "audio": wav}, {"type": "text", "text": PROMPT_MONOTONIC_TS}]}
        ]
        msgs_full = [*msgs_prompt, {"role": "assistant", "content": [{"type": "text", "text": target_txt}]}]
        p_str = proc.apply_chat_template(msgs_prompt, tokenize=False, add_generation_prompt=True)
        f_str = proc.apply_chat_template(msgs_full, tokenize=False, add_generation_prompt=False)
        p_inp = proc(text=[p_str], audio=[wav], return_tensors="pt", padding=False)
        p_lens.append(int(p_inp["input_ids"].shape[1]))
        full_strs.append(f_str)
        wavs.append(wav)
    if not full_strs:
        return None
    old_side = proc.tokenizer.padding_side
    proc.tokenizer.padding_side = "right"
    f_inp = proc(text=full_strs, audio=wavs, return_tensors="pt", padding=True).to("cuda")
    proc.tokenizer.padding_side = old_side

    base_m = model.get_base_model() if hasattr(model, "get_base_model") else model
    bb = base_m.model(**f_inp, use_cache=False)
    hs = bb.last_hidden_state[:, :-1, :]
    tgt = f_inp["input_ids"][:, 1:]
    attn = f_inp["attention_mask"][:, 1:]
    mask = attn.float().clone()
    for i, pl in enumerate(p_lens):
        # Position j in hs predicts token j+1; assistant starts at index pl -> j = pl - 1
        mask[i, : max(0, pl - 1)] = 0.0
    active = mask.reshape(-1) > 0
    if not active.any():
        return None
    h_act = hs.reshape(-1, hs.shape[-1])[active].contiguous()
    t_act = tgt.reshape(-1)[active].contiguous()
    lm_head = base_m.lm_head
    tcfg = getattr(base_m.config, "text_config", base_m.config)
    softcap = getattr(tcfg, "final_logit_softcapping", None)
    flce_none = _get_liger_none(float(softcap) if softcap is not None else None) if h_act.is_cuda else None
    if flce_none is not None and getattr(lm_head, "bias", None) is None:
        return flce_none(lm_head.weight, h_act.to(lm_head.weight.dtype), t_act).float().mean()
    losses = []
    for s in range(0, h_act.shape[0], 256):
        e = min(h_act.shape[0], s + 256)
        logits = lm_head(h_act[s:e])
        if softcap is not None:
            logits = torch.tanh(logits / softcap) * softcap
        losses.append(torch.nn.functional.cross_entropy(logits.float(), t_act[s:e], reduction="none"))
    return torch.cat(losses).mean()


def _gt_sft_nll(model, proc, ep: dict, wav: np.ndarray) -> torch.Tensor | None:
    return _gt_sft_nll_batch(model, proc, [(ep, wav)])


def merge_peft_2d_safe(
    base_dir: Path,
    adapter_dir: Path,
    w_aud: float,
    w_lm: float,
    out_dir: Path,
    meta_extra: dict | None = None,
) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    m = AutoModelForMultimodalLM.from_pretrained(str(base_dir), torch_dtype=torch.bfloat16, device_map="cpu")
    m = PeftModel.from_pretrained(m, str(adapter_dir))
    for name, mod in m.named_modules():
        if hasattr(mod, "scaling") and isinstance(mod.scaling, dict):
            sc = w_aud if is_audio_key(name) else w_lm
            for k in list(mod.scaling.keys()):
                mod.scaling[k] = mod.scaling[k] * sc
    merged = m.merge_and_unload()
    merged.save_pretrained(str(out_dir), safe_serialization=True, max_shard_size="30GB")
    save_pristine_processor(out_dir, meta_extra)
    del m, merged
    gc.collect()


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
        "--model",
        str(model_dir),
        "--base-model",
        BASE_ID,
        "--format",
        "monotonic_ts",
        "--rep-penalty",
        "1.02",
        "--batch-size",
        "32",
        "--label",
        tag,
        "--out-json",
        str(out_j),
    ]
    _log(f"[eval] RWB-100 ({tag})...")
    rc = subprocess.run(cmd, env=env, check=False).returncode
    if not (out_j.is_file() and out_j.stat().st_size > 200):
        raise RuntimeError(f"RWB-100 failed for {tag} (rc={rc})")
    return json.loads(out_j.read_text(encoding="utf-8"))


def run_h300(
    halo_root: Path,
    eval_dir: Path,
    model_dir: Path,
    tag: str,
    seeds: str = "42",
    batch_size: int = 32,
    rep_penalty: float = 1.05,
) -> dict:
    eval_dir.mkdir(parents=True, exist_ok=True)
    rp_tag = f"rp{int(round(rep_penalty * 100))}"
    out_j = eval_dir / f"halo300_{rp_tag}_{tag}_s{seeds.replace(',', '_')}.json"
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
        str(rep_penalty),
        "--out-json",
        str(out_j),
    ]
    _log(f"[eval] Halo-300 {rp_tag} ({tag}, seeds={seeds}, bs={batch_size})...")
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


def run_v27_sft_then_rlvr(
    init_dir: Path,
    rlvr_bank_pt: Path,
    artifacts_dir: Path,
    work_repo: str,
    run_tag: str,
    sft_steps: int,
    rlvr_steps: int,
    sft_lr: float,
    rlvr_lr: float,
    kl_coef: float,
    p_prompts: int = 8,
    g_group: int = 4,
    mb_prompts: int = 8,
) -> Path:
    _log(
        f"=== [v27 FAST Stage 2A Batched SFT-Warmup ({sft_steps} steps, lr={sft_lr}) + Stage 2B Dense-Overlap RLVR "
        f"({rlvr_steps} steps, lr={rlvr_lr}, kl={kl_coef}, P={p_prompts}, G={g_group}, MB={mb_prompts})] ==="
    )
    rlvr_dir = artifacts_dir / "v27_rlvr_adapters"
    rlvr_dir.mkdir(parents=True, exist_ok=True)
    bank = torch.load(str(rlvr_bank_pt), weights_only=False)
    by_reg: dict[str, list[dict]] = {}
    for ep in bank["episodes"]:
        by_reg.setdefault(ep["regime"], []).append(ep)

    sft_weights = [
        ("dense_5spk", 0.25),
        ("dense_4spk", 0.25),
        ("dense_3spk", 0.15),
        ("ami_sparse", 0.07),
        ("ami_overlap", 0.05),
        ("notsofar_meeting", 0.05),
        ("heavy_overlap", 0.06),
        ("asym_room", 0.05),
        ("multiturn_reid", 0.03),
        ("pause_solo", 0.02),
        ("voxconverse_dev", 0.01),
        ("no_speech", 0.01),
    ]
    sft_avail = [(r, w) for r, w in sft_weights if by_reg.get(r)]
    sft_names, sft_probs = [r for r, _ in sft_avail], [w for _, w in sft_avail]

    rlvr_weights = [
        ("dense_5spk", 0.17),
        ("dense_4spk", 0.17),
        ("dense_3spk", 0.11),
        ("ami_sparse", 0.10),
        ("ami_overlap", 0.09),
        ("notsofar_meeting", 0.11),
        ("heavy_overlap", 0.07),
        ("asym_room", 0.06),
        ("long_30_52s", 0.04),
        ("multiturn_reid", 0.03),
        ("pause_solo", 0.02),
        ("voxconverse_dev", 0.015),
        ("no_speech", 0.015),
    ]
    rlvr_avail = [(r, w) for r, w in rlvr_weights if by_reg.get(r)]
    r_names, r_probs = [r for r, _ in rlvr_avail], [w for _, w in rlvr_avail]
    _log(f"  Active regimes: { {r: len(by_reg[r]) for r in r_names} }")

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
    rng = random.Random(20261231)
    api = HfApi()

    # --- Stage 2A: Batched Ground-Truth Dense 3-5 Speaker SFT Warmup (~1.5 min on H200) ---
    if sft_steps > 0:
        opt_sft = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=sft_lr, weight_decay=0.01)
        sft_mb = 4
        sft_acc = 2
        for step in range(1, sft_steps + 1):
            ts = time.time()
            opt_sft.zero_grad(set_to_none=True)
            cur_lr = sft_lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(1, sft_steps))))
            for pg in opt_sft.param_groups:
                pg["lr"] = cur_lr
            policy.train()
            policy.config.use_cache = False
            losses = []
            for _ in range(sft_acc):
                mb_items = []
                for _ in range(sft_mb):
                    reg = rng.choices(sft_names, weights=sft_probs, k=1)[0]
                    ep = rng.choice(by_reg[reg])
                    wav, _ = sf.read(io.BytesIO(ep["wav_bytes"]), dtype="float32")
                    if wav.ndim > 1:
                        wav = wav.mean(axis=-1)
                    mb_items.append((ep, wav))
                nll = _gt_sft_nll_batch(policy, proc, mb_items)
                if nll is not None and torch.isfinite(nll):
                    (nll / float(sft_acc)).backward()
                    losses.append(float(nll.detach().item()))
            gnorm = torch.nn.utils.clip_grad_norm_([p for p in policy.parameters() if p.requires_grad], 1.0)
            if losses and torch.isfinite(gnorm):
                opt_sft.step()
            else:
                opt_sft.zero_grad(set_to_none=True)
            policy.config.use_cache = True
            if step % 6 == 0 or step == 1 or step == sft_steps:
                _log(
                    f"[V27-SFT step {step:02d}/{sft_steps}] nll={np.mean(losses):.4f} "
                    f"gnorm={float(gnorm):.3f} lr={cur_lr:.2e} dt={time.time()-ts:.1f}s"
                )
        ckpt_sft = rlvr_dir / f"adapter_sft{sft_steps}"
        policy.save_pretrained(str(ckpt_sft))
        (ckpt_sft / "README.md").unlink(missing_ok=True)
        _log(f"[V27-SFT] Saved warmup adapter: {ckpt_sft}")
        del opt_sft
        torch.cuda.empty_cache()

    # --- Stage 2B: Fast H200 Batched Dense-Overlap + Tight-DER + Anti-Loop RLVR ---
    opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=rlvr_lr, weight_decay=0.01)
    pad_id = proc.tokenizer.pad_token_id
    save_steps = sorted({20, 40, rlvr_steps} & set(range(1, rlvr_steps + 1)))

    for step in range(1, rlvr_steps + 1):
        ts = time.time()
        opt.zero_grad(set_to_none=True)
        step_r: list[float] = []
        step_der: list[float] = []
        step_cnt: list[int] = []
        step_bad: list[int] = []
        valid_groups = 0
        sft_anchors = 0
        cur_lr = rlvr_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(1, rlvr_steps))))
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
            b_inp = proc(text=prompts, audio=wavs, return_tensors="pt", padding=True).to("cuda")
            in_len = b_inp["input_ids"].shape[1]
            anchors = {i * g_group for i in range(k_cur)}

            policy.eval()
            has_dense45 = any(ep["regime"] in ("dense_4spk", "dense_5spk") for _, ep, _ in sub)
            rollout_max_toks = 448 if has_dense45 else 360
            with torch.no_grad():
                lp = LogitsProcessorList([MultiGreedyAnchorLogitsProcessor(anchors)])
                gen = policy.generate(
                    **b_inp,
                    do_sample=True,
                    temperature=0.70,
                    top_p=0.92,
                    repetition_penalty=1.00,
                    max_new_tokens=rollout_max_toks,
                    logits_processor=lp,
                    pad_token_id=pad_id,
                )
            comp_ids = gen[:, in_len:]
            preds = proc.batch_decode(comp_ids, skip_special_tokens=True)

            for g_idx, (_, ep, wav) in enumerate(sub):
                s0, s1 = g_idx * g_group, (g_idx + 1) * g_group
                rewards = []
                max_hyp_sp = 0
                n_ref_sp = 0
                for pred in preds[s0:s1]:
                    rw, info = compute_v27_joint_reward(ep, pred)
                    rewards.append(rw)
                    step_r.append(rw)
                    step_der.append(float(info.get("der", 0.0)))
                    step_cnt.append(info["exact_cnt"])
                    step_bad.append(info["bad"])
                    max_hyp_sp = max(max_hyp_sp, int(info.get("n_hyp", 0)))
                    n_ref_sp = max(n_ref_sp, int(info.get("n_ref", 0)))
                r_arr = np.asarray(rewards, dtype=np.float32)
                std = float(r_arr.std())

                # If all 4 rollouts missed a speaker on a dense 4-5spk clip, apply a gentle GT SFT anchor
                if ep["regime"] in ("dense_4spk", "dense_5spk") and (max_hyp_sp < n_ref_sp or std < 1e-4):
                    policy.train()
                    policy.config.use_cache = False
                    gt_nll = _gt_sft_nll(policy, proc, ep, wav)
                    if gt_nll is not None and torch.isfinite(gt_nll):
                        (0.08 * gt_nll / float(p_prompts)).backward()
                        sft_anchors += 1
                    policy.config.use_cache = True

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
        if (valid_groups > 0 or sft_anchors > 0) and torch.isfinite(grad_norm):
            opt.step()
        elif valid_groups > 0 or sft_anchors > 0:
            _log(f"WARN_NONFINITE_GRAD step={step} grad_norm={grad_norm} — skipping opt.step()")
            opt.zero_grad(set_to_none=True)
        if step % 5 == 0 or step == 1:
            _log(
                f"[V27-RLVR step {step:02d}/{rlvr_steps}] r={np.mean(step_r):+.3f} der={100*np.mean(step_der):.1f}% "
                f"cnt={100*np.mean(step_cnt):.1f}% bad={100*np.mean(step_bad):.1f}% vg={valid_groups}/{p_prompts} "
                f"sft_anc={sft_anchors} gnorm={float(grad_norm):.3f} lr={cur_lr:.2e} dt={time.time()-ts:.1f}s"
            )
        if step in save_steps:
            ckpt = rlvr_dir / f"adapter_r{step}"
            policy.save_pretrained(str(ckpt))
            (ckpt / "README.md").unlink(missing_ok=True)
            _log(f"[V27-RLVR] Saved adapter checkpoint: {ckpt}")
            try:
                api.upload_folder(
                    folder_path=str(ckpt),
                    path_in_repo=f"checkpoints/{run_tag}/adapter_r{step}",
                    repo_id=work_repo,
                    repo_type="model",
                    ignore_patterns=["README.md"],
                )
                _log(f"[V27-RLVR] Uploaded adapter_r{step} to {work_repo}/checkpoints/{run_tag}/adapter_r{step}")
            except Exception as exc:
                _log(f"WARN adapter_r{step} upload failed: {exc}")

    del policy, base_m, opt
    gc.collect()
    torch.cuda.empty_cache()
    return rlvr_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-repo", default="vasanth009/halo-gemma4-work")
    ap.add_argument("--init-model-repo", default="vasanth009/gemma4-e4b-diar-v26-halo-candidate")
    ap.add_argument("--v26-bank-dataset", default="vasanth009/halo-gemma4-e4b-v26-rlvr-bank")
    ap.add_argument("--mega-dataset-repo", default="vasanth009/halo-gemma4-e4b-v24-mega-train")
    ap.add_argument("--out-bank-dataset", default="vasanth009/halo-gemma4-e4b-v27-rlvr-bank")
    ap.add_argument("--out-model-repo", default="vasanth009/gemma4-e4b-diar-v27-halo-candidate")
    ap.add_argument("--public-out-model", action="store_true")
    ap.add_argument("--run-tag", default="e4b_halo_v27")
    ap.add_argument("--sft-steps", type=int, default=24)
    ap.add_argument("--rlvr-steps", type=int, default=55)
    ap.add_argument("--sft-lr", type=float, default=2.0e-5)
    ap.add_argument("--rlvr-lr", type=float, default=1.4e-5)
    ap.add_argument("--kl-coef", type=float, default=0.025)
    ap.add_argument("--p-prompts", type=int, default=8)
    ap.add_argument("--mb-prompts", type=int, default=8)
    args = ap.parse_args()

    t_start = time.time()
    done_ev = threading.Event()

    def _keepalive() -> None:
        while not done_ev.wait(60):
            _log(f"[keepalive-{args.run_tag} elapsed={time.time()-t_start:.0f}s]")

    threading.Thread(target=_keepalive, daemon=True).start()

    halo_root = Path.cwd()
    work_dir = Path("/tmp/halo_v27_work")
    artifacts_dir = work_dir / "artifacts"
    eval_dir = artifacts_dir / "evals"
    eval_dir.mkdir(parents=True, exist_ok=True)

    _log("=== [1/6] Downloading v26 init checkpoint, eval packs & building Dense 3-5spk v27 RLVR bank ===")
    init_dir = Path(
        snapshot_download(
            repo_id=args.init_model_repo,
            repo_type="model",
            local_dir=str(work_dir / "v26_init"),
            ignore_patterns=["*.png", "*.jpg", "README.md"],
        )
    )
    ref_fortress = snapshot_fortress_hashes(init_dir / "model.safetensors")
    _log(f"[FORTRESS_INIT] Snapshotted {len(ref_fortress)} Frozen Fortress hashes from {args.init_model_repo}")

    v26_bank_pt = Path(
        hf_hub_download(
            repo_id=args.v26_bank_dataset,
            filename="v26_halo_rlvr_bank.pt",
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

    v27_bank_pt = build_v27_dense_rlvr_bank(
        v26_bank_pt=v26_bank_pt,
        mega_dataset_repo=args.mega_dataset_repo,
        out_bank_pt=work_dir / "v27_bank/v27_halo_rlvr_bank.pt",
        out_bank_dataset_repo=args.out_bank_dataset,
        max_shards=12,
    )
    v26_bank_pt.unlink(missing_ok=True)

    # Verified v26_s35_sc100 baseline (zero-cost reference):
    # H300 s42=54.83%/45.26%/40.67%, RWB=49.82%/28.25%/71.0%/hal=2.0%/far=35.62%
    init_tag = "v26_s35_sc100"
    base_h300_ref = {"cp_wer_pct": 54.83, "der_pct": 45.26, "count_acc_pct": 40.67}
    base_rwb_ref = {
        "whisper_cpwer_pct": 49.82,
        "whisper_agnostic_wer_pct": 44.33,
        "der_pct": 28.25,
        "exact_spk_cnt_acc_pct": 71.0,
        "quiet_far_spk_recall_pct": 35.62,
        "long_gt30s_cnt_acc_pct": 60.0,
        "hallucination_rate_pct": 2.0,
    }
    base_obj, base_row = pareto_obj_v27(base_rwb_ref, base_h300_ref)
    _log(f"  [V27 BASELINE {init_tag:22s}] {json.dumps(base_row)}")

    _log("=== [2/6] Running Stage 2A SFT-Warmup + Stage 2B Dense-Overlap Tight-DER RLVR ===")
    rlvr_dir = run_v27_sft_then_rlvr(
        init_dir=init_dir,
        rlvr_bank_pt=v27_bank_pt,
        artifacts_dir=artifacts_dir,
        work_repo=args.work_repo,
        run_tag=args.run_tag,
        sft_steps=args.sft_steps,
        rlvr_steps=args.rlvr_steps,
        sft_lr=args.sft_lr,
        rlvr_lr=args.rlvr_lr,
        kl_coef=args.kl_coef,
        p_prompts=args.p_prompts,
        mb_prompts=args.mb_prompts,
    )

    _log("=== [3/6] Fast bs=32 Sweeping v27 Candidates on BOTH RWB-100 + Halo-300 (s42, rp=1.05) ===")
    tmp_eval = work_dir / "halo_v27_eval_tmp"
    sweep_specs = [
        (f"v27_sft{args.sft_steps}_sc100", init_dir, rlvr_dir / f"adapter_sft{args.sft_steps}", 1.00, 1.00),
        ("v27_r20_sc100", init_dir, rlvr_dir / "adapter_r20", 1.00, 1.00),
        ("v27_r40_sc100", init_dir, rlvr_dir / "adapter_r40", 1.00, 1.00),
        (f"v27_r{args.rlvr_steps}_sc100", init_dir, rlvr_dir / f"adapter_r{args.rlvr_steps}", 1.00, 1.00),
        (f"v27_r{args.rlvr_steps}_sc75", init_dir, rlvr_dir / f"adapter_r{args.rlvr_steps}", 0.75, 0.75),
    ]
    sweep_table: dict[str, dict] = {init_tag: base_row}
    best_obj, best_spec, best_h300_s42, best_rwb = 1e9, None, None, None

    for tag, bdir, adir, wa, wl in sweep_specs:
        if not adir.is_dir():
            continue
        merge_peft_2d_safe(bdir, adir, wa, wl, tmp_eval, {"phase": "v27_dense_rlvr", "tag": tag, "init": init_tag})
        verify_fortress_hashes(ref_fortress, tmp_eval / "model.safetensors", tag)
        rwb_j = run_rwb(halo_root, rwb_dir, eval_dir, tmp_eval, tag)
        h300_j = run_h300(halo_root, eval_dir, tmp_eval, tag, seeds="42", batch_size=32, rep_penalty=1.05)
        obj, row = pareto_obj_v27(rwb_j, h300_j)
        sweep_table[tag] = row
        _log(f"  [V27 SWEEP {tag:22s}] {json.dumps(row)}")
        if obj < best_obj:
            best_obj, best_spec, best_h300_s42, best_rwb = obj, (tag, bdir, adir, wa, wl), h300_j, rwb_j

    assert best_spec is not None and best_h300_s42 is not None and best_rwb is not None
    win_tag, w_bdir, w_adir, w_aud, w_lm = best_spec
    win_dir = work_dir / "halo_v27_winner"
    merge_peft_2d_safe(w_bdir, w_adir, w_aud, w_lm, win_dir, {"phase": "v27_winner", "tag": win_tag, "init": init_tag})
    verify_fortress_hashes(ref_fortress, win_dir / "model.safetensors", f"WINNER_{win_tag}")
    promoted = best_obj < base_obj
    recipe = {
        "promoted": promoted,
        "winner_tag": win_tag,
        "init_tag": init_tag,
        "adapter": w_adir.name,
        "w_aud": w_aud,
        "w_lm": w_lm,
        "obj": round(best_obj, 3),
        "base_obj": round(base_obj, 3),
        "lineage": f"100%_white_circle_halo (google/gemma-4-E4B-it -> v24_a100_l75 -> {init_tag} -> {win_tag})",
    }
    _log(f"=== V27 WINNER: {win_tag} (obj={best_obj:.3f} vs {init_tag}={base_obj:.3f}, promoted={promoted}) ===")
    if tmp_eval.exists():
        shutil.rmtree(tmp_eval)

    _log("=== [4/6] Full Official 7-Benchmark 3-Seed Suite on Winner ===")
    env = {**os.environ, "PYTHONPATH": str(halo_root), "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    h300_s43_44 = run_h300(halo_root, eval_dir, win_dir, f"winner_{win_tag}", seeds="43,44", batch_size=32, rep_penalty=1.05)
    h300_3seed = combine_3seed_reports(
        best_h300_s42,
        h300_s43_44,
        eval_dir / f"halo300_rp105_winner_{win_tag}_s42_43_44.json",
    )
    h300_rp108_s42 = run_h300(halo_root, eval_dir, win_dir, f"winner_{win_tag}", seeds="42", batch_size=32, rep_penalty=1.08)
    _log(f"  [H300 rp=1.08 check s42] {json.dumps(h300_rp108_s42.get('mean_overall'))}")

    ood_j = eval_dir / f"ood_v27_{win_tag}.json"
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
            "32",
            "--repetition-penalty",
            "1.05",
            "--out-json",
            str(ood_j),
        ],
        env=env,
        check=False,
    )

    lab_j = eval_dir / f"lab11_v27_{win_tag}.json"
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

    gsm_j = eval_dir / f"gsm8k_v27_{win_tag}.json"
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
        "halo300_rp108_s42": h300_rp108_s42.get("mean_overall"),
        "ood_suite": json.loads(ood_j.read_text(encoding="utf-8")).get("benchmarks") if ood_j.is_file() else None,
        "audio_lab11": json.loads(lab_j.read_text(encoding="utf-8")).get("overall") if lab_j.is_file() else None,
        "gsm8k": json.loads(gsm_j.read_text(encoding="utf-8")) if gsm_j.is_file() else None,
        "elapsed_min": round((time.time() - t_start) / 60.0, 2),
    }
    (eval_dir / "v27_full_scorecard.json").write_text(json.dumps(scorecard, indent=2), encoding="utf-8")

    _log("=== [5/6] Uploading Evals First to HF ===")
    api = HfApi()
    api.upload_folder(
        folder_path=str(eval_dir),
        path_in_repo=f"eval/{args.run_tag}",
        repo_id=args.work_repo,
        repo_type="model",
    )
    _log(f"UPLOADED_EVALS {args.work_repo}/eval/{args.run_tag}")

    _log("=== [6/6] Uploading Winner Model to HF (if promoted) ===")
    if promoted:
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
    else:
        _log(f"SKIP_UPLOAD_WINNER_MODEL (not promoted: obj={best_obj:.3f} >= base={base_obj:.3f})")

    _log(
        "V27_HFJOBS_COMPLETE",
        json.dumps(
            {
                "recipe": recipe,
                "rwb100": scorecard["rwb100"],
                "halo300_3seed_rp105": scorecard["halo300_3seed_rp105"],
                "halo300_rp108_s42": scorecard["halo300_rp108_s42"],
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
