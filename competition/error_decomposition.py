"""Deep error decomposition for joint diarisation + STT:
- ASR vs Speaker Attribution gap: compares speaker-agnostic WER (all words concatenated) vs cpWER
- Exact edit breakdown: Substitutions / Deletions / Insertions
- Exact DER breakdown: Missed Speech / False Alarm / Speaker Confusion
- Speaker count bias: under-counting vs over-counting rate
"""

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from scipy.optimize import linear_sum_assignment
from transformers import AutoProcessor

from competition.eval_diarization_stt import (
    decode_wav_bytes,
    load_eval_model,
    parse_predicted_segments,
    word_edit_distance,
)


def edit_ops(ref: list[str], hyp: list[str]) -> tuple[int, int, int]:
    """Return (substitutions, deletions, insertions)."""
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        rw = ref[i - 1]
        for j in range(1, m + 1):
            c = 0 if rw == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + c)
    i, j = n, m
    sub = dele = ins = 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref[i - 1] == hyp[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            sub += 1
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            dele += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return sub, dele, ins


def decompose_clip(ref_segs: list[dict], hyp_segs: list[dict], duration_sec: float) -> dict:
    ref_by_spk: dict[str, list[dict]] = defaultdict(list)
    hyp_by_spk: dict[str, list[dict]] = defaultdict(list)
    for s in ref_segs:
        ref_by_spk[s["speaker"]].append(s)
    for s in hyp_segs:
        hyp_by_spk[s["speaker"]].append(s)
    ref_spks = sorted(ref_by_spk)
    hyp_spks = sorted(hyp_by_spk)
    n_ref, n_hyp = len(ref_spks), len(hyp_spks)
    dim = max(n_ref, n_hyp, 1)

    rw_map = {s: " ".join(x["text"] for x in sorted(ref_by_spk[s], key=lambda u: u["start"])).split() for s in ref_spks}
    hw_map = {s: " ".join(x["text"] for x in sorted(hyp_by_spk[s], key=lambda u: u["start"])).split() for s in hyp_spks}
    cost = np.zeros((dim, dim), dtype=np.float64)
    for i in range(dim):
        rw = rw_map[ref_spks[i]] if i < n_ref else []
        for j in range(dim):
            hw = hw_map[hyp_spks[j]] if j < n_hyp else []
            cost[i, j] = word_edit_distance(rw, hw)
    r_ind, c_ind = linear_sum_assignment(cost)

    cp_sub = cp_del = cp_ins = 0
    for ri, ci in zip(r_ind, c_ind, strict=True):
        rw = rw_map[ref_spks[ri]] if ri < n_ref else []
        hw = hw_map[hyp_spks[ci]] if ci < n_hyp else []
        s, d, ins = edit_ops(rw, hw)
        cp_sub += s
        cp_del += d
        cp_ins += ins

    # Speaker-agnostic WER (all segments ordered chronologically ignoring speaker tags)
    ref_all_w = " ".join(x["text"] for x in sorted(ref_segs, key=lambda u: u["start"])).split()
    hyp_all_w = " ".join(x["text"] for x in sorted(hyp_segs, key=lambda u: u["start"])).split()
    agn_edits = word_edit_distance(ref_all_w, hyp_all_w)

    n_frames = max(1, int(math.ceil(duration_sec * 10.0)))
    ref_grid = np.zeros((n_ref, n_frames), dtype=np.float32)
    hyp_grid = np.zeros((n_hyp, n_frames), dtype=np.float32)
    for i, spk in enumerate(ref_spks):
        for seg in ref_by_spk[spk]:
            f0 = max(0, int(round(seg["start"] * 10.0)))
            f1 = min(n_frames, max(f0 + 1, int(round(seg["end"] * 10.0))))
            ref_grid[i, f0:f1] = 1.0
    for j, spk in enumerate(hyp_spks):
        for seg in hyp_by_spk[spk]:
            f0 = max(0, int(round(seg["start"] * 10.0)))
            f1 = min(n_frames, max(f0 + 1, int(round(seg["end"] * 10.0))))
            hyp_grid[j, f0:f1] = 1.0
    der_cost = np.zeros((dim, dim), dtype=np.float64)
    for i in range(n_ref):
        for j in range(n_hyp):
            der_cost[i, j] = -float(np.sum(ref_grid[i] * hyp_grid[j]))
    dr_ind, dc_ind = linear_sum_assignment(der_cost)
    matched = sum(float(np.sum(ref_grid[r] * hyp_grid[c])) for r, c in zip(dr_ind, dc_ind, strict=True) if r < n_ref and c < n_hyp)
    ref_cnt = ref_grid.sum(axis=0) if n_ref > 0 else np.zeros(n_frames)
    hyp_cnt = hyp_grid.sum(axis=0) if n_hyp > 0 else np.zeros(n_frames)
    speech_f = max(1.0, float(ref_cnt.sum()))
    miss = float(np.maximum(ref_cnt - hyp_cnt, 0.0).sum())
    fa = float(np.maximum(hyp_cnt - ref_cnt, 0.0).sum())
    conf = max(0.0, float(np.minimum(ref_cnt, hyp_cnt).sum()) - matched)

    return {
        "ref_words": max(1, len(ref_all_w)),
        "cp_sub": cp_sub,
        "cp_del": cp_del,
        "cp_ins": cp_ins,
        "cp_edits": cp_sub + cp_del + cp_ins,
        "agn_edits": agn_edits,
        "der_den": speech_f,
        "miss": miss,
        "fa": fa,
        "conf": conf,
        "under_cnt": 1.0 if n_hyp < n_ref else 0.0,
        "exact_cnt": 1.0 if n_hyp == n_ref else 0.0,
        "over_cnt": 1.0 if n_hyp > n_ref else 0.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--base-model", type=str, default="google/gemma-4-E2B-it")
    parser.add_argument("--eval-dataset", type=str, default="vasanth009/halo-gemma4-clean-eval")
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    proc = AutoProcessor.from_pretrained(args.base_model)
    proc.tokenizer.padding_side = "left"
    eos_ids = [int(proc.tokenizer.eos_token_id)]
    tid = proc.tokenizer.convert_tokens_to_ids("<turn|>")
    if isinstance(tid, int) and tid >= 0 and tid not in eos_ids:
        eos_ids.append(tid)

    ds = load_dataset(args.eval_dataset, split="test")
    mdl = load_eval_model(args.model, args.base_model)
    agg_all = defaultdict(float)
    agg_src: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))

    torch.manual_seed(42)
    for start in range(0, len(ds), 16):
        rows = [ds[i] for i in range(start, min(len(ds), start + 16))]
        prompts, audios, metas = [], [], []
        for r in rows:
            msgs = json.loads(r["messages"]) if isinstance(r["messages"], str) else r["messages"]
            prompts.append(proc.apply_chat_template([m for m in msgs if m["role"] != "assistant"], tokenize=False, add_generation_prompt=True))
            audios.append(decode_wav_bytes(r["audios"][0]))
            metas.append(json.loads(r["meta"]))
        inp = proc(text=prompts, audio=audios, return_tensors="pt", padding=True, add_special_tokens=False)
        inp = {k: v.to(mdl.device) if hasattr(v, "to") else v for k, v in inp.items()}
        ilen = inp["input_ids"].shape[1]
        with torch.inference_mode():
            gen = mdl.generate(**inp, max_new_tokens=384, do_sample=True, temperature=0.2, top_p=0.95, repetition_penalty=1.08, eos_token_id=eos_ids)
        for j, meta in enumerate(metas):
            pred = proc.decode(gen[j, ilen:], skip_special_tokens=True)
            hyp = parse_predicted_segments(pred, float(meta["duration_sec"]))
            sc = decompose_clip(meta["segments"], hyp, float(meta["duration_sec"]))
            src = meta["source"]
            if src == "ami_sdm":
                src = "ami_sdm_overlap" if meta.get("num_overlaps", 0) >= 1 else "ami_sdm_clean"
            for b in (agg_all, agg_src[src]):
                for k, v in sc.items():
                    b[k] += v
                b["n"] += 1.0

    def fin(b):
        rw = max(1.0, b["ref_words"])
        dd = max(1.0, b["der_den"])
        n = max(1.0, b["n"])
        cp = 100.0 * b["cp_edits"] / rw
        agn = 100.0 * b["agn_edits"] / rw
        return {
            "n": int(n),
            "cp_wer_pct": round(cp, 2),
            "agnostic_wer_pct": round(agn, 2),
            "spk_attr_gap_pct": round(cp - agn, 2),
            "sub_pct": round(100.0 * b["cp_sub"] / rw, 2),
            "del_pct": round(100.0 * b["cp_del"] / rw, 2),
            "ins_pct": round(100.0 * b["cp_ins"] / rw, 2),
            "der_pct": round(100.0 * (b["miss"] + b["fa"] + b["conf"]) / dd, 2),
            "miss_pct": round(100.0 * b["miss"] / dd, 2),
            "fa_pct": round(100.0 * b["fa"] / dd, 2),
            "conf_pct": round(100.0 * b["conf"] / dd, 2),
            "under_cnt_pct": round(100.0 * b["under_cnt"] / n, 1),
            "exact_cnt_pct": round(100.0 * b["exact_cnt"] / n, 1),
            "over_cnt_pct": round(100.0 * b["over_cnt"] / n, 1),
        }

    report = {"model": args.model, "overall": fin(agg_all), "by_source": {k: fin(v) for k, v in sorted(agg_src.items())}}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
