"""Reproducible multi-seed evaluator for joint overlapping speaker diarisation and STT."""

import argparse
import io
import json
import math
import re
import sys
import time
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from huggingface_hub import HfApi
from peft import PeftModel
from scipy.io import wavfile
from scipy.optimize import linear_sum_assignment
from scipy.signal import resample_poly
from transformers import AutoModelForMultimodalLM, AutoProcessor

from competition.monotonic_ts import is_monotonic_ts_text, load_model_prompt_override, parse_monotonic_ts

TARGET_SR = 16000
LINE_RE = re.compile(
    r"^\s*(?:\[\s*(\d+(?:\.\d+)?)\s*[-–]\s*(\d+(?:\.\d+)?)\s*\]\s*)?"
    r"(?:<\s*(spk\d+)\s*>|(?:speaker\s*(\d+))\s*:?)\s*(.+?)\s*$",
    re.IGNORECASE,
)


def normalize_text(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9'\s]", " ", (text or "").lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def decode_wav_bytes(wav_bytes: bytes) -> np.ndarray:
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as handle:
            ch = handle.getnchannels()
            sw = handle.getsampwidth()
            sr = handle.getframerate()
            frames = handle.readframes(handle.getnframes())
        if sw == 2:
            arr = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
            if ch > 1:
                arr = arr.reshape(-1, ch).mean(axis=-1)
            if sr != TARGET_SR and arr.size > 0:
                g = math.gcd(int(sr), TARGET_SR)
                arr = resample_poly(arr, TARGET_SR // g, int(sr) // g).astype(np.float32)
            return np.ascontiguousarray(arr, dtype=np.float32)
    except wave.Error:
        pass
    sr, raw = wavfile.read(io.BytesIO(wav_bytes))
    arr = np.asarray(raw)
    if arr.dtype.kind in ("i", "u"):
        arr = arr.astype(np.float32) / float(np.iinfo(arr.dtype).max)
    else:
        arr = arr.astype(np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if sr != TARGET_SR and arr.size > 0:
        g = math.gcd(int(sr), TARGET_SR)
        arr = resample_poly(arr, TARGET_SR // g, int(sr) // g).astype(np.float32)
    return np.ascontiguousarray(arr, dtype=np.float32)


def word_edit_distance(ref_words: list[str], hyp_words: list[str]) -> int:
    n, m = len(ref_words), len(hyp_words)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        rw = ref_words[i - 1]
        for j in range(1, m + 1):
            cost = 0 if rw == hyp_words[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m]


def parse_predicted_segments(raw_text: str, duration_sec: float) -> list[dict]:
    if re.fullmatch(r"\s*\[?\s*no[_\s-]*speech\s*\]?\s*", raw_text or "", flags=re.IGNORECASE):
        return []
    if is_monotonic_ts_text(raw_text or ""):
        m_segs = parse_monotonic_ts(raw_text, duration_sec)
        if m_segs:
            return [
                {
                    "start": float(s["start"]),
                    "end": float(s["end"]),
                    "speaker": str(s["speaker"]),
                    "text": normalize_text(s["text"]),
                }
                for s in m_segs
                if normalize_text(s["text"])
            ]
    segs = []
    for line in (raw_text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        m = LINE_RE.match(line)
        if m:
            t0_s, t1_s, spk_tag, spk_num, txt = m.groups()
            clean = normalize_text(txt)
            if not clean:
                continue
            spk = spk_tag.lower() if spk_tag else f"spk{spk_num}"
            t0 = float(t0_s) if t0_s is not None else 0.0
            t1 = float(t1_s) if t1_s is not None else duration_sec
            t0 = max(0.0, min(duration_sec, t0))
            t1 = max(t0 + 0.1, min(duration_sec, t1))
            segs.append({"start": t0, "end": t1, "speaker": spk, "text": clean})
    if not segs:
        fallback = normalize_text(re.sub(r"<[^>]+>", " ", raw_text or ""))
        if fallback:
            segs.append({"start": 0.0, "end": max(0.5, duration_sec), "speaker": "spk1", "text": fallback})
    return segs


def score_clip(ref_segs: list[dict], hyp_segs: list[dict], duration_sec: float, collar_sec: float = 5.0) -> dict:
    ref_by_spk: dict[str, list[dict]] = defaultdict(list)
    hyp_by_spk: dict[str, list[dict]] = defaultdict(list)
    for s in ref_segs:
        ref_by_spk[s["speaker"]].append(s)
    for s in hyp_segs:
        hyp_by_spk[s["speaker"]].append(s)

    ref_spks = sorted(ref_by_spk.keys())
    hyp_spks = sorted(hyp_by_spk.keys())
    n_ref = len(ref_spks)
    n_hyp = len(hyp_spks)
    dim = max(n_ref, n_hyp, 1)

    cost_cp = np.zeros((dim, dim), dtype=np.float64)
    cost_tcp = np.zeros((dim, dim), dtype=np.float64)
    ref_words_map = {
        s: " ".join(x["text"] for x in sorted(ref_by_spk[s], key=lambda u: u["start"])).split() for s in ref_spks
    }
    hyp_words_map = {
        s: " ".join(x["text"] for x in sorted(hyp_by_spk[s], key=lambda u: u["start"])).split() for s in hyp_spks
    }

    for i in range(dim):
        rw = ref_words_map[ref_spks[i]] if i < n_ref else []
        r_list = ref_by_spk[ref_spks[i]] if i < n_ref else []
        for j in range(dim):
            hw = hyp_words_map[hyp_spks[j]] if j < n_hyp else []
            h_list = hyp_by_spk[hyp_spks[j]] if j < n_hyp else []
            cost_cp[i, j] = word_edit_distance(rw, hw)
            if not r_list or not h_list:
                cost_tcp[i, j] = len(rw) + len(hw)
            else:
                filtered_hw = []
                for h_seg in sorted(h_list, key=lambda u: u["start"]):
                    if any(
                        not (h_seg["end"] < r_seg["start"] - collar_sec or h_seg["start"] > r_seg["end"] + collar_sec)
                        for r_seg in r_list
                    ):
                        filtered_hw.extend(h_seg["text"].split())
                extra_unmatched = len(hw) - len(filtered_hw)
                cost_tcp[i, j] = word_edit_distance(rw, filtered_hw) + extra_unmatched

    r_ind, c_ind = linear_sum_assignment(cost_cp)
    cp_edits = float(cost_cp[r_ind, c_ind].sum())
    r_t, c_t = linear_sum_assignment(cost_tcp)
    tcp_edits = float(cost_tcp[r_t, c_t].sum())
    total_ref_words = max(1, sum(len(w) for w in ref_words_map.values()))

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
    matched_frames = sum(
        float(np.sum(ref_grid[r] * hyp_grid[c])) for r, c in zip(dr_ind, dc_ind, strict=True) if r < n_ref and c < n_hyp
    )
    ref_cnt = ref_grid.sum(axis=0) if n_ref > 0 else np.zeros(n_frames)
    hyp_cnt = hyp_grid.sum(axis=0) if n_hyp > 0 else np.zeros(n_frames)
    total_speech_frames = max(1.0, float(ref_cnt.sum()))
    miss = float(np.maximum(ref_cnt - hyp_cnt, 0.0).sum())
    fa = float(np.maximum(hyp_cnt - ref_cnt, 0.0).sum())
    conf = max(0.0, float(np.minimum(ref_cnt, hyp_cnt).sum()) - matched_frames)

    return {
        "cp_edits": cp_edits,
        "tcp_edits": tcp_edits,
        "ref_words": total_ref_words,
        "der_num": miss + fa + conf,
        "der_den": total_speech_frames,
        "der_miss": miss,
        "der_fa": fa,
        "der_conf": conf,
        "count_exact": 1.0 if n_hyp == n_ref else 0.0,
        "count_abs_err": abs(n_hyp - n_ref),
    }


def evaluate_model_once(
    model,
    processor,
    dataset,
    max_samples: int,
    batch_size: int,
    max_new_tokens: int,
    seed: int,
    repetition_penalty: float = 1.08,
    prompt_override: str | None = None,
) -> dict:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    eos_ids: list[int] = []
    if processor.tokenizer.eos_token_id is not None:
        eos_ids.append(int(processor.tokenizer.eos_token_id))
    turn_id = processor.tokenizer.convert_tokens_to_ids("<turn|>")
    if isinstance(turn_id, int) and turn_id >= 0 and turn_id not in eos_ids:
        eos_ids.append(turn_id)

    total = len(dataset) if max_samples <= 0 else min(max_samples, len(dataset))
    agg_all = defaultdict(float)
    agg_by_source: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    sample_previews = []

    for start in range(0, total, batch_size):
        end = min(total, start + batch_size)
        rows = [dataset[i] for i in range(start, end)]
        prompts = []
        audios = []
        metas = []
        for row in rows:
            if prompt_override:
                user_only = [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": prompt_override}]}]
            else:
                msgs = json.loads(row["messages"]) if isinstance(row["messages"], str) else row["messages"]
                user_only = [m for m in msgs if m["role"] != "assistant"]
            prompts.append(processor.apply_chat_template(user_only, tokenize=False, add_generation_prompt=True))
            audios.append(decode_wav_bytes(row["audios"][0]))
            metas.append(json.loads(row["meta"]))

        inputs = processor(text=prompts, audio=audios, return_tensors="pt", padding=True, add_special_tokens=False)
        inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        in_len = inputs["input_ids"].shape[-1]

        gen_kwargs: dict = {
            "max_new_tokens": max_new_tokens,
            "do_sample": True,
            "temperature": 0.2,
            "top_p": 0.95,
            "repetition_penalty": repetition_penalty,
        }
        if eos_ids:
            gen_kwargs["eos_token_id"] = eos_ids

        with torch.inference_mode():
            gen = model.generate(**inputs, **gen_kwargs)

        for idx, meta in enumerate(metas):
            pred_text = processor.decode(gen[idx, in_len:], skip_special_tokens=True)
            hyp_segs = parse_predicted_segments(pred_text, float(meta["duration_sec"]))
            sc = score_clip(meta["segments"], hyp_segs, float(meta["duration_sec"]))
            src = meta["source"]
            if src == "ami_sdm":
                src = "ami_sdm_overlap" if meta.get("num_overlaps", 0) >= 1 else "ami_sdm_clean"
            for bucket in (agg_all, agg_by_source[src]):
                for k, v in sc.items():
                    bucket[k] += v
                bucket["n"] += 1.0
            if len(sample_previews) < 4:
                sample_previews.append({"source": src, "meta_spk": meta["num_speakers"], "pred": pred_text[:300]})
        if end == total or (end // max(1, batch_size)) % 5 == 0:
            sys.stdout.write(f"[eval seed={seed}] {end}/{total}\n")
            sys.stdout.flush()

    def finalize(b: dict[str, float]) -> dict:
        cp_wer = b["cp_edits"] / max(1.0, b["ref_words"])
        tcp_wer = b["tcp_edits"] / max(1.0, b["ref_words"])
        der = b["der_num"] / max(1.0, b["der_den"])
        return {
            "n": int(b["n"]),
            "cp_wer_pct": round(cp_wer * 100.0, 2),
            "word_acc_pct": round((1.0 - cp_wer) * 100.0, 2),
            "tcp_wer_pct": round(tcp_wer * 100.0, 2),
            "der_pct": round(der * 100.0, 2),
            "count_acc_pct": round((b["count_exact"] / max(1.0, b["n"])) * 100.0, 2),
            "count_mae": round(b["count_abs_err"] / max(1.0, b["n"]), 3),
        }

    return {
        "seed": seed,
        "overall": finalize(agg_all),
        "by_source": {k: finalize(v) for k, v in sorted(agg_by_source.items())},
        "previews": sample_previews,
    }


def _is_peft_adapter(model_id: str) -> bool:
    local = Path(model_id)
    if local.exists():
        return (local / "adapter_config.json").is_file()
    try:
        files = HfApi().list_repo_files(repo_id=model_id, repo_type="model")
    except Exception:
        return False
    return "adapter_config.json" in files


def load_eval_model(model_id: str, base_model_id: str):
    if torch.cuda.is_available():
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
    dev_map = "auto" if torch.cuda.is_available() else ({"": "mps"} if torch.backends.mps.is_available() else None)
    attn_impl = {"": "sdpa", "text_config": "sdpa", "vision_config": "sdpa", "audio_config": "eager"}
    if _is_peft_adapter(model_id):
        base = AutoModelForMultimodalLM.from_pretrained(
            base_model_id,
            dtype=torch.bfloat16,
            device_map=dev_map,
            attn_implementation=attn_impl,
        )
        model = PeftModel.from_pretrained(base, model_id).merge_and_unload()
    else:
        model = AutoModelForMultimodalLM.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            device_map=dev_map,
            attn_implementation=attn_impl,
        )
    model.eval()
    return model


def score_model_report(model_id: str, base_model_id: str, processor, ds, args, seeds: list[int]) -> dict:
    t0 = time.time()
    prompt_override = load_model_prompt_override(model_id)
    model = load_eval_model(model_id, base_model_id)
    per_seed = [
        evaluate_model_once(
            model,
            processor,
            ds,
            args.max_samples,
            args.batch_size,
            args.max_new_tokens,
            seed,
            repetition_penalty=args.repetition_penalty,
            prompt_override=prompt_override,
        )
        for seed in seeds
    ]
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    mean_cp = float(np.mean([r["overall"]["cp_wer_pct"] for r in per_seed]))
    mean_tcp = float(np.mean([r["overall"]["tcp_wer_pct"] for r in per_seed]))
    mean_der = float(np.mean([r["overall"]["der_pct"] for r in per_seed]))
    mean_cnt = float(np.mean([r["overall"]["count_acc_pct"] for r in per_seed]))
    std_cp = float(np.std([r["overall"]["cp_wer_pct"] for r in per_seed]))
    std_der = float(np.std([r["overall"]["der_pct"] for r in per_seed]))

    return {
        "model": model_id,
        "eval_dataset": args.eval_dataset,
        "seeds": seeds,
        "elapsed_sec": round(time.time() - t0, 1),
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--trained-model", type=str, default=None)
    parser.add_argument("--base-model", type=str, default="google/gemma-4-E2B-it")
    parser.add_argument("--eval-dataset", type=str, required=True)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--seeds", type=str, default="42,43,44")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--repetition-penalty", type=float, default=1.08)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    processor = AutoProcessor.from_pretrained(args.base_model)
    processor.tokenizer.padding_side = "left"
    if args.eval_dataset.endswith(".parquet") and Path(args.eval_dataset).is_file():
        ds = load_dataset("parquet", data_files=args.eval_dataset, split="train")
    else:
        ds = load_dataset(args.eval_dataset, split=args.split)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    primary = score_model_report(args.model, args.base_model, processor, ds, args, seeds)
    if args.trained_model:
        trained = score_model_report(args.trained_model, args.base_model, processor, ds, args, seeds)
        b_m = primary["mean_overall"]
        t_m = trained["mean_overall"]
        report = {
            "base": primary,
            "trained": trained,
            "delta": {
                "cp_wer_delta_pct": round(t_m["cp_wer_pct"] - b_m["cp_wer_pct"], 2),
                "word_acc_gain_pct": round(t_m["word_acc_pct"] - b_m["word_acc_pct"], 2),
                "tcp_wer_delta_pct": round(t_m["tcp_wer_pct"] - b_m["tcp_wer_pct"], 2),
                "der_delta_pct": round(t_m["der_pct"] - b_m["der_pct"], 2),
                "count_acc_gain_pct": round(t_m["count_acc_pct"] - b_m["count_acc_pct"], 2),
            },
        }
        summary = {"base": b_m, "trained": t_m, "delta": report["delta"]}
    else:
        report = primary
        summary = primary["mean_overall"]

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
