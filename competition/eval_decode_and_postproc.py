"""Fast decoding + deterministic post-processing benchmarker on 300 unseen v3 eval clips."""

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoProcessor

from competition.eval_diarization_stt import (
    LINE_RE,
    decode_wav_bytes,
    load_eval_model,
    normalize_text,
    parse_predicted_segments,
    score_clip,
)

PURE_TAG_RE = re.compile(r"^(?:filllaugh|fill|laugh|unknown|inaudible|unk|\s)+$", re.IGNORECASE)
ONE_WORD_BC = frozenset(
    {"yeah", "yep", "yes", "um", "uh", "mm", "mmm", "hmm", "okay", "ok", "oh", "ba", "mhm"}
)


def postprocess_predictions(raw_text: str, duration_sec: float, *, strip_pure_tags: bool = True, dedup_loops: bool = True) -> list[dict]:
    segs = []
    seen_recent: list[tuple[str, str]] = []
    last_seg_idx_by_spk: dict[str, int] = {}
    for line in (raw_text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        m = LINE_RE.match(line)
        if not m:
            continue
        t0_s, t1_s, spk_tag, spk_num, txt = m.groups()
        clean = normalize_text(txt)
        if not clean:
            continue
        if strip_pure_tags and PURE_TAG_RE.fullmatch(clean):
            continue
        spk = spk_tag.lower() if spk_tag else f"spk{spk_num}"
        t0 = float(t0_s) if t0_s is not None else 0.0
        if t0 >= duration_sec - 0.05:
            continue
        t0 = max(0.0, t0)
        t1 = float(t1_s) if t1_s is not None else duration_sec
        if t1 <= t0:
            est_dur = max(0.3, min(4.0, 0.28 * len(clean.split())))
            t1 = min(duration_sec, t0 + est_dur)
        t1 = min(duration_sec, max(t0 + 0.1, t1))
        if dedup_loops:
            prev_idx = last_seg_idx_by_spk.get(spk)
            if (
                prev_idx is not None
                and clean in ONE_WORD_BC
                and segs[prev_idx]["text"] == clean
                and 0.0 <= (t0 - segs[prev_idx]["end"]) <= 0.10 + 1e-6
            ):
                segs[prev_idx]["end"] = max(segs[prev_idx]["end"], t1)
                continue
            key = (spk, clean)
            if len(seen_recent) >= 2 and seen_recent[-1] == key and seen_recent[-2] == key:
                continue
            if seen_recent and seen_recent[-1] == key and segs and abs(t0 - segs[-1]["start"]) < 0.8:
                continue
            seen_recent.append(key)
        last_seg_idx_by_spk[spk] = len(segs)
        segs.append({"start": t0, "end": t1, "speaker": spk, "text": clean})
    if not segs:
        return parse_predicted_segments(raw_text, duration_sec)
    return segs


def score_raw_texts(raw_texts: list[str], metas: list[dict], *, postproc: bool) -> dict:
    agg_all = defaultdict(float)
    agg_src: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for txt, meta in zip(raw_texts, metas, strict=True):
        dur = float(meta["duration_sec"])
        hyp = postprocess_predictions(txt, dur) if postproc else parse_predicted_segments(txt, dur)
        sc = score_clip(meta["segments"], hyp, dur)
        src = meta["source"]
        if src == "ami_sdm":
            src = "ami_sdm_overlap" if meta.get("num_overlaps", 0) >= 1 else "ami_sdm_clean"
        for b in (agg_all, agg_src[src]):
            for k, v in sc.items():
                b[k] += v
            b["n"] += 1.0

    def fin(b):
        cp = b["cp_edits"] / max(1.0, b["ref_words"])
        tcp = b["tcp_edits"] / max(1.0, b["ref_words"])
        der = b["der_num"] / max(1.0, b["der_den"])
        return {
            "n": int(b["n"]),
            "cp_wer_pct": round(cp * 100.0, 2),
            "tcp_wer_pct": round(tcp * 100.0, 2),
            "der_pct": round(der * 100.0, 2),
            "count_acc_pct": round(100.0 * b["count_exact"] / max(1.0, b["n"]), 2),
        }

    return {"overall": fin(agg_all), "by_source": {k: fin(v) for k, v in sorted(agg_src.items())}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--base-model", type=str, default="google/gemma-4-E2B-it")
    parser.add_argument("--eval-parquet-dir", type=str, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=0)
    args = parser.parse_args()

    processor = AutoProcessor.from_pretrained(args.base_model)
    processor.tokenizer.padding_side = "left"
    eos_ids = [int(processor.tokenizer.eos_token_id)]
    tid = processor.tokenizer.convert_tokens_to_ids("<turn|>")
    if isinstance(tid, int) and tid >= 0 and tid not in eos_ids:
        eos_ids.append(tid)

    if Path(args.eval_parquet_dir).exists():
        ds = load_dataset("parquet", data_files=str(Path(args.eval_parquet_dir) / "*.parquet"), split="train")
    else:
        ds = load_dataset(args.eval_parquet_dir, split="test")
    n = len(ds) if args.max_samples <= 0 else min(args.max_samples, len(ds))
    rows = [ds[i] for i in range(n)]

    model = load_eval_model(args.model, args.base_model)
    configs = [
        ("sample_t0.2_rp1.08", {"do_sample": True, "temperature": 0.2, "top_p": 0.95, "repetition_penalty": 1.08}, 16),
        ("greedy_rp1.12", {"do_sample": False, "repetition_penalty": 1.12}, 16),
        ("beam2_rp1.10", {"do_sample": False, "num_beams": 2, "repetition_penalty": 1.10}, 8),
    ]
    results = {}
    for name, gen_kw, bs in configs:
        t0 = time.time()
        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)
        raw_texts, metas = [], []
        for s in range(0, len(rows), bs):
            batch = rows[s : s + bs]
            prompts, audios = [], []
            for r in batch:
                msgs = json.loads(r["messages"]) if isinstance(r["messages"], str) else r["messages"]
                prompts.append(
                    processor.apply_chat_template([m for m in msgs if m["role"] != "assistant"], tokenize=False, add_generation_prompt=True)
                )
                audios.append(decode_wav_bytes(r["audios"][0]))
                metas.append(json.loads(r["meta"]))
            inp = processor(text=prompts, audio=audios, return_tensors="pt", padding=True, add_special_tokens=False)
            inp = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inp.items()}
            in_len = inp["input_ids"].shape[1]
            with torch.inference_mode():
                gen = model.generate(**inp, max_new_tokens=384, eos_token_id=eos_ids, **gen_kw)
            for j in range(len(batch)):
                raw_texts.append(processor.decode(gen[j, in_len:], skip_special_tokens=True))
        raw_sc = score_raw_texts(raw_texts, metas, postproc=False)
        pp_sc = score_raw_texts(raw_texts, metas, postproc=True)
        results[name] = {
            "elapsed_sec": round(time.time() - t0, 1),
            "raw": raw_sc,
            "postproc": pp_sc,
        }
        sys.stdout.write(
            f"[{name}] RAW={raw_sc['overall']} | PP={pp_sc['overall']} ({results[name]['elapsed_sec']}s)\n"
        )
        sys.stdout.flush()

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps({"model": args.model, "n": n, "results": results}, indent=2), encoding="utf-8")
    sys.stdout.write(f"EVAL_DECODE_POSTPROC_DONE out={args.out_json}\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
