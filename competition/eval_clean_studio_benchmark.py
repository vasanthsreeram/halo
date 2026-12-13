"""Evaluate any Gemma 4 E2B model on the unseen LibriSpeech test.clean studio benchmark (n=200).

Scores Test A (100 clean 1-speaker clips) and Test B (100 clean 2-speaker studio mixes broken down by
low_overlap / heavy_overlap and 2turn_AB / 3turn_ABA) under two deterministic greedy decode modes:
1. greedy_rp1.12 (do_sample=False, repetition_penalty=1.12, truncation=False)
2. greedy_rp1.03 (do_sample=False, repetition_penalty=1.03, truncation=False)
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoProcessor

from competition.eval_diarization_stt import (
    decode_wav_bytes,
    load_eval_model,
    parse_predicted_segments,
    score_clip,
    word_edit_distance,
)
from competition.monotonic_ts import load_model_prompt_override

DECODE_MODES: list[tuple[str, dict]] = [
    ("greedy_rp1.12", {"do_sample": False, "repetition_penalty": 1.12}),
    ("greedy_rp1.03", {"do_sample": False, "repetition_penalty": 1.03}),
]


def _collapsed_speaker_sequence(segs: list[dict]) -> list[str]:
    ordered = sorted(segs, key=lambda s: (float(s["start"]), float(s["end"])))
    seq: list[str] = []
    for seg in ordered:
        spk = str(seg["speaker"])
        if not seq or seq[-1] != spk:
            seq.append(spk)
    return seq


def _is_aba_reid_correct(hyp_segs: list[dict]) -> bool:
    """Return True iff predicted speaker sequence uses exactly 2 speakers and returns to spk A after spk B."""
    seq = _collapsed_speaker_sequence(hyp_segs)
    return len(set(seq)) == 2 and len(seq) >= 3 and seq[0] != seq[1] and seq[0] == seq[2]


def _score_one_clip(ref_segs: list[dict], pred_text: str, duration_sec: float) -> dict[str, float]:
    hyp_segs = parse_predicted_segments(pred_text, duration_sec)
    sc = score_clip(ref_segs, hyp_segs, duration_sec)

    ref_all_words = " ".join(x["text"] for x in sorted(ref_segs, key=lambda u: u["start"])).split()
    hyp_all_words = " ".join(x["text"] for x in sorted(hyp_segs, key=lambda u: u["start"])).split()
    agn_edits = float(word_edit_distance(ref_all_words, hyp_all_words))

    n_ref = len({s["speaker"] for s in ref_segs})
    n_hyp = len({s["speaker"] for s in hyp_segs})
    return {
        "cp_edits": float(sc["cp_edits"]),
        "agn_edits": agn_edits,
        "ref_words": float(sc["ref_words"]),
        "der_num": float(sc["der_num"]),
        "der_den": float(sc["der_den"]),
        "count_exact": float(sc["count_exact"]),
        "phantom_split": 1.0 if n_hyp > n_ref else 0.0,
        "aba_reid_ok": 1.0 if _is_aba_reid_correct(hyp_segs) else 0.0,
    }


def _accumulate(bucket: dict[str, float], sc: dict[str, float]) -> None:
    bucket["n"] += 1.0
    bucket["cp_edits"] += sc["cp_edits"]
    bucket["agn_edits"] += sc["agn_edits"]
    bucket["ref_words"] += sc["ref_words"]
    bucket["der_num"] += sc["der_num"]
    bucket["der_den"] += sc["der_den"]
    bucket["count_exact"] += sc["count_exact"]
    bucket["phantom_split"] += sc["phantom_split"]
    bucket["aba_reid_ok"] += sc["aba_reid_ok"]


def _finalize_test_a(b: dict[str, float]) -> dict:
    n = max(1.0, b["n"])
    rw = max(1.0, b["ref_words"])
    wer = 100.0 * b["agn_edits"] / rw
    cp_wer = 100.0 * b["cp_edits"] / rw
    der = 100.0 * b["der_num"] / max(1.0, b["der_den"])
    return {
        "n": int(b["n"]),
        "wer_pct": round(wer, 2),
        "cp_wer_pct": round(cp_wer, 2),
        "count_acc_pct": round(100.0 * b["count_exact"] / n, 2),
        "phantom_split_pct": round(100.0 * b["phantom_split"] / n, 2),
        "der_pct": round(der, 2),
    }


def _finalize_test_b(b: dict[str, float], *, include_aba_reid: bool = False) -> dict:
    n = max(1.0, b["n"])
    rw = max(1.0, b["ref_words"])
    agn_wer = 100.0 * b["agn_edits"] / rw
    cp_wer = 100.0 * b["cp_edits"] / rw
    der = 100.0 * b["der_num"] / max(1.0, b["der_den"])
    out = {
        "n": int(b["n"]),
        "agnostic_wer_pct": round(agn_wer, 2),
        "cp_wer_pct": round(cp_wer, 2),
        "spk_attr_gap_pct": round(max(0.0, cp_wer - agn_wer), 2),
        "der_pct": round(der, 2),
        "count_acc_pct": round(100.0 * b["count_exact"] / n, 2),
        "phantom_split_pct": round(100.0 * b["phantom_split"] / n, 2),
    }
    if include_aba_reid:
        out["aba_reid_acc_pct"] = round(100.0 * b["aba_reid_ok"] / n, 2)
    return out


def aggregate_studio_benchmark(preds: list[str], metas: list[dict]) -> dict:
    """Aggregate Test A (1-spk) and Test B (2-spk by overlap & AB/ABA pattern) metrics."""
    test_a: dict[str, float] = defaultdict(float)
    test_b_all: dict[str, float] = defaultdict(float)
    test_b_low: dict[str, float] = defaultdict(float)
    test_b_heavy: dict[str, float] = defaultdict(float)
    test_b_ab: dict[str, float] = defaultdict(float)
    test_b_aba: dict[str, float] = defaultdict(float)

    for pred_txt, meta in zip(preds, metas, strict=True):
        dur = float(meta["duration_sec"])
        ref_segs = meta["segments"]
        sc = _score_one_clip(ref_segs, pred_txt, dur)

        group = str(meta.get("benchmark_group", ""))
        if not group:
            group = "test_a_1spk" if int(meta.get("num_speakers", 1)) == 1 else "test_b_2spk"

        if group == "test_a_1spk":
            _accumulate(test_a, sc)
        else:
            _accumulate(test_b_all, sc)
            ov_bucket = str(meta.get("overlap_bucket", ""))
            if not ov_bucket:
                ov_bucket = "heavy_overlap" if float(meta.get("overlap_ratio", 0.0)) >= 0.20 else "low_overlap"
            if ov_bucket == "heavy_overlap":
                _accumulate(test_b_heavy, sc)
            else:
                _accumulate(test_b_low, sc)

            pattern = str(meta.get("turn_pattern", ""))
            if not pattern:
                pattern = "3turn_ABA" if len(ref_segs) >= 3 else "2turn_AB"
            if "aba" in pattern.lower() or len(ref_segs) >= 3:
                _accumulate(test_b_aba, sc)
            else:
                _accumulate(test_b_ab, sc)

    return {
        "test_a_1spk": _finalize_test_a(test_a),
        "test_b_2spk": {
            "all": _finalize_test_b(test_b_all),
            "low_overlap": _finalize_test_b(test_b_low),
            "heavy_overlap": _finalize_test_b(test_b_heavy),
            "turn2_ab": _finalize_test_b(test_b_ab),
            "turn3_aba": _finalize_test_b(test_b_aba, include_aba_reid=True),
        },
    }


def _run_batched_inference(
    model,
    processor,
    prompts: list[str],
    audios: list,
    *,
    batch_size: int,
    max_new_tokens: int,
    eos_ids: list[int],
    gen_kwargs: dict,
) -> list[str]:
    preds: list[str] = []
    n = len(prompts)
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        inputs = processor(
            text=prompts[start:end],
            audio=audios[start:end],
            return_tensors="pt",
            padding=True,
            truncation=False,
            add_special_tokens=False,
        )
        inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        in_len = int(inputs["input_ids"].shape[1])
        kw = dict(gen_kwargs)
        kw["max_new_tokens"] = max_new_tokens
        if eos_ids:
            kw["eos_token_id"] = eos_ids
        with torch.inference_mode():
            gen = model.generate(**inputs, **kw)
        preds.extend(processor.batch_decode(gen[:, in_len:], skip_special_tokens=True))
    return preds


def _load_eval_parquet(eval_parquet: str):
    p = Path(eval_parquet)
    if p.is_file():
        return load_dataset("parquet", data_files=str(p), split="train")
    if p.is_dir():
        return load_dataset("parquet", data_files=str(p / "*.parquet"), split="train")
    return load_dataset(eval_parquet, split="test")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--base-model", type=str, default="google/gemma-4-E2B-it")
    parser.add_argument("--eval-parquet", type=str, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--include-beam4", action="store_true", default=False)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    t0 = time.time()
    processor = AutoProcessor.from_pretrained(args.base_model)
    processor.tokenizer.padding_side = "left"
    eos_ids: list[int] = []
    if processor.tokenizer.eos_token_id is not None:
        eos_ids.append(int(processor.tokenizer.eos_token_id))
    turn_id = processor.tokenizer.convert_tokens_to_ids("<turn|>")
    if isinstance(turn_id, int) and turn_id >= 0 and turn_id not in eos_ids:
        eos_ids.append(turn_id)

    ds = _load_eval_parquet(args.eval_parquet)
    total = len(ds) if args.max_samples <= 0 else min(args.max_samples, len(ds))
    prompts: list[str] = []
    audios = []
    metas: list[dict] = []
    prompt_override = load_model_prompt_override(args.model)
    for idx in range(total):
        row = ds[idx]
        meta = json.loads(row["meta"])
        if prompt_override:
            user_only = [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": prompt_override}]}]
        else:
            msgs = json.loads(row["messages"]) if isinstance(row["messages"], str) else row["messages"]
            user_only = [m for m in msgs if m["role"] != "assistant"]
        prompts.append(processor.apply_chat_template(user_only, tokenize=False, add_generation_prompt=True))
        audios.append(decode_wav_bytes(row["audios"][0]))
        metas.append(meta)

    model = load_eval_model(args.model, args.base_model)
    modes_to_run = list(DECODE_MODES)
    if args.include_beam4:
        modes_to_run.append(("beam4_rp1.00", {"do_sample": False, "num_beams": 4, "early_stopping": True, "repetition_penalty": 1.0}))
    modes_report: dict[str, dict] = {}
    for mode_name, gen_kw in modes_to_run:
        mode_bs = max(1, args.batch_size // 4) if gen_kw.get("num_beams", 1) > 1 else args.batch_size
        t_m = time.time()
        preds = _run_batched_inference(
            model,
            processor,
            prompts,
            audios,
            batch_size=mode_bs,
            max_new_tokens=args.max_new_tokens,
            eos_ids=eos_ids,
            gen_kwargs=gen_kw,
        )
        res = aggregate_studio_benchmark(preds, metas)
        res["elapsed_sec"] = round(time.time() - t_m, 1)
        modes_report[mode_name] = res
        ta = res["test_a_1spk"]
        tb = res["test_b_2spk"]
        sys.stdout.write(
            f"[clean_studio {mode_name}] 1spk WER={ta['wer_pct']:.2f}% cpWER={ta['cp_wer_pct']:.2f}% "
            f"cnt={ta['count_acc_pct']:.1f}% phantom={ta['phantom_split_pct']:.1f}% | "
            f"2spk all_cpWER={tb['all']['cp_wer_pct']:.2f}% low={tb['low_overlap']['cp_wer_pct']:.2f}% "
            f"heavy={tb['heavy_overlap']['cp_wer_pct']:.2f}% AB={tb['turn2_ab']['cp_wer_pct']:.2f}% "
            f"ABA={tb['turn3_aba']['cp_wer_pct']:.2f}% ABA_reID={tb['turn3_aba']['aba_reid_acc_pct']:.1f}% "
            f"({res['elapsed_sec']}s)\n"
        )
        sys.stdout.flush()

    primary = modes_report["greedy_rp1.12"]
    report = {
        "model": args.model,
        "base_model": args.base_model,
        "eval_parquet": args.eval_parquet,
        "n": total,
        "primary_mode": "greedy_rp1.12",
        "elapsed_sec": round(time.time() - t0, 1),
        "test_a_1spk": primary["test_a_1spk"],
        "test_b_2spk": primary["test_b_2spk"],
        "modes": modes_report,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    sys.stdout.write(f"EVAL_CLEAN_STUDIO_DONE out={args.out_json}\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
