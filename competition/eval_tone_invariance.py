"""Deterministic counterfactual Tone-Invariance Stress Test on unseen multi-speaker eval clips.

Scores every clip twice — (1) original audio and (2) tone-shifted counterfactual twin where ~50% of each speaker's
non-overlapping turns are shifted in pitch/prosody, loudness, or spectral tilt while keeping exact timestamps and
speaker identities — under both greedy_rp1.12 and sample_t0.2_rp1.08 decoding.
"""

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoProcessor

from competition.eval_diarization_stt import (
    TARGET_SR,
    decode_wav_bytes,
    load_eval_model,
    parse_predicted_segments,
    score_clip,
    word_edit_distance,
)
from competition.monotonic_ts import load_model_prompt_override
from competition.tone_augment import augment_clip_intra_speaker_turns

DECODE_MODES: list[tuple[str, dict]] = [
    ("greedy_rp1.12", {"do_sample": False, "repetition_penalty": 1.12}),
    ("sample_t0.2_rp1.08", {"do_sample": True, "temperature": 0.2, "top_p": 0.95, "repetition_penalty": 1.08}),
]


def _score_one_prediction(ref_segs: list[dict], pred_text: str, duration_sec: float) -> dict[str, float]:
    hyp_segs = parse_predicted_segments(pred_text, duration_sec)
    sc = score_clip(ref_segs, hyp_segs, duration_sec)

    ref_all_words = " ".join(x["text"] for x in sorted(ref_segs, key=lambda u: u["start"])).split()
    hyp_all_words = " ".join(x["text"] for x in sorted(hyp_segs, key=lambda u: u["start"])).split()
    agn_edits = float(word_edit_distance(ref_all_words, hyp_all_words))

    n_ref = len({s["speaker"] for s in ref_segs})
    n_hyp = len({s["speaker"] for s in hyp_segs})
    return {
        "cp_edits": float(sc["cp_edits"]),
        "tcp_edits": float(sc["tcp_edits"]),
        "agn_edits": agn_edits,
        "ref_words": float(sc["ref_words"]),
        "der_num": float(sc["der_num"]),
        "der_den": float(sc["der_den"]),
        "count_exact": float(sc["count_exact"]),
        "n_ref": float(n_ref),
        "n_hyp": float(n_hyp),
        "phantom_split": 1.0 if n_hyp > n_ref else 0.0,
    }


def aggregate_counterfactual_scores(
    orig_preds: list[str],
    shifted_preds: list[str],
    metas: list[dict],
) -> dict:
    """Aggregate original vs tone-shifted counterfactual metrics overall and by_source."""
    agg_all: dict[str, float] = defaultdict(float)
    agg_by_src: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))

    for orig_txt, shift_txt, meta in zip(orig_preds, shifted_preds, metas, strict=True):
        dur = float(meta["duration_sec"])
        ref_segs = meta["segments"]
        o_sc = _score_one_prediction(ref_segs, orig_txt, dur)
        s_sc = _score_one_prediction(ref_segs, shift_txt, dur)
        new_phantom = 1.0 if (s_sc["n_hyp"] > o_sc["n_hyp"] and s_sc["n_hyp"] > s_sc["n_ref"]) else 0.0

        src = str(meta.get("source", "unknown"))
        if src == "ami_sdm":
            src = "ami_sdm_overlap" if meta.get("num_overlaps", 0) >= 1 else "ami_sdm_clean"

        for b in (agg_all, agg_by_src[src]):
            b["n"] += 1.0
            b["orig_cp_edits"] += o_sc["cp_edits"]
            b["orig_agn_edits"] += o_sc["agn_edits"]
            b["orig_ref_words"] += o_sc["ref_words"]
            b["orig_der_num"] += o_sc["der_num"]
            b["orig_der_den"] += o_sc["der_den"]
            b["orig_count_exact"] += o_sc["count_exact"]
            b["orig_phantom_split"] += o_sc["phantom_split"]

            b["shift_cp_edits"] += s_sc["cp_edits"]
            b["shift_agn_edits"] += s_sc["agn_edits"]
            b["shift_ref_words"] += s_sc["ref_words"]
            b["shift_der_num"] += s_sc["der_num"]
            b["shift_der_den"] += s_sc["der_den"]
            b["shift_count_exact"] += s_sc["count_exact"]
            b["shift_phantom_split"] += s_sc["phantom_split"]
            b["new_phantom_split"] += new_phantom

    def finalize(b: dict[str, float]) -> dict:
        n = max(1.0, b["n"])
        o_cp = 100.0 * b["orig_cp_edits"] / max(1.0, b["orig_ref_words"])
        s_cp = 100.0 * b["shift_cp_edits"] / max(1.0, b["shift_ref_words"])
        o_agn = 100.0 * b["orig_agn_edits"] / max(1.0, b["orig_ref_words"])
        s_agn = 100.0 * b["shift_agn_edits"] / max(1.0, b["shift_ref_words"])
        o_der = 100.0 * b["orig_der_num"] / max(1.0, b["orig_der_den"])
        s_der = 100.0 * b["shift_der_num"] / max(1.0, b["shift_der_den"])
        o_cnt = 100.0 * b["orig_count_exact"] / n
        s_cnt = 100.0 * b["shift_count_exact"] / n
        o_ph = 100.0 * b["orig_phantom_split"] / n
        s_ph = 100.0 * b["shift_phantom_split"] / n
        new_ph = 100.0 * b["new_phantom_split"] / n
        return {
            "n": int(b["n"]),
            "orig_cpWER": round(o_cp, 2),
            "shifted_cpWER": round(s_cp, 2),
            "delta_cpWER": round(s_cp - o_cp, 2),
            "orig_der": round(o_der, 2),
            "shifted_der": round(s_der, 2),
            "delta_der": round(s_der - o_der, 2),
            "orig_count_acc": round(o_cnt, 2),
            "shifted_count_acc": round(s_cnt, 2),
            "orig_phantom_split_rate": round(o_ph, 2),
            "phantom_split_rate": round(s_ph, 2),
            "new_phantom_split_rate": round(new_ph, 2),
            "orig_agnostic_wer": round(o_agn, 2),
            "shifted_agnostic_wer": round(s_agn, 2),
            "orig_spk_attr_gap": round(max(0.0, o_cp - o_agn), 2),
            "shifted_spk_attr_gap": round(max(0.0, s_cp - s_agn), 2),
        }

    overall = finalize(agg_all)
    overall["by_source"] = {k: finalize(v) for k, v in sorted(agg_by_src.items())}
    return overall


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
    seed: int,
) -> list[str]:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--base-model", type=str, default="google/gemma-4-E2B-it")
    parser.add_argument("--eval-dataset", type=str, default="vasanth009/halo-gemma4-clean-eval")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--shift-turn-prob", type=float, default=0.50)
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

    if Path(args.eval_dataset).exists():
        ds = load_dataset("parquet", data_files=str(Path(args.eval_dataset) / "*.parquet"), split="train")
    else:
        ds = load_dataset(args.eval_dataset, split=args.split)

    prompt_override = load_model_prompt_override(args.model)

    total = len(ds) if args.max_samples <= 0 else min(args.max_samples, len(ds))
    prompts: list[str] = []
    orig_audios = []
    shifted_audios = []
    metas: list[dict] = []
    for idx in range(total):
        row = ds[idx]
        meta = json.loads(row["meta"])
        if prompt_override:
            user_only = [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": prompt_override}]}]
        else:
            msgs = json.loads(row["messages"]) if isinstance(row["messages"], str) else row["messages"]
            user_only = [m for m in msgs if m["role"] != "assistant"]
        prompts.append(processor.apply_chat_template(user_only, tokenize=False, add_generation_prompt=True))
        orig_wav = decode_wav_bytes(row["audios"][0])
        clip_rng = random.Random(args.seed * 10007 + idx)
        shift_wav = augment_clip_intra_speaker_turns(
            orig_wav,
            meta.get("segments", []),
            TARGET_SR,
            clip_rng,
            shift_turn_prob=args.shift_turn_prob,
            ensure_at_least_one=True,
        )
        orig_audios.append(orig_wav)
        shifted_audios.append(shift_wav)
        metas.append(meta)

    model = load_eval_model(args.model, args.base_model)
    modes_report: dict[str, dict] = {}
    for mode_name, gen_kw in DECODE_MODES:
        t_m = time.time()
        orig_preds = _run_batched_inference(
            model,
            processor,
            prompts,
            orig_audios,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            eos_ids=eos_ids,
            gen_kwargs=gen_kw,
            seed=args.seed,
        )
        shifted_preds = _run_batched_inference(
            model,
            processor,
            prompts,
            shifted_audios,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            eos_ids=eos_ids,
            gen_kwargs=gen_kw,
            seed=args.seed,
        )
        res = aggregate_counterfactual_scores(orig_preds, shifted_preds, metas)
        res["elapsed_sec"] = round(time.time() - t_m, 1)
        modes_report[mode_name] = res
        sys.stdout.write(
            f"[tone_inv {mode_name}] orig_cpWER={res['orig_cpWER']:.2f}% shifted_cpWER={res['shifted_cpWER']:.2f}% "
            f"delta={res['delta_cpWER']:+.2f}% orig_DER={res['orig_der']:.2f}% shifted_DER={res['shifted_der']:.2f}% "
            f"phantom_split={res['phantom_split_rate']:.2f}% ({res['elapsed_sec']}s)\n"
        )
        sys.stdout.flush()

    primary = modes_report["greedy_rp1.12"]
    report = {
        "model": args.model,
        "eval_dataset": args.eval_dataset,
        "seed": args.seed,
        "shift_turn_prob": args.shift_turn_prob,
        "n": total,
        "primary_mode": "greedy_rp1.12",
        "elapsed_sec": round(time.time() - t0, 1),
        "orig_cpWER": primary["orig_cpWER"],
        "shifted_cpWER": primary["shifted_cpWER"],
        "delta_cpWER": primary["delta_cpWER"],
        "orig_der": primary["orig_der"],
        "shifted_der": primary["shifted_der"],
        "delta_der": primary["delta_der"],
        "orig_count_acc": primary["orig_count_acc"],
        "shifted_count_acc": primary["shifted_count_acc"],
        "orig_phantom_split_rate": primary["orig_phantom_split_rate"],
        "phantom_split_rate": primary["phantom_split_rate"],
        "new_phantom_split_rate": primary["new_phantom_split_rate"],
        "orig_agnostic_wer": primary["orig_agnostic_wer"],
        "shifted_agnostic_wer": primary["shifted_agnostic_wer"],
        "by_source": primary["by_source"],
        "modes": modes_report,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    sys.stdout.write(f"EVAL_TONE_INVARIANCE_DONE out={args.out_json}\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
