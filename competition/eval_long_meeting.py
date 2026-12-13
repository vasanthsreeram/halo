"""Evaluate continuous long-meeting streaming diarisation and STT with cross-window speaker carryover."""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoProcessor

from competition.eval_diarization_stt import (
    TARGET_SR,
    decode_wav_bytes,
    load_eval_model,
    parse_predicted_segments,
    score_clip,
)
from competition.monotonic_ts import load_model_prompt_override

BASE_PROMPT = (
    "Transcribe and diarize this audio clip with overlapping speech. "
    "Output one line per utterance in chronological start-time order using exact format: "
    "[MM.m-MM.m] <spkN> transcript text\n"
    "Assign speaker labels <spk1>, <spk2>, ... in order of first appearance."
)

CARRYOVER_PROMPT_TMPL = (
    "Continue transcribing and diarizing this meeting clip with overlapping speech. "
    "Keep speaker labels consistent with the preceding context:\n"
    "{prior_context}\n\n"
    "Output one line per utterance in this clip using exact format: "
    "[MM.m-MM.m] <spkN> transcript text"
)


def transcribe_long_recording(
    model,
    processor,
    wav: np.ndarray,
    *,
    win_sec: float = 20.0,
    stride_sec: float = 18.0,
    max_new_tokens: int = 384,
    prompt_override: str | None = None,
) -> list[dict]:
    total_sec = wav.shape[0] / TARGET_SR
    all_segs: list[dict] = []
    prev_tail: list[str] = []
    eos_ids: list[int] = []
    if processor.tokenizer.eos_token_id is not None:
        eos_ids.append(int(processor.tokenizer.eos_token_id))
    turn_id = processor.tokenizer.convert_tokens_to_ids("<turn|>")
    if isinstance(turn_id, int) and turn_id >= 0 and turn_id not in eos_ids:
        eos_ids.append(turn_id)
    win_start = 0.0
    while win_start + 2.0 < total_sec:
        win_end = min(total_sec, win_start + win_sec)
        clip = wav[int(round(win_start * TARGET_SR)) : int(round(win_end * TARGET_SR))]
        clip_dur = clip.shape[0] / TARGET_SR
        if prompt_override:
            prompt = prompt_override
        else:
            prompt = (
                CARRYOVER_PROMPT_TMPL.format(prior_context="\n".join(prev_tail[-3:])) if prev_tail else BASE_PROMPT
            )
        user_msg = [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": prompt}]}]
        text_prompt = processor.apply_chat_template(user_msg, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text_prompt], audio=[clip], return_tensors="pt", padding=True, add_special_tokens=False)
        inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        in_len = inputs["input_ids"].shape[-1]
        gen_kw: dict = {"max_new_tokens": max_new_tokens, "do_sample": False}
        if eos_ids:
            gen_kw["eos_token_id"] = eos_ids
        with torch.inference_mode():
            gen = model.generate(**inputs, **gen_kw)
        pred_text = processor.decode(gen[0, in_len:], skip_special_tokens=True)
        segs = parse_predicted_segments(pred_text, clip_dur)
        keep_after = 0.0 if win_start == 0.0 else (win_sec - stride_sec) * 0.5
        for s in segs:
            if s["start"] < keep_after and all_segs:
                continue
            all_segs.append(
                {
                    "start": round(win_start + s["start"], 2),
                    "end": round(min(total_sec, win_start + s["end"]), 2),
                    "speaker": s["speaker"],
                    "text": s["text"],
                }
            )
        lines = [line.strip() for line in pred_text.splitlines() if line.strip()]
        if lines:
            prev_tail = lines[-3:]
        win_start += stride_sec
    return all_segs


def evaluate_meetings(model_id: str, base_model: str, processor, ds, max_meetings: int) -> dict:
    t0 = time.time()
    prompt_override = load_model_prompt_override(model_id)
    model = load_eval_model(model_id, base_model)
    agg = defaultdict(float)
    per_meeting = []
    total = len(ds) if max_meetings <= 0 else min(max_meetings, len(ds))
    for i in range(total):
        row = ds[i]
        meta = json.loads(row["meta"])
        wav = decode_wav_bytes(row["audios"][0])
        hyp = transcribe_long_recording(model, processor, wav, prompt_override=prompt_override)
        sc = score_clip(meta["segments"], hyp, float(meta["duration_sec"]))
        for k, v in sc.items():
            agg[k] += v
        cp_wer = round(100.0 * sc["cp_edits"] / max(1.0, sc["ref_words"]), 2)
        der = round(100.0 * sc["der_num"] / max(1.0, sc["der_den"]), 2)
        per_meeting.append(
            {
                "meeting_id": meta["meeting_id"],
                "duration_sec": meta["duration_sec"],
                "ref_speakers": meta["num_speakers"],
                "hyp_speakers": len({s["speaker"] for s in hyp}),
                "cp_wer_pct": cp_wer,
                "der_pct": der,
            }
        )
        sys.stdout.write(f"[long-meeting {i + 1}/{total}] {meta['meeting_id']} cpWER={cp_wer}% DER={der}%\n")
        sys.stdout.flush()
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    cp = 100.0 * agg["cp_edits"] / max(1.0, agg["ref_words"])
    tcp = 100.0 * agg["tcp_edits"] / max(1.0, agg["ref_words"])
    der = 100.0 * agg["der_num"] / max(1.0, agg["der_den"])
    return {
        "model": model_id,
        "elapsed_sec": round(time.time() - t0, 1),
        "overall": {
            "meetings": total,
            "cp_wer_pct": round(cp, 2),
            "word_acc_pct": round(100.0 - cp, 2),
            "tcp_wer_pct": round(tcp, 2),
            "der_pct": round(der, 2),
        },
        "per_meeting": per_meeting,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=str, default="google/gemma-4-E2B-it")
    parser.add_argument("--trained-model", type=str, required=True)
    parser.add_argument("--long-eval-dataset", type=str, required=True)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--max-meetings", type=int, default=0)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    processor = AutoProcessor.from_pretrained(args.base_model)
    ds = load_dataset(args.long_eval_dataset, split=args.split)
    base_res = evaluate_meetings(args.base_model, args.base_model, processor, ds, args.max_meetings)
    trained_res = evaluate_meetings(args.trained_model, args.base_model, processor, ds, args.max_meetings)
    report = {
        "base": base_res,
        "trained": trained_res,
        "delta": {
            "cp_wer_delta_pct": round(trained_res["overall"]["cp_wer_pct"] - base_res["overall"]["cp_wer_pct"], 2),
            "der_delta_pct": round(trained_res["overall"]["der_pct"] - base_res["overall"]["der_pct"], 2),
        },
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    sys.stdout.write(json.dumps({"base": base_res["overall"], "trained": trained_res["overall"], "delta": report["delta"]}, indent=2) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
