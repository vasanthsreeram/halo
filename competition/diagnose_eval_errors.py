"""Diagnostic script comparing decoding configs and inspecting full reference vs predicted transcripts."""

import argparse
import json
import sys

import torch
from datasets import load_dataset
from transformers import AutoProcessor

from competition.eval_diarization_stt import decode_wav_bytes, load_eval_model, parse_predicted_segments, score_clip


def run_mode(model, processor, rows, label: str, gen_kwargs: dict):
    tot_cp = tot_w = tot_dn = tot_dd = tot_cnt = tot_gen_toks = hit_max = 0.0
    max_tok = gen_kwargs["max_new_tokens"]
    samples = []
    for row in rows:
        msgs = json.loads(row["messages"]) if isinstance(row["messages"], str) else row["messages"]
        user_only = [m for m in msgs if m["role"] != "assistant"]
        prompt = processor.apply_chat_template(user_only, tokenize=False, add_generation_prompt=True)
        aud = decode_wav_bytes(row["audios"][0])
        meta = json.loads(row["meta"])
        inp = processor(text=[prompt], audio=[aud], return_tensors="pt", padding=True, add_special_tokens=False)
        inp = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inp.items()}
        ilen = inp["input_ids"].shape[-1]
        with torch.inference_mode():
            gen = model.generate(**inp, **gen_kwargs)
        out_ids = gen[0, ilen:]
        n_tok = int(out_ids.shape[0])
        tot_gen_toks += n_tok
        if n_tok >= max_tok - 1:
            hit_max += 1
        pred = processor.decode(out_ids, skip_special_tokens=True)
        sc = score_clip(meta["segments"], parse_predicted_segments(pred, float(meta["duration_sec"])), float(meta["duration_sec"]))
        tot_cp += sc["cp_edits"]
        tot_w += sc["ref_words"]
        tot_dn += sc["der_num"]
        tot_dd += sc["der_den"]
        tot_cnt += sc["count_exact"]
        if len(samples) < 4:
            ref_txt = msgs[-1]["content"] if isinstance(msgs[-1]["content"], str) else ""
            samples.append(
                {
                    "source": meta["source"],
                    "n_tok": n_tok,
                    "wer": round(100.0 * sc["cp_edits"] / max(1.0, sc["ref_words"]), 1),
                    "der": round(100.0 * sc["der_num"] / max(1.0, sc["der_den"]), 1),
                    "ref": ref_txt[:350],
                    "pred": pred[:450],
                }
            )
    summary = {
        "mode": label,
        "cp_wer_pct": round(100.0 * tot_cp / max(1.0, tot_w), 2),
        "der_pct": round(100.0 * tot_dn / max(1.0, tot_dd), 2),
        "count_acc_pct": round(100.0 * tot_cnt / max(1, len(rows)), 2),
        "avg_gen_toks": round(tot_gen_toks / max(1, len(rows)), 1),
        "hit_max_pct": round(100.0 * hit_max / max(1, len(rows)), 1),
    }
    sys.stdout.write(json.dumps(summary) + "\n")
    if label == "default_sample":
        for s in samples:
            sys.stdout.write(
                f"\n--- {s['source']} n_tok={s['n_tok']} WER={s['wer']}% DER={s['der']}% ---\n"
                f"REF:\n{s['ref']}\nPRED:\n{s['pred']}\n"
            )
    sys.stdout.flush()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--base-model", type=str, default="google/gemma-4-E2B-it")
    parser.add_argument("--eval-dataset", type=str, default="vasanth009/halo-gemma4-diar-eval")
    args = parser.parse_args()

    processor = AutoProcessor.from_pretrained(args.base_model)
    processor.tokenizer.padding_side = "left"
    model = load_eval_model(args.model, args.base_model)
    sys.stdout.write(f"EOS_CONFIG={model.generation_config.eos_token_id} TOK_EOS={processor.tokenizer.eos_token_id}\n")
    sys.stdout.flush()

    ds = load_dataset(args.eval_dataset, split="test")
    picked = []
    buckets = {"ami_clean": 0, "ami_ov": 0, "libri_2spk": 0, "libri_5spk": 0}
    for i in range(len(ds)):
        row = ds[i]
        m = json.loads(row["meta"])
        src = m["source"]
        key = ("ami_ov" if m.get("num_overlaps", 0) >= 1 else "ami_clean") if src == "ami_sdm" else src
        if key in buckets and buckets[key] < 5:
            buckets[key] += 1
            picked.append(row)
        if all(v >= 5 for v in buckets.values()):
            break

    torch.manual_seed(42)
    run_mode(model, processor, picked, "default_sample", {"max_new_tokens": 384, "do_sample": True, "temperature": 0.2, "top_p": 0.95})
    run_mode(model, processor, picked, "rep115_ngram5", {"max_new_tokens": 384, "do_sample": False, "repetition_penalty": 1.15, "no_repeat_ngram_size": 5})
    run_mode(model, processor, picked, "greedy_eos_turn", {"max_new_tokens": 384, "do_sample": False, "repetition_penalty": 1.12, "no_repeat_ngram_size": 4, "eos_token_id": [1, 106]})


if __name__ == "__main__":
    main()
