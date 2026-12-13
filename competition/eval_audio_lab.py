"""Evaluate any Gemma 4 E2B checkpoint on all 11 Dashboard Audio Lab clips with per-clip cpWER/DER/K-Acc metrics."""

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoProcessor

from competition.eval_decode_and_postproc import postprocess_predictions
from competition.eval_diarization_stt import (
    decode_wav_bytes,
    load_eval_model,
    parse_predicted_segments,
    score_clip,
)
from competition.monotonic_ts import load_model_prompt_override

PROMPT_STR = (
    "Transcribe all speakers in this audio with start/end timestamps in seconds "
    "and speaker labels (<spk1>, <spk2>, ...). One utterance per line in format: "
    "[SS.S-EE.E] <spkN> transcript. Preserve overlapping speech."
)


def _format_segs(segs: list[dict]) -> str:
    return "\n".join(
        f"[{s['start']:04.1f}-{s['end']:04.1f}] <{s['speaker']}> {s['text']}"
        for s in segs
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--base-model", type=str, default="google/gemma-4-E2B-it")
    parser.add_argument("--lab-dir", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--num-beams", type=int, default=2)
    parser.add_argument("--repetition-penalty", type=float, default=1.10)
    parser.add_argument("--max-new-tokens", type=int, default=448)
    parser.add_argument("--postproc", action="store_true", default=True)
    parser.add_argument("--no-postproc", dest="postproc", action="store_false")
    args = parser.parse_args()

    manifest = json.loads((args.lab_dir / "manifest.json").read_text(encoding="utf-8"))
    proc = AutoProcessor.from_pretrained(args.base_model)
    proc.tokenizer.padding_side = "left"
    eos_ids = [int(proc.tokenizer.eos_token_id)]
    tid = proc.tokenizer.convert_tokens_to_ids("<turn|>")
    if isinstance(tid, int) and tid >= 0 and tid not in eos_ids:
        eos_ids.append(tid)

    mdl = load_eval_model(args.model, args.base_model)
    prompts, audios, entries = [], [], []
    eff_prompt = load_model_prompt_override(args.model) or PROMPT_STR
    for entry in manifest:
        wf = args.lab_dir / entry["wav_file"]
        if not wf.exists():
            continue
        audios.append(decode_wav_bytes(wf.read_bytes()))
        prompts.append(
            proc.apply_chat_template(
                [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": eff_prompt}]}],
                tokenize=False,
                add_generation_prompt=True,
            )
        )
        entries.append(entry)

    # Batch in chunks of 4 for beam search safety
    preds_map: dict[str, str] = {}
    metrics_map: dict[str, dict] = {}
    tot_cp = tot_rw = tot_der_n = tot_der_d = tot_cnt = 0.0

    bs = 4 if args.num_beams > 1 else 11
    for s in range(0, len(entries), bs):
        batch_e = entries[s : s + bs]
        inp = proc(text=prompts[s : s + bs], audio=audios[s : s + bs], return_tensors="pt", padding=True, add_special_tokens=False)
        inp = {k: v.to(mdl.device) if hasattr(v, "to") else v for k, v in inp.items()}
        in_len = inp["input_ids"].shape[-1]
        gen_kw = {
            "max_new_tokens": args.max_new_tokens,
            "do_sample": False,
            "repetition_penalty": args.repetition_penalty,
            "eos_token_id": eos_ids,
        }
        if args.num_beams > 1:
            gen_kw["num_beams"] = args.num_beams
        with torch.inference_mode():
            gen = mdl.generate(**inp, **gen_kw)
        for j, entry in enumerate(batch_e):
            raw = proc.decode(gen[j, in_len:], skip_special_tokens=True).strip()
            dur = float(entry["duration_sec"])
            hyp = postprocess_predictions(raw, dur) if args.postproc else parse_predicted_segments(raw, dur)
            clean_txt = _format_segs(hyp) if (args.postproc and hyp) else raw
            sc = score_clip(entry.get("gt_segments", []), hyp, dur)
            cp_pct = round(100.0 * sc["cp_edits"] / max(1.0, sc["ref_words"]), 2)
            der_pct = round(100.0 * sc["der_num"] / max(1.0, sc["der_den"]), 2)
            cid = entry["id"]
            preds_map[cid] = clean_txt
            metrics_map[cid] = {
                "cp_wer_pct": cp_pct,
                "der_pct": der_pct,
                "pred_spks": len({x["speaker"] for x in hyp}),
                "ref_spks": int(entry.get("num_speakers", 0)),
                "count_exact": bool(sc["count_exact"] >= 0.5),
                "raw_text": raw,
            }
            tot_cp += sc["cp_edits"]
            tot_rw += sc["ref_words"]
            tot_der_n += sc["der_num"]
            tot_der_d += sc["der_den"]
            tot_cnt += sc["count_exact"]
            sys.stdout.write(
                f"  [{cid}] cpWER={cp_pct:.1f}% DER={der_pct:.1f}% spk={metrics_map[cid]['pred_spks']}/{metrics_map[cid]['ref_spks']}\n"
            )
            sys.stdout.flush()

    overall = {
        "n": len(entries),
        "cp_wer_pct": round(100.0 * tot_cp / max(1.0, tot_rw), 2),
        "der_pct": round(100.0 * tot_der_n / max(1.0, tot_der_d), 2),
        "count_acc_pct": round(100.0 * tot_cnt / max(1.0, float(len(entries))), 1),
    }
    payload = {
        "model": args.model,
        "decode": {"num_beams": args.num_beams, "repetition_penalty": args.repetition_penalty, "postproc": args.postproc},
        "overall": overall,
        "preds": preds_map,
        "metrics": metrics_map,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    sys.stdout.write(f"AUDIO_LAB_EVAL_DONE model={args.model} overall={json.dumps(overall)}\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
