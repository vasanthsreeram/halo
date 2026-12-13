"""Evaluate general text-reasoning retention on GSM8K to verify audio LoRA SFT causes no catastrophic regression."""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset
from huggingface_hub import HfApi
from peft import PeftModel
from transformers import AutoModelForMultimodalLM, AutoProcessor

NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def extract_gold(answer: str) -> str:
    if "####" in answer:
        answer = answer.split("####")[-1]
    nums = NUM_RE.findall(answer.replace(",", ""))
    return nums[-1] if nums else ""


def extract_pred(text: str) -> str:
    if "####" in text:
        text = text.split("####")[-1]
    nums = NUM_RE.findall(text.replace(",", ""))
    return nums[-1] if nums else ""


def _is_peft_adapter(model_id: str) -> bool:
    local = Path(model_id)
    if local.exists():
        return (local / "adapter_config.json").is_file()
    try:
        return "adapter_config.json" in HfApi().list_repo_files(repo_id=model_id, repo_type="model")
    except Exception:
        return False


def load_model(model_id: str, base_model: str):
    if torch.cuda.is_available():
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
    dev_map = "auto" if torch.cuda.is_available() else ({"": "mps"} if torch.backends.mps.is_available() else None)
    attn_impl = {"": "sdpa", "text_config": "sdpa", "vision_config": "sdpa", "audio_config": "eager"}
    if _is_peft_adapter(model_id):
        base = AutoModelForMultimodalLM.from_pretrained(
            base_model, dtype=torch.bfloat16, device_map=dev_map, attn_implementation=attn_impl
        )
        model = PeftModel.from_pretrained(base, model_id).merge_and_unload()
    else:
        model = AutoModelForMultimodalLM.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map=dev_map, attn_implementation=attn_impl
        )
    model.eval()
    return model


def eval_gsm8k(model_id: str, base_model: str, processor, rows: list[dict], batch_size: int) -> dict:
    t0 = time.time()
    model = load_model(model_id, base_model)
    correct = 0
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        prompts = [
            processor.apply_chat_template(
                [
                    {
                        "role": "user",
                        "content": (
                            f"{r['question']}\nSolve step by step and end with the final number after ####."
                        ),
                    }
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            for r in chunk
        ]
        inputs = processor(text=prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        in_len = inputs["input_ids"].shape[-1]
        with torch.inference_mode():
            gen = model.generate(**inputs, max_new_tokens=256, do_sample=False)
        for i, row in enumerate(chunk):
            pred = extract_pred(processor.decode(gen[i, in_len:], skip_special_tokens=True))
            gold = extract_gold(row["answer"])
            if pred and pred == gold:
                correct += 1
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "model": model_id,
        "n": len(rows),
        "correct": correct,
        "accuracy_pct": round(100.0 * correct / max(1, len(rows)), 2),
        "elapsed_sec": round(time.time() - t0, 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=str, default="google/gemma-4-E2B-it")
    parser.add_argument("--trained-model", type=str, required=True)
    parser.add_argument("--max-samples", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    processor = AutoProcessor.from_pretrained(args.base_model)
    processor.tokenizer.padding_side = "left"
    ds = load_dataset("openai/gsm8k", "main", split="test")
    rows = [ds[i] for i in range(min(args.max_samples, len(ds)))]

    base_res = eval_gsm8k(args.base_model, args.base_model, processor, rows, args.batch_size)
    trained_res = eval_gsm8k(args.trained_model, args.base_model, processor, rows, args.batch_size)
    report = {
        "benchmark": "openai/gsm8k:test",
        "base": base_res,
        "trained": trained_res,
        "delta_pct": round(trained_res["accuracy_pct"] - base_res["accuracy_pct"], 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
