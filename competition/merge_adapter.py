"""Merge a trained PEFT LoRA adapter into its base Gemma 4 checkpoint for fast Stage 2 hot-resume SFT."""

import argparse
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForMultimodalLM, AutoProcessor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=str, default="google/gemma-4-E2B-it")
    parser.add_argument("--adapter", type=str, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    t0 = time.time()
    attn_impl = {"": "sdpa", "text_config": "sdpa", "vision_config": "sdpa", "audio_config": "eager"}
    base = AutoModelForMultimodalLM.from_pretrained(
        args.base_model,
        dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation=attn_impl,
    )
    merged = PeftModel.from_pretrained(base, args.adapter).merge_and_unload()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(args.out_dir, safe_serialization=True)
    processor = AutoProcessor.from_pretrained(args.base_model)
    processor.save_pretrained(args.out_dir)
    sys.stdout.write(f"MERGED_ADAPTER_OK out={args.out_dir} elapsed={time.time() - t0:.1f}s\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
