"""Verifiable-Reward RL (GRPO) for joint overlapping speaker diarisation and STT on Gemma 4 E2B."""

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForMultimodalLM, AutoProcessor

from competition.eval_diarization_stt import (
    LINE_RE,
    decode_wav_bytes,
    parse_predicted_segments,
    score_clip,
)


def compute_verifiable_reward(pred_text: str, meta: dict) -> tuple[float, dict]:
    dur = float(meta["duration_sec"])
    ref_segs = meta["segments"]
    hyp_segs = parse_predicted_segments(pred_text, dur)
    sc = score_clip(ref_segs, hyp_segs, dur)

    cp_wer = sc["cp_edits"] / max(1.0, float(sc["ref_words"]))
    der = sc["der_num"] / max(1.0, float(sc["der_den"]))
    cnt_exact = float(sc["count_exact"])
    cnt_err = float(sc["count_abs_err"])

    lines = [ln.strip() for ln in (pred_text or "").splitlines() if ln.strip()]
    if lines:
        norm_lines = [re.sub(r"\s+", " ", ln.lower()) for ln in lines]
        dup_ratio = 1.0 - (len(set(norm_lines)) / len(norm_lines))
        fmt_ratio = sum(1 for ln in lines if LINE_RE.match(ln)) / len(lines)
    else:
        dup_ratio = 1.0
        fmt_ratio = 0.0

    r_wer = max(-1.0, 1.0 - cp_wer)
    r_der = 0.5 * max(0.0, 1.0 - der)
    r_cnt = 0.25 * cnt_exact - 0.12 * min(4.0, cnt_err)
    r_dup = -0.45 * dup_ratio
    r_fmt = 0.10 * fmt_ratio
    reward = r_wer + r_der + r_cnt + r_dup + r_fmt
    return float(reward), {
        "cp_wer": cp_wer,
        "der": der,
        "count_exact": cnt_exact,
        "dup_ratio": dup_ratio,
        "reward": reward,
    }


def load_base_with_sft_and_rl_lora(base_model: str, sft_adapter: str | None, lora_r: int, lora_alpha: int):
    if torch.cuda.is_available():
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
    attn_impl = {"": "sdpa", "text_config": "sdpa", "vision_config": "sdpa", "audio_config": "eager"}
    model = AutoModelForMultimodalLM.from_pretrained(
        base_model,
        dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation=attn_impl,
    )
    if sft_adapter:
        model = PeftModel.from_pretrained(model, sft_adapter).merge_and_unload()

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.0,
        bias="none",
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.config.use_cache = True
    return model


def per_token_logprobs(model, full_inputs: dict, prompt_len: int, completion_ids: torch.Tensor) -> torch.Tensor:
    out = model(**full_inputs)
    logits = out.logits[:, prompt_len - 1 : -1, :].float()
    log_probs = F.log_softmax(logits, dim=-1)
    return torch.gather(log_probs, dim=-1, index=completion_ids.unsqueeze(-1)).squeeze(-1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=str, default="google/gemma-4-E2B-it")
    parser.add_argument("--sft-adapter", type=str, required=True)
    parser.add_argument("--train-parquet-dir", type=str, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=320)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--kl-beta", type=float, default=0.04)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.65)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    processor = AutoProcessor.from_pretrained(args.base_model)
    processor.tokenizer.padding_side = "left"
    eos_ids = []
    if processor.tokenizer.eos_token_id is not None:
        eos_ids.append(int(processor.tokenizer.eos_token_id))
    turn_id = processor.tokenizer.convert_tokens_to_ids("<turn|>")
    if isinstance(turn_id, int) and turn_id >= 0 and turn_id not in eos_ids:
        eos_ids.append(turn_id)
    pad_id = processor.tokenizer.pad_token_id or 0

    if Path(args.train_parquet_dir).exists():
        ds = load_dataset("parquet", data_files=str(Path(args.train_parquet_dir) / "*.parquet"), split="train")
    else:
        ds = load_dataset(args.train_parquet_dir, split="train")

    audio_indices = []
    for idx in range(len(ds)):
        meta = json.loads(ds[idx]["meta"])
        if meta.get("source") != "gsm8k_retention" and meta.get("num_speakers", 0) >= 2:
            audio_indices.append(idx)
    rng = random.Random(args.seed)
    rng.shuffle(audio_indices)
    sys.stdout.write(f"RLVR_POOL n={len(audio_indices)} / {len(ds)}\n")
    sys.stdout.flush()

    model = load_base_with_sft_and_rl_lora(args.base_model, args.sft_adapter, args.lora_r, args.lora_alpha)
    optim = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
        fused=torch.cuda.is_available(),
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.out_dir / "rlvr_metrics.jsonl"
    hist_rew, hist_wer, hist_der, hist_cnt = [], [], [], []
    t0 = time.time()

    for step in range(1, args.steps + 1):
        row = ds[audio_indices[(step - 1) % len(audio_indices)]]
        meta = json.loads(row["meta"])
        msgs = json.loads(row["messages"]) if isinstance(row["messages"], str) else row["messages"]
        user_only = [m for m in msgs if m["role"] != "assistant"]
        prompt_text = processor.apply_chat_template(user_only, tokenize=False, add_generation_prompt=True)
        wav = decode_wav_bytes(row["audios"][0])

        g = args.group_size
        gen_inputs = processor(
            text=[prompt_text] * g,
            audio=[wav] * g,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        )
        gen_inputs = {k: v.to("cuda") if hasattr(v, "to") else v for k, v in gen_inputs.items()}
        prompt_len = gen_inputs["input_ids"].shape[1]

        model.eval()
        model.config.use_cache = True
        with torch.no_grad():
            gen_out = model.generate(
                **gen_inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=args.temperature,
                top_p=0.95,
                repetition_penalty=1.06,
                eos_token_id=eos_ids,
            )

        comp_ids = gen_out[:, prompt_len:].clone()
        rewards = []
        stats_list = []
        for i in range(g):
            txt = processor.decode(comp_ids[i], skip_special_tokens=True)
            rew, st = compute_verifiable_reward(txt, meta)
            rewards.append(rew)
            stats_list.append(st)

        rew_arr = np.array(rewards, dtype=np.float32)
        hist_rew.append(float(rew_arr.mean()))
        hist_wer.append(float(np.mean([s["cp_wer"] for s in stats_list])))
        hist_der.append(float(np.mean([s["der"] for s in stats_list])))
        hist_cnt.append(float(np.mean([s["count_exact"] for s in stats_list])))

        if float(rew_arr.std()) < 1e-3 or comp_ids.shape[1] == 0:
            if step % 10 == 0:
                sys.stdout.write(
                    f"[step {step}/{args.steps}] skipped(zero-var) rew={np.mean(hist_rew[-10:]):.3f} "
                    f"cpWER={np.mean(hist_wer[-10:])*100:.1f}% DER={np.mean(hist_der[-10:])*100:.1f}% "
                    f"cnt={np.mean(hist_cnt[-10:])*100:.1f}%\n"
                )
                sys.stdout.flush()
            continue

        adv = torch.tensor((rew_arr - rew_arr.mean()) / (rew_arr.std() + 1e-4), device="cuda", dtype=torch.float32)

        comp_mask = torch.ones_like(comp_ids, dtype=torch.float32)
        for i in range(g):
            seen_eos = False
            for t in range(comp_ids.shape[1]):
                tok = int(comp_ids[i, t].item())
                if seen_eos or tok == pad_id:
                    comp_mask[i, t] = 0.0
                if tok in eos_ids:
                    seen_eos = True

        full_ids = torch.cat([gen_inputs["input_ids"], comp_ids], dim=1)
        full_attn = torch.cat([gen_inputs["attention_mask"], comp_mask.long()], dim=1)
        full_inputs = dict(gen_inputs)
        full_inputs["input_ids"] = full_ids
        full_inputs["attention_mask"] = full_attn

        model.config.use_cache = False
        with torch.no_grad(), model.disable_adapter():
            ref_lp = per_token_logprobs(model, full_inputs, prompt_len, comp_ids)

        model.train()
        optim.zero_grad(set_to_none=True)
        pol_lp = per_token_logprobs(model, full_inputs, prompt_len, comp_ids)

        log_ratio = (ref_lp - pol_lp).clamp(-10.0, 10.0)
        kl = torch.exp(log_ratio) - log_ratio - 1.0
        token_loss = -(adv.unsqueeze(1) * pol_lp) + args.kl_beta * kl
        denom = comp_mask.sum(dim=1).clamp(min=1.0)
        loss = ((token_loss * comp_mask).sum(dim=1) / denom).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()

        rec = {
            "step": step,
            "source": meta.get("source"),
            "reward_mean": round(float(rew_arr.mean()), 4),
            "reward_max": round(float(rew_arr.max()), 4),
            "cp_wer": round(float(np.mean([s["cp_wer"] for s in stats_list])), 4),
            "der": round(float(np.mean([s["der"] for s in stats_list])), 4),
            "count_exact": round(float(np.mean([s["count_exact"] for s in stats_list])), 4),
            "kl": round(float((kl * comp_mask).sum().item() / comp_mask.sum().clamp(min=1.0).item()), 5),
            "loss": round(float(loss.item()), 4),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")

        if step % 10 == 0 or step == 1:
            sys.stdout.write(
                f"[step {step}/{args.steps}] rew={np.mean(hist_rew[-10:]):.3f} "
                f"cpWER={np.mean(hist_wer[-10:])*100:.1f}% DER={np.mean(hist_der[-10:])*100:.1f}% "
                f"cnt={np.mean(hist_cnt[-10:])*100:.1f}% kl={rec['kl']:.4f} ({rec['elapsed_sec']}s)\n"
            )
            sys.stdout.flush()

        if step % 80 == 0 or step == args.steps:
            ckpt = args.out_dir / f"step-{step}"
            model.save_pretrained(ckpt)

    merged_dir = args.out_dir / "merged_final"
    merged = model.merge_and_unload()
    merged.save_pretrained(merged_dir)
    processor.save_pretrained(merged_dir)
    sys.stdout.write(f"RLVR_COMPLETE_OK saved={merged_dir}\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
