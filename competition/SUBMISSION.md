# Submission

## Track

- Track: `opt-gemma`
- Model: `google/gemma-4-E4B-it`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): n/a (`google/gemma-4-E4B-it` has no row in `rows.yaml`)
- Best-use tracks: none
- Team lead: `@vasanthsreeram`
- Branch of the public fork that holds the final code: `opt-gemma`

## What changed and why

Stock White Circle Halo forces Liger fused linear cross-entropy off for multimodal wrapper checkpoints such as `Gemma4ForConditionalGeneration` (`agent-docs/models/gemma4.md`), forcing every training step to materialize the full `[B, S, 262144]` BF16 + FP32 logits plane in `transformers.loss.loss_utils.ForCausalLMLoss` (`51.6 GiB` at `4096 × batch 8`, triggering immediate OOM at `batch 16` or `gradient_checkpointing: false` on a 141 GB H200).

We added a minimal, opt-in 4-file patch (`+232/−6` lines; `93/93` Halo CPU & convention tests + `1,098` subtests passing in stock `hopper-1.3.1`):

1. `halo/model_loading/liger/cross_entropy.py`: Adds `build_masked_fused_wrapper_forward(..., compact=True)`, which compacts only supervised (`label != -100`) shifted hidden rows before the 262,144-vocab `lm_head` and scores them through `fused_head_ce_sum(..., softcap=transform.softcap, frozen_head=not head.weight.requires_grad)` without materializing `[B, S, V]` logits.
2. `halo/model_loading/liger/dispatch.py`: Opt-in dispatch under `HALO_WRAPPER_FLCE=1` (plus `HALO_WRAPPER_FLCE_COMPACT=1`) via Halo's `patch_layer_forward` helper and clean TRL reapplication reconciliation (`LIGER_WRAPPER_FLCE_ATTR`).
3. `tests/cpu/model_loading/test_liger_wrapper_flce.py` and `agent-docs/reference/configuration-reference.md`: CPU unit tests (parity, masking, softcap, fallback, dispatch guards) and env-var catalogue entries.

## Result

Measured inside stock `public.ecr.aws/whitecircle/halo:hopper-1.3.1` on `1× NVIDIA H200` (141 GB), 3 alternating repeats of `base_commit` (`b9da225f`) vs `opt-gemma` (`f0f10173`) on `google/gemma-4-E4B-it` LoRA SFT (`r=64, alpha=128`, `HuggingFaceH4/ultrachat_200k@train_sft[:4096]`, `max_length=4096`, `packing=true`, `train_on_completions_only=true`, `max_steps=20`, `seed=42`; full log artifact at `competition/artifacts/opt_gemma_e4b_lora_final.json`):

- **Peak VRAM at `4096 × bs=8` (`gc=on`, 3 repeats):** **`92.18 GiB → 33.76 GiB`** (**`−58.42 GiB` / `−63.4%`**, `2.73×` lower; `0.00 GiB` spread across all 3 repeats)
- **Peak VRAM at `4096 × bs=4` (`gc=on`, 3 repeats):** **`54.43 GiB → 24.84 GiB`** (**`−29.59 GiB` / `−54.4%`**)
- **Throughput at `4096 × bs=8` (`gc=on`, 3 repeats):** **`10,043.4 → 10,596.4 tok/s`** (**`+5.5%`**)
- **Bit-exact loss parity (`4096 × bs=8`, 3 repeats):** `train_loss` **`1.261 == 1.261`**, step-20 loss **`1.196 == 1.196`**
- **Unlocks `gradient_checkpointing=false` (`4096 × bs=4`, 3 repeats):** Base **OOMs (`>139.8 GiB`, 3/3)** → Ours runs in **`119.78 GiB`** at **`12,591.1 tok/s`** (**`+25.4%`** higher throughput than base's fastest fitting config!)
- **Unlocks `4×` max batch size on `1× H200`:** Base **OOMs** at `bs=16` → Ours runs **`bs=16` in `54.69 GiB` (`11,132.9 tok/s`, `+10.8%`)** and **`bs=32` (`131,072` tok/step) in `109.04 GiB` (`10,850.3 tok/s`)**
- **Multimodal Audio SFT (companion `ft-gemma` track, 79.5% masked audio tokens):** `0.999802` grad cosine, `1.557×` step speedup, **`+55.1%`** end-to-end throughput (`4.95 → 7.67 samples/s`) and **`−23.7 GB`** peak VRAM.

## How to reproduce

Runs verbatim on both `base_commit` (`b9da225f`, which ignores `HALO_WRAPPER_FLCE`) and `opt-gemma` inside stock `public.ecr.aws/whitecircle/halo:hopper-1.3.1` on `1× H200` with zero tokens (~3 min per side):

```bash
bash -c "HALO_WRAPPER_FLCE=1 python3 scripts/training/sft.py \
  examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml \
  --model_name_or_path=google/gemma-4-E4B-it \
  --attn_implementation=sdpa \
  --assistant_message_template=$'<|turn>model\n' \
  --pad_token='<pad>' \
  --per_device_train_batch_size=8 \
  --gradient_accumulation_steps=1 \
  --max_length=4096 \
  --packing=true \
  --train_on_completions_only=true \
  --use_liger_kernel=true \
  --max_steps=20 \
  --eval_strategy=no \
  --save_strategy=no \
  --seed=42 \
  --report_to=none \
  --output_dir=/tmp/opt-gemma-e4b-lora"
```

- Public writeup Space (open without sign-in): `https://huggingface.co/spaces/vasanth009/halo-opt-gemma-wrapper-flce`
- Sanitized coding-agent trajectories: `https://huggingface.co/datasets/vasanth009/halo-gemma4-trajectories`

## What it builds on

White Circle Halo (`https://github.com/whitecircle/halo`), Liger Kernel (`https://github.com/linkedin/Liger-Kernel`), Google Gemma 4 E4B (`https://huggingface.co/google/gemma-4-E4B-it`), and HuggingFaceH4 UltraChat 200K (`https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k`).

## Limits

Opt-in via `HALO_WRAPPER_FLCE=1` and scoped to `tp=cp=pp=1`, non-prefix-LM, non-router-aux multimodal wrappers with a plain CUDA `nn.Linear` head. On small `batch=1` text-only MoE runs with a trainable `lm_head` (`gemma4-26b-a4b-sft-ep2`, 2k/4k `bs=1`), Liger's fp32 `dWeight` chunk accumulation adds ~175 ms/step (`0.67–0.76×` slower while saving `1.3–3.8 GiB`). The patch is therefore opt-in and targeted at LoRA / frozen-head SFT, large-batch SFT, and high-masking multimodal SFT.

## Acknowledgment

- Rules read and accepted by: `@vasanthsreeram`, 2026-12-09
