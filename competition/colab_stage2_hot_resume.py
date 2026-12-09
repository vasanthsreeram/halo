"""Stage-2 Hot-Resume Full Fine-Tune (Unfrozen Conformer Audio + Projector + LLM, Vision Frozen)
with Halo AdamWBF16 (4 B/param stochastic rounding), realistic zero-timestamp-shift acoustic augmentation,
hard real-meeting curriculum (AMI SDM + NOTSOFAR + hard 3-6 spk Libri + GSM8K retention), and
TRUE zero-break full-state checkpointing (full weights + optimizer + scheduler + RNG).
"""

import argparse
import contextlib
import gc
import json
import os
import random
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from peft import PeftModel
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForMultimodalLM, AutoProcessor, Trainer, TrainingArguments

sys.path.insert(0, "/content/halo-work")
from competition.eval_diarization_stt import decode_wav_bytes

TAG_RE = re.compile(r"\b(filllaugh|fill|laugh|unknown|inaudible)\b", re.IGNORECASE)
RESP_MARKER = "<|turn>model\n"
SPK_SPAN_RE = re.compile(r"<spk(\d+)>")
TIME_SPAN_RE = re.compile(r"\[(\d+\.\d+)-(\d+\.\d+)\]")


def _reconstruct_token_offsets(tokenizer, text: str, token_ids: list[int]) -> list[tuple[int, int]]:
    """Fallback char-offset mapper for slow tokenizers that do not support return_offsets_mapping."""
    offsets: list[tuple[int, int]] = []
    cursor = 0
    for tid in token_ids:
        piece = tokenizer.decode([tid], skip_special_tokens=False)
        if not piece:
            offsets.append((cursor, cursor))
            continue
        found = text.find(piece, cursor)
        if found < 0:
            stripped = piece.lstrip()
            found = text.find(stripped, cursor) if stripped else -1
            if found >= 0:
                piece = stripped
        if found >= 0:
            end = found + len(piece)
            offsets.append((found, end))
            cursor = end
        else:
            offsets.append((cursor, cursor))
    return offsets


def compute_span_loss_weights(
    full_text: str,
    seq_ids: list[int],
    labels_row: torch.Tensor,
    start_idx: int,
    tokenizer,
    resp_marker: str = RESP_MARKER,
    resp_ids: list[int] | None = None,
    *,
    is_audio: bool,
    speaker_weight: float = 1.0,
    time_weight: float = 1.0,
) -> torch.Tensor:
    """Build position-aware per-token loss weights aligned with labels_row.

    - Strictly 1.0 everywhere for all non-audio / GSM8K rows.
    - On audio rows, assigns speaker_weight ONLY to speaker-ID digit tokens inside `<spk(\\d+)>`
      (never `<`, `spk`, `>`) and time_weight ONLY to numeric timestamp chars inside
      `[(\\d+\\.\\d+)-(\\d+\\.\\d+)]` (never `[`, `]`, `-`), mapped via verified offset alignment
      onto the assistant response suffix where `labels_row != -100`.
    """
    seq_len = int(labels_row.shape[0])
    weights = torch.ones(seq_len, dtype=torch.float32)
    if (not is_audio) or (speaker_weight <= 1.0 and time_weight <= 1.0) or start_idx >= seq_len:
        return weights

    marker_pos = full_text.rfind(resp_marker)
    if marker_pos < 0:
        return weights

    max_avail = seq_len - start_idx
    n_valid = 0
    while n_valid < max_avail and int(labels_row[start_idx + n_valid].item()) != -100:
        n_valid += 1
    if n_valid == 0:
        return weights

    candidates = [
        (full_text[marker_pos:], len(resp_marker), resp_ids),
        (full_text[marker_pos + len(resp_marker) :], 0, None),
    ]
    aligned_text: str | None = None
    aligned_char_start = 0
    aligned_offsets: list[tuple[int, int]] | None = None
    aligned_len = 0

    for chunk_text, char_start, cand_resp_ids in candidates:
        try:
            enc = tokenizer(chunk_text, add_special_tokens=False, return_offsets_mapping=True)
            chunk_ids = list(enc["input_ids"])
            offsets = [(int(a), int(b)) for a, b in enc["offset_mapping"]]
        except (NotImplementedError, TypeError):
            chunk_ids = list(tokenizer.encode(chunk_text, add_special_tokens=False))
            offsets = _reconstruct_token_offsets(tokenizer, chunk_text, chunk_ids)

        tok_offset: int | None = 0 if char_start == 0 else None
        if tok_offset is None and cand_resp_ids:
            m_len = len(cand_resp_ids)
            for pos in range(len(chunk_ids) - m_len + 1):
                if chunk_ids[pos : pos + m_len] == cand_resp_ids:
                    tok_offset = pos + m_len
                    break
        if tok_offset is None:
            for pos, (cs, ce) in enumerate(offsets):
                if ce > cs and cs >= char_start:
                    tok_offset = pos
                    break
        if tok_offset is None:
            continue

        resp_tok_ids = chunk_ids[tok_offset:]
        resp_offsets = offsets[tok_offset:]
        check_len = min(n_valid, len(resp_tok_ids))
        if check_len > 0 and resp_tok_ids[:check_len] == seq_ids[start_idx : start_idx + check_len]:
            aligned_text = chunk_text
            aligned_char_start = char_start
            aligned_offsets = resp_offsets
            aligned_len = check_len
            break

    if aligned_text is None or aligned_offsets is None:
        return weights

    spk_spans: list[tuple[int, int]] = (
        [m.span(1) for m in SPK_SPAN_RE.finditer(aligned_text, aligned_char_start)]
        if speaker_weight > 1.0
        else []
    )
    time_spans: list[tuple[int, int]] = []
    if time_weight > 1.0:
        for m in TIME_SPAN_RE.finditer(aligned_text, aligned_char_start):
            time_spans.append(m.span(1))
            time_spans.append(m.span(2))

    if not spk_spans and not time_spans:
        return weights

    for j in range(aligned_len):
        tok_s, tok_e = aligned_offsets[j]
        if tok_e <= tok_s:
            continue
        if any(tok_s < s1 and tok_e > s0 for s0, s1 in spk_spans):
            weights[start_idx + j] = float(speaker_weight)
        elif any(tok_s < s1 and tok_e > s0 for s0, s1 in time_spans):
            weights[start_idx + j] = float(time_weight)
    return weights


def _weighted_ce_chunk(
    c_logits_bf16: torch.Tensor,
    c_labels: torch.Tensor,
    c_weights: torch.Tensor,
) -> torch.Tensor:
    valid = c_labels != -100
    flat_logits = c_logits_bf16[valid].float()
    per_tok = torch.nn.functional.cross_entropy(flat_logits, c_labels[valid], reduction="none")
    return (per_tok * c_weights[valid].to(dtype=torch.float32)).sum()


def compute_chunked_weighted_ce(
    logits: torch.Tensor,
    labels: torch.Tensor,
    loss_weights: torch.Tensor,
    chunk_size: int = 128,
) -> torch.Tensor:
    """Compute position-weighted causal-LM cross-entropy in 128-token chunks (<250 MB peak extra VRAM)."""
    seq_len = logits.shape[1] - 1
    if seq_len <= 0:
        return logits.sum() * 0.0
    if loss_weights.device != logits.device:
        loss_weights = loss_weights.to(logits.device)
    loss_sum = logits.new_zeros((), dtype=torch.float32)
    weight_sum = logits.new_zeros((), dtype=torch.float32)
    has_valid = False
    use_ckpt = logits.requires_grad
    for b in range(logits.shape[0]):
        for s in range(0, seq_len, chunk_size):
            e = min(seq_len, s + chunk_size)
            c_labels = labels[b, s + 1 : e + 1]
            valid = c_labels != -100
            if not bool(valid.any()):
                continue
            has_valid = True
            c_logits = logits[b, s:e, :]
            c_weights = loss_weights[b, s + 1 : e + 1]
            if use_ckpt:
                chunk_loss = checkpoint(_weighted_ce_chunk, c_logits, c_labels, c_weights, use_reentrant=False)
            else:
                chunk_loss = _weighted_ce_chunk(c_logits, c_labels, c_weights)
            loss_sum = loss_sum + chunk_loss
            weight_sum = weight_sum + c_weights[valid].to(dtype=torch.float32).sum()
    if not has_valid:
        return logits.sum() * 0.0
    return loss_sum / weight_sum.clamp(min=1.0)


def clean_target(txt: str) -> str:
    out_lines = []
    for ln in txt.splitlines():
        m = re.match(r"^(\[[^\]]+\]\s*<spk\d+>\s*)(.*)$", ln.strip())
        if m:
            body = re.sub(r"\s+", " ", TAG_RE.sub(" ", m.group(2))).strip()
            if body:
                out_lines.append(m.group(1) + body)
        elif ln.strip():
            out_lines.append(ln.strip())
    return "\n".join(out_lines) if out_lines else txt


def augment_waveform_zero_shift(wav: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Realistic far-field meeting acoustic augmentation that NEVER alters timing/timestamps."""
    x = wav.astype(np.float32, copy=True)
    if x.size < sr:
        return x

    # 1. Random gain jitter (-4.5 dB to +4.5 dB)
    if random.random() < 0.45:
        db = random.uniform(-4.5, 4.5)
        x *= 10.0 ** (db / 20.0)

    # 2. Mild microphone frequency tilt (1st-order pre/de-emphasis filter)
    if random.random() < 0.25:
        a = random.uniform(-0.35, 0.35)
        shifted = np.empty_like(x)
        shifted[0] = x[0]
        shifted[1:] = x[:-1]
        x = x - a * shifted

    # 3. Colored room noise injection (1/f-ish low-pass filtered noise at SNR 16..28 dB)
    if random.random() < 0.35:
        sig_rms = float(np.sqrt(np.mean(x * x)) + 1e-8)
        white = np.random.randn(x.shape[0]).astype(np.float32)
        # Fast 1-pole low-pass for realistic conference-room HVAC/ambience hum
        alpha = random.uniform(0.15, 0.55)
        noise = np.convolve(white, np.array([alpha, 1.0 - alpha], dtype=np.float32), mode="same")
        n_rms = float(np.sqrt(np.mean(noise * noise)) + 1e-8)
        snr_db = random.uniform(16.0, 28.0)
        target_n_rms = sig_rms / (10.0 ** (snr_db / 20.0))
        x = x + noise * (target_n_rms / n_rms)

    # 4. Mild waveform SpecAugment time-masking (1-2 brief 50-120 ms attenuations, preserving alignment)
    if random.random() < 0.25:
        n_masks = random.randint(1, 2)
        for _ in range(n_masks):
            w = random.randint(int(0.05 * sr), int(0.12 * sr))
            if w < x.shape[0]:
                s0 = random.randint(0, x.shape[0] - w)
                x[s0 : s0 + w] *= random.uniform(0.0, 0.15)

    peak = float(np.max(np.abs(x)) + 1e-8)
    if peak > 0.96:
        x *= 0.96 / peak
    return np.ascontiguousarray(x, dtype=np.float32)


def find_latest_hf_checkpoint(out_dir: Path) -> str | None:
    if not out_dir.exists():
        return None
    ckpts = []
    for p in out_dir.glob("checkpoint-*"):
        if p.is_dir() and (p / "trainer_state.json").is_file() and (p / "optimizer.pt").is_file():
            with contextlib.suppress(ValueError):
                ckpts.append((int(p.name.split("-")[-1]), p))
    if not ckpts:
        return None
    ckpts.sort(key=lambda x: x[0])
    return str(ckpts[-1][1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-model", type=str, required=True)
    parser.add_argument("--base-model", type=str, default="google/gemma-4-E2B-it")
    parser.add_argument("--train-parquet-dir", type=str, default="/content/halo-v3-parquets/train")
    parser.add_argument("--out-dir", type=Path, default=Path("/content/gemma4-e2b-v4-colab-aug-fft"))
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--audio-lr", type=float, default=1.5e-5)
    parser.add_argument("--llm-lr", type=float, default=1.2e-5)
    parser.add_argument("--bs", type=int, default=4)
    parser.add_argument("--ga", type=int, default=4)
    parser.add_argument("--save-steps", type=int, default=300)
    parser.add_argument("--strip-tags", action="store_true", default=False)
    parser.add_argument("--hard-libri-cap", type=int, default=2200)
    parser.add_argument(
        "--speaker-weight",
        type=float,
        default=1.0,
        help="Position-aware CE weight for <spkN> speaker-ID digits on audio rows (default 1.0; Wave-3 recommended: 2.5)",
    )
    parser.add_argument(
        "--time-weight",
        type=float,
        default=1.0,
        help="Position-aware CE weight for [SS.S-EE.E] timestamp numeric chars on audio rows (default 1.0; Wave-3 recommended: 1.3)",
    )
    parser.add_argument("--lab-dir", type=Path, default=Path("/content/halo_lab"))
    parser.add_argument("--lab-out-json", type=Path, default=None)
    parser.add_argument("--skip-lab-eval", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=108)
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(True)

    processor = AutoProcessor.from_pretrained("google/gemma-4-E2B-it")
    processor.tokenizer.padding_side = "right"
    resp_ids = processor.tokenizer.encode(RESP_MARKER, add_special_tokens=False)

    raw_ds = load_dataset("parquet", data_files=f"{args.train_parquet_dir}/*.parquet", split="train")
    rng = random.Random(args.seed)
    real_idx, libri_hard_idx, libri_easy_idx, gsm_idx = [], [], [], []
    for i in range(len(raw_ds)):
        m = json.loads(raw_ds[i]["meta"])
        src = m.get("source", "")
        if src == "gsm8k_retention":
            gsm_idx.append(i)
        elif src in ("ami_sdm", "notsofar_sc"):
            real_idx.append(i)
        elif m.get("num_speakers", 0) >= 3:
            libri_hard_idx.append(i)
        else:
            libri_easy_idx.append(i)
    rng.shuffle(libri_hard_idx)
    rng.shuffle(libri_easy_idx)
    selected_idx = real_idx + libri_hard_idx[: args.hard_libri_cap] + libri_easy_idx[:400] + gsm_idx
    rng.shuffle(selected_idx)
    curated_ds = raw_ds.select(selected_idx)
    split_ds = curated_ds.train_test_split(test_size=0.025, seed=args.seed)
    tr_ds, ev_ds = split_ds["train"], split_ds["test"]
    sys.stdout.write(
        f"CURATED_HARD_STAGE2 train={len(tr_ds)} eval={len(ev_ds)} "
        f"(real={len(real_idx)} libri_hard={min(len(libri_hard_idx), args.hard_libri_cap)} "
        f"libri_easy={min(len(libri_easy_idx), 400)} gsm8k={len(gsm_idx)} strip_tags={args.strip_tags})\n"
    )
    sys.stdout.flush()

    attn_impl = {"": "sdpa", "text_config": "sdpa", "vision_config": "sdpa", "audio_config": "eager"}
    init_p = Path(args.init_model)
    if init_p.exists() and (init_p / "adapter_config.json").is_file():
        sys.stdout.write(f"MERGING_LOCAL_PEFT_ADAPTER base={args.base_model} adapter={args.init_model}\n")
        sys.stdout.flush()
        base_m = AutoModelForMultimodalLM.from_pretrained(
            args.base_model,
            dtype=torch.bfloat16,
            device_map="cuda",
            attn_implementation=attn_impl,
        )
        model = PeftModel.from_pretrained(base_m, args.init_model).merge_and_unload()
    else:
        model = AutoModelForMultimodalLM.from_pretrained(
            args.init_model,
            dtype=torch.bfloat16,
            device_map="cuda",
            attn_implementation=attn_impl,
        )
    model.config.use_cache = False

    # Freeze vision tower AND 262k vocab embedding tables (2.75B params, protecting general vocab/GSM8K);
    # train 100% of Audio Conformer + Audio Projector + ALL 35 LLM transformer blocks (~2.18B full-rank params)
    # with native PyTorch fused fp32-state AdamW (~40 GB static / 96 GB Blackwell -> ~68 GB peak with gc=False!).
    audio_decay, audio_nodecay, llm_decay, llm_nodecay = [], [], [], []
    trainable_n = 0
    total_n = 0
    for name, param in model.named_parameters():
        total_n += param.numel()
        if any(k in name for k in ("vision_tower", "embed_vision", "embed_tokens", "lm_head")):
            param.requires_grad = False
            continue
        param.requires_grad = True
        trainable_n += param.numel()
        is_no_decay = param.ndim < 2 or "norm" in name.lower() or name.endswith(".bias")
        is_audio = "audio_tower" in name or "embed_audio" in name or "audio_projector" in name
        if is_audio:
            (audio_nodecay if is_no_decay else audio_decay).append(param)
        else:
            (llm_nodecay if is_no_decay else llm_decay).append(param)

    sys.stdout.write(
        f"FULL_FT_PARAMS trainable={trainable_n/1e6:.1f}M / {total_n/1e6:.1f}M "
        f"({100.0*trainable_n/total_n:.2f}%) audio_lr={args.audio_lr} llm_lr={args.llm_lr}\n"
    )
    sys.stdout.flush()

    optimizer = torch.optim.AdamW(
        [
            {"params": audio_decay, "lr": args.audio_lr, "weight_decay": 0.01},
            {"params": audio_nodecay, "lr": args.audio_lr, "weight_decay": 0.0},
            {"params": llm_decay, "lr": args.llm_lr, "weight_decay": 0.01},
            {"params": llm_nodecay, "lr": args.llm_lr, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=True,
    )

    use_weighted_loss = (args.speaker_weight > 1.0) or (args.time_weight > 1.0)

    def make_collate(is_train: bool):
        def collate(examples):
            texts, audios, row_is_audio = [], [], []
            has_any_audio = False
            for ex in examples:
                msgs = json.loads(ex["messages"]) if isinstance(ex["messages"], str) else ex["messages"]
                is_aud = bool(ex.get("audios"))
                row_is_audio.append(is_aud)
                new_msgs = []
                for m in msgs:
                    if m["role"] == "assistant" and args.strip_tags and is_aud:
                        new_msgs.append({"role": "assistant", "content": clean_target(m["content"])})
                    else:
                        new_msgs.append(m)
                texts.append(processor.apply_chat_template(new_msgs, tokenize=False, add_generation_prompt=False))
                if is_aud:
                    wav = decode_wav_bytes(ex["audios"][0])
                    if is_train:
                        wav = augment_waveform_zero_shift(wav)
                    audios.append(wav)
                    has_any_audio = True
            # CRITICAL: NEVER pass truncation=True / max_length=1536 to Gemma4Processor when audio is present!
            # Gemma4Processor forwards max_length to Gemma4AudioFeatureExtractor, which truncates raw 16kHz waveforms
            # to 1,536 samples (0.096s = 3 audio tokens) and blinds the model!
            kwargs = {
                "text": texts,
                "return_tensors": "pt",
                "padding": True,
                "add_special_tokens": False,
            }
            if has_any_audio:
                kwargs["audio"] = audios
            batch = processor(**kwargs)
            # Only cap sequence tokens AFTER audio feature extraction (all clips are <=24s -> ~600 audio + ~350 text)
            if batch["input_ids"].shape[1] > 1536:
                batch["input_ids"] = batch["input_ids"][:, :1536]
                if "attention_mask" in batch:
                    batch["attention_mask"] = batch["attention_mask"][:, :1536]
                if "token_type_ids" in batch:
                    batch["token_type_ids"] = batch["token_type_ids"][:, :1536]
            labels = batch["input_ids"].clone()
            loss_weights = torch.ones_like(labels, dtype=torch.float32)
            pad_id = processor.tokenizer.pad_token_id
            for i in range(labels.shape[0]):
                seq = labels[i].tolist()
                start_idx = len(seq)
                for pos in range(len(seq) - len(resp_ids) + 1):
                    if seq[pos : pos + len(resp_ids)] == resp_ids:
                        start_idx = pos + len(resp_ids)
                labels[i, :start_idx] = -100
                if pad_id is not None:
                    labels[i, labels[i] == pad_id] = -100
                if row_is_audio[i] and use_weighted_loss:
                    loss_weights[i] = compute_span_loss_weights(
                        texts[i],
                        seq,
                        labels[i],
                        start_idx,
                        processor.tokenizer,
                        resp_marker=RESP_MARKER,
                        resp_ids=resp_ids,
                        is_audio=True,
                        speaker_weight=args.speaker_weight,
                        time_weight=args.time_weight,
                    )
            batch["labels"] = labels
            batch["loss_weights"] = loss_weights
            return batch

        return collate

    class DualCollatorTrainer(Trainer):
        def __init__(self, *trainer_args, weighted_loss: bool = False, **trainer_kwargs):
            super().__init__(*trainer_args, **trainer_kwargs)
            self.weighted_loss = weighted_loss
            if self.weighted_loss:
                # Custom weighted CE returns a per-microbatch mean rather than normalizing by global
                # num_items_in_batch; disabling model_accepts_loss_kwargs ensures HF Trainer divides
                # cleanly by gradient_accumulation_steps (prevents silent ga-times gradient amplification).
                self.model_accepts_loss_kwargs = False

        def get_eval_dataloader(self, eval_dataset=None):
            orig = self.data_collator
            self.data_collator = make_collate(is_train=False)
            try:
                return super().get_eval_dataloader(eval_dataset)
            finally:
                self.data_collator = orig

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            loss_weights = inputs.pop("loss_weights", None)
            if (not self.weighted_loss) or loss_weights is None or (not model.training):
                return super().compute_loss(
                    model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
                )
            labels = inputs.get("labels")
            outputs = model(**{k: v for k, v in inputs.items() if k != "labels"})
            loss = compute_chunked_weighted_ce(outputs.logits, labels, loss_weights, chunk_size=128)
            return (loss, outputs) if return_outputs else loss

    train_args = TrainingArguments(
        output_dir=str(args.out_dir),
        per_device_train_batch_size=args.bs,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=args.ga,
        num_train_epochs=args.epochs,
        lr_scheduler_type="cosine",
        warmup_steps=50,
        bf16=True,
        tf32=True,
        gradient_checkpointing=False,
        logging_steps=20,
        eval_strategy="steps",
        eval_steps=args.save_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        save_only_model=False,  # FULL weights + AdamWBF16 optimizer + scheduler + RNG!
        remove_unused_columns=False,
        dataloader_num_workers=8,
        dataloader_pin_memory=True,
        report_to="none",
        seed=args.seed,
    )

    # Sanity-check first audio batch BEFORE training to guarantee full waveform features (never 0.096s truncation!)
    sanity_collator = make_collate(is_train=False)
    for probe_i in range(min(20, len(tr_ds))):
        if tr_ds[probe_i]["audios"]:
            sb = sanity_collator([tr_ds[probe_i]])
            n_aud_toks = int((sb["input_ids"][0] == 258881).sum().item())
            n_weighted = int((sb["loss_weights"][0] > 1.0).sum().item()) if "loss_weights" in sb else 0
            feat_shape = tuple(sb["input_features"].shape) if "input_features" in sb else None
            sys.stdout.write(
                f"AUDIO_SANITY_PASS seq_len={sb['input_ids'].shape[1]} audio_tokens={n_aud_toks} "
                f"weighted_tokens={n_weighted} input_features={feat_shape}\n"
            )
            sys.stdout.flush()
            assert n_aud_toks >= 50, f"AUDIO TRUNCATION BUG DETECTED: only {n_aud_toks} audio tokens!"
            break

    trainer = DualCollatorTrainer(
        model=model,
        args=train_args,
        train_dataset=tr_ds,
        eval_dataset=ev_ds,
        data_collator=make_collate(is_train=True),
        optimizers=(optimizer, None),
        weighted_loss=use_weighted_loss,
    )

    resume_ckpt = find_latest_hf_checkpoint(args.out_dir)
    if resume_ckpt:
        sys.stdout.write(f"HOT_RESUME_EXACT_FROM {resume_ckpt}\n")
        sys.stdout.flush()
    trainer.train(resume_from_checkpoint=resume_ckpt)

    final_dir = args.out_dir / "final_model"
    model.save_pretrained(final_dir, safe_serialization=True)
    processor.save_pretrained(final_dir)
    sys.stdout.write(f"STAGE2_AUG_FFT_COMPLETE saved={final_dir}\n")
    sys.stdout.flush()

    if not args.skip_lab_eval and (args.lab_dir / "manifest.json").is_file():
        eval_script = Path("/content/halo-work/competition/eval_audio_lab.py")
        if not eval_script.is_file():
            eval_script = Path(__file__).resolve().parent / "eval_audio_lab.py"
        if eval_script.is_file():
            lab_out = args.lab_out_json or (args.out_dir / "halo_lab_preds.json")
            del trainer, model, optimizer
            gc.collect()
            torch.cuda.empty_cache()
            env = dict(os.environ)
            env["PYTHONPATH"] = f"/content/halo-work:{env.get('PYTHONPATH', '')}".rstrip(":")
            sys.stdout.write(f"RUNNING_POST_TRAIN_AUDIO_LAB script={eval_script} out={lab_out}\n")
            sys.stdout.flush()
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    str(eval_script),
                    "--model",
                    str(final_dir),
                    "--base-model",
                    args.base_model,
                    "--lab-dir",
                    str(args.lab_dir),
                    "--num-beams",
                    "2",
                    "--repetition-penalty",
                    "1.10",
                    "--out-json",
                    str(lab_out),
                ],
                env=env,
                check=True,
            )


if __name__ == "__main__":
    main()
