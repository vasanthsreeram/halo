"""Verifiable-Reward RL (MCAR v3 + Anchored Greedy Dr.GRPO) for joint overlapping speaker diarisation and STT on Gemma 4 E2B.

Upgrades over v1:
- Zero-OOM memory layout: gradient checkpointing on backward pass (disabled during rollout generate()),
  configurable micro-batching (--micro-batch-size, default 2), and CPU-staged full_inputs -> fits in ~26 GB on 80 GB H100.
- Anchored Greedy + Sampled Dr.GRPO: rollout 0 of every clip is deterministic greedy (aligned with winning greedy inference),
  rollouts 1..G-1 are stochastic explorations. Eliminates baseline drift, reduces zero-variance skips, and tracks live greedy metrics.
- True zero-break hot-resume (--resume-from auto|<dir>): saves full adapter + optimizer + cosine scheduler + dataset cursor +
  RNG states + best-reward adapter every --save-every steps, with optional periodic HuggingFace Hub sync (--hub-sync-repo).
- Supports initializing from EITHER a PEFT LoRA adapter OR a full merged checkpoint (e.g. unfrozen audio tower / FFT).
- Fixed contradictory NOTSOFAR markup penalty: only penalizes SPURIOUS markup leaks absent from clip reference.
- Hard-meeting curriculum weighting (default 75% real AMI SDM + NOTSOFAR overlapping meetings, 25% synthetic LibriSpeech).
"""

import argparse
import gc
import json
import math
import random
import re
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download
from peft import LoraConfig, PeftModel, get_peft_model
from scipy.optimize import linear_sum_assignment
from transformers import AutoModelForMultimodalLM, AutoProcessor

from competition.eval_diarization_stt import (
    LINE_RE,
    _is_peft_adapter,
    decode_wav_bytes,
    normalize_text,
    parse_predicted_segments,
    score_clip,
    word_edit_distance,
)

MARKUP_LEAK_RE = re.compile(r"\b(filllaugh|fill|laugh|unknown|inaudible)\b", re.IGNORECASE)
PURE_BC = frozenset(
    {
        "yeah",
        "yep",
        "yes",
        "um",
        "uh",
        "mm",
        "mmm",
        "hmm",
        "mm hmm",
        "okay",
        "ok",
        "oh",
        "oh yeah",
        "ba",
        "mhm",
        "uh huh",
    }
)


def longest_error_burst(ref_words: list[str], hyp_words: list[str]) -> int:
    n, m = len(ref_words), len(hyp_words)
    if m == 0:
        return 0
    if n == 0:
        return m
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        rw = ref_words[i - 1]
        row = dp[i]
        prev = dp[i - 1]
        for j in range(1, m + 1):
            cost = 0 if rw == hyp_words[j - 1] else 1
            row[j] = min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + cost)
    i, j = n, m
    cur = 0
    best = 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref_words[i - 1] == hyp_words[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            cur = 0
            i -= 1
            j -= 1
        elif j > 0 and dp[i][j] == dp[i][j - 1] + 1:
            cur += 1
            best = max(best, cur)
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            cur += 1
            best = max(best, cur)
            i -= 1
            j -= 1
        else:
            cur = 0
            i -= 1
    return best


def compute_mcar_reward(pred_text: str, meta: dict) -> tuple[float, dict]:
    dur = float(meta["duration_sec"])
    ref_segs = meta["segments"]
    hyp_segs = parse_predicted_segments(pred_text, dur)
    sc = score_clip(ref_segs, hyp_segs, dur)

    cp_wer = sc["cp_edits"] / max(1.0, float(sc["ref_words"]))
    tcp_wer = sc["tcp_edits"] / max(1.0, float(sc["ref_words"]))
    der = sc["der_num"] / max(1.0, float(sc["der_den"]))
    cnt_exact = float(sc["count_exact"])

    ref_by_spk: dict[str, list[dict]] = defaultdict(list)
    hyp_by_spk: dict[str, list[dict]] = defaultdict(list)
    for s in ref_segs:
        ref_by_spk[s["speaker"]].append(s)
    for s in hyp_segs:
        hyp_by_spk[s["speaker"]].append(s)
    ref_spks = sorted(ref_by_spk.keys())
    hyp_spks = sorted(hyp_by_spk.keys())
    dim = max(len(ref_spks), len(hyp_spks), 1)
    cost = np.zeros((dim, dim), dtype=np.float64)
    rw_map = {s: " ".join(x["text"] for x in sorted(ref_by_spk[s], key=lambda u: u["start"])).split() for s in ref_spks}
    hw_map = {s: " ".join(x["text"] for x in sorted(hyp_by_spk[s], key=lambda u: u["start"])).split() for s in hyp_spks}
    for i in range(dim):
        rw = rw_map[ref_spks[i]] if i < len(ref_spks) else []
        for j in range(dim):
            hw = hw_map[hyp_spks[j]] if j < len(hyp_spks) else []
            cost[i, j] = word_edit_distance(rw, hw)
    r_ind, c_ind = linear_sum_assignment(cost)

    max_burst = 0
    time_scores = []
    for ri, ci in zip(r_ind, c_ind, strict=True):
        rw = rw_map[ref_spks[ri]] if ri < len(ref_spks) else []
        hw = hw_map[hyp_spks[ci]] if ci < len(hyp_spks) else []
        max_burst = max(max_burst, longest_error_burst(rw, hw))
        if ri < len(ref_spks) and ci < len(hyp_spks):
            r_list = ref_by_spk[ref_spks[ri]]
            h_list = hyp_by_spk[hyp_spks[ci]]
            for hs in h_list:
                best_te = min(abs(hs["start"] - rs["start"]) + abs(hs["end"] - rs["end"]) for rs in r_list)
                time_scores.append(math.exp(-max(0.0, best_te - 0.3)))

    lines = [ln.strip() for ln in (pred_text or "").splitlines() if ln.strip()]
    bad_time_order = 0
    if lines:
        norm_lines = [
            re.sub(r"\s+", " ", re.sub(r"^\s*\[[^\]]+\]\s*", "", ln.lower())).strip()
            for ln in lines
        ]
        dup_ratio = 1.0 - (len(set(norm_lines)) / len(norm_lines))
        fmt_matches = 0
        for ln in lines:
            m = LINE_RE.match(ln)
            if m:
                fmt_matches += 1
                if m.group(1) is not None and m.group(2) is not None and float(m.group(1)) >= float(m.group(2)):
                    bad_time_order += 1
        fmt_ratio = fmt_matches / len(lines)
    else:
        dup_ratio = 1.0
        fmt_ratio = 0.0

    # Only penalize SPURIOUS markup leaks not present in this clip's ground-truth segments
    # (prevents contradicting cpWER on NOTSOFAR clips whose GT still contains fill/unknown).
    ref_full_text = " ".join(s["text"] for s in ref_segs)
    ref_leaks = len(MARKUP_LEAK_RE.findall(ref_full_text))
    hyp_leaks = len(MARKUP_LEAK_RE.findall(pred_text or ""))
    spurious_leaks = max(0, hyp_leaks - ref_leaks)

    # GT-relative pure-backchannel spam & over-segmentation penalty
    ref_pbc = sum(1 for s in ref_segs if normalize_text(s["text"]) in PURE_BC)
    hyp_pbc = sum(1 for s in hyp_segs if normalize_text(s["text"]) in PURE_BC)
    excess_pbc = max(0, hyp_pbc - ref_pbc)

    bc_rep_hits = 0
    last_bc: dict[str, tuple[str, float]] = {}
    for s in hyp_segs:
        spk = s["speaker"]
        nt = normalize_text(s["text"])
        if nt in PURE_BC:
            prev = last_bc.get(spk)
            if prev is not None and prev[0] == nt and (float(s["start"]) - prev[1]) <= 1.5:
                bc_rep_hits += 1
            last_bc[spk] = (nt, float(s["end"]))
        else:
            last_bc.pop(spk, None)

    excess_turn_ratio = max(0.0, (len(hyp_segs) / max(1.0, float(len(ref_segs)))) - 1.25)
    r_bc_seg = (
        -0.06 * min(6, excess_pbc)
        - 0.10 * min(4, bc_rep_hits)
        - 0.18 * min(1.0, excess_turn_ratio)
    )

    over_cnt = max(0, len(hyp_spks) - len(ref_spks))
    under_cnt = max(0, len(ref_spks) - len(hyp_spks))

    r_sem = 0.85 * math.exp(-1.2 * cp_wer) + 0.25 * math.exp(-1.2 * tcp_wer)
    r_der = 0.60 * max(0.0, 1.0 - der)
    r_time = 0.25 * (float(np.mean(time_scores)) if time_scores else 0.0)
    r_cnt = 0.32 * cnt_exact - 0.24 * min(4.0, float(over_cnt)) - 0.12 * min(4.0, float(under_cnt))
    r_burst = -0.06 * max(0, max_burst - 2)
    r_logic = -0.45 * dup_ratio - 0.15 * min(3, bad_time_order) - 0.18 * min(4, spurious_leaks) + 0.10 * fmt_ratio
    reward = r_sem + r_der + r_time + r_cnt + r_burst + r_logic + r_bc_seg
    return float(reward), {
        "cp_wer": cp_wer,
        "tcp_wer": tcp_wer,
        "der": der,
        "count_exact": cnt_exact,
        "max_burst": max_burst,
        "leak_hits": spurious_leaks,
        "excess_pbc": excess_pbc,
        "bc_rep_hits": bc_rep_hits,
        "reward": reward,
    }


def load_base_with_sft_and_rl_lora(
    base_model: str,
    sft_adapter: str | None,
    lora_r: int,
    lora_alpha: int,
    resume_adapter_dir: Path | None = None,
):
    if torch.cuda.is_available():
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
    attn_impl = {"": "sdpa", "text_config": "sdpa", "vision_config": "sdpa", "audio_config": "eager"}

    is_adapter = False
    if sft_adapter:
        local_p = Path(sft_adapter)
        if local_p.exists():
            is_adapter = (local_p / "adapter_config.json").is_file()
        else:
            is_adapter = _is_peft_adapter(sft_adapter)
            if not is_adapter:
                try:
                    hf_hub_download(repo_id=sft_adapter, filename="adapter_config.json", repo_type="model")
                    is_adapter = True
                except Exception:
                    is_adapter = False

    if sft_adapter and not is_adapter:
        sys.stdout.write(f"LOAD_MERGED_SFT_BASE model={sft_adapter}\n")
        sys.stdout.flush()
        model = AutoModelForMultimodalLM.from_pretrained(
            sft_adapter,
            dtype=torch.bfloat16,
            device_map="cuda",
            attn_implementation=attn_impl,
        )
        if hasattr(model, "peft_config"):
            sys.stdout.write("DETECTED_AUTO_PEFT_UNMERGED -> merging before RL LoRA!\n")
            sys.stdout.flush()
            model = model.merge_and_unload()
    else:
        model = AutoModelForMultimodalLM.from_pretrained(
            base_model,
            dtype=torch.bfloat16,
            device_map="cuda",
            attn_implementation=attn_impl,
        )
        if sft_adapter:
            sys.stdout.write(f"MERGE_SFT_ADAPTER adapter={sft_adapter}\n")
            sys.stdout.flush()
            model = PeftModel.from_pretrained(model, sft_adapter).merge_and_unload()

    assert not hasattr(model, "peft_config"), "Base SFT model still carries unmerged peft_config!"

    if resume_adapter_dir is not None and (resume_adapter_dir / "adapter_config.json").is_file():
        sys.stdout.write(f"HOT_RESUME_RL_ADAPTER from={resume_adapter_dir}\n")
        sys.stdout.flush()
        model = PeftModel.from_pretrained(model, str(resume_adapter_dir), is_trainable=True)
    else:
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
    logits = out.logits[:, prompt_len - 1 : -1, :]
    chunk = 32
    chunks = []
    seq_len = completion_ids.shape[1]
    for s in range(0, seq_len, chunk):
        e = min(seq_len, s + chunk)
        c_logits = logits[:, s:e, :].float()
        c_tgt = completion_ids[:, s:e]
        nll = F.cross_entropy(
            c_logits.reshape(-1, c_logits.shape[-1]),
            c_tgt.reshape(-1),
            reduction="none",
        ).view(c_tgt.shape)
        chunks.append(-nll)
    return torch.cat(chunks, dim=1)


def _find_latest_checkpoint(out_dir: Path) -> Path | None:
    if not out_dir.exists():
        return None
    ckpts = []
    for p in out_dir.glob("step-*"):
        if p.is_dir() and (p / "adapter_config.json").is_file() and (p / "resume_state.pt").is_file():
            try:
                step_num = int(p.name.split("-")[-1])
                ckpts.append((step_num, p))
            except ValueError:
                pass
    if not ckpts:
        return None
    ckpts.sort(key=lambda x: x[0])
    return ckpts[-1][1]


def _build_curriculum_pool(
    ds,
    seed: int,
    real_meeting_ratio: float,
    real_single_ratio: float = 0.12,
) -> list[int]:
    real_hard: list[int] = []
    real_std: list[int] = []
    real_single: list[int] = []
    synth_multi: list[int] = []
    for idx in range(len(ds)):
        meta = json.loads(ds[idx]["meta"])
        src = meta.get("source", "")
        n_spk = int(meta.get("num_speakers", 0))
        if src == "gsm8k_retention":
            continue
        if src == "ami_sdm" and n_spk == 1:
            real_single.append(idx)
            continue
        if n_spk < 2:
            continue
        if src in ("ami_sdm", "notsofar_sc"):
            if meta.get("num_overlaps", 0) >= 1 or n_spk >= 3:
                real_hard.append(idx)
            else:
                real_std.append(idx)
        else:
            synth_multi.append(idx)

    rng = random.Random(seed)
    rng.shuffle(real_hard)
    rng.shuffle(real_std)
    rng.shuffle(real_single)
    rng.shuffle(synth_multi)

    real_multi = real_hard + real_std
    if real_multi and real_single:
        # Mix ~12% of the real pool from 1-speaker AMI SDM clean clips to prevent 1->2 phantom splits
        real_total = max(len(real_multi), int(round(len(real_multi) / max(1e-6, 1.0 - real_single_ratio))))
        real_pool: list[int] = []
        mi = 0
        s1i = 0
        for _ in range(real_total):
            if rng.random() < real_single_ratio:
                real_pool.append(real_single[s1i % len(real_single)])
                s1i += 1
            else:
                real_pool.append(real_multi[mi % len(real_multi)])
                mi += 1
    else:
        real_pool = real_multi + real_single
    if not real_pool:
        return synth_multi
    if not synth_multi:
        return real_pool

    # Interleave deterministically at the configured real-meeting ratio (default 75% real AMI+NOTSOFAR, 25% Libri)
    pool: list[int] = []
    ri = 0
    si = 0
    total_len = max(len(real_pool) + len(synth_multi), 4000)
    for _ in range(total_len):
        if rng.random() < real_meeting_ratio:
            pool.append(real_pool[ri % len(real_pool)])
            ri += 1
        else:
            pool.append(synth_multi[si % len(synth_multi)])
            si += 1
    return pool


def _sync_to_hub(api: HfApi | None, hub_repo: str, subdir: str, ckpt_dir: Path, log_path: Path):
    if api is None or not hub_repo:
        return
    try:
        if log_path.exists():
            api.upload_file(
                path_or_fileobj=str(log_path),
                path_in_repo=f"{subdir}/rlvr_metrics.jsonl",
                repo_id=hub_repo,
                repo_type="model",
            )
        api.upload_folder(
            folder_path=str(ckpt_dir),
            path_in_repo=f"{subdir}/latest",
            repo_id=hub_repo,
            repo_type="model",
            commit_message=f"Sync RLVR checkpoint {ckpt_dir.name}",
        )
        sys.stdout.write(f"HUB_SYNC_OK repo={hub_repo} path={subdir}/latest ({ckpt_dir.name})\n")
        sys.stdout.flush()
    except Exception as exc:
        sys.stdout.write(f"HUB_SYNC_WARN err={exc}\n")
        sys.stdout.flush()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=str, default="google/gemma-4-E2B-it")
    parser.add_argument("--sft-adapter", type=str, required=True)
    parser.add_argument("--train-parquet-dir", type=str, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--clips-per-step", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=5)
    parser.add_argument("--micro-batch-size", type=int, default=4)
    parser.add_argument("--ppo-epochs", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--min-lr-ratio", type=float, default=0.15)
    parser.add_argument("--warmup-steps", type=int, default=12)
    parser.add_argument("--kl-beta", type=float, default=0.035)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.65)
    parser.add_argument("--greedy-anchor", action="store_true", default=True)
    parser.add_argument("--no-greedy-anchor", dest="greedy_anchor", action="store_false")
    parser.add_argument("--real-meeting-ratio", type=float, default=0.75)
    parser.add_argument("--grad-ckpt", action="store_true", default=True)
    parser.add_argument("--no-grad-ckpt", dest="grad_ckpt", action="store_false")
    parser.add_argument("--save-every", type=int, default=20)
    parser.add_argument("--resume-from", type=str, default="auto")
    parser.add_argument("--hub-sync-repo", type=str, default="")
    parser.add_argument("--hub-sync-subdir", type=str, default="checkpoints/v3_rlvr_h100")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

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

    audio_indices = _build_curriculum_pool(ds, args.seed, args.real_meeting_ratio)
    sys.stdout.write(
        f"MCAR_DRGRPO_V3_POOL n={len(audio_indices)} / {len(ds)} "
        f"clips_per_step={args.clips_per_step} G={args.group_size} mb={args.micro_batch_size} "
        f"greedy_anchor={args.greedy_anchor} grad_ckpt={args.grad_ckpt} real_ratio={args.real_meeting_ratio}\n"
    )
    sys.stdout.flush()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    resume_ckpt: Path | None = None
    if args.resume_from == "auto":
        resume_ckpt = _find_latest_checkpoint(args.out_dir)
    elif args.resume_from and args.resume_from.lower() != "none":
        p = Path(args.resume_from)
        if p.is_dir():
            resume_ckpt = p

    model = load_base_with_sft_and_rl_lora(
        args.base_model,
        args.sft_adapter,
        args.lora_r,
        args.lora_alpha,
        resume_adapter_dir=resume_ckpt,
    )
    if args.grad_ckpt and hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        weight_decay=0.01,
        fused=torch.cuda.is_available(),
    )

    def lr_lambda(cur_step: int) -> float:
        if cur_step < args.warmup_steps:
            return float(cur_step + 1) / float(max(1, args.warmup_steps))
        progress = float(cur_step - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return args.min_lr_ratio + (1.0 - args.min_lr_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda)

    start_step = 1
    cursor = 0
    best_rolling_rew = -1e9
    hist_rew, hist_wer, hist_der, hist_cnt, hist_burst = [], [], [], [], []
    hist_g_wer, hist_g_der = [], []

    if resume_ckpt is not None and (resume_ckpt / "resume_state.pt").is_file():
        st = torch.load(resume_ckpt / "resume_state.pt", map_location="cpu", weights_only=False)
        optim.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        start_step = int(st["step"]) + 1
        cursor = int(st["cursor"])
        best_rolling_rew = float(st.get("best_rolling_rew", -1e9))
        hist_rew = list(st.get("hist_rew", []))
        hist_wer = list(st.get("hist_wer", []))
        hist_der = list(st.get("hist_der", []))
        hist_cnt = list(st.get("hist_cnt", []))
        hist_burst = list(st.get("hist_burst", []))
        hist_g_wer = list(st.get("hist_g_wer", []))
        hist_g_der = list(st.get("hist_g_der", []))
        if "py_rng" in st:
            random.setstate(st["py_rng"])
        if "np_rng" in st:
            np.random.set_state(st["np_rng"])
        if "torch_rng" in st:
            torch.set_rng_state(st["torch_rng"])
        sys.stdout.write(
            f"HOT_RESUME_STATE_LOADED step={start_step - 1} cursor={cursor} best_rew={best_rolling_rew:.3f}\n"
        )
        sys.stdout.flush()

    hub_api = HfApi() if args.hub_sync_repo else None
    log_path = args.out_dir / "rlvr_metrics.jsonl"
    t0 = time.time()

    for step in range(start_step, args.steps + 1):
        c_cnt = args.clips_per_step
        g = args.group_size
        clip_prompts, clip_audios, clip_metas = [], [], []
        for _ in range(c_cnt):
            row = ds[audio_indices[cursor % len(audio_indices)]]
            cursor += 1
            meta = json.loads(row["meta"])
            msgs = json.loads(row["messages"]) if isinstance(row["messages"], str) else row["messages"]
            user_only = [m for m in msgs if m["role"] != "assistant"]
            prompt_text = processor.apply_chat_template(user_only, tokenize=False, add_generation_prompt=True)
            wav = decode_wav_bytes(row["audios"][0])
            clip_prompts.append(prompt_text)
            clip_audios.append(wav)
            clip_metas.append(meta)

        # Ensure gradient checkpointing is OFF during rollout generation so KV cache works at full speed
        if args.grad_ckpt:
            model.gradient_checkpointing_disable()
        model.eval()
        model.config.use_cache = True

        # Encode unique clips ONCE on CPU (eliminates 9x redundant mel-spectrogram extraction!)
        uniq_prompt_cpu = processor(
            text=clip_prompts,
            audio=clip_audios,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        )
        uniq_plen = uniq_prompt_cpu["input_ids"].shape[1]

        def _repeat_batch(batch_dict: dict, repeats: int, batch_dim: int = c_cnt) -> dict:
            out = {}
            for k, v in batch_dict.items():
                if isinstance(v, torch.Tensor) and v.shape[0] == batch_dim:
                    out[k] = v.repeat_interleave(repeats, dim=0)
                else:
                    out[k] = v
            return out

        all_metas_flat: list[dict] = []
        for ci in range(c_cnt):
            for _ in range(g):
                all_metas_flat.append(clip_metas[ci])

        if args.greedy_anchor and g >= 2:
            greedy_inp = {k: v.to("cuda") if isinstance(v, torch.Tensor) else v for k, v in uniq_prompt_cpu.items()}
            with torch.inference_mode():
                g_out = model.generate(
                    **greedy_inp,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    repetition_penalty=1.10,
                    eos_token_id=eos_ids,
                )
            greedy_comps = g_out[:, uniq_plen:].cpu()
            del g_out, greedy_inp

            samp_cpu = _repeat_batch(uniq_prompt_cpu, g - 1)
            samp_inp = {k: v.to("cuda") if isinstance(v, torch.Tensor) else v for k, v in samp_cpu.items()}
            with torch.inference_mode():
                s_out = model.generate(
                    **samp_inp,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=0.95,
                    repetition_penalty=1.08,
                    eos_token_id=eos_ids,
                )
            samp_comps = s_out[:, uniq_plen:].cpu()
            del s_out, samp_inp, samp_cpu

            max_clen = max(greedy_comps.shape[1], samp_comps.shape[1], 1)
            comp_ids_cpu = torch.full((c_cnt * g, max_clen), pad_id, dtype=torch.long)
            for ci in range(c_cnt):
                base_idx = ci * g
                comp_ids_cpu[base_idx, : greedy_comps.shape[1]] = greedy_comps[ci]
                for gi in range(g - 1):
                    s_idx = ci * (g - 1) + gi
                    comp_ids_cpu[base_idx + 1 + gi, : samp_comps.shape[1]] = samp_comps[s_idx]
            del greedy_comps, samp_comps
        else:
            rep_cpu = _repeat_batch(uniq_prompt_cpu, g)
            gen_inp = {k: v.to("cuda") if isinstance(v, torch.Tensor) else v for k, v in rep_cpu.items()}
            with torch.inference_mode():
                gen_out = model.generate(
                    **gen_inp,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=0.95,
                    repetition_penalty=1.08,
                    eos_token_id=eos_ids,
                )
            comp_ids_cpu = gen_out[:, uniq_plen:].cpu()
            del gen_out, gen_inp, rep_cpu

        torch.cuda.empty_cache()

        total_b = c_cnt * g
        rewards = []
        stats_list = []
        greedy_stats = []
        for i in range(total_b):
            txt = processor.decode(comp_ids_cpu[i], skip_special_tokens=True)
            rew, st = compute_mcar_reward(txt, all_metas_flat[i])
            rewards.append(rew)
            stats_list.append(st)
            if args.greedy_anchor and (i % g == 0):
                greedy_stats.append(st)

        rew_mat = np.array(rewards, dtype=np.float32).reshape(c_cnt, g)
        hist_rew.append(float(rew_mat.mean()))
        hist_wer.append(float(np.mean([s["cp_wer"] for s in stats_list])))
        hist_der.append(float(np.mean([s["der"] for s in stats_list])))
        hist_cnt.append(float(np.mean([s["count_exact"] for s in stats_list])))
        hist_burst.append(float(np.mean([s["max_burst"] for s in stats_list])))
        if greedy_stats:
            hist_g_wer.append(float(np.mean([s["cp_wer"] for s in greedy_stats])))
            hist_g_der.append(float(np.mean([s["der"] for s in greedy_stats])))

        adv_mat = np.zeros_like(rew_mat)
        active_groups = 0
        for ci in range(c_cnt):
            std = float(rew_mat[ci].std())
            if std >= 1e-3:
                # Dr.GRPO: unnormalized mean-centered group advantage (no length/difficulty std bias)
                adv_mat[ci] = rew_mat[ci] - rew_mat[ci].mean()
                active_groups += 1

        if active_groups == 0 or comp_ids_cpu.shape[1] == 0:
            scheduler.step()
            if step % 5 == 0:
                sys.stdout.write(
                    f"[step {step}/{args.steps}] skipped(zero-var) rew={np.mean(hist_rew[-5:]):.3f} "
                    f"cpWER={np.mean(hist_wer[-5:])*100:.1f}% DER={np.mean(hist_der[-5:])*100:.1f}%\n"
                )
                sys.stdout.flush()
            continue

        comp_mask_cpu = torch.ones_like(comp_ids_cpu, dtype=torch.float32)
        for i in range(total_b):
            seen_eos = False
            for t in range(comp_ids_cpu.shape[1]):
                tok = int(comp_ids_cpu[i, t].item())
                if seen_eos or tok == pad_id:
                    comp_mask_cpu[i, t] = 0.0
                if tok in eos_ids:
                    seen_eos = True

        # Reuse already-extracted audio features via repeat_interleave (zero extra CPU preprocessing!)
        prompt_cpu = _repeat_batch(uniq_prompt_cpu, g)
        prompt_len = uniq_plen
        full_ids_cpu = torch.cat([prompt_cpu["input_ids"], comp_ids_cpu], dim=1)
        full_attn_cpu = torch.cat([prompt_cpu["attention_mask"], comp_mask_cpu.long()], dim=1)
        full_cpu = dict(prompt_cpu)
        full_cpu["input_ids"] = full_ids_cpu
        full_cpu["attention_mask"] = full_attn_cpu
        adv_flat_cpu = torch.tensor(adv_mat.reshape(-1), dtype=torch.float32)

        model.config.use_cache = False
        mb = max(1, min(args.micro_batch_size, total_b))
        norm_len = float(max(64, args.max_new_tokens))

        # Precompute reference & old-policy logprobs ONCE in fast inference_mode (enables multi-epoch clipped PPO!)
        ref_lps_cpu = []
        old_lps_cpu = []
        ref_mb = min(total_b, 4)
        model.eval()
        for start in range(0, total_b, ref_mb):
            end = min(total_b, start + ref_mb)
            sub_inputs = {
                k: (v[start:end].to("cuda", non_blocking=True) if isinstance(v, torch.Tensor) and v.shape[0] == total_b else (v.to("cuda") if isinstance(v, torch.Tensor) else v))
                for k, v in full_cpu.items()
            }
            sub_comp = comp_ids_cpu[start:end].to("cuda", non_blocking=True)
            with torch.inference_mode():
                with model.disable_adapter():
                    ref_lps_cpu.append(per_token_logprobs(model, sub_inputs, prompt_len, sub_comp).cpu())
                old_lps_cpu.append(per_token_logprobs(model, sub_inputs, prompt_len, sub_comp).cpu())
            del sub_inputs, sub_comp
        ref_lp_all_cpu = torch.cat(ref_lps_cpu, dim=0)
        old_lp_all_cpu = torch.cat(old_lps_cpu, dim=0)
        del ref_lps_cpu, old_lps_cpu

        if args.grad_ckpt:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        total_loss_val = 0.0
        total_kl_val = 0.0
        grad_norm = 0.0
        n_ppo_ep = max(1, args.ppo_epochs)
        for _ppo_ep in range(n_ppo_ep):
            optim.zero_grad(set_to_none=True)
            ep_loss = 0.0
            ep_kl = 0.0
            for start in range(0, total_b, mb):
                end = min(total_b, start + mb)
                sub_inputs = {
                    k: (v[start:end].to("cuda", non_blocking=True) if isinstance(v, torch.Tensor) and v.shape[0] == total_b else (v.to("cuda") if isinstance(v, torch.Tensor) else v))
                    for k, v in full_cpu.items()
                }
                sub_comp = comp_ids_cpu[start:end].to("cuda", non_blocking=True)
                sub_mask = comp_mask_cpu[start:end].to("cuda", non_blocking=True)
                sub_adv = adv_flat_cpu[start:end].to("cuda", non_blocking=True).unsqueeze(1)
                ref_lp = ref_lp_all_cpu[start:end].to("cuda", non_blocking=True)
                old_lp = old_lp_all_cpu[start:end].to("cuda", non_blocking=True)

                model.train()
                pol_lp = per_token_logprobs(model, sub_inputs, prompt_len, sub_comp)

                ratio = torch.exp((pol_lp - old_lp).clamp(-10.0, 10.0))
                clipped_ratio = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps)
                pg_obj = torch.minimum(ratio * sub_adv, clipped_ratio * sub_adv)

                log_ratio = (ref_lp - pol_lp).clamp(-10.0, 10.0)
                kl = torch.exp(log_ratio) - log_ratio - 1.0
                token_loss = -pg_obj + args.kl_beta * kl
                weight_scale = float(end - start) / float(total_b)
                mb_loss = ((token_loss * sub_mask).sum(dim=1) / norm_len).mean() * weight_scale
                mb_loss.backward()

                ep_loss += float(mb_loss.item())
                ep_kl += float((kl * sub_mask).sum().item() / sub_mask.sum().clamp(min=1.0).item()) * weight_scale
                del sub_inputs, sub_comp, sub_mask, sub_adv, ref_lp, pol_lp, old_lp, ratio, clipped_ratio, pg_obj, log_ratio, kl, token_loss, mb_loss

            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0))
            optim.step()
            total_loss_val = ep_loss
            total_kl_val = ep_kl

        scheduler.step()
        cur_lr = float(scheduler.get_last_lr()[0])

        del full_cpu, prompt_cpu, uniq_prompt_cpu, full_ids_cpu, full_attn_cpu, comp_ids_cpu, comp_mask_cpu, ref_lp_all_cpu, old_lp_all_cpu
        torch.cuda.empty_cache()

        peak_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
        rec = {
            "step": step,
            "clips_seen": step * c_cnt,
            "lr": round(cur_lr, 8),
            "grad_norm": round(grad_norm, 4),
            "reward_mean": round(float(rew_mat.mean()), 4),
            "reward_max": round(float(rew_mat.max()), 4),
            "cp_wer": round(float(np.mean([s["cp_wer"] for s in stats_list])), 4),
            "tcp_wer": round(float(np.mean([s["tcp_wer"] for s in stats_list])), 4),
            "der": round(float(np.mean([s["der"] for s in stats_list])), 4),
            "greedy_cp_wer": round(float(np.mean([s["cp_wer"] for s in greedy_stats])), 4) if greedy_stats else None,
            "greedy_der": round(float(np.mean([s["der"] for s in greedy_stats])), 4) if greedy_stats else None,
            "count_exact": round(float(np.mean([s["count_exact"] for s in stats_list])), 4),
            "max_burst": round(float(np.mean([s["max_burst"] for s in stats_list])), 2),
            "kl": round(total_kl_val, 5),
            "loss": round(total_loss_val, 4),
            "peak_vram_gb": round(peak_gb, 2),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")

        if step % 5 == 0 or step <= 3 or step == start_step:
            g_str = (
                f" gWER={np.mean(hist_g_wer[-5:])*100:.1f}% gDER={np.mean(hist_g_der[-5:])*100:.1f}%"
                if hist_g_wer
                else ""
            )
            sys.stdout.write(
                f"[step {step}/{args.steps} ({step*c_cnt} clips)] rew={np.mean(hist_rew[-5:]):.3f} "
                f"cpWER={np.mean(hist_wer[-5:])*100:.1f}% DER={np.mean(hist_der[-5:])*100:.1f}%{g_str} "
                f"cnt={np.mean(hist_cnt[-5:])*100:.1f}% burst={np.mean(hist_burst[-5:]):.1f} "
                f"kl={rec['kl']:.4f} lr={cur_lr:.2e} vram={peak_gb:.1f}GB ({rec['elapsed_sec']}s)\n"
            )
            sys.stdout.flush()

        # Rolling best-checkpoint tracker (after warmup)
        if step >= max(15, args.warmup_steps) and len(hist_rew) >= 10:
            rolling_rew = float(np.mean(hist_rew[-10:]))
            if rolling_rew > best_rolling_rew:
                best_rolling_rew = rolling_rew
                best_dir = args.out_dir / "best_adapter"
                model.save_pretrained(best_dir)
                (best_dir / "best_meta.json").write_text(
                    json.dumps({"step": step, "rolling_rew_10": round(best_rolling_rew, 4)}, indent=2),
                    encoding="utf-8",
                )

        if step % args.save_every == 0 or step == args.steps:
            ckpt = args.out_dir / f"step-{step}"
            model.save_pretrained(ckpt)
            torch.save(
                {
                    "step": step,
                    "cursor": cursor,
                    "best_rolling_rew": best_rolling_rew,
                    "optimizer": optim.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "hist_rew": hist_rew[-50:],
                    "hist_wer": hist_wer[-50:],
                    "hist_der": hist_der[-50:],
                    "hist_cnt": hist_cnt[-50:],
                    "hist_burst": hist_burst[-50:],
                    "hist_g_wer": hist_g_wer[-50:],
                    "hist_g_der": hist_g_der[-50:],
                    "py_rng": random.getstate(),
                    "np_rng": np.random.get_state(),
                    "torch_rng": torch.get_rng_state(),
                },
                ckpt / "resume_state.pt",
            )
            # Prune old step-* dirs (keep latest 2 to bound volume disk usage)
            all_steps = sorted(
                [p for p in args.out_dir.glob("step-*") if p.is_dir()],
                key=lambda p: int(p.name.split("-")[-1]),
            )
            for old_ckpt in all_steps[:-2]:
                shutil.rmtree(old_ckpt, ignore_errors=True)
            sys.stdout.write(f"CHECKPOINT_SAVED step={step} dir={ckpt}\n")
            sys.stdout.flush()
            _sync_to_hub(hub_api, args.hub_sync_repo, args.hub_sync_subdir, ckpt, log_path)
            gc.collect()
            torch.cuda.empty_cache()

    merged_dir = args.out_dir / "merged_final"
    merged = model.merge_and_unload()
    merged.save_pretrained(merged_dir)
    processor.save_pretrained(merged_dir)
    sys.stdout.write(f"RLVR_COMPLETE_OK saved={merged_dir}\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
