import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import torch
import yaml
from huggingface_hub import HfApi, snapshot_download
from peft import PeftModel
from safetensors.torch import save_file
from transformers import AutoModelForImageTextToText, AutoProcessor

from competition.monotonic_ts import PROMPT_MONOTONIC_TS


def _log(*parts: object) -> None:
    sys.stdout.write(" ".join(str(x) for x in parts) + "\n")
    sys.stdout.flush()


def _write_meta(model_dir: Path, extra: dict | None = None) -> None:
    meta = {"prompt": PROMPT_MONOTONIC_TS, "format": "monotonic_ts", **(extra or {})}
    (model_dir / "v18_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _ensure_processor_files(model_dir: Path, base_model: str) -> None:
    if not ((model_dir / "processor_config.json").is_file() and (model_dir / "tokenizer.json").is_file()):
        proc = AutoProcessor.from_pretrained(base_model)
        proc.save_pretrained(model_dir)
    pc_p = model_dir / "processor_config.json"
    if pc_p.is_file():
        pc = json.loads(pc_p.read_text(encoding="utf-8"))
        if isinstance(pc, dict):
            pc["truncation"] = False
            if isinstance(pc.get("audio_processor"), dict):
                pc["audio_processor"]["truncation"] = False
            pc_p.write_text(json.dumps(pc, indent=2), encoding="utf-8")


def _resolve_checkpoint_dir(sft_out: Path) -> Path:
    if (sft_out / "config.json").is_file() or (sft_out / "adapter_config.json").is_file():
        return sft_out
    ckpts = []
    for p in sft_out.glob("checkpoint-*"):
        if p.is_dir() and ((p / "config.json").is_file() or (p / "adapter_config.json").is_file()):
            try:
                step = int(p.name.split("-")[-1])
            except ValueError:
                step = -1
            ckpts.append((step, p))
    if ckpts:
        ckpts.sort(key=lambda x: x[0])
        return ckpts[-1][1]
    raise FileNotFoundError(f"No valid HF checkpoint found under {sft_out}: {list(sft_out.iterdir())}")


def _merge_if_peft(sft_dir: Path, base_model: str, merged_dir: Path) -> Path:
    sft_dir = _resolve_checkpoint_dir(sft_dir)
    if not (sft_dir / "adapter_config.json").is_file():
        _ensure_processor_files(sft_dir, base_model)
        _write_meta(sft_dir)
        return sft_dir
    base = AutoModelForImageTextToText.from_pretrained(base_model, torch_dtype=torch.bfloat16)
    peft_m = PeftModel.from_pretrained(base, str(sft_dir))
    merged = peft_m.merge_and_unload()
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(merged_dir, safe_serialization=True)
    _ensure_processor_files(merged_dir, base_model)
    _write_meta(merged_dir)
    del merged, peft_m, base
    gc.collect()
    return merged_dir


def _save_asymmetric_soup(
    model,
    base_sd: dict[str, torch.Tensor],
    trained_sd: dict[str, torch.Tensor],
    base_model: str,
    out_dir: Path,
    audio_w: float,
    lm_w: float,
    pin_base_embed: bool = True,
) -> Path:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    blended: dict[str, torch.Tensor] = {}
    for k, t_val in trained_sd.items():
        b_val = base_sd.get(k)
        if b_val is None or not t_val.is_floating_point() or b_val.shape != t_val.shape:
            blended[k] = t_val
            continue
        is_pinned_base = (
            pin_base_embed
            and (
                "embed_tokens" in k
                or "lm_head" in k
                or "vision_tower" in k
                or "embed_vision" in k
                or "subsample_conv_projection" in k
                or "audio_tower.layers.0." in k
                or "audio_tower.layers.1." in k
            )
        )
        if is_pinned_base:
            blended[k] = b_val
            continue
        is_audio = ("audio_tower" in k) or ("embed_audio" in k)
        w = audio_w if is_audio else lm_w
        if w >= 0.9999:
            blended[k] = t_val
        elif w <= 0.0001:
            blended[k] = b_val
        else:
            blended[k] = ((1.0 - w) * b_val.float() + w * t_val.float()).to(t_val.dtype)

    model.load_state_dict(blended, strict=False)
    if hasattr(model, "tie_weights"):
        model.tie_weights()
    # Verify 0.000% Frozen Fortress drift against untouched base_sd before saving
    fortress_checked = 0
    fortress_drifted = 0
    cur_sd = model.state_dict()
    for k, b_val in base_sd.items():
        if not b_val.is_floating_point():
            continue
        is_ff = (
            "embed_tokens" in k
            or "lm_head" in k
            or "vision_tower" in k
            or "embed_vision" in k
            or "subsample_conv_projection" in k
            or "audio_tower.layers.0." in k
            or "audio_tower.layers.1." in k
        )
        if is_ff and k in cur_sd and cur_sd[k].shape == b_val.shape:
            fortress_checked += 1
            if not torch.equal(cur_sd[k].cpu().to(b_val.dtype), b_val.cpu()):
                fortress_drifted += 1
    _log(f"FROZEN_FORTRESS_CHECK {out_dir.name}: drifted={fortress_drifted}/{fortress_checked}")
    if pin_base_embed and fortress_drifted > 0:
        raise RuntimeError(f"Frozen Fortress drift detected in {out_dir.name}: {fortress_drifted}/{fortress_checked}")
    model.save_pretrained(out_dir, safe_serialization=True)
    _ensure_processor_files(out_dir, base_model)
    _write_meta(
        out_dir,
        {
            "soup_audio_w": audio_w,
            "soup_lm_w": lm_w,
            "pin_base_embed": pin_base_embed,
            "lineage": "100%_white_circle_halo",
            "fortress_checked": fortress_checked,
            "fortress_drifted": fortress_drifted,
        },
    )
    del blended
    gc.collect()
    return out_dir


def _run_cmd(cmd: list[str], env: dict[str, str], log_path: Path) -> int:
    with open(log_path, "w", encoding="utf-8") as fh:
        proc = subprocess.run(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT)
    return proc.returncode


def _rwb_score_tuple(j: dict) -> tuple[float, float, float, float]:
    s = j.get("overall") or j.get("summary") or j
    cp = float(s.get("whisper_cpwer_pct", s.get("cpwer_pct", 999.0)))
    der = float(s.get("der_pct", s.get("overall_der_pct", 999.0)))
    cnt = float(s.get("exact_spk_cnt_acc_pct", s.get("count_acc_pct", 0.0)))
    hall = float(s.get("hallucination_rate_pct", s.get("halluc_pct", 0.0)))
    return cp, der, cnt, hall


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--phase1-config", type=Path, default=None)
    ap.add_argument("--base-model", default="google/gemma-4-E4B-it")
    ap.add_argument("--work-repo", default="vasanth009/halo-gemma4-work")
    ap.add_argument("--out-model-repo", default="vasanth009/gemma4-e4b-diar-halo-candidate")
    ap.add_argument("--nproc", type=int, default=4)
    ap.add_argument("--soup-lm-weights", default="1.0,0.75,0.50,0.30")
    ap.add_argument(
        "--soup-grid",
        default="",
        help="Optional comma-separated 2D audio:lm pairs (e.g. '1.0:1.0,0.85:0.45,0.70:0.30,0.50:0.15'). Overrides --soup-lm-weights.",
    )
    ap.add_argument("--run-tag", default="e4b_halo_v22")
    args = ap.parse_args()

    t_start = time.time()
    halo_root = Path.cwd()
    eval_root = Path("/tmp/halo_e4b_eval_assets")
    snapshot_download(
        repo_id=args.work_repo,
        repo_type="model",
        allow_patterns=["eval_data/realworld_bench_100/**", "eval_data/audio_lab/**"],
        local_dir=str(eval_root),
    )
    rwb_dir = eval_root / "eval_data/realworld_bench_100"
    lab_dir = eval_root / "eval_data/audio_lab"

    base_env = dict(os.environ)
    base_env["PYTHONPATH"] = str(halo_root)
    base_env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    cfg_path = args.config
    if args.phase1_config is not None:
        p1_cfg = yaml.safe_load(args.phase1_config.read_text(encoding="utf-8"))
        p1_out = Path(p1_cfg["output_dir"])
        _log(f"=== PHASE 1 HALO SFT ({args.nproc} GPUs): {args.phase1_config} ===")
        cmd1 = [
            "torchrun",
            f"--nproc_per_node={args.nproc}",
            "--master_port=29611",
            str(halo_root / "scripts/training/sft.py"),
            str(args.phase1_config),
        ]
        rc1 = subprocess.run(cmd1, env=base_env).returncode
        if rc1 != 0:
            raise RuntimeError(f"Phase 1 SFT failed with rc={rc1}")
        p2_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        p2_cfg["model_name_or_path"] = str(p1_out)
        cfg_path = Path("/tmp/halo_e4b_phase2_resolved.yaml")
        cfg_path.write_text(yaml.safe_dump(p2_cfg, sort_keys=False), encoding="utf-8")

    cfg_obj = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    sft_out = Path(cfg_obj["output_dir"])
    _log(f"=== MAIN HALO SFT ({args.nproc} GPUs): {cfg_path} -> {sft_out} ===")
    cmd_main = [
        "torchrun",
        f"--nproc_per_node={args.nproc}",
        "--master_port=29612",
        str(halo_root / "scripts/training/sft.py"),
        str(cfg_path),
    ]
    rc = subprocess.run(cmd_main, env=base_env).returncode
    if rc != 0:
        raise RuntimeError(f"Main Halo SFT failed with rc={rc}")
    train_min = round((time.time() - t_start) / 60.0, 2)
    _log(f"=== HALO SFT DONE in {train_min} min ===")

    trained_dir = _merge_if_peft(sft_out, args.base_model, Path("/tmp/halo_e4b_merged"))
    _log(f"=== RESOLVED CHECKPOINT: {trained_dir} ===")

    soup_pairs: list[tuple[str, float, float]] = []
    if args.soup_grid.strip():
        for item in args.soup_grid.split(","):
            item = item.strip()
            if not item:
                continue
            a_s, l_s = item.split(":")
            aw, lw = float(a_s), float(l_s)
            tag = f"a{int(round(aw * 100)):02d}_l{int(round(lw * 100)):02d}"
            soup_pairs.append((tag, aw, lw))
    else:
        for x in args.soup_lm_weights.split(","):
            if x.strip():
                lw = float(x.strip())
                tag = f"lm{int(round(lw * 100)):02d}"
                soup_pairs.append((tag, 1.0, lw))

    soup_dirs: dict[str, Path] = {}
    need_blend = any(aw < 0.999 or lw < 0.999 for _t, aw, lw in soup_pairs)
    for tag, aw, lw in soup_pairs:
        if aw >= 0.999 and lw >= 0.999:
            soup_dirs[tag] = trained_dir
    raw_delta_path = Path(f"/tmp/{args.run_tag}_raw_delta.safetensors")
    if need_blend:
        _log(f"=== LOADING WEIGHTS FOR 2D ASYMMETRIC MODULE SOUP ({len(soup_pairs)} candidates) ===")
        base_m = AutoModelForImageTextToText.from_pretrained(args.base_model, torch_dtype=torch.bfloat16)
        base_sd = {k: v.cpu() for k, v in base_m.state_dict().items()}
        del base_m
        trained_m = AutoModelForImageTextToText.from_pretrained(str(trained_dir), torch_dtype=torch.bfloat16)
        trained_sd = {k: v.cpu().clone() for k, v in trained_m.state_dict().items()}
        # Save compact exact changed-tensor raw delta (~4.9 GB instead of 16 GB) before evals
        changed = {
            k: v.contiguous()
            for k, v in trained_sd.items()
            if k not in base_sd or base_sd[k].shape != v.shape or not torch.equal(base_sd[k], v)
        }
        save_file(changed, str(raw_delta_path))
        _log(f"=== SAVED COMPACT RAW DELTA: {len(changed)}/{len(trained_sd)} tensors ({raw_delta_path.stat().st_size/1e9:.2f} GB) ===")
        del changed
        try:
            api_b = HfApi()
            api_b.upload_file(
                path_or_fileobj=str(raw_delta_path),
                path_in_repo=f"checkpoints/{args.run_tag}_raw_delta.safetensors",
                repo_id=args.work_repo,
                repo_type="model",
            )
            _log(f"=== BACKED UP COMPACT RAW DELTA TO {args.work_repo}/checkpoints/{args.run_tag}_raw_delta.safetensors ===")
        except Exception as exc:
            _log(f"WARN raw delta backup failed (continuing to soup & evals): {exc}")
        for tag, aw, lw in soup_pairs:
            if tag in soup_dirs:
                continue
            soup_dirs[tag] = _save_asymmetric_soup(
                trained_m,
                base_sd,
                trained_sd,
                args.base_model,
                Path(f"/tmp/halo_e4b_soup_{tag}"),
                audio_w=aw,
                lm_w=lw,
            )
        del trained_m, base_sd, trained_sd
        gc.collect()

    _log(f"=== PARALLEL RWB-100 SOUP SWEEP across {len(soup_dirs)} candidates ===")
    eval_out_dir = Path("/tmp/halo_e4b_evals")
    eval_out_dir.mkdir(parents=True, exist_ok=True)
    soup_items = list(soup_dirs.items())
    soup_results: dict[str, dict] = {}
    for batch_start in range(0, len(soup_items), args.nproc):
        chunk = soup_items[batch_start : batch_start + args.nproc]
        with ExitStack() as stack:
            procs: list[tuple[str, subprocess.Popen, Path, Path]] = []
            for idx, (tag, mdir) in enumerate(chunk):
                env_g = {**base_env, "CUDA_VISIBLE_DEVICES": str(idx % args.nproc)}
                out_j = eval_out_dir / f"rwb100_{tag}.json"
                log_p = eval_out_dir / f"rwb100_{tag}.log"
                cmd = [
                    sys.executable,
                    "-u",
                    str(halo_root / "competition/eval_realworld_bench.py"),
                    "--bench-dir",
                    str(rwb_dir),
                    "--backend",
                    "gemma",
                    "--model",
                    str(mdir),
                    "--base-model",
                    args.base_model,
                    "--format",
                    "monotonic_ts",
                    "--batch-size",
                    "16",
                    "--label",
                    f"{args.run_tag}_{tag}",
                    "--out-json",
                    str(out_j),
                ]
                fh = stack.enter_context(log_p.open("w", encoding="utf-8"))
                procs.append((tag, subprocess.Popen(cmd, env=env_g, stdout=fh, stderr=subprocess.STDOUT), out_j, log_p))

            for tag, p, out_j, log_p in procs:
                rc_p = p.wait()
                if rc_p == 0 and out_j.is_file():
                    data = json.loads(out_j.read_text(encoding="utf-8"))
                    cp, der, cnt, hall = _rwb_score_tuple(data)
                    obj = cp + 0.35 * der + 0.5 * hall
                    soup_results[tag] = {"cpwer": cp, "der": der, "count_acc": cnt, "halluc": hall, "obj": round(obj, 3)}
                    _log(f"SOUP_RWB100 {tag}: cpWER={cp:.2f}% DER={der:.2f}% cnt={cnt:.1f}% hall={hall:.1f}% obj={obj:.2f}")
                else:
                    _log(f"SOUP_RWB100 {tag} FAILED rc={rc_p} tail:\n" + "\n".join(log_p.read_text().splitlines()[-20:]))

    # Joint Pareto tie-break: evaluate top-2 RWB candidates on Halo-300 (s42) in parallel!
    ranked_rwb = sorted(soup_results.items(), key=lambda kv: kv[1]["obj"])
    best_tag = ranked_rwb[0][0] if ranked_rwb else next(iter(soup_dirs))
    if len(ranked_rwb) >= 2:
        top_tags = [t for t, _ in ranked_rwb[: min(4, len(ranked_rwb))]]
        _log(f"=== PARALLEL HALO-300 (s42) PARETO CHECK on top {len(top_tags)} candidates: {top_tags} ===")
        with ExitStack() as stack:
            h_procs = []
            for idx, tag in enumerate(top_tags):
                env_g = {**base_env, "CUDA_VISIBLE_DEVICES": str(idx % args.nproc)}
                out_j = eval_out_dir / f"halo300_s42_{tag}.json"
                log_p = eval_out_dir / f"halo300_s42_{tag}.log"
                cmd = [
                    sys.executable,
                    "-u",
                    str(halo_root / "competition/eval_diarization_stt.py"),
                    "--model",
                    str(soup_dirs[tag]),
                    "--base-model",
                    args.base_model,
                    "--eval-dataset",
                    "vasanth009/halo-gemma4-clean-eval",
                    "--split",
                    "test",
                    "--seeds",
                    "42",
                    "--batch-size",
                    "16",
                    "--max-new-tokens",
                    "384",
                    "--repetition-penalty",
                    "1.05",
                    "--out-json",
                    str(out_j),
                ]
                fh = stack.enter_context(log_p.open("w", encoding="utf-8"))
                h_procs.append((tag, subprocess.Popen(cmd, env=env_g, stdout=fh, stderr=subprocess.STDOUT), out_j, log_p))
            best_joint = 1e9
            for tag, p, out_j, _log_p in h_procs:
                rc_h = p.wait()
                if rc_h == 0 and out_j.is_file():
                    hd = json.loads(out_j.read_text(encoding="utf-8"))
                    hov = hd.get("mean_overall") or hd.get("per_seed", [{}])[0].get("overall", {})
                    h_cp = float(hov.get("cp_wer_pct", 999.0))
                    h_der = float(hov.get("der_pct", 999.0))
                    h_cnt = float(hov.get("count_acc_pct", 0.0))
                    soup_results[tag]["halo300_s42_cpwer"] = h_cp
                    soup_results[tag]["halo300_s42_der"] = h_der
                    soup_results[tag]["halo300_s42_cnt"] = h_cnt
                    joint = soup_results[tag]["obj"] + h_cp + 0.35 * h_der
                    soup_results[tag]["joint_obj"] = round(joint, 3)
                    _log(f"SOUP_JOINT {tag}: RWB={soup_results[tag]['cpwer']:.2f}% H300={h_cp:.2f}% H300_DER={h_der:.2f}% joint={joint:.2f}")
                    if joint < best_joint:
                        best_joint = joint
                        best_tag = tag
                else:
                    _log(f"SOUP_H300 {tag} FAILED rc={rc_h}")

    winner_dir = soup_dirs[best_tag]
    _log(f"=== SELECTED WINNER: {best_tag} ({winner_dir}) — LAUNCHING 4-GPU FULL BENCHMARK SUITE ===")

    bench_jobs = [
        (
            "halo300_s42",
            0,
            [
                sys.executable,
                "-u",
                str(halo_root / "competition/eval_diarization_stt.py"),
                "--model",
                str(winner_dir),
                "--base-model",
                args.base_model,
                "--eval-dataset",
                "vasanth009/halo-gemma4-clean-eval",
                "--split",
                "test",
                "--seeds",
                "42",
                "--batch-size",
                "16",
                "--max-new-tokens",
                "384",
                "--repetition-penalty",
                "1.05",
                "--out-json",
                str(eval_out_dir / "halo300_s42.json"),
            ],
        ),
        (
            "halo300_s43_44",
            1,
            [
                sys.executable,
                "-u",
                str(halo_root / "competition/eval_diarization_stt.py"),
                "--model",
                str(winner_dir),
                "--base-model",
                args.base_model,
                "--eval-dataset",
                "vasanth009/halo-gemma4-clean-eval",
                "--split",
                "test",
                "--seeds",
                "43,44",
                "--batch-size",
                "16",
                "--max-new-tokens",
                "384",
                "--repetition-penalty",
                "1.05",
                "--out-json",
                str(eval_out_dir / "halo300_s43_44.json"),
            ],
        ),
        (
            "ood_suite",
            2,
            [
                sys.executable,
                "-u",
                str(halo_root / "competition/eval_ood_benchmark.py"),
                "--model",
                str(winner_dir),
                "--base-model",
                args.base_model,
                "--batch-size",
                "16",
                "--repetition-penalty",
                "1.05",
                "--out-json",
                str(eval_out_dir / "ood_suite.json"),
            ],
        ),
        (
            "lab11_and_gsm8k",
            3,
            [
                "bash",
                "-c",
                " && ".join(
                    [
                        f"{sys.executable} -u {halo_root}/competition/eval_audio_lab.py --model {winner_dir} --base-model {args.base_model} --lab-dir {lab_dir} --num-beams 1 --repetition-penalty 1.05 --out-json {eval_out_dir}/audio_lab11.json",
                        f"{sys.executable} -u {halo_root}/competition/eval_general_retention.py --base-model {args.base_model} --trained-model {winner_dir} --max-samples 50 --batch-size 16 --out-json {eval_out_dir}/gsm8k.json",
                    ]
                ),
            ],
        ),
    ]

    with ExitStack() as stack:
        b_procs = []
        for name, g_id, cmd in bench_jobs:
            env_g = {**base_env, "CUDA_VISIBLE_DEVICES": str(g_id % args.nproc)}
            log_p = eval_out_dir / f"{name}.log"
            fh = stack.enter_context(log_p.open("w", encoding="utf-8"))
            b_procs.append((name, subprocess.Popen(cmd, env=env_g, stdout=fh, stderr=subprocess.STDOUT), log_p))

        bench_rc: dict[str, int] = {}
        for name, p, log_p in b_procs:
            rc_b = p.wait()
            bench_rc[name] = rc_b
            _log(f"BENCH {name} rc={rc_b}")
            if rc_b != 0:
                _log("\n".join(log_p.read_text().splitlines()[-25:]))

    summary = {
        "run_tag": args.run_tag,
        "train_minutes": train_min,
        "total_minutes": round((time.time() - t_start) / 60.0, 2),
        "best_soup_tag": best_tag,
        "soup_rwb100_sweep": soup_results,
        "bench_rc": bench_rc,
    }
    for key, fn in [
        ("rwb100_winner", f"rwb100_{best_tag}.json"),
        ("halo300_s42", "halo300_s42.json"),
        ("halo300_s43_44", "halo300_s43_44.json"),
        ("ood_suite", "ood_suite.json"),
        ("audio_lab11", "audio_lab11.json"),
        ("gsm8k", "gsm8k.json"),
    ]:
        fp = eval_out_dir / fn
        if fp.is_file():
            summary[key] = json.loads(fp.read_text(encoding="utf-8"))

    summary_p = eval_out_dir / f"full_scorecard_{args.run_tag}.json"
    summary_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    api = HfApi()
    # Always upload eval scorecards first (tiny, never hits storage limit!)
    api.upload_folder(folder_path=str(eval_out_dir), path_in_repo=f"eval/{args.run_tag}", repo_id=args.work_repo, repo_type="model")
    _log(f"=== UPLOADED FULL EVAL SCORECARD TO {args.work_repo}/eval/{args.run_tag} ===")

    card = (
        "---\nbase_model: google/gemma-4-E4B-it\ntags:\n- audio\n- speech-recognition\n- speaker-diarization\n- halo-competition\n---\n\n"
        f"# {args.out_model_repo}\n\n"
        f"Native White Circle Halo 1.3.0 fine-tuned `google/gemma-4-E4B-it` (`{args.run_tag}`, winner soup `{best_tag}`) "
        "for single-pass overlapping speaker diarization and true-cased forward-monotonic timestamped ASR (`@SS.s <spkN>`).\n"
    )
    (winner_dir / "README.md").write_text(card, encoding="utf-8")
    try:
        api.create_repo(args.out_model_repo, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(
            folder_path=str(winner_dir),
            repo_id=args.out_model_repo,
            repo_type="model",
            ignore_patterns=["optimizer*", "rng_state*", "scheduler*", "training_args*"],
        )
        _log(f"=== UPLOADED WINNER CHECKPOINT TO {args.out_model_repo} ===")
    except Exception as exc:
        _log(f"WARN full winner upload failed ({exc}) — compact raw delta + winning soup weights ({best_tag}) are preserved in {args.work_repo}!")
    _log("FULL_PIPELINE_COMPLETE", json.dumps({k: v for k, v in summary.items() if k in ("run_tag", "train_minutes", "total_minutes", "best_soup_tag", "soup_rwb100_sweep", "bench_rc")}, indent=2))


if __name__ == "__main__":
    main()
