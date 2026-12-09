"""Modal H100 runner for Halo 1.3.0 native-audio SFT, MCAR v4 Dr.GRPO RLVR, and 3-seed evaluation.

Mounts the local Halo repository's native-audio pipeline (``halo/``) and competition suite (``competition/``) onto the
official Hopper Halo 1.3.0 container image, with persistent Modal Volume v2 checkpointing and evaluation storage.

Examples:
    modal run competition/modal_halo_runner.py::run_sft \\
        --config-path competition/configs/gemma4-e2b-diar-v6-tone-fft.yaml \\
        --model-name-or-path google/gemma-4-E2B-it

    modal run competition/modal_halo_runner.py::run_rlvr \\
        --sft-adapter /mnt/halo/checkpoints/gemma4-e2b-diar-sft \\
        --train-parquet-dir vasanth009/halo-gemma4-v6-tone-train

    modal run competition/modal_halo_runner.py::run_eval \\
        --model /mnt/halo/checkpoints/gemma4-e2b-diar-rlvr/merged_final

    modal run competition/modal_halo_runner.py --stage pipeline
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
REMOTE_WORKSPACE = Path("/workspace")
VOLUME_MOUNT = Path("/mnt/halo")
HALO_HOPPER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
APP_NAME = os.environ.get("MODAL_HALO_APP", "halo-gemma4-audio-diar-h100")
VOLUME_NAME = os.environ.get("MODAL_HALO_VOLUME", "halo-gemma4-audio-runs")
HF_SECRET_NAME = os.environ.get("MODAL_HF_SECRET", "huggingface-secret")
GPU_TYPE = "H100"

DEFAULT_BASE_MODEL = "google/gemma-4-E2B-it"
DEFAULT_SFT_CONFIG = "competition/configs/gemma4-e2b-diar-v6-tone-fft.yaml"
DEFAULT_TRAIN_DATASET = "vasanth009/halo-gemma4-v6-tone-train"
DEFAULT_EVAL_DATASET = "vasanth009/halo-gemma4-clean-eval"


def _resolve_hf_secrets() -> list[modal.Secret]:
    """Attach the named Modal Hugging Face secret, or an optional local HF_TOKEN env override."""
    local_token = os.environ.get("HF_TOKEN")
    if local_token:
        return [modal.Secret.from_dict({"HF_TOKEN": local_token})]
    if os.environ.get("MODAL_NO_HF_SECRET") == "1":
        return []
    return [modal.Secret.from_name(HF_SECRET_NAME)]


app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
secrets = _resolve_hf_secrets()

image = (
    modal.Image.from_registry(HALO_HOPPER_IMAGE)
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": str(REMOTE_WORKSPACE),
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": str(VOLUME_MOUNT / "hf"),
            "HF_DATASETS_CACHE": str(VOLUME_MOUNT / "hf" / "datasets"),
            "TMPDIR": str(VOLUME_MOUNT / "tmp"),
            "HALO_DATA_ROOT": str(VOLUME_MOUNT),
            "PYTHONUNBUFFERED": "1",
        }
    )
    .add_local_dir(
        str(REPO_ROOT / "halo"),
        remote_path=str(REMOTE_WORKSPACE / "halo"),
        ignore=["**/__pycache__", "*.pyc"],
    )
    .add_local_dir(
        str(REPO_ROOT / "competition"),
        remote_path=str(REMOTE_WORKSPACE / "competition"),
        ignore=["**/__pycache__", "*.pyc"],
    )
)


def _prepare_volume_dirs() -> None:
    """Reload the Modal Volume and ensure persistent cache, checkpoint, and eval directories exist."""
    volume.reload()
    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "evals"):
        (VOLUME_MOUNT / subdir).mkdir(parents=True, exist_ok=True)


def _run_checked(cmd: list[str], *, cwd: Path = REMOTE_WORKSPACE) -> float:
    """Stream a subprocess in ``cwd``, raising on non-zero exit and returning wall-clock seconds."""
    sys.stdout.write(f"[modal-halo] $ {' '.join(cmd)}\n")
    sys.stdout.flush()
    t0 = time.monotonic()
    subprocess.run(cmd, cwd=str(cwd), check=True)
    return round(time.monotonic() - t0, 1)


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@app.function(
    image=image,
    gpu=GPU_TYPE,
    volumes={str(VOLUME_MOUNT): volume},
    secrets=secrets,
    timeout=8 * 3600,
)
def run_sft(
    config_path: str = DEFAULT_SFT_CONFIG,
    model_name_or_path: str = DEFAULT_BASE_MODEL,
    run_name: str = "gemma4-e2b-diar-sft",
    per_device_train_batch_size: int = 8,
    gradient_accumulation_steps: int = 2,
    learning_rate: float | None = None,
    num_train_epochs: float | None = None,
    max_steps: int = -1,
    seed: int = 42,
    resume_from_checkpoint: str = "",
    push_to_hub: bool = False,
    hub_model_id: str = "",
) -> dict[str, Any]:
    """Run Halo 1.3.0 native-audio SFT via ``scripts/training/sft.py`` on one Modal H100."""
    _prepare_volume_dirs()
    output_dir = VOLUME_MOUNT / "checkpoints" / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "torchrun",
        "--nproc_per_node=1",
        "scripts/training/sft.py",
        config_path,
        f"--model_name_or_path={model_name_or_path}",
        f"--output_dir={output_dir}",
        f"--per_device_train_batch_size={per_device_train_batch_size}",
        f"--per_device_eval_batch_size={per_device_train_batch_size}",
        f"--gradient_accumulation_steps={gradient_accumulation_steps}",
        f"--seed={seed}",
        "--report_to=none",
    ]
    if learning_rate is not None:
        cmd.append(f"--learning_rate={learning_rate}")
    if num_train_epochs is not None:
        cmd.append(f"--num_train_epochs={num_train_epochs}")
    if max_steps > 0:
        cmd.append(f"--max_steps={max_steps}")
    if resume_from_checkpoint:
        cmd.append(f"--resume_from_checkpoint={resume_from_checkpoint}")
    if push_to_hub and hub_model_id:
        cmd.extend(["--push_to_hub=true", f"--hub_model_id={hub_model_id}"])

    try:
        elapsed_sec = _run_checked(cmd)
    finally:
        volume.commit()

    return {
        "stage": "sft",
        "gpu": GPU_TYPE,
        "config_path": config_path,
        "model_name_or_path": model_name_or_path,
        "output_dir": str(output_dir),
        "elapsed_sec": elapsed_sec,
    }


@app.function(
    image=image,
    gpu=GPU_TYPE,
    volumes={str(VOLUME_MOUNT): volume},
    secrets=secrets,
    timeout=8 * 3600,
)
def run_rlvr(
    sft_adapter: str,
    base_model: str = DEFAULT_BASE_MODEL,
    train_parquet_dir: str = DEFAULT_TRAIN_DATASET,
    run_name: str = "gemma4-e2b-diar-rlvr",
    steps: int = 240,
    clips_per_step: int = 8,
    group_size: int = 6,
    micro_batch_size: int = 8,
    ref_micro_batch_size: int = 16,
    score_workers: int = 8,
    tone_aug_prob: float = 0.35,
    lr: float = 1.5e-5,
    kl_beta: float = 0.035,
    save_every: int = 20,
    resume_from: str = "auto",
    hub_sync_repo: str = "",
    hub_sync_subdir: str = "checkpoints/rlvr_h100",
    seed: int = 42,
) -> dict[str, Any]:
    """Run MCAR v4 Dr.GRPO verifiable-reward RL via ``competition/train_rlvr_diar.py`` on one Modal H100."""
    _prepare_volume_dirs()
    out_dir = VOLUME_MOUNT / "checkpoints" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        "-m",
        "competition.train_rlvr_diar",
        "--base-model",
        base_model,
        "--sft-adapter",
        sft_adapter,
        "--train-parquet-dir",
        train_parquet_dir,
        "--out-dir",
        str(out_dir),
        "--steps",
        str(steps),
        "--clips-per-step",
        str(clips_per_step),
        "--group-size",
        str(group_size),
        "--micro-batch-size",
        str(micro_batch_size),
        "--ref-micro-batch-size",
        str(ref_micro_batch_size),
        "--score-workers",
        str(score_workers),
        "--tone-aug-prob",
        str(tone_aug_prob),
        "--lr",
        str(lr),
        "--kl-beta",
        str(kl_beta),
        "--save-every",
        str(save_every),
        "--resume-from",
        resume_from,
        "--seed",
        str(seed),
    ]
    if hub_sync_repo:
        cmd.extend(["--hub-sync-repo", hub_sync_repo, "--hub-sync-subdir", hub_sync_subdir])

    try:
        elapsed_sec = _run_checked(cmd)
    finally:
        volume.commit()

    merged_dir = out_dir / "merged_final"
    return {
        "stage": "rlvr",
        "gpu": GPU_TYPE,
        "sft_adapter": sft_adapter,
        "out_dir": str(out_dir),
        "merged_dir": str(merged_dir),
        "best_adapter_dir": str(out_dir / "best_adapter"),
        "metrics_jsonl": str(out_dir / "rlvr_metrics.jsonl"),
        "elapsed_sec": elapsed_sec,
    }


@app.function(
    image=image,
    gpu=GPU_TYPE,
    volumes={str(VOLUME_MOUNT): volume},
    secrets=secrets,
    timeout=4 * 3600,
)
def run_eval(
    model: str,
    base_model: str = DEFAULT_BASE_MODEL,
    eval_dataset: str = DEFAULT_EVAL_DATASET,
    eval_name: str = "official-3seed-eval",
    seeds: str = "42,43,44",
    tone_seed: int = 777,
    batch_size: int = 16,
    max_samples: int = 0,
    gsm8k_samples: int = 50,
    gsm8k_batch_size: int = 8,
    compare_base: bool = True,
    run_diar: bool = True,
    run_tone: bool = True,
    run_gsm8k: bool = True,
) -> dict[str, Any]:
    """Run the 3-seed diarization/STT, counterfactual tone-invariance, and GSM8K retention suite on one Modal H100."""
    _prepare_volume_dirs()
    eval_dir = VOLUME_MOUNT / "evals" / eval_name
    eval_dir.mkdir(parents=True, exist_ok=True)

    diar_json = eval_dir / "diarization_stt_3seed.json"
    tone_json = eval_dir / "tone_invariance.json"
    gsm8k_json = eval_dir / "general_retention_gsm8k.json"
    combined_json = eval_dir / "combined_eval_summary.json"
    timings: dict[str, float] = {}

    try:
        if run_diar:
            diar_cmd = [
                sys.executable,
                "-m",
                "competition.eval_diarization_stt",
                "--base-model",
                base_model,
                "--eval-dataset",
                eval_dataset,
                "--seeds",
                seeds,
                "--batch-size",
                str(batch_size),
                "--max-samples",
                str(max_samples),
                "--out-json",
                str(diar_json),
            ]
            if compare_base and model != base_model:
                diar_cmd.extend(["--model", base_model, "--trained-model", model])
            else:
                diar_cmd.extend(["--model", model])
            timings["diarization_stt_sec"] = _run_checked(diar_cmd)

        if run_tone:
            tone_cmd = [
                sys.executable,
                "-m",
                "competition.eval_tone_invariance",
                "--model",
                model,
                "--base-model",
                base_model,
                "--eval-dataset",
                eval_dataset,
                "--seed",
                str(tone_seed),
                "--batch-size",
                str(batch_size),
                "--max-samples",
                str(max_samples),
                "--out-json",
                str(tone_json),
            ]
            timings["tone_invariance_sec"] = _run_checked(tone_cmd)

        if run_gsm8k:
            gsm8k_cmd = [
                sys.executable,
                "-m",
                "competition.eval_general_retention",
                "--base-model",
                base_model,
                "--trained-model",
                model,
                "--max-samples",
                str(gsm8k_samples),
                "--batch-size",
                str(gsm8k_batch_size),
                "--out-json",
                str(gsm8k_json),
            ]
            timings["general_retention_sec"] = _run_checked(gsm8k_cmd)

        summary: dict[str, Any] = {
            "stage": "eval",
            "gpu": GPU_TYPE,
            "model": model,
            "base_model": base_model,
            "eval_dataset": eval_dataset,
            "seeds": seeds,
            "eval_dir": str(eval_dir),
            "timings_sec": timings,
            "diarization_stt": _read_json_if_exists(diar_json),
            "tone_invariance": _read_json_if_exists(tone_json),
            "general_retention": _read_json_if_exists(gsm8k_json),
        }
        combined_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    finally:
        volume.commit()

    return summary


@app.local_entrypoint()
def main(
    stage: str = "eval",
    model: str = DEFAULT_BASE_MODEL,
    base_model: str = DEFAULT_BASE_MODEL,
    config_path: str = DEFAULT_SFT_CONFIG,
    train_dataset: str = DEFAULT_TRAIN_DATASET,
    eval_dataset: str = DEFAULT_EVAL_DATASET,
    run_name: str = "gemma4-e2b-diar-h100",
    sft_max_steps: int = -1,
    rlvr_steps: int = 240,
    eval_seeds: str = "42,43,44",
    eval_max_samples: int = 0,
    gsm8k_samples: int = 50,
    seed: int = 42,
) -> None:
    """Launch SFT, RLVR, 3-seed evaluation, or the full chained pipeline on Modal H100."""
    if stage == "sft":
        result: dict[str, Any] = run_sft.remote(
            config_path=config_path,
            model_name_or_path=model,
            run_name=f"{run_name}-sft",
            max_steps=sft_max_steps,
            seed=seed,
        )
    elif stage == "rlvr":
        result = run_rlvr.remote(
            sft_adapter=model,
            base_model=base_model,
            train_parquet_dir=train_dataset,
            run_name=f"{run_name}-rlvr",
            steps=rlvr_steps,
            seed=seed,
        )
    elif stage == "eval":
        result = run_eval.remote(
            model=model,
            base_model=base_model,
            eval_dataset=eval_dataset,
            eval_name=f"{run_name}-eval",
            seeds=eval_seeds,
            max_samples=eval_max_samples,
            gsm8k_samples=gsm8k_samples,
        )
    elif stage == "pipeline":
        sft_res = run_sft.remote(
            config_path=config_path,
            model_name_or_path=model,
            run_name=f"{run_name}-sft",
            max_steps=sft_max_steps,
            seed=seed,
        )
        rlvr_res = run_rlvr.remote(
            sft_adapter=sft_res["output_dir"],
            base_model=base_model,
            train_parquet_dir=train_dataset,
            run_name=f"{run_name}-rlvr",
            steps=rlvr_steps,
            seed=seed,
        )
        eval_res = run_eval.remote(
            model=rlvr_res["merged_dir"],
            base_model=base_model,
            eval_dataset=eval_dataset,
            eval_name=f"{run_name}-eval",
            seeds=eval_seeds,
            max_samples=eval_max_samples,
            gsm8k_samples=gsm8k_samples,
        )
        result = {"stage": "pipeline", "sft": sft_res, "rlvr": rlvr_res, "eval": eval_res}
    else:
        raise ValueError(f"Unsupported stage {stage!r}; expected one of 'sft', 'rlvr', 'eval', 'pipeline'.")

    sys.stdout.write(json.dumps(result, indent=2) + "\n")
    sys.stdout.flush()
