"""Exact safetensors weight-space linear interpolation for same-basin Gemma 4 E2B checkpoints.

Supports both single-file (`model.safetensors`) and sharded (`model-*.safetensors`) HuggingFace
checkpoints, interpolating every floating-point tensor in fp32 and casting back to the source dtype
while copying config, tokenizer, processor, and non-weight metadata verbatim from `--model-b`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def _find_safetensor_shards(model_dir: Path) -> list[Path]:
    shards = sorted(model_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")
    return shards


def _load_key_to_shard(model_dir: Path) -> tuple[dict[str, Path], list[Path]]:
    shards = _find_safetensor_shards(model_dir)
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index_data.get("weight_map", {})
        if weight_map:
            return {k: model_dir / fname for k, fname in weight_map.items()}, shards
    if len(shards) == 1:
        return {}, shards
    raise RuntimeError(f"Multiple safetensor shards in {model_dir} without model.safetensors.index.json")


def blend_safetensors_models(
    model_a_dir: Path | str,
    model_b_dir: Path | str,
    alpha: float,
    out_dir: Path | str,
) -> dict:
    """Compute `(1 - alpha) * model_a + alpha * model_b` across all tensors and write `out_dir`."""
    dir_a = Path(model_a_dir)
    dir_b = Path(model_b_dir)
    dst = Path(out_dir)
    if not (0.0 <= float(alpha) <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    a_w = 1.0 - float(alpha)
    b_w = float(alpha)

    map_a, shards_a = _load_key_to_shard(dir_a)
    map_b, shards_b = _load_key_to_shard(dir_b)

    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    # Copy all non-weight files (config, tokenizer, processor, index, etc.) from dir_b.
    for item in dir_b.iterdir():
        if item.is_file() and not item.name.endswith(".safetensors"):
            shutil.copy2(item, dst / item.name)

    # Cache loaded source A shards one at a time if shard layouts match, or on demand if layouts differ.
    cache_a: dict[Path, dict[str, torch.Tensor]] = {}
    same_shard_names = [p.name for p in shards_a] == [p.name for p in shards_b]

    def _get_tensor_a(key: str, fallback_shard_name: str) -> torch.Tensor:
        if map_a:
            sa_path = map_a[key]
        elif same_shard_names:
            sa_path = dir_a / fallback_shard_name
        else:
            sa_path = shards_a[0]
        if sa_path not in cache_a:
            if len(cache_a) >= 2:
                cache_a.clear()
            cache_a[sa_path] = load_file(str(sa_path), device="cpu")
        return cache_a[sa_path][key]

    n_tensors = 0
    n_float = 0
    max_delta = 0.0

    for sb_path in shards_b:
        tb_dict = load_file(str(sb_path), device="cpu")
        out_tensors: dict[str, torch.Tensor] = {}
        ta_direct = load_file(str(dir_a / sb_path.name), device="cpu") if same_shard_names and not map_a else None

        for key, tb in tb_dict.items():
            ta = ta_direct[key] if ta_direct is not None else _get_tensor_a(key, sb_path.name)
            if ta.shape != tb.shape:
                raise ValueError(f"Shape mismatch on {key}: {ta.shape} vs {tb.shape}")
            if tb.is_floating_point():
                blended = (ta.float().mul(a_w).add(tb.float(), alpha=b_w)).to(dtype=tb.dtype)
                delta = float((tb.float() - ta.float()).abs().max().item())
                if delta > max_delta:
                    max_delta = delta
                out_tensors[key] = blended
                n_float += 1
            else:
                out_tensors[key] = tb.clone()
            n_tensors += 1
        del tb_dict, ta_direct
        save_file(out_tensors, str(dst / sb_path.name), metadata={"format": "pt"})
        del out_tensors
        if same_shard_names:
            cache_a.clear()

    if map_b and map_a and set(map_b.keys()) != set(map_a.keys()):
        raise ValueError(f"Key set mismatch: {len(map_a)} vs {len(map_b)}")

    return {
        "model_a": str(dir_a),
        "model_b": str(dir_b),
        "alpha": float(alpha),
        "out_dir": str(dst),
        "n_tensors": n_tensors,
        "n_float_tensors": n_float,
        "max_param_abs_delta": round(max_delta, 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Linearly blend two same-basin safetensors checkpoints.")
    parser.add_argument("--model-a", type=Path, required=True)
    parser.add_argument("--model-b", type=Path, required=True)
    parser.add_argument("--alpha", type=float, required=True, help="Weight on --model-b (0.0=A, 1.0=B)")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    info = blend_safetensors_models(args.model_a, args.model_b, args.alpha, args.out_dir)
    sys.stdout.write("BLEND_CHECKPOINTS_OK " + json.dumps(info) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
