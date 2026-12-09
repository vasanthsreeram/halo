"""Component-aware weight-space Model Soup + LoRA RLVR Task-Vector Transplant for Gemma 4 E2B.

Produces a single standard HuggingFace Gemma 4 E2B checkpoint (zero extra inference cost):
- Independently interpolates Audio Conformer + Projector (`--alpha-audio`), LLM blocks (`--alpha-llm`),
  and 262k-vocab embedding tables (`--alpha-embed`) using spherical (SLERP) or linear interpolation.
- Optionally transplants an RLVR LoRA adapter's policy delta (`+ beta * Δ_rlvr`) directly into the
  merged weights via scaled `lora_alpha` + `merge_and_unload()`.
- Supports automated `--grid "a_aud:a_llm:a_emb:beta,..."` selection on unseen `vasanth009/halo-gemma4-clean-eval`.
"""

import argparse
import gc
import json
import shutil
import sys
from pathlib import Path

import torch
from datasets import load_dataset
from peft import PeftModel
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoModelForMultimodalLM, AutoProcessor

from competition.eval_decode_and_postproc import score_raw_texts
from competition.eval_diarization_stt import decode_wav_bytes

AUDIO_PREFIXES = ("model.audio_tower.", "model.embed_audio.")
EMBED_KEYS = (
    "model.language_model.embed_tokens.weight",
    "model.language_model.embed_tokens_per_layer.weight",
    "lm_head.weight",
)
VISION_PREFIXES = ("model.vision_tower.", "model.embed_vision.")


def _index_safetensors(model_dir: Path) -> dict[str, Path]:
    idx_file = model_dir / "model.safetensors.index.json"
    if idx_file.is_file():
        wmap = json.loads(idx_file.read_text(encoding="utf-8"))["weight_map"]
        return {k: model_dir / v for k, v in wmap.items()}
    single = model_dir / "model.safetensors"
    if single.is_file():
        with safe_open(str(single), framework="pt", device="cpu") as f:
            return dict.fromkeys(f.keys(), single)
    raise FileNotFoundError(f"No safetensors found in {model_dir}")


def _slerp(t: float, v0: torch.Tensor, v1: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if t <= 0.0:
        return v0
    if t >= 1.0:
        return v1
    a = v0.float()
    b = v1.float()
    a_flat = a.reshape(-1)
    b_flat = b.reshape(-1)
    na = torch.linalg.norm(a_flat)
    nb = torch.linalg.norm(b_flat)
    if na < eps or nb < eps:
        return ((1.0 - t) * a + t * b).to(v0.dtype)
    dot = torch.clamp(torch.dot(a_flat, b_flat) / (na * nb), -1.0, 1.0)
    if abs(float(dot.item())) > 0.9995:
        return ((1.0 - t) * a + t * b).to(v0.dtype)
    omega = torch.acos(dot)
    sin_omega = torch.sin(omega)
    w0 = torch.sin((1.0 - t) * omega) / sin_omega
    w1 = torch.sin(t * omega) / sin_omega
    return (w0 * a + w1 * b).to(v0.dtype)


def _alpha_for_key(key: str, alpha_audio: float, alpha_llm: float, alpha_embed: float) -> float:
    if key.startswith(VISION_PREFIXES):
        return 0.0
    if key.startswith(AUDIO_PREFIXES):
        return alpha_audio
    if key in EMBED_KEYS:
        return alpha_embed
    return alpha_llm


def build_module_soup(
    model_a: Path,
    model_b: Path,
    out_dir: Path,
    *,
    alpha_audio: float,
    alpha_llm: float,
    alpha_embed: float,
    method: str = "slerp",
    rlvr_adapter: str = "",
    rlvr_scale: float = 0.0,
) -> Path:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Copy config, tokenizer, processor metadata from model_a
    for item in model_a.iterdir():
        if item.is_file() and not item.name.endswith(".safetensors") and item.name != "model.safetensors.index.json":
            shutil.copy2(item, out_dir / item.name)

    map_a = _index_safetensors(model_a)
    map_b = _index_safetensors(model_b)
    if set(map_a.keys()) != set(map_b.keys()):
        missing_b = sorted(set(map_a) - set(map_b))[:5]
        missing_a = sorted(set(map_b) - set(map_a))[:5]
        raise ValueError(f"Key mismatch between A and B: missing_in_B={missing_b} missing_in_A={missing_a}")

    # Group keys by shard file of model_a to preserve shard structure & bound RAM
    shards_a: dict[Path, list[str]] = {}
    for k, p in map_a.items():
        shards_a.setdefault(p, []).append(k)

    opened_b: dict[Path, object] = {}
    weight_map: dict[str, str] = {}
    try:
        shard_list = sorted(shards_a.items(), key=lambda x: x[0].name)
        for shard_path, keys in shard_list:
            out_tensors: dict[str, torch.Tensor] = {}
            with safe_open(str(shard_path), framework="pt", device="cpu") as fa:
                for k in keys:
                    pb = map_b[k]
                    if pb not in opened_b:
                        opened_b[pb] = safe_open(str(pb), framework="pt", device="cpu")
                    ta = fa.get_tensor(k)
                    tb = opened_b[pb].get_tensor(k)
                    alpha = _alpha_for_key(k, alpha_audio, alpha_llm, alpha_embed)
                    if alpha <= 0.0:
                        merged = ta
                    elif alpha >= 1.0:
                        merged = tb.to(ta.dtype)
                    elif method == "slerp" and ta.ndim >= 2:
                        merged = _slerp(alpha, ta, tb.to(ta.dtype))
                    else:
                        merged = ((1.0 - alpha) * ta.float() + alpha * tb.float()).to(ta.dtype)
                    out_tensors[k] = merged.contiguous()
                    weight_map[k] = shard_path.name
            save_file(out_tensors, str(out_dir / shard_path.name), metadata={"format": "pt"})
            del out_tensors
            gc.collect()
    finally:
        for handle in opened_b.values():
            if hasattr(handle, "__exit__"):
                handle.__exit__(None, None, None)

    if len(shards_a) > 1 or (model_a / "model.safetensors.index.json").is_file():
        (out_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2),
            encoding="utf-8",
        )

    # Optional RLVR LoRA task-vector transplant: W_out = W_soup + rlvr_scale * Δ_rlvr
    if rlvr_adapter and rlvr_scale > 0.0:
        sys.stdout.write(f"TRANSPLANT_RLVR_TASK_VECTOR adapter={rlvr_adapter} scale={rlvr_scale:.3f}\n")
        sys.stdout.flush()
        mdl = AutoModelForMultimodalLM.from_pretrained(str(out_dir), dtype=torch.bfloat16, device_map="cpu")
        peft_mdl = PeftModel.from_pretrained(mdl, rlvr_adapter)
        if abs(rlvr_scale - 1.0) > 1e-6:
            for mod in peft_mdl.modules():
                if hasattr(mod, "scaling") and isinstance(mod.scaling, dict):
                    for aname in list(mod.scaling.keys()):
                        mod.scaling[aname] = float(mod.scaling[aname]) * rlvr_scale
        merged_mdl = peft_mdl.merge_and_unload()
        merged_mdl.save_pretrained(out_dir)
        del merged_mdl, peft_mdl, mdl
        gc.collect()

    return out_dir


def fast_eval_candidate(
    model_dir: Path,
    base_model: str,
    rows: list[dict],
    processor,
    eos_ids: list[int],
    batch_size: int = 16,
) -> dict:
    if torch.cuda.is_available():
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
    attn_impl = {"": "sdpa", "text_config": "sdpa", "vision_config": "sdpa", "audio_config": "eager"}
    mdl = AutoModelForMultimodalLM.from_pretrained(
        str(model_dir),
        dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation=attn_impl,
    )
    mdl.eval()

    out = {}
    for mode_name, gen_kw in [
        ("greedy_rp1.12", {"do_sample": False, "repetition_penalty": 1.12}),
        ("sample_t0.2_rp1.08", {"do_sample": True, "temperature": 0.2, "top_p": 0.95, "repetition_penalty": 1.08}),
    ]:
        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)
        raw_texts, metas = [], []
        for s in range(0, len(rows), batch_size):
            batch = rows[s : s + batch_size]
            prompts, audios = [], []
            for r in batch:
                msgs = json.loads(r["messages"]) if isinstance(r["messages"], str) else r["messages"]
                prompts.append(
                    processor.apply_chat_template(
                        [m for m in msgs if m["role"] != "assistant"],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
                audios.append(decode_wav_bytes(r["audios"][0]))
                metas.append(json.loads(r["meta"]))
            inp = processor(text=prompts, audio=audios, return_tensors="pt", padding=True, add_special_tokens=False)
            inp = {k: v.to(mdl.device) if hasattr(v, "to") else v for k, v in inp.items()}
            in_len = inp["input_ids"].shape[1]
            with torch.inference_mode():
                gen = mdl.generate(**inp, max_new_tokens=384, eos_token_id=eos_ids, **gen_kw)
            for j in range(len(batch)):
                raw_texts.append(processor.decode(gen[j, in_len:], skip_special_tokens=True))
        out[mode_name] = {
            "raw": score_raw_texts(raw_texts, metas, postproc=False),
            "postproc": score_raw_texts(raw_texts, metas, postproc=True),
        }
    del mdl
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-a", type=Path, required=True)
    parser.add_argument("--model-b", type=Path, required=True)
    parser.add_argument("--rlvr-adapter", type=str, default="")
    parser.add_argument("--base-model", type=str, default="google/gemma-4-E2B-it")
    parser.add_argument("--eval-dataset", type=str, default="vasanth009/halo-gemma4-clean-eval")
    parser.add_argument("--method", choices=["slerp", "linear"], default="slerp")
    parser.add_argument(
        "--grid",
        type=str,
        default="0.5:0.5:0.5:0.0,0.75:0.35:0.5:0.0,0.35:0.75:0.5:0.0",
        help="Comma-separated tuples alpha_audio:alpha_llm:alpha_embed:rlvr_scale",
    )
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/module_soup_work"))
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    proc = AutoProcessor.from_pretrained(args.base_model)
    proc.tokenizer.padding_side = "left"
    eos_ids = [int(proc.tokenizer.eos_token_id)]
    tid = proc.tokenizer.convert_tokens_to_ids("<turn|>")
    if isinstance(tid, int) and tid >= 0 and tid not in eos_ids:
        eos_ids.append(tid)

    if Path(args.eval_dataset).exists():
        ds = load_dataset("parquet", data_files=str(Path(args.eval_dataset) / "*.parquet"), split="train")
    else:
        ds = load_dataset(args.eval_dataset, split="test")
    rows = [ds[i] for i in range(len(ds))]

    runs = []
    best_cp = 1e9
    best_tag = None

    for spec in [s.strip() for s in args.grid.split(",") if s.strip()]:
        a_aud, a_llm, a_emb, beta = (float(x) for x in spec.split(":"))
        tag = f"aud{a_aud:.2f}_llm{a_llm:.2f}_emb{a_emb:.2f}_rl{beta:.2f}".replace(".", "p")
        cand_dir = args.work_dir / tag
        sys.stdout.write(f"=== BUILDING MODULE SOUP {tag} ({args.method}) ===\n")
        sys.stdout.flush()
        build_module_soup(
            args.model_a,
            args.model_b,
            cand_dir,
            alpha_audio=a_aud,
            alpha_llm=a_llm,
            alpha_embed=a_emb,
            method=args.method,
            rlvr_adapter=args.rlvr_adapter,
            rlvr_scale=beta,
        )
        res = fast_eval_candidate(cand_dir, args.base_model, rows, proc, eos_ids, batch_size=args.batch_size)
        g_cp = res["greedy_rp1.12"]["raw"]["overall"]["cp_wer_pct"]
        s_cp = res["sample_t0.2_rp1.08"]["raw"]["overall"]["cp_wer_pct"]
        g_der = res["greedy_rp1.12"]["raw"]["overall"]["der_pct"]
        sys.stdout.write(
            f"[{tag}] greedy cpWER={g_cp:.2f}% DER={g_der:.2f}% | sample cpWER={s_cp:.2f}%\n"
        )
        sys.stdout.flush()
        runs.append(
            {
                "tag": tag,
                "alpha_audio": a_aud,
                "alpha_llm": a_llm,
                "alpha_embed": a_emb,
                "rlvr_scale": beta,
                "results": res,
            }
        )
        if g_cp < best_cp:
            best_cp = g_cp
            best_tag = tag
            best_dir = args.work_dir / "best_module_soup"
            if best_dir.exists():
                shutil.rmtree(best_dir)
            shutil.move(str(cand_dir), str(best_dir))
        else:
            shutil.rmtree(cand_dir, ignore_errors=True)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps({"best_tag": best_tag, "best_greedy_cp_wer": best_cp, "runs": runs}, indent=2),
        encoding="utf-8",
    )
    sys.stdout.write(f"MODULE_SOUP_DONE best={best_tag} greedy_cpWER={best_cp:.2f}%\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
