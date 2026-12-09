"""Weight-space Model Soup / SLERP / TIES merger + unseen-eval selector using Halo's native merge_models.py."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--halo-root", type=Path, default=Path("/tmp/halo-work"))
    parser.add_argument("--model-a", type=str, required=True, help="Local dir of checkpoint A (e.g. v4-hot-fft)")
    parser.add_argument("--model-b", type=str, required=True, help="Local dir of checkpoint B (e.g. v3-rlvr or audio-unfrozen)")
    parser.add_argument("--base-model-dir", type=str, default="", help="Optional local base model dir for TIES")
    parser.add_argument("--eval-dataset", type=str, default="vasanth009/halo-gemma4-clean-eval")
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/model_soup_work"))
    parser.add_argument("--alphas", type=str, default="0.3,0.5,0.7")
    parser.add_argument("--method", choices=["linear", "slerp", "ties"], default="slerp")
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    merge_script = args.halo_root / "scripts" / "after_training" / "merge_models.py"
    eval_script = args.halo_root / "competition" / "eval_decode_and_postproc.py"
    alphas = [float(x.strip()) for x in args.alphas.split(",") if x.strip()]

    summary = []
    best_cp = 1e9
    best_tag = None

    for alpha in alphas:
        tag = f"{args.method}_t{alpha:.2f}".replace(".", "p")
        out_model = args.work_dir / tag
        if out_model.exists():
            shutil.rmtree(out_model)

        if args.method == "slerp":
            cmd = [
                sys.executable,
                str(merge_script),
                "--method",
                "slerp",
                "--t",
                str(alpha),
                "--models",
                args.model_a,
                args.model_b,
                "--output_dir",
                str(out_model),
                "--dtype",
                "bfloat16",
            ]
        elif args.method == "linear":
            cmd = [
                sys.executable,
                str(merge_script),
                "--method",
                "linear",
                "--models",
                f"{args.model_a}:{1.0 - alpha:.4f}",
                f"{args.model_b}:{alpha:.4f}",
                "--output_dir",
                str(out_model),
                "--dtype",
                "bfloat16",
            ]
        else:
            if not args.base_model_dir:
                raise ValueError("--base-model-dir is required for ties merge")
            cmd = [
                sys.executable,
                str(merge_script),
                "--method",
                "ties",
                "--density",
                "0.7",
                "--lambda",
                "1.0",
                "--base_model",
                args.base_model_dir,
                "--models",
                f"{args.model_a}:{1.0 - alpha:.4f}",
                f"{args.model_b}:{alpha:.4f}",
                "--output_dir",
                str(out_model),
                "--dtype",
                "bfloat16",
            ]

        sys.stdout.write(f"=== MERGING {tag}: {' '.join(cmd)} ===\n")
        sys.stdout.flush()
        subprocess.check_call(cmd)

        eval_json = args.work_dir / f"eval_{tag}.json"
        subprocess.check_call(
            [
                sys.executable,
                "-u",
                str(eval_script),
                "--model",
                str(out_model),
                "--base-model",
                "google/gemma-4-E2B-it",
                "--eval-parquet-dir",
                args.eval_dataset,
                "--out-json",
                str(eval_json),
            ]
        )
        res = json.loads(eval_json.read_text(encoding="utf-8"))
        g_raw = res["results"]["greedy_rp1.12"]["raw"]["overall"]
        s_raw = res["results"]["sample_t0.2_rp1.08"]["raw"]["overall"]
        row = {"tag": tag, "alpha": alpha, "sample_raw": s_raw, "greedy_raw": g_raw, "full": res["results"]}
        summary.append(row)
        if g_raw["cp_wer_pct"] < best_cp:
            best_cp = g_raw["cp_wer_pct"]
            best_tag = tag
            best_dir = args.work_dir / "best_soup"
            if best_dir.exists():
                shutil.rmtree(best_dir)
            shutil.move(str(out_model), str(best_dir))
        else:
            shutil.rmtree(out_model, ignore_errors=True)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps({"best_tag": best_tag, "best_greedy_cp_wer": best_cp, "runs": summary}, indent=2), encoding="utf-8")
    sys.stdout.write(f"MODEL_SOUP_DONE best={best_tag} greedy_cpWER={best_cp:.2f}%\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
