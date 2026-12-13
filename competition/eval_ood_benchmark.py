"""Strictly untouched Out-of-Domain (OOD) Anti-Benchmax Evaluation Suite.

Evaluates a model checkpoint on 3 completely external corpora NEVER used in training or hyperparameter selection:
1. google/fleurs (en_us/test, refs/convert/parquet): clean modern US-English read speech ASR WER + 1-spk count acc.
2. distil-whisper/earnings22 (chunked/test): real-world corporate earnings calls ASR WER (accents, finance jargon).
3. diarizers-community/voxconverse (default/test, refs/convert/parquet): real YouTube multi-speaker diarization
   (overlap-inclusive 100ms-grid DER Miss/FA/Conf + exact speaker count accuracy on 20s multi-speaker windows).

Also supports optional beam search (--num-beams) for clean ASR comparisons.
"""

import argparse
import io
import json
import math
import random
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from huggingface_hub import HfApi, hf_hub_download
from peft import PeftModel
from scipy.signal import resample_poly
from transformers import AutoModelForMultimodalLM, AutoProcessor

from competition.build_clean_aba_rlvr_dataset import _extract_raw_audio_bytes
from competition.build_diar_dataset import BASE_PROMPT, TARGET_SR
from competition.eval_diarization_stt import (
    _is_peft_adapter,
    normalize_text,
    parse_predicted_segments,
    score_clip,
    word_edit_distance,
)
from competition.monotonic_ts import load_model_prompt_override


def _decode_to_16k_mono(raw_bytes: bytes) -> np.ndarray:
    wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != TARGET_SR:
        g = math.gcd(int(sr), int(TARGET_SR))
        wav = resample_poly(wav, TARGET_SR // g, int(sr) // g).astype(np.float32)
    return np.ascontiguousarray(wav, dtype=np.float32)


def _load_model_and_processor(model_path: str, base_model: str):
    if _is_peft_adapter(model_path):
        proc = AutoProcessor.from_pretrained(base_model)
        base = AutoModelForMultimodalLM.from_pretrained(
            base_model,
            dtype=torch.bfloat16,
            attn_implementation={"": "sdpa", "text_config": "sdpa", "vision_config": "sdpa", "audio_config": "eager"},
        )
        mdl = PeftModel.from_pretrained(base, model_path).merge_and_unload()
    else:
        proc = AutoProcessor.from_pretrained(base_model)
        mdl = AutoModelForMultimodalLM.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            attn_implementation={"": "sdpa", "text_config": "sdpa", "vision_config": "sdpa", "audio_config": "eager"},
        )
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    mdl = mdl.to(device).eval()
    eos_ids = [int(proc.tokenizer.eos_token_id)]
    tid = proc.tokenizer.convert_tokens_to_ids("<turn|>")
    if isinstance(tid, int) and tid >= 0 and tid not in eos_ids:
        eos_ids.append(tid)
    prompt_txt = load_model_prompt_override(model_path) or BASE_PROMPT
    prompt_str = proc.apply_chat_template(
        [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": prompt_txt}]}],
        tokenize=False,
        add_generation_prompt=True,
    )
    return proc, mdl, device, eos_ids, prompt_str


def _generate_batch(
    proc,
    mdl,
    device: str,
    eos_ids: list[int],
    prompt_str: str,
    wavs: list[np.ndarray],
    *,
    max_new_tokens: int,
    num_beams: int,
    repetition_penalty: float,
) -> list[str]:
    prompts = [prompt_str] * len(wavs)
    inp = proc(text=prompts, audio=wavs, return_tensors="pt", padding=True, truncation=False, add_special_tokens=False)
    inp = {k: v.to(device) if hasattr(v, "to") else v for k, v in inp.items()}
    ilen = int(inp["input_ids"].shape[1])
    gen_kw: dict = {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "repetition_penalty": repetition_penalty,
        "eos_token_id": eos_ids,
    }
    if num_beams > 1:
        gen_kw["num_beams"] = num_beams
        gen_kw["early_stopping"] = True
    with torch.inference_mode():
        out = mdl.generate(**inp, **gen_kw)
    return [proc.decode(out[i, ilen:], skip_special_tokens=True).strip() for i in range(len(wavs))]


def _get_whisper_english_normalizer():
    try:
        from whisper_normalizer.english import EnglishTextNormalizer  # noqa: PLC0415

        return EnglishTextNormalizer()
    except Exception:
        try:
            from transformers.models.whisper.english_normalizer import EnglishTextNormalizer  # noqa: PLC0415

            return EnglishTextNormalizer({})
        except Exception:
            return None


def _eval_single_speaker_corpus(
    clips: list[tuple[np.ndarray, str]],
    *,
    proc,
    mdl,
    device: str,
    eos_ids: list[int],
    prompt_str: str,
    batch_size: int,
    max_new_tokens: int,
    num_beams: int,
    repetition_penalty: float,
) -> dict:
    whisper_norm = _get_whisper_english_normalizer()
    total_edits = 0
    total_ref_words = 0
    wn_edits = 0
    wn_ref_words = 0
    exact_1spk = 0
    exact_0err = 0
    wn_exact_0err = 0
    previews: list[dict] = []

    for start in range(0, len(clips), batch_size):
        batch = clips[start : start + batch_size]
        wavs = [c[0] for c in batch]
        preds = _generate_batch(
            proc,
            mdl,
            device,
            eos_ids,
            prompt_str,
            wavs,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            repetition_penalty=repetition_penalty,
        )
        for (wav, ref_txt), pred in zip(batch, preds, strict=True):
            dur = float(wav.shape[0]) / float(TARGET_SR)
            hyp_segs = parse_predicted_segments(pred, dur)
            hyp_spks = {s["speaker"] for s in hyp_segs}
            if len(hyp_spks) == 1:
                exact_1spk += 1
            ref_w = normalize_text(ref_txt).split()
            hyp_txt = " ".join(s["text"] for s in hyp_segs) if hyp_segs else pred
            hyp_w = normalize_text(hyp_txt).split()
            ed = word_edit_distance(ref_w, hyp_w)
            total_edits += ed
            total_ref_words += len(ref_w)
            if ed == 0:
                exact_0err += 1
            if whisper_norm is not None:
                wn_r = whisper_norm(ref_txt).split()
                wn_h = whisper_norm(hyp_txt).split()
                w_ed = word_edit_distance(wn_r, wn_h)
                wn_edits += w_ed
                wn_ref_words += len(wn_r)
                if w_ed == 0:
                    wn_exact_0err += 1
            if len(previews) < 5:
                previews.append({"ref": " ".join(ref_w), "hyp": " ".join(hyp_w), "edits": ed, "n_spks": len(hyp_spks)})

    n = max(1, len(clips))
    out = {
        "n": len(clips),
        "total_ref_words": total_ref_words,
        "wer_pct": round(100.0 * total_edits / max(1, total_ref_words), 2),
        "exact_1spk_pct": round(100.0 * exact_1spk / n, 1),
        "zero_err_clips_pct": round(100.0 * exact_0err / n, 1),
        "previews": previews,
    }
    if whisper_norm is not None and wn_ref_words > 0:
        out["whisper_norm_wer_pct"] = round(100.0 * wn_edits / wn_ref_words, 2)
        out["whisper_norm_zero_err_pct"] = round(100.0 * wn_exact_0err / n, 1)
    return out


def load_fleurs_en_test(max_clips: int, seed: int) -> list[tuple[np.ndarray, str]]:
    """Load untouched google/fleurs en_us/test clips directly from refs/convert/parquet."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="ood_fleurs_"))
    try:
        lp = Path(
            hf_hub_download(
                repo_id="google/fleurs",
                filename="en_us/test/0000.parquet",
                repo_type="dataset",
                revision="refs/convert/parquet",
                local_dir=str(tmp_dir),
            )
        )
        tbl = pq.read_table(lp, columns=["audio", "transcription"])
        idxs = list(range(len(tbl)))
        random.Random(seed).shuffle(idxs)
        aud_col = tbl["audio"].to_pylist()
        txt_col = tbl["transcription"].to_pylist()
        clips: list[tuple[np.ndarray, str]] = []
        for i in idxs:
            if len(clips) >= max_clips:
                break
            rb = _extract_raw_audio_bytes(aud_col[i])
            if rb is None:
                continue
            wav = _decode_to_16k_mono(rb)
            dur = wav.shape[0] / float(TARGET_SR)
            txt = str(txt_col[i] or "").strip()
            if 2.0 <= dur <= 19.0 and len(normalize_text(txt).split()) >= 3:
                clips.append((wav, txt))
        return clips
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def load_earnings22_test(max_clips: int, seed: int) -> list[tuple[np.ndarray, str]]:
    """Load untouched distil-whisper/earnings22 chunked/test clips (real corporate earnings calls)."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="ood_earn22_"))
    try:
        api = HfApi()
        rfiles = api.list_repo_files("distil-whisper/earnings22", repo_type="dataset")
        pqs = sorted(n for n in rfiles if "chunked" in n and "test" in n and n.endswith(".parquet"))[:4]
        clips: list[tuple[np.ndarray, str]] = []
        rng = random.Random(seed + 11)
        for pn in pqs:
            if len(clips) >= max_clips:
                break
            lp = Path(hf_hub_download("distil-whisper/earnings22", pn, repo_type="dataset", local_dir=str(tmp_dir)))
            tbl = pq.read_table(lp, columns=["audio", "transcription"])
            idxs = list(range(len(tbl)))
            rng.shuffle(idxs)
            aud_col = tbl["audio"].to_pylist()
            txt_col = tbl["transcription"].to_pylist()
            for i in idxs:
                if len(clips) >= max_clips:
                    break
                rb = _extract_raw_audio_bytes(aud_col[i])
                if rb is None:
                    continue
                wav = _decode_to_16k_mono(rb)
                dur = wav.shape[0] / float(TARGET_SR)
                txt = str(txt_col[i] or "").strip()
                if 2.5 <= dur <= 19.0 and len(normalize_text(txt).split()) >= 4:
                    clips.append((wav, txt))
            lp.unlink(missing_ok=True)
        return clips
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def load_voxconverse_windows(max_clips: int, seed: int, window_sec: float = 20.0) -> list[dict]:
    """Slice untouched 20s multi-speaker windows from diarizers-community/voxconverse (YouTube discussions)."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="ood_voxc_"))
    try:
        api = HfApi()
        rfiles = api.list_repo_files("diarizers-community/voxconverse", repo_type="dataset", revision="refs/convert/parquet")
        pqs = sorted(n for n in rfiles if "/test/" in n and n.endswith(".parquet"))[:3]
        if not pqs:
            pqs = sorted(n for n in rfiles if n.endswith(".parquet"))[:3]
        rng = random.Random(seed + 29)
        windows: list[dict] = []
        for pn in pqs:
            if len(windows) >= max_clips:
                break
            lp = Path(
                hf_hub_download(
                    repo_id="diarizers-community/voxconverse",
                    filename=pn,
                    repo_type="dataset",
                    revision="refs/convert/parquet",
                    local_dir=str(tmp_dir),
                )
            )
            tbl = pq.read_table(lp, columns=["audio", "timestamps_start", "timestamps_end", "speakers"])
            idxs = list(range(len(tbl)))
            rng.shuffle(idxs)
            for i in idxs:
                if len(windows) >= max_clips:
                    break
                rb = _extract_raw_audio_bytes(tbl["audio"][i].as_py())
                if rb is None:
                    continue
                wav = _decode_to_16k_mono(rb)
                full_dur = wav.shape[0] / float(TARGET_SR)
                if full_dur < window_sec + 1.0:
                    continue
                starts = tbl["timestamps_start"][i].as_py() or []
                ends = tbl["timestamps_end"][i].as_py() or []
                spks = tbl["speakers"][i].as_py() or []
                # Try up to 4 candidate offsets to find a clean multi-speaker 20s window.
                for _attempt in range(5):
                    w0 = round(rng.uniform(0.0, max(0.1, full_dur - window_sec)), 2)
                    w1 = w0 + window_sec
                    segs: list[dict] = []
                    spk_map: dict[str, str] = {}
                    for st, en, sp in zip(starts, ends, spks, strict=True):
                        c0 = max(w0, float(st))
                        c1 = min(w1, float(en))
                        if c1 - c0 < 0.25:
                            continue
                        sp_s = str(sp)
                        if sp_s not in spk_map:
                            spk_map[sp_s] = f"spk{len(spk_map) + 1}"
                        segs.append(
                            {
                                "speaker": spk_map[sp_s],
                                "start": round(c0 - w0, 2),
                                "end": round(c1 - w0, 2),
                                "text": "speech",
                            }
                        )
                    if len(spk_map) >= 2 and len(segs) >= 2:
                        s0 = int(round(w0 * TARGET_SR))
                        s1 = min(wav.shape[0], s0 + int(round(window_sec * TARGET_SR)))
                        windows.append(
                            {
                                "wav": wav[s0:s1],
                                "duration_sec": round((s1 - s0) / float(TARGET_SR), 2),
                                "segments": segs,
                                "n_ref_spks": len(spk_map),
                            }
                        )
                        break
            lp.unlink(missing_ok=True)
        return windows
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def eval_voxconverse_diar(
    windows: list[dict],
    *,
    proc,
    mdl,
    device: str,
    eos_ids: list[int],
    prompt_str: str,
    batch_size: int,
    max_new_tokens: int,
    repetition_penalty: float,
) -> dict:
    tot_den = 0.0
    tot_miss = 0.0
    tot_fa = 0.0
    tot_conf = 0.0
    tot_exact = 0
    sum_ref_spk = 0
    sum_hyp_spk = 0

    for start in range(0, len(windows), batch_size):
        batch = windows[start : start + batch_size]
        preds = _generate_batch(
            proc,
            mdl,
            device,
            eos_ids,
            prompt_str,
            [b["wav"] for b in batch],
            max_new_tokens=max_new_tokens,
            num_beams=1,
            repetition_penalty=repetition_penalty,
        )
        for rec, pred in zip(batch, preds, strict=True):
            hyp = parse_predicted_segments(pred, rec["duration_sec"])
            sc = score_clip(rec["segments"], hyp, rec["duration_sec"])
            tot_den += float(sc["der_den"])
            tot_miss += float(sc.get("der_miss", 0.0))
            tot_fa += float(sc.get("der_fa", 0.0))
            tot_conf += float(sc.get("der_conf", 0.0))
            tot_exact += int(sc["count_exact"])
            sum_ref_spk += int(rec["n_ref_spks"])
            sum_hyp_spk += len({s["speaker"] for s in hyp})

    den = max(1.0, tot_den)
    n = max(1, len(windows))
    return {
        "n": len(windows),
        "der_pct": round(100.0 * (tot_miss + tot_fa + tot_conf) / den, 2),
        "miss_pct": round(100.0 * tot_miss / den, 2),
        "fa_pct": round(100.0 * tot_fa / den, 2),
        "conf_pct": round(100.0 * tot_conf / den, 2),
        "count_acc_pct": round(100.0 * tot_exact / n, 1),
        "mean_ref_spk": round(sum_ref_spk / n, 2),
        "mean_hyp_spk": round(sum_hyp_spk / n, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--base-model", type=str, default="google/gemma-4-E2B-it")
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--n-fleurs", type=int, default=100)
    parser.add_argument("--n-earnings22", type=int, default=100)
    parser.add_argument("--n-voxconverse", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--num-beams", type=int, default=1)
    parser.add_argument("--repetition-penalty", type=float, default=1.08)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    t0 = time.time()
    proc, mdl, device, eos_ids, prompt_str = _load_model_and_processor(args.model, args.base_model)
    result: dict = {
        "model": args.model,
        "num_beams": args.num_beams,
        "repetition_penalty": args.repetition_penalty,
        "seed": args.seed,
        "benchmarks": {},
    }

    if args.n_fleurs > 0:
        fleurs_clips = load_fleurs_en_test(args.n_fleurs, args.seed)
        result["benchmarks"]["fleurs_en_test"] = _eval_single_speaker_corpus(
            fleurs_clips,
            proc=proc,
            mdl=mdl,
            device=device,
            eos_ids=eos_ids,
            prompt_str=prompt_str,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            num_beams=args.num_beams,
            repetition_penalty=args.repetition_penalty,
        )
        sys.stdout.write(f"OOD_FLEURS_EN {json.dumps(result['benchmarks']['fleurs_en_test'])}\n")
        sys.stdout.flush()

    if args.n_earnings22 > 0:
        earn_clips = load_earnings22_test(args.n_earnings22, args.seed)
        result["benchmarks"]["earnings22_test"] = _eval_single_speaker_corpus(
            earn_clips,
            proc=proc,
            mdl=mdl,
            device=device,
            eos_ids=eos_ids,
            prompt_str=prompt_str,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            num_beams=args.num_beams,
            repetition_penalty=args.repetition_penalty,
        )
        sys.stdout.write(f"OOD_EARNINGS22 {json.dumps(result['benchmarks']['earnings22_test'])}\n")
        sys.stdout.flush()

    if args.n_voxconverse > 0:
        vox_wins = load_voxconverse_windows(args.n_voxconverse, args.seed)
        result["benchmarks"]["voxconverse_test"] = eval_voxconverse_diar(
            vox_wins,
            proc=proc,
            mdl=mdl,
            device=device,
            eos_ids=eos_ids,
            prompt_str=prompt_str,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            repetition_penalty=args.repetition_penalty,
        )
        sys.stdout.write(f"OOD_VOXCONVERSE {json.dumps(result['benchmarks']['voxconverse_test'])}\n")
        sys.stdout.flush()

    result["elapsed_sec"] = round(time.time() - t0, 1)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    sys.stdout.write(f"OOD_EVAL_COMPLETE out={args.out_json} elapsed={result['elapsed_sec']}s\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
