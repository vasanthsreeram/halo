"""Build speaker-disjoint NOTSOFAR real conference-room datasets, long-meeting evals, and Stage 2 polish mix."""

import argparse
import glob
import json
import random
import sys
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from competition.build_diar_dataset import (
    BASE_PROMPT,
    CARRYOVER_PROMPT_TMPL,
    TARGET_SR,
    count_overlaps,
    decode_flac_or_wav_bytes,
    encode_pcm16_wav,
    extract_ami_windows,
    format_segments,
    load_librispeech_pool,
    normalize_text,
    synthesize_libri_overlap_rows,
    write_parquet_shards,
)


def extract_notsofar_windows(
    root: Path,
    split_tag: str,
    *,
    win_sec: float,
    stride_sec: float,
    carryover_prob: float,
    max_mics_per_meeting: int,
    rng: random.Random,
) -> tuple[list[dict], set[str], set[str]]:
    gt_files = sorted(glob.glob(str(root / "**" / "gt_transcription.json"), recursive=True))
    rows: list[dict] = []
    seen_speakers: set[str] = set()
    seen_meetings: set[str] = set()

    for gt_path_s in gt_files:
        gt_path = Path(gt_path_s)
        mtg_dir = gt_path.parent
        mid = mtg_dir.name
        raw_utts = json.loads(gt_path.read_text(encoding="utf-8"))
        utts = []
        for u in raw_utts:
            txt = normalize_text(u.get("text", ""))
            t0 = float(u.get("start_time", 0.0))
            t1 = float(u.get("end_time", 0.0))
            spk = str(u.get("speaker_id", "")).strip()
            if txt and spk and t1 > t0:
                utts.append({"speaker": spk, "start": t0, "end": t1, "text": txt})
                seen_speakers.add(spk)
        if not utts:
            continue
        utts.sort(key=lambda s: (s["start"], s["end"]))
        seen_meetings.add(mid)

        mic_wavs = sorted(glob.glob(str(mtg_dir / "sc_*" / "ch0.wav")))[:max_mics_per_meeting]
        for wav_path_s in mic_wavs:
            wav_path = Path(wav_path_s)
            mic_name = wav_path.parent.name
            wav = decode_flac_or_wav_bytes(wav_path.read_bytes())
            total_sec = wav.shape[0] / TARGET_SR

            prev_map: dict[str, int] | None = None
            prev_tail_lines: list[str] = []
            win_start = 0.0
            while win_start + 4.0 < total_sec:
                win_end = min(total_sec, win_start + win_sec)
                win_utts = []
                for u in utts:
                    if u["end"] <= win_start + 0.2 or u["start"] >= win_end - 0.2:
                        continue
                    win_utts.append(
                        {
                            "speaker": u["speaker"],
                            "start": max(0.0, u["start"] - win_start),
                            "end": min(win_end - win_start, u["end"] - win_start),
                            "text": u["text"],
                        }
                    )
                if len(win_utts) >= 2:
                    use_carry = prev_map is not None and bool(prev_tail_lines) and (rng.random() < carryover_prob)
                    prior_map = prev_map if use_carry else None
                    target_text, cur_map, norm_segs = format_segments(win_utts, prior_spk_map=prior_map)
                    if norm_segs and len(target_text) < 1200:
                        s0 = int(round(win_start * TARGET_SR))
                        s1 = int(round(win_end * TARGET_SR))
                        clip = wav[s0:s1]
                        if clip.shape[0] >= TARGET_SR * 3:
                            n_ov = count_overlaps(norm_segs)
                            n_spk = len({s["speaker"] for s in norm_segs})
                            prompt = (
                                CARRYOVER_PROMPT_TMPL.format(prior_context="\n".join(prev_tail_lines[-3:]))
                                if use_carry
                                else BASE_PROMPT
                            )
                            rows.append(
                                {
                                    "messages": [
                                        {"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": prompt}]},
                                        {"role": "assistant", "content": target_text},
                                    ],
                                    "audios": [encode_pcm16_wav(clip)],
                                    "meta": json.dumps(
                                        {
                                            "source": "notsofar_sc",
                                            "split": split_tag,
                                            "meeting_id": f"{mid}_{mic_name}",
                                            "win_start": round(win_start, 2),
                                            "duration_sec": round(clip.shape[0] / TARGET_SR, 2),
                                            "num_speakers": n_spk,
                                            "num_overlaps": n_ov,
                                            "carryover": use_carry,
                                            "segments": norm_segs,
                                        }
                                    ),
                                }
                            )
                            prev_map = cur_map
                            prev_tail_lines = target_text.splitlines()[-3:]
                else:
                    prev_map = None
                    prev_tail_lines = []
                win_start += stride_sec
    return rows, seen_speakers, seen_meetings


def extract_long_meeting_evals(notsofar_eval_root: Path, max_meetings: int = 4, clip_sec: float = 180.0) -> list[dict]:
    gt_files = sorted(glob.glob(str(notsofar_eval_root / "**" / "gt_transcription.json"), recursive=True))
    rows = []
    for gt_path_s in gt_files:
        if len(rows) >= max_meetings:
            break
        gt_path = Path(gt_path_s)
        mtg_dir = gt_path.parent
        mic_wavs = sorted(glob.glob(str(mtg_dir / "sc_*" / "ch0.wav")))
        if not mic_wavs:
            continue
        raw_utts = json.loads(gt_path.read_text(encoding="utf-8"))
        utts = []
        for u in raw_utts:
            txt = normalize_text(u.get("text", ""))
            t0 = float(u.get("start_time", 0.0))
            t1 = float(u.get("end_time", 0.0))
            spk = str(u.get("speaker_id", "")).strip()
            if txt and spk and t1 > t0 and t0 < clip_sec:
                utts.append({"speaker": spk, "start": t0, "end": min(clip_sec, t1), "text": txt})
        if len({u["speaker"] for u in utts}) < 4:
            continue
        wav = decode_flac_or_wav_bytes(Path(mic_wavs[0]).read_bytes())
        clip = wav[: int(round(clip_sec * TARGET_SR))]
        target_text, _, norm_segs = format_segments(utts)
        if not norm_segs:
            continue
        rows.append(
            {
                "messages": [
                    {"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": BASE_PROMPT}]},
                    {"role": "assistant", "content": target_text},
                ],
                "audios": [encode_pcm16_wav(clip)],
                "meta": json.dumps(
                    {
                        "source": "notsofar_long",
                        "split": "eval",
                        "meeting_id": mtg_dir.name,
                        "duration_sec": round(clip.shape[0] / TARGET_SR, 2),
                        "num_speakers": len({s["speaker"] for s in norm_segs}),
                        "num_overlaps": count_overlaps(norm_segs),
                        "segments": norm_segs,
                    }
                ),
            }
        )
    return rows


def load_gsm8k_retention_rows(limit: int, rng: random.Random) -> list[dict]:
    parquet_path = hf_hub_download("openai/gsm8k", "main/train-00000-of-00001.parquet", repo_type="dataset")
    table = pq.read_table(parquet_path, columns=["question", "answer"])
    questions = table["question"].to_pylist()
    answers = table["answer"].to_pylist()
    indices = list(range(len(questions)))
    rng.shuffle(indices)
    rows = []
    for idx in indices[:limit]:
        rows.append(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": f"{questions[idx]}\nSolve step by step and end with the final number after ####.",
                    },
                    {"role": "assistant", "content": answers[idx]},
                ],
                "audios": [],
                "meta": json.dumps({"source": "gsm8k_retention", "split": "train"}),
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--notsofar-dir", type=Path, required=True)
    parser.add_argument("--ami-asr-dir", type=Path, required=True)
    parser.add_argument("--ami-diar-dir", type=Path, required=True)
    parser.add_argument("--libri-train-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    ns_train_root = args.notsofar_dir / "benchmark-datasets" / "train_set" / "240825.1_train"
    ns_eval_root = args.notsofar_dir / "benchmark-datasets" / "eval_set" / "240825.1_eval_full_with_GT"

    ns_train_all, ns_train_spks, ns_train_mids = extract_notsofar_windows(
        ns_train_root, "train", win_sec=20.0, stride_sec=10.0, carryover_prob=0.45, max_mics_per_meeting=2, rng=rng
    )
    ns_eval_all, ns_eval_spks, ns_eval_mids = extract_notsofar_windows(
        ns_eval_root, "eval", win_sec=20.0, stride_sec=14.0, carryover_prob=0.0, max_mics_per_meeting=1, rng=rng
    )

    assert ns_train_spks.isdisjoint(ns_eval_spks), f"NOTSOFAR speaker leak: {ns_train_spks & ns_eval_spks}"
    assert ns_train_mids.isdisjoint(ns_eval_mids), f"NOTSOFAR meeting leak: {ns_train_mids & ns_eval_mids}"

    ns_eval_ov = [r for r in ns_eval_all if json.loads(r["meta"])["num_overlaps"] >= 1 and json.loads(r["meta"])["num_speakers"] >= 3]
    ns_eval_other = [r for r in ns_eval_all if json.loads(r["meta"])["num_overlaps"] == 0 or json.loads(r["meta"])["num_speakers"] < 3]
    rng.shuffle(ns_eval_ov)
    rng.shuffle(ns_eval_other)
    ns_eval_sel = ns_eval_ov[:160] + ns_eval_other[:40]

    ns_train_ov = [r for r in ns_train_all if json.loads(r["meta"])["num_overlaps"] >= 1]
    ns_train_cl = [r for r in ns_train_all if json.loads(r["meta"])["num_overlaps"] == 0]
    rng.shuffle(ns_train_ov)
    rng.shuffle(ns_train_cl)
    ns_train_sel = ns_train_ov[:3800] + ns_train_cl[:700]

    ami_train_all, _, _ = extract_ami_windows(
        args.ami_asr_dir, args.ami_diar_dir, "train", win_sec=20.0, stride_sec=10.0, carryover_prob=0.45, rng=rng, max_windows=0
    )
    ami_hard = [r for r in ami_train_all if json.loads(r["meta"])["num_overlaps"] >= 2 and json.loads(r["meta"])["num_speakers"] >= 3]
    rng.shuffle(ami_hard)
    ami_sel = ami_hard[:3000]

    libri_pool = load_librispeech_pool([args.libri_train_dir], max_utts_per_spk=35)
    libri_hard = synthesize_libri_overlap_rows(
        libri_pool, k_counts={3: 500, 4: 600, 5: 500, 6: 400}, rng=rng, split_tag="train_s2", perturb_max=0.08
    )
    gsm_rows = load_gsm8k_retention_rows(500, rng)

    s2_train = ns_train_sel + ami_sel + libri_hard + gsm_rows
    rng.shuffle(s2_train)

    long_rows = extract_long_meeting_evals(ns_eval_root, max_meetings=4, clip_sec=180.0)

    write_parquet_shards(s2_train, args.out_dir / "stage2_train", "train", shard_size=1000)
    write_parquet_shards(ns_eval_sel, args.out_dir / "notsofar_eval", "eval", shard_size=500)
    write_parquet_shards(long_rows, args.out_dir / "long_eval", "eval", shard_size=50)

    summary = {
        "stage2_train_rows": len(s2_train),
        "stage2_notsofar": len(ns_train_sel),
        "stage2_ami_hard": len(ami_sel),
        "stage2_libri_3to6spk": len(libri_hard),
        "stage2_gsm8k_retention": len(gsm_rows),
        "notsofar_eval_rows": len(ns_eval_sel),
        "long_eval_meetings": len(long_rows),
        "notsofar_train_speakers": len(ns_train_spks),
        "notsofar_eval_speakers": len(ns_eval_spks),
        "speaker_overlap_check": "PASS_ZERO_LEAK",
    }
    (args.out_dir / "stage2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
