"""Build 100% boundary-clean speaker-disjoint v3 datasets (word-exact NOTSOFAR + strict AMI SDM + LibriSpeech + GSM8K)."""

import argparse
import glob
import json
import random
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from competition.build_diar_dataset import (
    BASE_PROMPT,
    CARRYOVER_PROMPT_TMPL,
    TARGET_SR,
    count_overlaps,
    decode_flac_or_wav_bytes,
    encode_pcm16_wav,
    format_segments,
    load_ami_asr_by_meeting,
    load_librispeech_pool,
    match_diar_row_to_meeting,
    normalize_text,
    speed_perturb_1d,
    write_parquet_shards,
)


def synthesize_conversational_libri_rows(
    pool: dict[str, list[tuple[np.ndarray, str]]],
    k_counts: dict[int, int],
    rng: random.Random,
    split_tag: str,
    perturb_max: float = 0.06,
    max_clip_sec: float = 24.0,
) -> list[dict]:
    speakers = sorted(pool.keys())
    rows = []
    for k, count in sorted(k_counts.items()):
        made = 0
        attempts = 0
        while made < count and attempts < count * 5:
            attempts += 1
            chosen = rng.sample(speakers, k)
            max_sim = 2 if k <= 4 else 3
            raw_turns: list[tuple[str, np.ndarray, str, float, float]] = []
            last_end_by_spk: dict[str, float] = {}

            turn_plan = list(chosen)
            if k <= 3 and rng.random() < 0.55:
                turn_plan.append(rng.choice(chosen))

            prev_start = 0.0
            prev_end = 0.0
            for t_idx, spk in enumerate(turn_plan):
                cands = [u for u in pool[spk] if 1.5 <= u[0].shape[0] / TARGET_SR <= (5.2 if k >= 4 else 6.8)]
                wav, txt = rng.choice(cands if cands else pool[spk])
                if perturb_max > 0.0:
                    wav = speed_perturb_1d(wav, rng.uniform(1.0 - perturb_max, 1.0 + perturb_max))
                dur = wav.shape[0] / TARGET_SR

                if t_idx == 0:
                    start = rng.uniform(0.05, 0.35)
                else:
                    do_overlap = (k >= 2) and (rng.random() < (0.78 if t_idx < k else 0.55))
                    if do_overlap:
                        ov = rng.uniform(0.6, min(2.4, max(0.7, (prev_end - prev_start) * 0.65)))
                        start = max(prev_start + 0.4, prev_end - ov)
                    else:
                        start = prev_end + rng.uniform(0.1, 0.5)

                if spk in last_end_by_spk:
                    start = max(start, last_end_by_spk[spk] + 0.4)

                while sum(1 for t in raw_turns if t[3] <= start < t[4]) >= max_sim:
                    earliest = min(t[4] for t in raw_turns if t[3] <= start < t[4])
                    start = earliest + 0.15

                if start + dur > max_clip_sec - 0.15:
                    if t_idx < k:
                        continue
                    break

                end = start + dur
                raw_turns.append((spk, wav, txt, start, end))
                last_end_by_spk[spk] = end
                prev_start, prev_end = start, end

            actual_spks = {t[0] for t in raw_turns}
            if len(actual_spks) != k:
                continue

            total_sec = max(t[4] for t in raw_turns) + 0.25
            total_samples = int(round(total_sec * TARGET_SR))
            mix = np.zeros(total_samples, dtype=np.float32)
            segs = []
            for spk, wav, txt, t0, t1 in raw_turns:
                s0 = int(round(t0 * TARGET_SR))
                s1 = min(total_samples, s0 + wav.shape[0])
                seg = wav[: s1 - s0]
                rms = float(np.sqrt(np.mean(seg * seg)) + 1e-8)
                gain = 0.08 * (10.0 ** (rng.uniform(-3.5, 3.5) / 20.0))
                mix[s0:s1] += seg * (gain / rms)
                segs.append({"speaker": spk, "start": round(t0, 2), "end": round(t1, 2), "text": txt})

            peak = float(np.max(np.abs(mix)) + 1e-8)
            if peak > 0.92:
                mix = mix * (0.92 / peak)

            target_text, _spk_map, norm_segs = format_segments(segs)
            if not norm_segs:
                continue
            rows.append(
                {
                    "messages": [
                        {"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": BASE_PROMPT}]},
                        {"role": "assistant", "content": target_text},
                    ],
                    "audios": [encode_pcm16_wav(mix)],
                    "meta": json.dumps(
                        {
                            "source": f"libri_{k}spk",
                            "split": split_tag,
                            "meeting_id": f"libri_conv_{split_tag}_k{k}_{made:05d}",
                            "win_start": 0.0,
                            "duration_sec": round(total_samples / TARGET_SR, 2),
                            "num_speakers": len({s["speaker"] for s in norm_segs}),
                            "num_overlaps": count_overlaps(norm_segs),
                            "carryover": False,
                            "segments": norm_segs,
                        }
                    ),
                }
            )
            made += 1
    return rows


def extract_strict_ami_windows(
    asr_dir: Path,
    diar_dir: Path,
    split: str,
    *,
    win_sec: float,
    stride_sec: float,
    carryover_prob: float,
    rng: random.Random,
) -> tuple[list[dict], set[str], set[str]]:
    asr_by_meeting = load_ami_asr_by_meeting(asr_dir, split)
    diar_files = sorted(glob.glob(str(diar_dir / f"{split}-*.parquet")))
    used_meetings: set[str] = set()
    rows: list[dict] = []
    seen_speakers: set[str] = set()
    seen_meetings: set[str] = set()

    for fpath in diar_files:
        table = pq.read_table(fpath, columns=["audio", "timestamps_start", "speakers"])
        for row_idx in range(len(table)):
            spks = table["speakers"][row_idx].as_py()
            starts = table["timestamps_start"][row_idx].as_py()
            mid = match_diar_row_to_meeting(spks, starts, asr_by_meeting, used_meetings)
            if mid is None:
                continue
            used_meetings.add(mid)
            seen_meetings.add(mid)
            utts = asr_by_meeting[mid]
            for u in utts:
                seen_speakers.add(u["speaker"])

            aud_cell = table["audio"][row_idx].as_py()
            raw_bytes = aud_cell["bytes"] if isinstance(aud_cell, dict) else aud_cell
            wav = decode_flac_or_wav_bytes(raw_bytes)
            total_sec = wav.shape[0] / TARGET_SR

            prev_map: dict[str, int] | None = None
            prev_tail_lines: list[str] = []
            win_start = 0.0
            while win_start + 5.0 < total_sec:
                win_end = min(total_sec, win_start + win_sec)
                has_boundary_cut = any(
                    (u["start"] < win_start - 0.25 and u["end"] > win_start + 0.35)
                    or (u["start"] < win_end - 0.35 and u["end"] > win_end + 0.25)
                    for u in utts
                )
                if has_boundary_cut:
                    win_start += stride_sec
                    prev_map = None
                    prev_tail_lines = []
                    continue
                win_utts = [
                    {
                        "speaker": u["speaker"],
                        "start": max(0.0, u["start"] - win_start),
                        "end": min(win_end - win_start, u["end"] - win_start),
                        "text": u["text"],
                    }
                    for u in utts
                    if u["start"] >= win_start - 0.25 and u["end"] <= win_end + 0.25
                ]
                if len(win_utts) >= 2:
                    use_carry = prev_map is not None and bool(prev_tail_lines) and (rng.random() < carryover_prob)
                    prior_map = prev_map if use_carry else None
                    target_text, cur_map, norm_segs = format_segments(win_utts, prior_spk_map=prior_map)
                    if norm_segs and len(target_text) < 1100:
                        s0 = int(round(win_start * TARGET_SR))
                        s1 = int(round(win_end * TARGET_SR))
                        clip = wav[s0:s1]
                        if clip.shape[0] >= TARGET_SR * 3:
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
                                            "source": "ami_sdm",
                                            "split": split,
                                            "meeting_id": mid,
                                            "win_start": round(win_start, 2),
                                            "duration_sec": round(clip.shape[0] / TARGET_SR, 2),
                                            "num_speakers": len({s["speaker"] for s in norm_segs}),
                                            "num_overlaps": count_overlaps(norm_segs),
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


def extract_word_exact_notsofar(
    root: Path,
    split_tag: str,
    *,
    win_sec: float,
    stride_sec: float,
    carryover_prob: float,
    max_mics: int,
    rng: random.Random,
) -> tuple[list[dict], set[str], set[str]]:
    rows: list[dict] = []
    seen_speakers: set[str] = set()
    seen_meetings: set[str] = set()

    for gt_p in sorted(glob.glob(str(root / "**" / "gt_transcription.json"), recursive=True)):
        gt_path = Path(gt_p)
        mtg_dir = gt_path.parent
        mid = mtg_dir.name
        raw_utts = json.loads(gt_path.read_text(encoding="utf-8"))
        utts = []
        for u in raw_utts:
            spk = str(u.get("speaker_id", "")).strip()
            if not spk:
                continue
            seen_speakers.add(spk)
            wt = u.get("word_timing") or []
            if wt:
                words = [(normalize_text(w[0]), float(w[1]), float(w[2])) for w in wt if len(w) >= 3 and normalize_text(w[0])]
                if words:
                    utts.append({"speaker": spk, "words": words})
            else:
                txt = normalize_text(u.get("text", ""))
                t0, t1 = float(u.get("start_time", 0.0)), float(u.get("end_time", 0.0))
                if txt and t1 > t0:
                    utts.append({"speaker": spk, "words": [(txt, t0, t1)]})
        if not utts:
            continue
        seen_meetings.add(mid)

        for wp in sorted(glob.glob(str(mtg_dir / "sc_*" / "ch0.wav")))[:max_mics]:
            wav_path = Path(wp)
            mic_name = wav_path.parent.name
            wav = decode_flac_or_wav_bytes(wav_path.read_bytes())
            total_s = wav.shape[0] / TARGET_SR
            prev_map: dict[str, int] | None = None
            prev_tail_lines: list[str] = []
            ws = 0.0
            while ws + 5.0 < total_s:
                we = min(total_s, ws + win_sec)
                w_utts = []
                for u in utts:
                    in_w = [(w, t0, t1) for (w, t0, t1) in u["words"] if t0 >= ws - 0.05 and t1 <= we + 0.05]
                    if in_w:
                        w_utts.append(
                            {
                                "speaker": u["speaker"],
                                "start": max(0.0, in_w[0][1] - ws),
                                "end": min(we - ws, in_w[-1][2] - ws),
                                "text": " ".join(x[0] for x in in_w),
                            }
                        )
                if len(w_utts) >= 2:
                    use_carry = prev_map is not None and bool(prev_tail_lines) and (rng.random() < carryover_prob)
                    prior_map = prev_map if use_carry else None
                    tgt, cur_map, norm = format_segments(w_utts, prior_spk_map=prior_map)
                    if norm and len(tgt) < 1100:
                        clip = wav[int(round(ws * TARGET_SR)) : int(round(we * TARGET_SR))]
                        if clip.shape[0] >= TARGET_SR * 3:
                            prompt = (
                                CARRYOVER_PROMPT_TMPL.format(prior_context="\n".join(prev_tail_lines[-3:]))
                                if use_carry
                                else BASE_PROMPT
                            )
                            rows.append(
                                {
                                    "messages": [
                                        {"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": prompt}]},
                                        {"role": "assistant", "content": tgt},
                                    ],
                                    "audios": [encode_pcm16_wav(clip)],
                                    "meta": json.dumps(
                                        {
                                            "source": "notsofar_sc",
                                            "split": split_tag,
                                            "meeting_id": f"{mid}_{mic_name}",
                                            "win_start": round(ws, 2),
                                            "duration_sec": round(clip.shape[0] / TARGET_SR, 2),
                                            "num_speakers": len({x["speaker"] for x in norm}),
                                            "num_overlaps": count_overlaps(norm),
                                            "carryover": use_carry,
                                            "segments": norm,
                                        }
                                    ),
                                }
                            )
                            prev_map = cur_map
                            prev_tail_lines = tgt.splitlines()[-3:]
                else:
                    prev_map = None
                    prev_tail_lines = []
                ws += stride_sec
    return rows, seen_speakers, seen_meetings


def load_gsm8k_retention(limit: int, rng: random.Random) -> list[dict]:
    parquet_path = hf_hub_download("openai/gsm8k", "main/train-00000-of-00001.parquet", repo_type="dataset")
    table = pq.read_table(parquet_path, columns=["question", "answer"])
    questions = table["question"].to_pylist()
    answers = table["answer"].to_pylist()
    indices = list(range(len(questions)))
    rng.shuffle(indices)
    return [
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
        for idx in indices[:limit]
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--notsofar-dir", type=Path, required=True)
    parser.add_argument("--ami-asr-dir", type=Path, required=True)
    parser.add_argument("--ami-diar-dir", type=Path, required=True)
    parser.add_argument("--libri-train-dir", type=Path, required=True)
    parser.add_argument("--libri-eval-dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2028)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    ami_tr_all, ami_tr_s, ami_tr_m = extract_strict_ami_windows(
        args.ami_asr_dir, args.ami_diar_dir, "train", win_sec=20.0, stride_sec=6.0, carryover_prob=0.35, rng=rng
    )
    ami_ev_all, ami_ev_s, ami_ev_m = extract_strict_ami_windows(
        args.ami_asr_dir, args.ami_diar_dir, "test", win_sec=20.0, stride_sec=8.0, carryover_prob=0.0, rng=rng
    )
    assert ami_tr_s.isdisjoint(ami_ev_s) and ami_tr_m.isdisjoint(ami_ev_m), "AMI leak!"

    ns_tr_root = args.notsofar_dir / "benchmark-datasets" / "train_set" / "240825.1_train"
    ns_ev_root = args.notsofar_dir / "benchmark-datasets" / "eval_set" / "240825.1_eval_full_with_GT"
    ns_tr_all, ns_tr_s, ns_tr_m = extract_word_exact_notsofar(
        ns_tr_root, "train", win_sec=20.0, stride_sec=10.0, carryover_prob=0.35, max_mics=2, rng=rng
    )
    ns_ev_all, ns_ev_s, ns_ev_m = extract_word_exact_notsofar(
        ns_ev_root, "eval", win_sec=20.0, stride_sec=14.0, carryover_prob=0.0, max_mics=1, rng=rng
    )
    assert ns_tr_s.isdisjoint(ns_ev_s) and ns_tr_m.isdisjoint(ns_ev_m), "NOTSOFAR leak!"

    libri_tr_pool = load_librispeech_pool([args.libri_train_dir], max_utts_per_spk=35)
    libri_ev_pool = load_librispeech_pool(args.libri_eval_dirs, max_utts_per_spk=25)
    assert set(libri_tr_pool).isdisjoint(set(libri_ev_pool)), "LibriSpeech leak!"

    rng.shuffle(ami_tr_all)
    rng.shuffle(ns_tr_all)
    ami_tr_sel = ami_tr_all[:5500]
    ns_tr_sel = ns_tr_all[:4500]
    libri_tr_rows = synthesize_conversational_libri_rows(
        libri_tr_pool, k_counts={1: 800, 2: 1200, 3: 1200, 4: 800, 5: 500, 6: 250}, rng=rng, split_tag="train_v3", perturb_max=0.06
    )
    gsm_rows = load_gsm8k_retention(500, rng)

    train_rows = ami_tr_sel + ns_tr_sel + libri_tr_rows + gsm_rows
    rng.shuffle(train_rows)

    ami_ev_ov = [r for r in ami_ev_all if json.loads(r["meta"])["num_overlaps"] >= 1]
    ami_ev_cl = [r for r in ami_ev_all if json.loads(r["meta"])["num_overlaps"] == 0]
    rng.shuffle(ami_ev_ov)
    rng.shuffle(ami_ev_cl)
    eval_ami = ami_ev_ov[:70]
    eval_ami += ami_ev_cl[: 100 - len(eval_ami)]

    ns_ev_ov = [r for r in ns_ev_all if json.loads(r["meta"])["num_overlaps"] >= 1]
    ns_ev_cl = [r for r in ns_ev_all if json.loads(r["meta"])["num_overlaps"] == 0]
    rng.shuffle(ns_ev_ov)
    rng.shuffle(ns_ev_cl)
    eval_ns = ns_ev_ov[:100]
    if len(eval_ns) < 100:
        eval_ns += ns_ev_cl[: 100 - len(eval_ns)]

    eval_libri = synthesize_conversational_libri_rows(
        libri_ev_pool, k_counts={2: 25, 3: 25, 4: 25, 5: 25}, rng=rng, split_tag="test_v3", perturb_max=0.0
    )
    eval_rows = eval_ami + eval_ns + eval_libri

    write_parquet_shards(train_rows, args.out_dir / "train", "train", shard_size=1000)
    write_parquet_shards(eval_rows, args.out_dir / "eval", "test", shard_size=500)

    summary = {
        "train_rows": len(train_rows),
        "train_ami_strict": len(ami_tr_sel),
        "train_notsofar_word_exact": len(ns_tr_sel),
        "train_libri": len(libri_tr_rows),
        "train_gsm8k": len(gsm_rows),
        "eval_rows": len(eval_rows),
        "eval_ami_strict": len(eval_ami),
        "eval_notsofar_word_exact": len(eval_ns),
        "eval_libri": len(eval_libri),
        "speaker_overlap_check": "PASS_ZERO_LEAK",
    }
    (args.out_dir / "summary_v3.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
