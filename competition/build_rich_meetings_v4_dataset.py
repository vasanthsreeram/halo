"""Build v4 rich real-meeting speaker-disjoint training dataset (~25k rows, ~85% real far-field AMI SDM + NOTSOFAR).

Key improvements over build_clean_v3_dataset.py:
1. Adaptive utterance-boundary-snapped AMI SDM windows (10-22s): eliminates dropping 70% of overlapping AMI
   meetings to rigid 20s boundary cuts while guaranteeing ZERO cut utterances and ZERO train/test speaker overlap.
2. Multi-mic NOTSOFAR (max_mics=4, stride=6s, overlap-prioritized, up to 11,000 real windows) strictly from
   240825.1_train with strict speaker + meeting disjointness verified against 240825.1_eval_full_with_GT.
3. Optional --strip-tags mode (empirically selected) for AMI/NOTSOFAR filler markup hygiene.
4. Hard multi-speaker conversational LibriSpeech (1-6 spk) + 800 GSM8K general-retention rows.
"""

import argparse
import glob
import json
import random
import re
import sys
from pathlib import Path

import pyarrow.parquet as pq

from competition.build_clean_v3_dataset import (
    extract_word_exact_notsofar,
    load_gsm8k_retention,
    synthesize_conversational_libri_rows,
)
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
    write_parquet_shards,
)

TAG_RE = re.compile(r"\b(filllaugh|fill|laugh|unknown|inaudible)\b", re.IGNORECASE)


def _strip_tags_from_row(row: dict) -> dict:
    if not row.get("audios"):
        return row
    msgs = row["messages"]
    for m in msgs:
        if m["role"] == "assistant":
            out_lines = []
            for ln in m["content"].splitlines():
                mm = re.match(r"^(\[[^\]]+\]\s*<spk\d+>\s*)(.*)$", ln.strip())
                if mm:
                    body = re.sub(r"\s+", " ", TAG_RE.sub(" ", mm.group(2))).strip()
                    if body:
                        out_lines.append(mm.group(1) + body)
                elif ln.strip():
                    out_lines.append(ln.strip())
            if out_lines:
                m["content"] = "\n".join(out_lines)
    return row


def extract_adaptive_noncut_ami_windows(
    asr_dir: Path,
    diar_dir: Path,
    split: str,
    *,
    min_win_sec: float = 10.0,
    max_win_sec: float = 22.0,
    min_step_sec: float = 4.5,
    carryover_prob: float = 0.35,
    rng: random.Random,
) -> tuple[list[dict], set[str], set[str]]:
    """Snap window start/end to natural non-cut utterance boundaries so overlapping AMI speech is preserved."""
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
            utts = sorted(asr_by_meeting[mid], key=lambda u: (u["start"], u["end"]))
            for u in utts:
                seen_speakers.add(u["speaker"])
            if len(utts) < 2:
                continue

            aud_cell = table["audio"][row_idx].as_py()
            raw_bytes = aud_cell["bytes"] if isinstance(aud_cell, dict) else aud_cell
            wav = decode_flac_or_wav_bytes(raw_bytes)
            total_sec = wav.shape[0] / TARGET_SR

            def is_cut(t: float, cur_utts: list[dict] = utts) -> bool:
                return any(u["start"] < t - 0.25 and u["end"] > t + 0.30 for u in cur_utts)

            # Candidate clean boundary timestamps (utterance starts - 0.1s and ends + 0.1s that cut no utterance)
            clean_starts = sorted({max(0.0, round(u["start"] - 0.10, 2)) for u in utts if not is_cut(max(0.0, u["start"] - 0.10))})
            clean_ends = sorted({min(total_sec, round(u["end"] + 0.10, 2)) for u in utts if not is_cut(min(total_sec, u["end"] + 0.10))})

            prev_map: dict[str, int] | None = None
            prev_tail_lines: list[str] = []
            last_ws = -999.0

            for ws in clean_starts:
                if ws - last_ws < min_step_sec:
                    continue
                # Pick the longest clean end within [ws + min_win_sec, ws + max_win_sec]
                cands = [we for we in clean_ends if ws + min_win_sec <= we <= min(total_sec, ws + max_win_sec)]
                if not cands:
                    continue
                we = cands[-1]
                win_utts = [
                    {
                        "speaker": u["speaker"],
                        "start": max(0.0, u["start"] - ws),
                        "end": min(we - ws, u["end"] - ws),
                        "text": u["text"],
                    }
                    for u in utts
                    if u["start"] >= ws - 0.25 and u["end"] <= we + 0.25
                ]
                if len(win_utts) < 2:
                    prev_map = None
                    prev_tail_lines = []
                    continue

                use_carry = prev_map is not None and bool(prev_tail_lines) and (rng.random() < carryover_prob)
                prior_map = prev_map if use_carry else None
                target_text, cur_map, norm_segs = format_segments(win_utts, prior_spk_map=prior_map)
                if norm_segs and len(target_text) < 1150:
                    s0 = int(round(ws * TARGET_SR))
                    s1 = int(round(we * TARGET_SR))
                    clip = wav[s0:s1]
                    if clip.shape[0] >= TARGET_SR * 4:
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
                                        "win_start": round(ws, 2),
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
                        last_ws = ws
    return rows, seen_speakers, seen_meetings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--notsofar-dir", type=Path, required=True)
    parser.add_argument("--ami-asr-dir", type=Path, required=True)
    parser.add_argument("--ami-diar-dir", type=Path, required=True)
    parser.add_argument("--libri-train-dir", type=Path, required=True)
    parser.add_argument("--libri-eval-dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-ami", type=int, default=11000)
    parser.add_argument("--max-notsofar", type=int, default=11000)
    parser.add_argument("--strip-tags", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=2030)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    ami_tr_all, ami_tr_s, ami_tr_m = extract_adaptive_noncut_ami_windows(
        args.ami_asr_dir, args.ami_diar_dir, "train", rng=rng
    )
    _, ami_ev_s, ami_ev_m = extract_adaptive_noncut_ami_windows(
        args.ami_asr_dir, args.ami_diar_dir, "test", rng=rng
    )
    assert ami_tr_s.isdisjoint(ami_ev_s) and ami_tr_m.isdisjoint(ami_ev_m), "AMI leak!"

    ns_tr_root = args.notsofar_dir / "benchmark-datasets" / "train_set" / "240825.1_train"
    ns_ev_root = args.notsofar_dir / "benchmark-datasets" / "eval_set" / "240825.1_eval_full_with_GT"
    ns_tr_all, ns_tr_s, ns_tr_m = extract_word_exact_notsofar(
        ns_tr_root, "train", win_sec=20.0, stride_sec=6.0, carryover_prob=0.35, max_mics=4, rng=rng
    )
    _, ns_ev_s, ns_ev_m = extract_word_exact_notsofar(
        ns_ev_root, "eval", win_sec=20.0, stride_sec=14.0, carryover_prob=0.0, max_mics=1, rng=rng
    )
    assert ns_tr_s.isdisjoint(ns_ev_s) and ns_tr_m.isdisjoint(ns_ev_m), "NOTSOFAR leak!"

    libri_tr_pool = load_librispeech_pool([args.libri_train_dir], max_utts_per_spk=35)
    libri_ev_pool = load_librispeech_pool(args.libri_eval_dirs, max_utts_per_spk=25)
    assert set(libri_tr_pool).isdisjoint(set(libri_ev_pool)), "LibriSpeech leak!"

    # Prioritize overlapping / multi-speaker real meetings while retaining clean single-speaker diversity
    def select_real(rows: list[dict], cap: int) -> list[dict]:
        ov = [r for r in rows if json.loads(r["meta"])["num_overlaps"] >= 1]
        cl = [r for r in rows if json.loads(r["meta"])["num_overlaps"] == 0]
        rng.shuffle(ov)
        rng.shuffle(cl)
        ov_cap = min(len(ov), int(cap * 0.80))
        cl_cap = min(len(cl), cap - ov_cap)
        sel = ov[:ov_cap] + cl[:cl_cap]
        if len(sel) < cap and len(ov) > ov_cap:
            sel += ov[ov_cap : ov_cap + (cap - len(sel))]
        return sel

    ami_sel = select_real(ami_tr_all, args.max_ami)
    ns_sel = select_real(ns_tr_all, args.max_notsofar)
    libri_sel = synthesize_conversational_libri_rows(
        libri_tr_pool,
        k_counts={1: 400, 2: 800, 3: 900, 4: 700, 5: 500, 6: 300},
        rng=rng,
        split_tag="train_v4_rich",
        perturb_max=0.06,
    )
    gsm_rows = load_gsm8k_retention(800, rng)

    train_rows = ami_sel + ns_sel + libri_sel + gsm_rows
    if args.strip_tags:
        train_rows = [_strip_tags_from_row(r) for r in train_rows]
    rng.shuffle(train_rows)

    write_parquet_shards(train_rows, args.out_dir / "train", "train", shard_size=1000)

    summary = {
        "train_rows": len(train_rows),
        "train_ami_adaptive_pool": len(ami_tr_all),
        "train_ami_selected": len(ami_sel),
        "train_notsofar_4mic_pool": len(ns_tr_all),
        "train_notsofar_selected": len(ns_sel),
        "train_libri": len(libri_sel),
        "train_gsm8k": len(gsm_rows),
        "strip_tags": args.strip_tags,
        "speaker_overlap_check": "PASS_ZERO_LEAK",
    }
    (args.out_dir / "summary_v4_rich.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
