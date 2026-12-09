"""Build speaker-disjoint real-meeting (AMI SDM) and high-overlap (LibriSpeech) audio SFT datasets for Halo."""

import argparse
import glob
import io
import json
import math
import random
import re
import subprocess
import sys
import wave
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.io import wavfile
from scipy.signal import resample_poly

try:
    import soundfile as sf
except ImportError:
    sf = None

TARGET_SR = 16000

BASE_PROMPT = (
    "Transcribe and diarize this audio clip with overlapping speech. "
    "Output one line per utterance in chronological start-time order using exact format: "
    "[MM.m-MM.m] <spkN> transcript text\n"
    "Assign speaker labels <spk1>, <spk2>, ... in order of first appearance."
)

CARRYOVER_PROMPT_TMPL = (
    "Continue transcribing and diarizing this meeting clip with overlapping speech. "
    "Keep speaker labels consistent with the preceding context:\n"
    "{prior_context}\n\n"
    "Output one line per utterance in this clip using exact format: "
    "[MM.m-MM.m] <spkN> transcript text"
)


def normalize_text(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9'\s]", " ", (text or "").lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def encode_pcm16_wav(waveform: np.ndarray, sr: int = TARGET_SR) -> bytes:
    pcm = np.clip(waveform * 32767.0, -32768.0, 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sr)
        handle.writeframes(pcm.tobytes())
    return buf.getvalue()


def decode_audio_bytes_to_16k(raw_bytes: bytes) -> np.ndarray:
    try:
        sr, arr = wavfile.read(io.BytesIO(raw_bytes))
    except Exception:
        with wave.open(io.BytesIO(raw_bytes), "rb") as handle:
            sr = handle.getframerate()
            ch = handle.getnchannels()
            frames = handle.readframes(handle.getnframes())
        arr = np.frombuffer(frames, dtype="<i2")
        if ch > 1:
            arr = arr.reshape(-1, ch)
    arr = np.asarray(arr)
    if arr.dtype.kind in ("i", "u"):
        arr = arr.astype(np.float32) / float(np.iinfo(arr.dtype).max)
    else:
        arr = arr.astype(np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if sr != TARGET_SR and arr.size > 0:
        g = math.gcd(int(sr), TARGET_SR)
        arr = resample_poly(arr, TARGET_SR // g, int(sr) // g).astype(np.float32)
    return np.ascontiguousarray(arr, dtype=np.float32)


def decode_flac_or_wav_bytes(raw_bytes: bytes) -> np.ndarray:
    if sf is not None:
        arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        if sr != TARGET_SR and arr.size > 0:
            g = math.gcd(int(sr), TARGET_SR)
            arr = resample_poly(arr, TARGET_SR // g, int(sr) // g).astype(np.float32)
        return np.ascontiguousarray(arr, dtype=np.float32)
    if raw_bytes[:4] == b"RIFF":
        return decode_audio_bytes_to_16k(raw_bytes)
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "wav", "-ar", str(TARGET_SR), "-ac", "1", "pipe:1"],
        input=raw_bytes,
        capture_output=True,
        check=True,
    )
    return decode_audio_bytes_to_16k(proc.stdout)


def format_segments(segments: list[dict], prior_spk_map: dict[str, int] | None = None) -> tuple[str, dict[str, int], list[dict]]:
    spk_map = dict(prior_spk_map) if prior_spk_map else {}
    next_id = max(spk_map.values(), default=0) + 1
    lines = []
    norm_segs = []
    for seg in sorted(segments, key=lambda s: (s["start"], s["end"])):
        txt = normalize_text(seg["text"])
        if not txt:
            continue
        raw_spk = seg["speaker"]
        if raw_spk not in spk_map:
            spk_map[raw_spk] = next_id
            next_id += 1
        sid = spk_map[raw_spk]
        s0 = max(0.0, float(seg["start"]))
        s1 = max(s0 + 0.1, float(seg["end"]))
        lines.append(f"[{s0:04.1f}-{s1:04.1f}] <spk{sid}> {txt}")
        norm_segs.append({"start": round(s0, 2), "end": round(s1, 2), "speaker": f"spk{sid}", "text": txt})
    return "\n".join(lines), spk_map, norm_segs


def count_overlaps(segments: list[dict]) -> int:
    ordered = sorted(segments, key=lambda s: s["start"])
    overlaps = 0
    for i in range(len(ordered)):
        for j in range(i + 1, len(ordered)):
            if ordered[j]["start"] >= ordered[i]["end"]:
                break
            if ordered[j]["speaker"] != ordered[i]["speaker"]:
                overlaps += 1
    return overlaps


def load_ami_asr_by_meeting(asr_dir: Path, split: str) -> dict[str, list[dict]]:
    files = sorted(glob.glob(str(asr_dir / f"{split}-*.parquet")))
    by_meeting: dict[str, list[dict]] = defaultdict(list)
    for fpath in files:
        table = pq.read_table(fpath, columns=["meeting_id", "speaker_id", "begin_time", "end_time", "text"])
        for mid, spk, t0, t1, txt in zip(
            table["meeting_id"].to_pylist(),
            table["speaker_id"].to_pylist(),
            table["begin_time"].to_pylist(),
            table["end_time"].to_pylist(),
            table["text"].to_pylist(),
            strict=True,
        ):
            clean = normalize_text(txt)
            if clean and t1 > t0:
                by_meeting[mid].append({"speaker": str(spk), "start": float(t0), "end": float(t1), "text": clean})
    for mid in by_meeting:
        by_meeting[mid].sort(key=lambda s: (s["start"], s["end"]))
    return dict(by_meeting)


def match_diar_row_to_meeting(
    row_speakers: list[str],
    row_starts: list[float],
    asr_by_meeting: dict[str, list[dict]],
    used_meetings: set[str],
) -> str | None:
    row_spk_set = set(row_speakers)
    best_mid = None
    best_score = -1.0
    sample_starts = {round(float(x), 1) for x in row_starts[:80]}
    for mid, utts in asr_by_meeting.items():
        if mid in used_meetings:
            continue
        m_spks = {u["speaker"] for u in utts}
        if not row_spk_set.issubset(m_spks) and len(row_spk_set & m_spks) < max(1, len(row_spk_set) - 1):
            continue
        m_starts = {round(u["start"], 1) for u in utts[:120]}
        overlap = len(sample_starts & m_starts) / max(1, len(sample_starts))
        score = overlap + 0.1 * (len(row_spk_set & m_spks) / max(1, len(row_spk_set | m_spks)))
        if score > best_score:
            best_score = score
            best_mid = mid
    return best_mid if best_score > 0.25 else None


def extract_ami_windows(
    asr_dir: Path,
    diar_dir: Path,
    split: str,
    win_sec: float,
    stride_sec: float,
    carryover_prob: float,
    rng: random.Random,
    max_windows: int,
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
                                            "source": "ami_sdm",
                                            "split": split,
                                            "meeting_id": mid,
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
        if max_windows > 0 and len(rows) >= max_windows * 2:
            break
    return rows, seen_speakers, seen_meetings


def load_librispeech_pool(
    parquet_dirs: list[Path], max_utts_per_spk: int = 35, max_workers: int = 16
) -> dict[str, list[tuple[np.ndarray, str]]]:
    candidates: list[tuple[str, bytes, str]] = []
    seen_per_spk: dict[str, int] = defaultdict(int)
    for d in parquet_dirs:
        if not d.exists():
            continue
        for fpath in sorted(d.glob("*.parquet")):
            table = pq.read_table(fpath, columns=["speaker_id", "audio", "text"])
            for spk_raw, aud, txt in zip(
                table["speaker_id"].to_pylist(),
                table["audio"].to_pylist(),
                table["text"].to_pylist(),
                strict=True,
            ):
                spk = str(spk_raw)
                if seen_per_spk[spk] >= max_utts_per_spk:
                    continue
                clean = normalize_text(txt)
                if not clean or len(clean.split()) < 3:
                    continue
                raw_bytes = aud["bytes"] if isinstance(aud, dict) else aud
                candidates.append((spk, raw_bytes, clean))
                seen_per_spk[spk] += 1

    def decode_one(item: tuple[str, bytes, str]) -> tuple[str, np.ndarray, str] | None:
        spk, raw_bytes, clean = item
        wav = decode_flac_or_wav_bytes(raw_bytes)
        dur = wav.shape[0] / TARGET_SR
        if 1.5 <= dur <= 7.5:
            return spk, wav, clean
        return None

    pool: dict[str, list[tuple[np.ndarray, str]]] = defaultdict(list)
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for res in ex.map(decode_one, candidates):
            if res is not None:
                spk, wav, clean = res
                pool[spk].append((wav, clean))
    return {k: v for k, v in pool.items() if v}


def speed_perturb_1d(wav: np.ndarray, factor: float) -> np.ndarray:
    if abs(factor - 1.0) < 1e-3:
        return wav
    new_len = max(16, int(round(wav.shape[0] / factor)))
    src_x = np.linspace(0.0, wav.shape[0] - 1, new_len, dtype=np.float32)
    return np.interp(src_x, np.arange(wav.shape[0], dtype=np.float32), wav).astype(np.float32)


def synthesize_libri_overlap_rows(
    pool: dict[str, list[tuple[np.ndarray, str]]],
    k_counts: dict[int, int],
    rng: random.Random,
    split_tag: str,
    perturb_max: float = 0.08,
) -> list[dict]:
    speakers = sorted(pool.keys())
    rows = []
    for k, count in sorted(k_counts.items()):
        for idx in range(count):
            chosen = rng.sample(speakers, k)
            raw_turns = []
            cursor = 0.0
            for s_idx, spk in enumerate(chosen):
                wav, txt = rng.choice(pool[spk])
                if perturb_max > 0.0:
                    wav = speed_perturb_1d(wav, rng.uniform(1.0 - perturb_max, 1.0 + perturb_max))
                dur = wav.shape[0] / TARGET_SR
                start = rng.uniform(0.0, 0.3) if s_idx == 0 else max(0.0, cursor + rng.uniform(0.3, 1.8))
                raw_turns.append((spk, wav, txt, start, start + dur))
                cursor = start
            if k <= 4 and rng.random() < 0.45:
                spk = rng.choice(chosen)
                wav, txt = rng.choice(pool[spk])
                if perturb_max > 0.0:
                    wav = speed_perturb_1d(wav, rng.uniform(1.0 - perturb_max, 1.0 + perturb_max))
                dur = wav.shape[0] / TARGET_SR
                start = max(0.0, cursor + rng.uniform(0.6, 2.2))
                raw_turns.append((spk, wav, txt, start, start + dur))

            max_end = min(22.0, max(t[4] for t in raw_turns) + 0.3)
            total_samples = int(round(max_end * TARGET_SR))
            mix = np.zeros(total_samples, dtype=np.float32)
            segs = []
            for spk, wav, txt, t0, _t1 in raw_turns:
                if t0 >= max_end - 0.5:
                    continue
                s0 = int(round(t0 * TARGET_SR))
                usable = min(wav.shape[0], total_samples - s0)
                if usable < int(0.8 * TARGET_SR):
                    continue
                seg = wav[:usable]
                rms = float(np.sqrt(np.mean(seg * seg)) + 1e-8)
                gain = 0.08 * (10.0 ** (rng.uniform(-5.0, 5.0) / 20.0))
                mix[s0 : s0 + usable] += seg * (gain / rms)
                segs.append({"speaker": spk, "start": t0, "end": (s0 + usable) / TARGET_SR, "text": txt})

            peak = float(np.max(np.abs(mix)) + 1e-8)
            if peak > 0.92:
                mix = mix * (0.92 / peak)

            target_text, _, norm_segs = format_segments(segs)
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
                            "meeting_id": f"libri_{split_tag}_{k}spk_{idx:05d}",
                            "duration_sec": round(total_samples / TARGET_SR, 2),
                            "num_speakers": len({s["speaker"] for s in norm_segs}),
                            "num_overlaps": count_overlaps(norm_segs),
                            "carryover": False,
                            "segments": norm_segs,
                        }
                    ),
                }
            )
    return rows


def write_parquet_shards(rows: list[dict], out_dir: Path, prefix: str, shard_size: int = 1000) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    schema = pa.schema(
        [
            ("messages", pa.string()),
            ("audios", pa.list_(pa.binary())),
            ("meta", pa.string()),
        ]
    )
    for start in range(0, len(rows), shard_size):
        chunk = rows[start : start + shard_size]
        table = pa.table(
            {
                "messages": [json.dumps(r["messages"]) for r in chunk],
                "audios": [r["audios"] for r in chunk],
                "meta": [r["meta"] for r in chunk],
            },
            schema=schema,
        )
        shard_idx = start // shard_size
        out_path = out_dir / f"{prefix}-{shard_idx:05d}.parquet"
        pq.write_table(table, out_path, compression="zstd")
        written.append(out_path)
    return written


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ami-asr-dir", type=Path, required=True)
    parser.add_argument("--ami-diar-dir", type=Path, required=True)
    parser.add_argument("--libri-train-dir", type=Path, required=True)
    parser.add_argument("--libri-eval-dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--ami-train-target", type=int, default=7500)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    rng = random.Random(args.seed)

    ami_train_all, ami_train_spks, ami_train_mids = extract_ami_windows(
        args.ami_asr_dir, args.ami_diar_dir, "train", win_sec=20.0, stride_sec=10.0, carryover_prob=0.40, rng=rng, max_windows=0
    )
    ami_test_all, ami_test_spks, ami_test_mids = extract_ami_windows(
        args.ami_asr_dir, args.ami_diar_dir, "test", win_sec=20.0, stride_sec=12.0, carryover_prob=0.0, rng=rng, max_windows=0
    )

    assert ami_train_spks.isdisjoint(ami_test_spks), f"AMI speaker leak: {ami_train_spks & ami_test_spks}"
    assert ami_train_mids.isdisjoint(ami_test_mids), f"AMI meeting leak: {ami_train_mids & ami_test_mids}"

    ami_train_ov = [r for r in ami_train_all if json.loads(r["meta"])["num_overlaps"] >= 1]
    ami_train_clean = [r for r in ami_train_all if json.loads(r["meta"])["num_overlaps"] == 0]
    rng.shuffle(ami_train_ov)
    rng.shuffle(ami_train_clean)
    n_ov = min(len(ami_train_ov), int(args.ami_train_target * 0.72))
    n_cl = min(len(ami_train_clean), args.ami_train_target - n_ov)
    ami_train_sel = ami_train_ov[:n_ov] + ami_train_clean[:n_cl]

    ami_test_ov = [r for r in ami_test_all if json.loads(r["meta"])["num_overlaps"] >= 1 and json.loads(r["meta"])["num_speakers"] >= 2]
    rng.shuffle(ami_test_ov)
    eval_ami_ov = ami_test_ov[:120]
    used_eval_keys = {(json.loads(r["meta"])["meeting_id"], json.loads(r["meta"])["win_start"]) for r in eval_ami_ov}
    ami_test_rest = [
        r for r in ami_test_all if (json.loads(r["meta"])["meeting_id"], json.loads(r["meta"])["win_start"]) not in used_eval_keys
    ]
    rng.shuffle(ami_test_rest)
    eval_ami_all = ami_test_rest[:80]

    libri_train_pool = load_librispeech_pool([args.libri_train_dir], max_utts_per_spk=35)
    libri_eval_pool = load_librispeech_pool(args.libri_eval_dirs, max_utts_per_spk=25)
    assert set(libri_train_pool).isdisjoint(set(libri_eval_pool)), "LibriSpeech speaker leak!"

    libri_train_rows = synthesize_libri_overlap_rows(
        libri_train_pool,
        k_counts={1: 1000, 2: 1400, 3: 1400, 4: 1000, 5: 800, 6: 400},
        rng=rng,
        split_tag="train",
        perturb_max=0.08,
    )
    libri_eval_rows = synthesize_libri_overlap_rows(
        libri_eval_pool,
        k_counts={2: 25, 3: 25, 4: 25, 5: 25},
        rng=rng,
        split_tag="test",
        perturb_max=0.0,
    )

    train_rows = ami_train_sel + libri_train_rows
    rng.shuffle(train_rows)
    eval_rows = eval_ami_ov + eval_ami_all + libri_eval_rows

    train_shards = write_parquet_shards(train_rows, args.out_dir / "train", "train", shard_size=1000)
    eval_shards = write_parquet_shards(eval_rows, args.out_dir / "eval", "eval", shard_size=500)

    summary = {
        "train_rows": len(train_rows),
        "train_ami_sdm": len(ami_train_sel),
        "train_ami_overlap": n_ov,
        "train_libri": len(libri_train_rows),
        "train_shards": len(train_shards),
        "eval_rows": len(eval_rows),
        "eval_ami_overlap": len(eval_ami_ov),
        "eval_ami_general": len(eval_ami_all),
        "eval_libri_overlap": len(libri_eval_rows),
        "eval_shards": len(eval_shards),
        "ami_train_speakers": len(ami_train_spks),
        "ami_test_speakers": len(ami_test_spks),
        "libri_train_speakers": len(libri_train_pool),
        "libri_eval_speakers": len(libri_eval_pool),
        "speaker_overlap_check": "PASS_ZERO_LEAK",
    }
    (args.out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
