# Submission

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-E2B-it`
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: `modal`
- Team lead: `@vasanthsreeram`
- Branch of the public fork that holds the final code: `work`

## What changed and why

White Circle Halo 1.3.0 supported text and vision multimodal SFT, but lacked native audio collation, audio completion-only masking, and FSDP2 audio handling for Gemma 4 E2B. We extended 7 core modules in `halo/data/` and `halo/models/introspection/` (with unit tests in `tests/cpu/data/test_audio_rows.py`, zero regressions to text/vision paths) so Halo trains native audio-to-text models end-to-end. Using Halo on Modal `4× H200` and `1× H100`, we post-trained `google/gemma-4-E2B-it` into a single-pass overlapping speaker diarization + timestamped ASR model (`vasanth009/gemma4-e2b-diar-halo-champion`, `v13a`) requiring no external VAD, diarizer, or waveform separator: (1) FSDP2 full-model SFT on a public 187,734-row modern multi-domain corpus (`vasanth009/halo-gemma4-v12-modern-train`) spanning People's Speech, VoxPopuli, LoquaciousSet, Common Voice 17, modern parallel mixes, AMI, NOTSOFAR, zero-leak LibriSpeech, and GSM8K; (2) Active-Vocab Masked Engram PLE (`MaskedPLEAdapter`) updating only the 4,098 active speech/speaker/timestamp rows of Gemma 4's 262,144-row Per-Layer Embedding table with bit-exact 0.0 drift on 258,046 untouched rows; (3) 3.3×–4.1× zero-approximation MCAR v4 Dr.GRPO online RLVR optimizing permutation cpWER, DER, False Alarm, and exact speaker count; and (4) Stage-13 same-basin linear weight interpolation (`0.65·v12a_soup + 0.35·v12d_rlvr`).

## Result

Measured in one single-container unauthenticated run on `1× H100 80GB` inside stock `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` (no `HF_TOKEN`, no `pip install`; base `461.5s`, champion `631.9s`) over `vasanth009/halo-gemma4-clean-eval` (300 unseen clips across 7 sources, `batch_size=16`, `max_new_tokens=384`, `repetition_penalty=1.08`, 3 seeds `42,43,44`):

- **Headline cpWER (% ↓):** `98.37%` (Base) → **`53.77%`** (Champion, **−44.60 pts**; beats NVIDIA Nemotron 3.5 + Diar at `59.05%`)
- **Overlap-inclusive DER (% ↓):** `77.87%` → **`37.16%`** (**−40.71 pts**; beats Pyannote Community-1 at `40.10%` by `−2.94 pts`)
- **Exact speaker count (% ↑):** `5.33%` → **`48.78%`** (**+43.45 pts**, 9.2× improvement; Pyannote Community-1 `18.33%`)
- **Per-bucket 3-seed cpWER (% ↓):** `ami_sdm_clean` `76.34 → 46.02`, `ami_sdm_overlap` `92.65 → 61.22`, `libri_2spk` `83.29 → 16.62`, `libri_3spk` `97.67 → 41.87`, `libri_4spk` `109.78 → 22.30`, `libri_5spk` `129.05 → 20.55`, `notsofar_sc` `97.79 → 64.92`
- **3-min streaming meetings (`vasanth009/halo-gemma4-long-eval`):** cpWER `96.43% → 83.34%`, DER `100.09% → 63.17%`
- **General reasoning (`openai/gsm8k` test, n=50):** `24.0%` → **`60.0%`** (**+36.0 pts**)
- **Additional verified highlights:** `2.80%` Clean 1-Spk WER (`99%` 1-spk), `66.15%` Hard Audio Lab (#1), `40.44%` DER / `52.0%` count on untouched YouTube `VoxConverse` (−9.78 pts vs Stage-10 `v10`), `36.39%` DER / `60.0%` count vs commercial `pyannoteAI Precision-3` (`33.27%` / `25.7%` on exact 35 clips), and exact `3/3` separation on 3-way parallel speech in `2.05s`.

## How to reproduce

```bash
python3 -u competition/eval_diarization_stt.py \
  --model vasanth009/gemma4-e2b-diar-halo-champion \
  --base-model google/gemma-4-E2B-it \
  --eval-dataset vasanth009/halo-gemma4-clean-eval \
  --split test --seeds 42,43,44 \
  --batch-size 16 --max-new-tokens 384 --repetition-penalty 1.08 \
  --out-json /tmp/eval_champion_3seed.json
```

Needs `1× H100` (80 GB) in stock `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`; verified end-to-end unauthenticated in `10.5 min` (`631.9s` champion, `461.5s` base; `18.3 min` total for both sides) with zero tokens and zero extra package installs. Full interactive writeup & Audio Lab: `https://huggingface.co/spaces/vasanth009/halo-gemma4-e2b-diarization`.

## What it builds on

White Circle Halo (`https://github.com/whitecircle/halo`), Google Gemma 4 E2B (`https://huggingface.co/google/gemma-4-E2B-it`), MLCommons People's Speech, Meta VoxPopuli, SpeechBrain LoquaciousSet, Mozilla Common Voice 17, AMI Meeting Corpus, Microsoft NOTSOFAR-1, OpenSLR LibriSpeech, and OpenAI GSM8K.

## Limits

English-only; 20–30s single-window inference requires chunked stitching on 3-minute meetings (`83.34%` cpWER / `63.17%` DER); far-field silence False Alarm (`10.8%` overall; `31.3%` on sparse `ami_sdm_clean`) remains higher than dedicated frame-level acoustic VAD diarizers (`Pyannote Precision-3` / `Community-1` at `2.8–9.5%` FA).

## Acknowledgment

- Rules read and accepted by: `@vasanthsreeram`, 2026-12-09
