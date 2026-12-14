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

White Circle Halo 1.3.0 supported text and vision multimodal SFT, but lacked native audio collation, completion-only audio masking, fast WAV decoding, wrapper Liger FLCE for multimodal models (`HALO_WRAPPER_FLCE=1`), and FSDP2 audio training for Gemma 4. We extended core modules in `halo/data/`, `halo/entrypoints/`, `halo/models/introspection/`, and `halo/model_loading/liger/`, updated `agent-docs/reference/configuration-reference.md`, and added CPU unit tests (`tests/cpu/data/test_audio_rows.py`, `tests/cpu/model_loading/test_liger_wrapper_flce.py`; `153/153` Halo CPU & convention tests passing, zero text/vision regressions).

Using Halo on Modal (`1× H100`, `4× H200 141GB`, `1× B200`) and HuggingFace Jobs (`RTX PRO 6000`), we post-trained `google/gemma-4-E2B-it` (`2.3B` active params) into **`v17i_rlvr_v16g_seam_heal_l03lock_b200`** (`vasanth009/gemma4-e2b-diar-halo-champion`), a single-pass overlapping speaker diarization + timestamped ASR model requiring **no external VAD, diarizer, or speech separator**:

1. **Halo `4× H200` FSDP2 Native Audio SFT (`2.6h` on Modal):** Full-model SFT on a public `187,734`-row speaker/meeting-disjoint modern corpus (`vasanth009/halo-gemma4-v12-modern-train`) spanning People's Speech, VoxPopuli, LoquaciousSet, Common Voice 17, AMI, NOTSOFAR, LibriSpeech, and GSM8K.
2. **Active-Vocab Masked Engram Adaptation (PLE-32):** Adapts only the `2,050` active audio/speaker/timestamp rows of Gemma 4's `262,144`-row Per-Layer Embedding table with bit-exact `0.0` drift on `260,094` untouched general rows, lifting general reasoning instead of forgetting it.
3. **Conformer `L0–3` Phonetic Lock + `L4–11` Seam-Healing RLVR:** Restoring and freezing Gemma 4's lower Conformer layers (`subsample + layers.0..3`, `0.0%` drift from untouched base Gemma 4) eliminated accented-speech phonetic drift while unfreezing `layers.4..11` + `embed_audio` + LM healed the feature boundary under **Online Destructive 1–5 Speaker Dynamic Mixing + Anti-Phantom-Backchannel Dr.GRPO** with fused Triton Liger FLCE.

## Result

Measured inside stock `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` over `vasanth009/halo-gemma4-clean-eval` (`300` strictly speaker/meeting-disjoint unseen clips across 7 sources, `batch_size=16`, `max_new_tokens=384`, `repetition_penalty=1.08`, 3 seeds `42,43,44`):

- **Headline cpWER (% ↓):** `98.37%` (Base) → **`52.15%`** (`v17i`, **−46.22 pts**; beats 30B NVIDIA Nemotron 3.5 + Diar at `59.05%` by `−6.90` pts)
- **Overlap-inclusive DER (% ↓):** `77.87%` → **`36.17%`** (**−41.70 pts**; beats Pyannote Community-1 at `40.10%` by `−3.93` pts)
- **Exact speaker count (% ↑):** `5.33%` → **`46.78%`** (**+41.45 pts**, `8.8×` Base; beats Pyannote Community-1 `18.33%`)
- **Per-bucket 3-seed cpWER (% ↓):** `ami_sdm_clean` `76.34 → 43.00`, `ami_sdm_overlap` `92.65 → 61.47`, `libri_2spk` `83.29 → 27.31`, `libri_3spk` `97.67 → 34.20`, `libri_4spk` `109.78 → 13.08`, `libri_5spk` `129.05 → 20.42`, `notsofar_sc` `97.79 → 62.93`
- **3-min streaming meetings (`vasanth009/halo-gemma4-long-eval`):** cpWER `96.36% → 80.43%`, DER `99.71% → 66.95%`
- **General reasoning (`openai/gsm8k`, n=50):** `24.0%` → **`64.0%`** (**+40.0 pts**)
- **Independent unauthenticated reproduction (`HF_TOKEN` unset, stock `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, `1× H200`, `555.2s`):** **`51.92% ± 0.80`** cpWER, **`36.97% ± 0.40`** DER, **`46.89%`** exact speaker count (committed in `competition/artifacts/eval_v17i_unauth_3seed.json`).
- **Additional verified highlights (`v17i`):** `33.48%` AgnWER / `8.09%` FA on Halo-300; **`31.10%` DER on untouched YouTube `VoxConverse`** (`−9.34` pts vs `v13a` `40.44%`; sibling `v17h` hits `29.19%`); `20.40%` raw / `16.39%` Whisper-norm (`99.0%` 1-spk) on untouched `Earnings-22`; `10.64%` raw / `9.01%` Whisper-norm (`100.0%` 1-spk) on untouched `FLEURS-en`; **`2.93%` Clean Studio 1-Spk WER (`100.0%` 1-spk, `0.0%` phantom splits, `1.80%` DER)**; **`65.70%` cpWER / `35.79%` DER / `54.5%` exact count on the 11-clip Hard Audio Lab** (beating `gemini-transcribe-1` `50.93%` DER & `27.3%` count); and **`5/5` Real-World Forensic Gate PASS** (`[NO_SPEECH]`, Singaporean accents, exact `3/3` parallel overlap).
- **Matched 100% Halo-native 4B flagship sister (`vasanth009/gemma4-e4b-diar-v27-halo-candidate`, `e4b_halo_v27_r40_sc100`):** Trained inside Halo 1.3.0 `4× H200` FSDP2 (`competition/configs/gemma4-e4b-diar-v24-mega-4gpu.yaml`, `HALO_WRAPPER_FLCE=1` `+55.1%` throughput / `−23.7 GB` VRAM / `0.999802` grad cosine) on `138,105` zero-leak rows (`vasanth009/halo-gemma4-e4b-v24-mega-train`) → Dual-Regime RLVR `v26` (`competition/run_halo_e4b_v26_hfjobs.py`) → Dense 3–5 Speaker SFT-Warmup + Tight-DER RLVR `v27` (`competition/run_halo_e4b_v27_hfjobs.py` on `2,279`-episode bank `vasanth009/halo-gemma4-e4b-v27-rlvr-bank`, `0/790` Frozen Fortress drift): **`53.69% ± 0.41`** Halo-300 3-seed cpWER (`42.21% ± 0.12` DER, `43.45%` count, **`59.73%`** real Microsoft NOTSOFAR `#1` beating E2B `v17i`, **`43.37%`** `ami_sdm_clean` beating `v17i`), **`25.50%`** RWB-100 DER (beats Cohere `33.48%` by `−7.98` pts; `50.01%` cpWER, `26.32%` real wild multi, **`37.62%`** quiet far-speaker recall `#1`, **`70.0%`** exact count beating both 30B Nemotron & Cohere, **`100.0%`** TrueCase & silence refusal), **`38.97%`** Hard Audio Lab DER (beats Google `gemini-transcribe-1` `50.93%` by `−11.96` pts), **`29.89%`** untouched wild YouTube VoxConverse DER (`52.0%` count — sub-30%, beating both `v17i` `31.10%` and Pyannote Precision-3 `33.3%`), **`7.12%`** Whisper-norm (`100.0%` 1-spk) FLEURS-en, **`13.18%`** Whisper-norm (`99.0%` 1-spk) Earnings-22, and **`78.0%`** GSM8K (`+42.0` pts over Base E4B `36.0%`).
- **Companion `opt-gemma` submission (`opt-gemma` branch):** Proves the same `HALO_WRAPPER_FLCE=1` kernel patch cuts stock `google/gemma-4-E4B-it` LoRA SFT peak VRAM by **`−63.4%`** (`92.18 → 33.76 GiB`, `4×` max batch, `+25.4%` peak H200 throughput, bit-exact `1.261` loss parity across 3 repeats; writeup at `https://huggingface.co/spaces/vasanth009/halo-opt-gemma-wrapper-flce`).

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

Runs on `1× H100` (80 GB) or `1× H200` (verified in `555.2s` / `9.3 min`) inside stock `public.ecr.aws/whitecircle/halo:hopper-1.3.0` / `blackwell-1.3.0` with no tokens and zero extra installs (`competition/artifacts/eval_v17i_unauth_3seed.json`).
- Public interactive writeup, Audio Lab & Platforms Used disclosure: `https://huggingface.co/spaces/vasanth009/halo-gemma4-e2b-diarization`
- Companion `opt-gemma` memory optimization writeup: `https://huggingface.co/spaces/vasanth009/halo-opt-gemma-wrapper-flce`
- Sanitized multi-agent trajectories: `https://huggingface.co/datasets/vasanth009/halo-gemma4-trajectories`
- Public X launch post & messy-audio demo clip: `https://x.com/vasanth_sreeram/status/2132338710285090913`

## What it builds on

White Circle Halo (`https://github.com/whitecircle/halo`), Google Gemma 4 E2B & E4B (`https://huggingface.co/google/gemma-4-E2B-it`, `https://huggingface.co/google/gemma-4-E4B-it`), MLCommons People's Speech, Meta VoxPopuli, SpeechBrain LoquaciousSet, Mozilla Common Voice 17, AMI Meeting Corpus, Microsoft NOTSOFAR-1, OpenSLR LibriSpeech, and OpenAI GSM8K.

## Limits

English-only; 20–30s single-window inference requires chunked stitching on 3-minute meetings (`80.43%` cpWER / `66.95%` DER); far-field silence False Alarm (`8.09%` overall; `20.06%` on `ami_sdm_clean`) remains higher than dedicated frame-level acoustic-VAD diarizers (`Pyannote Precision-3` at `2.75–5.05%` FA); and lowercase/light-punctuation training targets yield `5.3%` true-case/punctuation on modern conversational audio.

**Architectural finding & next step (breaking the 1D serialization frontier):** Overlapping multi-speaker audio is 2D (`time × speakers`), forcing any 1D autoregressive decoder to trade off utterance-sequential decoding (`v17i` E2B: clean per-speaker sentences dominating dense 3–5 speaker overlaps at `51.92%` Halo-300, but backward time jumps hurt long-form stability) against strictly forward-monotonic interleaving (`v27` E4B: zero loops, `100%` TrueCase, leading real meetings at `59.73%` NOTSOFAR / `25.50%` RWB DER / `29.89%` wild VoxConverse, but interleaving 5 simultaneous sentences inside one 1D stream adds switching overhead). Resolving both sides cleanly is a straightforward next-generation architecture: **Parallel Multi-Stream Speaker Decoding**, sharing Gemma 4's audio KV cache across `K` parallel speaker-slot decoding lanes conditioned on speaker slot embeddings so each active speaker decodes strictly forward-in-time on its own coherent grammatical stream in a single batched pass.

## Acknowledgment

- Rules read and accepted by: `@vasanthsreeram`, 2026-12-09
