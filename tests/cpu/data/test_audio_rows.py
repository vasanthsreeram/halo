"""CPU unit tests for native audio-row detection, decoding, label masking, and VLM collation."""

import io
import wave

import numpy as np
import pytest
import torch
from datasets import Dataset, DatasetDict

from halo.data.collators.vlm import VLMDataCollator
from halo.data.conversation import conversation_carries_audio, reject_image_content
from halo.data.pipeline.vlm_rows import (
    _VLM_SIGNATURE_COLUMNS,
    build_vlm_row_processor,
    normalize_vlm_conversation,
    vlm_map_features,
)
from halo.data.vlm_detection import carried_audio_columns, dataset_image_evidence
from halo.data.vlm_render import (
    AUDIO_TARGET_SAMPLE_RATE,
    decode_audio,
    decode_wav_bytes,
    extract_conversation_images,
    extract_conversation_media,
    resolve_image_token_ids,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX


def _make_wav_bytes(samples: np.ndarray, sample_rate: int = 16000, channels: int = 1) -> bytes:
    pcm = np.clip(samples * 32767.0, -32768.0, 32767.0).astype("<i2")
    if channels > 1:
        pcm = np.repeat(pcm[:, None], channels, axis=1)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())
    return buf.getvalue()


class _FakeAudioTokenizer:
    pad_token_id = 0
    eos_token_id = 14
    unk_token_id = 3
    bos_token = None
    audio_token = "<|audio|>"
    boa_token = "<|audio>"
    eoa_token = "<audio|>"
    audio_token_id = 10
    added_tokens_decoder = {}
    all_special_ids = [0, 3, 9, 10, 11, 14]

    def __init__(self):
        self._vocab = {
            "<pad>": 0,
            "<unk>": 3,
            "<|audio>": 9,
            "<|audio|>": 10,
            "<audio|>": 11,
            "<|turn>user\n": 12,
            "<|turn>model\n": 13,
            "<turn|>": 14,
            "transcribe": 15,
            "hello": 16,
            "q": 17,
            "a": 18,
        }
        self._inv = {v: k for k, v in self._vocab.items()}
        self._ordered = sorted(self._vocab.keys(), key=len, reverse=True)

    def get_vocab(self):
        return dict(self._vocab)

    def convert_ids_to_tokens(self, token_ids):
        if isinstance(token_ids, int):
            return self._inv.get(token_ids, "<unk>")
        return [self._inv.get(tid, "<unk>") for tid in token_ids]

    def encode(self, text, add_special_tokens=False):
        return self(text, add_special_tokens=add_special_tokens)["input_ids"]

    def __call__(self, text, add_special_tokens=False):
        ids = []
        pos = 0
        while pos < len(text):
            matched = False
            for tok in self._ordered:
                if text.startswith(tok, pos):
                    ids.append(self._vocab[tok])
                    pos += len(tok)
                    matched = True
                    break
            if not matched:
                pos += 1
        return {"input_ids": ids}


class _FakeAudioProcessor:
    def __init__(self):
        self.tokenizer = _FakeAudioTokenizer()
        self.audio_token = "<|audio|>"
        self.boa_token = "<|audio>"
        self.eoa_token = "<audio|>"
        self.audio_token_id = 10
        self.last_audio = None

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
        parts = []
        for msg in messages:
            role = "model" if msg["role"] == "assistant" else msg["role"]
            content = msg["content"]
            if isinstance(content, list):
                rendered = "".join(
                    "<|audio><|audio|><audio|>" if p.get("type") == "audio" else p.get("text", "") for p in content
                )
            else:
                rendered = content
            parts.append(f"<|turn>{role}\n{rendered}<turn|>")
        return "".join(parts)

    def __call__(self, text, audio=None, return_tensors="pt", padding=True, add_special_tokens=False, **kwargs):
        self.last_audio = audio
        seqs = [self.tokenizer(t)["input_ids"] for t in text]
        max_len = max(len(s) for s in seqs)
        input_ids = torch.tensor([s + [0] * (max_len - len(s)) for s in seqs], dtype=torch.long)
        attention_mask = torch.tensor([[1] * len(s) + [0] * (max_len - len(s)) for s in seqs], dtype=torch.long)
        out = {"input_ids": input_ids, "attention_mask": attention_mask}
        if audio is not None:
            feat_len = max(int(w.shape[0] // 160) for w in audio)
            out["input_features"] = torch.zeros((len(audio), feat_len, 128), dtype=torch.float32)
            out["input_features_mask"] = torch.ones((len(audio), feat_len), dtype=torch.bool)
        return out


def test_decode_audio_normalizes_stereo_and_resamples_to_16k():
    t = np.linspace(0.0, 0.25, 6000, endpoint=False, dtype=np.float32)
    stereo_24k = _make_wav_bytes(0.4 * np.sin(2.0 * np.pi * 440.0 * t), sample_rate=24000, channels=2)

    canonical = decode_audio(stereo_24k)
    wav = decode_wav_bytes(canonical)

    assert wav.dtype == np.float32
    assert wav.ndim == 1
    assert abs(wav.shape[0] - AUDIO_TARGET_SAMPLE_RATE // 4) <= 2


def test_audio_rows_refused_on_text_and_image_only_paths(tmp_path):
    wav_path = tmp_path / "clip.wav"
    wav_path.write_bytes(_make_wav_bytes(np.zeros(1600, dtype=np.float32)))
    conv = [
        {"role": "user", "content": [{"type": "audio", "path": str(wav_path)}, {"type": "text", "text": "transcribe"}]},
        {"role": "assistant", "content": "hello"},
    ]
    assert conversation_carries_audio(conv)

    with pytest.raises(ValueError, match="TEXT pipeline"):
        reject_image_content(conv, "row")
    with pytest.raises(ValueError, match="image-only path"):
        extract_conversation_images(conv)


def test_audio_column_and_embedded_parts_route_and_collate(tmp_path):
    wav_bytes = _make_wav_bytes(0.2 * np.ones(3200, dtype=np.float32))
    wav_path = tmp_path / "sample.wav"
    wav_path.write_bytes(wav_bytes)

    conv_embedded = [
        {"role": "user", "content": [{"type": "audio", "path": str(wav_path)}, {"type": "text", "text": "transcribe"}]},
        {"role": "assistant", "content": "hello"},
    ]
    history, images, audios = extract_conversation_media(conv_embedded)
    assert images == []
    assert len(audios) == 1
    assert history[0]["content"][0] == {"type": "audio"}

    norm = normalize_vlm_conversation(
        [{"role": "user", "content": "transcribe"}, {"role": "assistant", "content": "hello"}],
        audios=[wav_bytes],
    )
    assert norm[0]["content"][0]["type"] == "audio"

    ds = DatasetDict(
        {
            "train": Dataset.from_dict(
                {
                    "messages": [[{"role": "user", "content": "transcribe"}, {"role": "assistant", "content": "hello"}]],
                    "audios": [[wav_bytes]],
                }
            )
        }
    )
    assert carried_audio_columns(ds) == {"audios"}
    assert dataset_image_evidence(ds) is not None

    row_fn = build_vlm_row_processor("messages", audios_field="audios")
    mapped = ds["train"].map(row_fn, remove_columns=["messages"], features=vlm_map_features())

    processor = _FakeAudioProcessor()
    masked_ids = resolve_image_token_ids(processor.tokenizer, processor)
    assert {9, 10, 11}.issubset(masked_ids)

    collator = VLMDataCollator(
        processor,
        processor.tokenizer,
        max_length=128,
        train_on_completions_only=True,
        response_prompt_template="<|turn>model\n",
    )
    batch = collator([mapped[0], mapped[0]])

    assert processor.last_audio is not None
    assert len(processor.last_audio) == 2
    assert batch["input_features"].shape == (2, 20, 128)
    assert batch["input_features_mask"].shape == (2, 20)
    for token_id in (9, 10, 11):
        mask = batch["input_ids"] == token_id
        assert mask.any()
        assert torch.all(batch["labels"][mask] == LABEL_IGNORE_INDEX)
    assert (batch["labels"] == 16).any()


def test_canonical_wav_fast_path_and_length_column_preserved():
    t = np.linspace(0.0, 0.25, 4000, endpoint=False, dtype=np.float32)
    wav_bytes = _make_wav_bytes(0.5 * np.sin(2.0 * np.pi * 440.0 * t), sample_rate=16000, channels=1)
    assert len(wav_bytes) == 44 + 8000
    fast = decode_wav_bytes(wav_bytes, target_sr=16000)
    with wave.open(io.BytesIO(wav_bytes), "rb") as handle:
        raw = np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2").astype(np.float32) / 32767.0
    assert np.max(np.abs(fast - raw)) == 0.0
    assert "length" in _VLM_SIGNATURE_COLUMNS


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
