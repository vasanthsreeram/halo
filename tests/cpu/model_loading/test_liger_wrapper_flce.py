from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from halo.model_loading.liger import cross_entropy as ce_mod
from halo.model_loading.liger.dispatch import LIGER_WRAPPER_FLCE_ATTR, trl_reapplication_config
from halo.models.head_transform import HeadTransform


class _FakeBackbone(nn.Module):
    def forward(self, input_ids=None, **kwargs):
        bsz, seq = input_ids.shape
        hidden = torch.arange(bsz * seq * 4, dtype=torch.float32).reshape(bsz, seq, 4)
        return SimpleNamespace(last_hidden_state=hidden, past_key_values=None, hidden_states=None, attentions=None)


class _FakeWrapper(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(model_type="fake_vl", text_config=SimpleNamespace(model_type="fake_text"))
        self.model = _FakeBackbone()
        self.lm_head = nn.Linear(4, 6, bias=False)
        self.fallback_calls = 0

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids=None, labels=None, logits_to_keep=0, **kwargs):
        self.fallback_calls += 1
        return SimpleNamespace(loss=torch.tensor(99.0), logits=torch.zeros(1))


class _FakeTransformSpec:
    def transform(self, _config):
        return HeadTransform(softcap=30.0)


def test_wrapper_flce_compacts_ignored_tokens_and_scales_by_num_items():
    model = _FakeWrapper()
    model.train()
    patched = ce_mod.build_masked_fused_wrapper_forward(_FakeWrapper.forward, compact=True)
    seen = {}

    def fake_fused(head, transform, hidden, targets, *, frozen_head=False, return_predicted_tokens=True):
        seen["n_rows"] = hidden.shape[0]
        seen["targets"] = targets.tolist()
        seen["softcap"] = transform.softcap
        seen["return_predicted_tokens"] = return_predicted_tokens
        return torch.tensor(6.0, dtype=torch.float32), targets if return_predicted_tokens else None

    input_ids = torch.zeros(1, 5, dtype=torch.long)
    labels = torch.tensor([[-100, -100, 1, -100, 3]], dtype=torch.long)
    with (
        patch.object(torch.Tensor, "is_cuda", True),
        patch.object(ce_mod, "resolve_head_transform_spec", return_value=_FakeTransformSpec()),
        patch.object(ce_mod, "fused_head_ce_sum", side_effect=fake_fused),
    ):
        out = patched(model, input_ids=input_ids, labels=labels, num_items_in_batch=torch.tensor(4.0))
    assert seen == {"n_rows": 2, "targets": [1, 3], "softcap": 30.0, "return_predicted_tokens": False}
    assert out.logits is None
    assert out.token_accuracy is None
    assert pytest.approx(out.loss.item()) == 1.5
    assert model.fallback_calls == 0


def test_wrapper_flce_handles_all_masked_labels_and_fallback():
    model = _FakeWrapper()
    model.train()
    patched = ce_mod.build_masked_fused_wrapper_forward(_FakeWrapper.forward, compact=True)
    input_ids = torch.zeros(1, 4, dtype=torch.long)
    labels = torch.full((1, 4), -100, dtype=torch.long)
    with (
        patch.object(torch.Tensor, "is_cuda", True),
        patch.object(ce_mod, "resolve_head_transform_spec", return_value=_FakeTransformSpec()),
    ):
        out = patched(model, input_ids=input_ids, labels=labels, return_token_accuracy=True)
    assert out.loss.item() == 0.0
    assert out.token_accuracy.item() == 0.0
    fallback = patched(model, input_ids=input_ids, labels=labels, skip_logits=False)
    assert fallback.loss.item() == 99.0
    assert model.fallback_calls == 1


def test_trl_reapplication_preserves_wrapper_flce():
    cfg = SimpleNamespace(model_type="gemma4", text_config=SimpleNamespace(model_type="gemma4_text"))
    setattr(cfg, LIGER_WRAPPER_FLCE_ATTR, True)
    out = trl_reapplication_config(cfg, {"fused_linear_cross_entropy": True, "cross_entropy": False, "rms_norm": True})
    assert out["fused_linear_cross_entropy"] is False
    assert out["cross_entropy"] is False
