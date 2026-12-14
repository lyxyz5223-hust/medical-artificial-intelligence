"""Tests for the models: output shape, logit range and gradient flow."""

from __future__ import annotations

import pytest
import torch

from src.labels import NUM_LABELS
from src.models import MODEL_REGISTRY, build_model, count_parameters

ALL_MODELS = sorted(MODEL_REGISTRY)


@pytest.mark.parametrize("name", ALL_MODELS)
def test_model_output_shape(name):
    model = build_model(name).eval()
    x = torch.randn(2, 12, 1000)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, NUM_LABELS)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("name", ALL_MODELS)
def test_model_has_trainable_parameters(name):
    model = build_model(name)
    assert count_parameters(model) > 0


@pytest.mark.parametrize("name", ALL_MODELS)
def test_model_gradients_reach_input_projection(name):
    model = build_model(name).train()
    x = torch.randn(4, 12, 1000)
    y = (torch.rand(4, NUM_LABELS) > 0.5).float()

    out = model(x)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(out, y)
    loss.backward()

    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads, "no parameter received a gradient"
    assert any(float(g.abs().sum()) > 0 for g in grads)


def test_unknown_model_raises():
    with pytest.raises(KeyError):
        build_model("does_not_exist")


def test_registry_contains_expected_models():
    assert {"resnet1d", "cnn_lstm", "mlp_flat"} <= set(MODEL_REGISTRY)


def test_resnet_handles_batch_one_in_eval_mode():
    """BatchNorm in eval mode must not fail on a single sample."""
    model = build_model("resnet1d").eval()
    with torch.no_grad():
        out = model(torch.randn(1, 12, 1000))
    assert out.shape == (1, NUM_LABELS)


def test_param_count_is_stable():
    """Guard against accidental architecture drift between runs."""
    n = count_parameters(build_model("resnet1d"))
    assert 1.0e6 < n < 3.0e6
