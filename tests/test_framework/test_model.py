"""Unit tests for vulcan.framework.model: get_model and loading behavior."""
import types

import pytest
import torch

import vulcan.framework.models as models_pkg
from vulcan.framework.model import get_model


def test_get_model_unknown_raises():
    with pytest.raises(ValueError, match="Unknown model name"):
        get_model({"NAME": "UnknownModel"})


def test_get_model_vuldeepecker():
    """VulDeepecker can be constructed with default parameters."""
    config = {"NAME": "VulDeepecker", "PARAMS": {}}
    model = get_model(config)
    assert model is not None
    assert hasattr(model, "forward")
    x = torch.randn(2, 10, 50)
    out = model(x)
    assert out.shape == (2, 2)


def test_get_model_russell():
    """Russell requires WORDS_SIZE and INPUT_SIZE."""
    config = {
        "NAME": "Russell",
        "PARAMS": {"WORDS_SIZE": 1000, "INPUT_SIZE": 100},
    }
    model = get_model(config)
    assert model is not None
    x = torch.randint(0, 1000, (2, 100))
    out = model(x)
    assert out.dim() == 2


def test_get_model_returns_module():
    config = {"NAME": "VulDeepecker"}
    model = get_model(config)
    assert isinstance(model, torch.nn.Module)


def test_get_model_dckm_forward():
    config = {
        "NAME": "DCKM",
        "PARAMS": {
            "input_feature_dim": 50,
            "hidden_size": 16,
            "embedding_dim": 16,
            "num_random_features": 32,
            "label_size": 2,
        },
    }
    model = get_model(config)
    x = torch.randn(4, 10, 50)
    out = model(x)
    assert out.shape == (4, 2)


def test_get_model_dckm_tuple_input():
    config = {
        "NAME": "DCKM",
        "PARAMS": {
            "opcode_vocab_size": 256,
            "assembly_vocab_size": 256,
            "hidden_size": 12,
            "embedding_dim": 8,
            "num_random_features": 16,
            "label_size": 2,
        },
    }
    model = get_model(config)
    opcode = torch.randn(2, 6, 256)
    assembly = torch.randn(2, 6, 256)
    seq_len = torch.tensor([6, 4], dtype=torch.long)
    out = model((opcode, assembly, seq_len))
    assert out.shape == (2, 2)


def test_models_package_lazy_getattr(monkeypatch):
    sentinel = object()
    fake_module = types.SimpleNamespace(VulDeepecker=sentinel)
    monkeypatch.setattr(models_pkg, "import_module", lambda name: fake_module)
    assert models_pkg.VulDeepecker is sentinel


def test_models_package_unknown_attr_raises():
    with pytest.raises(AttributeError):
        _ = models_pkg.NOT_A_MODEL
