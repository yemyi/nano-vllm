"""Validation tests for the pydantic configs."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest
import torch
from pydantic import ValidationError
from transformers import AutoConfig, PretrainedConfig

from nanovllm.config import Config
from nanovllm.models.config import ModelConfig
from nanovllm.sampling_params import SamplingParams


def test_config_defaults_and_model_cfg(tiny_model_dir: Path) -> None:
    config = Config(model=str(tiny_model_dir), enforce_eager=True)
    assert config.max_model_len == 128  # clamped by max_position_embeddings
    assert config.model_cfg.head_dim == 16
    assert config.model_cfg.rotary.base == pytest.approx(1000000.0)
    assert config.model_cfg.dtype is torch.bfloat16
    assert config.model_cfg.architectures == ["Qwen3ForCausalLM"]


def test_config_fields_are_mutable(tiny_model_dir: Path) -> None:
    config = Config(model=str(tiny_model_dir))
    config.eos = 7
    config.num_kvcache_blocks = 32
    assert (config.eos, config.num_kvcache_blocks) == (7, 32)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"kvcache_block_size": 100},
        {"tensor_parallel_size": 0},
        {"tensor_parallel_size": 9},
        {"gpu_memory_utilization": 0.0},
        {"gpu_memory_utilization": 1.5},
    ],
)
def test_config_rejects_invalid_values(tiny_model_dir: Path, kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        Config(model=str(tiny_model_dir), **kwargs)


def test_config_rejects_missing_path() -> None:
    with pytest.raises(ValidationError):
        Config(model="/definitely/not/a/model")


@pytest.mark.parametrize("kwargs", [{"temperature": 0.0}, {"max_tokens": 0}])
def test_sampling_params_reject_invalid_values(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        SamplingParams(**kwargs)


def test_sampling_params_defaults() -> None:
    params = SamplingParams()
    assert (params.temperature, params.max_tokens, params.ignore_eos) == (1.0, 64, False)


def test_model_config_accepts_transformers4_style_rope(tiny_model_dir: Path) -> None:
    """transformers 4.x exposes ``rope_theta`` at the top level."""
    raw = AutoConfig.from_pretrained(str(tiny_model_dir)).to_dict()
    raw.pop("rope_parameters")
    raw.pop("dtype", None)
    raw["rope_theta"] = 500000.0
    raw["torch_dtype"] = "float16"

    class FakePretrainedConfig:
        def to_dict(self) -> dict[str, object]:
            return raw

    model_cfg = ModelConfig.from_hf(cast(PretrainedConfig, FakePretrainedConfig()))
    assert model_cfg.rotary.base == pytest.approx(500000.0)
    assert model_cfg.dtype is torch.float16


def test_model_config_rejects_unsupported_rope(tiny_model_dir: Path) -> None:
    raw = AutoConfig.from_pretrained(str(tiny_model_dir)).to_dict()
    raw.pop("rope_parameters")
    raw["rope_scaling"] = {"rope_type": "yarn", "factor": 2.0}

    class FakePretrainedConfig:
        def to_dict(self) -> dict[str, object]:
            return raw

    with pytest.raises(ValueError, match="rope_type"):
        ModelConfig.from_hf(cast(PretrainedConfig, FakePretrainedConfig()))
