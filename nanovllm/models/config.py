"""Normalized model configuration.

Mirrors the design of mini-sglang: the HuggingFace ``PretrainedConfig`` is
normalized into read-only ``ModelConfig`` / ``RotaryConfig`` objects, so model
code only consumes the fields defined here instead of touching ``hf_config``
(field names differ between transformers versions).
"""

from __future__ import annotations

from typing import Any

import torch
from pydantic import BaseModel, ConfigDict, computed_field
from transformers import PretrainedConfig

#: HuggingFace architecture name -> internal model implementation
#: (consumed by ``nanovllm.models.register``).
MODEL_TYPE_TO_ARCH: dict[str, str] = {
    "qwen3": "Qwen3ForCausalLM",
}

_DEFAULT_DTYPE = torch.bfloat16
_DEFAULT_ROPE_BASE = 10000.0


class RotaryConfig(BaseModel):
    """Rotary positional embedding parameters."""

    model_config = ConfigDict(frozen=True)

    head_dim: int
    rotary_dim: int
    max_position: int
    base: float


class ModelConfig(BaseModel):
    """Immutable, validated view over a HuggingFace text-model config."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    num_layers: int
    num_qo_heads: int
    num_kv_heads: int
    hidden_size: int
    vocab_size: int
    intermediate_size: int
    rms_norm_eps: float
    hidden_act: str
    qkv_bias: bool
    tie_word_embeddings: bool
    dtype: torch.dtype
    model_type: str
    architectures: list[str]
    rotary: RotaryConfig

    @computed_field  # type: ignore[prop-decorator]
    @property
    def head_dim(self) -> int:
        return self.rotary.head_dim

    @classmethod
    def from_hf(cls, hf_config: PretrainedConfig) -> ModelConfig:
        raw = hf_config.to_dict()
        hidden_size = int(raw["hidden_size"])
        num_qo_heads = int(raw["num_attention_heads"])
        num_kv_heads = int(raw.get("num_key_value_heads") or num_qo_heads)
        head_dim = int(raw.get("head_dim") or hidden_size // num_qo_heads)
        model_type = str(raw.get("model_type") or "qwen3")

        return cls(
            num_layers=int(raw["num_hidden_layers"]),
            num_qo_heads=num_qo_heads,
            num_kv_heads=num_kv_heads,
            hidden_size=hidden_size,
            vocab_size=int(raw["vocab_size"]),
            intermediate_size=int(raw["intermediate_size"]),
            rms_norm_eps=float(raw.get("rms_norm_eps") or 1e-6),
            hidden_act=str(raw.get("hidden_act") or "silu"),
            qkv_bias=bool(raw.get("attention_bias", False)),
            tie_word_embeddings=bool(raw.get("tie_word_embeddings", False)),
            dtype=_resolve_dtype(raw.get("dtype") or raw.get("torch_dtype")),
            model_type=model_type,
            architectures=_resolve_architectures(raw, model_type),
            rotary=RotaryConfig(
                head_dim=head_dim,
                rotary_dim=head_dim,
                max_position=int(raw["max_position_embeddings"]),
                base=_resolve_rope_base(raw),
            ),
        )


def _resolve_dtype(value: Any) -> torch.dtype:
    """Accept ``torch.dtype`` or its string form; fall back to bfloat16."""
    if isinstance(value, torch.dtype):
        return value
    if isinstance(value, str):
        dtype = getattr(torch, value, None)
        if isinstance(dtype, torch.dtype):
            return dtype
    return _DEFAULT_DTYPE


def _resolve_architectures(raw: dict[str, Any], model_type: str) -> list[str]:
    architectures = raw.get("architectures")
    if architectures:
        return [str(name) for name in architectures]
    return [MODEL_TYPE_TO_ARCH.get(model_type, "Qwen3ForCausalLM")]


def _resolve_rope_base(raw: dict[str, Any]) -> float:
    """Read the RoPE base across transformers 4.x (``rope_theta``) and 5.x
    (``rope_parameters``); 5.x no longer exposes a top-level ``rope_theta``."""
    rope_params = raw.get("rope_parameters") or {}
    rope_scaling = raw.get("rope_scaling") or {}
    rope_type = rope_params.get("rope_type") or rope_scaling.get("rope_type") or "default"
    if rope_type != "default":
        raise ValueError(f"Unsupported rope_type: {rope_type!r}")
    base = raw.get("rope_theta") or rope_params.get("rope_theta") or rope_scaling.get("rope_theta")
    return float(base) if base is not None else _DEFAULT_ROPE_BASE


__all__ = ["MODEL_TYPE_TO_ARCH", "ModelConfig", "RotaryConfig"]
