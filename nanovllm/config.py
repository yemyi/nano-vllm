"""Engine configuration (validated by pydantic)."""

from __future__ import annotations

import os

from pydantic import BaseModel, ConfigDict, PrivateAttr, field_validator, model_validator
from transformers import AutoConfig

from nanovllm.models.config import ModelConfig


class Config(BaseModel):
    """Runtime configuration for the engine.

    Pydantic handles validation at construction time; the normalized
    :class:`ModelConfig` is attached through ``model_cfg`` so downstream code never
    touches the raw HuggingFace config.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    model: str
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1

    _model_cfg: ModelConfig = PrivateAttr()

    @field_validator("model")
    @classmethod
    def _check_model_path(cls, value: str) -> str:
        if not os.path.isdir(value):
            raise ValueError(f"model path does not exist: {value!r}")
        return value

    @field_validator("kvcache_block_size")
    @classmethod
    def _check_block_size(cls, value: int) -> int:
        if value % 256 != 0:
            raise ValueError(f"kvcache_block_size must be a multiple of 256, got {value}")
        return value

    @field_validator("tensor_parallel_size")
    @classmethod
    def _check_tensor_parallel_size(cls, value: int) -> int:
        if not 1 <= value <= 8:
            raise ValueError(f"tensor_parallel_size must be in [1, 8], got {value}")
        return value

    @field_validator("gpu_memory_utilization")
    @classmethod
    def _check_memory_utilization(cls, value: float) -> float:
        if not 0.0 < value <= 1.0:
            raise ValueError(f"gpu_memory_utilization must be in (0, 1], got {value}")
        return value

    @model_validator(mode="after")
    def _finalize(self) -> Config:
        model_cfg = ModelConfig.from_hf(AutoConfig.from_pretrained(self.model))
        self._model_cfg = model_cfg
        self.max_model_len = min(self.max_model_len, model_cfg.rotary.max_position)
        return self

    @property
    def model_cfg(self) -> ModelConfig:
        return self._model_cfg


__all__ = ["Config"]
