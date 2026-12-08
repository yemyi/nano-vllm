"""Base class for all supported LLM models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

import torch
from torch import nn

from nanovllm.layers.base import ShardId


class BaseLLMModel(nn.Module, ABC):
    """A causal LM that exposes logits for the scheduler/sampler."""

    #: checkpoint name fragment -> (runtime parameter prefix, shard id)
    packed_modules_mapping: ClassVar[dict[str, tuple[str, ShardId]]] = {}

    @abstractmethod
    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Run the decoder stack and return hidden states."""

    @abstractmethod
    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        """Project hidden states to vocabulary logits (``None`` on non-primary ranks)."""


__all__ = ["BaseLLMModel"]
