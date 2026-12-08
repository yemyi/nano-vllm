"""Shared building blocks for tensor-parallel layers."""

from __future__ import annotations

from typing import Protocol, TypeAlias

import torch
import torch.distributed as dist
from torch import nn

#: Shard identifier passed to a weight loader: head/shard name for fused QKV or the
#: index inside a merged projection; ``None`` for replicated parameters.
ShardId: TypeAlias = int | str | None


class WeightLoadable(Protocol):
    """A module that knows how to place a checkpoint tensor into its local shard."""

    def weight_loader(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: ShardId = None,
    ) -> None: ...


class WeightLoader(Protocol):
    """Callable placing a checkpoint tensor into a (possibly sharded) parameter."""

    def __call__(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: ShardId = None,
    ) -> None: ...


class LoadableParameter(nn.Parameter):
    """``nn.Parameter`` carrying the loader of its owning layer.

    Declaring the attribute on the type (instead of monkey-patching it) keeps
    ``weight_loader`` statically checkable while the loading path stays per-layer.
    """

    weight_loader: WeightLoader


class LinearBase(nn.Module):
    """Base class for all linear layers, with per-parameter weight loading."""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
        tp_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.tp_dim = tp_dim
        self.tp_rank = dist.get_rank()
        self.tp_size = dist.get_world_size()
        self.weight = self._make_parameter(output_size, input_size)
        if bias:
            self.bias = self._make_parameter(output_size)
        else:
            self.register_parameter("bias", None)

    def _make_parameter(self, *shape: int) -> LoadableParameter:
        param = LoadableParameter(torch.empty(*shape))
        param.weight_loader = self.weight_loader
        return param

    def weight_loader(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: ShardId = None,
    ) -> None:
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


__all__ = ["LinearBase", "LoadableParameter", "ShardId", "WeightLoadable", "WeightLoader"]
