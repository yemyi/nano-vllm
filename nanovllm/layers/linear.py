"""Tensor-parallel linear layers (naming follows mini-sglang)."""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from nanovllm.layers.base import LinearBase, ShardId
from nanovllm.utils.misc import div_even


class LinearReplicated(LinearBase):
    """Full weight matrix on every rank; no communication."""

    def __init__(self, input_size: int, output_size: int, bias: bool = False) -> None:
        super().__init__(input_size, output_size, bias, tp_dim=None)

    def weight_loader(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: ShardId = None,
    ) -> None:
        param.data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


class LinearColParallel(LinearBase):
    """Output dimension split across ranks; no communication."""

    def __init__(self, input_size: int, output_size: int, bias: bool = False) -> None:
        super().__init__(input_size, div_even(output_size, dist.get_world_size()), bias, tp_dim=0)

    def weight_loader(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: ShardId = None,
    ) -> None:
        tp_dim = 0
        shard_size = param.data.size(tp_dim)
        start_idx = self.tp_rank * shard_size
        param.data.copy_(loaded_weight.narrow(tp_dim, start_idx, shard_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


class LinearColParallelMerged(LinearColParallel):
    """Column-parallel layer fusing several projections (e.g. ``gate``/``up``)."""

    def __init__(self, input_size: int, output_sizes: list[int], bias: bool = False) -> None:
        self.output_sizes = output_sizes
        super().__init__(input_size, sum(output_sizes), bias)

    def weight_loader(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: ShardId = None,
    ) -> None:
        assert isinstance(loaded_shard_id, int), (
            f"expected an int shard id, got {loaded_shard_id!r}"
        )
        tp_dim = 0
        shard_offset = sum(self.output_sizes[:loaded_shard_id]) // self.tp_size
        shard_size = self.output_sizes[loaded_shard_id] // self.tp_size
        param.data.narrow(tp_dim, shard_offset, shard_size).copy_(
            loaded_weight.chunk(self.tp_size, tp_dim)[self.tp_rank]
        )


class LinearQKVMerged(LinearColParallel):
    """Column-parallel layer fusing ``q``/``k``/``v`` projections."""

    def __init__(
        self,
        hidden_size: int,
        head_size: int,
        total_num_heads: int,
        total_num_kv_heads: int | None = None,
        bias: bool = False,
    ) -> None:
        tp_size = dist.get_world_size()
        total_num_kv_heads = total_num_kv_heads or total_num_heads
        self.head_size = head_size
        self.num_heads = div_even(total_num_heads, tp_size)
        self.num_kv_heads = div_even(total_num_kv_heads, tp_size)
        output_size = (total_num_heads + 2 * total_num_kv_heads) * head_size
        super().__init__(hidden_size, output_size, bias)

    def weight_loader(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: ShardId = None,
    ) -> None:
        assert loaded_shard_id in ("q", "k", "v"), f"unexpected shard id {loaded_shard_id!r}"
        tp_dim = 0
        if loaded_shard_id == "q":
            shard_size = self.num_heads * self.head_size
            shard_offset = 0
        elif loaded_shard_id == "k":
            shard_size = self.num_kv_heads * self.head_size
            shard_offset = self.num_heads * self.head_size
        else:
            shard_size = self.num_kv_heads * self.head_size
            shard_offset = (self.num_heads + self.num_kv_heads) * self.head_size
        param.data.narrow(tp_dim, shard_offset, shard_size).copy_(
            loaded_weight.chunk(self.tp_size, tp_dim)[self.tp_rank]
        )


class LinearRowParallel(LinearBase):
    """Input dimension split across ranks; result all-reduced across ranks."""

    def __init__(self, input_size: int, output_size: int, bias: bool = False) -> None:
        self._tp_size = dist.get_world_size()
        super().__init__(div_even(input_size, self._tp_size), output_size, bias, tp_dim=1)

    def weight_loader(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: ShardId = None,
    ) -> None:
        param_data = param.data
        if param_data.ndim == 1:  # bias is replicated
            param_data.copy_(loaded_weight)
            return
        tp_dim = 1
        shard_size = param_data.size(tp_dim)
        start_idx = self.tp_rank * shard_size
        param_data.copy_(loaded_weight.narrow(tp_dim, start_idx, shard_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, self.weight, self.bias if self.tp_rank == 0 else None)
        if self._tp_size > 1:
            dist.all_reduce(y)
        return y


class LinearOProj(LinearRowParallel):
    """Attention output projection (semantic alias of :class:`LinearRowParallel`)."""


__all__ = [
    "LinearColParallel",
    "LinearColParallelMerged",
    "LinearOProj",
    "LinearQKVMerged",
    "LinearReplicated",
    "LinearRowParallel",
]
