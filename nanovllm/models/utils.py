"""Reusable model components shared by the concrete architectures."""

from __future__ import annotations

import torch
import torch.distributed as dist
from torch import nn

from nanovllm.layers import (
    Attention,
    LinearColParallelMerged,
    LinearOProj,
    LinearQKVMerged,
    LinearRowParallel,
    RMSNorm,
    RotaryEmbedding,
    SiluAndMul,
    get_rope,
)
from nanovllm.models.config import ModelConfig
from nanovllm.utils.misc import div_even


class GatedMLP(nn.Module):
    """SwiGLU-style MLP: ``down(silu(gate) * up)``."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.hidden_act != "silu":
            raise ValueError(f"Unsupported activation function: {config.hidden_act}")
        self.gate_up_proj = LinearColParallelMerged(
            config.hidden_size,
            [config.intermediate_size] * 2,
            bias=False,
        )
        self.down_proj = LinearRowParallel(
            config.intermediate_size,
            config.hidden_size,
            bias=False,
        )
        self.act_fn = SiluAndMul()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_up_proj(x)))


class RopeAttn(nn.Module):
    """Fused QKV projection + optional QK norm + RoPE + paged attention."""

    def __init__(
        self,
        config: ModelConfig,
        *,
        has_qk_norm: bool = False,
        has_attn_bias: bool = False,
    ) -> None:
        super().__init__()
        tp_size = dist.get_world_size()
        self.total_num_heads = config.num_qo_heads
        self.total_num_kv_heads = config.num_kv_heads
        self.head_dim = config.head_dim
        self.num_heads = div_even(self.total_num_heads, tp_size)
        self.num_kv_heads = div_even(self.total_num_kv_heads, tp_size)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.has_qk_norm = has_qk_norm

        self.qkv_proj = LinearQKVMerged(
            config.hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=has_attn_bias,
        )
        self.o_proj = LinearOProj(
            self.total_num_heads * self.head_dim,
            config.hidden_size,
            bias=False,
        )
        self.rotary_emb: RotaryEmbedding = get_rope(
            self.head_dim,
            rotary_dim=config.rotary.rotary_dim,
            max_position=config.rotary.max_position,
            base=config.rotary.base,
        )
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            self.num_kv_heads,
        )
        if has_qk_norm:
            self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        qkv = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = q.view(-1, self.num_heads, self.head_dim)
        k = k.view(-1, self.num_kv_heads, self.head_dim)
        v = v.view(-1, self.num_kv_heads, self.head_dim)
        if self.has_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q, k = self.rotary_emb(positions, q, k)
        o = self.attn(q, k, v)
        return self.o_proj(o.flatten(1, -1))


__all__ = ["GatedMLP", "RopeAttn"]
