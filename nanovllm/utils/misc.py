"""Small integer helpers shared by the tensor-parallel layers."""

from __future__ import annotations


def div_even(a: int, b: int, allow_replicate: bool = False) -> int:
    """Divide ``a`` by ``b``, asserting the split is even.

    When ``allow_replicate`` is set, ``b > a`` is accepted as long as ``b % a == 0``
    and the caller replicates a single shard (used for KV head replication).
    """
    if allow_replicate and b > a:
        assert b % a == 0, f"{b = } must be divisible by {a = } for KV head replication"
        return 1
    assert b > 0, f"{b = } must be positive"
    assert a % b == 0, f"{a = } must be divisible by {b = }"
    return a // b


def div_ceil(a: int, b: int) -> int:
    """Divide two integers, rounding up."""
    assert b > 0, f"{b = } must be positive"
    return (a + b - 1) // b
