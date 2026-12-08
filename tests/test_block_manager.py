"""Block manager / prefix-cache tests (CPU only)."""

from __future__ import annotations

from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.sequence import Sequence

BLOCK = 256


def make_seq(n_tokens: int, fill: int = 0) -> Sequence:
    return Sequence([fill + i for i in range(n_tokens)])


def test_compute_hash_chains_on_prefix() -> None:
    tokens = list(range(8))
    h1 = BlockManager.compute_hash(tokens)
    h2 = BlockManager.compute_hash(tokens, h1)
    assert h1 != h2
    assert h2 == BlockManager.compute_hash(tokens, h1)


def test_allocate_grows_block_table() -> None:
    manager = BlockManager(num_blocks=4, block_size=BLOCK)
    seq = make_seq(2 * BLOCK + 10)
    assert seq.num_blocks == 3
    assert manager.can_allocate(seq) == 0

    manager.allocate(seq, 0)
    assert seq.block_table == [0, 1, 2]
    assert seq.num_cached_tokens == 0

    manager.deallocate(seq)
    assert seq.block_table == []
    assert sorted(manager.free_block_ids) == [0, 1, 2, 3]


def test_prefix_cache_is_reused() -> None:
    manager = BlockManager(num_blocks=4, block_size=BLOCK)
    seq_a = make_seq(2 * BLOCK)
    seq_a.num_scheduled_tokens = seq_a.num_tokens
    manager.allocate(seq_a, 0)
    manager.hash_blocks(seq_a)
    assert seq_a.block_table == [0, 1]

    shared = make_seq(2 * BLOCK)
    shared.num_scheduled_tokens = BLOCK
    assert manager.can_allocate(shared) == 1  # first block already cached
    manager.allocate(shared, 1)
    assert shared.block_table[0] == seq_a.block_table[0]
    assert manager.blocks[seq_a.block_table[0]].ref_count == 2
    assert shared.num_cached_tokens == BLOCK

    manager.deallocate(seq_a)
    assert manager.blocks[shared.block_table[0]].ref_count == 1
    assert shared.block_table[0] in manager.used_block_ids


def test_can_allocate_reports_insufficient_blocks() -> None:
    manager = BlockManager(num_blocks=1, block_size=BLOCK)
    seq = make_seq(2 * BLOCK)
    assert manager.can_allocate(seq) == -1


def test_append_allocates_a_new_block_on_boundary() -> None:
    manager = BlockManager(num_blocks=4, block_size=BLOCK)
    seq = make_seq(BLOCK)
    manager.allocate(seq, 0)
    assert len(seq) % BLOCK == 0
    assert manager.can_append(seq) is True
    manager.may_append(seq)
    assert len(seq.block_table) == 1

    seq.append_token(999)
    assert len(seq) % BLOCK == 1
    manager.may_append(seq)
    assert len(seq.block_table) == 2
