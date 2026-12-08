"""Scheduler tests: chunked prefill, batching limits and preemption (CPU only)."""

from __future__ import annotations

from pathlib import Path

from nanovllm.config import Config
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence, SequenceStatus

BLOCK = 256


def make_scheduler(
    tiny_model_dir: Path,
    *,
    max_num_batched_tokens: int = 16,
    max_num_seqs: int = 2,
    num_kvcache_blocks: int = 64,
) -> Scheduler:
    config = Config(
        model=str(tiny_model_dir),
        max_num_batched_tokens=max_num_batched_tokens,
        max_num_seqs=max_num_seqs,
        num_kvcache_blocks=num_kvcache_blocks,
        kvcache_block_size=BLOCK,
    )
    Sequence.block_size = config.kvcache_block_size
    return Scheduler(config)


def test_full_prefill_fits(tiny_model_dir: Path) -> None:
    scheduler = make_scheduler(tiny_model_dir, max_num_batched_tokens=16)
    seq = Sequence(list(range(8)))
    scheduler.add(seq)

    scheduled, is_prefill = scheduler.schedule()
    assert is_prefill is True
    assert scheduled == [seq]
    assert seq.num_scheduled_tokens == 8
    assert seq.status is SequenceStatus.RUNNING


def test_chunked_prefill_splits_first_sequence(tiny_model_dir: Path) -> None:
    scheduler = make_scheduler(tiny_model_dir, max_num_batched_tokens=4)
    seq = Sequence(list(range(10)))
    scheduler.add(seq)

    scheduled, is_prefill = scheduler.schedule()
    assert is_prefill is True
    assert scheduled == [seq]
    assert seq.num_scheduled_tokens == 4
    assert seq.status is SequenceStatus.WAITING  # still prefilling
    assert scheduler.waiting[0] is seq


def test_chunked_prefill_only_for_first_sequence(tiny_model_dir: Path) -> None:
    scheduler = make_scheduler(tiny_model_dir, max_num_batched_tokens=8, max_num_seqs=4)
    first = Sequence(list(range(8)))
    second = Sequence(list(range(8)))
    scheduler.add(first)
    scheduler.add(second)

    scheduled, is_prefill = scheduler.schedule()
    assert is_prefill is True
    assert scheduled == [first]
    assert len(scheduler.waiting) == 1  # ``first`` moved to the running queue


def test_decode_preempts_when_out_of_blocks(tiny_model_dir: Path) -> None:
    scheduler = make_scheduler(
        tiny_model_dir,
        max_num_batched_tokens=2 * BLOCK,
        max_num_seqs=2,
        num_kvcache_blocks=2,
    )
    seq_a = Sequence(list(range(BLOCK)))
    seq_b = Sequence(list(range(BLOCK)))
    for seq in (seq_a, seq_b):
        scheduler.add(seq)

    scheduled, is_prefill = scheduler.schedule()
    assert is_prefill is True
    assert len(scheduled) == 2
    scheduler.postprocess(scheduled, [0, 0], is_prefill)

    # Both sequences now need a second block for decode, but only one is free,
    # so one sequence is preempted back into the waiting queue.
    scheduled, is_prefill = scheduler.schedule()
    assert is_prefill is False
    assert len(scheduled) == 1
    assert len(scheduler.waiting) == 1
    assert scheduler.waiting[0].status is SequenceStatus.WAITING


def test_postprocess_finishes_on_eos(tiny_model_dir: Path) -> None:
    scheduler = make_scheduler(tiny_model_dir, max_num_batched_tokens=8)
    scheduler.eos = 3
    seq = Sequence([1, 2])
    seq.max_tokens = 8
    scheduler.add(seq)

    scheduled, is_prefill = scheduler.schedule()
    assert is_prefill is True
    scheduler.postprocess(scheduled, [3], is_prefill)

    assert seq.is_finished
    assert seq.completion_token_ids == [3]
    assert scheduler.is_finished()


def test_postprocess_respects_max_tokens(tiny_model_dir: Path) -> None:
    scheduler = make_scheduler(tiny_model_dir, max_num_batched_tokens=8)
    scheduler.eos = -1
    seq = Sequence([1, 2])
    seq.max_tokens = 1
    scheduler.add(seq)

    scheduled, is_prefill = scheduler.schedule()
    scheduler.postprocess(scheduled, [7], is_prefill)
    assert seq.is_finished
    assert seq.completion_token_ids == [7]


def test_chunked_postprocess_does_not_emit_token(tiny_model_dir: Path) -> None:
    scheduler = make_scheduler(tiny_model_dir, max_num_batched_tokens=4)
    scheduler.eos = -1
    seq = Sequence(list(range(10)))
    seq.max_tokens = 8
    scheduler.add(seq)

    scheduled, is_prefill = scheduler.schedule()
    scheduler.postprocess(scheduled, [5], is_prefill)
    assert seq.completion_token_ids == []
    assert seq.num_cached_tokens == 4

    scheduled, is_prefill = scheduler.schedule()
    scheduler.postprocess(scheduled, [6], is_prefill)
    assert seq.completion_token_ids == []
    assert seq.num_cached_tokens == 8

    scheduled, is_prefill = scheduler.schedule()
    scheduler.postprocess(scheduled, [7], is_prefill)
    assert seq.completion_token_ids == [7]
