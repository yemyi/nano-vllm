"""GPU numerical tests: engine logits must match a reference eager forward."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
import torch

from nanovllm.config import Config
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.engine.sequence import Sequence
from nanovllm.utils.context import reset_context

PROMPTS = [
    [1, 5, 9, 23, 42],
    [7, 11, 13, 17],
    [100, 3, 66, 12, 88, 99, 4],
]

#: greedy tokens produced by the pre-refactor implementation (see plans/refactor-*.md)
EXPECTED_ARGMAX = [105, 15, 21]

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def tiny_model_with_weights(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from transformers import Qwen3Config, Qwen3ForCausalLM

    path = tmp_path_factory.mktemp("tiny-qwen3-weights")
    torch.manual_seed(2024)
    config = Qwen3Config(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=128,
        max_position_embeddings=128,
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
        attention_bias=False,
        hidden_act="silu",
        initializer_range=0.02,
    )
    config.rope_parameters = {"rope_theta": 1000000.0, "rope_type": "default"}
    config.dtype = torch.bfloat16
    model = Qwen3ForCausalLM(config).eval().to(torch.bfloat16)
    model.save_pretrained(path, safe_serialization=True)
    return path


@pytest.fixture(scope="module")
def runner(tiny_model_with_weights: Path) -> Iterator[ModelRunner]:
    config = Config(
        model=str(tiny_model_with_weights),
        enforce_eager=True,
        gpu_memory_utilization=0.2,
    )
    Sequence.block_size = config.kvcache_block_size
    model_runner = ModelRunner(config, 0, [])
    yield model_runner
    model_runner.exit()


def prefill_logits(runner: ModelRunner, prompts: list[list[int]]) -> torch.Tensor:
    seqs = [Sequence(prompt) for prompt in prompts]
    for i, seq in enumerate(seqs):
        seq.block_table = [i]
        seq.num_scheduled_tokens = len(seq)
    input_ids, positions = runner.prepare_prefill(seqs)
    with torch.inference_mode():
        logits = runner.model.compute_logits(runner.model(input_ids, positions))
    reset_context()
    assert logits is not None
    return logits.float()


def test_single_prefill_matches_transformers(
    runner: ModelRunner,
    tiny_model_with_weights: Path,
) -> None:
    from transformers import Qwen3ForCausalLM

    reference = (
        Qwen3ForCausalLM.from_pretrained(
            tiny_model_with_weights,
            dtype=torch.bfloat16,
        )
        .cuda()
        .eval()
    )
    try:
        for prompt in PROMPTS:
            ours = prefill_logits(runner, [prompt])[0]
            with torch.no_grad():
                ids = torch.tensor([prompt], device="cuda")
                ref = reference(input_ids=ids, logits_to_keep=1).logits[0, -1].float()
            torch.testing.assert_close(ours, ref, atol=0.01, rtol=0)
    finally:
        del reference
        torch.cuda.empty_cache()


def test_batch_prefill_matches_single_prefill(runner: ModelRunner) -> None:
    batched = prefill_logits(runner, PROMPTS)
    for i, prompt in enumerate(PROMPTS):
        single = prefill_logits(runner, [prompt])[0]
        torch.testing.assert_close(batched[i], single, atol=0.0, rtol=0)


def test_greedy_tokens_match_pre_refactor_baseline(runner: ModelRunner) -> None:
    logits = prefill_logits(runner, PROMPTS)
    assert logits.argmax(dim=-1).tolist() == EXPECTED_ARGMAX


def test_decode_step_is_consistent(runner: ModelRunner) -> None:
    seqs = [Sequence(prompt) for prompt in PROMPTS]
    for i, seq in enumerate(seqs):
        seq.block_table = [i]
        seq.num_scheduled_tokens = len(seq)

    logits = prefill_logits(runner, PROMPTS)
    for seq, token in zip(seqs, logits.argmax(dim=-1).tolist(), strict=True):
        seq.append_token(token)

    input_ids, positions = runner.prepare_decode(seqs)
    with torch.inference_mode():
        decode_logits = runner.model.compute_logits(runner.model(input_ids, positions))
    reset_context()
    assert decode_logits is not None
    assert decode_logits.shape[0] == len(PROMPTS)
    assert torch.isfinite(decode_logits.float()).all()
