"""Engine loop: process management, batching and text generation."""

from __future__ import annotations

import atexit
from multiprocessing.process import BaseProcess
from multiprocessing.synchronize import Event
from time import perf_counter
from typing import TypedDict, cast

import torch.multiprocessing as mp
from tqdm.auto import tqdm
from transformers import AutoTokenizer

from nanovllm.config import Config
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams


class GenerationOutput(TypedDict):
    text: str
    token_ids: list[int]


class LLMEngine:
    def __init__(self, model: str, **kwargs: object) -> None:
        config_kwargs = {key: value for key, value in kwargs.items() if key in Config.model_fields}
        config = Config.model_validate({"model": model, **config_kwargs})
        Sequence.block_size = config.kvcache_block_size
        self.ps: list[BaseProcess] = []
        self.events: list[Event] = []
        ctx = mp.get_context("spawn")
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)
        self.model_runner = ModelRunner(config, 0, self.events)
        tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        assert tokenizer is not None
        self.tokenizer = tokenizer
        eos_token_id = tokenizer.eos_token_id
        config.eos = eos_token_id if eos_token_id is not None else -1
        self.scheduler = Scheduler(config)
        atexit.register(self.exit)

    def exit(self) -> None:
        self.model_runner.call("exit")
        del self.model_runner
        for p in self.ps:
            p.join()

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams) -> None:
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)

    def step(self) -> tuple[list[tuple[int, list[int]]], int]:
        seqs, is_prefill = self.scheduler.schedule()
        num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)
        token_ids = cast(list[int], self.model_runner.call("run", seqs, is_prefill))
        self.scheduler.postprocess(seqs, token_ids, is_prefill)
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        return outputs, num_tokens

    def is_finished(self) -> bool:
        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[GenerationOutput]:
        pbar = tqdm(
            total=len(prompts),
            desc="Generating",
            dynamic_ncols=True,
            disable=not use_tqdm,
        )
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        for prompt, sp in zip(prompts, sampling_params, strict=True):
            self.add_request(prompt, sp)
        outputs: dict[int, list[int]] = {}
        prefill_throughput = decode_throughput = 0.0
        while not self.is_finished():
            t = perf_counter()
            output, num_tokens = self.step()
            if num_tokens > 0:
                prefill_throughput = num_tokens / (perf_counter() - t)
            else:
                decode_throughput = -num_tokens / (perf_counter() - t)
            pbar.set_postfix(
                {
                    "Prefill": f"{int(prefill_throughput)}tok/s",
                    "Decode": f"{int(decode_throughput)}tok/s",
                }
            )
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
                pbar.update(1)
        pbar.close()
        sorted_outputs = [outputs[seq_id] for seq_id in sorted(outputs)]
        results: list[GenerationOutput] = []
        for token_ids in sorted_outputs:
            text = self.tokenizer.decode(token_ids)
            assert isinstance(text, str)
            results.append(GenerationOutput(text=text, token_ids=token_ids))
        return results


__all__ = ["GenerationOutput", "LLMEngine"]
