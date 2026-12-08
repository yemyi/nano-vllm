"""Per-rank model execution: warmup, KV cache, CUDA graphs, prefill/decode prep."""

from __future__ import annotations

import pickle
from multiprocessing.shared_memory import SharedMemory
from multiprocessing.synchronize import Event
from typing import Any, TypedDict, cast

import torch
import torch.distributed as dist

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.layers import Attention
from nanovllm.layers.sampler import Sampler
from nanovllm.models import BaseLLMModel, create_model, load_model
from nanovllm.utils.context import get_context, reset_context, set_context
from nanovllm.utils.misc import div_even


class GraphVars(TypedDict):
    input_ids: torch.Tensor
    positions: torch.Tensor
    slot_mapping: torch.Tensor
    context_lens: torch.Tensor
    block_tables: torch.Tensor
    outputs: torch.Tensor


class ModelRunner:
    def __init__(self, config: Config, rank: int, event: Event | list[Event]) -> None:
        self.config = config
        model_cfg = config.model_cfg
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event
        self.kv_cache: torch.Tensor | None = None
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.graph_pool: Any = None
        self.graph_bs: list[int] = []
        self.graph_vars: GraphVars = cast(GraphVars, {})
        self.shm: SharedMemory | None = None

        dist.init_process_group(
            "nccl", "tcp://localhost:2333", world_size=self.world_size, rank=rank
        )
        torch.cuda.set_device(rank)
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(model_cfg.dtype)
        torch.set_default_device("cuda")
        self.model: BaseLLMModel = create_model(model_cfg)
        load_model(self.model, config.model)
        self.sampler = Sampler()
        self.warmup_model()
        self.allocate_kv_cache()
        if not self.enforce_eager:
            self.capture_cudagraph()
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)

        if self.world_size > 1:
            if rank == 0:
                self.shm = SharedMemory(name="nanovllm", create=True, size=2**20)
                dist.barrier()
            else:
                dist.barrier()
                self.shm = SharedMemory(name="nanovllm")
                self.loop()

    def exit(self) -> None:
        if self.world_size > 1:
            shm = self.shm
            assert shm is not None
            shm.close()
            dist.barrier()
            if self.rank == 0:
                shm.unlink()
        if not self.enforce_eager:
            del self.graphs
            del self.graph_pool
        torch.cuda.synchronize()
        dist.destroy_process_group()

    def loop(self) -> None:
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self) -> tuple[str, list[object]]:
        assert self.world_size > 1 and self.rank > 0
        shm = self.shm
        assert shm is not None
        buf = shm.buf
        assert buf is not None
        assert isinstance(self.event, Event)
        self.event.wait()
        n = int.from_bytes(bytes(buf[0:4]), "little")
        method_name, *args = pickle.loads(bytes(buf[4 : n + 4]))
        self.event.clear()
        return method_name, args

    def write_shm(self, method_name: str, *args: object) -> None:
        assert self.world_size > 1 and self.rank == 0
        shm = self.shm
        assert shm is not None
        buf = shm.buf
        assert buf is not None
        assert isinstance(self.event, list)
        data = pickle.dumps([method_name, *args])
        n = len(data)
        buf[0:4] = n.to_bytes(4, "little")
        buf[4 : n + 4] = data
        for event in self.event:
            event.set()

    def call(self, method_name: str, *args: object) -> object:
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        method = getattr(self, method_name)
        return method(*args)

    def warmup_model(self) -> None:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_num_batched_tokens, max_model_len = (
            self.config.max_num_batched_tokens,
            self.config.max_model_len,
        )
        seq_len = min(max_num_batched_tokens, max_model_len)
        num_seqs = min(max_num_batched_tokens // seq_len, self.config.max_num_seqs)
        seqs = [Sequence([0] * seq_len) for _ in range(num_seqs)]
        for seq in seqs:
            seq.num_scheduled_tokens = seq_len
        self.run(seqs, True)
        torch.cuda.empty_cache()

    def allocate_kv_cache(self) -> None:
        config = self.config
        model_cfg = config.model_cfg
        free, total = torch.cuda.mem_get_info()
        used = total - free
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
        num_kv_heads = div_even(model_cfg.num_kv_heads, self.world_size)
        block_bytes = (
            2
            * model_cfg.num_layers
            * self.block_size
            * num_kv_heads
            * model_cfg.head_dim
            * model_cfg.dtype.itemsize
        )
        config.num_kvcache_blocks = (
            int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
        )
        assert config.num_kvcache_blocks > 0
        kv_cache = torch.empty(
            2,
            model_cfg.num_layers,
            config.num_kvcache_blocks,
            self.block_size,
            num_kv_heads,
            model_cfg.head_dim,
        )
        self.kv_cache = kv_cache
        layer_id = 0
        for module in self.model.modules():
            if isinstance(module, Attention):
                module.k_cache = kv_cache[0, layer_id]
                module.v_cache = kv_cache[1, layer_id]
                layer_id += 1

    def prepare_block_tables(self, seqs: list[Sequence]) -> torch.Tensor:
        max_len = max(len(seq.block_table) for seq in seqs)
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        return torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(
            non_blocking=True
        )

    def prepare_prefill(self, seqs: list[Sequence]) -> tuple[torch.Tensor, torch.Tensor]:
        input_ids: list[int] = []
        positions: list[int] = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping: list[int] = []
        block_tables = None
        for seq in seqs:
            start = seq.num_cached_tokens
            seqlen_q = seq.num_scheduled_tokens
            end = start + seqlen_q
            seqlen_k = end
            input_ids.extend(seq[start:end])
            positions.extend(range(start, end))
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
            if not seq.block_table:  # warmup
                continue
            start_block = start // self.block_size
            end_block = (end + self.block_size - 1) // self.block_size
            for i in range(start_block, end_block):
                slot_start = seq.block_table[i] * self.block_size
                if i == start_block:
                    slot_start += start % self.block_size
                if i != end_block - 1:
                    slot_end = seq.block_table[i] * self.block_size + self.block_size
                else:
                    slot_end = seq.block_table[i] * self.block_size + end - i * self.block_size
                slot_mapping.extend(range(slot_start, slot_end))
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:  # prefix cache
            block_tables = self.prepare_block_tables(seqs)
        input_ids_t = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(
            non_blocking=True
        )
        positions_t = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(
            non_blocking=True
        )
        cu_seqlens_q_t = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(
            non_blocking=True
        )
        cu_seqlens_k_t = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(
            non_blocking=True
        )
        slot_mapping_t = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(
            non_blocking=True
        )
        set_context(
            is_prefill=True,
            cu_seqlens_q=cu_seqlens_q_t,
            cu_seqlens_k=cu_seqlens_k_t,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            slot_mapping=slot_mapping_t,
            context_lens=None,
            block_tables=block_tables,
        )
        return input_ids_t, positions_t

    def prepare_decode(self, seqs: list[Sequence]) -> tuple[torch.Tensor, torch.Tensor]:
        input_ids: list[int] = []
        positions: list[int] = []
        slot_mapping: list[int] = []
        context_lens: list[int] = []
        for seq in seqs:
            input_ids.append(seq.last_token)
            positions.append(len(seq) - 1)
            context_lens.append(len(seq))
            slot_mapping.append(
                seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1
            )
        input_ids_t = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(
            non_blocking=True
        )
        positions_t = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(
            non_blocking=True
        )
        slot_mapping_t = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(
            non_blocking=True
        )
        context_lens_t = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).cuda(
            non_blocking=True
        )
        block_tables = self.prepare_block_tables(seqs)
        set_context(
            is_prefill=False,
            slot_mapping=slot_mapping_t,
            context_lens=context_lens_t,
            block_tables=block_tables,
        )
        return input_ids_t, positions_t

    def prepare_sample(self, seqs: list[Sequence]) -> torch.Tensor:
        temperatures = [seq.temperature for seq in seqs]
        return torch.tensor(temperatures, dtype=torch.float32, pin_memory=True).cuda(
            non_blocking=True
        )

    @torch.inference_mode()
    def run_model(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        is_prefill: bool,
    ) -> torch.Tensor:
        if is_prefill or self.enforce_eager or input_ids.size(0) > 512:
            logits = self.model.compute_logits(self.model(input_ids, positions))
            assert logits is not None
            return logits
        bs = input_ids.size(0)
        context = get_context()
        graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
        graph_vars = self.graph_vars
        graph_vars["input_ids"][:bs] = input_ids
        graph_vars["positions"][:bs] = positions
        graph_vars["slot_mapping"].fill_(-1)
        slot_mapping = context.slot_mapping
        context_lens = context.context_lens
        block_tables = context.block_tables
        assert slot_mapping is not None and context_lens is not None and block_tables is not None
        graph_vars["slot_mapping"][:bs] = slot_mapping
        graph_vars["context_lens"].zero_()
        graph_vars["context_lens"][:bs] = context_lens
        graph_vars["block_tables"][:bs, : block_tables.size(1)] = block_tables
        graph.replay()
        logits = self.model.compute_logits(graph_vars["outputs"][:bs])
        assert logits is not None
        return logits

    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int] | None:
        input_ids, positions = (
            self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
        )
        temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
        logits = self.run_model(input_ids, positions, is_prefill)
        token_ids: list[int] | None = None
        if self.rank == 0:
            assert temperatures is not None
            token_ids = self.sampler(logits, temperatures).tolist()
        reset_context()
        return token_ids

    @torch.inference_mode()
    def capture_cudagraph(self) -> None:
        config = self.config
        model_cfg = config.model_cfg
        max_bs = min(self.config.max_num_seqs, 512)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, model_cfg.hidden_size)
        self.graph_bs = [1, 2, 4, 8, *list(range(16, max_bs + 1, 16))]
        self.graphs = {}
        self.graph_pool = None

        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            set_context(
                is_prefill=False,
                slot_mapping=slot_mapping[:bs],
                context_lens=context_lens[:bs],
                block_tables=block_tables[:bs],
            )
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])  # warmup
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])  # capture
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            self.graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        self.graph_vars = GraphVars(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )
