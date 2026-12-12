"""Request-routed paired mixers (Morph / Flex, arXiv:2610.37432).

Model authors supply BOTH trained branches and the router. Constructing a
MorphMixer is the opt-in. Static Qwen or Kimi layers cannot supply these
weights. Use full, uncached prefill and eager decode with stable request slots.
"""

import copy
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import nn

from sglang.srt.model_executor.forward_mode import ForwardMode

if TYPE_CHECKING:
    from sglang.srt.mem_cache.radix_cache import RadixKey
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


class MorphRoutes:
    """Shared by the paired blocks of one model replica, indexed by pool row."""

    def __init__(self):
        self._routes: dict[int, tuple[int, ...]] = {}

    def finish(self, slots):
        for slot in slots:
            self._routes.pop(int(slot), None)

    def prefix(self, slot: int, block: int):
        path = self._routes.get(slot, ())
        return path[: block + 1] if len(path) > block else None

    def cache_key(self, key: "RadixKey", slot: int, block: int):
        """Only a fully known route can address this block's cache."""
        route = self.prefix(slot, block)
        if route is None:
            return None
        derived = copy.copy(key)
        # Preserve the raw token array, view limit, cache salt and MM metadata.
        derived.extra_key = json.dumps(
            ["morph", key.extra_key, route], separators=(",", ":")
        )
        return derived

    def select(self, block, slots, decisions=None):
        if block < 0 or len(set(slots)) != len(slots) or any(i < 0 for i in slots):
            raise ValueError("Expected distinct live request slots")
        if decisions is None:
            paths = [self.prefix(slot, block) for slot in slots]
            if any(path is None for path in paths):
                raise ValueError("Decode before route selection")
            return [path[-1] for path in paths]
        if len(decisions) != len(slots) or any(d not in (0, 1) for d in decisions):
            raise ValueError("Expected one binary decision per request")
        if block and any(len(self._routes.get(i, ())) != block for i in slots):
            raise ValueError("Incomplete or out-of-order prefill routing")
        # A complete prefill at block zero replaces any retired use of the slot.
        for slot, branch in zip(slots, decisions, strict=True):
            path = self._routes[slot] if block else ()
            self._routes[slot] = path + (branch,)
        return decisions


@dataclass(frozen=True)
class BranchBatch:
    """Indices for one branch; gather/scatter never mutates ForwardBatch."""

    forward_mode: ForwardMode
    req_pool_indices: torch.Tensor
    lengths: tuple[int, ...]
    token_indices: torch.Tensor
    positions: torch.Tensor
    out_cache_loc: torch.Tensor
    seq_lens: torch.Tensor


class MorphMixer(nn.Module):
    """Paired block before the shared residual and FFN.

    Branches implement (packed_hidden, BranchBatch) -> packed_hidden and
    own their respective KV / recurrent cache, indexed by the supplied rows.
    """

    def __init__(
        self,
        block: int,
        routes: MorphRoutes,
        gate: nn.Module,
        attention: nn.Module,
        recurrent: nn.Module,
    ):
        super().__init__()
        if block < 0 or any(
            not isinstance(m, nn.Module) for m in (gate, attention, recurrent)
        ):
            raise ValueError("Morph requires a router and two trained mixers")
        self.block = block
        self.routes = routes
        self.gate = gate
        self.branches = nn.ModuleList([attention, recurrent])

    def forward(self, hidden: torch.Tensor, batch: "ForwardBatch") -> torch.Tensor:
        if batch.forward_mode not in (ForwardMode.EXTEND, ForwardMode.DECODE):
            raise ValueError("Morph requires plain prefill or decode")
        if hidden.ndim != 2 or batch.batch_size == 0:
            raise ValueError("Expected nonempty packed hidden states")
        prefill = batch.forward_mode == ForwardMode.EXTEND
        slots_tensor = batch.req_pool_indices[: batch.batch_size]
        slots = slots_tensor.tolist()
        lengths = batch.extend_seq_lens_cpu if prefill else [1] * len(slots)
        if (
            not lengths
            or len(slots) != batch.batch_size
            or len(lengths) != len(slots)
            or min(lengths) < 1
            or sum(lengths) > len(hidden)
        ):
            raise ValueError("Invalid request lengths")
        if prefill and (
            batch.extend_prefix_lens_cpu is None
            or len(batch.extend_prefix_lens_cpu) != len(slots)
            or any(batch.extend_prefix_lens_cpu)
        ):
            raise ValueError("Disable radix reuse and chunked prefill before routing")
        sizes = torch.tensor(lengths, device=hidden.device)
        decisions = None
        if prefill:
            pooled = torch.segment_reduce(
                hidden[: sum(lengths)].float(), "mean", lengths=sizes
            )
            scores = self.gate(pooled.to(hidden.dtype))
            if scores.shape != (len(slots), 2):
                raise ValueError("Expected two router scores per request")
            decisions = scores.argmax(-1).tolist()
        decisions = self.routes.select(self.block, slots, decisions)
        token_rows = torch.repeat_interleave(
            torch.arange(len(slots), device=hidden.device),
            sizes,
            output_size=sum(lengths),
        )
        selected = torch.tensor(decisions, device=hidden.device)
        result = torch.zeros_like(hidden)
        for choice, branch in enumerate(self.branches):
            if choice not in decisions:
                continue
            rows = (selected == choice).nonzero().flatten()
            indices = (selected[token_rows] == choice).nonzero().flatten()
            sub = BranchBatch(
                batch.forward_mode,
                slots_tensor[rows],
                tuple(
                    n for n, c in zip(lengths, decisions, strict=True) if c == choice
                ),
                indices,
                batch.positions[indices],
                batch.out_cache_loc[indices],
                batch.seq_lens[rows],
            )
            value = branch(hidden.index_select(0, indices), sub)
            result.index_copy_(0, indices, value)
        return result
