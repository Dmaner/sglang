"""Bounded, state-only GDN reconstruction for eager prefill (FrontierReplay)."""

from dataclasses import dataclass
from itertools import accumulate

import torch

from sglang.srt.layers.attention.mamba.prefill_track_metadata import (
    build_prefill_track_plan,
)


def normalized_heads(x: torch.Tensor, heads: int) -> torch.Tensor:
    """Match the grouped GDN recurrent kernel's FP32 normalization."""
    if heads % x.shape[-2]:
        raise ValueError("Expected a whole number of value heads per key head")
    x = x.float()
    unit = x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6)
    return unit.repeat_interleave(heads // x.shape[-2], dim=-2)


@dataclass
class FrontierLog:
    # Own all log tensors: the normal prefill may immediately reuse its inputs.
    row: int
    start: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    g: torch.Tensor
    beta: torch.Tensor

    def state_at(self, length: int):
        if not 0 <= length <= len(self.k):
            raise ValueError("Frontier outside recorded interval")
        state = self.start.float()
        keys = normalized_heads(self.k[:length], state.shape[-3])
        for i, key in enumerate(keys):
            state = self.g[i].float().exp()[:, None, None] * state
            predicted = (state * key[:, None, :]).sum(-1)
            u = self.beta[i].float()[:, None] * (self.v[i].float() - predicted)
            state = state + u[:, :, None] * key[:, None, :]
        return state


def capture_frontiers(batch, chunk_size, pool, slots, k, v, g, beta, window=256):
    """Capture all h-sourced rows or fall back for the entire layer.

    The scheduler encodes some interior boundaries as depth + 1. Reuse the
    native host plan so this replay and the existing conv snapshot agree.
    Final-state rows are still handled by _track_mamba_state_extend.
    """
    lengths = batch.extend_seq_lens_cpu
    plan = build_prefill_track_plan(
        batch.mamba_prefill_track_mask_cpu,
        batch.mamba_track_seqlens_cpu,
        lengths,
        batch.extend_prefix_lens_cpu,
        chunk_size,
        mamba2=False,
    )
    offsets = list(accumulate(lengths, initial=0))
    if not plan.h_rows or offsets[-1] > k.shape[1]:
        return None
    targets = [(row, plan.chunk_indices[row] * chunk_size) for row in plan.h_rows]
    if any(not 0 < n <= min(window, lengths[row]) for row, n in targets):
        return None
    # Gather before the dispatcher's in-place update. Slot IDs remain on-device.
    indices = torch.tensor(plan.h_rows, device=slots.device)
    starts = pool.index_select(0, slots.index_select(0, indices).long())
    logs = []
    for start, (row, length) in zip(starts, targets):
        offset = offsets[row]
        logs.append(
            FrontierLog(
                row,
                start,
                *(t[0, offset : offset + length].clone() for t in (k, v, g, beta)),
            )
        )
    return logs


def replay_frontiers(logs, batch_size):
    """Output rows follow batch indices, just like the native track_state buffer."""
    snapshots = logs[0].start.new_empty(
        (batch_size, *logs[0].start.shape), dtype=torch.float32
    )
    for log in logs:
        snapshots[log.row] = log.state_at(len(log.k))
    return snapshots
