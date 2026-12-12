"""PrefixChain: closed-loop, low-rank temporal checkpoints (arXiv:2611.40264).

The tree owns *handles*. Frames are immutable and own their tensors, so a
child can outlive the eviction and reuse of its parent's tree slot. Only the
target frame's convolution window is needed and stays in MambaCheckpointPool.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True, eq=False)
class _Frame:
    left: torch.Tensor
    right: torch.Tensor
    decay: torch.Tensor | None
    parent: _Frame | None
    depth: int

    def decode(self):
        residual = self.left.float() @ self.right.float()
        if self.parent is None:
            return residual
        return residual + self.decay * self.parent.decode()


class PrefixChainStore:
    """Per-layer, per-head SVD. Eager, lossy and deliberately opt-in."""

    max_depth = 4
    max_rank = 8

    def __init__(self, num_slots, head_v_dim, head_k_dim, dtype):
        self.num_slots = num_slots
        self.rank = min(self.max_rank, head_v_dim, head_k_dim)
        self.dtype = dtype
        self.frames: dict[int, _Frame] = {}

    @classmethod
    def capacity_bytes(cls, layers, slots, heads, v, k, dtype):
        # Worst case: all handles point to disjoint chains of full depth.
        count = layers * slots * heads * cls.max_depth
        return (count * min(cls.max_rank, v, k) * (v + k) * dtype.itemsize, count * 4)

    def mem_usage_bytes(self):
        seen = set()
        total = 0
        for frame in self.frames.values():
            while frame is not None and frame not in seen:
                seen.add(frame)
                for t in (frame.left, frame.right, frame.decay):
                    if t is not None:
                        total += t.numel() * t.element_size()
                frame = frame.parent
        return total

    def discard(self, slots):
        for slot in slots.reshape(-1).tolist():
            self.frames.pop(slot, None)

    def _encode(self, state, parent, decay):
        target = state.float()
        if parent is None or parent.depth >= self.max_depth:
            parent = decay = None
        else:
            previous = parent.decode()
            if decay is None:
                # SGLang's donation API does not carry interval gate products.
                # Fit a scalar per layer/head to the reconstructed predecessor.
                denom = previous.square().sum((-2, -1), keepdim=True)
                decay = (
                    (target * previous).sum((-2, -1), keepdim=True)
                    / denom.clamp_min(1e-20)
                ).clamp(0, 1)
            else:
                if decay.shape != target.shape[:-2]:
                    raise ValueError("Expected one GDN decay per layer and head")
                decay = decay.float().clone()[..., None, None]
            target = target - decay * previous
        u, s, vh = torch.linalg.svd(target, full_matrices=False)
        # Copy truncated views so the full SVD storage can be released.
        left = (u[..., : self.rank] * s[..., None, : self.rank]).to(self.dtype)
        right = vh[..., : self.rank, :].to(self.dtype, copy=True).contiguous()
        return _Frame(
            left, right, decay, parent, 1 if parent is None else parent.depth + 1
        )

    @torch.no_grad()
    def store_from_pool(
        self, src_temporal, src_slots, dst_slots, *, parents=None, decays=None
    ):
        destination = dst_slots.reshape(-1).tolist()
        if len(destination) != src_slots.numel() or any(
            not 0 < i <= self.num_slots for i in destination
        ):
            raise ValueError("Invalid checkpoint destination")
        if len(set(destination)) != len(destination):
            raise ValueError("Duplicate checkpoint slots")
        prior = (
            parents.reshape(-1).tolist()
            if parents is not None
            else [None] * len(destination)
        )
        if len(prior) != len(destination):
            raise ValueError("Expected one parent slot per checkpoint")
        # Resolve all parents against the pre-store generation.
        states = src_temporal.index_select(1, src_slots.reshape(-1).long())
        encoded = {}
        for i, slot in enumerate(destination):
            parent = self.frames.get(prior[i])
            encoded[slot] = self._encode(
                states[:, i], parent, None if decays is None else decays[:, i]
            )
        self.frames.update(encoded)

    def copy_to_pool(self, dst_temporal, src_slots, dst_slots):
        source = src_slots.reshape(-1).tolist()
        if len(source) != dst_slots.numel():
            raise ValueError("Unpaired checkpoint restore")
        if not source:
            return
        # A missing live handle is an invariant violation. Never substitute zeros
        # or a different prefix behind the scheduler's existing KV decision.
        frames = [self.frames[i] for i in source]
        values = torch.stack([frame.decode() for frame in frames], dim=1)
        dst_temporal.index_copy_(
            1, dst_slots.reshape(-1).long(), values.to(dst_temporal.dtype)
        )
