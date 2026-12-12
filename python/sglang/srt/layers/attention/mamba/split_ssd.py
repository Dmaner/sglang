"""Eager Mamba-2 prefill. See GPU Hierarchy Meets Structured Matrices, §3.

The parallel axis is the sequence segment. Each segment can contain multiple
smaller matrix tiles. Only the segment summaries participate in the serial scan.
"""

import torch
import torch.nn.functional as F


def _exclusive_intervals(x):
    # Entry i,j is sum(x[j+1:i+1]). Never subtract large cumulative sums.
    n = x.shape[-1]
    lower = torch.ones(n, n, device=x.device, dtype=torch.bool).tril(-1)
    return x.unsqueeze(-1).masked_fill(~lower, 0).cumsum(-2)


def hierarchical_segsum(log_decay: torch.Tensor, group_size: int = 8):
    """Causal log-decays in one tile, factorized into intra/inter-group sums."""
    n = log_decay.shape[-1]
    if n == 0 or group_size < 1 or n % group_size:
        raise ValueError("group_size must divide a non-empty tile")
    blocks = log_decay.unflatten(-1, (-1, group_size))
    prefix = blocks.cumsum(-1)
    suffix = F.pad(blocks[..., 1:].flip(-1).cumsum(-1).flip(-1), (0, 1))
    within = _exclusive_intervals(blocks)
    # Exclusive of both the source and destination groups.
    middle = _exclusive_intervals(prefix[..., -1])
    idx = torch.arange(n, device=log_decay.device)
    group = idx // group_size
    lane = idx % group_size
    i, j = group[:, None], group[None, :]
    across = (
        prefix.flatten(-2).unsqueeze(-1)
        + middle[..., (i - 1).clamp_min(0), j]
        + suffix.flatten(-2).unsqueeze(-2)
    )
    local = within[..., i, lane[:, None], lane[None, :]]
    result = torch.where(i == j, local, across)
    return result.masked_fill(idx[:, None] < idx[None, :], -torch.inf)


def split_ssd(
    x,
    dt,
    A,
    B,
    C,
    *,
    D,
    dt_bias,
    initial_states,
    out,
    state_dtype,
    segment_size=256,
    tile_size=64,
    **_,
):
    """Single-sequence adapter for MambaMixer2's chunk scan (no tracking)."""
    batch, tokens, heads, width = x.shape
    groups, size = B.shape[-2:]
    if (
        batch != 1
        or not tokens
        or heads % groups
        or segment_size < 1
        or tile_size < 1
        or segment_size % tile_size
        or tile_size % 8
    ):
        raise ValueError("Expected one sequence, grouped heads and whole 8-lane tiles")
    segments = (tokens + segment_size - 1) // segment_size
    tiles = segment_size // tile_size
    pad = segments * segment_size - tokens

    def pack(t):
        # [1,T,H,D] -> [tile,segment,H,token,D]
        t = F.pad(t.float(), (0, 0, 0, 0, 0, pad))
        return t.view(segments, tiles, tile_size, heads, -1).permute(1, 0, 3, 2, 4)

    delta = F.softplus(dt.float() + dt_bias.float())
    a = pack((delta * A.float()).unsqueeze(-1)).squeeze(-1)
    u = pack(x.float() * delta.unsqueeze(-1))
    b = pack(B.repeat_interleave(heads // groups, dim=2))
    c = pack(C.repeat_interleave(heads // groups, dim=2))
    rate = a.sum(-1).exp()[..., None, None]
    tails = F.pad(a[..., 1:].flip(-1).cumsum(-1).flip(-1), (0, 1)).exp()
    updates = (u * tails.unsqueeze(-1)).transpose(-1, -2) @ b

    # 1. Parallel zero-state segment summaries.
    summary = updates[0]
    for block in range(1, tiles):
        summary = rate[block] * summary + updates[block]
    # 2. Pass the real state only across segment boundaries.
    state = (
        x.new_zeros(heads, width, size, dtype=torch.float32)
        if initial_states is None
        else initial_states[0].float()
    )
    factors = rate.prod(0)
    entries = []
    for s in range(segments):
        entries.append(state)
        state = factors[s] * state + summary[s]

    # 3. Independent output scans, retaining at most one tile of causal weights.
    current = torch.stack(entries)
    results = []
    for block in range(tiles):
        weights = (c[block] @ b[block].transpose(-1, -2)) * hierarchical_segsum(
            a[block]
        ).exp()
        incoming = c[block] @ current.transpose(-1, -2)
        results.append(
            weights @ u[block] + a[block].cumsum(-1).exp().unsqueeze(-1) * incoming
        )
        current = rate[block] * current + updates[block]
    y = torch.cat(results, dim=2).transpose(1, 2).reshape(1, -1, heads, width)
    out.copy_(y[:, :tokens] + D.float().view(1, 1, heads, 1) * x.float())
    return None, state.unsqueeze(0).to(state_dtype), None
