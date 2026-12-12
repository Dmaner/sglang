"""TreeWY (arXiv:2608.20961) for fixed-width eager GDN verification."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F


def parent_table(parents, batch, nodes, topk, device):
    if parents is None:
        if topk != 1:
            raise ValueError(
                "TreeWY requires convolution parents for a branching draft"
            )
        parents = (torch.arange(nodes, device=device) - 1).expand(batch, nodes)
    if parents.shape != (batch, nodes) or nodes < 1:
        raise ValueError("expected a rectangular tree with a real root")
    p = parents.long()
    if ((p[:, 1:] < 0) | (p[:, 1:] >= torch.arange(1, nodes, device=device))).any():
        raise ValueError("parents must precede their children")
    return p


@dataclass
class TreeWY:
    pool: torch.Tensor
    slots: torch.Tensor
    keys: torch.Tensor
    delta: torch.Tensor
    paths: torch.Tensor
    decay: torch.Tensor

    def endpoints(self, rows, steps):
        """Re-read unmodified working rows. Retain no dense pool snapshots."""
        base = self.pool.index_select(0, self.slots[rows]).float()
        weights = self.paths.transpose(1, 2)[rows, steps]
        initial_scale = self.decay.transpose(1, 2)[rows, steps]
        return (
            initial_scale[..., None] * base
            + self.delta[rows].transpose(-1, -2)
            @ (weights[..., None] * self.keys[rows])
        ).to(self.pool.dtype)


def verify(layer, q, k, v, a, b, parents, pool, slots, topk, round_beta=False):
    """Inputs are post-convolution projections in [1, B*N, H, D] layout."""
    slots = slots.reshape(-1).long().clone()
    batch = slots.numel()
    if batch == 0 or v.size(1) % batch or (slots >= pool.size(0)).any():
        raise ValueError("invalid TreeWY batch or pool indices")
    nodes = v.size(1) // batch
    heads = v.size(2)
    if parents is not None and (slots < 0).any():
        # Padding has no meaningful parent table.
        parents = torch.where((slots >= 0)[:, None], parents, 0)
    p = parent_table(parents, batch, nodes, topk, q.device)

    def unit(x):
        if heads % x.size(2):
            raise ValueError("non-integral GDN head ratio")
        t = x.reshape(batch, nodes, x.size(2), -1).transpose(1, 2).float()
        t = t * torch.rsqrt(t.square().sum(-1, keepdim=True) + 1e-6)
        return t.repeat_interleave(heads // x.size(2), dim=1)

    keys = unit(k)
    queries = unit(q) * (k.size(-1) ** -0.5)
    values = v.reshape(batch, nodes, heads, -1).float().transpose(1, 2)
    log_decay = -layer.A_log.float().reshape(heads).exp() * F.softplus(
        a.float().reshape(batch, nodes, heads) + layer.dt_bias.float().reshape(heads)
    )
    gate = log_decay.transpose(1, 2).exp().unsqueeze(-1)
    strength = (
        b.float().reshape(batch, nodes, heads).transpose(1, 2).sigmoid().unsqueeze(-1)
    )
    if round_beta:
        strength = strength.to(b.dtype).float()

    # Each path includes its own update with weight 1. Extend its parent's
    # row by the child's decay. No prefix-product division or second solve.
    paths = gate.new_zeros((batch, heads, nodes, nodes))
    paths.diagonal(dim1=-2, dim2=-1).fill_(1)
    rows = torch.arange(batch, device=q.device)
    for i in range(1, nodes):
        paths[:, :, i, :i] = gate[:, :, i] * paths[rows, :, p[:, i], :i]
    decay = paths[..., 0:1] * gate[:, :, :1]
    initial = pool.index_select(0, slots.clamp_min(0)).float().transpose(-1, -2)
    kt = keys.transpose(-1, -2)
    system = strength * ((keys @ kt) * paths.tril(-1))
    system.diagonal(dim1=-2, dim2=-1).fill_(1)
    rhs = strength * (values - decay * (keys @ initial))
    delta = torch.linalg.solve_triangular(system, rhs, upper=False, unitriangular=True)
    read = decay * (queries @ initial) + ((queries @ kt) * paths) @ delta
    read.masked_fill_((slots < 0)[:, None, None, None], 0)
    return read.transpose(1, 2).reshape_as(v).to(v.dtype), TreeWY(
        pool, slots, keys, delta, paths, decay
    )


def commit(pending, working, accepted, tracking, tracked):
    """Reconstruct both endpoints from the same initial state in each layer."""
    if not pending:
        raise RuntimeError("no pending TreeWY verification")
    first = next(iter(pending.values()))
    n = working.numel()
    working = working.long().reshape(-1)
    if not torch.equal(first.slots[:n], working) or (first.slots[n:] >= 0).any():
        raise ValueError("TreeWY commit rows differ from verification")
    if (tracking is None) != (tracked is None):
        raise ValueError("tracking slots and endpoints must travel together")

    def selected(dest, steps):
        dest = dest.long().reshape(-1)
        steps = steps.long().reshape(-1)
        if len(dest) != n or len(steps) != n:
            raise ValueError("invalid endpoint batch")
        mask = (working >= 0) & (dest >= 0) & (steps >= 0)
        rows = torch.where(mask)[0]
        return rows, dest[mask], steps[mask]

    groups = [selected(working, accepted)]
    if tracking is not None:
        groups.append(selected(tracking, tracked))
    rows, dest, steps = (torch.cat(t) for t in zip(*groups))
    if (
        dest.unique().numel() != dest.numel()
        or (dest >= first.pool.size(0)).any()
        or (steps >= first.keys.size(2)).any()
    ):
        raise ValueError("invalid endpoint or aliasing slot")
    if any(
        not torch.equal(f.slots, first.slots)
        or f.pool.shape[0] != first.pool.shape[0]
        or f.keys.size(2) != first.keys.size(2)
        for f in pending.values()
    ):
        raise ValueError("inconsistent per-layer verification")
    for f in pending.values():
        if rows.numel():
            f.pool.index_copy_(0, dest, f.endpoints(rows, steps))
    pending.clear()
