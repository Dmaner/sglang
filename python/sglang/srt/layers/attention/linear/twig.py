"""Eager GDN tree verification using Twig's triangular form (arXiv:2608.01651v2).

The inputs to verify_tree are post-convolution projections, with a real root
token at node zero. SGLang uses value-major recurrent state [H,V,K].
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F


def normalized_heads(x: torch.Tensor, heads: int) -> torch.Tensor:
    """Match the grouped GDN recurrent kernel's FP32 normalization."""
    if heads % x.shape[-2]:
        raise ValueError("Expected a whole number of value heads per key head")
    x = x.float()
    unit = x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6)
    return unit.repeat_interleave(heads // x.shape[-2], dim=-2)


@dataclass
class TreeFactors:
    initial: torch.Tensor
    keys: torch.Tensor
    updates: torch.Tensor
    path: torch.Tensor
    decay: torch.Tensor

    def state_at(self, steps: torch.Tensor) -> torch.Tensor:
        """One local node ID per request. Negative means keep the initial state."""
        batch, heads, nodes, _ = self.keys.shape
        if steps.shape != (batch,) or (steps >= nodes).any():
            raise ValueError("Verify endpoints must be local node IDs")
        rows = torch.arange(batch, device=steps.device)
        end = steps.long().clamp_min(0)
        weights = self.path.transpose(1, 2)[rows, end]
        decay = self.decay.transpose(1, 2)[rows, end]
        result = decay.unsqueeze(-1) * self.initial + self.updates.transpose(-1, -2) @ (
            weights.unsqueeze(-1) * self.keys
        )
        return torch.where((steps < 0)[:, None, None, None], self.initial, result)

    def write_selected(self, scratch, rows, steps):
        state = self.state_at(steps)
        valid = steps >= 0
        scratch[rows[valid].long(), steps[valid].long()] = state[valid].to(
            scratch.dtype
        )


def verify_tree(q, k, v, log_decay, beta, parents, initial):
    """Batched inputs [batch, nodes, heads, dim], gates [batch, nodes, Hv]."""
    batch, nodes, heads, width = v.shape
    if (
        not nodes
        or parents.shape != (batch, nodes)
        or initial.shape != (batch, heads, width, k.size(-1))
    ):
        raise ValueError("Expected one tree and one initial GDN state per row")
    # The convolution leaves the root's parent undefined. Ignore that column.
    children = parents[:, 1:].long()
    ids = torch.arange(nodes, device=q.device)
    if ((children < 0) | (children >= ids[1:])).any():
        raise ValueError("Each non-root node needs a preceding parent")
    p = F.pad(children, (1, 0), value=-1)
    adjacency = (p[:, :, None] == ids).unsqueeze(1)
    eye = torch.eye(nodes, device=q.device, dtype=torch.float32)
    gate = log_decay.float().transpose(1, 2).unsqueeze(-1).exp()
    strength = beta.float().transpose(1, 2).unsqueeze(-1)
    # W[i,j] includes all gates after ancestor j up to i. A triangular
    # solve avoids division by a prefix product that may have underflowed.
    path = torch.linalg.solve_triangular(
        eye - gate * adjacency,
        eye.expand(batch, heads, -1, -1),
        upper=False,
        unitriangular=True,
    )
    decay = path[..., :1] * gate[:, :, :1]
    keys = normalized_heads(k, heads).transpose(1, 2)
    query = normalized_heads(q, heads).transpose(1, 2) * (k.size(-1) ** -0.5)
    base = initial.float()
    kt = keys.transpose(-1, -2)
    system = eye + strength * ((keys @ kt) * path.tril(-1))
    rhs = strength * (
        v.float().transpose(1, 2) - decay * (keys @ base.transpose(-1, -2))
    )
    updates = torch.linalg.solve_triangular(
        system, rhs, upper=False, unitriangular=True
    )
    out = decay * (query @ base.transpose(-1, -2)) + ((query @ kt) * path) @ updates
    factors = TreeFactors(base, keys, updates, path, decay)
    return out.transpose(1, 2).contiguous().to(q.dtype), factors


def verify_packed(layer, q, k, v, a, b, parents, pool, slots, round_beta):
    batch, nodes = parents.shape
    log_decay = -layer.A_log.float().exp() * F.softplus(
        a.float() + layer.dt_bias.float()
    )
    beta = b.float().sigmoid()
    if round_beta:
        beta = beta.to(b.dtype)
    out, factors = verify_tree(
        *(t.reshape(batch, nodes, *t.shape[-2:]) for t in (q, k, v)),
        log_decay.reshape(batch, nodes, -1),
        beta.reshape(batch, nodes, -1),
        parents,
        pool.index_select(0, slots.long()),
    )
    return out.view_as(v), factors


def materialize_endpoints(pending, accepted, tracked):
    """Write just the rows the existing conv/SSM scatter will consume."""
    for factors, scratch, rows in pending.values():
        if tracked is not None:
            factors.write_selected(scratch, rows, tracked)
        factors.write_selected(scratch, rows, accepted)
    pending.clear()
