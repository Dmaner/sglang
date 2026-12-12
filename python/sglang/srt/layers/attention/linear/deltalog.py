"""Eager GDN DeltaLog reference (arXiv:2608.15533).

The pool owns the pending rows. Each (layer, physical slot) has its own
window, so batch row order and the number of live requests may change.
"""

import torch
import torch.nn.functional as F


def enabled(args, window):
    if not 0 <= window <= 64:
        raise ValueError("DELTALOG_WINDOW must be in [0,64]")
    if not window:
        return False
    if args.enable_linear_replayssm:
        raise ValueError("DeltaLog cannot share a state pool with ReplaySSM")
    return (
        (
            args.disable_decode_cuda_graph
            or getattr(args, "cuda_graph_backend_decode", None) == "disabled"
        )
        and (
            args.disable_prefill_cuda_graph
            or getattr(args, "cuda_graph_backend_prefill", None) == "disabled"
        )
        and args.disable_overlap_schedule
        and not args.speculative_algorithm
        and not args.enable_unified_memory
        and not args.enable_hierarchical_cache
        and not args.enable_mis
        and args.pp_size == 1
        and args.disaggregation_mode == "null"
    )


class DeltaLog:
    def __init__(self, window):
        if not 1 <= window <= 64:
            raise ValueError("invalid window")
        self.window = window
        self.layers = {}

    def finish(self, indices=None, *, discard=False):
        """Materialize before sharing. An overwritten destination can be dropped."""
        slots = (
            None
            if indices is None
            else set(torch.as_tensor(indices).reshape(-1).tolist())
        )
        for base, rows in self.layers.values():
            for slot in list(rows) if slots is None else slots.intersection(rows):
                if not discard:
                    base[slot].copy_(self._materialize(base[slot], rows[slot]))
                del rows[slot]

    @staticmethod
    def _materialize(base, log):
        now = log[-1][2]
        state = base.float() * now.exp()[:, None, None]
        for k, d, stamp in log:
            update = d * (now - stamp).exp()[:, None]
            state = state + update.unsqueeze(-1) * k.unsqueeze(-2)
        return state

    @staticmethod
    def _append(base, log, q, k, v, g, beta):
        now = g if not log else log[-1][2] + g
        # Two matrix-vector products read the base without expanding a
        # temporary V x K state for every pending update.
        projections = base.float() @ torch.stack((k, q), dim=-1)
        projections = projections * now.exp()[:, None, None]
        for old_k, d, stamp in log:
            weights = torch.stack(((old_k * k).sum(-1), (old_k * q).sum(-1)), dim=-1)
            projections = projections + (d * (now - stamp).exp()[:, None]).unsqueeze(
                -1
            ) * weights.unsqueeze(-2)
        d = beta[:, None] * (v - projections[..., 0])
        log.append((k.clone(), d, now.clone()))
        return projections[..., 1] + d * (k * q).sum(-1, keepdim=True)

    @torch.no_grad()
    def decode(
        self, layer, packed, a, b, base, indices, *, track=None, round_beta=False
    ):
        batch = packed.shape[0]
        slots = indices.reshape(-1).tolist()
        live = [s for s in slots if s >= 0]
        if (
            len(slots) != batch
            or len(live) != len(set(live))
            or any(s >= base.size(0) for s in live)
        ):
            raise ValueError("expected one row per live GDN slot")
        if layer.layer_id not in self.layers:
            self.layers[layer.layer_id] = (base, {})
        original, rows = self.layers[layer.layer_id]
        if original.data_ptr() != base.data_ptr():
            raise ValueError("state pool changed during deferred decode")
        heads = layer.num_v_heads
        width = layer.head_k_dim

        def normalize(x):
            x = x.reshape(batch, -1, width).float()
            if heads % x.shape[1]:
                raise ValueError("invalid GDN head ratio")
            unit = x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)
            return unit.repeat_interleave(heads // x.shape[1], dim=1)

        out = packed.new_zeros((1, batch, heads, layer.head_v_dim))
        if not live:
            return out
        q, k, v = packed.split((layer.q_dim, layer.k_dim, layer.v_dim), dim=-1)
        q = normalize(q) * width**-0.5
        k = normalize(k)
        v = v.reshape(batch, heads, layer.head_v_dim).float()
        g = -layer.A_log.float().reshape(1, heads).exp() * F.softplus(
            a.float().reshape(batch, heads) + layer.dt_bias.float().reshape(1, heads)
        )
        beta = b.float().reshape(batch, heads).sigmoid()
        if round_beta:
            beta = beta.to(b.dtype).float()
        flush = [False] * batch if track is None else track.reshape(-1).tolist()
        if len(flush) != batch:
            raise ValueError("track mask size mismatch")
        for i, slot in enumerate(slots):
            if slot < 0:
                continue
            log = rows.setdefault(slot, [])
            out[0, i] = self._append(base[slot], log, q[i], k[i], v[i], g[i], beta[i])
            if len(log) >= self.window or flush[i]:
                base[slot].copy_(self._materialize(base[slot], log))
                del rows[slot]
        return out
