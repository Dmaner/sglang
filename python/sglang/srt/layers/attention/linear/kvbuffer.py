"""Eager GDN KVBuffer reference (arXiv:2605.19049).

The pool owns the pending rows. Each (layer, physical slot) has its own
window, so batch row order and the number of live requests may change.
"""

import torch
import torch.nn.functional as F


def enabled(args, window):
    if not 0 <= window <= 64:
        raise ValueError("KVBUFFER_WINDOW must be in [0,64]")
    if not window:
        return False
    if args.enable_linear_replayssm:
        raise ValueError("KVBuffer cannot share a state pool with ReplaySSM")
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


class KVBuffer:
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
        state = base.float()
        for k, v, g, beta in log:
            state = state * g.exp()[:, None, None]
            error = v - (state @ k.unsqueeze(-1)).squeeze(-1)
            state = state + (beta[:, None] * error).unsqueeze(-1) * k.unsqueeze(-2)
        return state

    @classmethod
    def _append(cls, base, log, q, k, v, g, beta):
        # Cache raw projections, without a dependency on older corrected deltas.
        log.append((k.clone(), v.clone(), g.clone(), beta.clone()))
        state = cls._materialize(base, log)
        return (state @ q.unsqueeze(-1)).squeeze(-1)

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
