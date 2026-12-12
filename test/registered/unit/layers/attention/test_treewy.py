import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F

from sglang.srt.layers.attention.linear.treewy import commit, verify
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=7, suite="base-a-test-cpu")


class TestTreeWY(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(113)
        self.layer = NS(
            layer_id=4,
            A_log=torch.randn(2),
            dt_bias=torch.randn(2),
            q_dim=4,
            k_dim=4,
            v_dim=6,
            num_q_heads=1,
            num_k_heads=1,
            num_v_heads=2,
            head_q_dim=4,
            head_k_dim=4,
            head_v_dim=3,
            conv_weights=None,
            bias=None,
            activation="silu",
        )
        self.pool = torch.randn(9, 2, 3, 4)
        self.before = self.pool.clone()
        self.ids = torch.tensor([4, 2, 5])
        self.parents = torch.tensor(
            [[-1, 0, 0, 1, 2], [-1, 0, 1, 2, 3], [-1, 0, 1, 1, 1]]
        )
        self.q = torch.randn(1, 15, 1, 4)
        self.k = torch.randn_like(self.q)
        self.v = torch.randn(1, 15, 2, 3)
        self.a, self.b = torch.randn(2, 15, 2)

    def serial(self):
        all_states = []
        outputs = []
        for r, slot in enumerate(self.ids):
            states = []
            for i in range(5):
                idx = 5 * r + i
                parent = self.parents[r, i]
                s = self.before[slot].double() if i == 0 else states[parent]
                g = -self.layer.A_log.double().exp() * F.softplus(
                    self.a[idx].double() + self.layer.dt_bias.double()
                )
                s = s * g.exp()[:, None, None]

                def norm(t):
                    t = t[0, idx, 0].double()
                    return t / (t.dot(t) + 1e-6).sqrt()

                k = norm(self.k)
                d = self.b[idx].double().sigmoid()[:, None] * (
                    self.v[0, idx].double() - s @ k
                )
                states.append(s + d[:, :, None] * k)
                outputs.append(states[-1] @ norm(self.q) / 2)
            all_states.append(torch.stack(states))
        return torch.stack(outputs)[None].float(), torch.stack(all_states).float()

    def run_verify(self, topk=2):
        return verify(
            self.layer,
            self.q,
            self.k,
            self.v,
            self.a,
            self.b,
            self.parents if topk > 1 else None,
            self.pool,
            self.ids,
            topk,
        )

    def test_branching_single_solve_and_continuation(self):
        expected, states = self.serial()
        with patch.object(
            torch.linalg, "solve_triangular", wraps=torch.linalg.solve_triangular
        ) as solve:
            y, record = self.run_verify()
            self.assertEqual(solve.call_count, 1)
        torch.testing.assert_close(y, expected)
        torch.testing.assert_close(self.pool, self.before, rtol=0, atol=0)
        pending = {4: record}
        commit(
            pending,
            self.ids,
            torch.tensor([4, 0, -1]),
            torch.tensor([6, 7, -1]),
            torch.tensor([2, -1, -1]),
        )
        self.assertFalse(pending)
        target = self.before.clone()
        target[4] = states[0, 4]
        target[2] = states[1, 0]
        target[6] = states[0, 2]
        torch.testing.assert_close(self.pool, target)
        self.before = target
        self.q.neg_()
        torch.testing.assert_close(self.run_verify()[0], self.serial()[0])

    def test_chain(self):
        self.parents[:] = torch.arange(5) - 1
        expected, states = self.serial()
        y, record = self.run_verify(1)
        torch.testing.assert_close(y, expected)
        commit({4: record}, self.ids, torch.tensor([4, 3, 2]), None, None)
        torch.testing.assert_close(
            self.pool[self.ids], states[torch.arange(3), [4, 3, 2]]
        )

    def test_invalid_and_pad(self):
        self.ids[-1] = -1
        self.parents[-1] = 999
        out, record = self.run_verify()
        self.assertEqual(torch.count_nonzero(out[0, -5:]), 0)
        with self.assertRaises(ValueError):
            commit({4: record}, self.ids, torch.tensor([0, 7, -1]), None, None)
        with self.assertRaises(ValueError):
            self.parents[0, 2] = 2
            self.run_verify()
        with self.assertRaises(ValueError):
            self.parents = None
            self.run_verify()
        torch.testing.assert_close(self.pool, self.before)

    def test_allocation_guard(self):
        from sglang.srt.mem_cache import kv_cache_configurator as cfg

        graph = NS(disable_decode_cuda_graph=True, disable_prefill_cuda_graph=True)
        args = NS(
            graph=graph,
            mamba=NS(enable_linear_replayssm_spec=False, enable_linear_replayssm=False),
            features=NS(enable_mis=False),
        )
        obj = NS(
            device="cuda:0",
            spec_algorithm=NS(is_none=lambda: False),
            is_draft_worker=False,
            hybrid_gdn_config=object(),
            allocate_intermediate_ssm=True,
            _linear_lossless_verify_enabled=lambda: False,
        )
        with (
            patch.multiple(
                cfg,
                get_parallel=lambda: NS(pp_size=1, dcp_enabled=False),
                get_disagg=lambda: NS(disaggregation_mode="null"),
                get_exec=lambda: args,
                get_schedule=lambda: NS(disable_overlap_schedule=True),
                get_spec=lambda: NS(
                    speculative_eagle_topk=2, speculative_algorithm="EAGLE"
                ),
                get_memory=lambda: NS(enable_unified_memory=False),
            ),
            cfg.envs.SGLANG_ENABLE_TREEWY.override(True),
        ):
            guard = cfg.KVCacheConfigurator._use_treewy
            self.assertTrue(guard(obj))
            graph.disable_decode_cuda_graph = False
            self.assertFalse(guard(obj))
            graph.disable_decode_cuda_graph = True
            obj.hybrid_gdn_config = None
            self.assertFalse(guard(obj))

    def test_backend_and_commit_without_ssm_scratch(self):
        from sglang.srt.layers.attention import hybrid_linear_attn_backend as hybrid
        from sglang.srt.layers.attention.linear import gdn_backend as gdn

        cache = gdn.MambaPool.SpeculativeState(
            temporal=self.pool,
            conv=[None],
            intermediate_conv_window=[None],
            intermediate_ssm=None,
            replayssm_rawv=None,
            replayssm_d=None,
        )
        full = NS(
            temporal=self.pool[None], intermediate_ssm=None, intermediate_ssm_u=None
        )
        pool = NS(
            verify_scratch_by_request_unit=False,
            replayssm_is_kda=False,
            replayssm_is_mamba2=False,
            get_speculative_mamba2_params_all_layers=lambda: full,
        )
        meta = NS(
            query_start_loc=torch.arange(4) * 5,
            mamba_cache_indices=self.ids,
            retrieve_next_token=None,
            retrieve_next_sibling=None,
            retrieve_parent_token=self.parents,
            verify_scratch_rows=None,
        )
        batch = NS(
            forward_mode=NS(is_target_verify=lambda: True),
            req_pool_indices=torch.arange(3),
            spec_info=NS(draft_token_num=5),
        )
        backend = NS(
            topk=2,
            req_to_token_pool=NS(size=9, treewy_enabled=True),
            kernel_dispatcher=NS(verify_conv_update=lambda x, *a, **kw: x),
            prefill_graph_metadata=None,
            forward_metadata=meta,
            state_layer_cache=lambda i: cache,
            mis_metadata=None,
            verify_intermediate_state_indices=torch.arange(9),
            state_pool=pool,
            requires_contiguous_prefill_state=False,
            _use_strided_target_verify_qkv=False,
            _treewy_pending={},
            accept_lens_pool=None,
        )
        expected, states = self.serial()
        packed = torch.cat([x.reshape(15, -1) for x in (self.q, self.k, self.v)], dim=1)
        with patch.object(gdn, "is_cuda", return_value=False):
            out = gdn.GDNAttnBackend.forward_extend(
                backend, self.layer, batch, packed, self.a, self.b
            )
        torch.testing.assert_close(out, expected)
        model = NS(
            linear_attn_backend=backend, _update_ple_state_after_mtp_verify=Mock()
        )
        with patch.object(hybrid, "scatter_mamba_states_after_mtp_verify") as scatter:
            hybrid.HybridLinearAttnBackend.update_mamba_state_after_mtp_verify(
                model,
                torch.tensor([4, 4, 4]),
                None,
                None,
                None,
                state_slots=NS(working=self.ids, track=None),
            )
            self.assertTrue(scatter.call_args.kwargs["skip_ssm"])
        self.assertFalse(backend._treewy_pending)
        torch.testing.assert_close(self.pool[self.ids], states[:, -1])
