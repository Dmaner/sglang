import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.linear.frontier_replay import (
    capture_frontiers,
    replay_frontiers,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestFrontierReplay(unittest.TestCase):
    def setUp(self):
        # First row is final, second is forced to depth 320 by a +1
        # sentinel, third is untracked, fourth has a natural remainder.
        self.batch = SimpleNamespace(
            mamba_prefill_track_mask_cpu=[True, True, False, True],
            mamba_track_seqlens_cpu=[64, 321, -1, 131],
            extend_seq_lens_cpu=[64, 128, 5, 67],
            extend_prefix_lens_cpu=[0, 256, 0, 64],
        )
        rng = torch.Generator().manual_seed(718)

        def rand(*shape):
            return torch.randn(*shape, generator=rng)

        self.pool = rand(7, 4, 3, 5)
        self.slots = torch.tensor([2, 4, 6, 1], dtype=torch.int32)
        self.tensors = [
            rand(1, 264, 2, 5),
            rand(1, 264, 4, 3),
            -rand(1, 264, 4).abs(),
            rand(1, 264, 4).sigmoid(),
        ]

    def test_after_inplace_prefill(self):
        k, v, g, b = [t.clone().double()[0] for t in self.tensors]
        original = self.pool.clone()
        logs = capture_frontiers(self.batch, 64, self.pool, self.slots, *self.tensors)
        self.assertEqual([(log.row, len(log.k)) for log in logs], [(1, 64), (3, 64)])
        for t in self.tensors:
            t.zero_()
        self.pool.fill_(42)
        snapshots = replay_frontiers(logs, 4)
        for log, offset in zip(logs, (64, 197)):
            state = original[self.slots[log.row]].double()
            torch.testing.assert_close(log.state_at(0), state.float())
            for i in range(offset, offset + 64):
                key = k[i].repeat_interleave(2, dim=0)
                key = key / torch.sqrt((key**2).sum(-1, keepdim=True) + 1e-6)
                state = state * g[i].exp()[:, None, None]
                diff = v[i] - torch.einsum("hvk,hk->hv", state, key)
                state += torch.einsum("h,hv,hk->hvk", b[i], diff, key)
            torch.testing.assert_close(snapshots[log.row], state.float())
            with self.assertRaises(ValueError):
                log.state_at(65)
        self.assertTrue((self.pool == 42).all())

    def test_backend_preserves_final_state_and_conv(self):
        from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend

        # Exercise the live routing and scatter. Only the GPU kernels are stubbed.
        backend = object.__new__(GDNAttnBackend)
        backend._mamba_chunk_size = 64
        backend._use_strided_target_verify_qkv = True
        backend.prefill_graph_metadata = backend.mis_metadata = None
        backend.state_pool = None
        backend.requires_contiguous_prefill_state = False
        pools = SimpleNamespace(
            conv=[torch.zeros(4, 6, 3)], temporal=torch.ones(4, 1, 2, 2)
        )
        backend.state_layer_cache = Mock(return_value=pools)
        backend._convolve_prefill = lambda layer, batch, x, conv, indices: x
        backend._prefill_gates = Mock(return_value=(torch.zeros(1, 65, 1),) * 2)
        backend.forward_metadata = SimpleNamespace(
            query_start_loc=torch.tensor([0, 65]),
            mamba_cache_indices=torch.tensor([1]),
            retrieve_next_token=None,
            retrieve_next_sibling=None,
            retrieve_parent_token=None,
            has_mamba_track_mask=True,
            track_conv_indices=torch.tensor([[61, 62, 63]]),
            conv_states_mask_indices=torch.tensor([2]),
            track_ssm_h_src=torch.tensor([1]),
            track_ssm_h_batch_src=torch.tensor([0]),
            track_ssm_h_dst=torch.tensor([2]),
            track_ssm_recompute_dst=None,
            track_ssm_final_src=torch.tensor([], dtype=torch.long),
            state_checkpoint_cu_starts=None,
            num_state_checkpoints=0,
            state_checkpoint_every_n_tokens=0,
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            batch_size=1,
            mamba_prefill_track_mask_cpu=[True],
            mamba_track_seqlens_cpu=[65],
            extend_seq_lens_cpu=[65],
            extend_prefix_lens_cpu=[0],
            extend_prefix_lens=torch.tensor([0]),
        )
        layer = SimpleNamespace(
            layer_id=0,
            q_dim=2,
            k_dim=2,
            v_dim=2,
            num_q_heads=1,
            num_k_heads=1,
            num_v_heads=1,
            head_q_dim=2,
            head_k_dim=2,
            head_v_dim=2,
            A_log=torch.zeros(1),
            dt_bias=torch.zeros(1),
        )
        x = torch.arange(390, dtype=torch.float32).view(65, 6)

        def extend(**kwargs):
            self.assertFalse(kwargs["needs_track_state"])
            self.assertIsNone(kwargs["track_state"])
            kwargs["ssm_states"][1].fill_(42)
            return kwargs["v"], None, None

        backend.kernel_dispatcher = SimpleNamespace(
            extend_kernel=SimpleNamespace(defers_prefill_gates=False),
            extend=extend,
        )
        with envs.SGLANG_ENABLE_FRONTIER_REPLAY.override(True):
            output = backend.forward_extend(layer, batch, x, None, None)
        torch.testing.assert_close(output[0, :, 0], x[:, 4:])
        torch.testing.assert_close(pools.conv[0][2], x[61:64].T)
        self.assertTrue((pools.temporal[1] == 42).all())
        self.assertTrue((pools.temporal[2] == 1).all())

    def test_overflow_or_no_interior(self):
        self.assertIsNone(
            capture_frontiers(
                self.batch, 64, self.pool, self.slots, *self.tensors, window=63
            )
        )
        self.batch.mamba_prefill_track_mask_cpu = [True, False, False, False]
        self.assertIsNone(
            capture_frontiers(self.batch, 64, self.pool, self.slots, *self.tensors)
        )


if __name__ == "__main__":
    unittest.main()
