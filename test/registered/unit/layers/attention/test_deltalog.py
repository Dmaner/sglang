import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F

from sglang.srt.layers.attention.linear.deltalog import DeltaLog, enabled
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


class TestDeltaLog(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(814)
        self.layer = SimpleNamespace(
            layer_id=7,
            q_dim=4,
            k_dim=4,
            v_dim=6,
            head_k_dim=4,
            head_v_dim=3,
            num_v_heads=2,
            A_log=torch.randn(2),
            dt_bias=torch.randn(2),
            conv_weights=None,
            bias=None,
            activation="silu",
        )
        self.base = torch.randn(6, 2, 3, 4)
        self.ref = self.base.clone()
        self.buffer = DeltaLog(3)

    def inputs(self, ids):
        n = len(ids)
        return torch.randn(n, 14), torch.randn(n, 2), torch.randn(n, 2)

    def serial(self, x, a, b, ids):
        y = torch.zeros(1, len(ids), 2, 3)
        for i, j in enumerate(ids):
            if j < 0:
                continue
            q, k, v = x[i].split((4, 4, 6))
            k = k / (k.dot(k) + 1e-6).sqrt()
            q = q / (q.dot(q) + 1e-6).sqrt() / 2
            for h in range(2):
                state = self.ref[j, h]
                g = -self.layer.A_log[h].exp() * F.softplus(
                    a[i, h] + self.layer.dt_bias[h]
                )
                state.mul_(g.exp())
                state.add_(
                    torch.outer((v.view(2, 3)[h] - state @ k) * b[i, h].sigmoid(), k)
                )
                y[0, i, h] = state @ q
        return y

    def step(self, ids, mask=None):
        data = self.inputs(ids)
        out = self.buffer.decode(
            self.layer, *data, self.base, torch.tensor(ids), track=mask
        )
        torch.testing.assert_close(out, self.serial(*data, ids))

    def test_interleaved_and_track(self):
        start = self.base.clone()
        self.step([1, 3, -1])
        self.step([3, 1, 2], torch.tensor([True, False, False]))
        torch.testing.assert_close(self.base[3], self.ref[3])
        torch.testing.assert_close(self.base[1], start[1], rtol=0, atol=0)
        self.step([1, 4])
        torch.testing.assert_close(self.base[1], self.ref[1])
        for i in range(9):
            self.step([2, 3] if i % 2 else [3, 4, 2])
        self.buffer.finish()
        torch.testing.assert_close(self.base, self.ref)
        self.assertFalse(self.buffer.layers[7][1])

    def test_window_write_count(self):
        start = self.base[2].clone()
        writes = 0
        for _ in range(11):
            self.step([2])
            if not torch.equal(self.base[2], start):
                writes += 1
                start = self.base[2].clone()
        self.assertEqual(writes, 3)
        self.buffer.finish(torch.tensor([2]))
        torch.testing.assert_close(self.base, self.ref)
        self.assertFalse(torch.equal(self.base[2], start))

    def test_single_and_duplicate(self):
        self.buffer = DeltaLog(1)
        self.step([4, 2, 0])
        torch.testing.assert_close(self.base, self.ref)
        with self.assertRaises(ValueError):
            self.step([4, 4])

    def test_copy_clear_reuse(self):
        from sglang.srt.mem_cache.memory_pool import MambaPool

        pool = object.__new__(MambaPool)
        pool._conv_fuse_ok = False
        pool.replayssm_write_pos = None
        pool._deltalog = self.buffer
        pool.mamba_cache = SimpleNamespace(
            temporal=self.base[None], conv=[torch.ones(1, 6, 4, 2)]
        )
        self.step([2, 3])
        pool.copy_from(torch.tensor([2]), torch.tensor([3]))
        self.ref[3] = self.ref[2]
        torch.testing.assert_close(self.base, self.ref)
        self.step([3])
        pool.clear_slots(torch.tensor([3]))
        self.ref[3].zero_()
        self.step([3])
        self.buffer.finish()
        torch.testing.assert_close(self.base, self.ref)

    def test_backend_and_settle(self):
        from sglang.srt.layers.attention.linear import gdn_backend as gdn
        from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage

        pool = SimpleNamespace(_deltalog=self.buffer, replayssm_write_pos=None)
        cache = SimpleNamespace(
            temporal=self.base,
            conv=[None],
            replayssm_d=None,
            replayssm_k=None,
            replayssm_g=None,
        )
        meta = SimpleNamespace(
            mamba_cache_indices=torch.tensor([3]),
            query_start_loc=None,
            replayssm_write_pos=None,
            replayssm_force_flush=None,
        )
        backend = SimpleNamespace(
            _deltalog=self.buffer,
            state_layer_cache=lambda i: cache,
            forward_metadata=meta,
            _track_mamba_state_decode=Mock(),
        )
        data = self.inputs([3])
        with patch.object(gdn, "causal_conv1d_update", return_value=data[0]):
            out = gdn.GDNAttnBackend.forward_decode(
                backend, self.layer, SimpleNamespace(mamba_track_mask=None), *data
            )
        torch.testing.assert_close(out, self.serial(*data, [3]))
        backend._track_mamba_state_decode.assert_called_once()
        storage = SimpleNamespace(
            _allocator=SimpleNamespace(
                state=SimpleNamespace(pool=pool),
                state_ids=lambda sub: SimpleNamespace(ids=lambda i: i),
            )
        )
        self.assertEqual(
            StaticKVStorage.settle_replay(storage, "mamba", torch.tensor(3)), 0
        )
        torch.testing.assert_close(self.base, self.ref)

    def test_config(self):
        args = SimpleNamespace(
            disable_decode_cuda_graph=True,
            disable_prefill_cuda_graph=True,
            disable_overlap_schedule=True,
            enable_mis=False,
            enable_hierarchical_cache=False,
            enable_unified_memory=False,
            speculative_algorithm=None,
            pp_size=1,
            disaggregation_mode="null",
            enable_linear_replayssm=False,
        )
        self.assertTrue(enabled(args, 4))
        args.disable_overlap_schedule = False
        self.assertFalse(enabled(args, 4))
        args.enable_linear_replayssm = True
        with self.assertRaises(ValueError):
            enabled(args, 4)
        self.assertFalse(enabled(args, 0))
