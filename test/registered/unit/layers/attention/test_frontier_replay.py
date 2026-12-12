import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.attention.linear.frontier_replay import (
    capture_frontiers,
    replay_frontiers,
)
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
        self.assertEqual([(l.row, len(l.k)) for l in logs], [(1, 64), (3, 64)])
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
