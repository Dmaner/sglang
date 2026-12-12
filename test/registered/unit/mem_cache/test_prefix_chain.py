import unittest
from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.mamba_checkpoint_pool import MambaCheckpointPool
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def ids(*slots):
    return torch.tensor(slots, dtype=torch.int64)


class TestPrefixChain(unittest.TestCase):
    def setUp(self):
        self.config = dict(
            num_layers=2,
            num_slots=6,
            num_heads=3,
            head_v_dim=16,
            head_k_dim=12,
            conv_shapes=[(6, 3)],
            conv_dtype=torch.float16,
            temporal_dtype=torch.float32,
            prefix_chain=True,
        )
        self.pool = MambaCheckpointPool(device="cpu", **self.config)
        self.pool.alloc(6)
        rng = torch.Generator().manual_seed(726)
        self.cache = SimpleNamespace(
            temporal=torch.randn(2, 9, 3, 16, 12, generator=rng),
            conv=[torch.randn(2, 9, 6, 3, generator=rng, dtype=torch.float16)],
        )
        self.active = SimpleNamespace(mamba_cache=self.cache)

    def test_reconstruction_and_branch_eviction(self):
        pool = self.pool
        cache = self.cache
        pool.store_from_active(self.active, ids(0), ids(1))
        reconstructed = pool.temporal.frames[1].decode()
        self.assertGreater((reconstructed - cache.temporal[:, 0]).norm().item(), 0.01)
        decay = torch.full((2, 2, 3), 0.5)
        # Rank-one changes from the reconstructed parent should fit exactly.
        for pos in (1, 2):
            cache.temporal[:, pos] = 0.5 * reconstructed + pos
        pool.store_from_active(
            self.active, ids(1, 2), ids(2, 3), parents=ids(1, 1), decays=decay
        )
        decay.zero_()
        pool.free(ids(1))
        self.assertEqual(pool.alloc(1).item(), 1)
        pool.store_from_active(self.active, ids(3), ids(1))
        pool.load_to_active(self.active, ids(3, 2), ids(6, 7))
        torch.testing.assert_close(cache.temporal[:, [6, 7]], cache.temporal[:, [2, 1]])
        torch.testing.assert_close(cache.conv[0][:, [6, 7]], cache.conv[0][:, [2, 1]])
        # COW: mutation of a restored state cannot change the cached version.
        cache.temporal[:, 6].zero_()
        pool.load_to_active(self.active, ids(3), ids(8))
        torch.testing.assert_close(cache.temporal[:, 8], cache.temporal[:, 2])
        self.assertLessEqual(
            pool.mem_usage_bytes(),
            pool.estimate_mem_usage_bytes(**self.config)["total"],
        )
        pool.clear()
        self.assertEqual(pool.available_size(), 6)
        self.assertEqual(pool.temporal.mem_usage_bytes(), 0)
        with self.assertRaises(KeyError):
            pool.load_to_active(self.active, ids(3), ids(8))

    def test_fit_and_restart(self):
        pool = self.pool
        pool.store_from_active(self.active, ids(1), ids(1), parents=ids(6))
        for i in range(2, 7):
            predecessor = pool.temporal.frames[i - 1]
            self.cache.temporal[:, i] = 0.6 * predecessor.decode()
            pool.store_from_active(self.active, ids(i), ids(i), parents=ids(i - 1))
        self.assertEqual(
            [f.depth for f in pool.temporal.frames.values()], [1, 2, 3, 4, 1, 2]
        )
        torch.testing.assert_close(
            pool.temporal.frames[3].decay, torch.full((2, 3, 1, 1), 0.6)
        )
        for frame in pool.temporal.frames.values():
            self.assertEqual(frame.right.untyped_storage().nbytes(), frame.right.nbytes)
        with self.assertRaises(ValueError):
            pool.store_from_active(self.active, ids(0), ids(0))

    def test_low_rank_and_native_conv(self):
        # Non-square, rank-deficient matrix and zero-norm predecessor.
        self.cache.temporal[:, 0].zero_()
        self.cache.temporal[:, 1].fill_(0.2)
        self.pool.store_from_active(self.active, ids(0), ids(2))
        self.pool.store_from_active(self.active, ids(1), ids(3), parents=ids(2))
        self.pool.load_to_active(self.active, ids(3), ids(4))
        torch.testing.assert_close(self.cache.temporal[:, 4], self.cache.temporal[:, 1])
        torch.testing.assert_close(self.cache.conv[0][:, 4], self.cache.conv[0][:, 1])


if __name__ == "__main__":
    unittest.main()
