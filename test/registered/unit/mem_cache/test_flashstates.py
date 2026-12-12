from unittest.mock import patch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kits.unified_radix_cache import fixtures
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.core import (
    UnifiedRadixCacheInt8MambaCheckpointFixtures,
)
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


class TestFlashStates(UnifiedRadixCacheInt8MambaCheckpointFixtures, CustomTestCase):
    def setUp(self):
        config = CacheConfig(
            components=(ComponentType.FULL, ComponentType.MAMBA),
            enable_mamba_extra_buffer=True,
            enable_overlap_schedule=False,
            mamba_cache_size=32,
            kv_size=256,
            max_context_len=256,
            eviction_policy="state_cost",
        )
        with (
            patch.object(fixtures, "get_device", return_value="cpu"),
            envs.SGLANG_FLASHSTATES_STATE_BYTES.override(100),
            envs.SGLANG_FLASHSTATES_KV_BYTES.override(10),
        ):
            self.cache, self.alloc, self.pool = fixtures.build_fixture(
                config, tree_core_backend="python"
            )
        self.state = self.cache.components[ComponentType.MAMBA]
        self.assertTrue(self.state._flash_enabled())

    def add(self, tokens):
        self._finished_req(self.cache, self.alloc, self.pool, tokens)

    def hit(self, tokens):
        return fixtures.match_prefix(self.cache, tokens).device_prefix_len

    def test_shared_prefix_and_recompute(self):
        self.add([1, 2, 3])
        self.add([1, 2, 3, 4, 5])
        leaf = self.state._flash_victim(full=True, advance=False)
        self.assertEqual(self.state._flash_released_bytes(leaf), 120)
        self.assertEqual(self.state._flash_released_bytes(leaf.parent), 100)
        self.assertEqual(
            self.cache.evict(EvictParams(mamba_num=1)).mamba_num_evicted, 1
        )
        self.assertEqual(self.hit([1, 2, 3, 4, 5]), 3)
        self.assertEqual(self.state._flash_released_bytes(leaf.parent), 130)

    def test_marginal_bytes_change_victim(self):
        # The internal point saves four tokens, its leaf saves five.
        # Only the leaf also frees 50 bytes of KV, so it should go first.
        self.add(list(range(4)))
        self.add(list(range(9)))
        self.assertEqual(
            self.cache.evict(EvictParams(mamba_num=1)).mamba_num_evicted, 1
        )
        self.assertEqual(self.hit(list(range(9))), 4)

    def test_full_pressure(self):
        long = list(range(12))
        self.add(long)
        self.add([42, 43])
        self.assertEqual(
            self.cache.evict(EvictParams(num_tokens=1)).num_tokens_evicted, 2
        )
        self.assertEqual(self.hit(long), 12)
        self.assertEqual(self.hit([42, 43]), 0)
        self.assertGreater(self.state._cost_watermark, 0)

    def test_reject_at_capacity(self):
        self.add(list(range(12)))
        free = self.cache._pool_available(ComponentType.MAMBA)
        with patch.object(self.cache, "_pool_available", return_value=0):
            self.add([61])
        self.assertEqual(self.state._cost_watermark, 0)
        self.assertEqual(self.hit([61]), 0)
        self.assertEqual(self.cache._pool_available(ComponentType.MAMBA), free)

    def test_locks_and_fallback(self):
        self.add([2, 3, 4])
        node = self.state._flash_victim(full=False, advance=False)
        receipt = self.cache.inc_lock_ref(node.id)
        self.assertIsNone(self.state._flash_victim(full=False, advance=False))
        self.assertIsNone(self.state._flash_victim(full=True, advance=False))
        self.cache.dec_lock_ref(node.id, receipt.to_dec_params())
        self.state._flash_state_bytes = 0
        self.assertFalse(self.state._flash_enabled())
        self.assertEqual(
            self.cache.evict(EvictParams(mamba_num=1)).mamba_num_evicted, 1
        )
