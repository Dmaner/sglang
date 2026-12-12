"""Check experimental policies against real SGLang requests and radix slots."""

import unittest
from unittest.mock import patch

from sglang.srt.arg_groups.mamba_hook import handle_int8_mamba_checkpoint
from sglang.srt.environ import envs
from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from sglang.srt.mem_cache.prefix_chain import PrefixChainStore
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kits.unified_radix_cache import fixtures
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.core import (
    UnifiedRadixCacheInt8MambaCheckpointFixtures,
)
from sglang.test.mem_cache_utils import finish_req
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


class TestPrefixChainIntegration(
    UnifiedRadixCacheInt8MambaCheckpointFixtures, CustomTestCase
):
    def _cache(self):
        config = CacheConfig(
            components=(ComponentType.FULL, ComponentType.MAMBA),
            enable_mamba_extra_buffer=True,
            enable_overlap_schedule=False,
            mamba_cache_size=12,
            kv_size=64,
            max_context_len=64,
        )
        with patch.object(fixtures, "get_device", return_value="cpu"):
            cache, allocator, pool = fixtures.build_fixture(config)
        pool.mamba_pool.mamba_cache.temporal.zero_()
        return cache, allocator, pool

    def test_prefix_chain_storage_and_eviction(self):
        with envs.SGLANG_ENABLE_PREFIX_CHAIN.override(True):
            cache, allocator, pool = self._cache()
            store = pool.mamba_ckpt_pool.temporal
            self.assertIsInstance(store, PrefixChainStore)
            tokens = [1, 2, 3, 4]
            self._finished_req(cache, allocator, pool, tokens)
            self.assertEqual(len(store.frames), 1)
            self.assertEqual(fixtures.match_prefix(cache, tokens).device_prefix_len, 4)
            self._finished_req(cache, allocator, pool, tokens)
            self.assertEqual(len(store.frames), 1)
            self.assertEqual(cache.evict(EvictParams(mamba_num=1)).mamba_num_evicted, 1)
            self.assertEqual(store.mem_usage_bytes(), 0)

    def test_prefix_chain_uses_matched_parent(self):
        with envs.SGLANG_ENABLE_PREFIX_CHAIN.override(True):
            cache, allocator, pool = self._cache()
            tokens = [1, 2, 3, 4]
            self._finished_req(cache, allocator, pool, tokens)
            child = self._make_req(pool, tokens + [5, 6, 7, 8])
            child.init_next_round_input(cache)
            self.assertEqual(child.prefix_len, 4)
            pool.write((child.kv.req_pool_idx, slice(4, 8)), allocator.alloc(4))
            finish_req(cache, child, 8)
            frames = pool.mamba_ckpt_pool.temporal.frames.values()
            self.assertEqual(sorted(f.depth for f in frames), [1, 2])

    def test_prefix_chain_configuration(self):
        with envs.SGLANG_ENABLE_PREFIX_CHAIN.override(True):

            def check(**kwargs):
                handle_int8_mamba_checkpoint(ServerArgs(model_path="dummy", **kwargs))

            check(disable_overlap_schedule=True)
            for flag in (
                "enable_int8_mamba_checkpoint",
                "enable_unified_memory",
                "enable_lmcache",
                "enable_hierarchical_cache",
            ):
                with self.assertRaisesRegex(ValueError, "PrefixChain"):
                    check(disable_overlap_schedule=True, **{flag: True})
            with self.assertRaisesRegex(ValueError, "disable-overlap-schedule"):
                check(disable_overlap_schedule=False)


if __name__ == "__main__":
    unittest.main()
