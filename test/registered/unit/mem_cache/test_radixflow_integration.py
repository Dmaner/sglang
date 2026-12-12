"""Check experimental policies against real SGLang requests and radix slots."""

import unittest
from unittest.mock import patch

from sglang.srt.managers.radixflow import PendingCheckpoints
from sglang.srt.managers.schedule_batch import prefill_checkpoint_boundary
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kits.unified_radix_cache import fixtures
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.core import (
    UnifiedRadixCacheInt8MambaCheckpointFixtures,
)
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


class TestRadixflowIntegration(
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

    def test_radixflow_with_real_prefill(self):
        cache, _, pool = self._cache()
        self.assertIsNone(pool.mamba_ckpt_pool)
        producer = self._make_req(pool, [1, 2, 3, 4, 5])
        consumer = self._make_req(pool, [1, 2, 3, 4, 6])
        for req in (producer, consumer):
            req.init_next_round_input(cache)
        # PrefillAdder sets extend_end when admission succeeds.
        producer.extend_end = len(producer.full_untruncated_fill_ids)
        dropped = []
        pending = PendingCheckpoints(4, prefill_checkpoint_boundary, dropped.append)
        self.assertTrue(pending.defer(consumer, [producer]))
        self.assertEqual(dropped, [consumer])


if __name__ == "__main__":
    unittest.main()
