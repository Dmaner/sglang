import itertools
import json
import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.managers.sparse_prefix import optimal_depths, select_boundary
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestSparsePrefix(unittest.TestCase):
    def test_exhaustive(self):
        rng = random.Random(308)
        for grid in (1, 3, 7):
            for _ in range(35):
                freq = {i: rng.randrange(5) for i in range(grid * 8 + 1)}

                def score(points):
                    return sum(
                        w * max([0] + [x for x in points if x <= i])
                        for i, w in freq.items()
                    )

                for m in range(5):
                    plan = optimal_depths(freq, m, grid)
                    self.assertLessEqual(len(plan), m)
                    self.assertEqual(
                        score(plan),
                        max(
                            map(
                                score,
                                itertools.combinations(range(grid, 9 * grid, grid), m),
                            )
                        ),
                    )

    def test_aligned_and_invalid(self):
        self.assertEqual(optimal_depths({2: 3, 77: 1, 64: 9, 191: 7}, 5, 64), (64, 128))
        self.assertEqual(optimal_depths({2: 1}, 1, 64), ())
        for inputs in (({-2: 3}, 1, 2), ({2: -2}, 1, 1), ({}, 0, 0)):
            with self.assertRaises(ValueError):
                optimal_depths(*inputs)

    def test_intervals(self):
        raw = json.dumps(dict(slots=2, extra_key="doc", depths={68: 4, 256: 5}))
        self.assertEqual(select_boundary(raw, "doc", 0, 192, 64), 64)
        self.assertEqual(select_boundary(raw, "doc", 0, 320, 64), 256)
        self.assertIsNone(select_boundary(raw, "doc", 64, 192, 64))
        self.assertEqual(select_boundary(raw, None, 0, 192, 64), 192)
        self.assertEqual(select_boundary(raw, "doc", 5, 197, 64), 197)
        self.assertEqual(
            select_boundary('{"slots":1,"depths":{"64":1}}', None, 0, 128, 64), 128
        )

    def test_scheduler_uses_snapshot_index(self):
        from sglang.srt.managers import schedule_batch as sb

        batch = SimpleNamespace(
            tree_cache=SimpleNamespace(page_size=64),
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(mamba_chunk_size=64)
            ),
        )
        req = SimpleNamespace(
            prefix_len=64,
            extend_len=128,
            extend_end=192,
            bidir_prefix_len=-1,
            shares_history=False,
            extra_key=None,
            mamba_branching_seqlen=None,
            kv=SimpleNamespace(mamba_next_track_idx=0),
        )
        with (
            patch.object(
                sb, "get_parallel", return_value=SimpleNamespace(dcp_enabled=False)
            ),
            patch.object(
                sb,
                "get_exec",
                return_value=SimpleNamespace(
                    mamba=SimpleNamespace(
                        hybrid_cache_checkpoints_level=3,
                        enable_mamba_extra_buffer_lazy=True,
                    )
                ),
            ),
            patch.object(sb, "mamba_cache_chunk_size", return_value=64),
            patch.object(sb, "mamba_checkpoint_grid", return_value=64),
            patch.object(
                sb.envs.SGLANG_SPARSE_PREFIX_PROFILE,
                "get",
                return_value='{"slots":1,"depths":{"64":6}}',
            ),
        ):
            entry = sb.ScheduleBatch._mamba_radix_cache_v2_req_prepare_for_extend(
                batch, req
            )
            self.assertFalse(entry.track_mask)
            self.assertEqual(entry.track_seqlen, -1)
            req.prefix_len = 0
            req.extend_len = 192
            batch.req_to_token_pool = batch.token_to_kv_pool_allocator = None
            if hasattr(sb.ScheduleBatch, "_advance_state_tracking"):
                batch._advance_state_tracking = (
                    sb.ScheduleBatch._advance_state_tracking.__get__(batch)
                )
            with patch.object(sb, "kv_storage_of") as storage:
                entry = sb.ScheduleBatch._mamba_radix_cache_v2_req_prepare_for_extend(
                    batch, req
                )
                self.assertTrue(entry.track_mask)
                self.assertEqual(entry.track_seqlen, 65)
                self.assertEqual(
                    storage.return_value.advance.call_args.kwargs["tracking"].boundary,
                    64,
                )
