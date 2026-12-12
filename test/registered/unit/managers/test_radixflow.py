import unittest
from types import SimpleNamespace

from sglang.srt.managers.radixflow import PendingCheckpoints
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def request(ids, prefix=0, **options):
    state = dict(
        session=None,
        multimodal_inputs=None,
        input_embeds=None,
        positional_embed_overrides=None,
        beam_group=None,
        dllm_config=None,
        host_hit_length=0,
        extra_key=None,
        cache_salt=None,
        mamba_branching_seqlen=None,
        prefix_len=prefix,
        extend_len=len(ids) - prefix,
        extend_end=len(ids),
        full_untruncated_fill_ids=ids,
        _compute_max_prefix_len=lambda n: n - 1,
    )
    return SimpleNamespace(**{**state, **options})


class TestPendingCheckpoints(unittest.TestCase):
    def setUp(self):
        self.dropped, self.skipped = [], []
        self.pending = PendingCheckpoints(
            4,
            lambda p, n, g: p + n // g * g if n >= g else None,
            self.dropped.append,
            self.skipped.append,
        )
        self.p = request([1, 2, 3, 4, 5])

    def test_admit_unrelated_and_retry(self):
        consumer = request([1, 2, 3, 4, 6])
        unrelated = request([1, 2, 0, 4, 5])
        admitted = []
        for req in [self.p, consumer, unrelated]:
            if not self.pending.defer(req, admitted):
                admitted.append(req)
        self.assertEqual(admitted, [self.p, unrelated])
        self.assertEqual(self.dropped, [consumer])
        self.assertEqual(self.skipped, [consumer])
        self.pending = PendingCheckpoints(
            4, self.pending.boundary_fn, self.dropped.append, self.skipped.append
        )
        self.assertFalse(self.pending.defer(consumer, []))
        consumer.prefix_len = 4
        self.assertFalse(self.pending.defer(consumer, [self.p]))

    def test_namespace_and_match_ceiling(self):
        for options in (
            dict(extra_key="other"),
            dict(cache_salt="salt"),
            dict(session=1),
            dict(input_embeds=[]),
            dict(_compute_max_prefix_len=lambda n: 3),
            dict(bidir_prefix_len=4),
            dict(host_hit_length=4),
        ):
            self.assertFalse(
                self.pending.defer(request([1, 2, 3, 4, 6], **options), [self.p])
            )
        self.assertFalse(self.pending.defer(request([1, 2, 3, 4]), [self.p]))
        self.assertEqual(self.dropped, [])

    def test_ineligible_producers(self):
        short = request([1, 2, 3, 4, 5], extend_len=3, extend_end=3)
        branch = request([1, 2, 3, 4, 5], mamba_branching_seqlen=4)
        self.assertFalse(self.pending.defer(self.p, [short, branch]))
        self.assertEqual(self.skipped, [])


if __name__ == "__main__":
    unittest.main()
