import unittest
from types import SimpleNamespace

import torch
from torch import nn

from sglang.srt.layers.attention.linear.morph import MorphMixer, MorphRoutes
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def batch(slots, lengths=None):
    n = sum(lengths) if lengths else len(slots)
    return SimpleNamespace(
        forward_mode=ForwardMode.EXTEND if lengths else ForwardMode.DECODE,
        batch_size=len(slots),
        req_pool_indices=torch.tensor(slots),
        extend_seq_lens_cpu=lengths,
        extend_prefix_lens_cpu=[0] * len(slots),
        positions=torch.arange(n),
        out_cache_loc=torch.arange(n) + 20,
        seq_lens=torch.tensor(lengths or [5] * n),
    )


class CachedMixer(nn.Module):
    def __init__(self, attention):
        super().__init__()
        self.attention = attention
        self.cache = {}
        self.calls = 0

    def forward(self, x, group):
        self.calls += 1
        self.indices = group.out_cache_loc.tolist()
        result = []
        for slot, tokens in zip(
            group.req_pool_indices.tolist(), x.split(group.lengths), strict=True
        ):
            if group.forward_mode == ForwardMode.EXTEND:
                self.cache[slot] = (
                    tokens[:0] if self.attention else torch.zeros_like(tokens[0])
                )
            for t in tokens:
                if self.attention:
                    kv = torch.cat([self.cache[slot], t[None]])
                    result.append((kv @ t).softmax(0) @ kv)
                    self.cache[slot] = kv
                else:
                    self.cache[slot] = 0.5 * self.cache[slot] + t
                    result.append(self.cache[slot])
        return torch.stack(result)


class TestMorph(unittest.TestCase):
    def setUp(self):
        self.routes = MorphRoutes()
        self.fa, self.ssm = CachedMixer(True), CachedMixer(False)
        self.layer = MorphMixer(0, self.routes, nn.Identity(), self.fa, self.ssm)

    def test_reorder_and_cached_branches(self):
        hidden = torch.tensor(
            [[1.0, 3.0], [9.0, 1.0], [0.0, 3.0], [0.0, 2.0], [4.0, 0.0], [99.0, 0.0]]
        )
        x = self.layer(hidden, batch([7, 4, 1], [2, 2, 1]))
        self.assertEqual(self.fa.indices, [20, 21, 24])
        self.assertEqual(self.ssm.indices, [22, 23])
        self.assertEqual(x[-1].abs().sum(), 0)
        torch.testing.assert_close(x[2:4], torch.tensor([[0.0, 3.0], [0.0, 3.5]]))
        for i, j in [(0, 2), (4, 5)]:
            block = hidden[i:j]
            torch.testing.assert_close(
                x[i:j],
                (block @ block.T)
                .masked_fill(
                    torch.ones(len(block), len(block), dtype=torch.bool).triu(1),
                    -torch.inf,
                )
                .softmax(-1)
                @ block,
            )
        # Both decode tokens would make the opposite decision if gated again.
        y = self.layer(torch.tensor([[3.0, 0.0], [0.0, 2.0]]), batch([4, 7]))
        torch.testing.assert_close(y[0], torch.tensor([3.0, 1.75]))
        torch.testing.assert_close(
            y[1], torch.tensor([6.0, 2.0, 4.0]).softmax(0) @ self.fa.cache[7]
        )
        self.routes.finish([4])
        with self.assertRaises(ValueError):
            self.layer(hidden[:1], batch([4]))

    def test_invalid_route_does_not_partially_reassign_slots(self):
        self.routes.select(0, [1, 2], [1, 0])
        for choices in ([0], [0, 2]):
            with self.assertRaises(ValueError):
                self.routes.select(0, [1, 2], choices)
            self.assertEqual(self.routes.select(0, [1, 2]), [1, 0])

    def test_namespace(self):
        key = SimpleNamespace(extra_key="a", cache_salt="s", token_ids=[1, 2, 3])
        self.assertIsNone(self.routes.cache_key(key, 1, 0))
        self.routes.select(0, [1, 2, 3], [0, 1, 0])
        self.routes.select(1, [1, 2, 3], [1, 1, 0])
        keys = [self.routes.cache_key(key, i, 1) for i in [1, 2, 3]]
        self.assertEqual(len({k.extra_key for k in keys}), 3)
        self.assertEqual(
            self.routes.cache_key(key, 1, 0), self.routes.cache_key(key, 3, 0)
        )
        self.assertEqual(keys[0].cache_salt, "s")
        self.assertEqual(key.extra_key, "a")
        self.routes.select(0, [2], [0])
        self.assertIsNone(self.routes.cache_key(key, 2, 1))

    def test_empty_group_and_incomplete_prefill(self):
        b = batch([1, 2], [2, 1])
        x = torch.tensor([[1.0, 2.0], [1.0, 2.0], [1.0, 3.0]])
        self.layer(x, b)
        self.assertEqual((self.fa.calls, self.ssm.calls), (0, 1))
        b.extend_prefix_lens_cpu[0] = 1
        with self.assertRaises(ValueError):
            self.layer(x, b)
        with self.assertRaises(ValueError):
            MorphMixer(0, self.routes, None, self.fa, self.ssm)


if __name__ == "__main__":
    unittest.main()
