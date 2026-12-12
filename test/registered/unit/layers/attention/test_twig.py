import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.attention.linear.twig import (
    materialize_endpoints,
    verify_packed,
    verify_tree,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def serial(q, k, v, g, beta, parents, start):
    states = []
    outputs = []
    for i in range(len(parents)):
        base = start if i == 0 else states[parents[i]]
        decayed = base.double() * g[i].double().exp()[:, None, None]

        def norm(t):
            t = t.double().repeat_interleave(len(base) // len(t), dim=0)
            return t / (t.square().sum(-1, keepdim=True) + 1e-6).sqrt()

        key = norm(k[i])
        diff = v[i] - torch.einsum("hvk,hk->hv", decayed, key)
        states.append(
            decayed + torch.einsum("h,hv,hk->hvk", beta[i].double(), diff, key)
        )
        outputs.append(
            torch.einsum("hvk,hk->hv", states[-1], norm(q[i])) / key.shape[-1] ** 0.5
        )
    return torch.stack(outputs).float(), torch.stack(states).float()


class TestTwig(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(145)

        def rand(*s):
            return torch.randn(*s, generator=rng)

        self.q, self.k = rand(2, 2, 5, 2, 3)
        self.v = rand(2, 5, 4, 6)
        self.g = -rand(2, 5, 4).abs()
        self.g[1, 1] = -1000
        self.beta = rand(2, 5, 4).sigmoid()
        self.parents = torch.tensor([[99, 0, 0, 1, 2], [-1, 0, 1, 2, 3]])
        self.base = rand(2, 4, 6, 3)
        self.inputs = (
            self.q,
            self.k,
            self.v,
            self.g,
            self.beta,
            self.parents,
            self.base,
        )

    def test_reference_and_partial_commit(self):
        start = self.base.clone()
        out, factors = verify_tree(*self.inputs)
        expected = []
        for row in (0, 1):
            y, states = serial(*(t[row] for t in self.inputs))
            torch.testing.assert_close(out[row], y)
            expected.append(states)
        torch.testing.assert_close(self.base, start)
        for i in range(5):
            torch.testing.assert_close(
                factors.state_at(torch.tensor([i, 4 - i])),
                torch.stack([expected[0][i], expected[1][4 - i]]),
            )
        scratch = torch.full((4, 5, 4, 6, 3), float("nan"))
        pending = {9: (factors, scratch, torch.tensor([3, 1]))}
        materialize_endpoints(pending, torch.tensor([3, -1]), torch.tensor([0, 1]))
        self.assertFalse(pending)
        torch.testing.assert_close(scratch[3, 3], expected[0][3])
        torch.testing.assert_close(scratch[3, 0], expected[0][0])
        torch.testing.assert_close(scratch[1, 1], expected[1][1])
        self.assertEqual(scratch.isfinite().all(dim=(-1, -2, -3)).sum().item(), 3)
        # The next token must see the accepted path, not the last sibling.
        for row, step in [(0, 3), (1, 1)]:
            args = [t[row, :1] for t in self.inputs[:-1]]
            decoded, _ = serial(*args, scratch[[3, 1][row], step])
            ref, _ = serial(*args, expected[row][step])
            torch.testing.assert_close(decoded, ref)

    def test_packed_commit_and_gates(self):
        layer = SimpleNamespace(A_log=torch.zeros(4), dt_bias=torch.zeros(4))
        a = self.g.view(10, 4)
        b = a.bfloat16()
        result, _ = verify_packed(
            layer,
            *(t.flatten(0, 1).unsqueeze(0) for t in self.inputs[:3]),
            a,
            b,
            self.parents,
            self.base,
            torch.tensor([1, 0]),
            True,
        )
        ref, _ = verify_tree(
            self.q,
            self.k,
            self.v,
            -torch.nn.functional.softplus(self.g),
            b.float().sigmoid().bfloat16().view(2, 5, 4),
            self.parents,
            self.base.flip(0),
        )
        torch.testing.assert_close(result, ref.view_as(result))

    def test_bad_parent(self):
        self.parents[0, 3] = 3
        with self.assertRaises(ValueError):
            verify_tree(*self.inputs)


if __name__ == "__main__":
    unittest.main()
