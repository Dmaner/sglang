import unittest

import torch
from sglang.srt.layers.attention.mamba.split_ssd import hierarchical_segsum, split_ssd
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestSplitSSD(unittest.TestCase):
    def test_stable_decays(self):
        a = torch.full((32,), -0.125)
        a[0] = -(2**26)
        a[12] = -1e5
        expected = torch.full((32, 32), -torch.inf)
        for row in range(32):
            for col in range(row + 1):
                expected[row, col] = a[col + 1 : row + 1].double().sum()
        torch.testing.assert_close(hierarchical_segsum(a), expected)

    def test_scan(self):
        for length, groups, resume in [
            (1, 1, False),
            (64, 4, True),
            (85, 2, True),
            (257, 1, False),
        ]:
            with self.subTest(length=length, groups=groups):
                rng = torch.Generator().manual_seed(length)

                def rand(*s):
                    return torch.randn(*s, generator=rng)

                x = rand(1, length, 4, 5)
                b, c = rand(2, 1, length, groups, 3)
                dt = rand(1, length, 4)
                bias, d, a = rand(3, 4)
                a = -a.exp()
                start = rand(1, 4, 5, 3) if resume else None
                out = torch.empty_like(x)
                _, last, _ = split_ssd(
                    x,
                    dt,
                    a,
                    b,
                    c,
                    dt_bias=bias,
                    D=d,
                    initial_states=start,
                    out=out,
                    state_dtype=x.dtype,
                    segment_size=64,
                    tile_size=16,
                )
                state = start[0].double() if resume else torch.zeros(4, 5, 3).double()
                expected = []
                for i in range(length):
                    delta = torch.nn.functional.softplus(dt[0, i].double() + bias)
                    bi, ci = [
                        t[0, i].repeat_interleave(4 // groups, 0).double()
                        for t in (b, c)
                    ]
                    state = (a * delta).exp()[:, None, None] * state + (
                        x[0, i] * delta[:, None]
                    )[:, :, None] * bi[:, None, :]
                    expected.append(
                        (state * ci[:, None, :]).sum(-1) + x[0, i] * d[:, None]
                    )
                torch.testing.assert_close(
                    out[0], torch.stack(expected).float(), rtol=1e-4, atol=1e-5
                )
                torch.testing.assert_close(last[0], state.float(), rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
