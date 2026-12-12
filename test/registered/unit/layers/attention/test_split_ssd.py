import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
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

    def test_single_sequence_mixer_dispatch(self):
        from sglang.srt.layers.attention.mamba import mamba

        # A one-head, one-channel model with identity projection/conv.
        mixer = SimpleNamespace(
            intermediate_size=1,
            tp_size=1,
            conv_dim=3,
            num_heads=1,
            groups_ssm_state_size=1,
            n_groups=1,
            head_dim=1,
            activation=None,
            in_proj=lambda x: (x, None),
            out_proj=lambda x: (x, None),
            conv1d=SimpleNamespace(weight=torch.ones(3, 1, 1), bias=None),
            norm=lambda x, gate: x,
            A=torch.zeros(1),
            D=torch.zeros(1),
            dt_bias=torch.zeros(1),
        )
        mixed = SimpleNamespace(
            has_initial_states=torch.tensor([True]),
            prep_initial_states=True,
            extend_seq_lens_cpu=[3],
            chunk_size=64,
            seq_idx=None,
            chunk_indices=None,
            chunk_offsets=None,
        )
        md = SimpleNamespace(
            mamba_cache_indices=torch.tensor([1]),
            query_start_loc=torch.tensor([0, 3]),
            num_prefills=1,
            num_decodes=0,
            num_prefill_tokens=3,
            is_target_verify=False,
            mixed_metadata=mixed,
            has_mamba_track_mask=False,
            track_ssm_seq_idx=None,
            track_ssm_end_locs=None,
        )
        layer_cache = SimpleNamespace(
            conv=[torch.ones(2, 3, 1)], temporal=torch.ones(2, 1, 1, 1)
        )
        projected = torch.ones(4, 5)
        projected[:, -1] = 0
        with (
            envs.SGLANG_ENABLE_SPLIT_SSD.override(True),
            patch.object(
                mamba, "causal_conv1d_fn", lambda x, *args, **kwargs: x, create=True
            ),
        ):
            out, _, _ = mamba.MambaMixer2.forward(
                mixer, hidden_states=projected, layer_cache=layer_cache, metadata=md
            )
        expected = 1 + torch.arange(1, 4) * torch.tensor(2.0).log()
        torch.testing.assert_close(out[:3, 0], expected)
        self.assertEqual(out[3].item(), 0)
        torch.testing.assert_close(
            layer_cache.temporal.flatten(),
            torch.stack([torch.tensor(1.0), expected[-1]]),
        )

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
