# Twig

[Twig](https://arxiv.org/abs/2608.01651v2).
Set `SGLANG_ENABLE_TWIG=1` with eager CUDA GDN tree verification, PP=1 and
`--disable-overlap-schedule`. Use equal-size drafts with an explicit parent
table and full intermediate state scratch. The triangular solve produces
all outputs, then writes only accepted and tracked endpoints before the
existing scatter. The original scratch reservation remains. ReplaySSM and
chain-only verification keep their current paths.

Run from the repository root with SGLang test dependencies.

```bash
PYTHONPATH=python python -m pytest --noconftest -q test/registered/unit/layers/attention/test_twig.py
```
