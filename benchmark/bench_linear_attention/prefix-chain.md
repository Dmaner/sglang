# PrefixChain

[PrefixChain](https://arxiv.org/abs/2611.40264v1).
Set `SGLANG_ENABLE_PREFIX_CHAIN=1` with `--disable-overlap-schedule` and the
built-in static device-only radix cache. Leave INT8 checkpoints, unified
memory, HiCache and LMCache off. The slot budget uses `--int8-mamba-ckpt-size`
or twice the active capacity. This **lossy** codec stores rank-at-most-eight
factors in chains of up to four frames, including the anchor. It retains
native convolution windows. Direct callers may pass interval decays.
The serving path fits a scalar per layer and head because the donation
interface omits gate products. The resident tensor bound excludes the SVD
workspace, allocator overhead and metadata. Measure long-context quality
and memory before considering deployment.

Run from the repository root with SGLang test dependencies.

```bash
PYTHONPATH=python python -m pytest --noconftest -q test/registered/unit/mem_cache/test_prefix_chain.py test/registered/unit/mem_cache/test_prefix_chain_integration.py
```
