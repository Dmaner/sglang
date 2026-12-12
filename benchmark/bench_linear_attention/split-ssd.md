# GPU Hierarchy

[GPU Hierarchy Meets Structured Matrices](https://openreview.net/forum?id=m6QBIQ5qCZ).
Set `SGLANG_ENABLE_SPLIT_SSD=1` for Mamba-2. A single untracked prefill
without decode can use `split_ssd` after convolution. It computes segment
summaries, passes states across segments, and generates outputs with tiled
hierarchical log-decays. Start with one long prompt and radix caching disabled.
This implementation materializes tile data in PyTorch.

Run from the repository root with SGLang test dependencies.

```bash
PYTHONPATH=python python -m pytest --noconftest -q test/registered/unit/layers/attention/test_split_ssd.py
```
