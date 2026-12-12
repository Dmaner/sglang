# FrontierReplay

[FrontierReplay](https://arxiv.org/abs/2611.26020v1).
Set `SGLANG_ENABLE_FRONTIER_REPLAY=1` for Gated DeltaNet (GDN). Keep radix
tracking enabled and use eager prefill with explicit gates and host tracking
lengths. The layer saves the entering state and post-convolution inputs for
selected interior checkpoints. A boundary over 256 new tokens from that
state falls back to the native layer path. The existing convolution and
final-state writes are preserved. This prototype only serves boundaries
selected by the scheduler.

Run from the repository root with SGLang test dependencies.

```bash
PYTHONPATH=python python -m pytest --noconftest -q test/registered/unit/layers/attention/test_frontier_replay.py
```
