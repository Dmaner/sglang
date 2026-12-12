# Sparse Prefix Caching

[Paper](https://arxiv.org/abs/2605.05219). Calibrate one workload family from
raw token overlap depths before any rounding or checkpoint misses. For example
set `SGLANG_SPARSE_PREFIX_PROFILE='{"slots":2,"depths":{"137":9,"521":6,"988":1}}'`
with extra_buffer and `--hybrid-cache-checkpoints-level 3`. Optional
`extra_key` limits the profile to the matching request namespace (default null).
Refresh by replacing the startup profile. Counts are integers.

Only the deepest planned point in an eligible extend can be tracked. Intervals
without points skip tracking. Known branches, off-grid starts, DCP, bidirectional
and streaming turns keep native placement. Physical cache admission and matching
remain authoritative. The optimum assumes the requested slots are available
and every planned point can be published. Measure actual re-prefill tokens on
held-out traces at the same slot budget, including the skipped points.

Run from the repository root with SGLang test dependencies.

```bash
PYTHONPATH=python python -m pytest --noconftest -q test/registered/unit/managers/test_sparse_prefix.py
```
