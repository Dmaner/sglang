# TreeWY eager verification

[Paper](https://arxiv.org/abs/2608.20961). Set SGLANG_ENABLE_TREEWY=1 with a
GDN target, static EAGLE verification, --disable-decode-cuda-graph,
--disable-prefill-cuda-graph and --disable-overlap-schedule. Use one pipeline
stage without DCP, unified memory, MIS, ReplaySSM or disaggregation. The
native lossless tuple path retains precedence when selected by the fork.

The target pool drops per-candidate SSM snapshots and keeps conv windows.
A parent walk fills the path matrix, then one batched triangular solve
produces all corrected values. The live state stays unchanged until commit.
Only accepted and tracked endpoints are materialized. A missing parent table
is valid only for top-k 1. Branching input without parents fails closed.
The planner retains its conservative reservation for temporary tensors.
Compare peak allocation and verify plus commit time at fixed draft width.
This eager reference uses Python and synchronization, with FP32 accumulation.

Run from the repository root with SGLang test dependencies.

```bash
PYTHONPATH=python python -m pytest --noconftest -q test/registered/unit/layers/attention/test_treewy.py
```
