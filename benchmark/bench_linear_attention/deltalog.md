# DeltaLog on GDN decode

[Paper](https://arxiv.org/abs/2608.15533). Set SGLANG_DELTALOG_WINDOW=4 (1..64,
default 0). Use --disable-decode-cuda-graph --disable-prefill-cuda-graph
--disable-overlap-schedule on a single pipeline stage, static memory,
ordinary GDN, no PD, HiCache, MIS, speculative decoding or ReplaySSM.
Incompatible graph or scheduler settings keep the original dispatch.
ReplaySSM conflicts with the experiment and is rejected.

Each entry holds normalized K, corrected delta and cumulative log decay. A base projection against K and Q plus weighted historical dot products avoids reconstructing V by K on non-flush steps.
Track masks, prefill, COW, CPU export and final donation drain pending updates.
Slot resets drop stale entries. Logs use eager FP32 tensors per active slot
and host indexing, outside the static pool planner. Reserve headroom and
use FP32 recurrent storage for comparisons. The reference synchronizes
slot IDs and is meant for numerical and write-count experiments. Profile
throughput and flush-step P99 separately against packed and ReplaySSM.


Run from the repository root with SGLang test dependencies.

```bash
PYTHONPATH=python python -m pytest --noconftest -q test/registered/unit/layers/attention/test_deltalog.py
```
