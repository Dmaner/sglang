# KVBuffer on GDN decode

[Paper](https://arxiv.org/abs/2605.19049). Set SGLANG_KVBUFFER_WINDOW=4 (1..64,
default 0). Use --disable-decode-cuda-graph --disable-prefill-cuda-graph
--disable-overlap-schedule on a single pipeline stage, static memory,
ordinary GDN, no PD, HiCache, MIS, speculative decoding or ReplaySSM.
Incompatible graph or scheduler settings keep the original dispatch.
ReplaySSM conflicts with the experiment and is rejected.

Entries store normalized K, raw V, log decay and beta. Recompute the bounded block in order on each step. Paging and parallel verification are outside this experiment.
Track masks, prefill, COW, CPU export and final donation drain pending updates.
Slot resets drop stale entries. Logs use eager FP32 tensors per active slot
and host indexing, outside the static pool planner. Reserve headroom and
use FP32 recurrent storage for comparisons. The reference synchronizes
slot IDs and is meant for numerical and write-count experiments. Profile
throughput and flush-step P99 separately against packed and ReplaySSM.


Run from the repository root with SGLang test dependencies.

```bash
PYTHONPATH=python python -m pytest --noconftest -q test/registered/unit/layers/attention/test_kvbuffer.py
```
