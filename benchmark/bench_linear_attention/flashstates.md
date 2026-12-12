# FlashStates marginal eviction and admission

[FlashStates](https://flashstates.ai/). Use Python unified radix with FULL and
MAMBA, extra_buffer and `--radix-eviction-policy state_cost`. Set both
`SGLANG_FLASHSTATES_STATE_BYTES` (one dense state including convolution,
all local layers) and `SGLANG_FLASHSTATES_KV_BYTES` (one local KV token)
from pool layout. Zero or missing values keep the native cost policy.
No compressed checkpoints, session protection or host tier in this prototype.

Rank only legal victims for the requested pool. Internal state removal
leaves shared KV intact. A leaf credits its reclaimable KV rows. Re-scan after
each eviction, including newly exposed leaves. At state capacity compare
an optional new snapshot to the coldest eligible resident. The protected
request prefix estimates the incoming unmatched length. The estimate can
overcount KV if an unlocked suffix is already cached. This reference favors
accuracy of re-ranking over CPU cost and keeps the existing snapshot interval.
Compare re-prefill tokens, P95 TTFT and eviction CPU time with equal budgets.

Run from the repository root with SGLang test dependencies.

```bash
PYTHONPATH=python python -m pytest --noconftest -q test/registered/unit/mem_cache/test_flashstates.py
```
