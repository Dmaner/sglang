# RadixFlow

[RadixFlow](https://arxiv.org/abs/2610.18143v1).
Set `SGLANG_ENABLE_RADIXFLOW=1` with `--mamba-radix-cache-strategy extra_buffer
--hybrid-cache-checkpoints-level 3 --disable-overlap-schedule`. Use local
device caching with PP=1, no DCP, no priority preemption and no disaggregation.
In one admission pass only already admitted producers can defer consumers.
The next pass rematches the prefix. A promise never authorizes a cache read.
Try two prompts sharing a full checkpoint followed by an unrelated prompt.

Run from the repository root with SGLang test dependencies.

```bash
PYTHONPATH=python python -m pytest --noconftest -q test/registered/unit/managers/test_radixflow.py test/registered/unit/mem_cache/test_radixflow_integration.py
```
