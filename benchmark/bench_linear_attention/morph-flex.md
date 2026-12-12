# Morph / Flex

[Morph / Flex](https://arxiv.org/abs/2610.37432v1).
Instantiate `linear.morph.MorphMixer(block, routes, gate, attention, recurrent)`
before the shared residual and FFN. Use one `MorphRoutes` per replica and
number the routed blocks from zero. Supply a trained two-score router and
two trained branch modules. Each branch takes packed hidden states and a
`BranchBatch`, owns its cache, and returns the same packed shape. Call
`routes.finish(slots)` on retirement and release the corresponding branch
caches. Use full prompts, stable slots, `--disable-radix-cache` and
`--chunked-prefill-size -1`. The route-aware key helper is for explicit
model integration. No existing checkpoint is converted automatically.

Run from the repository root with SGLang test dependencies.

```bash
PYTHONPATH=python python -m pytest --noconftest -q test/registered/unit/layers/attention/test_morph.py
```
