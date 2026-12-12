# Hybrid attention experiments

These six research prototypes target the SGLang v1.0.0 interfaces. All are off
by default. Test one change at a time with a fixed model revision and request
trace. The PyTorch implementations prioritize inspection and may be slower or
use more memory than the native kernels.

## Reproduce the correctness checks

Use Bash from the repository root in an environment with the SGLang test
dependencies. The tests use synthetic tensors and small cache fixtures.
The existing INT8 kernel check requires CUDA and FLA.

```bash
PYTHONPATH=python python -m pytest -q -rs --noconftest \
  test/registered/unit/layers/attention/test_{split_ssd,frontier_replay,morph,twig}.py \
  test/registered/unit/managers/test_radixflow.py \
  test/registered/unit/mem_cache/test_{prefix_chain,hybrid_checkpoint_integration}.py \
  test/registered/mem_cache/test_int8_checkpoint_store.py \
  test/registered/unit/mem_cache/unified_radix_cache/test_unified_radix_cache_core.py::TestUnifiedRadixCacheInt8MambaCheckpoint \
  test/registered/unit/server_args/test_server_args.py::TestInt8MambaCheckpointCompatibility \
  test/registered/unit/layers/attention/test_{mamba_track_state_dtype,gdn_prefill_backend_policy}.py
```

The mixer and GDN dispatch tests stub device operations. For device validation,
use eager execution with `--disable-prefill-cuda-graph --disable-decode-cuda-graph
--disable-overlap-schedule`. Verify that the intended hook runs on the target
model before measuring. Compare per-token logits, final states and convolution
windows with the flag unset. Report latency, throughput and peak allocated
memory only after checking output quality.

## How to enable each experiment

1. [GPU Hierarchy Meets Structured Matrices](https://openreview.net/forum?id=m6QBIQ5qCZ).
   Set `SGLANG_ENABLE_SPLIT_SSD=1` for Mamba-2. A single untracked prefill
   without decode can use `split_ssd` after convolution. It computes segment
   summaries, passes states across segments, and generates outputs with tiled
   hierarchical log-decays. Start with one long prompt and radix caching disabled.
   This implementation materializes tile data in PyTorch.
2. [FrontierReplay](https://arxiv.org/abs/2611.26020v1).
   Set `SGLANG_ENABLE_FRONTIER_REPLAY=1` for Gated DeltaNet (GDN). Keep radix
   tracking enabled and use eager prefill with explicit gates and host tracking
   lengths. The layer saves the entering state and post-convolution inputs for
   selected interior checkpoints. A boundary over 256 new tokens from that
   state falls back to the native layer path. The existing convolution and
   final-state writes are preserved. This prototype only serves boundaries
   selected by the scheduler.
3. [Morph / Flex](https://arxiv.org/abs/2610.37432v1).
   Instantiate `linear.morph.MorphMixer(block, routes, gate, attention, recurrent)`
   before the shared residual and FFN. Use one `MorphRoutes` per replica and
   number the routed blocks from zero. Supply a trained two-score router and
   two trained branch modules. Each branch takes packed hidden states and a
   `BranchBatch`, owns its cache, and returns the same packed shape. Call
   `routes.finish(slots)` on retirement and release the corresponding branch
   caches. Use full prompts, stable slots, `--disable-radix-cache` and
   `--chunked-prefill-size -1`. The route-aware key helper is for explicit
   model integration. No existing checkpoint is converted automatically.
4. [RadixFlow](https://arxiv.org/abs/2610.18143v1).
   Set `SGLANG_ENABLE_RADIXFLOW=1` with `--mamba-radix-cache-strategy extra_buffer
   --hybrid-cache-checkpoints-level 3 --disable-overlap-schedule`. Use local
   device caching with PP=1, no DCP, no priority preemption and no disaggregation.
   In one admission pass only already admitted producers can defer consumers.
   The next pass rematches the prefix. A promise never authorizes a cache read.
   Try two prompts sharing a full checkpoint followed by an unrelated prompt.
5. [Twig](https://arxiv.org/abs/2608.01651v2).
   Set `SGLANG_ENABLE_TWIG=1` with eager CUDA GDN tree verification, PP=1 and
   `--disable-overlap-schedule`. Use equal-size drafts with an explicit parent
   table and full intermediate state scratch. The triangular solve produces
   all outputs, then writes only accepted and tracked endpoints before the
   existing scatter. The original scratch reservation remains. ReplaySSM and
   chain-only verification keep their current paths.
6. [PrefixChain](https://arxiv.org/abs/2611.40264v1).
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

## Version differences

The v1.0.0 port uses `Scheduler.policy` and the GDN kernel snapshot capability.
The development branch uses `Scheduler.schedule_planner` and its existing
`use_track_state_snapshot` decision. Preserve these version-specific checks
when porting. The six algorithm modules and the test files are identical.
