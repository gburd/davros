# Design: the MoE split (ROADMAP 5.4 "MoE split"), 2026-11-17

Status (2026-11-30): built as one GPU part with host layers (`DvPartSpec.host_ffn`,
`engine/host_ffn`, the Vulkan and CUDA modules); `--cpu-moe`, `--n-cpu-moe N` and auto. Measured
in [reports/placement-moe-2026-11-30.md](../reports/placement-moe-2026-11-30.md). What was
built differs from the design below in three ways: the host computes the router too (it has
the hidden rows, and its own f32 router keeps routing as the CPU's), the hand-off is a callback
on the GPU part's device thread rather than two ops (one pool, one dispatcher: the GPU part is
the only part), and there is one group, so the GPU and the CPU take turns (the two-group overlap
is the next step). The rest of this file is the 2026-11-17 design.

What follows is what the split needs, where each piece goes, and what it should buy.

## What runs where

Per layer l of a MoE model (Mixtral, Qwen3-MoE, later DeepSeek-V2 with MLA):

| step | device | why |
|---|---|---|
| attention norm, Q/K/V, RoPE, KV store, attention, output projection, residual add | GPU | dense weights, read once per step whatever the rows; KV reads grow with context |
| FFN norm, router logits (dim x n_experts) | GPU | small matmul, one readback of n x n_experts floats |
| top-k selection | host | a few hundred floats per row |
| routed experts (gate/up/down of the picked ones), weighted sum | CPU | most of the bytes (below), and they stay in the mmap: no VRAM |
| shared expert (DeepSeek, Qwen3-Next; not Mixtral) | GPU | dense, every row |
| residual add of the experts' sum | GPU | x stays on the device |

Hand-off per layer, per step: GPU -> host the normed hidden rows `xb [n][dim]` and the router
logits `[n][n_experts]` (or the top-k ids and weights if the GPU selects); host -> GPU the
experts' output `[n][dim]`. At dim 4096 and 16 rows that is 256 KiB each way, about 20 us over
PCIe 3 x8, plus a fence round trip: the RTX's fence path measured 29 + 4 + 4 us of hand-offs
and a 142 us collect per step (change trace, 2026-11-12, `DAVROS_FENCE_TRACE`), so about
0.1-0.2 ms each. 32 layers x 2 hand-offs: about 6-12 ms a step, against the CPU's expert
time of about 125 ms at 1 row and 500 ms at 16 for Mixtral (bytes below over floki's 55 GB/s;
estimated, not measured). It pays only if the CPU's experts overlap the GPU's attention:

- one group: the GPU waits for the CPU every layer; the gain is only the attention the CPU no
  longer does;
- two groups (the 5.4 pipeline at layer granularity): group A's experts of layer l on the CPU
  while group B's attention of layer l (or l + 1) runs on the GPU. The engine's state machine
  already runs two groups through parts; here a "stage" is half a layer, and a step has 2 x
  n_layers stages.

## Where it goes

1. **The Vulkan module** (owner of `src/gpu/` at the time):
   - Q4_K and Q6_K matvec/matmul shaders (llama.cpp's Vulkan backend has them), or, simpler,
     dequantize the attention projections to F16 at upload: Mixtral's attention is 0.81 GB in
     Q4_K_M and about 2.7 GB in F16, which fits an 8 GB GPU with KV.
   - A layer-range part kind that runs attention + router + shared expert for each of its
     layers and stops at each layer's expert hand-off: `begin` records layer l's half and
     returns its fence; a new op `ffn_in(p) -> xb, logits` and `ffn_out(p, y)` around the host's
     experts; `end` after the last layer as now. QK-norm (Qwen3-MoE) is one more shader.
2. **The backend interface** (`backend.h`, `DV_BACKEND_ABI` bump): a part that pauses inside a
   step. Either the two ops above, or a `DvStep.moe_cb` the device thread calls between its
   submits (simpler for the engine, but it runs the CPU's experts on the GPU's thread, which
   cannot use the cpu0 pool while cpu0 runs the other group: one pool, one dispatcher).
   Recommendation: the two ops, with the experts as their own stage on cpu0.
3. **The CPU side**: `moe_ffn_forward_rows()` already runs the routed experts for many rows
   with grouped expert reads (3.1, 2026-11-16); it needs to take the router's choice from
   outside (split `moe_router_select` from the router matmul, which the 3.1 work already did)
   and to run without a full `RunState`.
4. **The batch core**: stages per group become (part, layer half) pairs; `holder[]` per
   device rather than per part, since one GPU part is entered 2 x n_layers times a step.
5. **The planner**: a MoE model whose dense part (attention, router, shared experts, embedding,
   classifier) plus KV fits the GPU takes the MoE split; `--cpu-moe` / `--n-cpu-moe N` (llama.cpp
   names) force it and keep the experts of the first N layers on the CPU. The hot-expert GPU
   cache (`--moe-cache-mib`) is in its own section below.

## Expected numbers

Bytes per decode token (Q4_K_M at about 4.85 bits a weight; shapes from the GGUF headers):

| model | attention, all layers | routed experts, one row (top-k) | all experts | share of a 1-row step's bytes the GPU takes |
|---|---|---|---|---|
| Mixtral-8x7B (32 layers, 8 experts, top 2) | 0.81 GB | 6.84 GB | 27.3 GB | 11% |
| Qwen3-30B-A3B (48 layers, 128 experts, top 8) | 0.55 GB | 1.10 GB | 17.6 GB | 33% |

floki reads about 55 GB/s from DRAM (its cached probe). So:

- Mixtral at 1 row: the CPU alone reads 7.65 GB a token (about 7 tok/s at full bandwidth; ec2
  measured 5.1 tok/s at c1 on 16 threads). With attention on the GPU the CPU reads 6.84 GB:
  at most 12% faster at c1. At 16 rows the 32 picks touch nearly all 8 experts of each
  layer, so the CPU reads about 27 GB a step either way (about 0.5 s, 32 tok/s at best); the
  split takes the CPU's attention work (KV reads that grow with context) off it and, with two
  groups, overlaps the GPU's attention. Expect 10-20% at c16 on floki, more at long contexts.
- Qwen3-30B-A3B at 1 row: 1.65 GB on the CPU alone, 1.10 GB with the split: up to 1.5x at c1.
  At 16 rows (128 picks over 128 experts, about 63% distinct) the experts read about 11 GB a
  step against 0.55 GB of attention plus KV: 5-10% plus the attention compute.
- llama.cpp's `--cpu-moe` on a consumer GPU reports gains of the same order for
  Qwen3-30B-A3B and larger ones for models whose dense share is bigger (GPT-OSS, GLM-4.5-Air),
  because attention and the shared experts are then a larger share of the bytes. Not
  measured here: davros runs neither those models nor llama.cpp's `--cpu-moe` on floki yet.

The case the split exists for is a model that does not fit in VRAM: Mixtral's 28 GB and
Qwen3-30B's 18 GB cannot run on the RTX at all today, and on the CPU alone they are bound by
expert reads. The split's ceiling is the CPU's expert bandwidth; the GPU's job is to keep
attention and the dense parts off the CPU and run them while the CPU works.

## Tests (when built)

- test_vk_model: a MoE layer's attention half on the GPU against the CPU's, same hidden rows.
- test_engine: a two-group MoE split on two CPU parts (the experts on one device thread, the
  rest on the other), 8 greedy requests, the same text as the CPU alone.
- e2e: TinyMixtral-4x248M Q8_0 (fits Q8_0 on the GPU path) split on floki, replies equal to the
  CPU server's; Mixtral-8x7B Q4_K_M c1/c4/c16 split against CPU alone and llama.cpp
  `--cpu-moe`.

## The hot-expert cache (`--moe-cache-mib N|auto`, rows 5-17, 5-245)

With every expert layer on the host, `--moe-cache-mib` gives the GPU N MiB (auto: what is left
after the weights and the full context's KV) of the most-picked routed experts. Each host layer
gets an even share of slots. A step routes every row on the host; the picks of cached experts
run on the GPU while the CPU runs the others, and the host adds every pick in pick order.

- CUDA (row 5-245): the GPU runs its picks with kernels that reproduce the host's arithmetic on
  the host's own Q8_K activations (`src/cuda/cu_hotexp.cu`), so the results are the uncached
  split's bit for bit, whichever experts are cached. At create the part runs one expert on both
  sides and compares every output; a mismatch (a host whose SiLU or Q4_K dot this file does not
  reproduce, NEON or RVV) refuses the cache, logged and in `/v1/config` as
  `"moe_cache": "refused (...)"`. Q4_K gate and up with Q4_K or Q6_K down only: MXFP4 (GPT-OSS)
  and other types get no cache layer.
- Slots start with experts 0..n-1 and move to the hottest at step boundaries: hits halve every
  64 steps, a swap needs twice the coldest slot's hits, at most 16 swaps a step.
- Vulkan (row 5-17): its cached picks run on the GPU's own kernels and their sum in another
  order, so results depend on which experts are cached (`[KNOWN] row 5-250`).
- `/v1/config` `features.placement`: `moe_cache_mib` (the size) and `moe_cache` (`"exact"`, the
  Vulkan `[KNOWN]` text, `"refused (why)"`, or null when none was asked).

## Streamed prompt steps and the pass (rows 5-262, 5-269, 5-278)

- A step of at least the stream row count runs every layer on the GPU: each CPU layer's router
  first, then only the experts its rows pick are copied in. Below the count the CPU runs the
  routed experts. So the count is a placement switch: steps past it take the GPU's expert bits,
  steps below it the CPU's.
- The count depends on the device only, read once at load, never on a timing:
  `dv_stream_rows_fixed` (16 x experts / top_k, 8 for MXFP4), capped at 256 on CUDA, and 128 on
  CUDA when the GPU's host link is PCIe 5.0 x16 or wider (`cu_dev_link`: the slowest and
  narrowest of the GPU's link and every bridge's above it, from Linux's sysfs; unknown keeps the
  count). `DAVROS_MOE_STREAM_ROWS` sets it for tuning (`probe` measures it).
- The split's default tokens a pass is twice the model's count by the shared rule, within 256 to
  512 (`placement_split_rows` of `placement_split_basis`), so a lower count on a fast link does
  not shrink the pass. `/v1/config` `features.placement` shows `moe_stream_rows` (the part's
  count) and `moe_pass_basis` (the pass's).
