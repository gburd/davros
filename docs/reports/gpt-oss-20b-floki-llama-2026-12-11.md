# GPT-OSS-20B on an 8 GB laptop GPU: davros and llama.cpp at the same config (2026-12-11)

What this measures: serving GPT-OSS-20B MXFP4 (12.1 GB, 24 layers, 32 experts, 4 per token) on a
laptop whose GPU holds only part of it, with the routed experts of the first 16 layers on the CPU
and everything else on the GPU, in davros and in llama.cpp, with the same file, split, threads,
slots, context, requests and client. Branch wip/w9-gpufam (row 5-13, P0 item 3 for v1).

## Configuration (identical for every server)

| setting | value |
|---|---|
| host | floki: i7-12800H (6 P-cores x 2 threads, 8 E-cores; 20 threads), 62 GB, NixOS; GPU RTX 3070 Ti Laptop 8 GB (sm_86, NVIDIA 595.112.07, 1635 MHz max SM clock); governor powersave, EPP balance_performance; THP madvise |
| weights | /scratch/davros/models/gpt-oss-20b-MXFP4.gguf, 12,109,566,624 bytes, md5 dbb8242e (the same file for every server) |
| split | the routed experts of layers 0-15 on the CPU from the mapped file, every other weight on the GPU: davros `--n-cpu-moe 16`, llama.cpp `-ngl 99 --n-cpu-moe 16` |
| threads, pinning | 12 threads (davros `--threads 12`, llama.cpp `-t 12`), each server pinned to CPUs 0-11 (the P-cores' threads) with taskset; the client unpinned |
| slots, context | 16 slots, 1024 positions each (davros `--parallel 16 --ctx-size 1024`, llama.cpp `-np 16 -c 16384`, which it reports as n_ctx_slot 1024) |
| KV cache | F16 on the GPU in both (both defaults) |
| step budget | 512 tokens a step: davros `--max-batched-tokens 512`; llama.cpp `-ub 512 -b 2048` (its defaults) |
| prompt cache | on in both (defaults); the random prompts share no prefix, so neither reuses |
| speculative decoding | off in both: davros `--spec off` (its default auto drafts n-grams on a GPU); llama.cpp `--spec-type` none (its default) |
| CUDA graphs | llama.cpp on (GGML_CUDA_GRAPHS=ON; its log reports graphs reused); davros off: `graph_for()` in src/cuda/cu_model.c skips a part with host layers (the split), so every davros CUDA step here is launched kernel by kernel |
| flash attention | llama.cpp `-fa auto` (default); davros its own attention kernels |
| client | tools/bench_serve.py (vLLM's request functions, /v1/completions, streamed): 16 requests per level at 1, 4 and 16 concurrent, 256 random words in (260 tokens), 64 tokens out with ignore_eos, temperature 0, fresh prompts per level and round (seed 7 x round) |
| rounds | an A/A round first (each engine's CUDA server twice), then 6 rounds of the three servers, order rotated each round, each round in one floki benchmark-lock hold |
| davros | wip/w9-gpufam 38b332d9a (master e8d829fba plus GPT-OSS on CUDA, Gemma 3 on the GPU, the moe_mm skip), gcc 14.4, `make release VULKAN=1 CUDA=1`, sm_86, `--placement single` |
| llama.cpp | v1.1.1 (1579b0254527, 2026-12-04, the latest release tag), gcc 14.4, CUDA 12.9 (`-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86`) and Vulkan (`-DGGML_VULKAN=ON`, `-dev Vulkan1`) builds, GGML_NATIVE on |

## Results

Seven holds on 2026-12-11 between 07:30 and 10:38Z (floki load 2.9 to 6.0 at each hold's start):
the A/A round, then six rounds of the three servers, order rotated each round. Every request of
every level and round completed (16 of 16). Output tok/s:

| server | c1 | c4 | c16 | TTFT p50 c1 / c4 / c16 (ms) | TPOT p50 c1 / c4 / c16 (ms) |
|---|---|---|---|---|---|
| davros CUDA | 7.9 ± 1.0 | 8.7 ± 0.4 | 9.3 ± 0.1 | 6223 / 12362 / 66883 | 39 / 250 / 681 |
| llama.cpp Vulkan | 20.6 ± 2.8 | 24.6 ± 4.9 | 26.7 ± 3.5 | 1057 / 2627 / 12117 | 32 / 128 / 425 |
| llama.cpp CUDA | 27.3 ± 3.7 | 33.3 ± 5.3 | 33.6 ± 5.6 | 645 / 1794 / 7246 | 27 / 94 / 382 |

Mean ± sample standard deviation over the six rounds; TTFT and TPOT are the means of each round's
median. Paired by round, davros CUDA serves 0.29x llama.cpp CUDA at c1, 0.26x at c4 and 0.28x at
c16, and 0.38x, 0.36x and 0.35x llama.cpp Vulkan (geometric means of the per-round ratios); it was
slower in every round at every level.

The A/A round (each engine's CUDA server twice in one hold):

| server | copy a c1 / c4 / c16 | copy b c1 / c4 / c16 | b against a |
|---|---|---|---|
| davros CUDA | 9.7 / 10.3 / 7.1 | 8.2 / 8.9 / 9.3 | -16% / -13% / +30% |
| llama.cpp CUDA | 22.2 / 27.0 / 29.6 | 23.0 / 27.5 / 30.5 | +3% / +2% / +3% |

The davros A/A spread is wide; the gap (2.6x to 3.9x by engine and level) is far outside it.
llama.cpp's rounds are bimodal rather than spread around one mean: llama.cpp CUDA served c16 at 29.7
to 30.1 tok/s in four rounds and 40.0 to 41.7 in two (rounds 3 and 6), llama.cpp Vulkan 23.6 to 24.9
in four and 31.1 to 31.4 in two (rounds 2 and 5). The fast rounds are not the low-load ones (round 3
started at load 3.2, round 6 at 5.1); I did not find the cause. The ratios above hold with either
level.

### Where davros's time goes

The gap is the split's CPU side, not the GPU. davros's GPU was busy 8-10% of the time at c1 and
4-5% at c16, its device thread 92-97% (bench_serve's davros_gpu0_busy_frac and thread counters);
llama.cpp CUDA's GPU was 35-46% busy at c1 and 24-33% at c16 with fewer CPU cores in use (5.6-8.1
against 8.8-9.7).

- Prompts: a 260-token prompt takes davros 6.2 s to its first token at c1, llama.cpp CUDA 0.65 s.
  davros's CUDA split runs a host layer's experts on the CPU for every row of a prompt step (the
  CUDA module has no streamed-prompt path: `cu_model_create` sets the host's `stream_rows` to 0,
  src/cuda/cu_model.c ~1768). llama.cpp copies a host layer's expert weights to the GPU and runs
  them there once a batch has 32 rows or more (`--op-offload`, on by default;
  `GGML_OP_OFFLOAD_MIN_BATCH`, ggml-cuda.cu), as davros's Vulkan split does for prompt steps of
  256 rows or more.
- Decode: at c1, 39 ms a token against 27 ms. Each step stops at every host layer: the device thread
  waits for the GPU segment (`cudaEventSynchronize`), runs the layer's experts on the CPU
  (`host->run`), then records the next segment (src/cuda/cu_model.c ~3019-3040), so the CPU and the
  GPU never work at once, and the split part has no CUDA graphs (`graph_for()` returns NULL for a
  part with host layers), so each of a step's 17 segments (one per host layer, then the tail) is
  launched kernel by kernel.
- At c4 and c16 the prompts dominate: the c16 TTFT of 67 s is the 16 prompts' CPU expert work in
  turn before decode reaches them.

## davros on Vulkan: refused

`davros --device vulkan --n-cpu-moe N` refuses GPT-OSS at start for every N: "router and expert
biases do not run beside the MoE split yet" (src/gpu/vk_model.c, `moe_supported()`). GPT-OSS has a
router logit bias and gate, up and down biases on every expert; the Vulkan split's two GPU-side
paths for host layers (its cache of hot experts and its streamed prompt FFN) do not apply them yet,
so the split refuses the model whole. The model does not fit the 8 GB card without a split, so
davros Vulkan has no row here. llama.cpp Vulkan runs it (row below).

## davros's split estimate is too conservative on CUDA

At the table's 16 slots of 1024 positions, the servers started at these splits (nvidia-smi memory in
use after load, one request served):

| `--n-cpu-moe` | davros CUDA | llama.cpp CUDA | llama.cpp Vulkan |
|---|---|---|---|
| 16 | 6466 MiB, 1024 positions a slot | 5654 MiB | 5504 MiB |
| 14 | 6584 MiB, but the context cut to 256 positions a slot | 6464 MiB | 6313 MiB |
| 12 | refused: "the model less the experts of 12 layers, with its step buffers (8.25 GB), and the KV of 16 requests of 256 positions need more than the 7.65 GB the device has free" | 7270 MiB | 7122 MiB |

At 14, davros started but printed "[GPU] context per request 256 tokens" and then answered every
260-token prompt of the benchmark with "the prompt does not fit in the model's context of 256
tokens" (0 of 16 requests served at every level), while llama.cpp kept 1024 positions a slot in
6464 MiB.  The table therefore runs at 16, where both keep 1024.

The cause: the split's fit (`moe_split_fixed()`, src/cli/device_setup.c) measures a probe part with
every layer's experts on the host and takes its bytes, 3.17 GB, as fixed.  On CUDA that probe gets
1.41 GB of F16 weight copies for cuBLAS, because `make_f16_copies()` (src/cuda/cu_model.c) gives the
copies half the free memory, and with no experts on the device half is a lot.  The copies are
elastic: the real part at 14 got 0.26 GB of them, since the experts took the room first.  Counting
the copies as the real part gets them, the estimate at 14 is 7.06 GB for 1024 positions a slot
against the 7.65 GB room (fits), and at 12 7.91 GB (still over, by 0.26 GB; llama.cpp fits 12 with
7.27 GB in use).  Proposed row: count the copies at what the final part gets (or probe with
`DAVROS_CU_F16_COPIES_MB=0` and add them after), and make a context cut below an explicit
`--ctx-size` a warning or an error rather than one log line.

## What would close the gap

Three rows, in the order of what they buy here:

1. The CUDA split's prompt steps run host layers' experts on the GPU, as the Vulkan split streams
   them (and as llama.cpp's op offload does from 32 rows): the 6-67 s TTFT.
2. The Vulkan split takes GPT-OSS's router and expert biases (its cache and streamed-prompt paths),
   so davros Vulkan gets a row on an 8 GB card at all.
3. The CUDA split's fit counts the cuBLAS copies the real part gets, so davros reaches N=14 with
   the full context; and a context cut below an explicit `--ctx-size` is not silent.

The decode gap (39 against 27 ms a token at c1) needs the host experts to overlap the GPU segments
(the split's two-group steps exist on Vulkan, not on CUDA) and CUDA graphs for the split part's
segments.

## Evidence

Results and server logs: floki `/scratch/davros/w9-gpufam/t4/r<round>-<server>/` (results.json,
summary.md, the server's log); summary `fl4/t4-sum.py`; scripts `fl4/t4-build.sh`, `t4-probe.sh`,
`t4-round.sh`, `t4-run.sh` (werk and floki `/scratch/davros/w9-gpufam/`). The start-up probe at
N = 16, 14 and 12: `t4/probe/`. The N=14 attempt (davros at 256 positions): `t4/n14-aborted/`.
