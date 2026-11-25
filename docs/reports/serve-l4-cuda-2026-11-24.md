# CUDA tensor-core GEMV and FA2 prompt attention on an NVIDIA L4, 2026-11-24

The 2026-11-21 run ([serve-l4-cuda-2026-11-21.md](serve-l4-cuda-2026-11-21.md)) left davros's
CUDA module 7% behind vLLM at 16 requests on SmolLM2-1.7B and 10% behind on Llama-3.2-1B, with
time to first token at one request about twice vLLM's. `wip/w4-cuda` changed two kernels: the
Q8_0 GEMV runs on int8 tensor cores (`mma.sync` m16n8k32) from 9 rows a step, with the same bits
as the dp4a kernel, and prompt attention keeps Q, S, P and O in `mma.sync` fragments in the shape
of FlashAttention-2. This report measures that change against its base and against vLLM. Raw
data: [`benchmark_results/serve_cuda_2026-11-24/`](../../benchmark_results/serve_cuda_2026-11-24/).

| | |
|---|---|
| Host | AWS `g6.xlarge` (us-east-2a): NVIDIA L4 24 GB (driver 595.112.07, max SM clock 2040 MHz), 4 vCPUs of an AMD EPYC 7R13, 16 GB; Deep Learning OSS Nvidia Driver AMI (Ubuntu 24.04). A shared VM |
| davros base | master `5c5a9012`, built on the host: `make release CUDA=1 CUDA_ARCH=sm_89`, gcc, CUDA 13.0 from NVIDIA's apt repository, 0 warnings |
| davros branch | `wip/w4-cuda` at `2dc665e8` (the kernels; the later commits change tests, docs and the host-side kernel selection, not the sm_89 device code), same build |
| vLLM | `vllm/vllm-openai:latest`, image `sha256:20fdb089...` of 2026-11-16 (the image of the earlier runs), BF16 Hugging Face checkpoints |
| Client | `tools/bench_serve.py` with vLLM's request functions (`remote_serve.sh` in the raw data) |
| Workload | 512-token prompts, 128 output tokens, 32 requests per level at concurrency 1, 4, 16 and 32; 2048 tokens of context per slot; 16 slots (8 for Qwen2.5-7B), the same for every engine |
| Models | SmolLM2-1.7B-Instruct, Llama-3.2-1B-Instruct and Qwen2.5-7B-Instruct, Q8_0 GGUF for davros |
| Order | per round, each model ran base, branch and vLLM in a rotated order (round 1: base, branch, vLLM; round 2: branch, vLLM, base; round 3: vLLM, base, branch), fresh prompts per round |

Every request completed in every run (32/32 at every level).

## Serving: SmolLM2-1.7B Q8_0, 3 rounds

Output tok/s per concurrency level, time to first token (TTFT) and time per output token (TPOT).

| engine | round | c1 | c4 | c16 | c32 | TTFT p50 c1 ms | TTFT p99 c16 ms | TPOT p50 c16 ms |
|---|---|---|---|---|---|---|---|---|
| davros base | 1 | 109.5 | 311.9 | 556.8 | 559.1 | 77 | 1345 | 25.7 |
| davros base | 2 | 109.4 | 307.6 | 548.0 | 548.9 | 79 | 1373 | 26.1 |
| davros base | 3 | 108.8 | 305.9 | 555.2 | 551.3 | 79 | 1360 | 25.9 |
| davros branch | 1 | 108.5 | 311.9 | 621.4 | 618.2 | 64 | 1163 | 23.2 |
| davros branch | 2 | 116.7 | 322.0 | 617.3 | 620.9 | 65 | 1169 | 23.1 |
| davros branch | 3 | 107.9 | 312.9 | 611.5 | 607.2 | 66 | 1205 | 23.5 |
| vLLM BF16 | 1 | 67.4 | 229.7 | 592.1 | 593.6 | 43 | 595 | 23.7 |
| vLLM BF16 | 2 | 67.5 | 229.5 | 593.6 | 595.1 | 42 | 585 | 23.7 |
| vLLM BF16 | 3 | 67.3 | 228.2 | 590.5 | 591.6 | 43 | 595 | 23.8 |

Mean over the rounds (min-max in parentheses):

| engine | c1 | c4 | c16 | c32 | TTFT p50 c1 ms | TTFT p99 c16 ms |
|---|---|---|---|---|---|---|
| davros base | 109.2 (108.8-109.5) | 308.5 (305.9-311.9) | 553.3 (548.0-556.8) | 553.1 (548.9-559.1) | 78 | 1359 |
| davros branch | 111.0 (107.9-116.7) | 315.6 (311.9-322.0) | 616.7 (611.5-621.4) | 615.4 (607.2-620.9) | 65 | 1179 |
| vLLM BF16 | 67.4 (67.3-67.5) | 229.1 (228.2-229.7) | 592.1 (590.5-593.6) | 593.4 (591.6-595.1) | 43 | 592 |

## Serving: Llama-3.2-1B Q8_0, 3 rounds

| engine | round | c1 | c4 | c16 | c32 | TTFT p50 c1 ms | TTFT p99 c16 ms | TPOT p50 c16 ms |
|---|---|---|---|---|---|---|---|---|
| davros base | 1 | 192.1 | 533.1 | 979.8 | 975.3 | 53 | 850 | 14.8 |
| davros base | 2 | 189.4 | 555.3 | 972.2 | 973.8 | 53 | 853 | 14.8 |
| davros base | 3 | 205.4 | 543.3 | 974.4 | 970.0 | 53 | 859 | 14.8 |
| davros branch | 1 | 188.1 | 534.5 | 1109.8 | 1099.8 | 44 | 704 | 13.0 |
| davros branch | 2 | 183.7 | 538.9 | 1097.6 | 1096.5 | 44 | 712 | 13.0 |
| davros branch | 3 | 205.8 | 541.9 | 1099.2 | 1095.6 | 44 | 723 | 13.2 |
| vLLM BF16 | 1 | 94.5 | 342.5 | 1060.0 | 1058.6 | 30 | 385 | 13.0 |
| vLLM BF16 | 2 | 94.4 | 343.1 | 1060.9 | 1056.7 | 30 | 385 | 13.2 |
| vLLM BF16 | 3 | 94.3 | 341.3 | 1056.8 | 1056.8 | 31 | 391 | 13.0 |

| engine | c1 | c4 | c16 | c32 | TTFT p50 c1 ms | TTFT p99 c16 ms |
|---|---|---|---|---|---|---|
| davros base | 195.6 (189.4-205.4) | 543.9 (533.1-555.3) | 975.5 (972.2-979.8) | 973.0 (970.0-975.3) | 53 | 854 |
| davros branch | 192.5 (183.7-205.8) | 538.4 (534.5-541.9) | 1102.2 (1097.6-1109.8) | 1097.3 (1095.6-1099.8) | 44 | 713 |
| vLLM BF16 | 94.4 (94.3-94.5) | 342.3 (341.3-343.1) | 1059.2 (1056.8-1060.9) | 1057.4 (1056.7-1058.6) | 30 | 387 |

## Serving: Qwen2.5-7B Q8_0, 2 rounds, `--parallel 8`

Two rounds, not three: the run ended after round 2. Every engine had 8 slots here
(`remote_serve.sh` passes `--parallel 8` for the 7B; bench_serve gives vLLM the same
`--max-num-seqs`).

| engine | round | c1 | c4 | c16 | c32 | TTFT p50 c1 ms | TTFT p99 c16 ms | TPOT p50 c16 ms |
|---|---|---|---|---|---|---|---|---|
| davros base | 1 | 40.1 | 103.5 | 153.8 | 159.8 | 346 | 9610 | 47.7 |
| davros base | 2 | 38.7 | 109.5 | 158.7 | 156.5 | 379 | 8857 | 43.7 |
| davros branch | 1 | 39.5 | 110.7 | 158.5 | 154.5 | 335 | 9068 | 46.1 |
| davros branch | 2 | 42.6 | 108.9 | 153.4 | 160.0 | 357 | 9362 | 48.6 |
| vLLM BF16 | 1 | 17.3 | 63.7 | 117.2 | 118.0 | 189 | 9944 | 62.7 |
| vLLM BF16 | 2 | 17.3 | 64.1 | 118.6 | 117.4 | 187 | 9760 | 62.0 |

| engine | c1 | c4 | c16 | c32 | TTFT p50 c1 ms | TTFT p99 c16 ms |
|---|---|---|---|---|---|---|
| davros base | 39.4 (38.7-40.1) | 106.5 (103.5-109.5) | 156.2 (153.8-158.7) | 158.2 (156.5-159.8) | 362 | 9234 |
| davros branch | 41.0 (39.5-42.6) | 109.8 (108.9-110.7) | 155.9 (153.4-158.5) | 157.2 (154.5-160.0) | 346 | 9215 |
| vLLM BF16 | 17.3 (17.3-17.3) | 63.9 (63.7-64.1) | 117.9 (117.2-118.6) | 117.7 (117.4-118.0) | 188 | 9852 |

The branch does not change the 7B: base and branch ranges overlap at every level. My guess,
not profiled: with 8 slots a decode step holds at most 8 request rows, so the tensor-core GEMV
(from 9 rows) runs only when drafts push a step past 8. The c16 and c32 levels queue behind the
slots (TTFT p99 about 9 s for all three engines).

## Step times: base against branch, 6 rounds

GPU time of one step from `tests/test_cu_prefill.c` (`DAVROS_CU_BENCH=1`, median per run;
decode at context 512), base then branch in each round, on the same instance in one session.
Mean (min-max):

| model | step | base ms | branch ms | change |
|---|---|---|---|---|
| SmolLM2-1.7B | prefill 512 rows | 56.94 (56.73-57.14) | 49.47 (49.20-49.87) | -13.1% |
| SmolLM2-1.7B | decode 1 row | 8.52 (8.49-8.55) | 8.56 (8.52-8.59) | +0.5% |
| SmolLM2-1.7B | decode 4 rows | 10.12 (10.11-10.16) | 10.16 (10.13-10.20) | +0.3% |
| SmolLM2-1.7B | decode 8 rows | 12.16 (12.15-12.17) | 12.19 (12.18-12.20) | +0.3% |
| SmolLM2-1.7B | decode 16 rows | 18.36 (18.31-18.39) | 16.55 (16.52-16.61) | -9.9% |
| Llama-3.2-1B | prefill 512 rows | 35.23 (35.11-35.27) | 30.12 (29.97-30.21) | -14.5% |
| Llama-3.2-1B | decode 1 row | 5.91 (5.89-5.93) | 5.92 (5.88-5.94) | +0.3% |
| Llama-3.2-1B | decode 4 rows | 6.48 (6.46-6.50) | 6.52 (6.50-6.56) | +0.7% |
| Llama-3.2-1B | decode 8 rows | 7.10 (7.07-7.11) | 7.16 (7.14-7.19) | +0.9% |
| Llama-3.2-1B | decode 16 rows | 9.47 (9.41-9.54) | 8.55 (8.52-8.59) | -9.7% |

Decode at 1-8 rows is within 1%. The branch is slower in 32 of 36 of those pairs, so the
difference is probably real, but it does not come from the kernels: at 1-8 rows Q8_0 runs the
dp4a GEMV on both trees, the PTX of every kernel other than the two new ones matches the base's,
and graph replay bypasses the host dispatch code. The likeliest cause is module or code layout.
It is smaller than the round-to-round spread of served c1 throughput (108-117 tok/s).

## Where the time went (nsys, SmolLM2-1.7B Q8_0)

Kernel time of one 16-row decode step and one 512-row prefill (`remote_prof.sh`), base and
branch. Per-dispatch averages:

| step | kernel | base | branch |
|---|---|---|---|
| decode 16 rows | Q8_0 GEMV (2535 dispatches) | 59.0 us, dp4a, 55.9% of the step | 48.9 us, int8 mma, 49.7% |
| decode 16 rows | decode attention (360, one per layer per step) | 294 us, 39.5% | 316 us, 45.6% |
| prefill 512 rows | cuBLAS F16 GEMM 128x128 (2160) | 180 us, 46.7% | 202 us, 62.1% |
| prefill 512 rows | cuBLAS F16 GEMM 256x128 (360) | 336 us, 14.6% | 384 us, 19.7% |
| prefill 512 rows | prompt attention (360) | 640 us, wmma, 27.7% | 70 us, mma.sync, 3.6% |

The decode attention kernel is the same in both trees; the branch's profile was taken with a V
prefetch that was then reverted (it made the kernel slower, 294 to 316 us). The cuBLAS times
moved between the two profiles with no change to cuBLAS calls; nsys runs one step each, so
treat those two rows as noisy. Prompt attention went from 640 to 70 us per layer (9.1x).

## What to keep in mind when reading these numbers

- vLLM runs BF16 weights and davros Q8_0. davros reads about half the weight bytes per token, so
  "ahead of vLLM" at c1 and c4 is a statement about the formats each engine deploys, not about
  like-for-like kernels.
- davros ran with its default n-gram speculation and vLLM without any. In the `util` column of
  the raw summaries, draft tokens are 0-13% of SmolLM2's output and 17-33% of Llama's at c1 and
  c4, and 0-2% for both at c16 and c32. So speculation barely moves the c16 numbers, but part of
  davros's lead at c1 and c4, Llama's most of all, is speculation rather than kernels. It is on
  in both davros builds, so base against branch stays like for like.
- 32 requests per level means each p99 is the worst or second-worst value of one round.
- The c16 TTFT p99 is still about twice vLLM's: 1179 against 592 ms (SmolLM2) and 713 against
  387 ms (Llama). The branch does not address the tail; chunked prefill interleaved with decode
  (ROADMAP 3.6) is the open item for it.
- vLLM's TTFT at one request is still lower (43 against 65 ms, 30 against 44 ms). In the
  branch's prefill cuBLAS takes over 80% of the time; F16 or BF16 prefill weights and an int8
  prefill GEMM are the open items.
- Base `5c5a9012` is a few commits before the branch's rebase point; the module sources the
  comparison depends on (`src/cuda/`) differ only by the branch's commits.
- One shared VM, one session, 3 rounds (2 for the 7B). The rounds of base and branch do not
  overlap at c16 and c32 for the 1-2B models; at c1 and c4 they do.

## Summary

At 16 requests the branch serves SmolLM2-1.7B Q8_0 at 617 tok/s against the base's 553 (+11%) and
vLLM's 592, and Llama-3.2-1B Q8_0 at 1102 against 976 (+13%) and vLLM's 1059. Time to first token
at one request went from 78 to 65 ms and from 53 to 44 ms (vLLM 43 and 30). Qwen2.5-7B Q8_0 with
8 slots did not change, and both davros builds serve it faster than vLLM BF16 at every level (156
against 118 tok/s at c16).
