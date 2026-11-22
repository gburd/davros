# The CUDA module on an NVIDIA L4, 2026-11-21

davros's second GPU module, `davros-cuda.so` (`--device cuda`, ROADMAP 5.5), against the Vulkan
module on the same GPU and against vLLM. The 2026-11-19 run
([serve-l4-c7i-2026-11-19.md](serve-l4-c7i-2026-11-19.md)) found davros on Vulkan serving 429
tok/s at 16 requests against 592-604 for the CUDA engines, with the GPU 92-94% busy: the gap was
kernel time. Raw data:
[`benchmark_results/serve_cuda_2026-11-21/`](../../benchmark_results/serve_cuda_2026-11-21/).

| | |
|---|---|
| Host | AWS `g6.xlarge` (us-east-2c): NVIDIA L4 24 GB (driver 595.112.07), 4 vCPUs of an AMD EPYC 7R13, 16 GB; Deep Learning OSS Nvidia Driver AMI (Ubuntu 24.04, 2026-11-14), CUDA 13.0 toolkit from NVIDIA's apt repository. A shared VM |
| davros | `wip/w2-cuda` at `30f3a1f0` (Vulkan against CUDA) and `b9954728` (CUDA against vLLM), `make release CUDA=1 VULKAN=1`, gcc 13 |
| vLLM | `vllm/vllm-openai:latest` (image 2026-11-16, the one of the 2026-11-19 run), BF16 Hugging Face checkpoints |
| Client | `tools/bench_serve.py` with vLLM's request functions, fresh prompts per round and level; `davros-cuda` is the same binary with `--device cuda` |
| Workload | 512-token prompts, 128 output tokens, 32 requests per level at concurrency 1, 4 and 16; 16 slots and 2048 tokens of context per slot; 2 rounds (Vulkan against CUDA), 1 round (against vLLM) |
| Models | SmolLM2-1.7B-Instruct and Llama-3.2-1B-Instruct, Q8_0 GGUF (bartowski) for davros |

## Results

Output tokens per second at concurrency 1 / 4 / 16 (mean ± sd over 2 rounds where there were
two), and time to first token p50 at 1 / 16.

| model | engine | c1 | c4 | c16 | TTFT p50 c1 / c16 ms |
|---|---|---|---|---|---|
| SmolLM2-1.7B | davros, Vulkan | 100.7 ± 0.7 | 286.1 ± 3.5 | 529.5 ± 6.6 | 99 / 269 |
| SmolLM2-1.7B | davros, CUDA | 102.6 ± 0.4 | 299.5 ± 1.2 | 539.8 ± 2.4 | 79 / 221 |
| SmolLM2-1.7B | davros, CUDA (b9954728) | 103.2 | 301.9 | 550.4 | 77 / 220 |
| SmolLM2-1.7B | vLLM (BF16) | 67.4 | 228.1 | 591.3 | 42 / 414 |
| Llama-3.2-1B | davros, Vulkan | 142.4 ± 0.1 | 428.0 ± 0.4 | 871.2 ± 0.6 | 72 / 167 |
| Llama-3.2-1B | davros, CUDA | 145.5 ± 0.3 | 458.7 ± 1.4 | 931.5 ± 5.1 | 54 / 132 |
| Llama-3.2-1B | davros, CUDA (b9954728) | 146.5 | 458.5 | 947.0 | 53 / 132 |
| Llama-3.2-1B | vLLM (BF16) | 94.5 | 343.4 | 1056.9 | 30 / 258 |

Every request completed in every run. davros's numbers between 30f3a1f0 and b9954728 differ by
the Q8_0 GEMV's 8 warps per block (16-row decode step 12.1 to 11.4 ms on the GPU). Compare the
Vulkan and CUDA rows of one model with each other, and vLLM with the b9954728 row only: they
come from different runs.

Both builds were from trees with uncommitted changes (`meta.json`: `30f3a1f0-dirty`,
`b9954728-dirty`), and what was uncommitted is not recorded. The module sources of the next
commits differ from 30f3a1f0 by the Q8_0 GEMV's warps per block and the head-width-128 tile
(b9954728; neither model here has head width 128), and from b9954728 by nothing (2555018c added
CMake, tests and docs). So the runs correspond to those commits as closely as the record shows,
not exactly.

The CUDA module is 2-3% faster than the Vulkan module at one request, 5-7% at four and 2-7% at
sixteen, and its time to first token is 18-25% lower. Against vLLM, davros leads at one and four
requests (1.5x and 1.3x: Q8_0 weights are half the bytes of BF16, and single-stream decode is a
weight stream) and trails at sixteen by 7% (SmolLM2) and 10% (Llama). vLLM's time to first
token at one request is about half of davros's.

## Where the time goes

Step times from `tests/test_cu_prefill.c` (`DAVROS_CU_BENCH=1`), GPU time, SmolLM2-1.7B Q8_0:

| step | CUDA module | Vulkan module |
|---|---|---|
| prefill, 512 rows | 56.2 ms | 72.8 ms |
| decode, 1 row, context 512 | 8.5 ms | 8.5 ms |
| decode, 16 rows, context 512 | 18.2 ms | 16.4 ms |
| decode, 16 rows, context 16 | 11.4 ms | |

Qwen2.5-7B-Instruct (GPU time, context 512 for decode; not served through bench_serve):

| step | Q4_K_M CUDA | Q4_K_M Vulkan | Q8_0 CUDA | Q8_0 Vulkan |
|---|---|---|---|---|
| prefill, 512 rows | 189 ms | 258 ms | 192 ms | 277 ms |
| decode, 1 row | 23.8 ms | 24.2 ms | 31.7 ms | 32.1 ms |
| decode, 16 rows | 63.0 ms | 59.2 ms | 41.7 ms | 38.6 ms |

Qwen2.5-7B Q8_0 fits the L4 whole with `--device cuda --parallel 4` (22.4 GB with the F16
copies cuBLAS reads; the rest of the layers' copies are skipped when memory runs short) and
answers the golden prompt.

At 16 rows and context 512 the step is the Q8_0 GEMV (59 us per dispatch at 4 warps per block,
about 170 GB/s of the L4's 300; not profiled again at 8) and decode attention (300 us per layer). The Vulkan module's attention is faster there
(285 us per layer at 16 rows); its GEMV slower (51 us per dispatch with a different shape). In
the 512-row prefill cuBLAS takes 59% of the time at close to the L4's F16 tensor-core peak and
the prompt attention 28% (634 us per layer on wmma, about 1.7 TFLOP/s).

## What would close the gap at 16 requests

- Decode attention: one block per (row, KV head) reads each slot's cache once per row; at 16
  rows and 32 KV heads that is enough blocks. My guess, not profiled, is that it is latency
  bound on its online softmax. A split-K form for all row counts and wider loads per lane are the next steps.
- Prefill attention: the output tile lives in shared memory and is rescaled there every tile.
  Keeping it in registers (`mma.sync` with its known fragment layout, as FlashAttention-2
  does) and two blocks per multiprocessor should reach several times the present rate.
- vLLM's time to first token at one request (42 ms against 77) is its prefill: BF16 weights
  through cuBLAS and FlashAttention. davros's 512-token prefill is 56 ms of GPU time.
