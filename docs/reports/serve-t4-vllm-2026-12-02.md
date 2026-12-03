# davros CUDA against vLLM on an NVIDIA T4, 2026-12-02

ROADMAP 5.5 owed a vLLM run on the T4 (Turing, compute 7.5), where neither engine has the kernels
it uses on an L4: vLLM has no BF16 and no FlashAttention 2 below compute 8.0, and davros's int8
tensor-core GEMV needs compute 8.0 too (its prompt attention runs the Turing `mma.sync` k8 form).
This report serves SmolLM2-1.7B on both. Raw data:
[`benchmark_results/serve_t4_vllm_2026-12-02/`](../../benchmark_results/serve_t4_vllm_2026-12-02/).

| | |
|---|---|
| Host | AWS `g4dn.xlarge` (us-east-2a): NVIDIA Tesla T4 16 GB (driver 595.112.07, max SM clock 1590 MHz), 4 vCPUs of an Intel Xeon Platinum 8259CL, 16 GB; Deep Learning OSS Nvidia Driver AMI GPU PyTorch 2.10 (Ubuntu 24.04). A shared VM |
| davros | `wip/w8-cu8` at `b81efe64` (on master `4a2aefca`): `make release CUDA=1`, sm_75 + sm_86 + sm_89, gcc 13, CUDA 13.0, 0 warnings; SmolLM2-1.7B-Instruct Q8_0 GGUF (bartowski), `--device cuda`, F16 KV |
| vLLM | 0.34.0, `vllm/vllm-openai:latest`, image `sha256:20fdb089...` of 2026-11-16 (the image of the L4 reports); the BF16 Hugging Face checkpoint, which vLLM casts to FP16 on a T4; TRITON_ATTN attention backend (FlashAttention 2 needs compute 8.0), CUDA graphs on |
| Client | `tools/bench_serve.py` with vLLM's request functions (vLLM checkout `16463f0`), `t4-serve.sh` in the raw data |
| Workload | 512-token prompts, 128 output tokens, 32 requests per level at concurrency 1, 4 and 16; 16 slots of 2048 tokens for both engines |
| Order | 3 rounds; round 1 davros then vLLM, round 2 vLLM then davros, round 3 davros then vLLM; a fresh prompt seed per round |
| davros F16 | added the same evening on another `g4dn.xlarge` (us-east-2c, same driver and clock): `wip/w8-cu8` after its rebase onto master `28065fe0`, the bartowski F16 GGUF, 3 rounds alternating with Q8_0 reruns (`t4-serve-f16.sh`); the Q8_0 reruns gave 100.9 / 265.5 / 415.6 tok/s, within 1.2% of the first run |

Every request completed in every run (32/32 at every level).

## Serving: SmolLM2-1.7B, 3 rounds

Mean over the rounds, the rounds' values in brackets.

| engine | c1 tok/s | c4 tok/s | c16 tok/s | TTFT p50 c1 ms | TTFT p99 c16 ms | TPOT p50 c1 / c16 ms |
|---|---|---|---|---|---|---|
| davros CUDA, Q8_0 | 99.7 [98.3, 100.7, 100.1] | 263.8 [263.5, 265.4, 262.6] | 415.4 [416.6, 415.1, 414.4] | 121 | 1925 | 9.3 / 34.5 |
| davros CUDA, F16 | 60.4 [60.7, 60.3, 60.3] | 104.8 [105.2, 104.7, 104.6] | 388.9 [391.8, 390.1, 384.9] | 131 | 1863 | 15.6 / 35.6 |
| davros CUDA, F16, staged GEMV (`eca8e8ee`, 2026-12-03) | 64.5 [63.4, 65.0, 65.1] | 179.9 [180.0, 179.7, 180.1] | 400.1 [402.3, 399.5, 398.6] | 118 | 1837 | 15.0 / 35.5 |
| vLLM, FP16 | 54.4 [54.4, 54.4, 54.4] | 135.4 [135.4, 135.4, 135.4] | 225.9 [225.9, 225.8, 226.1] | 117 | 1709 | 17.6 / 61.5 |

davros on Q8_0 serves 1.8x vLLM's output tokens at every level on the T4 (1.83x, 1.95x, 1.84x).
That compares 8-bit weights with 16-bit ones. At the same weight format, davros F16 against vLLM
FP16, davros is 1.1x at one request, 0.77x at four (vLLM wins) and 1.7x at sixteen. So the c1 and
c4 margins come from Q8_0 reading half the bytes, while the c16 margin holds at F16 (TPOT 35.6
against 61.5 ms). The four-request loss was davros's GEMV, fixed the next day (the staged-GEMV
row and the next section): 1.3x vLLM at four requests on F16 since. vLLM gets the first token out slightly sooner at one request (117 against 121
ms on Q8_0, 131 on F16) and at the tail of 16 (p99 1709 against 1925 and 1863 ms); davros's median
at 16 is far lower (303 against 1128 ms).

## Why davros F16 loses at four requests

davros F16's time per output token is 15.6 ms at one request, 36.6 at four and 35.6 at sixteen,
so four rows cost what sixteen do. The decode step alone shows it (`test_cu_prefill`, release
build, context 512, the same T4): 15.2 / 20.1 / 34.2 / 49.3 ms at 1 / 2 / 4 / 6 rows, then 21.3 ms
at 8 and 26.7 at 16. Below 8 rows F16 and K-quant projections run davros's GEMV on F32
activations (`gemv_kernel`, 92% of the 4-row step in nsys); from 8 rows they run cuBLAS on the F16
weights. Q4_K_M, with a third of F16's bytes, takes the same 33.5 ms at four rows, so the GEMV is
not bound by the weights it reads. It gives each weight row one warp, and each warp reads every
input row's F32 activations again: at four rows that is 16 bytes of activations per weight, about
27 GB a step through L1 and L2, against 3.4 GB of weights. Q8_0 does not have this problem: its
GEMV quantizes the activations to 8 bits once and runs integer dots (11.1 ms at four rows). More
warps a block (8 or 16 instead of 4) changes nothing (34.2 to 35.9 ms). cuBLAS from 2 rows
(`DAVROS_CU_GEMM_ROWS=2`) gives 17.5 / 18.8 / 20.2 ms at 2 / 4 / 6 rows. It is not the fix,
because a step on cuBLAS cannot grow and keep its bits (`same_kernel_rows`), so speculation would
lose its draft rows. The fix is a GEMV that reads each activation chunk once for several weight
rows. It landed after this run (2026-12-03): the block stages a tile of each input row in shared
memory and a warp takes 2 or 4 weight rows, with the same bits. The same T4's decode step at
1 / 2 / 4 / 7 rows went from 15.2 / 20.7 / 35.1 / 58.0 ms to 14.7 / 15.5 / 18.6 / 24.1 (6
interleaved rounds). The serving rows above predate it except the staged-GEMV row: the same
workload, 3 rounds of davros F16 alone on the same T4 (`t4-serve-5112.sh`), 180 tok/s at four
requests against 105 before and vLLM's 135, so davros F16 is ahead of vLLM FP16 at all three
levels (1.2x, 1.3x, 1.8x).

## What to keep in mind when reading these numbers

- The formats differ: davros reads Q8_0 weights (1.8 GB), vLLM FP16 (3.4 GB), so a decode step
  reads about half the weight bytes in davros. On a T4 (about 280 GB/s of reads measured with a
  plain read kernel) a 1.7B model's decode at one request is bound by those bytes. The davros
  F16 row is the like-for-like half on davros's side. The other half, vLLM serving an 8-bit
  checkpoint (INT8 W8A8; FP8 needs compute 8.9), was not tried.
- The T4 has neither engine's fastest kernels: vLLM ran TRITON_ATTN and the FlashInfer sampler
  fell back to its slow path ("unsupported compute capability 7.5"); davros's Q8_0 GEMV runs on
  dp4a, since its int8 tensor-core GEMV needs compute 8.0. On an L4 (2026-11-24) the same model
  gave davros 617 and vLLM 592 tok/s at 16 requests, so the T4 gap is not the L4's.
- davros ran with its default n-gram speculation and vLLM without any. Draft tokens were 0-6% of
  davros's output at every level, so speculation explains little of the gap.
- 32 requests per level means each p99 is the worst or second-worst value of one round. Each
  engine's rounds agree within 2% for throughput.
