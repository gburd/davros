# GPU `--max-batched-tokens`: 256 against 512 on a Tesla T4, 2026-12-04

With `--device` naming a GPU, the server's default step size, `--max-batched-tokens`, goes
from 256 to 512 (row 5-32). This report holds the measurements the change rests on. Raw
logs are kept in `/scratch/davros/w8-cu8d/ev/` on the lead host. They are not in this
repository.

## Setup

- AWS g4dn.xlarge: Tesla T4 (sm_75, 15 GB), 4 vCPU, CUDA 13.0, gcc 13, davros master
  63aa365a built with `make release CUDA=1`.
- `tools/bench_serve.py`, 512 prompt tokens and 128 output tokens a request, 32 requests,
  `--parallel 16` with 2048 positions a slot, `--device cuda`, at 1, 4 and 16 requests at once.
- The two settings alternate in each round. SmolLM2-1.7B-Instruct `Q8_0` ran 3 rounds at
  every concurrency plus 4 more rounds at 16. Qwen2.5-7B-Instruct `Q4_K_M` ran 3 rounds.
  The figures are medians over the rounds.

## Results (256 -> 512)

| model | requests at once | output tok/s | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | ITL p99 ms |
|---|---|---|---|---|---|---|
| SmolLM2-1.7B Q8_0 | 1 | 99.2 -> 101.4 | 125 -> 112 | 138 -> 127 | 9.3 -> 9.3 | 10.4 -> 10.7 |
| SmolLM2-1.7B Q8_0 | 4 | 263.7 -> 266.3 | 188 -> 215 | 462 -> 407 | 13.8 -> 13.4 | 56.1 -> 92.5 |
| SmolLM2-1.7B Q8_0 | 16 (7 rounds) | 408.7 -> 414.3 | 304 -> 304 | 1935 -> 1630 | 35.0 -> 35.5 | 62.5 -> 102.0 |
| Qwen2.5-7B Q4_K_M | 1 | 29.3 -> 30.0 | 650 -> 518 | 663 -> 528 | 27.9 -> 28.8 | 52.2 -> 52.2 |
| Qwen2.5-7B Q4_K_M | 4 | 53.4 -> 57.7 | 948 -> 781 | 2458 -> 1905 | 67.7 -> 64.3 | 286 -> 425 |
| Qwen2.5-7B Q4_K_M | 16 | 102.1 -> 112.3 | 1480 -> 1310 | 10031 -> 7310 | 139.7 -> 129.4 | 300 -> 438 |

The time-to-first-token p99 falls at every level on both models: by 16% for SmolLM2-1.7B at
16 requests and by 27% for Qwen2.5-7B, whose 16-request throughput also rises 10%. The time
per output token stays within the rounds' spread for SmolLM2-1.7B at 16 requests (256: 34.7
to 35.2 ms over 7 rounds; 512: 35.0 to 35.6) and falls 5% to 7% for Qwen2.5-7B at 4 and 16.
Qwen2.5-7B's 1-request TPOT is noisy in both settings (256: 26.1 to 28.6 ms; 512: 27.8 to
29.1).

The cost is the gap between two tokens of one stream at its worst: the inter-token p99 rises
from 56 to 92 ms and from 62 to 102 ms for SmolLM2-1.7B at 4 and 16 requests, and by 40% to
46% for Qwen2.5-7B. A larger step carries more prompt rows beside each decode step, so a
replying stream waits longer on a step that also runs a new prompt. A deployment that cares
most about smooth streaming sets `--max-batched-tokens 256`. A prefill budget that protects
decode steps is planned (ROADMAP 3.6, row 3-52).

An NVIDIA L4 (2026-12-03, SmolLM2-1.7B Q8_0, 16 requests, 3 rounds) gave the same picture:
TTFT p99 1134-1142 ms at 256 against 893-916 at 512, TPOT 22.7-23.0 ms in both.

## Memory

Device memory used once the server is healthy (nvidia-smi, 16 slots of 2048 positions):

| model | 256 | 512 |
|---|---|---|
| SmolLM2-1.7B Q8_0 | 11033 MiB | 11077 MiB (+44) |
| Qwen2.5-7B Q4_K_M | 10141 MiB | 10361 MiB (+220) |

The scratch grows with the step (SmolLM2-1.7B: KV and scratch 6.57 to 6.65 GB) and the F16
copies of the weights, which take what free memory is left, give some of it back (3.02 to
2.98 GB).
