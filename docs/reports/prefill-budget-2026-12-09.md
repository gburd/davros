# --prefill-budget: a cap on the steps that carry decode rows (row 3-52, 2026-12-09)

## Question

With `--parallel`, each batched step carries every replying request's next token first, then
chunks of waiting prompts up to `--max-batched-tokens`. A long prompt that arrives while
others reply fills the step with prompt rows, and each reply waits for that whole step. Does
today's rule protect decode with chat prompts, and does a smaller cap on the steps that carry
decode rows (vLLM's chunked-prefill token budget, decode first) do better?

## Setup

- AWS c7i.4xlarge (8 cores, 16 threads), Ubuntu 24.04, gcc, `make release`. The server on cores
  1-7 (CPUs 1-7 and 9-15, `--threads 7`), the client on CPU 0.
- AWS g4dn.xlarge (Tesla T4, CUDA, `make release CUDA=1`), SmolLM2-1.7B Q8_0 on the GPU, the
  server on CPUs 1-3.
- `tools/bench_serve.py --long-len 1024`: 128-word prompts with every 8th one 1024 words, 128
  output tokens, 32 requests a level, `--parallel 32 --ctx 1536 --spec off`.
- A = master 9d3a6802 (no budget), B = the branch (`--prefill-budget` 64 on the CPU). An A/A
  first, then rounds that alternate the arm order; medians over rounds, and the B/A ratio per
  round.

## Results (B/A, medians over rounds; the count says in how many rounds B was lower)

Qwen3-0.6B Q8_0 on the c7i, 12 rounds (A/A within 1.6% except TTFT p50 at c16):

| requests at once | tok/s | TTFT p50 | TTFT p99 | TPOT p50 | TPOT p99 | ITL p99 |
|---|---|---|---|---|---|---|
| 4 | 1.016 | 0.720 (12/12) | 1.086 (0/12) | 1.022 | 0.989 | 0.644 (12/12) |
| 8 | 1.032 | 0.750 (12/12) | 1.000 | 0.955 | 0.942 (12/12) | 0.569 (12/12) |
| 16 | 1.037 | 1.024 | 1.066 (0/12) | 0.941 | 0.911 (12/12) | 0.537 (12/12) |
| 32 | 1.017 | 1.058 | 1.190 (0/12) | 0.831 | 0.721 (12/12) | 0.540 (12/12) |

SmolLM2-1.7B Q8_0 on the c7i, 6 rounds (A/A within 1%):

| requests at once | tok/s | TTFT p50 | TTFT p99 | TPOT p50 | TPOT p99 | ITL p99 |
|---|---|---|---|---|---|---|
| 8 | 0.993 (6/6) | 0.877 (6/6) | 1.098 (0/6) | 0.989 | 0.972 (6/6) | 0.566 (6/6) |
| 32 | 0.947 (6/6) | 1.214 (0/6) | 1.366 (0/6) | 0.868 | 0.790 (6/6) | 0.590 (6/6) |

Today's rule does not protect decode: without a budget the worst gap between two tokens of a
reply (ITL p99) is 2 to 3 times TPOT p99 (Qwen3-0.6B c8: 289 against 51 ms). A 64-row budget
cuts that gap by 36-46% on both models at every level, and TPOT p99 by up to 28%. What it costs
is the long prompts' first token: TTFT p99 rises 0-19% on Qwen3-0.6B and 10-37% on SmolLM2-1.7B
(c32: 22.3 to 30.4 s). Throughput rises 2-4% on Qwen3-0.6B, falls 0.7% on SmolLM2-1.7B at c8
and 5.3% at c32.

On the T4 a 256-row budget beside the GPU default of 512 (6 rounds, round 0 an A/A) cut ITL p99
by 29-33% at c8-c32, but cost 6-8% throughput and 27-39% TTFT p99, the same as
`--max-batched-tokens 256`. The GPU default is no budget.

## Decision

`--prefill-budget N`: a step that carries decode rows takes at most N rows (decode and draft
rows first, never cut; the first prompt chunk at least one row); a step of prompt rows only
still takes `--max-batched-tokens`. Default 64 on the CPU, 0 (none) when a GPU `--device`
runs the step, keyed on the device only. On SmolLM2-1.7B the same 64 rows keep the same gains
(ITL p99 -41% to -43%) at a larger price at c32 (throughput -5%, TTFT p99 +37%), so 64 is not
wrong there, only dearer; two model sizes are too few to fit a rule by size, and none is
built. A deployment that wants the long prompts' first token sooner sets `--prefill-budget 0`
or a larger budget.

Evidence: /scratch/davros/w9-serve/c7i/ab352b-q06.txt, ab352b-s17.txt (B/A), ab352cpu.txt
(the probe's budgets 32 and 64), /scratch/davros/w9-serve/t4/ab352t4.txt (T4).
