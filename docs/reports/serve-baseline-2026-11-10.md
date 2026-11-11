# Serving baseline: davros and llama.cpp, 2026-11-10

First run of `tools/bench_serve.py` on a quiet bare-metal host (ROADMAP Stage 3.0b). Its
purpose is a reference point for the work that follows, so it reports where davros stands, not
a comparison it wins. Raw data: [`benchmark_results/serve_2026-11-10/`](../../benchmark_results/serve_2026-11-10/)
(`<run>/results.json` per request level and round, `<run>/meta.json`, `<run>/summary.md`;
server logs are not committed).

## Setup

| | |
|---|---|
| Host | AWS `c7i.metal-24xl` (us-east-2a), Intel Xeon Platinum 8488C, 1 socket, 48 cores / 96 threads, 188 GB; Ubuntu 24.04, kernel in `uname.txt`; governor `performance`, THP off, NUMA balancing off, apt timers stopped |
| Pinning | each server on cores 0-23 (physical, no SMT siblings), 24 threads; the client on the remaining cores |
| davros | `b5d4900` (master after P3 and the serving metrics; **before** chunked prefill `6f40f70` and before the Q8_0 zero-copy loader work on branch `s1-loader`) |
| llama.cpp | `7d7f028`, `llama-server`, `-np` = the run's parallel slots, `-c` 2048 per slot, built with `GGML_NATIVE=ON` |
| Client | vLLM's own request functions (`vllm/benchmarks/lib/endpoint_request_func.py`, `main` of 2026-11-10) with the session `vllm bench serve` creates; `/v1/completions`, streaming, `ignore_eos` |
| Models | SmolLM2-135M-Instruct and SmolLM2-1.7B-Instruct, Q8_0 GGUF (bartowski), the same file for both servers |
| Workload | random-word prompts of 512 words (~520 tokens), 256 output tokens (B1) or 128 (B2); B1: `--parallel 1`, concurrency 1; B2: 16 slots, concurrency 1, 4, 16; 3 rounds, servers interleaved |

## Results

Output tokens per second over the whole run, mean ± standard deviation over 3 rounds; latency
percentiles are per request (TTFT, time per output token).

**SmolLM2-135M Q8_0**

| scenario | server | concurrency | completed | output tok/s | TTFT p50 | TPOT p50 |
|---|---|---|---|---|---|---|
| B1 | davros | 1 | 48/48 | 83.4 ± 4.6 | 1915 ms | 6.3 ms |
| B1 | llama.cpp | 1 | 48/48 | 288.3 ± 3.7 | 67 ms | 3.3 ms |
| B2 | davros | 1 | 192/192 | 129.1 ± 1.2 | 272 ms | 5.8 ms |
| B2 | davros | 4 | 192/192 | 173.5 ± 1.2 | 431 ms | 19.9 ms |
| B2 | davros | 16 | 192/192 | 200.7 ± 0.8 | 716 ms | 73.5 ms |
| B2 | llama.cpp | 1 | 192/192 | 268.7 ± 4.8 | 60 ms | 3.3 ms |
| B2 | llama.cpp | 4 | 192/192 | 592.4 ± 3.6 | 51 ms | 6.4 ms |
| B2 | llama.cpp | 16 | 184/192 | 515.1 ± 13.8 | 102 ms | 31.6 ms |

**SmolLM2-1.7B Q8_0**

| scenario | server | concurrency | completed | output tok/s | TTFT p50 | TPOT p50 |
|---|---|---|---|---|---|---|
| B1 | davros | 1 | 24/24 | 10.0 ± 0.1 | 17889 ms | 39.3 ms |
| B1 | llama.cpp | 1 | 24/24 | 62.6 ± 0.5 | 389 ms | 14.7 ms |
| B2 | davros | 1 | 144/144 | 15.3 ± 0.1 | 3143 ms | 41.2 ms |
| B2 | davros | 4 | 144/144 | 25.0 ± 0.1 | 4835 ms | 123.9 ms |
| B2 | davros | 16 | 144/144 | 28.3 ± 0.1 | 7693 ms | 496.2 ms |
| B2 | llama.cpp | 1 | 144/144 | 57.1 ± 0.2 | 408 ms | 14.6 ms |
| B2 | llama.cpp | 4 | 144/144 | 122.3 ± 0.1 | 343 ms | 30.3 ms |
| B2 | llama.cpp | 16 | 135/144 | 160.4 ± 5.9 | 1246 ms | 88.6 ms |

`llama-bench` on the same cores (24 threads): 135M prefill 12 725 tok/s, decode 499 tok/s;
1.7B prefill 1 587 tok/s, decode 82 tok/s.

## What the numbers say

- **davros is 2–6x behind llama.cpp in this build.** Single-stream decode: 135M 6.3 vs 3.3 ms
  per token, 1.7B 39 vs 15 ms. At 16 concurrent requests on 1.7B: 28 vs 160 tok/s.
- **Prefill is the largest gap.** With `--parallel 1` davros prefilled one token per forward
  pass: 17.9 s for ~520 tokens on 1.7B (29 tok/s against llama-bench's 1 587). Already fixed
  on master after this run (`6f40f70`, chunked prefill: 6x on werk with identical output). The
  batch core's chunks (B2) take 3.1 s for the same prompt, so the batched GEMM kernels are the
  next 7x (ROADMAP 3.2).
- **Decode reads 4x the bytes it should.** This build dequantizes Q8_0 weights to F32 at load.
  Branch `s1-loader` keeps them as Q8_0 and measured 140 → 272 tok/s on 135M on werk; it is
  being merged.
- **Long prefills stall running decodes.** davros ITL p99 on 1.7B reaches 910 ms at concurrency
  4: a 128-row prefill chunk shares a step with every decoding request. A step budget that
  caps prefill rows while others decode is ROADMAP 3.6.
- **Every davros request completed.** llama-server lost 6% of requests at concurrency 16 (8 of
  192 on 135M, 9 of 144 on 1.7B), all `ServerDisconnectedError` from the client while reusing
  a kept-alive connection. The cause was not traced (**UNVERIFIED**: likely llama-server
  closing kept-alive connections while the client reuses them). davros answers with
  `Connection: close` and is not exposed to that race. With aiohttp's default connection pool
  (a first run, discarded) llama-server lost 15–25% at concurrency 4 and above.

## Rerun after the first fixes (davros `c26eb67`)

Same host, same settings and client, davros only (llama.cpp numbers above are unchanged code),
after chunked prefill (`6f40f70`) and the Q8_0 zero-copy loader (merge `c26eb67`). Data:
[`after-c26eb67/`](../../benchmark_results/serve_2026-11-10/after-c26eb67/).

| model | scenario | concurrency | output tok/s before → after | TTFT p50 before → after | TPOT p50 before → after | llama.cpp tok/s |
|---|---|---|---|---|---|---|
| 135M | B1 | 1 | 83.4 → 175.9 | 1915 → 245 ms | 6.3 → 4.8 ms | 288.3 |
| 135M | B2 | 1 | 129.1 → 157.7 | 272 → 243 ms | 5.8 → 4.6 ms | 268.7 |
| 135M | B2 | 4 | 173.5 → 198.3 | 431 → 389 ms | 19.9 → 17.3 ms | 592.4 |
| 135M | B2 | 16 | 200.7 → 215.3 | 716 → 666 ms | 73.5 → 68.7 ms | 515.1 |
| 1.7B | B1 | 1 | 10.0 → 40.6 | 17889 → 1746 ms | 39.3 → 18.6 ms | 62.6 |
| 1.7B | B2 | 1 | 15.3 → 29.8 | 3143 → 1737 ms | 41.2 → 20.2 ms | 57.1 |
| 1.7B | B2 | 4 | 25.0 → 42.6 | 4835 → 2752 ms | 123.9 → 73.5 ms | 122.3 |
| 1.7B | B2 | 16 | 28.3 → 45.8 | 7693 → 4590 ms | 496.2 → 306.5 ms | 160.4 |

Single-stream on 1.7B moved from 6.3x to 1.5x behind llama.cpp, and its TTFT from 46x to 4.5x.
Batched serving improved less (1.6–1.7x on 1.7B) and is now the largest gap: 3.5x at
concurrency 16. That is the batched GEMM work (ROADMAP 3.2), which also covers prefill (TTFT
still 4.5x).

## Correction (2026-11-11): the baseline replayed one prompt set

`tools/bench_serve.py` sent the same 48 prompts at every concurrency level and round.
llama-server keeps each slot's prompt and has a prompt cache (`--cache-ram`), so after the
first level up to half of its prefills were cache hits (its log: 144 of 435 prompt
evaluations were full 516-token prefills, the rest 1 token). davros, because of a slot-choice
bug fixed in `b72f681`, reused 2 tokens of each. The tables above therefore compare llama.cpp
with most prefills cached against davros computing every prefill, and overstate the gap at
concurrency 4 and 16.

Since `b72f681` every (round, level) gets fresh prompts. Rerun on werk (Xeon 8375C, 24
threads, unpinned, load 4-18 during the run, so treat as indicative), SmolLM2-1.7B Q8_0,
davros `b72f681` against llama.cpp `7d7f028`, 32 requests per level, 512-token prompts, 128
output tokens, 2 rounds; data in
[`serve_2026-11-11-werk/`](../../benchmark_results/serve_2026-11-11-werk/):

| server | concurrency | output tok/s | TTFT p50 / p99 ms | TPOT p50 ms |
|---|---|---|---|---|
| davros | 1 | 22.7 | 2413 / 2490 | 25.4 |
| llama.cpp | 1 | 28.4 | 1747 / 1777 | 21.9 |
| davros | 16 | 33.9 | 6825 / 43175 | 398.3 |
| llama.cpp | 16 | 50.3 | 13476 / 27401 | 209.9 |

With every prompt new, the run is mostly prefill (16.5k prompt tokens against 4k output
tokens). davros prefills at about 200 tok/s against llama.cpp's 310, and its p99 TTFT is long
because a request waits for its slot while earlier prompts are prefilled 128 rows at a time
(ROADMAP 3.6, step budget). Decode at concurrency 16 with short prompts is 180 tok/s for
davros against 154 for llama.cpp's `llama-batched-bench` on the same host.

## Caveats

- One host, one model family, one quantization; no vLLM CPU baseline yet (it loads HF
  safetensors in BF16, not this GGUF).
- No A/A run of the same binary to bound noise; the round-to-round spread (≤ 5% for davros,
  ≤ 3% for llama.cpp except c16) is the only variance estimate.
- The client and servers share one socket (different cores).
