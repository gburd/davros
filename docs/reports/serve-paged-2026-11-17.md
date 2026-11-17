# CPU serving with the paged KV pool, 2026-11-17

ROADMAP Stage 3.3a-c and 3.6 (branch `wip/paged`): every `--parallel` slot's KV in one pool of
16-position blocks, a block prefix cache shared by all slots, preemption by recompute when the
pool runs out, and `--max-batched-tokens` / `--max-seqs`. This run compares the branch with
master and llama.cpp on one CPU host. Raw data:
`benchmark_results/serve_2026-11-17-paged/{plain,prefix}` (`results.json`, `summary.md` and
`meta.json` per server and round; `run.log` is the run's console output).

| | |
|---|---|
| Host | AWS `c7i.8xlarge` (us-east-2a): 32 vCPUs of a Xeon Platinum 8488C, 64 GB, Ubuntu 24.04. A shared VM; servers pinned to CPUs 0-15 with 16 threads |
| davros master | `6de91ea` (`davros v0.2.0-218-g6de91ea`) |
| davros paged | `e329f93` (`davros v0.2.0-226-ge329f93`) |
| llama.cpp | `7d7f028`, `llama-server -np 32 -c 65536` |
| Client | `tools/bench_serve.py` with vLLM's request functions (`/v1/completions`, streaming, `ignore_eos`), fresh prompts per round and level, the three servers interleaved, order reversed in round 2 |
| Workload | SmolLM2-1.7B-Instruct Q8_0; `--parallel 32`, 2048 positions of context per slot; 512-token prompts, 128 output tokens; 16 requests at concurrency 1, 64 at 4, 16 and 32; 2 rounds |
| Shared prefix | the same 1000-token system prompt (`--prefix-len 460`) before every 516-token prompt; 32 requests at concurrency 4 and 16; 2 rounds |

## Results

Output tokens per second, mean of 2 rounds (each round's value in brackets); time to first
token (TTFT) and time per output token (TPOT); peak RSS of the server process over the run.

### Fresh prompts

| server | c1 | c4 | c16 | c32 | peak RSS |
|---|---|---|---|---|---|
| davros master | 43.1 [43.1, 43.0] | 70.0 [69.6, 70.4] | 97.2 [97.2, 97.2] | 99.2 [100.1, 98.2] | 10284 MiB |
| davros paged | 45.8 [45.8, 45.7] | 77.0 [76.7, 77.2] | 106.4 [106.5, 106.4] | 107.9 [107.4, 108.4] | 8840 MiB |
| llama.cpp | 47.0 [47.3, 46.6] | 69.8 [69.9, 69.8] | 81.6 [81.7, 81.5] | 84.0 [83.6, 84.5] | 24298 MiB |

| server | TTFT p50 c1 / c4 / c16 / c32 | TTFT p99 c16 / c32 | TPOT p50 c1 / c4 / c16 / c32 |
|---|---|---|---|
| davros master | 774 / 1198 / 1558 / 8388 ms | 12206 / 29475 ms | 17.3 / 48.3 / 149.5 / 226.5 ms |
| davros paged | 718 / 1055 / 1426 / 8143 ms | 12451 / 30270 ms | 16.3 / 44.0 / 137.1 / 220.5 ms |
| llama.cpp | 582 / 2370 / 4319 / 6141 ms | 9291 / 20027 ms | 16.9 / 38.8 / 158.3 / 332.3 ms |

Peak RSS at concurrency 1 alone: master 7134 MiB, paged 2655 MiB, llama.cpp 18307 MiB.

### Shared 1000-token system prompt

| server | c4 | c16 | TTFT p50 c4 / c16 | TTFT p99 c16 | TPOT p50 c4 / c16 | peak RSS |
|---|---|---|---|---|---|---|
| davros master | 49.2 [49.0, 49.5] | 50.9 [50.9, 50.9] | 1210 / 9152 ms | 44086 ms | 65.7 / 218.3 ms | 12850 MiB |
| davros paged | 54.4 [54.4, 54.4] | 76.6 [74.0, 79.2] | 1128 / 2803 ms | 19408 ms | 58.7 / 182.3 ms | 6539 MiB |
| llama.cpp | 37.4 [37.2, 37.6] | 37.7 [37.3, 38.1] | 1558 / 8772 ms | 17071 ms | 91.4 / 347.8 ms | 21942 MiB |

The cache across slots, checked directly (`.agent/prefix_hits.sh` in the worktree, not part of
the timed runs): one request with the 1032-token prompt, then 16 at once that share its first
1000 tokens. On the branch every one of the 16 reports `cached_tokens` 960 (60 full blocks); on
master one reports 966 and the other 15 report 0, since only the slot that served the first
request holds that prefix.

## What the numbers say

- **Throughput is up 6-10% on fresh prompts** at every concurrency (77.0 against 70.0 at c4,
  106.4 against 97.2 at c16), and TPOT is lower. Decode A/B on the same host found the
  single-request path unchanged or slightly faster (CLI SmolLM2-1.7B 35.28 against 34.98
  tok/s, Llama-3.2-1B 52.47 against 52.27; change trace 2026-11-17), so the gain is in the
  batched step. It is consistent with the attention loop's rewrite (one table lookup per
  16-position run instead of a mapped index per position) and with blocks being reused warm,
  but this run does not separate the two.
- **Memory follows the tokens held, not `--parallel` x context.** At c1 the branch peaks at
  2.7 GB against 7.1 GB on master; at c32 8.8 against 10.3 GB. SmolLM2-1.7B has 32 KV heads of
  64 (no GQA), so a position costs 384 KiB of F32 KV, and 32 requests of 640 positions hold
  7.5 GiB whatever the layout: at c32 most of the memory is the KV in use.
- **A shared system prompt is computed once.** With 16 concurrent requests sharing 1000 tokens,
  the branch serves 76.6 tok/s against master's 50.9 and llama.cpp's 37.7, TTFT p50 drops from
  9.2 s to 2.8 s, and peak RSS halves (6.5 against 12.9 GB) because the 60 shared blocks are
  held once instead of once per slot.
- **Tail TTFT at c32 is unchanged** (p99 30 s against 29 s): with 32 decoding rows and 128-row
  steps, prefill for 512-token prompts still waits behind decode. Lowering
  `--max-batched-tokens` does not help: the review measured 32 rows per step at c32, which
  cut TPOT from 222 to 65 ms but raised TTFT p99 from 30.7 to 39.5 s. Bounding the tail needs
  admission that weighs waiting prompts against decode rows, not a smaller step.

## Caveats

- One host, 2 rounds; the round-to-round spread is under 1.5% except paged c16 shared-prefix
  (74.0 and 79.2).
- llama.cpp lost requests to `ServerDisconnectedError` (plain c16 1, c32 3; shared-prefix c16
  1 and 3). Master lost one plain c32 request in round 2 to a client-side `UnicodeDecodeError`
  (a streamed chunk that was not valid UTF-8); the branch lost none, which one occurrence does
  not show to be a difference.
- llama.cpp is configured with `-c 65536` for 32 slots of 2048 and allocates it all at start.
