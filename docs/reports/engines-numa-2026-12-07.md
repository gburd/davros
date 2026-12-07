# `--engines 2` on a two-socket host, 2026-12-07

This is the multi-socket measurement of ROADMAP 3.9 (row 3-19): one engine per NUMA node
(`--engines 2`, each engine's threads pinned to its node's cores) against one engine over both
sockets (`--engines 1`), on an EC2 c7i.metal-48xl, at 1, 4, 16 and 32 concurrent requests.

Result: two engines serve 1.8 to 2.1 times the tokens of one engine at 16 and 32 requests on
SmolLM2-1.7B, and 1.2 to 1.5 times on Qwen2.5-7B, with a time to first token at 32 requests a
fifth to a quarter of one engine's. At 4 requests Qwen2.5-7B is 17% slower with two engines,
and at one request both models swing between rounds by more than the difference. Both engines
read one copy of the weights, and that copy sits on one node, so one of the two engines reads
its weights from the other socket. The default stays at one engine; per-node weights come
first (see the end).

| | |
|---|---|
| Host | AWS `c7i.metal-48xl` (taco, us-west-2a): 2 x Xeon Platinum 8488C, 48 cores and 96 CPUs per socket, 2 NUMA nodes (distance 10/21), 377 GB, Ubuntu 24.04, kernel 7.0.0-1018-aws |
| OS | `tools/bench_host_setup.sh`: governor performance, transparent hugepages never, `kernel.numa_balancing` 0, apt timers and snapd stopped |
| davros | master `426291cd`, `make release CC=gcc` (gcc 13), AVX-512 VNNI, calibrated once before the runs |
| Models | bartowski SmolLM2-1.7B-Instruct Q8_0 and Qwen2.5-7B-Instruct Q8_0 |
| Client | `tools/bench_serve.py` (vLLM's `endpoint_request_func.py`, vLLM `83630ab8`), 512 prompt tokens, 128 output, greedy; 8 requests at c1, 64 at c4/c16/c32; fresh prompts per level and round |
| Arms | `--engines 1 --threads 96 --parallel 32` (e1, and e1b, the same server again for an A/A on SmolLM2) and `--engines 2 --threads 96 --parallel 16` (e2: 16 slots and 48 pinned threads per engine, engine 0 on CPUs 0-47, engine 1 on 48-95). Both arms 32 slots, `--ctx-size 2048` |
| Rounds | two, servers interleaved (e1, e2, e1b, then reversed) |

## Results

Output tokens/s, the mean of the two rounds (each round's value in the per-level files under
[engines-numa-2026-12-07/](engines-numa-2026-12-07/)).

| model | arm | c1 | c4 | c16 | c32 |
|---|---|---|---|---|---|
| SmolLM2-1.7B Q8_0 | e1 | 50.8 | 92.0 | 137.5 | 147.9 |
| | e1b (A/A) | 50.7 | 91.9 | 145.8 | 151.9 |
| | e2 | 59.4 (70.4, 48.4) | 116.3 | 250.7 | 319.7 |
| | e2 / e1 | 1.17 | 1.26 | 1.77 | 2.13 |
| Qwen2.5-7B Q8_0 | e1 | 17.6 | 43.5 | 80.4 | 88.6 |
| | e2 | 17.9 (21.4, 14.5) | 35.9 | 97.3 | 136.8 |
| | e2 / e1 | 1.02 | 0.83 | 1.21 | 1.54 |

The ratio at c16 and c32 takes the mean of e1 and e1b for SmolLM2. The A/A arms agree within
0.2% at c1 and c4, 6% at c16 and 3% at c32, so every gain above 6% at c4 and above is outside
the noise; the c1 values are not (one e2 round 45% above the other).

| model | level | TTFT p50 e1 / e2 | TPOT p50 e1 / e2 | SIMD barrier share e1 / e2 | peak RSS e1 / e2 |
|---|---|---|---|---|---|
| SmolLM2-1.7B | c16 | 1.03 / 0.77 s | 105.4 / 49.8 ms | 24-30% / 7% | 6.2 / 8.3 GB |
| SmolLM2-1.7B | c32 | 5.61 / 1.20 s | 156.0 / 80.6 ms | 25-32% / 7% | 8.9 / 10.2 GB |
| Qwen2.5-7B | c4 | 1.39 / 1.38 s | 81.6 / 96.6 ms | | 9.9 / 10.5 GB |
| Qwen2.5-7B | c32 | 9.98 / 2.75 s | 250.5 / 185.9 ms | 25-27% / 8% | 11.5 / 12.2 GB |

## Why

**One pool over two sockets waits at its barriers.** e1's 96 SIMD threads spend a quarter of
each step in the pool's barrier at 16 and 32 requests, and use 63-72 of the 96 cores; e2's two
48-thread pools spend 7-8% there and use 78-85 cores. The cross-socket barrier and the remote
half of every step's reads are what the second engine removes.

**Each engine gets its own prompt budget.** `--max-batched-tokens` (128 on the CPU) is per
engine, so two engines prefill 256 prompt tokens a step between them against one engine's 128.
At 32 requests of 512 tokens that is most of the TTFT difference (5.6 against 1.2 s on
SmolLM2), and some of the throughput. A run of e1 with `--max-batched-tokens 256` would
separate the two effects; it was not made.

**The weights live on one node.** `numastat -p` every 20 s during the runs shows where each
server's pages sit. Every e1 server kept 93-100% of its memory on one node (2.7-3.4 GB for
SmolLM2, 9.4-9.9 GB for Qwen2.5-7B), node 0 or node 1 depending on the start. The e2 servers
kept 90-99% on one node for Qwen2.5-7B and 71-92% for SmolLM2, whose smaller weights leave the
second engine's KV pool a larger share on the other node. So with two engines, one engine's 48
threads read every weight across the socket link. The loader's Q8_0 16-row repack copies the
weights into new memory and drops the mapped pages, so the copy lands wherever the repack's
threads first touch it. I suspect the remote engine is why Qwen2.5-7B loses at c4, where its
decode is bound by weight reads and each engine has half the threads, and why e2's c1 rounds
differ by 45%: the 8 prompts of a round go to the engine their first message hashes to, so a
round whose prompts land mostly on the local engine runs faster. The per-request engine pick
was not logged, so this is not verified.

**Memory.** Two engines hold two KV pools and two prompt caches: peak RSS is 0.6-2.1 GB higher.

## What this changes

`--engines 2` on a two-socket host is the faster configuration from 16 requests up for both
models, and up to 2.1 times at 32. It is not the default: it loses 17% at 4 requests on the 7B,
the single-request result is inside its own round-to-round swing, and two rounds of one host
type are thin ground for changing what every multi-socket user gets. The next step is the open
half of row 3-18, each engine's weights on its own node (a per-node copy where RAM allows, or
the layers first touched from the engine's node), then this run again with a third arm,
`--engines 1 --max-batched-tokens 256`. If two engines then win at every level, the default
can become one engine per NUMA node for CPU models served with `--parallel` 2 or more.

## Not measured

llama.cpp and vLLM on this host; `--engines 1` at 48 threads on one socket (the calibration's
thread sweep found 16 threads faster than 96 for one request: 67.4 against 50.8 tok/s); a
second A/A arm on Qwen2.5-7B; 4 or more engines; an r7i or AMD host.

## Reproducing

[engines_run.sh](engines-numa-2026-12-07/engines_run.sh) on a fresh c7i.metal-48xl (Ubuntu
24.04): it runs `tools/bench_host_setup.sh` with `SETUP_ONLY=1` (packages, OS tuning, builds at
the revisions above, the client venv and the SmolLM2 models), fetches Qwen2.5-7B, calibrates
once, samples `numastat` every 20 s, and runs `tools/bench_serve.py --threads 96 --parallel 32
--input-len 512 --output-len 128 --rounds 2` per model, with `--server davros#e2:e2.sh` (a
wrapper that adds `--engines 2 --parallel 16`). The whole run took 56 minutes after the 4-minute
setup.
