# The GPU part's KV in blocks, 2026-12-22

Row 3-13 (ROADMAP 3.3, 5.4; branch `wip/w9-gpupaged-v2`; design `docs/design/gpu-paged-kv.md`):
a Vulkan or CUDA part keeps its KV cache in the batch core's 16-position blocks instead of a
whole context per slot. This report compares the branch with the master it is based on: decode
speed at 1, 4 and 16 clients, the largest context a whole-GPU server starts, and the c1 decode
cost that the block lookup added before the attention kernel read whole tiles.

## Method

Every A/B builds arm A from master and arm B from the branch, never the branch with a switch
off. Each host gets an A/A first (master against itself, round 0), then interleaved rounds in
ABBA order (odd rounds master first, even rounds the branch first), each arm a fresh server.
The client is `load.py` (stdlib, streaming chat, temperature 0, `ignore_eos`): c clients each
send 2 requests one after another, 128 output tokens, 200-word prompts that differ per client and
request. The figure is aggregate decode tokens per second; the ratio is the median of the
per-round B/A ratios with their range. A ratio inside the A/A spread is no result.

| | thor | daisy g5.xlarge |
|---|---|---|
| Host | 2 x 56-core Xeon (AVX-512, AMX), 62 GB, owned | AWS us-east-2b / us-west-2b, 4 vCPUs, 16 GB, a VM |
| GPU | NVIDIA RTX PRO 4000 Blackwell, 24 GB, sm_120 | NVIDIA A10G, 24 GB, sm_86, driver 620.70.10 |
| Toolkit | CUDA 13.0.88 (nixpkgs, `/scratch/davros/tc`) | CUDA 13.0 (apt), NVIDIA Vulkan ICD |
| Pinning | server and client under `bench-pin --node 0 --cpus 16` (host-lease /lan/thor) | `taskset -c 0-3`, `--threads 4` |
| Model | Qwen3-30B-A3B Q4_K_M, whole on the GPU | Qwen2.5-7B-Instruct Q8_0 |
| Server | `--device cuda --placement single --parallel 16 --ctx-size 3072` | `--parallel 16 --ctx-size 2048`, `--device cuda` or `vulkan` `--placement single`, or `--device cuda --gpu-layers 20` (a split) |
| Spec | `--spec auto` (the default: n-gram drafts on a GPU) | auto, and for Vulkan also `--spec off` |

Both arms hold the same blocks: under the planner's rule a paged part reserves what master's
contiguous part reserves (`[GPU] KV in blocks: 3072 blocks` for 16 x 3072 on thor, 2048 for 16 x
2048 on the A10G). Results are pinned results; neither host had its clocks fixed (no owner
grant for thor, no access on a VM), so the A/A is the noise floor.

## The c1 decode cost and its fix

The first thor A/B (branch 977dfc4a6) put c1 decode at 0.978 of master against an A/A of 1.017,
and hoisting the row's table out of the position loop (184406c07) only reached 0.983 against
0.989. Nsight Systems on thor (CUDA trace with graph nodes, c1, 4 requests of 128 tokens, the
decode windows only, 381 steps):

| | step period | attn_kernel<128, 8> per step | attn_kernel a call | kv_store per step |
|---|---|---|---|---|
| master 0c9674134 | 8263 us | 1251 us | 25.3 us | 67.2 us |
| branch 184406c07 | 8468 us (+2.5 %) | 1409 us (+158) | 28.5 us (+12.5 %) | 70.7 us |
| master (second run) | 8105 us | 1191 us | 24.5 us | 65.1 us |
| branch 0943ccaf6 (fix) | 8127 us (+0.27 %) | 1205 us (+14) | 24.6 us (+0.4 %) | 68.5 us |

The decode attention kernel accounted for the whole gap. Each lane looked up its own position's
block (one dependent table load per position for K and NL more for V), and the loads sat on the
kernel's critical path. The fix uses the fact that a warp's 32-position tile is two whole blocks
whenever the row's range starts on a block boundary, which holds for every tile unless a sliding
window moves the start. A warp reads the two block ids once a tile, a tile ahead (the first
before it stages the queries), and every K and V offset in the tile is arithmetic on them, as in
the contiguous layout. Same bits: test_cu_model's paged part matches the fixed table bit for bit,
and three plants (the K halves swapped, the V halves swapped, the current tile's ids instead of
the next one's) each fail test_cu_ops (628/764) and test_cu_model's greedy check on their own.
kv_store keeps its lookup per element: a version with one lookup a row ran slower on thor
(1.54 against 1.46 us a call, master 1.38).

A warp shuffle of the 64-bit offsets instead of the lookups (caaa0018b) cost more: thor c1 0.952.

## Decode speed

### thor, Qwen3-30B-A3B whole (master 3b67cdaa7 vs e63adc705, 6 rounds; A/A round 0)

| clients | master tok/s | branch tok/s | B/A [range] | A/A | TTFT master / branch |
|---|---|---|---|---|---|
| 1 | 108.77 | 108.45 | 0.997 [0.993..1.000] | 1.015 | 0.31 / 0.32 s |
| 4 | 210.84 | 208.87 | 0.992 [0.988..1.002] | 0.975 | 0.87 / 0.86 s |
| 16 | 216.34 | 226.24 | 1.047 [1.040..1.052] | 0.981 | 1.82 / 1.30 s |

Verdict: STABLE at c1 and c4 (within the A/A), c16 faster with a shorter time to first token
(the admission order of a paged core). Each later base repeated it (A/A round 0 and 4 ABBA
rounds, or 4 rounds against the first A/A):

| branch vs master | c1 B/A [range] | A/A | c4 B/A | A/A | c16 B/A |
|---|---|---|---|---|---|
| fce30dea0 vs e56f59525 | 0.997 [0.997..1.011] | (1.015) | 0.990 | (0.975) | 1.042 |
| a3b56dd89 vs c22fdd357, 6 rounds | 0.997 [0.996..1.000] | 0.993 | 0.996 | 0.989 | 1.043 |
| 33786171a vs 631f9ad47 | 0.997 [0.997..0.999] | 0.992 | 0.997 | 0.991 | 1.044 |
| fac8f14ca vs ebc9104b3 | 0.996 [0.996..0.997] | 0.990 | 0.995 | 0.983 | 1.042 |

Those rounds let each request arrive as the previous one ended, so a c4 run's requests met in
one of three orders, worth about 3% of c4 tok/s, drawn afresh each run; interleaving cannot
cancel that. The final measurement uses a fixed schedule instead (each wave of requests starts
together, the same prompts every run), with copy-on-write prompt reuse on the branch, against
master 4658ac768: an A/A of both arms in round 0, then 6 ABBA rounds.

| clients | branch/master (95% CI) | rounds branch ahead | A/A master | A/A branch |
|---|---|---|---|---|
| 1 | 1.002 [1.001..1.002] | 6/6 | 1.002 | 0.999 |
| 4 | 0.994 [0.992..0.996] | 0/6 | 0.981 | 0.998 |
| 16 | 1.104 [1.101..1.106] | 6/6 | 0.983 | 0.996 |

Verdict: c1 STABLE (within the A/A); c16 STABLE, 10% faster, time to first token 2.48 to
1.78 s; c4 NOISY: -0.6%, inside master's A/A (one outlier run) but behind in every round.
The c4 cost is the paged attention kernels (nsys, two fixed 4 x 8 pairs): attn_kernel 1.3 us
a call more (188 registers against 167 at sm_120, no spills; 2 blocks an SM against 3, which
c4's 128 blocks never fill), attn_rows_kernel 45 ms and kv_store 11 ms more over the run.
Copy-on-write wins prompt rows back (prompt waves of 298 rows against master's 330, 330, 322
and 298; kq_gemm 48 to 59 ms less).

### A10G, Qwen2.5-7B Q8_0 (master 3b67cdaa7 vs e63adc705 for CUDA, 6 rounds; e56f59525 vs fce30dea0 for Vulkan, 4 rounds)

| config | clients | master tok/s | branch tok/s | B/A [range] | A/A |
|---|---|---|---|---|---|
| CUDA whole | 1 | 59.25 | 59.02 | 0.996 [0.996..0.996] | 1.000 |
| CUDA whole | 4 | 162.76 | 161.60 | 0.987 [0.976..1.010] | 0.991 |
| CUDA whole | 16 | 303.22 | 314.39 | 1.038 [1.034..1.042] | 0.999 |
| CUDA split, 20 of 28 layers | 1 | 5.09 | 5.11 | 1.005 [1.004..1.006] | 1.002 |
| CUDA split, 20 of 28 layers | 4 | 6.38 | 6.45 | 1.014 [1.002..1.047] | 1.002 |
| Vulkan whole, `--spec off` | 1 | 51.41 | 51.16 | 0.991 [0.989..0.999] | 0.991 |
| Vulkan whole, `--spec off` | 4 | 163.96 | 164.00 | 0.998 [0.997..1.003] | 0.994 |
| Vulkan whole, `--spec auto` | 1 | 58.20 | 94.69 | 1.628 [1.604..1.632] | 1.011 |
| Vulkan whole, `--spec auto` | 4 | 162.00 | 151.94 | 0.878 [0.854..1.107] | 0.854 |

The A10G's CUDA c1 runs tighter than thor's: every round is 0.996, 0.4 % slower, while the A/A
reads 1.000. On thor the profile puts that residual in attn_kernel (+9 us of an 8113 us step)
and kv_store (+3 to 7 us), which on thor stays inside the A/A. The Vulkan attention kernels cost nothing measurable with drafting
off. With drafting on (the server's default on a GPU), the paged Vulkan part drafts more
(proposed / accepted per run: master about 430 / 310, branch 500 to 700 / 340 to 430), and c1
runs at 1.63x master; both arms' c4 with drafting on swings by about 15 % between rounds, the A/A
included. Why the paged part drafts more is not yet explained: the two servers' logs differ only
in the `KV in blocks` line, and with one greedy request both give the same text at the same speed.

A Vulkan variant that staged each tile's block bases in shared memory (5621cdbf0) ran the same
as the branch within the A/A, and was dropped.

## The largest context a whole-GPU server starts (thor)

Each rung starts a server and sends one request; "refused" is the server's own refusal.

| model | --parallel x --ctx-size | master | branch (blocks) |
|---|---|---|---|
| Qwen3-30B-A3B Q4_K_M | 16 x 3072 | starts | starts (3072) |
| | 16 x 3328 | starts | starts (3328) |
| | 16 x 4096 | refused: holds 3328 a request | starts (3463 = 55408 positions) |
| | 16 x 8192 | refused | starts (3460) |
| | 16 x 16384 | refused | starts (3455) |
| | 4 x 32768 | refused: holds 13824 a request | starts (3444) |
| | 1 x 40960 | starts | starts (2560) |
| Gemma 4 31B Q4_K_M | 4 x 1280 | starts | starts (320) |
| | 4 x 2048 | refused: holds 1280 a request | starts (344) |
| | 4 x 4096 | refused | starts (343) |
| | 1 x 8192 | refused: holds 5376 | refused: holds 5376 |

A paged part needs room for one whole context and the floor of the rest, not for every slot's
whole context: requests then grow into free blocks and wait or are preempted when the blocks run
out. One request still needs its whole context, so 1 x 8192 of Gemma 4 31B is refused by both.

## Not measured

The floki 7B split under the planner's rule (floki's GPU has been down since 2026-12-22
05:22Z), and the Qwen3-30B MoE split on floki. The forced split on the A10G stands in for the
first.
