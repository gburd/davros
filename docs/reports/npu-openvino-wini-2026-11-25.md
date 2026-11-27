# Prompts on the Intel NPU: davros-openvino on a Core Ultra 7 258V, 2026-11-25

`--device openvino` (branch `wip/w5-ov`) sends each request's prompt to the NPU in chunks of up
to 256 tokens while the CPU decodes. This report compares it with the CPU path on the same
binary and host: prompt (prefill) time, serving throughput and time to first token, and whether
the greedy text stays the same. The design and the profile that made the NPU chunk 9x faster are
in [`docs/design/npu-openvino.md`](../design/npu-openvino.md). The raw data and the two client
scripts are in [`benchmark_results/npu_openvino_2026-11-25/`](../../benchmark_results/npu_openvino_2026-11-25/).

**Corrected 2026-11-27.** The first version of this report compared the NPU against a throttled
CPU. Windows ran every davros server here under power throttling (EcoQoS), which it applies to
a process outside the foreground, and on this CPU that process runs on the efficiency cores at a
low clock. davros now opts out at start-up (`wip/w5-win`), and the prompt-time and serving tables
below are a rerun with that build on the same host: the CPU path is about 5 times faster than
before, so the NPU's lead on a 710-token prompt is 4-7x where the first run said 17-28x, and in
serving 1.8-3.8x where it said 2.3-4.9x. The text columns did not change: every reply is the
same as in the first run. The rerun's data is in
[`rerun-2026-11-27/`](../../benchmark_results/npu_openvino_2026-11-25/rerun-2026-11-27/).

| | |
|---|---|
| Host | wini: Windows 11 Home 10.0.26300, Intel Core Ultra 7 258V (4 P-cores and 4 LP E-cores, no SMT), 31.5 GB, Intel AI Boost NPU (driver 1005540 as OpenVINO reports it), Arc 140V |
| davros | `wip/w5-ov` (the rerun: `wip/w5-win`, master 1ac168f9 plus the power-throttling opt-out), MSVC 2026 Release (`/fp:precise`), CMake `-DDAVROS_OPENVINO_DIR=` OpenVINO 2026.4.1 (`openvino_toolkit_windows_2026.4.1.22982.07f9c262b05_x86_64`, the 2026-11-24 archive) |
| Models | SmolLM2-135M-Instruct and SmolLM2-1.7B-Instruct, Q8_0 (the published GGUFs) and Q4_0 (`davros --quantize --type Q4_0`, from the F16 GGUF and the Hugging Face checkpoint); checksums in `models.sha256` |
| Server | `--server --threads 8 --ctx-size 2048` (the first run: `--threads 4`); `--device openvino` adds the NPU. Greedy (temperature 0) |
| Load | Every measurement held the host's benchmark lock. The rerun: High performance power plan, on AC, no other davros server running, CPU load 6-21% before each run. The first run: another worker's five idle davros servers ran on the host (CPU load 6-28%), and during its serving runs a 1.7B Q4_0 NPU compile ran at idle priority on one thread |

## Threads

The first run used 4 threads because at 8 the CPU path decoded SmolLM2-135M at 4-5 tok/s
against 45-72 at 4, and this report blamed the LP E-cores for it. That was wrong: the slowdown
was Windows power throttling (EcoQoS). With davros opted out, 8 threads are at least as fast
as 4 on this CPU (SmolLM2-135M Q8_0 CLI decode 247-321 tok/s at 8 threads and 272-278 at 4, against
59-61 and 156-175 without the opt-out; SmolLM2-1.7B Q8_0 36-38 and 29-33 against 13.5-14.4
and 17-21). The rerun uses 8 threads; a 4-thread rerun of the SmolLM2-135M Q8_0 prompt table is
in the rerun's files (`pf135t4-*`): its CPU prefill is 11-17% slower than at 8 threads and its
NPU column within 6%.

## Prompt time, one request at a time

Five prompts (5, 70, 210, 410 and 710 tokens), 24 tokens generated each, one after the other on
a fresh server (`srvcmp.py`). Prefill is the server's own `timings.prompt_ms`; decode its
`predicted_per_second`. "word N" is the first word of the reply that differs. A prompt under
32 tokens stays on the CPU and is left out (its text matched everywhere). Three rounds, the
CPU-only and the NPU server alternating which goes first; the table gives the median and the
range of the three.

| model | prompt tokens | prefill CPU | prefill NPU | speed-up | decode CPU / NPU tok/s | same text |
|---|---|---|---|---|---|---|
| SmolLM2-135M Q8_0 | 70 | 43 ms (43-44) | 68 ms (67-92) | 0.6x | 313 / 318 | no (word 5) |
| | 210 | 134 ms (132-134) | 29 ms (29-29) | 4.6x | 297 / 293 | no (word 6) |
| | 410 | 294 ms (291-296) | 99 ms (98-101) | 3.0x | 270 / 258 | no (word 19) |
| | 710 | 588 ms (583-596) | 143 ms (141-143) | 4.1x | 224 / 219 | yes |
| SmolLM2-135M Q4_0 | 70 | 79 ms (78-80) | 70 ms (69-72) | 1.1x | 335 / 346 | no (word 13) |
| | 210 | 238 ms (234-241) | 31 ms (30-32) | 7.7x | 301 / 302 | no (word 8) |
| | 410 | 497 ms (494-513) | 99 ms (99-102) | 5.0x | 267 / 267 | no (word 19) |
| | 710 | 943 ms (927-1177) | 138 ms (138-140) | 6.8x | 230 / 227 | no (word 5) |
| SmolLM2-1.7B Q8_0 | 70 | 524 ms (514-669) | 733 ms (726-742) | 0.7x | 39 / 39 | no (word 22) |
| | 410 | 3 805 ms (3 516-3 824) | 882 ms (879-907) | 4.3x | 33 / 37 | yes |
| | 710 | 6 816 ms (6 637-6 878) | 1 124 ms (1 115-1 134) | 6.1x | 32 / 34 | yes |

The first run's figures, against the throttled CPU at 4 threads, for comparison: a 710-token
prompt took 3 369 ms on the CPU and 197 ms on the NPU (SmolLM2-135M Q8_0, 17x), 4 541 and
166 ms (135M Q4_0, 27x) and 33 577 and 1 196 ms (1.7B Q8_0, 28x), and the CPU decoded at 52-71
tok/s (135M) and 8-9 (1.7B). The NPU column barely moved; the CPU column is what was wrong.

At 70 tokens the CPU is now faster than the NPU: a 256-row graph runs 70 real rows, plus the
host's embedding, head and KV copies. On 1.7B, 70 tokens take 524 ms on the CPU and 733 ms on
the NPU. The device's 32-row floor (`min_rows`) lets such prompts through; a higher floor would
keep them on the CPU, which this report does not test.

SmolLM2-1.7B Q4_0 has no rerun: the rerun's build does not load the first run's cached Q4_0
graphs (the 135M Q4_0 ones compiled again, 35-54 s each), and a 1.7B Q4_0 graph takes 23-35
minutes to compile. Its first-run rows, against the throttled CPU at 4 threads: 70 tokens
5 301 ms on the CPU against 739 ms on the NPU, 210 tokens 15 566 against 288, 410 tokens 31 570
against 1 045, 710 tokens 55 261 against 1 296; the text differed on all four (words 1, 1, 6
and 9).

The 210-token 1.7B Q8_0 prompt ended at once on both paths (an empty reply: the model's first
token is end of text there) and is left out. The 1.7B server's NPU holds 4 graphs (past lengths
up to 1024), not 5: since the review fixes the graphs stop where they would take more than half
the free RAM. These prompts need none past 512: every chunk of the five prompts ran on the NPU
(7 chunks, 1 400 rows, none declined) on both models.

The prefill numbers are the NPU's own speed: chunks of 256 rows at 26-31 ms for the 135M
model and about 140 ms for the 1.7B (`ov_prefill`), plus the host's embedding, head and KV
copies. The 70-token prompts gain least because a 256-row graph runs 70 real rows.

## Text

Greedy text after a prompt the NPU ran can differ from the CPU-only server's. Of the 11 Q8_0 and
135M Q4_0 prompts above that reached the NPU, 3 kept the CPU's text and 8 diverged from the 5th
to the 22nd word of the reply; SmolLM2-1.7B Q4_0 kept none of its 4.

Most of that difference is the CPU's, not the NPU's. The server's CPU kernels for Q8_0 and
Q4_0 round each activation to 8 bits (Q8_0 blocks) before the dot product; the graph keeps
activations in floating point and the NPU computes in f16. The review measured the two sources
apart (files in [`text/`](../../benchmark_results/npu_openvino_2026-11-25/text/)):

| comparison, one 256-row SmolLM2-135M Q8_0 chunk, K and V of every layer | worst row cosine |
|---|---|
| NPU (wini) against the CPU with unrounded activations (`tn_q8_0_f32_activations`) | 0.999951 |
| OpenVINO's CPU plugin (arnold) against the same | 1.000000 |
| the server's CPU path (8-bit activations) against the same | 0.972608 |
| NPU against the server's CPU path | 0.972676 |

So the NPU's KV is about 550 times closer to the unrounded CPU than the server's own CPU path
is. With the CPU's Q8_0 projections on unrounded activations in both servers, the five
`srvcmp.py` prompts give the same text on 5 of 5 for SmolLM2-135M Q8_0 (wini NPU and arnold's
CPU plugin; 2 of 5 as shipped) and for Llama-3.2-1B-Instruct Q8_0 (arnold's CPU plugin).
SmolLM2-1.7B Q8_0 stays at 3 of 4 either way, but a different prompt differs (with unrounded
activations the 210-token prompt's first token is end of text on the NPU and a newline on the
CPU), so on the larger model the NPU's f16 decides some near ties too. The NPU plugin refuses an
f32 precision hint ("Supported values: f16, i8"), so that part cannot be removed on this NPU.
Q4_0 has no unrounded-activation kernel on the CPU; the same comparison through `ov_prefill`
gives a hidden-state cosine of 0.9994 there (arnold), so the story is likely the same.

Could the CPU-only server agree with the NPU server more often if its own prompt rows ran on
unrounded activations, decode staying on 8-bit ones? Measured with an experiment build (not in
the branch: `DAVROS_EXP_PREFILL_F32ACT`, steps of prompt rows only), the five `srvcmp.py` prompts,
wini under the lock (`text/f1b*.json`):

| CPU-only server's text equal to the NPU server's, of the prompts that reach the NPU | 8-bit prefill (as shipped) | F32-activation prefill |
|---|---|---|
| SmolLM2-135M Q8_0 (70, 210, 410, 710 tokens) | 1 of 4 | 2 of 4 |
| SmolLM2-1.7B Q8_0 (70, 210, 410, 710 tokens) | 3 of 4 | 3 of 4 (a different one) |
| CPU-only prefill time, 710 tokens: 135M / 1.7B | 3.4 s / 35.1 s | 10.2 s / 128.5 s |

One more prompt in eight agrees, at 3-3.7 times the CPU-only server's prompt time; decode speed
is unchanged (it stays on 8-bit activations). Those times were taken under the power
throttling the correction above describes, both columns alike, so the ratio holds and the
seconds do not (the 8-bit 710-token prefill now takes 0.6 s and 6.8 s at 8 threads); the
experiment was not rerun. The 5-token prompt, which never reaches the NPU, changes text on
the 135M under F32 prefill, so the change would also move every CPU-only answer. That is not a
clear gain, so the CPU path keeps its 8-bit prefill and the difference is
documented instead (`--help`, the start-up line, the CHANGELOG).

## Serving

`bench_ov.py` (the stdlib client of the 2026-11-24 Windows run, extended with a prompt-token
count): `--parallel 4`, random-word prompts (no prompt-cache hits), `ignore_eos`, streamed.
Each level ran 8 requests (135M) or 4 (1.7B); rounds alternate the order of the two servers.
Output tok/s is completion tokens over the level's wall time; TTFT and TPOT are medians over
requests. The rerun's servers ran at 8 threads with nothing else on the host (load 3-21%
before each run); the graphs came from the cache.

SmolLM2-135M Q8_0, 400-word prompts (408 tokens), 64 tokens out, 3 rounds:

| | output tok/s, c1 | c4 | TTFT p50, c1 | c4 | TPOT p50, c1 | c4 |
|---|---|---|---|---|---|---|
| CPU | 98.1 (108.0, 94.8, 91.5) | 114.5 (117.4, 113.2, 113.0) | 319-393 ms | 619-735 ms | 4.2-4.8 ms | 24.0-25.0 ms |
| NPU | 175.5 (177.5, 174.3, 174.7) | 280.4 (283.5, 279.9, 277.8) | 81-94 ms | 116-148 ms | 4.2 ms | 11.8-12.4 ms |

1.8x at one request and 2.4x at four. The first run measured 20.0 and 24.1 tok/s on the CPU
(19.2 and 22.8 beside a compile) and 45.6 and 72.1 on the NPU, so 2.3x and 3.0x, against the
throttled CPU at 4 threads.

SmolLM2-1.7B Q8_0, 200-word prompts (208 tokens), 32 tokens out, 3 rounds:

| | output tok/s, c1 | c4 | TTFT p50, c1 | c4 | TPOT p50, c1 | c4 |
|---|---|---|---|---|---|---|
| CPU | 11.4 (12.2, 11.1, 11.0) | 13.1 (13.4, 13.2, 12.8) | 1 774-1 964 ms | 5 266-5 474 ms | 29-30 ms | 136-143 ms |
| NPU | 25.7 (26.1, 25.8, 25.1) | 49.7 (50.8, 50.3, 48.2) | 235-252 ms | 468-489 ms | 28-29 ms | 64-69 ms |

2.3x at one request and 3.8x at four. The first run (2 rounds, beside a compile, the throttled
CPU at 4 threads) measured 2.1 and 2.5 tok/s on the CPU and 6.7 and 12.3 on the NPU.

At four requests the NPU frees the CPU from prompts, so the CPU spends its steps on decode
rows: time per output token falls from 24-25 ms to 12 ms (135M) and from 136-143 to 64-69 ms
(1.7B). At one request the decode speed is the CPU's either way (TPOT 4.2 ms and 28-30 ms);
the gain there is the prompt.

## Prefix cache

Before the fix, the same eight greedy completions (70 to 385 tokens, four at a time,
`--parallel 4`) sent twice to a `--device openvino` server gave a different second answer on
4 of 8, on the NPU and on OpenVINO's CPU plugin (arnold): the second round found the prompts'
blocks cached and ran the rest, under the device's 32-row floor, on the CPU. Now cached KV is
reused only in whole chunks of 256 (the design doc's "The prefix cache"). Files in
[`cache/`](../../benchmark_results/npu_openvino_2026-11-25/cache/) (`f2srv.py`, `ttft.py`).

| SmolLM2-135M Q8_0, `--parallel 4`, ctx 2048 | wini NPU before | wini NPU after | wini CPU only, before / after |
|---|---|---|---|
| repeat: round 2 text equal to round 1 | 4 of 8 | **8 of 8** | 8 of 8 / 8 of 8 |
| repeat: tokens reused in round 2 | 64, 112, ... 384 | 0 (five under 256 tokens), 256 (three) | 64, 112, ... 384 both |
| a 105-token chat, then a 424-token one with the same system prompt: reused | 96 | 0 | 96 / 96 |

The long chat's text after the short one equals the long chat's text on its own in every run.
On arnold's CPU plugin the same rows read: repeat 4 of 8 before, 8 of 8 after; and a server
whose graphs were still compiling (its chunks declined, the CPU ran them) gave the CPU-only
text on 7 of 8 and, once the graphs were ready, the same prompts gave the cold device text on
8 of 8. A CPU-only server reuses exactly what master's does (the same counts on master
`74dcfea0`, the branch before the fix and after it).

The NPU itself repeated its results: in the repeat the five prompts under 256 tokens reuse
nothing and run wholly on the NPU in both rounds, and their text matched on all five. I did not
compare its output bits.

Cost, a three-turn chat (a system prompt, a 230-word story, then two short follow-ups, each turn
the whole history, 32 tokens out), both servers up at once, one request at a time, 3 rounds of 3
conversations each, rounds alternating which server goes first, wini under the benchmark lock.
These times were measured under Windows power throttling (the first run's builds, 4 threads)
and were not rerun with the opt-out:

| turn (prompt tokens) | before: reused, TTFT median (min-max) | after: reused, TTFT median (min-max) |
|---|---|---|
| 1 (337) | 96, 64 ms (53-194) | 0, 89 ms (82-180) |
| 2 (359-388) | 336-368, 144 ms (118-211) | 256, 62 ms (57-86) |
| 3 (385-441) | 352-416, 162 ms (69-196) | 256, 67 ms (56-83) |

Turns 2 and 3 reused less and still started sooner: the rows after the reused part are a
device chunk now (about 130-185 rows on the NPU, under 30 ms), where before the 20-50 rows past
the cached part ran on the throttled CPU beside its decode. The opted-out CPU runs those rows
several times faster, so with the opt-out the "before" column would shrink and turns 2 and 3 may
no longer start sooner; that was not measured. Turn 1 loses the 96 template tokens it reused
before (25 ms). The texts of the two servers agree on 7 of 27 turns:
before the fix a turn's text depended on what the cache held.

## Startup

Since the review fixes the module keeps the compiled graphs in its own cache files and loads
them at normal priority before it compiles anything at idle priority (design doc, "One graph per
past length"). The cache below was filled once on wini by a server of the fixed build
(`DAVROS_OV_COMPILE_THREADS=6`, idle priority, not a measurement); the warm starts ran under the
benchmark lock, ctx 2048, four threads, `--parallel 4` (the first run's build, measured under
Windows power throttling). Files in
[`cache/`](../../benchmark_results/npu_openvino_2026-11-25/cache/) (`warm17.json`,
`warm135.json`).

The compiler runs on the CPU, so the throttling slowed the first compiles. A cold compile with
the opt-out (the rerun's build, a fresh cache, the default single compiler thread, the benchmark
lock, load 73% falling to 9%) took 87.9, 27.1, 28.5, 29.7 and 44.7 s for SmolLM2-135M Q8_0's
five graphs, and its texts equal the rerun's on all five `srvcmp.py` prompts
([`rerun-2026-11-27/cold135-compile.txt`](../../benchmark_results/npu_openvino_2026-11-25/rerun-2026-11-27/cold135-compile.txt)).
The 1.7B compile was not rerun. In the rerun the warm graphs were ready 2.5-3.1 s after start on
SmolLM2-135M Q8_0 (five graphs) and 9.0-11.1 s on SmolLM2-1.7B Q8_0 (four graphs, 2.0-2.5 s
each; the fifth would take more than half the free RAM), `graphs_s` in `pf135-npu-r*.json` and
`pf17-npu-r*.json`.

The first run's figures, measured under Windows power throttling:

| | first compile, a graph | warm start: all five graphs ready | before the fix, warm |
|---|---|---|---|
| SmolLM2-135M Q8_0 | 90-152 s | 2.6 s (0.2-0.7 s a graph) | 33-47 s a graph, 213 s in all |
| SmolLM2-1.7B Q8_0 | 1 010-1 497 s | 17.4 s and 22.8 s, two starts (2.7-5.6 s a graph) | 106-261 s a graph, 805 s in all |
| SmolLM2-1.7B Q4_0 (before the fix) | 1 372-2 084 s (idle priority, one thread) | | 61-111 s a graph |

Before the fix the compile thread ran at idle priority for loads as well, and a cached graph that
`ov_prefill` loads in 0.41 s took 106-261 s inside the server; Defender was not the cause. The
warm 1.7B start's text equals the earlier NPU runs' on all five `srvcmp.py` prompts.

The server answers at once; until a chunk's graph is ready its prompt runs on the CPU
(`davros_prefill_device_declined_rows_total`).

Memory on the warm 1.7B start, all graphs ready: working set 7.96 GB, private 4.61 GB; after
the five prompts, working set 18.1 GB, private 4.61 GB. The working set counts the five mapped
cache files (about 3.3 GB each), which OpenVINO's NPU plugin keeps reading after the import: an
experiment that unmapped them after the import lost the device on the first chunk
(`ZE_RESULT_ERROR_DEVICE_LOST`). Those pages are file-backed and the OS can drop them; the
private bytes are what the process owns. The review measured 5.66 GB working set and 2.30 GB
private before the fix, with OpenVINO's own cache.

## What this does not show

- Decode on the NPU, and splitting one step's prompt rows between the NPU and the CPU.
- llama.cpp's OpenVINO backend on the same host: not installed on wini.
- K-quant (Q4_K_M) models on the NPU. On x86 hosts with AVX2 the loader repacks Q4_K for its
  x8 kernel; the graph reads those blocks back to rows and stores every K-quant projection as
  i8 blocks of 32 with an f16 scale. Checked only on arnold with OpenVINO's CPU plugin,
  SmolLM2-1.7B-Instruct Q4_K_M: `ov_prefill` (2 chunks of 256 rows) matches the CPU with the
  graph's own 8-bit weights to a worst row cosine of 1.000000 and the exact Q4_K weights to
  0.992 (row 0; the other rows 0.9998), and a server ran 7 chunks of the five `srvcmp.py`
  prompts on the device; its text differs from the CPU-only server's on all 4 that reached
  the device (files in [`q4k/`](../../benchmark_results/npu_openvino_2026-11-25/q4k/)), as
  the CPU's K-quant kernels round activations to 8 bits.
- Linux: the module was built and run against OpenVINO's CPU plugin on arnold (no Intel NPU
  there); the NPU on Linux is unmeasured.
