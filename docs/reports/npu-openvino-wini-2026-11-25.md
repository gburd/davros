# Prompts on the Intel NPU: davros-openvino on a Core Ultra 7 258V, 2026-11-25

`--device openvino` (branch `wip/w5-ov`) sends each request's prompt to the NPU in chunks of up
to 256 tokens while the CPU decodes. This report compares it with the CPU path on the same
binary and host: prompt (prefill) time, serving throughput and time to first token, and whether
the greedy text stays the same. The design and the profile that made the NPU chunk 9x faster are
in [`docs/design/npu-openvino.md`](../design/npu-openvino.md). The raw data and the two client
scripts are in [`benchmark_results/npu_openvino_2026-11-25/`](../../benchmark_results/npu_openvino_2026-11-25/).

| | |
|---|---|
| Host | wini: Windows 11 Home 10.0.26300, Intel Core Ultra 7 258V (4 P-cores and 4 LP E-cores, no SMT), 31.5 GB, Intel AI Boost NPU (driver 1005540 as OpenVINO reports it), Arc 140V |
| davros | `wip/w5-ov`, MSVC 2026 Release (`/fp:precise`), CMake `-DDAVROS_OPENVINO_DIR=` OpenVINO 2026.4.1 (`openvino_toolkit_windows_2026.4.1.22982.07f9c262b05_x86_64`, the 2026-11-24 archive) |
| Models | SmolLM2-135M-Instruct and SmolLM2-1.7B-Instruct, Q8_0 (the published GGUFs) and Q4_0 (`davros --quantize --type Q4_0`, from the F16 GGUF and the Hugging Face checkpoint); checksums in `models.sha256` |
| Server | `--server --threads 4 --ctx-size 2048`; `--device openvino` adds the NPU. Greedy (temperature 0) |
| Load | Every measurement held the host's benchmark lock. Another worker's five idle davros servers ran on the host (CPU load 6-28% before each run). During the serving runs a 1.7B Q4_0 NPU compile of this branch ran at idle priority on one thread (marked below) |

## Threads

The CPU numbers use 4 threads, not 8. At 8 threads the CPU path decodes SmolLM2-135M at 4-5
tok/s; at 4 it decodes at 45-72 tok/s. With 8 threads the thread pool puts workers on the LP
E-cores and every step waits for them. That is a davros CPU finding, not an NPU one, and every
number below is at 4 threads.

## Prompt time, one request at a time

Five prompts (5, 70, 210, 410 and 710 tokens), 24 tokens generated each, one after the other on
a fresh server (`srvcmp.py`). Prefill is the server's own `timings.prompt_ms`; decode its
`predicted_per_second`. "word N" is the first word of the reply that differs. A prompt under
32 tokens stays on the CPU and is left out (its text matched everywhere).

| model | prompt tokens | prefill CPU | prefill NPU | speed-up | decode CPU / NPU tok/s | same text |
|---|---|---|---|---|---|---|
| SmolLM2-135M Q8_0 | 70 | 320 ms | 70 ms | 4.6x | 66.2 / 71.7 | no (word 5) |
| | 210 | 860 ms | 34 ms | 25x | 71.2 / 77.8 | no (word 7) |
| | 410 | 1 807 ms | 123 ms | 15x | 59.1 / 61.1 | no (word 19) |
| | 710 | 3 369 ms | 197 ms | 17x | 53.9 / 56.8 | yes |
| SmolLM2-135M Q4_0 | 70 | 407 ms | 90 ms | 4.5x | 86.4 / 69.7 | no (word 13) |
| | 210 | 1 222 ms | 30 ms | 41x | 59.8 / 76.9 | no (word 8) |
| | 410 | 2 534 ms | 113 ms | 22x | 64.9 / 67.9 | no (word 19) |
| | 710 | 4 541 ms | 166 ms | 27x | 51.9 / 46.5 | no (word 5) |
| SmolLM2-1.7B Q8_0 | 70 | 3 247 ms | 815 ms | 4.0x | 8.8 / 8.3 | no (word 22) |
| | 410 | 19 011 ms | 947 ms | 20x | 8.4 / 7.3 | yes |
| | 710 | 33 577 ms | 1 196 ms | 28x | 7.9 / 7.2 | yes |

| SmolLM2-1.7B Q4_0 | 70 | 5 301 ms | 739 ms | 7.2x | 10.8 / 9.9 | no (word 1) |
| | 210 | 15 566 ms | 288 ms | 54x | 10.1 / 9.3 | no (word 1) |
| | 410 | 31 570 ms | 1 045 ms | 30x | 8.9 / 9.3 | no (word 6) |
| | 710 | 55 261 ms | 1 296 ms | 43x | 9.1 / 7.7 | no (word 9) |

The 210-token 1.7B Q8_0 prompt ended at once on both paths (an empty reply: the model's first
token is end of text there) and is left out. The 1.7B Q4_0 rows were taken last, after its
graphs had compiled (23-35 minutes each at idle priority).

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
is unchanged (it stays on 8-bit activations). The 5-token prompt, which never reaches the NPU,
changes text on the 135M under F32 prefill, so the change would also move every CPU-only answer.
That is not a clear gain, so the CPU path keeps its 8-bit prefill and the difference is
documented instead (`--help`, the start-up line, the CHANGELOG).

## Serving

`bench_ov.py` (the stdlib client of the 2026-11-24 Windows run, extended with a prompt-token
count): `--parallel 4`, random-word prompts (no prompt-cache hits), `ignore_eos`, streamed.
Each level ran 8 requests (135M) or 4 (1.7B); rounds alternate the order of the two servers.
Output tok/s is completion tokens over the level's wall time; TTFT and TPOT are medians over
requests.

SmolLM2-135M Q8_0, 400-word prompts (408 tokens), 64 tokens out, 3 rounds:

| | output tok/s, c1 | c4 | TTFT p50, c1 | c4 | TPOT p50, c1 | c4 |
|---|---|---|---|---|---|---|
| CPU | 19.2 (18.8, 19.2, 19.4) | 22.8 (22.6, 22.9, 22.8) | 2 067 ms | 3 548 ms | 20.0 ms | 116-124 ms |
| NPU | 49.1 (46.7, 47.3, 53.2) | 77.7 (74.8, 70.8, 87.5) | 94 ms | 143 ms | 17.1-20.1 ms | 43-54 ms |
| CPU, rerun with no compile running | 20.0 (20.1, 19.7, 20.3) | 24.1 (23.8, 24.4, 24.0) | 1 902 ms | 3 057 ms | | 115-122 ms |
| NPU, rerun with no compile running | 45.6 (44.5, 45.4, 46.9) | 72.1 (71.7, 70.6, 74.1) | 93 ms | 157 ms | | 51-54 ms |

The rerun (the review's, the same arguments, graphs from the cache) is the steadier pair: 2.3x
at one request and 3.0x at four. The first pair ran beside a 1.7B Q4_0 compile; its NPU rounds
spread more (70.8-87.5 tok/s at four requests), and the 7% gap between the two NPU rows is not
explained by one rerun.

SmolLM2-1.7B Q8_0, 200-word prompts (208 tokens), 32 tokens out, 2 rounds (3 do not fit the 20
minute measurement window at this model's CPU prompt speed):

| | output tok/s, c1 | c4 | TTFT p50, c1 | c4 | TPOT p50, c1 | c4 |
|---|---|---|---|---|---|---|
| CPU | 2.1 (2.0, 2.2) | 2.5 (2.4, 2.6) | 10 451 ms | 28 772 ms | 141-152 ms | 696-744 ms |
| NPU | 6.7 (6.6, 6.8) | 12.3 (12.3, 12.2) | 267 ms | 617 ms | 133-138 ms | 302-309 ms |

Both serving runs had the 1.7B Q4_0 NPU compile running at idle priority on one thread. It
costs the CPU path some speed in both columns; the CPU rows above may be a few percent low.

At four requests the NPU frees the CPU from prompts, so the CPU spends its steps on decode
rows: time per output token falls from 116-124 ms to 43-54 ms (135M) and from 696-744 to
302-309 ms (1.7B). At one request the decode speed is the CPU's either way (TPOT 20 ms and
about 140 ms); the gain there is the prompt.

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
conversations each, rounds alternating which server goes first, wini under the benchmark lock:

| turn (prompt tokens) | before: reused, TTFT median (min-max) | after: reused, TTFT median (min-max) |
|---|---|---|
| 1 (337) | 96, 64 ms (53-194) | 0, 89 ms (82-180) |
| 2 (359-388) | 336-368, 144 ms (118-211) | 256, 62 ms (57-86) |
| 3 (385-441) | 352-416, 162 ms (69-196) | 256, 67 ms (56-83) |

Turns 2 and 3 reuse less and still start sooner: the rows after the reused part are a device
chunk now (about 130-185 rows on the NPU, under 30 ms), where before the 20-50 rows past the
cached part ran on the CPU, which takes longer for them beside its decode. Turn 1 loses the 96
template tokens it reused before (25 ms). The texts of the two servers agree on 7 of 27 turns:
before the fix a turn's text depended on what the cache held.

## Startup

Since the review fixes the module keeps the compiled graphs in its own cache files and loads
them at normal priority before it compiles anything at idle priority (design doc, "One graph per
past length"). The cache below was filled once on wini by a server of the fixed build
(`DAVROS_OV_COMPILE_THREADS=6`, idle priority, not a measurement); the warm starts ran under the
benchmark lock, ctx 2048, four threads, `--parallel 4`. Files in
[`cache/`](../../benchmark_results/npu_openvino_2026-11-25/cache/) (`warm17.json`,
`warm135.json`, `fill17.log`, `fill135.log`).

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
