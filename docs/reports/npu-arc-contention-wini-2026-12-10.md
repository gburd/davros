# The NPU and the Arc at once on a Core Ultra 7 258V, 2026-12-10

Row 5-19 asks whether one host serves more tokens when its NPU runs prompts while its integrated
GPU decodes. On Lunar Lake the two share one package and one memory system, so before building
that mix we measured how much each slows the other. This report holds those numbers: they bound
what "every device at once" can give on this class of host.

| | |
|---|---|
| Host | wini: Windows 11 Home, Intel Core Ultra 7 258V (4 P-cores, 4 LP E-cores), 31.5 GB LPDDR5X on package, Intel Arc 140V (Vulkan), Intel AI Boost NPU (OpenVINO 2026.4.1) |
| davros | master 626a2f678 (row 5-48) for the contention runs, `wip/w9-npu-mix519` 8cf007e2c for the mix; MSVC Release, the OpenVINO and Vulkan modules |
| Models | SmolLM2-1.7B-Instruct and SmolLM2-135M-Instruct, Q8_0 |
| Load | every run under the host's benchmark lock, nothing else of ours running |

## Each device alone

Served with `--parallel 16 --ctx-size 512 --parallel-batch 256`, greedy, 32 tokens out, prompts
of 16 to 400 tokens (the 5-48 mix), 2 rounds. Throughput and TTFT p50 at 1, 4 and 16 concurrent
requests:

| SmolLM2-1.7B | c1 | c4 | c16 |
|---|---|---|---|
| Arc alone (`--device vulkan`), tok/s | 49 | 93-96 | 142-160 |
| NPU prompts, CPU decode (`--device openvino`), tok/s | 27-28 | 41-45 | 58-65 |
| CPU alone, tok/s | 13 | 15 | 16 |
| Arc TTFT p50, ms | 128-144 | 199-210 | 857-1081 |
| NPU + CPU TTFT p50, ms | 256-273 | 468-470 | 1469-1628 |

| SmolLM2-135M | c1 | c4 | c16 |
|---|---|---|---|
| Arc alone, tok/s | 254-273 | 493-553 | 875-898 |
| NPU + CPU, tok/s | 194-195 | 320-323 | 491-494 |
| CPU alone, tok/s | 110-118 | 163 | 174-176 |

The Arc is the best single device on both models at every level. Its prompt costs about 30 ms
plus 0.75 ms a token for the 1.7B model at one request (from the per-length TTFTs: 83 ms at 16
tokens, 177 ms at 200, 312 ms at 400), so a 256-token chunk is about 220 ms. The NPU runs a
256-row chunk of the same model in 157-172 ms, whatever its rows (a fixed-shape graph). The NPU
is the faster prompt device only for chunks of more than about 170 tokens, and only when the Arc
has nothing else to do.

## Both at once

Two servers of one build at once on the same host (`probe519.py`): one on the Arc (`--device
vulkan --placement single`), one on the NPU (`--device openvino`), both `--threads 4`. Three
phases, rotated each round, 6 rounds per model:

- D: decode on the Arc alone, 16 streams of 16-token prompts and 96 tokens out (TPOT p50);
- P: prompts on the NPU alone, 4 streams of 300-token prompts and 1 token out, for 12 s;
- DP: both at once.

| SmolLM2-1.7B | alone | with the other running | change |
|---|---|---|---|
| Arc decode TPOT p50, ms | 51.0-52.7 (median 51.3) | 60.6-77.0 (median 64.2) | +18 to +46% per round |
| NPU chunk, ms | 156-172 (median 157) | 176-193 (median 184) | +5 to +23% per round |
| NPU prompt rows/s | 834-895 | 725-792 | -11 to -19% |

| SmolLM2-135M | alone | with the other running | change |
|---|---|---|---|
| Arc decode TPOT p50, ms | 10.5-13.6 (median 11.3) | 12.8-13.0 (median 12.9) | -6 to +24% per round |
| NPU chunk, ms | 18.3-18.6 | 19.1-19.3 | +4% |

With the NPU running prompts, the Arc decodes the 1.7B model 18-46% slower, and the NPU's chunks
take 5-23% longer. The two devices share the package's memory bandwidth and power budget, so
neither runs at its solo speed while the other is busy. The larger the model (the more bytes
each step streams), the larger the loss: 135M's steps barely touch the shared bandwidth.

## What it bounds

A mix gains only where moving a prompt off the Arc saves more Arc time than the slowdown costs.
For SmolLM2-1.7B at 16 requests the Arc spends about half its time on prompts (4.9 requests a
second x 102 ms of prompt and 102 ms of decode). Moved to the NPU at 1.2x slower decode, that
gives at most about 6.1 requests a second, +25% tok/s, and only while the NPU keeps up (about 5
chunks a second). At one request the mix cannot gain: the Arc finishes the prompt before the NPU
would. On this class of host, then, "every device at once" means at most a quarter more
throughput under heavy load, and nothing at light load.

## The mix, measured

The mix itself was built (branch `wip/w9-npu-mix519`): with `--device vulkan,openvino`, a request
admitted while the Arc has other work runs its whole prompt but the last token on the NPU,
chunk by chunk, and each chunk's K and V go into the Arc's KV with the backend's `kv_write`; the
Arc decodes every request. Against the Arc alone, same build, same server flags as above, 6
rounds in rotated order with an A/A pair (two Arc-alone servers) in the same rounds:

| SmolLM2-1.7B, tok/s (median) | c1 | c4 | c16 |
|---|---|---|---|
| A/A, per round | 0.81-1.03 | 0.82-1.04 | 0.94-1.13 |
| Arc alone | 55.6 | 106.5 | 135.3 |
| NPU takes prompts of 64+ tokens while the Arc has 1+ other request | 54.6 (no prompt went to the NPU) | 90.5 (0.68-0.90) | 120.5 (0.78-0.93) |
| NPU takes prompts of 200+ tokens while the Arc has 4+ | | 104.4 (none went to the NPU) | 137.8 (0.94-1.06) |
| TTFT p50 / p99, ms: Arc alone, then the first mix | 143 / 326, 153 / 329 | 243 / 473, 366 / 2231 | 491 / 2910, 962 / 3036 |

SmolLM2-135M: 945.8 against 929.0 tok/s at 16 requests (1.01-1.02 per round), 591 against 640
at 4. The mix stays at or below the Arc alone at every level, as the contention predicts, so
davros refuses a GPU and `openvino` in one `--device` list.

## Which hosts this covers

One host: a Core Ultra 7 258V (Lunar Lake), whose Arc 140V and NPU sit in one package on one
pool of LPDDR5X. Other Lunar Lake parts share that layout and should behave alike. A host whose
GPU has memory of its own (a discrete GPU beside an NPU) does not share the bandwidth this way;
it was not measured, and the ceiling model above is the bar a mix there would have to clear.
