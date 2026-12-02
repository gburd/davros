# The MoE split on floki: routed experts on the CPU beside an RTX 3070 Ti (2026-11-30)

What this measures: davros serving Qwen3-30B-A3B Q4_K_M (18.6 GB, 48 layers, 128 experts, top 8)
on a laptop with an 8 GB GPU, the model's attention on the GPU and its routed experts on the CPU
(`--cpu-moe`, `--n-cpu-moe N`, and `--placement auto`), against the same binary on the CPU alone
and against llama.cpp's Vulkan build with its own `--n-cpu-moe` on the same host. Design:
[docs/design/moe-split.md](../design/moe-split.md). Branch wip/w7-place.

## Setup

- floki: i7-12800H (6 P-cores with 2 threads each, 8 E-cores, 20 threads), 62 GB, RTX 3070 Ti
  Laptop 8 GB (NVIDIA 595.112.07, Vulkan device 1 and CUDA), NixOS.
- davros at 7ff94744 (gcc, `-march=native`, VULKAN=1 CUDA=1 sm_75/86/89), 12 threads. Private
  calibration cache (`HOME=/scratch/davros/w7-place/home`, calibrated before the first measured
  run; no measured run printed a calibration line).
- llama.cpp 7d7f028 (build 12211), Vulkan build, `-ngl 99 -dev Vulkan1 --n-cpu-moe N` or
  `--cpu-moe`, or `-ngl 0 -dev none` for its CPU row; 12 threads.
- Serving: `tools/bench_serve.py` (vLLM's request functions), both servers pinned to CPUs 0-11
  (the P-cores' 12 threads), `--parallel 16`, 1024 positions per slot, 16 requests per level of
  256 prompt words and 64 output tokens (`ignore_eos`), fresh prompts per level and round.
- Every run under floki's benchmark lock (`benchlock.sh floki`, held from werk). Load during
  the rounds was 4 to 12, which is each server's own 12 threads plus the client; no other job
  ran on floki inside the holds.
- Two rounds per server, the second in reverse order (llama.cpp first). Tables show the mean
  of the two rounds, with both values where they spread.

## Final figures (2026-12-01)

The split as merged: prompt steps stream the host layers' experts to the GPU over a transfer
queue from 256 rows (measured at start), auto sizes the split by the part's own bytes (37 of 48
layers' experts on the CPU at 16 slots, the full 1024 positions a slot), steps of 512 rows, and
the CPU's MoE layers no longer hint WILLNEED on a resident model. Same host, model, client and
pinning as the setup above, with these differences: davros at the branch head (wip/w7-place
rebased on master 5a91385a has the same split code), `--spec off` (no prompt-lookup drafts, so
TPOT is the model's), 64 output tokens, fresh random prompts per level and round (bench_serve
`--seed` 7 x round). Each round runs davros auto, auto with `--parallel-batch 1024` and
llama.cpp in one hold, in turn, reversed every other round; the CPU-alone servers in a hold of
their own. Eight split rounds (five on 2026-12-01 morning, three that evening), six CPU rounds.

Output tok/s at 1, 4 and 16 concurrent requests, mean and standard deviation over the rounds;
TTFT p50 and TPOT p99 in ms:

| server | c1 | c4 | c16 | TTFT c1 / c16 | TPOT p99 c1 / c16 | ITL p99 c16 |
|---|---|---|---|---|---|---|
| davros auto (MoE split, 512-row steps) | 14.0 ± 0.7 | 23.1 ± 1.7 | 35.1 ± 3.2 | 1314 / 8168 | 54 / 408 | 1944 |
| davros auto, `--parallel-batch 1024` | 13.9 ± 0.8 | 26.1 ± 1.7 | 36.0 ± 1.5 | 1320 / 7917 | 56 / 386 | 3176 |
| llama.cpp Vulkan `--n-cpu-moe 36` | 17.8 ± 2.0 | 27.4 ± 3.7 | 30.3 ± 3.7 | 1613 / 15063 | 36 / 426 | 1364 |
| davros CPU alone | 7.6 ± 1.1 | 9.1 ± 1.4 | 10.0 ± 1.6 | 5198 / 48015 | 62 / 1437 | 3237 |
| llama.cpp CPU alone | 7.2 ± 0.8 | 9.2 ± 1.6 | 10.9 ± 1.2 | 5132 / 68098 | 82 / 1010 | 3592 |

Paired by round against llama.cpp's best split, davros auto serves 1.17x at c16 (more in 7 of 8
rounds; TTFT half of llama.cpp's), 0.86x at c4 and 0.80x at c1. With 1024-row steps: 1.20x at c16
(8 of 8), 0.96x at c4, 0.79x at c1, at the cost of an inter-token p99 at c16 of 3.2 s against
1.9 s, because the decode rows that share a 1024-row prompt step wait for it. The c1 gap is
decode: TPOT 52 ms against 32. davros's GPU segments and its host experts still run in turn
(the two-group overlap is not built), and llama.cpp at 36 keeps 12 layers' experts on the GPU
to davros's 11.

Both engines' CPU-alone servers are within each other's spread. Four of the six CPU rounds ran
slower for both (c1 6.0 to 6.8 tok/s against 8.2 to 8.5) at a load of 10 to 13; I did not find
the cause (the client is not pinned and shares the P-cores at c16; the governor is powersave
with balance_performance).

## Throughput (2026-11-30, before streaming, the fit and the hint fix)

Output tok/s at 1, 4 and 16 concurrent requests (TPOT and TTFT p50 in ms):

| server | c1 | c4 | c16 | TPOT c1 | TTFT c1 |
|---|---|---|---|---|---|
| davros all-CPU | 7.9 (7.3/8.5) | 9.6 | 10.8 | 48 | 4293 |
| davros Vulkan `--cpu-moe` | 9.0 (10.0/8.0) | 10.7 | 13.2 (14.6/11.7) | 51 | 3451 |
| davros Vulkan `--n-cpu-moe 42` | 9.4 | 11.8 | 14.2 | 51 | 3234 |
| davros CUDA `--cpu-moe` | 9.4 | 12.2 | 15.1 (13.5/16.7) | 49 | 3747 |
| llama.cpp CPU | 7.2 (7.8/6.6) | 9.1 | 10.8 | 62 | 4152 |
| llama.cpp Vulkan `--cpu-moe` | 11.3 (14.3/8.3) | 17.1 | 22.3 | 72 (39/104) | 2024 |
| llama.cpp Vulkan `--n-cpu-moe 40` | 16.7 | 22.7 | 26.5 | 30 | 1667 |
| llama.cpp Vulkan `--n-cpu-moe 36` | 16.1 (19.7/12.5) | 26.8 | 32.3 | 35 | 1563 |

The split beats the CPU alone by 14-19% at c1 and 22-40% at c16, the CUDA module most at c16.
llama.cpp with its best split (`--n-cpu-moe 36`, the fewest layers' experts on the CPU that its
Vulkan build fits at 16 slots) serves 1.8-2.2x davros's best split. Both engines' CPU rows are
within each other's noise. llama.cpp's `--cpu-moe` second round was slow at every level (TPOT
104 against 39 ms, 2.1 cores busy against its usual 3.5). I did not find out why, so its mean
carries that round.

Which N fits: davros refuses `--n-cpu-moe` 24, 28 and 32 at start with the message that the
model less those experts and the KV of 16 requests needs more than the 6.86 GB free. 36 serves
with the context cut to 512 per request, and 38 and up with 1024. llama.cpp at `-ngl 99` fails
to allocate on the device at 20 to 32 (`ErrorOutOfDeviceMemory` at load) and serves from 36.

## Where davros's decode time goes

One request, 100 greedy tokens, `--cpu-moe` on Vulkan: 5.3 s, 53 ms a token. 48 layers a token
means 48 GPU segments (one layer's attention each) and 48 host FFN runs. Measured per segment
(a timing build, not committed):

| part | per token |
|---|---|
| GPU segments, submit to fence | about 19 ms (0.4 ms each; the GPU's own busy time 16 ms) |
| host experts (router, 8 of 128 experts, residual) | about 34 ms (0.71 ms a layer) |
| recording, copies | under 1 ms |

The two never overlap: the GPU idles while the host runs a layer's experts, and the host waits
while the GPU runs the next layer's attention. The all-CPU decode is 48 ms a token, of which I
estimate about 10 ms for attention (0.52 GB of weights a token since the loader fix below, plus
the KV). So the split trades about 10 ms of CPU attention for 19 ms of GPU segments. A layer's
attention at one row takes the GPU 0.34 ms, about 14 times what its 11 MB of weights need at
the RTX's bandwidth. That is per-dispatch cost (about 20 dispatches and barriers a layer), and
the whole-model path pays it too: SmolLM2-1.7B runs its 24 layers in 7.2 ms a token on the
same GPU. llama.cpp's `--cpu-moe`, with the same experts on the CPU, decoded at 39 ms a token
in its good round.

Two changes would close most of the gap, and neither is built:

- the two-group overlap from the design (one group's experts on the CPU while the other
  group's attention runs on the GPU), which hides the shorter of the two at c2 and up;
- a cheaper GPU layer at small row counts (fewer dispatches: fused norm, QKV, QK-norm and
  RoPE), which pays on the whole-model GPU path as well.

`--n-cpu-moe 42` puts 6 layers' experts on the GPU: 6 fewer segments a token, and it helps at
c4 and c16 more than at c1.

### The host experts' extra time was a read-in hint (2026-12-01)

The 0.71 ms a layer of host experts above was 1.3 times what the same experts take on the CPU
alone, and the CPU alone was not slower than llama.cpp: one-row decode, 12 threads on CPUs
0-11, davros 23.2 and 22.8 tok/s against `llama-bench` tg128 21.9 and 22.0. With
`TN_STEP_TIMING`, one request of 128 tokens, the CPU alone spent 440 us a layer in "MoE routed
experts" and the split 576 us. Keeping the pool's workers polling through the GPU segments
(they parked about once a layer) took their sleeps from 8900 to 30 and left the 576 us as it
was, as did 11 threads instead of 12. The time was kernel time on the dispatching thread: each
MoE layer called `posix_madvise(WILLNEED)` on the 24 matrices of the 8 picked experts, 120 to
150 us a layer on a model that `MAP_POPULATE` had already read in whole. The CPU's one-row
path made the same calls outside every timed step, so only the split's rows path showed them.

The fix (`mapped_file_willneed`) asks only while a mapping might page from disk. Six
interleaved rounds, one request of 128 tokens, TPOT in ms, under floki's lock, this branch
before and after the fix on the same base:

| run | before | after |
|---|---|---|
| CPU alone | 44.55 ± 1.08 | 37.15 ± 0.43 |
| `--cpu-moe` on the RTX (Vulkan) | 45.84 ± 0.36 | 35.97 ± 1.84 |
| CPU alone, c7i.8xlarge (Xeon 8488C, 16 threads, on master) | 24.38 ± 0.15 | 21.38 ± 0.21 |

The split now decodes faster than the CPU alone, by the attention the GPU takes. Each pair
gave the same 128 tokens.

The hint still pays where the model does not stay in memory, so it stays on there. Hints go
off only when every mapping was read in whole at open and fits in 90% of the memory the process
may take. With the model in a 12 GiB `MemoryMax` cgroup (cold page cache, CPU alone, 64 tokens,
two rounds) decode runs at 11.8 and 12.0 tok/s with the hint at every layer (the old code), 9.8
and 11.9 with the new rule (which keeps the hint there), and 3.1 and 2.1 with no hint; two more
rounds on the merged rule that evening gave 12.3 and 8.8 for the old code, 11.9 and 13.0 for the
new rule, and 1.8 and 1.8 with no hint. A server
whose model is evicted after load (its cgroup's `MemoryMax` lowered from 40 to 12 GiB between
requests) sees the major page faults at its next forward passes, turns the hints back on after
the second pass in a row of 64 or more faults, and logs it once. TPOT in ms over the two requests
after the eviction, two interleaved rounds, each waiting for the cap's reclaim to finish before
the next request:

| build | before the cap | first request after | second request after | major faults |
|---|---|---|---|---|
| hint at every layer (the old code) | 44.6, 44.8 | 283.8, 90.0 | 346.7, 81.0 | 216k, 6.4k |
| hints off while resident, back on after two faulting passes | 37.9, 37.5 | 70.8, 72.7 | 59.6, 60.7 | 37.7k, 36.2k |
| no hint | 41.9, 37.5 | 412.4, 277.5 | 364.4, 447.6 | 665k, 643k |

The new rule's first request pays for the two passes it runs without the hint. The old code's
first round paged as if it had no hint (216k faults); I did not find out why. An earlier single
run that did not wait for the reclaim gave the same picture (old 64.7 and 57.0, new 74.5 and
61.6, none 279 and 378).

### NVIDIA's fence wait

Before 7ff94744 the split decoded at 2.3 tok/s. `vkWaitForFences` on the 595 driver took about
10 ms to return for a 0.3 ms segment (4800 segments: 49.0 s waiting, 6.6 s of GPU time). The
split now polls the fence (`vk_submit_wait_spin`) for up to 20 ms before it blocks, as long as
a prompt segment takes. Over a 1521-token prompt plus 64 tokens, the device thread used
16.3 s of CPU with polling and 17.2 s without (the pool's own poll between dispatches dominates
both), and the request took 19.1 s instead of 34.8 s. The plain Vulkan path does not call it:
SmolLM2-1.7B Q8_0 whole on the RTX, two interleaved rounds, c1 119.7 against 119.9 tok/s, c16
503 against 510.

## The loader fix the baseline includes

The Qwen3-MoE loader expanded every quantized attention projection to F32 at load: 3.62 GB
instead of 0.52 GB for Qwen3-30B-A3B Q4_K_M. That was 3.6 GB read per decode token on the CPU,
and 3.1 GB more on a GPU part than the auto split sized for. Interleaved CLI decode A/B on floki
(128 tokens, 8 threads on CPUs 0-11, 6 rounds each, private HOME): 9.67 ± 1.05 tok/s before,
20.42 ± 2.64 after (2.11x). wikitext-2 test PPL, 16 chunks of 512: 10.3639 ± 0.500 before,
10.3371 ± 0.498 after. Every all-CPU number in this report is after the fix.

## Correctness: greedy text against the CPU

Fixed set of 24 prompts (`/scratch/davros/w7-place/agree.py`), one request at a time, 32 greedy
tokens, the all-CPU server as reference:

| run | same 32 tokens | first divergence (prompt@token) |
|---|---|---|
| `--cpu-moe`, Vulkan default kernels | 6 of 24 | p0@5 p1@7 p2@3 p3@4 p4@16 p5@2 p6@1 p7@16 p8@0 p9@21 p10@10 p13@1 p14@29 p17@18 p19@0 p21@3 p22@4 p23@1 |
| `--cpu-moe`, the GPU's f32 kernels and F32 KV (`DAVROS_VK_MV_ROWS=100000 DAVROS_VK_IDOT=0 DAVROS_VK_KV=f32`) | 8 of 24 | p0@19 p1@7 p2@3 p3@4 p5@2 p7@16 p8@0 p9@19 p10@22 p11@5 p12@21 p13@1 p14@18 p19@0 p21@18 p22@4 |

The median prompt agrees for 10 tokens. Every divergence is at a pick the model is unsure of:
the chosen token's log-probability is -0.3 to -1.9 on both sides, and the two picks are within
0.2 of each other. The router is not the cause: the host already computes each host layer's
router logits in f32 from the hidden state it receives (`moe_ffn_forward_rows`). The cause is
that the attention arithmetic differs. The CPU runs Q4_K attention on 8-bit activations (Q8_K),
the GPU on f32 activations with F16 tiles for prompt steps of 5 and more rows, and in a model
with 48 routing decisions per token a small difference in a layer's output flips a near-tied
expert pick. The f32 GPU kernels move the first divergence later on 6 prompts, but on others it
stays at the same token. So, as for the CPU and GPU in ROADMAP 3.18, the split is a third set
of numerics, the GPU's attention with the CPU's experts, and its greedy text matches neither
the CPU's nor the GPU alone's on about half the prompts.

The review (2026-12-02) added the GPU-alone column. Same 24 prompts, 32 greedy tokens, one
request at a time, the pair agreeing on all 32 (TinyMixtral-4x248M Q4_K_M, the RTX's Vulkan, and
Qwen3-0.9B-A0.6B Q4_K_M with Vulkan and CUDA on the same host; `agree2.py`, which also gives
the mean absolute difference of the chosen tokens' log-probabilities over each pair's common
prefix):

| pair | TinyMixtral | Qwen3-0.9B-A0.6B (mean \|dlogprob\|) |
|---|---|---|
| split (Vulkan) vs GPU alone (Vulkan) | 13 of 24 | 12 of 24 (0.032) |
| split (Vulkan) vs CPU | 9 of 24 | 10 of 24 (0.041) |
| GPU alone (Vulkan) vs CPU | 12 of 24 | 12 of 24 (0.039) |
| split (CUDA) vs CPU | | 9 of 24 (0.042) |
| split (CUDA) vs split (Vulkan) | | 10 of 24 (0.034) |

The GPU alone differs from the CPU about as often as the split does, so the CPU difference is
the GPU's, not the split's.

The tests compare the split's logits, not its text. `test_backend_split` (Vulkan; TinyMixtral,
which the GPU holds whole) runs a 9-row prefill over two slots and decodes both for 32 steps:
each slot's median row within 2e-2 of the whole model on the GPU and the same 32 greedy tokens,
and every row the host's experts return has the bits of that row's FFN run alone. A streamed
split equals the whole model bit for bit. `test_cu_model` part 14 (CUDA; Qwen3-0.9B-A0.6B, as
CUDA's attention refuses TinyMixtral's head width) counts the split's part and checks its rows
against the CPU: the median within 1e-1. The server test (`tests/e2e_moe_split.sh`) checks the
golden prompt names Paris and, where the GPU runs the whole model, that this one prompt's reply,
chosen without a near tie, equals the GPU alone's.

## Auto

With no flag, a MoE model that the GPU cannot hold whole takes the split, and the experts of
the fewest leading layers needed go to the CPU. Qwen3-30B-A3B on the RTX: `--parallel 4` puts
34 layers' experts on the CPU (7.04 GB on the GPU, 1280 positions per request), `--parallel 16`
puts 37 (6.47 GB, 640 positions). Both serve on the first try. Before the loader fix the
estimate was 3.1 GB short and the upload ran out of device memory.

The estimate uses the file's bytes. It now matches what the GPU holds for Qwen3-MoE, but it
would break again for the next loader that expands a tensor at load. The fix is to size the
part from the backend's own count (w7-tp's `part_fixed_bytes`, made to honour
`DvPartSpec.host_ffn`). That waits for w7-tp to reach master.

## What does not run

- gpt-oss-20b: `--cpu-moe` is refused at start on Vulkan ("YaRN RoPE is not on the GPU path
  yet"). Its attention sinks, output bias and sliding window are not on the Vulkan path either,
  and CUDA refuses them by name.
- Mixtral-8x7B is not on floki (only TinyMixtral), so it was not measured.
- CUDA has no expert kernels: `--n-cpu-moe N` short of every layer is refused there, and so
  CUDA runs `--cpu-moe` only.
