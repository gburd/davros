# Layers over several GPUs: T4 and Radeon HD 7970 serving (2026-11-25)

ROADMAP 5.6, branch `wip/w5-mgpu`. `--device` takes a list of GPUs; the model's layers are placed
over them in list order, each GPU holds the KV of its own layers, a step's rows go from one GPU to
the next as hidden states in host memory, and each GPU has its own device thread. The two-group
layer pipeline (`--placement layers`, or `auto` from the request count the startup probe gives)
keeps two GPUs busy at once; `--placement single` runs the parts one after the other.

## Hosts and method

- **t4**: AWS g4dn.12xlarge, 4x Tesla T4 16 GB (Turing, sm_75, driver 595.112.07), 48 vCPU,
  CUDA 13.0. davros built with `make release CUDA=1 CUDA_ARCH=sm_75`. Load 0.1-0.5 at every start
  (`meta.json`), the host's benchmark lock held.
- **meh**: Xeon E5-2697 v2, two Radeon HD 7970 (Tahiti, GCN 1, 6 GB each, RADV). davros built
  with gcc and `VULKAN=1`; Vulkan tools from `nix shell` (shaderc, vulkan-headers,
  vulkan-loader). Load about 1 (the shared memory service).
- `tools/bench_serve.py`, vLLM's request functions, 32 requests of 512 random-word tokens in and
  128 out (ignore_eos), `--parallel 16 --ctx-size 2048`, davros's defaults otherwise
  (`--spec auto` drafts on a GPU). Output tok/s is the run's total; "util" is from `/metrics`.
- The single-GPU baseline is the best single device: on the t4 any one T4 (all four are the same),
  on meh one Tahiti with `--placement single` (on meh `auto` cannot run: its CPU probe hits
  SIGILL, see below).

## Results

Output tok/s; TTFT p50 / p99 in ms.

**t4, SmolLM2-1.7B Q8_0** (one round each)

| devices | split | c1 tok/s | c1 TTFT | c16 tok/s | c16 TTFT |
|---|---|---|---|---|---|
| cuda:0 | whole | 100.0 | 123 / 136 | 426.6 | 299 / 1924 |
| cuda:0,cuda:1 | 13 / 11 | 103.1 | 97 / 106 | 689.3 | 257 / 971 |
| cuda:0..3 | 6 / 6 / 7 / 5 | 103.4 | 102 / 109 | 783.9 | 223 / 826 |

**t4, Qwen2.5-7B Q8_0** (c16: three rounds interleaved one, two, four)

| devices | split | c1 tok/s | c16 tok/s, rounds 1-3 | c16 TTFT (round 1) |
|---|---|---|---|---|
| cuda:0 | whole | 32.4 | 121.0 / 119.4 / 119.2 | 1442 / 9745 |
| cuda:0,cuda:1 | 15 / 13 | 38.2 | 191.1 / 184.1 / 184.0 | 1116 / 4436 |
| cuda:0..3 | 7 / 8 / 8 / 5 | 36.1 | 266.1 / 261.3 / 262.7 | 713 / 2846 |
| cuda:0,cuda:1, `--placement single` | 16 / 12 | | 140.4 | 1094 / 7373 |

**meh, SmolLM2-1.7B Q8_0** (one round each)

| devices | split | c1 tok/s | c16 tok/s | c16 TTFT |
|---|---|---|---|---|
| vulkan:0 | whole | 26.0 | 42.4 | 2749 / 18108 |
| vulkan:0,vulkan:1 | 13 / 11 | 25.3 | 73.3 | 2615 / 10305 |
| vulkan:0,vulkan:1, `--placement single` | 13 / 11 | | 41.7 | 2781 / 18398 |

## What the numbers show

- **At 16 requests the layer pipeline over two GPUs serves 1.6x (T4, 1.7B and 7B) to 1.7x (HD
  7970) what one GPU serves.** Four T4s reach 1.8x (1.7B) and 2.2x (7B). The gain comes from two
  groups of requests running on different GPUs at the same time: the same split run one part after
  the other (`--placement single`) serves what one GPU serves (meh 41.7 against 42.4), or a bit
  more on the T4 (140 against 119 for the 7B; see the next point).
- **With 7B on the T4 some of the gain is memory, not overlap.** One T4 holds only 2.2 of the 14 GB
  of F16 weight copies the CUDA module wants for cuBLAS (prefill, steps of 8 rows and more); two
  T4s hold 9.4 of them. That is why the serial split beats one T4 (140 against 119 tok/s) and the
  TTFT tail falls.
- **Four GPUs give less than four times.** Two groups mean at most two of the four GPUs work at
  any moment: at c16 with four, the first T4 was busy 44-45% of the time (`gpu part`, which
  reads gpu0 only), and the four together 186-189% (`gpu-busy`, summed), 46-47% each on average;
  with two, 89-96%.
  More groups (one per stage) is the next step to use all four.
- **One request gains nothing** (c1: 100 against 103 tok/s, 32.4 against 38.2): a single sequence
  goes through the GPUs one after the other, and the hand-off between them through host memory
  (about 5 ms of step gap on the T4 at c1) is paid on every token. TTFT at one request is shorter
  with two T4s (123 to 97 ms) because each GPU does half the prompt's layers with more of its
  memory for the F16 copies.
- The startup probe gave balanced splits on identical cards (13/11 for 24 layers: the last device
  also runs the output layer, so it takes fewer layers) and turned the pipeline on from 2 to 8
  requests.

## Correctness

- **One request at a time, greedy text over a device list equals the first device alone**, at the
  defaults (measured split, `--placement auto`, default batch, no environment variables). The
  split changes only which device holds a layer; the kernels are the same on devices of one kind.
  `tests/e2e_multi_gpu.sh` checks it for the golden prompt with an explicit split and with the
  measured one (2026-11-26: 11/11 on two T4s, 12/12 three times on the two HD 7970s).
- **Concurrent requests on Vulkan:** at the defaults, 8 concurrent greedy replies through the
  pipeline over the two HD 7970s equal one card's (`--placement single --parallel 8`), in three
  of three runs.
- **Concurrent requests on CUDA can differ from one GPU.** At the defaults, 1-2 of 8 concurrent
  greedy replies over two T4s differ from one T4's, most often with the pipeline; one T4 alone
  gave the same 8 replies in five of five runs (review, 2026-11-26). CUDA's prompt-run attention
  kernel (`cu_attention_rows`, from 4 rows of one prompt) rounds differently from the one-row
  kernel, and arrival decides how prompts are grouped into runs, so a near tie can flip. Master
  shows the same with one T4 split against the CPU (`--device cuda:0 --gpu-layers 12`, 1 of 8
  replies differs in both of two runs), so the device list makes it more frequent but did not
  cause it. With every row on the one-row kernel (`DAVROS_CU_ATTN_ROWS=0`) and steps of at most 7
  rows, the pipeline's 8 replies equal the parts run in turn; the e2e keeps that as the
  kernel-controlled check. Making the two attention kernels agree is a kernel follow-up.

## Not measured, and why

- Mixed devices (arnold's GTX 1050 Ti with its UHD 630): the GTX 1050 Ti went down at 11:08Z
  (nouveau runtime PM), so arnold only checked the structure (UHD 630 with llvmpipe: Paris, the
  probe left the slow device one layer).
- `--placement auto` on meh: any CPU forward pass on that CPU dies with SIGILL in
  `tn_quantize_q8_0_act` (an AVX2 `vbroadcastss` on an AVX-only Ivy Bridge), and `auto`'s probe
  runs the CPU's copy. Master's code; a device list does not probe the CPU, so it is not affected.
- Tensor parallel (one layer's matrices split over GPUs): not in scope.
