# Trellis codes on an NVIDIA L4, 2026-11-24

These are the GPU measurements the trellis GPU branch (`wip/w3-trgpu`, head `51c50556`) could
not take on floki: serving throughput through the server, decode and prefill step times at the
branch head, and CUDA and Vulkan correctness on a second GPU architecture (sm_89). Every number
below comes from one host, with no other workload running on it. The raw data is in
[`benchmark_results/trellis_gpu_2026-11-24/`](../../benchmark_results/trellis_gpu_2026-11-24/).

| | |
|---|---|
| Host | AWS `g6.xlarge` (us-east-2c): NVIDIA L4 24 GB (driver 595.112.07, max SM clock 2040 MHz), 4 vCPUs of an AMD EPYC 7R13, 16 GB; Deep Learning OSS Nvidia Driver AMI (Ubuntu 24.04, 2026-11-14). A shared VM |
| davros | `wip/w3-trgpu` `51c50556`, `make release CC=gcc VULKAN=1 CUDA=1` (0 warnings), CUDA 13.0.88 from apt, Ubuntu's Vulkan loader 1.3.275 and glslc 2023.8 |
| Models | SmolLM2-1.7B-Instruct and Qwen3-0.6B, converted from the Hugging Face checkpoints to BF16 GGUF with llama.cpp `7d7f028` `convert_hf_to_gguf.py`, then quantized on the host with `davros --quantize` |
| Client | `tools/bench_serve.py`, vLLM's request functions, 512-token prompts, 128 output tokens, 32 requests per level at c1, c4 and c16, 16 slots, 2048 tokens of context per slot |

## The files

| file | how it was made | size |
|---|---|---|
| `smol17-tr3c` | `--type TR3 --calib wiki.train.raw --calib-chunks 32` (block LDLQ), 7152 s on 4 threads | 683 MiB |
| `smol17-tr4` | `--type TR4`, plain (no `--calib`), 816 s | 875 MiB |
| `smol17-q3km` | `--type Q3_K_M`, 30 s | 820 MiB |
| `smol17-q4km` | `--type Q4_K_M`, 46 s | 1007 MiB |
| `qwen3-tr3` | Qwen3-0.6B `--type TR3`, plain (no `--calib`), 220 s | 480 MiB |

TR4 and the Qwen3 file are plain encodes because a `--calib` encode on 4 vCPUs takes about
2 hours. The plain encode changes only the code values, so it has no effect on speed or on
kernel coverage. It does cost quality: on floki, the SmolLM2-1.7B TR3 wiki.test perplexity
was 15.0 plain against 11.0 with `--calib` (see [QUANTIZE.md](../QUANTIZE.md)). The checksums are in `models.sha256`.

## Serving throughput

Output tokens per second through the server, as the mean of 2 rounds, with the per-round values
in brackets. In each round the Vulkan and CUDA servers ran one after the other on the same
prompts, and the four models were interleaved.

| model | device | c1 | c4 | c16 | TTFT p50 c1 / c16 ms |
|---|---|---|---|---|---|
| TR3 (calib) | vulkan | 100.2 [101.6, 98.7] | 244.5 [247.7, 241.3] | 355.6 [360.8, 350.3] | 131-138 / 349-361 |
| TR3 (calib) | cuda | 97.8 [99.7, 96.0] | 251.8 [256.1, 247.4] | 465.8 [467.2, 464.3] | 91-93 / 240-245 |
| TR4 | vulkan | 97.9 [97.2, 98.6] | 237.2 [237.2, 237.2] | 347.0 [348.9, 345.2] | 142-145 / 373-377 |
| TR4 | cuda | 96.6 [97.2, 96.0] | 238.9 [239.2, 238.6] | 452.1 [452.8, 451.5] | 96-98 / 254-255 |
| Q3_K_M | vulkan | 115.8 [112.6, 118.9] | 259.6 [258.8, 260.4] | 446.8 [446.9, 446.7] | 104-105 / 276-279 |
| Q3_K_M | cuda | 117.8 [115.8, 119.8] | 263.6 [264.3, 263.0] | 523.1 [524.0, 522.2] | 82 / 222-223 |
| Q4_K_M | vulkan | 131.2 [129.9, 132.6] | 225.4 [224.2, 226.6] | 451.3 [447.9, 454.7] | 108 / 280-363 |
| Q4_K_M | cuda | 132.0 [130.9, 133.1] | 224.3 [223.5, 225.2] | 490.8 [490.5, 491.0] | 85-86 / 223 |

Against Q3_K_M, the K-quant closest to it in size, TR3 reaches 87% (Vulkan) and 83% (CUDA) of
the throughput at c1, and 94-96% at c4. At c16 it reaches 80% on Vulkan and 89% on CUDA. On
CUDA, TR3 at c4 beats Q4_K_M (252 against 224). CUDA serves trellis codes faster than Vulkan at
c16 (466 against 356) and gets the first token out sooner at every level.

## Step times

The commands are `test_vk_prefill` and `test_cu_prefill`, non-sanitized and built by
`rel-l4.sh`. A decode step has 1, 4 or 16 rows, one per slot at context 512; a prefill step is
one 512-token prompt. Each decode cell is the GPU time in ms, and each p512 cell the step's wall
time; both are the mean of 6 interleaved rounds with the range in brackets (`gpubench-l4.sh`).

| model | vk c1 | cuda c1 | vk c4 | cuda c4 | vk c16 | cuda c16 | vk p512 | cuda p512 |
|---|---|---|---|---|---|---|---|---|
| TR3 (calib) | 8.73 [8.67-8.79] | 9.16 [9.10-9.30] | 11.52 [11.47-11.62] | 12.41 [12.35-12.52] | 28.77 [28.59-28.88] | 22.86 [22.84-22.89] | 93.1 [93.0-93.3] | 65.0 [64.6-65.2] |
| TR4 | 8.94 [8.85-9.00] | 9.60 [9.48-9.69] | 11.72 [11.66-11.78] | 12.93 [12.85-13.04] | 29.08 [28.97-29.26] | 23.37 [23.33-23.38] | 97.1 [96.7-97.4] | 68.7 [68.4-68.9] |
| Q3_K_M | 8.02 [8.00-8.04] | 7.72 [7.70-7.74] | 11.51 [11.46-11.55] | 11.71 [11.66-11.77] | 22.82 [22.77-22.89] | 20.04 [19.97-20.10] | 73.8 [73.6-74.0] | 56.5 [56.3-56.6] |
| Q4_K_M | 6.60 [6.58-6.63] | 6.60 [6.59-6.61] | 13.61 [13.56-13.67] | 14.02 [13.96-14.09] | 22.74 [22.68-22.83] | 22.24 [22.22-22.28] | 74.2 [74.1-74.4] | 57.0 [56.8-57.3] |

The prefill GPU time (the second figure in each `p512` line of `gpubench-l4.txt`) runs 0.5-1.5 ms
below the wall time shown. Every round-to-round spread is under 2%.

Decode at one row costs TR3 9% more than Q3_K_M on Vulkan and 19% more on CUDA. At 4 rows they
match on Vulkan, and TR3 costs 6% more on CUDA. At 16
rows TR3 costs 26% more on Vulkan, and that gap shows up as the c16 serving gap; on CUDA it
costs 14% more. Prefill costs TR3 26% more than Q3_K_M on Vulkan (93 against 74 ms) and 15%
more on CUDA (65 against 56 ms). These are the first CUDA prefill numbers for trellis codes.
On the RTX 3070 Ti (floki, `gpubench-1.txt`) the decode times were 10.5-10.9 ms at c1 and
35.6 ms at c16 on Vulkan. The L4 is faster at both: 8.7 ms and 28.8 ms.

## Correctness on sm_89

| check | file | result |
|---|---|---|
| `test_cu_model` | SmolLM2-1.7B TR3 (calib) | 161/161 |
| `test_cu_model` | Qwen3-0.6B TR3 | 161/161 (the first Qwen3 trellis run on CUDA: QK-norm, 128-wide heads) |
| `test_vk_model` | Qwen3-0.6B TR3 on the L4 | 496/496 |
| `e2e_gpu_spec`, `E2E_DEVICE=cuda` | SmolLM2-1.7B TR3 (calib) | 9/9 |
| `e2e_gpu_spec`, Vulkan | SmolLM2-1.7B TR3 (calib) | 9/9 |
| `e2e_gpu_split`, Vulkan | SmolLM2-1.7B TR3 (calib) | 16/16 |
| `e2e_gpu_split`, `E2E_DEVICE=cuda` | SmolLM2-1.7B TR3 (calib) | 14/14 in 1 of 3 runs; 13/14 in 2 |

The `e2e_gpu_split` failure on CUDA is the "pipeline replies differ from the serial split's"
check. Under `--placement layers`, one of the 8 concurrent greedy replies diverges mid-sentence
from the `--placement single` reply. This failure does not come from the trellis code. The
branch's Q4_K_M and Q3_K_M files fail the same check, and so does master `893b89cd`, built
`CUDA=1` on this host, with Q4_K_M (1 failure in 2 runs). The Vulkan module passes it. To
reproduce: on an L4, run `make release CUDA=1`, then run
`E2E_DEVICE=cuda bash tests/e2e_gpu_split.sh smol17-q4km.gguf` two or three times. It was not
investigated further here. The logs are in `tests/`.

`e2e_gpu_spec` on the Qwen3 TR3 file failed the CJK cases on both devices (Vulkan 5/9,
CUDA 3/9). In every failed case both the `--spec off` and the `--spec ngram` content are empty:
Qwen3 puts these replies in `reasoning_content`, and the script compares `content` only. The
script cannot check a reasoning model, so this says nothing about the trellis code. The logs are
`tests/e2e_spec-*-qwen3-tr3.txt`.

## Reproducing

The scripts that ran on the host are in the data directory: `setup.sh` (packages, checkpoints,
BF16 conversion, wikitext-2), `rel-l4.sh` (the non-sanitized test binaries), `gpubench-l4.sh`
and `serve-l4.sh`.
