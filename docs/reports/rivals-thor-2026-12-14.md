# davros against Strata and Basalt on thor (2026-12-14)

Row 1-48. Where davros stands against Strata (v0.2.31) and Basalt (v0.7.3), two engines that run a
big mixture-of-experts model on one consumer GPU, measured on thor with llama.cpp v1.1.1 as the
common reference. The survey of both engines is `docs/research/llm-engines-survey.md` 11.14-11.16.

## Summary

- Neither rival runs the models davros runs on a GPU, and davros runs neither rival's model on a
  GPU. Strata loads only its own families (Qwen4-35B-A3B, Qwen3.8-Flash-Next, Qwen3.6-35B-A3B and
  three others); Basalt loads only its `.basalt` packs; davros refuses Qwen3.5/3.6 and Qwen4 on
  Vulkan and CUDA (rows 5-215, 5-231). So the one identical-config GPU comparison is davros against
  llama.cpp (Table A2), and Qwen4-35B-A3B compares davros's CPU path with GPU engines (Table A1).
- Table A2, Qwen3-Coder-30B-A3B Q4_K_M whole on the card: davros CUDA serves 0.38x, 0.49x and
  0.57x llama.cpp's tokens per second at 1, 4 and 16 requests. Profiled: at one request, 9.2 of
  davros's 20.9 ms a token are the MoE router, one GPU thread per row (llama.cpp: 0.15 ms), and 4.4
  ms the routed experts' F32 GEMV (llama.cpp's integer MMVQ: 2.0 ms plus 0.7 ms of activation
  quantization). Row 5-240 takes both.
- Table A1, Qwen4-35B-A3B Q4_K_M, one request: davros on the CPU decodes at 79 ms a token, 1.13x
  faster than llama.cpp on the same 48 cores (90 ms) and with its prompt about 1.9x slower; with the
  GPU, llama.cpp (attention on the card, experts on the CPU) reaches 23 ms and Strata (an expert
  cache filling the card) 7.0 ms. That 11x is the missing feature (5-231), not a kernel race.
- Table B, each engine's own pack and defaults: Basalt's NVFP4 pack with its DFlash 2 drafter
  decodes at 3.9-4.2 ms a token and davros (CPU, MTP sidecar) at 65-67 ms.

## Host and builds

thor: 2 x 56-core Xeon (AVX-512, AMX; 224 threads, 2 NUMA nodes, 62 GB), RTX PRO 4000 Blackwell
24 GB (sm_120) on node 0, driver 595.112.07, Linux 7.3.8, NixOS. Every run under
`/scratch/davros/aws/thor-hold.sh` (the owner's services stopped). Every engine built from source
with gcc 14.4 and CUDA 13.0.88 (nixpkgs `cudaPackages_13_0`, under `/scratch`): thor's default nvcc
13.2.51 is one Strata records as miscompiling sm_120 (`terminal/setup.py:7052-7054`).

| Engine | Source | Build |
|---|---|---|
| davros | master `f3175a449` | `make release CC=gcc CUDA=1 CUDA_ARCH_FLAGS=-arch=sm_120` |
| llama.cpp | v1.1.1 `1579b0254527` | `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DGGML_NATIVE=ON` |
| Strata | v0.2.31 `53f58154dc32` (engine 0.1.80) | `strata`: `-DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DSTRATA_GEOMETRY=q4_lite -DSTRATA_NATIVE_EXPERTS=ON`; `strata-q4-lite`: `engine/src/q4lite`, `-DQ4LITE_CUDA_ARCH=120` |
| Basalt | v0.7.3 `fc721dec25ad` | `-DBASALT_MODELS=qwen4exp -DCMAKE_CUDA_ARCHITECTURES=120` |

Weights: the owner's GGUFs on thor (reflinked into `/scratch/davros/w9-rivals/models/`; nothing
written to the service's directory), Strata's packs at `strata-engine/Qwen4-35B-A3B-Strata`
`7075570a`, Basalt's at `jesdga/Qwen4-35B-A3B-Basalt` `fde27ca9`, and Unsloth's Qwen4 MTP sidecar
at `unsloth/Qwen4-35B-A3B-GGUF` `3260a77d`.

Background on thor: other agents' jobs ran during several holds (a load of 15-90). Two A1 attempts
were discarded for it; the measuring scripts wait for a load under 4 before they start and record
the load at the start and end of every level.

## Table A2: Qwen3-Coder-30B-A3B Q4_K_M whole on the card, davros CUDA against llama.cpp

Strata cannot load this model (qwen3moe) and Basalt loads no GGUF, so this is davros and llama.cpp.

| | davros | llama.cpp |
|---|---|---|
| Weights | Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf (Unsloth, the owner's) | same file |
| Device | `--device cuda`, every layer | `-ngl 99` |
| Host threads | `--threads 8`, taskset 0-7 (node 0) | `-t 8`, taskset 0-7 |
| Slots, context | `--parallel 16 --ctx-size 2048` | `-np 16 -c 32768` (16 x 4096 fits neither on 24 GB) |
| Batch | `--max-batched-tokens 512` (its GPU default) | `-b 512 -ub 512` |
| KV, attention | F16 (the CUDA default); its kernels | f16; `-fa on` |
| CUDA graphs | on (a graph per shape) | on (default) |
| Prompt cache | on in the KV, `--prompt-cache-mb 0`; no prompt repeats | on in the slots, `--cache-ram 0` |
| Drafting | off | off |

Client: `tools/bench_serve.py` (vLLM's `endpoint_request_func.py`, `/v1/completions`,
`ignore_eos`), 512-word prompts (about 520 tokens), 128 output tokens, 16 requests per level, a
fresh prompt set per level and round. A/A first (davros against itself, 2 rounds), then 6 rounds
with the server order reversed on odd rounds. Load 2.4 at the start, 2.3 at the end.

| Requests | davros tok/s | llama.cpp tok/s | davros / llama.cpp, per round | TTFT p50 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 1 | 55.8 [52.9-59.1] | 145.9 [141.6-146.8] | 0.381 [0.361-0.417] | 281 / 119 | 15.9 / 5.9 |
| 4 | 125.6 [123.3-127.7] | 254.7 [251.0-265.5] | 0.488 [0.481-0.497] | 618 / 343 | 27.3 / 13.1 |
| 16 | 222.9 [220.9-224.4] | 390.7 [383.3-396.8] | 0.572 [0.557-0.582] | 2491 / 1239 | 50.8 / 30.5 |

Medians over the 6 rounds, range in brackets. The A/A rounds differed by 3% at one request and
under 0.5% at 4 and 16; every round of the A/B loses at every level. davros's GPU was busy 92-95% of
the run, so the device's kernels are the bound.

### Where the time goes (Nsight Systems)

Each server ran once under `nsys profile -t cuda --cuda-graph-trace=node` with 8 requests at one
request at a time, then 16 at 16; the table splits a window of 10 decode tokens at one request (the
480 consecutive single-row router launches a quarter of the way into the run, 48 per token).

| Step | davros ms/token | llama.cpp ms/token |
|---|---|---|
| Whole token | 20.88 (kernels busy 84%) | 6.71 (busy 93%) |
| Router (softmax, top 8 of 128), 48 layers | 9.18 (`moe_route_kernel`, 191 us a layer) | 0.15 (`topk_moe_cuda`, 3.2 us a layer) |
| Routed experts (gate, up, down) | 4.41 (`moe_gemv_kernel<1,1>`, F32) | 2.03 (`mul_mat_vec_q` over the 8 picks: Q4_K 1.59, Q6_K 0.44) |
| Quantizing activations to 8 bits | none (F32 inputs) | 0.71 (`quantize_q8_1`) |
| Dense and attention projections | 1.61 (`gemv_kq8` 0.87, `gemv_kq8_segs` 0.54, `gemv` 0.20) | 1.87 (`mul_mat_vec_q`: Q4_K 1.36, Q6_K 0.51) |
| Attention | 1.29 | 0.70 (`flash_attn_ext_vec` 0.34, combine 0.36) |
| Norms, RoPE, KV writes, MoE sums | about 0.9 | about 0.6 |

The router: `cu_moe_route` (src/cuda/cu_kernels.cu:1509-1515) gives each row one thread, so at one
request a single thread computes the layer's softmax over 128 experts and then makes 8 passes over
all 128, each with an `expf` per expert (cu_kernels.cu:1364-1385): about 1,300 serial `expf` a
layer. llama.cpp's `topk_moe_cuda` gives each row a warp, 4 experts a lane, and finds the picks by
warp reductions (ggml/src/ggml-cuda/topk-moe.cu:146-157, :375-376). The experts: davros's
`moe_gemv_kernel` (cu_kernels.cu:1436-1500) dequantizes each Q4_K/Q6_K chunk to F32 and multiplies
F32 activations; the integer path on 8-bit activations that its dense layers use (`cu_gemv_kq8`,
src/cuda/cu_model.c:2585, :2674) is not used for experts, while llama.cpp's `mul_mat_id` sends these
row counts to MMVQ on q8_1 activations (ggml-cuda.cu:2356-2368). The router is 9.0 of the 14.2 ms
gap a token and the experts about 2. Row 5-240 (w9-moedec) takes the router first, then the experts.

## Table A1: Qwen4-35B-A3B Q4_K_M, the same GGUF in every engine

| | davros | llama.cpp CPU | llama.cpp GPU + CPU experts | Strata |
|---|---|---|---|---|
| Weights | Qwen4-35B-A3B-Q4_K_M (3 shards, the owner's) | same | same | the same tensors: Strata's trunk view of the shards merged by `llama-gguf-split` (all 882 tensors byte-identical, checked), and its pack of them (`docs/QWEN4_35B.md:17-35`; 122 small tensors rounded to BF16 by `--compat-bf16`, every expert and the n-gram table unchanged) |
| Device | CPU only: davros does not run qwen4exp on a GPU yet (5-231) | CPU (`-ngl 0`) | `-ngl 99 --cpu-moe -fa on` | the card (attention, the n-gram embedding, and an expert cache of 10,240 slots = every expert of the model) and 47 CPU workers |
| Host threads | 48, taskset 0-47 (node 0, one a core) | 48, same | 48, same | 47 pool workers on 1-47, host thread on 0 (its log), `STRATA_NUMA_POOL=0` |
| Slots, context | `--parallel 4 --ctx-size 4096` | `-np 4 -c 16384` | same | `"parallel": 4`, `--max-context 16384` |
| KV | F32 (its CPU default) | f16 | f16 | int8 (its default) |
| Drafting | off | off | off | none (`--spec 2` is required to start, `engine/src/program/generate.cpp:6254-6258`; no `--mtp`, `--suffix-draft 0`, `--lookup-max-t 0`; its log: drafts accepted 0 of 0) |

Client: `rivals_chat.py` (streamed `/v1/chat/completions`, the only API all of them serve),
256-word prompts (about 280 tokens), up to 128 tokens, thinking off (`enable_thinking: false`),
temperature 0, 8 requests, one at a time, 3 rounds interleaved. One request only: the run at 4
requests was not taken, as other jobs kept thor busy (the lead's fallback). The model ends some
replies early with thinking off (1-5 of 8 a level in every engine), so the table compares TPOT and
TTFT.

| | TPOT p50 ms, rounds | TTFT p50 ms, rounds | tok/s (median) |
|---|---|---|---|
| davros (CPU) | 79.1, 81.2, 77.1 | 3409, 3216, 3178 | 9.4 |
| llama.cpp CPU | 90.9, 90.6, 88.3 | 1880, 1772, 1835 | 9.3 |
| llama.cpp GPU + CPU experts | 23.0, 23.8, 22.9 | 1324, 1322, 1264 | 28.8 |
| Strata | 7.0, 7.0, 7.0 | 218, 217, 204 | 113.1 |

The like-for-like cell is davros against llama.cpp on the CPU: davros decodes 1.13x faster and
reads the prompt about 1.9x slower (llama.cpp's log: 164 tok/s on 282 tokens; davros about 85).
Load during these runs was 10-44: each CPU engine runs 48 spinning threads; other jobs added to it
(the per-level loads are in the evidence). Each engine's three rounds agree within 5%.

What davros needs to reach: llama.cpp's GPU run with experts on the CPU (3.4x faster decode) is
davros's MoE split with Qwen4's layers on the card, and Strata's (11x) also needs the expert cache
to hold every expert in 24 GB, which Strata's do: its log reads "expert cache 10240 slots, 16.88
GiB of VRAM" (40 layers x 256 experts) beside the trunk. Both need
Qwen4 on CUDA (5-231 after 5-215).

## Table B: each engine's own format and defaults (not an identical config)

| Engine | Pack | Defaults that differ | c1 TPOT p50 ms | c1 TTFT p50 ms | c4 tok/s | Quality |
|---|---|---|---|---|---|---|
| Basalt | Qwen4-35B-A3B-NVFP4.basalt (34.4 GB) | DFlash 2 drafter (accepted 59-83%, 1.5-2.3 tokens a window), KV int8 | 3.9, 4.2 | 119, 125 | 308.9, 319.7 | see below |
| davros | the Q4_K_M GGUF, CPU | MTP drafts from Unsloth's Q8_0 sidecar | 65.3, 66.5 | 3578, 2627 | 15.9, 17.3 | see below |
| Strata | Balanced v3 .strata + PLE Q4 + MTP | MTP `--spec 2` | pending | pending | pending | pending |

Same client and prompts as A1, 2 rounds. Quality: pending (a llama.cpp CPU base of the Q4_K_M on
40 chunks of 512 tokens of wikitext-2 test, then each engine that exposes logits scored against it).

## Proposed rows

- 5-240 (taken): davros CUDA MoE decode, the router on a warp per row and the routed experts on
  8-bit activations with integer dots.
- davros CPU prompt processing on Qwen4-35B-A3B about 1.9x slower than llama.cpp's at 48 threads
  (A1 TTFT): profile the prompt path (QSA indexer, PLE gather, DeltaNet chunks).
- `tools/bench_serve.py` waits the whole 600 s of `wait_health` after its server has exited: stop
  when the process is gone.
- thor: a preflight in `thor-hold.sh` for load and other agents' processes.

## Commands and evidence

Scripts are in `/scratch/davros/w9-rivals/` on werk and thor; raw results in its `ev/`.

- A2: `a2-serve.sh aa 2; a2-serve.sh ab 6` (bench_serve.py, the flags above).
- Profiles: `prof-a2.sh` (davros), `prof-llama.sh` (llama.cpp), then `kern-window.sh
  ev/prof-a2/<engine>.sqlite <router kernel> 48`.
- A1: `CONC=1 a1-serve.sh 3`, Strata's config `strata-a1.json`.
- B: `b-serve.sh 2`, Strata's config `strata-b.json`.
