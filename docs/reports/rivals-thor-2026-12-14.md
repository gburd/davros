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
- Table A2, Qwen3-Coder-30B-A3B Q4_K_M whole on the card: davros CUDA serves 0.38x, 0.49x and 0.57x
  llama.cpp's tokens per second at 1, 4 and 16 requests. Profiled: at one request, 9.2 of davros's
  20.9 ms a token are the MoE router, one GPU thread per row (llama.cpp: 0.15 ms), and 4.4 ms the
  routed experts' F32 GEMV (llama.cpp's integer MMVQ: 2.0 ms plus 0.7 ms of activation
  quantization). Row 5-240 takes both.
- Table A1, Qwen4-35B-A3B Q4_K_M, one request: davros on the CPU decodes at 79 ms a token, 1.13x
  faster than llama.cpp on the same 48 cores (90 ms). The first A1 run's llama.cpp "CPU" row was
  not CPU-only for the prompt (`-ngl 0` still offloads ops to the card; corrected below): with
  `-dev none`, llama.cpp reads the prompt in 2815-3106 ms, against master davros's 2527-2847 ms;
  row 3-130's change takes davros to 1486-1502 ms. With the
  GPU, llama.cpp (attention on the card, experts on the CPU) reaches 23 ms and Strata (an expert
  cache filling the card) 7.0 ms. That 11x is the missing feature (5-231), not a kernel race.
- Table B, each engine's own pack and defaults: Basalt's NVFP4 pack with its DFlash 2 drafter
  decodes at 3.9-4.2 ms a token (6.8 with the drafter off), Strata's Balanced pack with MTP at 8.7
  ms, and davros (CPU, MTP sidecar) at 65-67 ms.

## Host and builds

thor: 2 x 56-core Xeon (AVX-512, AMX; 224 threads, 2 NUMA nodes, 62 GB), RTX PRO 4000 Blackwell 24
GB (sm_120) on node 0, driver 595.112.07, Linux 7.3.8, NixOS. Every run under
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
`7075570a`, Basalt's at `jesdga/Qwen4-35B-A3B-Basalt` `fde27ca9`, and Unsloth's Qwen4 MTP sidecar at
`unsloth/Qwen4-35B-A3B-GGUF` `3260a77d`.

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

Client: `tools/bench_serve.py` (vLLM's `endpoint_request_func.py`, `/v1/completions`, `ignore_eos`),
512-word prompts (about 520 tokens), 128 output tokens, 16 requests per level, a fresh prompt set
per level and round. A/A first (davros against itself, 2 rounds), then 6 rounds with the server
order reversed on odd rounds. Load 2.4 at the start, 2.3 at the end.

| Requests | davros tok/s | llama.cpp tok/s | davros / llama.cpp, per round | TTFT p50 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 1 | 55.8 [52.9-59.1] | 145.9 [141.6-146.8] | 0.381 [0.361-0.417] | 281 / 119 | 15.9 / 5.9 |
| 4 | 125.6 [123.3-127.7] | 254.7 [251.0-265.5] | 0.488 [0.481-0.497] | 618 / 343 | 27.3 / 13.1 |
| 16 | 222.9 [220.9-224.4] | 390.7 [383.3-396.8] | 0.572 [0.557-0.582] | 2491 / 1239 | 50.8 / 30.5 |

Medians over the 6 rounds, range in brackets. The A/A rounds differed by 3% at one request and under
0.5% at 4 and 16; every round of the A/B loses at every level. davros's GPU was busy 92-95% of the
run, so the device's kernels are the bound.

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
| Device | CPU only: davros does not run qwen4exp on a GPU yet (5-231) | CPU (`-ngl 0 -dev none`; the first run's `-ngl 0` alone used the card, see below) | `-ngl 99 --cpu-moe -fa on` | the card (attention, the n-gram embedding, and an expert cache of 10,240 slots = every expert of the model) and 47 CPU workers |
| Host threads | 48, taskset 0-47 (node 0, one a core) | 48, same | 48, same | 47 pool workers on 1-47, host thread on 0 (its log), `STRATA_NUMA_POOL=0` |
| Slots, context | `--parallel 4 --ctx-size 4096` | `-np 4 -c 16384` | same | `"parallel": 4`, `--max-context 16384` |
| KV | F32 (its CPU default) | f16 | f16 | int8 (its default) |
| Drafting | off | off | off | none (`--spec 2` is required to start, `engine/src/program/generate.cpp:6254-6258`; no `--mtp`, `--suffix-draft 0`, `--lookup-max-t 0`; its log: drafts accepted 0 of 0) |

Client: `rivals_chat.py` (streamed `/v1/chat/completions`, the only API all of them serve), 256-word
prompts (about 280 tokens), up to 128 tokens, thinking off (`enable_thinking: false`), temperature
0, 8 requests, one at a time, 3 rounds interleaved. One request only: the run at 4 requests was not
taken, as other jobs kept thor busy (the lead's fallback). The model ends some replies early with
thinking off (1-5 of 8 a level in every engine), so the table compares TPOT and TTFT.

| | TPOT p50 ms, rounds | TTFT p50 ms, rounds | tok/s (median) |
|---|---|---|---|
| davros (CPU) | 79.1, 81.2, 77.1 | 3409, 3216, 3178 | 9.4 |
| llama.cpp `-ngl 0` (not CPU-only: op offload to the card) | 90.9, 90.6, 88.3 | 1880, 1772, 1835 | 9.3 |
| llama.cpp GPU + CPU experts | 23.0, 23.8, 22.9 | 1324, 1322, 1264 | 28.8 |
| Strata | 7.0, 7.0, 7.0 | 218, 217, 204 | 113.1 |

The llama.cpp row above is not a CPU-only number. `-ngl 0` puts no layer on the card, but
llama.cpp's CUDA build still offloads large-batch operations on host weights to it (op offload,
`--no-op-offload`: ops of at least 32 rows, `ggml-cuda.cu:194` and `4717`, so a prompt step's
matmuls go and a decode step's do not). Rechecked on
2026-12-15 with the same flags and prompts: nvidia-smi sampled every 200 ms during three
~280-token requests read a busy card in 42 of 69 samples with 598 MiB in use, and the prompts took
1761-1962 ms, as in this table (thor:/scratch/davros/w9-cpumoe/ev/chunks2). So the 1.9x prompt gap
measured davros's CPU against llama.cpp's CPU plus the card. Decode steps stay under the 32-row
floor, so the TPOT comparison stands.

The corrected cell, run on 2026-12-15 at the same config (48 threads on CPUs 0-47, `--parallel 4
--ctx-size 4096` against `-np 4 -c 16384`, rivals_chat.py, c1, 8 requests, 3 rounds rotated), with
llama.cpp at `-ngl 0 -dev none` and two davros trees: master `13c95f9ce` and row 3-130's
`3406314fd`, which runs Qwen4's per-row prompt steps (the hyper-connection mixers, their combines
and the Gated DeltaNet's gated norm) on every thread, same bits (thor:/scratch/davros/w9-cpumoe/
ev/a1ab):

| | TPOT p50 ms, rounds | TTFT p50 ms, rounds | tok/s |
|---|---|---|---|
| davros master `13c95f9ce` | 67.8, 67.8, 67.8 | 2847, 2527, 2631 | 10.7-11.1 |
| davros `3406314fd` (row 3-130) | 66.9, 67.8, 66.3 | 1494, 1502, 1486 | 12.3-12.6 |
| llama.cpp `-ngl 0 -dev none` | 89.7, 91.4, 90.8 | 3024, 2815, 3106 | 8.3-8.6 |

On the CPU alone, master davros reads the prompt about 1.1x faster than llama.cpp and `3406314fd`
about 2x faster; davros decodes 1.3x faster. These davros TPOTs are below the first run's 77-81
ms (`f3175a449` then, `13c95f9ce` now; host load 30-47 here against 10-44); compare within a run.

In the first run, davros decoded 1.13x faster than llama.cpp; the 1.9x slower prompt it recorded
(llama.cpp's log: 164 tok/s on 282 tokens; davros about 85) is the card-assisted figure above. Load
during those runs was 10-44: each CPU engine runs 48 spinning threads; other jobs added to it (the
per-level loads are in the evidence). Each engine's three rounds agree within 5%.

What davros needs to reach: llama.cpp's GPU run with experts on the CPU (3.4x faster decode) is
davros's MoE split with Qwen4's layers on the card, and Strata's (11x) also needs the expert cache
to hold every expert in 24 GB, which Strata's do: its log reads "expert cache 10240 slots, 16.88 GiB
of VRAM" (40 layers x 256 experts) beside the trunk. Both need Qwen4 on CUDA (5-231 after 5-215).

## Table B: each engine's own format and defaults (not an identical config)

| Engine | Pack | Defaults that differ | c1 TPOT p50 ms | c1 TTFT p50 ms | c4 tok/s | Quality |
|---|---|---|---|---|---|---|
| Basalt | Qwen4-35B-A3B-NVFP4.basalt (34.4 GB) | DFlash 2 drafter (accepted 59-83%, 1.5-2.3 tokens a window), KV int8 | 3.9, 4.2 | 119, 125 | 308.9, 319.7 | KL 0.0985 (median 0.034), same top-1 87.8%, PPL 6.531, through its decode path (`tools/ppl_gate.py`) |
| Basalt, drafter off | the same, `"spec": 0` | KV int8 | 6.8, 6.8 | 124, 125 | 221.0, 231.3 | as above |
| Strata | Qwen4-35B-A3B-Balanced-v3.strata (24.9 GB) + PLE Q4 + MTP.strata, on strata-q4-lite | MTP `--spec 2` (qwen4_family.STRATA_SPEC_ARGS); one slot: the server passes no `--parallel` to strata-q4-lite until the engine reports it (`terminal/strata_control/qwen4_family.py:705-710`; its log: "1 slot") | 8.8, 8.7 | 246, 245 | 92.5, 93.5 (one at a time; TTFT p50 3.6 s) | Strata publishes 0.0266 KL against BF16 for Balanced v2 (22.64 GB; 36 prompts x 160 tokens, measured 2026-12-04, the model card at `7075570a`), not for the v3 file run here; its API gives at most 20 log-probabilities a token through chat (`terminal/serve/server_parts/core.py:52-59`), not the full distribution a KL against llama.cpp's base needs |
| davros | the Q4_K_M GGUF, CPU | MTP drafts from Unsloth's Q8_0 sidecar | 65.3, 66.5 | 3578, 2627 | 15.9, 17.3 | PPL 6.546 (`--perplexity`); no KL (below) |
| llama.cpp | the Q4_K_M GGUF, `-ngl 99 --cpu-moe` | none (no Qwen4 MTP in llama-server) | 23.0-23.8 (A1) | 1264-1324 (A1) | not run | KL 0.0201 (median 0.0054), same top-1 94.5%, PPL 6.568 |

Same client and prompts as A1, 2 rounds each; the Strata and Basalt-drafter-off rows ran at a load
of 3-5, Basalt's first round at 4, its second at 26-28 (another job), and the davros rows at 3.5-43
(its own 48 threads raise it). Quality: the base is llama.cpp's CPU run of the same Q4_K_M on
wikitext-2 test, 40 chunks of 512 tokens, the second half of each scored (`llama-perplexity
--kl-divergence-base`; PPL 6.553 +- 0.172). Every number in the column is against that base, so it
measures distance from the Q4_K_M on the CPU, not from BF16: Basalt's NVFP4 is a different
quantization of the BF16 model (its own figure against BF16 is chat KLD 0.097,
`docs/precision/qwen4-35b-a3b.md:64-69`), and llama.cpp's GPU row differs from the base only in
arithmetic. davros's `tools/kl_divergence` refused Qwen4 at `f3175a449` ("only dense attention
models run batched on the CPU"); at `ee0f89e01` its CPU part still refuses Qwen4's recurrent layers
and shared experts (`src/backend/cpu_backend.c:98-101`, row 5-233), so davros has perplexity on the
same chunks only: 6.546 against the base's 6.553.

Drafting is worth 1.7x to Basalt at one request (6.8 to 4.0 ms) and 1.2x to davros (79 to 66 ms).
Basalt's NVFP4 pack without its drafter (6.8 ms) and Strata's Q4_K_M route without one (7.0 ms, A1)
are close; Strata's own pack with MTP (8.7 ms) is slower than its GGUF route without (7.0 ms) on
this card; this run does not explain why (Strata was not profiled).

## Proposed rows

- 5-240 (taken): davros CUDA MoE decode, the router on a warp per row and the routed experts on
  8-bit activations with integer dots.
- davros CPU prompt processing on Qwen4-35B-A3B (row 3-130). Filed as about 1.9x slower than
  llama.cpp's at 48 threads; that llama.cpp figure used the card (op offload, above). On the CPU
  alone, master davros is about 1.1x faster, and `3406314fd` (the per-row prompt steps on every
  thread) about 2x. Every llama.cpp CPU-only run takes `-dev none` (or an empty
  `CUDA_VISIBLE_DEVICES`) and an nvidia-smi check during the run.
- `tools/kl_divergence` cannot make or score a Qwen4 KL (the CPU part refuses recurrent layers and
  shared experts, cpu_backend.c:98-101; row 5-233's later steps): a Qwen4 KL against llama.cpp needs
  them, or a CPU-only path in the tool.
- Strata's own pack with MTP (8.7 ms a token) is slower than its GGUF route without drafts (7.0) on
  this card: not davros's problem, noted for a later rerun with Strata's `strata bench run`.
- `tools/bench_serve.py` waits the whole 600 s of `wait_health` after its server has exited: stop
  when the process is gone.
- thor: a preflight in `thor-hold.sh` for load and other agents' processes.

## Commands and evidence

Scripts are in `/scratch/davros/w9-rivals/` on werk and thor; raw results in its `ev/`.

- A2: `a2-serve.sh aa 2; a2-serve.sh ab 6` (bench_serve.py, the flags above).
- Profiles: `prof-a2.sh` (davros), `prof-llama.sh` (llama.cpp), then `kern-window.sh
  ev/prof-a2/<engine>.sqlite <router kernel> 48`.
- A1: `CONC=1 a1-serve.sh 3`, Strata's config `strata-a1.json`. The CPU-only re-run (2026-12-15):
  `/scratch/davros/w9-cpumoe/a1ab.sh 3` on thor (llama.cpp `-ngl 0 -dev none`, results in
  `/scratch/davros/w9-cpumoe/ev/a1ab`); the op-offload check: `chunks2.sh`'s second half (A1's flags
  with nvidia-smi sampled during the requests, `ev/chunks2`), and `ab2.sh`'s (the same with
  `-dev none`, `ev/smi-devnone`).
- B: `b-serve.sh 2`, then `b-serve.sh 2 strata-b basalt-nospec`; Strata's config `strata-b.json`
  (its tokenizer made as its setup does: `strata_tokenizer.extract_hf(..., pre="qwen35")`,
  `terminal/setup.py:11684-11695`).
- Quality: `kl-qwen4.sh base`, then `basalt`, `llama` and `davros-ppl`.
