# davros roadmap

davros is a fork of Project Zero (v0.2.0+8). It has five goals: the rename (done), libxtc as
the concurrency runtime, the serving features the fastest engines have, more model families
plus GPU/NPU backends, and Linux, macOS, Windows, FreeBSD and Solnix (illumos) as platforms.

## The aim

Owner direction, 2026-11-10 and 2026-11-15:

- **The most capable engine of the ones we compare against.** It should run any model the
  others run, through the APIs their clients use, with the features those clients rely on.
- **The fastest one.** Measured with the same client and workload against each competitor on
  the same host, at one request and under load.
- **The most resource-efficient one.** davros uses every processor on the machine for the
  model it serves: CPU cores, every GPU, an NPU. It places work across all of them and keeps
  each one busy, rather than running on one device and leaving the rest idle. It answers with
  the least memory, energy and money per token.
- **A full libxtc program.** davros is libxtc's showcase. Its concurrency is libxtc's model:
  supervised processes that exchange messages, fibers for I/O, deadlines and back-pressure at
  every boundary, crash containment, deterministic simulation, and tracing and introspection.
  An OS thread exists only where a measurement shows libxtc cannot do the job yet, and each
  one is a gap reported upstream (decision log 2026-11-11).

davros depends on libxtc. It has no other third-party runtime library. Vulkan and the other
GPU and NPU runtimes are optional and are loaded only when the hardware is present.

The comparison set is vLLM, SGLang, TensorRT-LLM, LMDeploy, Ollama/llama.cpp, nano-vllm and
ds4 (DwarfStar). Section [Where davros stands](#where-davros-stands-2026-11-27) holds the
feature matrix, the measured numbers and the models davros cannot run yet.

The detail is in eight reports:

| Report | Covers |
|---|---|
| [docs/research/llm-engines-survey.md](research/llm-engines-survey.md) | vLLM, SGLang, LMDeploy, TensorRT-LLM, Ollama/llama.cpp: features, process model, KV management, scheduling; feature matrix; gap list (§8); ideas for libxtc (§9) |
| [docs/research/vllm-nano-vllm-scope.md](research/vllm-nano-vllm-scope.md) | nano-vllm's minimal throughput core and davros against it; vLLM's full scope today (incl. its Rust frontend); Must/Should/Could/Won't tiering; where libxtc lets davros do more (§4); benchmarks (§5) |
| [docs/research/ds4-dwarfstar.md](research/ds4-dwarfstar.md) (2026-11-15) | ds4 (DwarfStar): the models it runs and the ones it cannot, backends, SSD expert streaming, disk KV checkpoints, tensor and pipeline parallel across hosts, speculative decoding, server model; what davros should take from it (§7) |
| [docs/research/infire-samir-vllm.md](research/infire-samir-vllm.md) (2026-12-27) | infire (Cloudflare's H200 reference engine: tensor and pipeline parallelism, prefill and decode on separate servers, sampling on the device) and samir-vllm (a teaching engine: page credits, paged online-softmax attention) held against davros's code; what to take, what to test first, and what not to take |
| [docs/design/libxtc-architecture.md](design/libxtc-architecture.md) | davros's threads and locks; which libxtc primitives apply; supervision tree, messages, request lifecycle; build integration; phases P0–P6 |
| [docs/research/models-and-accelerators.md](research/models-and-accelerators.md) | model support verified from code and against llama.cpp; building blocks B1–B23 per model family; GPU/NPU APIs and how their completions reach an event loop; backend vtable; placement policy (§4.3) |
| [docs/research/encrypted-inference.md](research/encrypted-inference.md) (2026-12-01) | FHE building blocks for serving on encrypted tokens: Belfort's Bel-0, CKKS libraries with bootstrapping and their licences and GPU support, open FHE transformer work, encrypted sampling, evaluation key size, the threat model (what leaks, key-recovery attacks, integrity), MoE under FHE (Stage 6) |
| [docs/research/portability-audit.md](research/portability-audit.md) | every non-portable construct, per platform; libxtc coverage; SIMD matrix; build and CI plan; porting phases (§5) |

## Where davros stands (2026-11-27)

### Measured

The serving numbers below use one client for every engine: streamed `/v1/completions`, a fresh
prompt per request, `ignore_eos`. Output tokens per second at concurrency 1 / 4 / 16.

| Host, model | davros | llama.cpp | vLLM | SGLang | Report |
|---|---|---|---|---|---|
| NVIDIA L4, SmolLM2-1.7B (davros Q8_0 on CUDA; vLLM BF16), 2026-11-24 | 111 / 316 / 617 | | 67 / 229 / 592 | | [serve-l4-cuda-2026-11-24](reports/serve-l4-cuda-2026-11-24.md) |
| NVIDIA L4, Llama-3.2-1B, 2026-11-24 | 193 / 538 / 1102 | | 94 / 342 / 1059 | | same |
| NVIDIA L4, Qwen2.5-7B, 8 slots, 2026-11-24 | 41.0 / 110 / 156 | | 17.3 / 63.9 / 118 | | same |
| 4 x Tesla T4, Qwen2.5-72B (davros Q4_K_M tensor parallel 4; vLLM AWQ, TP 4), 512-token prompts, 2026-11-30 | 6.5 / 10.6 / 19.9 | | 16.2 / 47.9 / 81.6 | 2.6 / 9.9 / 28.8 (TP 4) | [serve-72b-tp-2026-11-30](reports/serve-72b-tp-2026-11-30.md) |
| 4 x Tesla T4, Qwen2.5-72B (davros Q4_K_M as a 4-stage layer pipeline; vLLM and SGLang AWQ, TP 4), 90-token prompts, 2026-11-27 | 2.5 / 6.1 / 10.8 | | 17.6 / 63.7 / 156 | 2.7 / 9.8 / 37.8 (no CUDA graphs) | [serve-72b-4xt4-2026-11-27](reports/serve-72b-4xt4-2026-11-27.md) |
| Xeon 8488C, 16 threads, SmolLM2-1.7B Q8_0, 2026-11-19 | 40.8 / 83.0 / 112 | 47.7 / 73.9 / 89.8 | | | [serve-l4-c7i-2026-11-19](reports/serve-l4-c7i-2026-11-19.md) |
| Cortex-X1C (wixa), 4 threads, SmolLM2-1.7B Q8_0, 256 in / 64 out, 2026-11-29 | 10.1 / 19.0 / 22.5 | 9.9 / 20.3 / 21.3 | | | [cpu-prefill-2026-11-29](reports/cpu-prefill-2026-11-29.md) |
| Core Ultra 7 258V, 8 threads, SmolLM2-1.7B Q8_0, 2026-11-27 | 19.3 / 28.0 / 30.0 | 17.4 / 24.9 / 27.1 | | | [npu-openvino-wini](reports/npu-openvino-wini-2026-11-25.md), Stage 4 item 6 |
| RTX 3070 Ti Laptop (Vulkan), per-step GPU time against llama.cpp `llama-bench`, 2026-11-30 | decode at parity on SmolLM2-1.7B and 7B, Q8_0 and Q4_K_M; 512-token prompt step at parity on 1.7B Q8_0 (5680 vs 5607 tok/s), 80% of llama.cpp on 7B Q8_0, 57-71% on Q4_K_M | | | | [vulkan-2026-11-30](reports/vulkan-2026-11-30.md) |
| Apple M4, 4 threads, SmolLM2-1.7B Q8_0, 64-token replies, 2026-11-27 (before the NEON tiles and 4-29; to re-measure) | 27.7 / 55.4 / 62.5 | 30.2 / 70.9 / 88.4 | | | Stage 4 item 5 |
| SpacemiT X1 (riscv64 RVV), 8 cores, SmolLM2-1.7B decode, 2026-11-26 | 1.6x to 2.6x llama.cpp by quant | | | | [rvv-2026-11-25](reports/rvv-2026-11-25.md) |

On a GPU, davros at 16 requests matches or passes vLLM on models up to 7B, but its time to first
token at one request is higher (65 ms against 43 on the L4 for 1.7B) and its p99 at 16 is about
twice vLLM's. On a model that needs several GPUs it is behind: with tensor parallel over four
T4s the 72B serves 6.5 / 10.6 / 19.9 tok/s against vLLM's 16.2 / 47.9 / 81.6 (2.5x to 4.1x), the
all-reduce through host memory costing about 35 ms a token; a request's context there is 768
tokens at 16 requests (the earlier 256 came from a fixed 15% margin, since replaced by each part's
own device bytes). On a CPU it serves more than llama.cpp at 4 and 16 requests on
x86 (with Windows' power throttling turned off on Windows), behind on Apple M4 at every level,
and well ahead on RISC-V. On the CPU, prompt processing (pp512, SmolLM2-1.7B) on a Xeon 8488C at
16 threads reaches 734 tok/s on Q8_0 against llama.cpp's 874, and 860 in the CLI's 512-row passes;
Q4_K_M reaches 691 against 887, and 781 in 512-row passes (it was 367). On a Cortex-X1C at 4
threads it is level with llama.cpp on Qwen2.5-1.5B Q4_K_M (107 against 109; it was 52) and at
0.85x on SmolLM2-1.7B Q8_0 (121 against 143). Results are unchanged bit for bit. Decode after a
512-token prompt is level with or ahead of llama.cpp on both hosts (Xeon Q8_0 57.9 against 54.9,
Q4_K_M 72.2 against 60.3; X1C 14.9 against 14.3, 25.4 against 25.6). At a short context the
Xeon's Q8_0 decode trailed, 60.7 against 73.5, because llama.cpp reads weights repacked for
AMX/VNNI; since 2026-12-04 davros repacks Q8_0 projections into a 16-row form on AVX-512 VNNI
hosts when the copy does not shrink the KV context (8 threads on a c7i: tg128 34.85 to 45.65
tok/s, llama-bench 43.17). On the 258V the prompt gap (Q4_K_M 147 against 202) was not re-measured. See
[cpu-prefill-2026-11-29](reports/cpu-prefill-2026-11-29.md). No comparison has run against ds4: its smallest model holds 42 GiB resident
(Qwen3.8 Q2), and none of the hosts used so far had both that memory and a backend ds4 runs on.

### Feature matrix

Y = yes, P = partial, N = no. Competitor cells come from the survey §6, the scope report §2
and the ds4 report §3–§5. For davros, a cell holds the plan item that closes the gap.

| Feature | vLLM | SGLang | TRT-LLM | llama.cpp | ds4 | davros | Plan |
|---|---|---|---|---|---|---|---|
| Paged KV shared across requests | Y | Y | Y | P | N | Y (CPU: dense/GQA, QK-norm, MLA, Qwen3.5; Vulkan and CUDA parts) | 3.3a |
| Block prefix cache, preemption | Y | Y | Y | P | N | Y (same scope as paged KV) | 3.3b, 3.3c |
| Disk KV checkpoints that survive restarts | P (connectors) | Y (HiCache) | P | P (`--slot-save-path`) | Y | Y (`--kv-disk-dir`; CPU KV only) | 3.15 |
| Continuous batching, chunked prefill | Y | Y | Y | Y | P (fixed slots) | Y (dense, Qwen3, Mixtral, Qwen3-MoE) | 3.1 for the rest |
| Batched forward for MoE, MLA, SSM, hybrids | Y | Y | Y | Y | Y (its models) | P (MoE, QK-norm, MLA, Mamba; not Qwen3.5 or Nemotron-H) | 3.1 |
| Structured output (JSON schema, grammar) | Y | Y | Y | Y | N | Y (`json_schema`, GBNF inside; no regex/choice) | 3.5 |
| Tools, reasoning parsers | Y | Y | Y | Y | Y | Y (tools: Hermes, Qwen XML (Qwen3.5/3.6, Qwen3-Coder, Qwen4), Llama 3, Llama 4 pythonic, Mistral, Gemma 4, GPT-OSS harmony, DeepSeek V3/R1/V3.1 and V3.2/V4 DSML, Kimi-K2, GLM-4.5/4.6/4.7, Command-R and Command-R7B/Cohere2, Granite 3, Phi-4-mini, LFM2, MiniMax-M2, GigaChat3/3.1 formats; calls constrained under `tool_choice` `auto` too, `strict` schemas; a GGUF's `tool_use` template for requests with tools; `<think>` and harmony's analysis channel as `reasoning_content`) | 3.4, 3.10 (rows 3-91, 3-103, 3-108) |
| `logprobs`, `n` > 1, `logit_bias` | Y | Y | Y | Y | N | Y | |
| `/v1/responses`, `/v1/messages` (Anthropic) | Y | Y | Y | Y | Y | Y (`/v1/messages/count_tokens` too; no exact tool-call replay) | 3.12 |
| Ollama's native API (`/api/*`) | N | Y | N | N | N | Y (chat, generate, embed, tags, show, ps, version) | 3.12 (row 3-98) |
| Embeddings, rerank | Y | Y | Y | Y | N | Y (CPU, Vulkan, CUDA; including XLM-R and ModernBERT) | 5.9 |
| Speculative decoding in the server | Y | Y | Y | Y | Y (DSpark, MTP) | Y (prompt lookup, draft model on the CPU; Qwen4 MTP and DeepSeek-V3/GLM nextn drafts; DFlash drafts on the CPU; Qwen3.5/3.6 and Qwen4 too; no EAGLE-3) | 3.7 |
| Multi-LoRA per request | Y | Y | Y | P | N | Y (CPU; mixed adapters in one batch) | 3.8 |
| Multi-model serving | N | N | N | Y (router) | N | Y (`--serve-model`, `--models-dir`, load and unload at run time; CPU) | 3.14 |
| Tensor parallel, multi-GPU | Y | Y | Y | P | Y (CUDA, RDMA) | P (layers over up to 16 GPUs as a pipeline, one group each; tensor parallel on CUDA) | 5.6 |
| Pipeline parallel across hosts, with recovery | Y | Y | Y | P (RPC) | Y (replays the prompt) | Y (reconnects and replays) | |
| Layers split across CPU and GPU, both busy | N | N | N | P (run in turn) | N | P (`--placement`: pipeline or in turn, by a startup probe; the CPU part is the bottleneck on floki) | 5.4 |
| MoE experts on the CPU beside a GPU | P (`cpu_offload_gb`: weights over UVA) | N | N | Y (`--n-cpu-moe`) | Y | Y (`--cpu-moe`, `--n-cpu-moe`, auto; Vulkan and CUDA; Vulkan prompt steps stream experts to the GPU) | 5.4 |
| MoE experts streamed from SSD | N | N | N | N (mmap) | Y | Y (CPU) | 5.8 |
| NPU backends | P | Y (Ascend) | N | Y (CANN, OpenVINO, Hexagon) | N | P (Intel NPU through OpenVINO, prefill only) | 5.7 |
| GPU backends | CUDA, ROCm, XPU, TPU | CUDA, ROCm, XPU, TPU, MPS | CUDA | CUDA, HIP, Metal, Vulkan, SYCL, … | Metal, CUDA, ROCm | Vulkan, CUDA, HIP (built, untested on AMD) | 5.2, 5.5 |
| Real CPU inference | P | P (AMX) | N | Y | N (reference only) | Y | 3.2, 4 |
| Ternary / BitNet | N | N | N | Y (TQ1_0/TQ2_0) | N | Y | |
| OS | Linux; macOS (CPU, experimental) | Linux; macOS (MLX) | Linux (Windows deprecated since 0.18) | Linux, macOS, Windows, BSD | macOS, Linux | Linux, Windows, macOS (CPU), FreeBSD, illumos | 4 |
| Engine restart with HTTP up | N | N | N | N | N | Y | |
| Deterministic simulation, fault injection | N | N | N | N | N | Y | |
| Bounded queue, connection cap, slow-client isolation | P | P | P | P | N | Y | |
| Capability eval harness | P (lm-eval) | P | P | P (perplexity) | Y | Y (logprob vectors, MMLU/GSM8K subsets) | 1.8 |
| Activation steering | N | N | N | Y (control vectors) | Y | Y (control vectors, CPU) | 3.16 |
| Encrypted inference (FHE: requests the server cannot read) | N | N | N | N | N | N | 6 |

### Models davros cannot run yet

From the loader (`src/core/gguf_loader.c` `k_supported_archs`, `k_refused_archs`,
`gguf_arch_check`) and the models report §1.1. Each row names the building block (models
report §2.1) or plan item that adds it.

| Model family | Today | Blocks |
|---|---|---|
| Llama 3.1–3.3 | runs (RoPE frequency factors since 2026-11-15; wikitext PPL at 12288 tokens matches llama.cpp) | |
| Llama 4 | runs on the CPU (2026-11-30: chunked and NoPE attention, interleaved experts; greedy ids equal llama.cpp's on tiny random checkpoints; Q4_0, Q4_1 and IQ routed experts are refused at load) | GPU path; a real Scout check |
| Mistral 7B v0.1 | runs; its 4096-token sliding window applied from the GGUF key or `config.json` (2026-12-03) | |
| Mixtral | runs (2026-11-16; Mixtral-8x7B-Instruct Q4_K_M wikitext PPL 5.0864, llama.cpp 5.0870); `--parallel` batched since 2026-11-16 | |
| Qwen2-MoE, OLMoE, Granite-MoE, PhiMoE | run on the CPU (2026-12-03; wikitext PPL within 0.35% of llama.cpp, PhiMoE with its published routing: 1.79 against llama.cpp's 3.28) | GPU path |
| MiniMax-M2 | checked against a fixture only: its runnable quant is a split GGUF (5.9) and its small quants use expert types without a dot | split GGUF; IQ expert dots |
| Gemma 2/3 | runs on the CPU (2026-11-21; wikitext PPL +0.09% / +0.28% of llama.cpp); Gemma 3 on Vulkan and CUDA (2026-12-12, row 5-13; test_vk_model and test_cu_model pass on gemma-3-1b); Gemma 2 on Vulkan and CUDA (2026-12-22, row 5-13: its attention soft-cap; greedy text equals the CPU's; chat-wrapped KL against llama.cpp's CPU base 6.4e-4 CUDA and 6.5e-4 Vulkan, llama.cpp's own GPU 6.6e-4 and 8.7e-4) | |
| Gemma 1, Gemma 4 E2B/E4B | run on the CPU (2026-12-03; Gemma 4 Q8_0 wikitext PPL +0.14% to +0.68% of llama.cpp by host, BF16 +0.08%) | GPU path; Gemma 4's tool-call and thinking syntax (3.10) |
| Gemma 4 31B and 26B-A4B | run on the CPU (2026-12-06: per-layer KV heads, V from K, the 26B-A4B's routed experts beside a dense FFN; tiny random checkpoints match transformers fp32 and llama.cpp; the real files answer chat as llama.cpp does; --fit, --fit-measure and --expert-stream refuse the MoE; 2026-12-07: each layer's KV holds its own heads at its own width, the 31B 3840 to 1760 KiB a token in F32, row 5-148) | GPU path; a sliding layer holding only its window (row 5-168) |
| Gemma 3n | runs on the CPU (2026-12-06, row 5-104; E2B Q8_0 chat as llama.cpp, 0.0016 mean KL) | the GPU path; vision and audio; E4B not checked |
| Phi-3/3.5/4-mini | runs on the CPU (2026-11-21; PPL -0.47% / -0.15%) | GPU path |
| Phi-2 | runs on the CPU (2026-12-03; F16 PPL +0.03%) | GPU path |
| Command-R, Cohere2, Granite 3.x, OLMo 2, SmolLM3, Falcon (the 7B layout), StarCoder2 | run on the CPU (2026-12-03; each within llama.cpp's wikitext PPL, the numbers in the CHANGELOG); StarCoder2's 4096-token window is not applied, as in llama.cpp. SmolLM3 also on Vulkan and CUDA (2026-12-22, row 5-13: its NoPE layers; greedy text equals the CPU's, chat-wrapped KL against llama.cpp's CPU base 6.9e-4 CUDA and 9.9e-4 Vulkan, below llama.cpp's own GPU KL of 1.0e-3 and 1.5e-3) | GPU path for the rest; StarCoder2's window (5.9) |
| GPT-OSS 20B/120B | runs on the CPU (2026-11-21; MXFP4 experts, sinks, sliding window; PPL +0.27% at 256-token chunks, +0.63% / -1.7% at 512 / 1024); on Vulkan and CUDA (2026-12-12, row 5-13; greedy text equals the CPU's with `--n-cpu-moe 16` on an 8 GB RTX) | beside the MoE split on Vulkan (5-222); the CUDA split's speed (5-223, 5-224) |
| DeepSeek-V2 (full), V3, R1, Kimi-K2, and any current conversion of V2-Lite | runs on the CPU (2026-11-30: absorbed MLA, query LoRA, V3 routing; V2-Lite PPL 9.729 vs llama.cpp 9.742, GigaChat3.1 10.012 vs 9.996) | B15 FP8, `deepseek-v3`/`kimi-k2` pre-tokenizers, CPU expert offload for 671B (B14c, the nextn layer as a draft, done 2026-12-11, 3.7) |
| DeepSeek-V3.2 and V4 Flash/PRO/V4.1 (sparse attention, hyper-connections, Engram) | refused | ds4 report §2; after B14 (5.9) |
| GLM-4.5/4.6, GLM 5.x | GLM-4.7-Flash runs on the CPU (2026-11-30); the rest refused | B11, B13, B14a; DSA and KDA layers for GLM 5 (5.9) |
| Qwen3.5/3.6 | runs in any quant on the CPU, one request at a time (2026-11-30: Qwen3.5-0.8B Q8_0 PPL +0.08%, Q4_K_M +0.02%; max RSS 831 MiB for the 774 MiB Q8_0 file, 1277 MiB for the 1221 MiB 2B Q4_K_M) | batched rows, GPU path |
| Qwen3-Next, Qwen3.5-MoE | run on the CPU (2026-12-04, row 5-69) | GPU path |
| Qwen4, Qwen3.8-Flash-Next (`qwen4exp`) | runs on the CPU (2026-12-09, row 5-191: hyper-connections, the n-gram embedding, the per-layer embedding; Qwen4-35B-A3B Q4_K_M PPL 6.550 against llama.cpp's 6.536-6.551 by configuration; since 2026-12-12 (row 5-203) the sparse-attention indexer runs and --ctx-size and the memory sizer set the context: KL 0.0159 against llama.cpp's 0.0158 on 5 chunks of 8192) | GPU: CUDA whole (2026-12-17, row 5-231), and CUDA and Vulkan as the MoE split and Vulkan whole (2026-12-18: KL 0.0274 on 40 x 512 on an RTX 3070 Ti's Vulkan with every routed expert on the CPU); still refused on the GPU: the MTP block as a draft, a layer split between the CPU and a GPU |
| NVIDIA Nemotron-H (`nemotron_h_moe`, e.g. Nemotron-3.5-Bolt-74B-A9B-24GB) | runs on the CPU, one request at a time (2026-11-17: greedy ids equal llama.cpp's, wikitext-2 PPL 5.8403 against 5.8368; floki 12 threads decode 6.34 tok/s against 6.88, prefill 9.35 against 14.63) | GPU path; batching (3.1); a multi-token IQ2_XXS expert kernel for prefill |
| Mamba-2 alone, Falcon-H1, Granite-4 hybrid, Jamba | run on the CPU (2026-12-03; PPL +0.06%, -0.03%, -0.01%, +0.13% of llama.cpp) | GPU path |
| Zamba2, RWKV, LFM2 | refused | their own layer schedules on the Mamba-2 mixer (B17 done for Nemotron-H), B18, short-conv |
| BERT, bge, nomic-bert, Qwen3-Embedding | run on the CPU for `/v1/embeddings` (2026-11-21; cosine >= 0.9996 against llama-embedding) | |
| ModernBERT (embeddings, rerankers, laya decision models) | runs on the CPU (2026-11-25; within 6e-7 / 3e-6 / 1.3e-5 of llama.cpp `-fa off`) | GPU path |
| NeoBERT, EuroBERT encoders | run on the CPU for `/v1/embeddings` (2026-12-07, row 5-88; within 2e-7 of transformers float32) | the GPU path (row 5-170) |
| Vision-language (Qwen2.5/3-VL, Gemma 3, Pixtral, LLaVA via `mmproj`) | only the old vision path, which has to be rewritten | B21 |
| Whisper and audio models | no | B22 |
| NVFP4 checkpoints; FP8 and 4-bit kernels (FP8 loads as F16, AWQ/GPTQ as Q4_0/Q5_0/Q8_0); AWQ/GPTQ MoE experts | no (Hugging Face directories, FP8, AWQ and GPTQ load since 2026-11-30) | 5.10 |
| GGUF quants without a fused kernel (IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_M; IQ4_XS, IQ4_NL, IQ1_S experts and TQ1_0 have native kernels since 2026-12-04) | load as F32 copies (4–8× the memory); BF16 stays BF16 since 2026-11-30 (DeepSeek-V2 attention still widens it); Q4_0, Q4_1, Q5_K, Q3_K and Q2_K run natively since 2026-11-21 (Qwen2.5-0.5B Q4_0 on floki 38 → 134 tok/s) | B23 |
| ARM | NEON dotprod kernels for every legacy and k-quant since 2026-11-21 (wixa Qwen2.5-0.5B Q4_0 11 → 63 tok/s); i8mm prompt tiles for Q8_0, Q4_0 and Q5_0 since 2026-12-04, checked at run time; clang builds take `-mcpu=native` | SVE |
| On the GPU: Mamba and Nemotron-H, Granite-MoE, IQ quants, Gemma 3n, Phi, Llama 4, LFM2-MoE | refused by `vk_model_supported` and `cu_model_supported` (dense F32/F16/Q8_0/Q4_K/Q6_K, and Q4_0/Q4_1/Q5_x/Q3_K/Q2_K converted to Q8_0 at upload; Qwen3, routed-expert MoE, Gemma 3 and GPT-OSS run, the last two since 2026-12-12; Qwen3.5/3.6 dense and MoE and Qwen4 run on both modules, whole and as the MoE split, since 2026-12-18, but not split by layers between the CPU and a GPU; SmolLM3, Gemma 2 and Gemma 4 since 2026-12-21; Granite 3.x and MLA with DeepSeek-V3 routing (DeepSeek-V2/V3, Kimi, GLM-4.7-Flash, GigaChat 3) since 2026-12-23, in the absorbed layout: the legacy fused layout, tensor parallel and MLA KV export stay on the CPU) | 5.2 (rows 5-13, 5-271, 5-293, 5-294, 5-295) |

ds4 runs four families in seven fixed shapes, all MoE models with 42 GiB or more of resident
weights (ds4 report §2).
It runs nothing davros runs today. davros, once 5.9 lands, should run ds4's models as well.

### What davros does not cover yet, and where each is planned

Everything below is missing today (2026-11-24); the right column is the plan item that adds
it. "Not planned" is a decision, not a gap in this list.

| Missing | Plan |
|---|---|
| Apple Metal; Intel SYCL/Level Zero; a run of the HIP backend on AMD hardware (built 2026-11-26, untested) | 5.3, 5.5, 5.14 |
| NPUs (Intel OpenVINO, AMD XDNA, Apple ANE) | 5.7 |
| Several GPUs per model (layers over devices, tensor parallel); multi-host tensor parallel | 5.6 |
| macOS on x86-64 and the M4 serving gap (arm64 builds and passes, 2026-11-27) | Stage 4 items 1, 5 |
| DeepSeek-V3.2/V4, GLM-4.5/4.6 and 5.x, Qwen3-Next, Qwen3.5-MoE | 5.9 (the cannot-run table above names each block) |
| Zamba2, RWKV, LFM2 | 5.9 (B17, B18) |
| Vision on `mmproj`; Whisper and audio | 5.16, 3.24 |
| FP8, NVFP4, AWQ, GPTQ checkpoints; native IQ kernels; quantized KV on the GPU | 5.15 |
| Mamba, encoders on the GPU | 5.14 |
| Gemma 2, 3n and 4 (26B and E2B/E4B), Phi, Llama 4, Mamba and Nemotron-H on the GPU (GPT-OSS and Gemma 3 run there since 2026-12-12, Gemma 4 31B since 2026-12-14, Qwen3.5/3.6 and Qwen4 since 2026-12-18) | 5.2 (rows 5-13, 5-243) |
| The REPL on a GPU `--device` (the CLI's `--prompt` runs there since 2026-12-11) | 5.2 (row 5-225) |
| EAGLE-3, DFlash 2 and DSpark drafts, and a draft on Vulkan (MTP and nextn drafts done 2026-12-11, DFlash on the CPU 2026-12-21, beside GPU parts on request 2026-12-22, on the CUDA part 2026-12-23) | 3.7 (rows 5-200, 3-113, 3-134) |
| Audio endpoints (`/v1/rerank` and `/v1/systemone` done 2026-11-25) | 3.24 |
| HTTP keep-alive; a bind address for HTTPS off-host | 3.20 |
| OTLP traces | 3.26 |
| `davros eval` (capability regression harness); context-length speed sweep | 1.8, 1.9 |
| A routing-fixed MoE measurement; MoE priors fitted per model (`--fit-measure` and MoE in `--fit` done 2026-11-26) | 5.17 |
| Encrypted inference (FHE): requests, activations and answers the server cannot read | Stage 6 |
| Image generation; prefill/decode disaggregation across machines; TPUs; expert parallel | not planned |

## Done

| Commit | Change |
|---|---|
| `7f5de79` | Rename to davros (binary, `DAVROS_*` env, paths, metrics, docs, Codeberg update/install source) |
| `18e05b8` | ARM dotprod tier ignored `--simd scalar`; AVX/AVX-512 used without checking that the OS enabled them (XGETBV) |
| `b088753` | Security: one request with a deeply nested `chat_template` crashed the server (stack overflow) |
| `310bd71` | Non-async-signal-safe calls in the forked agent-command child; racy lazy init of the LUT tables |
| `9bb2ec2` | libxtc P0: submodule, per-variant build, runtime settings |
| `3bd65cd` | libxtc P1+P2: HTTP on fibers, supervised engine proc, device worker; `--client-timeout`, `--max-connections` |
| `ab33a33` | libxtc P3: engine restart with HTTP up, fault containment, `--step-timeout`, `/ready`, stall watchdog |

## Order of work

Each item keeps the definition of done (`docs/ai/engineering-rules.md`): `make
release/test/debug` green with gcc and clang, golden "Paris", no tok/s regression measured on a
quiet host, and the e2e scripts and `make check-dst` passing. Stage and item numbers are stable
references: code, tests and reports cite them (for example "ROADMAP Stage 1.7"). New items get
new numbers rather than renumbering old ones.

The stages run in parallel where they touch different files. When two items compete for the
same week, take the one that comes first in [Priorities](#priorities).

### Priorities

Placing work across devices comes first (owner, 2026-11-15). It is the claim no competitor
makes: every engine compared runs a model on one kind of device and leaves the others idle.
After it, the order follows the measured gaps.

1. **Placement across CPU, GPU and NPU** (5.4, 5.7), with what it needs first: reentrancy
   (1.5), the backend vtable (5.1) and one device-worker protocol (2.9). (**first pass
   2026-11-16**: one device thread per device, a two-group CPU+GPU layer pipeline, data mode
   and `--placement auto`. Qwen2.5-7B Q8_0 on floki serves 2.6-3.3x the CPU alone; the GPU is
   18-26% busy because the CPU's layers bound the step. Data mode ties the GPU alone on the
   RTX for SmolLM2-1.7B. Next: the split point per request count, overlap the CPU's attention
   (and the MoE split's host experts with the other group's GPU segments), and a host where the
   GPU is the slower side. (MoE split first pass 2026-12-02: Qwen3-30B-A3B on an 8 GB RTX serves
   1.17x llama.cpp's best `--n-cpu-moe` at c16 and 0.80x at c1.))
2. **Batched GPU decode** (5.2). (**first pass done 2026-11-16**, 4ce6864: on the RTX 3070 Ti,
   16 requests 36.3 -> 18.5 ms per step, serving c16 700 -> 1410 tok/s; to re-measure against
   the CUDA engines on the L4.) Before: davros served half of what the CUDA engines serve at 16
   requests on the L4. (**2026-11-17**, 816764c .. 5dec31e: the gap between GPU steps was the
   sessions' sampling, run one after another on the device thread; they now sample in
   parallel on the idle SIMD pool when the whole model is on one device. RTX 3070 Ti, 16
   requests: gap 7.4-10.2 -> 3.1-3.7 ms, GPU busy 81 -> 91-94%. Splitting a step so half
   samples while half runs measured as a loss; `vkQueueSubmit` is 65 us when the host is
   quiet. `DAVROS_STEP_TRACE` times a step's host work.) (**2026-11-20**: top-p 1.4-2.5x faster
   with the same tokens; RTX gap 3.3 -> 1.5-2.5 ms. On the L4 the GPU is 92-94% busy at c16 and
   the host is about 2 ms of a 28 ms step, so the remaining c16 gap to the CUDA engines is GPU
   kernel time (mixed steps: the prompt GEMM), and the L4's driver exports no pollable fence,
   so a module-side waiter thread signals one. The c16 TTFT p99 is the first burst's prefill
   time: admission order cannot lower it, faster prefill can.)
3. **The scheduler core** (3.3a–c, 3.6). Paged KV, block prefix cache and preemption, with a
   token-budget step. Every serving feature after this sits on it. (**Done 2026-11-17 for the
   CPU dense/GQA path**: SmolLM2-1.7B at `--parallel 32` serves 6-12% more and peak RSS at c1
   drops 7.1 to 2.7 GB; a shared 1000-token prompt at c16 50.9 to 76.6 tok/s. Qwen3 and
   `--kv-offload` joined the pool 2026-11-18. Open: device parts on the pool, and the c32 TTFT
   tail.)
4. **Batched forward for every architecture** (3.1). (**MoE and QK-norm done 2026-11-16**:
   Qwen3, Mixtral and Qwen3-MoE serve `--parallel` batched; **MLA and Mamba 2026-11-18**.)
   Qwen3.5's linear attention and the Nemotron-H hybrid stack still serve one request at a time.
5. **Model coverage** (5.9): Gemma, Phi, GPT-OSS
   and embeddings, then DeepSeek-V3 and newer. (**2026-11-21**: Gemma 2/3, Phi-3/3.5/4-mini,
   GPT-OSS (MXFP4), BERT/nomic-bert and Qwen3-Embedding on the CPU, perplexity within 0.5% of
   llama.cpp except GPT-OSS at 512/1024-token chunks; `/v1/embeddings` and `--embed`. Open:
   DeepSeek-V3, Gemma 1/3n, PhiMoE, GPU paths for these families, embeddings batched with other
   work.)
6. **API surface** (3.4, 3.5, 3.10, 3.12): embeddings, reasoning, Responses and Anthropic
   Messages. (`logprobs`, `n`, `logit_bias` done 2026-11-16; tools and JSON schema done
   2026-11-17.)
7. **CPU kernels** (3.2): Q8_0 decode from weights repacked for AMX/VNNI (the remaining
   short-context gap on the Xeon), the pool's idle time between 128-row dispatches (an xtc_par
   A/B), and NEON for the IQ formats. (Tiled prompt attention and NEON Q4_0/Q5_0 done
   2026-12-02.)
8. **Platforms** (Stage 4).
9. **Encrypted inference** (Stage 6, owner 2026-12-01): starts at the v1 tag (owner, 2026-12-09;
   before that, once every planned item of Stages 1 to 5 was finished). The ten rows waiting on
   hardware not yet acquired may land after it starts. Then the design note and the FHE library
   choice (6.0, 6.1) first, and correctness on the CPU (6.4) before any rented GPU time.

### Benchmark hosts

"Fastest" and "most resource-efficient" are claimed per host class, against the engines that
run there, with the same client and workload (`tools/bench_serve.py`). Each class has a
reference host that every comparison reruns on, so the numbers stay comparable over time.

| Class | Reference host | Compared against | Why |
|---|---|---|---|
| Server CPU | EC2 c7i.8xlarge (Xeon 8488C, AMX); later c7a (AMD) and c8g (Graviton) of the same size | llama.cpp, vLLM CPU, SGLang CPU | the baseline already measured three times; AMD and ARM keep the kernels honest |
| Datacenter GPU | EC2 g6.xlarge (L4 24 GB); g6e.xlarge (L40S 48 GB) for 7B+ | vLLM, SGLang, TensorRT-LLM, llama.cpp | the CUDA engines' home ground |
| Several GPUs | EC2 g6e.12xlarge (4× L40S) | vLLM, SGLang and TensorRT-LLM with tensor parallel; ds4 | ds4's tested setup is four or eight L40S cards (`docs/CUDA_MULTI_GPU.md`), so this is the one place a ds4 comparison on its own models is possible without Apple hardware |
| Mixed CPU + GPU, model larger than VRAM | floki (i7-12800H, 62 GB, RTX 3070 Ti 8 GB) | llama.cpp `-ngl` and `--n-cpu-moe`, vLLM `cpu_offload_gb` | the case placement (5.4) exists for: a consumer machine with a small GPU |
| Laptop with an NPU | wixi (Core Ultra 7 258V: Arc 140V and NPU) | llama.cpp with its OpenVINO backend | all three kinds of processor in one machine; WSL2 today, needs native Linux for the NPU |
| Apple Silicon | none yet; EC2 mac-m4pro.metal (48 GB) has too little memory for ds4's smallest model (42 GiB resident) | llama.cpp Metal, ds4, vLLM and SGLang on MLX | after Metal (5.3); a 64 GB or larger Mac is needed for ds4 |

Rules for every run (from the 2026-11-12 lessons): interleave the engines, at least two rounds,
fresh prompts per round, report mean and spread, record the host's governor and turbo state,
and keep raw data under `benchmark_results/`. "Resource-efficient" is measured with each run:
tokens per second per device busy share, peak RSS and VRAM, and joules per token where the
host exposes energy counters (RAPL on the Intel hosts, `nvidia-smi` power on the GPUs).

### Stage 1: Correctness before features

Wrong output without an error comes first; it also gives every later backend a trustworthy CPU
reference.

1. (**done 2026-11-10**, merge `c26eb67`; Q8_0 decode 151 → 286 tok/s on SmolLM2-135M)
   Loader checks: refuse unknown architectures and tensors, check shapes, honour `key_length`
   (head size ≠ dim/heads), detect Q2_0 group-64 vs group-128 from tensor sizes instead of
   assuming PrismML's layout, fix the MoE dequant fallback that reads IQ bytes as floats, use
   the Q8_0/Q5 integer kernels in the generic loader. (models §5 step 0a)
2. (**done 2026-11-10**: all 15 llama.cpp test vocabularies encode its 46 strings exactly, 5-30x
   faster; `tests/test_tokenizer_vocab.c`)
   Tokenizers: SentencePiece and WordPiece paths, unknown pre-tokenizer names; llama.cpp's vocab
   tests as unit tests. Llama-2/Mistral/Gemma/Phi-3/BERT match llama.cpp on 1 of 46 strings
   today. (models §1.6, step 0b)
3. (**done 2026-11-10**: 72 of 72 templates Jinja2 itself renders are byte-identical; the
   corpus and Jinja2's renderings are vendored as `tests/test_chat_template_corpus.c`)
   Jinja: davros rendered 46 of llama.cpp's 75 reference templates correctly (gpt-oss, Gemma 4
   and Kimi-K2 failed); use the corpus as tests. (models §1.7, step 0c) Passing `tools` and
   `tool_calls` to the template through `chat_template_render()` belongs to item 3.4 (tools
   need an output parser too; until then `tools` gets 400). Content parts: all text parts
   reach the model, joined with "\n" as vLLM does (2026-11-10).
4. (**done 2026-11-10**, merge `d4d0de8`, plus crafted-file refusals from its review)
   Portability Phase 0 leftovers: GGUF magic/fields read as little-endian with a clear refusal on
   big-endian hosts, IQ byte aliasing, MinGW thread-local, aligned alloc in the LUT kernel,
   `__builtin_*` cleanup. (portability §5 Phase 0)
5. (**done 2026-11-15**, 8333b96) Reentrancy: forward-pass scratch per RunState or per thread
   (`memory/thread_buf.h`), so two device threads or two engines can run forward passes at once
   (`tests/test_forward_reentrant.c`, TSan clean). Found on the way: top-p sampling was greedy
   for vocabularies over 200000 (Qwen3.5). (models §1.12)
6. (**done 2026-11-10**) Reject request fields davros knows but does not implement (`n` > 1, `logprobs`, `tools`,
   `response_format.type = json_schema`, `logit_bias`, unknown `stream_options` keys) with 400
   naming the field; unknown keys stay ignored. Today `json_schema` silently falls back to free
   text. (scope §6 1.6; S)
7. (**done 2026-11-10**) Deterministic seed: without a request `seed`, derive it from the
   request id instead of the clock, and report the seed used (`X-Davros-Seed`).
   Prerequisite for simulation testing. (scope §6 1.7; S)

8. Capability regression harness (from ds4 §4.14): `davros eval` with fixed subsets of
   public question sets and graded traces, plus top-logprob vectors per model family compared
   against llama.cpp or Hugging Face references. It catches tokenizer, template and kernel
   drift that perplexity and the golden answer miss. Each new family in 5.9 lands with its
   vectors. (M) (**done 2026-12-02**, [docs/EVAL.md](EVAL.md),
   [report](reports/eval-2026-11-29.md): `davros eval --eval-vectors` against llama.cpp's
   top-logprob vectors for 16 models, `make check-eval` (fixtures matched to model files by a
   head hash; exit 2 when nothing was checked); MMLU and GSM8K 100-question subsets graded
   through the chat API with McNemar tests (`tools/eval_sets.py`). The SmolLM2 fixtures gate the
   matrix on a 3.6k-token recall case with limits from davros's spread over four hosts: a
   one-ulp RMSNorm change passes, a RoPE base off by 5% fails. Open: the same long case and
   host-spread limits for the other 14 fixtures (wave 8 row 1-03); references from Hugging Face
   transformers where llama.cpp cannot run a family.)
   (**2026-12-12**, row 1-01: the Qwen3-30B-A3B fixture failed with gcc builds on every host,
   not on floki only: a 1e-7 gcc/clang rounding difference in layer 0's MoE output flips
   near-tie expert picks on two unicode rows, where llama.cpp's own repack A/A reaches 0.469 KL.
   The fixture leaves out its 2 largest-KL rows; a top-k renormalization plant still fails it.)
9. Context-frontier speed sweep (ds4 §4.15): prefill per added interval and a fixed greedy
   probe at each context length, written as CSV next to `tools/bench_serve.py` output, so
   long-context decay is measured. (S) (**done 2026-12-02**: `tools/frontier.py`. It found the
   CPU's prompt attention reading each row's whole KV: Qwen2.5-7B Q8_0 prefill falls from 34.7
   tok/s at 1k to 9.4 at 16k and 4.8 at 24k, against llama.cpp's 33.1, 19.3 and 16.2; the tiled
   prompt attention of 3.2 is the fix.) (**2026-12-04 re-run**, after the tiled prompt attention
   (3.2), on an EC2 c7i 8488C at 8 threads against llama.cpp 7d7f028, both on cpus 0-7: Qwen2.5-7B
   Q8_0 prefill 162 tok/s at 1k, 46 at 16k and 20 at 32k, against llama.cpp's 98, 43 and 27; davros
   leads to 16k and trails at 32k, where decode is 2.4 against 3.8 tok/s;
   [report](reports/frontier-qwen7b-2026-12-04.md). The 2026-12-02 figures were taken on floki at 6
   threads, so this is a new baseline, not an A/B.) (**2026-12-06**, row 1-07: prompt attention
   blocks by query count and decode reads each KV row once per query-head group, on the generic
   attention path (Llama, Qwen2.5, Mistral, Qwen3-1.7B/8B/14B); the same c7i and settings:
   Qwen2.5-7B Q8_0 at 32k prefills 32.1 tok/s and decodes 4.79, against llama.cpp's 26.5 and 3.73,
   and leads at every frontier; same bits. Many threads: a 128 MiB per-pool score scratch keeps
   RSS at master's; at 96 threads the 32k chunk is +2.8% on master and 4k at 48 threads -3%, named
   in the commit.)

Status 2026-12-02: items 1–9 merged.

(**2026-12-12**, row 1-21: libFuzzer harnesses for the parsers that read untrusted input, in
`tests/fuzz/` (`make fuzz CC=clang`): the GGUF loader, the HTTP request head, request-body JSON,
chat templates with messages and tools, the GBNF, regex, choice and JSON-schema compilers, the
tool-call parsers in all 21 formats and the pre-tokenizer. `make test` replays each corpus.
Campaigns of 21 hours in all found 10 bugs, each fixed with its reproducer: an out-of-bounds read
and free on a GGUF header count, an unbounded 4.8 GB allocation from `block_count`, a leaked
refused header, undefined behaviour on a NaN LM-head weight, an unauthenticated HTTP request-line
overread, and five tool-call parses that depended on how the reply was split into pieces. Open:
the Ollama parser in the JSON harness (1-41), a grammar step that can take 2.3 s (1-42),
timing-bound unit tests on loaded hosts (1-43).)
(**2026-12-10**, row 1-25: the engines survey
([llm-engines-survey.md](research/llm-engines-survey.md)) is re-read at each engine's latest tag,
with ik_llama.cpp, KTransformers, mistral.rs, ExLlamaV3 and MLX-LM added and a feature matrix
whose every cell cites a file and line at its tag.)
(**2026-12-10**, row 1-22: `tools/bench_serve.py --prompt-set agent` drives a server with an
editor agent's traffic: seeded multi-turn sessions over a 10k-40k token shared prefix (system
prompt, four tools, earlier calls and results), each returning turn wanting one tool call, with
TTFT over returning turns, cold first turns apart, decode tok/s, the share of correct first calls
and the share of prompt tokens cached. A trial on arnold against llama.cpp
([report](reports/agent-bench-trial-2026-12-10.md)) is labelled a trial; the identical-config runs
are on the v1 release candidate.)

### Stage 2: libxtc everywhere (design P0–P6)

davros is a libxtc program. Items 1–7 put the server on libxtc. Items 8–15 finish the job:
every davros mode runs as a libxtc app, every remaining thread and lock is replaced or
justified by a measurement, and every libxtc facility that fits a davros job is used. Where
libxtc lacks something, the gap goes upstream as a report (`/scratch/davros/libxtc-reports/`) and davros
waits for the fix rather than building its own (decision log 2026-11-11).

1. P0 (**done 2026-11-09**; pin moved to 2.2.0 on 2026-11-18): libxtc as a submodule pinned to `v2.1.2`, built per variant;
   `xtc_app` skeleton; no behaviour change.
2. P1+P2 (one release, **done 2026-11-09**): HTTP on fibers with read deadlines and a
   connection cap; one supervised `engine` proc that replaces `generation_mutex`, `GenQueue`,
   `CancelState` and the scheduler lock; the SIMD pool stays a pinned spin pool driven by a
   device thread.
3. P3 (**done 2026-11-10**): supervision with defined restart semantics (running jobs get a
   retryable 503, queued jobs keep their place, prefix caches reset, HTTP stays up), fault
   containment per connection, `/ready`, `--step-timeout` hang watchdog, stall watchdog. No
   surveyed engine restarts its core; vLLM's contract is "restart the process".
4. (**done 2026-11-10**) Serving metrics (scope §3.4): TTFT, inter-token latency,
   end-to-end, queue time as histograms; running/waiting, KV use, prefix hits, step time,
   rows per step, rejections, engine mailbox depth. (scope 2.7; S) (**2026-12-02**: prefill
   time as `davros_request_prefill_time_seconds`, once per generation request; preemptions are
   `davros_preemptions_total`.) Open: the check that `vllm bench serve` percentiles match the
   histograms within one bucket on a quiet host.
5. (**2026-11-19**: on libxtc 2.2.0's external completions, the real device workers and the GPU
   fence path are under the simulation; `EngineDeviceOps` is gone.) (**done 2026-11-10**:
   `make check-dst`, `make check-dst-bugs`, ctest `dst_engine` with
   `-DDAVROS_DST=ON`, in CI; the first sweep found a lost-admission bug in P3) Deterministic
   simulation of the engine (scope §4.4, 2.5): a simulation-safe fake device,
   fake request procs, buggify sites in `engine.c`, end-of-run invariants (one terminal message
   per admitted job, units back to 0, FIFO grants, no double free, deadlines honoured),
   planted bugs each caught within 200 seeds, `make check-dst`. Lands before the Stage 3
   scheduler rewrite (paged KV, preemption) it protects. (M)
6. (**done 2026-11-11**) Injection points at the engine's decision sites
   (`davros.engine.admit`, `.grant`, `.deliver`, `.recover`), each also an `xtc_sim` buggify
   site the simulation turns on in about half its runs; with them on it found two liveness
   bugs (a refused device submit was retried only on the next message; an undelivered-job
   count could be stale after a restart). `davros.device.before_run` on the device thread
   (2026-11-12). (S)
7. (**done 2026-11-11**, `--debug-endpoints`) `GET /debug/procs`, `/debug/loops`,
   `/debug/tail` (dial9 trace), `/debug/dump`; `/debug/runtime` and the gpu-fence proc
   (2026-11-12). libxtc's crash dump on abort (2026-11-12: the crash handler keeps SIGABRT
   next to the fault guard; since libxtc 2.2.0 a fault on a device or SIMD thread dumps too,
   report 02).
   (2026-11-18: every proc named and request procs labelled with their request id in
   `/debug/procs`, device threads named in traces, U3-U5.) (**2026-12-02**: `--trace-requests`
   records each request's path (admission, start, its own engine's steps, done) from libxtc's
   tail ring, served by `GET /debug/trace?id=` with `--trace-requests` or `--debug-endpoints`;
   no request text; off by default at the cost of one relaxed load per event site.)

8. (**done 2026-12-02**: every CLI mode runs as an `xtc_app` with the supervised engine,
   `cli_app.c`; `--calibrate` and the first-run calibration on it in 1deac57c, the placement
   probe on the blocking pool in c3d213f3; checked 2026-12-05 on 9bdfc912: golden_regression
   and the e2e suites pass, the REPL, `/agent`, `--perplexity`, `--remote-layers`, the
   converters and `--calibrate` included. Ctrl-C stops a prefill at the next 128-row chunk:
   0.1-1.1 s at one thread on AVX2, 5-6 s on an AVX-only Xeon, row 2-32. The CLI on a GPU is
   5.2's, row 5-11, done 2026-12-11 for `--prompt`.) **One runtime for every mode.** The CLI's
   one-shot generation, the REPL,
   `/agent`, `--perplexity`, `--calibrate`, `--remote-layers` and the vision path run as an
   `xtc_app` with a supervised engine, the same engine proc and device worker the server
   uses. One code path removes the duplicate generation loops and gives the CLI crash
   containment, deadlines and the simulation. Done when `main.c` has a single generation path
   through the engine and the golden and e2e tests pass in every mode. (M)
9. **Every device thread behind one device-worker protocol.** The SIMD pool, the Vulkan device,
   and later Metal, CUDA and the NPU are each a `device_worker` with the same hand-off
   (`xtc_notify`) and completion (`xtc_dispatch` back to the engine loop, or a fence proc
   where the device exports one). Fence-less runtimes (CUDA, HIP, Metal, Level Zero,
   OpenVINO) complete through a waiter thread that resolves an `xtc_future`, as the models
   report §3.1 describes. (M, with 5.1)
   (**2026-12-10**, row 2-09: the OpenVINO prefill chunk's wait runs through `DvHost.wait_offload`
   on libxtc's blocking pool, as CUDA's does, Windows included: on wini the device thread is busy
   5.1 ms a chunk instead of 31.3, with the prompt time unchanged; no ABI change.)
10. **The SIMD pool on libxtc where measurement allows.** The pool's spin barrier takes 12–13%
    of decode on the CPU and is the reason a shared core costs 95% of throughput (3.11). Try
    libxtc's `xtc_barrier` and `xtc_notify` for the barrier and parking, and work split into
    more chunks than threads; keep whichever is faster on the A/B, and report the gap if
    libxtc's primitive loses. (M) (**done 2026-11-22**: chunk claims, 8 per thread; a join gate
    so a dispatch waits only for workers that joined; a 300 us poll, 50 us for 1 s after a
    thread sees it lost its core; then a park on a per-worker `xtc_notify`. `xtc_barrier`
    measured 10x slower (no spin phase, a mutex and condvar per arrival): libxtc 21.1. Quiet
    decode on floki, 6 rounds: 4 threads master 25.32 against 25.62 tok/s, 8 threads 29.09
    against 30.44. BitNet b1.58 2B decode 11.68 to 16.17 tok/s at 8 threads on floki.)
    (**2026-12-26**: with libxtc v2026.12.25 one pool thread that keeps losing its core shortens
    every thread's poll (`contended_pool`; libxtc report 43), as 2.6 did. On a Xeon 8488C,
    SmolLM2-1.7B Q8_0 decode against the per-thread form: +1.1% with a busy loop on one of 8
    pool cores (24 rounds) and +2.5% with one on each of the eight (8 rounds); no difference
    shown on a quiet host or with a 2 ms stray burst, at about 1% resolution. One untuned EC2
    host; not measured while serving.)
11. **Pinning and NUMA through libxtc.** Device and pool threads placed with
    `xtc_numa_node_of_cpu` and libxtc's thread affinity (`__os_thread_set_affinity` exists in
    the uninstalled `os_thread.h`; ask for a public call alongside U6); one engine per node for
    `--engines N` (3.9). (S once the public call exists) (**2026-11-22**: still no public
    affinity call in libxtc main; `thread_mask.c` unchanged; blocked on 21.2.)
12. **Files and I/O through libxtc.** (**2026-11-22**: static assets, config saves (the
    `config` proc, no `g_save_lock`, `fdatasync` before the rename) and KV checkpoints use
    `xtc_fs`/`xtc_aio`; `make XTC_IO_BACKEND=uring` builds libxtc on io_uring, measured no
    faster than epoll here. SSD expert streaming reads on `xtc_aio` (2026-12-01, 5.8). Open:
    prompt-cache snapshot files; direct reads (libxtc report 30); gaps in
    libxtc report 21.12.) Static assets, config saves, prompt-cache snapshots, the
    disk KV store (3.15) and SSD expert streaming (5.8) use `xtc_aio`, `xtc_fs` and
    `xtc_bdev`, so reads park a fiber instead of holding a blocking-pool thread. The epoll
    backend sends `xtc_aio` to the blocking pool; the io_uring backend (design P6) makes it
    native, measured by A/B. (M)
13. **Hot-swap through `xtc_rcu`.** Load, unload and swap models and LoRA adapters while
    serving: readers on the device and pool threads hold the epoch for a step, and old weights
    are unmapped after the last reader leaves (`POST /v1/models/load`, 3.14). (M)
14. **Process isolation for drivers.** `--isolate-engine`: the device worker in a child
    process (`xtc_osproc_isolated_spawn`, `xtc_xspawn` and `xtc_xmonitor`), so a GPU driver
    crash fails one step and the supervisor restarts the child. Needs U2. (M)
    (**2026-11-30, done** on POSIX for one device: a crash, a hung step, or a lost or malformed
    reply restarts the device process (five restarts, exit at the sixth failure); each child's step
    buffers are a fresh shared-memory object, named only until the child maps it. It implies `--placement single`
    (owner, 2026-12-01), so the isolated GPU runs every step. `--kv-type` reaches the child,
    so a Vulkan GPU's 8-bit KV and its context are the same with and without the flag. (Windows since 2026-12-23,
    row 2-17.) Open: isolation under other placements (later work; for
    Stages 1-5 it implies single, owner 2026-12-07); several GPUs of one backend run in the one
    device process since 2026-12-04; `child-segv` failed 2 of
    its 10 checks in two runs at load about 21 (the crashed request got 500, not the retryable
    503), not reproduced unloaded or on master at load 13-14.) (**2026-12-05**, row 2-19 part A:
    the parent's device thread no longer waits for each GPU step in the child: the step's
    request goes without waiting and a pipe in the parent becomes readable when the child's reply
    comes, so the engine plans the next step while the device runs, as in process. Serving on a
    Tesla T4 (SmolLM2-1.7B Q8_0, CUDA, `--parallel 8`) costs 2.0% and 4.4% of tokens per second
    at 1 and 4 requests against the in-process server, time per token 2 to 3% longer; at 8
    requests the cost varies run to run. Since 2026-12-03 the step buffers have no name at any
    time (a memfd on Linux), passed to the child with libxtc 2026.12.03's fd passing, which
    answered libxtc reports 26-28.)
    (**2026-12-22**, option B (owner, 2026-12-18; docs/design/engine-process.md): the whole
    engine runs in the child, the engine process: the model and its devices, the batch core,
    sampling, the KV and prefix caches, the prompt and disk KV stores, adapters and served
    models; the server keeps HTTP, the API dialects and output parsing, and holds requests over
    a restart. The device proxy (`backend/isolate.c`, `cpu-isolated`) is removed. Every placement
    runs under it (single, data, layers, auto, the MoE split, `--tensor-parallel`,
    `--expert-stream`), and CPU models; `--engines N` run in the one child; served models and
    run-time adapters load in the child and again in each new one. On floki's RTX 3070 Ti it
    served within 1-3% of the in-process server (Qwen3.5-0.8B, SmolLM2-1.7B and the Qwen3-30B-A3B
    split, c1/c4/c16, measured on the stack of 2026-12-20), where the proxy cost 9-16% on
    Qwen3.5-0.8B; on a c7i CPU 0.990-0.997. (**2026-12-24**, rows 2-20, 2-39, 2-40, 2-41: the server
    reads only each model's header, not its weights: on a c7i SmolLM2-1.7B's server holds 15 MB
    instead of 2.08 GB and is up in 12 s instead of 26; for an encoder or a reranker it reads the
    heads its requests need from the header too (a gte-reranker Q8_0 server holds 15 MB instead of
    166 MB; row 2-44), and it takes each model's context from the engine process (row 2-43). A call
    made while no engine process serves gets an answer at once, `/ready` is 503 from an engine
    process's crash (its channel's end, before its core is written: 13 ms after the failing
    request against 10 s, row 2-41) and while it has sent nothing for 10 s, and an unloaded served
    model's shell is freed only once the link no longer serves it, across an engine process's
    restart too (row 2-42, a use-after-free).)
    (**2026-12-23**,
    row 2-17: `--isolate-engine` runs on Windows, MSVC and clang-cl, on libxtc v2026.12.21's
    report-50 fix; e2e_engine_process 47/47 and e2e_engine_restart 16/16 on wini.)
    (**2026-12-26**, rows 1-97, 2-47, 2-48: three defects of the isolated server. `/metrics`
    read the engine process's last timed snapshot, up to a second old once the engines were
    idle: on a c7i it was behind after every request (30 of 30 fresh servers); the engine
    process now sends a snapshot ahead of its page (0 of 30). A lost GPU ends the engine
    process (exit 70) and a new one opens the device, with queued requests kept; since the
    engine moved into the child it had answered 503 for good. `--kv-disk-dir` works under
    `--isolate-engine`, on the CPU and on a device: it never did, since the server decided each
    job's store from state only the engine process has. The engine process decides it now,
    `GET /v1/prompt_cache` is its page, and a SIGINT or SIGTERM sent to the server's whole
    process group is left to the server's drain, so the shutdown checkpoints are written.
    e2e_gpu_step_fail 21 passed and e2e_kv_disk 49 passed where master fails 2 and 1 checks:
    on Ubuntu's llvmpipe for the merged commits, and before their rebase on the UHD 630 and
    on an A10G with CUDA and Vulkan. Note that
    `kill -TERM` sent to the engine process alone no longer ends it: the server's own signal
    or SIGKILL does. Not run: Windows beyond the build and unit tests, FreeBSD and illumos.
    Open, row 2-51: a sanitizer build no longer sees what the isolated server leaves
    allocated at exit, so row 2-45's fix waits for a test that does not rely on it.)
    (**2026-12-27**, rows 2-55, 4-70, 1-126: a request whose engine died waits up to 10 s for
    the next one, and nothing ended that wait when the server was told to stop: stopping a
    server between two engine processes took the whole wait (9.0 s measured). The listener
    now marks every engine as draining before it drains the requests, and the wait re-reads
    that every 100 ms: the request gets its 503 9 to 19 ms after the signal
    (`e2e_engine_process`, leg `draingap`). Open, row 2-55b: at a restart give-up nothing
    tells the application before its loop stops, so a request in that wait is still cut
    with no answer (libxtc reports 67 and 68); and the job it had admitted is not freed
    (row 2-61). On Windows stdout is unbuffered (the C runtime there has no line
    buffering), so a warning no longer lands inside a log line; another thread's line
    still can. Two e2e scripts no longer read a caller's update cache.)
15. **Logging and tracing.** Adopt `xtc_logf()` across the roughly 1000 `fprintf(stderr)` call
    sites once upstream ships it (report 09); request procs carry names and trace identity
    from the HTTP fiber through the engine to the device thread (U3–U5); OTLP export of
    `xtc_trace` spans. (M) (**2026-11-19**: the server path (api, distributed, transformer,
    kv_cache, multimodal) logs through `core/log` and `xtc_logf`; the CLI and loaders stay on
    stdio by rule; `--log-level`; the engine's lines followed. Names and labels done 2026-11-18.
    (**2026-11-30**: `--otlp-endpoint` exports one span per request (OTLP/HTTP JSON, `traceparent`
    honoured) from its own thread, so a slow collector or DNS lookup never touches the server's
    loop; spans of requests that end in the shutdown drain are flushed, the last flush capped at
    2 s. (**2026-12-02**: the spans carry each request's libxtc tail events (admission, start,
    steps, done), and the encoder routes have spans too. The `xtc_trace` message ring is not
    exported: it is a send and a receive per message, which no collector needs (not planned).)

Remaining OS threads and locks (2026-11-19), each kept for a measured reason or waiting on
work in this stage:

| Thread or lock | Where | Why it is still there | Item |
|---|---|---|---|
| SIMD pool workers | `src/threading/thread_pool.c` | a 5–40 ms forward pass trips the 20 ms stall budget on a fiber; parking is `xtc_notify` since 2026-11-22, the spin and the chunk claims stay davros's (`xtc_barrier` measured 10x slower) | 10 |
| Device thread | `src/engine/device_worker.c` | blocking kernel and driver calls; hand-off is already `xtc_notify` | 9 |
| App thread for the server | `src/api/http_server.c` `AppStart` | `main` waits for signals; `xtc_app_drain_on_signal` replaces it | 8 |
| Update-check loop thread | `src/update/update_cli.c` | the CLI is not a libxtc app yet | 8 |
| `g_save_lock` | `src/api/config_endpoint.c` | a killed config server can hold a save the successor would race | 12 |
| Logger drainer thread | `src/core/log.c` | `xtc_log` drains on a thread the caller runs (libxtc's design) | none |
| Grammar trie, backend registry and GBNF prefetch locks | `vocab_trie.c`, `backend.c`, `gbnf.c` | shared by device and SIMD threads outside any loop | 10 |
| Bandwidth and placement probe threads | `src/core/hardware_profile.c`, `src/cli/device_setup.c` | start-up measurement, before any app exists | 8 |

(2026-11-19: `g_tuning_mu` went with report 14's `xtc_runtime_tuning_check_ex`.)

### Stage 3: Serving features (survey §8, scope §6)

API compatibility comes first, because it is small and lets every later change be measured
with the same client (`vllm bench serve`) against llama.cpp and vLLM's CPU backend. Then the
three mechanisms nano-vllm shows carry throughput that davros lacks: paged KV with on-demand
growth, a block prefix cache keyed by chained hashes, and preemption by recompute.

0. Benchmark-client compatibility: `POST /v1/completions` (text or token ids, streamed or
   not), `stream_options.include_usage`, `logprobs`/`top_logprobs`, `/tokenize` and
   `/detokenize`. Done when `vllm bench serve` (`openai` and `openai-chat` backends) runs 200
   requests against davros with 0 failures. (S) — **2026-11-10: `/v1/completions` (text
   prompts) and `stream_options` done**; vLLM's own request functions
   (`vllm/benchmarks/lib/endpoint_request_func.py`, both backends) run 40/40 against it.
   `/tokenize` and `/detokenize` done the same day. Open: token-id prompts, `logprobs`, and
   a run of the full `vllm bench serve` CLI.
0b. `tools/bench_serve.sh` and a first result set against `llama-server` on the same GGUF on a
   quiet metal host (AWS `melody`, scope §5.4), with the A/A noise floor recorded. (S)
   **First baseline 2026-11-10:** [docs/reports/serve-baseline-2026-11-10.md](reports/serve-baseline-2026-11-10.md)
   (c7i.metal-24xl, SmolLM2 135M/1.7B Q8_0): davros 2–6x behind llama.cpp; prefill is the
   largest gap (fixed in part since), then Q8_0 decode (branch `s1-loader`), then batched GEMM.
   Tools (2026-11-10): `tools/bench_serve.py` (vLLM's request functions against davros and
   `llama-server` on one GGUF, interleaved rounds, `results.json`/`summary.md`/`meta.json`)
   and `tools/bench_host_setup.sh` (fresh Ubuntu host: OS tuning, builds at fixed revisions,
   the B1/B2 runs).
1. Batched forward for MoE, MLA, Qwen3, Qwen3.5 and Mamba (they run one request at a time).
   Needs Stage 1.5. (L) (**2026-11-16**, 8838d85 .. 2da6cdb: Qwen3 QK-norm through the row
   path; a batched MoE FFN that runs each expert once over the rows that picked it, with
   the same bits per row as the single-row path, and Q8_0 experts with 4+ rows as GEMMs.
   On ec2 (c7i.8xlarge, 16 threads) output tok/s at c1/c4/c16: TinyMixtral-4x248M Q8_0
   55/55/55 before, 177/223/305 after, llama.cpp 109/142/158; Qwen3-0.6B Q8_0 13/13/13
   before, 82/107/129 after, llama.cpp 124/166/200; Mixtral-8x7B Q4_K_M c1/c4 2.4/2.4
   before, 5.1/5.9 after, llama.cpp 6.2/7.2. Open: MLA (deepseek2), Qwen3.5 and Mamba; a
   K-quant multi-token expert kernel (Mixtral Q4_K TPOT at c4 512 ms against llama.cpp's 257);
   Qwen3 attention at c4+ (F32 KV, heads re-read KV).)
   (**2026-11-18**, d2dedf1 .. 44fabfa and the review fixes: a Q4_K/Q6_K expert row is decoded
   once for up to four of the rows that picked it, with each output's single-row bits (Q4_K
   1.7-1.9x, Q6_K 2.0x per vector at 4 vectors); Qwen3 reads each KV row once per GQA group
   (decode after a 700-token prompt 23.2 -> 25.4 tok/s, 6 rounds); DeepSeek-V2 (MLA) and Mamba
   run several sequences per step. arnold, one round each under load: mamba-130m Q8_0 c1/c4/c16
   12.3/9.9/8.6 -> 36.7/52.7/57.5 tok/s (llama.cpp refuses the file); DeepSeek-V2-Lite c1/c4
   22.3/22.1 -> 24.3/29.3 on floki. Open: Qwen3.5's rows path; a shared-decode VNNI Q4_K
   multi-dot; prompt chunks crowding decode steps for MoE/MLA at c4+ (DSV2-Lite c4 TPOT about
   1 s with 256-token prompts); a multi-round A/B for the MoE and MLA commits (review F6).)
   (**2026-12-02**: Qwen3.5 (Gated DeltaNet and full attention, each sequence's recurrent state its
   own) and Nemotron-H (the Mamba-2 scan state per sequence) run several sequences per step; batched
   text equals each request alone. Qwen3.5-0.8B Q8_0 on a c7i, 8 threads, 4 rounds: 4 clients
   41.8-42.7 -> 135.8-136.7 tok/s, one client 42.2-42.5 -> 53.6-54.3 (its chat prompt now prefills
   in one pass; decode unchanged); Nemotron-3.5-Bolt-74B 4 clients 5.7 -> 8.7. Prompt chunks
   crowding decode for MoE/MLA at c4+ (3.6 above) is the MoE prompt rate (3.2's VNNI Q4_K multi-dot).
   Open: MLA and Qwen3.5 KV on the paged pool (3.3); the multi-round A/B for the MoE and MLA
   commits.)
2. Batched GEMM kernels for every weight format and for prefill. (L)
   (**2026-11-30**, w7-cpu: aarch64 prompt GEMMs for Q8_0, Q4_K and Q6_K use sdot lanes over four
   interleaved tokens, and both activation quantizers have NEON forms; Q4_K and Q6_K run on AMX
   tiles from 16 tokens; prompts run in 512-row passes where AMX runs; the Q8_0 decode GEMV
   prefetches its rows; F32 KV rows use plain stores (BitNet decode within noise of the
   non-temporal stores). Every result keeps the bits of the per-token dot. The AVX2 Q4_0/Q5_0
   tiles came from w7-formats. Open: Q4_0, Q5_0 and the IQ formats on NEON; Q8_0 repacked for the
   AMX/VNNI decode GEMV; tiled prompt attention with the row path's bits; the AVX-512 VNNI Q4_K
   tile.)
   (**2026-12-02**, w8-cpuk, each with the bits of the path it replaces: tiled CPU prompt
   attention on AVX2 and AVX-512 (each key and value row read once for a block of up to 64 query
   rows; c7i 8 threads, 6 rounds, SmolLM2-1.7B Q8_0 pp2048 374.0 to 508.4 tok/s, pp4096 248.7 to
   388.5, pp8192 119 to 265 against llama-bench's 234); an AVX-512 VNNI Q4_K prompt unit for
   CPUs without AMX (Q4_K_M pp512 238.0 to 392.1 with `DAVROS_AMX=0`); a Q4_K row decoded once for
   up to 8 vectors on the VNNI path (DeepSeek-V2-Lite Q4_K_S pp256 73.5 to 86.0); NEON lane tiles
   for Q4_0 and Q5_0 prompt GEMMs (wixa, SmolLM2-1.7B Q4_0 29.6 to 129.5, Q5_0 26.9 to 99.3).
   Open: Q8_0 repacked for the AMX/VNNI decode GEMV (wave 8 row 3-10); the IQ formats on NEON.)
   (**2026-12-25**, rows 5-299, 5-298: Q6_K expert down projections with 16+ uses run on the AMX
   tile unit with the row dot's bits (Qwen3-Coder-30B-A3B pp512 1.068x on a Xeon 8488C); GPT-OSS's
   MXFP4 experts run on block-exact AMX units where AMX is available: pp512 3.28x at 48 threads
   (349 to 1148 tok/s), one-request decode 1.36x at 1 thread to 1.005x at 48; the bits change on
   the AMX tier only (3.18), with KL against llama.cpp's CPU and an RTX PRO 6000 base unresolved
   either way, and `DAVROS_AMX=0` gives the previous bits.)
   (**2026-12-26**, row 5-320: the block-exact MXFP4 units run on every x86 CPU with AVX2 and FMA,
   as AVX-512 VNNI and AVX2 forms that read the weights in place. GPT-OSS-20B pp512 is 2.3 to 3.0
   times master's and 1.9 to 2.7 times llama.cpp v1.1.1's on a Xeon 8488C without AMX, a Xeon
   8375C, an EPYC 9R14 and an EPYC 7R13; one-request decode is 1.16x and 1.23x on the two Xeons
   at 16 threads and level on the EPYCs. Each form equals the scalar block-exact reference, so
   AVX-512 VNNI CPUs give the AMX CPUs' logits and `DAVROS_AMX=0` no longer changes them (3.18);
   CPUs that ran the row dot change output once, with KL against llama.cpp's CPU unresolved at
   40 and 160 chunks. Open: decode on Zen 4 is 0.95x llama.cpp, as before the change (5-327);
   Qwen3-Coder Q4_K pp512 reads 0.8% lower, which neither the A/A nor four shuffled links
   resolve (5-328).)
3. a. Paged KV pool: fixed-size blocks, per-sequence block table, on-demand growth, attention
   kernels reading through the table (dense, GQA, MLA, int8/int4 KV). Greedy text identical to
   contiguous KV. (L)
   b. Prefix cache over full blocks: chained hash (parent, tokens, LoRA id, salt), freed blocks
   kept in LRU order and revived on a hit; replaces `PrefixCache` and the F32-only
   `PromptStore`. (M)
   c. Preemption by recompute when no block is free; the simulation invariant "every admitted
   job finishes" holds with a pool sized for 3 of 8 jobs. (S)
   (**a-c done 2026-11-17**, 2d314c4 .. 15d5999, for the generic dense/GQA attention with F32
   and i8/i4 KV on the CPU: 16-position blocks (32 measured the same) in one pool sized from
   the KV budget; attention reads through the block table in runs; full blocks are cached
   under a chained hash of parent, generation, tokens and LoRA, idle ones in LRU order bounded
   by `--prompt-cache-mb`; a request starts once its prompt fits, and the newest unplanned
   running job is preempted and recomputed when a block runs out, with the same output.
   PromptStore stays for sequential serving and contiguous slots. Contiguous still: Mamba,
   Nemotron-H, device parts (Vulkan, `--gpu-layers`). (**2026-12-03**, w8-batch2: DeepSeek MLA
   and Qwen3.5's full-attention layers on the pool, with `--admission estimate` and preemption;
   MLA reuses cached prefix blocks, Qwen3.5 reuses none because its recurrent state cannot be
   rewound. `davros_engine_admit_waits_total` counts requests that waited for a slot.)
   (**2026-11-18**: Qwen3's QK-norm
   cache and `--kv-offload` moved onto the pool; preemption takes the newest running job even
   once planned, and a preempted job resumes ahead of the staged one; the block cache key uses
   the LoRA adapter's id.)
   (**2026-12-12**, row 5-177: a mapping read in at open no longer gets `MADV_RANDOM`, which made
   Linux's reclaim ignore its pages' accessed bits, and a tensor released after a repack drops its
   page cache too. Gemma 4 31B Q4_K_M on a 30.8 GiB c7i decoded at 0.03 tok/s even at
   `--ctx-size 2048`; with both, 6 of 7 runs at the KV cap were clean at 2.93-2.97 tok/s. The KV
   sizer also leaves out the mapped read set counted in the kernel's 2 MiB granules, the largest
   forward pass's scratch, and the memory reclaim keeps free; it can only lower a cap. Open:
   whether that keeps the 30 GB host from paging, a rerun that logs zoneinfo and per-second
   meminfo.)
   Report: [docs/reports/serve-paged-2026-11-17.md](reports/serve-paged-2026-11-17.md). Open:
   the remaining paths on the pool.)
   (**2026-12-24**, row 3-13: Vulkan and CUDA parts keep their KV in the same 16-position blocks
   (`DV_ABI_PAGED_KV`), and the planner sizes a device part by blocks, so a whole-GPU server
   starts with contexts it refused before (thor, Qwen3-30B-A3B Q4_K_M: `--parallel 16
   --ctx-size 16384` against a 3328 cap). Cached prefix blocks are shared with device parts; a
   hit that ends inside a block reads a copy of it. Same output bits as before. Decode on thor at
   a fixed schedule: 1.002x master at 1 request, 0.994x at 4 (the paged attention kernels; row
   5-309), 1.104x at 16 with first token 2.48 to 1.78 s
   ([report](reports/gpu-paged-kv-2026-12-22.md)). Open: paged KV with `--kv-disk-dir`, in data
   mode, through `--isolate-engine`'s proxy, for tensor-parallel parts and for Qwen4's indexer
   keys; the device draft's KV in blocks (3-141).)
   (**2026-12-25**, row 3-147: the default `--placement auto` pages too. With a model that fits
   the GPU whole it makes the part in blocks, probes that part, and keeps it when the GPU alone
   serves. Data mode still keeps each request's whole context: the part is made again with the
   fixed table when the probe picks data, and at once when the cached decision is data. On an
   A10G, Qwen3-4B Q8_0 at `--parallel 16`, the default start holds 122,672 positions on CUDA
   and 126,160 on Vulkan, as `--placement single` does, where it held 16 x 7424 and 16 x 7680;
   it reaches /health in 21 s against 47 s on CUDA (the probe is shorter) and 3 to 5 s with
   `--placement single`, which does not probe. Decode at 16 requests was already equal to
   `--placement single`'s on that card and still is (0.9996x), so the gain there is capacity.
   Not re-measured: thor's 1.104x at 16 requests for 3-13, which the default start should now
   reach.)
   (**2026-12-25**, row 5-283: a Vulkan part's KV can pass a device's largest buffer at a model's
   default context with several slots (llvmpipe and NVK allocate 2 GiB at most; the UHD 630 and
   the Arc 140V make buffers of 4 GiB at most). The KV now splits into several buffers at the
   smaller of `maxMemoryAllocationSize` and `maxBufferSize`, with the one-buffer bits, and a part
   that fits one buffer builds the same pipelines as before. Any other buffer past
   `maxBufferSize` is refused with the limit named; Intel's driver used to accept one, so such a
   start (about 7,000 rows a pass at a 152k vocabulary) no longer begins there. Between the two
   limits the driver is asked, as before. Open: splitting or capping those other buffers
   (5-323); the Arc 140V has not run this change.)
   (**2026-12-26**, row 5-274: a model with sliding-window layers (Gemma 2, 3 and 4, GPT-OSS,
   Cohere2) that runs whole on one Vulkan or CUDA device can keep those layers' KV in blocks of
   their own, given back behind each request's window (`DV_ABI_SWA_BLOCKS`), with the one-kind
   part's bits. A server that does so takes no prefix-cache hit, since blocks behind a window
   are gone, so by default it happens only for a context one kind cannot start: Gemma 4 31B
   Q4_K_M at `--parallel 4` on an A10G was refused past 3,840 positions a request and starts.
   `--sliding-kv capacity` takes the trade wherever two kinds hold more: at 4 x 2048 on that
   card the requests share 5,984 positions against 3,856, and three long requests at once run
   at 20.2 against 16.1 tok/s, while a chat's later turns wait 2.4 to 3.2 s for a first token
   against 0.65 s. At the default the replies, cached tokens and time to first token equal
   master's. The start line and `/v1/config` name the trade when it is taken. llama.cpp
   v1.1.1 reuses prefixes on such models and does not start 4 x 8192 on that card. Open:
   prefix reuse past the window with two kinds (5-331); the CPU's pool (5-284).)
4. API: (**done 2026-11-16**: `logprobs`/`top_logprobs`, `n` > 1 with `--max-n`, `logit_bias`,
   `min_tokens`, `stop_token_ids`, `echo` and token-id prompts on `/v1/completions`; responses
   checked against the openai client's models, `tests/e2e_sampling_api.sh`). (**2026-11-17**:
   `tools`, `tool_choice` (none, auto, required, a named function), `functions`,
   `parallel_tool_calls`, with parsers for Qwen's `<tool_call>`, Llama 3's JSON and
   `<|python_tag|>`, and Mistral's `[TOOL_CALLS]`, whole and streamed; `tests/e2e_tools.sh`
   on Qwen3-0.6B and Llama-3.2-1B. Mistral's formats are unit-tested only.) Open:
   `/v1/embeddings`, `priority`. (M each)
   (**2026-12-11**, rows 3-91 items 5-10, 3-103, 3-106: tool calls in the Command-R and
   Command-R7B/Cohere2, Granite 3.x, LFM2 and Llama 4 pythonic, MiniMax-M2, GigaChat3/3.1,
   Phi-4-mini and DeepSeek V3.2/V4 DSML formats, so every family davros runs has its parser; a
   GGUF's `tool_use` template renders requests that offer tools (aya-23, Command-R need no
   `--chat-template-file`); a template that fails to render answers with its own error, not
   "the prompt does not fit". Open: MiniMax-M1/M3 once davros runs those archs (3-107).)
   (**2026-12-12**, rows 3-108, 3-110, 3-119: under `tool_choice` `auto` a lazy grammar constrains
   each call from its format's marker to its end, in all 21 formats, and the text around calls
   samples as before (16 of 16 replies without a call byte-identical; Qwen2.5-1.5B's malformed
   call, which master returned as content, parses). A `strict` tool whose schema the grammar
   cannot take is refused with 400. Under a Qwen XML template that never writes `<think>`, the
   full `<function=NAME>` of an offered tool also starts a call, as llama.cpp reads Qwen3-Coder.
   Open: that bare opener as a lazy-grammar trigger (3-119), a value holding `</function>`
   (3-122), `strict` on the Responses API (3-124).)
5. Grammar engine: JSON schema, regex, choice, GBNF to token masks with a per-state cache
   (XGrammar method), compiled on the blocking pool before admission. (M) (**2026-11-17**,
   0870c57 .. 8616450: GBNF compiled to a pushdown automaton, the mask walks a vocabulary
   byte trie, masks cached per state; `response_format.json_schema` through a converter with
   llama.cpp's rule shapes, compiled on the blocking pool; `json_object` on Qwen3-0.6B 39-44
   to 74-75 tok/s, plain decoding unchanged. Open: regex and choice; XGrammar-style
   precompiled masks, because a state's first visit walks the vocabulary on the device
   thread and a schema of long bounded strings slows the whole batch (review F7: a plain row
   31 to 21 tok/s next to three such rows).)
   (**2026-12-12**, row 3-121: a stale prefetch job no longer clears the walking flag of a newer
   one, so two pool threads never walk one state's mask at once; ASan and TSan failures of 8 and
   9 in 30 interleaved rounds on arnold went to 0.)
6. Token-budget scheduler: `--max-batched-tokens`, `--max-seqs`, `--admission
   reserve|estimate`, token-based 503 with `Retry-After`. (M) (**2026-12-02**: `--admission
   estimate` (the default on the paged pool, decision log 2026-11-17) or `reserve` (a request starts
   only when the pool holds it at its end beside every running request's end, so none is preempted;
   models with contiguous KV are reserve only and refuse estimate by name, per served model), and
   `--max-queued-tokens N`: a request that would put an engine's queued prompt tokens past N gets 503
   with `Retry-After` from the engine's measured prefill rate (1 s before a measurement, 1-60 s).)
   (**2026-11-17**: `--max-batched-tokens` (the old `--parallel-batch`) and `--max-seqs`.
   Open: `--admission`, the token-based 503, and the c32 TTFT tail: p99 30 s, and a smaller
   step does not lower it (32 rows: TPOT 222 to 65 ms, TTFT p99 30.7 to 39.5 s). Measured
   2026-11-17: the p99 is the first burst's prompt work. On the CPU it sits within 5% of that
   floor (arnold c32: 42.6 s against about 41 s of prefill), so it needs faster prefill (3.2),
   not admission; a rule that grew the step while prompts outnumbered decoding requests starved
   prompts (p99 50.1 s). On the GPU a larger step lowers both: RTX c16 `--max-batched-tokens`
   128/256/512 gave TTFT p99 3.5-4.5 / 2.7 / 2.5 s and TPOT p50 38-41 / 34.6 / 33.6-34.1 ms.
   Decision pending: a GPU default of 256 rows costs 100-311 MB more VRAM (scratch, logits).)
   (**2026-12-10**, row 3-52: `--prefill-budget N` caps a step that carries decode rows at N rows,
   64 on the CPU and none on a GPU, decode and draft rows first; a step of prompts only still
   takes `--max-batched-tokens`. On a c7i with one prompt in eight at 1024 words, ITL p99 falls
   36-46% and TPOT p99 up to 28% (Qwen3-0.6B, 4 to 32 requests), while the long prompts' TTFT p99
   rises 0-21% (37% for SmolLM2-1.7B at 32 requests;
   [report](reports/prefill-budget-2026-12-09.md)). On a T4 a 256-row budget cost 6-8% throughput,
   so a GPU gets none.)
7. n-gram/suffix speculative decoding in the server, then a draft model. (M) (**done
   2026-11-22**: prompt-lookup and draft-model speculation in the batch core; a draft is kept
   only when it is the token the request samples, so the text is unchanged, greedy or sampled.
   The depth per step is measured. `--spec auto`, the default, drafts by prompt lookup on GPU
   devices. On floki's RTX 3070 Ti (SmolLM2-1.7B Q8_0, code prompts) output tok/s at c1/c4/c16
   went 136/400/1008-1042 to 280-300/680-700/1016-1021; chat prompts 132/363-376/871 to
   154/389-405/867. Open: a draft model beside device parts (needs a second compute pool,
   libxtc 21.1).)
   (**2026-12-10**, row 3-88: `--spec auto` re-tries depth 0 in its explore steps and books a step
   that carried no draft row at depth 0, so it no longer keeps paying for drafts nobody keeps: a T4
   at 8 requests of random text serves 353 tok/s against 316 before and 355 with `--spec off`;
   code prompts within noise.)
   (**2026-12-11**, rows 5-204, 5-200: Qwen3.5/3.6 and Qwen4 take drafts in the batched server
   (prompt lookup and draft models): rejected rows are undone in the DeltaNet, conv and n-gram
   state, with text and log-probabilities equal to `--spec off`. Qwen4's MTP block (ggml-org's
   `mtp-*.gguf`, through `--draft-model`) drafts on the CPU at 1.19x one request and no loss at
   4 (Qwen4-35B-A3B Q4_K_M). DeepSeek-V3 and GLM nextn layers draft from the model's own file with
   85-90% of drafts kept, but on the CPU they lose (GLM-4.7-Flash 0.95x at 1 request, 0.87x at
   4), so they are opt-in and `--spec auto` drafts nothing on a CPU-only server. Open: where the
   nextn step's time goes (3-120), EAGLE-3 (not started: llama.cpp has no converter), DFlash and
   DSpark (3-113).)
   (**2026-12-21**, row 3-113: `--draft-model` takes a DFlash draft, llama.cpp's `dflash` GGUF
   (z-lab's Qwen3-4B-DFlash-b16 for Qwen3-4B): the server feeds it the model's hidden rows at the
   draft's tap layers and it drafts a block per pass, on the CPU, with the `--spec off` text (an
   arnold e2e on Qwen3-4B Q8_0 kept 105 drafts over 4 requests). Open: DFlash beside device parts
   (the parts must hand back hidden rows, which an MTP head beside a GPU part needs too, 5-265),
   DFlash 2 and DSpark heads (refused at load), and speed against llama.cpp's draft-dflash.)
   (**2026-12-22**, rows 3-113, 5-265: a DFlash draft and Qwen4's MTP layer run beside a GPU
   part: CPU, CUDA and Vulkan parts hand back the hidden rows at the draft's tap layers, and the
   draft runs on the CPU's threads. There it is slower than no drafting (thor, RTX PRO 4000:
   0.72-0.91x of `--spec off`), so beside a GPU part it drafts only for a request that sends
   `"speculative": true`; every other request runs at `--spec off`'s speed (DFlash 1.000/0.998/
   0.999x at 1/4/16 requests) and `/v1/config` says so. Open: the draft on the device (3-134).)
   (**2026-12-23**, row 3-134: with `--device cuda` the DFlash draft runs on the GPU part beside the
   target: its weights and per-slot KV live in the part, sharing the target's embedding and head,
   and the block pass, head and argmax run there after the host's verify. thor, Qwen3-4B Q8_0 with
   z-lab's draft at 16 slots: a request that sends `"speculative": true` runs 2.10x / 1.54x / 0.98x
   `--spec off` at 1 / 4 / 16 requests; default requests 1.000x. The draft adds 2.7 GB of GPU memory
   and stays opt-in while the 16-request cell is below 1.0x. Open: Vulkan, the draft's KV in paged
   blocks, and the context pass skipped for slots the policy does not draft.)
   (**2026-12-25**, row 3-142: a CPU DFlash draft keeps drafting after a prefix-cache hit whose
   prefix another slot's draft holds: a returning turn served on another slot takes that slot's
   draft context, and a request sharing a running request's prefix copies it. Open: a hit whose
   prefix no draft holds drafts nothing (3-148, which a plain request before a drafting one makes
   the common case), the CPU draft's KV in the target's blocks (3-149), and MTP drafts (3-150).)
8. Multi-LoRA per request, adapter id in the block hash. (M)
9. NUMA: `--engines N`, one engine proc + device thread + pool per node, a router proc by
   prefix hash; each engine restarts on its own. (M) (**2026-11-22**: `--engines N` built: each
   engine has its own threads, prompt cache and 1/N of the KV budget, restarts on its own, and
   takes requests by prefix hash with load and priority fallbacks (`engine_for_job()`);
   `/metrics` sums them plus `davros_engine_*{engine="k"}`. No throughput gain on single-socket
   hosts. Pinning each engine's threads to a node's cores is done (2026-12-03, `2dc5c258`).
   Open: per-node weights.) (**2026-12-07**, row 3-19: measured on a c7i.metal-48xl,
   [engines-numa-2026-12-07](reports/engines-numa-2026-12-07.md): `--engines 2` one engine per
   node serves 1.8-2.1x one engine at 16-32 requests on SmolLM2-1.7B and 1.2-1.5x on
   Qwen2.5-7B, 17% less at 4 requests on the 7B; each server's weights sit on one node. Default
   unchanged; per-node weights next.)
10. Reasoning-content parsing for thinking models. (S) (**done 2026-11-18**: `<think>` as
    `reasoning_content`, `--reasoning-format`, `--reasoning-budget`.)
11. Degrade gracefully when a core is shared. Measured on werk 2026-11-10 (SmolLM2-135M
    Q8_0, 8 threads pinned to 8 cores): one busy loop on one of the 8 cores drops davros from
    147 to 7 tok/s and llama.cpp from 297 to 3 tok/s, because every step waits at a barrier
    for the thread that lost its core. Bounded spinning then parking, and work split into
    more chunks than threads (or stolen), should keep most of the throughput. A visible edge
    over llama.cpp on shared machines and VMs. Done when the same test keeps >= 70% of quiet
    throughput. (M) (**done 2026-11-22**: with one busy loop on one of 8 pool cores, floki keeps
    86-93% of quiet speed (Qwen2.5-1.5B 26.6 quiet, master 5.6, branch 24.0), arnold 81%
    (SmolLM2-1.7B), wixa 100%.)
12. **More API surfaces:** OpenAI `/v1/responses` (with `previous_response_id`), Anthropic
    `/v1/messages`, and exact tool-call replay. The server keeps the bytes it sampled for each
    tool call behind an unguessable id and reuses them when a client replays that id, so the
    prompt stays byte-identical and the prefix cache hits (ds4 §4.11). The map is bounded. (M)
    (**2026-11-18**: `/v1/responses` with `previous_response_id`, stored under 128-bit random
    ids and readable only with the API key that stored them, and `/v1/messages`, each failing
    a stream in its own event shape. **Done 2026-11-22**: exact tool-call replay (the sampled
    text of a tool-call turn, bounded and scoped to the API key; turns that reasoned are left to
    the chat template), `GET /v1/responses/{id}`, Anthropic `thinking.budget_tokens` mapped to the
    reasoning budget.)
   (**2026-12-11**, row 3-98: Ollama's native API, `/api/chat`, `/api/generate`, `/api/embed`,
   `/api/tags`, `/api/show`, `/api/ps` and `/api/version`, with NDJSON streaming, Ollama's option
   names, `format`, `tools` and `think`, on the chat route's request path, so Ollama-only clients
   and editors connect; the official ollama Python client passes 33 of 33 checks. Pull, push,
   create, copy, delete and the blob routes answer 404.)
   (**2026-12-12**, row 3-109: Anthropic's `/v1/messages/count_tokens` answers the prompt tokens
   `/v1/messages` reports for the same body, counted with the model's template and tokenizer.)
13. (**reconnect and replay done 2026-11-15**, 60f1120: a dead or hung worker is reconnected
    with backoff for `--remote-retry-s`, the tokens so far are replayed, and the output equals an
    uninterrupted run's. Open: several prefill chunks in flight, 16/8-bit activations.)
    (**2026-11-24, found by the libcmc 2.3.1 evaluation, F1**: when a coordinator dies without
    closing its connection (a host power loss), the worker still serves it, and a new coordinator
    is refused "Busy" and exits because the startup connect does not retry. Needs a worker-side
    liveness check (TCP keepalive or an idle deadline on the serving connection, freeing the
    slot) and a retrying startup connect; reproduced natively with a stopped coordinator,
    `/scratch/davros/libcmc-eval/2.3/exp2/busy.sh`.)
    **Pipeline parallel that recovers** (`--remote-layers`, ds4 §4.6). Reconnect a lost
    worker with backoff and replay the saved token prefix to rebuild its KV; today
    `dp->failed` is sticky and the run stops. Also: several prefill chunks in flight across
    stages, 16- or 8-bit activations on the wire, and support or a clear refusal for the
    paths that still ignore a failed worker (RAG embedder). The reconnect is an
    `xtc_svr_child_main` child in a subtree with its own budget; the activation frames stay on the device thread (the 150–200 µs
    per token measured when routed through the loop, change trace 2026-11-14). (S–M)
14. **Multi-model serving.** Several models in one server, loaded on demand and unloaded after
    a keep-alive (Ollama, llama.cpp router mode). The `model` field picks the engine. Each
    model is a supervised engine with its own device placement (5.4), and memory is shared
    between them by one budget. Swapping uses `xtc_rcu` (2.13). (M) (**2026-12-03**: served
    models take their own LoRA adapters (`/v1/lora/load` "model"), prompt-lookup drafts, best_of,
    mcts and echo with logprobs (on their own slot 0; mcts scores itself, as `--prm` runs on the
    primary's pool), and the `--control-vector` files that fit their width. Open: their own device
    placement (after 5.4's placement work), a draft model each, images (5.9's vision rework).)
15. **Disk KV checkpoints** (ds4 §4.3–§4.4). One file per checkpoint, keyed by a hash of the
    rendered prefix, with a byte budget, hit counts that decay, and a payload ABI version;
    checkpoints are written on cold prefill, eviction and shutdown. On a miss of the token
    prefix, a rendered-text prefix match rebuilds the prompt as the checkpoint's tokens plus a
    freshly tokenized suffix. A supervised `kvstore` proc owns the directory; after an engine
    restart, slots reload from checkpoints instead of prefilling again. Extends 3.3b, and the
    REPL and `/agent` gain session save and resume on the same store. (M) (**done 2026-11-22**,
    `--kv-disk-dir`, `--kv-disk-mb`: one file per checkpoint, named by the model key, the
    request key and the tokens; the next turn loads the longest checkpoint its tokens begin
    with (a restarted SmolLM2-135M server: TTFT 1344 to 41 ms, same reply). The model key hashes
    the model file (header and sampled weight pages), its shape and the RoPE settings; each
    checkpoint carries its request's adapter hash and `cache_salt`; steered prompts are not
    persisted. A supervised `kvstore` proc owns the directory; engine restarts reload from it;
    the REPL is multi-turn with `/save` and `/load` (`--repl-single-turn` for scripts). The
    rendered-text match was dropped: it could only find what the token match finds. Off with
    `--device`, since the KV lives in the device parts. Open: device KV read back for
    checkpoints, loading and writing off the device thread. (`/agent --save NAME` and `--resume
    NAME` done 2026-12-03: a session is tied to its model and refused on another.))
    (**2026-12-11**, row 3-104: the store's simulation test flips a bit of a checkpoint's header
    in a seeded share of its corrupt-I/O writes, so the header hash is under test: with the hash
    check planted out (bug 23) the sweep fails within 200 seeds.)
    (**2026-12-27**, rows 3-162, 2-60: with a `--device` list (a CPU part beside a GPU part, or
    two GPUs) and `--kv-disk-dir`, a request queued behind a cold prompt was never answered,
    and the server spun: the checkpoint read waiting on one device's part was never run while
    the scheduler woke the other device. Master, two device lists, 2 runs of 2 each: no answer
    in 60 s; fixed: 0.5 to 1.1 s. It needs one group (`--parallel 1`, or `--placement
    single`); a layer pipeline cannot reach it. A FreeBSD run found it, where one test reply
    is shorter. And a core torn down with a checkpoint read still queued wrote into freed
    memory, which only a sanitizer build shows. `e2e_kv_disk` covers the device list on a
    device run (`E2E_KV_DEVICE`); not run on real GPUs or at two slots in one group.)
16. **Activation steering:** llama.cpp-style control vectors and ds4's per-layer direction
    (`y -= scale * d * dot(d, y)`), per request, without rebuilding the KV. (S) (**done
    2026-11-22 on the CPU**: `--control-vector`, `--control-vector-scaled`, a layer range, add and
    project modes, a per-request `steering` field; scale 0 equals no vector bit for bit. The GPU,
    `--remote-layers`, MLA, Qwen3.5 and Nemotron-H refuse it.)
17. **Operations:** per-request timing in the response, `/load` for load balancers, KV block
    events for an external router, a `davros batch` CLI for offline batch files, request
    `priority`, `cache_salt` and `session_id`. (S each) (**2026-11-22**: `timings`, `GET /load`,
    `priority` (strict, no aging, any client may set it), `cache_salt` in all three caches and
    `davros batch` done. Open: KV block events, `session_id`.)
    (**2026-11-30**: KV block events (`--kv-events`, 3.25) and `session_id` (body or
    `X-Session-ID`; named on stored blocks, routes `--engines`) done.)
18. **Batch invariance as a contract:** output identical whatever else is in the batch, on
    the CPU for every weight type and on a GPU within one kernel choice (the Q8_0 kernels are
    block-exact since 2026-11-14; Q5_0/Q5_1 give each row the row dot's bits at any batch size
    within a kernel family, checked 2026-12-02, though the VNNI and AVX2 families differ from
    each other; the GPU is not yet). A test runs each request alone and mixed. CPU and GPU text
    equal in data mode is not promised (owner, 2026-12-07). (M)
    (**2026-11-21**, w2-spec review: on Vulkan a step's row count picks the attention kernel and
    the GQA split-K, and non-Q8_0 weight kernels switch at 5 rows, so a request's text depends on
    what else is in the step; the w2-spec fix branch works on it. `--placement auto` may also
    choose data mode from start-up timings with a thin margin (Q4_K_M on floki: 171 against 197
    tok/s under load), and CPU-served requests give different text from GPU-served ones, so two
    runs of one server can differ. Text that is the same from run to run needs a fixed
    `--placement`; a placement decision that does not move with probe noise is open.)
    (**2026-11-22**, w2-spec fix: draft rows never change another row's kernels or attention
    split on the GPU; backend op `same_kernel_rows` (ABI 7) says how far a step may grow, so
    Q4_K/Q6_K/F16/F32 draft up to 4 rows and Q8_0 up to 16; the GQA split is cut at fixed
    positions per model. Full invariance at the kernel switch points costs about 56% (an f32
    matvec at every decode row count: c16 520 to 220 tok/s on Q4_K_M), so it is not built: at c4,
    a prompt chunk can still take a step past 16 rows and change other rows' text (3 of 96
    responses between two runs).)
    (**2026-11-24**: on CUDA, F16 and K-quant weights switch to cuBLAS at 8 rows
    (`same_kernel_rows` 7), so with `--placement layers` or any batching their greedy text can
    depend on which requests share a step; Q8_0 is invariant through 16 rows. Capping those steps
    at 7 rows halves c16 decode on Q4_K_M (22 to 45 ms at 16 rows), so it is not the default.)
    (**2026-11-26, w5-place**: `--placement auto` probes in 3 to 7 rounds and rates each mode on
    its fastest measured steps, each drag paired with a measured step; a mode replaces one device
    only above 13%, and a gain still within the rounds' noise of that bar after 7 rounds is a tie
    that goes to one device. The decision is cached by model content, CPU, GPU and driver,
    threads, `--parallel` and the rule's constants (`--placement-reprobe` measures again). GPU
    parts are sized by the device's free memory (Vulkan memory budget, `cudaMemGetInfo`, free RAM
    and cgroup limits for integrated GPUs), a mode that does not fit is refused at start, and auto
    falls back to the CPU alone when its own split cannot fit. On a T4 at 16 requests SmolLM2-135M
    Q8_0 and 1.7B Q4_K_M took the GPU alone on 10 of 10 fresh probes (master: data 10 of 10); master
    was OOM-killed under 16 to 3 GB memory limits where the branch serves. Open: a time budget for
    the extra rounds (78 s cold on the UHD 630), caching the layer split (CPU and GPU text equal
    in data mode is not promised, 3.18); e2e_gpu_split on CUDA fails 12/14 on one T4 on master
    (the CUDA prompt-attention kernel rounds by prompt grouping; passes with
    `DAVROS_CU_ATTN_ROWS=0`), and the T4 matrix has no CUDA build to see it.)
    (**2026-11-30**, w7-formats review: on the CPU, F16 and BF16 projections run a 4-chain
    single-row kernel at one row and `tn_vec_dot` order in batched steps, so their last bits depend
    on whether a request shares its step; BF16 GGUFs ran as F32 copies, which are invariant, until
    w7-formats. No greedy text changed in 36 prompts on three BF16 models.)
    (**2026-12-08**, row 5-147: CUDA is batch invariant across a step's rows for dense models:
    decode rows keep the kernel of their own count, prompt rows run on one cuBLASLt algorithm fixed
    per weight shape, and the engine never cuts a prompt's last row into a step of its own on device
    parts. Cost on a T4: a 64-row prompt step +4.2%, 512 rows +1.0-1.6%, decode unchanged. Open: MoE
    layers on CUDA, HIP (prompt rows on hipblasGemmEx), and decode rows past the GEMV range on F16
    and K-quant copies (cublasGemmEx from 8 rows).)
    (**2026-12-10**, rows 5-181, 5-183: MoE layers on CUDA keep their bits too: the router runs one
    GEMV launch at every step size, and a step's decode rows pick the expert kernel by their own
    count while prompt rows take the tensor cores, so 7 concurrent requests match the same requests
    one at a time on a T4 (before, 5 to 7 of 7 differed). No decode row past the GEMV takes
    cublasGemmEx: every cuBLAS row runs 5-147's fixed plan, K-quant decode stays on the integer
    GEMV through 16 rows, and F16 decode runs a pipelined GEMV through 8 rows (5-8 row steps
    10-36% faster on a T4). Open: HIP (prompt rows on hipblasGemmEx).)
    (**2026-12-23**, row 5-290: a prompt-cache hit leaves the cold run's prompt step shorter. On
    CUDA a lone last row ran as a decode row on the decode kernels (stage_meta), against 5-147's
    batch invariance for prompt rows; fixed: on device parts a hit leaves at least two prompt
    rows, as the planner's chunk cut does (tests/e2e_prompt_cache_device.sh: thor, Gemma 4 26B
    split and SmolLM2-1.7B whole, cached replies equal to cold; master 9/1 and 8/2). Vulkan picks
    a prompt step's matmul kernels by the step's row count, so a hit that leaves a shorter step
    moves bits; accepted under 3-29 (a GPU is invariant within one kernel choice) and listed
    there. arnold llvmpipe, a 40-token prompt with 1 to 12 rows left uncached: SmolLM2-1.7B whole
    1.7e-4 to 7.8e-4 in logprobs (text equal), the Qwen3-0.9B-A0.6B split 0.05 to 0.12 with its
    greedy text flipping at some tails. Batch-invariant prompt rows on Vulkan are row 5-296.)
    (**2026-12-26**, rows 5-324, 5-320: two kernel choices that changed bits on the CPU are gone.
    On x86 a load keeps Q4_K weights repacked when it has room, and as GGUF rows when it has
    not, under `--expert-stream`, and for a Q4_K output head; the two kernel families rounded
    differently, so one command gave two greedy texts by free memory. TinyMixtral Q4_K_M on a
    Xeon 8488C: the streamed reply parted from the mapped one, and e2e_expert_stream failed 5 of
    21 checks. The row dots now take the repacked kernels' float steps, so the form changes
    speed and never a result (23 of 23); a run that keeps rows gives the reply a run with room
    gave before. And GPT-OSS's MXFP4 experts give one set of bits on every AVX-512 VNNI CPU, with
    or without AMX (3.2).)
19. **TLS** with `xtc_tls`, when the owner puts it in scope (decision 2026-11-08). (S)
    (**done 2026-11-22**: `--tls-cert`/`--tls-key`, TLS 1.2 and 1.3, SSE over TLS, the handshake
    on the request fiber under `--client-timeout`; about 0.57 ms per handshake on floki, no c16
    cost. Builds with OpenSSL when pkg-config finds it; release binaries ship without it and
    `--version` says which. Open: keep-alive, kTLS, and a bind-address option so HTTPS is useful
    off-host.)
20. **HTTP keep-alive and `--host`.** Persistent connections (HTTP/1.1 keep-alive with a cap and
    an idle deadline; a TLS session reused across requests) and a bind address (`--host`, with
    `--api-key` required off loopback), so a client pays one handshake and HTTPS works off-host.
    (S)
    (**2026-11-30**: keep-alive (`--timeout-keep-alive` 5, `--keep-alive-requests` 100, pipelining,
    chunked streams, idle connections give way at `--max-connections`; `/health` 12.4k to 21.0k
    req/s on one client) and `--host` (IPv6; off loopback needs `--api-key`, judged by the address
    the host resolves to) done. Request framing follows RFC 9112 6.3: one parser, a bad or
    conflicting Content-Length is a 400, a Transfer-Encoding body a 501, and the connection closes
    after either. Open: TLS session resumption across connections (libxtc).)
21. **`/v1/rerank` and classifier heads.** Cross-encoder rerankers (bge-reranker, jina, gte,
    Qwen3-Reranker) and sequence-classification heads on the encoder path, with llama.cpp's and
    Cohere's request shapes; batched with other encoder work. Needs 5.13 for ModernBERT ones. (M) (**done 2026-11-25 for ModernBERT
    rerankers**: `/v1/rerank` (also `/rerank`, `/v1/reranking`) in the Jina/Cohere and TEI shapes,
    gte-reranker-modernbert-base within 2e-6 of llama.cpp. XLM-R rerankers (bge-reranker-v2-m3)
    done 2026-11-26.) (**2026-12-02**: Qwen3-Reranker, a causal reranker scored from the yes/no
    logits at the last position, within 1e-6 of transformers fp32 including 6k-token documents;
    one causal pass a document, about twice llama.cpp's time, one document at a time. Open:
    batching rerank and embeddings with other work (5.9). Jina is not planned (owner,
    2026-12-07: v2 is CC-BY-NC).)
22. **Decision models and `/v1/systemone`** (laya, the owner's typed-decisions fine-tune; llama.cpp
    `tools/server/server-decision.cpp`, TypeSafe API): the decision head on the encoder (5.13),
    the `systemone` chat template, the typed-question request (choice, score, noul), refusal of
    text generation. (M) (**done 2026-11-25**: the laya
    decision head, the `systemone` template and typed questions; on laya's public `typed-decisions`
    model status codes, choices, legends and error messages equal llama.cpp's over 13 recorded
    requests, probabilities within 2e-5. `--encoder-max-tokens` (8192) bounds a request; a request
    stops at its deadline or on hang-up. Other decision types (openjev, lev, kev, clef) refused.)
    (**2026-12-01**: `/v1/systemone/batch`, laya-serve's route, with its 413 limits (64 states,
    64 questions, 50,000 characters each); an over-budget batch is refused with 400 where
    laya-serve splits it; the parse is bounded and stops on hang-up or shutdown. `davros batch`
    takes encoder lines; `tools/convert_laya.sh` writes F32/F16/Q8_0 files. A laya fine-tune's F32
    and F16 GGUFs match laya 0.4.15 under PyTorch fp32 within 2.4e-6 on 300 states (Q8_0 does
    not meet a 1e-3 bar); 16-state batches run at or above PyTorch fp32 on 4 cores with gcc
    builds.) (**2026-12-02**: a file from `tools/convert_laya.sh` carries the checkpoint's
    `max_len`, and a state is cut to it as laya's `build_sequence` cuts it. Open: laya clamps
    fitted temperatures to [0.5, 5] and llama.cpp and davros do not, so questions with 11 or
    more options differ from laya by up to 0.34 (row 3-43 in wave 8).)
23. **More structured output:** regex and choice constraints, and grammar compilation at the
    speed of XGrammar's adaptive token masks for large vocabularies. (M)
    (**2026-11-30**: regex, choice and GBNF under vLLM's `structured_outputs` and `guided_*`
    names; unsupported regex features are a 400 by name; compile 50 to 257 µs. **2026-12-02**:
    repeats of an item that can match nothing (`(a*)*`, `(a?){0,200}`, `(.?){0,1000}`) compile and
    match: `(.?){0,1000}` takes 0.1 ms to compile and 1.0 ms a mask. **2026-12-03**: `(.?){1000}`
    and other repeats of one character or nothing compile without their empty match, so masks
    are 6 to 11 times cheaper ((.?){100} 50.2 to 5.9 ms a mask on Qwen3's vocabulary); repeats of
    longer nullable items keep llama.cpp's form, which costs less for them. XGrammar-style
    precompiled masks are not planned: a state's first visit stalls a batch by about 20 ms at most
    on a 150k vocabulary, 0.07% of mask calls, and cold time to first token grows 15 ms.)
    (**2026-12-26**, row 1-104: the matcher found a rule's alternatives by scanning the rule, so
    a step cost the alternatives' length: a 129-byte grammar (a 100-character literal repeated
    `{2000}*`, then a reference to its rule) held a 48-token request for 2.7 s on a Xeon 8488C,
    0.17 s now. The grammar keeps each rule's alternatives as a list. No limit was added:
    llama.cpp accepts the same grammar. Found by the GBNF fuzz target, as a 174-byte input.)
24. **Audio endpoints:** `/v1/audio/transcriptions` on Whisper (5.9, B22), then speech output if
    a model family is added. (M, after B22)
25. **An external KV-cache router interface:** KV block events (3.17 open) and a prefix-hash
    API, so a router in front of several davros servers sends a request where its prefix is
    cached (llm-d, SGLang router, Dynamo). (S–M)
    (**2026-11-30**: `GET /v1/kv_events` (SSE, vLLM's KVEventBatch JSON, resume by id with a
    gap event) and `GET /v1/kv_blocks` (a snapshot). Ids start at the process start time in µs,
    so a resume id from another run gets a gap; after a `lost` batch the snapshot is rebuilt from
    the pool; at most 8 subscribers and 16 MiB kept. The stream carries prompt token ids to every
    API key holder. Open: contiguous-KV paths, disk checkpoints, `medium` beyond CPU.)
    (**2026-12-03**: events without the paged cache (`--parallel 1`, device parts, MLA, recurrent
    models: each slot's KV and each prompt snapshot as chained full blocks, hashed as the pool's),
    medium GPU for an engine on device parts, and the disk checkpoints as medium STORAGE
    (`data_parallel_rank` 0, `/v1/kv_blocks` "storage", the in-memory hashes; losing the last one
    removes its blocks one by one, never clearing engine 0's). Open: a checkpoint another server
    wrote under an adapter or cache_salt is not published, since its key is unknown here.)
26. **OTLP export** of request traces (2.15). (S) (**2026-11-30**: request spans for the four
    generation routes. **Done 2026-12-02**: spans for the encoder routes (embeddings, rerank,
    systemone, systemone/batch) and each request's libxtc tail events as span events; the
    `xtc_trace` message ring is not exported, see 2.15.)

Not planned: prefill/decode disaggregation across machines (vLLM documents that it does not
raise throughput; survey §1.1), expert parallel and elastic EP, TPU support. Splitting prefill
and decode across the devices of one host is part of 5.4.
(**2026-12-27**: infire splits prefill and decode across two servers over RDMA and gives no
number for it; its case by reading is that a long prompt never delays another request's
tokens. The RDMA form stays not planned. A small form on the disk KV store, a request that
writes its prompt's checkpoint before it replies and a second server that loads it, is row
3-166, after v1; [report](research/infire-samir-vllm.md) §1.10.)

### Stage 4: Platforms (portability §5)

Every platform is a first-class target: Linux (glibc and musl; x86-64, aarch64 and riscv64),
macOS, Windows, FreeBSD, and Solnix (illumos). libxtc already builds on all five; davros has
to follow.

0. **CI on Codeberg.** A Forgejo runner, and the GitHub Actions workflows under
   `.github/workflows/` ported to it. (S) (**Not planned for Stages 1-5**, owner 2026-12-07:
   every merge is gated by the EC2 and LAN matrix.)
1. Linux aarch64 and musl, then macOS: CI jobs, ARM per-file dotprod flags, one topology
   module replacing the five `/proc/cpuinfo` parsers. NEON kernels for every GGUF quant (B23),
   so ARM is not limited to ternary models. (M) (**2026-12-03**: `make dist` on AArch64 builds a
   portable binary with a dotprod kernel copy chosen at start; the CPUID cache probe gives each CPU
   200 ms and walks every CPU only on hybrid parts, so a CPU that never runs no longer hangs every
   start. musl: gcc and clang on Alpine 3.22 pass every test binary under trapping UBSan (musl has no
   sanitizer runtimes), with 8 MiB thread stacks; the e2e scripts pass in a container with a 2 GB
   /dev/shm.)
2. FreeBSD and Solnix x86-64: feature macros, `gmake`, `-lsocket -lnsl`, the kqueue and event
   ports backends of libxtc. Hosts: nuc (FreeBSD, Radeon Vega M) and lixi (illumos, i9-12900H). (M)
   (**done 2026-11-25**: plain `gmake` on both; `gmake test` passes 139 binaries on FreeBSD 15.1
   with clang and ASan and on illumos with gcc under trapping UBSan (illumos gcc has no ASan);
   every e2e passes, except golden_regression's `/agent` case on FreeBSD, whose libm rounds
   `expf`/`sinf`/`powf` differently in the last bit and flips a near tie;
   [report](reports/platforms-2026-11-24.md). Open: libxtc unpoisoning the fiber stack after
   fault recovery under ASan (three test_server_procs cases skip under ASan on FreeBSD).)
   (**2026-12-26**, rows 4-51, 2-50: illumos builds again, on libxtc v2026.12.25; v2026.12.21's
   io_net.c asserted that `xtc_net_addr_t` holds illumos's 256-byte `sockaddr_storage` (libxtc
   report 62). `gmake test` passes 175 binaries on illumos with gcc 15.3 and clang 23 (the CPU
   engine: no GPU module and no encoder file is exercised there) and on FreeBSD 15.1 with
   clang 19, and the server's e2e pass on illumos with gcc. With the new libxtc an engine
   process's crash on illumos cost two restarts and one more failed request: its "started"
   record could lose the race with the crash, so the next engine process ran the crashing
   job again. The engine now waits for that record to be written before a job's first device
   step (row 2-50): `e2e_engine_process` passes 83 checks on illumos and on FreeBSD, and no
   longer accepts a second death on any platform. These illumos and FreeBSD runs were on the
   same libxtc and the same two changes, before their rebase onto rows 1-97, 2-47 and 2-48;
   a rerun on the merged commits is owed. FreeBSD's ports gcc14 needs ASLR off and
   `-lexecinfo` (row 4-53).)
   (**2026-12-26**: the illumos rerun on the merged commits passed: gcc 15.3 and clang 23
   release at 0 warnings, `gmake test` 175 binaries with each, `e2e_engine_process` 88 checks.
   Row 4-53: with a FreeBSD compiler that is not clang, `gmake debug` and `gmake test` run their
   sanitizer builds with ASLR off (proccontrol), which gcc's libasan needs there; the gcc14 build
   still stops at the link on `backtrace_symbols_fd` (libxtc report 65), and davros adds no
   `-lexecinfo`. FreeBSD has no dependable run of today's merges: its one host faults (4-68).)
   (**2026-12-29**, row 4-75, done, with the server's two contexts of KV: off Linux the KV
   sizer no longer counts the model's own mapped file as room. FreeBSD takes the mapped
   weights off its count as far as the count holds them, and leaves the system's free
   target and 256 MiB alone; Windows and illumos take off the mapped bytes not read in yet
   and a reserve. A 7.5 GiB model with 12.6 GiB free on FreeBSD read 11.4 to 18.3 GiB from
   disk at each start (95 to 151 s); it now reads its file once at a first run and under
   0.6 GiB at later ones. A `--parallel` server zeroed two whole contexts of KV at start-up
   off Linux, which pushed such a model out of memory; a zeroed buffer is now committed as
   it is written, as on Linux (FreeBSD: ready in 1.3 to 1.6 s where it took 59 to 66, ten
   starts each). A `--ctx-size` the room cuts is said on stderr. Open: on FreeBSD a restart
   with about 1 GiB free after the earlier server was killed, with other files read since,
   still reads the whole model again (the page daemon frees the model's unreferenced pages
   first: ten of ten starts in that state, none otherwise); the Windows sizer does not see
   a job's commit limit, where a larger pool can now leave a server one slot; a server's KV
   can still reach twice the room when an exclusive request fills its own context beside a
   full pool, on every platform; a second server on a model another process holds is sized
   low on Windows; the Windows reserve is one host's figure. Not measured: the two changes
   together on Windows with a model that fills most of memory; macOS.)
   (**2026-12-30**, rows 4-81, 4-78, 4-76: three of the 2026-12-29 note's open points are done.
   FreeBSD: a restart with about 1 GiB free no longer reads the whole model again (0 of 6
   starts, 106 to 706 MiB, ready in 2 to 5 s, where it read 7.1 to 7.4 GiB in 57 to 59 s in 6 of
   6), and a clean stop no longer leaves a 512-token pool; a first run on a cold file is
   unchanged. Windows: under a 12 GiB job limit a `--parallel 4` server on a 7.7 GiB model, with
   29 GiB available, serves four slots where it served one; with the system's commit short it
   leaves 2 GiB for other processes; a limit on an outer job is not seen from a job nested in
   it. The two changes of 2026-12-29 together on Windows, with a model that fills most of
   memory, are now measured: no second read of the file, ready in 6.4 to 7.6 s where it took 81
   to 83. Still open from that note: twice the room beside a full pool (row 3-169), a second
   server on a model another process holds (row 4-79), the Windows reserve (row 4-80), macOS.)
   (**2026-12-28**, row 4-69, done: FreeBSD, illumos and Windows load a model that fits in
   memory as Linux does: the repacked weight forms, and the file read in once start-up has
   sized its memory. FreeBSD's native `gmake test` passes with clang and with the ports gcc
   14 (175 runs each), as the AVX2-level build does. A second, independent review ran each
   fix on the platform where the first had found it failing. Open, and required before the
   release: off Linux the KV sizer still counts the model's own mapped file as free memory,
   so a server whose model and KV pool do not fit together pages at start-up (on FreeBSD
   the first token came after 105-125 s against 63 s before this change; one run a state).
   Also open: `--rpc-worker` reads no file in; macOS is untested. Since closed: on Windows a
   repacked load gives the file's pages back (row 4-76), and a test fails when start-up's
   read-in moves ahead of its sizing (row 1-132).)
   (**2026-12-27**, row 4-74: davros pins libxtc v2026.12.26. Its configure no longer takes
   the execinfo backtrace tier on the BSDs, so FreeBSD's ports gcc 14 links the sanitizer
   builds (libxtc report 65): `gmake test CC=gcc14 CXX=g++14` builds all 174 test binaries,
   none before, and 173 pass; `gmake debug` gives an ASan `./davros`. The one failure, with
   gcc and with clang, is on the native AVX-512 build: eight checks that the loader repacks
   Q8_0 rows, which it does not do off Linux (row 4-69, open); the AVX2-level build passes
   all 175 runs. FreeBSD now runs on EC2 (15.2, two builds), since the LAN host is unsound.
   The release also fixes two use-after-frees in libxtc's own wait records at a loop's
   teardown, found from davros's report 67, and logs at debug level each proc it frees
   that had not unwound; `e2e_engine_process` and `e2e_server_io` fail when an ordinary
   drain prints that line. It costs 0.2% at 4 concurrent requests with `--isolate-engine`
   and nothing measurable elsewhere. Still open on davros's side: a request waiting for a
   restarted engine when the restart budget ends is cut with no answer (row 2-55b, libxtc
   report 68).)
   (**2026-12-26**, row 4-63: `--isolate-engine` starts on FreeBSD. Its engine process runs
   `davros_main()` on a thread, and that function's frame was 4.67 MB (four model headers of
   1.5 MB each, by value), more than the 2 MB a thread gets there: the engine process died
   before it loaded the model, and on Linux `davros --version` died under `ulimit -s 4096`.
   Those objects are static now and the frame is 24,960 bytes with gcc and 16,840 with clang;
   the build warns when `davros_main`'s frame passes 64 KiB, and the engine process's thread
   asks for 8 MiB whatever the host's default. On FreeBSD 15.1 `e2e_engine_process` passes 71
   checks where the server on the commit before exits before it is ready; on Linux a prompt
   run and the server work down to `ulimit -s 256`. illumos has the same 2 MB default (see
   the note above for its state on libxtc v2026.12.25). Open, row 4-66: six functions
   off the engine process's path still keep a 1.5 MB header on the stack (`davros fit`,
   `--quantize`, the imatrix pass, and a served model's load in the server process).)
3. Windows: the thread pool, sockets and process spawn through libxtc (it builds with MinGW
   and MSVC), the console-control shutdown path, and a `CreateProcess` agent sandbox. Hosts:
   wina and wini. (M–L)
   (**2026-12-10**, rows 4-10, 4-45: the agent's command tool runs on Windows under the POSIX
   tool's allow-list and limits: `ls`, `cat`, `id` and `uname` run their System32 twins, found
   through `GetSystemDirectoryW`, under a restricted token in a job object (time, memory and
   one-process limits), and `echo`, `pwd` and `date` answer inside davros on every platform. The
   Windows e2e failures left after 4-21 are fixed, and `--host 0127.0.0.1` without `--api-key` is
   refused as on Linux instead of being read as loopback.)
4. riscv64 with RVV kernels for the hot quants. Hosts: rv and lixr (SpacemiT X1/A100). (M)
   (**done 2026-11-25** on lixr: gcc and clang `make test` pass; RVV 1.0 kernels for Q8_0, Q4_K,
   Q6_K (bit-identical to scalar) and F16, chosen at run time through riscv_hwprobe; 1.7B decode
   on 8 cores Q8_0 2.77 to 6.00 tok/s, Q4_K_M 1.98 to 5.92.)
   (**2026-11-26**: RVV 1.0 dots for every quant type (Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q4_K,
   Q5_K, Q6_K, Q3_K, Q2_K; bit-identical to scalar) and F16, at the smallest register group the
   data fills and with deferred block-sum moves; SmolLM2-1.7B on lixr's 8 cores Q8_0 7.75 tok/s,
   Q4_K_M 7.43, Q4_0 7.51, Q5_K_M 6.87, Q3_K_M 5.87, Q2_K 6.41: 1.25x to 5.1x master and 1.6x to
   2.6x llama.cpp's RVV build ([report](reports/rvv-2026-11-25.md); A/B at load 5-10). VLEN 128,
   512 and 1024 checked under qemu only. Open: vector detection off Linux; RISC-V multi-token
   dots for prefill and batched decode; Q3_K's scalar scale decode.)
   (**2026-12-02**: Q3_K's scale decode and offset run in the vector code (SmolLM2-1.7B Q3_K_M
   1.15 to 1.58 tok/s on rv). Open: vector detection off Linux; RISC-V multi-token dots for
   prefill and batched decode.)
   (**2026-12-03**: RVV detected on FreeBSD riscv64 (AT_HWCAP; a cross-built davros answers on
   RVV in the FreeBSD qemu guest, and on the scalar path with V off); four-token Q4_K and Q6_K dots
   for batched decode, about 1.2-1.35x; matmul_rvv.c builds with gcc 13. Open: RISC-V multi-token
   dots for prefill.)
5. macOS (arm64 and x86-64): the kqueue backend, the Accelerate-free CPU path, then Metal
   (5.3, 5.14). (M)
   (**2026-11-27, arm64**: on an EC2 `mac-m4.metal` (M4, 4 P + 6 E cores, 24 GB, macOS 15.8)
   `make release` builds with 0 warnings and `make test` passes all 145 binaries under ASan,
   after two macOS fixes: the per-thread scratch buffers' exit hook read thread-local storage
   dyld had freed, and free RAM was all of physical memory. SmolLM2-1.7B Q8_0 serving at 4
   threads, 64-token replies, against llama.cpp's CPU build (`6d8a888`, Metal off): c1 27.7
   tok/s against 30.2, c4 55.4 against 70.9, c16 62.5 against 88.4. These predate the Q8_0
   sdot lane tile (`cd020dc7`), the i8mm tiles (`14e0f8c6`) and clang's `-mcpu=native` (row
   4-29), so they are re-measured on master before any kernel work. Open: the batched NEON
   path on the M4 (c16 TPOT 220 ms against 81), x86-64 macOS, Metal. macOS CI: no standing
   runner; EC2 Mac instances when a change needs them, owner 2026-12-07.)
6. Each platform's GPU path: Vulkan on FreeBSD (nuc's Radeon) and Windows (Arc, wini/wixi), CUDA
   on Windows, the NPU on wixi (5.7). (M) (**2026-11-24, Windows**: MSVC builds master with 0
   warnings and `--quantize` writes the same bytes as on Linux; on wini's Arc 140V `test_vk_ops`
   148/148 and `test_vk_model` pass, the server answers on the GPU, and SmolLM2-1.7B Q8_0 serves
   154-157 tok/s at c16 against llama.cpp's Vulkan build 138-155.)
   (**2026-11-27**: every test builds and passes with MSVC on x64 and ARM64 (ctest 148/148 on
   wini and wina); the e2e scripts run under Git Bash; NEON on Windows ARM64 (SmolLM2-1.7B Q8_0
   15.2 tok/s on a Snapdragon 8cx Gen 3 against master's scalar 5.1, 12.4-12.7 without the
   opt-out below). davros opts out of Windows power throttling (EcoQoS), which had halved every
   Windows CPU number: on the 258V at 8 threads SmolLM2-1.7B Q8_0 decodes at 34.3 tok/s against
   llama.cpp's 30.6, prefill 119 against 98, c16 serving 30.0 against 27.1; Q4_K_M decode 46.8
   against 44.9, prefill 147 against 202, c16 36.9 against 49.4. Open: Q4_K_M prefill and
   serving against llama.cpp on wini, the SIGTERM e2e checks under Git Bash (TerminateProcess),
   CUDA on Windows.)
   (**2026-12-26**, rows 1-100, 1-96, 1-108, 1-109, 1-111, 4-52, 2-37: Windows ctest was failing
   in more than half of its runs on a Windows Server 2022 builder: with MSVC 18 of 30 runs had
   a failed test, with clang-cl 21 of 30, from tests that depended on timing, on a 32-bit
   `long` or on a shared temporary directory. With the tests fixed, 0 of 30 with each; no
   product code changed for those. On Windows `--expert-stream` waited 2 s a layer and then
   took its experts from the mapping; with libxtc v2026.12.25 it reads them (4-52), and says
   that its reads are buffered there. A crash on Windows leaves libxtc's dump, which the e2e
   now requires (2-37). Row 1-110: a test read an uninitialised struct, which FreeBSD's gcc
   14 showed.)
   (**2026-11-25, FreeBSD**: Vulkan on the nuc's Radeon Vega M (Mesa RADV) builds with plain
   `gmake VULKAN=1`; test_vk_ops, test_vk_model, the server and e2e_gpu_split pass; 1.7B decode
   GPU 34.4 / CPU 14.3 tok/s on Q8_0 and 40.1 / 24.2 on Q4_K_M. The engine waits for the GPU on
   its device thread there, because libxtc's `xtc_accel_wait_fence` is Linux-only (a libxtc
   gap: the sync-file fd is pollable on FreeBSD too).)
   (**2026-12-02**: CUDA on Windows: CMake with `-DDAVROS_CUDA=ON` builds `davros-cuda.dll` with
   MSVC and CUDA 12.9, 0 warnings; on an EC2 g4dn.xlarge (Tesla T4, Windows Server 2022)
   test_cu_model, test_cu_ops and test_cu_prefill pass and the GPU e2e scripts pass under Git Bash.
   FreeBSD's Vulkan waits for a step on libxtc's fence wait (21.13 added it there), not on the
   device thread.)

Solnix sparcv9 waits on the big-endian decision.

(**2026-12-11**, rows 4-38, 4-46, 4-49, 4-50: the release machinery for v1. A release ships a
source tarball (`make dist-src`, byte-identical across hosts), the glibc binary tarball, a fully
static musl binary, `.deb`, `.rpm`, `.apk` and Arch packages with the Vulkan module, a Homebrew
formula, `install.sh` and `SHA256SUMS`. `tools/release/build-all.sh` builds them in containers on
any Linux host and `check-all.sh` installs and runs each; `release.yml` runs one job per format
and publishes only on a tag ([RELEASING.md](RELEASING.md)). `make install` and a `VERSION` file
for tarball builds; `make dist` names the missing `libstdc++.a` and its package before it
compiles; the Ubuntu 22.04 and Alpine Vulkan builds have no warnings. Open: the v0.3.0 tag and
release (the owner's); the CUDA, HIP and OpenVINO modules are not packaged.)
(**2026-12-25**, rows 4-56, 4-57, 4-58, 4-59: the portable build's kernels. `make dist` compiles a
file at the baseline unless a rule gives it more, so a file that picks its AVX path at compile
time ran scalar in every released binary: MXFP4's dot (GPT-OSS 7.46 against 28.4 tok/s), F16 and
ternary batches (F16 4-row steps 67 against 183 tok/s) and the temperature pass. Each now has
baseline, AVX2 and AVX-512 copies chosen at run time; `make check-dist-isa`, part of `make test`,
fails for any such file without a rule; and the release check runs the released binary beside a
native build on each model given (same greedy text, at least 0.9x the decode rate).)
(**2026-12-26**, row 4-65: packages build from a commit past its tag, so a release can be
rehearsed before the tag exists. A commit `<n>` past v0.2.0 is `0.2.0+<n>.g<hash>` for deb and
rpm, `0.2.0_git<n>` for apk and `0.2.0.r<n>.g<hash>` for Arch, each sorting above its tag and
below the next. Before, the rpm, apk and Arch builds refused such a version. A tag's package
names are unchanged, and `make check-pkg-versions`, part of `make test`, holds the forms.)

### Stage 5: Devices, placement and models (models §4–§5)

davros runs one model across every processor on the machine. The engine sees devices only
through the backend vtable (unit of work: a layer range for a batch of rows, models §4.1),
and a placement planner decides which device runs which layers and which rows.

1. (**done 2026-11-16**, d64b7e7: `include/backend/backend.h`; Vulkan is `davros-vulkan.so`,
   which `davros` loads with `dlopen`, so the binary links no vendor runtime; a part holds a
   layer range on the CPU or the GPU; `--gpu-layers N` splits a model, run one part after the
   other; the module only loads with the davros build it came from.)
   **Backend vtable** (models §4.2) with the CPU path wrapped in it: `submit(layer range,
   rows)`, a completion per step, per-device KV, memory accounting. Needs reentrancy (1.5) and
   one KV descriptor for the four KV layouts (models §1.2). Each GPU and NPU backend is a
   `dlopen` module behind it (decision 2026-11-15): one versioned entry point, the module
   found next to the binary or on a search path, and a clear message when a device is asked
   for and its module or runtime is missing. Vulkan moves out of the binary first, so `make
   VULKAN=1` builds the module and the main binary no longer links `libvulkan`. The release
   ships the modules beside the binary. (M)
2. **Vulkan to full coverage.** In order of measured gap:
   - batched decode, 8-bit KV and the 17+ row path (**done 2026-11-30**, w7-vk: `--kv-type i8` on
     the GPU, also under `--isolate-engine`; matvec_q8 to 64 rows; F16 KV unchanged);
   - prefill matmul (**done for Q8_0**: int8 cooperative matrices on the RTX, 5680 tok/s at 512
     rows against llama.cpp coopmat1 5607 for SmolLM2-1.7B, 1560 against 1944 on Qwen2.5-7B; a
     tiled integer-dot matmul on GPUs without cooperative matrices, Iris Xe 2.22 to 0.96 s;
     [report](reports/vulkan-2026-11-30.md));
   - matvec at one row (**done**: at parity with llama.cpp tg128 on 1.7B and 7B, Q8_0 and Q4_K_M;
     the 27.8 ms host-time figure was the profile mode);
   - Q4_K/Q6_K natively (**decode done**, matvec_kq: Mistral-7B 28.6 to 18.8 ms a token,
     llama.cpp 19.8; **prompt done 2026-12-02**: Q4_K and Q6_K prompt steps run on int8
     cooperative matrices, the weight type a specialization constant so Q8_0's pipeline is
     unchanged, each type in a tile shape of its own (a sweep of 16 on the RTX); Mistral-7B
     Q4_K_M 512-row step 399.9 to 370.6 ms on the RTX, 6 rounds, Q8_0 unchanged; a barrier audit
     (`tests/vk_barrier_audit.sh`) leaves out each `vk_barrier()` in turn and finds 28 of 34
     caught by a test on a T4, the rest named in its
     [report](reports/vk-barrier-audit-2026-12-02.md); 2026-12-04: the Q4_K prompt tile shape picked
     by timing it on GPU timestamps at load, and its scales applied per element on NVIDIA's
     accumulator layout: T4 SmolLM2-1.7B Q4_K_M 512-row step 180.6 to 160.7 ms, Mistral-7B 687.8
     to 642.6);
   - the F16 prompt tile on NVIDIA's driver 620.70.10 (**2026-12-27**, row 5-329): that driver, the
     AWS Deep Learning AMI's, loses the device (`Xid 109`) on the large cooperative-matrix tile
     at k slices of 64, 4 to 17 s after its first use, on an A10G and on an L4; driver
     580.196.11 runs it on the same instances. A model with F16 or BF16 weights then answered
     503 and exited within a few requests of steps past 64 rows, and an embedding model fell
     back to the CPU without saying so (row 2-59). The tile now takes k slices of 48: the same
     bits on every weight type and both cards, no loss in 300 s, and a test that runs the tile
     for 30 s and fails with 64 on that driver. Against 64, for as long as 64 runs, 48 is 11 to
     14% slower a prompt step on 620.70.10. On 580.196.11 it is 4% faster at 128 rows and 10% at
     512 on the A10G, and 2 to 9% slower on the L4; that driver runs this tile 2 to 3 times
     slower than 620.70.10 does (one L4, the driver changed under it). Other driver versions
     are untested, thor's among them. A 64 x 128 tile has the same bits and has not hung. It is
     faster than 48 on the A10G at every step size and on the L4 at 128 and 256 rows, and on a
     T4 (the same driver) it is 12% faster at 128 rows and 10 and 13% slower at 256 and 512.
     So it is not the default: the best shape differs by card (row 5-335);
   - TTFT under load (the 3.6 step budget); (F16 KV is the default since 2026-11-30, `--kv-type`
     picks f32 or i8;) (attention that splits long contexts done
     2026-12-02: decode's attn_gqa and the prompt rows' attn_rows split a context of 1,024+
     positions in 512-position chunks; T4 16-row chunk after 7,900 tokens -10.4%, RTX -20%);
     fused norm and matvec (norm and quantize in one dispatch done 2026-12-03: decode 1.5-3.7%
     faster on the RTX); overlap of the next step's sampling with the GPU;
   - every other GGUF quant natively; QK-norm, sliding windows; (ternary I2_S done 2026-12-03:
     BitNet b1.58 2B4T's projections at 2 bits on the device, RTX decode 94 tok/s at 1 sequence
     and 678 at 16; a ternary output head of its own stays on the CPU);
     MoE with expert gather (a mat-vec for decode-sized MoE steps done 2026-12-04: one-sequence
     decode -45% TinyMixtral and -51% Qwen3-0.9B-A0.6B on the RTX, prompt steps unchanged); the
     paged KV of 3.3 (YaRN done 2026-12-02: rope.comp computes
     rope.c's ramp and amplitude, relative L2 4.6e-6 against the CPU; LongRoPE and partial RoPE
     still refused);
   - the CLI and REPL on the GPU (the CLI's `--prompt` done 2026-12-11, below; the REPL is
     refused with a reason, row 5-225);
   - `--gpu-attention gqa` as the default once measured on a G = 7 model in serving.
   (L)
   (**2026-12-11**, rows 5-11, 5-226: `davros --prompt` with `--device vulkan|cuda|hip` starts the
   engine `--server` starts, with one slot and no listener, and runs the prompt through its batch
   core, so the CLI's text is the server's for the same prompt and settings (e2e_cli_device 6 of
   6 on floki's RTX with CUDA and Vulkan, arnold's UHD 630 and llvmpipe). When the placement
   leaves no layer on the device (`--gpu-layers 0`, or `--placement auto` picking the CPU), the
   CPU CLI runs the prompt. Open: the REPL on a GPU (5-225).)
   (**2026-12-12**, rows 5-13, 5-205, 5-143: GPT-OSS runs on Vulkan and CUDA (its routing, router
   and expert biases, clamped SwiGLU and file-kept Q8_0 embedding table; MXFP4 experts stay in the
   GGUF's 17-byte blocks, not converted), and Gemma 3 on both (post-norms, GeGLU, its scales and
   the sliding layers' own RoPE base); GPT-OSS-20B's greedy text equals the CPU's on Vulkan (3
   chat prompts) and on CUDA with `--n-cpu-moe 16` on an 8 GB RTX. On a GPU that uses host memory a step runs as submits of
   bounded work with bounded dispatches, so a 256-row GPT-OSS-20B step on a UHD 630 runs with no
   i915 reset and the same bits (matmul_q8 on emulated integer dots too, which only the tests
   force: row 5-312, a 0.47-0.63 s dispatch against i915's 640 ms preemption timeout);
   moe_mm skips a tile's columns past its expert by subgroup (RTX
   moe_mm -41-49%). A step run as several submits fails when the kernel cancelled an earlier one,
   not only the last. Against llama.cpp with identical settings on floki's RTX 3070 Ti, GPT-OSS-20B
   with `--n-cpu-moe 16` serves 0.26-0.29x llama.cpp CUDA
   ([report](reports/gpt-oss-20b-floki-llama-2026-12-11.md)): the CUDA split's host side, rows
   5-223 and 5-224. Open in 5-13: Gemma 4 (5-221), Qwen3.5/3.6 (5-215), Phi, Llama 4, MLA,
   Mamba and Nemotron-H; GPT-OSS beside the MoE split on Vulkan (5-222).)
3. **Metal** (models §3.2). UMA: weights used in place from the mmap. Needs NEON kernels (4.1)
   for the CPU half of a split. (L)
4. **Placement across CPU, GPU and NPU.** One planner assigns every layer, the output head
   and the KV of each sequence to a device, from each device's measured speed and free memory,
   and keeps every device busy:
   - **Layer split with both sides working.** Layers that do not fit on the GPU run on the
     CPU. Batch N's CPU layers run while batch N+1's GPU layers run, so neither side waits.
     llama.cpp's `-ngl` runs the two in turn: its scheduler pipelines only across several
     non-CPU devices (`src/llama-context.cpp:580-603`).
   - **MoE split.** Attention and shared experts on the GPU, routed experts on the CPU, and
     a GPU cache of hot experts fed by davros's expert-hit counters (llama.cpp
     `--cpu-moe`/`--n-cpu-moe`/`--moe-cache-mib`, models §4.3).
   - **Prefill and decode on different devices of one host.** For example, the NPU or the
     iGPU takes prefill chunks while the dGPU decodes (models §3.2, Intel NPU).
   - **Rows by speed.** When two devices both hold a model, the scheduler sends each step's
     rows to the device that finishes them first.
   - A per-device layer packer with budgets net of scratch and workspace, refusing layouts
     that do not fit (ds4 §4.16), plus `--n-gpu-layers N|auto` and a per-tensor override
     (`-ot`).
   - `/metrics` reports each device's busy share (the 2026-11-13 device-utilisation
     metrics), and the planner moves work when one device idles.
   Done when a model larger than VRAM serves faster on CPU+GPU than on either device alone,
   on floki and on an EC2 GPU host; for a MoE split, throughput at least the best of the CPU
   alone, the GPU alone and the in-turn split, with experts moved to the GPU when VRAM allows
   (owner, 2026-12-07: the 80%-busy clause is dropped, as the host's expert work bounds it). (L)
   (**Met 2026-12-08**, row 5-126: on an L4 the MoE split serves Qwen3-30B-A3B Q8_0 1.9-2.5x the
   CPU alone and 1.4-1.7x the in-turn split with every expert on the CPU, and Q4_K_M, which fits,
   on the GPU alone; on floki's 8 GB RTX the split serves Q4_K_M 1.4-1.5x the CPU alone and
   1.1-1.2x the in-turn split at 1 and 4 requests, a tie at 16.)
   **2026-11-16, first pass** (a63d151 .. 3c6b82b): per-device threads (`cpu0`, `gpu0`, busy
   time per device in `/metrics`); the two-group layer pipeline; rows by speed
   (`--placement data`, an idle route is woken only when its gain after its measured drag on
   the busy route beats the busy route's by 1.25x); `--placement auto` (keep a model that fits
   whole; split from VRAM and per-layer probe times; pipeline only from the probed request
   count; data only above +10%). Measured on floki: Qwen2.5-7B Q8_0 c1/c4/c16 5.4/2.7/9.5 tok/s
   on the CPU alone against 14.0/15.9/31.4 split (19 GPU layers); `--placement single` equals
   master. Not met: both devices above 80% busy (the 9 CPU layers bound the step, the GPU sits
   at 18-26%), and data mode cannot beat the RTX alone for a 1.7B model (GPU 11.4 ms for 16
   rows against the CPU's 32 ms for one). Open: the MoE split, prefill/decode on different
   devices, re-picking the split as the load changes (it moves KV between devices), and a run
   on an EC2 GPU host.
   **2026-11-17** (4c71f05 .. b26b91f): the split is probed at the step size `--parallel`
   requests make; for a model that fits, auto measures the GPU, the CPU and both and serves on
   the fastest, so a GPU slower than the CPU is left out (arnold's GTX 1050 Ti on NVK: 12 tok/s
   against the CPU's 43 at c16, where auto on master stayed on the GPU); data mode routes a
   repeated prompt to the device holding its prefix (F7); pipeline groups rebalance (F8); the
   CPU probe is a one-slot part (F10). Designed, not built: the GPU part's KV in blocks
   ([docs/design/gpu-paged-kv.md](design/gpu-paged-kv.md): +1 to 2 GPU layers for the 7B) and
   the MoE split ([docs/design/moe-split.md](design/moe-split.md)). Still not met: both devices
   above 80% busy (floki's 7B: GPU 27-38%).
   **2026-12-02, the MoE split** (backend ABI 13, `host_ffn_supported`;
   [report](reports/placement-moe-2026-11-30.md), [design](design/moe-split.md)): `--cpu-moe`,
   `--n-cpu-moe N` and auto on Vulkan and CUDA. The GPU part runs every layer's attention and the
   FFN of the layers it holds; at a host layer the device thread hands the rows to the CPU's own
   router and experts from the mmap (`engine/host_ffn`). On Vulkan, prompt steps of 256 rows or
   more stream each host layer's experts to the GPU over a transfer queue, beside compute, and
   run them there (llama.cpp's op offload); the crossover is measured at start. auto sizes the
   split by the part's own measured bytes. Refused: `--n-cpu-moe 0` means no split (as llama.cpp),
   `--cpu-moe` on a dense model, with `--isolate-engine`, and on HIP until it has run on an AMD GPU.
   Qwen3-30B-A3B Q4_K_M on floki (RTX 3070 Ti 8 GB, 16 requests, 8 interleaved rounds): 14.0/23.1/
   35.1 tok/s c1/c4/c16 against llama.cpp Vulkan `--n-cpu-moe 36` 17.8/27.4/30.3 (0.80x/0.86x/
   1.17x; 0.76x/0.81x/1.16x without the three rounds run at load 12-13) and the CPU alone
   7.6/9.1/10.0; median TTFT c16 8.2 s against 15.1. A split's greedy text follows neither the CPU
   nor the GPU running the whole model more closely than those two follow each other (TinyMixtral,
   24 prompts: split = whole-model GPU on 13, split = CPU on 9, GPU = CPU on 12): GPU attention
   numerics, not the split; the e2e compares next-token log-probabilities with the whole-model GPU
   over 8 prompts. Open: c1 decode (TPOT 52 against 32 ms: the GPU segments and the host experts
   run in turn; the two-group overlap and fewer dispatches per GPU layer are not built), GPT-OSS on
   the GPU path, expert kernels on CUDA (5-18), a GPU cache of hot experts, prefill and decode on
   different devices, re-picking the split as the load changes. Still not met: both devices above
   80% busy (not measured for the split).
   (**2026-12-03**, w8-place: `--override-tensor`/`-ot` (llama.cpp's flag: regular expressions
   over tensor names move chosen MoE layers' experts to the CPU; a CPU pattern that matches no
   tensor is refused) and `--n-gpu-layers`/`-ngl N|auto`; `--placement auto` stops its extra probe
   rounds after 10 s and caches its layer split, so a restart is ready in 1.7 s instead of 9.2 on
   the UHD 630; MoE split steps of a few rows run in two overlapped row groups where a whole-step
   probe measures them faster (on for the UHD 630, 2-row steps 236 to 189 ms; off on the RTX,
   where two groups lose); a GPU cache of hot experts beside the split's host layers,
   `--moe-cache-mib N|auto` (opt-in; log-probabilities within 0.11 of the uncached split on
   Qwen3-30B; its serving speed is not measured yet). An EC2 L4 serves Qwen3-30B-A3B Q8_0,
   larger than its memory, 1.45x/1.41x/1.48x the CPU alone at 1/4/16 requests; the L4 was busy 4%
   because CUDA then had no expert kernels (they landed the same day, 5.5). Open: caching the
   overlap probe's decision (wave 8 row 5-124), the dense split re-picked as load changes (5-114),
   both devices above 80% busy.)
   (**2026-12-06**, w8-place, rows 5-20, 5-114 and 5-22: measured, not built. After 5-25, which
   costs an auto split the way it runs and weighs the CPU alone, `--placement auto` picks the same
   placement at every request count on each measured host. SmolLM2-1.7B Q8_0 with 2.0 GB free
   runs on the CPU alone from 1 to 32 requests beside floki's Iris Xe and arnold's UHD 630 (22 of
   22 starts), and Qwen2.5-7B Q8_0 on floki's RTX 3070 Ti keeps as many layers on the GPU as its
   memory holds at 1, 4 and 16 requests (26, 26 and 23 of 28); the load changes only serial
   against two groups, which the batch core already chooses each step. A re-pick that moves live
   requests' KV between devices would never fire there, so it is not built. Devices do idle under
   those splits (the RTX's CPU part is 27% busy at 1 request, its GPU part 52% at 16), but no move
   fits or pays: the idle GPU already holds what its memory allows, and the idle CPU is the
   slower device per layer. Both devices above 80% busy stays open.)
   (**2026-12-10**, row 5-19: prefill and decode on different devices of one host, measured on
   wini, where the Arc 140V and the NPU share one memory system: with the NPU running prompts the
   Arc's decode TPOT rises 18-46%, and a built mix served 0.68-0.93x the Arc alone at 4 and 16
   requests, never the +10% `--placement auto` needs
   ([report](reports/npu-arc-contention-wini-2026-12-10.md)). `--device` with a GPU beside
   `openvino` stays refused and cites the report. Open: a discrete GPU beside an NPU (5-216).)
   (**2026-12-24**, P0 item 5: `--placement auto` on wini (Arc 140V, Lunar Lake, its NPU): no mix of
   the CPU, the Arc and the NPU beats the Arc alone for SmolLM2-135M/1.7B and Qwen3-0.6B, and auto
   now picks the Arc alone for all three: data mode must also win on prompt rows, each device's
   prompt step timed alone and beside the other (SmolLM2-135M read data +36% on decode alone and
   served 32% below the Arc at one request); the pick flipped on 16 of 18 starts before, 0 of 13
   after ([report](reports/placement-auto-wini-2026-12-24.md)). Open: data's admission still
   weighs decode rates alone, and the decode test's start-to-start noise near the bar.)
   (**2026-12-22**, rows 5-262, 5-269: a streamed CUDA prompt step routes on the GPU first and
   copies only the experts its rows pick (a 265-token Qwen3-30B-A3B prompt copied 12.4 GB before),
   shared-expert models and Qwen4 stream too (the shared expert stays on the GPU), and the CUDA
   stream row count is capped at 256. thor (RTX PRO 4000), against llama.cpp CUDA at the same
   flags: Qwen3-Coder-30B-A3B TTFT 0.51x/0.50x at c1/c4 and tok/s 1.36x/1.65x; Qwen4-35B-A3B
   TTFT 1.06x/0.63x, tok/s 0.95x/1.30x. floki Qwen3-30B-A3B TTFT 913 against 763 ms: its PCIe copy
   bounds it. Open: a stream count keyed by the GPU's host link, hot experts kept resident for
   streamed steps, filling only the picked experts, and the same pick-only copy on Vulkan.)
   (**2026-12-25**, row 5-302: CUDA decode steps keep K-quant experts on the 8-bit GEMV while the
   step gives each expert at most 4 entries on average (rows x top_k / experts: to 64 rows for
   Qwen3-Coder, 128 for Qwen4), and the GEMV takes an expert's entries 8 at a time. thor,
   Qwen3-Coder-30B-A3B whole, 16 requests: TPOT 37.95 to 30.72 ms (0.81x master), 1.05x llama.cpp's
   29.28 where it was 1.30x; 1 and 4 requests and Qwen4 unchanged; KL unchanged within the
   bootstrap. The bit switch is in 3.18's list.)
   (**2026-12-25**, row 5-305: the MoE split's device thread polls for a segment's end, the CPU's
   Q5_K row dot sums a block in vector registers, and each CPU layer's Q8_0 shared expert runs on
   the GPU with the host's arithmetic (backend ABI 32), all with the same bits. thor, the owner's
   Qwen3.6-35B-A3B UD-Q4_K_M as the CUDA split, against llama.cpp v1.1.1 at identical config (2048
   tokens a pass on both): decode 0.937x / 0.876x / 0.796x llama.cpp's time a token at 1/4/16
   requests, where master was 1.010x / 0.956x / 0.896x. The earlier 1.13x-1.30x compared 512
   tokens a pass with llama.cpp's 2048. Open: the split's default tokens a pass for decode-heavy
   load (5-321), the router on the GPU (it changes bits).)
   (**2026-12-25**, rows 5-278, 5-280: the CUDA split's stream row count follows the GPU's host link
   (Linux sysfs, the slowest and narrowest of the card and every bridge above it; PCIe 5.0 x16 gives
   128 rows, an unknown link 256), and its staging fill uses streaming stores, chosen at run time
   (one layer 14.1 to 10.3 ms, level with the GPU's side). thor, Qwen3.6-35B-A3B UD: TTFT 0.80x and
   0.62x at 164 and 216 tokens (the count), 0.91x and 0.84x at 750 and 1900 tokens (the fill); KL
   against llama.cpp's CPU base unresolved apart (6.75e-3 against 6.58e-3). The count is a bit
   switch, in 3.18's list.)
   (**2026-12-25**, row 5-308: the same file runs whole on an NVIDIA A10G through Vulkan (coopmat,
   22.51 GB on the device): greedy equal to the CPU's on 3 chat prompts; KL 40 x 512 chat-wrapped
   against llama.cpp v1.1.1's CPU base 6.30e-3, llama.cpp's own Vulkan 6.20e-3, the paired
   difference not resolved.)
5. **CUDA, then HIP from the same sources.** cuBLAS for prefill, FP8 and FP4 on the hardware
   that has them. Completion through a waiter thread and `xtc_future` (CUDA has no pollable
   fence). (L) (**2026-11-22**: `davros-cuda.so`, `make CUDA=1`, `--device cuda`: dense Llama-family
   and Qwen3 models in F16, Q8_0, Q4_0/1, Q5_0/1 and Q2_K-Q6_K; cuBLAS for steps of 8+ rows, Q8_0
   GEMV on 8-bit activations, tensor-core prompt attention with a one-row fallback (Volta),
   CUDA graphs for decode, an event waiter thread as the fence;
   `same_kernel_rows` so speculation keeps the text; compute capability 7.0+. L4, SmolLM2-1.7B
   Q8_0, output tok/s c1/c4/c16: CUDA 102.6/299.5/539.8 against Vulkan 100.7/286.1/529.5 in one run
   ([report](reports/serve-l4-cuda-2026-11-21.md)); against vLLM (one round) ahead at c1 and c4,
   7-10% behind at c16 (decode attention). Open: MoE, Gemma/Phi/GPT-OSS on CUDA, FP8/FP4, HIP,
   the placement estimate counting device bytes rather than file bytes.)
   (**2026-11-24**: Q8_0 GEMV on int8 tensor cores (mma.sync m16n8k32) from 9 rows, bit-identical
   to the dp4a kernel, so `same_kernel_rows` is unchanged; prompt attention in FlashAttention-2's
   shape on mma.sync, 18/34 KiB of shared memory, so Turing runs it too (run on a T4 2026-11-25:
   the k8 path within 2.3e-4 of the double reference, test_cu_model 297/297 and 161/161).
   L4, 512 in / 128 out, 3 rounds: SmolLM2-1.7B Q8_0 c16 553 to 617 tok/s, Llama-3.2-1B 976 to
   1102, vLLM BF16 592 and 1059; c1 TTFT 79 to 65 ms and 53 to 44 (vLLM 43 and 30); c16 TTFT p99
   still about twice vLLM's ([report](reports/serve-l4-cuda-2026-11-24.md)). The tensor-core
   kernels are chosen per device from the code's compiled architecture, and trap rather than
   return zeros if chosen wrongly. On the T4 (2026-11-25, w5-cudaver): sm_75, PTX-only compute_75
   (CUDA 13) and compute_70 (CUDA 12.9; CUDA 13 dropped Volta) builds pass test_cu_ops and
   test_cu_model with the tensor-core GEMV reported unavailable and no trap; the Volta form of the
   prompt-attention helpers was wrong and is fixed. **Owed on an Ampere-or-later GPU**: 136/136
   tensor-core rows, test_cu_model 310/310 and 174/174 at sm_89; e2e_gpu_split 10/10 on the
   davros-quantized Q4_K_M (3/3 so far); the CUDA e2e scripts (golden, e2e_gpu_spec, e2e_parallel
   with `--device cuda`); the trellis TR3 against Q3_K_M c16 rerun; a vLLM run on the T4. CUDA
   prompt attention is not batch invariant across groupings: a run of 4+ prompt rows takes the
   tensor-core kernel (F16 Q and P), shorter runs the one-row F32 kernel, so e2e_gpu_split on
   smollm2-q8_0 is 10/14 at the defaults (14/14 with `DAVROS_CU_ATTN_ROWS=0`). Open: flash-decoding for many-row decode attention (16-row
   decode is 46% attention), the c16 TTFT tail (chunked prefill interleaved with decode, 3.6),
   F16/BF16 or int8 prefill GEMMs.)
   (**2026-11-26, HIP**: `davros-hip.so` from the same sources, `make HIP=1 HIP_ARCH=gfx...` or
   CMake `-DDAVROS_HIP=ON`, `--device hip`; a name mapping (`include/cuda/cu_compat.h`), not a
   hipified copy; 32-lane warps with width-32 shuffles, so a wave64 holds two; the mma.sync
   kernels are off on HIP (Q8_0 on the dp4a GEMV through sdot4/sudot4, prompts on the one-row
   attention kernel); hipBLAS for the GEMMs, atomics off. Built with 0 warnings and no register
   spills for gfx90a, gfx942, gfx1100 and 13 more targets in a ROCm 7.2.4 container; **untested
   on AMD hardware** (no ROCm host). CUDA output and SASS unchanged on the T4. Owed on an AMD
   GPU: test_cu_ops, test_cu_model, the GPU e2e with `E2E_DEVICE=hip`, the wrong-gfx refusal, a
   serving comparison with llama.cpp's HIP build. Open: MFMA/WMMA kernels, AMD tuning.)
   (**2026-12-03**, w8-cu8: `--kv-type i8` on CUDA (8-bit KV, saturating at the F16 range where a
   prompt kernel converts it); decode attention split in fixed 256-position chunks (Llama-3.2-1B
   Q8_0 at 4,096 positions, one row 8.81 to 6.76 ms on the T4); prompt rows' attention no longer
   depends on the chunk a row falls in; `/v1/config` reports the KV type each GPU part holds; GPU
   encoders checked on CUDA. On a T4 against vLLM 0.34.0 FP16, SmolLM2-1.7B F16 60.4 / 104.8 /
   388.9 tok/s at 1 / 4 / 16 requests against 54.4 / 135.4 / 225.9
   ([report](reports/serve-t4-vllm-2026-12-02.md)). The F16 and K-quant GEMV at 2-7 rows stages
   each input row's activations for several weight rows, with the same bits: an F16 decode step at
   4 rows 35.1 to 18.6 ms, Q4_K_M 34.3 to 15.7, so F16 serving at 4 requests rises from 105 to
   180 tok/s, ahead of vLLM's 135.4. Q4_K, Q6_K and Q8_0 weights without an F16 copy run steps of 8
   to 32 rows on the F16 tensor cores, decoding each tile in shared memory, with the same bits at
   every row count (so drafts keep up to 32 rows): SmolLM2-1.7B Q4_K_M at 8 / 32 rows 50.2 / 65.8 to
   21.5 / 45.0 ms on the T4, 25.3 / 39.2 to 14.1 / 28.7 on the L4, faster than its F16 copies there;
   sm_89 checked on the L4. Routed MoE experts run on the GPU (router, picks grouped by expert, an
   expert GEMV with the same bits at every row count): Qwen3-0.9B-A0.6B Q4_K_M on the T4 serves
   161 / 239 / 317 tok/s at 1 / 4 / 16 requests against 18 / 22 / 23 with the experts on the CPU;
   shared experts, leading dense layers, biased routers, tensor parallel and HIP refuse device
   experts by name. Open: an int8 Q8_0 prompt GEMM with block scales (5-119), tensor-core prefill
   for the experts (a 512-row prefill spends 94% in the expert GEMV), FP8 on sm_89.)
   (**2026-12-10**, row 5-197: the norm and the SiLU-multiply write the F16 inputs of the prompt
   GEMMs themselves, so the separate conversion pass is gone, with the same bits. On an L4 a
   2048-row prompt step is 8% faster and serving TTFT p50 falls 5-8% (2-6% on a T4). Against
   vLLM on the L4 with Llama-3.2-1B and identical settings, TTFT p50 at 16 requests is 387 against
   397 ms at 2048-token prompts and 1030 against 1079 at 8192; at one request 125 against 97 ms,
   and the time per token at 16 requests 29.7 against 23.6 ms. Fused QKV and gate-up GEMMs and a
   second cuBLASLt plan per shape were measured and not taken (5-207). `tools/kl_divergence`
   computes llama-perplexity's KL divergence on any backend. Open: the prompt GEMM itself, about
   22 of a 2048-row step's 30 ms (a davros F16 and int8 GEMM with a fixed K order, 5-119), the
   post-step idle (5-199).)
   (**2026-12-09**, row 5-184: Q4_K and Q6_K decode GEMVs of 1 to 16 rows (5-187: 8 to 16 rows
   on 2026-12-09) run integer dots on
   8-bit activations in blocks of 256 (the CPU's codes; of 32 since row 5-365) instead of
   converting weights to floats.
   On a T4 a one-row step of Qwen2.5-7B Q4_K_M takes 21.2 ms instead of 37.3, and a 4-row step
   26.0 instead of 55.1; the 7B's ffn_gate GEMV reads 240 GB/s against a measured 278 GB/s
   ceiling. KL from the CPU over 40 chunks of 512 falls from 2.8e-2 to 1.3e-2 (Q4_K) and 1.7e-2
   to 1.2e-2 (Q6_K). On a T4 an 8-row step of the 7B Q4_K_M takes 37.0 ms instead of 78.5 and a
   16-row step 65.2 instead of 84.9; Q, K and V run in one launch (5-188, 1-3%). Open: past 16
   rows (at 20 rows the GEMV's two passes still beat cu_kq_gemm on a T4), and the 72B TP4
   confirmation of 5-184's done-when.)
   (**2026-12-11**, row 5-193: with `--device cuda` a greedy row takes its argmax on the GPU and
   only the token id comes back (backend ABI 24); `ignore_eos`, `min_tokens` and the chat stops
   mask their ids on the device first, so benchmark clients take the path too. On the RTX 3070 Ti
   at 16 requests TPOT falls 2.8% and host sampling from 79 to 14 us a step. A greedy row under an
   armed tool-call grammar keeps the host's sampler. Open: Vulkan, top-k and top-p on the device,
   tensor parallel, and queueing the next step from the device's ids (5-220).)
6. **Several GPUs:** layers placed over up to 16 devices from free memory, then tensor
   parallel inside pairs of GPUs with pipeline across pairs (ds4 §4.7, vLLM/SGLang TP). Later,
   tensor parallel between two hosts over RDMA with TCP fallback, the verbs library loaded with
   `dlopen` (ds4 §4.5). One device thread per GPU; the loop sees only step completions. (L)
   (**layers over several GPUs done 2026-11-26**: `--device cuda:0,cuda:1,...`, `vulkan:0,...`,
   `hip:...` or mixed backends, up to 16; layers in list order sized from each device's free
   memory and a probe, one device thread per GPU, KV with its layers, hidden states through host
   memory; earlier GPU parts are waited for on their own threads with no time limit. At 16
   requests two T4s serve 1.6x one (SmolLM2-1.7B and Qwen2.5-7B Q8_0), four 1.8x and 2.2x, two
   Radeon HD 7970s 1.7x; one request gains nothing (about 5 ms a token per hand-off)
   ([report](reports/multi-gpu-t4-tahiti-2026-11-25.md)). One request at a time gives the first
   device's text; concurrent CUDA requests can differ in 1-2 of 8 (prompt-attention grouping).
   (**2026-11-30, w7-tp**: tensor parallel on CUDA, `--tensor-parallel N` over runs of a `--device`
   list, the all-reduce through mapped host memory in rank order (every rank's residual bit for
   bit the same; no peer access needed); the pipeline runs one group per device; a list's context
   is sized from each part's own device allocation; K-quant shares off the 256-element blocks are
   held as F16 (Q4_K/Q6_K) or Q8_0; per-GPU `/metrics`. Qwen2.5-72B Q4_K_M on four T4s at
   512-token prompts: 6.5 / 10.6 / 19.9 tok/s at c1/c4/c16 with TP 4, against 2.4 / 8.5 / 12.9
   for the pipeline and vLLM AWQ TP 4 at 16.2 / 47.9 / 81.6
   ([report](reports/serve-72b-tp-2026-11-30.md)). Open: TP on Vulkan and HIP, TP under
   `--isolate-engine`, a faster all-reduce (NCCL or peer copies where available; about 0.22 ms a
   sync point now), the classifier split by vocabulary, K-quant tensor-core GEMMs for batched
   steps, data mode and `--fit auto` over a list, a warning when one device alone beats the
   list, multi-host.)
   (**2026-12-09**, rows 5-184 to 5-188, 5-186, 5-185: the K-quant decode GEMV on 8-bit
   activations through 16 rows, Q, K and V in one launch, and every rank's graph launched at once
   through DvHost.run_par (libxtc `xtc_par`, ABI 22: the ranks' start spread fell from 2.17 to 0.01
   ms at 72B). Qwen2.5-72B Q4_K_M on four T4s at 512-token prompts: 12.3 / 31.1 / 45.6 tok/s at
   c1/c4/c16, from 6.5 / 10.6 / 19.9; a c1 step's compute 58.8 ms against 5-184's 55 ms target.
   NCCL's environment settings do not help; the mapped-host all-reduce wins at one row only. Open:
   the all-reduce path chosen by a step's rows (5-202), the classifier on cuBLAS (5-194), the Q8_0
   ffn_down GEMV (5-195), small-kernel fusion (5-196).)
7. **NPUs.** Intel NPU through OpenVINO (wixi, Lunar Lake; floki has no NPU): static graphs with a
   fixed prefill chunk, Q4_0 (models §3.2). Used by the planner for prefill chunks and small
   models first. Then AMD XDNA (it has a pollable fence) and Apple's Neural Engine for
   encoders. (M–L, experimental) (**2026-11-24**: on wini's Lunar Lake NPU through
   OpenVINO 2026.4.1, `tools/ov_probe` runs a Q4_0 matmul (256 x 2048 -> 8192) in 3.27 ms against
   davros's CPU 37-38 ms on 8 threads (about 11-15x; 92.8 ms when Windows power throttling still
   applied), relative error 2.6e-4; `tools/ov_prefill` runs SmolLM2-135M's
   whole prefill as one static 256-row NPU graph with the CPU's top token (logits cosine
   0.999995), 275 ms a chunk, first compile 673 s then cached;
   [design](design/npu-openvino.md). Next: profile the graph, a graph taking the KV cache as input,
   the `davros-openvino` module, prefill-only placement.)
   (**2026-11-27, `--device openvino[:NPU|GPU|CPU]`**: the `davros-openvino` module runs each
   request's prompt chunks (256 rows) on the Intel NPU while the CPU decodes; 710-token prompt
   4-7x faster than the CPU on a Core Ultra 7 258V (SmolLM2-135M Q8_0 0.14 s against 0.59 s,
   SmolLM2-1.7B Q8_0 1.1 s against 6.8 s), serving 2.4x at 4 requests and 1.8x at one (135M;
   1.7B 3.8x and 2.3x); a 70-token prompt is faster on the CPU. The first figures (17-43x)
   compared against a CPU under Windows power throttling
   ([report](reports/npu-openvino-wini-2026-11-25.md)). The module
   writes its own graph cache keyed by graph, device and driver (a warm 1.7B start is ready in
   9-11 s); prefix reuse is chunk-aligned on a device server, so a cache hit never changes
   greedy text, and device-computed KV never reaches a CPU-only server. Greedy text can differ
   from a CPU-only server's: mostly the CPU's 8-bit activation rounding, with the NPU's f16
   flipping some near ties on 1.7B. Open: NPU decode, splitting a step's rows between NPU and CPU,
   the planner choosing the NPU, Qwen3-0.6B and 4B (heads wider than dim / heads), the NPU on
   Linux.)
   (**2026-12-10**, rows 5-47, 5-49, 5-50, 5-206: the device's floor (the shortest prompt it takes)
   comes from measured chunk costs per model and device, 18-46 rows on wini with no serving change
   there; the graph runs Qwen2 attention biases, Qwen3 QK-norm and YaRN, so Qwen3-1.7B matches the
   CPU plugin exactly at f32, with the NPU's f16 at cosine 0.998 after 28 layers;
   `--device-cache-mb` caps the graph cache (default 32 GiB, least recently used first, never a
   running part's graphs); `--device openvino` keeps its 256-row chunk.)
   (**2026-12-10**, row 5-48: under `--placement auto` the prefill device takes no chunks while its
   measured chunk costs more than 1.1x the CPU's step over as many rows, and one chunk in 32 still
   goes to it as a probe, so a device that got faster comes back; `--placement single` never turns
   it off, and `/v1/config` and `/metrics` say which side ran each chunk. On wini the NPU's chunk
   is 6-10x cheaper than the CPU's, so auto serves as single there.)
8. **SSD expert streaming** (ds4 §4.1; **done 2026-12-01 on the CPU**,
   [report](reports/ssd-experts-2026-11-30.md)). `--expert-stream`: the routed experts stay in
   the GGUF and each layer's picks are read into a bounded RAM cache (CLOCK, pinned while in
   use) by fibers on a private libxtc loop, each in `xtc_aio_pread`, with one `xtc_gate` per
   slot that the forward pass waits on for at most 2 s before it serves the expert from the
   mapping; the tensors every token reads are kept resident (mremap). `--expert-cache-mb`,
   `--expert-prefetch on` (the next layer's router on this layer's input). Greedy text
   unchanged. With buffered reads (libxtc before v2026.12.03), Qwen3-30B-A3B Q4_K_M in 5/7/11 GiB on floki:
   5.5/7.5/13.8 tok/s against 2.8/5.5/7.0 mapped and 0.3/0.2/2.9 for llama.cpp `--repack 0`
   (its default repack is OOM-killed below the model's size); with libxtc v2026.12.03 the reads
   are direct, and 2/4/8/12 GiB caches decode at 7.1/10.1/17.7/17.1 tok/s against
   5.4/7.8/15.5/16.9 buffered (+33/+30/+14/+1%, 2026-12-04). Qwen3-235B-A22B Q2_K (85.7 GB on 62 GB RAM): 1.8 tok/s with
   a 16 GiB cache and read-ahead, against 0.7-1.6 mapped and 0.4-0.5 for llama.cpp. CPU only;
   a split GGUF streams from each shard (2026-12-09, row 5-175). `--device` (and so `--isolate-engine`), `--fit`, `--imatrix-collect`,
   `--remote-layers`, `--rpc-worker`, Hugging Face directories, Nemotron-H, a dense model and
   `DAVROS_MOE_FUSED=0` are refused at start.
   Open: a VRAM cache beside
   a GPU (ds4's CUDA path) and `--expert-stream` with `--device`; hotlists (a routing profile
   preloads the cache); prefill reads sorted in file order; io_uring slower than the blocking
   pool on btrfs over dm-crypt (libxtc gap); the ds4 comparison (ds4 streams only on Metal,
   CUDA and ROCm, and only its own models), which follows 5.9's ds4 families (owner,
   2026-12-07). (L)
   (**2026-12-10**, row 1-19: e2e_expert_stream sizes its caches from the model's top-k and
   routed experts, so it runs on Qwen3-30B-A3B as well as TinyMixtral; its 11 failures there were
   the script's TinyMixtral-sized caches, not the streaming.)
9. **Model families**, CPU first and each with its reference vectors (1.8):
   - Llama 3.1–3.3 RoPE factors (done 2026-11-15), Mixtral and the generic MoE loader (done
     2026-11-16, `llama` arch), Mistral sliding window (B6), other MoE archs
     (B13), Gemma 2/3 (B6–B9), Phi-3/4 (B5, B11), OLMo2, Granite, Command-R, SmolLM3 (B7, B8,
     B10, B11);
   - embeddings and rerank (B20) with `/v1/embeddings` and `/v1/rerank`;
   - GPT-OSS (B6, B9, B12, B13, B16 MXFP4);
   - DeepSeek-V3/R1, Kimi-K2 (B14a, B14b, B15 FP8), MTP heads as a draft (B14c; Qwen4's MTP block
     and DeepSeek-V3/GLM nextn layers done 2026-12-11, 3.7);
   - Qwen3-Next and Qwen3.5/3.6 in every quant (B19), Mamba-2 and the hybrids (B17), LFM2,
     RWKV (B18);
   - the families only ds4 runs: DeepSeek V4 Flash/PRO and V4.1 (sparse attention with an
     indexer, hyper-connections, compressed KV, Engram tables read from disk), GLM 5.x (DSA
     and KDA layers), Qwen3.8 (block-sparse attention, n-gram embeddings: Qwen3.8-Flash-Next and
     Qwen4 run on the CPU since 2026-12-09, at any context since 2026-12-12 (row 5-203));
   - vision rewritten on llama.cpp's `mmproj` files (B21), then Whisper (B22).
   (L overall; each family S–M)
10. **Formats beyond GGUF:** safetensors and `config.json`, FP8 and MXFP4 import, AWQ and
    GPTQ repacked at load (models §2.3). (M) (**2026-11-23, part 1 done**: `--model <dir>` loads a
    Hugging Face directory (safetensors F32/F16/BF16, sharded or not, `config.json`,
    `tokenizer.json`) as the GGUF llama.cpp's converter writes, header and tensor bytes equal on 12
    pairs and identical output: llama, mistral, mixtral, qwen2, qwen3, qwen3_moe, gemma2, gemma3,
    phi3, gpt_oss (MXFP4 repacked), bert, nomic_bert; also under `--serve-model` and `--models-dir`;
    a pre-tokenizer pipeline davros does not reproduce exactly is refused. (**2026-11-30**: AWQ,
    GPTQ (act-order included) and FP8 checkpoints load, repacked at load as Q4_0/Q5_0/Q8_0 and F16;
    BF16 stays BF16 ([report](reports/formats-2026-11-30.md)). Open: FP8 kernels (CPU, sm_89),
    native 4-bit on CUDA, AWQ/GPTQ MoE experts, NVFP4.))
11. **Quantization tooling:** importance-matrix collection and a quantizer for
    mixed-precision recipes (ds4 §4.20, llama.cpp `llama-quantize`). (M, after 5.10)
    Folded into 5.12.
12. **Fit-to-host quantization (required, owner 2026-11-22).** At load, davros quantizes a
    high-precision model (safetensors or a BF16/F16 GGUF) to fit the host's memory with the
    least damage, the LookAtMyQuant method: a sensitivity per tensor and code (a LookAtMyQuant
    measurement file, davros's own `--fit-measure`, or a fast importance-weighted proxy), a
    knapsack under the budget placement leaves after KV and scratch, C quantizers, and the
    result cached as a GGUF keyed by source and plan. Codes: davros's K-quants and Q8_0, and
    LookAtMyQuant's trellis codes (tr1..tr4: an RHT of the input, a 12-bit bitshift trellis per
    row) with new CPU, Vulkan and CUDA kernels and a C Viterbi encoder. Design:
    [docs/design/fit-quantization.md](design/fit-quantization.md). Order: 5.10's safetensors
    loading and the C K-quant quantizers; the fit mode; trellis codes; `--fit-measure`. (L)
    (**2026-11-23**: step 1 done: safetensors sources (5.10) and C quantizers for Q4_0..Q8_0 and
    Q2_K..Q6_K with importance weights, byte-identical to `llama-quantize`; `--quantize`,
    `--imatrix-collect`. **Trellis codes on the CPU done** (one self-describing GGUF type
    `DV_TRELLIS`: row groups of mixed widths with their own tables, as LookAtMyQuant's files hold;
    `--quantize --type TR1..TR4 [--calib text]`; the encoder's states equal LookAtMyQuant's Viterbi
    and LDLQ; scalar, AVX2 and NEON decode bit-identical and batch invariant). SmolLM2-1.7B: TR3
    with `--calib` PPL 11.36 at 0.81 GB against Q3_K_M 11.20 at 0.86 GB; decode about 3-4x slower
    than the K-quants (gather-bound: perf shows the table gather and bit extraction, and the
    8192-wide `ffn_down` rotated input plus table fill L1). (**2026-11-24**: trellis runs on Vulkan
    and CUDA, batch invariant, greedy text equal to the CPU's on every device tested; the CPU
    decode is 21-31% faster (one 64-bit load per chunk, two rows a pass): SmolLM2-1.7B TR3 12.7
    tok/s on the i7-12800H against 34.0 for Q3_K_M. RTX 3070 Ti GPU step time, one row: TR3 10.6
    ms Vulkan, 12.3 CUDA, against 8.7 and 7.2 for Q3_K_M. On an L4
    ([report](reports/trellis-gpu-l4-2026-11-24.md)), SmolLM2-1.7B served output tok/s c1/c4/c16:
    TR3 Vulkan 100/245/356 and CUDA 98/252/466 against Q3_K_M 116/260/447 and 118/264/523, so TR3
    serves 80% (Vulkan) and 89% (CUDA) of Q3_K_M at c16; a 512-token prefill takes 93/65 ms against
    74/57; CUDA and Vulkan correct on sm_89, Qwen3 included. Open: the NVK trap on the GTX 1050 Ti,
    CUDA's F16 copies of trellis weights (up to 5x the weight bytes), AVX-512, and LookAtMyQuant's
    published files.) (**2026-12-02**: an AVX-512 decode with 16-lane gathers gave no gain on a
    Xeon 8488C (tg128 17.2 to 17.1 tok/s, 6 rounds): the gather is 28% of decode and a 16-lane one
    costs two 8-lane ones there. A gather-free decode (a two-level table, or VBMI2 shifts that pull
    all 8 states at once) is what could help; not started.))
    (**2026-11-24, step 2 done**: `--fit auto|SIZE` quantizes a GGUF or Hugging Face source at
    load to fit RAM or VRAM after KV, scratch and a 10% margin, caches the result (keyed on a
    budget step, the source, codes, sensitivity files and the quantizer version; checked before
    use, rebuilt when damaged, bounded by `--fit-cache-mb`), and plans per device with `--device`.
    Sensitivity from LookAtMyQuant measurement files (`--fit-sens`) or an importance-weighted
    proxy (Spearman 0.884 against measured KL, held-out layers); the C knapsack makes
    LookAtMyQuant's choices. Against llama.cpp's stock mixes at equal size it has lower KL in 9
    of 12 cases (SmolLM2-360M Q2_K size 0.152 to 0.126; Llama-3.2-1B 0.726 to 0.498) and loses on
    Llama-3.2-1B at Q3_K_M (+41%) and SmolLM2-1.7B at Q2_K (+9%);
    [report](reports/fit-2026-11-23.md). Trellis codes are opt-in (`--fit-codes trellis|all`,
    CPU-only runs): perplexity 19.2 against 23.4 at the Q2_K size on Llama-3.2-1B, decode 2.5x
    slower. Open: the fixed-size VRAM path on a large model and CUDA, MoE sources, the LDLQ
    encoder inside `--fit`, `--fit-measure`.)
13. **Encoder families:** ModernBERT (pre-norm, bias-free, RoPE, alternating local/global
    sliding attention with its own RoPE base, GeGLU or SwiGLU), the decision head of 3.22, and
    rerankers (3.21); also XLM-R (bge-m3), NeoBERT, EuroBERT (not Jina). Today the encoder runs
    post-norm BERT and nomic-bert only; ModernBERT is refused. (M) (**2026-11-25: ModernBERT done** on the CPU with
    tiled attention: a 7000-token rerank 159 to 32 s on 6 threads of an i7-8850H, llama.cpp 30 s.
    (**2026-12-07: NeoBERT and EuroBERT done** on the CPU, within 2e-7 of transformers float32;
    llama.cpp's NeoBERT splits its per-head QKV rows as blocks and disagrees with transformers.)
    Jina not planned.)
    (**2026-11-26: encoders on the GPU**: BERT, XLM-RoBERTa, nomic-bert and ModernBERT layers with
    the rerank and decision heads run on `--device vulkan|cuda|hip` (HIP built, not run), in pieces
    with the request's deadline and hang-up checks between them, and `/v1/embeddings` keeps its
    64-input batching on the device. F32 files match the CPU within 3e-7 per embedding value and
    3e-5 per rerank score; Q8_0 reranker scores differ by up to 5e-2 between GPU and CPU (the GPU
    is the closer to F32). On a T4 the encoder is 6-32x faster than its 48-vCPU host; on a UHD 630
    F32 is 2.8x faster than the CPU and Q8_0 1.6x slower. Owed on CUDA: the final tree's
    test_enc_device and e2e runs and a real out-of-memory. Open: the scratch stays at its peak, no
    CPU fallback on a GPU out-of-memory, `--placement auto` ignores encoders. (A Q8_0 document's
    score depending on its position in a rerank batch, up to 2.2e-2, no longer reproduces: 07c7ec4a
    lays the encoder's key tiles per sequence; checked 2026-12-02 at 1-8 threads.))
    (**2026-11-26: tiled F16/F32 GEMM** from 8 rows on AVX2, AVX-512 and NEON, in the released
    (dist) binary too, each output bit-identical to `tn_vec_dot`'s order; `/v1/embeddings` runs an
    encoder's inputs in one pass, and a batched input is bit-identical to the same input alone
    (per-sequence key tiles, rerank too). On a Cortex-X1C (4 threads) gte-reranker F16 on 64
    documents 23.9 to 4.07 s (llama.cpp 4.40), bge-small F16 16 inputs 0.34 to 0.17 s (llama.cpp
    0.20). Open: blocking over n for rows wider than 8192 (286 GFLOP/s at n = 28672 against 600 at
    8192 on 16 Xeon threads).) (**2026-12-04**: column panels for wide rows, 293 to 526 GFLOP/s at
    2048 tokens x 28672 on 16 c7i threads, bits unchanged.)
    (**2026-12-03**, w8-batch2: concurrent `/v1/embeddings` and `/v1/rerank` requests to an
    encoder share encoder passes, each reply bit-identical to the request alone; bge-small F32 on
    8 c7i threads, one input a request: c4 144-155 to 156-167 inputs/s, p50 15.6-15.9 to
    13.4-13.9 ms; c16 p50 45-53 to 31-42 ms, p99 unchanged; c1 unchanged.)
    (**2026-11-26: XLM-R done**: the SentencePiece Unigram tokenizer (GGUF `t5`, token ids equal
    to llama.cpp's on 97 texts) and XLM-RoBERTa on the bert path, for bge-m3 embeddings and
    bge-reranker-v2-m3 rerank; bert-family GELU is now exact erf, so values follow transformers
    float32 (bge-m3 1.5e-7, bge-reranker-v2-m3 8.1e-6; llama.cpp's F16 tanh table is 7e-4 and
    2.4e-2 away), and the erf form is faster than the old tanh one (bge-small -51% on the T4).
    An encoder's `/v1/embeddings` now counts every input against `--encoder-max-tokens` and stops
    at half `--step-timeout`, so one request can no longer kill the server. Unknown tokenizer
    models are refused at load. Jina rerankers: llama.cpp's converter refuses v1, and v2 is
    CC-BY-NC, so Jina is not planned (owner, 2026-12-07).)
14. **More GPU backends:** HIP/ROCm (from the CUDA sources), SYCL or Level Zero for Intel, and
    Apple Metal (5.3). On Vulkan and CUDA (HIP inherits CUDA's code; owner, 2026-12-07): LoRA,
    activation steering, quantized KV, MLA, Qwen3.5, Mamba and the encoder path, each done when a
    GPU part runs it with greedy text equal to the CPU's on one model; MoE on CUDA. (L)
15. **Quantized checkpoints and quant coverage:** FP8 (E4M3 with block or tensor scales),
    NVFP4, AWQ and GPTQ checkpoints repacked at load (5.10); native kernels for the IQ types
    (most are dequantized to F32 today); a quantized KV cache on the GPU. (M)
16. **Multimodal beyond text:** vision on llama.cpp's `mmproj` projectors for Qwen2.5/3-VL,
    Gemma 3, Pixtral and LLaVA (B21, replacing the old vision path); Whisper (B22); image
    generation is not planned. (L)
17. **`--fit-measure`:** davros's own per-tensor KL measurement (LookAtMyQuant's protocol) on the
    CPU or GPU, cached next to the source, so the fit mode needs neither a GPU farm nor the
    proxy; also MoE sources and the LDLQ encoder inside `--fit` (5.12 open). (M)
    (**done 2026-11-26**: `--fit-measure` measures each tensor's KL when quantized alone, per
    type, on the CPU, saved after every tensor and resumable, keyed by source, text, chunks and a
    measurement version; on SmolLM2-360M it ranks tensors at Spearman 0.909 against LookAtMyQuant's
    published numbers, and `--fit` planned from it has 11-24% less KL than from the proxy. MoE
    sources plan in `--fit` (gate and up experts share a type, experts weighed by router frequency,
    router F32, shared expert Q6_K or better) and beat llama.cpp's stock mixes on Qwen3-MOE-4x0.6B
    at Q4_K_M, Q3_K_M and Q2_K size (KL 0.054/0.232/0.718 against 0.061/0.235/0.776) and on
    TinyMixtral-4x248M; per-expert `--imatrix-collect`; Q5_K/Q3_K/Q2_K and float experts in the
    fused kernels (4-6 to 90-100 tok/s on those expert types); davros reads Q2_K/Q3_K token
    embeddings, so it loads its own `--quantize --type Q2_K` MoE output; `--fit-calib` encodes the
    fit's trellis tensors by block LDLQ (opt-in). Open: a routing-fixed MoE measurement, and MoE
    priors fitted per model: the dense-fitted prior over-feeds the experts on TinyMixtral at Q2_K
    (0.138 against 0.121 before the prior fix, still below stock's 0.162).)

Done so far: Vulkan first cut (2026-11-11, `--device vulkan`): dense attention models with
F32/F16/Q8_0 weights, the whole forward pass on the device behind the batch core, one KV
region per slot, cooperative-matrix matmul where the device has it. Q8_0 decode on integer
dot products (2026-11-12), split-K GQA attention (2026-11-12), steps pipelined on a libxtc
fence proc (2026-11-12), command-buffer replay and logits read in place (2026-11-15). Serving
reports: [A10G 2026-11-12](reports/serve-gpu-a10g-2026-11-12.md),
[L4 2026-11-15](reports/serve-l4-2026-11-15.md). Hosts: floki (RTX 3070 Ti, Iris Xe), arnold
(GTX 1050 Ti on NVK, UHD 630), nuc (Radeon Vega M), wixi (Lunar Lake Arc and NPU, under WSL),
EC2 g5/g6.

### Stage 6: Encrypted inference (FHE)

Owner direction, 2026-12-01: davros serves a model on fully homomorphically encrypted tokens, so
that neither the host, its operator nor anyone who compromises it can read a request, its
activations or its answer. This is the model of Belfort's Bel-0: the client encrypts token ids under
CKKS, the server runs every layer and the choice of the next token on ciphertexts and streams back
encrypted tokens, and the server never holds a decryption key. TLS stays on for transport. The
building blocks, what they cost and what is open, with sources:
[docs/research/encrypted-inference.md](research/encrypted-inference.md).

Bel-0 runs Llama 3.1 8B at 4.8 s to the first token (128-token prompt) and 1.7 tok/s on 8x B200,
choosing a different token from a float64 reference in 0.028% of positions, all near-ties. Its
limits: 513 tokens per request, one prompt per conversation, one user at a time, about 45 GB of
evaluation keys per secret key, and about 2,000x fewer tokens per dollar than plaintext. Its GPU
library is closed. The open state of the art is far behind it: Cerium (Apache-2.0) encrypts Llama
3.1 8B's prefill in 43 s on 8x B200 and runs the head and the token choice in plaintext; Sylph
(20 s to the first token, 12 s a token on 4x B200) runs on a proprietary library with no code.

What FHE hides, and what it does not:

- Hidden: the prompt, the activations, the KV cache, the logits, the sampled tokens and the answer;
  the computation does not depend on the data, so the server's side channels reveal nothing.
- Not hidden: that a request was made, when and from where, its ciphertext size (the prompt's
  token count unless padded), how many tokens were generated (unless fixed), and which model and
  key set ran.
- Not guaranteed: that the server ran the model it claims (confidentiality, not integrity; no
  LLM-scale proof of a CKKS computation has been published).
- The server is the adversary that CKKS key-recovery attacks model (Li and Micciancio, EUROCRYPT
  2021; ePrint 2026/2490 recovers the key from a client's 1-bit valid/invalid reactions). So the
  client decodes only token ids, applies noise flooding at decryption, sends no decrypted value
  back, uses a fixed output length rather than stopping at end-of-sequence, and rotates its key.
- No MoE: routing depends on the data, and no published work routes experts under
  non-interactive FHE. Stage 6 is for dense models.

Encrypted requests are a separate path, opt-in per model; plaintext serving must not regress.
Correctness first, on the CPU and a small model, judged against a float64 plaintext reference by
`davros eval`; then the GPU for speed; then an 8B-class model. Each item keeps the definition of
done.

0. **Design note and threat model** (`docs/design/encrypted-inference.md`): what the server learns
   and does not; the client contract (key generation and storage on the client, evaluation keys
   uploaded once, fixed output length, noise flooding at decryption, no decrypted values sent back,
   key rotation); what davros refuses for an encrypted request (prefix and disk KV caches, KV
   events, request body logging, grammar, JSON and regex constraints, logit bias and penalties,
   speculative decoding, `n` and `best_of`, MoE models, LoRA per request); how logs, metrics, crash
   dumps and the `/debug` endpoints stay content-free; the scheme (CKKS, and whether a switch to
   TFHE pays for the argmax); how the token embedding is formed (an encrypted one-hot or embedding
   row from the client, or a server-side gather). (S)
1. **FHE library evaluation and choice.** FIDESlib (MIT, CUDA, with OpenFHE as the client and CPU
   library), Cheddar (MIT, CUDA, 32-bit words), HEonGPU (Apache-2.0, CUDA) and Poulpy (Rust,
   Apache-2.0; CUDA, HIP, Metal and Vulkan) behind a thin C shim each, none having a C API.
   Measured at 128-bit security by the lattice estimator, on the CPU and on CUDA: bootstrapping,
   ciphertext x plaintext and ciphertext x ciphertext matmul, rotations, and evaluation key size
   with and without hierarchical rotation keys (ePrint 2022/532: a client upload of 115.7 GB cut to
   2.91 GB). The choice and its reasons go in the decision log; gaps are filed upstream. (M)
2. **The encrypted request protocol and a reference client.** `POST /v1/fhe/keys` registers a
   client's evaluation keys (tens of GB, uploaded once, resumable, stored on disk under a key id;
   the server never holds a secret key). `POST /v1/fhe/completions` takes the model, the key id,
   the ciphertexts of the prompt's token ids (optionally padded to a bucket), a fixed output length
   and public sampling settings, and streams encrypted tokens back over SSE. `davros fhe-client`
   and a small C library generate keys, tokenize with the model's own tokenizer, encrypt, decrypt
   with noise flooding and detokenize, and run on a machine apart from the server. (M)
3. **The FHE backend module** (`davros-fhe.so`, loaded as `davros-cuda.so` is, so the main binary
   carries no FHE code or licence): the chosen library behind the backend ABI, with new ops for an
   encrypted part (encode the plaintext weights once into the kernels' packing, run a layer on
   ciphertexts, bootstrap). Packed weights are cached on disk keyed by model content and FHE
   parameters, as the fit cache is (Sylph measured 13 GiB of 16-bit weights at 52-58 GiB
   packed). (L)
4. **Encrypted transformer on the CPU, small dense model first** (SmolLM2-135M, then Qwen2.5-0.5B or
   Llama-3.2-1B): ciphertext x plaintext matmul packed to minimize rotations (projections, FFN,
   output head); ciphertext x ciphertext attention over an encrypted KV cache (prefill batched,
   decode one row against the cache); RoPE as plaintext rotations; polynomial approximations of
   RMSNorm's inverse square root, softmax and SiLU/SwiGLU, each fitted per layer to the ranges the
   model produces, which davros measures with its own activation statistics (`--imatrix-collect`
   walks every layer); bootstrap placement planned per layer. Target: the same greedy token as the
   plaintext model in at least 99.9% of positions on davros's eval set (Bel-0: 99.972%), every
   disagreement a near-tie. (L)
5. **Encrypted token choice on the server**: greedy argmax over the vocabulary, then temperature
   and top-k/top-p (Cutmax, arXiv 2509.08383; Tyche, ePrint 2024/1087), the sampled token fed back
   as a ciphertext so the client never round-trips per token. An interim mode returns encrypted
   logits each step for the client to sample (simpler; megabytes a token, and it shows the client
   the logits). The only published cost over Llama 3's vocabulary is 2.5 s a token on one GPU
   (NEXUS's argmax as reused in MOAI). (L)
6. **The FHE backend on CUDA**, then HIP and Vulkan if Poulpy proves out: bootstrapping and the NTT
   on the GPU, ciphertexts and evaluation keys resident in VRAM, and one encrypted part split over
   several GPUs with davros's tensor parallel (5.6). Targets: first Cerium's and Sylph's numbers on
   rented hardware (g6e or p5 on hound), then Bel-0's (under 5 s to the first token for 128 tokens,
   about 2 tok/s on 8 B200-class GPUs). Each 8-GPU round is planned and approved by the owner first:
   it is the costliest hardware this project uses. (L)
7. **8B-class model** (Llama 3.1 8B, as Bel-0, for a like-for-like comparison), then longer context
   (several ciphertexts for the prompt and the KV cache), multi-turn (the client resends the
   history, or the server keeps the encrypted KV cache under the key id), and several users per GPU
   (evaluation keys resident or paged from disk). (L)
8. **Serving encrypted requests**: a separate queue (a request's cost is known from its lengths,
   not its content); quotas and rate limits per key id; evaluation keys paged between disk, RAM
   and VRAM; the step watchdog and engine restart with steps of seconds to minutes; metrics that
   count requests and ciphertext bytes and never content; `--isolate-engine` for the FHE module as
   for any GPU module. (M)
9. **FHE-friendly models** (research, after 7): an open model rebuilt with polynomial activations
   and normalization in fewer, wider layers (Belfort's Bel-1 direction; Powerformer; the
   encryption-friendly architecture, arXiv 2410.02486), by distillation or fine-tuning or from
   published checkpoints, served by the same module. (L)
10. **Integrity** (research; tracked, not scheduled): a way for the client to check that the server
    ran the stated model, by verifiable CKKS (ePrint 2025/286) or attestation alongside FHE.

Order: Stage 6 starts only when every planned item of Stages 1 to 5 is finished (owner,
2026-12-01). Then 6.0 and 6.1 first (about a week: the design note, the library measurements and
the choice); then 6.2 and 6.3 alongside 6.4, where correctness on the CPU is settled; then 6.5, 6.6 for
speed and 6.7 for scale; 6.8 after the first working model; 6.9 and 6.10 are research.

Not planned in Stage 6: MoE models under encryption, grammar-constrained or tool-calling output
under encryption, speculative decoding, prefix caching across requests.

### Requests to libxtc (scope §4.11)

Small upstream changes that make the libxtc-facing work cleaner; file them alongside the work
that needs them.

| # | Request | Needed by |
|---|---|---|
| U1 | mailbox watermark and scheduling class in `xtc_child_spec_t` | engine as a supervised child |
| U2 | child-to-parent messages for `xtc_xproc` | `--isolate-engine` |
| U3 | trace identity for messages sent from non-libxtc threads | device-thread hops in traces |
| U4 | public `xtc_tail` application event | step boundaries in the timeline |
| U5 | keep `xtc_proc_opts_t.name` and expose it in proc info | named procs in `/debug/procs` |
| U6 | NUMA topology to cpuset query | `--engines N` |
| U7 | simulation seam for completions from foreign threads | device workers under simulation |
| U8 | `xtc_batch_create` after the loop starts | revisit `xtc_batch` for GPU groups |
| U9 | `xtc_fault_guard_install` keeps an existing signal stack, or can be undone | davros restores it by hand (mistakes 2026-11-10) |

Written up for the libxtc team on 2026-11-11 (`/scratch/davros/libxtc-reports/`, each with evidence and,
for defects, a reproducer): 01 a contained fault leaks an `XTC_RES_FDS` unit; 02 fault guard
and crash handler overwrite each other, the guard replaces the signal stack (U9); 03 proc
names dropped, no labels, no critical-section depth, no application tail events, no trace
identity for foreign threads (U3-U5); 04 `xtc_metrics_dump_prometheus` is not valid
Prometheus, `xtc_hist` has no sum or buckets; 05 child spec lacks watermark and class (U1),
no root-supervisor accessor; 06 simulation API not installed, `__xtc_sim_rng`, no foreign-
thread completion seam (U7); 07 `xtc_proc_wait_fd` cannot ignore mail; 08 no wait-for-name,
no blocking send from threads, no mailbox-room notification; 09 `xtc_log` reads unwritten
slots; 10 no `xtc_demonitor`; 11 the PSI memory-pressure listener cannot start without root.
An index is in `/scratch/davros/libxtc-reports/README.md`.

**2026-11-18: libxtc answered every report** (reply in
`/scratch/davros/libxtc-reply-2026-11-17.md`): 2.2.0 fixes or adds all of U1, U3-U5, U7-U9
and reports 01-18, except the `xtc_batch` admission hook (deferred) and a few small asks it
declined with reasons. davros pins 2.2.0 (libxtc main `2e2e10b0`) and adopts it one report per
commit: 14 (`/debug/runtime` findings), 16 (reclaim under ASan), 03 (proc names, labels and
critical-section depth in `/debug/procs`, device threads named in traces, a "step" tail event)
07 (mail-blind fd waits in conn_io) and 04 (Prometheus histograms, `promtool`-clean) are done;
and the supervision tree (02, 05, 08, 10, 12, 15, 17: names by the supervisor, wait-for-name,
ROOM resends, the services as an `xtc_svr` subtree, demonitor, crash dumps on any thread) are
done; server-path diagnostics go through one libxtc logger with `xtc_logf` (09: `--log-level`,
`davros_log_dropped_total`, engine included); and the simulation seam (06): the engine's
DST runs the real device worker threads through `xtc_sim_external_*`, the GPU fence path in
half the runs through `xtc_sim_fd_ready_at` (invariant I9), with ten planted bugs caught; it
found two engine bugs (a group starved of the GPU, a fence lost across a restart). The batch core stays davros's: `--enable-sched-policy` costs nothing above
noise ([report](reports/libxtc-sched-policy-2026-11-18.md), `make XTC_SCHED_POLICY=1`), but
`xtc_batch`'s recharge and preempt work only on the group's loop while davros grows KV on the
device thread (report 20). (**2026-12-02**: the services subtree restarts a crashed update
checker or config writer after a growing delay instead of giving up (21.3's backoff), and davros's
labelled `/metrics` families are libxtc metric families (21.6), except the `*_seconds_total`
counters, which wait for libxtc report 31.)

libxtc facilities planned for later stages (catalogue in
`/scratch/davros/libxtc-review/catalog.md`): `xtc_rcu` for model and LoRA hot-swap (readers
on the device and pool threads), `xtc_slab` `SHARED_MEMORY` and `xtc_osproc_isolated_spawn`
for `--isolate-engine`, `xtc_slab_pressure_listen` to shrink the prompt store under memory
pressure, `xtc_reg` names for `--engines N` (needs report 08), `xtc_accel_wait_fence` for the
Vulkan device worker, `xtc_tls` for HTTPS when TLS is in scope, `xtc_prob` Bloom filter for
"admit on second hit" in the block prefix cache.

## From the infire and samir-vllm review (2026-12-27)

The owner asked what davros should change or take from infire and samir-vllm. Three readers
compared both against master's code; the findings, with file and line on both sides, are in
[research/infire-samir-vllm.md](research/infire-samir-vllm.md). davros has every serving
mechanism of both. What the comparison exposed, in the order the work should run:

| Row | Stage | What | First step | When |
|---|---|---|---|---|
| 3-164 | 3.18 | On CUDA a follow-up turn that reads the previous reply from the prompt cache differs from the same turn answered cold: the decode kernels computed the reply's rows, on 8-bit activations, where a cold run computes them as prompt rows.  On T4s the log-probabilities moved by 0.06 to 0.6 nats in 20 of 20 conversations, and in 6 the text parted, each time at a near tie.  The CPU is exact | The two-turn test, done 2026-12-29 (`tests/e2e_two_turn_device.sh`) | Done: on a CUDA part the cache keeps only rows computed as prompt rows, so a follow-up turn computes the last reply's rows again and gives the cold answer.  It starts later: on Qwen3-14B on an A10G, after a reply of 200 tokens, 0.23 s instead of 0.14 with 1 client and 1.24 s instead of 0.40 with 8, where follow-up turns give about 15% fewer tokens a second.  MoE splits (row 5-361), Vulkan (row 5-296) and preempted requests still differ |
| 1-130 | 1.9 | A long-context retrieval check (several thousand tokens, one planted fact) as the gate for attention and KV kernel changes | One e2e leg on the CPU and each GPU backend | Done 2026-12-29 |
| 1-131 | 1.9 | Four small tests: a batched request whose first token ends it; prompt lengths around one block; the paged device tests on a pool filled with NaN; the top-two logit gap printed when an invariance test fails | The tests | Done 2026-12-29 |
| 3-165 | 3.3 | A counter for admissions that waited for KV and a peak gauge; nothing committed at the end of the pool's tests and when the engine goes idle (debug); the dry-pool branch unreachable under `--admission reserve` | The assertions | Done 2026-12-29 |
| 3-167 | 3.20 | An option that pads each streamed event with a field of random length, so packet sizes on a TLS stream do not give away token lengths (infire does this by default) | The option and a test that event sizes vary | After v1, small |
| 5-342 | 5.5 | The CUDA logits buffer sized by the rows that can want logits, in passes of 64 as Vulkan does: 250 to 297 MiB of VRAM and as much pinned memory back at the default 512 rows | `nvidia-smi` at `--max-batched-tokens` 64 against 512 | After v1, first |
| 3-163 | 3.3 | Admission charges a new request for prefix blocks a running request holds, which it will share: 8 run where 12 fit in a worked case | N requests sharing a long prefix on a pool of prefix + N tails under reserve | After v1 |
| 5-347 | 5.5 | Prompt chunks past 512 rows on a GPU (infire: 4,096 best, their number) | A sweep of `--max-batched-tokens` on an L4, no code | After v1; a measurement |
| 5-341 | 5.5 | For rows that sample on a GPU with `top_k` or `min_p` set, return the surviving (logit, id) pairs in place of the whole logits row: the same token for the same seed. Rows with `top_p` or temperature alone, `logit_bias`, penalties or a grammar need the whole row with today's bits | Count sampled rows by case on a served workload; close the row if the share is small | After v1 |
| 5-343 | 5.6 | Tensor parallel under NCCL: reduce to one rank and broadcast for 3 or more ranks (a row's bits stop following the step's rows), F16 partials on the wire, the add and the norm folded into the collective's tail | The existing TP invariance test under reduce plus broadcast | After v1 |
| 5-346 | 5.5 | The batched CUDA prompt-attention kernel exists for head widths 64 and 128 only | List the supported models with another width | After v1 |
| 5-344 | 5.15 | MLA attention on the GPU with a row's heads as the tile's rows, so the latent is read once | A DeepSeek-V2-Lite profile on a CUDA part | With MLA on the GPU |
| 3-166 | 3.25 | Prefill on one server and decode on another over the disk KV store | A measured need | After v1, on request |

Smaller items ride with the prompt GEMM work of 5.5 (row 5-119): decode rows sorted by context
length, graph captures counted during steady decode, memset nodes in a captured graph. A 4-bit
expert layout in tensor-core order belongs with the routed experts' prompt path, not the dense
GEMM. Stacking the FFN's gate and up weights is not taken: measured and not shipped (5-207).

Not taken, with the reason in the report's section 3: FP8 KV (davros's 8-bit codes with a scale
are within 6% of its size), the Hopper-only kernels, peer-mapped all-reduce and multicast memory
(they need peer access; revisit with multi-host tensor parallel, 5.6), sampling wholly on the
device (it gives up logprobs and grammar), two steps in flight, kernels compiled at run time,
and reserve as the default admission.

## From the pre-release wave (2026-12-29 and 2026-12-30)

Before the release candidate, tests and gates were run in places no leg had run them: a host
with AVX-512 VNNI under ThreadSanitizer, a tensor-parallel pair, a MoE model on CUDA, a Windows
job with a memory limit, a FreeBSD restart with little free memory, a slow disk at a stop, a busy
server's `/load`. Each first run found a defect or a test that could not see one. The rows, with
their state on 2026-12-31:

| Row | Stage | What | State |
|---|---|---|---|
| 3-175 | 3.3 | `/load`'s `kv_used_tokens` and the gauge `davros_parallel_kv_tokens` read 0 whenever the server was busy | Done: the positions held, one step old (100 ms under `--isolate-engine`) |
| 3-171 | 3.2 | A request alone with no KV block was planned with no row at every step and never ended | Done: it ends with an error and a 500; no real request was found that reaches it |
| 3-173 | 3.3 | `/load`'s `kv_budget_tokens` was 0 under `--isolate-engine`, then the first engine process's figure after a restart | Done: the running engine process's pool |
| 3-174 | 3.3 | Where a device part holds fixed KV tables, `kv_used_tokens` and the gauge are a constant (every slot's context) | (a) Done: the test and the guide say so. (b) After the release: the device's real figures |
| 5-353 | 5.4 | CUDA: no GPU expert cache since the host's Q4_K row dot changed its steps; the device's copy no longer matched bit for bit and was refused | Done: the copy takes the host's steps; the CUDA leg now runs a MoE file |
| 5-245 | 5.4 | The GPU's cache of hot experts for a MoE model larger than its memory: with the host's bits on CUDA | Done; rows 5-353 and 5-354 are about its check |
| 5-354 | 5.4 | The expert cache's bits check compares the first cache layer only | After the release |
| 5-355 | 5.2 | CUDA on some GPUs (an RTX PRO 6000): a prompt's logits depend on how it is cut into chunks | Done: each algorithm cuBLASLt suggests is run before it is taken, and one that gives a row other bits by its place in the call is passed over |
| 5-356 | 5.2 | CUDA on some GPUs (an RTX PRO 6000): two servers started with different `--parallel-batch` values can answer differently, because the setting decides which cuBLASLt algorithm runs (512 against 256: 11 of 20 greedy replies equal on SmolLM2-1.7B Q4_K_M, 15 of 20 on Granite 3.1 2B) | Done: the algorithm is chosen at 1 and 512 rows whatever the setting, and a longer step runs as several calls.  The default (512) keeps its speed; at 256 SmolLM2-1.7B's prompts take 2 to 3% longer on that card |
| 5-351 | 5.x | A CUDA test's byte bound counted F16 copies the second part could not buy | Done (the test) |
| 5-352 | 5.x | CUDA `device_bytes` over-counts small F16 copies | After the release |
| 1-139 | 1.x | `make test-tsan` reported three races on a VNNI host: switches read at a first call from several threads | Done: atomic switches, CPU detection once; the matrix runs ThreadSanitizer. On RISC-V the K-quant dots keep 0.1 to 0.3% of a 0.6% cost, about what link order moves |
| 1-144 | 1.x | The same kind of race in the ternary and Q2_0 VNNI kernels' unpack, inside their inner loops | Done: a kernel asks for the CPU's VBMI flag once a matmul.  In a native build on a Xeon 8488C Ternary-Bonsai-27B decodes about 5% faster |
| 1-147 | 1.x | More lazily filled process-wide state of that kind, outside the kernels | After the release |
| 4-78 | 4.x | Windows: start-up sized itself by available memory alone; under a job's commit limit, or with the system's commit short, its allocations failed and a `--parallel` server fell to one slot | Done: the KV cache is sized by the available memory and kept within the commit left, of which 2 GiB of the system's stays for other processes. A job nested in another sees its own limit only |
| 4-76 | 4.x | Windows: a weight range given back after a repack stayed in the working set | Done |
| 4-84 | 4.x | Windows under a commit limit: two budgets counted mapped bytes against the commit; one refused a start | Done with 4-78 |
| 4-62 | 4.x | Visual Studio 2022's compiler warns (C5287) where an enum of the disk store is compared with one of the backend interface | After the release |
| 4-85 | 4.x | The loader's x8 repack stops without a line when an allocation fails | After the release |
| 4-81 | 4.x | FreeBSD: a restart with about 1 GiB free read the whole model again after the earlier server was killed, and sized a 512-token pool after a clean stop | Done: the bytes of its file the process holds count as room; the model loader has them counted again, once a model |
| 4-87 | 4.x | Windows under a commit limit: the sizer does not know `--engines`, and a served model that cannot be committed is refused where an idle one could be unloaded | After the release |
| 4-88 | 4.x | Windows: a stop while a model is still being read in takes up to 2 s | After the release |
| 4-89 | 4.x | FreeBSD: a release of part of a 64 KiB chunk leaves the chunk in the free count, up to 56 KiB each | After the release |
| 4-83 | 4.x | illumos reserves swap at the call for a lazily zeroed pool | After the release unless a start is refused |
| 4-86 | 4.x | The loader dequantises a quantised token table to F32 at every load (2079 MiB for a 7B model) | After the release |
| 4-80 | 4.x | The Windows reserve beside the mapped bytes is one host's figure | After the release |
| 3-169 | 3.2 | A server's KV can reach twice the room when an exclusive request fills its own context beside a full pool | After the release |
| 2-65 | 2.14 | A server stopped on a slow disk loses KV checkpoints that were waiting for it, and said nothing | (a) Done: one warning with the count. (b) With the owner: should a stop wait for the store |
| 2-67 | 2.14 | The same under `--isolate-engine`, where the store is in the engine process | Done: the server logs the number of checkpoints cut, which can be one too many, and a stop now waits for the engines' last checkpoints within its drain |
| 2-68 | 2.14 | The engine's own shutdown checkpoints do not reach the store in a forced stop | With 2-65 (b) |
| 2-69 | 2.14 | No test covers the reset of the exit bound for each new engine process | After the release |
| 2-66 | 2.14 | `e2e_engine_process`'s core-dump check failed on a GPU host: the server ended the engine process once its dump was over and it was still exiting | Done: a process in its exit is left alone for up to 20 s |
| 1-140 | 1.x | A grammar whose class lists many characters is slow: one mask took 9 s for 100,000 listed characters, and the gate's fuzz run ends on two smaller inputs of that kind | Done: a class is sorted and bisected, and a second limit bounds the comparisons of a mask (the limit of row 3-118 counts stack operations only).  The 100,000-character class takes 0.01 s where it took 9 s (Gemma 3's vocabulary, a Xeon 8488C) |
| 1-148 | 1.x | The CPU server is slightly slower than before this wave: SmolLM2-1.7B Q8_0 with 16 clients on a Xeon 8488C VM gives 0.7% fewer tokens a second (16 rounds, 95% interval 0.3 to 1.1%).  It runs the same number of instructions a token and takes about 0.8% more cycles; the order of linking moves the difference between 0.2 and 0.6%, and none of three suspected changes explains it alone.  The 135M model shows no loss | Open: cause not found |
| 3-176 | 3.5 | A `guided_grammar` the server refuses costs the requests beside it one gap of up to 0.2 s first, and some are refused only after 10 to 20 tokens of the reply | After the release |
| 3-178 | 3.5 | A negated grammar class refuses characters that share a UTF-8 prefix with a listed one | After the release |
| 3-179, 3-180 | 3.x | Windows: `qsort()` is quadratic there, and a request can order what it sorts (a rerank body's keys, a long penalty window) | Done: a sort of davros's own.  240,000 keys in the worst order take 45 ms instead of 106 s on a Core Ultra 7 258V; in an ordinary order they take 222 ms instead of 99 |
| 1-146 | 1.x | A timing-bound thread-pool test fails about one Windows test run in twenty | Done: the test waits for the other threads (0 of 2,400 runs fail under load, 6 of 2,400 before) |
| 1-145 | 1.x | `test_cu_model` and `test_vk_model` print nothing when their MoE parts are skipped | Done: both print it, and the CUDA leg shows the line |
| 1-142 | 1.x | `test_update_svr` failed once in eight Windows runs, not reproduced | Done: the test waits a minute for the result, not 6 s.  A late result gives the same five failed checks; why it was late on that run is not known |
| 1-134 | 1.x | Two tests that pass with the thing they check switched off | Done |
| 1-99, 1-103, 1-116 | 1.9 | Three device tests that failed for the test's reasons: a third copy of the weights on a 23 GiB card; a near-tie allowance of 2 whatever the number of positions; a greedy comparison that moved with the prompt cache and the day | Done |
| 1-132, 1-133, 1-136, 1-137 | 1.x | Tests for row 4-69's and 3-168's changes: where start-up's read-in sits; a mapping's own faults under ThreadSanitizer; lazily zeroed buffers freed by two threads; a wait on the store's write where the test slept 4 s | Done |
| 1-138, 1-141, 1-143 | 1.x | An 8-bit KL bound that misses a planted 1% error; test temp files with fixed names; fixed sleeps in the disk store's tests | After the release |

The release-candidate gates are in the tree (`tools/release/gates/`, [RELEASING.md](RELEASING.md)):
the Linux matrix with ThreadSanitizer and fuzzing, CUDA and Vulkan on a GPU host, FreeBSD in two
builds, Windows with MSVC and clang-cl, each with a floor on the number of tests it must run. On
that wave's last commit gate 1 failed only by row 1-140 and gate 3 only by row 2-66; the FreeBSD
and Windows gates passed.  The next section has the later runs.

## From the release rehearsals (2026-12-31)

The release gates then ran on trees of the v0.3.0 branch, on hosts that wave had left out: an
AMD server, a laptop with an Intel Arc GPU and an NPU, two NVIDIA GPUs in one machine, and a CPU
with AVX and no AVX2.  The rows of that work, and six older ones that the code, this file, the user
documentation, or the release notes name (3-118, 3-168, 3-177, 5-250, 5-296, 5-310):

| Row | Stage | What | State |
|---|---|---|---|
| 3-184 | 3.x | A request cancelled before its first step left a KV block whose cached rows had not been copied yet, and the slot's next request with the same tokens read it: a wrong reply in 12 of 12 tries (Qwen3-4B on an A10G), and another client's request could change that reply.  GPU parts with a paged KV only; on master since 2026-12-21, in no release | Done: a block is kept only once every part has filled it |
| 3-186 | 3.x | No test fails when row 3-184's fix loses its look at a copy that was given up: a tail worth keeping is then dropped, with no wrong answer | After the release |
| 3-185 | 3.x | A disk KV load that fails on a GPU part can end a later request, not its own, with an error (by reading; it needs `--kv-disk-dir`, a GPU, and a failing disk) | After the release |
| 3-172 | 3.18 | On CUDA a prompt that extends an earlier one differs from the same prompt answered cold when the earlier prompt's last row sits in a cached block, because the decode kernels computed that row: 0.04 to 0.17 nats on a T4, the text parting in 4 of 8 cases.  With only interior rows shared it is exact, 8 of 8.  Row 3-164's cause at one row, and the same change | Done with row 3-164 |
| 3-183 | 3.18 | An idea, not measured: while a CUDA part is idle it computes a finished reply again as prompt rows, so the next turn finds them cached and need not wait for them | After the release |
| 3-181 | 3.x | A server stopped right after its start could hang: the stop was refused until the app ran, and then waited without end.  With 48 processes at once starting and stopping servers on a Xeon 8124M, 453 of 1,708 hung.  The tests and `davros batch` stop a server this way (`davros batch` was never seen to hang); under `--isolate-engine` the same window made a stop take 30 s; `davros --server` is not affected | Done: a start is reported by the running app; 0 of 1,688 hung |
| 2-70 | 2.x | `--isolate-engine`: a stop in the first moments can go to an engine that has no pid yet, and then takes 30 s.  Shown with two planted delays only, never in 2,500 early stops without them | After the release |
| 3-187 | 2.14, 3.18 | With `--kv-disk-dir` on a GPU part, whether a disk load pays is judged for one slot, and the request can then get another, empty one, so the whole prompt is computed again: 0.16 s against 0.06 s for 1,412 rows of SmolLM2-1.7B on an A10G.  No checkpoint is lost and no reply is wrong | After the release |
| 3-177 | 2.14 | `--isolate-engine`: an engine process restarted with less free memory can size a shorter context than the first one, while `/v1/models` and the server's own limits keep the first figure.  A prompt past the new context gets a clean 400 | After the release |
| 3-168 | 3.2 | Off Linux a `--parallel` server committed two whole contexts of KV at start-up, which pushed a model that fit out of memory | Done 2026-12-29: a zeroed buffer is committed as it is written (FreeBSD, a 7.7 GB model: ready in 1.3 to 1.6 s where it took 59 to 66) |
| 3-118 | 3.5 | A grammar could spend up to 1.3 s on one token | Done 2026-12-12: a call stops after 2 million stack operations, where it stopped after 20 million; row 1-140 bounds what that count does not see |
| 3-182 | 3.x | When its port is taken, the server says "Socket or network I/O failed" and not that the port is in use | After the release |
| 3-188 | 2.14 | `--isolate-engine`: when the engine's mailbox refuses the answer to "was this job's start written to the server?", the engine waits 2 s for nothing, with a warning in the log.  Seen in simulation only; the mailbox holds 65,536 messages.  Waiting for room does not help, because the messages the engine skips meanwhile count against its mailbox.  By reading, the answers to a call have the same fault, in `on_reply()`, `on_cancel_msg()` (twice), and `child_call_main()`: the caller waits out its own limit and then reports a failure, though the call was done | Open: the cure is an answer that needs no mailbox room |
| 5-365 | 5.x | CUDA decode of K-quant weights (steps of 1 to 16 rows) rounded activations to 8 bits with one scale per 256 values, where llama.cpp has one per 32.  One token at a time on an A10G, the KL from the same file in F16 was 0.0067 on Qwen3-Coder-30B-A3B Q4_K_M (llama.cpp CUDA 0.0037) and 0.0035 on Qwen3-4B Q4_K_M (0.0008) | Done 2027-01-01: one scale per 32.  The KL is now 0.0038 on Qwen3-Coder and 0.0013 on Qwen3-4B, and on a T4 0.0013 on Qwen3-4B against llama.cpp's 0.0013.  On an A10G most served cells gained speed (Qwen3-Coder 14% at 4 clients, Qwen3-4B 24% at 16).  Qwen2.5-7B Q6_K lost 5.9% at 12 clients and 2.3% at 4 (row 5-370), and a T4 takes up to 6.5% more GPU time a step |
| 5-373 | 5.x | On CUDA, decode falls behind llama.cpp as the context grows.  Qwen3-4B Q8_0 on an A10G, one client, tokens a second against llama.cpp v1.1.1: 90.3 and 93.6 after 128 tokens, 86.1 and 88.8 after 2,048, 66.0 and 76.4 after 8,192, 56.1 and 67.4 after 14,000.  The cause is not known | After the release |
| 5-371 | 5.x | No test fails when a CUDA device loses its own way of cutting a K-quant step (`cu_kq8_form()`): the replies are the same by design, and only speed is lost | After the release: show it in the log's `part_kernels` line and check it there |
| 5-370 | 5.x | On an A10G, Qwen2.5-7B Q6_K serves fewer tokens a second to 12 clients than to 8: 378 against 421 before row 5-365, 356 against 450 after it (16 clients: 436).  The cause is not known.  Other formats of it, and larger models, were not served at 12 clients | After the release |
| 5-369 | 5.x | On an A10G, Q5_K and Q6_K weights of 3584 and 4096 columns take a step of 9 to 16 rows in launches of 8, where one launch of 16 is up to 32% faster on 12 of the 135 shapes and row counts probed.  One width limit for the three types does not reach them | After the release |
| 5-368 | 5.x | On an A10G, 16 rows of some K-quant weights run faster as two launches of 8 than as one of 16.  Whether Q8_0, Q4_0, and Q5_0 weights gain from it too was not measured | After the release |
| 5-363 | 5.x | Is davros's CPU off on Qwen3-Coder-30B-A3B Q4_K_M, whose greedy reply parted from llama.cpp's at a wide gap? | Done, no: on an EPYC 7R32 its KL from the same file in F16 is 0.0052 against 0.0049 for llama.cpp's CPU, and 0.0317 against 0.0314 on Qwen4-35B-A3B, both differences inside their intervals.  Not run: a CPU with AVX-512 |
| 5-364 | 5.x | Activations rounded to 8 bits can make one token certain where the F16 reference is undecided.  At one position of one text, in 12 variants of the prompt on an AVX2 host (Qwen3-4B Q4_K_M): davros's CPU 6 times, llama.cpp's CPU 5, the reference never.  That is no rate for users | After the release: a rate over many prompts, and whether finer scales help |
| 5-361 | 3.18, 5.2 | A MoE split's replies (`--cpu-moe`, `--n-cpu-moe`) depend on how the prompt is cut: a prompt step of 256 rows or more runs the experts on the GPU, a shorter one on the CPU.  Qwen3-30B-A3B on an A10G: a turn repeated after itself differs in 8 of 12 conversations.  One side for every prompt step is exact, but a step of 2 rows on the GPU takes 1.0 s | After the release |
| 5-362 | 5.2 | That row count looks too high on some hosts: on an A10G host with 8 vCPUs, 172 rows take 2.85 s on the CPU and 1.05 s on the GPU | After the release: measure 32 to 256 rows on three hosts |
| 5-357 | 5.2 | Three small faults of row 5-355's trial: the alignment of its input, a message that blamed device memory for a host failure, a test that could not see another algorithm stored | Done |
| 5-358 | 5.2 | CUDA: a DFlash draft's output head has no fixed cuBLASLt algorithm, because the draft is attached before the algorithms are chosen, so its bits may follow its rows.  By reading this moves the acceptance rate and never the text, since the target checks each draft | After the release: acceptance and draft speed before and after |
| 5-359 | 5.2 | CUDA, by reading: with little device memory the output head can lose its matrix-matrix kernel, so the kernel follows the free memory.  With 3,000 MiB left on an RTX PRO 6000 the head had none and no reply moved, but that run did not count the steps that could show it | After the release |
| 5-366 | 5.x | CUDA, by reading: the output head's kernel at prompt rows follows whether its F16 copy fitted in memory | After the release |
| 5-360 | 5.2 | A CUDA test asked the DFlash draft to refuse a row count that is legal, and read past its own arrays | Done (the test) |
| 5-367 | 5.x | With an MTP draft head, no draft tokens are proposed from a conversation's second turn on.  The text is right; the speed of drafting is lost | After the release |
| 4-90 | 4.x | The portable build (`make dist`, what a release ships) never ran the Q2_0 and Q4_K AVX-512 VNNI row kernels, v0.2.0's included: on a Xeon 8488C with 8 threads Ternary-Bonsai-27B Q2_0 decoded at 0.38 tok/s against 8.7 in a native build | Done: with row 4-91 it decodes at 0.88 of the native rate; `make check-dist-vnni` fails without the fix |
| 4-91 | 4.x | The portable build decoded BitNet at 0.76 of a native build's rate on that Xeon: without VBMI the 2-bit weight unpack took about 20 instructions | Done: six AVX-512F operations, 0.98 of the native rate.  A CPU with VNNI and no VBMI gains in both builds (a Xeon 8259CL: BitNet 1.39 times as fast) |
| 4-92 | 4.x | The portable build reads Q8_0 prompts at 0.93 of a native build's rate on a Xeon 8488C with AMX, and at the same rate without AMX; cause not found | After the release |
| 4-93 | 4.x | Windows builds have no Q2_0 VNNI kernel, because every file is built for AVX2 (by reading, not run) | After the release |
| 4-94 | 4.x | On a CPU with VBMI no test sees a wrong form of the 2-bit unpack without VBMI, which the portable build ships; a CPU without VBMI sees it | After the release |
| 4-95 | 4.x | `make dist` fails to link where `uname -m` says amd64, FreeBSD's name for x86-64 (tried on Linux with that name) | After the release |
| 1-150 | 1.x | The GGUF loader read four metadata arrays through pointers the format does not align (DFlash, Qwen4, Gemma 3n).  x86 loads them; a debug build stopped at a DFlash file, and a CPU that refuses misaligned loads could fault | Done: the elements are copied.  No such CPU was run |
| 1-151 | 1.x | On AMD CPUs the CPUID cache probe found nothing, so `make test` stopped there, and davros on FreeBSD or illumos used fallback cache sizes | Done: `make test` runs to its end on an EPYC 7R32.  Such hosts calibrate once more after the upgrade |
| 1-155 | 1.x | No test sees that the probe reads every CPU of an AMD part, whose L3 caches can differ in size | After the release |
| 1-156 | 1.x | On a CPU with unlike caches a start under a `taskset` of the smaller half calibrates again, and so does the next start without it (shown on simulated L3 sizes) | After the release |
| 1-161 | 1.x | The two-GPU test wanted a tensor-parallel reply equal to one GPU's, and failed 5 of 5 on A10Gs.  Not a fault of the split: its KL is one card's on three models, and the replies part at a near tie | Done (the test): a near tie of at most 0.65 nats passes.  It is weak against a wrong weight slice (31 of 84 planted ones fail it); `test_cu_model` compares logits |
| 1-152 | 1.x | End-to-end scripts drew server ports from the range Linux uses for outgoing connections, so a start could fail on a port in use | Done: no script draws a port above 32003 |
| 1-154 | 1.x | FreeBSD's range starts at 10000 by its source, so those ports are still exposed there, and eight scripts do not take `E2E_PORT` | After the release |
| 1-153 | 1.x | The portable build's checks passed with the run-time VNNI check removed, which would crash every CPU without VNNI | Done: the check calls the kernels' entries without VNNI too, and gates 1 and 4 run it |
| 1-162 | 1.x | The release workflow published the whole changelog section as the release's notes: over 330,000 characters for v0.3.0, where GitHub refuses a body over 125,000 | Done: the notes are a page of their own, `docs/release-notes/<version>.md`, and the workflow checks their length before it builds |
| 1-163 | 1.x | About half of the changelog's entries under Changed for v0.3.0 (99 of 197) compare with an earlier state of the same development, which no release had | One sentence at the head of the section says so.  After the release: rewrite or fold them |
| 1-149 | 1.x | `make` does not rebuild a test when only a header it includes changed.  The gates build clean trees | After the release |
| 1-157 | 1.x | `test_server_procs` has a data race of its own, so it is not among the tests run under ThreadSanitizer | After the release |
| 1-158 | 1.x | Three parts of row 3-181's fix can be taken out with no test failing | After the release |
| 1-159 | 1.x | Small faults of the gate scripts: a wrong file name in a header, a login during timed parts, a missing script passed over in silence | Done; no verdict of a saved run changed |
| 1-160 | 1.x | A rerun of gate 4's Intel GPU parts alone deletes the build they need, so a rerun costs the whole gate | After the release, unless gate 4 needs a rerun before it |
| 1-164 | 1.x | The release gates run `make check-dst` with 50 seeds, GitHub's CI with 1,000.  A seed that fails was met only in CI, after the release | Open.  That seed is now replayed in every run |
| 1-165 | 1.x | A simulation run with `DST_LINK=1` could end with a memory leak reported although every check passed.  A child process was killed while a job waited for room for its checkpoint read, and the harness freed only the reads on other lists.  In the program a killed child's memory goes with its process | Done: the harness frees every read a killed child still held.  Of 11 seeds with reads out at the child's death, 4 leaked before and none does now |
| 1-166 | 1.x | A simulation run without the link could fail because a request gave up 5 s into an engine restart that had already happened (seed `0x21125657135961e5`, 1 of 24,000).  One job's device work moved the simulated clock by 9 s while every waiting request stood still, which no server does | Done, in the harness: the wait outlasts the run's device work, and every default run replays the seed |
| 5-296 | 5.2, 3.18 | On Vulkan the kernels of a prompt step follow its row count, so a prompt whose beginning was cached, or that is cut into other steps, gets other bits; CUDA and the CPU do not differ there.  On an A10G, 3 of the 9 replies of 18 that parted from the CPU's stop parting with `--prompt-cache off` | Open: one kernel for each weight shape, as on CUDA.  A trial on SmolLM2-1.7B Q4_K_M made the first token 2 to 10% later with one request and 8 to 46% where prompts mix with decoding, and decoding there 10 to 32% slower; the owner decides |
| 5-250 | 5.4 | With `--device vulkan`, the GPU's cache of hot experts (`--moe-cache-mib`) runs kernels of its own, so a reply can depend on which experts were cached; on CUDA it has the host's bits (row 5-245) | Open |
| 5-310 | 5.4 | Recurrent models (Qwen3.5, LFM2, Mamba, Nemotron-H) run whole on one device: the CPU part of a layer split refuses them | Open |

The rehearsals' results are below, each on a commit before the release's last one, so they do not
stand in for the release's own run of every gate on one commit.

| Gate | Host | Result |
|---|---|---|
| 1 | an Intel AVX-512 server; an AMD EPYC 9R14 | 97 steps passed on each, 0 failed; ten fuzz targets for ten minutes each, 0 findings |
| 2 | the EPYC; a Xeon E5-2697 v2 (AVX, no AVX2) | 21 and 8 passed, 0 failed |
| 3 | an A10G | 55 passed, 0 failed, 2 expected failures (rows 3-164, 5-296), 2 skipped (they need two GPUs) |
| 4 | Fedora with an Intel UHD 630 | 44 passed, 0 failed, 1 skipped (it needs two GPUs).  The CPU has no VNNI, so gate 1 covers row 4-90's kernels |
| 5 | Windows 11, Core Ultra 7 258V, Arc 140V, NPU | 52 passed, 0 failed, 5 skipped (the NPU's disk KV test, and four result-line counts) |
| 5b | Windows Server 2022 | 9 passed, 0 failed, 1 expected failure (row 4-62) |
| 6 | FreeBSD 15.2 in two builds; illumos | 6 and 1 passed, 0 failed |
| 7 | an A10G | 19 passed, 0 failed, 2 expected failures (rows 3-164, 5-296), 1 skipped (it needs two GPUs).  davros's GPU replies part from its CPU's in 5 of 21 on CUDA and 8 on Vulkan, llama.cpp's in 10 and 10 |
| 8 | an A10G | 3 passed: both servers answered every turn |

On four A10Gs the CUDA leg of gate 3 had no failure but row 1-161's.  Not run: macOS.

## Points where the reports changed the brief

- **`xtc_batch` is not used for the scheduler.** A batch group cannot be created after its loop
  has run (`libxtc src/ptc/batch.c`, `xtc_batch_create` returns `XTC_E_AGAIN` once
  `sched.phase != 0`), so a supervised engine could not recreate its group after a restart; and
  its strict-FIFO, fixed-charge admission cannot express prefix-match slot choice or per-step
  KV growth. davros keeps its own scheduler inside a supervised proc. Revisit if libxtc lifts
  the restriction (design §7 q9).
- **No isolates (`xtc_tnt`).** `GenSession` is already the per-request state machine.
- **libxtc in `--server` first** (2026-11-08); `--rpc-worker` and the CLI update check followed
  on 2026-11-14, and Stage 2.8 brings the remaining modes.
- **No model compute on fibers.** Fiber stacks are 256 KiB; kernels and vendor runtime calls run
  on device threads (one persistent OS thread per device).
- **Few accelerators give a pollable fence fd.** Vulkan (`SYNC_FD`), OpenCL with
  `cl_khr_external_semaphore_sync_fd`, DRM syncobj and IREE do. CUDA, HIP, Level Zero, Metal,
  Core ML, OpenVINO and ONNX Runtime do not; they use a waiter thread with `xtc_promise`, or on
  Linux a host callback writing an `eventfd`.

## Decisions

Settled by the owner, 2026-11-08:

| Question | Decision |
|---|---|
| I/O loops in the server | One loop. Add more only when measurement shows the loop is the bottleneck. |
| TLS | Yes eventually, not in v1. |
| First GPU backend | Vulkan (then Metal, then CUDA/HIP). |
| Big-endian hosts | Not supported for now: refuse with a clear error. sparcv9 Solnix waits. |
| Where davros lives | Codeberg, `gregburd/davros`, branch `master`. |

Settled by the owner, 2026-11-15:

| Question | Decision |
|---|---|
| What davros is for | The most capable, fastest and most resource-efficient engine of the ones compared, using every processor on the host for the model it serves (see [The aim](#the-aim)). |
| Dependencies | libxtc is a required dependency. GPU and NPU runtimes are optional and loaded when the hardware is present. |
| Backends | Each GPU and NPU backend is a `dlopen` module (`davros-vulkan.so`, later Metal, CUDA, HIP, OpenVINO), so the main binary carries no vendor runtime or licence and runs on a host without one. The CPU backend stays in the binary (5.1). |
| GPU backend order | Kept: Vulkan, then Metal, then CUDA/HIP (5.2, 5.3, 5.5). |
| Benchmark hosts | See [Benchmark hosts](#benchmark-hosts). |
| Concurrency model | libxtc's, everywhere (Stage 2.8–2.15). |
| Comparison set | vLLM, SGLang, TensorRT-LLM, LMDeploy, Ollama/llama.cpp, nano-vllm and ds4. |

Closed: the fixes from the design review (design §7 q14) all landed in P1–P3 (the engine's
monotonic deadlines, `conn_io` deadlines in tensor RPC and HTTP, an atomic
`ApiContext.running`, and the update checker on an `xtc_svr`). CI on Codeberg was Stage 4.0;
the owner set it aside on 2026-11-24 and ruled it out of Stages 1-5 on 2026-12-07 (below).

Settled by the owner, 2026-12-07 (wave 8's rows that needed a ruling on "done"):

| Question | Decision |
|---|---|
| 5.4's MoE split done-when (row 5-126) | Throughput at least the best of the CPU alone, the GPU alone and the in-turn split, and the planner moves experts to the GPU when VRAM allows. Not "both devices above 80% busy": the host's routed-expert work is about 2.4 times the GPU's on the measured hosts, so the CPU bounds any overlap. |
| 3.18's batch invariance (row 3-29) | The CPU path is invariant for every weight type, and a GPU within one kernel choice. CPU and GPU text equal in data mode is not promised: it would need every GPU kernel to match the CPU's rounding. On Vulkan a prompt step's matmul kernels follow the step's row count, so a prompt-cache hit that shortens a prompt step can change its bits (row 5-290, 2026-12-23; batch-invariant Vulkan prompt rows are row 5-296). On CUDA a decode step's routed experts follow the step's entries per expert (the 8-bit GEMV through 4 on average, cu_moe_gemm past it; row 5-302, 2026-12-25), and F16 weights, BF16 ones included, take cuBLAS from 9 rows (CU_GEMV_F16_ROWS), so a step past either switch can change its rows' bits; same_kernel_rows reports both. On the CPU, GPT-OSS's MXFP4 experts take block-exact AMX units on the AMX tier (row 5-298, 2026-12-25), so an AMX host's bits differ from a host without AMX, or `DAVROS_AMX=0`, for MXFP4 models. The CUDA MoE split streams a step's routed experts to the GPU from a row count keyed by the GPU's host link (row 5-278; 256 on an unknown link): steps past it take the GPU's expert bits, below it the CPU's. |
| 3.9's multi-socket measurement (row 3-19) | One run on a 2-socket EC2 metal host, `--engines 2` one engine per node against `--engines 1`, in a report; done whatever the result, the default changed only on a measured gain. |
| CI on Codeberg (row 4-01, Stage 4.0) | Not planned for Stages 1-5. Every merge is gated by the EC2 and LAN matrix instead. |
| Jina encoders and rerankers (rows 3-35, 5-88) | Not planned (v2 is CC-BY-NC and the converter refuses v1). NeoBERT and EuroBERT stay in 5.13. |
| 5.14's "on every backend" (row 5-93) | Vulkan and CUDA (HIP inherits CUDA's code). Done per feature when a GPU part runs it with greedy text equal to the CPU's on one model and the refusal is gone. |
| The ds4 comparison (row 5-60) | Follows 5.9's ds4 families (DeepSeek-V3.2 and V4) and lands after them. |
| `--isolate-engine` with other placements (row 2-19) | Reversed by the owner on 2026-12-18: the whole engine runs in the child (option B, done 2026-12-22), and every placement runs under isolation as in process. |
| macOS CI (row 4-18) | No standing macOS runner: nothing depends on one being up. macOS is built and tested on an EC2 Mac instance (`mac-m4.metal`, `mac1.metal` for x86-64) when a change needs it. |

The v1 release ships as v0.3.0 (owner, 2026-12-29).  Settled by the owner, 2026-12-09 (v1 scope):

| Question | Decision |
|---|---|
| What davros is | A server that saturates every compute device in the host on its own (CPU, NPU, integrated and discrete GPUs), not a CPU engine with an optional GPU. Where davros is behind a competitor, that gap is in scope. |
| Tool calls | davros parses tool calls from every model family it runs, and from Qwen4 (row 3-91). |
| Prefill | The CPU and GPU prompt-processing gaps against llama.cpp and vLLM are in scope for v1, measured with identical config (rows 1-20, 3-92, 3-93, 5-197). |
| Comparisons | Identical config, or it is not a comparison: the same weights where both engines load them, the same threads, slots, context, prompt lengths, batch settings and client. A run in each engine's own best format is a separate, labelled table. |
| v1 scope | P0 includes the agent model families on Vulkan and CUDA (rows 5-09, 5-13). Vision and audio (5-74, 5-75, 3-40) come after v1. Added: MTP and EAGLE-3 draft heads (5-200), Ollama's native API (3-98), parser fuzzing (1-21), an agent-shaped benchmark (1-22), a survey refresh with the engines never measured (1-25), the docs refresh (1-26) and the release with packages (4-38). The competitor rerun on the v1 tag (1-23) follows v1. |
| Stage 6 | Starts at the v1 tag. The ten rows that need hardware not yet acquired (Mac: 5-14, 5-53, 4-16, 4-17; AMD: 5-34, 5-35, 5-37, 5-182; Linux NPU: 5-51, 5-52) land as the hardware arrives, and may land after Stage 6 starts. |
