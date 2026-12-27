# davros

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An LLM inference engine written from scratch in C, built on the [libxtc](https://codeberg.org/gregburd/libxtc)
concurrency runtime. One binary (`davros`), no Python, no other third-party libraries. It runs on
CPUs, and an optional Vulkan backend runs dense models on a GPU; the plan is to run each model
across every CPU, GPU and NPU in the machine ([docs/ROADMAP.md](docs/ROADMAP.md)). It runs ternary models (BitNet b1.58, Falcon3-1.58bit, Ternary-Bonsai),
mixture-of-experts models (Mixtral, DeepSeek-V2, Qwen3-MoE) and ordinary GGUF models, and serves them over an
OpenAI-compatible API with a built-in web chat.

davros is a fork of [Project Zero](https://github.com/shifulegend/project-zero) (v0.2.0); the
benchmarks and reports in this repository from before the fork were measured as Project Zero
(binary `pz`).

<p align="center">
  <img src="docs/demo_bitnet.gif" width="720" alt="davros answering a question with BitNet b1.58-2B-4T on a 4-vCPU Xeon, 15 tok/s">
</p>

## Quick start

Linux x86-64:

```bash
curl -fsSL https://codeberg.org/gregburd/davros/raw/branch/master/install.sh | sh
curl -fL -o SmolLM2-135M-Instruct-f16.gguf \
  https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-f16.gguf
davros --model SmolLM2-135M-Instruct-f16.gguf --prompt "What is the capital of France?"
davros --model SmolLM2-135M-Instruct-f16.gguf --server --port 8080   # web chat at http://localhost:8080
```

The installer checks the release checksum and needs no root. To build from source instead:

```bash
git clone --recurse-submodules https://codeberg.org/gregburd/davros.git && cd davros
make demo   # builds, downloads SmolLM2-135M, prints "The capital of France is Paris."
```

You need GCC or Clang (with its C++ compiler, for the chat-template parser), make, pthreads and
libm. Every model runs on any x86-64-v2 CPU (2009 and later). The released binary carries its model
kernels for AVX-512, AVX2 and the x86-64-v2 baseline and runs the one the CPU supports
(`davros --version` names it); below AVX2 they run several times slower. A binary built with
`make release` uses the build host's instructions and refuses to start on a CPU without them.
Installer options, manual install and `davros config` (saved settings):
[docs/INSTALL.md](docs/INSTALL.md).

From source, davros builds and passes its tests on Linux (x86-64, aarch64, and riscv64 with
vector kernels), FreeBSD 15 (clang or the ports gcc 14, `gmake`; Vulkan through Mesa), illumos (gcc or clang, `gmake`;
the CPU engine: it builds, serves and, with `--isolate-engine`, restarts a crashed engine
process), and
Windows (MSVC with CMake; Vulkan on Intel Arc, CUDA on NVIDIA, and `--quantize` writes the same
bytes as on Linux), and macOS on Apple silicon (CPU only; no Metal yet). Details:
[docs/reports/platforms-2026-11-24.md](docs/reports/platforms-2026-11-24.md).

## Benchmarks

Decode speed in tokens per second, best of 3 runs, temperature 0, nothing else running on the
machine. Older runs, other machines and methods: [docs/BENCHMARK.md](docs/BENCHMARK.md).

### Intel Xeon @ 2.80 GHz (Cascade Lake), 4 vCPU — 2026-10-29

500 tokens per run (DeepSeek: 200). Tok/s at 4 threads; the chart has 1–4 threads.

| Model | davros | llama.cpp | ik_llama.cpp | bitnet.cpp |
|---|---|---|---|---|
| SmolLM2-135M F16 | 70.8 | 70.8 | **75.5** | – |
| SmolLM2-1.7B Q4_K_M | 14.9 | 16.3 | **18.2** | – |
| BitNet b1.58 2B-4T, official I2_S GGUF | 13.3 | – | **19.4** (converted to IQ2_BN) | 14.2 |
| DeepSeek-V2-Lite-Chat Q4_K_S | 12.3 | 11.5 | **14.2** | – |

<p align="center">
  <img src="benchmark_results/sweep_h2h_2026-10-29/throughput_vs_threads.png" width="860" alt="Decode tok/s vs threads on the 2.80 GHz Xeon: davros, llama.cpp, ik_llama.cpp and bitnet.cpp">
</p>

Logs and screenshots: [sweep](benchmark_results/sweep_h2h_2026-10-29/) ·
[DeepSeek](benchmark_results/deepseek_h2h_2026-10-29/).

On a 2.10 GHz Xeon with AVX-512 BF16 (2026-10-23), davros was 27–36% faster than bitnet.cpp
on BitNet (54–60% with `--classifier int4`) and 18–34% faster than llama.cpp on SmolLM2-135M.

Output quality: perplexity is within 0.7% of llama.cpp on SmolLM2-135M/1.7B, Qwen2.5-0.5B,
Qwen3-0.6B and Mamba-130m ([report](docs/reports/ACCURACY_PARITY_2026-10-19.md)).

## Models

Tested end to end:

| Model | Format |
|---|---|
| BitNet b1.58 2B-4T | converted `.bin`, official I2_S GGUF |
| Falcon3-3B-Instruct-1.58bit | I2_S GGUF |
| Ternary-Bonsai-27B (Qwen 3.5 hybrid) | Q2_0 GGUF |
| DeepSeek-V2-Lite-Chat | Q4_K_S, Q2_K, Q4_K_M (current layout) GGUF |
| GigaChat3.1-10B-A1.8B, GLM-4.7-Flash | Q4_K_M, Q4_K, Q8_0 GGUF; CPU, CUDA and Vulkan (MLA whole on one GPU, or as the MoE split on CUDA) |
| Qwen3.5-0.8B / 2B | Q8_0, Q4_K_M GGUF |
| Qwen3-8B, Qwen3-0.6B, Qwen2.5-0.5B-Instruct | Q4_K_M, Q8_0 GGUF |
| SmolLM2-135M / 1.7B-Instruct | F16, Q8_0, Q4_K_M GGUF |
| Mamba-130m | F16 GGUF |
| Mixtral-8x7B-Instruct-v0.1 | Q4_K_M GGUF |
| Llama-3.2-1B-Instruct | Q8_0 GGUF |
| Gemma 1.1 2B, Gemma 2 2B, Gemma 3 1B, Gemma 4 E2B / E4B | Q8_0 GGUF |
| Gemma 3n E2B (E4B: same layout, not run) | Q8_0 GGUF; CPU; text only (vision and audio towers not run) |
| Gemma 4 31B, Gemma 4 26B-A4B | Q4_K_M GGUF; CPU |
| Phi-2, StarCoder2, Granite 3.x, OLMo 2, SmolLM3, Command R7B, Falcon-7B | GGUF (llama.cpp's converter); CPU; Granite 3.x and SmolLM3 also CUDA and Vulkan |
| OLMoE, Granite 3.x MoE, Phi-3.5-MoE, Qwen1.5-MoE, Qwen2-57B-A14B | GGUF; CPU |
| Mamba-2, Granite-4.0-H, Falcon-H1, Jamba Reasoning 3B | GGUF; CPU, one request at a time |
| LFM2, LFM2.5 (dense) | GGUF; CPU; CUDA and Vulkan, whole on one GPU (no CPU/GPU layer split, row 5-310) |
| RWKV-6, RWKV-7 (RWKV's own tokenizer) | GGUF; CPU, one request at a time |
| Qwen3.5-MoE (Qwen3.5-35B-A3B), Qwen3.6-35B-A3B, Qwen3-Next (80B-A3B) | Q2_K, Q4_K_M (unsloth UD) GGUF; CPU; Qwen3.5/3.6-MoE also CUDA and Vulkan (whole on one GPU or as the MoE split) |
| Qwen4-35B-A3B (Qwen3.8-Flash-Next: same arch, not run) | Q4_K_M GGUF; CPU; CUDA and Vulkan, whole on one GPU or as the MoE split (`--cpu-moe`, `--n-cpu-moe N`: 5.3 GB of an 8 GB card at a 4096-token context); context set by `--ctx-size` and the memory sizer |
| Phi-3.5-mini, Phi-4-mini | Q4_K_M GGUF (pass `--ctx-size 4096` or less for LongRoPE's short factors) |
| GPT-OSS 20B | MXFP4 GGUF |
| bge-small-en-v1.5, nomic-embed-text-v1.5, Qwen3-Embedding-0.6B, bge-m3 | F16 / Q8_0 GGUF, for `/v1/embeddings` and `--embed` |
| gte-reranker-modernbert-base, bge-reranker-v2-m3 | F32 / F16 / Q8_0 GGUF, for `/v1/rerank` |
| Qwen3-Reranker-0.6B | F32 / F16 / Q8_0 GGUF (llama.cpp's converter), for `/v1/rerank` |
| NVIDIA Nemotron-3.5-Bolt-74B-A9B-24GB (Nemotron-H: Mamba-2, attention and latent MoE) | NVIDIA's GGUF (NVFP4, IQ2_XXS, Q8_0); CPU, one request at a time |

A model split over several files by llama.cpp's gguf-split loads from its first file (`-00001-of-N`).
`--expert-stream` reads its experts from the split that holds each. DeepSeek-V3/R1 files in
llama.cpp's older layout (an unsplit `attn_kv_b` with a query LoRA) load too.
Other models with these architectures load the same way; Qwen3-30B-A3B (Qwen3-MoE) was checked
against master's greedy text and with 4 concurrent requests, nothing more. The official BitNet GGUF ships a broken chat
template; davros replaces it at load with the model card's.

## Features

- Web chat and an OpenAI-compatible `/v1/chat/completions`, with streaming, cancel, optional API
  key and CORS, `/metrics`, `--log-level`, and `--parallel N` to serve several users at once, batched
  into one forward pass per token for every architecture except RWKV, PrismML's Q2_0 Qwen3.5 files
  and a server with `--remote-layers`, which serve one request at a time
- With `--parallel`, dense models keep their KV in one pool of blocks: memory follows the
  tokens held, a prompt prefix shared by several requests is computed once, and when the pool
  runs out the newest request is preempted and recomputed later (`--max-batched-tokens` and
  `--max-seqs` bound a step)
- Sampling controls, JSON mode (`--json`), speculative decoding (`--draft-model`, which also takes
  a Qwen4 MTP file, a DeepSeek-V3/GLM model's own nextn layer or, in the server, a DFlash draft,
  on the CPU or, with `--device cuda`, on the GPU for requests that send `"speculative": true`;
  in the server also
  `--spec auto|ngram`, the same text either way), best-of-N
  (`--best-of`) and tree search (`--mcts`)
- LoRA adapters (`--lora`; on the CPU and on Vulkan and CUDA GPUs), image input (`--vision`),
  RAG memory (`--memory-db`, dense llama-family models only), a tool-use agent
  (`/agent` in the terminal chat), watermarking (`--watermark`)
- KV cache in f32, int8 or int4 (`--kv-type`), on disk when RAM runs out (`--kv-offload`), with
  prompt caching (`--prompt-cache`)
- A model's layers split across machines (`--remote-layers`); a worker that dies or hangs is
  reconnected and the conversation replayed (`--remote-retry-s`)
- The fastest SIMD path picked at startup: AVX-512 VNNI, AVX-512, AVX-VNNI, AVX2, ARM NEON/dotprod
  or scalar
- Mixture-of-experts models larger than RAM run on the CPU with `--expert-stream`: the routed
  experts stay in the GGUF and are read into a bounded cache (`--expert-cache-mb`) as each token
  picks them. Qwen3-235B-A22B Q2_K (85.7 GB) decodes at 1.8 tok/s on a 62 GB machine, and
  Qwen3-30B-A3B in a 5 GiB memory limit at 5.5 tok/s, against 2.8 from the mapped file
- A CPU thread pool that keeps its speed when another process shares a core: work is split
  into small chunks the free threads claim, so a thread that loses its core does not stall the
  step (86-93% of quiet speed with one busy core on floki, where a barrier pool keeps about 25%)
- A Vulkan GPU backend for the server and the CLI's `--prompt` (`--device vulkan`, built with
  `make VULKAN=1`): dense models with F32, F16, Q8_0, Q4_K or Q6_K weights (Q4_K_M files run
  whole on the GPU; Q4_0, Q4_1, Q5_0, Q5_1, Q5_K, Q3_K and Q2_K are converted to Q8_0 at
  upload), Qwen3, Gemma 3, GPT-OSS (whole on the GPU only, not beside the MoE split), Qwen3.5
  and Qwen3.6 dense models (Gated DeltaNet; whole on one GPU), Qwen3.5/3.6 MoE and Qwen4
  (whole, or beside the MoE split), and routed-expert MoE (Mixtral, Qwen3-MoE); a MoE model
  larger than the GPU runs its attention on
  the GPU and its routed experts on the CPU (`--cpu-moe`, `--n-cpu-moe N`, or by itself under
  `--placement auto`), with prompt steps streaming the experts to the GPU; `--list-devices` shows
  the GPUs. It is a module,
  `davros-vulkan.so`, loaded from beside the binary (or an absolute directory in
  `DAVROS_BACKEND_PATH`), so `davros` itself needs no Vulkan library. `--gpu-layers N` runs the
  last N layers on the GPU and the rest on the CPU, for a model that does not fit in GPU memory;
  `--placement auto` (the default) measures both devices at startup and picks the split, a CPU
  and GPU pipeline when that pays, the whole model on the GPU, or the CPU alone when it is
  faster; `--kv-type i8` halves the GPU's KV cache, and on NVIDIA RTX GPUs Q8_0 prompt steps run on
  int8 cooperative matrices
- `--device cuda:0,cuda:1` (or `vulkan:0,vulkan:1`, `hip:...`, or a mix) places a model's layers over
  several GPUs; `--tensor-parallel N` splits each layer over N CUDA GPUs of the list (vLLM's
  `--tensor-parallel-size`), and with more GPUs than N the runs of N are pipelined
- A CUDA backend (`--device cuda`, built with `make CUDA=1 CUDA_ARCH=sm_NN`, or
  `CUDA_ARCH_FLAGS="-gencode ..."` for several GPUs; compute capability 7.0+, Volta with a CUDA
  12 toolkit since CUDA 13 builds 7.5 and later), also a module
  (`davros-cuda.so`): the same models as Vulkan, cuBLAS for
  batched steps, and `--cpu-moe`
- `--isolate-engine` (Linux, FreeBSD, illumos, Windows) runs the whole engine in a child process
  that the server restarts after a driver crash, a hung step or a lost GPU, for every placement.
  On Linux the server also ends an engine process that stops without ending (stopped, or
  waiting in its crash handler after a fault inside the allocator) and starts the next one.
  Without the option such a crash can leave the server itself stopped, answering nothing and
  ignoring `SIGTERM`: run it under a service manager that checks `/health` and kills with
  `SIGKILL`
- OpenAI request options: `logprobs`/`top_logprobs`, `n` (`--max-n`), `logit_bias`,
  `min_tokens`, `stop_token_ids`, and on `/v1/completions` `echo` and token-id prompts
- Tool calling (`tools`, `tool_choice`) in Hermes JSON (Qwen2.5/3), Qwen XML (Qwen3.5/3.6,
  Qwen3-Coder, Qwen4), Llama 3, Llama 4 and LFM2 pythonic, Mistral, Gemma 4, GPT-OSS (harmony),
  DeepSeek V3/R1/V3.1 and V3.2/V4, Kimi-K2, GLM-4.5/4.6/4.7, Command-R and Command-R7B, Granite 3,
  MiniMax-M2, GigaChat3 and Phi-4-mini chat formats (a call is constrained to its format under
  `tool_choice` `auto` too, from its marker on), and
  `response_format` `json_schema` (output constrained by a grammar built from the schema);
  `--grammar-memory-mb` bounds the memory all requests' grammars use
- `--sliding-kv capacity` for Gemma and GPT-OSS models whole on one GPU: their sliding-window
  layers keep each request's window, not its context, so the card holds more positions; such
  a server reuses no prompt from the prefix cache, so the default (`reuse`) does this only
  for a context that would not start otherwise
- Disk KV checkpoints (`--kv-disk-dir`, `--kv-disk-mb`) that survive restarts, so a long
  conversation's next turn skips its prefill; the REPL keeps the conversation, with `/clear`,
  `/save NAME` and `/load NAME`, and `/agent --save NAME` / `--resume NAME` keep and continue an
  agent session
- `--model` takes a Hugging Face directory (safetensors + `config.json` + `tokenizer.json`),
  including AWQ, GPTQ and FP8 checkpoints, as well as a GGUF; it loads as the GGUF llama.cpp's
  converter writes, with identical output
- `davros --quantize in.gguf out.gguf --type Q4_K_M` (and `--imatrix-collect`), byte-identical to
  `llama-quantize`: [docs/QUANTIZE.md](docs/QUANTIZE.md)
- `--fit auto` (or `--fit 6GB`): quantize a high-precision model at load to fit the host, per
  tensor by sensitivity (the LookAtMyQuant method), cached after the first start:
  [docs/QUANTIZE.md](docs/QUANTIZE.md), [measurements](docs/reports/fit-2026-11-23.md)
- `POST /v1/rerank` for cross-encoder rerankers and `POST /v1/systemone` for decision models
  (laya's typed questions), with `POST /v1/systemone/batch` for laya-serve clients and
  `davros batch` for offline decision files; ModernBERT matches llama.cpp run with `-fa off` (stock llama-server
  differs in the third decimal), and BERT-family models (bge, XLM-R), NeoBERT and EuroBERT
  follow transformers' float32 values; `--encoder-max-tokens` bounds a request on all three
  encoder routes
- An Intel NPU backend for prompts (`--device openvino`, built with CMake `-DDAVROS_OPENVINO_DIR=`):
  the NPU runs each request's prompt, the CPU generates
- Encoders run on the GPU too: `--device vulkan|cuda` with an embedding, rerank or decision model
- `POST /v1/embeddings` for embedding models (bge, nomic-embed, Qwen3-Embedding), at most 2048
  inputs and 65536 tokens per request; `--embed` prints a text's vector
- OpenAI `/v1/responses` (with `previous_response_id`) and Anthropic `/v1/messages` (and
  `/v1/messages/count_tokens`); a stored
  response is read back only by its random id and with the API key that stored it
  (`GET /v1/responses/{id}`); a tool call the model made is replayed byte for byte on the next
  turn, so the prefix cache hits
- Ollama's native API (`/api/chat`, `/api/generate`, `/api/embed`, `/api/tags`, `/api/show`,
  `/api/ps`, `/api/version`) on the same request path, so Ollama-only tools and editors connect
- HTTPS with `--tls-cert`/`--tls-key` in builds with OpenSSL 3 (release binaries have none;
  `davros --version` says); `--host` binds another address (off loopback it needs `--api-key`)
- `--otlp-endpoint` sends a span per request to an OpenTelemetry collector
- Operations: `timings` in every response, `GET /load` for load balancers, request `priority`,
  `cache_salt` to keep tenants' cached prompts apart, and `davros batch in.jsonl out.jsonl` for
  OpenAI batch files
- Activation steering: llama.cpp control vectors (`--control-vector`) and a per-request
  `steering` field, on the CPU and on Vulkan and CUDA GPUs
- Thinking models: the `<think>` block (GPT-OSS: its analysis channel) comes back as
  `reasoning_content` (`--reasoning-format deepseek`, the default; `none` leaves it in
  `content`), and
  `--reasoning-budget N` closes it after N tokens

Every flag: `davros --help`. Every web UI control and API route: [docs/WEBUI_GUIDE.md](docs/WEBUI_GUIDE.md).

| Web chat, light theme | Settings, dark theme |
|---|---|
| ![Web chat showing a reply with token counts](docs/design/screenshots/webui-reply-light-2026-10-23.png) | ![Settings panel with sampling and server defaults](docs/design/screenshots/webui-settings-dark-2026-10-23.png) |

## Development

```bash
make release   # optimised build for this CPU
make test      # all tests, under AddressSanitizer and UBSan
make fuzz CC=clang   # libFuzzer harnesses for the input parsers (tests/fuzz/README.md)
make dist      # portable x86-64 binary, as shipped in releases
make release VULKAN=1   # with the Vulkan backend (needs glslc and the Vulkan loader)
```

Kernels are in [src/math/](src/math/), model loading in [src/core/](src/core/), the forward pass
in [src/transformer/](src/transformer/), the server in [src/api/](src/api/) and the web UI in
[webui/src/](webui/src/). How the kernels work: [docs/KERNEL_INTERNALS.md](docs/KERNEL_INTERNALS.md).
What is planned: [docs/ROADMAP.md](docs/ROADMAP.md). Project Zero's phase history:
[docs/architecture/IMPLEMENTATION_PLAN.md](docs/architecture/IMPLEMENTATION_PLAN.md).

Read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request. Open problems where help is
welcome:

- **Q4_K on dense models.** Qwen3-8B Q4_K_M is 1.6–1.9× slower than llama.cpp on the same machine.
  Six attempts are written up in the
  [investigation](docs/BENCHMARK.md#qwen3-8b).
- **INT8/INT4 output layer.** Since the fix for [upstream issue #27](https://github.com/shifulegend/project-zero/issues/27)
  removed the VNNI fast path in [src/math/parallel_matmul.c](src/math/parallel_matmul.c),
  `--classifier int4` is slower than the default at 4 threads on the 2.80 GHz Xeon (12.3 vs 13.3 tok/s).
- **Cascade Lake.** On the 2.80 GHz Xeon, which has no AVX-512 BF16, davros trails
  ik_llama.cpp on every model and bitnet.cpp on BitNet.

Changes in each release: [CHANGELOG.md](CHANGELOG.md). Reporting a vulnerability: [SECURITY.md](SECURITY.md).

## License

[MIT](LICENSE)
