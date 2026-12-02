# Project Overview — davros

> Canonical source of truth. Tool adapters (CLAUDE.md, AGENTS.md, gemini/GEMINI.md,
> .github/copilot-instructions.md) summarize and link here. Keep this current.
> Last updated: 2026-11-15.

## Purpose
`davros` is a from-scratch, CPU-optimized LLM inference engine in C/C++ targeting
**BitNet b1.58 ternary weights**, **DeepSeek-V2** (MoE + MLA attention), **Qwen3.5/3.6**
(hybrid Gated-DeltaNet + Gated-Attention), **Mamba-1** state-space models (GGUF arch `mamba`,
`src/transformer/mamba.c`, verified against a numpy reference on mamba-130m), and **Qwen3-MoE** (e.g. Qwen3-30B-A3B — routed MoE
+ plain GQA with per-head QK-norm, `src/transformer/qwen3moe_attention.c`) architectures.
The GGUF loader (`config_from_gguf()` in `src/core/gguf_loader.c`) is **architecture-agnostic**
— it keys metadata off the GGUF `general.architecture` string — so **dense GGUF transformers**
(Llama-family) also run through a generic path; DeepSeek-V2/Qwen3.5/Qwen3-MoE are each
special-cased in `weights_from_gguf()`. **SmolLM2-135M-Instruct F16 is the verified dense model**
(up to 83.79 tok/s); the loader accepts `llama`, `qwen2`, `qwen3`, `qwen3moe`, `qwen35`, `deepseek2` (V2-Lite
legacy layout), `mamba` and `bitnet*`; Mistral and Mistral-Nemo files (converted as `llama`)
load with their `attention.key_length` head width; other models of these architectures load
but are not verified against a reference. Gemma, Phi, Mixtral-style experts in a `llama` file,
current-layout DeepSeek files and unknown architectures are refused at load (2026-11-10). Qwen3-MoE support (fixes issue #32) is verified via a synthetic in-memory GGUF
fixture (`tests/test_gguf_loader_qwen3moe.c`, covers loader + a real forward-pass token through
the new attention path) — real-model golden-output verification against
Qwen3-30B-A3B-Q4_K_M.gguf is a separate follow-up (not run in this environment; see
`docs/ai/decision-log.md`'s 2026-07-24 entry). There is also a
**partial** OpenAI-compatible HTTP API layer (Phase 21 — see below). Goal (owner, 2026-11-15):
the most capable, fastest and most resource-efficient engine of the ones compared (vLLM, SGLang,
TensorRT-LLM, LMDeploy, Ollama/llama.cpp, nano-vllm, ds4), running each model across every
processor on the host (CPU, GPUs, NPUs) and built on libxtc's concurrency model throughout; the
plan is `docs/ROADMAP.md`. Today: CPU SIMD kernels plus a Vulkan backend for dense models.

## Stack & key dependencies
- **Languages:** C99 (engine). One **temporary** C++17 translation unit
  (`src/tokenizer/chat_template.cpp`) is slated for a C port — target is 100% C
  (tracked in `.github/ROADMAP.md` → "Language & Dependency Goals").
- **Build systems:** `Makefile` (primary, per-file SIMD flag control) and `CMakeLists.txt`
  (used by the security-audit workflow). Both are first-class — keep them in sync.
- **Runtime deps:** POSIX threads (`-pthread`), libm, libstdc++ (C tests link C++ objects).
- **libxtc** (concurrency runtime, ISC): git submodule `third_party/libxtc` pinned at libxtc main `d51d9c8a` (v2.2.0 plus the 2.3 receive mark and `xtc_recv_match_ex`),
  built per variant by `dist/configure --with-tls=none --with-accel=auto|no [--with-io-backend=epoll]`
  into `build/xtc/libxtc.a` (Makefile) or an ExternalProject (CMake; an ASan copy for tests),
  statically linked. davros-side settings live in `src/runtime/xtc_rt.c` (256 KiB fiber stacks,
  self-sizing blocking pool, max(4, CPUs) growing to 64, since 2026-11-12). `docs/design/libxtc-architecture.md`: P0 links it, P1/P2 (2026-11-09)
  run the HTTP server and the generation scheduler on it; P3+ add restart semantics, more devices
  and observability. Clang ASan via nixpkgs needs
  compiler-rt's headers on `CPATH` (libxtc includes `<sanitizer/common_interface_defs.h>`).
- **SIMD:** AVX2 / AVX-512F / AVX-512VNNI / AVX-VNNI(256) / ARM NEON+dotprod, runtime-dispatched.
- **Model format:** GGUF (llama.cpp-compatible) + a native packed `.bin` for BitNet.
- **No third-party ML libs** — kernels, GGUF reader, tokenizer, sampler are all in-tree. libxtc
  is the one required runtime dependency; GPU/NPU runtimes (Vulkan today) are optional.
- **Python (tools only, temporary):** conversion/dev/test scripts in `tools/` use
  `huggingface_hub`, `torch`, `transformers`, `safetensors` (not needed to build/run the
  engine). The final product targets **zero Python** — see `.github/ROADMAP.md`.

## Architecture overview
Load (GGUF/`.bin` → weights, mmap) → tokenize (GGUF tokenizer + Jinja-style chat template) →
forward pass (embedding → per-layer {RMSNorm, attention (MHA/GQA or MLA), FFN/MoE} → final
RMSNorm → classifier) → sample → decode. SIMD backend and classifier quantization are selected
at runtime (`--simd`, `--classifier`, or auto/calibration).

## Important directories
| Path | Purpose |
|------|---------|
| `src/core/` | Weight/GGUF loading, quantization, MoE config, run-state, hardware profile |
| `src/math/` | SIMD matmul/elementwise kernels (F16, Q4K, Q5_0/1, Q5K, Q2K, Q8_0, ternary VNNI; Q8_0 on Intel AMX, `q8_0_amx.c`) |
| `src/transformer/` | Attention (MHA/GQA), MLA attention, MoE routing/FFN, FFN, generation loop |
| `src/tokenizer/` | GGUF tokenizer (encode/decode/load), chat template (C++) |
| `src/api/` | HTTP server (libxtc listener + per-connection fibers), connection I/O with deadlines (`conn_io`), SSE streaming, JSON parse, chat compilation |
| `src/engine/` | Generation scheduling on libxtc: `engine` proc (admission, cancel, delivery), `batch_core` (multi-slot batched decoding), `device_worker` (the thread that runs model compute) |
| `src/backend/` | Device interface (`include/backend/backend.h`, ROADMAP 5.1): `backend` (`dv_backend_load` dlopens `davros-<name>.so`; `dv_parts_begin` runs a step through layer-range parts), `cpu_backend` (the built-in CPU device) |
| `src/gpu/` | Vulkan backend, built only into the module `build/davros-vulkan.so` (`make VULKAN=1`; the binary links no Vulkan): `vk` (device, buffers by device address, pipelines, submit), `vk_model` (a layer range's forward pass on the device), `vk_backend` (the module's `DvBackendOps`), `shaders/*.comp` (GLSL, embedded as SPIR-V) |
| `src/cuda/` | CUDA backend, built only into the module `build/davros-cuda.so` (`make CUDA=1`; the binary links no CUDA): `cu_model` (device, upload, step, CUDA graphs, the step wait it hands the host), `cu_kernels.cu` (GEMV, attention, norms; nvcc), `cu_backend` (the module's `DvBackendOps`); cuBLAS for the GEMMs. The same sources build `build/davros-hip.so` (`make HIP=1`, hipcc, hipBLAS; untested on AMD hardware) through the name mapping in `include/cuda/cu_compat.h` |
| `src/kv_cache/` | KV cache strategy/compression, sliding window |
| `src/sampling/` | RNG, temperature, top-k, top-p, argmax |
| `src/memory/` | Aligned alloc, mmap |
| `src/runtime/` | libxtc process settings (`xtc_rt`: stack size, blocking pool), `rt_stats` (`xtc_hist` for `/metrics`), `svr_child` (an `xtc_svr` kept by a supervised keeper that restarts it) |
| `src/update/` | Phase 38 update notices: SemVer, GitHub Releases check, cache; the "update" `xtc_svr` (`update_svr.c`), run by the server and by an interactive CLI run on a small app of its own (`update_cli.c`) (notify-only) |
| `src/distributed/` | Phase 28 pipeline split: framed tensor RPC, layer plan (`--remote-layers`), the worker as a libxtc app (`dist_worker.c`, `--rpc-worker`) |
| `src/multimodal/` | Vision encoder/projector/bridge, image load (optional/experimental) |
| `src/config/` | Phase 40 persistent settings: schema, config file, `DAVROS_*` env, argv merge, per-key source (`davros config` lives in `src/cli/config_cmd.c`; web UI save in `src/api/config_endpoint.c`) |
| `src/cli/` | Arg parsing, REPL, `main.c` (builds `davros`); color/progress/live-stats/markdown-render (Phase 22.3, REPL-only) |
| `include/` | Public headers mirroring `src/` |
| `tests/` | Unit + audit + red/blackbox tests (every `tests/*.c` is auto-built & run) |
| `tools/` | Model conversion + benchmark scripts, `changelog.py`, `test_install.sh` |
| `install.sh` | Phase 40.4 installer (release asset; checksum-verified, user-scope) |
| `webui/` | Web chat UI frontend source (Vite+Svelte, Phase 22); build output is embedded into the binary, not shipped as a directory |
| `docs/` | Reports + this `docs/ai/` AI-dev system |
| `docs/design/` | UI/UX design-principles reference used to grade screenshots (Phase 22) |

## Build / test / run (verified)
```bash
make release CC=gcc            # or CC=clang; optimized engine + libs
make test    CC=gcc            # builds & runs EVERY tests/*.c (ASan/UBSan), aborts on first fail
make debug   CC=gcc            # -O0 -g -march=native -fsanitize=address,undefined
make dist    CC=gcc            # PORTABLE binary: -march=x86-64-v2 + per-TU SIMD ISA +
                               # static libstdc++/libgcc; runtime AVX2/AVX-512/VNNI dispatch
cmake -B build && cmake --build build -j$(nproc)   # alternative build (cmake -DDAVROS_DIST=ON = dist)
make release VULKAN=1 [GLSLC=..] [VK_HEADERS=..] [VK_LOADER=..]   # + build/davros-vulkan.so (cmake -DDAVROS_VULKAN=ON)
make release CUDA=1 [CUDA_HOME=/usr/local/cuda] [CUDA_ARCH=native]  # + build/davros-cuda.so (cmake -DDAVROS_CUDA=ON)
make release HIP=1 [ROCM_PATH=/opt/rocm] [HIP_ARCH="gfx90a gfx1100"]  # + build/davros-hip.so (cmake -DDAVROS_HIP=ON; untested on AMD hardware)
./davros --list-devices; ./davros --server --device vulkan --parallel 16 --model m.gguf
./davros --server --device vulkan --gpu-layers 12 --model m.gguf   # last 12 layers on the GPU, rest on the CPU
./davros --server --device cuda:0,cuda:1 [--gpu-layers 13,11] --model m.gguf   # layers over two GPUs
./davros --version  # version + detected SIMD backend (no model needed)
# Binary: `davros` (2026-11-08 fork rename; was `pz` in Project Zero, `adaptive_ai_engine` before).
./davros --model models/<m>.gguf --prompt "..." \
  --max-tokens 16 --temperature 0.0 --threads 4 [--simd auto] [--classifier auto]
```
CI: `.github/workflows/ci.yml` (release/test/debug/dist × gcc,clang × ubuntu-latest,ubuntu-22.04 +
macOS release/test), `.github/workflows/security_audit.yml` (cmake+ASan/UBSan + `tools/fuzz_config.py`),
and `.github/workflows/release.yml` (tag `v*` → portable `make dist` binary on a GitHub Release;
see `docs/RELEASING.md`).

## Domain terminology
- **Ternary / b1.58** — weights in {-1,0,+1}, packed 4/byte.
- **MoE** — mixture-of-experts; router picks top-k experts per token.
- **MLA** — multi-head latent attention (DeepSeek-V2), compressed KV.
- **Classifier** — the LM head; quantizable (bf16/int8/int4/auto-fast).
- **Backend** — selected SIMD kernel family (scalar/avx2/avx512f/vnni).
- **tok/s** — generation throughput, the primary perf metric.

## Major integration boundaries
- **GGUF metadata** drives config, tokenizer, and quant types — *not* hardcoded constants.
- **Runtime SIMD dispatch** (`src/math/simd_dispatch.c`, `cpu_features.c`) selects kernels.
- **HTTP API** (`src/api/`) exposes the engine; mirrors OpenAI chat schema. **Phase 21** shipped
  `POST /v1/chat/completions` (streaming + non-streaming SSE), `GET /v1/models`, `GET /health`.
  **Phase 22.1** hardened this into a real server: CORS, optional API-key auth, `/metrics`
  (Prometheus), `/docs`+`/openapi.json` and a cancel endpoint. Since the libxtc migration
  (P1/P2, 2026-11-09) the server is one `xtc_app` on an app thread: a supervised `listener` proc
  spawns one request fiber per connection (`--max-connections`, `--client-timeout` read
  deadline), and a supervised `engine` proc owns admission and cancellation. Model compute runs
  on one `device_worker` thread that reports back by `xtc_send`. Since P3 (2026-11-10) a crash
  of the engine or listener restarts it with HTTP up (running requests get a retryable 503,
  queued ones keep their place), a fault in one request proc ends only that connection,
  `GET /ready` reports engine state, and `--step-timeout` exits on a hung device job.
  Binds loopback-only by default.
  Tests: `tests/test_api_server.c`, `test_cors.c`/`test_auth.c`/`test_metrics.c`/`test_openapi.c`,
  `tests/test_engine.c` (queue/cancel/orphan; batched == sequential with a model),
  `tests/test_engine_restart.c` + `tests/e2e_engine_restart.sh` (restart, fault containment,
  hang watchdog) and `tests/e2e_server_io.sh` (idle connections, read timeout, connection cap,
  drain on SIGTERM).
- **Parallel serving** (Phase 23 stage 2b, 2026-10-22; on libxtc since P2): `--parallel N` runs
  plain chat requests through `src/engine/batch_core.c` — N slots (RunState + prefix cache each),
  one `transformer_forward_multi_ex()` pass per step across all of them on the device thread,
  each request driven by the same `transformer/gen_session` state machine `generate_ex()` uses.
  The engine's strict-FIFO unit queue (capacity N) admits requests; whole-engine requests (image,
  best-of, MCTS, cache reset) take all units and run as exclusive jobs on slot 0.
- **Generation settings** (Phase 22-UI, 2026-10-18): one `GenerationParams` value
  (`include/transformer/gen_params.h`) drives `generate_ex()` — sampler chain
  (`sampling/sampler_chain.h`: penalties, top-k, min-p, temperature, top-p), seed, JSON mode,
  Phase 33 watermark (`sampling/watermark.h`), chat history, system prompt, stop strings, and
  usage/finish-reason stats. CLI flags set the server defaults; `GET /v1/config` publishes
  defaults/ranges/features so the web UI hardcodes nothing; requests override any subset.
  `POST /v1/watermark/detect` scores text for the watermark.
- **Web chat UI** (Phase 22.2, `webui/`): a Vite+Svelte SPA served by the HTTP API at `GET /`
  (`GET /health` remains the separate JSON health check). Built bundle is embedded into the C
  binary as a committed generated TU (`src/api/webui_bundle_generated.c`) — default builds need
  no Node; `make webui-bundle` regenerates it when `webui/src` changes. Supports streaming chat,
  a Settings panel for every generation knob (built from `/v1/config`, per-viewer overrides in
  localStorage), new chat, watermark detection, per-reply token usage, stop/cancel, theme toggle, and image upload via the OpenAI
  "content parts" form (`src/api/data_url.c` decodes the base64 payload; the vision pipeline
  itself lives in `src/multimodal/vision_pipeline.c`, shared with the CLI's `--image`, active
  when the server is started with `--vision`/`--proj`).
- **Conversion tools** (`tools/convert_*`, `import_model.py`) bridge HuggingFace → engine formats.

## davros direction (2026-11-08, aim restated 2026-11-15)
Order of work and owner decisions: **`docs/ROADMAP.md`**. It draws on
`docs/research/llm-engines-survey.md` (competitor engines, gap list),
`docs/design/libxtc-architecture.md` (libxtc migration design, phases P0–P6),
`docs/research/models-and-accelerators.md` (model coverage, GPU/NPU backends),
`docs/research/portability-audit.md` (Linux/macOS/Windows/FreeBSD/Solnix),
`docs/research/vllm-nano-vllm-scope.md` (vLLM and nano-vllm scope) and
`docs/research/ds4-dwarfstar.md` (ds4: SSD expert streaming, disk KV checkpoints, multi-host
parallelism).

## Reference reports
`docs/REGRESSION_VERIFICATION_2026-06-07.md`, `BENCHMARK_REPORT.md`,
`docs/PERFORMANCE_CEILING_REPORT.md`, `GOLDEN_RULES.md`,
`docs/design/reports/sweep-2026-07-24.html` (full threads×SIMD×classifier sweep vs llama.cpp,
251-token measurements; documents why the INT4 classifier is slower than INT8/BF16 on small
dense models — see `decision-log.md`'s 2026-07-24 entry for the root cause).

## UNKNOWN / TODO
- Vision/multimodal subsystem is experimental; depth of support is UNVERIFIED.
- GitNexus knowledge graph index (`.gitnexus/`) is not built in CI.
