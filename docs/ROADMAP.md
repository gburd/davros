# davros roadmap

davros is a fork of Project Zero (v0.2.0+8) with five goals: the rename (done), libxtc as the
concurrency runtime, the serving features the fastest engines have, more model families plus
GPU/NPU backends, and Linux, macOS, Windows, FreeBSD and Solnix (illumos) as platforms.

This page sets the order of work. The detail is in four reports, all from 2026-11-08:

| Report | Covers |
|---|---|
| [docs/research/llm-engines-survey.md](research/llm-engines-survey.md) | vLLM, SGLang, LMDeploy, TensorRT-LLM, Ollama/llama.cpp: features, process model, KV management, scheduling; feature matrix; gap list (§8); ideas for libxtc (§9) |
| [docs/design/libxtc-architecture.md](design/libxtc-architecture.md) | davros's threads and locks today; which libxtc primitives apply; target supervision tree, messages, request lifecycle; build integration; phases P0–P6; open questions (§7) |
| [docs/research/models-and-accelerators.md](research/models-and-accelerators.md) | model support verified from code and against llama.cpp; building blocks per model family; GPU/NPU APIs and how their completions reach an event loop; backend vtable; roadmap (§5) |
| [docs/research/portability-audit.md](research/portability-audit.md) | every non-portable construct, per platform; libxtc coverage; SIMD matrix; build and CI plan; porting phases (§5) |

## Done on this branch

| Commit | Change |
|---|---|
| `7f5de79` | Rename to davros (binary, `DAVROS_*` env, paths, metrics, docs, Codeberg update/install source) |
| `18e05b8` | ARM dotprod tier ignored `--simd scalar`; AVX/AVX-512 used without checking that the OS enabled them (XGETBV) |
| `b088753` | Security: one request with a deeply nested `chat_template` crashed the server (stack overflow) |
| `310bd71` | Non-async-signal-safe calls in the forked agent-command child; racy lazy init of the LUT tables |

## Order of work

Each stage keeps the definition of done (`docs/ai/engineering-rules.md`): `make
release/test/debug` green with gcc and clang, golden "Paris", no tok/s regression measured on a
quiet host.

### Stage 1 — Correctness before features (S–M each)

Wrong output without an error comes first; it also gives every later backend a trustworthy CPU
reference.

1. Loader checks: refuse unknown architectures and tensors, check shapes, honour `key_length`
   (head size ≠ dim/heads), detect Q2_0 group-64 vs group-128 from tensor sizes instead of
   assuming PrismML's layout, fix the MoE dequant fallback that reads IQ bytes as floats, use
   the Q8_0/Q5 integer kernels in the generic loader. (models §5 step 0a)
2. Tokenizers: SentencePiece and WordPiece paths, unknown pre-tokenizer names; llama.cpp's vocab
   tests as unit tests. Llama-2/Mistral/Gemma/Phi-3/BERT match llama.cpp on 1 of 46 strings
   today. (models §1.6, step 0b)
3. Jinja: davros renders 46 of llama.cpp's 75 reference templates correctly (gpt-oss, Gemma 4
   and Kimi-K2 fail); use the corpus as tests. (models §1.7, step 0c)
4. Portability Phase 0 leftovers: GGUF magic/fields read as little-endian with a clear refusal on
   big-endian hosts, IQ byte aliasing, MinGW thread-local, aligned alloc in the LUT kernel,
   `__builtin_*` cleanup. (portability §5 Phase 0)
5. Reentrancy: forward-pass scratch buffers are `static`; make them per-RunState. Prerequisite
   for two devices or two engines in one process. (models §1.12)

### Stage 2 — libxtc in the server (design P0–P3)

1. P0 (**done 2026-11-09**): libxtc as a submodule pinned to `v2.1.2`, built per variant;
   `xtc_app` skeleton; no behaviour change.
2. P1+P2 (one release, **done 2026-11-09**): HTTP on fibers with read deadlines and a
   connection cap; one supervised `engine` proc that replaces `generation_mutex`, `GenQueue`,
   `CancelState` and the scheduler lock; the SIMD pool stays a pinned spin pool driven by a
   device thread.
3. P3: supervision with defined restart semantics (fail in-flight jobs with a retryable status,
   reset prefix caches, keep HTTP and the queue alive). No surveyed engine restarts its core;
   davros would.

### Stage 3 — Serving features (survey §8)

In this order, because each one unblocks fair benchmarks against llama.cpp and vLLM's CPU path:

1. Batched forward for MoE, MLA, Qwen3, Qwen3.5 and Mamba (they run one request at a time).
2. Batched GEMM kernels for every weight format and for prefill.
3. A shared paged KV pool with refcounted prefix blocks and LRU eviction.
4. `/v1/completions`, `logprobs`, `n`, `stream_options.include_usage`, tools, `json_schema`,
   `/v1/embeddings`.
5. Token-budget scheduler with admit-on-estimate and preempt-by-recompute (default stays
   reserve-up-front).
6. P1 items: tokenization off the step loop, precomputed grammar masks, n-gram speculative
   decoding in the server, multi-LoRA, NUMA-aware engines, priorities, TTFT/ITL histograms.

### Stage 4 — Platforms (portability §5)

Linux musl and aarch64 and macOS first (CI jobs, ARM per-file dotprod flags, one topology
module replacing the five `/proc/cpuinfo` parsers), then FreeBSD and Solnix x86-64 (feature
macros, `gmake`, `-lsocket -lnsl`), then Windows (thread pool, sockets, process spawn; needs
libxtc to export its thread/mutex/condvar API or a small davros wrapper). Solnix sparcv9 waits on
the big-endian decision.

### Stage 5 — Models and backends (models §5)

CPU-first model families (Llama 3.x, Mixtral, Gemma 2/3, Phi-3/4, GPT-OSS, OLMo2, Granite,
Command-R, embedding models), then the backend vtable (unit of work: a layer range for a batch of
rows), then Vulkan, Metal, DeepSeek-V3/R1, CUDA/HIP, Intel NPU via OpenVINO (experimental, on
floki), safetensors loading, vision rewritten.

## Points where the reports changed the brief

- **`xtc_batch` is not used for the scheduler.** A batch group cannot be created after its loop
  has run (`libxtc src/ptc/batch.c`, `xtc_batch_create` returns `XTC_E_AGAIN` once
  `sched.phase != 0`), so a supervised engine could not recreate its group after a restart; and
  its strict-FIFO, fixed-charge admission cannot express prefix-match slot choice or per-step
  KV growth. davros keeps its own scheduler inside a supervised proc. Revisit if libxtc lifts
  the restriction (design §7 q9).
- **No isolates (`xtc_tnt`).** `GenSession` is already the per-request state machine.
- **libxtc in `--server` only** at first; CLI, REPL and `--rpc-worker` keep their thread model.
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

Still open:

1. Backends as `dlopen` modules so the main binary stays MIT-only? (models §4.6)
2. Fixes still open from the design review (design §7 q14): wall-clock queue deadlines, no
   socket timeouts in tensor RPC, no HTTP read deadline, racy `ApiContext.running`, a thread
   join on the request path in the update checker. Fold into Stage 2 or ship separately?
3. CI: the workflows are GitHub Actions under `.github/workflows/`; Codeberg runs Forgejo
   Actions, which needs a runner and possibly workflow changes.
