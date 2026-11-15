# davros roadmap

davros is a fork of Project Zero (v0.2.0+8) with five goals: the rename (done), libxtc as the
concurrency runtime, the serving features the fastest engines have, more model families plus
GPU/NPU backends, and Linux, macOS, Windows, FreeBSD and Solnix (illumos) as platforms.

The aim behind them (owner, 2026-11-10): a first-rank LLM engine that is useful on its own and
shows what libxtc can do. So the order below favours, after correctness, the work that
benchmarks fairly against vLLM and llama.cpp, and the features that use libxtc in ways users
can see: the server survives a crash of its scheduler, a slow client cannot hurt the others,
and the scheduler is tested under deterministic simulation.

This page sets the order of work. The detail is in five reports:

| Report | Covers |
|---|---|
| [docs/research/llm-engines-survey.md](research/llm-engines-survey.md) | vLLM, SGLang, LMDeploy, TensorRT-LLM, Ollama/llama.cpp: features, process model, KV management, scheduling; feature matrix; gap list (§8); ideas for libxtc (§9) |
| [docs/design/libxtc-architecture.md](design/libxtc-architecture.md) | davros's threads and locks today; which libxtc primitives apply; target supervision tree, messages, request lifecycle; build integration; phases P0–P6; open questions (§7) |
| [docs/research/models-and-accelerators.md](research/models-and-accelerators.md) | model support verified from code and against llama.cpp; building blocks per model family; GPU/NPU APIs and how their completions reach an event loop; backend vtable; roadmap (§5) |
| [docs/research/portability-audit.md](research/portability-audit.md) | every non-portable construct, per platform; libxtc coverage; SIMD matrix; build and CI plan; porting phases (§5) |
| [docs/research/vllm-nano-vllm-scope.md](research/vllm-nano-vllm-scope.md) (2026-11-10) | nano-vllm's minimal throughput core and davros against it; vLLM's full scope today (incl. its Rust frontend); Must/Should/Could/Won't tiering; where libxtc lets davros do more (§4); benchmarks (§5); plan delta (§6), folded in below |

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

Each stage keeps the definition of done (`docs/ai/engineering-rules.md`): `make
release/test/debug` green with gcc and clang, golden "Paris", no tok/s regression measured on a
quiet host.

### Stage 1 — Correctness before features (S–M each)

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
5. Reentrancy: forward-pass scratch buffers are `static`; make them per-RunState. Prerequisite
   for two devices or two engines in one process. (models §1.12)
6. (**done 2026-11-10**) Reject request fields davros knows but does not implement (`n` > 1, `logprobs`, `tools`,
   `response_format.type = json_schema`, `logit_bias`, unknown `stream_options` keys) with 400
   naming the field; unknown keys stay ignored. Today `json_schema` silently falls back to free
   text. (scope §6 1.6; S)
7. (**done 2026-11-10**) Deterministic seed: without a request `seed`, derive it from the
   request id instead of the clock, and report the seed used (`X-Davros-Seed`).
   Prerequisite for simulation testing. (scope §6 1.7; S)

Status 2026-11-10: items 1-4, 6, 7 merged. Item 3 merged (render limits `aeaf20a`, Jinja2 behaviour and the
corpus test next to it). Item 5 not started.

### Stage 2 — libxtc in the server (design P0–P3)

1. P0 (**done 2026-11-09**): libxtc as a submodule pinned to `v2.1.2`, built per variant;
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
   rows per step, rejections, engine mailbox depth. (scope 2.7; S) Open: prefill time,
   preemptions (needs Stage 3.3c), and the check that `vllm bench serve` percentiles match
   the histograms within one bucket on a quiet host.
5. (**done 2026-11-10**: `make check-dst`, `make check-dst-bugs`, ctest `dst_engine` with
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
   next to the fault guard; a SIGSEGV outside a proc still dies without one, report 02).
   Open: names for request procs (`/tmp/libxtc-reports/03`), `--trace-requests` (U3–U5).

### Stage 3 — Serving features (survey §8, scope §6)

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
   Needs Stage 1.5. (L)
2. Batched GEMM kernels for every weight format and for prefill. (L)
3. a. Paged KV pool: fixed-size blocks, per-sequence block table, on-demand growth, attention
   kernels reading through the table (dense, GQA, MLA, int8/int4 KV). Greedy text identical to
   contiguous KV. (L)
   b. Prefix cache over full blocks: chained hash (parent, tokens, LoRA id, salt), freed blocks
   kept in LRU order and revived on a hit; replaces `PrefixCache` and the F32-only
   `PromptStore`. (M)
   c. Preemption by recompute when no block is free; the simulation invariant "every admitted
   job finishes" holds with a pool sized for 3 of 8 jobs. (S)
4. API: `n`, `tools`/`tool_choice` with parsers per family, `response_format.json_schema`,
   `stop_token_ids`, `min_tokens`, `logit_bias`, `/v1/embeddings`, `priority`. (M each)
5. Grammar engine: JSON schema, regex, choice, GBNF to token masks with a per-state cache
   (XGrammar method), compiled on the blocking pool before admission. (M)
6. Token-budget scheduler: `--max-batched-tokens`, `--max-seqs`, `--admission
   reserve|estimate` (reserve stays the default), token-based 503 with `Retry-After`. (M)
7. n-gram/suffix speculative decoding in the server, then a draft model. (M)
8. Multi-LoRA per request, adapter id in the block hash. (M)
9. NUMA: `--engines N`, one engine proc + device thread + pool per node, a router proc by
   prefix hash; each engine restarts on its own. (M)
10. Reasoning-content parsing for thinking models. (S)
11. Degrade gracefully when a core is shared. Measured on werk 2026-11-10 (SmolLM2-135M
    Q8_0, 8 threads pinned to 8 cores): one busy loop on one of the 8 cores drops davros from
    147 to 7 tok/s and llama.cpp from 297 to 3 tok/s, because every step waits at a barrier
    for the thread that lost its core. Bounded spinning then parking, and work split into
    more chunks than threads (or stolen), should keep most of the throughput. A visible edge
    over llama.cpp on shared machines and VMs. Done when the same test keeps >= 70% of quiet
    throughput. (M)

First ten, in order (scope §6): Stage 1.6; Stage 3.0; Stage 2.4 metrics; Stage 3.0b
baseline; P3 (done); Stage 1.7 + Stage 2.5 simulation; 3.3a; 3.3b + 3.3c; 3.1 (in parallel
with 3.3, different files); 3.5 then 3.4.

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

Vulkan, first cut (2026-11-11, `--device vulkan`): dense attention models with F32/F16/Q8_0
weights, the whole forward pass on the device behind the batch core, one KV region per slot;
cooperative-matrix matmul where the device has it. Serving on an A10G (2026-11-12):
[docs/reports/serve-gpu-a10g-2026-11-12.md](reports/serve-gpu-a10g-2026-11-12.md) — SmolLM2-1.7B
Q8_0 output tok/s 124 / 237 / 341 at concurrency 1 / 4 / 16 (llama.cpp Vulkan 157 / 310 / 365),
Qwen2.5-7B Q8_0 38 / 79 / 133 (llama.cpp 52 / 126 / 136); davros completed every request,
llama.cpp dropped up to 6 of 64. Q8_0 decode of up to 16 rows on integer dot products
(2026-11-12; RTX 3070 Ti serving c4 197 -> 343 tok/s). Against the CUDA engines on an L4
(2026-11-15, [docs/reports/serve-l4-2026-11-15.md](reports/serve-l4-2026-11-15.md)): davros
Q8_0 90 / 209 / 300 tok/s at c1 / c4 / c16, vLLM, SGLang and TensorRT-LLM (BF16) 67 / 229 /
595-607. Next, in order of measured gap: batched decode (TPOT 9.8 -> 44.8 ms from 1 to 16 rows,
theirs 14.6 -> 23.5: the Q8_0 matvec's time grows with the rows, attention per (row, head));
matvec bandwidth at one row (68% of the A10G's peak on 7B, llama.cpp 79%); prefill matmul (half llama.cpp's on 7B: integer-dot Q8_0, larger tiles; TTFT 172 ms vs 44 on the L4);
TTFT under load (the 3.6 step budget); attention that splits long contexts; F16 KV on the
device; fused norm + matvec; overlap the next step's host work (sampling) with the GPU now that
the step's fence goes through a libxtc proc (`xtc_accel_wait_fence`, 2026-11-12); paged KV
shared with 3.3; Q4_K/Q6_K weights;
QK-norms, YaRN, MoE. Attention with one workgroup per KV head (`--gpu-attention gqa`, K/V read
once per GQA group) with split-K over the context (2026-11-12): 3x faster than the default
kernel at one sequence and 2048 tokens on the RTX 3070 Ti, equal at 16 sequences; make it the
default once measured on a G = 7 model (Qwen2.5-7B) and in serving. Hosts: floki (RTX 3070
Ti, Iris Xe), arnold (GTX 1050 Ti on NVK, UHD 630), EC2 g5 (A10G; g6/g6e had no capacity in
us-east-2 on 2026-11-12). Later (Could): `--isolate-engine`, the device
worker in a child process, so a driver crash fails only one step (needs libxtc U2).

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

Written up for the libxtc team on 2026-11-11 (`/tmp/libxtc-reports/`, each with evidence and,
for defects, a reproducer): 01 a contained fault leaks an `XTC_RES_FDS` unit; 02 fault guard
and crash handler overwrite each other, the guard replaces the signal stack (U9); 03 proc
names dropped, no labels, no critical-section depth, no application tail events, no trace
identity for foreign threads (U3-U5); 04 `xtc_metrics_dump_prometheus` is not valid
Prometheus, `xtc_hist` has no sum or buckets; 05 child spec lacks watermark and class (U1),
no root-supervisor accessor; 06 simulation API not installed, `__xtc_sim_rng`, no foreign-
thread completion seam (U7); 07 `xtc_proc_wait_fd` cannot ignore mail; 08 no wait-for-name,
no blocking send from threads, no mailbox-room notification; 09 `xtc_log` reads unwritten
slots; 10 no `xtc_demonitor`; 11 the PSI memory-pressure listener cannot start without root.
An index is in `/tmp/libxtc-reports/README.md`.

libxtc facilities planned for later stages (catalogue in
`/scratch/davros/libxtc-review/catalog.md`): `xtc_rcu` for model and LoRA hot-swap (readers
on the device and pool threads), `xtc_slab` `SHARED_MEMORY` and `xtc_osproc_isolated_spawn`
for `--isolate-engine`, `xtc_slab_pressure_listen` to shrink the prompt store under memory
pressure, `xtc_reg` names for `--engines N` (needs report 08), `xtc_accel_wait_fence` for the
Vulkan device worker, `xtc_tls` for HTTPS when TLS is in scope, `xtc_prob` Bloom filter for
"admit on second hit" in the block prefix cache.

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
