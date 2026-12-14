# LLM serving engines: mechanisms, features, and what davros needs

Refreshed 2026-12-10 (row 1-25): §6.1 and §6.2 hold a feature matrix of thirteen engines at
their latest tags against davros at master `40bd0928`, and §11 holds each engine's inventory
with a citation for every cell. The refresh adds ik_llama.cpp, KTransformers, mistral.rs,
ExLlamaV3 and MLX-LM. Nothing here is measured; row 1-23 measures after v1.

Row 1-48 (2026-12-14) added Strata and Basalt (§11.14-§11.16), two engines that run a big
mixture-of-experts model on one consumer GPU with the experts that do not fit in RAM; their
measurement against davros on thor is `docs/reports/rivals-thor-2026-12-14.md`.

First survey 2026-11-08 (§1-§5, §7-§10, unchanged): vLLM, SGLang, LMDeploy (TurboMind and
PyTorch engines), TensorRT-LLM (PyTorch executor, C++ batch manager, Triton backend), Ollama and
the llama.cpp server it wraps; a prioritized gap list, and a short list of
concurrency/scheduling mechanisms to carry into the libxtc rewrite. Its davros sections describe
davros as it stood on 2026-11-08.

## 0. Sources and citation format

Sections 1 to 10 were read from source at these commits (shallow clones in
`/scratch/davros/refs/<name>`), unless a URL is given.

| Tag | Repository | Commit | Notes |
|---|---|---|---|
| `vllm` | github.com/vllm-project/vllm | `83630ab85eb2` (2026-11-08) | V1 engine |
| `sgl` | github.com/sgl-project/sglang | `4003bf1077de` (2026-11-08) | |
| `lmd` | github.com/InternLM/lmdeploy | `a0102d47967d` (2026-11-06) | version 0.18.0 |
| `trt` | github.com/NVIDIA/TensorRT-LLM | `b433473ba0d0` (2026-11-08) | version 1.4.0rc4 |
| `oll` | github.com/ollama/ollama | `d63b702609c4` (2026-11-07) | pins llama.cpp `b12177` |
| `lcpp` | github.com/ggml-org/llama.cpp | `7d7f0287530b` (2026-11-08) | Ollama pins tag `b12177` = `6c01da6278ab` (2026-11-06); the server code read here is ~2 days newer than what Ollama builds (differences UNVERIFIED) |
| `dv` | davros, worktree `/scratch/davros/rename-wt` | `b088753c576f` | branch `rename-davros` |
| `xtc` | libxtc `/home/gburd/ws/libxtc` | `89462402fca2` | |
| `xtcx` | libxtc-examples | `dbe79132bbec` | |

The 2026-12-10 refresh read each engine at its latest tag on that day (`git ls-remote`), from
shallow clones in `/scratch/davros/w9-agent/refs/<name>`. Where a project has no release tag,
the default branch's head was read.

| Tag | Repository | Tag read | Commit (date) | Notes |
|---|---|---|---|---|
| `vllm@0.35` | github.com/vllm-project/vllm | v0.35.0 | `4cc0dd4cb95e` (2026-12-07) | |
| `sgl@1.0` | github.com/sgl-project/sglang | v1.0.0 | `168f85bd` (2026-11-30) | |
| `trt@1.4rc6` | github.com/NVIDIA/TensorRT-LLM | v1.4.0rc6 | `1921d69f` (2026-12-07) | newest tag; the newest stable tag is v1.3.0 |
| `lmd@0.18` | github.com/InternLM/lmdeploy | v0.18.0 | `110965c` (2026-09-28) | the first survey read a later main commit with the same version string |
| `oll@0.40.21` | github.com/ollama/ollama | v0.40.21 | `e0e7301` (2026-12-03) | pins llama.cpp `b12973` = `59b7165` (2026-12-03) in `LLAMA_CPP_VERSION`; v0.40.22-rc1 is newer |
| `lcpp@1.1.1` | github.com/ggml-org/llama.cpp | v1.1.1 | `1579b0254527` (2026-12-04) | build tags continue past it (`b13151`, 2026-12-09) |
| `nano` | github.com/GeeeekExplorer/nano-vllm | no tags; HEAD | `bb823b3e0698` (2026-04-26) | version 0.2.0 in pyproject.toml |
| `ds4` | github.com/antirez/ds4 | no tags; HEAD | `68112aaa8e8e` (2026-12-09) | |
| `ik` | github.com/ikawrakow/ik_llama.cpp | no release tags (only `t0002`); HEAD | `8863ed2df2b5` (2026-12-10) | |
| `kt@0.7.2` | github.com/kvcache-ai/ktransformers | v0.7.2 | `a02efe36b580` (2026-10-12) | `version.py` at the tag still says 0.7.0.post4 |
| `mrs@0.9.5` | github.com/EricLBuehler/mistral.rs | v0.9.5 | `465191d0b0a7` (2026-10-19) | docs under `docs/src/content/docs/` (cited as `docs/...`) |
| `exl3@1.7.2` | github.com/turboderp-org/exllamav3 | v1.7.2 | `896a4f1213ce` (2026-12-09) | |
| `mlx@0.32.2` | github.com/ml-explore/mlx-lm | v0.32.2 | `93e6d4a6447b` (2026-10-16) | |
| `dv@40bd0928` | davros master | | `40bd09289` (2026-12-10) | the davros column cites `docs/ROADMAP.md` lines at this commit |

Row 1-48 (2026-12-14) added two engines built around one niche, a big mixture-of-experts model on
one consumer GPU, read the same way (shallow clones in `/scratch/davros/w9-rivals/refs/<name>`):

| Tag | Repository | Tag read | Commit (date) | Notes |
|---|---|---|---|---|
| `strata@0.2.31` | github.com/Niko1221/Strata | v0.2.31 | `53f58154dc32` (2026-12-13) | app and server 0.2.31, engine `strata` 0.1.80 (`engine/CMakeLists.txt`) |
| `basalt@0.7.3` | github.com/jesdga95/basalt | v0.7.3 | `fc721dec25ad` (2026-12-10) | |
| `dv@f3175a44` | davros master | | `f3175a449` (2026-12-14) | the davros cells of §11.14-§11.15 cite `docs/ROADMAP.md` at this commit |

Citations are written `tag:path:line` (line numbers at the commits above). Papers:

- PagedAttention / vLLM, SOSP 2023 — https://arxiv.org/abs/2309.06180
- SGLang / RadixAttention — https://arxiv.org/abs/2312.07104
- Sarathi (chunked prefill + piggybacked decode) — https://arxiv.org/abs/2308.16369 ;
  Sarathi-Serve (stall-free schedules) — https://arxiv.org/abs/2403.02310
- DistServe, OSDI 2024 — https://arxiv.org/abs/2401.09670 ; Splitwise — https://arxiv.org/abs/2311.18677 ;
  Mooncake — https://arxiv.org/abs/2407.00079
- NanoFlow (intra-device overlap; cited by TRT and SGLang overlap schedulers) — https://arxiv.org/abs/2408.12757
- vAttention (virtual-memory KV without paging) — https://arxiv.org/abs/2405.04437
- S-LoRA — https://arxiv.org/abs/2311.03285 ; XGrammar — https://arxiv.org/abs/2411.15100
- Speculative decoding (Leviathan et al.) — https://arxiv.org/abs/2211.17192 ; EAGLE — https://arxiv.org/abs/2401.15077 ;
  EAGLE-3 — https://arxiv.org/abs/2503.01840 ; Medusa — https://arxiv.org/abs/2401.10774
- LMDeploy/TurboMind, EuroSys 2027 — https://arxiv.org/abs/2508.15601
- Blog posts used: vLLM V1 alpha — https://blog.vllm.ai/2025/01/27/v1-alpha-release.html ;
  SGLang v0.4 zero-overhead scheduler — https://lmsys.org/blog/2024-12-04-sglang-v0-4/

Anything not read in source or a primary doc is marked **UNVERIFIED**.

---

## 1. vLLM (V1 engine)

### 1.1 Feature inventory

- **API**: `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/responses`,
  `/v1/messages` (Anthropic), `/v1/rerank`, `/v1/score`, `/v1/models`, LoRA load/unload, plus
  admin routes (`/sleep`, `/wake_up`, `/reset_prefix_cache`, `/v1/fault_tolerance/*`)
  (grep of `vllm/entrypoints/**`). Chat request carries `logprobs`/`top_logprobs`
  (`vllm:vllm/entrypoints/openai/chat_completion/protocol.py:244`). 64 tool-call parsers
  (`vllm/tool_parsers/`), 44 reasoning parsers (`vllm/reasoning/`).
- **Structured output**: backends `auto`, `xgrammar`, `guidance`, `outlines`,
  `lm-format-enforcer` (deprecated) (`vllm:vllm/config/structured_outputs.py:22`).
- **Quantization**: AWQ, GPTQ, bitsandbytes, FP8, INT8 W8A8, INT4 W4A16, W4A8, ModelOpt, Quark,
  TorchAO, MXFP4, online quant (`vllm:docs/features/quantization/README.md`). GGUF moved to an
  out-of-tree plugin and is described as "highly experimental and under-optimized"
  (`vllm:docs/features/quantization/gguf.md`). CPU supports AWQ, GPTQ, compressed-tensors INT8
  W8A8 only (`vllm:docs/getting_started/installation/cpu.md:315`). No BitNet/ternary model or
  kernel found (grep).
- **Quantized KV**: `cache_dtype` includes fp8 (e4m3/e5m2), fp8_inc, int8/int4/fp8
  per-token-head, nvfp4, several "turboquant"/"octave" formats (`vllm:vllm/config/cache.py:44`).
- **LoRA**: multi-LoRA per batch, `max_loras` default 1, `max_lora_rank` 16, `max_cpu_loras`
  (`vllm:vllm/config/lora.py:33`); Punica-style shrink/expand Triton kernels
  (`vllm/lora/ops/triton_ops/lora_shrink_op.py`, `lora_expand_op.py`).
- **Speculative decoding**: `ngram`, `draft_model`, `suffix`, `eagle`, `eagle3`, `mtp`,
  `dflash`, `dspark`, `ngram_gpu`; rejection methods `standard|synthetic|block|fly`
  (`vllm:vllm/config/speculative.py:84-98`). Medusa: no match in the tree (removed or never in V1;
  UNVERIFIED which).
- **Prefix caching**: on by default, hash-based (`enable_prefix_caching = True`,
  `prefix_caching_hash_algo = "sha256"`, `vllm:vllm/config/cache.py:260-262`).
- **Parallelism**: TP, PP, DP, EP, prefill/decode context parallel
  (`vllm:vllm/config/parallel.py:148-427`).
- **Disaggregated prefill**: KV connectors (NIXL, Mooncake, LMCache, Offloading, FlexKV, …),
  documented as experimental, "DOES NOT improve throughput"
  (`vllm:docs/features/disagg_prefill.md`).
- **KV offload**: `OffloadingConnector` to pinned host memory plus secondary tiers (filesystem,
  object, p2p), DMA async to compute (`vllm:docs/features/kv_offloading_usage.md`), host-tier
  policies `lru`, `arc` (`vllm/v1/kv_offload/cpu/policies/`).
- **Hardware**: CUDA, ROCm, Intel XPU, CPU (x86, ARM, Apple, s390x), TPU via the
  `tpu_inference` plugin (`vllm:vllm/platforms/tpu.py`), Apple GPU via `vllm-metal`, others via
  hardware plugins (`vllm:docs/getting_started/installation/README.md`).

### 1.2 Process and concurrency architecture

Process roles (`vllm:docs/design/arch_overview.md:67-110`): A API-server processes (default =
DP size), one **EngineCore** process per DP rank (scheduler + KV manager), one GPU worker process
per GPU (TP×PP), plus a DP coordinator process if DP > 1. `vllm serve -tp=4` = 6 processes.

- **API server ↔ EngineCore**: ZeroMQ. Client binds `ROUTER` (inputs) and `PULL` (outputs)
  (`vllm:vllm/v1/engine/core_client.py:686-715`); engine side uses `DEALER`/`PUSH`
  (`vllm:vllm/v1/engine/core.py:2179,2289`). Messages are msgpack (msgspec).
- **Inside EngineCore**: two I/O threads (`process_input_sockets`, `process_output_sockets`,
  `core.py:1423,1435`) bridge sockets to `queue.Queue`s; the main thread runs `run_busy_loop`
  (`core.py:1794`): drain input queue (block only when idle) → `step()` → push outputs.
- **step()** (`core.py:713`): `scheduler.schedule()` → `executor.execute_model(...,
  non_block=True)` → compute the grammar bitmask on CPU *while the forward runs* → wait →
  `sample_tokens(grammar_output)` → process aborts that arrived during execution →
  `update_from_output()`.
- **Async scheduling** (`step_with_batch_queue`, `core.py:758`): a deque of in-flight
  `(future, scheduler_output)`; size `max_concurrent_batches = pp_size + 1` when async
  scheduling is on (`vllm:vllm/config/vllm.py:559`). It schedules step N+1 before N's output
  is back; `AsyncScheduler` advances `num_output_placeholders` so the scheduler can plan with
  tokens it has not seen (`vllm:vllm/v1/core/sched/async_scheduler.py`). If a request needs a
  grammar mask that depends on the previous step, sampling is deferred until that step is
  processed. Async scheduling defaults on unless incompatible (`vllm.py:1606-1633`) and is
  **forced off on the CPU platform** ("not required on CPU", `vllm:vllm/platforms/cpu.py:346`).
- **Model Runner V2** design (`vllm:docs/design/model_runner_v2.md`): persistent per-request
  state rows with per-step gather, "async-first" (no CPU sync points in the step), staged
  diff-writes for block tables, GPU Gumbel-max sampling without materialized softmax.
- **Workers**: `MultiprocExecutor` broadcasts each `SchedulerOutput` through a shared-memory
  ring `MessageQueue` (`vllm:vllm/v1/executor/multiproc_executor.py:202`,
  `vllm/distributed/device_communicators/shm_broadcast.py:498`); workers spin in
  `worker_busy_loop` dequeuing RPCs (`multiproc_executor.py:1188`). Single GPU uses the
  in-process `uni` executor (`vllm:vllm/config/parallel.py:1192`).
- **Detokenization/streaming**: in the API server. `AsyncLLM.output_handler` pulls
  `EngineCoreOutputs`, runs `OutputProcessor.process_outputs` (incremental detokenizer, stop
  strings) in slices of `VLLM_V1_OUTPUT_PROC_CHUNK_SIZE` = 128 with `await asyncio.sleep(0)`
  between slices, and sends aborts back for stop-string finishes
  (`vllm:vllm/v1/engine/async_llm.py:890-960`, `vllm/envs.py:176`). `stream_interval` batches
  N tokens per streamed chunk (`vllm/config/scheduler.py:251`).
- **Cancellation**: a client disconnect cancels the `generate()` coroutine; the
  `CancelledError/GeneratorExit` handler calls `abort()` which goes to the engine over ZMQ
  (`async_llm.py:819-825`); the engine applies aborts after the current step
  (`core.py:873`).
- **Back-pressure**: by default the request queue is unbounded. `max_num_queued_reqs` and
  `max_num_queued_tokens` (TTFT QoS: reject when prefill backlog > target_TTFT × prefill
  throughput) are enforced in the API server with HTTP 503 (`vllm:vllm/config/scheduler.py:104-145`),
  counted across API-server processes through per-process cache-line-sized counter slots
  (`vllm:vllm/v1/engine/admission_control.py`).
- **Failure detection, no restart**: a `MultiprocWorkerMonitor` thread waits on worker process
  sentinels; on a death it shuts the executor down and injects `EXECUTOR_FAILED` into the
  engine's input queue, which raises and sends `ENGINE_CORE_DEAD` to the client
  (`multiproc_executor.py:388-422`, `core.py:1984,2076`). Workers get a death pipe so they exit
  when the parent dies (`multiproc_executor.py:861-897,969`). The client has an
  `MPClientEngineMonitor` thread; afterwards calls raise `EngineDeadError` → HTTP 503, and the
  API server exits unless `VLLM_KEEP_ALIVE_ON_ENGINE_DEATH`
  (`vllm:vllm/entrypoints/launchers/launcher.py:326`). The DP supervisor launcher shuts all
  children down when one dies or fails `/health` — it does not restart them
  (`vllm:vllm/entrypoints/launchers/dp_supervisor.py:468`). Optional fault tolerance
  (`enable_fault_tolerance`, default False) lets an external orchestrator send `retry` or
  `scale_down` (DP only) instructions within `engine_recovery_timeout_sec` = 120
  (`vllm:vllm/v1/fault_tolerance/`, `vllm/config/fault_tolerance.py`). A stack-dump watchdog
  (timeout 300 s, enabled only when `dump_dir` is set) logs but does not kill
  (`vllm:vllm/config/watchdog_config.py`, `vllm/utils/watch_dog.py`). Per-RPC model execution
  timeout `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS` = 300 (`vllm/envs.py:261`).

### 1.3 Resource management

- **Paged KV** (PagedAttention paper): `BlockPool` of `KVCacheBlock{block_id, ref_cnt,
  block_hash, prev/next_free}` (`vllm:vllm/v1/core/kv_cache_utils.py:166`).
  Free list `FreeKVCacheBlockQueue` is an intrusive doubly linked list ordered LRU-first, with
  O(1) removal from the middle so a freed-but-cached block can be revived on a prefix hit
  (`kv_cache_utils.py:254`). Freed request blocks are appended in reverse so the tail of a
  chain is evicted first.
- **Prefix cache**: block hash = hash(parent hash, block tokens, extra keys: LoRA id, MM hash,
  cache salt); only full blocks are cached; hash map `BlockHashToBlockMap`
  (`vllm:docs/design/prefix_caching.md`, `vllm/v1/core/block_pool.py:38`). V1 made it near
  zero-overhead at 0 % hit rate so it is on by default (V1 blog).
- **Block size** default 64 tokens (`cache.py:185`); CPU MLA forces 16
  (`vllm/platforms/cpu.py:297`). `gpu_memory_utilization` default 0.92 (`cache.py:186`). CPU KV
  size via `VLLM_CPU_KVCACHE_SPACE` (GiB) or `--kv-cache-memory-bytes`.
- **Budgets** (`vllm:vllm/config/scheduler.py`, defaults resolved in
  `vllm/engine/arg_utils.py:3005-3075`): `max_num_batched_tokens`/`max_num_seqs` for the
  OpenAI server = 8192/1024 on ≥70 GiB non-A100 GPUs, 16384/1024 on ≥160 GiB, 2048/256
  otherwise, and on CPU 2048×world_size / 128×world_size. Also `max_num_active_seqs`,
  `scheduler_reserve_full_isl = True` (admit only if the whole prompt fits), `watermark`
  (fraction of blocks kept free on admission), `long_prefill_token_threshold`.
- **Preemption is recompute only**: free the victim's blocks, reset
  `num_computed_tokens = 0`, push to the front of waiting (`scheduler.py:1853-1897`); prefix
  caching or a KV connector restores part of the work (`arch_overview.md:156`). Victim: FCFS
  → `running[-1]` (last admitted); priority → max `(priority, arrival_time)`
  (`scheduler.py:947-986`).
- **Multi-tenant**: `cache_salt` isolates prefix-cache entries per tenant (prefix_caching.md);
  no per-tenant fairness found (UNVERIFIED).

### 1.4 Scheduling

- One token-budget loop with no prefill/decode phases: each request has
  `num_computed_tokens` and `num_tokens_with_spec`; the scheduler assigns tokens to close the gap
  (`scheduler.py:716-727`). This covers chunked prefill, prefix hits, spec tokens. RUNNING
  requests are scheduled first (`scheduler.py:809`), then WAITING
  (`scheduler.py:1064`); chunked prefill is on by default (`scheduler.py:146`). This is the
  Sarathi-Serve stall-free schedule: decodes are never paused for a prompt.
- Not strict FCFS: a request that cannot get tokens is skipped with `continue` so later ones can
  run (`scheduler.py:921`).
- Policies `fcfs` (default) and `priority` (`scheduler.py:171`, `request_queue.py:75,131`).
- Cache-aware admission: within the first `cache_aware_admission_window` waiting requests,
  admit cached-prefix requests first, only when KV usage > 0.5 (default window 0 = off)
  (`scheduler.py:223-245`). `prefill_schedule_interval` admits prefill every N steps.
- Spec decode: drafts become `spec_token_ids`; lookahead slots are reserved in
  `allocate_slots(num_lookahead_tokens)` (`scheduler.py:933`); rejected tokens are subtracted
  from `num_computed_tokens` in `update_from_output` (`scheduler.py:2392-2410`).
- Structured output: requests wait in `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR` while the grammar
  compiles on a `ThreadPoolExecutor` (≤ cpu/2 workers); bitmask filling uses another pool
  (`vllm:vllm/v1/structured_output/__init__.py:87-97`, `vllm/v1/request.py:426`).

### 1.5 Techniques worth copying into a C engine

- CUDA graphs: `FULL_AND_PIECEWISE` default — full graph for uniform decode batches, piecewise
  for mixed (`vllm:docs/design/cuda_graphs.md:46`). CPU analogue: precomputed per-batch-size
  dispatch plans.
- Persistent batch rows + incremental diffs instead of rebuilding inputs (MRV2 §1, §4).
- CPU attention kernels by ISA (AMX, AVX-512, NEON, VSX, RVV) and fused MoE for CPU
  (`vllm:csrc/cpu/cpu_attn_*.hpp`, `cpu_fused_moe.cpp`); OpenMP threads bound per NUMA node,
  TP = number of NUMA nodes recommended (`cpu.md:152,292`).
- Sampling on device (Gumbel-max, top-k logprobs) (MRV2 §6).

---

## 2. SGLang

### 2.1 Feature inventory

- **API**: OpenAI chat/completions/embeddings/responses/rerank/score, Anthropic `/v1/messages`,
  Ollama-compatible `/api/chat`, `/api/generate`, native `/generate`, sessions, LoRA load
  (`sgl:python/sglang/srt/entrypoints/http_server.py`). `n`, `logprobs`, `top_logprobs`
  (`sgl:.../entrypoints/openai/protocol.py:408-410`). 51 function-call parsers
  (`srt/function_call/`).
- **Structured output**: `xgrammar` (default), `outlines`, `llguidance`
  (`sgl:docs/docs/advanced_features/server_arguments.mdx`, `arg_groups/serving_hook.py:237`);
  JSON schema, regex, EBNF.
- **Quantization**: awq, fp8, mxfp8, gptq (+marlin), bitsandbytes, **gguf**, modelopt fp8/fp4,
  w8a8 int8/fp8, w4afp8, mxfp4, compressed-tensors, quark, mlx q4/q8, … (`--quantization`
  choices, server_arguments.mdx). KV dtype fp8_e4m3/e5m2, bf16, nvfp4, fp4_mx_block16.
- **LoRA**: S-LoRA/Punica, `max_loras_per_batch` default 8, Triton and Chunked-SGMV backends,
  async adapter loading (`sgl:docs/docs/advanced_features/lora.mdx`).
- **Spec decoding**: EAGLE, EAGLE3, NEXTN (MTP), STANDALONE (draft model), NGRAM (docs); code
  also has DFLASH, DSPARK, FROZEN_KV_MTP (`srt/speculative/spec_info.py:38-46`); adaptive spec.
- **Prefix caching**: RadixAttention on by default (`--disable-radix-cache` to turn off);
  HiCache tiers L1 GPU / L2 host (`--hicache-ratio` 2.0) / L3 storage (file, Mooncake, 3FS,
  NIXL, AIBrix) (`docs/docs/advanced_features/hicache_design.mdx`).
- **Parallelism**: TP, PP, DP, EP, DP-attention, elastic EP. PD disaggregation via
  `--disaggregation-mode prefill|decode` with Mooncake/NIXL/mori transfer
  (`pd_disaggregation.mdx`); encoder disaggregation (EPD).
- **Hardware**: NVIDIA, AMD, Ascend NPU, CPU (Intel Xeon with AMX), Jetson, TPU, Intel XPU,
  Moore Threads, Apple (MLX/MPS), Cambricon (`docs/docs/hardware-platforms/`,
  `srt/hardware_backend/`).
- **Router**: `sgl-model-gateway` (Rust) with cache-aware routing (approximate radix tree per
  worker; falls back to shortest-queue when load is imbalanced), power-of-two, consistent
  hashing, circuit breaker, retries with backoff
  (`sgl:sgl-model-gateway/src/policies/cache_aware.rs`, `src/core/circuit_breaker.rs`).

### 2.2 Process and concurrency architecture

- Processes (`sgl:python/sglang/srt/entrypoints/engine.py:270-276`): main process = HTTP server
  + `TokenizerManager`; one **Scheduler** subprocess per TP/PP rank, which also owns the model
  (`TpModelWorker` is constructed inside the scheduler, `managers/scheduler.py:1094`); one
  **DetokenizerManager** subprocess; a `DataParallelController` process if DP > 1 (load-balance
  methods `ROUND_ROBIN`, `TOTAL_REQUESTS`, `TOTAL_TOKENS`, `FOLLOW_BOOTSTRAP_ROOM`,
  `data_parallel_controller.py:104`). IPC is ZMQ PUSH/PULL: tokenizer → scheduler → detokenizer
  → tokenizer (`tokenizer_manager.py:727-737`, `detokenizer_manager.py:99-106`,
  `scheduler_components/ipc_channels.py`). Requests are broadcast from TP rank 0 to the other
  ranks each iteration (`scheduler_components/request_receiver.py:199-214`).
- **Overlap scheduler** (default; `--disable-overlap-schedule` off): `event_loop_overlap`
  (`scheduler.py:2159`) launches batch N, then processes batch N−1's results while N runs
  (`result_queue` deque), then launches sampling for N after N−1's grammar state is updated
  (`launch_batch_sample_if_needed`). It processes the previous result *early* when the next
  batch's grammar mask depends on it (`should_process_last_batch_early`, `scheduler.py:2231`).
  Future (not yet sampled) tokens are referenced through a `FutureMap` relay indexed by request
  pool slot (`managers/overlap_utils.py:304`). The v0.4 blog credits NanoFlow and reports no
  GPU idle gaps across consecutive decode batches.
- `event_loop_normal` is the synchronous variant (`scheduler.py:2124`).
- **Cancellation**: TokenizerManager polls `request.is_disconnected()` and sends `AbortReq`
  (`tokenizer_manager.py:2117-2120`); the scheduler removes waiting requests and marks running
  ones `FINISH_ABORT`; a running request still runs one more decode pass before cleanup
  (`scheduler.py:6215-6238`). Timeout aborts return 503.
- **Back-pressure**: `--max-queued-requests` (default None) rejects with 503 when the waiting
  queue is full (`scheduler.py:3843`, server_arguments.mdx).
- **Failure handling, no restart**: a scheduler exception dumps in-flight requests and sends
  `SIGQUIT` to the parent, which kills the process tree (`scheduler.py:6817-6822`,
  `entrypoints/engine.py:1068-1098`). Children set `PR_SET_PDEATHSIG=SIGKILL`
  (`srt/utils/process.py:223`). `--watchdog-timeout` 300 s: if a forward batch takes longer the
  server crashes "to prevent hanging"; `--soft-watchdog-timeout` only dumps
  (`srt/utils/watchdog.py:140-173`). `SubprocessWatchdog` polls child liveness every 1 s and
  sends SIGQUIT (`watchdog.py:177`). Recovery is left to the router / orchestrator.

### 2.3 Resource management

- **KV pools**: `ReqToTokenPool` (request → token slot indices) and a token-to-KV allocator;
  `--page-size` default 1, i.e. token-granular radix tree (server_arguments.mdx).
  `--mem-fraction-static` = fraction of GPU memory for weights + KV pool, computed or 0.88.
- **RadixCache** (`sgl:python/sglang/srt/mem_cache/radix_cache.py`): `TreeNode{children,
  parent, key, value (KV indices), lock_ref, last_access_time, hit_count, priority}`
  (`:251`). `inc_lock_ref`/`dec_lock_ref` walk to the root and move tokens between
  evictable/protected counters (`:589-623`). `evict()` heapifies evictable leaves by the
  eviction strategy and frees leaves bottom-up, pushing a parent when it becomes a leaf
  (`:559`). Strategies: LRU (default), LFU, FIFO, MRU, FILO, priority, TLRU, SLRU
  (`mem_cache/evict_policy.py`).
- **Admission estimate**: `PrefillAdder` reserves for each running request
  `min(max_new_tokens − generated, 4096) × new_token_ratio` (`schedule_policy.py:773-783`).
  `new_token_ratio` starts at `0.7 × --schedule-conservativeness` (1.0), decays linearly over
  600 steps to 0.14× of that, and is reset upward after a retraction
  (`environ.py:674-676`, `scheduler_components/new_token_ratio_tracker.py`). The tuning guide
  says to lower conservativeness when token usage < 0.9 with a queue, raise it when retractions
  are frequent (`docs/docs/advanced_features/hyperparameter_tuning.mdx`).
- **Retraction** (preemption): when decode memory is short, `retract_decode` removes requests
  in order of fewest output tokens, then longest prompt, keeps at least one, frees their KV
  (optionally backs it up to host) and requeues them (`managers/schedule_batch.py:2915-3050`,
  `scheduler.py:4911-4989`). A `priority` retraction policy exists.
- Defaults by GPU size: `--chunked-prefill-size` 2048 (<20 GB), 4096 (<60 GB), 8192 (<160 GB),
  16384 above; decode CUDA-graph max batch 8…512 (`arg_groups/memory_hook.py:91-175`).
  `--max-prefill-tokens` 16384.

### 2.4 Scheduling

- `get_next_batch_to_run` (`scheduler.py:4178`): merge the last prefill batch into the running
  batch, try to form a new prefill batch, and "run prefill first if possible"
  (`:4281`); otherwise decode the running batch. Mixing a prefill chunk with running decodes is
  opt-in (`--enable-mixed-chunk`, default False; `scheduler.py:1449,4700-4721`). So by default
  SGLang alternates prefill and decode iterations rather than Sarathi-style mixing.
- Policies (`schedule_policy.py:167-182`): cache-aware `lpm` (longest prefix match),
  `dfs-weight`, `hrrn` (token-based aging), `shortest-prefill-first`; cache-agnostic `fcfs`
  (default), `lof`, `random`, `routing-key`. LPM falls back to FCFS when the waiting queue
  exceeds 128 (`WAITING_QUEUE_PREFIX_MATCH_MAX`, `:132,312`). DFS-weight: weight of a radix
  node = number of waiting requests ending in its subtree; requests are emitted in DFS order
  visiting heavier children first, so requests sharing a prefix run together
  (`mem_cache/base_prefix_cache.py:412-452`). In-batch prefix dedup deprioritizes a request
  whose prefix another waiting request will compute (thresholds 32 tokens, `:105-113`).
- Priority scheduling (`--enable-priority-scheduling`) with preemption of running requests when
  the priority gap ≥ `--priority-scheduling-preemption-threshold` (10).
- Grammar: compiled asynchronously on a `ThreadPoolExecutor`
  (`constrained/base_grammar_backend.py:205`); requests wait in a grammar queue
  (`constrained/grammar_manager.py`).

### 2.5 Techniques worth copying

- Radix tree keyed by token ids with lock refcounts and leaf-only eviction.
- Overlap loop with future-token placeholders.
- Cache-aware routing at the fleet layer (router keeps an approximate tree per worker).
- CPU path targets Intel AMX with TP over NUMA nodes / L3 groups, explicit per-rank core binding
  `SGLANG_CPU_OMP_THREADS_BIND` (`docs/docs/hardware-platforms/cpu_server.mdx:180-203`).

---

## 3. LMDeploy

Two engines (`lmd:docs/en/get_started/installation.md`): **TurboMind** (C++/CUDA, derived from
FasterTransformer) and the **PyTorch engine** (Python, broader hardware and model coverage).

### 3.1 Feature inventory

- **API**: `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/responses`,
  `/v1/messages`, `/generate`, `/pooling`, `/abort_request`, PD endpoints `/distserve/*`
  (grep of `lmdeploy/serve`). `n`, `logprobs`, `top_logprobs`, `tool_choice`
  (`lmd:lmdeploy/serve/openai/protocol.py:179-205`). Tool calling and reasoning parsers.
- **Quantization**: AWQ/GPTQ W4A16, compressed-tensors int4, FP8 blocked, MXFP4, SmoothQuant
  W8A8 (`lmd:lmdeploy/messages.py:293-302`, `docs/en/quantization/`). KV `quant_policy`: 4 =
  int4, 8 = int8 (online, per-head per-token asymmetric), 16/17 = FP8 (PyTorch only), 42 =
  TurboQuant (`messages.py:20-27`, `docs/en/quantization/kv_quant.md`). No GGUF (grep).
- **LoRA**: PyTorch engine only (`docs/en/llm/api_server_lora.md`), `max_active_adapters` 64.
- **Spec decoding**: PyTorch engine only — EAGLE, EAGLE3, DeepSeek MTP, Qwen3.5 MTP, DFlash
  (`lmd:lmdeploy/pytorch/spec_decode/proposers/`); TurboMind logs "speculative decoding is not
  supported by turbomind" (`lmd:lmdeploy/serve/core/async_engine.py:168`). Documented as
  experimental.
- **Prefix caching**: off by default in both engines (`enable_prefix_caching = False`,
  `messages.py:406,588`).
- **Structured output**: xgrammar in both (`pytorch/engine/guided_process.py`,
  `src/turbomind/generation/guided_decoding.cc`).
- **Parallelism**: TP, DP, EP, CP (`messages.py` TurbomindEngineConfig fields `tp, dp, cp, ep,
  attn_tp_size…`). PD disaggregation through DLSlime/Mooncake (PyTorch engine `EngineRole`,
  migration loop).
- **Hardware**: CUDA (sm70+), ROCm (install doc), Ascend, MACA, Cambricon for the PyTorch engine
  (`messages.py:656`).

### 3.2 TurboMind concurrency architecture

The normative contract is `lmd:src/turbomind/engine/README.md`. Per device:

- **Engine thread** (`Engine::Impl::InternalThreadEntry`, `engine.cc:770`) owns admission,
  validation, cancellation, the scheduler transaction, host-side setup, update and retirement.
  All scheduler state is mutated only on this thread.
- **Model executor thread** (`ModelExecutor::Impl::InternalThreadEntry`,
  `model_executor.cc:138`) owns the CUDA context and runs `kPrepare/kForward/kUnprep`.
- They exchange reusable `BatchData` slots ("phases") through `outbound_`/`inbound_` queues,
  ordered by CUDA events `ready`/`done`. With `async_ = 1` (default) there are 2 phases, so the
  engine thread schedules and sets up batch N+1 while N executes (`turbomind.cc:176`,
  `engine.cc:833-860`). With 1 phase it is synchronous.
- **Gateway** owns per-queue `RequestQueue`s (requests assigned round-robin) and a separate
  **signal thread** that runs user callbacks, so callbacks never run on the scheduling path
  (`gateway.h`, `gateway.cc:18,38`). The engine pops at most `n_free` requests each iteration
  and blocks only when completely idle (`engine.cc:793-797`).
- **Delayed cleanup**: a finished/cancelled request is excluded from scheduling immediately but
  its resources are released only when every in-flight batch referencing it has completed
  (`inflight` counter; README `principles.delayed-cleanup`).
- **Forward progress**: if a pass admits nothing and nothing is in flight, the engine fails the
  highest-priority (smallest `unique_id`) request with `kOutOfMemory` instead of spinning
  (`engine.cc:596`, README `checklist.forward-progress`).
- TP: one in-process engine instance per GPU created on a Python `ThreadPoolExecutor`
  (`lmd:lmdeploy/turbomind/turbomind.py:186-193`); communicator NCCL or CUDA IPC.

### 3.3 TurboMind resource management and scheduling

- **Scheduler transaction** (README `concepts.scheduler-transaction`, `scheduler.cc`):
  plan each request (`PlanResume` for inactive, `PlanContinue` for active: size logical blocks,
  reserve cache slots, compute `resume_len`, emit restore copies), sort by `unique_id`
  (monotonic = arrival order = priority, `request.h:93`, `scheduler.cc:1076`), stamp each
  request's blocks with a decreasing timestamp "cutoff", then **two-phase admission**: the
  *required* tier (prefix blocks + frontier) may evict only memory older than the request's
  cutoff — a request can never evict memory of a higher-priority request
  (`scheduler.cc:1101-1131`); the *optional* tier (checkpoint publication) only reclaims
  inactive slots. Allocation is planned on a `ScratchAllocator` and committed atomically.
- **Resources** per pass: `ForwardTokenResource(max_forward_token_num)` and
  `ContextTokenResource` (`engine.cc:462-463`, `request.h:389`); `max_forward_token_num` derives
  from `max_prefill_token_num` (default 8192, `turbomind.cc:178`, `messages.py:416`).
- **KV**: paged; `cache_block_seq_len` default 64 in code (`messages.py:405`) while
  `docs/en/inference/turbomind_config.md:91` says 128 (doc/code mismatch);
  `cache_max_entry_count` 0.8 of *free* memory after weights. Prefix trie over logical blocks
  with refcounts; eviction is timestamp-based and object-type agnostic (README
  `contracts.eviction`). Cache objects are opaque byte ranges owned by modules (attention KV,
  Gated-DeltaNet recurrent state checkpoints), so hybrid models share one allocator.
- The older doc describes "persistent batch" (N preconfigured slots) and an LRU "cache of KV
  caches": an evicted sequence keeps only its token ids and is re-prefilled on its next turn
  (`docs/en/inference/turbomind.md`).

### 3.4 PyTorch engine

- An asyncio `EngineLoop` with tasks `MainLoopPreprocessMessage`, `MainLoopSendResponse`,
  `MainLoopMain`, `MainLoopMigration` (`lmd:lmdeploy/pytorch/engine/engine_loop.py:699-715`).
  `main_loop` sends batch N, then *prefetches* (schedules and sends) batch N+1 before awaiting
  N's output (`_main_loop_get_outputs`, `:492-560`), a one-deep pipeline.
- Prefill/decode choice without chunked prefill (`inputs_maker.py:1585-1618`): decode unless
  there are waiting requests and (≥ `prefill_interval` = 16 consecutive decode steps, or
  waiting tokens ≥ `max_prefill_token_num`, or running < 50 % of `max_batches`). With
  `enable_chunked_prefill` (default False) it prefills whenever nothing is ready.
- Eviction `recompute` (`pytorch/config.py:150`, `paging/eviction_helper/`); `block_size` 64,
  `num_cpu_blocks` for host swap (`messages.py:580-582`).
- Executors `uni`/`mp`/`ray`; DP > 1 requires Ray (`pytorch/engine/executor/__init__.py:135`).
  Optional `enable_mp_engine` runs the engine in a separate process behind a ZMQ RPC client
  that watches the process sentinel and marks the backend dead
  (`pytorch/engine/mp_engine/zmq_engine.py`).
- Server: `max_concurrent_requests` semaphore (`serve/openai/api_server.py:164`), health
  monitor (poll 12 s, probe timeout 10 s, unhealthy after 90 s without scheduler progress,
  `serve/core/health.py`). No restart found (UNVERIFIED).

### 3.5 Techniques worth copying

- The TurboMind split itself: one thread owns scheduling state, one owns execution, fixed slots
  ping-pong between them, callbacks on a third thread. This is the closest existing design to
  what davros can do in C.
- Priority-respecting eviction via cutoff timestamps; atomic plan/commit of allocations;
  explicit forward-progress rule.
- Online int4/int8 KV quantization per head per token (same idea davros has).

---

## 4. TensorRT-LLM

### 4.1 Status of the stack

As of 1.2 the TensorRT engine backend is removed; PyTorch is the only execution backend
(`trt:docs/source/release-notes.md:78`, `docs/source/legacy/tensorrt-backend-removal.md`).
The C++ `batch_manager` (KV cache manager, capacity and micro-batch schedulers) is still used
through nanobind bindings (`trt:cpp/tensorrt_llm/batch_manager/`, `docs/source/torch/scheduler.md`).
`cpp/include/tensorrt_llm/executor/executor.h` now holds request/config types; no `class Executor`
(the C++ Executor API with `enqueueRequest`/`awaitResponses`/`cancelRequest`) was found in
the headers at this commit — its doc survives under `docs/source/legacy/advanced/executor.md`.
Whether the C++ Executor class is fully removed: **UNVERIFIED**. The Triton backend at this
commit is a Python model that wraps `LLM.generate_async`, with streaming only in decoupled mode
(`trt:triton_backend/all_models/llmapi/tensorrt_llm/1/model.py:118-513`).

### 4.2 Feature inventory

- **API** (`trtllm-serve`): chat/completions/embeddings/responses/messages, images and video
  generation (`trt:tensorrt_llm/serve/openai_server.py`); 20 tool parsers
  (`serve/tool_parser/`); logprobs; `n`.
- **Quantization**: FP4 (NVFP4), FP8 per-tensor/block/rowwise, W4A16/W4A8 GPTQ and AWQ; FP8 and
  NVFP4 KV (`docs/source/features/quantization.md`). NVIDIA GPUs only: Blackwell, Hopper, Ada,
  Ampere (`docs/source/supported-hardware.md`).
- **LoRA**: multi-LoRA with a PEFT cache (`docs/source/features/lora.md`,
  `PeftCacheConfig` in `executor.h:965`).
- **Spec decoding**: Draft/Target, EAGLE3 (linear or dynamic tree), NGram, MTP, PARD, DFlash,
  user-provided drafter, Suffix Automaton enhancement; two-model mode removed in 1.2
  (`docs/source/features/speculative-decoding.md`, `release-notes.md:80`). The doc states speedup
  "only observable at low batch sizes" and there is no dynamic disable.
- **Structured output**: XGrammar, LLGuidance (`docs/source/features/guided-decoding.md`); the
  `GuidedDecoder` fills bitmasks from a CUDA host function on the stream so it overlaps
  (`_torch/pyexecutor/guided_decoder.py:566-582`).
- **Parallelism**: TP, PP, DP, EP, CP, Wide-EP, Helix, attention DP
  (`docs/source/features/parallel-strategy.md`). Disaggregated serving with a KV transceiver
  (NIXL), Dynamo integration (`docs/source/features/disagg-serving.md`).

### 4.3 Process and concurrency architecture

- `LLM` → `GenerationExecutorProxy` in the user process, ZMQ IPC (`PUSH` requests, `PULL`
  results) to MPI-spawned worker processes (`MpiPoolSession`/`MpiCommSession`) running
  `GenerationExecutorWorker` → `PyExecutor` (`trt:tensorrt_llm/executor/proxy.py:226-640`,
  `executor/base_worker.py:209`). Optional post-processing worker processes for detokenization
  (`num_postprocess_workers`, default 0, `llmapi/llm_args.py:6440`).
- `PyExecutor` runs its loop on a dedicated thread (`py_executor.py:2163`): `_executor_loop`,
  `_executor_loop_overlap` (default) or `_executor_loop_pp` (`py_executor.py:1553-1555`).
  Per step: fetch new requests → schedule → forward → sample → update → responses
  (`docs/source/torch/arch_overview.md`).
- **Overlap scheduler** (default on, `disable_overlap_scheduler=False`): launch GPU work for
  step n+1 before CPU processing of step n; "introduces one extra decoding step"
  (`docs/source/features/overlap-scheduler.md`). The next step reads tokens sampled by the
  previous step directly on device (`docs/source/torch/scheduler.md`).
- **Batch wait**: `batch_wait_timeout_ms` and `batch_wait_max_tokens_ratio` let the queue wait
  to accumulate a fuller batch (`llm_args.py:7321-7338`).
- **Failure**: `HangDetector` default 300 s, armed by `checkpoint()` calls in the loop; on lapse
  it dumps stacks and SIGKILLs itself (exit 137) relying on the launcher to propagate
  (`_torch/pyexecutor/hang_detector.py:115-121,438-445`). `ErrorBudget` token bucket (budget 1.0,
  cost 0.1 transient / 0.5 severe, recovery 0.1/s) plus an immediate-fatal pattern list (CUDA
  illegal address, NCCL abort, …): fatal → fail all active requests and shut down; otherwise fail
  only the affected requests (`error_classification.py`, `py_executor.py:10398`). The proxy has a
  `proxy_error_monitor` thread; `worker_process_monitor.py` checks worker `/proc` state. No
  restart path found (UNVERIFIED).
- Cancellation: `cancel_request(id)` adds to `canceled_req_ids`, handled at the next iteration
  (`py_executor.py:2393,5674`).

### 4.4 Resource management and scheduling

- **Two-stage scheduler**: `CapacityScheduler` decides which active requests get resources;
  `MicroBatchScheduler` selects context and generation requests within `max_batch_size` and
  `max_num_tokens` (`docs/source/torch/scheduler.md`). Capacity policies
  (`cpp/include/tensorrt_llm/executor/types.h:204-218`): `MAX_UTILIZATION` (pack and pause
  requests when KV runs out), `GUARANTEED_NO_EVICT` (**default**: reserve so a started request
  runs to completion), `STATIC_BATCH`. Generation requests are scheduled before new context
  requests; context tokens must precede generation tokens in the packed tensor
  (`docs/source/features/paged-attention-ifb-scheduler.md`).
- Defaults: `max_batch_size` 2048, `max_num_tokens` 8192 (`llm_args.py:6418,6431`);
  `enable_chunked_prefill` False (`llm_args.py:6356`); chunking policies `FIRST_COME_FIRST_SERVED`,
  `EQUAL_PROGRESS`, `FORCE_CHUNK` (`types.h:222`); waiting queue `fcfs|priority`; context order
  `fcfs|shortest_uncached_first` with starvation guard; `enable_prefix_aware_scheduling` True
  (`llm_args.py:4552-4600`).
- **KV** (`docs/source/features/kvcache.md`): pool of blocks, `tokens_per_block` default 32
  (`llm_args.py:5308`); filled blocks go into a radix search tree for reuse
  (`enable_block_reuse` True); eviction is **prioritized LRU** with priorities 0–100 (default 35)
  set per token range by a request's retention config, with expiry; evicted primary blocks are
  copied to secondary (host) memory and stay in the tree (`host_cache_size`); only leaf blocks are
  evictable. `free_gpu_memory_fraction` 0.9 (`llm_args.py:5164`). Separate pools per
  (window size, KV heads). KV cache manager V2 is the default as of 1.4.

### 4.5 Techniques worth copying

- Guaranteed-no-evict admission as the default (predictable latency) with an opt-in packing
  policy.
- Per-request KV retention priorities with durations (useful for system prompts and agent
  sessions).
- Error budget distinguishing request-scoped from engine-fatal errors.

---

## 5. Ollama and the llama.cpp server

### 5.1 Ollama structure

Ollama is a Go server that schedules **models**, not tokens. Each loaded GGUF model runs as a
separate `llama-server` subprocess (`oll:llm/llama_server.go:1`); MLX models run an MLX runner
subprocess (`oll:mlxrunner/client.go:439`). Ollama builds llama.cpp at tag `b12177`
(`oll:LLAMA_CPP_VERSION`) with compat patches (`llama/compat/`).

- **Launch** (`llama_server.go:396-450`): `--model`, local port, `-c NumCtx×numParallel`,
  `-np numParallel`, `--cache-type-k/v` from `OLLAMA_KV_CACHE_TYPE`, flash attention, `-b/-ub`,
  draft/MTP/EAGLE3 args (`appendDraftArgs`, `:843`), `--lora` (deprecated), `--context-shift`.
  GPU layers and threads are left to llama-server auto-detection.
- **Scheduler** (`oll:server/sched.go`): a buffered `pendingReqCh` of `OLLAMA_MAX_QUEUE` (512);
  overflow → `ErrMaxQueue` → HTTP 503 (`sched.go:123-131,250`, `routes.go:3640`).
  `processPending` loads a model if memory allows, otherwise expires the least-useful runner and
  waits (`:268-405`); `processCompleted` handles refcount drop, keep-alive timers
  (`OLLAMA_KEEP_ALIVE` default 5 min) and unloads with VRAM-recovery polling (`:410-510`).
  `OLLAMA_NUM_PARALLEL` default 1, `OLLAMA_MAX_LOADED_MODELS` default 3 per GPU
  (`envconfig/config.go:276-281`, `sched.go:121`). Context per slot is fixed; parallel requests
  multiply the context allocation (`docs/faq.mdx:330`).
- **Per-runner concurrency**: a weighted semaphore of `numParallel` gates calls
  (`llama_server.go:1009,1675`); if llama-server reports no free slot it retries 10× at 5 ms
  (`:1310-1326`).
- **Failure**: a goroutine reaps the subprocess (`llama_server.go:1069-1077`); `needsReload`
  pings `/health` and reloads a dead or changed runner on the next request
  (`sched.go:1416-1466`). A load that crashes with OOM evicts all other models and retries once
  (`sched.go:359-369,687`). This is restart-on-next-use, not supervised restart.
- **Cancellation**: the request context propagates into `http.NewRequestWithContext` to
  llama-server; closing the connection cancels the llama-server task (`llama_server.go:1676,1779`).
- **API**: native `/api/*` plus OpenAI `/v1/chat/completions`, `/v1/completions`,
  `/v1/embeddings`, `/v1/models`, `/v1/responses`, Anthropic `/v1/messages`, audio
  (`oll:server/routes.go:2391-2449`). The compatibility doc lists logprobs, `tool_choice`, `n`,
  `logit_bias` as unsupported (`docs/api/openai-compatibility.mdx:165-210`), but `openai/openai.go:127`
  accepts `logprobs`/`top_logprobs`; current behaviour UNVERIFIED.
- **Hardware**: NVIDIA, AMD ROCm, Apple Metal, Vulkan, CPU (`oll:docs/gpu.mdx`), MLX on Apple.

### 5.2 llama.cpp server (`tools/server`)

Architecture per `lcpp:tools/server/README-dev.md`:

- **Threads**: `server_context` runs on one dedicated thread; HTTP requests are handled by a
  cpp-httplib pool (`n_threads_http` default `max(n_parallel + 4, hw_threads − 1)`,
  `server-http.cpp:151-153`). JSON, chat templates, tokenization and response formatting happen
  on HTTP threads; tasks are posted to `server_queue` and results come back through
  `server_response`.
- **Slots**: `-np` slots (server default −1 = auto → 4 slots with a unified KV buffer,
  `server.cpp:126-130`, `common/arg.cpp:1373`). Slot states IDLE → STARTED →
  PROCESSING_PROMPT → DONE_PROMPT → GENERATING (`server-context.cpp:140`). Each slot is one
  llama sequence id.
- **Batching** (`update_slots`, `server-context.cpp:3557`): one shared batch per iteration;
  first every generating slot's sampled token (plus draft tokens), then pending prompt tokens of
  other slots until `n_batch` (default 2048, physical `n_ubatch` 512, `common.h:460-461`);
  slots with different LoRA configs cannot share a batch (`can_batch_with`, `:532`).
  Continuous batching on by default (`cont_batching = true`).
- **KV pressure**: `llama_decode` returning 1 (no KV space) → clear idle slots or halve
  `n_batch` and retry; other errors fail and clear every processing slot
  (`server-context.cpp:4722-4769`). No preemption or swap of active sequences.
- **KV cache**: cell array with a `std::bitset<256>` of sequence ids per cell
  (`src/llama-kv-cells.h:70`, `LLAMA_MAX_SEQ 256`); either one unified stream or one stream per
  sequence (`src/llama-kv-cache.cpp:85`). Cells can be shared between sequences in the same
  stream by `seq_cp` metadata only (`llama-kv-cache.cpp:509-540`), used to fork a slot's prompt
  (`copy_prompt_to`, `server-context.cpp:848`). Per-sequence context = `n_ctx / n_seq_max`
  padded to 256 when not unified (`src/llama-context.cpp:429-430`).
- **Prompt reuse**: slot choice by LCP similarity ≥ `slot_prompt_similarity` 0.1, else LRU
  (`server-context.cpp:1800-1880`); a host-RAM prompt cache of saved sequence states
  (`--cache-ram` 8192 MiB, LRU by size and token limits, `common.h:645`,
  `server-task.cpp:1924-1940`); context checkpoints (32 per slot) for SWA/recurrent models;
  `--cache-reuse` via KV shifting; `--context-shift`.
- **Cancellation**: `server_response_reader::stop()` posts `SERVER_TASK_TYPE_CANCEL` at the
  front of the task queue (`server-queue.cpp:603-618`); HTTP handlers poll
  `req.is_connection_closed`.
- **Responsiveness during decode**: `yield_to_queue` lets a worker thread process new tasks
  (metrics etc.) while `llama_decode` runs on the main thread (`server-queue.h:96-104`).
- **Router mode**: `server_models` spawns child servers, a monitor thread reaps exits and marks
  the model UNLOADED; with `--models-autoload` (default true) the next request reloads it
  (`server-models.cpp:225-250,1314,1567`).
- **Features**: OpenAI chat/completions/embeddings/responses/rerank, Anthropic messages,
  `logprobs`/`top_logprobs` (`server-common.cpp:1534-1542`), `n_cmpl`, tool calls with `--jinja`,
  GBNF grammar and `json_schema` → grammar, optional llguidance
  (`common/llguidance.cpp`), LoRA hot-swap per request (`/lora-adapters`). Speculative types:
  draft model, EAGLE3, MTP, DFlash, DSpark, five n-gram variants (`common/common.h:177-188`).
  KV types f32, f16, bf16, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1 (`common/arg.cpp:281`).
- **Backends**: CPU, CUDA, HIP, MUSA, Metal, Vulkan, SYCL, OpenCL, CANN, OpenVINO, WebGPU, RPC,
  Hexagon, zDNN, ZenDNN (`ggml/src/ggml-*`). CPU threadpool spins at `--poll` 50 by default
  (`common.h:79`), supports `--numa`, `--cpu-mask`; CPU kernels include weight repacking
  (`ggml-cpu/repack.cpp`), AMX, KleidiAI, llamafile sgemm, ternary TQ1_0/TQ2_0
  (`ggml/include/ggml.h:426`). Tensor parallel "split-mode tensor" exists (`arg.cpp:2799`);
  depth UNVERIFIED.

### 5.3 Techniques worth copying

llama.cpp is the closest relative of davros (C/C++, GGUF, CPU-first). Its server is simpler than
vLLM/SGLang: no paged blocks shared across slots outside unified-stream `seq_cp`, no preemption,
no overlap scheduling. Worth copying: per-request LoRA batching constraint, host-RAM prompt
cache with size+token LRU, `yield_to_queue`, cancel-at-queue-front, slot selection by LCP
similarity.

---

## 6. Feature matrix

§6.1 and §6.2 (2026-12-10) follow the areas of davros's ROADMAP. Each competitor cell comes
from that engine's §11 entry, read at the tag in its column header; each davros cell cites
`docs/ROADMAP.md` lines at master `40bd0928` (`R:<line>`). Y = yes, P = partial, N = no or not
found (a grep of the tree at the tag found nothing), exp = the project calls it experimental.
The model row checks eight recent families: DeepSeek-V4 (DSV4), GLM-5.x (GLM5),
Qwen3.5 (Q3.5), Qwen4 / Qwen3.8 (Q4), Gemma 4 (G4), GPT-OSS (OSS), Nemotron-H (NH) and BitNet
(BN). §6.3 is the first survey's matrix, kept as it stood on 2026-11-08. Row 1-48 (2026-12-14) added
the Strata and Basalt columns of §6.2 from §11.14 and §11.15; its davros column stays at `40bd0928`,
and §11.16 compares the two with davros at `f3175a449`.

### 6.1 Data-centre serving engines

| Area | vLLM 0.35.0 (2026-12-07) | SGLang 1.0.0 (2026-11-30) | TensorRT-LLM 1.4.0rc6 (2026-12-07) | LMDeploy 0.18.0 (2026-09-28) | KTransformers 0.7.2 (2026-10-12) | nano-vllm 0.2.0 (2026-04-26) | davros `40bd0928` |
|---|---|---|---|---|---|---|---|
| Devices and backends | CUDA, ROCm, Intel XPU, CPU (x86, Arm, Apple, s390x); TPU and Apple GPU by plugin | NVIDIA, AMD, Intel XPU, CPU (AMX Xeon), TPU, Apple (MLX/MPS), Moore Threads, Cambricon | NVIDIA only (Ampere A100 and newer) | NVIDIA V100 to Ada; Ascend, Cambricon, MetaX | CPU expert kernels (AMX, AVX-512, AVX2, AMD BLIS) beside a GPU in SGLang; ROCm and XPU guides | CUDA | CPU (AVX2, AVX-512, VNNI, AMX, NEON, RVV), Vulkan, CUDA; HIP built, untested on AMD; no Metal (R:113, :176) |
| NPUs | by plugin (Ascend, Rebellions, Spyre, Gaudi) | Ascend | N | Ascend | Ascend | N | Intel NPU through OpenVINO, prompt chunks only; XDNA and ANE planned (R:112, :1200-1229) |
| Several devices at once | TP, PP, DP, EP, prefill context parallel | TP, PP, DP, EP, PD disaggregation | TP, PP, DP, EP, CP, wide EP; disaggregated serving | TP, DeepEP, context parallel | hot experts on the GPU, cold on the CPU; NUMA pools | TP up to 8 | layers over up to 16 GPUs; TP on CUDA; CPU and GPU layer split; MoE experts on the CPU; pipeline across hosts with replay (R:107-110) |
| Quant formats | AWQ, GPTQ, Marlin, INT8/FP8 W8A8, W4A8, bnb, MXFP4, NVFP4, ModelOpt, Quark; GGUF by plugin (exp) | AWQ, GPTQ, FP8, MXFP8, MXFP4, NVFP4, W8A8, bnb, GGUF, MLX q4/q8, Quark | NVFP4, MXFP4, FP8 (tensor, block, row), W4A8/W4A16 AWQ and GPTQ; no GGUF | AWQ W4A16, W8A8, FP8, MXFP4; no GGUF | CPU: AMX INT4/INT8, FP8, BF16, RAW INT4, GGUF (llamafile); GPU: GPTQ | none | GGUF (IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ1_M as F32 copies), I2_S ternary, trellis TR1-TR4, safetensors; AWQ/GPTQ/FP8 repacked at load; no NVFP4 (R:115, :160-161, :1269-1278, :1294) |
| Model families (of 8) | 7: all but BN | 7: all but BN | 7: all but BN | 4: DSV4, GLM5, Q3.5, OSS | 3 with guides: DSV4, GLM5, Q3.5 (MoE models only) | 0 (Qwen3 only) | 6 on the CPU: Q3.5, Q4, G4, OSS, NH, BN; DSV4 and GLM5 refused (R:139-152, :115) |
| Spec: MTP | Y (DeepSeek, GLM, Nemotron, MiMo, ...) | Y (NEXTN) | Y | Y (DeepSeek, Hy3, Qwen3.5) | Y (DeepSeek-V4 NextN through SGLang) | N | N; planned (5-200, R:1644) |
| Spec: EAGLE-3 | Y (and EAGLE) | Y (and EAGLE) | Y | Y (and EAGLE) | through SGLang | N | N; planned (5-200, R:1644) |
| Spec: n-gram | Y (`ngram`, `ngram_gpu`) | Y | Y | N | through SGLang | N | Y, prompt lookup (R:104, :631-638) |
| Spec: draft model | Y | Y (STANDALONE) | Y | N | through SGLang | N | Y, on the CPU only (R:104, :637) |
| Spec: other kinds | suffix, DFlash, DSpark, dfly | DFlash, DSpark, UNO | PARD, DFlash, suffix automaton | DFlash | | | N |
| Prefix caching | hash blocks, on by default | radix tree, on by default; recurrent checkpoints for hybrids | block reuse, on by default | off by default | through SGLang | hash blocks of 256 | block prefix cache on the CPU; not device parts; Qwen3.5 reuses none (R:94-95, :590) |
| KV offload | host, tiers, file tier (CUDA, ROCm, XPU) | HiCache host tier, then file, Mooncake, 3FS, NIXL, AIBrix | host; disk (prototype) | host swap blocks | through SGLang | N | disk checkpoints across restarts (`--kv-disk-dir`), disk-backed KV (`--kv-offload`); CPU KV only (R:96, :250, :711) |
| Tool-call parsers | 61 | 44 | 18 modules | 9 modules | through SGLang | N | Hermes, Qwen XML, Llama 3, Mistral, Gemma 4, harmony, DeepSeek V3/R1/V3.1, Kimi-K2, GLM-4.5-4.7; not Command-R, Granite, pythonic, MiniMax-M2, GigaChat3, Phi-4-mini, DeepSeek V3.2/V4 (R:100) |
| Structured output | xgrammar, guidance, outlines | xgrammar, outlines, llguidance | xgrammar, llguidance | xgrammar (both engines) | through SGLang | N | JSON schema, GBNF, regex, choice (R:99, :818-828) |
| OS | Linux; Windows only in WSL; macOS CPU (exp) | Linux; macOS (MLX) | Linux; Windows deprecated since 0.18 | Linux, Windows | Linux x86-64 | (CUDA) | Linux, Windows, macOS (CPU), FreeBSD, illumos (R:116) |
| API: OpenAI | chat, completions, embeddings, responses, audio, realtime, rerank, score | chat, completions, embeddings, responses, rerank, audio, realtime | chat, completions, embeddings, responses, rerank, images, videos | chat, completions, responses (`/v1/embeddings` answers 400) | through SGLang | N (Python `LLM` class only) | chat, completions, embeddings, responses, rerank (R:101-103) |
| API: Anthropic | `/v1/messages`, `count_tokens` | `/v1/messages`, `count_tokens` | `/v1/messages`, `count_tokens` | `/v1/messages`, `count_tokens` | through SGLang | N | `/v1/messages`; no `count_tokens` (R:102) |
| API: Ollama native | N | `/api/chat`, `/api/generate`, `/api/tags`, `/api/show` | N | N | through SGLang | N | N; planned (3-98, R:1644) |

### 6.2 Local and single-host engines

| Area | llama.cpp v1.1.1 (2026-12-04) | Ollama 0.40.21 (2026-12-03) | ik_llama.cpp HEAD (2026-12-10) | ds4 HEAD (2026-12-09) | mistral.rs 0.9.5 (2026-10-19) | ExLlamaV3 1.7.2 (2026-12-09) | MLX-LM 0.32.2 (2026-10-16) | Strata 0.2.31 (2026-12-13) | Basalt 0.7.3 (2026-12-10) | davros `40bd0928` |
|---|---|---|---|---|---|---|---|---|---|---|
| Devices and backends | CPU, CUDA, HIP, MUSA, Metal, Vulkan, SYCL, OpenCL, WebGPU, CANN, OpenVINO, Hexagon, zDNN, ZenDNN, RPC, VirtGPU, ET, HRX (exp) | NVIDIA, AMD ROCm, Metal, Vulkan (llama.cpp); an MLX runner on Metal and CUDA | CPU (AVX2+, NEON) and CUDA; ROCm, Vulkan, Metal unmaintained | Metal, CUDA, ROCm (Strix Halo) | CUDA (Ampere+), Metal, CPU | CUDA (Turing+), ROCm (RDNA); MoE experts on the CPU | Apple silicon; MLX's CUDA and CPU back ends | CUDA (RTX 20-50), HIP (RDNA2-4), SYCL (exp), Metal; the GPU holds attention and an expert cache, the CPU computes the other experts | CUDA on Blackwell only (sm_120, sm_121), cuBLAS; CPU experts in RAM | as §6.1 |
| NPUs | Ascend (CANN), Intel NPU (OpenVINO), Qualcomm Hexagon | N | N | N | N | N | N | N | N | as §6.1 |
| Several devices at once | layer split; tensor parallel (exp); RPC across hosts; experts on the CPU | through llama-server | split mode graph; tensor overrides; RPC | layer placement and TP on CUDA; two Macs or Sparks over RDMA | NCCL TP, layer mapping, multi-node, ring | TP, EP | `mx.distributed` | layer split over cards of one make; GPU + CPU experts at once | `peer`, `split`, `tensor`, `pool` modes; GPU + RAM experts | as §6.1 |
| Quant formats | GGUF: 45 types (k-quants, IQ, TQ1_0/TQ2_0, MXFP4, NVFP4, F8_E4M3, Q1_0) | GGUF (llama.cpp); MLX | GGUF plus IQK (IQ2_K-IQ6_K, repacked _R4/_R16), trellis IQ1_KT-IQ4_KT, IQ1_BN/IQ2_BN | its own GGUF files only | ISQ (Q2K-Q8_0, AFQ), FP8, NVFP4, MXFP4, HQQ, GPTQ, AWQ, GGUF without IQ types, UQFF | EXL3 (QTIP), FP16 | MLX affine, AWQ, GPTQ, DWQ; GGUF export only | its `.strata` packs; Unsloth and ISTA-DASLab GGUFs read in place; NVFP4 experts (Flash-Next) | its `.basalt` packs: NVFP4 and MXFP8 experts, int8/Q8_0/Q6_K dense, STQ-Trellis 1.5-4 bpw, EXL3; converted from GGUF, NVFP4, FP8, BF16 | as §6.1 |
| Model families (of 8) | 8 | 8 (llama.cpp `b12973`) | 8 | 3: DSV4, GLM5, Q4 | 4: Q3.5, Q4, G4, OSS | 7: all but BN | 7: all but Q4 | 2: Q3.5 (Qwen3.6-35B-A3B), Q4; Hy4, Inkling 2, Ling-3.2 as other engines | 5: DSV4, GLM5, Q3.5, Q4, G4 | as §6.1 |
| Spec: MTP | Y | Y (through llama-server) | Y (GLM, Qwen3.5-3.8, Gemma 4, Step 3.7) | Y (GLM, Qwen3.8, Qwen4) | Y (Gemma 4, Qwen3.5, Qwen3.8) | Y | N | Y | Y | as §6.1 |
| Spec: EAGLE-3 | Y | Y (through llama-server) | Y | N | N | N | N | N (an Eagle-2 tree on Strix Halo only) | N | as §6.1 |
| Spec: n-gram | Y (5 kinds) | N (not passed) | Y | N | N | Y | N | Y (prompt lookup, by measured gain) | Y (`suffix-draft`) | as §6.1 |
| Spec: draft model | Y | Y | Y | N | N (`SpeculativeConfig` is `Off` or `Mtp`; §11) | Y | Y (per request; batching off) | N | N | as §6.1 |
| Spec: other kinds | DFlash, DFlash2, DSpark, LiliCorr | DFlash (MLX runner) | DFlash, DFlash 2, DSpark, suffix | DSpark | DFlash, DFlash 2 | DFlash, hybrid | suffix drafter, DFlash2 (opt-in) | DFlash 2 (default on one card), DSpark, DFly2 | | as §6.1 |
| Prefix caching | per-slot reuse, host prompt cache (8 GiB default), context checkpoints | llama-server's | prompt cache save, restore and list | per-slot live prefix | paged blocks on CUDA and Metal; off on the CPU | paged, chained page hashes; recurrent checkpoints | LRU prompt cache | 6 checkpoints per conversation in RAM; the system prompt kept | 3 checkpoints per slot; RAM conversation cache | as §6.1 |
| KV offload | `--slot-save-path` | N | slot save; MoE expert cache | disk KV across restarts | N found | host tier, disk tier | prompt cache files | session files; KV streamed from RAM past 64K | conversation cache on disk; KV window in VRAM, the rest in pinned RAM | as §6.1 |
| Tool-call parsers | auto-parser from the chat template, PEG formats; MCP tools | 24 Go parsers, else llama-server | function calls, auto-parser | its models' own | 10; `strict` tool arguments; MCP client and server | in TabbyAPI (not read) | 14 | its models' own, with recovery of malformed calls | its models' own | as §6.1 |
| Structured output | GBNF, JSON schema; llguidance (build option) | `format`: JSON or a JSON schema | GBNF, JSON schema | N | llguidance: JSON schema, regex, Lark | llguidance, Formatron | N | JSON checked after the reply (no grammar) | JSON schema by grammar in the engine; GBNF on completions | as §6.1 |
| OS | Linux, macOS, Windows; FreeBSD in the CPU code | Linux, macOS, Windows | Linux, Windows, Android | macOS, Linux | Linux, macOS, Windows (CPU) | Linux, Windows (NVIDIA); Linux (AMD) | macOS, Linux | Windows, Linux, macOS | Linux, Windows (x64, Arm64) | as §6.1 |
| API: OpenAI | chat, completions, embeddings, responses, rerank, audio, realtime | chat, completions, embeddings, responses, audio | chat, completions, embeddings, responses | chat, completions, responses | chat, completions, embeddings, responses, audio, images | through TabbyAPI | chat, completions | chat, responses | chat, completions, responses | as §6.1 |
| API: Anthropic | `/v1/messages`, `count_tokens` | `/v1/messages` | `/v1/messages`, `count_tokens` | `/v1/messages` | `/v1/messages`, `count_tokens` | N | N | `/v1/messages`, `count_tokens` | `/v1/messages`, `count_tokens` | as §6.1 |
| API: Ollama native | N | Y (`/api/*`) | `/api/tags` only (the model list) | N | N | N | N | N | N | as §6.1 |

### 6.3 The 2026-11-08 matrix

Legend: Y = supported; P = partial/limited; N = no; exp = documented experimental. Cells are
from §1-§5; "davros today" is from §7 and describes davros on 2026-11-08.

| Feature | vLLM | SGLang | LMDeploy (TM / PT) | TensorRT-LLM | Ollama / llama.cpp | davros today |
|---|---|---|---|---|---|---|
| `/v1/chat/completions` streaming | Y | Y | Y | Y | Y | Y |
| `/v1/completions` | Y | Y | Y | Y | Y | N |
| `/v1/embeddings` | Y | Y | Y | Y | Y | N |
| Tool calling | Y (64 parsers) | Y (51) | Y | Y (20) | Y (`--jinja`) | N (`/agent` is REPL-only) |
| Structured output | xgrammar/guidance/outlines | xgrammar/outlines/llguidance | xgrammar | xgrammar/llguidance | GBNF, JSON schema, llguidance | JSON object only, O(vocab) mask per step |
| logprobs / top_logprobs in API | Y | Y | Y | Y | Y / docs say N for Ollama compat | N (internal only) |
| `n` > 1 | Y | Y | Y | Y | `n_cmpl` (llama.cpp) | N (`best_of` returns one) |
| GGUF | out-of-tree plugin, exp | Y | N | N | Y | Y (many types; non-native types dequantized to F32 at load) |
| GPTQ / AWQ / FP8 / FP4 | Y | Y | Y / Y | Y | N (GGUF quants instead) | N |
| Ternary / BitNet kernels | N | N | N | N | TQ1_0/TQ2_0 (llama.cpp) | Y (I2_S, packed ternary, VNNI/AVX2/NEON) |
| Multi-LoRA per batch | Y | Y | N / Y | Y | per-request, same-adapter batches | N (one adapter for all slots) |
| Spec decoding | ngram, suffix, draft, EAGLE/3, MTP, DFlash, DSpark | EAGLE/3, MTP, draft, ngram, DFlash | N / EAGLE/3, MTP, DFlash | draft, EAGLE3, ngram, MTP, PARD, DFlash, SA | draft, EAGLE3, MTP, DFlash, n-gram ×5 | draft model, CLI/REPL only |
| Prefix caching | hash blocks, default on | radix tree, default on | trie, default off | radix of blocks, default on | per-slot LCP + host prompt cache | per-slot linear record + LRU snapshot store (F32 dense only) |
| Paged KV shared across requests | Y (block 64) | Y (page 1) | Y (64) | Y (32) | cells + seq bitsets | N (contiguous KV per slot) |
| Preemption | recompute | retract (recompute / host backup) | TM evict-to-tokens / PT recompute | pause (MAX_UTILIZATION) | N | N (waits) |
| Chunked prefill mixed with decode | Y default | opt-in `--enable-mixed-chunk` | TM token budget / PT opt-in | opt-in | Y (shared batch) | Y (decode rows first, prompt chunks fill `--parallel-batch`) |
| Priority scheduling | Y | Y (+preemption) | arrival order only (UNVERIFIED API) | Y (waiting queue) | N | N |
| Cache-aware scheduling | window, opt-in | LPM, DFS-weight, HRRN | N | shortest_uncached_first | slot by LCP | slot by LCP (`pick_slot`) |
| CPU/compute overlap | async scheduling (off on CPU) | overlap loop | 2 phases / prefetch | overlap scheduler | `yield_to_queue` only | N |
| Quantized KV | fp8/int8/int4/nvfp4 | fp8/fp4 | int4/int8 (+fp8 PT) | fp8/nvfp4 | q8_0/q4_0/… | i8/i4 (F32 needed for prompt store) |
| KV offload | CPU + tiers | HiCache L2/L3 | host swap blocks (PT) | host secondary | host prompt cache | disk-backed mapping (`--kv-offload`) |
| TP / PP / DP / EP | Y/Y/Y/Y | Y/Y/Y/Y | Y/–/Y/Y | Y/Y/Y/Y | tensor split (exp?) / layer split / router | N / layer split over TCP / N / N |
| P/D disaggregation | exp | Y | Y (PT) | Y | N | N |
| Multimodal | Y | Y | Y | Y | Y | P (images; takes whole engine) |
| Hardware | CUDA, ROCm, XPU, CPU, TPU, plugins | NVIDIA, AMD, NPU, CPU, TPU, XPU, Apple | CUDA, ROCm, Ascend, MACA, Cambricon | NVIDIA only | CPU, CUDA, HIP, Metal, Vulkan, SYCL, … | CPU x86/ARM only |
| Bounded queue / 429-503 | opt-in 503 | opt-in 503 | semaphore | 429 (embeddings batcher) | 512 → 503 | 429 default, FIFO queue opt-in |
| Crash detection | monitors, engine-dead 503, no restart | SIGQUIT tree kill, no restart | health monitor | hang detector + error budget, no restart | reload on next request | none (one process) |
| Hang watchdog | stack dump 300 s (opt-in) | crash at 300 s | 90 s unhealthy | SIGKILL at 300 s | N | N |

---

## 7. davros today (code-verified at `dv` = `b088753c576f`)

This section and §8 describe davros on 2026-11-08 and are kept for the history of the plan;
the ROADMAP tracks what has changed since, and §6.1's davros column reads it at `40bd0928`.

**Concurrency model.** The HTTP listener thread `accept()`s and spawns a detached pthread per
connection (`dv:src/api/http_server.c:1082-1110`). Generating routes acquire *units* from
`GenQueue` (`dv:src/api/gen_queue.c`): capacity = `--parallel N`; a plain chat request takes 1
unit, image/best-of/MCTS/cache-reset take all N; grants are strict FIFO so a whole-engine waiter
at the head blocks smaller ones behind it (`include/api/gen_queue.h:16-22`). Default
`max_waiting = 0` → HTTP 429 when busy; `--queue-size N` lets N wait with `--queue-timeout`
(default 120 s); waiters get SSE `: queued <pos>` comments and leave on disconnect or timeout
(`gen_queue.c:89-145`, `http_server.c:522-552`, `src/cli/args.c:287-293`).

**Batch scheduler** (`dv:src/api/batch_scheduler.c`). One scheduler pthread owns N slots; each
slot is a full `RunState` (its own contiguous KV of `max_seq_len` positions) plus its own
`PrefixCache` (`:33-40,359-415`).

- Admission (`admit`, `:185`): pop the FIFO pending list, tokenize/prepare the prompt with the
  lock dropped (`gen_session_prepare`), choose a free slot with the longest reusable prefix,
  else the one with the least committed memory (`pick_slot`, `:128`).
- Memory (`kv_make_room`, `:145`): a request needs `prompt + max_tokens` positions (`kv_need`,
  `:110`), reserved up front (`run_state_kv_reserve` via `gen_session_start`,
  `src/transformer/gen_session.c:267`, which commits pages lazily with `MADV_POPULATE_WRITE`).
  The total across slots is capped at `kv_budget_tokens` = max(one context,
  `--kv-ram-fraction` (default 0.60) × free RAM) positions (`http_server.c:1236-1260`,
  `include/kv_cache/kv_strategy.h:87`). To make room it releases idle slots' KV
  (`run_state_kv_release` → `madvise(MADV_DONTNEED)`, `src/core/run_state.c:253`,
  `src/memory/aligned_alloc.c:84`), dropping their cached prefixes; if active requests hold the
  rest, the new request waits. There is no preemption and no sharing of KV between slots.
- Step (`step`, `:229`): decode rows first (one per decoding request), then prompt chunks
  oldest-first up to `--parallel-batch` rows (default 128, `include/api/server_config.h:19`), then
  one `transformer_forward_multi_ex()` over all rows; a single row uses the single-sequence
  forward (`:265`). Logits are computed only for rows that need sampling. A forward error fails
  every request in the step (`:272-280`). This is Sarathi-style mixing at row granularity.
- Output: each job has a NUL-separated piece buffer under the scheduler mutex; the request's own
  connection thread drains and writes it, so a slow client only delays itself
  (`job_enqueue`, `:78`; `batch_scheduler_generate`, `:439-490`). A callback returning non-zero
  sets `abort`; the scheduler ends that request at the next step boundary even mid-prompt
  (`:322-326`).
- Coverage: `transformer_forward_multi_supported()` refuses MoE, MLA, linear attention, QK-norm
  (Qwen3 with independent head_dim, Qwen3-MoE), SSM, distributed and Q2_0 Qwen3.5 models
  (`src/transformer/forward.c:384-390`); those models run one request at a time.
- One LoRA adapter for every slot (`batch_scheduler.c:394`).
- Measured gain (SmolLM2, 4–8 clients, 4 vCPU): 2.2–2.7× aggregate throughput over
  `--parallel 1` (`benchmark_results/parallel_2026-10-22/README.md`).

**KV and prefix reuse.** `PrefixCache` records which token sits at each position of one
RunState (`include/kv_cache/prefix_cache.h`). `PromptStore` keeps copies of K/V rows for several
sequences within `--prompt-cache-mb` (default 256) with LRU eviction and a linear
longest-common-prefix scan (`include/kv_cache/prompt_store.h`); it supports only the generic
dense/GQA F32 cache, not MLA, recurrent or QK-norm models (`src/kv_cache/prompt_store.c:39`),
and the API reports it unavailable with a quantized KV (`src/api/api_info.c:234-236`). KV types
F32/I8/I4 with AVX2/AVX-512 int4 kernels (`--kv-type`); `--kv-offload` puts the KV in a
disk-backed mapping with per-layer prefetch (`run_state.c:274`).

**Generation features.** One `GenSession` state machine drives both sequential and batched
generation (`src/transformer/gen_session.c`). JSON mode is the only constraint: the mask decodes
every vocabulary token and runs it through a JSON automaton on every step
(`src/sampling/fsm.c:38-50`), so its cost is O(vocab × piece length) per token.
`response_format` honours only `json_object` (`src/api/json_parse.c:574`). Log-probabilities are
computed internally for best-of/MCTS (`gen_session.c:243`) but not exposed in the API; the
request parser has no `logprobs`, `tools`, `n`, `stream_options` keys (`json_parse.c`).
Speculative decoding with a draft model exists only on the CLI/REPL path
(`src/cli/main.c:952`, `src/cli/repl.c:196`), not in the server.

**API.** `POST /v1/chat/completions` (streaming and not), `/v1/chat/completions/cancel`,
`/v1/models`, `/v1/config`, `/v1/prompt_cache`, `/v1/watermark/detect`, `/health`, `/metrics`,
`/docs`, `/openapi.json` (`http_server.c:986-1046`). No `/v1/completions`, embeddings,
responses or messages.

**Compute.** Custom thread pool with spin-then-sleep workers (`SPIN_LIMIT` 40000 ≈ 160 µs) and
the caller participating (`src/threading/thread_pool.c:13-23`). No NUMA or CPU affinity code
(grep for `numa`/`setaffinity`: none). Batched kernels read weights once per batch for ternary,
F16, F32, Q6_K, Q4_K, Q4_K_X8, Q8_0, Q5_0, Q5_1; other formats loop per token
(`include/transformer/dense_matmul_dispatch.h:99-145`). GGUF quant types without a native kernel
are dequantized to F32 at load (`src/core/gguf_loader.c:80-170,1482-1489`). Pipeline split
across machines over a blocking TCP tensor RPC with one outstanding request per connection
(`include/distributed/tensor_rpc.h`); no tensor parallelism.

**Failure handling.** Everything is one process. SIGINT/SIGTERM set a flag and the main thread
calls `api_server_stop`, which cancels active generations and waits for the queue to drain
before stopping the scheduler (`src/cli/main.c:932-949`, `http_server.c:1290-1300`).
There is no watchdog, no crash isolation and no restart.

---

## 8. What davros needs to be a competitor

These engines compete on GPUs; davros competes on CPUs, where llama.cpp/Ollama are the incumbents
and vLLM/SGLang have thin CPU paths (vLLM disables async scheduling on CPU; SGLang's CPU path is
AMX Xeon). The gaps below are ordered by what blocks a fair comparison first.

### P0

1. **A shared paged KV pool with refcounted prefix blocks.** Today each slot owns a contiguous
   KV of `max_seq_len` positions, prefix reuse works only within the same slot or by copying
   snapshot rows, and an idle slot's cache is dropped when memory is needed. vLLM, SGLang,
   LMDeploy and TensorRT-LLM all allocate fixed-size blocks from one pool, share identical
   prefix blocks between requests by refcount, and evict cached-but-unused blocks LRU. Without
   this, concurrency is capped by worst-case context length and shared system prompts are
   recomputed or copied per request. vAttention (lazy commit of a contiguous virtual range, which
   davros already approximates with `MADV_POPULATE_WRITE`/`MADV_DONTNEED`) keeps kernels simple
   but does not give cross-request sharing; a block table is needed for that.
2. **Batched forward for every supported architecture.** MoE (DeepSeek-V2, Qwen3-MoE), MLA,
   Qwen3 QK-norm, Qwen3.5 hybrid and Mamba fall back to one request at a time
   (`forward.c:384`). These are the models davros advertises; a server that serializes them is
   not comparable to llama.cpp's shared batch.
3. **Batched (GEMM) kernels for every weight format and for prefill.** Formats outside the list
   in §7 run a per-token loop in batched mode, so batching does not reduce weight traffic for them,
   and prefill throughput (TTFT) depends on GEMM, not GEMV. Continuous batching only pays when the
   per-step cost grows sub-linearly with rows.
4. **OpenAI surface used by benchmarks and clients**: `/v1/completions` (the default endpoint of
   `vllm bench serve`, `vllm:vllm/benchmarks/serve.py:1666`), `logprobs`/`top_logprobs`, `n`,
   `stream_options.include_usage`, `tools`/`tool_choice`, `response_format` with `json_schema`,
   `/v1/embeddings`. Every surveyed engine has these; davros has chat only.
5. **Token-budget scheduler with preemption and admission estimates.** Today a request reserves
   `prompt + max_tokens` up front and otherwise waits. That is TensorRT-LLM's
   `GUARANTEED_NO_EVICT` and is a fine default, but davros needs the alternative (admit on an
   estimate such as SGLang's decaying `new_token_ratio`, preempt by recompute when blocks run
   out, as vLLM does) to reach high KV utilization when clients send large `max_tokens` and stop
   early. The scheduler should be the vLLM shape: one loop, `num_computed_tokens` per request,
   a token budget per step, running requests first.
6. **Isolation and supervision of the engine.** A fault in any kernel takes down the HTTP
   server, queue state and every client. The GPU engines only detect and exit; davros can do
   better cheaply: run the engine core under a supervisor that restarts it, fail in-flight
   requests with a retryable status, and keep the HTTP side and its queue alive (§9 items 9–10).

### P1

7. **CPU work off the compute path.** Tokenization and prompt preparation already run with the
   scheduler lock dropped but on the scheduler thread (`admit`); detokenization, stop-string
   matching and JSON writing run on connection threads. Move tokenization to the request side
   (as llama.cpp does on HTTP threads) and make the step loop never wait on anything but the
   forward. On CPU the thread pool *is* the device, so "overlap" means reserving cores for the
   server and not letting it preempt pool workers (cf. vLLM's `VLLM_CPU_NUM_OF_RESERVED_CPU`).
8. **Grammar engine with precomputed token masks** (XGrammar-style: classify context-independent
   tokens per automaton state once, check only the rest at runtime) and GBNF/JSON-schema input.
   The current O(vocab) per-token mask makes JSON mode slow on 150k-vocab models.
9. **Speculative decoding in the server**: n-gram/suffix (no extra model, helps code and RAG at
   low load) first, then the existing draft-model path; scheduler support for lookahead slots
   and rollback of rejected tokens (vLLM `num_lookahead_tokens`, rejected-token subtraction).
10. **Multi-LoRA**: per-request adapter id with batches either grouped by adapter (llama.cpp)
    or a segmented GEMM (S-LoRA/Punica); adapter id in the prefix-cache key.
11. **NUMA-aware execution**: one engine (DP) or one TP rank per NUMA node with pinned threads
    (vLLM CPU, SGLang CPU both recommend TP = NUMA nodes); davros has no affinity code.
12. **Priority and cache-aware admission**: request priority with preemption of lower priority;
    LPM or DFS-weight ordering of the waiting queue when the cache is under pressure (SGLang,
    vLLM `cache_aware_admission_window`).
13. **Metrics for serving**: TTFT, inter-token latency, queue time histograms, KV block usage,
    preemptions, prefix hit rate (all engines export these; davros exports counters and gauges).

### P2

14. **Tiered KV**: spill cached prefix blocks to host RAM then disk with async prefetch (vLLM
    OffloadingConnector, SGLang HiCache, TRT secondary pool). davros' `--kv-offload` maps the
    whole cache to disk instead of tiering blocks.
15. **Multi-model serving / router mode** with load on demand and keep-alive (Ollama,
    llama.cpp router) and a cache-aware router across instances (sgl-model-gateway).
16. **Prefill/decode disaggregation** across machines (DistServe, Splitwise, Mooncake). On CPU
    clusters this is less compelling than on GPUs; the existing tensor RPC is a starting point.
17. **Multimodal requests batched with text** instead of taking the whole engine.
18. **Additional quant formats** natively (IQ*, Q3_K, Q2_K batched) and AMX/BF16 GEMM paths for
    Sapphire Rapids and later.
19. Responses / Anthropic `/v1/messages` endpoints.

---

## 9. Concurrency and scheduling ideas for the libxtc model

Mechanism → source → plausible libxtc primitive. Header references are `xtc:src/inc/…`.
Points where the libxtc primitive does not match the mechanism are marked **mismatch** for the
mapping work.

1. **Single owner of scheduler state.** All scheduling state on one thread; requests enter
   through a queue and results leave through another (LMDeploy engine thread + Gateway; vLLM
   EngineCore busy loop; llama.cpp `server_context`). → one owner process holding an
   `xtc_batch` group (`xtc_batch.h`), HTTP fibers hand in with `xtc_batch_submit_mt`
   (lock-free MPSC admission ring, handle returned at once, admission at the next boundary).
2. **Iteration-level batching with join/leave at step boundaries** (Orca-style continuous
   batching; all engines). → `xtc_batch` step callback over the ready vector; `DONE` leaves,
   `CONTINUE` stays; capacity/`max_active` = slot limits (`max_num_seqs`).
3. **Requests parked on a dependency** — grammar compile (vLLM
   `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR`), remote/offloaded KV load (`WAITING_FOR_REMOTE_KVS`),
   SGLang grammar queue. → `XTC_BATCH_BLOCKED` + `xtc_batch_resume[_mt]`; the compile itself on
   `xtc_blocking_submit` (`xtc_blocking.h`).
4. **One-step-ahead overlap** — schedule N+1 while N computes, with placeholder tokens (vLLM
   `AsyncScheduler` + batch queue of depth pp+1; SGLang `FutureMap`; TRT overlap scheduler;
   LMDeploy 2 phases). → `xtc_batch_create_async` submit/collect with `EXEC_FUTURE` resolved by
   the compute pool or `EXEC_BLOCKING`. **Mismatch**: the async batch engine "never resubmits a
   member while its previous operation may still be running" (xtc_batch(3)), so the same members
   cannot be in steps N and N+1 at once; overlap of CPU bookkeeping with compute has to be done
   inside the application (two alternating groups or phases, as TurboMind does) or by extending
   the primitive.
5. **Admission budget and back-pressure** — bounded waiting queue with 503 (vLLM
   `max_num_queued_reqs`, SGLang `--max-queued-requests`, Ollama 512), token budget per step,
   KV reservation (`scheduler_reserve_full_isl`, TRT `GUARANTEED_NO_EVICT`, davros `kv_need`).
   → `xtc_batch` `capacity` + `XTC_E_AGAIN` on full for the 429/503 path; `resource_capacity`
   and per-request `charge` for reserved KV blocks; `xtc_res` for memory accounting
   (`xtc_res.h`). **Mismatch**: the charge is fixed at submit, which fits reserve-up-front but not
   incremental block growth with preemption (vLLM/SGLang); and active-set admission is strict FCFS
   ("a younger request cannot bypass an older one whose charge does not fit"), whereas vLLM skips
   blocked requests (`scheduler.py:921`) and SGLang/vLLM reorder by prefix match or priority —
   ordering policy must live above the group or the group needs a pluggable admission order.
6. **Cancellation at a step boundary** (vLLM aborts after the step; SGLang one more decode; TRT
   `canceled_req_ids`; llama.cpp cancel task at queue front). → `xtc_batch_cancel_mt` from the
   connection fiber; `cancel_hint` to abort a long prefill kernel; for a remote-layer RPC
   `xtc_svr_call_abortable` (`xtc_svr.h`).
7. **Streaming output without blocking the batch** (davros per-job buffer; vLLM chunked output
   processing with yields; LMDeploy signal thread). → per-request `xtc_chan_mpsc` or
   `xtc_chan_demand` (consumer grants demand, so a slow client exerts back-pressure on its own
   stream only) (`xtc_chan.h`); results to another loop via the reply-future pattern in
   xtc_batch(3).
8. **Tokenizer/detokenizer off the step loop** (SGLang TokenizerManager and DetokenizerManager
   processes; vLLM API server; llama.cpp HTTP threads). → separate procs on another loop or a
   low-share class; `xtc_exec_class_create` shares for the driver vs HTTP
   (`xtc_exec.h:191`), `xtc_sched_continuous_set` to prefer batch lanes with a bypass bound
   (`xtc_sched.h`).
9. **Crash containment and restart** — today: vLLM/SGLang/TRT detect and exit; Ollama/llama.cpp
   router reload on next use. → `xtc_sup` ONE_FOR_ONE with restart intensity (default 3 per 5 s,
   `xtc_orc.h:88`) around the engine proc; for kernel crashes (SIGSEGV in a matmul) only a
   process boundary helps: `xtc_xspawn` + `xtc_xmonitor` (`xtc_xproc.h`) so a dead engine child
   surfaces as a DOWN message to the HTTP side, which fails in-flight requests with a retryable
   error and the supervisor respawns. Weight mmaps make a respawn cheap.
10. **Hang watchdog** (vLLM 300 s dump; SGLang 300 s crash; TRT `HangDetector` 300 s SIGKILL;
    LMDeploy 90 s unhealthy). → `xtc_loop_set_stall_budget`/`xtc_loop_set_stall_cb`
    (`xtc_exec.h:220-262`). **Mismatch**: the stall check runs at the end of a run, so it reports
    a long step after it returns but cannot catch a step that never returns; a separate timer
    proc (or the supervisor) watching a progress counter is needed, as all three engines do with a
    watcher thread.
11. **Graceful drain on shutdown** (vLLM `shutdown_timeout`; davros waits for the queue). →
    `xtc_app_shutdown(drain_ns, force_ns)` plus `xtc_batch_close(XTC_BATCH_DRAIN)` then
    `XTC_BATCH_CANCEL` (`xtc_app.h:160`).
12. **Data-parallel engines per NUMA node with keyed routing** (vLLM DP + coordinator; SGLang
    DP controller round-robin/total-tokens; sgl-model-gateway cache-aware routing). →
    one group per loop, `xtc_batch_router` keyed by session or prefix hash, loops placed per node
    (`xtc_batch_loop_for_device` is for accelerator devices; CPU NUMA placement of loops needs
    an equivalent — UNVERIFIED whether `xtc_exec` exposes per-loop CPU/NUMA pinning).
13. **Bounded in-flight remote work** (davros tensor RPC to remote layers; KV transfer in
    disaggregated setups). → `xtc_credit` window (`xtc_credit.h`) and `xtc_svr` calls.
14. **Async KV tier I/O** (vLLM offload DMA alongside compute; SGLang HiCache prefetch). →
    `xtc_aio` reads/writes for disk-tier blocks, request `BLOCKED` until resident.
15. **Accelerators later**: the fence-wait bridge (`xtc_accel_wait_fence`, `EXEC_FENCE`) matches
    how vLLM/SGLang/TRT wait on CUDA events; not needed for the CPU engine.

---

## 10. Items marked UNVERIFIED

- Whether llama.cpp at Ollama's pin `b12177` matches the server code read at `7d7f0287530b`.
- Whether TensorRT-LLM still ships the C++ `Executor` class (not found in headers).
- vLLM Medusa support (no references found).
- Restart behaviour in LMDeploy and TensorRT-LLM beyond detection (none found).
- Ollama OpenAI-compat logprobs (doc and code disagree).
- llama.cpp `--split-mode tensor` maturity.
- LMDeploy request priority API (TurboMind orders by arrival `unique_id`; no user priority found).
- Per-tenant fairness in any engine beyond vLLM `cache_salt` isolation.
- libxtc per-loop CPU/NUMA pinning for CPU-side DP placement.

---

## 11. The 2026-12-10 refresh: each engine at its latest tag

Each entry lists what the tag's tree or documentation says, with the citation behind each cell
of §6.1 and §6.2. "N" in a cell means a grep of the tree found nothing; it is not a claim that
the feature is absent from every branch or plugin.

### 11.1 vLLM 0.35.0 (`vllm@0.35`, 2026-12-07)

- **Devices**: CUDA, ROCm, Intel XPU, and CPU on x86, Arm, Apple silicon and s390x in the tree;
  Apple GPUs through vLLM-Metal (`docs/getting_started/installation/README.md:3-14`); TPU, Gaudi,
  Spyre, Ascend, Rebellions NPU and others as hardware plugins (`README.md:51`,
  `installation/README.md:16-18`).
- **OS**: GPUs on Linux only; Windows through WSL (`installation/gpu.md:27-31`); macOS CPU is
  "experimental", FP32 and FP16 only (`installation/cpu.apple.inc.md:4-6`).
- **Several devices**: tensor, pipeline, data and prefill context parallel
  (`vllm/config/parallel.py:252-285`), expert parallel (`:308`).
- **Quant formats**: the support table covers AWQ, GPTQ, Marlin, llm-compressor INT8/FP8 W8A8 and
  W4A8, bitsandbytes, DeepSpeedFP and GGUF by GPU generation
  (`docs/features/quantization/README.md:89-99`); NVFP4 and MXFP4 have their own pages
  (`quantization/formats.md:103`, `online.md:25`). GGUF moved to the out-of-tree vllm-gguf-plugin
  and is "highly experimental and under-optimized" (`quantization/gguf.md:4-7`).
- **Models**: the registry has DeepSeek-V4, Gemma 4, Qwen4, GLM-5 (DSA and 5-Next), GPT-OSS,
  Qwen3.5 and Nemotron-H (`vllm/model_executor/models/registry.py:99,113,115,122-124,184,206`); no
  BitNet entry.
- **Speculative decoding**: `ngram`, `draft_model`, `dfly`, `suffix`, `eagle`, `eagle3`, the MTP
  model types (DeepSeek, GLM, Nemotron-H, MiMo, ERNIE, ...), `dflash`, `ngram_gpu`, `dspark`
  (`vllm/config/speculative.py:75-121`).
- **Prefix caching and KV**: on by default, SHA-256 block hashes (`vllm/config/cache.py:271-273`);
  KV dtypes include fp8, nvfp4 and the turboquant and octave formats (`cache.py:44`). The
  OffloadingConnector adds a host tier, multi-tier and file tiers, on CUDA, ROCm and XPU only
  (`docs/features/kv_offloading_usage.md:6-14`).
- **Tool calls and structured output**: 61 registered tool parsers
  (`vllm/tool_parsers/__init__.py:24-277`); structured output through `xgrammar`, `guidance` or
  `outlines` (`vllm/config/structured_outputs.py:10`).
- **API**: `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/embeddings`,
  `/v1/rerank`, `/v1/audio/*`, `/v1/realtime`
  (`vllm/entrypoints/openai/chat_completion/api_router.py:44`, `completion/api_router.py:38`,
  `responses/api_router.py:49`, `pooling/embed/api_router.py:29`,
  `speech_to_text/realtime/api_router.py:17`); Anthropic `/v1/messages` and
  `/v1/messages/count_tokens` (`entrypoints/anthropic/api_router.py:53,91`). No `/api/*` route.

### 11.2 SGLang 1.0.0 (`sgl@1.0`, 2026-11-30)

- **Devices**: hardware back ends `cpu`, `gpu`, `mlx`, `mps`, `musa`, `npu`, `sail`, `xpu`
  (`python/sglang/srt/hardware_backend/`); guides for AMD, Apple (MLX), Ascend, Cambricon, CPU,
  Moore Threads, NVIDIA, Jetson, TPU and XPU (`docs/docs/hardware-platforms/`). The CPU path
  targets Xeons with AMX (`hardware-platforms/cpu_server.mdx:5-6`).
- **Quant formats**: `--quantization` takes awq, fp8, mxfp8, gptq (and Marlin), bitsandbytes,
  gguf, modelopt fp8/fp4, w8a8 int8/fp8, w4afp8, mxfp4, compressed-tensors, quark, mlx q4/q8 and
  more (`srt/arg_groups/choices.py:35-81`); KV dtypes fp8_e4m3/e5m2, mxfp8, bf16, nvfp4,
  fp4_mx_block16 (`:82`).
- **Models**: DeepSeek-V4, Qwen3.5, Qwen4, GLM-5-Next, Gemma 4, GPT-OSS and Nemotron-H model files
  (`srt/models/deepseek_v4.py`, `qwen3_5.py`, `qwen4_exp.py`, `glm5_next.py`, `gemma4_causal.py`,
  `gpt_oss.py`, `nemotron_h.py`); no BitNet file.
- **Speculative decoding**: built-ins EAGLE, EAGLE3, NEXTN (MTP), STANDALONE (a draft model),
  NGRAM, DFLASH, DSPARK, UNO (`srt/arg_groups/fields/spec.py:34`).
- **Prefix caching and KV**: the radix cache is on unless `--disable-radix-cache`
  (`srt/arg_groups/fields/memory.py:75`); hybrid models keep recurrent-state checkpoints
  (`docs/docs/advanced_features/hybrid_cache_checkpoints.mdx:4-11`); HiCache's third tier is
  `file`, `fast_file`, `mooncake`, `npu_memcache`, `hf3fs`, `nixl` or `aibrix`
  (`memory.py:161`, `advanced_features/hicache_design.mdx:29`).
- **Tool calls and structured output**: 44 tool-call detectors
  (`srt/function_call/function_call_parser.py:81-128`); grammar back ends `xgrammar`, `outlines`,
  `llguidance` (`choices.py:191`).
- **API**: OpenAI chat, completions, embeddings, responses
  (`srt/entrypoints/http_server.py:646,711,1863-1886`), Anthropic `/v1/messages` and `count_tokens`
  (`:618,2175`), and Ollama's `/api/chat`, `/api/generate`, `/api/tags` and `/api/show`
  (`:2136-2156`; `docs/docs/basic_usage/ollama_api.mdx`).
- **OS**: Linux, and macOS 14 or newer on Apple silicon
  (`docs/docs/get-started/examples.mdx:21-44`).

### 11.3 TensorRT-LLM 1.4.0rc6 (`trt@1.4rc6`, 2026-12-07)

The newest tag is a release candidate; the newest stable tag is v1.3.0 (`git ls-remote`,
2026-12-10). Entries below are from rc6.

- **Devices**: NVIDIA only: Blackwell, Hopper, Ada (L20, L40/L40S) and Ampere (A100)
  (`docs/source/supported-hardware.md:3-7`).
- **OS**: Linux (`docs/source/installation/installation-guide.md:40-53`); "Windows platform support
  is deprecated as of v0.18.0" (`docs/source/release-notes.md:870`).
- **Several devices**: TP, PP, DP, EP, context parallel and wide EP
  (`docs/source/features/parallel-strategy.md:17-42`); disaggregated serving
  (`features/disagg-serving.md`).
- **Quant formats**: NVFP4, MXFP4, FP8 (tensor, block and row scales), FP8 and NVFP4 KV, W4A8 and
  W4A16 AWQ and GPTQ, by model (`features/quantization.md:196-216`). No GGUF (grep of
  `docs/source`).
- **Models**: DeepSeek-V4, GLM-5-Next, Gemma 4, GPT-OSS, Nemotron-H, Qwen3.5 and Qwen4
  (`tensorrt_llm/_torch/models/modeling_deepseekv4.py`, `modeling_glm5_next.py`,
  `modeling_gemma4.py`, `modeling_gpt_oss.py`, `modeling_nemotron_h.py`, `modeling_qwen3_5.py`,
  `modeling_qwen4_exp.py`); no BitNet file.
- **Speculative decoding**: draft/target, EAGLE 3, NGram, MTP, PARD, DFlash, user-provided drafts
  and a suffix-automaton enhancement (`features/speculative-decoding.md:9-328`).
- **Prefix caching and KV**: block reuse on by default
  (`tensorrt_llm/llmapi/llm_args.py:6742-6745`); host offload and a disk tier for KV cache manager
  V2 (prototype) (`features/kvcache.md:380-454`, `release-notes.md` 1.4 notes).
- **Tool calls and structured output**: 18 parser modules (DeepSeek V3/V3.1/V3.2/V4/V4.1, Gemma 4,
  GLM-4/4.7, Inkling, Kimi-K2/K3, MiniMax-M2/M3, Mistral Large 4, Muse Spark, Poolside, Qwen3,
  Qwen3-Coder) (`tensorrt_llm/serve/tool_parser/`); guided decoding with `xgrammar` or
  `llguidance` (`features/guided-decoding.md:5-12`).
- **API**: `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/responses`,
  `/v1/rerank`, images and videos; Anthropic `/v1/messages` and `count_tokens`
  (`tensorrt_llm/serve/openai_server.py:1489-1737`). No `/api/*` route.

### 11.4 LMDeploy 0.18.0 (`lmd@0.18`, 2026-09-28)

- **Devices and OS**: Linux and Windows; NVIDIA Volta to Ada
  (`docs/en/get_started/installation.md:6-12`); Ascend, Cambricon and MetaX have their own guides
  (`docs/en/get_started/ascend`, `camb`, `maca`; `README.md:52`).
- **Several devices**: `--tp` (`docs/en/llm/api_server.md:20`), DeepEP for DeepSeek
  (`README.md:42`), context parallel (`docs/en/advance/context_parallel.md`).
- **Quant formats**: AWQ W4A16 (`README.md:86-88`), W8A8 (`docs/en/quantization/w8a8.md`), FP8 MoE
  and MXFP4 (`README.md:39-40`); KV int4, int8 and TurboQuant (`quantization/kv_quant.md:102`).
  No GGUF (grep of `docs/en`).
- **Models**: DeepSeek-V4, GLM-5 (DSA), GPT-OSS and Qwen3.5 in the PyTorch engine
  (`lmdeploy/pytorch/models/deepseek_v4.py`, `glm_moe_dsa.py`, `gpt_oss.py`, `qwen3_5.py`).
- **Speculative decoding**: `eagle`, `eagle3`, `deepseek_mtp`, `hy3_mtp`, `qwen3_5_mtp`, `dflash`
  (`lmdeploy/cli/utils.py:838`).
- **Prefix caching and KV**: `enable_prefix_caching` defaults to False in both engines
  (`lmdeploy/messages.py:401,565`); host swap blocks (`num_cpu_blocks`, `messages.py:559`).
- **Tool calls and structured output**: 9 parser modules (DeepSeek V3.2/V4, GLM-4.7, InternLM,
  Intern-S2, Kimi-K2, Llama 3, Qwen, Qwen3-Coder) (`lmdeploy/serve/parsers/tool_parser/`);
  structured output in both engines (`docs/en/advance/structed_output.md:4`) through xgrammar
  (`lmdeploy/pytorch/engine/guided_process.py:6`).
- **API**: `/v1/chat/completions`, `/v1/completions`, `/v1/responses`
  (`lmdeploy/serve/openai/responses/serving.py:95`); `/v1/embeddings` answers 400 and is tagged
  unsupported (`serve/openai/endpoints/auxiliary.py:24-28`); Anthropic `/v1/messages` and
  `count_tokens` (`serve/anthropic/endpoints/messages.py:33`, `messages_count_tokens.py:27`).

### 11.5 Ollama 0.40.21 (`oll@0.40.21`, 2026-12-03)

- **Structure**: every GGUF model runs in an upstream `llama-server` subprocess
  (`llm/llama_server.go:1-6`, `llm/server.go:105-106`), at llama.cpp `b12973`
  (`LLAMA_CPP_VERSION`); MLX models run in an MLX runner (`mlxrunner/`), also packaged for CUDA on
  Windows (`docs/windows.mdx:95`).
- **Devices and OS**: NVIDIA, AMD (ROCm v7), Apple Metal and Vulkan (`docs/gpu.mdx:5-165`); Linux,
  macOS and Windows (`docs/linux.mdx`, `macos.mdx`, `windows.mdx`).
- **Speculative decoding**: a draft model, `draft-mtp` and `draft-eagle3` passed to llama-server
  (`llm/llama_server.go:888-904`; `docs/modelfile.mdx:155`); DFlash in the MLX runner
  (`mlxrunner/dflash.go`). No n-gram type is passed (grep of `llm/`).
- **KV**: `OLLAMA_KV_CACHE_TYPE` f16, q8_0 or q4_0 (`docs/faq.mdx:385-395`).
- **Tool calls and structured output**: 24 Go parsers for the models Ollama renders itself
  (`model/parsers/*.go`), llama-server's otherwise; `format` takes `json` or a JSON schema
  (`docs/api.md:52`).
- **API**: Ollama's own `/api/*` (`server/routes.go:2433-2468`), OpenAI chat, completions,
  embeddings, responses and audio (`:2476-2486`), Anthropic `/v1/messages` (`:2489`).

### 11.6 llama.cpp v1.1.1 (`lcpp@1.1.1`, 2026-12-04)

- **Devices**: `ggml/src/` has CPU, BLAS, CUDA, HIP, MUSA, Metal, Vulkan, SYCL, OpenCL, WebGPU,
  CANN, OpenVINO, Hexagon, zDNN, ZenDNN, RPC, VirtGPU, ET (the ET-SoC RISC-V manycore
  accelerator, `docs/backend/ET.md:10-13`) and HRX (AMD RDNA3 to RDNA4, "experimental",
  `docs/build.md:440-442`).
- **NPUs**: Ascend through CANN (`docs/backend/CANN.md:17`), Intel NPU through OpenVINO
  (`docs/backend/OPENVINO.md:6,62`), Qualcomm Hexagon (`docs/build.md:939`).
- **OS**: Windows, macOS and Linux packages (`docs/install.md:3-38`); FreeBSD cases in the CPU code
  (`ggml/src/ggml-cpu/ggml-cpu.c:21,195`).
- **Several devices**: layer split by default, tensor parallel "experimental"
  (`docs/multi-gpu.md:18-95`), `--rpc` (`tools/server/README.md:73`), `--n-cpu-moe` (`:81`).
- **Quant formats**: 45 `ggml_type` values: the k-quants, IQ types, TQ1_0/TQ2_0, MXFP4, NVFP4,
  F8_E4M3, Q1_0 (`ggml/include/ggml.h:219-262`). KV types f32, f16, bf16, f8_e4m3, q8_0, q4_0,
  q4_1, iq4_nl, q5_0, q5_1 (`tools/server/README.md:71`).
- **Models**: DeepSeek-V4, Qwen3.5, Qwen4, GLM-DSA, Gemma 4, GPT-OSS, Nemotron-H and BitNet
  (`src/llama-arch.cpp:45,50,66,92,98,99,105,141`); Ollama's `b12973` has the same entries.
- **Speculative decoding**: `draft-simple`, `draft-eagle3`, `draft-dflash`, `draft-dflash2`,
  `draft-dspark`, `draft-lilicorr`, `draft-mtp`, `ngram-cache`, `ngram-simple`, `ngram-map-k`,
  `ngram-map-k4v`, `ngram-mod` (`docs/speculative.md:290,437`).
- **Prefix caching and KV**: a host prompt cache (`--cache-ram`, 8192 MiB by default), context
  checkpoints (`--ctx-checkpoints`, 32 per slot), `--slot-save-path`
  (`tools/server/README.md:167-232`).
- **Tool calls and structured output**: an auto-parser that derives the format from the chat
  template (`docs/autoparser.md:3`), native formats listed in `docs/function-calling.md:10-21`, and
  MCP tools over stdio (`tools/server/README.md:370`); GBNF and `json_schema`
  (`tools/server/README.md:588-590`), llguidance as a build option (`docs/llguidance.md:3-5`).
- **API**: `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/embeddings`,
  `/v1/rerank`, `/v1/audio/transcriptions`, `/v1/realtime`, Anthropic `/v1/messages` and
  `count_tokens` (`tools/server/server.cpp:184-214`). No `/api/*` route.

### 11.7 nano-vllm 0.2.0 (`nano`, HEAD 2026-04-26)

- A Python library (`class LLM`, `nanovllm/llm.py:4`) with no HTTP server (no HTTP code in the
  tree); "~1,200 lines" with prefix caching, tensor parallelism, torch compilation and CUDA graphs
  (`README.md:15-17`). One model family, Qwen3 (`nanovllm/models/qwen3.py`); KV blocks of 256
  (`nanovllm/config.py:17`); TP up to 8 (`config.py:23`); CUDA through torch, triton and
  flash-attn (`pyproject.toml:15-18`). No quantization, speculation or tool calls (grep).

### 11.8 ds4 (`ds4`, HEAD 2026-12-09)

- **Devices**: Metal first, CUDA (the DGX Spark, multi-GPU), ROCm on Strix Halo
  (`README.md:24-28`); two Macs or two Sparks over RDMA with tensor parallelism (`README.md:42`,
  `docs/DISTRIBUTED.md`, `docs/CUDA_MULTI_GPU.md:39`). macOS and Linux (`Makefile:4`).
- **Models**: DeepSeek V4/V4.1 Flash, V4 PRO, GLM 5.2/5.3/5.3 Flash, Qwen3.8 Flash Next and
  Qwen4-35B-A3B, from ds4's own GGUF files only (`README.md:8-17`).
- **Speculative decoding**: DSpark for DeepSeek Flash, built-in MTP for GLM, Qwen3.8 and Qwen4
  (`docs/SPECULATIVE_DECODING.md:13-107`).
- **KV**: fixed slots with their own KV (`docs/SERVER.md:61`); a disk KV cache across restarts
  (`SERVER.md:111-125`).
- **API**: `/v1/models`, `/v1/chat/completions`, `/v1/responses`, `/v1/completions`, Anthropic
  `/v1/messages`, each with tools and SSE (`docs/SERVER.md:22-43`). No `response_format` in
  `ds4_server.c` (grep).

### 11.9 ik_llama.cpp (`ik`, HEAD 2026-12-10; added in this refresh)

A llama.cpp fork, "last synced in August 2024", that "has diverged substantially from upstream"
(`README.md:7`).

- **Devices**: "The only fully functional and performant compute backends are CPU (AVX2 or
  better, ARM_NEON or better) and CUDA"; ROCm, Vulkan and Metal are not maintained
  (`README.md:12-14`). Windows (`README.md:72`) and Android (`README.md:372`) builds.
- **Several devices**: split mode `graph` for multi-GPU (`README.md:329`), tensor overrides
  (`:374`), RPC (`:364`), a dynamic MoE expert cache (`:169`).
- **Quant formats**: the IQK types (IQ2_K to IQ6_K, with _R4/_R16 repacks), trellis IQ1_KT to
  IQ4_KT, ternary IQ1_BN/IQ2_BN and Q1_0_G128_R8 (`README.md:250-300`); Q8_KV for the KV cache
  (`:376`).
- **Models**: DeepSeek-V4, Qwen3.5, Qwen4, GLM-DSA, Gemma 4, GPT-OSS, Nemotron-H and BitNet
  (`src/llama-arch.cpp:38-101`).
- **Speculative decoding**: draft, DFlash, DSpark, MTP, EAGLE3, five n-gram kinds and suffix
  (`common/common.h:160-172`); MTP for GLM-4.x, GLM 5, Qwen 3.5-3.8, Gemma 4 and Step 3.7
  (`README.md:334`).
- **Prefix caching**: prompt-cache save, restore and a list endpoint (`README.md:365`).
- **API**: `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/responses`,
  Anthropic `/v1/messages` and `count_tokens` (`examples/server/server.cpp:2337-2341`); `/api/tags`
  is only an alias of the model list (`:707,761`); function calls (`README.md:347`); GBNF and
  `json_schema` (`examples/server/README.md:123-128`).

### 11.10 KTransformers 0.7.2 (`kt@0.7.2`, 2026-10-12; added in this refresh)

- **What it is**: CPU-GPU heterogeneous inference and fine-tuning (`README.md:16`); the inference
  half is `kt-kernel`, which serves through SGLang (`kt-kernel/README.md:257-322`). The original
  integrated framework is archived (`README.md:191`).
- **Devices**: CPU expert kernels on AMX (INT4/INT8), AVX-512 (FP8, BF16, RAW INT4), AVX2 and AMD
  BLIS, and a llamafile back end for GGUF (`kt-kernel/README.md:30-45`); hot experts on the GPU and
  cold ones on the CPU (`README.md:92`); NUMA-aware pools (`kt-kernel/README.md:45`); an Ascend NPU
  guide (`README.md:25`); ROCm and XPU guides (`doc/en/ROCm.md`, `doc/en/xpu.md`).
- **OS**: Linux x86-64 wheels (`kt-kernel/README.md:69`).
- **Models**: named in the updates: DeepSeek-V4-Flash, GLM-5, 5.2 and 5.3-Flash, Kimi-K2.5/K2.6,
  MiniMax-M2.5 and M3, Qwen3-Next (`README.md:21-45`); a Qwen3.5 guide (`doc/en/Qwen3.5.md`).
- **Speculative decoding**: DeepSeek-V4-Flash's NextN head as EAGLE in SGLang
  (`doc/en/DeepSeek-V4-Flash.md:191-196`).
- Everything else (prefix cache, parsers, API) is SGLang's, so the matrix says "through SGLang".

### 11.11 mistral.rs 0.9.5 (`mrs@0.9.5`, 2026-10-19; added in this refresh)

- **Devices and OS**: CUDA on Linux (Ampere and newer; Turing is not supported), Metal on macOS,
  CPU on Linux and Windows (`docs/reference/hardware-support.md:10-21`).
- **Several devices**: NCCL tensor parallel, layer mapping, multi-node and a ring back end
  (`docs/guides/perf/distributed-inference.mdx:19-27`); several models in one server
  (`docs/guides/serve/multiple-models.mdx:10`).
- **Quant formats**: in-situ quantization to Q2K..Q8_0 or AFQ
  (`docs/reference/quantization-types.md:22-33`), FP8, NVFP4, MXFP4, HQQ, GPTQ and AWQ (`:101-229`),
  GGUF without the IQ types (`docs/reference/gguf-support.md:103`).
- **Models**: Qwen3.5, Qwen4, Gemma 4 and GPT-OSS
  (`docs/reference/supported-models.md:12,48,52,79`).
- **Speculative decoding**: MTP (Gemma 4 assistant checkpoints, Qwen3.5/3.8 built-in heads) and
  DFlash/DFlash 2 (`docs/guides/perf/speculative-decoding.mdx:58-65`); the engine's
  `SpeculativeConfig` is `Off` or `Mtp` (`mistralrs-core/src/speculative/config.rs:19-22`), so the
  `speculative.toml` draft-model example at the repository root has no matching code path at this
  tag.
- **Prefix caching and KV**: paged attention with prefix caching on CUDA and Metal, off on the CPU
  (`docs/guides/perf/paged-attention.mdx:26`); KV `f8e4m3` (`:135`).
- **Tool calls and structured output**: 10 parsers (`mistralrs-core/src/tools/parsers/`),
  `tools[*].function.strict` constrains arguments to the schema
  (`docs/reference/openai-compatibility.md:32`), MCP client and server
  (`docs/guides/agents/connect-mcp-server.mdx`, `expose-as-mcp.md`); llguidance for JSON schema,
  regex and Lark (`docs/guides/serve/structured-output.mdx:3-8`).
- **API**: OpenAI chat, completions, embeddings, responses, audio and images; Anthropic
  `/v1/messages` and `count_tokens` (`mistralrs-server-core/src/anthropic.rs:1917`,
  `responses.rs:2044`).

### 11.12 ExLlamaV3 1.7.2 (`exl3@1.7.2`, 2026-12-09; added in this refresh)

- **What it is**: an inference library; its server is TabbyAPI, a separate project not read here
  (`README.md:8-17`).
- **Devices and OS**: NVIDIA (CUDA, Linux and Windows, Turing and newer) and AMD (ROCm, Linux, RDNA)
  (`README.md:28-29`); tensor and expert parallel, MoE experts on the CPU with AVX2/AVX-512
  (`README.md:10-11`).
- **Quant formats**: EXL3, a variant of QTIP (`README.md:302-305`); the quant modules are EXL3 and
  FP16 only (`exllamav3/modules/quant/`); 2-8 bit cache quantization (`README.md:10`).
- **Models**: DeepSeek V4, GLM 5.2, Gemma 4, GPT-OSS, NemotronH, Qwen 3.5 and Qwen 3.8-Flash-Next
  (`README.md:230-271`).
- **Speculative decoding**: draft model, MTP, DFlash, n-gram and a hybrid
  (`exllamav3/generator/generator.py:1170-1632`).
- **Prefix caching and KV**: paged KV keyed by chained page hashes, a pinned host tier
  (`generator/cpu_cache.py:16-20`) and a disk tier that also holds recurrent checkpoints
  (`generator/disk_cache.py:265`).
- **Structured output**: llguidance and Formatron filters (`generator/filter/`).

### 11.13 MLX-LM 0.32.2 (`mlx@0.32.2`, 2026-10-16; added in this refresh)

- **Devices and OS**: Apple silicon through MLX (`README.md:4`), macOS and Linux
  (`pyproject.toml:19-20`), with MLX's CUDA and CPU back ends as extras (`pyproject.toml:44-46`).
- **Models**: 137 model files, among them DeepSeek V4.1, GLM-DSA, Qwen3.5, Gemma 4, GPT-OSS,
  Nemotron-H and BitNet (`mlx_lm/models/deepseek_v41.py`, `glm_moe_dsa.py`, `qwen3_5.py`,
  `gemma4.py`, `gpt_oss.py`, `nemotron_h.py`, `bitnet.py`); no Qwen4 file.
- **Quant formats**: MLX's affine quantization, AWQ, GPTQ, DWQ and dynamic quantization
  (`mlx_lm/quant/`); GGUF only as an export (`mlx_lm/gguf.py:263`).
- **Server**: "not recommended for production" (`mlx_lm/SERVER.md:8`); `/v1/chat/completions` and
  `/v1/completions` (`mlx_lm/server.py:1244-1245`); a per-request draft model
  (`SERVER.md:127-130`) turns batching off (`server.py:460`); an LRU prompt cache
  (`server.py:1914`); KV bits (`SERVER.md:33-40`); 14 tool parsers (`mlx_lm/tool_parsers/`); no
  `response_format` (grep); `mx.distributed` (`server.py:331`).

### 11.14 Strata 0.2.31 (`strata@0.2.31`, 2026-12-13; added by row 1-48)

A desktop app, a terminal and a Python server (`terminal/serve/server.py`) in front of a C++/CUDA
engine (`engine/`) that runs one model per process; it is built to run mixture-of-experts models
"that normally run on servers" on a 12-24 GB card (`docs/HOW_IT_WORKS.md:3-4`).

- **Devices and OS**: NVIDIA RTX 20 to 50, AMD RX 6000 (experimental) to 9000 and R9700, Intel Arc
  on Linux, Apple silicon, Strix Halo and the DGX Spark (`README.md:170-178`); CUDA, HIP, SYCL
  (experimental) and Metal backends in one CMake project (`engine/CMakeLists.txt:3-5,30`).
- **Models**: the engine runs only the families its build names: `qwen4exp` (Qwen3.8-Flash-Next and
  its fine-tunes, and Qwen4-35B-A3B in a build of the `q4_lite` geometry) and `qwen35moe`
  (Qwen3.6-35B-A3B), with Hy4-Flash, Inkling 2 Mini and Ling-3.2-Air as separate engines
  (`engine/include/strata/artifact/model_family.hpp:15-31,71`); the kernels are compiled for one
  model shape (`engine/cmake/strata_geometry.cmake:1-12`). A Qwen3, Llama or Gemma GGUF is refused.
- **Formats**: its own `.strata` packs (Qwen4-35B-A3B Compact, Balanced and Ultra,
  `README.md:36-38`), Unsloth's and ISTA-DASLab's GGUFs of those models read in place (a 40-block
  trunk view made of byte slices of the file, `docs/QWEN4_35B.md:17-35`;
  `docs/UNSLOTH_Q4.md:85-100`), NVFP4 routed experts (`docs/NVFP4.md:5-8`).
- **Placement (the core idea)**: the GPU holds attention and DeltaNet, routers, shared experts, the
  head, the MTP layer, the hot part of the KV and an expert cache that fills the rest of VRAM with
  the most-routed experts and adapts to the conversation; RAM holds every expert, and the CPU
  computes the ones the GPU lacks at the same time as the GPU computes its own; the n-gram (PLE)
  table is read from the SSD a few rows per token with unbuffered 4 KiB reads
  (`docs/DETAILS.md:1606-1613`; `engine/include/strata/ngram/ple_reader.hpp:1-15`). The cache is
  sized from measured hit rates (`engine/include/strata/core/expert_cache.hpp:3-21`). Prompt chunks
  up to 8,192 tokens stream the next layer's experts over PCIe while attention runs
  (`docs/DETAILS.md:1618-1620`).
- **CPU pool**: one worker per physical core of the GPU's socket, at most 32 by default; a NUMA
  split of each expert's rows across two nodes (`docs/DETAILS.md:1394-1430`).
- **Speculative decoding**: the model's MTP layer, prompt lookup and a suffix drafter
  (`docs/DETAILS.md:1614-1617`; `engine/src/spec/suffix_drafter.cpp`); DFlash2 opt-in for Qwen4 on
  NVIDIA (`docs/QWEN4_35B.md:297-305`); an Eagle-2 tree on Strix Halo only
  (`engine/src/q4lite/q4_spec.hpp:41-54`). A native pack needs `--spec 2` or more to start
  (`engine/src/program/generate.cpp:6254-6258`).
- **Concurrency**: one request at a time unless `"parallel": N` (`docs/DETAILS.md:707`); N slots
  decode in one verify window, with no MTP drafts in a batch window by default and one admission at
  a time (`docs/BATCHING.md:1-10,668-681`).
- **Prefix caching and KV**: up to 6 checkpoints in RAM per conversation, the system prompt's kept
  (`docs/DETAILS.md:855-862`); session files on disk (`:929-933`); KV `int8` (default), `q4_0`,
  `k8v4`, and a streamed KV with only the read part in VRAM (`:250-254`); 1M context measured
  (`docs/QWEN4_35B.md:73-76`).
- **API**: `/v1/chat/completions`, `/v1/messages`, `/v1/responses` (`docs/DETAILS.md:478-482`); no
  `/v1/completions` or `/v1/embeddings` (grep of `terminal/serve/server.py`);
  `/v1/messages/count_tokens` (`server.py:7920`); structured output is a JSON check after
  generation, not a grammar (`terminal/serve/structured.py:1-8`); vision (`docs/QWEN4_35B.md:197`).

### 11.15 Basalt 0.7.3 (`basalt@0.7.3`, 2026-12-10; added by row 1-48)

A C++/CUDA engine (`basalt`) behind a Python server (`serve/`) for NVIDIA Blackwell only.

- **Devices and OS**: Linux x86-64 (AVX2) and Windows x64 with an sm_120 card, and the sm_121
  integrated GPU of the DGX Spark and RTX Spark; CUDA 13 and cuBLAS (`README.md:20-26`); every path
  but an sm_89 peer card is Blackwell-only (`docs/platforms.md:3-9`); CUDA 13.0 or newer is a
  configure error otherwise (`CMakeLists.txt:76-78`). Several cards in `peer`, `split`, `tensor` or
  `pool` modes (`docs/configuration/gpus.md:12-17`).
- **Models**: Qwen3.8-Flash-Next, DeepSeek-V4.1-Flash, Qwen3.8-27B, Qwen4-35B-A3B, Qwen3.6-35B-A3B,
  Hy4-flash, Inkling 2 Mini, ERNIE-5.5-Flash, Gemma 4 and GLM-5.3-Flash (`README.md:3-4,87-98`).
- **Formats**: one `.basalt` file per model (weights, tokenizer, drafters, vision, metadata;
  `docs/model-file.md:1-11`), converted from GGUF, NVFP4, FP8, BF16 or EXL3 checkpoints by
  `tools/convert/convert.py` (its usage, `tools/convert/convert.py:1-25`); the Qwen4 release pack
  has NVFP4 routed experts rounded with error feedback against expert input statistics, int8 dense
  rows and an IQ4_NL n-gram table (`docs/models/qwen4-35b-a3b.md:16-20`); STQ-Trellis packs of 1.5-4
  bpw (`README.md:102`).
- **Placement**: experts that do not fit VRAM in RAM (`README.md:3-5`), an expert cache of what fits
  after the weights, KV and reserve (`docs/configuration/index.md:146`), a RAM budget hottest first
  (`:134`), the n-gram table read from the SSD or locked in RAM (`:143`); the adaptive tier that
  swaps the most-routed experts into VRAM runs for Flash-Next only
  (`docs/configuration/adaptive.md:1-4`).
- **Speculative decoding**: MTP, DFlash 2, DSpark, DFly2 and an assistant drafter per model
  (`README.md:87-98`); on by default, exact unless `relaxed-drafting`
  (`docs/configuration/index.md:162-176`); prompt lookup (`suffix-draft`, `:172`).
- **Concurrency**: continuous batching after vLLM's v1 scheduler (FCFS, a 2048-token step,
  newest-first preemption) with swap preemption to RAM instead of recompute, a long prompt that
  yields at chunk boundaries to a short one, and bitwise batch invariance when every expert runs on
  one side (`docs/architecture/continuous.md:48-65`); `--max-running N` slots up to 64
  (`docs/running.md:12-21`).
- **Prefix caching and KV**: three checkpoints per slot (`docs/running.md:31-35`), a conversation
  cache in RAM and on disk (`:189-216`); KV `fp16`, `int8`, `nvfp4`, `q4_0`, `k8v4` for Qwen4 and a
  VRAM-resident window with the rest pinned in RAM (`docs/configuration/index.md:121-122`); 1M
  context for Qwen4 (`README.md:92`).
- **API**: `/v1/chat/completions`, `/v1/completions`, `/v1/messages`, `/v1/messages/count_tokens`,
  `/v1/responses`, `/tokenize`, KoboldCpp's `/api/v1/generate` (`serve/handler.py:53-55`); no
  embeddings (`:61-64`); JSON schema enforced by a grammar in the engine
  (`serve/api/structured.py:1`) and GBNF on `/v1/completions` (`serve/handler.py:1392-1395`); vision
  and video (`README.md:106-110`).

### 11.16 What Strata and Basalt do that davros does not, and the reverse

Against davros master `f3175a449` (`R:` = `docs/ROADMAP.md` line there):

| Mechanism | Strata | Basalt | davros |
|---|---|---|---|
| Big MoE on one GPU with experts in RAM | Y: GPU expert cache + CPU experts in parallel (§11.14) | Y: expert cache + experts in RAM (§11.15) | P: `--cpu-moe`/`--n-cpu-moe` on Vulkan and CUDA, but not for Qwen3.5/3.6 or Qwen4 on any GPU (R:111, :164, :186) |
| Expert placement by measured heat, adapting while serving | Y (adaptive tier, `expert_cache.hpp:57-62`) | Flash-Next only | P: `--moe-cache-mib N\|auto` keeps hot experts on the GPU beside the split's host layers, opt-in, its speed not measured (R:1203-1205); not for Qwen3.5/3.6 or Qwen4 |
| CPU and GPU computing experts of one layer at once | Y | Y | P (the MoE split runs host experts beside device layers, R:111) |
| n-gram (PLE) table read from SSD per token | Y | Y | N (read from the mapped GGUF in RAM) |
| NVFP4 weights | Y (Flash-Next experts) | Y (default Qwen4 pack) | N (R:161, :184) |
| DFlash / DFlash 2 drafts | Y (opt-in, NVIDIA) | Y (default on one card) | N; MTP for Qwen4 yes (R:105) |
| 1M context | Y (measured) | Y | N measured (Qwen4 runs past 2048 since 5-203, R:152) |
| Vision | Y (Qwen4, Flash-Next, Qwen3.6) | Y, and video | N (old path only, R:159) |
| Model families | 5, all MoE hybrids, one shape per build | 10 MoE and dense | 60+ families on the CPU (R:139-160) |
| Devices | CUDA, HIP, SYCL, Metal | Blackwell CUDA only | CPU (x86, Arm, RISC-V), Vulkan, CUDA, HIP built, Intel NPU (R:113-114) |
| OS | Windows, Linux, macOS | Linux, Windows | Linux, Windows, macOS (CPU), FreeBSD, illumos (R:117) |
| Structured output | JSON validated after the fact | grammar in the engine | JSON schema, GBNF (R:99) |
| `/v1/completions`, embeddings, rerank, Ollama `/api/*` | N, N, N, N | Y, N, N, N | Y, Y, Y, Y (R:101-104) |
| Ternary / BitNet | N | N | Y (R:116) |
| Multi-LoRA, multi-model, engine restart with HTTP up | N found | N found | Y (R:106-107, :118) |
