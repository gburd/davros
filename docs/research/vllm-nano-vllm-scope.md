# vLLM and nano-vllm: the scope of a serving engine, and what davros must provide

Research date: 2026-11-10. This report extends
[llm-engines-survey.md](llm-engines-survey.md) (2026-11-08, "the survey" below) and
[../design/libxtc-architecture.md](../design/libxtc-architecture.md) ("the design doc"). It does
not repeat their content; where they already cover a point, this report cites the section and
adds only what is new.

The owner's goal for davros is an LLM engine that is useful in its own right and that also
shows what libxtc can do. So this report answers two questions:

- what a serious engine must have, from the minimal complete engine (nano-vllm) to the full
  product (vLLM), and which of those davros has;
- where libxtc's model (supervision, mailboxes, fibers, metering, deterministic simulation,
  tracing) lets davros do something that vLLM's Python/ZeroMQ/asyncio design does not, in a
  form an observer can see.

## Summary

1. nano-vllm's throughput core is seven mechanisms (§1.3). davros has continuous batching,
   decode-first mixed steps (ahead of nano-vllm), logits-only-where-sampled and a cheap
   hand-off. It lacks **paged KV with on-demand growth, preemption by recompute and a
   hash-chained block prefix cache**, and its batched forward refuses MoE, MLA, Qwen3 and
   Mamba models (§1.4).
2. vLLM's scope (§2) is mostly GPU-cluster machinery davros should not copy (disaggregation, EP,
   sleep mode, KV connectors). What users of any OpenAI-compatible server expect, and davros
   lacks, is the API surface: `/v1/completions`, `logprobs`, `n`, `tools`, `json_schema`,
   `stream_options`, `/tokenize`, embeddings, serving histograms (§3.2, §3.4).
3. Benchmark compatibility comes first because it is small: `vllm bench serve` needs
   `/v1/completions` and `stream_options` and nothing else davros lacks (§5.2). Then every
   later change is measured with the same client against llama.cpp and vLLM CPU.
4. davros already has vLLM's "frontend vs engine core" split (vLLM's experimental Rust frontend,
   §2.7), in-process over mailboxes. vLLM's contract on engine failure is "restarting the
   process is the remedy" (`vllm:rust/src/llm/src/lib.rs:78-80`). davros can restart its engine
   with the frontend up (P3, in progress in the working tree); that is the first libxtc result
   to show (§4.1).
5. The strongest differentiator is running the production scheduler under libxtc's
   deterministic simulation with planted bugs (§4.4). No engine surveyed does anything like
   it, and it protects exactly the scheduler rewrite (paged KV, preemption, priorities) davros
   must do next. It needs a sim-safe fake device and deterministic seeds; both are small.
6. Eight libxtc gaps were found, all small to medium (§4.11): supervised children cannot set a
   mailbox watermark or class; `xtc_xsend` is one-way; foreign-thread sends have no trace
   identity; no public `xtc_tail` event; proc names are dropped; no NUMA cpuset query; no sim
   seam for device completions; `xtc_batch` cannot be created after start.
7. The plan delta (§6) adds two Stage 1 items, reshapes P3 and pulls observability and DST
   forward in Stage 2, and splits Stage 3 into testable items with API compatibility first. A
   "first 10" list closes it.

## 0. Sources and citation format

| Tag | Source | Version | Notes |
|---|---|---|---|
| `nano` | `/home/gburd/src/nano-vllm` | `pyproject.toml` version 0.2.0 | No git metadata in the copy. 1 385 lines of Python under `nanovllm/` (1 197 non-blank), plus `bench.py` and `example.py`. All of it was read. |
| `vllm` | `/home/gburd/src/vllm` | read 2026-11-10; `vllm/version.py` falls back to `"dev"`; no usable `.git` | See the note on the copy below. |
| `vllm0` | `/scratch/davros/refs/vllm` | `83630ab85eb2` (2026-11-08 15:03 UTC) | The survey's snapshot, used to tell what changed. |
| `dv` | davros `/home/gburd/ws/davros` | `3bd65cd` (master, 2026-11-09, P1+P2 landed) | |
| `xtc` | libxtc `/home/gburd/ws/libxtc` | `v2.1.1-48-g89462402`; davros pins `v2.1.2` | headers `src/inc/`, docs `docs/` |
| `xtcx` | `/home/gburd/ws/libxtc-examples` | working tree | |

Citations are `tag:path:line`. Anything not checked in source or a primary doc is marked
**UNVERIFIED**.

**Note on the `vllm` copy.** The tree at `/home/gburd/src/vllm` is a unison-synchronised copy
that was mid-transfer when read: 5 545 paths exist only under unison temporary names
(`.unison.<name>.<hash>.unison.tmp`, including whole directories such as
`.unison.vllm.<hash>.unison.tmp/` with 923 files), and every one of those that also has a final
name is byte-identical to it. This report resolves the temporary names to their logical paths
and cites the logical path. After resolution the copy has 8 990 files against 9 022 in `vllm0`;
2 267 files differ, of which 1 337 differ only by a docstring style change (` ``x`` ` → `` `x` ``).
199 files of `vllm0` are absent from the copy, among them `vllm/entrypoints/cli/benchmark/*.py`
(only `__init__.py` is present), `vllm/model_executor/models/{gemma,phi3,stablelm}.py` and most
of `vllm/model_executor/layers/fused_moe/experts/`. Those absences look like an incomplete
transfer, not upstream deletions: `vllm/entrypoints/cli/main.py:43,59,70` still imports
`vllm.entrypoints.cli.benchmark.main`. Where a citation needs one of the missing files, it uses
`vllm0` instead. Whether upstream removed any of them is **UNVERIFIED**. The resolution map and
diff lists are in `/scratch/davros/research-vllm/`.

---

## 1. nano-vllm: the minimal complete engine

### 1.1 Components

| Component | What it does | Where |
|---|---|---|
| `Config` | Defaults: `max_num_batched_tokens` 16384, `max_num_seqs` 512, `max_model_len` 4096 (clamped to the model's `max_position_embeddings`), `gpu_memory_utilization` 0.9, `kvcache_block_size` 256 (must be a multiple of 256), TP 1–8, `enforce_eager` False. | `nano:nanovllm/config.py:7-25` |
| `SamplingParams` | Only `temperature`, `max_tokens` (64), `ignore_eos`. Greedy is refused: `temperature > 1e-10` is asserted. | `nano:nanovllm/sampling_params.py:5-11` |
| `Sequence` | Per-request state: token list, `num_prompt_tokens`, `num_cached_tokens` (KV already computed), `num_scheduled_tokens` (this step), `block_table`, status WAITING/RUNNING/FINISHED. Pickling sends only the last token after prefill, so the per-step IPC to TP workers stays small. | `nano:nanovllm/engine/sequence.py:8-83`, `:72-83` |
| `BlockManager` | Paged KV allocator with prefix caching. `Block{block_id, ref_count, hash, token_ids}`; a FIFO free list; `hash_to_block_id`. A block's hash is xxh64 over (parent hash, token ids), so a hash names the whole prefix up to that block. Only full blocks are hashed (`hash_blocks` after each step; `can_allocate` never matches the last, partial block). A hit is confirmed by comparing token ids (collision check). Freed blocks keep their hash and stay findable until the free list hands them out again, so eviction is oldest-freed-first; a sequence's blocks are freed in reverse, so its tail goes first. | `nano:nanovllm/engine/block_manager.py:8-120`; hash `:35-41`; hit check `:62-73`; reuse of a free cached block `:83-89`; eviction on reuse `:43-51`; reverse free `:94-101`; hashing full blocks `:110-120` |
| Block growth | A running sequence takes one new block only when its length crosses a block boundary (`can_append`/`may_append`). Admission checks only the prompt's blocks, not `max_tokens`. | `nano:nanovllm/engine/block_manager.py:103-108`, `:58-73` |
| `Scheduler` | Two queues. Each step is **either** prefill **or** decode, never both: waiting sequences are admitted FCFS while `max_num_seqs` and the token budget allow, and only the first sequence in a step may be chunked; if any prefill was scheduled the step is a prefill step. Otherwise every running sequence gets one decode token. | `nano:nanovllm/engine/scheduler.py:25-73`; chunking rule `:42`; prefill-only return `:54-55` |
| Preemption | When a decode step needs a block and none is free, the newest running sequence is preempted (blocks freed, back to the front of waiting, recomputed later); if it is the only one, the current one is. | `nano:nanovllm/engine/scheduler.py:57-79` |
| Post-processing | After each step: hash newly full blocks, advance `num_cached_tokens`, append the sampled token unless the prefill chunk was partial, finish on EOS (unless `ignore_eos`) or `max_tokens`, free blocks on finish. | `nano:nanovllm/engine/scheduler.py:81-92` |
| `LLMEngine` | Offline driver: spawns TP worker processes, loads the HF tokenizer, `add_request` tokenizes, `step()` = schedule → run → postprocess, `generate()` loops until both queues are empty and reports prefill and decode tok/s. There is no server, no streaming and no cancellation. | `nano:nanovllm/engine/llm_engine.py:15-90`; `step` `:49-55` |
| `ModelRunner` | Owns the model on one GPU. Warm-up at the maximum batch, then sizes the KV pool from measured free memory: `total × utilization − used − peak + current`, divided by bytes per block. Builds flat input arrays per step: concatenated token ids, positions, `cu_seqlens_q/k` for prefill, a `slot_mapping` (block id × block size + offset for every new token) and padded `block_tables`. | `nano:nanovllm/engine/model_runner.py:15-48`; KV sizing `:103-121`; prefill inputs `:129-170`; decode inputs `:172-188` |
| CUDA graphs | Decode only. One graph per batch size in `[1, 2, 4, 8, 16, 32, …, 512]`, sharing a memory pool; at run time a batch is padded up to the next captured size and the graph replayed. Prefill, eager mode and batches over 512 run eagerly. | `nano:nanovllm/engine/model_runner.py:195-257`; sizes `:234` |
| Tensor parallelism | NCCL process group; rank 0 pickles `(method, args)` into a 1 MiB shared-memory segment and sets an `Event` per worker; workers loop on it. Linear layers: column-parallel (QKV, gate/up) and row-parallel with `all_reduce` (o_proj, down); vocab-parallel embedding with masked `all_reduce`; LM head gathers logits on rank 0. | `nano:nanovllm/engine/model_runner.py:26,41-89`; `nano:nanovllm/layers/linear.py:54-156`; `nano:nanovllm/layers/embed_head.py:9-66` |
| Attention | A Triton kernel writes the step's K/V into the paged cache at `slot_mapping`. Prefill uses `flash_attn_varlen_func` (with `block_table` when part of the prompt came from the prefix cache); decode uses `flash_attn_with_kvcache` with the block table. | `nano:nanovllm/layers/attention.py:10-75` |
| LM head | During prefill only the last position of each sequence is projected to logits. | `nano:nanovllm/layers/embed_head.py:56-66` |
| Sampler | Temperature, softmax, then `argmax(probs / Exp(1))` — exponential-race (Gumbel-max) sampling with no top-k/top-p. `torch.compile`d. | `nano:nanovllm/layers/sampler.py:5-12` |
| Model | Qwen3 only: fused QKV and gate/up projections (`packed_modules_mapping`), QK-norm when there is no QKV bias, RoPE from a precomputed cos/sin table, fused add+RMSNorm, tied embeddings. | `nano:nanovllm/models/qwen3.py:14-216`; `nano:nanovllm/layers/{layernorm,rotary_embedding,activation}.py` |
| Loader | Iterates safetensors, maps checkpoint names onto packed parameters through each parameter's `weight_loader`, which also slices for TP. | `nano:nanovllm/utils/loader.py:12-28` |
| Step context | A module-global `Context` carries per-step attention metadata to the layers. | `nano:nanovllm/utils/context.py` |

### 1.2 The measured claim and what it depends on

The README reports, on an RTX 4070 Laptop (8 GB) with Qwen3-0.6B, 256 sequences, input and
output lengths drawn uniformly from 100–1024: vLLM 133 966 output tokens in 98.37 s
(1 361.84 tok/s), nano-vllm the same tokens in 93.41 s (1 434.13 tok/s) (`nano:README.md`,
"Benchmark"). The vLLM version is not stated (**UNVERIFIED**).

What the number depends on (`nano:bench.py:8-28`):

- **Offline batch.** All 256 requests are queued before the clock starts; there is no arrival
  process, so it measures saturated throughput only, not TTFT, inter-token latency or
  behaviour under a request rate.
- **Output tokens only.** Throughput = sum of `max_tokens` / wall time (`:26-27`). Prompt
  tokens are not counted.
- **`ignore_eos=True`**, so every request produces exactly `max_tokens`.
- **Random prompts** (token ids drawn from 0–10 000, `:17`), so the prefix cache never hits.
- **CUDA graphs on** (`enforce_eager=False`, `:15`), `max_model_len=4096`, temperature 0.6,
  one warm-up request excluded from timing (`:22`).

So the claim is "on one small GPU, for one saturated offline batch without prefix reuse, the
1.4k-line engine matches vLLM". It says nothing about serving. It is still the right reference
for which mechanisms carry throughput.

### 1.3 The smallest set of mechanisms that carries throughput

From what nano-vllm keeps (and everything it leaves out still matches vLLM in §1.2):

1. **Iteration-level (continuous) batching**: sequences join and leave at step boundaries.
2. **Paged KV with on-demand growth**: a sequence holds blocks for the tokens it has, plus one
   block at a time, so the number of concurrent sequences is limited by the tokens actually
   held, not by `prompt + max_tokens` per request.
3. **Preemption by recompute**, so admitting on the prompt alone never deadlocks or OOMs.
4. **One batched forward per step over all rows** of all sequences, with variable-length
   attention over the block tables, so the weights are read once per step.
5. **Logits only where a token is sampled.**
6. **Low host overhead per step** (CUDA graphs for decode).
7. **Hash-chained prefix cache over full blocks**, free when nothing hits.

Tensor parallelism matters only past one device; it is not part of the throughput core.
nano-vllm does without chunked prefill mixed with decode, priorities, structured output, top-p,
streaming, an HTTP API and any failure handling.

### 1.4 davros against that set

| Mechanism | davros | Evidence |
|---|---|---|
| Continuous batching | **Yes**, for models the batched forward supports. | `dv:src/engine/batch_core.c:262-281` |
| Mixed prefill + decode in one step | **Yes, and beyond nano-vllm**: decode rows first, then prompt chunks oldest-first up to `--parallel-batch`, any job may be chunked. nano-vllm alternates prefill-only and decode-only steps. | `dv:src/engine/batch_core.c:192-222`; `nano:nanovllm/engine/scheduler.py:42,54-55` |
| Paged KV, on-demand growth | **No.** Each slot is a whole `RunState` with its own contiguous KV; a job reserves `prompt + max_tokens` positions up front (pages are committed lazily). | `dv:src/engine/batch_core.c:15-22,83-86`; `dv:src/transformer/gen_session.c:267`; `dv:src/core/run_state.c:226` |
| Preemption | **No.** When active jobs hold the budget, a new job waits. | `dv:src/engine/batch_core.c:119-145` |
| One batched forward | **Partial.** Dense GQA models only; MoE, MLA, linear attention, QK-norm (Qwen3), SSM, distributed and Q2_0 Qwen3.5 models are refused and run one request at a time. Weight formats outside the batched-kernel list loop per row (survey §7). | `dv:src/transformer/forward.c:384-390` |
| Logits only where sampled | **Yes** (`row_want`). | `dv:src/engine/batch_core.c:216,242-243` |
| Low per-step overhead | **Yes for the hand-off**: 45 µs mean gap between device jobs, 0.27 % of device busy time at `--parallel 4` (design doc, P1+P2 "As built"). A lone decoding row uses the single-sequence forward. | `dv:src/engine/batch_core.c:225-231` |
| Prefix cache | **Partial.** Per-slot linear `PrefixCache` plus an LRU `PromptStore` of copied K/V rows (dense F32 only); slot chosen by longest match; an idle slot's cache is dropped when memory is needed. No sharing of KV between concurrent requests. | `dv:src/engine/batch_core.c:101-117,96-99`; survey §7 |
| Tensor parallelism | **No** (pipeline split over a blocking TCP RPC only). | survey §7 |
| Sampling | **Beyond nano-vllm**: temperature, top-k, top-p, min-p, penalties, JSON mode, seed. | `dv:src/sampling/`, `dv:src/api/json_parse.c` keys |

Conclusion for davros: of nano-vllm's throughput core it lacks **paged KV with on-demand growth
and preemption** (items 2–3), and **batched forward for its non-dense models** (item 4). Both are
already the top two items of ROADMAP Stage 3; this report keeps them there (§6).

---
## 2. vLLM: the full scope today

The survey §1 already covers vLLM's process model, KV manager, scheduler loop, preemption,
failure detection and back-pressure at `vllm0`. This section is the inventory by area, with
what changed since `vllm0` marked **Δ**. Where nothing is marked, the area is the same in both
trees (checked by diffing the files cited).

**Version.** Neither tree has a version file (`vllm:vllm/version.py:11` falls back to `"dev"`).
The current tree's deprecation warnings name "v0.37.0" as the removal release
(`vllm:vllm/entrypoints/openai/api_server.py:26,53`, `vllm:vllm/entrypoints/openai/run_batch.py:13`)
where `vllm0` said "a future version", and the `lm-format-enforcer` backend is due for removal
in "v0.35.0" (`vllm:vllm/config/structured_outputs.py:27-28`). That places the tree in the
v0.35–v0.36 development line (**UNVERIFIED**).

**What changed in the two days since `vllm0`** (after removing the docstring-style-only diffs):
model work (new `vllm/models/{glm5next,kimi_k3,qwen4_exp}` files), KV-transfer work (a
`mooncake_store` connector, `vllm/distributed/pp_transport/`), a new scheduler option
`max_async_kv_loads_per_step` (`vllm:vllm/config/scheduler.py:90-102`), a rewrite of
`tool_choice` normalisation (empty `tools` → `tool_choice: "none"`, `"auto"` without tools →
`"none"`; `vllm:vllm/entrypoints/openai/chat_completion/protocol.py:982-1013`), removal of a
local prefill-cadence path in the scheduler in favour of per-iteration logging
(`IterationDetails`, `vllm:vllm/v1/core/sched/scheduler.py`, diff against `vllm0`), and a NIXL
guard on the extensible KV cache (`vllm:vllm/config/vllm.py`, diff). None of it changes the
inventory below in a way that matters for davros. The public route set and the 42 Prometheus
metric names are identical in both trees.

### 2.1 API surface

Routes, from the FastAPI routers under `vllm/entrypoints/` (full list with line numbers in
`/scratch/davros/research-vllm/routes.txt`):

| Family | Routes | Where |
|---|---|---|
| Completions | `POST /v1/completions` (also `bench serve`'s default endpoint) | `vllm:vllm/entrypoints/openai/completion/api_router.py:38`; `vllm:vllm/benchmarks/serve.py:1664-1666` |
| Chat | `POST /v1/chat/completions`, `POST /v1/chat/completions/batch` (several conversations in one call) | `vllm:vllm/entrypoints/openai/chat_completion/api_router.py:44,89` |
| Responses | `POST /v1/responses`, `GET /v1/responses/{id}`, `POST /v1/responses/{id}/cancel` | `vllm:vllm/entrypoints/openai/responses/api_router.py:49,80,110` |
| Anthropic / Cohere | `POST /v1/messages`, `/v1/messages/count_tokens`; `/cohere/v2/chat` | `vllm:vllm/entrypoints/anthropic/api_router.py:53,91`; `vllm:vllm/entrypoints/cohere/api_router.py:120` |
| Models | `GET /v1/models` | `vllm:vllm/entrypoints/openai/models/api_router.py:20` |
| Embeddings and pooling | `POST /v1/embeddings`, `/v2/embed`, `/pooling`, `/classify` | `vllm:vllm/entrypoints/pooling/{embed,token_embed,pooling,classify}/api_router.py` |
| Score / rerank | `/score`, `/v1/score`, `/rerank`, `/v1/rerank`, `/v2/rerank`; `/generative_scoring` | `vllm:vllm/entrypoints/pooling/scoring/api_router.py:38-103`; `vllm:vllm/entrypoints/generate/generative_scoring/api_router.py:31` |
| Tokenizer | `POST /tokenize`, `/detokenize`, `GET /tokenizer_info` | `vllm:vllm/entrypoints/serve/tokenize/api_router.py:36,62,90` |
| Audio | `/v1/audio/transcriptions`, `/v1/audio/translations`, websocket `/v1/realtime` | `vllm:vllm/entrypoints/speech_to_text/` |
| Structured "decisions" | `/v1/decisions`, `/v1/systemone` | `vllm:vllm/entrypoints/openai/decisions/api_router.py:25`; `vllm:vllm/entrypoints/generate/structured_decisions/api_router.py:34` |
| Scale-out (opt-in `--enable-scale-out`) | `/v1/{chat/completions,completions,messages,responses}/render`, `/…/derender`, token-in/token-out `POST /inference/v1/generate`, `/inference/v1/abort_requests` | `vllm:vllm/entrypoints/scale_out/`; `vllm:docs/serving/online_serving/renderer.md:3-18` |
| LoRA | `POST /v1/load_lora_adapter`, `/v1/unload_lora_adapter` | `vllm:vllm/entrypoints/serve/lora/api_router.py:63,82` |
| Health and load | `GET /health`, `/load` (in-flight request count), `/version`, `/ping` + `/invocations` (SageMaker), `/kv_event_sources` | `vllm:vllm/entrypoints/serve/instrumentator/{health,basic}.py`; `vllm:vllm/entrypoints/serve/sagemaker/api_router.py:91-99` |
| Metrics | `/metrics` (Prometheus) | `vllm:vllm/entrypoints/serve/instrumentator/metrics.py:66-77` |
| Fault tolerance | `POST /v1/fault_tolerance/apply`, `GET /v1/fault_tolerance/status` | `vllm:vllm/entrypoints/serve/fault_tolerance/api_router.py:39,97` |
| Dev mode (`VLLM_SERVER_DEV_MODE=1`) | `/sleep`, `/wake_up`, `/is_sleeping`, `/release_kv_cache_memory`, `/reset_prefix_cache`, `/reset_mm_cache`, `/reset_encoder_cache`, `/collective_rpc`, `/server_info` | `vllm:vllm/entrypoints/serve/dev/`; `vllm:vllm/envs.py:1541-1544` |
| Operations | `/start_profile`, `/stop_profile`, `/checkpoint/{prepare,restore,status}`, `/scale_elastic_ep` | `vllm:vllm/entrypoints/serve/{profile,checkpoint,elastic_ep}/api_router.py` |
| RL | `/pause`, `/resume`, `/abort_requests`, weight-transfer lifecycle (`/init_weight_transfer_engine`, `/start_weight_update`, `/update_weights`, `/finish_weight_update`, …) | `vllm:vllm/entrypoints/rl/online/api_router.py:31-269` |
| Batch | `vllm run_batch` (OpenAI batch file format, offline) | `vllm:vllm/entrypoints/openai/run_batch.py:11-20` |

**Chat request fields** (`vllm:vllm/entrypoints/openai/chat_completion/protocol.py:240-535`),
grouped:

- OpenAI fields: `messages`, `model`, `frequency_penalty`, `logit_bias`, `logprobs`,
  `top_logprobs`, `max_tokens`/`max_completion_tokens`, `n`, `presence_penalty`,
  `response_format`, `seed`, `stop`, `stream`, `stream_options`, `temperature`, `top_p`,
  `tools`, `tool_choice`, `parallel_tool_calls`, `reasoning_effort`, `user` (`:240-285`).
- Extra sampling: `use_beam_search`, `top_k`, `min_p`, `repetition_penalty`, `length_penalty`,
  `stop_token_ids`, `include_stop_str_in_output`, `ignore_eos`, `min_tokens`,
  `skip_special_tokens`, `truncate_prompt_tokens`, `prompt_logprobs`, `allowed_token_ids`,
  `bad_words`, `watermarking`, `thinking_token_budget`, `include_reasoning` (`:280-323`).
- Template control: `echo`, `add_generation_prompt`, `continue_final_message`,
  `add_special_tokens`, `documents`, `chat_template`, `chat_template_kwargs` (`:327-381`).
- Structured output: `structured_outputs` = one of `json`, `regex`, `choice`, `grammar`,
  `json_object`, `structural_tag` (`:399`; `vllm:vllm/sampling_params.py`, `StructuredOutputsParams`).
- Scheduling and identity: `priority` (lower runs first; error unless the server runs the
  priority policy), `request_id`, `session_id`, `cache_salt` (`:403-428,509`).
- Returns: `return_tokens_as_token_ids`, `return_token_ids`, `return_prompt_text`,
  `return_token_offsets`, `routed_experts`, per-request `metrics` (TTFT, queue time, mean ITL,
  tok/s, behind `--enable-per-request-metrics`, `vllm:docs/features/per_request_metrics.md:26-55`).
- Disaggregation: `kv_transfer_params`, `ec_transfer_params`; free-form `vllm_xargs`.

### 2.2 Scheduling

Same as the survey §1.4 except as noted. Config surface
(`vllm:vllm/config/scheduler.py:27-265`): `max_num_batched_tokens`, `max_num_scheduled_tokens`,
`max_num_seqs`, `max_num_active_seqs`, `max_num_inflight_kv_loads`,
`max_async_kv_loads_per_step` (**Δ**), `long_prefill_token_threshold` (+ adaptive),
`max_num_queued_reqs`/`max_num_queued_tokens` (503 admission control), `enable_chunked_prefill`
(default True, `:160`), `policy` fcfs|priority (`:185`), `scheduler_reserve_full_isl` (True,
`:216`), `watermark` (0.0, `:222`), `prefill_schedule_interval` (1, `:229`),
`cache_aware_admission_window` (0) and `_threshold` (0.5) (`:237-258`), `async_scheduling`
(`:260`), `stream_interval` (`:265`). Structured output: grammar compilation off the step on a
thread pool, requests parked in `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR` (survey §1.4).

On the CPU platform async scheduling is forced off (`vllm:vllm/platforms/cpu.py:347`), CUDA-graph
capture sizes are emptied and compilation is reduced to one Dynamo trace
(`:367-382`), dual-batch overlap is disabled (`:363`).

### 2.3 KV cache

| Mechanism | vLLM | Where |
|---|---|---|
| Paged blocks | default block size resolved per platform; CPU recommends multiples of 32, default 128; CPU MLA forces 16, DeepSeek-V4 CPU 256 | `vllm:vllm/config/cache.py:188`; `vllm:docs/getting_started/installation/cpu.md:302`; `vllm:vllm/platforms/cpu.py:252-313` |
| Prefix caching | on, sha256 chained block hashes; `prefix_match_unit` lets matching be finer than the physical block | `vllm:vllm/config/cache.py:204-215,260-262` |
| Hash in the frontend | the Rust frontend computes prompt block hashes so the engine does not hash long prompts on its input thread; they must be byte-identical to the engine's | `vllm:rust/src/engine-core-client/src/prompt_block_hasher.rs:4-9` |
| Memory sizing | `gpu_memory_utilization` 1.0 with the extensible KV cache, else 0.92; `kv_cache_memory_bytes`; `VLLM_CPU_KVCACHE_SPACE` (GiB) on CPU | `vllm:vllm/config/cache.py:216-227,379-388`; `vllm:docs/getting_started/installation/cpu.md:151` |
| Quantized KV | `cache_dtype` (fp8 families, int8/int4 per token-head, …) | survey §1.1 |
| Offload | `kv_offloading_size`, `kv_offloading_backend`; host tier with `lru`/`arc`; secondary tiers `fs`, `obj` (S3 via NIXL), `p2p`, `kvcr` | `vllm:vllm/config/cache.py:400-406`; `vllm:vllm/v1/kv_offload/{cpu,tiering}/` |
| KV connectors | nixl, mooncake, mooncake_store (**Δ** in the copy), lmcache, flexkv, hf3fs, moriio, umbp, offloading, multi | `vllm:vllm/distributed/kv_transfer/kv_connector/v1/` |
| KV events | `BlockStored{block_hashes, parent_block_hash, token_ids, block_size, lora_id, medium, …}`, `BlockRemoved`, `AllBlocksCleared`, published over ZMQ PUB (`tcp://*:5557`), replay endpoint, buffer 10 000 steps; used by external cache-aware routers | `vllm:vllm/distributed/kv_events.py:31-149,313`; `vllm:vllm/config/kv_events.py:14-47` |
| KV metrics | block lifetime, idle-before-evict, reuse gap (sampled, `kv_cache_metrics_sample` 0.01) | `vllm:vllm/v1/metrics/loggers.py`; `vllm:vllm/config/observability.py:64-69` |

### 2.4 Parallelism, speculative decoding, quantization, LoRA, multimodal

- **Parallelism** (`vllm:vllm/config/parallel.py:149-507`): PP, TP, prefill and decode context
  parallel, DP (+ local), EP with EPLB, elastic EP, dual-batch overlap, executor backend choice,
  `enable_fault_tolerance`. On CPU, each NUMA node is one TP/PP rank and TP = number of NUMA
  nodes is recommended (`vllm:docs/getting_started/installation/cpu.md:203,292`).
- **Speculative decoding** (`vllm:vllm/config/speculative.py:76-122`): `ngram`, `draft_model`,
  `suffix`, `eagle`, `eagle3`, `extract_hidden_states`, MTP variants, `dflash`, `ngram_gpu`,
  `dspark`; rejection methods `standard|synthetic|block|fly`. Dynamic speculation sets the
  number of draft tokens per batch-size range, down to 0 at high concurrency
  (`vllm:docs/features/speculative_decoding/dynamic_speculative_decoding.md:5-25`).
- **Quantization**: AutoAWQ, BitsAndBytes, GPTQModel, Intel Neural Compressor, LLM Compressor
  (FP8 W8A8, INT4 W4A16, INT8 W4A8, INT8 W8A8), ModelOpt, online quantization, Quark, TorchAO,
  quantized KV (`vllm:docs/features/quantization/README.md:10-24`). On CPU only AWQ, GPTQ and
  compressed-tensors INT8 W8A8 (`vllm:docs/getting_started/installation/cpu.md:315-320`). GGUF
  is an out-of-tree plugin (survey §1.1). No ternary kernels (survey §1.1).
- **LoRA** (`vllm:vllm/config/lora.py:33-86`): `max_lora_rank` 16, `max_loras` 1 per batch by
  default, `max_cpu_loras`, MoE LoRA, runtime load/unload routes (§2.1).
- **Multimodal**: image/video/audio inputs, encoder cache, encoder disaggregation
  (`vllm:docs/features/{multimodal_inputs,disagg_encoder}.md`).
- **Structured outputs** backends `auto`, `xgrammar`, `guidance`, `outlines`,
  `lm-format-enforcer` (deprecated) (`vllm:vllm/config/structured_outputs.py:13-28`).
- **Tool and reasoning parsers**: 55 files named `*_tool_parser.py` (63 Python files in
  `vllm/tool_parsers/`) and 43 Python files in `vllm/reasoning/`, the same in both trees. The
  survey's 64 and 44 counted directory entries; neither count is a count of model families.
- **Other request features**: watermarking (Gumbel, `--watermark-config`,
  `vllm:docs/features/watermarking.md:12-20`), batch invariance (beta,
  `vllm:docs/features/batch_invariance.md:3-7`), trace replay (force a token sequence and return
  the model's logprobs for it, for comparing quantizations or train/serve numerics,
  `vllm:docs/serving/online_serving/trace_replay.md:3-10`), prompt embeddings, custom logits
  processors.

### 2.5 Observability

- **Prometheus**: 42 `vllm:*` metrics (`vllm:vllm/v1/metrics/loggers.py`), including
  `time_to_first_token_seconds`, `inter_token_latency_seconds`,
  `request_time_per_output_token_seconds`, `e2e_request_latency_seconds`,
  `request_queue_time_seconds`, `request_prefill_time_seconds`, `request_decode_time_seconds`,
  `num_requests_running`, `num_requests_waiting`, `num_requests_waiting_by_reason`,
  `kv_cache_usage_perc`, `prefix_cache_queries`/`_hits`, `num_preemptions`,
  `iteration_tokens_total`, `admission_rejections`, `kv_block_lifetime_seconds`,
  `engine_sleep_state` (`:626-977` for the main ones).
- **Tracing**: OpenTelemetry, `otlp_traces_endpoint`, `collect_detailed_traces`
  (`vllm:vllm/config/observability.py:40-43`; `vllm:vllm/tracing/otel.py`).
- **Per-request metrics in the response body** (§2.1) and per-request speculative-decoding
  metrics (`vllm:vllm/config/observability.py:52`).

### 2.6 Deployment and lifecycle

- **Sleep mode**: level 1 offloads weights to host RAM and drops KV; level 2 drops weights for
  an in-place update (`vllm:docs/features/sleep_mode.md:19-40`). CUDA, ROCm, XPU only (`:13-14`).
- **Preload**: a per-GPU daemon keeps post-processed weights resident and serves them to a
  restarting engine over CUDA IPC, "cutting restart time from minutes … to seconds"
  (`vllm:docs/features/preload.md:3-23`).
- **Initialized snapshots**: CRIU checkpoint of an initialized engine for faster activation
  (`vllm:docs/features/initialized_snapshots.md:3-11`).
- **Fault tolerance**: off by default; on an engine error the core waits up to
  `engine_recovery_timeout_sec` = 120 for an external `retry` or `scale_down` instruction
  (`vllm:vllm/config/fault_tolerance.py:16-22`; `vllm:vllm/v1/fault_tolerance/utils.py:10`).
  Without it an engine death raises `EngineDeadError` (HTTP 503) and the API server exits
  unless `VLLM_KEEP_ALIVE_ON_ENGINE_DEATH` (`vllm:vllm/v1/engine/core_client.py:620,842`;
  `vllm:vllm/entrypoints/launchers/launcher.py:342`).
- **Kubernetes, production stack, routers**: `vllm:docs/deployment/k8s.md`,
  `vllm:docs/deployment/integrations/{production-stack,llm-d,dynamo,aibrix}.md`.

### 2.7 The Rust frontend

What it is (`vllm:rust/README.md:3-34`): "a Rust drop-in alternative frontend … to rebuild the
northbound serving layer in Rust while still talking to the core Python vLLM engine
process(es) via ZMQ over the existing engine boundary". Experimental, not feature-complete,
off by default (`VLLM_USE_RUST_FRONTEND`, `vllm:vllm/envs.py:1530-1534`).

What it splits out, by crate (`vllm:rust/AGENTS.md:9-21`):

| Crate | Owns |
|---|---|
| `vllm-server` | HTTP (axum) and gRPC routes, DTO validation, responses, error mapping |
| `vllm-chat` | chat template rendering, multimodal inputs, reasoning and tool parsing, response aggregation |
| `vllm-parser` | streaming reasoning and tool-call parsers |
| `vllm-text`, `vllm-tokenizer` | tokenization and incremental detokenization |
| `vllm-llm` | token-in/token-out facade with request timing and metrics |
| `vllm-engine-core-client` | ZMQ transport + MessagePack protocol to the Python `EngineCoreProc`; computes prefix block hashes |
| `vllm-bench`, `vllm-mock-engine` | load client; an engine that emits random tokens, for load-testing the frontend alone |

Why it exists, as far as the tree says:

- The Python frontend's per-request CPU work (tokenization, template rendering,
  detokenization, parsers) competes with the GIL; vLLM already runs `A` API-server processes
  (default = DP size) to spread it (`vllm:docs/design/arch_overview.md:71-125`). The Rust
  frontend moves the same work to native threads. The tree states no measured speedup for the
  server itself (**UNVERIFIED**); for the bench client it states ~7 ms startup and <100 MB at
  1 400 concurrent requests versus "multi-second" startup for Python
  (`vllm:rust/src/bench/README.md:23-30`).
- A clean token-in/token-out engine boundary, so preprocessing can run without a GPU and be
  disaggregated (`render` mode loads only tokenizer and config,
  `vllm:rust/README.md:133-146`; `vllm:docs/serving/online_serving/renderer.md:3-7`).

What it does **not** change: the engine core is still the Python process behind ZMQ, and
failure handling is still detect-and-exit. The facade's health contract says so directly:
health "changes permanently to `false` once this `Llm` fails and can never serve again;
restarting the process is the remedy" (`vllm:rust/src/llm/src/lib.rs:78-80`). Readiness is a
separate, reversible signal (paused, asleep) (`:82-85`;
`vllm:rust/src/engine-core-client/src/client/readiness.rs:4-14`).

**Relevance to davros.** The split is the one davros already has: request procs (parse,
template, tokenize, detokenize, SSE) and one engine proc that owns scheduling. The differences
are that davros's boundary is an in-process mailbox, not ZMQ + MessagePack between processes,
and that davros can restart the engine side while the frontend stays up (§4.1). vLLM's design
principle 7 — "a request field or CLI flag set to a non-default value whose behavior the Rust
frontend does not implement returns a 400 … it is not warned about and ignored"
(`vllm:rust/AGENTS.md:31-40`) — is worth adopting in davros's request parser (§6). It applies
to fields the server knows and does not implement; unknown keys are still accepted, as in the
Python frontend (`vllm:vllm/entrypoints/serve/engine/protocol.py:37-75`).

---
## 3. Tiering for davros

Tiers: **Must** (a serious engine is not credible without it), **Should** (users of vLLM or
llama.cpp servers expect it), **Could** (a differentiator), **Won't (for now)** (GPU-cluster
only, or outside davros's CPU-first + Vulkan/Metal scope). Effort uses the scale of the other
reports: **S** under one engineer-week, **M** one to four weeks, **L** more than a month
(`dv:docs/research/models-and-accelerators.md:43`). "Have" = what davros does today, cited in
§1.4 or the survey §7.

### 3.1 Engine core

| Item | Tier | Effort | Have | Why / depends on |
|---|---|---|---|---|
| Continuous batching, decode-first mixed steps | Must | — | yes (dense models) | nano-vllm §1.3 item 1; davros is ahead of nano-vllm here |
| Batched forward for MoE, MLA, Qwen3 QK-norm, Qwen3.5, Mamba | Must | L | no | these are the models davros advertises; without it they serve one request at a time (`dv:src/transformer/forward.c:384-390`). ROADMAP Stage 3.1 |
| Batched (GEMM) kernels for every weight format and prefill | Must | L | partial | batching pays only if weight traffic is shared (survey §8 item 3). Stage 3.2 |
| Paged KV pool, block table per sequence, on-demand growth | Must | L | no | nano-vllm §1.3 item 2; caps concurrency today. Depends on attention kernels that read through a block table (dense, GQA, MLA, quantized KV). Stage 3.3 |
| Hash-chained prefix cache over full blocks, refcounted, LRU of freed blocks | Must | M | partial (per-slot) | depends on the paged pool; replaces `PrefixCache` + most of `PromptStore`. Hash includes LoRA id and a `cache_salt` |
| Preempt by recompute when blocks run out | Must | S | no | ~20 lines in nano-vllm (`nano:nanovllm/engine/scheduler.py:57-79`); depends on the paged pool |
| Token-budget step (`max_num_batched_tokens`, `max_num_seqs`) with `num_computed_tokens` per request | Must | M | partial (`--parallel-batch` rows, `--parallel` slots) | the vLLM scheduler shape (survey §1.4); keep reserve-up-front as an option (TRT `GUARANTEED_NO_EVICT`) |
| Logits only for sampled rows | Must | — | yes | |
| Per-step overhead budget (no per-step allocation, persistent row buffers) | Must | S | mostly | the CPU analogue of CUDA graphs: plan reuse across steps of equal shape. Measure with the step histogram (§3.4) |
| Sampling on the batch (top-k/p, min-p, penalties, seed) | Must | — | yes | |
| Chunked prefill of any request | Must | — | yes | |
| Priority scheduling (`priority` field, preempt lower) | Should | S | no | needs preemption |
| Cache-aware admission (prefer cached prefixes when KV is tight) | Could | S | partial (`pick_slot`) | vLLM keeps it opt-in (`cache_aware_admission_window` 0) |
| Async scheduling (plan step N+1 while N runs) | Won't (for now) | M | no | vLLM forces it off on CPU (`vllm:vllm/platforms/cpu.py:347`); revisit with a GPU backend, where the device thread already decouples submit from completion |
| Quantized KV (i8/i4) through the paged pool | Should | M | yes (contiguous) | must survive the move to blocks; today prompt snapshots require F32 |
| KV offload of cached blocks to host RAM / disk, async prefetch | Could | M | partial (`--kv-offload` maps the whole cache) | blocks make tiering natural; `xtc_aio` for the disk tier |
| KV events (BlockStored/Removed) for an external router | Could | S | no | only useful with several instances; cheap once blocks are hashed |
| Disaggregated prefill/decode, KV connectors (NIXL, Mooncake, …) | Won't (for now) | L | no | vLLM documents it "DOES NOT improve throughput" (survey §1.1); GPU-cluster scope |
| Speculative decoding, n-gram / suffix, in the server | Should | M | no (draft model in CLI/REPL only) | no extra model; helps code/RAG at low load; needs lookahead slots and rejected-token rollback in the scheduler |
| Speculative decoding, draft model, in the server | Should | M | CLI only (`dv:src/speculative/`) | after n-gram |
| Dynamic speculation length by batch size | Could | S | no | vLLM `num_speculative_tokens_per_batch_size`; CPU batches are small, so this matters |
| EAGLE / MTP / DFlash heads | Could | L | no | model-specific; MTP for DeepSeek-V3 when that model lands |
| Tensor parallel over NUMA nodes | Should | L | no | vLLM CPU and SGLang CPU recommend TP = NUMA nodes (`vllm:docs/getting_started/installation/cpu.md:203`); alternative is one engine per node (DP), which is S–M and comes first |
| DP: one engine per NUMA node + router | Should | M | no | same scheduler, several engine procs; see §4.8 |
| Pipeline parallel across machines | Could | — | yes (blocking TCP RPC) | needs socket timeouts first (design §6 P6) |
| EP, context parallel, elastic EP, EPLB | Won't (for now) | L | no | GPU-cluster scope |
| Multi-LoRA per batch | Should | M | no (one adapter for every slot, `dv:src/engine/batch_core.c:363`) | group rows by adapter first (llama.cpp), segmented GEMM later; adapter id in the block hash |
| LoRA load/unload at runtime | Should | S | no | after multi-LoRA |
| Structured output: JSON schema, regex, choice, GBNF with precomputed token masks | Must | M | JSON object only, O(vocab) per step (`dv:src/sampling/fsm.c:38-50`) | every surveyed engine has it; tool calling depends on it. XGrammar-style mask cache |
| Grammar compile off the step, request parked until ready | Should | S | — | vLLM `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR`; in davros: compile on the blocking pool in the request proc before `ADMIT` |
| Tool-call and reasoning parsers (per model family) | Must | M | no (REPL `/agent` only) | clients (agents, IDEs) require `tools`; start with the families verified today (Qwen2.5, Qwen3; models report §1.1), then Llama 3.x and DeepSeek as they are verified |
| Multimodal batched with text | Could | L | images take the whole engine | |
| Audio (transcription), realtime websocket | Won't (for now) | L | no | no audio models in scope |
| Embeddings / pooling models | Should | M | no | `/v1/embeddings` is in every surveyed engine; needs encoder-only model support (models report §5) |
| Rerank / score | Could | S | no | after embeddings |
| Watermarking | — | — | yes (`/v1/watermark/detect`) | davros already has it; vLLM added Gumbel watermarking (`vllm:docs/features/watermarking.md`) |
| Batch invariance (output independent of batch composition) | Could | M | partly: test asserts batched text == sequential text for 4 requests (`dv:tests/test_engine.c:347-357`) | a cheap differentiator for a CPU engine with deterministic kernels; vLLM's is beta |
| Trace replay (force tokens, return the model's logprobs) | Could | S | no | useful to compare davros against llama.cpp numerically, not just by text |

### 3.2 API surface

| Item | Tier | Effort | Have | Why / depends on |
|---|---|---|---|---|
| `POST /v1/chat/completions` (stream / non-stream) | Must | — | yes | |
| `POST /v1/completions` | Must | S | no | default endpoint of `vllm bench serve` (`vllm:vllm/benchmarks/serve.py:1664-1666`) and of most load tools |
| `stream_options.include_usage` | Must | S | always sends usage in the last chunk (`dv:src/api/sse_stream.c:98-111`) | accept the field; vLLM's bench client sends it on every request (`vllm:vllm/benchmarks/lib/endpoint_request_func.py:235-237,437-439`) |
| `logprobs` / `top_logprobs` | Must | S | computed internally, not exposed | evaluation harnesses and bench `--logprobs` |
| `n` > 1 | Should | S | no (`best_of` returns one) | sampling n sequences sharing the prompt's blocks is the main early use of prefix sharing |
| `tools` / `tool_choice` / `parallel_tool_calls` | Must | M | no | depends on structured output + parsers |
| `response_format` `json_schema` | Must | M | `json_object` only | depends on structured output |
| `stop_token_ids`, `min_tokens`, `logit_bias`, `seed`, `ignore_eos`, `top_k`, `min_p`, `repetition_penalty` | Should | S | most sampling fields yes; no `logit_bias`, `min_tokens`, `stop_token_ids` | |
| Reject a known field set to a value davros does not implement (e.g. `n: 3`, `logprobs: true`, `tools`, `response_format: json_schema`) with 400 | Must | S | unknown and unimplemented keys are both skipped (`skip_value`, `dv:src/api/json_parse.c:186-210,603-604`); `response_format` other than `json_object` silently leaves JSON mode off (`:574-577`) | vLLM Rust frontend principle 7 (`vllm:rust/AGENTS.md:31-40`); a client that asked for a schema and silently got free text has a wrong result. Unknown keys stay ignored, as OpenAI and vLLM's Python frontend do (`extra="allow"`, logged at debug, `vllm:vllm/entrypoints/serve/engine/protocol.py:37-75`) |
| `priority`, `request_id`, `cache_salt`, `session_id` | Should | S | no | `priority` needs priority scheduling |
| Per-request `metrics` in the response (TTFT, queue, ITL) | Could | S | no | vLLM opt-in; cheap once timestamps exist |
| `/v1/models` | Must | — | yes | |
| `/tokenize`, `/detokenize` | Should | S | no | clients count tokens; trivial |
| `/v1/embeddings` | Should | M | no | needs embedding models |
| `/v1/responses` | Should | M | no | newer OpenAI clients; stateful parts (`previous_response_id`) can wait |
| `/v1/messages` (Anthropic) | Could | M | no | Claude-compatible tools (`vllm:docs/serving/integrations/claude_code.md`) |
| `/health` (liveness) and a separate readiness signal | Must | S | `/health` only | vLLM's Rust frontend splits permanent health from reversible readiness (`vllm:rust/src/llm/src/lib.rs:78-85`); davros needs both once the engine restarts (§4.1) |
| `/load` (in-flight count) | Should | S | gauges in `/metrics` only | used by load balancers |
| `/metrics` with serving histograms | Must | S | 5 counters/gauges (`dv:src/api/metrics.c:57-73`) | see §3.4 |
| `/v1/chat/completions/cancel`, `/v1/prompt_cache`, `/v1/config` | — | — | yes (davros-only) | keep |
| LoRA load/unload, sleep/wake, collective RPC, RL weight sync, scale-out render/derender, SageMaker routes, Cohere | Won't (for now) | — | no | no users in davros's scope yet; sleep mode's purpose (free GPU memory) does not apply on CPU |
| `vllm run_batch`-style offline batch file | Could | S | no | a `davros batch` CLI over the same engine; also the nano-vllm throughput benchmark (§5) |

### 3.3 Operations and failure handling

| Item | Tier | Effort | Have | Why / depends on |
|---|---|---|---|---|
| Engine restart with in-flight jobs failed retryably, HTTP side alive | Must (for davros) | M | no (P3) | no surveyed engine restarts its core (survey §6); §4.1 |
| Bounded queue + 429/503 + `Retry-After` | Must | S | 429/503 yes, no `Retry-After` | |
| Token-based admission (reject when prefill backlog exceeds a TTFT target) | Could | S | no | vLLM `max_num_queued_tokens` (`vllm:vllm/config/scheduler.py:131`); needs prefill throughput estimate |
| Hang watchdog on the device thread | Must | S | no | survey §9 item 10; the stall budget cannot see a step that never returns |
| Graceful drain on SIGTERM | Must | — | yes (P1+P2) | |
| Fast restart: weights stay mapped | — | — | yes (process-lifetime weights, design §3.3(h)) | vLLM needed a separate preload daemon to get restarts from minutes to seconds (`vllm:docs/features/preload.md:15-17`) |
| OpenTelemetry traces | Could | M | no | `xtc_trace`/`xtc_tail` cover the in-process part; OTLP export is a separate decision (dependency) |
| Multi-model serving with load on demand (Ollama, llama.cpp router) | Could | L | no | |
| TLS | Won't (v1) | — | no | owner decision 2026-11-08 |
| Sleep mode, CRIU snapshots, Kubernetes operators | Won't (for now) | — | no | GPU memory and cluster scope |

### 3.4 Observability: metrics to add

Keep the existing five `davros_*` names (`dv:src/api/metrics.c:57-73`) and add, matching vLLM's
meaning so dashboards transfer (`vllm:vllm/v1/metrics/loggers.py:626-977`): `davros_time_to_first_token_seconds`,
`davros_inter_token_latency_seconds`, `davros_e2e_request_latency_seconds`,
`davros_request_queue_time_seconds`, `davros_request_prefill_time_seconds`,
`davros_num_requests_running`, `davros_num_requests_waiting`, `davros_kv_cache_usage_ratio`,
`davros_prefix_cache_queries_total` / `_hits_total`, `davros_num_preemptions_total`,
`davros_iteration_tokens` (histogram of tokens per step), `davros_step_seconds`,
`davros_admission_rejections_total`, and the libxtc-specific ones in §4 (`davros_engine_restarts_total`,
`davros_engine_mailbox_depth`, `davros_loop_stalls_total`). `xtc_hist` gives log-linear
buckets with exact max and per-CPU shards (`xtc:src/inc/xtc_stats.h:22-28`); design P5 already
plans the rendering through `xtc_metrics_iterate`.

---
## 4. Where libxtc lets davros do more than vLLM

The question for each candidate: does a libxtc primitive let davros do something that vLLM's
design (asyncio API server + ZMQ/MessagePack + engine-core process + worker processes, or the
Rust frontend over the same ZMQ boundary) does not do, or does only with much more machinery,
and can an observer see the difference? Candidates that do not survive reading libxtc's headers
are listed at the end with the reason.

The comparison baseline, from the survey §1.2 and §2.6 above: vLLM detects engine death and
exits (HTTP 503 `EngineDeadError`, API server exits unless `VLLM_KEEP_ALIVE_ON_ENGINE_DEATH`);
recovery is an external orchestrator's job, optionally through `/v1/fault_tolerance/apply`
with `retry`/`scale_down` within 120 s. The Rust frontend's own contract is "restarting the
process is the remedy" (`vllm:rust/src/llm/src/lib.rs:78-80`). The request queue is unbounded
unless `max_num_queued_reqs`/`max_num_queued_tokens` are set. There is no deterministic
simulation in vLLM's tests (a grep of `vllm/`, `tests/`, `docs/`, `rust/` for "deterministic
simulation", "buggify", "simulation testing" finds nothing; the `tests/v1/determinism/` suite
is about batch-invariant numerics, not scheduling). The closest thing is the Rust
`vllm-mock-engine`, an engine that emits random tokens for frontend load tests
(`vllm:rust/src/mock-engine/README.md:3-6`).

### 4.1 Engine restart with in-flight jobs failed cleanly — keep

- **libxtc feature:** supervisor restart with intensity (`xtc:src/inc/xtc_orc.h:36-92`),
  monitors and DOWN (`xtc:src/inc/xtc_proc.h`), `xtc_atomic_pid_t` for the engine's published
  pid, foreign-thread `xtc_send` from the device thread.
- **State today:** the engine is a PERMANENT child under a ONE_FOR_ONE root with 5 restarts per
  60 s (`dv:src/api/http_server.c:1246-1258`). A request proc that sees the engine's DOWN
  answers 503 "Engine restarted" and deliberately leaks its job, because the device thread may
  still be running it (`dv:src/api/http_server.c:863-872`, marked `shortcut:` there). The
  restart semantics — new engine adopts `EngineResources`, waits for the in-flight
  `STEP_DONE`, fails every job with a retryable error, resets prefix caches — are designed
  (design §3.3(h)) and not built at `3bd65cd` (P3).
- **In progress (uncommitted in the main checkout, seen 2026-11-10 11:10):** the engine's
  tables move into `EngineShared` so a new incarnation finds them; it re-monitors requesters,
  cancels running jobs, waits for the device to go idle, resets the batch core and caches,
  rejects the running jobs with 503 "The engine restarted; retry the request" and keeps queued
  jobs in place; 503 responses carry `Retry-After: 1`; request procs whose engine went DOWN
  wait up to 10 s for the new pid (`engine_wait_restart`) instead of failing; job-list edits
  run inside `xtc_proc_critical_enter/leave`; an `XTC_INJECTION_POINT("davros.engine.device_done")`
  site exists; `EngineShared.restarts` counts incarnations (`git diff` of `src/engine/engine.c`,
  `src/api/http_server.c`). Not yet seen: the counter in `/metrics`, a separate readiness
  endpoint, a machine-readable `retryable` field in the SSE error, a device hang watchdog.
  §6 item 2.3 lists only those remaining parts.
- **What davros would build:** P3 as designed, plus a **retry hint**: a 503 with
  `Retry-After: 1` and an SSE error event `{"error":{"type":"engine_restarted","retryable":true}}`
  so a client library can resubmit. The design's step 4 (reset caches) becomes "drop only the
  blocks the dead step was writing" once KV is paged, because committed full blocks are
  immutable and hashed.
- **What an observer sees:** a demo, `tools/chaos_engine.sh`: 32 streaming clients, then
  `kill -SEGV` is not usable (a fault on the device thread kills the process, design §3.3(a)),
  so the trigger is a test-build injection point that makes the engine proc exit mid-step
  (`XTC_INJECTION_POINT("engine.step_done")`, `xtc:src/inc/xtc_inject.h:85-92`). The client
  log shows N streams end with `engine_restarted`, the next requests succeed within one
  restart, `/health` never fails, the listener never closes the port, and
  `davros_engine_restarts_total` increments. The same experiment against vLLM, from its code
  path and not run here: `EngineDeadError` (503) on every request, then the API server exits
  and the port closes unless `VLLM_KEEP_ALIVE_ON_ENGINE_DEATH` is set (§2.6).
- **Limit to state plainly:** a fault in a kernel (device thread or matmul pool) is not
  containable in-process; it kills davros, and the external manager restarts it. What davros
  restarts in-process is the scheduler, not the compute. Weights stay mapped
  (`dv:src/memory/mapped_file.c:60-61`) so even a full process restart only re-reads page
  cache; vLLM needed a GPU preload daemon to get engine restarts "from minutes … to seconds"
  (`vllm:docs/features/preload.md:15-17`).

### 4.2 Kernel-fault containment by a process boundary — keep, later (Could)

- **libxtc feature:** `xtc_xspawn_entry` + `xtc_xmonitor`: a child process running its own
  libxtc runtime; its crash, including `SIGSEGV`, arrives as a DOWN with kind `SIGNAL`
  (`xtc:src/inc/xtc_xproc.h`, `xtc:src/orc/xproc.c:403-449` decodes the waitpid status into
  kind and reason).
- **What davros would build:** an opt-in `--isolate-engine` mode where the device worker (the
  forward pass) runs in a child process that maps the same GGUF file, with the KV pool in a
  shared mapping. A kernel fault kills the child; the parent's engine proc sees DOWN, fails the
  in-flight step's jobs, and respawns the child. This is the only way to survive a
  segfaulting kernel or driver (relevant once Vulkan/Metal drivers are in the process).
- **Gap (libxtc):** `xtc_xsend` is parent→child only; the child's messages reach "its root
  proc" and nothing carries messages back to a parent pid (`xtc:src/inc/xtc_xproc.h:16-17,130-131,
  161-163`; `xtc:src/orc/xproc.c:110-180` relays only parent frames). A step-completion reply
  needs either that reverse path or a separate `xtc_osproc_call` channel
  (`xtc:src/inc/xtc_osproc.h:159-184`, request/reply framed over the control socket). Also
  `xtc_xspawn_entry` re-execs the binary, so the child reloads the model's mapping (cheap) and
  re-runs calibration (not cheap; must be skipped by a flag). Effort L. Not before P4.

### 4.3 Back-pressure by bounded mailboxes, metering and per-client output caps — keep

- **libxtc feature:** bounded mailboxes with `XTC_E_AGAIN` on full and an optional rising-edge
  watermark callback (`xtc:src/inc/xtc_proc.h:103-123`); `xtc_res` FDS metering on
  `xtc_net_*` (`xtc:src/inc/xtc_res.h:22-29,166-177`); `xtc_send_owned` moves a buffer with no
  copy (`xtc:docs/guide/13-zero-copy.md`).
- **State today:** engine mailbox cap 65 536 (`dv:src/api/http_server.c:1254`); per-job
  unsent-output cap of 1 MiB, after which the job is cancelled (`dv:src/engine/engine.c:22-23,
  77-87,270-285`); a connection counter in the listener (`dv:src/api/http_server.c:1178-1227`);
  strict-FIFO units queue with `--queue-size` and 429. vLLM's per-request output collector
  merges deltas into one pending output when the consumer is behind, with no size cap and no
  cancel (`vllm:vllm/v1/engine/output_processor.py:54-76`).
- **What davros would build:** (a) token-based admission like vLLM's `max_num_queued_tokens`
  but computed by the engine, which knows the prefill backlog and its own prefill rate, so it
  can return 503 with a `Retry-After` derived from its measured prefill rate; (b) the engine's mailbox watermark as a gauge
  and a log line. (c) Switch the connection cap to `xtc_res_attach_net` as the design planned,
  so `xtc_res_rejects(FDS)` is exported.
- **What an observer sees:** a slow-reader test (`tests/e2e_server_io.sh` already has the
  harness): 100 clients that read one byte per second plus 8 normal clients; normal clients'
  ITL p99 stays flat, slow clients are cut at 1 MiB, RSS stays bounded. vLLM under the same
  load buffers per request. A plot of RSS and ITL p99 vs number of slow clients is the
  artefact.
- **Gap (libxtc):** a supervised child cannot set the mailbox watermark or a scheduling class
  at spawn: `xtc_child_spec_t` has only `name, fn, arg, policy, mailbox_cap, loop`
  (`xtc:src/inc/xtc_orc.h:54-64`) and the supervisor copies only `name` and `mailbox_cap` into
  the proc options (`xtc:src/orc/sup.c:209-212`). The engine is a supervised child, so it can
  get neither. Workaround: the engine polls `xtc_proc_mailbox_stats` itself. Upstream fix: add
  `mailbox_watermark_pct/fn/user` and `sched_class` to `xtc_child_spec_t`.

### 4.4 Deterministic simulation of the scheduler — keep; the strongest differentiator

- **libxtc feature:** `xtc_sim_exec_run(exec, seed, max_steps)` runs an executor's loops on one
  thread in a seed-determined order with a virtual clock (`xtc:src/inc/xtc_sim.h:331-344`);
  `xtc_sim_fault_point`, `XTC_SIM_BUGGIFY` (per-run coin per site), `xtc_sim_fault`,
  `xtc_sim_swizzle_enable` (reorder message deliveries), `xtc_sim_sched_pessimal`,
  `xtc_sim_clock_skew`, `xtc_sim_set_consistency_check` (a global invariant checked at
  quiescence), `xtc_sim_state_hash` (replay equality) (`xtc:src/inc/xtc_sim.h:105-415`). The
  determinism guard traps host clocks, environment reads and raw thread ids reached from sim
  code (`xtc:src/os/os_time.c:168`, `os_env.c:68`, `os_thread.c:157`). Planted-bug builds
  (`XTC_DST_BUG(n)`) prove the suite catches a known bug (`xtc:src/inc/xtc_dst_inject.h:1-30`);
  libxtc runs 52+ sim tests per commit and a nightly 100 000-seed swarm
  (`xtc:docs/testing.md`).
- **What blocks running davros's engine under it today:**
  1. The device worker is an OS thread with a mutex and condition variable
     (`dv:src/engine/device_worker.c:32-66`). The sim runs everything on one thread; a foreign
     thread breaks determinism, which is exactly why `xtc_blocking_run` runs inline under sim
     (`xtc:src/ptc/blocking.c:283-291`).
  2. The request procs use kernel sockets (`xtc_proc_wait_fd` on the client fd). The sim backend
     has no kernel poller; fd readiness must be scripted (`xtc:src/io/io_sim.c:8-12`), and
     kernel sockets are "not coverable by design" (`xtc:test/sim/test_sim_stream.c:9-14`).
  3. `gen_session.c` seeds from `time(NULL)` when no seed is given
     (`dv:src/transformer/gen_session.c:240`) and reads `timer_now_us()` for stats (`:434,475`);
     the engine's queue deadlines already use `xtc_clock_mono` (`dv:src/engine/engine.c:343-344,385`),
     which the sim virtualises.
- **What davros would build:** a `--with-io-backend=sim` test build, `tests/sim/test_sim_engine.c`,
  that runs the production `engine.c` unchanged, with:
  - a **sim device**: `DeviceOps` whose `run` is a fiber-side function that advances the
    `BatchCore`-shaped state by one fake step and replies with `xtc_send` after a seeded virtual
    latency (`xtc_proc_sleep` on the virtual clock) — the `device_fake.c` the design already
    planned for P4 (design §6 P4), moved earlier and made sim-safe;
  - **fake request procs** that send `ADMIT`, `CANCEL`, die at seeded points (`xtc_exit_self`),
    or stop reading (mailbox fills);
  - buggify sites in `engine.c` (`XTC_SIM_BUGGIFY("engine.deliver.full")` forces the
    `XTC_E_AGAIN` path in `deliver`, `"engine.grant.defer"` delays grants by one boundary);
  - a consistency check at quiescence: every admitted job received exactly one terminal
    message (DONE or REJECTED) or was freed as an orphan; units in use = 0; no job freed twice;
    FIFO order of grants preserved; no starvation (every whole-engine waiter granted within
    its deadline).
  - planted bugs in davros's own code behind `DAVROS_DST_BUG(n)` (e.g. drop the `grant()` call
    in `cancel_job`, `dv:src/engine/engine.c:366`, which would leave a queued whole-engine job
    stuck) with a script that asserts each is caught within K seeds — the libxtc method applied
    to an LLM scheduler.
- **What an observer sees:** `make check-dst` in davros runs, say, 10 000 seeds of the engine
  with faults and reports zero invariant violations; a planted-bug run prints the failing seed
  and a replay command. No LLM engine surveyed has this (§4 intro). It is also the cheapest way
  to make the coming scheduler changes (paged KV, preemption, priorities) safe: those are
  exactly the "lost job / double free / starvation" bugs DST finds.
- **Scope note:** the sim covers the engine's message protocol and scheduling decisions, not
  the numerics; the forward pass stays on the device thread outside the sim. That is the
  right boundary: vLLM's scheduler tests (`vllm:tests/v1/core/test_scheduler.py`, 177 test
  functions) test the same layer with hand-written schedules.
- **Gap (libxtc):** none blocking; the device abstraction must be davros's. A useful upstream
  addition would be a documented "foreign completion" seam for sim: a way to model a device
  thread's completion as a seeded virtual-time event, since every libxtc GPU example has the
  same waiter-thread shape (design §2.3 #5) and none of it is sim-reachable today (FENCE is
  native-only, `xtc:docs/KNOWN_ISSUES.md:1330-1336`).

### 4.5 Injection points for targeted tests in normal builds — keep (S)

- **libxtc feature:** `XTC_INJECTION_POINT(name)` with attach/detach/wait/wakeup from a test
  thread; when nothing is attached a site is a call that returns after one relaxed atomic load
  (`xtc:src/ptc/inject.c:131-145`); compiled out with `XTC_INJECT_DISABLE`
  (`xtc:src/inc/xtc_inject.h:85-92`).
- **What davros would build:** named points at the engine's decision sites
  (`engine.admit`, `engine.step_done`, `engine.deliver`, `engine.restart.quiesce`) and in the
  device worker (`device.before_run`). P3's `test_engine_restart.c` already plans one
  (design §6 P3). At one call per step or per message the cost is a function call; release builds
  can define `XTC_INJECT_DISABLE` if it ever shows in a profile.
- **What an observer sees:** race tests that pause the engine exactly between "device done" and
  "pieces flushed" and cancel a job there — deterministic, not sleep-based. vLLM's equivalents
  use mocks and monkeypatching (e.g. `vllm:tests/v1/engine/test_inputs_during_step.py:3-23`).

### 4.6 Causal tracing of a request across procs — keep (S), with a gap

- **libxtc feature:** `xtc_trace` records SEND/RECV/SPAWN/EXIT with a hybrid logical clock so
  happens-before is explicit (`xtc:src/inc/xtc_trace.h:1-75`); `xtc_tail` records scheduler and
  message events per instant and spills in the dial9 format for an existing viewer
  (`xtc:src/inc/xtc_tail.h:1-30,294-345`); per-fiber park/resume chains spliced into
  `xtc_dump` (`xtc_trace_causal_*`).
- **What davros would build:** `--trace-requests` (debug builds and an env var): enable
  `xtc_trace` and `xtc_tail(SCHED|MSG)`; `GET /debug/trace?id=chatcmpl-…` returns the request's
  chain: accept → request proc spawn → ADMIT → QUEUED(n) → STARTED → PIECES… → DONE, with the
  device steps it shared. Spill to `<state dir>/traces` on shutdown (design P5).
- **What an observer sees:** a timeline that shows where a slow request spent its time (queue
  vs prefill vs waiting on a slow socket) without adding instrumentation. vLLM's equivalent is
  OpenTelemetry spans around API-server and engine functions (`vllm:vllm/tracing/otel.py`),
  which needs a collector.
- **Gaps (libxtc):**
  1. The device thread is not a proc: `xtc_self()` there is `XTC_PID_NONE`
     (`xtc:src/ptc/proc.c:2026-2029`), so every `STEP_DONE` and every exclusive-job `PIECES`
     sent from it is recorded with an empty sender (`xtc:src/ptc/proc.c:2696-2705`) and the
     causal edge from the step to the request is lost. Upstream fix: let a foreign thread
     register a label/pseudo-pid for tracing (`xtc_thread_set_trace_id`), or let `xtc_send`
     take an explicit `from`.
  2. There is no public way to emit an application event into `xtc_tail` (`__xtc_tail_emit`
     is internal, `xtc:src/inc/xtc_tail.h:347-350`), so step boundaries ("step 1834: 7 decode
     rows, 1 prefill chunk of 96") cannot appear in the same timeline. Upstream fix: a public
     `xtc_tail_mark(kind_name, u64)`.
  3. `xtc_proc_opts_t.name` is documented "optional, for debug" (`xtc:src/inc/xtc_proc.h:102`)
     but `proc.c` never stores it (the spawn path reads only class, mailbox cap, watermark and
     migratable, `xtc:src/ptc/proc.c:1850-1866`) and `xtc_proc_info_t` has no name field
     (`xtc:src/inc/xtc_inspect.h:54-92`), so dumps and inspect output show pids only. With
     hundreds of request procs, "which pid is the engine" matters.

### 4.7 Live introspection and crash dumps — keep (S)

- **libxtc feature:** `xtc_inspect_procs/loops`, `xtc_proc_info` (mailbox depth, peak, drops,
  park reason, whether a kill is deferred by a mask) (`xtc:src/inc/xtc_inspect.h:1-143`);
  `xtc_dump(fd)` and `xtc_crash_handler_install()` (backtrace + every proc's state on
  SIGSEGV/SIGABRT, then re-raise) (`xtc:src/inc/xtc_dump.h:1-83`).
- **What davros would build:** `GET /debug/procs` (auth-gated, loopback only) rendering
  `xtc_inspect_procs` as JSON plus the engine's own view (slots, queued jobs, KV blocks); and
  `xtc_crash_handler_install()` at startup so a crash on the device thread leaves the engine's
  queue state in the log. The engine `STATS` message the design plans (design §3.4 #10) feeds
  the same page.
- **What an observer sees:** `curl /debug/procs` during load shows the engine's mailbox depth,
  each request proc parked on FD or MAILBOX, and which ones are slow readers. A crash log
  contains the scheduler state at the time of the crash. vLLM offers `py-spy`-style stack
  dumps after a 300 s watchdog (survey §1.2).

### 4.8 One engine per NUMA node (data parallel) on one loop — keep (M), with a gap

- **libxtc feature:** several supervised engine procs on one loop, each with its own device
  thread and SIMD pool; a router proc keyed by prefix hash. `xtc_runtime_info` reports NUMA
  node count (`xtc:src/inc/xtc_runtime.h:39-48`).
- **What davros would build:** `--engines N` (default 1; `auto` = NUMA nodes): N engine procs
  under one supervisor, each pinned to a node's cores; a router proc that sends a request to
  the engine whose cache holds its longest prefix (hash of the first full blocks), else the
  least loaded. One engine's restart does not touch the others. This is what vLLM CPU does
  with TP or DP = NUMA nodes and multiple processes (`vllm:docs/getting_started/installation/cpu.md:203,292`),
  but in one process with message passing instead of ZMQ, and with per-engine restart.
- **What an observer sees:** throughput scaling from 1 to 2 sockets on a two-socket host with
  no cross-node memory traffic, and a kill of one engine that halves throughput for one restart
  instead of failing the server.
- **Gap (libxtc):** no public thread-pinning or NUMA-placement API: affinity is internal
  (`__os_thread_set_affinity`, design §3.3(a)) and `xtc_exec` lists "NUMA affinity mode" only
  as a future knob (`xtc:src/inc/xtc_exec.h:76-79`). davros pins its own device and pool
  threads with `pthread_setaffinity_np` (Linux) and `mbind`/first-touch for KV, which is fine
  because those are davros's threads. A public `xtc_numa_node_cpus(node, mask)` topology query
  would avoid a sixth `/proc/cpuinfo` parser (portability audit).

### 4.9 Per-connection fibers instead of asyncio — keep as a measured claim, not a headline

- **libxtc feature:** one proc per connection with a 256 KiB reserved stack, parked on fd or
  mailbox; `xtc_proc_wait_fd` wakes on either (design §2.1).
- **Fact:** davros already does this (P1+P2). The device hand-off costs 45 µs per step, 0.27 %
  of busy time at `--parallel 4` (design P1+P2 "As built"). vLLM's API server runs output
  processing in slices of 128 requests with `await asyncio.sleep(0)` between slices (survey
  §1.2) and needs several API-server processes, or the Rust frontend, to scale the
  per-request CPU work.
- **What an observer sees:** frontend overhead per token at high concurrency, measured with a
  **mock device** (no model) so only the serving path is measured: tokens/s delivered to 1 000
  streaming clients by one davros process on one core vs vLLM's Python frontend and Rust
  frontend each driving `vllm-mock-engine` (`vllm:rust/src/mock-engine/README.md:3-21`). That
  is a fair, model-free comparison of the two frontend designs. Keep the claim to what is
  measured.

### 4.10 Not kept

| Idea | Why not |
|---|---|
| `xtc_batch` as the iteration scheduler | A group cannot be created after the loop's first run (`xtc:src/ptc/batch.c:1624-1625`), so a restarted engine cannot recreate it; strict-FIFO fixed-charge admission cannot express prefix-aware slot choice or block growth (design §3.3(c)). Unchanged. |
| Model compute on fibers / `xtc_blocking_run` per step | design §3.3(a); stacks are 256 KiB and the SIMD pool needs a stable caller. |
| `xtc_tnt` isolates per request | design §3.3(d). |
| Distributed procs (`xtc_xproc`) for multi-node pipeline parallel | `xtc_xproc` is single-host over a socketpair, the "single-host subset of the (unbuilt) distributed design" (`xtc:man/man3/xtc_xproc.3:43-49`), and parent→child only (§4.2). Multi-node PP stays on davros's tensor RPC (with timeouts, design P6) or `xtc_net` framed sockets. |
| `xtc_res` MEM_BYTES for KV memory | meters only `xtc_slab` and `xtc_mctx` (`xtc:src/inc/xtc_res.h:18-21`); KV accounting stays in the engine (design §2.2). With a paged pool the block count is the meter. |
| Zero-copy as a headline | `xtc_send_owned` is already used for pieces (`dv:src/engine/engine.c:51-61`); payloads are tens of bytes per step, where move and copy cost the same (64 B: 0.99×, `xtc:docs/guide/13-zero-copy.md`). It matters only for multimodal payloads. |
| NUMA-aware loops | the I/O loop is not the bottleneck (owner decision: one loop until measured); NUMA placement matters for the device threads (§4.8), which are not loops. |

### 4.11 libxtc gaps and issues found (to raise upstream)

1. `xtc_child_spec_t` cannot set mailbox watermark or scheduling class for a supervised
   child (§4.3). Small API addition.
2. `xtc_xsend` is one-way parent→child; no child→parent messaging (§4.2).
3. Messages sent from a foreign OS thread carry `from = XTC_PID_NONE`, so causal traces break
   at every device-thread hop (§4.6).
4. No public application event for `xtc_tail` (§4.6).
5. `xtc_proc_opts_t.name` is accepted but never stored; inspect/dump cannot show names
   (`xtc:src/inc/xtc_proc.h:102`, `xtc:src/ptc/proc.c:1850-1866`) (§4.6). Small fix.
6. No public CPU/NUMA topology-to-cpuset query or pinning API (§4.8).
7. No sim seam for foreign-thread completions; the GPU-waiter pattern of examples 13/14 and
   davros's device worker are not sim-reachable (§4.4).
8. Still open from the design doc: `xtc_batch_create` after the loop starts (design §7 q9);
   the default supervisor intensity differs between header (3 per 5 s,
   `xtc:src/inc/xtc_orc.h:88-92`) and man page (design §2.3 #8).

---
## 5. Benchmarks that would make the case

### 5.1 What vLLM and nano-vllm measure

- **nano-vllm `bench.py`**: one offline batch, output tokens ÷ wall time (§1.2).
- **`vllm bench serve`** (`vllm:vllm/benchmarks/serve.py`): a client against a running server.
  Per run it reports completed/failed requests, total input/output tokens, request throughput,
  **request goodput** (requests meeting every SLO given with `--goodput ttft:… tpot:… e2el:…`),
  output and total token throughput, and mean/median/std/percentiles of **TTFT**, **TPOT**
  (per request: (latency − TTFT) ÷ (output tokens − 1)), **ITL** (every gap between streamed
  chunks) and **E2EL**, plus peak output tok/s and peak concurrency
  (`:342-373`, TPOT `:654-658`, goodput `:669-692`). Arrival process: `--request-rate`
  (Poisson by default), `--burstiness` (gamma, < 1 burstier), `--ramp-up-strategy linear|exponential`,
  `--max-concurrency`, `--self-timed` traces (`:431-470`). Default endpoint `/v1/completions`
  (`:1664-1666`), streaming with `stream_options.include_usage`
  (`vllm:vllm/benchmarks/lib/endpoint_request_func.py:226-238`); TTFT is the first chunk with
  content, reasoning or a tool call (`:398-413,480-492`). Datasets: `random`, `sharegpt`,
  `burstgpt`, `prefix_repetition` (shared prefixes: 10 prefixes × 256 tokens + 256-token
  suffixes by default), `spec_bench`, `speed_bench`, HF sets, custom, timed traces
  (`vllm:vllm/benchmarks/datasets/datasets.py:555-4577`, prefix defaults `:4196-4201`).
- **`vllm bench throughput` / `latency` / `startup` / `sweep`**: offline throughput (the
  nano-vllm measure), single-batch latency percentiles over 30 iterations, cold/warm startup,
  and parameter sweeps with Pareto plots (`vllm:vllm/benchmarks/{throughput,latency,startup}.py`,
  `vllm:vllm/benchmarks/sweep/`).
- **`vllm-bench` (Rust)**: same metrics and JSON schema, plus steady-state metrics measured
  only while in-flight concurrency is at or above a fraction of `--max-concurrency`
  (`vllm:rust/src/bench/README.md:12-30`, `vllm:rust/src/bench/src/metrics/steady_state.rs:4-8`).
- **llama.cpp**: `llama-batched-bench` (prompt shared or not, B parallel sequences, PP/TG
  sizes) and a k6 SSE script over ShareGPT (`lcpp:tools/batched-bench/README.md`,
  `lcpp:tools/server/bench/README.md`).
- **davros today**: `tools/bench_parallel.py` (burst of C clients, aggregate and per-request
  tok/s, mean/max latency; `dv:tools/bench_parallel.py:1-27`), `tools/regression_bench.sh`
  (CLI tok/s), and the head-to-head sweeps under `benchmark_results/sweep_h2h_*` (single-stream,
  1–4 threads, vs llama.cpp, ik_llama.cpp, bitnet.cpp).

### 5.2 What davros should implement

Do not write a new load client. **Make davros pass `vllm bench serve` unmodified** (needs
`/v1/completions`, `stream_options`, `ignore_eos` (have), usage chunk (have), `logprobs` when
asked) and use it, or the Rust `vllm-bench`, as the client for every engine. Then results are
comparable to published vLLM numbers and to llama.cpp under the same client. Add:

1. `tools/bench_serve.sh`: wraps `vllm bench serve --backend openai` (and `openai-chat`) for
   davros, llama.cpp's `llama-server` and vLLM CPU, with fixed seeds and datasets, writes the
   JSON under `benchmark_results/serve_<date>/`, and records `lscpu`, kernel, governor, model
   hash and binary versions (the existing h2h `meta.json` style).
2. `davros bench throughput` (or `tools/bench_offline.c`): the nano-vllm measure through the
   engine API without HTTP: N requests with random lengths, `ignore_eos`, output tok/s. This
   separates engine throughput from frontend overhead.
3. `tools/bench_frontend.sh`: the model-free frontend comparison of §4.9 (davros with a mock
   device vs vLLM's Python and Rust frontends with `vllm-mock-engine`).
4. `tools/chaos_engine.sh`: the restart demo of §4.1, reporting failed/retried requests, time
   to first success after the fault, and whether the port ever closed.

### 5.3 The runs

| # | Scenario | Client and settings | Metrics | Baselines |
|---|---|---|---|---|
| B1 | Single stream | `bench serve --max-concurrency 1`, random 512 in / 256 out | TTFT, TPOT | llama.cpp `llama-server -np 1`, Ollama, vLLM CPU |
| B2 | Concurrency sweep | `--max-concurrency 1,2,4,8,16,32,64`, random 1024/128 and ShareGPT | output tok/s, TPOT p50/p99, TTFT p99 | llama.cpp `-np` = concurrency with `--cont-batching`, vLLM CPU (`max_num_seqs` default 128) |
| B3 | Request-rate sweep with SLO | Poisson rates up to saturation, `--goodput ttft:2000 tpot:100` (CPU-scale SLOs, to be fixed per model) | goodput vs rate, the knee | same |
| B4 | Shared prefix | `prefix_repetition` dataset | TTFT, prefix hit rate (`/metrics`) | llama.cpp (`--cache-reuse`, slot LCP), vLLM CPU (prefix caching on) |
| B5 | Long context mixed with chat | 4 long prompts (8k) + 32 short chats | short-chat ITL p99 while long prompts prefill (decode-first scheduling) | same |
| B6 | Offline throughput | `davros bench throughput`, nano-vllm's shape (256 requests, 100–1024 in/out) | output tok/s | `vllm bench throughput` on CPU, `llama-batched-bench` |
| B7 | Ternary models | B2 on BitNet b1.58 2B (I2_S) | as B2 | bitnet.cpp, llama.cpp TQ2_0 (vLLM has no ternary kernels) |
| B8 | Fault | `chaos_engine.sh` during B2 at concurrency 32 | failed requests, recovery time, port availability | vLLM CPU with the engine process killed (`kill -9` of `EngineCore`) |
| B9 | Slow clients | 100 slow readers + 8 normal | normal ITL p99, RSS | llama.cpp, vLLM CPU |
| B10 | Frontend only | mock device, 1 000 streams | tokens delivered/s per core | vLLM Python frontend and Rust frontend over `vllm-mock-engine` |

Models: SmolLM2-135M/1.7B (existing h2h baselines), Llama-3.2-3B or Qwen2.5-3B Q4_K_M (needs
the Stage 3 kernels), BitNet b1.58 2B, and one MoE (Qwen3-30B-A3B or DeepSeek-V2-Lite) once
batched MoE lands. Use the same GGUF for davros and llama.cpp; vLLM CPU loads the HF
safetensors of the same model in BF16 (it does not run Q4_K GGUF well; GGUF is an out-of-tree
plugin, survey §1.1) — state this asymmetry in every table.

### 5.4 Hardware (AWS account `melody`, us-east-2)

Quotas given in the brief: 1 600 standard vCPU on-demand, 8 vCPU G-family. Instance choice
follows what each run stresses (memory bandwidth for decode, core count and AMX/BF16 for
prefill, NUMA for B2 at high concurrency):

| Use | Instance | Why |
|---|---|---|
| Primary x86 | `c7i.metal-24xl` or `m7i.metal-24xl` (Sapphire Rapids, 96 vCPU, AMX) | bare metal: the host's NUMA topology, no hypervisor jitter, `perf` counters; AMX is what vLLM CPU and SGLang CPU target, so it is the fair baseline host |
| Two-socket NUMA | `m7i.metal-48xl` (192 vCPU) | B2 at 64+ clients and §4.8 one-engine-per-node |
| AMD | `c7a.metal-48xl` (Zen 4, AVX-512) | vLLM has a Zen path (`zentorch`, `vllm:docs/getting_started/installation/cpu.md:235-241`) |
| ARM | `c8g.metal-24xl` or `c7g.metal` (Graviton) | davros NEON/dotprod kernels; vLLM CPU ARM build |
| Cheap A/B of davros builds | `c7i.4xlarge` VM | relative A/B only, not for published comparisons |
| Vulkan later | `g6.2xlarge` (L4, 8 vCPU fits the G quota) | the first GPU backend; vLLM CUDA as the reference there |

Exact instance availability and prices in us-east-2 were not checked (**UNVERIFIED**). Method:
the `benchmark`, `tune-os-for-benchmark` and `pg-benchmark-rigor` skills (governor, THP,
pinning, A/A noise floor, interleaved runs, STABLE/NOISY verdict); the design doc's rule that
werk (load 60–180 from other jobs) is not a tok/s host still holds.

---
## 6. Plan delta

Additions and changes to `docs/ROADMAP.md` Stages 1–5 and to the design doc's P3–P6, in the
roadmap's order. Ordering principles kept: correctness first; one I/O loop until measured;
Vulkan first GPU. Each item: **tier, effort, depends on, acceptance test**. Items already in the
roadmap are listed only when this report changes them.

### Stage 1 — Correctness (additions)

| # | Item | Tier | Effort | Depends on | Acceptance test |
|---|---|---|---|---|---|
| 1.6 | Reject known-but-unimplemented request fields with 400 (`n` > 1, `logprobs`, `tools`, `response_format.type = json_schema`, `stream_options` keys other than `include_usage`, `logit_bias`), naming the field; unknown keys stay ignored | Must | S | — | new cases in `tests/test_json_parse.c`; `curl` with `response_format: {"type":"json_schema",…}` returns 400 `param=response_format` instead of free text |
| 1.7 | Deterministic seed: when a request has no `seed`, derive it from the request id, not `time(NULL)` (`dv:src/transformer/gen_session.c:240`); report the seed used in the response | Should | S | — | two runs of `tests/test_engine.c` seeded sampling produce identical text with no seed given; prerequisite for 2.5 |

### Stage 2 — libxtc in the server (P3 changes, new P3.5)

| # | Item | Tier | Effort | Depends on | Acceptance test |
|---|---|---|---|---|---|
| 2.3 (P3, changed) | Engine restart as designed (design §3.3(h)) — in progress in the working tree (§4.1) — plus what that work does not yet have: SSE error with a machine-readable `{"error":{"type":"engine_restarted","retryable":true}}`; `/health` = liveness, new `/ready` = engine up and accepting; `davros_engine_restarts_total` exported | Must | M (S for the additions) | P2 (done) | `tests/test_engine_restart.c` (design P3) plus: no LSan leak after a restart with 8 jobs in flight; `/health` 200 throughout; `/ready` 503 only between DOWN and the new engine's first `publish` |
| 2.4 (P3) | Device-thread hang watchdog: the engine arms a deadline per device job (`--step-timeout`, default 300 s, the value vLLM's `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS`, SGLang's watchdog and TRT's hang detector use, survey §1.2–§4.3); on expiry it logs, dumps (`xtc_dump`), marks itself unready and exits non-zero so the external manager restarts the process (a stuck kernel cannot be cancelled) | Must | S | 2.3 | test with a fake device that never returns: the process exits within timeout + 1 s with a dump in the log |
| 2.5 (P3.5, new) | **Deterministic simulation of the engine**: a sim-safe fake device (design P4's `device_fake.c`, moved here, running as a fiber on the virtual clock), fake request procs, buggify sites in `engine.c`, an end-of-run consistency check (exactly one terminal message per admitted job; units return to 0; FIFO grants; no job freed twice; deadlines honoured), `DAVROS_DST_BUG(n)` planted bugs, `make check-dst` building libxtc with `--with-io-backend=sim` | Could (differentiator; becomes Must before the Stage 3 scheduler rewrite) | M | 1.7; libxtc sim build in the Makefile | 1 000 seeds clean in CI, 10 000 nightly; each planted bug caught within 200 seeds by `tools/dst_bug_inject.sh`; a failing seed replays with the same state hash |
| 2.6 (P3) | Injection points at engine decision sites (`engine.admit`, `engine.step_done`, `engine.deliver`, `engine.restart.quiesce`, `device.before_run`) | Should | S | — | the restart test (2.3) and one race test (cancel between `STEP_DONE` and flush) use them; release build: `tools/regression_bench.sh` and `bench_parallel.py` within noise of the build without the sites |
| 2.7 (P5, moved earlier) | Serving metrics of §3.4 (TTFT, ITL, E2E, queue time, running/waiting, KV usage, prefix hits, step time, rows per step, rejections, restarts, engine mailbox depth, loop stalls) via `xtc_hist`/`xtc_gauge` | Must | S | — | `tests/test_metrics.c` extended; `vllm bench serve` TTFT/ITL percentiles agree with the server's histograms within one bucket |
| 2.8 (P5) | `GET /debug/procs` (loopback + API key): `xtc_inspect_procs` + engine `STATS` as JSON; `xtc_crash_handler_install()` at startup | Should | S | — | e2e: under load the engine appears with `mbox_len` and every request proc with its park reason; a forced abort writes the dump to stderr |
| 2.9 (P5) | `--trace-requests`: `xtc_trace` + `xtc_tail(SCHED|MSG)`, `GET /debug/trace?id=…`, dial9 spill on shutdown | Could | S | upstream items U3, U4, U5 for a complete trace | the trace for one streamed request lists ADMIT → STARTED → ≥1 PIECES → DONE in HLC order |

### Stage 3 — Serving features (reordered and expanded)

The roadmap's six items stay; this splits them so each has a test, adds the API items
benchmarks need first, and puts the API compatibility work **before** the kernel work so B1–B4
(§5.3) can start against llama.cpp immediately.

| # | Item | Tier | Effort | Depends on | Acceptance test |
|---|---|---|---|---|---|
| 3.0 (new, first) | Benchmark-client compatibility: `POST /v1/completions` (prompt string or token ids, stream and not), accept `stream_options.include_usage`, `logprobs`/`top_logprobs` on both endpoints, `/tokenize` and `/detokenize` | Must | S | 1.6 | `vllm bench serve --backend openai` and `--backend openai-chat` against davros complete 200 requests with 0 failures; `tests/e2e_completions.sh` |
| 3.0b (new) | `tools/bench_serve.sh` and `benchmark_results/serve_<date>/` with B1–B4 against `llama-server` on the same GGUF | Must | S | 3.0 | one committed result set with `meta.json`, A/A noise floor recorded |
| 3.1 | Batched forward for MoE, MLA, Qwen3 QK-norm, Qwen3.5, Mamba | Must | L | Stage 1.5 (per-RunState scratch) | `tests/test_engine.c` "batched text == sequential text" for each family's fixture; B2 tok/s at concurrency 8 ≥ 2× concurrency 1 for Qwen3-MoE |
| 3.2 | Batched GEMM for every weight format and for prefill | Must | L | — | per-format microbench: weight bytes read per step independent of rows; TTFT for a 2k prompt within 1.5× of llama.cpp on the same host |
| 3.3a | Paged KV pool: fixed-size blocks (start with 16 tokens for MLA, 64 otherwise — measure), per-sequence block table, on-demand growth, attention kernels reading through the table (dense, GQA, MLA, i8/i4 KV) | Must | L | 3.1 for MLA | `test_kv_pool.c` (alloc/free/refcount property tests, Hegel); greedy text identical to contiguous KV for every family; concurrency at fixed RAM ≥ 2× today with `max_tokens` 2048 and actual outputs ~200 |
| 3.3b | Prefix cache over full blocks: chained hash (parent, tokens, LoRA id, `cache_salt`), hash→block map, freed-but-cached blocks kept in LRU order and revived on hit (the nano-vllm design, §1.1); replaces `PrefixCache` and the F32-only `PromptStore` | Must | M | 3.3a | B4 prefix hit rate ≥ 90 % on `prefix_repetition`; TTFT on a hit < 20 % of a miss; works with quantized KV |
| 3.3c | Preemption by recompute (newest running first; FCFS) when no block is free | Must | S | 3.3a | DST (2.5) invariant "every admitted job finishes" with a pool sized for 3 of 8 concurrent jobs; e2e no 5xx under that load |
| 3.4 | API: `n`, `tools`/`tool_choice` with parsers for the loaded families, `response_format.json_schema`, `stop_token_ids`, `min_tokens`, `logit_bias`, `/v1/embeddings` (with an embedding model), `priority`, per-request `metrics` | Must (tools, schema), Should (rest) | M each | 3.5 for schema/tools; models report for embeddings | OpenAI SDK conformance script over each field; BFCL subset for tools (`vllm:vllm/benchmarks/datasets/datasets.py:4362`) |
| 3.5 | Grammar engine: JSON schema, regex, choice, GBNF → token masks with a per-state cache of context-independent tokens (XGrammar method); compile on the blocking pool in the request proc before `ADMIT` | Must | M | — | JSON-mode per-token mask cost < 5 % of step time on a 150k-vocab model (today O(vocab × piece length), `dv:src/sampling/fsm.c:38-50`); `tests/e2e_json_mode.sh` extended to schemas |
| 3.6 | Token-budget scheduler: `--max-batched-tokens`, `--max-seqs`, `num_computed_tokens` per request, running first; `--admission reserve|estimate` (reserve = today, default); token-based 503 with `Retry-After` from the engine's prefill-rate estimate | Must | M | 3.3a, 3.3c | DST invariants hold with both admission modes; B3 goodput with `estimate` ≥ `reserve` at saturation |
| 3.7 | n-gram / suffix speculative decoding in the server, then draft model; lookahead slots and rejected-token rollback in the scheduler; speculation length by batch size, 0 above a threshold | Should | M | 3.6 | greedy text identical with and without speculation; B1 TPOT improves on `spec_bench`; B2 at concurrency 32 not worse than off |
| 3.8 | Multi-LoRA: per-request adapter, rows grouped by adapter, adapter id in the block hash; runtime load/unload | Should | M | 3.3b | two adapters in one batch produce the same text as each alone |
| 3.9 | NUMA: `--engines N` (one engine proc + device thread + pool per node, pinned; router proc by prefix hash, else least loaded); per-engine restart | Should | M | 2.3, 3.3b | B2 on `m7i.metal-48xl`: 2 engines ≥ 1.7× one engine; killing one engine leaves the other serving |
| 3.10 | Reasoning-content parsing (`reasoning` delta for thinking models) and the matching bench TTFT rule | Should | S | 3.4 | `vllm bench serve` TTFT counts reasoning chunks (`vllm:vllm/benchmarks/lib/endpoint_request_func.py:398-413`) |

### Stage 4 — Platforms

No change from this report.

### Stage 5 — Models and backends (P4 changes)

| # | Item | Tier | Effort | Depends on | Acceptance test |
|---|---|---|---|---|---|
| P4 (changed) | The fake device moves to 2.5; P4 keeps the `DeviceOps` fence path and the reentrancy fixes | — | — | 2.5 | as in the design doc |
| 5.x (new, Could) | `--isolate-engine`: device worker in a child process (shared KV mapping, same GGUF mapping), crash → DOWN → respawn; needed before running third-party GPU drivers in-process is trusted | Could | L | upstream U2; P4 | a kernel that segfaults on request N fails only the jobs in that step; the server keeps serving |

### P6 — unchanged, plus

- `davros bench throughput` (offline, nano-vllm shape) and `tools/bench_frontend.sh` (mock
  device vs `vllm-mock-engine`) — Should, S each, after 3.0.
- KV events and a cache-aware multi-instance router — Could, after 3.3b and 3.9.

### Upstream libxtc requests (U-items)

| # | Request | Why davros needs it | Size |
|---|---|---|---|
| U1 | `mailbox_watermark_pct/fn/user` and `sched_class` in `xtc_child_spec_t` (`xtc:src/inc/xtc_orc.h:54-64`, `xtc:src/orc/sup.c:209-212`) | the engine is a supervised child | S |
| U2 | child→parent messages for `xtc_xproc` | 5.x isolation | M |
| U3 | trace identity for foreign OS threads (`from` is `XTC_PID_NONE`, `xtc:src/ptc/proc.c:2696`) | device-thread hops in traces | S |
| U4 | public `xtc_tail_mark()` application event | step boundaries in the timeline | S |
| U5 | store `xtc_proc_opts_t.name` and expose it in `xtc_proc_info_t` | named procs in `/debug/procs` and dumps | S |
| U6 | NUMA topology → cpuset query (and optionally a thread pin helper) | 3.9 without a sixth topology parser | S |
| U7 | a sim seam for foreign-thread completions | device workers (CPU and GPU) under DST | M |
| U8 | `xtc_batch_create` after the loop starts (design §7 q9) | revisit `xtc_batch` for GPU groups | M |

### First 10 things to do, in order

1. **1.6** Reject known-but-unimplemented fields with 400 (S). Stops silent wrong results today.
2. **3.0** `/v1/completions`, `stream_options`, `logprobs`, `/tokenize` (S). Unblocks every
   standard benchmark client.
3. **2.7** Serving histograms in `/metrics` (S). Needed to read any benchmark.
4. **3.0b** `tools/bench_serve.sh` + first B1–B4 results vs `llama-server` on a quiet metal
   host (S). Establishes the baseline every later change is measured against.
5. **2.3 + 2.4** P3 engine restart with the retryable error shape, `/ready`, and the device
   hang watchdog (M). The first visible thing no other engine does.
6. **1.7 + 2.5** Deterministic seeds, then the engine under deterministic simulation with
   planted bugs (M). Lands before the scheduler rewrite it is meant to protect.
7. **3.3a** Paged KV pool (L), with DST invariants and greedy-text equality as the gate.
8. **3.3b + 3.3c** Hash-chained prefix cache over blocks and preemption by recompute (M + S).
   Completes nano-vllm's throughput core (§1.3).
9. **3.1** Batched forward for MoE/MLA/Qwen3 (L), in parallel with 7–8 if staffed (different
   files).
10. **3.5 → 3.4** Grammar engine, then `json_schema` and `tools` (M each). Makes davros usable
    by agent clients.

File U1, U3, U5 upstream alongside item 5; they are small and make the restart and tracing
work cleaner.

---

## 7. UNVERIFIED items

- Whether the 199 files of `vllm0` missing from the current `vllm` copy were removed upstream
  or are a sync gap (benchmark CLI wrappers, `gemma.py`, `phi3.py`, `stablelm.py`,
  `fused_moe/experts/*`). Treated as a sync gap.
- vLLM version of the current tree (inferred v0.35–v0.36 dev from deprecation messages).
- The vLLM version nano-vllm's README benchmark compared against.
- Any measured server-side speedup of vLLM's Rust frontend over the Python frontend (the tree
  states figures only for the Rust bench client).
- AWS instance availability and prices in us-east-2 for the instances in §5.4.
