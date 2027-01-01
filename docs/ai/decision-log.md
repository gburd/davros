# Decision Log — davros

> Timestamped architectural / tooling / workflow / process decisions. Newest first.
> Read at session start. Last updated: 2027-01-01. Entries before 2026-11-08 were written for
> Project Zero and keep its names (`pz`, `PZ_*`, `project-zero`).

### 2027-01-01: release notes are a page of their own (row 1-162)

- A release's notes are `docs/release-notes/<version>.md` with a link to the changelog at the tag,
  not the changelog section (2026-10-21).  The section for v0.3.0 holds over 330,000 characters;
  GitHub refuses a release body over 125,000, so the publish step would have failed after every
  build had passed.  davros's update check also reads at most 2 MiB of the release list
  (`UPDATE_MAX_BODY`), which a few releases with such notes would fill.
- Cutting the section to fit was not taken: it is the record of what changed, and two thirds of it
  would have to go.

### 2026-12-01 — Encrypted inference under FHE is on the plan (owner)

- davros plans serving on fully homomorphically encrypted tokens (ROADMAP Stage 6), in the shape
  of Belfort's Bel-0: the client encrypts token ids under CKKS, the server runs the model and the
  choice of the next token on ciphertexts and returns encrypted tokens, and the server never holds
  a decryption key. A separate path, opt-in per model, for dense models (MoE routing would leak or
  run every expert); plaintext serving is unchanged. It gives confidentiality, not integrity: a
  proof that the server ran the stated model is a later research item. The FHE library goes in a
  dlopen module so the main binary carries no FHE code or licence; the open candidates are
  FIDESlib, Cheddar, HEonGPU (CUDA) and Poulpy (CUDA, HIP, Vulkan), with OpenFHE for the client
  and CPU (docs/research/encrypted-inference.md).
- Order (owner, same day): every planned item of Stages 1 to 5 is finished before any Stage 6 work
  starts, including the design note and the library evaluation.

### 2026-12-01 — `--isolate-engine` implies `--placement single` (owner)

- Under `--placement auto` a host whose CPU beat the GPU in the start-up probe (an AMX Xeon) served
  everything in process, and the isolated device process sat idle: the user asked for isolation and
  got neither isolation nor the GPU. The flag exists to contain the GPU's driver, so the GPU it
  isolates runs every step. `data` and `layers` are refused with it too: the CPU beside a child
  cannot overlap with it while no fence crosses the process boundary (libxtc report 27). Revisit
  (an auto that chooses only among GPU placements) once libxtc passes fds.

### 2026-11-30 — The OTLP exporter is a thread

- The exporter runs on its own thread, not as a proc on the server's loop: `xtc_net_dial_deadline`
  resolves the collector's host name with a synchronous getaddrinfo before its deadline starts,
  so on the loop a slow resolver stalled every request (a 3.9 s lookup made a chat take 3.4 s and
  `/health` 3.7 s). The procs hand it batches; its last flush at shutdown is capped at 2 s.

### 2026-11-30 — `--isolate-engine` step buffers are named only until mapped

- Each device process gets a fresh shared-memory object, unlinked once the child has mapped it,
  plus a start-up sweep of objects whose owner pid is dead, so no exit path (give-up, SIGKILL, a
  crash) leaves one in /dev/shm. A name is needed at all only because libxtc passes no fds
  (report 27).

### 2026-11-24 — libcmc 2.3.1: adopt later

- Re-evaluated against current davros (`/tmp/libcmc-reports/davros-evaluation-2.3.md`): most of the
  1.1.0 blockers are closed, but the stock binary still cannot run under it (threaded processes
  with kernel fds are refused; libxtc's loop wakes through a pipe; libxtc's fibers need sanitizer
  hooks libcmc's race library lacks), so nothing it checks is the shipped binary. With throwaway
  stubs it found two real davros bugs (a stale coordinator blocks the pipeline worker; the disk KV
  store does not sync the directory after a rename). Revisit when its open asks land.

### 2026-11-24 — Owner: track every coverage gap in the plan

- Every capability davros lacks is listed in ROADMAP "What davros does not cover yet" with the
  plan item that adds it; new items 3.20-3.26, 5.13-5.17 and Stage 4 items 5-6. Codeberg CI
  (Stage 4 item 0) is set aside by the owner.

### 2026-11-24 — The fit mode

- The proxy's role and depth priors are fitted to davros's own importance-weighted error
  against LookAtMyQuant's measured KL on SmolLM2-360M; they are a single-model fit, which is why
  Llama-3.2-1B at the Q3_K_M size loses to the stock mix.
- Trellis codes in `--fit` are opt-in: they decode about 2.5x slower; no tensor gets one while
  a GPU is in the run.
- The auto-fit cache is keyed on a budget step (16 between the cheapest and the largest plan),
  not on the plan itself, which would need the proxy's losses (most of the startup time).
- With `--device` and a fixed size, the size is shared between the devices of a split in a
  fixed proportion, not by a joint knapsack.
- Memory plans offer no F16 where Q8_0 fits, so a BF16 source is not rewritten at the same size.

### 2026-11-23 — Trellis codes

- One self-describing GGUF type (`DV_TRELLIS`, 1000) instead of one type per width: LookAtMyQuant's
  published file gives a matrix up to 8 row groups of mixed widths, each with its own table.
- The trellis encoder and decoder build with `-ffp-contract=off`: the encoder matches
  LookAtMyQuant bit for bit and the decoder is batch invariant only without FMA contraction.
- The TR file types apply no llama.cpp `_M`/`_L` bumps; the fit planner chooses widths per tensor.

### 2026-11-23 — Model sources and quantizers

- Every model source is presented as a GGUF-shaped header plus `SrcTensor`s
  (`core/src_tensor.h`), so the loader, tokenizer and quantizer read one shape; an HF
  directory reads as the GGUF llama.cpp's converter writes.
- The pre-tokenizer is named by matching `tokenizer.json`'s whole pipeline against known ones,
  not llama.cpp's token-id hash (which needs the HF tokenizer library); anything else is
  refused rather than approximated.
- The quantizers are llama.cpp's algorithms, byte-identical to `llama-quantize`; `kquant.c` is
  built with `-ffp-contract=off` because `-march=native` FMA fusion changes the bits.

### 2026-11-22 — Disk KV checkpoints

- Checkpoints are keyed by content: a hash of the model file (header plus sampled weight pages),
  its shape and RoPE settings, plus each request's adapter hash and `cache_salt`. Steered
  prompts are not persisted because the steering key is a vector's address.
- The rendered-text prefix match (ds4's) was dropped: once the seam is cut after a special
  token and checked at load it can only find what the token match finds, and doing it
  correctly needs a full tokenization anyway.
- The store is off with device parts until device KV can be read back.
- The REPL is multi-turn by default; `--repl-single-turn` keeps one prompt per line for scripts.

### 2026-11-22 — Owner: fit-to-host quantization is required

- davros quantizes a high-precision model at load to fit the host (ROADMAP 5.12), using
  LookAtMyQuant's method (per-tensor sensitivity, a knapsack under a budget) and its trellis
  codes as new CPU, Vulkan and CUDA kernels. Prerequisites the owner named: a high-precision
  source (safetensors loading, 5.10) and C quantizers for the K-quants. Design:
  `docs/design/fit-quantization.md`.

### 2026-11-22 — The CUDA module

- CUDA is a dlopen module like Vulkan (`davros-cuda.so`, the same `DvBackend` ABI), so the core
  binary links no CUDA library.
- Q8_0 runs on 8-bit activations up to 16 rows and cuBLAS from 17; other types use cuBLAS from 8
  rows, through F16 copies of the weights capped at half the free device memory minus 512 MiB
  (`DAVROS_CU_F16_COPIES_MB` lowers it), so a second part, model or process still fits.
- Prompt attention falls back to the one-row kernel when the device's shared memory is too small
  for the tensor-core kernel (Turing), rather than refusing the GPU: the T4 is the commonest
  cloud GPU.
- CUDA development runs on floki's RTX 3070 Ti with CUDA 12.9 from the nix store; EC2 only for
  datacenter-GPU measurements.

### 2026-11-22 — The SIMD pool and `--engines N`

- The pool keeps its own spin and chunk claims and parks on `xtc_notify`, because `xtc_barrier`
  measured 10x slower (libxtc 21.1). Its poll is 300 us between dispatches, dropping to 50 us for
  1 s after a worker sees its clock jump by more than 200 us (another process took its core).
- `--engines N` stays in with default 1, documented as having no measured gain on one socket;
  NUMA pinning waits for a public affinity call (libxtc 21.2). Each engine gets 1/N of the KV
  budget, and the server refuses to start when an engine cannot hold one whole context.

### 2026-11-22 — Server speculative decoding

- A draft token is kept only when it equals the token the request's own sampler picks there,
  not by the rejection rule, so the text equals decoding without drafts exactly, sampled too.
- `--spec auto` (the default) drafts by prompt lookup on GPU devices and not on the CPU, from
  floki measurements: the GPU gains or ties at every concurrency; on the CPU chat prompts gain
  nothing. `--spec-tokens` is clamped to 8 in the server.
- On a GPU, drafts may grow a step only as far as every kernel stays the one the step runs
  without them (`same_kernel_rows`, backend ABI 7). Full batch invariance was measured at
  about 56% of c16 throughput and rejected.

### 2026-11-22 — Wave 2 serving: TLS, priority, replay, batch

- TLS through `xtc_tls`, linked when pkg-config finds OpenSSL; release binaries ship without it
  (no libssl dependency), and `--version` and `/v1/config` (`tls_available`) say which.
- `priority` is strict with no aging and any client may set it, as in vLLM; no clamp until
  someone needs one.
- Tool-call replay keeps a turn's sampled text, bounded and scoped to the API key; a turn that
  reasoned is left to the chat template (Qwen3 renders earlier reasoning only when the client
  sends it back, DeepSeek V3.1 drops it), at the cost of that turn's cache hit.
- `davros batch` runs the in-process server under a random 256-bit key only its own client
  sends, with config writes off, rather than an AF_UNIX socket: the listener and `conn_io` are
  TCP-only, and a key also works on Windows.
- `cache_salt` goes into a SHA-256, so a tenant cannot pick a salt that collides with another's.

### 2026-11-21 — Wave 1: the CLI on the engine, new families, embeddings, GPU coverage

- Every CLI mode runs on a libxtc app through the server's engine and device worker
  (`cli/cli_app.c`); the duplicate generation loops are deleted. `/agent` keeps BOS at the start
  of its conversation whatever `add_bos_token` says (its pre-engine behaviour), and its token
  budget counts generated tokens only. Ctrl-C is seen between forward passes, so one press
  stops a prefill or `--perplexity` too.
- Gemma, Phi-3 and GPT-OSS use the independent-head-width attention of `qwen3moe_attention.c`.
  LongRoPE picks its factor set from the allocated context, as llama.cpp does, so a comparison
  must use the same `--ctx-size`.
- Embedding requests are exclusive engine jobs, capped at 2048 inputs and 65536 tokens (or the
  context), cancelled when the client hangs up; a server on an encoder model answers 501 to
  text generation. Batching embeddings with other work is open.
- Backend ABI 6: `DvHost.dequant` gives the module the host's dequantizer, so the GPU converts
  the CPU-native quants (Q4_0, Q4_1, Q5_x, Q3_K, Q2_K) to Q8_0 at upload without linking
  gguf_quant.c; Q4_K as the target was rejected because it is exact only for Q4_K sources.
  The Q4_K x8 repack and the VNNI kernels are chosen at run time, so the dist binary has them.
- Backend ABI 5 (`DvPartSpec.mc`); the Vulkan module runs a fence-waiter thread for drivers that
  export no pollable fence (the L4's), and a failed wait fails the step's rows.

### 2026-11-19 — Owner: 256 tokens per batched pass on a GPU; deepseek reasoning stays default

- Unset `--max-batched-tokens` resolves to 256 when `--device` names a GPU and 128 otherwise
  (`args_batch_tokens`). On the RTX 3070 Ti at 16 requests 256 cut the TTFT p99 from 3.5-4.5 s
  to 2.7 s and improved TPOT, for 100-311 MB more VRAM (2026-11-17). An explicit value wins.
- `--reasoning-format deepseek` stays the default (owner): a `<think>` block comes back as
  `reasoning_content`, as llama.cpp and vLLM's reasoning parsers return it.

### 2026-11-19 — The engine's DST runs the real device workers

- libxtc 2.2.0's external completions (`xtc_sim_external_begin/_complete`) give the device
  thread's DONE a seeded virtual time, so the DST runs `device_worker.c` itself instead of a
  function-pointer seam (`EngineDeviceOps`, removed). Device work takes no virtual time; the
  seeded completion delay is the device time.
- Half the runs take the GPU fence path (a pipe made ready by `xtc_sim_fd_ready_at`, the real
  fence waiter parked on it, invariant I9), half the layer pipeline without fences, since
  production runs both (no accel, llvmpipe, macOS take the second).
- A restart closes a fence only when the old waiter reported it signalled (`fence_signalled`);
  a timed-out or failed wait goes to a new waiter, because closing early could reset rows the
  GPU is still writing, and waiting again costs only another wait.
- The DST links an installed sim libxtc prefix (public headers only), so a test cannot reach
  libxtc's internals.

### 2026-11-19 — Diagnostics through libxtc's logger; what stays on stdio

- Diagnostics written on a loop, a device thread or the blocking pool go through one libxtc
  logger (`core/log`: a 1024 x 1024-byte ring, a 5 ms drainer thread, drops counted in
  `davros_log_dropped_total`), with `xtc_logf`'s typed placeholders. An `fprintf` on a loop
  thread blocks every fiber on that loop; a full ring drops a line instead. libxtc's own
  messages use the same logger, so they reach stderr instead of vanishing.
- Output a person must see stays synchronous on stdio: `--help` and usage errors, REPL and CLI
  output, the banner and progress lines, anything printed right before `exit()`, and the model
  loaders, which only `main()` calls before any loop exists. CLI runs (all but `--server` and
  `--rpc-worker`) also write each logger record at once as bare text, so the CLI's stderr and
  the scripts that parse it (`[gen]`) do not change.
- Server lines carry `[<seconds since boot>] LEVEL`; the remaining ~300 `fprintf(stderr)` sites
  are CLI or loader paths, kept by that rule.

### 2026-11-18 — The supervision tree on libxtc 2.2.0

- The supervisor names its children (`reg_name` "engine", "listener") and the app runs its own
  registry reaper, so davros's reaper child and its name-registration retry loop are gone;
  request procs wait for a restarted engine with `xtc_reg_whereis_wait`, not a 2 ms poll.
- A full request mailbox is handled with `xtc_send_notify` and a resend on its ROOM message, one
  notification per job; after a restart every outstanding ref is cleared, since the old
  engine's ROOMs went to the dead pid. The device's DONE waits for room with `xtc_send_wait` to
  the owner pid (the registry-less tests and `--rpc-worker` have no "engine" name); measured
  the same as the old retry loop on the RTX at c16.
- The update and config servers are `xtc_svr_child_main` children of a TEMPORARY "services"
  subtree (10 restarts a minute). libxtc restarts with no backoff (report 19), so a restartable
  subtree would spend its budget, and then the root's, within milliseconds of a crash loop and
  end the server for a broken update check. Each crash and the give-up are logged;
  `davros_services_up` and `davros_services_crashes_total` show the state; after the give-up
  both routes answer 503 at once.
- `EngineShared.pid` stays: test_engine runs the engine with no registry.

### 2026-11-18 — The batch core stays off xtc_batch until libxtc answers report 20

- `--enable-sched-policy`, which `xtc_batch` needs, costs about 2 ns per libxtc loop step with no
  policy set and nothing measurable at the server (GPU c16 366.6 against 366.7 tok/s), so it is
  not the obstacle. `make XTC_SCHED_POLICY=1` builds it.
- The obstacle is the fit: `xtc_batch_recharge`/`xtc_batch_preempt` work only from the group's
  own loop, while davros grows KV and preempts in `plan()` on the device thread; charges add up
  per member while KV blocks are shared by prefix; one op per step while a split model's step
  chains two devices. Moving `plan()` onto the loop would rewire the engine's dispatch, restart
  and hang watchdog for no user-visible gain.
- Rejected: a standalone `xtc_batch` core behind a build flag that production never runs (dead
  code). Revisit when libxtc answers report 20 (asks for cross-thread or deferred
  recharge/preempt, a shared-unit charge, a multi-stage op).

### 2026-11-18 — /metrics histograms are libxtc's

- Every davros distribution is a fixed-bound libxtc `xtc_hist`, rendered with `_bucket`, `_sum`,
  `_count` and help text by `xtc_metrics_write_prometheus` (report 04); `core/hist` and the
  `_p50`/`_p99`/`_max` gauges are gone. Where vLLM has the metric, davros uses vLLM's bounds and
  writes whole-number bounds as `le="1.0"`, so vLLM's dashboards read davros unchanged; davros
  keeps a few lower bounds than vLLM where CPU decode lands.
- davros writes itself only the families it labels (requests by status, rejections by code)
  and the device and placement blocks: libxtc's exposition has no labels.
- A backend module reports measurements through `DvHost` callbacks (`step_gap`), not davros
  structs, so the module still links no libxtc; `DV_BACKEND_ABI` is 4.
- A page that does not fit the buffer is a 500, never a truncated page that silently drops
  libxtc's families.

### 2026-11-18 — Debug views take names from libxtc; fd waits ignore mail

- `/debug/procs` and `/debug/trace` show libxtc's own proc name, label and critical-section
  depth (2.2 `xtc_proc_info_t`, report 03); davros keeps no pid-to-role table. A request proc
  labels itself with its request id once parsed. Device threads `xtc_thread_register` at their
  first job (libxtc records the name only while the tail is on, and the server turns the tail
  on after the device threads start), and the batch core records one "step" tail event per
  batched step with its row count.
- A batched step's DONE still reaches the engine from the device worker's completion fiber, not
  the device thread, so that hop's sender is an unnamed fiber in traces; moving the send onto
  the device thread is not worth a second path for a debug view.
- conn_io's waits pass `XTC_WAIT_FD_ONLY` (report 07): a request proc blocked on a slow client
  no longer wakes per queued message. The listener's accept wait and the chat loop's socket
  wait keep waking for mail, because that is how they hear the shutdown and the engine.

### 2026-11-18 — API: request ids are random; template kwargs follow --no-request-template

- Every request id (`chatcmpl-`, `cmpl-`, `resp-`) is 128 bits from the OS random source
  (getrandom, /dev/urandom, BCryptGenRandom), not the time and a counter: `previous_response_id`
  reads a stored conversation by id alone, so a guessable id let any client read another's.
  A stored response also keeps a SHA-256 of the API key that stored it, and an unknown id or
  another key's id gets 404, as OpenAI answers an unknown response. libxtc's `xtc_rand_u64`
  is not a cryptographic source, so davros reads the OS directly.
- `--no-request-template` refuses `chat_template_kwargs` with a 400 rather than ignoring them:
  a client that sends `enable_thinking: false` expects it to apply. The kwargs that do reach
  the template go through the same control-token neutraliser as messages and tools.
- `--reasoning-format deepseek` (llama.cpp's default) stays the default pending the owner; the
  CHANGELOG lists it under Changed with `--reasoning-format none` for the old content.

### 2026-11-18 — libxtc 2.2.0: pin main before the tag, adopt one report per commit

- The submodule moves from v2.1.2 to libxtc main at `2e2e10b0`, the 2.2.0 line, before 2.2.0
  is tagged: it carries every fix and API davros asked for in reports 01-18, and davros is the
  consumer that will show whether they hold. The pin moves to the v2.2.0 tag when it exists.
  2.1.3 (the LTS) was the alternative: the same fixes with no new API, so none of the
  workarounds could go.
- Each report's adoption is its own commit that deletes the davros workaround it replaces
  (the reaper child, the name-registration retry loop, the restart poll, the delivery timer,
  the svr keeper, davros's histograms, the tuning capture logger, the ASan reclaim exemption,
  the device-ops seam), with the test that covers it.
- `xtc_batch` (report 18) needs `--enable-sched-policy`, which changes every program's run-queue
  path and which libxtc has not measured; davros tries the batch core on it behind an A/B
  before deciding.

### 2026-11-18 — MLA and Mamba batched on per-slot caches, not the KV pool

- DeepSeek-V2's MLA slots keep their latent and k_rope caches per state, addressed without a
  block table, so they stay off the paged pool for now (no shared prefixes, no preemption).
- Mamba's state does not grow with the context, so it has nothing to page; its slots keep the
  conv and SSM state per sequence, and a request's first prompt row resets them.
- `e2e_parallel.sh` skips its block-cache and small-pool checks when `/v1/config` reports
  `kv_block_tokens` 0, instead of failing them for models that do not page.

### 2026-11-17 — Nemotron-H: a sequential Mamba-2 scan; experts used in place

- The Mamba-2 mixer runs its scan one position at a time, not llama.cpp's chunked SSD form:
  in Nemotron-H the in- and out-projections are about 97% of a Mamba layer's work, so the
  chunked form would save little and add a second code path to keep bit-identical.
- NVFP4 (Mamba projections) and IQ2_XXS (routed and shared experts) get fused dot kernels
  against quantized activations, so every expert stays in the mmap; dequantizing them to F32
  would need about 300 GB.
- vLLM runs this model only with b12x kernels on SM12x Blackwell GPUs (it refuses the IQ2
  experts elsewhere: `modelopt_block_quant.py:77`), so the comparison is against llama.cpp on
  the CPU. davros's opening for this model is hardware vLLM refuses.

### 2026-11-17 — Placement: auto never splits a model that fits; the split is probed at full load

- For a model whose weights fit the GPU, auto measures the GPU alone, the CPU alone and both,
  and serves on the fastest. It never splits such a model by layers: by the per-layer cost
  model, a split run one part after the other is never faster than the faster device alone,
  and running both copies at once is what data mode already does.
- For a model that does not fit, the split is chosen from one probe at the step size the
  `--parallel` requests make (capped at 16 rows). Probes at 1 and 4 rows were tried and
  dropped (review F1): they did not change the decision, only the startup time. Re-picking the
  split as the load changes is deferred: each part holds its own KV, so moving layers moves KV.

### 2026-11-17 — Paged KV: block size, preemption order, what stays contiguous

- 16 positions per block: 32 measured the same on decode (34.72 against 34.64 tok/s), and
  smaller blocks share more of a prefix.
- One pool for every `--parallel` slot, sized from the existing KV budget; a request starts
  once its prompt fits instead of reserving prompt plus `max_tokens`.
- When a block runs out, the newest running job not yet planned for the step is preempted
  and recomputed (vLLM's order); `--max-seqs` takes the oldest first. Idle cached blocks are
  bounded by `--prompt-cache-mb`.
- PromptStore stays for sequential serving and contiguous slots. MLA, Qwen3.5, Mamba and device
  parts stay contiguous for now: each keeps its own layout, and moving them is separate work.
  (2026-11-18: Qwen3's QK-norm cache and `--kv-offload` moved onto the pool.)

### 2026-11-16 — Placement: the rules `--placement auto` follows

- One device thread per device (`cpu0`, `gpu0`); the batch core's parts run on their own
  device's thread, and sampling, admission and the slot table run only on the last part's
  thread. A ThreadPool takes one dispatching thread, so only cpu0 runs CPU parts.
- Auto keeps a model whose weights fit the GPU (with 256 positions per request) whole, and
  splits it only when the probed split is more than 10% faster. Review F9 measured the
  alternative: splitting a model that fits, because 32 x 1024 positions of KV did not, served
  443 against 778 tok/s.
- A split runs as a two-group pipeline only from the request count where the startup probe
  shows it beats running the parts in turn (at one group, the cross-thread hop costs about 12%).
- Data mode is kept only when the probe of both devices at once predicts more than +10%, and
  admission wakes an idle route only when its gain, after its measured drag on the busy route,
  beats the busy route's next-row gain by 1.25x. Without the margin, a 31 against 39 tok/s
  coin flip sent requests to the CPU and slowed the GPU's step from 14 to 20 ms.
- Rejected for now: rows of one step split across devices (needs both to hold the KV of every
  row), and choosing the split point per request count (named as the next step).

### 2026-11-15 — The aim: most capable, fastest, most resource-efficient; every processor; libxtc throughout

- Owner direction: davros should be the most capable, the fastest and the most
  resource-efficient of the engines compared (vLLM, SGLang, TensorRT-LLM, LMDeploy,
  Ollama/llama.cpp, nano-vllm, and now ds4). It is not "dependency-free": libxtc is required.
  It is not CPU-only either: it runs each model across every processor on the host (CPU cores,
  GPUs, NPUs), placing layers, experts, rows and prefill/decode where they finish soonest, and
  keeps each device busy. Its concurrency is libxtc's model everywhere, not just in `--server`.
- ROADMAP restructured around that aim: a feature matrix against all seven engines with the
  plan item that closes each gap, the list of model families davros refuses or runs wrong, and
  a priority order (batched GPU decode, the paged-KV scheduler, batched forward for every
  architecture, placement across devices, model coverage, API surface, CPU kernels,
  platforms). New items: 1.8 eval harness, 1.9 context sweep; 2.8-2.15 (every mode as an
  `xtc_app`, one device-worker protocol, the SIMD pool on libxtc where it measures faster,
  pinning, `xtc_aio`/`xtc_fs` I/O, `xtc_rcu` hot-swap, `--isolate-engine`, `xtc_logf`);
  3.12-3.19 (Responses and Anthropic Messages with exact tool-call replay, pipeline recovery,
  multi-model serving, disk KV checkpoints, steering, operations endpoints, batch invariance,
  TLS); 4.0 CI on Codeberg, 4.4 riscv64; Stage 5 rewritten as devices, placement and models
  (5.4 placement across CPU/GPU/NPU, 5.6 several GPUs, 5.8 SSD expert streaming, 5.9 every
  family including ds4's). Existing item numbers are unchanged because code cites them.
- ds4 evaluated (`docs/research/ds4-dwarfstar.md`): it runs only DeepSeek V4/V4.1, GLM 5.x and
  Qwen3.8 in seven compiled-in shapes, all 42 GiB of resident weights or more, on Metal, CUDA
  and ROCm; its CPU path is a reference only, it has no NPU path, and it never splits compute
  between CPU and GPU. Taken from it: disk KV checkpoints with text-prefix matching, pipeline
  reconnect with prompt replay, exact tool-call replay, an eval harness, a per-device layer
  packer, SSD expert streaming, steering, and its model families. Not taken: compiled-in shapes,
  thread-per-connection serving, CPU as reference only.
- Checked while writing: llama.cpp pipelines a step only across several non-CPU devices
  (`src/llama-context.cpp:580-603`), so `-ngl` runs CPU and GPU layers in turn; vLLM's
  `cpu_offload_gb` keeps weights in host memory and streams them to the GPU, which still does
  the compute (`vllm/config/offload.py:23-31`). No engine compared keeps CPU and GPU computing
  on one model at once.
- Closed the open question on the design review's fixes (design §7 q14): all landed in P1-P3.
- Owner answers to the plan's questions, the same day: (1) placement across CPU, GPU and NPU
  (5.4) is the first priority, ahead of batched GPU decode and the scheduler core; (2) the
  benchmark hosts are the ROADMAP's "Benchmark hosts" table (proposed by me, accepted as
  proposed): one reference host per class, efficiency measured in every run (tokens per
  second per device busy share, peak RSS and VRAM, joules per token from RAPL or
  `nvidia-smi`); (3) the GPU backend order stays Vulkan, Metal, CUDA/HIP; (4) every GPU and
  NPU backend is a `dlopen` module, Vulkan first, so the main binary links no vendor runtime.
  The release binary links glibc dynamically, so `dlopen` works in it as built today.
- Correction: the Lunar Lake NPU host is wixi (Core Ultra 7 258V, WSL2 today), not floki
  (Alder Lake, no NPU), as the models report had said.

### 2026-11-12 — Phase 2 adoption: request-proc lifetime, registry names, services, stats

- Request procs (x2-procs): the listener counts each in an `xtc_gate` before spawning it and
  drains the gate at shutdown (readers killed after 0.5 s, the rest after 28 s); an
  `xtc_scope` frees a proc's buffers on a fault or kill, and frees its chat job only while the
  job is the request's (the engine frees one it holds); request buffers live in the proc's
  `xtc_mctx`, metered server-wide (`davros_request_buffer_bytes`); the request id is the proc's
  userdata. `engine`, `listener` and `gpu-fence` are names in the app registry
  (`xtc_reg_register_mon` plus a supervised reaper); `engine_lookup` falls back to the last
  published pid when no name is registered.
- Services (x2-svc): the update checker and the config writer are `xtc_svr`s, each kept by a
  supervised keeper proc (libxtc has no child spec for a server, report 15). A keeper
  restarts its own server with backoff and never exits abnormally, so the root supervisor's
  budget (5 restarts a minute, then the server stops) stays the engine's and the listener's.
  `api_config_save` keeps its lock: a server killed during a save holds the kill until the
  blocking call returns, so a successor could otherwise save beside it.
- `api_server_stop` joins the blocking pool before `xtc_app_destroy` (report 17: the pool
  otherwise completes into a freed fiber). `xtc_hist`/`xtc_counter`/`xtc_gauge` in `/metrics`
  through `xtc_metrics_iterate` (kept although a scrape costs 0.1 ms more, report 04), the
  `xtc_tail` ring spilled at shutdown and on a hang, `/debug/runtime` from
  `xtc_tuning_check`.
- GPU: Q8_0 decode of up to 16 rows on integer dot products with 8-bit activations, as the CPU
  path and llama.cpp do (`vk_has_idot`; perplexity +0.01 on SmolLM2-1.7B, c4 serving 197 ->
  343 tok/s on the RTX 3070 Ti).

### 2026-11-12 — Keep libxtc conversions even when slower; GPU steps wait on a libxtc fence waiter

- Owner direction: a libxtc conversion stays even when it measures slower; the slowdown is
  investigated (and fixed in davros or reported to libxtc), not answered with a revert. Same
  for the GQA-grouped attention kernel, kept as `--gpu-attention gqa`.
- GPU steps (design §3.3(b), the fence-fd shape): the device thread submits and returns with
  the step's SYNC_FD fence; a `gpu-fence` proc parks in `xtc_accel_wait_fence` (libxtc built
  `--with-accel=auto` on Linux); the next device job collects the step and submits the next one
  (pipelined: one device hand-off per step, measured equal to the old synchronous wait). The
  waiter is a separate monitored proc, not the engine: `xtc_accel_wait_fence` does not return
  for mail, so an engine parked in it would stop serving admissions and cancels for the length
  of a step. The engine owns the fd; the waiter reports to `EngineShared.pid`, so a restarted
  engine receives it.
- Development, tests and benchmarks run on an EC2 dev host in the melody account or on tailnet
  machines, not on werk (`/scratch/davros/aws/ec2run.sh`, README there).
- Adopted under this rule: `xtc_stack_reclaim_enable` (no measurable RSS change: parked request
  procs touch about 8 kB of stack; kept on), libxtc's self-sizing blocking pool instead of a
  fixed 4 threads, `xtc_crash_handler_install` (installed before the fault guard, so it keeps
  SIGABRT; report 02 was answered in libxtc 2.2.0, so each installer chains to the one it displaced).

### 2026-11-11 — Vulkan backend: device addresses, no descriptor sets, one submit per step

- Vulkan is the first GPU backend (owner order: Vulkan, Metal, CUDA/HIP). `src/gpu/vk.c` is a
  small runtime: one device and compute queue, buffers reached by 64-bit device address
  (Vulkan 1.2 `bufferDeviceAddress`) passed in push constants, so there are no descriptor
  sets; one command buffer per forward step, waited with a fence on the device worker thread
  (never a fiber). Shaders are GLSL compiled with glslc and embedded as C arrays
  (`tools/spv_to_c.py`), so the binary carries them.
- `src/gpu/vk_model.c` is the whole forward pass on the device (`vk_model_forward`, the same
  contract as `transformer_forward_multi_ex` plus a slot per row). The batch core calls it
  instead of the CPU forward when `BatchCoreOptions.gpu` is set; everything above the batch
  core (engine, restart, scheduling, sampling) is unchanged. The KV cache is F32 on the device,
  one region per slot; prompt snapshots (`PromptStore`) are off on the GPU because they copy
  host KV.
- Q8_0 weights are repacked at upload into all quants then all scales, so the shaders load
  16 aligned bytes at a time; decode uses a subgroup-per-row matvec (2 weight rows per subgroup),
  more than 16 rows use a 64x64 shared-memory tiled matmul.
- The test (`tests/test_vk_model.c`) compares GPU logits with the CPU's on llvmpipe, so CI can
  check the shaders without a GPU. The CPU's Q8_0 path rounds activations to 8 bits;
  `tn_q8_0_f32_activations` switches the test's CPU reference to F32 activations so any
  difference is the GPU's.
- Not yet: quantized KV on the device, YaRN, QK-norms, MoE. (Cooperative-matrix matmul landed
  2026-11-11; the fence wait through `xtc_accel_wait_fence` 2026-11-12.)

### 2026-11-11 — Use libxtc to the fullest; file its gaps upstream, never work around them

- Owner direction: davros is libxtc's showcase. Every libxtc facility that fits a davros job is
  used; where libxtc is missing something or has a bug, the gap is written up for the libxtc
  team (`/tmp/libxtc-reports/NN-*.md`, with a runnable reproducer under `probes/` when it is a
  defect) and davros does not grow its own replacement. Existing davros workarounds are listed
  in those reports so they can be deleted when libxtc fixes land.
- Adopted (2026-11-11): `xtc_inspect`/`xtc_tail`/`xtc_trace`/`xtc_dump`/`xtc_runtime_info`
  behind `--debug-endpoints`; `xtc_res_attach_net` for `--max-connections`; `xtc_inject`
  points plus `xtc_sim` buggify at the engine's decision sites (the simulation enables
  buggify and parks the engine at those sites, which found four liveness bugs);
  `xtc_exec_class` scheduling classes; `xtc_net_apply_tcp_opts` keepalive and
  `TCP_USER_TIMEOUT`; `XTC_ASSERT_F`; `xtc_loop_stall_count` instead of davros's own counter.
- Not adopted, with the reason recorded in the catalogue
  (`/scratch/davros/libxtc-review/catalog.md`): `xtc_log` (its ring hands the drainer
  unwritten slots: report 09), `xtc_tnt`, `xtc_batch`, `xtc_fsm`,
  `xtc_stream`, `xtc_svr` for the engine (the engine waits on its mailbox and the device
  completion in one loop and its state must survive restarts).
- The submodule stays on v2.1.2: libxtc main is the unreleased 2.2 line; lts/2.1 carries the
  fixes davros needs.

### 2026-11-10 — libxtc P3: restart semantics, fault containment, hang watchdog

- The engine's tables (`Engine`) moved from the proc's stack into `EngineShared.state`, so a
  restarted engine finds its predecessor's jobs (design §3.3(h)). Recovery: redirect the
  device's completion to the new pid (`device_worker_set_owner`; the device retries a dead
  owner), re-monitor requesters, cancel running jobs, wait for device idle (DONE or a 5 ms
  poll), then reset the batch core (`batch_core_reset`, sessions end without prompt-store
  snapshots), every prefix cache and the prompt store, and answer running jobs 503. **Queued
  jobs keep their place** (they never touched shared state), a step beyond the design, which
  said fail all in-flight jobs.
- Children TRANSIENT (restart only on abnormal exit; PERMANENT restarted the engine after its
  clean drain return). Root supervisor 5 restarts / 60 s; beyond that `xtc_app_run` returns,
  the app thread signals the thread that started the server, `main` exits 1.
- Job list / queue / core hand-off mutations inside `xtc_proc_critical_enter/leave`: a fault
  while a list is half-linked aborts the process instead of letting the next incarnation walk
  a torn list. Recovery also walks both lists with a bound and aborts on a cycle.
- Fault guard: installed by a first proc on the loop thread in normal builds; off under ASan/
  TSan (they report through their own SIGSEGV handler) unless `DAVROS_FAULT_GUARD=1`. Request
  procs track their fd (`xtc_proc_recovery_track_fd`) and keep `live_connections` with an
  at-exit hook, so a contained fault leaks neither and a restarted listener counts right.
- Errors: 503 for a restart says `type: engine_restarted, retryable: true` and every 503 sends
  `Retry-After: 1`. `GET /ready` (engine up, not recovering, not hung, not draining).
- Hang watchdog: `--step-timeout` (default 300 s, the value vLLM/SGLang/TRT-LLM use) on each
  device job; on expiry `xtc_dump` + `_exit(70)` (a hung kernel cannot be cancelled; the
  service manager restarts the process). `on_hang` hook for tests.
- Stall watchdog (deferred from P2): `xtc_loop_set_stall_budget(20 ms)` → `davros_loop_stalls_total`.
- Test seams: libxtc injection point `davros.engine.device_done`; `DAVROS_TEST_FAULT=engine` +
  a request marker fault the engine in a live server (e2e only).
- Not done from the design's P3 list then: the update-service and config-writer procs
  (`xtc_svr`); done on 2026-11-12 under the keep-conversions rule (entry above).

### 2026-11-10 — Chat templates render as Jinja2 does

- The renderer follows Jinja2 3.1 as Hugging Face transformers sets it up (`trim_blocks`,
  `lstrip_blocks`), and llama.cpp's reference templates with Jinja2's own renderings are the
  test (`tests/assets/chat_templates/`, regenerated by `tools/chat_template_reference.py`).
- Unsupported syntax fails the render (HTTP 400 with the reason in the server log) instead of
  rendering empty text; `raise_exception()` raises, with llama.cpp's fallback of merging a
  leading system message into the next turn for templates without a system role.
- Render limits (`aeaf20a`): tree height, eval frames, 100 000 steps, 128 MiB of work, value
  nesting, `range()` length; JSON inputs (messages, tools) have their own nesting limit.
- Prompts change for models whose templates indent block tags or newline after them (now
  correct), so cached prefixes and older benchmark prompts for those models no longer apply.
  SmolLM2's rendered prompt is byte-identical.

### 2026-11-10 — Stage 1 by parallel worker branches, each reviewed before merge

- Stage 1 items 1-4 ran as four worker sub-agents on branches `s1-loader`, `s1-tokenizer`,
  `s1-jinja`, `s1-port0` (worktrees under `/scratch/davros/wt/`, briefs and a shared rule set
  under `/scratch/davros/briefs/`), while the lead worked on master. Each branch got an
  independent review sub-agent; every review found real problems the worker's own evidence did
  not cover (hostile-GGUF recursion and size overflow; fixed-buffer overflows reachable from
  `key_length`; invalid UTF-8 silently dropped; left-deep template chains), and a fixer
  sub-agent addressed them on the branch before the merge. Security fixes found mid-way ship
  as their own commits ahead of the rest of a branch (`aeaf20a`).
- Workers never edit README, ROADMAP, decision-log or adapters; the lead applies those at
  merge, so parallel branches conflict only in CHANGELOG/change-trace/mistakes, resolved by
  keeping both sides.
- Workers must not pin CPUs on werk: a pinned spin pool collapses 20x when another job shares
  one of its cores (ROADMAP 3.11), which made early serve measurements on werk meaningless.

### 2026-11-10 — Deterministic simulation of the engine, in CI

- The engine's scheduling logic (`engine.c`) runs unmodified under libxtc's simulator; only
  the device (an `EngineDeviceOps` seam, default `device_worker_*`) and the requests are
  simulated. Planted bugs use davros's own `DAVROS_DST_BUG(n)` (zero outside a DST build),
  following libxtc's `XTC_DST_BUG`. CI runs 1000 seeds and requires each planted bug to be
  caught in 200. Exclusive jobs only for now: the batched path needs a model-free batch core
  (next: a `BatchCoreOps` seam with a fake core), and the device thread's real hand-off is
  not simulated (libxtc U7).
- Admission moved from a message to a shared inbox (the sweep's first finding).

### 2026-11-10 — Fold the vLLM / nano-vllm scope review into the roadmap

- `docs/research/vllm-nano-vllm-scope.md` (2026-11-10) reviewed `~/src/vllm` (current tree,
  incl. its Rust frontend) and nano-vllm. Its §6 plan delta is adopted into `docs/ROADMAP.md`
  with the owner's goal stated there: davros as a showcase of libxtc. Order of the next work
  follows its "first 10" list (reject unimplemented fields; `/v1/completions` +
  `stream_options` so `vllm bench serve` runs; serving histograms; baseline benchmarks; P3;
  deterministic simulation of the engine before the paged-KV/preemption rewrite).

### 2026-11-09 — libxtc P1/P2: HTTP on fibers, engine proc, one device thread

- The server is one `xtc_app` (n_loops 1) on an app thread. Its supervisor (5 restarts / 60 s)
  has two PERMANENT children: `engine` (mailbox 65536) and `listener`. The listener spawns one
  monitored request proc per connection, capped by `--max-connections` (default 256; at the cap
  it stops accepting, so the kernel backlog holds the rest). Reads and writes go through
  `api/conn_io`: non-blocking I/O plus `xtc_proc_wait_fd` with a per-call deadline
  (`--client-timeout`, default 30 s). The deadline is passed explicitly, not thread-local,
  because all fibers share the loop thread.
- `engine/engine.c` replaces `GenQueue`, `CancelState`, `generation_mutex` and the scheduler
  lock: strict-FIFO units, queue deadlines, cancel by id, DOWN of a request proc → its job is
  cancelled and freed. Request procs own their job memory; the engine frees a job only when its
  requester is gone. Pieces go back as `ENGINE_PIECES` messages; a requester whose mailbox is
  full is retried (2 ms), and a backlog over 1 MiB cancels the job (slow-client policy).
- All model compute runs on one `device_worker` thread (the "cpu0" device of design §5): one
  job at a time, reports `DEVICE_MSG_DONE` by `xtc_send`. Prompt preparation and tokenizer use
  stay on that thread, as before. Exclusive jobs (vision, best-of, MCTS, prefix-cache reuse on
  slot 0) and batched steps (`engine/batch_core.c`, the threadless port of `batch_scheduler.c`)
  both run there, so no lock guards the model state.
- Blocking work off the loop via `xtc_blocking_run`: config save, watermark detect, update
  check, `--static-dir` reads, chat bodies over 256 KiB.
- Listener binds on the caller's thread (`xtc_net_listen` in `api_server_start`), so a busy port
  fails start synchronously. `api_server_stop` calls `xtc_app_shutdown`, joins the app thread and
  only then destroys the app.
- Kept: main.c's SIGINT/SIGTERM handler and `pause()` loop (not `xtc_app_drain_on_signal`):
  the CLI owns signals and calls `api_server_stop`, which already drains.
- Deferred: stall watchdog (P3), restart semantics for an engine crash (P3; today a restart
  starts empty and in-flight requests see the engine DOWN and answer 503), TSan coverage of the
  fiber code (gcc TSan does not understand libxtc's context switches; needs clang TSan with
  fiber annotations), keep-alive.

### 2026-11-09 — libxtc P0: submodule at v2.1.2, built per variant, server initialises it

- Owner asked why libxtc was not in the code yet; P0 of `docs/design/libxtc-architecture.md`
  landed: submodule `third_party/libxtc` @ `v2.1.2`; Makefile builds `build/xtc/libxtc.a` with
  libxtc's own `dist/configure` (`--with-tls=none --with-accel=no`, epoll on Linux) using the
  variant's CFLAGS minus davros's dialect/warning/include/define flags, so ASan/UBSan/TSan/dist
  flags match; it sits under `build/` so the variant stamp wipe rebuilds it. CMake mirrors it with
  `ExternalProject` (plus an ASan copy for the test targets). Headers come in with `-isystem`
  (davros stays `-std=c99 -Wpedantic`, zero warnings).
- `src/runtime/xtc_rt.c`: 256 KiB fiber stacks, 4-thread blocking pool, `--version` line; the
  server calls `davros_rt_init()` before starting. No request path uses libxtc yet; P1 (HTTP on
  fibers) and P2 (engine proc) are next.
- Dist binary's `ldd` is unchanged (libc, libm and glibc's libpthread stub, as before).

### 2026-11-08 — Owner decisions on the davros direction

- Server runs one I/O loop; multi-loop only once measured as the bottleneck.
- TLS: wanted eventually, not in v1 (libxtc built `--with-tls=none` until then).
- First GPU backend: Vulkan.
- Big-endian hosts: unsupported for now; GGUF loading refuses them with a clear error.
- davros is hosted at codeberg.org/gregburd/davros, `master`.
- Still open: `dlopen` backend modules; when to land the design-review fixes; CI on Forgejo.

### 2026-11-08 — davros direction: libxtc in the server, own scheduler, Vulkan first (proposed)

- Inputs: `docs/research/llm-engines-survey.md`, `docs/design/libxtc-architecture.md`,
  `docs/research/models-and-accelerators.md`, `docs/research/portability-audit.md`; order of work
  in `docs/ROADMAP.md`. Status: accepted with the owner decisions in the entry above.
- libxtc runs the `--server` path only at first: one `xtc_app`, one I/O loop, pinned procs, HTTP
  on fibers, one supervised `engine` proc replacing `generation_mutex`/`GenQueue`/`CancelState`.
- The K-5 SIMD spin pool stays (bandwidth-bound tight loops must not migrate or yield); a
  persistent device thread drives it and reports by message. GPU/NPU devices use the same shape.
  No model compute or vendor runtime calls on fibers (256 KiB stacks).
- `xtc_batch` is not used for scheduling: `xtc_batch_create` refuses once the loop has run
  (`XTC_E_AGAIN`, checked in libxtc `src/ptc/batch.c`), which breaks restart, and its admission
  model cannot express prefix-match slot choice. `xtc_tnt` isolates are not used either.
- Accelerator completion: pollable fence fds exist only for Vulkan SYNC_FD, OpenCL
  `cl_khr_external_semaphore_sync_fd`, DRM syncobj and IREE; Level Zero's external semaphores are
  `OPAQUE_FD` (checked in oneapi-src/level-zero `ze_api.h`), not a sync_file. Others use a waiter
  thread + `xtc_promise`.
- Recommended first GPU backend: Vulkan, then Metal, then CUDA/HIP; Intel NPU via OpenVINO as an
  experiment.

### 2026-11-08 — Fork Project Zero as davros; rename everything, no compatibility shims

- Owner's decision: fork Project Zero v0.2.0+8 (`79f0f91`) as **davros**
  (codeberg.org/gregburd/davros), to be moved onto libxtc, grow GPU/NPU backends and more model
  families, and run on Linux, macOS, Windows, FreeBSD and Solnix (illumos).
- Names: binary `davros`; prose "davros"; C/env prefix `DAVROS_` / `davros_` (was `PZ_` / `pz_`,
  types `Pz*` → `Davros*`); `PROJECT_ZERO_AGENT_AUTO_APPROVE` → `DAVROS_AGENT_AUTO_APPROVE`;
  `/metrics` `project_zero_*` → `davros_*`; directories `~/.config/davros`, `~/.cache/davros`,
  `~/.local/share/davros`, `~/.davros`; release asset `davros-<ver>-<triple>.tar.gz`; banner and web
  UI wordmark "DAVROS" (glyphs D, A, V, S added to `brand/block_font.c`). `tn_`/`TN_` stays (it
  means "ternary", not the old name).
- No transition shims: the `adaptive_ai_engine` alias (due for removal in 0.3.0 anyway) and
  `cli/program_name` are deleted; `PZ_*` env vars and the old directories are not read. A fork has
  no installed base to migrate; the CHANGELOG `[Unreleased]` and `docs/INSTALL.md` say how to copy
  old settings.
- Update notices and `install.sh` default to Codeberg: Forgejo's `/api/v1/repos/<o>/<n>/releases`
  returns the same JSON as GitHub's (verified against gregburd/libxtc's releases, 2026-11-08), so the
  checker only needed a new default base (`UPDATE_DEFAULT_API_BASE`); `release_links` learned the
  Forgejo web layout (`/src/tag/<t>/`, `/src/HEAD/`).
- History is not rewritten: `benchmark_results/**`, dated reports, `docs/ai/{decision-log,mistakes,
  change-trace}.md` entries before this one, `IMPLEMENTATION_PLAN.md` and `.github/ROADMAP.md` keep
  the Project Zero names (the last two carry a note at the top). LICENSE keeps the Project Zero
  copyright line and adds davros contributors; CITATION.cff references Project Zero.
- Dropped upstream-owner files: `.github/CODEOWNERS`, `.github/FUNDING.yml`, the upstream CI badge
  and sponsor link. Security reports go to greg@burd.me (as for libxtc).

### 2026-10-23 — v0.1.0 security triage for the v0.2.0 release: advisories, CVEs, release notes

- Checked against the v0.1.0 tag (`4fd4627`) which Security fixes in v0.2.0 reached a shipped release:
  - **Prompt injection through chat messages** — affected. v0.1.0's encoder matched special tokens
    anywhere in the rendered prompt, so `<|im_start|>`-style text inside message content became
    real chat markup (forged system/assistant turns). Reachable via `--server` and the REPL; in
    agent mode a forged turn could request tool runs.
  - **Agent tool sandbox** (symlink escape, `PATH` hijacking, exit-code race) — affected. Fixed in
    `ff83c25` / `402f11a`, both after v0.1.0. Reachable through the REPL's opt-in `/agent`.
  - **Path traversal out of `--static-dir`** — not affected: `--static-dir` did not exist in
    v0.1.0; the bug was introduced and fixed between releases.
- Decision (best practice, RELEASING.md rule 4; recommended to the owner):
  - One GitHub Security Advisory per affected issue (two), affected `<= 0.1.0`, patched `0.2.0`,
    CWE-1427 (LLM prompt neutralization) and CWE-59/CWE-426 (link following / untrusted search
    path); credit: found by the project's own audit. Request a CVE through the advisory for the
    sandbox escape (crosses a command-execution boundary); optional for the injection.
  - No embargo: both fixes are already public on `master`, so the advisories are published together
    with v0.2.0, not held back, and v0.2.0 is not delayed for them.
  - Drafts are created before tagging so their GHSA IDs can be linked from the v0.2.0 Security
    notes (release notes are immutable once published). The `--static-dir` line should not be
    presented as a vulnerability users of a release were exposed to.
  - After publishing: dated notice on v0.1.0's notes ("superseded by v0.2.0 — affected by GHSA-…,
    GHSA-…; upgrade"), no 0.1.1 backport (pre-1.0, SECURITY.md: latest release only).
- Outcome (owner, 2026-10-22/23):
  - v0.2.0 tagged on `a49b9a5` (CI, Independent Security Audit and nightly green on it), published
    as a prerelease 2026-10-22 22:25 UTC by `release.yml` with notes from the `[0.2.0]` changelog
    section.
  - Advisories drafted privately, then published once v0.2.0 was verified:
    [GHSA-6r45-5hm9-j4qc](https://github.com/shifulegend/project-zero/security/advisories/GHSA-6r45-5hm9-j4qc)
    (prompt injection through chat messages, medium) and
    [GHSA-j6vf-qvf9-fc89](https://github.com/shifulegend/project-zero/security/advisories/GHSA-j6vf-qvf9-fc89)
    (`/agent` sandbox escape, low); both affect `<= 0.1.0`, fixed in `0.2.0`.
  - v0.1.0's notes carry a dated notice (2026-10-23): superseded by v0.2.0, links to both advisories,
    upgrade command; assets and original notes unchanged.
  - The published v0.2.0 notes still list the `--static-dir` traversal under Security although no
    release was affected; they are immutable (rule 2), so it stays, and this entry is the record.
    The `[0.2.0]` section of `CHANGELOG.md` is left identical to the published notes.
  - Post-release check (rule 8), 2026-10-23 03:38 UTC, clean directory: tarball, `install.sh` and
    `SHA256SUMS` downloaded from the release, `sha256sum -c` OK for both; archive holds `pz`,
    `adaptive_ai_engine` alias, `LICENSE`, `README.md`, `CHANGELOG.md`; `pz --version` →
    `Project Zero v0.2.0`; `ldd` → libc/libm only; `install.sh --version 0.2.0` into a throwaway
    `HOME` installs `pz`; the installed binary answers "The capital of France is Paris."

### 2026-10-22 — Parallel serving (Phase 23 stage 2b): one scheduler thread, slots, shared KV budget

- `--parallel N` (default 1 = unchanged sequential server). Plain chat requests go to
  `api/batch_scheduler`: one thread, N slots (own RunState + prefix cache; slot 0 is the server's
  existing state), one `transformer_forward_multi_ex()` pass per step over every active request.
  Decode rows first, then prompt chunks (`--parallel-batch` rows per pass, default 128); prompt rows
  that only fill the KV skip the classifier. Requests run the same GenSession code as the CLI, so
  text is byte-identical to sequential serving (verified greedy + seeded, unit + e2e).
- Admission: `GenQueue` became a FIFO of *units* (capacity N). Batched request = 1 unit; image,
  best-of, tree search and cache reset take all N + `generation_mutex` (scheduler idle). Strict FIFO
  so whole-engine requests are not starved; `--queue-size` / 429 semantics unchanged.
- Memory: slot KV is committed lazily; all slots share max(one context, `--kv-ram-fraction` of free
  RAM) positions. An idle slot's KV (and prefix cache) is released (`run_state_kv_release`) when a
  new request needs room; a request waits when active ones hold it all. Chosen over llama.cpp's
  fixed ctx/N split so a single long request still gets the full context.
- Output: pieces are queued per request and written by the request's own thread, so a slow client
  never stalls the batch. Cancel registry holds up to 64 ids (`PZ_PARALLEL_MAX`).
- Unsupported (MoE, MLA, recurrent/SSM, linear attention, Qwen3 independent head_dim, distributed):
  the server stays sequential and `/v1/config features.parallel.note` says why. Rejected for now:
  per-request LoRA in a batch (all slots share the server adapter) and paged KV (23.1/23.2) — lazy
  commit + release gives the memory benefit without a page table.

### 2026-10-22 — Guided setup (owner's Decision A) and the starter-model catalog

- Owner: setup is for anyone who wants to use pz; workflow driven; each step gives a simple
  explanation, example options with their impact, and what can be changed later.
- Step texts live in one table (`STEPS`, config_cmd.c) so wording can be reviewed in one place;
  every step is optional (hardware is auto-detected) and Enter takes the current/suggested value.
- Starter models are a default list, not a hardcoded flow: `$PZ_MODEL_CATALOG` replaces it
  (`id | name | bytes | min_free_ram_gb | sha256 | https-url | description`). Defaults: SmolLM2-135M
  Q8_0 (tiny), SmolLM2-1.7B Q4_K_M (balanced), Falcon3-3B-1.58bit I2_S (best; ternary, on brand).
  Suggestion = largest that fits free RAM. Every download is SHA-256-verified (new `core/sha256`)
  before use; https only; curl, else wget; no shell.
- Opening the chat page: exec `pz --server` (config supplies model/port) and, with a desktop,
  `xdg-open`/`open` after a short delay; the shell command contains only a formatted port number.

### 2026-10-22 — End of turn in chat mode: CONTROL tokens the template never writes

- Falcon3-3B-Instruct-1.58bit ends turns with `>>UNUSED_1<<` (id 127, CONTROL) while its GGUF
  declares EOS `<|endoftext|>` (11); bitnet.cpp's llama-completion generates the same tokens, so
  it is the checkpoint's fine-tuning, not our maths -- and llama.cpp does not stop there either.
- Rule (no per-model names or ids): in chat mode a generated CONTROL token is structure, never
  answer text; if the active template never writes it, the turn is over. Template-written control
  tokens (Llama-3.1 `<|python_tag|>`) and USER_DEFINED tokens (`<think>`, `<tool_call>`) stay
  generatable; BOS ends the turn. Raw prompts keep the declared EOG set (llama-completion parity
  for benchmarks). Recomputed per generation, so a request's own `chat_template` is honoured.
- Rejected: telling users to pass `--stop ">>UNUSED_1<<"` (symptom, per model), and adding names
  to `EOG_NAMES` (hardcoding).

### 2026-10-22 — Release v0.1.0 triage (first use of the release-maintenance rules)

- v0.1.0 (tag `4fd4627`, prerelease, 26 downloads, asset `adaptive_ai_engine-0.1.0-x86_64-linux.tar.gz`)
  contains code later fixed for: the agent tool sandbox (symlink escape, `PATH` hijacking, exit-code
  race; reachable through the REPL's `/agent`), prompt injection through chat messages (reachable
  through `--server`), the VNNI self-test that disabled VNNI kernels (performance only). Not
  affected: `--static-dir` traversal and the VBMI `SIGILL` (code not in 0.1.0).
- Decision: v0.1.0 is not modified (immutable). `[Unreleased]` already holds a release's worth of
  tested work including all these fixes, so **v0.2.0 is the fix release** (owner cuts it); once
  published, v0.1.0's notes get a dated "superseded by v0.2.0 — security fixes" notice, and the
  owner decides on GitHub Security Advisories for the two security items (drafts in the owner
  report). No 0.1.1 backport (pre-1.0, SECURITY.md: latest release only).

### 2026-10-22 — Prompt injection: neutralise control tokens in untrusted text (owner: "fix it")

- Chat message content, tool output and retrieved memories are untrusted; CONTROL special-token
  strings in them are replaced by placeholders (U+F0000 + index) that `tokenizer_encode` turns
  back into the same characters as plain text. The model sees exactly what the user typed, but
  it can never close a turn or forge one. Template text (trusted) keeps real control tokens.
- Follows llama.cpp's `parse_special=false` semantics: USER_DEFINED added tokens (`<think>`,
  `<tool_call>`) remain tokens in message text, which keeps templates that split content on
  `</think>` working.
- Placeholders rather than in-string sentinels, so template string operations (`split`, `trim`)
  on content keep working; trade-off: a user's own U+F0000+ private-use characters that collide
  with a placeholder index become that control token's text (still plain text, never a token).
- Replaces the old guard that rejected any prompt containing an unknown `<|...|>` (and PR #44's
  relaxation of it): such text is now ordinary text.
- `--raw-prompt` and the CLI's single `--prompt` in raw mode stay trusted (operator input).

### 2026-10-22 — Phase 40.4 installer: audience-independent core only

- Built the parts every audience needs (download for this platform, verify against `SHA256SUMS`,
  user-scope install, upgrade in place, uninstall by manifest, optional `pz config`). Things that
  depend on the owner's still-open answer about the first-time user (fetching a starter model,
  starting/opening the web UI, a background service) are deliberately not built.
- Newest release comes from the release list, not `/releases/latest` (every release is a
  prerelease). Only Linux x86-64 has an asset; other platforms get build-from-source steps.
- No signature verification yet: checksums come from the same release as the archive, so they
  protect against corruption and mirror tampering, not a compromised GitHub release. Signed
  release metadata stays the precondition for any self-update (decision-log 2026-10-18).

### 2026-10-22 — Phase 40.3: web UI saves server defaults to the config file, for the next start

- The web UI writes to the same `pz config` file as the CLI (one source of truth), one key per
  `POST /v1/config/defaults`, validated by the config schema; only the `/v1/config` defaults plus
  `ui_title` are saveable (never secrets, paths or server/security settings).
- Saved values apply at the next start; the running server's defaults are not mutated, because
  requests already override every knob per call and live mutation would race generations.
- On by default, as the plan's "local-only" requirement is met by the loopback default + a
  cross-site guard (JSON content type forces a CORS preflight that only `--cors` answers; foreign
  `Origin` refused); `--no-config-write` disables it. With `--api-key` the key gates it as usual.

### 2026-10-21 — `pz config` design calls (Phase 40.1/40.2)

Taken from the plan's defaults while the owner's design answers were pending (any can be revisited):
- Settings are injected as flag tokens before the user's argv, so `parse_args` remains the single
  validator and precedence (flag > env > file > default) falls out of last-wins parsing.
- Keys are the flag names (`threads`, `kv-type`), env `PZ_<KEY>`; flat TOML subset (no tables);
  file `$PZ_CONFIG` | `$XDG_CONFIG_HOME/project-zero/config.toml` | `~/.config/...`; saved 0600.
- Only settings worth persisting are in the schema (per-run inputs like `--prompt` are not).
- Wizard asks five things (model — offering `.gguf` files found in ./models, ~/models,
  ~/.local/share/project-zero/models — threads, KV type, server port, update channel); nothing
  is mandatory.

### 2026-10-21 — int4 KV SIMD kernels via simd_dispatch

- `math/kvq4_avx2.c`, `math/kvq4_avx512.c` (per-file ISA flags, portable `dist` safe), selected
  by `tn_simd_init()` as `tn_kvq4_dot/tn_kvq4_axpy` (default scalar, honours TN_FORCE_BACKEND).
  Dot computed as d*sum(q*c) + m*sum(q), one reduction per row. +27 % long-context decode
  (3 interleaved rounds). F32 control −4.3 % mean, but every F32-path function compiled to
  identical instructions in both builds (objdump diff), so it is run-to-run/layout noise.
  NEON version not written (scalar autovectorises on ARM); open.

### 2026-10-21 — Installer + `pz config` as Phase 40; DoD #6; rea registered as MCP

- Phase 40 (design via superpowers:brainstorming → spec → writing-plans): optional install script and
  `pz config` wizard/CLI over a TOML config file; precedence CLI > env > file > default; zero
  mandatory configuration. DoD #6: settings changes update installer + config schema in the same
  commit (Phase 40 inventory until it lands).
- rea registered project-wide as MCP server (`.mcp.json`, exact version 6.7.0, no install scripts,
  vetted by the MoE agent); objdump/GDB providers work in the container, decompilers do not.
- `tool-sync-policy.md` § Which skill or tool, when: default mapping for superpowers,
  mattpocock-skills and rea.

### 2026-10-21 — Changelog writing rules: Keep a Changelog format + Common Changelog wording

- Canonical rules in `docs/ai/changelog-guidance.md`, researched from Keep a Changelog 1.1.0,
  Common Changelog and SemVer 2.0. Kept from Keep a Changelog: the six change types, `[Unreleased]`,
  ISO dates, `[YANKED]`. Taken from Common Changelog: one-line imperative self-describing entries,
  `**Breaking:**` prefix, breaking-first ordering (sections ordered Changed, Deprecated, Removed,
  Added, Fixed, Security), curation instead of commit dumps, commit the entry before tagging.
- Repo-specific: name the flag/API field/UI control; performance claims need numbers and host;
  security entries follow `SECURITY.md` disclosure; PR/issue references optional (most work lands
  as direct commits); no author names, no AI attribution.
- The linter enforces section order, uniqueness and `[YANKED]` headings; per-tool workflow mirrors
  (`update-changelog`) for Claude, Copilot and Antigravity.

### 2026-10-21 — Version history: Keep a Changelog + SemVer, release notes from the changelog

- `CHANGELOG.md` moved to the repo root and rewritten to Keep a Changelog 1.1.0: one
  `[Unreleased]` section on top, `[0.1.0] - 2026-06-20` for the only published tag, user-facing
  wording, compare links. The old file had several dated "[Unreleased]" headings, stopped in March
  and listed files, not changes; its pre-0.1.0 content is condensed into the 0.1.0 entry (full text
  stays in git history).
- Release notes are the changelog section for the tag (`tools/changelog.py notes`), replacing
  `gh --generate-notes`; a tag without a section fails the release before the build. CI lints the
  format. Every user-facing change adds its line in the same commit (engineering-rules DoD #5).
- SemVer: on 0.x a breaking change bumps MINOR — the Phase 39 rename makes the next release 0.2.0.
- The running build's release-notes / changelog links are computed server-side from the update
  settings (`update/release_links`) so the web UI hardcodes no URLs and forks/GHE get their own.

### 2026-10-21 — Phase 39 rename: binary `pz`, one-release alias, triple-named release assets

- Binary `pz` (user's choice); `adaptive_ai_engine` stays for one release as a symlink that prints
  a deprecation notice (`cli/program_name`), then is removed.
- Release asset `project-zero-<ver>-x86_64-unknown-linux-gnu.tar.gz` (user asked for best
  practice): `<project>-<version>-<target triple>` as ripgrep and Rust/LLVM toolchains do — the
  triple carries arch, vendor and libc, so aarch64/musl/macOS builds can be added without renaming;
  archive unpacks to a same-named directory; `SHA256SUMS` unchanged.
- Historical benchmark logs and dated reports keep the commands as run (rewriting would falsify
  them); each carries a one-line rename note instead.

### 2026-10-21 — Third-party agent skill plugins: superpowers + mattpocock-skills (repo rules win)

- Enabled for everyone working in the repo via `.claude/settings.json` (`enabledPlugins`
  `superpowers@claude-plugins-official`, `mattpocock-skills@claude-plugins-official`, marketplace
  declared in `extraKnownMarketplaces`) — installed as plugins, never also copied into
  `.claude/skills/` (their READMEs warn that both gives every skill twice).
- Precedence: `docs/ai/**` + `CLAUDE.md`/adapters override plugin workflows. Concretely: no AI
  attribution in commits even if a skill suggests one; no PR unless asked (superpowers'
  finishing-a-development-branch offers one); benchmarks stay sequential when its parallel-agent
  skills fan out; scheduled/autonomous goal runs don't stop for brainstorming/grilling questions.
- `/setup-matt-pocock-skills` is interactive (issue tracker, triage labels, glossary/ADR layout)
  and edits `CLAUDE.md`; not run — run it only when the user asks. Details in
  `tool-sync-policy.md` § Third-party skill plugins.

### 2026-10-21 — MoE: fused two-dispatch expert FFN; integer activations for legacy quants; native-format LM head

- Routed + shared experts of one MoE layer run in two thread-pool dispatches
  (`transformer/moe_experts.c`): all gate/up rows, then all down rows summed straight into the
  output, with dynamic row-chunk scheduling (`threadpool_dispatch_chunked`). Modelled on
  llama.cpp's `ggml_compute_forward_mul_mat_id` (quantize activation once, only selected experts
  touched). Anything without a kernel (ternary .bin experts, Q2_K/Q3_K, F32-dequantized shared
  tensors) stays on the legacy path per layer; `PZ_MOE_FUSED=0` forces it.
- Q5_0/Q5_1/Q8_0 weights use Q8_0-quantized activations + integer dots (`math/q8_0_act.c`) — the
  same approximation llama.cpp makes; per-element rounding ~0.4 %, fused-vs-legacy relative L2
  ~1e-3 in `tests/test_moe_experts.c`.
- Quantized LM heads stay in their GGUF format (`TransformerWeights.wcls_raw`) unless
  `--classifier` is passed; INT8/INT4 copies are only built from a BF16 table then.
- Q4_K VNNI: a 256-bit `vpdpwssd` variant (fuses scale-madd+add) instead of a ZMM `vpdpbusd` +
  `vpmulld` one: equal in L2, the ZMM version lost single-thread DRAM streaming (frequency
  licence). Only ~3 % end to end; `PZ_Q4K_VNNI=0` / `PZ_Q8A_VNNI=0` select AVX2 for A/B.
- Not done (measured/considered): x8 repack of expert tensors (llama.cpp's q4_K_8x8 gemv reached
  the same per-op GB/s as our row kernel in a ggml microbench), dynamic chunking for every GEMV
  (neutral over 6 rounds), copying experts to anon huge pages (+10 % in a microbench, but +9 GB anon
  under a 14 GB memcg; `MADV_COLLAPSE` on the file mapping returns EINVAL here).

### 2026-10-19 — int4 KV is asymmetric (Q4_1-style), opt-in; chat templates overridable per request

- `--kv-type i4` stores groups of 32 with an F32 scale and minimum: a symmetric −7..7 code cost
  +15–19 % perplexity on SmolLM2 (key channels are skewed), the asymmetric one +6–7 %. F32 stays
  the default; i4 is documented as a capacity option (slower than F32 at ~2k context until SIMD
  int8·int4 kernels exist). Layout matches ggml's nibble order so such kernels can follow it.
- Chat templates: `--chat-template-file` (server-wide) and a per-request `"chat_template"` (≤ 64
  KiB, rendered by the existing bounded Jinja interpreter) both exist, because some GGUFs ship a
  broken template and the front-end must be able to fix it without a restart. Operators can
  refuse client templates with `--no-request-template`.

### 2026-10-19 — Follow llama.cpp's conventions where GGUF metadata is silent

- GGUF leaves some semantics to convention: RoPE pair layout (by architecture) and the BPE
  pre-tokenizer (by `tokenizer.ggml.pre`, "default" when absent). The engine now mirrors
  llama.cpp's tables for both, because every GGUF in circulation was produced and validated
  against llama.cpp; both stay overridable (`--rope-layout`). Accuracy is checked with
  `--perplexity`, which reproduces llama-perplexity's chunking so numbers are directly
  comparable (SmolLM2-135M: 63.84 vs llama.cpp 63.57 on the same text).
- I2_S is repacked at load time instead of getting its own kernel: same 2-bit codes, only the
  bit order differs, so the existing tuned ternary kernels (VNNI/AVX2/NEON) apply unchanged.

### 2026-10-18 — Updates are notify-only (Phase 38)

- Surveyed CLI update notifiers (npm update-notifier, gh, Nuxt, ZenStack) and TUF: auto-install
  was dropped by update-notifier as unpopular, and a self-updater without signed metadata
  (threshold keys, rollback/freeze protection) is a supply-chain risk for a public repo whose
  releases are only checksummed. So: background, cached, opt-out-able, silent-on-failure checks
  that link the release and ask for `SHA256SUMS` verification. Transport is the system `curl`
  (the engine has no TLS stack; adding one for a daily GET isn't worth the dependency).
  Revisit a signed self-update once releases are signed.

### 2026-10-18 — Calibration keeps the dispatcher's choice unless clearly beaten

- The auto tier is now benchmarked and wins ties/noise (5 % margin + slowest-rep rule). A tuner
  that can only pick among forced values will eventually pick a worse one on a noisy run.

### 2026-10-18 — Phase 31 uses the OS page cache as the tiering engine

- A MAP_SHARED file-backed KV cache gets LRU eviction, write-back and async read-ahead from the
  kernel for free; a hand-rolled io_uring pager would need the Phase 23 page table first and
  would duplicate the page cache. `posix_fallocate` up front turns "disk full" into a startup
  error instead of a SIGBUS during write-back. Opt-in only (`--kv-offload`), RAM stays default.

### 2026-10-18 — Phase 28 as pipeline (layer) parallelism over a static node list

- Layer-range pipelining needs only one hidden-state vector (dim floats) per token per hop —
  cheap enough for a LAN — and each worker keeps its own KV for its layers, so no KV crosses the
  wire. Tensor parallelism would need several all-reduces per layer. Static `host:port@A-B`
  list instead of UDP broadcast discovery: explicit, no surprise peers, and the protocol has no
  auth (workers bind loopback unless `--rpc-bind-all`). Workers validate geometry via INFO so a
  mismatched model file fails at connect time instead of producing garbage.

### 2026-10-18 — Q6_K gets a fused zero-copy kernel (was dequantised to F32)

- Q4_K_M — the most common GGUF quant — stores attn_v/ffn_down as Q6_K; dequantising them to
  F32 cost ~4.9× the bytes per weight and ~1.5 GB extra RAM on a 1.7B model, and decode on this
  host is limited by those layers. Same design as matmul_q4k.c: Q8K activations,
  `maddubs` on unsigned 6-bit codes with the −32 bias folded in through the activation block
  sums, one integer accumulator per block. Scalar reference kept for non-AVX2 builds and tests.

### 2026-10-18 — Phase 18-B kept despite small gains; 18-C (decode-once GEMM) identified

- Profiling (TN_STEP_TIMING) showed verify-batch cost ≈ 5.4× a single step: the Q4_K path is
  compute-bound on this host, so reading weights once per batch saves little. The batched
  kernels are bit-identical and never slower, so they stay; the honest conclusion is recorded in
  the plan (speculative decoding currently does not pay for Q4_K_M models here).
- Next perf levers, in order: fused Q6_K kernel (affects all Q4_K_M decode), decode-once
  multi-token kernels (18-C).

### 2026-10-18 — Phase 23 stage 1: an opt-in FIFO queue before true continuous batching

- Real continuous batching needs the generation loop split into a per-step state machine plus a
  multi-sequence batched forward — a large refactor of the core loop, left for a dedicated
  stage. The immediate user-facing problem (a second tab gets 429) is solved by FIFO admission
  with position feedback, which keeps the single-generation invariant the rest of the server
  relies on.
- 429 stays the default (documented API behaviour; loopback single-user workflows unchanged);
  `--queue-size` opts in. A linked list of stack-allocated waiters (not a ticket counter) lets a
  timed-out/disconnected waiter leave without stalling the line.

### 2026-10-18 — int8 KV: per-row absmax, opt-in, F32 default

- Per (layer, kv_head, pos) row scale keeps the read path a plain int8·float dot plus one
  multiply, which auto-vectorises on every tier (no new per-ISA kernels to maintain).
- Opt-in because greedy outputs change (numerically expected); memory/bandwidth win makes it
  the right choice for long contexts on RAM-limited machines — exposed as `--kv-type i8` and
  reported in `/v1/config`.
- Snapshot store stays F32-only rather than duplicating its copy paths for int8 now.

### 2026-10-18 — Phase 30 starts with best-of-N, not MCTS

- Best-of-N with the model's own mean log-prob is the useful, verifiable core of test-time
  compute on CPU: no second model, prompt shared via the prefix cache, and a clean pluggable
  score function where a PRM can slot in. Step-level MCTS needs KV snapshots per node and a
  reward model; both remain open (Phase 26's snapshot store is the planned mechanism).
- Completed candidates outrank truncated ones because pure likelihood favours repetitive loops
  (observed live). Default best_of = 1 (off), cap 8, all configurable.

### 2026-10-18 — Phase 22-SSM: Mamba via MoEConfig flag + per-layer router, verified by an independent reference

- Followed the existing per-family pattern (flag on MoEConfig, own weights/state structs, a
  branch in the layer loop) rather than a new "architecture vtable": it keeps the change local
  and every other path untouched. Weights/state hang off single pointers released by the
  existing `weights_free_pointers()`/`run_state_free()`, so no call site changed for cleanup.
- No llama.cpp/torch in the environment, so correctness is anchored by a from-scratch numpy
  Mamba reading the same GGUF (tooling-only Python), compared on real weights.
- Recurrent models share one predicate (`moe_is_recurrent`) for "cannot rewind/batch positions",
  replacing scattered `has_linear_attn` checks in the cache/spec-decode paths.

### 2026-10-18 — Phase 27: ship head-parallel attention by default, keep the tiled kernel opt-in

- Measured before deciding: the online-softmax tiled kernel is at parity with the standard
  three-pass loop on this hardware (head_dim 64: per-row dot/saxpy calls dominate, not memory
  traffic), so it is selectable (`--attn-kernel tiled`) but not the default.
- The serial per-head loop was the real cost at long context (≈34 ms/token at 4096 ctx across 30
  layers). Heads are independent (own score row, own output slice), so dispatching them over the
  existing pool is bit-identical and gave 1.2–2.2× decode. Threshold default 64 from a sweep
  (64: 92.6 tok/s vs 256: 77.8, 5-run means); configurable, 0 disables.
- 27.2 (tiled int8 matmul) skipped: legacy path, already 10× faster via 3.2.

### 2026-10-18 — Phase 26 as an LCP-scanned snapshot store, not a radix tree; default budget 256 MB

- An entry costs `len × n_layers × kv_heads × head_dim × 8` bytes (≈46 KB/token on
  SmolLM2-135M), so a RAM budget holds tens of entries; scanning them for the longest common
  prefix costs microseconds versus milliseconds per forward token. A radix tree would only pay
  off with thousands of entries and needs shared-KV page bookkeeping (Phase 23 territory).
- Snapshots are taken after every generation (copy cost ≈ one memcpy of the sequence's KV) and a
  continuation of the same conversation replaces its older entry, so one conversation uses one
  entry. Clearing takes the generation mutex because it mutates generation state.
- Default 256 MB (`--prompt-cache-mb`), documented and configurable; 0 restores Phase 21.5-only
  behaviour.

### 2026-10-18 — Phase 21.5 prefix cache: single slot in the KV module, resume-not-copy, on by default

- Decision: keep one token record per RunState (`kv_cache/prefix_cache`) and resume the prompt
  loop at the longest common prefix, instead of snapshotting/copying KV blocks. The server runs
  one generation at a time on one RunState, so a single slot captures the dominant win
  (multi-turn chat re-sends the history) with zero KV copying. A multi-entry radix tree + LRU
  (Phase 26) needs per-entry KV storage and stays open.
- On by default (`--prompt-cache on`): verified output-identical, so there is no quality
  trade-off; per-request `cache_prompt: false` and the UI toggle exist for benchmarking/debug.
- Disabled automatically where unsound: recurrent linear-attention state (Qwen3.5/3.6), after a
  vision prefill, and once positions wrap the sliding window.

### 2026-10-18 — Front-end configurability (Phase 22-UI) + Phase 33 watermarking: server-published config, one GenerationParams value, statistical (not HMAC) green list

- Context: goal "complete the missing features of the architecture doc + implementation plan,
  keep branding, no hardcoding, everything customisable at the front end". The web UI exposed
  only temperature/top-p/max-tokens with hardcoded defaults and limits; the engine had several
  knobs (top-k sampler existed but was unreachable, seed ignored) with no API/UI path.
- Decision 1 — **`GET /v1/config` is the single source for the UI.** Defaults (from CLI flags),
  valid ranges (mirroring the C sanitizers), feature flags and the UI title are served by the
  engine; the Svelte app renders every control from it and stores only per-viewer *overrides*
  in localStorage (with a reset action). Rejected: duplicating defaults in JS (drifts from the
  engine) and server-side persistence of UI prefs (multi-user state the engine has no business
  owning).
- Decision 2 — **`GenerationParams` + `generate_ex()` instead of growing positional
  parameters.** `generate()`/`generate_with_callback()` stay as wrappers so the ~20 existing call
  sites (spec-decode, agent loop, RAG, tests) are untouched. Per-request values resolve over the
  server defaults via a `set_mask` on `ChatRequest` (absent field → server default).
- Decision 3 — **Sampler chain order**: penalties → watermark → (greedy) → top-k → min-p →
  temperature → top-p. With neutral settings it is bit-identical to the old cascade (verified by
  unit test against the legacy path and by identical greedy md5 vs the previous commit). In JSON
  mode the grammar mask runs *before* top-k/min-p so truncation can never remove every legal
  token.
- Decision 4 — **Watermark = keyed splitmix64 partition, not HMAC-SHA256** (plan stub). The
  Kirchenbauer scheme needs only a keyed pseudo-random green list; hashing every vocab entry with
  SHA-256 per step would cost more than the forward pass on small models. Detection dedups
  bigrams (independence assumption of the z-test). Default γ=0.25, δ=2.0, z≥4.
- Decision 5 — **Stop sequences hold back possible prefixes** rather than truncating after the
  fact, because streamed bytes cannot be recalled.
- Branding: new UI pieces follow `docs/design/ui-ux-principles.md` (terminal `>_` mark,
  monospace for values/labels, single green accent for state only, borders not blur). The title
  is configurable (`--ui-title`, default `project-zero`) and comes from `/v1/config`.
- Not done this pass (remaining plan phases, still open):
  22-SSM, 23 PagedAttention/continuous batching, 25 audio, 27 cache tiling, 28 distributed,
  29 WASM sandbox, 30 MCTS/PRM, 31 NVMe tiering, 32 TTT, 36 text-to-image, 18-B/19-B follow-ups,
  2.4/2.5 RAM budget.

### 2026-09-24 — Phase 19 (LoRA adapters) scope: generic dense/GQA path only, RunState-carried not parameter-threaded, format-agnostic application, GQA kv_dim fix found via a real adapter

- Context: the user picked Phase 19 (LoRA Adapters — never previously implemented, per
  `docs/architecture/IMPLEMENTATION_PLAN.md`'s own stub) as the next feature immediately after
  Phase 18. The plan-file stub specified a fused-per-format kernel
  (`ternary_matmul_with_lora()`) and a single shared A/B pair per layer; both were revised during
  planning/implementation, and a real correctness bug was found (and fixed, same pass) via
  end-to-end testing against an actually downloaded HuggingFace LoRA adapter.
- Decision 1 — **format-agnostic `lora_apply()`, not a fused per-format kernel**: since A/B are
  always dequantized to F32 at load time, the LoRA delta computation is 100% independent of the
  base weight's quantization format (ternary/Q4_K/F16/Q2_0/F32) — one generic function that adds
  the correction after any base matmul completes covers every format this engine supports, rather
  than a fused kernel that would only work for the ternary path the plan stub specifically named.
- Decision 2 — **per-module `LoRAModule *` arrays, not one shared A/B pair**: the plan stub's
  struct (`float **lora_A; float **lora_B;`) only has room for one A/B pair per layer, but a real
  adapter has independent matrices per target module (`q_proj` and `v_proj` are different
  matrices, not a shared pair). `LoRAWeights` gets one `LoRAModule *` array per of 7 target
  module types instead, `NULL` when that target isn't in the adapter's `target_mask` (mirrors
  `weights.h`'s own NULL-for-inapplicable-module convention).
- Decision 3 — **`RunState.active_lora`, not a new `transformer_forward()` parameter**: recon
  before implementation found `transformer_forward()` has ~20 real production call sites
  (`generate.c`, `spec_decode.c` ×5, `vision_bridge.c`, `vision_pipeline.c`, `agent_loop.c`,
  `output_inject.c`, `reasoning_generate.c`, `rag/embedder.c`) plus ~15 test call sites — a new
  required parameter would force touching essentially every one of them, most of which (RAG
  embedding, vision prefill, hidden reasoning) have no business ever applying a *different* LoRA.
  Added one field (`const LoRAWeights *active_lora;`) to the already-`memset`-zeroed `RunState`
  instead — every existing caller gets `active_lora == NULL` for free, zero call sites touched,
  no signature change to `transformer_forward()`/`attention_forward()`/`ffn_forward()` at all.
  Only `main.c` sets it, once, right after `--lora` loads successfully.
- Decision 4 — **scope: generic dense/GQA attention+FFN path only, single-token, this pass**:
  `attention_forward()`/`ffn_forward()` only, not `_batch()`, not MLA, not Qwen3-MoE, not
  Qwen3.5/3.6 hybrid, not MoE-FFN. Covers the architecture the overwhelming majority of public
  HuggingFace LoRA adapters target (Llama/Mistral-style dense/GQA, including this repo's own demo
  model). Documented as a follow-up ("Phase 19-B") in `IMPLEMENTATION_PLAN.md`, same staged-scope
  precedent Phase 18 used for its own batched-kernel format coverage — not silently dropped.
- Decision 5 — **GQA `kv_dim` bug, found and fixed via real-adapter end-to-end testing**: the
  first implementation hardcoded `dim` as both the input *and* output width for K/V modules in
  `lora_load.c`'s per-target shape table. This is wrong on any GQA model (K/V project
  `dim -> kv_dim`, not `dim -> dim`) — including this project's own demo model
  (SmolLM2, `n_kv_heads=3 < n_heads=9`, `kv_dim=192 != dim=576`). Went undetected by the
  synthetic unit tests (which happened to use non-GQA configs for the Q/K/V case) and was only
  caught by downloading a real PEFT LoRA adapter for SmolLM2 from HuggingFace
  (`CTU-ai-lab/SmolLM2-135M-LoRA-Adapter`, targeting `q_proj`/`v_proj`) and running it through the
  actual converter + loader + engine — `lora_load()` failed with "truncated/OOM reading target 2
  layer 20 A" because the loader expected 3x more bytes for V's B matrix than the file (correctly)
  contained. Fixed in the same pass, per the project's bug-fix policy: added `kv_dim` to the
  `.lora.bin` header (validated against the base model's `config_kv_dim(cfg)`, same as
  `dim`/`hidden_dim`/`n_layers`), corrected the K/V shape-table entries, added `--kv-dim` to
  `convert_lora.py`, and added two dedicated regression tests
  (`test_lora_load_rejects_kv_dim_mismatch`, `test_lora_load_gqa_kv_shape`) to
  `tests/test_lora.c` so this class of bug can't silently regress. Full detail in
  `docs/ai/mistakes.md`'s 2026-09-24 entry.
- Not adopted: a fused per-format kernel (rejected per Decision 1 — would only work for ternary);
  a single shared A/B pair (rejected per Decision 2 — doesn't model real adapters); threading a
  new `transformer_forward()` parameter (rejected per Decision 3 — ~35 call sites, most needing
  manual "pass NULL" review, for zero behavioral benefit over the `RunState` field); covering
  MLA/Qwen3-MoE/hybrid/MoE-FFN/batched this pass (rejected per Decision 4 — real added scope for
  architectures the overwhelming majority of public LoRA adapters don't target).

### 2026-09-24 — Phase 18 (speculative decoding) scope: full batched verification, GGUF-only draft loading, no explicit KV rollback, narrowed matmul-format coverage for this pass

- Context: the user picked Phase 18 (never previously implemented, per
  `docs/architecture/IMPLEMENTATION_PLAN.md`) as the next feature, with two explicit hard
  requirements stated up front: (1) real speedup via batched multi-token verification, not a
  sequential scaffold; (2) `--draft-model <path>` as the *only* way to enable the feature — never
  a default or embedded path. Three rounds of codebase research before implementation began
  established several facts the original plan text (written before any of this research) didn't
  account for.
- Decision 1 — **full batched version, not a scaffold**: confirmed via research that the
  promised "2-3x on CPU" only materializes if the verifier checks all `spec_length` draft tokens
  in one batched forward pass (this engine is memory-bandwidth-bound; the win is streaming each
  weight matrix from RAM once and reusing it across N candidate activations, not N re-reads). The
  user confirmed via `AskUserQuestion` that they wanted the full batched version, accepting the
  larger scope (new batched GEMM kernels, a batched attention/FFN restructuring, a
  `SpecBatchScratch` buffer set — Stages 1-2) over a cheaper sequential-verification scaffold that
  would ship faster but deliver none of the promised speedup.
- Decision 2 — **Qwen3.5/3.6 hybrid models are excluded, refusing cleanly**: research found this
  engine's four attention families differ in batchability — dense/GQA, MLA, and Qwen3-MoE all
  share a "flat KV cache, write-then-causally-read" shape that batches cleanly with a local
  write-phase/read-phase restructuring, but the Qwen3.5/3.6 hybrid's Gated-DeltaNet
  linear-attention layers hold a genuinely recurrent state matrix that position N+1 must read only
  after position N's update has landed — not batchable without a chunked/parallel delta-rule
  algorithm rewrite, out of scope here. Speculative decoding refuses cleanly
  (`TN_ERR_UNSUPPORTED` from the batched-forward path, plus an explicit upfront check in
  `speculative_generate()` so callers never actually hit the per-call error in practice) rather
  than silently degrading or producing wrong output for these models.
- Decision 3 — **MoE-FFN batching deferred**: token→expert routing under batching is materially
  harder than dense-FFN batching (which expert(s) each of the N tokens routes to can differ token
  by token). Deferred; MoE layers fall back to `spec_length` sequential per-token
  `moe_ffn_forward()` calls inside the batch loop — a documented, explicit limitation (MoE models
  get partial speedup: attention batched, FFN not), not a silent gap.
- Decision 4 — **draft models load via the same GGUF loader as the verifier, not a separate
  raw-binary format**: the original plan text (written before Phase 34+'s GGUF-first direction
  existed) specified a raw-binary `DraftModel` struct with its own `mmap`+`config_read` path.
  Superseded during Stage 3/5 implementation: `load_gguf_model()` (factored out of `main()`'s
  existing GGUF-load block specifically to make this reuse possible, `is_primary` parameter gating
  the two primary-model-only side effects) already does everything a draft-model loader needs,
  so `draft_model_load()` is a thin wrapper around it with zero duplicated GGUF-parsing code.
  Native `.bin` models are not supported as draft models (GGUF-only, matching where the rest of
  the model-loading surface already is).
- Decision 5 — **no explicit `kv_cache_rollback()` function**: the original plan specified one
  (`kv_cache_rollback(RunState *s, const Config *p, int rollback_pos)`, resetting
  `s->current_pos`). Research found `s->current_pos` is dead weight for this feature —
  `sw_map_position()`/`sw_valid_count()` never read it — so no special-case rollback code is
  needed on the verifier side: the loop simply never advances its logical `pos` past the last
  accepted token, and any KV slots written for rejected draft positions are naturally overwritten
  the next time that logical position is actually reached — which is exactly what the corrective
  commit call (one real `transformer_forward()` per model, feeding the just-decided token at
  `pos + n_accept`, run at the end of every round) already does. Worked out during Stage 5
  implementation that this same corrective commit is needed on **both** models, not only the
  draft model as the original plan's KV-rollback section implied — the verifier's own KV cache
  also holds possibly-wrong entries whenever a draft token is rejected partway through the batch.
- Decision 6 — **matmul-format coverage for this pass**: only ternary-packed and F16 dense matmul
  get real batched kernels (the project's flagship BitNet path, and its default demo model's
  format). `Q4_K`/`Q4_K_X8`/`Q2_0`/`F32` fall back to sequential single-vector calls inside the
  batch dispatch helper — correct, but without the bandwidth win for those formats. Documented as
  a follow-up (Phase 18-B) rather than blocking this pass on covering every weight format.
- Not adopted: a sequential-verification scaffold (rejected per Decision 1); batching MoE-FFN
  routing in this pass (rejected per Decision 3 — real added complexity for a model family this
  repo's own demo model doesn't use); an explicit rollback function (superseded by Decision 5's
  "commit, don't roll back" design, which needed less new code and no `s->current_pos` semantics
  to maintain).

### 2026-09-18 — Added TSan as a third sanitizer tier (`make test-tsan`), scoped to concurrency-relevant tests only

- Context: executing `docs/reports/TEST_PLAN_2026-09-18.md`'s full test pass (TS-5.3), found TSan was
  entirely absent from this project's sanitizer coverage (only ASan/UBSan ran, via `make test`/`make
  debug`). TSan is incompatible with ASan/UBSan in the same binary, so it needed its own build variant
  rather than folding into the existing `debug:` target.
- Decision: added `CFLAGS_TSAN`/`LDFLAGS_TSAN` and a `make test-tsan` target that rebuilds `$(LIB_OBJS)`
  under `-fsanitize=thread` (reusing the existing per-file ISA-flag rules, keyed off ambient `CFLAGS`,
  via the `build/.variant` staleness guard added the same day) then links a **curated subset** of test
  binaries directly — `audit_threadpool_stress`, `test_threading`, `test_api_server`,
  `test_q4k_x8_matmul`, `test_q2_0_matmul` — rather than the full suite. Rationale: most of this
  project's ~30 test binaries are single-threaded and would add nothing under TSan while costing real
  CI time; the five chosen ones cover every genuinely concurrent surface (thread pool, parallel matmul
  dispatch, the API server's `generation_mutex` trylock semantics).
- Payoff: found a real data race on the first run (`ThreadPool.shutdown`, see `mistakes.md`
  2026-09-18) that ASan/UBSan structurally cannot detect (pure data races with no memory-safety
  violation are silent to both). Confirms the P0 priority the test plan gave this — TSan is the only
  sanitizer in this project's toolchain that can catch this whole bug class.
- Not adopted: running TSan on the full suite (would need per-test triage of single-threaded false
  "coverage" and slow down CI for no signal), or folding TSan into `debug:` (mutually exclusive with
  ASan/UBSan, which `debug:` exists to provide).

### 2026-07-31 — Fixed a real quantization-quality gap in the classifier INT8/INT4 path (GitHub issue #27, jpsoto)

- Context: GitHub user jpsoto commented on issue #27 that the classifier's runtime INT4 quantization was
  "a mere casting" that "completely ignores the whole issue of perplexity" — a legitimate, specific
  critique, not a vague complaint. Investigated and confirmed: `weights_build_classifier_quant()`
  (`src/core/weights.c`) computed ONE scale per ROW (e.g. one scale shared across all 4096 elements of a
  row) via pure max-abs, then rounded every element with that single scale — no block structure, no
  calibration, no error-aware search. This only affects the classifier/LM-head weights when
  `--classifier int8`/`int4` is explicitly requested or hardware-auto-selected (default is BF16); other
  dense weights are either zero-copy F32/F16/BF16 or pre-quantized Q4_K/etc. from the GGUF file (someone
  else's calibration, not ours). Confirmed via `grep -rn perplexity` across docs/README that this was a
  real, previously unacknowledged gap, not a documented tradeoff.
- Fix: switched to block-wise quantization (`TN_CLS_QUANT_BLOCK` = 32 elements/block, matching GGUF's
  own k-quant sub-block granularity) with each block's scale chosen via a small local search (9
  candidates, ±10% around the max-abs baseline) minimizing squared reconstruction error, instead of pure
  max-abs — `find_best_block_scale()` in `weights.c`. Consuming kernels (`parallel_matmul_i4/i8`,
  `src/math/parallel_matmul.c`) were rewritten to apply per-block scales instead of one scale per row;
  this required dropping the VNNI `dpbusds` fast path (its single row-wide bias correction — `true_dot =
  dpbusds_result - N*sum_qx` — is only valid when one scale covers the whole row's raw dot product, which
  no longer holds once every block has its own scale) in favor of the existing portable per-block FMA
  path (AVX512/AVX2/scalar tiers), applied per block instead of per row.
- Verification: `tests/test_classifier_quant.c` (new — there was zero test coverage for this path before,
  confirmed via `grep -rln` across `tests/`) checks reconstructed dot products against an independent
  full-precision reference and confirms per-block scales actually differ when block magnitudes differ
  (the direct, observable signature of the fix — the old scheme structurally couldn't represent this).
  38/38 assertions passing. Full `make release/test/debug` green on gcc and clang. Real end-to-end golden
  output ("The capital of France is Paris.") verified for BF16/INT8/INT4 on SmolLM2-135M, and a full
  Qwen3-8B load+generate with `--classifier int4` completed correctly (coherent output, no crash, no
  unreasonable load-time cost beyond this host's already-documented mmap/page-fault noise for a 5GB file).
- Measured quality improvement (standalone comparison script, realistic non-adversarial synthetic
  weights, RMSE of reconstructed logits vs. full-precision reference): INT8 error reduced **1.48x**
  (0.528% -> 0.358% of RMS reference magnitude), INT4 error reduced **1.36x** (8.947% -> 6.561%). Modest,
  honest, real improvements — not a dramatic fix, correctly represented as such rather than oversold.
  Block-wise granularity is the dominant lever (~1.24-1.46x alone); the error-minimizing search adds a
  smaller additional refinement on top.
- Not addressed (flagged, not silently skipped): full asymmetric (scale+min, k-quant-style) block
  quantization and calibration-data-driven error metrics remain a larger, separate follow-up — this pass
  fixed the specific "no block structure, pure max-abs" defect jpsoto identified, not a complete
  from-scratch GPTQ/AWQ-style calibrated quantizer.

### 2026-07-31 — Qwen3-8B brought up, benchmarked against llama.cpp, found slower, and root-caused instead of shipping a hand-wave

- Decision: user asked to run Qwen3-8B-Q4_K_M on pz and compare with llama.cpp. First attempt hit a real
  OOM (dequanting every Q4_K tensor to F32), then real garbage output (missing Qwen3 QK-norm, then a shared
  weight-type flag misdispatching Q4_K_M's mixed-per-layer quant types) — all three fixed and verified, not
  worked around. Once correct, pz measured 2.5-2.65 tok/s vs. llama.cpp's 4.0-4.8 on the same file/prompt/
  threads/host — user explicitly required a real fix, not documentation of the gap, so a deep RCA was run:
  read llama.cpp's actual AVX2 Q4_K kernel source directly (found it's nearly byte-identical to pz's own),
  measured T=1 vs T=4 scaling (3.5-4.5x, ruling out thread-pool overhead), and traced the real difference to
  llama.cpp's CPU backend transparently repacking Q4_K rows into interleaved 8/16-row super-blocks at load
  time with matching multi-row GEMV kernels — a genuinely different GEMV batching strategy, not an
  instruction-choice difference.
- Four attempts were tried in total, all honestly measured against the same 2.49-2.65 tok/s baseline:
  (1) software prefetch on the single-matrix dispatch — no measurable change; (2) a from-scratch,
  correctness-verified AVX-512 VNNI kernel — measured 33-40% *slower* (`dpbusd`'s raw output needs a
  separate scale-multiply this kernel's AVX2 path already fused for free), reverted; (3) a row-batched
  "grouped8" Q4_K repack mirroring llama.cpp's interleaved memory layout — measured *worse* (2.16 tok/s
  with prefetch, 1.72 without), reverted, because repacking only moved bytes around without adding real
  multi-row register interleaving; (4) a genuine bug fix — `attention.c`/`ffn.c` claimed in their own
  comments to quantize the shared input once and reuse it across Q/K/V (and gate/up), but that had only
  ever been wired up for the ternary path, so the Q4_K dense path (Qwen3-8B's actual path) was silently
  re-quantizing 3x/2x per layer — fixed and kept (verified via full gcc+clang release/test/debug, kept
  despite measuring no throughput change, since the eliminated O(n) work was always 2-3 orders of
  magnitude smaller than the O(d×n) matmul it fed). Real test coverage for Q4_K matmul was added
  regardless (`tests/test_q4k_matmul.c`) since it had none before this pass.
- User explicitly said "Fix it" after being shown the 4-attempt status, so a 5th attempt was made: a
  genuine multi-row interleaved Q4_K kernel (shared Q8K activation loads + independent per-row
  accumulator chains — the exact mechanism identified in the RCA, implemented directly rather than via a
  memory repack). Tried at 4-row granularity first: measured 2.00 tok/s, *worse* than baseline; disassembly
  showed real register spills even on this host's 32-register AVX-512VL file. Scaled back to 2-row (halving
  live-range pressure, confirmed via disassembly to spill much less): still measured *worse*, 2.19 tok/s. A
  clean same-session back-to-back A/B (baseline 2.72 -> 2-row 2.19 -> 4-row 2.00, all three within ~15
  minutes on the same host state) confirmed this was a real, monotonic regression, not noise. Reverted both
  variants (`git stash push` + `git stash drop`); working tree verified clean against the last pushed
  commit before and after.
- User said "Do it" in response to being asked whether to pursue llama.cpp's real combined technique
  (repack + multi-accumulator together — the one thing no attempt had tried). 6th attempt:
  `src/math/matmul_q4k_x8.c` is a byte-exact port of llama.cpp's actual `block_q4_Kx8` repack and
  `ggml_gemv_q4_K_8x8_q8_K` AVX2 kernel, transcribed directly from their cloned source, not
  re-derived — genuinely computes 8 output rows' partial products within a single SIMD register via
  blend/shuffle tricks against one shared activation load (true SIMD-lane parallelism, unlike attempt
  5's independent-but-serial accumulator chains). Given the transcription's complexity (a single wrong
  byte offset would silently produce wrong, not crashing, output), verified rigorously before trusting
  any benchmark: new `tests/test_q4k_x8_matmul.c` passed 56/56 assertions against an independent
  scalar reference on the first real run (both the AVX2 path and, separately, the scalar fallback
  forced via `-U__AVX2__`), with manually-inspected non-trivial output values ruling out a false pass.
  Wired into `gguf_loader.c`'s real dense-model load path (repacks any Q4_K projection with a row
  count divisible by 8, which covers all of Qwen3-8B's projections, once at load time). Full
  `make release/test/debug` green on gcc and clang, plus a clean from-scratch CMake build (the
  project's second, audit-CI build system, also updated). Measured 2.60 and 2.76 tok/s across two
  clean runs — statistically indistinguishable from the 2.51-2.72 tok/s baseline range. Never
  regressed in any run (unlike VNNI and both multi-row variants), so kept rather than reverted — the
  project's revert-on-evidence discipline is about reverting demonstrated *harm*, and there is none
  here, only an unproven win.
- Status: RCA complete and evidence-backed across six attempts (two kept: the redundant-quant bug fix,
  and the byte-exact x8 kernel port; four reverted: VNNI, grouped8, and both multi-row-only variants).
  The 6th attempt is the most informative result of the whole investigation: it directly falsifies the
  RCA's original working hypothesis (that llama.cpp's GEMV kernel design was the explanation) by
  reproducing that exact design, verified correct, without reproducing their speed. The gap is real,
  now investigated from six independent angles, and remains open — evidence now points away from
  GEMV-kernel efficiency and toward something broader (virtualized memory-subsystem behavior, the
  original bandwidth-profiling reading's own reliability given this host's noise, or optimizations
  elsewhere in llama.cpp's pipeline), none of which this session had the tooling (no `perf`/`vtune`) or
  host stability to isolate. Flagged explicitly for whoever picks this up next, not silently parked.
  Full chain in `docs/ai/mistakes.md` (2026-07-30/07-31 entries) and `README.md`'s Qwen3-8B section.
- Also fixed in the same pass: this host's clang-18 install was missing `libclang-rt-18-dev` (stale apt
  index — `apt-get update` resolved it), which had been silently skipping clang's ASan/UBSan test
  coverage. Not caused by this session's changes, but caught and fixed while verifying them, per the
  project's "fix any bug found in this pass" policy.

### 2026-07-24 — Full threads×SIMD×classifier sweep (52 configs); RCA for why INT4 classifier is slower than INT8/BF16
- Decision: after the F16/BF16 kernel fix (below) closed the single-sample pz-vs-llama.cpp gap,
  did the full sweep the user asked for: all 48 project-zero `--threads`(1-4)×`--simd`(4)×
  `--classifier`(3) combinations, plus llama.cpp's 4 thread counts (its only runtime-selectable
  axis) — in-repo report at `docs/design/reports/sweep-2026-07-24.html`, raw CSVs at
  `docs/design/reports/sweep_2026-07-24/`, screenshots at
  `docs/design/screenshots/sweep_2026-07-24/`.
- Methodology bug found and fixed mid-effort (full writeup in `mistakes.md`): the first pass used
  a short prompt + `--max-tokens 30`; the model hit EOS after 7 tokens, so every measurement was
  noise from a sub-200ms window. Reran all 52 configs with a long-form prompt and
  `--max-tokens 250` so every run generates 251 real tokens. This changed the numbers materially
  (peak dropped from a noise-inflated 84.7 to a real 69.0 tok/s) and changed the cross-engine
  conclusion from "one wide divergent gap" to "within ~3% at every thread count." A second bug
  (concurrent screenshot capture starving a running benchmark of CPU) was found and fixed the
  same way — never run two CPU-bound captures at once on this 4-core sandbox.
- RCA: INT4 classifier measured slower than INT8/BF16 at all 16 thread×SIMD combinations, holding
  even after the methodology fix (ruling out short-run noise as the cause) — this contradicts the
  classifier-quantization comment in `src/cli/main.c` estimating INT4 as faster. Root-caused
  against the actual kernel code (`src/math/parallel_matmul.c`'s `matmul_i4_task`, line ~570):
  1. INT4 weights are packed 2-per-byte, so every dot product needs a nibble-unpack step first.
     The fast unpack path (VBMI `vpermb`+`vpmultishiftqb`, 3 instructions/64 weights) needs
     AVX-512 VBMI, which this CPU doesn't have (confirmed via `/proc/cpuinfo`, same gap as the
     calibration SIGILL below) — so it falls back to the ~10-instruction SSE-interleave unpack
     (mask+shift+four `unpacklo`/`unpackhi`/`insert128` ops) on every 64 weights. INT8's kernel
     (`matmul_i8_task`) needs zero unpacking (1 byte = 1 weight already), so this is a real,
     large, INT4-only compute tax.
  2. That tax buys nothing on this model: SmolLM2-135M's classifier is 54.0 MiB at BF16, 27.0 MiB
     at INT8, 13.5 MiB at INT4, against a 33 MiB measured L3. INT8 already shrinks the classifier
     to fit in cache; INT4 shrinking it further saves bandwidth that was never the bottleneck
     (compute-bound, not bandwidth-bound, at this size) — so INT4 pays a real unpack cost to save
     bandwidth nobody needed.
  3. Confirmed the `--simd` flag doesn't affect this kernel at all — `simd_dispatch.c`'s dispatch
     table only covers the ternary-weight ops (rmsnorm/softmax/ternary matmul), not the classifier
     path, which explains why INT4 is uniformly slowest across all four SIMD rows in the heatmap
     rather than four separate coincidences.
  4. Separate, not-fully-confirmed qualitative finding: INT4 runs degenerate into looping
     repetition before the token budget is used up (BF16/INT8 stay coherent for all 251 tokens) —
     hypothesized as INT4's coarser per-row quantization (16 levels vs INT8's 256) pushing greedy
     decoding into a self-reinforcing loop, not yet verified against logit distributions.
- Status: root cause understood and documented; not fixed (a faster non-VBMI unpack path, e.g. a
  `pshufb`-based lookup table, is the natural fix but wasn't attempted this pass — flagged as a
  follow-up, added to `README.md`'s Help Wanted table rather than silently dropped).

### 2026-07-24 — RCA + fix: single-accumulator FMA dependency chain in the F16/BF16 GEMV kernels was latency-bound, not throughput-bound
- Decision: user noticed project-zero (54.95 tok/s) measured behind llama.cpp (58.8 tok/s) in a
  side-by-side SmolLM2-135M-Instruct F16 screenshot comparison and asked for a detailed RCA before
  any fix. Rejected the single-sample reading as a basis for either conclusion or action — repeated
  each engine 3x at T=1 and T=2 first. Result: at T=2 the two engines were statistically
  indistinguishable on this host (pz 56.20/56.81/57.92 vs llama.cpp 56.0/57.1/52.3 — pz's mean
  slightly *ahead*), so the original single-run "pz is behind" reading was itself run-to-run noise
  on a shared/virtualized host, not a reproducible deficit. At **T=1** (0 OS worker threads in
  project-zero's thread pool — see `threading/thread_pool.c`'s "caller-participates" design — so
  this isolates raw serial kernel throughput with zero dispatch/sync overhead from either engine),
  a real, consistent gap *did* reproduce: pz 29.85/28.21/29.98 (mean 29.35) vs llama.cpp
  32.4/34.0/33.0 (mean 33.13), ~13% every time, not noise.
- Root cause, found by reading llama.cpp's actual kernel source (cloned+built locally for this
  comparison) rather than guessing: `ggml_vec_dot_f16` (`ggml/src/ggml-cpu/vec.cpp`) unrolls
  **4 independent FMA accumulators** per SIMD width (`GGML_F16_STEP=32`/`GGML_F16_EPR=8` on AVX2 →
  4 accumulators of 8 each) specifically to keep multiple FMAs in flight and hide the ~4-5 cycle
  FMA latency (far longer than the FMA unit's 1-cycle throughput) — a standard, well-known
  technique. `parallel_matmul_f16` (`src/math/matmul_f16.c`) and `parallel_matmul_bf16`
  (`src/math/parallel_matmul.c`, the LM-head classifier kernel — the single largest matmul per
  token for most dense models, dim × vocab_size) both used a **single** accumulator per output row,
  making every FMA in the loop wait on the previous iteration's result: latency-bound, not
  throughput-bound. Same bug, same shape, in both kernels.
- Fix: rewrote both kernels' AVX2 and AVX-512 paths to use 4 independent accumulators (32-wide
  AVX2 / 64-wide AVX-512 outer loop, matching ggml's exact AVX2 layout), summed together only at
  the end, falling back to the original single-accumulator loop for the remainder and the existing
  scalar/8-wide tails unchanged. This is a pure reassociation of the same sum (same FMA count, same
  terms) — no algorithmic or precision-relevant change beyond normal floating-point reassociation.
- Verified, not assumed: re-ran the same T=1/T=2 x5-rep sweep after the fix.
  T=1: 34.20/34.64/32.75/32.16/34.93 (mean 33.74) — closes essentially all of the ~13% gap
  (llama.cpp's own T=1 mean: 33.13). T=2: 64.90/66.95/60.18/54.42/64.42 (mean 62.17) — now
  consistently *ahead* of llama.cpp's T=2 mean (55.13), not behind. Golden output unchanged
  ("The capital of France is Paris.") on every run before and after. Full `make release/test/debug`
  clean on **both gcc and clang** from a clean tree each time; additionally re-ran the real
  SmolLM2 model under the ASan/UBSan debug build specifically to stress-test the new
  4-accumulator load/FMA sequences for any out-of-bounds access — clean.
- Scope note: only the F16 and BF16 kernels were touched (the two formats this specific model and
  comparison actually exercise, and the two confirmed by evidence). The generic F32 kernel and the
  ternary/INT8/INT4 packed kernels were not inspected for the same single-accumulator pattern in
  this pass — flagged as a follow-up worth checking, not silently assumed fine.
- Status: ACCEPTED.

### 2026-07-24 — Added Qwen3-MoE (e.g. Qwen3-30B-A3B) GGUF loading support, fixing issue #32
- Decision: issue #32 (jpsoto) reported `[gguf_loader] missing tensor 'blk.0.ffn_gate.weight'`
  loading `Qwen3-30B-A3B-Q4_K_M.gguf`. Root cause: `weights_from_gguf()` only special-cased
  `deepseek2` and `qwen35`; `qwen3moe` (Qwen's actual MoE arch) fell through to the generic dense
  loader, which expects `blk.N.ffn_gate.weight` — MoE GGUFs instead have `blk.N.ffn_gate_inp.weight`
  (router) + stacked `blk.N.ffn_gate_exps.weight` (per-expert). This needed real new-architecture
  support, not a one-line patch — planned and implemented with a Plan-agent design pass first.
- Mid-implementation discovery (a real correctness risk, not an assumption to wave away): Qwen3's
  head_dim is independent of `dim/n_heads` (e.g. Qwen3-30B-A3B: dim=2048, n_heads=32 →
  dim/n_heads=64, but the real head_dim is 128), meaning Q/K/V projections are wider than `dim`
  (q_rows = n_heads*head_dim = 4096 ≠ dim). Reusing `attention_forward()`'s generic GQA branch —
  which sizes `s->q`/`s->xb`/`s->xb2` and the KV cache off `config_head_dim(cfg)`==dim/n_heads —
  would have silently overflowed those buffers. This is the *exact* bug class `mla_run_state.c`
  and `qwen35_run_state.c` already document and fix for their own independent-head-dim cases
  (confirmed by reading `qwen35_attention.c`'s `q35_full_attn_forward`, which uses fixed generous
  **static local buffers** and its **own** `q35_key_cache`/`q35_value_cache` for exactly this
  reason). Followed that established precedent rather than inventing something new:
  - New `MoEConfig.has_qk_norm` flag (like `has_mla`/`has_linear_attn`), reuses the existing
    `attn_head_dim` field (already there for qwen35) rather than adding another head-dim field.
  - New dedicated `qwen3moe_attention_forward()` (`src/transformer/qwen3moe_attention.c`) — plain
    GQA + per-head QK-norm before RoPE + full (non-partial) rotary, own static Q/K/V buffers, own
    output projection (input width q_rows, not dim — `attn_output.weight` is `[dim × q_rows]` for
    this arch, confirmed against qwen35's identical `wo` sizing pattern).
  - New `qwen3moe_run_state_alloc()/_free()` (`src/core/qwen3moe_run_state.c`) — own
    `qwen3moe_key_cache`/`qwen3moe_value_cache`/`qwen3moe_rope_freq`, correctly sized with
    `mc->attn_head_dim`; `main.c` passes `skip_kv_cache=mc.has_qk_norm` so the generic (wrongly
    sized) `key_cache`/`value_cache` is never allocated for this arch, mirroring qwen35's approach.
  - New `weights_from_gguf_qwen3moe()` loader: per-layer QK-norm tensors, GQA projections sized by
    `q_rows`/`kv_rows` (not `dim*dim`), and the deepseek2 branch's per-expert stride-slicing scheme
    reused verbatim (no shared experts, no leading dense layers for this arch — all layers routed).
  - Extracted `load_bf16_embedding_and_output()` out of `weights_from_gguf()`'s former
    deepseek2-only inline block so qwen3moe reuses it instead of duplicating ~35 lines.
- Testing (two-tier plan from the design pass, both required): (a) new
  `tests/test_gguf_loader_qwen3moe.c` — hand-builds a tiny synthetic in-memory `GGUFHeader`
  (`GGUFHeader`'s `tensors[]`/`meta[]` are plain fixed-size embedded arrays, confirmed in
  `include/core/gguf_reader.h`, so no real `.gguf` byte-serialization or multi-GB download is
  needed) and exercises `config_from_gguf`/`moe_config_from_gguf`/`weights_from_gguf` directly,
  asserts per-expert stride correctness (`moe_w1[0][0] != moe_w1[0][1]`, exact stride match), and
  runs one real token through `transformer_forward()` end-to-end (attention + MoE FFN + classifier)
  asserting finite logits — this is the first loader-level test in the repo (previously only
  `test_moe.c` existed, and it bypasses `gguf_loader.c` entirely). (b) Real-model verification
  against the actual `Qwen3-30B-A3B-Q4_K_M.gguf` (~18-19GB) from jpsoto's report, cross-checked
  against llama.cpp — **not run in this environment** (disk/network constraints for an 18GB+
  download were flagged up front); left as an explicit follow-up, tracked here rather than silently
  treated as done.
- Verification performed: `make release && make test && make debug`, **gcc and clang**, from a
  clean tree each time (`make clean` first — a prior pass in this same session briefly ran `make
  debug` before `make release`/`test` and hit a real but unrelated pre-existing Makefile fragility:
  `test_q2k_matvec`/`test_api_server` force `CFLAGS_RELEASE` for their own C++ link step regardless
  of global flags, so linking them against debug-instrumented `chat_template.o` — left over from
  the earlier `make debug` run — produced `undefined reference to __ubsan_handle_*` errors; the
  documented `release → test → debug` order avoids this). Zero new warnings, ASan/UBSan clean on
  both compilers, `test_gguf_loader_qwen3moe` passes on both including the real forward-pass token.
  This session's own test infrastructure bug caught along the way: the test initially crashed with
  a null-function-pointer SEGV (`pc=0x0`) because it never called `tn_simd_init()` —
  `tn_rmsnorm`/`tn_vec_dot`/etc. are function pointers that stay `NULL` until that runs (every real
  entrypoint calls it in `main.c`); fixed in the test, not a bug in the new loader/attention code.
- Risks/unknowns flagged honestly, not glossed over: the exact GGUF metadata key names
  (`qwen3moe.expert_count`, `.expert_used_count`, `.expert_feed_forward_length`,
  `.attention.key_length`) are inferred from the `deepseek2`/`qwen35` naming convention, not
  confirmed against a real file or llama.cpp's `qwen3moe` key table — this is exactly what the
  deferred real-model verification (b) above needs to confirm before fully trusting this fix
  against the actual reported file. Router top-k renormalization (`norm_topk_prob`) and QK-norm
  weight shape (assumed one `[head_dim]` vector shared across heads per layer) are likewise
  unconfirmed against a real file.
- Status: ACCEPTED for the synthetic-fixture-verified code path; real-model closure of issue #32
  is a tracked follow-up, not yet done.

### 2026-07-24 — Startup banner now always prints; piped/redirected output finally gets the plain text it was supposed to
- Decision: the 2026-07-16 entry below states the banner's intended invariant as "piped/redirected
  output (not a TTY) still gets plain text, so scripted/automated usage is unaffected" — but the
  actual code (`src/cli/banner.c:102`, `if (!is_tty) return;`) made `tn_banner_print()` a complete
  no-op for non-TTY output, printing nothing at all rather than plain text. This is why benchmark
  screenshots built from `tools/make_screenshot.py` (which renders a pre-captured *redirected*
  stdout `.txt` file, never a real TTY) never showed the "PROJECT ZERO" branding — the banner was
  never in the captured text to begin with. User explicitly asked that branding never depend on the
  CLI's invocation path (TTY or not, one-shot or REPL or `--server`).
- Fix: split `tn_banner_print()` following this codebase's own established idiom for TTY-dependent
  CLI rendering (`src/cli/progress.c`'s `tn_progress_format()` — a pure formatter taking `is_tty`,
  branching internally, no I/O of its own). Added `tn_banner_format_plain()` (`banner.c`/`banner.h`)
  — reuses the already-zero-I/O `compose_banner()` to render the same glyph content as a single
  plain block (`'#'`/`' '` characters, no ANSI, one trailing `\n` per row), with no cursor-movement
  escapes and no `nanosleep` pacing. `tn_banner_print()` now calls this plain path when `!is_tty`
  instead of returning early; the animated reveal+shimmer path (cursor-up `\x1b[%dA`, clear-line
  `\x1b[K`) is unchanged and still only reachable when `is_tty` is true, so no escape bytes can leak
  into non-terminal output. `src/cli/main.c`'s call site had its `if (stdout_is_tty) { ... }` wrapper
  removed — `tn_banner_print()` is now called unconditionally and branches internally.
- Verified, not just read: built with gcc, ran `./adaptive_ai_engine --model <bogus path> --prompt
  hi > out.txt 2>&1` (redirected, matching how benchmark captures are actually made) and confirmed
  the plain glyph block appears at the top of `out.txt` with zero `\x1b` bytes (`grep -c $'\x1b'` =
  0). Separately captured the same invocation through a real pty (`script -qec ...`) and confirmed
  56 ANSI escape sequences still present — the animated path is provably unchanged. New
  `tests/test_banner.c` (mirrors `tests/test_progress.c`'s pure-formatter-only convention) passes
  clean under gcc + ASan/UBSan: no ESC bytes, exactly 5 newlines, at least one glyph pixel, NULL/
  tiny-buffer safety.
- Status: ACCEPTED. Supersedes the "piped/redirected output ... still gets plain text" claim in the
  2026-07-16 entry below, which was aspirational rather than actually true until now — see
  `mistakes.md`'s existing writeup of the same gap (2026-07-16 entry there) for the full narrative
  of how the invariant was first stated.

### 2026-07-17 — Commit-bisected the 2.74 tok/s question instead of resting on a diff-based argument
- Decision: user asked for direct proof rather than accepting the earlier `git diff`-based
  reasoning — checked out the exact commit behind the 2.74 tok/s screenshot (`ce8e90d`) plus its
  parent (`34d3ac9`, pre-VNNI-kernel) in isolated git worktrees, rebuilt each, and reran the
  identical benchmark command, capturing real screenshots (not just log text) via the fixed
  capture tool. `ce8e90d` measured 1.40 tok/s today (not 2.74); `34d3ac9` measured 0.12 tok/s,
  matching the historical pre-VNNI baseline almost exactly — a built-in control proving the
  methodology does detect real code-driven gaps when they exist, which makes the *absence* of a
  gap between `ce8e90d` and current HEAD meaningful rather than a failure to look hard enough.
  Full evidence and screenshot paths in `mistakes.md`.
- Status: ACCEPTED — this closes the "is it code or host" question definitively for this benchmark.

### 2026-07-17 — Investigated why `auto` measured 1.19-1.24 tok/s vs the README's earlier 2.74 tok/s, instead of assuming noise
- Decision: user asked directly why the post-fix `auto` number was so much lower than the earlier
  benchmark's 2.74 tok/s for the identical default configuration. Ruled out the classifier fix as
  the cause via a real `git diff` (the default path is functionally unchanged), then got a live
  data point by re-running the exact original command rather than reusing old numbers or asserting
  "hardware noise" again. Found the re-run stalling for 5-10+ minutes at file-open and runtime-prep
  steps that historically take seconds, root-caused to first-touch-of-fresh-memory stalls (mmap
  populate, calloc zeroing) consistent with the underlying host being memory-pressured by other
  tenants — invisible to this guest's own memory/vmstat readings. Full evidence chain in
  `mistakes.md`. Confirmed final number: 1.24 tok/s, consistent with the classifier sweep's
  `auto` = 1.19 tok/s from the same session.
- Consequence: absolute tok/s numbers from this host are not comparable across separate sessions,
  only within a single, back-to-back sweep. Added this caveat to the README's benchmark section.
- Status: ACCEPTED.

### 2026-07-17 — Actually fixed the classifier no-op (materialization), not just warned about it
- Decision: the prior entry below (2026-07-16) fixed the classifier no-op bug with an explicit
  runtime warning, judging full per-format materialization too large a change to take on
  unprompted. User rejected that as insufficient ("Fix the no-op... No shortcuts, no honest
  explanations, no fooling around") and asked for the real fix. Implemented it: Q2_0-native models
  now materialize a BF16/INT8/INT4 classifier copy (dequantize Q2_0 → F32 → round to BF16 → reuse
  the existing `weights_build_classifier_quant()` for INT8/INT4), but **only when the user
  explicitly passes `--classifier`** (new `classifier_explicit` flag on `TnHardwareProfile`) — the
  default zero-copy path is untouched, so the multi-GB memory cost stays fully opt-in. Full detail
  in `mistakes.md`.
- Verified with real, differentiated numbers (strictly sequential, freshly recalibrated, idle host,
  4 threads): auto (zero-copy default) = 1.19 tok/s, bf16 = 1.13, int8 = 2.60, int4 = 2.62 tok/s.
  The fix is confirmed working — three formats now take three different code paths and produce
  three different results. Unexpected result: INT8/INT4 are ~2.2x faster than the zero-copy
  default despite reading more bytes, because the general VNNI int8/int4 kernel is more
  compute-efficient per element here than the specialized Q2_0 kernel — recorded in mistakes.md
  since it contradicts the naive "smaller format = faster" assumption.
- Verification: full gcc + clang release/test/debug, plus a from-scratch ASan/UBSan run with
  `$(LIB_OBJS)` genuinely instrumented (re-confirmed for this round too — the first attempt at this
  re-verification silently reused stale non-instrumented release objects via `make test` alone,
  caught by grepping the build log for the sanitizer flags on the changed files before trusting the
  green result) — all green, zero warnings, zero failures.
- Status: ACCEPTED.

### 2026-07-16 — Diagnosed the classifier BF16≈INT4 anomaly properly instead of accepting "noise" as the answer
- Decision: user rejected an initial "hardware measurement noise" explanation for why
  BF16/INT8/INT4 classifier runs measured identical tok/s, correctly pointing out that noise alone
  doesn't explain an exact match this precise. Traced it to a real bug: Q2_0-native models
  (Ternary-Bonsai-27B included) never actually read `--classifier` in `forward.c`'s dispatch — the
  flag is accepted, echoed, and even fed into a fake performance-ceiling calculation, but the
  actual LM-head matmul always uses the same zero-copy raw Q2_0 path regardless. Fixed (at the
  time) by adding an explicit runtime warning rather than implementing full per-format
  materialization — superseded by the real fix above, this warning-only version was not the final
  state. Separately confirmed the underlying virtualized host was *also* recycled mid-session
  (hardware genuinely changed between the thread-sweep and classifier-sweep measurements) — both
  facts are true, but the no-op dispatch bug is the actual reason the three classifier configs were
  indistinguishable, not the noise.
- Also changed the startup banner to match llama.cpp's actual (unconditional-in-a-TTY) behavior,
  after being asked why llama.cpp shows its banner in one-shot mode and pz didn't — read
  llama.cpp's source to confirm it has no interactive-vs-scripted distinction at all, then verified
  both the old and new pz behavior empirically via real pty captures rather than trusting the
  source read alone.
- Fixed a batch of pre-existing compiler warnings across `src/` and `tests/` on explicit reminder
  of the bug-fix policy (see mistakes.md for the full list) — all were genuinely pre-existing and
  unrelated to this session's main work, but "pre-existing" was correctly rejected as an excuse to
  leave them.
- Verification: full gcc + clang release/test/debug, plus a from-scratch ASan/UBSan run with
  `$(LIB_OBJS)` genuinely instrumented — all green, zero warnings, zero failures.
- Status: SUPERSEDED by the 2026-07-17 entry above.

### 2026-07-17 — Engineering highlights worth crediting explicitly (fact-checked before writing)
- Decision: user asked to record credit for specific technical work in this project's own docs.
  Declined to spawn research into social-media/psychological-persuasion framing for this (out of
  scope, and in direct conflict with this repo's own docs rule to stay factual and concise —
  `.claude/rules/docs.md`); instead verified each claim against the actual code/history before
  writing anything, and only recorded what checked out:
  1. **Q2_0/VNNI kernel connection (~29x speedup)**: Ternary-Bonsai-27B's GGUF tensors were tagged
     with a type ID mainline tooling reads as one format; computing real bytes-per-tensor against
     the file revealed PrismML's actual (non-canonical) packing, which turned out to be bit-for-bit
     compatible with this project's own AVX-512 VNNI ternary "w_enc bias trick" kernel. Connecting
     the two took Q2_0 matmul from ~1% of this host's DRAM bandwidth ceiling to ~29x faster. Fully
     documented in `mistakes.md` (2026-07-16, "Q2_0 matmul was 1% of this host's own bandwidth
     ceiling").
  2. **Activations quantized once per matmul call, not once per thread**: `parallel_matmul.c`'s
     dispatcher pre-quantizes the activation row a single time and passes the result to all worker
     threads (`parallel_matmul.c:145`), instead of each of T threads redundantly re-quantizing the
     same row — a real, verified efficiency choice, not new this session but genuine and worth
     citing when describing the kernel design.
  3. **Runtime ISA dispatch avoids cliff-edge failures on hardware lacking an extension**: the real
     fallback ladder is AVX-512VNNI → AVX-512 → AVX2 → scalar (ARM: dotprod → NEON), verified in
     `simd_dispatch.c` — not "SSE" as first described to me; corrected before writing it anywhere.
     The AVX-512VBMI CPUID-lying fix (`mistakes.md`, 2026-07-16) is part of this same dispatch
     discipline: verify a feature actually executes before trusting CPUID's claim of it.
  4. **Single binary, dual weight-format support** (native packed-ternary + dense/quantized GGUF,
     no per-model rebuild) is a real, inspectable property of this codebase's architecture — worth
     stating as a differentiator in the benchmark writeup, scoped as an existing engine capability
     rather than something delivered in this session.
  - **Correction (2026-07-17), on user pushback:** originally declined to credit "our VNNI ternary
    kernel is tighter than bitnet.cpp's own reference implementation," reasoning no benchmark
    against bitnet.cpp existed *in this specific session*. User correctly pushed back — the bar for
    "is this true and ours" isn't "did I personally re-run it this chat," it's "does real, verified
    evidence exist." It does: the 2026-06-21 decision-log entry above documents a controlled,
    same-SIMD/same-thread/same-precision measurement (methodology in `BENCHMARK_REPORT.md`
    Addendum AP) showing Project Zero beats Microsoft's own `bitnet.cpp` on BitNet b1.58 by
    +19-37% at every thread count, BF16 head-to-head — a real, apples-to-apples result, not the
    broader uncontrolled "up to 5.4x" headline number (which mixes each engine's own best SIMD
    pick and is a different, less rigorous claim). That controlled +19-37% number is the accurate,
    defensible form of claim #1 and is now credited on that basis.
- Status: ACCEPTED — see README.md's benchmark section for where this is surfaced publicly.

### 2026-07-16 — Fixed a real SIGILL crash found while benchmarking classifier precision (bf16/int8/int4)
- Decision: while collecting a `--classifier` throughput sweep for benchmark documentation, every
  run crashed with `SIGILL` on this host. Root-caused (via `gdb`) to AVX-512VBMI code executing
  despite this specific virtualized (Firecracker) host's CPUID advertising VBMI support it cannot
  actually retire. Fixed rather than working around it (e.g. by just disabling calibration or the
  classifier sweep), per the "any bug found gets fixed in the same pass" policy — this crash would
  hit any user on similarly-virtualized hardware on their very first run, not just this benchmark.
  Full technical detail in `docs/ai/mistakes.md`.
- Fix shape: added a one-time, execution-verified runtime check for AVX-512VBMI
  (`sigaction`+`sigsetjmp` self-test in `cpu_features.c`) instead of trusting CPUID alone, and
  converted the two consumer call sites (`bitunpack2_vnni.h`'s Q2_0/ternary unpack,
  `parallel_matmul.c`'s INT4 classifier unpack) from compile-time-only `#if TN_HAS_AVX512VBMI`
  branching to compiling both the VBMI and non-VBMI paths always, dispatching via the verified
  runtime flag.
- Status: ACCEPTED. Verified end to end: cleared the calibration cache and re-ran
  `--classifier int4` (the exact crashing scenario) — calibration now completes both phases and
  generation proceeds normally.

### 2026-07-16 — Reversed the "flag, don't fix" call on both remaining items after user pushback
- Decision: the prior entry below deferred 2 items (Q2_0 batch/MoE VNNI path, byte-level BPE
  detokenizer) as "flagged instead of fixed." User directly challenged that ("Why did u not fix
  the remaining 2?"). Re-examined both from scratch rather than re-justifying the original
  deferral, and implemented both — see `docs/ai/mistakes.md`'s top entry for full technical
  detail. Both original blockers turned out to be weaker than assessed: the batch path had *no
  real caller at all* (not just "off the hot path"), and the detokenizer's assumed need for
  cross-call state didn't actually exist (byte-level concatenation is inherently stateless).
- While re-verifying under genuinely sanitizer-instrumented library objects (a gap in this
  session's own prior verification — `make test` alone does not actually instrument
  `$(LIB_OBJS)`, only the test files; see mistakes.md), found and fixed 2 more independent,
  pre-existing memory-safety bugs: a heap-buffer-overflow in the AVX-512BW LUT ternary kernel
  (`ternary_matmul_lut_avx512bw.c`, an unnecessary 64-byte SIMD load where only 32 bytes were ever
  used) and a 4x buffer under-allocation in `test_moe.c`'s test harness (`moe_gate_w` sized for
  `tn_i8` when the router reads it as `float`). Both fixed per the "any bug found gets fixed in
  the same pass" policy.
- Verification: `make release`, `make test` (release-mode), a full ASan+UBSan test run with
  `$(LIB_OBJS)` and all test binaries freshly compiled under sanitizer flags in one invocation
  (not the ordering-dependent `make debug` step, which is a no-op here — see mistakes.md), and
  `make debug` (main engine binary) from a clean tree — all green, for both gcc and clang.
- Status: ACCEPTED. Both items closed; no known open shortcomings remain from the Qwen 3.6
  benchmark work as of this entry.

### 2026-07-16 — Closed the Q2_0 perf gap and the remaining chat-template gaps on explicit request
- Decision: given a direct follow-up request to "fix all shortcomings" from the earlier Qwen 3.6
  benchmark (this same day), implemented the deferred Q2_0 VNNI kernel and the contained
  chat-template gaps (`|items` filter, tuple-unpacking for-loops, `loop.previtem`/`nextitem`,
  method calls on literals) rather than leaving them as documented-but-unaddressed. Left two
  items deliberately out of scope, each re-flagged explicitly rather than silently fixed or
  silently dropped:
  1. The Q2_0 *batch* matmul path (`parallel_matmul_q2_0_batch`, used for MoE per-expert
     routing) still uses the portable decode+FMA kernel. Ternary-Bonsai-27B is dense (MoE
     disabled), so this was never on the measured hot path this session, and extending the same
     VNNI trick to it wasn't verified against a real MoE+Q2_0 model.
  2. The byte-level-BPE detokenizer's incomplete GPT-2 byte-unicode reverse table (mojibake on
     non-ASCII output) — a real, pre-existing, unrelated-to-Qwen-3.6 bug found via a screenshot
     review, but a stateful rewrite of a function on every model's hot decode path, with zero
     existing non-ASCII test coverage to verify against; see mistakes.md for the full reasoning.
- Benchmark results (before -> after the VNNI kernel), same prompt, same host, 4 threads,
  greedy decoding: project-zero generation throughput went from ~0.11 tok/s to **~3.24 tok/s**
  (~29x) on the real model. Verified as a genuine speedup and not a correctness regression by
  comparing the exact sampled-token-ID sequence at matching generation steps before and after —
  identical for every step checked (both engines' greedy argmax agreed token-for-token), and a
  full 256-token completion was re-captured end-to-end producing the same coherent
  reasoning-then-answer response as before the optimization.
- Correctness verification method for the new VNNI kernel specifically: a dedicated unit test
  (`tests/test_q2_0_matmul.c`) comparing it against an independent reference decode path
  (`gguf_dequant_q2_0`, unrelated to either matmul kernel) across single-block/multi-block/
  real-model-dimension/non-block-aligned/all-zero-activation cases, run under full ASan+UBSan
  instrumentation of every object involved (not just the test file — see mistakes.md's note on
  why the first version of this test had false failures and how that was root-caused with a
  one-hot activation probe before concluding the kernel itself was correct).
- Status: ACCEPTED. gcc+clang release/test/debug all green (including the 2 new test binaries);
  real-model output re-verified coherent and consistent with the pre-optimization baseline.

### 2026-07-16 — Qwen 3.5/3.6 hybrid-attention support: architecture, benchmark engine, and scope
- Decision: implement full Qwen 3.5/3.6 (Gated DeltaNet + Gated-Attention hybrid) support,
  targeting `prism-ml/Ternary-Bonsai-27B-gguf` specifically, following the existing `has_mla`
  precedent (extend shared `MoEConfig`/`TransformerWeights`/`RunState` structs with
  `q35_*`/`has_linear_attn`-gated fields rather than new per-arch types).
- New tensor format: added `GGML_TYPE_Q2_0`/`gguf_dequant_q2_0`/`parallel_matmul_q2_0` for
  PrismML's ternary Q2_0 packing. Confirmed empirically (bytes-per-tensor computed from the real
  downloaded file, cross-checked against llama.cpp discussion #22019) that this specific file uses
  the **group-128** variant (34B/128 elems, 2.125 bpw), not mainline ggml's canonical **group-64**
  `block_q2_0` (18B/64 elems) — both share GGUF type ID 42, so the group size had to be derived
  from the file, not the type. Zero-copy: token embedding and LM head stay Q2_0-raw (dequantizing
  either fully to F32 would need ~5GB), dequanted per-row/per-token on demand.
- Benchmark engine choice: built **PrismML-Eng/llama.cpp** (the `prism` branch), not mainline
  ggml-org/llama.cpp, specifically because mainline's CPU/Metal Q2_0 kernel only covers the
  group-64 packing and cannot load this project's actual downloaded group-128 file without a
  second multi-GB download of a different GGUF variant. The fork's `QK2_0` constant (128) was
  checked in `ggml-common.h` before building to confirm compatibility with the exact file already
  on disk, letting both engines benchmark the identical `.gguf`.
- Full-model verification method: rather than trusting code review alone against the reference
  source (`src/models/qwen35.cpp`/`delta-net-base.cpp` in the same clone), correctness was proven
  by running the identical prompt through both engines and requiring matching, coherent output —
  this is what actually surfaced the final remaining bug (a transposed conv1d kernel read; see
  `mistakes.md` 2026-07-16 item 6) that line-by-line math comparison against the reference source
  had missed. Tokenization/chat-template rendering were separately confirmed byte-identical via
  `llama-tokenize -f <rendered_prompt.txt> --ids` against project-zero's own `--verbose` dump.
- Scope boundary: Q2_0 matmul performance (currently scalar-decode-to-stack-buffer +
  AVX2 FMA per 128-element block) was explicitly left unoptimized — the task was correctness +
  running the model + benchmarking existing behavior, not a performance pass. This shows up
  directly in the benchmark: project-zero's Q2_0 kernel is markedly slower than the reference
  engine's (see the benchmark artifact for numbers on this specific 4-core host). Flagged as a
  known, deliberately out-of-scope follow-up rather than silently accepted.
- Status: ACCEPTED. Full architecture verified end-to-end against the real 27B model: gcc+clang
  release/test/debug all green (incl. new `tests/test_chat_template.c`, 18 cases), coherent
  reasoning output produced and cross-checked token-for-token against the reference engine's
  continuation of the same prompt.

### 2026-07-16 — Process decision: bugs get fixed on discovery, not just logged
- Decision: any bug found during a task — including pre-existing ones unrelated to what's being
  worked on, surfaced incidentally via ASan/UBSan/ThreadSanitizer, manual/screenshot review, test
  failures, or code reading — gets fixed in the same pass. "Pre-existing" or "unrelated to this
  change" is no longer an acceptable reason to leave a confirmed real defect in place.
- Trigger: a ~1.2MB ASan leak (49k+ allocations) surfaced while verifying the Phase 22.5 CLI
  banner/spinner work was initially treated as a pre-existing, out-of-scope finding and merely
  documented. On follow-up, traced to two real, small, fixable bugs — (1) `tokenizer_free()` in
  `src/cli/main.c` was gated on `args.tokenizer_path`, which is unset for the common GGUF-auto-
  load tokenizer path, so cleanup silently never ran; (2) `GGUFHeader`'s heap-allocated
  string-metadata copies (`parse_meta_entry` in `src/core/gguf_reader.c`) had no corresponding
  free function at all. Both fixed same-session; see `docs/ai/mistakes.md` (2026-07-16) for the
  full writeup.
- Canonical rule added: `docs/ai/engineering-rules.md` § "Bug-fix policy" — only exception is a
  fix requiring a large architectural change, which must be flagged to the user explicitly
  rather than silently fixed or silently left. Synced to all adapters (`.claude/rules/core.md`,
  `.github/instructions/core.instructions.md`, `.agents/rules/core.md`).

### 2026-07-15 — Phase 22: Web UI & API/DX hardening — tech + scope decisions
- Decision: project-zero has no UI/UX beyond a raw JSON API and a plain-text CLI (confirmed:
  no `ui/`/`web/`/`static/`/`.html`/`package.json` anywhere pre-Phase-22; `src/api/http_server.c`
  exposed only `GET /v1/models`, `POST /v1/chat/completions`, `GET /health`). Closing the gap vs.
  leading engines (llama.cpp server, Ollama, LM Studio) requires a web chat UI, HTTP API
  hardening (CORS/auth/metrics/OpenAPI), and CLI/REPL polish (color/progress/markdown).
- Web UI tech: **Vite + Svelte** SPA (a lighter analogue of llama.cpp's SvelteKit server UI — no
  SSR needed since the C server only serves static files), built via an npm step used only by
  *contributors* touching `webui/src`. The built `webui/dist/` bundle is embedded into the C
  binary as a generated, **git-committed** byte-array TU (`src/api/webui_bundle_generated.c`),
  so ordinary `make release`/`cmake --build` and CI stay 100% Node-free by default — mirrors
  llama.cpp's own build-then-embed pattern. `make webui-bundle` (opt-in, never in `all`/`test`)
  regenerates it; a `webui.yml` CI job scoped to `webui/**` fails on drift.
- Scope decision (concurrency): the HTTP server's single-threaded/serial `handle_connection()`
  model is **rearchitected** to per-connection threads + a `generation_mutex` (only one
  `generate_with_callback` in flight at a time; second concurrent chat request gets `429`), so
  the web UI's static assets and Stop/Cancel button aren't blocked behind an in-flight
  generation. This is a real concurrency change to `http_server.c`, not pure presentation —
  verified with ThreadSanitizer in addition to the usual ASan/UBSan pass.
- Scope decision (image upload): included now. Requires extracting `main.c`'s inline
  vision-loading block into a reusable `multimodal/vision_pipeline.c` function callable from
  both the CLI and `--server` mode, plus raising `HTTP_MAX_BODY_BYTES`/`CHAT_MAX_CONTENT` to fit
  base64 images.
- Mandatory verification additions (user-specified, apply project-wide going forward for this
  kind of change): (1) any refactor of existing non-UI code done in service of a UI change (the
  two items above) must be verified with a before/after run of every currently-tested model,
  timestamped raw-output screenshots, and a text+tok/s diff against baseline — extends the
  existing golden-output/A/B practice, does not replace it; (2) every UI/UX screenshot (web +
  CLI) is graded against a written design-principles reference (`docs/design/ui-ux-principles.md`)
  via independent image review before being accepted, looping fix→recapture on failure.
- Capture tooling: investigated `docs/tty_bitnet.png`/`demo_bitnet.gif` — confirmed **manually
  captured**, no script/tool/CI step produces them (repo-wide search for vhs/asciinema/ttyrec/
  `.tape` files found zero hits). Phase 22 introduces the first real capture tooling: Playwright
  (headless Chromium, pre-installed in this environment) for the web UI, and a scripted terminal
  capture for the CLI/REPL (see `docs/design/ui-ux-principles.md`/Phase 22.4 notes for the exact
  tool, since `vhs` requires `ttyd`+`ffmpeg` which are not present in this environment).
- Full design: see the Phase 22 plan; sub-phases 22.0 (docs) → 22.1 (API hardening) → 22.2 (web
  UI) → 22.3 (CLI polish) → 22.4 (design QA/regression/README).

### 2026-06-21 — Claim corrected to same-SIMD/same-thread/same-precision; hero = beats bitnet.cpp
- Decision: The README headline claims only what holds apples-to-apples. Fresh three-engine
  measurement on one Xeon (same SIMD, per-thread, matched precision) shows: Project Zero
  beats Microsoft `bitnet.cpp` on BitNet at every thread (+19…+37%, BF16 head; 1.80× / 95%
  DRAM ceiling tuned), and on dense SmolLM2 beats `llama.cpp` at 1–3 threads but trails at the
  4-thread peak (−12%). So **drop any blanket "beats llama.cpp"**; hero = beats bitnet.cpp +
  only single no-dep binary running ternary AND dense. DeepSeek MoE 7× gap stays visible.
- Wording: marketing copy/PNGs must **not** use the word "honest" (reads as justifying);
  state facts confidently instead. (Internal docs may still discuss honesty.)
- Methodology: TG steady-state; PZ via `[gen]` over 128 tok; competitors via `llama-bench
  -n 128 -r 5`; warm cache; one test at a time; full results in BENCHMARK_REPORT.md Addendum AP.
- Gotcha (recorded): the container's host CPU migrated mid-session (Xeon 2.10→2.80 GHz; the
  2.80 lacks `avx_vnni`), which SIGILLs native-built competitor binaries and cripples
  bitnet.cpp's i2_s kernel (0.58 tok/s). PZ is unaffected (runtime SIMD dispatch). Comparison
  numbers are from the 2.10 GHz host where both engines had their VNNI kernels; live tty/video
  demos are PZ-only on the current host and labelled as such.
- Assets added: `docs/benchmark_bitnet.png`, `docs/benchmark_smollm2.png` (bar charts),
  `docs/tty_bitnet.png`, `docs/tty_smollm2.png` (live terminal captures), `docs/demo.webm`.

### 2026-06-20 — README repositioned as a "claim + proof" star-conversion page
- Decision: Lead the README with an honest performance claim ("beats `llama.cpp`/`bitnet.cpp`
  in some configs"), an above-the-fold benchmark table, visual proof, a one-command `make demo`,
  and exposed audit/QA links. Detailed technical content (CLI, architecture, DeepSeek, limits)
  is kept below, nothing removed.
- Honesty rule (binding): every headline win states its config; the losses stay visible —
  DeepSeek-V2 MoE ~7× behind llama.cpp (expert scatter) and SmolLM dense losing at T=1–2.
  Audience is systems devs who will scrutinize; an overclaim that doesn't survive `make demo`
  costs more credibility than it gains.
- Added: `make demo` target (downloads SmolLM2-135M GGUF, runs golden prompt; tokenizer is
  embedded so no `--tokenizer`), `docs/GROWTH_STRATEGY.md` (distribution playbook), and three
  committed proof images under `docs/` (fresh-Xeon terminal card + two OpenBenchmarking result
  screenshots, rendered via headless Chromium / Playwright).
- Reproduction note: the cloud host is itself an Intel Xeon 2.10 GHz / AVX-512 VNNI, so the
  fresh run (BitNet 40.42 tok/s, SmolLM2 142.39 tok/s, INT4) is legitimately comparable to the
  documented Xeon numbers. Project Zero reads BitNet only from native `.bin` (no ternary-GGUF
  support), so the BitNet model was converted from HF safetensors; bf16 tensors were re-encoded
  to f32 first because `convert_hf_bitnet.py` uses numpy (no bf16 slicing) — a one-off
  workaround, the committed tool was not modified.

### 2026-06-19 — Prebuilt x86-64 binary via a tagged GitHub Release
- Decision: Ship a portable prebuilt `adaptive_ai_engine` as a GitHub Release asset, built by a
  new `make dist` target and published by `.github/workflows/release.yml` on `v*` tag push.
  First release tagged `v0.1.0` (pre-1.0 → `prerelease`).
- Portability decision (key): `make release`'s `-march=native` is NOT distributable (the
  AVX-512-VNNI CI runner would bake in AVX-512 → SIGILL on older CPUs). Use **per-TU
  multiversioning**: bulk at `-march=x86-64-v2`, each SIMD kernel TU carries its own ISA flag,
  and `simd_dispatch.c` is compiled at the baseline with `-DTN_FORCE_DISPATCH_ALL` so AVX2/
  AVX-512/VNNI are selected at RUNTIME (the design `simd_dispatch` already implements). Static
  `-static-libstdc++ -static-libgcc` → only libc/libm at runtime.
- Min-CPU envelope: starts + runs BitNet ternary at x86-64-v2; quant/dense GGUF (Q4_K/F16) need
  AVX2 (those kernels are compile-time AVX2-or-scalar, called directly). Documented in
  `docs/RELEASING.md`.
- Supply chain: avoid third-party Actions (cut the release with the `gh` CLI), least-privilege
  `permissions` (only the publish job gets `contents: write`); SHA-pinning noted as a follow-up.
- Status: ACCEPTED; verified gcc release/test(46)/debug/dist + clang release/debug/dist green,
  golden output (France→Paris, Germany→Berlin) correct across scalar/avx2/avx512f/vnni and
  T=1/2/8. (clang `make test` is blocked only by a missing ASan runtime in the local container.)

### 2026-06-07 — Adopt a cross-tool AI development system with one source of truth
- Decision: `docs/ai/**` is canonical; Claude Code, GitHub Copilot, and Google Antigravity
  files are thin adapters that summarize and link here. All such files are dynamic and updated
  proactively every session.
- Rationale: prevent three drifting instruction systems; preserve context across tools.
- Sync rule: on a durable change, update `docs/ai/**` first, then adapters, then record in
  `change-trace.md`. See `tool-sync-policy.md`.

### 2026-06-07 — `master` is the canonical branch; `docs/...` branch archived, not merged
- Decision: Do not merge the unrelated-history `docs/readme-footer-openbenchmarking` branch.
  Verified `master` is a strict superset of its code; archived the branch as a git bundle and
  (pending) remove it from the public remote.
- Rationale: unrelated histories add no code; the branch holds stale tests and messy history.

### 2026-06-07 — Production OOM guard in `run_state_alloc`
- Decision: Add a deterministic size guard (reject buffers >32× available RAM) instead of
  relying on `calloc` returning NULL.
- Rationale: cross-platform determinism (macOS over-commits). 32× headroom never rejects a
  runnable config; all three models re-verified unchanged.
- Status: ACCEPTED, merged via PR #6.

### 2026-06-07 — CI fixes are test/build-only except the one guard above
- Decision: Keep production engine behavior unchanged; fix CI by fixing test harness + Makefile.
- Rationale: "no new development / no regression" constraint; the failures were test-side.

### 2026-06-07 — Regression measured by A/B on the same hardware
- Decision: Because the cloud CPU differs from documented i5-11300H/Xeon baselines, prove "no
  regression" by building HEAD vs a known-good commit on the same host and comparing tok/s +
  golden outputs, rather than comparing to the documented absolute numbers.
- Rationale: absolute tok/s isn't portable across CPUs; relative A/B is.

### 2026-10-07 — `safe_alloc`: checked allocating as the front door for required buffers
- Decision: Add `memory/safe_alloc.{h,c}` — `tn_safe_malloc/calloc/realloc/aligned_alloc`
  trap deterministically (one-line diagnostic + `abort`) on absurd size or allocation
  failure instead of returning NULL. Generalize the private `run_state_alloc` OOM guard
  into a shared `tn_alloc_too_large()`. Add the pow2/align bit helpers (`tn_is_pow2`,
  `tn_next_pow2`, `tn_align_up`).
- Rationale: `engineering-rules.md` already mandates trapping absurd allocations (macOS
  over-commits; relying on NULL is not portable). The guard lived privately in
  `run_state.c`; required buffers should never hand back NULL. No new allocator — a checked
  front door onto the existing `tn_aligned_*` / `tn_size_mul*` helpers.
- Adopt where the buffer is *required* (`generate` prompt tokens); keep NULL+fallback where
  the caller can still degrade (the Q2_0 VNNI batch matmul).
- Also: the Q2_0 VNNI batch matmul's five per-call `malloc`s collapse to one checked,
  overflow-guarded carve — fewer allocator round-trips on the hot path.
- Status: OPEN (PR to `master`).
