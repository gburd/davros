# davros on libxtc: concurrency architecture and migration plan

Status: P0, P1 and P2 implemented (2026-11-09), P3 implemented (2026-11-10); see "As built"
under each phase in §6. P4–P6 not started. The order of later work is in `docs/ROADMAP.md`,
which also folds in `docs/research/vllm-nano-vllm-scope.md` §6. Written 2026-11-08 against davros branch `rename-davros`
at `b088753` (worktree `/scratch/davros/rename-wt`) and libxtc `main` at `v2.1.1-48-g89462402`,
with tag `v2.1.2` as the proposed pin. Unless a path says otherwise, every `file:line` below
points into the `rename-davros` tree.

This document covers:

1. what davros does with threads and locks today (§1),
2. the parts of libxtc that apply to davros (§2),
3. the target design (§3) and its HTTP layer (§4),
4. how libxtc gets built into davros (§5),
5. the migration, in phases that can each be verified on their own (§6),
6. decisions left to the owner (§7).

Measurements quoted here were taken on the authoring host, a 48-CPU x86-64 Linux box
(gcc 14, glibc 2.42). The harnesses are under `/scratch/davros/xtc-build/` and
`/scratch/davros/su/`.

---

## 0. Summary of decisions

| Topic | Decision |
|---|---|
| Scope of libxtc | `--server` mode only. CLI, REPL, `--perplexity`, `--calibrate` and `--rpc-worker` keep their current single-process thread model. (As built, 2026-11-14: `--rpc-worker` and the CLI's update check run on libxtc too; see the end of §3.2.) |
| Loops | One I/O loop by default: `xtc_app` with `n_loops = 1`, running on the main thread. All procs are pinned (`migratable = 0`). Multi-loop is an opt-in flag, added only after it is measured. |
| SIMD matmul pool | Stays the K-5 caller-participates spin pool of OS threads (`src/threading/thread_pool.c`), unchanged. Its caller is a dedicated **device thread**, never a libxtc loop thread. |
| Device workers | Each device is a C object: one persistent OS thread with a one-slot job hand-off. It reports completion with `xtc_send` from that foreign thread. The CPU worker drives the matmul pool. A future GPU/NPU worker either uses the same thread as the event waiter (CUDA, OpenCL, Metal) or returns a fence fd that the engine parks on with `xtc_proc_wait_fd` / `xtc_accel_wait_fence`. |
| Iteration scheduler | Keep davros's own scheduler logic (slot pick by prefix match, KV budget, idle-slot eviction, decode-first row packing). It runs as one supervised `engine` proc. `xtc_batch` is not used, for reasons in §3.3(c). As a result, `--enable-sched-policy` is not needed. |
| Isolates (`xtc_tnt`) | Not used (§3.3(d)). |
| Admission | An engine-owned strict-FIFO unit queue replaces `GenQueue`. Connections are capped with `xtc_res` FDS metering on `xtc_net_accept`. Mailboxes are bounded. `xtc_credit` and `xtc_sem` are not used, because they cannot give strict FIFO for multi-unit waiters. |
| Cancellation | The engine owns the id→job table (replaces `CancelState`). It monitors every request proc, so a dead client or a dead request proc cancels its job. In-step cancellation stays cooperative, through the per-token callback flag. |
| Supervision | Root `ONE_FOR_ONE` supervisor, intensity set explicitly. Children: `engine`, `http_listener`, `update_checker`, `config_writer`. Request procs are unsupervised (`TEMPORARY`) and are monitored by the listener and the engine. |
| Fiber stack | 256 KiB, set process-wide with `xtc_runtime_set_stack_size` before `xtc_app_create`. Rule: no model compute, tokenization or template rendering on a fiber. That work runs on a device thread or on the blocking pool. |
| HTTP | Keep the hand-written parser. Move I/O to `xtc_net_listen` / `xtc_net_accept` / non-blocking `recv`/`send` plus `xtc_proc_wait_fd` with deadlines. No TLS at first (§4). |
| Build | git submodule `third_party/libxtc` pinned to `v2026.12.26` (ABI 3.0.0; `v2.1.2` when this was written), built out-of-source per davros variant by `dist/configure` (the canonical build), included with `-isystem`. Configure flags: `--with-tls=none --with-io-backend=epoll --with-accel=no` until a GPU phase needs accel. |
| Sanitizers | ASan/UBSan: libxtc built with the same flags per variant. TSan: libxtc's fiber annotations exist only for clang, so the TSan tier that links libxtc moves to clang. |

---

## 1. Concurrency inventory of davros today

### 1.1 OS threads

| # | Thread | Created at | Lifetime | Blocks on |
|---|---|---|---|---|
| T1 | Main thread | — | process | CLI: runs generation itself. `--server`: `pause()` loop `src/cli/main.c:943-947` until `g_shutdown_requested` (`main.c:79`, set by the handler at `main.c:89`, installed for SIGINT/SIGTERM at `main.c:935-936`). REPL: `fgets(stdin)` `src/cli/repl.c:76`. |
| T2 | K-5 matmul pool workers, N−1 of them | `threadpool_create()` `src/threading/thread_pool.c:242`, called once at `main.c:315` | process | Spin `SPIN_LIMIT` (40 000 `pause`, about 160 µs), then `pthread_cond_wait` `thread_pool.c:112,137`. In blocking mode (`n >= 2×physical cores`, `thread_pool.c:209`) they skip the spin. The dispatcher waits the same way at `:322,:334`. No CPU affinity anywhere in the tree. |
| T3 | Calibration pools | `src/core/calibration.c:287,383` | startup, `--calibrate` | Same as T2; created and destroyed per thread count. |
| T4 | DRAM bandwidth probe threads | `src/core/hardware_profile.c:188,202` (create/join pairs at `:190,:204`) | startup, once (result cached by `src/core/bw_cache.c`) | Pure memory reads. |
| T5 | HTTP listener | `src/api/http_server.c:1203` | `--server` | Blocking `accept()` `:1088`. Stopped by `shutdown(SHUT_RDWR)` `:1281` and joined at `:1285`. |
| T6 | Per-connection threads, **detached**, one per accepted socket, no cap | `http_server.c:1105`, `pthread_detach` `:1110` | one request (`Connection: close`) | Blocking `recv` with no timeout `:916`. Blocking `write` at `:153-154, 172-173, 289-290, 479, 549`, `src/api/sse_stream.c:48`, `src/api/static_assets.c:62,68,108,137`. `gen_queue` condvar. The `generation_mutex`. Its own `job.cv` while a batched request streams. |
| T7 | Parallel scheduler (`--parallel N > 1`) | `src/api/batch_scheduler.c:401` | `--server` | `pthread_cond_wait(&bs->cv)` `:330` when idle. Otherwise runs forward passes back to back as the K-5 caller. |
| T8 | Update check worker, one at a time | `src/update/update_check.c:484` | one check | `posix_spawnp("curl")` `:298`, blocking pipe read, `waitpid` `:322`. Reaped by `pthread_join` **inside `update_service_poll()`** `:478`, which is called from the `/v1/update/check` request handler (`src/api/update_endpoint.c:7`). A request thread can therefore block for up to curl's `--max-time`. |
| T9 | `--rpc-worker` main loop | `dist_worker_serve()` `src/distributed/dist_plan.c:147`, called at `main.c:808` | worker process | Blocking `accept`/`recv`/`send` (`src/distributed/tensor_rpc.c:14,25,56`); serves one coordinator at a time. |

Coordinator-side distributed I/O creates no thread of its own. `dist_forward_remote()`
does a blocking `send`+`recv` round trip **inside** `transformer_forward()`
(`src/transformer/forward.c:85-87`, `dist_plan.c:115-140`) on whatever thread runs the
forward pass. `rpc_connect` (`tensor_rpc.c:63-83`) does a blocking `getaddrinfo` +
`connect`. No socket has `SO_RCVTIMEO`/`SO_SNDTIMEO`, so a stalled worker hangs
generation forever.

### 1.2 Locks, condition variables and atomics

| Object | Where | Protects | Notes |
|---|---|---|---|
| `ThreadPool.mutex`, `cond_work`, `cond_done`; atomics `spin_epoch`, `spin_claimed`, `spin_remaining`, `shutdown` | `include/threading/thread_pool.h:31-33`, `thread_pool.c` | dispatch hand-off | Lock-free fast path. `shutdown` became atomic after a TSan finding (`docs/ai/mistakes.md:1241`). |
| `ApiContext.generation_mutex` | `include/api/api_server.h:51`; lock `http_server.c:334,563`, unlock `:315` | sequential generation, prefix cache clear | Taken only after `gen_queue` granted all units, so it is always uncontended. The static `stripped_prompt_buf[8192]` at `http_server.c:610` is safe only because of this mutex. |
| `GenQueue.mu`/`cv` | `include/api/gen_queue.h:34-35`, `src/api/gen_queue.c:6-7` | FIFO of *units*; capacity N | `pthread_cond_timedwait` with 1 s wakeups for queue-position notices (`gen_queue.c:132-135`). Deadlines come from `CLOCK_REALTIME` (`gen_queue.c:73`), so a wall-clock step changes queue timeouts. |
| `CancelState.lock` | `include/api/cancel.h:25`, `src/api/cancel.c:13` | 64-entry id table (`CANCEL_MAX_ACTIVE`), sticky `shutdown` | `cancel_registry_check()` takes the mutex and runs a linear `strcmp` scan once per generated token per request. |
| `BatchScheduler.mu`/`cv`, `BatchJob.cv` | `batch_scheduler.c:59-60,29`; init `:399-400,448` | pending list, per-job output buffer | The request thread waits on `job.cv` `:470` and writes the pieces itself, so a slow client never stalls the batch. The per-job buffer grows without bound. |
| `make_id` static mutex | `http_server.c:109` | id counter | |
| `g_save_lock` | `src/api/config_endpoint.c:95` | load→change→save of the config file | Blocking file I/O on the request thread. |
| `g_mu` + `g_thread` | `update_check.c:405-411` | `UpdateInfo` state, the single worker | See T8. |
| `MetricsState` C11 atomics | `include/api/metrics.h:15-24`, `src/api/metrics.c` | counters | Lock-free. Fine as is. |
| `ApiContext.running` (`volatile int`) | `include/api/api_server.h` (`running` field); written `http_server.c:1270`, read `:534,:1091` | stop flag | A plain `volatile`, read from detached threads: a data race under the C11 model. |

### 1.3 Blocking calls on a request path (`--server`)

- Socket: `accept` `http_server.c:1088`; `recv` `:916` (no deadline: one idle client holds
  a thread forever, and T6 is unbounded); every `write` listed under T6.
- Files: `--static-dir` reads with `fopen`/`fread` (`static_assets.c:86-104`); the
  config-file save under `g_save_lock`; the image upload written to `mkstemp("/tmp/…")`
  (`http_server.c:593-604`) and then read back by the vision pipeline.
- Processes: `curl` via `posix_spawnp` + pipe + `waitpid` (T8); `pthread_join` of the
  previous checker on the request path (`update_check.c:478`).
- CPU-bound work that runs on the request thread: JSON parsing of bodies up to
  `HTTP_MAX_BODY_BYTES` (8 MiB, `http_server.c:101`), base64 decode of `image_url`, chat
  template render + tokenization (`gen_session_prepare`), watermark detection, and in
  sequential mode the whole generation. With the scheduler, `gen_session_prepare` runs on
  T7 with `bs->mu` dropped (`batch_scheduler.c:204-206`).
- Distributed: the coordinator round trip inside the forward pass (§1.1).

### 1.4 Processes, `fork`, `exec`

| Site | Mechanism | Path | Notes |
|---|---|---|---|
| `src/agent/cmd_exec.c:139-191` | `fork` → `setrlimit` → `execv` | REPL `/agent` only (`src/agent/agent_loop.c:207`) | Parent polls with `select` 100 ms `:211`, `waitpid` `:227,231,236`, `SIGKILL` on timeout `:235`. **The child calls `resolve_trusted_path()` (`snprintf` + `access`) after `fork` in a multithreaded process** (the T2 workers exist), and `snprintf` is not async-signal-safe. This is a latent deadlock. The fix is small: resolve the path before `fork`. |
| `update_check.c:280-330` | `posix_spawnp` | server | Already avoids fork-in-threads (comment `:280`). |
| `src/cli/model_catalog.c:142-146` | `posix_spawnp` + `waitpid` | `davros config` setup | CLI only. |
| `src/cli/config_cmd.c:324-328` | `posix_spawnp("sh", "sleep 4; xdg-open …")`, then `execv("/proc/self/exe")` | setup wizard | CLI only. |
| `hardware_profile.c:281,452` | `popen("sysctl …")`, `popen("vm_stat")` | macOS startup | Startup only. |

### 1.5 Signals

- `signal(SIGPIPE, SIG_IGN)` at server start, process-wide (`http_server.c:1151`).
- SIGINT/SIGTERM handler that sets a flag, server mode only (`main.c:935-936`).
- SIGILL probe: `sigaction(SIGILL)` + `sigsetjmp` while one VBMI/VNNI instruction is
  executed, then the old handler is restored (`src/math/cpu_features.c:99-112,144-162`).
  This runs at startup from `tn_simd_init()`. **Ordering constraint:** libxtc's fault guard
  (`xtc_fault_guard_install`) replaces the SIGSEGV/SIGBUS/SIGFPE/SIGILL handlers
  process-wide, so every SIGILL probe must finish before the app starts. Today it does.

### 1.6 Global mutable state

Set once at startup and read-only afterwards (safe on any thread): `g_tn_verbose`
(`src/core/debug.c:2`), the SIMD dispatch table (`src/math/simd_dispatch.c:129-142`),
`g_features` (`cpu_features.c:221`), `g_profile` (`hardware_profile.c:394`), `g_cache`
(`src/threading/cache_probe.c:86`), `g_kv_opts` (`src/kv_cache/kv_strategy.c:116`),
the attention kernel settings (`src/transformer/attn_tiled.c:7-9`), `g_active` dist plan
(`dist_plan.c:9`), and the config source path (`src/config/davros_config.c:546-547`).

**Not reentrant.** Each of these blocks running two forward passes or two generations at
the same time in one process:

| State | Where | Effect |
|---|---|---|
| `static float` scratch arrays | `src/transformer/qwen35_attention.c:87-90,205-211`, `src/transformer/qwen3moe_attention.c:60-63` | Two concurrent forwards of these architectures corrupt each other. This is one reason `--parallel` excludes them (`decision-log.md:76`). |
| `static int visited[512]` | `src/transformer/moe_router.c:49` | Same. |
| `g_expert_hits` and its sizes | `src/transformer/moe_ffn.c:114-116`, increments at `:245` | Unsynchronized counters; reset per session at `src/transformer/gen_session.c:203-204`. |
| `g_step_stats` | `src/core/step_timing.c:12-13`, reset per session (`gen_session.c:200`) | Concurrent sessions reset each other's timings (only when timing is enabled). |
| `g_prof_*` | `src/transformer/forward.c:29-33` | Profiling counters. |
| Lazy digit tables | `src/math/ternary_matmul_lut_avx512bw.c:100-116` | Unsynchronized lazy init. Idempotent, but a TSan report. |
| `__thread char decode_buf[512]` | `src/tokenizer/tokenizer_decode.c:111` | Per **OS thread**, not per fiber. Safe as long as `tokenizer_decode` is called only on device or pool threads, or the result is copied before any yield. |
| `static char vis_prompt_buf[8192]` | `src/cli/main.c:750` | CLI only. |

The single-device design in §3 keeps today's rule: one forward pass at a time per process.
A second device worker in the same process (§6, P4) needs these fixed first.

### 1.7 Why things are the way they are (decision log / mistakes)

- **K-5 caller-participates pool.** N−1 OS workers plus the calling thread take exactly N
  hardware slots. This removed the T=7/T=8 oversubscription cliff (T=7: 6.33 → 21.50 tok/s,
  `docs/PERFORMANCE_CEILING_REPORT.md:7298`, commit `0de75ae` per
  `docs/BRANCH_CHRONOLOGY.md:110`). Workers spin about 160 µs between dispatches because
  dispatches arrive every ~170 µs during decode (`thread_pool.c:10-22`). Consequence for the
  design: whichever thread calls `threadpool_dispatch` is one of the N compute threads and
  must not be preempted, migrated or stalled by unrelated work.
- **Per-connection threads + `generation_mutex`** (`decision-log.md:1145-1163`): this
  replaced the serial accept loop, so static assets and Stop/Cancel are never blocked
  behind a generation.
- **`GenQueue` units, strict FIFO** (`decision-log.md:76-96`): a batched request takes one
  unit; image / best-of / MCTS / cache reset take all N units. Strict FIFO keeps
  whole-engine requests from being starved by a stream of 1-unit requests. Slot KV is
  committed lazily, all slots share one budget, and idle slots are evicted to make room.
- **Output written by the request's own thread** (`decision-log.md:89-90`): a slow client
  must not stall the batch.
- **Sticky cancel on shutdown + drain before freeing the model** (`mistakes.md:83-100`):
  `api_server_stop()` once returned while detached threads were still generating, and
  `main()` then freed the weights. Now stop marks every generation cancelled, waits until
  the queue is empty (10 ms `nanosleep` poll `http_server.c:1294-1299`), and stops the
  scheduler. Server state is deliberately leaked at exit because detached threads may still
  reference it (`http_server.c:1302-1309`).
- **No per-generation state in shared objects** (`mistakes.md:102`): chat stops moved from
  the shared `Tokenizer` into `GenSession`.
- **TSan tier scoped to concurrency tests** (`decision-log.md:585-605`, `Makefile`
  `TSAN_TESTS`); it runs with `CC=gcc` in `.github/workflows/security_audit.yml:41`.
- **Chat-template recursion bound — done.** The parser and macro renderer had no depth
  limit. One request with about 8 000 nested parentheses overflowed an 8 MiB thread stack
  and killed the server (reproduced, exit 139). Fixed in commit `b088753`:
  `TN_JINJA_MAX_DEPTH = 64` enforced by a `DepthGuard` in
  `parse_expr`/`parse_not`/`parse_unary`/`parse_block` and on every macro call. Over-deep
  templates return NULL, which becomes HTTP 400 (`mistakes.md:8-23`). The general rule this
  design keeps: **any recursion fed by request data has a depth bound sized for the
  smallest stack it can run on** (§2.2).

---

## 2. libxtc for davros

### 2.1 Primitives that apply

| Need | libxtc primitive | Reference |
|---|---|---|
| Application lifecycle, root supervisor, registry | `xtc_app_create/start/run/shutdown/destroy`, `xtc_app_drain_on_signal` | `src/inc/xtc_app.h`; example `libxtc-examples/03_supervised_app.c` |
| Supervision | `xtc_sup_*`, `xtc_child_spec_t` (policy PERMANENT/TRANSIENT/TEMPORARY), strategies, restart intensity | `src/inc/xtc_orc.h`, `docs/guide/04-supervision.md`, `man/man3/xtc_supervisor.3` |
| Processes, mailboxes, monitors | `xtc_proc_spawn[_monitor]`, `xtc_send`, `xtc_recv[_match]`, `xtc_monitor`, `xtc_down_info`, `xtc_proc_mailbox_stats` | `src/inc/xtc_proc.h`, `docs/guide/03-processes-and-messages.md` |
| Request/reply | `xtc_svr_*` (gen_server), `xtc_svr_call` | `src/inc/xtc_svr.h` |
| Sockets | `xtc_net_listen`, `xtc_net_accept` (non-blocking, CLOEXEC, FDS-metered), `xtc_proc_wait_fd` (wakes on fd readiness **or** mailbox **or** timeout) | `src/inc/xtc_net.h`, `xtc_proc.h:508-559` |
| Blocking work off the loop | `xtc_blocking_run`, `xtc_runtime_set_blocking_threads` | `src/inc/xtc_blocking.h`, `docs/guide/05-blocking-and-io.md` |
| Foreign thread → proc | `xtc_send` from any OS thread wakes the receiver (WAKE GUARANTEE, `xtc_proc.h:409-428`); `xtc_proc_wake`; `xtc_promise_set` from any thread | `xtc_proc.h`, `src/inc/xtc_future.h:31,69` |
| Accelerator completion | `xtc_accel_wait_fence` (park on a sync_file/eventfd), `xtc_accel_run_blocking`, `xtc_accel_probe` | `src/inc/xtc_accel.h` |
| Resource bounds | `xtc_res` (TASKS, FDS with `xtc_res_attach_net`, INBOX_MSGS), `mailbox_cap` + watermark | `src/inc/xtc_res.h`, `docs/guide/06-resource-limits.md` |
| Scheduling weight on the I/O loop | `xtc_exec_class_create` (shares, latency bound; 16 per loop), `xtc_proc_set_class` | `src/inc/xtc_exec.h:197-233`, `docs/guide/08-scheduling.md` |
| Stall detection | `xtc_loop_set_stall_budget/cb`, `xtc_loop_stall_count`, `xtc_loop_set_yield_budget` / `xtc_yield_if_due` | `xtc_exec.h:236-266`, `src/inc/xtc_async.h:69-87` |
| Fault containment, cleanup | `xtc_fault_guard_install`, `xtc_proc_at_exit`, `xtc_scope`/`xtc_bracket`, `xtc_uncancelable`, `xtc_proc_critical_enter` | `xtc_proc.h:640-940`, `docs/philosophy/let-it-crash.md` |
| Child OS processes | `xtc_osproc_spawn/wait/signal` (pidfd, no SIGCHLD handler) | `src/inc/xtc_osproc.h` |
| Metrics, tracing | `xtc_counter/gauge/hist`, `xtc_metrics_iterate`, `xtc_tail_from_env`, `xtc_tail_spill_dial9`, `xtc_trace_causal_enable` | `src/inc/xtc_stats.h`, `src/inc/xtc_tail.h`, `docs/guide/10-observability.md` |

### 2.2 Primitives that do not apply, and why

- **`xtc_batch` / `xtc_sched`** — see §3.3(c). Experimental (`xtc_batch.h:3`), only
  available with `--enable-sched-policy`; before 2.2 a group could only be created before the
  loop's first run.
- **`xtc_tnt` (Isolates)** — see §3.3(d).
- **`xtc_launch`** — davros has no bounded-duration cooperative work on a fiber. Every
  timeout it needs is a per-wait deadline (`xtc_proc_wait_fd`, `xtc_recv`), which is the
  documented pattern for idle and handshake timeouts (`docs/KNOWN_ISSUES.md:1717-1732`).
  Compute runs on device threads, which `xtc_launch` cannot cancel.
- **Involuntary preemption** — experimental (`KNOWN_ISSUES.md:210`), and Linux-only.
- **`xtc_credit`, `xtc_sem` for admission** — they cannot give strict FIFO for multi-unit
  waiters. `xtc_sem_post` "wakes the parked fibers the new count can satisfy, oldest first"
  (`xtc_sync.h:68-69`, `src/ptc/sync.c:708-790`), so a request waiting for N units can be
  passed by later 1-unit requests. That is the starvation `GenQueue` exists to prevent.
- **`xtc_res` for KV memory** — `MEM_BYTES` meters only `xtc_slab` and `xtc_mctx`, not
  `xtc_malloc` or anything else (`xtc_res.h:13-21`). KV accounting stays in the engine.
- **`xtc_xproc`** — no need for a child process that runs a libxtc root proc.
- **Amalgamation build** — ucontext only (`dist/mkamalgamation.py:119-124`): one
  `sigprocmask` syscall per switch (`docs/guide/02-fibers-and-the-loop.md`).

### 2.3 Sharp edges that matter here

1. **Fiber stack size.** The default is 64 KiB with a guard page (`xtc_async.h:89-93`,
   `src/evt/coro_fctx.c:264`). It is process-wide and applies to later spawns.
   `xtc_runtime_set_stack_size` rounds up to a page and rejects anything below 16 KiB. An overflow
   into the guard page is **not** contained: the fault handler detects it and escalates to
   process abort (`src/ptc/proc.c`, `__xtc_fault_handler`, stack-overflow check). Known
   incidents:
   - libxtc's own GPU lane (`libxtc/.agent/fu156/gpu/REPORT.md`, local agent note):
     example 13's OpenCL "driver segfault" was a 64 KiB fiber-stack overflow inside the
     runtime's lazy built-in kernel build. 64 and 72 KiB crashed every time; 80 KiB and up
     passed.
   - sqlxtc sets 512 KiB (`libxtc-examples/06_sqlxtc/main.c:437`).

   davros measurements (painted-stack probe running `generate_ex`, SmolLM2-135M F16,
   "What is the capital of France?"):

   | Build | Peak stack |
   |---|---|
   | release `-O3` | **31 112 B** |
   | debug ASan+UBSan `-O0` | **126 720 B** |

   Largest frames (`-fstack-usage`):

   | Frame | Release | ASan |
   |---|---|---|
   | `attention_forward` | 18 976 B | 36 112 B |
   | `tn_dense_matmul_dispatch` | 18 752 B | |
   | `parallel_ternary_matmul_packed` | 16 576 B | |
   | `handle_connection` | 8 944 B | |
   | `handle_chat_completions` | | 7 040 B |

   `ChatRequest` is 3 400 B and `GenSession` 2 576 B. With the `b088753` depth bound, a
   template nested 20 levels renders on 64 KiB in release. Under ASan the same template
   needs between 80 and 96 KiB.

   Decision: 256 KiB for every variant, and no compute, tokenization or template
   rendering on fibers. Stacks are reserved address space; only touched pages are
   committed, and `xtc_runtime_set_stack_reclaim` can return the tail on park.
2. **Never block the loop thread** (`docs/guide/transitioning.md` Shift 2). `pthread_mutex`
   held across a yield deadlocks the loop. Use `xtc_amutex` if a fiber lock is ever needed;
   this design needs none. `nanosleep` on a loop stalls every proc; use `xtc_proc_sleep`.
3. **Migration / work stealing.** Procs are pinned by default. `migratable = 1` makes them
   stealable. The cross-loop bugs fixed in 1.44–2.1.2 (stranded aio completions, a
   wrong-proc thread-local after migration, stale readiness events stealing a newer park of
   the same fd) all needed migratable fibers on a multi-loop executor. A single loop with
   pinned procs avoids that class entirely. `__thread` state such as `decode_buf` stays
   correct only if fibers do not migrate.
4. **Blocking pool.** It auto-sizes to `max(4, online CPUs)` workers, capped at 64
   (`xtc_blocking.h:72-84`). On the 48-CPU host that is 48 idle threads, so davros calls
   `xtc_runtime_set_blocking_threads(4)` before first use. A kill of a proc inside
   `xtc_blocking_run` lands only when the function returns (`KNOWN_ISSUES.md:283-310`). Up to 65 536
   calls can
   queue (`src/ptc/blocking.c:230`).
5. **`xtc_accel_wait_fence` vs `xtc_accel_run_blocking`.**
   - `wait_fence` parks on a pollable fd and holds no thread, but it is Linux DRM only and
     native only; the simulation backend has no fd-readiness hook
     (`KNOWN_ISSUES.md:1311-1335`).
   - `run_blocking` holds a pool thread for the whole call, so it suits coarse calls such as
     a model upload, not per-step work.
   - For CUDA, OpenCL or Metal events, examples 13/14 use **one persistent waiter thread per
     device + `xtc_promise`**: a thread per op cost 50–100 µs per op, a persistent waiter
     13–19 µs (`libxtc-examples/13_gpu_batching/README.md`, `14_hetero_batching/hetero.c:383-470`).
6. **Build flags.** `xtc_batch` and `xtc_sched` return `XTC_E_NOSYS` without
   `--enable-sched-policy` (`docs/guide/08-scheduling.md`). accel is auto-detected from the
   Linux DRM headers (`dist/configure.ac:208-241`). TLS is auto (OpenSSL if found). The I/O
   backend is auto (io_uring if liburing is found, else epoll).
7. **`xtc_res` metering scope.** FDS counts only `xtc_net_*` descriptors after
   `xtc_res_attach_net`; a raw `accept(2)` is not counted. TASKS and INBOX_MSGS are per loop.
8. **Supervisor details.**
   - Group restarts wait up to 5 s for the old children's cleanup, then stop the
     supervisor instead of overlapping (`man/man3/xtc_supervisor.3`).
   - `xtc_sup_start` with zero children is rejected for static supervisors.
   - The default intensity is inconsistent between header and man page: the header has
     `max_restarts = 3` (`xtc_orc.h:91`), the man page says "1 in 5 seconds". davros sets
     it explicitly.
9. **`xtc_app_start` runs a host-tuning advisor** that prints NOTICEs
   (`src/orc/app.c:208-209`). davros sets `no_tuning_check = 1` so its output does not
   change.
10. **Messages are copies.** Received buffers are freed with `xtc_free`. Do not read an
    8-byte field directly out of a received payload; `memcpy` it into a local struct first
    (Shift 4). A dropped `XTC_E_AGAIN` from `xtc_send` is silent message loss
    (`xtc_proc.h:394-407`).
11. **Exceptions.** No C++ exception may cross a fiber boundary.
    `chat_template_apply` catches everything (`src/tokenizer/chat_template.cpp`, the
    `try`/`catch (...)` in `chat_template_apply`), and in this design it runs on a pool
    thread anyway.
12. **Version facts.**
    - `v2.1.2` (LTS line `lts/2.1`, published) contains the stale-readiness fix `089f94a4`
      and the TSan glibc-2.44 unwind fix `b932319e`.
    - The pid-across-executors fix `1ba7247a` ("FIXED (2.2)", `KNOWN_ISSUES.md:24-66`) is on
      `main` only. It matters only with two `xtc_exec`s in one process, for example `xtc_tnt`
      plus an app executor.
    - Rule: **davros runs exactly one executor and no `xtc_tnt`.**
13. **Platform matrix** (`libxtc/README.md:245-251`, `KNOWN_ISSUES.md:2029-2060`):

    | Platform | Backend / substrate | Status |
    |---|---|---|
    | Linux x86-64, aarch64 | epoll / io_uring, fcontext | runtime-verified in CI |
    | macOS arm64 | kqueue, fcontext | runtime-verified in CI |
    | macOS x86-64 | kqueue, ucontext | runtime-verified in CI |
    | FreeBSD | kqueue | CI VM |
    | illumos | event ports | manual |
    | Windows | IOCP | build-only CI; `xtc_osproc`, `xtc_xproc` and `xtc_app_drain_on_signal` return `XTC_E_NOSYS` |

    davros itself builds only on Linux and macOS in CI (`.github/workflows/ci.yml`), and its
    thread pool is a stub on Windows (`thread_pool.c:403-429`).

---

## 3. Target architecture

### 3.1 Threads after the migration (`--server`, defaults)

| Thread | Count | Role |
|---|---|---|
| Main = libxtc loop 0 | 1 | Runs `xtc_app_run`. Every proc lives here: root supervisor, listener, request procs, engine, update checker, config writer. |
| CPU device thread | 1 | Persistent. Runs one step at a time and is the K-5 caller of `threadpool_dispatch`. |
| K-5 pool workers | T−1 | Unchanged. |
| libxtc blocking pool | libxtc's default since 2026-11-12: max(4, CPUs), growing to 64 (was `xtc_runtime_set_blocking_threads(4)`) | Prompt preparation (template + tokenization), large-body JSON parse, image decode, `--static-dir` reads, config save, update check. |

Total: T compute threads, as today. T7's role moves to the device thread. T5/T6 become
fibers on loop 0, and T8 becomes a proc plus a pool call. There are no detached threads.

The I/O loop sits on its own core as an extra thread. It is mostly parked in `epoll_wait`,
as T5/T6 are today.

### 3.2 Processes, ownership and supervision

```mermaid
flowchart TD
    ROOT["root supervisor (xtc_app davros)<br/>ONE_FOR_ONE, 5 restarts / 60 s"]
    ROOT --> ENG["engine (TRANSIENT)<br/>owns: queue, slots, job table,<br/>KV budget, id map"]
    ROOT --> LIS["listener (TRANSIENT)<br/>owns: listen fd"]
    ROOT --> SVC["services (TEMPORARY)<br/>nested supervisor, 10 restarts / 60 s"]
    SVC --> UPD["update xtc_svr (TRANSIENT)<br/>owns: UpdateInfo, timer"]
    SVC --> CFG["config xtc_svr (TRANSIENT)<br/>owns: config file writes"]
    ENG -. "spawn_monitor" .-> FW["gpu-fence waiter proc<br/>parks on the GPU fence fd"]
    LIS -. "spawn_monitor per connection" .-> REQ["request proc (unsupervised)<br/>owns: conn fd, ChatRequest, job until ADMIT"]
    REQ -- "ADMIT job*" --> ENG
    ENG -- "QUEUED / STARTED / PIECES / DONE / ERROR" --> REQ
    REQ -- "CANCEL" --> ENG
    ENG -. "monitor: DOWN" .-> REQ
    REQ -. "monitor: DOWN" .-> ENG
    ENG -- "STEP plan* (one-slot hand-off)" --> DEV["device threads cpu0, gpu0<br/>(OS threads, not procs)"]
    DEV -- "xtc_send STEP_DONE (foreign thread)" --> ENG
    FW -- "fence readable" --> ENG
    DEV -- "threadpool_dispatch" --> POOL["SIMD pool: T-1 workers<br/>+ the cpu0 thread"]
    REQ -- "xtc_svr_call GET / CHECK" --> UPD
    REQ -- "xtc_svr_call SAVE" --> CFG
    REQ -- "xtc_blocking_run prepare" --> BP["blocking pool"]
    UPD -- "xtc_blocking_run update_check()" --> BP
    CFG -- "xtc_blocking_run save" --> BP
```

| Proc | Restart | Owns | Why it is a proc |
|---|---|---|---|
| `engine` | TRANSIENT | admission FIFO (units, `--queue-size`, `--queue-timeout`), id→job map, slot assignment, KV budget bookkeeping, sticky shutdown flag. The big allocations (RunStates, prefix caches, prompt store, job structs) live in `EngineResources`, created by `main` before the app starts, so they survive a restart. | One owner for every piece of mutable scheduling state replaces four mutexes (`generation_mutex`, `GenQueue`, `CancelState`, `BatchScheduler.mu`). |
| `listener` | TRANSIENT | listen fd; the count and pids of live request procs, through monitors | Restart re-listens. On shutdown it closes the fd and waits a bounded time for its request procs. |
| request proc (one per connection) | unsupervised, spawned with `xtc_proc_spawn_monitor` by the listener | conn fd (`xtc_proc_recovery_track_fd`), parsed request; the job struct until ADMIT succeeds | A fault while parsing a request takes down only that connection. |
| `update` server | TRANSIENT child of the TRANSIENT `services` subtree, restarts backed off | `UpdateInfo`, next-check timer, rate limit for "check now" | Replaces `g_mu` + `g_thread` + join on the request path. |
| gpu-fence waiter | monitored by the engine, re-spawned on first use after it dies | one GPU fence at a time | A fiber parked on the fence (`xtc_accel_wait_fence`) wakes the engine the moment the GPU is done, with no thread per step. For a device with no pollable fence (CUDA, Vulkan without SYNC_FD) it runs the module's bounded wait (`DvHost.wait_offload`) on the blocking pool in 100 ms slices. |
| `config_writer` | TRANSIENT (`xtc_svr`) | serializes load→change→save of the config file | File I/O runs through `xtc_blocking_run`. |

As built (2026-11-12, keepers replaced 2026-11-18): both services are `xtc_svr_child_main`
children of a TEMPORARY "services" `xtc_sup_child_main` subtree (libxtc 2.2.0, report 15), so a
crashing service spends the subtree's budget, never the root's. Since libxtc 2026.11.29 (report
19, 21.3) each service restarts after a delay that doubles from 0.1 s to 30 s
(`restart_delay_ns`, `restart_delay_max_ns`), so one that crashes on every start restarts ten
times in its first minute and then every 30 s, and the other keeps running. The subtree's budget
(25 a minute) is above what that can spend; if the subtree ends anyway, the root restarts it
(TRANSIENT) after 30 s, doubling to 10 minutes. While it is down, `/v1/update` and config saves
answer 503 and `davros_services_up` reads 0. (Before the backoff the subtree was TEMPORARY: a
restarted subtree would have spent the root's budget in milliseconds.)
`g_save_lock` stays: a server killed mid-save holds the kill until its blocking call returns,
and its successor must not save beside it. The listener counts request procs in an `xtc_gate`.

As built (2026-11-18, libxtc 2.2.0, report 12): the supervisor names the engine and the
listener itself (`xtc_child_spec_t.reg_name`), replacing a dead incarnation's entry at each
restart and dropping it when the child dies, and `xtc_app_start` runs the registry's reaper
for names a proc puts with `XTC_REG_MONITOR` (the fence waiter's "gpu-fence"). The
`reg-reaper` child and davros's take-over loop for a predecessor's name are gone.

As built (2026-11-18, report 15): the keepers are gone. The update and config servers are
`xtc_svr_child_main` children of a `services` subtree (`xtc_sup_child_main`), named "update"
and "config" by it; see "A subtree for the services" below.

As built (2026-11-14): an interactive CLI run's update check is the same `update` server,
as the one child (`xtc_svr_child_main`) of a one-loop app of its own
(`update/update_cli.c`) whose loop runs on one thread beside the generation; the
pthread-per-check service is gone. At the end of the run the CLI asks the server for its
answer and drains the app, unless a check is still waiting on the network: that app is left
running and ends with the process (its answer still reaches the cache file).

As built (2026-11-14): `--rpc-worker` is a libxtc app (`distributed/dist_worker.c`). Its root
supervisor keeps a `listener` (xtc_net accept, one monitored proc per coordinator connection)
and a `compute` proc that owns the RunState and runs each FORWARD on a `device_worker` thread.
A connection proc reads frames with `conn_io` deadlines (`--client-timeout`), so a silent
coordinator is dropped instead of holding the worker; a second coordinator while one is served
gets an ERROR frame `TN_ERR_BUSY`. The device thread writes the reply frame to the socket
itself, right after the layers: routing the reply through the loop added a parked loop
thread's wake (about 100 us on EC2) to every token. SIGINT/SIGTERM drain the app
(`xtc_app_drain_on_signal`).

Considered and rejected:

- A metrics proc: counters are `xtc_stats` per-CPU atomics, readable from any proc.
- A tokenizer/detokenizer proc: the tokenizer is read-only shared data. A proc would push
  every tokenization through one fiber and isolate nothing.
- A config-reloader proc: davros applies saved settings at restart (`"applies":"restart"`,
  `config_endpoint.c:171`).
- A router proc: there is one engine. Revisit when there is more than one device (P4).

Why this shape (2026-11-17, the reasoning in one place):

- **ONE_FOR_ONE.** The children share no mutable state, so one failing must not restart the
  others: a listener crash must not drop running generations, and an engine crash must not
  close the listen socket. ONE_FOR_ALL or REST_FOR_ONE would turn every fault into an outage.
- **TRANSIENT children.** A crash or kill restarts them; the clean return that ends a drain
  does not, so shutdown never spends restart intensity.
- **State outlives the proc that drives it.** The engine owns every scheduling decision, but
  the big allocations (weights, RunStates, the KV pool, job structs) live in `EngineShared`,
  which `main` creates. A restarted engine finds its predecessor's tables, waits until the
  device is idle, fails the running jobs with 503, keeps the queued ones, and serves again
  without reloading the model (§3.3(h)).
- **Request procs are unsupervised but monitored both ways.** Restarting a connection has no
  meaning; what matters is that its death cancels its job (the engine monitors it) and the
  engine's death answers it (it monitors the engine).
- **Compute stays off fibers.** A forward step runs 5-100 ms. On a fiber it would trip the
  20 ms stall budget and delay every DOWN, timer and send on the loop, so device threads are
  OS threads with a one-slot hand-off, outside the tree. A fault inside a kernel kills the
  process on purpose: half-written KV cannot be trusted after a restart. A hung device trips
  the engine's watchdog, which dumps the procs and exits 70 for the service manager.
- **A subtree for the services.** The update and config servers are `xtc_svr_child_main`
  children of a nested supervisor (libxtc 2.2.0, report 15) with its own budget, so a flapping
  update check never spends the root's. Each service's restarts back off (0.1 s doubling to
  30 s), and the subtree is TRANSIENT with a 30 s backoff of its own (doubling to 10 minutes),
  so neither a crash loop nor a subtree that ends takes the services away for good. While they
  are down, `/v1/update` and saving defaults answer 503; generation goes on. The subtree's
  `on_child_down` logs each server exit and the root's logs the give-up; `/metrics` shows
  `davros_services_up` and `davros_services_crashes_total`.

Root intensity: `max_restarts = 5`, `period_ns = 60 s`, set explicitly. When exceeded, the
root exits, `xtc_app_run` returns, and davros exits non-zero, so an external manager
(systemd, a container runtime) restarts the process.

#### What outlives the loop (audited 2026-12-27 on libxtc v2026.12.25)

libxtc frees a proc that is still on its loop at `xtc_app_destroy` without unwinding it. If that
proc was parked on a synchronization object, its wait record (on the freed fiber's stack) stays
queued there, and a later signal, unlock, post or completion wakes freed memory. The rule for
davros: **an object a fiber of the app's loop can park on is, after `xtc_app_destroy`, only
destroyed.** A plain thread (a device thread, a blocking-pool thread, `main`) waits on a
condition variable and leaves no such record, so an object only threads wait on is not bound by
the rule. libxtc v2026.12.26, the pin since, changes this for libxtc's own wait records only
(the registry wait and `xtc_send_wait`, which a destroy now unlinks); the records on davros's
objects below are as they were.

Which procs can be on the loop at the destroy: after a drain, none of the request procs unless
one outlasted the kill (`ApiContext.requests_left`); at the restart give-up nothing is drained,
so every request proc in flight is frozen where it parked. Static children (engine, listener,
link, kvstore server and writer, services) are killed and waited for on both paths.

| Object | Fibers that can park on it | Called on it after the destroy |
|---|---|---|
| `ApiContext.req_gate` | the listener, in a drain only | `xtc_gate_destroy` |
| `LoraRegistry.wmu` (the server's and each served model's) | request procs (`/v1/lora/unload` runs inline) | `xtc_amutex_destroy` (`lora_registry_fini` takes no lock) |
| `davros_stats.pool_credit` | request procs and the link, when the pool window is full | nothing: a credit is given back only by a proc; destroyed at `davros_rt_shutdown` |
| `KvStore.stage_mu` | the kvstore server and writer (static children) | lock and unlock by a device job that is still running, and by `batch_core_destroy` |
| `BatchCore.kvio_mu` | the engine, in `finish_recovery` only (the device is idle then, so it never queues) | lock and unlock by `batch_core_destroy` |
| `BatchCore.mu`, `DeviceWorker.go`, `models_gate`, `models_note`, `ModelRegistry.wmu` and `freed_note`, the OTLP exporter's two notifies, the expert-tracking mutex | none: device threads, pool threads and `main` | signals and unlocks, to threads |
| a device job's completion future (`xtc_dispatch`) | the next completion fiber | nothing: only a fiber of the same loop completes it |
| `ExpertCache.stop` and its slot gates | the keeper, on the cache's own loop | nothing: the keeper is signalled and its loop joined before that loop is destroyed |

The engine process adds one loop that is never destroyed (its xproc root's: the process ends
with `_exit`); a proc of that loop may park on `ModelRegistry.freed_note` and the registries'
mutexes while the engines' app is torn down beside it, which the rule allows.

No object breaks the rule. Under AddressSanitizer the give-up with a request parked, the
give-up of an in-process server with `--kv-disk-dir`, and a forced stop with a device step that
ends after the destroy report no use-after-free (13 runs, 2026-12-27). New code keeps it so by
ending its procs before the loop stops, or by making every call on such an object before
`xtc_app_destroy`.

The app's registry is a separate matter: `xtc_app_destroy` frees it, so every copy of the
pointer must be dead by then. `engines_reg_clear` and `served_models_detach` clear the
engines'; `KvStore.reg`, `EngineLink.reg`, the config writer's and the update server's copies
are not cleared and rely on nothing reading them afterwards. One reader exists (row 2-62, open):
a device job that is still running at the destroy reaches `xtc_reg_get(k->reg)` through
`kvstore_put_begin`, `kvstore_put_end` or `kvstore_fetch` before `api_engine_teardown` joins
it. A request proc cut by a forced stop also leaves its job and parsed request unfreed (row
2-63, open).

### 3.3 The required decisions

#### (a) The SIMD matmul pool stays a dedicated spin pool of OS threads

The forward pass is memory-bandwidth-bound tight-loop compute with roughly 170 µs between
dispatches. Its threads must not be preempted, migrated or put to sleep by unrelated work.
Three ways to drive it from the libxtc world were considered:

1. **Run the engine proc on a dedicated loop and call `threadpool_dispatch` on the loop
   thread.** Rejected. It breaks libxtc's core contract (never block a loop), and it delays
   that loop's timers, cross-thread wakes and DOWN deliveries for the length of a step,
   which can be 100 ms+ for prefill on large models. The stall watchdog would fire on every
   step.
2. **`xtc_blocking_run(step)` per step.** Rejected. The K-5 caller would be whichever pool
   thread picked the job, so the caller is not stable (cache, any future pinning). Steps
   would hold shared pool capacity. And a step runs masked against kills.
3. **A persistent device thread with a one-slot hand-off.** Chosen. This is the pattern
   examples 13/14 use for GPU event waiters, so CPU and GPU workers have the same shape. The
   thread is created by `main` and stays alive across engine restarts. It sends completion
   with `xtc_send` (allowed from a foreign thread), so the engine's only wait point is its
   mailbox.

   Expected cost: two cross-thread wakes per step, about 15–40 µs, against about 7.6 ms per
   decode step for SmolLM2-135M at ~131 tok/s, roughly 0.3–0.5 %. This must be measured (P2).

The device thread blocks all signals (`pthread_sigmask`), as libxtc's own runtime threads
do. A synchronous fault on a device or pool thread is not containable: there is no fiber.
It kills the process. That is the intended crash domain, because a fault in the middle of
a kernel can leave the shared KV state torn.

Pinning: not part of the migration. libxtc has no public executor-pinning API
(`__os_thread_set_affinity` is internal, `src/os/os_thread.c:219-239`). Pinning the device
and pool threads with `pthread_setaffinity_np` is a separate A/B experiment (§7, Q6).

#### (b) GPU/NPU device workers

davros has no GPU or NPU code today. The design defines the interface and how completions
are waited on:

```c
/* include/engine/device_worker.h (new) */
typedef struct DeviceJob DeviceJob;            /* a StepPlan or an exclusive generation */
typedef struct {
    const char *name;                          /* "cpu0", "gpu0" */
    /* Runs on the device thread. Returns 0, or a fence fd >= 0 via *fence_fd
     * when the device signals completion through a pollable fd. */
    int (*run)(void *dev, DeviceJob *job, int *fence_fd);
} DeviceOps;
int  device_worker_start(DeviceWorker **out, const DeviceOps *ops, void *dev);
int  device_worker_submit(DeviceWorker *dw, DeviceJob *job, xtc_pid_t reply_to); /* XTC_E_AGAIN if busy */
int  device_worker_idle(const DeviceWorker *dw);
void device_worker_stop_join(DeviceWorker *dw); /* main, after xtc_app_run returns */
```

- **CPU (`cpu0`).** `run` is today's `batch_scheduler.c` `step()` — forward plus
  `gen_session_consume` for every row — or, for exclusive jobs, `generate_ex` /
  `generate_best_of` / `generate_mcts`. The function runs synchronously on the device
  thread, which then sends `STEP_DONE`.
- **Runtimes with event objects (CUDA, HIP, OpenCL, Level Zero, Metal).** The device thread is the
  persistent waiter. It issues kernels, waits on the runtime event (`cudaEventSynchronize`,
  `clWaitForEvents`, `zeEventHostSynchronize`, …) and sends `STEP_DONE`. On Linux a runtime
  host callback that writes an `eventfd` (e.g. `cudaLaunchHostFunc`) also gives a pollable fd
  with no waiter thread. Vendor runtime calls therefore run on an
  8 MiB pthread stack, never on a fiber, which removes the OpenCL 64 KiB overflow class
  entirely.
- **Runtimes that export a pollable fence fd** (Vulkan `VK_KHR_external_fence_fd` with
  `SYNC_FD`, OpenCL `cl_khr_external_semaphore_sync_fd`, DRM syncobj export, IREE). Level Zero
  is not one of them: its external semaphores are `OPAQUE_FD` / Vulkan-timeline handles for
  import/export, not a sync_file (checked in oneapi-src/level-zero `ze_api.h`, 2026-11-08;
  see `docs/research/models-and-accelerators.md`). `run` returns the fd and the device thread sends `STEP_SUBMITTED{fd}`. The
  engine then waits with `xtc_proc_wait_fd(fd, XTC_IO_READABLE, …)`, which also wakes on
  mailbox traffic. After that it sends a "collect" job to the device thread. No thread is
  held while the device runs. This path is native only (no DST coverage).
- `xtc_accel_run_blocking` is used only for coarse one-off calls such as weight upload.
- `xtc_accel_probe` reports GPU/NPU nodes at startup (logged, shown in `/v1/config`) once
  libxtc is built with `--with-accel=auto` (P4).

#### (c) `xtc_batch` vs davros's own scheduler: keep davros's

| Need | davros scheduler | `xtc_batch` (2.1.2) |
|---|---|---|
| Admission charge | KV need = `n_prompt + max_tokens`, known only after tokenization | fixed charge at submit; usable if we submit after prepare |
| Slot choice | longest prefix-cache match, else least committed KV (`pick_slot`, `batch_scheduler.c:122-138`) | none: members are opaque |
| Making room | evicts idle slots' KV and prefix caches (`kv_make_room`, `:141-166`) | strict FCFS against `resource_capacity`; no eviction hook |
| Whole-engine requests | take all units; the scheduler sits idle meanwhile | not expressible |
| Row packing | decode rows first, then prefill chunks up to `--parallel-batch`; single-row fast path (`step`, `:205-260`) | step gets the ready vector; davros would still do this |
| Restart | the engine proc can be re-spawned | `xtc_batch_create` returns `XTC_E_AGAIN` after the loop's first run (`src/ptc/batch.c:1624-1625`), so a restarted owner **cannot create a new group**. Unexpected driver exit closes the group (`man/man3/xtc_batch.3:96-100`). |
| Build / stability | default build | `--enable-sched-policy`; `@stability experimental` |

The restart row decides it. Keep the logic from `batch_scheduler.c`, rehosted:

- the admission, slot-pick and KV code moves into `engine.c`;
- `step()` moves into the CPU device's `run`;
- `scheduler_main`'s loop becomes the engine's mailbox loop.

**Re-checked 2026-12-22 against libxtc v2026.12.21.**  The restart row is gone since 2.2: a
process on a running loop may create a group, and the group closes when its owner dies
(xtc_batch(3) RUN-TIME CREATION), which is the shape of a restarted engine.  Report 47's
other asks are answered too: `xtc_batch_get_free_units()` reads the free units from any
thread (item 1, for a planner on the device thread); xtc_batch(3) says what the experimental
tier promises, any minor release may change the header, so a user pins the minor (item 3);
and `xtc_batch_loop_for_device()` places a group made at run time, or before the run on a
placed executor, on its device's node (item 4).  Item 2, a reference-counted shared charge,
is not built; SHARED UNITS describes the owner or pin member convention instead.

The scheduler stays davros's all the same, because the group would hold none of its
decisions.  The members, the slots and the units all come from the paged KV pool and its
block cache, and each of these is decided from that one structure (`src/engine/batch_core.c`
on master 439faffb0):

- the charge exists only after `gen_session_prepare()` tokenizes the queue head inside
  `admit()`, and it is the prompt's blocks less those the cache holds (`blocks_to_start()`);
- the slot is the one whose cached prefix the job matches most (`pick_slot()`);
- room is made by evicting idle slots' KV before admission (`kv_make_room()`), and cached
  free blocks count as free;
- a job that cannot grow preempts the newest admitted one while the step is being planned,
  taking its rows out of that step (`plan_blocks()`, `unplan()`), and the victim's blocks stay
  cached for its return (`preempt()`);
- an exclusive job takes every unit and waits for a quiet device, and encoder jobs ride on it
  with no units (`engine.c` `start_job()`, `gather_riders()`);
- under `--isolate-engine` the parent's engine link, not the child that schedules, holds
  the jobs across a child's death (`engine_link.c` `on_child_death()`);
- with GPU parts there are no units yet: each part sizes its KV per slot when created, and
  row 3-13 (docs/design/gpu-paged-kv.md) changes that;
- decode rows, prompt chunks under `--prefill-budget` and draft rows are packed per step
  (`plan()`), a budget of rows rather than units held;
- a layer split's two step groups and `--placement data`'s routes share one pool, and a job
  moves between groups (`rebalance()`), which xtc_batch(3) MULTI-STAGE OPERATIONS rules out;
- the queue is ordered by the request's `priority` (`engine.c` `queue_push()`), not FCFS.

A shared charge would mirror one more piece of that state in the group and leave every
decision above in davros.  davros's answer to libxtc's question on item 2 (2026-12-22) says
so, with the file:line for each.  What would reopen this is an admission callback that asks
the application where and whether a member fits at the boundary (report 20's 3.2), and even
then the preemption mid-plan, the exclusive jobs, the child restart and the shared pipeline
pool would stay.

#### (d) Isolates (`xtc_tnt`): not used

- Connection counts are small: loopback by default, `--parallel` at most 64 (`DAVROS_PARALLEL_MAX`,
  `include/api/server_config.h:18`). A fiber per connection is affordable. tnt pays off
  only when per-entity stack memory is the binding limit (`libxtc/docs/tnt/index.md`).
- tnt runs its own executor. That would be a second `xtc_exec` in the process, and the
  pid-across-executors fix is not in `v2.1.2` (§2.3 #12).
- Handlers cannot block. Prompt preparation needs `xtc_blocking_run`.
- tnt mailboxes drop on full, while token delivery must be exactly-once and ordered.
- davros already has the stackless per-request state machine: `GenSession`
  (`include/transformer/gen_session.h`), driven step by step by the engine. That is the
  right place for "an isolate per request". It needs no runtime support.
- A GPU backend (Vulkan today, CUDA later) does not change this (owner question,
  2026-11-17). Its binding cost is the host's gap between device steps (planning, sampling,
  input upload, launch), not per-entity memory; Isolates would not shorten that gap, and the
  device wait still needs a waiter (a fence-parked fiber, or for CUDA a waiter thread that
  completes an `xtc_future`, as libxtc example 13 does). The case where they would fit is the
  connection layer with tens of thousands of mostly idle streaming clients, each a small state
  machine; davros caps connections at `--max-connections` (256 by default), far below that.

#### (e) Scheduling classes, prefill vs decode, watchdogs

- **Prefill vs decode is not a libxtc question.** Both run on the device thread. The
  engine's row-packing policy controls them: decode rows first, prefill chunks capped by
  `--parallel-batch` (`batch_scheduler.c:208-230`). That stays. libxtc classes weight
  fiber CPU time on a loop. They cannot weight or preempt the matmul pool.
- **Classes on loop 0** (created after `xtc_app_create`, before `xtc_app_start`, as in
  `03_supervised_app.c`):

  | Class | Shares | Latency bound | Procs |
  |---|---|---|---|
  | `stream` | 4 | 1 ms | request procs once they are streaming, and the engine |
  | `request` | 2 | — | request procs while reading/parsing |
  | `background` | 1 | — | `update_checker`, `config_writer` |

  A request proc moves itself with `xtc_proc_set_class` when it gets `STARTED`.
- **Stall watchdog.** `xtc_loop_set_stall_budget(loop0, 20 ms)` with a callback that
  increments `davros_loop_stalls_total` and logs. Any hit means a compute call leaked onto
  a fiber; it is treated as a bug.
- **CPU work that stays on fibers is bounded.** Request bodies over 256 KiB, `image_url`
  decode, and watermark detection run through `xtc_blocking_run`. The SSE formatter and
  headers stay on the fiber.

#### (f) Admission control and back-pressure

- **Units.** The engine keeps today's semantics exactly: capacity = `parallel_slots`, a
  batched request = 1 unit, a whole-engine request = all units, strict FIFO,
  `--queue-size` waiting entries (0 → immediate 429), `--queue-timeout` measured with
  `xtc_clock_mono` (fixes the `CLOCK_REALTIME` issue), and `QUEUED{position}` sent when a
  waiter's position changes. The web UI shows these positions (`webui/src/lib/ChatWindow.svelte:55-60`).
- **Mailboxes.**
  - engine: `mailbox_cap = clamp(4 × (DAVROS_PARALLEL_MAX + queue_size), 1024, 65536)`,
    watermark 80 % → log + gauge. A request proc that gets `XTC_E_AGAIN` on `ADMIT`
    answers 503.
  - request procs: `mailbox_cap = 256`. The engine sends at most one `PIECES` per job per
    step.
- **Connections.** `xtc_res_attach_net` with an FDS cap = `--max-connections` (new, default
  256) + 16. At the cap `xtc_net_accept` returns `XTC_E_RESOURCE`, the connection stays in
  the kernel backlog, and the listener backs off 10 ms (the `05_rexis/main.c:236-250`
  pattern, which avoids the EMFILE busy loop). TASKS cap = max-connections + 64.
- **Slow clients.** The engine owns each job's outbound buffer (as `job_enqueue` does
  today). When `xtc_send(PIECES)` returns `XTC_E_AGAIN` it keeps the bytes and retries
  after the next step. If more than `DAVROS_SLOW_CLIENT_BYTES` (1 MiB, §7 Q5) is pending,
  the job is cancelled with finish_reason `"error"` and the request writes an SSE error.
  Today the buffer grows without bound.
- **Read deadlines.** Header and body reads use a `--read-timeout` (new, default 30 s)
  through `xtc_proc_wait_fd` timeouts. Today there is none.

#### (g) Cancellation

| Source | Path |
|---|---|
| `POST /v1/chat/completions/cancel` | request proc → `xtc_svr_call(engine, CANCEL_BY_ID{id})` → reply `{matched}`. Replaces `CancelState` and its 64-entry cap. |
| Client disconnect | the request proc waits with `xtc_proc_wait_fd(fd, XTC_IO_READABLE \| XTC_IO_HUP \| XTC_IO_ERR, …)` while it waits for pieces. EOF or HUP → `CANCEL` to the engine. A disconnect is now detected while queued or prefilling, not only on the next failed write (`mistakes.md:83-87`). |
| Request proc dies | the engine monitors the pid from `ADMIT`. DOWN → cancel the job; the engine frees it when the step returns. |
| Engine dies | request procs monitor the engine. DOWN → write a 503 or an SSE error and exit. |
| Inside a step | the engine sets `job->cancel` (`_Atomic int`). The consume callback returns non-zero on the device thread, as `cancel_registry_check` does now, but without a mutex and a scan. |
| Shutdown | the engine's sticky shutdown flag: queued jobs are rejected 503, active jobs are cancelled, new `ADMIT`s are refused (keeps `mistakes.md:88-91`). |

#### (h) Crash isolation and KV ownership

- **Fault guard.** `xtc_fault_guard_install()` is called from the first proc on loop 0,
  after `tn_simd_init()` and calibration (§1.5). In release builds a SIGSEGV/SIGBUS/SIGFPE
  in a request proc unwinds only that proc. Its fd is closed by
  `xtc_proc_recovery_track_fd`, and the engine sees DOWN and cancels the job.
- **What a supervisor restart means for an in-flight batch.**
  1. The engine is killed or faults. A step may still be running on the device thread
     using the RunStates.
  2. The new engine's init sets `EngineResources.owner = self` (an atomic pid that the
     device thread reads when it sends) and bumps `EngineResources.generation`. If
     `device_worker_idle()` is false, it waits for the in-flight `STEP_DONE`, which is now
     addressed to the new pid, and discards its results.
  3. Every job in `EngineResources.jobs` is failed: an `ERROR{engine_restarted}` goes to
     its request pid, and the job is freed.
  4. Every slot's prefix cache is reset and the prompt store is cleared, because either may
     have been mid-update. Each slot's `current_pos` is set to 0. RunState memory is kept.
  5. Then it serves.
- **Device thread, model, weights:** process lifetime, owned by `main`. They are freed only
  after `xtc_app_run` returns **and** `device_worker_stop_join()` returns. This makes the
  2026-10-22 use-after-free at shutdown (`mistakes.md:88-91`) structurally impossible, and
  removes the deliberate leak at `http_server.c:1302-1309`.
- **Agent tool sandbox.** `cmd_exec.c` is reached only from REPL `/agent`, with no libxtc
  in the process. It stays as is. Its fork-safety bug (§1.4) is a separate fix: resolve the
  path before `fork`.

  If tool use ever becomes reachable from the server, use `xtc_osproc_spawn` in fn mode.
  The child does only `dup2(ctrl_fd → 1,2)`, `setrlimit`, and `execv(pre-resolved path)`,
  all async-signal-safe. The parent does `xtc_osproc_wait(timeout)` +
  `xtc_osproc_signal(SIGKILL)`. `xtc_osproc` already resets the child's signal mask, closes
  fds ≥ 3, and resolves PATH before `fork` (`src/orc/osproc.c:400-440`). Its exec mode
  cannot redirect stdout or set rlimits, hence fn mode. `xtc_xproc` is not needed.

### 3.4 Message table

| # | From → To | Message | Mechanism | Payload / ownership |
|---|---|---|---|---|
| 1 | listener → request | (spawn arg) | `xtc_proc_spawn_monitor` | heap `ConnArgs{fd, peer}`; owned by the child |
| 2 | request → engine | `ADMIT` | `xtc_send` | `{job*, units, kind, public_id}`. The prepared `EngineJob` (GenSession, prompt, params) **moves** to the engine. On `XTC_E_AGAIN` the request keeps it and answers 503. |
| 3 | engine → request | `QUEUED{position}` | `xtc_send` | small; repeated on position change |
| 4 | engine → request | `REJECTED{429\|503, reason}` | `xtc_send` | the job moves back to the request |
| 5 | engine → request | `STARTED` | `xtc_send` | |
| 6 | engine → request | `PIECES{n, bytes}` | `xtc_send` (one per step) | NUL-separated pieces, as `job_enqueue` does today |
| 7 | device thread → request | `PIECES` (exclusive jobs only) | `xtc_send` from a foreign thread | per callback; on `XTC_E_AGAIN` buffered on the job |
| 8 | engine → request | `DONE{finish, prompt/completion/cached tokens, extras*}` | `xtc_send` | the job moves back; the request frees it. If the send fails (request gone), the engine frees it. |
| 9 | request → engine | `CANCEL{public_id}` | `xtc_send` | |
| 10 | any request → engine | `CANCEL_BY_ID`, `STATS`, `CLEAR_CACHES` | `xtc_svr_call` | replies: `{matched}`, `{slots, busy, waiting, kv_committed, kv_budget}`, `{ok\|busy}` |
| 11 | engine → device thread | `STEP{plan*}` / `EXCLUSIVE{job*}` | `device_worker_submit` (mutex + cond, one slot) | the plan and its sessions belong to the device thread until #12 |
| 12 | device thread → engine | `STEP_DONE{generation, plan*, err}` / `STEP_SUBMITTED{fence_fd}` | `xtc_send` from a foreign thread to `EngineResources.owner` | ownership returns to the engine |
| 13 | runtime → engine, request, listener | `DOWN` | `xtc_monitor` | decoded with `xtc_down_info` |
| 14 | request → update_checker | `GET`, `CHECK_NOW` | `xtc_svr_call` | reply: an `UpdateInfo` copy |
| 15 | request → config_writer | `SAVE{json}` | `xtc_svr_call` | reply: `{status, body}` |
| 16 | app → static children | `XTC_APP_SHUTDOWN_MSG` | `xtc_app_shutdown` (from `xtc_app_drain_on_signal`) | |

### 3.5 Request lifecycle (`POST /v1/chat/completions`, streaming)

1. `request` reads headers and body (deadline), checks auth/CORS, and parses JSON. Bodies
   over 256 KiB are parsed on the pool.
2. `request` builds an `EngineJob` and runs `gen_session_prepare` through
   `xtc_blocking_run`: template render + tokenize on an 8 MiB pool stack. Prepare does not
   touch a RunState (`gen_session.h:81-89`). Concurrent prepares on the shared `Tokenizer`
   must be TSan-checked in P2. Per-session state already moved out of the tokenizer
   (`mistakes.md:102`); `decode_buf` is thread-local.
3. `request` sends `ADMIT` and monitors the engine. It writes SSE headers on `QUEUED` or
   `STARTED`, and `: queued N` comments on `QUEUED`.
4. The engine admits at a step boundary: pick slot, make room, `gen_session_start` on the
   slot's RunState, monitor the request pid.
5. The engine builds a plan (decode rows first) and submits it to `cpu0`. On `STEP_DONE`
   it flushes `PIECES` per job, finishes done jobs (`gen_session_end`, `DONE`), applies
   cancels, admits waiters, and submits the next plan.
6. `request` writes pieces with `conn_write_all` (non-blocking `send` + `wait_fd`
   WRITABLE, deadline), writes the final SSE event, closes the fd, and exits. DOWN reaches
   the listener and the engine.

Whole-engine jobs (image, best-of, MCTS, architectures the batched forward does not
support, `--parallel 1`) take all units. The engine waits until no batched job is active,
then submits `EXCLUSIVE`. Vision prefill (`vision_pipeline_run`) runs inside that
exclusive job on the device thread, which also removes the `static stripped_prompt_buf`
dependency on `generation_mutex` (`http_server.c:610`).

---

## 4. HTTP

- **Parser:** keep `http_parse` and the route table (`http_server.c:846-1066`). It is small,
  tested by unit tests, and has no external dependency. Only the I/O under it changes.
- **I/O helpers** (new `src/api/conn_io.c`):

  ```c
  int conn_read_some(int fd, void *buf, size_t cap, size_t *n, int64_t deadline_ns);
  int conn_write_all(int fd, const void *buf, size_t len, int64_t deadline_ns);
  ```

  Both are non-blocking `recv`/`send(MSG_NOSIGNAL|MSG_DONTWAIT)`; on `EAGAIN` they call
  `xtc_proc_wait_fd(fd, XTC_IO_READABLE|XTC_IO_HUP|XTC_IO_ERR or XTC_IO_WRITABLE, remaining)`.
  Every `write(fd, …)` site in §1.1 T6 and `sse_stream.c:45-53` calls `conn_write_all`
  instead. `sse_write_token` keeps its signature but takes a `Conn *` (fd + deadline).
- **Listener:** `xtc_net_listen(XTC_NET_INET, "127.0.0.1", port, &opts, &fd)` (binding
  stays loopback), then `xtc_net_accept` in a loop until `XTC_E_AGAIN`, then
  `xtc_proc_wait_fd(fd, XTC_IO_READABLE, 100 ms)` so it also sees mailbox messages
  (shutdown). The backlog grows from 16 (`HTTP_BACKLOG`) to the libxtc default.
- **`signal(SIGPIPE, SIG_IGN)`** stays as defence in depth. Sends use `MSG_NOSIGNAL`.
- **Keep-alive:** not in scope. Responses stay `Connection: close` (§7 Q3).
- **Static files:** embedded assets are written from memory. The `--static-dir` file read
  runs in `xtc_blocking_run`.
- **TLS:** libxtc has `xtc_tls` (OpenSSL/LibreSSL/BoringSSL/GnuTLS/wolfSSL/mbedTLS, kTLS,
  `src/inc/xtc_tls.h`, `docs/tls.md`) and it plugs into the same fd model. davros binds
  loopback only and has no TLS today. Adding it would also add a TLS library to the
  release binary, which currently depends only on libc/libm (`docs/RELEASING.md:97,131`).
  Not in this plan. libxtc is configured `--with-tls=none` (§7 Q2).

---

## 5. Build integration

### 5.1 How libxtc is consumed

- **Submodule** `third_party/libxtc` (codeberg `gregburd/libxtc`), pinned at tag `v2.1.2` when
  this was written and at `v2026.12.26` (ABI level 3.0.0, a development release of libxtc's 3
  line) since 2026-12-27. Initialized without `--recursive`: libxtc's `examples/` submodule is
  not needed, and configure says so and skips those tests.
- **libxtc 3.0's outcome codes.** Every timed wait returns `XTC_E_TIMEDOUT` when it runs out
  (2.x returned `XTC_E_AGAIN` from most of them), and `XTC_E_AGAIN` means only "would block
  now" (an `XTC_NOWAIT` try, a full mailbox, a non-blocking accept or TLS step). davros tests a
  run-out with `xtc_err_is_timeout(rc)`, never against either code. The compiler finds none of
  these sites: the census in libxtc's `docs/upgrading-3.0.md` lists the timed calls, and each
  davros caller is read against it at a libxtc bump. A call made outside its `@context` tag is
  `XTC_E_STATE` in 3.0; davros branches on no wrong-context code. `make XTC_STRICT_CONTEXT=1`
  builds libxtc with `--enable-strict-context`, which logs one WARN line per call site that
  calls libxtc outside its tag (only in a process with a default logger: `davros_rt_init()`
  installs one). It is a diagnostic build, never the default.
- Considered and rejected:
  - pkg-config `xtc`: needs a system install that matches davros's variant flags, and the
    portable `make dist` needs a specific static build.
  - The amalgamation: ucontext only.
  - meson: at parity but "not yet exercised in CI" (`libxtc/README.md:348-367`).
- **The canonical build** is `dist/configure` + `make libxtc.a` (`dist/configure` is
  committed, so no autoconf is needed). Builds must be out of source.
- **Configure flags for davros (P0–P3):**

  ```
  --with-tls=none --with-io-backend=epoll --with-accel=no
  ```

  - epoll keeps the release binary free of liburing. io_uring can be measured later.
  - On macOS and FreeBSD, `auto` (kqueue) is used and `--with-io-backend` is omitted.
  - `--enable-sched-policy` is not needed (no `xtc_batch`).
  - The coroutine substrate is `auto`: fcontext on Linux x86-64/aarch64 glibc and Apple
    Silicon, ucontext on macOS x86-64.
- **Measured on the authoring host:**

  | Step | Result |
  |---|---|
  | `configure` | 1.6 s |
  | `make -j8 libxtc.a` | 1.8 s (2.6 MB archive) |
  | davros `make release -j16`, for comparison | 11 s |
  | A C99 consumer using `xtc_app` + `xtc_blocking_run`, linked statically against that `libxtc.a` | runs; `ldd` shows only libc, libm, libpthread |

### 5.2 Makefile (sketch)

```make
XTC_SRC      := third_party/libxtc
XTC_VARIANT   = $(1)                                   # release|debug|dist|tsan|coverage
XTC_BUILD     = build/xtc-$(XTC_VARIANT)
XTC_LIB       = $(XTC_BUILD)/libxtc.a
XTC_CONF      = --with-tls=none --with-accel=no $(if $(filter Linux,$(UNAME_S)),--with-io-backend=epoll)
XTC_INC       = -isystem $(XTC_SRC)/src/inc -isystem $(XTC_BUILD)   # xtc_config.h is generated
# per variant: CFLAGS for libxtc (no -march=native in dist)
XTC_CFLAGS_release = -O2 -g
XTC_CFLAGS_debug   = -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer
XTC_CFLAGS_dist    = -O2 $(DIST_MARCH)
XTC_CFLAGS_tsan    = -O1 -g -fsanitize=thread

$(XTC_LIB):
	mkdir -p $(XTC_BUILD)
	cd $(XTC_BUILD) && CC="$(CC)" CFLAGS="$(XTC_CFLAGS_$(VARIANT))" \
	    LDFLAGS="$(XTC_LDFLAGS_$(VARIANT))" $(abspath $(XTC_SRC))/dist/configure $(XTC_CONF) >configure.log
	$(MAKE) -C $(XTC_BUILD) libxtc.a
```

- `CFLAGS_COMMON` gains `$(XTC_INC)`. The binary and the server tests link `$(XTC_LIB)`.
  `-pthread` is already in `LDFLAGS` (`Makefile:54`).
- `ensure_variant` (`Makefile:120-135`) adds the libxtc commit (`git -C third_party/libxtc
  rev-parse HEAD`) and `$(CC)` to the stamp, so switching variant, compiler or pin rebuilds
  libxtc too.
- **C99:** davros stays `-std=c99`. libxtc's public headers compile under `-std=c99
  -Wpedantic` except for four `_Atomic` warnings from `xtc_res.h:79-81,88`, which come in
  through `xtc_chan.h` → `xtc_svr.h`. With `-isystem` they are silent: verified clean with
  `-Werror`. davros already uses `<stdatomic.h>` in C99 mode (`thread_pool.h`), so this
  adds no new dialect dependency.
- `make dist`: `libxtc.a` is static; with `--with-tls=none` its private link deps are just
  `-pthread` (`build/xtc-*/xtc.pc` `Libs.private`). The `ldd` check in `release.yml`
  stays libc/libm only.

### 5.3 CMakeLists.txt

Both build systems are first-class, so they stay in sync:

- `ExternalProject_Add(libxtc SOURCE_DIR third_party/libxtc CONFIGURE_COMMAND
  <SOURCE_DIR>/dist/configure ${XTC_CONF} BUILD_COMMAND make libxtc.a
  BUILD_BYPRODUCTS <BINARY_DIR>/libxtc.a)`, with `CC`/`CFLAGS` taken from the CMake build
  type and `DAVROS_DIST`.
- `add_library(xtc STATIC IMPORTED)`, plus `target_include_directories(davros SYSTEM
  PRIVATE …/src/inc <BINARY_DIR>)`, plus `add_dependencies`.
- The security-audit workflow (CMake + ASan/UBSan) gets the debug flags through the CMake
  build type.

### 5.4 Sanitizers

- **ASan/UBSan** (`make test`, `make debug`): libxtc is built with the same sanitizer
  flags. Its switch annotations let ASan track fiber stacks, including with
  `detect_stack_use_after_return=1` (`KNOWN_ISSUES.md:2830-2862`). For LSan-clean exits,
  `xtc_app_destroy` and then `xtc_blocking_shutdown()`: completed coroutine tasks are kept
  until loop fini (`docs/ARCHITECTURE.md`, module status).
- **TSan:** libxtc's fiber-identity annotations are clang only. gcc's libtsan has no fiber
  API, so a gcc TSan build of libxtc reports false races across fiber switches
  (`libxtc/docs/testing.md:113-125`).
  - `make test-tsan` gains `CC=clang` for every test that links libxtc (`test_engine`,
    `test_http_conn`, `test_api_server`).
  - The thread-pool/matmul TSan tests keep running under gcc.
  - `.github/workflows/security_audit.yml:41` adds a clang TSan step.
  - glibc 2.44 + TSan `longjmp` is fixed in `v2.1.2` for x86-64 only.
- **Valgrind:** fiber stacks are registered with memcheck (`KNOWN_ISSUES.md:1734-1764`).
- **Fault containment under ASan:** ASan installs its own SEGV handler. Containment tests
  run on the release variant (§7 Q11).

### 5.5 Licensing and docs

libxtc is ISC and davros is MIT. Add libxtc to `NOTICE`. The submodule commit and
configure flags go in `docs/ai/project-overview.md` (stack and dependencies) and in
`decision-log.md`. CI: `actions/checkout` with `submodules: true`, and cache
`build/xtc-*` keyed on the submodule SHA.

---

## 6. Migration plan

Every phase must pass, before merge:

- `make release`, `make test` and `make debug` with `CC=gcc` and `CC=clang`;
- `make test-tsan` for phases that touch concurrency (clang for libxtc tests);
- the golden check, CLI and server: "What is the capital of France?" → contains "Paris"
  (`tests/golden_regression.sh`, the `release.yml` assert);
- `tests/e2e_api_concurrency.sh`, `tests/e2e_parallel.sh`, `tests/e2e_prompt_cache.sh`;
- no tok/s regression, A/B against the previous commit on the same host:
  - CLI: `tools/regression_bench.sh`;
  - server: `tools/bench_parallel.py` at `--parallel 1` and `--parallel 4`;
  - best-of-N, 5 runs each, interleaved;
- `CHANGELOG.md` `[Unreleased]` entries for anything user-visible; `davros config` schema
  and README updates for new flags (DoD #6, #7).

Measured baseline on the authoring host (one run, not a benchmark): `make release` of
`b088753` with SmolLM2-135M-Instruct F16 at 4 threads prints "The capital of France is
Paris." at 131.20 tok/s.

**Release rule:** P1 and P2 ship in the same release, because P1 keeps chat on a legacy
thread (below).

### P0 — Build integration and runtime skeleton (no behaviour change)

- **Files:**
  - `.gitmodules`, `third_party/libxtc` @ `v2.1.2`;
  - `Makefile` (§5.2), `CMakeLists.txt` (§5.3), `.github/workflows/{ci,release,security_audit}.yml`
    (submodules, cache);
  - new `src/runtime/xtc_rt.c` + `include/runtime/xtc_rt.h`: - `davros_rt_init()`:
    `xtc_runtime_set_stack_size(256 KiB)`, `xtc_runtime_set_blocking_threads(4)`; called only in
    server mode, after `tn_simd_init` and calibration;
    - `davros_rt_version()`;
  - `src/cli/main.c` `--version` also prints `libxtc <xtc_version_string()>`;
  - `NOTICE`, `docs/ai/project-overview.md`, `docs/ai/decision-log.md`.
- **Tests:**
  - new `tests/test_xtc_runtime.c`: an `xtc_app` with one child that checks
    `xtc_runtime_get_stack_size() == 256 KiB`, round-trips `xtc_send`/`xtc_recv`, runs
    `xtc_blocking_run` on a painted 200 KiB stack buffer, and verifies a clean `xtc_app_destroy` +
    `xtc_blocking_shutdown` under LSan;
  - `release.yml`: `ldd davros` still shows libc/libm only.
- **Risks:**
  - CI build time: about 4 s per variant;
  - macOS (kqueue/fcontext) and clang ASan on fcontext: both covered by libxtc CI;
  - submodule friction for contributors: a Makefile check prints
    `git submodule update --init third_party/libxtc` when the tree is missing.
- **Rollback:** revert the PR. Nothing calls libxtc outside the test.

### P1 — HTTP server on fibers (chat still on a legacy thread)

- **Files:**
  - `src/api/http_server.c`: listener and request procs; `api_server_start` creates the
    app, `api_server_run` replaces the `pause()` loop, `xtc_app_drain_on_signal` replaces
    `main.c:922-947`;
  - new `src/api/conn_io.c`;
  - `src/api/sse_stream.c`, `src/api/static_assets.c`: take `Conn *`;
  - `src/api/update_endpoint.c`, `src/api/config_endpoint.c`: called through
    `xtc_blocking_run`;
  - `src/cli/main.c`;
  - `include/api/api_server.h`: `running` becomes `_Atomic int`.
- **Interim chat path:** for `POST /v1/chat/completions` (only), the request proc hands the
  fd to a detached legacy thread that runs today's `handle_chat_completions` unchanged
  (blocking fd: `O_NONBLOCK` cleared) and exits. This keeps `GenQueue`, 429 and queue
  semantics byte-for-byte for one phase. Every other route is served on fibers.
- **New flags** (schema + `/v1/config` + README): `--max-connections` (256),
  `--read-timeout` (30 s), `--shutdown-timeout` (30 s; the drain budget for
  `xtc_app_shutdown`).
- **Tests:**
  - new `tests/test_http_conn.c`: request procs on a loop over `socketpair` — partial
    reads, the 413 limit, read deadline expiry, `conn_write_all` against a reader that
    stalls then drains, HUP while reading, `XTC_E_RESOURCE` back-off at the FDS cap;
  - `tests/e2e_api_concurrency.sh` extended: 300 idle sockets do not block `/health`; a
    slowloris client is closed after `--read-timeout`; SIGTERM drains within
    `--shutdown-timeout`.
- **Risks:**
  - interaction with the existing SIGINT/SIGTERM handler: removed in this phase;
  - blocking calls left on the loop: the stall watchdog is armed in tests with a callback
    that fails the test.
- **Rollback:** revert. The old listener is gone, so this is one PR.

**As built (P1+P2 together, 2026-11-09).** The chat path did not stay on a legacy thread: P1
and P2 landed as one change. Differences from the plan above and below:
`--client-timeout` (one deadline for reads and writes, default 30 s) instead of
`--read-timeout`; the connection cap is a counter in the listener (it stops accepting at
`--max-connections`), not `xtc_res` metering; `main.c` keeps its own signal handler and calls
`api_server_stop`, which runs `xtc_app_shutdown` (30 s drain, 2 s force); no keep-alive.
Request procs own their `EngineJob`; the engine frees one only when its requester is DOWN.
Device hand-off overhead, measured on werk (8 pinned cores, SmolLM2-135M f16, 4 threads):
mean gap between device jobs 45 µs, 0.27% of device busy time at `--parallel 4`; 0.07% at
`--parallel 1` (one exclusive job per request). Server throughput A/B against `e312a93`, 16
interleaved rounds at `--parallel 4`: 249.1 vs 248.0 tok/s (+0.4% ± 1.5%, 1 SE); an A/A run
of the base binary showed ±1.3%. Tests: `tests/test_engine.c`, `tests/e2e_server_io.sh`.

### P2 — Engine proc and CPU device worker (replaces scheduler, queue, cancel, mutex)

- **Files:**
  - new `src/engine/engine.c`: admission, slots, KV budget, message loop. Built from
    `batch_scheduler.c`'s `pick_slot`, `kv_make_room`, `start_job`, `admit`,
    `finish_done`, and `gen_queue.c`'s FIFO.
  - new `src/engine/engine_resources.c`;
  - new `src/engine/device_worker.c` + `src/engine/device_cpu.c` (`step()` and the
    exclusive generate calls);
  - new headers under `include/engine/`;
  - `http_server.c`: chat goes through `ADMIT`; the legacy thread is removed;
  - delete `src/api/gen_queue.c`, `src/api/cancel.c`, `src/api/batch_scheduler.c` and their
    headers, and the `generation_mutex`;
  - `docs/ai/project-overview.md`, `decision-log.md`.
- **Tests:**
  - new `tests/test_engine.c`, ported from `tests/test_batch_scheduler.c`,
    `test_gen_queue.c` and `test_cancel.c`:
    - byte-identical text vs `generate_ex`, greedy and seeded, N=4;
    - FIFO with whole-engine waiters (no starvation);
    - 429 when `--queue-size 0`; queue timeout;
    - cancel by id; cancel on request-proc DOWN and on client EOF;
    - slow-client cap;
    - KV-budget waiting and eviction;
  - concurrent `gen_session_prepare` on one `Tokenizer` under clang TSan;
  - `e2e_parallel.sh` unchanged and passing.
- **Perf gate:**
  - `bench_parallel.py --parallel 1/4/8` and single-stream CLI-vs-server tok/s, A/B vs P1.
    Budget: within run-to-run noise; investigate anything worse than 1 % at `--parallel 1`.
  - If the per-step hop shows up: the device thread runs up to K decode steps back to back
    while no admission, cancel or flush is pending (an atomic `attention` flag the engine
    sets).
- **Risks:**
  - the ownership hand-off of sessions between engine and device (TSan-tested);
  - exclusive jobs' foreign-thread sends;
  - client-visible change: disconnects are now detected while queued (an improvement; add
    a CHANGELOG line);
  - slow-client cancellation is new behaviour (CHANGELOG + `/v1/config`).
- **Rollback:** revert P2 together with P1 (same release).

### P3 — Supervision, restart semantics and background procs

- **Files:**
  - `engine.c`: restart init (§3.3(h)): owner pid, generation, quiesce, fail jobs, reset
    caches;
  - `xtc_fault_guard_install` from the first proc;
  - new `src/update/update_proc.c`: the `update_service_*` state moves into the proc;
    `update_check()` itself is unchanged and runs through `xtc_blocking_run`;
  - new `src/api/config_writer.c` (`xtc_svr`);
  - root supervisor options set explicitly;
  - `main.c`: shutdown order — `xtc_app_run` returns → `device_worker_stop_join` → free
    model;
  - remove the deliberate leak at `http_server.c:1302-1309`.
- **Tests:**
  - new `tests/test_engine_restart.c`: a fault point in the engine (`xtc_inject_attach`
    on a named point, compiled into tests only) kills the engine mid-step. In-flight
    requests get `ERROR`; the device thread's late `STEP_DONE` reaches the new engine and
    is discarded; the next request generates correct text; prefix caches are reset.
  - restart intensity: 6 crashes in 60 s → root exits → `xtc_app_run` returns an error;
  - request-proc contained fault (release variant only): other connections unaffected;
  - `/v1/update/check` never blocks a request (fetcher stub sleeps 2 s,
    `update_set_fetcher`);
  - SIGTERM drain e2e: no ASan/LSan report at exit.
- **Risks:** ASan's SEGV handler vs the fault guard (§7 Q11); restart while an exclusive
  vision job holds the device for seconds — quiesce waits; covered by a test with a slow
  stub device.
- **Rollback:** revert. P2 runs without restart semantics.

**As built (P3, 2026-11-10).** Implemented: the restart steps of §3.3(h) with the tables in
`EngineShared.state` (not a separate `EngineResources`); the device's completion goes to an
atomic owner pid (`device_worker_set_owner`) instead of a generation counter; queued jobs
survive a restart (only running jobs get the 503); TRANSIENT children; fault guard from a
first proc on the loop (off under the sanitizers unless `DAVROS_FAULT_GUARD=1`; the thread's
signal stack is restored before it exits, which ASan needs); critical sections around list
mutations; `engine_wait_restart` on the request side; hang watchdog (`--step-timeout`,
`xtc_dump` + exit 70); stall watchdog (20 ms, `davros_loop_stalls_total`); `GET /ready`;
the injection point `davros.engine.device_done`. Tests: `tests/test_engine_restart.c` (kill,
contained engine fault, contained request-proc fault, restart intensity, hang) and
`tests/e2e_engine_restart.sh` (fault in a live server; no ASan/LSan report at exit under the
debug build). Not done: the update-service and config-writer procs (no user-visible gain
while the blocking pool already keeps that work off the loop). The P3 note about removing a
deliberate leak at `http_server.c:1302-1309` no longer applies: the P1/P2 rewrite removed it.

### P4 — Device-worker abstraction beyond CPU

- **Files:**
  - `include/engine/device_worker.h`: `DeviceOps` with the fence path;
  - `src/engine/device_fake.c` (test-only: deterministic step with injected latency;
    variants FENCE via `eventfd`, and waiter);
  - configure `--with-accel=auto` on Linux; `xtc_accel_probe` output in `/v1/config`
    (`features.accel`);
  - reentrancy fixes required before two devices can share a process (§1.6): per-RunState
    scratch for `qwen35_attention.c` and `qwen3moe_attention.c`, `moe_router.c`
    `visited` on the stack or in RunState, `g_expert_hits` / step timing per session or
    atomic, `pthread_once` for the LUT tables;
  - a router proc only when a second device exists.
- **Tests:** `test_device_worker.c` (fake FENCE path: the engine parks on an `eventfd` via
  `xtc_proc_wait_fd` while serving mailbox traffic; fake waiter path); TSan with two fake
  devices running forwards of Qwen3.5/Qwen3-MoE synthetic fixtures at once
  (`tests/test_gguf_loader_qwen3moe.c`).
- **Risks:** none for CPU users; the reentrancy fixes touch kernels, so A/B tok/s for
  Qwen3.5/MoE models.
- **Rollback:** revert. CPU worker unaffected.
- A real GPU backend is a separate project. It depends on the runtime choice (§7 Q8).

**As built (P4, partly, 2026-11-12).** Vulkan is the first backend (`src/gpu/`). The fence path
of §3.3(b): `vk_submit_async` exports the step's fence as a SYNC_FD sync_file; the device thread
returns; a `gpu-fence` proc (monitored by the engine, not linked) parks in
`xtc_accel_wait_fence` and sends `ENGINE_FENCE_DONE`; the next device job collects the step and
submits the next (`device_run_core_next`). libxtc is configured `--with-accel=auto` on Linux;
`xtc_accel_probe` feeds `--list-devices` and `/v1/config` `features.accel`. Not done: the
`DeviceOps` vtable, the per-RunState scratch reentrancy fixes, a router for two devices. The
DST (`make check-dst`) runs the real device workers since 2026-11-19: their completions take
seeded virtual times through libxtc 2.2.0's `xtc_sim_external_begin/_complete`, and the
`EngineDeviceOps` seam it used before is gone. Its sim libxtc is the vendored tree configured
`--with-io-backend=sim` and installed into a prefix of its own (`build-dst/xtc-inst`, CMake
`xtc_sim-inst`: `libxtc-sim.a`, `xtc-sim.pc`, the public headers), and the DST compiles against
that prefix only, so it cannot reach libxtc's internal headers.

### P5 — Observability

- **Files:**
  - `src/api/metrics.c`: davros counters move to `xtc_counter`/`xtc_gauge`; new
    histograms `davros_ttft_seconds`, `davros_inter_token_seconds`,
    `davros_queue_wait_seconds`, `davros_step_seconds`, `davros_rows_per_step`;
  - gauges from engine `STATS`, `xtc_proc_mailbox_stats(engine)`,
    `xtc_loop_stall_count`, `xtc_res_used/high/rejects` (FDS, TASKS);
  - rendering through `xtc_metrics_iterate` into the existing text format with `davros_`
    names. `xtc_metrics_dump_prometheus` writes to an fd synchronously, which does not fit
    a non-blocking socket.
  - `xtc_tail_from_env()` at start (operator sets `XTC_TAIL_ENABLE=sched`);
    `xtc_tail_spill_dial9(<state dir>/traces)` on shutdown;
  - `xtc_trace_causal_enable` in debug builds;
  - `docs/BENCHMARK.md` / README only if numbers change.
- **Tests:** `tests/test_metrics.c` extended (format, histogram buckets monotonic);
  `/metrics` under load does not stall streaming (watchdog count stays 0).
- **Risks:** metric name changes break dashboards. Keep existing names, add new ones.
- **Rollback:** revert.

### P6 — Optional, each its own decision

- **Distributed:**
  - first, add `SO_RCVTIMEO`/`SO_SNDTIMEO` to `tensor_rpc.c` (a bug fix, not migration);
  - later, `--rpc-worker` as an `xtc_app` (listener proc + session proc + CPU device
    worker). The coordinator RPC stays on the device thread, where blocking is allowed.
- **Pinning:** pin the device and pool threads with `pthread_setaffinity_np`, Linux only,
  A/B.
- **io_uring backend:** A/B; needs liburing static for `dist`.
- **TLS, keep-alive, multi-loop (`--io-loops`):** only on measured need.

---

## 7. Open questions for the owner

Answered 2026-11-08 (see `docs/ROADMAP.md` § Decisions): q1 one loop until measured as the
bottleneck; q2 TLS later, not in v1; q8 Vulkan first; davros lives on Codeberg `master`.

1. **One I/O loop by default.** Is a single loop acceptable as the long-term default?
   davros is a local, loopback-bound server, and a single loop avoids the whole migration
   bug class. Multi-loop would need migratable procs and measurement.
2. **TLS.** In scope at all? If yes: static OpenSSL in `make dist`, or a separate TLS-enabled
   asset?
3. **HTTP keep-alive.** Keep `Connection: close`?
4. **New flags and defaults:** `--max-connections 256`, `--read-timeout 30s`,
   `--shutdown-timeout 30s`. Names, ranges, and whether they are persistable keys in
   `src/config/davros_config.c` `g_schema`.
5. **Slow-client policy.** Cancel a stream after 1 MiB of unsent output? Or block the job
   (stalling its slot), or drop pieces?
6. **CPU pinning experiment.** Is Linux-only `pthread_setaffinity_np` for the device and pool
   threads acceptable? libxtc offers no public pin API.
7. **Distributed RPC.** Migrate `--rpc-worker` to libxtc (P6), or leave it and only add
   socket timeouts?
8. **First GPU/NPU runtime** (CUDA, Vulkan, OpenCL, Level Zero, Metal). This decides fence fd
   vs persistent waiter thread, and whether `--with-accel` matters.
9. **`xtc_batch` later.** Answered by libxtc 2.2 (a group can be created on a running loop);
   the scheduler stays davros's for the reasons in §3.3(c).
10. **libxtc pin policy.** Track the 2.1.x LTS line, or move to 2.2 when it is tagged (it
    carries the pid-across-executors fix that matters only with two executors)?
11. **Fault containment in sanitizer builds.** Accept release-only containment tests, or
    invest in making the fault guard and ASan coexist?
12. **TSan in CI.** Move the libxtc-linked TSan tier to clang (required for fiber
    annotations), keeping gcc TSan for the thread-pool tests?
13. **Windows.** Windows is a target (owner, 2026-11-08), but davros has no Windows build
    today (`docs/research/portability-audit.md`: the thread pool is a stub there). On libxtc,
    `xtc_app_drain_on_signal` and `xtc_osproc` return `XTC_E_NOSYS` on Windows, so the
    server needs a console-control-handler shutdown path and the agent sandbox needs its own
    `CreateProcess` path. Sequence it after the Unix ports (audit §5).
14. **Fixes found during this review**, outside the migration. These are
    independent and small:
    - `cmd_exec.c` runs `snprintf` in the forked child of a multithreaded process (§1.4);
    - `gen_queue.c:73` computes deadlines from `CLOCK_REALTIME` (goes away in P2);
    - `tensor_rpc.c` has no socket timeouts;
    - `http_server.c:916` has no read deadline, and connection threads are unbounded;
    - `ApiContext.running` is a racy `volatile int`;
    - `update_service_poll` joins a thread on the request path (`update_check.c:478`);
    - unsynchronized lazy init in `ternary_matmul_lut_avx512bw.c:100-116`.

    Should they go in now, as separate PRs, or be folded into P1–P3?
