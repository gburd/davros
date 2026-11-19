# Claude rule: api (HTTP server, src/api/)

Adapter for the API-layer decisions in `docs/ai/decision-log.md` (Phase 22) and
`docs/ai/mistakes.md` (2026-07-15 socket-layer bugs; 2026-07-16 shutdown-path bugs).

- Hand-rolled HTTP/1.1 over raw sockets — no external HTTP library. Loopback-only by default.
- CORS (`--cors`/`--cors-origin`) and API-key auth (`--api-key`) are both **off by default** —
  don't change this default; it exists so loopback experimentation stays open.
- The server runs on libxtc (migration P1/P2, `docs/design/libxtc-architecture.md`): an app
  thread runs one `xtc_app` whose supervisor has two PERMANENT children, `listener` and `engine`.
  The listener spawns one request proc (fiber, 256 KiB stack) per connection, capped at
  `--max-connections`; reads have a `--client-timeout` deadline (`api/conn_io`). No model compute
  and no blocking file/network call on a fiber: generation runs on the `device_worker` thread,
  config save / update check / watermark / `--static-dir` reads go through `xtc_blocking_run`.
- Restarts (P3): `engine` and `listener` are TRANSIENT children (5 restarts / 60 s, then the app
  ends and `main` exits 1). The engine's tables live in `EngineShared.state`, so a restarted
  engine finds its predecessor's jobs, redirects the device's completion
  (`device_worker_set_owner`), waits for the device to go idle, answers running jobs 503
  "retry the request" (type `engine_restarted`, `retryable`), keeps queued ones, and resets
  every prefix cache and the prompt store. Request procs follow a restart with
  `engine_wait_restart` (libxtc's `xtc_reg_whereis_wait` on the "engine" name, which the
  supervisor sets from the child spec's `reg_name`). Job-list and queue mutations run inside
  `xtc_proc_critical_*` (a fault there aborts). The fault guard is installed on the loop thread
  except under the sanitizers (`DAVROS_FAULT_GUARD=1` forces it); libxtc 2.2 keeps an existing
  signal stack and chains to the crash handler, in either install order. Request procs track
  their fd for recovery; connections are counted by `xtc_res`. `--step-timeout` (default 300 s) exits 70 on a hung
  device job; `GET /ready` reflects engine state. Tests: `tests/test_engine_restart.c`,
  `tests/e2e_engine_restart.sh` (`DAVROS_TEST_FAULT=engine` + the request marker
  `@@davros-crash-engine@@` fault the engine on purpose — test-only, never set it in service).
- Requests hand jobs to the engine with `engine_admit()` (shared inbox that survives a restart;
  `ENGINE_ADMIT` is only a wake-up). Any engine change runs `make check-dst` (deterministic
  simulation, `tests/dst/engine.c`); a new failure mode of the engine gets a planted bug
  (`DAVROS_DST_BUG(n)`) and `make check-dst-bugs` must still catch every one.
- Generation admission is owned by the `engine` proc (`engine/engine.c`): a strict-FIFO queue of
  units (capacity = `--parallel` slots, default 1). A plain chat request takes 1 unit and runs in
  `engine/batch_core` (per-slot RunState/prefix cache, one batched forward per step); image
  input, best-of, tree search and cache reset take **all** units as an exclusive job, so the batch
  core is empty while they use `ctx->run_state` (slot 0). No free unit → `429`, or FIFO wait
  with `--queue-size N` (streaming waiters get `: queued N` comments). The engine monitors each
  request proc: a client that disconnects, or a request proc that dies, cancels its job. All
  other routes (static assets, `/metrics`, `/docs`, `/health`) never send to the engine.
- The web UI bundle (`src/api/webui_bundle_generated.c`) is **generated and committed** — never
  hand-edit it; edit `webui/src` and run `make webui-bundle`.
- Image uploads (`image_url` content parts) decode via `src/api/data_url.c` and run through
  `src/multimodal/vision_pipeline.c` (shared with the CLI's `--image`) — requires the server to
  be started with `--vision`/`--proj`; otherwise images are logged and ignored (text-only).
- A component documented as "untested" is not verified — real socket/HTTP code needs a live
  `curl`/`curl --raw` smoke test, not just the pipe-based logic tests in `tests/test_api_server.c`
  (see the 2026-07-15 mistakes.md entry: four real bugs hid behind that label).
- `signal(SIGPIPE, SIG_IGN)` is required in `api_server_start()` — any client disconnect mid-write
  otherwise kills the whole process.
- `api_server_stop()` calls `xtc_app_shutdown` (the engine rejects queued jobs, cancels running
  ones and exits once the device thread is idle), joins the app thread, **then** destroys the app
  (destroying it on the app thread while `xtc_app_shutdown` still reads it hung, 2026-11-09), and
  stops the device worker — `main()` frees the model right after. `--server` mode's
  Ctrl+C/SIGTERM handling in `main.c` (a `sigaction`-installed handler + a `while
  (!g_shutdown_requested) pause();` loop, not a bare `pause()`) is what makes this path reachable
  at all — don't revert to a bare `pause()`, it silently makes all of `api_server_stop()` and
  `main()`'s later cleanup dead code again.
- Serving metrics (2026-11-10): request procs record timing in `ChatOut` (`t_arrival`,
  `t_started`, `t_first`, `t_last`) and call `metrics_record_*`; histograms are libxtc
  `xtc_hist` with fixed bounds (vLLM's where vLLM has the metric), rendered by
  `xtc_metrics_write_prometheus`; `/metrics` must pass `promtool check metrics`. New metric
  names keep vLLM's meaning with a `davros_` prefix.
- `POST /v1/completions` reuses the chat path with `ChatJob.completions` (raw prompt,
  `text_completion` output, `cmpl-` ids); keep both endpoints' accepted fields in step.
- Unsupported request fields are refused, not ignored (2026-11-10): `json_parse.c` sets
  `ChatRequest.unsupported` and the chat handler answers 400 with `param`. When a field gains
  support, remove it from that list in the same change; unknown keys stay ignored.
- Chat template: `--chat-template-file` sets the server's; requests may override it with
  `"chat_template"` (≤ 64 KiB, `CHAT_SET_CHAT_TEMPLATE`) unless `--no-request-template`;
  `/v1/config chat_template {source,text,request_override,max_bytes}` feeds the web UI editor.
- Tree search (Phase 30): server `--mcts* --mcts-max --prm*`; request `"mcts"`
  (`CHAT_SET_MCTS`, `request_mcts_resolve`); `ApiContext.prm` is the judge. Runs as an
  exclusive engine job.
- Generation knobs: `GET /v1/config` publishes server defaults (CLI flags), valid ranges and
  feature flags; the web UI renders every control from it and hardcodes nothing. Requests
  override any subset (`set_mask` → `request_params_resolve()`); absent fields use the server
  default. Chat-template models receive the **full** message history (never just the last user
  turn). Each chat request resets `run_state->current_pos` to 0.
- `POST /v1/watermark/detect` and the discovery routes never go through the engine
  (tokenizer encode is read-only).
- Phase 21.5 prefix cache (`ApiContext.prefix_cache`, `--prompt-cache`, `cache_prompt`): any new
  code path that writes the RunState's KV outside `generate_ex()` must `prefix_cache_reset()`
  first, or the next request will reuse stale K/V.
- Phase 38 update notices: `GET /v1/update` / `POST /v1/update/check` read the update service
  (`update/update_check.h`) and never go through the engine. Notify-only — never add code that
  downloads or replaces the binary without signed release metadata (decision-log 2026-10-18).
- Brand wordmark: `/v1/config ui.logo_ascii` is rendered server-side from `--ui-title` by
  `brand/block_font.c` (same font as the CLI banner) — never hardcode the logo in `webui/src`.
- Phase 40.3 settings provenance: `/v1/config config.sources` (default/file/env/cli, recorded by
  `davros_config_prepare_argv`) and `POST /v1/config/defaults` (`api/config_endpoint.c`) writing the
  `davros config` file for the next start. State-changing routes on a key-less server must pass
  `api_config_write_allowed()` (JSON content type + same-origin/CORS-allowed Origin); a new
  saveable default needs a row in `g_map` there **and** a `g_schema` key (DoD #6).
