---
applyTo: "src/api/**,include/api/**,tests/test_api_server.c,tests/test_cors.c,tests/test_auth.c,tests/test_metrics.c,tests/test_engine.c,tests/test_engine_restart.c,tests/test_openapi.c,tests/e2e_server_io.sh,tests/e2e_engine_restart.sh"
---
# Copilot scoped rules: api / HTTP server (adapter for docs/ai/decision-log.md Phase 22, mistakes.md)

- Hand-rolled HTTP/1.1 over raw sockets, no external HTTP library; loopback-only by default.
- CORS/auth are off by default — don't change; keeps loopback experimentation open.
- libxtc server (migration P1/P2): one fiber per connection (`--max-connections`, read deadline
  `--client-timeout`, I/O via `api/conn_io`), and the supervised `engine` proc
  (`engine/engine.c`) owns admission: strict-FIFO units (capacity `--parallel`, default 1), plain
  chat = 1 unit run by `engine/batch_core`, image/best-of/MCTS/cache reset = all units (exclusive,
  slot 0). No free unit → `429` (or FIFO wait with `--queue-size`). Model compute runs only on the
  `device_worker` thread, never on a fiber; blocking file/network work goes through
  `xtc_blocking_run`. Other routes never send to the engine.
- Restarts (P3): `engine`/`listener` are TRANSIENT (5 restarts / 60 s, then exit 1). The
  engine's tables live in `EngineShared.state`; a restarted engine answers running jobs 503
  `engine_restarted` (`retryable`), keeps queued ones, resets caches after the device is idle.
  List/queue edits run in `xtc_proc_critical_*`. Fault guard off under sanitizers unless
  `DAVROS_FAULT_GUARD=1`. `--step-timeout` exits 70 on a hung device; `GET /ready` = engine
  state. Tests: `test_engine_restart.c`, `e2e_engine_restart.sh` (`DAVROS_TEST_FAULT=engine`).
- `src/api/webui_bundle_generated.c` is generated/committed — edit `webui/src` + `make
  webui-bundle` instead.
- "Untested" socket code is not verified code — smoke-test with real `curl`/`curl --raw` before
  trusting it (2026-07-15: four real protocol bugs were hiding behind that label).
- `signal(SIGPIPE, SIG_IGN)` must stay in `api_server_start()`.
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
