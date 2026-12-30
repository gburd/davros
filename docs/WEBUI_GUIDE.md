# Web UI & CLI Usage Guide

A practical how-to for the UI/UX surfaces added in Phase 22 (web chat UI, HTTP API hardening,
CLI/REPL polish). For the design rationale and screenshots, see the [README UI/UX
section](../README.md#ui-ux); for the design-QA writeup, see
[`docs/design/review-2026-07-15.md`](design/review-2026-07-15.md).

## Web chat UI

### Starting it

```bash
./davros --model models/smollm2.gguf --server --port 8080
# open http://127.0.0.1:8080/ in a browser
```

`--web-ui <auto|on|off>` controls whether `GET /` serves the chat UI (default `auto`: on
whenever `--server` is set). `--static-dir <path>` serves the UI straight off disk instead of
the binary-embedded bundle — useful while editing `webui/src` (pair with `npm run dev` inside
`webui/` for hot reload, or `make webui-bundle` to regenerate the committed embedded bundle
after a change).

### Using it

- **Composer** — type a message, press **Send** (or Enter) to stream a response.
- **Stop** — replaces Send while a response is streaming; click it to cancel generation
  mid-stream (calls `POST /v1/chat/completions/cancel` under the hood).
- **Settings** — toggles a panel with every generation knob, applied to the next message you
  send. Defaults, ranges and which sections appear all come from the server (`GET /v1/config`),
  so starting the server with e.g. `--temperature 0.2 --top-k 40 --system-prompt "…"` changes
  what the UI starts from:
  - *Sampling*: temperature, top-p, top-k, min-p, max tokens (capped by the model context or
    `--max-tokens-limit`), best of N (generate N replies and keep the one the model finds most
    likely — N× slower, the reply appears once chosen).
  - *Repetition*: repetition / presence / frequency penalty and the penalty window.
  - *Output*: random or fixed seed (reproducible replies), JSON mode, reuse prompt cache
    (skips re-reading the history already in the KV cache — same output, faster turns; the line
    below it shows how many conversations the server keeps snapshots of, with **Clear**), stop
    sequences.
  - *Watermark*: watermark replies, key (blank = the server's `--watermark-key`), γ and δ.
  - *System prompt*: applied to every conversation (chat-template models).
  - *Tree search*: step-level MCTS (Phase 30). *Simulations* 0 = off; branching, max steps,
    tokens per step, exploration *c* and step temperature. Steps are scored by the server's `--prm`
    judge when one is loaded (named under the sliders), else by the model's own token probability.
    The reply arrives once the search has chosen a path.
  - *Chat template*: the model's Jinja template as the server uses it (source: `gguf` or `file`).
    Edit it and every request carries your copy as `chat_template`; *Restore model template*
    undoes it. Use it, or launch with `--chat-template-file`, for a GGUF that ships a broken
    template (davros already replaces the official BitNet b1.58 2B-4T file's with
    `docs/templates/bitnet-b1.58.jinja` at load). Read-only
    when the server runs `--no-request-template`.
  Your changes are remembered in this browser; the badge on **Settings** counts how many differ
  from the server defaults, and **Reset to server defaults** discards them.
  - *Server defaults* (Phase 40.3): which server values are not at their built-in default and
    where each comes from — the `davros config` file, a `DAVROS_*` environment variable or a command-line
    flag. **Save N as server defaults** writes the settings you changed here to the server's config
    file (the same file `davros config set` writes), and **Save title** sets the web UI title and
    wordmark. Saved values apply when the server restarts; a flag or environment variable given at
    startup still wins, and the message says so. The server can turn this off with
    `--no-config-write` (or `davros config set no-config-write true`).
- **New chat** — clears the conversation (the full history is otherwise sent with every turn,
  so the model remembers earlier messages).
- **Watermark** — paste text to check whether it carries this server's watermark (z-score
  against the threshold; uses `POST /v1/watermark/detect`).
- **Reply footer** — reply and prompt token counts, e.g. "7 reply tokens · 37 prompt tokens"
  (with how many prompt tokens came from the prompt cache) and why the reply ended (complete, hit
  max tokens, stopped). The prompt count covers everything the model read before replying: the
  whole conversation rendered through the chat template, which can add a system message and turn
  markers, so a short question still counts dozens of tokens.
- **Theme toggle** (top bar) — cycles dark → light → auto (follows OS preference).
- **Image upload** (paperclip icon, composer) — only rendered when the server reports vision
  is configured; attach an image, then send a message referencing it. Requires starting the
  server with both `--vision <path>` and `--proj <path>`.
- **Model info panel** — shows the loaded model file, layer count, width and context size, plus
  vision/MoE tags (from `GET /v1/config`'s `model` object, same data as `GET /v1/models`).
- **Branding** — the top-bar name comes from `--ui-title` (default `davros`). It is shown
  as the block wordmark from the terminal banner (`DAVROS` in `#` glyphs, accent green on a
  transparent background, no `>_` prefix) in the top bar and, large, on the empty chat screen. The
  server renders it from the title with the same font as the CLI (`GET /v1/config` →
  `ui.logo_ascii`); `--ui-logo text`, or a title with letters the font doesn't have, shows the
  plain name instead. Assets: `docs/design/brand/`.

### Enabling image upload

```bash
./davros --model models/<vision-model>.gguf \
    --vision models/<vision-tower>.gguf --proj models/<projector>.gguf \
    --server --port 8080
```

Without `--vision`/`--proj`, the attach control is hidden entirely (not just disabled) —
the web UI only ever offers controls the running server can actually serve.

## CLI / REPL

### Starting it

```bash
./davros --model models/smollm2.gguf
```

With no `--prompt`, this drops into the interactive REPL. In a terminal you'll see,
in order: the animated "DAVROS" ASCII banner (bottom-up reveal + a brief shimmer), the
hardware profile table, then the `> ` prompt.

### What's on screen while generating

- **Markdown/code rendering** — `**bold**`, `` `inline code` ``, and fenced code blocks are
  rendered with ANSI styling as tokens stream in (falls back to plain text if a construct never
  closes, e.g. `max-tokens` cuts a code fence short).
- **Live status line** — a bold-cyan spinner (10-frame braille cycle, advances once per token)
  followed by `[N tok, X.X tok/s]`, pinned to the terminal's last row so it never overwrites the
  response text above it.

### REPL commands

| Command | Effect |
|---|---|
| `/quit`, `/exit` | Exit the REPL |
| `/context` | Show KV-cache usage (tokens used / max) |
| `/think` | Toggle reasoning mode |
| `/agent <prompt>` | Run the agentic tool-use loop |
| `/memory list` | List stored RAG memories (needs `--memory-db`) |
| `/memory search <query>` | Search stored memories |
| `/memory save <text>` | Manually save a memory |
| `/help` | Print this list |

### Color and non-interactive use

`--color <auto|always|never>` controls ANSI output (default `auto`: on when stdout is a TTY and
`NO_COLOR` is unset). The banner and spinner are TTY-gated independently of color — piping
output (`... | less`, `... > out.txt`) or passing `--prompt` (one-shot/scripted mode) suppresses
the banner entirely and keeps the live-stats line off stderr's normal buffering path; only the
final `generate_with_callback` summary line remains, matching plain scripted output elsewhere in
the CLI.

## HTTP API reference (for scripting / integration)

| Route | Purpose |
|---|---|
| `POST /v1/chat/completions` | OpenAI-compatible chat completion (streaming via SSE, or full JSON) |
| `POST /v1/chat/completions/cancel` | Cancel the in-flight generation |
| `POST /v1/responses` | OpenAI Responses (`client.responses.create`), run as a chat completion: `input`, `instructions`, function `tools`, `tool_choice`, `max_output_tokens`, `text.format`, `previous_response_id`; streamed as `response.*` events |
| `GET /v1/responses/{id}` | A stored Responses reply, as it finished (also a streamed one); `404` for an unknown id or another API key's |
| `POST /v1/messages` | Anthropic Messages, run as a chat completion: `system`, `messages` with text, `tool_use` and `tool_result` blocks, `tools`, `tool_choice`, `max_tokens`, `stop_sequences`, `thinking` (`budget_tokens` is the reasoning budget, `disabled` a budget of 0); streamed as `message_start` .. `message_stop` events |
| `POST /v1/messages/count_tokens` | Anthropic token counting: the Messages body without `max_tokens`; answers `{"input_tokens": N}`, the prompt tokens `/v1/messages` reports for the same body (the model's template and tokenizer) |
| `POST /v1/embeddings` | OpenAI embeddings on an encoder or a decoder with a pooling type (see below) |
| `POST /api/chat`, `POST /api/generate`, `POST /api/embed`, `GET /api/tags`, `POST /api/show`, `GET /api/ps`, `GET /api/version` | Ollama's native API on the same request path (see "Ollama's API" below) |
| `POST /v1/systemone` | Decisions on a laya decision model: choices, scores and yes/no with probabilities (see below) |
| `POST /v1/systemone/batch` | The same questions over several states in one request (laya-serve's shape) |
| `POST /v1/rerank` | Scores documents against a query on a reranker; also `/rerank`, `/v1/reranking`, `/reranking` (see below) |
| `GET /v1/models` | Model metadata (file name, context length, layers, dims, vision/MoE flags) |
| `GET /v1/config` | Server generation defaults, valid ranges, feature flags, UI title; `config` = where each default comes from (`sources`: default/file/env/cli), the config file `path` and whether the UI may save (`writable`) |
| `POST /v1/config/defaults` | `{key, value}` or `{key, unset: true}` → save one default (a `/v1/config` defaults name, or `ui_title`) to the `davros config` file for the next start. Needs `Content-Type: application/json` from the server's own origin (or a CORS-allowed one); off with `--no-config-write` |
| `GET /v1/prompt_cache`, `POST /v1/prompt_cache/clear` | Prompt-cache snapshot stats / drop all snapshots |
| `POST /v1/watermark/detect` | `{text, key?, gamma?, z_threshold?}` → watermark z-score |
| `GET /health` | Liveness check (JSON) |
| `GET /metrics` | Prometheus text exposition (needs `--metrics`) |
| `GET /debug/procs`, `/debug/loops`, `/debug/trace`, `/debug/tail`, `/debug/dump` | The server's libxtc runtime (needs `--debug-endpoints`): every proc with its name, its label (a request proc's request id), run state, what it waits on, critical-section depth and mailbox counters; scheduler loops, scheduling classes, I/O backend, CPU topology; the causal message trace (each receive names the send that caused it, hybrid-logical-clock order); the scheduler event ring as a [dial9](https://github.com/dial9-rs/dial9) trace; an `xtc_dump` of loops and procs with each one's recent park sites |
| `GET /debug/trace?id=<request id>` | One generation request's path (needs `--trace-requests` or `--debug-endpoints`): its events in order with their times in microseconds (`request`, `admit`, `queued`, `started`, `pieces`, `done` or `rejected`, `end` with the HTTP status), the batched device steps that ran while one of its choices was in the engine (count, rows, the first 256), and its sends and receives in the causal message trace. 404 when the ring no longer holds it (`overwritten` counts records the ring dropped) |
| `GET /docs`, `GET /openapi.json` | Interactive API docs / OpenAPI 3.0 spec |
| `GET /`, `GET /assets/*` | The web UI (see `--web-ui` above) |

With `--otlp-endpoint http://<collector>:4318`, each generation request (`/v1/chat/completions`,
`/v1/completions`, `/v1/responses`, `/v1/messages`, and Ollama's `/api/chat`, `/api/generate` and
`/api/embed`) is sent to an OpenTelemetry collector as one
span (OTLP/HTTP JSON to `<url>/v1/traces`), kind SERVER, named `POST <path>`, with the HTTP status,
the request id (`gen_ai.response.id`), the prompt and completion tokens
(`gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`), and the time to first token and the
queue time (`davros.time_to_first_token_s`, `davros.queue_time_s`). A request with a W3C
`traceparent` header becomes a child of the caller's span. Spans leave in batches (at least once a
second, or at 64) from a thread of their own, which resolves the collector's name for each batch, so
it follows a collector that moves: a collector that is down, slow or slow to resolve loses spans
(`davros_otlp_spans_dropped_total` in `/metrics`), never time from requests. At shutdown the spans
of every request, the ones the drain lets finish included, are sent in one last flush of at most
2 s. Plain HTTP only; run the collector on the host or a trusted network.

The encoder routes (`/v1/embeddings`, `/v1/rerank` and its aliases, `/v1/systemone`,
`/v1/systemone/batch`) are spans too, with the status, the request id, the input tokens and the
queue time. With `--trace-requests` (or `--debug-endpoints`) as well, each span carries the path
the server recorded for it: span events `admit`, `queued` (with `davros.queue_position`),
`started`, `first_token`, `done` (or `rejected`) and `end`, at the times they happened, and the
attributes `davros.trace.token_messages`, `davros.trace.steps` and `davros.trace.step_rows` (the
batched device steps that ran while the request was in the engine). A request whose events the
recording ring has already overwritten gets `davros.trace.lost` instead.

`POST /v1/completions` takes a `prompt` (a string, an array of strings, an array of token ids,
or an array of token-id arrays; each is a prompt of its own, at most 64 choices with `n`) and
feeds it to the model as it is, without the chat template (token ids exactly as given, no BOS
added); it accepts the same sampling fields as chat requests and answers in the OpenAI
`text_completion` shape (streamed with `"stream": true`, usage on the last chunk, or with `stream_options:
{"include_usage": true}` in a chunk of its own with no choices, as for chat). `echo`
starts the text with the prompt; with `logprobs` the prompt's tokens get log-probabilities
too (the first `null`), and `"max_tokens": 0` returns the prompt alone (lm-eval-harness's
loglikelihood requests). Such a request runs alone, not batched. `suffix` gets `400`. This is the endpoint `vllm bench serve --backend openai` uses. `POST /tokenize` (`{"prompt",
"add_special_tokens", "return_token_strs"}` → `{"count", "max_model_len", "tokens",
"token_strs"}`) and `POST /detokenize` (`{"tokens"}` → `{"prompt"}`) use vLLM's shapes;
`add_special_tokens` (default true) adds BOS when the model's tokenizer does.

**Encoder models: embeddings, decisions and reranking.** An encoder GGUF (BERT, XLM-RoBERTa,
nomic-bert, ModernBERT) does not generate text: the chat and completion routes answer `501`. It serves one
or more of these, depending on what the file holds:

- `POST /v1/embeddings` on every encoder (and on a decoder whose GGUF has a pooling type, such
  as Qwen3-Embedding): `{"input": "text" | ["text", ...] | [ids] | [[ids], ...],
  "encoding_format": "float" | "base64", "dimensions": N}` returns L2-normalized vectors in
  OpenAI's shape. One request takes at most 2048 inputs and 65536 tokens in all (or the context,
  if longer); on an encoder, `--encoder-max-tokens` (below) also bounds it, all inputs
  together, so a large batch of short inputs may need it raised.
- `POST /v1/systemone` on a laya decision model (convaiinnovations/laya, or a fine-tune
  converted with llama.cpp's `convert_hf_to_gguf.py`: `tools/convert_laya.sh <checkpoint dir>
  <out prefix>` writes the F32, F16 and Q8_0 files and their sums; `/v1/models` lists
  `architecture.output_modalities` `["decisions"]`). It answers TypeSafe's System One request
  as llama.cpp's server does:

  ```json
  {"state": "Customer message: I was charged twice and nobody has replied.",
   "questions": {
     "route":   {"type": "choice", "instructions": "Which team should handle this?",
                 "criteria": {"billing": null, "shipping": null, "technical": null}},
     "angry":   {"type": "noul", "instructions": "Is the customer angry?"},
     "urgency": {"type": "score", "instructions": "How urgent is this?",
                 "criteria": ["can wait", "this week", "today", "right now"]}}}
  ```

  `state` and `instructions` may be text, an object or an array. A `choice` question has an
  object of options (a description or `null` each, at most 255), a `score` question an array of
  2 to 10 levels, a `noul` (yes/no) question optional `{"true": ..., "false": ...}`
  descriptions; at most 64 questions. Each answer gives `probabilities` per option and a
  `confidence`; `choice` adds the best option, `score` the expected level and the `legend`,
  `noul` the probability of yes. A repeated key counts once, the last one sent. Images
  (`files`, `images`) get `501`, as laya does not take them. A file from
  `tools/convert_laya.sh` also carries the checkpoint's `max_len` (1024 for typed-decisions):
  as laya does, each question's prompt is then cut to that many tokens, the state losing its
  end (an array state, a conversation, its beginning), and a question whose option markers do
  not all fit gets `400`. Such a file is answered as laya answers it in one more way: its
  fitted temperatures are confined to laya's [0.5, 5] (typed-decisions' 0.1006 for choices of
  11 or more options becomes 0.5, which the log names), so the probabilities equal laya-serve's.
  A file from llama.cpp's converter alone has no `max_len`, cuts no state and uses the fitted
  temperatures as they are, as llama.cpp does.
- `POST /v1/systemone/batch` asks several states the same questions, as laya-serve's route of
  that name does: `{"states": [state, ...], "questions": {...}}` (at most 64 states) returns
  `{"results": [...], "total_usage": {"input_tokens": n, "output_tokens": 0}}`, one result per
  state in order, each what `/v1/systemone` returns for that state. The states run as one job,
  so their questions share encoder passes; an error in one state's prompt names it
  (`states[3]: ...`). A state of more than 50,000 characters (laya-serve's `MAX_STATE_CHARS`; an
  object or array state counts as compact JSON), or one question of more than 50,000, gets
  `413`, and so do more than 64 states or 64 questions (laya-serve's limits and status). All
  the states' questions together count against `--encoder-max-tokens`, and a batch
  over it gets `400`: unlike laya-serve, which splits such a batch into several passes, davros
  refuses it, so send fewer states per request or raise the flag. For offline scoring, `davros batch <in.jsonl> <out.jsonl> --model
  <decision.gguf>` reads lines of `{"custom_id", "method": "POST", "url":
  "/v1/systemone/batch", "body": {...}}` and writes one JSON line per input with its
  `response.body`, in input order.
- `POST /v1/rerank` on a reranker (an encoder with a classifier head, such as
  gte-reranker-modernbert-base or bge-reranker-v2-m3): `{"query": "...", "documents": ["...", ...], "top_n": k}`
  returns `results` of `index` and `relevance_score`, highest first (Jina and Cohere's shape);
  `{"query": "...", "texts": [...], "return_text": true}` returns TEI's list of `index`,
  `score` and `text`. Scores are the head's raw output, as llama.cpp returns them; no
  `--reranking` flag is needed. A causal reranker (Qwen3-Reranker, converted with llama.cpp's
  `convert_hf_to_gguf.py`) runs too: each pair goes through the file's rerank template and the
  score is the probability of "yes" at its end, between 0 and 1 (Qwen3-Reranker-0.6B within
  1.1e-6 of transformers in float32). It runs on the CPU, one document after another, and does
  not generate text (chat requests get `501`). Each document costs a whole causal pass over
  its pair: on an i7-8850H a 1679-token pair took about twice llama.cpp's time, and a pair of
  several thousand tokens can run for minutes, so raise `--step-timeout` (the request stops
  with `503` past half of it) or lower `--encoder-max-tokens` for long documents.

The questions, pairs or inputs of one request run together as one job that holds the engine.
`--encoder-max-tokens` (default 8192, 0 = no limit; `/v1/config` `encoder_max_tokens`) caps
the tokens one `/v1/systemone`, `/v1/rerank` or (on an encoder) `/v1/embeddings` request may
run, all its questions, pairs or inputs together; a request over it gets `400` naming the flag.
A request that still runs past half of `--step-timeout` stops with `503`, and a client that
hangs up stops its request, also while its prompts are still being tokenized. On an i7-8850H, a 3-question laya Q8_0 request takes about 1.2 s
on 4 threads; on 6 threads a 255-option question takes about 8 s and a 7000-token rerank
document about 32 s. A long input costs more than its length suggests, because attention grows
with its square. On an i7-12800H's four P-cores (8 threads), a gcc build (the default) of laya
typed-decisions F32 or F16 answers one yes/no question for 16 states of 300 tokens in about 13 s
(1.2 states/s) and for 16 of 720 tokens in about 34 s (0.48 states/s) through
`/v1/systemone/batch`, as fast as laya 0.4.15 under PyTorch fp32 on the same cores; clang builds
ran at that speed before too. F16 answers with the same bits as F32 there, since laya ships F16
weights; Q8_0 is no faster on such batches and moves probabilities by up to 0.02.

XLM-RoBERTa models (bge-m3, bge-reranker-v2-m3, converted with llama.cpp's
`convert_hf_to_gguf.py`) carry a SentencePiece Unigram tokenizer, which davros runs as
llama.cpp does, with the same token ids. BERT and XLM-RoBERTa vectors and scores follow
transformers in float32 (within 3e-7 per embedding value and 1e-5 per rerank score on bge-m3,
bge-small-en-v1.5 and bge-reranker-v2-m3). llama.cpp's CPU GELU rounds its input to F16, which
puts its own values about 5e-4 per embedding value and up to 2.4e-2 per rerank score away
from both, with the same order.

With `--device vulkan`, `--device cuda` or `--device hip` (built, not yet run on an AMD GPU)
`--placement auto` (the default) decides where an encoder's layers run. It first checks that the
weights and the scratch of the largest pass a request makes (4096 rows, or the model's context if
longer) fit the GPU, then times the GPU against the CPU on a short pass and keeps the faster one;
the decision goes into the placement cache, so later starts skip the timing (`--placement-reprobe`
measures again). When the GPU fails the timed pass, the encoder runs on the CPU and nothing is
cached. `--placement single` or an explicit `--gpu-layers` keeps the encoder on the GPU. When it
runs there the server prints `encoder on the device` and `/v1/config` `device` names it, and the
limits above work the same way there. The embedding rows, the pooling and the heads' last
projections stay on the CPU. A Radeon RX Vega M reranks 64 short documents with
gte-reranker-modernbert-base Q8_0 in 0.58 s, against 4.4 s on its host's eight CPU threads, and one
2000-token document in 0.52 s, against 3.1 s. F32 weights stay in f32 on the GPU, where the sums
run in another order: embeddings land within 3e-7 per value of the CPU's and rerank scores within
3e-5 (bge-reranker-v2-m3 1.5e-5 from transformers on a UHD 630). Other weight types move further,
because then neither side computes what the F32 file does: the CPU quantizes the activations of
Q8_0 and K-quant weights to 8 bits, and the GPU rounds activations to f16 where it has matrix units
and on CUDA, whose cuBLAS runs every quantized encoder over an F16 copy of its layers (in device
memory about twice their Q8_0 size). With gte-reranker-modernbert-base on a Tesla T4 and its host's
CPU, 64 documents scored against the F32 file on the CPU: F16 moved scores by about 1e-3 (at most
4e-3) on either side, and Q8_0 by up to 7e-2 on the GPU and 9e-2 on the CPU (mean 0.011 and 0.019).
Between the GPU and the CPU a Q8_0 reranker's scores then differ by up to 5e-2, so close documents
can change order, and on CUDA an F16 or Q8_0 document's score also moves in the third decimal place
with its place in the batch. On an integrated GPU without matrix units, such as a UHD 630, a Q8_0
encoder ran about 1.6 times slower than the host's six CPU threads and an F32 one 2.8 times faster
(64 documents, gte-reranker-modernbert-base, on a busy host); `--placement auto` makes that choice
at startup.

Against llama.cpp the ModernBERT answers agree to about 2e-6 in probability when llama.cpp runs with
`-fa off`. Stock `llama-server` uses flash attention on the CPU, which rounds keys and values to
F16: its own probabilities then move in the third decimal place and its rerank scores in the
fourth, with the same choices and order. A quantized decision model moves the probabilities
more than its choices: on laya typed-decisions, Q8_0 shifts log-probabilities by about 0.3
from the F32 file and Q4_K_M by about 3, in davros and llama.cpp alike, with no choice changed
on the 13 test requests; use the F16 or F32 file when the confidence numbers matter.

Chat completion requests accept, besides `messages`/`stream`/`max_tokens`/`temperature`/`top_p`:
`top_k`, `min_p`, `repetition_penalty`, `presence_penalty`, `frequency_penalty`,
`penalty_last_n`, `seed`, `stop` (string or array), `response_format: {"type":"json_object"}` (the reply is then one JSON object or array: it starts with `{` or `[` and ends at the matching bracket)
`watermark: {"enabled", "key", "gamma", "delta"}`, `cache_prompt` (default from
`--prompt-cache`, on) and `best_of` (default `--best-of`, capped by `--best-of-max`; the response
then includes a `best_of` object with each candidate's score), `stream_options:
{"include_usage": true}`, `priority` (lower starts first when requests wait; default 0; a waiting request never ages, so a steady stream of lower values starves higher ones, and any client may send any value, with or without `--api-key`),
`cache_salt` (only requests with the same salt reuse each other's cached prompt) and
`steering: {"vector", "scale", "mode", "layers"}` (one of the server's `--control-vector` files
by name; `"mode": "project"` removes the component along the direction instead of adding it;
`"vector": null` turns the server's default steering off; `scale` is a finite number in
[-1000, 1000]). Replies carry llama.cpp's `timings`
beside `usage`. A request without `seed` (and a server without `--seed`) samples
with a seed of its own, reported in the `X-Davros-Seed` response header; send it back as
`seed` to repeat the output. Omitted fields use the server defaults (the CLI flags); unknown
fields are ignored. Fields davros does not support get `400` with `error.param` naming
the field rather than being ignored, e.g., a `response_format` type other than `text`,
`json_object` and `json_schema`, or a JSON schema keyword outside the supported set.
Tools reach the model only through its chat template: a GGUF whose template never reads `tools`
(bartowski's Mistral-7B-Instruct-v0.3 has the template from before tool calls) shows the model
none, `/v1/config` lists `features.tools` false, and the server log says so. Run it with
`--chat-template-file` and a template that renders them (e.g., llama.cpp's
`models/templates/mistralai-Mistral-Nemo-Instruct-2407.jinja`).
vLLM's structured outputs work too: `"structured_outputs": {"regex": ...}`, `{"choice":
[...]}`, `{"grammar": "<GBNF>"}` or `{"json": <schema>}`, and the older top-level
`guided_regex`, `guided_choice`, `guided_grammar` and `guided_json`. A regex is matched against
the whole reply, as vLLM matches it; lookaround, backreferences, lazy quantifiers, word
boundaries, anchors inside the pattern and Unicode properties are answered `400` naming the
feature. One request carries one constraint: two (say `guided_regex` and `response_format`
`json_object`) are a `400`.
`response_format: {"type": "json_schema", ...}` and `tools` with `tool_choice` `required` or
a named function constrain the reply with a grammar (see `CHANGELOG.md` for the schema
subset). Under `tool_choice` `auto` the grammar applies only to a call: from the moment the
reply writes its format's opening marker (`<tool_call>` for Qwen and Hermes, `[TOOL_CALLS]`,
harmony's ` to=functions.` in a header, a reply that starts with `{"name"` for Llama 3) until
the call closes; the text around it is sampled as without tools. A tool schema the grammar
cannot take leaves `auto` unconstrained, unless the tool sets `strict: true` (then `400`).
The grammar's token mask runs on the device thread, between the batch's forward
passes, so a request with long bounded strings (e.g., `maxLength: 1000`, where every position
in the string is a new grammar state) slows every request in its batch: with Llama-3.2-1B and
`--parallel 4` on EC2 c7i.8xlarge, a plain request next to three requests with a schema of 64
such strings decoded 20.8 tokens/s, against 31.2 next to three plain ones; the positions inside a
bounded string now share one mask, computed on the blocking pool while the step runs, so a mask
there costs 0.2 ms instead of 16 ms (Llama-3.2-1B's vocabulary). Each running request with a
grammar may hold up to about 60 MB of grammar state (`include/sampling/gbnf.h`);
`--grammar-memory-mb` (default 1024, 0 = no limit) bounds all of them together, and a request
whose grammar would pass it gets `429` (`type: rate_limit_error`, `retryable: true`; in a stream,
an error event and `[DONE]`). `GET /v1/config` reports the limit and the bytes in use under
`features`.
A reply that opens with a `<think>...</think>` block (Qwen3, DeepSeek-R1 distills, Nemotron)
returns the block's text in `choices[].message.reasoning_content` (streamed as
`delta.reasoning_content`) and the rest in `content`, without the tags; a prompt that ends inside
an open block (DeepSeek-R1's template writes `<think>` for the model) starts the reply there.
GPT-OSS replies in harmony channels: its analysis messages are the `reasoning_content`, its final
message the `content`, and with `none` the analysis messages stay in the content as written.
`--reasoning-format none` (or `"reasoning_format": "none"` in the request) leaves the block in
the content as the model wrote it; `deepseek` is the default. `chat_template_kwargs` passes
variables to the chat template, e.g. `{"enable_thinking": false}` for a Qwen3 reply without
thinking. `--reasoning-budget N` (or `"reasoning_budget_tokens": N`, also spelled
`thinking_budget_tokens`) ends the thinking after N tokens by writing `</think>` for the model,
which then answers; -1 (the default) sets no limit, 0 closes the block at once. Before a required
or named tool call the forced `</think>` goes into the call's grammar and the call follows.
`/v1/completions` returns the text as it is.
`"logprobs": true` with `"top_logprobs": N` (0..20) returns each generated token's log-probability and its N most likely alternatives in
`choices[].logprobs.content` (on `/v1/completions`: `"logprobs": N` and the legacy `tokens`,
`token_logprobs`, `top_logprobs`, `text_offset` lists); the values come from the model's raw
output, before `logit_bias`, penalties and temperature (vLLM's default, `raw_logprobs`).
`logit_bias` (`{"<token id>": bias}`, bias clamped to -100..100, at most 300 entries) is added
to the logits before penalties and sampling; `stop_token_ids` (at most 128) end the reply like
the end-of-sequence token: the stop token's text is not in the reply (vLLM's default,
`include_stop_str_in_output` false), and it is not counted in `completion_tokens` and has no
`logprobs` entry (vLLM counts it and gives it one); `min_tokens` holds back end-of-sequence tokens,
`stop_token_ids` and `stop` strings until that many tokens are generated. Token ids outside
the vocabulary get `400`. `n` (1..`--max-n`, default 8) returns that many choices, each sampled
with seed `seed + index` (the `X-Davros-Seed` header gives the base seed); with `--parallel` they
run in the batch together, else one after another; `usage.completion_tokens` sums them.
Responses carry `usage` token counts and `finish_reason`
(`stop` | `length` | `cancelled`); the final streaming chunk includes `usage` too.

`/v1/responses` and `/v1/messages` translate the request into a chat completion and the reply
back into their own shapes; the sampling fields of either API that davros has (`temperature`,
`top_p`, `top_k`, `seed`) and davros's own (`chat_template_kwargs`, `reasoning_format`,
`reasoning_budget_tokens`, `min_p`, penalties) apply. A thinking model's `<think>` block becomes a
`reasoning` output item (`response.reasoning_text.delta` events) or a `thinking` content block.
A Responses reply is stored unless the request sends `"store": false`: the server keeps the last
256 conversations (at most 64 MB, oldest dropped first) in memory, so `previous_response_id`
continues one of them and `GET /v1/responses/{id}` returns it; an id it no longer holds gets
`404` naming the field. Built-in tools (web search, file search) and `n` are refused with `400`.

When a reply calls tools, the server keeps the text the model sampled for that turn (the last
1024 turns, 16 MB) under its call ids. A later request whose history carries that assistant turn
back unchanged (the same ids, names, arguments and content, on any of the three APIs) gets the
turn rendered as the sampled text instead of the template's re-rendering of the JSON, so its
prompt continues the cached KV of the earlier turn. A turn is replayed only for the API key that
made it.

### Ollama's API

Tools and editors that speak only Ollama's API (its Python and JavaScript clients, Open WebUI's
Ollama connection, editor plugins) connect to davros at its own address: the routes of Ollama's
[docs/api.md](https://github.com/ollama/ollama/blob/v0.40.21/docs/api.md) that serve a model run
beside the OpenAI ones. `/api/chat` and `/api/generate` translate the request into a chat
completion, so sampling, grammars, tool parsing, logging and metrics are those of
`/v1/chat/completions`; at temperature 0 both routes give the same text.

- **Streaming**: on by default, as Ollama does, as NDJSON (`application/x-ndjson`): one JSON
  object a line with `message.content` (chat) or `response` (generate), and a last line with
  `"done": true`, `done_reason` (`stop` or `length`), `prompt_eval_count` (the whole prompt),
  `prompt_eval_cached_count`, `eval_count`, and `total_duration`, `prompt_eval_duration` and
  `eval_duration` in nanoseconds (`load_duration` is 0: the model is loaded at the start).
  `"stream": false` gives one JSON object. A failure after the stream began is a line
  `{"error": "..."}`; errors before it are `{"error": "..."}` with the HTTP status.
- **Options** that map: `num_predict` (as `max_tokens`; negative means up to the context; absent,
  the server's `--max-tokens`, not Ollama's unbounded default), `temperature`, `top_k`,
  `top_p`, `min_p`, `seed`, `stop`, `repeat_penalty`, `presence_penalty`, `frequency_penalty`
  and `repeat_last_n`. Accepted and ignored, because the server sets them at its start
  (`--ctx-size`, `--threads`, `--device`, ...): `num_ctx`, `num_batch`, `num_gpu`, `main_gpu`,
  `use_mmap`, `use_mlock`, `num_thread`, `numa`, `num_keep`, `low_vram`, `vocab_only`,
  `draft_num_predict` and `penalize_newline`; any other name is logged and ignored, as Ollama
  does. Refused with `400`: `typical_p` other than 1.
- **format**: `"json"` is JSON mode, a JSON schema constrains the reply to it.
- **tools** (chat): the reply's `message.tool_calls` carry `function.name` and
  `function.arguments` as an object, parsed with the model's own tool format; a tool result
  (`role: tool`) names its call by `tool_call_id` or `tool_name`.
- **think**: `false` keeps a thinking model from thinking (`enable_thinking` false and a
  reasoning budget of 0); `true`, `"low"`, `"medium"`, `"high"` or `"max"` return the thinking
  in `message.thinking` (generate: `thinking`), and a level goes to the template as
  `reasoning_effort`.
- **keep_alive** is accepted and not acted on: `--keep-alive` governs when run-time models
  unload. An empty prompt (generate) or no messages (chat) loads the model and answers
  `done_reason: "load"`.
- **Refused** with `400`: `images` (send them as `image_url` parts to `/v1/chat/completions`
  with `--vision`), and on `/api/generate` `suffix`, `template` and `context`, and `logprobs`.
  `raw: true` runs the prompt without the chat template.
- **Models**: `GET /api/tags` lists what a request may name: the `--model` (by its file name),
  each `--serve-model` model, and with `--models-dir` the loaded models and every `<name>.gguf`
  and Hugging Face directory there, which a request loads by naming it. `model:latest` is
  `model`. `POST /api/show` gives a model's details (family, parameter size, quantization),
  its GGUF metadata as `model_info` (arrays only with `verbose`), its chat template and
  capabilities (`completion`, `tools`, `thinking`, `embedding`); a `--models-dir` file not yet
  loaded shows only its file. `GET /api/ps` lists the loaded models. A model's `digest` hashes
  its path, size and modification time, not its bytes.
- `POST /api/embed` runs as `/v1/embeddings` (`input` a string or a list of strings,
  `dimensions`) and answers `embeddings`; image and audio inputs are refused. `GET /api/version`
  reports the Ollama release whose API davros follows (`0.40.21`) and davros's own version.
- Not served (`404`): pull, push, create, copy, delete, the blob routes and the older
  `/api/embeddings`; a davros server does not manage model files.

CORS (`--cors`, `--cors-origin <origin>`, repeatable or `*`) and API-key auth (`--api-key
<key>`, checked via `Authorization: Bearer <key>`) are both **off by default** — enable them
explicitly for anything beyond loopback experimentation. By default one chat completion runs at
a time; `--parallel N` lets up to N run together, batched into one forward pass per token
(`--max-batched-tokens`, also spelled `--parallel-batch`, sets how many tokens that pass may carry,
default 128, 256 with `--device openvino` (its prompt chunk), or 512 when `--device` names a GPU (256 keeps a streaming reply's gaps between tokens shorter while prompts arrive): every replying request's next token first, then chunks of waiting prompts, so a long
prompt never makes one pass larger; `--max-seqs N` caps the requests one pass serves, oldest
first; `--prefill-budget N` caps a pass that carries a replying request's token at N tokens,
default 64 on the CPU and none when `--device` names a GPU, so a long prompt arriving beside
replies is read in smaller pieces and their gaps between tokens stay short, at the price of
a slower first token for that prompt; a pass of prompts only still takes
`--max-batched-tokens`). `--engines N` runs N such schedulers side by side, each with its own pool of
`--engine-threads` threads, prompt cache and 1/N of the KV budget, restarted on its own; a
conversation stays on one engine while it has a free slot, and goes to the least loaded one
otherwise. Each engine's device thread and pool threads run on physical cores of their own,
one NUMA node's while a node has enough (a host with fewer physical cores than engines times
threads runs them unpinned, and says so at start). The engines share one copy of the weights,
so on one socket a single engine with all the threads is faster. On two sockets one engine per
node served 1.2-2.1 times the tokens at 16-32 requests (the most on the smaller model), but 17%
less at 4 requests on a 7B model
([engines-numa-2026-12-07](reports/engines-numa-2026-12-07.md)). The supervisor's restart
budget (5 a minute) covers every engine together. The requests share one pool of 16-token KV blocks sized by `--kv-ram-fraction`; a prompt
reuses the blocks it shares with any earlier request, and when the pool runs out the most recently
started request is paused and recomputed later (`davros_preemptions_total` in `/metrics`).
`davros_kv_admission_waits_total` counts the requests that reached the head of the queue and
could not start because the pool had no room for them (each once; they start when a running
request ends), and `davros_parallel_kv_tokens_peak` is the most KV positions the slots have
held at once since the server started, beside `davros_parallel_kv_tokens`, what they hold now.
With fixed tables (tensor parallel; a model with a recurrent state on a device) every slot's
whole context is held from start-up, so `davros_parallel_kv_tokens` and `/load`'s
`kv_used_tokens` are the slots times the context and do not move.
`--admission reserve` starts a request only once the pool also holds its `max_tokens` beside
what the running requests may still grow to, so none is ever paused, at the cost of starting
fewer at once (the default, `estimate`, starts one once its prompt fits). `--device` parts
page too: each holds the KV of the same 16-token blocks over its layers, as many as its memory
leaves after the weights (`[GPU] KV in blocks: N blocks of 16 positions` at start). Mamba and
Nemotron-H models, and `--device` parts in data mode (`--placement data`), with
`--kv-disk-dir` or `--tensor-parallel`, keep a whole context per request
and always reserve; `--admission estimate` is refused for them. `--placement auto` with a
model the GPU holds whole and `--parallel` above 1 keeps whole contexts too (it may still pick
data mode once the GPU part exists). When a device's memory holds fewer positions a
request than the host's context, the server starts with the shorter context and warns on stderr
(a longer prompt is then refused); with `--ctx-size` given it refuses to start instead. Qwen3.5 pages its full-attention layers but reuses
no cached blocks (its recurrent state cannot be rewound), and a preempted Qwen3.5 request is
recomputed from its first token. `/v1/config` reports the mode under
`features.parallel.admission`.
A model with sliding-window layers (Gemma, GPT-OSS) whole on one GPU can keep those layers' KV
for each request's window only, which holds more positions; requests then reuse no cached
blocks. `--sliding-kv reuse` (the default) does that only for a context that does not start
with every layer at the context, `--sliding-kv capacity` wherever it holds more positions;
the start line says when it is in force, and `features.parallel.sliding_kv` is `capacity`
then, `reuse` otherwise (null for other models and for the CPU).
Blocks no request holds stay cached up to `--prompt-cache-mb`, and the least recently used go
first; with `--prompt-cache-admit second` a block no second request has read yet goes before any
that one has, so a system prompt many requests share outlasts a stream of one-off prompts.
With `--kv-disk-dir` the disk store is the tier below this cache: the conversation the cache
will drop next is copied to disk a piece each step, about 20 ms of copying a step, before its
blocks are needed, so it keeps its reply and a later turn (or a restarted server) loads it
instead of reading the whole prompt again. What survives a restart is each prompt's
checkpoint written as it ran, each conversation the cache dropped, and what the cache still
holds at shutdown; `--prompt-cache-mb` bounds the memory tier and `--kv-disk-mb` the disk
one. A copy starts only while the checkpoints waiting for the disk, its own included, stay
under half of the 1 GiB the store lets wait, so the requests' own checkpoints keep the other
half. The copies pay when a conversation comes back after the cache dropped
it: a chat with more open conversations than the cache holds, or a restart, where the next
turn loads the prompt and the reply instead of computing the reply's positions again. On an
AWS c7i.4xlarge serving SmolLM2-1.7B, 8 conversations taking turns on 4 clients started their
later turns at a median 670 ms instead of 859 without the copies (99th percentile 1289 instead
of 2464 ms); letting the copies start beside waiting checkpoints, rather than only onto an idle
disk, ran about half again as many, and the later turns started sooner in each of 4 rounds
(medians 954 against 775 ms, 99th percentile 2551 against 1489 ms). A copy the cache
overruns (a request loading another conversation back from disk takes its blocks) is
finished at that moment when its rest takes under 50 ms, so it is written rather than lost:
there 13.5 copies a run were written instead of 8.5, and the later turns started at a median
681 ms instead of 777 (99th percentile 1051 against 1286 ms).
With 16 clients and 48 conversations (`--kv-disk-mb 16384`) the copies run about
half again as often, but most of the cache's evictions still come too fast for one, and
the later turns start within the noise of no copies at all; with the default `--kv-disk-mb`
the store holds only about half of the 48, so it drops files before their conversations
return. When every prompt is new the copies save nothing, and cost nothing measurable either.
The store keeps the buffers of written checkpoints for the next ones, up to 1 GiB; once the
disk has had nothing to write for 5 s it frees them (a burst of 4 clients left 0.4-0.8 GB
held before). A conversation the cache drops before its copy finished is
counted in `demote_missed` (`/v1/prompt_cache`, and `davros_kv_disk_demote_missed_total` in
`/metrics`); its prompt's own checkpoint may still be on disk. A checkpoint the store could
not write counts in `write_drops`, and in `/metrics` by cause
(`davros_kv_disk_write_drops_total`): `cap` (1 GiB of checkpoints already waiting for the
disk), `write` (the write failed, or the file does not fit `--kv-disk-mb`), `writer` (no
checkpoint writer took it; the log says so once), `server` (the store's server was gone) and
`busy` (the store's server had no room in its mailbox).
`/metrics` also counts the copies (`davros_kv_disk_demotes_total`), those
stopped because a request took the conversation back mid-copy
(`davros_kv_disk_demote_abandoned_total`), those written and then taken back from memory
anyway (`davros_kv_disk_demote_wasted_total`), and those not begun because the waiting
checkpoints already held the copies' half (`davros_kv_disk_demote_refused_total`, once a
conversation).
When the host stalls on memory (Linux PSI: 150 ms of stall in 2 s) the server drops its prompt
snapshots once the device is idle (`davros_prompt_cache_pressure_drops_total` in `/metrics`).
With a GPU `--device` (`--spec auto`, the default) or `--spec ngram`, each request also drafts
a few tokens from its own text and keeps those the model would have chosen: same text, faster
when the reply repeats the prompt (code edits, quoting). `--draft-model PATH` drafts with a
small model instead, on the CPU's threads (also beside a GPU `--device`; beside a CPU part of a
`--gpu-layers` split or `--placement data` only with `--draft-threads N`, a pool of its own);
`--spec-tokens N` caps the drafts per step (at most 8), and a
request's `"speculative": false` turns it off. Qwen3.5/3.6 and Qwen4 models take drafts too
(their linear-attention state steps back over the drafts the model rejects); Mamba, Nemotron-H
and RWKV-7 run without them. For Qwen4, `--draft-model` also takes the model's MTP block, the
`mtp-*.gguf` file ggml-org ships beside the model: the block drafts from the model's own last
hidden state, and `/v1/config` reports `"spec": "mtp"`.
`--draft-model` also takes a DFlash draft (a `dflash` GGUF, converted by llama.cpp's
`convert_hf_to_gguf.py <draft> --target-model-dir <model>`, e.g. z-lab's Qwen3-4B-DFlash-b16 for
Qwen3-4B): it reads the model's hidden states at a few of its layers and drafts a block of tokens
in one pass (`/v1/config` reports `"spec": "dflash"`). Both kinds draft on the CPU's threads,
also beside a model held whole by one GPU, which hands them the hidden states; with
`--device cuda` a DFlash draft runs on the GPU itself, beside the model (the load line says so,
and `spec_note` says why when it stays on the CPU). Beside a GPU only a request that sends
`"speculative": true` drafts, and `/v1/config` reports `"spec": "off"` with that note in
`spec_note`. Over a layer split or the MoE
split speculative decoding is off with the reason in `spec_note`. A
request whose prompt the prompt store restored drafts nothing with a DFlash draft; DFlash 2 and
DSpark drafts are refused.
Settings → Server defaults shows how many requests the server answers at once (and why fewer, for
models that cannot batch) and saves these values for the next start. Requests that need the whole engine (an image,
`best_of`, tree search) wait for the others and run alone. When every slot is busy a request gets
`429 Too Many Requests`; start the server with `--queue-size N` (and optionally
`--queue-timeout S`) to let up to N requests wait their turn instead (the web UI shows the queue
position). `--max-queued-tokens N` bounds the time to first token instead: while the requests an
engine has not run the prompts of yet hold N prompt tokens or more, a new one gets `503` with a
`Retry-After` (the backlog over the prompt rate the engine measured, 1-60 s) and can go to another
server; N is about the wanted wait in seconds times the prompt tokens per second. A text prompt
counts 4 bytes a token. `davros_queued_prompt_tokens` in `/metrics` is the backlog. A request
whose client disconnects, streaming or not, leaves the queue or stops generating. `/metrics` reports `davros_generation_slots`, `_slots_busy`, `queue_waiting`,
`parallel_kv_tokens` and `connections`, and the serving histograms vLLM uses (same meanings
and buckets): time to first token, inter-token latency, end-to-end latency, queue time, time
per output token, prompt and generated tokens per request, batched step time and tokens per
step; plus prefix-cache queries/hits (tokens), admission rejections by code, engine restarts,
engine mailbox depth and loop stalls; the most connections open at once
(`davros_connections_peak`) and accepts deferred at the cap (`davros_connections_deferred_total`),
both from libxtc's socket accountant. Each connection is served on its own; up to
`--max-connections` (default 256) are open at once and more wait until one closes. A connection
whose client sends nothing, or reads nothing of a reply, for `--client-timeout` seconds (default
30) is closed. After a reply, an HTTP/1.1 connection stays open for the
client's next request (keep-alive) for `--timeout-keep-alive` seconds (default 5; 0 closes after
every reply), up to `--keep-alive-requests` requests (default 100); pipelined requests are
answered in order, and a request that says `Connection: close` is answered and closed. A streamed
reply on such a connection is sent with `Transfer-Encoding: chunked`. When `--max-connections` are open, a connection that
is only waiting for its next request is closed to make room for a new client. With `--tls-cert cert.pem --tls-key key.pem` the server answers HTTPS
(TLS 1.2+) on the same port instead of HTTP; the handshake has the same `--client-timeout`, and
a plain-HTTP client on that port is closed without an answer. `--tls-session-tickets 3600` lets a
client that reconnects within the hour resume its TLS session (a TLS 1.3 ticket, or the TLS 1.2
session cache) instead of a full handshake; it is off by default. The ticket key is the process's
own and changes every 3600 s (the same number): new tickets use the new key, and the one before
is kept for decryption one period more, so every ticket resumes for its full life and a key
learned from the process opens at most two periods' sessions. A restart ends every session.
Built against LibreSSL or BoringSSL, which keep their own key, davros says at start that the key
is not rotated. The server listens on 127.0.0.1
by default. `--host ADDR` binds another address: an IPv4 or IPv6 address (`::1`, `[::]`,
`0.0.0.0`, a LAN address) or a name. An address other machines can reach needs `--api-key`:
without one the server refuses to start, because every route but `/health`, `/ready` and `/load`
would be open to the network. The test is on the address the host resolves to (`0127.0.0.1` is octal for 87.0.0.1, so it needs the key too), and a `host` in the config file counts the same. Off loopback, run it with `--tls-cert` as well, or the key and every
request cross the network in clear text (the server warns). The key must be an unencrypted PEM file (there is no passphrase prompt);
keep it mode 0600. The certificate and key are read once at start: restart the server to
rotate them. A build without OpenSSL refuses `--tls-cert` (see
[INSTALL.md](INSTALL.md#build-from-source)). On SIGINT/SIGTERM the server stops generating: running requests end with
`finish_reason: cancelled` and the text so far, and queued ones get `503`.

**KV block events (`--kv-events`).** A router in front of several servers can send each
request to the one whose cache holds its prefix. `GET /v1/kv_events` is a server-sent event
stream of the blocks the paged KV cache stores and drops, in vLLM's `KVEventBatch` shape as JSON:
each event is `id: <seq>` and `data: {"seq", "ts", "data_parallel_rank": <engine>, "events":
[...]}` with `BlockStored` (`block_hashes`, `parent_block_hash`, `token_ids`, `block_size`,
`lora_id`, `medium`, `session_id`), `BlockRemoved` and `AllBlocksCleared` events. A block's hash
chains through its parent and covers its tokens, the LoRA adapter, `cache_salt` and steering.
`GET /v1/kv_blocks` returns every block each engine holds and the sequence it is current to: read
it, then `GET /v1/kv_events?since=<seq>` (or reconnect with `Last-Event-ID`) to miss nothing. The
server keeps the last 4096 batches, and no more than 16 MiB of them; a client further behind gets
an `event: gap` first, as does
one that resumes with a sequence this process never issued (sequences start at the server's start
time in microseconds, so an id from before a restart is one of them). `since` must be a whole
number (400 otherwise). A
batch with `"lost": true` means the server dropped events, so the client should read
`/v1/kv_blocks` again (the server rebuilds that list from the cache itself before it sends the
batch). A request's `session_id` (or `X-Session-ID` header) is named on the blocks it
stores and keeps its session on one engine with `--engines N`. Without the paged cache
(`--parallel 1`, a model or device that serves without it) the stream describes what the server
keeps instead: each request slot's KV and each prompt snapshot, as full blocks of 16 tokens
hashed the same way, so a block two of them hold is stored once and removed when the last one
lets it go; such events carry no `session_id`. `medium` is `"GPU"` for an engine whose KV is held
by GPU parts (`--device`), `"CPU"` otherwise. With `--kv-disk-dir` the disk checkpoints are a
tier of their own, `medium` `"STORAGE"` (as vLLM's offloaded blocks), in batches of
`data_parallel_rank` 0 and in the snapshot's `"storage"` list: each checkpoint of this model as
its chained full blocks, the same hashes as the same prompt in memory, stored when it is written
or found at startup and removed when it is replaced or evicted. A checkpoint another server wrote
under a LoRA adapter or a `cache_salt` is left out (its hashes depend on what this server does
not know). Behind `--api-key` like the other routes. At most 8 streams run at once (a router needs one or two); the
next gets `503`. Hashes and `lora_id` are unsigned 64-bit integers: decode them as such (not as
JavaScript numbers or doubles, which round them above 2^53 so a `BlockRemoved` no longer matches its
`BlockStored`). `token_ids` decode to the prompt text, and the stream is open to every holder of the
API key, `cache_salt` requests included: give `--kv-events` only to a server whose clients may see
each other's prompts, or keep the router the only key holder. Models served with `--serve-model` or
`--models-dir` publish no events; only `--model`'s engines do.

A model served beside `--model` runs on the CPU unless its load names a device:
`--serve-model name=path,device=vulkan:1` (with `,ngl=N` and `,placement=M` as `--gpu-layers` and
`--placement`), or `POST /v1/models/load {"name", "path", "device": "vulkan:1"}` (and `"ngl"`,
`"placement"`). A `--models-dir` model loaded by name stays on the CPU. Each model's parts are sized
to what the device has free after `--model`'s and the earlier models', and run on device threads of
their own, so models on two GPUs step at the same time. Unloading a model, or `--models-memory-mb`
evicting it, frees its device memory. A device the host lacks, or one without room, answers `422`
with the reason. `GET /v1/models` shows each model's `device`, `placement` and `parts`. On a device a
served model takes no LoRA adapters or `--control-vector` steering.

A served model's context follows `--model`'s rule: `--ctx-size` when given, else what
`--kv-ram-fraction` of the free RAM holds once `--model` and the models loaded before it have their
KV, never more than its trained length. `,ctx_size=N` on `--serve-model` or `"ctx_size": N` on
`POST /v1/models/load` asks for its own. With `--models-memory-mb` its KV counts toward the budget:
a load that does not fit is cut to what does (the log says so), and one without room for 512 tokens
answers `409`. The load answer and `GET /v1/models` give `context_length` and
`trained_context_length`. On a device the placement sizes the context to the device, as for
`--model`.

With `--device`, the server prints one `[kernels]` line a part at start, and `GET /v1/config` gives
the same as `features.device.kernels` (the GPU part's) and `features.device.parts[i].kernels` (each
part of a `--device` list): an object of `key: value` strings, so a run's evidence records which
kernels ran. A switch reads `on` or `off:<why>`: `device` (the GPU or its driver lacks it), `build`
(the module holds no code for this GPU), `weights` (no weight of the part reaches it), `shape` (the
model's head width or layers), or the environment variable that turned it off
(`DAVROS_VK_NO_COOPMAT`, `DAVROS_CU_KQ`, ...). Vulkan names `coopmat` (f16 cooperative matrices),
`int8_coopmat` and `idot` (integer dot products); CUDA and HIP name `cublaslt` (`on`, or `partial`
when some weight shapes have no fixed cuBLASLt algorithm), `int8_mma` (the int8 tensor-core GEMV
of Q8_0 weights), `kq_gemm` (the tensor-core GEMM over K-quant blocks) and `mma_attention`. Both
name `prompt_<type>` for each weight type the part holds (`prompt_q4_k`, `prompt_q6_k`, ...): the
kernel a full prompt step runs it on, for example `kq_cm_q4k` (int8 cooperative matrices) or
`cublas`; and, for a part that runs routed experts, `experts_prompt` and `experts_decode`
(`experts_cached: hx` when the MoE split's expert cache is on). A module built before this field
reports `"unknown"`.

`--isolate-engine` (with `--server`; Linux, macOS and the BSDs) runs the whole engine in a child
process, the engine process: the model and its devices, the batch core, sampling, the KV and
prefix caches, the prompt and disk KV stores, adapters and served models. The server keeps HTTP
and the connections. A driver crash in a step (an abort, a segmentation fault), a step past
`--step-timeout`, or a GPU the driver loses ends the engine process, not the server. The
requests that were generating get the same retryable `503` (`engine_restarted`) as after a
scheduler restart; queued requests keep their place and run on the next engine process (one
that was queued in it at two deaths in a row gets a `503` saying so). The server starts a new
engine process, which loads the model again (and the served models and adapters loaded at run
time) before it takes a request, and opens the GPU afresh. The engine process is restarted up to
five times a minute; a sixth failure in a minute makes the server exit with code 70.
`/health` answers once the engine process has loaded the model; `/ready` is `503` from an engine
process's crash until the next one has loaded the model (the server sees the crashed one's channel
end before the kernel writes its core dump, which can take a minute or more), and while it has
sent the server nothing for 10 s (it sends at least once a second, so it is stopped or hung).
On Linux the server ends an engine process that stays in either state for 10 s more without
ending (one that is stopped, or one that crashed inside the allocator and waits in its crash
handler for the allocator's lock, which happens when glibc runs with a single arena,
`GLIBC_TUNABLES=glibc.malloc.arena_max=1`), unless its core dump is still being written, and
starts the next one: 11 s after such a crash, 23 s after a stop. On the other systems it stays
`503` until someone kills the engine process.
Every placement runs under it as without it (single, data, layers, auto, the MoE split,
`--tensor-parallel`, `--expert-stream`), and CPU models too. With `--engines N` the N engines run
in the one engine process: an engine's own fault restarts that engine, and a crash of the process
restarts all of them together, within the one restart budget. On a floki RTX 3070 Ti it serves at
the in-process server's tokens a second (within 1-3% at 1, 4 and 16 requests, the MoE split
included). The server itself reads only each model's header (its tokenizer, template and
settings, and an encoder's or a reranker's heads), not its weights, and takes each model's
context from the engine process, so its request limits are the engine's.
`GET /v1/config` is the engine process's, with `isolate_engine`: `on`, `restarts` (engine
processes restarted since start) and `device_down`; `/metrics` adds the engine process's
families, and `GET /v1/prompt_cache` reports the engine process's caches and disk store.
`--kv-disk-dir` works as without the flag: the engine process writes and loads the
checkpoints, a device's included. On Linux, macOS and the BSDs a `SIGINT` or `SIGTERM` that
reaches the engine process from outside the server (a terminal's Ctrl-C, or a service manager
that signals every process of the service) does not end it: the server's drain does, once the requests in flight have
finished and the shutdown checkpoints are written.

If the scheduler crashes, the server restarts it without dropping connections: requests that
were generating get `503` with `Retry-After: 1` and an error of type `engine_restarted`
(`"retryable": true`; streams get it as an SSE error event), queued requests keep their place,
and `davros_engine_restarts_total` goes up. After five crashes in a minute the server exits
with code 1. `GET /load` is for a load balancer: it reports the requests running and waiting
and the KV positions in use (`kv_used_tokens`, the most so far in `kv_used_tokens_peak`, and
in `kv_admission_waits` the requests that had to wait for KV room) out of the KV pool
(`kv_budget_tokens`; `kv_use` is the share of it in use), and answers `200`
(`"status": "ok"`) or `503` (`"busy"` once more
than `?max_waiting=N` requests wait, default the `--parallel` slots, or when the queue is full;
`"unavailable"` while the engine cannot take work). With `--isolate-engine` the pool is the
running engine process's: each one sizes its own from the memory free at its start, so
`kv_budget_tokens` can change when it restarts, and until the new one is ready `/load` gives the
last one's. `GET /ready` answers `200` while generation requests are accepted and `503` while
the scheduler restarts or the server shuts down; `GET /health` only says the process is up. A
generation step that runs longer than `--step-timeout` seconds (default 300) means the device
is hung: the server logs its process state and exits with code 70 for the service manager to
restart it (with `--isolate-engine`, the engine process ends and is restarted instead, as
above). A GPU that the driver loses (a GPU reset, `VK_ERROR_DEVICE_LOST`, a CUDA error that
leaves the device unusable for the process) cannot come back in the same process: the
requests that were generating, the queued ones and any new one get a retryable `503`
(`"retryable": true`, "The GPU device was lost; retry the request"), the log says to restart
the server or run it with `--isolate-engine`, and the server drains and exits with code 70.
With `--isolate-engine`, the engine process ends instead and a new one opens the device afresh,
as after a crash. A step that fails while its device still works ends only that step's
requests, with `500`. A server started with `--remote-layers` (Phase 28) shows a
`dist N nodes` tag in the header; hover it for each node's layer range. `/v1/config` lists
each node's `retry_s`, the seconds a lost worker is reconnected for, or a worker that is down or still busy is waited for at start-up (`--remote-retry-s`), and its `wire`, the activations' format between the stages (`--remote-wire f32|f16|q8`). A prompt crosses the stages up to 64 rows to a frame (about 2 s of compute each), and each host runs its layers on the frame's rows together; with one remote range, the coordinator's layers run while the worker has the next frame. A worker from before 2026-12-03 gets one row to a frame. `--kv-offload <dir>` (Phase 31)
shows a `KV on disk` tag.

**MoE experts from disk.** `--expert-stream` keeps a mixture-of-experts model's routed
experts in the GGUF and reads the ones each token picks into a RAM cache of
`--expert-cache-mb` MiB (default: the free memory after the load, less 20%). The tensors
every token uses are kept in RAM on top of the cache, and a size that does not fit beside
them is refused at start with the numbers. `GET /v1/config` shows `runtime.expert_stream`:
`on`, `slots` (experts the cache holds) and `direct` (whether the reads bypass the page
cache: `false` where the file system refuses direct I/O, such as tmpfs, and then each read
also leaves its bytes in the page cache). With `--parallel` or `--engines`, a step can pin more experts
than a small cache holds; those come from the mapping (same text, more reads), and the
server says so at start. `--expert-hotlist FILE` warms the cache across restarts: when FILE
does not exist, the server writes there at exit how often each expert was picked, most picked
first; when it does, the server reads those experts into the cache at start, in that order
until the cache is full, before it answers (`runtime.expert_stream.preloaded` counts them). A
file made for another model is refused at start; delete it to record a new one. A model file
truncated or rewritten while the server runs kills it with SIGBUS, with or without the flag.
With one GPU `--device` the flag runs as the MoE split only (`--cpu-moe`, `--n-cpu-moe`,
`-ot`, or `--placement auto` picking it): the GPU holds attention and the rest, and the host's
expert layers read through the cache; then only the host's FFN tensors and the token
embedding are kept in RAM, prompt steps run the host's experts instead of streaming them to
the GPU, and a start where the GPU would hold every expert is refused, as is a `--device`
list.

**Server log.** The server writes its diagnostics to stderr, one line each:
`[<seconds since boot>] LEVEL [engine] ...`. `--log-level error|warn|info|debug` (default
`info`, reported as `features.log_level` in `/v1/config`) sets the lowest level written. A line
never makes a request wait for stderr: lines queue in memory and a background thread writes them
every few milliseconds, so when stderr cannot keep up some are dropped and counted in `/metrics`
`davros_log_dropped_total`. Lines still queued at shutdown are written before the process exits.

**Update notices (Phase 38).** The server checks this project's GitHub Releases in the background
at most once a day and the UI shows `>_ update available vX → vY · release notes · dismiss` when a
newer release exists (dismissed per version). Settings → Updates shows the status, the server's
interval/channel/repo, a **Check now** button and a banner toggle. Nothing is ever downloaded or
installed — verify the release's `SHA256SUMS`. Operators control it with `--no-update-check`,
`--update-interval <h>`, `--update-channel auto|stable|prerelease`, `--update-repo owner/name`,
`--update-api <url>` or `DAVROS_NO_UPDATE_CHECK=1`; it is always off when `CI` is set.
`davros --check-update` checks once from the shell (exit 3 = update available). Either way, other routes (static assets, `/metrics`, `/docs`, `/health` are never blocked by an in-flight
generation).
