# An agent-shaped benchmark: `bench_serve.py --prompt-set agent` (row 1-22), trial 2026-12-10

Row 1-22 asks for a benchmark shaped like an editor agent's traffic, with identical config
across engines: multi-turn sessions over a 10k-40k token shared prefix (system prompt, tool
definitions and history), tool calls in the replies, and per returning turn the time to first
token (p50 and p99), decode tokens per second, and the share of tool calls that parse to the
expected JSON. This report describes the mode and a trial of it on arnold against llama-server.
The trial shows the harness works and what it prints; its timings come from a shared, loaded
laptop CPU and are not a measurement. The real runs are on the v1 rc (c7i, L4, T4).

## The session set

`tools/agent_sessions.py` builds the sessions from a seed; `tools/test_agent_sessions.py` pins
the default set (8 sessions, 4 turns, 10k-40k tokens, seed 7) by its sha256, so a result names
the set it ran on. Each session holds:

- the agent harness every session shares: a 10.5k-character system prompt (twenty rules, then
  the ownership of 60 modules of a Python repository) and four tools with JSON-schema
  parameters (`read_file`, `write_file`, `run_command`, `search`);
- a task message and a history of earlier calls and their results (numbered file text, search
  hits, pytest output) from a synthetic repository of 24 modules, generated from word lists, no
  private data; the history is sized so the session's first request holds a seeded size between
  the bounds (`--agent-prefix lo:hi`);
- returning turns, each a user instruction whose correct answer is one tool call (open a file,
  find a name, run a test command, create a file), the expected call, a canonical reply (one
  sentence and the call) and the tool's result.

The client sends each turn with the conversation so far and then appends the canonical reply and
result, not the model's own reply. Every engine receives byte-identical requests whatever it
answered, and each request starts with the whole previous one, so a prefix cache can reuse
everything up to the end of the previous request. A session's first turn prefills its history
cold (only the system prompt and tools are shared with other sessions); it is reported apart.

## What it reports

Per server and concurrency level, means over rounds of:

- returning-turn TTFT p50 and p99 (turn 2 on), timed from the send to the first chunk that
  carries text, reasoning or a tool call (vLLM's rule in `_choice_has_streamed_output`);
- first-turn TTFT p50 (the cold prefill of a session's history);
- decode tokens per second: completion tokens after the first, over the time after the first
  chunk;
- the share of turns whose first tool call has the expected name and each expected argument
  (`agent_sessions.score_call`; extra arguments are allowed, `write_file`'s content may be any
  non-empty string), with the verdicts: `ok`, `wrong_call`, `bad_args` (arguments that are not
  a JSON object), `unparsed` (no call, but call markup in the text) and `no_call`;
- the prompt tokens each server reported, and the share of the returning turns' prompt tokens
  it reported as cached (`usage.prompt_tokens_details.cached_tokens`);
- which kind of chunk came first, content or a tool call: a server that streams a call only
  when it is complete delays the first chunk of a reply that opens with the call.

The client is `bench_serve.py`'s own `agent_turn()`, the same for every server, streamed with
`temperature 0` and `seed`. vLLM's chat request function, which the other modes use, keeps only
`delta.content` and would drop the tool calls.

Usage, for the rc runs:

    tools/bench_serve.py --vllm ~/src/vllm --model M.gguf --out DIR \
        --server davros:./davros --server llama:/path/llama-server \
        --cpus 0-15 --threads 16 --parallel 8 --ctx 49152 --concurrency 1,4,8 --rounds 6 \
        --output-len 256 --prompt-set agent --agent-sessions 8 --agent-turns 4 \
        --davros-args "..." --llama-args "..."

The default 10k-40k range needs a model whose context holds 40k tokens plus the turns.

## Trial on arnold (not a measurement)

arnold is an i7-8850H laptop (6 cores, 12 threads, 62 GiB). During the trial other workers' jobs
held it at load 23 to 44: a davros server pinned to CPUs 0-5 (overlapping the trial's 0-3) and
two `make test` loops on all twelve. Prompt processing on four contended threads ran at 5 to 18
tokens per second, so a cold 11k-token history took 18 to 28 minutes. Treat every timing below as
"the harness reports a number", not as a comparison of the two engines.

Configuration, the same for both servers (written before the run):

| Setting | davros | llama-server |
|---|---|---|
| Build | wip/w9-agent (40bd0928 plus the bench commits), `make release CC=gcc`, 0 warnings | `/scratch/davros/refs/llama.cpp-2fc0`, 1.1.0-dev commit 02227e8 (2026-12-02), CPU |
| Weights | `qwen2.5-1.5b-instruct-q4_k_m.gguf` (Qwen/Qwen2.5-1.5B-Instruct-GGUF; first 16 MiB sha256 76fe2cf1...), one file for both | same file |
| Threads, pinning | `--threads 4`, `taskset -c 0-3` | `-t 4`, `taskset -c 0-3` |
| Slots, context | `--parallel 4`, `--ctx-size 24576` per slot | `-np 4`, `-c 98304` (24576 per slot) |
| Batch | `--max-batched-tokens 512` | `-b 512 -ub 512` |
| KV | `--kv-type f32` | `-ctk f32 -ctv f32` |
| Prefix caching | on (default) | on (default) |
| Speculation | none (`--spec auto` drafts only on GPU devices) | none |
| Client | `agent_turn()`, temperature 0, seed 7, `max_tokens` 256, concurrency 1 | same |
| Sessions | 2 sessions x 3 turns, first requests 10-12k tokens (`--agent-prefix 10000:12000`), 1 round | same |

The prefix range stops at 12k because Qwen2.5-1.5B's context is 32k and a cold 40k prefill on
this host would take hours.

`summary.md` from the run (`/scratch/davros/w9-agent/trial/t1/`):

| server | concurrency | turns ok | returning TTFT p50 / p99 ms | first-turn TTFT p50 ms | decode tok/s p50 | tool calls ok | verdicts | prompt tokens | cached | first chunk | peak RSS MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| davros | 1 | 6/6 | 26626 / 495324 | 1388903 | 1.5 | 100% | ok 6 | 10892-13044 | 95% | content 6 | 2854 |
| llama | 1 | 6/6 | 61917 / 469540 | 1493032 | 0.3 | 100% | ok 6 | 10892-13044 | 95% | content 6 | 7932 |

What the trial shows about the harness:

- Both servers saw the same prompts (10892 to 13044 tokens, equal per turn) and reported almost
  the same cached share on the returning turns (95%): each turn reused the previous request's KV
  in both.
- Every reply opened with the sentence the system prompt asks for, then the call, so the first
  chunk is content in both engines and TTFT does not depend on how a server streams calls.
- The returning-turn p99 is the turn after a cold first turn whose history grew by about 2k
  tokens of tool output (the file text of the previous turn's result), which both engines
  prefill on that turn: 495 s and 470 s here. On a quiet, larger host this is the number that
  separates engines.
- The decode figure on these replies (26 to 71 tokens) includes the call's tail; at 0.3 to 1.5
  tokens per second it measures the host's contention more than either engine.

A smoke run before it (1 session, 2 turns, a 2-3k prefix; `/scratch/davros/w9-agent/trial/smoke/`)
scored davros 0/2 (`unparsed`) and llama-server 2/2 on the same file. The model wrote
`<tool_call>\n{{"name": "read_file", ...}}}}`, copying the doubled braces that its chat
template's format line shows. llama-server compiles its tool grammar for `tool_choice: auto` too,
armed at `<tool_call>` (llama.cpp `common/chat-auto-parser-generator.cpp:86-100` at v1.1.1), so
the doubled brace cannot be sampled there; davros applies its tool grammar only for `required`
and named choices. With `tool_choice: required`, davros returns a parsed call on the same turn.
The probes are in `/scratch/davros/w9-agent/probe/`. This is the failure the tool-call metric
exists to catch; it is proposed as its own row (P-12 in the worker report).

## For the rc runs

- Pick a model with 48k or more of context so the default 10k-40k range fits, and give both
  servers the same `--ctx` per slot, batch, KV type and prefix-cache setting (write the table
  first, as above).
- Run 6 or more rounds, servers interleaved (`--rounds`), on a quiet pinned host; concurrency 1,
  4 and 8 with `--parallel` at least the highest level, so each session keeps its slot.
- Report the set's hash: the default set is `f86bf6e2...` (`tools/test_agent_sessions.py`); this
  trial's 2x3 set at 10-12k with the `r0c1-` tag is `c588512f...`.
