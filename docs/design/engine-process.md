# Design: the engine in a child process (`--isolate-engine`, option B), 2026-12-19

Status: phase 2 (implementation) since the lead's review of 2026-12-19, which settled the
open points (one child for `--engines N`, CPU isolation, the two-deaths 503 with its reason,
admission in the child's engine, the flag's name) and added the request traces, crash dumps,
the child's argument vector, the `/metrics` merge, `/health` at startup and libxtc report
44's delivery delay below. The owner approved option B on 2026-12-18: under
`--isolate-engine` the whole engine runs in a supervised child process, and the parent keeps
HTTP. The same ruling reverses the 2026-12-01 rule (row 2-19) that isolation implies
`--placement single`: every placement (single, data, layers, auto and the MoE split) runs under
isolation as it runs in process. The baselines that phase 2 must beat are in section 8.

## 1. The boundary

**Decision.** The child runs everything that touches the model's weights, a device or the KV:
the engine proc and its fence waiter, the batch core, the device workers and modules, the SIMD
pool, sampling and grammars, the prefix caches, the prompt store, the KV disk store and its
writer (`kv_cache/kvstore.h`: the `kvstore` server and its writer are app children whose
clients are the device threads, so both move as children of the child's app), LoRA adapters,
control vectors, served models, the draft model, vision, and the exclusive-job bodies
(`run_exclusive` and the `api_*_run` functions it dispatches to). The parent runs HTTP and
everything that must answer while the child is down or busy: the listener and connections,
request parsing and the API dialects, auth, the web UI, the jobs held while no child runs and
the restart rules (section 3), tool-call and reasoning parsing of the output, the response
formats, `/metrics` rendering, the OTLP exporter, the update check and the TLS keys.

The cut follows the line the code already draws. A request proc and the engine talk only by
messages (`ENGINE_ADMIT` with the job, `ENGINE_QUEUED`, `ENGINE_STARTED`, `ENGINE_PIECES`,
`ENGINE_DONE`, `ENGINE_REJECTED`, `ENGINE_CANCEL*`), and the piece stream is already bytes:
`chat_out_pieces()` (http_server.c) parses NUL-separated pieces, each a kind byte, the choice
number plus one, and the payload (`T` text, `L` a logprob record, `R` the prompt opened a
think block). Reasoning and tool-call parsing (`ch->rs`, `ch->ts`) read that stream, so they
stay in the parent and nothing about them changes. What does not cross today is the job
itself: messages carry an `EngineJob *` that both sides dereference.

**The job crosses as two halves.** `EngineJob` mixes what the request fills in with what the
engine owns while it holds the job (engine.h). Across the boundary the request half is
serialized once, in the `EP_ADMIT` frame (section 2), as a `JobSpec`; the child builds its own
`EngineJob` from it, and every later frame names the job by a 64-bit id that the parent
assigns (the parent's admission sequence, never reused within one parent's life, so a frame
from a dead child's job can never be taken for a new job's). The engine-owned half (`cancel`,
`units`, the queue links, `core`, `ex_out`, `progress_ns`, `room_ref`, the sequences) exists
only in the child. The fields of `EngineJob` and `GenerationParams`, and how each crosses:

| field | crosses as |
|---|---|
| `kind`, `public_id`, `priority`, `best_of`, `use_cache`, `prompt_tokens`, `mcts` | scalars in `JobSpec` |
| `requester` | not sent: in the child every job's requester is the parent link, and the parent's engine link routes each frame by job id to the request proc |
| `prompt`, `gp.system_prompt`, `chat_template`, `assistant_prefix`, `stop[]`, `session_id`, `template_kwargs` | strings in `JobSpec` |
| `gp.roles` / `contents` / `n_messages`, `messages_json`, `tools_json` | strings (the normalised tools and messages the template renders, as the ChatJob holds them) |
| `gp.prompt_ids`, `bias_ids` / `bias_vals`, `stop_token_ids` | arrays in `JobSpec` |
| `gp.sampler`, `seed`, `max_tokens`, `min_tokens`, `json_mode`, `ignore_eos`, `raw_prompt`, `watermark`, `reasoning_budget`, `compute_logprobs`, `token_logprobs`, `top_logprobs`, `echo`, `piece_tag`, `spec_tokens`, `pool_mode`, `cache_salt`, `kv_dev`, `template_now` | scalars in `JobSpec` |
| `gp.grammar` (`GbnfGrammar *`), `grammar_think`, `grammar_trigger` | rebuilt in the child from the GBNF text (`GrammarRef.text`) and the trigger; the parent still compiles it first, so a bad schema gets its 400 before admission and the child's compile cannot fail on that text |
| `gp.prefix_cache`, `prompt_store`, `kv_store` | not sent: child-side objects; the child sets them as the engine does now, from its model and `use_cache`. `kv_store` and `kv_dev` are decided in the child by the rule the server applies in process (`job_kv_use()`): the server opens no store and places no device, so what it sends for them says nothing |
| `gp.lora` | the adapter's name; the child resolves it in its model's LoRA registry |
| `gp.steer` (`SteerUse`) | the control vector's name and scale |
| `request`, `extra`, `free_fn` | not sent: the parent's (ChatJob, its request data, its free) |
| image input (`image_data_url` of a user message) | the decoded bytes in shared memory, named in `JobSpec` (section 2) |
| `gp.pool_out` (embeddings, rerank hidden rows) | an output region in shared memory that the parent allocates and names in `JobSpec`; the child writes it before `ENGINE_DONE` |
| `gp.stats`, `stats`, `best_of_result`, `mcts_result` | back in the `ENGINE_DONE` frame (`GenerationStats` is fixed-size; the two results are serialized as `append_best_of_json()` and `append_mcts_json()` read them) |
| `gp.abort`, `gp.progress`, `cancel`, `progress_ns`, `run_deadline_ns` | child-side, as now; a cancel crosses as `ENGINE_CANCEL` with the job id |
| `reject_status`, `reject_why`, `retry_after_s` | back in the `ENGINE_REJECTED` frame |
| the model (`ModelView.w`, `mc`, `engine`) | a model id the child assigned at load (section 5); the parent keeps the view's `id`, `cfg`, `tok`, and the LoRA and steering names |

**Tokenizer and templates.** Prompt rendering and tokenization for generation stay where
they run now, in the engine: `gen_session_prepare()` renders the template and tokenizes
after `ENGINE_STARTED`, on the device thread. The parent also keeps its own copy of the
tokenizer, the chat template and the model's `Config` (GGUF metadata, no weights), loaded at
startup from the same file, because these must answer without the child:
`/tokenize` and `/detokenize`, `/v1/messages/count_tokens` (which runs
`gen_session_prepare()` with no weights so its count equals the generation's
`usage.input_tokens`), embeddings' and rerank's tokenization before admission,
`/v1/completions` token-id prompts checked against the vocabulary, the grammar compiler's
vocabulary trie, and `--max-queued-tokens`' prompt estimate (a byte count today, so it needs
none). The cost is the tokenizer's memory twice (the vocabulary, its merges and its trie: not
measured yet; phase 2's report gives the parent's resident size). A tokenizer only in the
child would make `/tokenize` a request that waits behind a
restart, and `count_tokens` one that crosses for every call; I chose the copy.

**Output parsing** stays in the parent: the reasoning split and the tool-call stream parser
read the piece stream, and the response formats are API code. The child never learns which
dialect a request came in.

**The child's context.** The exclusive-job bodies read the server's `ApiContext` (the
weights, the slot-0 `RunState`, the process reward model for best-of and tree search,
`server_config`). The child builds its own from the same argument vector the parent parsed
(section 6), with the listener and the HTTP-only parts left out, so those bodies run
unchanged.

## 2. The transport

**Decision.** One engine interface, two transports. The engine's code (engine.c, the batch
core, the device workers) does not change between them; what changes is who sits at each end
of its messages.

- **In process** (no `--isolate-engine`, every CPU-only server, the CLI, and `make
  check-dst`): today's messages, unchanged. A request proc admits its `EngineJob` with
  `engine_admit()` and gets `ENGINE_*` messages carrying the pointer. Nothing is serialized.
- **Across processes** (`--isolate-engine`): the parent runs one *engine link* proc per
  engine child (with a sender proc beside it, below); the child runs the unchanged engine,
  a root proc that receives frames, and a *parent link* proc that sends them. A request
  proc in the parent talks to the engine link exactly as it talks to the engine today
  (`engine_admit()` against a parent-side `EngineShared` whose job is to forward), and the
  link turns each message into a frame. In the child, the root proc rebuilds each job and
  admits it with the ordinary `engine_admit()`, its `requester` set to the parent link, so
  every `ENGINE_*` message the engine sends for any job arrives at the parent link, which
  turns it into a frame. The engine never learns that its requester is a relay.

The seam is therefore `engine_admit()`, `engine_call()`, `engine_lookup()` and
`engine_wait_restart()` on the request side, and the `ENGINE_*` message set on the engine
side. A request proc's loop does not change: it still receives `ENGINE_PIECES` with the same
bytes, still sees a DOWN when "its engine" dies (the engine link, section 6) and still
re-monitors through `engine_wait_restart()`. The pointer in `EngineJobMsg` becomes the
request's own `EngineJob *` again on the parent side, because the engine link keeps the
map from job id to job, so `choice_of()` and the DONE handling keep working unchanged.

**The channel** is the supervised `xtc_xproc` child's control socket, one per engine child.
The parent's engine link proc is the child's receiver (`xtc_xproc_recv_from`: every child
frame arrives in its mailbox), and its sender proc is the only one that writes the socket
(below), so nothing else in the parent touches it. Frames, each starting with a kind byte
and the job id where it names a job:

| frame | direction | payload |
|---|---|---|
| `EP_HELLO` | child to parent | after the model loaded and the engine registered: protocol version, the child's model ids, its capacity, the first snapshot (section 4) |
| `EP_ADMIT` | parent to child | job id, `JobSpec` (section 1); the image or `pool_out` regions named by offset in the job's shared region |
| `EP_CANCEL` | parent to child | job id (the client left, or its request proc died) |
| `EP_CALL` | parent to child | a reply tag and a request: cancel by public id, clear caches, load or unload a model or adapter, a `/metrics` or `/debug` read (sections 3 to 5) |
| `EP_QUEUED`, `EP_STARTED` | child to parent | job id (and the queue position), as the engine's `ENGINE_QUEUED` and `ENGINE_STARTED`; the link marks a job started on `EP_STARTED` (section 3) |
| `EP_PIECES` | child to parent | one or more jobs' pieces: repeated (job id, length, the `ENGINE_PIECES` bytes) |
| `EP_DONE`, `EP_REJECTED` | child to parent | job id, `GenerationStats`, the best-of or tree-search result, or the status, reason and Retry-After |
| `EP_REPLY` | child to parent | the reply tag and its payload |
| `EP_SNAPSHOT` | child to parent | the state the server reads without a message (section 4) |
| `EP_KV_EVENTS` | child to parent | the block events the engine's `on_kv_events` takes (section 4) |

**Order.** libxtc delivers the frames of one channel in send order in each direction, and
`xtc_xproc_recv_from()` puts the child's DOWN after every message it sent (xtc_xproc.h:
"a receiver that sees the DOWN has already seen every message the child sent"). Within the
child, the engine's messages to the parent link arrive in the order the engine sent them, as
between any two procs. So for each job the parent sees `STARTED`, the pieces in order, then
`DONE` or `REJECTED`, then (if the child dies) the DOWN, as the request proc sees them today.
Nothing needs a sequence number but the job id, which also tells a frame for a job the
parent has already answered (a restart's leftovers) from a live one.

**Batching on the step's path.** Nothing crosses on a GPU step's critical path: the step
runs and is collected entirely in the child, and the parent sees only its outputs. The
engine already gathers a step's pieces per job (`flush_core_pieces()` after each collected
step); the parent link coalesces whatever is in its mailbox into one `EP_PIECES` frame
before it sends, so one step of 16 jobs is one frame, not 16. A single send writes the
frame with one `sendmsg(2)`; the cost per step is one frame each way at most, off the
device's path (the next step is already submitted while the frame goes out). The frame's
way into the parent is relayed by libxtc's shadow proc, which before v2026.12.21 could hold
it for up to 20 ms (libxtc report 44, section 10).

**Bulk data** goes in shared memory, as `XTC_XPROC_MSG_MAX` (1 MiB) intends: each engine
child has one shared region (a memfd on Linux, `SHM_ANON` on FreeBSD, as
`iso_shm_fd_new()` in isolate.c makes now), passed to the child once with
`xtc_xproc_send_fd` in its first frame and sized for `--parallel` jobs' inputs and outputs:
image bytes in, `pool_out` vectors out (an embeddings batch of 32 inputs at 4096 floats is
512 KiB), and a frame larger than about 256 KiB (a long prompt's `messages_json` and tools,
bounded by the 8 MiB `API_MAX_BODY_BYTES`). The parent allocates a job's span from the region
and frees it on `EP_DONE`, `EP_REJECTED` or the child's DOWN. A region that is full makes
the job wait in the parent's queue (section 3), like a job that has no unit.

**Backpressure** is bounded at each hop, no hop blocks either loop, and the two directions
never wait on each other. That last point decides the shape: if one proc in the parent both
sent to the child and received from it, a send parked on a full socket would stop it reading,
the child's sends would then park too, and each side would wait for the other. So each
direction has its own proc on each side:

- Toward the child, the engine link never sends on the socket itself. It puts frames on an
  unbounded list (bounded in practice: a job's `EP_ADMIT` once, its `EP_CANCEL` once, and
  calls a request proc waits for) for a *sender* proc beside it, whose only work is
  `xtc_xproc_send`; that send parks the sender's fiber on a full socket
  (`xtc_net_send_framev`: "EAGAIN parks"), which happens only when the child's root mailbox
  is full. The engine link keeps reading meanwhile. Request procs reach the engine link
  with ordinary `xtc_send` (its mailbox capped as the engine's is now, 65536), so a link
  that cannot keep up shows as `XTC_E_AGAIN` at the request, which answers 503, the outcome
  a full engine mailbox gives today.
- In the child, the root proc (the pump's target) only receives and admits; the parent
  link, which sends with `xtc_xproc_parent_send` and parks when the engine link's mailbox is
  full, is a separate proc, so a full parent never stops the child taking admissions and
  cancels. The engine never waits for either: it sends `ENGINE_PIECES` to the parent link as
  it sends them to a request proc now, and on `XTC_E_AGAIN` keeps the bytes on the job
  (`ex_out`), the existing slow-client path, with its cancel past `ENGINE_SLOW_CLIENT_BYTES`
  (1 MiB).
- In the parent, the engine link forwards pieces to request procs with `xtc_send_owned`;
  when one request proc's mailbox is full it keeps that job's bytes and retries on the next
  frame, with the same 1 MiB limit, so one slow client never stalls other jobs' frames.

**The simulator.** `make check-dst` keeps testing the engine in process: the engine and its
request procs are unchanged by the cross-process transport, so `tests/dst/engine.c` and its
invariants I1 to I11 apply as they are. The two link procs are new code and get a DST target
of their own (`tests/dst/engine_link.c`, section 9) in which the child is a simulated proc
behind the same frames (the links take a send function and a DOWN, which the simulator
provides), so restart, queue-keeping and slow-client paths run under seeded chaos without a
process.

## 3. Admission and the queue across a restart

**Decision.** The child's engine keeps owning admission: units, `--queue-size`,
`--queue-timeout`, `priority`, `--max-queued-tokens`, the encoder riders and the batch
core's own refusals all stay in engine.c, the one implementation `check-dst` tests (I3, I4).
The parent's engine link keeps only what a restart needs: the list of every job it admitted,
with its admission order and whether the parent saw `EP_STARTED` for it. The alternative, a
queue in the parent that sends a job to the child only when it can start, makes a restart
trivial but needs a second copy of the grant logic (fits, priority, exclusive jobs taking
every unit, the backlog that a job leaves when its prompt has run), kept equal to the
engine's by hand; that is the kind of duplicate that drifts.

**One proc in the parent per child.** The engine link is a TRANSIENT child, in the engine's
place, of a nested supervisor that takes the `KID_ENGINE` slot of the app's (section 6 says
why it is nested); with `--engines N`, one link serves the N engines of one child (section
5). It registers under the engine's name (`engine`). Each incarnation spawns one child
process with `xtc_xproc_spawn_entry` (a fresh exec'd image, so no fork of a threaded
parent), names itself the receiver with `xtc_xproc_recv_from`, monitors it with
`xtc_xproc_monitor`, and destroys it in an exit hook, so the child never outlives its link.
When the child ends, the link answers what it must (below) and exits with the child's
reason, so the supervisor's restart intensity and backoff govern child restarts exactly as
they govern the engine's now. The link's tables live in a parent-side struct that its first
incarnation allocates and its successors find, as `EngineShared.state` is for the engine;
admissions made while no link runs go to the same lock-free inbox that `engine_admit()`
uses now (`EngineShared.inbox`, which exists because an `ENGINE_ADMIT` in a dead engine's
mailbox was lost). To a request proc the link *is* the engine: `engine_admit()`,
`engine_call()` and `engine_wait_restart()` find it by name, and its DOWN is the engine's
DOWN, which request procs already follow.

libxtc's supervised process child (`xtc_xproc_sup_t`, run by `xtc_xproc_child_body`) is the
same spawn, monitor and exit-with-the-child's-reason, but its shape does not fit a link that
both sends requests and answers them. The body is the supervised child, so the proc that gets
the child's frames is a separate `recv_to` that outlives every incarnation, and work reaches
the child only by an `xtc_send` to the body, which forwards it (`forward`). Built that way,
the link would be a long-lived router beside a restarting body, and three things davros
relies on would change: a child's death would no longer end the proc that request procs and
`engine_call()` callers monitor, so they would not see the DOWN they follow a restart by
(`on_child_death()` drops the open calls for that reason); each frame to the child would take
a hop and a copy through the body's mailbox, where a full mailbox refuses the send instead of
parking the sender; and the app's drain would reach the body and the router separately.
libxtc v2026.12.21 added `notify_down` (report 56) and v2026.12.25 `notify_up` and
`notify_end` (reports 59 and 63), so `recv_to` now sees, per incarnation, the pid its frames
will come from, the frames, the channel's end and the DOWN, in that order. That answers the
one thing the reports asked for, and row 2-21 looked at the body again with it (2026-12-26).
It still does not replace code here. The body owns the child's handle, so the link could no
longer write to the channel with `xtc_xproc_send`, which parks the sender while the socket is
full; every frame would go through the body's mailbox and `forward`, one more copy and hop.
The handle is also the only source of the child's OS pid (`xtc_xproc_os_pid`), which the
"engine process started (pid N)" line prints and `tests/e2e_engine_process.sh` reads. And
the simulator drives the link through `engine_link_ops_t` with children that are procs
(`tests/dst/engine.c`), while the body starts a real process, so the `start`, `send` and
`stop` seam stays whatever is behind it. What the body would take over is the 38 lines of
`parent_start()`, `parent_stop()` and `destroy_on_pool()` in `engine_child.c`; in their place
the link would fill a spec, spawn the body, wait for its start notice (`start` returns the
frames' pid) and tell a spawn that failed from a child that died, which is no fewer. So the
link keeps one incarnation per child and calls the body's primitives itself
(`xtc_xproc_spawn_entry`, `xtc_xproc_notify_end`, `xtc_xproc_recv_from`, `xtc_xproc_monitor`)
plus an exit hook that destroys the child.

**A child that dies.** The DOWN reaches the link after every frame the child sent (section
2), so the link's table is complete when it acts:

- a job the parent saw start is answered `REJECTED` 503, retryable, "engine restarted", as
  today (CHANGELOG: the request whose step the device process was running gets the
  retryable 503 every time), before the link exits;
- a job that had not started keeps its place: the next incarnation re-admits it to its
  child in the original order (priority, then the parent's admission order), with what is
  left of its `--queue-timeout`. A job whose `EP_STARTED` the dead child never delivered was
  invisible to its client (no piece can precede `STARTED`), and no device step had run it:
  the child's engine does not submit a step while a `STARTED` it sent is unwritten. Before
  the first step after a start, it asks the child's link (`ENGINE_SYNC`) and waits for the
  answer (`ENGINE_SYNCED`), which the link sends once the frame holding that `STARTED` is on
  the channel (`sync_started()` in engine.c; one round trip for every job started since the
  last step, bounded at 2 s). So the job whose step ends the process is one the parent saw
  start, and it is answered, never run again. Without that wait the step raced the write:
  the next child was given the crashing job, died too, and the job queued behind it was
  answered "died twice" with it (row 2-50; every run on illumos once libxtc v2026.12.25
  ended a crashing child's channel before its dump, and often on Windows before);
- a job that was in the child, not started, at two consecutive deaths is answered 503 too,
  with the reason in the body ("the engine process died twice while this request was
  queued"), so an operator can tell it from a restart's 503: it may be the cause, and
  re-admitting it forever would spend the restart budget on it;
- the shared-region spans of every job the dead child held are freed.

A fault in the link itself (a bug in its own code) ends its child through the exit hook, and
its successor treats the table the same way: started jobs get the 503, unstarted ones keep
their place.

While the next child loads (from the new link's start to its `EP_HELLO`), the link serves
its mailbox as the engine does while it recovers: it holds new admissions up to
`--queue-size` (past it, 503 "The engine is restarting; retry the request", the engine's own
answer), sends each held job's client `ENGINE_QUEUED` with its position (a streaming
client's keep-alive, as now), and expires held jobs at their queue timeout with the
engine's 429. `--max-queued-tokens` is not applied to held jobs: the child applies it when
they arrive. On `EP_HELLO` the link sends the held jobs in order, then forwards as usual.

**Cancellation.** A client that leaves makes its request proc send `ENGINE_CANCEL` as now;
the link forwards `EP_CANCEL` with the job id, or, for a held job, answers it `DONE`
cancelled itself. The cancel endpoint's `ENGINE_CANCEL_BY_ID` goes to the child as an
`EP_CALL` whose reply comes back as `EP_REPLY` (bounded by `engine_call()`'s timeout, as
now), or is answered by the link from its held list while no child runs. A request proc that
dies instead (a fault, a connection torn down) is seen by the link, which monitors every
requester as the engine does now: it sends `EP_CANCEL` and frees the job with its `free_fn`
when the child's `DONE` or `REJECTED` for it arrives, which is the engine's orphan rule
moved to the side that owns the job's memory. In the child the requester of every job is
the parent link, which lives as long as the child does, so the child's engine never sees an
orphan.

## 4. What the server reads from the engine without a message

**Decision.** Everything the parent reads today by dereferencing `EngineShared`, the batch
core or a device worker becomes one of three things, and none of them makes a server fiber
wait for a step:

- **Fixed at startup**: sent once in `EP_HELLO` and again by each new child, kept in the
  parent's copy of the engine's configuration. This is most of `/v1/config` (`api_info.c`:
  the admission mode, `batch_core_prefill_floor()` and `_off()`, `_groups()`, the speculative
  mode and `batch_core_spec_note()`, `batch_core_paged()`, the KV budget and block size,
  `batch_core_kv_disk()`, the pool's thread count), the placement that ran (mode, parts,
  devices, the MoE split's host layers, auto's choice and its predicted step), the devices'
  names, memory and driver (what isolate.c caches in the parent today), and the model ids.
- **A snapshot the child pushes** (`EP_SNAPSHOT`): a fixed-layout struct of every counter and
  gauge the server reads live, sent by the parent link after a step is collected when at
  least 100 ms have passed since the last one, at once when a state flag changes, and at
  least once a second while the engine holds work (the link's liveness check, section 6). It
  holds what `EngineShared` publishes today (`in_use`, `waiting`, `kv_committed`,
  `queued_tokens`, `cancelled_total`, `fence_waits`, `recovering`, `hung`, `lost`,
  `pressure_drops`, `admit_waits`, `idle_with_work_ns[]`, `shutdown`), the batch core's
  counters (`batch_core_spec_proposed()` / `_accepted()`, `_preemptions()`,
  `_demotes()`, `_prefill_chunks()` / `_rows()` / `_declined()`, `_kv_disk_skips()`,
  `_started()`), the device workers' busy seconds and job counts, GPU busy time, the prefix
  caches' and the prompt store's hits and sizes, served models' and LoRA adapters' state,
  and the expert-use counters. The parent's `/metrics` mirrors, `/ready`, `/load` and
  `/v1/config` read the last snapshot. A snapshot is at most 100 ms old under load; once the
  engines are idle the child sends one a second, so after a short burst the last one can be up
  to a second behind. `/metrics` does not read a snapshot that old: the child sends one of the
  same moment just ahead of its answer to the `/metrics` call, and the parent totals the
  counters after that answer, so a scrape counts all the engine process did before it.
- **A request with a bound** (`EP_CALL`, answered by `EP_REPLY`): what is too large or too
  rare to push. `/debug/*` (the child's `xtc_dump`, its tail ring and its procs, each read on
  the child's blocking pool), `/v1/kv_blocks`' snapshot when it is not kept in the parent,
  `/metrics`' libxtc registry text, and `GET /v1/prompt_cache`'s body (the caches and the
  disk store are the child's; `EP_TEXT_PROMPT_CACHE`). Each waits at most the call's timeout (2 s for
  `/metrics` and `/debug`, as a scraper expects an answer), and on timeout or while no child
  runs the parent answers with what it has: `/metrics` its own registry and the last
  snapshot, with a new gauge `davros_engine_process_up` at 0; `/debug` the parent's own
  state and a note that the child did not answer.

**The libxtc metric registry** needs one more word. The histograms in `runtime/rt_stats.h`
(step seconds, device handoff, pool waits, step rows, idle gaps, GPU gaps) are recorded on
the engine and device threads, so under isolation they live in the child's registry. The
child renders them with `xtc_metrics_write_prometheus` into the shared region on each
scrape's `EP_CALL`, and the parent merges that text with its own render. Both registries are
the process-wide libxtc one, and libxtc registers no families of its own (only davros does),
but davros registers some in both processes: `davros_stats_init()` creates the six
`rt_stats` histograms in every process that starts the runtime. The child skips
`metrics_init()` (it serves no HTTP, so it has no connection or request families), and the
parent's mirrors of engine state read the snapshot, so the families both pages can hold are
those six. Of them the parent records only `davros_blocking_pool_wait_seconds` (its
tokenization and grammar compiles run on its own blocking pool), so the merge rule is: a
family only one page holds is copied; a family both hold is written once, with each sample
summed (the two histograms have the same bounds, made by the same code). A page with a
family twice is invalid for Prometheus, so the ported e2e checks one scrape with `grep '^#
TYPE' | sort | uniq -d` (nothing) under `--isolate-engine`. A scrape during a step costs the
child one render on its blocking pool, not a step.

**`/ready`** is 200 when the parent runs, the engine link runs, the last snapshot says
neither `hung` nor `recovering` nor `shutdown`, and the link has had its child's `EP_HELLO`.
From a child's death until the next `EP_HELLO` it is 503 ("Engine not ready"), as it is
now while the engine recovers, so a load balancer drains this server during a restart
while `/health`, the liveness check, stays 200. A crash makes it 503 before the death: the
kernel keeps a process's descriptors open while it writes its core, so the DOWN comes only
once the dump is written (66-126 s on arnold with systemd-coredump), but libxtc's crash
handler shuts the child's end of the channel before its dump (v2026.12.25, davros's report
63), and the link, which asks for the channel's end notice (`xtc_xproc_notify_end`), then
treats the child as gone for new work: `/ready` is 503, new jobs are held for the next
child, and adapter and model calls get the restart's answer. Requests already sent to it
still wait for the DOWN, and so does the restart: the next child starts once the old one
is reaped. It is 503 too while the child is silent: the link has had nothing from it for
`ENGINE_SILENCE_NS` (10 s; the child sends a snapshot at least once a second, and the
longest gap measured on a c7i through big loads and prompts was 1006 ms). That covers what
ends no channel: a stopped or wedged child, and one killed by a signal the crash handler
does not take, or with no handler (a sanitizer build), while its core is written.

**KV events** (`--kv-events`): the engine's `on_kv_events` callback runs in the child, where
`batch_core_take_kv_events()` has the pool's events; the parent link sends them as
`EP_KV_EVENTS` (the `KvPoolEvent`s and their token ids, the same arguments
`kv_events_add()` takes), and the parent feeds its `KvEvents` hub, which serves
`/v1/kv_events` and `/v1/kv_blocks` from its own table as now. A child restart is an
`AllBlocksCleared` for that engine (`kv_events_resync()`), which is what the KV a new child
has.

**Memory pressure** (Linux PSI, `on_mem_pressure()`): libxtc's PSI listener runs in the child,
whose memory the prompt store holds, and sends the engine `ENGINE_MEM_PRESSURE` there as now.

**The restart count** (`davros_engine_restarts_total`, from `xtc_sup_child_restarts()`)
reads the link's nested supervisor instead of the app's: the link restarts once per child
death, and the child's engine procs' own restarts come in the snapshot and are added.

**Request traces** (`--trace-requests`: `/debug/trace?id=` and the OTLP span's
`davros.trace.steps` and `step_rows`). `req_trace_collect()` walks the process's tail ring and
gives each `DV_TAIL_STEP` record (written on the device thread when the batch core plans a
step, with the step's rows and its core's trace id) to every request that was running on that
core at the time. Under isolation the steps are in the child's ring and the request's own
events in the parent's. A read of the child's ring by `EP_CALL` would serve `/debug/trace`,
but not the OTLP exporter, which is a plain thread (`exporter_main()`, otlp.c) that cannot
wait for a proc's reply, and it would match two rings' timestamps against each other. So the
child counts instead: the engine adds each collected step to every batched job it carried
(`GenerationStats.trace_steps` and `trace_rows`; an exclusive job counts its forward passes),
`EP_DONE` returns them, and the parent's request proc writes them into its own ring as two
records (`DV_TAIL_STEPS`, `DV_TAIL_STEP_ROWS`) before its `DV_TAIL_DONE`. `req_trace.c` adds
those records to `n_steps` and `step_rows` as it adds `DV_TAIL_STEP` records now, so the OTLP
attributes and `/debug/trace`'s `steps.count` and `steps.rows` mean the same in both modes.
`steps.list` (each step's time and device thread) stays in process only: under isolation it
is empty, which `/debug/trace` documents. In process nothing changes: the engine fills the
fields but the request proc writes the records only when its engine is a link.
`tests/e2e_server_io.sh`'s first `/debug/trace` check (count and rows) and
`tests/e2e_otlp.sh` (`davros.trace.steps > 0`) each run once more under `--isolate-engine`
(commit 4).

## 5. The other modes

**Multi-model serving** (`--serve-model`, `--models-dir`, `POST /v1/models/load` and
`/unload`). Every model a server runs lives in the one engine child, the primary and the served
ones, each with its own engine proc there as now (`model.<name>.<seq>`, a dynamic child of the
child's supervisor). One process per device set keeps device memory accounted in one place:
`served_place()` sizes a model's parts against what the device has free after the primary and
the models placed before it, which only the process that holds the device can know. The parent
keeps the model registry's names, references and costs (`engine/model_registry.h`: lookups are
lock-free and a request holds a reference until its last job is freed, which is a parent-side
fact), and its loader callbacks become requests: a load is an `EP_CALL` that the child answers
when the model is placed (with its model id, shape, tokenizer path and template, which the
parent loads for itself as at startup), and an unload is an `EP_CALL` sent when the registry's
grace period has passed, so the child unloads only a model no request names. LoRA adapters work
the same way (`/v1/lora/load` and `unload` become calls; the parent keeps their names for
routing). A child restart loads the primary and then every served model the registry holds,
from the registry's own list; until the snapshot reports a model loaded, the link holds the
requests that name it as it holds every request before `EP_HELLO` (section 3). Today's refusal
of a served model on a device under isolation (`served_model.c`: "--isolate-engine runs the
primary model's device only") goes away.

**`--engines N`** (CPU models): the N engines run in one child, as N engine procs under the
child's supervisor, each restarting alone after a proc fault as it does now. One child per
engine would also contain a hard crash to one engine, but each child would hold its own copy
of the weights davros rearranges at load into its own memory (the Q8_0 rows for AVX-512
VNNI, for one): N times that share of the model, on the hosts `--engines` is for. The parent
runs one engine link for the child, registered under every engine's name (`engine`,
`engine1`, ...), so request routing (`engine_route_pick()` over each engine's load, read
from the snapshot) and each engine's queue stay as they are, and each job's frames carry its
engine's index. Today `--isolate-engine` needs a GPU `--device`; with the whole engine in
the child that rule has no reason left, so isolation works for CPU models too. The cost of
one child for N engines: a hard crash (one that ends the process, not one a proc's fault
guard contains) restarts every engine together, and the restart budget is shared, as
WEBUI_GUIDE says.

**The CLI** (`--prompt`, the REPL, batch mode): stays in process. Its engine is the server's
(`cli/cli_app.h`, row 5-11 runs `--prompt` on a GPU through it), with one request proc on
the main thread; isolating it buys nothing, since a crash ends the one request either way.
`--isolate-engine` keeps needing `--server` (batch mode, which runs a server, takes it).

**The NPU and OpenVINO module** (`--device openvino`, a prefill device beside the CPU): its
device worker is part of the engine, so it moves to the child with everything else.
Isolating the OpenVINO runtime is one of the better reasons for the flag (it is the largest
third-party runtime davros loads).

**`--remote-layers`** (the coordinator) and the distributed worker (`--rpc-worker-port`):
the coordinator's remote stages are parts of its engine's layer split, so they run in the
child, which opens the workers' connections; a child restart reconnects and replays, as
`--remote-retry-s` does after a lost worker now. A worker is a server of its own and takes
`--isolate-engine` like any server. Both go through the same refusals they have today
for other reasons (a `--device` list and `--remote-layers`, for example); isolation adds
none.

**`--tensor-parallel N`** (CUDA): its ranks are one engine's parts on N GPUs in one
process (NCCL needs that), so they run in the child together; today's refusal ("whose
device process runs one GPU") goes away. **`--expert-stream`** and the MoE split
(`--cpu-moe`, `--n-cpu-moe`, `-ot exps=CPU`, `--moe-cache-mib`) run in the child with
the host's expert FFN on the child's SIMD pool, exactly as in process: the GPU part's
host-FFN callback is a call within one process again, so the reason for today's refusal
("the device process cannot call the host's experts") is gone. **Encoders** (embeddings,
rerank, typed decisions) run in the child too, with their outputs in the shared region
(section 2).

**The placements.** With the engine whole in the child, single, data, layers, auto and the MoE
split run there as in process, with no change to placement, the probe or the cache. auto's
cache key names the module (isolate.c gives it the real module's name, and the test device
`cpu-isolated` its own), so today an isolated run and an in-process run on the same device
share a cached choice; that becomes correct, since both now run the same engine. The rule that
isolation implies `--placement single` (args.c) is removed.

## 6. Failure handling

**A crash** (a fault the child cannot contain, an abort in a driver, an OOM kill): the child
process ends; the link sees its DOWN after its last frame, answers the jobs it saw start with
the retryable 503, keeps the others in place (section 3), and exits with the child's reason;
the supervisor starts the next link after its backoff, and that link starts a new child.
A proc fault that libxtc's guard contains inside the child (an engine proc, a request-like
proc there) restarts that proc in the child under the child's own supervisor, with the
engine's restart contract as today, and the parent sees only `EP_REJECTED` for the running
jobs: no process restart for what an in-process server would also survive.

**Crash dumps.** The child's entry installs libxtc's crash handler and fault guard before
anything else (`xtc_crash_handler_install()`, `xtc_fault_guard_install()`, as the server's
`guard_main()` does in process, with the same sanitizer exception), and the child's stderr is
the parent's (the spawn passes fds 0 to 2 through), so an abort, a SIGSEGV on a device thread
or one on the SIMD pool's threads leaves the same banner, backtrace and loop and proc listing
in the server's log as in process, written by the process that faulted. The parent then logs
the child's end and restarts it. `tests/e2e_crash_dump.sh`'s three faults run once more under
`--isolate-engine` (commit 4), where the server lives on and the checks read the child's dump
from the shared log instead of the server's exit status.

**A hung step** (`--step-timeout`): the watchdog stays in the engine, in the child, because
that is where a step's age is known (`check_hang()` counts from the oldest device job's
submit, or an exclusive job's last progress, and reads the mail queued by then before it
reports). Under isolation its action becomes "end this
process": the child logs the hang, spills its tail ring and xtc_dump to its stderr (which is
the parent's), and `_exit(70)`s, which the link handles as a crash. That covers the hang the
watchdog exists for, a device thread stuck in a driver call, since the engine proc keeps
running beside it. It does not cover a child whose loop thread is itself stuck (a bug in the
engine, or a driver call made on a fiber), so the link also has a backstop: the child sends
a snapshot at least every second while it holds work (section 4), and a child that holds
started jobs and has sent nothing for twice `--step-timeout` is killed by the link
(`xtc_xproc_destroy`: SIGTERM, then SIGKILL after 2 s); `--step-timeout 0` turns both off.
(As built, the backstop is not keyed on `--step-timeout` and runs on Linux only: the link
ends a child still unreaped 10 s after the link saw it stop. Until 2026-12-27 no backstop
existed at all, and a stopped engine process left `/ready` at 503 for good; see section 11.)
The parent never needs to know a step's age; it only needs to know the child is alive. A
child that outlives its SIGKILL (a driver's uninterruptible sleep, `child-stuck` in today's
e2e) still holds the device, so no new child can have it: as today, the server exits 70
10 s after the kill instead of waiting for ever. `EngineShared.device_live_since` (the
current fix for a job that waited through a restart being counted as hung) is no longer
needed: a new child's engine starts with no jobs, and the held jobs reach it as new
admissions.

**A lost GPU** (`DvBackendOps.device_lost` after a failed step): in process the server
drains and exits 70 (5-132), because no device is left. Under isolation the child exits
with a status that says so, and the next child opens the device afresh, which is what a
reset GPU needs (the CHANGELOG: "the device process ends instead and a new one starts on a
fresh device"). If the device cannot be opened, the new child's `EP_HELLO` carries the
error, the link exits with it, and the restart budget runs out as below. The exit is the
child's own (`on_engine_lost()`: the log line, then `_exit(70)`), made before the engine
hands any job its 503 (`device_lost()` calls `on_lost` first): the in-process path's SIGTERM
to the thread that owns the app drains nothing in a child, whose app stops only when the
server says so, and a child that ends holding every job leaves the link's rule to apply
(started jobs the retryable 503, queued ones kept for the next child).

**Restart limits** stay today's: 5 restarts a minute, the backoff isolate.c uses now (100 ms
doubling to 5 s), and exit 70 at the 6th failure. The link runs under a supervisor of its own
(a nested one, as the `services` child is), so the budget counts child deaths only and a
listener restart never spends it. When it runs out, the nested supervisor gives up, the
server answers what it holds with 503 and exits 70 for its service manager, as the relay's
`_exit(70)` does today. A child that fails before
its first `EP_HELLO` at startup (a model that does not load, a device that does not open)
fails the server's start with the child's error, as an in-process start fails now.

**A dead parent**: libxtc ends the child within 2 s of the parent's death (its pump sees
the channel close, and a thread polling `getppid()` backs it up; xtc_xproc.h), with status
254. Nothing davros-specific is needed; the GPU memory is freed with the process. A KV
checkpoint write in progress is lost with it, as it would be if the server itself died.

**Startup.** The parent parses arguments, loads the tokenizer, template and `Config` it
needs (section 1), binds the listener, then starts the link, which spawns the child with
the arguments that matter to it: the argument vector as `davros_config_prepare_argv()`
returned it (main.c, the config file and the `DAVROS_*` environment already merged into
flags), re-parsed in the child by the same `parse_args()`, so no option is forgotten in a
second encoding. The vector travels in the spawn's argument bytes (the first frame on the
channel, never the child's command line), and the child's entry does not call
`davros_config_prepare_argv()` again and runs with `--no-config` semantics, so it cannot
read a config file or an environment different from the parent's: a restart an hour later
runs with the start-time values even if the file changed on disk. The child serves no HTTP,
so the vector leaves out the values it must never hold: `--api-key`, `--tls-key` and
`--tls-cert` (and `--watermark-key`, whose derived key each job's `JobSpec` already
carries). The child loads the
model, places it, probes if auto asks, starts its engine, and sends `EP_HELLO`.

`/health` keeps its meaning at startup: it answers once the model is loaded, as in process,
where the model loads before the socket is bound. Under isolation the parent binds the socket
early (a port in use fails the start before a model of many gigabytes loads), but its
listener proc accepts nothing until the link has had the first `EP_HELLO`; a client that
connects meanwhile waits in the kernel's accept queue and is served once the model is up.
So the e2e scripts' start polls (`curl .../health && break`, inline in about 36 scripts),
the web UI's and every operator script's, mean what they meant, and nothing about `/health`
changes for an isolated server. The alternative, accepting at once with `/health` 200 and
`/ready` 503 until the hello, is what a load balancer's readiness probe wants, but `/ready`
already gives it during restarts, and changing what a 200 from `/health` means at startup
would silently break every script that waits on it. After the first hello the two differ as
in process: during a child's restart `/health` stays 200 (the server is alive) and `/ready`
is 503 (section 4).

**Shutdown** (SIGTERM, the drain): the app's shutdown message reaches the link, which
forwards it to the child; the child's engine drains as now (every admitted job finishes,
`on_drained` writes the KV checkpoints) and exits cleanly, and the link exits with it.
Its snapshots go on until those checkpoints are on disk, with the number still waiting, which
the link logs when the drain's deadline ends the child first.
The parent's drain timeout bounds the whole, and `xtc_xproc_destroy`'s SIGTERM and SIGKILL
end a child that overstays it. A stop signal reaches the child too when it is sent to the
server's process group or control group (a terminal's Ctrl-C, `timeout`, a service
manager): the child ignores a SIGINT or SIGTERM that its parent did not send
(`child_on_stop_signal()`, by `si_pid`), so the drain above ends it, after its requests and
its checkpoints, and the parent's own SIGTERM still ends it at once.

## 7. What is removed, and the flag

**The flag keeps its name.** `--isolate-engine` now runs the engine, not only the device
module, in a child process: users already pass it, the name has always said "engine", and
the promise it makes (a driver crash, a hung step or a lost GPU restarts a process, not the
server; running requests get a retryable 503 and queued ones keep their place) holds, now
for every placement. What it stops requiring: a GPU `--device` (a CPU engine can be isolated
too, section 5), `--placement single` (any placement), and the refusals of the MoE split,
`--expert-stream`, `--tensor-parallel`, encoders and served models on a device. What it keeps
requiring: `--server` (or batch mode). `/v1/config`'s `isolate_engine` object keeps its name
and reports the child's pid, restarts and state.

**Windows** runs it too since libxtc v2026.12.21 fixed report 50 (a Windows parent received a
live child's `xtc_xproc_parent_send` only at the child's exit; row 2-17). The child is the same
`davros.exe` started again by `xtc_xproc_spawn_entry`, and `xtc_xproc_destroy` ends it with
TerminateProcess. libxtc's crash handler works there since v2026.12.25 (report 64; before, it
was `XTC_E_NOSYS`), so an engine process that crashes on Windows leaves the same banner,
backtrace and loop and proc listing in the server's log. Its DOWN has kind EXIT with Windows'
status (0xC0000409 for an abort, 0xC0000005 for an access violation), not kind SIGNAL; the
link only logs the kind, so nothing else differs. (Until row 2-50 an access violation there
could also end it before its `EP_STARTED` reached the server, so the next process was given
the job too; section 3 says what stops that.)

**Removed** in the last commit (section 9), once the new transport passes everything the old
one did:

- `src/backend/isolate.c` (1941 lines) and `include/backend/isolate.h`: the proxy
  `DvBackendOps` (`px_*`), the `ISO_*` protocol, the relay thread with its own loop and
  supervisor, the step buffers and their memfd, the replay of device opens and part creates
  on a new child, `dv_isolate_kill_child()` and `dv_isolate_live_since()`;
- the `cpu-isolated` test device (args.c `device_spec_ok()`, device_setup.c, main.c), which
  existed so the matrix could run the proxy without a GPU; the new design isolates a CPU
  engine for real, so CPU hosts test isolation with `--device cpu` (the default);
- `tests/dst/isolate_stub.c` (the simulator links the engine link's sources instead);
- `EngineShared.isolated`, `device_live_since` and the watchdog's isolated branch in
  `check_hang()` (section 6), with `test_engine_restart.c`'s `hang_isolated_test`;
- the refusals listed above, in args.c, main.c, device_setup.c, device_multi.c and
  served_model.c;
- the e2e checks that test the proxy itself: `child-drop` (a step whose reply never comes)
  and `child-bad-rows` (a reply claiming an extra row) have no counterpart, since no step
  crosses; the step-buffer memfd and `/dev/shm` checks become the same checks on the one
  shared region. Every other check of `tests/e2e_isolate_engine.sh` (crash by abort and by
  SIGSEGV, a hang, a stuck child that survives SIGKILL, the queued request kept, the restart
  budget and exit 70, SIGTERM's drain, `--kv-type` reaching the child, a device list) is
  ported to the new design (section 9), with `DAVROS_TEST_FAULT` moved into the child's
  engine (the step after a marked request aborts, faults or sleeps).

## 8. Performance targets and the baselines

**Targets.** The isolated server must be within the A/A noise of the in-process server, in
output tokens per second, time to first token and time per output token, at c1, c4 and c16: on
a GPU (floki's RTX 3070 Ti Laptop, CUDA and Vulkan; Qwen3.5-0.8B Q8_0, vocabulary 248k, and
SmolLM2-1.7B Q8_0), on the CPU (the same models on a daisy c7i, since floki's CPU runs are
unstable: baseline 2), and for the MoE split (Qwen3-30B-A3B Q4_K_M with the routed experts of
34 of 48 layers on the CPU, the largest share 8 GB allows). The design makes that reachable: no
frame crosses on a step's path, the device overlap and GPU-side sampling of the in-process
engine are the same code in the child, and the per-step cost is one coalesced frame of pieces,
sent after the next step is already submitted. The MoE split under isolation has the same
target against the split in process, with CPU and GPU utilization within the noise too, and
llama.cpp's `-ncmoe` on the same config as the outside reference. Phase 2 adds the bulk paths
the dense table does not exercise: embeddings and rerank batches (their outputs through the
shared region) and a long prompt's `EP_ADMIT` (the 8 MiB body limit), each against in process.

**How they are measured.** `tools/bench_serve.py` (vLLM's request function, streaming,
`ignore_eos`, temperature 0) against each server in turn on floki under `benchlock`: 12
threads pinned to CPUs 0-11, 256 random words in (about 260 tokens), 64 out, a seeded new
prompt set per round and level, 4 warm-up requests; davros `--max-batched-tokens 512 --spec
off --prompt-cache-mb 0`, `--placement single` for the dense runs; llama.cpp v1.1.1 `-ub 512
-b 512 --cache-ram 0`, flash attention auto, its default CUDA graphs. An A/A of one arm
opens each hold set; the arms then run in 6 rounds, rotated a round and reversed on odd
rounds. The ratio of an arm to the in-process arm is taken within each round (the same
prompts, minutes apart) and summarised as the median and range over the 6 rounds. CPU use
is the server's process tree (bench_serve's sampler now counts the children, so the
isolated arms include the child), GPU use nvidia-smi's utilization sampled every 100 ms
during each level. The scripts and every result are under
`/scratch/davros/w9-engproc/fl/` (`round.sh`, `job-*.sh`, `summ.py`, `res/`).

**The headline: the MoE split, in process.** Qwen3-30B-A3B Q4_K_M on floki (RTX 3070 Ti
Laptop 8 GB beside an i7-12800H), the routed experts of 34 of its 48 layers on the CPU
(`--n-cpu-moe 34`; davros does not fit 8 GB at 33, so llama.cpp runs `-ncmoe 34` too), the
rest on the GPU; 16 slots of 512 positions, 16 requests a level, 6 rounds, the same GGUF for
both engines. Today's `--isolate-engine` cannot run this at all: it refuses the split at
startup ("the device process cannot call the host's experts"), which is the main reason
for option B. The A/A (davros CUDA, run twice at the start and twice at the end) spread 5% at
c1 and under 3% at c4 and c16; the host is the bottleneck here and floki's i7 warms over a
session.

| arm | GPU MiB | c1 tok/s | c1 TTFT ms | c1 TPOT ms | c4 tok/s | c4 TPOT | c16 tok/s | c16 TTFT | c16 TPOT | CPU cores c1/c4/c16 | GPU busy c1/c4/c16 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| davros CUDA, in process | 7554 | 19.9 [19.6-20.0] | 1302 | 30.2 | 28.3 [28.0-28.8] | 106.6 | 39.4 [36.7-40.0] | 8492 | 274.7 | 6.0/6.3/6.0 | 54/58/56% |
| davros Vulkan, in process | 7485 | 18.4 [18.0-18.5] | 1167 | 36.7 | 28.4 [26.7-28.9] | 109.5 | 39.6 [36.3-40.9] | 7288 | 289.9 | 5.5/6.1/5.9 | 55/57/59% |
| llama.cpp CUDA `-ncmoe 34` | 6992 | 24.9 [24.0-25.8] | 790 | 28.6 | 32.6 [32.1-35.2] | 96.7 | 37.1 [33.9-37.8] | 7746 | 311.0 | 4.7/5.4/4.9 | 42/41/47% |
| llama.cpp Vulkan `-ncmoe 34` | 6830 | 17.3 [16.3-17.7] | 1550 | 33.7 | 22.8 [20.5-23.1] | 130.9 | 23.7 [22.4-24.3] | 14866 | 443.7 | 3.4/3.7/3.1 | 33/37/39% |
| today's `--isolate-engine` | refused | | | | | | | | | | |

Paired by round against davros CUDA: llama.cpp CUDA serves 1.26x [1.21-1.29] at c1, 1.16x
[1.14-1.22] at c4 and 0.95x [0.85-1.01] at c16; davros Vulkan 0.93x, 1.00x and 1.02x. Most of
llama.cpp's lead at c1 and c4 is the first token (790 against 1302 ms at c1): its time per
output token is 5% below davros's at c1 (28.6 against 30.2 ms), with fewer CPU cores busy (4.7
against 6.0). This table is the in-process reference that the
isolated split must match within the A/A spread in phase 2; the gap to llama.cpp is the MoE
stream's business (rows 5-223 and 5-245), not this design's.

A first look at Qwen4-35B-A3B Q4_K_M with every layer's experts on the CPU (`--cpu-moe`;
`-cmoe` for llama.cpp; one round of 4 requests, a smoke, not a measurement): davros CUDA 14.5
tok/s at c1 (first token 2244 ms, 33.9 ms a token) and 14.3 at c4, Vulkan 10.7 and 13.4,
llama.cpp CUDA 22.4 and 30.6 (911 ms, 31.0 ms). Phase 2 measures it properly, with the
largest GPU share 8 GB holds, beside Qwen3-30B-A3B.

**Baseline 1: today's `--isolate-engine` on a dense model** (Qwen3.5-0.8B Q8_0, master
834e49b5b, the whole model on the GPU, `--parallel 16`, 2048 positions a slot, 32 requests a
level). The A/A spread between two runs of one arm was under 1% on CUDA and under 2% on
Vulkan at every level.

| arm | c1 tok/s | c1 TPOT ms | c4 tok/s | c4 TPOT | c16 tok/s | c16 TTFT ms | c16 TPOT | GPU busy c1/c4/c16 |
|---|---|---|---|---|---|---|---|---|
| CUDA in process | 209.6 [204.5-219.9] | 4.17 | 514.3 [503.6-527.0] | 6.47 | 856.2 [850.9-883.6] | 225 | 15.52 | 86/89/94% |
| CUDA `--isolate-engine` | 191.5 [183.7-209.7] | 4.64 | 442.0 [420.8-465.3] | 7.68 | 722.4 [700.0-739.1] | 240 | 19.09 | 79/82/82% |
| ratio (paired by round) | 0.907 [0.864-1.015] | | 0.871 [0.802-0.900] | | 0.840 [0.792-0.867] | | | |
| Vulkan in process | 207.2 [204.6-210.9] | 4.29 | 492.8 [485.9-501.4] | 7.00 | 837.1 [830.3-847.3] | 209 | 16.10 | 86/90/90% |
| Vulkan `--isolate-engine` | 189.5 [181.4-203.1] | 4.77 | 458.6 [442.1-489.2] | 7.45 | 724.1 [709.9-773.6] | 240 | 18.69 | 79/81/74% |
| ratio (paired by round) | 0.912 [0.886-0.966] | | 0.928 [0.909-0.994] | | 0.868 [0.838-0.921] | | | |

Today's isolation costs 9% of throughput at one request and 13 to 16% at sixteen on this
model, about four times the 2.0 to 4.4% the CHANGELOG quotes for a T4 with SmolLM2-1.7B. The
time to first token barely moves at c1 and c4 (42 against 43 ms on CUDA) and grows 7% at
c16; the loss is per decode step, and the GPU is busy 82% of the time instead of 94% at
c16. These runs do not separate its causes. The likely ones are the two the proxy forces:
every wanted row's logits (about 1 MB a row at this vocabulary) come back through the step
buffer and are sampled in the parent, where the GPU-side greedy argmax (5-193) and the
logits copy-back cut (5-198) do not apply, and each step's round trip through the relay.
Option B removes both: sampling runs where the logits are, and no step crosses. These
figures are the third arm of the table phase 2 must fill: the new isolation against in
process, with this one beside it.

The same comparison on SmolLM2-1.7B Q8_0 (vocabulary 49k), `--parallel 8` (16 slots of 2048
do not fit 8 GB on CUDA), shows the cost shrinking with the vocabulary: isolated against in
process, paired by round, CUDA 0.95x [0.94-0.97] at c1, 0.95x [0.94-1.01] at c4 and 0.96x
[0.89-1.01] at c16 (in process 121.8, 307.5 and 431.4 tok/s), Vulkan 0.99x [0.95-0.99],
0.97x [0.94-0.98] and 0.97x [0.92-0.97] (126.4, 327.8 and 494.4). The A/A spread was up to 4%
here, so the Vulkan cost at c1 is within the noise and the rest is 3 to 5%: about the T4's
figure, and a third of what the 248k vocabulary costs.

**Baseline 2: the CPU, unstable on floki.** Today's isolation runs on a CPU only through its
test device, `cpu-isolated` (the CPU backend behind the proxy), which refuses Qwen3.5 (the
CPU's parts do not run Gated DeltaNet), so the CPU runs used SmolLM2-1.7B Q8_0: 12 threads
on CPUs 0-11, `--parallel 16`, 16 requests a level, 6 rounds. Two A/As of the in-process
arm spread 13 to 14% at c1, 31 to 48% at c4 and 7 to 14% at c16, more than any difference
the arms could show (isolated against in process, paired: 0.95x [0.93-1.08] at c1, 1.07x
[0.84-1.26] at c4, 0.96x [0.81-1.04] at c16). Verdict: UNSTABLE, no claim. floki is the
owner's laptop, with the powersave governor and its thermals, and davros alone keeps 10 of
its cores busy; it is not a CPU benchmark host and may not be tuned. Phase 2 measures the
CPU on a daisy c7i (pinned, A/A first, as the benchmarking rules ask), where under option B
the isolated arm is the ordinary CPU engine in the child, Qwen3.5 included. That run has three
arms while the old proxy still exists (before commit 5): in process, the new isolation, and
`cpu-isolated` behind the old proxy (SmolLM2 only, since the proxy's CPU parts refuse
Qwen3.5).

## 9. The commit plan

Each commit builds with gcc and clang at 0 warnings and passes `make test`, golden, check-dst
and the e2e matrix; the plants named are the bugs each commit's new tests must catch (put
the old code back, see the check fail, restore).

1. **The job's request half as a value.** `JobSpec` (engine/job_spec.h): build one from an
   `EngineJob` and its `GenerationParams`, write it as bytes, read it back into a fresh
   job, with the grammar rebuilt from its GBNF text, the LoRA and steering by name. No
   caller yet. Test: `test_job_spec` round-trips every field of section 1's table and
   compares generations of the round-tripped job with the original on the tiny model (same
   tokens, greedy and seeded). Plants: a field left out of the writer (each table row's
   field in turn, by a test that zeroes it in the original and expects a difference); the
   grammar's trigger dropped.
2. **The frames and the link procs, in process.** `engine/engine_link.c` (parent side: the
   engine link and its sender, the job table, held admissions, the restart rules of section
   3, the slow-client buffer) and `engine/parent_link.c` (child side: the root proc that
   admits rebuilt jobs, the parent link that coalesces pieces and sends snapshots),
   connected by a send function. The server does not use them yet. Test: a new DST target,
   `tests/dst/engine_link.c`, runs the real engine behind both links with the channel
   simulated (a sim proc relays frames; the chaos kills the "child", which kills its
   engine and its parent link, at seeded times) and checks I1 to I4 and I8 as seen by
   the parent's request procs, plus a new invariant: a job not started at a child's death
   starts on the next child, in its admission order, unless it was in the child at two
   deaths. Plants (DST bugs, numbers from the lead): a started job re-admitted after a death;
   a held job sent out of order; the pieces of a job forwarded after its `DONE`.
3. **Snapshots and bounded reads**, in the links. `EP_SNAPSHOT`, `EP_CALL` (`/metrics`' child
   registry, `/debug/*`), `EP_KV_EVENTS`. Every read src/api makes of the engine without a
   message (about 55 sites on `ctx->engine` and 32 `batch_core_*` getters) goes through one
   accessor header, `engine/engine_view.h`, which reads the in-process engine or the last
   snapshot, so `/ready`, `/load`, `/v1/config` and the `/metrics` mirrors have one code path
   for both transports. Test:
   the DST target of commit 2 checks that a snapshot never shows a dead child's state after
   the next hello, and a unit test renders `/v1/config` from a snapshot and from the
   in-process engine and compares them. Plant: a restart that keeps the last snapshot's
   `in_use`.
4. **The child entry and the cross-process channel.** `xtc_xproc_register_entry` for the engine
   child; the link spawns it with the argument vector, sends the shared region's fd, and waits
   for `EP_HELLO`; `--isolate-engine` switches the server's `KID_ENGINE` spec to the link. It
   lifts one refusal, the GPU `--device` requirement, so the matrix tests the child on CPU
   hosts; the placement refusals stay until commit 6, so the A/B against the old proxy compares
   the same configurations. Tests: `tests/e2e_isolate_engine.sh` ported (crash by abort and by
   SIGSEGV, a hang, a stuck child, the queued request kept, the restart budget and exit 70,
   SIGTERM, the shared region unnamed, `/v1/config`'s restart count, `/ready` 503 only between
   a death and the next hello, `/metrics` and `/v1/config` answering within their bounds during
   steps and during a restart, `/metrics` with no family twice) on `--device cpu`, and on a GPU
   in the CUDA and Vulkan legs; `e2e_gpu_step_fail.sh`'s lost-device case;
   `e2e_crash_dump.sh`'s three faults, `e2e_otlp.sh` and `e2e_server_io.sh`'s `/debug/trace`
   check, each once under `--isolate-engine`; a config file that sets a model-side option,
   changed on disk after the start, then a child crash: the new child runs with the
   start-time value. Plants: the link exits before answering the
   started jobs; the child's watchdog left in its in-process mode (`_exit` replaced by setting
   `hung`); the child's entry calling `davros_config_prepare_argv()`.
5. **Remove the proxy**, which has no caller after commit 4: isolate.c, isolate.h,
   `cpu-isolated`, isolate_stub.c, `EngineShared.isolated` and `device_live_since`, the
   proxy-only e2e checks. Tests: the whole matrix with no `cpu-isolated` and no isolate.o in
   the link; a grep in the e2e for `cpu-isolated` and `ISO_` finds nothing.
6. **Every placement under isolation.** Remove the refusals (args.c, main.c,
   device_setup.c, device_multi.c, served_model.c): the MoE split, `--moe-cache-mib`,
   `--expert-stream`, data, layers, auto, `--tensor-parallel`, encoders, served models on a
   device, a CPU device. Tests: `e2e_moe_split.sh`, `e2e_gpu_split.sh` (layers, data) and
   `e2e_models.sh` each run once more with `--isolate-engine` and compare their greedy text
   with the in-process run's (equal, since the engine is the same code); a crash during a
   MoE split step restarts and serves. Plant: one refusal left in (the test that runs that
   placement fails at startup).
7. **The other modes.** `--engines N` under one child, the restart of served models from
   the registry, model and LoRA load and unload as calls, `--remote-layers` reconnecting
   after a child restart. Tests: `e2e_models.sh` with a crash after a served model's load
   (the model is back and answers), `e2e_lora.sh` under isolation, `--engines 2` with a
   crash (both engines serve again, the other engine's running request is not touched by an
   engine-proc fault). Plant: the restart reloads the primary only.

Performance (section 8's table) is measured after commit 6 and again after 7, both against
master in the same holds. Cost, in agent time: commits 1 and 2 are the bulk of the new code
and its DST target (about two days of work, then review); 3 a day; 4 a day and a half
with its GPU legs; 5 half a day; 6 a day, mostly the matrix and the floki numbers; 7 a day.
About seven working days before review, not counting review rounds: it will not be ready by
the v1 P0 date (December 27).

## 10. libxtc

The design leans on what libxtc already has: `xtc_xproc_spawn_entry` (a fresh exec'd child,
no fork of a threaded parent), `xtc_xproc_recv_from` with its ordering of the child's DOWN
after its last frame, `xtc_xproc_send_fd` for the shared region, the 2 s parent-death bound,
the app supervisor's intensity and backoff for the restart budget, the registry (request
procs find the engine link by the engine's name and follow its restarts with
`xtc_reg_whereis_wait`), monitors on every requester, and `xtc_metrics_write_prometheus`
for the child's histograms. Fibers park on a full channel rather than block the loop, so the
only sender toward the child never stalls other procs.

Two things in libxtc stood in the way. The first, libxtc report 56: the supervised process
child (`xtc_xproc_sup_t`) sent its frames to `recv_to` but monitored the child in its body,
so the long-lived proc that receives the frames never learned that it had seen a dead
incarnation's last one. v2026.12.21 adds `notify_down`, which gives `recv_to` that DOWN after
the frames. The link still does not use the body, for the reasons in section 3.

The second was report 44: the parent's shadow proc for an `xtc_xproc` child alternated a 20 ms
read of the channel with a 20 ms wait for the child's exit that did not watch the channel, so a
frame that arrived during the exit wait waited for the rest of that slice. Every `EP_PIECES`
frame crosses child to parent through that shadow. v2026.12.21's relay waits on the channel
only and checks the exit after every read. The parent link stamps each frame with its send
time and the engine link records its receive time, both on `CLOCK_MONOTONIC`, in
`davros_engine_delivery_seconds`. On a c7i.4xlarge (SmolLM2-1.7B Q8_0, 8 threads, 256 in / 64
out, 6 rounds, the fix against the same tree with it reverted): with the fix every frame
arrives within 2 ms at c1, c4 and c16 (40%, 59% and 82% within 0.5 ms); with it reverted about
half the frames at c1 and a quarter at c16 wait 15 to 20 ms. Throughput and median TPOT move
by under 1% either way (the A/A spread), so the old slice showed as per-token jitter, not as
lost throughput.

Windows was refused then because of report 50 (a Windows parent never received a live
child's `xtc_xproc_parent_send`); libxtc v2026.12.21 fixed it, and row 2-17 lifted the
refusal.

A third came up in phase 2, libxtc report 57: through v2026.12.18 `xtc_xproc_send` and
`xtc_xproc_parent_send` from a fiber failed on a full socket instead of parking, because the wait
registered the channel's fd, which libxtc's own reader of it had registered already. Since
v2026.12.21 each side's senders write through their own `dup(2)` of the channel, so both
directions send from their sender fiber, which parks while the socket is full.

## 11. As built (phase 2)

Where the implementation departs from the sections above:

- **No `engine/engine_view.h`** (section 4). Each `EP_SNAPSHOT` is copied into the parent-side
  `EngineShared`'s published atomics, which the server's reads already use, and
  `engine_counters()` returns an engine's batch core counters from the snapshot under
  isolation; the readers in src/api did not change.
- **No shared region** (section 2). A frame past 512 KiB crosses as consecutive `EP_CHUNK`
  pieces of one frame (one sender each way, so the pieces arrive together), and an encoder
  job's or a pooled row's outputs ride after the `EpDone` in its `EP_DONE` record
  (`engine_child_ops_t.output`, `engine_link_ops_t.done`); their inputs ride in the
  `JobSpec`'s payload, whose first byte names the job's kind (api/job_wire.h).
- **State calls** (sections 2 and 5). Adapter and served-model loads and unloads are
  `engine_link_state()` calls: the link keeps each one that succeeded on a replay list (an
  unload drops the load it undoes) and sends the list to every new child before its first job,
  so a request held over a restart that names a run-time model or adapter finds it. The link
  answers every call: one that comes while no child said hello (or whose child died before it
  answered) gets no text at once, a load's caller answers that as a retryable 503, and an
  unload is done by the replay list alone and answers as done.
- **Served models** (section 5). The server keeps the registry and a shell of each model (its
  mapped file, tokenizer, config, adapters' names and an `EngineShared` at a link index from 16
  up); the engine process loads the model whole and runs its engine at that index. The engine
  process keys a run-time load by name and index, so a swap's old model stays loaded there until
  the server's registry unloads its shell. A shell joins or leaves the link as a want
  (`EngineLink.served`) that each link incarnation applies at its start and before each
  message, so a change made while no link runs (between an engine process's death and the
  next) is not lost. An unloaded shell's `EngineShared` is the link's until the link drops it
  and says so (`engine_link_ops_t.left`): the shell waits on the retired list until then, and
  its index is given out again only after it, and after the engine process's unload.
- **The link's backstop** (section 6) is not keyed on `--step-timeout`. On Linux the link ends
  (`xtc_xproc_destroy`) an engine process that is still unreaped `ENGINE_STUCK_NS` (10 s) after
  the link saw it stop: after the end notice of its channel, or after it went silent
  (`ENGINE_SILENCE_NS`, so 20 s after its last message). The death is counted and restarted as
  any other. That covers a stopped or wedged engine process and one that faulted with the
  allocator's lock held: libxtc's crash handler allocates, so with the lock taken by the
  faulting thread's own arena (always, with one arena: `glibc.malloc.arena_max=1`) the process
  stops in the handler after its banner, with no core and no exit (20 of 20; with glibc's
  default arenas a device thread's fault ended by itself 20 of 20, in 1.3 s). An engine process
  whose core the kernel is writing (`CoreDumping` in `/proc/<pid>/status`) is left to finish and
  asked about again 10 s later, and so, for at most 20 s, is one past its dump and in its exit
  (no `VmSize` line: unreaped for 8 to 377 ms measured, while the kernel frees what it held).
  Other hosts cannot tell a core being written from a stopped
  process, so there the link ends nothing and `/ready` stays 503 until an operator kills the
  engine process. Not during a drain, whose own deadline ends the link and its child; the
  snapshots go on until the child's last checkpoints are on disk, so a child that drains is
  never called silent and one that stopped is, at `ENGINE_SILENCE_NS`, as at any other time.
- **The parent's weights.** The server loads its models lite (`model_load_set_lite()`): it
  maps each file without reading it in, and keeps the header, `Config`, `MoEConfig`,
  tokenizer, template and the context the KV sizer gives (until the engine process's hello
  names the context it sized for each engine, `EpHello.seq_len`, which the server then takes:
  the two size against different free RAM); no tensor is read, repacked or
  converted, and its `TransformerWeights` hold no pointer. The parts of the startup that read
  weights are the engine process's alone: the draft model and the `--prm` judge are not
  loaded in the server (it names them), `--expert-stream`'s cache is not attached, and
  `--remote-layers` workers are connected by the engine process only (a worker serves one
  coordinator). An encoder or a reranker keeps, besides, the heads its request paths read,
  from the header alone (`weights_heads_from_gguf()`): the rank head's outputs and template,
  the System One decision head's cut, token ids, template and temperatures; a causal
  reranker's rows beside generation have their last GEMV (the rank head) applied in the
  engine process, which sends their scores (`pool_mode` `ENC_POOL_RANK`). A native ternary
  `.bin` model is mapped unread, but the server still allocates its `RunState`. On a
  c7i.4xlarge the server of SmolLM2-1.7B Q8_0 holds 15 MB of anonymous memory instead of
  2.08 GB and is ready to start the engine process 62 ms after its start instead of 13 s; a
  run-time load of it takes 12.2 s instead of 25.7 s. The server of gte-reranker-modernbert
  Q8_0 holds 15 MB instead of 166 MB, and of the typed-decisions Q8_0 decision model 15 MB
  instead of 216 MB.
