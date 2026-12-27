# infire and samir-vllm against davros: what to take

Date: 2026-12-27.  Read-only review of two engines against davros master `707b0b57`:

- **infire** (github cloudflareresearch/infire, one commit of 2026-11-30, Apache 2.0): 61,000
  lines of Rust and CUDA; a reference engine for Llama 3.1, Llama 4 (experimental), and Kimi K2
  on H200-class GPUs, with tensor and pipeline parallelism and prefill and decode on separate
  servers.
- **samir-vllm** (github samir-sarwar/samir-vllm, 2026-11-03): a 2,800-line C++17 and CUDA
  teaching engine for Llama 3.2 1B.  Its source is MIT; its notes are all rights reserved, so
  this report takes ideas from them and quotes nothing.

Nothing was built or run.  Every statement about davros comes from the lines cited; "their
number" marks a figure quoted from the reviewed repository and not verified.  No code from
either repository is proposed for porting: each item below is an idea to write fresh.

The short answer: davros already has every serving mechanism in both (paged KV with a block
table, attention that streams blocks without a gather, continuous batching with prompt and
decode rows in one step, both admission rules, CUDA graphs, per-rank graph launch), usually in a
more general form.  Holding their smaller, cleaner rules against davros's code exposed
ten things worth doing and several smaller ones, none of them a correctness fault in a
shipped path, and three places where a test should run before anyone believes the reading.

## 1. What davros should do

Each item names the row that carries it in the ROADMAP stage given.

### 1.1 Return the surviving candidates where that keeps today's bits (row 5-341, stage 5.5)

davros returns a greedy row's token id from the device and every other wanted row's whole
logits row: `vocab` floats, 594 KiB for a 151,936-entry vocabulary
(`src/cuda/cu_model.c:5492-5512`).  infire returns one token id a row and samples on the device,
which costs it logprobs, grammar, and every sampler but top-k, top-p, and temperature.

The middle form is narrower than it first looks.  Held against davros's own sampler
(`src/sampling/sampler_chain.c:112-143`, `top_p.c:88-150`), returning a row's surviving
candidates gives the same token for the same seed only where the chain itself discards the rest
first:

- a row with `top_k` set: the k survivors, a few KiB;
- a row with `min_p` set: the tokens within the cut of the maximum;
- a row with `top_p` alone: the sampler's own prefilter keeps every token within 20 nats of
  the maximum, about 40,000 of SmolLM2's 49,000, so nothing is saved with the same bits;
- a row with temperature alone, which is the default (`top_k` 0, `top_p` 1.0), needs the whole
  row; so does any row with `logit_bias`, penalties, a watermark, or a grammar, each of which
  writes into the row before the chain runs.

Returning the K largest pairs and the row's log-sum-exp for the other cases gives the same
distribution and different bits, which is a decision for the owner under the invariance rule of
3.18, not a default.  So the row starts with a count, not with code: on a served workload, how
many sampled rows have `top_k` or `min_p` set and none of the row-writing options.  If that
share is small the row closes.  Selection, where it applies, needs no sort: a histogram over the
top 16 bits of an order-preserving key finds the bucket where the count from the top reaches K.

Expected ceiling: the host is about 2 ms of a 28 ms step on an L4 at 16 requests.

### 1.2 Size the CUDA logits buffer by the rows that can want logits (row 5-342, stage 5.5)

The CUDA part allocates `max_rows x vocab x 4` bytes on the device and the same again pinned on
the host (`src/cuda/cu_model.c:2926`), with `max_rows` the step's row limit, 512 by default: 250
MiB each for Llama 3.2 1B, 297 MiB each for Qwen2.5.  The Vulkan module already caps this at 64
rows a pass (`LOGIT_ROWS`, `src/gpu/vk_model.c:46-51`).  A serving step usually wants logits for
one row a running request plus its draft rows, but the count is not bounded by `--parallel`:
a step with no `want` list wants every row (the start-up probes), `echo` with prompt logprobs
wants every prompt row, and `tools/kl_divergence` wants all 512 rows of a step.  So the fix is
Vulkan's: passes of 64 rows through a 64-row device buffer, with every case still served.
By arithmetic that returns 219 MiB of VRAM for Llama 3.2 1B and 260 MiB for Qwen2.5 (448 fewer
rows), the first being F16 KV for about three more 2048-token contexts.  davros's own
measurement agrees: on a T4, raising the row limit from 256 to 512 cost Qwen2.5-7B 220 MiB
([report](../reports/serve-t4-batch-2026-12-04.md)), of which 256 more rows of logits are 148.
samir-vllm sizes this buffer by requests, which is what showed the difference.

### 1.3 Admission that knows a new request will share blocks (row 3-163, stage 3.3)

Both `--admission` modes charge a new request its whole block count against the pool's free
blocks (`blocks_to_start()`, `src/engine/batch_core.c:852-858`; the paged branch of
`kv_make_room()` discards the slot match, line 1144).  A block that a running request holds is
not free, so a request sharing that prefix is charged for blocks it will not take.  The charge
is not kept afterwards, so the effect is bounded: the pool's last `shared` free blocks cannot
admit a request that shares the prefix.  A worked case, by arithmetic and not run: a 512-block
pool, `--admission reserve`, sixteen requests sharing a 2,000-token system prompt, `max_tokens`
512: eight run at once where twelve fit.  Agent workloads share long prefixes, which is the case
davros's prefix sharing exists for.

The fix is a read-only walk of the new request's prefix chain at admission, subtracting the
blocks that are held now.  First step: the test (N requests sharing a long prefix on a pool of
`prefix + N x tail` blocks under reserve; all N should run).

### 1.4 A long-context retrieval check as a gate for attention and KV changes (row 1-130, stage 1.9)

infire requires a "haystack" test before any kernel change counts: a prompt of several thousand
tokens with a fact planted in it, and the answer must contain the fact.  It needs no reference
engine, and it catches block-table, split, and tile-boundary errors at long context that a
short golden prompt and 512-token KL chunks cannot.  davros's golden check is one short question.
One e2e leg a device, run for the CPU, each GPU backend, a layer pipeline, and tensor parallel.

### 1.5 Does a cached reply change a follow-up turn's bits on a GPU? (row 3-164, stage 3.18)

On CUDA a decode row and a prompt row run on different kernels, each batch invariant
(`src/cuda/cu_model.c:6772-6779`).  The block cache registers full blocks that hold generated
rows (`slot_register_blocks()`, `src/engine/batch_core.c:877-912`), and a follow-up turn whose
prompt contains the previous reply takes those blocks where a cold run computes them as prompt
rows.  A preempted request's recomputed rows change kernel the same way.  If so, turn 2 with the
prompt cache can differ in its last bits from turn 2 answered cold.  This is by reading only.
The test is the one samir-vllm's notes recommend: prefill P, decode x, and compare with a fresh
prefill of P + x; here a two-turn conversation on `--device cuda`, turn 2 cold against turn 2
after turn 1, token for token with logprobs.  A pass retires the question; a failure is either
fixed as the prefill device does (do not register blocks that hold decode rows) or listed with
the accepted bit switches of 3.18.

### 1.6 Pool accounting: a wait counter, a peak, and a leak assertion (row 3-165, stage 3.3)

samir-vllm prints the pool's peak use, the number of admissions that waited, and at exit checks
that every page is back.  davros exports the pool's current use and the preemption count, and
has neither a counter for admissions that waited for KV nor a peak
(`davros_engine_admit_waits_total` counts something else: a wake that waited for mailbox room).
Add `davros_kv_admission_waits_total` and a peak gauge; assert that nothing is committed at the
end of the copy-on-write and paged-pipeline tests and when the engine goes idle in a debug
build; and assert that the dry-pool branch of `plan_blocks()` cannot be reached under
`--admission reserve`.

### 1.7 Four small tests (row 1-131, stage 1.9)

A batched request whose first sampled token is the end token; prompt lengths of one block
less one, one block, and one block plus one through the batch core; the paged device tests with
the pool filled with NaN first, so a read of an unwritten position fails; and the top-two logit
gap printed at the first differing token when a batch-invariance test fails, so a flip is
classed as a near tie or a real error.

### 1.8 Tensor parallel: fixed summation order and fewer bytes (row 5-343, stage 5.6)

infire has no trick that reduces the number of collectives in a layer (two, as davros), and its
peer-mapped all-reduce needs peer access between GPUs, which davros's 4 x T4 host does not have
and where vLLM falls back to NCCL as well.  So infire does not explain davros's 0.76 / 0.65 /
0.56x of vLLM there; that gap grows with concurrency and points at per-rank compute (the
prompt GEMM, ROADMAP 5.5).
Three things do transfer to a host without peer access:

- **Reduce to one rank, then broadcast**, in place of an all-reduce, for three or more ranks.
  NCCL's ring all-reduce picks an element's starting rank by its chunk, and the chunking follows
  the element count, so a row's sum changes with the step's rows (davros documents this at
  `include/cuda/cu_nccl.h:58-64` and stops draft rows on such groups for it).  infire uses
  reduce plus broadcast for that reason.  Test for bit invariance first with the existing
  tensor-parallel test.
- **Half-width partials on the wire.**  davros all-reduces F32 (`src/cuda/cu_nccl.c:157`);
  infire BF16.  Without peer access NCCL moves the bytes through host memory, so a 512-row step
  at width 8192 moves 16 MiB a rank a collective.  F16 partials added into the F32 residual halve
  that and change bits, so this is an A/B behind a switch; drop it if NCCL's share of a batched
  step is under a tenth.
- **Fold the add and the norm into the collective's tail.**  Rank 0 adds its projection onto
  the residual and the collective sums the residual buffers, which removes the add kernel; on
  the mapped-host path the reduce kernel can emit the normed row as well.  Small, nearly free.

### 1.9 MLA attention on the GPU with the heads as rows (row 5-344, stage 5.15)

davros's `attn_mla_kernel` (`src/cuda/cu_kernels.cu:3120`) is one block a (row, head) and
re-reads the shared latent once a head: 16 times for DeepSeek-V2-Lite, 128 for V3.  infire
treats a row's heads as the M dimension of one tile, so the latent is loaded once and the two
products are small matrix multiplies.  davros has that tile machinery in its prompt-attention
kernel on `mma.sync`, which runs on every card davros tests.  The size of the gain is
unmeasured; it matters when MLA on the GPU stops being an after-v1 family.

### 1.10 Prefill on one server, decode on another, over the disk KV store (row 3-166, after v1)

infire splits prefill and decode across two eight-GPU servers and moves the KV between GPUs
over RDMA.  It gives no throughput or latency number for the split, and its reason by reading is
latency isolation and a different parallel shape for each phase, not throughput.  davros's
ROADMAP lists the split across machines as not planned, and nothing here contradicts the reason
given there.

What changes is the cost.  davros already has the hard half: a self-describing, hash-checked
checkpoint format that two servers sharing a directory both read (`include/kv_cache/kv_disk.h`),
found by longest token prefix.  The smallest split is therefore two changes: a request that
ends by writing its prompt's checkpoint synchronously, and a client or router that sends the
request to the decode server after that reply.  The decode server finds the checkpoint, loads
it, and samples the first token itself, so grammar, logprobs, and penalties keep working, which
infire's design gives up.  The transfer is the KV's bytes: for a 7B model with F16 KV 56 KiB a
position, so an 8,000-token prompt is 438 MiB, about 0.4 s on 10 GbE.  Worth building only for
someone who wants a long prompt never to delay another request's tokens; recorded as a row so
the cheap form is not forgotten, and the RDMA form stays not planned.

Two details of infire's protocol are worth keeping whichever transport is used: a digest of the
token ids guards the hand-off (it catches a tokenizer or template mismatch between hosts), and
the receiver reserves its whole budget before it tells anyone where to write.

## 2. Smaller items, each folded into an existing row

- **Sort a step's decode rows by context length** (infire's batcher does, to even out the
  attention pass).  A few host lines; pays only when contexts differ tenfold within a step.
  With the prompt GEMM work (ROADMAP 5.5, row 5-119).
- **Count graph captures during steady decode.**  davros keys a CUDA graph on six shape numbers
  and keeps 48; if captures keep growing at 16 or more requests, bucket the block counts.  With
  the prompt GEMM work (row 5-119).  davros's 64-row graph cap is supported by its own
  measurement and stays.
- **Preemption victim.**  infire evicts the request with the least KV to recompute and never one
  whose sample is in flight; davros preempts the newest admitted, which is usually the same.
  Note beside 3.3; act only if preemption shows in a trace.
- **A sweep of the prompt chunk size.**  infire found 4,096 rows a step best at 8k contexts and
  32 requests (their number: 302.9 against 254.4 tok/s at 2,048).  davros's GPU default is 512,
  and nothing larger was measured when it was raised from 256.  One sweep of
  `--max-batched-tokens` at 1024, 2048, and 4096 on an L4 at 16 requests with 2k to 8k prompts,
  reading the time between tokens beside the time to the first: a larger chunk delays every
  stream that rides in it.  No code.  Row 5-347.
- **The batched prompt-attention kernel on CUDA exists for head widths 64 and 128 only**
  (`src/cuda/cu_model.c:7055`); a model with another width runs its prompt rows through the
  one-row kernel.  infire compiles its kernels per model shape at start-up, which is what
  showed the question.  List the supported models whose head width is neither, and add an
  instantiation for each width found.  Row 5-346.
- **Random padding on streamed events.**  infire adds a field of 0 to 49 random characters to
  every server-sent event, so that packet sizes on an encrypted stream do not reveal token
  lengths (`infire-server/src/sse.rs:5-33`).  davros has no such option.  About ten lines in
  the stream writer, off by default; it matters to a server reached over TLS by third
  parties.  Row 3-167.
- **Stacking the FFN's gate and up weights** into one GEMM, as infire does.  Not taken: davros
  measured fused QKV and gate-up GEMMs on an L4 and did not ship them (ROADMAP 5.5, row 5-207).
- **Memset nodes in a captured graph** run on the copy engine and stalled the next node in
  infire ("100+ us", their number).  davros queues two a layer for Qwen4.  One `nsys` look.
- **A 4-bit expert GEMM layout** in tensor-core fragment order with flat scales, and a compact
  task grid built on the device.  It applies to the routed experts' prompt path, which runs
  davros's own quantized GEMM; dense prompt rows run cuBLASLt on F16 copies and would not
  change.  The repack changes bits and costs 11% more bytes.  With the MoE rows, after an
  `ncu` run shows that kernel bound by loads.
- **Microbenchmarks use incompressible inputs and a working set larger than the L2 cache**, or
  say the number is a cache-resident one.  Into the benchmarking rules.
- **`kv_need` charges one position too many** under reserve (`prompt + max_tokens` where the
  session runs one step fewer).  With row 3-163.

## 3. What not to take, and why

- **FP8 KV.**  infire stores unscaled E4M3 for the MLA latent only and publishes no quality or
  speed number.  davros's 8-bit codes with a scale are within 6% of that size and already run in
  every kernel.  FP8 and FP4 kernels and checkpoints (ROADMAP 5.15) keep their place after v1.
- **The Hopper kernels** (WGMMA, TMA, thread-block clusters): nothing in infire's attention,
  expert, or sampling kernels loads on a T4, A10G, L4, or RTX card.
- **Peer-mapped all-reduce, multicast memory, Lamport mailboxes**: they need peer access or an
  NVLink switch.  Revisit with multi-host tensor parallel (ROADMAP 5.6) for such hosts; build
  the two-shot pull first.
- **Sampling wholly on the device**: it gives up logprobs and grammar.  Section 1.1 is the form
  that keeps them.  infire's own pick rule returns the token one rank before the inverse-CDF
  token, by reading; it is not a reference.
- **Two steps in flight** (the next step queued before this one's tokens are read): davros
  measured the idle it would recover at 2.4% of the time per token at 16 requests on one GPU.
- **Run-time compilation of kernels per model shape** (infire's NVRTC crate): davros compiles
  ahead of time for three architectures and specialises Vulkan shaders by constants; no missing
  specialisation was found.
- **Prompt attention grouped by KV head.**  A first reading said davros stages each K and V
  tile once a query head where infire stages it once a KV head.  The reader retracted it on its
  own cite check: a davros block serves 64 rows of one head behind one stream of tiles, an
  infire block 56 to 64 (token, head) pairs; the traffic is the same.
- **Reserve as the default admission.**  It is samir-vllm's only rule and davros's
  `--admission reserve`.  The default (start on the prompt's blocks, grow, preempt the newest by
  recompute) serves more requests at once; reserve stays the choice for a server that must never
  pause a running request.
- **64-token pages, a block table a layer, serial prefill**: known trades or teaching
  simplifications.

## 4. What the two repositories do not do that davros does

Neither has a prefix cache, a disk KV store, grammar or JSON-schema output, tool calls,
logprobs, quantized dense weights, a CPU path, a second GPU vendor, or more than three model
families.  infire's token channel to a slow client is unbounded where davros cancels a request
whose unsent backlog passes 1 MiB.  None of the items above trades any of that away.
