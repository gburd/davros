# Design: the GPU part's KV in blocks (row 3-13; ROADMAP 3.3, 5.4)

Written 2026-11-17 as a design only; brought up to master's shapes 2026-12-21 (master 7ac145eef)
for the build on `wip/w9-gpupaged`.

## The problem

A device part allocates its KV for every slot at the full context when it is created
(`vk_model_create_split`: `n_slots x pos_elems x max_seq` elements for K and again for V, F16,
F32 or 8-bit; `cu_model.c` `alloc_buffers`: the same, F16 or 8-bit), where `pos_elems` is the
KV elements of one position over the part's layers (each layer's KV heads x its head width;
Gemma 4's layers differ, Qwen3.5's linear layers and a layer that reads another's KV count 0).
The planner reserves exactly that before it decides how many layers the GPU holds
(`device_setup.c` `gpu_layers_fit`, `device_part_ctx`, `moe_split_fit`). The CPU-only server
has sized its KV by the tokens actually held since 2026-11-17 (`kv_cache/kv_pool`, 16-position
blocks taken as a sequence grows, given back when it ends, preemption when the pool runs dry),
but `batch_core_paged()` is off whenever there are parts, so a `--parallel 16 --ctx-size 2048`
server reserves 16 x 2048 positions per GPU layer even when its requests hold a few hundred
positions each, and an all-GPU server cuts the context per request to fit `--parallel` whole
contexts in VRAM.

Every layer the GPU gives up for KV goes to the CPU, and on floki the CPU's layers bound the
step (7B at 16 rows: CPU 28-50 ms a layer, GPU about 1). So VRAM spent on KV that nobody uses
lengthens the pipeline's slow stage.

## Numbers for Qwen2.5-7B Q8_0 on floki's RTX 3070 Ti

These are the 2026-11-17 estimates that motivated the row; the measurements at the end replace
them.

Inputs (measured or read from the model): 28 layers; dim 3584, 4 KV heads of 128 (kv_dim 512);
the GGUF is 8.10 GB, about 0.289 GB a layer by `device_setup`'s estimate (0.248 GB of Q8_0
projections by shape); KV 2 x 512 x 2 B = 2 KiB per position per layer (F16); the planner's
room is 85% of 8.6 GB = 7.31 GB; a split's GPU part also holds the classifier (estimated
vocab x dim x 2 B = 1.09 GB).

GPU layers that fit, by `gpu_layers_fit`'s arithmetic (and what floki's auto picked, f75f5f4):

| KV reserved | 1 x 1024 | 4 x 1024 | 16 x 1024 | 16 x 2048 | none (weights only) |
|---|---|---|---|---|---|
| GPU layers | 21 (picked 21) | 20 (picked 20) | 19 (picked 19) | 17 | 21 |

The weights bound the GPU at 21 layers: KV is what takes it from 21 to 19 at 16 x 1024, and to
17 at 16 x 2048. With KV sized for the tokens held (16 requests of 256 positions: 4096
positions, 8 MiB a layer), the bound is 20 at c16 and stays 20 to 21 at any context the pool
does not fill. So paged GPU KV is worth **1 to 2 layers at 1024 positions per request, 4 at
2048**, never more than 21 for this model on this GPU.

What a layer is worth: the pipeline step is max(cpu(n - g), gpu(g)), CPU-bound here. At 16 rows
(probe, quiet floki, 2026-11-16) the CPU part takes about 28 ms a layer: 9 CPU layers 252 ms,
7 layers 196 ms (2 more on the GPU), so the c16 step falls about 22% and tok/s rises about 28%
(31.4 tok/s measured at 19 GPU layers -> about 40 predicted at 21). At 2048 positions per
request the gain is 11 -> 7 CPU layers, about 36% shorter steps. It does not make the GPU busy:
the GPU part stays at about 1 ms a layer, so it idles for most of a 196 ms CPU stage either way.
The 80%-busy goal needs a model whose CPU share is small, or a faster CPU stage (the MoE split,
or the CPU's attention overlapped with its FFN), not more GPU layers.

## The change in one paragraph

Every Vulkan and CUDA part keeps its KV in blocks of 16 positions, and the batch core hands
out the block ids. The host's `KvPool` (the CPU server's allocator, its refcounts, free lists
and block prefix cache) becomes the one allocator for all parts of a server; each part holds
the storage for the same block ids over its own layers, and each step carries the block table
of every row's sequence. A part made without a pool (an older host, the probes, data mode)
gets the same blocked layout with a fixed table: slot s owns blocks
`[s x max_blocks, (s + 1) x max_blocks)`, which is today's contiguous cache relabelled. So
there is one layout and one set of kernels; the old per-slot layout goes away.

## The backend ABI (DV_ABI_PAGED_KV)

`include/backend/backend.h`, `DV_BACKEND_ABI` -> `DV_ABI_PAGED_KV` (the next number; code names
the constant only). Three additions, each at the end of its struct:

- `DvPartSpec.kv_blocks`: the blocks of `DV_KV_BLOCK` (16) positions the part holds over its
  layers, shared by all its slots; 0 asks for today's capacity, `n_slots x ceil(max_seq / 16)`
  blocks with the fixed table. The request may be refused: a part that cannot page (below)
  makes the fixed-table cache and says so through the next op.
- `DvBackendOps.kv_blocks(const DvPart *)`: the blocks the part holds when it pages, 0 when it
  keeps the fixed table. NULL (an older module): 0. The batch core pages only when every part
  answers non-zero.
- `DvStep.table`: `[n]` pointers, row r's sequence's block table (position p's block id at
  `table[r][p / 16]`, entries valid up to `pos[r] / 16`); rows of one sequence share one
  pointer. NULL: the fixed table of `slot[r]`. The host sends it only to a part whose
  `kv_blocks` was non-zero. The tables are the host's (`Slot.table`), read during `begin` and
  never kept: a part copies the entries it needs into its own step buffer, as it copies `pos`.

`slot` stays in the step for every per-sequence state that is not KV (Gated DeltaNet's state,
Qwen4's indexer keys, the draft undo's records): a paged part still has `n_slots` slots, and
only its KV moves into blocks. `kv_bytes_per_pos` is unchanged; a block costs
`16 x kv_bytes_per_pos` and the planner multiplies by blocks instead of slots x context.
`part_fixed_bytes` keeps counting everything but KV.

A module reads `spec->kv_blocks` and `st->table` only when the host's ABI
(`DvHost.abi`) is at least `DV_ABI_PAGED_KV`, as `cu_model.c` reads `DV_ABI_RUN_PAR`'s field.
The block size is a constant of the ABI, not a field: the kernels index blocks with a shift
and a mask, and the CPU pool's default is the same 16 (`BATCH_CORE_KV_BLOCK_DEFAULT`); a server
with parts refuses another `kv_block_size`.

## The batch core as a block allocator with parts

`src/engine/batch_core.c`. `batch_core_paged()` gains the parts case: with parts it is on when
every part's `kv_blocks` op answers non-zero, the server has one route (not data mode), and the
model is not Mamba or Nemotron-H (as without parts). What runs as on the CPU-only server:
`pool_create` (sized by `kv_budget_tokens`, below), `slot_attach`'s tables, `slot_grow` at each
planned row, `plan_blocks` and its preemption, `spec_blocks` for draft rows, the block release
at a job's end, admission by estimate. What differs:

- Storage. With no CPU part the pool holds no KV: `KvPoolSpec` gets a `no_storage` flag that
  makes `kv_pool_create_shaped` skip `pool_storage` and leave `k`, `v`, `kq`, `vq` NULL (the
  refcounts, lists and prefix-cache arrays are made as now). With a CPU part the host pool is
  still storage-free: the CPU part keeps its own (next section), so no host RAM goes to the
  GPU's layers.
- Slots. The slots' RunStates keep no KV of their own either way (`slot_attach`, as now); the
  engine's exclusive slot 0 path is not used with parts.
- Size. The pool has as many blocks as the part with the fewest (`pool_create` asks each
  part's `kv_blocks` op), for positions up to the parts' context (`cfg->seq_len`, which
  `device_setup` cuts to it, not the slots' own `max_seq_len`). Every part holds those ids.
- The step. `stage_begin` sets `DvStep.table` to `[rows]` pointers, `gr->row_table[r] =
  bc->slots[gr->row_slot[r]].table`, filled where `plan` fills `part_slot`.
- What a part saw. A block id is reused only after its refcount drops to 0, and a released
  block's KV is rewritten before it is read, so a part needs no invalidation. With two groups
  (the layer pipeline) both groups' steps take blocks from one pool on the boundary thread,
  which already serialises `plan`.
- `kv_committed`. The loop that sets every slot's `kv_committed` to `max_seq` with parts
  (batch_core.c, end of `batch_core_create`) stays for the contiguous case only.

## The CPU part on a KvPool over its layer range

`src/backend/cpu_backend.c`. With `spec->kv_blocks > 0`, `cpu_part_create` makes one `KvPool`
over the part's layers in place of `n_slots` contiguous caches: `kv_pool_create_shaped` with
`n_blocks = kv_blocks`, block size 16, the part's KV type, and the part's shape (its `p->cfg`
holds `n_layers = l1 - l0` for a generic-cache part; a Qwen3 wide-head part takes
`kv_pool_shape_for`'s shape over all of `cfg`'s layers, as the batch core's pool does, since
its caches are indexed by absolute layer). The pool's refcounts and prefix cache go unused: the
host's pool decides which ids are live. Each slot's RunState is made without KV
(`run_state_alloc_ex(..., true)`), and `cpu_begin` attaches row r's state to the step's table
(`kv_pool_attach(&p->pool, p->row_state[r], s->table[r])`) before the forward, so `kv_row()`
reads block `table[pos >> 4]`, as on the CPU-only server. The attach only sets three fields,
so doing it per row per step costs nothing measurable.

`cpu_kv_bytes_per_pos` is unchanged, and `cpu_part_memory` counts
`kv_blocks x 16 x kv_bytes_per_pos` in place of `n_slots x max_seq x` the same. The CPU part's
`kv_blocks` op answers `p->pool.n_blocks`, or 0 for a part of the fixed layout.
`cpu_kv_read` and `cpu_kv_write` go through `kv_row()` already; a paged part takes the
slot's table from the last step that ran it (see KV I/O below).

## The device block layout (Vulkan and CUDA)

Today a slot's region holds `pos_elems x max_seq` elements: layer l's head h starts at element
`(slot x pos_elems + kv_ofs[l] + h x hd) x max_seq`, and inside a head region Vulkan keeps K as
`[hd / 4][max_seq][4]` (a thread per position reads consecutive words) and V as
`[max_seq][hd]`; CUDA keeps both as `[max_seq][hd]`. 8-bit KV adds an F16 scale per 32 elements
at element offset / 16 (Vulkan: `[(h, block of 32)][pos]` for K, `[(h, pos)][block]` for V;
CUDA: offset / 32).

The block layout is that formula with the slot replaced by the block and `max_seq` by 16:

    head base(b, l, h) = (b x pos_elems + kv_ofs[l] + h x hd[l]) x 16
    K (Vulkan)  base + (d / 4) x 64 + (p % 16) x 4 + d % 4      V  base + (p % 16) x hd + d
    K, V (CUDA) base + (p % 16) x hd + d

with `b = table[p / 16]`. A block is `pos_elems x 16` elements of K and as many of V (plus
scales), every layer of the part for 16 positions: one allocation, one table for all layers,
and the per-layer offsets (`kv_ofs`) and per-layer widths (Gemma 4's 256/512, Qwen3.5's 0 for
a linear layer, 0 for a layer that reads another layer's KV) carry over as they are. The fixed
table gives slot s's position p the block `s x max_blocks + p / 16`, so a part with
`kv_blocks = 0` holds exactly today's bytes (`max_seq` rounded up to 16).

K inside a block keeps the transposed `[hd / 4][16][4]` order on Vulkan: within one block a
thread per position still reads consecutive 16-byte words, and a head's 16 positions are
`hd x 16` elements (1 KiB at hd 64, F16), so a 32- or 64-position tile reads 2 to 4 blocks of
whole cache lines. 8-bit scales keep the same rule (`element offset / 16` for a block's K and
V), so the scale arrays are indexed from the same base.

MLA (w9-gpufam6, the CPU's absorbed form on the device): one latent row of
`kv_lora_rank + qk_rope_dim` (576 for DeepSeek-V2/V3) per position per layer, read as both K
and V. In this layout that is a layer with `nk = 1`, `hd = 576` and no V array: `pos_elems`
counts 576 per MLA layer, the V buffer is not made (`v` NULL, as the CPU pool's `k_only`),
`kv_bytes_per_pos` counts K only, and a kernel reading V reads the first `kv_lora_rank`
elements of the K row (the latent), so the same `base(b, l, 0)` serves both. 576 is a multiple
of 4 and of 32, so the transposed K order and 8-bit blocks hold. Nothing in the table or the
block size depends on the head width.

## The kernels that read or write KV

Every kernel that reads or writes KV changes the same way: the per-slot `base` becomes a
per-block `base` computed from the row's table entry, and the position inside the head region
becomes `p % 16`. The kernels take the step's tables where they took `slot` (the KV kernels
need no slot), so `PKv`, `PAttn` and `PAttnSel` keep their sizes (`PAttn` is exactly the 128
bytes every Vulkan device takes). The tables are one region (`stage_tables` in both
modules): an int per row, row r's offset from r to its entries, then each sequence's entries,
so position t of row r is in block `T[r + T[r] + t / 16]`. The offset is relative to the row
because Vulkan's MoE split records a segment of rows with the row pointers moved by its first
row (`forward_groups`), and the lookup still lands on the row's own entries. Rows of one
sequence share entries. Vulkan keeps the region in the host-visible meta buffer after the row
map; CUDA in a pinned `tbl_h` that `record_in` copies to `tbl_d` beside the meta (a size that
depends on the row count only), so neither the Vulkan command-buffer key (`step_key`) nor a
CUDA graph changes with the tables' contents: the kernels read them at run time, as `pos`.
A kernel looks up only positions up to the row's own (entries past `pos / 16` are not
written), so a tile's lanes past the context read a valid entry or none.

- `kv_store` (Vulkan `kv_store.comp`, CUDA `kv_store_kernel` / `kv_store_q8_kernel`): one table
  read per row, then the block formula. MLA writes K only.
- Decode attention (Vulkan `attn.comp`, `attn_gqa.comp`; CUDA `attn_kernel` for head widths
  64, 128, 256 and 512 and up to 8 query heads per KV head): the loop over positions keeps its
  tiles (Vulkan 256 / 128 positions; CUDA a warp per 32 positions); a thread looks up
  `table[t >> 4]` for its position, a load that hits L1 for 15 of every 16 positions. Split-K
  (`attn_gqa`'s chunks, CUDA's `n_split`) is unchanged: each position looks up its own
  block, so a chunk may start inside one, and the chunk count stays a function of the row
  count and context only.
- Prompt attention (Vulkan `attn_rows.comp`, QB 16 rows by TK 32 positions; CUDA
  `attn_rows_kernel`, the tensor-core kernel for head widths 64 and 128): a 32-position K/V
  tile is two blocks; the tile loader takes the two ids once and the rest is as now. The split
  chunk (`ROWS_CHUNK`, 512) is a multiple of 16 already.
- Gemma 4's 512-wide global heads: no kernel-specific change; `hd[l]` already enters the base
  per layer, and a 512 x 16 F16 head block is 16 KiB.
- Sliding windows (`window`, `t_lo`): the window is in positions and reads `[t_lo, n_ctx)`
  through the table like any range. The pool keeps a sliding layer's blocks for the whole
  sequence (as the CPU pool does); freeing blocks behind the window is a later row.
- Sinks (GPT-OSS): a logit per head, not KV: unchanged.
- Qwen4's sparse attention (`attn_sel.comp`, CUDA `attn_sel_kernel`): the picked cells are
  positions, looked up through the table per cell. The indexer's own keys stay per slot (next
  section).
- KV I/O (`head_base` in vk_model.c, `kv_read`/`kv_write` in both modules): per position
  through the slot's table (below).

MLA's kernels (`attn_mla.comp`, CUDA `attn_mla_kernel`, and `kv_store` with no V buffer) take
`base(b, l, 0)` for the latent row of each position's block and read V from it, as they read it
from the slot's region before: one row is K and V, so the block holds one view of it.

## What stays contiguous, and why

Only KV that grows with the context goes into blocks. Per-sequence state of fixed size stays in
the part's `n_slots` slot regions, indexed by `DvStep.slot` as now:

- Qwen3.5/3.6 and Qwen4's Gated DeltaNet state (`rs`, `cs`: one recurrent matrix and conv
  ring per linear layer per slot) and Mamba's: their size does not depend on the position,
  so a block gains nothing; their full-attention layers' KV does go into blocks.
- The draft undo's snapshots and records (5-260, `seq_arm` / `seq_settle`): they copy the
  recurrent state of the armed slots only, never KV (attention KV past a rejected draft is
  overwritten by the next step, as now), so they are unchanged.
- Qwen4's sparse-attention indexer keys (`qsa_raw [slot][max_seq][d]`, `qsa_pool`): they
  grow with the context, but the CPU keeps them per slot too (`RunState.q4_qsa`), they are
  `qsa_dim` floats a position on the indexer layers only, and their pooled blocks use the
  model's compress ratio, not 16. They stay per slot here; paging them is a proposed row.
- Nemotron-H and Mamba models: no paging with or without parts (`batch_core_paged`), as now.
- Tensor-parallel parts (`part_create_tp`): each rank holds a share of the KV heads; their
  `kv_blocks` op answers 0 in this change, so a TP server keeps the fixed table (proposed
  row: page TP parts, a per-rank pool of the same ids).
- `--isolate-engine` runs the whole engine (its parts and batch core) in the engine process,
  so it pages as an in-process server does.

## The planner

`src/cli/device_setup.c`, the planner functions only. Paging must never make a start worse than
the contiguous part on the same flags, so the planner keeps the contiguous part's choices and
spends only what is left over:

- Layers: `gpu_layers_fit` and `moe_split_fit` count `slots x ctx x kv_bytes_per_pos` as before,
  so a paged server puts the same layers on the GPU as the contiguous one would.
- Reservation: `gpu_kv_plan` takes the contiguous part's context per request (`device_part_ctx`)
  and reserves `slots x` that context in blocks, so every request the contiguous server admitted
  at once is admitted at once. When the part sized for the whole asked context still fits beside
  that reservation, it serves the whole context (a request may then grow past the contiguous
  cut, into blocks nobody holds); otherwise the contiguous cut stands.
- Blocks: `kv_blocks_for` gives the part what its room leaves after its other bytes, at least
  the reservation and at most every request's whole context; a CPU part holds as many, capped by
  its KV budget (`--kv-ram-fraction`), and the pool has the fewest any part holds.
- Where the contiguous part does not fit at all, or would cut a `--ctx-size` the user gave (the
  start is then refused), the paged part reserves only `kv_floor`: one whole context and
  `DEVICE_CTX_STEP` (256) positions for every request. That is the start paging adds: it serves,
  and a request that finds no free block waits (admission by estimate) or preempts the newest
  job (`plan_blocks`), as on the CPU-only server.

Spending the left-over VRAM on more GPU layers instead of more blocks is a choice for the
placement's cost model (a layer against requests admitted at once), which does not weigh it yet:
the 2026-12-22 floki run with a floor-only reservation put 24 layers on the GPU in place of 22 and
gained 21 % c16 throughput but doubled the median time to first token. A proposed row.

When the server does not page (a module or part that answers `kv_blocks` 0, data mode, TP,
`--kv-disk-dir`), every function keeps today's arithmetic (`device_paged`
decides it before the fit). A paged start prints `[GPU] KV in blocks: N blocks of 16
positions (...)`.

Auto with a model that fits the GPU whole (`plan_fit`) makes the part paged, as
`--placement single` does, and probes that part: the probe's decode steps name block `s` for
slot `s`, and data's prompt step takes one sequence in blocks 0 to 3. When the choice is the
GPU alone the part stays, so the default start has `--placement single`'s capacity. When it is
data, whose routes keep each slot's context, `serve_data` frees the part and makes it again
with the fixed table at the context `device_part_ctx` gives (`gpu_part_as`): a second upload
of the weights, on the start that probes (1.2 to 4.6 s on a UHD 630 with a 0.6B and a 1.7B
model). A later start reads the cached pick before it makes the part (`fit_cached_pick`) and
makes the fixed one at once; if the GPU alone then serves after all (the CPU's copy does not
fit its KV budget or the RAM left), the part is made again paged. Where the fixed table does
not hold the context the start asks (it fits nowhere, or it would cut a `--ctx-size` the user
gave), data is not a choice for that start and the better device alone serves
(`placement_drop_data`); the cached decision keeps what was measured. The probe's step times on a paged part equal the fixed
part's (A10G, Qwen3-4B Q8_0: 10.7 / 19.0 ms at 1 and 16 rows on CUDA and 11.0 / 18.4 ms on
Vulkan, both ways), so the placement cache's entries keep their meaning and their tag.

## Preemption, admission and the undo snapshots

Preemption with parts is the CPU-only server's: `plan_blocks` takes the newest-admitted
running job's blocks when a row finds none free, and the preempted job recomputes its prompt
(and the text it generated) when it is admitted again, on whatever parts the step runs. A
part sees nothing of it: the victim's slot simply stops appearing in steps, and its block ids
turn up later in another row's table. With two groups (the layer pipeline) a victim can be in
the other group's step in flight. The boundary thread plans only its own group's rows, so
`newest_running` already skips jobs of the other group; a block freed by a job whose step is
in flight would be wrong, and the same restriction keeps that from happening.

Admission: `batch_core_admission` reports the pool's policy with parts too, so
`--admission estimate` (the default for a paged server) admits on the estimate and
`--admission reserve` admits only when the pool can hold the whole request. The refusal
"--admission estimate: --device parts keep their own KV" stays for the servers that do not
page.

Draft rows (`--spec`, MTP): `spec_blocks` takes blocks for drafts only while a block stays free
for every running job's next row, as now. A rejected draft's KV in a block is overwritten by
the next step; the recurrent state's undo (5-260, `seq_arm` / `seq_settle`) is per slot and
unchanged.

## Data mode and the expert split

Data mode (`--placement data`, `routes > 1`): the CPU's route and the GPU's each hold the whole
model for their own slot range, each with its own KV, and a request never moves between them.
One pool would hand a block id to a CPU-route request that the GPU part also holds storage for,
wasting it, and a block's KV is valid on one route only. Paging data mode needs one allocator
per route (two pools, each with its route's parts' blocks), which this change does not build:
data mode keeps the fixed table on both routes, as `batch_core_paged` decides (proposed row).

The MoE split (`--n-cpu-moe`, `--cpu-moe`; one GPU part of every layer whose routed experts run
on the host through `DvHostFfn`): attention and its KV are the part's, the host computes only
expert FFNs, so it pages as a whole-on-GPU part does: `moe_split_fit` counts the floor (above)
in place of `slots x ctx`, and the VRAM it saves goes to more layers' experts on the GPU. The
Vulkan split's streamed step (`record_streamed`, the rows split into chunks around the host's
FFN) and the two-group overlap probe (`overlap_probe`) read KV through the same kernels, so
they need nothing else. The probes run with a part of its own (one slot, 64 to 256 positions)
that keeps the fixed table.

## The prefix cache with parts

The block prefix cache (`slot_register_blocks` after a step, `slot_match_blocks` at a job's
start) maps a chain of full blocks of tokens to block ids. A hit hands the matched ids to the
new job's table and its prompt skips those positions. That is correct only when the matched
blocks hold the KV of those tokens on every part that will read them, which holds when every
part ran every step that wrote the block. Then the KV each part holds for a block id is the
KV of the block's tokens over that part's layers:

- A layer split (CPU part then GPU part, or one part of every layer, or the MoE split): every
  row of every step runs through all the parts in layer order, so every part wrote every
  block. The cache is on.
- Data mode: a request's blocks are written by its route only. It does not page in this
  change, so the cache stays off, as now.
- A step that failed on some part (device lost, `stage_failed`): its jobs end, and
  `slot_register_blocks` runs only for a step that completed (the batch core's existing rule:
  `err == TN_OK`), so a block one part never wrote is never registered.
- Results must not depend on which engine wrote a block: blocks are registered under the
  request's `KvKey`, whose `dev` names the parts' modules, devices and KV types
  (`api_parts_kv_key`), so a block written on one device configuration is not matched by a
  server with another (the disk checkpoints already rely on it).

So with parts the cache is on exactly when the server pages (one route, every part's
`kv_blocks` non-zero), the request may use the cache (`job_cache`: not recurrent, not a
prefill-device job), and `--prompt-cache-mb` is not 0; recurrent models (Qwen3.5/Qwen4) stay
off, since a block hit cannot restore their per-slot state. A hit's text is the same as a miss's
only up to the GPU's batch-variance (a prompt computed in one chunk and a prompt resumed after
a cached prefix take different kernels); the e2e check compares greedy text, as the CPU's
cache tests do. On CUDA (and HIP) a hit gives a miss's bits (rows 3-164, 3-172): a row that wants
logits (a decode row, a prompt's last row) runs on other kernels there than a prompt row that wants
none, so no later request gets such a row's KV (`dv_keeps_prompt_rows`, `Slot.canon`): blocks are
registered, and a slot's own tail or contiguous context kept, up to the first of them. The next
turn computes the previous reply again as prompt rows, which are then cached for the turn after it.
A MoE split keeps every row, as Vulkan does: its prompt steps run the experts on the GPU from a row
count on (256 by default) and on the CPU below it, so a hit that shortens a step changes bits
whatever the cache holds (row 5-361).

A hit reuses at most `n_known - min_tail` positions (`reuse_limit`: two prompt rows stay on
device parts, row 5-290), so every row the job computes lies past its cached blocks and no
step writes a registered block, which other slots may read; the core counts any that does
(`batch_core_cached_writes`). Whole blocks alone would reuse less than the per-slot server
did wherever the match ends inside a block (a chat template's 8 shared tokens, a repeat of
16k + 1 tokens), so on parts that all have `kv_block_copy` (CPU, Vulkan, CUDA) the match goes
on inside the next block (`slot_match_partial`):

- The slot's own last partial block: a job that ends mid-block leaves that block private and
  unregistered (a partial block is never registered), at the back of the free list
  (`kv_pool_unref_last`), and the slot records it (`Slot.tail_*`), unless some part has still
  to make its copy of it (below; row 3-184). The slot's next job takes
  it back (`kv_pool_reclaim`) when its chain still ends at the same parent generation and its
  tokens still begin the same way: no copy, the rows are as the old job left them.
- Else copy-on-write: the registered child of the chain that shares the most of the next
  tokens (`kv_pool_longest_child`) is held, a fresh block is taken, and before the job's first
  step on each part that part copies the cached block's rows into it (`Slot.cow_*`,
  `cow_copies` in `stage_begin`); the job writes past the matched rows in its copy, and the
  hold ends after the step. The cached block stays registered and findable.

A prefill device's job and a disk fetch reuse whole blocks only.

## KV I/O (disk checkpoints, kv_read / kv_write)

`kv_read` and `kv_write` (ABI `DV_ABI_KV_IO`) move a slot's KV for positions `[p0, p1)`; the
batch core uses them for `--kv-disk-dir` checkpoints with parts (`slot_load_parts`,
`kvio_save`). They name a slot, not a table, and with paging a slot's blocks are the host's to
know. Rather than widen those ops in this change, a server with parts and `--kv-disk-dir` does
not page: it keeps the fixed table, where slot s's positions are blocks
`s x max_blocks + p / 16`, so both modules' `kv_read` / `kv_write` (vk_model.c `head_base`,
cu_model.c's copy loops) walk the fixed table and keep working, and the CPU part's go through
`kv_row()`. The disk checkpoints keep their byte order (`DvKvIo`: per position, per layer, K
then V), so a checkpoint written by master's contiguous parts loads into the blocked ones and
the other way round: the order is the API, not the device layout. Paging with disk
checkpoints (a table argument to `kv_read` / `kv_write`, and the host pool's demotion of
evicted blocks, row 3-62, for device parts) is a proposed row.

## Costs and risks

- Table reads. A decode thread reads one table entry per position it scores, from a table of
  `max_seq / 16` ints that stays in L1 across the row's tiles; next to the `hd / 4` vector loads
  of K (16 at hd 64) and the same of V per position it is expected to be within the A/A noise.
  The CPU's paged attention measured equal to contiguous (2026-11-17). It is measured before
  READY: the c1 decode of a whole-on-GPU 7B and a 2048-position context (where a step is mostly
  attention), master against the branch, 6 interleaved rounds after an A/A; a slowdown beyond
  the A/A is a bug to fix, not a cost to ship.
- Locality. A sequence's blocks are scattered in VRAM; each block is `pos_elems x 16` elements
  (one layer's head of 16 positions is `hd x 16` contiguous elements: 2 KiB F16 at hd 64), so a
  tile still reads whole cache lines. What is lost is DRAM page locality across blocks, which
  the decode kernels never had within a tile of 256 positions either.
- Batch invariance. Blocks change addresses, not arithmetic: a row's attention sums the same
  products in the same order as before (split-K chunks are whole blocks, and their count stays
  a function of the context and row count). Greedy text with paging equals the fixed table's
  for the same steps; the tests check logits bit-equal.
- Device memory. A paged part's KV is one allocation sized at start, as now; nothing grows at
  run time, so a server never fails a step for VRAM it planned for.
- Old modules. A module of an earlier ABI gets no `kv_blocks` and no table: its parts keep the
  fixed table, and the server does not page; nothing else changes for it.

## Tests

Each with a plant (the old code put back after the line under test, each check failing on its
own):

- `test_vk_model` and `test_cu_model`: one part made paged and one with the fixed table, the
  same rows through both (block ids shuffled, so a sequence's blocks are not in order; one
  sequence crossing several blocks; rows of different lengths in one step; a prompt chunk and
  decode rows together; split-K on; a 512-wide head where the test model has one): logits
  bit-equal. Plants: the store's block from the slot instead of the table; a tile reading
  block `t >> 4` of the wrong row.
- `test_batch_core_*` with fake parts (a fake module that records each step's table): every
  row's table covers its position, rows of one sequence share a table, a freed block is
  handed to another sequence only after the step that last used it ended, and preemption with
  parts gives the victim's blocks to the other job and recomputes the victim later. Plant:
  `stage_begin` without the table.
- `test_batch_core` refusals: data mode, `--kv-disk-dir`, a module without `kv_blocks` keep the
  fixed table.
- `e2e_gpu_split` and `e2e_moe_split` at `--parallel 16 --ctx-size 2048`: the `[GPU] layers`
  line holds more layers than master's, and the greedy replies equal master's. Plant: the
  planner's old `slots x ctx` term.
- The prefix cache on a device server: a second request sharing a long prefix reports cached
  tokens (`usage.prompt_tokens_details.cached_tokens`) and its greedy text equals the first
  run's. Plant: registration with parts turned back off.
- `tests/e2e_models.sh` and the golden checks on a VULKAN=1 and a CUDA=1 build (5-93: Vulkan
  and CUDA greedy text equal to the CPU's on one model).

## Measurements

`docs/reports/gpu-paged-kv-2026-12-22.md` has the runs, their environment and verdicts. In short:
on thor's RTX PRO 4000 (Qwen3-30B-A3B whole, 16 x 3072, the same blocks both arms) decode is
within the A/A at 1 and 4 clients and 4 % faster at 16 with a shorter time to first token; on an
A10G the CUDA and Vulkan parts are within or near the A/A with drafting off. The same card that
master caps at 16 x 3328 starts 16 x 16384 and 4 x 32768, and Gemma 4 31B goes from 4 x 1280 to
4 x 4096. attn_kernel reads a tile's two block ids once a tile, a tile ahead: a lookup per
position cost 2.5 % of a c1 decode step on thor.
