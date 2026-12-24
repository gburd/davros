# Sliding-window layers' KV on the GPU held to the window (row 5-274)

Built on the device parts' KV blocks (docs/design/gpu-paged-kv.md, row 3-13).

## 1. The problem in numbers, and the CPU's own answer today

Gemma 4 31B (GGUF header, unsloth Q4_K_M): 60 layers, every 6th global (10 global, 50 sliding,
window 1024).  A sliding layer keeps 16 KV heads of 256, a global one 4 heads of 512.  So a
position's KV elements are 50 x 4096 = 204800 sliding and 10 x 2048 = 20480 global: the sliding
layers are 91 % of the KV.  F16, K and V: 819200 sliding bytes and 81920 global bytes a position.

| slots x ctx | today (every layer at ctx) | this design (section 7's formula) |
|---|---|---|
| 4 x 1280 | 4.61 GB | 4.51 GB |
| 4 x 2048 | 7.38 GB | 4.76 GB |
| 4 x 4096 | 14.76 GB | 5.43 GB |
| 8 x 2048 | 14.76 GB | 9.10 GB |
| 1 x 32768 | 29.53 GB | 4.02 GB |

(KV only, F16; this design holds a request's sliding layers at `min(ctx, window + 64 + 16)`
positions plus one 512-row prompt chunk for the step in flight.)
(w9-p0ev's F6 quoted 5.3 against 4.2 GB at 4 x 2048 from a 2688-element row; the header gives
the per-layer widths above.  Either way thor's 24 GB card, with 18.3 GB of weights, runs out
between 1280 and 2048 today.)  llama.cpp keeps a sliding layer's cache at
`min(ctx, n_swa x n_seq + n_ubatch)` cells padded to 256 (llama-kv-cache-iswa.cpp:73): a ring
per sequence of the window plus one ubatch.

The CPU today: the generic RunState cache and the batch core's KvPool hold every layer at the
whole context (attention.c's `sw` ring is a different, whole-model sliding window over every
layer, used only by the CPU's low-RAM tier).  Only Inkling 2 (inkling2.c) keeps a sliding slot
at `n_swa + INK_RING_MARGIN` rows, as a ring indexed by position mod ring, with prompt calls run
in waves of at most INK_RING_MARGIN rows so a row's window is never overwritten by a later row
of the same call.  That is the constraint any scheme has: a step's rows must find the window
before each of them, so storage must cover `window + rows of the step` positions.

## 2. The choice: two block kinds on 3-13's blocks

Each device part's KV becomes two block arrays, one per layer kind.  Full-layer blocks hold
the part's global (non-sliding) layers for 16 positions; sliding blocks hold its sliding
layers for 16 positions.  Each kind has its own `pos_elems` (elements of that kind's layers a
position), its own block count and its own table per sequence.  A layer's kind picks the array,
the table and the `pos_elems` its kernels take; `kv_ofs` counts within its kind.  The host
keeps a second KvPool for sliding blocks, and after each step gives a sequence's sliding blocks
below its window back to the pool, setting their table entries to -1.

Why not a ring: every KV kernel already looks a block
up per position and a sliding layer reads only `[t_lo, n_ctx)`; a ring would be a second
layout (position mod ring) that kv_store, attn, attn_gqa, attn_rows, attn_sel, kv_io and the
planner would all carry beside the block one, and it would need the prompt-wave rule inside the
modules.  With blocks the wave rule is the host's: it simply does not release a block a row
of the coming step still needs, and the step's size is not limited by storage at all (a prompt
chunk of 512 rows takes as many sliding blocks as it needs, and gives them back after).

A model without sliding layers, or a part with only one kind, has one kind: nothing changes.
A model whose every layer slides (Mistral v0.1, swa_pattern 0) has only sliding blocks.

## 3. The ABI (backend.h, DV_ABI_SWA_BLOCKS)

Three additions on 3-13's, each at the end of its struct, read by a module only from a host of
this ABI or later (`DvHost.abi`), as 3-13's own fields:

- `DvPartSpec.kv_blocks_swa`: the sliding blocks the part's slots share.  0 with
  `kv_blocks > 0`: one kind, today's 3-13 layout (every layer in `kv_blocks`).  Set only when the
  part has both kinds of layer and pages.  `kv_blocks` then counts full-layer blocks only.
- `DvStep.table_swa`: `[n]` pointers, row r's sequence's sliding block ids by position / 16, as
  `table`; rows of one sequence share the pointer.  An entry below the row's window may be -1
  (released); entries from `window_lo(pos[r]) / 16` to `pos[r] / 16` are valid.  NULL when the
  part has one kind.
- `DvBackendOps.kv_blocks_swa(const DvPart *)`: the sliding blocks the part holds, 0 when it
  keeps one kind.  NULL: 0.  The host makes no `kv_block_copy` call to such a part (a copy
  names one id, and the sliding ids are a second id space), so a server with sliding blocks
  serves no partial-block hits (`bc->cow` 0).

`kv_bytes_per_pos` keeps its meaning (all layers, one position), and one op is added beside it,
since the planner must price the two kinds apart:

- `DvBackendOps.kv_bytes_per_pos_swa(d, cfg, mc, l0, l1)`: the part of `kv_bytes_per_pos` that
  the sliding layers take.  NULL: 0 (no split).
- `DV_SWA_MARGIN` (64): the positions below a row's window a prompt kernel's first tile may
  load (section 5.1), so a sliding table's entries stay valid from
  `(pos + 1 - window - DV_SWA_MARGIN) / 16` up.

A module that answers `kv_blocks_swa` 0 (an older one, the isolate proxy, a part of one kind)
keeps 3-13's one-kind layout and the server keeps every sliding layer at the whole context, as
3-13 does.  The window itself is not in the ABI: both sides read `cfg->swa_window` and
`config_layer_is_swa` already.

## 4. The batch core (batch_core.c, kv_pool.c)

Paged with parts, every one of which answers `kv_blocks_swa` non-zero (`bc->swa`,
`batch_core_swa`):

- A second pool `bc->pool_swa`, storage-free (`no_storage`), sized by the fewest
  `kv_blocks_swa` any part holds, block size 16.  It must hold one block more than a sequence
  keeps after a step (`batch_core_swa_keep(window, max_seq)`, `ceil((window + 63) / 16) + 1`,
  at most a context's blocks), so that a request alone always finds its next block.  A server
  with a part that answers 0 (a layer split's CPU part, an older module) keeps one kind on
  every part; the layer split and the MoE split taking two kinds is a proposed row with
  5-284 (the CPU's KvPool in two kinds).
- Each slot gets `table_swa[max_blocks]`, block for block beside `table` (`n_blocks` of
  them), and `swa_lo`, the first entry still held (those below it are -1).
- Growth: `slot_take_block` takes a full and a sliding block together or neither, for
  `slot_grow` (so `plan_blocks` and its preemption, which run when either pool is dry) and
  `spec_blocks`; `slot_drop_block` gives the last of both back (`spec_trim`,
  `slot_load_disk`).  Admission by estimate or reserve counts the sliding pool too: a
  job's sliding need is its full need capped at `swa_keep`.
- Release: after each step that completed (`err == TN_OK`), where `slot_register_blocks` and
  `spec_trim` run now, `swa_trim(bc, sl)` releases sliding blocks that lie wholly below
  `next + 1 - window - DV_SWA_MARGIN`, where `next` is the sequence's next row's position
  (`g->kv_pos + g->pos_offset`, the next row to compute, which is below `step` while a
  preempted job recomputes; its window is `(next - window, next]`) and DV_SWA_MARGIN is 64,
  the widest prompt tile that may start below a row's window (section 5.1).  The step's later
  rows have later windows, so a chunk of any length needs nothing below its first row's: the
  CPU ring's wave rule is not needed with blocks, since storage grows with the chunk and is
  trimmed after it.  `swa_lo` moves up; nothing below it is read again by this sequence (the
  window only moves forward; a draft row's window starts later still).
- Preemption and the job's end: both kinds go back (`slot_free_kv`), sliding blocks from
  `swa_lo` up.  A preempted job recomputes from 0 as now; on its return its sliding table is
  rebuilt by growth like a new job's.
- Draft rows (`--spec`, MTP, 5-260 undo): a rejected draft's sliding KV is in blocks at or
  above the decode row's, which `swa_trim` never releases (they are above `next - window`); the
  next step overwrites them, as with full blocks.  `spec_trim` trims sliding blocks past the
  decode row's block as it trims full ones.  Nothing of the undo (`seq_arm`/`seq_settle`,
  recurrent state only) changes.
- Two groups (the layer pipeline): `swa_trim` runs on the boundary thread after a group's step,
  as `spec_trim` does; a block is released only by the group whose job it is, and a released id
  is reused only after its step ended (the pool's refcount rule).
- The step: `stage_begin` sets `st.table_swa` from each row's slot as it sets `st.table`.
- Steps in flight.  `swa_trim` runs after a step's results are consumed; a step already begun
  (the next one, prepared while this ran) copied its tables at `begin`, and every entry the trim
  releases lies below that step's windows, so it reads none of them.  A released id is written
  again only by a later step on the same stream, after the steps that might read it.

### The prefix cache with sliding blocks

Two commits (lead, 2026-12-22).  The first serves no block hits on a server with sliding
blocks: `job_cache` answers 0 for every job there, so nothing is registered, matched, kept as
a tail or copied on write (`bc->cow` 0), and a request reads its whole prompt.  (llama.cpp
v1.1.1 does reuse on such models: server-slot-sched.cpp's get_reuse takes a cached state
whose first position is below `pos_eval - n_swa + 2`, and the server keeps context
checkpoints.)  Since master serves these models' returning prompts from the cache, the planner
takes two kinds only where one kind cannot start the asked context, or under `--sliding-kv
capacity` (section 7).  The block cache's other users go with it: `cached_prefix`, the disk fetch
(`--kv-disk-dir` never pages with parts anyway) and the demote ahead.  The second commit adds
the resume-past-the-window reuse below, with its own test and a repeated-prefix run against
the first.

3-13's copy-on-write (a match that ends inside a cached block takes a private copy of its
first rows, `kv_block_copy`) names one block id, and sliding ids are a second id space, so the
second commit either copies the paired sliding block too (an op of its own) or stops such a
match at the last whole block on a server with sliding blocks.  Either way a sliding block a
slot reads is held by that slot's refcount, so no release makes it another's while it is read.

A job resumed at position P (its prompt computed from P) needs the full blocks of `[0, P)` and
the sliding blocks of `[P + 1 - window - DV_SWA_MARGIN, P)` only.  So a cached prefix is
reusable on the sliding side when its trailing window is still cached there, whatever happened
to the sliding blocks before it.  The rule uses KvPool's own cache machinery in `pool_swa`, as
vLLM's sliding-window manager does with its free queue:

- Pairing.  When `slot_register_blocks` registers full block b (chain index i) in `pool`, it
  records `swa_of[b] = table_swa[i]` and `swa_gen[b] = pool_swa.gen[table_swa[i]]`, and
  registers that sliding block in `pool_swa` (parent -1, b's chain hash, b's tokens, the key),
  which makes it a cached block there: when `swa_trim` or the job's end releases it, it goes to
  `pool_swa`'s cached-free list (still counted free, evicted LRU when `pool_swa` runs dry, its
  generation bumped then) instead of the plain free list.  Registration runs before `swa_trim`
  after a step, so a block that fills and leaves the window in one prompt chunk is paired
  first.  A twin (another slot registered the same chain block first) whose pair is dead is
  re-paired with this slot's sliding block.  `pool_swa` is never searched by hash: the pairing
  and its generation are the only way to a sliding block, so a reallocated one never matches.
- Match.  `slot_match_blocks` walks the full chain as now (i blocks), then takes the largest
  j <= i such that every full block k in `[lo(j), j)` has a live pair
  (`swa_gen[table[k]] == pool_swa.gen[swa_of[...]]`), lo(j) the first block of
  `[16j + 1 - window - DV_SWA_MARGIN, 16j)`.  It takes those sliding ids into `table_swa`
  (`kv_pool_take` on `pool_swa`), sets the entries below lo(j) to -1, gives back the full
  blocks `[j, i)` it took past j, and the prompt starts at 16j (then `dev_align` as now).  j may
  be 0: a prefix longer than the window whose trailing window was evicted is recomputed, but a
  shorter cut where the window is still held is resumed.  `cached_prefix` (the admission's
  estimate) uses the same cut.
- Order at a job's end.  `slot_free_kv` releases sliding blocks head first (oldest positions
  first), so `pool_swa`'s LRU evicts a prefix's oldest sliding blocks before its trailing
  window, which is what a later hit needs.
- `kv_pool_forget_all` runs on both pools together (an adapter or model change).

This costs no capacity: cached-free sliding blocks are free blocks.  A system prompt shared by
many requests stays resumable while its trailing window's sliding blocks have not been evicted,
which with `pool_swa` sized at the planner's floor means while requests keep arriving at about
the rate they leave (the same LRU behaviour the full blocks have).

The disk KV store (`--kv-disk-dir`) keeps the fixed table with parts (3-13: `kv_read` and
`kv_write` name slots), so a disk-checkpoint server never pages and never has sliding blocks:
unchanged.  The CPU's KV export / engine-to-engine moves (`DvKvIo`) take the same path.

## 5. The CUDA module (cu_model.c, cu_kernels.cu)

- Shape: `part_shape` counts `pos_elems` per kind (`pos_elems_full`, `pos_elems_swa`); each
  CuLayer gets `kind` (1 sliding) and its `kv_ofs` within its kind.  A layer reading another's
  KV (Gemma 4's shared-KV layers, `kv_src`) reads its source's kind.  With one kind (no sliding
  layer, every layer sliding, or `kv_blocks_swa == 0`) everything is kind 0 and today's layout
  holds bit for bit.
- Buffers: `kc`/`vc` (and the 8-bit scales) per kind: `kc_swa`, `vc_swa`, `kv_sc_swa`, sized
  `n_kv_blocks_swa x pos_elems_swa x 16`.  `fixed_bytes` and `cu_model_kv_bytes_per_pos` stay
  as they are; `cu_model_kv_bytes_per_pos_swa` gives the sliding share.
- Tables: `stage_tables` fills a second region `tbl_swa` from `table_swa` beside `tbl`, same
  shape (row offsets, then each sequence's entries); entries below the row's window may be -1
  and are copied as they are.  The per-row range check (`b < 0 || b >= n_kv_blocks`) becomes:
  sliding entries from `window_lo / 16` up must be valid; below, any value.  Both regions live
  in the pinned `tbl_h` / device `tbl_d` (one copy), so a CUDA graph's key still does not depend
  on the contents.
- record_attn: a sliding layer passes `kc_swa`, `vc_swa`, `tbl_swa`, `pos_elems_swa` to
  `cu_kv_store`, `cu_attention`, `cu_attention_rows`; nothing else changes.  The kernels are
  untouched except for one guard (section 5.1).

### 5.1 Positions below the window that a kernel tile still loads

Every KV kernel already skips positions below `t_lo` with one exception per backend, the prompt
kernel: CUDA `attn_rows_kernel` starts its tile at `t_start = (p0 + 1 - win) / AR_T * AR_T` (a
multiple of 64 at or below the run's first row's window start) and Vulkan `attn_rows.comp` at
`w_lo = (pos0 + 1 - window) / TK * TK` (TK 32), and they load the whole tile before masking.  So
a run's first tile can load up to 63 (CUDA) or 31 (Vulkan) positions below the first row's
window, whose blocks may be released (-1).  Two options:

- Keep the margin on the host: `swa_trim` releases only blocks wholly below
  `next - window - 64` (one AR_T tile).  No kernel change; costs 4 sliding blocks a sequence.
- Or guard the loads (`t0 + t >= w_lo_row`, else zeros).

Choice: the host margin.  It keeps every kernel's arithmetic and loads exactly as 3-13 left
them, so the logits are bit-identical to 3-13's by construction, and the 4 blocks are 3 % of a
1024-position window.  The decode kernels (`attn_kernel`, `attn.comp`, `attn_gqa.comp`) start at
`t_lo` exactly and `attn_sel` reads picked cells only (Qwen4 has no sliding layers), so they
need nothing.  Split-K is safe the same way: CUDA's chunks clamp `t_beg` to `t_lo` (a chunk
wholly below the window writes an empty partial without a load), Vulkan's `attn_gqa` chunks
start at `t_lo`, and the reduce kernels read partials only.  The test plants a tight host
margin and must see a fault or a mismatch.

## 6. The Vulkan module (vk_model.c)

The same shape as CUDA: `pos_elems_swa`, per-layer `kind` (vk_model.c's `VkLayer.kind` is
already Gemma 4's head-width kind; the new field is `kv_kind`, since GPT-OSS's and Gemma 2/3's
sliding layers share the full layers' width), `kc_swa`/`vc_swa`/`kcs_swa`/`vcs_swa` buffers, a
second tables region after the first in the meta buffer, and `record_layer` handing the sliding
layer's buffers, table address and `pos_elems_swa` to `PKv`, `PAttn` (the push-constant
structs keep their sizes: they carry the addresses and `pos_elems` already).  `step_key` does
not change (the region's size depends on the row count only).  `head_base` (kv_io) is only
used with the fixed table, where there is one kind (section 8).

## 7. The planner (device_setup.c) and the [GPU] start line

The rule (`device_swa_plan`): two kinds of block cost the prompt prefix cache, so one kind
stays wherever it starts the context two kinds would.  Two kinds are taken for a longer
context than one kind starts (one kind is refused there with `--ctx-size` given, or cut
without), and at the same context only with `--sliding-kv capacity` and only when their full
blocks hold more positions than one kind's blocks.  The start line says which case it is and
that prompts are not reused at this size; `/v1/config` has `features.parallel.sliding_kv`.

- `per_pos` splits: `per_full = kv_bytes_per_pos - kv_bytes_per_pos_swa`,
  `per_swa = kv_bytes_per_pos_swa`.  A request of ctx positions holds `ctx x per_full +
  min(ctx, window + 64 + 16) x per_swa`, plus one prompt chunk's sliding blocks for the step
  in flight (`rows x per_swa`, the chunk cap: a 512-row chunk's sliding rows are held until the
  step ends).
- `kv_floor`, `part_fits_at`, `device_part_ctx`, `gpu_kv_plan`, `kv_blocks_for`,
  `gpu_layers_fit` and `moe_split_fit` take that per-request size in place of `ctx x per_pos`
  when the module answers `kv_bytes_per_pos_swa` and the server pages.
  `kv_blocks_for` returns both counts; `DvPartSpec` gets both.  Room left after the
  reservation buys both kinds in the ratio the all-requests case has (full
  `slots x ctx / 16`, sliding `slots x min(ctx, window + 80) / 16 + rows / 16`), so a part
  never holds full blocks it cannot pair with sliding ones, nor the reverse.
- `probe_step` (the planner's timing probes on the real part) passes `table_swa` beside
  `table` (the same one-entry tables: a probe's position is below 16).
- Data mode, `--kv-disk-dir`, TP, `--isolate-engine`, the fixed-table case (auto with a model
  that fits whole and `--parallel` > 1, 3-13's `pp.auto_fit && o->slots > 1`): no paging, so
  no sliding blocks; arithmetic as 3-13.  NB: the measured Gemma 4 31B config (`--device cuda
  --placement single --parallel 4`) pages on 3-13, so it takes this path; auto would not.
- Start line: `[GPU] KV in blocks: N blocks of 16 positions (...), sliding layers M blocks
  (window W)`; and the breakdown 5-274 asks for (w9-p0ev F6): `[GPU] part: weights X GB,
  copies Y GB, KV Z GB (full A, sliding B), scratch S GB` from `cu_model_memory`'s existing
  three numbers plus the KV and the rest (`part_memory - weights - copies - kv`).  Vulkan
  reports what it has (no copies).

## 8. What does not change

- Servers that keep the fixed table (data mode, `--kv-disk-dir`, TP, `--isolate-engine`, auto
  whole with `--parallel` > 1, an older module): every layer at the whole context, as on 3-13.
  So `kv_read`/`kv_write` (disk checkpoints, KV moves) only ever see one kind and keep their
  byte order; a paged part keeps reporting no `kv_io` (3-13).
- The CPU part and the CPU-only server: no change (`kv_blocks_swa` 0).  Doing the same split
  in the CPU's KvPool is a proposed row.
- Kernel arithmetic: none (section 5.1), so greedy text and logits equal 3-13's for the same
  steps.
- Models without sliding layers: one kind; `kv_blocks_swa` 0; no second pool.

## 9. Tests (each with a plant that fails on its own)

- test_cu_model / test_vk_model `paged_swa`: a Gemma-2-shaped part (swa_pattern 2, window 32,
  so the test runs past the window in a few dozen positions) made twice, one-kind paged and
  two-kind paged, the same rows through both: two sequences of 120 positions in 16-row prompt
  chunks then decode rows, sliding tables with every block below `next - window - 64` set to
  -1 (a released id), shuffled ids.  Logits bit-equal.  `kv_blocks_swa` reports its count and
  `part_memory` drops by the expected bytes.  Plants: a sliding layer reading the full array
  (wrong kind); the host margin 0 (the prompt tile reads a -1 entry: must fail, a fault caught
  as a step error or a mismatch).
- test_batch_core (fake parts, as test_batch_core_preempt's): a job past the window gives its
  sliding blocks back (`pool_swa.n_free` rises after each step past window + margin), a step's
  table_swa entries cover `[window_lo, pos]`, preemption returns both kinds, admission with a
  dry sliding pool waits.  Plant: `swa_trim` removed (the free count never rises).
- Prefix cache (test_batch_core, fake parts that record each step's tables, window 32): a
  second job sharing a 160-position prefix resumes at 16j with its sliding entries from lo(j)
  equal to the first job's ids; after the first job's trailing sliding blocks are evicted
  (a third job drains `pool_swa`), the second resumes earlier or at 0.  Plants: the match
  without the pairing check (it resumes with evicted ids); registration after `swa_trim`
  (the window's blocks are never paired).  A device e2e: the greedy text of a cache hit past
  the window equals a cold run's (e2e_prompt_cache's check, on the CUDA and Vulkan legs).
- e2e on a real model (GPT-OSS-20B on an A10G; Gemma 4 31B on thor): greedy text at a context
  past the window equals 3-13's.

## 10. Measurements

What was measured, with every table, is in the row's report; the shape of it:

- One kind against master (the default at a size one kind starts): the same blocks, the same
  cached tokens a turn and the same replies; speed within the A/A.
- Two kinds cost the prefix cache and nothing else that shows: with master's cache off, or
  with no prompt sent twice, 4 requests at once run within 0.4% of master (A10G, 4 x 2048).
  A load that resends a prompt (load_fixed.py's c4 leg after its c1 leg) reads 0.973x, all
  of it the hit master has and two kinds do not.
- Two kinds hold more: an A10G starts contexts past master's 3,840 positions a request, and
  `--sliding-kv capacity` at 4 x 2048 holds 5,984 positions where one kind holds 3,856
  (8,192 against 5,504 on a 24 GB RTX PRO 4000, where 4 requests filled to the context then
  run with no preemption; master preempts).
- llama.cpp v1.1.1 does not start this model at `-np 4 -c 8192` on the A10G.

## 11. Proposed rows

- The same split in the CPU's KvPool (CPU-only server and the CPU part of a split).
- Sliding blocks with `--kv-disk-dir` (kv_read/kv_write with tables).
- A kernel-side guard in attn_rows so the host margin can go (4 blocks a sequence).
