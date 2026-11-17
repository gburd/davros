# Design: the GPU part's KV in blocks (ROADMAP 5.4), 2026-11-17

Status: design only. The change lives in `src/gpu/` and `include/backend/backend.h`, which the
gpu-overlap worker (W1) is changing now; it should land after W1 merges, by whoever owns `src/gpu/`
then.

## The problem

A device part allocates its KV for every slot at the full context when it is created
(`vk_model_create_range`, `src/gpu/vk_model.c:405`):

    kv = n_slots x n_layers x n_kv_heads x max_seq x head_dim x 2 bytes (F16), for K and for V

and the planner reserves exactly that before it decides how many layers the GPU holds
(`device_setup.c` `gpu_layers_fit`, `fit_context`). The CPU-only server has sized its KV by the
tokens actually held since 2026-11-17 (`kv_cache/kv_pool`, 16-position blocks taken as a
sequence grows, given back when it ends, preemption when the pool runs dry). The GPU part has
none of that, so a `--parallel 16 --ctx-size 1024` server reserves 16 x 1024 positions per GPU
layer even when its requests hold a few hundred positions each.

Every layer the GPU gives up for KV goes to the CPU, and on floki the CPU's layers bound the
step (7B at 16 rows: CPU 28-50 ms a layer, GPU about 1). So VRAM spent on KV that nobody uses
lengthens the pipeline's slow stage.

## Numbers for Qwen2.5-7B Q8_0 on floki's RTX 3070 Ti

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

## The change

1. **Block tables in the step** (`include/backend/backend.h`, `DV_BACKEND_ABI` 3 -> 4):

        typedef struct {
            ...                         /* as now */
            const int *block_table;     /* [n][max_blocks]: block ids of each row's sequence,
                                           NULL: contiguous slots (as now) */
            int        max_blocks;      /* entries per row in block_table */
        } DvStep;

   and in `DvPartSpec` a `kv_blocks` count (0: contiguous, `n_slots x max_seq` as now) with the
   block size fixed at 16 positions (`BATCH_CORE_KV_BLOCK_DEFAULT`). A part made with
   `kv_blocks > 0` holds `kv_blocks x 16` positions of KV in all; `kv_bytes_per_pos` is
   unchanged (the planner multiplies by the blocks it can afford instead of slots x max_seq).
   The block ids are the host pool's: one block table per sequence, shared by all its parts, so
   a split's CPU part and GPU part use the same ids for the same positions. Every part's pool
   has the same block count.

2. **The batch core** (`src/engine/batch_core.c`): today `bc->paged` is off with parts
   (`!opt.n_parts`). With parts it becomes a block allocator only: the slot block tables,
   `slot_grow`, `plan_blocks` and preemption work as now, but `kv_pool_create` allocates no
   storage when every part holds its own (a `KvPool` with `k = v = NULL`, refcounts and lists
   only), and `plan()` fills a `[rows][max_blocks]` table per group next to `part_slot`. The
   block prefix cache stays off with parts at first: a hit would need the matched blocks' KV on
   every part, which holds, but a part's KV is written only by that part's own steps, so it is
   correct only if every part saw the step that wrote the block (true for a layer split, not for
   data mode's two routes: each route needs its own allocator, i.e. its own pool).

3. **The CPU part** (`src/backend/cpu_backend.c`): `cpu_part_create` with `kv_blocks > 0`
   creates a `KvPool` over its layer range and attaches each slot's RunState to the row's block
   table at `begin` (`kv_pool_attach` takes the table pointer; the step's rows point into the
   DvStep table). The attention code already reads through `kv_row()`.

4. **The Vulkan part** (`src/gpu/vk_model.c`, shaders): the cache becomes
   `[block][layer][kv_head]` with V per head `[16 pos][hd]` and K per head `[hd / 4][16 pos][4]`
   (the transposed K of 2026-11-15 inside a block, so a thread per position still reads
   consecutive addresses). The meta buffer gets the step's block tables (`rows x max_blocks`
   ints, uploaded with pos and slot). Shader changes, all three the same:
   - `kv_store.comp`: `blk = TBL[r * max_blocks + pos / 16]`, `off = pos % 16`;
     `base = blk x (n_layers x nk x 16 x hd) + layer x (nk x 16 x hd)`; the per-head offsets use
     16 in place of max_seq.
   - `attn.comp` and `attn_gqa.comp`: the score and value loops walk positions in tiles of
     `TILE` (256 / 128); a tile spans 16 or 8 blocks, so the loop body computes `blk` per 16
     positions (one table read per block, from a shared-memory copy of the row's table slice
     loaded at the tile's start). `kv_load4(kb, d * max_seq + t)` becomes
     `kv_load4(block_base(t), d * 16 + t % 16)`. Split-K chunks are rounded to whole blocks.
   - Push constants: `max_seq` is replaced by `max_blocks`, plus the table address; `PKv`
     (72 bytes) and `PAttn` (96) grow by 8, still under the 128 bytes every device offers.
   The command-buffer cache key (`step_key`) is unchanged: the table lives in the meta buffer,
   not in the recording.

5. **The planner** (`src/cli/device_setup.c`): `gpu_layers_fit` and `fit_context` size the GPU
   part's KV as `blocks x 16 x kv_bytes_per_pos`, with blocks = the host KV budget's tokens
   (the CPU's `kv_strategy_budget_tokens` already sizes the CPU pool that way) capped by what
   VRAM leaves after the weights, and at least one full context. The context per request is no
   longer cut to fit VRAM: a request that cannot get blocks waits or preempts, as on the CPU.

## Costs and risks

- Attention reads one table entry per 16 positions per (row, head): about 1/16 of a load per
  position next to the 64 K/V loads of a 128-wide head. On the CPU paged attention measured
  equal to contiguous (2026-11-17, ec2 A/B). Expect the same on the GPU; measure it (RTX, 1 and
  16 rows, 512 and 2048 positions) before switching the default.
- GPU bit-identity across groupings holds only up to 16 rows a step today; block order does not
  change the arithmetic, so it should not get worse. e2e_gpu_split's 8-request checks cover it.
- Preemption of a request whose KV is on the GPU recomputes it on the GPU, as on the CPU.
- Data mode: two routes need two allocators (two pools), one per device's slot range.

## Tests

- test_vk_model: a paged part and a contiguous part give the same logits for the same rows
  (shuffled block ids, a sequence crossing several blocks, rows of different lengths).
- test_batch_core with fake parts: the block table each part sees covers each row's position;
  preemption with parts.
- e2e_gpu_split: a `--parallel 16 --ctx-size 2048` split on floki holds more GPU layers than
  master (the `[GPU] layers` line) and gives the same greedy replies.
- Measure: 7B on floki at c1/c4/c16, GPU layers, tok/s and each device's busy share, against
  master.
