/*
 * engine/batch_core.c — see engine/batch_core.h. The slot, KV-budget and
 * step logic is the Phase 23 stage 2b scheduler's (api/batch_scheduler.c,
 * 2026-10-22), rehosted without its thread, mutex and condition variables.
 */
#include "core/log.h"
#include "distributed/chunk_cost.h"
#include "engine/batch_core.h"
#include "engine/placement.h"
#include "engine/prefill_dev.h"
#include "engine/spec_ngram.h"
#include "engine/spec_policy.h"
#include "math/simd_dispatch.h"
#include "transformer/dflash.h"
#include "transformer/encoder.h"
#include "transformer/forward.h"
#include "transformer/nemotron_h.h"
#include "transformer/nextn.h"
#include "transformer/qwen35_attention.h"
#include "transformer/qwen4.h"
#include "speculative/spec_scratch.h"
#include "core/run_state.h"
#include "kv_cache/kv_pool.h"
#include "kv_cache/kvstore.h"
#include "kv_cache/kv_quant_ops.h"
#include "kv_cache/kv_strategy.h"
#include "runtime/tail_kinds.h"
#include "sampling/sampling.h"

#include <xtc_sync.h>
#include <xtc_tail.h>

#include <assert.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <xtc.h>

/* --kv-disk-dir with device parts (ROADMAP 3.15, row 3-56): one move of a
 * slot's KV between a part and a disk checkpoint, queued per part and run
 * on that part's device thread with no step in flight on it (kvio_drain).
 * A read fills its part's layers of positions [p0, p1) in the shared
 * checkpoint c; the last part's read hands c to the store. A write copies
 * them from a loaded checkpoint's rows (src, row p0 first). */
typedef struct KvIoShared {
    KvDiskCkpt *c;               /* read: the checkpoint the parts fill */
    void       *src;             /* write: the loaded rows (heap) */
    KvKey       key;
    atomic_int  left;            /* parts still to run */
    atomic_int  failed;
} KvIoShared;

typedef struct KvIo {
    struct KvIo *next;
    KvIoShared  *sh;
    int          write, slot, idx, p0, p1;   /* idx: the core's slot (kv_bad) */
    int          at;                         /* a read: its next position to run */
} KvIo;

/* The holder of a part draining its KV I/O (BatchCore.holder): no group. */
#define KVIO_HOLD (-2)

typedef struct {
    RunState    *s;
    int          owned;        /* allocated by the core (slots >= 1) */
    PrefixCache *pc;
    PrefixCache  own_pc;
    BatchCoreJob *job;         /* NULL when idle */
    unsigned long long admit_seq;
    /* Paged KV (BatchCore.paged): the slot's block table, kept while the
     * slot is idle (its prefix cache indexes them) until room is needed. */
    int         *table;        /* [max_seq / block_size], s->kv_table */
    int          n_blocks;     /* blocks held, for positions [0, n_blocks * block_size) */
    /* Block prefix cache: the chained hash of each of the first n_hashed
     * blocks, which are full and offered to the pool's cache. */
    uint64_t    *bhash;
    int          n_hashed;
    /* Positions [0, canon) of the job's KV are a cold run's: with a
     * prefill device (dev_chunk) the reused aligned blocks, then device
     * chunks in order; with prompt_kv the reused positions, then the rows
     * computed with no logits wanted. No later request gets KV past it. */
    int          canon;
    int          prompt_kv;    /* dv_keeps_prompt_rows for a part of the slot's route */
    /* With a prefill device: the cached block that stands for the slot's
     * block n_hashed - 1 (its own, or an equal one another slot registered
     * first), the parent its next block registers under; -1 for none. */
    int          chain;
    /* Draft model (opt.draft_cfg): the draft's KV of this slot's sequence,
     * the tokens it holds (dpc), and this step's proposal. */
    RunState    *ds;
    PrefixCache  dpc;
    int         *dprop;        /* [opt.spec_tokens] */
    int          n_dprop, d_want, d_known;
    /* An MTP draft (bc->mtp): the trunk's hc streams of the sequence's
     * last verified row, which the MTP block's next row pairs with, and the
     * positions [0, mtp_n) its KV holds. */
    float       *mtp_h;
    int          mtp_n;
    int          sp_kept;      /* this step's drafts kept */
    /* --kv-disk-dir with device parts: the slot's index (kvio_queue), and
     * whether a load into it failed on a part (its KV there undefined: its
     * job ends, its prefix record resets). */
    int          idx;
    atomic_int   kv_bad;
    /* Parts still reading the slot's checkpoint (kvio_queue to
     * kvio_finish): the slot takes no job until 0, since the job's prompt
     * would overwrite positions the read has not reached. */
    atomic_int   kv_reading;
    int          sp_draft;     /* this step: the job may draft (the policy counts it) */
    /* Paged with device parts (bc->cow): a hit whose match ends inside a
     * cached block reads a private copy of that block's first cow_n rows
     * (block cow_dst, the slot's table entry cow_at), which every part
     * makes from block cow_src (held until then) before the job's first
     * step there; cow_left has one bit a part still to copy. cow_src -1:
     * none pending. */
    int          cow_src, cow_dst, cow_n, cow_at;
    atomic_uint  cow_left;
    /* The slot's own last partial block, which its ended job left free and
     * unregistered (tail_blk -1: none): its id and generation then, the
     * rows it holds, its parent in the job's chain (-1 for a first block)
     * and that parent's generation, and the rows' tokens and key. The
     * slot's next job takes it back (kv_pool_reclaim) when its prompt
     * extends the same chain, as the slot's own KV did before paging. */
    int          tail_blk, tail_gen, tail_n, tail_parent, tail_pgen;
    int         *tail_tok;     /* [block_size] */
    KvKey        tail_key;
    /* Sliding-window blocks (BatchCore.swa): the sequence's sliding block
     * ids, block for block beside table's (n_blocks of them), the first
     * swa_lo given back (-1) since every coming row's window starts past
     * them (swa_trim). */
    int         *table_swa;    /* [max_seq / block_size] */
    int          swa_lo;
} Slot;

/* One group of active jobs (groups 2 or more: the layer pipeline). Its step moves
 * through the parts in order: `stage` is the next part to begin, or
 * n_parts when the step is done (or none is planned) and the next
 * iteration boundary comes. */
typedef struct {
    /* The parts [p0, p1) its steps run through and the slots [s0, s1) its
     * jobs may take: every part and slot, or one route's (data mode). */
    int        p0, p1, s0, s1;
    int       *row_tok, *row_pos;
    RunState **row_state;
    int       *row_slot;                   /* core slot of each row */
    int       *part_slot;                  /* the slot as the route's parts number it */
    const int **row_table;                 /* paged parts: each row's slot's table (DvStep.table) */
    const int **row_table_swa;             /* and its sliding table (DvStep.table_swa), with swa */
    unsigned char *row_want;
    DvMask        *row_mask;      /* a want-2 row's EOS-masked ids (gen_session_greedy_mask) */
    DvRowExtras   *row_extras;    /* each row's adapter and steering, for the parts (stage_begin) */
    const int     *ids;           /* this step's greedy ids by wanted row (end_ids), or NULL */
    /* Prompt-only rows (gp->pool_out) whose final-norm hidden state the
     * job's pooling takes, and those states, packed in row order. */
    unsigned char *row_pool;
    float         *pool_x;      /* [rows][dim] */
    unsigned char *row_spec;               /* a draft row: consumed only while the drafts hold */
    int       *order, *count;
    int       *row0, *out0;                /* per order[] entry: its first row, first logits row */
    int        n_order;
    int        rows;                       /* rows of the step being run */
    int        last_rows;                  /* rows of the last completed step, for metrics */
    int        decode_rows;                /* the planned step's decode and draft rows */
    int        last_decode_rows;           /* those of the last completed step */
    int        stage;                      /* next part to begin, p0 .. p1 (p1: at the boundary) */
    int        in_flight;                  /* part stage - 1 began and returned a fence */
    /* Data mode: the startup probe's step seconds at 1 and probe_rows rows,
     * and measured / predicted step time (an average) that scales them.
     * The scales are doubles kept as bit patterns (scale_get/scale_set):
     * the route's own device thread writes them in stage_collect, and the
     * other route's thread and the engine read them in pick_route. */
    double     t1, tn;
    atomic_llong scale;
    /* Measured / predicted step time while the other route is busy and
     * while it is idle (averages; 0 until seen): their ratio is the drag
     * the other route puts on this one. */
    atomic_llong scale_shared, scale_alone;
    int        probe_rows;
    atomic_llong started;                  /* jobs started here */
    float     *x;                          /* [max_rows][dim]: the hidden states between parts */
    int        failed;                     /* a part failed: the boundary ends the step's rows */
    unsigned   steps;                      /* steps completed (the last part collected) */
    double     t_plan;                     /* when the step in flight was planned (seconds) */
    double     t_spec;                     /* when its plan began: a draft's passes run in plan */
    double     last_secs;                  /* plan to collect of the last completed step */
    int        prompt_step;                /* the step in flight has prompt rows only */
    atomic_int n_jobs;                     /* active jobs in the group */
    /* Speculative decoding: what drafting costs and gains on this group's
     * device (engine/spec_policy.h), and the depth chosen for this step. */
    SpecPolicy spec;
    int        spec_depth;
    int        spec_n;                     /* this step's drafting jobs: the policy's bucket */
} Group;

/* A block-cache sequence handed to a BatchCoreKvFn (batch_core_each_cached). */
typedef struct { BatchCore *bc; BatchCoreKvFn fn; void *ud; } EachCached;

struct BatchCore {
    const Config *cfg;
    const TransformerWeights *w;
    const MoEConfig *mc;
    Tokenizer *tok;
    ThreadPool *tp;
    PromptStore *pstore;
    BatchCoreOptions opt;

    Slot *slots;
    SpecBatchScratch sb;
    Group grp[BATCH_CORE_MAX_GROUPS];
    int   n_groups;
    int   routes;                          /* > 1: data mode, one group per route */
    /* Data mode: two routes' boundaries run on two device threads; this
     * orders their admission, slot table and finish (one at a time). */
    xtc_amutex_t *mu;
    /* Only this core's boundary thread can dispatch on the SIMD pool (no
     * CPU part runs beside it on another device thread): consume may use it. */
    int    pool_free;
    /* Paged on device parts, one route, every part with kv_block_copy: a
     * hit may end inside a block (Slot.cow_*, Slot.tail_*). */
    int    cow;
    float *logits;
    unsigned trace_id;   /* batch_core_trace_id: tags this core's DV_TAIL_STEP events */

    /* Added by the engine (LIFO, lock-free; batch_core_add), taken in FIFO
     * order into pend_* by the boundary. */
    atomic_uintptr_t inbox;
    BatchCoreJob *pend_head, *pend_tail;   /* added, not prepared yet */
    BatchCoreJob *staged;                  /* prepared, waiting for room */
    /* Finished, for the engine: a lock-free LIFO the boundary pushes to,
     * and the FIFO batch_core_take_done serves from (engine only). */
    atomic_uintptr_t done;
    BatchCoreJob *done_head;
    /* Left for a checkpoint read (BatchCoreFetch): a lock-free LIFO for the
     * engine (batch_core_take_fetch). */
    atomic_uintptr_t fetching;
    atomic_int n_active;
    atomic_int n_waiting;                  /* added, not started or finished yet */
    /* The group whose step is in flight on each part (begun, not yet
     * collected), or -1: one step per part at a time. */
    atomic_int holder[API_MAX_PARTS_CORE];
    /* --kv-disk-dir with device parts (kvio_on: every part has the
     * DV_ABI_KV_IO ops): each part's KV I/O, FIFO, under kvio_mu (queued by
     * the boundary, the shutdown or start_job; run by kvio_drain). */
    int           kvio_on;
    KvStore      *kvio_store;
    DvKvIo        kvio_info[API_MAX_PARTS_CORE];
    KvIo         *kvio_head[API_MAX_PARTS_CORE], *kvio_tail[API_MAX_PARTS_CORE];
    atomic_int    kvio_n[API_MAX_PARTS_CORE];
    xtc_amutex_t *kvio_mu;
    /* Seconds a read takes per position on each part, averaged over the
     * pieces run (0: none yet), sizing the next piece (kvio_piece); and
     * whether a piece ran since the part's last stage began (kvio_drain).
     * The rate under holder[p], like the part. */
    double        kvio_pos_s[API_MAX_PARTS_CORE];
    atomic_int    kvio_spent[API_MAX_PARTS_CORE];
    atomic_llong  kvio_pieces;   /* read pieces run while jobs were active (tests) */
    /* Whether a disk load pays (kvio_load): seconds per position of the
     * store's read (kvio_rd_s) and of each part's write (kvio_wr_s, its
     * device thread), each an average (0: not measured yet) kept as bits
     * (scale_get/scale_set); and an all-prompt step's cost as a line,
     * t = w + k * r for k rows (prompt_fit, chunk_cost's fit of
     * prompt_cost, both on the last part's thread), published as prompt_w
     * and prompt_r (0: no slope read yet). A step's fixed cost w is most
     * of a small step's time, so an average per row would price a long
     * prompt from its warm-up's small steps several times too high. The
     * loads skipped as dearer than computing, and those in a row since the
     * last load. */
    atomic_llong  kvio_rd_s, kvio_wr_s[API_MAX_PARTS_CORE];
    ChunkCost     prompt_cost;
    atomic_llong  prompt_w, prompt_r;
    atomic_llong  prompt_t;   /* the newest prompt step's seconds (scale bits; 0: none yet) */
    atomic_int    prompt_k;   /* and its rows */
    atomic_int    kvio_probed;   /* a probe computed since the newest prompt step (kvio_pays) */
    atomic_llong  kvio_skips;
    atomic_int    kvio_skip_run;
    unsigned long long seq;
    /* Paged KV (ROADMAP 3.3a, 2026-11-17): every slot's KV in one block
     * pool, blocks taken as a sequence grows (Qwen3's wide-head cache too,
     * as F32 rows of its head width; on disk with --kv-offload). Off with
     * device parts (they keep their own KV). */
    int    paged;
    /* A recurrent model (Qwen3.5's linear attention) on the pool: its
     * state cannot be rebuilt from cached blocks, so it reuses and caches
     * none, and a preempted job recomputes from its first position. */
    int    recurrent;
    KvPool pool;
    /* Paged parts that all keep their sliding-window layers' KV in blocks
     * of their own (DvBackendOps.kv_blocks_swa, row 5-274): pool_swa hands
     * out those ids (no storage), a slot takes one beside each of its
     * full blocks, and swa_trim gives them back behind the window.
     * swa_keep: the most sliding blocks a sequence holds after a step
     * (batch_core_swa_keep). No block cache then (job_cache), since a
     * cached chain's sliding blocks are gone. */
    int    swa, swa_keep;
    KvPool pool_swa;
    /* Preemption by recompute (ROADMAP 3.3c): started jobs whose blocks
     * were taken back, oldest preempted first, ahead of every waiting job;
     * and how often it happened. */
    BatchCoreJob *pre_head, *pre_tail;
    atomic_llong preemptions;
    /* Pool accounting for /metrics: jobs that reached the head of the
     * queue and found no KV room (once a job: kv_waited is the one counted
     * last), the positions held as the planning thread last noted them
     * (batch_core_kv_committed's quantity, noted by note_kv_held, for
     * readers on other threads) and the most held at once. */
    atomic_llong kv_waits, kv_held, kv_peak;
    const BatchCoreJob *kv_waited;
    atomic_llong cached_writes;   /* step rows in a registered block (stage_begin): 0 */
    /* Speculative decoding (ROADMAP 3.7): spec_ok when the model's state
     * can step back over rejected rows (not Mamba's recurrence); draft
     * rows planned and accepted, for /metrics. */
    int    spec_ok;
    atomic_llong spec_proposed, spec_accepted;
    int          greedy_ids;   /* greedy rows want 2: the last part's end_ids (row 5-193) */
    int          part_undo;    /* a recurrent state's drafts undo on the part (seq_arm) */
    const char  *spec_why;     /* batch_core_spec_refusal at create: /v1/config's spec_note */
    /* Demote ahead (row 3-62): the next sequence the block cache will
     * evict is copied to the disk store a piece a step, before its blocks
     * are needed (demote_step). put NULL: none under way. */
    struct {
        KvStore    *store;
        KvDiskCkpt *put;
        int        *table, *gen, *tokens;   /* [n_blocks], [n_blocks], [n_blocks][bs] */
        int         n, at;                  /* the chain's blocks; positions gathered */
        KvKey       key;
        double      pos_s;                  /* seconds a position, measured (0: none yet) */
        int         pos_s_held;             /* pos_s planted (batch_core_demote_set_rate) */
        atomic_llong done, abandoned, wasted;   /* wasted: the pool's demote_wasted */
        atomic_llong refused;                   /* not begun: the store's share was full */
        atomic_llong lost;                      /* cancelled: evicted mid-copy */
        long long    allocs;                    /* the pool's allocs at the last boundary */
        double       rate;                      /* blocks a step (moving mean) */
        int          burst;                     /* most blocks one recent step took */
        int          whole;                     /* the copy under way runs in one boundary */
        int          refused_leaf, refused_gen; /* the chain last counted refused */
    } dm;
    /* A failed step's part reported its device lost (DvBackendOps.
     * device_lost): sticky, read by the engine (batch_core_device_lost). */
    atomic_int device_lost;
    /* Draft model passes (opt.draft_cfg): rows [max_batch_rows], the slot
     * of each, the drafting slots, scratch and logits [n_slots][vocab]. */
    int       *d_tok, *d_pos, *d_slot, *d_who;
    int       *d_part;   /* a draft on the part: each context row's part slot (df_process) */
    RunState **d_state;
    unsigned char *d_want;
    SpecBatchScratch dsb;
    float     *d_logits;
    /* The draft is an MTP layer: Qwen4's block (transformer/qwen4.h),
     * paired with the trunk's hc streams, or a DeepSeek / GLM nextn layer
     * (transformer/nextn.h), paired with its final-normed hidden. mtp_res
     * [max_batch_rows][mtp_wide] holds the step's rows of it, mtp_hin and
     * mtp_hout a pass's input and output. */
    int        mtp;                /* MTP_NONE, MTP_QWEN4, MTP_NEXTN or MTP_DFLASH */
    int        mtp_wide;           /* floats of one row's pairing: hc * dim or dim */
    float     *mtp_res, *mtp_hin, *mtp_hout;
    unsigned char *mtp_all;        /* [max_batch_rows] ones (MTP_NEXTN's row_hidden) */
    float     *mtp_logits;         /* [max_batch_rows][vocab] MTP_NEXTN's passes */
    /* Rows of the draft's own KV still to compute after a device step
     * (mtp_process's or df_process's pass, held in d_* and mtp_hin or
     * df_taps): ctx_flush() runs them once the next step is on the device,
     * so the CPU's pass overlaps the GPU's, and before anything reads the
     * draft's KV or reuses those arrays. 0: none. */
    int        ctx_n;
    /* The taps the one part keeps for the draft (part_taps), set on it by
     * part_taps_on() before the first step a job drafts in: n_taps of
     * them, taps_on once the part has them. */
    int        taps[DFLASH_MAX_TAPS], n_taps, taps_on;
    /* A DFlash draft (MTP_DFLASH, transformer/dflash.h): its weights with the
     * target's embedding and head (dflash_bind), the step's taps
     * [max_batch_rows][n_taps * dim] (sb.tap_out), and a block pass's
     * logits [n_slots * (block - 1)][vocab] and drafts. df_dsb's rows hold
     * n_slots blocks. */
    TransformerWeights df_w;
    float     *df_taps, *df_logits;
    int       *df_drafts, *df_anchor, *df_pos0, *df_want;
    SpecBatchScratch df_dsb;
    int        df_seq;   /* the draft's positions a slot: its states', or the part's */
    /* The prefill device (opt.prefill_ops): rows it ran and rows it
     * declined, and the logits row of the chunk it ran this step. */
    atomic_llong prefill_rows, prefill_declined;
    /* Its measured floor (row 5-47, pf_floor_note): a device chunk takes
     * about pf_dev_s whatever its rows (a fixed-shape graph), the CPU's
     * prompt step pf_cpu's line, so a prompt tail of fewer than pf_floor
     * rows is cheaper on the CPU. pf_floor starts at opt.prefill_min_rows
     * and moves, anywhere from 1 row to the chunk, once both costs are
     * measured. The plan thread's. */
    double       pf_dev_s;
    ChunkCost    pf_cpu;
    atomic_int   pf_floor;
    /* Off (opt.prefill_may_off, row 5-48, pf_floor_note): the device's
     * chunk costs more than the CPU's step over as many rows (with a
     * margin, prefill_dev_off), so no chunk goes to it but a probe.
     * pf_since counts the CPU's prompt chunks since the device last ran
     * one (a probe is due at PREFILL_PROBE_CHUNKS). pf_chunks: the chunks
     * the device ran [0] and the CPU ran [1] (batch_core_prefill_chunks). */
    atomic_int   pf_off;
    int          pf_since;
    atomic_llong pf_chunks[2];
    float     *pf_logits;
    int       *pf_tok, *pf_pos;                /* [prefill_max_rows] the chunk's rows */
    /* The chunk a step left in flight (step_cpu with may_fence): its
     * wait went to the caller, and the next run collects it
     * (prefill_collect). pf_run lives here because the module's kv_put
     * reads it in prefill_end. */
    PrefillDevRun pf_run;
    int        pf_flight, pf_slot, pf_n, pf_want;
    /* The chunk in flight is a probe (row 5-48, prefill_begin_step): its
     * rows were taken out of the step like any device chunk's, but the job
     * does not take them; the CPU computes them in a later step, over the
     * K and V the device wrote. */
    int        pf_probe;
    double     pf_t0;                          /* the step's start (last_secs) */
};

const char *batch_core_spec_note(const BatchCore *bc) {
    return bc ? bc->spec_why : NULL;
}

/* The hidden rows a draft reads (an MTP layer's pairing, a DFlash draft's
 * taps), asked of the parts at create: NULL when there is no such draft or
 * the parts keep them (set_taps), else why speculative decoding is off.
 * One part only, which holds every layer: the rows of a layer split would
 * come back in pieces. The part takes the taps here and drops them again:
 * part_taps_on() sets them before the first step a job drafts in, so a
 * server whose requests never draft records none. The taps go to
 * tap[DFLASH_MAX_TAPS] and *n_out (0: no such draft). */
static const char *part_taps(const BatchCoreOptions *opt, int *tap, int *n_out) {
    const TransformerWeights *dw = opt->draft_cfg ? opt->draft_w : NULL;
    int n = 0;
    if (dw && dw->dflash) {
        for (n = 0; n < dw->dflash->n_taps; n++) tap[n] = dw->dflash->tap_layer[n];
    } else if (dw && dw->nextn) {
        tap[n++] = DV_TAP_NORM_OUT;
    } else if (dw && dw->q4 && dw->q4->mtp_eh) {
        tap[n++] = DV_TAP_HC_OUT;
    }
    *n_out = n;
    if (n == 0) return NULL;
    const char *what = dw->dflash ? "a DFlash draft reads the model's hidden states at its layers"
                                  : "an MTP draft reads the model's hidden streams";
    static char why[192];
    if (opt->n_parts > 1 || opt->routes > 1 || opt->groups > 1) {
        snprintf(why, sizeof(why), "speculative decoding is off: %s, which a layer split does "
                 "not hand back yet", what);
        return why;
    }
    if (!opt->ops || !dv_op_has(opt->ops[0], set_taps) || !dv_op_has(opt->ops[0], end_taps) ||
        opt->ops[0]->set_taps(opt->part[0], tap, n) != 0 ||
        opt->ops[0]->set_taps(opt->part[0], NULL, 0) != 0) {
        snprintf(why, sizeof(why), "speculative decoding is off: %s, which this device (or "
                 "the MoE split) does not hand back", what);
        return why;
    }
    return NULL;
}

const char *batch_core_spec_refusal(const MoEConfig *mc, const BatchCoreOptions *opt) {
    /* A recurrent state on a device part undoes rejected draft rows through
     * the part's seq_arm and seq_settle (part_rollbacks): one part holding
     * every layer, whose module has them, and which takes a disarm of slot 0
     * (a part that cannot undo, the MoE split's, refuses one: it touches no
     * device state, so the probe is safe before the first step). */
    if (!opt || opt->n_parts == 0) return NULL;
    /* An MTP or DFlash draft reads the model's hidden rows, which a part
     * hands back through set_taps and end_taps (part_taps). */
    int tap[DFLASH_MAX_TAPS], n;
    const char *tw = part_taps(opt, tap, &n);
    if (tw) return tw;
    /* A state the CPU cannot step back either (LFM2's short convolutions) drafts nothing
     * anywhere: spec_ok says so, with no device reason. */
    if (!moe_is_recurrent(mc) || !transformer_spec_rollback(mc)) return NULL;
    if (opt->n_parts > 1 || opt->routes > 1)
        return "speculative decoding is off: a recurrent model (Qwen3.5/3.6, Qwen4) drafts on a "
               "GPU only when one part holds every layer (row 5-266)";
    if (!opt->ops || !dv_op_has(opt->ops[0], seq_arm) || !dv_op_has(opt->ops[0], seq_settle) ||
        !opt->ops[0]->seq_arm || !opt->ops[0]->seq_settle)
        return "speculative decoding is off: this device (or --isolate-engine) cannot undo a "
               "recurrent model's (Qwen3.5/3.6) rejected draft rows";
    if (opt->ops[0]->seq_arm(opt->part[0], 0, 0, 0) != 0)
        return "speculative decoding is off: a recurrent model's (Qwen3.5/3.6, Qwen4) rejected "
               "draft rows have no undo on the MoE split yet (row 5-266)";
    return NULL;
}

/* A recurrent model on a device part (spec_ok without the refusal above):
 * before a step, each session's draft rows arm the part's undo (seq_arm), a
 * session without drafts disarms it. A failed arm drafts nothing more for
 * the core (spec_ok 0): its next step would keep rows it cannot undo. */
static void part_arm_rollbacks(BatchCore *bc, const Group *gr) {
    const DvBackendOps *ops = bc->opt.ops[0];
    for (int o = 0, r = 0; o < gr->n_order; o++) {
        const int n = gr->count[gr->order[o]];
        int d = 0, p0 = 0;
        for (int k = 0; k < n; k++)
            if (gr->row_spec[r + k] && d++ == 0) p0 = gr->row_pos[r + k];
        if (ops->seq_arm(bc->opt.part[0], gr->part_slot[r], d ? p0 : 0, d) != 0 && d)
            bc->spec_ok = 0;
        r += n;
    }
}

/* After consume: each session that drafted settles the part's state to the
 * rows it kept (Slot.sp_kept); a failed step settles to none, as its job
 * ends. A failed settle ends the session's job (its state is not its
 * text's). */
static void part_settle_rollbacks(BatchCore *bc, const Group *gr, TernaryError err) {
    const DvBackendOps *ops = bc->opt.ops[0];
    for (int o = 0, r = 0; o < gr->n_order; o++) {
        const int n = gr->count[gr->order[o]];
        int d = 0;
        for (int k = 0; k < n; k++) d += gr->row_spec[r + k] != 0;
        Slot *sl = &bc->slots[gr->order[o]];
        if (d && ops->seq_settle(bc->opt.part[0], gr->part_slot[r],
                                 err == TN_OK ? sl->sp_kept : 0) != 0 && sl->job) {
            sl->job->g.finish = GEN_FINISH_ERROR;
            sl->job->g.done = 1;
        }
        r += n;
    }
}

int batch_core_supported(const TransformerWeights *w, const MoEConfig *mc) {
    return transformer_forward_multi_supported(w, mc);
}


/* Paged KV. MLA and Qwen3.5 page their own row shapes (kv_pool_shape_for);
 * Mamba and Nemotron-H keep contiguous slots (Mamba's state does not grow
 * with the context; Nemotron-H's attention cache lives in its own state).
 * With device parts the pool only allocates (the parts hold the KV of its
 * block ids): every part must page (its kv_blocks op answers non-zero),
 * and the server has one route (data mode's routes would need a pool
 * each) and no disk checkpoints (kv_read and kv_write name slots). */
int batch_core_paged(const MoEConfig *mc, const BatchCoreOptions *opt) {
    if (!opt || opt->kv_block_size < 0 || (mc && (mc->is_ssm || mc->is_nemotron_h))) return 0;
    if (!opt->n_parts) return 1;
    if (opt->routes > 1 || opt->kv_store || !opt->ops || !opt->part) return 0;
    for (int p = 0; p < opt->n_parts; p++)
        if (!dv_op_has(opt->ops[p], kv_blocks) || opt->ops[p]->kv_blocks(opt->part[p]) <= 0)
            return 0;
    return 1;
}

int batch_core_swa(const Config *cfg, const BatchCoreOptions *opt) {
    if (!cfg || cfg->swa_window <= 0 || !opt || !opt->n_parts || !opt->ops || !opt->part) return 0;
    for (int p = 0; p < opt->n_parts; p++)
        if (!dv_op_has(opt->ops[p], kv_blocks_swa) || opt->ops[p]->kv_blocks_swa(opt->part[p]) <= 0)
            return 0;
    return 1;
}

const char *batch_core_kv_disk(const BatchCoreOptions *opt) {
    /* Data mode: the CPU's route and the GPU's compute a prompt's KV with
     * different arithmetic but would share its checkpoint. */
    if (opt->routes > 1) return "--placement data";
    for (int p = 0; p < opt->n_parts; p++) {
        const DvBackendOps *ops = opt->ops[p];
        if (!dv_op_has(ops, kv_io_info) || !dv_op_has(ops, kv_read) || !dv_op_has(ops, kv_write))
            return ops->name;
    }
    return NULL;
}

/* ── Output ───────────────────────────────────────────────────────────── */

/* GenSession callback (device thread): keep the piece for the engine.
 * Returns non-zero to stop once the job was cancelled. */
static int job_piece(const char *piece, void *userdata) {
    BatchCoreJob *job = (BatchCoreJob *)userdata;
    if (atomic_load_explicit(job->abort, memory_order_relaxed) || job->out_oom) return 1;
    if (!piece) return 0;
    size_t n = strlen(piece);
    if (job->out_len + n + 1 > job->out_cap) {
        size_t cap = job->out_cap ? job->out_cap * 2 : 1024;
        while (cap < job->out_len + n + 1) cap *= 2;
        char *nb = (char *)realloc(job->out, cap);
        if (!nb) { job->out_oom = 1; return 1; }
        job->out = nb;
        job->out_cap = cap;
    }
    memcpy(job->out + job->out_len, piece, n + 1);
    job->out_len += n + 1;
    job->out_pieces++;
    return 0;
}

static void push_done(BatchCore *bc, BatchCoreJob *j) {
    uintptr_t head = atomic_load(&bc->done);
    do j->next = (BatchCoreJob *)head;
    while (!atomic_compare_exchange_weak(&bc->done, &head, (uintptr_t)j));
}

/* ── Slots and KV budget ──────────────────────────────────────────────── */

static long long kv_need(const GenSession *g, const Config *cfg) {
    long long need = (long long)g->n_prompt + (g->max_tokens > 0 ? g->max_tokens : 0);
    return need < cfg->seq_len ? need : cfg->seq_len;
}

/* Paged: positions rounded up to whole blocks. */
static long long blocks_pos(const BatchCore *bc, long long n) {
    if (!bc->paged) return n;
    long long bs = bc->pool.block_size;
    return (n + bs - 1) / bs * bs;
}

/* KV positions slot sl holds now. */
static long long slot_held(const BatchCore *bc, const Slot *sl) {
    return bc->paged ? (long long)sl->n_blocks * bc->pool.block_size : sl->s->kv_committed;
}

/* KV positions slot sl counts against the budget: what it holds (a
 * contiguous slot commits prompt + max_tokens when its job starts). */
static long long slot_reserved(const BatchCore *bc, const Slot *sl) {
    return slot_held(bc, sl);
}

long long batch_core_kv_committed(const BatchCore *bc) {
    if (bc && bc->paged) return (long long)(bc->pool.n_blocks - bc->pool.n_free) * bc->pool.block_size;
    long long t = 0;
    for (int i = 0; bc && i < bc->opt.n_slots; i++) t += bc->slots[i].s->kv_committed;
    return t;
}

/* Notes the positions held now, for readers on other threads
 * (batch_core_kv_held), and as the peak when they are the most so far. On
 * the thread that plans (it alone moves the pool's free count), after
 * each thing that moves it: a step's plan, a boundary, the jobs' end. */
static void note_kv_held(BatchCore *bc) {
    const long long now = batch_core_kv_committed(bc);
    atomic_store(&bc->kv_held, now);
    if (now > atomic_load(&bc->kv_peak)) atomic_store(&bc->kv_peak, now);
}

long long batch_core_kv_held(const BatchCore *bc) { return bc ? atomic_load(&bc->kv_held) : 0; }
long long batch_core_kv_peak(const BatchCore *bc) { return bc ? atomic_load(&bc->kv_peak) : 0; }
long long batch_core_kv_waits(const BatchCore *bc) { return bc ? atomic_load(&bc->kv_waits) : 0; }

long long batch_core_kv_committed_swa(const BatchCore *bc) {
    if (!bc || !bc->swa) return 0;
    return (long long)(bc->pool_swa.n_blocks - bc->pool_swa.n_free) * bc->pool_swa.block_size;
}

long long batch_core_kv_budget(const BatchCore *bc) { return bc ? bc->opt.kv_budget_tokens : 0; }

long long batch_core_preemptions(const BatchCore *bc) { return bc ? atomic_load(&bc->preemptions) : 0; }
long long batch_core_cached_writes(const BatchCore *bc) {
    return bc ? atomic_load(&bc->cached_writes) : 0;
}

long long batch_core_spec_proposed(const BatchCore *bc) { return bc ? atomic_load(&bc->spec_proposed) : 0; }

long long batch_core_spec_accepted(const BatchCore *bc) { return bc ? atomic_load(&bc->spec_accepted) : 0; }

int batch_core_kv_block(const BatchCore *bc) { return bc && bc->paged ? bc->pool.block_size : 0; }

/* Each core's trace id, in creation order from 1 (wraps past 16 bits: two
 * cores then share one, and a trace counts both's steps). */
static atomic_uint g_trace_ids;

unsigned batch_core_trace_id(const BatchCore *bc) { return bc ? bc->trace_id : 0; }

int batch_core_admission(const BatchCore *bc) {
    return bc && bc->paged ? bc->opt.admission : BATCH_CORE_ADMIT_RESERVE;
}

const char *batch_core_admission_refusal(const MoEConfig *mc, const BatchCoreOptions *opt) {
    if (!opt || opt->admission != BATCH_CORE_ADMIT_ESTIMATE || batch_core_paged(mc, opt))
        return NULL;
    if (opt->n_parts) return "--admission estimate: these --device parts keep each request's KV "
                             "whole (data mode, --kv-disk-dir or a tensor-parallel part) "
                             "and cannot be preempted; use --admission reserve";
    if (moe_is_recurrent(mc)) return "--admission estimate: these recurrent models (Mamba, "
                                     "Nemotron-H) keep their state per request and cannot be "
                                     "preempted; use --admission reserve";
    return "--admission estimate: these slots keep contiguous KV; use --admission reserve";
}

long long batch_core_prefill_rows(const BatchCore *bc) { return bc ? atomic_load(&bc->prefill_rows) : 0; }
long long batch_core_kvio_pieces(const BatchCore *bc) {
    return bc ? atomic_load(&bc->kvio_pieces) : 0;
}

long long batch_core_prefill_declined(const BatchCore *bc) {
    return bc ? atomic_load(&bc->prefill_declined) : 0;
}
int batch_core_prefill_floor(const BatchCore *bc) {
    return bc && bc->opt.prefill_ops ? atomic_load(&bc->pf_floor) : 0;
}
int batch_core_prefill_off(const BatchCore *bc) {
    return bc && bc->opt.prefill_ops ? atomic_load(&bc->pf_off) : 0;
}
long long batch_core_prefill_chunks(const BatchCore *bc, int cpu) {
    return bc ? atomic_load(&bc->pf_chunks[cpu != 0]) : 0;
}

/* Drops slot sl's hold on its copy-on-write source block (Slot.cow_src),
 * once no part still has to copy it or when the job ends first. Called
 * between the slot's steps only, so no copy of it is in flight. */
static void cow_release(BatchCore *bc, Slot *sl) {
    if (sl->cow_src < 0) return;
    (void)kv_pool_unref(&bc->pool, sl->cow_src);
    sl->cow_src = -1;
}

/* Gives slot sl's KV memory back; returns the positions released. */
static long long slot_free_kv(BatchCore *bc, Slot *sl) {
    if (!bc->paged) return bc->opt.n_parts ? 0 : run_state_kv_release(sl->s, bc->cfg);
    long long n = slot_held(bc, sl);
    cow_release(bc, sl);
    /* Tail first: the cached free list then evicts a prefix's last blocks
     * before its first ones. */
    for (int b = sl->n_blocks - 1; b >= 0; b--) {
        (void)kv_pool_unref(&bc->pool, sl->table[b]);
        if (bc->swa && b >= sl->swa_lo) (void)kv_pool_unref(&bc->pool_swa, sl->table_swa[b]);
    }
    sl->n_blocks = sl->n_hashed = sl->swa_lo = 0;
    sl->chain = -1;
    return n;
}

static void slot_release_kv(BatchCore *bc, Slot *sl) {
    prefix_cache_reset(sl->pc);   /* the cached prefix is about to vanish */
    sl->tail_blk = -1;
    (void)slot_free_kv(bc, sl);
}

/* With a prefill device (opt.prefill_ops) a prompt's KV must come out the
 * same whatever the caches held, or a cache hit would change a greedy
 * request's answer: the device and the CPU round differently, and the
 * device's bits for a row depend on the chunk it ran in. So cached KV is
 * reused only up to a multiple of the device's chunk (prefill_max_rows):
 * the prompt's chunks then start at the same positions as on a cold run
 * and every row gets the bits it got the first time. 0: no device, any
 * length is reused, and so for a job g whose prompt the CPU computes
 * (GenSession.kv_cpu: admitted while the device was off, row 5-48);
 * g NULL asks about the core. */
static int dev_chunk(const BatchCore *bc, const GenSession *g) {
    return bc->opt.prefill_ops && !(g && g->kv_cpu) ? bc->opt.prefill_max_rows : 0;
}

/* m cached positions, cut to what job g may reuse (dev_chunk). */
static int dev_align(const BatchCore *bc, const GenSession *g, int m) {
    int c = dev_chunk(bc, g);
    return c > 0 ? m - m % c : m;
}

/* The fewest prompt rows a device chunk takes (row 5-47): below them the
 * CPU runs the rows in less time than the device runs its fixed-shape
 * chunk (pf_floor_note), else opt.prefill_min_rows until both are measured. */
static int dev_floor(const BatchCore *bc) {
    return atomic_load_explicit(&bc->pf_floor, memory_order_relaxed);
}

/* Where a cold run of g's prompt stops computing on the prefill device:
 * its chunks of prefill_max_rows from 0, the last one too when it has at
 * least dev_floor rows (device_chunk); the rest is the CPU's. */
static int dev_cold_end(const BatchCore *bc, const GenSession *g) {
    int a = dev_align(bc, g, g->n_prompt);
    return g->n_prompt - a >= dev_floor(bc) ? g->n_prompt : a;
}

/* Whether job reuses cached KV here. shortcut: contiguous KV with a
 * prefill device reuses none (gen_session_start's own match would need
 * dev_align too); the server's prefill device always runs paged. */
static int job_cache(const BatchCore *bc, const BatchCoreJob *job) {
    return job->use_cache && !bc->recurrent && !bc->swa && (bc->paged || !dev_chunk(bc, NULL));
}

/* How much of job's prompt slot sl's prefix record can give it: none when
 * the record was written under another KvKey (adapter, salt, steering,
 * device). */
static int slot_match(const BatchCore *bc, const Slot *sl, const BatchCoreJob *job) {
    if (!job_cache(bc, job) || !sl->pc) return 0;
    if (!kv_key_equal(sl->pc->key, gen_session_kv_key(&job->g))) return 0;
    const int m = prefix_cache_match(sl->pc, job->g.prompt_tokens, job->g.n_prompt);
    return dev_align(bc, &job->g, m);
}

/* Paged: the most positions of job's n_known known tokens that cached
 * blocks may give it, so that every row the job then computes lies past
 * them: a block that is registered (another slot may read it) is never
 * written. A prompt row computed again starts at n_prompt - min_tail
 * (gen_session_start, gen_session_rebind; two rows on device parts), a
 * preempted job past its prompt at its last known token. A prefill
 * device's job reuses only prompt positions (a preempted one's generated
 * rows were the CPU's) up to a chunk boundary. */
static int reuse_limit(const BatchCore *bc, const BatchCoreJob *job, int n_known) {
    const GenSession *g = &job->g;
    const int past = g->started && g->step >= g->n_prompt - 1;
    int lim = n_known - (past || g->min_tail < 1 ? 1 : g->min_tail);
    if (dev_chunk(bc, g) && lim > g->n_prompt) lim = g->n_prompt;
    return dev_align(bc, g, lim);
}

/* Paged with copy-on-write (bc->cow), after slot_match_blocks' whole
 * blocks (sl->n_blocks of them): up to lim more of tok's positions, from
 * a block that extends the chain only in part. First the slot's own last
 * partial block, which its previous job left private and free
 * (Slot.tail_*): taken back as it is when the chain and the tokens still
 * lead to it. Else the registered block extending the chain that shares
 * the most of tok's next tokens: a fresh block takes a copy of those rows
 * on every part before the job's first step (Slot.cow_*), so the cached
 * block is never written. Returns the positions it adds (0: none, or no
 * free block for the copy). */
static int slot_match_partial(BatchCore *bc, Slot *sl, const int *tok, int lim, KvKey key) {
    const int bs = bc->pool.block_size, i = sl->n_blocks, parent = i ? sl->table[i - 1] : -1;
    const int *t = tok + (size_t)i * bs;
    const int tail = sl->tail_blk;
    sl->tail_blk = -1;   /* a record for this job's start only */
    if (lim >= bs) lim = bs - 1;
    if (lim <= 0) return 0;
    int m = 0;
    if (tail >= 0 && sl->tail_parent == parent && kv_key_equal(sl->tail_key, key) &&
        (parent < 0 || bc->pool.gen[parent] == sl->tail_pgen)) {
        while (m < sl->tail_n && m < lim && sl->tail_tok[m] == t[m]) m++;
        if (m > 0 && kv_pool_reclaim(&bc->pool, tail, sl->tail_gen)) {
            sl->table[sl->n_blocks++] = tail;
            return m;
        }
    }
    const int src = kv_pool_longest_child(&bc->pool, parent, t, lim, key, &m);
    if (src < 0 || m <= 0) return 0;
    kv_pool_take(&bc->pool, src);   /* held: nobody hands it out before the copies */
    const int dst = kv_pool_alloc(&bc->pool);
    if (dst < 0) {
        (void)kv_pool_unref(&bc->pool, src);
        return 0;
    }
    sl->table[sl->n_blocks++] = dst;
    sl->cow_src = src;
    sl->cow_dst = dst;
    sl->cow_n = m;
    sl->cow_at = i;
    atomic_store(&sl->cow_left, (1u << bc->opt.n_parts) - 1u);
    return m;
}

/* Paged, at the start of a job that may use cached KV: the longest chain
 * of cached blocks matching its prompt goes into the slot's table, never
 * a block a row it computes falls in (reuse_limit), and the slot's prefix
 * record says so, so gen_session_start
 * starts after them. The slot holds no blocks before. */
static int slot_match_blocks(BatchCore *bc, Slot *sl, const BatchCoreJob *job) {
    int n_known;
    const int bs = bc->pool.block_size, *tok = gen_session_known_tokens(&job->g, &n_known);
    const int max = reuse_limit(bc, job, n_known) / bs;
    const KvKey key = gen_session_kv_key(&job->g);
    uint64_t h = 0;
    int i = 0;
    for (; i < max; i++) {
        h = kv_pool_hash(h, tok + (size_t)i * bs, bs, key);
        int b = kv_pool_lookup(&bc->pool, i ? sl->table[i - 1] : -1, h, tok + (size_t)i * bs, key);
        if (b < 0) break;
        kv_pool_take(&bc->pool, b);
        sl->table[i] = b;
        sl->bhash[i] = h;
    }
    while (dev_align(bc, &job->g, i * bs) != i * bs) (void)kv_pool_unref(&bc->pool, sl->table[--i]);
    sl->n_blocks = sl->n_hashed = i;
    sl->chain = i ? sl->table[i - 1] : -1;
    const int part = bc->cow && !job->fetch && !dev_chunk(bc, &job->g)
                         ? slot_match_partial(bc, sl, tok, reuse_limit(bc, job, n_known) - i * bs,
                                              key)
                         : 0;
    const int have = i * bs + part;
    memcpy(sl->pc->tokens, tok, (size_t)have * sizeof(int));
    sl->pc->n = have;
    sl->pc->key = key;   /* the blocks matched under it */
    return have;
}

/* Paged: blocks the job's known tokens need beyond its cached ones, at
 * admission (the next row's block included). */
static long long blocks_to_start(const BatchCore *bc, const BatchCoreJob *job) {
    int n_known, bs = bc->pool.block_size;
    (void)gen_session_known_tokens(&job->g, &n_known);
    return (n_known + bs - 1) / bs;
}

/* Paged, --admission reserve: blocks the job holds when it ends, its
 * prompt plus max_tokens (as kv_need), at most one context. */
static long long blocks_at_end(const BatchCore *bc, const BatchCoreJob *job) {
    long long bs = bc->pool.block_size;
    return (kv_need(&job->g, bc->cfg) + bs - 1) / bs;
}

/* With sliding blocks: the most of them a sequence of n full blocks holds
 * after a step (0 without). */
static long long swa_need(const BatchCore *bc, long long n) {
    return !bc->swa ? 0 : n < bc->swa_keep ? n : bc->swa_keep;
}

/* Paged, after a step: offers slot sl's newly full blocks to the cache,
 * keyed by the tokens its prefix record holds for them. A block whose
 * parent is not cached (another slot registered the same prefix first)
 * stays private, and so do the blocks after it. */
static void slot_register_blocks(BatchCore *bc, Slot *sl) {
    if (!sl->job || !job_cache(bc, sl->job) || !sl->job->g.pcache) return;
    const int bs = bc->pool.block_size;
    /* Stored events name the session. */
    bc->pool.ev_session = sl->job->gp ? sl->job->gp->session_id : NULL;
    int full = sl->pc->n / bs;
    /* With a prefill device or prompt_kv, the blocks a cold run fills
     * alike only (canon): not a decode row's (a later prompt computes that
     * position on the device, or in a prompt row's kernels), nor rows the
     * CPU ran for a declined chunk. */
    const GenSession *g = &sl->job->g;
    if ((sl->prompt_kv || dev_chunk(bc, g)) && full > sl->canon / bs) full = sl->canon / bs;
    const KvKey key = gen_session_kv_key(g);
    for (int i = sl->n_hashed; i < full && i < sl->n_blocks; i++) {
        const int *tok = sl->pc->tokens + (size_t)i * bs;
        uint64_t h = kv_pool_hash(i ? sl->bhash[i - 1] : 0, tok, bs, key);
        sl->bhash[i] = h;
        sl->n_hashed = i + 1;
        if (dev_chunk(bc, g)) {
            /* A block another slot registered first holds the same bits
             * (canon: a device chunk's rows do not depend on the rows after
             * them), so the chain goes on through it: this slot recomputed
             * a prefix shorter than a chunk (dev_align) that a shorter
             * prompt had cached. */
            if (i && sl->chain < 0) continue;
            int twin = kv_pool_lookup(&bc->pool, sl->chain, h, tok, key);
            /* With a twin, this admits it (kv_pool_admit_second). */
            kv_pool_register(&bc->pool, sl->table[i], sl->chain, h, tok, key);
            sl->chain = twin >= 0 ? twin : sl->table[i];
            continue;
        }
        if (i == 0 || bc->pool.cached[sl->table[i - 1]])
            kv_pool_register(&bc->pool, sl->table[i], i ? sl->table[i - 1] : -1, h, tok, key);
    }
    bc->pool.ev_session = NULL;   /* the job's string; it may be freed before the next call */
}

/* Paged with copy-on-write, a job ending on slot sl: when its KV ends
 * inside a block, which is the slot's own (a partial block is never
 * registered, so never shared), the slot remembers it (Slot.tail_*) and
 * gives it back to the pool last, after every other plain free block, so
 * the slot's next job may take it back as it is. Not a block some part has
 * still to copy (Slot.cow_*: the job ended before its first step, or that
 * step failed): its rows are not there. */
static void slot_keep_tail(BatchCore *bc, Slot *sl) {
    const int bs = bc->pool.block_size, i = sl->pc->n / bs, n = sl->pc->n % bs;
    sl->tail_blk = -1;
    if (!bc->cow || n == 0 || i >= sl->n_blocks || i < sl->n_hashed) return;
    if (sl->cow_src >= 0 && atomic_load(&sl->cow_left) != 0) return;
    const int parent = i ? sl->table[i - 1] : -1;
    sl->tail_gen = bc->pool.gen[sl->table[i]];
    sl->tail_parent = parent;
    sl->tail_pgen = parent >= 0 ? bc->pool.gen[parent] : 0;
    sl->tail_n = n;
    sl->tail_key = sl->pc->key;   /* the job's (slot_match_blocks, gen_session_start) */
    memcpy(sl->tail_tok, sl->pc->tokens + (size_t)i * bs, (size_t)n * sizeof(int));
    while (sl->n_blocks > i + 1) (void)kv_pool_unref(&bc->pool, sl->table[--sl->n_blocks]);
    if (kv_pool_unref_last(&bc->pool, sl->table[i]) == 0) sl->tail_blk = sl->table[i];
    sl->n_blocks = i;
}

/* A slot's job has ended: paged, its blocks go back to the pool (its full
 * ones stay findable in the block cache), and the slot holds nothing. */
static void slot_job_ended(BatchCore *bc, Slot *sl) {
    /* A disk load that failed on a part left its KV there undefined. */
    if (atomic_exchange(&sl->kv_bad, 0)) prefix_cache_reset(sl->pc);
    /* What the record keeps, the slot's next job may take: the KV of a
     * contiguous slot, or the last partial block below. */
    if (sl->prompt_kv) prefix_cache_truncate(sl->pc, sl->canon);
    if (!bc->paged) return;
    slot_keep_tail(bc, sl);
    (void)slot_free_kv(bc, sl);
    prefix_cache_reset(sl->pc);
}

/* Paged: one more block for slot sl's next positions, and with sliding
 * blocks (bc->swa) its sliding block beside it; 0, or -1 when a pool has
 * none free (then neither is taken). */
static int slot_take_block(BatchCore *bc, Slot *sl) {
    const int w = bc->swa ? kv_pool_alloc(&bc->pool_swa) : 0;
    if (w < 0) return -1;
    const int b = kv_pool_alloc(&bc->pool);
    if (b < 0) {
        if (bc->swa) (void)kv_pool_unref(&bc->pool_swa, w);
        return -1;
    }
    sl->table[sl->n_blocks] = b;
    if (bc->swa) sl->table_swa[sl->n_blocks] = w;
    sl->n_blocks++;
    return 0;
}

/* Paged: gives slot sl's last block back (both kinds). */
static void slot_drop_block(BatchCore *bc, Slot *sl) {
    sl->n_blocks--;
    (void)kv_pool_unref(&bc->pool, sl->table[sl->n_blocks]);
    if (bc->swa && sl->n_blocks >= sl->swa_lo)
        (void)kv_pool_unref(&bc->pool_swa, sl->table_swa[sl->n_blocks]);
    if (sl->swa_lo > sl->n_blocks) sl->swa_lo = sl->n_blocks;
}

/* Paged: blocks for slot sl's positions [0, n_pos), as far as the pool
 * has free blocks. Returns the positions the slot now covers. */
static int slot_grow(BatchCore *bc, Slot *sl, int n_pos) {
    int bs = bc->pool.block_size;
    while (sl->n_blocks * bs < n_pos && slot_take_block(bc, sl) == 0) {}
    return sl->n_blocks * bs;
}

/* Paged, a new job back from its checkpoint read (fetch_leaves): when the
 * read holds more of its prompt than the block cache gave (`matched`
 * positions), the slot takes blocks for that much (as many as are free),
 * the checkpoint's rows are copied in after the cached ones, and the
 * slot's prefix record says so (gen_session_kv_place). Returns the
 * positions the slot now holds; the blocks it took and did not fill go
 * back. A copy on the boundary thread: the read ran off it. Frees the
 * read. */
static int slot_load_disk(BatchCore *bc, Slot *sl, BatchCoreJob *job, int matched) {
    BatchCoreFetch *f = job->fetch;
    job->fetch = NULL;
    if (!f->kv || f->m <= matched) {
        (void)gen_session_kv_place(&job->g, sl->s, sl->pc, NULL, 0, matched, 0, f->held);
        batch_core_fetch_free(f);
        return matched;
    }
    int n_known;
    (void)gen_session_known_tokens(&job->g, &n_known);
    const int bs = bc->pool.block_size;
    int have_blocks = sl->n_blocks;
    int room = slot_grow(bc, sl, n_known - 1);
    int m = gen_session_kv_place(&job->g, sl->s, sl->pc, f->kv, f->m, matched, room, f->held);
    batch_core_fetch_free(f);
    if (dev_align(bc, &job->g, m) < m) {   /* a prefill device: to a chunk boundary (dev_chunk) */
        m = dev_align(bc, &job->g, m);
        prefix_cache_truncate(sl->pc, m);
    }
    int keep = (m + bs - 1) / bs;
    if (keep < have_blocks) keep = have_blocks;
    while (sl->n_blocks > keep) slot_drop_block(bc, sl);
    return m;
}

/* Paged: the positions of job's prompt the block cache holds now (the
 * chain slot_match_blocks would take for a job that has not started),
 * without taking them. */
static int cached_prefix(const BatchCore *bc, const BatchCoreJob *job) {
    const int bs = bc->pool.block_size, max = reuse_limit(bc, job, job->g.n_prompt) / bs;
    const int *tok = job->g.prompt_tokens;
    const KvKey key = gen_session_kv_key(&job->g);
    uint64_t h = 0;
    int b = -1, i = 0;
    for (; i < max; i++) {
        h = kv_pool_hash(h, tok + (size_t)i * bs, bs, key);
        b = kv_pool_lookup(&bc->pool, b, h, tok + (size_t)i * bs, key);
        if (b < 0) break;
    }
    return i * bs;
}

/* Device parts: the most positions of job's prompt a free slot holds
 * live (the slot it takes may hold fewer; the read starts at 0 anyway). */
static int live_prefix(const BatchCore *bc, const BatchCoreJob *job) {
    int best = 0;
    for (int i = 0; i < bc->opt.n_slots; i++) {
        const Slot *sl = &bc->slots[i];
        const int m = sl->job ? 0 : slot_match(bc, sl, job);
        if (m > best) best = m;
    }
    return best;
}

/* Paged or on device parts, a job just prepared: when the disk KV store
 * applies to it, the job leaves the core for a read
 * (batch_core_take_fetch), so the boundary never waits for the store, and
 * comes back with it (batch_core_readd): the KV of a longer prefix than
 * the block cache (or a free slot's live prefix) holds, if the store has
 * one and, on parts, loading it pays (kvio_fetch_pays), and in any case
 * the longest prefix the store holds, so the
 * prompt's checkpoint is copied only when it is worth a write. Returns 1
 * when it left; without memory for the read it stays and starts without a
 * load. */
static int fetch_leaves(BatchCore *bc, BatchCoreJob *j) {
    if (!(bc->paged || bc->kvio_on) || !job_cache(bc, j)) return 0;
    const int max = gen_session_kv_wants(&j->g, bc->slots[0].s, bc->slots[0].pc);
    if (max <= 0) return 0;
    const int have = bc->paged ? cached_prefix(bc, j) : live_prefix(bc, j);
    const int n = j->g.n_prompt;
    BatchCoreFetch *f = (BatchCoreFetch *)calloc(1, sizeof(*f));
    int *tok = (int *)malloc((size_t)n * sizeof(int));
    if (!f || !tok) {
        free(f);
        free(tok);
        return 0;
    }
    /* The read's own copy: a restart ends the session while it runs. */
    memcpy(tok, j->g.prompt_tokens, (size_t)n * sizeof(int));
    f->store = j->gp->kv_store;
    f->key = gen_session_kv_key(&j->g);
    f->tokens = tok;
    f->n = n;
    f->have = have;
    f->max = max;
    f->held = -1;
    f->dev = bc->kvio_on ? bc : NULL;
    j->fetch = f;
    atomic_fetch_sub(&bc->n_waiting, 1);
    uintptr_t head = atomic_load(&bc->fetching);
    do j->next = (BatchCoreJob *)head;
    while (!atomic_compare_exchange_weak(&bc->fetching, &head, (uintptr_t)j));
    return 1;
}

/* A job that was prepared and never started ends: its session and its
 * read go. */
static void end_unstarted(BatchCoreJob *j) {
    if (j->prepared) gen_session_end(&j->g);
    batch_core_fetch_free(j->fetch);
    j->fetch = NULL;
}

/* KV positions all slots would reserve if job started on slot idx. */
static long long kv_after(const BatchCore *bc, int idx, const BatchCoreJob *job) {
    long long t = 0;
    for (int i = 0; i < bc->opt.n_slots; i++) if (i != idx) t += slot_reserved(bc, &bc->slots[i]);
    long long own = slot_held(bc, &bc->slots[idx]), need = blocks_pos(bc, kv_need(&job->g, bc->cfg));
    return t + (own > need ? own : need);
}

/* Free slot for job (2026-11-11). Taking a slot keeps the part of its cache
 * this prompt shares and discards the rest, so:
 *  1. the slot sharing the most with the prompt, when that is at least half
 *     of what the slot holds (llama.cpp keeps a slot when f_keep >= 0.5,
 *     server-context.cpp); a repeated prompt matches its old slot's prompt
 *     but not the reply tokens after it;
 *  2. else an empty slot, if the job fits there without evicting another
 *     slot's KV (an eviction would lose that prefix anyway);
 *  3. else the slot sharing the most, the least recently used on a tie.
 * Before, the longest match always won: prompts sharing only the chat
 * template and "Request " (26 tokens) all went to one slot, each overwrote
 * the last one's prefix, and repeating a prompt reused 26 of 516 tokens
 * while the other slots sat empty. */
static int pick_slot(const BatchCore *bc, int s0, int s1, const BatchCoreJob *job, int *match_out) {
    int empty = -1, keep = -1, keep_m = 0, any = -1, any_m = -1;
    long long budget = bc->opt.kv_budget_tokens;
    for (int i = s0; i < s1; i++) {
        const Slot *sl = &bc->slots[i];
        if (sl->job || atomic_load(&sl->kv_reading)) continue;
        int held = sl->pc ? sl->pc->n : 0;
        int m = slot_match(bc, sl, job);
        if (m > any_m || (m == any_m && sl->admit_seq < bc->slots[any].admit_seq)) { any = i; any_m = m; }
        if (held == 0) {
            if (empty < 0 && (budget <= 0 || kv_after(bc, i, job) <= budget)) empty = i;
            continue;
        }
        if (2 * m >= held && m > keep_m) { keep = i; keep_m = m; }
    }
    int best = keep >= 0 ? keep : empty >= 0 ? empty : any;
    *match_out = best == any ? any_m : best >= 0 ? slot_match(bc, &bc->slots[best], job) : 0;
    return best;
}

/* Makes room for job on slot `idx`; returns 1 when it may start now. */
static int kv_make_room(BatchCore *bc, int idx, int match, const BatchCoreJob *job) {
    long long budget = bc->opt.kv_budget_tokens;
    /* Paged: a job starts when the pool has free blocks (cached free ones
     * count: they are reused when needed) for its prompt; running jobs grow
     * block by block, and when the pool runs dry the newest is preempted
     * (plan). Spoken for: the blocks running jobs still need for their
     * prompts, and one more each for their next row, so a job just
     * admitted (or resumed) is not preempted again at once. */
    if (bc->paged) {
        (void)idx; (void)match;
        /* --admission reserve: spoken for is every running job's growth to
         * its end, and the new job needs its end too, so a running job
         * always finds its next block and none is preempted. A lone job
         * whose end exceeds the pool would never start: it starts alone,
         * as estimate's would, and the pool (at least one context) holds
         * it. */
        const int reserve = bc->opt.admission == BATCH_CORE_ADMIT_RESERVE;
        long long spoken = 0, spoken_swa = 0;
        for (int i = 0; i < bc->opt.n_slots; i++) {
            const Slot *sl = &bc->slots[i];
            if (!sl->job) continue;
            const long long end =
                reserve ? blocks_at_end(bc, sl->job) : blocks_to_start(bc, sl->job);
            long long want = end - sl->n_blocks;
            spoken += (want > 0 ? want : 0) + (reserve ? 0 : 1);
            /* Sliding blocks: a sequence holds at most swa_keep of them. */
            want = swa_need(bc, end) - (sl->n_blocks - sl->swa_lo);
            spoken_swa += (want > 0 ? want : 0) + (reserve ? 0 : 1);
        }
        long long need = reserve ? blocks_at_end(bc, job) : blocks_to_start(bc, job);
        if (atomic_load(&bc->n_active) == 0) return 1;
        return need + spoken <= bc->pool.n_free &&
               (!bc->swa || swa_need(bc, need) + spoken_swa <= bc->pool_swa.n_free);
    }
    if (budget <= 0) return 1;
    long long need = blocks_pos(bc, kv_need(&job->g, bc->cfg));
    for (;;) {
        Slot *own = &bc->slots[idx];
        long long own_c = slot_held(bc, own);
        if (kv_after(bc, idx, job) <= budget) return 1;
        /* Release the idle slot holding the most memory. */
        int victim = -1;
        for (int i = 0; i < bc->opt.n_slots; i++) {
            Slot *sl = &bc->slots[i];
            if (i == idx || sl->job || slot_held(bc, sl) <= 0) continue;
            if (victim < 0 || slot_held(bc, sl) > slot_held(bc, &bc->slots[victim])) victim = i;
        }
        if (victim >= 0) { slot_release_kv(bc, &bc->slots[victim]); continue; }
        if (own_c > need && match == 0 && slot_free_kv(bc, own) > 0) {
            prefix_cache_reset(own->pc);
            continue;
        }
        /* Active jobs hold the rest: wait for one to finish, unless none is
         * running (then nothing would ever free it). */
        return atomic_load(&bc->n_active) == 0;
    }
}

static int slot_group(const BatchCore *bc, int idx) {
    for (int g = 0; g < bc->n_groups; g++)
        if (idx >= bc->grp[g].s0 && idx < bc->grp[g].s1 && bc->routes > 1) return g;
    return -1;
}

/* The pipeline (groups > 1, one route): whether n active jobs spread
 * over the groups (pipe_min_jobs or more), or all run in group 0. */
static int pipe_pays(const BatchCore *bc, int n) {
    return bc->n_groups > 1 && bc->routes == 1 && n >= bc->opt.pipe_min_jobs;
}

/* The pipeline group with the fewest jobs other than `except` (-1: none
 * excepted); ties go to the lowest index. */
static int fewest_jobs(const BatchCore *bc, int except) {
    int best = -1, best_n = 0;
    for (int g = 0; g < bc->n_groups; g++) {
        if (g == except) continue;
        int n = atomic_load(&bc->grp[g].n_jobs);
        if (best < 0 || n < best_n) { best = g; best_n = n; }
    }
    return best;
}

/* ── KV I/O with device parts (--kv-disk-dir, row 3-56) ─────────────────
 *
 * A device part's KV is on the device, so a checkpoint reads it out with
 * the part's kv_read and a load writes it in with kv_write. Those must run
 * on the part's device thread with no step in flight on the part, and in
 * order with the steps: the I/O is queued per part (kvio_push) and drained
 * by kvio_drain, which takes the part through holder[] as a stage does, so
 * the two exclude each other. A step that begins on a part drains it first
 * (batch_core_run), so it reads what every load queued before it wrote; a
 * group with nothing to step drains its parts in a run of its own
 * (batch_core_next). */

static int part_device(const BatchCore *bc, int p);
static int stage_device(const BatchCore *bc, int gi, int p);

static void kvio_push(BatchCore *bc, int p, KvIo *io) {
    (void)xtc_amutex_lock(bc->kvio_mu, -1);
    io->next = NULL;
    if (bc->kvio_tail[p]) bc->kvio_tail[p]->next = io;
    else bc->kvio_head[p] = io;
    bc->kvio_tail[p] = io;
    atomic_fetch_add(&bc->kvio_n[p], 1);
    (void)xtc_amutex_unlock(bc->kvio_mu);
}

static KvIo *kvio_pop(BatchCore *bc, int p) {
    (void)xtc_amutex_lock(bc->kvio_mu, -1);
    KvIo *io = bc->kvio_head[p];
    if (io) {
        bc->kvio_head[p] = io->next;
        if (!bc->kvio_head[p]) bc->kvio_tail[p] = NULL;
        atomic_fetch_sub(&bc->kvio_n[p], 1);
    }
    (void)xtc_amutex_unlock(bc->kvio_mu);
    return io;
}

/* Ends io's share of its move: the last part to finish hands a read's
 * checkpoint to the store (or drops it when a part failed) and frees the
 * shared state. */
static void kvio_finish(BatchCore *bc, KvIo *io, int failed) {
    KvIoShared *sh = io->sh;
    if (failed) atomic_store(&sh->failed, 1);
    if (failed && io->write) atomic_store(&bc->slots[io->idx].kv_bad, 1);
    if (!io->write) atomic_fetch_sub(&bc->slots[io->idx].kv_reading, 1);
    free(io);
    if (atomic_fetch_sub(&sh->left, 1) != 1) return;
    if (sh->c && atomic_load(&sh->failed)) kvstore_put_abort(bc->kvio_store, sh->c);
    else if (sh->c) (void)kvstore_put_end(bc->kvio_store, sh->c, sh->key);
    free(sh->src);
    free(sh);
}

/* kvio_run compares a part's DvKvType with the store's KvDiskKvType. */
typedef char kv_disk_types_are_dv_kv_types[(int)KV_DISK_F16 == (int)DV_KV_F16 &&
                                                   (int)KV_DISK_Q8 == (int)DV_KV_Q8 &&
                                                   (int)KV_DISK_F32 == (int)DV_KV_F32
                                               ? 1
                                               : -1];

/* Runs positions [a, b) of io on part p: its layers of them between the
 * part's rows ([pos][its layers][K then V][nh][hd], DvKvIo) and the
 * checkpoint's payload ([pos][K: L][nh][hd] then [V: L][nh][hd],
 * kv_disk_gather's order, row 0 at io->p0). A row moves as bytes when the
 * part keeps the store's element type (KvDiskModel.kv_type, the parts'
 * own: kv_store_setup), else through F32 (a CPU part's F32 beside a GPU
 * part's F16 makes an F32 store). Returns 0 or -1. */
static int kvio_run(BatchCore *bc, int p, const KvIo *io, int a, int b) {
    const DvBackendOps *ops = bc->opt.ops[p];
    const DvKvIo *in = &bc->kvio_info[p];
    const KvDiskModel *m = &bc->kvio_store->model;
    const int n = b - a, nl = in->l1 - in->l0, same = in->type == m->kv_type;
    const size_t he = (size_t)in->n_kv_heads * in->head_dim;   /* one layer's K (or V) */
    const size_t part_row = dv_kv_bytes(in->type, he), disk_row = dv_kv_bytes(m->kv_type, he);
    const size_t pos_bytes = kv_disk_bytes_per_pos(m), half = (size_t)m->n_layers * disk_row;
    unsigned char *raw = (unsigned char *)malloc((size_t)n * in->bytes_per_pos);
    float *f = same ? NULL : (float *)malloc(he * sizeof(float));
    int rc = raw && (same || f) ? 0 : -1;
    unsigned char *pay = (unsigned char *)(io->write ? io->sh->src : io->sh->c->kv) +
                         (size_t)(a - io->p0) * pos_bytes;
    if (rc == 0 && !io->write) rc = ops->kv_read(bc->opt.part[p], io->slot, a, b, raw);
    for (int q = 0; rc == 0 && q < n; q++)
        for (int l = 0; rc == 0 && l < nl; l++)
            for (int kv = 0; rc == 0 && kv < 2; kv++) {
                unsigned char *pr = raw + ((size_t)q * 2 * nl + (size_t)l * 2 + kv) * part_row;
                unsigned char *dr = pay + (size_t)q * pos_bytes + (size_t)kv * half +
                                    (size_t)(in->l0 + l) * disk_row;
                if (same) memcpy(io->write ? pr : dr, io->write ? dr : pr, part_row);
                else if (io->write)
                    rc = dv_kv_to_f32(m->kv_type, dr, he, f) || dv_kv_from_f32(in->type, f, he, pr);
                else
                    rc = dv_kv_to_f32(in->type, pr, he, f) || dv_kv_from_f32(m->kv_type, f, he, dr);
            }
    if (rc == 0 && io->write) rc = ops->kv_write(bc->opt.part[p], io->slot, io->p0, io->p1, raw);
    free(raw);
    free(f);
    return rc ? -1 : 0;
}

static void note_device_lost(BatchCore *bc, int p);
static double now_s(void);
static double scale_get(const atomic_llong *a);
static void scale_set(atomic_llong *a, double v);

/* Folds one measured seconds-per-unit into the average a (scale bits). */
static void rate_note(atomic_llong *a, double per) {
    const double old = scale_get(a);
    scale_set(a, old > 0 ? 0.7 * old + 0.3 * per : per);
}

/* Adds a step of prompt rows only that took secs to the prompt steps'
 * line, and publishes it for kvio_pays: chunk_cost_fit at the newest step
 * (prompt_w, prompt_r), so a device that slows or speeds up is followed
 * from it. With no slope read yet (every step so far the same row count,
 * or a slope at or below 0) only the newest point is published
 * (prompt_k, prompt_t; prompt_r stays 0), and kvio_pays bounds a
 * recompute from it; the next prompt of another size reads a slope. NB:
 * with two pipeline groups the last part's thread of each calls this, so
 * the line is under kvio_mu. The first prompt step since the start, or
 * since the rates were set (prompt_k 0), stays off the line and counts as
 * the newest point only: it runs cold (a T4, SmolLM2-1.7B on CUDA: 512
 * rows in 85 ms, 78 warm), and as the far end of the next step's slope
 * its extra time read as cost a row (0.128 ms against 0.101), which
 * priced floki's 744-token recompute above its load (row 3-86). */
static void prompt_cost_note(BatchCore *bc, int rows, double secs) {
    if (rows < 1 || !(secs >= 0.0)) return;
    (void)xtc_amutex_lock(bc->kvio_mu, -1);
    if (atomic_load(&bc->prompt_k) > 0) chunk_cost_add(&bc->prompt_cost, rows, secs);
    ChunkFit f;
    const int fit = bc->prompt_cost.r > 0 && chunk_cost_fit(&bc->prompt_cost, &f);
    (void)xtc_amutex_unlock(bc->kvio_mu);
    scale_set(&bc->prompt_t, secs);
    atomic_store(&bc->prompt_k, rows);
    atomic_store(&bc->kvio_probed, 0);
    if (!fit) return;
    scale_set(&bc->prompt_w, f.w);
    scale_set(&bc->prompt_r, f.r);
}

void batch_core_kvio_note_prompt_step(BatchCore *bc, int rows, double secs) {
    if (bc && bc->kvio_on) prompt_cost_note(bc, rows, secs);
}

long long batch_core_kv_disk_skips(const BatchCore *bc) {
    return bc ? atomic_load(&bc->kvio_skips) : 0;
}

void batch_core_kvio_set_pos_rate(BatchCore *bc, double pos_s) {
    for (int p = 0; p < bc->opt.n_parts; p++) bc->kvio_pos_s[p] = pos_s;
}

void batch_core_kvio_set_rates(BatchCore *bc, double read_s, double write_s, double step_s,
                               double row_s) {
    scale_set(&bc->kvio_rd_s, read_s);
    for (int p = 0; p < bc->opt.n_parts; p++) scale_set(&bc->kvio_wr_s[p], write_s);
    scale_set(&bc->prompt_w, step_s);
    scale_set(&bc->prompt_r, row_s);
    atomic_store(&bc->kvio_skip_run, 0);
    if (!bc->kvio_mu) return;
    (void)xtc_amutex_lock(bc->kvio_mu, -1);
    memset(&bc->prompt_cost, 0, sizeof(bc->prompt_cost));
    scale_set(&bc->prompt_t, 0.0);
    atomic_store(&bc->prompt_k, 0);
    atomic_store(&bc->kvio_probed, 0);
    (void)xtc_amutex_unlock(bc->kvio_mu);
}

/* A read's piece aims at this many seconds of a part's device thread while
 * jobs run (kvio_drain): the other streams' next token waits for it. */
#define KVIO_PIECE_S 0.020
/* Positions of a part's first piece, before its read rate is measured. */
#define KVIO_FIRST_PIECE 32

/* Positions of the next piece of a read on part p (kvio_pos_s). */
static int kvio_piece(const BatchCore *bc, int p) {
    const double s = bc->kvio_pos_s[p];
    const double n = s > 0 ? KVIO_PIECE_S / s : KVIO_FIRST_PIECE;
    return n < 16 ? 16 : n > 1e6 ? 1000000 : (int)n;
}

/* The shortest move whose time kvio_pays' rates take: below a chunk of the
 * checkpoint file a move's fixed cost (the store's round trip, a whole
 * chunk read and hashed, a device submit) dominates, and per position it
 * reads as many times the real rate. A prompt sharing only the chat
 * template's first tokens with a checkpoint loads that much, and its rate
 * then skipped every load after it. */
#define KVIO_RATE_MIN KV_DISK_CHUNK

/* Runs [a, b) of io on part p and times it into the part's read rate. */
static int kvio_run_timed(BatchCore *bc, int p, const KvIo *io, int a, int b) {
    const double t0 = now_s();
    const int rc = kvio_run(bc, p, io, a, b);
    const double per = (now_s() - t0) / (double)(b - a);
    double *s = &bc->kvio_pos_s[p];
    if (rc == 0 && !io->write) *s = *s > 0 ? 0.7 * *s + 0.3 * per : per;
    if (rc == 0 && io->write && b - a >= KVIO_RATE_MIN) rate_note(&bc->kvio_wr_s[p], per);
    return rc;
}

/* Ends io on part p after rc (a failed move is logged; a lost device is
 * 5-132's to answer, 503 and exit 70, for the job whose load failed too:
 * consume_session). */
static void kvio_done(BatchCore *bc, int p, KvIo *io, int rc) {
    if (rc != 0) {
        DLOG_WARN("[kv-disk] part {}: {} of positions [{}, {}) failed", p,
                  io->write ? "the load" : "the checkpoint", io->p0, io->p1);
        note_device_lost(bc, p);
    }
    kvio_finish(bc, io, rc != 0);
}

/* Runs part p's queued KV I/O, on its device thread. The caller holds the
 * part (holder[p]), so no step is in flight on it. A load's write runs
 * whole: the next step reads it. A checkpoint's read runs whole when no
 * job is active; otherwise only a piece of about KVIO_PIECE_S per step on
 * the part (kvio_spent), so the other streams' next token waits that long
 * at most, and the rest stays queued, first, for the next drain. Its slot
 * takes no job until the read is done (Slot.kv_reading). A failed load
 * marks its slot (kvio_finish), whose job then ends at its next consume. */
static void kvio_drain(BatchCore *bc, int p) {
    (void)xtc_amutex_lock(bc->kvio_mu, -1);
    KvIo *list = bc->kvio_head[p], *keep = NULL, **keep_tail = &keep;
    bc->kvio_head[p] = bc->kvio_tail[p] = NULL;
    (void)xtc_amutex_unlock(bc->kvio_mu);
    const int whole = atomic_load(&bc->n_active) == 0;
    KvIo *last = NULL;
    for (KvIo *io = list, *next; io; io = next) {
        next = io->next;
        if (io->write || whole) {
            atomic_fetch_sub(&bc->kvio_n[p], 1);
            kvio_done(bc, p, io, kvio_run_timed(bc, p, io, io->at, io->p1));
            continue;
        }
        if (!atomic_load(&bc->kvio_spent[p])) {
            const int piece = kvio_piece(bc, p);
            const int b = io->p1 - io->at > piece ? io->at + piece : io->p1;
            const int rc = kvio_run_timed(bc, p, io, io->at, b);
            atomic_store(&bc->kvio_spent[p], 1);
            atomic_fetch_add(&bc->kvio_pieces, 1);
            io->at = b;
            if (rc != 0 || b == io->p1) {
                atomic_fetch_sub(&bc->kvio_n[p], 1);
                kvio_done(bc, p, io, rc);
                continue;
            }
        }
        io->next = NULL;
        *keep_tail = io;
        keep_tail = &io->next;
        last = io;
    }
    if (!keep) return;
    /* What is left goes back first, ahead of anything queued meanwhile. */
    (void)xtc_amutex_lock(bc->kvio_mu, -1);
    last->next = bc->kvio_head[p];
    if (!bc->kvio_head[p]) bc->kvio_tail[p] = last;
    bc->kvio_head[p] = keep;
    (void)xtc_amutex_unlock(bc->kvio_mu);
}

/* Queues one move on every part: a read of positions [0, n) of slot idx
 * into c, or a write of [p0, p1) from src (row 0 first). Takes c or src
 * (freed once every part ran); returns -1 when nothing was queued (then
 * c or src is the caller's still). */
static int kvio_queue(BatchCore *bc, int idx, KvKey key, KvDiskCkpt *c, void *src, int p0,
                      int p1) {
    const int np = bc->opt.n_parts;
    KvIoShared *sh = (KvIoShared *)calloc(1, sizeof(*sh));
    KvIo *io[API_MAX_PARTS_CORE] = { NULL };
    int ok = sh != NULL;
    for (int p = 0; ok && p < np; p++) ok = (io[p] = (KvIo *)calloc(1, sizeof(KvIo))) != NULL;
    if (!ok) {
        for (int p = 0; p < np; p++) free(io[p]);
        free(sh);
        return -1;
    }
    sh->c = c;
    sh->src = src;
    sh->key = key;
    atomic_store(&sh->left, np);
    if (!src) atomic_fetch_add(&bc->slots[idx].kv_reading, np);
    for (int p = 0; p < np; p++) {
        /* One route (batch_core_kv_disk): a part numbers slots as the core does. */
        *io[p] = (KvIo){ NULL, sh, src != NULL, idx, idx, p0, p1, p0 };
        kvio_push(bc, p, io[p]);
    }
    return 0;
}

/* Whether the parts' KV (kv_io_info) is the checkpoint's shape: its heads
 * and head size, and every layer in exactly one part, in order. */
static int kvio_shape_ok(BatchCore *bc) {
    const KvDiskModel *m = &bc->kvio_store->model;
    int next = 0;
    for (int p = 0; p < bc->opt.n_parts; p++) {
        DvKvIo *in = &bc->kvio_info[p];
        if (bc->opt.ops[p]->kv_io_info(bc->opt.part[p], in) != 0 || in->l0 != next ||
            in->l1 <= in->l0 || in->n_kv_heads != m->n_kv_heads || in->head_dim != m->head_dim)
            return 0;
        next = in->l1;
    }
    return next == m->n_layers;
}

/* Every KVIO_PROBE_EVERY-th load in a row that kvio_pays() would skip
 * loads anyway, so a read or write rate measured on a slow moment (a cold
 * page cache, a busy device) is measured again: an estimate only a load
 * updates would otherwise never come back (review w8-api8c-3 F11's lesson
 * for the chunk sizes). */
#define KVIO_PROBE_EVERY 8

/* Whether loading positions [have, m) of a held checkpoint pays
 * (batch_core_kvio_pays) with what the core measured: each part's write
 * rate (unmeasured while any part's is), the store's read rate, the prompt
 * steps' line or newest point, and the jobs of the group the job would
 * join (admit_job's choice). */
static int kvio_pays(BatchCore *bc, int have, int m, double *load_s, double *lo_s,
                     double *hi_s) {
    BatchCoreKvioCosts c;
    memset(&c, 0, sizeof(c));
    int wr_known = 1;
    for (int p = 0; p < bc->opt.n_parts; p++) {
        const double s = scale_get(&bc->kvio_wr_s[p]);
        wr_known &= s > 0;
        c.write_s += s;
    }
    if (!wr_known) c.write_s = 0;
    c.read_s = scale_get(&bc->kvio_rd_s);
    c.step_w = scale_get(&bc->prompt_w);
    c.row_r = scale_get(&bc->prompt_r);
    c.one_t = scale_get(&bc->prompt_t);
    c.one_k = atomic_load(&bc->prompt_k);
    c.cap = bc->opt.max_batch_rows;
    const int n = atomic_load(&bc->n_active) + 1;
    const int g = pipe_pays(bc, n) ? fewest_jobs(bc, -1) : 0;
    c.others = atomic_load(&bc->grp[g].n_jobs);
    const int pays = batch_core_kvio_pays(&c, have, m, load_s, lo_s, hi_s);
    /* A probe once until the next prompt step is noted: a probe beside
     * decoding jobs runs steps with decode rows, which the line never
     * sees, and would otherwise repeat for every request. */
    if (pays < 0) return atomic_exchange(&bc->kvio_probed, 1);
    return pays;
}

int batch_core_kvio_pays(const BatchCoreKvioCosts *c, int have, int m, double *load_s,
                         double *lo_s, double *hi_s) {
    /* Step 1: the steps plan() gives the rows: max_batch_rows a step, less
     * one decode row for each other job of the group. */
    const int rows = m - have, d = c->others;
    const int share = c->cap - d > 1 ? c->cap - d : 1;
    const int steps = (rows + share - 1) / share;
    *load_s = c->read_s > 0 && c->write_s > 0 ? c->read_s * m + c->write_s * rows : 0;
    *lo_s = *hi_s = 0;
    /* Step 2: the recompute's cost, from the line when its slope is read;
     * from the one point (k, t) otherwise, which bounds it: t = w + k r
     * with w between 0 and t, and the cost, linear in w, lies between its
     * two ends, steps t (all fixed cost) and (rows + steps d) t / k (all
     * per row). Which end is lower depends on whether the recompute's
     * steps hold more rows than k.
     * shortcut: the line and the bounds are linear in rows and attention's
     * cost is not, so a long recompute is underpriced (on floki's Vulkan a
     * 7B's 9.2k prompt computed in 12.0 s against an upper bound of about
     * 7.6 s); upgrade when the fit gains a per-position term. */
    if (c->row_r > 0) {
        *lo_s = *hi_s = steps * (c->step_w + d * c->row_r) + rows * c->row_r;
    } else if (c->one_k > 0 && c->one_t > 0) {
        const double a = steps * c->one_t, b = (rows + (double)steps * d) * c->one_t / c->one_k;
        *lo_s = a < b ? a : b;
        *hi_s = a < b ? b : a;
    }
    /* Step 3: load when even the lower bound costs the load or more;
     * compute when the upper one is below it. Between the two, take the
     * side whose worst case is the smaller: computing loses at most
     * hi - load, loading at most load - lo. One bound often sits on the
     * load (after one small step a 7B's 4.5k recompute is bounded below
     * by 0.92 s against a 0.93 s load), so computing whenever the bounds
     * straddle the load computed for 4.3 s on floki's Vulkan. A compute
     * there is a probe: its steps, of another row count than k (else the
     * bounds meet), give the line its slope, so a probe is normally needed
     * once. It mirrors the every-KVIO_PROBE_EVERY-th skip that loads.
     * Unmeasured: load, so the read and the writes get measured. */
    if (*load_s <= 0 || *lo_s <= 0 || *load_s <= *lo_s) return 1;
    if (*hi_s < *load_s) return 0;
    return *hi_s - *load_s < *load_s - *lo_s ? -1 : 1;
}

/* KvFetch.pays for a device job's read (fetch_leaves), asked in the
 * store's server once it knows the held prefix m and before it reads the
 * file, so a skip saves the read too: kvio_pays, except that every
 * KVIO_PROBE_EVERY-th skip in a row loads. Reads atomics only (it runs on
 * the server proc while the core steps). */
static int kvio_fetch_pays(void *ud, int have, int m) {
    BatchCore *bc = (BatchCore *)ud;
    double load_s, lo_s, hi_s;
    if (!kvio_pays(bc, have, m, &load_s, &lo_s, &hi_s) &&
        atomic_fetch_add(&bc->kvio_skip_run, 1) + 1 < KVIO_PROBE_EVERY) {
        atomic_fetch_add(&bc->kvio_skips, 1);
        DLOG_DEBUG("[kv-disk] positions [{}, {}) computed: a load {:.3} s, the prompt rows "
                   "{:.3}-{:.3} s", have, m, load_s, lo_s, hi_s);
        return 0;
    }
    atomic_store(&bc->kvio_skip_run, 0);
    DLOG_DEBUG("[kv-disk] positions [{}, {}) loaded: a load {:.3} s, the prompt rows {:.3}-{:.3} s "
               "(0: not measured yet)", have, m, load_s, lo_s, hi_s);
    return 1;
}

/* A device job back from its read (fetch_leaves), at start_job: when the
 * read holds more of its prompt than the slot's live prefix gave (matched
 * positions), a write of [matched, m) is queued on every part from the
 * read's buffer, run whole before the job's first step, and the slot's
 * prefix record says so (gen_session_kv_place records it without a copy:
 * kv_dev). Returns the positions the parts will hold. Frees the read. */
static int slot_load_parts(BatchCore *bc, Slot *sl, BatchCoreJob *job, int matched) {
    BatchCoreFetch *f = job->fetch;
    job->fetch = NULL;
    /* The record about to say [0, m) is this job's (gen_session_start keeps
     * it only under the job's key). */
    if (f->kv && f->m > matched) sl->pc->key = gen_session_kv_key(&job->g);
    int m = gen_session_kv_place(&job->g, sl->s, sl->pc, f->kv, f->m, matched, f->m, f->held);
    if (m <= matched) {
        batch_core_fetch_free(f);
        return matched;
    }
    const size_t row = kv_disk_bytes_per_pos(&bc->kvio_store->model);
    void *src = f->kv;   /* the write takes the buffer: rows [matched, m) first */
    f->kv = NULL;
    if (matched > 0) memmove(src, (char *)src + (size_t)matched * row, (size_t)(m - matched) * row);
    batch_core_fetch_free(f);
    const KvKey none = { 0, 0, 0, 0 };   /* a write hands nothing to the store */
    if (kvio_queue(bc, sl->idx, none, NULL, src, matched, m) != 0) {
        free(src);
        prefix_cache_truncate(sl->pc, matched);
        job->g.kv_loaded = 0;
        return matched;
    }
    kvstore_note_load(bc->kvio_store, m);
    return m;
}

/* A job's prompt checkpoint (gen_session's kv_ckpt_n): a read of it from
 * every part, queued as the job ends, so the read never runs ahead of the
 * job's own tokens; the next step on a part, or the group's idle run
 * (batch_core_next), drains it first. The prompt's positions stay as the
 * prompt left them until then: decode writes after them, and a later job's
 * step on the slot drains the read before it writes. Not after a failed
 * load (Slot.kv_bad: the parts' KV is undefined). Whether it is worth a
 * write was decided from the read's held prefix (prompt_checkpoint), and
 * the server decides again on the cast: nothing here waits for it. On the
 * boundary thread, before gen_session_end frees the prompt's tokens. */
static void kvio_save(BatchCore *bc, Slot *sl) {
    BatchCoreJob *j = sl->job;
    if (!bc->kvio_on || !j || !j->g.kv_ckpt_n || atomic_load(&sl->kv_bad)) return;
    int n = j->g.kv_ckpt_n;
    if (sl->prompt_kv && n > sl->canon) n = sl->canon;   /* not the prompt's last row */
    j->g.kv_ckpt_n = 0;
    const KvKey key = gen_session_kv_key(&j->g);
    KvDiskCkpt *c = NULL;
    if (kvstore_put_begin(bc->kvio_store, key, j->g.prompt_tokens, n, KV_DISK_COLD, &c) != 0 ||
        !c)
        return;
    if (kvio_queue(bc, sl->idx, key, c, NULL, 0, n) != 0) kvstore_put_abort(bc->kvio_store, c);
}

/* The first part of group gi with KV I/O queued and no step on it, or -1
 * (batch_core_next: an idle group's run drains it). */
static int kvio_idle_part(const BatchCore *bc, int gi) {
    for (int p = bc->grp[gi].p0; bc->kvio_on && p < bc->grp[gi].p1; p++)
        if (atomic_load(&bc->kvio_n[p]) > 0 && atomic_load(&bc->holder[p]) == -1 &&
            (!atomic_load(&bc->kvio_spent[p]) || atomic_load(&bc->n_active) == 0))
            return p;
    return -1;
}

/* Drains each part of group gi whose stage would run on device d (the
 * thread a stage on it uses) and that no step holds. */
static void kvio_drain_idle(BatchCore *bc, int gi, int d) {
    for (int p = bc->grp[gi].p0; bc->kvio_on && p < bc->grp[gi].p1; p++) {
        int free_holder = -1;
        if (atomic_load(&bc->kvio_n[p]) == 0 || stage_device(bc, gi, p) != d ||
            !atomic_compare_exchange_strong(&bc->holder[p], &free_holder, KVIO_HOLD))
            continue;
        kvio_drain(bc, p);
        atomic_store(&bc->holder[p], -1);
    }
}

/* The kinds of hidden-state draft (BatchCore.mtp): an MTP layer, or a
 * DFlash block draft (transformer/dflash.h). */
enum { MTP_NONE, MTP_QWEN4, MTP_NEXTN, MTP_DFLASH };

static void ctx_flush(BatchCore *bc);

/* A DFlash draft on the CPU, at the start of slot sl's job: the draft's
 * context rows of the positions the job does not compute (a prefix-cache
 * hit, or a preempted job's known rows), when sl's own draft context does
 * not hold them. Another slot's may: the job's previous turn ran there (a
 * finished job keeps its slot's draft context until the slot's next job),
 * or a running job shares the prefix (the block-cache hit came from its
 * blocks). An idle slot's draft state is swapped with sl's, so its
 * context moves with no copy; a running slot's rows are copied. Without
 * them df_process sees a job whose first row is past its context and
 * drafts nothing for the whole job. */
static void df_take_context(BatchCore *bc, Slot *sl) {
    int nk;
    const int *known = gen_session_known_tokens(&sl->job->g, &nk);
    const int need = sl->job->g.step;
    if (need <= 0 || need > nk || need > sl->ds->max_seq_len || sl->job->g.gp->spec_tokens <= 0)
        return;
    if (prefix_cache_match(&sl->dpc, known, need) == need) return;
    /* The rows another slot's job queued (ctx_n) are not in its state yet. */
    ctx_flush(bc);
    Slot *from = NULL;
    for (int i = 0; i < bc->opt.n_slots; i++) {
        Slot *o = &bc->slots[i];
        if (o == sl || prefix_cache_match(&o->dpc, known, need) != need) continue;
        if (!o->job) {
            from = o;
            break;
        }
        if (!from) from = o;
    }
    if (!from) return;
    if (!from->job) {
        RunState *ds = sl->ds;
        PrefixCache pc = sl->dpc;
        sl->ds = from->ds;
        sl->dpc = from->dpc;
        from->ds = ds;
        from->dpc = pc;
        from->mtp_n = -1;   /* it counted the rows of the state it gave away */
    } else {
        run_state_kv_reserve(sl->ds, bc->opt.draft_cfg, need);
        dflash_context_copy(sl->ds, from->ds, need, bc->opt.draft_cfg);
        memcpy(sl->dpc.tokens, known, (size_t)need * sizeof(int));
        sl->dpc.n = need;
    }
    sl->mtp_n = need;
}

static void start_job(BatchCore *bc, int idx, BatchCoreJob *job) {
    Slot *sl = &bc->slots[idx];
    sl->s->current_pos = 0;       /* every request is a fresh conversation */
    sl->s->active_lora = job->gp->lora;   /* multi-LoRA: the slot runs its job's adapter */
    const int uc = job_cache(bc, job);
    if (!uc) prefix_cache_reset(sl->pc);   /* KV is about to be overwritten */
    int matched = bc->paged && uc ? slot_match_blocks(bc, sl, job) : 0;
    if (job->fetch && bc->kvio_on) (void)slot_load_parts(bc, sl, job, slot_match(bc, sl, job));
    if (job->fetch) matched = slot_load_disk(bc, sl, job, matched);   /* paged, use_cache, new */
    sl->canon = matched;
    if (job->g.started) {   /* preempted: recompute what the cache does not hold */
        gen_session_rebind(&job->g, sl->s, uc ? sl->pc : NULL, matched);
    } else {
        gen_session_start(&job->g, sl->s, uc ? sl->pc : NULL, uc ? bc->pstore : NULL);
    }
    if (sl->prompt_kv) sl->canon = job->g.kv_pos;
    sl->job = job;
    sl->admit_seq = ++bc->seq;
    if (bc->mtp == MTP_DFLASH && !bc->opt.draft_on_part) df_take_context(bc, sl);
    /* Data mode: the slot's route. Pipeline: the group with fewer jobs. A
     * group plans its rows at its own boundary, so a job that joins a
     * group mid-step waits for the next. */
    int g = slot_group(bc, idx);
    if (g < 0) g = pipe_pays(bc, atomic_load(&bc->n_active) + 1) ? fewest_jobs(bc, -1) : 0;
    atomic_fetch_add(&bc->grp[g].n_jobs, 1);
    atomic_fetch_add(&bc->grp[g].started, 1);
    atomic_store(&job->group, g);
    atomic_fetch_add(&bc->n_active, 1);
    atomic_fetch_sub(&bc->n_waiting, 1);
}

/* Moves jobs batch_core_add pushed since the last call to pend_*, oldest
 * first. */
#ifndef NDEBUG
/* 1 when the core holds job: waiting to start, preempted, staged or in a
 * slot. */
static int core_holds(const BatchCore *bc, const BatchCoreJob *job) {
    for (const BatchCoreJob *j = bc->pend_head; j; j = j->next) if (j == job) return 1;
    for (const BatchCoreJob *j = bc->pre_head; j; j = j->next) if (j == job) return 1;
    for (int i = 0; i < bc->opt.n_slots; i++) if (bc->slots[i].job == job) return 1;
    return bc->staged == job;
}
#endif

static void take_inbox(BatchCore *bc) {
    BatchCoreJob *lifo = (BatchCoreJob *)atomic_exchange(&bc->inbox, (uintptr_t)0), *fifo = NULL;
    while (lifo) {
        BatchCoreJob *nx = lifo->next;
        lifo->next = fifo;
        fifo = lifo;
        lifo = nx;
    }
    if (!fifo) return;
#ifndef NDEBUG
    /* batch_core_add's contract: a job the core still holds, linked in
     * again, would tie the pending list into a ring. */
    for (const BatchCoreJob *j = fifo; j; j = j->next) assert(!core_holds(bc, j));
#endif
    if (bc->pend_tail) bc->pend_tail->next = fifo; else bc->pend_head = fifo;
    while (fifo->next) fifo = fifo->next;
    bc->pend_tail = fifo;
}

/* A step-time scale (Group.scale*), read or written from any thread. */
static double scale_get(const atomic_llong *a) {
    long long bits = atomic_load_explicit(a, memory_order_relaxed);
    double v;
    memcpy(&v, &bits, sizeof(v));
    return v;
}

static void scale_set(atomic_llong *a, double v) {
    long long bits;
    memcpy(&bits, &v, sizeof(bits));
    atomic_store_explicit(a, bits, memory_order_relaxed);
}

/* Data mode: predicted step seconds of group g at n rows, from the
 * startup probe (placement_route_step) and the measured scale. */
static double route_step(const Group *gr, int n) {
    return placement_route_step(gr->t1, gr->tn, gr->probe_rows, n) * scale_get(&gr->scale);
}

/* DAVROS_ROUTE_TRACE=1: each admission's choice on stderr. Read once, at
 * batch_core_create. */
static int g_route_trace;

/* Data mode: route g's jobs and its decode tokens per second at them.
 * Reads only atomics and fields fixed at create, so the engine may ask
 * too (batch_core_next). */
static int route_jobs(const BatchCore *bc, int g, double *tps, int *free_slot) {
    const Group *gr = &bc->grp[g];
    int n = atomic_load(&gr->n_jobs);
    *free_slot = n < gr->s1 - gr->s0;
    *tps = n ? n / route_step(gr, n) : 0;
    return n;
}

/* Data mode: the drag route g puts on the other (2 routes), from the
 * other's measured scales and the startup probe (placement_route_drag). */
static double route_drag(const BatchCore *bc, int g) {
    const Group *o = &bc->grp[1 - g];
    double probe = bc->opt.route_drag ? bc->opt.route_drag[g] : 1.0;
    return placement_route_drag(probe, scale_get(&o->scale_shared), scale_get(&o->scale_alone));
}

/* Data mode: the prompt tokens of job that route g would reuse from its
 * prefix cache, by the slot pick_slot would give it there; 0 without
 * job, without a free slot, or when the job does not use the cache.
 * Reads the slot table: under the core mutex. */
static int route_match(const BatchCore *bc, int g, const BatchCoreJob *job) {
    int match = 0;
    if (!job || !job_cache(bc, job)) return 0;
    if (pick_slot(bc, bc->grp[g].s0, bc->grp[g].s1, job, &match) < 0) return 0;
    return match;
}

/* Data mode: where a new request goes (engine/placement.h
 * placement_pick_route_cached: an idle route wakes only when it beats the
 * busy one by 1.25x after paying its drag; within that margin, the route
 * that holds job's prompt prefix, review F7). job NULL (the engine asking
 * whether a route should wake): speed only. -1 when no route has a slot. */
static int pick_route(const BatchCore *bc, const BatchCoreJob *job) {
    PlacementRoute r[BATCH_CORE_MAX_GROUPS];
    int free_slot;
    for (int g = 0; g < bc->n_groups; g++) {
        r[g].n = route_jobs(bc, g, &r[g].tps, &free_slot);
        r[g].next = free_slot ? (r[g].n + 1) / route_step(&bc->grp[g], r[g].n + 1) : -1;
        r[g].drag = bc->n_groups == 2 ? route_drag(bc, g) : 1.0;
        r[g].match = route_match(bc, g, job);
    }
    return placement_pick_route_cached(bc->n_groups, r, 1.25);
}

/* pick_route for an admission, traced with DAVROS_ROUTE_TRACE=1. */
static int pick_route_traced(const BatchCore *bc, const BatchCoreJob *job) {
    int best = pick_route(bc, job);
    if (g_route_trace) {
        /* One record per admission: the groups' fields in one line. */
        char line[512];
        int n = snprintf(line, sizeof(line), "->%d:", best);
        for (int g = 0; g < bc->n_groups && n > 0 && (size_t)n < sizeof(line); g++) {
            const Group *gr = &bc->grp[g];
            n += snprintf(line + n, sizeof(line) - (size_t)n, " g%d jobs %d scale %.2f t1 %.1f ms match %d",
                          g, atomic_load(&gr->n_jobs), scale_get(&gr->scale), route_step(gr, 1) * 1e3,
                          route_match(bc, g, job));
        }
        DLOG_INFO("[route] {}", line);
    }
    return best;
}

static void admit(BatchCore *bc) {
    take_inbox(bc);
    for (;;) {
        int free_slots = 0;
        for (int i = 0; i < bc->opt.n_slots; i++) if (!bc->slots[i].job) free_slots++;
        if (!free_slots) return;
        /* Preempted jobs come back first, ahead of the staged one too
         * (review F2), which stays prepared for later. */
        BatchCoreJob *j = bc->pre_head;
        if (!j && !bc->staged) {
            j = bc->pend_head;
            if (!j) return;
            bc->pend_head = j->next;
            if (!bc->pend_head) bc->pend_tail = NULL;
            j->next = NULL;
            if (atomic_load(j->abort)) {          /* gone before it started */
                end_unstarted(j);
                if (j->gp && j->gp->stats) j->gp->stats->finish_reason = GEN_FINISH_CANCELLED;
                atomic_fetch_sub(&bc->n_waiting, 1);
                push_done(bc, j);
                continue;
            }
            if (!j->fetched) {   /* one back from its read is prepared already */
                j->prepared = 1;
                if (gen_session_prepare(&j->g, bc->cfg, bc->w, bc->mc, bc->tok, bc->tp,
                                        j->prompt, j->gp, job_piece, j) != 0) {
                    gen_session_end(&j->g);
                    atomic_fetch_sub(&bc->n_waiting, 1);
                    push_done(bc, j);
                    continue;
                }
                j->g.kv_dev = bc->kvio_on;   /* the parts hold its KV (kvio) */
                /* The prefill device off (row 5-48): the job is the CPU's. */
                j->g.kv_cpu = bc->opt.prefill_ops && atomic_load(&bc->pf_off);
                /* On device parts a cache hit leaves two prompt rows: a lone
                 * last row would run as a decode row (cu_model.c stage_meta),
                 * as the planner's chunk cut below also refuses (row 5-290). */
                j->g.min_tail = bc->opt.n_parts ? 2 : 1;
                if (fetch_leaves(bc, j)) continue;
            }
            bc->staged = j;
        }
        if (!j) j = bc->staged;
        /* Data mode: the route, once the job's prompt is known (its prefix
         * may sit in one route's slots). */
        int s0 = 0, s1 = bc->opt.n_slots;
        if (bc->routes > 1) {
            int g = pick_route_traced(bc, j);
            if (g < 0) return;
            s0 = bc->grp[g].s0;
            s1 = bc->grp[g].s1;
        }
        int match = 0;
        int idx = pick_slot(bc, s0, s1, j, &match);
        if (idx >= 0 && !kv_make_room(bc, idx, match, j)) {   /* wait for a finish */
            if (bc->kv_waited != j) atomic_fetch_add(&bc->kv_waits, 1);
            bc->kv_waited = j;
            return;
        }
        if (idx < 0) return;
        if (j == bc->pre_head) {
            bc->pre_head = j->next;
            if (!bc->pre_head) bc->pre_tail = NULL;
            j->next = NULL;
        } else {
            bc->staged = NULL;
        }
        start_job(bc, idx, j);
    }
}

static double now_s(void) {
    return (double)xtc_clock_mono() * 1e-9;
}


/* DAVROS_STEP_TRACE=1: where a device step's host time goes between the
 * fence and the next begin (collect, the sessions' sampling, boundary and
 * plan, begin: inputs, record or replay, submit), summed and printed every
 * 512 steps. Read at batch_core_create; one group only (the sums are
 * plain fields, written by the group's boundary thread). */
static struct {
    int    on;
    double end, consume, consume_cpu, boundary, plan, begin;
    long   steps, sampled;
} g_st;

/* One session's rows of a step: gr->order[o]'s rows from row r, its wanted
 * rows' logits from the out-th packed row. */
static void consume_session(BatchCore *bc, Group *gr, int o, int r, int out, TernaryError err,
                            float *single, float *rows) {
    Slot *sl = &bc->slots[gr->order[o]];
    GenSession *g = &sl->job->g;
    int accepted = 0, proposed = 0;
    /* A disk load failed on a part: the job ends with an error, unless the
     * device was lost, where the engine's recovery gives every running job
     * the retryable 503 (review w8-api8c-3 F7: this one got a 500). */
    if (atomic_load(&bc->slots[gr->order[o]].kv_bad) && !atomic_load(&bc->device_lost)) {
        g->finish = GEN_FINISH_ERROR;
        g->done = 1;
    }
    for (int k = 0; k < gr->count[gr->order[o]]; k++) proposed += gr->row_spec[r + k];
    if (proposed) atomic_fetch_add_explicit(&bc->spec_proposed, proposed, memory_order_relaxed);
    /* Prompt only: the session's pooled rows' hidden states into pool_out
     * (the rows before r hold the earlier sessions' pooled states). */
    float *pool = g->gp->pool_out;
    if (pool && err == TN_OK) {
        const int dim = bc->cfg->dim;
        int h = 0;
        for (int k = 0; k < r; k++) h += gr->row_pool[k];
        for (int k = 0; k < gr->count[gr->order[o]]; k++) {
            if (!gr->row_pool[r + k]) continue;
            const float *x = gr->pool_x + (size_t)(h++) * dim;
            if (g->gp->pool_mode == ENC_POOL_MEAN) tn_vec_add(pool, pool, x, dim);
            else memcpy(pool, x, (size_t)dim * sizeof(float));
        }
    }
    for (int k = 0; k < gr->count[gr->order[o]]; k++, r++) {
        /* rows is NULL after a failed step (err set: every session ends below). */
        const int id = gr->row_want[r] && gr->ids && !single ? gr->ids[out] : -1;
        float *lg = !gr->row_want[r] ? NULL
                  : single ? single
                  : rows ? rows + (size_t)(out++) * bc->cfg->vocab_size : NULL;
        if (err != TN_OK) { g->finish = GEN_FINISH_ERROR; g->done = 1; }
        if (g->done) continue;
        /* A draft row counts only when it is what the session forwards
         * next: the token it just sampled, at the next position. The
         * first one that is not ends the session's rows; its KV past the
         * session's position is written over later (spec_trim). */
        if (gr->row_spec[r]) {
            int tok, pos;
            if (!gen_session_input(g, &tok, &pos) || tok != gr->row_tok[r] || pos != gr->row_pos[r])
                break;
            accepted++;
        }
        /* A row that wants no logits extends the prompt rows' KV (Slot.canon). */
        if (sl->prompt_kv && !gr->row_want[r] && gr->row_pos[r] == sl->canon) sl->canon++;
        if (id >= 0) gen_session_consume_id(g, id);
        else gen_session_consume(g, lg);
    }
    /* The draft rows the verifier rejected leave the recurrent state. A
     * failed step may not have run them: its job ends, and the next one
     * starts at position 0, which clears the state. */
    if (proposed && bc->recurrent && !bc->part_undo) {   /* on a part: part_settle_rollbacks */
        RunState *s = bc->slots[gr->order[o]].s;
        if (err == TN_OK) qwen35_rollback_settle(s, bc->cfg, bc->mc, accepted);
        else (void)q35_rollback_arm(s, 0, 0);
    }
    if (accepted) atomic_fetch_add_explicit(&bc->spec_accepted, accepted, memory_order_relaxed);
    bc->slots[gr->order[o]].sp_kept = accepted;   /* the slot's own field: no other task writes it */
}

typedef struct {
    BatchCore   *bc;
    Group       *gr;
    TernaryError err;
    float       *rows;
    atomic_llong cpu_ns;          /* DAVROS_STEP_TRACE: the sessions' summed time */
} ConsumeTask;

/* SIMD-pool task: sessions [start, end) of the step, one after another. */
static void consume_task(void *arg, int thread_id, int start, int end) {
    ConsumeTask *t = (ConsumeTask *)arg;
    (void)thread_id;
    double t0 = g_st.on ? now_s() : 0;
    for (int o = start; o < end; o++)
        consume_session(t->bc, t->gr, o, t->gr->row0[o], t->gr->out0[o], t->err, NULL, t->rows);
    if (g_st.on) atomic_fetch_add(&t->cpu_ns, (long long)((now_s() - t0) * 1e9));
}

/* Hands each row's logits to its session (or ends the session on err).
 * single: one row's logits; else rows: the packed wanted rows (bc->logits,
 * or the GPU's readback buffer in place).
 * With several sessions and a pool no other thread can be using
 * (bc->pool_free), the sessions sample in parallel on the SIMD pool, one
 * pool task per session: a session's rows and its RNG stream stay in
 * order, and sessions share nothing they write (the slot's prefix record,
 * the job's text and the session's own state), so the tokens are the
 * serial loop's. On floki's RTX at 16 requests the serial loop cost 5 ms
 * of top-p sampling per step while the GPU waited (2026-11-17). */
static void consume(BatchCore *bc, Group *gr, TernaryError err, float *single, float *rows) {
    int r = 0, out = 0;
    for (int o = 0; o < gr->n_order; o++) {
        gr->row0[o] = r;
        gr->out0[o] = out;
        for (int k = 0; k < gr->count[gr->order[o]]; k++, r++) out += gr->row_want[r] != 0;
    }
    if (bc->pool_free && !single && gr->n_order > 1 && bc->tp && bc->tp->num_threads > 1) {
        ConsumeTask t = { bc, gr, err, rows, 0 };
        threadpool_dispatch_chunked(bc->tp, consume_task, &t, gr->n_order, 1);
        if (g_st.on) g_st.consume_cpu += (double)atomic_load(&t.cpu_ns) * 1e-9;
        return;
    }
    for (int o = 0; o < gr->n_order; o++)
        consume_session(bc, gr, o, gr->row0[o], gr->out0[o], err, single, rows);
}

/* Paged (ROADMAP 3.3c): takes slot idx's job off the slot, its blocks
 * back to the pool (full ones stay in the block cache), and puts it at the
 * back of the preempted queue, which admission serves before any waiting
 * job. Its session keeps the tokens so far; start_job recomputes their KV.
 * Its text so far stays where it is (job->out). */
static void preempt(BatchCore *bc, int idx) {
    Slot *sl = &bc->slots[idx];
    BatchCoreJob *j = sl->job;
    slot_register_blocks(bc, sl);
    /* The job comes back for its blocks: they age as blocks seen twice. */
    for (int b = 0; b < sl->n_blocks; b++) kv_pool_keep(&bc->pool, sl->table[b]);
    (void)slot_free_kv(bc, sl);
    prefix_cache_reset(sl->pc);
    sl->job = NULL;
    sl->s->active_lora = NULL;
    int g = atomic_load(&j->group);
    if (g >= 0) atomic_fetch_sub(&bc->grp[g].n_jobs, 1);
    atomic_store(&j->group, -1);
    atomic_fetch_add(&bc->n_waiting, 1);   /* before n_active drops: never both 0 */
    atomic_fetch_sub(&bc->n_active, 1);
    j->next = NULL;
    if (bc->pre_tail) bc->pre_tail->next = j; else bc->pre_head = j;
    bc->pre_tail = j;
    atomic_fetch_add(&bc->preemptions, 1);
}

/* Paged: the newest-admitted running job of group gi other than `except`,
 * planned for this step or not, or -1. */
static int newest_running(const BatchCore *bc, int gi, int except) {
    const Group *gr = &bc->grp[gi];
    int pick = -1;
    for (int i = gr->s0; i < gr->s1; i++) {
        const Slot *sl = &bc->slots[i];
        if (i == except || !sl->job || atomic_load(&sl->job->group) != gi) continue;
        if (pick < 0 || sl->admit_seq > bc->slots[pick].admit_seq) pick = i;
    }
    return pick;
}

/* Takes slot v's rows out of the step group gr is planning (rows and
 * n_order so far); the rows after them move down. */
static void unplan(Group *gr, int v, int *count, int *rows, int *n_order) {
    int first = 0, o = 0;
    while (gr->order[o] != v) first += count[gr->order[o++]];
    int n = count[v], tail = *rows - first - n;
    memmove(gr->row_tok + first, gr->row_tok + first + n, (size_t)tail * sizeof(int));
    memmove(gr->row_pos + first, gr->row_pos + first + n, (size_t)tail * sizeof(int));
    memmove(gr->row_state + first, gr->row_state + first + n, (size_t)tail * sizeof(RunState *));
    memmove(gr->row_slot + first, gr->row_slot + first + n, (size_t)tail * sizeof(int));
    memmove(gr->part_slot + first, gr->part_slot + first + n, (size_t)tail * sizeof(int));
    memmove(gr->row_want + first, gr->row_want + first + n, (size_t)tail);
    memmove(gr->row_mask + first, gr->row_mask + first + n, (size_t)tail * sizeof(DvMask));
    memmove(gr->row_spec + first, gr->row_spec + first + n, (size_t)tail);
    memmove(gr->order + o, gr->order + o + 1, (size_t)(*n_order - o - 1) * sizeof(int));
    (*n_order)--;
    *rows -= n;
    count[v] = 0;
}

/* Paged: blocks for slot pick's next n rows from position first. When the
 * pool runs dry, the newest-admitted running job goes, as in vLLM: another
 * one newer than pick's (its rows taken out of the step when it has some
 * already), or pick's own when it is the newest and not alone. Returns the
 * rows that fit, or 0 with *replan set when a job was preempted and the
 * step's rows changed: plan picks again; or 0 with pick's job ended in
 * error, when it is alone and there is no block for it. */
static int plan_blocks(BatchCore *bc, int gi, int pick, int first, int n, int *count,
                       int *rows, int *n_order, int *replan) {
    Slot *sl = &bc->slots[pick];
    *replan = 0;
    for (;;) {
        int covered = slot_grow(bc, sl, first + n) - first;
        if (covered >= n) return n;
        /* Prefill may go on with what fits; decode needs its one block. */
        if (covered > 0) return covered;
        /* The pool is dry. --admission reserve started every running job
         * only with room for its end, so with more than one running this
         * cannot be reached: a job that gets here was over-admitted. (A job
         * alone may start past the pool, and ends below.) */
        assert(bc->opt.admission != BATCH_CORE_ADMIT_RESERVE || atomic_load(&bc->n_active) <= 1);
        int victim = newest_running(bc, gi, pick);
        if (victim >= 0 && bc->slots[victim].admit_seq > sl->admit_seq) {
            if (count[victim] > 0) {
                unplan(&bc->grp[gi], victim, count, rows, n_order);
                *replan = 1;   /* pick's rows were read in above the rows that moved */
            }
            count[victim] = 0;
            preempt(bc, victim);
            if (*replan) return 0;
            continue;
        }
        if (victim < 0 && atomic_load(&bc->n_active) == 1) {
            /* Alone with no block for its next row: the pool holds one
             * context at least, so the job needs more than the core was
             * made for. It ends here: a job left with no row planned is
             * picked again at every step, for ever. */
            DLOG_ERROR("[parallel] no KV block for position {} of the only running request: it "
                       "holds {} of the pool's {} blocks, {} are free; the request fails",
                       first, sl->n_blocks, bc->pool.n_blocks, bc->pool.n_free);
            sl->job->g.finish = GEN_FINISH_ERROR;
            sl->job->g.done = 1;
            return 0;
        }
        preempt(bc, pick);
        *replan = 1;
        return 0;
    }
}

/* Draft tokens slot sl's job may add after its decode row at position
 * pos this step, at most `room` (ROADMAP 3.7): the request's
 * spec_tokens, no further than its last step (max_tokens), and no further
 * than its RunState's KV positions (and the draft model's), since a
 * position that wraps the sliding window would overwrite KV still in use. */
static int spec_room(const BatchCore *bc, const Group *gr, const Slot *sl, int pos, int room) {
    const GenSession *g = &sl->job->g;
    int k = bc->spec_ok ? g->gp->spec_tokens : 0;
    if (k > gr->spec_depth) k = gr->spec_depth;
    int left = g->total_steps - g->step - 1, kv = sl->s->max_seq_len - pos - 1;
    if (k > left) k = left;
    if (k > kv) k = kv;
    if (k > g->cfg->seq_len - pos - 1) k = g->cfg->seq_len - pos - 1;
    if (sl->ds && k > sl->ds->max_seq_len - pos - 1) k = sl->ds->max_seq_len - pos - 1;
    return k < room ? k : room;
}

/* State s's rollback record for `rows` draft rows (Q35Rollback), with
 * Qwen4's n-gram embedding part when the model has one. */
static TernaryError rollback_reserve(RunState *s, const Config *cfg, const TransformerWeights *w,
                                     const MoEConfig *mc, int rows) {
    TernaryError e = q35_rollback_reserve(s, cfg, mc, rows);
    if (e == TN_OK && w->q4) e = qwen4_rollback_reserve(s, w->q4, cfg);
    return e;
}

/* The most draft rows a step gives one sequence. */
static int spec_depth_max(const BatchCore *bc) {
    return bc->opt.spec_tokens < SPEC_POLICY_MAX_DEPTH ? bc->opt.spec_tokens
                                                       : SPEC_POLICY_MAX_DEPTH;
}

/* Paged: blocks for slot sl's draft rows up to position last, from free
 * blocks only while one stays free for every running job's next row: a
 * draft never preempts a request. Returns the draft rows covered. */
static int spec_blocks(BatchCore *bc, Slot *sl, int pos, int n_draft) {
    int bs = bc->pool.block_size, reserve = atomic_load(&bc->n_active);
    while (sl->n_blocks * bs < pos + 1 + n_draft && bc->pool.n_free > reserve &&
           (!bc->swa || bc->pool_swa.n_free > reserve) && slot_take_block(bc, sl) == 0) {}
    int covered = sl->n_blocks * bs - pos - 1;
    return covered < n_draft ? (covered > 0 ? covered : 0) : n_draft;
}

/* Appends slot pick's draft rows after its decode row (rows[0], already
 * planned at gr->row_*[at]): prompt-lookup tokens from the sequence's
 * own tokens (engine/spec_ngram.h), up to `room`. Returns how many. */
static int plan_drafts(BatchCore *bc, Group *gr, int pick, int at, int room) {
    Slot *sl = &bc->slots[pick];
    int pos = gr->row_pos[at], k = spec_room(bc, gr, sl, pos, room);
    if (k <= 0) return 0;
    int n_known, d;
    const int *known = gen_session_known_tokens(&sl->job->g, &n_known);
    if (bc->opt.draft_cfg) {
        d = sl->n_dprop < k ? sl->n_dprop : k;
        memcpy(gr->row_tok + at + 1, sl->dprop, (size_t)(d > 0 ? d : 0) * sizeof(int));
    } else {
        d = spec_ngram_propose(known, n_known, k, gr->row_tok + at + 1);
    }
    if (d > 0 && bc->paged) d = spec_blocks(bc, sl, pos, d);
    /* A recurrent state drafts only with a record to undo the rows (the part's own on a
     * device: part_arm_rollbacks). */
    if (d > 0 && bc->recurrent && !bc->part_undo &&
        rollback_reserve(sl->s, bc->cfg, bc->w, bc->mc, spec_depth_max(bc)) != TN_OK)
        d = 0;
    for (int j = 1; j <= d; j++) gr->row_pos[at + j] = pos + j;
    return d;
}

/* Draft model: one forward pass of the draft over rows [0, n) of the
 * d_* arrays; each wanted row's argmax becomes the next proposed token of
 * its slot. Every row's token is recorded in its slot's dpc (the draft
 * KV now holds it). Returns 0, or -1 when the pass failed (no proposals). */
static int draft_pass(BatchCore *bc, int n) {
    const Config *dc = bc->opt.draft_cfg;
    ThreadPool *tp = bc->opt.draft_tp ? bc->opt.draft_tp : bc->tp;
    float *single = NULL;
    TernaryError err = TN_OK;
    if (n == 1)
        single = transformer_forward(bc->d_tok[0], bc->d_pos[0], dc, bc->opt.draft_w, bc->d_state[0],
                                     bc->opt.draft_mc, tp);
    else
        err = transformer_forward_multi_ex(bc->d_tok, bc->d_pos, bc->d_state, n, bc->d_want, dc,
                                           bc->opt.draft_w, &bc->dsb, bc->opt.draft_mc, tp,
                                           bc->d_logits);
    if (err != TN_OK || (n == 1 && !single)) return -1;
    for (int r = 0, out = 0; r < n; r++) {
        Slot *sl = &bc->slots[bc->d_slot[r]];
        prefix_cache_set(&sl->dpc, bc->d_pos[r], bc->d_tok[r]);
        if (!bc->d_want[r]) continue;
        const float *lg = single ? single : bc->d_logits + (size_t)(out++) * (size_t)dc->vocab_size;
        sl->dprop[sl->n_dprop++] = sample_argmax(lg, dc->vocab_size);
    }
    return 0;
}

/* The MTP layer (bc->mtp) over the rows [0, n) of the d_* arrays, each
 * paired with mtp_hin's row; its own pairing for the next row to mtp_hout,
 * and when want the argmax of each row's logits into its slot's proposals.
 * Returns 0, or -1 when a pass failed. */
static int mtp_pass(BatchCore *bc, int n, int want) {
    const Config *dc = bc->opt.draft_cfg;
    ThreadPool *tp = bc->opt.draft_tp ? bc->opt.draft_tp : bc->tp;
    float *lg = bc->mtp == MTP_NEXTN ? bc->mtp_logits : bc->d_logits;
    if (bc->mtp == MTP_NEXTN) {
        /* The layer's head runs with it (its hidden is the next h). */
        if (nextn_rows(bc->d_tok, bc->mtp_hin, bc->mtp_hout, bc->d_state, bc->d_pos, n, &bc->dsb,
                       dc, bc->opt.draft_w, bc->opt.draft_mc, tp, lg) != TN_OK)
            return -1;
    } else {
        if (qwen4_mtp_rows(bc->d_tok, bc->mtp_hin, bc->mtp_hout, bc->d_state, bc->d_pos, n,
                           &bc->dsb, dc, bc->opt.draft_w, bc->opt.draft_mc, tp) != TN_OK)
            return -1;
        if (want && transformer_forward_layers(NULL, bc->dsb.x, bc->d_pos, bc->d_state, n, 1, 1, 1,
                                               NULL, dc, bc->opt.draft_w, &bc->dsb,
                                               bc->opt.draft_mc, tp, lg) != TN_OK)
            return -1;
    }
    for (int r = 0; want && r < n; r++) {
        Slot *sl = &bc->slots[bc->d_slot[r]];
        sl->dprop[sl->n_dprop++] = sample_argmax(lg + (size_t)r * dc->vocab_size, dc->vocab_size);
    }
    return 0;
}

/* After a step of a Qwen4 trunk with an MTP draft: the MTP block runs every
 * row each session kept (its prompt rows, its decode row and the drafts it
 * accepted), row j as (token j, the trunk's streams of row j - 1), so its
 * KV follows the verified sequence and the slot keeps the streams its next
 * draft pairs with. A sequence whose block KV does not reach its first
 * row (a new or preempted job) starts over at position 0, whose pair is
 * zero streams. */
static void mtp_process(BatchCore *bc, const Group *gr) {
    const int wide = bc->mtp_wide, cap = bc->opt.max_batch_rows;
    int n = 0;
    for (int o = 0, r = 0; o < gr->n_order; r += gr->count[gr->order[o]], o++) {
        Slot *sl = &bc->slots[gr->order[o]];
        int kept = 0;
        while (kept < gr->count[gr->order[o]] && !gr->row_spec[r + kept]) kept++;
        kept += sl->sp_kept;   /* its drafts follow its other rows */
        if (!sl->job || sl->job->g.done || kept == 0) continue;
        if (gr->row_pos[r] != sl->mtp_n) {
            if (gr->row_pos[r] != 0) { sl->mtp_n = -1; continue; }   /* not this one */
            memset(sl->mtp_h, 0, (size_t)wide * sizeof(float));
        }
        for (int k = 0; k < kept && n < cap; k++, n++) {
            bc->d_tok[n] = gr->row_tok[r + k];
            bc->d_pos[n] = gr->row_pos[r + k];
            bc->d_state[n] = sl->ds;
            bc->d_slot[n] = gr->order[o];
            memcpy(bc->mtp_hin + (size_t)n * wide,
                   k ? bc->mtp_res + (size_t)(r + k - 1) * wide : sl->mtp_h,
                   (size_t)wide * sizeof(float));
        }
        memcpy(sl->mtp_h, bc->mtp_res + (size_t)(r + kept - 1) * wide,
               (size_t)wide * sizeof(float));
        sl->mtp_n = gr->row_pos[r + kept - 1] + 1;
    }
    bc->ctx_n = n;
}

/* The draft's context rows mtp_process or df_process queued (ctx_n), on the
 * SIMD pool from this thread; a failed pass leaves every slot drafting
 * nothing until it starts over. Called after the next device step begins,
 * and before a propose, the next queue or a reset reads those rows. */
static void ctx_flush(BatchCore *bc) {
    const int n = bc->ctx_n;
    if (n == 0) return;
    bc->ctx_n = 0;
    ThreadPool *tp = bc->opt.draft_tp ? bc->opt.draft_tp : bc->tp;
    /* A draft on the part reads the step's taps there: d_slot holds each
     * row's step row and d_part its part slot (df_process). */
    const int failed = bc->opt.draft_on_part
        ? bc->opt.ops[0]->draft_ctx(bc->opt.part[0], bc->d_slot, bc->d_pos, bc->d_part, n) != 0
        : bc->mtp == MTP_DFLASH
        ? dflash_inject(bc->df_taps, bc->cfg->dim, bc->d_pos, bc->d_state, n, &bc->dsb,
                        bc->opt.draft_cfg, &bc->df_w, bc->opt.draft_mc, tp) != TN_OK
        : mtp_pass(bc, n, 0) != 0;
    for (int i = 0; failed && i < bc->opt.n_slots; i++) {
        bc->slots[i].mtp_n = -1;
        prefix_cache_truncate(&bc->slots[i].dpc, 0);
    }
}

/* An MTP draft's proposals for group gi's drafting slots (as draft_propose
 * for a draft model): a slot whose block KV holds every row before its
 * next input proposes, a pass a token: (its next input, the trunk's
 * streams of the row before) gives the first draft; each draft and the
 * block's own streams of the row before give the next. */
static void mtp_propose(BatchCore *bc, int gi) {
    const Group *gr = &bc->grp[gi];
    const int wide = bc->mtp_wide, cap = bc->opt.max_batch_rows;
    int n = 0;
    for (int i = gr->s0; i < gr->s1 && n < cap; i++) {
        Slot *sl = &bc->slots[i];
        sl->n_dprop = 0;
        if (!sl->job || atomic_load(&sl->job->group) != gi || sl->job->g.done ||
            !gen_session_needs_logits(&sl->job->g)) continue;
        int tok, pos;
        (void)gen_session_input(&sl->job->g, &tok, &pos);
        sl->d_want = spec_room(bc, gr, sl, pos, cap);
        if (sl->d_want <= 0 || sl->mtp_n != pos) continue;
        run_state_kv_reserve(sl->ds, bc->opt.draft_cfg, pos + sl->d_want);
        bc->d_tok[n] = tok;
        bc->d_pos[n] = pos;
        bc->d_state[n] = sl->ds;
        bc->d_slot[n] = i;
        memcpy(bc->mtp_hin + (size_t)n * wide, sl->mtp_h, (size_t)wide * sizeof(float));
        n++;
    }
    while (n > 0) {
        if (mtp_pass(bc, n, 1) != 0) {
            for (int r = 0; r < n; r++) bc->slots[bc->d_slot[r]].n_dprop = 0;
            return;
        }
        int m = 0;
        for (int r = 0; r < n; r++) {
            Slot *sl = &bc->slots[bc->d_slot[r]];
            if (sl->n_dprop >= sl->d_want) continue;
            bc->d_tok[m] = sl->dprop[sl->n_dprop - 1];
            bc->d_pos[m] = bc->d_pos[r] + 1;
            bc->d_state[m] = sl->ds;
            bc->d_slot[m] = bc->d_slot[r];
            memcpy(bc->mtp_hin + (size_t)m * wide, bc->mtp_hout + (size_t)r * wide,
                   (size_t)wide * sizeof(float));
            m++;
        }
        n = m;
    }
}

/* Whether slot sl's draft context (the tokens of its rows, sl->dpc) holds
 * the first `pos` tokens of its job's sequence: so a job whose prompt
 * rows a prefix-cache hit skipped keeps drafting where the slot's last job
 * left the context of the same tokens. */
static int df_context_holds(const Slot *sl, int pos) {
    int nk;
    const int *known = gen_session_known_tokens(&sl->job->g, &nk);
    return pos <= nk && pos <= sl->dpc.n && prefix_cache_match(&sl->dpc, known, pos) == pos;
}

/* After a step with a DFlash draft: the draft's KV gets the context rows of
 * every row each session kept (its prompt rows, its decode row and the
 * drafts it accepted), from the step's taps (df_taps). A session whose
 * context does not reach its first row (on the CPU, no slot's draft
 * context held the prefix a cache hit or a preempted job skipped; see
 * df_take_context()) starts over only at position 0: until then it
 * drafts nothing (mtp_n -1). On the CPU a session whose request does
 * not draft gets context rows too: a later request that does may reuse
 * its prefix from the cache. On a part it gets none: a step without a
 * drafting job hands the draft no taps (step_drafts()), so its context
 * would be whole only if a drafting job ran beside its every step, and
 * the pass costs the step. */
static void df_process(BatchCore *bc, const Group *gr) {
    const int wide = bc->df_w.dflash->n_taps * bc->cfg->dim;
    int n = 0;
    for (int o = 0, r = 0; o < gr->n_order; r += gr->count[gr->order[o]], o++) {
        Slot *sl = &bc->slots[gr->order[o]];
        int kept = 0;
        while (kept < gr->count[gr->order[o]] && !gr->row_spec[r + kept]) kept++;
        kept += sl->sp_kept;
        if (!sl->job || sl->job->g.done || kept == 0) continue;
        if (bc->opt.n_parts > 0 && sl->job->g.gp->spec_tokens <= 0) {
            sl->mtp_n = -1;
            continue;
        }
        if (gr->row_pos[r] != sl->mtp_n && !df_context_holds(sl, gr->row_pos[r])) {
            sl->mtp_n = -1;
            prefix_cache_truncate(&sl->dpc, 0);
            continue;
        }
        prefix_cache_truncate(&sl->dpc, gr->row_pos[r]);
        for (int k = 0; k < kept; k++, n++) {
            bc->d_pos[n] = gr->row_pos[r + k];
            bc->d_state[n] = sl->ds;
            prefix_cache_set(&sl->dpc, gr->row_pos[r + k], gr->row_tok[r + k]);
            if (bc->opt.draft_on_part) {
                bc->d_slot[n] = r + k;   /* the step row (ctx_flush) */
                bc->d_part[n] = gr->part_slot[r + k];
            } else if (n != r + k) {
                memcpy(bc->df_taps + (size_t)n * wide, bc->df_taps + (size_t)(r + k) * wide,
                       (size_t)wide * sizeof(float));
            }
        }
        sl->mtp_n = gr->row_pos[r + kept - 1] + 1;
    }
    bc->ctx_n = n;
}

/* A DFlash draft's proposals for group gi's drafting slots: one block pass
 * over every slot whose draft context holds each position before its next
 * input, its block that input and masks; the first d_want drafts become
 * its proposals. */
static void df_propose(BatchCore *bc, int gi) {
    const Group *gr = &bc->grp[gi];
    const int bs = bc->df_w.dflash->block_size;
    int n = 0;
    for (int i = gr->s0; i < gr->s1; i++) {
        Slot *sl = &bc->slots[i];
        sl->n_dprop = 0;
        if (!sl->job || atomic_load(&sl->job->group) != gi || sl->job->g.done ||
            !gen_session_needs_logits(&sl->job->g)) continue;
        int tok, pos;
        (void)gen_session_input(&sl->job->g, &tok, &pos);
        sl->d_want = spec_room(bc, gr, sl, pos, bs - 1);
        if (sl->mtp_n != pos && df_context_holds(sl, pos)) sl->mtp_n = pos;
        if (sl->d_want <= 0 || sl->mtp_n != pos || pos + bs > bc->df_seq) continue;
        if (!bc->opt.draft_on_part) run_state_kv_reserve(sl->ds, bc->opt.draft_cfg, pos + bs);
        bc->df_anchor[n] = tok;
        bc->df_pos0[n] = pos;
        bc->df_want[n] = sl->d_want;
        bc->d_state[n] = sl->ds;
        bc->d_slot[n] = i;
        /* The part numbers a route's slots from 0 (gr->part_slot's rule). */
        bc->d_part[n] = i - (bc->routes > 1 ? gr->s0 : 0);
        n++;
    }
    if (n == 0) return;
    if (bc->opt.draft_on_part) {
        /* The ids come back packed, block by block (want[b] of each). */
        const DvBackendOps *ops = bc->opt.ops[0];
        if (ops->draft_block(bc->opt.part[0], bc->df_anchor, bc->df_pos0, bc->d_part,
                             bc->df_want, n, bc->df_drafts) < 0)
            return;
        for (int b = 0, o = 0; b < n; o += bc->df_want[b], b++) {
            Slot *sl = &bc->slots[bc->d_slot[b]];
            memcpy(sl->dprop, bc->df_drafts + o, (size_t)bc->df_want[b] * sizeof(int));
            sl->n_dprop = bc->df_want[b];
        }
        return;
    }
    ThreadPool *tp = bc->opt.draft_tp ? bc->opt.draft_tp : bc->tp;
    if (dflash_propose(bc->df_anchor, bc->df_pos0, bc->df_want, bc->d_state, n, &bc->df_dsb,
                       bc->opt.draft_cfg, &bc->df_w, bc->opt.draft_mc, tp, bc->df_logits,
                       bc->df_drafts) != TN_OK)
        return;
    for (int b = 0; b < n; b++) {
        Slot *sl = &bc->slots[bc->d_slot[b]];
        memcpy(sl->dprop, bc->df_drafts + (size_t)b * (bs - 1),
               (size_t)bc->df_want[b] * sizeof(int));
        sl->n_dprop = bc->df_want[b];
    }
}

/* A recurrent draft (Qwen3.5 linear attention): slot sl's draft state ran
 * its dpc's tokens, the last of them the previous step's proposals, which
 * its rollback record armed. Returns how many of the dpc's tokens the
 * state keeps, given lcp (at most dpc.n) of them still the sequence's:
 * lcp, with the proposals past it undone; lcp when nothing is armed and it
 * is all of them; else 0 (recompute from the start, where position 0
 * clears the state). Leaves the record disarmed. */
static int draft_rewind(Slot *sl, const Config *dc, const MoEConfig *dmc, int lcp) {
    const Q35Rollback *rb = sl->ds->q35_rb;
    if (rb && rb->n > 0 && lcp >= rb->p0) {
        qwen35_rollback_settle(sl->ds, dc, dmc, lcp - rb->p0);
        return lcp;
    }
    (void)q35_rollback_arm(sl->ds, 0, 0);
    return lcp == sl->dpc.n ? lcp : 0;
}

/* After a failed draft pass: slot sl proposes nothing this step, and a
 * recurrent draft state, which the pass may have advanced past its dpc,
 * recomputes from the start next time. */
static void draft_drop(Slot *sl, int recurrent) {
    sl->n_dprop = 0;
    if (!recurrent) return;
    (void)q35_rollback_arm(sl->ds, 0, 0);
    prefix_cache_truncate(&sl->dpc, 0);
}

/* Draft model, before group gi's plan: every slot of gi that decodes and
 * may draft gets its proposal (dprop, up to its spec_room). First the
 * draft catches up on the tokens of the sequence its KV lacks (prompt
 * chunks across slots, max_batch_rows rows a pass), ending with the token
 * the slot forwards next, whose logits give the first proposal; then one
 * row per slot and pass for the rest. Greedy: a proposal only has to be
 * likely, since a draft row counts only when it is the token sampled. The
 * draft runs on the SIMD pool, so only where this thread has it to itself
 * (pool_free) or on a pool of its own (opt.draft_tp): batch_core_create
 * drops the draft otherwise. */
static void draft_propose(BatchCore *bc, int gi) {
    const Group *gr = &bc->grp[gi];
    const int cap = bc->opt.max_batch_rows, recurrent = moe_is_recurrent(bc->opt.draft_mc);
    int n_who = 0;
    for (int i = gr->s0; i < gr->s1; i++) {
        Slot *sl = &bc->slots[i];
        sl->n_dprop = 0;
        if (!sl->job || atomic_load(&sl->job->group) != gi || sl->job->g.done ||
            !gen_session_needs_logits(&sl->job->g)) continue;
        int tok, pos;
        (void)gen_session_input(&sl->job->g, &tok, &pos);
        sl->d_want = spec_room(bc, gr, sl, pos, cap);
        if (sl->d_want <= 0) continue;
        int nk;
        const int *known = gen_session_known_tokens(&sl->job->g, &nk);
        int lcp = prefix_cache_match(&sl->dpc, known, nk);
        if (lcp > nk - 1) lcp = nk - 1;   /* its last token is forwarded for the logits */
        if (recurrent) {
            lcp = draft_rewind(sl, bc->opt.draft_cfg, bc->opt.draft_mc, lcp);
            /* This step's proposals, from position nk on, can be undone. */
            (void)q35_rollback_arm(sl->ds, nk, sl->d_want - 1);
        }
        prefix_cache_truncate(&sl->dpc, lcp);
        sl->d_known = nk;
        run_state_kv_reserve(sl->ds, bc->opt.draft_cfg, pos + sl->d_want);
        bc->d_who[n_who++] = i;
    }
    /* Catch-up passes: each slot's missing tokens, in order. */
    for (;;) {
        int n = 0;
        for (int w = 0; w < n_who && n < cap; w++) {
            Slot *sl = &bc->slots[bc->d_who[w]];
            int nk, from = sl->dpc.n;
            const int *known = gen_session_known_tokens(&sl->job->g, &nk);
            if (from >= nk) continue;
            int m = nk - from < cap - n ? nk - from : cap - n;
            for (int j = 0; j < m; j++, n++) {
                bc->d_tok[n] = known[from + j];
                bc->d_pos[n] = from + j;
                bc->d_state[n] = sl->ds;
                bc->d_slot[n] = bc->d_who[w];
                bc->d_want[n] = (unsigned char)(from + j == nk - 1);
            }
        }
        if (n == 0) break;
        if (draft_pass(bc, n) != 0) {
            for (int w = 0; w < n_who; w++) draft_drop(&bc->slots[bc->d_who[w]], recurrent);
            return;
        }
    }
    /* One more token per slot and pass, from the last one proposed. */
    for (;;) {
        int n = 0;
        for (int w = 0; w < n_who; w++) {
            Slot *sl = &bc->slots[bc->d_who[w]];
            if (sl->n_dprop == 0 || sl->n_dprop >= sl->d_want) continue;
            bc->d_tok[n] = sl->dprop[sl->n_dprop - 1];
            bc->d_pos[n] = sl->d_known - 1 + sl->n_dprop;
            bc->d_state[n] = sl->ds;
            bc->d_slot[n] = bc->d_who[w];
            bc->d_want[n] = 1;
            n++;
        }
        if (n == 0) break;
        if (draft_pass(bc, n) != 0) {
            for (int w = 0; recurrent && w < n_who; w++) draft_drop(&bc->slots[bc->d_who[w]], 1);
            break;
        }
    }
}

/* Paged, after a step with draft rows: blocks past the one the session's
 * next row needs held only rejected drafts' KV; they go back to the pool
 * (never hashed: they are past the prefix record). */
static void spec_trim(BatchCore *bc, Slot *sl) {
    if (!sl->job) return;
    const GenSession *g = &sl->job->g;
    int keep = (g->step + g->pos_offset) / bc->pool.block_size + 1;
    while (sl->n_blocks > keep && sl->n_blocks > sl->n_hashed) slot_drop_block(bc, sl);
}

/* Sliding blocks (bc->swa), after a step that completed: gives back slot
 * sl's sliding blocks that lie wholly below every coming row's window.
 * The next row to compute is at kv_pos (a preempted job's recompute
 * starts below step) and sees (next - window, next]; a prompt kernel's
 * first tile may load DV_SWA_MARGIN positions below that, and later rows'
 * windows start later still. So blocks below (next + 1 - window -
 * DV_SWA_MARGIN) / block_size are never read again by this sequence.
 * A step already begun on a part read its tables at begin and has rows
 * at or past next, so it reads none of them either. */
static void swa_trim(BatchCore *bc, Slot *sl) {
    if (!bc->swa || !sl->job) return;
    const GenSession *g = &sl->job->g;
    const int lo = g->kv_pos + g->pos_offset + 1 - bc->cfg->swa_window - DV_SWA_MARGIN;
    int keep = lo > 0 ? lo / bc->pool_swa.block_size : 0;
    if (keep > sl->n_blocks) keep = sl->n_blocks;
    for (; sl->swa_lo < keep; sl->swa_lo++) {
        (void)kv_pool_unref(&bc->pool_swa, sl->table_swa[sl->swa_lo]);
        sl->table_swa[sl->swa_lo] = -1;
    }
}

/* The most rows a step of group gr may have with draft rows, when it has
 * `decoders` decode rows and (prefill) jobs reading their prompts. Draft
 * rows must not change any other row's output, or the text would differ
 * from a run without them (ROADMAP 3.18). The CPU's batched pass gives a
 * row the same bits at any row count: the step's row cap. A device part
 * keeps a row's bits only while every kernel stays the one the step runs
 * without drafts (DvBackendOps.same_kernel_rows, the least over the
 * group's parts); and a prompt chunk is sized by the rows left after the
 * decode rows, so with a job reading its prompt a device step drafts
 * nothing (a smaller chunk would run other kernels for that prompt). */
static int spec_row_limit(const BatchCore *bc, const Group *gr, int decoders, int prefill) {
    int cap = bc->opt.max_batch_rows;
    if (!bc->opt.n_parts || decoders < 1) return cap;
    if (prefill) return decoders;
    int lim = cap;
    for (int p = gr->p0; p < gr->p1; p++) {
        int r = bc->opt.ops[p]->same_kernel_rows(bc->opt.part[p], decoders);
        if (r < lim) lim = r;
    }
    return lim;
}

/* Plans group gi's rows. Returns the number of slots in its order[] (0: no
 * rows). */
static int plan(BatchCore *bc, int gi) {
    Group *gr = &bc->grp[gi];
    int n_slots = bc->opt.n_slots, cap = bc->opt.max_batch_rows;
    int *order = gr->order, *count = gr->count;
    int n_order = 0, rows = 0, max_seqs = bc->opt.max_seqs > 0 ? bc->opt.max_seqs : n_slots;
    memset(count, 0, (size_t)n_slots * sizeof(int));
    /* Decode rows still to plan: draft rows never take one's place. And
     * the draft depth that pays for this many drafting slots (a request
     * with "speculative": false adds the same rows at every depth, so the
     * policy compares depths by the drafters' tokens alone). */
    int decoders = 0, drafters = 0, prefill = 0, step_decode_rows = 0;
    for (int i = gr->s0; i < gr->s1; i++) {
        Slot *sl = &bc->slots[i];
        /* Only this group's slots: the other group's flags are its step's,
         * which spec_learn reads when that step ends. */
        if (!sl->job || atomic_load(&sl->job->group) != gi || sl->job->g.done) continue;
        sl->sp_kept = 0;
        sl->sp_draft = 0;
        if (gen_session_needs_logits(&sl->job->g)) {
            decoders++;
            sl->sp_draft = bc->spec_ok && sl->job->g.gp->spec_tokens > 0;
            drafters += sl->sp_draft;
        } else {
            prefill = 1;
        }
    }
    if (decoders > max_seqs) decoders = max_seqs;
    if (drafters > decoders) drafters = decoders;
    /* Prompt-only rows (embeddings, rerank: gp->pool_out) beside decode
     * rows: at most as many as the step's decode rows, so a stream of them
     * keeps the decode steps short. Measured (3-36 B, Qwen3-Embedding on a
     * c7i: 4 streams, 2 embeddings clients): this cap kept TPOT within the
     * exclusive path's and served more embeddings; a cap of 16 rows put
     * TPOT ~50% over. A step without decode rows takes them uncapped. */
    int pool_left = decoders > 0 ? decoders : INT_MAX;
    int lim = spec_row_limit(bc, gr, decoders, prefill);
    /* No room for a draft row: the policy is not asked (nor its exploring
     * paid for). */
    if (lim <= decoders) drafters = 0;
    gr->spec_n = drafters;
    gr->spec_depth = drafters ? spec_policy_depth(&gr->spec, drafters, bc->opt.spec_tokens) : 0;
    if (gr->spec_depth > 0 && bc->opt.draft_cfg) {
        ctx_flush(bc);
        if (bc->mtp == MTP_DFLASH) df_propose(bc, gi);
        else if (bc->mtp) mtp_propose(bc, gi);
        else draft_propose(bc, gi);
    }

    /* Decode rows first (one each), so generation never waits behind a
     * long prompt; prefill chunks take what is left, oldest job first. */
    for (int pass = 0; pass < 2 && rows < cap; pass++) {
        for (;;) {
            int pick = -1;
            for (int i = gr->s0; i < gr->s1; i++) {
                Slot *sl = &bc->slots[i];
                if (!sl->job || atomic_load(&sl->job->group) != gi || count[i] || sl->job->g.done) continue;
                if (gen_session_needs_logits(&sl->job->g) != (pass == 0)) continue;
                if (pick < 0 || sl->admit_seq < bc->slots[pick].admit_seq) pick = i;
            }
            if (pick < 0 || rows >= cap || n_order >= max_seqs) break;
            const GenSession *g = &bc->slots[pick].job->g;
            const int pool = g->gp->pool_out != NULL;
            if (pool && pool_left <= 0) { count[pick] = -1; continue; }
            int room = pool && pool_left < cap - rows ? pool_left : cap - rows;
            /* --prefill-budget: beside decode rows the prompt chunks take what
             * the budget leaves after the decode and draft rows (planned
             * first, never cut); the first chunk takes at least one row, so
             * a waiting prompt still moves when the decode rows fill it. */
            if (pass == 1 && step_decode_rows > 0 && bc->opt.prefill_budget > 0) {
                const int left = bc->opt.prefill_budget - rows;
                if (left < 1 && rows > step_decode_rows) break;
                if (left < room) room = left < 1 ? 1 : left;
            }
            int n = gen_session_input_rows(g, gr->row_tok + rows, gr->row_pos + rows, room);
            if (n > 0 && bc->paged) {
                /* The rows' positions are consecutive: blocks up to the last. */
                int replan;
                n = plan_blocks(bc, gi, pick, gr->row_pos[rows], n, count, &rows, &n_order, &replan);
                if (replan) continue;
            }
            if (n <= 0) { count[pick] = -1; continue; }
            /* On device parts, a prompt chunk that would leave the
             * prompt's last row alone for the next step gives that row up
             * to it: a device runs a prompt's last row in its chunk's
             * kernel, and a one-row chunk would run it as a decode row
             * (cu_model.c stage_meta), with other bits. The prompt takes
             * as many steps either way. The CPU's batched pass gives a row
             * the same bits at any row count, so its steps keep the cut. */
            if (pass == 1 && bc->opt.n_parts && n >= 2 && !gen_session_row_wants(g, n - 1) &&
                gen_session_row_wants(g, n))
                n--;
            int d = 0;
            if (pass == 0) {
                decoders--;
                if (gr->spec_depth > 0) d = plan_drafts(bc, gr, pick, rows, lim - rows - 1 - decoders);
            }
            for (int k = 0; k < n + d; k++) {
                gr->row_state[rows + k] = bc->slots[pick].s;
                gr->row_slot[rows + k] = pick;
                gr->part_slot[rows + k] = pick - (bc->routes > 1 ? gr->s0 : 0);
                gr->row_want[rows + k] = (unsigned char)(k >= n || gen_session_row_wants(g, k));
                /* A greedy row's id from the device, where the last part
                 * takes the argmax itself (row 5-193; not with drafts:
                 * their verify reads every row's logits). greedy_ok reads
                 * the session's current step, so it holds for a decode
                 * row (k 0) and not for a prompt's last row, whose first
                 * sample goes the host path. */
                gr->row_mask[rows + k].n = 0;
                if (gr->row_want[rows + k] && d == 0 && bc->greedy_ids &&
                    gen_session_greedy_ok(g)) {
                    DvMask *mk = &gr->row_mask[rows + k];
                    gr->row_want[rows + k] = 2;
                    mk->n = gen_session_greedy_mask(g, &mk->ids);
                }
                gr->row_pool[rows + k] = (unsigned char)(k < n && gen_session_row_pools(g, k));
                gr->row_spec[rows + k] = (unsigned char)(k >= n);
            }
            if (pool) pool_left -= n;
            n += d;
            if (pass == 0) step_decode_rows += n;
            count[pick] = n;
            order[n_order++] = pick;
            rows += n;
        }
    }
    gr->rows = rows;
    gr->n_order = rows ? n_order : 0;
    /* A step of prompt rows only goes on the prompt steps' line
     * (prompt_cost_note): a decode or draft row in it is not a prompt
     * row's cost. */
    gr->prompt_step = rows > 0 && step_decode_rows == 0;
    gr->decode_rows = step_decode_rows;
    return gr->n_order;
}

/* 1 when every row of group gr's step wants logits: a decode step, the
 * only kind whose time the spec policy learns from (a prompt chunk's time
 * says nothing about drafting). */
static int decode_step(const Group *gr) {
    for (int r = 0; r < gr->rows; r++) if (!gr->row_want[r]) return 0;
    return 1;
}

/* After group gr's step was consumed: its time (secs, from before its plan:
 * a draft's passes run there) and each slot's drafts go to the group's
 * policy (the boundary's thread, after every task). */
static void spec_learn(BatchCore *bc, Group *gr, double secs) {
    if (!bc->opt.spec_tokens || !decode_step(gr)) return;
    int tokens = 0, drafts = 0;
    for (int o = 0, r = 0; o < gr->n_order; o++) {
        const int idx = gr->order[o];
        for (int k = 0; k < gr->count[idx]; k++, r++) drafts += gr->row_spec[r];
        if (bc->slots[idx].sp_draft) tokens += 1 + bc->slots[idx].sp_kept;
    }
    /* A step that carried no draft row (no request's text had a match)
     * cost what a depth-0 step costs, whatever depth it asked for. */
    spec_policy_step(&gr->spec, gr->spec_n, drafts ? gr->spec_depth : 0, tokens, secs);
}

static void step_trace_report(void) {
    if (++g_st.steps % 512) return;
    double k = 1e-6 * (double)g_st.steps;
    DLOG_INFO("[step-trace] {} steps, us per step: collect {:.1}, consume {:.1} ({:.1} per sampled row; "
              "sessions on the pool {:.1}), boundary {:.1}, plan {:.1}, begin {:.1}", g_st.steps,
              g_st.end / k, g_st.consume / k,
              g_st.sampled ? g_st.consume * 1e6 / (double)g_st.sampled : 0.0, g_st.consume_cpu / k,
              g_st.boundary / k, g_st.plan / k, g_st.begin / k);
}

static int part_device(const BatchCore *bc, int p) {
    return bc->opt.device ? bc->opt.device[p] : 0;
}

/* Slot idx's next device chunk (prefill_begin_step's rule): its row
 * count, or 0 when the job's next rows are not a chunk the device takes
 * (not prompt rows, too few, or something the device does not run: a LoRA
 * adapter, steering, prompt logprobs). The chunk starts at the job's next
 * KV row: its next prompt row, or for a preempted job recomputing its KV
 * the first row the cache did not hold (a chunk boundary, dev_align), so
 * the recompute runs the chunks a cold run ran; it stops at the prompt's
 * end (the generated rows were the CPU's, and the CPU recomputes them). take: the chunk's rows
 * into bc->pf_tok / pf_pos and, paged, blocks for all of them (plan took
 * blocks only for the rows it planned); else only the count, nothing
 * taken. */
static int device_chunk(BatchCore *bc, int idx, int take, int probe) {
    Slot *sl = &bc->slots[idx];
    const GenSession *g = &sl->job->g;
    const RunState *st = sl->s;
    const int pos = g->kv_pos;
    /* Off, or a job whose KV is the CPU's (row 5-48): only a probe. */
    if (!probe && (atomic_load_explicit(&bc->pf_off, memory_order_relaxed) || g->kv_cpu)) return 0;
    if (pos >= g->n_prompt - 1 || st->active_lora || (st->steer.v && st->steer.scale != 0.0f) ||
        gen_session_needs_logits(g) || g->gp->pool_out)
        return 0;
    const int c = bc->opt.prefill_max_rows, left = g->n_prompt - pos;
    int n = left < c ? left : c;
    if (n < dev_floor(bc) || (pos < g->step && pos + n > g->step)) return 0;
    if (!take) return n;
    n = gen_session_input_rows(g, bc->pf_tok, bc->pf_pos, n);
    if (n > 0 && bc->paged) {
        int covered = slot_grow(bc, sl, bc->pf_pos[0] + n) - bc->pf_pos[0];
        if (covered < n) n = covered;
    }
    return n >= dev_floor(bc) ? n : 0;
}

/* The prefill device (opt.prefill_ops): the step's first job whose next
 * rows are a device chunk (device_chunk; decode rows are planned first,
 * so it is the oldest prompt's) runs that chunk there and leaves the step,
 * so the CPU runs the rest while the device runs the chunk. The chunk is
 * read from the session, not from the step's rows: the next
 * prefill_max_rows prompt rows, or the rest of the prompt. Cached KV is
 * reused only up to a multiple of prefill_max_rows (dev_align), so a
 * prompt's chunks start at the same positions whatever the caches held,
 * and once the device's graphs are ready its KV depends on the request
 * alone. A chunk shorter than dev_floor stays with the CPU.
 * Returns the slot index of the chunk begun, or -1 when none was (no
 * candidate, or the device declined: the CPU runs the planned rows).
 * *n_out gets its rows, *want_out whether its last row wants logits, and
 * f the chunk's wait when the module hands it over (NULL: it waits in
 * prefill_end). */

static int prefill_begin_step(BatchCore *bc, Group *gr, PrefillDevRun *run, int *n_out,
                              int *want_out, DvFence *f) {
    const BatchCoreOptions *o = &bc->opt;
    if (!o->prefill_ops || !o->prefill_part) return -1;
    /* Off (row 5-48): every PREFILL_PROBE_CHUNKS of the CPU's prompt
     * chunks, one chunk goes to the device as a probe, the step laid out
     * as when it is on (the chunks leave it), so its time is the one it
     * would serve at. */
    const int probe = atomic_load(&bc->pf_off) && bc->pf_since >= PREFILL_PROBE_CHUNKS;
    int pick = -1, n = 0;
    for (int k = 0; k < gr->n_order && pick < 0; k++)
        if ((n = device_chunk(bc, gr->order[k], 1, probe)) > 0) pick = gr->order[k];
    if (pick < 0) return -1;
    Slot *sl = &bc->slots[pick];
    int rc = prefill_dev_begin(run, o->prefill_ops, o->prefill_part, sl->s, bc->pf_tok, n, bc->pf_pos[0],
                               bc->cfg, bc->w, f);
    bc->pf_probe = probe && rc == 0;
    if (probe) bc->pf_since = 0;
    if (rc != 0) {
        /* Declined (1), or failed to start (-1: nothing was written): the
         * CPU runs the rows plan() gave the job. */
        if (rc < 0) DLOG_WARN("[parallel] the prefill device could not start a prompt chunk; the CPU runs it");
        if (!probe) atomic_fetch_add(&bc->prefill_declined, gr->count[pick]);
        return -1;
    }
    *n_out = n;
    *want_out = !probe && gen_session_row_wants(&sl->job->g, n - 1);
    /* The chunk leaves the CPU's step, and so does every other job's
     * device chunk: it waits for the device (a later step) instead of
     * running on the CPU, so which device computes a prompt's KV does not
     * depend on what else the server runs. */
    int rows = gr->rows, n_order = gr->n_order;
    for (int k = n_order - 1; k >= 0; k--) {
        int idx = gr->order[k];
        if (idx == pick || device_chunk(bc, idx, 0, probe) > 0)
            unplan(gr, idx, gr->count, &rows, &n_order);
    }
    gr->rows = rows;
    gr->n_order = n_order;
    return pick;
}

/* Learns the prefill device's floor (row 5-47) from one step: dev_s the
 * seconds its chunk took (>= 0; dev_exact 0: an upper bound, the chunk
 * was collected after the CPU's longer rows), or cpu_s the seconds the
 * CPU's forward pass over cpu_rows prompt rows took (< 0: none). The
 * device's time is an average (prefill_dev_cost): its graph has one shape,
 * so the rows barely move it (wini's NPU, SmolLM2-135M: 26.8 ms at 16
 * rows, 28.7 at 255). The CPU's is the line through its recent steps
 * (chunk_cost; its cost per row until two sizes give a slope). The floor
 * is then prefill_dev_floor's; with either cost not measured yet it
 * stays. Under --placement auto (opt.prefill_may_off, row 5-48) the same
 * costs turn the device off and on (prefill_dev_off): its chunk against
 * the CPU's step over as many rows. */
static void pf_floor_note(BatchCore *bc, double dev_s, int dev_exact, int cpu_rows, double cpu_s) {
    if (dev_s >= 0) bc->pf_dev_s = prefill_dev_cost(bc->pf_dev_s, dev_s, dev_exact);
    if (cpu_s >= 0 && cpu_rows > 0) chunk_cost_add(&bc->pf_cpu, cpu_rows, cpu_s);
    ChunkFit f;
    if (!chunk_cost_fit(&bc->pf_cpu, &f)) return;
    const int c = bc->opt.prefill_max_rows;
    const int floor = prefill_dev_floor(bc->pf_dev_s, f.w, f.r, 1, c);
    if (floor > 0) atomic_store_explicit(&bc->pf_floor, floor, memory_order_relaxed);
    if (!bc->opt.prefill_may_off) return;
    const double cpu_c = f.w + c * f.r;
    const int was = atomic_load(&bc->pf_off), off = prefill_dev_off(bc->pf_dev_s, cpu_c, was);
    if (off == was) return;
    atomic_store(&bc->pf_off, off);
    bc->pf_since = 0;
    DLOG_INFO("[parallel] the prefill device's {}-row chunk takes {:.1} ms, the CPU's {:.1} ms: "
              "new requests' prompts run on {}", c, bc->pf_dev_s * 1e3, cpu_c * 1e3,
              off ? "the CPU (the device is probed every few chunks)" : "the device again");
}

/* The chunk prefill_begin_step began on slot idx (n rows): waits for it,
 * and the session takes its rows as the CPU's step would have given them
 * (no logits but the last row's, when it wants them). */
static void prefill_end_step(BatchCore *bc, PrefillDevRun *run, int idx, int n, int want) {
    Slot *sl = &bc->slots[idx];
    GenSession *g = &sl->job->g;
    int rc = prefill_dev_end(run, bc->cfg, bc->w, &bc->sb, bc->tp, want ? bc->pf_logits : NULL);
    if (bc->pf_probe) {
        /* A probe (row 5-48): the device's time alone. The job did not
         * take the rows, so the CPU computes them in a later step (over
         * the K and V the device wrote: no row reads them first). It
         * stands for the device's cost now (an average would take many
         * probes to follow a device that got faster): a timed chunk
         * replaces the estimate, a bound below it lowers it to the bound. */
        const double s = run->t1 - run->t0;
        bc->pf_probe = 0;
        if (rc != 0) DLOG_WARN("[parallel] the prefill device's probe chunk failed");
        else if (run->exact || s < bc->pf_dev_s) bc->pf_dev_s = s;
        pf_floor_note(bc, -1.0, 0, 0, -1.0);
        return;
    }
    if (rc == 0) pf_floor_note(bc, run->t1 - run->t0, run->exact, 0, -1.0);
    if (rc != 0) {
        DLOG_ERROR("[parallel] the prefill device's chunk failed");
        g->finish = GEN_FINISH_ERROR;
        g->done = 1;
        return;
    }
    atomic_fetch_add(&bc->prefill_rows, n);
    atomic_fetch_add(&bc->pf_chunks[0], 1);
    /* The chunk a cold run has here (dev_chunk): canon grows; any other
     * (after a declined chunk, or cut short by the pool) is not a cold
     * run's, and nothing of the job goes to the disk store. */
    const int c = dev_chunk(bc, g), rest = g->n_prompt - run->pos0, full = rest < c ? rest : c;
    if (run->pos0 == sl->canon && run->pos0 % c == 0 && n == full) sl->canon = run->pos0 + n;
    else g->kvs = NULL;
    for (int k = 0; k < n && !g->done; k++) gen_session_consume(g, k == n - 1 && want ? bc->pf_logits : NULL);
    if (bc->paged) {
        slot_register_blocks(bc, sl);
        spec_trim(bc, sl);
        swa_trim(bc, sl);
    }
}

/* The end of step_cpu's step: the prefill device's chunk (slot pf, -1:
 * none; its wait already run when it was in flight) is collected after
 * the CPU's rows, then the step's bookkeeping. t0 is the step's start;
 * err the CPU's result. */
static void step_cpu_finish(BatchCore *bc, int pf, double t0, TernaryError err) {
    Group *gr = &bc->grp[0];
    if (pf >= 0) prefill_end_step(bc, &bc->pf_run, pf, bc->pf_n, bc->pf_want);
    gr->steps++;
    gr->last_rows = gr->rows;
    gr->last_decode_rows = gr->decode_rows;
    gr->last_secs = now_s() - t0;
    /* A step the device took part in says nothing about drafting on the CPU. */
    if (err == TN_OK && pf < 0) spec_learn(bc, gr, gr->last_secs);
}

/* The step's chunk in flight (step_cpu with may_fence): its wait has
 * returned, so the device is done with it; the step ends here. */
static void prefill_collect(BatchCore *bc) {
    bc->pf_flight = 0;
    step_cpu_finish(bc, bc->pf_slot, bc->pf_t0, TN_OK);
}

/* A recurrent model's step: each session's draft rows (after its decode
 * row) arm its state's rollback record, which consume_session settles with
 * the rows the verifier kept; a session without draft rows disarms it. */
static void arm_rollbacks(BatchCore *bc, const Group *gr) {
    for (int o = 0, r = 0; o < gr->n_order; o++) {
        const int n = gr->count[gr->order[o]];
        int d = 0, p0 = 0;
        for (int k = 0; k < n; k++)
            if (gr->row_spec[r + k] && d++ == 0) p0 = gr->row_pos[r + k];
        (void)q35_rollback_arm(bc->slots[gr->order[o]].s, p0, d);
        r += n;
    }
}

/* The CPU forward pass over every active job (no parts): one row (a lone
 * job decoding) runs the single-sequence forward, ~5% faster than a
 * one-row batch and exactly what generate_ex runs. A prompt chunk may run
 * on the prefill device meanwhile (prefill_begin_step). With may_fence, a
 * chunk whose module handed its wait over (DvHost.wait_offload) stays in
 * flight once the CPU's rows are done: its wait goes to *fence and the
 * step returns 1, so this device thread is free while the device runs;
 * the next run collects it (prefill_collect). Else the step ends here (the
 * wait run on this thread, or prefill_end's) and returns 0. */
static int step_cpu(BatchCore *bc, int may_fence, DvFence *fence) {
    Group *gr = &bc->grp[0];
    double t0 = now_s();   /* from planning: a draft model's passes run in plan */
    const int planned = plan(bc, 0);
    note_kv_held(bc);
    if (planned == 0) return 0;
    (void)xtc_tail_app(DV_TAIL_STEP, DV_TAIL_STEP_DETAIL(gr->rows, bc->trace_id));
    DvFence f = DV_FENCE_NONE;
    int pf = prefill_begin_step(bc, gr, &bc->pf_run, &bc->pf_n, &bc->pf_want, &f);
    /* A prefill device's job whose rows a cold run computes on the device
     * run here (its chunk declined, or the device off) no longer holds a
     * cold run's KV: the disk store does not get it (and canon stops, so
     * neither does the block cache). A job whose KV is the CPU's
     * (kv_cpu) is a CPU-only server's job. Each job's prompt rows here
     * are a CPU chunk (pf_chunks, and pf_since toward a probe). */
    for (int o = 0; dev_chunk(bc, NULL) && o < gr->n_order; o++) {
        GenSession *g = &bc->slots[gr->order[o]].job->g;
        if (g->kv_pos < g->n_prompt - 1 && !g->gp->pool_out) {
            atomic_fetch_add(&bc->pf_chunks[1], 1);
            if (atomic_load(&bc->pf_off)) bc->pf_since++;
        }
        if (dev_chunk(bc, g) && g->kv_pos < dev_cold_end(bc, g)) g->kvs = NULL;
    }
    TernaryError err = TN_OK;
    float *single = NULL;
    if (bc->recurrent) arm_rollbacks(bc, gr);
    /* A row left alone by the device's chunk keeps the batched kernels it
     * would have had beside the chunk: the device changes no row's bits.
     * An MTP draft needs every row's trunk streams: the rows pass. */
    if (gr->rows == 1 && pf < 0 && !gr->row_pool[0] && !bc->mtp) {
        single = transformer_forward(gr->row_tok[0], gr->row_pos[0], bc->cfg, bc->w,
                                     gr->row_state[0], bc->mc, bc->tp);
        if (!single) err = TN_ERR_UNSUPPORTED;
    } else if (gr->rows > 0) {
        bc->sb.row_hidden = gr->row_pool;
        bc->sb.hidden_out = gr->pool_x;
        bc->sb.hc_res_out = bc->mtp == MTP_QWEN4 ? bc->mtp_res : NULL;
        if (bc->mtp == MTP_DFLASH) {
            bc->sb.tap_layer = bc->df_w.dflash->tap_layer;
            bc->sb.n_taps = bc->df_w.dflash->n_taps;
            bc->sb.tap_out = bc->df_taps;
        }
        /* A nextn draft pairs with every row's final-normed hidden, which
         * is also what a pooled (embedding) row wants: copied below. */
        if (bc->mtp == MTP_NEXTN) {
            memset(bc->mtp_all, 1, (size_t)gr->rows);
            bc->sb.row_hidden = bc->mtp_all;
            bc->sb.hidden_out = bc->mtp_res;
        }
        const double tf = now_s();
        err = transformer_forward_multi_ex(gr->row_tok, gr->row_pos, gr->row_state, gr->rows,
                                           gr->row_want, bc->cfg, bc->w, &bc->sb, bc->mc,
                                           bc->tp, bc->logits);
        /* The CPU's prompt rows, beside a device chunk or not: a point on
         * its line for the device's floor (only the forward pass is timed:
         * the step's time includes the wait for the device). */
        if (err == TN_OK && dev_chunk(bc, NULL) && gr->prompt_step)
            pf_floor_note(bc, -1.0, 0, gr->rows, now_s() - tf);
        const size_t dim = (size_t)bc->cfg->dim;
        for (int k = 0, h = 0; bc->mtp == MTP_NEXTN && k < gr->rows; k++)
            if (gr->row_pool[k])
                memcpy(gr->pool_x + (size_t)(h++) * dim, bc->mtp_res + (size_t)k * dim,
                       dim * sizeof(float));
        bc->sb.row_hidden = NULL;
        bc->sb.hidden_out = NULL;
        bc->sb.tap_out = NULL;
    }
    if (err != TN_OK)
        DLOG_ERROR("[parallel] batched forward failed: {}", tn_error_str(err));
    /* The CPU's rows first: the device chunk's head reuses the scratch. */
    if (gr->rows) consume(bc, gr, err, single, bc->logits);
    bc->sb.hc_res_out = NULL;
    if (bc->mtp == MTP_DFLASH && err == TN_OK && gr->rows) df_process(bc, gr);
    else if (bc->mtp && err == TN_OK && gr->rows) mtp_process(bc, gr);
    ctx_flush(bc);
    for (int o = 0; bc->paged && err == TN_OK && o < gr->n_order; o++) {
        Slot *sl = &bc->slots[gr->order[o]];
        if (atomic_load(&sl->cow_left) == 0) cow_release(bc, sl);   /* every part copied */
        slot_register_blocks(bc, sl);
        spec_trim(bc, sl);
        swa_trim(bc, sl);
    }
    if (pf >= 0 && f.fn) {
        /* The CPU's rows are done and the chunk may still run: the step
         * goes on once its wait returned. A failed chunk (-1) shows in
         * prefill_end, which then returns NULL. */
        if (may_fence) {
            bc->pf_flight = 1;
            bc->pf_slot = pf;
            bc->pf_t0 = t0;
            *fence = f;
            return 1;
        }
        (void)dv_fence_wait_any(&f, -1);
    }
    step_cpu_finish(bc, pf, t0, err);
    return 0;
}

/* After part p's step failed: whether its device is lost, asked only now
 * (the op waits for the device), and remembered for the engine. */
static void note_device_lost(BatchCore *bc, int p) {
    const DvBackendOps *ops = bc->opt.ops[p];
    if (!dv_op_has(ops, device_lost) || !ops->device_lost(bc->opt.part[p])) return;
    if (!atomic_exchange(&bc->device_lost, 1))
        DLOG_ERROR("[parallel] the GPU device was lost ({} part {})", ops->name, p);
}

/* Part p failed for group gi: the step stops, and the group's boundary
 * (on the last part's device, where sessions are touched) ends its rows. */
static void stage_failed(BatchCore *bc, int gi, int p) {
    Group *gr = &bc->grp[gi];
    DLOG_ERROR("[parallel] batched forward failed: {}", tn_error_str(TN_ERR_UNSUPPORTED));
    note_device_lost(bc, p);
    gr->failed = 1;
    gr->stage = gr->p1;
}



/* Collects the output of the part group gi began last (its fence
 * signalled): the hidden states, copied into the group's own buffer (the
 * part's output is only valid until its next begin, which may be the other
 * group's), or, after the last part, the logits, sampled in place. */
/* After a device step with a hidden-state draft: the part's rows (end_taps)
 * where a CPU step's go, then the draft's processing, as step_cpu runs
 * it, except that after a decode step its pass waits for the next step's
 * begin (ctx_flush). A prompt chunk's pass (as many rows as the chunk)
 * runs here: deferred, it would land in the next step, a decode step whose
 * time the spec policy learns from. */
static void part_hidden_rows(BatchCore *bc, Group *gr, const float *taps) {
    ctx_flush(bc);
    /* A draft on the part reads the taps where the step left them, which
     * the next step overwrites: its context pass is queued now, ahead of
     * that step on the device's stream. */
    if (bc->opt.draft_on_part) {
        df_process(bc, gr);
        ctx_flush(bc);
        return;
    }
    const size_t wide = bc->mtp == MTP_DFLASH ? (size_t)bc->df_w.dflash->n_taps * bc->cfg->dim
                                              : (size_t)bc->mtp_wide;
    memcpy(bc->mtp == MTP_DFLASH ? bc->df_taps : bc->mtp_res, taps,
           (size_t)gr->rows * wide * sizeof(float));
    if (bc->mtp == MTP_DFLASH) df_process(bc, gr);
    else mtp_process(bc, gr);
    if (!decode_step(gr)) ctx_flush(bc);
}

/* 1 when a job of group gr's step drafts (its request's spec_tokens): only
 * then does a hidden-state draft need the step's rows. Before consume,
 * which may end the jobs. */
static int step_drafts(const BatchCore *bc, const Group *gr) {
    for (int o = 0; o < gr->n_order; o++) {
        const BatchCoreJob *j = bc->slots[gr->order[o]].job;
        if (j && j->g.gp->spec_tokens > 0) return 1;
    }
    return 0;
}

static void stage_collect(BatchCore *bc, int gi) {
    Group *gr = &bc->grp[gi];
    int p = gr->stage - 1, last = p == gr->p1 - 1;
    gr->in_flight = 0;
    double t0 = g_st.on ? now_s() : 0;
    float *out = bc->opt.ops[p]->end(bc->opt.part[p]);
    if (g_st.on) g_st.end += now_s() - t0;
    if (!last && out) memcpy(gr->x, out, (size_t)gr->rows * (size_t)bc->cfg->dim * sizeof(float));
    atomic_store(&bc->holder[p], -1);   /* the part's output is consumed or copied */
    if (last) {
        int any_want = 0;
        for (int r = 0; r < gr->rows; r++) any_want |= gr->row_want[r];
        /* Without wanted rows end returns NULL whether the step ran or not:
         * a module of ABI DV_ABI_STEP_STATUS says which, an older one
         * cannot (its failed prompt chunk counts as run). */
        const DvBackendOps *ops = bc->opt.ops[p];
        int failed = !out && (any_want || (dv_op_has(ops, step_failed) &&
                                           ops->step_failed(bc->opt.part[p])));
        TernaryError err = failed ? TN_ERR_UNSUPPORTED : TN_OK;
        if (err != TN_OK) {
            DLOG_ERROR("[parallel] the device step failed");
            note_device_lost(bc, p);
        }
        double t1 = g_st.on ? now_s() : 0;
        gr->ids = out && dv_op_has(ops, end_ids) ? ops->end_ids(bc->opt.part[p]) : NULL;
        const float *taps = err == TN_OK && bc->mtp && bc->spec_ok && bc->taps_on &&
                                    step_drafts(bc, gr)
                                ? ops->end_taps(bc->opt.part[p]) : NULL;
        consume(bc, gr, err, NULL, out);
        gr->ids = NULL;
        if (bc->recurrent && bc->part_undo) part_settle_rollbacks(bc, gr, err);
        if (taps && gr->rows) part_hidden_rows(bc, gr, taps);
        /* Paged parts: the step wrote its rows' blocks on every part, so
         * full ones may be cached; a rejected draft's blocks go back. */
        for (int o = 0; bc->paged && err == TN_OK && o < gr->n_order; o++) {
            Slot *sl = &bc->slots[gr->order[o]];
            if (atomic_load(&sl->cow_left) == 0) cow_release(bc, sl);   /* every part copied */
            slot_register_blocks(bc, sl);
            spec_trim(bc, sl);
            swa_trim(bc, sl);
        }
        if (g_st.on) {
            g_st.consume += now_s() - t1;
            for (int r = 0; r < gr->rows; r++) g_st.sampled += gr->row_want[r] != 0;
        }
        gr->steps++;
        gr->last_rows = gr->rows;
        gr->last_decode_rows = gr->decode_rows;
        gr->last_secs = now_s() - gr->t_plan;
        if (err == TN_OK && gr->prompt_step && bc->kvio_on)
            prompt_cost_note(bc, gr->rows, gr->last_secs);
        if (err == TN_OK) spec_learn(bc, gr, now_s() - gr->t_spec);
        if (bc->routes > 1 && gr->rows > 0 && gr->rows == gr->n_order && gr->rows <= gr->probe_rows) {
            /* measured / predicted, averaged over about 16 pure decode
             * steps (one row per job: the probe says nothing about prompt
             * chunks) */
            double scale = scale_get(&gr->scale);
            double ratio = gr->last_secs / (route_step(gr, gr->rows) / scale);
            scale_set(&gr->scale, scale + (ratio - scale) / 16);
            /* Split by whether the other route ran during the step (2
             * routes: its job count now is the one that counts). Only
             * this thread writes them, so read, average, store is safe. */
            int shared = atomic_load(&bc->grp[1 - gi].n_jobs) > 0;
            atomic_llong *sc = shared ? &gr->scale_shared : &gr->scale_alone;
            double old = scale_get(sc);
            scale_set(sc, old > 0 ? old + (ratio - old) / 16 : ratio);
        }
        return;
    }
    if (!out) stage_failed(bc, gi, p);
}

/* Begins part gr->stage for group gi. Returns 1 with the part's fence in
 * *f (none when the step already finished: collect at once), 0 when the
 * part failed (the rows' sessions were ended). */
/* The step's rows' adapters and steering into gr->row_extras, from their
 * slots' RunStates (set when the job took its slot); NULL when no row has
 * either. A model whose parts do not all apply them refuses both before a
 * job runs (device_setup's extras check), so every part gets the array. */
static const DvRowExtras *step_extras(Group *gr) {
    int any = 0;
    for (int r = 0; r < gr->rows; r++) {
        const RunState *s = gr->row_state[r];
        gr->row_extras[r].lora = s->active_lora;
        gr->row_extras[r].steer = s->steer;
        any |= s->active_lora != NULL || (s->steer.v && s->steer.scale != 0.0f);
    }
    return any ? gr->row_extras : NULL;
}

/* Before a step of the one part with a job that drafts: the part keeps
 * the draft's taps from then on (set_taps between steps; a part drops its
 * recorded steps, which lack them). A part that refuses them now turns
 * drafting off for the core. */
static void part_taps_on(BatchCore *bc, const Group *gr) {
    if (bc->taps_on || bc->n_taps == 0 || !bc->spec_ok || !step_drafts(bc, gr)) return;
    if (bc->opt.ops[0]->set_taps(bc->opt.part[0], bc->taps, bc->n_taps) != 0) {
        DLOG_ERROR("[spec] the part refused the draft's taps: no drafts from now on");
        bc->spec_ok = 0;
        return;
    }
    bc->taps_on = 1;
}

/* Copy-on-write before group gr's step begins on part p (its holder): each
 * of the step's slots whose block cow_dst still lacks this part's copy of
 * cow_src's first cow_n rows gets it, ordered before the step's writes. */
static int cow_copies(BatchCore *bc, const Group *gr, int p) {
    for (int o = 0; o < gr->n_order; o++) {
        Slot *sl = &bc->slots[gr->order[o]];
        const unsigned bit = 1u << p;
        if (sl->cow_src < 0 || !(atomic_load(&sl->cow_left) & bit)) continue;
        if (bc->opt.ops[p]->kv_block_copy(bc->opt.part[p], sl->cow_src, sl->cow_dst, sl->cow_n))
            return -1;
        atomic_fetch_and(&sl->cow_left, ~bit);
    }
    return 0;
}

static int stage_begin(BatchCore *bc, int gi, DvFence *f) {
    Group *gr = &bc->grp[gi];
    int p = gr->stage;
    part_taps_on(bc, gr);
    DvStep st = { gr->rows, p == gr->p0 ? gr->row_tok : NULL, p == gr->p0 ? NULL : gr->x, gr->row_pos,
                  gr->part_slot, gr->row_want, gr->row_mask, step_extras(gr), NULL, NULL };
    if (bc->paged) {
        for (int r = 0; r < gr->rows; r++) gr->row_table[r] = bc->slots[gr->row_slot[r]].table;
        st.table = gr->row_table;
    }
    if (bc->swa) {
        for (int r = 0; r < gr->rows; r++)
            gr->row_table_swa[r] = bc->slots[gr->row_slot[r]].table_swa;
        st.table_swa = gr->row_table_swa;
    }
    /* No row may write a registered block, which other slots may read
     * (reuse_limit): counted, for the tests. */
    for (int r = 0; bc->paged && p == gr->p0 && r < gr->rows; r++) {
        const Slot *sl = &bc->slots[gr->row_slot[r]];
        if (bc->pool.cached[sl->table[gr->row_pos[r] / bc->pool.block_size]])
            atomic_fetch_add(&bc->cached_writes, 1);
    }
    if (bc->cow && cow_copies(bc, gr, p) != 0) {
        atomic_store(&bc->holder[p], -1);
        stage_failed(bc, gi, p);
        return 0;
    }
    if (dv_part_begin(bc->opt.ops[p], bc->opt.part[p], &st, f) != 0) {
        atomic_store(&bc->holder[p], -1);
        stage_failed(bc, gi, p);
        return 0;
    }
    atomic_store(&bc->holder[p], gi);
    gr->stage = p + 1;
    gr->in_flight = 1;
    return 1;
}

/* The pipeline's lone group (no other group has jobs, so no other step is
 * anywhere) runs every stage on the last part's device: one thread, no
 * hand-off between stages. Only boundaries on that device add jobs to the
 * other groups, so the answer holds until this thread's run returns, and
 * no other thread dispatches on the CPU's pool meanwhile. */
static int lone_group(const BatchCore *bc, int gi) {
    if (bc->n_groups < 2 || bc->routes > 1) return 0;
    for (int g = 0; g < bc->n_groups; g++)
        if (g != gi && atomic_load(&bc->grp[g].n_jobs) > 0) return 0;
    return 1;
}

static int stage_device(const BatchCore *bc, int gi, int p) {
    return lone_group(bc, gi) ? part_device(bc, bc->grp[gi].p1 - 1) : part_device(bc, p);
}

/* 1 when part p has another group's step in flight. */
static int part_held(const BatchCore *bc, int p, int gi) {
    int h = atomic_load(&bc->holder[p]);
    return h != -1 && h != gi;   /* another group's step, or KV I/O (KVIO_HOLD) */
}

/* A debug build's check when jobs have ended: with nothing running and
 * nothing held back, no slot holds a block, no copy-on-write source is
 * held outside the slots' counts, and the pool has every block. A block
 * still out here would never come back. (A demote in progress holds none:
 * its chain's blocks are cached free ones.) */
static void assert_idle_empty(const BatchCore *bc) {
#ifndef NDEBUG
    if (!bc->paged || atomic_load(&bc->n_active) || bc->pre_head) return;
    for (int i = 0; i < bc->opt.n_slots; i++)
        assert(bc->slots[i].n_blocks == 0 && bc->slots[i].cow_src < 0);
    assert(batch_core_kv_committed(bc) == 0);
#else
    (void)bc;
#endif
}

static void finish_done(BatchCore *bc) {
    for (int i = 0; i < bc->opt.n_slots; i++) {
        Slot *sl = &bc->slots[i];
        if (!sl->job || !sl->job->g.done) continue;
        BatchCoreJob *j = sl->job;
        kvio_save(bc, sl);
        gen_session_end(&j->g);               /* flush, snapshot, stats */
        sl->job = NULL;
        sl->s->active_lora = NULL;   /* the job's adapter reference ends with it */
        slot_job_ended(bc, sl);
        int g = atomic_load(&j->group);
        if (g >= 0) atomic_fetch_sub(&bc->grp[g].n_jobs, 1);
        atomic_fetch_sub(&bc->n_active, 1);
        push_done(bc, j);
    }
    note_kv_held(bc);   /* the ended jobs' blocks went back */
    assert_idle_empty(bc);
}

int batch_core_last_rows(const BatchCore *bc, int g) { return bc ? bc->grp[g].last_rows : 0; }

int batch_core_last_decode_rows(const BatchCore *bc, int g) {
    return bc ? bc->grp[g].last_decode_rows : 0;
}

unsigned batch_core_steps(const BatchCore *bc, int g, double *last_secs) {
    *last_secs = bc ? bc->grp[g].last_secs : 0;
    return bc ? bc->grp[g].steps : 0;
}

const SpecPolicy *batch_core_spec_policy(const BatchCore *bc, int g) {
    return bc ? &bc->grp[g].spec : NULL;
}

/* The pipeline (groups > 1, one route) at group gi's boundary, where its
 * jobs are between steps (review F8, 2026-11-17): moves jobs from gi to
 * the group with the fewest until gi has at most one more than it, while
 * pipe_min_jobs or more are active, else every job to group 0 (below that
 * the pipeline does not pay: the parts run one after the other). Without
 * it the split start_job made stayed until the jobs ended: as the load
 * fell, 7 jobs in one group and 1 in the other made a round of two
 * unequal steps, and a group that ran empty left the others running. A
 * moved job joins its new group's next step; no other group can be at its
 * own boundary (every boundary runs on the last part's thread), so its
 * plan never sees the job half-moved. */
static void rebalance(BatchCore *bc, int gi) {
    if (bc->n_groups < 2 || bc->routes > 1) return;
    int total = 0;
    for (int g = 0; g < bc->n_groups; g++) total += atomic_load(&bc->grp[g].n_jobs);
    int pays = pipe_pays(bc, total);
    if (!pays && gi == 0) return;
    for (int i = bc->grp[gi].s0; i < bc->grp[gi].s1; i++) {
        BatchCoreJob *j = bc->slots[i].job;
        if (!j || atomic_load(&j->group) != gi) continue;
        int o = pays ? fewest_jobs(bc, gi) : 0;
        if (pays && atomic_load(&bc->grp[gi].n_jobs) - atomic_load(&bc->grp[o].n_jobs) < 2) break;
        atomic_store(&j->group, o);
        atomic_fetch_sub(&bc->grp[gi].n_jobs, 1);
        atomic_fetch_add(&bc->grp[o].n_jobs, 1);
    }
}

/* The iteration boundary (the last part's device, or the CPU without
 * parts): ends cancelled jobs, finishes done ones, admits waiting ones.
 * Returns 1 when group gi has active jobs to step. With two groups, a job
 * that finished in the other group is finished at that group's boundary:
 * its slot's session may still be mid-step. */
static void demote_step(BatchCore *bc);
static void demote_cancel(BatchCore *bc);

static int boundary(BatchCore *bc, int gi) {
    if (bc->grp[gi].failed) {
        consume(bc, &bc->grp[gi], TN_ERR_UNSUPPORTED, NULL, NULL);
        bc->grp[gi].failed = 0;
    }
    /* A job whose client stopped listening ends now, even mid-prompt. */
    for (int i = bc->grp[gi].s0; i < bc->grp[gi].s1; i++) {
        BatchCoreJob *j = bc->slots[i].job;
        if (j && atomic_load(&j->group) == gi && atomic_load(j->abort) && !j->g.done) {
            j->g.finish = GEN_FINISH_CANCELLED;
            j->g.done = 1;
        }
    }
    /* A preempted job whose client stopped listening ends without coming back. */
    for (BatchCoreJob **link = &bc->pre_head, *prev = NULL; *link; ) {
        BatchCoreJob *j = *link;
        if (!atomic_load(j->abort)) { prev = j; link = &j->next; continue; }
        *link = j->next;
        if (bc->pre_tail == j) bc->pre_tail = prev;
        j->g.finish = GEN_FINISH_CANCELLED;
        gen_session_end(&j->g);
        atomic_fetch_sub(&bc->n_waiting, 1);
        push_done(bc, j);
    }
    if (bc->staged && atomic_load(bc->staged->abort)) {   /* prepared but never started */
        BatchCoreJob *j = bc->staged;
        bc->staged = NULL;
        end_unstarted(j);
        if (j->gp && j->gp->stats) j->gp->stats->finish_reason = GEN_FINISH_CANCELLED;
        atomic_fetch_sub(&bc->n_waiting, 1);
        push_done(bc, j);
    }
    for (int i = bc->grp[gi].s0; i < bc->grp[gi].s1; i++) {
        Slot *sl = &bc->slots[i];
        if (!sl->job || !sl->job->g.done || atomic_load(&sl->job->group) != gi) continue;
        BatchCoreJob *j = sl->job;
        kvio_save(bc, sl);
        gen_session_end(&j->g);               /* flush, snapshot, stats */
        sl->job = NULL;
        sl->s->active_lora = NULL;   /* the job's adapter reference ends with it */
        slot_job_ended(bc, sl);
        atomic_fetch_sub(&bc->grp[gi].n_jobs, 1);
        atomic_fetch_sub(&bc->n_active, 1);
        push_done(bc, j);
    }
    admit(bc);
    note_kv_held(bc);
    assert_idle_empty(bc);
    demote_step(bc);
    rebalance(bc, gi);
    return atomic_load(&bc->grp[gi].n_jobs) > 0;
}

void batch_core_iterate(BatchCore *bc) {
    if (!bc->opt.n_parts) {
        DvFence f;
        (void)batch_core_run(bc, 0, 0, 0, &f);
        return;
    }
    /* Each group to its next boundary: stages run on this thread, whatever
     * their device; a group stops once it reached a boundary after
     * crossing one (one step each). */
    for (int g = 0; g < bc->n_groups; g++) {
        int crossed = 0;
        for (;;) {
            const Group *gr = &bc->grp[g];
            int at_boundary = gr->stage == gr->p1 && !gr->in_flight, collect;
            if (at_boundary && crossed) break;
            int d = batch_core_next(bc, g, &collect);
            if (d < 0) break;
            crossed |= at_boundary;
            DvFence f;
            (void)batch_core_run(bc, g, d, 0, &f);
        }
    }
}

int batch_core_run(BatchCore *bc, int gi, int d, int may_fence, DvFence *fence) {
    Group *gr = &bc->grp[gi];
    int n = bc->opt.n_parts, p1 = gr->p1, last_dev = n ? part_device(bc, p1 - 1) : 0;
    *fence = (DvFence)DV_FENCE_NONE;
    if (!n) {   /* no parts: one CPU iteration */
        /* A step whose prefill chunk was left in flight ends first, and
         * the run goes on to the next step, as a fenced GPU stage's
         * collect does. */
        if (bc->pf_flight) prefill_collect(bc);
        if (boundary(bc, 0) && step_cpu(bc, may_fence, fence)) return 1;
        finish_done(bc);
        /* The jobs finish_done ended may have been the last: with none left
         * the engine calls no further boundary, so a demote under way is
         * finished now (whole, as an idle core copies), not held with its
         * reservation until the next request. */
        if (!batch_core_busy(bc) && bc->dm.put) demote_step(bc);
        return 0;
    }
    /* KV I/O waiting on parts no step holds, which this thread steps. */
    kvio_drain_idle(bc, gi, d);
    /* A run that collects a fenced stage may go on to plan and begin the
     * next step (one device hand-off per step); any other run ends with
     * the first step it completes. */
    int resumed = gr->in_flight && may_fence;
    for (;;) {
        /* Step 1: the stage in flight (its fence signalled) is collected. */
        int completed = 0;
        if (gr->in_flight) {
            stage_collect(bc, gi);
            completed = gr->stage == p1;
        }
        /* Step 2: at the end of a step (or with none planned), the
         * boundary: the last part's device only, so the slot table and
         * sampling stay on one thread. Then plan the next step. */
        if (gr->stage == p1) {
            if (d != last_dev) return 0;
            /* Data mode: the other route's boundary may be admitting into
             * this route's slots on its thread. */
            if (bc->mu) (void)xtc_amutex_lock(bc->mu, -1);
            double t0 = g_st.on ? now_s() : 0;
            int more = boundary(bc, gi);
            double t1 = now_s();
            int go = !(completed && !resumed) && more && plan(bc, gi) > 0;
            note_kv_held(bc);
            if (g_st.on && go) {
                g_st.boundary += t1 - t0;
                g_st.plan += now_s() - t1;
            }
            if (bc->mu) (void)xtc_amutex_unlock(bc->mu);
            if (!go) return 0;
            if (bc->recurrent && bc->part_undo) part_arm_rollbacks(bc, gr);
            (void)xtc_tail_app(DV_TAIL_STEP, DV_TAIL_STEP_DETAIL(gr->rows, bc->trace_id));
            resumed = 0;
            gr->stage = gr->p0;
            gr->t_plan = now_s();
            gr->t_spec = t1;
        }
        /* Step 3: begin the next stage if it is this device's and its part
         * is free: taken by compare-and-swap (KV I/O takes parts too), and
         * the part's queued KV I/O runs first, so the step reads what a
         * disk load wrote (a failed one ends its job: Slot.kv_bad). */
        if (stage_device(bc, gi, gr->stage) != d) return 0;
        int took = -1;
        if (!atomic_compare_exchange_strong(&bc->holder[gr->stage], &took, gi) && took != gi)
            return 0;
        if (bc->kvio_on) {
            kvio_drain(bc, gr->stage);
            atomic_store(&bc->kvio_spent[gr->stage], 0);   /* the next interval may run one */
        }
        DvFence f;
        double t0 = g_st.on ? now_s() : 0;
        if (!stage_begin(bc, gi, &f)) continue;    /* failed: the boundary ends the rows */
        if (g_st.on && gr->stage == gr->p1) {      /* the last part: one step's host time */
            g_st.begin += now_s() - t0;
            step_trace_report();
        }
        ctx_flush(bc);   /* the draft's pass, while the device runs the step */
        if (f.fd < 0 && !f.fn) continue;           /* finished on this thread: collect now */
        /* Only the last part's fence goes to the engine, which holds one
         * at a time: with GPU parts in a row (ROADMAP 5.6) the other group
         * may have its last stage in flight, so an earlier part's stage is
         * waited for here, on its own device's thread. The wait has no
         * limit, so the stage is never collected while the GPU still writes
         * it: this device job stays busy, and the engine's --step-timeout
         * watchdog (oldest_device_work) covers a hung GPU, as the fence
         * waiter's limit does for the last part. */
        if (may_fence && gr->stage == p1) { *fence = f; return 1; }
        (void)dv_fence_wait_any(&f, -1);
    }
}

int batch_core_next(const BatchCore *bc, int gi, int *collect) {
    const Group *gr = &bc->grp[gi];
    int n = bc->opt.n_parts;
    *collect = 0;
    if (!n && bc->pf_flight && gi == 0) {   /* the step's prefill chunk: collected first */
        *collect = 1;
        return 0;
    }
    if (!n) return gi == 0 && batch_core_busy(bc) ? 0 : -1;
    if (gr->in_flight) {
        *collect = 1;
        return part_device(bc, gr->stage - 1);
    }
    if (gr->stage < gr->p1) return part_held(bc, gr->stage, gi) ? -1 : stage_device(bc, gi, gr->stage);
    /* At the boundary: work if the group has jobs, or if jobs wait to start
     * and may land here (pipeline: group 0 admits them and the boundary
     * gives each to a group; data mode: any route, while its slots are not
     * all taken). */
    /* Data mode: an idle route wakes to admit only when a new request
     * would go to it; else the busy route's own boundary admits, at the
     * point in its step where an all-GPU core would. */
    int admit = atomic_load(&bc->n_waiting) > 0 &&
                (bc->routes > 1 ? pick_route(bc, NULL) == gi
                                : gi == 0 && atomic_load(&bc->n_active) < bc->opt.n_slots);
    if (atomic_load(&gr->n_jobs) > 0 || gr->failed) return part_device(bc, gr->p1 - 1);
    /* Nothing to step: a run of its own for KV I/O left queued (the last
     * job's checkpoint), so it is written before the engine drains. */
    int p = kvio_idle_part(bc, gi);
    /* A job waits: the boundary admits it, unless no job decodes and every
     * slot has a checkpoint read queued (Slot.kv_reading: pick_slot passes
     * such a slot over). The boundary's run reads only the parts of its own
     * device, so with a part on another device its read would stay queued,
     * and the job waiting, for ever: that part's run goes first. This
     * ends: with no job decoding the run reads all that is queued on its
     * part, and nothing is queued again before a job starts, so each such
     * answer leaves one part fewer with I/O queued; with none left no slot
     * is held by a read and the answer is the boundary's again. */
    if (admit) {
        int stuck = p >= 0 && atomic_load(&bc->n_active) == 0;
        for (int i = 0; stuck && i < bc->opt.n_slots; i++)
            stuck = atomic_load(&bc->slots[i].kv_reading) > 0;
        if (!stuck) return part_device(bc, gr->p1 - 1);
    }
    return p >= 0 ? stage_device(bc, gi, p) : -1;
}

int batch_core_groups(const BatchCore *bc) { return bc ? bc->n_groups : 0; }

long long batch_core_started(const BatchCore *bc, int g) {
    return bc && g < bc->n_groups ? atomic_load(&bc->grp[g].started) : 0;
}

int batch_core_gpu(const BatchCore *bc) { return bc && bc->opt.n_parts > 0; }

int batch_core_drafts(const BatchCore *bc) { return bc && bc->opt.draft_cfg != NULL; }
int batch_core_drafts_mtp(const BatchCore *bc) {
    return batch_core_drafts(bc) && bc->mtp && bc->mtp != MTP_DFLASH;
}
int batch_core_drafts_dflash(const BatchCore *bc) {
    return batch_core_drafts(bc) && bc->mtp == MTP_DFLASH;
}
int batch_core_drafts_on_request(const BatchCore *bc) {
    return batch_core_drafts(bc) && bc->mtp && bc->opt.n_parts > 0 && bc->spec_ok;
}

void batch_core_add(BatchCore *bc, BatchCoreJob *job) {
    job->prepared = 0;
    job->fetched = 0;
    job->fetch = NULL;
    atomic_store(&job->group, -1);
    if (job->gp && job->gp->stats) {
        memset(job->gp->stats, 0, sizeof(*job->gp->stats));
        job->gp->stats->finish_reason = GEN_FINISH_CANCELLED;  /* until the session reports */
    }
    atomic_fetch_add(&bc->n_waiting, 1);
    uintptr_t head = atomic_load(&bc->inbox);
    do job->next = (BatchCoreJob *)head;
    while (!atomic_compare_exchange_weak(&bc->inbox, &head, (uintptr_t)job));
}

BatchCoreJob *batch_core_take_fetch(BatchCore *bc) {
    BatchCoreJob *lifo = (BatchCoreJob *)atomic_exchange(&bc->fetching, (uintptr_t)0), *fifo = NULL;
    while (lifo) {
        BatchCoreJob *nx = lifo->next;
        lifo->next = fifo;
        fifo = lifo;
        lifo = nx;
    }
    return fifo;
}

void batch_core_fetch(BatchCoreFetch *f) {
    KvFetch r = { f->key, f->tokens, f->n, f->have, f->max, NULL, f->have, -1,
                  f->dev ? kvio_fetch_pays : NULL, f->dev };
    const double t0 = now_s();
    kvstore_fetch(f->store, &r);
    if (f->dev && r.kv && r.m >= KVIO_RATE_MIN)
        rate_note(&f->dev->kvio_rd_s, (now_s() - t0) / (double)r.m);
    f->kv = r.kv;
    f->m = r.m;
    f->held = r.held;
    /* The buffer's size is known now: a miss holds nothing. */
    const uint64_t holds = r.kv ? kvstore_read_bytes(f->store, r.m) : 0;
    if (f->charge > holds) {
        kvstore_read_release(f->store, f->charge - holds);
        f->charge = holds;
    }
}

int batch_core_fetch_reserve(BatchCoreFetch *f) {
    const uint64_t bytes = kvstore_read_bytes(f->store, f->max);
    if (kvstore_read_reserve(f->store, bytes) != 0) return -1;
    f->charge = bytes;
    return 0;
}

void batch_core_fetch_free(BatchCoreFetch *f) {
    if (!f) return;
    if (f->charge) kvstore_read_release(f->store, f->charge);
    free(f->tokens);
    free(f->kv);
    free(f);
}

void batch_core_readd(BatchCore *bc, BatchCoreJob *job, BatchCoreFetch *f) {
    job->fetch = f;
    job->fetched = 1;   /* prepared already; it does not leave again */
    atomic_fetch_add(&bc->n_waiting, 1);
    uintptr_t head = atomic_load(&bc->inbox);
    do job->next = (BatchCoreJob *)head;
    while (!atomic_compare_exchange_weak(&bc->inbox, &head, (uintptr_t)job));
}

int batch_core_busy(const BatchCore *bc) {
    return bc && (atomic_load(&bc->n_waiting) > 0 || atomic_load(&bc->n_active) > 0);
}

BatchCoreJob *batch_core_take_done(BatchCore *bc) {
    if (!bc) return NULL;
    if (!bc->done_head) {   /* refill in finish order from the stack */
        BatchCoreJob *lifo = (BatchCoreJob *)atomic_exchange(&bc->done, (uintptr_t)0), *fifo = NULL;
        while (lifo) {
            BatchCoreJob *nx = lifo->next;
            lifo->next = fifo;
            fifo = lifo;
            lifo = nx;
        }
        bc->done_head = fifo;
    }
    BatchCoreJob *j = bc->done_head;
    if (!j) return NULL;
    bc->done_head = j->next;
    j->next = NULL;
    return j;
}

/* Forgets slot sl's cached prefix; paged, its blocks go back to the pool
 * too (an idle slot's blocks are only that prefix). */
static void slot_forget(BatchCore *bc, Slot *sl) {
    if (bc->paged) slot_release_kv(bc, sl);
    else prefix_cache_reset(sl->pc);
}

int batch_core_kv_events_enable(BatchCore *bc, int cap) {
    if (!bc || !bc->paged) return -1;
    return kv_pool_events_enable(&bc->pool, cap);
}

int batch_core_take_kv_events(BatchCore *bc, KvPoolEventFn fn, void *ud, long long *lost) {
    if (!bc || !bc->paged || !bc->pool.events) return 0;
    if (lost) *lost = bc->pool.events_lost;
    return kv_pool_take_events(&bc->pool, fn, ud);
}

int batch_core_kv_blocks_each(const BatchCore *bc, KvPoolBlockFn fn, void *ud) {
    if (!bc || !bc->paged) return -1;
    return kv_pool_each_block(&bc->pool, fn, ud);
}

int batch_core_slot_kv(BatchCore *bc, int i, RunState **s, PrefixCache **pc) {
    if (!bc || bc->paged || bc->opt.n_parts || i < 0 || i >= bc->opt.n_slots) return -1;
    *s = bc->slots[i].s;
    *pc = bc->slots[i].pc;
    return 0;
}


static void each_cached_chain(void *ud, const int *table, int n, const int *tokens, KvKey key) {
    EachCached *ec = (EachCached *)ud;
    RunState s;
    memset(&s, 0, sizeof(s));
    kv_pool_attach(&ec->bc->pool, &s, table);
    s.max_seq_len = n * ec->bc->pool.block_size;
    ec->fn(ec->ud, &s, tokens, s.max_seq_len, key);
}

int batch_core_each_cached(BatchCore *bc, BatchCoreKvFn fn, void *ud) {
    if (!bc || !bc->paged || !fn) return -1;
    demote_cancel(bc);   /* the walk puts that sequence whole */
    EachCached ec = { bc, fn, ud };
    return kv_pool_each_chain(&bc->pool, each_cached_chain, &ec);
}

/* A demote under way stops: its buffer and bytes go back uncounted. */
static void demote_cancel(BatchCore *bc) {
    if (!bc->dm.put) return;
    kvstore_put_abort(bc->dm.store, bc->dm.put);
    bc->dm.put = NULL;
}

static int demote_copy(BatchCore *bc, int to);
static int demote_rescue(BatchCore *bc, int b);

/* The pool's eviction callback, called while the evicted sequence's
 * blocks still hold its rows: the demote under way finishes here when
 * the sequence is its own (demote_rescue). Any other sequence evicted
 * before a demote wrote it leaves the cache with no copy of its own on
 * disk; counted in the store's demote_missed when it was long enough to
 * be one. Not in put_drops, which counts checkpoints the store failed to
 * write: the store may well hold this sequence's prompt already (review
 * w8-batch2-6 F4). */
static void demote_evicted(void *ud, const int *table, int n, const int *tokens, KvKey key) {
    (void)tokens; (void)key;
    BatchCore *bc = (BatchCore *)ud;
    if (demote_rescue(bc, table[n - 1])) return;
    if (n * bc->pool.block_size >= bc->dm.store->min_tokens)
        atomic_fetch_add(&bc->dm.store->demote_missed, 1);
}

/* A demote's piece aims at this many seconds of the device thread while
 * jobs run: the other streams' next token waits that long for it. */
#define DEMOTE_PIECE_S 0.020
/* Positions of the first piece, before the copy rate is measured. */
#define DEMOTE_FIRST_PIECE 64
/* The most a whole copy may take in one boundary when pieces would come
 * too late (row 3-76): the 50 ms of the other streams' gap past which
 * 3-62's ruling asked for pieces at all. */
#define DEMOTE_PIECE_MAX_S 0.050

/* The blocks the pool handed out since the last boundary: dm.rate, their
 * moving mean, and dm.burst, the most one step took of late (decaying a
 * sixteenth a step, so one admission is remembered across the decode
 * steps between admissions). */
static void demote_track(BatchCore *bc) {
    const int step = (int)(bc->pool.allocs - bc->dm.allocs);
    bc->dm.allocs = bc->pool.allocs;
    bc->dm.rate = 0.8 * bc->dm.rate + 0.2 * (double)step;
    bc->dm.burst = bc->dm.burst * 15 / 16;
    if (step > bc->dm.burst) bc->dm.burst = step;
}

/* Device thread, at a boundary: the next piece of the demote under way,
 * or a new one when the chain the cache evicts next is near. Near: no
 * more blocks ahead of it than the steps the copy takes (and two more) can
 * allocate, each step at most a full pass of rows plus a block a slot; a
 * chain further back may never be evicted, so it is not written yet. A
 * near chain whose pieces would not end before the allocator reaches it
 * is copied whole at once when that is quick enough. With no job running
 * the copy is whole. A chain under way that was taken again (its last block
 * held) is abandoned; one the allocator reaches mid-copy is finished then
 * when the rest is quick (demote_rescue), else lost (and demote_missed
 * counted it). */
static void demote_step(BatchCore *bc) {
    if (!bc->dm.store) return;
    atomic_store(&bc->dm.wasted, bc->pool.demote_wasted);
    demote_track(bc);
    const int bs = bc->pool.block_size;
    if (bc->dm.put) {
        if (!kv_pool_chain_live(&bc->pool, bc->dm.table, bc->dm.gen, bc->dm.n)) {
            demote_cancel(bc);
            atomic_fetch_add(&bc->dm.lost, 1);
        } else if (bc->pool.ref[bc->dm.table[bc->dm.n - 1]] > 0) {
            demote_cancel(bc);
            atomic_fetch_add(&bc->dm.abandoned, 1);
        }
    }
    const double want = bc->dm.pos_s > 0 ? DEMOTE_PIECE_S / bc->dm.pos_s : DEMOTE_FIRST_PIECE;
    const int piece = want < bs ? bs : want > 1e6 ? 1000000 : (int)want;
    if (!bc->dm.put) {
        int dist = 0;
        const int n = kv_pool_demote_next(&bc->pool, bc->dm.table, bc->dm.tokens, &bc->dm.key,
                                          &dist);
        if (n <= 0) return;
        const int steps = (n * bs + piece - 1) / piece;
        const int growth = bc->opt.max_batch_rows / bs + bc->opt.n_slots + 1;
        if (dist > growth * (steps + 2)) return;
        /* In pieces the copy's later boundaries must absorb one step that
         * admits a prompt (dm.burst) and decode growth (dm.rate) for the
         * rest, else the allocator wins it mid-copy (lost: 26 of 44 copies
         * at 16 clients and 48 returning conversations, each begun 16-28
         * blocks from eviction and taken by one 28-34-block admission; row
         * 3-76's probes). Such a copy is made whole now when that takes at
         * most DEMOTE_PIECE_MAX_S, else it goes in pieces as before: one
         * not begun was measured worse (c7i, 1.7B: ret16 demotes 19 to 4).
         * Whole copies: 26 written against 19, write drops 5 to 1.5, the
         * worst gap at 4 clients 305 to 329 ms. Before any copy was timed
         * (pos_s 0) it starts in pieces, which time it. */
        int whole = atomic_load(&bc->n_active) == 0;
        if (!whole && bc->dm.pos_s > 0 &&
            dist <= bc->dm.burst + (int)(bc->dm.rate * (steps - 1)))
            whole = bc->dm.pos_s * n * bs <= DEMOTE_PIECE_MAX_S;
        /* Onto a disk with room to spare: a demote is a guess that the
         * chain returns, a request's own checkpoint is not, and both share
         * the disk and inflight_cap. Measured on 3-68 (c7i, 1.7B, c4): with
         * the demotes unchecked a third of the requests' checkpoints were
         * dropped to make room, and TTFT p50 rose 49 ms. Waiting for an
         * idle disk instead starved them under a steady stream of request
         * checkpoints (0 demotes at c16, review w8-batch2-6 F5): a demote
         * may begin while what waits and its own bytes fit in a share of
         * the cap, or onto an idle disk as before. */
        const long long waiting = atomic_load(&bc->dm.store->inflight);
        const uint64_t need = (uint64_t)n * (uint64_t)bs *
                              kv_disk_bytes_per_pos(&bc->dm.store->model);
        if (waiting > 0 &&
            (uint64_t)waiting + need > bc->dm.store->inflight_cap / KVSTORE_DEMOTE_SHARE) {
            const int leaf = bc->dm.table[n - 1];
            if (leaf != bc->dm.refused_leaf || bc->pool.gen[leaf] != bc->dm.refused_gen) {
                bc->dm.refused_leaf = leaf;   /* counted once a chain, not once a boundary */
                bc->dm.refused_gen = bc->pool.gen[leaf];
                atomic_fetch_add(&bc->dm.refused, 1);
            }
            return;
        }
        (void)kvstore_put_begin(bc->dm.store, bc->dm.key, bc->dm.tokens, n * bs, KV_DISK_EVICT,
                                &bc->dm.put);
        if (!bc->dm.put) {   /* too short, or no room (put_drops counted it) */
            kv_pool_set_demoted(&bc->pool, bc->dm.table, n, 0);
            return;
        }
        for (int i = 0; i < n; i++) bc->dm.gen[i] = bc->pool.gen[bc->dm.table[i]];
        bc->dm.n = n;
        bc->dm.at = 0;
        bc->dm.whole = whole;
    }
    const int total = bc->dm.n * bs;
    demote_copy(bc, bc->dm.whole || atomic_load(&bc->n_active) == 0 || total - bc->dm.at <= piece
                        ? total : bc->dm.at + piece);
}

/* Copies the demote under way's positions [dm.at, to), timed into
 * dm.pos_s; at its end hands the copy to the store and marks the chain.
 * Returns 1 when the copy ended written. */
static int demote_copy(BatchCore *bc, int to) {
    const int total = bc->dm.n * bc->pool.block_size;
    RunState s;
    memset(&s, 0, sizeof(s));
    kv_pool_attach(&bc->pool, &s, bc->dm.table);
    s.max_seq_len = total;
    const double t0 = now_s();
    kvstore_put_gather(bc->dm.store, bc->dm.put, &s, bc->dm.at, to);
    const double per = (now_s() - t0) / (double)(to - bc->dm.at);
    if (!bc->dm.pos_s_held) bc->dm.pos_s = bc->dm.pos_s > 0 ? 0.7 * bc->dm.pos_s + 0.3 * per : per;
    bc->dm.at = to;
    if (to < total) return 0;
    KvDiskCkpt *put = bc->dm.put;
    bc->dm.put = NULL;
    const int put_ok = kvstore_put_end(bc->dm.store, put, bc->dm.key) == 0;
    if (put_ok) atomic_fetch_add(&bc->dm.done, 1);
    kv_pool_set_demoted(&bc->pool, bc->dm.table, bc->dm.n, put_ok);
    return put_ok;
}

/* From the pool's eviction callback, block b about to be handed out
 * again with its rows intact: when b is in the chain the demote under way
 * copies, the rest of the copy is made now if that takes at most
 * DEMOTE_PIECE_MAX_S, and the chain is written instead of lost. Measured
 * on master 9d3a6802 (c7i, SmolLM2-1.7B, returning conversations): every
 * copy lost at 4 clients (5 a run) and 6 of 7 at 16 were taken by one
 * admission loading a conversation back from disk (22-33 blocks in one
 * slot_load_disk), 1-3 boundaries after the copy began; no margin at its
 * start foresees those. Returns 1 when the chain was written here. */
static int demote_rescue(BatchCore *bc, int b) {
    if (!bc->dm.put) return 0;
    int i = 0;
    while (i < bc->dm.n && bc->dm.table[i] != b) i++;
    if (i == bc->dm.n || !kv_pool_chain_live(&bc->pool, bc->dm.table, bc->dm.gen, bc->dm.n))
        return 0;
    const int total = bc->dm.n * bc->pool.block_size;
    if (bc->dm.pos_s * (total - bc->dm.at) > DEMOTE_PIECE_MAX_S) return 0;
    return demote_copy(bc, total);
}

int batch_core_demote_to(BatchCore *bc, KvStore *store) {
    /* The store's checkpoints hold F32 K and V rows (kv_disk_gather). */
    if (!bc || !bc->paged || !store || bc->pool.kv_type != KV_TYPE_F32 || bc->pool.k_only ||
        !bc->pool.k)
        return -1;
    const size_t nb = (size_t)bc->pool.n_blocks;
    bc->dm.table = (int *)malloc(nb * sizeof(int));
    bc->dm.gen = (int *)malloc(nb * sizeof(int));
    bc->dm.tokens = (int *)malloc(nb * (size_t)bc->pool.block_size * sizeof(int));
    if (!bc->dm.table || !bc->dm.gen || !bc->dm.tokens ||
        kv_pool_on_evict(&bc->pool, demote_evicted, bc) != 0) {
        free(bc->dm.table); free(bc->dm.gen); free(bc->dm.tokens);
        bc->dm.table = bc->dm.gen = bc->dm.tokens = NULL;
        return -1;
    }
    bc->dm.store = store;
    bc->dm.refused_leaf = -1;
    return 0;
}

void batch_core_demotes(const BatchCore *bc, BatchCoreDemotes *out) {
    memset(out, 0, sizeof(*out));
    if (!bc) return;
    out->done = atomic_load(&bc->dm.done);
    out->abandoned = atomic_load(&bc->dm.abandoned);
    out->wasted = atomic_load(&bc->dm.wasted);
    out->refused = atomic_load(&bc->dm.refused);
    out->lost = atomic_load(&bc->dm.lost);
}

void batch_core_demote_set_rate(BatchCore *bc, double pos_s) {
    if (!bc) return;
    bc->dm.pos_s = pos_s;
    bc->dm.pos_s_held = 1;
}

void batch_core_reset_caches(BatchCore *bc) {
    for (int i = 0; bc && i < bc->opt.n_slots; i++) slot_forget(bc, &bc->slots[i]);
    if (bc && bc->paged) demote_cancel(bc);
    if (bc && bc->paged) kv_pool_forget_all(&bc->pool);
}

int batch_core_device_lost(const BatchCore *bc) {
    return bc && atomic_load(&bc->device_lost);
}

void batch_core_reset(BatchCore *bc) {
    if (!bc) return;
    /* A prefill chunk whose wait the caller saw return but never
     * collected: the device is done with it, so its end only releases
     * the part (its K and V land in a slot about to be emptied). */
    if (bc->pf_flight) (void)bc->opt.prefill_ops->prefill_end(bc->opt.prefill_part);
    bc->pf_flight = bc->pf_probe = 0;
    /* Pending jobs were never prepared, except those back from their
     * checkpoint reads (and those still out: the engine's, but their
     * sessions are the core's); the staged one and the active ones hold
     * sessions. A session ended here would snapshot into the prompt
     * store, so drop the store link first: the caches are being discarded. */
    BatchCoreJob *lists[3] = { (BatchCoreJob *)atomic_exchange(&bc->inbox, (uintptr_t)0),
                               bc->pend_head, batch_core_take_fetch(bc) };
    for (int l = 0; l < 3; l++) {
        for (BatchCoreJob *j = lists[l]; j; j = j->next) {
            j->g.pstore = NULL;
            j->g.kvs = NULL;
            end_unstarted(j);
        }
    }
    if (bc->staged) {
        bc->staged->g.pstore = NULL;
        bc->staged->g.kvs = NULL;
        end_unstarted(bc->staged);
        bc->staged = NULL;
    }
    for (BatchCoreJob *j = bc->pre_head; j; j = j->next) {   /* preempted: sessions open */
        j->g.pstore = NULL;
        j->g.kvs = NULL;
        gen_session_end(&j->g);
    }
    bc->pre_head = bc->pre_tail = NULL;
    for (int i = 0; i < bc->opt.n_slots; i++) {
        Slot *sl = &bc->slots[i];
        if (sl->job) {
            sl->job->g.pstore = NULL;
            sl->job->g.kvs = NULL;
            gen_session_end(&sl->job->g);
            sl->job = NULL;
            sl->s->active_lora = NULL;   /* the job's adapter reference ends with it */
        }
        slot_forget(bc, sl);
        sl->s->current_pos = 0;
    }
    if (bc->paged) demote_cancel(bc);
    if (bc->paged) kv_pool_forget_all(&bc->pool);
    atomic_store(&bc->inbox, (uintptr_t)0);
    atomic_store(&bc->done, (uintptr_t)0);
    bc->pend_head = bc->pend_tail = NULL;
    bc->done_head = NULL;
    atomic_store(&bc->n_active, 0);
    atomic_store(&bc->n_waiting, 0);
    /* A stage whose fence the caller saw signal but never collected: its
     * rows belonged to the sessions just ended. The device is done with it
     * (the caller waited), so only the bookkeeping goes. */
    for (int g = 0; g < bc->n_groups; g++) {
        Group *gr = &bc->grp[g];
        if (gr->in_flight) (void)bc->opt.ops[gr->stage - 1]->end(bc->opt.part[gr->stage - 1]);
        gr->in_flight = 0;
        gr->stage = gr->p1;
        atomic_store(&gr->n_jobs, 0);
        gr->n_order = gr->rows = 0;
    }
    /* Every part is free again: a holder left from that stage would make
     * the other group wait for the part forever. Queued KV I/O was for
     * the slots just emptied: dropped (a checkpoint not written). */
    for (int p = 0; p < API_MAX_PARTS_CORE; p++) {
        atomic_store(&bc->holder[p], -1);
        atomic_store(&bc->kvio_spent[p], 0);
        for (KvIo *io; bc->kvio_on && (io = kvio_pop(bc, p)) != NULL; ) kvio_finish(bc, io, 1);
    }
    for (int i = 0; i < bc->opt.n_slots; i++) atomic_store(&bc->slots[i].kv_bad, 0);
    /* The draft's context rows not yet run: every slot's draft starts over. */
    for (int i = 0; bc->ctx_n && i < bc->opt.n_slots; i++) {
        bc->slots[i].mtp_n = -1;
        prefix_cache_truncate(&bc->slots[i].dpc, 0);
    }
    bc->ctx_n = 0;
}

/* ── Lifetime ─────────────────────────────────────────────────────────── */

static void free_all(BatchCore *bc) {
    /* KV I/O still queued is dropped first: kvio_finish marks its slot. */
    for (int p = 0; p < API_MAX_PARTS_CORE; p++)
        for (KvIo *io; bc->kvio_on && (io = kvio_pop(bc, p)) != NULL; ) kvio_finish(bc, io, 1);
    if (bc->slots) {
        for (int i = 0; i < bc->opt.n_slots; i++) {
            Slot *sl = &bc->slots[i];
            if (!sl->owned) continue;
            if (sl->s) { run_state_free_model(sl->s, bc->cfg, bc->mc); free(sl->s); }
            prefix_cache_free(&sl->own_pc);
            free(sl->table);
            free(sl->bhash);
            free(sl->tail_tok);
            free(sl->table_swa);
        }
        for (int i = 0; i < bc->opt.n_slots; i++) {
            Slot *sl = &bc->slots[i];
            if (sl->ds) { run_state_free_model(sl->ds, bc->opt.draft_cfg, bc->opt.draft_mc); free(sl->ds); }
            prefix_cache_free(&sl->dpc);
            free(sl->dprop);
            free(sl->mtp_h);
        }
        free(bc->slots);
    }
    demote_cancel(bc);
    free(bc->dm.table);
    free(bc->dm.gen);
    free(bc->dm.tokens);
    kv_pool_free(&bc->pool);
    kv_pool_free(&bc->pool_swa);
    spec_batch_scratch_free(&bc->sb);
    spec_batch_scratch_free(&bc->dsb);
    free(bc->d_tok); free(bc->d_pos); free(bc->d_slot); free(bc->d_who); free(bc->d_state);
    free(bc->d_part);
    free(bc->d_want); free(bc->d_logits);
    free(bc->mtp_res); free(bc->mtp_hin); free(bc->mtp_hout); free(bc->mtp_all);
    free(bc->mtp_logits);
    free(bc->df_taps); free(bc->df_logits); free(bc->df_drafts); free(bc->df_anchor);
    spec_batch_scratch_free(&bc->df_dsb);
    free(bc->pf_logits); free(bc->pf_tok); free(bc->pf_pos);
    for (int g = 0; g < BATCH_CORE_MAX_GROUPS; g++) {
        Group *gr = &bc->grp[g];
        free(gr->row_tok); free(gr->row_pos); free(gr->row_state); free(gr->row_slot);
        free(gr->row_table);
        free(gr->row_table_swa);
        free(gr->part_slot); free(gr->row_want); free(gr->row_spec); free(gr->order); free(gr->count); free(gr->x);
        free(gr->row_pool); free(gr->pool_x); free(gr->row_mask); free(gr->row_extras);
        free(gr->row0); free(gr->out0);
    }
    if (bc->mu) xtc_amutex_destroy(bc->mu);
    if (bc->kvio_mu) xtc_amutex_destroy(bc->kvio_mu);
    free(bc->logits);
    free(bc);
}

/* Paged: the pool, sized for the KV budget (at least one whole context, so
 * a lone request always fits, and at most every slot's whole context). */
static TernaryError pool_create(BatchCore *bc, int max_seq) {
    int bs = bc->opt.kv_block_size;
    long long per_ctx = (max_seq + bs - 1) / bs, all = (long long)bc->opt.n_slots * per_ctx;
    long long n_blocks = (bc->opt.kv_budget_tokens + bs - 1) / bs;
    /* With parts, the blocks every part holds: the KV is theirs, and the
     * pool only hands out the ids. */
    for (int p = 0; p < bc->opt.n_parts; p++) {
        const int have = bc->opt.ops[p]->kv_blocks(bc->opt.part[p]);
        if (p == 0 || have < n_blocks) n_blocks = have;
    }
    if (bc->opt.n_parts && n_blocks < per_ctx) return TN_ERR_INVALID_CONFIG;
    if (n_blocks <= 0 || n_blocks > all) n_blocks = all;
    if (n_blocks < per_ctx) n_blocks = per_ctx;
    if (n_blocks > INT_MAX) return TN_ERR_OOM;
    /* Qwen3's QK-norm attention reads F32 rows of its own head width. */
    int wide = bc->mc && bc->mc->has_qk_norm;
    KvPoolSpec ps = { wide ? bc->mc->attn_head_dim : 0, (int)n_blocks, bs,
                      wide || bc->opt.n_parts ? KV_TYPE_F32 : kv_strategy_kv_type(),
                      bc->opt.n_parts ? NULL : kv_strategy_offload_dir(), bc->opt.n_parts > 0 };
    KvPoolShape shape = { 0, 0, 0, 0 };
    kv_pool_shape_for(bc->cfg, bc->mc, &ps, &shape);
    return kv_pool_create_shaped(&bc->pool, bc->cfg, &ps, &shape);
}

/* Sliding blocks (bc->swa): pool_swa, the ids of the fewest sliding blocks
 * any part holds, storage-free. It must hold one more than a sequence keeps
 * after a step (swa_keep), so that a request alone always finds its next
 * block, as pool_create's one context. */
static TernaryError pool_swa_create(BatchCore *bc, int max_seq) {
    const int bs = bc->pool.block_size, per_ctx = (max_seq + bs - 1) / bs;
    int n_blocks = 0;
    for (int p = 0; p < bc->opt.n_parts; p++) {
        const int have = bc->opt.ops[p]->kv_blocks_swa(bc->opt.part[p]);
        if (p == 0 || have < n_blocks) n_blocks = have;
    }
    bc->swa_keep = batch_core_swa_keep(bc->cfg->swa_window, max_seq);
    const int least = bc->swa_keep < per_ctx ? bc->swa_keep + 1 : per_ctx;
    if (n_blocks < least) return TN_ERR_INVALID_CONFIG;
    KvPoolSpec ps = { 0, n_blocks, bs, KV_TYPE_F32, NULL, 1 };
    return kv_pool_create(&bc->pool_swa, bc->cfg, &ps);
}

/* Paged: slot sl's RunState without KV of its own, reading the pool
 * through the slot's block table. Frees nothing on failure (free_all). */
static TernaryError slot_attach(BatchCore *bc, Slot *sl, int max_seq) {
    int bs = bc->pool.block_size;
    size_t n = (size_t)((max_seq + bs - 1) / bs);
    sl->table = (int *)calloc(n, sizeof(int));
    sl->bhash = (uint64_t *)calloc(n, sizeof(uint64_t));
    sl->tail_tok = (int *)calloc((size_t)bs, sizeof(int));
    sl->cow_src = sl->tail_blk = -1;
    if (bc->swa) sl->table_swa = (int *)calloc(n, sizeof(int));
    if (!sl->table || !sl->bhash || !sl->tail_tok || (bc->swa && !sl->table_swa))
        return TN_ERR_OOM;
    TernaryError e = run_state_alloc_ex(sl->s, bc->cfg, max_seq, true);
    if (e == TN_OK) e = qwen3moe_run_state_alloc_ex(sl->s, bc->cfg, bc->mc, max_seq, 0);
    if (e == TN_OK) e = mla_run_state_alloc_ex(sl->s, bc->cfg, bc->mc, max_seq, 0);
    if (e == TN_OK) e = q35_run_state_alloc_ex(sl->s, bc->cfg, bc->mc, max_seq, 0);
    if (e != TN_OK) return e;
    kv_pool_attach(&bc->pool, sl->s, sl->table);
    return TN_OK;
}

/* Nemotron-H: state s's sequence state, when it has none (one row's
 * scratch: a step of several rows runs on the rows path's own). Freed with
 * the RunState (run_state_free). */
static TernaryError slot_nemo(BatchCore *bc, RunState *s) {
    if (!bc->w->nemo || s->nemo) return TN_OK;
    return nemotron_h_state_alloc(&s->nemo, bc->w->nemo, bc->cfg, s->max_seq_len, 1);
}

/* Group gi's row arrays (rows per step, n slots) and hidden-state buffer. */
static int group_alloc(BatchCore *bc, int gi, int rows, int n) {
    Group *gr = &bc->grp[gi];
    gr->row_tok = (int *)malloc((size_t)rows * sizeof(int));
    gr->row_pos = (int *)malloc((size_t)rows * sizeof(int));
    gr->row_state = (RunState **)malloc((size_t)rows * sizeof(RunState *));
    gr->row_slot = (int *)malloc((size_t)rows * sizeof(int));
    gr->part_slot = (int *)malloc((size_t)rows * sizeof(int));
    gr->row_table = (const int **)malloc((size_t)rows * sizeof(const int *));
    gr->row_table_swa = (const int **)malloc((size_t)rows * sizeof(const int *));
    gr->row_want = (unsigned char *)malloc((size_t)rows);
    gr->row_mask = (DvMask *)calloc((size_t)rows, sizeof(DvMask));
    gr->row_extras = (DvRowExtras *)calloc((size_t)rows, sizeof(DvRowExtras));
    gr->row_pool = (unsigned char *)calloc((size_t)rows, 1);
    gr->pool_x = (float *)malloc((size_t)rows * (size_t)bc->cfg->dim * sizeof(float));
    gr->row_spec = (unsigned char *)calloc((size_t)rows, 1);
    gr->order = (int *)malloc((size_t)n * sizeof(int));
    gr->count = (int *)malloc((size_t)n * sizeof(int));
    gr->row0 = (int *)malloc((size_t)n * sizeof(int));
    gr->out0 = (int *)malloc((size_t)n * sizeof(int));
    if (gr->p1 - gr->p0 > 1)
        gr->x = (float *)malloc((size_t)rows * (size_t)bc->cfg->dim * sizeof(float));
    gr->stage = gr->p1;
    scale_set(&gr->scale, 1.0);
    spec_policy_init(&gr->spec);
    return gr->row_tok && gr->row_pos && gr->row_state && gr->row_slot && gr->part_slot &&
           gr->row_table && gr->row_table_swa &&
           gr->row_want && gr->row_mask && gr->row_extras && gr->row_pool && gr->pool_x &&
           gr->row_spec &&
           gr->order && gr->count && gr->row0 && gr->out0 &&
           (gr->p1 - gr->p0 <= 1 || gr->x);
}

/* A DFlash draft (MTP_DFLASH): its weights bound to the model's embedding
 * and head, the step's taps, the block pass's rows and buffers, and each
 * slot's draft state (its KV of context rows) and proposals. Frees nothing
 * on failure (free_all). */
static TernaryError df_alloc(BatchCore *bc, int max_seq) {
    const Config *dc = bc->opt.draft_cfg;
    const char *why = dflash_check(dc, bc->opt.draft_w, bc->cfg);
    if (why || dc->dim != bc->cfg->dim) {
        DLOG_ERROR("[parallel] the DFlash draft cannot draft for this model: {}",
                   why ? why : "its width is not the model's");
        return TN_ERR_UNSUPPORTED;
    }
    dflash_bind(&bc->df_w, bc->opt.draft_w, bc->w);
    const struct DflashWeights *d = bc->df_w.dflash;
    const int n = bc->opt.n_slots, rows = bc->opt.max_batch_rows, bs = d->block_size;
    const int here = !bc->opt.draft_on_part;   /* the CPU runs the draft */
    const size_t vocab = (size_t)dc->vocab_size;
    if (here) {
        bc->df_taps = (float *)malloc((size_t)rows * (size_t)d->n_taps * (size_t)dc->dim *
                                      sizeof(float));
        bc->df_logits = (float *)malloc((size_t)n * (size_t)(bs - 1) * vocab * sizeof(float));
    }
    bc->df_drafts = (int *)malloc((size_t)n * (size_t)(bs - 1) * sizeof(int));
    bc->df_anchor = (int *)malloc((size_t)n * 3 * sizeof(int));
    bc->d_pos = (int *)malloc((size_t)rows * sizeof(int));
    bc->d_slot = (int *)malloc((size_t)rows * sizeof(int));
    bc->d_part = (int *)malloc((size_t)rows * sizeof(int));
    bc->d_state = (RunState **)calloc((size_t)(rows > n ? rows : n), sizeof(RunState *));
    if ((here && (!bc->df_taps || !bc->df_logits)) || !bc->df_drafts || !bc->df_anchor ||
        !bc->d_pos || !bc->d_slot || !bc->d_part || !bc->d_state ||
        (here && (spec_batch_scratch_alloc(&bc->dsb, dc, rows) != TN_OK ||
                  spec_batch_scratch_alloc(&bc->df_dsb, dc, n * bs) != TN_OK)))
        return TN_ERR_OOM;
    bc->df_pos0 = bc->df_anchor + n;
    bc->df_want = bc->df_pos0 + n;
    /* A draft on the part keeps its KV there, for the part's positions. */
    if (here && max_seq > dc->seq_len) max_seq = dc->seq_len;
    bc->df_seq = max_seq;
    for (int i = 0; i < n; i++) {
        Slot *sl = &bc->slots[i];
        sl->dprop = (int *)malloc((size_t)bs * sizeof(int));
        sl->mtp_n = -1;
        if (!sl->dprop) return TN_ERR_OOM;
        if (!here) {
            if (prefix_cache_init(&sl->dpc, bc->df_seq) != 0) return TN_ERR_OOM;
            continue;
        }
        sl->ds = (RunState *)calloc(1, sizeof(RunState));
        if (!sl->ds) return TN_ERR_OOM;
        if (run_state_alloc_model(sl->ds, dc, bc->opt.draft_mc, max_seq) != TN_OK) {
            free(sl->ds);
            sl->ds = NULL;
            return TN_ERR_OOM;
        }
        sw_init(&sl->ds->sw, sl->ds->max_seq_len, 0);
        if (prefix_cache_init(&sl->dpc, sl->ds->max_seq_len) != 0) return TN_ERR_OOM;
    }
    return TN_OK;
}

/* Draft model: each slot's draft state and proposal buffer, and the
 * passes' rows, scratch and logits. Frees nothing on failure (free_all). */
static TernaryError draft_alloc(BatchCore *bc, int max_seq) {
    const Config *dc = bc->opt.draft_cfg;
    int n = bc->opt.n_slots, rows = bc->opt.max_batch_rows, k = bc->opt.spec_tokens > 0 ? bc->opt.spec_tokens : 1;
    if (dc->vocab_size != bc->cfg->vocab_size ||
        !transformer_spec_rollback(bc->opt.draft_mc) ||
        !transformer_forward_multi_supported(bc->opt.draft_w, bc->opt.draft_mc))
        return TN_ERR_UNSUPPORTED;
    /* An MTP layer drafts for its own trunk only: the same width, and for
     * Qwen4 the same streams. */
    const Qwen4Weights *mq = bc->opt.draft_w->q4;
    bc->mtp = mq && mq->mtp_eh ? MTP_QWEN4 : bc->opt.draft_w->nextn ? MTP_NEXTN
            : bc->opt.draft_w->dflash ? MTP_DFLASH : MTP_NONE;
    if (bc->mtp == MTP_DFLASH) return df_alloc(bc, max_seq);
    if (bc->mtp && (bc->cfg->dim != dc->dim ||
                    (bc->mtp == MTP_QWEN4 && (!bc->w->q4 || bc->w->q4->hc != mq->hc))))
        return TN_ERR_UNSUPPORTED;
    if (bc->mtp) {
        bc->mtp_wide = (bc->mtp == MTP_QWEN4 ? mq->hc : 1) * dc->dim;
        const size_t wide = (size_t)bc->mtp_wide;
        bc->mtp_res = (float *)malloc((size_t)rows * wide * sizeof(float));
        bc->mtp_hin = (float *)malloc((size_t)rows * wide * sizeof(float));
        bc->mtp_hout = (float *)malloc((size_t)rows * wide * sizeof(float));
        bc->mtp_all = (unsigned char *)malloc((size_t)rows);
        bc->mtp_logits = (float *)malloc((size_t)rows * (size_t)dc->vocab_size * sizeof(float));
        if (!bc->mtp_res || !bc->mtp_hin || !bc->mtp_hout || !bc->mtp_all || !bc->mtp_logits)
            return TN_ERR_OOM;
    }
    bc->d_tok = (int *)malloc((size_t)rows * sizeof(int));
    bc->d_pos = (int *)malloc((size_t)rows * sizeof(int));
    bc->d_slot = (int *)malloc((size_t)rows * sizeof(int));
    bc->d_who = (int *)malloc((size_t)n * sizeof(int));
    bc->d_state = (RunState **)malloc((size_t)rows * sizeof(RunState *));
    bc->d_want = (unsigned char *)malloc((size_t)rows);
    bc->d_logits = (float *)malloc((size_t)n * (size_t)dc->vocab_size * sizeof(float));
    if (!bc->d_tok || !bc->d_pos || !bc->d_slot || !bc->d_who || !bc->d_state || !bc->d_want ||
        !bc->d_logits || spec_batch_scratch_alloc(&bc->dsb, dc, rows) != TN_OK)
        return TN_ERR_OOM;
    if (max_seq > dc->seq_len) max_seq = dc->seq_len;
    for (int i = 0; i < n; i++) {
        Slot *sl = &bc->slots[i];
        sl->dprop = (int *)malloc((size_t)k * sizeof(int));
        sl->ds = (RunState *)calloc(1, sizeof(RunState));
        if (!sl->dprop || !sl->ds) return TN_ERR_OOM;
        if (run_state_alloc_model(sl->ds, dc, bc->opt.draft_mc, max_seq) != TN_OK) {
            free(sl->ds);
            sl->ds = NULL;
            return TN_ERR_OOM;
        }
        sw_init(&sl->ds->sw, sl->ds->max_seq_len, 0);
        if (prefix_cache_init(&sl->dpc, sl->ds->max_seq_len) != 0) return TN_ERR_OOM;
        if (bc->mtp) {
            sl->mtp_h = (float *)calloc((size_t)bc->mtp_wide, sizeof(float));
            if (!sl->mtp_h) return TN_ERR_OOM;
            sl->mtp_n = -1;
        }
        /* A recurrent draft undoes the proposals the verifier rejects (the
         * MTP block's one attention layer writes its KV over instead). */
        if (!bc->mtp && moe_is_recurrent(bc->opt.draft_mc) &&
            rollback_reserve(sl->ds, dc, bc->opt.draft_w, bc->opt.draft_mc,
                             spec_depth_max(bc)) != TN_OK)
            return TN_ERR_OOM;
    }
    return TN_OK;
}

BatchCore *batch_core_create(const Config *cfg, const TransformerWeights *w,
                             RunState *slot0, PrefixCache *slot0_cache,
                             PromptStore *pstore, const MoEConfig *mc,
                             Tokenizer *tok, ThreadPool *tp, const BatchCoreOptions *opt) {
    if (!cfg || !w || !slot0 || !slot0_cache || !tok || !opt || opt->n_slots < 1 ||
        opt->max_batch_rows < (opt->routes > 1 ? opt->n_slots / opt->routes : opt->n_slots) ||
        !batch_core_supported(w, mc) ||
        opt->n_parts < 0 || opt->n_parts > API_MAX_PARTS_CORE || (opt->n_parts > 0 && (!opt->ops || !opt->part)) ||
        opt->groups < 0 || opt->groups > BATCH_CORE_MAX_GROUPS ||
        (opt->groups > 1 && opt->groups > opt->n_parts) ||
        opt->routes < 0 || opt->routes > 2 ||   /* data mode's admission weighs two routes */
        (opt->routes > 1 && (!opt->route_part || !opt->route_slot || !opt->route_t1 || !opt->route_tn)))
        return NULL;
    BatchCore *bc = (BatchCore *)calloc(1, sizeof(*bc));
    (void)xtc_tail_app_name(DV_TAIL_STEP, "step");
    if (!bc) return NULL;
    bc->trace_id = (atomic_fetch_add(&g_trace_ids, 1) + 1) & 0xffffu;
    const char *trace = getenv("DAVROS_ROUTE_TRACE");
    g_route_trace = trace && trace[0] == '1';
    bc->cfg = cfg; bc->w = w; bc->mc = mc; bc->tok = tok; bc->tp = tp; bc->pstore = pstore;
    bc->opt = *opt;
    bc->routes = opt->routes > 1 ? opt->routes : 1;
    bc->n_groups = bc->routes > 1 ? bc->routes : opt->groups > 1 ? opt->groups : 1;
    /* Greedy rows' ids from the device (row 5-193): one group, its last
     * part a module that returns them (DV_ABI_END_IDS); else every wanted
     * row's logits come back, and a module of an older ABI never sees a
     * want of 2. DAVROS_GREEDY_IDS=0 turns it off (A/B). */
    const char *gi = getenv("DAVROS_GREEDY_IDS");
    bc->greedy_ids = bc->n_groups == 1 && opt->n_parts > 0 && !(gi && gi[0] == '0') &&
                     dv_op_has(opt->ops[opt->n_parts - 1], end_ids);
    trace = getenv("DAVROS_STEP_TRACE");
    g_st.on = trace && trace[0] == '1' && bc->n_groups == 1;
    /* One group whose parts all run on one device thread (or the CPU
     * forward pass itself), or one route of parts none of which is the
     * CPU's (GPUs only, ROADMAP 5.6: the boundary, on the last part's
     * thread, is then the pool's only user): the pool is used from that
     * thread only. */
    bc->pool_free = bc->n_groups == 1;
    for (int p = 1; p < opt->n_parts; p++)
        if (part_device(bc, p) != part_device(bc, 0)) bc->pool_free = 0;
    int cpu_parts = 0;
    for (int p = 0; p < opt->n_parts; p++) cpu_parts += strcmp(opt->ops[p]->name, "cpu") == 0;
    if (opt->n_parts > 0 && cpu_parts == 0 && bc->routes == 1) bc->pool_free = 1;
    /* Note that with GPU parts only and two groups, one group's plan runs
     * while the other's step is in flight: that is safe only because no
     * GPU part's step dispatches on the pool. The MoE split's host experts
     * do, but the split never has two groups of parts. */
    /* A draft model runs on the SIMD pool from this thread: without the
     * pool to itself (a CPU part beside the GPU's) or a pool of its own,
     * no draft. */
    if (!bc->pool_free && !opt->draft_tp) {
        bc->opt.draft_cfg = NULL;
        bc->opt.draft_w = NULL;
        bc->opt.draft_mc = NULL;
    }
    int n = opt->n_slots, rows = opt->max_batch_rows;
    for (int g = 0; g < bc->n_groups; g++) {
        Group *gr = &bc->grp[g];
        if (bc->routes > 1) {
            gr->p0 = opt->route_part[g]; gr->p1 = opt->route_part[g + 1];
            gr->s0 = opt->route_slot[g]; gr->s1 = opt->route_slot[g + 1];
            gr->t1 = opt->route_t1[g]; gr->tn = opt->route_tn[g];
            gr->probe_rows = opt->route_probe_rows;
        } else {
            gr->p0 = 0; gr->p1 = opt->n_parts; gr->s0 = 0; gr->s1 = n;
        }
    }
    bc->slots = (Slot *)calloc((size_t)n, sizeof(Slot));
    for (int g = 0; bc->slots && g < bc->routes; g++) {
        int keeps = 0;
        for (int p = bc->grp[g].p0; p < bc->grp[g].p1; p++)
            keeps |= dv_keeps_prompt_rows(opt->ops[p], opt->host_experts);
        for (int i = bc->grp[g].s0; i < bc->grp[g].s1; i++) bc->slots[i].prompt_kv = keeps;
    }
    if (bc->opt.spec_tokens < 0) bc->opt.spec_tokens = 0;
    /* Wanted rows per step: each slot's last prompt row or decode row,
     * and its draft rows (at most the policy's depth). */
    int depth = spec_depth_max(bc);
    bc->logits = (float *)malloc((size_t)n * (size_t)(1 + depth) * (size_t)cfg->vocab_size * sizeof(float));
    if (opt->n_parts) bc->pstore = NULL;   /* snapshots copy host KV; the parts hold their own */
    bc->spec_why = batch_core_spec_refusal(mc, opt);
    if (!bc->spec_why && opt->n_parts > 0) (void)part_taps(opt, bc->taps, &bc->n_taps);
    bc->spec_ok = transformer_spec_rollback(mc) && !bc->spec_why;
    bc->part_undo = bc->spec_ok && opt->n_parts > 0 && moe_is_recurrent(mc);
    bc->paged = batch_core_paged(mc, opt);
    bc->recurrent = moe_is_recurrent(mc);
    if (bc->paged && !opt->kv_block_size) bc->opt.kv_block_size = BATCH_CORE_KV_BLOCK_DEFAULT;
    /* The parts index their blocks by the ABI's block size. */
    if (bc->paged && opt->n_parts) bc->opt.kv_block_size = DV_KV_BLOCK;
    bc->cow = bc->paged && opt->n_parts > 0 && opt->routes <= 1;
    for (int p = 0; bc->cow && p < opt->n_parts; p++)
        bc->cow = dv_op_has(opt->ops[p], kv_block_copy);
    bc->swa = batch_core_swa(cfg, opt) && bc->paged;
    if (bc->swa) bc->cow = 0;   /* a block copy names one id space (DvBackendOps.kv_blocks_swa) */
    /* Snapshots copy contiguous KV rows; the block cache replaces them,
     * holding at most the snapshot store's budget in blocks no request
     * uses (--prompt-cache-mb; no store: no limit). */
    size_t cache_bytes = pstore ? pstore->budget_bytes : 0;
    if (bc->paged) bc->pstore = NULL;
    int ok = bc->slots && bc->logits && spec_batch_scratch_alloc(&bc->sb, cfg, rows) == TN_OK;
    /* Paged parts hold positions up to the context they were made for, which device_setup
     * puts in cfg->seq_len, below the slots' own. */
    const int pool_seq = opt->n_parts && cfg->seq_len < slot0->max_seq_len ? cfg->seq_len
                                                                           : slot0->max_seq_len;
    if (ok && bc->paged) ok = pool_create(bc, pool_seq) == TN_OK;
    if (ok && bc->swa) ok = pool_swa_create(bc, pool_seq) == TN_OK;
    if (ok && bc->paged && opt->admit_second) ok = kv_pool_admit_second(&bc->pool) == 0;
    /* With parts a cached block costs no memory beyond the parts' own. */
    if (ok && bc->paged && pstore && !opt->n_parts) {
        size_t per_block = kv_pool_bytes_per_pos(&bc->pool) * (size_t)bc->pool.block_size;
        size_t keep = cache_bytes / per_block;
        bc->pool.keep_cached = keep < (size_t)bc->pool.n_blocks ? (int)keep : bc->pool.n_blocks;
    }
    /* Paged, the budget is the pool. */
    if (ok && bc->paged) bc->opt.kv_budget_tokens = (long long)bc->pool.n_blocks * bc->pool.block_size;
    for (int g = 0; ok && g < bc->n_groups; g++) ok = group_alloc(bc, g, rows, n);
    if (ok && bc->routes > 1) ok = xtc_amutex_create(&bc->mu) == XTC_OK;
    for (int p = 0; p < API_MAX_PARTS_CORE; p++) atomic_store(&bc->holder[p], -1);
    if (ok && opt->kv_store && opt->n_parts > 0 && !batch_core_kv_disk(opt)) {
        ok = xtc_amutex_create(&bc->kvio_mu) == XTC_OK;
        bc->kvio_store = opt->kv_store;
        bc->kvio_on = ok && kvio_shape_ok(bc);
        if (ok && !bc->kvio_on)
            DLOG_WARN("[kv-disk] the device parts' KV does not match a checkpoint's shape: "
                      "no disk checkpoints");
    }
    if (ok && !slot0_cache->tokens) prefix_cache_init(slot0_cache, slot0->max_seq_len);
    for (int i = 0; ok && i < n; i++) {
        Slot *sl = &bc->slots[i];
        sl->idx = i;
        /* Paged, every slot is the core's: slot0 keeps its own KV for the
         * engine's exclusive path. */
        if (i == 0 && !bc->paged) { sl->s = slot0; sl->pc = slot0_cache; continue; }
        sl->owned = 1;
        sl->s = (RunState *)malloc(sizeof(RunState));
        if (!sl->s) { ok = 0; break; }
        memset(sl->s, 0, sizeof(*sl->s));
        if (bc->paged) ok = slot_attach(bc, sl, slot0->max_seq_len) == TN_OK;
        else ok = run_state_alloc_model(sl->s, cfg, mc, slot0->max_seq_len) == TN_OK;
        if (!ok) { free(sl->s); sl->s = NULL; break; }
        ok = slot_nemo(bc, sl->s) == TN_OK;
        prefix_cache_init(&sl->own_pc, sl->s->max_seq_len);
        sl->pc = &sl->own_pc;
    }
    /* A slot 0 the caller allocated without the Nemotron-H state
     * (run_state_alloc_model: an extra engine's) gets it here. */
    if (ok && !bc->paged) ok = slot_nemo(bc, slot0) == TN_OK;
    for (int i = 0; ok && i < n; i++) bc->slots[i].chain = -1;
    if (ok && bc->opt.draft_cfg) ok = draft_alloc(bc, slot0->max_seq_len) == TN_OK;
    if (ok && opt->prefill_ops) {
        if (opt->n_parts || opt->prefill_min_rows < 1 || opt->prefill_max_rows < opt->prefill_min_rows)
            ok = 0;
        else {
            bc->pf_logits = (float *)malloc((size_t)cfg->vocab_size * sizeof(float));
            bc->pf_tok = (int *)malloc((size_t)opt->prefill_max_rows * sizeof(int));
            bc->pf_pos = (int *)malloc((size_t)opt->prefill_max_rows * sizeof(int));
            ok = bc->pf_logits && bc->pf_tok && bc->pf_pos;
            atomic_store(&bc->pf_floor, opt->prefill_min_rows);
            /* The start-up probe's line as the CPU's first two points. */
            if (opt->prefill_cpu_r > 0) {
                for (int k = 1; k <= 2; k++)
                    chunk_cost_add(&bc->pf_cpu, 32 * k,
                                   opt->prefill_cpu_w + 32 * k * opt->prefill_cpu_r);
            }
        }
    }
    /* With parts the KV lives in the parts: mark the host KV resident so
     * gen_session_start never commits pages nothing reads. */
    for (int i = 0; ok && opt->n_parts && !bc->paged && i < n; i++)
        bc->slots[i].s->kv_committed = bc->slots[i].s->max_seq_len;
    if (!ok) {
        DLOG_ERROR("[parallel] could not set up {} slots (out of memory?)", n);
        free_all(bc);
        return NULL;
    }
    return bc;
}

void batch_core_destroy(BatchCore *bc) {
    if (!bc) return;
    /* The part outlives the core (an engine restart makes a new one over it). */
    if (bc->taps_on) (void)bc->opt.ops[0]->set_taps(bc->opt.part[0], NULL, 0);
    free_all(bc);
}
