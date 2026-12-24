/*
 * backend/cpu_backend.c: the CPU device over the existing forward pass. See
 * backend/cpu_backend.h.
 */
#include "backend/cpu_backend.h"

#include "core/run_state.h"
#include "kv_cache/kv_pool.h"
#include "kv_cache/kv_quant_ops.h"
#include "kv_cache/kv_strategy.h"
#include "math/kernel_copies.h"
#include "memory/aligned_alloc.h"
#include "speculative/spec_scratch.h"
#include "transformer/forward.h"

#include <ctype.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <xtc.h>

struct DvDevice {
    ThreadPool        *tp;
    atomic_ullong      busy_ns, steps;
};

struct DvPart {
    DvDevice                 *d;
    /* DAVROS_TEST_CFG_KEPT (tests): part_create's cfg pointer and a copy
     * of what it held then; each step checks the caller kept it unchanged,
     * which the GPU modules need (they keep the pointer). */
    const Config             *cfg_seen;
    Config                    cfg_then;
    /* abs: the layers keep their own indices, with the model's weights and
     * a copy of spec->mc (the wide-head attention reads per-layer shapes
     * and norms by them, the routed experts their per-layer arrays). wide
     * (mc->has_qk_norm: Qwen3, Gemma 3 and 4, ...): the model's own cfg,
     * KV in the wide-head cache's buffers of the range; else (Mixtral)
     * cfg's n_layers is l1, the generic cache holding layers 0 .. l1 - 1.
     * Neither (dense): cfg's n_layers is l1 - l0 and w is
     * weights_layer_view at l0. */
    int                       abs, wide;
    MoEConfig                 mc;
    Config                    cfg;
    TransformerWeights        w;
    DvPartSpec                spec;
    int                       last;       /* l1 == the model's n_layers: runs the head */
    RunState                 *slots;      /* [n_slots], KV for the range's layers (paged: none) */
    /* Paged (spec.kv_blocks > 0): the range's KV in the host's block ids;
     * each step attaches its rows' states to their tables. Its refcounts
     * and prefix cache go unused: the host's pool owns the ids. */
    KvPool                    pool;
    int                       paged;
    RunState                **row_state;  /* [max_rows] */
    SpecBatchScratch          sb;
    float                    *logits;     /* [max_rows][vocab], last part only */
    float                    *out;        /* the step's output for end() */
    size_t                    bytes;
    /* set_taps: the layer inputs each step keeps (taps; DV_TAP_NORM_OUT
     * goes to hidden), [max_rows][n_taps * dim] in tap_out, and whether
     * the last step kept them (taps_ok). */
    int                       taps[DFLASH_MAX_TAPS], n_taps, norm_out, taps_ok;
    float                    *tap_out;
    unsigned char            *all_rows;   /* [max_rows] ones: every row's hidden */
};

static ThreadPool *g_next_pool;

void cpu_backend_set_pool(ThreadPool *tp) { g_next_pool = tp; }

static unsigned long long now_ns(void) {
    return (unsigned long long)xtc_clock_mono();
}

static void set_err(char *err, size_t cap, const char *msg) {
    if (err && cap) snprintf(err, cap, "%s", msg);
}

/* ── Device ──────────────────────────────────────────────────────────── */

static int cpu_list(char *buf, size_t cap) {
    if (buf && cap) snprintf(buf, cap, "0: CPU (cpu)\n");
    return 1;
}

static DvDevice *cpu_open(int index, char *err, size_t err_cap) {
    if (index > 0) {
        set_err(err, err_cap, "the CPU backend has one device, 0");
        return NULL;
    }
    DvDevice *d = (DvDevice *)calloc(1, sizeof(*d));
    if (!d) { set_err(err, err_cap, "out of memory"); return NULL; }
    d->tp = g_next_pool;
    return d;
}

static void cpu_close(DvDevice *d) { free(d); }
static const char *cpu_device_name(const DvDevice *d) { (void)d; return "CPU"; }
static size_t cpu_device_memory(const DvDevice *d) { (void)d; return 0; }

static const char *cpu_supported(const DvDevice *d, const Config *cfg,
                                 const TransformerWeights *w, const MoEConfig *mc) {
    (void)d;
    if (!cfg || !w) return "no model";
    if (!transformer_forward_multi_supported(w, mc))
        return "the model does not run batched on the CPU";
    /* A Qwen3.5/3.6 split would need its Gated DeltaNet state on the host
     * part: the model runs whole on one device or not split at all. */
    if (mc && mc->has_linear_attn)
        return "a Qwen3.5/3.6 (Gated DeltaNet) model does not run on the CPU's parts yet, so it "
               "does not split between the CPU and a GPU: it runs on a GPU only when the whole "
               "model fits there, else on the CPU (--device cpu)";
    /* So with LFM2's short convolutions (their state per sequence). */
    if (mc && mc->sconv_layers)
        return "an LFM2 model (short convolutions) does not run on the CPU's parts yet, so it "
               "does not split between the CPU and a GPU: it runs on a GPU only when the whole "
               "model fits there, else on the CPU (--device cpu)";
    /* A part's slots hold KV for its own layers only: the generic cache and
     * the wide-head one (cpu_part_create) are indexed so; MLA's latent
     * cache and recurrent state are not yet, and shared experts are not
     * tested in a part (row 5-233 step 3). */
    if (mc && (mc->has_mla || moe_is_recurrent(mc)))
        return "MLA and recurrent layers do not run in a CPU part yet";
    if (mc && mc->is_moe && (mc->n_shared_experts > 0 || w->moe_shared_gate))
        return "shared experts do not run in a CPU part yet";
    return NULL;
}

/* Bytes of KV a wide-head part's slot keeps per position for layers
 * [l0, l1): each layer with a cache of its own (config_kv_source), at its
 * own KV heads and head width, K and V in F32 (qwen3moe_run_state_alloc). */
static size_t wide_kv_bytes_per_pos(const Config *cfg, const MoEConfig *mc, int l0, int l1) {
    size_t floats = 0;
    for (int l = l0; l < l1; l++) {
        if (config_kv_source(cfg, l) != l) continue;
        floats += (size_t)config_layer_kv_heads(cfg, l) *
                  (size_t)config_layer_head_dim(cfg, mc->attn_head_dim, mc->attn_head_dim_swa, l);
    }
    return floats * 2u * sizeof(float);
}

/* As cpu_part_create counts the slots' KV: the generic cache at --kv-type
 * (of layers 0 .. l1 - 1 for routed experts, whose layers keep their
 * indices), the wide-head one in F32. */
static size_t cpu_kv_bytes_per_pos(const DvDevice *d, const Config *cfg, const MoEConfig *mc,
                                   int l0, int l1) {
    (void)d;
    if (mc && mc->has_qk_norm) return wide_kv_bytes_per_pos(cfg, mc, l0, l1);
    Config c = *cfg;
    c.n_layers = mc && mc->is_moe ? l1 : l1 - l0;
    return (size_t)kv_strategy_bytes_per_token(&c, NULL);
}

/* Why a wide-head part cannot hold layers [l0, l1), or NULL. */
static const char *wide_range_why(const Config *cfg, const TransformerWeights *w, int l0, int l1) {
    if (w->g3n && (l0 != 0 || l1 != cfg->n_layers))
        return "Gemma 3n's AltUp streams span every layer: its CPU part holds the whole model";
    if (cfg->ple_dim > 0 && l0 != 0)
        return "Gemma 4's per-layer embeddings come from the tokens: its CPU part starts at "
               "layer 0";
    for (int l = l0; l < l1; l++)
        if (config_kv_source(cfg, l) < l0)
            return "a layer of the range reads the KV of a layer before it (Gemma 4's shared KV)";
    return NULL;
}

/* ── Parts ───────────────────────────────────────────────────────────── */

static void cpu_part_free(DvPart *p) {
    if (!p) return;
    for (int i = 0; p->slots && i < p->spec.n_slots; i++)
        run_state_free_model(&p->slots[i], &p->cfg, &p->mc);
    free(p->slots);
    if (p->paged) kv_pool_free(&p->pool);
    free(p->row_state);
    spec_batch_scratch_free(&p->sb);
    tn_aligned_free(p->logits);
    free(p->tap_out);
    free(p->all_rows);
    free(p);
}

/* The paged part's pool (spec->kv_blocks > 0): blocks of DV_KV_BLOCK
 * positions over the range's layers, in the layout its slots' states had
 * (p->cfg's layers for the generic cache, which hold the range or, for a
 * Mixtral part, layers 0 .. l1 - 1; a wide-head part's every layer at its
 * absolute index, as the batch core's pool). Only F32 and the --kv-type
 * the generic cache would use. */
static TernaryError cpu_pool_create(DvPart *p, const DvPartSpec *spec) {
    KvPoolSpec ps = { 0, spec->kv_blocks, DV_KV_BLOCK,
                      p->wide ? KV_TYPE_F32 : kv_strategy_kv_type(),
                      NULL, 0 };
    KvPoolShape shape = { 0, 0, 0, 0 };
    if (p->wide) kv_pool_shape_for(&p->cfg, &p->mc, &ps, &shape);
    TernaryError e = kv_pool_create_shaped(&p->pool, &p->cfg, &ps, &shape);
    p->paged = e == TN_OK;
    return e;
}

static DvPart *cpu_part_create(DvDevice *d, const Config *cfg, const TransformerWeights *w,
                               const DvPartSpec *spec, char *err, size_t err_cap) {
    if (!d || !cfg || !w || !spec || spec->l0 < 0 || spec->l0 >= spec->l1 ||
        spec->l1 > cfg->n_layers || spec->n_slots < 1 || spec->max_seq < 1 || spec->max_rows < 1) {
        set_err(err, err_cap, "bad part spec");
        return NULL;
    }
    DvPart *p = (DvPart *)calloc(1, sizeof(*p));
    if (!p) { set_err(err, err_cap, "out of memory"); return NULL; }
    p->d = d;
    p->spec = *spec;
    if (getenv("DAVROS_TEST_CFG_KEPT")) {
        p->cfg_seen = cfg;
        p->cfg_then = *cfg;
    }
    p->cfg = *cfg;
    p->last = spec->l1 == cfg->n_layers;
    p->wide = spec->mc && spec->mc->has_qk_norm;
    p->abs = p->wide || (spec->mc && spec->mc->is_moe);
    const char *why = p->wide ? wide_range_why(cfg, w, spec->l0, spec->l1) : NULL;
    if (why) {
        set_err(err, err_cap, why);
        free(p);
        return NULL;
    }
    if (p->abs) {
        p->mc = *spec->mc;
        p->w = *w;
        /* shortcut: a generic-cache MoE part (Mixtral) past layer 0 holds
         * KV for layers 0 .. l0 - 1 it never runs; the CLI's CPU part
         * starts at layer 0. Give kv_row a layer base when a later CPU part
         * matters. */
        if (!p->wide) p->cfg.n_layers = spec->l1;
    } else {
        p->cfg.n_layers = spec->l1 - spec->l0;
        weights_layer_view(&p->w, w, spec->l0);
    }

    /* Step 1: one RunState per slot, with KV for the range's layers only:
     * the generic cache of l1 - l0 layers, or the wide-head cache's
     * buffers of layers l0 .. l1 - 1 at their own indices. */
    p->slots = (RunState *)calloc((size_t)spec->n_slots, sizeof(RunState));
    p->row_state = (RunState **)calloc((size_t)spec->max_rows, sizeof(RunState *));
    if (!p->slots || !p->row_state) goto oom;
    if (spec->kv_blocks > 0) {
        if (cpu_pool_create(p, spec) != TN_OK) goto oom;
    }
    for (int i = 0; i < spec->n_slots; i++) {
        RunState *s = &p->slots[i];
        TernaryError e = p->wide || p->paged ? run_state_alloc_ex(s, &p->cfg, spec->max_seq, true)
                                             : run_state_alloc(s, &p->cfg, spec->max_seq);
        if (e == TN_OK && p->wide)
            e = qwen3moe_run_state_alloc_layers(s, &p->cfg, &p->mc, spec->max_seq, spec->l0,
                                                p->paged ? spec->l0 : spec->l1);
        if (e != TN_OK) goto oom;
    }

    /* Step 2: batch scratch, and the logits rows for the part with the head. */
    if (spec_batch_scratch_alloc(&p->sb, &p->cfg, spec->max_rows) != TN_OK) goto oom;
    if (p->last) {
        size_t n;
        if (tn_size_mul_overflow((size_t)spec->max_rows, (size_t)cfg->vocab_size, &n)) goto oom;
        p->logits = (float *)tn_aligned_calloc(n, sizeof(float), TN_SIMD_ALIGN);
        if (!p->logits) goto oom;
        p->bytes += n * sizeof(float);
    }
    /* The slots' KV, as cpu_kv_bytes_per_pos counts it. */
    const size_t kv_pos = p->paged ? (size_t)spec->kv_blocks * DV_KV_BLOCK
                                   : (size_t)spec->n_slots * (size_t)spec->max_seq;
    p->bytes += kv_pos * cpu_kv_bytes_per_pos(d, cfg, spec->mc, spec->l0, spec->l1);
    return p;
oom:
    set_err(err, err_cap, "out of memory for the CPU part's KV cache or scratch");
    cpu_part_free(p);
    return NULL;
}

static size_t cpu_part_memory(const DvPart *p) { return p ? p->bytes : 0; }

static int cpu_begin(DvPart *p, const DvStep *s, int *fence_fd) {
    *fence_fd = -1;
    p->out = NULL;
    /* DAVROS_TEST_CFG_KEPT: the Config part_create got must still hold
     * what it held then (a caller that passed a temporary fails here). */
    if (p->cfg_seen && memcmp(p->cfg_seen, &p->cfg_then, sizeof(Config)) != 0) {
        fprintf(stderr, "[cpu] part_create's Config changed after the call "
                "(DAVROS_TEST_CFG_KEPT)\n");
        return -1;
    }
    if (!s || s->n < 1 || s->n > p->spec.max_rows || (!s->tokens) == (!s->x) ||
        (p->spec.l0 == 0) != (s->tokens != NULL))
        return -1;
    for (int r = 0; r < s->n; r++) {
        if (s->slot[r] < 0 || s->slot[r] >= p->spec.n_slots) return -1;
        p->row_state[r] = &p->slots[s->slot[r]];
        /* Paged: the row's state reads its sequence's blocks. */
        if (p->paged) {
            if (!s->table || !s->table[r]) return -1;
            kv_pool_attach(&p->pool, p->row_state[r], s->table[r]);
        }
    }
    /* The rows' adapters and steering, which the forward pass reads from
     * their RunStates (a slot's rows are one sequence's, so they agree). */
    for (int r = 0; r < s->n; r++) {
        RunState *rs = p->row_state[r];
        rs->active_lora = s->extras ? s->extras[r].lora : NULL;
        if (s->extras) rs->steer = s->extras[r].steer;
        else memset(&rs->steer, 0, sizeof(rs->steer));
    }
    unsigned long long t0 = now_ns();
    p->taps_ok = 0;
    const size_t tw = (size_t)(p->n_taps + p->norm_out) * (size_t)p->cfg.dim;
    if (p->n_taps) {
        p->sb.tap_layer = p->taps;
        p->sb.n_taps = p->n_taps + p->norm_out;   /* the norm's column after the layers' */
        p->sb.tap_out = p->tap_out;
    }
    /* The final-normed hidden: the head's row_hidden, every row. */
    if (p->norm_out) {
        memset(p->all_rows, 1, (size_t)s->n);
        p->sb.row_hidden = p->all_rows;
        p->sb.hidden_out = p->tap_out + tw * (size_t)p->spec.max_rows;
    }
    TernaryError e = p->abs
        ? transformer_forward_layers(s->tokens, s->x, s->pos, p->row_state, s->n, p->spec.l0,
                                     p->spec.l1, p->last, s->want, &p->cfg, &p->w, &p->sb,
                                     &p->mc, p->d->tp, p->logits)
        : transformer_forward_multi_rows(s->tokens, s->x, s->pos, p->row_state, s->n, p->last,
                                         s->want, &p->cfg, &p->w, &p->sb, NULL, p->d->tp,
                                         p->logits);
    p->sb.tap_out = NULL;
    p->sb.row_hidden = NULL;
    p->sb.hidden_out = NULL;
    atomic_fetch_add(&p->d->busy_ns, now_ns() - t0);
    atomic_fetch_add(&p->d->steps, 1);
    if (e != TN_OK) return -1;
    /* The normed hidden into each row's last column. */
    for (int r = 0; p->norm_out && r < s->n; r++)
        memcpy(p->tap_out + (size_t)r * tw + tw - (size_t)p->cfg.dim,
               p->tap_out + tw * (size_t)p->spec.max_rows + (size_t)r * p->cfg.dim,
               (size_t)p->cfg.dim * sizeof(float));
    p->taps_ok = p->n_taps + p->norm_out > 0;
    if (!p->last) {
        p->out = p->sb.x;
        return 0;
    }
    int any = !s->want;
    for (int r = 0; !any && r < s->n; r++) any = s->want[r] != 0;
    p->out = any ? p->logits : NULL;
    return 0;
}

static float *cpu_end(DvPart *p) { return p ? p->out : NULL; }

static int cpu_set_attention(DvPart *p, DvAttention kind) {
    (void)p;
    return kind == DV_ATTN_HEAD ? 0 : -1;
}

static DvAttention cpu_attention(const DvPart *p) { (void)p; return DV_ATTN_HEAD; }

static void cpu_busy(const DvDevice *d, unsigned long long *busy_ns, unsigned long long *steps) {
    *busy_ns = d ? atomic_load_explicit(&d->busy_ns, memory_order_relaxed) : 0;
    *steps = d ? atomic_load_explicit(&d->steps, memory_order_relaxed) : 0;
}

/* The batched CPU forward pass gives a row the same bits at any row count
 * of 2 or more, and from 1 row too for F16 and BF16 projections where the
 * one-row tile runs (tn_gemv_tiled_f16, 2026-12-02: AVX2, AVX-512, NEON),
 * with the scalar backend forced, and where no tile runs, through
 * tn_f16_row_dot()'s kernel in both (row 3-61: AVX+F16C below AVX2, RVV). */
static int cpu_same_kernel_rows(const DvPart *p, int rows) {
    return p && rows < p->spec.max_rows ? p->spec.max_rows : rows;
}

static void cpu_device_driver(const DvDevice *d, char *buf, size_t cap) {
    (void)d;
    if (cap) buf[0] = '\0';
}

static int cpu_device_host_memory(const DvDevice *d) {
    (void)d;
    return 1;
}

static size_t cpu_device_free(const DvDevice *d) {
    (void)d;
    tn_i64 r = tn_get_free_ram();
    return r > 0 ? (size_t)r : 0;
}

/* ── KV by position (ABI DV_ABI_KV_IO) ──────────────────────────────────
 * The slots' F32 cache (--kv-type f32) through kv_row; a quantized cache
 * keeps another layout and has no kv_io (-1). A wide-head part's cache is
 * F32 at any --kv-type: each layer with a cache of its own holds its own
 * KV heads at its own width (Gemma 4), and its K then V take that many
 * floats in a position's row (the widest layer's shape is the one
 * reported; a model of one shape fills the documented layout exactly). */
static int cpu_kv_io_info(const DvPart *p, DvKvIo *info) {
    /* A paged part's slots name no KV (the host's tables do). */
    if (!p || !info || p->spec.n_slots < 1 || p->paged) return -1;
    if (p->wide) {
        memset(info, 0, sizeof(*info));
        info->type = DV_KV_F32;
        info->l0 = p->spec.l0;
        info->l1 = p->spec.l1;
        for (int l = p->spec.l0; l < p->spec.l1; l++) {
            const int nk = config_layer_kv_heads(&p->cfg, l);
            const int hd = config_layer_head_dim(&p->cfg, p->mc.attn_head_dim,
                                                 p->mc.attn_head_dim_swa, l);
            if (nk > info->n_kv_heads) info->n_kv_heads = nk;
            if (hd > info->head_dim) info->head_dim = hd;
        }
        info->bytes_per_pos = wide_kv_bytes_per_pos(&p->cfg, &p->mc, p->spec.l0, p->spec.l1);
        return 0;
    }
    if (p->slots[0].kv_type != KV_TYPE_F32 || !p->slots[0].key_cache) return -1;
    memset(info, 0, sizeof(*info));
    info->type = DV_KV_F32;
    info->l0 = p->spec.l0;
    info->l1 = p->spec.l1;
    info->n_kv_heads = p->cfg.n_kv_heads > 0 ? p->cfg.n_kv_heads : p->cfg.n_heads;
    info->head_dim = config_head_dim(&p->cfg);
    info->bytes_per_pos = 2u * (size_t)(info->l1 - info->l0) * (size_t)info->n_kv_heads *
                          (size_t)info->head_dim * sizeof(float);
    return 0;
}

/* Checks slot and [p0, p1) against p; fills io. Returns 0 or -1. */
static int cpu_kv_range(const DvPart *p, int slot, int p0, int p1, DvKvIo *io) {
    if (cpu_kv_io_info(p, io) != 0 || slot < 0 || slot >= p->spec.n_slots || p0 < 0 ||
        p1 <= p0 || p1 > p->spec.max_seq)
        return -1;
    return 0;
}

/* A wide-head part's positions [p0, p1) of slot s between its cache and
 * a buffer in cpu_kv_io_info's order: into out when it is set, else from
 * in. */
static void wide_kv_move(const DvPart *p, RunState *s, int p0, int p1, float *out,
                         const float *in) {
    size_t at = 0;   /* floats into the buffer */
    for (int pos = p0; pos < p1; pos++)
        for (int l = p->spec.l0; l < p->spec.l1; l++) {
            if (config_kv_source(&p->cfg, l) != l) continue;
            const int nk = config_layer_kv_heads(&p->cfg, l);
            const size_t hd = (size_t)config_layer_head_dim(&p->cfg, p->mc.attn_head_dim,
                                                            p->mc.attn_head_dim_swa, l);
            const size_t half = (size_t)nk * hd, row = hd * sizeof(float);
            for (int h = 0; h < nk; h++) {
                const size_t c = ((size_t)h * (size_t)s->max_seq_len + (size_t)pos) * hd;
                const size_t k = at + (size_t)h * hd;
                if (out) {
                    memcpy(out + k, s->qwen3moe_key_cache[l] + c, row);
                    memcpy(out + k + half, s->qwen3moe_value_cache[l] + c, row);
                } else {
                    memcpy(s->qwen3moe_key_cache[l] + c, in + k, row);
                    memcpy(s->qwen3moe_value_cache[l] + c, in + k + half, row);
                }
            }
            at += 2 * half;
        }
}

static int cpu_kv_read(DvPart *p, int slot, int p0, int p1, void *dst) {
    DvKvIo io;
    if (cpu_kv_range(p, slot, p0, p1, &io) != 0) return -1;
    if (p->wide) {
        wide_kv_move(p, &p->slots[slot], p0, p1, (float *)dst, NULL);
        return 0;
    }
    const RunState *s = &p->slots[slot];
    const int nh = io.n_kv_heads, hd = io.head_dim, nl = io.l1 - io.l0;
    const int base = p->abs ? p->spec.l0 : 0;   /* the cache's index of the part's first layer */
    const size_t lay = (size_t)nh * hd, row = (size_t)hd * sizeof(float);
    float *out = (float *)dst;
    for (int pos = p0; pos < p1; pos++)
        for (int l = 0; l < nl; l++)
            for (int h = 0; h < nh; h++) {
                const size_t r = kv_row(s, l + base, h, pos, nh) * (size_t)hd;
                float *k = out + ((size_t)(pos - p0) * nl + l) * 2 * lay + (size_t)h * hd;
                memcpy(k, s->key_cache + r, row);
                memcpy(k + lay, s->value_cache + r, row);
            }
    return 0;
}

static int cpu_kv_write(DvPart *p, int slot, int p0, int p1, const void *src) {
    DvKvIo io;
    if (cpu_kv_range(p, slot, p0, p1, &io) != 0) return -1;
    if (p->wide) {
        wide_kv_move(p, &p->slots[slot], p0, p1, NULL, (const float *)src);
        return 0;
    }
    RunState *s = &p->slots[slot];
    const int nh = io.n_kv_heads, hd = io.head_dim, nl = io.l1 - io.l0;
    const int base = p->abs ? p->spec.l0 : 0;   /* the cache's index of the part's first layer */
    const size_t lay = (size_t)nh * hd, row = (size_t)hd * sizeof(float);
    const float *in = (const float *)src;
    for (int pos = p0; pos < p1; pos++)
        for (int l = 0; l < nl; l++)
            for (int h = 0; h < nh; h++) {
                const size_t r = kv_row(s, l + base, h, pos, nh) * (size_t)hd;
                const float *k = in + ((size_t)(pos - p0) * nl + l) * 2 * lay + (size_t)h * hd;
                memcpy(s->key_cache + r, k, row);
                memcpy(s->value_cache + r, k + lay, row);
            }
    return 0;
}

/* set_taps (DvBackendOps): layer inputs of the part's range and, on the
 * last part, the final-normed hidden; Qwen4's streams (DV_TAP_HC_OUT) are
 * not offered (the CPU part refuses Qwen4). */
static int cpu_set_taps(DvPart *p, const int *tap, int n) {
    free(p->tap_out);
    free(p->all_rows);
    p->tap_out = NULL;
    p->all_rows = NULL;
    p->n_taps = p->norm_out = p->taps_ok = 0;
    if (n == 0) return 0;
    if (!tap || n < 0 || n > DFLASH_MAX_TAPS) return -1;
    int layers = 0, norm = 0;
    for (int j = 0; j < n; j++) {
        if (tap[j] == DV_TAP_NORM_OUT && p->last && j == n - 1) norm = 1;
        else if (tap[j] >= p->spec.l0 && tap[j] < p->spec.l1 && !norm) p->taps[layers++] = tap[j];
        else return -1;
    }
    /* A dense part's layers count from l0 (weights_layer_view). */
    for (int j = 0; !p->abs && j < layers; j++) p->taps[j] -= p->spec.l0;
    const size_t rows = (size_t)p->spec.max_rows, dim = (size_t)p->cfg.dim;
    p->tap_out = (float *)malloc(rows * dim * (size_t)(layers + norm) * sizeof(float) +
                                 (norm ? rows * dim * sizeof(float) : 0));
    p->all_rows = (unsigned char *)malloc(rows);
    if (!p->tap_out || !p->all_rows) return -1;
    p->n_taps = layers;
    p->norm_out = norm;
    return 0;
}

static const float *cpu_end_taps(DvPart *p) {
    return p && p->taps_ok ? p->tap_out : NULL;
}

/* The CPU's parts run the kernel copy every CPU forward pass runs. */
static int cpu_kv_blocks(const DvPart *p) { return p && p->paged ? p->pool.n_blocks : 0; }

/* The whole block: its rows past n are written before anything reads them. */
static int cpu_kv_block_copy(DvPart *p, int src, int dst, int n) {
    if (!p || !p->paged || src < 0 || dst < 0 || src >= p->pool.n_blocks ||
        dst >= p->pool.n_blocks || src == dst || n < 1 || n > DV_KV_BLOCK)
        return -1;
    kv_pool_copy_block(&p->pool, src, dst);
    return 0;
}

static void cpu_part_kernels(const DvPart *p, char *buf, size_t cap) {
    (void)p;
    char v[24];
    snprintf(v, sizeof(v), "%s", tn_kernel_copy_name());
    for (char *c = v; *c; c++) *c = (char)tolower((unsigned char)*c);
    if (cap) buf[0] = '\0';
    dv_kernels_add(buf, cap, "cpu_copy", v);
}

/* A CPU part runs the CPU's own forward pass, which applies both where
 * the CPU does. */
static unsigned cpu_step_extras(const DvPart *p, const char *why[2]) {
    (void)p;
    (void)why;
    return DV_STEP_LORA | DV_STEP_STEER;
}

static const DvBackendOps g_cpu_ops = {
    sizeof(DvBackendOps), DV_BACKEND_ABI, "cpu",
    cpu_list, cpu_open, cpu_close, cpu_device_name, cpu_device_memory,
    cpu_supported, cpu_part_create, cpu_part_free, cpu_part_memory, cpu_kv_bytes_per_pos,
    cpu_begin, cpu_end, cpu_set_attention, cpu_attention, cpu_busy, cpu_same_kernel_rows,
    cpu_device_driver, cpu_device_host_memory, cpu_device_free,
    NULL, NULL, NULL, NULL,   /* encoders: the CPU pass (transformer/encoder.c) */
    NULL, NULL,   /* no prefill ops: the CPU runs DvSteps */
    NULL,         /* part_fixed_bytes: the CPU sizes its KV by the host budget */
    NULL, NULL, NULL, NULL,   /* no tensor parallel */
    NULL,         /* no MoE split: the CPU runs its experts itself */
    NULL,         /* device_lost: the CPU is never lost */
    cpu_kv_io_info, cpu_kv_read, cpu_kv_write,
    NULL,         /* enc_scratch_bytes: no encoder part */
    NULL,         /* step_failed: a failed CPU step fails its begin */
    NULL,         /* end_ids: the host samples the CPU's logits */
    NULL, NULL,   /* seq_arm, seq_settle: the parts refuse recurrent models */
    cpu_part_kernels,
    cpu_step_extras,
    cpu_set_taps, cpu_end_taps,
    NULL, NULL, NULL,   /* draft_*: a CPU part's draft runs in the batch core */
    cpu_kv_blocks,
    cpu_kv_block_copy,
    NULL, NULL,   /* kv_blocks_swa, kv_bytes_per_pos_swa: one kind of block */
};

const DvBackendOps *dv_backend_cpu(void) { return &g_cpu_ops; }
