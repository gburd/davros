/*
 * backend/cpu_backend.c: the CPU device over the existing forward pass. See
 * backend/cpu_backend.h.
 */
#include "backend/cpu_backend.h"

#include "core/run_state.h"
#include "kv_cache/kv_quant_ops.h"
#include "kv_cache/kv_strategy.h"
#include "memory/aligned_alloc.h"
#include "speculative/spec_scratch.h"
#include "transformer/forward.h"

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
    Config                    cfg;        /* the model's, with n_layers = l1 - l0 */
    TransformerWeights        w;          /* weights_layer_view at l0 */
    DvPartSpec                spec;
    int                       last;       /* l1 == the model's n_layers: runs the head */
    RunState                 *slots;      /* [n_slots], KV for the range's layers */
    RunState                **row_state;  /* [max_rows] */
    SpecBatchScratch          sb;
    float                    *logits;     /* [max_rows][vocab], last part only */
    float                    *out;        /* the step's output for end() */
    size_t                    bytes;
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
    /* The parts run without a MoEConfig: plain llama-style layers only. */
    if (!transformer_forward_multi_supported(w, mc) ||
        (mc && (mc->is_moe || mc->has_qk_norm || mc->has_mla || moe_is_recurrent(mc))))
        return "only dense attention models run batched on the CPU";
    return NULL;
}

/* ── Parts ───────────────────────────────────────────────────────────── */

static void cpu_part_free(DvPart *p) {
    if (!p) return;
    for (int i = 0; p->slots && i < p->spec.n_slots; i++) run_state_free(&p->slots[i]);
    free(p->slots);
    free(p->row_state);
    spec_batch_scratch_free(&p->sb);
    tn_aligned_free(p->logits);
    free(p);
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
    p->cfg.n_layers = spec->l1 - spec->l0;
    p->last = spec->l1 == cfg->n_layers;
    weights_layer_view(&p->w, w, spec->l0);

    /* Step 1: one RunState per slot, sized for the range's layers. */
    p->slots = (RunState *)calloc((size_t)spec->n_slots, sizeof(RunState));
    p->row_state = (RunState **)calloc((size_t)spec->max_rows, sizeof(RunState *));
    if (!p->slots || !p->row_state) goto oom;
    for (int i = 0; i < spec->n_slots; i++)
        if (run_state_alloc(&p->slots[i], &p->cfg, spec->max_seq) != TN_OK) goto oom;

    /* Step 2: batch scratch, and the logits rows for the part with the head. */
    if (spec_batch_scratch_alloc(&p->sb, &p->cfg, spec->max_rows) != TN_OK) goto oom;
    if (p->last) {
        size_t n;
        if (tn_size_mul_overflow((size_t)spec->max_rows, (size_t)cfg->vocab_size, &n)) goto oom;
        p->logits = (float *)tn_aligned_calloc(n, sizeof(float), TN_SIMD_ALIGN);
        if (!p->logits) goto oom;
        p->bytes += n * sizeof(float);
    }
    /* The slots' KV at --kv-type, as run_state_alloc stores it. */
    p->bytes += (size_t)spec->n_slots * (size_t)spec->max_seq *
                (size_t)kv_strategy_bytes_per_token(&p->cfg, NULL);
    return p;
oom:
    set_err(err, err_cap, "out of memory for the CPU part's KV cache or scratch");
    cpu_part_free(p);
    return NULL;
}

static size_t cpu_part_memory(const DvPart *p) { return p ? p->bytes : 0; }

/* As cpu_part_create counts the slots' KV: at --kv-type. */
static size_t cpu_kv_bytes_per_pos(const DvDevice *d, const Config *cfg, const MoEConfig *mc,
                                   int l0, int l1) {
    (void)mc;   /* the parts run plain llama-style layers only (cpu_supported) */
    (void)d;
    Config c = *cfg;
    c.n_layers = l1 - l0;
    return (size_t)kv_strategy_bytes_per_token(&c, NULL);
}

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
    }
    unsigned long long t0 = now_ns();
    TernaryError e = transformer_forward_multi_rows(s->tokens, s->x, s->pos, p->row_state, s->n,
                                                    p->last, s->want, &p->cfg, &p->w, &p->sb,
                                                    NULL, p->d->tp, p->logits);
    atomic_fetch_add(&p->d->busy_ns, now_ns() - t0);
    atomic_fetch_add(&p->d->steps, 1);
    if (e != TN_OK) return -1;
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
 * with the scalar backend forced, and below AVX2 with AVX and F16C, where
 * both run f16_dot_avx (row 3-61). NB: on RVV a 1-row F16 step still runs
 * parallel_matmul_f16's own RVV kernel, so a draft row can change a lone
 * decode row's last bits there (ROADMAP 3.18). */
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
 * keeps another layout and has no kv_io (-1). */
static int cpu_kv_io_info(const DvPart *p, DvKvIo *info) {
    if (!p || !info || p->spec.n_slots < 1 || p->slots[0].kv_type != KV_TYPE_F32 ||
        !p->slots[0].key_cache)
        return -1;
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

static int cpu_kv_read(DvPart *p, int slot, int p0, int p1, void *dst) {
    DvKvIo io;
    if (cpu_kv_range(p, slot, p0, p1, &io) != 0) return -1;
    const RunState *s = &p->slots[slot];
    const int nh = io.n_kv_heads, hd = io.head_dim, nl = io.l1 - io.l0;
    const size_t half = (size_t)nl * nh * hd, row = (size_t)hd * sizeof(float);
    float *out = (float *)dst;
    for (int pos = p0; pos < p1; pos++)
        for (int l = 0; l < nl; l++)
            for (int h = 0; h < nh; h++) {
                const size_t r = kv_row(s, l, h, pos, nh) * (size_t)hd;
                float *k = out + (size_t)(pos - p0) * 2 * half + ((size_t)l * nh + h) * hd;
                memcpy(k, s->key_cache + r, row);
                memcpy(k + half, s->value_cache + r, row);
            }
    return 0;
}

static int cpu_kv_write(DvPart *p, int slot, int p0, int p1, const void *src) {
    DvKvIo io;
    if (cpu_kv_range(p, slot, p0, p1, &io) != 0) return -1;
    RunState *s = &p->slots[slot];
    const int nh = io.n_kv_heads, hd = io.head_dim, nl = io.l1 - io.l0;
    const size_t half = (size_t)nl * nh * hd, row = (size_t)hd * sizeof(float);
    const float *in = (const float *)src;
    for (int pos = p0; pos < p1; pos++)
        for (int l = 0; l < nl; l++)
            for (int h = 0; h < nh; h++) {
                const size_t r = kv_row(s, l, h, pos, nh) * (size_t)hd;
                const float *k = in + (size_t)(pos - p0) * 2 * half + ((size_t)l * nh + h) * hd;
                memcpy(s->key_cache + r, k, row);
                memcpy(s->value_cache + r, k + half, row);
            }
    return 0;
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
};

const DvBackendOps *dv_backend_cpu(void) { return &g_cpu_ops; }
