/*
 * quant/fit_measure.c: see quant/fit_measure.h.  The protocol is
 * LookAtMyQuant's compiler.py measure (MIT, Copyright (c) 2026 Shin Megami
 * Boson; see NOTICE): one item quantized, the rest exact, the KL to the
 * original's next-token distribution at every position of held-out windows.
 */
#include "quant/fit_measure.h"
#include "api/json_value.h"
#include "api/json_write.h"
#include "core/gguf_quant.h"
#include "core/gguf_reader.h"
#include "core/text_file.h"
#include "kv_cache/kv_strategy.h"
#include "kv_cache/sliding_window.h"
#include "memory/aligned_alloc.h"
#include "quant/kquant.h"
#include "quant/quant_mix.h"
#include "quant/trellis.h"
#include "sampling/logprob.h"
#include "speculative/spec_scratch.h"
#include "transformer/forward.h"
#include "transformer/moe_router.h"

#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <xtc.h>
#include <xtc_fs.h>

/* Rows per forward pass: as --perplexity's batched path. */
#define FM_ROWS 64

int fit_measure_supported(const FitMeasureSource *src) {
    /* Gemma 4's MoE FFN (gemma4_moe_ffn) does not take the fixed routing;
     * Gemma 3n's AltUp streams do not run a layer range. */
    return src && src->w && transformer_forward_multi_supported(src->w, src->mc) &&
           !src->w->layers_are_ternary && src->w->wq && !src->w->g3n &&
           !(src->w->g4 && src->mc && src->mc->is_moe) &&
           !(src->mc && (src->mc->has_mla || moe_is_recurrent(src->mc)));
}

/* The per-layer tensors slot_of() can swap: a dense projection or a
 * stacked routed-expert tensor.  Anything else (a shared expert, Phi-3's
 * fused attn_qkv, or its ffn_up, which holds the gate rows too and which
 * the loader splits into two views) keeps the proxy. */
static const char *const k_measured[] = {
    "attn_q.weight",        "attn_k.weight",       "attn_v.weight",       "attn_output.weight",
    "ffn_gate.weight",      "ffn_up.weight",       "ffn_down.weight",     "ffn_gate_exps.weight",
    "ffn_up_exps.weight",   "ffn_down_exps.weight",
};

int fit_measure_item_ok(const char *name) {
    int l = -1, off = 0;
    if (sscanf(name, "blk.%d.%n", &l, &off) != 1 || off == 0 || l < 0) return 0;
    for (size_t i = 0; i < sizeof(k_measured) / sizeof(k_measured[0]); i++)
        if (strcmp(name + off, k_measured[i]) == 0) return 1;
    return 0;
}

/* 1 when item x of it is measured: a name fit_measure_item_ok() takes,
 * except an ffn_up of a layer with no ffn_gate (Phi-3: gate and up rows in
 * one tensor, which the loader splits into two views, so swapping it
 * whole into the up slot would measure the wrong rows). */
static int item_measured(const FitItems *it, const FitItem *x) {
    if (!fit_measure_item_ok(x->name)) return 0;
    /* DAVROS_FIT_MEASURE_EXPERTS=1 measures the routed experts only, what
     * tools/fit_priors.py --moe reads (Qwen3-MOE-4x0.6B: 56 items, 3.8 h on
     * arnold, against about 29 h for all 168).
     * shortcut: an environment knob, not a --fit-measure argument; make it
     * one if users need a partial measurement. */
    const char *only = getenv("DAVROS_FIT_MEASURE_EXPERTS");
    if (only && *only == '1' && !strstr(x->name, "_exps.")) return 0;
    const char *s = strstr(x->name, ".ffn_up.weight");
    if (!s) return 1;
    char gate[GGUF_MAX_KEY_LEN];
    snprintf(gate, sizeof(gate), "%.*s.ffn_gate.weight", (int)(s - x->name), x->name);
    for (int k = 0; k < it->n; k++)
        if (strcmp(it->items[k].name, gate) == 0) return 1;
    return 0;
}

double fit_measure_kl(const float *ref, const float *q, int vocab) {
    const double lr = logprob_logsumexp(ref, vocab), lq = logprob_logsumexp(q, vocab);
    double kl = 0;
    for (int v = 0; v < vocab; v++) {
        const double a = (double)ref[v] - lr, b = (double)q[v] - lq;
        kl += exp(a) * (a - b);
    }
    return kl > 0 ? kl : 0;
}

/* ── Records ─────────────────────────────────────────────────────────── */

void fit_measure_set_free(FitMeasureSet *s) {
    free(s->r);
    memset(s, 0, sizeof(*s));
}

static int set_add(FitMeasureSet *s, const char *item, int type, double dkl) {
    if (s->n == s->cap) {
        int cap = s->cap ? s->cap * 2 : 256;
        FitMeasureRec *r = realloc(s->r, sizeof(*r) * (size_t)cap);
        if (!r) return -1;
        s->r = r;
        s->cap = cap;
    }
    FitMeasureRec *r = &s->r[s->n++];
    snprintf(r->item, sizeof(r->item), "%s", item);
    r->type = type;
    r->dkl = dkl;
    return 0;
}

static int set_has_item(const FitMeasureSet *s, const char *item) {
    for (int i = 0; i < s->n; i++)
        if (strcmp(s->r[i].item, item) == 0) return 1;
    return 0;
}

static void type_label(int type, char *out, size_t cap) {
    if (qmix_trellis_k(type))
        snprintf(out, cap, "TR%d", qmix_trellis_k(type));
    else
        snprintf(out, cap, "%s", gguf_type_name((GGUFType)type));
}

#define FM_FLOOR_KEY "kl floor (nothing quantized)"

int fit_measure_load(FitMeasureSet *out, const char *path) {
    memset(out, 0, sizeof(*out));
    out->floor = NAN;
    size_t len = 0;
    char *text = tn_read_text_file(path, (size_t)512 << 20, &len);
    if (!text) return -1;
    JsonValue *v = json_value_parse(text, len, NULL, NULL, 0);
    free(text);
    const JsonValue *recs = v ? json_value_get(v, "records") : NULL;
    int rc = recs && recs->type == JV_ARR ? 0 : -1;
    const JsonValue *fl = v ? json_value_get(v, FM_FLOOR_KEY) : NULL;
    if (fl && fl->type == JV_NUM) out->floor = strtod(fl->s, NULL);
    for (int k = 0; rc == 0 && k < recs->n; k++) {
        const JsonValue *item = json_value_get(&recs->v[k], "item");
        const JsonValue *opt = json_value_get(&recs->v[k], "option");
        const JsonValue *dkl = json_value_get(&recs->v[k], "dkl");
        if (!item || item->type != JV_STR || !opt || opt->type != JV_STR || !dkl ||
            dkl->type != JV_NUM)
            continue;
        const int type = qmix_type_parse(opt->s);
        if (type < 0 && strcmp(opt->s, "F16") != 0) continue;
        if (set_add(out, item->s, type < 0 ? GGUF_TYPE_F16 : type, strtod(dkl->s, NULL)) != 0) rc = -1;
    }
    json_value_free(v);
    if (rc != 0) fit_measure_set_free(out);
    return rc;
}

int fit_measure_save(const FitMeasureSet *s, const char *path, const char *model,
                     const FitMeasureSource *src, double floor) {
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "{");
    jb_key(&jb, "model");
    jb_str(&jb, model);
    jb_raw(&jb, ",");
    jb_key(&jb, "method");
    jb_str(&jb, "davros --fit-measure");
    jb_raw(&jb, ",");
    jb_key(&jb, "held-out windows");
    jb_raw(&jb, "[");
    jb_int(&jb, src->n_chunks);
    jb_raw(&jb, ",");
    jb_int(&jb, src->n_ctx);
    jb_raw(&jb, "],");
    jb_key(&jb, FM_FLOOR_KEY);
    jb_num(&jb, floor);
    jb_raw(&jb, ",");
    jb_key(&jb, "records");
    jb_raw(&jb, "[");
    for (int i = 0; i < s->n; i++) {
        char opt[16], num[48];
        type_label(s->r[i].type, opt, sizeof(opt));
        /* %.9g, not jb_num's %.6g: small KLs must keep their order. */
        snprintf(num, sizeof(num), "%.9g", s->r[i].dkl);
        jb_raw(&jb, i ? ",\n{" : "\n{");
        jb_key(&jb, "item");
        jb_str(&jb, s->r[i].item);
        jb_raw(&jb, ",");
        jb_key(&jb, "kind");
        jb_str(&jb, "linear");
        jb_raw(&jb, ",");
        jb_key(&jb, "option");
        jb_str(&jb, opt);
        jb_raw(&jb, ",");
        jb_key(&jb, "dkl");
        jb_raw(&jb, num);
        jb_raw(&jb, "}");
    }
    jb_raw(&jb, "]}\n");
    char *text = jb_finish(&jb);
    if (!text) {
        fprintf(stderr, "Error: --fit-measure: out of memory writing %s\n", path);
        return -1;
    }
    char tmp[1200];
    int fd = -1, rc = -1;
    snprintf(tmp, sizeof(tmp), "%s.tmp-XXXXXX", path);
    if (xtc_fs_mkstemp(tmp, &fd) == XTC_OK) {
        FILE *f = fdopen(fd, "wb");
        size_t n = strlen(text);
        if (f) {
            rc = fwrite(text, 1, n, f) == n && fflush(f) == 0 ? 0 : -1;
            if (fclose(f) != 0) rc = -1;
        } else {
            (void)xtc_fs_close(fd);
        }
        if (rc == 0 && xtc_fs_rename(tmp, path) != XTC_OK) rc = -1;
        if (rc != 0) (void)xtc_fs_unlink(tmp);
    }
    free(text);
    if (rc != 0) fprintf(stderr, "Error: --fit-measure: cannot write %s\n", path);
    return rc;
}

/* ── Applying records to a plan ──────────────────────────────────────── */

static double bits_of(int type) {
    if (qmix_trellis_k(type)) return qmix_trellis_k(type);
    if (type == GGUF_TYPE_F16) return 16;
    int blk = kq_type_block(type);
    return blk ? 8.0 * (double)kq_row_size(type, blk) / blk : 0;
}

void fit_measure_apply(FitItems *it, const FitMeasureSet *set, int *n_mapped) {
    *n_mapped = 0;
    for (int i = 0; i < it->n; i++) {
        FitItem *x = &it->items[i];
        if (!set_has_item(set, x->name)) continue;
        for (int o = 0; o < x->n_opt; o++) {
            double best = INFINITY, v = 0;
            for (int k = 0; k < set->n; k++) {
                const FitMeasureRec *r = &set->r[k];
                if (strcmp(r->item, x->name) != 0) continue;
                const double d = r->type == x->type[o] ? -1 : fabs(bits_of(r->type) - bits_of(x->type[o]));
                if (d < best) {
                    best = d;
                    v = r->dkl;
                }
            }
            x->opt[o].loss = v;
        }
        x->measured = 1;
        (*n_mapped)++;
    }
}

static int cmp_double(const void *a, const void *b) {
    const double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

/* The measured KL of item name at type in set, or 0 when it has none. */
static double measured_kl(const FitMeasureSet *set, const char *name, int type) {
    for (int k = 0; k < set->n; k++)
        if (set->r[k].type == type && strcmp(set->r[k].item, name) == 0) return set->r[k].dkl;
    return 0;
}

/* The median of measured KL over the prior's estimate for the items of
 * one role (want: ".attn_q.weight" ...), over their K-quant options with
 * both a measurement and an estimate; 0 when there is none, -1 when out
 * of memory. */
static double role_ratio(const FitItems *it, const FitMeasureSet *set, const char *want) {
    double *v = malloc(sizeof(double) * (size_t)(set->n > 0 ? set->n : 1));
    if (!v) return -1;
    int n = 0;
    for (int i = 0; i < it->n && n < set->n; i++) {
        const FitItem *x = &it->items[i];
        if (!strstr(x->name, want)) continue;
        for (int o = 0; o < x->n_opt && n < set->n; o++) {
            const int t = x->type[o];
            const double d = measured_kl(set, x->name, t);
            if (t != GGUF_TYPE_F16 && !qmix_trellis_k(t) && x->opt[o].loss > 0 && d > 0)
                v[n++] = d / x->opt[o].loss;
        }
    }
    double r = 0;
    if (n > 0) {
        qsort(v, (size_t)n, sizeof(double), cmp_double);
        r = n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
    }
    free(v);
    return r;
}

int fit_measure_prior_check(const FitItems *it, const FitMeasureSet *set,
                            double ratio[FIT_MEASURE_ROLES],
                            const char *role_name[FIT_MEASURE_ROLES]) {
    static const char *const roles[FIT_MEASURE_ROLES] = {
        "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down",
        "ffn_gate_exps", "ffn_down_exps",
    };
    int filled = 0;
    for (int r = 0; r < FIT_MEASURE_ROLES; r++) {
        char want[40];
        snprintf(want, sizeof(want), ".%s.weight", roles[r]);
        role_name[r] = roles[r];
        ratio[r] = role_ratio(it, set, want);
        if (ratio[r] < 0) ratio[r] = 0;
        filled += ratio[r] > 0;
    }
    return filled;
}

/* ── The measurement ─────────────────────────────────────────────────── */

/* The reference pass's results: each layer's input rows over the whole
 * text, and the reference distribution at every position as p (its
 * probabilities, float) with c = sum p log p and s = sum p in double, so
 *     KL(p || q) = c - sum p q + s logsumexp(q)
 * costs one logsumexp and one dot per position (q the quantized logits).
 * The same rounded p enters every term, so the KL is exact for that p. */
typedef struct {
    const FitMeasureSource *src;
    int n_pos;         /* n_chunks * n_ctx */
    float **x_in;      /* [n_layers][n_pos * dim] */
    float *p;          /* [n_pos * vocab] */
    double *c, *s;     /* [n_pos] */
    double floor;      /* the KL of a rerun with nothing quantized (0 when deterministic) */
    double *kl_rows;   /* [FM_ROWS] per-row KL of the current pass */
    int pass_row0;     /* the pass's first position, for the row tasks */
    SpecBatchScratch sb;
    float *logits;     /* [FM_ROWS * vocab] */
    /* MoE models: the reference pass's expert ids per (layer, position),
     * replayed in every quantized pass (fixed routing, moe_router.h), and
     * the pass's would-be picks counted against them (WATCH). */
    MoERouteFix fix;
} FmRun;

static void run_free(FmRun *r, int n_layers) {
    free(r->fix.ids);
    for (int l = 0; r->x_in && l < n_layers; l++) free(r->x_in[l]);
    free(r->x_in);
    free(r->p);
    free(r->c);
    free(r->s);
    free(r->kl_rows);
    free(r->logits);
    spec_batch_scratch_free(&r->sb);
    memset(r, 0, sizeof(*r));
}

/* Rows [j0, j0 + m) of chunk c through layers [l0, n_layers) and the head
 * (l0 > 0: from the stored inputs of layer l0), the logits into r->logits.
 * With keep, each layer's input rows are stored (the reference pass). */
static TernaryError run_rows(FmRun *r, int c, int j0, int m, int l0, int keep, ThreadPool *tp) {
    const FitMeasureSource *s = r->src;
    const Config *cfg = s->cfg;
    const int dim = cfg->dim, L = cfg->n_layers;
    int tok[FM_ROWS], pos[FM_ROWS];
    RunState *st[FM_ROWS];
    for (int k = 0; k < m; k++) {
        const int j = j0 + k;
        tok[k] = j == 0 && s->bos >= 0 ? s->bos : s->tokens[(size_t)c * s->n_ctx + j];
        pos[k] = j;
        st[k] = s->s;
    }
    const size_t at = ((size_t)c * s->n_ctx + (size_t)j0) * (size_t)dim;
    r->fix.row0 = (long long)c * s->n_ctx + j0;
    TernaryError e = TN_OK;
    if (keep) {
        for (int l = 0; l < L && e == TN_OK; l++) {
            e = transformer_forward_layers(l ? NULL : tok, l ? r->sb.x : NULL, pos, st, m, l, l,
                                           0, NULL, cfg, s->w, &r->sb, s->mc, tp, NULL);
            if (e != TN_OK) break;
            memcpy(r->x_in[l] + at, r->sb.x, sizeof(float) * (size_t)m * (size_t)dim);
            e = transformer_forward_layers(NULL, r->sb.x, pos, st, m, l, l + 1, l + 1 == L, NULL,
                                           cfg, s->w, &r->sb, s->mc, tp, r->logits);
        }
        return e;
    }
    return transformer_forward_layers(NULL, r->x_in[l0] + at, pos, st, m, l0, L, 1, NULL, cfg,
                                      s->w, &r->sb, s->mc, tp, r->logits);
}

/* The pass's rows: the reference distribution (keep) or each row's KL. */
static void kl_task(void *arg, int tid, int start, int end) {
    (void)tid;
    FmRun *r = arg;
    const int V = r->src->cfg->vocab_size;
    for (int k = start; k < end; k++) {
        const float *q = r->logits + (size_t)k * V;
        const size_t at = (size_t)(r->pass_row0 + k);
        const float *p = r->p + at * (size_t)V;
        double dot = 0;
        for (int v = 0; v < V; v++) dot += (double)p[v] * (double)q[v];
        const double kl = r->c[at] - dot + r->s[at] * logprob_logsumexp(q, V);
        r->kl_rows[k] = kl > 0 ? kl : 0;
    }
}

static void ref_task(void *arg, int tid, int start, int end) {
    (void)tid;
    FmRun *r = arg;
    const int V = r->src->cfg->vocab_size;
    for (int k = start; k < end; k++) {
        const float *q = r->logits + (size_t)k * V;
        const size_t at = (size_t)(r->pass_row0 + k);
        float *p = r->p + at * (size_t)V;
        const double lz = logprob_logsumexp(q, V);
        double c = 0, s = 0;
        for (int v = 0; v < V; v++) {
            p[v] = (float)exp((double)q[v] - lz);
            c += (double)p[v] * (double)q[v];
            s += (double)p[v];
        }
        /* c = sum p (ref - lz) in kl_task's own arithmetic (the same dot of
         * p with the logits), so a rerun with the same logits gives 0. */
        r->c[at] = c - s * lz;
        r->s[at] = s;
    }
}

/* Every chunk from layer l0 (keep: the reference pass, storing inputs and
 * the reference distribution); else the mean KL to the reference into
 * *kl. */
static TernaryError run_all(FmRun *r, int l0, int keep, ThreadPool *tp, double *kl) {
    const FitMeasureSource *s = r->src;
    double sum = 0;
    for (int c = 0; c < s->n_chunks; c++) {
        /* Each chunk starts from position 0 with an empty cache.  A rerun
         * from layer l0 rewrites the KV of layers l0.. as it goes, and
         * reads only positions this chunk wrote before. */
        sw_init(&s->s->sw, s->s->max_seq_len, 0);
        for (int j0 = 0; j0 < s->n_ctx; j0 += FM_ROWS) {
            const int m = s->n_ctx - j0 < FM_ROWS ? s->n_ctx - j0 : FM_ROWS;
            TernaryError e = run_rows(r, c, j0, m, l0, keep, tp);
            if (e != TN_OK) return e;
            r->pass_row0 = c * s->n_ctx + j0;
            threadpool_dispatch(tp, keep ? ref_task : kl_task, r, m);
            if (keep) continue;
            /* Rows in order: the sum does not depend on the thread count. */
            for (int k = 0; k < m; k++) sum += r->kl_rows[k];
        }
    }
    if (kl) *kl = sum / (double)r->n_pos;
    return TN_OK;
}

TernaryError fit_measure_bytes(const FitMeasureSource *s, size_t *bytes) {
    const Config *cfg = s->cfg;
    size_t n_pos, p, x;
    if (s->n_chunks < 1 || s->n_ctx < 1 || tn_size_mul_overflow((size_t)s->n_chunks,
                                                                (size_t)s->n_ctx, &n_pos) ||
        n_pos > (size_t)INT32_MAX ||
        tn_size_mul3(n_pos, (size_t)cfg->vocab_size, sizeof(float), &p) ||
        tn_size_mul4((size_t)cfg->n_layers, n_pos, (size_t)cfg->dim, sizeof(float), &x) ||
        p > SIZE_MAX - x)
        return TN_ERR_INVALID_ARGS;
    *bytes = p + x;
    return TN_OK;
}

static TernaryError run_init(FmRun *r, const FitMeasureSource *s, ThreadPool *tp) {
    memset(r, 0, sizeof(*r));
    r->src = s;
    const Config *cfg = s->cfg;
    const int L = cfg->n_layers, dim = cfg->dim, V = cfg->vocab_size;
    size_t bytes = 0;
    TernaryError e = fit_measure_bytes(s, &bytes);
    if (e != TN_OK) return e;
    r->n_pos = s->n_chunks * s->n_ctx;
    r->x_in = calloc((size_t)L, sizeof(float *));
    r->p = malloc(sizeof(float) * (size_t)r->n_pos * (size_t)V);
    r->c = malloc(sizeof(double) * (size_t)r->n_pos);
    r->s = malloc(sizeof(double) * (size_t)r->n_pos);
    r->logits = malloc(sizeof(float) * (size_t)FM_ROWS * (size_t)V);
    if (!r->x_in || !r->p || !r->c || !r->s || !r->logits) return TN_ERR_OOM;
    for (int l = 0; l < L; l++) {
        r->x_in[l] = malloc(sizeof(float) * (size_t)r->n_pos * (size_t)dim);
        if (!r->x_in[l]) return TN_ERR_OOM;
    }
    if (spec_batch_scratch_alloc(&r->sb, cfg, FM_ROWS) != TN_OK) return TN_ERR_OOM;
    run_state_kv_reserve(s->s, cfg, s->n_ctx);
    /* MoE: the reference pass records each position's experts. The passes
     * run on this thread (the router selects per row on the caller's
     * thread), so a thread-local context reaches them. */
    if (s->mc && s->mc->is_moe) {
        MoERouteFix *f = &r->fix;
        f->top_k = s->mc->num_experts_per_tok;
        f->rows_total = r->n_pos;
        f->n_slots = (long long)L * r->n_pos;
        f->ids = malloc(sizeof(int) * (size_t)f->n_slots * (size_t)f->top_k);
        if (!f->ids) return TN_ERR_OOM;
        for (long long i = 0; i < f->n_slots * f->top_k; i++) f->ids[i] = -1;
        f->mode = MOE_ROUTE_RECORD;
        moe_route_fix_set(f);
    }
    e = run_all(r, 0, 1, tp, NULL);
    r->fix.mode = MOE_ROUTE_REPLAY;
    if (e != TN_OK) return e;
    /* The floor: the whole model again with nothing quantized.  0 when the
     * forward pass gives the same bits a second time (it does on the CPU);
     * subtracted from every measurement otherwise, as LookAtMyQuant does. */
    r->kl_rows = malloc(sizeof(double) * FM_ROWS);
    if (!r->kl_rows) return TN_ERR_OOM;
    return run_all(r, 0, 0, tp, &r->floor);
}

/* ── Swapping one tensor ─────────────────────────────────────────────── */

/* Where a tensor lives in the loaded weights: a projection field and its
 * type, or a stacked expert tensor's per-expert pointers. */
typedef struct {
    tn_i8 **field;      /* projection: &w->wq[l] ... */
    int *wtype;         /* its WEIGHT_TYPE_* */
    tn_i8 **experts;    /* stacked experts: w->moe_w1[l] ... (num_experts pointers) */
    int *etype;         /* the layer's GGUF type slot for them */
    int layer;
} FmSlot;

static int slot_of(TransformerWeights *w, const MoEConfig *mc, const char *name, FmSlot *out) {
    int l = -1, off = 0;
    memset(out, 0, sizeof(*out));
    if (sscanf(name, "blk.%d.%n", &l, &off) != 1 || off == 0 || l < 0) return -1;
    const char *r = name + off;
    out->layer = l;
    static const struct {
        const char *name;
        size_t field, type;
    } proj[] = {
        { "attn_q.weight", offsetof(TransformerWeights, wq), offsetof(TransformerWeights, wq_type) },
        { "attn_k.weight", offsetof(TransformerWeights, wk), offsetof(TransformerWeights, wk_type) },
        { "attn_v.weight", offsetof(TransformerWeights, wv), offsetof(TransformerWeights, wv_type) },
        { "attn_output.weight", offsetof(TransformerWeights, wo), offsetof(TransformerWeights, wo_type) },
        { "ffn_gate.weight", offsetof(TransformerWeights, w1), offsetof(TransformerWeights, w1_type) },
        { "ffn_down.weight", offsetof(TransformerWeights, w2), offsetof(TransformerWeights, w2_type) },
        { "ffn_up.weight", offsetof(TransformerWeights, w3), offsetof(TransformerWeights, w3_type) },
    };
    for (size_t i = 0; i < sizeof(proj) / sizeof(proj[0]); i++) {
        if (strcmp(r, proj[i].name) != 0) continue;
        tn_i8 **f = *(tn_i8 ***)((char *)w + proj[i].field);
        int *t = *(int **)((char *)w + proj[i].type);
        if (!f || !t) return -1;
        out->field = &f[l];
        out->wtype = &t[l];
        return 0;
    }
    if (!mc || !mc->is_moe || !w->has_expert_quant) return -1;
    if (strcmp(r, "ffn_gate_exps.weight") == 0) {
        out->experts = w->moe_w1[l];
        out->etype = &w->expert_w13_quant_per_layer[l];
    } else if (strcmp(r, "ffn_up_exps.weight") == 0) {
        out->experts = w->moe_w3[l];
        out->etype = &w->expert_w13_quant_per_layer[l];
    } else if (strcmp(r, "ffn_down_exps.weight") == 0) {
        out->experts = w->moe_w2[l];
        out->etype = &w->expert_w2_quant_per_layer[l];
    } else {
        return -1;
    }
    return 0;
}

/* GGUF type -> the WEIGHT_TYPE_* the dense dispatch reads it as. */
static int weight_type_of(int type) {
    switch (type) {
    case GGUF_TYPE_F32: return WEIGHT_TYPE_F32;
    case GGUF_TYPE_F16: return WEIGHT_TYPE_F16;
    case GGUF_TYPE_BF16: return WEIGHT_TYPE_BF16;
    case GGUF_TYPE_Q4_K: return WEIGHT_TYPE_Q4K;
    case GGUF_TYPE_Q6_K: return WEIGHT_TYPE_Q6K;
    case GGUF_TYPE_Q5_K: return WEIGHT_TYPE_Q5K;
    case GGUF_TYPE_Q3_K: return WEIGHT_TYPE_Q3K;
    case GGUF_TYPE_Q2_K: return WEIGHT_TYPE_Q2K;
    case GGUF_TYPE_IQ4_XS: return WEIGHT_TYPE_IQ4XS;
    case GGUF_TYPE_IQ2_XS: return WEIGHT_TYPE_IQ2XS;
    case GGUF_TYPE_IQ2_S: return WEIGHT_TYPE_IQ2S;
    case GGUF_TYPE_IQ3_XXS: return WEIGHT_TYPE_IQ3XXS;
    case GGUF_TYPE_IQ3_S: return WEIGHT_TYPE_IQ3S;
    case GGUF_TYPE_IQ1_M: return WEIGHT_TYPE_IQ1M;
    case GGUF_TYPE_IQ2_XXS: return WEIGHT_TYPE_IQ2XXS;
    case GGUF_TYPE_IQ1_S: return WEIGHT_TYPE_IQ1S;
    case GGUF_TYPE_IQ4_NL: return WEIGHT_TYPE_IQ4NL;
    case GGUF_TYPE_Q8_0: return WEIGHT_TYPE_Q8_0;
    case GGUF_TYPE_Q5_0: return WEIGHT_TYPE_Q5_0;
    case GGUF_TYPE_Q5_1: return WEIGHT_TYPE_Q5_1;
    case GGUF_TYPE_Q4_0: return WEIGHT_TYPE_Q4_0;
    case GGUF_TYPE_Q4_1: return WEIGHT_TYPE_Q4_1;
    default: return -1;
    }
}

/* One tensor quantized for one option: the bytes the kernel reads. */
typedef struct {
    void *q;            /* K-quant rows, or NULL */
    TrEncoded tr;       /* a trellis code */
    int is_tr;
} FmQuant;

static void quant_free(FmQuant *q) {
    free(q->q);
    if (q->is_tr) tr_encoded_free(&q->tr);
    memset(q, 0, sizeof(*q));
}

/* The source tensor as F32 (malloc'd). */
static float *tensor_f32(const SrcTensor *t, size_t *n) {
    *n = (size_t)(t->dims[0] * t->dims[1] * t->dims[2] * t->dims[3]);
    float *f = malloc(sizeof(float) * *n);
    if (f && gguf_dequant(f, t->data, t->dtype, *n) != 0) {
        free(f);
        return NULL;
    }
    return f;
}

/* Quantizes source tensor t to type as fit_write does: the K-quants with
 * the tensor's importance weights (per expert), a trellis code by
 * tr_encode with requant.c's seed for the tensor's index.  0, or -1. */
static int quantize(const SrcTensor *t, const float *f, int type, const ImatSet *im,
                    size_t index, ThreadPool *tp, FmQuant *q) {
    memset(q, 0, sizeof(*q));
    const int64_t ncol = (int64_t)t->dims[0];
    const int64_t nrow = (int64_t)(t->dims[1] * t->dims[2] * t->dims[3]);
    const int k = qmix_trellis_k(type);
    if (k) {
        if (t->dims[2] > 1) return -1;
        q->is_tr = tr_encode(&q->tr, f, (int)ncol, (int)nrow, k, 0x7e110000u + (uint64_t)index,
                             tp) == TN_OK;
        return q->is_tr ? 0 : -1;
    }
    const size_t row = kq_row_size(type, ncol);
    if (!row) return -1;
    float *w = NULL;
    const ImatEntry *e = im ? imat_find(im, t->name) : NULL;
    const int n_mat = t->dims[2] > 1 ? (int)(t->dims[2] * t->dims[3]) : 1;
    if (e && e->ne0 == ncol && e->n_mat == n_mat) {
        w = malloc(sizeof(float) * (size_t)(ncol * n_mat));
        if (!w) return -1;
        imat_weights(im, e, w);
    }
    q->q = malloc(row * (size_t)nrow);
    KqTensorArgs a = { type, f, q->q, nrow, ncol, n_mat > 1 ? (int64_t)t->dims[1] : 0, w };
    const int ok = q->q && kq_quantize_tensor(&a, tp) == row * (size_t)nrow;
    free(w);
    if (!ok) quant_free(q);
    return ok ? 0 : -1;
}

/* Points the slot at q (type) and returns the old values in *save; restore
 * with swap_back. */
typedef struct {
    tn_i8 *field;
    int wtype, etype;
    tn_i8 **experts; /* copy of the expert pointers */
} FmSave;

static int swap_in(FmSlot *sl, const SrcTensor *t, FmQuant *q, int type, int n_experts,
                   FmSave *save) {
    memset(save, 0, sizeof(*save));
    if (sl->field) {
        const int wt = q->is_tr ? WEIGHT_TYPE_TRELLIS : weight_type_of(type);
        if (wt < 0) return -1;
        save->field = *sl->field;
        save->wtype = *sl->wtype;
        *sl->field = q->is_tr ? (tn_i8 *)(void *)&q->tr.m : (tn_i8 *)q->q;
        *sl->wtype = wt;
        return 0;
    }
    /* Stacked experts: expert e's rows start e x (one expert's bytes) in. */
    const size_t per = kq_row_size(type, (int64_t)t->dims[0]) * (size_t)t->dims[1];
    save->experts = malloc(sizeof(tn_i8 *) * (size_t)n_experts);
    if (!save->experts || q->is_tr || !per) {
        free(save->experts);
        save->experts = NULL;
        return -1;
    }
    memcpy(save->experts, sl->experts, sizeof(tn_i8 *) * (size_t)n_experts);
    save->etype = *sl->etype;
    for (int e = 0; e < n_experts; e++) sl->experts[e] = (tn_i8 *)q->q + (size_t)e * per;
    *sl->etype = type;
    return 0;
}

static void swap_back(FmSlot *sl, FmSave *save, int n_experts) {
    if (sl->field) {
        *sl->field = save->field;
        *sl->wtype = save->wtype;
        return;
    }
    memcpy(sl->experts, save->experts, sizeof(tn_i8 *) * (size_t)n_experts);
    *sl->etype = save->etype;
    free(save->experts);
}

static int find_src(const SrcModel *m, const char *name, SrcTensor *t, size_t *index) {
    for (size_t i = 0; i < src_model_n_tensors(m); i++) {
        src_model_tensor(m, i, t);
        if (strcmp(t->name, name) == 0) {
            *index = i;
            return 0;
        }
    }
    return -1;
}

/* One tensor at one option: quantize, swap in, rerun from its layer, swap
 * back.  For a gate item that carries its layer's up tensor (FitItem.also),
 * both at once, as the plan gives them.  *kl the mean KL. */
static TernaryError measure_option(FmRun *r, const FitItem *x, int type, ThreadPool *tp,
                                   double *kl, double *differ) {
    const FitMeasureSource *s = r->src;
    const int ne = s->mc && s->mc->is_moe ? s->mc->num_experts : 0;
    const char *names[2] = { x->name, x->also };
    FmSlot sl[2];
    FmQuant q[2];
    FmSave sv[2];
    int n = 0, layer = 0;
    TernaryError e = TN_OK;
    memset(q, 0, sizeof(q));
    for (; n < (x->also ? 2 : 1); n++) {
        SrcTensor t;
        size_t index = 0, ne_f = 0;
        float *f = NULL;
        if (slot_of(s->w, s->mc, names[n], &sl[n]) != 0 || find_src(s->src, names[n], &t, &index) != 0 ||
            !(f = tensor_f32(&t, &ne_f))) {
            e = TN_ERR_UNSUPPORTED;
            break;
        }
        const int qr = quantize(&t, f, type, s->im, index, tp, &q[n]);
        free(f);
        if (qr != 0 || swap_in(&sl[n], &t, &q[n], type, ne, &sv[n]) != 0) {
            quant_free(&q[n]);
            e = TN_ERR_UNSUPPORTED;
            break;
        }
        layer = sl[n].layer;
    }
    r->fix.differ = r->fix.chosen = 0;
    if (e == TN_OK) e = run_all(r, layer, 0, tp, kl);
    if (e == TN_OK) *kl = *kl > r->floor ? *kl - r->floor : 0;
    /* MoE: the share of the experts this pass's routers would have chosen
     * that the reference did not (they ran the reference's instead). */
    *differ = r->fix.chosen ? (double)r->fix.differ / (double)r->fix.chosen : -1;
    for (int k = n - 1; k >= 0; k--) {
        swap_back(&sl[k], &sv[k], ne);
        quant_free(&q[k]);
    }
    return e;
}

TernaryError fit_measure_run(const FitMeasureSource *src, const FitItems *it, FitMeasureSet *set,
                             int (*save)(const FitMeasureSet *set, double floor, void *user),
                             FitMeasureProgress progress, void *user, ThreadPool *tp) {
    if (!fit_measure_supported(src)) return TN_ERR_UNSUPPORTED;
    int total = 0, done = 0;
    for (int i = 0; i < it->n; i++)
        total += item_measured(it, &it->items[i]) && !set_has_item(set, it->items[i].name);
    if (total == 0) return TN_OK;
    FmRun r;
    const double t0 = (double)xtc_clock_mono() / 1e9;
    TernaryError e = run_init(&r, src, tp);
    for (int i = 0; e == TN_OK && i < it->n; i++) {
        const FitItem *x = &it->items[i];
        if (!item_measured(it, x) || set_has_item(set, x->name)) continue;
        double kl[FIT_MAX_OPTIONS], differ = -1;
        for (int o = 0; e == TN_OK && o < x->n_opt; o++) {
            kl[o] = 0;
            double d = -1;
            if (x->type[o] != GGUF_TYPE_F16) e = measure_option(&r, x, x->type[o], tp, &kl[o], &d);
            if (d > differ) differ = d;
        }
        for (int o = 0; e == TN_OK && o < x->n_opt; o++)
            if (set_add(set, x->name, x->type[o], kl[o]) != 0) e = TN_ERR_OOM;
        if (e == TN_OK && save && save(set, r.floor, user) != 0) e = TN_ERR_DB_WRITE;
        done++;
        if (e == TN_OK && progress)
            progress(done, total, x->name, (double)xtc_clock_mono() / 1e9 - t0, r.floor, differ,
                     user);
    }
    moe_route_fix_set(NULL);
    run_free(&r, src->cfg->n_layers);
    return e;
}
