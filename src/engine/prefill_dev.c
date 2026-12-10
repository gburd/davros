/*
 * engine/prefill_dev.c: a prefill device beside the CPU. See
 * engine/prefill_dev.h.
 */
#include "engine/prefill_dev.h"

#include "transformer/forward.h"

#include <xtc.h>

#include <math.h>
#include <stdlib.h>
#include <string.h>

const char *prefill_dev_supported(const RunState *s) {
    if (!s || !s->key_cache || !s->value_cache) return "no F32 KV cache (--kv-type i8/i4 is not supported)";
    if (s->kv_type != 0) return "a quantized KV cache (--kv-type i8/i4) is not supported";
    return NULL;
}

/* Layer l's K (v 0) or V of positions [0, pos0) into out [n_kv][stride][hd]. */
static void kv_get(void *ud, int l, int v, float *out, int stride) {
    const PrefillDevRun *k = (const PrefillDevRun *)ud;
    const float *src = v ? k->s->value_cache : k->s->key_cache;
    for (int h = 0; h < k->n_kv; h++)
        for (int p = 0; p < k->pos0; p++)
            memcpy(out + ((size_t)h * stride + p) * k->hd, src + kv_row(k->s, l, h, p, k->n_kv) * k->hd,
                   (size_t)k->hd * sizeof(float));
}

/* Layer l's K or V of the chunk's rows from src [n_kv][stride][hd]. */
static void kv_put(void *ud, int l, int v, const float *src, int stride) {
    const PrefillDevRun *k = (const PrefillDevRun *)ud;
    float *dst = v ? k->s->value_cache : k->s->key_cache;
    for (int h = 0; h < k->n_kv; h++)
        for (int r = 0; r < k->n; r++)
            memcpy(dst + kv_row(k->s, l, h, k->pos0 + r, k->n_kv) * k->hd,
                   src + ((size_t)h * stride + r) * k->hd, (size_t)k->hd * sizeof(float));
}

/* The wait prefill_dev_begin hands its caller in place of the module's:
 * the module's, with the times of its first call and of its completion. */
static int run_wait(void *arg, int64_t timeout_ns) {
    PrefillDevRun *run = (PrefillDevRun *)arg;
    if (run->tw == 0.0) run->tw = (double)xtc_clock_mono() * 1e-9;
    int rc = run->wfn(run->warg, timeout_ns);
    if (rc == 0) run->td = (double)xtc_clock_mono() * 1e-9;
    return rc;
}

int prefill_dev_begin(PrefillDevRun *run, const DvBackendOps *ops, DvPart *p, RunState *s,
                      const int *tokens, int n, int pos0, const Config *cfg,
                      const TransformerWeights *w, DvFence *f) {
    if (!run || !ops || !dv_op_has(ops, prefill_begin) || !dv_op_has(ops, prefill_end) || !p || !s ||
        !tokens || n < 1 || pos0 < 0 || pos0 + n > s->max_seq_len || prefill_dev_supported(s))
        return -1;
    /* Step 1: the rows' embeddings, as the CPU's forward pass makes them. */
    const int dim = cfg->dim;
    float *x = (float *)malloc((size_t)n * dim * sizeof(float));
    if (!x) return -1;
    for (int r = 0; r < n; r++) {
        if (tokens[r] < 0 || tokens[r] >= cfg->vocab_size) memset(x + (size_t)r * dim, 0, (size_t)dim * sizeof(float));
        else transformer_embed_token(x + (size_t)r * dim, tokens[r], cfg, w);
    }
    /* Step 2: the device copies its inputs (the past KV through kv_get) now. */
    PrefillDevRun r0 = { ops, p, s, pos0, n, cfg->n_kv_heads, cfg->dim / cfg->n_heads, dim,
                         0.0, 0.0, 0, NULL, NULL, 0.0, 0.0 };
    *run = r0;
    run->t0 = (double)xtc_clock_mono() * 1e-9;
    DvPrefill pf = { n, pos0, x, kv_get, kv_put, run };
    int rc = dv_part_prefill_begin(ops, p, &pf, f);
    free(x);
    if (rc == 0 && f->fn) {
        run->wfn = f->fn;
        run->warg = f->arg;
        f->fn = run_wait;
        f->arg = run;
    }
    return rc;
}

int prefill_dev_end(PrefillDevRun *run, const Config *cfg, const TransformerWeights *w,
                    SpecBatchScratch *sb, ThreadPool *tp, float *logits) {
    double tw = (double)xtc_clock_mono() * 1e-9;
    const float *h = run->ops->prefill_end(run->p);
    run->t1 = (double)xtc_clock_mono() * 1e-9;
    /* A wait the caller ran: the chunk was done when it returned, and the
     * caller's own work ended at its first call. */
    if (run->td > 0.0) {
        tw = run->tw;
        run->t1 = run->td;
    }
    /* The span t0 .. t1 is the device's chunk (and its KV copy) when the
     * caller's rows took less than half of it; longer, and the device may
     * have finished long before it was collected. */
    run->exact = tw - run->t0 <= 0.5 * (run->t1 - run->t0);
    if (!h) return -1;
    if (!logits) return 0;
    if (!sb || sb->n_tokens < 1) return -1;
    /* The head for the last row with the CPU's kernels: the batched
     * forward over no layers runs only the final norm and the classifier. */
    Config head = *cfg;
    head.n_layers = 0;
    int pos = run->pos0 + run->n - 1;
    RunState *st = run->s;
    TernaryError e = transformer_forward_multi_rows(NULL, h + (size_t)(run->n - 1) * run->dim, &pos, &st, 1, 1,
                                                    NULL, &head, w, sb, NULL, tp, logits);
    return e == TN_OK ? 0 : -1;
}

int prefill_dev_floor(double dev_s, double cpu_w, double cpu_r, int lo, int hi) {
    if (!(dev_s > 0) || !(cpu_r > 0) || lo < 1 || hi < lo) return 0;
    const double k = (dev_s - cpu_w) / cpu_r;
    return k <= lo ? lo : k >= hi ? hi : (int)ceil(k);
}

int prefill_dev_off(double dev_s, double cpu_s, int off) {
    if (!(dev_s > 0) || !(cpu_s > 0)) return off;
    if (!off) return dev_s > PREFILL_OFF_MARGIN * cpu_s;
    return dev_s > cpu_s;
}

double prefill_dev_cost(double est, double s, int exact) {
    if (!(s > 0)) return est;
    if (exact) return est > 0 ? 0.7 * est + 0.3 * s : s;
    return est > 0 && s < est ? 0.7 * est + 0.3 * s : est;
}
