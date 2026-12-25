/*
 * engine/host_ffn.c: see engine/host_ffn.h.
 */
#include "engine/host_ffn.h"
#include "transformer/moe_ffn.h"

#include "core/log.h"
#include "transformer/ffn.h"
#include "transformer/forward.h"
#include "transformer/gemma4.h"
#include "transformer/moe_stream.h"

#include <stdlib.h>
#include <string.h>
#include <xtc.h>

/* DvHostFfn.run: layer's FFN over the n rows of x, in place. */
static int host_ffn_run(void *ud, int layer, float *x, int n) {
    HostFfn *h = (HostFfn *)ud;
    if (n < 1 || n > h->max_rows || layer < 0 || layer >= h->cfg->n_layers || !h->layers[layer])
        return -1;
    int64_t t0 = xtc_clock_mono();
    size_t bytes = (size_t)n * (size_t)h->cfg->dim * sizeof(float);
    memcpy(h->sb.x, x, bytes);
    TernaryError e = ffn_forward_batch(&h->rs, &h->sb, h->w, h->cfg, h->mc, layer, n, h->tp);
    /* Gemma 4: the layer's output scale after its FFN, as the CPU's forward pass (a MoE
     * model has no per-layer embeddings). */
    if (e == TN_OK && h->w->g4)
        e = gemma4_layer_tail(h->sb.x, NULL, n, layer, h->cfg, h->w->g4, h->tp);
    if (e != TN_OK) {
        DLOG_ERROR("[moe-split] the host FFN of layer {} failed: {}", layer, tn_error_str(e));
        return -1;
    }
    memcpy(x, h->sb.x, bytes);
    h->calls++;
    atomic_fetch_add(&h->busy_ns, (long long)(xtc_clock_mono() - t0));
    return 0;
}

/* DvHostFfn.run_partial: host_ffn_run, leaving the experts with on_dev
 * set to the device and reporting every row's picks. Only the batched
 * rows path reports picks, so a layer it refuses (an expert type with no
 * fused kernel) fails; ffn.partial_ok tells the device which layers it
 * takes, and the device caches experts of those only. */
static int host_ffn_run_partial(void *ud, int layer, float *x, int n, const unsigned char *on_dev,
                                int *pick, float *wgt) {
    HostFfn *h = (HostFfn *)ud;
    if (n < 1 || n > h->max_rows || layer < 0 || layer >= h->cfg->n_layers || !h->layers[layer] ||
        !on_dev || !pick || !wgt)
        return -1;
    int64_t t0 = xtc_clock_mono();
    size_t bytes = (size_t)n * (size_t)h->cfg->dim * sizeof(float);
    memcpy(h->sb.x, x, bytes);
    if (moe_ffn_forward_rows_partial(&h->sb, n, h->w, h->cfg, h->mc, layer, h->tp, on_dev, pick,
                                     wgt) != 0) {
        DLOG_ERROR("[moe-split] the host's part of layer {}'s FFN failed", layer);
        return -1;
    }
    memcpy(x, h->sb.x, bytes);
    h->calls++;
    atomic_fetch_add(&h->busy_ns, (long long)(xtc_clock_mono() - t0));
    return 0;
}

/* DvHostFfn.run_cached (ABI 26): host_ffn_run with on_dev's experts run
 * on the device (dev) while the host runs the others, and every pick
 * summed here in pick order (moe_ffn_forward_rows_ext), so x gets
 * host_ffn_run's bits when the device's arithmetic is the host's. */
typedef struct {
    const DvHostDev *dev;
    const int       *pick;   /* the rows' picks (h->pick), for DvHostRoute.pick */
} CachedRun;

static int cached_launch(void *arg, const TnMoEExtActs *acts, int n_ext, const int *expert,
                         const int *row) {
    const CachedRun *c = (const CachedRun *)arg;
    DvHostRoute dv = { acts->xq, acts->xq_row, n_ext,      expert,
                       row,      c->pick,      acts->x0,   acts->x0_row };
    return c->dev->launch(c->dev->arg, &dv);
}

static const float *cached_wait(void *arg) {
    const CachedRun *c = (const CachedRun *)arg;
    return c->dev->wait(c->dev->arg);
}

static int host_ffn_run_cached(void *ud, int layer, float *x, int n, const unsigned char *on_dev,
                               const DvHostDev *dev) {
    HostFfn *h = (HostFfn *)ud;
    if (n < 1 || n > h->max_rows || layer < 0 || layer >= h->cfg->n_layers || !h->layers[layer] ||
        !on_dev || !dev || !dev->launch || !dev->wait)
        return -1;
    int64_t t0 = xtc_clock_mono();
    size_t bytes = (size_t)n * (size_t)h->cfg->dim * sizeof(float);
    memcpy(h->sb.x, x, bytes);
    /* The picks go to the device with the rows (its hit counts): written
     * by the routing, before the launch. */
    CachedRun c = { dev, h->pick };
    const TnMoEExternal ext = { on_dev, cached_launch, cached_wait, &c, h->shared_used > 0 };
    if (moe_ffn_forward_rows_ext(&h->sb, n, h->w, h->cfg, h->mc, layer, h->tp, &ext, h->pick,
                                 h->wgt) != 0) {
        DLOG_ERROR("[moe-split] the host's part of layer {}'s FFN with the device's experts "
                   "failed", layer);
        return -1;
    }
    memcpy(x, h->sb.x, bytes);
    h->calls++;
    atomic_fetch_add(&h->busy_ns, (long long)(xtc_clock_mono() - t0));
    return 0;
}

/* DvHostFfn.expert_ref: moe_ffn_expert_reference on the layer. */
static int host_ffn_expert_ref(void *ud, int layer, int expert, const float *x, int n, void *xq,
                               float *y) {
    HostFfn *h = (HostFfn *)ud;
    if (layer < 0 || layer >= h->cfg->n_layers || !h->partial_ok[layer]) return -1;
    return moe_ffn_expert_reference(h->w, h->cfg, h->mc, layer, expert, x, n, xq, y);
}

/* DvHostFfn.par: fn over [0, n) on the SIMD pool, one chunk per item
 * (the device's copies are a layer's experts, a few MB each). */
typedef struct { void (*fn)(void *, int, int); void *arg; } ParJob;

static void par_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const ParJob *j = (const ParJob *)arg;
    j->fn(j->arg, start, end);
}

static void host_ffn_par(void *ud, void (*fn)(void *arg, int i0, int i1), void *arg, int n) {
    HostFfn *h = (HostFfn *)ud;
    ParJob j = { fn, arg };
    threadpool_dispatch_chunked(h->tp, par_task, &j, n, 1);
}

/* DvHostFfn.expert_get (--expert-stream): expert e of layer l pinned in
 * the RAM cache, its matrices in mats; the ref is the slot (-1: the
 * mapping served it). Each call pins on its own, so the device's refill
 * threads may ask at once. */
static int host_ffn_expert_get(void *ud, int layer, int expert, const void *mats[3]) {
    HostFfn *h = (HostFfn *)ud;
    ExpertCache *c = moe_stream_cache(h->w);
    ExpertRef ref;
    if (!c || expert_cache_acquire(c, layer, &expert, 1, &ref) != 0) return -2;
    expert_cache_wait(c, layer, &expert, 1, &ref);
    for (int m = 0; m < 3; m++) mats[m] = ref.p[m];
    atomic_fetch_add(&h->stream_gets, 1);
    return ref.slot;
}

/* DvHostFfn.expert_put: unpins what expert_get pinned. */
static void host_ffn_expert_put(void *ud, int slot) {
    HostFfn *h = (HostFfn *)ud;
    ExpertRef ref = { { NULL, NULL, NULL }, slot };
    expert_cache_release(moe_stream_cache(h->w), &ref, 1);
}

/* DAVROS_MOE_STREAM_ROWS (a tuning variable): 0 never streams, N >= 1
 * streams prompt steps of N rows or more, "probe" has the device measure
 * where streaming pays (-1: a count that depends on timing, so for tuning
 * only); unset, or a value that is none of these (warned), the device's
 * fixed count (DV_STREAM_FIXED). */
static int stream_rows_env(void) {
    const char *sr = getenv("DAVROS_MOE_STREAM_ROWS");
    if (!sr || !*sr) return DV_STREAM_FIXED;
    if (strcmp(sr, "probe") == 0) return -1;
    char *end = NULL;
    long v = strtol(sr, &end, 10);
    if (end == sr || *end != '\0' || v < 0 || v > 1000000) {
        DLOG_WARN("[moe-split] DAVROS_MOE_STREAM_ROWS={} is not a row count (0 or more) or "
                  "\"probe\"; the device's fixed count", sr);
        return DV_STREAM_FIXED;
    }
    return (int)v;
}

const char *host_ffn_model_ok(const TransformerWeights *w, const MoEConfig *mc) {
    if (!mc || !mc->is_moe) return "not a routed-expert (MoE) model";
    /* Qwen3.5/3.6's and Qwen4's state lives in their linear attention: the
     * FFN the host runs keeps none. */
    if (!transformer_forward_multi_supported(w, mc) ||
        (moe_is_recurrent(mc) && (mc->is_ssm || mc->is_nemotron_h || mc->is_rwkv7)))
        return "the model is not served batched";
    if (!w->moe_gate_w) return "no router weights";
    return NULL;
}

/* host_ffn_init and host_ffn_init_mask: the layers from mask when it is
 * not NULL, else the first n_first. */
static int init_layers(HostFfn *h, const Config *cfg, const TransformerWeights *w,
                       const MoEConfig *mc, ThreadPool *tp, int max_rows, int n_first,
                       const unsigned char *mask) {
    memset(h, 0, sizeof(*h));
    if (!cfg || !w || max_rows < 1 || host_ffn_model_ok(w, mc)) return -1;
    h->cfg = cfg;
    h->w = w;
    h->mc = mc;
    h->tp = tp;
    h->max_rows = max_rows;
    h->layers = (unsigned char *)calloc((size_t)cfg->n_layers, 1);
    h->partial_ok = (unsigned char *)calloc((size_t)cfg->n_layers, 1);
    const size_t picks = (size_t)max_rows * (size_t)(mc->num_experts_per_tok > 0
                                                     ? mc->num_experts_per_tok : 1);
    h->pick = (int *)malloc(picks * sizeof(int));
    h->wgt = (float *)malloc(picks * sizeof(float));
    /* The one-row RunState is ffn_forward_batch's fallback scratch (a
     * layer whose experts have no fused kernel): no KV is read. */
    if (!h->layers || !h->partial_ok || !h->pick || !h->wgt ||
        spec_batch_scratch_alloc(&h->sb, cfg, max_rows) != TN_OK ||
        run_state_alloc_ex(&h->rs, cfg, 1, true) != TN_OK) {
        host_ffn_free(h);
        return -1;
    }
    for (int l = 0; l < cfg->n_layers; l++)
    {
        h->layers[l] = (mask ? mask[l] != 0 : l < n_first) && moe_layer_is_moe(mc, l);
        /* Gemma 4's experts run beside its dense branch (gemma4_moe_ffn), which has no
         * partial run. */
        h->partial_ok[l] = h->layers[l] && !w->g4 && moe_ffn_rows_partial_ok(w, cfg, mc, l);
    }
    h->ffn.layers = h->layers;
    h->ffn.run = host_ffn_run;
    h->ffn.ud = h;
    h->ffn.par = host_ffn_par;
    /* --expert-stream: a streamed prompt step would copy every expert of
     * a layer from the mapping, past the RAM cache the host reads. */
    h->stream_rows = moe_stream_cache(w) ? 0 : stream_rows_env();
    h->stream_asked = h->stream_rows;
    h->ffn.stream_rows = &h->stream_rows;
    h->groups_rows = -1;
    h->ffn.groups_rows = &h->groups_rows;
    h->ffn.run_partial = host_ffn_run_partial;
    h->ffn.partial_ok = h->partial_ok;
    h->ffn.run_cached = host_ffn_run_cached;
    h->ffn.expert_ref = host_ffn_expert_ref;
    h->ffn.shared_used = &h->shared_used;
    if (moe_stream_cache(w)) {
        h->ffn.expert_get = host_ffn_expert_get;
        h->ffn.expert_put = host_ffn_expert_put;
    }
    return 0;
}

int host_ffn_init(HostFfn *h, const Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                  ThreadPool *tp, int max_rows, int n_first) {
    return init_layers(h, cfg, w, mc, tp, max_rows, n_first, NULL);
}

int host_ffn_init_mask(HostFfn *h, const Config *cfg, const TransformerWeights *w,
                       const MoEConfig *mc, ThreadPool *tp, int max_rows,
                       const unsigned char *layers) {
    if (!layers) return -1;
    return init_layers(h, cfg, w, mc, tp, max_rows, 0, layers);
}

void host_ffn_free(HostFfn *h) {
    if (!h) return;
    free(h->layers);
    free(h->partial_ok);
    free(h->pick);
    free(h->wgt);
    spec_batch_scratch_free(&h->sb);
    if (h->cfg) run_state_free(&h->rs);
    memset(h, 0, sizeof(*h));
}

int host_ffn_count(const HostFfn *h) {
    int n = 0;
    for (int l = 0; h && h->layers && l < h->cfg->n_layers; l++) n += h->layers[l];
    return n;
}
