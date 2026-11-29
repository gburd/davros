/*
 * engine/host_ffn.c: see engine/host_ffn.h.
 */
#include "engine/host_ffn.h"

#include "core/log.h"
#include "transformer/ffn.h"
#include "transformer/forward.h"

#include <stdlib.h>
#include <string.h>
#include <xtc.h>

/* DvHostFfn.run: layer's FFN over the n rows of x, in place. */
static int host_ffn_run(void *ud, int layer, float *x, int n) {
    HostFfn *h = (HostFfn *)ud;
    if (n < 1 || n > h->max_rows || layer < 0 || layer >= h->cfg->n_layers || !h->layers[layer]) return -1;
    int64_t t0 = xtc_clock_mono();
    size_t bytes = (size_t)n * (size_t)h->cfg->dim * sizeof(float);
    memcpy(h->sb.x, x, bytes);
    TernaryError e = ffn_forward_batch(&h->rs, &h->sb, h->w, h->cfg, h->mc, layer, n, h->tp);
    if (e != TN_OK) {
        DLOG_ERROR("[moe-split] the host FFN of layer {} failed: {}", layer, tn_error_str(e));
        return -1;
    }
    memcpy(x, h->sb.x, bytes);
    h->calls++;
    h->secs += (double)(xtc_clock_mono() - t0) * 1e-9;
    return 0;
}

const char *host_ffn_model_ok(const TransformerWeights *w, const MoEConfig *mc) {
    if (!mc || !mc->is_moe) return "not a routed-expert (MoE) model";
    if (!transformer_forward_multi_supported(w, mc) || moe_is_recurrent(mc))
        return "the model is not served batched";
    if (!w->moe_gate_w) return "no router weights";
    return NULL;
}

int host_ffn_init(HostFfn *h, const Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                  ThreadPool *tp, int max_rows, int n_first) {
    memset(h, 0, sizeof(*h));
    if (!cfg || !w || max_rows < 1 || host_ffn_model_ok(w, mc)) return -1;
    h->cfg = cfg;
    h->w = w;
    h->mc = mc;
    h->tp = tp;
    h->max_rows = max_rows;
    h->layers = (unsigned char *)calloc((size_t)cfg->n_layers, 1);
    /* The one-row RunState is ffn_forward_batch's fallback scratch (a
     * layer whose experts have no fused kernel): no KV is read. */
    if (!h->layers || spec_batch_scratch_alloc(&h->sb, cfg, max_rows) != TN_OK ||
        run_state_alloc_ex(&h->rs, cfg, 1, true) != TN_OK) {
        host_ffn_free(h);
        return -1;
    }
    for (int l = 0; l < cfg->n_layers && l < n_first; l++) h->layers[l] = moe_layer_is_moe(mc, l);
    h->ffn.layers = h->layers;
    h->ffn.run = host_ffn_run;
    h->ffn.ud = h;
    return 0;
}

void host_ffn_free(HostFfn *h) {
    if (!h) return;
    free(h->layers);
    spec_batch_scratch_free(&h->sb);
    if (h->cfg) run_state_free(&h->rs);
    memset(h, 0, sizeof(*h));
}

int host_ffn_count(const HostFfn *h) {
    int n = 0;
    for (int l = 0; h && h->layers && l < h->cfg->n_layers; l++) n += h->layers[l];
    return n;
}
