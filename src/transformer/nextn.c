/*
 * nextn.c: a DeepSeek-V3 / GLM nextn (MTP) layer as a draft (transformer/nextn.h), as llama.cpp's
 * deepseek2.cpp graph_mtp (279ba5e94) builds it.
 */
#include "transformer/nextn.h"

#include "memory/thread_buf.h"
#include "math/simd_dispatch.h"
#include "transformer/dense_matmul_dispatch.h"
#include "transformer/forward.h"

#include <string.h>

/* [n][2 * dim] of one call: each row's [enorm(e) | hnorm(h)]. */
static TN_THREAD_LOCAL TnThreadBuf s_nextn_buf;
static TN_THREAD_LOCAL TnThreadBuf s_nextn_all;   /* [n] ones: every row's hidden */

TernaryError nextn_rows(const int *tokens, const float *h_in, float *h_out,
                        RunState *const *states, const int *pos_arr, int n, SpecBatchScratch *sb,
                        const Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                        ThreadPool *tp, float *logits) {
    const struct NextnWeights *nx = w ? w->nextn : NULL;
    if (!nx || !tokens || !h_in || !h_out || !logits || n <= 0 || !sb || n > sb->n_tokens ||
        cfg->n_layers != 1)
        return TN_ERR_INVALID_ARGS;
    const int dim = cfg->dim;
    const float eps = cfg->rms_norm_eps;
    for (int k = 0; k < n; k++)
        if (tokens[k] < 0 || tokens[k] >= cfg->vocab_size) return TN_ERR_INVALID_ARGS;

    /* Step 1: each row's embedding and h, RMS-normed with their own weights,
     * side by side. */
    float *eh = (float *)tn_thread_buf(&s_nextn_buf, (size_t)n * 2 * (size_t)dim * sizeof(float));
    if (!eh) return TN_ERR_OOM;
    for (int k = 0; k < n; k++) {
        float *row = eh + (size_t)k * 2 * dim;
        transformer_embed_token(row, tokens[k], cfg, w);
        tn_rmsnorm(row, row, nx->enorm, dim, eps);
        tn_rmsnorm(row + dim, h_in + (size_t)k * dim, nx->hnorm, dim, eps);
    }

    /* Step 2: eh_proj into the layer's input rows, then the layer and the
     * head, which hands out each row's final-normed hidden (the next draft
     * step's h). */
    tn_dense_matmul_dispatch_batch(sb->x, eh, nx->eh, nx->eh_type, 2 * dim, dim, n, tp);
    unsigned char *all = (unsigned char *)tn_thread_buf(&s_nextn_all, (size_t)n);
    if (!all) return TN_ERR_OOM;
    memset(all, 1, (size_t)n);
    const unsigned char *rh = sb->row_hidden;
    float *ho = sb->hidden_out;
    sb->row_hidden = all;
    sb->hidden_out = h_out;
    TernaryError e = transformer_forward_layers(NULL, sb->x, pos_arr, states, n, 0, 1, 1, NULL,
                                                cfg, w, sb, mc, tp, logits);
    sb->row_hidden = rh;
    sb->hidden_out = ho;
    return e;
}
