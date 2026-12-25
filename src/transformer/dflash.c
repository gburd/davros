/*
 * dflash.c: a DFlash block-diffusion draft (transformer/dflash.h), as llama.cpp's
 * src/models/dflash.cpp (v1.1.1) builds it for a draft without DFlash 2's or
 * DSpark's heads.
 */
#include "transformer/dflash.h"

#include "math/rope.h"
#include "math/simd_dispatch.h"
#include "memory/thread_buf.h"
#include "sampling/sampling.h"
#include "transformer/dense_matmul_dispatch.h"
#include "transformer/forward.h"

#include <string.h>

/* [n][dim] of one call: the context rows; [n][kv_width] K and V. */
static TN_THREAD_LOCAL TnThreadBuf s_df_ctx, s_df_k, s_df_v;
/* A block pass's rows: tokens, positions, states, attention ends, wanted. */
static TN_THREAD_LOCAL TnThreadBuf s_df_rows;

void dflash_bind(TransformerWeights *out, const TransformerWeights *draft,
                 const TransformerWeights *target) {
    *out = *draft;
    out->token_embedding_table = target->token_embedding_table;
    out->embd_f32 = target->embd_f32;
    out->embd_raw = target->embd_raw;
    out->embd_raw_type = target->embd_raw_type;
    out->wcls = target->wcls;
    out->wcls_raw = target->wcls_raw;
    out->wcls_raw_type = target->wcls_raw_type;
    out->wcls_i8 = target->wcls_i8;
    out->wcls_i8_scales = target->wcls_i8_scales;
    out->wcls_i4 = target->wcls_i4;
    out->wcls_i4_scales = target->wcls_i4_scales;
    out->wcls_is_ternary = target->wcls_is_ternary;
    out->wcls_scale = target->wcls_scale;
    out->wcls_b = target->wcls_b;
}

const char *dflash_check(const Config *dc, const TransformerWeights *dw, const Config *tc) {
    const struct DflashWeights *d = dw ? dw->dflash : NULL;
    if (!d) return "not a DFlash draft";
    if (dc->vocab_size != tc->vocab_size) return "its vocabulary is not the model's";
    for (int j = 0; j < d->n_taps; j++)
        if (d->tap_layer[j] >= tc->n_layers) return "it reads a layer the model does not have";
    if (d->target_dim != tc->dim) return "its input projection does not take the model's width";
    return NULL;
}

void dflash_context_copy(RunState *dst, const RunState *src, int n, const Config *cfg) {
    /* inject_layer's layout: [layer][kv head][max_seq_len][head_dim]. */
    const size_t hd = (size_t)src->qwen3moe_head_dim, rows = (size_t)n * hd;
    for (int l = 0; l < cfg->n_layers; l++)
        for (int h = 0; h < cfg->n_kv_heads; h++) {
            const size_t at = (size_t)h * (size_t)src->max_seq_len * hd;
            memcpy(dst->qwen3moe_key_cache[l] + at, src->qwen3moe_key_cache[l] + at,
                   rows * sizeof(float));
            memcpy(dst->qwen3moe_value_cache[l] + at, src->qwen3moe_value_cache[l] + at,
                   rows * sizeof(float));
        }
}

/* Layer l's K and V rows of n context rows (ctx [n][dim]) into each row's
 * cache at its position: K normed per head and rotated, V as projected. */
static void inject_layer(const float *ctx, float *kb, float *vb, const int *pos_arr,
                         RunState *const *states, int n, int l, int hd, const Config *cfg,
                         const TransformerWeights *w, ThreadPool *tp) {
    const int dim = cfg->dim, nkv = cfg->n_kv_heads;
    const int kvw = nkv * hd;
    tn_dense_matmul_dispatch_batch(kb, ctx, w->wk[l], w->wk_type[l], dim, kvw, n, tp);
    if (w->wv[l]) tn_dense_matmul_dispatch_batch(vb, ctx, w->wv[l], w->wv_type[l], dim, kvw, n, tp);
    else memcpy(vb, kb, (size_t)n * kvw * sizeof(float));
    const float *kn = w->qwen3moe_attn_k_norm ? w->qwen3moe_attn_k_norm[l] : NULL;
    const float corr[2] = { 0.0f, 0.0f };
    for (int k = 0; k < n; k++) {
        RunState *s = states[k];
        float *kr = kb + (size_t)k * kvw, *vr = vb + (size_t)k * kvw;
        for (int h = 0; kn && h < nkv; h++)
            tn_rmsnorm(kr + (size_t)h * hd, kr + (size_t)h * hd, kn, hd, cfg->rms_norm_eps);
        apply_rope_ex(NULL, kr, s->qwen3moe_rope_freq, hd, pos_arr[k], 0, nkv, 1.0f, 0.0f, 1.0f,
                      corr, cfg->rope_layout);
        const int p = sw_map_position(&s->sw, pos_arr[k]);
        for (int h = 0; h < nkv; h++) {
            const size_t at = ((size_t)h * (size_t)s->max_seq_len + (size_t)p) * hd;
            memcpy(s->qwen3moe_key_cache[l] + at, kr + (size_t)h * hd,
                   (size_t)hd * sizeof(float));
            memcpy(s->qwen3moe_value_cache[l] + at, vr + (size_t)h * hd,
                   (size_t)hd * sizeof(float));
        }
    }
}

TernaryError dflash_inject(const float *taps, int tdim, const int *pos_arr,
                           RunState *const *states, int n, SpecBatchScratch *sb,
                           const Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                           ThreadPool *tp) {
    const struct DflashWeights *d = w ? w->dflash : NULL;
    if (!d || !taps || n <= 0 || !sb || n > sb->n_tokens || tdim <= 0 || !mc ||
        mc->attn_head_dim <= 0)
        return TN_ERR_INVALID_ARGS;
    const int dim = cfg->dim, hd = mc->attn_head_dim, kvw = cfg->n_kv_heads * hd;
    float *ctx = (float *)tn_thread_buf(&s_df_ctx, (size_t)n * dim * sizeof(float));
    float *kb = (float *)tn_thread_buf(&s_df_k, (size_t)n * kvw * sizeof(float));
    float *vb = (float *)tn_thread_buf(&s_df_v, (size_t)n * kvw * sizeof(float));
    if (!ctx || !kb || !vb) return TN_ERR_OOM;
    for (int k = 0; k < n; k++)
        if (pos_arr[k] < 0 || pos_arr[k] >= states[k]->max_seq_len) return TN_ERR_INVALID_ARGS;

    /* Step 1: the taps side by side through fc, then its norm. */
    tn_dense_matmul_dispatch_batch(ctx, taps, d->fc, d->fc_type, d->n_taps * tdim, dim, n, tp);
    for (int k = 0; k < n; k++)
        tn_rmsnorm(ctx + (size_t)k * dim, ctx + (size_t)k * dim, d->fc_norm, dim,
                   cfg->rms_norm_eps);

    /* Step 2: every layer's K and V of the one context vector. */
    for (int l = 0; l < cfg->n_layers; l++)
        inject_layer(ctx, kb, vb, pos_arr, states, n, l, hd, cfg, w, tp);
    return TN_OK;
}

TernaryError dflash_propose(const int *anchor, const int *pos0, const int *want,
                            RunState *const *states, int n_blocks, SpecBatchScratch *sb,
                            const Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                            ThreadPool *tp, float *logits, int *drafts) {
    const struct DflashWeights *d = w ? w->dflash : NULL;
    if (!d || !anchor || !pos0 || !want || !states || n_blocks <= 0 || !sb || !logits || !drafts)
        return TN_ERR_INVALID_ARGS;
    const int bs = d->block_size, n = n_blocks * bs;
    if (n > sb->n_tokens) return TN_ERR_INVALID_ARGS;
    const size_t per = sizeof(int) * 3 + sizeof(RunState *) + 1;
    char *buf = (char *)tn_thread_buf(&s_df_rows, (size_t)n * per);
    if (!buf) return TN_ERR_OOM;
    RunState **st = (RunState **)(void *)buf;
    int *tok = (int *)(void *)(st + n), *pos = tok + n, *end = pos + n;
    unsigned char *wl = (unsigned char *)(end + n);

    /* Step 1: block b's rows are its anchor, then masks; every row reads
     * the whole block unless the draft attends causally. Rows 1 .. want[b]
     * want logits. */
    for (int b = 0; b < n_blocks; b++)
        for (int j = 0; j < bs; j++) {
            const int r = b * bs + j;
            tok[r] = j == 0 ? anchor[b] : d->mask_token;
            pos[r] = pos0[b] + j;
            st[r] = states[b];
            end[r] = d->causal ? pos[r] + 1 : pos0[b] + bs;
            wl[r] = j >= 1 && j <= want[b];
        }

    /* Step 2: the stack over the rows, then the head on the wanted rows. */
    sb->attn_end = end;
    TernaryError e = transformer_forward_layers(tok, NULL, pos, st, n, 0, cfg->n_layers, 1, wl,
                                                cfg, w, sb, mc, tp, logits);
    sb->attn_end = NULL;
    if (e != TN_OK) return e;
    for (int b = 0, o = 0; b < n_blocks; b++)
        for (int j = 0; j < want[b]; j++, o++)
            drafts[b * (bs - 1) + j] = sample_argmax(logits + (size_t)o * cfg->vocab_size,
                                                     cfg->vocab_size);
    return TN_OK;
}
