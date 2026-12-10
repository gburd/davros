#include "speculative/spec_scratch.h"
#include "core/platform.h"
#include "memory/aligned_alloc.h"
#include <stdlib.h>
#include <string.h>

TernaryError spec_batch_scratch_alloc(SpecBatchScratch *sb, const Config *cfg, int n_tokens) {
    memset(sb, 0, sizeof(*sb));
    sb->n_tokens   = n_tokens;
    sb->dim        = cfg->dim;
    sb->hidden_dim = cfg->hidden_dim;
    sb->vocab_size = cfg->vocab_size;

    size_t nt = (size_t)n_tokens;
    size_t dim_count, hidden_count;
    if (tn_size_mul_overflow(nt, (size_t)cfg->dim, &dim_count) ||
        tn_size_mul_overflow(nt, (size_t)cfg->hidden_dim, &hidden_count)) {
        return TN_ERR_OOM;
    }

    sb->x      = (float *)tn_aligned_calloc(dim_count, sizeof(float), TN_SIMD_ALIGN);
    sb->xb     = (float *)tn_aligned_calloc(dim_count, sizeof(float), TN_SIMD_ALIGN);
    sb->xb2    = (float *)tn_aligned_calloc(dim_count, sizeof(float), TN_SIMD_ALIGN);
    sb->hb     = (float *)tn_aligned_calloc(hidden_count, sizeof(float), TN_SIMD_ALIGN);
    sb->hb2    = (float *)tn_aligned_calloc(hidden_count, sizeof(float), TN_SIMD_ALIGN);
    sb->q      = (float *)tn_aligned_calloc(dim_count, sizeof(float), TN_SIMD_ALIGN);
    sb->row_lora = (const struct LoRAWeights **)calloc(nt, sizeof(*sb->row_lora));

    if (!sb->x || !sb->xb || !sb->xb2 || !sb->hb || !sb->hb2 || !sb->q || !sb->row_lora) {
        spec_batch_scratch_free(sb);
        return TN_ERR_OOM;
    }
    return TN_OK;
}

size_t spec_batch_scratch_bytes(const Config *cfg, const MoEConfig *mc, int n_tokens) {
    if (!cfg || n_tokens <= 0) return 0;
    const size_t nt = (size_t)n_tokens, f = sizeof(float);
    /* spec_batch_scratch_alloc: x, xb, xb2 and q of dim floats, hb and hb2
     * of hidden_dim floats a row. */
    size_t bytes = nt * (4 * (size_t)cfg->dim + 2 * (size_t)cfg->hidden_dim) * f;
    /* The wide-head attention (has_qk_norm) mallocs a pass's Q and output
     * rows (n_heads x the layer's head width) and K and V rows (the layer's
     * KV heads x that width): the widest layer's. */
    if (mc && mc->has_qk_norm) {
        const int hd = mc->attn_head_dim > 0 ? mc->attn_head_dim : config_head_dim(cfg);
        size_t widest = 0;
        for (int l = 0; l < cfg->n_layers; l++) {
            const size_t h = (size_t)config_layer_head_dim(cfg, hd, mc->attn_head_dim_swa, l);
            const size_t kv = (size_t)config_layer_kv_heads(cfg, l);
            const size_t w = 2 * (size_t)cfg->n_heads * h + 2 * kv * h;
            if (w > widest) widest = w;
        }
        bytes += nt * widest * f;
    }
    /* Gemma 4's per-layer embeddings: n_layers x ple_dim floats a row. */
    if (cfg->ple_dim > 0) bytes += nt * (size_t)cfg->n_layers * (size_t)cfg->ple_dim * f;
    return bytes;
}

void spec_batch_scratch_free(SpecBatchScratch *sb) {
    if (!sb) return;
    tn_aligned_free(sb->x);
    tn_aligned_free(sb->xb);
    tn_aligned_free(sb->xb2);
    tn_aligned_free(sb->hb);
    tn_aligned_free(sb->hb2);
    tn_aligned_free(sb->q);
    free(sb->row_lora);
    memset(sb, 0, sizeof(*sb));
}
