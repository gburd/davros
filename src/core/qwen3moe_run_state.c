/**
 * qwen3moe_run_state.c
 *
 * Allocates the per-layer KV cache and RoPE frequency table for Qwen3-MoE
 * models (e.g. Qwen3-30B-A3B). Every layer uses the same plain-GQA +
 * QK-norm attention shape (see qwen3moe_attention.c) with head_dim
 * independent of dim/n_heads — reusing RunState's generic key_cache/
 * value_cache/rope_freq, which assume config_head_dim()==dim/n_heads,
 * would silently corrupt every layer. Same class of bug mla_run_state.c
 * and qwen35_run_state.c already document and fix for their own
 * independent head-dim cases.
 */

#include "core/run_state.h"
#include "transformer/mamba.h"
#include "math/rope.h"
#include "memory/aligned_alloc.h"
#include <stdlib.h>
#include <string.h>

TernaryError qwen3moe_run_state_alloc(RunState *s, const Config *cfg,
                                       const MoEConfig *mc, int max_seq_len) {
    return qwen3moe_run_state_alloc_ex(s, cfg, mc, max_seq_len, 1);
}

TernaryError qwen3moe_run_state_alloc_ex(RunState *s, const Config *cfg, const MoEConfig *mc,
                                         int max_seq_len, int with_kv) {
    return qwen3moe_run_state_alloc_layers(s, cfg, mc, max_seq_len, 0, with_kv ? cfg->n_layers : 0);
}

TernaryError qwen3moe_run_state_alloc_layers(RunState *s, const Config *cfg, const MoEConfig *mc,
                                             int max_seq_len, int l0, int l1) {
    if (!mc || !mc->has_qk_norm) return TN_OK; /* not this arch — no-op */

    /* s->key_cache/value_cache should already be NULL here: main.c calls
     * run_state_alloc_ex(..., skip_kv_cache=mc->has_qk_norm) precisely so
     * the *generic* key_cache/value_cache (sized with
     * config_head_dim(cfg)==dim/n_heads — wrong head_dim for this arch,
     * and never read by qwen3moe_attention.c, which uses
     * qwen3moe_key_cache/qwen3moe_value_cache below instead) is never
     * allocated at all. This free is a defensive no-op if that invariant is
     * ever violated — mirrors q35_run_state_alloc's identical comment. */
    tn_aligned_free(s->key_cache);   s->key_cache   = NULL;
    tn_aligned_free(s->value_cache); s->value_cache = NULL;

    int n_layers = cfg->n_layers;
    int n_kv_h   = cfg->n_kv_heads;
    int head_dim = mc->attn_head_dim;

    if (n_layers <= 0 || n_kv_h <= 0 || head_dim <= 0 || max_seq_len <= 0 || l0 < 0 || l1 < l0 ||
        l1 > n_layers)
        return TN_ERR_INVALID_WEIGHTS;
    s->qwen3moe_head_dim = head_dim;
    s->qwen3moe_head_dim_swa = mc->attn_head_dim_swa;

    /* The KV, unless a paged slot keeps it in the batch core's pool. Each
     * layer holds its own KV heads at its own head width (Gemma 4's global
     * layers have fewer heads, its sliding layers narrower ones). */
    if (l1 > l0) {
        float **kc = (float **)calloc((size_t)n_layers, sizeof(float *));
        float **vc = (float **)calloc((size_t)n_layers, sizeof(float *));
        if (!kc || !vc) { free(kc); free(vc); return TN_ERR_OOM; }
        s->qwen3moe_key_cache   = kc;
        s->qwen3moe_value_cache = vc;

        /* A Gemma 4 layer that reads an earlier layer's KV has none. */
        for (int l = l0; l < l1; l++) {
            if (config_kv_source(cfg, l) != l) continue;
            const int hd_l = config_layer_head_dim(cfg, head_dim, mc->attn_head_dim_swa, l);
            const size_t kv_elems = (size_t)config_layer_kv_heads(cfg, l) *
                                    (size_t)max_seq_len * (size_t)hd_l;
            kc[l] = (float *)tn_aligned_calloc(kv_elems, sizeof(float), 64);
            vc[l] = (float *)tn_aligned_calloc(kv_elems, sizeof(float), 64);
            if (!kc[l] || !vc[l]) { qwen3moe_run_state_free(s, cfg); return TN_ERR_OOM; }
        }
    }

    /* One token's Q, K, V and head outputs (qwen3moe_attention_forward). */
    size_t q_width  = (size_t)cfg->n_heads * (size_t)head_dim;
    size_t kv_width = (size_t)n_kv_h * (size_t)head_dim;
    s->qwen3moe_q        = (float *)tn_aligned_calloc(q_width,  sizeof(float), 64);
    s->qwen3moe_k        = (float *)tn_aligned_calloc(kv_width, sizeof(float), 64);
    s->qwen3moe_v        = (float *)tn_aligned_calloc(kv_width, sizeof(float), 64);
    s->qwen3moe_attn_out = (float *)tn_aligned_calloc(q_width,  sizeof(float), 64);
    if (!s->qwen3moe_q || !s->qwen3moe_k || !s->qwen3moe_v || !s->qwen3moe_attn_out) {
        qwen3moe_run_state_free(s, cfg);
        return TN_ERR_OOM;
    }

    /* Partial rotary (Config.rope_dim, Phi-3): the table covers the rotated
     * dims only, with their own exponent base. LongRoPE factors: the long
     * set once this state's context passes the original one (llama.cpp
     * get_rope_factors), the short set (rope_freq_factors) otherwise. */
    int rot = cfg->rope_dim > 0 ? cfg->rope_dim : head_dim;
    int freq_len = rot / 2;
    s->qwen3moe_rope_freq = (float *)tn_aligned_calloc((size_t)freq_len, sizeof(float), 64);
    if (!s->qwen3moe_rope_freq) { qwen3moe_run_state_free(s, cfg); return TN_ERR_OOM; }
    float theta = cfg->rope_theta > 0.0f ? cfg->rope_theta : 10000.0f;
    const float *ff = cfg->rope_factors_long && max_seq_len > cfg->rope_orig_ctx_len
                    ? cfg->rope_factors_long : cfg->rope_freq_factors;
    rope_precompute_freqs_ff(s->qwen3moe_rope_freq, rot, theta, ff, cfg->rope_n_freq_factors);

    return TN_OK;
}

void qwen3moe_run_state_free(RunState *s, const Config *cfg) {
    if (!s) return;
    int n_layers = cfg ? cfg->n_layers : 0;
    if (s->qwen3moe_key_cache) {
        for (int l = 0; l < n_layers; l++) tn_aligned_free(s->qwen3moe_key_cache[l]);
        free(s->qwen3moe_key_cache); s->qwen3moe_key_cache = NULL;
    }
    if (s->qwen3moe_value_cache) {
        for (int l = 0; l < n_layers; l++) tn_aligned_free(s->qwen3moe_value_cache[l]);
        free(s->qwen3moe_value_cache); s->qwen3moe_value_cache = NULL;
    }
    if (s->qwen3moe_rope_freq) {
        tn_aligned_free(s->qwen3moe_rope_freq);
        s->qwen3moe_rope_freq = NULL;
    }
    tn_aligned_free(s->qwen3moe_q);        s->qwen3moe_q = NULL;
    tn_aligned_free(s->qwen3moe_k);        s->qwen3moe_k = NULL;
    tn_aligned_free(s->qwen3moe_v);        s->qwen3moe_v = NULL;
    tn_aligned_free(s->qwen3moe_attn_out); s->qwen3moe_attn_out = NULL;
    s->qwen3moe_head_dim = 0;
    s->qwen3moe_head_dim_swa = 0;
}

TernaryError run_state_alloc_model(RunState *s, const Config *cfg, const MoEConfig *mc,
                                   int max_seq_len) {
    int wide = mc && mc->has_qk_norm, ssm = mc && mc->is_ssm;
    int latent = mc && mc->has_mla && mc->mla_absorbed;   /* own cache, mla_run_state_alloc */
    int hybrid = mc && mc->has_linear_attn;               /* own caches, q35_run_state_alloc */
    int nemo = mc && (mc->is_nemotron_h || mc->is_rwkv7); /* own state, *_state_alloc */
    TernaryError e = run_state_alloc_ex(s, cfg, max_seq_len,
                                        wide || ssm || latent || hybrid || nemo);
    if (e != TN_OK) return e;
    if (wide) e = qwen3moe_run_state_alloc(s, cfg, mc, max_seq_len);
    else if (mc && mc->has_mla) e = mla_run_state_alloc(s, cfg, mc, max_seq_len);
    else if (ssm) e = mamba_state_alloc(&s->mamba, cfg->n_layers, mc);
    else if (hybrid) e = q35_run_state_alloc(s, cfg, mc, max_seq_len);
    if (e != TN_OK) {
        if (hybrid) q35_run_state_free(s, cfg, mc);
        run_state_free(s);
    }
    return e;
}

void run_state_free_model(RunState *s, const Config *cfg, const MoEConfig *mc) {
    if (mc && mc->has_qk_norm) qwen3moe_run_state_free(s, cfg);
    if (mc && mc->has_linear_attn) q35_run_state_free(s, cfg, mc);
    if (mc && mc->has_mla) mla_run_state_free(s, cfg->n_layers);
    run_state_free(s);
}
