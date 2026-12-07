#ifndef TN_CONFIG_H
#define TN_CONFIG_H

#include "core/error.h"
#include <stdio.h>

typedef struct {
    int dim;           /* transformer dimension (e.g., 4096) */
    int hidden_dim;    /* FFN intermediate dimension (e.g., 14336) */
    int n_layers;      /* number of transformer layers (e.g., 32) */
    int n_heads;       /* number of attention heads (e.g., 32) */
    int n_kv_heads;    /* number of KV heads for GQA (e.g., 8) */
    int vocab_size;    /* vocabulary size (e.g., 32000) */
    int seq_len;       /* maximum sequence length (e.g., 2048) */
    int act_type;      /* activation: 0 = SiLU, 1 = ReLU2, 2 = GELU (tanh form, GeGLU),
                          3 = GPT-OSS's clamped SwiGLU (experts only) */
    float rope_theta;  /* RoPE base frequency */
    int scale_mode;    /* 0 = Matrix-scaled Ternary, 1 = Raw Float32 */
    int bos_token_id;  /* BOS token ID to prepend (-1 = none, auto-set from model) */
    /* YaRN RoPE scaling parameters (read from GGUF rope.scaling.* keys) */
    float rope_freq_scale;      /* 1/factor, e.g. 0.025 for factor=40 */
    float rope_yarn_ext_factor; /* 0=none, 1=full YaRN interpolation */
    float rope_yarn_attn_factor;/* RoPE amplitude scale = 1/(1+0.1*ln(factor)), so after
                                   GGML correction (* (1+0.1*ln(factor))) mscale → 1.0 */
    float rope_yarn_beta_fast;  /* beta_fast for corr_dims (default 32) */
    float rope_yarn_beta_slow;  /* beta_slow for corr_dims (default 1) */
    int   rope_orig_ctx_len;    /* original training context length */
    float rope_yarn_log_mul;    /* raw yarn_log_multiplier from GGUF (e.g. 0.0707).
                                   Used for kq_scale: iscale = (1+log_mul*ln(factor))^2
                                   / sqrt(head_dim), matching llama.cpp deepseek2.cpp */
    float rms_norm_eps;         /* RMSNorm epsilon (default 1e-5; DeepSeek needs 1e-6) */
    int   eos_token_id;         /* EOS token ID (-1 = none) */
    int   rope_layout;          /* RopeLayout (math/rope.h): pair layout from the GGUF arch,
                                   overridable with --rope-layout; 0 (NORM) for .bin */
    /* RoPE frequency factors (GGUF rope_freqs.weight, Llama 3.1+): base
     * frequency i is divided by rope_freq_factors[i], i < rope_n_freq_factors
     * (head_dim / 2). NULL when the model has none. Points into the mapped
     * model file, which outlives every Config copy. */
    const float *rope_freq_factors;
    int          rope_n_freq_factors;
    /* Gemma 2/3 (2026-11-20). All 0 / NULL for every other model, which
     * leaves their forward pass unchanged. */
    float embd_scale;        /* token embedding multiplier (sqrt(dim)); 0 = none */
    float attn_softcap;      /* attention scores -> c * tanh(s / c); 0 = none */
    float final_softcap;     /* logits -> c * tanh(l / c); 0 = none */
    float attn_scale;        /* query scale; 0 = 1 / sqrt(head_dim) */
    int   swa_window;        /* sliding-window layers see the last swa_window positions */
    int   swa_pattern;       /* layer l is sliding when l % swa_pattern < swa_pattern - 1;
                                0 = every layer (Mistral v0.1) */
    float rope_theta_swa;    /* RoPE base of the sliding layers (no scaling there) */
    /* Phi-3 (2026-11-20). */
    int   rope_dim;          /* rotated dims per head (partial rotary); 0 = the whole head */
    const float *rope_factors_long;   /* LongRoPE: frequency factors used instead of
                                         rope_freq_factors when a sequence's context exceeds
                                         rope_orig_ctx_len (llama.cpp's rule); into the mmap */
    /* Embedding models (2026-11-20): "<arch>.pooling_type" (ENC_POOL_*,
     * transformer/encoder.h; 0 = the file has none: not an embedder), and
     * whether the model is a bidirectional encoder (bert, nomic-bert) that
     * cannot generate text. */
    int   pooling;
    int   is_encoder;
    int   sep_token_id;    /* tokenizer.ggml.seperator_token_id (WordPiece [SEP]), -1 = none */
    int   add_eos_token;   /* tokenizer.ggml.add_eos_token (Qwen3-Embedding: EOS ends the text) */
    int   add_sep_token;   /* tokenizer.ggml.add_sep_token: [SEP] between a rerank query and document */
    /* Llama 4 (2026-11-29, llama.cpp llama4.cpp). All 0 for every other
     * model. Every nope_step-th layer ((l + 1) % nope_step == 0) has no RoPE
     * and attends over the whole context with its queries scaled by
     * log(floor((pos + 1) / attn_temp_floor) + 1) * attn_temp_scale + 1;
     * the other layers rotate, RMS-normalize Q and K after RoPE (no weight,
     * when qk_l2_norm) and attend within their attn_chunk-position chunk.
     * SmolLM3 (2026-12-02) sets nope_step 4 alone: no temperature (floor
     * 0), no chunks. */
    int   nope_step;
    int   attn_chunk;
    int   attn_temp_floor;
    float attn_temp_scale;
    int   qk_l2_norm;
    /* Phi-2 (2026-12-02, llama.cpp phi2.cpp). 0 for every other model. */
    int   layer_norm;      /* LayerNorm (with the norms' biases) instead of RMSNorm */
    int   parallel_ffn;    /* the FFN reads the attention's normed input and both outputs
                              add to the residual; NB: the attention leaves that input in
                              RunState.xb (SpecBatchScratch.xb) for ffn_forward */
    /* Granite (2026-12-02, llama.cpp granite.cpp); 0 for every other model.
     * embd_scale and attn_scale above carry its embedding and attention
     * multipliers. */
    float residual_scale;  /* the attention's and the FFN's outputs times this before
                              their residual add; 0 = 1 */
    float logit_scale;     /* logits times this (Granite: 1 / its logit_scale, as llama.cpp
                              scales); 0 = 1 */
    /* OLMo2 (2026-12-02, llama.cpp olmo2.cpp): the QK-norm normalizes all
     * of Q (n_heads x head width) and all of K at once, not each head. */
    int   qk_norm_full;
    /* Gemma 4 (2026-12-02, llama.cpp gemma4.cpp); 0 for every other model.
     * Layers from kv_layers on (when > 0) compute only Q and read the KV of
     * the last earlier layer of their kind (config_kv_source()). v_norm
     * RMS-normalizes each V head without a weight. ple_dim is the width of
     * the per-layer embeddings (transformer/gemma4.h). kv_heads_global is
     * the global layers' KV head count when head_count_kv is an array (31B:
     * 16 sliding, 4 global); n_kv_heads is then the sliding layers' count,
     * the larger, and every KV buffer keeps that many heads per layer. */
    int   kv_layers;
    int   v_norm;
    int   ple_dim;
    int   kv_heads_global;
    /* Gemma 3n (2026-12-06, transformer/gemma3n.h): the number of AltUp
     * residual streams per token (stream 0 the one the layers read); 0 for
     * every other model. */
    int   altup_n;
} Config;

/* True for a layer without RoPE (Llama 4, with full attention; SmolLM3). */
static inline int config_layer_is_nope(const Config *cfg, int l) {
    return cfg->nope_step > 0 && (l + 1) % cfg->nope_step == 0;
}

/* True when layer l attends over a sliding window (cfg->swa_window > 0): a
 * pattern of 0 slides every layer, as llama.cpp's set_swa_pattern(0). */
static inline int config_layer_is_swa(const Config *cfg, int l) {
    if (cfg->swa_window <= 0) return 0;
    return cfg->swa_pattern <= 0 || l % cfg->swa_pattern < cfg->swa_pattern - 1;
}

/* The layer whose KV cache layer l reads: l itself, or for a Gemma 4
 * layer at or past kv_layers the last layer before kv_layers of the same
 * kind (sliding or global; llama.cpp kv_source_impl, which assumes layer
 * kv_layers - 1 is global and kv_layers - 2 sliding; the loader checks). */
static inline int config_kv_source(const Config *cfg, int l) {
    if (cfg->kv_layers <= 0 || l < cfg->kv_layers) return l;
    return cfg->kv_layers - (config_layer_is_swa(cfg, l) ? 2 : 1);
}

/* Layer l's own KV head count: n_kv_heads, or a Gemma 4 global layer's
 * kv_heads_global. The wide-head cache keeps that many rows for the layer
 * (qwen3moe_run_state_alloc, the KV pool's per-layer blocks, kv_strategy). */
static inline int config_layer_kv_heads(const Config *cfg, int l) {
    return cfg->kv_heads_global > 0 && !config_layer_is_swa(cfg, l) ? cfg->kv_heads_global
                                                                     : cfg->n_kv_heads;
}

/* Layer l's head width in the wide-head cache: hd_swa on a sliding layer
 * when it is set (Gemma 4's attn_head_dim_swa), else hd. One position of
 * the layer's K (or V) takes config_layer_kv_heads() times this in floats. */
static inline int config_layer_head_dim(const Config *cfg, int hd, int hd_swa, int l) {
    return hd_swa > 0 && config_layer_is_swa(cfg, l) ? hd_swa : hd;
}

/**
 * Read config from the first bytes of a mapped file.
 * Validates all fields are positive and within sane bounds.
 */
TernaryError config_read(Config *cfg, const void *mapped_ptr, size_t file_size);

/**
 * Print config to stdout for boot diagnostics.
 */
void config_print(const Config *cfg);

/**
 * Returns the head dimension (dim / n_heads).
 */
static inline int config_head_dim(const Config *cfg) {
    return cfg->dim / cfg->n_heads;
}

/**
 * Returns the KV dimension per layer.
 */
static inline int config_kv_dim(const Config *cfg) {
    return (cfg->dim / cfg->n_heads) * cfg->n_kv_heads;
}

#endif /* TN_CONFIG_H */
