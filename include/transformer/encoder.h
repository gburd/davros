#ifndef TN_ENCODER_H
#define TN_ENCODER_H

/*
 * encoder — bidirectional embedding models (2026-11-20, ROADMAP 5.9):
 * BERT-style encoders (GGUF "bert": bge, MiniLM, e5) and "nomic-bert"
 * (nomic-embed-text), as llama.cpp's src/models/bert.cpp builds them.
 *
 * Per sequence of n tokens: token embedding + token-type row 0 (+ learned
 * position rows for bert), LayerNorm; per layer Q/K/V (with biases), full
 * attention over the whole sequence (RoPE first on nomic-bert), output
 * projection, residual, LayerNorm, FFN (GELU for bert, SwiGLU for
 * nomic-bert, biases where the file has them), residual, LayerNorm. The
 * hidden states are then pooled (mean, CLS or last) into one vector.
 *
 * Decoder models used as embedders (Qwen3-Embedding, pooling "last") run
 * the normal causal forward pass instead: transformer_forward_hidden.
 */

#include "core/config.h"
#include "core/error.h"
#include "core/platform.h"
#include "threading/thread_pool.h"

/* llama.cpp's LLAMA_POOLING_TYPE values, as GGUF "<arch>.pooling_type". */
#define ENC_POOL_NONE 0
#define ENC_POOL_MEAN 1
#define ENC_POOL_CLS  2
#define ENC_POOL_LAST 3

typedef struct {
    const tn_i8 *w;      /* rows x cols, row-major, type `type` (a WEIGHT_TYPE_*) */
    int          type;
    const float *b;      /* rows, or NULL */
} EncLinear;

typedef struct {
    EncLinear    q, k, v, o, up, gate, down;   /* gate.w NULL: not gated (GELU) */
    const float *attn_norm_w, *attn_norm_b;    /* attn_output_norm (after the residual) */
    const float *out_norm_w, *out_norm_b;      /* layer_output_norm */
} EncLayer;

typedef struct EncoderWeights {
    int          n_layers, dim, n_heads, ff, vocab, n_pos;
    int          rope;            /* 1: nomic-bert (NEOX RoPE, rope_theta); 0: position rows */
    float        rope_theta;
    float        eps;             /* layer_norm_epsilon */
    const float *tok_embd;        /* [vocab][dim] F32 (decoded at load, in the store) */
    const float *type_row0;       /* [dim] token type 0, or NULL */
    const float *pos_embd;        /* [n_pos][dim] F32, or NULL */
    const float *embd_norm_w, *embd_norm_b;
    EncLayer    *layers;
} EncoderWeights;

/* Encodes tokens[0..n) (n >= 1, n <= ew->n_pos for bert) and writes the
 * pooled, un-normalized vector (ew->dim floats) to out. pooling is one of
 * ENC_POOL_MEAN / CLS / LAST. Scratch is per calling thread. Returns TN_OK,
 * TN_ERR_INVALID_ARGS (bad token, too long) or TN_ERR_OOM. */
TernaryError encoder_embed(const EncoderWeights *ew, const int *tokens, int n, int pooling,
                           float *out, ThreadPool *tp);

/* LayerNorm: out = (x - mean) / sqrt(var + eps) * w + b, over n values. */
void encoder_layernorm(float *out, const float *x, const float *w, const float *b, int n, float eps);

void encoder_weights_free(EncoderWeights *ew);

#endif /* TN_ENCODER_H */
