#ifndef TN_ENCODER_H
#define TN_ENCODER_H

/*
 * encoder — bidirectional encoder models (2026-11-20, ROADMAP 5.9, 5.13):
 * BERT-style encoders (GGUF "bert": bge, MiniLM, e5), "nomic-bert"
 * (nomic-embed-text) and "modern-bert" (ModernBERT, its rerankers and the
 * laya decision models), as llama.cpp's src/models/bert.cpp,
 * nomic-bert.cpp and modern-bert.cpp build them.
 *
 * bert / nomic-bert (post-norm): token embedding + token-type row 0 (+
 * learned position rows for bert), LayerNorm; per layer Q/K/V (with
 * biases), full attention over the whole sequence (RoPE first on
 * nomic-bert), output projection, residual, LayerNorm, FFN (GELU for bert,
 * SwiGLU for nomic-bert, biases where the file has them), residual,
 * LayerNorm.
 *
 * modern-bert (pre-norm, no biases): token embedding, LayerNorm; per layer
 * LayerNorm (none on layer 0 when the file has none), fused QKV, NEOX RoPE,
 * attention that is global on every swa_pattern-th layer (from layer 0) and
 * a symmetric window of swa_window/2 positions each side on the others,
 * with their own RoPE base; residual, LayerNorm, GLU FFN (the up projection
 * holds value then gate halves: GeGLU with exact-erf GELU, or SwiGLU),
 * residual; a final output_norm.
 *
 * The hidden states are then pooled (mean, CLS or last) into one vector
 * (encoder_embed), scored by the rank head (encoder_rank, /v1/rerank), or
 * run through the decision head (encoder_decide, /v1/systemone).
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
#define ENC_POOL_RANK 4   /* a reranker: the rank head's scores (EncRankHead) */

/* Encoder families (EncoderWeights.kind). */
#define ENC_KIND_BERT   0
#define ENC_KIND_NOMIC  1
#define ENC_KIND_MODERN 2
#define ENC_KIND_RMS    3   /* neo-bert, eurobert: RMSNorm pre-norm layers, SwiGLU */

/* FFN activations (EncoderWeights.act). */
#define ENC_ACT_GELU      0   /* bert: GELU with erf, not gated */
#define ENC_ACT_SWIGLU    1   /* SiLU(gate) * up */
#define ENC_ACT_GEGLU_ERF 2   /* GELU_erf(value) * gate */
#define ENC_ACT_GEGLU     3   /* GELU_tanh(value) * gate */
#define ENC_ACT_RELU      4   /* the decision head: ReLU, not gated */

/* Decision question types: the token_types row each is evaluated with
 * (llama.cpp modern-bert.cpp N_DECISION_TYPES order). */
#define ENC_DECISION_TYPES 3
#define ENC_DECISION_MAX_TEMPS 32

typedef struct {
    const tn_i8 *w;      /* rows x cols, row-major, type `type` (a WEIGHT_TYPE_*) */
    int          type;
    const float *b;      /* rows, or NULL */
} EncLinear;

typedef struct {
    EncLinear    q, k, v, o, up, gate, down;   /* gate.w NULL: not gated, or one fused GLU up */
    const float *attn_norm_w, *attn_norm_b;    /* bert: after the residual; modern: before attention */
    const float *out_norm_w, *out_norm_b;      /* bert: layer_output_norm; modern: ffn_norm */
    int          ff;                           /* FFN width (the GLU's half for modern-bert) */
    int          swa;                          /* modern-bert: 1 = windowed layer */
} EncLayer;

/* The laya decision head (llama.cpp build_decision_head): pre-norm blocks
 * with biases, ReLU FFN and no positional encoding, then the scorer
 * cls_norm -> cls -> GELU_erf -> cls_out (one score per question type). */
typedef struct EncDecisionHead {
    int          n_layers;
    EncLayer    *layers;
    const float *type_rows;                    /* [ENC_DECISION_TYPES][dim] */
    const float *cls_norm_w, *cls_norm_b;
    EncLinear    cls, cls_out;                 /* cls_out: one row (the score of one type) */
    int          max_head_tokens;              /* decision.max_head_tokens */
    int          max_len;                      /* decision.max_len: laya's sequence cut, 0 none */
    int          mask_token_id;                /* the option marker (tokenizer.ggml.mask_token_id) */
    int          sep_token_id;                 /* tokenizer.ggml.seperator_token_id */
    const char  *tmpl;                         /* tokenizer.chat_template.systemone (owned by ew) */
    /* "<arch>.decision.temperature.<name>": name is "<type>" or
     * "<type>.<bucket>" (choice.3_5, noul.2, ...), in file order. */
    int          n_temps;
    char         temp_name[ENC_DECISION_MAX_TEMPS][32];
    float        temp[ENC_DECISION_MAX_TEMPS];
} EncDecisionHead;

/* The sequence-classification head of a reranker (llama.cpp
 * build_pooling, LLAMA_POOLING_TYPE_RANK): pool (mean or CLS), then cls ->
 * activation -> cls_norm (each when present), then cls_out.
 *
 * A causal reranker (Qwen3-Reranker, GGUF arch qwen3 with pooling_type
 * rank, 2026-12-01) has the same head on a decoder: its last row's
 * final-norm hidden state goes through cls_out (the LM head's "yes" and
 * "no" rows, as llama.cpp's converter writes them), then a softmax, and
 * the score is the first output, p("yes"). Its pairs are rendered
 * through tmpl (tokenizer.chat_template.rerank, with {query} and
 * {document}). */
typedef struct EncRankHead {
    int          pooling;                      /* ENC_POOL_MEAN, ENC_POOL_CLS or ENC_POOL_LAST */
    int          act;                          /* ENC_RANK_ACT_* */
    EncLinear    cls, cls_out;                 /* cls.w may be NULL; cls_out.w NULL: no head */
    const float *cls_norm_w, *cls_norm_b;      /* may be NULL */
    int          n_out;                        /* rows of cls_out */
    int          dim;                          /* columns of cls_out */
    int          softmax;                      /* 1: softmax over the n_out outputs */
    const char  *tmpl;                         /* the rerank template (owned), or NULL */
} EncRankHead;

#define ENC_RANK_ACT_TANH 0
#define ENC_RANK_ACT_GELU 1   /* exact erf ("gelu" in transformers) */
#define ENC_RANK_ACT_SILU 2

typedef struct EncoderWeights {
    int          n_layers, dim, n_heads, ff, vocab, n_pos;
    int          kind;            /* ENC_KIND_* */
    int          act;             /* ENC_ACT_* */
    int          rope;            /* 1: RoPE (all but bert); 0: position rows */
    int          rope_norm;       /* RoPE on (v[2i], v[2i+1]) (neo-bert); else rotate-half */
    int          rms;             /* 1: RMSNorm without bias (neo-bert, eurobert); 0: LayerNorm */
    float        rope_theta;
    float        rope_theta_swa;  /* modern-bert: RoPE base of the windowed layers */
    int          swa_window;      /* modern-bert: window width (a position sees +-swa_window/2) */
    float        eps;             /* layer_norm_epsilon */
    const float *tok_embd;        /* [vocab][dim] F32 (decoded at load, in the store) */
    const float *type_row0;       /* [dim] token type 0, or NULL (not added on modern-bert) */
    const float *pos_embd;        /* [n_pos][dim] F32, or NULL */
    const float *embd_norm_w, *embd_norm_b;
    const float *out_norm_w;      /* modern-bert output_norm, NULL otherwise */
    EncLayer    *layers;
    EncDecisionHead *decision;    /* laya decision models, else NULL */
    EncRankHead *rank;            /* a classifier head (reranker), else NULL */
} EncoderWeights;

/* Polled by a running pass; nonzero stops it. Called from the thread pool's
 * threads too (inside attention), so it must be thread-safe. */
typedef int (*EncAbortFn)(void *arg);

/* The encoder's layers on a device (backend/backend.h enc_create): ops
 * and its DvEnc. */
struct DvBackendOps;
struct DvEnc;
typedef struct EncDevice {
    const struct DvBackendOps *ops;
    struct DvEnc              *enc;
} EncDevice;

/* How a pass runs: its thread pool (NULL: the calling thread alone), the
 * abort poll (NULL: never), checked between layers and per attention
 * block (on a device, between its submits), so a stop takes effect within
 * one block's time, and the device that runs the layers (NULL: the CPU).
 * The embeddings, the final norm, the pooling and the heads' scorers run
 * on the CPU either way. A NULL EncRun is one thread, never stopped.
 * dev_failed (NULL: not counted) is incremented each time the device
 * failed a run and the CPU took the layers over (the probe's check). */
typedef struct {
    ThreadPool      *tp;
    EncAbortFn       aborted;
    void            *abort_arg;
    const EncDevice *dev;
    int             *dev_failed;
} EncRun;

/* Encodes tokens[0..n) (n >= 1, n <= ew->n_pos for bert) and writes the
 * pooled, un-normalized vector (ew->dim floats) to out. pooling is one of
 * ENC_POOL_MEAN / CLS / LAST. Scratch is per calling thread. Returns TN_OK,
 * TN_ERR_INVALID_ARGS (bad token, too long, or stopped by run->aborted) or
 * TN_ERR_OOM. */
TernaryError encoder_embed(const EncoderWeights *ew, const int *tokens, int n, int pooling,
                           float *out, const EncRun *run);

/* One sequence of a batch: tokens[0..n). The sequences of one call run
 * through every layer together (each weight read once for all their rows)
 * and each attends only to itself, as llama.cpp's sequences of one ubatch. */
typedef struct {
    const int *tokens;
    int        n;
} EncSeq;

/* A decision question: its sequence, its type (0 choice, 1 score, 2
 * noul), and the rows (each in [0, seq.n)) whose scores go to out. */
typedef struct {
    EncSeq       seq;
    int          qtype;
    const int   *rows;
    int          n_rows;
    float       *out;
} EncDecideSeq;

/* Sequences of one encoder_decide call, at most. */
#define ENC_MAX_SEQS 256

/* encoder_embed of n_seq sequences in one pass (each attends only to
 * itself): sequence q's pooled vector into out + q * ew->dim. */
TernaryError encoder_embed_seqs(const EncoderWeights *ew, const EncSeq *seqs, int n_seq, int pooling,
                                float *out, const EncRun *run);

/* The rank head's scores of n_seq sequences into out (n_seq x
 * ew->rank->n_out floats; the first of each is llama.cpp's rerank score).
 * TN_ERR_UNSUPPORTED without a rank head; otherwise as encoder_embed. */
TernaryError encoder_rank(const EncoderWeights *ew, const EncSeq *seqs, int n_seq, float *out,
                          const EncRun *run);

/* The rank head's last step on n rows x of width r->dim: cls_out (with
 * its bias), then a softmax over each row's n_out outputs when r->softmax;
 * n x r->n_out scores into out. encoder_rank and a causal reranker's pass
 * (transformer/embed.h embed_rank_decoder) end with it. */
void rank_head_out(const EncRankHead *r, const float *x, int n, float *out, const EncRun *run);

/* Frees a rank head and its template. */
void rank_head_free(EncRankHead *r);

/* The decision head of each question: seqs[q].out[i] is the score at row
 * seqs[q].rows[i], read from column qtype of the scorer's output, as
 * llama.cpp's server reads decision.column at the option markers. At most
 * ENC_MAX_SEQS questions. TN_ERR_UNSUPPORTED without a decision head;
 * otherwise as encoder_embed. */
TernaryError encoder_decide(const EncoderWeights *ew, const EncDecideSeq *seqs, int n_seq,
                            const EncRun *run);

/* LayerNorm: out = (x - mean) / sqrt(var + eps) * w + b, over n values (w,
 * b may be NULL). */
void encoder_layernorm(float *out, const float *x, const float *w, const float *b, int n, float eps);

void encoder_weights_free(EncoderWeights *ew);

#endif /* TN_ENCODER_H */
