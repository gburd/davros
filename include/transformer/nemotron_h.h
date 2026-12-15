#ifndef TN_NEMOTRON_H_H
#define TN_NEMOTRON_H_H

/*
 * nemotron_h.h — the Nemotron-H hybrid stack (GGUF arch nemotron_h_moe),
 * 2026-11-17.
 *
 * Every block is x += mixer(RMSNorm(x) * attn_norm), the mixer chosen per
 * layer from the metadata, as llama.cpp's nemotron_h graph does:
 *   head_count_kv[l] > 0          attention: GQA, no rotary embedding,
 *                                 scale 1/sqrt(head_dim), Q8_0 projections
 *   feed_forward_length[l] > 0    the latent MoE FFN (transformer/latent_moe.h)
 *   otherwise                     a Mamba-2 mixer (transformer/mamba2.h)
 * then output_norm and the output projection (forward.c's classifier).
 * The same stack runs Mamba-2 alone (arch mamba2: every layer a Mamba-2
 * mixer) and Granite-4.0-H (granitehybrid, llama.cpp granite-hybrid.cpp):
 * a Mamba-2 or attention mixer by head_count_kv[l], then in every layer
 *   x += residual_scale * FFN(RMSNorm(x) * ffn_norm)    (SwiGLU)
 * with the mixer's output also times residual_scale, and attention
 * scores times attention.scale (no RoPE: rope.scaling.finetuned false).
 * Falcon-H1 (falcon-h1, llama.cpp falcon-h1.cpp) runs both mixers in every
 * layer on the same normed input (NEMO_PARALLEL), attention with NEOX RoPE,
 *   x += attn(xn) + mamba2(xn);  x += FFN(RMSNorm(x) * ffn_norm)
 * its multipliers folded into the weights by the converter.
 * Jamba (jamba, llama.cpp jamba.cpp): a Mamba-1 mixer (NEMO_MAMBA1) or
 * attention (no RoPE) by head_count_kv[l], then the dense FFN.
 * LFM2 (lfm2, llama.cpp lfm2.cpp and lfm-base.cpp): a short convolution
 * (NEMO_SHORTCONV) or attention with per-head Q and K RMSNorms and NEOX
 * RoPE by head_count_kv[l], then the dense FFN; its final norm is
 * token_embd_norm.
 * Zamba2 (zamba2, from its Hugging Face directory: llama.cpp has no
 * arch): Mamba-2 layers, and in every hybrid layer (NEMO_ZAMBA) one shared
 * transformer block first runs on concat(x, e) with e the token's
 * embedding, its own LoRA adapters per hybrid layer (NemoZamba), and its
 * output t enters the layer's Mamba-2 mixer:
 *   x += mamba2(RMSNorm(x + t) * attn_norm)
 * The Mamba-2 dt is clamped below at ssm.dt_min (transformers'
 * time_step_min); the other archs have no clamp.
 *
 * The state of one sequence (attention KV for the attention layers, conv
 * and SSM state for the Mamba layers) lives in a NemotronHState hung off
 * RunState.nemo. It is recurrent: a sequence starts at position 0 and
 * advances one position at a time; a position 0 resets it.
 */

#include "core/config.h"
#include "core/error.h"
#include "core/moe_config.h"
#include "threading/thread_pool.h"
#include "transformer/latent_moe.h"
#include "transformer/mamba.h"
#include "transformer/mamba2.h"
#include <stdint.h>

/* NEMO_PARALLEL: Falcon-H1's layer, attention and Mamba-2 on the same
 * normed input, their outputs added. */
/* NEMO_MAMBA1: Jamba's Mamba-1 mixer (transformer/mamba.h). */
/* NEMO_SHORTCONV: LFM2's gated short convolution (NemoShortConv). */
/* NEMO_ZAMBA: Zamba2's hybrid layer, the shared block then Mamba-2. */
enum { NEMO_MAMBA = 0, NEMO_ATTN = 1, NEMO_MOE = 2, NEMO_PARALLEL = 3, NEMO_MAMBA1 = 4,
       NEMO_SHORTCONV = 5, NEMO_ZAMBA = 6 };

/* Rows per prompt chunk the CLI and server allocate state for. */
#define NEMOTRON_PREFILL_ROWS 64

typedef struct {
    const uint8_t *wq, *wk, *wv, *wo;   /* WEIGHT_TYPE_* (Nemotron-H: Q8_0, F16, BF16, F32) */
    int wq_type, wk_type, wv_type, wo_type;
    const float *q_norm, *k_norm;       /* [head_dim] per-head RMSNorms (LFM2), or NULL */
} NemoAttnLayer;

/* LFM2's short convolution: [b | c | x] = in_proj xn (3 x dim rows), then
 * y = c * conv(b * x) with a causal depthwise conv of l_cache taps per
 * channel (no bias, no activation), then out_proj y. Its state is the
 * last l_cache - 1 values of b * x per channel. */
typedef struct {
    const uint8_t *in_proj, *out_proj;   /* WEIGHT_TYPE_* */
    int in_type, out_type;
    const float *conv;                   /* [dim][l_cache] */
} NemoShortConv;

/* A rank-r adapter added to a projection's output: y += up (down xn),
 * down [r][in], up [out][r] (WEIGHT_TYPE_*). */
typedef struct {
    const uint8_t *down, *up;
    int down_type, up_type;
} NemoLora;

/* Zamba2's shared transformer block, as one hybrid layer runs it. The
 * projections, norms and widths are the shared block's (every hybrid
 * layer points at the same ones); the adapters and the output linear are
 * the layer's own. On h = concat(x, e) ([2 dim]):
 *   hn = RMSNorm(h) * in_norm
 *   q, k, v = W hn + lora(hn), each [n_heads][head_dim]; NEOX RoPE on q, k
 *   a = Wo softmax(q k^T * attn_scale) v         ([dim])
 *   an = RMSNorm(a) * ffn_norm
 *   [g | u] = Wgu an + lora(an);  m = down(GELU(g) * u)   (exact erf GELU)
 *   t = linear m                                  ([dim], into the Mamba-2 input)
 * There is no residual around the block. */
typedef struct {
    const float *in_norm;               /* [2 dim] */
    const float *ffn_norm;              /* [dim] */
    const uint8_t *gate_up, *down;      /* [2 hidden][dim], [dim][hidden] */
    int gate_up_type, down_type;
    NemoLora q, k, v, gate_up_lora;     /* this layer's adapters */
    const uint8_t *linear;              /* [dim][dim], this layer's */
    int linear_type;
} NemoZamba;

/* Granite-4.0-H's dense SwiGLU FFN after a layer's mixer (ffn_norm,
 * ffn_gate/up/down), NULL gate where a layer has none. LFM2-MoE (lfm2moe)
 * routes its layers past the leading dense ones instead (router non-NULL):
 * sigmoid gating over n_expert experts, the top k by the probability plus
 * sel_bias, weights renormalized (and scaled), each expert a SiLU-gated
 * FFN of hidden rows (llama.cpp lfm-base.cpp build_lfm_moe_ffn). */
typedef struct {
    const float *norm;                  /* [dim] ffn_norm */
    const uint8_t *gate, *up, *down;    /* WEIGHT_TYPE_* projections, or GGUFType experts */
    int gate_type, up_type, down_type;
    int hidden;                         /* rows of gate and up (each expert's) */
    const float *router;                /* [n_expert][dim] F32, or NULL: dense */
    const float *sel_bias;              /* [n_expert] exp_probs_b, or NULL */
    int n_expert, top_k;
    float w_scale;                      /* 0 or 1: none */
} NemoFfn;

typedef struct {
    int kind;                  /* NEMO_* */
    const float *norm;         /* [dim] attn_norm */
    Mamba2Layer mamba;
    Mamba1Layer mamba1;        /* NEMO_MAMBA1 */
    NemoShortConv conv;        /* NEMO_SHORTCONV */
    NemoZamba zamba;           /* NEMO_ZAMBA (attn holds the shared Q/K/V/O) */
    NemoAttnLayer attn;
    LatentMoELayer moe;
    NemoFfn ffn;               /* Granite-4.0-H: after the mixer; ffn.gate NULL elsewhere */
    int attn_index;            /* attention layers: slot in the KV cache */
    int ssm_index;             /* Mamba and short-conv layers: slot in their state */
} NemoLayer;

typedef struct NemotronHWeights {
    int n_layers, n_attn, n_ssm;
    int n_heads, n_kv_heads, head_dim;
    /* Granite-4.0-H (granitehybrid): each block's output times
     * residual_scale before its residual add, attention scores times
     * attn_scale; 0 = 1 and 1/sqrt(head_dim). ffn_hidden: the widest FFN. */
    float residual_scale, attn_scale;
    int ffn_hidden;
    /* Falcon-H1's attention rotates NEOX pairs over the whole head:
     * rope_freq [head_dim / 2] (NULL: no RoPE, Nemotron-H and
     * Granite-4.0-H). */
    float *rope_freq;
    Mamba2Shape ssm;
    Mamba1Shape ssm1;          /* Jamba's Mamba-1 layers (n_ssm1 of them) */
    int n_ssm1;
    int n_conv, conv_len;      /* LFM2's short-conv layers and their taps (l_cache) */
    int n_dense_lead;          /* LFM2-MoE: the leading layers with a dense FFN */
    float qk_norm_eps;         /* LFM2's Q/K norms' epsilon */
    int zamba_hidden;          /* Zamba2: the shared block's FFN width; 0 elsewhere */
    int lora_rank;             /* Zamba2: the adapters' rank */
    NemoLayer *layers;         /* [n_layers] */
    /* Inkling 2 (transformer/inkling2.h): its own layers, run on this
     * stack's state; layers is NULL then. */
    struct InklingWeights *ink;
} NemotronHWeights;

typedef struct NemotronHState {
    int max_seq, pos;          /* positions held: [0, pos) */
    float *k, *v;              /* [n_attn][n_kv_heads][max_seq][head_dim] */
    float *conv, *ssm;         /* [n_ssm][...] */
    float *conv1, *ssm1;       /* [n_ssm1][...]: Mamba-1 state (Jamba) */
    float *sconv;              /* [n_conv][dim][conv_len - 1]: LFM2's short-conv state */
    float *x, *xn, *tmp;       /* [rows][dim] scratch, rows = max_rows */
    float *q, *kb, *vb, *ao;   /* attention scratch, [rows][...] */
    int max_rows, dim;
    int n_attn, n_kv_heads, head_dim;   /* the layout of k and v */
} NemotronHState;

/* Rows [r0, r0 + n) of one call belong to sequence st, at positions
 * pos .. pos + n - 1. A one-sequence call is one run. */
typedef struct NemoRun {
    int r0, n, pos;
    NemotronHState *st;
} NemoRun;

/* 1 for the arch this module loads. */
int nemotron_h_arch(const char *arch);

/* Frees the weights' tables (tensor data belongs to the mmap). */
void nemotron_h_weights_free(NemotronHWeights *nw);

/* State for one sequence of up to max_seq positions, max_rows per call.
 * Returns TN_OK, TN_ERR_INVALID_ARGS, TN_ERR_OOM. */
TernaryError nemotron_h_state_alloc(NemotronHState **out, const NemotronHWeights *nw,
                                    const Config *cfg, int max_seq, int max_rows);
void nemotron_h_state_free(NemotronHState *st);
/* Bytes nemotron_h_state_alloc takes (the KV budget of a context). */
long long nemotron_h_state_bytes(const NemotronHWeights *nw, const Config *cfg, int max_seq);

/*
 * Runs the layers for n_rows consecutive positions pos..pos+n_rows-1 of the
 * sequence in st, in place on x ([n_rows][dim], the embedded tokens in,
 * the last hidden states out, before output_norm). pos must equal the
 * positions st holds (pos 0 resets st). Returns TN_OK,
 * TN_ERR_INVALID_ARGS (a position that is not the next one, past
 * max_seq, more rows than max_rows), TN_ERR_OOM.
 */
TernaryError nemotron_h_forward_rows(float *x, int pos, int n_rows, const NemotronHWeights *nw,
                                     NemotronHState *st, const Config *cfg, ThreadPool *tp);

/*
 * nemotron_h_forward_rows over the rows of several sequences (2026-12-02,
 * ROADMAP 3.1): row r of x ([n_rows][dim], in place) is states[r]'s
 * position pos_arr[r]. A state's rows must be adjacent and consecutive in
 * position, starting at 0 (which resets it) or at the next position it
 * holds. Every projection, the latent MoE and the experts run once over all
 * rows; the conv, the scan and the attention per sequence. Each row gets the
 * bits its sequence alone gives it. Scratch is per calling thread (the
 * states' max_rows does not bound n_rows). Returns TN_OK,
 * TN_ERR_INVALID_ARGS (a position that is not the next one, past a state's
 * max_seq, a state's rows split), TN_ERR_OOM.
 */
TernaryError nemotron_h_forward_multi(float *x, NemotronHState *const *states, const int *pos_arr,
                                      int n_rows, const NemotronHWeights *nw, const Config *cfg,
                                      ThreadPool *tp);

#endif /* TN_NEMOTRON_H_H */
