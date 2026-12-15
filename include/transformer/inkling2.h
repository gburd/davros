#ifndef TN_INKLING2_H
#define TN_INKLING2_H

/*
 * inkling2.h: Inkling 2 (GGUF archs inkling2 and inkling2_loop,
 * 2026-12-15), as llama.cpp's src/models/inkling2.cpp and
 * inkling2-loop.cpp (1579b02) build the text model.
 *
 * Every layer is attention, then routed experts; there is no RoPE. The
 * pieces, per layer l and row (token) t:
 *
 * Depth mixing ("block attention residuals"). The layers form blocks of
 * block_size. The residual stream restarts at the first layer of each block:
 * its input joins the list of block states and the layer's attention output
 * becomes the new stream. A mix reads that list and the current stream:
 * each state is RMS-normed (eps 1e-6, no gain), scored against a learned
 * query by a dot product over sqrt(dim), and softmaxed; the mix is the
 * weighted sum of the normed states. The attention input of a layer after
 * the first is a mix (one query on sliding layers, three on full layers,
 * one each for Q, K and V), the MoE input always is, and the head's input
 * is a last mix with output_res_query.
 *
 * Attention. Sliding layers RMS-norm the input once (attn_norm); full ones
 * each of Q, K and V with its own gain. q = Wq xq, k = Wk xk, v = Wv xv,
 * r = Wr xq ([n_rel] per head). K and V each go through a causal depthwise
 * conv of l_cache taps over the layer's earlier rows: c = (x + conv(x)) /
 * sqrt(2 l_cache + 1) on full layers, which add per-head taps computed from
 * the input (Wkc xk, l_cache per KV head), or / sqrt(l_cache + 1) without
 * them. Then q (after a per-channel gain) and k are clipped to an L2 norm
 * of at most qk_clip per head, v is RMS-normed per head, and r (after a
 * gain) clipped to relative_clip. On full layers q and r are multiplied by
 * tau = 1 + alpha ln(max(1, (pos + 1) / floor)). The score of a key at
 * distance d = pos_q - pos_k is q.k / sqrt(head_dim) plus the relative
 * bias, bias[min(d, extent)] . r with the table [extent][n_rel] and a zero
 * row at extent, minus the query's sink logit s = Wsink xq; a zero sink
 * joins the softmax (exp(-s) relative to the scores). Sliding layers see
 * the last n_swa positions, full ones every earlier one. The heads' output
 * times sigmoid(Wg xq) goes through Wo and a conv (no taps) of its own.
 *
 * MoE. The router is sigmoid(Wr xn) over n_expert experts; the top k by
 * sigmoid + exp_probs_b are kept, weighted p / sum(p) times
 * expert_weights_scale. Each expert's merged gate_up gives g and u, and
 * h = situ(g, u) = b tanh(g / b) sigmoid(g) * lb tanh(u / lb) (situ_beta b,
 * situ_linear_beta lb). The experts' sum goes through a conv of its own,
 * and the layer's output is the stream plus that.
 *
 * Head: output_norm on the final mix, the output projection over the padded
 * vocabulary, a soft cap, and only vocab_size_unpadded logits kept.
 *
 * The loop (inkling2_loop). Layers [loop_start, loop_end) run n_passes
 * times with shared weights (the prelude below loop_start once before, the
 * coda from loop_end once after). Every pass starts from the prelude's
 * output and block list. A later pass mixes, for each looped layer, four
 * messages (Q, K, V and FFN controllers) from the previous pass's bank:
 * its block states after the first core block and its output. Each
 * message enters its input through a controller: gate = Wdown [rms(x);
 * rms(m)] (rank gate_rank), then x' = x - tanh(Wforget gate) x +
 * tanh(Wgain gate) m. Each visit of a layer has its own KV cache and conv
 * state ("slot"): n_phys + (n_passes - 1) * (loop_end - loop_start).
 *
 * The state of a sequence lives in the hybrid stack's NemotronHState
 * (RunState.nemo): attention KV per slot (sliding slots a ring of n_swa
 * rows plus the rows of a call) and the conv histories per slot.
 */

#include "core/error.h"
#include "threading/thread_pool.h"
#include <stdint.h>

#define INK_MAX_CONV  16
#define INK_MAX_SLOTS 256

/* One loop controller (Q, K, V or FFN): down [rank][2 dim], gain and
 * forget [dim][rank], F32. */
typedef struct {
    const float *down, *gain, *forget;
} InkCtrl;

enum { INK_CTRL_Q = 0, INK_CTRL_K, INK_CTRL_V, INK_CTRL_FFN, INK_CTRL_N };

typedef struct {
    int swa;                         /* 1: a sliding layer */
    int extent;                      /* rows of rel_bias: n_swa or relative_extent */
    int n_heads, n_kv_heads, ff;     /* per layer, as llama.cpp's arrays */
    const uint8_t *wq, *wk, *wv, *wo, *wgate, *wrel, *wsink, *wkc, *wvc;
    int wq_type, wk_type, wv_type, wo_type, wgate_type, wrel_type, wsink_type;
    int wkc_type, wvc_type;
    const float *attn_norm;          /* sliding: [dim] */
    const float *q_norm, *k_norm, *v_norm;   /* full: [dim] each */
    const float *q_clip;             /* [n_heads][head_dim] */
    const float *rel_bias;           /* [extent][n_rel] */
    const float *rel_clip;           /* [n_heads][n_rel] */
    const float *k_conv, *v_conv;    /* [kv_heads * head_dim][l_cache] */
    const float *attn_conv, *ffn_conv;   /* [dim][l_cache] */
    const float *attn_res_q;         /* [1 or 3][dim], NULL on layer 0 */
    const float *ffn_res_q;          /* [dim] */
    const float *ffn_norm;           /* [dim] */
    const float *router;             /* [n_expert][dim] F32 */
    const float *sel_bias;           /* [n_expert] or NULL */
    const uint8_t *gate_up, *down;   /* [n_expert][2 ff][dim], [n_expert][dim][ff] */
    int gate_up_type, down_type;     /* GGUFType */
    /* The loop's controllers and message query [INK_CTRL_N][dim] (looped
     * layers only). */
    InkCtrl ctrl[INK_CTRL_N];
    const float *msg_query;
} InkLayer;

typedef struct InklingWeights {
    int n_phys, dim, head_dim, n_expert, top_k;
    int n_rel, n_swa, block, l_cache;
    float eps, qk_clip, rel_clip, tau_floor, tau_alpha;
    float situ_beta, situ_lbeta, w_scale;
    int loop_start, loop_end, n_passes, gate_rank;   /* n_passes 1: no loop */
    int n_slots;                     /* layer visits, each its own KV and conv state */
    int kv_max;                      /* widest kv_heads * head_dim: one KV row */
    int conv_ch;                     /* conv channels of a slot: 2 kv_max + 2 dim */
    const float *res_query;          /* output_res_query [dim] */
    const float *tok_norm;           /* token_embd_norm [dim] */
    InkLayer *layers;                /* [n_phys] */
    int *slot_layer;                 /* [n_slots]: the physical layer of each slot */
    int *slot_full;                  /* [n_slots]: full-attention slots before it */
    int n_full;                      /* full-attention slots */
} InklingWeights;

/* Rows a sliding slot keeps past its window: the rows of one call of a
 * sequence (inkling2_stack runs longer runs in waves of this many). */
#define INK_RING_MARGIN 64

struct NemoRun;

/* 1 for the arch this module runs (inkling2_loop). */
int inkling2_arch(const char *arch);

void inkling2_weights_free(InklingWeights *ink);

/* Floats of a state's K (as of its V) at max_seq positions: max_seq rows a
 * full-attention slot, min(max_seq, n_swa + INK_RING_MARGIN) a sliding
 * one, kv_max floats a row. */
long long inkling2_kv_floats(const InklingWeights *ink, int max_seq);

/* Floats of a state's conv histories: l_cache - 1 values of conv_ch
 * channels a slot. */
long long inkling2_conv_floats(const InklingWeights *ink);

/* The layers and the head's mix over n_rows rows of x ([n_rows][dim],
 * token embeddings in, the head's input before output_norm out). Each run's
 * rows on its own state (NemotronHState k, v, sconv), whose positions the
 * callers checked; the caller advances the states' pos. Scratch per
 * calling thread. Returns TN_OK, TN_ERR_OOM. */
TernaryError inkling2_stack(float *x, int n_rows, const struct NemoRun *runs, int n_runs,
                            const InklingWeights *ink, ThreadPool *tp);

#endif /* TN_INKLING2_H */
