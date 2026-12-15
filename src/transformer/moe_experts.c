/*
 * moe_experts.c — fused two-dispatch routed/shared expert FFN (2026-10-21).
 * Design and rationale: include/transformer/moe_experts.h.
 *
 * Profile that motivated it (DeepSeek-V2-Lite Q4_K_S, 4 threads, this host):
 * routed experts 2.64 ms + shared expert 0.72 ms per MoE layer = 87 ms of a
 * 135 ms token; the Q5_0 down projection alone ran at ~9 GB/s because its
 * kernel decoded weights to F32 and ran FMAs against an F32 activation.
 */

#include "transformer/moe_experts.h"
#include "math/matmul_iq2xxs.h"
#include "math/matmul_iq23.h"
#include "math/matmul_kq.h"
#include "transformer/mxfp4_dot.h"
#include "math/matmul_q6k.h"
#include "math/q8_0_act.h"
#include "math/simd_dispatch.h"
#include "core/gguf_quant.h"
#include "core/gguf_reader.h"
#include "core/platform.h"
#include "transformer/dense_matmul_dispatch.h"   /* tn_imatrix_hook */
#include "memory/thread_buf.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ── scratch, one set per dispatching thread (memory/thread_buf.h) ────────── */
static TN_THREAD_LOCAL TnThreadBuf s_g_buf, s_u_buf;   /* [sum of use hdims] gate / up */
static TN_THREAD_LOCAL TnThreadBuf s_hq_buf;           /* quantized hidden vectors     */
static TN_THREAD_LOCAL TnThreadBuf s_xk_buf, s_x0_buf; /* x rows as Q8K, as Q8_0       */
static TN_THREAD_LOCAL TnThreadBuf s_plan_buf;         /* MoEPlan's index arrays       */
static TN_THREAD_LOCAL TnThreadBuf s_hq_off_buf;       /* [n_uses] byte offsets        */
static TN_THREAD_LOCAL TnThreadBuf s_dd_buf;           /* [n_uses][dim] down dots      */
static TN_THREAD_LOCAL TnThreadBuf s_xg_buf;           /* a GEMM expert's x rows       */
static TN_THREAD_LOCAL TnThreadBuf s_one_buf;          /* moe_experts_forward's picks  */
static TN_THREAD_LOCAL TnThreadBuf s_kq_buf;           /* xk_of, hk_of                 */

/* One call's plan and scratch, handed to the pool tasks. A "use" is one
 * (row, pick) pair whose pick names an expert; uses are numbered row by
 * row, picks in order within a row. Experts with at least one use are
 * "active" and listed in ascending index order. */
typedef struct {
    const TnMoERows *r;
    int dim, act_type, vq4, vq8;
    float situ_b, situ_lb;   /* act_type 4: Inkling 2's SITU betas */
    int n_uses, n_act;
    int *act;            /* [n_act] active experts */
    int *act_first;      /* [n_act + 1] phase-1 item where act[a]'s rows start */
    int *act_uses;       /* [n_act + 1] act[a]'s uses: use_of[act_uses[a] ..) */
    int *use_of;         /* [n_uses] uses grouped by expert, row order within */
    int *use_row;        /* [n_uses] row of the use */
    int *use_exp;        /* [n_uses] expert of the use */
    int *use_off;        /* [n_uses] offset of the use's hidden vector in g, u */
    int *use_pos;        /* [n_uses] the use's place in use_of (its row of dd) */
    int *row_use;        /* [n_rows][n_pick] use of each pick, or -1 */
    int *gemm;           /* [n_experts] 1: the expert runs as GEMMs (moe_expert_gemm) */
    const unsigned char *ext;   /* [n_experts] 1: computed elsewhere (TnMoEExternal), or NULL */
    const float *ext_y;  /* [n_ext][dim] their outputs, in the external list's order */
    int *ext_at;         /* [n_uses] by use_of place: the use's row of ext_y (external only) */
    int phase;           /* phase2_task: 0 dots and sum, 1 dots only, 2 sum only */
    float *g, *u;        /* hidden vectors, gate and up, grouped by expert */
    float *dd;           /* [n_uses][dim] down dots, grouped by expert */
    float *xg;           /* [max uses of a GEMM expert][dim] its x rows */
    unsigned char *hq;   /* hidden vectors quantized for the down matrix */
    size_t *hq_off;      /* [n_uses] byte offset in hq */
    TnQ8KActBlock *xk;   /* [n_rows][dim / 256] */
    const TnQ8KActBlock **xk_of;   /* [n_uses] in use_of order: the use's x row as Q8K */
    const TnQ8KActBlock **hk_of;   /* [n_uses] in use_of order: its hidden vector as Q8K
                                    * (read only when the down matrix is a K-quant) */
    TnQ8_0ActBlock *x0;  /* [n_rows][dim / 32] */
} MoEPlan;

/* Types whose dots take Q8K activations (256-element blocks). */
static int is_kquant(int type) {
    return type == GGUF_TYPE_Q4_K || type == GGUF_TYPE_Q6_K || type == GGUF_TYPE_IQ2_XXS ||
           type == GGUF_TYPE_Q5_K || type == GGUF_TYPE_Q3_K || type == GGUF_TYPE_Q2_K ||
           type == GGUF_TYPE_IQ4_XS || type == GGUF_TYPE_IQ1_S || type == GGUF_TYPE_TQ1_0 ||
           type == GGUF_TYPE_IQ2_XS || type == GGUF_TYPE_IQ2_S || type == GGUF_TYPE_IQ3_XXS ||
           type == GGUF_TYPE_IQ3_S || type == GGUF_TYPE_IQ1_M;
}

/* Weights kept in a float format (a high-precision source, as --fit and
 * --imatrix-collect load it): dotted against the F32 activations as they
 * are, nothing quantized. */
static int is_float(int type) {
    return type == GGUF_TYPE_F32 || type == GGUF_TYPE_F16 || type == GGUF_TYPE_BF16;
}

static size_t row_bytes(int type, int n_inner) {
    switch (type) {
    case GGUF_TYPE_F32: return (size_t)n_inner * 4;
    case GGUF_TYPE_F16:
    case GGUF_TYPE_BF16: return (size_t)n_inner * 2;
    case GGUF_TYPE_Q4_K: return (size_t)(n_inner / 256) * 144;
    case GGUF_TYPE_Q6_K: return (size_t)(n_inner / 256) * TN_Q6K_BYTES;
    case GGUF_TYPE_IQ2_XXS: return (size_t)(n_inner / 256) * TN_IQ2XXS_BYTES;
    case GGUF_TYPE_Q5_K: return (size_t)(n_inner / 256) * TN_Q5K_BYTES;
    case GGUF_TYPE_Q3_K: return (size_t)(n_inner / 256) * TN_Q3K_BYTES;
    case GGUF_TYPE_Q2_K: return (size_t)(n_inner / 256) * TN_Q2K_BYTES;
    case GGUF_TYPE_IQ4_XS: return (size_t)(n_inner / 256) * TN_IQ4XS_BYTES;
    case GGUF_TYPE_IQ1_S: return (size_t)(n_inner / 256) * TN_IQ1S_BYTES;
    case GGUF_TYPE_TQ1_0: return (size_t)(n_inner / 256) * TN_TQ1_0_BYTES;
    case GGUF_TYPE_IQ2_XS: return (size_t)(n_inner / 256) * TN_IQ2XS_BYTES;
    case GGUF_TYPE_IQ2_S: return (size_t)(n_inner / 256) * TN_IQ2S_BYTES;
    case GGUF_TYPE_IQ3_XXS: return (size_t)(n_inner / 256) * TN_IQ3XXS_BYTES;
    case GGUF_TYPE_IQ3_S: return (size_t)(n_inner / 256) * TN_IQ3S_BYTES;
    case GGUF_TYPE_IQ1_M: return (size_t)(n_inner / 256) * TN_IQ1M_BYTES;
    case GGUF_TYPE_IQ4_NL: return (size_t)(n_inner / 32) * 18;
    case GGUF_TYPE_Q4_0: return (size_t)(n_inner / 32) * 18;
    case GGUF_TYPE_Q4_1: return (size_t)(n_inner / 32) * 20;
    case GGUF_TYPE_Q5_0: return (size_t)(n_inner / 32) * 22;
    case GGUF_TYPE_Q5_1: return (size_t)(n_inner / 32) * 24;
    case GGUF_TYPE_Q8_0: return (size_t)(n_inner / 32) * 34;
    case GGUF_TYPE_MXFP4: return (size_t)(n_inner / 32) * TN_MXFP4_BYTES;
    default:             return 0;
    }
}

/* bytes of activation blocks needed to quantize an n-vector for `type` */
static size_t act_bytes(int type, int n) {
    if (is_float(type)) return (size_t)n * sizeof(float);
    return is_kquant(type) ? (size_t)(n / 256) * sizeof(TnQ8KActBlock)
                           : (size_t)(n / 32)  * sizeof(TnQ8_0ActBlock);
}

int moe_experts_type_ok(int type, int n_inner) {
    if (n_inner <= 0) return 0;
    if (is_float(type)) return 1;
    if (is_kquant(type)) return n_inner % 256 == 0;
    if (type == GGUF_TYPE_Q4_0 || type == GGUF_TYPE_Q4_1 || type == GGUF_TYPE_Q5_0 ||
        type == GGUF_TYPE_Q5_1 || type == GGUF_TYPE_Q8_0 || type == GGUF_TYPE_MXFP4 ||
        type == GGUF_TYPE_IQ4_NL)
        return n_inner % 32 == 0;
    return 0;
}

int moe_experts_job_ok(const TnMoEExpertJob *j, int dim) {
    return j && j->w_up && j->w_down && j->hdim > 0 &&
           (!j->w_gate || moe_experts_type_ok(j->gate_type, dim)) &&
           moe_experts_type_ok(j->up_type, dim) &&
           moe_experts_type_ok(j->down_type, j->hdim);
}

/* A F16 or BF16 row against F32 activations: 256 values at a time widened
 * to F32, then the F32 dot. */
static float half_rowdot(int type, const uint8_t *row, const float *x, int n) {
    float buf[256], sum = 0.0f;
    for (int j0 = 0; j0 < n; j0 += 256) {
        const int c = n - j0 < 256 ? n - j0 : 256;
        gguf_dequant(buf, row + (size_t)j0 * 2, type, (size_t)c);
        sum += tn_vec_dot(buf, x + j0, c);
    }
    return sum;
}

static inline float rowdot(int type, const uint8_t *row, const void *acts,
                           int n_inner, int vq4, int vq8) {
    switch (type) {
    case GGUF_TYPE_F32: return tn_vec_dot((const float *)(const void *)row, (const float *)acts, n_inner);
    case GGUF_TYPE_F16:
    case GGUF_TYPE_BF16: return half_rowdot(type, row, (const float *)acts, n_inner);
    case GGUF_TYPE_Q4_K: return tn_dot_q4k_row_q8k(row, (const TnQ8KActBlock *)acts, n_inner / 256, vq4);
    case GGUF_TYPE_Q6_K: return tn_dot_q6k_row_q8k(row, (const TnQ8KActBlock *)acts, n_inner / 256);
    case GGUF_TYPE_IQ2_XXS: return tn_dot_iq2xxs_q8k(row, (const TnQ8KActBlock *)acts, n_inner / 256);
    case GGUF_TYPE_Q5_K: return tn_dot_q5k_row_q8k(row, (const TnQ8KActBlock *)acts, n_inner / 256);
    case GGUF_TYPE_Q3_K: return tn_dot_q3k_row_q8k(row, (const TnQ8KActBlock *)acts, n_inner / 256);
    case GGUF_TYPE_Q2_K: return tn_dot_q2k_row_q8k(row, (const TnQ8KActBlock *)acts, n_inner / 256);
    case GGUF_TYPE_IQ4_XS:
        return tn_dot_iq4xs_row_q8k(row, (const TnQ8KActBlock *)acts, n_inner / 256);
    case GGUF_TYPE_IQ1_S: return tn_dot_iq1s_q8k(row, (const TnQ8KActBlock *)acts, n_inner / 256);
    case GGUF_TYPE_TQ1_0: return tn_dot_tq1_0_q8k(row, (const TnQ8KActBlock *)acts, n_inner / 256);
    case GGUF_TYPE_IQ2_XS: return tn_dot_iq2xs_q8k(row, (const TnQ8KActBlock *)acts, n_inner / 256);
    case GGUF_TYPE_IQ2_S: return tn_dot_iq2s_q8k(row, (const TnQ8KActBlock *)acts, n_inner / 256);
    case GGUF_TYPE_IQ3_XXS:
        return tn_dot_iq3xxs_q8k(row, (const TnQ8KActBlock *)acts, n_inner / 256);
    case GGUF_TYPE_IQ3_S: return tn_dot_iq3s_q8k(row, (const TnQ8KActBlock *)acts, n_inner / 256);
    case GGUF_TYPE_IQ1_M: return tn_dot_iq1m_q8k(row, (const TnQ8KActBlock *)acts, n_inner / 256);
    case GGUF_TYPE_IQ4_NL:
        return tn_dot_iq4nl_q8_0(row, (const TnQ8_0ActBlock *)acts, n_inner / 32);
    case GGUF_TYPE_Q4_0:
        return tn_dot_q4_0_q8_0(row, (const TnQ8_0ActBlock *)acts, n_inner / 32, vq8);
    case GGUF_TYPE_Q4_1:
        return tn_dot_q4_1_q8_0(row, (const TnQ8_0ActBlock *)acts, n_inner / 32, vq8);
    case GGUF_TYPE_Q5_0: return tn_dot_q5_0_q8_0(row, (const TnQ8_0ActBlock *)acts, n_inner / 32, vq8);
    case GGUF_TYPE_Q5_1: return tn_dot_q5_1_q8_0(row, (const TnQ8_0ActBlock *)acts, n_inner / 32, vq8);
    case GGUF_TYPE_Q8_0: return tn_dot_q8_0_q8_0(row, (const TnQ8_0ActBlock *)acts, n_inner / 32, vq8);
    case GGUF_TYPE_MXFP4:
        return tn_dot_mxfp4_q8_0(row, (const TnQ8_0ActBlock *)acts, n_inner / 32, vq8);
    default:             return 0.0f;   /* unreachable: filtered by job_ok */
    }
}

/* Software prefetch distance in rows (2026-10-21). Single-core streaming on
 * the dev host went 7.3 -> 9.3 GB/s with a ~512 B-ahead software prefetch;
 * the expert GEMVs are latency-bound per core, so each task prefetches the
 * row it will need MOE_PF_ROWS rows from now (gate + up, or down). */
#define MOE_PF_ROWS 2

/* Uses from which the activation step is spread over the pool: below it
 * (one decode row: top-k + a shared expert) a dispatch costs more than the
 * ~11K elements of work. */
#define MOE_ACT_DISPATCH_USES 16

static inline void prefetch_row(const uint8_t *p, size_t bytes) {
    for (size_t o = 0; o < bytes; o += 64) TN_PREFETCH_T1(p + o);
}

/* Uses taken per call of the K-quant multi-vector row dots below. */
#define MOE_KQ_CHUNK 16

/* Weight types with a multi-vector row dot (kq_multidot): the K-quants
 * and IQ2_XXS (Nemotron-H's experts, 2026-12-03). */
static int has_kq_multi(int type) {
    return type == GGUF_TYPE_Q4_K || type == GGUF_TYPE_Q6_K || type == GGUF_TYPE_IQ2_XXS;
}

/* out[k] = row . acts[k] for k < n, a K-quant row decoded once for several
 * vectors; the same bits as rowdot() per vector. */
static inline void kq_multidot(int type, const uint8_t *row, const TnQ8KActBlock *const *acts,
                               int n, int n_inner, int vq4, float *out) {
    if (type == GGUF_TYPE_Q4_K) tn_dot_q4k_row_q8k_multi(row, acts, n, n_inner / 256, vq4, out);
    else if (type == GGUF_TYPE_IQ2_XXS) tn_dot_iq2xxs_q8k_multi(row, acts, n, n_inner / 256, out);
    else                        tn_dot_q6k_row_q8k_multi(row, acts, n, n_inner / 256, out);
}

/* Row `row` of x, quantized for a weight of `type` (as it is for a float
 * weight). */
static inline const void *x_acts_for(const MoEPlan *m, int type, int row) {
    if (is_float(type)) return m->r->x + (size_t)row * m->r->x_stride;
    return is_kquant(type) ? (const void *)(m->xk + (size_t)row * (size_t)(m->dim / 256))
                           : (const void *)(m->x0 + (size_t)row * (size_t)(m->dim / 32));
}

/* ── phase 1: gate + up dots ─────────────────────────────────────────────── */

/* All three phases run under threadpool_dispatch_chunked(): slices pull
 * chunks from a shared counter instead of owning a static 1/N range, so a
 * thread delayed by the VM (steal time) or by a slower mix of items no
 * longer stalls the dispatch. Each value is computed by exactly one thread
 * with the same arithmetic, so results do not depend on the schedule.
 *
 * Phase 1's items are the gate/up weight rows of the active experts, expert
 * after expert. Each row is read once and dotted against every x row that
 * picked its expert while it is still in L1. */
static void phase1_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const MoEPlan *m = (const MoEPlan *)arg;
    const int *first = m->act_first;
    int a = 0;
    while (a + 1 < m->n_act && first[a + 1] <= start) a++;
    int r = start;
    while (r < end && a < m->n_act) {
        const TnMoEExpertJob *jb = m->r->experts + m->act[a];
        const int base = first[a];
        const int aend = end < first[a + 1] ? end : first[a + 1];
        const size_t ub = row_bytes(jb->up_type, m->dim);
        if (!jb->w_gate) {
            /* Not gated: the up dot goes where act() reads (g). */
            for (int rr = r; rr < aend; rr++) {
                const size_t li = (size_t)(rr - base);
                if (rr + MOE_PF_ROWS < aend) prefetch_row(jb->w_up + (li + MOE_PF_ROWS) * ub, ub);
                const uint8_t *urow = jb->w_up + li * ub;
                const int i0 = m->act_uses[a], i1 = m->act_uses[a + 1];
                if (i1 - i0 > 1 && has_kq_multi(jb->up_type)) {
                    for (int i = i0; i < i1; i += MOE_KQ_CHUNK) {
                        const int n = i1 - i < MOE_KQ_CHUNK ? i1 - i : MOE_KQ_CHUNK;
                        float du[MOE_KQ_CHUNK];
                        kq_multidot(jb->up_type, urow, m->xk_of + i, n, m->dim, m->vq4, du);
                        for (int k = 0; k < n; k++)
                            m->g[(size_t)m->use_off[m->use_of[i + k]] + li] = du[k];
                    }
                    continue;
                }
                for (int i = i0; i < i1; i++) {
                    const int us = m->use_of[i], row = m->use_row[us];
                    m->g[(size_t)m->use_off[us] + li] =
                        rowdot(jb->up_type, urow, x_acts_for(m, jb->up_type, row), m->dim, m->vq4, m->vq8);
                }
            }
            r = aend;
            a++;
            continue;
        }
        const size_t gb = row_bytes(jb->gate_type, m->dim);
        for (int rr = r; rr < aend; rr++) {
            const size_t li = (size_t)(rr - base);
            if (rr + MOE_PF_ROWS < aend) {
                prefetch_row(jb->w_gate + (li + MOE_PF_ROWS) * gb, gb);
                prefetch_row(jb->w_up   + (li + MOE_PF_ROWS) * ub, ub);
            }
            const uint8_t *grow = jb->w_gate + li * gb, *urow = jb->w_up + li * ub;
            const int i0 = m->act_uses[a], i1 = m->act_uses[a + 1];
            if (i1 - i0 > 1 && has_kq_multi(jb->gate_type) && has_kq_multi(jb->up_type)) {
                for (int i = i0; i < i1; i += MOE_KQ_CHUNK) {
                    const int n = i1 - i < MOE_KQ_CHUNK ? i1 - i : MOE_KQ_CHUNK;
                    float dg[MOE_KQ_CHUNK], du[MOE_KQ_CHUNK];
                    kq_multidot(jb->gate_type, grow, m->xk_of + i, n, m->dim, m->vq4, dg);
                    kq_multidot(jb->up_type, urow, m->xk_of + i, n, m->dim, m->vq4, du);
                    for (int k = 0; k < n; k++) {
                        const size_t o = (size_t)m->use_off[m->use_of[i + k]] + li;
                        m->g[o] = dg[k];
                        m->u[o] = du[k];
                    }
                }
                continue;
            }
            for (int i = i0; i < i1; i++) {
                const int us = m->use_of[i], row = m->use_row[us];
                const size_t o = (size_t)m->use_off[us] + li;
                m->g[o] = rowdot(jb->gate_type, grow, x_acts_for(m, jb->gate_type, row),
                                 m->dim, m->vq4, m->vq8);
                m->u[o] = rowdot(jb->up_type, urow, x_acts_for(m, jb->up_type, row),
                                 m->dim, m->vq4, m->vq8);
            }
        }
        r = aend;
        a++;
    }
}

/* ── between the phases: act(gate) * up, quantized for the down matrix ──── */

/* Items are uses. The activation runs over each WHOLE hidden vector, not
 * inside phase 1's arbitrary row ranges: the SIMD silu/relu2 kernels use a
 * vector exp approximation with a scalar tail, so splitting a vector at
 * thread-dependent offsets made results depend on the thread count (caught
 * by tests/test_moe_experts.c). */
/* GPT-OSS's expert activation (llama.cpp ggml_swiglu_oai, alpha 1.702,
 * limit 7): h = min(g, 7) * sigmoid(1.702 * min(g, 7)) * (clamp(u, -7, 7) + 1). */
static void swiglu_oai(float *h, const float *u, int n) {
    for (int i = 0; i < n; i++) {
        const float x = h[i] < 7.0f ? h[i] : 7.0f;
        const float y = u[i] < -7.0f ? -7.0f : u[i] > 7.0f ? 7.0f : u[i];
        h[i] = x / (1.0f + expf(-1.702f * x)) * (y + 1.0f);
    }
}

/* Inkling 2's expert activation (llama.cpp build_moe_ffn LLM_FFN_SITU):
 * h = b tanh(g / b) sigmoid(g) * lb tanh(u / lb), the up factor bare when
 * lb is 0. */
static void situ(float *h, const float *u, int n, float b, float lb) {
    for (int i = 0; i < n; i++) {
        const float g = h[i];
        const float up = lb > 0.0f ? lb * tanhf(u[i] / lb) : u[i];
        h[i] = b * tanhf(g / b) / (1.0f + expf(-g)) * up;
    }
}

/* GELU with the tanh approximation (Gemma 4's experts, act_type 2), as
 * ffn.c's ffn_activate. */
static void gelu_tanh(float *x, int n) {
    const float c = 0.79788456080286535587989211986876f, a = 0.044715f;
    for (int i = 0; i < n; i++) {
        const float v = x[i];
        x[i] = 0.5f * v * (1.0f + tanhf(c * v * (1.0f + a * v * v)));
    }
}

static void act_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const MoEPlan *m = (const MoEPlan *)arg;
    for (int us = start; us < end; us++) {
        if (m->ext && m->ext[m->use_exp[us]]) continue;
        const TnMoEExpertJob *jb = m->r->experts + m->use_exp[us];
        float *h = m->g + m->use_off[us];
        float *u = m->u + m->use_off[us];
        void *dst = m->hq + m->hq_off[us];
        if (jb->b_gate) tn_vec_add(h, h, jb->b_gate, jb->hdim);
        if (jb->b_up && jb->w_gate) tn_vec_add(u, u, jb->b_up, jb->hdim);
        if (jb->b_up && !jb->w_gate) tn_vec_add(h, h, jb->b_up, jb->hdim);
        if (m->act_type == 3 && jb->w_gate) {
            swiglu_oai(h, u, jb->hdim);
        } else if (m->act_type == 4 && jb->w_gate) {
            situ(h, u, jb->hdim, m->situ_b, m->situ_lb);
        } else {
            if (m->act_type == 1)      tn_relu2(h, jb->hdim);
            else if (m->act_type == 2) gelu_tanh(h, jb->hdim);
            else                       tn_silu(h, jb->hdim);
            if (jb->w_gate) tn_vec_mul(h, h, u, jb->hdim);
        }
        if (m->gemm[m->use_exp[us]]) continue;   /* its down GEMM quantizes h itself */
        if (is_float(jb->down_type))
            memcpy(dst, h, (size_t)jb->hdim * sizeof(float));
        else if (is_kquant(jb->down_type))
            tn_quantize_q8k((TnQ8KActBlock *)dst, h, jb->hdim / 256);
        else
            tn_quantize_q8_0_act((TnQ8_0ActBlock *)dst, h, jb->hdim / 32);
    }
}

/* ── phase 2: down projections, then each row's weighted sum ────────────── */

/* Items are output elements. Expert-outer: each thread streams one
 * contiguous row range of one down matrix at a time (hardware-prefetch
 * friendly) and dots each row against every use of that expert. Then, for
 * its own range, each x row adds weight * dot pick by pick in pick order,
 * so a row's sum does not depend on what else is in the batch. */
/* One row: no weight is shared between rows, so each pick's dots go
 * straight into out, pick by pick (the same arithmetic as phase2_task's
 * reduction, without the dot scratch). */
static void phase2_one_row(const MoEPlan *m, int start, int end) {
    const TnMoERows *r = m->r;
    for (int p = 0; p < r->n_pick; p++) {
        const int us = m->row_use[p];
        if (us < 0) continue;
        const TnMoEExpertJob *jb = r->experts + m->use_exp[us];
        const size_t rb = row_bytes(jb->down_type, jb->hdim);
        const void *hq = m->hq + m->hq_off[us];
        const float wgt = r->weight[p];
        for (int o = start; o < end; o++) {
            if (o + MOE_PF_ROWS < end)
                prefetch_row(jb->w_down + (size_t)(o + MOE_PF_ROWS) * rb, rb);
            const float d = rowdot(jb->down_type, jb->w_down + (size_t)o * rb, hq,
                                   jb->hdim, m->vq4, m->vq8);
            r->out[o] += wgt * (jb->b_down ? d + jb->b_down[o] : d);
        }
    }
}

static void phase2_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const MoEPlan *m = (const MoEPlan *)arg;
    const TnMoERows *r = m->r;
    const size_t dim = (size_t)m->dim;
    if (r->n_rows == 1 && !m->ext) { phase2_one_row(m, start, end); return; }
    for (int a = 0; m->phase != 2 && a < m->n_act; a++) {
        if (m->gemm[m->act[a]]) continue;   /* its down dots are in dd already */
        if (m->ext && m->ext[m->act[a]]) continue;   /* the other side's (ext_y) */
        const TnMoEExpertJob *jb = r->experts + m->act[a];
        const size_t rb = row_bytes(jb->down_type, jb->hdim);
        const int i0 = m->act_uses[a], i1 = m->act_uses[a + 1];
        const int kq = i1 - i0 > 1 && has_kq_multi(jb->down_type);
        for (int o = start; o < end; o++) {
            if (o + MOE_PF_ROWS < end)
                prefetch_row(jb->w_down + (size_t)(o + MOE_PF_ROWS) * rb, rb);
            const uint8_t *row = jb->w_down + (size_t)o * rb;
            if (kq) {
                for (int i = i0; i < i1; i += MOE_KQ_CHUNK) {
                    const int n = i1 - i < MOE_KQ_CHUNK ? i1 - i : MOE_KQ_CHUNK;
                    float dk[MOE_KQ_CHUNK];
                    kq_multidot(jb->down_type, row, m->hk_of + i, n, jb->hdim, m->vq4, dk);
                    for (int k = 0; k < n; k++) m->dd[(size_t)(i + k) * dim + (size_t)o] = dk[k];
                }
                continue;
            }
            for (int i = i0; i < i1; i++) {
                const int us = m->use_of[i];
                m->dd[(size_t)i * dim + (size_t)o] =
                    rowdot(jb->down_type, row, m->hq + m->hq_off[us], jb->hdim, m->vq4, m->vq8);
            }
        }
    }
    for (int k = 0; m->phase != 1 && k < r->n_rows; k++) {
        float *out = r->out + (size_t)k * r->out_stride;
        for (int p = 0; p < r->n_pick; p++) {
            const int us = m->row_use[(size_t)k * (size_t)r->n_pick + (size_t)p];
            if (us < 0) continue;
            const float wgt = r->weight[(size_t)k * (size_t)r->n_pick + (size_t)p];
            const float *d = m->ext && m->ext[m->use_exp[us]]
                             ? m->ext_y + (size_t)m->ext_at[m->use_pos[us]] * dim
                             : m->dd + (size_t)m->use_pos[us] * dim;
            const float *bd = r->experts[m->use_exp[us]].b_down;
            if (bd) for (int o = start; o < end; o++) out[o] += wgt * (d[o] + bd[o]);
            else    for (int o = start; o < end; o++) out[o] += wgt * d[o];
        }
    }
}

/* ── plan ────────────────────────────────────────────────────────────────── */

/* Uses of one expert from which it runs as three multi-token GEMMs
 * (parallel_matmul_q8a_tokens: the 4x4 VNNI tile, or AMX tiles where the
 * CPU has them) instead of phase 1's row dots. Q8_0 only: K-quant experts
 * with two or more uses take the multi-vector row dots in the phases
 * (kq_multidot), and Q5 has no multi-token kernel. */
#define MOE_GEMM_MIN_USES 4

static int expert_gemm_ok(const TnMoEExpertJob *jb, int n_uses) {
    return n_uses >= MOE_GEMM_MIN_USES && jb->w_gate && jb->gate_type == GGUF_TYPE_Q8_0 &&
           jb->up_type == GGUF_TYPE_Q8_0 && jb->down_type == GGUF_TYPE_Q8_0;
}

/* Numbers the uses, groups them by expert and sizes the scratch. Returns 0,
 * or -1 on allocation failure or a batch too large for int offsets. */
static int plan_build(MoEPlan *m, const TnMoERows *r, int dim) {
    const int ne = r->n_experts;
    const size_t n_slots = (size_t)r->n_rows * (size_t)r->n_pick;
    if (n_slots > (size_t)INT_MAX / 8 || (size_t)ne > (size_t)INT_MAX / 8) return -1;
    size_t n_int = 5 * (size_t)ne + 2 + 6 * n_slots;
    int *ib = (int *)tn_thread_buf(&s_plan_buf, n_int * sizeof(int));
    if (!ib) return -1;
    m->act = ib;               ib += ne;
    m->act_first = ib;         ib += ne + 1;
    m->act_uses = ib;          ib += ne + 1;
    int *fill = ib;            ib += ne;   /* uses per expert, then next place in use_of */
    m->gemm = ib;              ib += ne;
    m->use_of = ib;            ib += n_slots;
    m->use_row = ib;           ib += n_slots;
    m->use_exp = ib;           ib += n_slots;
    m->use_off = ib;           ib += n_slots;
    m->use_pos = ib;           ib += n_slots;
    m->row_use = ib;
    m->hq_off = (size_t *)tn_thread_buf(&s_hq_off_buf, (n_slots ? n_slots : 1) * sizeof(size_t));
    if (!m->hq_off) return -1;

    /* Step 1: number the uses row by row and count each expert's. */
    for (int e = 0; e < ne; e++) fill[e] = 0;
    m->n_uses = 0;
    for (size_t i = 0; i < n_slots; i++) {
        const int e = r->pick[i];
        m->row_use[i] = -1;
        if (e < 0 || e >= ne) continue;
        const int us = m->n_uses++;
        m->row_use[i] = us;
        m->use_row[us] = (int)(i / (size_t)r->n_pick);
        m->use_exp[us] = e;
        fill[e]++;
    }

    /* Step 2: the active experts in ascending order, how each runs, its
     * phase-1 rows (none for a GEMM expert) and its uses' places in use_of. */
    m->n_act = 0;
    m->act_first[0] = 0;
    m->act_uses[0] = 0;
    long long rows = 0;
    int gemm_max = 0;
    for (int e = 0; e < ne; e++) {
        m->gemm[e] = 0;
        if (!fill[e]) continue;
        const int a = m->n_act++;
        m->act[a] = e;
        const int ext = m->ext && m->ext[e];   /* no phase-1 rows: the other side runs it */
        m->gemm[e] = !ext && r->n_rows > 1 && expert_gemm_ok(&r->experts[e], fill[e]);
        if (m->gemm[e] && fill[e] > gemm_max) gemm_max = fill[e];
        if (!m->gemm[e] && !ext) rows += r->experts[e].hdim;
        if (rows > INT_MAX) return -1;
        m->act_first[a + 1] = (int)rows;
        m->act_uses[a + 1] = m->act_uses[a] + fill[e];
        fill[e] = m->act_uses[a];
    }
    for (int us = 0; us < m->n_uses; us++) {
        const int pos = fill[m->use_exp[us]]++;
        m->use_of[pos] = us;
        m->use_pos[us] = pos;
    }

    /* Step 3: hidden vectors in use_of order, so one expert's are
     * contiguous ([uses][hdim], what its GEMMs read and write). */
    long long off = 0;
    size_t hq_total = 0;
    for (int i = 0; i < m->n_uses; i++) {
        const int us = m->use_of[i];
        const TnMoEExpertJob *jb = &r->experts[m->use_exp[us]];
        m->use_off[us] = (int)off;
        m->hq_off[us] = hq_total;
        off += jb->hdim;
        /* Rounded so the next use's vector, F32 for a float down matrix,
         * starts aligned whatever the block size before it. */
        hq_total += (act_bytes(jb->down_type, jb->hdim) + 63) & ~(size_t)63;
        if (off > INT_MAX) return -1;
    }

    /* Step 4: scratch. */
    const size_t floats = off > 0 ? (size_t)off : 1;
    m->g  = (float *)tn_thread_buf(&s_g_buf, floats * sizeof(float));
    m->u  = (float *)tn_thread_buf(&s_u_buf, floats * sizeof(float));
    m->hq = (unsigned char *)tn_thread_buf(&s_hq_buf, hq_total ? hq_total : 1);
    m->dd = (float *)tn_thread_buf(&s_dd_buf, ((r->n_rows > 1 || m->ext) && m->n_uses
                                               ? (size_t)m->n_uses : 1) *
                                              (size_t)dim * sizeof(float));
    m->xg = (float *)tn_thread_buf(&s_xg_buf, (size_t)(gemm_max ? gemm_max : 1) * (size_t)dim *
                                              sizeof(float));
    m->xk = (TnQ8KActBlock *)tn_thread_buf(&s_xk_buf, (size_t)r->n_rows * (size_t)(dim / 256 + 1) *
                                                      sizeof(TnQ8KActBlock));
    m->x0 = (TnQ8_0ActBlock *)tn_thread_buf(&s_x0_buf, (size_t)r->n_rows * (size_t)(dim / 32 + 1) *
                                                       sizeof(TnQ8_0ActBlock));
    if (!(m->g && m->u && m->hq && m->dd && m->xg && m->xk && m->x0)) return -1;

    /* Step 5: the Q8K vectors of each use, in use_of order, for the K-quant
     * multi-vector dots (a use's x row; its hidden vector in hq). */
    m->xk_of = (const TnQ8KActBlock **)tn_thread_buf(&s_kq_buf, 2 * (n_slots ? n_slots : 1) *
                                                                 sizeof(TnQ8KActBlock *));
    if (!m->xk_of) return -1;
    m->hk_of = m->xk_of + n_slots;
    for (int i = 0; i < m->n_uses; i++) {
        const int us = m->use_of[i];
        m->xk_of[i] = m->xk + (size_t)m->use_row[us] * (size_t)(dim / 256);
        m->hk_of[i] = (const TnQ8KActBlock *)(m->hq + m->hq_off[us]);
    }
    return 0;
}

/* The gate and up GEMMs of every GEMM expert (pass 0), or their down GEMMs
 * (pass 1), each over the expert's uses. Each output equals phase 1's or
 * phase 2's row dot for that use, bit for bit: the same integer dots on the
 * same quantized vectors (test_q8a_tokens.c holds the tiles to the row dot).
 * Returns 0, or -1 when a GEMM refuses its arguments. */
static int gemm_pass(MoEPlan *m, int pass, ThreadPool *tp) {
    const TnMoERows *r = m->r;
    for (int a = 0; a < m->n_act; a++) {
        const int e = m->act[a];
        if (!m->gemm[e]) continue;
        const TnMoEExpertJob *jb = r->experts + e;
        const int i0 = m->act_uses[a], n = m->act_uses[a + 1] - i0;
        float *h = m->g + m->use_off[m->use_of[i0]];
        if (pass == 1) {
            if (parallel_matmul_q8a_tokens(m->dd + (size_t)i0 * (size_t)m->dim, h, jb->w_down,
                                           GGUF_TYPE_Q8_0, jb->hdim, m->dim, n, tp) != 0)
                return -1;
            continue;
        }
        for (int i = 0; i < n; i++)
            memcpy(m->xg + (size_t)i * (size_t)m->dim,
                   r->x + (size_t)m->use_row[m->use_of[i0 + i]] * r->x_stride,
                   (size_t)m->dim * sizeof(float));
        if (parallel_matmul_q8a_tokens(h, m->xg, jb->w_gate, GGUF_TYPE_Q8_0, m->dim, jb->hdim, n,
                                       tp) != 0 ||
            parallel_matmul_q8a_tokens(m->u + m->use_off[m->use_of[i0]], m->xg, jb->w_up,
                                       GGUF_TYPE_Q8_0, m->dim, jb->hdim, n, tp) != 0)
            return -1;
    }
    return 0;
}

/* --imatrix-collect (quant/imatrix_collect.h): every use's input row to its
 * expert's gate and up matrices, and its hidden vector to the down matrix,
 * use by use in row order, on the dispatching thread.  The hook tells the
 * experts apart by their weight pointers. */
static void imatrix_rows(const MoEPlan *m) {
    const TnMoERows *r = m->r;
    for (int us = 0; us < m->n_uses; us++) {
        if (m->ext && m->ext[m->use_exp[us]]) continue;   /* run elsewhere: no hidden vector here */
        const TnMoEExpertJob *jb = r->experts + m->use_exp[us];
        const float *x = r->x + (size_t)m->use_row[us] * r->x_stride;
        if (jb->w_gate) tn_imatrix_hook((const tn_i8 *)jb->w_gate, x, m->dim, 1);
        tn_imatrix_hook((const tn_i8 *)jb->w_up, x, m->dim, 1);
        tn_imatrix_hook((const tn_i8 *)jb->w_down, m->g + m->use_off[us], jb->hdim, 1);
    }
}

/* moe_experts_forward_rows_ext's hand-off: the external experts' uses in
 * use_of order (expert ascending, then row) as the lists launch gets, and
 * each one's row of the outputs (ext_at, by use_of place). The rows' Q8_K
 * activations are in m->xk. 0, or -1 (launch not called) for an external
 * expert this side cannot hand off: gate/up not on Q8_K activations. */
static TN_THREAD_LOCAL TnThreadBuf s_ext_buf;   /* ext_at, then the two lists */

static int ext_launch(MoEPlan *m, const TnMoEExternal *ext) {
    const size_t nu = m->n_uses ? (size_t)m->n_uses : 1;
    int *ib = (int *)tn_thread_buf(&s_ext_buf, 3 * nu * sizeof(int));
    if (!ib) return -1;
    m->ext_at = ib;
    int *expert = ib + nu, *row = ib + 2 * nu, n_ext = 0;
    for (int i = 0; i < m->n_uses; i++) {
        const int us = m->use_of[i], e = m->use_exp[us];
        if (!m->ext[e]) continue;
        const TnMoEExpertJob *jb = m->r->experts + e;
        if ((jb->w_gate && !is_kquant(jb->gate_type)) || !is_kquant(jb->up_type)) return -1;
        m->ext_at[i] = n_ext;
        expert[n_ext] = e;
        row[n_ext++] = m->use_row[us];
    }
    const size_t xq_row = (size_t)(m->dim / 256) * sizeof(TnQ8KActBlock);
    return ext->launch(ext->arg, m->xk, xq_row, n_ext, expert, row);
}

/* moe_experts_forward_rows, with ext (NULL: none) naming the experts
 * another side runs (moe_experts_forward_rows_ext); situ_b and situ_lb are
 * act_type 4's betas (Inkling 2), 0 otherwise. */
static int forward_rows(const TnMoERows *r, int dim, int act_type, float situ_b, float situ_lb,
                        ThreadPool *tp, const TnMoEExternal *ext) {
    if (!r || !r->out || !r->x || !r->experts || !r->pick || !r->weight || r->n_rows <= 0 ||
        r->n_pick <= 0 || r->n_experts <= 0 || dim <= 0)
        return -1;
    if (ext && (!ext->ext_of || !ext->launch || !ext->wait || dim % 256)) return -1;
    MoEPlan m;
    memset(&m, 0, sizeof(m));
    m.r = r;
    m.dim = dim;
    m.act_type = act_type;
    m.situ_b = situ_b;
    m.situ_lb = situ_lb;
    m.ext = ext ? ext->ext_of : NULL;
    if (plan_build(&m, r, dim) != 0) return -1;
    if (m.n_uses == 0 && !ext) return 0;

    /* Quantize every x row once per format an active gate/up matrix reads. */
    int need_k = 0, need_0 = 0;
    for (int a = 0; a < m.n_act; a++) {
        const TnMoEExpertJob *jb = r->experts + m.act[a];
        need_k |= ((jb->w_gate && is_kquant(jb->gate_type)) || is_kquant(jb->up_type));
        need_0 |= ((jb->w_gate && !is_kquant(jb->gate_type) && !is_float(jb->gate_type)) ||
                   (!is_kquant(jb->up_type) && !is_float(jb->up_type)));
    }
    for (int k = 0; k < r->n_rows; k++) {
        const float *x = r->x + (size_t)k * r->x_stride;
        if (need_k) tn_quantize_q8k(m.xk + (size_t)k * (size_t)(dim / 256), x, dim / 256);
        if (need_0) tn_quantize_q8_0_act(m.x0 + (size_t)k * (size_t)(dim / 32), x, dim / 32);
    }
    m.vq4 = tn_q4k_vnni_ok();
    m.vq8 = tn_q8_0_act_vnni_ok();
    if (ext && ext_launch(&m, ext) != 0) return -1;   /* launch not called, or it failed */

    /* NB: a GEMM failure after phase 1 leaves out unchanged (only phase 2
     * writes it), so the caller's fallback still sees the original rows.
     * With ext, wait is called on every path after a launch. */
    if (m.act_first[m.n_act] > 0)
        threadpool_dispatch_chunked(tp, phase1_task, &m, m.act_first[m.n_act], 0);
    int rc = gemm_pass(&m, 0, tp);
    if (rc == 0) {
        /* A one-row step's few uses (top-k + shared) stay on this thread: a
         * dispatch would cost more than the work (~11K elements per layer). */
        if (m.n_uses >= MOE_ACT_DISPATCH_USES)
            threadpool_dispatch_chunked(tp, act_task, &m, m.n_uses, 1);
        else
            act_task(&m, 0, 0, m.n_uses);
        if (tn_imatrix_hook) imatrix_rows(&m);
        rc = gemm_pass(&m, 1, tp);
    }
    if (!ext) {
        if (rc == 0) threadpool_dispatch_chunked(tp, phase2_task, &m, dim, 0);
        return rc;
    }
    /* The other side's outputs join the sum: this side's down dots first,
     * then the wait, then every row's sum in pick order. */
    if (rc == 0) {
        m.phase = 1;
        threadpool_dispatch_chunked(tp, phase2_task, &m, dim, 0);
    }
    m.ext_y = ext->wait(ext->arg);
    if (rc != 0 || !m.ext_y) return -1;
    m.phase = 2;
    threadpool_dispatch_chunked(tp, phase2_task, &m, dim, 0);
    return 0;
}

int moe_experts_forward_rows(const TnMoERows *r, int dim, int act_type, ThreadPool *tp) {
    return forward_rows(r, dim, act_type, 0.0f, 0.0f, tp, NULL);
}

int moe_experts_forward_rows_situ(const TnMoERows *r, int dim, float beta, float linear_beta,
                                  ThreadPool *tp) {
    if (!(beta > 0.0f) || !(linear_beta >= 0.0f)) return -1;
    return forward_rows(r, dim, 4, beta, linear_beta, tp, NULL);
}

int moe_experts_forward_rows_ext(const TnMoERows *r, int dim, int act_type, ThreadPool *tp,
                                 const TnMoEExternal *ext) {
    if (!ext) return -1;
    return forward_rows(r, dim, act_type, 0.0f, 0.0f, tp, ext);
}

int moe_expert_reference(const TnMoEExpertJob *job, const float *x, int n, int dim, int act_type,
                         void *xq, float *y) {
    if (!job || !x || n <= 0 || dim <= 0 || dim % 256 || !xq || !y) return -1;
    if ((job->w_gate && !is_kquant(job->gate_type)) || !is_kquant(job->up_type)) return -1;
    /* Each row alone as a one-pick row of weight 1: 0 + 1 * d is d, the
     * expert's own output, and its activations are the ones forward_rows
     * hands an external side (m->xk, tn_quantize_q8k per row). */
    const int p0 = 0;
    const float w1 = 1.0f;
    for (int k = 0; k < n; k++) {
        const float *xk = x + (size_t)k * (size_t)dim;
        float *yk = y + (size_t)k * (size_t)dim;
        tn_quantize_q8k((TnQ8KActBlock *)xq + (size_t)k * (size_t)(dim / 256), xk, dim / 256);
        memset(yk, 0, (size_t)dim * sizeof(float));
        TnMoERows r1 = { yk, xk, (size_t)dim, (size_t)dim, 1, job, 1, &p0, &w1, 1 };
        if (forward_rows(&r1, dim, act_type, 0.0f, 0.0f, NULL, NULL) != 0) return -1;
    }
    return 0;
}

int moe_experts_forward(float *out, const float *x,
                        const TnMoEExpertJob *jobs, int n_jobs,
                        int dim, int act_type, ThreadPool *tp) {
    if (!out || !x || !jobs || n_jobs <= 0 || dim <= 0) return -1;
    /* One row whose picks are the jobs, in order, at their own weights. */
    int *pick = (int *)tn_thread_buf(&s_one_buf, (size_t)n_jobs * (sizeof(int) + sizeof(float)));
    if (!pick) return -1;
    float *wgt = (float *)(pick + n_jobs);
    for (int j = 0; j < n_jobs; j++) { pick[j] = j; wgt[j] = jobs[j].weight; }
    TnMoERows r = { out, x, (size_t)dim, (size_t)dim, 1, jobs, n_jobs, pick, wgt, n_jobs };
    return moe_experts_forward_rows(&r, dim, act_type, tp);
}
