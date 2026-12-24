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
#include "math/matmul_q4k_x8.h"
#include "math/q6k_amx.h"
#include "math/mxfp4_amx.h"
#include "math/q8_0_amx.h"
#include "math/q8_0_act.h"
#include "math/simd_dispatch.h"
#include "core/gguf_quant.h"
#include "core/gguf_reader.h"
#include "core/platform.h"
#include "transformer/dense_matmul_dispatch.h"   /* tn_imatrix_hook */
#include "memory/thread_buf.h"

#include <limits.h>
#include <math.h>
#include <stdatomic.h>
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
static TN_THREAD_LOCAL TnThreadBuf s_kq_buf;           /* xk_of, hk_of, x0_of, h0_of   */
static TN_THREAD_LOCAL TnThreadBuf s_x8_buf;           /* x8u, x8d, ha_at, x8_first    */
static TN_THREAD_LOCAL TnThreadBuf s_xa_buf, s_ha_buf; /* x8 experts' Q8K x, hidden    */
static TN_THREAD_LOCAL TnThreadBuf s_x0g_buf;          /* MXFP4 units' Q8_0 x rows     */
static TN_THREAD_LOCAL TnThreadBuf s_x8s_buf;          /* tn_q4k_x8_unit scratch       */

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
    const TnQ8_0ActBlock **x0_of;  /* [n_uses] in use_of order: the use's x row as Q8_0, and */
    const TnQ8_0ActBlock **h0_of;  /* its hidden vector (read only for an MXFP4 down) */
    /* Experts in the x8 form (TN_MOE_TYPE_Q4K_X8): every use runs the x8
     * units (x8_task), never phase 1's or phase 2's row dots. A Q6_K down
     * matrix with enough uses on an AMX CPU (q6k_tile_down) joins x8_task's
     * down pass too, on the Q6_K tile unit. */
    unsigned char *x8u;  /* [n_experts] 1: gate and up run in x8_task's first pass */
    unsigned char *x8d;  /* [n_experts] 1: down runs in x8_task's down pass */
    int x8d_any;         /* some active expert's down does: its dots go through dd */
    TnQ8KActBlock *xa;   /* [n_uses][dim / 256] each use's x row, in use_of order */
    TnQ8_0ActBlock *x0g; /* [n_uses][dim / 32] the same as Q8_0 (MXFP4 units), or NULL */
    TnQ8KActBlock *ha;   /* [n_uses][hdim / 256] an x8-down use's hidden vector (use_of) */
    int *ha_at;          /* [n_uses] by use_of place: its block offset in ha */
    int *x8_first;       /* [n_act + 1] x8_task item where act[a]'s units start */
    int x8_pass;         /* x8_task: 0 gate and up, 1 down */
    int x8_amx;          /* x8_task: some x8 unit of the pass runs AMX tiles (16+ uses) */
    int x8_q6;           /* x8_task: the down pass has a Q6_K tile unit */
    int be;              /* tn_mxfp4_be_ok(): MXFP4 experts run the block-exact units */
    int be_next;         /* MXFP4 units prefetch the matrix's next unit (be_next_ok) */
    int p1_items;        /* phase1_x8_task: its first p1_items items are phase 1's chunks */
    int p1_rows;         /* phase 1's rows (act_first[n_act]) */
    uint8_t *x8_scratch; /* one tn_q4k_x8_unit_scratch_bytes slice per thread */
    size_t x8_scratch_per;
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

/* A Q8_0 expert under tn_q8_0_f32_activations (tests only): forward_rows
 * gives its jobs this type, which never leaves this file, and its rows are
 * dequantized and dotted against the F32 activations as an F32 expert's
 * are (q8_0_f32_rowdot), so the result has an F32 copy's bits without the
 * copy. */
#define MOE_TYPE_Q8_0_F32 1002

/* Types whose dots read the F32 activations themselves. */
static int takes_f32(int type) { return is_float(type) || type == MOE_TYPE_Q8_0_F32; }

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
    case MOE_TYPE_Q8_0_F32: return (size_t)(n_inner / 32) * 34;
    case GGUF_TYPE_MXFP4: return (size_t)(n_inner / 32) * TN_MXFP4_BYTES;
    default:             return 0;
    }
}

/* bytes of activation blocks needed to quantize an n-vector for `type` */
static size_t act_bytes(int type, int n) {
    if (takes_f32(type)) return (size_t)n * sizeof(float);
    if (type == TN_MOE_TYPE_Q4K_X8) return (size_t)(n / 256) * sizeof(TnQ8KActBlock);
    return is_kquant(type) ? (size_t)(n / 256) * sizeof(TnQ8KActBlock)
                           : (size_t)(n / 32)  * sizeof(TnQ8_0ActBlock);
}

int moe_experts_type_ok(int type, int n_inner) {
    if (n_inner <= 0) return 0;
    if (is_float(type)) return 1;
    if (type == TN_MOE_TYPE_Q4K_X8) return n_inner % 256 == 0;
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

static TN_THREAD_LOCAL TnThreadBuf s_q8f_buf;   /* q8_0_f32_rowdot's dequantized row */

/* A MOE_TYPE_Q8_0_F32 row against F32 activations: the whole row
 * dequantized as gguf_dequant makes an F32 copy, then that copy's
 * tn_vec_dot. Slow, and only tests reach it. */
static float q8_0_f32_rowdot(const uint8_t *row, const float *x, int n) {
    float *buf = (float *)tn_thread_buf(&s_q8f_buf, (size_t)n * sizeof(float));
    if (!buf || gguf_dequant(buf, row, GGUF_TYPE_Q8_0, (size_t)n) != 0) return NAN;
    return tn_vec_dot(buf, x, n);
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
    case MOE_TYPE_Q8_0_F32: return q8_0_f32_rowdot(row, (const float *)acts, n_inner);
    case GGUF_TYPE_MXFP4:
        return tn_dot_mxfp4_q8_0(row, (const TnQ8_0ActBlock *)acts, n_inner / 32, vq8);
    default:             return 0.0f;   /* unreachable: filtered by job_ok */
    }
}

/* Uses from which the activation step is spread over the pool: below it
 * (one decode row: top-k + a shared expert) a dispatch costs more than the
 * ~11K elements of work. */
#define MOE_ACT_DISPATCH_USES 16

/* Uses taken per call of the K-quant multi-vector row dots below. */
#define MOE_KQ_CHUNK 16

/* Weight types with a multi-vector row dot (kq_multidot): the K-quants
 * and IQ2_XXS (Nemotron-H's experts, 2026-12-03). */
static int has_kq_multi(int type) {
    return type == GGUF_TYPE_Q4_K || type == GGUF_TYPE_Q6_K || type == GGUF_TYPE_IQ2_XXS;
}

/* Weight types with a multi-vector row dot over Q8_0 activations
 * (mxfp4_multidot): GPT-OSS's MXFP4 experts. */
static int has_q8_multi(int type) { return type == GGUF_TYPE_MXFP4; }

static inline void mxfp4_multidot(const uint8_t *row, const TnQ8_0ActBlock *const *acts, int n,
                                  int n_inner, int vq8, float *out) {
    tn_dot_mxfp4_q8_0_multi(row, acts, n, n_inner / 32, vq8, out);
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
    if (takes_f32(type)) return m->r->x + (size_t)row * m->r->x_stride;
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
            const uint8_t *grow = jb->w_gate + li * gb, *urow = jb->w_up + li * ub;
            const int i0 = m->act_uses[a], i1 = m->act_uses[a + 1];
            const int q8m = has_q8_multi(jb->gate_type) && has_q8_multi(jb->up_type);
            const int kqm = has_kq_multi(jb->gate_type) && has_kq_multi(jb->up_type);
            if (i1 - i0 > 1 && (q8m || kqm)) {
                for (int i = i0; i < i1; i += MOE_KQ_CHUNK) {
                    const int n = i1 - i < MOE_KQ_CHUNK ? i1 - i : MOE_KQ_CHUNK;
                    float dg[MOE_KQ_CHUNK], du[MOE_KQ_CHUNK];
                    if (q8m) {
                        mxfp4_multidot(grow, m->x0_of + i, n, m->dim, m->vq8, dg);
                        mxfp4_multidot(urow, m->x0_of + i, n, m->dim, m->vq8, du);
                    } else {
                        kq_multidot(jb->gate_type, grow, m->xk_of + i, n, m->dim, m->vq4, dg);
                        kq_multidot(jb->up_type, urow, m->xk_of + i, n, m->dim, m->vq4, du);
                    }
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
        if (m->x8d && m->x8d[m->use_exp[us]] && jb->down_type != GGUF_TYPE_MXFP4) {
            /* the x8 and Q6_K down units read ha */
            tn_quantize_q8k(m->ha + m->ha_at[m->use_pos[us]], h, jb->hdim / 256);
            continue;
        }
        if (takes_f32(jb->down_type))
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
    if (r->n_rows == 1 && !m->ext && !m->x8d_any) { phase2_one_row(m, start, end); return; }
    for (int a = 0; m->phase != 2 && a < m->n_act; a++) {
        if (m->gemm[m->act[a]]) continue;   /* its down dots are in dd already */
        if (m->x8d && m->x8d[m->act[a]]) continue;   /* so are x8_task's down pass's */
        if (m->ext && m->ext[m->act[a]]) continue;   /* the other side's (ext_y) */
        const TnMoEExpertJob *jb = r->experts + m->act[a];
        const size_t rb = row_bytes(jb->down_type, jb->hdim);
        const int i0 = m->act_uses[a], i1 = m->act_uses[a + 1];
        const int kq = i1 - i0 > 1 && has_kq_multi(jb->down_type);
        const int q8m = i1 - i0 > 1 && has_q8_multi(jb->down_type);
        for (int o = start; o < end; o++) {
            const uint8_t *row = jb->w_down + (size_t)o * rb;
            if (q8m) {
                for (int i = i0; i < i1; i += MOE_KQ_CHUNK) {
                    const int n = i1 - i < MOE_KQ_CHUNK ? i1 - i : MOE_KQ_CHUNK;
                    float dk[MOE_KQ_CHUNK];
                    mxfp4_multidot(row, m->h0_of + i, n, jb->hdim, m->vq8, dk);
                    for (int k = 0; k < n; k++) m->dd[(size_t)(i + k) * dim + (size_t)o] = dk[k];
                }
                continue;
            }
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

static TN_THREAD_LOCAL TnThreadBuf s_q8f_jobs;   /* q8_0_f32_rows' copy of the jobs */

/* *out: r with every Q8_0 gate, up and down matrix of its jobs as
 * MOE_TYPE_Q8_0_F32 (a copy of the job table; r's stays as it was), for
 * tn_q8_0_f32_activations. The switch covers Q8_0 alone, here as in the
 * dense kernels: K-quant experts, the x8 form among them
 * (TN_MOE_TYPE_Q4K_X8, a Q4_K repack), keep their Q8K activations, as a
 * dense Q4_K projection does, and a reference that needs F32 ones holds
 * F32 copies of them (test_vk_model's cpu_weights). Q8_0 experts have no
 * repacked form: the 16-row one (WEIGHT_TYPE_Q8_0_R16) is the dense
 * projections', which parallel_matmul_q8_0_r16_f32 runs under the switch.
 * An external side's experts are K-quants (ext_launch) and get Q8K rows
 * whatever the switch says. -1 only when the copy cannot be made. */
static int q8_0_f32_rows(const TnMoERows *r, TnMoERows *out) {
    TnMoEExpertJob *jobs = (TnMoEExpertJob *)tn_thread_buf(
        &s_q8f_jobs, (size_t)r->n_experts * sizeof(TnMoEExpertJob));
    if (!jobs) return -1;
    for (int e = 0; e < r->n_experts; e++) {
        TnMoEExpertJob j = r->experts[e];
        if (j.gate_type == GGUF_TYPE_Q8_0) j.gate_type = MOE_TYPE_Q8_0_F32;
        if (j.up_type == GGUF_TYPE_Q8_0) j.up_type = MOE_TYPE_Q8_0_F32;
        if (j.down_type == GGUF_TYPE_Q8_0) j.down_type = MOE_TYPE_Q8_0_F32;
        jobs[e] = j;
    }
    *out = *r;
    out->experts = jobs;
    return 0;
}

/* Rows an x8 unit covers: tn_q4k_x8_unit's 16, or 8 for a last group. */
#define MOE_X8_UNIT 16

/* Uses from which a Q6_K down runs on the AMX tile unit: the same bits either side (no 3-29). */
#define MOE_Q6K_TILE_USES 16

/* 1 when expert jb's down dots, n_uses of them for a model of width dim,
 * run in x8_task's down pass on the Q6_K tile unit (q6k_down_unit) rather
 * than phase 2's multi dot. */
static int q6k_tile_down(const TnMoEExpertJob *jb, int n_uses, int dim) {
    return jb->down_type == GGUF_TYPE_Q6_K && n_uses >= MOE_Q6K_TILE_USES && dim % 16 == 0 &&
           tn_q8_0_amx_ok();
}

/* 1 when expert jb's MXFP4 matrices run in x8_task's passes on the
 * block-exact units (tn_mxfp4_be_unit) at every use count, on a CPU where
 * tn_mxfp4_be_ok() (be) and for a model of width dim. The units' bits are
 * not the row dot's, so the choice is the device's (the AMX tier), never a
 * step's (3-29). */
static int mxfp4_be(const TnMoEExpertJob *jb, int be, int dim) {
    return be && jb->w_gate && jb->gate_type == GGUF_TYPE_MXFP4 &&
           jb->up_type == GGUF_TYPE_MXFP4 && jb->down_type == GGUF_TYPE_MXFP4 &&
           dim % 16 == 0 && jb->hdim % 16 == 0;
}

static atomic_llong g_q6k_tile_passes;   /* moe_experts_q6k_tile_passes */

long long moe_experts_q6k_tile_passes(void) {
    return atomic_load_explicit(&g_q6k_tile_passes, memory_order_relaxed);
}

/* Rows [r0, r0 + 16) of a Q6_K down matrix against all n of the expert's
 * hidden vectors (ha, nb blocks each) into dd rows (stride dim): whole
 * groups of 16 uses on the tile unit, the uses past them on the multi dot,
 * as matmul_q6k_amx_task does. NB: the caller holds the Q6_K tile
 * configuration (tn_q6k_amx_begin). */
static void q6k_down_unit(const uint8_t *w, int nb, int r0, const TnQ8KActBlock *ha, int n,
                          float *dd, size_t dim, void *scratch) {
    const size_t rb = (size_t)nb * TN_Q6K_BYTES;
    const int tg = n / 16;
    tn_q6k_amx_unit(w + (size_t)r0 * rb, rb, nb, ha, tg, dd + r0, dim, scratch);
    const TnQ8KActBlock *ap[16];
    float o[16];
    for (int r = r0; r < r0 + 16; r++)
        for (int t0 = 16 * tg; t0 < n; t0 += 16) {
            const int nt = n - t0 < 16 ? n - t0 : 16;
            for (int t = 0; t < nt; t++) ap[t] = ha + (size_t)(t0 + t) * nb;
            tn_dot_q6k_row_q8k_multi(w + (size_t)r * rb, ap, nt, nb, o);
            for (int t = 0; t < nt; t++) dd[(size_t)(t0 + t) * dim + r] = o[t];
        }
}

/* The x8 experts' units (x8_first, one item per 16 rows of the expert's
 * gate-and-up or down matrix), their uses' x rows gathered contiguous as
 * Q8K (xa, in use_of order: what a unit reads), the places of their x8-down
 * uses' hidden vectors in ha, and the units' per-thread scratch. Returns 0,
 * or -1 on allocation failure. */
static int x8_plan(MoEPlan *m, int threads) {
    const TnMoERows *r = m->r;
    const int ne = r->n_experts, nbx = m->dim / 256;
    unsigned char *f = (unsigned char *)tn_thread_buf(
        &s_x8_buf, 2 * (size_t)ne + ((size_t)m->n_uses + (size_t)m->n_act + 1) * sizeof(int) + 8);
    if (!f) return -1;
    m->x8u = f;
    m->x8d = f + ne;
    m->ha_at = (int *)(f + 2 * (size_t)ne + (size_t)(-(intptr_t)(f + 2 * ne) & 3));
    m->x8_first = m->ha_at + m->n_uses;
    int hb = 0, nbh_max = 0, q6 = 0, mx = 0, mx_nb = 0;
    for (int e = 0; e < ne; e++) m->x8u[e] = m->x8d[e] = 0;
    for (int a = 0; a < m->n_act; a++) {
        const int e = m->act[a];
        const TnMoEExpertJob *jb = r->experts + e;
        const int tile6 = q6k_tile_down(jb, m->act_uses[a + 1] - m->act_uses[a], m->dim);
        const int be = mxfp4_be(jb, m->be, m->dim);
        const int own = !(m->ext && m->ext[e]);
        m->x8u[e] = (jb->up_type == TN_MOE_TYPE_Q4K_X8 || be) && own;
        m->x8d[e] = (jb->down_type == TN_MOE_TYPE_Q4K_X8 || tile6 || be) && own;
        m->x8d_any |= m->x8d[e];
        q6 |= tile6 && m->x8d[e];
        mx |= be && own;
        if (be && jb->hdim / 32 > mx_nb) mx_nb = jb->hdim / 32;
        if (jb->hdim / 256 > nbh_max) nbh_max = jb->hdim / 256;
        for (int i = m->act_uses[a]; i < m->act_uses[a + 1]; i++) {
            m->ha_at[i] = hb;
            if (m->x8d[e] && !be) hb += jb->hdim / 256;
        }
    }
    m->xa = (TnQ8KActBlock *)tn_thread_buf(&s_xa_buf, ((size_t)m->n_uses * nbx + 1) *
                                                      sizeof(TnQ8KActBlock));
    m->ha = (TnQ8KActBlock *)tn_thread_buf(&s_ha_buf, ((size_t)hb + 1) * sizeof(TnQ8KActBlock));
    const size_t x0g_n = mx ? (size_t)m->n_uses * (size_t)(m->dim / 32) + 1 : 0;
    m->x0g = mx ? (TnQ8_0ActBlock *)tn_thread_buf(&s_x0g_buf, x0g_n * sizeof(TnQ8_0ActBlock))
                : NULL;
    if (mx && !m->x0g) return -1;
    const int nb_max = nbx > nbh_max ? nbx : nbh_max;
    m->x8_scratch_per = tn_q4k_x8_unit_scratch_bytes(nb_max);
    const size_t q6_per = (tn_q6k_amx_scratch_bytes(nbh_max) + 63) / 64 * 64;
    if (q6 && q6_per > m->x8_scratch_per) m->x8_scratch_per = q6_per;
    if (mx_nb < m->dim / 32) mx_nb = m->dim / 32;
    const size_t mx_per = (tn_mxfp4_be_scratch_bytes(mx_nb) + 63) / 64 * 64;
    if (mx && mx_per > m->x8_scratch_per) m->x8_scratch_per = mx_per;
    m->x8_scratch = (uint8_t *)tn_thread_buf(&s_x8s_buf, m->x8_scratch_per * (size_t)threads);
    return m->xa && m->ha && m->x8_scratch ? 0 : -1;
}

/* x8_task's units of pass `pass` (0: gate and up of every x8u expert, 1:
 * down of every x8d expert) into x8_first. Returns the unit count. */
static int x8_units(MoEPlan *m, int pass) {
    int n = 0, most = 0;
    m->x8_first[0] = 0;
    m->x8_q6 = 0;
    for (int a = 0; a < m->n_act; a++) {
        const int e = m->act[a];
        const TnMoEExpertJob *jb = m->r->experts + e;
        const int on = pass == 0 ? m->x8u[e] : m->x8d[e];
        const int q6 = on && pass == 1 && jb->down_type == GGUF_TYPE_Q6_K;
        const int rows = pass == 0 ? jb->hdim : m->dim;
        if (on) n += (rows + MOE_X8_UNIT - 1) / MOE_X8_UNIT;
        if (on && !q6 && m->act_uses[a + 1] - m->act_uses[a] > most)
            most = m->act_uses[a + 1] - m->act_uses[a];
        m->x8_q6 |= q6;
        m->x8_first[a + 1] = n;
    }
    m->x8_pass = pass;
    /* The tile unit takes groups of 16 uses (tn_q4k_x8_unit): below that
     * no unit needs the tile configuration, which costs a load and a
     * release per task. */
    m->x8_amx = most >= 16 && tn_q4k_x8_unit_amx();
    return n;
}

/* Pool threads from which an MXFP4 unit leaves the matrix's next unit
 * unprefetched: x8_task hands units out one at a time, so with many threads
 * the next unit is mostly another thread's, and the prefetch only adds
 * traffic (GPT-OSS-20B decode on a 48-core Xeon 8488C: +10% at 24 threads,
 * level at 32, -5% at 40, -11% at 48). A prefetch changes no result. */
#define MOE_BE_NEXT_THREADS 32

static int be_next_ok(int threads) { return threads < MOE_BE_NEXT_THREADS; }

/* 16 rows from r0 of an MXFP4 expert's gate and up matrices against its n
 * uses' x rows from use_of place i0 (pass 0, into g and u), or of its down
 * matrix against their hidden vectors (pass 1, into dd), on the
 * block-exact unit. One expert's uses are contiguous in x0g and in hq (one
 * rounded act_bytes apart: plan_build's step 3), so one stride serves. */
static void mxfp4_unit(const MoEPlan *m, const TnMoEExpertJob *jb, int i0, int n, int r0,
                       void *scratch) {
    const size_t as_x = (size_t)(m->dim / 32) * sizeof(TnQ8_0ActBlock);
    /* The rows read ahead: a gate unit's up rows, which this thread runs
     * next, then (be_next) the matrix's next 16 rows. */
    if (m->x8_pass == 0) {
        const int nb = m->dim / 32;
        const size_t rb = (size_t)nb * TN_MXFP4_BYTES, w0 = (size_t)r0 * rb;
        const uint8_t *next =
            m->be_next && r0 + 16 < jb->hdim ? jb->w_gate + w0 + 16 * rb : NULL;
        float *g = m->g + m->use_off[m->use_of[i0]] + r0;
        float *u = m->u + m->use_off[m->use_of[i0]] + r0;
        tn_mxfp4_be_unit(jb->w_gate + w0, rb, nb, m->x0g + (size_t)i0 * nb, as_x, n, g,
                         (size_t)jb->hdim, jb->w_up + w0, scratch);
        tn_mxfp4_be_unit(jb->w_up + w0, rb, nb, m->x0g + (size_t)i0 * nb, as_x, n, u,
                         (size_t)jb->hdim, next, scratch);
        return;
    }
    const int nb = jb->hdim / 32;
    const size_t rb = (size_t)nb * TN_MXFP4_BYTES, w0 = (size_t)r0 * rb;
    const size_t as_h = (act_bytes(GGUF_TYPE_MXFP4, jb->hdim) + 63) & ~(size_t)63;
    tn_mxfp4_be_unit(jb->w_down + w0, rb, nb, m->h0_of[i0], as_h, n,
                     m->dd + (size_t)i0 * m->dim + r0, (size_t)m->dim,
                     m->be_next && r0 + 16 < m->dim ? jb->w_down + w0 + 16 * rb : NULL,
                     scratch);
}

/* One x8 unit per item: 16 rows (or a last 8) of an x8 expert's gate and
 * up matrices against all of its uses' x rows (pass 0, into g and u), or of
 * its down matrix against all of its uses' hidden vectors (pass 1, into
 * dd). The kernel depends only on the use count, and every choice gives
 * the x8 GEMV's bits (tn_q4k_x8_unit), so a use's result is the same alone
 * in a step or beside any others. A Q6_K down's unit gives the Q6_K row
 * dot's bits (q6k_down_unit). The two tile kernels configure the tiles
 * differently, so a task switches the configuration where the kind of
 * unit changes. */
static void x8_task(void *arg, int thread_id, int start, int end) {
    const MoEPlan *m = (const MoEPlan *)arg;
    void *scratch = m->x8_scratch + (size_t)thread_id * m->x8_scratch_per;
    int cfg = 0;   /* tiles configured: 0 none, 1 tn_q8_0_amx_begin, 2 tn_q6k_amx_begin */
    int a = 0;
    for (int it = start; it < end; it++) {
        while (m->x8_first[a + 1] <= it) a++;
        const TnMoEExpertJob *jb = m->r->experts + m->act[a];
        const int i0 = m->act_uses[a], n = m->act_uses[a + 1] - i0;
        const int r0 = (it - m->x8_first[a]) * MOE_X8_UNIT;
        const int q6 = m->x8_pass == 1 && jb->down_type == GGUF_TYPE_Q6_K;
        const int mx = jb->up_type == GGUF_TYPE_MXFP4;
        const int want = q6 ? 2 : m->x8_amx ? 1 : 0;
        if (want && want != cfg) {
            if (cfg == 2) tn_q6k_amx_end();
            if (cfg == 1) tn_q8_0_amx_end();
            if (want == 2) tn_q6k_amx_begin();
            else           tn_q8_0_amx_begin();
            cfg = want;
        }
        if (q6) {
            q6k_down_unit(jb->w_down, jb->hdim / 256, r0, m->ha + m->ha_at[i0], n,
                          m->dd + (size_t)i0 * m->dim, (size_t)m->dim, scratch);
        } else if (mx) {
            mxfp4_unit(m, jb, i0, n, r0, scratch);
        } else if (m->x8_pass == 0) {
            const int nb = m->dim / 256, nr = jb->hdim - r0 < MOE_X8_UNIT ? 8 : MOE_X8_UNIT;
            const TnQ8KActBlock *xa = m->xa + (size_t)i0 * nb;
            const size_t gb = (size_t)(r0 / 8) * nb;
            float *g = m->g + m->use_off[m->use_of[i0]] + r0;
            float *u = m->u + m->use_off[m->use_of[i0]] + r0;
            if (jb->w_gate)
                tn_q4k_x8_unit((const TnQ4KX8Block *)jb->w_gate + gb, nr, nb, xa, n, g,
                               (size_t)jb->hdim, scratch);
            tn_q4k_x8_unit((const TnQ4KX8Block *)jb->w_up + gb, nr, nb, xa, n,
                           jb->w_gate ? u : g, (size_t)jb->hdim, scratch);
        } else {
            const int nb = jb->hdim / 256, nr = m->dim - r0 < MOE_X8_UNIT ? 8 : MOE_X8_UNIT;
            tn_q4k_x8_unit((const TnQ4KX8Block *)jb->w_down + (size_t)(r0 / 8) * nb, nr, nb,
                           m->ha + m->ha_at[i0], n, m->dd + (size_t)i0 * m->dim + r0,
                           (size_t)m->dim, scratch);
        }
    }
    if (cfg == 2) tn_q6k_amx_end();
    if (cfg == 1) tn_q8_0_amx_end();
}

/* Phase 2 with the x8 experts' down units folded in, for a step whose
 * units need no tiles (a decode step: one use each): item it is output rows
 * [16 it, 16 it + 16), whose x8 down dots this thread writes into dd just
 * before phase 2's reduction reads them. One dispatch, not two, with the
 * same units and so the same bits. */
static void phase2_x8_task(void *arg, int thread_id, int start, int end) {
    const MoEPlan *m = (const MoEPlan *)arg;
    for (int it = start; it < end; it++) {
        for (int a = 0; a < m->n_act; a++)
            if (m->x8_first[a + 1] > m->x8_first[a])
                x8_task(arg, thread_id, m->x8_first[a] + it, m->x8_first[a] + it + 1);
        const int r0 = it * MOE_X8_UNIT;
        phase2_task(arg, thread_id, r0, r0 + MOE_X8_UNIT < m->dim ? r0 + MOE_X8_UNIT : m->dim);
    }
}

/* Phase 1's rows (items below p1_items, in chunks of MOE_P1X8_ROWS) and
 * then pass 0's x8 units, in one dispatch of chunk 1. */
#define MOE_P1X8_ROWS 32
static void phase1_x8_task(void *arg, int thread_id, int start, int end) {
    const MoEPlan *m = (const MoEPlan *)arg;
    for (int it = start; it < end; it++) {
        if (it < m->p1_items) {
            /* Item it covers phase 1's rows [it * R, (it + 1) * R): the item
             * space is p1_items / R chunks; see forward_rows. */
            const int r0 = it * MOE_P1X8_ROWS;
            const int r1 = r0 + MOE_P1X8_ROWS < m->p1_rows ? r0 + MOE_P1X8_ROWS : m->p1_rows;
            phase1_task(arg, thread_id, r0, r1);
        } else {
            x8_task(arg, thread_id, it - m->p1_items, it - m->p1_items + 1);
        }
    }
}

/* Numbers the uses, groups them by expert and sizes the scratch. Returns 0,
 * or -1 on allocation failure or a batch too large for int offsets. */
static int plan_build(MoEPlan *m, const TnMoERows *r, int dim, int threads) {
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
        if (!m->gemm[e] && !ext && r->experts[e].up_type != TN_MOE_TYPE_Q4K_X8 &&
            !mxfp4_be(&r->experts[e], m->be, dim))
            rows += r->experts[e].hdim;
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
    int any_x8 = 0;
    for (int a = 0; a < m->n_act; a++)
        any_x8 |= r->experts[m->act[a]].up_type == TN_MOE_TYPE_Q4K_X8 ||
                  r->experts[m->act[a]].down_type == TN_MOE_TYPE_Q4K_X8 ||
                  q6k_tile_down(&r->experts[m->act[a]], m->act_uses[a + 1] - m->act_uses[a], dim) ||
                  mxfp4_be(&r->experts[m->act[a]], m->be, dim);
    m->dd = (float *)tn_thread_buf(&s_dd_buf, ((r->n_rows > 1 || m->ext || any_x8) && m->n_uses
                                               ? (size_t)m->n_uses : 1) *
                                              (size_t)dim * sizeof(float));
    m->xg = (float *)tn_thread_buf(&s_xg_buf, (size_t)(gemm_max ? gemm_max : 1) * (size_t)dim *
                                              sizeof(float));
    m->xk = (TnQ8KActBlock *)tn_thread_buf(&s_xk_buf, (size_t)r->n_rows * (size_t)(dim / 256 + 1) *
                                                      sizeof(TnQ8KActBlock));
    m->x0 = (TnQ8_0ActBlock *)tn_thread_buf(&s_x0_buf, (size_t)r->n_rows * (size_t)(dim / 32 + 1) *
                                                       sizeof(TnQ8_0ActBlock));
    if (!(m->g && m->u && m->hq && m->dd && m->xg && m->xk && m->x0)) return -1;

    /* Step 5: the Q8K and Q8_0 vectors of each use, in use_of order, for
     * the multi-vector dots (a use's x row; its hidden vector in hq). */
    const size_t n_of = n_slots ? n_slots : 1;
    m->xk_of = (const TnQ8KActBlock **)tn_thread_buf(&s_kq_buf, 4 * n_of * sizeof(void *));
    if (!m->xk_of) return -1;
    m->hk_of = m->xk_of + n_of;
    m->x0_of = (const TnQ8_0ActBlock **)(void *)(m->hk_of + n_of);
    m->h0_of = m->x0_of + n_of;
    for (int i = 0; i < m->n_uses; i++) {
        const int us = m->use_of[i];
        m->xk_of[i] = m->xk + (size_t)m->use_row[us] * (size_t)(dim / 256);
        m->hk_of[i] = (const TnQ8KActBlock *)(m->hq + m->hq_off[us]);
        m->x0_of[i] = m->x0 + (size_t)m->use_row[us] * (size_t)(dim / 32);
        m->h0_of[i] = (const TnQ8_0ActBlock *)(m->hq + m->hq_off[us]);
    }
    return any_x8 ? x8_plan(m, threads) : 0;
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

/* Whether job jb reads Q8_0 activations in all three matrices (the MoE
 * split's shared expert on the device, row 5-305). */
static int ext_q8_0_job(const TnMoEExpertJob *jb) {
    return jb->w_gate && jb->gate_type == GGUF_TYPE_Q8_0 && jb->up_type == GGUF_TYPE_Q8_0 &&
           jb->down_type == GGUF_TYPE_Q8_0;
}

/* moe_experts_forward_rows_ext's hand-off: the external experts' uses in
 * use_of order (expert ascending, then row) as the lists launch gets, and
 * each one's row of the outputs (ext_at, by use_of place). The rows' Q8_K
 * activations are in m->xk, their Q8_0 ones in m->x0. 0, or -1 (launch not
 * called) for an external expert this side cannot hand off: gate/up not on
 * Q8_K activations, unless all three matrices are Q8_0. */
static TN_THREAD_LOCAL TnThreadBuf s_ext_buf;   /* ext_at, then the two lists */

static int ext_launch(MoEPlan *m, const TnMoEExternal *ext) {
    const size_t nu = m->n_uses ? (size_t)m->n_uses : 1;
    int *ib = (int *)tn_thread_buf(&s_ext_buf, 3 * nu * sizeof(int));
    if (!ib) return -1;
    m->ext_at = ib;
    int *expert = ib + nu, *row = ib + 2 * nu, n_ext = 0, any_q8_0 = 0;
    for (int i = 0; i < m->n_uses; i++) {
        const int us = m->use_of[i], e = m->use_exp[us];
        if (!m->ext[e]) continue;
        const TnMoEExpertJob *jb = m->r->experts + e;
        const int q80 = ext_q8_0_job(jb);
        if (!q80 && ((jb->w_gate && !is_kquant(jb->gate_type)) || !is_kquant(jb->up_type)))
            return -1;
        any_q8_0 |= q80;
        m->ext_at[i] = n_ext;
        expert[n_ext] = e;
        row[n_ext++] = m->use_row[us];
    }
    const TnMoEExtActs acts = { m->xk, (size_t)(m->dim / 256) * sizeof(TnQ8KActBlock),
                                any_q8_0 ? m->x0 : NULL,
                                (size_t)(m->dim / 32) * sizeof(TnQ8_0ActBlock) };
    return ext->launch(ext->arg, &acts, n_ext, expert, row);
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
    /* tn_q8_0_f32_activations (tests only) reaches here too: one read a call, then the
     * same rows with the Q8_0 matrices as MOE_TYPE_Q8_0_F32 (q8_0_f32_rows). */
    TnMoERows rf;
    if (tn_q8_0_f32_activations) {
        if (q8_0_f32_rows(r, &rf) != 0) return -1;
        r = &rf;
    }
    MoEPlan m;
    memset(&m, 0, sizeof(m));
    m.r = r;
    m.dim = dim;
    m.act_type = act_type;
    m.situ_b = situ_b;
    m.situ_lb = situ_lb;
    m.ext = ext ? ext->ext_of : NULL;
    m.be = dim % 32 == 0 && tn_mxfp4_be_ok();
    m.be_next = be_next_ok(tp && tp->num_threads > 1 ? tp->num_threads : 1);
    if (plan_build(&m, r, dim, tp && tp->num_threads > 1 ? tp->num_threads : 1) != 0) return -1;
    if (m.n_uses == 0 && !ext) return 0;

    /* Quantize every x row once per format an active gate/up matrix reads. */
    int need_k = 0, need_0 = 0;
    for (int a = 0; a < m.n_act; a++) {
        const TnMoEExpertJob *jb = r->experts + m.act[a];
        need_k |= ((jb->w_gate && is_kquant(jb->gate_type)) || is_kquant(jb->up_type) ||
                   jb->up_type == TN_MOE_TYPE_Q4K_X8);
        need_0 |= ((jb->w_gate && !is_kquant(jb->gate_type) && !takes_f32(jb->gate_type)) ||
                   (!is_kquant(jb->up_type) && !takes_f32(jb->up_type)));
    }
    for (int k = 0; k < r->n_rows; k++) {
        const float *x = r->x + (size_t)k * r->x_stride;
        if (need_k) tn_quantize_q8k(m.xk + (size_t)k * (size_t)(dim / 256), x, dim / 256);
        if (need_0) tn_quantize_q8_0_act(m.x0 + (size_t)k * (size_t)(dim / 32), x, dim / 32);
    }
    m.vq4 = tn_q4k_vnni_ok();
    m.vq8 = tn_q8_0_act_vnni_ok();
    /* An x8 or MXFP4-unit expert's uses' x rows, contiguous in use_of order. */
    for (int a = 0; m.x8u && a < m.n_act; a++) {
        if (!m.x8u[m.act[a]]) continue;
        const int mx = r->experts[m.act[a]].up_type == GGUF_TYPE_MXFP4;
        const int nb = mx ? dim / 32 : dim / 256;
        for (int i = m.act_uses[a]; i < m.act_uses[a + 1]; i++) {
            const size_t row = (size_t)m.use_row[m.use_of[i]] * nb;
            if (mx) memcpy(m.x0g + (size_t)i * nb, m.x0 + row, (size_t)nb * sizeof(TnQ8_0ActBlock));
            else    memcpy(m.xa + (size_t)i * nb, m.xk + row, (size_t)nb * sizeof(TnQ8KActBlock));
        }
    }
    if (ext && ext_launch(&m, ext) != 0) return -1;   /* launch not called, or it failed */

    /* NB: a GEMM failure after phase 1 leaves out unchanged (only phase 2
     * writes it), so the caller's fallback still sees the original rows.
     * With ext, wait is called on every path after a launch. */
    /* Phase 1's rows and the x8 experts' gate and up units in one dispatch:
     * a decode step has a few of each, and a dispatch costs about as much. */
    int units = m.x8u ? x8_units(&m, 0) : 0;
    m.p1_rows = m.act_first[m.n_act];
    m.p1_items = (m.p1_rows + MOE_P1X8_ROWS - 1) / MOE_P1X8_ROWS;
    if (units && m.p1_items > 0)
        threadpool_dispatch_chunked(tp, phase1_x8_task, &m, m.p1_items + units, 1);
    else if (units)
        threadpool_dispatch_chunked(tp, x8_task, &m, units, 1);
    else if (m.p1_rows > 0)
        threadpool_dispatch_chunked(tp, phase1_task, &m, m.p1_rows, 0);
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
        units = m.x8u ? x8_units(&m, 1) : 0;
        if (rc == 0 && units && !ext && !m.x8_amx && !m.x8_q6) {
            threadpool_dispatch_chunked(tp, phase2_x8_task, &m,
                                        (dim + MOE_X8_UNIT - 1) / MOE_X8_UNIT, 0);
            return 0;
        }
        if (rc == 0 && units) threadpool_dispatch_chunked(tp, x8_task, &m, units, 1);
        if (rc == 0 && m.x8_q6)
            atomic_fetch_add_explicit(&g_q6k_tile_passes, 1, memory_order_relaxed);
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
    const int q80 = ext_q8_0_job(job);
    if (!q80 && ((job->w_gate && !is_kquant(job->gate_type)) || !is_kquant(job->up_type)))
        return -1;
    /* Each row alone as a one-pick row of weight 1: 0 + 1 * d is d, the
     * expert's own output, and its activations are the ones forward_rows
     * hands an external side (m->xk, tn_quantize_q8k per row; m->x0,
     * tn_quantize_q8_0_act, for an all-Q8_0 job). */
    const int p0 = 0;
    const float w1 = 1.0f;
    for (int k = 0; k < n; k++) {
        const float *xk = x + (size_t)k * (size_t)dim;
        float *yk = y + (size_t)k * (size_t)dim;
        if (q80)
            tn_quantize_q8_0_act((TnQ8_0ActBlock *)xq + (size_t)k * (size_t)(dim / 32), xk,
                                 dim / 32);
        else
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
