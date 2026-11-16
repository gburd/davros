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
#include "math/matmul_q6k.h"
#include "math/q8_0_act.h"
#include "math/simd_dispatch.h"
#include "core/gguf_reader.h"
#include "core/platform.h"
#include "memory/thread_buf.h"

#include <limits.h>
#include <stdlib.h>
#include <string.h>

/* ── scratch, one set per dispatching thread (memory/thread_buf.h) ────────── */
static TN_THREAD_LOCAL TnThreadBuf s_g_buf, s_u_buf;   /* [sum of use hdims] gate / up */
static TN_THREAD_LOCAL TnThreadBuf s_hq_buf;           /* quantized hidden vectors     */
static TN_THREAD_LOCAL TnThreadBuf s_xk_buf, s_x0_buf; /* x rows as Q8K, as Q8_0       */
static TN_THREAD_LOCAL TnThreadBuf s_plan_buf;         /* MoEPlan's index arrays       */
static TN_THREAD_LOCAL TnThreadBuf s_hq_off_buf;       /* [n_uses] byte offsets        */
static TN_THREAD_LOCAL TnThreadBuf s_dd_buf;           /* [n_uses][dim] down dots      */
static TN_THREAD_LOCAL TnThreadBuf s_one_buf;          /* moe_experts_forward's picks  */

/* One call's plan and scratch, handed to the pool tasks. A "use" is one
 * (row, pick) pair whose pick names an expert; uses are numbered row by
 * row, picks in order within a row. Experts with at least one use are
 * "active" and listed in ascending index order. */
typedef struct {
    const TnMoERows *r;
    int dim, act_type, vq4, vq8;
    int n_uses, n_act;
    int *act;            /* [n_act] active experts */
    int *act_first;      /* [n_act + 1] phase-1 item where act[a]'s rows start */
    int *act_uses;       /* [n_act + 1] act[a]'s uses: use_of[act_uses[a] ..) */
    int *use_of;         /* [n_uses] uses grouped by expert, row order within */
    int *use_row;        /* [n_uses] row of the use */
    int *use_exp;        /* [n_uses] expert of the use */
    int *use_off;        /* [n_uses] offset of the use's hidden vector in g, u */
    int *row_use;        /* [n_rows][n_pick] use of each pick, or -1 */
    float *g, *u;        /* hidden vectors, gate and up */
    float *dd;           /* [n_uses][dim] down dots */
    unsigned char *hq;   /* hidden vectors quantized for the down matrix */
    size_t *hq_off;      /* [n_uses] byte offset in hq */
    TnQ8KActBlock *xk;   /* [n_rows][dim / 256] */
    TnQ8_0ActBlock *x0;  /* [n_rows][dim / 32] */
} MoEPlan;

static int is_kquant(int type) {
    return type == GGUF_TYPE_Q4_K || type == GGUF_TYPE_Q6_K;
}

static size_t row_bytes(int type, int n_inner) {
    switch (type) {
    case GGUF_TYPE_Q4_K: return (size_t)(n_inner / 256) * 144;
    case GGUF_TYPE_Q6_K: return (size_t)(n_inner / 256) * TN_Q6K_BYTES;
    case GGUF_TYPE_Q5_0: return (size_t)(n_inner / 32) * 22;
    case GGUF_TYPE_Q5_1: return (size_t)(n_inner / 32) * 24;
    case GGUF_TYPE_Q8_0: return (size_t)(n_inner / 32) * 34;
    default:             return 0;
    }
}

/* bytes of activation blocks needed to quantize an n-vector for `type` */
static size_t act_bytes(int type, int n) {
    return is_kquant(type) ? (size_t)(n / 256) * sizeof(TnQ8KActBlock)
                           : (size_t)(n / 32)  * sizeof(TnQ8_0ActBlock);
}

int moe_experts_type_ok(int type, int n_inner) {
    if (n_inner <= 0) return 0;
    if (is_kquant(type)) return n_inner % 256 == 0;
    if (type == GGUF_TYPE_Q5_0 || type == GGUF_TYPE_Q5_1 || type == GGUF_TYPE_Q8_0)
        return n_inner % 32 == 0;
    return 0;
}

int moe_experts_job_ok(const TnMoEExpertJob *j, int dim) {
    return j && j->w_gate && j->w_up && j->w_down && j->hdim > 0 &&
           moe_experts_type_ok(j->gate_type, dim) &&
           moe_experts_type_ok(j->up_type, dim) &&
           moe_experts_type_ok(j->down_type, j->hdim);
}

static inline float rowdot(int type, const uint8_t *row, const void *acts,
                           int n_inner, int vq4, int vq8) {
    switch (type) {
    case GGUF_TYPE_Q4_K: return tn_dot_q4k_row_q8k(row, (const TnQ8KActBlock *)acts, n_inner / 256, vq4);
    case GGUF_TYPE_Q6_K: return tn_dot_q6k_row_q8k(row, (const TnQ8KActBlock *)acts, n_inner / 256);
    case GGUF_TYPE_Q5_0: return tn_dot_q5_0_q8_0(row, (const TnQ8_0ActBlock *)acts, n_inner / 32, vq8);
    case GGUF_TYPE_Q5_1: return tn_dot_q5_1_q8_0(row, (const TnQ8_0ActBlock *)acts, n_inner / 32, vq8);
    case GGUF_TYPE_Q8_0: return tn_dot_q8_0_q8_0(row, (const TnQ8_0ActBlock *)acts, n_inner / 32, vq8);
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

/* Row `row` of x, quantized for a weight of `type`. */
static inline const void *x_acts_for(const MoEPlan *m, int type, int row) {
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
        const size_t gb = row_bytes(jb->gate_type, m->dim);
        const size_t ub = row_bytes(jb->up_type, m->dim);
        for (int rr = r; rr < aend; rr++) {
            const size_t li = (size_t)(rr - base);
            if (rr + MOE_PF_ROWS < aend) {
                prefetch_row(jb->w_gate + (li + MOE_PF_ROWS) * gb, gb);
                prefetch_row(jb->w_up   + (li + MOE_PF_ROWS) * ub, ub);
            }
            const uint8_t *grow = jb->w_gate + li * gb, *urow = jb->w_up + li * ub;
            for (int i = m->act_uses[a]; i < m->act_uses[a + 1]; i++) {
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
static void act_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const MoEPlan *m = (const MoEPlan *)arg;
    for (int us = start; us < end; us++) {
        const TnMoEExpertJob *jb = m->r->experts + m->use_exp[us];
        float *h = m->g + m->use_off[us];
        void *dst = m->hq + m->hq_off[us];
        if (m->act_type == 1) tn_relu2(h, jb->hdim);
        else                  tn_silu(h, jb->hdim);
        tn_vec_mul(h, h, m->u + m->use_off[us], jb->hdim);
        if (is_kquant(jb->down_type))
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
            r->out[o] += wgt * rowdot(jb->down_type, jb->w_down + (size_t)o * rb, hq,
                                      jb->hdim, m->vq4, m->vq8);
        }
    }
}

static void phase2_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const MoEPlan *m = (const MoEPlan *)arg;
    const TnMoERows *r = m->r;
    const size_t dim = (size_t)m->dim;
    if (r->n_rows == 1) { phase2_one_row(m, start, end); return; }
    for (int a = 0; a < m->n_act; a++) {
        const TnMoEExpertJob *jb = r->experts + m->act[a];
        const size_t rb = row_bytes(jb->down_type, jb->hdim);
        for (int o = start; o < end; o++) {
            if (o + MOE_PF_ROWS < end)
                prefetch_row(jb->w_down + (size_t)(o + MOE_PF_ROWS) * rb, rb);
            const uint8_t *row = jb->w_down + (size_t)o * rb;
            for (int i = m->act_uses[a]; i < m->act_uses[a + 1]; i++) {
                const int us = m->use_of[i];
                m->dd[(size_t)us * dim + (size_t)o] =
                    rowdot(jb->down_type, row, m->hq + m->hq_off[us], jb->hdim, m->vq4, m->vq8);
            }
        }
    }
    for (int k = 0; k < r->n_rows; k++) {
        float *out = r->out + (size_t)k * r->out_stride;
        for (int p = 0; p < r->n_pick; p++) {
            const int us = m->row_use[(size_t)k * (size_t)r->n_pick + (size_t)p];
            if (us < 0) continue;
            const float wgt = r->weight[(size_t)k * (size_t)r->n_pick + (size_t)p];
            const float *d = m->dd + (size_t)us * dim;
            for (int o = start; o < end; o++) out[o] += wgt * d[o];
        }
    }
}

/* ── plan ────────────────────────────────────────────────────────────────── */

/* Numbers the uses, groups them by expert and sizes the scratch. Returns 0,
 * or -1 on allocation failure or a batch too large for int offsets. */
static int plan_build(MoEPlan *m, const TnMoERows *r, int dim) {
    const int ne = r->n_experts;
    const size_t n_slots = (size_t)r->n_rows * (size_t)r->n_pick;
    if (n_slots > (size_t)INT_MAX / 8 || (size_t)ne > (size_t)INT_MAX / 8) return -1;
    size_t n_int = 4 * (size_t)ne + 2 + 5 * n_slots;
    int *ib = (int *)tn_thread_buf(&s_plan_buf, n_int * sizeof(int));
    if (!ib) return -1;
    m->act = ib;               ib += ne;
    m->act_first = ib;         ib += ne + 1;
    m->act_uses = ib;          ib += ne + 1;
    int *fill = ib;            ib += ne;   /* next free place in use_of per active */
    m->use_of = ib;            ib += n_slots;
    m->use_row = ib;           ib += n_slots;
    m->use_exp = ib;           ib += n_slots;
    m->use_off = ib;           ib += n_slots;
    m->row_use = ib;

    /* Step 1: number the uses and count each expert's. */
    for (int e = 0; e < ne; e++) fill[e] = 0;
    m->n_uses = 0;
    long long off = 0;
    size_t hq_total = 0;
    m->hq_off = (size_t *)tn_thread_buf(&s_hq_off_buf, (n_slots ? n_slots : 1) * sizeof(size_t));
    if (!m->hq_off) return -1;
    for (size_t i = 0; i < n_slots; i++) {
        const int e = r->pick[i];
        m->row_use[i] = -1;
        if (e < 0 || e >= ne) continue;
        const int us = m->n_uses++;
        m->row_use[i] = us;
        m->use_row[us] = (int)(i / (size_t)r->n_pick);
        m->use_exp[us] = e;
        m->use_off[us] = (int)off;
        m->hq_off[us] = hq_total;
        off += r->experts[e].hdim;
        hq_total += act_bytes(r->experts[e].down_type, r->experts[e].hdim);
        fill[e]++;
        if (off > INT_MAX) return -1;
    }

    /* Step 2: the active experts in ascending order, their phase-1 rows and
     * their uses' places in use_of. */
    m->n_act = 0;
    m->act_first[0] = 0;
    m->act_uses[0] = 0;
    long long rows = 0;
    for (int e = 0; e < ne; e++) {
        if (!fill[e]) continue;
        const int a = m->n_act++;
        m->act[a] = e;
        rows += r->experts[e].hdim;
        if (rows > INT_MAX) return -1;
        m->act_first[a + 1] = (int)rows;
        m->act_uses[a + 1] = m->act_uses[a] + fill[e];
        fill[e] = m->act_uses[a];
    }
    for (int us = 0; us < m->n_uses; us++) m->use_of[fill[m->use_exp[us]]++] = us;

    /* Step 3: scratch. */
    const size_t floats = off > 0 ? (size_t)off : 1;
    m->g  = (float *)tn_thread_buf(&s_g_buf, floats * sizeof(float));
    m->u  = (float *)tn_thread_buf(&s_u_buf, floats * sizeof(float));
    m->hq = (unsigned char *)tn_thread_buf(&s_hq_buf, hq_total ? hq_total : 1);
    m->dd = (float *)tn_thread_buf(&s_dd_buf, (r->n_rows > 1 && m->n_uses ? (size_t)m->n_uses : 1) *
                                              (size_t)dim * sizeof(float));
    m->xk = (TnQ8KActBlock *)tn_thread_buf(&s_xk_buf, (size_t)r->n_rows * (size_t)(dim / 256 + 1) *
                                                      sizeof(TnQ8KActBlock));
    m->x0 = (TnQ8_0ActBlock *)tn_thread_buf(&s_x0_buf, (size_t)r->n_rows * (size_t)(dim / 32 + 1) *
                                                       sizeof(TnQ8_0ActBlock));
    return (m->g && m->u && m->hq && m->dd && m->xk && m->x0) ? 0 : -1;
}

int moe_experts_forward_rows(const TnMoERows *r, int dim, int act_type, ThreadPool *tp) {
    if (!r || !r->out || !r->x || !r->experts || !r->pick || !r->weight || r->n_rows <= 0 ||
        r->n_pick <= 0 || r->n_experts <= 0 || dim <= 0)
        return -1;
    MoEPlan m;
    memset(&m, 0, sizeof(m));
    m.r = r;
    m.dim = dim;
    m.act_type = act_type;
    if (plan_build(&m, r, dim) != 0) return -1;
    if (m.n_uses == 0) return 0;

    /* Quantize every x row once per format an active gate/up matrix reads. */
    int need_k = 0, need_0 = 0;
    for (int a = 0; a < m.n_act; a++) {
        const TnMoEExpertJob *jb = r->experts + m.act[a];
        need_k |= (is_kquant(jb->gate_type) || is_kquant(jb->up_type));
        need_0 |= (!is_kquant(jb->gate_type) || !is_kquant(jb->up_type));
    }
    for (int k = 0; k < r->n_rows; k++) {
        const float *x = r->x + (size_t)k * r->x_stride;
        if (need_k) tn_quantize_q8k(m.xk + (size_t)k * (size_t)(dim / 256), x, dim / 256);
        if (need_0) tn_quantize_q8_0_act(m.x0 + (size_t)k * (size_t)(dim / 32), x, dim / 32);
    }
    m.vq4 = tn_q4k_vnni_ok();
    m.vq8 = tn_q8_0_act_vnni_ok();

    threadpool_dispatch_chunked(tp, phase1_task, &m, m.act_first[m.n_act], 0);
    /* A one-row step's few uses (top-k + shared) stay on this thread: a
     * dispatch would cost more than the work (~11K elements per layer). */
    if (m.n_uses >= MOE_ACT_DISPATCH_USES) threadpool_dispatch_chunked(tp, act_task, &m, m.n_uses, 1);
    else                                   act_task(&m, 0, 0, m.n_uses);
    threadpool_dispatch_chunked(tp, phase2_task, &m, dim, 0);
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
