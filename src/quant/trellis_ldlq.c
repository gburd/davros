/*
 * quant/trellis_ldlq.c: the importance-weighted trellis encoder
 * (tr_encode_ldlq, quant/trellis.h).  Port of LookAtMyQuant's
 * opgraph/codes.py ldlq_words with RowTrellisCode (width 16, look 8),
 * opgraph/syntax.py sweep (lazy runs of 128) and opgraph/frame.py
 * Environment (damping 1% of the mean diagonal), for an input-only
 * rotation.  MIT, Copyright (c) 2026 Shin Megami Boson; see NOTICE.
 *
 * The method (block LDLQ, QTIP's).  H is the inputs' second moment, sum x
 * x^T; the cost of an error E in W is tr(E H E^T).  In the rotated basis
 * Hr = R H R^T, with U the upper Cholesky factor of Hr^-1, settling the
 * columns 16 at a time and correcting the later columns by -z U[cols,
 * later], z = E U_BB^-1, minimizes that cost column block by column block
 * (GPTQ's update, in block form).  Each block's 16 columns are a Viterbi
 * search that continues the row's path (its start is the previous block's
 * last state) and looks 8 columns further, at their values as they stand,
 * keeping only the 16.  Rows do not interact, so they run in parallel; a
 * task takes LDLQ_ROWS rows so the lazy update reads U once for all of
 * them.
 *
 * U.  With P the reversal permutation, P Hr P = L L^T (lower Cholesky) gives
 * Hr = V V^T with V = P L P upper, so Hr^-1 = U^T U for U = V^-1 = P L^-1 P:
 * as arrays, U is L^-1 reversed end to end, and P Hr P is Hr reversed.
 * One Cholesky and one triangular inverse, in double, on the pool.
 */
#include "quant/trellis.h"
#include "quant/rht.h"
#include "core/platform.h"
#include "memory/aligned_alloc.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define LDLQ_WIDTH 16
#define LDLQ_LOOK   8
#define LDLQ_LAZY 128
#define LDLQ_ROWS  16
#define LDLQ_DAMP  0.01

/* ── Hr = R H R^T, damped, reversed (float -> double) ───────────────────── */

typedef struct {
    float *a;             /* n x n, rows rotated in place */
    int n;
    const TrRhtPlan *plan;
    const uint32_t *signs;
    float *tmp;           /* per thread: p floats, stride n */
} RotArgs;

static void rot_rows_task(void *arg, int thread_id, int start, int end) {
    const RotArgs *a = arg;
    for (int i = start; i < end; i++)
        tr_rht(a->plan, a->a + (size_t)i * a->n, a->signs, a->tmp + (size_t)thread_id * a->n);
}

static void transpose_f(float *a, int n) {
    for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++) {
            const float t = a[(size_t)i * n + j];
            a[(size_t)i * n + j] = a[(size_t)j * n + i];
            a[(size_t)j * n + i] = t;
        }
}

/* m := P (R H R^T + damping) P as doubles; *dead[j] set where Hr's diagonal
 * is 0 (Environment.dead: such a column's weights are zeroed).  0, or -1 on
 * allocation failure. */
static int rotated_hessian(double *m, unsigned char *dead, const float *h, int n,
                           const TrRhtPlan *plan, const uint32_t *signs, ThreadPool *tp) {
    const int threads = tp ? tp->num_threads : 1;
    float *a = malloc(sizeof(float) * (size_t)n * n), *tmp = malloc(sizeof(float) * (size_t)n * threads);
    if (!a || !tmp) { free(a); free(tmp); return -1; }
    memcpy(a, h, sizeof(float) * (size_t)n * n);
    RotArgs ra = { a, n, plan, signs, tmp };
    /* rows: H R^T; transposed: R H; rows again: R H R^T. */
    for (int pass = 0; pass < 2; pass++) {
        if (tp) threadpool_dispatch(tp, rot_rows_task, &ra, n);
        else    rot_rows_task(&ra, 0, 0, n);
        if (pass == 0) transpose_f(a, n);
    }
    double mean = 0.0;
    for (int j = 0; j < n; j++) {
        double v = a[(size_t)j * n + j];
        dead[j] = v == 0.0;
        if (dead[j]) a[(size_t)j * n + j] = 1.0f, v = 1.0;
        mean += v;
    }
    const double damp = LDLQ_DAMP * mean / n;
    const size_t nn = (size_t)n * n;
    for (size_t i = 0; i < nn; i++) m[nn - 1 - i] = a[i];
    for (int j = 0; j < n; j++) m[(size_t)j * n + j] += damp;
    free(a);
    free(tmp);
    return 0;
}

/* ── Cholesky and the triangular inverse ────────────────────────────────── */

typedef struct {
    double *l;       /* n x n: lower Cholesky factor, built column by column */
    double *x;       /* n x n: L^-1, built row by row */
    int n, j;        /* the current column (Cholesky) or row (inverse) */
    double *acc;     /* the inverse's row accumulator, n doubles */
} TriArgs;

static double dot_d(const double *a, const double *b, int n) {
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    for (; i < n; i++) s0 += a[i] * b[i];
    return (s0 + s1) + (s2 + s3);
}

/* Column j below the diagonal: L[i][j] = (M[i][j] - L[i][:j] . L[j][:j]) / L[j][j]. */
static void chol_col_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const TriArgs *a = arg;
    const int n = a->n, j = a->j;
    const double *lj = a->l + (size_t)j * n, inv = 1.0 / lj[j];
    for (int i = j + 1 + start; i < j + 1 + end; i++) {
        double *li = a->l + (size_t)i * n;
        li[j] = (li[j] - dot_d(li, lj, j)) * inv;
    }
}

/* -1 when the matrix is not positive definite (it is, once damped, unless
 * H holds NaN or inf). */
static int cholesky(double *l, int n, ThreadPool *tp) {
    TriArgs a = { l, NULL, n, 0, NULL };
    for (int j = 0; j < n; j++) {
        double *lj = l + (size_t)j * n;
        const double d = lj[j] - dot_d(lj, lj, j);
        if (!(d > 0.0)) return -1;
        lj[j] = sqrt(d);
        a.j = j;
        if (n - j - 1 > 256 && tp) threadpool_dispatch(tp, chol_col_task, &a, n - j - 1);
        else chol_col_task(&a, 0, 0, n - j - 1);
    }
    for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++) l[(size_t)i * n + j] = 0.0;
    return 0;
}

/* Row i of X = L^-1: X[i][c] = -(sum_{k<i} L[i][k] X[k][c]) / L[i][i] for
 * c < i; the items are columns, so each thread adds contiguous runs. */
static void inv_row_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const TriArgs *a = arg;
    const int n = a->n, i = a->j;
    const double *li = a->l + (size_t)i * n;
    double *acc = a->acc;
    for (int c = start; c < end; c++) acc[c] = 0.0;
    for (int k = start; k < i; k++) {
        const double f = li[k];
        const double *xk = a->x + (size_t)k * n;
        const int c1 = end < k + 1 ? end : k + 1;
        for (int c = start; c < c1; c++) acc[c] += f * xk[c];
    }
    double *xi = a->x + (size_t)i * n;
    const double inv = 1.0 / li[i];
    for (int c = start; c < end; c++) xi[c] = -acc[c] * inv;
}

static void tri_inverse(const double *l, double *x, int n, double *acc, ThreadPool *tp) {
    memset(x, 0, sizeof(double) * (size_t)n * n);
    TriArgs a = { (double *)l, x, n, 0, acc };
    for (int i = 0; i < n; i++) {
        a.j = i;
        if (i > 256 && tp) threadpool_dispatch(tp, inv_row_task, &a, i);
        else inv_row_task(&a, 0, 0, i);
        x[(size_t)i * n + i] = 1.0 / l[(size_t)i * n + i];
    }
}

/* ── The sweep ──────────────────────────────────────────────────────────── */

typedef struct {
    const float *w;
    int n, d, k;
    const TrRhtPlan *plan;
    const uint32_t *signs;
    const float *table;
    const double *u;              /* n x n upper */
    const unsigned char *dead;
    uint32_t *codes;
    float *scales;
    double *row_err;
    unsigned char *scratch;       /* per thread */
    size_t stride;
    int failed;
} LdlqArgs;

/* Per thread: the Viterbi scratch (24 columns), then for LDLQ_ROWS rows the
 * running rows T (doubles), the lazy corrections Z, the rotated originals
 * (floats), the states; then a row of n floats and the RHT's p floats. */
static size_t ldlq_stride(int n, int k, int p) {
    size_t b = tr_viterbi_scratch_bytes(LDLQ_WIDTH + LDLQ_LOOK, k);
    b = (b + 63) / 64 * 64;
    b += sizeof(double) * (size_t)LDLQ_ROWS * ((size_t)n + LDLQ_LAZY);
    b += sizeof(float) * ((size_t)LDLQ_ROWS * n + (size_t)n + (size_t)p + LDLQ_WIDTH + LDLQ_LOOK);
    b += sizeof(uint16_t) * ((size_t)LDLQ_ROWS * n + LDLQ_WIDTH + LDLQ_LOOK);
    return (b + 63) / 64 * 64;
}

/* One block of up to 16 columns at j of row t (scale s): its Viterbi step
 * from *state, the states into st, the corrections of the rest of the run,
 * and z into zr.  b1: the run's end. */
static void settle_block(const LdlqArgs *a, double *t, float s, int j, int wdt, int b1,
                         unsigned *state, uint16_t *st, double *zr, float *xv, uint16_t *path,
                         void *vscr) {
    const int n = a->n, la = n - (j + wdt) < LDLQ_LOOK ? n - (j + wdt) : LDLQ_LOOK;
    for (int i = 0; i < wdt + la; i++) xv[i] = (float)(t[j + i] / s);
    tr_viterbi_row(xv, wdt + la, a->k, a->table, *state, path, vscr);
    *state = path[wdt - 1];
    double z[LDLQ_WIDTH];
    for (int c = 0; c < wdt; c++) {
        st[j + c] = path[c];
        const double e = t[j + c] - (double)a->table[path[c]] * s;
        double v = e;
        for (int i = 0; i < c; i++) v -= z[i] * a->u[(size_t)(j + i) * n + j + c];
        z[c] = v / a->u[(size_t)(j + c) * n + j + c];
    }
    for (int i = 0; i < wdt; i++) {
        const double *ui = a->u + (size_t)(j + i) * n;
        for (int c = j + wdt; c < b1; c++) t[c] -= z[i] * ui[c];
        zr[i] = z[i];
    }
}

static void ldlq_task(void *arg, int thread_id, int start, int end) {
    LdlqArgs *a = arg;
    const int n = a->n;
    unsigned char *base = a->scratch + (size_t)thread_id * a->stride;
    size_t off = (tr_viterbi_scratch_bytes(LDLQ_WIDTH + LDLQ_LOOK, a->k) + 63) / 64 * 64;
    double *T = (double *)(base + off);
    double *Z = T + (size_t)LDLQ_ROWS * n;
    float *orig = (float *)(Z + (size_t)LDLQ_ROWS * LDLQ_LAZY);
    float *tmp = orig + (size_t)LDLQ_ROWS * n, *xv = tmp + a->plan->p;
    uint16_t *st = (uint16_t *)(xv + LDLQ_WIDTH + LDLQ_LOOK);
    uint16_t *path = st + (size_t)LDLQ_ROWS * n;
    for (int blk = start; blk < end; blk++) {
        const int r0 = blk * LDLQ_ROWS, nr = a->d - r0 < LDLQ_ROWS ? a->d - r0 : LDLQ_ROWS;
        float sc[LDLQ_ROWS];
        unsigned state[LDLQ_ROWS];
        for (int r = 0; r < nr; r++) {
            float *o = orig + (size_t)r * n;
            memcpy(o, a->w + (size_t)(r0 + r) * n, sizeof(float) * (size_t)n);
            tr_rht(a->plan, o, a->signs, tmp);
            double ss = 0.0;
            for (int j = 0; j < n; j++) ss += (double)o[j] * o[j];
            sc[r] = (float)sqrt(ss / n);
            if (!(sc[r] > 1e-12f)) sc[r] = 1e-12f;
            for (int j = 0; j < n; j++) T[(size_t)r * n + j] = a->dead[j] ? 0.0 : o[j];
            state[r] = 0;
        }
        for (int b0 = 0; b0 < n; b0 += LDLQ_LAZY) {
            const int b1 = n - b0 < LDLQ_LAZY ? n : b0 + LDLQ_LAZY;
            for (int j = b0; j < b1; j += LDLQ_WIDTH) {
                const int wdt = b1 - j < LDLQ_WIDTH ? b1 - j : LDLQ_WIDTH;
                for (int r = 0; r < nr; r++)
                    settle_block(a, T + (size_t)r * n, sc[r], j, wdt, b1, &state[r],
                                 st + (size_t)r * n, Z + (size_t)r * LDLQ_LAZY + (j - b0), xv,
                                 path, base);
            }
            for (int i = 0; b1 < n && i < b1 - b0; i++) {
                const double *ui = a->u + (size_t)(b0 + i) * n;
                for (int r = 0; r < nr; r++) {
                    double *t = T + (size_t)r * n;
                    const double z = Z[(size_t)r * LDLQ_LAZY + i];
                    for (int c = b1; c < n; c++) t[c] -= z * ui[c];
                }
            }
        }
        for (int r = 0; r < nr; r++) {
            const uint16_t *sr = st + (size_t)r * n;
            const float *o = orig + (size_t)r * n;
            double err = 0.0;
            for (int j = 0; j < n; j++) {
                const double e = (double)o[j] - (double)a->table[sr[j]] * sc[r];
                err += e * e;
            }
            a->scales[r0 + r] = sc[r];
            a->row_err[r0 + r] = err;
            if (tr_pack_row(a->codes + (size_t)(r0 + r) * tr_row_words(n, a->k), sr, n, a->k) != 0)
                a->failed = 1;
        }
    }
}

void tr_ldlq_env_free(TrLdlqEnv *env) {
    free(env->u);
    free(env->dead);
    free(env->signs);
    memset(env, 0, sizeof(*env));
}

TernaryError tr_ldlq_env_init(TrLdlqEnv *env, const float *h, int n, uint64_t sign_seed,
                              ThreadPool *tp) {
    memset(env, 0, sizeof(*env));
    const TrRhtPlan *plan = h ? tr_rht_plan_get(n) : NULL;
    if (!plan) return TN_ERR_INVALID_CONFIG;
    const size_t nn = (size_t)n * n;
    double *m = malloc(sizeof(double) * nn), *acc = malloc(sizeof(double) * (size_t)n);
    env->n = n;
    env->u = malloc(sizeof(double) * nn);
    env->dead = malloc((size_t)n);
    env->signs = malloc(sizeof(uint32_t) * (size_t)((n + 31) / 32));
    TernaryError rc = TN_ERR_OOM;
    if (m && acc && env->u && env->dead && env->signs) {
        tr_signs_from_seed(env->signs, n, sign_seed);
        rc = TN_OK;
        if (rotated_hessian(m, env->dead, h, n, plan, env->signs, tp) != 0) rc = TN_ERR_OOM;
        else if (cholesky(m, n, tp) != 0) rc = TN_ERR_INVALID_WEIGHTS;
    }
    if (rc == TN_OK) {
        double *u = env->u;
        tri_inverse(m, u, n, acc, tp);
        for (size_t i = 0; i < nn / 2; i++) {   /* U = L^-1 reversed end to end */
            const double t = u[i];
            u[i] = u[nn - 1 - i];
            u[nn - 1 - i] = t;
        }
    } else {
        tr_ldlq_env_free(env);
    }
    free(m);
    free(acc);
    return rc;
}

TernaryError tr_encode_ldlq(TrEncoded *e, const float *w, int d, int k, const TrLdlqEnv *env,
                            ThreadPool *tp) {
    memset(e, 0, sizeof(*e));
    const int n = env->n;
    const TrRhtPlan *plan = k >= 1 && k <= TR_MAX_K && d > 0 && env->u ? tr_rht_plan_get(n) : NULL;
    if (!plan) return TN_ERR_INVALID_CONFIG;
    const int threads = tp ? tp->num_threads : 1;
    const int blocks = (d + LDLQ_ROWS - 1) / LDLQ_ROWS;
    LdlqArgs a = { w, n, d, k, plan, env->signs, tr_table(k), env->u, env->dead, NULL, NULL,
                   NULL, NULL, ldlq_stride(n, k, plan->p), 0 };
    const size_t sw = (size_t)(n + 31) / 32;
    e->codes = malloc(sizeof(uint32_t) * (size_t)d * tr_row_words(n, k));
    e->scales = malloc(sizeof(float) * (size_t)d);
    e->signs = malloc(sizeof(uint32_t) * sw);
    a.row_err = malloc(sizeof(double) * (size_t)d);
    a.scratch = tn_aligned_alloc(a.stride * (size_t)threads, 64);
    TernaryError rc = TN_ERR_OOM;
    if (e->codes && e->scales && e->signs && a.row_err && a.scratch) {
        memcpy(e->signs, env->signs, sizeof(uint32_t) * sw);
        a.codes = e->codes;
        a.scales = e->scales;
        if (tp) threadpool_dispatch_chunked(tp, ldlq_task, &a, blocks, 1);
        else    ldlq_task(&a, 0, 0, blocks);
        rc = a.failed ? TN_ERR_INVALID_WEIGHTS : TN_OK;
    }
    if (rc == TN_OK) {
        for (int r = 0; r < d; r++) e->sq_err += a.row_err[r];
        e->m = (TrMatrix){ n, d, e->signs, 1, { { k, d, e->codes, e->scales, NULL, tr_table(k) } } };
    } else {
        tr_encoded_free(e);
    }
    free(a.row_err);
    tn_aligned_free(a.scratch);
    return rc;
}
