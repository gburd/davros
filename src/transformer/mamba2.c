/*
 * mamba2.c — the Mamba-2 (SSD) mixer, n consecutive rows of one sequence
 * (2026-11-17). Math and the reference it follows: include/transformer/mamba2.h.
 *
 * The scan runs row after row (no chunked SSD form): per row it costs
 * d_inner * d_state multiply-adds, ~1M for Nemotron-H, next to ~37M for
 * the in/out projections, so the projections are what a prompt chunk
 * batches. The heads are independent and are spread over the pool.
 */

#include "transformer/mamba2.h"
#include "core/weights.h"
#include "math/matmul_nvfp4.h"
#include "math/simd_dispatch.h"
#include "memory/aligned_alloc.h"
#include "memory/thread_buf.h"
#include "transformer/dense_matmul_dispatch.h"
#include <math.h>
#include <string.h>

int mamba2_shape_ok(const Mamba2Shape *sh) {
    if (!sh || sh->d_inner <= 0 || sh->d_state <= 0 || sh->n_group <= 0 || sh->n_head <= 0 ||
        sh->d_conv < 2 || sh->d_conv > MAMBA2_MAX_CONV)
        return 0;
    /* The widths every caller computes in int (the in-projection's rows,
     * the conv channels) must not overflow it: a file's metadata chooses
     * them. Computed in 64 bits, then held under MAMBA2_MAX_WIDTH. */
    const long long gs = (long long)sh->n_group * sh->d_state;
    const long long conv_dim = (long long)sh->d_inner + 2 * gs;
    const long long d_in = 2LL * sh->d_inner + 2 * gs + sh->n_head;
    if (d_in > MAMBA2_MAX_WIDTH || conv_dim > MAMBA2_MAX_WIDTH ||
        (long long)sh->d_inner * sh->d_state > MAMBA2_MAX_WIDTH * 64LL)
        return 0;
    return sh->d_inner % sh->n_head == 0 && sh->n_head % sh->n_group == 0 &&
           sh->d_inner % sh->n_group == 0;
}

/* out[n_rows][d] = scale * W x for one projection. Returns 0 or -1. */
static int proj(float *out, const float *x, const uint8_t *w, int type, float scale,
                int n, int d, int n_rows, ThreadPool *tp) {
    if (type == MAMBA2_W_NVFP4)
        return parallel_matmul_nvfp4(out, x, w, scale, n, d, n_rows, tp);
    if (type != WEIGHT_TYPE_F32 && type != WEIGHT_TYPE_F16 && type != WEIGHT_TYPE_BF16 &&
        type != WEIGHT_TYPE_Q8_0)
        return -1;
    tn_dense_matmul_dispatch_batch(out, x, (const tn_i8 *)w, type, n, d, n_rows, tp);
    if (scale != 1.0f)
        for (size_t i = 0; i < (size_t)n_rows * (size_t)d; i++) out[i] *= scale;
    return 0;
}

static inline float softplus(float v) { return v > 20.0f ? v : logf(1.0f + expf(v)); }

/* The scan's pool task: heads [start, end) over every run's rows. */
typedef struct {
    const Mamba2Layer *L;
    const Mamba2Shape *sh;
    const float *zxbcdt;   /* [n_rows][d_in_proj] (for dt) */
    const float *xbc;      /* [n_rows][conv_dim] after conv + SiLU */
    float *y;              /* [n_rows][d_inner] */
    const Mamba2Run *runs;
    int n_runs, d_in_proj, conv_dim, dt_off;
} ScanArgs;

/* One run's rows of head h, in order, on the run's state. */
static void scan_run(const ScanArgs *a, const Mamba2Run *run, int h) {
    const Mamba2Shape *sh = a->sh;
    const int hd = sh->d_inner / sh->n_head, ds = sh->d_state;
    const int g = h / (sh->n_head / sh->n_group);
    float *S = run->ssm_state + (size_t)h * (size_t)hd * (size_t)ds;
    for (int t = run->r0; t < run->r0 + run->n; t++) {
        const float *row = a->xbc + (size_t)t * (size_t)a->conv_dim;
        const float *x = row + (size_t)h * (size_t)hd;
        const float *B = row + sh->d_inner + (size_t)g * (size_t)ds;
        const float *C = B + (size_t)sh->n_group * (size_t)ds;
        const size_t dt_at = (size_t)t * (size_t)a->d_in_proj + (size_t)a->dt_off + (size_t)h;
        float dt = softplus(a->zxbcdt[dt_at] + a->L->dt_b[h]);
        if (dt < sh->dt_min) dt = sh->dt_min;
        const float dA = expf(dt * a->L->A[h]);
        float *y = a->y + (size_t)t * (size_t)sh->d_inner + (size_t)h * (size_t)hd;
        for (int i = 0; i < hd; i++) {
            float *s = S + (size_t)i * (size_t)ds;
            const float xdt = x[i] * dt;
            float sum = 0.0f;
            for (int k = 0; k < ds; k++) {
                s[k] = s[k] * dA + B[k] * xdt;
                sum += s[k] * C[k];
            }
            y[i] = sum + a->L->D[h] * x[i];
        }
    }
}

static void scan_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const ScanArgs *a = (const ScanArgs *)arg;
    for (int h = start; h < end; h++)
        for (int ri = 0; ri < a->n_runs; ri++) scan_run(a, &a->runs[ri], h);
}

/* depthwise causal conv1d over each run's rows, then bias and SiLU, in
 * place on the xBC part of each row's projection; advances each run's
 * conv_state. */
static void conv_rows(float *xbc_out, const float *zxbcdt, int n_rows, int d_in_proj,
                      int xbc_off, int conv_dim, int d_conv, const Mamba2Layer *L,
                      const Mamba2Run *runs, int n_runs) {
    const int cw = d_conv - 1;
    for (int ri = 0; ri < n_runs; ri++) {
        const int t0 = runs[ri].r0, t1 = runs[ri].r0 + runs[ri].n;
        for (int c = 0; c < conv_dim; c++) {
            float *st = runs[ri].conv_state + (size_t)c * (size_t)cw;
            const float *w = L->conv_w + (size_t)c * (size_t)d_conv;
            for (int t = t0; t < t1; t++) {
                const size_t at = (size_t)t * (size_t)d_in_proj + (size_t)xbc_off + (size_t)c;
                const float in = zxbcdt[at];
                float acc = 0.0f;
                for (int k = 0; k < cw; k++) acc += st[k] * w[k];
                acc += in * w[cw];
                for (int k = 0; k + 1 < cw; k++) st[k] = st[k + 1];
                st[cw - 1] = in;
                const float bias = L->conv_b ? L->conv_b[c] : 0.0f;
                xbc_out[(size_t)t * (size_t)conv_dim + (size_t)c] = acc + bias;
            }
        }
    }
    for (int t = 0; t < n_rows; t++) tn_silu(xbc_out + (size_t)t * (size_t)conv_dim, conv_dim);
}

static TN_THREAD_LOCAL TnThreadBuf s_zxbcdt, s_xbc, s_y;

TernaryError mamba2_forward_rows(float *out, const float *xn, int n_rows, int dim,
                                 const Mamba2Layer *L, const Mamba2Shape *sh,
                                 float *conv_state, float *ssm_state, ThreadPool *tp) {
    if (!conv_state || !ssm_state) return TN_ERR_INVALID_ARGS;
    const Mamba2Run run = { 0, n_rows, conv_state, ssm_state };
    return mamba2_forward_runs(out, xn, n_rows, dim, L, sh, &run, 1, tp);
}

TernaryError mamba2_forward_runs(float *out, const float *xn, int n_rows, int dim,
                                 const Mamba2Layer *L, const Mamba2Shape *sh,
                                 const Mamba2Run *runs, int n_runs, ThreadPool *tp) {
    if (!out || !xn || n_rows <= 0 || dim <= 0 || !L || !mamba2_shape_ok(sh) || !runs ||
        n_runs <= 0 || !L->conv_w || !L->dt_b || !L->A || !L->D)
        return TN_ERR_INVALID_ARGS;
    for (int i = 0; i < n_runs; i++)
        if (runs[i].r0 < 0 || runs[i].n <= 0 || runs[i].r0 + runs[i].n > n_rows ||
            !runs[i].conv_state || !runs[i].ssm_state)
            return TN_ERR_INVALID_ARGS;
    const int di = sh->d_inner, gs = sh->n_group * sh->d_state;
    const int conv_dim = di + 2 * gs, d_in_proj = 2 * di + 2 * gs + sh->n_head;
    size_t nz, nx, ny;
    if (tn_size_mul3((size_t)n_rows, (size_t)d_in_proj, sizeof(float), &nz) ||
        tn_size_mul3((size_t)n_rows, (size_t)conv_dim, sizeof(float), &nx) ||
        tn_size_mul3((size_t)n_rows, (size_t)di, sizeof(float), &ny))
        return TN_ERR_OOM;
    float *zxbcdt = (float *)tn_thread_buf(&s_zxbcdt, nz);
    float *xbc = (float *)tn_thread_buf(&s_xbc, nx);
    float *y = (float *)tn_thread_buf(&s_y, ny);
    if (!zxbcdt || !xbc || !y) return TN_ERR_OOM;

    /* Step 1: the input projection, every row at once. */
    if (proj(zxbcdt, xn, L->in_proj, L->in_type, L->in_scale, dim, d_in_proj, n_rows, tp) != 0)
        return TN_ERR_INVALID_ARGS;

    /* Step 2: the causal conv over x, B and C, then the scan per head,
     * each run on its own state. */
    conv_rows(xbc, zxbcdt, n_rows, d_in_proj, di, conv_dim, sh->d_conv, L, runs, n_runs);
    ScanArgs sa = { L, sh, zxbcdt, xbc, y, runs, n_runs, d_in_proj, conv_dim, 2 * di + 2 * gs };
    if (tp) threadpool_dispatch(tp, scan_task, &sa, sh->n_head);
    else    scan_task(&sa, 0, 0, sh->n_head);

    /* Step 3: gate with SiLU(z), then RMSNorm per group. */
    const int gl = di / sh->n_group;
    for (int t = 0; t < n_rows; t++) {
        float *yt = y + (size_t)t * (size_t)di;
        float *z = zxbcdt + (size_t)t * (size_t)d_in_proj;
        tn_silu(z, di);
        tn_vec_mul(yt, yt, z, di);
        if (!L->ssm_norm) continue;
        for (int g = 0; g < sh->n_group; g++)
            tn_rmsnorm(yt + (size_t)g * (size_t)gl, yt + (size_t)g * (size_t)gl,
                       L->ssm_norm + (size_t)g * (size_t)gl, gl, sh->norm_eps);
    }

    /* Step 4: the output projection. */
    if (proj(out, y, L->out_proj, L->out_type, L->out_scale, di, dim, n_rows, tp) != 0)
        return TN_ERR_INVALID_ARGS;
    return TN_OK;
}
