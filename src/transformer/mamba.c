#include "transformer/mamba.h"
#include "transformer/dense_matmul_dispatch.h"
#include "math/simd_dispatch.h"
#include "memory/aligned_alloc.h"
#include "memory/thread_buf.h"
#include "core/run_state.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

TernaryError mamba_weights_alloc(MambaWeights **out, int n_layers) {
    if (!out || n_layers <= 0) return TN_ERR_INVALID_ARGS;
    MambaWeights *mw = (MambaWeights *)calloc(1, sizeof(*mw));
    if (!mw) return TN_ERR_OOM;
    mw->n_layers = n_layers;
    size_t L = (size_t)n_layers;
    mw->norm = calloc(L, sizeof(float *));    mw->conv_w = calloc(L, sizeof(float *));
    mw->conv_b = calloc(L, sizeof(float *));  mw->dt_b = calloc(L, sizeof(float *));
    mw->A = calloc(L, sizeof(float *));       mw->D = calloc(L, sizeof(float *));
    mw->in_proj = calloc(L, sizeof(tn_i8 *)); mw->x_proj = calloc(L, sizeof(tn_i8 *));
    mw->dt_proj = calloc(L, sizeof(tn_i8 *)); mw->out_proj = calloc(L, sizeof(tn_i8 *));
    mw->in_type = calloc(L, sizeof(int));     mw->x_type = calloc(L, sizeof(int));
    mw->dt_type = calloc(L, sizeof(int));     mw->out_type = calloc(L, sizeof(int));
    if (!mw->norm || !mw->conv_w || !mw->conv_b || !mw->dt_b || !mw->A || !mw->D ||
        !mw->in_proj || !mw->x_proj || !mw->dt_proj || !mw->out_proj ||
        !mw->in_type || !mw->x_type || !mw->dt_type || !mw->out_type) {
        mamba_weights_free(mw);
        return TN_ERR_OOM;
    }
    *out = mw;
    return TN_OK;
}

void mamba_weights_free(MambaWeights *mw) {
    if (!mw) return;
    /* Tensor data is owned by the mmap / GGUF weight store, not by us. */
    free(mw->norm); free(mw->conv_w); free(mw->conv_b); free(mw->dt_b);
    free(mw->A); free(mw->D); free(mw->in_proj); free(mw->x_proj);
    free(mw->dt_proj); free(mw->out_proj); free(mw->in_type); free(mw->x_type);
    free(mw->dt_type); free(mw->out_type);
    free(mw);
}

TernaryError mamba_state_alloc(MambaState **out, int n_layers, const MoEConfig *mc) {
    if (!out || !mc || n_layers <= 0 || mc->ssm_inner_size <= 0 || mc->ssm_state_size <= 0 ||
        mc->ssm_conv_kernel <= 0 || mc->ssm_time_step_rank <= 0)
        return TN_ERR_INVALID_ARGS;
    MambaState *ms = (MambaState *)calloc(1, sizeof(*ms));
    if (!ms) return TN_ERR_OOM;
    ms->n_layers = n_layers;
    ms->d_inner = mc->ssm_inner_size;
    ms->d_state = mc->ssm_state_size;
    ms->d_conv = mc->ssm_conv_kernel;
    ms->dt_rank = mc->ssm_time_step_rank;
    size_t conv_n, ssm_n;
    if (tn_size_mul3((size_t)n_layers, (size_t)ms->d_inner,
                     (size_t)(ms->d_conv > 1 ? ms->d_conv - 1 : 1), &conv_n) ||
        tn_size_mul3((size_t)n_layers, (size_t)ms->d_inner, (size_t)ms->d_state, &ssm_n)) {
        free(ms);
        return TN_ERR_OOM;
    }
    ms->conv_state = (float *)tn_aligned_calloc(conv_n, sizeof(float), TN_SIMD_ALIGN);
    ms->ssm_state  = (float *)tn_aligned_calloc(ssm_n, sizeof(float), TN_SIMD_ALIGN);
    ms->xz  = (float *)tn_aligned_calloc((size_t)ms->d_inner * 2, sizeof(float), TN_SIMD_ALIGN);
    ms->xc  = (float *)tn_aligned_calloc((size_t)ms->d_inner, sizeof(float), TN_SIMD_ALIGN);
    ms->xdb = (float *)tn_aligned_calloc((size_t)ms->dt_rank + 2u * (size_t)ms->d_state,
                                         sizeof(float), TN_SIMD_ALIGN);
    ms->dt  = (float *)tn_aligned_calloc((size_t)ms->d_inner, sizeof(float), TN_SIMD_ALIGN);
    ms->y   = (float *)tn_aligned_calloc((size_t)ms->d_inner, sizeof(float), TN_SIMD_ALIGN);
    if (!ms->conv_state || !ms->ssm_state || !ms->xz || !ms->xc || !ms->xdb || !ms->dt || !ms->y) {
        mamba_state_free(ms);
        return TN_ERR_OOM;
    }
    *out = ms;
    return TN_OK;
}

void mamba_state_free(MambaState *ms) {
    if (!ms) return;
    tn_aligned_free(ms->conv_state); tn_aligned_free(ms->ssm_state);
    tn_aligned_free(ms->xz); tn_aligned_free(ms->xc); tn_aligned_free(ms->xdb);
    tn_aligned_free(ms->dt); tn_aligned_free(ms->y);
    free(ms);
}

void mamba_state_reset(MambaState *ms) {
    if (!ms) return;
    int cw = ms->d_conv > 1 ? ms->d_conv - 1 : 1;
    memset(ms->conv_state, 0, (size_t)ms->n_layers * ms->d_inner * cw * sizeof(float));
    memset(ms->ssm_state, 0, (size_t)ms->n_layers * ms->d_inner * ms->d_state * sizeof(float));
}

static inline float silu(float v) { return v / (1.0f + expf(-v)); }
static inline float softplus(float v) { return v > 20.0f ? v : log1pf(expf(v)); }

/* One channel's causal conv1d step on its rolling state st[dc - 1]: returns
 * SiLU(conv) and shifts u into the state. The one-row and the rows path both
 * call this and scan_step(), so a row gets the same bits on either. */
static inline float conv_step(float *st, const float *wc, float bias, float u, int dc) {
    float acc = bias;
    for (int k = 0; k < dc - 1; k++) acc += wc[k] * st[k];
    acc += wc[dc - 1] * u;
    for (int k = 0; k < dc - 2; k++) st[k] = st[k + 1];
    if (dc > 1) st[dc - 2] = u;
    return silu(acc);
}

/* One channel's selective-scan step on its state s[ds]: returns s.C + D u. */
static inline float scan_step(float *s, const float *a, const float *B, const float *C, int ds,
                              float dt, float xu, float d) {
    float yc = 0.0f;
    for (int n = 0; n < ds; n++) {
        s[n] = s[n] * expf(dt * a[n]) + dt * B[n] * xu;
        yc += s[n] * C[n];
    }
    return yc + d * xu;
}

void mamba_block_forward(float *x, float *xb, float *xb2, MambaState *ms,
                         const MambaWeights *mw, const Config *cfg, const MoEConfig *mc,
                         int layer, int pos, ThreadPool *tp) {
    (void)mc;
    const int dim = cfg->dim, di = ms->d_inner, ds = ms->d_state;
    const int dc = ms->d_conv, dr = ms->dt_rank, cw = dc > 1 ? dc - 1 : 1;
    /* Each layer resets its own state at position 0 (2026-10-18: was "layer 0
     * resets all", which a distributed worker running layers a..b, a > 0,
     * would never trigger). */
    if (pos == 0) {
        memset(ms->conv_state + (size_t)layer * di * cw, 0, (size_t)di * cw * sizeof(float));
        memset(ms->ssm_state + (size_t)layer * di * ds, 0, (size_t)di * ds * sizeof(float));
    }

    /* norm + in-projection -> [u | z] */
    tn_rmsnorm(xb, x, mw->norm[layer], dim, cfg->rms_norm_eps);
    tn_dense_matmul_dispatch(ms->xz, xb, mw->in_proj[layer], mw->in_type[layer], dim, 2 * di, tp);
    const float *u = ms->xz, *z = ms->xz + di;

    /* depthwise causal conv1d with rolling state, then SiLU */
    float *cst = ms->conv_state + (size_t)layer * di * cw;
    const float *cwgt = mw->conv_w[layer], *cb = mw->conv_b[layer];
    for (int c = 0; c < di; c++)
        ms->xc[c] = conv_step(cst + (size_t)c * cw, cwgt + (size_t)c * dc, cb ? cb[c] : 0.0f,
                              u[c], dc);

    /* x-projection -> [dt_r | B | C]; dt = softplus(W_dt dt_r + b) */
    tn_dense_matmul_dispatch(ms->xdb, ms->xc, mw->x_proj[layer], mw->x_type[layer], di, dr + 2 * ds, tp);
    tn_dense_matmul_dispatch(ms->dt, ms->xdb, mw->dt_proj[layer], mw->dt_type[layer], dr, di, tp);
    const float *B = ms->xdb + dr, *C = ms->xdb + dr + ds;
    const float *A = mw->A[layer], *Dv = mw->D[layer], *dtb = mw->dt_b[layer];

    /* selective scan (one step), gated by SiLU(z) */
    float *sst = ms->ssm_state + (size_t)layer * di * ds;
    for (int c = 0; c < di; c++) {
        float dt = softplus(ms->dt[c] + (dtb ? dtb[c] : 0.0f));
        float yc = scan_step(sst + (size_t)c * ds, A + (size_t)c * ds, B, C, ds, dt, ms->xc[c],
                             Dv[c]);
        ms->y[c] = yc * silu(z[c]);
    }

    tn_dense_matmul_dispatch(xb2, ms->y, mw->out_proj[layer], mw->out_type[layer], di, dim, tp);
    tn_vec_add(x, x, xb2, dim);
}

/* ── Rows of several sequences (2026-11-17, ROADMAP 3.1) ─────────────────── */

/* [rows][2 di | di | dr + 2 ds | dr | di | di] floats: xz, xc, xdb, dt_r, dt, y */
static TN_THREAD_LOCAL TnThreadBuf s_mamba_rows_buf;

typedef struct {
    RunState *const *states;
    const MambaWeights *mw;
    int layer, n, di, ds, dc, dr;
    const float *xz, *xdb, *dt;
    float *xc, *y;
} MambaRowsArgs;

/* Channels [start, end): every row's conv step, rows in order, so rows of one
 * sequence update its conv state in position order. Channels are independent. */
static void rows_conv_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const MambaRowsArgs *a = (const MambaRowsArgs *)arg;
    const int di = a->di, dc = a->dc, cw = dc > 1 ? dc - 1 : 1;
    const float *cwgt = a->mw->conv_w[a->layer], *cb = a->mw->conv_b[a->layer];
    for (int c = start; c < end; c++)
        for (int k = 0; k < a->n; k++) {
            float *st = a->states[k]->mamba->conv_state + ((size_t)a->layer * di + c) * cw;
            a->xc[(size_t)k * di + c] = conv_step(st, cwgt + (size_t)c * dc, cb ? cb[c] : 0.0f,
                                                  a->xz[(size_t)k * 2 * di + c], dc);
        }
}

/* Channels [start, end): every row's scan step, rows in order, gated by SiLU(z). */
static void rows_scan_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const MambaRowsArgs *a = (const MambaRowsArgs *)arg;
    const int di = a->di, ds = a->ds, dr = a->dr, w = dr + 2 * ds;
    const float *A = a->mw->A[a->layer], *Dv = a->mw->D[a->layer], *dtb = a->mw->dt_b[a->layer];
    for (int c = start; c < end; c++)
        for (int k = 0; k < a->n; k++) {
            float *sst = a->states[k]->mamba->ssm_state + ((size_t)a->layer * di + c) * ds;
            const float *B = a->xdb + (size_t)k * w + dr, *C = B + ds;
            float dt = softplus(a->dt[(size_t)k * di + c] + (dtb ? dtb[c] : 0.0f));
            float yc = scan_step(sst, A + (size_t)c * ds, B, C, ds, dt, a->xc[(size_t)k * di + c],
                                 Dv[c]);
            a->y[(size_t)k * di + c] = yc * silu(a->xz[(size_t)k * 2 * di + di + c]);
        }
}

TernaryError mamba_block_forward_rows(SpecBatchScratch *sb, RunState *const *states,
                                      const int *pos_arr, int n_rows, const MambaWeights *mw,
                                      const Config *cfg, int layer, ThreadPool *tp) {
    if (!sb || !states || !pos_arr || n_rows <= 0 || !mw) return TN_ERR_INVALID_ARGS;
    const MambaState *m0 = states[0]->mamba;
    for (int k = 0; k < n_rows; k++)
        if (!states[k]->mamba) return TN_ERR_INVALID_ARGS;
    const int dim = cfg->dim, di = m0->d_inner, ds = m0->d_state, dc = m0->d_conv;
    const int dr = m0->dt_rank, cw = dc > 1 ? dc - 1 : 1, xw = dr + 2 * ds;
    const size_t nr = (size_t)n_rows;
    float *xz = (float *)tn_thread_buf(&s_mamba_rows_buf,
                                       nr * (size_t)(5 * di + xw + dr) * sizeof(float));
    if (!xz) return TN_ERR_OOM;
    float *xc = xz + nr * 2 * (size_t)di, *xdb = xc + nr * (size_t)di;
    float *dtr = xdb + nr * (size_t)xw, *dt = dtr + nr * (size_t)dr, *y = dt + nr * (size_t)di;

    /* Step 1: a row at position 0 starts its sequence: clear that state's
     * layer (rows of one state come in position order, so before any of its
     * rows run). */
    for (int k = 0; k < n_rows; k++) {
        if (pos_arr[k] != 0) continue;
        MambaState *ms = states[k]->mamba;
        memset(ms->conv_state + (size_t)layer * di * cw, 0, (size_t)di * cw * sizeof(float));
        memset(ms->ssm_state + (size_t)layer * di * ds, 0, (size_t)di * ds * sizeof(float));
    }

    /* Step 2: norm and in-projection over all rows -> [u | z] per row. */
    for (int k = 0; k < n_rows; k++)
        tn_rmsnorm(sb->xb + (size_t)k * dim, sb->x + (size_t)k * dim, mw->norm[layer], dim,
                   cfg->rms_norm_eps);
    tn_dense_matmul_dispatch_batch(xz, sb->xb, mw->in_proj[layer], mw->in_type[layer], dim,
                                   2 * di, n_rows, tp);

    /* Step 3: conv per channel, then the x and dt projections over all rows. */
    MambaRowsArgs a = { states, mw, layer, n_rows, di, ds, dc, dr, xz, xdb, dt, xc, y };
    if (tp) threadpool_dispatch_chunked(tp, rows_conv_task, &a, di, 0);
    else    rows_conv_task(&a, 0, 0, di);
    tn_dense_matmul_dispatch_batch(xdb, xc, mw->x_proj[layer], mw->x_type[layer], di, xw,
                                   n_rows, tp);
    for (int k = 0; k < n_rows; k++)
        memcpy(dtr + (size_t)k * dr, xdb + (size_t)k * xw, (size_t)dr * sizeof(float));
    tn_dense_matmul_dispatch_batch(dt, dtr, mw->dt_proj[layer], mw->dt_type[layer], dr, di,
                                   n_rows, tp);

    /* Step 4: the scan per channel, then the out-projection and residual. */
    if (tp) threadpool_dispatch_chunked(tp, rows_scan_task, &a, di, 0);
    else    rows_scan_task(&a, 0, 0, di);
    tn_dense_matmul_dispatch_batch(sb->xb2, y, mw->out_proj[layer], mw->out_type[layer], di, dim,
                                   n_rows, tp);
    tn_vec_add(sb->x, sb->x, sb->xb2, n_rows * dim);
    return TN_OK;
}

/* ── Mamba-1 mixer of a hybrid stack (Jamba, 2026-12-03) ────────────────── */

/* Scratch of mamba1_forward_runs, per calling thread: xz [n][2 d_inner],
 * xc [n][d_inner], xdb [n][dt_rank + 2 d_state], dt [n][d_inner],
 * y [n][d_inner]. */
static TN_THREAD_LOCAL TnThreadBuf s_m1_xz, s_m1_xc, s_m1_xdb, s_m1_dt, s_m1_y;

typedef struct {
    const Mamba1Layer *L;
    const Mamba1Shape *sh;
    const Mamba1Run   *runs;
    int n_runs;
    float *xz, *xc, *xdb, *dt, *y;
} Mamba1RowsArgs;

/* Channels [start, end): each run's rows in order through the conv. */
static void m1_conv_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const Mamba1RowsArgs *a = (const Mamba1RowsArgs *)arg;
    const int di = a->sh->d_inner, dc = a->sh->d_conv, cw = dc > 1 ? dc - 1 : 1;
    for (int ri = 0; ri < a->n_runs; ri++) {
        const Mamba1Run *R = &a->runs[ri];
        for (int c = start; c < end; c++) {
            float *st = R->conv_state + (size_t)c * cw;
            for (int r = R->r0; r < R->r0 + R->n; r++)
                a->xc[(size_t)r * di + c] = conv_step(st, a->L->conv_w + (size_t)c * dc,
                                                      a->L->conv_b ? a->L->conv_b[c] : 0.0f,
                                                      a->xz[(size_t)r * 2 * di + c], dc);
        }
    }
}

/* Channels [start, end): each run's rows in order through the scan, the
 * output gated by SiLU(z). */
static void m1_scan_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const Mamba1RowsArgs *a = (const Mamba1RowsArgs *)arg;
    const int di = a->sh->d_inner, ds = a->sh->d_state, dr = a->sh->dt_rank;
    const size_t xw = (size_t)dr + 2u * (size_t)ds;
    for (int ri = 0; ri < a->n_runs; ri++) {
        const Mamba1Run *R = &a->runs[ri];
        for (int c = start; c < end; c++) {
            float *st = R->ssm_state + (size_t)c * ds;
            for (int r = R->r0; r < R->r0 + R->n; r++) {
                const float *B = a->xdb + (size_t)r * xw + dr, *C = B + ds;
                const float dt = softplus(a->dt[(size_t)r * di + c] +
                                          (a->L->dt_b ? a->L->dt_b[c] : 0.0f));
                const float yc = scan_step(st, a->L->A + (size_t)c * ds, B, C, ds, dt,
                                           a->xc[(size_t)r * di + c], a->L->D[c]);
                a->y[(size_t)r * di + c] = yc * silu(a->xz[(size_t)r * 2 * di + di + c]);
            }
        }
    }
}

TernaryError mamba1_forward_runs(float *out, const float *xn, int n_rows, int dim,
                                 const Mamba1Layer *L, const Mamba1Shape *sh,
                                 const Mamba1Run *runs, int n_runs, ThreadPool *tp) {
    const int di = sh->d_inner, ds = sh->d_state, dr = sh->dt_rank;
    const size_t n = (size_t)n_rows, xw = (size_t)dr + 2u * (size_t)ds;
    float *xz = (float *)tn_thread_buf(&s_m1_xz, n * 2u * (size_t)di * sizeof(float));
    float *xc = (float *)tn_thread_buf(&s_m1_xc, n * (size_t)di * sizeof(float));
    float *xdb = (float *)tn_thread_buf(&s_m1_xdb, n * xw * sizeof(float));
    float *dt = (float *)tn_thread_buf(&s_m1_dt, n * (size_t)di * sizeof(float));
    float *y = (float *)tn_thread_buf(&s_m1_y, n * (size_t)di * sizeof(float));
    if (!xz || !xc || !xdb || !dt || !y) return TN_ERR_OOM;
    Mamba1RowsArgs a = { L, sh, runs, n_runs, xz, xc, xdb, dt, y };

    /* Step 1: [u | z] = W_in xn, then the causal conv and SiLU per channel. */
    tn_dense_matmul_dispatch_batch(xz, xn, L->in_proj, L->in_type, dim, 2 * di, n_rows, tp);
    if (tp) threadpool_dispatch(tp, m1_conv_task, &a, di);
    else    m1_conv_task(&a, 0, 0, di);

    /* Step 2: [dt_r | B | C] = W_x u, Jamba's RMSNorms on each, then
     * dt = W_dt dt_r (softplus with its bias in the scan). */
    tn_dense_matmul_dispatch_batch(xdb, xc, L->x_proj, L->x_type, di, (int)xw, n_rows, tp);
    for (size_t r = 0; r < n; r++) {
        float *row = xdb + r * xw;
        if (L->dt_norm) tn_rmsnorm(row, row, L->dt_norm, dr, sh->norm_eps);
        if (L->b_norm) tn_rmsnorm(row + dr, row + dr, L->b_norm, ds, sh->norm_eps);
        if (L->c_norm) tn_rmsnorm(row + dr + ds, row + dr + ds, L->c_norm, ds, sh->norm_eps);
    }
    /* dt_r rows are xw apart in xdb; the projection reads them packed. */
    float *dtr = y;   /* free until the scan */
    for (size_t r = 0; r < n; r++) memcpy(dtr + r * dr, xdb + r * xw, (size_t)dr * sizeof(float));
    tn_dense_matmul_dispatch_batch(dt, dtr, L->dt_proj, L->dt_type, dr, di, n_rows, tp);

    /* Step 3: the selective scan, gated by SiLU(z), then the out projection. */
    if (tp) threadpool_dispatch(tp, m1_scan_task, &a, di);
    else    m1_scan_task(&a, 0, 0, di);
    tn_dense_matmul_dispatch_batch(out, y, L->out_proj, L->out_type, di, dim, n_rows, tp);
    return TN_OK;
}
