/*
 * encoder.c — BERT, nomic-bert and ModernBERT encoder forward passes,
 * pooling, the rank head and the laya decision head (2026-11-20,
 * ModernBERT and the heads 2026-11-24). Design and the reference graphs:
 * include/transformer/encoder.h.
 *
 * A sequence runs as one batch of n rows: every projection reads its
 * weights once for all rows (tn_dense_matmul_dispatch_batch), attention is
 * the n x n softmax per head in query x key tiles with an online softmax
 * (no causal mask: the model is bidirectional; ModernBERT's windowed layers
 * mask positions more than swa_window/2 away).
 */
#include "transformer/encoder.h"
#include "backend/backend.h"
#include "transformer/dense_matmul_dispatch.h"
#include "math/rope.h"
#include "math/simd_dispatch.h"
#include "memory/thread_buf.h"
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static TN_THREAD_LOCAL TnThreadBuf s_enc_buf;

void encoder_layernorm(float *out, const float *x, const float *w, const float *b, int n, float eps) {
    double mean = 0.0, var = 0.0;
    for (int i = 0; i < n; i++) mean += x[i];
    mean /= n;
    for (int i = 0; i < n; i++) { double d = x[i] - mean; var += d * d; }
    var /= n;
    const float inv = (float)(1.0 / sqrt(var + (double)eps));
    for (int i = 0; i < n; i++) {
        float v = (x[i] - (float)mean) * inv;
        out[i] = (w ? v * w[i] : v) + (b ? b[i] : 0.0f);
    }
}


static float enc_gelu(float v) {
    return 0.5f * v * (1.0f + tanhf(0.79788456080286535587989211986876f * v * (1.0f + 0.044715f * v * v)));
}

/* exp(x) for x <= 0 (Cephes expf: x = n ln2 + f, a degree-5 polynomial
 * in f, then n into the exponent bits). Within 2 ulp of expf and inline,
 * so a loop over it vectorizes: libm's expf per score was a large part of
 * the attention time at 7000 tokens. Values below -87 give exp(-87).
 * The clamp compares the float's bits as an unsigned integer: a negative
 * float's bits grow with |x| and a positive one's lie below -87's, so it
 * equals x < -87 ? -87 : x for every float but a NaN with the sign bit set
 * (which becomes -87). gcc 13 keeps the float compare as a branch (it
 * could trap), and the branch stops the loops over it vectorizing.
 * n is x log2(e) rounded by truncating y - 0.5 (y <= 0): gcc does not
 * vectorize floorf without -ffast-math, and over every float in [-87, 0]
 * the two roundings give a different result for 10 of 1.1e9 inputs, with
 * the same 8.3e-8 worst relative error. */
static inline float enc_exp_neg(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    u = u > 0xC2AE0000u ? 0xC2AE0000u : u;   /* -87.0f */
    memcpy(&x, &u, sizeof(x));
    const int32_t ni = (int32_t)(x * 1.44269504088896341f - 0.5f);
    const float n = (float)ni;
    const float f = x - n * 0.693359375f + n * 2.12194440e-4f;
    float p = 1.9875691500e-4f;
    p = p * f + 1.3981999507e-3f;
    p = p * f + 8.3334519073e-3f;
    p = p * f + 4.1665795894e-2f;
    p = p * f + 1.6666665459e-1f;
    p = p * f + 5.0000001201e-1f;
    p = p * f * f + f + 1.0f;
    /* Attention also calls this on keys outside a row's window, whose x may
     * be positive and push ni + 127 past 255 (the result is discarded):
     * shifted as unsigned, that stays defined. */
    const int32_t bits = (int32_t)((uint32_t)(ni + 127) << 23);
    float scale;
    memcpy(&scale, &bits, sizeof(scale));
    return p * scale;
}

/* GELU with the exact erf, as ggml_vec_gelu_erf_f32. */
static float enc_gelu_erf(float v) {
    return 0.5f * v * (1.0f + erff(v * 0.70710678118654752440f));
}

/* GELU with erf as enc_gelu_erf(), in a form a loop over vectorizes:
 * erf(|z|) = 1 - t P(t) exp(-z^2), t = 1 / (1 + 0.3275911 |z|)
 * (Abramowitz and Stegun 7.1.26), and GELU = (v + |v| erf(|z|)) / 2 has
 * no branch. libm's erff does not vectorize and cost 20 ns a value on an
 * i7-8850H, against 2 ns here. The largest error is 4.7e-7 (at v = 4.0),
 * libm erff's 4.5e-7. Only the bert FFN uses it: ModernBERT and the
 * heads keep enc_gelu_erf(). */
static inline float enc_gelu_erf_vec(float v) {
    const float z = fabsf(v) * 0.70710678118654752440f;
    const float t = 1.0f / (1.0f + 0.3275911f * z);
    float p = 1.061405429f;
    p = p * t - 1.453152027f;
    p = p * t + 1.421413741f;
    p = p * t - 0.284496736f;
    p = p * t + 0.254829592f;
    const float erfc = p * t * enc_exp_neg(-z * z);
    return 0.5f * (v + fabsf(v) * (1.0f - erfc));
}

typedef struct {
    float       *x;
    const float *w, *b;
    int          dim;
    float        eps;
    int          rms;   /* RMSNorm (no mean, no bias) instead of LayerNorm */
} EncNormArgs;

/* RMSNorm of one row (torch.nn.RMSNorm, ggml_rms_norm): x / sqrt(mean(x^2)
 * + eps) * w, the sum in double as encoder_layernorm's. */
static void enc_rmsnorm(float *x, const float *w, int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
    const float inv = (float)(1.0 / sqrt(ss / n + (double)eps));
    for (int i = 0; i < n; i++) x[i] = x[i] * inv * w[i];
}

static void enc_norm_task(void *arg, int thread_id, int start, int end) {
    const EncNormArgs *a = (const EncNormArgs *)arg;
    (void)thread_id;
    for (int k = start; k < end; k++) {
        float *row = a->x + (size_t)k * a->dim;
        if (a->rms) enc_rmsnorm(row, a->w, a->dim, a->eps);
        else encoder_layernorm(row, row, a->w, a->b, a->dim, a->eps);
    }
}

/* LayerNorm of each of n rows of width dim, in place (w, b may be NULL),
 * rows spread over tp (NULL: this thread). Each row is normed as alone. */
static void enc_norm_rows(float *x, int n, int dim, const float *w, const float *b, float eps,
                          ThreadPool *tp) {
    EncNormArgs a = { x, w, b, dim, eps, 0 };
    threadpool_dispatch_chunked(tp, enc_norm_task, &a, n, 0);
}

/* The model's own norm of n rows (ew->rms: RMSNorm with weight w; else
 * LayerNorm with w and b), in place. */
static void enc_model_norm(const EncoderWeights *ew, float *x, int n, const float *w,
                           const float *b, ThreadPool *tp) {
    EncNormArgs a = { x, w, b, ew->dim, ew->eps, ew->rms };
    threadpool_dispatch_chunked(tp, enc_norm_task, &a, n, 0);
}

/* x += y, n rows of width dim. */
static void enc_add_rows(float *x, const float *y, int n, int dim) {
    tn_vec_add(x, x, y, n * dim);
}

typedef struct {
    const float *q, *k, *v;
    float *kt;           /* K by head and key tile: [n_heads][n_tiles][hd][ENC_ATT_KB] */
    float *vt;           /* V by head and key tile: [n_heads][n_tiles][ENC_ATT_KB][hd] */
    float *out, *att;
    const int *lo, *hi;  /* row i attends to rows [lo[i], hi[i]): its own sequence */
    const int *tile_r0, *tile_nk;          /* key tile t: rows [tile_r0, + tile_nk) */
    const int *blk_i0, *blk_nq, *blk_t0;   /* query block b: rows [blk_i0, + blk_nq) of one
                                              sequence, whose first key tile is blk_t0 */
    int n_tiles, n_blocks, dim, hd, n_heads;
    int half_window;     /* > 0: key j is seen from query i only when |i - j| <= half_window */
    const EncRun *run;   /* polled per block: a stopped pass leaves the rest undone */
} EncAttnArgs;

/* 1 when run's abort poll says stop. The poll is sticky (a cancel flag or a
 * passed deadline), so every thread and every later check sees the same. */
static int enc_aborted(const EncRun *run) {
    return run && run->aborted && run->aborted(run->abort_arg);
}

static ThreadPool *enc_tp(const EncRun *run) { return run ? run->tp : NULL; }

/* Rows of one projection call between abort polls: a 7000-row FFN took
 * 5 s on an 8-core aarch64 host in one call, longer than a short
 * --step-timeout allows between polls. Rows are independent, so the split
 * does not change the result; the weights are read once per chunk. */
#define ENC_ROW_CHUNK 1024

/* out[n][rows] = x[n][cols] W^T + b, in chunks of rows; stops early (the
 * rest left undone) once run's abort poll says so. */
static void enc_linear(float *out, const float *x, const EncLinear *L, int cols, int rows, int n,
                       const EncRun *run) {
    for (int k0 = 0; k0 < n; k0 += ENC_ROW_CHUNK) {
        if (k0 && enc_aborted(run)) return;
        const int m = n - k0 < ENC_ROW_CHUNK ? n - k0 : ENC_ROW_CHUNK;
        tn_dense_matmul_dispatch_batch(out + (size_t)k0 * rows, x + (size_t)k0 * cols, L->w, L->type, cols,
                                       rows, m, enc_tp(run));
    }
    if (L->b)
        for (int k = 0; k < n; k++) tn_vec_add(out + (size_t)k * rows, out + (size_t)k * rows, L->b, rows);
}

/* Attention runs in tiles: a block of ENC_ATT_QB query rows of one head
 * walks the keys ENC_ATT_KB at a time with an online softmax, so each K
 * and V tile is read once from memory for the whole block and stays in L1
 * while it is used. K is transposed once per layer into tiles (EncAttnArgs.kt)
 * so the scores of a query are plain loops over contiguous keys the
 * compiler vectorizes. Each head's slice of a V tile is copied once per
 * layer too (EncAttnArgs.vt), its rows hd floats apart: in place they sit
 * one model row apart (4 KiB for a 1024-wide model), which maps a tile's
 * 64 rows onto the same few L1 sets. Each sequence's key tiles and query
 * blocks start at its own first row, so a sequence of a batch runs exactly
 * the tiles it runs alone and gets the same bits (the rest of a pass is
 * per row or per sequence too). One (head, query row) at a time with a dot
 * product per key instead streams the whole K and V per row: a 7000-token
 * rerank took 159 s on arnold that way, against 38 s for llama.cpp. */
#define ENC_ATT_QB 16
#define ENC_ATT_KB 64

/* Floats of one thread's attention scratch for head width hd: the scores,
 * the output accumulators and a spare row, each row's max and sum. */
static size_t enc_att_floats(int hd) {
    return (size_t)ENC_ATT_QB * ENC_ATT_KB + (size_t)(ENC_ATT_QB + 1) * hd + 2 * ENC_ATT_QB;
}

/* Key tiles of a sequence of n rows. */
static int enc_att_tiles(int n) { return (n + ENC_ATT_KB - 1) / ENC_ATT_KB; }

/* Items are (head, key tile): K's rows of that tile, transposed into
 * a->kt, zero past the tile's rows (its sequence's end), and V's rows of
 * that head copied one after the other into a->vt. */
static void enc_kt_task(void *arg, int thread_id, int start, int end) {
    const EncAttnArgs *a = (const EncAttnArgs *)arg;
    const int hd = a->hd, tiles = a->n_tiles;
    (void)thread_id;
    for (int it = start; it < end; it++) {
        const int h = it / tiles, t = it % tiles, t0 = a->tile_r0[t], nk = a->tile_nk[t];
        float *kt = a->kt + ((size_t)h * tiles + t) * (size_t)hd * ENC_ATT_KB;
        float *vt = a->vt + ((size_t)h * tiles + t) * (size_t)hd * ENC_ATT_KB;
        for (int j = 0; j < nk; j++) {
            const float *kj = a->k + (size_t)(t0 + j) * a->dim + (size_t)h * hd;
            for (int d = 0; d < hd; d++) kt[(size_t)d * ENC_ATT_KB + j] = kj[d];
            memcpy(vt + (size_t)j * hd, a->v + (size_t)(t0 + j) * a->dim + (size_t)h * hd,
                   (size_t)hd * sizeof(float));
        }
        for (int d = 0; nk < ENC_ATT_KB && d < hd; d++)
            memset(kt + (size_t)d * ENC_ATT_KB + nk, 0, (size_t)(ENC_ATT_KB - nk) * sizeof(float));
    }
}

/* The keys query row i sees: [*j0, *j1). */
static void enc_att_range(const EncAttnArgs *a, int i, int *j0, int *j1) {
    *j0 = a->lo[i];
    *j1 = a->hi[i];
    if (a->half_window > 0) {
        if (i - a->half_window > *j0) *j0 = i - a->half_window;
        if (i + a->half_window + 1 < *j1) *j1 = i + a->half_window + 1;
    }
}

/* One block of query rows in flight: rows i0 .. i0 + nq of head h, each
 * row's key range [r0, r1), and the thread's scratch (enc_att_floats). */
typedef struct {
    int    h, i0, nq;
    int    r0[ENC_ATT_QB], r1[ENC_ATT_QB];
    float *sc, *acc, *mx, *sum;
    float *spare;        /* hd floats: the unused second row of a pair */
} EncAttBlock;

/* Columns of the P V register tile: two rows of 32 floats are eight
 * 8-wide accumulators on AVX2, which stay in registers. */
#define ENC_ATT_NR 32

/* S[j] = scale * sum_d q[d] kt[d][j] over one tile row: the 64 sums live
 * in a local array (eight AVX2 registers), not in s, which the compiler
 * must assume may alias kt. */
static void enc_att_qk(float *s, const float *q, const float *kt, int hd, float scale) {
    float c[ENC_ATT_KB];
    for (int j = 0; j < ENC_ATT_KB; j++) c[j] = 0.0f;
    for (int d = 0; d < hd; d++) {
        const float qd = q[d];
        const float *kd = kt + (size_t)d * ENC_ATT_KB;
        for (int j = 0; j < ENC_ATT_KB; j++) c[j] += qd * kd[j];
    }
    for (int j = 0; j < ENC_ATT_KB; j++) s[j] = c[j] * scale;
}

/* o0[d] += sum_j p0[j] v[j * hd + d] and the same for o1, p1, d in [0,
 * ENC_ATT_NR), j in order: each V row loaded once for both rows. v is a
 * head's V tile (EncAttnArgs.vt), rows hd apart; indexed directly, gcc
 * keeps c0 and c1 in registers, which it did not through an array of row
 * pointers (P V then ran at 4.6 GFLOP/s a thread on an i7-12800H, 44 now). */
static void enc_att_pv2(float *o0, float *o1, const float *p0, const float *p1, const float *v,
                        int hd, int nk) {
    float c0[ENC_ATT_NR], c1[ENC_ATT_NR];
    for (int d = 0; d < ENC_ATT_NR; d++) { c0[d] = o0[d]; c1[d] = o1[d]; }
    for (int j = 0; j < nk; j++) {
        const float *vj = v + (size_t)j * hd;
        const float w0 = p0[j], w1 = p1[j];
        for (int d = 0; d < ENC_ATT_NR; d++) {
            c0[d] += w0 * vj[d];
            c1[d] += w1 * vj[d];
        }
    }
    for (int d = 0; d < ENC_ATT_NR; d++) { o0[d] = c0[d]; o1[d] = c1[d]; }
}

/* Key tile `tile`, rows [t0, t0 + nk), for the rows of block b, as two
 * small matrix products in register tiles: S = Q K^T over the whole tile
 * (from a->kt), the online softmax update of each row, then O += P V.
 * Keys outside a row's own range get probability 0.
 * Head widths that are not a multiple of ENC_ATT_NR finish P V in a plain
 * loop. */
static void enc_att_tile(const EncAttnArgs *a, EncAttBlock *b, int tile, int t0, int nk) {
    const int hd = a->hd, nq = b->nq;
    const size_t col = (size_t)b->h * hd;
    const float *kt = a->kt + ((size_t)b->h * a->n_tiles + (size_t)tile) * (size_t)hd * ENC_ATT_KB;
    const float *vt = a->vt + ((size_t)b->h * a->n_tiles + (size_t)tile) * (size_t)hd * ENC_ATT_KB;
    /* Step 1: S = Q K^T * scale. */
    const float scale = 1.0f / sqrtf((float)hd);
    for (int r = 0; r < nq; r++)
        enc_att_qk(b->sc + (size_t)r * ENC_ATT_KB, a->q + (size_t)(b->i0 + r) * a->dim + col, kt, hd, scale);
    /* Step 2: per row, the max in range, the rescale, and P in place of S. */
    for (int r = 0; r < nq; r++) {
        const int j0 = (b->r0[r] > t0 ? b->r0[r] : t0) - t0;
        const int j1 = (b->r1[r] < t0 + nk ? b->r1[r] : t0 + nk) - t0;
        float *s = b->sc + (size_t)r * ENC_ATT_KB, tmax = -INFINITY;
        for (int j = j0; j < j1; j++) tmax = s[j] > tmax ? s[j] : tmax;
        if (j0 >= j1) {
            memset(s, 0, ENC_ATT_KB * sizeof(float));
            continue;
        }
        if (tmax > b->mx[r]) {
            const float c = b->mx[r] == -INFINITY ? 0.0f : expf(b->mx[r] - tmax);
            float *o = b->acc + (size_t)r * hd;
            b->sum[r] *= c;
            for (int d = 0; d < hd; d++) o[d] *= c;
            b->mx[r] = tmax;
        }
        const float m = b->mx[r];
        for (int j = 0; j < ENC_ATT_KB; j++) s[j] = enc_exp_neg(s[j] - m);
        for (int j = 0; j < j0; j++) s[j] = 0.0f;
        for (int j = j1; j < ENC_ATT_KB; j++) s[j] = 0.0f;
        float add = 0.0f;
        for (int j = j0; j < j1; j++) add += s[j];
        b->sum[r] += add;
    }
    /* Step 3: O += P V. */
    /* Rows in pairs (an odd last row pairs with itself into a scratch
     * row); head widths that are not a multiple of ENC_ATT_NR finish in
     * a plain loop. */
    const int hd_tiled = hd - hd % ENC_ATT_NR;
    for (int r = 0; r < nq; r += 2) {
        const float *p0 = b->sc + (size_t)r * ENC_ATT_KB;
        const float *p1 = r + 1 < nq ? p0 + ENC_ATT_KB : p0;
        float *o0 = b->acc + (size_t)r * hd, *o1 = r + 1 < nq ? o0 + hd : b->spare;
        for (int d = 0; d < hd_tiled; d += ENC_ATT_NR)
            enc_att_pv2(o0 + d, o1 + d, p0, p1, vt + d, hd, nk);
    }
    for (int r = 0; hd_tiled < hd && r < nq; r++)
        for (int j = 0; j < nk; j++) {
            const float w = b->sc[(size_t)r * ENC_ATT_KB + j];
            for (int d = hd_tiled; d < hd; d++)
                b->acc[(size_t)r * hd + d] += w * vt[(size_t)j * hd + d];
        }
}

/* Items are (head, block of up to ENC_ATT_QB query rows of one sequence).
 * Rows of a block may see different key ranges (windows): the block walks
 * the tiles of their union, from its sequence's first row, and each row
 * skips the keys outside its own range. */
static void enc_attn_task(void *arg, int thread_id, int start, int end) {
    const EncAttnArgs *a = (const EncAttnArgs *)arg;
    const int hd = a->hd;
    EncAttBlock b;
    b.sc = a->att + (size_t)thread_id * enc_att_floats(hd);
    b.acc = b.sc + ENC_ATT_QB * ENC_ATT_KB;
    b.mx = b.acc + (size_t)ENC_ATT_QB * hd;
    b.sum = b.mx + ENC_ATT_QB;
    b.spare = b.sum + ENC_ATT_QB;
    for (int it = start; it < end; it++) {
        if (enc_aborted(a->run)) return;
        const int blk = it / a->n_heads;
        b.h = it % a->n_heads;
        b.i0 = a->blk_i0[blk];
        b.nq = a->blk_nq[blk];
        const int s0 = a->lo[b.i0];   /* the sequence's first row: its tile 0 */
        int u0 = INT_MAX, u1 = 0;
        for (int r = 0; r < b.nq; r++) {
            enc_att_range(a, b.i0 + r, &b.r0[r], &b.r1[r]);
            if (b.r0[r] < u0) u0 = b.r0[r];
            if (b.r1[r] > u1) u1 = b.r1[r];
            b.mx[r] = -INFINITY;
            b.sum[r] = 0.0f;
        }
        memset(b.acc, 0, (size_t)b.nq * hd * sizeof(float));
        for (int t0 = s0 + (u0 - s0) / ENC_ATT_KB * ENC_ATT_KB; t0 < u1; t0 += ENC_ATT_KB)
            enc_att_tile(a, &b, a->blk_t0[blk] + (t0 - s0) / ENC_ATT_KB, t0,
                         u1 - t0 < ENC_ATT_KB ? u1 - t0 : ENC_ATT_KB);
        for (int r = 0; r < b.nq; r++) {
            float *o = a->out + (size_t)(b.i0 + r) * a->dim + (size_t)b.h * hd;
            const float inv = b.sum[r] > 0.0f ? 1.0f / b.sum[r] : 0.0f;
            for (int d = 0; d < hd; d++) o[d] = b.acc[(size_t)r * hd + d] * inv;
        }
    }
}

/* Scratch of one forward pass over n rows (several sequences one after
 * the other): x (the hidden rows), the buffers every layer reuses, each
 * row's sequence bounds and position, and the attention's key tiles and
 * query blocks (EncAttnArgs). ff is the widest FFN half of any layer. */
typedef struct {
    float *x, *t, *q, *k, *v, *ao, *hu, *hg, *att;
    float *kt, *vt;              /* K and V in key tiles (EncAttnArgs.kt, .vt) */
    float *freq, *freq_swa;      /* RoPE frequencies, NULL when unused */
    int   *lo, *hi, *pos;        /* [n] */
    int   *tile_r0, *tile_nk;    /* [n_tiles] */
    int   *blk_i0, *blk_nq, *blk_t0;   /* [n_blocks] */
    int    n, n_tiles, n_blocks;
} EncScratch;

static TN_THREAD_LOCAL TnThreadBuf s_enc_rows;

static TernaryError enc_scratch(EncScratch *s, const EncoderWeights *ew, const EncSeq *seqs, int n_seq,
                                int ff, ThreadPool *tp) {
    /* Step 1: the rows of every sequence, its key tiles and query blocks
     * (each at most one per row). */
    int n = 0, tiles = 0, blocks = 0;
    for (int q = 0; q < n_seq; q++) {
        if (seqs[q].n <= 0 || seqs[q].n > INT32_MAX / 4 - n) return TN_ERR_INVALID_ARGS;
        n += seqs[q].n;
        tiles += enc_att_tiles(seqs[q].n);
        blocks += (seqs[q].n + ENC_ATT_QB - 1) / ENC_ATT_QB;
    }
    int *ri = (int *)tn_thread_buf(&s_enc_rows, ((size_t)n * 3 + (size_t)tiles * 2 + (size_t)blocks * 3) *
                                                    sizeof(int));
    if (!ri) return TN_ERR_OOM;
    s->lo = ri; s->hi = ri + n; s->pos = ri + 2 * (size_t)n;
    s->tile_r0 = ri + 3 * (size_t)n; s->tile_nk = s->tile_r0 + tiles;
    s->blk_i0 = s->tile_nk + tiles; s->blk_nq = s->blk_i0 + blocks; s->blk_t0 = s->blk_nq + blocks;
    s->n = n; s->n_tiles = tiles; s->n_blocks = blocks;
    for (int q = 0, r = 0, t = 0, b = 0; q < n_seq; r += seqs[q].n, q++) {
        const int m = seqs[q].n, t_first = t;
        for (int k = 0; k < m; k++) { s->lo[r + k] = r; s->hi[r + k] = r + m; s->pos[r + k] = k; }
        for (int k = 0; k < m; k += ENC_ATT_KB, t++) {
            s->tile_r0[t] = r + k;
            s->tile_nk[t] = m - k < ENC_ATT_KB ? m - k : ENC_ATT_KB;
        }
        for (int k = 0; k < m; k += ENC_ATT_QB, b++) {
            s->blk_i0[b] = r + k;
            s->blk_nq[b] = m - k < ENC_ATT_QB ? m - k : ENC_ATT_QB;
            s->blk_t0[b] = t_first;
        }
    }

    /* Step 2: the float buffers. */
    const int threads = tp ? tp->num_threads : 1;
    const size_t nd = (size_t)n * ew->dim;
    const size_t natt = (size_t)threads * enc_att_floats(ew->dim / ew->n_heads);
    const size_t nkt = (size_t)tiles * ENC_ATT_KB * ew->dim;
    /* The GLU's fused up projection writes 2 * ff per row into hu. */
    const size_t nf = (size_t)n * ff * 2;
    const size_t hd2 = (size_t)(ew->dim / ew->n_heads / 2);
    float *p = (float *)tn_thread_buf(&s_enc_buf, (6 * nd + 2 * nf + natt + 2 * nkt + 2 * hd2) *
                                                      sizeof(float));
    if (!p) return TN_ERR_OOM;
    s->x = p; s->t = p + nd; s->q = s->t + nd; s->k = s->q + nd; s->v = s->k + nd; s->ao = s->v + nd;
    s->hu = s->ao + nd; s->hg = s->hu + nf; s->att = s->hg + nf;
    s->kt = s->att + natt;
    s->vt = s->kt + nkt;
    s->freq = s->freq_swa = NULL;
    if (ew->rope) {
        const int hd = ew->dim / ew->n_heads;
        s->freq = s->vt + nkt;
        s->freq_swa = s->freq + hd2;
        rope_precompute_freqs(s->freq, hd, ew->rope_theta);
        rope_precompute_freqs(s->freq_swa, hd, ew->rope_theta_swa > 0.0f ? ew->rope_theta_swa : ew->rope_theta);
    }
    return TN_OK;
}

/* Self-attention of layer L over the n rows of `in` into s->ao (before the
 * output projection), with RoPE from freq (NULL: none). */
static void enc_attention(const EncoderWeights *ew, const EncLayer *L, const float *in, int n,
                          const float *freq, int half_window, EncScratch *s, const EncRun *run) {
    const int dim = ew->dim, hd = dim / ew->n_heads;
    ThreadPool *tp = enc_tp(run);
    const float corr[2] = { 0.0f, 0.0f };
    enc_linear(s->q, in, &L->q, dim, dim, n, run);
    enc_linear(s->k, in, &L->k, dim, dim, n, run);
    enc_linear(s->v, in, &L->v, dim, dim, n, run);
    for (int k = 0; freq && k < n; k++)
        apply_rope_ex(s->q + (size_t)k * dim, s->k + (size_t)k * dim, freq, hd, s->pos[k], ew->n_heads,
                      ew->n_heads, 1.0f, 0.0f, 1.0f, corr,
                      ew->rope_norm ? ROPE_LAYOUT_NORM : ROPE_LAYOUT_NEOX);
    EncAttnArgs aa = { s->q, s->k, s->v, s->kt, s->vt, s->ao, s->att, s->lo, s->hi,
                       s->tile_r0, s->tile_nk, s->blk_i0, s->blk_nq, s->blk_t0, s->n_tiles,
                       s->n_blocks, dim, hd, ew->n_heads, half_window, run };
    threadpool_dispatch_chunked(tp, enc_kt_task, &aa, ew->n_heads * s->n_tiles, 1);
    threadpool_dispatch_chunked(tp, enc_attn_task, &aa, s->n_blocks * ew->n_heads, 1);
}

/* The FFN activation of one layer, rows [start, end): the GLU form writes
 * hg from the fused up projection in hu; the others work on hu in place
 * (with the gate in hg when there is one). */
typedef struct {
    float *hu, *hg;
    int    ff, act, glu, gate;
} EncActArgs;

static void enc_act_task(void *arg, int thread_id, int start, int end) {
    const EncActArgs *a = (const EncActArgs *)arg;
    const int ff = a->ff, act = a->act;
    (void)thread_id;
    for (int k = start; k < end; k++) {
        if (a->glu) {
            /* modern-bert: value half first (ggml_geglu / ggml_swiglu on
             * the fused tensor, not swapped). */
            const float *u = a->hu + (size_t)k * 2 * ff;
            float *o = a->hg + (size_t)k * ff;
            for (int i = 0; i < ff; i++) {
                const float v = u[i], g = u[ff + i];
                o[i] = act == ENC_ACT_SWIGLU ? v / (1.0f + expf(-v)) * g
                     : (act == ENC_ACT_GEGLU ? enc_gelu(v) : enc_gelu_erf(v)) * g;
            }
            continue;
        }
        float *h = a->hu + (size_t)k * ff;
        if (a->gate) {
            float *g = a->hg + (size_t)k * ff;
            tn_silu(g, ff);
            tn_vec_mul(h, h, g, ff);
        } else if (act == ENC_ACT_RELU) {
            for (int i = 0; i < ff; i++) h[i] = h[i] > 0.0f ? h[i] : 0.0f;
        } else {
            /* HF's "gelu" (bert, XLM-R) is the exact erf one. llama.cpp's CPU
             * GELU rounds its input to F16 for a tanh table instead, which moves
             * bge-reranker-v2-m3 scores by up to 2.4e-2 from transformers'. */
            for (int i = 0; i < ff; i++) h[i] = enc_gelu_erf_vec(h[i]);
        }
    }
}

/* The FFN of layer L on the n rows of `in` into s->q (dim wide). The
 * activation runs on the pool by rows; a row is computed alone, so its
 * bits do not depend on the thread count. */
static void enc_ffn(const EncLayer *L, int act, const float *in, int n, int dim, EncScratch *s,
                    const EncRun *run) {
    const int ff = L->ff;
    const int glu = act == ENC_ACT_GEGLU_ERF || act == ENC_ACT_GEGLU ||
                    (act == ENC_ACT_SWIGLU && !L->gate.w);
    EncActArgs aa = { s->hu, s->hg, ff, act, glu, L->gate.w != NULL };
    if (glu) {
        enc_linear(s->hu, in, &L->up, dim, 2 * ff, n, run);
        threadpool_dispatch_chunked(enc_tp(run), enc_act_task, &aa, n, 0);
        enc_linear(s->q, s->hg, &L->down, ff, dim, n, run);
        return;
    }
    enc_linear(s->hu, in, &L->up, dim, ff, n, run);
    if (L->gate.w) enc_linear(s->hg, in, &L->gate, dim, ff, n, run);
    threadpool_dispatch_chunked(enc_tp(run), enc_act_task, &aa, n, 0);
    enc_linear(s->q, s->hu, &L->down, ff, dim, n, run);
}

/* One post-norm bert / nomic-bert layer on s->x. */
static void enc_layer_post(const EncoderWeights *ew, const EncLayer *L, int n, EncScratch *s,
                           const EncRun *run) {
    const int dim = ew->dim;
    enc_attention(ew, L, s->x, n, ew->rope ? s->freq : NULL, 0, s, run);
    enc_linear(s->q, s->ao, &L->o, dim, dim, n, run);
    enc_add_rows(s->x, s->q, n, dim);
    enc_norm_rows(s->x, n, dim, L->attn_norm_w, L->attn_norm_b, ew->eps, enc_tp(run));
    enc_ffn(L, ew->act, s->x, n, dim, s, run);
    enc_add_rows(s->x, s->q, n, dim);
    enc_norm_rows(s->x, n, dim, L->out_norm_w, L->out_norm_b, ew->eps, enc_tp(run));
}

/* One pre-norm layer on s->x: x += attn(norm(x)); x += ffn(norm(x)).
 * ModernBERT's encoder layers (RoPE, windows) and the decision head's
 * blocks (rope 0, full attention, ReLU) both run here. */
static void enc_layer_pre(const EncoderWeights *ew, const EncLayer *L, int act, int rope, int n,
                          EncScratch *s, const EncRun *run) {
    const int dim = ew->dim;
    const size_t nd = (size_t)n * dim;
    float *t = s->t;
    memcpy(t, s->x, nd * sizeof(float));
    if (L->attn_norm_w)
        enc_model_norm(ew, t, n, L->attn_norm_w, L->attn_norm_b, enc_tp(run));
    const float *freq = !rope ? NULL : L->swa ? s->freq_swa : s->freq;
    enc_attention(ew, L, t, n, freq, L->swa ? ew->swa_window / 2 : 0, s, run);
    enc_linear(s->q, s->ao, &L->o, dim, dim, n, run);
    enc_add_rows(s->x, s->q, n, dim);
    memcpy(s->ao, s->x, nd * sizeof(float));
    enc_model_norm(ew, s->ao, n, L->out_norm_w, L->out_norm_b, enc_tp(run));
    enc_ffn(L, act, s->ao, n, dim, s, run);
    enc_add_rows(s->x, s->q, n, dim);
}

/* Layers [l0, l1) of the encoder (head 0) or the decision head (head 1)
 * on run's device, in place on s->x. TN_OK, TN_ERR_INVALID_ARGS when the
 * abort poll stopped it, TN_ERR_UNSUPPORTED when the device failed (then
 * s->x may hold anything: vk_enc_run writes it only from a finished run,
 * but cu_enc_run's last copy can fail part way). */
static TernaryError enc_dev_layers(const EncRun *run, EncScratch *s, int head, int l0, int l1) {
    const EncDevice *d = run->dev;
    DvEncStep st = { s->n, s->x, s->lo, s->hi, s->pos, head, l0, l1, run->aborted, run->abort_arg };
    const int rc = d->ops->enc_run(d->enc, &st);
    return rc == 0 ? TN_OK : rc == 1 ? TN_ERR_INVALID_ARGS : TN_ERR_UNSUPPORTED;
}

/* Whether a request's layers run on the CPU: no device, or the device's
 * run failed (out of device memory, a lost device) and the CPU takes them
 * over, which the module has already logged, from a copy of the rows made
 * before the device run. An abort is not a failure. TN_ERR_OOM in *e when
 * that copy cannot be made. */
static int enc_on_cpu(const EncRun *run, EncScratch *s, int dim, int head, int nl,
                      TernaryError *e) {
    *e = TN_OK;
    if (!run || !run->dev || !run->dev->enc) return 1;
    const size_t bytes = (size_t)s->n * (size_t)dim * sizeof(float);
    float *keep = (float *)malloc(bytes);
    if (!keep) { *e = TN_ERR_OOM; return 0; }
    memcpy(keep, s->x, bytes);
    *e = enc_dev_layers(run, s, head, 0, nl);
    if (*e != TN_ERR_UNSUPPORTED) { free(keep); return 0; }
    fprintf(stderr, "[encoder] %d rows: the device failed, running them on the CPU\n", s->n);
    if (run->dev_failed) (*run->dev_failed)++;
    memcpy(s->x, keep, bytes);
    free(keep);
    *e = TN_OK;
    return 1;
}

/* The widest FFN of the encoder layers and of the decision head. */
static int enc_max_ff(const EncoderWeights *ew) {
    int ff = ew->ff;
    for (int l = 0; ew->decision && l < ew->decision->n_layers; l++)
        if (ew->decision->layers[l].ff > ff) ff = ew->decision->layers[l].ff;
    return ff;
}

/* Embeddings, every encoder layer and the final norm over the sequences
 * one after the other (each attends only to itself): s->x holds their
 * final hidden rows afterwards. TN_ERR_INVALID_ARGS when run's abort poll
 * stops it between layers. */
static TernaryError encoder_hidden(const EncoderWeights *ew, const EncSeq *seqs, int n_seq, EncScratch *s,
                                   const EncRun *run) {
    const int dim = ew->dim;
    if (!seqs || n_seq <= 0) return TN_ERR_INVALID_ARGS;
    for (int q = 0; q < n_seq; q++) {
        if (!seqs[q].tokens || seqs[q].n <= 0 || (!ew->rope && seqs[q].n > ew->n_pos)) return TN_ERR_INVALID_ARGS;
        for (int k = 0; k < seqs[q].n; k++)
            if (seqs[q].tokens[k] < 0 || seqs[q].tokens[k] >= ew->vocab) return TN_ERR_INVALID_ARGS;
    }
    TernaryError e = enc_scratch(s, ew, seqs, n_seq, enc_max_ff(ew), enc_tp(run));
    if (e != TN_OK) return e;
    const int n = s->n;

    /* Step 1: embeddings and the embedding LayerNorm (none on NeoBERT and
     * EuroBERT). */
    for (int q = 0, r = 0; q < n_seq; q++)
        for (int k = 0; k < seqs[q].n; k++, r++) {
            float *xk = s->x + (size_t)r * dim;
            memcpy(xk, ew->tok_embd + (size_t)seqs[q].tokens[k] * dim, (size_t)dim * sizeof(float));
            if (ew->type_row0) tn_vec_add(xk, xk, ew->type_row0, dim);
            if (ew->pos_embd) tn_vec_add(xk, xk, ew->pos_embd + (size_t)k * dim, dim);
            if (!ew->rms) encoder_layernorm(xk, xk, ew->embd_norm_w, ew->embd_norm_b, dim, ew->eps);
        }

    /* Step 2: the layers, then the final norm (ModernBERT, NeoBERT, EuroBERT). */
    const int cpu_layers = enc_on_cpu(run, s, dim, 0, ew->n_layers, &e);
    if (e != TN_OK) return e;
    for (int l = 0; cpu_layers && l < ew->n_layers; l++) {
        if (enc_aborted(run)) return TN_ERR_INVALID_ARGS;
        if (ew->kind == ENC_KIND_MODERN || ew->kind == ENC_KIND_RMS)
            enc_layer_pre(ew, &ew->layers[l], ew->act, 1, n, s, run);
        else enc_layer_post(ew, &ew->layers[l], n, s, run);
    }
    if (enc_aborted(run)) return TN_ERR_INVALID_ARGS;
    if (ew->out_norm_w) enc_model_norm(ew, s->x, n, ew->out_norm_w, NULL, enc_tp(run));
    return TN_OK;
}

/* Mean of the n rows of x (pooling MEAN), or row 0 (CLS) / n-1 (LAST). */
static void enc_pool(float *out, const float *x, int n, int dim, int pooling) {
    if (pooling == ENC_POOL_CLS) {
        memcpy(out, x, (size_t)dim * sizeof(float));
    } else if (pooling == ENC_POOL_LAST) {
        memcpy(out, x + (size_t)(n - 1) * dim, (size_t)dim * sizeof(float));
    } else {
        memset(out, 0, (size_t)dim * sizeof(float));
        for (int k = 0; k < n; k++) tn_vec_add(out, out, x + (size_t)k * dim, dim);
        tn_vec_scale(out, 1.0f / (float)n, dim);
    }
}

TernaryError encoder_embed_seqs(const EncoderWeights *ew, const EncSeq *seqs, int n_seq, int pooling,
                                float *out, const EncRun *run) {
    if (!out) return TN_ERR_INVALID_ARGS;
    EncScratch s;
    TernaryError e = encoder_hidden(ew, seqs, n_seq, &s, run);
    if (e != TN_OK) return e;
    for (int q = 0, r0 = 0; q < n_seq; r0 += seqs[q].n, q++)
        enc_pool(out + (size_t)q * ew->dim, s.x + (size_t)r0 * ew->dim, seqs[q].n, ew->dim, pooling);
    return TN_OK;
}

TernaryError encoder_embed(const EncoderWeights *ew, const int *tokens, int n, int pooling,
                           float *out, const EncRun *run) {
    const EncSeq seq = { tokens, n };
    return encoder_embed_seqs(ew, &seq, 1, pooling, out, run);
}

TernaryError encoder_rank(const EncoderWeights *ew, const EncSeq *seqs, int n_seq, float *out,
                          const EncRun *run) {
    const EncRankHead *r = ew ? ew->rank : NULL;
    if (!r || !r->cls_out.w) return TN_ERR_UNSUPPORTED;
    if (!out) return TN_ERR_INVALID_ARGS;
    EncScratch s;
    TernaryError e = encoder_hidden(ew, seqs, n_seq, &s, run);
    if (e != TN_OK) return e;
    const int dim = ew->dim;
    /* Step 1: pool each sequence into the rows of s.q (as many as sequences). */
    for (int q = 0, r0 = 0; q < n_seq; r0 += seqs[q].n, q++)
        enc_pool(s.q + (size_t)q * dim, s.x + (size_t)r0 * dim, seqs[q].n, dim, r->pooling);
    /* Step 2: cls -> activation -> cls_norm (llama.cpp's order), then cls_out. */
    float *p = s.q;
    if (r->cls.w) {
        enc_linear(s.k, s.q, &r->cls, dim, dim, n_seq, run);
        for (size_t i = 0; i < (size_t)n_seq * dim; i++) {
            const float h = s.k[i];
            s.k[i] = r->act == ENC_RANK_ACT_GELU ? enc_gelu_erf(h)
                   : r->act == ENC_RANK_ACT_SILU ? h / (1.0f + expf(-h)) : tanhf(h);
        }
        if (r->cls_norm_w)
            enc_norm_rows(s.k, n_seq, dim, r->cls_norm_w, r->cls_norm_b, ew->eps, enc_tp(run));
        p = s.k;
    }
    rank_head_out(r, p, n_seq, out, run);
    return TN_OK;
}

void rank_head_out(const EncRankHead *r, const float *x, int n, float *out, const EncRun *run) {
    enc_linear(out, x, &r->cls_out, r->dim, r->n_out, n, run);
    if (!r->softmax) return;
    /* Step 2: each row's softmax (ggml_soft_max: subtract the max first). */
    for (int k = 0; k < n; k++) {
        float *o = out + (size_t)k * r->n_out, mx = o[0], sum = 0.0f;
        for (int i = 1; i < r->n_out; i++) mx = o[i] > mx ? o[i] : mx;
        for (int i = 0; i < r->n_out; i++) { o[i] = expf(o[i] - mx); sum += o[i]; }
        for (int i = 0; i < r->n_out; i++) o[i] /= sum;
    }
}

void rank_head_free(EncRankHead *r) {
    if (!r) return;
    free((char *)r->tmpl);
    free(r);
}

TernaryError encoder_decide(const EncoderWeights *ew, const EncDecideSeq *seqs, int n_seq,
                            const EncRun *run) {
    const EncDecisionHead *d = ew ? ew->decision : NULL;
    if (!d) return TN_ERR_UNSUPPORTED;
    if (!seqs || n_seq <= 0 || n_seq > ENC_MAX_SEQS) return TN_ERR_INVALID_ARGS;
    EncSeq ss[ENC_MAX_SEQS];
    for (int q = 0; q < n_seq; q++) {
        const EncDecideSeq *t = &seqs[q];
        if (t->qtype < 0 || t->qtype >= ENC_DECISION_TYPES || !t->rows || t->n_rows <= 0 || !t->out)
            return TN_ERR_INVALID_ARGS;
        for (int i = 0; i < t->n_rows; i++) if (t->rows[i] < 0 || t->rows[i] >= t->seq.n) return TN_ERR_INVALID_ARGS;
        ss[q] = t->seq;
    }
    EncScratch s;
    TernaryError e = encoder_hidden(ew, ss, n_seq, &s, run);
    if (e != TN_OK) return e;
    const int dim = ew->dim;
    /* Step 1: each sequence's question type row, then the head's blocks
     * (no RoPE, full attention within each sequence, ReLU). */
    for (int q = 0, r0 = 0; q < n_seq; r0 += ss[q].n, q++)
        for (int k = 0; k < ss[q].n; k++)
            tn_vec_add(s.x + (size_t)(r0 + k) * dim, s.x + (size_t)(r0 + k) * dim,
                       d->type_rows + (size_t)seqs[q].qtype * dim, dim);
    const int cpu_head = enc_on_cpu(run, &s, dim, 1, d->n_layers, &e);
    if (e != TN_OK) return e;
    for (int l = 0; cpu_head && l < d->n_layers; l++) {
        enc_layer_pre(ew, &d->layers[l], ENC_ACT_RELU, 0, s.n, &s, run);
        if (enc_aborted(run)) return TN_ERR_INVALID_ARGS;
    }
    /* Step 2: the scorer at the rows read. llama.cpp scores every row with
     * each type's head and the server reads column qtype at the markers;
     * the scorer is per row, so only those rows are computed here, all
     * sequences' rows in one batch. */
    int m = 0;
    for (int q = 0, r0 = 0; q < n_seq; r0 += ss[q].n, q++)
        for (int i = 0; i < seqs[q].n_rows; i++, m++)
            memcpy(s.t + (size_t)m * dim, s.x + (size_t)(r0 + seqs[q].rows[i]) * dim, (size_t)dim * sizeof(float));
    enc_norm_rows(s.t, m, dim, d->cls_norm_w, d->cls_norm_b, ew->eps, enc_tp(run));
    enc_linear(s.q, s.t, &d->cls, dim, dim, m, run);
    for (size_t i = 0; i < (size_t)m * dim; i++) s.q[i] = enc_gelu_erf(s.q[i]);
    enc_linear(s.k, s.q, &d->cls_out, dim, 1, m, run);
    for (int q = 0, k = 0; q < n_seq; q++)
        for (int i = 0; i < seqs[q].n_rows; i++, k++) seqs[q].out[i] = s.k[k];
    return TN_OK;
}

void encoder_weights_free(EncoderWeights *ew) {
    if (!ew) return;
    if (ew->decision) {
        free(ew->decision->layers);
        free((char *)ew->decision->tmpl);
    }
    free(ew->decision);
    rank_head_free(ew->rank);
    free(ew->layers);
    free(ew);
}
