/*
 * matmul_trellis.c: trellis GEMV (math/matmul_trellis.h).
 *
 * A row's 8-column chunk starting at column j (j % 8 == 0) holds its
 * states in the stream bits [(P - 8 - j) k, (P - 1 - j) k + 12).  The low
 * end is a multiple of 8k bits, so it sits at offset 0, 8, 16 or 24 of its
 * 32-bit word, and the window is at most 7k + 12 + 24 = 64 bits (k = 3,
 * offset 24): one 64-bit read covers it.  Column j + i's state is that
 * read shifted right by offset + (7 - i) k, masked to 12 bits.  Bits past
 * the row's last word read 0 (the chunk at column 0 reaches past it).
 *
 * Every path accumulates, per row, one 8-lane sum over chunks (lane i
 * takes column j + i, multiply then add, no FMA, so the scalar reference
 * gets the same floats), then folds the lanes as (0+4, 1+5, 2+6, 3+7),
 * then (0+2, 1+3), then 0+1, adds the columns past the last whole chunk in
 * order, and multiplies by the row scale.  So the AVX2, NEON and scalar
 * kernels and the batched path give bit-identical results.
 */
#include "math/matmul_trellis.h"
#include "quant/rht.h"
#include "core/platform.h"
#include "memory/thread_buf.h"

#include <stdlib.h>
#include <string.h>

#if TN_HAS_AVX2
#  include <immintrin.h>
#endif
#if TN_HAS_NEON
#  include <arm_neon.h>
#endif

#define TR_CHUNK 8

/* The 64 stream bits from the word holding bit `bit` (zeros past the row). */
static inline uint64_t window(const uint32_t *row, unsigned words, unsigned bit) {
    const unsigned w = bit >> 5;
    uint64_t v = row[w];
    if (w + 1 < words) v |= (uint64_t)row[w + 1] << 32;
    return v >> (bit & 31u);
}

/* The lane fold and the tail, shared by every kernel. */
static inline float finish(const float lanes[8], const float *wv_tail, const float *x_tail,
                           int tail, float scale) {
    float a0 = lanes[0] + lanes[4], a1 = lanes[1] + lanes[5];
    float a2 = lanes[2] + lanes[6], a3 = lanes[3] + lanes[7];
    a0 = a0 + a2;
    a1 = a1 + a3;
    float s = a0 + a1;
    for (int i = 0; i < tail; i++) {
        const float p = wv_tail[i] * x_tail[i];
        s = s + p;
    }
    return s * scale;
}

/* The scalar row kernel: lanes in an array. */
static float row_scalar(const uint32_t *row, int n, int k, const float *table, const float *x,
                        float scale) {
    const int P = tr_padded(n), full = n / TR_CHUNK * TR_CHUNK;
    const unsigned words = (unsigned)tr_row_words(n, k), mask = TR_STATES - 1u;
    float lanes[8] = { 0 };
    for (int j = 0; j < full; j += TR_CHUNK) {
        const uint64_t v = window(row, words, (unsigned)(P - TR_CHUNK - j) * (unsigned)k);
        for (int i = 0; i < TR_CHUNK; i++) {
            const float p = table[(v >> ((7 - i) * k)) & mask] * x[j + i];
            lanes[i] = lanes[i] + p;
        }
    }
    float wt[TR_CHUNK];
    for (int j = full; j < n; j++) wt[j - full] = table[tr_state(row, P, k, j)];
    return finish(lanes, wt, x + full, n - full, scale);
}

#if TN_HAS_AVX2
/* Lane i's shift (7 - i) k, as two vectors of four 64-bit shifts. */
typedef struct { __m256i lo, hi; } Shifts;

static inline Shifts shifts_for(int k) {
    Shifts s;
    s.lo = _mm256_setr_epi64x(7 * k, 6 * k, 5 * k, 4 * k);
    s.hi = _mm256_setr_epi64x(3 * k, 2 * k, 1 * k, 0);
    return s;
}

/* The eight 12-bit states of the window v, lane i = column j + i. */
static inline __m256i states8(uint64_t v, Shifts sh) {
    const __m256i b = _mm256_set1_epi64x((long long)v);
    const __m256i lo = _mm256_srlv_epi64(b, sh.lo), hi = _mm256_srlv_epi64(b, sh.hi);
    /* The low halves: per 128-bit lane (i0, i1, i4, i5 | i2, i3, i6, i7). */
    const __m256i ev = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(lo),
                                                             _mm256_castsi256_ps(hi),
                                                             _MM_SHUFFLE(2, 0, 2, 0)));
    const __m256i order = _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7);
    return _mm256_and_si256(_mm256_permutevar8x32_epi32(ev, order),
                            _mm256_set1_epi32(TR_STATES - 1));
}

static inline void store_lanes(float lanes[8], __m256 acc) { _mm256_storeu_ps(lanes, acc); }

static float row_avx2(const uint32_t *row, int n, int k, const float *table, const float *x,
                      float scale) {
    const int P = tr_padded(n), full = n / TR_CHUNK * TR_CHUNK;
    const unsigned words = (unsigned)tr_row_words(n, k);
    const Shifts sh = shifts_for(k);
    __m256 acc = _mm256_setzero_ps();
    for (int j = 0; j < full; j += TR_CHUNK) {
        const uint64_t v = window(row, words, (unsigned)(P - TR_CHUNK - j) * (unsigned)k);
        const __m256 w = _mm256_i32gather_ps(table, states8(v, sh), 4);
        acc = _mm256_add_ps(acc, _mm256_mul_ps(w, _mm256_loadu_ps(x + j)));
    }
    float lanes[8], wt[TR_CHUNK];
    store_lanes(lanes, acc);
    for (int j = full; j < n; j++) wt[j - full] = table[tr_state(row, P, k, j)];
    return finish(lanes, wt, x + full, n - full, scale);
}

/* One row's values, decoded (the batched path): w[j] = table[state_j]. */
static void decode_avx2(const uint32_t *row, int n, int k, const float *table, float *w) {
    const int P = tr_padded(n), full = n / TR_CHUNK * TR_CHUNK;
    const unsigned words = (unsigned)tr_row_words(n, k);
    const Shifts sh = shifts_for(k);
    for (int j = 0; j < full; j += TR_CHUNK) {
        const uint64_t v = window(row, words, (unsigned)(P - TR_CHUNK - j) * (unsigned)k);
        _mm256_storeu_ps(w + j, _mm256_i32gather_ps(table, states8(v, sh), 4));
    }
    for (int j = full; j < n; j++) w[j] = table[tr_state(row, P, k, j)];
}

static float dot_decoded(const float *w, const float *x, int n, float scale) {
    const int full = n / TR_CHUNK * TR_CHUNK;
    __m256 acc = _mm256_setzero_ps();
    for (int j = 0; j < full; j += TR_CHUNK)
        acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(w + j), _mm256_loadu_ps(x + j)));
    float lanes[8];
    store_lanes(lanes, acc);
    return finish(lanes, w + full, x + full, n - full, scale);
}
#elif TN_HAS_NEON
static float row_neon(const uint32_t *row, int n, int k, const float *table, const float *x,
                      float scale) {
    const int P = tr_padded(n), full = n / TR_CHUNK * TR_CHUNK;
    const unsigned words = (unsigned)tr_row_words(n, k), mask = TR_STATES - 1u;
    float32x4_t a = vdupq_n_f32(0.0f), b = vdupq_n_f32(0.0f);
    for (int j = 0; j < full; j += TR_CHUNK) {
        const uint64_t v = window(row, words, (unsigned)(P - TR_CHUNK - j) * (unsigned)k);
        float32x4_t w0 = vdupq_n_f32(0.0f), w1 = vdupq_n_f32(0.0f);
        w0 = vld1q_lane_f32(table + ((v >> (7 * k)) & mask), w0, 0);
        w0 = vld1q_lane_f32(table + ((v >> (6 * k)) & mask), w0, 1);
        w0 = vld1q_lane_f32(table + ((v >> (5 * k)) & mask), w0, 2);
        w0 = vld1q_lane_f32(table + ((v >> (4 * k)) & mask), w0, 3);
        w1 = vld1q_lane_f32(table + ((v >> (3 * k)) & mask), w1, 0);
        w1 = vld1q_lane_f32(table + ((v >> (2 * k)) & mask), w1, 1);
        w1 = vld1q_lane_f32(table + ((v >> k) & mask), w1, 2);
        w1 = vld1q_lane_f32(table + (v & mask), w1, 3);
        a = vaddq_f32(a, vmulq_f32(w0, vld1q_f32(x + j)));
        b = vaddq_f32(b, vmulq_f32(w1, vld1q_f32(x + j + 4)));
    }
    float lanes[8], wt[TR_CHUNK];
    vst1q_f32(lanes, a);
    vst1q_f32(lanes + 4, b);
    for (int j = full; j < n; j++) wt[j - full] = table[tr_state(row, P, k, j)];
    return finish(lanes, wt, x + full, n - full, scale);
}

static void decode_neon(const uint32_t *row, int n, int k, const float *table, float *w) {
    const int P = tr_padded(n), full = n / TR_CHUNK * TR_CHUNK;
    const unsigned words = (unsigned)tr_row_words(n, k), mask = TR_STATES - 1u;
    for (int j = 0; j < full; j += TR_CHUNK) {
        const uint64_t v = window(row, words, (unsigned)(P - TR_CHUNK - j) * (unsigned)k);
        for (int i = 0; i < TR_CHUNK; i++) w[j + i] = table[(v >> ((7 - i) * k)) & mask];
    }
    for (int j = full; j < n; j++) w[j] = table[tr_state(row, P, k, j)];
}

static float dot_decoded(const float *w, const float *x, int n, float scale) {
    const int full = n / TR_CHUNK * TR_CHUNK;
    float32x4_t a = vdupq_n_f32(0.0f), b = vdupq_n_f32(0.0f);
    for (int j = 0; j < full; j += TR_CHUNK) {
        a = vaddq_f32(a, vmulq_f32(vld1q_f32(w + j), vld1q_f32(x + j)));
        b = vaddq_f32(b, vmulq_f32(vld1q_f32(w + j + 4), vld1q_f32(x + j + 4)));
    }
    float lanes[8];
    vst1q_f32(lanes, a);
    vst1q_f32(lanes + 4, b);
    return finish(lanes, w + full, x + full, n - full, scale);
}
#else
static void decode_scalar(const uint32_t *row, int n, int k, const float *table, float *w) {
    const int P = tr_padded(n);
    for (int j = 0; j < n; j++) w[j] = table[tr_state(row, P, k, j)];
}

static float dot_decoded(const float *w, const float *x, int n, float scale) {
    const int full = n / TR_CHUNK * TR_CHUNK;
    float lanes[8] = { 0 };
    for (int j = 0; j < full; j += TR_CHUNK)
        for (int i = 0; i < TR_CHUNK; i++) {
            const float p = w[j + i] * x[j + i];
            lanes[i] = lanes[i] + p;
        }
    return finish(lanes, w + full, x + full, n - full, scale);
}
#endif

typedef struct {
    float *out;
    const float *xr;          /* rotated tokens [n_tokens][n] */
    const TrMatrix *m;
    int n_tokens, scalar;
    float *wbuf;              /* per thread: n floats (n_tokens > 1) */
} TrArgs;

/* Items are the rows of every group, group after group. */
static void tr_task(void *arg, int thread_id, int start, int end) {
    const TrArgs *a = arg;
    const TrMatrix *m = a->m;
    const int n = m->n;
    int g = 0, base = 0;
    for (int it = start; it < end; it++) {
        while (it >= base + m->g[g].rows) base += m->g[g++].rows;
        const TrGroup *gr = &m->g[g];
        const int r = it - base, orow = gr->row_map ? gr->row_map[r] : r;
        const uint32_t *row = gr->codes + (size_t)r * tr_row_words(n, gr->k);
        const float s = gr->scales[r];
        if (a->n_tokens == 1) {
            float y;
            if (a->scalar) y = row_scalar(row, n, gr->k, gr->table, a->xr, s);
            else
#if TN_HAS_AVX2
                y = row_avx2(row, n, gr->k, gr->table, a->xr, s);
#elif TN_HAS_NEON
                y = row_neon(row, n, gr->k, gr->table, a->xr, s);
#else
                y = row_scalar(row, n, gr->k, gr->table, a->xr, s);
#endif
            a->out[orow] = y;
            continue;
        }
        float *w = a->wbuf + (size_t)thread_id * (size_t)n;
#if TN_HAS_AVX2
        decode_avx2(row, n, gr->k, gr->table, w);
#elif TN_HAS_NEON
        decode_neon(row, n, gr->k, gr->table, w);
#else
        decode_scalar(row, n, gr->k, gr->table, w);
#endif
        for (int t = 0; t < a->n_tokens; t++)
            a->out[(size_t)t * m->d + orow] = dot_decoded(w, a->xr + (size_t)t * n, n, s);
    }
}

/* The rotated tokens and the decode rows, one buffer per dispatching thread. */
static TN_THREAD_LOCAL TnThreadBuf s_tr_buf;

static int matmul_impl(float *out, const float *x, const TrMatrix *m, int n_tokens,
                       ThreadPool *tp, int scalar) {
    if (!out || !x || !m || m->n <= 0 || m->d <= 0 || n_tokens <= 0 || m->n_groups < 1)
        return -1;
    const TrRhtPlan *plan = tr_rht_plan_get(m->n);
    if (!plan) return -1;
    const int threads = tp ? tp->num_threads : 1;
    const size_t n = (size_t)m->n;
    const size_t floats = n * (size_t)n_tokens + (size_t)plan->p +
                          (n_tokens > 1 ? n * (size_t)threads : 0);
    float *buf = tn_thread_buf(&s_tr_buf, floats * sizeof(float));
    if (!buf) return -1;
    float *xr = buf, *tmp = buf + n * (size_t)n_tokens;
    memcpy(xr, x, sizeof(float) * n * (size_t)n_tokens);
    for (int t = 0; t < n_tokens; t++) tr_rht(plan, xr + n * (size_t)t, m->sign_bits, tmp);
    int rows = 0;
    for (int g = 0; g < m->n_groups; g++) rows += m->g[g].rows;
    TrArgs a = { out, xr, m, n_tokens, scalar, tmp + plan->p };
    if (tp) threadpool_dispatch(tp, tr_task, &a, rows);
    else    tr_task(&a, 0, 0, rows);
    return 0;
}

int tr_matmul(float *out, const float *x, const TrMatrix *m, int n_tokens, ThreadPool *tp) {
    return matmul_impl(out, x, m, n_tokens, tp, 0);
}

int tr_matmul_scalar(float *out, const float *x, const TrMatrix *m, int n_tokens,
                     ThreadPool *tp) {
    return matmul_impl(out, x, m, n_tokens, tp, 1);
}
