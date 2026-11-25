/*
 * matmul_trellis.c: trellis GEMV (math/matmul_trellis.h).
 *
 * A row's 8-column chunk starting at column j (j % 8 == 0) holds its
 * states in the stream bits [(P - 8 - j) k, (P - 1 - j) k + 12): at most
 * 7k + 12 = 40 bits from a low end that is a multiple of 8k bits, so a
 * whole byte.  One unaligned 64-bit load at byte (P - 8 - j) k / 8 covers
 * the chunk (window_at); column j + i's state is that load shifted right
 * by (7 - i) k, masked to 12 bits.  Bits past the row's last word read 0:
 * the first chunks (columns below 64 / k - 8), whose load would run past
 * the row, take the bounded read (window) instead.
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

#if TN_HAS_AVX2 || TN_HAS_NEON
/* The 64 stream bits from byte `byte` of the row, unaligned: window's bits
 * where the row has 8 bytes left (little-endian, as every target). */
static inline uint64_t window_at(const uint32_t *row, unsigned byte) {
    uint64_t v;
    memcpy(&v, (const unsigned char *)row + byte, sizeof(v));
    return v;
}

/* The first chunk column from which window_at stays inside the row. */
static inline int first_fast(int P, int k, int full) {
    const unsigned row_bytes = (unsigned)P / 8u * (unsigned)k;
    int j = 0;
    while (j < full && (unsigned)(P - TR_CHUNK - j) * (unsigned)k / 8u + 8u > row_bytes) j += TR_CHUNK;
    return j;
}
#endif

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
/* Lane i's state is (v >> (7 - i) k) & 4095.  Lanes 0-3 read the low 32
 * bits of v >> 4k shifted by (3 - i) k, lanes 4-7 the low 32 bits of v by
 * (7 - i) k: each window is at most 3k + 12 = 24 bits, so one 32-bit
 * variable shift does all eight. */
typedef struct { __m256i sh, idx, mask; int k4; } Shifts;

static inline Shifts shifts_for(int k) {
    Shifts s;
    s.sh = _mm256_setr_epi32(3 * k, 2 * k, k, 0, 3 * k, 2 * k, k, 0);
    s.idx = _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1);
    s.mask = _mm256_set1_epi32(TR_STATES - 1);
    s.k4 = 4 * k;
    return s;
}

/* The eight 12-bit states of the window v, lane i = column j + i. */
static inline __m256i states8(uint64_t v, const Shifts *sh) {
    const uint64_t u = (v << 32) | (uint32_t)(v >> sh->k4);
    const __m256i b = _mm256_permutevar8x32_epi32(_mm256_castsi128_si256(_mm_cvtsi64_si128((long long)u)),
                                                  sh->idx);
    return _mm256_and_si256(_mm256_srlv_epi32(b, sh->sh), sh->mask);
}

static inline void store_lanes(float lanes[8], __m256 acc) { _mm256_storeu_ps(lanes, acc); }

static float row_avx2(const uint32_t *row, int n, int k, const float *table, const float *x,
                      float scale) {
    const int P = tr_padded(n), full = n / TR_CHUNK * TR_CHUNK, j0 = first_fast(P, k, full);
    const unsigned words = (unsigned)tr_row_words(n, k);
    const Shifts sh = shifts_for(k);
    __m256 acc = _mm256_setzero_ps();
    int j = 0;
    for (; j < j0; j += TR_CHUNK) {
        const uint64_t v = window(row, words, (unsigned)(P - TR_CHUNK - j) * (unsigned)k);
        const __m256 w = _mm256_i32gather_ps(table, states8(v, &sh), 4);
        acc = _mm256_add_ps(acc, _mm256_mul_ps(w, _mm256_loadu_ps(x + j)));
    }
    unsigned byte = (unsigned)(P - TR_CHUNK - j) * (unsigned)k / 8u;
    for (; j < full; j += TR_CHUNK, byte -= (unsigned)k) {
        const __m256 w = _mm256_i32gather_ps(table, states8(window_at(row, byte), &sh), 4);
        acc = _mm256_add_ps(acc, _mm256_mul_ps(w, _mm256_loadu_ps(x + j)));
    }
    float lanes[8], wt[TR_CHUNK];
    store_lanes(lanes, acc);
    for (j = full; j < n; j++) wt[j - full] = table[tr_state(row, P, k, j)];
    return finish(lanes, wt, x + full, n - full, scale);
}

/* Two rows of one group at once (the one-token path): the two gathers
 * overlap and share each x load.  Each row's lanes take the products in
 * row_avx2's order, so a row gets the bits it gets alone. */
static void row2_avx2(const uint32_t *r0, const uint32_t *r1, int n, int k, const float *table,
                      const float *x, float s0, float s1, float *y0, float *y1) {
    const int P = tr_padded(n), full = n / TR_CHUNK * TR_CHUNK, j0 = first_fast(P, k, full);
    const unsigned words = (unsigned)tr_row_words(n, k);
    const Shifts sh = shifts_for(k);
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    int j = 0;
    for (; j < j0; j += TR_CHUNK) {
        const unsigned bit = (unsigned)(P - TR_CHUNK - j) * (unsigned)k;
        const __m256 xv = _mm256_loadu_ps(x + j);
        const __m256 w0 = _mm256_i32gather_ps(table, states8(window(r0, words, bit), &sh), 4);
        const __m256 w1 = _mm256_i32gather_ps(table, states8(window(r1, words, bit), &sh), 4);
        a0 = _mm256_add_ps(a0, _mm256_mul_ps(w0, xv));
        a1 = _mm256_add_ps(a1, _mm256_mul_ps(w1, xv));
    }
    unsigned byte = (unsigned)(P - TR_CHUNK - j) * (unsigned)k / 8u;
    for (; j < full; j += TR_CHUNK, byte -= (unsigned)k) {
        const __m256 xv = _mm256_loadu_ps(x + j);
        const __m256 w0 = _mm256_i32gather_ps(table, states8(window_at(r0, byte), &sh), 4);
        const __m256 w1 = _mm256_i32gather_ps(table, states8(window_at(r1, byte), &sh), 4);
        a0 = _mm256_add_ps(a0, _mm256_mul_ps(w0, xv));
        a1 = _mm256_add_ps(a1, _mm256_mul_ps(w1, xv));
    }
    float l0[8], l1[8], t0[TR_CHUNK], t1[TR_CHUNK];
    store_lanes(l0, a0);
    store_lanes(l1, a1);
    for (j = full; j < n; j++) {
        t0[j - full] = table[tr_state(r0, P, k, j)];
        t1[j - full] = table[tr_state(r1, P, k, j)];
    }
    *y0 = finish(l0, t0, x + full, n - full, s0);
    *y1 = finish(l1, t1, x + full, n - full, s1);
}

/* One row's values, decoded (the batched path): w[j] = table[state_j]. */
static void decode_avx2(const uint32_t *row, int n, int k, const float *table, float *w) {
    const int P = tr_padded(n), full = n / TR_CHUNK * TR_CHUNK, j0 = first_fast(P, k, full);
    const unsigned words = (unsigned)tr_row_words(n, k);
    const Shifts sh = shifts_for(k);
    int j = 0;
    for (; j < j0; j += TR_CHUNK) {
        const uint64_t v = window(row, words, (unsigned)(P - TR_CHUNK - j) * (unsigned)k);
        _mm256_storeu_ps(w + j, _mm256_i32gather_ps(table, states8(v, &sh), 4));
    }
    unsigned byte = (unsigned)(P - TR_CHUNK - j) * (unsigned)k / 8u;
    for (; j < full; j += TR_CHUNK, byte -= (unsigned)k)
        _mm256_storeu_ps(w + j, _mm256_i32gather_ps(table, states8(window_at(row, byte), &sh), 4));
    for (j = full; j < n; j++) w[j] = table[tr_state(row, P, k, j)];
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
    const int P = tr_padded(n), full = n / TR_CHUNK * TR_CHUNK, j0 = first_fast(P, k, full);
    const unsigned words = (unsigned)tr_row_words(n, k), mask = TR_STATES - 1u;
    float32x4_t a = vdupq_n_f32(0.0f), b = vdupq_n_f32(0.0f);
    for (int j = 0; j < full; j += TR_CHUNK) {
        const unsigned bit = (unsigned)(P - TR_CHUNK - j) * (unsigned)k;
        const uint64_t v = j < j0 ? window(row, words, bit) : window_at(row, bit / 8u);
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
    const int P = tr_padded(n), full = n / TR_CHUNK * TR_CHUNK, j0 = first_fast(P, k, full);
    const unsigned words = (unsigned)tr_row_words(n, k), mask = TR_STATES - 1u;
    for (int j = 0; j < full; j += TR_CHUNK) {
        const unsigned bit = (unsigned)(P - TR_CHUNK - j) * (unsigned)k;
        const uint64_t v = j < j0 ? window(row, words, bit) : window_at(row, bit / 8u);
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
#if TN_HAS_AVX2
        if (a->n_tokens == 1 && !a->scalar && it + 1 < end && r + 1 < gr->rows) {
            const int orow1 = gr->row_map ? gr->row_map[r + 1] : r + 1;
            row2_avx2(row, row + tr_row_words(n, gr->k), n, gr->k, gr->table, a->xr, s,
                      gr->scales[r + 1], &a->out[orow], &a->out[orow1]);
            it++;
            continue;
        }
#endif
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
