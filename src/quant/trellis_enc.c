/*
 * quant/trellis_enc.c: the row trellis encoder (quant/trellis.h).  Port of
 * LookAtMyQuant's opgraph/codes.py viterbi (with `start`, the row code's
 * fixed start) and of quantize.py's trellis word without a Hessian
 * (codes.ldlq_words with H = None, input-only rotation): rotate the row,
 * divide by its RMS, take the nearest path.  MIT, Copyright (c) 2026 Shin
 * Megami Boson; see NOTICE.
 *
 * The search.  cost[s] is the least squared error of a path ending in
 * state s after column t.  State s' = ((s << k) | b) & 4095 has the 2^k
 * predecessors r + h * 2^(12-k), h < 2^k, r = s' >> k, and all 2^k states
 * with the same r share them: so one minimum over h per r (best[r],
 * back[t][r] = h) serves 2^k states, and
 *     cost'[s'] = best[s' >> k] + (x_t - table[s'])^2.
 * Every operation is the float32 one torch performs, in its order, so the
 * cost matches opgraph.codes.viterbi's.  The SIMD kernels run the same
 * operations over 8 (AVX2) or 4 (NEON) states.  NB: no FMA: the products
 * and sums are separate statements so no compiler contracts them.
 */
#include "quant/trellis.h"
#include "quant/rht.h"
#include "core/platform.h"
#include "memory/aligned_alloc.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#if TN_HAS_AVX2
#  include <immintrin.h>
#endif
#if TN_HAS_NEON
#  include <arm_neon.h>
#endif

/* scratch: cost, next cost, best (+ 16 floats of slack for the SIMD
 * expansion's over-read), then the back-pointers, n * 2^(12-k) bytes. */
size_t tr_viterbi_scratch_bytes(int n, int k) {
    const size_t R = (size_t)1 << (TR_STATE_BITS - k);
    return sizeof(float) * (2 * (size_t)TR_STATES + R + 16) + (size_t)n * R;
}

/* The first column after state `start`: only ((start << k) | b) & 4095 are
 * reachable (viterbi's `start`; 0 for a row's first column). */
static void first_cost(float *cost, float x0, const float *table, int k, unsigned start) {
    for (int s = 0; s < TR_STATES; s++) cost[s] = INFINITY;
    for (unsigned b = 0; b < (1u << k); b++) {
        const unsigned s = ((start << k) | b) & (TR_STATES - 1u);
        const float d = x0 - table[s];
        cost[s] = d * d;
    }
}

/* The final argmin and the walk back through the back-pointers. */
static float backtrack(const float *cost, const uint8_t *back, int n, int k, uint16_t *states) {
    const int R = 1 << (TR_STATE_BITS - k);
    int s = 0;
    for (int i = 1; i < TR_STATES; i++)
        if (cost[i] < cost[s]) s = i;
    const float c = cost[s];
    states[n - 1] = (uint16_t)s;
    for (int t = n - 1; t > 0; t--) {
        const int r = s >> k;
        s = r + back[(size_t)t * R + r] * R;
        states[t - 1] = (uint16_t)s;
    }
    return c;
}

float tr_viterbi_row_scalar(const float *x, int n, int k, const float *table, unsigned start,
                            uint16_t *states, void *scratch) {
    const int nb = 1 << k, R = 1 << (TR_STATE_BITS - k);
    float *cost = scratch, *next = cost + TR_STATES, *best = next + TR_STATES;
    uint8_t *back = (uint8_t *)(best + R + 16);
    first_cost(cost, x[0], table, k, start);
    for (int t = 1; t < n; t++) {
        uint8_t *bt = back + (size_t)t * R;
        for (int r = 0; r < R; r++) {
            float m = cost[r];
            int a = 0;
            for (int h = 1; h < nb; h++)
                if (cost[h * R + r] < m) { m = cost[h * R + r]; a = h; }
            best[r] = m;
            bt[r] = (uint8_t)a;
        }
        const float xt = x[t];
        for (int s = 0; s < TR_STATES; s++) {
            const float d = xt - table[s];
            const float sq = d * d;
            next[s] = best[s >> k] + sq;
        }
        float *tmp = cost; cost = next; next = tmp;
    }
    return backtrack(cost, back, n, k, states);
}

#if TN_HAS_AVX2
static float viterbi_avx2(const float *x, int n, int k, const float *table, unsigned start,
                          uint16_t *states, void *scratch) {
    const int nb = 1 << k, R = 1 << (TR_STATE_BITS - k);
    float *cost = scratch, *next = cost + TR_STATES, *best = next + TR_STATES;
    uint8_t *back = (uint8_t *)(best + R + 16);
    /* Lane j of the 8 states at o reads best[o / nb + j / nb]. */
    int lane[8];
    for (int j = 0; j < 8; j++) lane[j] = nb >= 8 ? 0 : j / nb;
    const __m256i expand = _mm256_loadu_si256((const __m256i *)lane);
    first_cost(cost, x[0], table, k, start);
    for (int t = 1; t < n; t++) {
        uint8_t *bt = back + (size_t)t * R;
        for (int r = 0; r < R; r += 8) {
            __m256 m = _mm256_loadu_ps(cost + r);
            __m256i a = _mm256_setzero_si256();
            for (int h = 1; h < nb; h++) {
                const __m256 c = _mm256_loadu_ps(cost + h * R + r);
                const __m256 lt = _mm256_cmp_ps(c, m, _CMP_LT_OQ);
                m = _mm256_blendv_ps(m, c, lt);
                a = _mm256_blendv_epi8(a, _mm256_set1_epi32(h), _mm256_castps_si256(lt));
            }
            _mm256_storeu_ps(best + r, m);
            const __m128i a16 = _mm_packs_epi32(_mm256_castsi256_si128(a),
                                                _mm256_extracti128_si256(a, 1));
            _mm_storel_epi64((__m128i *)(bt + r), _mm_packus_epi16(a16, a16));
        }
        const __m256 xt = _mm256_set1_ps(x[t]);
        for (int o = 0; o < TR_STATES; o += 8) {
            const __m256 b = _mm256_permutevar8x32_ps(_mm256_loadu_ps(best + o / nb), expand);
            const __m256 d = _mm256_sub_ps(xt, _mm256_loadu_ps(table + o));
            _mm256_storeu_ps(next + o, _mm256_add_ps(b, _mm256_mul_ps(d, d)));
        }
        float *tmp = cost; cost = next; next = tmp;
    }
    return backtrack(cost, back, n, k, states);
}
#endif

#if TN_HAS_NEON
static float viterbi_neon(const float *x, int n, int k, const float *table, unsigned start,
                          uint16_t *states, void *scratch) {
    const int nb = 1 << k, R = 1 << (TR_STATE_BITS - k);
    float *cost = scratch, *next = cost + TR_STATES, *best = next + TR_STATES;
    uint8_t *back = (uint8_t *)(best + R + 16);
    first_cost(cost, x[0], table, k, start);
    for (int t = 1; t < n; t++) {
        uint8_t *bt = back + (size_t)t * R;
        for (int r = 0; r < R; r += 4) {
            float32x4_t m = vld1q_f32(cost + r);
            uint32x4_t a = vdupq_n_u32(0);
            for (int h = 1; h < nb; h++) {
                const float32x4_t c = vld1q_f32(cost + h * R + r);
                const uint32x4_t lt = vcltq_f32(c, m);
                m = vbslq_f32(lt, c, m);
                a = vbslq_u32(lt, vdupq_n_u32((uint32_t)h), a);
            }
            vst1q_f32(best + r, m);
            const uint16x4_t a16 = vmovn_u32(a);
            const uint8x8_t a8 = vmovn_u16(vcombine_u16(a16, a16));
            vst1_lane_u32((uint32_t *)(bt + r), vreinterpret_u32_u8(a8), 0);
        }
        const float32x4_t xt = vdupq_n_f32(x[t]);
        for (int o = 0; o < TR_STATES; o += 4) {
            float32x4_t b;
            if (nb == 2) {
                const float32x4_t v = vld1q_f32(best + o / 2);
                b = vzip1q_f32(v, v);
            } else {
                b = vdupq_n_f32(best[o / nb]);
            }
            const float32x4_t d = vsubq_f32(xt, vld1q_f32(table + o));
            vst1q_f32(next + o, vaddq_f32(b, vmulq_f32(d, d)));
        }
        float *tmp = cost; cost = next; next = tmp;
    }
    return backtrack(cost, back, n, k, states);
}
#endif

float tr_viterbi_row(const float *x, int n, int k, const float *table, unsigned start,
                     uint16_t *states, void *scratch) {
#if TN_HAS_AVX2
    return viterbi_avx2(x, n, k, table, start, states, scratch);
#elif TN_HAS_NEON
    return viterbi_neon(x, n, k, table, start, states, scratch);
#else
    return tr_viterbi_row_scalar(x, n, k, table, start, states, scratch);
#endif
}

/* ── Matrices ───────────────────────────────────────────────────────────── */

typedef struct {
    const float *w;
    int n, k;
    const TrRhtPlan *plan;
    const uint32_t *signs;
    const float *table;
    uint32_t *codes;
    float *scales;
    double *row_err;
    unsigned char *scratch;   /* per thread: stride bytes */
    size_t stride;
    int failed;               /* a row's states were not a path (a bug): set, not cleared */
} EncArgs;

/* Per thread: the Viterbi scratch, then the row (n floats), the RHT's p
 * floats and the states (n uint16). */
static size_t enc_stride(int n, int k, int p) {
    size_t b = tr_viterbi_scratch_bytes(n, k);
    b += sizeof(float) * ((size_t)n + (size_t)p) + sizeof(uint16_t) * (size_t)n;
    return (b + 63) / 64 * 64;
}

static void enc_task(void *arg, int thread_id, int start, int end) {
    EncArgs *a = arg;
    unsigned char *base = a->scratch + (size_t)thread_id * a->stride;
    float *row = (float *)(base + tr_viterbi_scratch_bytes(a->n, a->k));
    float *tmp = row + a->n;
    uint16_t *st = (uint16_t *)(tmp + a->plan->p);
    for (int r = start; r < end; r++) {
        memcpy(row, a->w + (size_t)r * a->n, sizeof(float) * (size_t)a->n);
        tr_rht(a->plan, row, a->signs, tmp);
        double ss = 0.0;
        for (int j = 0; j < a->n; j++) ss += (double)row[j] * row[j];
        float s = (float)sqrt(ss / a->n);
        if (!(s > 1e-12f)) s = 1e-12f;   /* codes.ldlq_words' clamp(min=1e-12) */
        for (int j = 0; j < a->n; j++) row[j] /= s;
        const float c = tr_viterbi_row(row, a->n, a->k, a->table, 0, st, base);
        a->scales[r] = s;
        a->row_err[r] = (double)s * s * c;
        if (tr_pack_row(a->codes + (size_t)r * tr_row_words(a->n, a->k), st, a->n, a->k) != 0)
            a->failed = 1;
    }
}

void tr_encoded_free(TrEncoded *e) {
    free(e->codes);
    free(e->scales);
    free(e->signs);
    memset(e, 0, sizeof(*e));
}

TernaryError tr_encode(TrEncoded *e, const float *w, int n, int d, int k, uint64_t sign_seed,
                       ThreadPool *tp) {
    memset(e, 0, sizeof(*e));
    const TrRhtPlan *plan = k >= 1 && k <= TR_MAX_K && d > 0 ? tr_rht_plan_get(n) : NULL;
    if (!plan) return TN_ERR_INVALID_CONFIG;
    const int threads = tp ? tp->num_threads : 1;
    EncArgs a = { w, n, k, plan, NULL, tr_table(k), NULL, NULL, NULL, NULL,
                  enc_stride(n, k, plan->p), 0 };
    e->codes = malloc(sizeof(uint32_t) * (size_t)d * tr_row_words(n, k));
    e->scales = malloc(sizeof(float) * (size_t)d);
    e->signs = malloc(sizeof(uint32_t) * (size_t)((n + 31) / 32));
    a.row_err = malloc(sizeof(double) * (size_t)d);
    a.scratch = tn_aligned_alloc(a.stride * (size_t)threads, 64);
    TernaryError rc = TN_ERR_OOM;
    if (e->codes && e->scales && e->signs && a.row_err && a.scratch) {
        tr_signs_from_seed(e->signs, n, sign_seed);
        a.signs = e->signs;
        a.codes = e->codes;
        a.scales = e->scales;
        if (tp) threadpool_dispatch_chunked(tp, enc_task, &a, d, 1);
        else    enc_task(&a, 0, 0, d);
        rc = a.failed ? TN_ERR_INVALID_WEIGHTS : TN_OK;
    }
    if (rc == TN_OK) {
        for (int r = 0; r < d; r++) e->sq_err += a.row_err[r];
        TrMatrix *m = &e->m;
        m->n = n;
        m->d = d;
        m->sign_bits = e->signs;
        m->n_groups = 1;
        m->g[0] = (TrGroup){ k, d, e->codes, e->scales, NULL, tr_table(k) };
    } else {
        tr_encoded_free(e);
    }
    free(a.row_err);
    tn_aligned_free(a.scratch);
    return rc;
}
