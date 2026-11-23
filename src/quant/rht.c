/*
 * quant/rht.c: see quant/rht.h.  Port of LookAtMyQuant's opgraph/codes.py
 * hadamard_factors, _paley and rht (MIT, Copyright (c) 2026 Shin Megami
 * Boson; see NOTICE).
 */
#include "quant/rht.h"
#include "core/platform.h"

#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#if TN_HAS_AVX2
#  include <immintrin.h>
#endif
#if TN_HAS_NEON
#  include <arm_neon.h>
#endif

static int is_prime(int q) {
    if (q < 2) return 0;
    for (int d = 2; d * d <= q; d++)
        if (q % d == 0) return 0;
    return 1;
}

/* hadamard_factors' choice: the largest power of two whose cofactor p is 1,
 * 2 or a Paley order (p - 1 prime, = 3 mod 4). */
int tr_rht_factor(int n, int *a, int *p) {
    if (n <= 0) return -1;
    int alpha = 0;
    while ((2LL << alpha) <= n) alpha++;
    for (; alpha >= 0; alpha--) {
        const int pa = 1 << alpha;
        if (n % pa) continue;
        const int q = n / pa;
        if (q == 1 || q == 2 || (is_prime(q - 1) && (q - 1) % 4 == 3)) {
            *a = pa;
            *p = q;
            return 0;
        }
    }
    return -1;
}

/* Paley's first construction of order q + 1, B = S + I (opgraph/codes.py
 * _paley), stored transposed: bt[l * m + j] = B[j][l]. */
static int paley_t(float *bt, int q) {
    const int m = q + 1;
    float *chi = malloc(sizeof(float) * (size_t)q);
    if (!chi) return -1;
    for (int d = 0; d < q; d++) chi[d] = d ? -1.0f : 0.0f;
    for (long long x = 1; x < q; x++) chi[x * x % q] = 1.0f;
    for (int j = 0; j < m; j++)
        for (int l = 0; l < m; l++) {
            float b;
            if (j == 0)      b = 1.0f;    /* S[0][0] = 0 plus I, S[0][l] = 1 */
            else if (l == 0) b = -1.0f;
            else             b = chi[((l - j) % q + q) % q] + (j == l ? 1.0f : 0.0f);
            bt[(size_t)l * m + j] = b;
        }
    free(chi);
    return 0;
}

int tr_rht_plan_init(TrRhtPlan *pl, int n) {
    memset(pl, 0, sizeof(*pl));
    if (tr_rht_factor(n, &pl->a, &pl->p) != 0) return -1;
    pl->n = n;
    if (pl->p > 2) {
        pl->bt = malloc(sizeof(float) * (size_t)pl->p * (size_t)pl->p);
        if (!pl->bt || paley_t(pl->bt, pl->p - 1) != 0) {
            tr_rht_plan_free(pl);
            return -1;
        }
    }
    return 0;
}

void tr_rht_plan_free(TrRhtPlan *pl) {
    free(pl->bt);
    memset(pl, 0, sizeof(*pl));
}

#define RHT_PLAN_CACHE 32

static pthread_mutex_t s_plan_lock = PTHREAD_MUTEX_INITIALIZER;
static TrRhtPlan s_plans[RHT_PLAN_CACHE];
static int s_n_plans;

const TrRhtPlan *tr_rht_plan_get(int n) {
    const TrRhtPlan *found = NULL;
    pthread_mutex_lock(&s_plan_lock);
    for (int i = 0; i < s_n_plans && !found; i++)
        if (s_plans[i].n == n) found = &s_plans[i];
    if (!found && s_n_plans < RHT_PLAN_CACHE && tr_rht_plan_init(&s_plans[s_n_plans], n) == 0)
        found = &s_plans[s_n_plans++];
    pthread_mutex_unlock(&s_plan_lock);
    return found;
}

/* u, v := u + v, u - v over len floats. */
static void addsub(float *u, float *v, int len, int simd) {
    int j = 0;
#if TN_HAS_AVX2
    if (simd)
        for (; j + 8 <= len; j += 8) {
            const __m256 s = _mm256_loadu_ps(u + j), t = _mm256_loadu_ps(v + j);
            _mm256_storeu_ps(u + j, _mm256_add_ps(s, t));
            _mm256_storeu_ps(v + j, _mm256_sub_ps(s, t));
        }
#elif TN_HAS_NEON
    if (simd)
        for (; j + 4 <= len; j += 4) {
            const float32x4_t s = vld1q_f32(u + j), t = vld1q_f32(v + j);
            vst1q_f32(u + j, vaddq_f32(s, t));
            vst1q_f32(v + j, vsubq_f32(s, t));
        }
#else
    (void)simd;
#endif
    for (; j < len; j++) {
        const float s = u[j], t = v[j];
        u[j] = s + t;
        v[j] = s - t;
    }
}

/* Each row r of the [a][p] view := B r, as sum_l row[l] * (column l of B),
 * so the inner loop runs over the output index in SIMD. */
static void paley_rows(const TrRhtPlan *pl, float *x, float *tmp, int simd) {
    const int p = pl->p;
    for (int i = 0; i < pl->a; i++) {
        float *row = x + (size_t)i * p;
        memset(tmp, 0, sizeof(float) * (size_t)p);
        for (int l = 0; l < p; l++) {
            const float *b = pl->bt + (size_t)l * p;
            const float r = row[l];
            int j = 0;
#if TN_HAS_AVX2
            if (simd) {
                const __m256 rv = _mm256_set1_ps(r);
                for (; j + 8 <= p; j += 8)
                    _mm256_storeu_ps(tmp + j, _mm256_fmadd_ps(_mm256_loadu_ps(b + j), rv,
                                                              _mm256_loadu_ps(tmp + j)));
            }
#elif TN_HAS_NEON
            if (simd)
                for (; j + 4 <= p; j += 4)
                    vst1q_f32(tmp + j, vfmaq_n_f32(vld1q_f32(tmp + j), vld1q_f32(b + j), r));
#endif
            for (; j < p; j++) tmp[j] += b[j] * r;
        }
        memcpy(row, tmp, sizeof(float) * (size_t)p);
    }
}

static void rht_impl(const TrRhtPlan *pl, float *x, const uint32_t *sign_bits, float *tmp,
                     int simd) {
    const int n = pl->n;
    for (int j = 0; j < n; j++)
        if ((sign_bits[j >> 5] >> (j & 31)) & 1u) x[j] = -x[j];
    /* Sylvester of order a kron [[1,1],[1,-1]] is Sylvester of order n. */
    const int rows = pl->p <= 2 ? n : pl->a, width = pl->p <= 2 ? 1 : pl->p;
    if (pl->p > 2) paley_rows(pl, x, tmp, simd);
    for (int h = 1; h < rows; h <<= 1)
        for (int i = 0; i < rows; i += 2 * h)
            addsub(x + (size_t)i * width, x + (size_t)(i + h) * width, h * width, simd);
    const float norm = (float)(1.0 / sqrt((double)n));
    for (int j = 0; j < n; j++) x[j] *= norm;
}

void tr_rht(const TrRhtPlan *pl, float *x, const uint32_t *sign_bits, float *tmp) {
    rht_impl(pl, x, sign_bits, tmp, 1);
}

void tr_rht_scalar(const TrRhtPlan *pl, float *x, const uint32_t *sign_bits, float *tmp) {
    rht_impl(pl, x, sign_bits, tmp, 0);
}

void tr_signs_from_seed(uint32_t *sign_bits, int n, uint64_t seed) {
    uint64_t s = seed;
    memset(sign_bits, 0, sizeof(uint32_t) * (size_t)((n + 31) / 32));
    for (int j = 0; j < n; j++) {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= z >> 31;
        if (z >> 63) sign_bits[j >> 5] |= 1u << (j & 31);
    }
}
