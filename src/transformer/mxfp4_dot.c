/*
 * mxfp4_dot.c — MXFP4 decode and the MXFP4 x Q8_0 row dot (2026-11-20).
 * Format and numerics: include/transformer/mxfp4_dot.h.
 *
 * The AVX2 path is llama.cpp's ggml_vec_dot_mxfp4_q8_0: a 16-entry byte
 * shuffle turns the codes into int8 values, a signed byte multiply-add
 * against the activation, one float scale (E8M0 x Q8_0 d) per block.
 *
 * The VNNI path (2026-12-15, row 5-227) is the same per block with the
 * byte products summed by vpdpbusd instead of maddubs + madd: the codes are
 * at most 12 in magnitude, so the pair sums maddubs forms never saturate
 * and both give the same int32 lane sums. The scale comes from a table of
 * the 256 E8M0 values instead of a shift and a branch. Same bits as the
 * AVX2 path. GPT-OSS-20B decode spends a third of its time here, one
 * dependent chain per block. Built for Alder Lake and run on one core of a
 * Sapphire Rapids beside a busy SMT sibling, a 2880-wide row read from L2
 * took 283 ns in the AVX2 form and 233 in this one.
 */
#include "transformer/mxfp4_dot.h"
#include "math/matmul_nvfp4.h"
#include "core/platform.h"
#include <pthread.h>
#include <stdatomic.h>
#include <string.h>

#if TN_HAS_AVX2
#include <immintrin.h>
#endif

float tn_e8m0_half_to_f32(uint8_t e) {
    /* e < 2 is a subnormal: 2^-128 and 2^-127 */
    uint32_t bits = e < 2 ? 0x00200000u << e : (uint32_t)(e - 1) << 23;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

#if TN_HAS_AVX2
/* tn_e8m0_half_to_f32(e) for every e, filled once on first use. The
 * pool's threads reach their first MXFP4 row together, so only e8m0_fill
 * writes the table; a thread that sees s_e8m0_ready skips the once. */
static float s_e8m0[256];
static atomic_int s_e8m0_ready;
static pthread_once_t s_e8m0_once = PTHREAD_ONCE_INIT;

static void e8m0_fill(void) {
    for (int e = 0; e < 256; e++) s_e8m0[e] = tn_e8m0_half_to_f32((uint8_t)e);
    atomic_store_explicit(&s_e8m0_ready, 1, memory_order_release);
}

static const float *e8m0_table(void) {
    if (!atomic_load_explicit(&s_e8m0_ready, memory_order_acquire))
        (void)pthread_once(&s_e8m0_once, e8m0_fill);
    return s_e8m0;
}

static inline __m256i mxfp4_codes(const uint8_t *blk, __m128i values, __m128i m4) {
    const __m128i q4 = _mm_loadu_si128((const __m128i *)(blk + 1));
    return _mm256_set_m128i(_mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(q4, 4), m4)),
                            _mm_shuffle_epi8(values, _mm_and_si128(q4, m4)));
}

static inline float mxfp4_hsum8(__m256 acc) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}

/* The VNNI forms, one per encoding (EVEX: AVX512-VNNI with VL; VEX:
 * AVX-VNNI), each under its own target attribute as in math/q8_0_act.c, so
 * a build whose -march has neither still carries them. They differ only in
 * the dpbusd intrinsic. */
#  if (defined(__clang__) && __clang_major__ >= 12) || (!defined(__clang__) && __GNUC__ >= 11)
#    define MXFP4_VNNI 1
__attribute__((target("avx512vnni,avx512vl,avx2,fma")))
static float dot_mxfp4_evex(const uint8_t *row, const TnQ8_0ActBlock *a, int nb) {
    const float *e8 = e8m0_table();
    const __m128i values = _mm_loadu_si128((const __m128i *)tn_kvalues_fp4);
    const __m128i m4 = _mm_set1_epi8(0x0F);
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * TN_MXFP4_BYTES;
        const __m256i qw = mxfp4_codes(blk, values, m4);
        const __m256i qa = _mm256_loadu_si256((const __m256i *)a[b].qs);
        const __m256i p32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_sign_epi8(qw, qw),
                                                _mm256_sign_epi8(qa, qw));
        acc = _mm256_fmadd_ps(_mm256_set1_ps(e8[blk[0]] * a[b].d), _mm256_cvtepi32_ps(p32), acc);
    }
    return mxfp4_hsum8(acc);
}

__attribute__((target("avxvnni,avx2,fma")))
static float dot_mxfp4_vex(const uint8_t *row, const TnQ8_0ActBlock *a, int nb) {
    const float *e8 = e8m0_table();
    const __m128i values = _mm_loadu_si128((const __m128i *)tn_kvalues_fp4);
    const __m128i m4 = _mm_set1_epi8(0x0F);
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * TN_MXFP4_BYTES;
        const __m256i qw = mxfp4_codes(blk, values, m4);
        const __m256i qa = _mm256_loadu_si256((const __m256i *)a[b].qs);
        const __m256i p32 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(),
                                                    _mm256_sign_epi8(qw, qw),
                                                    _mm256_sign_epi8(qa, qw));
        acc = _mm256_fmadd_ps(_mm256_set1_ps(e8[blk[0]] * a[b].d), _mm256_cvtepi32_ps(p32), acc);
    }
    return mxfp4_hsum8(acc);
}
#  else
#    define MXFP4_VNNI 0
#  endif
#endif

void tn_dequant_mxfp4(float *out, const void *data, size_t n_elems) {
    const uint8_t *p = (const uint8_t *)data;
    const size_t nb = n_elems / TN_MXFP4_BLOCK;
    for (size_t b = 0; b < nb; b++) {
        const uint8_t *blk = p + b * TN_MXFP4_BYTES;
        const float d = tn_e8m0_half_to_f32(blk[0]);
        float *y = out + b * TN_MXFP4_BLOCK;
        for (int j = 0; j < 16; j++) {
            y[j]      = (float)tn_kvalues_fp4[blk[1 + j] & 0x0F] * d;
            y[j + 16] = (float)tn_kvalues_fp4[blk[1 + j] >> 4] * d;
        }
    }
}

float tn_dot_mxfp4_q8_0(const uint8_t *row, const TnQ8_0ActBlock *a, int nb, int vnni) {
#if TN_HAS_AVX2
#  if MXFP4_VNNI
    if (vnni == TN_Q8A_VNNI_EVEX) return dot_mxfp4_evex(row, a, nb);
    if (vnni == TN_Q8A_VNNI_VEX)  return dot_mxfp4_vex(row, a, nb);
#  else
    (void)vnni;
#  endif
    const float *e8 = e8m0_table();
    const __m128i values = _mm_loadu_si128((const __m128i *)tn_kvalues_fp4);
    const __m128i m4 = _mm_set1_epi8(0x0F);
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * TN_MXFP4_BYTES;
        const __m256i qw = mxfp4_codes(blk, values, m4);
        const __m256i qa = _mm256_loadu_si256((const __m256i *)a[b].qs);
        const __m256i p16 = _mm256_maddubs_epi16(_mm256_sign_epi8(qw, qw),
                                                 _mm256_sign_epi8(qa, qw));
        const __m256i p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
        const __m256 sc = _mm256_set1_ps(e8[blk[0]] * a[b].d);
        acc = _mm256_fmadd_ps(sc, _mm256_cvtepi32_ps(p32), acc);
    }
    return mxfp4_hsum8(acc);
#else
    (void)vnni;
    float sum = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * TN_MXFP4_BYTES;
        int32_t si = 0;
        for (int j = 0; j < 16; j++)
            si += tn_kvalues_fp4[blk[1 + j] & 0x0F] * a[b].qs[j] +
                  tn_kvalues_fp4[blk[1 + j] >> 4] * a[b].qs[j + 16];
        sum += tn_e8m0_half_to_f32(blk[0]) * a[b].d * (float)si;
    }
    return sum;
#endif
}

/* The multi-use forms below repeat the row dot's arithmetic for each use:
 * the codes of a block are decoded once, and each use's eight lane sums
 * and FMAs run in the row dot's order, so out[k] has tn_dot_mxfp4_q8_0's
 * bits for acts[k]. MXFP4_MULTI_T uses a pass keep their accumulators in
 * registers. */
#define MXFP4_MULTI_T 4

#if TN_HAS_AVX2
#  if MXFP4_VNNI
__attribute__((target("avx512vnni,avx512vl,avx2,fma")))
static void multi_mxfp4_evex(const uint8_t *row, const TnQ8_0ActBlock *const *acts, int n, int nb,
                             float *out) {
    const float *e8 = e8m0_table();
    const __m128i values = _mm_loadu_si128((const __m128i *)tn_kvalues_fp4);
    const __m128i m4 = _mm_set1_epi8(0x0F);
    __m256 acc[MXFP4_MULTI_T];
    for (int k = 0; k < n; k++) acc[k] = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * TN_MXFP4_BYTES;
        const __m256i qw = mxfp4_codes(blk, values, m4);
        const __m256i uw = _mm256_sign_epi8(qw, qw);
        const float e = e8[blk[0]];
        for (int k = 0; k < n; k++) {
            const TnQ8_0ActBlock *a = acts[k] + b;
            const __m256i qa = _mm256_loadu_si256((const __m256i *)a->qs);
            const __m256i p32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), uw,
                                                    _mm256_sign_epi8(qa, qw));
            acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(e * a->d), _mm256_cvtepi32_ps(p32), acc[k]);
        }
    }
    for (int k = 0; k < n; k++) out[k] = mxfp4_hsum8(acc[k]);
}

__attribute__((target("avxvnni,avx2,fma")))
static void multi_mxfp4_vex(const uint8_t *row, const TnQ8_0ActBlock *const *acts, int n, int nb,
                            float *out) {
    const float *e8 = e8m0_table();
    const __m128i values = _mm_loadu_si128((const __m128i *)tn_kvalues_fp4);
    const __m128i m4 = _mm_set1_epi8(0x0F);
    __m256 acc[MXFP4_MULTI_T];
    for (int k = 0; k < n; k++) acc[k] = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * TN_MXFP4_BYTES;
        const __m256i qw = mxfp4_codes(blk, values, m4);
        const __m256i uw = _mm256_sign_epi8(qw, qw);
        const float e = e8[blk[0]];
        for (int k = 0; k < n; k++) {
            const TnQ8_0ActBlock *a = acts[k] + b;
            const __m256i qa = _mm256_loadu_si256((const __m256i *)a->qs);
            const __m256i p32 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), uw,
                                                        _mm256_sign_epi8(qa, qw));
            acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(e * a->d), _mm256_cvtepi32_ps(p32), acc[k]);
        }
    }
    for (int k = 0; k < n; k++) out[k] = mxfp4_hsum8(acc[k]);
}
#  endif

static void multi_mxfp4_avx2(const uint8_t *row, const TnQ8_0ActBlock *const *acts, int n, int nb,
                             float *out) {
    const float *e8 = e8m0_table();
    const __m128i values = _mm_loadu_si128((const __m128i *)tn_kvalues_fp4);
    const __m128i m4 = _mm_set1_epi8(0x0F);
    __m256 acc[MXFP4_MULTI_T];
    for (int k = 0; k < n; k++) acc[k] = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * TN_MXFP4_BYTES;
        const __m256i qw = mxfp4_codes(blk, values, m4);
        const __m256i uw = _mm256_sign_epi8(qw, qw);
        const float e = e8[blk[0]];
        for (int k = 0; k < n; k++) {
            const TnQ8_0ActBlock *a = acts[k] + b;
            const __m256i qa = _mm256_loadu_si256((const __m256i *)a->qs);
            const __m256i p16 = _mm256_maddubs_epi16(uw, _mm256_sign_epi8(qa, qw));
            const __m256i p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
            acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(e * a->d), _mm256_cvtepi32_ps(p32), acc[k]);
        }
    }
    for (int k = 0; k < n; k++) out[k] = mxfp4_hsum8(acc[k]);
}
#endif

void tn_dot_mxfp4_q8_0_multi(const uint8_t *row, const TnQ8_0ActBlock *const *acts, int n_acts,
                             int n_blocks, int vnni, float *out) {
    for (int t = 0; t < n_acts; t += MXFP4_MULTI_T) {
        const int n = n_acts - t < MXFP4_MULTI_T ? n_acts - t : MXFP4_MULTI_T;
#if TN_HAS_AVX2
#  if MXFP4_VNNI
        if (vnni == TN_Q8A_VNNI_EVEX) {
            multi_mxfp4_evex(row, acts + t, n, n_blocks, out + t);
            continue;
        }
        if (vnni == TN_Q8A_VNNI_VEX) {
            multi_mxfp4_vex(row, acts + t, n, n_blocks, out + t);
            continue;
        }
#  endif
        multi_mxfp4_avx2(row, acts + t, n, n_blocks, out + t);
#else
        for (int k = 0; k < n; k++)
            out[t + k] = tn_dot_mxfp4_q8_0(row, acts[t + k], n_blocks, vnni);
#endif
    }
}
