#include "math/parallel_matmul.h"
#include "math/simd_dispatch.h"
#include "threading/thread_pool.h"
#include "core/platform.h"
#include "core/weights.h"
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if TN_HAS_AVX2
#include <immintrin.h>
#elif TN_HAS_NEON
#include <arm_neon.h>
#endif

#include "math/kernel_copies.h"
#if TN_KERNEL_OWNS_DATA
int tn_q8_0_f32_activations = 0;   /* see transformer/dense_matmul_dispatch.h */
void (*tn_imatrix_hook)(const tn_i8 *w, const float *x, int n, int n_tokens) = NULL;
#endif


/**
 * Argument struct passed to each worker thread via the thread pool.
 */
typedef struct {
    float *out;
    const float *x;
    const tn_i8 *w;
    int n;      /* input dimension (columns) */
    int d;      /* output dimension (rows) — used for bounds check */
    float scale;
} ParallelMatmulArgs;

/**
 * Worker task: compute a slice of output rows [start, end).
 *
 * Each thread calls the SIMD-dispatched matmul on its row range.
 * The weight pointer is offset to the start row, and we compute
 * (end - start) rows into the corresponding output slice.
 */
static void matmul_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    ParallelMatmulArgs *a = (ParallelMatmulArgs *)arg;

    int slice_rows = end - start;
    if (slice_rows <= 0) return;

    /*
     * w is row-major: row i starts at w[i * n].
     * We pass the sub-matrix starting at row 'start' with 'slice_rows' rows,
     * writing into out[start..end).
     */
    tn_ternary_matmul(
        a->out + start,
        a->x,
        a->w + (size_t)start * (size_t)a->n,
        a->n,
        slice_rows,
        a->scale
    );
}

void parallel_ternary_matmul(float *out, const float *x, const tn_i8 *w,
                              int n, int d, float scale, ThreadPool *tp) {
    if (!tp) {
        tn_ternary_matmul(out, x, w, n, d, scale);
        return;
    }

    ParallelMatmulArgs args = {
        .out   = out,
        .x     = x,
        .w     = w,
        .n     = n,
        .d     = d,
        .scale = scale
    };

    threadpool_dispatch(tp, matmul_task, &args, d);
}

typedef struct {
    float *out;
    const float *x;
    const tn_u8 *w;
    int n, d;
    float scale;
    /* x quantized once by the dispatcher for the backend's tn_ternary_packed_preq
     * (q_x NULL: a float backend, which quantizes nothing). */
    const int8_t *q_x;
    float         act_scale;
    int32_t       sum_qx;
} ParallelMatmulPackedArgs;

static void matmul_packed_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    ParallelMatmulPackedArgs *a = (ParallelMatmulPackedArgs *)arg;
    int slice_rows = end - start;
    if (slice_rows <= 0) return;

    size_t row_bytes = ((size_t)a->n + 3) >> 2;

    if (a->q_x && tn_ternary_packed_preq) {
        tn_ternary_packed_preq(a->out + start, a->q_x, a->act_scale, a->sum_qx,
                               a->w + (size_t)start * row_bytes, a->n, slice_rows, &a->scale, 0);
        return;
    }

    tn_ternary_matmul_packed(
        a->out + start,
        a->x,
        a->w + (size_t)start * row_bytes,
        a->n,
        slice_rows,
        &a->scale,
        0 /* group_size 0 = per-matrix scales */
    );
}

void parallel_ternary_matmul_packed(float *out, const float *x, const tn_u8 *w,
                                     int n, int d, float scale, ThreadPool *tp) {
    if (!tp) {
        tn_ternary_matmul_packed(out, x, w, n, d, &scale, 0);
        return;
    }

    /* The int8 backends (AVX-512 VNNI, AVX-VNNI, ARM dotprod) quantize x inside the
     * kernel: once here instead of once per chunk (about 8 per thread). The backend
     * is the one tn_simd_init() picked, so TN_FORCE_BACKEND reaches this path. */
    int8_t q_x_buf[16384];
    int8_t *q_x = NULL;
    float act_scale = 0.0f;
    int32_t sum_qx = 0;
    if (tn_ternary_packed_quant && n <= 16384) {
        act_scale = tn_ternary_packed_quant(x, q_x_buf, n, &sum_qx);
        q_x = q_x_buf;
    }

    ParallelMatmulPackedArgs args = {
        .out = out,
        .x = x,
        .w = w,
        .n = n,
        .d = d,
        .scale = scale,
        .q_x = q_x,
        .act_scale = act_scale,
        .sum_qx = sum_qx
    };

    threadpool_dispatch(tp, matmul_packed_task, &args, d);
}

/* ── Layer-level pre-quantisation API ──────────────────────────────────── */

int tn_preq_prepare(TnPreqActivation *preq, int8_t *buf, const float *x, int n) {
    preq->valid = 0;
    preq->q_x = NULL;
    preq->act_scale = 0.0f;
    preq->sum_qx = 0;
    /* The backend tn_simd_init() picked quantizes; a float backend has no quantizer. */
    if (!tn_ternary_packed_quant || n <= 0 || n > 16384) return 0;
    float scale = tn_ternary_packed_quant(x, buf, n, &preq->sum_qx);
    if (scale <= 0.0f) return 0;
    preq->q_x       = buf;
    preq->act_scale = scale;
    preq->valid     = 1;
    return 1;
}

void parallel_ternary_matmul_packed_preq(float *out, const float *x, const tn_u8 *w,
                                          int n, int d, float scale,
                                          const TnPreqActivation *preq,
                                          ThreadPool *tp) {
    if (!tp) {
        tn_ternary_matmul_packed(out, x, w, n, d, &scale, 0);
        return;
    }

    if (preq && preq->valid && tn_ternary_packed_preq) {
        /* Fast path: activations already quantised by caller — no re-quantisation */
        ParallelMatmulPackedArgs args = {
            .out       = out,
            .x         = x,
            .w         = w,
            .n         = n,
            .d         = d,
            .scale     = scale,
            .q_x       = preq->q_x,
            .act_scale = preq->act_scale,
            .sum_qx    = preq->sum_qx
        };
        threadpool_dispatch(tp, matmul_packed_task, &args, d);
        return;
    }

    /* Fallback: standard quantise-per-call path */
    parallel_ternary_matmul_packed(out, x, w, n, d, scale, tp);
}


typedef struct {
    float *out;
    const float *x;
    const float *w;
    int n, d;
} ParallelMatmulF32Args;

static void matmul_f32_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    ParallelMatmulF32Args *a = (ParallelMatmulF32Args *)arg;
    for (int i = start; i < end; i++) {
        a->out[i] = tn_vec_dot(a->x, a->w + (size_t)i * a->n, a->n);
    }
}

void parallel_matmul_float32(float *out, const float *x, const float *w,
                             int n, int d, ThreadPool *tp) {
    if (!tp) {
        for (int i = 0; i < d; i++) {
            out[i] = tn_vec_dot(x, w + (size_t)i * n, n);
        }
        return;
    }

    ParallelMatmulF32Args args = {
        .out = out,
        .x = x,
        .w = w,
        .n = n,
        .d = d
    };

    threadpool_dispatch(tp, matmul_f32_task, &args, d);
}

typedef struct {
    float       *out;
    const float *x;
    const tn_u16 *w;
    int n, d;
} ParallelMatmulBF16Args;

static void matmul_bf16_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    ParallelMatmulBF16Args *a = (ParallelMatmulBF16Args *)arg;

#if TN_HAS_AVX512
    /*
     * AVX-512 BF16 → float32 matmul: 4 independent 16-wide accumulators
     * (64 elements/iter), then a single-accumulator 16-wide loop for the
     * remainder. BF16 = upper 16 bits of float32; shift-left-16 reinterprets
     * as float. Multi-accumulator rationale: see matmul_f16.c's header
     * comment (2026-07-24 RCA vs llama.cpp/ggml) — this is the LM-head
     * classifier kernel, the single largest matmul per token for most
     * models (dim × vocab_size), so it matters most here.
     */
    for (int i = start; i < end; i++) {
        const tn_u16 *row = a->w + (size_t)i * a->n;

        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        __m512 acc2 = _mm512_setzero_ps();
        __m512 acc3 = _mm512_setzero_ps();
        int j = 0;
        for (; j + 63 < a->n; j += 64) {
            acc0 = _mm512_fmadd_ps(_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)&row[j])), 16)),
                                    _mm512_loadu_ps(&a->x[j]), acc0);
            acc1 = _mm512_fmadd_ps(_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)&row[j + 16])), 16)),
                                    _mm512_loadu_ps(&a->x[j + 16]), acc1);
            acc2 = _mm512_fmadd_ps(_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)&row[j + 32])), 16)),
                                    _mm512_loadu_ps(&a->x[j + 32]), acc2);
            acc3 = _mm512_fmadd_ps(_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)&row[j + 48])), 16)),
                                    _mm512_loadu_ps(&a->x[j + 48]), acc3);
        }
        __m512 acc = _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3));
        for (; j + 15 < a->n; j += 16) {
            __m256i bf16_16 = _mm256_loadu_si256((const __m256i *)&row[j]);
            __m512i i32_16  = _mm512_cvtepu16_epi32(bf16_16);
            __m512  wv      = _mm512_castsi512_ps(_mm512_slli_epi32(i32_16, 16));
            __m512  xv      = _mm512_loadu_ps(&a->x[j]);
            acc = _mm512_fmadd_ps(wv, xv, acc);
        }
        float val = _mm512_reduce_add_ps(acc);
        /* AVX2 tail (8-wide) */
        if (j + 7 < a->n) {
            __m128i bf16_8 = _mm_loadu_si128((const __m128i *)&row[j]);
            __m256i i32_8  = _mm256_cvtepu16_epi32(bf16_8);
            __m256  wv8    = _mm256_castsi256_ps(_mm256_slli_epi32(i32_8, 16));
            __m256  xv8    = _mm256_loadu_ps(&a->x[j]);
            __m256  p8     = _mm256_mul_ps(wv8, xv8);
            __m128  h = _mm256_extractf128_ps(p8,1), l = _mm256_castps256_ps128(p8);
            __m128  s4 = _mm_add_ps(l,h);
            __m128  sh = _mm_movehdup_ps(s4);
            __m128  sums = _mm_add_ps(s4,sh);
            val += _mm_cvtss_f32(_mm_add_ss(sums, _mm_movehl_ps(sh,sums)));
            j += 8;
        }
        for (; j < a->n; j++) {
            tn_u32 bits = (tn_u32)row[j] << 16;
            float wval; memcpy(&wval, &bits, sizeof(wval));
            val += wval * a->x[j];
        }
        a->out[i] = val;
    }
#elif TN_HAS_AVX2
    /*
     * AVX2 BF16 → float32 matmul: 4 independent 8-wide accumulators
     * (32 elements/iter — matches llama.cpp/ggml's GGML_F16_STEP=32/EPR=8
     * layout on this ISA), then a single-accumulator 8-wide loop for the
     * remainder.
     */
    for (int i = start; i < end; i++) {
        const tn_u16 *row = a->w + (size_t)i * a->n;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();
        int j = 0;
        for (; j + 31 < a->n; j += 32) {
            acc0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)&row[j])), 16)),
                                    _mm256_loadu_ps(&a->x[j]), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)&row[j + 8])), 16)),
                                    _mm256_loadu_ps(&a->x[j + 8]), acc1);
            acc2 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)&row[j + 16])), 16)),
                                    _mm256_loadu_ps(&a->x[j + 16]), acc2);
            acc3 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)&row[j + 24])), 16)),
                                    _mm256_loadu_ps(&a->x[j + 24]), acc3);
        }
        __m256 acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        for (; j + 7 < a->n; j += 8) {
            __m128i  bf16_8  = _mm_loadu_si128((const __m128i *)&row[j]);
            __m256i  i32_8   = _mm256_cvtepu16_epi32(bf16_8);
            __m256   wv      = _mm256_castsi256_ps(_mm256_slli_epi32(i32_8, 16));
            __m256   xv      = _mm256_loadu_ps(&a->x[j]);
            acc = _mm256_fmadd_ps(wv, xv, acc);
        }
        __m128 hi   = _mm256_extractf128_ps(acc, 1);
        __m128 lo   = _mm256_castps256_ps128(acc);
        __m128 sum4 = _mm_add_ps(lo, hi);
        __m128 shuf = _mm_movehdup_ps(sum4);
        __m128 sum2 = _mm_add_ps(sum4, shuf);
        float  val  = _mm_cvtss_f32(_mm_add_ss(sum2, _mm_movehl_ps(sum2, sum2)));
        for (; j < a->n; j++) {
            tn_u32 bits = (tn_u32)row[j] << 16;
            float wval; memcpy(&wval, &bits, sizeof(wval));
            val += wval * a->x[j];
        }
        a->out[i] = val;
    }
#elif TN_HAS_NEON
    /* NEON (2026-11-29, BF16 projections): widen 8 BF16 values a step with
     * a shift into the high half, four independent 4-lane FMA chains. */
    for (int i = start; i < end; i++) {
        const tn_u16 *row = a->w + (size_t)i * a->n;
        float32x4_t s0 = vdupq_n_f32(0.0f), s1 = s0, s2 = s0, s3 = s0;
        int j = 0;
        for (; j + 16 <= a->n; j += 16) {
            const uint16x8_t h0 = vld1q_u16(&row[j]), h1 = vld1q_u16(&row[j + 8]);
            s0 = vfmaq_f32(s0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h0), 16)),
                           vld1q_f32(&a->x[j]));
            s1 = vfmaq_f32(s1, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(h0), 16)),
                           vld1q_f32(&a->x[j + 4]));
            s2 = vfmaq_f32(s2, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h1), 16)),
                           vld1q_f32(&a->x[j + 8]));
            s3 = vfmaq_f32(s3, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(h1), 16)),
                           vld1q_f32(&a->x[j + 12]));
        }
        float val = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
        for (; j < a->n; j++) {
            tn_u32 bits = (tn_u32)row[j] << 16;
            float wval; memcpy(&wval, &bits, sizeof(wval));
            val += wval * a->x[j];
        }
        a->out[i] = val;
    }
#else
    /* Scalar fallback */
    for (int i = start; i < end; i++) {
        const tn_u16 *row = a->w + (size_t)i * a->n;
        float acc = 0.0f;
        for (int j = 0; j < a->n; j++) {
            tn_u32 bits = (tn_u32)row[j] << 16;
            float wval; memcpy(&wval, &bits, sizeof(wval));
            acc += wval * a->x[j];
        }
        a->out[i] = acc;
    }
#endif
}

void parallel_matmul_bf16(float *out, const float *x, const tn_u16 *w,
                           int n, int d, ThreadPool *tp) {
    if (!tp) {
        matmul_bf16_task(&(ParallelMatmulBF16Args){out, x, w, n, d}, 0, 0, d);
        return;
    }

    ParallelMatmulBF16Args args = { .out = out, .x = x, .w = w, .n = n, .d = d };
    threadpool_dispatch(tp, matmul_bf16_task, &args, d);
}

/* ── BF16 multi-token matmul (Phase 23 batched decode, 2026-10-22) ─────────
 * x [n_tokens][n] -> out [n_tokens][d]. Each 8/16-wide slice of a weight row
 * is converted from BF16 once and FMA'd into one accumulator per token, for
 * tiles of BF16_TOK_TILE tokens -- the LM head (dim x vocab, the largest
 * matmul per token) streams from memory once per batch. The previous batched
 * path (batched_matmul_classifier.c) converted each row element by element
 * and ran ~20x slower than the single-token kernel above at one row. */

#define BF16_TOK_TILE 4

#if TN_HAS_NEON
/* Four BF16 values as F32: each the high half of its float's bits. */
static inline float32x4_t bf16x4_f32(uint16x4_t h) {
    return vreinterpretq_f32_u32(vshll_n_u16(h, 16));
}
#endif

typedef struct {
    float *out;
    const float *x;
    const tn_u16 *w;
    int n, d, n_tokens;
} ParallelMatmulBF16TokArgs;

static inline float bf16_to_f32(tn_u16 h) {
    tn_u32 bits = (tn_u32)h << 16;
    float f; memcpy(&f, &bits, sizeof(f));
    return f;
}

static void matmul_bf16_tokens_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const ParallelMatmulBF16TokArgs *a = (const ParallelMatmulBF16TokArgs *)arg;
    const int n = a->n;
    for (int i = start; i < end; i++) {
        const tn_u16 *row = a->w + (size_t)i * n;
        for (int k0 = 0; k0 < a->n_tokens; k0 += BF16_TOK_TILE) {
            int nt = a->n_tokens - k0 < BF16_TOK_TILE ? a->n_tokens - k0 : BF16_TOK_TILE;
            const float *xs[BF16_TOK_TILE];
            for (int t = 0; t < BF16_TOK_TILE; t++)
                xs[t] = a->x + (size_t)(k0 + (t < nt ? t : 0)) * n;
            float sum[BF16_TOK_TILE] = { 0 };
            int j = 0;
#if TN_HAS_AVX512
            __m512 acc[BF16_TOK_TILE];
            for (int t = 0; t < BF16_TOK_TILE; t++) acc[t] = _mm512_setzero_ps();
            for (; j + 15 < n; j += 16) {
                __m512 wv = _mm512_castsi512_ps(_mm512_slli_epi32(
                    _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)&row[j])), 16));
                for (int t = 0; t < BF16_TOK_TILE; t++)
                    acc[t] = _mm512_fmadd_ps(wv, _mm512_loadu_ps(&xs[t][j]), acc[t]);
            }
            for (int t = 0; t < BF16_TOK_TILE; t++) sum[t] = _mm512_reduce_add_ps(acc[t]);
#elif TN_HAS_AVX2
            __m256 acc[BF16_TOK_TILE];
            for (int t = 0; t < BF16_TOK_TILE; t++) acc[t] = _mm256_setzero_ps();
            for (; j + 7 < n; j += 8) {
                __m256 wv = _mm256_castsi256_ps(_mm256_slli_epi32(
                    _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)&row[j])), 16));
                for (int t = 0; t < BF16_TOK_TILE; t++)
                    acc[t] = _mm256_fmadd_ps(wv, _mm256_loadu_ps(&xs[t][j]), acc[t]);
            }
            for (int t = 0; t < BF16_TOK_TILE; t++) {
                __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(acc[t]), _mm256_extractf128_ps(acc[t], 1));
                s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
                sum[t] = _mm_cvtss_f32(_mm_add_ss(s4, _mm_movehdup_ps(s4)));
            }
#elif TN_HAS_NEON
            /* Four 4-lane chains a token over 16 columns a step, then 4 at a
             * time into the first, added pairwise and reduced by vaddvq_f32:
             * matmul_bf16_one_task's NEON branch sums a row the same way. */
            float32x4_t c0[BF16_TOK_TILE], c1[BF16_TOK_TILE], c2[BF16_TOK_TILE];
            float32x4_t c3[BF16_TOK_TILE];
            for (int t = 0; t < BF16_TOK_TILE; t++)
                c0[t] = c1[t] = c2[t] = c3[t] = vdupq_n_f32(0.0f);
            for (; j + 15 < n; j += 16) {
                const uint16x8_t h0 = vld1q_u16(&row[j]), h1 = vld1q_u16(&row[j + 8]);
                const float32x4_t w0 = bf16x4_f32(vget_low_u16(h0));
                const float32x4_t w1 = bf16x4_f32(vget_high_u16(h0));
                const float32x4_t w2 = bf16x4_f32(vget_low_u16(h1));
                const float32x4_t w3 = bf16x4_f32(vget_high_u16(h1));
                for (int t = 0; t < BF16_TOK_TILE; t++) {
                    c0[t] = vfmaq_f32(c0[t], w0, vld1q_f32(&xs[t][j]));
                    c1[t] = vfmaq_f32(c1[t], w1, vld1q_f32(&xs[t][j + 4]));
                    c2[t] = vfmaq_f32(c2[t], w2, vld1q_f32(&xs[t][j + 8]));
                    c3[t] = vfmaq_f32(c3[t], w3, vld1q_f32(&xs[t][j + 12]));
                }
            }
            for (; j + 3 < n; j += 4) {
                const float32x4_t wv = bf16x4_f32(vld1_u16(&row[j]));
                for (int t = 0; t < BF16_TOK_TILE; t++)
                    c0[t] = vfmaq_f32(c0[t], wv, vld1q_f32(&xs[t][j]));
            }
            for (int t = 0; t < BF16_TOK_TILE; t++)
                sum[t] = vaddvq_f32(vaddq_f32(vaddq_f32(c0[t], c1[t]), vaddq_f32(c2[t], c3[t])));
#endif
            for (; j < n; j++) {
                float wv = bf16_to_f32(row[j]);
                for (int t = 0; t < BF16_TOK_TILE; t++) sum[t] += wv * xs[t][j];
            }
            for (int t = 0; t < nt; t++) a->out[(size_t)(k0 + t) * a->d + i] = sum[t];
        }
    }
}

/* Rows per group of the one-token task: their chains run side by side, as
 * parallel_matmul_bf16's four accumulators do along one row. NEON takes
 * one row a group, its four chains along the row: on a Cortex-X1C four
 * interleaved rows ran 1.4% below master's one-row kernel at one thread,
 * one row 0.5% (bench_pp SmolLM2-135M F16 tg128, row 3-59). */
#if TN_HAS_NEON
#define BF16_ONE_ROWS 1
#else
#define BF16_ONE_ROWS 4
#endif

/* The same column BF16_ONE_ROWS rows on (the next group's loads), as
 * gemm_tiled's gt_prefetch_next: interleaved row streams defeat the
 * hardware prefetcher. A hint, so one past the matrix never faults; the
 * address goes through uintptr_t. */
#if TN_HAS_AVX512 || TN_HAS_AVX2 || TN_HAS_NEON
static inline void bf16_one_prefetch(const tn_u16 *p, int n) {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch((const void *)((uintptr_t)p +
                                      (size_t)BF16_ONE_ROWS * (size_t)n * sizeof(*p)));
#else
    (void)p; (void)n;
#endif
}
#endif

/* One token against rows [start, end): each row summed exactly as
 * matmul_bf16_tokens_task sums a token (the same lanes, the same horizontal
 * add, the same scalar tail), so a row gets the same bits at one token as
 * in a batched step (ROADMAP 3.18), without that task's four accumulators
 * all working on the one token. Rows go in groups of BF16_ONE_ROWS; a last
 * group of fewer runs them one at a time. */
static void matmul_bf16_one_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const ParallelMatmulBF16TokArgs *a = (const ParallelMatmulBF16TokArgs *)arg;
    const int n = a->n;
    const float *x = a->x;
    for (int i0 = start; i0 < end; i0 += BF16_ONE_ROWS) {
        const int nr = end - i0 < BF16_ONE_ROWS ? end - i0 : BF16_ONE_ROWS;
        const tn_u16 *rows[BF16_ONE_ROWS];
        for (int r = 0; r < BF16_ONE_ROWS; r++)
            rows[r] = a->w + (size_t)(i0 + (r < nr ? r : 0)) * n;
        float sum[BF16_ONE_ROWS] = { 0 };
        int j = 0;
#if TN_HAS_AVX512
        __m512 acc[BF16_ONE_ROWS];
        for (int r = 0; r < BF16_ONE_ROWS; r++) acc[r] = _mm512_setzero_ps();
        for (; j + 15 < n; j += 16) {
            const __m512 xv = _mm512_loadu_ps(&x[j]);
            for (int r = 0; r < BF16_ONE_ROWS; r++)
                bf16_one_prefetch(rows[r] + j, n);
            for (int r = 0; r < BF16_ONE_ROWS; r++)
                acc[r] = _mm512_fmadd_ps(_mm512_castsi512_ps(_mm512_slli_epi32(
                    _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)&rows[r][j])), 16)),
                    xv, acc[r]);
        }
        for (int r = 0; r < BF16_ONE_ROWS; r++) sum[r] = _mm512_reduce_add_ps(acc[r]);
#elif TN_HAS_AVX2
        __m256 acc[BF16_ONE_ROWS];
        for (int r = 0; r < BF16_ONE_ROWS; r++) acc[r] = _mm256_setzero_ps();
        for (; j + 7 < n; j += 8) {
            const __m256 xv = _mm256_loadu_ps(&x[j]);
            for (int r = 0; r < BF16_ONE_ROWS; r++)
                bf16_one_prefetch(rows[r] + j, n);
            for (int r = 0; r < BF16_ONE_ROWS; r++)
                acc[r] = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(
                    _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)&rows[r][j])), 16)),
                    xv, acc[r]);
        }
        for (int r = 0; r < BF16_ONE_ROWS; r++) {
            __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(acc[r]),
                                   _mm256_extractf128_ps(acc[r], 1));
            s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
            sum[r] = _mm_cvtss_f32(_mm_add_ss(s4, _mm_movehdup_ps(s4)));
        }
#elif TN_HAS_NEON
        float32x4_t c0[BF16_ONE_ROWS], c1[BF16_ONE_ROWS], c2[BF16_ONE_ROWS], c3[BF16_ONE_ROWS];
        for (int r = 0; r < BF16_ONE_ROWS; r++) c0[r] = c1[r] = c2[r] = c3[r] = vdupq_n_f32(0.0f);
        for (; j + 15 < n; j += 16) {
            const float32x4_t x0 = vld1q_f32(&x[j]), x1 = vld1q_f32(&x[j + 4]);
            const float32x4_t x2 = vld1q_f32(&x[j + 8]), x3 = vld1q_f32(&x[j + 12]);
            for (int r = 0; r < BF16_ONE_ROWS; r++)
                bf16_one_prefetch(rows[r] + j, n);
            for (int r = 0; r < BF16_ONE_ROWS; r++) {
                const uint16x8_t h0 = vld1q_u16(&rows[r][j]), h1 = vld1q_u16(&rows[r][j + 8]);
                c0[r] = vfmaq_f32(c0[r], bf16x4_f32(vget_low_u16(h0)), x0);
                c1[r] = vfmaq_f32(c1[r], bf16x4_f32(vget_high_u16(h0)), x1);
                c2[r] = vfmaq_f32(c2[r], bf16x4_f32(vget_low_u16(h1)), x2);
                c3[r] = vfmaq_f32(c3[r], bf16x4_f32(vget_high_u16(h1)), x3);
            }
        }
        for (; j + 3 < n; j += 4) {
            const float32x4_t xv = vld1q_f32(&x[j]);
            for (int r = 0; r < BF16_ONE_ROWS; r++)
                c0[r] = vfmaq_f32(c0[r], bf16x4_f32(vld1_u16(&rows[r][j])), xv);
        }
        for (int r = 0; r < BF16_ONE_ROWS; r++)
            sum[r] = vaddvq_f32(vaddq_f32(vaddq_f32(c0[r], c1[r]), vaddq_f32(c2[r], c3[r])));
#endif
        for (; j < n; j++)
            for (int r = 0; r < BF16_ONE_ROWS; r++) sum[r] += bf16_to_f32(rows[r][j]) * x[j];
        for (int r = 0; r < nr; r++) a->out[i0 + r] = sum[r];
    }
}

void parallel_matmul_bf16_tokens(float *out, const float *x, const tn_u16 *w,
                                 int n, int d, int n_tokens, ThreadPool *tp) {
    ParallelMatmulBF16TokArgs args = { out, x, w, n, d, n_tokens };
    tn_task_fn task = n_tokens == 1 ? matmul_bf16_one_task : matmul_bf16_tokens_task;
    if (!tp) { task(&args, 0, 0, d); return; }
    threadpool_dispatch(tp, task, &args, d);
}

/* ── INT8 classifier matmul ─────────────────────────────────────────────────
 *
 * Block-wise INT8 weights: TN_CLS_QUANT_BLOCK-element blocks, each with its
 * own float scale (weights_build_classifier_quant, weights.c).
 * out[i] = sum_b (sum_{j in block b} w[i*n+j] * x[j]) * scales[i*n_blocks+b]
 *
 * Reads 1 byte per weight vs 2 bytes for BF16, halving the 656 MB LM head
 * bandwidth to 328 MB.
 *
 * 2026-07-31: switched from one scale per row to one scale per
 * TN_CLS_QUANT_BLOCK-element block (see weights.h/weights.c — a real
 * quantization-quality gap reported in GitHub issue #27). This drops the
 * VNNI dpbusds fast path: its bias correction (true_dot = dpbusds_result -
 * 128*sum_qx) is only valid when one scale applies to the WHOLE row's raw
 * dot product, which no longer holds once every block has its own scale.
 * The portable FMA path below (previously the fallback) is now the only
 * path, applied per block instead of per row — see docs/ai/mistakes.md for
 * the measured throughput tradeoff.
 *
 * SIMD strategy per block: load up to TN_CLS_QUANT_BLOCK INT8 values,
 * sign-extend to 32-bit, convert to float32, then FMA with activations.
 */

typedef struct {
    float       *out;
    const float *x;
    const tn_u8 *w;        /* unsigned uint8 weights (original + 128 bias) */
    const float *scales;    /* d * n_blocks block scales */
    int n, d, n_blocks;
} ParallelMatmulI8Args;

/* Tokens per tile of the classifier's batched INT8 and INT4 tasks: each
 * weight slice is converted once for that many tokens (row 3-65). NEON has
 * 32 vector registers: two accumulators a token fit 8 tokens. */
#if TN_HAS_NEON
#define CLS_TOK_TILE 8
#else
#define CLS_TOK_TILE 4
#endif

/* MSVC has no always_inline. The block dots below inline into the tokens
 * tasks with a constant token count. */
#if defined(__GNUC__)
#define CLS_INLINE static inline __attribute__((always_inline))
#else
#define CLS_INLINE static inline
#endif

#if TN_HAS_AVX2 && !TN_HAS_AVX512
static inline float cls_hsum8(__m256 acc) {
    __m128 hi   = _mm256_extractf128_ps(acc, 1);
    __m128 lo   = _mm256_castps256_ps128(acc);
    __m128 sum4 = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(sum4);
    __m128 sum2 = _mm_add_ps(sum4, shuf);
    return _mm_cvtss_f32(_mm_add_ss(sum2, _mm_movehl_ps(sum2, sum2)));
}
#endif

#if TN_HAS_NEON
/* Eight weights stored with a +bias, as two float32x4_t (exact). */
static inline void cls_u8x8_f32(uint8x8_t u, uint8_t bias, float32x4_t *lo, float32x4_t *hi) {
    const int16x8_t s = vreinterpretq_s16_u16(vsubl_u8(u, vdup_n_u8(bias)));
    *lo = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s)));
    *hi = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s)));
}

/* Eight INT4 values (low nibble first) from p[0, 4), one to a byte. */
static inline uint8x8_t cls_i4x8(const tn_u8 *p) {
    tn_u32 packed4;
    memcpy(&packed4, p, 4);
    const uint8x8_t b = vreinterpret_u8_u32(vdup_n_u32(packed4));
    return vzip1_u8(vand_u8(b, vdup_n_u8(0x0F)), vshr_n_u8(b, 4));
}
#endif

typedef struct {
    float       *out;
    const float *x;          /* [n_tokens][n] */
    const tn_u8 *w;
    const float *scales;
    int n, d, n_blocks, n_tokens;
} ParallelMatmulClsTokArgs;

/* INT8 below AVX-512 only. With AVX-512, tn_matmul_i8_batch keeps its
 * widen + tn_vec_dot task, which is faster there than a block-order kernel
 * (one horizontal add per block); its bits differ from the one-row
 * kernel's (row 3-65). */
#if !TN_HAS_AVX512
/* The dot of one INT8 block, brow[0, len) stored with a +128 bias, with nt
 * tokens' slices bx[t], into val[t]: matmul_i8_task's steps for one block
 * (an 8-lane (AVX2) or two 4-lane (NEON) fused chains over whole slices
 * and their horizontal add, then the scalar tail), so a batched step gives
 * a token the bits it gets alone (ROADMAP 3.18, row 3-65). NB: a change to
 * matmul_i8_task's order must be made here too; test_i8_batch_matches_single
 * compares the two by bits. */
CLS_INLINE void i8_block_dots(const tn_u8 *brow, const float *const *bx, int nt, int len,
                              float *val) {
    int j = 0;
#if TN_HAS_AVX2
    __m256 acc[CLS_TOK_TILE];
    for (int t = 0; t < nt; t++) acc[t] = _mm256_setzero_ps();
    for (; j + 7 < len; j += 8) {
        __m128i u8_8  = _mm_loadl_epi64((const __m128i *)&brow[j]);
        __m256i u32_8 = _mm256_cvtepu8_epi32(u8_8);
        __m256i s32_8 = _mm256_sub_epi32(u32_8, _mm256_set1_epi32(128));
        __m256  wv    = _mm256_cvtepi32_ps(s32_8);
        for (int t = 0; t < nt; t++)
            acc[t] = _mm256_fmadd_ps(wv, _mm256_loadu_ps(&bx[t][j]), acc[t]);
    }
    for (int t = 0; t < nt; t++) val[t] = cls_hsum8(acc[t]);
#elif TN_HAS_NEON
    float32x4_t s0[CLS_TOK_TILE], s1[CLS_TOK_TILE];
    for (int t = 0; t < nt; t++) s0[t] = s1[t] = vdupq_n_f32(0.0f);
    for (; j + 7 < len; j += 8) {
        float32x4_t w0, w1;
        cls_u8x8_f32(vld1_u8(&brow[j]), 128, &w0, &w1);
        for (int t = 0; t < nt; t++) {
            s0[t] = vfmaq_f32(s0[t], w0, vld1q_f32(&bx[t][j]));
            s1[t] = vfmaq_f32(s1[t], w1, vld1q_f32(&bx[t][j + 4]));
        }
    }
    for (int t = 0; t < nt; t++) val[t] = vaddvq_f32(vaddq_f32(s0[t], s1[t]));
#else
    for (int t = 0; t < nt; t++) val[t] = 0.0f;
#endif
    for (; j < len; j++) {
        const float wv = (float)((int)brow[j] - 128);
        for (int t = 0; t < nt; t++) val[t] += wv * bx[t][j];
    }
}
#endif /* !TN_HAS_AVX512 */

static void matmul_i8_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const ParallelMatmulI8Args *a = (const ParallelMatmulI8Args *)arg;
    const int nb = a->n_blocks;

    for (int i = start; i < end; i++) {
        const tn_u8 *row = a->w + (size_t)i * a->n;
        const float *row_scales = a->scales + (size_t)i * nb;
        float total = 0.0f;

        for (int b = 0; b < nb; b++) {
            int blk_start = b * TN_CLS_QUANT_BLOCK;
            int blk_len = a->n - blk_start;
            if (blk_len > TN_CLS_QUANT_BLOCK) blk_len = TN_CLS_QUANT_BLOCK;
            const tn_u8 *brow = row + blk_start;
            const float *bx = a->x + blk_start;
            int j = 0;
            float val;

#if TN_HAS_AVX512
            __m512 acc512 = _mm512_setzero_ps();
            for (; j + 15 < blk_len; j += 16) {
                __m128i u8_16  = _mm_loadu_si128((const __m128i *)&brow[j]);
                __m512i u32_16 = _mm512_cvtepu8_epi32(u8_16);
                __m512i s32_16 = _mm512_sub_epi32(u32_16, _mm512_set1_epi32(128));
                __m512  wv     = _mm512_cvtepi32_ps(s32_16);
                __m512  xv     = _mm512_loadu_ps(&bx[j]);
                acc512 = _mm512_fmadd_ps(wv, xv, acc512);
            }
            val = _mm512_reduce_add_ps(acc512);
#elif TN_HAS_AVX2
            __m256 acc = _mm256_setzero_ps();
            for (; j + 7 < blk_len; j += 8) {
                __m128i u8_8  = _mm_loadl_epi64((const __m128i *)&brow[j]);
                __m256i u32_8 = _mm256_cvtepu8_epi32(u8_8);
                __m256i s32_8 = _mm256_sub_epi32(u32_8, _mm256_set1_epi32(128));
                __m256  wv    = _mm256_cvtepi32_ps(s32_8);
                __m256  xv    = _mm256_loadu_ps(&bx[j]);
                acc = _mm256_fmadd_ps(wv, xv, acc);
            }
            __m128 hi   = _mm256_extractf128_ps(acc, 1);
            __m128 lo   = _mm256_castps256_ps128(acc);
            __m128 sum4 = _mm_add_ps(lo, hi);
            __m128 shuf = _mm_movehdup_ps(sum4);
            __m128 sum2 = _mm_add_ps(sum4, shuf);
            val = _mm_cvtss_f32(_mm_add_ss(sum2, _mm_movehl_ps(sum2, sum2)));
#elif TN_HAS_NEON
            /* Two 4-lane fused chains over 8 columns a step, added and
             * reduced by vaddvq_f32. */
            float32x4_t s0 = vdupq_n_f32(0.0f), s1 = s0;
            for (; j + 7 < blk_len; j += 8) {
                float32x4_t w0, w1;
                cls_u8x8_f32(vld1_u8(&brow[j]), 128, &w0, &w1);
                s0 = vfmaq_f32(s0, w0, vld1q_f32(&bx[j]));
                s1 = vfmaq_f32(s1, w1, vld1q_f32(&bx[j + 4]));
            }
            val = vaddvq_f32(vaddq_f32(s0, s1));
#else
            val = 0.0f;
#endif
            for (; j < blk_len; j++) {
                val += (float)((int)brow[j] - 128) * bx[j];
            }
            total += val * row_scales[b];
        }
        a->out[i] = total;
    }
}

#if !TN_HAS_AVX512
/* Tokens [k0, k0 + nt) against row i: one tile. nt is a constant at each
 * call (matmul_i8_tokens_task), so the block dots unroll for it. */
CLS_INLINE void i8_tile(const ParallelMatmulClsTokArgs *a, int i, int k0, int nt) {
    const int nb = a->n_blocks;
    const tn_u8 *row = a->w + (size_t)i * a->n;
    const float *row_scales = a->scales + (size_t)i * nb;
    float total[CLS_TOK_TILE] = { 0 };
    for (int b = 0; b < nb; b++) {
        const int blk_start = b * TN_CLS_QUANT_BLOCK;
        int blk_len = a->n - blk_start;
        if (blk_len > TN_CLS_QUANT_BLOCK) blk_len = TN_CLS_QUANT_BLOCK;
        const float *bx[CLS_TOK_TILE];
        for (int t = 0; t < nt; t++) bx[t] = a->x + (size_t)(k0 + t) * a->n + blk_start;
        float val[CLS_TOK_TILE];
        i8_block_dots(row + blk_start, bx, nt, blk_len, val);
        for (int t = 0; t < nt; t++) total[t] += val[t] * row_scales[b];
    }
    for (int t = 0; t < nt; t++) a->out[(size_t)(k0 + t) * a->d + i] = total[t];
}

/* Rows [start, end) against every token, CLS_TOK_TILE tokens at a time,
 * then the rest as one tile of their count, each tile converting the row's
 * weights once. Each token's logit is matmul_i8_task's for that token,
 * whatever its tile. */
static void matmul_i8_tokens_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const ParallelMatmulClsTokArgs *a = (const ParallelMatmulClsTokArgs *)arg;
    const int nk = a->n_tokens;
    for (int i = start; i < end; i++) {
        int k0 = 0;
        for (; k0 + CLS_TOK_TILE <= nk; k0 += CLS_TOK_TILE) i8_tile(a, i, k0, CLS_TOK_TILE);
        /* A constant count at each call, so the block dots unroll for it. */
        switch (nk - k0) {
#if CLS_TOK_TILE > 4
        case 7: i8_tile(a, i, k0, 7); break;
        case 6: i8_tile(a, i, k0, 6); break;
        case 5: i8_tile(a, i, k0, 5); break;
        case 4: i8_tile(a, i, k0, 4); break;
#endif
        case 3: i8_tile(a, i, k0, 3); break;
        case 2: i8_tile(a, i, k0, 2); break;
        case 1: i8_tile(a, i, k0, 1); break;
        default: break;
        }
    }
}
#endif /* !TN_HAS_AVX512 */

/* ── INT4 classifier matmul ─────────────────────────────────────────────────
 *
 * INT4 packed weights: 2 values per byte (low nibble = w[2k], high = w[2k+1]).
 * Unsigned storage with +8 bias: signed value + 8 → [1, 15].
 * Block-wise scales (TN_CLS_QUANT_BLOCK elements/block) — same 2026-07-31
 * change and rationale as the INT8 matmul above (GitHub issue #27); the
 * VNNI dpbusds fast path was dropped for the same reason (its single
 * row-wide bias correction doesn't hold once every block has its own
 * scale) in favor of a portable per-block FMA path.
 */

typedef struct {
    float       *out;
    const float *x;
    const tn_u8 *w;        /* packed INT4 weights */
    const float *scales;    /* d * n_blocks block scales */
    int n, d, n_blocks;
} ParallelMatmulI4Args;

/* The dot of one INT4 block with nt tokens' slices bx[t], into val[t]:
 * brow holds the block's values two to a byte (low nibble first, +8 bias),
 * from an even column: matmul_i4_task's steps for one block, as
 * i8_block_dots holds matmul_i8_task's (test_i4_batch_matches_single). */
CLS_INLINE void i4_block_dots(const tn_u8 *brow, const float *const *bx, int nt, int len,
                              float *val) {
    int j = 0;
#if TN_HAS_AVX512
    __m512 acc[CLS_TOK_TILE];
    for (int t = 0; t < nt; t++) acc[t] = _mm512_setzero_ps();
    for (; j + 15 < len; j += 16) {
        __m128i packed8 = _mm_loadl_epi64((const __m128i *)(brow + j/2));
        __m128i mask4 = _mm_set1_epi8(0x0F);
        __m128i lo_8 = _mm_and_si128(packed8, mask4);
        __m128i hi_8 = _mm_and_si128(_mm_srli_epi16(packed8, 4), mask4);
        __m128i interleaved = _mm_unpacklo_epi8(lo_8, hi_8);
        __m512i u32_16 = _mm512_cvtepu8_epi32(interleaved);
        __m512i s32_16 = _mm512_sub_epi32(u32_16, _mm512_set1_epi32(8));
        __m512  wv     = _mm512_cvtepi32_ps(s32_16);
        for (int t = 0; t < nt; t++)
            acc[t] = _mm512_fmadd_ps(wv, _mm512_loadu_ps(&bx[t][j]), acc[t]);
    }
    for (int t = 0; t < nt; t++) val[t] = _mm512_reduce_add_ps(acc[t]);
#elif TN_HAS_AVX2
    __m256 acc[CLS_TOK_TILE];
    for (int t = 0; t < nt; t++) acc[t] = _mm256_setzero_ps();
    for (; j + 7 < len; j += 8) {
        /* Unpack 8 INT4 values from 4 packed bytes */
        tn_u32 packed4;
        memcpy(&packed4, brow + j/2, 4);
        __m128i packed8 = _mm_cvtsi32_si128((int)packed4);
        __m128i mask4 = _mm_set1_epi8(0x0F);
        __m128i lo_8 = _mm_and_si128(packed8, mask4);
        __m128i hi_8 = _mm_and_si128(_mm_srli_epi16(packed8, 4), mask4);
        __m128i interleaved = _mm_unpacklo_epi8(lo_8, hi_8); /* 8 uint4 as uint8 (low 8 bytes) */
        __m256i u32_8 = _mm256_cvtepu8_epi32(interleaved);
        __m256i s32_8 = _mm256_sub_epi32(u32_8, _mm256_set1_epi32(8));
        __m256  wv    = _mm256_cvtepi32_ps(s32_8);
        for (int t = 0; t < nt; t++)
            acc[t] = _mm256_fmadd_ps(wv, _mm256_loadu_ps(&bx[t][j]), acc[t]);
    }
    for (int t = 0; t < nt; t++) val[t] = cls_hsum8(acc[t]);
#elif TN_HAS_NEON
    float32x4_t s0[CLS_TOK_TILE], s1[CLS_TOK_TILE];
    for (int t = 0; t < nt; t++) s0[t] = s1[t] = vdupq_n_f32(0.0f);
    for (; j + 7 < len; j += 8) {
        float32x4_t w0, w1;
        cls_u8x8_f32(cls_i4x8(brow + j/2), 8, &w0, &w1);
        for (int t = 0; t < nt; t++) {
            s0[t] = vfmaq_f32(s0[t], w0, vld1q_f32(&bx[t][j]));
            s1[t] = vfmaq_f32(s1[t], w1, vld1q_f32(&bx[t][j + 4]));
        }
    }
    for (int t = 0; t < nt; t++) val[t] = vaddvq_f32(vaddq_f32(s0[t], s1[t]));
#else
    for (int t = 0; t < nt; t++) val[t] = 0.0f;
#endif
    for (; j < len; j++) {
        const int nibble = (j & 1) ? (brow[j / 2] >> 4) & 0x0F : brow[j / 2] & 0x0F;
        const float wv = (float)(nibble - 8);
        for (int t = 0; t < nt; t++) val[t] += wv * bx[t][j];
    }
}

static void matmul_i4_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const ParallelMatmulI4Args *a = (const ParallelMatmulI4Args *)arg;
    size_t row_bytes = ((size_t)a->n + 1) / 2;
    const int nb = a->n_blocks;

    for (int i = start; i < end; i++) {
        const tn_u8 *row = a->w + (size_t)i * row_bytes;
        const float *row_scales = a->scales + (size_t)i * nb;
        float total = 0.0f;

        for (int b = 0; b < nb; b++) {
            int blk_start = b * TN_CLS_QUANT_BLOCK;
            int blk_len = a->n - blk_start;
            if (blk_len > TN_CLS_QUANT_BLOCK) blk_len = TN_CLS_QUANT_BLOCK;
            const float *bx = a->x + blk_start;
            /* blk_start is always even (TN_CLS_QUANT_BLOCK=32), so
             * blk_start/2 lands exactly on a packed-byte boundary. */
            const tn_u8 *brow = row + blk_start / 2;
            (void)bx; (void)brow; /* read only by the SIMD paths */
            int j = 0;
            float val;

#if TN_HAS_AVX512
            __m512 acc512 = _mm512_setzero_ps();
            for (; j + 15 < blk_len; j += 16) {
                __m128i packed8 = _mm_loadl_epi64((const __m128i *)(brow + j/2));
                __m128i mask4 = _mm_set1_epi8(0x0F);
                __m128i lo_8 = _mm_and_si128(packed8, mask4);
                __m128i hi_8 = _mm_and_si128(_mm_srli_epi16(packed8, 4), mask4);
                __m128i interleaved = _mm_unpacklo_epi8(lo_8, hi_8);
                __m512i u32_16 = _mm512_cvtepu8_epi32(interleaved);
                __m512i s32_16 = _mm512_sub_epi32(u32_16, _mm512_set1_epi32(8));
                __m512  wv     = _mm512_cvtepi32_ps(s32_16);
                __m512  xv     = _mm512_loadu_ps(&bx[j]);
                acc512 = _mm512_fmadd_ps(wv, xv, acc512);
            }
            val = _mm512_reduce_add_ps(acc512);
#elif TN_HAS_AVX2
            __m256 acc = _mm256_setzero_ps();
            for (; j + 7 < blk_len; j += 8) {
                /* Unpack 8 INT4 values from 4 packed bytes */
                tn_u32 packed4;
                memcpy(&packed4, brow + j/2, 4);
                __m128i packed8 = _mm_cvtsi32_si128((int)packed4);
                __m128i mask4 = _mm_set1_epi8(0x0F);
                __m128i lo_8 = _mm_and_si128(packed8, mask4);
                __m128i hi_8 = _mm_and_si128(_mm_srli_epi16(packed8, 4), mask4);
                __m128i interleaved = _mm_unpacklo_epi8(lo_8, hi_8); /* 8 uint4 as uint8 (low 8 bytes) */
                __m256i u32_8 = _mm256_cvtepu8_epi32(interleaved);
                __m256i s32_8 = _mm256_sub_epi32(u32_8, _mm256_set1_epi32(8));
                __m256  wv    = _mm256_cvtepi32_ps(s32_8);
                __m256  xv    = _mm256_loadu_ps(&bx[j]);
                acc = _mm256_fmadd_ps(wv, xv, acc);
            }
            __m128 hi   = _mm256_extractf128_ps(acc, 1);
            __m128 lo   = _mm256_castps256_ps128(acc);
            __m128 sum4 = _mm_add_ps(lo, hi);
            __m128 shuf = _mm_movehdup_ps(sum4);
            __m128 sum2 = _mm_add_ps(sum4, shuf);
            val = _mm_cvtss_f32(_mm_add_ss(sum2, _mm_movehl_ps(sum2, sum2)));
#elif TN_HAS_NEON
            /* matmul_i8_task's NEON steps on eight values from four bytes. */
            float32x4_t s0 = vdupq_n_f32(0.0f), s1 = s0;
            for (; j + 7 < blk_len; j += 8) {
                float32x4_t w0, w1;
                cls_u8x8_f32(cls_i4x8(brow + j/2), 8, &w0, &w1);
                s0 = vfmaq_f32(s0, w0, vld1q_f32(&bx[j]));
                s1 = vfmaq_f32(s1, w1, vld1q_f32(&bx[j + 4]));
            }
            val = vaddvq_f32(vaddq_f32(s0, s1));
#else
            val = 0.0f;
#endif
            for (; j < blk_len; j++) {
                int abs_j = blk_start + j;
                int nibble;
                if (abs_j & 1) nibble = (row[abs_j/2] >> 4) & 0x0F;
                else nibble = row[abs_j/2] & 0x0F;
                val += (float)(nibble - 8) * a->x[abs_j];
            }
            total += val * row_scales[b];
        }
        a->out[i] = total;
    }
}

/* i8_tile for INT4 rows. */
CLS_INLINE void i4_tile(const ParallelMatmulClsTokArgs *a, int i, int k0, int nt) {
    const size_t row_bytes = ((size_t)a->n + 1) / 2;
    const int nb = a->n_blocks;
    const tn_u8 *row = a->w + (size_t)i * row_bytes;
    const float *row_scales = a->scales + (size_t)i * nb;
    float total[CLS_TOK_TILE] = { 0 };
    for (int b = 0; b < nb; b++) {
        const int blk_start = b * TN_CLS_QUANT_BLOCK;
        int blk_len = a->n - blk_start;
        if (blk_len > TN_CLS_QUANT_BLOCK) blk_len = TN_CLS_QUANT_BLOCK;
        const float *bx[CLS_TOK_TILE];
        for (int t = 0; t < nt; t++) bx[t] = a->x + (size_t)(k0 + t) * a->n + blk_start;
        float val[CLS_TOK_TILE];
        i4_block_dots(row + blk_start / 2, bx, nt, blk_len, val);
        for (int t = 0; t < nt; t++) total[t] += val[t] * row_scales[b];
    }
    for (int t = 0; t < nt; t++) a->out[(size_t)(k0 + t) * a->d + i] = total[t];
}

/* matmul_i8_tokens_task for INT4 rows. */
static void matmul_i4_tokens_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const ParallelMatmulClsTokArgs *a = (const ParallelMatmulClsTokArgs *)arg;
    const int nk = a->n_tokens;
    for (int i = start; i < end; i++) {
        int k0 = 0;
        for (; k0 + CLS_TOK_TILE <= nk; k0 += CLS_TOK_TILE) i4_tile(a, i, k0, CLS_TOK_TILE);
        switch (nk - k0) {
#if CLS_TOK_TILE > 4
        case 7: i4_tile(a, i, k0, 7); break;
        case 6: i4_tile(a, i, k0, 6); break;
        case 5: i4_tile(a, i, k0, 5); break;
        case 4: i4_tile(a, i, k0, 4); break;
#endif
        case 3: i4_tile(a, i, k0, 3); break;
        case 2: i4_tile(a, i, k0, 2); break;
        case 1: i4_tile(a, i, k0, 1); break;
        default: break;
        }
    }
}

void parallel_matmul_i4(float *out, const float *x, const tn_u8 *w,
                          const float *scales, int n, int d, ThreadPool *tp) {
    int n_blocks = (n + TN_CLS_QUANT_BLOCK - 1) / TN_CLS_QUANT_BLOCK;
    ParallelMatmulI4Args args = {
        .out = out, .x = x, .w = w, .scales = scales, .n = n, .d = d, .n_blocks = n_blocks,
    };

    if (!tp) {
        matmul_i4_task(&args, 0, 0, d);
        return;
    }

    threadpool_dispatch(tp, matmul_i4_task, &args, d);
}

void parallel_matmul_i8(float *out, const float *x, const tn_u8 *w,
                          const float *scales, int n, int d, ThreadPool *tp) {
    int n_blocks = (n + TN_CLS_QUANT_BLOCK - 1) / TN_CLS_QUANT_BLOCK;
    ParallelMatmulI8Args args = {
        .out = out, .x = x, .w = w, .scales = scales, .n = n, .d = d, .n_blocks = n_blocks,
    };

    if (!tp) {
        matmul_i8_task(&args, 0, 0, d);
        return;
    }

    threadpool_dispatch(tp, matmul_i8_task, &args, d);
}

int parallel_matmul_i8_tokens(float *out, const float *x, const tn_u8 *w, const float *scales,
                              int n, int d, int n_tokens, ThreadPool *tp) {
#if TN_HAS_AVX512
    (void)out; (void)x; (void)w; (void)scales; (void)n; (void)d; (void)n_tokens; (void)tp;
    return 0;
#else
    ParallelMatmulClsTokArgs args = {
        .out = out, .x = x, .w = w, .scales = scales, .n = n, .d = d,
        .n_blocks = (n + TN_CLS_QUANT_BLOCK - 1) / TN_CLS_QUANT_BLOCK, .n_tokens = n_tokens,
    };
    if (!tp) matmul_i8_tokens_task(&args, 0, 0, d);
    else threadpool_dispatch(tp, matmul_i8_tokens_task, &args, d);
    return 1;
#endif
}

void parallel_matmul_i4_tokens(float *out, const float *x, const tn_u8 *w, const float *scales,
                               int n, int d, int n_tokens, ThreadPool *tp) {
    ParallelMatmulClsTokArgs args = {
        .out = out, .x = x, .w = w, .scales = scales, .n = n, .d = d,
        .n_blocks = (n + TN_CLS_QUANT_BLOCK - 1) / TN_CLS_QUANT_BLOCK, .n_tokens = n_tokens,
    };
    if (!tp) { matmul_i4_tokens_task(&args, 0, 0, d); return; }
    threadpool_dispatch(tp, matmul_i4_tokens_task, &args, d);
}
