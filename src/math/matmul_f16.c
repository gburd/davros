/*
 * parallel_matmul_f16 — IEEE 754 F16 layer weight matmul.
 *
 * Reads F16 weights directly from mmap'd data (2 bytes/weight) and
 * converts to F32 on-the-fly during the dot product.  Halves bandwidth
 * vs the F32 path, matching llama.cpp's F16 inference bandwidth.
 *
 * SIMD strategy mirrors parallel_matmul_bf16 in parallel_matmul.c:
 *   AVX-512: 4 independent 16-wide F16->F32 accumulators + FMA, hardware rounding
 *   AVX2:    4 independent 8-wide F16->F32 accumulators via _mm256_cvtph_ps + FMA
 *   Scalar:  element-wise f16_to_f32 (same function as gguf_loader.c)
 *
 * Multi-accumulator rationale (2026-07-24, RCA vs llama.cpp): a single FMA
 * accumulator makes every iteration wait on the previous one's result
 * (~4-5 cycle FMA latency on typical x86, far longer than the FMA unit's
 * 1-cycle reciprocal throughput) -- latency-bound, not throughput-bound.
 * llama.cpp/ggml's ggml_vec_dot_f16 (ggml-cpu/vec.cpp) unrolls 4 independent
 * accumulators per SIMD width specifically to keep multiple FMAs in flight
 * and hide that latency; confirmed by reading its source
 * (GGML_F16_STEP=32/GGML_F16_EPR=8 on AVX2 => 4 accumulators) after a
 * reproducible ~13% single-thread (T=1, no thread-pool overhead) tok/s gap
 * against davros on SmolLM2-135M-Instruct F16 did not close under
 * repeated measurement -- see docs/ai/decision-log.md. This file now uses
 * the same 4-accumulator structure.
 *
 * Prefetch note: No software prefetch is used.  When the model is warm in
 * the OS page cache (standard after one warmup run), the hardware prefetcher
 * handles sequential within-row access correctly.  Adding even one
 * _mm_prefetch per row adds instruction overhead that hurts performance
 * for the small row widths in SmolLM2-class models (n=576, 72 FMA iters
 * per row), where the extra instruction dominates over any latency hiding.
 */

#include "math/matmul_f16.h"
#include "core/f16.h"
#include "math/cpu_features.h"
#include "math/matmul_rvv.h"
#include "threading/thread_pool.h"
#include "core/platform.h"
#include <stdint.h>
#include <string.h>

#if TN_HAS_AVX512 || TN_HAS_AVX2
#  include <immintrin.h>
#elif TN_HAS_NEON
#  include <arm_neon.h>
#endif

/* Scalar F16→F32 helper (mirrors f16_to_f32 in gguf_loader.c). */
static inline float f16_to_f32_scalar(uint16_t h) { return tn_f16_to_f32(h); }   /* core/f16.h */

typedef struct {
    float       *out;
    const float *x;
    const tn_u16 *w;
    int n, d;
    int rvv;            /* run tn_rvv_f16_rows (chosen on the dispatching thread) */
    TnF16RowDot dot;    /* tn_f16_row_dot() (likewise): each row through it, or NULL */
} MatmulF16Args;

/* x86 below AVX2 (the x86-64-v2 copy of make dist, a build on an Ivy
 * Bridge): Ivy Bridge and later have AVX and F16C without FMA, and the
 * scalar loop converts one half at a time, 4x slower there (2026-11-26).
 * This loop carries its ISA in a target attribute, so it is compiled into
 * the baseline build too and runs when the CPU has AVX and F16C: the AVX2
 * loop below with a multiply and an add in place of each FMA. */
#if !TN_HAS_AVX2 && TN_ARCH_X86 && (defined(__GNUC__) || defined(__clang__))
#  include <immintrin.h>
#  define F16_AVX 1
/* One F16 row against x: four 8-lane add-of-multiply chains over 32
 * columns, then one 8-lane chain, a horizontal add and a scalar tail.
 * tn_matmul_f16_batch runs it per token too (tn_f16_row_dot), so a row
 * gets these bits alone and in a batched step (row 3-61). */
__attribute__((target("avx,f16c")))
static float f16_dot_avx(const tn_u16 *row, const float *x, int n) {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = acc0, acc2 = acc0, acc3 = acc0;
    int j = 0;
    for (; j + 31 < n; j += 32) {
        const __m128i *h = (const __m128i *)&row[j];
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(h)),
                                                 _mm256_loadu_ps(&x[j])));
        acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(h + 1)),
                                                 _mm256_loadu_ps(&x[j + 8])));
        acc2 = _mm256_add_ps(acc2, _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(h + 2)),
                                                 _mm256_loadu_ps(&x[j + 16])));
        acc3 = _mm256_add_ps(acc3, _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(h + 3)),
                                                 _mm256_loadu_ps(&x[j + 24])));
    }
    __m256 acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    for (; j + 7 < n; j += 8)
        acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_cvtph_ps(
                                 _mm_loadu_si128((const __m128i *)&row[j])),
                                 _mm256_loadu_ps(&x[j])));
    __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    float val = _mm_cvtss_f32(_mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1)));
    for (; j < n; j++) val += f16_to_f32_scalar(row[j]) * x[j];
    return val;
}
#else
#  define F16_AVX 0
#endif

TnF16RowDot tn_f16_row_dot(void) {
#if F16_AVX
    if (tn_cpu_features_detect()->avx_f16c && !tn_cpu_force_scalar()) return f16_dot_avx;
#endif
    return NULL;
}

static void matmul_f16_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    MatmulF16Args *a = (MatmulF16Args *)arg;

#if TN_HAS_AVX512
    /*
     * AVX-512: 4 independent 16-wide F16→F32 accumulators + FMA (64 elements
     * per outer iteration), then a single-accumulator 16-wide loop for the
     * remainder. _mm512_cvtph_ps uses hardware IEEE 754 rounding — correct
     * for F16.
     */
    for (int i = start; i < end; i++) {
        const tn_u16 *row = a->w + (size_t)i * a->n;

        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        __m512 acc2 = _mm512_setzero_ps();
        __m512 acc3 = _mm512_setzero_ps();
        int j = 0;
        for (; j + 63 < a->n; j += 64) {
            acc0 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)&row[j])),
                                    _mm512_loadu_ps(&a->x[j]), acc0);
            acc1 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)&row[j + 16])),
                                    _mm512_loadu_ps(&a->x[j + 16]), acc1);
            acc2 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)&row[j + 32])),
                                    _mm512_loadu_ps(&a->x[j + 32]), acc2);
            acc3 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)&row[j + 48])),
                                    _mm512_loadu_ps(&a->x[j + 48]), acc3);
        }
        __m512 acc = _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3));
        for (; j + 15 < a->n; j += 16) {
            __m256i f16_16 = _mm256_loadu_si256((const __m256i *)&row[j]);
            __m512  wv     = _mm512_cvtph_ps(f16_16);
            __m512  xv     = _mm512_loadu_ps(&a->x[j]);
            acc = _mm512_fmadd_ps(wv, xv, acc);
        }
        float val = _mm512_reduce_add_ps(acc);
        /* AVX2 tail (8-wide) */
        if (j + 7 < a->n) {
            __m128i f16_8 = _mm_loadu_si128((const __m128i *)&row[j]);
            __m256  wv8   = _mm256_cvtph_ps(f16_8);
            __m256  xv8   = _mm256_loadu_ps(&a->x[j]);
            __m256  p8    = _mm256_mul_ps(wv8, xv8);
            __m128  h = _mm256_extractf128_ps(p8, 1), l = _mm256_castps256_ps128(p8);
            __m128  s4 = _mm_add_ps(l, h);
            __m128  sh = _mm_movehdup_ps(s4);
            __m128  sums = _mm_add_ps(s4, sh);
            val += _mm_cvtss_f32(_mm_add_ss(sums, _mm_movehl_ps(sh, sums)));
            j += 8;
        }
        for (; j < a->n; j++) {
            val += f16_to_f32_scalar(row[j]) * a->x[j];
        }
        a->out[i] = val;
    }

#elif TN_HAS_AVX2
    /*
     * AVX2: 4 independent 8-wide F16→F32 accumulators + FMA (32 elements per
     * outer iteration — matches llama.cpp/ggml's GGML_F16_STEP=32/EPR=8
     * layout on this same ISA), then a single-accumulator 8-wide loop for
     * the remainder. _mm256_cvtph_ps is available as F16C extension (present
     * on all AVX2 CPUs that support F16C; we guard on TN_HAS_AVX2 as a proxy
     * — if the target doesn't have F16C the scalar fallback below is
     * always safe).
     */
    for (int i = start; i < end; i++) {
        const tn_u16 *row = a->w + (size_t)i * a->n;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();
        int j = 0;
        for (; j + 31 < a->n; j += 32) {
            acc0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&row[j])),
                                    _mm256_loadu_ps(&a->x[j]), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&row[j + 8])),
                                    _mm256_loadu_ps(&a->x[j + 8]), acc1);
            acc2 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&row[j + 16])),
                                    _mm256_loadu_ps(&a->x[j + 16]), acc2);
            acc3 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&row[j + 24])),
                                    _mm256_loadu_ps(&a->x[j + 24]), acc3);
        }
        __m256 acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        for (; j + 7 < a->n; j += 8) {
            __m128i f16_8 = _mm_loadu_si128((const __m128i *)&row[j]);
            __m256  wv    = _mm256_cvtph_ps(f16_8);
            __m256  xv    = _mm256_loadu_ps(&a->x[j]);
            acc = _mm256_fmadd_ps(wv, xv, acc);
        }
        __m128 hi   = _mm256_extractf128_ps(acc, 1);
        __m128 lo   = _mm256_castps256_ps128(acc);
        __m128 sum4 = _mm_add_ps(lo, hi);
        __m128 shuf = _mm_movehdup_ps(sum4);
        __m128 sum2 = _mm_add_ps(sum4, shuf);
        float  val  = _mm_cvtss_f32(_mm_add_ss(sum2, _mm_movehl_ps(sum2, sum2)));
        for (; j < a->n; j++) {
            val += f16_to_f32_scalar(row[j]) * a->x[j];
        }
        a->out[i] = val;
    }

#elif TN_HAS_NEON
    /* NEON (2026-11-20): the AVX2 layout with 4-wide vectors: four
     * independent accumulators over 16 elements (fcvtl widens the halves),
     * then a 4-wide loop and a scalar tail. */
    for (int i = start; i < end; i++) {
        const tn_u16 *row = a->w + (size_t)i * a->n;
        float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = acc0, acc2 = acc0, acc3 = acc0;
        int j = 0;
        for (; j + 16 <= a->n; j += 16) {
            const float16x8_t h0 = vreinterpretq_f16_u16(vld1q_u16(&row[j]));
            const float16x8_t h1 = vreinterpretq_f16_u16(vld1q_u16(&row[j + 8]));
            acc0 = vfmaq_f32(acc0, vcvt_f32_f16(vget_low_f16(h0)), vld1q_f32(&a->x[j]));
            acc1 = vfmaq_f32(acc1, vcvt_high_f32_f16(h0), vld1q_f32(&a->x[j + 4]));
            acc2 = vfmaq_f32(acc2, vcvt_f32_f16(vget_low_f16(h1)), vld1q_f32(&a->x[j + 8]));
            acc3 = vfmaq_f32(acc3, vcvt_high_f32_f16(h1), vld1q_f32(&a->x[j + 12]));
        }
        float32x4_t acc = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
        for (; j + 4 <= a->n; j += 4)
            acc = vfmaq_f32(acc, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(&row[j]))),
                            vld1q_f32(&a->x[j]));
        float val = vaddvq_f32(acc);
        for (; j < a->n; j++) val += f16_to_f32_scalar(row[j]) * a->x[j];
        a->out[i] = val;
    }

#else
#  if TN_ARCH_RISCV
    if (a->rvv) { tn_rvv_f16_rows(a->out, a->x, a->w, a->n, start, end); return; }
#  endif
    if (a->dot) {
        for (int i = start; i < end; i++) a->out[i] = a->dot(a->w + (size_t)i * a->n, a->x, a->n);
        return;
    }
    /* Scalar fallback */
    for (int i = start; i < end; i++) {
        const tn_u16 *row = a->w + (size_t)i * a->n;
        float acc = 0.0f;
        for (int j = 0; j < a->n; j++) {
            acc += f16_to_f32_scalar(row[j]) * a->x[j];
        }
        a->out[i] = acc;
    }
#endif
}

void parallel_matmul_f16(float *out, const float *x, const tn_u16 *w,
                          int n, int d, ThreadPool *tp) {
    MatmulF16Args args = { .out = out, .x = x, .w = w, .n = n, .d = d,
                           .rvv = tn_cpu_use_rvv() && tn_cpu_features_detect()->rvv_zvfhmin,
                           .dot = tn_f16_row_dot() };
#if TN_ARCH_RISCV
    args.rvv = args.rvv && tn_rvv_has_f16();
#endif
    if (!tp) {
        matmul_f16_task(&args, 0, 0, d);
        return;
    }
    threadpool_dispatch(tp, matmul_f16_task, &args, d);
}
