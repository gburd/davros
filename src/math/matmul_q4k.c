/*
 * parallel_matmul_q4k — fused Q4_K × Q8K-activation matmul (gemv).
 *
 * Activations are pre-quantized to Q8K (int8 + bsums) once per forward call.
 * The inner kernel uses _mm256_maddubs_epi16 (AVX2) or _mm256_dpbusds_epi32
 * (AVX-512 VNNI) for integer dot products, 3× lower bandwidth than F32 path.
 *
 * Q4_K super-block layout (144 bytes, 256 elements):
 *   [d:     fp16 (2 bytes)] — super-block scale
 *   [dmin:  fp16 (2 bytes)] — super-block min
 *   [sc12: 12 bytes]        — 8 sub-blocks × packed (6-bit scale + 6-bit min)
 *   [qs:  128 bytes]        — 256 × 4-bit values, packed 2/byte
 *
 * Group layout (g = 0..3, each covers 64 elements):
 *   lo 32: low  nibbles of qs[g*32 .. g*32+31], scale=sc[2g],   min=mn[2g]
 *   hi 32: high nibbles of qs[g*32 .. g*32+31], scale=sc[2g+1], min=mn[2g+1]
 *
 * Q8K activation block (292 bytes, 256 elements):
 *   [d:      f32 (4 bytes)]  — activation scale = abs_max / 127
 *   [qs:     int8[256]]      — quantized activations
 *   [bsums:  int16[16]]      — bsums[j] = sum(qs[j*16 .. j*16+15])
 *
 * Dot product formula (per superblock b):
 *   dot_b  = d_a * (d_w * int_dot - dmin_w * int_min)
 *   int_dot = sum_g[ sc[2g] * sum(lo_nibbles[g] * qs_lo[g])
 *                  + sc[2g+1] * sum(hi_nibbles[g] * qs_hi[g]) ]
 *   int_min = sum_j(mn[j] * (bsums[2j] + bsums[2j+1]))  for j=0..7
 */

#include "math/matmul_q4k.h"
#include "threading/thread_pool.h"
#include "core/platform.h"
#include "math/cpu_features.h"
#include "math/matmul_rvv.h"
#include "memory/thread_buf.h"
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if TN_HAS_AVX2 || TN_HAS_AVX512
#  include <immintrin.h>
#endif
#include "math/neon_dot.h"
#include "math/act_rows.h"
/* TN_PREFETCH_T1 is defined in core/platform.h (included above via matmul_q4k.h).
 * Uses __builtin_prefetch for portability across x86 and ARM (macOS M-series). */

/* ── Q4_K constants ────────────────────────────────────────────────────────── */
#define Q4K_SUPER   256
#define Q4K_NSUB    8
#define Q4K_BYTES   144

/* Q8K_BLOCK mirrors TN_Q8K_BLOCK from the header — kept local for clarity */
#define Q8K_BLOCK   256

/* ── Q8K activation buffer, one per dispatching thread (memory/thread_buf.h) ── */
static TN_THREAD_LOCAL TnThreadBuf s_q8k;

static TnQ8KActBlock *q8k_buf_ensure(int n_blocks) {
    return (TnQ8KActBlock *)tn_thread_buf(&s_q8k, (size_t)n_blocks * sizeof(TnQ8KActBlock));
}

/* ── Scalar F16→F32 helper (the NEON path converts with tn_neon_f16_to_f32) ── */
#if TN_HAS_AVX2 || !TN_HAS_NEON
static inline float q4k_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 0x1f;
    uint32_t bits;
    if (exp == 0) {
        uint32_t m = (uint32_t)(h & 0x3ff);
        if (m == 0) return 0.0f;
        int e_adj = 0;
        while ((m & 0x400u) == 0) { m <<= 1; e_adj++; }
        bits = sign | ((uint32_t)(113 - e_adj) << 23) | ((m & 0x3ffu) << 13);
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | ((uint32_t)(h & 0x3ff) << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | ((uint32_t)(h & 0x3ff) << 13);
    }
    float f; memcpy(&f, &bits, 4); return f;
}
#endif

/* ── Decode 8 raw integer (scale, min) pairs from sc12[12] ──────────────────── *
 * Only used by dot_q4k_row_q8k's scalar (no-SIMD) fallback below — the AVX2
 * path decodes scales inline via bit ops instead (see that function's own
 * comment), so this is compiled out on AVX2 builds to avoid an unused-
 * function warning there. */
#if !TN_HAS_AVX2
static inline void q4k_decode_scales_raw(const uint8_t *sc12,
                                          uint8_t *raw_sc, uint8_t *raw_mn) {
    for (int j = 0; j < Q4K_NSUB; j++) {
        uint8_t sc, m;
        if (j < 4) {
            sc = sc12[j]     & 63;
            m  = sc12[j + 4] & 63;
        } else {
            int k = j - 4;
            sc = (sc12[k + 8] & 0x0F) | ((sc12[k]     >> 6) << 4);
            m  = (sc12[k + 8] >>    4) | ((sc12[k + 4] >> 6) << 4);
        }
        raw_sc[j] = sc;
        raw_mn[j] = m;
    }
}
#endif /* !TN_HAS_AVX2 */

/* ── Quantize float activation → Q8K blocks (one per 256 elements) ──────────── */
static void quantize_to_q8k(TnQ8KActBlock *out, const float *x, int n_blocks) {
#if TN_HAS_AVX2
    for (int b = 0; b < n_blocks; b++) {
        const float *xb = x + (size_t)b * Q8K_BLOCK;
        TnQ8KActBlock *ob = out + b;

        /* Pass 1: find abs max over 256 floats using AVX2 */
        __m256 vmax = _mm256_setzero_ps();
        const __m256 sign_mask = _mm256_set1_ps(-0.0f);
        for (int i = 0; i < 256; i += 8) {
            __m256 v = _mm256_loadu_ps(xb + i);
            vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign_mask, v));
        }
        /* Horizontal max of 8 lanes */
        __m128 hi4  = _mm256_extractf128_ps(vmax, 1);
        __m128 lo4  = _mm256_castps256_ps128(vmax);
        __m128 m4   = _mm_max_ps(lo4, hi4);
        __m128 m2   = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        __m128 m1   = _mm_max_ss(m2, _mm_movehdup_ps(m2));
        float abs_max = _mm_cvtss_f32(m1);

        if (abs_max == 0.0f) {
            ob->d = 0.0f;
            memset(ob->qs, 0, 256);
            memset(ob->bsums, 0, 32);
            continue;
        }

        ob->d = abs_max / 127.0f;
        float inv = 127.0f / abs_max;

        /* Pass 2: quantize + compute bsums[16] (each bsum covers 16 elements) */
        __m256 vscale   = _mm256_set1_ps(inv);
        __m256 vpos127  = _mm256_set1_ps( 127.0f);
        __m256 vneg127  = _mm256_set1_ps(-127.0f);

        for (int j = 0; j < 16; j++) {
            /* Quantize 16 elements */
            const float *xj = xb + j * 16;
            int8_t *qj = ob->qs + j * 16;

            __m256 v0 = _mm256_mul_ps(_mm256_loadu_ps(xj),     vscale);
            __m256 v1 = _mm256_mul_ps(_mm256_loadu_ps(xj + 8), vscale);
            v0 = _mm256_min_ps(_mm256_max_ps(v0, vneg127), vpos127);
            v1 = _mm256_min_ps(_mm256_max_ps(v1, vneg127), vpos127);

            /* float → int32 (round-to-nearest, matches llama.cpp) → pack to int8 */
            v0 = _mm256_round_ps(v0, _MM_ROUND_NEAREST);
            v1 = _mm256_round_ps(v1, _MM_ROUND_NEAREST);
            __m256i i32_0 = _mm256_cvtps_epi32(v0);
            __m256i i32_1 = _mm256_cvtps_epi32(v1);
            __m128i lo0 = _mm256_castsi256_si128(i32_0);
            __m128i hi0 = _mm256_extracti128_si256(i32_0, 1);
            __m128i lo1 = _mm256_castsi256_si128(i32_1);
            __m128i hi1 = _mm256_extracti128_si256(i32_1, 1);
            __m128i i16_0 = _mm_packs_epi32(lo0, hi0);  /* 8 int16 */
            __m128i i16_1 = _mm_packs_epi32(lo1, hi1);  /* 8 int16 */
            __m128i i8_16 = _mm_packs_epi16(i16_0, i16_1); /* 16 int8 */
            _mm_storeu_si128((__m128i *)qj, i8_16);

            /* Compute bsum[j] = sum of 16 int8 values */
            __m128i sum16 = _mm_add_epi16(i16_0, i16_1); /* 8 int16 sums */
            /* Hadd twice: 8→4→2 */
            sum16 = _mm_hadd_epi16(sum16, _mm_setzero_si128());
            sum16 = _mm_hadd_epi16(sum16, _mm_setzero_si128());
            sum16 = _mm_hadd_epi16(sum16, _mm_setzero_si128());
            ob->bsums[j] = (int16_t)_mm_extract_epi16(sum16, 0);
        }
    }
#elif TN_HAS_NEON
    /* The scalar path below, four lanes at a time (2026-11-29): the same
     * abs max, d and inv, and vcvtnq rounds to nearest even as nearbyintf
     * does in the default rounding mode, so every byte and bsum is the
     * scalar path's. It was a quarter of a Q4_K prompt GEMM on aarch64. */
    for (int b = 0; b < n_blocks; b++) {
        const float *xb = x + (size_t)b * Q8K_BLOCK;
        TnQ8KActBlock *ob = out + b;
        float32x4_t vmax = vdupq_n_f32(0.0f);
        for (int i = 0; i < 256; i += 4) vmax = vmaxnmq_f32(vmax, vabsq_f32(vld1q_f32(xb + i)));
        /* maxnm skips a NaN, as the scalar compare does. */
        const float abs_max = vmaxnmvq_f32(vmax);
        if (abs_max == 0.0f) {
            ob->d = 0.0f;
            memset(ob->qs, 0, 256);
            memset(ob->bsums, 0, 32);
            continue;
        }
        ob->d = abs_max / 127.0f;
        const float32x4_t inv = vdupq_n_f32(127.0f / abs_max);
        const float32x4_t hi = vdupq_n_f32(127.0f), lo = vdupq_n_f32(-127.0f);
        for (int j = 0; j < 16; j++) {
            int32x4_t q[4];
            for (int k = 0; k < 4; k++) {
                float32x4_t v = vmulq_f32(vld1q_f32(xb + j * 16 + 4 * k), inv);
                q[k] = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(v, lo), hi));
            }
            const int16x8_t h0 = vcombine_s16(vmovn_s32(q[0]), vmovn_s32(q[1]));
            const int16x8_t h1 = vcombine_s16(vmovn_s32(q[2]), vmovn_s32(q[3]));
            vst1q_s8(ob->qs + j * 16, vcombine_s8(vmovn_s16(h0), vmovn_s16(h1)));
            ob->bsums[j] = (int16_t)vaddvq_s16(vaddq_s16(h0, h1));
        }
    }
#else
    /* Scalar fallback */
    for (int b = 0; b < n_blocks; b++) {
        const float *xb = x + (size_t)b * Q8K_BLOCK;
        TnQ8KActBlock *ob = out + b;

        float abs_max = 0.0f;
        for (int i = 0; i < 256; i++) {
            float a = xb[i] < 0 ? -xb[i] : xb[i];
            if (a > abs_max) abs_max = a;
        }
        if (abs_max == 0.0f) {
            ob->d = 0.0f;
            memset(ob->qs, 0, 256);
            memset(ob->bsums, 0, 32);
            continue;
        }
        ob->d = abs_max / 127.0f;
        float inv = 127.0f / abs_max;

        for (int j = 0; j < 16; j++) {
            int16_t bsum = 0;
            for (int k = 0; k < 16; k++) {
                float v = xb[j * 16 + k] * inv;
                if (v >  127.0f) v =  127.0f;
                if (v < -127.0f) v = -127.0f;
                int8_t q = (int8_t)(int)nearbyintf(v); /* round-to-nearest, matches llama.cpp */
                ob->qs[j * 16 + k] = q;
                bsum += q;
            }
            ob->bsums[j] = bsum;
        }
    }
#endif
}

/* ── llama.cpp-style scale shuffle table for Q4K ────────────────────────────── */
/*
 * get_scale_shuffle_k4(i): returns a 256-bit shuffle mask that broadcasts
 * scales[i] (int16) to all 16 positions of a __m256i.
 * Each entry covers 32 bytes. For i=0: {0,1,0,1,...,0,1} → scales[0] broadcast.
 * Used instead of 8 × _mm256_set1_epi16 per superblock to avoid register pressure
 * and scalar-to-SIMD bypass penalties. Identical to llama.cpp's get_scale_shuffle_k4.
 */
#if TN_HAS_AVX2
static inline __m256i q4k_scale_shuffle(int i) {
    static const uint8_t k_shuf[256] = {
         0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
         2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
         4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
         6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
         8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
        10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
        12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,
        14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15
    };
    return _mm256_loadu_si256((const __m256i *)k_shuf + i);
}

/* A block's float steps, those of the x8 form's kernels (gemv8_q4k_x8_q8k in
 * matmul_q4k_x8.c): the block's int32 sum (sumi's lanes added up) and its
 * mins' sum (prod_min's lanes) are each converted once, then
 * acc[0] = fma(sum, d_w * d_a, acc[0]) and acc[2] = fma(mins, dmin_w * d_a,
 * acc[2]); the row's dot is acc[0] - acc[2] (q4k_row_result). dw is
 * q4k_block_scales(d_w, dmin_w).
 * NB: this must stay the x8 kernels' arithmetic. A GGUF row then gives the
 * bits its x8 repack gives, so which form a load keeps (the room for the
 * copies, --expert-stream) changes speed and never a result;
 * test_q4k_x8_matmul and test_moe_experts hold the two forms to each other.
 * The CUDA module's copy of these steps (hx_q4k_row() in cuda/cu_hotexp.cu)
 * must change with them, or the GPU refuses its expert cache at create. */
static inline __m128 q4k_block_scales(float d_w, float dmin_w) {
    return _mm_setr_ps(d_w, d_w, dmin_w, dmin_w);
}

static inline __m128 q4k_block_acc(__m128 acc, __m256i sumi, __m128i prod_min, __m128 dw,
                                   float d_a) {
    const __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(sumi),
                                     _mm256_extracti128_si256(sumi, 1));
    const __m128i h = _mm_hadd_epi32(s4, prod_min);   /* sum's two halves, mins' two */
    const __m128i t = _mm_add_epi32(h, _mm_shuffle_epi32(h, 0xB1));   /* sum x2, mins x2 */
    return _mm_fmadd_ps(_mm_cvtepi32_ps(t), _mm_mul_ps(dw, _mm_set1_ps(d_a)), acc);
}

static inline float q4k_row_result(__m128 acc) {
    return _mm_cvtss_f32(_mm_sub_ss(acc, _mm_movehl_ps(acc, acc)));
}

/* q4k_block_acc for four activation vectors of one row at once (the multi
 * dots): lane t of s and m holds vector t's two accumulators. sm and pm are
 * the four vectors' sumi and prod_min (zeros for a vector the call does not
 * have), da their activation scales. The lanes' int32 sums are exact in any
 * order, so the four are reduced together; a vector whose scale is 0 keeps
 * its accumulators, as the single dot skips such a block. Per lane the
 * float steps are q4k_block_acc's, so each result has the single dot's bits. */
typedef struct { __m128 s, m; } Q4kAcc4;

static inline Q4kAcc4 q4k_block_acc4(Q4kAcc4 acc, const __m256i sm[4], const __m128i pm[4],
                                     __m128 da, float d_w, float dmin_w) {
    const __m256i h = _mm256_hadd_epi32(_mm256_hadd_epi32(sm[0], sm[1]),
                                        _mm256_hadd_epi32(sm[2], sm[3]));
    const __m128i tot = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
    const __m128i mt = _mm_hadd_epi32(_mm_hadd_epi32(pm[0], pm[1]), _mm_hadd_epi32(pm[2], pm[3]));
    const __m128 on = _mm_cmpneq_ps(da, _mm_setzero_ps());
    const __m128 s = _mm_fmadd_ps(_mm_cvtepi32_ps(tot), _mm_mul_ps(_mm_set1_ps(d_w), da), acc.s);
    const __m128 m = _mm_fmadd_ps(_mm_cvtepi32_ps(mt), _mm_mul_ps(_mm_set1_ps(dmin_w), da), acc.m);
    acc.s = _mm_blendv_ps(acc.s, s, on);
    acc.m = _mm_blendv_ps(acc.m, m, on);
    return acc;
}

/* Step 3 of the multi dots: block b's mins and float steps for the nt
 * vectors of acts, four at a time, from their sumi. */
#define Q4K_MULTI_STEP3(acc, sumi, mins, acts, b, nt, d_w, dmin_w)                              \
    for (int g_ = 0; g_ < (nt); g_ += 4) {                                                      \
        __m256i sm_[4];                                                                         \
        __m128i pm_[4];                                                                         \
        float da_[4];                                                                           \
        for (int k_ = 0; k_ < 4; k_++) {                                                        \
            sm_[k_] = _mm256_setzero_si256();                                                   \
            pm_[k_] = _mm_setzero_si128();                                                      \
            da_[k_] = 0.0f;                                                                     \
            if (g_ + k_ >= (nt)) continue;                                                      \
            const TnQ8KActBlock *act_ = (acts)[g_ + k_] + (b);                                  \
            const __m256i q8sums_ = _mm256_loadu_si256((const __m256i *)act_->bsums);           \
            const __m128i q8s_ = _mm_hadd_epi16(_mm256_castsi256_si128(q8sums_),                \
                                                _mm256_extracti128_si256(q8sums_, 1));          \
            pm_[k_] = _mm_madd_epi16((mins), q8s_);                                             \
            sm_[k_] = (sumi)[g_ + k_];                                                          \
            da_[k_] = act_->d;                                                                  \
        }                                                                                       \
        (acc)[g_ / 4] = q4k_block_acc4((acc)[g_ / 4], sm_, pm_,                                 \
                                       _mm_setr_ps(da_[0], da_[1], da_[2], da_[3]), (d_w),      \
                                       (dmin_w));                                               \
    }

/* The multi dots' results: out[t] for t < nt from the accumulators. */
#define Q4K_MULTI_RESULT(acc, nt, out)                                                          \
    for (int g_ = 0; g_ < (nt); g_ += 4) {                                                      \
        float r_[4];                                                                            \
        _mm_storeu_ps(r_, _mm_sub_ps((acc)[g_ / 4].s, (acc)[g_ / 4].m));                        \
        for (int k_ = 0; k_ < 4 && g_ + k_ < (nt); k_++) (out)[g_ + k_] = r_[k_];               \
    }

#endif

/*
 * dot_q4k_row_q8k: Q4K weight row × Q8K activation blocks.
 *
 * Optimized to match llama.cpp ggml_vec_dot_q4_K_q8_K (AVX2 path):
 *   - Scale decode: uint32 bit ops (no scalar loop, no q4k_decode_scales_raw)
 *   - Scale broadcast: q4k_scale_shuffle table + 1 shuffle_epi8 per sub-block
 *     (eliminates 8 × set1_epi16 + scalar→SIMD bypass penalty)
 *   - Float steps: q4k_block_acc, once per block (the x8 kernels' steps, so
 *     a row has the bits of its x8 repack)
 *
 * Integer overflow budget (same as before):
 *   maddubs: max int16 = 2 × 15 × 127 = 3810 < 32767  ✓
 *   madd_epi16(scale, p16): max int32 = 2 × 63 × 3810 = 480060 < 2^31/4  ✓
 *   sumi after 4 groups: 4 × 2 × 480060 = 3.84M < 2^31  ✓
 */
static float dot_q4k_row_q8k(const uint8_t *row_q4k,
                               const TnQ8KActBlock *acts, int n_blocks) {
    float dot = 0.0f;
#if TN_HAS_AVX2
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;
    const __m256i mask4 = _mm256_set1_epi8(0x0F);

    __m128 acc = _mm_setzero_ps();

    for (int b = 0; b < n_blocks; b++) {
        const uint8_t *blk = row_q4k + (size_t)b * Q4K_BYTES;
        const TnQ8KActBlock *act = acts + b;
        float d_a = act->d;
        if (d_a == 0.0f) continue;

        uint16_t d_bits, dmin_bits;
        memcpy(&d_bits, blk, 2);
        memcpy(&dmin_bits, blk + 2, 2);
        float d_w    = q4k_f16_to_f32(d_bits);
        float dmin_w = q4k_f16_to_f32(dmin_bits);

        /* ── Scale/min decode: uint32 bit ops (llama.cpp style) ─────────────
         * 12 bytes → utmp[0..3] where:
         *   utmp[0] bytes: [sc[0], sc[1], sc[2], sc[3]] (6-bit scales)
         *   utmp[1] bytes: [sc[4], sc[5], sc[6], sc[7]]
         *   utmp[2] bytes: [mn[0], mn[1], mn[2], mn[3]] (6-bit mins)
         *   utmp[3] bytes: [mn[4], mn[5], mn[6], mn[7]]
         * All in SIMD domain — no scalar-to-SIMD bypass penalty.
         */
        uint32_t utmp[4];
        memcpy(utmp, blk + 4, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        /* Load all 8 scales (lo 128) + 8 mins (hi 128) as int16 in one register */
        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(
            _mm_set_epi32((int)utmp[3], (int)utmp[2], (int)utmp[1], (int)utmp[0]));

        /* ── Min correction (once per block) ────────────────────────────────
         * prod_min's lanes sum to sum_j(mins[j] * (bsums[2j] + bsums[2j+1]))
         */
        const __m256i q8sums = _mm256_loadu_si256((const __m256i *)act->bsums);
        const __m128i q8s = _mm_hadd_epi16(
            _mm256_extracti128_si256(q8sums, 0),
            _mm256_extracti128_si256(q8sums, 1));
        const __m128i prod_min = _mm_madd_epi16(
            _mm256_extracti128_si256(mins_and_scales, 1), q8s);

        /* ── Main dot product: 4 groups of 64 elements each ─────────────────
         * Scales broadcast via shuffle table — stays in SIMD, no register spill.
         * Single __m256i sumi per block, into acc with the mins (q4k_block_acc).
         */
        const __m128i sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales = _mm256_set_m128i(sc128, sc128);

        const uint8_t *qs     = blk + 16;
        const int8_t  *act_qs = act->qs;

        __m256i sumi = _mm256_setzero_si256();
        for (int j = 0; j < 4; j++) {
            const __m256i scale_l = _mm256_shuffle_epi8(scales, q4k_scale_shuffle(2 * j));
            const __m256i scale_h = _mm256_shuffle_epi8(scales, q4k_scale_shuffle(2 * j + 1));

            const __m256i q4bits = _mm256_loadu_si256((const __m256i *)(qs + j * 32));
            const __m256i q4l = _mm256_and_si256(q4bits, mask4);
            const __m256i q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), mask4);

            const __m256i q8l = _mm256_loadu_si256((const __m256i *)(act_qs + j * 64));
            __m256i p16l = _mm256_maddubs_epi16(q4l, q8l);
            p16l = _mm256_madd_epi16(scale_l, p16l);

            const __m256i q8h = _mm256_loadu_si256((const __m256i *)(act_qs + j * 64 + 32));
            __m256i p16h = _mm256_maddubs_epi16(q4h, q8h);
            p16h = _mm256_madd_epi16(scale_h, p16h);

            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16l, p16h));
        }

        acc = q4k_block_acc(acc, sumi, prod_min, q4k_block_scales(d_w, dmin_w), d_a);
    }
    return q4k_row_result(acc);

#elif TN_HAS_NEON
    /* NEON (2026-11-20): the scalar path's integer sums, 16 products per
     * step (tn_neon_dot_s8), then its float formula in its order, so the
     * result equals the scalar path's bit for bit. */
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    for (int b = 0; b < n_blocks; b++) {
        const uint8_t *blk = row_q4k + (size_t)b * Q4K_BYTES;
        const TnQ8KActBlock *act = acts + b;
        const float d_a = act->d;
        if (d_a == 0.0f) continue;
        uint16_t d_bits, dmin_bits;
        memcpy(&d_bits, blk, 2);
        memcpy(&dmin_bits, blk + 2, 2);
        const float d_w    = tn_neon_f16_to_f32(d_bits);
        const float dmin_w = tn_neon_f16_to_f32(dmin_bits);
        uint8_t raw_sc[8], raw_mn[8];
        q4k_decode_scales_raw(blk + 4, raw_sc, raw_mn);

        /* Lane sums scaled per sub-block in the vector, one reduction per
         * block: the int32 total is exact, so it equals the scalar sum. */
        const uint8_t *qs = blk + 16;
        int32x4_t vdot = vdupq_n_s32(0);
        for (int g = 0; g < 4; g++) {
            const uint8x16_t q0 = vld1q_u8(qs + g * 32), q1 = vld1q_u8(qs + g * 32 + 16);
            const int8_t *al = act->qs + g * 64;
            int32x4_t lo = tn_neon_dot_s8(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q0, m4)),
                                          vld1q_s8(al));
            lo = tn_neon_dot_s8(lo, vreinterpretq_s8_u8(vandq_u8(q1, m4)), vld1q_s8(al + 16));
            int32x4_t hi = tn_neon_dot_s8(vdupq_n_s32(0), vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)),
                                          vld1q_s8(al + 32));
            hi = tn_neon_dot_s8(hi, vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)), vld1q_s8(al + 48));
            vdot = vmlaq_n_s32(vdot, lo, raw_sc[2 * g]);
            vdot = vmlaq_n_s32(vdot, hi, raw_sc[2 * g + 1]);
        }
        const int32_t int_dot = vaddvq_s32(vdot);
        int32_t int_min;
        const int16x8_t bs = vpaddq_s16(vld1q_s16(act->bsums), vld1q_s16(act->bsums + 8));
        const int16x8_t mn = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(raw_mn)));
        int_min = vaddvq_s32(vmull_s16(vget_low_s16(bs), vget_low_s16(mn))) +
                  vaddvq_s32(vmull_high_s16(bs, mn));
        dot += d_a * (d_w * (float)int_dot - dmin_w * (float)int_min);
    }

#else
    /* Scalar fallback (no SIMD) */
    for (int b = 0; b < n_blocks; b++) {
        const uint8_t *blk = row_q4k + (size_t)b * Q4K_BYTES;
        const TnQ8KActBlock *act = acts + b;
        float d_a = act->d;
        if (d_a == 0.0f) continue;

        uint16_t d_bits, dmin_bits;
        memcpy(&d_bits, blk, 2);
        memcpy(&dmin_bits, blk + 2, 2);
        float d_w    = q4k_f16_to_f32(d_bits);
        float dmin_w = q4k_f16_to_f32(dmin_bits);

        uint8_t raw_sc[8], raw_mn[8];
        q4k_decode_scales_raw(blk + 4, raw_sc, raw_mn);

        const uint8_t *qs = blk + 16;
        int32_t int_dot = 0, int_min = 0;

        for (int g = 0; g < 4; g++) {
            const uint8_t *q = qs + g * 32;
            const int8_t *al = act->qs + g * 64;
            const int8_t *ah = act->qs + g * 64 + 32;
            int32_t sum_lo = 0, sum_hi = 0;
            for (int l = 0; l < 32; l++) {
                sum_lo += (int32_t)(q[l] & 0x0F) * (int32_t)al[l];
                sum_hi += (int32_t)(q[l] >>    4) * (int32_t)ah[l];
            }
            int_dot += (int32_t)raw_sc[2 * g]     * sum_lo;
            int_dot += (int32_t)raw_sc[2 * g + 1] * sum_hi;
        }
        for (int j = 0; j < 8; j++) {
            int32_t bsum_sb = (int32_t)act->bsums[2 * j] + (int32_t)act->bsums[2 * j + 1];
            int_min += (int32_t)raw_mn[j] * bsum_sb;
        }
        dot += d_a * (d_w * (float)int_dot - dmin_w * (float)int_min);
    }
#endif /* TN_HAS_AVX2 */
    return dot;
}

/*
 * dot_q4k_row_q8k_vnni — 2026-10-21, AVX-512 VNNI (256-bit EVEX) variant.
 *
 * Same data flow as the AVX2 kernel above, but the per-sub-block scale is
 * applied with vpdpwssd (i16 scale x i16 maddubs pair-sum, accumulated into
 * i32 in ONE instruction) instead of vpmaddwd + vpaddd: 4 instead of 6 SIMD
 * ops per 64-element group. The 2026-07-31 VNNI attempt (mistakes.md) lost
 * because it used vpdpbusd and then needed a separate scale multiply; this
 * keeps maddubs (which leaves i16 pair sums the scale can fuse into) and
 * only fuses the madd+add pair. YMM only: no AVX-512 frequency licence.
 * Measured on the Cascade Lake dev host, L2-resident rows: ~9.5 GB/s/core
 * vs ~7 for AVX2 (a 512-bit vpdpbusd+vpmulld variant reached ~9 but
 * regressed single-thread DRAM streaming). The block sums are the AVX2
 * path's integers and the float steps are the same (q4k_block_acc), so the
 * result has that kernel's bits. The target attribute (as q8_0_act.c's)
 * compiles it wherever AVX2 is on: the portable build's copies of this file
 * get no AVX-512 VNNI flag, since the AVX-512 one must run without VNNI.
 */
#if TN_HAS_AVX2
#  define Q4K_HAS_VNNI 1
#  if defined(_MSC_VER) && !defined(__clang__)
#    define Q4K_VNNI_TARGET
#  else
#    define Q4K_VNNI_TARGET __attribute__((target("avx512vnni,avx512vl,avx2,fma,f16c")))
#  endif

Q4K_VNNI_TARGET static inline float q4k_f16c(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
}

Q4K_VNNI_TARGET static float dot_q4k_row_q8k_vnni(const uint8_t *row_q4k,
                                                  const TnQ8KActBlock *acts, int n_blocks) {
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;
    const __m256i mask4 = _mm256_set1_epi8(0x0F);
    __m128 acc = _mm_setzero_ps();

    for (int b = 0; b < n_blocks; b++) {
        const uint8_t *blk = row_q4k + (size_t)b * Q4K_BYTES;
        const TnQ8KActBlock *act = acts + b;
        const float d_a = act->d;
        if (d_a == 0.0f) continue;
        uint16_t d_bits, dmin_bits;
        memcpy(&d_bits, blk, 2);
        memcpy(&dmin_bits, blk + 2, 2);
        const float d_w    = q4k_f16c(d_bits);
        const float dmin_w = q4k_f16c(dmin_bits);

        uint32_t utmp[4];
        memcpy(utmp, blk + 4, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;
        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(
            _mm_set_epi32((int)utmp[3], (int)utmp[2], (int)utmp[1], (int)utmp[0]));

        const __m256i q8sums = _mm256_loadu_si256((const __m256i *)act->bsums);
        const __m128i q8s = _mm_hadd_epi16(_mm256_castsi256_si128(q8sums),
                                           _mm256_extracti128_si256(q8sums, 1));
        const __m128i prod_min = _mm_madd_epi16(_mm256_extracti128_si256(mins_and_scales, 1), q8s);

        const __m128i sc128 = _mm256_castsi256_si128(mins_and_scales);
        const __m256i scales = _mm256_set_m128i(sc128, sc128);
        const uint8_t *qs     = blk + 16;
        const int8_t  *act_qs = act->qs;
        __m256i sumi = _mm256_setzero_si256();
        for (int j = 0; j < 4; j++) {
            const __m256i q4bits = _mm256_loadu_si256((const __m256i *)(qs + j * 32));
            const __m256i q4l = _mm256_and_si256(q4bits, mask4);
            const __m256i q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), mask4);
            const __m256i p16l = _mm256_maddubs_epi16(q4l,
                _mm256_loadu_si256((const __m256i *)(act_qs + j * 64)));
            const __m256i p16h = _mm256_maddubs_epi16(q4h,
                _mm256_loadu_si256((const __m256i *)(act_qs + j * 64 + 32)));
            sumi = _mm256_dpwssd_epi32(sumi, _mm256_shuffle_epi8(scales, q4k_scale_shuffle(2 * j)), p16l);
            sumi = _mm256_dpwssd_epi32(sumi, _mm256_shuffle_epi8(scales, q4k_scale_shuffle(2 * j + 1)), p16h);
        }
        acc = q4k_block_acc(acc, sumi, prod_min, q4k_block_scales(d_w, dmin_w), d_a);
    }
    return q4k_row_result(acc);
}
#else
#  define Q4K_HAS_VNNI 0
#endif

int tn_q4k_vnni_ok(void) {
#if Q4K_HAS_VNNI
    /* runtime-verified flag: some hypervisors advertise VNNI in CPUID
     * without executing it (mistakes.md 2026-09-24). DAVROS_Q4K_VNNI=0 forces
     * the AVX2 kernel (A/B aid). Every thread that dispatches asks, so the
     * first call may come from several at once: each stores the same value. */
    static atomic_int env = -1;
    int v = atomic_load(&env);
    if (v < 0) {
        const char *e = getenv("DAVROS_Q4K_VNNI");
        v = (e && e[0] == '0') ? 0 : 1;
        atomic_store(&env, v);
    }
    return (v && tn_cpu_features_detect()->avx512vnni) ? 1 : 0;
#elif TN_ARCH_RISCV
    return tn_cpu_use_rvv() ? 1 : 0;   /* 1 = the RVV dot (matmul_rvv.c) */
#else
    return 0;
#endif
}

float tn_dot_q4k_row_q8k(const uint8_t *row_q4k, const TnQ8KActBlock *acts,
                         int n_blocks, int vnni) {
#if Q4K_HAS_VNNI
    if (vnni) return dot_q4k_row_q8k_vnni(row_q4k, acts, n_blocks);
#elif TN_ARCH_RISCV
    if (vnni) return tn_rvv_dot_q4k_q8k(row_q4k, acts, n_blocks);
#endif
    (void)vnni;
    return dot_q4k_row_q8k(row_q4k, acts, n_blocks);
}

#if TN_HAS_AVX2
/* Tokens per weight decode in tn_dot_q4k_row_q8k_multi: four accumulator
 * pairs plus the decoded block stay within the 16 YMM registers. */
#define Q4K_MULTI_T 4

/* Inlined at each call with a constant nt, so the per-token accumulators
 * stay in registers (a runtime nt spilled them: 0.7x the row dot). */
#if defined(__GNUC__)
#  define Q4K_MULTI_INLINE static inline __attribute__((always_inline))
#else
#  define Q4K_MULTI_INLINE static inline
#endif

/* One Q4_K row against nt <= Q4K_MULTI_T activation vectors. Per token this
 * is dot_q4k_row_q8k's arithmetic: the same integer partial sums per lane,
 * the same float steps (q4k_block_acc4, four vectors at a time) block by
 * block in the same order (a block whose activation scale is 0 is skipped
 * for that token), and the same result. Only the weight-side work (scale
 * decode, nibble
 * unpack, scale broadcasts) is shared across the tokens. */
Q4K_MULTI_INLINE void dot_q4k_row_q8k_multi4(const uint8_t *row_q4k,
                                             const TnQ8KActBlock *const *acts, const int nt,
                                             int n_blocks, float *out) {
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;
    const __m256i mask4 = _mm256_set1_epi8(0x0F);
    Q4kAcc4 acc[Q4K_MULTI_T / 4];
    for (int g = 0; g < Q4K_MULTI_T / 4; g++) acc[g].s = acc[g].m = _mm_setzero_ps();

    for (int b = 0; b < n_blocks; b++) {
        const uint8_t *blk = row_q4k + (size_t)b * Q4K_BYTES;
        uint16_t d_bits, dmin_bits;
        memcpy(&d_bits, blk, 2);
        memcpy(&dmin_bits, blk + 2, 2);
        const float d_w    = q4k_f16_to_f32(d_bits);
        const float dmin_w = q4k_f16_to_f32(dmin_bits);

        /* Step 1: the block's scales and mins (as in dot_q4k_row_q8k). */
        uint32_t utmp[4];
        memcpy(utmp, blk + 4, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;
        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(
            _mm_set_epi32((int)utmp[3], (int)utmp[2], (int)utmp[1], (int)utmp[0]));
        const __m128i mins = _mm256_extracti128_si256(mins_and_scales, 1);
        const __m128i sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales = _mm256_set_m128i(sc128, sc128);

        /* Step 2: each 64-element group's nibbles are unpacked once and
         * dotted against every token's activations. */
        const uint8_t *qs = blk + 16;
        __m256i sumi[Q4K_MULTI_T];
        for (int t = 0; t < nt; t++) sumi[t] = _mm256_setzero_si256();
        for (int j = 0; j < 4; j++) {
            const __m256i scale_l = _mm256_shuffle_epi8(scales, q4k_scale_shuffle(2 * j));
            const __m256i scale_h = _mm256_shuffle_epi8(scales, q4k_scale_shuffle(2 * j + 1));
            const __m256i q4bits = _mm256_loadu_si256((const __m256i *)(qs + j * 32));
            const __m256i q4l = _mm256_and_si256(q4bits, mask4);
            const __m256i q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), mask4);
            for (int t = 0; t < nt; t++) {
                const int8_t *aq = acts[t][b].qs + j * 64;
                const __m256i p16l = _mm256_madd_epi16(scale_l,
                    _mm256_maddubs_epi16(q4l, _mm256_loadu_si256((const __m256i *)aq)));
                const __m256i p16h = _mm256_madd_epi16(scale_h,
                    _mm256_maddubs_epi16(q4h, _mm256_loadu_si256((const __m256i *)(aq + 32))));
                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(p16l, p16h));
            }
        }

        /* Step 3: the min corrections and the scaled block sums. */
        Q4K_MULTI_STEP3(acc, sumi, mins, acts, b, nt, d_w, dmin_w)
    }

    Q4K_MULTI_RESULT(acc, nt, out)
}
#endif

#if Q4K_HAS_VNNI
/* Tokens per weight decode on the VNNI path: AVX-512VL has 32 YMM
 * registers, room for eight tokens' accumulators. */
#define Q4K_VNNI_MULTI_T 8

/* dot_q4k_row_q8k_multi4 on the VNNI row dot's arithmetic (2026-12-02):
 * one Q4_K row against nt <= Q4K_VNNI_MULTI_T activation vectors. Per
 * token the integer sums are dot_q4k_row_q8k_vnni's (vpdpwssd of the
 * broadcast scale and the maddubs pair sums), and the float steps are its
 * own (q4k_block_acc4), block by block in the same order, a block whose
 * activation scale is 0 skipped for that token; so each result keeps that
 * kernel's bits. The
 * scale decode, the nibble unpack and the scale broadcasts run once per
 * block for all nt tokens. */
Q4K_VNNI_TARGET Q4K_MULTI_INLINE void dot_q4k_row_q8k_vnni_multi(
        const uint8_t *row_q4k, const TnQ8KActBlock *const *acts, const int nt, int n_blocks,
        float *out) {
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;
    const __m256i mask4 = _mm256_set1_epi8(0x0F);
    Q4kAcc4 acc[Q4K_VNNI_MULTI_T / 4];
    for (int g = 0; g < Q4K_VNNI_MULTI_T / 4; g++) acc[g].s = acc[g].m = _mm_setzero_ps();

    for (int b = 0; b < n_blocks; b++) {
        const uint8_t *blk = row_q4k + (size_t)b * Q4K_BYTES;
        uint16_t d_bits, dmin_bits;
        memcpy(&d_bits, blk, 2);
        memcpy(&dmin_bits, blk + 2, 2);
        const float d_w    = q4k_f16c(d_bits);
        const float dmin_w = q4k_f16c(dmin_bits);

        /* Step 1: the block's scales and mins (as in dot_q4k_row_q8k_vnni). */
        uint32_t utmp[4];
        memcpy(utmp, blk + 4, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;
        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(
            _mm_set_epi32((int)utmp[3], (int)utmp[2], (int)utmp[1], (int)utmp[0]));
        const __m128i mins = _mm256_extracti128_si256(mins_and_scales, 1);
        const __m128i sc128 = _mm256_castsi256_si128(mins_and_scales);
        const __m256i scales = _mm256_set_m128i(sc128, sc128);

        /* Step 2: each 64-element group's nibbles and scales once, against
         * every token's activations. */
        const uint8_t *qs = blk + 16;
        __m256i sumi[Q4K_VNNI_MULTI_T];
        for (int t = 0; t < nt; t++) sumi[t] = _mm256_setzero_si256();
        for (int j = 0; j < 4; j++) {
            const __m256i scale_l = _mm256_shuffle_epi8(scales, q4k_scale_shuffle(2 * j));
            const __m256i scale_h = _mm256_shuffle_epi8(scales, q4k_scale_shuffle(2 * j + 1));
            const __m256i q4bits = _mm256_loadu_si256((const __m256i *)(qs + j * 32));
            const __m256i q4l = _mm256_and_si256(q4bits, mask4);
            const __m256i q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), mask4);
            for (int t = 0; t < nt; t++) {
                const int8_t *aq = acts[t][b].qs + j * 64;
                const __m256i p16l = _mm256_maddubs_epi16(q4l,
                    _mm256_loadu_si256((const __m256i *)aq));
                const __m256i p16h = _mm256_maddubs_epi16(q4h,
                    _mm256_loadu_si256((const __m256i *)(aq + 32)));
                sumi[t] = _mm256_dpwssd_epi32(sumi[t], scale_l, p16l);
                sumi[t] = _mm256_dpwssd_epi32(sumi[t], scale_h, p16h);
            }
        }

        /* Step 3: the min corrections and the scaled block sums. */
        Q4K_MULTI_STEP3(acc, sumi, mins, acts, b, nt, d_w, dmin_w)
    }

    Q4K_MULTI_RESULT(acc, nt, out)
}

/* tn_dot_q4k_row_q8k_multi on the VNNI kernels, eight tokens at a time. */
Q4K_VNNI_TARGET static void dot_q4k_row_q8k_vnni_tokens(const uint8_t *row_q4k,
                                                        const TnQ8KActBlock *const *acts,
                                                        int n_acts, int n_blocks, float *out) {
    int t = 0;
    for (; t + Q4K_VNNI_MULTI_T <= n_acts; t += Q4K_VNNI_MULTI_T)
        dot_q4k_row_q8k_vnni_multi(row_q4k, acts + t, Q4K_VNNI_MULTI_T, n_blocks, out + t);
    if (n_acts - t >= 4) {
        dot_q4k_row_q8k_vnni_multi(row_q4k, acts + t, 4, n_blocks, out + t);
        t += 4;
    }
    switch (n_acts - t) {
    case 3: dot_q4k_row_q8k_vnni_multi(row_q4k, acts + t, 3, n_blocks, out + t); break;
    case 2: dot_q4k_row_q8k_vnni_multi(row_q4k, acts + t, 2, n_blocks, out + t); break;
    case 1: out[t] = dot_q4k_row_q8k_vnni(row_q4k, acts[t], n_blocks); break;
    default: break;
    }
}
#endif

#if TN_HAS_NEON && !TN_HAS_AVX2
#define Q4K_NEON_MULTI_T 4

/* NEON twin of dot_q4k_row_q8k_multi4 (2026-11-20): one Q4_K row against
 * nt <= 4 activation vectors.  Per token this is the NEON row dot's
 * arithmetic, block by block in the same order (a block whose activation
 * scale is 0 is skipped for that token), so each result keeps its bits;
 * the scale decode and the nibble unpack run once per block. */
static void dot_q4k_row_q8k_multi4(const uint8_t *row_q4k, const TnQ8KActBlock *const *acts,
                                   int nt, int n_blocks, float *out) {
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    float dot[Q4K_NEON_MULTI_T] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (int b = 0; b < n_blocks; b++) {
        const uint8_t *blk = row_q4k + (size_t)b * Q4K_BYTES;
        uint16_t d_bits, dmin_bits;
        memcpy(&d_bits, blk, 2);
        memcpy(&dmin_bits, blk + 2, 2);
        const float d_w    = tn_neon_f16_to_f32(d_bits);
        const float dmin_w = tn_neon_f16_to_f32(dmin_bits);
        uint8_t raw_sc[8], raw_mn[8];
        q4k_decode_scales_raw(blk + 4, raw_sc, raw_mn);
        const int16x8_t mn = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(raw_mn)));

        int8x16_t w[16];   /* [g][lo0, lo1, hi0, hi1] */
        for (int g = 0; g < 4; g++) {
            const uint8x16_t q0 = vld1q_u8(blk + 16 + g * 32), q1 = vld1q_u8(blk + 16 + g * 32 + 16);
            w[4 * g + 0] = vreinterpretq_s8_u8(vandq_u8(q0, m4));
            w[4 * g + 1] = vreinterpretq_s8_u8(vandq_u8(q1, m4));
            w[4 * g + 2] = vreinterpretq_s8_u8(vshrq_n_u8(q0, 4));
            w[4 * g + 3] = vreinterpretq_s8_u8(vshrq_n_u8(q1, 4));
        }
        for (int t = 0; t < nt; t++) {
            const TnQ8KActBlock *act = acts[t] + b;
            const float d_a = act->d;
            if (d_a == 0.0f) continue;
            int32x4_t vdot = vdupq_n_s32(0);
            for (int g = 0; g < 4; g++) {
                const int8_t *al = act->qs + g * 64;
                int32x4_t lo = tn_neon_dot_s8(vdupq_n_s32(0), w[4 * g + 0], vld1q_s8(al));
                lo = tn_neon_dot_s8(lo, w[4 * g + 1], vld1q_s8(al + 16));
                int32x4_t hi = tn_neon_dot_s8(vdupq_n_s32(0), w[4 * g + 2], vld1q_s8(al + 32));
                hi = tn_neon_dot_s8(hi, w[4 * g + 3], vld1q_s8(al + 48));
                vdot = vmlaq_n_s32(vdot, lo, raw_sc[2 * g]);
                vdot = vmlaq_n_s32(vdot, hi, raw_sc[2 * g + 1]);
            }
            const int32_t int_dot = vaddvq_s32(vdot);
            const int16x8_t bs = vpaddq_s16(vld1q_s16(act->bsums), vld1q_s16(act->bsums + 8));
            const int32_t int_min = vaddvq_s32(vmull_s16(vget_low_s16(bs), vget_low_s16(mn))) +
                                    vaddvq_s32(vmull_high_s16(bs, mn));
            dot[t] += d_a * (d_w * (float)int_dot - dmin_w * (float)int_min);
        }
    }
    for (int t = 0; t < nt; t++) out[t] = dot[t];
}

#if TN_HAS_ARM_DOTPROD
#define Q4K_LANE 1
/* Four tokens' Q8K block, interleaved for the lane tile below: q[i] holds
 * bytes 4i..4i+3 of tokens 0..3 in turn; bs[j] the four tokens' sums of
 * sub-block j (bsums[2j] + bsums[2j + 1]). */
typedef struct {
    int8_t  q[64][16];
    float   d[4];
    int16_t bs[8][4];
} Q4kLanePack;

/* Tokens act0[0..3] (each nb blocks) into nb Q4kLanePack blocks. */
static void q4k_lane_pack(Q4kLanePack *p, const TnQ8KActBlock *act0, int nb) {
    for (int b = 0; b < nb; b++)
        for (int t = 0; t < 4; t++) {
            const TnQ8KActBlock *a = act0 + (size_t)t * (size_t)nb + b;
            for (int i = 0; i < 64; i++) memcpy(p[b].q[i] + 4 * t, a->qs + 4 * i, 4);
            p[b].d[t] = a->d;
            for (int j = 0; j < 8; j++)
                p[b].bs[j][t] = (int16_t)(a->bsums[2 * j] + a->bsums[2 * j + 1]);
        }
}

/* Rows and blocks per lane tile.  4 rows measured 113 GOP/s on a Cortex-X1C
 * core at 128 tokens, 2 rows 101, 8 rows 96, the multi4 path 45
 * (2026-11-29); the blocks bound the stack the deferred sums take. */
#define Q4KL_R 4
#define Q4KL_B 16

/* Q4KL_R Q4_K rows x 4 tokens of dot_q4k_row_q8k (2026-11-29).  One sdot by
 * lane multiplies 4 nibbles of a weight row with the same 4 positions of
 * the four interleaved tokens (llama.cpp's q4_K_8x4 idea, the GGUF rows
 * left in place), so each int32 lane is one token's exact sub-block sum.
 * The integer sums are those of the row dot; the float steps are its own C
 * expression d_a * (d_w * int_dot - dmin_w * int_min), added per token in
 * block order with a block of activation scale 0 skipped, so every result
 * keeps dot_q4k_row_q8k's bits. The block loop goes in runs of Q4KL_B: the
 * integer sums of a run first, then its float steps.
 * NB: under FMA contraction (clang by default, gcc under gnu99) the bits
 * match only because the references (dot_q4k_row_q8k and
 * dot_q4k_row_q8k_multi4) are the same C expression in this file, which
 * the compiler contracts alike. Change one float step and the others with
 * it, or put this file in NO_FMA_CONTRACT_TUS / DAVROS_NO_FMA_CONTRACT_SRCS. */
static void q4k_lane_tile(const uint8_t *row0, size_t row_bytes, const Q4kLanePack *pk,
                          int nb, float *out, size_t out_stride) {
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    float dot[Q4KL_R][4];
    int32_t idot[Q4KL_B][Q4KL_R][4], imin[Q4KL_B][Q4KL_R][4];
    float dw[Q4KL_B][Q4KL_R], dmw[Q4KL_B][Q4KL_R];
    for (int r = 0; r < Q4KL_R; r++)
        for (int t = 0; t < 4; t++) dot[r][t] = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += Q4KL_B) {
        const int nbc = nb - b0 < Q4KL_B ? nb - b0 : Q4KL_B;
        /* The integer sums of nbc blocks, every row and token. */
        for (int bb = 0; bb < nbc; bb++) {
            const int b = b0 + bb;
            const Q4kLanePack *p = pk + b;
            uint8_t sc[Q4KL_R][8];
            int32x4_t acc[Q4KL_R];
            for (int r = 0; r < Q4KL_R; r++) {
                const uint8_t *blk = row0 + (size_t)r * row_bytes + (size_t)b * Q4K_BYTES;
                uint16_t d_bits, dmin_bits;
                memcpy(&d_bits, blk, 2);
                memcpy(&dmin_bits, blk + 2, 2);
                dw[bb][r] = tn_neon_f16_to_f32(d_bits);
                dmw[bb][r] = tn_neon_f16_to_f32(dmin_bits);
                uint8_t mn[8];
                q4k_decode_scales_raw(blk + 4, sc[r], mn);
                int32x4_t m = vdupq_n_s32(0);
                for (int j = 0; j < 8; j++) m = vmlal_n_s16(m, vld1_s16(p->bs[j]), mn[j]);
                vst1q_s32(imin[bb][r], m);
                acc[r] = vdupq_n_s32(0);
            }
            for (int g = 0; g < 4; g++)
                for (int h = 0; h < 2; h++) {
                    int8x16_t a[8];
                    for (int k = 0; k < 8; k++) a[k] = vld1q_s8(p->q[16 * g + 8 * h + k]);
                    for (int r = 0; r < Q4KL_R; r++) {
                        const uint8_t *qs = row0 + (size_t)r * row_bytes + (size_t)b * Q4K_BYTES +
                                            16 + g * 32;
                        const uint8x16_t q0 = vld1q_u8(qs), q1 = vld1q_u8(qs + 16);
                        const int8x16_t w0 = vreinterpretq_s8_u8(h ? vshrq_n_u8(q0, 4)
                                                                   : vandq_u8(q0, m4));
                        const int8x16_t w1 = vreinterpretq_s8_u8(h ? vshrq_n_u8(q1, 4)
                                                                   : vandq_u8(q1, m4));
                        int32x4_t s = vdupq_n_s32(0);
                        s = vdotq_laneq_s32(s, a[0], w0, 0);
                        s = vdotq_laneq_s32(s, a[1], w0, 1);
                        s = vdotq_laneq_s32(s, a[2], w0, 2);
                        s = vdotq_laneq_s32(s, a[3], w0, 3);
                        s = vdotq_laneq_s32(s, a[4], w1, 0);
                        s = vdotq_laneq_s32(s, a[5], w1, 1);
                        s = vdotq_laneq_s32(s, a[6], w1, 2);
                        s = vdotq_laneq_s32(s, a[7], w1, 3);
                        acc[r] = vmlaq_n_s32(acc[r], s, sc[r][2 * g + h]);
                    }
                }
            for (int r = 0; r < Q4KL_R; r++) vst1q_s32(idot[bb][r], acc[r]);
        }
        /* The row dot's float steps, per row and token, in block order. */
        for (int r = 0; r < Q4KL_R; r++)
            for (int t = 0; t < 4; t++) {
                float v = dot[r][t];
                for (int bb = 0; bb < nbc; bb++) {
                    const float d_a = pk[b0 + bb].d[t];
                    if (d_a == 0.0f) continue;
                    v += d_a * (dw[bb][r] * (float)idot[bb][r][t] -
                                dmw[bb][r] * (float)imin[bb][r][t]);
                }
                dot[r][t] = v;
            }
    }
    for (int r = 0; r < Q4KL_R; r++)
        for (int t = 0; t < 4; t++) out[(size_t)t * out_stride + r] = dot[r][t];
}
#endif /* TN_HAS_ARM_DOTPROD */
#endif
#ifndef Q4K_LANE
#define Q4K_LANE 0
#endif

void tn_dot_q4k_row_q8k_multi(const uint8_t *row_q4k, const TnQ8KActBlock *const *acts,
                              int n_acts, int n_blocks, int vnni, float *out) {
#if TN_ARCH_RISCV
    /* shortcut: the four-token form only for calls of at most 4 tokens
     * (batched decode, small MoE groups), where it measured 1.16-1.31x on
     * the Ky X1.  In a prompt's 16-token groups it was even at 16 tokens and
     * 2x slower at 64 with two or more threads reading the same
     * activations (cause not found); revisit with a lane-packed form as
     * NEON's when a RISC-V host can be profiled. */
    if (vnni && n_acts <= 4) {
        tn_rvv_dot_q4k_q8k_multi4(row_q4k, acts, n_acts, n_blocks, out);
        return;
    }
#endif
#if TN_HAS_NEON && !TN_HAS_AVX2
    (void)vnni;
    for (int t = 0; t < n_acts; t += Q4K_NEON_MULTI_T) {
        const int nt = n_acts - t < Q4K_NEON_MULTI_T ? n_acts - t : Q4K_NEON_MULTI_T;
        dot_q4k_row_q8k_multi4(row_q4k, acts + t, nt, n_blocks, out + t);
    }
    return;
#endif
#if TN_HAS_AVX2
#if Q4K_HAS_VNNI
    if (vnni) {
        dot_q4k_row_q8k_vnni_tokens(row_q4k, acts, n_acts, n_blocks, out);
        return;
    }
#endif
    (void)vnni;   /* without the VNNI kernel, tn_dot_q4k_row_q8k runs the AVX2 dot */
    int t = 0;
    for (; t + 4 <= n_acts; t += 4) dot_q4k_row_q8k_multi4(row_q4k, acts + t, 4, n_blocks, out + t);
    switch (n_acts - t) {
    case 3: dot_q4k_row_q8k_multi4(row_q4k, acts + t, 3, n_blocks, out + t); break;
    case 2: dot_q4k_row_q8k_multi4(row_q4k, acts + t, 2, n_blocks, out + t); break;
    case 1: out[t] = dot_q4k_row_q8k(row_q4k, acts[t], n_blocks); break;
    default: break;
    }
    return;
#endif
    for (int t = 0; t < n_acts; t++) out[t] = tn_dot_q4k_row_q8k(row_q4k, acts[t], n_blocks, vnni);
}

/* ── Thread pool dispatch ─────────────────────────────────────────────────── */

typedef struct {
    float              *out;
    const uint8_t      *w;
    const TnQ8KActBlock *acts;
    int n_blocks, d;
    size_t row_bytes;
    int vnni;
} MatmulQ4KArgs;

static void matmul_q4k_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const MatmulQ4KArgs *a = (const MatmulQ4KArgs *)arg;
    for (int i = start; i < end; i++)
        a->out[i] = tn_dot_q4k_row_q8k(a->w + (size_t)i * a->row_bytes,
                                       a->acts, a->n_blocks, a->vnni);
}

void parallel_matmul_q4k(float *out, const float *x, const uint8_t *w_q4k,
                          int n, int d, ThreadPool *tp) {
    int n_blocks   = n / Q4K_SUPER;
    size_t row_bytes = (size_t)n_blocks * Q4K_BYTES;

    TnQ8KActBlock *acts = q8k_buf_ensure(n_blocks);
    if (!acts) return;  /* OOM — caller will get zero output silently */
    quantize_to_q8k(acts, x, n_blocks);

    MatmulQ4KArgs args = {
        .out       = out,
        .w         = w_q4k,
        .acts      = acts,
        .n_blocks  = n_blocks,
        .d         = d,
        .row_bytes = row_bytes,
        .vnni      = tn_q4k_vnni_ok(),
    };
    if (!tp) { matmul_q4k_task(&args, 0, 0, d); return; }
    threadpool_dispatch(tp, matmul_q4k_task, &args, d);
}

/* ── Batched Q4K: k weight matrices, shared input x ─────────────────────── */

typedef struct {
    float * const      *outs;
    const uint8_t * const *ws;
    const TnQ8KActBlock *acts;
    int n_blocks, n_out, k;
    size_t row_bytes;
    int vnni;
} MatmulQ4KBatchArgs;

static void matmul_q4k_batch_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const MatmulQ4KBatchArgs *a = (const MatmulQ4KBatchArgs *)arg;
    int    n_out     = a->n_out;
    size_t row_bytes = a->row_bytes;

    /* Software prefetch: issue prefetch for rows PF_DIST ahead to hide DRAM latency.
     * Each row = row_bytes (1152 bytes for n=2048) = 18 cache lines.
     * PF_DIST=4 gives 4×compute_time lead — enough to cover DRAM latency (~100ns). */
#define Q4K_PF_DIST 4
    for (int r = start; r < end; r++) {
        /* Prefetch the row PF_DIST ahead */
        if (r + Q4K_PF_DIST < end) {
            int pr = r + Q4K_PF_DIST;
            int ei_p = pr / n_out;
            int ri_p = pr % n_out;
            const char *pfx = (const char *)(a->ws[ei_p] + (size_t)ri_p * row_bytes);
            for (int p = 0; p < (int)row_bytes; p += 64)
                TN_PREFETCH_T1(pfx + p);
        }
        int ei = r / n_out;
        int ri = r % n_out;
        a->outs[ei][ri] = tn_dot_q4k_row_q8k(
                a->ws[ei] + (size_t)ri * row_bytes,
                a->acts, a->n_blocks, a->vnni);
    }
#undef Q4K_PF_DIST
}

void parallel_matmul_q4k_batch(float * const *outs, const float *x,
                                const uint8_t * const *ws,
                                int n, int d, int k, ThreadPool *tp) {
    int n_blocks   = n / Q4K_SUPER;
    size_t row_bytes = (size_t)n_blocks * Q4K_BYTES;

    /* Quantize x to Q8K once — all k×d rows reuse the same activation blocks */
    TnQ8KActBlock *acts = q8k_buf_ensure(n_blocks);
    if (!acts) return;
    quantize_to_q8k(acts, x, n_blocks);

    MatmulQ4KBatchArgs args = {
        .outs      = outs,
        .ws        = ws,
        .acts      = acts,
        .n_blocks  = n_blocks,
        .n_out     = d,
        .k         = k,
        .row_bytes = row_bytes,
        .vnni      = tn_q4k_vnni_ok(),
    };
    if (!tp) { matmul_q4k_batch_task(&args, 0, 0, k * d); return; }
    threadpool_dispatch(tp, matmul_q4k_batch_task, &args, k * d);
}

/* ── Public quantization entry point (declared in header) ───────────────── */
void tn_quantize_q8k(TnQ8KActBlock *out, const float *x, int n_blocks) {
    quantize_to_q8k(out, x, n_blocks);
}

/* ── Pre-quantized single matmul (skips internal quantization) ───────────── */
void parallel_matmul_q4k_preq(float *out, const TnQ8KActBlock *acts,
                               const uint8_t *w_q4k,
                               int n, int d, ThreadPool *tp) {
    int    n_blocks  = n / Q4K_SUPER;
    size_t row_bytes = (size_t)n_blocks * Q4K_BYTES;

    MatmulQ4KArgs args = {
        .out       = out,
        .w         = w_q4k,
        .acts      = acts,
        .n_blocks  = n_blocks,
        .d         = d,
        .row_bytes = row_bytes,
        .vnni      = tn_q4k_vnni_ok(),
    };
    if (!tp) { matmul_q4k_task(&args, 0, 0, d); return; }
    threadpool_dispatch(tp, matmul_q4k_task, &args, d);
}

/* ── Pre-quantized batch matmul (skips internal quantization) ────────────── */
void parallel_matmul_q4k_batch_preq(float * const *outs,
                                     const TnQ8KActBlock *acts,
                                     const uint8_t * const *ws,
                                     int n, int d, int k, ThreadPool *tp) {
    int    n_blocks  = n / Q4K_SUPER;
    size_t row_bytes = (size_t)n_blocks * Q4K_BYTES;

    MatmulQ4KBatchArgs args = {
        .outs      = outs,
        .ws        = ws,
        .acts      = acts,
        .n_blocks  = n_blocks,
        .n_out     = d,
        .k         = k,
        .row_bytes = row_bytes,
        .vnni      = tn_q4k_vnni_ok(),
    };
    if (!tp) { matmul_q4k_batch_task(&args, 0, 0, k * d); return; }
    threadpool_dispatch(tp, matmul_q4k_batch_task, &args, k * d);
}

/* ── Phase 18-B: one weight matrix, n_tokens activations ────────────────────
 * Speculative decoding's batched verify pass multiplies the same weights by
 * n_tokens candidate activations. Each row is read from RAM once and dotted
 * against every token's Q8K activations while it is cache-hot, instead of
 * n_tokens full passes over the matrix. Per-(row, token) arithmetic is the
 * same dot_q4k_row_q8k() call as the single-token path, so results are
 * bit-identical to n_tokens parallel_matmul_q4k() calls. */

typedef struct {
    float              *out;     /* [n_tokens][d] */
    const uint8_t      *w;
    const TnQ8KActBlock *acts;   /* [n_tokens][n_blocks] */
    int n_blocks, d, n_tokens;
    size_t row_bytes;
    int vnni;
    const void *lane;            /* Q4kLanePack groups of 4 tokens (NEON dotprod), or NULL */
} MatmulQ4KTokensArgs;

static void matmul_q4k_tokens_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const MatmulQ4KTokensArgs *a = (const MatmulQ4KTokensArgs *)arg;
    /* Groups of tokens per row through the shared-decode multi dot (each
     * result equals tn_dot_q4k_row_q8k's, see its header). */
    enum { GROUP = 16 };
    const TnQ8KActBlock *ap[GROUP];
    float o[GROUP];
    for (int i = start; i < end; i++) {
        const uint8_t *row = a->w + (size_t)i * a->row_bytes;
        for (int t0 = 0; t0 < a->n_tokens; t0 += GROUP) {
            const int nt = a->n_tokens - t0 < GROUP ? a->n_tokens - t0 : GROUP;
            for (int t = 0; t < nt; t++) ap[t] = a->acts + (size_t)(t0 + t) * a->n_blocks;
            tn_dot_q4k_row_q8k_multi(row, ap, nt, a->n_blocks, a->vnni, o);
            for (int t = 0; t < nt; t++) a->out[(size_t)(t0 + t) * a->d + i] = o[t];
        }
    }
}

#if Q4K_LANE
/* Units of Q4KL_R rows x every token: whole groups of 4 tokens on the lane
 * tile; the tokens past the last group, and a last unit of fewer rows, on
 * the multi dot (the same bits). */
static void matmul_q4k_lane_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const MatmulQ4KTokensArgs *a = (const MatmulQ4KTokensArgs *)arg;
    const Q4kLanePack *pk = (const Q4kLanePack *)a->lane;
    const int groups = a->n_tokens / 4;
    const TnQ8KActBlock *ap[4];
    float o[4];
    for (int u = start; u < end; u++) {
        const int r0 = u * Q4KL_R, r1 = r0 + Q4KL_R < a->d ? r0 + Q4KL_R : a->d;
        int k0 = 0;
        if (r1 - r0 == Q4KL_R)
            for (; k0 < 4 * groups; k0 += 4)
                q4k_lane_tile(a->w + (size_t)r0 * a->row_bytes, a->row_bytes,
                              pk + (size_t)(k0 / 4) * a->n_blocks, a->n_blocks,
                              a->out + (size_t)k0 * a->d + r0, (size_t)a->d);
        for (int r = r0; r < r1; r++)
            for (int t0 = k0; t0 < a->n_tokens; t0 += 4) {
                const int nt = a->n_tokens - t0 < 4 ? a->n_tokens - t0 : 4;
                for (int t = 0; t < nt; t++) ap[t] = a->acts + (size_t)(t0 + t) * a->n_blocks;
                tn_dot_q4k_row_q8k_multi(a->w + (size_t)r * a->row_bytes, ap, nt, a->n_blocks,
                                         a->vnni, o);
                for (int t = 0; t < nt; t++) a->out[(size_t)(t0 + t) * a->d + r] = o[t];
            }
    }
}

/* The whole groups of 4 tokens in lane form, or NULL (fewer than 4 tokens,
 * OOM: the multi dot runs). */
static TN_THREAD_LOCAL TnThreadBuf s_q4k_lane;
static const void *q4k_lane_pack_tokens(const TnQ8KActBlock *acts, int nb, int n_tokens) {
    const int groups = n_tokens / 4;
    if (groups == 0) return NULL;
    Q4kLanePack *pk = (Q4kLanePack *)tn_thread_buf(
        &s_q4k_lane, (size_t)groups * (size_t)nb * sizeof(Q4kLanePack));
    if (!pk) return NULL;
    for (int g = 0; g < groups; g++)
        q4k_lane_pack(pk + (size_t)g * nb, acts + (size_t)g * 4 * nb, nb);
    return pk;
}
#endif

void parallel_matmul_q4k_tokens(float *out, const float *x, const uint8_t *w_q4k,
                                int n, int d, int n_tokens, ThreadPool *tp) {
    int n_blocks = n / Q4K_SUPER;
    if (n_tokens <= 0 || n_blocks <= 0) return;
    /* Not s_q8k: the per-token fallback below uses that one. */
    static TN_THREAD_LOCAL TnThreadBuf s_q8k_tokens;
    TnQ8KActBlock *acts = (TnQ8KActBlock *)tn_thread_buf(
        &s_q8k_tokens, (size_t)n_tokens * (size_t)n_blocks * sizeof(TnQ8KActBlock));
    if (!acts) {   /* OOM: fall back to per-token calls (same results) */
        for (int t = 0; t < n_tokens; t++)
            parallel_matmul_q4k(out + (size_t)t * d, x + (size_t)t * n, w_q4k, n, d, tp);
        return;
    }
    tn_quantize_q8k_rows(acts, x, n, n_tokens, tp);
    MatmulQ4KTokensArgs args = { out, w_q4k, acts, n_blocks, d, n_tokens,
                                 (size_t)n_blocks * Q4K_BYTES, tn_q4k_vnni_ok(), NULL };
#if Q4K_LANE
    if ((args.lane = q4k_lane_pack_tokens(acts, n_blocks, n_tokens)) != NULL) {
        const int units = (d + Q4KL_R - 1) / Q4KL_R;
        if (!tp) matmul_q4k_lane_task(&args, 0, 0, units);
        else threadpool_dispatch_chunked(tp, matmul_q4k_lane_task, &args, units, 0);
        return;
    }
#endif
    if (!tp) matmul_q4k_tokens_task(&args, 0, 0, d);
    else threadpool_dispatch(tp, matmul_q4k_tokens_task, &args, d);
}
