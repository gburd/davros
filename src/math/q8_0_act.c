/*
 * q8_0_act.c — Q8_0 activation quantization + integer row dots for Q5_0,
 * Q5_1 and Q8_0 weights (2026-10-21). See include/math/q8_0_act.h for why.
 *
 * Block layouts (GGUF, little-endian):
 *   Q5_0 (22 B / 32): d fp16 | qh u32 | qs[16]   w = ((nib | qh_bit<<4) - 16) * d
 *   Q5_1 (24 B / 32): d fp16 | m fp16 | qh u32 | qs[16]   w = (nib | qh_bit<<4) * d + m
 *   Q8_0 (34 B / 32): d fp16 | qs[32] int8                 w = q * d
 * Element j < 16 uses the low nibble of qs[j], j >= 16 the high nibble of
 * qs[j-16]; qh bit j is element j's 5th bit.
 *
 * AVX2 path = llama.cpp's ggml_vec_dot_q5_0_q8_0 / q5_1_q8_1 / q8_0_q8_0
 * shape (maddubs + madd). VNNI path (256-bit EVEX vpdpbusd, no ZMM so no
 * AVX-512 frequency licence) replaces maddubs+madd with one instruction;
 * Q5_0 runs unsigned (q+16) and subtracts 16*sum(a) once per block via the
 * precomputed activation sum, avoiding the sign trick entirely.
 */

#include "math/q8_0_act.h"
#include "math/q8_0_amx.h"
#include "memory/aligned_alloc.h"
#include "memory/thread_buf.h"
#include "math/cpu_features.h"
#include "math/matmul_rvv.h"
#include "core/gguf_reader.h"
#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#if TN_HAS_AVX2 || defined(__F16C__)
#  include <immintrin.h>
#endif
/* Below AVX2, x86-64 builds with SSSE3 (the x86-64-v2 baseline has it) run
 * the Q8_0 dots 16 bytes at a time: same sign trick, same int32 sums. */
#if !TN_HAS_AVX2 && defined(__SSSE3__)
#  include <tmmintrin.h>
#  define Q8A_SSSE3 1
#else
#  define Q8A_SSSE3 0
#endif
#include "math/neon_dot.h"
#include "math/act_rows.h"

#define Q4_0_BYTES 18
#define IQ4_NL_BYTES 18
#define Q4_1_BYTES 20
#define Q5_0_BYTES 22
#define Q5_1_BYTES 24
#define Q8_0_BYTES 34

/* 256-bit vpdpbusd comes in two encodings: EVEX (AVX512VNNI + AVX512VL) and
 * VEX (AVX-VNNI: Alder Lake and later client cores, which lack AVX-512).
 * Both compute the same thing.  The kernels that use it carry their ISA in a
 * target attribute (q8_0_act_vnni.inc, compiled once per encoding), so a
 * build at the AVX2 baseline (`make dist`) has them too, and
 * tn_q8_0_act_vnni_ok() picks the one the CPU runs.  MSVC has no target
 * attribute and needs none: under /arch:AVX2 it emits both encodings as
 * written (cl 19.52: vpdpbusd with a VEX prefix in the _vex kernels, EVEX in
 * the _evex ones). */
#if TN_HAS_AVX2 && (defined(__x86_64__) || defined(_M_X64)) && \
    ((defined(__clang__) && __clang_major__ >= (defined(__apple_build_version__) ? 13 : 12)) || \
     (!defined(__clang__) && defined(__GNUC__) && __GNUC__ >= 11) || \
     (!defined(__clang__) && defined(_MSC_VER)))
#  define Q8A_HAS_VNNI 1
#else
#  define Q8A_HAS_VNNI 0
#endif
#if defined(_MSC_VER) && !defined(__clang__)
#  define Q8A_TARGET(isa)
#else
#  define Q8A_TARGET(isa) __attribute__((target(isa)))
#endif
#define Q8A_VNNI_EVEX TN_Q8A_VNNI_EVEX
#define Q8A_VNNI_VEX  TN_Q8A_VNNI_VEX
#define Q8A_RVV       3   /* RISC-V vectors (matmul_rvv.c) */

/* Bytes ahead of each row that the four-row GEMV (q8_0_rows4) prefetches:
 * a decode step streams four rows at once, and the hardware prefetcher
 * follows fewer streams per core. On a Xeon 8488C (16 threads) 384 took
 * SmolLM2-1.7B Q8_0 decode from 58.9 to 61.3 tok/s, 768 to 60.2
 * (2026-11-29). */
#define Q8A_ROW_PREFETCH 384

/* Rows x tokens of Q8_0 dots per register tile (Q8T_R x Q8T_T accumulators). */
#define Q8T_R 4
#define Q8T_T 4
/* Rows of a Q4_0 / Q5_0 tile (with Q8T_T tokens): each pair keeps an 8-lane
 * float accumulator, so 2 rows x 4 tokens fill 8 of the 16 ymm registers. */
#define Q4T_R 2

static inline float q8a_f16(const uint8_t *p) {
    uint16_t h;
    memcpy(&h, p, 2);
#if defined(__F16C__)
    return _cvtsh_ss(h);
#elif TN_HAS_NEON
    return tn_neon_f16_to_f32(h);
#else
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 0x1f;
    uint32_t mant = (uint32_t)(h & 0x3ff);
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) { bits = sign; }
        else {         /* subnormal: renormalise */
            int e = -1;
            do { e++; mant <<= 1; } while ((mant & 0x400u) == 0);
            bits = sign | ((uint32_t)(112 - e) << 23) | ((mant & 0x3ffu) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f; memcpy(&f, &bits, 4); return f;
#endif
}

int tn_q8_0_act_vnni_ok(void) {
#if Q8A_HAS_VNNI
    /* DAVROS_Q8A_VNNI=0 forces the AVX2 path (A/B aid). Every thread that
     * dispatches asks, so the first call may come from several at once:
     * each stores the same value. */
    static atomic_int env = -1;
    int v = atomic_load(&env);
    if (v < 0) {
        const char *e = getenv("DAVROS_Q8A_VNNI");
        v = (e && e[0] == '0') ? 0 : 1;
        atomic_store(&env, v);
    }
    const TnCpuFeatures *f = tn_cpu_features_detect();
    if (!v) return 0;
    if (f->avx512vnni) return Q8A_VNNI_EVEX;
    if (f->avx_vnni) return Q8A_VNNI_VEX;
    return 0;
#elif TN_ARCH_RISCV
    return tn_cpu_use_rvv() ? Q8A_RVV : 0;
#else
    return 0;
#endif
}

#if Q8A_SSSE3
/* The exact int32 dot of 32 signed weight bytes with 32 activation bytes,
 * as the AVX2 kernel forms it: |w| times sign(w) * a, in 16-byte halves. */
static inline __m128i q8a_ssse3_dot16(__m128i w, __m128i a) {
    const __m128i p = _mm_maddubs_epi16(_mm_sign_epi8(w, w), _mm_sign_epi8(a, w));
    return _mm_madd_epi16(p, _mm_set1_epi16(1));
}

static inline int32_t q8a_ssse3_hsum(__m128i v) {
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0x4E));
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0xB1));
    return _mm_cvtsi128_si32(v);
}

static inline int32_t q8a_ssse3_dot32(const int8_t *w, const int8_t *a) {
    const __m128i s = _mm_add_epi32(
        q8a_ssse3_dot16(_mm_loadu_si128((const __m128i *)w), _mm_loadu_si128((const __m128i *)a)),
        q8a_ssse3_dot16(_mm_loadu_si128((const __m128i *)(w + 16)),
                        _mm_loadu_si128((const __m128i *)(a + 16))));
    return q8a_ssse3_hsum(s);
}
#endif

/* ── Activation quantization ─────────────────────────────────────────────── */

void tn_quantize_q8_0_act(TnQ8_0ActBlock *out, const float *x, int n_blocks) {
    for (int b = 0; b < n_blocks; b++) {
        const float *xb = x + (size_t)b * TN_Q8_0_BLOCK;
        TnQ8_0ActBlock *o = out + b;
#if TN_HAS_AVX2
        const __m256 sign = _mm256_set1_ps(-0.0f);
        __m256 v0 = _mm256_loadu_ps(xb),      v1 = _mm256_loadu_ps(xb + 8);
        __m256 v2 = _mm256_loadu_ps(xb + 16), v3 = _mm256_loadu_ps(xb + 24);
        __m256 m = _mm256_max_ps(_mm256_max_ps(_mm256_andnot_ps(sign, v0), _mm256_andnot_ps(sign, v1)),
                                 _mm256_max_ps(_mm256_andnot_ps(sign, v2), _mm256_andnot_ps(sign, v3)));
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_movehdup_ps(m4));
        const float amax = _mm_cvtss_f32(m4);
        const float d  = amax / 127.0f;
        const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
        const __m256 vid = _mm256_set1_ps(id);
        __m256i i0 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v0, vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        __m256i i1 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v1, vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        __m256i i2 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v2, vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        __m256i i3 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v3, vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        /* integer sum for s (before packing reorders lanes) */
        __m256i isum = _mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3));
        __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(isum), _mm256_extracti128_si256(isum, 1));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xB1));
        const int sum = _mm_cvtsi128_si32(s4);
        /* pack 32 x i32 -> 32 x i8 and undo the AVX2 in-lane interleave */
        __m256i p01 = _mm256_packs_epi32(i0, i1);
        __m256i p23 = _mm256_packs_epi32(i2, i3);
        __m256i p   = _mm256_packs_epi16(p01, p23);
        p = _mm256_permutevar8x32_epi32(p, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        _mm256_storeu_si256((__m256i *)o->qs, p);
        o->d = d;
        o->s = d * (float)sum;
#elif Q8A_SSSE3
        /* The scalar path below, four lanes at a time: cvtps rounds to
         * nearest even as nearbyintf does, and |x * id| <= 127 needs no
         * clamp. */
        const __m128 sign = _mm_set1_ps(-0.0f);
        __m128 v[8], m = _mm_setzero_ps();
        for (int k = 0; k < 8; k++) {
            v[k] = _mm_loadu_ps(xb + 4 * k);
            m = _mm_max_ps(m, _mm_andnot_ps(sign, v[k]));
        }
        m = _mm_max_ps(m, _mm_movehl_ps(m, m));
        m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
        const float amax = _mm_cvtss_f32(m);
        const float d  = amax / 127.0f;
        const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
        const __m128 vid = _mm_set1_ps(id);
        __m128i q[8], isum = _mm_setzero_si128();
        for (int k = 0; k < 8; k++) {
            q[k] = _mm_cvtps_epi32(_mm_mul_ps(v[k], vid));
            isum = _mm_add_epi32(isum, q[k]);
        }
        for (int h = 0; h < 2; h++) {
            const __m128i lo = _mm_packs_epi32(q[4 * h], q[4 * h + 1]);
            const __m128i hi = _mm_packs_epi32(q[4 * h + 2], q[4 * h + 3]);
            _mm_storeu_si128((__m128i *)(o->qs + 16 * h), _mm_packs_epi16(lo, hi));
        }
        o->d = d;
        o->s = d * (float)q8a_ssse3_hsum(isum);
#elif TN_HAS_NEON
        /* The scalar path below, four lanes at a time (2026-11-29): the same
         * amax (maxnm skips a NaN as the scalar compare does), d and id;
         * vcvtnq rounds to nearest even as nearbyintf does, and the clamp
         * runs on the integers, so every byte and s is the scalar path's. */
        float32x4_t v[8], m = vdupq_n_f32(0.0f);
        for (int k = 0; k < 8; k++) {
            v[k] = vld1q_f32(xb + 4 * k);
            m = vmaxnmq_f32(m, vabsq_f32(v[k]));
        }
        const float amax = vmaxnmvq_f32(m);
        const float d  = amax / 127.0f;
        const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
        const int32x4_t lim = vdupq_n_s32(127);
        int32x4_t q[8], isum = vdupq_n_s32(0);
        for (int k = 0; k < 8; k++) {
            q[k] = vcvtnq_s32_f32(vmulq_n_f32(v[k], id));
            q[k] = vmaxq_s32(vminq_s32(q[k], lim), vnegq_s32(lim));
            isum = vaddq_s32(isum, q[k]);
        }
        for (int h = 0; h < 2; h++) {
            const int16x8_t lo = vcombine_s16(vmovn_s32(q[4 * h]), vmovn_s32(q[4 * h + 1]));
            const int16x8_t hi = vcombine_s16(vmovn_s32(q[4 * h + 2]), vmovn_s32(q[4 * h + 3]));
            vst1q_s8(o->qs + 16 * h, vcombine_s8(vmovn_s16(lo), vmovn_s16(hi)));
        }
        o->d = d;
        o->s = d * (float)vaddvq_s32(isum);
#else
        float amax = 0.0f;
        for (int i = 0; i < TN_Q8_0_BLOCK; i++) {
            float a = fabsf(xb[i]);
            if (a > amax) amax = a;
        }
        const float d  = amax / 127.0f;
        const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
        int sum = 0;
        for (int i = 0; i < TN_Q8_0_BLOCK; i++) {
            int q = (int)nearbyintf(xb[i] * id);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            o->qs[i] = (int8_t)q;
            sum += q;
        }
        o->d = d;
        o->s = d * (float)sum;
#endif
    }
}

/* ── AVX2 helpers (llama.cpp ggml-cpu/arch/x86 shapes) ───────────────────── */
#if TN_HAS_AVX2
static inline __m256i q8a_nibbles32(const uint8_t *qs) {
    const __m128i t = _mm_loadu_si128((const __m128i *)qs);
    return _mm256_and_si256(_mm256_set1_epi8(0x0F), _mm256_set_m128i(_mm_srli_epi16(t, 4), t));
}
/* byte i = 0xFF iff bit i of the 32-bit qh is set */
static inline __m256i q8a_bits32(const uint8_t *qhp) {
    uint32_t qh; memcpy(&qh, qhp, 4);
    const __m256i shuf = _mm256_set_epi64x(0x0303030303030303LL, 0x0202020202020202LL,
                                           0x0101010101010101LL, 0x0000000000000000LL);
    __m256i b = _mm256_shuffle_epi8(_mm256_set1_epi32((int)qh), shuf);
    b = _mm256_or_si256(b, _mm256_set1_epi64x(0x7fbfdfeff7fbfdfeLL));
    return _mm256_cmpeq_epi8(b, _mm256_set1_epi64x(-1));
}
static inline float q8a_hsum8(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}
/* unsigned u8 x signed i8 -> 8 x i32 pair sums (AVX2) */
static inline __m256i q8a_dot_us(__m256i u, __m256i s) {
    return _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1));
}
static inline int32_t q8a_hsum_i32(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}
/* 8 int32 vectors -> one vector of their 8 horizontal sums, in order. */
static inline __m256i q8a_reduce8(const __m256i v[8]) {
    const __m256i ab = _mm256_hadd_epi32(_mm256_hadd_epi32(v[0], v[1]), _mm256_hadd_epi32(v[2], v[3]));
    const __m256i cd = _mm256_hadd_epi32(_mm256_hadd_epi32(v[4], v[5]), _mm256_hadd_epi32(v[6], v[7]));
    return _mm256_add_epi32(_mm256_permute2x128_si256(ab, cd, 0x20),
                            _mm256_permute2x128_si256(ab, cd, 0x31));
}
#endif

#if Q8A_HAS_VNNI
#  define Q8A_VNNI_FN(name) q8a_##name##_evex
#  define Q8A_VNNI_TARGET Q8A_TARGET("avx512vnni,avx512vl,avx2,fma,f16c")
#  define Q8A_DPBUSD(acc, u, s) _mm256_dpbusd_epi32((acc), (u), (s))
#  include "q8_0_act_vnni.inc"
#  undef Q8A_VNNI_FN
#  undef Q8A_VNNI_TARGET
#  undef Q8A_DPBUSD
#  define Q8A_VNNI_FN(name) q8a_##name##_vex
#  define Q8A_VNNI_TARGET Q8A_TARGET("avxvnni,avx2,fma,f16c")
#  define Q8A_DPBUSD(acc, u, s) _mm256_dpbusd_avx_epi32((acc), (u), (s))
#  include "q8_0_act_vnni.inc"
#  undef Q8A_VNNI_FN
#  undef Q8A_VNNI_TARGET
#  undef Q8A_DPBUSD
#endif

/* ── NEON helpers (2026-11-20) ─────────────────────────────────────────────
 * Each block's integer dot is exact, so these kernels give the scalar
 * paths' bits: the float update per block is the same expression. */
/* fmaf(a, b, c), correctly rounded, for builds without the FMA
 * instruction (glibc's fmaf there is a software routine of ~40 ns, 2026-11-26
 * on a Xeon E5 v2: more than the block's 32 multiply-adds).  The product of
 * two floats is exact in a double; the sum p + c is formed with its rounding
 * error (TwoSum), and when that error is not zero the sum's last bit is set
 * (round to odd), so the one rounding to float gives fmaf's bits.  Only the
 * paths below AVX2 call it. */
#if !TN_HAS_AVX2
static inline float q8a_fmaf(float a, float b, float c) {
#if defined(__FMA__) || TN_HAS_NEON || TN_ARCH_RISCV
    return fmaf(a, b, c);
#else
    const double p = (double)a * (double)b, cd = (double)c;
    const double s = p + cd;
    const double t = s - p;
    const double err = (p - (s - t)) + (cd - t);
    uint64_t bits;
    memcpy(&bits, &s, sizeof(bits));
    /* err > 0 || err < 0, not err != 0: false for a NaN (an inf input). */
    if ((err > 0.0 || err < 0.0) && !(bits & 1u)) {
        /* s is even: moving it toward the exact sum by one ulp makes it odd. */
        bits = (err > 0.0) == (s > 0.0) ? bits + 1u : bits - 1u;
        double so;
        memcpy(&so, &bits, sizeof(so));
        return (float)so;
    }
    return (float)s;
#endif
}
#endif

#if TN_HAS_NEON && !TN_HAS_AVX2
/* 32 x 5-bit unsigned codes of a Q5_0 / Q5_1 block: nibbles | qh bit << 4.
 * Element j < 16 is the low nibble of qs[j], j >= 16 the high nibble of
 * qs[j - 16]; bit j of qh is element j's fifth bit. */
static inline void q8a_neon_q5_codes(const uint8_t *qhp, const uint8_t *qs, uint8x16_t *c0,
                                     uint8x16_t *c1) {
    static const uint8_t k_bit[16] = { 1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128 };
    const uint8x16_t bit = vld1q_u8(k_bit), h5 = vdupq_n_u8(0x10);
    const uint8x16_t q = vld1q_u8(qs);
    const uint8x16_t b0 = vcombine_u8(vdup_n_u8(qhp[0]), vdup_n_u8(qhp[1]));
    const uint8x16_t b1 = vcombine_u8(vdup_n_u8(qhp[2]), vdup_n_u8(qhp[3]));
    *c0 = vorrq_u8(vandq_u8(q, vdupq_n_u8(0x0F)), vandq_u8(vtstq_u8(b0, bit), h5));
    *c1 = vorrq_u8(vshrq_n_u8(q, 4), vandq_u8(vtstq_u8(b1, bit), h5));
}

/* Exact int32 dot of 32 signed weight bytes w0|w1 with an activation block. */
static inline int32_t q8a_neon_dot32(int8x16_t w0, int8x16_t w1, const int8_t *a) {
    int32x4_t acc = tn_neon_dot_s8(vdupq_n_s32(0), w0, vld1q_s8(a));
    acc = tn_neon_dot_s8(acc, w1, vld1q_s8(a + 16));
    return vaddvq_s32(acc);
}
#endif

/* ── Q4_0 / Q4_1 (2026-11-20; were dequantized to F32 at load) ────────────
 *   Q4_0 (18 B / 32): d fp16 | qs[16]            w = (nib - 8) * d
 *   Q4_1 (20 B / 32): d fp16 | m fp16 | qs[16]   w = nib * d + m
 * Element j < 16 is the low nibble of qs[j], j >= 16 the high nibble of
 * qs[j - 16], as in Q5_0. */
float tn_dot_q4_0_q8_0(const uint8_t *row, const TnQ8_0ActBlock *a, int nb, int vnni) {
    float sum = 0.0f;
    (void)vnni;
#if TN_HAS_AVX2
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * Q4_0_BYTES;
        const __m256i qx = _mm256_sub_epi8(q8a_nibbles32(blk + 2), _mm256_set1_epi8(8));
        const __m256i qa = _mm256_loadu_si256((const __m256i *)a[b].qs);
        const __m256i p = q8a_dot_us(_mm256_sign_epi8(qx, qx), _mm256_sign_epi8(qa, qx));
        acc = _mm256_fmadd_ps(_mm256_set1_ps(q8a_f16(blk) * a[b].d), _mm256_cvtepi32_ps(p), acc);
    }
    sum = q8a_hsum8(acc);
#else
#  if TN_ARCH_RISCV
    if (vnni == Q8A_RVV) return tn_rvv_dot_q4_0_q8_0(row, a, nb);
#  endif
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * Q4_0_BYTES;
        const uint8_t *qs = blk + 2;
#  if TN_HAS_NEON
        const uint8x16_t q = vld1q_u8(qs);
        const int8x16_t off = vdupq_n_s8(8);
        const int32_t si = q8a_neon_dot32(
            vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, vdupq_n_u8(0x0F))), off),
            vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), off), a[b].qs);
        /* Block-exact, as Q8_0: the NEON lane tile (q45_lane_tile) gives
         * these bits, whatever the compiler contracts. */
        sum = q8a_fmaf(q8a_f16(blk) * a[b].d, (float)si, sum);
#  else
        int32_t si = 0;
        for (int j = 0; j < 16; j++)
            si += ((qs[j] & 0x0F) - 8) * a[b].qs[j] + ((qs[j] >> 4) - 8) * a[b].qs[j + 16];
        sum += q8a_f16(blk) * a[b].d * (float)si;
#  endif
    }
#endif
    return sum;
}

float tn_dot_q4_1_q8_0(const uint8_t *row, const TnQ8_0ActBlock *a, int nb, int vnni) {
    float sum = 0.0f, mins = 0.0f;
    (void)vnni;
#if TN_HAS_AVX2
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * Q4_1_BYTES;
        const __m256i qa = _mm256_loadu_si256((const __m256i *)a[b].qs);
        const __m256i p = q8a_dot_us(q8a_nibbles32(blk + 4), qa);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(q8a_f16(blk) * a[b].d), _mm256_cvtepi32_ps(p), acc);
        mins += q8a_f16(blk + 2) * a[b].s;
    }
    sum = q8a_hsum8(acc);
#else
#  if TN_ARCH_RISCV
    if (vnni == Q8A_RVV) return tn_rvv_dot_q4_1_q8_0(row, a, nb);
#  endif
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * Q4_1_BYTES;
        const uint8_t *qs = blk + 4;
#  if TN_HAS_NEON
        const uint8x16_t q = vld1q_u8(qs);
        const int32_t si = q8a_neon_dot32(vreinterpretq_s8_u8(vandq_u8(q, vdupq_n_u8(0x0F))),
                                          vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), a[b].qs);
#  else
        int32_t si = 0;
        for (int j = 0; j < 16; j++)
            si += (qs[j] & 0x0F) * a[b].qs[j] + (qs[j] >> 4) * a[b].qs[j + 16];
#  endif
        sum += q8a_f16(blk) * a[b].d * (float)si;
        mins += q8a_f16(blk + 2) * a[b].s;
    }
#endif
    return sum + mins;
}

/* ── IQ4_NL (2026-12-02) ─────────────────────────────────────────────────── */
/* 32 weights a block, an f16 d and 16 bytes of 4-bit indices into
 * llama.cpp's kvalues_iq4nl (element j the low nibble of byte j, j + 16
 * the high one). Block-exact, as Q8_0: fmaf(dw * da, isum, acc) per block
 * with isum the exact int32 dot, so every form gives the same bits. */
static const int8_t q8a_iq4nl[16] = { -127, -104, -83, -65, -49, -35, -22, -10,
                                      1,    13,   25,  38,  53,  69,  89,  113 };

float tn_dot_iq4nl_q8_0(const uint8_t *row, const TnQ8_0ActBlock *a, int nb) {
    float acc = 0.0f;
#if TN_HAS_AVX2
    const __m128i tab = _mm_loadu_si128((const __m128i *)q8a_iq4nl), m4 = _mm_set1_epi8(0x0F);
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * IQ4_NL_BYTES;
        const __m128i q = _mm_loadu_si128((const __m128i *)(blk + 2));
        const __m256i v = _mm256_set_m128i(
            _mm_shuffle_epi8(tab, _mm_and_si128(_mm_srli_epi16(q, 4), m4)),
            _mm_shuffle_epi8(tab, _mm_and_si128(q, m4)));
        const __m256i qa = _mm256_loadu_si256((const __m256i *)a[b].qs);
        const __m256i p = q8a_dot_us(_mm256_sign_epi8(v, v), _mm256_sign_epi8(qa, v));
        acc = fmaf(q8a_f16(blk) * a[b].d, (float)q8a_hsum_i32(p), acc);
    }
#else
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * IQ4_NL_BYTES;
#  if TN_HAS_NEON
        const int8x16_t tab = vld1q_s8(q8a_iq4nl);
        const uint8x16_t q = vld1q_u8(blk + 2);
        const int32_t si = q8a_neon_dot32(vqtbl1q_s8(tab, vandq_u8(q, vdupq_n_u8(0x0F))),
                                          vqtbl1q_s8(tab, vshrq_n_u8(q, 4)), a[b].qs);
#  else
        int32_t si = 0;
        for (int j = 0; j < 16; j++)
            si += q8a_iq4nl[blk[2 + j] & 0x0F] * a[b].qs[j] +
                  q8a_iq4nl[blk[2 + j] >> 4] * a[b].qs[j + 16];
#  endif
        acc = q8a_fmaf(q8a_f16(blk) * a[b].d, (float)si, acc);
    }
#endif
    return acc;
}

/* ── Q5_0 ─────────────────────────────────────────────────────────────────── */
float tn_dot_q5_0_q8_0(const uint8_t *row, const TnQ8_0ActBlock *a, int nb, int vnni) {
#if TN_HAS_AVX2
    __m256 acc = _mm256_setzero_ps();
#  if Q8A_HAS_VNNI
    if (vnni == Q8A_VNNI_EVEX) return q8a_dot_q5_0_evex(row, a, nb);
    if (vnni == Q8A_VNNI_VEX)  return q8a_dot_q5_0_vex(row, a, nb);
#  endif
    (void)vnni;
    const __m256i hf = _mm256_set1_epi8((char)0xF0);
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * Q5_0_BYTES;
        const float dw = q8a_f16(blk);
        __m256i qx = _mm256_or_si256(q8a_nibbles32(blk + 6),
                                     _mm256_andnot_si256(q8a_bits32(blk + 2), hf));
        const __m256i qa = _mm256_loadu_si256((const __m256i *)a[b].qs);
        const __m256i p = q8a_dot_us(_mm256_sign_epi8(qx, qx), _mm256_sign_epi8(qa, qx));
        acc = _mm256_fmadd_ps(_mm256_set1_ps(dw * a[b].d), _mm256_cvtepi32_ps(p), acc);
    }
    return q8a_hsum8(acc);
#else
#  if TN_ARCH_RISCV
    if (vnni == Q8A_RVV) return tn_rvv_dot_q5_0_q8_0(row, a, nb);
#  endif
    (void)vnni;
    float sum = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * Q5_0_BYTES;
        const float dw = q8a_f16(blk);
#  if TN_HAS_NEON
        uint8x16_t c0, c1;
        q8a_neon_q5_codes(blk + 2, blk + 6, &c0, &c1);
        const int8x16_t off = vdupq_n_s8(16);
        const int32_t si = q8a_neon_dot32(vsubq_s8(vreinterpretq_s8_u8(c0), off),
                                          vsubq_s8(vreinterpretq_s8_u8(c1), off), a[b].qs);
        sum = q8a_fmaf(dw * a[b].d, (float)si, sum);   /* block-exact, as Q4_0 above */
#  else
        uint32_t qh; memcpy(&qh, blk + 2, 4);
        const uint8_t *qs = blk + 6;
        int32_t si = 0;
        for (int j = 0; j < 16; j++) {
            int q0 = (int)((qs[j] & 0x0F) | (((qh >> j) & 1u) << 4)) - 16;
            int q1 = (int)((qs[j] >> 4)   | (((qh >> (j + 16)) & 1u) << 4)) - 16;
            si += q0 * a[b].qs[j] + q1 * a[b].qs[j + 16];
        }
        sum += dw * a[b].d * (float)si;
#  endif
    }
    return sum;
#endif
}

/* ── Q5_1 ─────────────────────────────────────────────────────────────────── */
float tn_dot_q5_1_q8_0(const uint8_t *row, const TnQ8_0ActBlock *a, int nb, int vnni) {
    float mins = 0.0f;
#if TN_HAS_AVX2
#  if Q8A_HAS_VNNI
    if (vnni == Q8A_VNNI_EVEX) return q8a_dot_q5_1_evex(row, a, nb);
    if (vnni == Q8A_VNNI_VEX)  return q8a_dot_q5_1_vex(row, a, nb);
#  endif
    __m256 acc = _mm256_setzero_ps();
    const __m256i hb = _mm256_set1_epi8(0x10);
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * Q5_1_BYTES;
        const float dw = q8a_f16(blk), mw = q8a_f16(blk + 2);
        const __m256i u = _mm256_or_si256(q8a_nibbles32(blk + 8),
                                          _mm256_and_si256(q8a_bits32(blk + 4), hb));
        const __m256i qa = _mm256_loadu_si256((const __m256i *)a[b].qs);
        const __m256i p = q8a_dot_us(u, qa);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(dw * a[b].d), _mm256_cvtepi32_ps(p), acc);
        mins += mw * a[b].s;
    }
    (void)vnni;
    return q8a_hsum8(acc) + mins;
#else
#  if TN_ARCH_RISCV
    if (vnni == Q8A_RVV) return tn_rvv_dot_q5_1_q8_0(row, a, nb);
#  endif
    (void)vnni;
    float sum = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * Q5_1_BYTES;
        const float dw = q8a_f16(blk), mw = q8a_f16(blk + 2);
#  if TN_HAS_NEON
        uint8x16_t c0, c1;   /* 0..31: fits a signed byte */
        q8a_neon_q5_codes(blk + 4, blk + 8, &c0, &c1);
        const int32_t si = q8a_neon_dot32(vreinterpretq_s8_u8(c0), vreinterpretq_s8_u8(c1),
                                          a[b].qs);
#  else
        uint32_t qh; memcpy(&qh, blk + 4, 4);
        const uint8_t *qs = blk + 8;
        int32_t si = 0;
        for (int j = 0; j < 16; j++) {
            int q0 = (int)((qs[j] & 0x0F) | (((qh >> j) & 1u) << 4));
            int q1 = (int)((qs[j] >> 4)   | (((qh >> (j + 16)) & 1u) << 4));
            si += q0 * a[b].qs[j] + q1 * a[b].qs[j + 16];
        }
#  endif
        sum += dw * a[b].d * (float)si;
        mins += mw * a[b].s;
    }
    return sum + mins;
#endif
}

/* ── Q8_0 ─────────────────────────────────────────────────────────────────── */

/* Block-exact (2026-11-14): sum over blocks, in order, of
 * fmaf(dw * da, (float)isum, acc), with isum the exact int32 dot of the
 * block. The 4x4 tile, the AMX tile (q8_0_amx.c) and the scalar path give
 * the same bits, so a token's result does not depend on the kernel or the
 * batch that computed it. (The per-lane float accumulation before this is
 * not reproducible by a tile kernel that reduces per block.) */

float tn_dot_q8_0_q8_0(const uint8_t *row, const TnQ8_0ActBlock *a, int nb, int vnni) {
    float acc = 0.0f;
#if TN_HAS_AVX2
#  if Q8A_HAS_VNNI
    if (vnni == Q8A_VNNI_EVEX) return q8a_dot_q8_0_evex(row, a, nb);
    if (vnni == Q8A_VNNI_VEX)  return q8a_dot_q8_0_vex(row, a, nb);
#  endif
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * Q8_0_BYTES;
        const __m256i qw = _mm256_loadu_si256((const __m256i *)(blk + 2));
        const __m256i qa = _mm256_loadu_si256((const __m256i *)a[b].qs);
        const __m256i ax = _mm256_sign_epi8(qw, qw);
        const __m256i sy = _mm256_sign_epi8(qa, qw);
        const __m256i p = q8a_dot_us(ax, sy);
        acc = fmaf(q8a_f16(blk) * a[b].d, (float)q8a_hsum_i32(p), acc);
    }
#else
#  if TN_ARCH_RISCV
    if (vnni == Q8A_RVV) return tn_rvv_dot_q8_0_q8_0(row, a, nb);
#  endif
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * Q8_0_BYTES;
        const int8_t *qw = (const int8_t *)(blk + 2);
#  if TN_HAS_NEON
        const int32_t si = q8a_neon_dot32(vld1q_s8(qw), vld1q_s8(qw + 16), a[b].qs);
#  elif Q8A_SSSE3
        const int32_t si = q8a_ssse3_dot32(qw, a[b].qs);
#  else
        int32_t si = 0;
        for (int j = 0; j < TN_Q8_0_BLOCK; j++) si += qw[j] * a[b].qs[j];
#  endif
        acc = q8a_fmaf(q8a_f16(blk) * a[b].d, (float)si, acc);
    }
#endif
    (void)vnni;
    return acc;
}

/* ── Whole-matrix GEMV over the thread pool ──────────────────────────────── */

typedef struct {
    float *out;
    const uint8_t *w;
    const TnQ8_0ActBlock *acts;
    size_t row_bytes;
    int n_blocks, type, vnni;
    int d;                        /* rows (parallel_matmul_q8a_multi) */
} Q8AArgs;

#if TN_HAS_AVX2
/* Four rows of tn_dot_q8_0_q8_0 against one activation (2026-11-14): the
 * activation block is loaded once for the four rows and the four int32
 * block sums are reduced together (two hadds), then scaled with one fma
 * per row and block, in tn_dot_q8_0_q8_0's order (bit-identical to it). */
static void q8_0_rows4(const uint8_t *row0, size_t row_bytes, const TnQ8_0ActBlock *a,
                       int nb, int vnni, float *out) {
#  if Q8A_HAS_VNNI
    if (vnni == Q8A_VNNI_EVEX) { q8a_rows4_evex(row0, row_bytes, a, nb, out); return; }
    if (vnni == Q8A_VNNI_VEX)  { q8a_rows4_vex(row0, row_bytes, a, nb, out); return; }
#  endif
    __m128 acc = _mm_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const uint8_t *bk = row0 + (size_t)b * Q8_0_BYTES;
        for (int r = 0; r < 4; r++) TN_PREFETCH_T0(bk + (size_t)r * row_bytes + Q8A_ROW_PREFETCH);
        const __m256i qa = _mm256_loadu_si256((const __m256i *)a[b].qs);
        __m256i p[4];
        for (int r = 0; r < 4; r++) {
            const __m256i qw = _mm256_loadu_si256((const __m256i *)(bk + (size_t)r * row_bytes + 2));
            p[r] = q8a_dot_us(_mm256_sign_epi8(qw, qw), _mm256_sign_epi8(qa, qw));
        }
        const __m256i h = _mm256_hadd_epi32(_mm256_hadd_epi32(p[0], p[1]), _mm256_hadd_epi32(p[2], p[3]));
        const __m128i s = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
        const __m128 dw = _mm_setr_ps(q8a_f16(bk), q8a_f16(bk + row_bytes),
                                      q8a_f16(bk + 2 * row_bytes), q8a_f16(bk + 3 * row_bytes));
        acc = _mm_fmadd_ps(_mm_mul_ps(dw, _mm_set1_ps(a[b].d)), _mm_cvtepi32_ps(s), acc);
    }
    (void)vnni;
    _mm_storeu_ps(out, acc);
}
#elif Q8A_SSSE3
/* The SSSE3 form of the four-row dot: the activation block is loaded once
 * for the four rows, their int32 sums are reduced together, and each row's
 * sum is scaled with the block fmaf, so every row keeps
 * tn_dot_q8_0_q8_0's bits. */
static void q8_0_rows4(const uint8_t *row0, size_t row_bytes, const TnQ8_0ActBlock *a,
                       int nb, int vnni, float *out) {
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    (void)vnni;
    for (int b = 0; b < nb; b++) {
        const uint8_t *bk = row0 + (size_t)b * Q8_0_BYTES;
        const __m128i a0 = _mm_loadu_si128((const __m128i *)a[b].qs);
        const __m128i a1 = _mm_loadu_si128((const __m128i *)(a[b].qs + 16));
        __m128i p[4];
        for (int r = 0; r < 4; r++) {
            const uint8_t *w = bk + (size_t)r * row_bytes + 2;
            p[r] = _mm_add_epi32(q8a_ssse3_dot16(_mm_loadu_si128((const __m128i *)w), a0),
                                 q8a_ssse3_dot16(_mm_loadu_si128((const __m128i *)(w + 16)), a1));
        }
        int32_t s[4];
        _mm_storeu_si128((__m128i *)s, _mm_hadd_epi32(_mm_hadd_epi32(p[0], p[1]),
                                                      _mm_hadd_epi32(p[2], p[3])));
        for (int r = 0; r < 4; r++)
            acc[r] = q8a_fmaf(q8a_f16(bk + (size_t)r * row_bytes) * a[b].d, (float)s[r], acc[r]);
    }
    memcpy(out, acc, sizeof(acc));
}
#endif

static void q8a_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const Q8AArgs *a = (const Q8AArgs *)arg;
#if TN_HAS_AVX2 || Q8A_SSSE3
    if (a->type == GGUF_TYPE_Q8_0)
        for (; start + 4 <= end; start += 4)
            q8_0_rows4(a->w + (size_t)start * a->row_bytes, a->row_bytes, a->acts,
                       a->n_blocks, a->vnni, a->out + start);
#endif
    for (int r = start; r < end; r++) {
        const uint8_t *row = a->w + (size_t)r * a->row_bytes;
        float v;
        switch (a->type) {
        case GGUF_TYPE_Q4_0: v = tn_dot_q4_0_q8_0(row, a->acts, a->n_blocks, a->vnni); break;
        case GGUF_TYPE_Q4_1: v = tn_dot_q4_1_q8_0(row, a->acts, a->n_blocks, a->vnni); break;
        case GGUF_TYPE_IQ4_NL: v = tn_dot_iq4nl_q8_0(row, a->acts, a->n_blocks); break;
        case GGUF_TYPE_Q5_0: v = tn_dot_q5_0_q8_0(row, a->acts, a->n_blocks, a->vnni); break;
        case GGUF_TYPE_Q5_1: v = tn_dot_q5_1_q8_0(row, a->acts, a->n_blocks, a->vnni); break;
        default:             v = tn_dot_q8_0_q8_0(row, a->acts, a->n_blocks, a->vnni); break;
        }
        a->out[r] = v;
    }
}

/* x quantized, one buffer per dispatching thread (memory/thread_buf.h) */
static TN_THREAD_LOCAL TnThreadBuf s_q8a;

int parallel_matmul_q8a(float *out, const float *x, const uint8_t *w,
                        int gguf_type, int n, int d, ThreadPool *tp) {
    size_t blk;
    switch (gguf_type) {
    case GGUF_TYPE_Q4_0: blk = Q4_0_BYTES; break;
    case GGUF_TYPE_Q4_1: blk = Q4_1_BYTES; break;
    case GGUF_TYPE_IQ4_NL: blk = IQ4_NL_BYTES; break;
    case GGUF_TYPE_Q5_0: blk = Q5_0_BYTES; break;
    case GGUF_TYPE_Q5_1: blk = Q5_1_BYTES; break;
    case GGUF_TYPE_Q8_0: blk = Q8_0_BYTES; break;
    default: return -1;
    }
    if (n <= 0 || n % TN_Q8_0_BLOCK != 0 || d <= 0) return -1;
    const int nb = n / TN_Q8_0_BLOCK;
    TnQ8_0ActBlock *acts = (TnQ8_0ActBlock *)tn_thread_buf(&s_q8a, (size_t)nb * sizeof(TnQ8_0ActBlock));
    if (!acts) return -1;
    tn_quantize_q8_0_act(acts, x, nb);
    Q8AArgs a = { out, w, acts, (size_t)nb * blk, nb, gguf_type, tn_q8_0_act_vnni_ok(), d };
    if (tp) threadpool_dispatch(tp, q8a_task, &a, d);
    else    q8a_task(&a, 0, 0, d);
    return 0;
}

/* Several Q8_0 matrices over the same input (2026-11-15): Q, K and V, or
 * gate and up. The rows of all of them are one index space split once
 * across the pool, so one dispatch and one barrier replace m, and the
 * input is quantized once. Units of 4 rows (q8_0_rows4); a matrix whose
 * row count is not a multiple of 4 keeps its last rows in its own unit. */
typedef struct {
    const Q8AArgs *mats;
    const int *first_unit;   /* [m + 1]: unit index where matrix i starts */
    int m;
} Q8AMultiArgs;

static void q8a_multi_task(void *arg, int thread_id, int start, int end) {
    const Q8AMultiArgs *a = (const Q8AMultiArgs *)arg;
    int i = 0;
    while (i + 1 < a->m && a->first_unit[i + 1] <= start) i++;
    for (int u = start; u < end; ) {
        while (u >= a->first_unit[i + 1]) i++;
        const Q8AArgs *ma = &a->mats[i];
        int u_end = end < a->first_unit[i + 1] ? end : a->first_unit[i + 1];
        int r0 = (u - a->first_unit[i]) * 4;
        int r1 = (u_end - a->first_unit[i]) * 4;
        q8a_task((void *)ma, thread_id, r0, r1 < ma->d ? r1 : ma->d);
        u = u_end;
    }
}

int parallel_matmul_q8a_multi(float *const *outs, const float *x, const uint8_t *const *ws,
                              const int *ds, int m, int n, ThreadPool *tp) {
    if (m <= 0 || m > 4 || n <= 0 || n % TN_Q8_0_BLOCK != 0) return -1;
    const int nb = n / TN_Q8_0_BLOCK;
    TnQ8_0ActBlock *acts = (TnQ8_0ActBlock *)tn_thread_buf(&s_q8a, (size_t)nb * sizeof(TnQ8_0ActBlock));
    if (!acts) return -1;
    tn_quantize_q8_0_act(acts, x, nb);
    Q8AArgs mats[4];
    int first[5] = { 0 };
    const int vnni = tn_q8_0_act_vnni_ok();
    for (int i = 0; i < m; i++) {
        if (ds[i] <= 0) return -1;
        Q8AArgs a = { outs[i], ws[i], acts, (size_t)nb * Q8_0_BYTES, nb, GGUF_TYPE_Q8_0, vnni, ds[i] };
        mats[i] = a;
        first[i + 1] = first[i] + (ds[i] + 3) / 4;
    }
    Q8AMultiArgs ma = { mats, first, m };
    if (tp) threadpool_dispatch(tp, q8a_multi_task, &ma, first[m]);
    else    q8a_multi_task(&ma, 0, 0, first[m]);
    return 0;
}

/* ── Multi-token GEMM (Phase 23 batched decode, 2026-10-22) ────────────────
 * x is [n_tokens][n], out [n_tokens][d]. Every token's activations are
 * quantized once; each weight row is then read from memory once and dotted
 * against all tokens while it is still in L1 -- the per-token fallback read
 * the whole matrix n_tokens times. Q8_0 runs 4x4 register tiles
 * (q8_0_tile); each row's result is bit-identical to parallel_matmul_q8a()
 * for that token (tests/test_q8a_tokens.c). */

typedef struct {
    float *out;
    const uint8_t *w;
    const TnQ8_0ActBlock *acts;   /* [n_tokens][n_blocks] */
    size_t row_bytes;
    int n_blocks, type, vnni, n_tokens, d;
    const uint8_t *amx;           /* AMX-packed token groups (q8_0_amx.h), or NULL */
    size_t amx_group_bytes;
    const void *lane;             /* Q8aLanePack groups of 4 tokens (NEON dotprod), or NULL */
    int i8mm;                     /* lane is in the i8mm layout: q8a_mm_tile_t runs */
    size_t ld;                    /* out's stride: token k's d results at out + k * ld */
    uint8_t *panel;               /* IQ4_NL: per participant, a panel of rows as Q8_0 */
    size_t panel_bytes;
} Q8ATokensArgs;

/* Tokens from which a Q8_0 multi-token GEMM runs on AMX. At 4 tokens the
 * 16x16 tile is a quarter used and still about 1.4x the VNNI 4x4 tile on a
 * Sapphire Rapids core; at 16, 4x. */
#define Q8_AMX_MIN_TOKENS 4
#define Q8_AMX_ROWS 16

/* One unit = 16 weight rows x every token, on the tile unit; a last unit
 * of fewer rows runs the row dots. */
static void q8a_amx_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const Q8ATokensArgs *a = (const Q8ATokensArgs *)arg;
    tn_q8_0_amx_begin();
    for (int u = start; u < end; u++) {
        const int r0 = u * Q8_AMX_ROWS;
        if (r0 + Q8_AMX_ROWS <= a->d) {
            for (int k0 = 0; k0 < a->n_tokens; k0 += 16)
                tn_q8_0_amx_16x16(a->w + (size_t)r0 * a->row_bytes, a->row_bytes, a->n_blocks,
                                  a->amx + (size_t)(k0 / 16) * a->amx_group_bytes,
                                  a->n_tokens - k0 < 16 ? a->n_tokens - k0 : 16,
                                  a->out + (size_t)k0 * a->ld + r0, a->ld);
            continue;
        }
        for (int r = r0; r < a->d; r++)
            for (int k = 0; k < a->n_tokens; k++)
                a->out[(size_t)k * a->ld + r] =
                    tn_dot_q8_0_q8_0(a->w + (size_t)r * a->row_bytes,
                                     a->acts + (size_t)k * a->n_blocks, a->n_blocks, a->vnni);
    }
    tn_q8_0_amx_end();
}

#if TN_HAS_AVX2
/* Q8T_R weight rows x Q8T_T tokens of tn_dot_q8_0_q8_0 at once (2026-11-11):
 * each weight block is loaded, its scale converted and its sign/offset form
 * made once for Q8T_T tokens, and each activation block once for Q8T_R rows.
 * Block-exact (2026-11-14): the 16 pairs' int32 block sums are reduced
 * across lanes per block (two reduce8), then scaled with one fma per pair
 * and block, in tn_dot_q8_0_q8_0's order, so each result is bit-identical
 * to it. The VNNI form (q8_0_act_vnni.inc) offsets the weights to unsigned
 * (w ^ 0x80 = w + 128) and starts each dpbusd at -128 * the activation lane
 * sums, which leaves the exact signed sum without the per-pair sign step. */
static void q8_0_tile(const uint8_t *row0, size_t row_bytes, const TnQ8_0ActBlock *act0,
                      int nb, int vnni, float *out, size_t out_stride) {
#  if Q8A_HAS_VNNI
    if (vnni == Q8A_VNNI_EVEX) { q8a_tile_evex(row0, row_bytes, act0, nb, out, out_stride); return; }
    if (vnni == Q8A_VNNI_VEX)  { q8a_tile_vex(row0, row_bytes, act0, nb, out, out_stride); return; }
#  endif
    /* Pair (r, t) is lane 4 * (r % 2) + t of acc[r / 2]. */
    __m256 acc[2] = { _mm256_setzero_ps(), _mm256_setzero_ps() };
    for (int b = 0; b < nb; b++) {
        float dw[Q8T_R], da[Q8T_T];
        __m256i qw[Q8T_R], qa[Q8T_T], p[Q8T_R * Q8T_T];
        for (int r = 0; r < Q8T_R; r++) {
            const uint8_t *blk = row0 + (size_t)r * row_bytes + (size_t)b * Q8_0_BYTES;
            dw[r] = q8a_f16(blk);
            qw[r] = _mm256_loadu_si256((const __m256i *)(blk + 2));
        }
        for (int t = 0; t < Q8T_T; t++) {
            const TnQ8_0ActBlock *ab = act0 + (size_t)t * (size_t)nb + b;
            da[t] = ab->d;
            qa[t] = _mm256_loadu_si256((const __m256i *)ab->qs);
        }
        for (int r = 0; r < Q8T_R; r++) {
            const __m256i ax = _mm256_sign_epi8(qw[r], qw[r]);
            for (int t = 0; t < Q8T_T; t++) p[r * Q8T_T + t] = q8a_dot_us(ax, _mm256_sign_epi8(qa[t], qw[r]));
        }
        const __m256 dav = _mm256_setr_ps(da[0], da[1], da[2], da[3], da[0], da[1], da[2], da[3]);
        for (int h = 0; h < 2; h++) {
            const __m256 dwv = _mm256_setr_ps(dw[2 * h], dw[2 * h], dw[2 * h], dw[2 * h],
                                              dw[2 * h + 1], dw[2 * h + 1], dw[2 * h + 1], dw[2 * h + 1]);
            acc[h] = _mm256_fmadd_ps(_mm256_mul_ps(dwv, dav),
                                     _mm256_cvtepi32_ps(q8a_reduce8(p + 8 * h)), acc[h]);
        }
    }
    (void)vnni;
    float o[Q8T_R * Q8T_T];
    _mm256_storeu_ps(o, acc[0]);
    _mm256_storeu_ps(o + 8, acc[1]);
    for (int r = 0; r < Q8T_R; r++)
        for (int t = 0; t < Q8T_T; t++) out[(size_t)t * out_stride + r] = o[r * Q8T_T + t];
}
#endif

#if TN_HAS_AVX2
/* Q4T_R rows x Q8T_T tokens of tn_dot_q4_0_q8_0 (2026-11-30): each weight
 * block is decoded once for Q8T_T tokens and each activation block loaded
 * once for Q4T_R rows. Every pair keeps its own accumulator and the single
 * dot's per-block expression, so each result has that function's bits. */
static void q4_0_tile(const uint8_t *row0, size_t row_bytes, const TnQ8_0ActBlock *act0, int nb,
                      float *out, size_t out_stride) {
    __m256 acc[Q4T_R][Q8T_T];
    for (int r = 0; r < Q4T_R; r++)
        for (int t = 0; t < Q8T_T; t++) acc[r][t] = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++) {
        __m256i qx[Q4T_R], ax[Q4T_R];
        float dw[Q4T_R];
        for (int r = 0; r < Q4T_R; r++) {
            const uint8_t *blk = row0 + (size_t)r * row_bytes + (size_t)b * Q4_0_BYTES;
            qx[r] = _mm256_sub_epi8(q8a_nibbles32(blk + 2), _mm256_set1_epi8(8));
            ax[r] = _mm256_sign_epi8(qx[r], qx[r]);
            dw[r] = q8a_f16(blk);
        }
        for (int t = 0; t < Q8T_T; t++) {
            const TnQ8_0ActBlock *ab = act0 + (size_t)t * (size_t)nb + b;
            const __m256i qa = _mm256_loadu_si256((const __m256i *)ab->qs);
            for (int r = 0; r < Q4T_R; r++) {
                const __m256i p = q8a_dot_us(ax[r], _mm256_sign_epi8(qa, qx[r]));
                acc[r][t] = _mm256_fmadd_ps(_mm256_set1_ps(dw[r] * ab->d), _mm256_cvtepi32_ps(p),
                                            acc[r][t]);
            }
        }
    }
    for (int r = 0; r < Q4T_R; r++)
        for (int t = 0; t < Q8T_T; t++) out[(size_t)t * out_stride + r] = q8a_hsum8(acc[r][t]);
}

/* tn_dot_q5_0_q8_0's AVX2 form, Q4T_R rows x Q8T_T tokens, as q4_0_tile. */
static void q5_0_tile(const uint8_t *row0, size_t row_bytes, const TnQ8_0ActBlock *act0, int nb,
                      float *out, size_t out_stride) {
    const __m256i hf = _mm256_set1_epi8((char)0xF0);
    __m256 acc[Q4T_R][Q8T_T];
    for (int r = 0; r < Q4T_R; r++)
        for (int t = 0; t < Q8T_T; t++) acc[r][t] = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++) {
        __m256i qx[Q4T_R], ax[Q4T_R];
        float dw[Q4T_R];
        for (int r = 0; r < Q4T_R; r++) {
            const uint8_t *blk = row0 + (size_t)r * row_bytes + (size_t)b * Q5_0_BYTES;
            dw[r] = q8a_f16(blk);
            qx[r] = _mm256_or_si256(q8a_nibbles32(blk + 6),
                                    _mm256_andnot_si256(q8a_bits32(blk + 2), hf));
            ax[r] = _mm256_sign_epi8(qx[r], qx[r]);
        }
        for (int t = 0; t < Q8T_T; t++) {
            const TnQ8_0ActBlock *ab = act0 + (size_t)t * (size_t)nb + b;
            const __m256i qa = _mm256_loadu_si256((const __m256i *)ab->qs);
            for (int r = 0; r < Q4T_R; r++) {
                const __m256i p = q8a_dot_us(ax[r], _mm256_sign_epi8(qa, qx[r]));
                acc[r][t] = _mm256_fmadd_ps(_mm256_set1_ps(dw[r] * ab->d), _mm256_cvtepi32_ps(p),
                                            acc[r][t]);
            }
        }
    }
    for (int r = 0; r < Q4T_R; r++)
        for (int t = 0; t < Q8T_T; t++) out[(size_t)t * out_stride + r] = q8a_hsum8(acc[r][t]);
}
#endif

#if TN_HAS_NEON && !TN_HAS_AVX2
/* NEON twin of the AVX2 q8_0_tile (2026-11-20): Q8T_R rows x Q8T_T tokens
 * per block, each weight and activation block loaded once.  The 16 exact
 * int32 block sums come from pairwise adds of the sdot lanes, and each
 * pair's float update is fma(dw * da, isum, acc) per block, in
 * tn_dot_q8_0_q8_0's order, so every result keeps that function's bits. */
static void q8_0_tile(const uint8_t *row0, size_t row_bytes, const TnQ8_0ActBlock *act0,
                      int nb, int vnni, float *out, size_t out_stride) {
    float32x4_t acc[Q8T_R];   /* acc[r] lane t: row r, token t */
    for (int r = 0; r < Q8T_R; r++) acc[r] = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; b++) {
        int8x16_t qa0[Q8T_T], qa1[Q8T_T];
        float da[Q8T_T];
        for (int t = 0; t < Q8T_T; t++) {
            const TnQ8_0ActBlock *ab = act0 + (size_t)t * (size_t)nb + b;
            da[t] = ab->d;
            qa0[t] = vld1q_s8(ab->qs);
            qa1[t] = vld1q_s8(ab->qs + 16);
        }
        const float32x4_t dav = vld1q_f32(da);
        for (int r = 0; r < Q8T_R; r++) {
            const uint8_t *blk = row0 + (size_t)r * row_bytes + (size_t)b * Q8_0_BYTES;
            const int8x16_t w0 = vld1q_s8((const int8_t *)(blk + 2));
            const int8x16_t w1 = vld1q_s8((const int8_t *)(blk + 18));
            int32x4_t p[Q8T_T];
            for (int t = 0; t < Q8T_T; t++)
                p[t] = tn_neon_dot_s8(tn_neon_dot_s8(vdupq_n_s32(0), w0, qa0[t]), w1, qa1[t]);
            const int32x4_t isum = vpaddq_s32(vpaddq_s32(p[0], p[1]), vpaddq_s32(p[2], p[3]));
            const float32x4_t scale = vmulq_f32(vdupq_n_f32(q8a_f16(blk)), dav);
            acc[r] = vfmaq_f32(acc[r], scale, vcvtq_f32_s32(isum));
        }
    }
    (void)vnni;
    float o[Q8T_R * Q8T_T];
    for (int r = 0; r < Q8T_R; r++) vst1q_f32(o + Q8T_T * r, acc[r]);
    for (int r = 0; r < Q8T_R; r++)
        for (int t = 0; t < Q8T_T; t++) out[(size_t)t * out_stride + r] = o[r * Q8T_T + t];
}
#endif

#if TN_HAS_AVX2
/* The Q4_0 / Q5_0 tile of rows r0.. and tokens k0.., in the form the single
 * dots of a->vnni use. */
static void q45_tile(const Q8ATokensArgs *a, int r0, int k0) {
    const uint8_t *row0 = a->w + (size_t)r0 * a->row_bytes;
    const TnQ8_0ActBlock *act = a->acts + (size_t)k0 * a->n_blocks;
    float *out = a->out + (size_t)k0 * a->ld + r0;
    if (a->type == GGUF_TYPE_Q4_0) {
        q4_0_tile(row0, a->row_bytes, act, a->n_blocks, out, a->ld);
        return;
    }
#  if Q8A_HAS_VNNI
    if (a->vnni == Q8A_VNNI_EVEX) {
        q8a_tile_q5_0_evex(row0, a->row_bytes, act, a->n_blocks, out, a->ld);
        return;
    }
    if (a->vnni == Q8A_VNNI_VEX) {
        q8a_tile_q5_0_vex(row0, a->row_bytes, act, a->n_blocks, out, a->ld);
        return;
    }
#  endif
    q5_0_tile(row0, a->row_bytes, act, a->n_blocks, out, a->ld);
}
#endif

#if TN_HAS_NEON && TN_HAS_ARM_DOTPROD && !TN_HAS_AVX2
#define Q8A_LANE 1
/* Four tokens' quantized block b, interleaved for the lane tile below:
 * q[g] holds bytes 4g..4g+3 of tokens 0..3 in turn, d their scales. */
typedef struct {
    int8_t q[8][16];
    float  d[4];
} Q8aLanePack;

/* Rows per lane tile: 8 rows x 4 tokens measured 144 GOP/s on a Cortex-X1C
 * core, 4 x 4 137, 12 x 4 135, the q8_0_tile above 108 (2026-11-29). */
#define Q8L_R 8

/* Tokens act0[0..3] (each nb blocks) into nb Q8aLanePack blocks. With
 * i8mm, q[4 p + c] instead holds bytes 8c..8c+7 of token 2p, then of token
 * 2p + 1: the right operand of vmmlaq_s32 for token pair p. */
static void q8a_lane_pack(Q8aLanePack *p, const TnQ8_0ActBlock *act0, int nb, int i8mm) {
    for (int b = 0; b < nb; b++)
        for (int t = 0; t < 4; t++) {
            const TnQ8_0ActBlock *a = act0 + (size_t)t * (size_t)nb + b;
            if (i8mm)
                for (int c = 0; c < 4; c++)
                    memcpy(p[b].q[4 * (t / 2) + c] + 8 * (t % 2), a->qs + 8 * c, 8);
            else
                for (int g = 0; g < 8; g++) memcpy(p[b].q[g] + 4 * t, a->qs + 4 * g, 4);
            p[b].d[t] = a->d;
        }
}

/* Block b of a weight row as 32 signed bytes, elements 0..15 in *w0 and
 * 16..31 in *w1 (the order the activation block's bytes are in). Q4_0 and
 * Q5_0 decode to the integers their row dots multiply (2026-12-02). */
static inline void q8a_lane_weights(int type, const uint8_t *blk, int8x16_t *w0,
                                    int8x16_t *w1) {
    if (type == GGUF_TYPE_Q4_0) {
        const uint8x16_t q = vld1q_u8(blk + 2);
        const int8x16_t off = vdupq_n_s8(8);
        *w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, vdupq_n_u8(0x0F))), off);
        *w1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), off);
    } else if (type == GGUF_TYPE_Q5_0) {
        uint8x16_t c0, c1;
        q8a_neon_q5_codes(blk + 2, blk + 6, &c0, &c1);
        const int8x16_t off = vdupq_n_s8(16);
        *w0 = vsubq_s8(vreinterpretq_s8_u8(c0), off);
        *w1 = vsubq_s8(vreinterpretq_s8_u8(c1), off);
    } else {
        *w0 = vld1q_s8((const int8_t *)(blk + 2));
        *w1 = vld1q_s8((const int8_t *)(blk + 18));
    }
}

/* Q8L_R weight rows x 4 tokens of the row dot (2026-11-29). With the
 * tokens interleaved (Q8aLanePack), one sdot by lane multiplies 4 bytes of
 * a weight row with the same 4 positions of all four tokens, so the int32
 * lanes are the four tokens' exact block sums with no pairwise reduction
 * (llama.cpp's q8_0_4x4 layout, applied to the activations so the GGUF rows
 * stay in place). Each lane's float update is fma(da * dw, isum, acc) per
 * block, in the row dot's order, so every result keeps its bits. Inlined
 * per type, so the type test leaves the loop. */
static inline __attribute__((always_inline)) void q8a_lane_tile_t(
    int type, size_t blk_bytes, const uint8_t *row0, size_t row_bytes, const Q8aLanePack *pk,
    int nb, float *out, size_t out_stride) {
    float32x4_t acc[Q8L_R];   /* acc[r] lane t: row r, token t */
    for (int r = 0; r < Q8L_R; r++) acc[r] = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; b++) {
        int8x16_t a[8];
        for (int g = 0; g < 8; g++) a[g] = vld1q_s8(pk[b].q[g]);
        const float32x4_t dav = vld1q_f32(pk[b].d);
        for (int r = 0; r < Q8L_R; r++) {
            const uint8_t *blk = row0 + (size_t)r * row_bytes + (size_t)b * blk_bytes;
            int8x16_t w0, w1;
            q8a_lane_weights(type, blk, &w0, &w1);
            int32x4_t s = vdupq_n_s32(0);
            s = vdotq_laneq_s32(s, a[0], w0, 0);
            s = vdotq_laneq_s32(s, a[1], w0, 1);
            s = vdotq_laneq_s32(s, a[2], w0, 2);
            s = vdotq_laneq_s32(s, a[3], w0, 3);
            s = vdotq_laneq_s32(s, a[4], w1, 0);
            s = vdotq_laneq_s32(s, a[5], w1, 1);
            s = vdotq_laneq_s32(s, a[6], w1, 2);
            s = vdotq_laneq_s32(s, a[7], w1, 3);
            acc[r] = vfmaq_f32(acc[r], vmulq_n_f32(dav, q8a_f16(blk)), vcvtq_f32_s32(s));
        }
    }
    for (int r = 0; r < Q8L_R; r++) {
        float o[4];
        vst1q_f32(o, acc[r]);
        for (int t = 0; t < 4; t++) out[(size_t)t * out_stride + r] = o[t];
    }
}

#if TN_HAS_ARM_I8MM && Q8A_LANE
/* The lane tile on i8mm (2026-12-03, row 4-05). vmmlaq_s32 multiplies a
 * 2 x 8 int8 block by an 8 x 2 one into a 2 x 2 int32 tile: here two weight
 * rows' 8 bytes (the halves of a 64-bit zip of the rows) by two tokens' same
 * 8 bytes (Q8aLanePack in its i8mm layout), so four of them give rows r,
 * r + 1 by tokens t, t + 1 the exact block sums, lanes [r t, r t+1, r+1 t,
 * r+1 t+1], at half the instructions of the sdot-by-lane tile. The float
 * update is the same fma(dw * da, isum, acc) per block, in order, so every
 * result keeps the row dot's bits. */
/* Block blk of rows r and r + 1 (row_bytes apart) as vmmlaq_s32's left
 * operands: w[c] = bytes 8c..8c+7 of row r, then of row r + 1. */
static inline void q8a_mm_weights(int type, const uint8_t *blk, size_t row_bytes,
                                  int8x16_t w[4]) {
    if (type == GGUF_TYPE_Q8_0) {
        /* The rows' bytes as they lie: two 8-byte loads a register. */
        const int8_t *q0 = (const int8_t *)(blk + 2), *q1 = q0 + row_bytes;
        for (int c = 0; c < 4; c++)
            w[c] = vcombine_s8(vld1_s8(q0 + 8 * c), vld1_s8(q1 + 8 * c));
        return;
    }
    int8x16_t u0, u1, v0, v1;
    q8a_lane_weights(type, blk, &u0, &u1);
    q8a_lane_weights(type, blk + row_bytes, &v0, &v1);
    w[0] = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(u0), vreinterpretq_s64_s8(v0)));
    w[1] = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(u0), vreinterpretq_s64_s8(v0)));
    w[2] = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(u1), vreinterpretq_s64_s8(v1)));
    w[3] = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(u1), vreinterpretq_s64_s8(v1)));
}

/* Rows' scales as the 2 x 2 tile's lanes need them: [dr, dr, dr+1, dr+1]. */
static inline float32x4_t q8a_mm_dw(const uint8_t *blk, size_t row_bytes) {
    return vcombine_f32(vdup_n_f32(q8a_f16(blk)), vdup_n_f32(q8a_f16(blk + row_bytes)));
}

/* Tokens' scales for token pair p of a pack: [dt, dt+1, dt, dt+1]. */
static inline float32x4_t q8a_mm_da(const Q8aLanePack *pk, int p) {
    return vcombine_f32(vld1_f32(pk->d + 2 * p), vld1_f32(pk->d + 2 * p));
}

/* Store the 2 x 2 tile acc (lanes [r t, r t+1, r+1 t, r+1 t+1]) of rows
 * r, r + 1 and tokens t, t + 1 at out (row r, token t). */
static inline void q8a_mm_store(float32x4_t acc, float *out, size_t out_stride) {
    float o[4];
    vst1q_f32(o, acc);
    for (int e = 0; e < 4; e++) out[(size_t)(e % 2) * out_stride + e / 2] = o[e];
}

static inline __attribute__((always_inline)) void q8a_mm_tile_t(
    int type, size_t blk_bytes, const uint8_t *row0, size_t row_bytes, const Q8aLanePack *pk,
    int nb, float *out, size_t out_stride) {
    float32x4_t acc[Q8L_R / 2][2];   /* acc[row pair][token pair] */
    for (int i = 0; i < Q8L_R / 2; i++) acc[i][0] = acc[i][1] = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; b++) {
        int8x16_t a[8];
        for (int g = 0; g < 8; g++) a[g] = vld1q_s8(pk[b].q[g]);
        const float32x4_t da0 = q8a_mm_da(pk + b, 0), da1 = q8a_mm_da(pk + b, 1);
        for (int i = 0; i < Q8L_R / 2; i++) {
            const uint8_t *blk = row0 + (size_t)(2 * i) * row_bytes + (size_t)b * blk_bytes;
            int8x16_t w[4];
            q8a_mm_weights(type, blk, row_bytes, w);
            const float32x4_t dw = q8a_mm_dw(blk, row_bytes);
            int32x4_t s0 = vdupq_n_s32(0), s1 = vdupq_n_s32(0);
            for (int c = 0; c < 4; c++) {
                s0 = vmmlaq_s32(s0, w[c], a[c]);
                s1 = vmmlaq_s32(s1, w[c], a[4 + c]);
            }
            acc[i][0] = vfmaq_f32(acc[i][0], vmulq_f32(da0, dw), vcvtq_f32_s32(s0));
            acc[i][1] = vfmaq_f32(acc[i][1], vmulq_f32(da1, dw), vcvtq_f32_s32(s1));
        }
    }
    for (int i = 0; i < Q8L_R / 2; i++)
        for (int p = 0; p < 2; p++)
            q8a_mm_store(acc[i][p], out + (size_t)(2 * p) * out_stride + 2 * i, out_stride);
}

/* 4 rows x 8 tokens (two packs, pk0 and pk1) on i8mm: each pair of rows'
 * weights, built once a block, meets four token pairs, where the 8 x 4
 * tile above builds two rows' for two. The same per-block float update,
 * so the same bits. */
static inline __attribute__((always_inline)) void q8a_mm8_tile_t(
    int type, size_t blk_bytes, const uint8_t *row0, size_t row_bytes, const Q8aLanePack *pk0,
    const Q8aLanePack *pk1, int nb, float *out, size_t out_stride) {
    float32x4_t acc[2][4];   /* acc[row pair][token pair] */
    for (int i = 0; i < 2; i++)
        for (int p = 0; p < 4; p++) acc[i][p] = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; b++) {
        int8x16_t a[16];
        for (int g = 0; g < 8; g++) {
            a[g] = vld1q_s8(pk0[b].q[g]);
            a[8 + g] = vld1q_s8(pk1[b].q[g]);
        }
        const float32x4_t da[4] = { q8a_mm_da(pk0 + b, 0), q8a_mm_da(pk0 + b, 1),
                                    q8a_mm_da(pk1 + b, 0), q8a_mm_da(pk1 + b, 1) };
        for (int i = 0; i < 2; i++) {
            const uint8_t *blk = row0 + (size_t)(2 * i) * row_bytes + (size_t)b * blk_bytes;
            int8x16_t w[4];
            q8a_mm_weights(type, blk, row_bytes, w);
            const float32x4_t dw = q8a_mm_dw(blk, row_bytes);
            for (int p = 0; p < 4; p++) {
                int32x4_t s = vdupq_n_s32(0);
                for (int c = 0; c < 4; c++) s = vmmlaq_s32(s, w[c], a[4 * p + c]);
                acc[i][p] = vfmaq_f32(acc[i][p], vmulq_f32(da[p], dw), vcvtq_f32_s32(s));
            }
        }
    }
    for (int i = 0; i < 2; i++)
        for (int p = 0; p < 4; p++)
            q8a_mm_store(acc[i][p], out + (size_t)(2 * p) * out_stride + 2 * i, out_stride);
}
#endif

/* One row of the lane task's tail: the row dot of the GEMM's type. */
static float q8a_lane_row_dot(const Q8ATokensArgs *a, int r, int k) {
    const uint8_t *row = a->w + (size_t)r * a->row_bytes;
    const TnQ8_0ActBlock *ak = a->acts + (size_t)k * a->n_blocks;
    switch (a->type) {
    case GGUF_TYPE_Q4_0: return tn_dot_q4_0_q8_0(row, ak, a->n_blocks, a->vnni);
    case GGUF_TYPE_Q5_0: return tn_dot_q5_0_q8_0(row, ak, a->n_blocks, a->vnni);
    default:             return tn_dot_q8_0_q8_0(row, ak, a->n_blocks, a->vnni);
    }
}

/* Units of Q8L_R rows x every token: whole groups of 4 tokens on the lane
 * tile, the tokens past the last group and a last unit of fewer rows on
 * the row dot. One copy per weight type (Q4_0 and Q5_0 since 2026-12-02:
 * their NEON row dots are block-exact, as Q8_0's), each with its tile
 * inlined. */
static inline __attribute__((always_inline)) void q8a_lane_run(
    const Q8ATokensArgs *a, int type, size_t blk_bytes, int start, int end) {
    const Q8aLanePack *pk = (const Q8aLanePack *)a->lane;
    const int r_end = end * Q8L_R < a->d ? end * Q8L_R : a->d;
    for (int r0 = start * Q8L_R; r0 < r_end; r0 += Q8L_R) {
        int k0 = 0;
#if TN_HAS_ARM_I8MM && Q8A_LANE
        if (r0 + Q8L_R <= a->d && a->i8mm)
            for (; k0 + 8 <= a->n_tokens; k0 += 8)
                for (int h = 0; h < Q8L_R; h += 4) {
                    const Q8aLanePack *p0 = pk + (size_t)(k0 / 4) * a->n_blocks;
                    q8a_mm8_tile_t(type, blk_bytes, a->w + (size_t)(r0 + h) * a->row_bytes,
                                   a->row_bytes, p0, p0 + a->n_blocks, a->n_blocks,
                                   a->out + (size_t)k0 * a->ld + r0 + h, a->ld);
                }
#endif
        if (r0 + Q8L_R <= a->d)
            for (; k0 + 4 <= a->n_tokens; k0 += 4) {
                const uint8_t *w0 = a->w + (size_t)r0 * a->row_bytes;
                const Q8aLanePack *p0 = pk + (size_t)(k0 / 4) * a->n_blocks;
                float *o0 = a->out + (size_t)k0 * a->ld + r0;
#if TN_HAS_ARM_I8MM && Q8A_LANE
                if (a->i8mm) {
                    q8a_mm_tile_t(type, blk_bytes, w0, a->row_bytes, p0, a->n_blocks, o0,
                                  a->ld);
                    continue;
                }
#endif
                q8a_lane_tile_t(type, blk_bytes, w0, a->row_bytes, p0, a->n_blocks, o0,
                                a->ld);
            }
        const int r1 = r0 + Q8L_R < a->d ? r0 + Q8L_R : a->d;
        for (int r = r0; r < r1; r++)
            for (int k = k0; k < a->n_tokens; k++)
                a->out[(size_t)k * a->ld + r] = q8a_lane_row_dot(a, r, k);
    }
}

static void q8a_lane_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    q8a_lane_run((const Q8ATokensArgs *)arg, GGUF_TYPE_Q8_0, Q8_0_BYTES, start, end);
}

static void q8a_lane_task_q4_0(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    q8a_lane_run((const Q8ATokensArgs *)arg, GGUF_TYPE_Q4_0, Q4_0_BYTES, start, end);
}

static void q8a_lane_task_q5_0(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    q8a_lane_run((const Q8ATokensArgs *)arg, GGUF_TYPE_Q5_0, Q5_0_BYTES, start, end);
}
#else
#define Q8A_LANE 0
#endif

int tn_q8_0_i8mm_ok(void) {
#if TN_HAS_ARM_I8MM && Q8A_LANE
    static atomic_int ok = -1;
    int v = atomic_load(&ok);
    if (v < 0) {
        /* Built with i8mm is not run with it: a binary for armv8.6-a on a Cortex-X1C (no
         * i8mm) would end in SIGILL at the first SMMLA (review w8-cpuk-3 F3). */
        const char *e = getenv("DAVROS_I8MM");
        v = tn_cpu_features_detect()->arm_i8mm && !(e && strcmp(e, "0") == 0);
        atomic_store(&ok, v);
    }
    return v;
#else
    return 0;
#endif
}

/* Work units are tiles of Q8T_R rows (Q8_0), of Q4T_R rows (Q4_0 and Q5_0
 * on AVX2) or single rows (the rest). */
static void q8a_tokens_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const Q8ATokensArgs *a = (const Q8ATokensArgs *)arg;
#if TN_HAS_AVX2 || TN_HAS_NEON
    if (a->type == GGUF_TYPE_Q8_0) {
        int r_end = end * Q8T_R < a->d ? end * Q8T_R : a->d;
        for (int r0 = start * Q8T_R; r0 < r_end; r0 += Q8T_R) {
            int k0 = 0;
            if (r0 + Q8T_R <= a->d)
                for (; k0 + Q8T_T <= a->n_tokens; k0 += Q8T_T)
                    q8_0_tile(a->w + (size_t)r0 * a->row_bytes, a->row_bytes,
                              a->acts + (size_t)k0 * a->n_blocks, a->n_blocks, a->vnni,
                              a->out + (size_t)k0 * a->ld + r0, a->ld);
            int r1 = r0 + Q8T_R < a->d ? r0 + Q8T_R : a->d;
            for (int r = r0; r < r1; r++)     /* tokens past the last full tile */
                for (int k = k0; k < a->n_tokens; k++)
                    a->out[(size_t)k * a->ld + r] =
                        tn_dot_q8_0_q8_0(a->w + (size_t)r * a->row_bytes,
                                         a->acts + (size_t)k * a->n_blocks, a->n_blocks, a->vnni);
        }
        return;
    }
#endif
#if TN_HAS_AVX2
    if (a->type == GGUF_TYPE_Q4_0 || a->type == GGUF_TYPE_Q5_0) {
        const int r_end = end * Q4T_R < a->d ? end * Q4T_R : a->d;
        for (int r0 = start * Q4T_R; r0 < r_end; r0 += Q4T_R) {
            int k0 = 0;
            if (r0 + Q4T_R <= a->d)
                for (; k0 + Q8T_T <= a->n_tokens; k0 += Q8T_T) q45_tile(a, r0, k0);
            const int r1 = r0 + Q4T_R < a->d ? r0 + Q4T_R : a->d;
            for (int r = r0; r < r1; r++)     /* rows and tokens past the last full tile */
                for (int k = k0; k < a->n_tokens; k++) {
                    const uint8_t *row = a->w + (size_t)r * a->row_bytes;
                    const TnQ8_0ActBlock *ak = a->acts + (size_t)k * a->n_blocks;
                    a->out[(size_t)k * a->ld + r] = a->type == GGUF_TYPE_Q4_0
                        ? tn_dot_q4_0_q8_0(row, ak, a->n_blocks, a->vnni)
                        : tn_dot_q5_0_q8_0(row, ak, a->n_blocks, a->vnni);
                }
        }
        return;
    }
#endif
    if (a->type == GGUF_TYPE_Q8_0) { start *= Q8T_R; end = end * Q8T_R < a->d ? end * Q8T_R : a->d; }
    for (int r = start; r < end; r++) {
        const uint8_t *row = a->w + (size_t)r * a->row_bytes;
        for (int k = 0; k < a->n_tokens; k++) {
            const TnQ8_0ActBlock *ak = a->acts + (size_t)k * a->n_blocks;
            float v;
            switch (a->type) {
            case GGUF_TYPE_Q4_0: v = tn_dot_q4_0_q8_0(row, ak, a->n_blocks, a->vnni); break;
            case GGUF_TYPE_Q4_1: v = tn_dot_q4_1_q8_0(row, ak, a->n_blocks, a->vnni); break;
            case GGUF_TYPE_IQ4_NL: v = tn_dot_iq4nl_q8_0(row, ak, a->n_blocks); break;
            case GGUF_TYPE_Q5_0: v = tn_dot_q5_0_q8_0(row, ak, a->n_blocks, a->vnni); break;
            case GGUF_TYPE_Q5_1: v = tn_dot_q5_1_q8_0(row, ak, a->n_blocks, a->vnni); break;
            default:             v = tn_dot_q8_0_q8_0(row, ak, a->n_blocks, a->vnni); break;
            }
            a->out[(size_t)k * a->ld + r] = v;
        }
    }
}

/* ── IQ4_NL prompts on the Q8_0 kernels (row 5-120) ──────────────────────────
 * An IQ4_NL block is a Q8_0 block whose 32 bytes are codebook values: the same
 * f16 d, and qs[j] = kvalues[index j] (-127..113). Both row dots are
 * block-exact, fmaf(dw * da, isum, acc) per block with isum the exact int32
 * dot, so a Q8_0 kernel on the decoded rows gives tn_dot_iq4nl_q8_0's bits.
 * A prompt GEMM decodes IQ4P_ROWS rows at a time into a per-participant
 * panel and runs the Q8_0 tokens kernel of this CPU (AMX, the VNNI or AVX2
 * tile, the NEON lane or i8mm tile) on it; the panel costs one decode per row
 * per GEMM, against a dot per row per token. */
#define IQ4P_ROWS 16

/* Row row (nb IQ4_NL blocks) as nb Q8_0 blocks at q8. */
static void iq4nl_row_to_q8_0(uint8_t *q8, const uint8_t *row, int nb) {
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * IQ4_NL_BYTES;
        uint8_t *o = q8 + (size_t)b * Q8_0_BYTES;
        memcpy(o, blk, 2);
#if TN_HAS_AVX2
        const __m128i tab = _mm_loadu_si128((const __m128i *)q8a_iq4nl), m4 = _mm_set1_epi8(0x0F);
        const __m128i q = _mm_loadu_si128((const __m128i *)(blk + 2));
        _mm_storeu_si128((__m128i *)(o + 2), _mm_shuffle_epi8(tab, _mm_and_si128(q, m4)));
        _mm_storeu_si128((__m128i *)(o + 18),
                         _mm_shuffle_epi8(tab, _mm_and_si128(_mm_srli_epi16(q, 4), m4)));
#elif TN_HAS_NEON
        const int8x16_t tab = vld1q_s8(q8a_iq4nl);
        const uint8x16_t q = vld1q_u8(blk + 2);
        vst1q_s8((int8_t *)(o + 2), vqtbl1q_s8(tab, vandq_u8(q, vdupq_n_u8(0x0F))));
        vst1q_s8((int8_t *)(o + 18), vqtbl1q_s8(tab, vshrq_n_u8(q, 4)));
#else
        for (int j = 0; j < 16; j++) {
            o[2 + j] = (uint8_t)q8a_iq4nl[blk[2 + j] & 0x0F];
            o[18 + j] = (uint8_t)q8a_iq4nl[blk[2 + j] >> 4];
        }
#endif
    }
}

/* Units of IQ4P_ROWS rows x every token. Each unit's rows are decoded into
 * this participant's panel, then a Q8_0 view of the panel (d = the unit's
 * rows, out moved to its first row, out's stride kept) runs the task the
 * dispatcher would run for Q8_0 weights. */
static void q8a_iq4nl_task(void *arg, int thread_id, int start, int end) {
    const Q8ATokensArgs *a = (const Q8ATokensArgs *)arg;
    uint8_t *panel = a->panel + (size_t)thread_id * a->panel_bytes;
    const size_t q8_row = (size_t)a->n_blocks * Q8_0_BYTES;
    for (int u = start; u < end; u++) {
        const int r0 = u * IQ4P_ROWS;
        const int nr = a->d - r0 < IQ4P_ROWS ? a->d - r0 : IQ4P_ROWS;
        for (int r = 0; r < nr; r++)
            iq4nl_row_to_q8_0(panel + (size_t)r * q8_row, a->w + (size_t)(r0 + r) * a->row_bytes,
                              a->n_blocks);
        Q8ATokensArgs s = *a;
        s.w = panel;
        s.row_bytes = q8_row;
        s.type = GGUF_TYPE_Q8_0;
        s.d = nr;
        s.out = a->out + r0;
        if (s.amx) {
            q8a_amx_task(&s, thread_id, 0, (nr + Q8_AMX_ROWS - 1) / Q8_AMX_ROWS);
            continue;
        }
#if Q8A_LANE
        if (s.lane) {
            q8a_lane_task(&s, thread_id, 0, (nr + Q8L_R - 1) / Q8L_R);
            continue;
        }
#endif
        q8a_tokens_task(&s, thread_id, 0, (nr + Q8T_R - 1) / Q8T_R);
    }
}

/* The tokens quantized, their AMX-packed copy (64-byte aligned for the tile
 * loads), and the IQ4_NL panels, per dispatching thread. */
static TN_THREAD_LOCAL TnThreadBuf s_q8a_tok;
static TN_THREAD_LOCAL TnThreadBuf s_q8a_amx;
static TN_THREAD_LOCAL TnThreadBuf s_q8a_panel;
#if Q8A_LANE
static TN_THREAD_LOCAL TnThreadBuf s_q8a_lane;

/* The whole groups of 4 tokens in lane form, or NULL (fewer than 4 tokens,
 * OOM: the q8_0_tile runs). */
static const void *lane_pack_tokens(const TnQ8_0ActBlock *acts, int nb, int n_tokens,
                                    int i8mm) {
    const int groups = n_tokens / 4;
    if (groups == 0) return NULL;
    Q8aLanePack *pk = (Q8aLanePack *)tn_thread_buf(
        &s_q8a_lane, (size_t)groups * (size_t)nb * sizeof(Q8aLanePack));
    if (!pk) return NULL;
    for (int g = 0; g < groups; g++)
        q8a_lane_pack(pk + (size_t)g * nb, acts + (size_t)g * 4 * nb, nb, i8mm);
    return pk;
}
#endif

/* The AMX-packed copy of the quantized tokens, or NULL (no AMX, too few
 * tokens, OOM: the VNNI tile runs). */
static const uint8_t *amx_pack_tokens(const TnQ8_0ActBlock *acts, int nb, int n_tokens,
                                      size_t *group_bytes) {
    if (n_tokens < Q8_AMX_MIN_TOKENS || !tn_q8_0_amx_ok()) return NULL;
    const size_t gb = tn_q8_0_amx_group_bytes(nb);
    const int groups = (n_tokens + 15) / 16;
    uint8_t *packed = (uint8_t *)tn_thread_buf(&s_q8a_amx, gb * (size_t)groups);
    if (!packed) return NULL;
    for (int g = 0; g < groups; g++) {
        int n = n_tokens - g * 16 < 16 ? n_tokens - g * 16 : 16;
        tn_q8_0_amx_pack(packed + (size_t)g * gb, acts + (size_t)g * 16 * nb, nb, n);
    }
    *group_bytes = gb;
    return packed;
}

/* Tokens from which an IQ4_NL GEMM runs on decoded panels (below, the row
 * dots per token cost less than a panel's decode). */
#define IQ4P_MIN_TOKENS 4

/* An IQ4_NL GEMM of a->n_tokens >= IQ4P_MIN_TOKENS on the Q8_0 kernels
 * (q8a_iq4nl_task). The tokens are packed as a Q8_0 GEMM's are; with no
 * memory for the panels the per-token row dots run. */
static int iq4nl_tokens(Q8ATokensArgs *a, ThreadPool *tp) {
    const int parts = tp && tp->num_threads > 1 ? tp->num_threads : 1;
    const size_t q8_row = (size_t)a->n_blocks * Q8_0_BYTES;
    a->panel_bytes = (q8_row * IQ4P_ROWS + 63) & ~(size_t)63;
    size_t bytes;
    a->panel = tn_size_mul_overflow((size_t)parts, a->panel_bytes, &bytes) ? NULL
             : (uint8_t *)tn_thread_buf(&s_q8a_panel, bytes);
    if (!a->panel) {
        if (tp) threadpool_dispatch_chunked(tp, q8a_tokens_task, a, a->d, 0);
        else    q8a_tokens_task(a, 0, 0, a->d);
        return 0;
    }
    a->amx = amx_pack_tokens(a->acts, a->n_blocks, a->n_tokens, &a->amx_group_bytes);
#if Q8A_LANE
    if (!a->amx) a->lane = lane_pack_tokens(a->acts, a->n_blocks, a->n_tokens,
                                            (a->i8mm = tn_q8_0_i8mm_ok()));
#endif
    const int units = (a->d + IQ4P_ROWS - 1) / IQ4P_ROWS;
    if (tp) threadpool_dispatch_chunked(tp, q8a_iq4nl_task, a, units, 1);
    else    q8a_iq4nl_task(a, 0, 0, units);
    return 0;
}

int parallel_matmul_q8a_tokens(float *out, const float *x, const uint8_t *w,
                               int gguf_type, int n, int d, int n_tokens, ThreadPool *tp) {
    size_t blk;
    switch (gguf_type) {
    case GGUF_TYPE_Q4_0: blk = Q4_0_BYTES; break;
    case GGUF_TYPE_Q4_1: blk = Q4_1_BYTES; break;
    case GGUF_TYPE_IQ4_NL: blk = IQ4_NL_BYTES; break;
    case GGUF_TYPE_Q5_0: blk = Q5_0_BYTES; break;
    case GGUF_TYPE_Q5_1: blk = Q5_1_BYTES; break;
    case GGUF_TYPE_Q8_0: blk = Q8_0_BYTES; break;
    default: return -1;
    }
    if (n <= 0 || n % TN_Q8_0_BLOCK != 0 || d <= 0 || n_tokens <= 0) return -1;
    if (n_tokens == 1) return parallel_matmul_q8a(out, x, w, gguf_type, n, d, tp);
    const int nb = n / TN_Q8_0_BLOCK;
    size_t bytes;
    if (tn_size_mul3((size_t)nb, (size_t)n_tokens, sizeof(TnQ8_0ActBlock), &bytes)) return -1;
    TnQ8_0ActBlock *acts = (TnQ8_0ActBlock *)tn_thread_buf(&s_q8a_tok, bytes);
    if (!acts) return -1;
    tn_quantize_q8_0_act_rows(acts, x, n, n_tokens, tp);
    Q8ATokensArgs a = { out, w, acts, (size_t)nb * blk, nb, gguf_type,
                        tn_q8_0_act_vnni_ok(), n_tokens, d, NULL, 0, NULL, 0,
                        (size_t)d, NULL, 0 };
    if (gguf_type == GGUF_TYPE_IQ4_NL && n_tokens >= IQ4P_MIN_TOKENS)
        return iq4nl_tokens(&a, tp);
    if (gguf_type == GGUF_TYPE_Q8_0)
        a.amx = amx_pack_tokens(acts, nb, n_tokens, &a.amx_group_bytes);
    if (a.amx) {
        /* Chunks of one unit: 16-row units are few on a small model's
         * matrices (36 for d = 576) and an even split leaves cores idle. */
        int units = (d + Q8_AMX_ROWS - 1) / Q8_AMX_ROWS;
        if (tp) threadpool_dispatch_chunked(tp, q8a_amx_task, &a, units, 1);
        else    q8a_amx_task(&a, 0, 0, units);
        return 0;
    }
#if Q8A_LANE
    if ((gguf_type == GGUF_TYPE_Q8_0 || gguf_type == GGUF_TYPE_Q4_0 ||
         gguf_type == GGUF_TYPE_Q5_0) &&
        (a.lane = lane_pack_tokens(acts, nb, n_tokens, (a.i8mm = tn_q8_0_i8mm_ok()))) != NULL) {
        const int units = (d + Q8L_R - 1) / Q8L_R;
        void (*task)(void *, int, int, int) = gguf_type == GGUF_TYPE_Q4_0 ? q8a_lane_task_q4_0
                                            : gguf_type == GGUF_TYPE_Q5_0 ? q8a_lane_task_q5_0
                                            : q8a_lane_task;
        if (tp) threadpool_dispatch_chunked(tp, task, &a, units, 0);
        else    task(&a, 0, 0, units);
        return 0;
    }
#endif
    int units = gguf_type == GGUF_TYPE_Q8_0 ? (d + Q8T_R - 1) / Q8T_R : d;
#if TN_HAS_AVX2
    if (gguf_type == GGUF_TYPE_Q4_0 || gguf_type == GGUF_TYPE_Q5_0) units = (d + Q4T_R - 1) / Q4T_R;
#endif
    /* Claimed in chunks: a prompt's GEMM runs long enough that one slice
     * the OS delays would otherwise hold the whole dispatch (each unit's
     * result is independent of who computes it). */
    if (tp) threadpool_dispatch_chunked(tp, q8a_tokens_task, &a, units, 0);
    else    q8a_tokens_task(&a, 0, 0, units);
    return 0;
}
