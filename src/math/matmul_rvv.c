/*
 * matmul_rvv.c: RISC-V Vector (RVV 1.0) row kernels for Q8_0, Q4_K, Q6_K and F16
 * weights (2026-11-24).  See include/math/matmul_rvv.h for the contract.
 *
 * This file alone is compiled with -march=rv64gcv_zvfhmin (Makefile); the
 * callers in q8_0_act.c, matmul_q4k.c and matmul_f16.c reach it only after
 * tn_cpu_use_rvv(), so a binary built here still runs on an RV64GC core
 * without vectors.
 *
 * The code is vector-length agnostic: every loop asks vsetvl for its length,
 * and the 32-byte groups of Q8_0 and Q4_K use LMUL=2 so they fit in one
 * register group at VLEN=128 (the RVV 1.0 minimum for application cores).
 * Integer partial sums are exact (widening multiplies into i16, widening
 * multiply-accumulates or reductions into i32), so the Q8_0 and Q4_K dots
 * reproduce the scalar kernels' integer sums and, with the same float
 * expressions, their results.
 */

#include "math/matmul_rvv.h"
#include "core/f16.h"
#include <math.h>
#include <string.h>

#if TN_ARCH_RISCV && defined(__riscv_vector)
#include <riscv_vector.h>

#define Q8_0_BYTES 34
#define Q4K_BYTES  144

/* Q8_0 x Q8_0: per block, the exact int32 sum of 32 products, then the
 * scalar path's fmaf. */
float tn_rvv_dot_q8_0_q8_0(const uint8_t *row, const TnQ8_0ActBlock *a, int n_blocks) {
    const size_t vl = __riscv_vsetvl_e8m2(TN_Q8_0_BLOCK);
    const vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, 1);
    float acc = 0.0f;
    for (int b = 0; b < n_blocks; b++) {
        const uint8_t *blk = row + (size_t)b * Q8_0_BYTES;
        const vint8m2_t qw = __riscv_vle8_v_i8m2((const int8_t *)(blk + 2), vl);
        const vint8m2_t qa = __riscv_vle8_v_i8m2(a[b].qs, vl);
        const vint16m4_t p = __riscv_vwmul_vv_i16m4(qw, qa, vl);
        const int32_t si = __riscv_vmv_x_s_i32m1_i32(__riscv_vwredsum_vs_i16m4_i32m1(p, zero, vl));
        uint16_t h;
        memcpy(&h, blk, 2);
        acc = fmaf(tn_f16_to_f32(h) * a[b].d, (float)si, acc);
    }
    return acc;
}

/* matmul_q4k.c's half converter, kept identical (a -0 scale reads as +0)
 * so the dot below gives the scalar kernel's bits. */
static inline float q4k_rvv_f16(uint16_t h) {
    if ((h & 0x7fffu) == 0) return 0.0f;
    return tn_f16_to_f32(h);
}

/* matmul_q4k.c's q4k_decode_scales_raw. */
static inline void q4k_rvv_scales(const uint8_t *sc12, uint8_t *sc, uint8_t *mn) {
    for (int j = 0; j < 4; j++) {
        sc[j] = sc12[j] & 63;
        mn[j] = sc12[j + 4] & 63;
        sc[j + 4] = (uint8_t)((sc12[j + 8] & 0x0F) | ((sc12[j] >> 6) << 4));
        mn[j + 4] = (uint8_t)((sc12[j + 8] >> 4) | ((sc12[j + 4] >> 6) << 4));
    }
}

/* Q4_K x Q8K.  Each 64-element group: the low and high nibbles of 32
 * bytes times their 32 activations, widened to i16, then multiplied by the
 * sub-block scale and accumulated into i32 lanes; one reduction per
 * super-block gives the scalar int_dot.  Bounds: a product is at most
 * 15 * 128 = 1920 (i16), a lane at most 8 * 63 * 1920 < 2^20 (i32). */
float tn_rvv_dot_q4k_q8k(const uint8_t *row, const TnQ8KActBlock *a, int n_blocks) {
    const size_t vl = __riscv_vsetvl_e8m2(32);
    const vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, 1);
    float dot = 0.0f;
    for (int b = 0; b < n_blocks; b++) {
        const uint8_t *blk = row + (size_t)b * Q4K_BYTES;
        const TnQ8KActBlock *act = a + b;
        const float d_a = act->d;
        if (d_a == 0.0f) continue;
        uint16_t d_bits, dmin_bits;
        memcpy(&d_bits, blk, 2);
        memcpy(&dmin_bits, blk + 2, 2);
        const float d_w = q4k_rvv_f16(d_bits);
        const float dmin_w = q4k_rvv_f16(dmin_bits);
        uint8_t sc[8], mn[8];
        q4k_rvv_scales(blk + 4, sc, mn);

        const uint8_t *qs = blk + 16;
        vint32m8_t vacc = __riscv_vmv_v_x_i32m8(0, vl);
        for (int g = 0; g < 4; g++) {
            const vuint8m2_t q = __riscv_vle8_v_u8m2(qs + g * 32, vl);
            const vint8m2_t lo = __riscv_vreinterpret_v_u8m2_i8m2(__riscv_vand_vx_u8m2(q, 0x0F, vl));
            const vint8m2_t hi = __riscv_vreinterpret_v_u8m2_i8m2(__riscv_vsrl_vx_u8m2(q, 4, vl));
            const vint16m4_t pl = __riscv_vwmul_vv_i16m4(lo, __riscv_vle8_v_i8m2(act->qs + g * 64, vl), vl);
            const vint16m4_t ph = __riscv_vwmul_vv_i16m4(hi, __riscv_vle8_v_i8m2(act->qs + g * 64 + 32, vl), vl);
            vacc = __riscv_vwmacc_vx_i32m8(vacc, (int16_t)sc[2 * g], pl, vl);
            vacc = __riscv_vwmacc_vx_i32m8(vacc, (int16_t)sc[2 * g + 1], ph, vl);
        }
        const int32_t int_dot = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m8_i32m1(vacc, zero, vl));
        int32_t int_min = 0;
        for (int j = 0; j < 8; j++)
            int_min += (int32_t)mn[j] * ((int32_t)act->bsums[2 * j] + (int32_t)act->bsums[2 * j + 1]);
        dot += d_a * (d_w * (float)int_dot - dmin_w * (float)int_min);
    }
    return dot;
}

/* Q6_K x Q8K.  Per half (128 elements) and part p (32 elements l = 0..31):
 * the low 4 bits come from ql[l] (p 0, 2) or ql[l + 32] (p 1, 3), low or
 * high nibble by p >= 2, the top 2 bits from qh[l] >> 2p; q - 32 times the
 * activations, widened to i16 (|q a| <= 32 * 128), then each 16-element
 * half of the run by its own scale.  The sub-block sums go through one
 * reduction each so the int32 total is the scalar kernel's exactly. */
float tn_rvv_dot_q6k_q8k(const uint8_t *row, const TnQ8KActBlock *a, int n_blocks) {
    const size_t vl = __riscv_vsetvl_e8m1(16);
    const vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, 1);
    float dot = 0.0f;
    for (int b = 0; b < n_blocks; b++) {
        const uint8_t *blk = row + (size_t)b * TN_Q6K_BYTES;
        const int8_t *sc0 = (const int8_t *)(blk + 192);
        uint16_t dh;
        memcpy(&dh, blk + 208, 2);
        int32_t isum = 0;
        for (int h = 0; h < 2; h++) {
            const uint8_t *ql = blk + 64 * h, *qh = blk + 128 + 32 * h;
            const int8_t *ah = a[b].qs + 128 * h;
            for (int part = 0; part < 4; part++) {
                for (int half = 0; half < 2; half++) {
                    const int l0 = 16 * half;
                    vuint8m1_t lo = __riscv_vle8_v_u8m1(ql + l0 + ((part & 1) ? 32 : 0), vl);
                    lo = part >= 2 ? __riscv_vsrl_vx_u8m1(lo, 4, vl) : __riscv_vand_vx_u8m1(lo, 0x0F, vl);
                    vuint8m1_t hi = __riscv_vle8_v_u8m1(qh + l0, vl);
                    hi = __riscv_vand_vx_u8m1(__riscv_vsrl_vx_u8m1(hi, 2 * part, vl), 3, vl);
                    const vuint8m1_t u = __riscv_vor_vv_u8m1(lo, __riscv_vsll_vx_u8m1(hi, 4, vl), vl);
                    const vint8m1_t q = __riscv_vsub_vx_i8m1(__riscv_vreinterpret_v_u8m1_i8m1(u), 32, vl);
                    const vint16m2_t p = __riscv_vwmul_vv_i16m2(q, __riscv_vle8_v_i8m1(ah + 32 * part + l0, vl), vl);
                    const int32_t s = __riscv_vmv_x_s_i32m1_i32(__riscv_vwredsum_vs_i16m2_i32m1(p, zero, vl));
                    isum += s * sc0[8 * h + 2 * part + half];
                }
            }
        }
        dot += tn_f16_to_f32(dh) * a[b].d * (float)isum;
    }
    return dot;
}

/* F16 rows x F32 vector: halves widened with vfwcvt (Zvfhmin, exact for
 * every half), fused multiply-add into one LMUL=4 accumulator per row,
 * one ordered-free reduction at the end. */
void tn_rvv_f16_rows(float *out, const float *x, const tn_u16 *w, int n, int start, int end) {
    const size_t vlmax = __riscv_vsetvlmax_e32m4();
    for (int i = start; i < end; i++) {
        const tn_u16 *rw = w + (size_t)i * (size_t)n;
        vfloat32m4_t acc = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
        for (size_t j = 0; j < (size_t)n; ) {
            const size_t vl = __riscv_vsetvl_e16m2((size_t)n - j);
            const vfloat16m2_t h = __riscv_vreinterpret_v_u16m2_f16m2(__riscv_vle16_v_u16m2(rw + j, vl));
            const vfloat32m4_t wf = __riscv_vfwcvt_f_f_v_f32m4(h, vl);
            acc = __riscv_vfmacc_vv_f32m4_tu(acc, wf, __riscv_vle32_v_f32m4(x + j, vl), vl);
            j += vl;
        }
        const vfloat32m1_t s = __riscv_vfredusum_vs_f32m4_f32m1(acc, __riscv_vfmv_v_f_f32m1(0.0f, 1), vlmax);
        out[i] = __riscv_vfmv_f_s_f32m1_f32(s);
    }
}

#endif /* TN_ARCH_RISCV && __riscv_vector */
