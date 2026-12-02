/*
 * matmul_rvv.c: RISC-V Vector (RVV 1.0) row kernels for Q8_0, Q4_0, Q4_1, Q5_0,
 * Q5_1, Q4_K, Q5_K, Q3_K, Q2_K, Q6_K and F16 weights (2026-11-24, 2026-11-25).
 * See include/math/matmul_rvv.h for the contract.
 *
 * This file alone is compiled with -march=rv64gcv_zvfhmin (Makefile); the
 * callers in q8_0_act.c, matmul_q4k.c, matmul_q6k.c, matmul_kq.c and
 * matmul_f16.c reach it only after
 * tn_cpu_use_rvv(), so a binary built here still runs on an RV64GC core
 * without vectors.
 *
 * The code is vector-length agnostic for VLEN >= 128 (the V extension's
 * minimum; Zve* cores with less are not supported): every loop asks vsetvl
 * for its length, each dot runs at the smallest LMUL its data fills at
 * VLEN 256, and a 32-byte group that does not fit one register group at
 * VLEN 128 runs as two strips there.
 * Integer partial sums are exact (widening multiplies into i16, widening
 * multiply-accumulates or reductions into i32), so the integer dots
 * reproduce the scalar kernels' integer sums and, with the same float
 * expressions, their results.
 */

#include "math/matmul_rvv.h"
#include "core/f16.h"
#include <math.h>
#include <string.h>

#if TN_ARCH_RISCV && defined(__riscv_vector)
#include <riscv_vector.h>

#define Q4K_BYTES  144
#define Q3K_BYTES  110

/* Q4_0 / Q4_1 / Q5_0 / Q5_1 x Q8_0 (2026-11-25).  A block's 16 code bytes
 * give elements 0..15 (low nibbles) and 16..31 (high nibbles); for Q5 the
 * fifth bit of element j is bit j of the 32-bit qh, loaded straight into a
 * mask register.  The two halves multiply their activations into i16 and
 * widening reductions give the scalar path's exact int32 block sum.
 *
 * NB: a test of these dots needs rows longer than RVV_CHUNK blocks, or a
 * bug in the second chunk's float updates goes unseen (a Q6_K one did).
 *
 * The block sums of RVV_CHUNK blocks go to memory (vse32) and the float
 * update, q8_0_act.c's expression in its block order, runs over them
 * afterwards.  Moving each sum to a scalar register (vmv.x.s) instead
 * stalls the scalar pipeline until the vector unit drains: on the X100
 * that stall took more than half of the Q4_0 dot's time (perf), and the
 * deferred form decodes SmolLM2-1.7B Q4_0 at 7.2 tok/s instead of 5.1. */
#define RVV_CHUNK 8

/* The 32-element dots share one row loop keyed by type; always inlined so
 * each dot gets its own copy with the type a constant, at -O0 too (the
 * sanitizer test build, where a called form ran 2.2x master's dot). */
#define RVV_INLINE static inline __attribute__((always_inline))

enum { RVV_Q4_0, RVV_Q4_1, RVV_Q5_0, RVV_Q5_1, RVV_Q8_0 };

RVV_INLINE float rvv_f16_at(const uint8_t *p) {
    uint16_t h;
    memcpy(&h, p, 2);
    return tn_f16_to_f32(h);
}

/* The exact int32 sum of one block of type t against a, stored to *out.
 * Q8_0 runs strips of up to 32 bytes at LMUL 1, the 4- and 5-bit types
 * strips of up to 16 lanes of each half at LMUL 1/2 (one strip each at
 * VLEN 256, two at VLEN 128); a strip's i16 products (both halves summed:
 * at most 2 * 31 * 128) widen into the running reduction. */
RVV_INLINE void rvv_block_sum32(int t, const uint8_t *blk, const int8_t *qa, int32_t *out) {
    vint32m1_t red = __riscv_vmv_v_x_i32m1(0, 1);
    if (t == RVV_Q8_0) {
        const size_t vl = __riscv_vsetvl_e8m1(32);
        for (size_t j = 0; j < 32; j += vl) {
            const vint8m1_t qw = __riscv_vle8_v_i8m1((const int8_t *)(blk + 2 + j), vl);
            const vint16m2_t p = __riscv_vwmul_vv_i16m2(qw, __riscv_vle8_v_i8m1(qa + j, vl), vl);
            red = __riscv_vwredsum_vs_i16m2_i32m1(p, red, vl);
        }
        __riscv_vse32_v_i32m1(out, red, 1);
        return;
    }
    const size_t vl = __riscv_vsetvl_e8mf2(16);
    const int q5 = t == RVV_Q5_0 || t == RVV_Q5_1, q1 = t == RVV_Q4_1 || t == RVV_Q5_1;
    const uint8_t *qh = blk + 2 + 2 * q1;          /* Q5 only */
    const uint8_t *qs = blk + 2 + 2 * q1 + 4 * q5;
    for (size_t j = 0; j < 16; j += vl) {
        const vuint8mf2_t q = __riscv_vle8_v_u8mf2(qs + j, vl);
        vuint8mf2_t l = __riscv_vand_vx_u8mf2(q, 0x0F, vl), h = __riscv_vsrl_vx_u8mf2(q, 4, vl);
        if (q5) {
            /* qh bit i is element i's fifth bit; vlm reads mask bit i from
             * bit i % 8 of byte i / 8, the little-endian u32's order. */
            const vbool16_t m0 = __riscv_vlm_v_b16(qh + j / 8, vl);
            const vbool16_t m1 = __riscv_vlm_v_b16(qh + 2 + j / 8, vl);
            l = __riscv_vor_vx_u8mf2_mu(m0, l, l, 0x10, vl);
            h = __riscv_vor_vx_u8mf2_mu(m1, h, h, 0x10, vl);
        }
        vint8mf2_t lo = __riscv_vreinterpret_v_u8mf2_i8mf2(l);
        vint8mf2_t hi = __riscv_vreinterpret_v_u8mf2_i8mf2(h);
        if (!q1) {
            const int off = q5 ? 16 : 8;
            lo = __riscv_vsub_vx_i8mf2(lo, off, vl);
            hi = __riscv_vsub_vx_i8mf2(hi, off, vl);
        }
        vint16m1_t p = __riscv_vwmul_vv_i16m1(lo, __riscv_vle8_v_i8mf2(qa + j, vl), vl);
        p = __riscv_vwmacc_vv_i16m1(p, hi, __riscv_vle8_v_i8mf2(qa + 16 + j, vl), vl);
        red = __riscv_vwredsum_vs_i16m1_i32m1(p, red, vl);
    }
    __riscv_vse32_v_i32m1(out, red, 1);
}

/* A row of type t (bb bytes a block) against a: the block sums a chunk at
 * a time, then each block's float update in q8_0_act.c's form and order
 * (Q8_0: fmaf; the others: sum += dw * da * si, plus the Q4_1/Q5_1 min
 * term m * s in a sum of its own). */
RVV_INLINE float rvv_row_q8a(int t, size_t bb, const uint8_t *row, const TnQ8_0ActBlock *a,
                                int n_blocks) {
    int32_t si[RVV_CHUNK];
    float sum = 0.0f, mins = 0.0f;
    for (int b0 = 0; b0 < n_blocks; b0 += RVV_CHUNK) {
        const int nk = n_blocks - b0 < RVV_CHUNK ? n_blocks - b0 : RVV_CHUNK;
        for (int k = 0; k < nk; k++)
            rvv_block_sum32(t, row + (size_t)(b0 + k) * bb, a[b0 + k].qs, si + k);
        for (int k = 0; k < nk; k++) {
            const uint8_t *blk = row + (size_t)(b0 + k) * bb;
            const TnQ8_0ActBlock *ab = a + b0 + k;
            if (t == RVV_Q8_0) {
                sum = fmaf(rvv_f16_at(blk) * ab->d, (float)si[k], sum);
                continue;
            }
            sum += rvv_f16_at(blk) * ab->d * (float)si[k];
            if (t == RVV_Q4_1 || t == RVV_Q5_1) mins += rvv_f16_at(blk + 2) * ab->s;
        }
    }
    return (t == RVV_Q4_1 || t == RVV_Q5_1) ? sum + mins : sum;
}

float tn_rvv_dot_q8_0_q8_0(const uint8_t *row, const TnQ8_0ActBlock *a, int n_blocks) {
    return rvv_row_q8a(RVV_Q8_0, 34, row, a, n_blocks);
}

float tn_rvv_dot_q4_0_q8_0(const uint8_t *row, const TnQ8_0ActBlock *a, int n_blocks) {
    return rvv_row_q8a(RVV_Q4_0, 18, row, a, n_blocks);
}

float tn_rvv_dot_q4_1_q8_0(const uint8_t *row, const TnQ8_0ActBlock *a, int n_blocks) {
    return rvv_row_q8a(RVV_Q4_1, 20, row, a, n_blocks);
}

float tn_rvv_dot_q5_0_q8_0(const uint8_t *row, const TnQ8_0ActBlock *a, int n_blocks) {
    return rvv_row_q8a(RVV_Q5_0, 22, row, a, n_blocks);
}

float tn_rvv_dot_q5_1_q8_0(const uint8_t *row, const TnQ8_0ActBlock *a, int n_blocks) {
    return rvv_row_q8a(RVV_Q5_1, 24, row, a, n_blocks);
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
 * 15 * 128 = 1920 (i16), a lane at most 8 * 63 * 1920 < 2^20 (i32).  As in
 * the 32-element dots, the reductions of RVV_CHUNK super-blocks are stored
 * and the float updates (matmul_q4k.c's, in its order, skipping a block
 * whose activation scale is 0) run after them.  The min term stays in that
 * second loop: in the first, gcc vectorizes it and its result's move to a
 * scalar register brings the stall back. */
float tn_rvv_dot_q4k_q8k(const uint8_t *row, const TnQ8KActBlock *a, int n_blocks) {
    const size_t vl = __riscv_vsetvl_e8m1(32);
    const vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, 1);
    int32_t idot[RVV_CHUNK];
    float dot = 0.0f;
    for (int b0 = 0; b0 < n_blocks; b0 += RVV_CHUNK) {
        const int nk = n_blocks - b0 < RVV_CHUNK ? n_blocks - b0 : RVV_CHUNK;
        for (int k = 0; k < nk; k++) {
            const uint8_t *blk = row + (size_t)(b0 + k) * Q4K_BYTES;
            const TnQ8KActBlock *act = a + b0 + k;
            if (act->d == 0.0f) continue;
            uint8_t sc[8], mn[8];
            q4k_rvv_scales(blk + 4, sc, mn);
            const uint8_t *qs = blk + 16;
            vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, vl);
            for (int g = 0; g < 4; g++) {
                for (size_t j = 0, n; j < 32; j += n) {
                    n = __riscv_vsetvl_e8m1(32 - j);
                    const vuint8m1_t q = __riscv_vle8_v_u8m1(qs + g * 32 + j, n);
                    const int8_t *al = act->qs + g * 64 + j;
                    const vint8m1_t lo =
                        __riscv_vreinterpret_v_u8m1_i8m1(__riscv_vand_vx_u8m1(q, 0x0F, n));
                    const vint8m1_t hi =
                        __riscv_vreinterpret_v_u8m1_i8m1(__riscv_vsrl_vx_u8m1(q, 4, n));
                    const vint16m2_t pl = __riscv_vwmul_vv_i16m2(lo, __riscv_vle8_v_i8m1(al, n), n);
                    const vint16m2_t ph =
                        __riscv_vwmul_vv_i16m2(hi, __riscv_vle8_v_i8m1(al + 32, n), n);
                    vacc = __riscv_vwmacc_vx_i32m4_tu(vacc, (int16_t)sc[2 * g], pl, n);
                    vacc = __riscv_vwmacc_vx_i32m4_tu(vacc, (int16_t)sc[2 * g + 1], ph, n);
                }
            }
            __riscv_vse32_v_i32m1(idot + k, __riscv_vredsum_vs_i32m4_i32m1(vacc, zero, vl), 1);
        }
        for (int k = 0; k < nk; k++) {
            const uint8_t *blk = row + (size_t)(b0 + k) * Q4K_BYTES;
            const TnQ8KActBlock *act = a + b0 + k;
            const float d_a = act->d;
            if (d_a == 0.0f) continue;
            uint8_t sc[8], mn[8];
            q4k_rvv_scales(blk + 4, sc, mn);
            int32_t int_min = 0;
            for (int j = 0; j < 8; j++)
                int_min += (int32_t)mn[j] *
                           ((int32_t)act->bsums[2 * j] + (int32_t)act->bsums[2 * j + 1]);
            uint16_t d_bits, dmin_bits;
            memcpy(&d_bits, blk, 2);
            memcpy(&dmin_bits, blk + 2, 2);
            const float d_w = q4k_rvv_f16(d_bits);
            const float dmin_w = q4k_rvv_f16(dmin_bits);
            dot += d_a * (d_w * (float)idot[k] - dmin_w * (float)int_min);
        }
    }
    return dot;
}

/* One Q4_K row against nt <= 4 tokens (2026-12-02): the scale decode and
 * the nibble loads run once per block for the tokens, and each token's
 * integer sum and float update are tn_rvv_dot_q4k_q8k's (exact sums;
 * the same float expression in block order, a block whose activation
 * scale is 0 skipped for that token), so every result keeps that
 * function's bits.  The per-token reductions of RVV_CHUNK blocks are
 * stored before the float updates, as in the row dot. */
void tn_rvv_dot_q4k_q8k_multi4(const uint8_t *row, const TnQ8KActBlock *const *acts, int nt,
                               int n_blocks, float *out) {
    const size_t vl = __riscv_vsetvl_e8m1(32);
    const vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, 1);
    int32_t idot[RVV_CHUNK][4];
    float dot[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (int b0 = 0; b0 < n_blocks; b0 += RVV_CHUNK) {
        const int nk = n_blocks - b0 < RVV_CHUNK ? n_blocks - b0 : RVV_CHUNK;
        for (int k = 0; k < nk; k++) {
            const uint8_t *blk = row + (size_t)(b0 + k) * Q4K_BYTES;
            uint8_t sc[8], mn[8];
            q4k_rvv_scales(blk + 4, sc, mn);
            const uint8_t *qs = blk + 16;
            /* Four named accumulators: RVV types cannot form arrays. */
            vint32m4_t v0 = __riscv_vmv_v_x_i32m4(0, vl), v1 = v0, v2 = v0, v3 = v0;
            const int8_t *a0 = acts[0][b0 + k].qs;
            const int8_t *a1 = nt > 1 ? acts[1][b0 + k].qs : a0;
            const int8_t *a2 = nt > 2 ? acts[2][b0 + k].qs : a0;
            const int8_t *a3 = nt > 3 ? acts[3][b0 + k].qs : a0;
            for (int g = 0; g < 4; g++) {
                for (size_t j = 0, n; j < 32; j += n) {
                    n = __riscv_vsetvl_e8m1(32 - j);
                    const vuint8m1_t q = __riscv_vle8_v_u8m1(qs + g * 32 + j, n);
                    const vint8m1_t lo =
                        __riscv_vreinterpret_v_u8m1_i8m1(__riscv_vand_vx_u8m1(q, 0x0F, n));
                    const vint8m1_t hi =
                        __riscv_vreinterpret_v_u8m1_i8m1(__riscv_vsrl_vx_u8m1(q, 4, n));
                    const size_t o = (size_t)g * 64 + j;
                    const int16_t sl = (int16_t)sc[2 * g], sh = (int16_t)sc[2 * g + 1];
#define Q4KM_TOK(V, A)                                                                     \
    V = __riscv_vwmacc_vx_i32m4_tu(                                                        \
        V, sl, __riscv_vwmul_vv_i16m2(lo, __riscv_vle8_v_i8m1(A + o, n), n), n);           \
    V = __riscv_vwmacc_vx_i32m4_tu(                                                        \
        V, sh, __riscv_vwmul_vv_i16m2(hi, __riscv_vle8_v_i8m1(A + o + 32, n), n), n)
                    Q4KM_TOK(v0, a0);
                    if (nt > 1) { Q4KM_TOK(v1, a1); }
                    if (nt > 2) { Q4KM_TOK(v2, a2); }
                    if (nt > 3) { Q4KM_TOK(v3, a3); }
#undef Q4KM_TOK
                }
            }
            __riscv_vse32_v_i32m1(&idot[k][0], __riscv_vredsum_vs_i32m4_i32m1(v0, zero, vl), 1);
            __riscv_vse32_v_i32m1(&idot[k][1], __riscv_vredsum_vs_i32m4_i32m1(v1, zero, vl), 1);
            __riscv_vse32_v_i32m1(&idot[k][2], __riscv_vredsum_vs_i32m4_i32m1(v2, zero, vl), 1);
            __riscv_vse32_v_i32m1(&idot[k][3], __riscv_vredsum_vs_i32m4_i32m1(v3, zero, vl), 1);
        }
        for (int k = 0; k < nk; k++) {
            const uint8_t *blk = row + (size_t)(b0 + k) * Q4K_BYTES;
            uint8_t sc[8], mn[8];
            q4k_rvv_scales(blk + 4, sc, mn);
            uint16_t d_bits, dmin_bits;
            memcpy(&d_bits, blk, 2);
            memcpy(&dmin_bits, blk + 2, 2);
            const float d_w = q4k_rvv_f16(d_bits);
            const float dmin_w = q4k_rvv_f16(dmin_bits);
            for (int t = 0; t < nt; t++) {
                const TnQ8KActBlock *act = acts[t] + b0 + k;
                const float d_a = act->d;
                if (d_a == 0.0f) continue;
                int32_t int_min = 0;
                for (int j = 0; j < 8; j++)
                    int_min += (int32_t)mn[j] *
                               ((int32_t)act->bsums[2 * j] + (int32_t)act->bsums[2 * j + 1]);
                dot[t] += d_a * (d_w * (float)idot[k][t] - dmin_w * (float)int_min);
            }
        }
    }
    for (int t = 0; t < nt; t++) out[t] = dot[t];
}

/* Q6_K x Q8K.  Per half (128 elements) and part p (32 elements l = 0..31):
 * the low 4 bits come from ql[l] (p 0, 2) or ql[l + 32] (p 1, 3), low or
 * high nibble by p >= 2, the top 2 bits from qh[l] >> 2p; q - 32 times the
 * activations, widened to i16 (|q a| <= 32 * 128), then each 16-element
 * run by its own scale into i32 lanes (a lane at most 16 * 128 * 4096 =
 * 2^23).  One reduction per block gives the scalar kernel's int32 total
 * exactly; the totals of RVV_CHUNK blocks are stored before the float
 * updates, as above. */
float tn_rvv_dot_q6k_q8k(const uint8_t *row, const TnQ8KActBlock *a, int n_blocks) {
    const size_t vl = __riscv_vsetvl_e8m1(16);
    const vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, 1);
    int32_t isum[RVV_CHUNK];
    float dot = 0.0f;
    for (int b0 = 0; b0 < n_blocks; b0 += RVV_CHUNK) {
        const int nk = n_blocks - b0 < RVV_CHUNK ? n_blocks - b0 : RVV_CHUNK;
        for (int k = 0; k < nk; k++) {
            const uint8_t *blk = row + (size_t)(b0 + k) * TN_Q6K_BYTES;
            const int8_t *sc0 = (const int8_t *)(blk + 192);
            vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, vl);
            for (int h = 0; h < 2; h++) {
                const uint8_t *ql = blk + 64 * h, *qh = blk + 128 + 32 * h;
                const int8_t *ah = a[b0 + k].qs + 128 * h;
                for (int part = 0; part < 4; part++) {
                    for (int half = 0; half < 2; half++) {
                        const int l0 = 16 * half;
                        vuint8m1_t lo = __riscv_vle8_v_u8m1(ql + l0 + ((part & 1) ? 32 : 0), vl);
                        lo = part >= 2 ? __riscv_vsrl_vx_u8m1(lo, 4, vl)
                                       : __riscv_vand_vx_u8m1(lo, 0x0F, vl);
                        vuint8m1_t hi = __riscv_vle8_v_u8m1(qh + l0, vl);
                        hi = __riscv_vand_vx_u8m1(__riscv_vsrl_vx_u8m1(hi, 2 * part, vl), 3, vl);
                        const vuint8m1_t u =
                            __riscv_vor_vv_u8m1(lo, __riscv_vsll_vx_u8m1(hi, 4, vl), vl);
                        const vint8m1_t q =
                            __riscv_vsub_vx_i8m1(__riscv_vreinterpret_v_u8m1_i8m1(u), 32, vl);
                        const vint8m1_t av = __riscv_vle8_v_i8m1(ah + 32 * part + l0, vl);
                        const vint16m2_t p = __riscv_vwmul_vv_i16m2(q, av, vl);
                        vacc = __riscv_vwmacc_vx_i32m4(vacc, sc0[8 * h + 2 * part + half], p, vl);
                    }
                }
            }
            __riscv_vse32_v_i32m1(isum + k, __riscv_vredsum_vs_i32m4_i32m1(vacc, zero, vl), 1);
        }
        for (int k = 0; k < nk; k++) {
            uint16_t dh;
            memcpy(&dh, row + (size_t)(b0 + k) * TN_Q6K_BYTES + 208, 2);
            dot += tn_f16_to_f32(dh) * a[b0 + k].d * (float)isum[k];
        }
    }
    return dot;
}

/* One Q6_K row against nt <= 4 tokens (2026-12-02): each 16-element strip's
 * signed codes (q - 32) are built once and multiplied with every token's
 * activations; each token's integer sum and float update are
 * tn_rvv_dot_q6k_q8k's, so every result keeps that function's bits. */
void tn_rvv_dot_q6k_q8k_multi4(const uint8_t *row, const TnQ8KActBlock *const *acts, int nt,
                               int n_blocks, float *out) {
    const size_t vl = __riscv_vsetvl_e8m1(16);
    const vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, 1);
    int32_t isum[RVV_CHUNK][4];
    float dot[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (int b0 = 0; b0 < n_blocks; b0 += RVV_CHUNK) {
        const int nk = n_blocks - b0 < RVV_CHUNK ? n_blocks - b0 : RVV_CHUNK;
        for (int k = 0; k < nk; k++) {
            const uint8_t *blk = row + (size_t)(b0 + k) * TN_Q6K_BYTES;
            const int8_t *sc0 = (const int8_t *)(blk + 192);
            /* Four named accumulators: RVV types cannot form arrays. */
            vint32m4_t v0 = __riscv_vmv_v_x_i32m4(0, vl), v1 = v0, v2 = v0, v3 = v0;
            const int8_t *a0 = acts[0][b0 + k].qs;
            const int8_t *a1 = nt > 1 ? acts[1][b0 + k].qs : a0;
            const int8_t *a2 = nt > 2 ? acts[2][b0 + k].qs : a0;
            const int8_t *a3 = nt > 3 ? acts[3][b0 + k].qs : a0;
            for (int h = 0; h < 2; h++) {
                const uint8_t *ql = blk + 64 * h, *qh = blk + 128 + 32 * h;
                for (int part = 0; part < 4; part++) {
                    for (int half = 0; half < 2; half++) {
                        const int l0 = 16 * half;
                        vuint8m1_t lo = __riscv_vle8_v_u8m1(ql + l0 + ((part & 1) ? 32 : 0), vl);
                        lo = part >= 2 ? __riscv_vsrl_vx_u8m1(lo, 4, vl)
                                       : __riscv_vand_vx_u8m1(lo, 0x0F, vl);
                        vuint8m1_t hi = __riscv_vle8_v_u8m1(qh + l0, vl);
                        hi = __riscv_vand_vx_u8m1(__riscv_vsrl_vx_u8m1(hi, 2 * part, vl), 3, vl);
                        const vuint8m1_t u =
                            __riscv_vor_vv_u8m1(lo, __riscv_vsll_vx_u8m1(hi, 4, vl), vl);
                        const vint8m1_t q =
                            __riscv_vsub_vx_i8m1(__riscv_vreinterpret_v_u8m1_i8m1(u), 32, vl);
                        const int16_t s = sc0[8 * h + 2 * part + half];
                        const size_t o = (size_t)128 * h + 32 * part + l0;
#define Q6KM_TOK(V, A) \
    V = __riscv_vwmacc_vx_i32m4(                                                           \
        V, s, __riscv_vwmul_vv_i16m2(q, __riscv_vle8_v_i8m1(A + o, vl), vl), vl)
                        Q6KM_TOK(v0, a0);
                        if (nt > 1) { Q6KM_TOK(v1, a1); }
                        if (nt > 2) { Q6KM_TOK(v2, a2); }
                        if (nt > 3) { Q6KM_TOK(v3, a3); }
#undef Q6KM_TOK
                    }
                }
            }
            __riscv_vse32_v_i32m1(&isum[k][0], __riscv_vredsum_vs_i32m4_i32m1(v0, zero, vl), 1);
            __riscv_vse32_v_i32m1(&isum[k][1], __riscv_vredsum_vs_i32m4_i32m1(v1, zero, vl), 1);
            __riscv_vse32_v_i32m1(&isum[k][2], __riscv_vredsum_vs_i32m4_i32m1(v2, zero, vl), 1);
            __riscv_vse32_v_i32m1(&isum[k][3], __riscv_vredsum_vs_i32m4_i32m1(v3, zero, vl), 1);
        }
        for (int k = 0; k < nk; k++) {
            uint16_t dh;
            memcpy(&dh, row + (size_t)(b0 + k) * TN_Q6K_BYTES + 208, 2);
            const float dw = tn_f16_to_f32(dh);
            for (int t = 0; t < nt; t++) dot[t] += dw * acts[t][b0 + k].d * (float)isum[k][t];
        }
    }
    for (int t = 0; t < nt; t++) out[t] = dot[t];
}

/* Q5_K block (2026-11-25): the exact sum over 256 elements of
 * sc[sub] * q * a, as matmul_kq.c's q5k_block_dot.  Q4_K's shape with the
 * fifth bit: bit 2g (low half of group g) or 2g + 1 (high half) of qh[i]
 * moved to bit 4.  Bounds: a product is at most 31 * 128 (i16), a lane at
 * most 8 * 63 * 3968 < 2^22 (i32).  Strips of up to 32 bytes at LMUL 1
 * (one at VLEN 256). */
int32_t tn_rvv_q5k_block_dot(const uint8_t *qh, const uint8_t *qs, const uint8_t *sc,
                             const int8_t *a) {
    const size_t vl = __riscv_vsetvl_e8m1(32);
    const vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, vl);
    for (size_t j = 0; j < 32; j += vl) {
        const vuint8m1_t hb = __riscv_vle8_v_u8m1(qh + j, vl);
        for (int g = 0; g < 4; g++) {
            const vuint8m1_t q = __riscv_vle8_v_u8m1(qs + 32 * g + j, vl);
            const vuint8m1_t h0 = __riscv_vsll_vx_u8m1(
                __riscv_vand_vx_u8m1(__riscv_vsrl_vx_u8m1(hb, 2 * g, vl), 1, vl), 4, vl);
            const vuint8m1_t h1 = __riscv_vsll_vx_u8m1(
                __riscv_vand_vx_u8m1(__riscv_vsrl_vx_u8m1(hb, 2 * g + 1, vl), 1, vl), 4, vl);
            const vuint8m1_t lo = __riscv_vor_vv_u8m1(__riscv_vand_vx_u8m1(q, 0x0F, vl), h0, vl);
            const vuint8m1_t hi = __riscv_vor_vv_u8m1(__riscv_vsrl_vx_u8m1(q, 4, vl), h1, vl);
            const vint8m1_t al = __riscv_vle8_v_i8m1(a + 64 * g + j, vl);
            const vint8m1_t ah = __riscv_vle8_v_i8m1(a + 64 * g + 32 + j, vl);
            const vint16m2_t pl =
                __riscv_vwmul_vv_i16m2(__riscv_vreinterpret_v_u8m1_i8m1(lo), al, vl);
            const vint16m2_t ph =
                __riscv_vwmul_vv_i16m2(__riscv_vreinterpret_v_u8m1_i8m1(hi), ah, vl);
            vacc = __riscv_vwmacc_vx_i32m4(vacc, (int16_t)sc[2 * g], pl, vl);
            vacc = __riscv_vwmacc_vx_i32m4(vacc, (int16_t)sc[2 * g + 1], ph, vl);
        }
    }
    return __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m4_i32m1(vacc, zero, vl));
}

/* Q2_K block (2026-11-25): the exact sum over 256 elements of s[sub] * u * a,
 * with u the 2-bit code (0..3), as matmul_kq.c's q2plane_block_dot.  Each
 * 16-element sub-block is one strip of up to 16 lanes at LMUL 1/2 (one at
 * VLEN 256 and above), so its scale multiplies the strip's i16 products
 * into the i32 lanes (|u a| <= 3 * 128, |s| <= 15) and one reduction ends
 * the block.  (Q6_K stays at LMUL 1 with vl 16: at 1/2 it measured slower
 * on the X100, 7.1 against 7.4 tok/s on SmolLM2-1.7B Q4_K_M.) */
int32_t tn_rvv_q2k_block_dot(const uint8_t *qs, const int *s, const int8_t *a) {
    const size_t vl = __riscv_vsetvl_e8mf2(16);
    const vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m2_t vacc = __riscv_vmv_v_x_i32m2(0, vl);
    for (int i0 = 0; i0 < 32; i0 += (int)vl) {
        for (int h = 0; h < 2; h++) {
            const vuint8mf2_t q = __riscv_vle8_v_u8mf2(qs + 32 * h + i0, vl);
            for (int j = 0; j < 4; j++) {
                const vuint8mf2_t u =
                    __riscv_vand_vx_u8mf2(__riscv_vsrl_vx_u8mf2(q, 2 * j, vl), 3, vl);
                const vint16m1_t p = __riscv_vwmul_vv_i16m1(
                    __riscv_vreinterpret_v_u8mf2_i8mf2(u),
                    __riscv_vle8_v_i8mf2(a + 128 * h + 32 * j + i0, vl), vl);
                vacc = __riscv_vwmacc_vx_i32m2(vacc, (int16_t)s[8 * h + 2 * j + i0 / 16], p, vl);
            }
        }
    }
    return __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m2_i32m1(vacc, zero, vl));
}

/* Q3_K's 12 scale bytes -> its 16 six-bit scales, each minus 32.  The four
 * low nibbles and the two-bit high parts of four scales at a time, as
 * 32-bit words (matmul_kq.c's kq_decode_q3_scales, one scale at a time,
 * gives the same bytes): scale 4w + k is byte k of word w. */
static inline void q3k_rvv_scales(const uint8_t *p, int8_t *s) {
    uint32_t w[4];
    memcpy(w, p, 12);
    const uint32_t hi = w[2], m4 = 0x0F0F0F0Fu, m2 = 0x03030303u;
    w[2] = ((w[0] >> 4) & m4) | (((hi >> 4) & m2) << 4);
    w[3] = ((w[1] >> 4) & m4) | (((hi >> 6) & m2) << 4);
    w[0] = (w[0] & m4) | ((hi & m2) << 4);
    w[1] = (w[1] & m4) | (((hi >> 2) & m2) << 4);
    /* Each byte x in 0..63 to x - 32 without borrows between bytes: flip
     * bit 5, then copy it into bits 6 and 7 (a 6-bit sign extension). */
    for (int i = 0; i < 4; i++) {
        const uint32_t t = w[i] ^ 0x20202020u, sign = t & 0x20202020u;
        w[i] = t | (sign << 1) | (sign << 2);
    }
    memcpy(s, w, 16);
}

/* Q3_K x Q8K (2026-12-01): the whole row.  Element 128h + 32j + i has the
 * 2-bit code (qs[32h + i] >> 2j) & 3 and the high bit (hm[i] >> (4h + j))
 * & 1, and its value is code + 4 * high - 4 (matmul_kq.c's block layout).
 * The -4 goes into the code here: where the high bit is clear the code
 * gets 0xFC or'd in, which is code - 4 as a signed byte, so no bias term
 * over the activation sums is needed.  Each 16-element sub-block is one
 * strip at LMUL 1/2 whose i16 products (|q a| <= 4 * 128) its scale
 * (|s| <= 32) multiplies into i32 lanes; one reduction per block gives the
 * scalar int_dot exactly, and the totals of RVV_CHUNK blocks are stored
 * before the float updates (in tn_dot_q3k_row_q8k's form and order), as
 * for the other K types. */
float tn_rvv_dot_q3k_q8k(const uint8_t *row, const TnQ8KActBlock *a, int n_blocks) {
    const size_t vl = __riscv_vsetvl_e8mf2(16);
    const vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, 1);
    int32_t isum[RVV_CHUNK];
    float dot = 0.0f;
    for (int b0 = 0; b0 < n_blocks; b0 += RVV_CHUNK) {
        const int nk = n_blocks - b0 < RVV_CHUNK ? n_blocks - b0 : RVV_CHUNK;
        for (int k = 0; k < nk; k++) {
            const uint8_t *blk = row + (size_t)(b0 + k) * Q3K_BYTES;
            const uint8_t *hm = blk, *qs = blk + 32;
            const int8_t *aq = a[b0 + k].qs;
            int8_t s[16];
            q3k_rvv_scales(blk + 96, s);
            vint32m2_t vacc = __riscv_vmv_v_x_i32m2(0, vl);
            for (int i0 = 0; i0 < 32; i0 += (int)vl) {
                const vuint8mf2_t hb = __riscv_vle8_v_u8mf2(hm + i0, vl);
                for (int h = 0; h < 2; h++) {
                    const vuint8mf2_t q = __riscv_vle8_v_u8mf2(qs + 32 * h + i0, vl);
                    for (int j = 0; j < 4; j++) {
                        const vuint8mf2_t lo =
                            __riscv_vand_vx_u8mf2(__riscv_vsrl_vx_u8mf2(q, 2 * j, vl), 3, vl);
                        const vbool16_t clear = __riscv_vmseq_vx_u8mf2_b16(
                            __riscv_vand_vx_u8mf2(hb, (uint8_t)(1u << (4 * h + j)), vl), 0, vl);
                        const vuint8mf2_t u = __riscv_vor_vx_u8mf2_mu(clear, lo, lo, 0xFC, vl);
                        const vint16m1_t p = __riscv_vwmul_vv_i16m1(
                            __riscv_vreinterpret_v_u8mf2_i8mf2(u),
                            __riscv_vle8_v_i8mf2(aq + 128 * h + 32 * j + i0, vl), vl);
                        vacc = __riscv_vwmacc_vx_i32m2(vacc, s[8 * h + 2 * j + i0 / 16], p, vl);
                    }
                }
            }
            __riscv_vse32_v_i32m1(isum + k, __riscv_vredsum_vs_i32m2_i32m1(vacc, zero, vl), 1);
        }
        for (int k = 0; k < nk; k++) {
            const uint8_t *blk = row + (size_t)(b0 + k) * Q3K_BYTES;
            dot += rvv_f16_at(blk + 108) * a[b0 + k].d * (float)isum[k];
        }
    }
    return dot;
}

/* F16 rows x F32 vector: halves widened with vfwcvt (Zvfhmin, exact for
 * every half), fused multiply-add into one LMUL=4 accumulator per row,
 * one ordered-free reduction at the end.  gcc 13 defines __riscv_zvfhmin
 * as 0 (it takes the extension name but has no f16 vector intrinsics), so
 * there the F16 rows stay scalar (tn_rvv_has_f16() is 0). */
#if defined(__riscv_zvfhmin) && __riscv_zvfhmin > 0
int tn_rvv_has_f16(void) { return 1; }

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
#else
int tn_rvv_has_f16(void) { return 0; }

void tn_rvv_f16_rows(float *out, const float *x, const tn_u16 *w, int n, int start, int end) {
    (void)out; (void)x; (void)w; (void)n; (void)start; (void)end;
}
#endif /* __riscv_zvfhmin */

#endif /* TN_ARCH_RISCV && __riscv_vector */
