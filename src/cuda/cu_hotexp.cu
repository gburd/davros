/*
 * cuda/cu_hotexp: the MoE split's GPU expert cache with the host's bits
 * (row 5-245). The device runs a host layer's cached picks with the
 * arithmetic of the host's own expert executor (transformer/moe_experts.c)
 * on the host's Q8_K activations, so a pick's down output has the host's
 * bits; the host sums every pick (DvHostFfn.run_cached). Which side ran
 * an expert then cannot change a result.
 *
 * What is reproduced, per pick (x86-64 hosts, the only ones the check at
 * create accepts so far):
 *   - Q4_K row dot on Q8_K (matmul_q4k.c, AVX2 and AVX-512 VNNI alike):
 *     each super-block's integer sums in the 8 lanes of 32 bits the AVX2
 *     kernel forms, acc_i = fma(da * dw, (float)s_i, acc_i) block by
 *     block (a block with da == 0 skipped), the min term in 4 lanes
 *     am_k = fma(-da * dmin, (float)p_k, am_k), then the fixed reduction
 *     ((a0+a4)+(a2+a6))+((a1+a5)+(a3+a7)) + ((m0+m2)+(m1+m3)).
 *   - Q6_K row dot on Q8_K (matmul_q6k.c AVX2, built without contraction):
 *     dot = dot + (dw * da) * (float)isum, block by block.
 *   - SiLU: AVX-512 hosts (silu_avx512) x * (1 / (1 + e)) with its exp
 *     polynomial; AVX2 hosts (silu_avx2) x / (1 + expf(-x)) with glibc's
 *     expf (the x86-64 FMA build of ARM's table method: the product
 *     InvLn2N * x fused into both of its uses). Then h * u.
 *   - The hidden row's Q8_K (quantize_to_q8k): d = amax / 127, codes
 *     rint(clamp(v * (127 / amax))), block sums of 16.
 * Every float operation is an explicit _rn intrinsic, so nvcc's own
 * contraction cannot change them.
 */
#include "cuda/cu_kernels.h"
#include "cuda/cu_compat.h"

#include <stdint.h>

#define ST(s) ((cudaStream_t)(s))
#define LAUNCHED() (cudaPeekAtLastError() == cudaSuccess ? 0 : -1)

#define HX_WARPS 8   /* warps a block: one output row each */

/* The host's TnQ8KActBlock (math/matmul_q4k.h), 292 bytes: codes are only
 * 4-byte aligned in an array of them. */
struct HxQ8K {
    float d;
    int8_t qs[256];
    int16_t bsums[16];
};

static __device__ __forceinline__ float hx_h2f(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

/* A Q4_K super-block's 6-bit scales and mins (GGUF's 12-byte packing). */
static __device__ __forceinline__ void hx_q4k_scales(const uint8_t *blk, int sc[8], int mn[8]) {
    const uint8_t *s = blk + 4;
#pragma unroll
    for (int j = 0; j < 4; j++) { sc[j] = s[j] & 63; mn[j] = s[j + 4] & 63; }
#pragma unroll
    for (int j = 4; j < 8; j++) {
        sc[j] = (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4);
        mn[j] = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
    }
}

/* One Q4_K row (nb super-blocks) on the Q8_K row a, by one warp; the
 * result in lane 0. A pass covers 8 blocks: lane L takes block b0 + L / 4
 * and the host's lanes 2q, 2q + 1 (q = L % 4) of it, and its min partial
 * p_q; the partials go through shared memory, then lanes 0..7 run the 8
 * accumulator chains and lanes 8..11 the 4 min chains over the pass's
 * blocks in order. Integer sums are exact, so their own order is free. */
static __device__ float hx_q4k_row(const uint8_t *row, const HxQ8K *a, int nb, int *sh_s,
                                   int *sh_m, float *sh_c, float *sh_cm) {
    const int L = threadIdx.x & 31, q = L & 3;
    float acc = 0.0f;   /* lanes 0..7: the host's acc_L; lanes 8..11: am_{L-8} */
    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int b = b0 + (L >> 2);
        if (b < nb) {
            const uint8_t *blk = row + (size_t)b * 144;
            const HxQ8K *ab = a + b;
            int sc[8], mn[8];
            hx_q4k_scales(blk, sc, mn);
            int s0 = 0, s1 = 0;
            const uint8_t *qs = blk + 16;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const uint2 wq = *(const uint2 *)(qs + 32 * j + 8 * q);
                const uint32_t *pl = (const uint32_t *)(ab->qs + 64 * j + 8 * q);
                const uint32_t *ph = (const uint32_t *)(ab->qs + 64 * j + 32 + 8 * q);
                const int lo0 = cu_dp4a((int)(wq.x & 0x0F0F0F0Fu), (int)pl[0], 0);
                const int hi0 = cu_dp4a((int)((wq.x >> 4) & 0x0F0F0F0Fu), (int)ph[0], 0);
                const int lo1 = cu_dp4a((int)(wq.y & 0x0F0F0F0Fu), (int)pl[1], 0);
                const int hi1 = cu_dp4a((int)((wq.y >> 4) & 0x0F0F0F0Fu), (int)ph[1], 0);
                s0 += sc[2 * j] * lo0 + sc[2 * j + 1] * hi0;
                s1 += sc[2 * j] * lo1 + sc[2 * j + 1] * hi1;
            }
            sh_s[(L >> 2) * 8 + 2 * q] = s0;
            sh_s[(L >> 2) * 8 + 2 * q + 1] = s1;
            /* _mm_hadd_epi16 of the block sums (int16 wraps), then madd pairs. */
            const int q0 = (int16_t)(ab->bsums[4 * q] + ab->bsums[4 * q + 1]);
            const int q1 = (int16_t)(ab->bsums[4 * q + 2] + ab->bsums[4 * q + 3]);
            sh_m[(L >> 2) * 4 + q] = mn[2 * q] * q0 + mn[2 * q + 1] * q1;
            if (q == 0) {
                const float da = ab->d;
                const float dw = hx_h2f(*(const uint16_t *)blk);
                const float dm = hx_h2f(*(const uint16_t *)(blk + 2));
                sh_c[L >> 2] = __fmul_rn(da, dw);
                sh_cm[L >> 2] = __fmul_rn(-da, dm);
                if (da == 0.0f) sh_c[L >> 2] = __int_as_float(0x7fc00001);   /* skipped */
            }
        }
        __syncwarp();
        const int kn = min(8, nb - b0);
        for (int t = 0; t < kn; t++) {
            const float c = sh_c[t];
            if (__float_as_int(c) == 0x7fc00001) continue;
            if (L < 8) acc = __fmaf_rn(c, (float)sh_s[t * 8 + L], acc);
            else if (L < 12) acc = __fmaf_rn(sh_cm[t], (float)sh_m[t * 4 + L - 8], acc);
        }
        __syncwarp();
    }
    /* XOR partners: lanes 0..3 pair with 4..7, then 0..1 with 2..3, then 0
     * with 1 (and lanes 8, 9 with 10, 11, then 8 with 9), as the host's. */
    const float a4 = CU_SHFL_XOR(acc, 4);
    const float l = __fadd_rn(acc, a4);             /* lanes 0..3: a_L + a_{L+4} */
    const float l2 = CU_SHFL_XOR(l, 2);
    const float p = __fadd_rn(l, l2);               /* lane 0: l0 + l2; lane 1: l1 + l3 */
    const float p1 = CU_SHFL_XOR(p, 1);
    const float main_dot = __fadd_rn(p, p1);
    const float m2 = CU_SHFL_XOR(acc, 2);          /* lane 8: m2; lane 9: m3 */
    const float mp = __fadd_rn(acc, m2);
    const float mp1 = CU_SHFL_XOR(mp, 1);
    const float mm = CU_SHFL(__fadd_rn(mp, mp1), 8);
    return __fadd_rn(main_dot, mm);
}

/* One Q6_K row (nb super-blocks of 210 bytes) on a, by one warp; the
 * result in lane 0. Lane L takes 32 of block b0 + L / 8's elements (half
 * (L % 8) / 4, positions 8 (L % 4) .. + 7 of all four quarters); the 8
 * lanes' integer sums meet by shuffles, then every lane runs the host's
 * chain dot = dot + (dw * da) * isum over the blocks in order. */
static __device__ float hx_q6k_row(const uint8_t *row, const HxQ8K *a, int nb) {
    const int L = threadIdx.x & 31;
    float dot = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int b = b0 + (L >> 3), r = L & 7, h = r >> 2, l0 = 8 * (r & 3);
        int isum = 0;
        float c = 0.0f;
        if (b < nb) {
            const uint8_t *blk = row + (size_t)b * 210, *ql = blk + 64 * h;
            const uint8_t *qh = blk + 128 + 32 * h;
            const int8_t *sc = (const int8_t *)(blk + 192) + 8 * h;
            const int8_t *aq = a[b].qs + 128 * h;
            for (int l = l0; l < l0 + 8; l++) {
                const uint8_t A = ql[l], B = ql[l + 32], H = qh[l];
                const int is = l / 16;
                isum += sc[is] * (((A & 0xF) | ((H & 3) << 4)) - 32) * aq[l] +
                        sc[is + 2] * (((B & 0xF) | (((H >> 2) & 3) << 4)) - 32) * aq[l + 32] +
                        sc[is + 4] * (((A >> 4) | (((H >> 4) & 3) << 4)) - 32) * aq[l + 64] +
                        sc[is + 6] * (((B >> 4) | (((H >> 6) & 3) << 4)) - 32) * aq[l + 96];
            }
            c = __fmul_rn(hx_h2f(*(const uint16_t *)(blk + 208)), a[b].d);
        }
        isum += CU_SHFL_XOR(isum, 4);   /* exact: every lane of the 8 gets the sum */
        isum += CU_SHFL_XOR(isum, 2);
        isum += CU_SHFL_XOR(isum, 1);
        const int kn = min(4, nb - b0);
        for (int t = 0; t < kn; t++) {
            const int s = CU_SHFL(isum, 8 * t);
            const float ct = CU_SHFL(c, 8 * t);
            dot = __fadd_rn(dot, __fmul_rn(ct, (float)s));
        }
    }
    return dot;
}

/* glibc 2.42's expf on x86-64 (sysdeps/ieee754/flt-32/e_expf.c, its FMA
 * build): __exp2f_data with EXP2F_TABLE_BITS 5, the product InvLn2N * x
 * fused into both of its uses. Matches the host's expf on every float in
 * [-104, 89] on arnold, thor and floki; outside it, the host's own
 * overflow and underflow results. */
__constant__ uint64_t HX_EXP2F_T[32] = {
    0x3ff0000000000000ull, 0x3fefd9b0d3158574ull, 0x3fefb5586cf9890full, 0x3fef9301d0125b51ull,
    0x3fef72b83c7d517bull, 0x3fef54873168b9aaull, 0x3fef387a6e756238ull, 0x3fef1e9df51fdee1ull,
    0x3fef06fe0a31b715ull, 0x3feef1a7373aa9cbull, 0x3feedea64c123422ull, 0x3feece086061892dull,
    0x3feebfdad5362a27ull, 0x3feeb42b569d4f82ull, 0x3feeab07dd485429ull, 0x3feea47eb03a5585ull,
    0x3feea09e667f3bcdull, 0x3fee9f75e8ec5f74ull, 0x3feea11473eb0187ull, 0x3feea589994cce13ull,
    0x3feeace5422aa0dbull, 0x3feeb737b0cdc5e5ull, 0x3feec49182a3f090ull, 0x3feed503b23e255dull,
    0x3feee89f995ad3adull, 0x3feeff76f2fb5e47ull, 0x3fef199bdd85529cull, 0x3fef3720dcef9069ull,
    0x3fef5818dcfba487ull, 0x3fef7c97337b9b5full, 0x3fefa4afa2a490daull, 0x3fefd0765b6e4540ull,
};

static __device__ float hx_expf_glibc(float x) {
    const double InvLn2N = 0x1.71547652b82fep+0 * 32, SHIFT = 0x1.8p+52;
    const double C0 = 0x1.c6af84b912394p-5 / 32 / 32 / 32, C1 = 0x1.ebfce50fac4f3p-3 / 32 / 32;
    const double C2 = 0x1.62e42ff0c52d6p-1 / 32;
    const uint32_t ux = __float_as_uint(x), abstop = (ux >> 20) & 0x7ff;
    if (abstop >= (__float_as_uint(88.0f) >> 20)) {
        if (ux == __float_as_uint(-INFINITY)) return 0.0f;
        if (abstop >= (__float_as_uint(INFINITY) >> 20)) return __fadd_rn(x, x);
        if (x > 0x1.62e42ep6f) return INFINITY;
        if (x < -0x1.9fe368p6f) return 0.0f;
    }
    const double xd = (double)x;
    double kd = __fma_rn(InvLn2N, xd, SHIFT);
    const uint64_t ki = (uint64_t)__double_as_longlong(kd);
    kd = __dsub_rn(kd, SHIFT);
    const double r = __fma_rn(InvLn2N, xd, -kd);
    const uint64_t t = HX_EXP2F_T[ki % 32] + (ki << (52 - 5));
    const double s = __longlong_as_double((long long)t);
    const double z = __fma_rn(C0, r, C1);
    const double r2 = __dmul_rn(r, r);
    double y = __fma_rn(C2, r, 1.0);
    y = __fma_rn(z, r2, y);
    return (float)__dmul_rn(y, s);
}

/* silu_avx512's exp: clamped to [-87, 88], a degree-6 polynomial on the
 * reduced argument, the exponent added to the bits. */
static __device__ float hx_exp_poly16(float x) {
    x = fminf(fmaxf(x, -87.0f), 88.0f);
    const int n = __float2int_rn(__fmul_rn(x, 1.44269504088896f));
    const float nf = (float)n;
    float r = __fmaf_rn(-nf, 0.693359375f, x);
    r = __fmaf_rn(-nf, -2.12194440e-4f, r);
    float p = 1.0f / 720.0f;
    p = __fmaf_rn(p, r, 1.0f / 120.0f);
    p = __fmaf_rn(p, r, 1.0f / 24.0f);
    p = __fmaf_rn(p, r, 1.0f / 6.0f);
    p = __fmaf_rn(p, r, 0.5f);
    p = __fmaf_rn(p, r, 1.0f);
    p = __fmaf_rn(p, r, 1.0f);
    return __fmul_rn(p, __int_as_float((127 + n) << 23));
}

/* Gate and up of every entry: output row j of entry i on warp (blockIdx.x,
 * warp), entry blockIdx.y. Entry i reads activation row row[i] and expert
 * eid[i]'s slot. */
__global__ void hx_gateup_kernel(const uint8_t *w1, const uint8_t *w3, size_t stride,
                                 const HxQ8K *xa, const int *slot, const int *row, int dim,
                                 int eh, float *g, float *u) {
    __shared__ int sh_s[HX_WARPS][64], sh_m[HX_WARPS][32];
    __shared__ float sh_c[HX_WARPS][8], sh_cm[HX_WARPS][8];
    const int w = threadIdx.x >> 5, j = blockIdx.x * HX_WARPS + w, i = blockIdx.y;
    if (j >= eh) return;
    const int nb = dim / 256;
    const size_t rb = (size_t)nb * 144;
    const HxQ8K *a = xa + (size_t)row[i] * nb;
    const size_t base = (size_t)slot[i] * stride + (size_t)j * rb;
    const float vg = hx_q4k_row(w1 + base, a, nb, sh_s[w], sh_m[w], sh_c[w], sh_cm[w]);
    const float vu = hx_q4k_row(w3 + base, a, nb, sh_s[w], sh_m[w], sh_c[w], sh_cm[w]);
    if ((threadIdx.x & 31) == 0) {
        g[(size_t)i * eh + j] = vg;
        u[(size_t)i * eh + j] = vu;
    }
}

/* SiLU(g) * u and its Q8_K: one 256-element block a warp, 8 elements a lane. */
template <int POLY>
__global__ void hx_act_kernel(const float *g, const float *u, HxQ8K *hq, int nblk) {
    const int b = blockIdx.x * HX_WARPS + (threadIdx.x >> 5), L = threadIdx.x & 31;
    if (b >= nblk) return;
    const float *gb = g + (size_t)b * 256, *ub = u + (size_t)b * 256;
    float v[8], amax = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; k++) {
        const float x = gb[8 * L + k];
        float s;
        if (POLY) {
            const float e = hx_exp_poly16(__fsub_rn(0.0f, x));
            s = __fmul_rn(x, __fdiv_rn(1.0f, __fadd_rn(1.0f, e)));
        } else {
            s = __fdiv_rn(x, __fadd_rn(1.0f, hx_expf_glibc(-x)));
        }
        v[k] = __fmul_rn(s, ub[8 * L + k]);
        amax = fmaxf(amax, fabsf(v[k]));
    }
    for (int o = 16; o; o >>= 1) amax = fmaxf(amax, CU_SHFL_XOR(amax, o));
    HxQ8K *ob = hq + b;
    const float inv = amax == 0.0f ? 0.0f : __fdiv_rn(127.0f, amax);
    int s = 0;
    uint32_t pk[2] = { 0, 0 };
#pragma unroll
    for (int k = 0; k < 8; k++) {
        const float c = fminf(fmaxf(__fmul_rn(v[k], inv), -127.0f), 127.0f);
        const int qv = amax == 0.0f ? 0 : __float2int_rn(c);
        s += qv;
        pk[k >> 2] |= (uint32_t)(qv & 0xff) << (8 * (k & 3));
    }
    ((uint32_t *)(ob->qs + 8 * L))[0] = pk[0];
    ((uint32_t *)(ob->qs + 8 * L))[1] = pk[1];
    s += CU_SHFL_XOR(s, 1);   /* a block sum covers 16 elements: two lanes */
    if ((L & 1) == 0) ob->bsums[L >> 1] = (int16_t)s;
    if (L == 0) ob->d = amax == 0.0f ? 0.0f : __fdiv_rn(amax, 127.0f);
}

/* Down of every entry into y [entries][dim]. */
__global__ void hx_down_kernel(const uint8_t *w2, size_t stride, int q6, const HxQ8K *hq,
                               const int *slot, int dim, int eh, float *y) {
    __shared__ int sh_s[HX_WARPS][64], sh_m[HX_WARPS][32];
    __shared__ float sh_c[HX_WARPS][8], sh_cm[HX_WARPS][8];
    const int w = threadIdx.x >> 5, o = blockIdx.x * HX_WARPS + w, i = blockIdx.y;
    if (o >= dim) return;
    const int nb = eh / 256;
    const HxQ8K *a = hq + (size_t)i * nb;
    const uint8_t *r = w2 + (size_t)slot[i] * stride + (size_t)o * nb * (q6 ? 210 : 144);
    const float v = q6 ? hx_q6k_row(r, a, nb)
                       : hx_q4k_row(r, a, nb, sh_s[w], sh_m[w], sh_c[w], sh_cm[w]);
    if ((threadIdx.x & 31) == 0) y[(size_t)i * dim + o] = v;
}

extern "C" size_t cu_hx_q8k_bytes(void) { return sizeof(HxQ8K); }

/* ── The shared expert with the host's bits (row 5-305) ────────────────────
 * Q8_0 gate, up and down in the GEMV's device layout (codes [d][n], then
 * the f16 scales [d][n / 32]) on the host's Q8_0 activations
 * (TnQ8_0ActBlock, 40 bytes: d, s, 32 codes), as tn_dot_q8_0_q8_0: per
 * block the exact int32 dot, then acc = fma(dw * da, (float)isum, acc)
 * block by block in order. Between them SiLU as hx_act_kernel's and the
 * hidden row's Q8_0 as tn_quantize_q8_0_act: d = amax / 127, codes
 * rint(v * (127 / amax)) clamped to +-127. */
struct HxQ80 {
    float d, s;
    int8_t qs[32];
};

/* Output row j of a Q8_0 matrix of n columns and d rows (device layout) on
 * the Q8_0 row a, by one warp; the result in lane 0. Lane L takes block
 * b0 + L of each pass of 32 blocks and its exact int32 dot; every lane
 * then runs the host's fma chain over the pass's blocks in order. */
static __device__ float hx_q80_row(const uint8_t *w, int n, int d, int j, const HxQ80 *a) {
    const int L = threadIdx.x & 31, nb = n / 32;
    const uint32_t *codes = (const uint32_t *)(w + (size_t)j * n);
    const uint16_t *sc = (const uint16_t *)(w + (size_t)d * n) + (size_t)j * nb;
    float acc = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 32) {
        const int b = b0 + L;
        int isum = 0;
        float c = 0.0f;
        if (b < nb) {
            const uint32_t *wq = codes + 8 * b, *aq = (const uint32_t *)a[b].qs;
#pragma unroll
            for (int k = 0; k < 8; k++) isum = cu_dp4a((int)wq[k], (int)aq[k], isum);
            c = __fmul_rn(hx_h2f(sc[b]), a[b].d);
        }
        const int kn = min(32, nb - b0);
        for (int t = 0; t < kn; t++)
            acc = __fmaf_rn(CU_SHFL(c, t), (float)CU_SHFL(isum, t), acc);
    }
    return acc;
}

/* Gate and up rows of the shared expert, warp a row: activation row
 * blockIdx.y, hidden column blockIdx.x * HX_WARPS + warp. */
__global__ void hx_sh_gateup_kernel(const uint8_t *w1, const uint8_t *w3, const HxQ80 *xa,
                                    int dim, int sh, float *g, float *u) {
    const int j = blockIdx.x * HX_WARPS + (threadIdx.x >> 5), i = blockIdx.y;
    if (j >= sh) return;
    const HxQ80 *a = xa + (size_t)i * (dim / 32);
    const float vg = hx_q80_row(w1, dim, sh, j, a);
    const float vu = hx_q80_row(w3, dim, sh, j, a);
    if ((threadIdx.x & 31) == 0) {
        g[(size_t)i * sh + j] = vg;
        u[(size_t)i * sh + j] = vu;
    }
}

/* SiLU(g) * u of one 32-element block, an element a lane, into hq. */
template <int POLY>
static __device__ void hx_sh_act_block(const float *g, const float *u, HxQ80 *hq) {
    const int L = threadIdx.x & 31;
    const float x = g[L];
    float s;
    if (POLY) {
        const float e = hx_exp_poly16(__fsub_rn(0.0f, x));
        s = __fmul_rn(x, __fdiv_rn(1.0f, __fadd_rn(1.0f, e)));
    } else {
        s = __fdiv_rn(x, __fadd_rn(1.0f, hx_expf_glibc(-x)));
    }
    const float v = __fmul_rn(s, u[L]);
    float amax = fabsf(v);
    for (int o = 16; o; o >>= 1) amax = fmaxf(amax, CU_SHFL_XOR(amax, o));
    const float d = __fdiv_rn(amax, 127.0f);
    const float id = amax > 0.0f ? __fdiv_rn(127.0f, amax) : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(__fmul_rn(v, id))));
    int sum = q;
    for (int o = 16; o; o >>= 1) sum += CU_SHFL_XOR(sum, o);
    hq->qs[L] = (int8_t)q;
    if (L == 0) {
        hq->d = d;
        hq->s = __fmul_rn(d, (float)sum);
    }
}

/* Down rows of the shared expert into y [rows][dim]: each block first
 * forms row blockIdx.y's hidden Q8_0 in shared memory (hx_sh_act_block, a
 * warp per 32-element block), then a warp per output. sh is at most
 * HX_SH_MAX. */
#define HX_SH_MAX 4096
template <int POLY>
__global__ void hx_sh_down_kernel(const uint8_t *w2, const float *g, const float *u, int dim,
                                  int sh, float *y) {
    __shared__ HxQ80 hq[HX_SH_MAX / 32];
    const int w = threadIdx.x >> 5, i = blockIdx.y, nb = sh / 32;
    for (int b = w; b < nb; b += HX_WARPS)
        hx_sh_act_block<POLY>(g + (size_t)i * sh + 32 * b, u + (size_t)i * sh + 32 * b, &hq[b]);
    __syncthreads();
    const int o = blockIdx.x * HX_WARPS + w;
    if (o >= dim) return;
    const float v = hx_q80_row(w2, sh, dim, o, hq);
    if ((threadIdx.x & 31) == 0) y[(size_t)i * dim + o] = v;
}

extern "C" size_t cu_hx_q80_bytes(void) { return sizeof(HxQ80); }

extern "C" int cu_hx_shared(void *st, const void *w1, const void *w3, const void *w2,
                            const void *x0, int rows, int dim, int sh, float *g, float *u,
                            float *y, int poly) {
    if (rows <= 0) return 0;
    if (dim % 32 || sh % 32 || sh > HX_SH_MAX) return -1;
    const unsigned T = 32 * HX_WARPS;
    hx_sh_gateup_kernel<<<dim3((unsigned)((sh + HX_WARPS - 1) / HX_WARPS), (unsigned)rows), T, 0,
                          ST(st)>>>((const uint8_t *)w1, (const uint8_t *)w3, (const HxQ80 *)x0,
                                    dim, sh, g, u);
    const dim3 gd((unsigned)((dim + HX_WARPS - 1) / HX_WARPS), (unsigned)rows);
    if (poly) hx_sh_down_kernel<1><<<gd, T, 0, ST(st)>>>((const uint8_t *)w2, g, u, dim, sh, y);
    else      hx_sh_down_kernel<0><<<gd, T, 0, ST(st)>>>((const uint8_t *)w2, g, u, dim, sh, y);
    return LAUNCHED();
}

/* Q6_K's 210-byte GGUF blocks into plain_host's layout: every block's 192
 * bytes of ql and qh, then a 20-byte tail each, its 16 scales and d as f32
 * (exact). A thread an output byte of the first part, so a warp reads and
 * writes consecutive bytes; the tails' bytes the same way. */
__global__ void q6k_plain_kernel(const uint8_t *src, uint8_t *dst, int nb) {
    const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t body = (size_t)nb * 192, tails = (size_t)nb * 20;
    if (t < body) {
        dst[t] = src[t / 192 * 210 + t % 192];
    } else if (t < body + tails) {
        const size_t u = t - body, i = u / 20, j = u % 20;
        const uint8_t *b = src + i * 210;
        if (j < 16) {
            dst[t] = b[192 + j];
        } else {
            const float d = hx_h2f((uint16_t)(b[208] | (b[209] << 8)));
            uint32_t v;
            memcpy(&v, &d, 4);
            dst[t] = (uint8_t)(v >> (8 * (j - 16)));
        }
    }
}

extern "C" int cu_q6k_plain(void *st, const void *src, void *dst, int nb) {
    if (nb <= 0) return 0;
    const size_t n = (size_t)nb * 212;
    q6k_plain_kernel<<<(unsigned)((n + 255) / 256), 256, 0, ST(st)>>>((const uint8_t *)src,
                                                                        (uint8_t *)dst, nb);
    return LAUNCHED();
}

extern "C" int cu_hx_experts(void *st, const void *w1, const void *w3, size_t s13, const void *w2,
                             size_t s2, int q6, const void *xq, const int *slot, const int *row,
                             int entries, int dim, int eh, float *g, float *u, void *hq, float *y,
                             int poly) {
    if (entries <= 0) return 0;
    if (dim % 256 || eh % 256) return -1;
    const unsigned T = 32 * HX_WARPS;
    hx_gateup_kernel<<<dim3((unsigned)((eh + HX_WARPS - 1) / HX_WARPS), (unsigned)entries), T, 0,
                       ST(st)>>>((const uint8_t *)w1, (const uint8_t *)w3, s13,
                                 (const HxQ8K *)xq, slot, row, dim, eh, g, u);
    const int nblk = entries * (eh / 256);
    const unsigned gb = (unsigned)((nblk + HX_WARPS - 1) / HX_WARPS);
    if (poly) hx_act_kernel<1><<<gb, T, 0, ST(st)>>>(g, u, (HxQ8K *)hq, nblk);
    else      hx_act_kernel<0><<<gb, T, 0, ST(st)>>>(g, u, (HxQ8K *)hq, nblk);
    hx_down_kernel<<<dim3((unsigned)((dim + HX_WARPS - 1) / HX_WARPS), (unsigned)entries), T, 0,
                     ST(st)>>>((const uint8_t *)w2, s2, q6, (const HxQ8K *)hq, slot, dim, eh, y);
    return LAUNCHED();
}
