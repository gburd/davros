/*
 * cuda/cu_kernels.cu: see cuda/cu_kernels.h.
 *
 * Compiled without fast math: RoPE's sin and cos and the softmax's exp
 * keep the libm accuracy the CPU reference has.
 */
#include "cuda/cu_kernels.h"
#include "cuda/cu_compat.h"

#include <atomic>
#include <mutex>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* No kernel needs Volta itself (dp4a needs 6.1); 7.0 is the oldest
 * generation davros supports, as README says and cu_dev_open refuses
 * below. nvcc -arch=all-major includes sm_50, which has no dp4a and would
 * fail with dozens of errors instead of this. */
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
#error "davros-cuda needs compute capability 7.0 or newer: build with CUDA_ARCH=sm_70 or later"
#endif

#define ST(s) ((cudaStream_t)(s))
#define LAUNCHED() (cudaPeekAtLastError() == cudaSuccess ? 0 : -1)

static __device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += CU_SHFL_XOR(v, o);
    return v;
}

static __device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, CU_SHFL_XOR(v, o));
    return v;
}

/* The sum of v over a block of blockDim.x threads (a multiple of 32, at
 * most 1024), returned to every thread. */
static __device__ float block_sum(float v) {
    __shared__ float s[32];
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();   /* s[] may still be read by a previous call */
    if (lane == 0) s[w] = v;
    __syncthreads();
    float t = lane < nw ? s[lane] : 0.0f;
    return warp_sum(t);
}

/* The max of v over a block, as block_sum. */
static __device__ float block_max(float v) {
    __shared__ float s[32];
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_max(v);
    __syncthreads();
    if (lane == 0) s[w] = v;
    __syncthreads();
    float t = lane < nw ? s[lane] : -3.402823e38f;
    return warp_max(t);
}

/* Four bytes as floats: unsigned, and signed. */
static __device__ __forceinline__ float4 u8x4(uint32_t u) {
    return make_float4((float)(u & 0xffu), (float)((u >> 8) & 0xffu), (float)((u >> 16) & 0xffu),
                       (float)(u >> 24));
}

static __device__ __forceinline__ float4 i8x4(uint32_t u) {
    return make_float4((float)(int8_t)(u & 0xffu), (float)(int8_t)((u >> 8) & 0xffu),
                       (float)(int8_t)((u >> 16) & 0xffu), (float)(int8_t)(u >> 24));
}

static __device__ __forceinline__ float4 scale4(float s, float4 v, float m) {
    return make_float4(s * v.x - m, s * v.y - m, s * v.z - m, s * v.w - m);
}

static __device__ __forceinline__ float4 h2x2(uint32_t a, uint32_t b) {
    float2 x = __half22float2(*(const __half2 *)&a), y = __half22float2(*(const __half2 *)&b);
    return make_float4(x.x, x.y, y.x, y.y);
}

/* Byte i (0..11) of a Q4_K block's scales, held in words 1..3 of its header. */
static __device__ __forceinline__ uint32_t q4k_byte(uint4 h, uint32_t i) {
    uint32_t w = i < 4u ? h.y : i < 8u ? h.z : h.w;
    return (w >> (8u * (i & 3u))) & 0xffu;
}

/* Q4_0's 32 nibbles of a block (16 bytes: element i low nibble of byte i,
 * element i + 16 its high nibble, GGUF's order) as the 32 int8 codes
 * nibble - 8 a Q8_0 block holds: Q4_0 converts to Q8_0 exactly, so the
 * kernel's sums are the converted weights'. */
static __device__ __forceinline__ void q4_0_codes(uint4 q, int4 *lo, int4 *hi) {
    const uint32_t m = 0x0f0f0f0fu;
    /* Per byte, 0x78 + nibble (no carry: at most 0x87), xor 0x80: nibble - 8
     * as int8 (0xf8 .. 0x07). */
#define C4(x) (int)((((x) & m) + 0x78787878u) ^ 0x80808080u)
    lo->x = C4(q.x); lo->y = C4(q.y); lo->z = C4(q.z); lo->w = C4(q.w);
    hi->x = C4(q.x >> 4); hi->y = C4(q.y >> 4); hi->z = C4(q.z >> 4); hi->w = C4(q.w >> 4);
#undef C4
}

/* Q5_0's 32 codes (the nibbles q as Q4_0's, the fifth bits qh: bit i of
 * element i) as the int8 codes - 16 a Q8_0 conversion holds. Four
 * elements a byte lane: the bits of qh that land on byte k of word w are
 * qh >> (4w + k), spread to bit 4 of each byte. */
static __device__ __forceinline__ uint32_t q5_hi4(uint32_t qh4) {
    /* Bits 0..3 of qh4 to bit 4 of bytes 0..3. */
    return ((qh4 & 1u) << 4) | ((qh4 & 2u) << 11) | ((qh4 & 4u) << 18) | ((qh4 & 8u) << 25);
}

static __device__ __forceinline__ void q5_0_codes(uint4 q, uint32_t qh, int4 *lo, int4 *hi) {
    const uint32_t m = 0x0f0f0f0fu;
    /* Per byte, 0x70 + code (code <= 31: no carry), xor 0x80: code - 16. */
#define C5(x, h) (int)(((((x) & m) | q5_hi4(h)) + 0x70707070u) ^ 0x80808080u)
    lo->x = C5(q.x, qh); lo->y = C5(q.y, qh >> 4);
    lo->z = C5(q.z, qh >> 8); lo->w = C5(q.w, qh >> 12);
    hi->x = C5(q.x >> 4, qh >> 16); hi->y = C5(q.y >> 4, qh >> 20);
    hi->z = C5(q.z >> 4, qh >> 24); hi->w = C5(q.w >> 4, qh >> 28);
#undef C5
}

/* Four Q5_1 weights from q5_0_codes' bytes (codes c - 16): c * s + m, as
 * gguf_dequant_q5_1. */
static __device__ __forceinline__ float4 q5_1_w4(int h, float s, float m) {
    const float4 v = i8x4((uint32_t)h);
    return make_float4((v.x + 16.0f) * s + m, (v.y + 16.0f) * s + m, (v.z + 16.0f) * s + m,
                       (v.w + 16.0f) * s + m);
}

/* Bytes 0..3 of q, each an E2M1 code in its low nibble, as floats
 * (tn_kvalues_fp4: magnitudes 0, 1, 2, 3, 4, 6, 8, 12 from FP4_MAG's
 * nibbles, bit 3 the sign), as moe_w.glsl's fp4(). */
#define FP4_MAG 0xC8643210u
static __device__ __forceinline__ float fp4(uint32_t code) {
    const int m = (int)((FP4_MAG >> ((code & 7u) * 4u)) & 15u);
    return (float)((code & 8u) ? -m : m);
}

static __device__ __forceinline__ float4 fp4x4(uint32_t q) {
    return make_float4(fp4(q & 15u), fp4((q >> 8) & 15u), fp4((q >> 16) & 15u), fp4(q >> 24));
}

/* An E8M0 exponent as mxfp4_dot.c's tn_e8m0_half_to_f32: 2^(e - 128). */
static __device__ __forceinline__ float e8m0_half(uint32_t e) {
    return __uint_as_float(e < 2u ? 0x00200000u << e : (e - 1u) << 23);
}

/* Elements 16c .. 16c + 15 of weight row j, dequantized into o[4]. The
 * layouts are the header's. */
static __device__ __forceinline__ void load16(const uint8_t *w, int wt, int n, int d, int j, int c,
                                              float4 o[4]) {
    if (wt == CU_WT_F32) {
        const float4 *p = (const float4 *)(w + ((size_t)j * n + (size_t)c * 16) * 4);
        o[0] = __ldg(p); o[1] = __ldg(p + 1); o[2] = __ldg(p + 2); o[3] = __ldg(p + 3);
    } else if (wt == CU_WT_F16) {
        const uint4 *p = (const uint4 *)(w + ((size_t)j * n + (size_t)c * 16) * 2);
        uint4 a = __ldg(p), b = __ldg(p + 1);
        o[0] = h2x2(a.x, a.y); o[1] = h2x2(a.z, a.w); o[2] = h2x2(b.x, b.y); o[3] = h2x2(b.z, b.w);
    } else if (wt == CU_WT_Q8_0) {
        uint4 q = __ldg((const uint4 *)(w + (size_t)j * n + (size_t)c * 16));
        const __half *sc = (const __half *)(w + (size_t)d * n);
        float s = __half2float(sc[(size_t)j * (n / 32) + (c >> 1)]);
        o[0] = scale4(s, i8x4(q.x), 0.0f); o[1] = scale4(s, i8x4(q.y), 0.0f);
        o[2] = scale4(s, i8x4(q.z), 0.0f); o[3] = scale4(s, i8x4(q.w), 0.0f);
    } else if (wt == CU_WT_Q4_0 || wt == CU_WT_Q5_0 || wt == CU_WT_Q5_1) {
        /* Chunk c is half h = c & 1 of block c / 2: elements 16h .. 16h + 15,
         * the low (h 0) or high (h 1) nibbles of its 16 bytes, minus 8
         * (Q5_0: with the fifth bits, minus 16; Q5_1: with the fifth bits,
         * times the scale plus the block's min, gguf_dequant_q5_1's). */
        const size_t nb = (size_t)n / 32, b = (size_t)j * nb + (c >> 1);
        uint4 q = __ldg((const uint4 *)(w + (size_t)j * (n / 2) + (size_t)(c >> 1) * 16));
        const int q5 = wt != CU_WT_Q4_0;
        const __half *sc = (const __half *)(w + (size_t)d * n / 2 + (q5 ? (size_t)d * n / 8 : 0));
        const uint32_t qh = q5 ? __ldg((const uint32_t *)(w + (size_t)d * n / 2) + b) : 0u;
        int4 lo, hi;   /* the codes a Q8_0 conversion holds, as Q8_0's */
        if (wt == CU_WT_Q5_1) {
            /* Q5_0's codes c - 16 back to c, then c * s + m. */
            const float s = __half2float(sc[2 * b]), m = __half2float(sc[2 * b + 1]);
            q5_0_codes(q, qh, &lo, &hi);
            const int4 h = (c & 1) ? hi : lo;
            o[0] = q5_1_w4(h.x, s, m); o[1] = q5_1_w4(h.y, s, m);
            o[2] = q5_1_w4(h.z, s, m); o[3] = q5_1_w4(h.w, s, m);
            return;
        }
        float s = __half2float(sc[b]);
        if (q5) q5_0_codes(q, qh, &lo, &hi);
        else q4_0_codes(q, &lo, &hi);
        int4 h = (c & 1) ? hi : lo;
        o[0] = scale4(s, i8x4((uint32_t)h.x), 0.0f); o[1] = scale4(s, i8x4((uint32_t)h.y), 0.0f);
        o[2] = scale4(s, i8x4((uint32_t)h.z), 0.0f); o[3] = scale4(s, i8x4((uint32_t)h.w), 0.0f);
    } else if (wt == CU_WT_MXFP4) {
        /* Chunk c is the low (c even) or high nibbles of block c / 2's 16
         * code bytes: elements 0 .. 15 or 16 .. 31 of the block. */
        const size_t b = (size_t)j * (n / 32) + (c >> 1);
        uint4 q = __ldg((const uint4 *)(w + b * 16));
        const float s = e8m0_half(w[(size_t)d * n / 2 + b]);
        const uint32_t sh = (c & 1) ? 4u : 0u, m = 0x0f0f0f0fu;
        o[0] = scale4(s, fp4x4((q.x >> sh) & m), 0.0f);
        o[1] = scale4(s, fp4x4((q.y >> sh) & m), 0.0f);
        o[2] = scale4(s, fp4x4((q.z >> sh) & m), 0.0f);
        o[3] = scale4(s, fp4x4((q.w >> sh) & m), 0.0f);
    } else if (wt == CU_WT_Q4K || wt == CU_WT_Q5K) {
        /* Q5_K: Q4_K's header and nibbles (after 32 bytes of fifth bits:
         * element 64 q + 32 hi + l's at bit 2 q + hi of qh[l]). */
        const uint32_t q5 = wt == CU_WT_Q5K;
        uint32_t e = (uint32_t)c * 16u, nb = (uint32_t)n / 256u, b = e / 256u, r = e % 256u;
        const uint8_t *a = w + ((size_t)j * nb + b) * (q5 ? 176u : 144u);
        uint4 h = __ldg((const uint4 *)a);
        float2 dm = __half22float2(*(const __half2 *)&h.x);
        uint32_t q = r / 64u, hi = (r / 32u) & 1u, l0 = r % 32u, sb = 2u * q + hi, sc, mn;
        if (sb < 4u) {
            sc = q4k_byte(h, sb) & 63u;
            mn = q4k_byte(h, sb + 4u) & 63u;
        } else {
            sc = (q4k_byte(h, sb + 4u) & 15u) | ((q4k_byte(h, sb - 4u) >> 6) << 4);
            mn = (q4k_byte(h, sb + 4u) >> 4) | ((q4k_byte(h, sb) >> 6) << 4);
        }
        float s = dm.x * (float)sc, m = dm.y * (float)mn;
        uint4 qs = __ldg((const uint4 *)(a + (q5 ? 48u : 16u) + 32u * q + l0));
        uint32_t sh = 4u * hi;
        uint4 fb = make_uint4(0u, 0u, 0u, 0u);   /* the fifth bits, at bit 4 of each byte */
        if (q5) {
            const uint4 qh = __ldg((const uint4 *)(a + 16u + l0));
            const uint32_t hs = 2u * q + hi, m1 = 0x01010101u;
            fb = make_uint4(((qh.x >> hs) & m1) << 4, ((qh.y >> hs) & m1) << 4,
                            ((qh.z >> hs) & m1) << 4, ((qh.w >> hs) & m1) << 4);
        }
        o[0] = scale4(s, u8x4(((qs.x >> sh) & 0x0f0f0f0fu) | fb.x), m);
        o[1] = scale4(s, u8x4(((qs.y >> sh) & 0x0f0f0f0fu) | fb.y), m);
        o[2] = scale4(s, u8x4(((qs.z >> sh) & 0x0f0f0f0fu) | fb.z), m);
        o[3] = scale4(s, u8x4(((qs.w >> sh) & 0x0f0f0f0fu) | fb.w), m);
    } else {
        uint32_t e = (uint32_t)c * 16u, nb = (uint32_t)n / 256u, b = e / 256u, r = e % 256u;
        size_t blk = (size_t)j * nb + b;
        const uint8_t *a = w + blk * 192u;
        const uint8_t *sb = w + (size_t)d * nb * 192u + blk * 20u;
        uint32_t nn = r / 128u, k = (r / 32u) & 3u, l0 = r % 32u;
        uint4 ql = __ldg((const uint4 *)(a + 64u * nn + 32u * (k & 1u) + l0));
        uint4 qh = __ldg((const uint4 *)(a + 128u + 32u * nn + l0));
        uint32_t shl = 4u * (k >> 1), shh = 2u * k;
        float s = __ldg((const float *)(sb + 16)) * (float)(int8_t)sb[8u * nn + l0 / 16u + 2u * k];
#define Q6(x, y) scale4(s, u8x4((((x) >> shl) & 0x0f0f0f0fu) | ((((y) >> shh) & 0x03030303u) << 4)), 32.0f * s)
        o[0] = Q6(ql.x, qh.x); o[1] = Q6(ql.y, qh.y); o[2] = Q6(ql.z, qh.z); o[3] = Q6(ql.w, qh.w);
#undef Q6
    }
}

static __device__ __forceinline__ float dot16(const float4 w[4], float4 a, float4 b, float4 c,
                                              float4 e) {
    return w[0].x * a.x + w[0].y * a.y + w[0].z * a.z + w[0].w * a.w +
           w[1].x * b.x + w[1].y * b.y + w[1].z * b.z + w[1].w * b.w +
           w[2].x * c.x + w[2].y * c.y + w[2].z * c.z + w[2].w * c.w +
           w[3].x * e.x + w[3].y * e.y + w[3].z * e.z + w[3].w * e.w;
}

/* GEMV: a warp owns WR adjacent weight rows, its lanes over 16-element
 * chunks, R input rows per pass. The weights are read once for all R input
 * rows, and each input row's chunk once for all WR weight rows, from a
 * tile of 32 chunks a row that the block stages in shared memory for its
 * warps. Re-reading the f32 activations from global memory for every
 * weight row left a step of 2 to 7 rows bound by those reads (T4,
 * SmolLM2-1.7B F16: 34 ms at 4 rows against 21 at 8 on cuBLAS). Each
 * output is the lane's chunks summed in chunk order, then warp_sum, so
 * neither WR nor R changes a bit of any output. */
#ifndef GEMV_WARPS
#define GEMV_WARPS 8   /* warps per block: they share the staged activations (T4 sweep) */
#endif
#define GEMV_KT 32   /* chunks of a staged tile: one per lane */
template <int R, int WR>
__global__ void __launch_bounds__(GEMV_WARPS * 32)
gemv_kernel(const uint8_t *__restrict__ w, int wt, const float *__restrict__ x, float *__restrict__ out,
            int n, int d, int rows, int acc) {
    __shared__ float4 xs[R][4][GEMV_KT];   /* [row][quarter][chunk]: lane-consecutive reads */
    /* Block row y takes input rows [y R, y R + R) (cu_gemv_wide: R = 1). */
    x += (size_t)blockIdx.y * R * n;
    out += (size_t)blockIdx.y * R * d;
    rows = min(R, rows - (int)blockIdx.y * R);
    int lane = threadIdx.x & 31;
    int j0 = (blockIdx.x * GEMV_WARPS + (threadIdx.x >> 5)) * WR;
    int nc = n / 16;
    float s[WR][R];
#pragma unroll
    for (int k = 0; k < WR; k++)
#pragma unroll
        for (int r = 0; r < R; r++) s[k][r] = 0.0f;
    for (int c0 = 0; c0 < nc; c0 += GEMV_KT) {
        int kn = min(GEMV_KT, nc - c0);
        /* This lane's weights first: their loads are in flight while the
         * block stages the activations. */
        int c = c0 + (lane < kn ? lane : 0);
        float4 wv[WR][4];
#pragma unroll
        for (int k = 0; k < WR; k++) load16(w, wt, n, d, j0 + k < d ? j0 + k : d - 1, c, wv[k]);
        __syncthreads();   /* the previous tile's reads are done */
        for (int e = threadIdx.x; e < R * GEMV_KT * 4; e += blockDim.x) {
            int r = e / (GEMV_KT * 4), cc = (e / 4) % GEMV_KT, q = e % 4;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (r < rows && cc < kn)
                v = *(const float4 *)(x + (size_t)r * n + (size_t)(c0 + cc) * 16 + q * 4);
            xs[r][q][cc] = v;
        }
        __syncthreads();
        if (lane >= kn) continue;
#pragma unroll
        for (int r = 0; r < R; r++) {
            if (r >= rows) continue;
            float4 a = xs[r][0][lane], b = xs[r][1][lane], e = xs[r][2][lane], f = xs[r][3][lane];
#pragma unroll
            for (int k = 0; k < WR; k++) s[k][r] += dot16(wv[k], a, b, e, f);
        }
    }
    if (j0 >= d) return;
    /* Every lane ends with every sum; lane i % 32 writes output i. */
#pragma unroll
    for (int k = 0; k < WR; k++)
#pragma unroll
        for (int r = 0; r < R; r++) {
            float v = warp_sum(s[k][r]);
            if (((k * R + r) & 31) == lane && r < rows && j0 + k < d) {
                float *o = out + (size_t)r * d + j0 + k;
                *o = acc ? *o + v : v;
            }
        }
}

/* gemv_kernel for F16 weights at R = 8 (steps of 5 to 8 rows),
 * pipelined. Its registers leave it one block an SM (T4), so a load that
 * waits behind a tile's barriers idles the SM: each tile issues the next
 * tile's weights (raw halves) and activations before its own FMAs. An
 * output's sum is gemv_kernel's, element for element and in its order
 * (the lane's chunks in chunk order, dot16, then warp_sum), so it has the
 * bits of a 1-row step's output. T4, SmolLM2-1.7B F16 decode, 5 to 8 rows
 * 18.4 / 19.3 / 20.7 / 22.0 ms against gemv_kernel's 26.8 / 28.3 / 30.3 /
 * 31.8; at R = 16 it lost to cuBLAS (40.6 ms against 27.9 at 16 rows),
 * as did 4 warps a block and a 128-register cap (spills). */
template <int R, int WR>
__global__ void __launch_bounds__(GEMV_WARPS * 32)
gemv_f16_kernel(const uint8_t *__restrict__ w, const float *__restrict__ x, float *__restrict__ out,
                int n, int d, int rows, int acc) {
    constexpr int NT = GEMV_WARPS * 32, NE = (R * GEMV_KT * 4 + NT - 1) / NT;
    __shared__ float4 xs[R][4][GEMV_KT];
    int lane = threadIdx.x & 31;
    int j0 = (blockIdx.x * GEMV_WARPS + (threadIdx.x >> 5)) * WR;
    int nc = n / 16;
    float s[WR][R];
#pragma unroll
    for (int k = 0; k < WR; k++)
#pragma unroll
        for (int r = 0; r < R; r++) s[k][r] = 0.0f;
    uint4 wn[WR][2];
    float4 xn[NE];
    /* Tile c0's loads into wn and xn, as gemv_kernel reads them. */
    auto fetch = [&](int c0) {
        int kn = min(GEMV_KT, nc - c0), c = c0 + (lane < kn ? lane : 0);
#pragma unroll
        for (int k = 0; k < WR; k++) {
            int j = j0 + k < d ? j0 + k : d - 1;
            const uint4 *p = (const uint4 *)(w + ((size_t)j * n + (size_t)c * 16) * 2);
            wn[k][0] = __ldg(p);
            wn[k][1] = __ldg(p + 1);
        }
#pragma unroll
        for (int i = 0; i < NE; i++) {
            int e = threadIdx.x + i * NT;
            int r = e / (GEMV_KT * 4), cc = (e / 4) % GEMV_KT, q = e % 4;
            xn[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (e < R * GEMV_KT * 4 && r < rows && cc < kn)
                xn[i] = *(const float4 *)(x + (size_t)r * n + (size_t)(c0 + cc) * 16 + q * 4);
        }
    };
    fetch(0);
    for (int c0 = 0; c0 < nc; c0 += GEMV_KT) {
        int kn = min(GEMV_KT, nc - c0);
        __syncthreads();   /* the previous tile's reads are done */
#pragma unroll
        for (int i = 0; i < NE; i++) {
            int e = threadIdx.x + i * NT;
            if (e < R * GEMV_KT * 4) xs[e / (GEMV_KT * 4)][e % 4][(e / 4) % GEMV_KT] = xn[i];
        }
        __syncthreads();
        float4 wv[WR][4];
#pragma unroll
        for (int k = 0; k < WR; k++) {
            wv[k][0] = h2x2(wn[k][0].x, wn[k][0].y); wv[k][1] = h2x2(wn[k][0].z, wn[k][0].w);
            wv[k][2] = h2x2(wn[k][1].x, wn[k][1].y); wv[k][3] = h2x2(wn[k][1].z, wn[k][1].w);
        }
        if (c0 + GEMV_KT < nc) fetch(c0 + GEMV_KT);
        if (lane >= kn) continue;
#pragma unroll
        for (int r = 0; r < R; r++) {
            if (r >= rows) continue;
            float4 a = xs[r][0][lane], b = xs[r][1][lane], e = xs[r][2][lane], f = xs[r][3][lane];
#pragma unroll
            for (int k = 0; k < WR; k++) s[k][r] += dot16(wv[k], a, b, e, f);
        }
    }
    if (j0 >= d) return;
#pragma unroll
    for (int k = 0; k < WR; k++)
#pragma unroll
        for (int r = 0; r < R; r++) {
            float v = warp_sum(s[k][r]);
            if (((k * R + r) & 31) == lane && r < rows && j0 + k < d) {
                float *o = out + (size_t)r * d + j0 + k;
                *o = acc ? *o + v : v;
            }
        }
}

/* Weight rows per warp by input rows (R = 1, 2, 4, 8, 16), for the GEMV
 * above (g_gemv_wr) and the Q8_0 one below (g_q8_wr). */
static void wr_read(const char *name, int tab[5]) {
    const char *e = getenv(name);
    for (int i = 0; e && *e && i < 5; i++) {
        int v = atoi(e);
        if (v == 1 || v == 2 || v == 4) tab[i] = v;
        e = strchr(e, ',');
        e = e ? e + 1 : "";
    }
}

/* DAVROS_CU_GEMV_WR="a,b,c,d,e" overrides (each 1, 2 or 4: tuning). */
static int g_gemv_wr[5] = { 1, 2, 2, 4, 4 };   /* T4 sweep, SmolLM2-1.7B F16, Q4_K_M, 2026-12-03 */

template <int R>
static void gemv_launch(int wr, cudaStream_t st, const uint8_t *w, int wt, const float *x,
                        float *out, int n, int d, int rows, int acc) {
    dim3 b(GEMV_WARPS * 32);
    unsigned g = (unsigned)((d + GEMV_WARPS * wr - 1) / (GEMV_WARPS * wr));
    if constexpr (R == 8) {
        if (wt == CU_WT_F16) {
            if (wr == 1) gemv_f16_kernel<R, 1><<<g, b, 0, st>>>(w, x, out, n, d, rows, acc);
            else if (wr == 2) gemv_f16_kernel<R, 2><<<g, b, 0, st>>>(w, x, out, n, d, rows, acc);
            else gemv_f16_kernel<R, 4><<<g, b, 0, st>>>(w, x, out, n, d, rows, acc);
            return;
        }
    }
    if (wr == 1) gemv_kernel<R, 1><<<g, b, 0, st>>>(w, wt, x, out, n, d, rows, acc);
    else if (wr == 2) gemv_kernel<R, 2><<<g, b, 0, st>>>(w, wt, x, out, n, d, rows, acc);
    else gemv_kernel<R, 4><<<g, b, 0, st>>>(w, wt, x, out, n, d, rows, acc);
}

static void gemv_once(void) { wr_read("DAVROS_CU_GEMV_WR", g_gemv_wr); }

extern "C" int cu_gemv(void *st, const void *w, int wt, const float *x, float *out, int n, int d, int rows,
                       int acc) {
    static std::once_flag once;   /* two devices' threads may get here at once */
    std::call_once(once, gemv_once);
    for (int r0 = 0; r0 < rows; r0 += CU_GEMV_MAX_ROWS) {
        int nr = rows - r0 < CU_GEMV_MAX_ROWS ? rows - r0 : CU_GEMV_MAX_ROWS;
        const float *xr = x + (size_t)r0 * n;
        float *o = out + (size_t)r0 * d;
        const uint8_t *wb = (const uint8_t *)w;
        cudaStream_t s = ST(st);
        if (nr == 1) gemv_launch<1>(g_gemv_wr[0], s, wb, wt, xr, o, n, d, nr, acc);
        else if (nr == 2) gemv_launch<2>(g_gemv_wr[1], s, wb, wt, xr, o, n, d, nr, acc);
        else if (nr <= 4) gemv_launch<4>(g_gemv_wr[2], s, wb, wt, xr, o, n, d, nr, acc);
        else if (nr <= 8) gemv_launch<8>(g_gemv_wr[3], s, wb, wt, xr, o, n, d, nr, acc);
        else gemv_launch<16>(g_gemv_wr[4], s, wb, wt, xr, o, n, d, nr, acc);
    }
    return LAUNCHED();
}

/* cu_gemv for many rows of a weight with few output rows (the MoE
 * router: ne x dim, whose launch fills a few SMs) in one launch: a block
 * row per input row (R = 1), where cu_gemv runs its 16-row passes one
 * after another (a 512-row prompt's router 32 launches a layer). An
 * output's sum does not depend on R or WR (gemv_kernel), so each row has
 * the bits cu_gemv gives it, at any row count. */
extern "C" int cu_gemv_wide(void *st, const void *w, int wt, const float *x, float *out, int n,
                            int d, int rows, int acc) {
    if (rows <= 0) return 0;
    dim3 b(GEMV_WARPS * 32), g((unsigned)((d + GEMV_WARPS - 1) / GEMV_WARPS), (unsigned)rows);
    gemv_kernel<1, 1><<<g, b, 0, ST(st)>>>((const uint8_t *)w, wt, x, out, n, d, rows, acc);
    return LAUNCHED();
}

/* Activations to 8 bits per 32-element block, as the CPU's
 * tn_quantize_q8_0_act (d = amax / 127, round to nearest even): xq is
 * [rows][n] int8, then [rows][n / 32] float scales, then [rows][n / 32]
 * int16 sums of the blocks' codes (the K-quants' min term). Four lanes a
 * block, 8 elements each, so a warp's loads are contiguous. */
__global__ void quant_q8_kernel(const float *x, int8_t *xq, int n, int rows) {
    const int blocks = rows * (n / 32), t = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = min(t >> 2, blocks - 1), part = t & 3;
    const float4 *v = (const float4 *)(x + (size_t)b * 32 + part * 8);
    const float4 f0 = v[0], f1 = v[1];
    const float e[8] = { f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w };
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; i++) amax = fmaxf(amax, fabsf(e[i]));
    amax = fmaxf(amax, CU_SHFL_XOR(amax, 1));
    amax = fmaxf(amax, CU_SHFL_XOR(amax, 2));
    const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
    uint32_t o[2] = { 0, 0 };
    int sum = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const int q = max(-127, min(127, __float2int_rn(e[i] * id)));
        sum += q;
        o[i / 4] |= (uint32_t)(q & 0xff) << (8 * (i % 4));
    }
    sum += CU_SHFL_XOR(sum, 1);
    sum += CU_SHFL_XOR(sum, 2);
    /* Lanes past the last block leave here: the shuffles want the whole warp. */
    if (t >> 2 >= blocks) return;
    *(uint2 *)(xq + (size_t)b * 32 + part * 8) = make_uint2(o[0], o[1]);
    if (part != 0) return;
    float *sc = (float *)(xq + (size_t)rows * n);
    sc[b] = amax / 127.0f;
    ((int16_t *)(sc + blocks))[b] = (int16_t)sum;
}

extern "C" int cu_quant_q8(void *st, const float *x, void *xq, int n, int rows) {
    const int threads = rows * (n / 32) * 4;
    quant_q8_kernel<<<(unsigned)((threads + 127) / 128), 128, 0, ST(st)>>>(x, (int8_t *)xq, n,
                                                                          rows);
    return LAUNCHED();
}

/* Q8_0 weights times 8-bit activations (llama.cpp's mul_mat_vecq; the
 * Vulkan module's matvec_q8.comp has the same shape). A warp owns WR
 * adjacent weight rows; lane L takes blocks L, L + 32, ... of 32 elements,
 * eight dp4a per block, weight row and input row, so a weight block is
 * loaded once for R input rows and an activation block once for WR weight
 * rows. The block stages Q8_KC blocks of each of its R activation rows in
 * shared memory, which its warps share. The lanes' WR x R partials meet in
 * a butterfly reduce-scatter (xor offsets 16, 8, 4, 2, 1): each output is
 * the same tree of the same 32 lane partials whatever R and WR, and every
 * lane sums its blocks in the same order, so a row's result does not
 * depend on the other rows of the step (batch invariant). */
#define Q8_KC 32
#ifndef Q8_WARPS
#define Q8_WARPS 8   /* warps per block: they share the staged activations */
#endif

/* The rows of an 8-bit GEMV step: row r of the step reads activation row
 * in(r) and writes output row out(r). Q8Rows: rows r0 + r of both. */
struct Q8Rows {
    int r0;
    __device__ size_t in(int r) const { return (size_t)(r0 + r); }
    __device__ size_t out(int r) const { return (size_t)(r0 + r); }
};

/* The end of gemv_q8_kernel, gemv_kq8_kernel and moe_gemv_kq8_kernel: the
 * lanes' WR x R partials v (index k * R + r) meet in a butterfly
 * reduce-scatter (xor offsets 16, 8, 4, 2, 1), and one lane writes each
 * output, row row_of(r) of out (+= with acc).
 * At offset o the lane keeps the upper half of its values if (lane & o),
 * the lower half otherwise, and adds its partner's copy of that half; base
 * is the index its values start at. Once one value is left, the remaining
 * offsets sum it whole. */
template <int R, int WR, class Rows>
static __device__ __forceinline__ void q8_reduce_rows(float *v, int lane, int j0, int d, int rows,
                                                      const Rows &src, float *__restrict__ out,
                                                      int acc) {
    constexpr int CNT = R * WR;
    int base = 0;
#pragma unroll
    for (int o = 16, h = CNT / 2; o > 0; o >>= 1, h >>= 1) {
        if (h >= 1) {
            int up = (lane & o) != 0;
#pragma unroll
            for (int i = 0; i < (h >= 1 ? h : 1); i++) {
                float send = up ? v[i] : v[i + h], keep = up ? v[i + h] : v[i];
                v[i] = keep + CU_SHFL_XOR(send, o);
            }
            if (up) base += h;
        } else {
            v[0] += CU_SHFL_XOR(v[0], o);
        }
    }
    /* With fewer values than lanes, lanes that differ only in the low
     * bits share one after the whole-value stages: the first writes it.
     * With more, each lane holds CNT / 32 finished values from base on. */
    constexpr int LEFT = CNT > 32 ? CNT / 32 : 1;
    constexpr int SHARED = CNT >= 32 ? 0 : 32 / CNT - 1;
    if (lane & SHARED) return;
#pragma unroll
    for (int i = 0; i < LEFT; i++) {
        int k = (base + i) / R, r = (base + i) % R, j = j0 + k;
        if (r < rows && j < d) {
            float *o = out + src.out(r) * d + j;
            *o = acc ? *o + v[i] : v[i];
        }
    }
}

template <int R, int WR>
static __device__ __forceinline__ void q8_reduce_write(float *v, int lane, int j0, int d, int rows,
                                                       int r0, float *__restrict__ out, int acc) {
    q8_reduce_rows<R, WR>(v, lane, j0, d, rows, Q8Rows{r0}, out, acc);
}

/* Q: 0 Q8_0, 4 Q4_0, 5 Q5_0 (cu_gemv_q4_0's layouts). */
template <int R, int WR, int Q>
__global__ void __launch_bounds__(Q8_WARPS * 32)
gemv_q8_kernel(const uint8_t *__restrict__ w, const int8_t *__restrict__ xq, float *__restrict__ out, int n,
               int d, int rows, int rows_all, int r0, int acc) {
    constexpr int CNT = R * WR;
    __shared__ int4 xs[R][2][Q8_KC];   /* [row][half][block]: lane-consecutive 16-byte loads */
    __shared__ float xss[R][Q8_KC];
    int lane = threadIdx.x & 31;
    int j0 = (blockIdx.x * Q8_WARPS + (threadIdx.x >> 5)) * WR;
    /* Codes [d][n] (Q4_0, Q5_0: nibbles [d][n / 2], Q5_0's fifth bits [d][n /
     * 32] u32), then F16 scales [d][n / 32]. */
    const uint32_t *wqh = (const uint32_t *)(w + (size_t)d * n / 2);
    const size_t sc_at = Q == 0 ? (size_t)d * n
                                : (size_t)d * n / 2 + (Q == 5 ? (size_t)d * n / 8 : 0);
    const __half *wsc = (const __half *)(w + sc_at);
    const float *xsc = (const float *)(xq + (size_t)rows_all * n) + (size_t)r0 * (n / 32);
    const int8_t *xr = xq + (size_t)r0 * n;
    int nb = n / 32;
    float v[CNT];
#pragma unroll
    for (int i = 0; i < CNT; i++) v[i] = 0.0f;
    for (int kb0 = 0; kb0 < nb; kb0 += Q8_KC) {
        int kn = min(Q8_KC, nb - kb0);
        /* This lane's weight blocks first: their loads are in flight
         * while the block stages the activations. */
        int b = kb0 + (lane < kn ? lane : 0);
        int4 w0[WR], w1[WR];
        float sw[WR];
#pragma unroll
        for (int k = 0; k < WR; k++) {
            int j = j0 + k < d ? j0 + k : d - 1;
            if (Q == 4) {
                uint4 q = __ldg((const uint4 *)(w + (size_t)j * (n / 2) + (size_t)b * 16));
                q4_0_codes(q, &w0[k], &w1[k]);
            } else if (Q == 5) {
                uint4 q = __ldg((const uint4 *)(w + (size_t)j * (n / 2) + (size_t)b * 16));
                q5_0_codes(q, __ldg(wqh + (size_t)j * nb + b), &w0[k], &w1[k]);
            } else {
                const int4 *wp = (const int4 *)(w + (size_t)j * n + (size_t)b * 32);
                w0[k] = __ldg(wp);
                w1[k] = __ldg(wp + 1);
            }
            sw[k] = __half2float(__ldg(wsc + (size_t)j * nb + b));
        }
        __syncthreads();
        for (int e = threadIdx.x; e < R * Q8_KC * 2; e += blockDim.x) {
            int r = e / (Q8_KC * 2), hf = (e / Q8_KC) % 2, bb = e % Q8_KC;
            int4 q = make_int4(0, 0, 0, 0);
            if (r < rows && bb < kn) q = *(const int4 *)(xr + (size_t)r * n + (size_t)(kb0 + bb) * 32 + hf * 16);
            xs[r][hf][bb] = q;
        }
        for (int e = threadIdx.x; e < R * Q8_KC; e += blockDim.x) {
            int r = e / Q8_KC, bb = e % Q8_KC;
            xss[r][bb] = r < rows && bb < kn ? xsc[(size_t)r * nb + kb0 + bb] : 0.0f;
        }
        __syncthreads();
        if (lane >= kn) continue;
#pragma unroll
        for (int r = 0; r < R; r++) {
            if (r >= rows) continue;
            int4 a0 = xs[r][0][lane], a1 = xs[r][1][lane];
            float sx = xss[r][lane];
#pragma unroll
            for (int k = 0; k < WR; k++) {
                int t = cu_dp4a(w0[k].x, a0.x, 0);
                t = cu_dp4a(w0[k].y, a0.y, t); t = cu_dp4a(w0[k].z, a0.z, t); t = cu_dp4a(w0[k].w, a0.w, t);
                t = cu_dp4a(w1[k].x, a1.x, t); t = cu_dp4a(w1[k].y, a1.y, t);
                t = cu_dp4a(w1[k].z, a1.z, t); t = cu_dp4a(w1[k].w, a1.w, t);
                v[k * R + r] = __fmaf_rn((float)t, __fmul_rn(sw[k], sx), v[k * R + r]);
            }
        }
    }
    q8_reduce_write<R, WR>(v, lane, j0, d, rows, r0, out, acc);
}

/*
 * The same product on int8 tensor cores (2026-11-24): mma.sync m16n8k32,
 * a block of 16 weight rows by up to 8 (NT 1) or 16 (NT 2) input rows,
 * one 32-element Q8_0 block per k step. Its result has the bits of
 * gemv_q8_kernel's, so the two may be mixed by row count without changing
 * any row's output (batch invariance, same_kernel_rows): a block's integer
 * dot is exact in any order of its 32 products, and the float sums keep
 * gemv_q8_kernel's order. That order, for each output, is 32 partials
 * (partial c: blocks c, c + 32, ... ascending, each added as
 * fma(dot, w scale * x scale, partial)), then the xor tree over partials
 * c ^ 16, ^ 8, ^ 4, ^ 2, ^ 1 that its lane butterfly forms. Here warp w of
 * the 8 owns partials w, w + 8, w + 16 and w + 24, combines the first two
 * tree levels in registers and the last three through shared memory.
 *
 * Lane l's k slots in a fragment are bytes 8 (l % 4) .. + 7 of the block
 * (a0/b0 the first four, a2/b1 the next) rather than the PTX order: the
 * same permutation on both sides, so each lane loads 8 contiguous bytes
 * per row.
 */
#define Q8M_WARPS 8

static __device__ __forceinline__ void mma_s8(int d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d; (void)a; (void)b0; (void)b1;
    cu_trap();   /* selected without the code for it: fail the step, not zeros */
#endif
}

template <int NT>
__global__ void __launch_bounds__(Q8M_WARPS * 32)
gemv_q8_mma_kernel(const uint8_t *__restrict__ w, const int8_t *__restrict__ xq, float *__restrict__ out, int n,
                   int d, int rows, int rows_all, int r0, int acc) {
    __shared__ float red[Q8M_WARPS][16][8 * NT];
    int lane = threadIdx.x & 31, wi = threadIdx.x >> 5, qr = lane >> 2, q4 = lane & 3;
    int j0 = blockIdx.x * 16, nb = n / 32;
    const __half *wsc = (const __half *)(w + (size_t)d * n);
    const float *xsc = (const float *)(xq + (size_t)rows_all * n) + (size_t)r0 * (n / 32);
    const int8_t *xr = xq + (size_t)r0 * n;
    int ja = min(j0 + qr, d - 1), jb = min(j0 + qr + 8, d - 1);
    const uint8_t *wa = w + (size_t)ja * n + q4 * 8, *wb = w + (size_t)jb * n + q4 * 8;
    /* B: input row nt * 8 + qr (zeros past rows); C: input rows
     * nt * 8 + 2 q4 and + 1. */
    const int8_t *xb[NT];
    int xok[NT];
#pragma unroll
    for (int t = 0; t < NT; t++) {
        int r = t * 8 + qr;
        xok[t] = r < rows;
        xb[t] = xr + (size_t)(xok[t] ? r : 0) * n + q4 * 8;
    }
    /* acc[c][t][i]: partial wi + 8 c, n tile t, C element i. */
    float v[4][NT][4];
#pragma unroll
    for (int c = 0; c < 4; c++)
#pragma unroll
        for (int t = 0; t < NT; t++) v[c][t][0] = v[c][t][1] = v[c][t][2] = v[c][t][3] = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 32) {
#pragma unroll
        for (int c = 0; c < 4; c++) {
            int b = b0 + wi + 8 * c;
            if (b >= nb) continue;   /* warp-uniform */
            uint2 ua = __ldg((const uint2 *)(wa + (size_t)b * 32)), ub = __ldg((const uint2 *)(wb + (size_t)b * 32));
            uint32_t a[4] = { ua.x, ub.x, ua.y, ub.y };
            float sa = __half2float(__ldg(wsc + (size_t)ja * nb + b)), sb = __half2float(__ldg(wsc + (size_t)jb * nb + b));
#pragma unroll
            for (int t = 0; t < NT; t++) {
                uint2 ux = xok[t] ? __ldg((const uint2 *)(xb[t] + (size_t)b * 32)) : make_uint2(0, 0);
                int dd[4] = { 0, 0, 0, 0 };
                mma_s8(dd, a, ux.x, ux.y);
                int rc = t * 8 + q4 * 2;
                float x0 = rc < rows ? __ldg(xsc + (size_t)rc * nb + b) : 0.0f;
                float x1 = rc + 1 < rows ? __ldg(xsc + (size_t)(rc + 1) * nb + b) : 0.0f;
                v[c][t][0] = __fmaf_rn((float)dd[0], __fmul_rn(sa, x0), v[c][t][0]);
                v[c][t][1] = __fmaf_rn((float)dd[1], __fmul_rn(sa, x1), v[c][t][1]);
                v[c][t][2] = __fmaf_rn((float)dd[2], __fmul_rn(sb, x0), v[c][t][2]);
                v[c][t][3] = __fmaf_rn((float)dd[3], __fmul_rn(sb, x1), v[c][t][3]);
            }
        }
    }
    /* Tree levels ^16 (partials wi + 8c and wi + 8c + 16: c and c + 2)
     * and ^8 (c 0 and 1), then the warps' sums meet in shared memory. */
#pragma unroll
    for (int t = 0; t < NT; t++)
#pragma unroll
        for (int i = 0; i < 4; i++) {
            float x = (v[0][t][i] + v[2][t][i]) + (v[1][t][i] + v[3][t][i]);
            red[wi][qr + (i >> 1) * 8][t * 8 + q4 * 2 + (i & 1)] = x;
        }
    __syncthreads();
    for (int e = threadIdx.x; e < 16 * 8 * NT; e += blockDim.x) {
        int jr = e / (8 * NT), rc = e % (8 * NT), j = j0 + jr;
        if (rc >= rows || j >= d) continue;
        float q[8];
#pragma unroll
        for (int k = 0; k < 8; k++) q[k] = red[k][jr][rc];
        /* ^4, ^2, ^1 over the warps. */
        float x = ((q[0] + q[4]) + (q[2] + q[6])) + ((q[1] + q[5]) + (q[3] + q[7]));
        float *o = out + (size_t)(r0 + rc) * d + j;
        *o = acc ? *o + x : x;
    }
}

/* Weight rows per warp by input rows (DAVROS_CU_Q8_WR="a,b,c,d,e" for
 * R = 1, 2, 4, 8, 16 overrides, each 1, 2 or 4: tuning). */
#if defined(DAVROS_HIP)
/* Not measured on AMD. 16 rows by 4: at 16 by 2 (32 values a lane) hipcc
 * takes 504 VGPRs on gfx90a and gfx942 and spills 352; by 4 it takes 138. */
static int g_q8_wr[5] = { 1, 4, 4, 1, 4 };
#else
static int g_q8_wr[5] = { 1, 4, 4, 1, 2 };   /* L4 sweep, SmolLM2-1.7B, 2026-11-21 */
#endif

static void q8_wr_read(void) { wr_read("DAVROS_CU_Q8_WR", g_q8_wr); }

template <int R, int Q4>
static void gemv_q8_launch_t(int wr, cudaStream_t st, const uint8_t *w, const int8_t *x, float *out,
                             int n, int d, int nr, int rows, int r0, int acc) {
    dim3 b(Q8_WARPS * 32);
    unsigned g = (unsigned)((d + Q8_WARPS * wr - 1) / (Q8_WARPS * wr));
    /* HIP: 16 rows by 2 spills (g_q8_wr), so it is not built and 2 means 4. */
    constexpr bool by2 = CU_TENSOR_CORES || R < 16;
    constexpr int W2 = by2 ? 2 : 4;
    if (wr == 1) gemv_q8_kernel<R, 1, Q4><<<g, b, 0, st>>>(w, x, out, n, d, nr, rows, r0, acc);
    else if (wr == 2 && by2)
        gemv_q8_kernel<R, W2, Q4><<<g, b, 0, st>>>(w, x, out, n, d, nr, rows, r0, acc);
    else gemv_q8_kernel<R, 4, Q4><<<g, b, 0, st>>>(w, x, out, n, d, nr, rows, r0, acc);
}

template <int R>
static void gemv_q8_launch(int wr, cudaStream_t st, const uint8_t *w, const int8_t *x, float *out,
                           int n, int d, int nr, int rows, int r0, int acc, int q4) {
    if (q4 == 4) gemv_q8_launch_t<R, 4>(wr, st, w, x, out, n, d, nr, rows, r0, acc);
    else if (q4 == 5) gemv_q8_launch_t<R, 5>(wr, st, w, x, out, n, d, nr, rows, r0, acc);
    else gemv_q8_launch_t<R, 0>(wr, st, w, x, out, n, d, nr, rows, r0, acc);
}

/* Fewest rows of a chunk that take gemv_q8_mma_kernel (0: never) on a
 * device that runs it (cu_gemv_q8_mma_usable, kept per device by the
 * caller); DAVROS_CU_Q8_MMA overrides (tuning). */
#define Q8_MMA_ROWS_DEFAULT 9   /* L4 sweep 2026-11-24: dp4a wins through 8 rows, mma from 12 */
static std::atomic<int> g_q8_mma_rows{ -1 };
static std::once_flag g_q8_once;   /* q8_once: two devices' threads may get here at once */

/* The architecture the loaded code was compiled for, which is what the
 * __CUDA_ARCH__ guards of the mma helpers test. After a PTX JIT,
 * binaryVersion is the device's, so a module with only older PTX would
 * pass a binaryVersion check with the helpers compiled empty; ptxVersion
 * is the PTX's. The minimum errs toward off should an image report no
 * PTX version. */
static int code_arch(const cudaFuncAttributes *fa) {
    return fa->ptxVersion < fa->binaryVersion ? fa->ptxVersion : fa->binaryVersion;
}

extern "C" int cu_gemv_q8_mma_usable(void) {
    /* HIP reports a gfx version here (90 for gfx90a), which would pass. */
    if (!CU_TENSOR_CORES) return 0;
    cudaFuncAttributes fa;
    int ok = cudaFuncGetAttributes(&fa, gemv_q8_mma_kernel<1>) == cudaSuccess && code_arch(&fa) >= 80;
    (void)cudaGetLastError();
    return ok;
}

extern "C" int cu_gemv_q8_mma_rows(int min_rows) {
    int prev = g_q8_mma_rows.load();
    if (min_rows >= 0) g_q8_mma_rows.store(min_rows);
    return prev;
}

static void q8_once(void) {
    q8_wr_read();
    const char *e = getenv("DAVROS_CU_Q8_MMA");
    int v = e && *e ? atoi(e) : Q8_MMA_ROWS_DEFAULT;
    int expect = -1;   /* a test's setting stands */
    g_q8_mma_rows.compare_exchange_strong(expect, v > 0 ? v : 0);
}

extern "C" int cu_gemv_q8_mma_from(void) {
    std::call_once(g_q8_once, q8_once);
    return g_q8_mma_rows.load();
}

static int gemv_q8_any(void *st, const void *w, const void *xq, float *out, int n, int d, int rows,
                       int acc, int mma, int q4) {
    std::call_once(g_q8_once, q8_once);
    const uint8_t *wb = (const uint8_t *)w;
    const int8_t *x = (const int8_t *)xq;
    int mma_from = mma && !q4 ? g_q8_mma_rows.load() : 0;
    for (int r0 = 0; r0 < rows; r0 += CU_GEMV_MAX_ROWS) {
        int nr = rows - r0 < CU_GEMV_MAX_ROWS ? rows - r0 : CU_GEMV_MAX_ROWS;
        cudaStream_t s = ST(st);
        if (mma_from > 0 && nr >= mma_from) {
            dim3 g((unsigned)((d + 15) / 16)), b(Q8M_WARPS * 32);
            if (nr <= 8) gemv_q8_mma_kernel<1><<<g, b, 0, s>>>(wb, x, out, n, d, nr, rows, r0, acc);
            else gemv_q8_mma_kernel<2><<<g, b, 0, s>>>(wb, x, out, n, d, nr, rows, r0, acc);
        } else if (nr == 1) gemv_q8_launch<1>(g_q8_wr[0], s, wb, x, out, n, d, nr, rows, r0, acc,
                                              q4);
        else if (nr == 2) gemv_q8_launch<2>(g_q8_wr[1], s, wb, x, out, n, d, nr, rows, r0, acc,
                                            q4);
        else if (nr <= 4) gemv_q8_launch<4>(g_q8_wr[2], s, wb, x, out, n, d, nr, rows, r0, acc,
                                            q4);
        else if (nr <= 8) gemv_q8_launch<8>(g_q8_wr[3], s, wb, x, out, n, d, nr, rows, r0, acc,
                                            q4);
        else gemv_q8_launch<16>(g_q8_wr[4], s, wb, x, out, n, d, nr, rows, r0, acc,
                                q4);
    }
    return LAUNCHED();
}

extern "C" int cu_gemv_q8(void *st, const void *w, const void *xq, float *out, int n, int d,
                          int rows, int acc, int mma) {
    return gemv_q8_any(st, w, xq, out, n, d, rows, acc, mma, 0);
}

extern "C" int cu_gemv_q4_0(void *st, const void *w, int wt, const void *xq, float *out, int n,
                            int d, int rows, int acc) {
    if (wt != CU_WT_Q4_0 && wt != CU_WT_Q5_0) return -1;
    return gemv_q8_any(st, w, xq, out, n, d, rows, acc, 0, wt == CU_WT_Q4_0 ? 4 : 5);
}

/* Four signed bytes from four 6-bit Q6_K codes a byte (0..63): code - 32
 * (per byte (c + 96) mod 256 - 128, with no carry between bytes). */
static __device__ __forceinline__ int q6_codes(uint32_t c) {
    return (int)((c + 0x60606060u) ^ 0x80808080u);
}

/* 16 weight codes by 16 activation codes (4 x int8 words each). */
static __device__ __forceinline__ int dot16i(int4 a, int4 b) {
    return cu_dp4a(a.w, b.w, cu_dp4a(a.z, b.z, cu_dp4a(a.y, b.y, cu_dp4a(a.x, b.x, 0))));
}

/* A lane's quarter of a weight row's super-block: 64 codes as int8 and the
 * block's scales (Q4_K: 2 sub-blocks of 32, scales and mins; Q6_K: 4
 * groups of 16), integers held as floats: converted once a weight row, not
 * once for each input row it meets. */
struct KQuarter {
    int4 c[4];        /* codes of elements 16 i .. 16 i + 15 of the quarter */
    float sc[4], mn[2];
    float d, dmin;
};

/* Q5_K codes c (four 4-bit codes a word) with their fifth bits, bit sh of
 * the matching bytes of qh. */
static __device__ __forceinline__ int4 q5k_fifth(int4 c, uint4 qh, uint32_t sh) {
    const uint32_t m1 = 0x01010101u;
    return make_int4(c.x | (int)(((qh.x >> sh) & m1) << 4), c.y | (int)(((qh.y >> sh) & m1) << 4),
                     c.z | (int)(((qh.z >> sh) & m1) << 4), c.w | (int)(((qh.w >> sh) & m1) << 4));
}

/* Quarter qt of super-block b of row j. Q4_K: elements 64 qt .. 64 qt + 63
 * (sub-blocks 2 qt, the low nibbles of qs[32 qt ..], and 2 qt + 1, their
 * high nibbles); Q5_K (Q 5) the same with each code's fifth bit, bit 2 qt
 * (the low nibbles) or 2 qt + 1 of qh[l]. Q6_K: elements 128 nn + 32 g + l
 * .. + 15 for groups g = 0..3, nn = qt / 2, l = 16 (qt % 2) (the CPU's
 * order within a half). */
template <int Q>
static __device__ __forceinline__ void kq_quarter(const uint8_t *__restrict__ w, int n, int d,
                                                  int j, int b, int qt, KQuarter &o) {
    const int nb = n / 256;
    const uint32_t m4 = 0x0f0f0f0fu;
    if (Q != 6) {
        const uint32_t bs = Q == 5 ? 176u : 144u, qs = Q == 5 ? 48u : 16u;
        const uint8_t *a = w + ((size_t)j * nb + b) * bs;
        uint4 h = __ldg((const uint4 *)a);
        uint4 q0 = __ldg((const uint4 *)(a + qs + 32u * qt));
        uint4 q1 = __ldg((const uint4 *)(a + qs + 16u + 32u * qt));
        float2 dm = __half22float2(*(const __half2 *)&h.x);
        o.d = dm.x;
        o.dmin = dm.y;
#pragma unroll
        for (int hi = 0; hi < 2; hi++) {
            uint32_t s = 2u * qt + hi, scv, mnv;
            if (s < 4u) {
                scv = q4k_byte(h, s) & 63u;
                mnv = q4k_byte(h, s + 4u) & 63u;
            } else {
                scv = (q4k_byte(h, s + 4u) & 15u) | ((q4k_byte(h, s - 4u) >> 6) << 4);
                mnv = (q4k_byte(h, s + 4u) >> 4) | ((q4k_byte(h, s) >> 6) << 4);
            }
            o.sc[hi] = (float)(int)scv;
            o.mn[hi] = (float)(int)mnv;
        }
        o.c[0] = make_int4((int)(q0.x & m4), (int)(q0.y & m4), (int)(q0.z & m4), (int)(q0.w & m4));
        o.c[1] = make_int4((int)(q1.x & m4), (int)(q1.y & m4), (int)(q1.z & m4), (int)(q1.w & m4));
        o.c[2] = make_int4((int)((q0.x >> 4) & m4), (int)((q0.y >> 4) & m4),
                           (int)((q0.z >> 4) & m4), (int)((q0.w >> 4) & m4));
        o.c[3] = make_int4((int)((q1.x >> 4) & m4), (int)((q1.y >> 4) & m4),
                           (int)((q1.z >> 4) & m4), (int)((q1.w >> 4) & m4));
        if (Q == 5) {
            /* Codes l of c[0] and c[2] take bits 2 qt and 2 qt + 1 of qh[l], c[1] and
             * c[3] those of qh[16 + l]. */
            const uint4 h0 = __ldg((const uint4 *)(a + 16u)), h1 = __ldg((const uint4 *)(a + 32u));
            const uint32_t lo = 2u * (uint32_t)qt;
            o.c[0] = q5k_fifth(o.c[0], h0, lo);
            o.c[1] = q5k_fifth(o.c[1], h1, lo);
            o.c[2] = q5k_fifth(o.c[2], h0, lo + 1u);
            o.c[3] = q5k_fifth(o.c[3], h1, lo + 1u);
        }
        o.sc[2] = o.sc[3] = 0.0f;
    } else {
        const uint32_t nn = (uint32_t)qt >> 1, l = 16u * ((uint32_t)qt & 1u);
        const size_t blk = (size_t)j * nb + b;
        const uint8_t *a = w + blk * 192u;
        const uint8_t *sb = w + (size_t)d * nb * 192u + blk * 20u;
        uint4 l0 = __ldg((const uint4 *)(a + 64u * nn + l));
        uint4 l1 = __ldg((const uint4 *)(a + 64u * nn + 32u + l));
        uint4 qh = __ldg((const uint4 *)(a + 128u + 32u * nn + l));
        const uint32_t s8x = __ldg((const uint32_t *)(sb + 8u * nn));
        const uint32_t s8y = __ldg((const uint32_t *)(sb + 8u * nn + 4u));
        o.d = __ldg((const float *)(sb + 16));
        o.dmin = 0.0f;
        /* Group g: low nibble of l0 (g 0) or l1 (g 1), high nibble of l0
         * (g 2) or l1 (g 3); the two high bits at qh >> 2 g. */
#define Q6C(lo, hb, sh, hs) q6_codes((((lo) >> (sh)) & m4) | ((((hb) >> (hs)) & 0x03030303u) << 4))
        o.c[0] = make_int4(Q6C(l0.x, qh.x, 0, 0), Q6C(l0.y, qh.y, 0, 0),
                           Q6C(l0.z, qh.z, 0, 0), Q6C(l0.w, qh.w, 0, 0));
        o.c[1] = make_int4(Q6C(l1.x, qh.x, 0, 2), Q6C(l1.y, qh.y, 0, 2),
                           Q6C(l1.z, qh.z, 0, 2), Q6C(l1.w, qh.w, 0, 2));
        o.c[2] = make_int4(Q6C(l0.x, qh.x, 4, 4), Q6C(l0.y, qh.y, 4, 4),
                           Q6C(l0.z, qh.z, 4, 4), Q6C(l0.w, qh.w, 4, 4));
        o.c[3] = make_int4(Q6C(l1.x, qh.x, 4, 6), Q6C(l1.y, qh.y, 4, 6),
                           Q6C(l1.z, qh.z, 4, 6), Q6C(l1.w, qh.w, 4, 6));
#undef Q6C
        /* Scale of group g: byte 2 g + qt % 2 of the half's 8. */
        const uint32_t odd = (uint32_t)qt & 1u;
        o.sc[0] = (float)(int8_t)(s8x >> (8u * odd));
        o.sc[1] = (float)(int8_t)(s8x >> (8u * (2u + odd)));
        o.sc[2] = (float)(int8_t)(s8y >> (8u * odd));
        o.sc[3] = (float)(int8_t)(s8y >> (8u * (2u + odd)));
        o.mn[0] = o.mn[1] = 0.0f;
    }
}

/* v + a Q4_K or Q5_K quarter times its 64 activation codes x[0..3] (16
 * each, in the order of o.c). The quarter is two 32-blocks, x[0..1] and
 * x[2..3], the sub-blocks of its weight scales and mins; sx holds their
 * activation scales and sums their code sums (int16 halves): d * sum_h
 * sx_h (sc_h * dot_h) - dmin * sum_h sx_h (mn_h * sum_h). The products of
 * integers are exact (below 2^24), so only the other float steps round, in
 * an order the quarter fixes. */
static __device__ __forceinline__ float kq_quarter_add(const KQuarter &o, const int4 x[4],
                                                       float2 sx, int sums, float v) {
    const float s0 = __fmul_rn(o.sc[0], (float)(dot16i(o.c[0], x[0]) + dot16i(o.c[1], x[1])));
    const float s1 = __fmul_rn(o.sc[1], (float)(dot16i(o.c[2], x[2]) + dot16i(o.c[3], x[3])));
    const float m0 = __fmul_rn(o.mn[0], (float)(int16_t)sums);
    const float m1 = __fmul_rn(o.mn[1], (float)(sums >> 16));
    const float s = __fmaf_rn(s1, sx.y, __fmul_rn(s0, sx.x));
    const float m = __fmaf_rn(m1, sx.y, __fmul_rn(m0, sx.x));
    return __fmaf_rn(-o.dmin, m, __fmaf_rn(o.d, s, v));
}

/*
 * Q4_K and Q6_K weights times cu_quant_q8 activations (integer dots, the
 * shape of llama.cpp's mul_mat_vec_q). A warp owns WR adjacent weight rows;
 * lane L takes quarter L % 4 of super-blocks L / 4, L / 4 + 8, ... of each,
 * so a warp pass covers KQ8_SB super-blocks of its rows. The block stages
 * those blocks of its R activation rows in shared memory, KQ8_STAGE rows
 * at a time, which its warps share; a weight quarter is loaded once for R
 * input rows and an activation quarter read once for WR weight rows. Each
 * quarter is added to the lane's partial (kq_quarter_add; Q6_K: below),
 * and the partials meet in q8_reduce_rows: every lane sums its quarters in the
 * same order whatever R and WR, so a row's result does not depend on the
 * other rows of the step (batch invariant).
 * Row r of the step reads activation row src.in(r) of xq's rows_all rows
 * and writes row src.out(r) of out (Q8Rows: the step's rows from r0).
 */
#define KQ8_SB 8   /* super-blocks of a row per warp pass: 4 lanes each */
#define KQ8_STAGE 8   /* activation rows staged at a time */
#ifndef KQ8_WARPS
#define KQ8_WARPS 8   /* warps per block: they share the staged activations */
#endif
template <int R, int WR, int Q, class Rows, int G = 1>
static __device__ __forceinline__ void
gemv_kq8_body(const uint8_t *__restrict__ w, const int8_t *__restrict__ xq,
              float *__restrict__ out, int n, int d, int rows, int rows_all, const Rows &src,
              int acc, int bx, int4 (*xs)[4][32], float2 (*xss)[32], int (*xsm)[32]) {
    /* G > 1 (rows of at most KQ8_SB / G super-blocks): the warp's lanes in G
     * groups of 32 / G, group grp on weight rows WR grp .. WR grp + WR - 1
     * of the warp's G WR, a lane on the same super-block and quarter as
     * lane L % (32 / G) would be at G 1. Its values for the other groups'
     * rows stay +0, so q8_reduce_rows sums each output's partials in the
     * order G 1 does, with +0 added: the same bits. */
    constexpr int CNT = R * WR * G, RS = R < KQ8_STAGE ? R : KQ8_STAGE, GL = 32 / G;
    const int lane = threadIdx.x & 31, qt = lane & 3, sbl = (lane % GL) >> 2, grp = lane / GL;
    const int j0 = (bx * KQ8_WARPS + (threadIdx.x >> 5)) * WR * G;
    const int nb = n / 256;
    const float *xsc = (const float *)(xq + (size_t)rows_all * n);
    const int16_t *xsu = (const int16_t *)(xsc + (size_t)rows_all * (n / 32));
    float v[CNT];
#pragma unroll
    for (int i = 0; i < CNT; i++) v[i] = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += KQ8_SB / G) {
        const int kn = min(KQ8_SB / G, nb - b0), b = b0 + (sbl < kn ? sbl : 0);
        /* This lane's weight quarters first: their loads are in flight
         * while the block stages the activations. */
        KQuarter wq[WR];
#pragma unroll
        for (int k = 0; k < WR; k++) {
            const int j = j0 + grp * WR + k;
            kq_quarter<Q>(w, n, d, j < d ? j : d - 1, b, qt, wq[k]);
        }
        /* The activation rows in groups of RS. One group's staging leaves
         * room for more blocks an SM than all R rows' would (R 16 on a T4:
         * 38912 bytes a block, one block in its 64 KB). */
#pragma unroll
        for (int h = 0; h < R; h += RS) {
            __syncthreads();   /* the previous group's reads are done */
            /* Slot [r][g][L] holds the 16 activation codes lane L multiplies by
             * its codes c[g], in kq_quarter's element order. Thread e reads
             * piece p (16 bytes) of block sb, so the reads are contiguous. */
            for (int e = threadIdx.x; e < RS * KQ8_SB * 16; e += blockDim.x) {
                const int r = e / (KQ8_SB * 16), sb = (e / 16) % KQ8_SB, p = e % 16;
                /* Q4_K and Q5_K: p = 4 qt + g; Q6_K: p = 8 (qt / 2) + 2 g + qt % 2. */
                const int q = Q != 6 ? p >> 2 : 2 * (p >> 3) + (p & 1);
                const int g = Q != 6 ? p & 3 : (p >> 1) & 3;
                int4 val = make_int4(0, 0, 0, 0);
                if (h + r < rows && sb < kn)
                    val = *(const int4 *)(xq + src.in(h + r) * n + (size_t)(b0 + sb) * 256 +
                                          p * 16);
                xs[r][g][sb * 4 + q] = val;
            }
            /* Slot [r][4 sb + i]: the scales of 32-blocks 2 i and 2 i + 1 of block sb, and
             * their code sums (the mins', which Q6_K has none of). */
            for (int e = threadIdx.x; e < RS * 32; e += blockDim.x) {
                const int r = e / 32, s = e % 32;
                const int in = h + r < rows && s / 4 < kn;
                const size_t at = in ? src.in(h + r) * (n / 32) + b0 * 8 + s * 2 : 0;
                xss[r][s] = in ? *(const float2 *)(xsc + at) : make_float2(0.0f, 0.0f);
                if (Q != 6) xsm[r][s] = in ? *(const int *)(xsu + at) : 0;
            }
            __syncthreads();
            if (sbl >= kn) continue;
            const int sl = lane % GL;   /* the staged slot of this lane's super-block, quarter */
#pragma unroll
            for (int r = 0; r < RS; r++) {
                if (h + r >= rows) continue;
                float p[WR];   /* Q6_K: weight row k's quarter, before its d */
                int4 x4[4];
                float2 sx = make_float2(0.0f, 0.0f);
                int sums = 0;
                if (Q == 6) {
                    /* A quarter is half of each of 32-blocks 4 (qt / 2) .. + 3: group g's 16
                     * codes, their dot times its two scales. The groups' codes are loaded one
                     * at a time, so few are held at once. */
#pragma unroll
                    for (int g = 0; g < 4; g++) {
                        const int4 x = xs[r][g][sl];
                        const float2 f = xss[r][g < 2 ? sl & ~1 : sl | 1];
                        const float sg = g & 1 ? f.y : f.x;
#pragma unroll
                        for (int k = 0; k < WR; k++) {
                            const float t = __fmul_rn(wq[k].sc[g], (float)dot16i(wq[k].c[g], x));
                            p[k] = g ? __fmaf_rn(t, sg, p[k]) : __fmul_rn(t, sg);
                        }
                    }
                } else {
#pragma unroll
                    for (int g = 0; g < 4; g++) x4[g] = xs[r][g][sl];
                    sx = xss[r][sl];
                    sums = xsm[r][sl];
                }
#pragma unroll
                for (int g = 0; g < G; g++) {
                    if (g != grp) continue;
#pragma unroll
                    for (int k = 0; k < WR; k++) {
                        float *vi = &v[(g * WR + k) * R + h + r];
                        *vi = Q == 6 ? __fmaf_rn(wq[k].d, p[k], *vi)
                                     : kq_quarter_add(wq[k], x4, sx, sums, *vi);
                    }
                }
            }
        }
    }
    q8_reduce_rows<R, WR * G>(v, lane, j0, d, rows, src, out, acc);
}

template <int R, int WR, int Q>
__global__ void __launch_bounds__(KQ8_WARPS * 32)
gemv_kq8_kernel(const uint8_t *__restrict__ w, const int8_t *__restrict__ xq,
                float *__restrict__ out, int n, int d, int rows, int rows_all, int r0, int acc) {
    constexpr int RS = R < KQ8_STAGE ? R : KQ8_STAGE;
    __shared__ int4 xs[RS][4][32];   /* [row][16-group of the quarter][lane]: lane-consecutive */
    __shared__ float2 xss[RS][32];
    __shared__ int xsm[RS][32];
    gemv_kq8_body<R, WR, Q>(w, xq, out, n, d, rows, rows_all, Q8Rows{r0}, acc, blockIdx.x, xs,
                            xss, xsm);
}

/* gemv_kq8_kernel over up to CU_KQ8_SEGS weights of one input (a layer's
 * Q, K and V) in one launch: segment s owns blocks [b[s], b[s + 1]) and
 * runs as its own launch would, with its own weights, type (q4: Q4_K,
 * else Q6_K), outputs and rows d, so each output has the bits of
 * cu_gemv_kq8's. */
struct Kq8Segs {
    const uint8_t *w[CU_KQ8_SEGS];
    float *out[CU_KQ8_SEGS];
    int d[CU_KQ8_SEGS], q4[CU_KQ8_SEGS], b[CU_KQ8_SEGS + 1], n_segs;
};

template <int R, int WR>
__global__ void __launch_bounds__(KQ8_WARPS * 32)
gemv_kq8_segs_kernel(Kq8Segs sg, const int8_t *__restrict__ xq, int n, int rows, int rows_all,
                     int r0) {
    constexpr int RS = R < KQ8_STAGE ? R : KQ8_STAGE;
    __shared__ int4 xs[RS][4][32];
    __shared__ float2 xss[RS][32];
    __shared__ int xsm[RS][32];
    /* Constant indices: a runtime index into the parameter struct would
     * copy it to local memory. */
    const int s = CU_KQ8_SEGS > 2 && (int)blockIdx.x >= sg.b[2] && sg.n_segs > 2 ? 2
                  : (int)blockIdx.x >= sg.b[1] && sg.n_segs > 1               ? 1
                                                                              : 0;
    const uint8_t *w = s == 0 ? sg.w[0] : s == 1 ? sg.w[1] : sg.w[2];
    float *out = s == 0 ? sg.out[0] : s == 1 ? sg.out[1] : sg.out[2];
    const int d = s == 0 ? sg.d[0] : s == 1 ? sg.d[1] : sg.d[2];
    const int q4 = s == 0 ? sg.q4[0] : s == 1 ? sg.q4[1] : sg.q4[2];
    const int bx = (int)blockIdx.x - (s == 0 ? 0 : s == 1 ? sg.b[1] : sg.b[2]);
    if (q4)
        gemv_kq8_body<R, WR, 4>(w, xq, out, n, d, rows, rows_all, Q8Rows{r0}, 0, bx, xs, xss, xsm);
    else
        gemv_kq8_body<R, WR, 6>(w, xq, out, n, d, rows, rows_all, Q8Rows{r0}, 0, bx, xs, xss, xsm);
}

/* Weight rows a warp for a launch of R input rows, in each form (cu_kq8_form). */
template <int R> struct Kq8Wr {
    static constexpr int wide = R == 1 ? 1 : 2, narrow = R == 4 || R == 8 ? 1 : wide;
};

extern "C" int cu_kq8_rows(int form, int n) {
    /* A10G, 15 weight shapes, 9 to 16 rows: from 8192 columns on (down projections) one
     * launch takes 2% to 20% less time than launches of 8; below that, mostly more. */
    return form == CU_KQ8_NARROW && n < 8192 ? 8 : CU_GEMV_MAX_ROWS;
}

extern "C" int cu_kq8_form(int cc) {
#if defined(DAVROS_HIP)
    (void)cc;   /* a gfx generation, not a compute capability: gfx90a reads 90 */
    return CU_KQ8_WIDE;
#else
    /* A step's GPU time, narrow (launches of at most 8 at every width) against wide, at 4 to
     * 16 rows of Q4_K_M and Q6_K files.
     * A10G: 3% to 21% less, but 1.7% more at 4 rows of Q6_K. T4: 5% to 36% more. L4: from 2%
     * less to 11% more. A capability nobody measured stays wide. */
    return cc == 86 ? CU_KQ8_NARROW : CU_KQ8_WIDE;
#endif
}

template <int R, int WR, int Q>
static void gemv_kq8_wr(cudaStream_t st, const uint8_t *w, const int8_t *x, float *out, int n,
                        int d, int nr, int rows, int r0, int acc) {
    gemv_kq8_kernel<R, WR, Q><<<(unsigned)((d + KQ8_WARPS * WR - 1) / (KQ8_WARPS * WR)),
                                KQ8_WARPS * 32, 0, st>>>(w, x, out, n, d, nr, rows, r0, acc);
}

template <int R, int Q>
static void gemv_kq8_launch(int form, cudaStream_t st, const uint8_t *w, const int8_t *x,
                            float *out, int n, int d, int nr, int rows, int r0, int acc) {
    if (form == CU_KQ8_NARROW)
        gemv_kq8_wr<R, Kq8Wr<R>::narrow, Q>(st, w, x, out, n, d, nr, rows, r0, acc);
    else
        gemv_kq8_wr<R, Kq8Wr<R>::wide, Q>(st, w, x, out, n, d, nr, rows, r0, acc);
}

template <int Q>
static void gemv_kq8_rows(cudaStream_t s, const uint8_t *w, const int8_t *x, float *out, int n,
                          int d, int nr, int rows, int r0, int acc, int form) {
    if (nr == 1) gemv_kq8_launch<1, Q>(form, s, w, x, out, n, d, nr, rows, r0, acc);
    else if (nr == 2) gemv_kq8_launch<2, Q>(form, s, w, x, out, n, d, nr, rows, r0, acc);
    else if (nr <= 4) gemv_kq8_launch<4, Q>(form, s, w, x, out, n, d, nr, rows, r0, acc);
    else if (nr <= 8) gemv_kq8_launch<8, Q>(form, s, w, x, out, n, d, nr, rows, r0, acc);
    else gemv_kq8_wr<16, Kq8Wr<16>::wide, Q>(s, w, x, out, n, d, nr, rows, r0, acc);
}

template <int R, int WR>
static void gemv_kq8_segs_wr(cudaStream_t st, Kq8Segs &sg, const int8_t *x, int n, int nr,
                             int rows, int r0) {
    sg.b[0] = 0;
    for (int s = 0; s < sg.n_segs; s++)
        sg.b[s + 1] = sg.b[s] + (sg.d[s] + KQ8_WARPS * WR - 1) / (KQ8_WARPS * WR);
    gemv_kq8_segs_kernel<R, WR><<<(unsigned)sg.b[sg.n_segs], KQ8_WARPS * 32, 0, st>>>(
        sg, x, n, nr, rows, r0);
}

template <int R>
static void gemv_kq8_segs_launch(int form, cudaStream_t st, Kq8Segs &sg, const int8_t *x, int n,
                                 int nr, int rows, int r0) {
    if (form == CU_KQ8_NARROW)
        gemv_kq8_segs_wr<R, Kq8Wr<R>::narrow>(st, sg, x, n, nr, rows, r0);
    else
        gemv_kq8_segs_wr<R, Kq8Wr<R>::wide>(st, sg, x, n, nr, rows, r0);
}

extern "C" int cu_gemv_kq8_segs(void *st, const void *const *w, const int *wt, const void *xq,
                                float *const *out, int n, const int *d, int n_segs, int rows,
                                int form) {
    if (n_segs < 1 || n_segs > CU_KQ8_SEGS || n % 256 || rows < 1 || rows > CU_GEMV_MAX_ROWS)
        return -1;
    Kq8Segs sg;
    sg.n_segs = n_segs;
    for (int s = 0; s < n_segs; s++) {
        if (wt[s] != CU_WT_Q4K && wt[s] != CU_WT_Q6K) return -1;
        sg.w[s] = (const uint8_t *)w[s];
        sg.out[s] = out[s];
        sg.d[s] = d[s];
        sg.q4[s] = wt[s] == CU_WT_Q4K;
    }
    const int8_t *x = (const int8_t *)xq;
    /* As on a narrow input at any n: only those were measured fused. */
    const int most = cu_kq8_rows(form, 0);
    for (int r0 = 0; r0 < rows; r0 += most) {
        const int nr = min(most, rows - r0);
        if (nr == 1) gemv_kq8_segs_launch<1>(form, ST(st), sg, x, n, nr, rows, r0);
        else if (nr == 2) gemv_kq8_segs_launch<2>(form, ST(st), sg, x, n, nr, rows, r0);
        else if (nr <= 4) gemv_kq8_segs_launch<4>(form, ST(st), sg, x, n, nr, rows, r0);
        else if (nr <= 8) gemv_kq8_segs_launch<8>(form, ST(st), sg, x, n, nr, rows, r0);
        else gemv_kq8_segs_wr<16, Kq8Wr<16>::wide>(ST(st), sg, x, n, nr, rows, r0);
    }
    return LAUNCHED();
}

extern "C" int cu_gemv_kq8(void *st, const void *w, int wt, const void *xq, float *out, int n,
                           int d, int rows, int acc, int form) {
    if ((wt != CU_WT_Q4K && wt != CU_WT_Q5K && wt != CU_WT_Q6K) || n % 256) return -1;
    const uint8_t *wb = (const uint8_t *)w;
    const int8_t *x = (const int8_t *)xq;
    const int most = cu_kq8_rows(form, n);
    for (int r0 = 0; r0 < rows; r0 += most) {
        const int nr = min(most, rows - r0);
        if (wt == CU_WT_Q4K)
            gemv_kq8_rows<4>(ST(st), wb, x, out, n, d, nr, rows, r0, acc, form);
        else if (wt == CU_WT_Q5K)
            gemv_kq8_rows<5>(ST(st), wb, x, out, n, d, nr, rows, r0, acc, form);
        else
            gemv_kq8_rows<6>(ST(st), wb, x, out, n, d, nr, rows, r0, acc, form);
    }
    return LAUNCHED();
}

/* The rows of an expert's block in moe_gemv_kq8_kernel: sorted entries i0
 * .. i0 + R - 1, entry i reading activation row er[i] / k (gather) or i
 * and writing output row er[i] (scatter) or i. */
struct Q8Entries {
    const int *er;
    int i0, k, gather, scatter;
    __device__ size_t in(int r) const {
        return gather ? (size_t)(__ldg(er + i0 + r) / k) : (size_t)(i0 + r);
    }
    __device__ size_t out(int r) const {
        return scatter ? (size_t)__ldg(er + i0 + r) : (size_t)(i0 + r);
    }
};

/* cu_moe_gemv on cu_quant_q8 activations (row 5-240): block (z, j tile)
 * runs gemv_kq8_body on expert eid[z]'s weights for its sorted entries z
 * .. z + R - 1 when z starts a group of R of that expert's entries, and
 * returns at once otherwise; so the grid's x is the entries, not the
 * experts (most of which no row picked), and has room for any step. Each
 * entry's result has the bits of cu_gemv_kq8 of its row on its expert's
 * weights, whatever the group. */
template <int R, int WR, int Q, int G>
__global__ void __launch_bounds__(KQ8_WARPS * 32)
moe_gemv_kq8_kernel(const uint8_t *__restrict__ w, size_t stride, const int8_t *__restrict__ xq,
                    float *__restrict__ out, const int *__restrict__ eid,
                    const int *__restrict__ ofs, const int *__restrict__ er, int n, int d, int k,
                    int rows_all, int gather, int scatter) {
    constexpr int RS = R < KQ8_STAGE ? R : KQ8_STAGE;
    __shared__ int4 xs[RS][4][32];
    __shared__ float2 xss[RS][32];
    __shared__ int xsm[RS][32];
    const int z = (int)blockIdx.x, e = __ldg(eid + z), first = __ldg(ofs + e);
    if ((z - first) % R) return;   /* block-uniform: not a group's first entry */
    const int nr = min(R, __ldg(ofs + e + 1) - z);
    const Q8Entries src = { er, z, k, gather, scatter };
    gemv_kq8_body<R, WR, Q, Q8Entries, G>(w + (size_t)e * stride, xq, out, n, d, nr, rows_all,
                                          src, 0, (int)blockIdx.y, xs, xss, xsm);
}

template <int R, int WR, int Q>
static void moe_gemv_kq8_wr(cudaStream_t st, const uint8_t *w, size_t stride, const int8_t *x,
                            float *out, const int *eid, const int *ofs, const int *er, int n,
                            int d, int k, int entries, int rows_all, int gather, int scatter) {
    /* Rows of few super-blocks (an expert's down projection, n its hidden
     * width: Qwen4-35B-A3B's 512 is 2) leave most of a warp's lanes idle at
     * one row a lane group; G groups of lanes then take G WR rows a warp
     * (gemv_kq8_body), with the same bits. */
    const int nb = n / 256, G = R * WR <= 8 && nb <= KQ8_SB / 4 ? 4
                                : R * WR <= 16 && nb <= KQ8_SB / 2 ? 2 : 1;
    const int per = KQ8_WARPS * WR * G;
    const dim3 g((unsigned)entries, (unsigned)((d + per - 1) / per)), b(KQ8_WARPS * 32);
#define MKQ(G)                                                                                 \
    moe_gemv_kq8_kernel<R, WR, Q, G><<<g, b, 0, st>>>(w, stride, x, out, eid, ofs, er, n, d, k, \
                                                      rows_all, gather, scatter)
    /* Only the G that R and WR can take is instantiated (the others' arrays would spill). */
    if (G == 4) MKQ((R * WR <= 8 ? 4 : 1));
    else if (G == 2) MKQ((R * WR <= 16 ? 2 : 1));
    else MKQ(1);
#undef MKQ
}

template <int Q>
static void moe_gemv_kq8_rows(cudaStream_t st, const uint8_t *w, size_t stride, const int8_t *x,
                              float *out, const int *eid, const int *ofs, const int *er, int n,
                              int d, int k, int entries, int rows_all, int gather, int scatter,
                              int form) {
    /* An expert holds at most the step's rows (each row picks it once). An
     * expert with more than 8 entries runs in blocks of 8 of them: at 9 to
     * 512 rows the groups of 16 took longer (Qwen3-Coder-30B-A3B's and
     * Qwen4-35B-A3B's expert shapes, thor RTX PRO 4000: 16 rows 610 against
     * 507 us a layer, 512 rows 4818 against 4121). */
    const int rows = entries / k;
#define MKR(R)                                                                                   \
    if (form == CU_KQ8_NARROW)                                                                   \
        moe_gemv_kq8_wr<R, Kq8Wr<R>::narrow, Q>(st, w, stride, x, out, eid, ofs, er, n, d, k,    \
                                                entries, rows_all, gather, scatter);             \
    else                                                                                         \
        moe_gemv_kq8_wr<R, Kq8Wr<R>::wide, Q>(st, w, stride, x, out, eid, ofs, er, n, d, k,      \
                                              entries, rows_all, gather, scatter)
    if (rows <= 1) { MKR(1); }
    else if (rows <= 2) { MKR(2); }
    else if (rows <= 4) { MKR(4); }
    else { MKR(8); }
#undef MKR
}

extern "C" int cu_moe_gemv_kq8(void *st, const void *w, size_t stride, int wt, const void *xq,
                               float *out, const int *eid, const int *ofs, const int *er, int n,
                               int d, int k, int entries, int rows_all, int gather, int scatter,
                               int form) {
    if ((wt != CU_WT_Q4K && wt != CU_WT_Q5K && wt != CU_WT_Q6K) || n % 256 || k < 1) return -1;
    if (entries <= 0) return 0;
    const uint8_t *wb = (const uint8_t *)w;
    const int8_t *x = (const int8_t *)xq;
    if (wt == CU_WT_Q4K)
        moe_gemv_kq8_rows<4>(ST(st), wb, stride, x, out, eid, ofs, er, n, d, k, entries, rows_all,
                             gather, scatter, form);
    else if (wt == CU_WT_Q5K)
        moe_gemv_kq8_rows<5>(ST(st), wb, stride, x, out, eid, ofs, er, n, d, k, entries, rows_all,
                             gather, scatter, form);
    else
        moe_gemv_kq8_rows<6>(ST(st), wb, stride, x, out, eid, ofs, er, n, d, k, entries, rows_all,
                             gather, scatter, form);
    return LAUNCHED();
}

/* Thread per 16-element chunk of rows [j0, j0 + nrows). */
__global__ void dequant_kernel(const uint8_t *w, int wt, int n, int d, int j0, int nrows, __half *dst) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x, per = (size_t)n / 16;
    if (i >= (size_t)nrows * per) return;
    int j = (int)(i / per), c = (int)(i % per);
    float4 o[4];
    load16(w, wt, n, d, j0 + j, c, o);
    __half2 *p = (__half2 *)(dst + (size_t)j * n + (size_t)c * 16);
    for (int k = 0; k < 4; k++) {
        p[2 * k] = __floats2half2_rn(o[k].x, o[k].y);
        p[2 * k + 1] = __floats2half2_rn(o[k].z, o[k].w);
    }
}

extern "C" int cu_dequant_f16(void *st, const void *w, int wt, int n, int d, int j0, int nrows, void *dst) {
    size_t total = (size_t)nrows * (size_t)(n / 16);
    dequant_kernel<<<(unsigned)((total + 255) / 256), 256, 0, ST(st)>>>((const uint8_t *)w, wt, n, d, j0, nrows,
                                                                       (__half *)dst);
    return LAUNCHED();
}

/* Saturated, as kv_store_kernel's: an activation past F16's range (FFN
 * down inputs of models with outlier channels) would become inf and the
 * GEMM's output NaN. rmsnorm_kernel and act_mul_kernel round their F16
 * outputs with it too, so those have the bits of this kernel's. */
static __device__ __forceinline__ __half half_sat(float v) {
    return __float2half_rn(fminf(fmaxf(v, -65504.0f), 65504.0f));
}

__global__ void f32_to_f16_kernel(const float *x, __half *y, size_t count) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) y[i] = half_sat(x[i]);
}

extern "C" int cu_f32_to_f16(void *st, const float *x, void *dst, size_t count) {
    f32_to_f16_kernel<<<(unsigned)((count + 255) / 256), 256, 0, ST(st)>>>(x, (__half *)dst, count);
    return LAUNCHED();
}

/* oh (NULL: none) takes each output's F16 rounding as well (half_sat);
 * out takes rows [0, rows32) only. A thread has four of its elements in
 * flight at a time (a row is a few loads a thread, each a full memory
 * latency when issued one by one) and sums them in index order, as a
 * one-at-a-time loop does, so the bits are that loop's. x and out may be
 * the same rows: a thread writes only the elements it read. */
__global__ void rmsnorm_kernel(const float *x, const float *w, float *out, __half *oh, int n,
                               int rows32, float eps) {
    const float *xr = x + (size_t)blockIdx.x * n;
    float *o = out + (size_t)blockIdx.x * n;
    const int f32 = (int)blockIdx.x < rows32, B = (int)blockDim.x;
    float ss = 0.0f;
    int i = threadIdx.x;
    for (; i + 3 * B < n; i += 4 * B) {
        const float a = xr[i], b = xr[i + B], c = xr[i + 2 * B], e = xr[i + 3 * B];
        ss += a * a;
        ss += b * b;
        ss += c * c;
        ss += e * e;
    }
    for (; i < n; i += B) ss += xr[i] * xr[i];
    ss = block_sum(ss);
    float sc = 1.0f / sqrtf(ss / (float)n + eps);
    i = threadIdx.x;
    for (; i + 3 * B < n; i += 4 * B) {
        float v[4], g[4];
#pragma unroll
        for (int t = 0; t < 4; t++) {
            v[t] = xr[i + t * B];
            g[t] = w[i + t * B];
        }
#pragma unroll
        for (int t = 0; t < 4; t++) {
            const float y = v[t] * sc * g[t];
            if (f32) o[i + t * B] = y;
            if (oh) oh[(size_t)blockIdx.x * n + i + t * B] = half_sat(y);
        }
    }
    for (; i < n; i += B) {
        const float v = xr[i] * sc * w[i];
        if (f32) o[i] = v;
        if (oh) oh[(size_t)blockIdx.x * n + i] = half_sat(v);
    }
}

extern "C" int cu_rmsnorm(void *st, const float *x, const float *w, float *out, int n, int rows, float eps) {
    rmsnorm_kernel<<<(unsigned)rows, 256, 0, ST(st)>>>(x, w, out, NULL, n, rows, eps);
    return LAUNCHED();
}

extern "C" int cu_rmsnorm_h(void *st, const float *x, const float *w, float *out, void *outh,
                            int n, int rows, int rows32, float eps) {
    rmsnorm_kernel<<<(unsigned)rows, 256, 0, ST(st)>>>(x, w, out, (__half *)outh, n, rows32, eps);
    return LAUNCHED();
}

/* Block per (row, head), q heads then k heads; hd <= 256 threads. */
/* Block (row, head): heads 0 .. nq-1 are q's, then nk of k's, then nv of v's (Gemma 4's V
 * norm, no weight: x / rms, the CPU's rms_norm_unit). A thread takes elements i and
 * i + blockDim.x (hd up to twice the block). */
__global__ void qk_norm_kernel(float *q, float *k, float *vv, const float *qn, const float *kn,
                               int nq, int nk, int nv, int hd, float eps) {
    int r = blockIdx.x, h = blockIdx.y, i = threadIdx.x, i2 = i + (int)blockDim.x;
    int isq = h < nq, isv = h >= nq + nk;
    float *x = isq ? q + ((size_t)r * nq + h) * hd
             : isv ? vv + ((size_t)r * nv + h - nq - nk) * hd
                   : k + ((size_t)r * nk + h - nq) * hd;
    const float *w = isq ? qn : kn;
    float v = i < hd ? x[i] : 0.0f, v2 = i2 < hd ? x[i2] : 0.0f;
    float ss = block_sum(v * v + v2 * v2);
    float inv = 1.0f / sqrtf(ss / (float)hd + eps);
    if (i < hd) x[i] = isv ? v * inv : v / sqrtf(ss / (float)hd + eps) * w[i];
    if (i2 < hd) x[i2] = isv ? v2 * inv : v2 / sqrtf(ss / (float)hd + eps) * w[i2];
}

extern "C" int cu_qk_norm(void *st, float *q, float *k, float *v, const float *qn, const float *kn,
                          int rows, int nq, int nk, int nv, int hd, float eps) {
    int t = hd > 256 ? (hd / 2 + 31) / 32 * 32 : (hd + 31) / 32 * 32;
    if (hd > 512) return -1;
    qk_norm_kernel<<<dim3((unsigned)rows, (unsigned)(nq + nk + nv)), (unsigned)t, 0, ST(st)>>>(
        q, k, v, qn, kn, nq, nk, nv, hd, eps);
    return LAUNCHED();
}

/* x[i] *= s (op 0: Gemma 4's layer_output_scale) or s * tanh(x[i] / s) (op 1: the final
 * soft-cap, forward.c's logits_softcap), n elements. */
__global__ void scale_kernel(float *x, size_t n, int op, float s) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = op == 0 ? x[i] * s : s * tanhf(x[i] / s);
}

extern "C" int cu_scale(void *st, float *x, size_t n, int op, float s) {
    if (n == 0) return 0;
    scale_kernel<<<(unsigned)((n + 255) / 256), 256, 0, ST(st)>>>(x, n, op, s);
    return LAUNCHED();
}

/* LoRA's shrink (row 5-93): block (r, 8 j + b) of 8 warps; warp w takes rank rows
 * k = 8 b + w, k + 64, ... of target j of row r's adapter: t[r][j][k] = A_k . x_r, lanes
 * striding over n and a warp sum. The grid does not depend on the ranks (graph replays). */
__global__ void lora_a_kernel(const float *x, CuLoraGroup g, const int *slot, float *t, int n) {
    const int r = blockIdx.x, j = blockIdx.y / 8, b = blockIdx.y % 8, s = slot[r];
    if (s < 0) return;
    const CuLoraMod e = g.tab[j][s];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const float *xr = x + (size_t)r * n;
    float *tr = t + ((size_t)r * 3 + j) * CU_LORA_KMAX;
    for (int k = 8 * b + w; k < e.rank; k += 64) {
        const __half *a = (const __half *)e.a + (size_t)k * n;
        float acc = 0.0f;
        for (int i = lane; i < n; i += 32) acc += __half2float(a[i]) * xr[i];
        acc = warp_sum(acc);
        if (lane == 0) tr[k] = acc;
    }
}

/* LoRA's expand: a thread per (row, output of the group's targets in turn):
 * y_r[i] += scale * sum_k B^T[k][i] t[r][j][k], B kept transposed ([rank][d]) so a warp's
 * loads are coalesced. */
__global__ void lora_b_kernel(CuLoraGroup g, const int *slot, const float *t) {
    const int r = blockIdx.y, s = slot[r];
    if (s < 0) return;
    int i = blockIdx.x * blockDim.x + threadIdx.x, j = 0;
    while (j < g.nt && i >= g.d[j]) i -= g.d[j++];
    if (j >= g.nt) return;
    const CuLoraMod e = g.tab[j][s];
    if (e.rank == 0) return;
    const int d = g.d[j];
    const __half *bt = (const __half *)e.b;
    const float *tr = t + ((size_t)r * 3 + j) * CU_LORA_KMAX;
    float acc = 0.0f;
    for (int k = 0; k < e.rank; k++) acc += __half2float(bt[(size_t)k * d + i]) * tr[k];
    g.y[j][(size_t)r * d + i] += e.scale * acc;
}

extern "C" int cu_lora(void *st, const float *x, const CuLoraGroup *g, const int *slot, float *t,
                       int n, int rows) {
    if (rows <= 0 || g->nt <= 0) return 0;
    int dsum = 0;
    for (int j = 0; j < g->nt; j++) dsum += g->d[j];
    const dim3 ga((unsigned)rows, (unsigned)(8 * g->nt));
    const dim3 gb((unsigned)((dsum + 255) / 256), (unsigned)rows);
    lora_a_kernel<<<ga, 256, 0, ST(st)>>>(x, *g, slot, t, n);
    lora_b_kernel<<<gb, 256, 0, ST(st)>>>(*g, slot, t);
    return LAUNCHED();
}

/* Steering after a layer, a block per row: steer_apply's two modes, the project mode's
 * dot in double (as the CPU's) over the block, then summed by one thread per warp. */
__global__ void steer_kernel(float *x, const CuSteerRow *sr, int dim, int layer) {
    const CuSteerRow e = sr[blockIdx.x];
    if (!e.v || layer < e.l0 || layer > e.l1 || !e.has[layer]) return;
    const float *d = e.v + (size_t)layer * dim;
    float *y = x + (size_t)blockIdx.x * dim;
    if (e.mode == 0) {
        for (int i = threadIdx.x; i < dim; i += blockDim.x) y[i] += e.scale * d[i];
        return;
    }
    __shared__ double part[256];
    double acc = 0.0;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) acc += (double)d[i] * y[i];
    part[threadIdx.x] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        double s = 0.0;
        for (int k = 0; k < (int)blockDim.x; k++) s += part[k];
        part[0] = s;
    }
    __syncthreads();
    const float c = (float)(e.scale * part[0] * e.inv_norm2[layer]);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) y[i] -= c * d[i];
}

extern "C" int cu_steer(void *st, float *x, const CuSteerRow *sr, int dim, int rows, int layer) {
    if (rows <= 0) return 0;
    steer_kernel<<<(unsigned)rows, 256, 0, ST(st)>>>(x, sr, dim, layer);
    return LAUNCHED();
}

/* theta = freq_scale * (pos * freq[i]), in the CPU's order (math/rope.c). */
/* rope.c's rope_angles for pair i, in its order: YaRN's ramp (rope_yarn_ramp_r) blends the
 * interpolated and extrapolated angles, and both outputs scale by the amplitude. The blend is
 * rounded as the CPU's (no FMA contraction under -std=c99): at 40000 positions a fused angle
 * is an ulp of 40000 rad off, which moved the outputs 4e-4. */
__global__ void rope_kernel(float *q, float *k, const int *pos, const float *freq, int nq, int nk, int hd,
                            CuRope p) {
    int r = blockIdx.x, half_ = p.rot / 2, total = (nq + nk) * half_;
    float fpos = (float)pos[r];
    for (int t = blockIdx.y * blockDim.x + threadIdx.x; t < total; t += blockDim.x * gridDim.y) {
        int h = t / half_, i = t % half_;
        float th_ext = fpos * freq[i], th = p.freq_scale * th_ext, ms = p.attn_factor;
        if (p.ext_factor != 0.0f) {
            float y = ((float)i - p.corr0) / fmaxf(p.corr1 - p.corr0, 0.001f);
            float ramp = (1.0f - fminf(fmaxf(y, 0.0f), 1.0f)) * p.ext_factor;
            th = __fadd_rn(__fmul_rn(th, 1.0f - ramp), __fmul_rn(th_ext, ramp));
            ms *= 1.0f + 0.1f * logf(1.0f / p.freq_scale);
        }
        float c = cosf(th) * ms, s = sinf(th) * ms;
        int a = p.layout == 1 ? i : 2 * i, b = p.layout == 1 ? i + half_ : 2 * i + 1;
        const size_t ks = p.kstride > 0 ? (size_t)p.kstride : (size_t)hd;
        float *v = h < nq ? q + ((size_t)r * nq + h) * hd : k + ((size_t)r * nk + (h - nq)) * ks;
        float v0 = v[a], v1 = v[b];
        v[a] = v0 * c - v1 * s;
        v[b] = v0 * s + v1 * c;
    }
}

extern "C" int cu_rope(void *st, float *q, float *k, const int *pos, const float *freq, int rows, int nq, int nk,
                       int hd, const CuRope *r) {
    /* A row's pairs over several blocks: one block's sines and cosines
     * took 11.5 us a decode row on Gemma 4 31B's 48 heads (sm_120). */
    const int total = (nq + nk) * (r->rot / 2);
    const dim3 g((unsigned)rows, (unsigned)((total + 255) / 256));
    rope_kernel<<<g, 256, 0, ST(st)>>>(q, k, pos, freq, nq, nk, hd, *r);
    return LAUNCHED();
}

__global__ void add_bias_kernel(float *x, const float *b, size_t n, int width) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += b[i % (size_t)width];
}

extern "C" int cu_add_bias(void *st, float *x, const float *b, int rows, int width) {
    size_t n = (size_t)rows * width;
    add_bias_kernel<<<(unsigned)((n + 255) / 256), 256, 0, ST(st)>>>(x, b, n, width);
    return LAUNCHED();
}

/* SiLU as the CPU's tn_silu: x / (1 + exp(-x)); act 3 is moe_experts.c's
 * swiglu_oai. The product goes to g's first n32 elements and, h set, to
 * all n of h as F16 (half_sat). */
__global__ void act_mul_kernel(float *g, const float *u, __half *h, size_t n, size_t n32, int act) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = g[i];
    float v;
    if (act == 3) {
        const float xc = fminf(x, 7.0f), y = fminf(fmaxf(u[i], -7.0f), 7.0f);
        v = xc / (1.0f + expf(-1.702f * xc)) * (y + 1.0f);
    } else if (act == 2) {   /* Gemma's GeGLU: ffn.c's ffn_activate */
        const float c = 0.79788456080286535587989211986876f, a = 0.044715f;
        v = 0.5f * x * (1.0f + tanhf(c * x * (1.0f + a * x * x))) * u[i];
    } else {
        float a = act == 1 ? (x > 0.0f ? x * x : 0.0f) : x / (1.0f + expf(-x));
        v = a * u[i];
    }
    if (i < n32) g[i] = v;
    if (h) h[i] = half_sat(v);
}

extern "C" int cu_act_mul(void *st, float *g, const float *u, size_t n, int act) {
    act_mul_kernel<<<(unsigned)((n + 255) / 256), 256, 0, ST(st)>>>(g, u, NULL, n, n, act);
    return LAUNCHED();
}

extern "C" int cu_act_mul_h(void *st, float *g, const float *u, void *h, size_t n, size_t n32,
                            int act) {
    act_mul_kernel<<<(unsigned)((n + 255) / 256), 256, 0, ST(st)>>>(g, u, (__half *)h, n, n32, act);
    return LAUNCHED();
}

/* ── Routed experts (row 5-18) ─────────────────────────────────────────────
 * The Vulkan module's MoE path (moe_route, moe_sort, moe_mm, moe_combine)
 * on CUDA: a step's rows pick k experts each from the router's logits, the
 * (row, pick) entries are grouped by expert, each expert's gate, up and
 * down run once for every entry that picked it, and the picks' outputs are
 * weighted into the residual in pick order. */

/* Thread per row, as moe_router_select on the CPU: the router bias added to
 * the row's ne logits, softmax (or sigmoid) over them, the top k by
 * probability (the lowest index wins a tie), optionally renormalised to
 * sum 1, then scaled. Gating 2 (GPT-OSS) picks by raw logit and softmaxes
 * the k picks, the largest first, as moe_route.comp. Every step runs in
 * order in one thread: the bit reference of moe_route_kernel
 * (cu_moe_route_ref, for the tests). */
__global__ void moe_route_ref_kernel(const float *logits, const float *bias, const float *esc,
                                     int *pick, float *wgt, int rows, int ne, int k, int gating,
                                     int norm, float scale) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float *L = logits + (size_t)r * ne;
    float mx = -3.402823e38f, z = 0.0f;
    if (gating == 0) {
        for (int e = 0; e < ne; e++) mx = fmaxf(mx, L[e] + (bias ? bias[e] : 0.0f));
        for (int e = 0; e < ne; e++) z += expf(L[e] + (bias ? bias[e] : 0.0f) - mx);
    }
    int sel[CU_MOE_MAXK];
    float sw[CU_MOE_MAXK], sum = 0.0f;
    for (int i = 0; i < k; i++) {
        int best = -1;
        float bv = -3.402823e38f;
        for (int e = 0; e < ne; e++) {
            bool taken = false;
            for (int j = 0; j < i; j++) taken = taken || sel[j] == e;
            const float le = L[e] + (bias ? bias[e] : 0.0f);
            float v = gating == 1   ? 1.0f / (1.0f + expf(-le))
                      : gating == 2 ? le
                                    : expf(le - mx) / z;
            if (!taken && v > bv) { bv = v; best = e; }
        }
        sel[i] = best;
        sw[i] = bv;
        sum += bv;
    }
    if (gating == 2) {
        const float m2 = sw[0];
        sum = 0.0f;
        for (int i = 0; i < k; i++) { sw[i] = expf(sw[i] - m2); sum += sw[i]; }
        for (int i = 0; i < k; i++) sw[i] /= sum;
        sum = 0.0f;
        for (int i = 0; i < k; i++) sum += sw[i];
    }
    sum = norm ? fmaxf(sum, 6.103515625e-5f) : 1.0f;
    float sc = scale != 0.0f ? scale : 1.0f;
    for (int i = 0; i < k; i++) {
        float wi = sw[i] / sum * sc;
        if (esc && sel[i] >= 0) wi *= esc[sel[i]];
        pick[(size_t)r * k + i] = sel[i];
        wgt[(size_t)r * k + i] = wi;
    }
}

/* Warp per row: moe_route_ref_kernel's picks and weights, bit for bit, in
 * about 3 us where one thread a row took about 200 us for 128 experts and
 * top 8 (RTX PRO 4000, row 5-240). Lane l holds the row's experts l, l +
 * 32, ... (NJ of them, ne <= 32 NJ): their biased logits, then their
 * probabilities, each computed once with the reference's expressions. The
 * softmax's max is a warp max (exact in any order); its sum adds the
 * experts in expert order, as the reference does, since a tree sum would
 * round differently. Each of the k picks is a warp argmax over the
 * probabilities not yet taken, the lowest index winning a tie, as the
 * reference's strict > scan. The picks are made on the probabilities, not
 * on the logits: two logits a few ulps apart can round to one probability,
 * and then the reference takes the lower index. Lane i keeps pick i, so
 * GPT-OSS's softmax of the picks and the weights' sums run over lanes in
 * pick order, the reference's order. */
/* Group-limited routing over a warp's keys (lane + 32 j holds expert e's in key[j]): each
 * group of ne / n_grp consecutive experts scores its two best keys (its one key for groups of
 * one), the n_grp_used best groups (higher score, then lower index: top_k_select's order) stay
 * and every other expert's key becomes -FLT_MAX: moe_router.c's mask_expert_groups. The keys
 * meet in shared memory, a row of it per warp (the kernel's four rows a block). */
template <int NJ>
static __device__ void route_mask_groups(float *key, int lane, int ne, int n_grp, int n_grp_used) {
    __shared__ float ks[4][CU_MOE_MAXE];
    __shared__ float gs[4][CU_MOE_MAXG];
    __shared__ unsigned char keep[4][CU_MOE_MAXG];
    const int wr = threadIdx.x >> 5, per = ne / n_grp;
#pragma unroll
    for (int j = 0; j < NJ; j++)
        if (lane + 32 * j < ne) ks[wr][lane + 32 * j] = key[j];
    __syncwarp();
    for (int g = lane; g < n_grp; g += 32) {
        float a = -3.402823e38f, b = -3.402823e38f;
        for (int i = 0; i < per; i++) {
            const float x = ks[wr][g * per + i];
            if (x > a) { b = a; a = x; } else if (x > b) b = x;
        }
        gs[wr][g] = per > 1 ? a + b : a;
    }
    __syncwarp();
    for (int g = lane; g < n_grp; g += 32) {
        int rank = 0;
        for (int f = 0; f < n_grp; f++)
            rank += gs[wr][f] > gs[wr][g] || (gs[wr][f] == gs[wr][g] && f < g);
        keep[wr][g] = rank < n_grp_used && gs[wr][g] > -3.402823e38f;
    }
    __syncwarp();
#pragma unroll
    for (int j = 0; j < NJ; j++)
        if (lane + 32 * j < ne && !keep[wr][(lane + 32 * j) / per]) key[j] = -3.402823e38f;
    __syncwarp();
}

template <int NJ>
__global__ void __launch_bounds__(128)
moe_route_kernel(const float *logits, const float *bias, const float *esc, int *pick, float *wgt,
                 int rows, int ne, int k, int gating, int norm, float scale, const float *sel,
                 int n_grp, int n_grp_used) {
    const int lane = threadIdx.x & 31, r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;
    const float *L = logits + (size_t)r * ne;
    float v[NJ];
#pragma unroll
    for (int j = 0; j < NJ; j++) {
        const int e = lane + 32 * j;
        v[j] = e < ne ? L[e] + (bias ? bias[e] : 0.0f) : 0.0f;
    }

    /* The probabilities in place of the logits. */
    if (gating == 0) {
        float mx = -3.402823e38f, z = 0.0f;
#pragma unroll
        for (int j = 0; j < NJ; j++)
            if (lane + 32 * j < ne) mx = fmaxf(mx, v[j]);
        mx = warp_max(mx);
#pragma unroll
        for (int j = 0; j < NJ; j++) {
            if (lane + 32 * j < ne) v[j] = expf(v[j] - mx);
#pragma unroll
            for (int l = 0; l < 32; l++) {
                const float t = CU_SHFL(v[j], l);
                if (32 * j + l < ne) z += t;
            }
        }
#pragma unroll
        for (int j = 0; j < NJ; j++)
            if (lane + 32 * j < ne) v[j] = v[j] / z;
    } else if (gating == 1) {
#pragma unroll
        for (int j = 0; j < NJ; j++)
            if (lane + 32 * j < ne) v[j] = 1.0f / (1.0f + expf(-v[j]));
    }

    /* DeepSeek-V3 (2026-12-21): the picks rank by the probability plus a selection-only bias
     * (sel; NULL: none) within the n_grp_used best of n_grp groups of consecutive experts
     * (a group scores its two best keys, moe_router.c's mask_expert_groups); the weights
     * stay the probabilities. A masked expert's key is -FLT_MAX: never picked. */
    float key[NJ];
#pragma unroll
    for (int j = 0; j < NJ; j++)
        key[j] = v[j] + (sel && lane + 32 * j < ne ? sel[lane + 32 * j] : 0.0f);
    if (n_grp > 1 && n_grp_used > 0 && n_grp_used < n_grp && ne % n_grp == 0)
        route_mask_groups<NJ>(key, lane, ne, n_grp, n_grp_used);
    /* The k picks: each lane's best free expert by key, then the warp's. Every
     * lane ends a pass with the same winner: the comparison is a total
     * order. */
    unsigned taken = 0;
    int mine = -1;
    float mw = 0.0f, top = 0.0f, sum = 0.0f;
    for (int i = 0; i < k; i++) {
        int best = -1;
        float bk = -3.402823e38f, bv = -3.402823e38f;
#pragma unroll
        for (int j = 0; j < NJ; j++)
            if (lane + 32 * j < ne && !(taken >> j & 1u) && key[j] > bk) {
                bk = key[j];
                bv = v[j];
                best = lane + 32 * j;
            }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ok = CU_SHFL_XOR(bk, o), ov = CU_SHFL_XOR(bv, o);
            const int ob = CU_SHFL_XOR(best, o);
            if (ok > bk || (ok == bk && ob < best)) { bk = ok; bv = ov; best = ob; }
        }
        if (best < 0) bv = -3.402823e38f;   /* no expert left: the reference's -FLT_MAX */
        if (best >= 0 && (best & 31) == lane) taken |= 1u << (best >> 5);
        if (lane == i) { mine = best; mw = bv; }
        if (i == 0) top = bv;
        sum += bv;
    }
    if (gating == 2) {
        const float e = lane < k ? expf(mw - top) : 0.0f;
        sum = 0.0f;
        for (int i = 0; i < k; i++) sum += CU_SHFL(e, i);
        mw = e / sum;
        sum = 0.0f;
        for (int i = 0; i < k; i++) sum += CU_SHFL(mw, i);
    }
    sum = norm ? fmaxf(sum, 6.103515625e-5f) : 1.0f;
    const float sc = scale != 0.0f ? scale : 1.0f;
    if (lane < k) {
        float wi = mw / sum * sc;
        if (esc && mine >= 0) wi *= esc[mine];
        pick[(size_t)r * k + lane] = mine;
        wgt[(size_t)r * k + lane] = wi;
    }
}

/* One block: entries r * k + c grouped by expert, in expert order and in
 * entry order within an expert (so the result does not depend on the
 * schedule): sorted entry i has expert eid[i] and entry er[i]; ofs[e] ..
 * ofs[e + 1] are expert e's. A counting sort over at most CU_MOE_MAXE
 * experts, its scan and scatter in one thread (E is a step's rows x k). */
__global__ void moe_sort_kernel(const int *pick, int *eid, int *er, int *ofs, int E, int ne) {
    __shared__ int cnt[CU_MOE_MAXE + 1];
    for (int e = threadIdx.x; e <= ne; e += blockDim.x) cnt[e] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < E; i += blockDim.x) atomicAdd(&cnt[pick[i] + 1], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int e = 0; e < ne; e++) cnt[e + 1] += cnt[e];
        for (int e = 0; e <= ne; e++) ofs[e] = cnt[e];
        for (int i = 0; i < E; i++) {
            int e = pick[i], at = cnt[e]++;
            eid[at] = e;
            er[at] = i;
        }
    }
}

/* The expert GEMV over sorted entries: block (j tile, expert e) runs the
 * entries ofs[e] .. ofs[e + 1] through expert e's weights (at w + e *
 * stride, the GEMV's device layout), as gemv_kernel does a step: its
 * GEMV_WARPS warps own MOE_WR weight rows each, and MOE_R entries at a
 * time have their rows staged a 32-chunk tile at a time in shared memory,
 * so each weight chunk is read once for them and each staged chunk serves
 * every warp. in: entry i's row is in[gather ? er[i] / k : i]; out: row
 * (scatter ? er[i] : i). Each output is its lane's chunks in order, then
 * warp_sum, so an entry's result does not depend on the other entries of
 * its expert, how many there are, or MOE_R and MOE_WR. */
template <int MOE_R, int MOE_WR>
__global__ void __launch_bounds__(GEMV_WARPS * 32)
moe_gemv_kernel(const uint8_t *__restrict__ w, size_t stride, int wt,
                const float *__restrict__ in, float *__restrict__ out,
                const int *__restrict__ ofs, const int *__restrict__ er, int n, int d, int k,
                int gather, int scatter) {
    __shared__ float4 xs[MOE_R][4][GEMV_KT];
    __shared__ int rows_of[MOE_R];
    int lane = threadIdx.x & 31, e = blockIdx.y;
    int j0 = (blockIdx.x * GEMV_WARPS + (threadIdx.x >> 5)) * MOE_WR;
    const uint8_t *we = w + (size_t)e * stride;
    const int i0 = ofs[e], i1 = ofs[e + 1], nc = n / 16;
    for (int b = i0; b < i1; b += MOE_R) {
        const int nr = min(MOE_R, i1 - b);
        __syncthreads();   /* the previous entries' tiles and rows_of are read */
        const int t = (int)threadIdx.x;
        if (t < MOE_R) rows_of[t] = gather ? er[b + (t < nr ? t : 0)] / k : b + (t < nr ? t : 0);
        float s[MOE_WR][MOE_R];
#pragma unroll
        for (int q = 0; q < MOE_WR; q++)
#pragma unroll
            for (int r = 0; r < MOE_R; r++) s[q][r] = 0.0f;
        for (int c0 = 0; c0 < nc; c0 += GEMV_KT) {
            const int kn = min(GEMV_KT, nc - c0), c = c0 + (lane < kn ? lane : 0);
            float4 wv[MOE_WR][4];
#pragma unroll
            for (int q = 0; q < MOE_WR; q++) load16(we, wt, n, d, min(j0 + q, d - 1), c, wv[q]);
            __syncthreads();   /* rows_of written; the previous tile read */
            for (int t = threadIdx.x; t < MOE_R * GEMV_KT * 4; t += blockDim.x) {
                int r = t / (GEMV_KT * 4), cc = (t / 4) % GEMV_KT, qq = t % 4;
                float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (r < nr && cc < kn) {
                    const float *src = in + (size_t)rows_of[r] * n + (size_t)(c0 + cc) * 16;
                    v = *(const float4 *)(src + qq * 4);
                }
                xs[r][qq][cc] = v;
            }
            __syncthreads();
            if (lane >= kn) continue;
#pragma unroll
            for (int r = 0; r < MOE_R; r++) {
                if (r >= nr) continue;
                float4 x0 = xs[r][0][lane], x1 = xs[r][1][lane];
                float4 x2 = xs[r][2][lane], x3 = xs[r][3][lane];
#pragma unroll
                for (int q = 0; q < MOE_WR; q++) s[q][r] += dot16(wv[q], x0, x1, x2, x3);
            }
        }
#pragma unroll
        for (int q = 0; q < MOE_WR; q++)
#pragma unroll
            for (int r = 0; r < MOE_R; r++) {
                float v = warp_sum(s[q][r]);
                if (((q * MOE_R + r) & 31) == lane && r < nr && j0 + q < d) {
                    int i = b + r;
                    out[(size_t)(scatter ? er[i] : i) * d + j0 + q] = v;
                }
            }
    }
}

/* x[r][j] += sum over c < k of wgt[r][c] y[r k + c][j], in pick order (set: x = the sum). */
__global__ void moe_combine_kernel(float *x, const float *y, const float *wgt, const float *sy,
                                   const float *sg, int rows, int dim, int k, int set) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)rows * dim) return;
    int r = (int)(t / dim), j = (int)(t % dim);
    float s = set ? 0.0f : x[t];
    for (int c = 0; c < k; c++) s += wgt[(size_t)r * k + c] * y[((size_t)r * k + c) * dim + j];
    /* The shared expert after the routed picks (moe_ffn.c's order), times sigmoid of its
     * gate's logit where the layer has one (Qwen2-MoE). */
    if (sy) s += (sg ? 1.0f / (1.0f + expf(-sg[r])) : 1.0f) * sy[t];
    x[t] = s;
}

extern "C" int cu_moe_route(void *st, const float *logits, const float *bias, const float *esc,
                            int *pick, float *wgt, int rows, int ne, int k, int gating, int norm,
                            float scale, const float *sel, int n_grp, int n_grp_used) {
    if (k < 1 || k > CU_MOE_MAXK || ne < k || ne > CU_MOE_MAXE || n_grp > CU_MOE_MAXG) return -1;
    /* Four rows a block, a lane's experts the fewest that cover ne. */
    const unsigned g = (unsigned)((rows + 3) / 4);
#define ROUTE(NJ)                                                                       \
    moe_route_kernel<NJ><<<g, 128, 0, ST(st)>>>(logits, bias, esc, pick, wgt, rows, ne, k,     \
                                                gating, norm, scale, sel, n_grp, n_grp_used)
    if (ne <= 32) ROUTE(1);
    else if (ne <= 64) ROUTE(2);
    else if (ne <= 128) ROUTE(4);
    else if (ne <= 256) ROUTE(8);
    else ROUTE(16);
#undef ROUTE
    return LAUNCHED();
}

extern "C" int cu_moe_route_ref(void *st, const float *logits, const float *bias,
                                const float *esc, int *pick, float *wgt, int rows, int ne, int k,
                                int gating, int norm, float scale) {
    if (k < 1 || k > CU_MOE_MAXK || ne < k || ne > CU_MOE_MAXE) return -1;
    unsigned g = (unsigned)((rows + 127) / 128);
    moe_route_ref_kernel<<<g, 128, 0, ST(st)>>>(logits, bias, esc, pick, wgt, rows, ne, k, gating,
                                                norm, scale);
    return LAUNCHED();
}

/* Thread per element of the entries' rows, as moe_bias.comp. */
__global__ void moe_bias_kernel(float *out, const float *b, const int *eid, const int *er,
                                int entries, int d, int scatter) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)entries * d) return;
    const int i = (int)(t / d), j = (int)(t % d);
    const int o = scatter ? er[i] : i;
    out[(size_t)o * d + j] += b[(size_t)eid[i] * d + j];
}

extern "C" int cu_moe_bias(void *st, float *out, const float *b, const int *eid, const int *er,
                           int entries, int d, int scatter) {
    const size_t n = (size_t)entries * d;
    if (n == 0) return 0;
    moe_bias_kernel<<<(unsigned)((n + 255) / 256), 256, 0, ST(st)>>>(out, b, eid, er, entries, d,
                                                                     scatter);
    return LAUNCHED();
}

extern "C" int cu_moe_sort(void *st, const int *pick, int *eid, int *er, int *ofs, int entries,
                           int ne) {
    if (ne > CU_MOE_MAXE) return -1;
    moe_sort_kernel<<<1, 256, 0, ST(st)>>>(pick, eid, er, ofs, entries, ne);
    return LAUNCHED();
}

extern "C" int cu_moe_gemv(void *st, const void *w, size_t stride, int wt, const float *in,
                           float *out, const int *ofs, const int *er, int n, int d, int ne, int k,
                           int entries, int gather, int scatter) {
    /* An expert holds at most the step's rows (each row picks it once), so
     * R covers a step's entries for an expert in one pass up to 16 rows. */
    const int rows = entries / k;
    const uint8_t *wb = (const uint8_t *)w;
    dim3 b(GEMV_WARPS * 32);
#define MOE_LAUNCH(R, WR)                                                                  \
    moe_gemv_kernel<R, WR><<<dim3((unsigned)((d + GEMV_WARPS * WR - 1) / (GEMV_WARPS * WR)), \
                                  (unsigned)ne),                                           \
                             b, 0, ST(st)>>>(wb, stride, wt, in, out, ofs, er, n, d, k, gather,   \
                                             scatter)
    /* T4 sweep, Qwen3-0.9B-A0.6B Q4_K_M (2026-12-03): weight rows a warp by rows. */
    if (rows <= 1) MOE_LAUNCH(1, 1);
    else if (rows <= 2) MOE_LAUNCH(2, 1);
    else if (rows <= 4) MOE_LAUNCH(4, 4);
    else if (rows <= 8) MOE_LAUNCH(8, 2);
    else MOE_LAUNCH(16, 4);
#undef MOE_LAUNCH
    return LAUNCHED();
}

extern "C" int cu_moe_combine(void *st, float *x, const float *y, const float *wgt,
                              const float *sy, const float *sg, int rows, int dim, int k,
                              int set) {
    size_t t = (size_t)rows * dim;
    moe_combine_kernel<<<(unsigned)((t + 255) / 256), 256, 0, ST(st)>>>(x, y, wgt, sy, sg, rows,
                                                                         dim, k, set);
    return LAUNCHED();
}

/* KV blocks (docs/design/gpu-paged-kv.md): position t of row r's sequence is in block
 * tbl[r + tbl[r] + t / CU_KV_BS] (cu_model.c stage_tables), at t % CU_KV_BS in it; head h of
 * the layer whose KV starts kv_ofs elements into a position keeps [CU_KV_BS][hd] there. The
 * element offset of (t, dim 0) of that head, in kc / vc (8-bit scales at offset / 32). */
/* Row r's table entries (block ids by position / CU_KV_BS). */
static __device__ __forceinline__ const int *row_table(const int *tbl, int r) {
    return tbl + r + tbl[r];
}

/* kv_at with the row's entries (row_table) and the head's offset in a block, head0 =
 * (kv_ofs + h x hd) x CU_KV_BS, already found: what a kernel's loop over positions takes. */
static __device__ __forceinline__ size_t kv_pos(const int *rt, int t, size_t blk_elems,
                                                size_t head0, int hd) {
    return (size_t)rt[t / CU_KV_BS] * blk_elems + head0 + (size_t)(t % CU_KV_BS) * hd;
}

/* The offsets of a head in the two blocks of the 32-position tile at t0 (a multiple of
 * CU_KV_BS), kv_pos's base for its positions t0.. and t0 + CU_KV_BS..; a block past t_end is
 * not looked up (its entry may not be written), and gets lo. */
static __device__ __forceinline__ void tile_blocks(const int *rt, int t0, int t_end,
                                                   size_t blk_elems, size_t head0, size_t &lo,
                                                   size_t &hi) {
    if (t0 >= t_end) return;
    lo = (size_t)rt[t0 / CU_KV_BS] * blk_elems + head0;
    hi = t0 + CU_KV_BS < t_end ? (size_t)rt[t0 / CU_KV_BS + 1] * blk_elems + head0 : lo;
}

static __device__ __forceinline__ size_t kv_at(const int *tbl, int r, int t, int pos_elems,
                                                int kv_ofs, int h, int hd) {
    const int b = tbl[r + tbl[r] + t / CU_KV_BS];
    return ((size_t)b * pos_elems + kv_ofs + (size_t)h * hd) * CU_KV_BS +
           (size_t)(t % CU_KV_BS) * hd;
}

/* Saturated to the F16 range: an inf in the cache would turn every later
 * softmax over it into NaN. */
__global__ void kv_store_kernel(const float *k, const float *v, __half *kc, __half *vc, const int *pos,
                                const int *tbl, int nk, int hd, int max_seq, int kv_ofs,
                                int pos_elems) {
    int r = blockIdx.x, total = nk * hd;
    (void)max_seq;
    for (int t = threadIdx.x; t < total; t += blockDim.x) {
        int h = t / hd, e = t % hd;
        size_t o = kv_at(tbl, r, pos[r], pos_elems, kv_ofs, h, hd) + e;
        kc[o] = __float2half_rn(fminf(fmaxf(k[(size_t)r * total + t], -65504.0f), 65504.0f));
        if (vc)   /* none for absorbed MLA, whose one row is K and V (record_mla) */
            vc[o] = __float2half_rn(fminf(fmaxf(v[(size_t)r * total + t], -65504.0f), 65504.0f));
    }
}

/* One block of 32 elements of x as 8-bit codes at q and their F16 scale at
 * *sc: amax / 127, raised to F16's smallest normal 2^-14 where it is below,
 * codes x / scale rounded half to even and clamped to +-127 (the Vulkan
 * module's kv_store.comp, so both devices hold the same codes; Mesa ANV
 * stores F16 subnormals as 0). A lane per element; the warp finds the
 * block's amax. */
static __device__ __forceinline__ void q8_block(const float *x, int8_t *q, __half *sc, int lane) {
    const float min_scale = 6.103515625e-05f;   /* 2^-14 */
    float a = x[lane], amax = warp_max(fabsf(a));
    float id = amax > 0.0f ? 127.0f / amax : 0.0f;
    if (amax > 0.0f && amax < 127.0f * min_scale) id = 1.0f / min_scale;
    q[lane] = (int8_t)fminf(fmaxf(rintf(a * id), -127.0f), 127.0f);
    if (lane == 0)
        *sc = __float2half_rn(amax > 0.0f && amax < 127.0f * min_scale
                                  ? min_scale : fminf(amax / 127.0f, 65504.0f));
}

/* The 8-bit cache: a warp per 32-element block of a (row, KV head),
 * K's and V's codes at the F16 cache's element offsets, their scales at
 * offset / 32. */
__global__ void kv_store_q8_kernel(const float *k, const float *v, int8_t *kc, int8_t *vc,
                                   __half *ks, __half *vs, const int *pos, const int *tbl, int nk,
                                   int hd, int max_seq, int kv_ofs, int pos_elems) {
    int r = blockIdx.x, lane = threadIdx.x & 31, total = nk * hd;
    (void)max_seq;
    for (int b = threadIdx.x >> 5; b < total / 32; b += blockDim.x >> 5) {
        int h = b * 32 / hd, e = b * 32 % hd;
        size_t o = kv_at(tbl, r, pos[r], pos_elems, kv_ofs, h, hd) + e;
        q8_block(k + (size_t)r * total + (size_t)b * 32, kc + o, ks + o / 32, lane);
        q8_block(v + (size_t)r * total + (size_t)b * 32, vc + o, vs + o / 32, lane);
    }
}

extern "C" int cu_kv_store(void *st, const float *k, const float *v, void *kc, void *vc,
                           const CuKvScales *sc, const int *pos, const int *tbl, int rows, int nk,
                           int hd, int max_seq, int kv_ofs, int pos_elems) {
    if (sc) {
        if (hd % 32) return -1;
        kv_store_q8_kernel<<<(unsigned)rows, 256, 0, ST(st)>>>(
            k, v, (int8_t *)kc, (int8_t *)vc, (__half *)sc->k, (__half *)sc->v, pos, tbl, nk, hd,
            max_seq, kv_ofs, pos_elems);
        return LAUNCHED();
    }
    kv_store_kernel<<<(unsigned)rows, 256, 0, ST(st)>>>(k, v, (__half *)kc, (__half *)vc, pos, tbl,
                                                        nk, hd, max_seq, kv_ofs, pos_elems);
    return LAUNCHED();
}

/* Eight cache elements at element offset o as floats: F16 (a uint4), or
 * 8-bit codes (a uint2) times the scale of their 32-element block. */
template <bool Q8>
static __device__ __forceinline__ void kv_load8(const void *c, const __half *s, size_t o, float4 &a,
                                                float4 &b) {
    if (Q8) {
        uint2 u = __ldg((const uint2 *)((const int8_t *)c + o));
        float f = __half2float(__ldg(s + o / 32));
        float4 x = i8x4(u.x), y = i8x4(u.y);
        a = make_float4(x.x * f, x.y * f, x.z * f, x.w * f);
        b = make_float4(y.x * f, y.y * f, y.z * f, y.w * f);
    } else {
        uint4 u = __ldg((const uint4 *)((const __half *)c + o));
        a = h2x2(u.x, u.y);
        b = h2x2(u.z, u.w);
    }
}

/*
 * Attention, one block per (row, KV head, split): the block's warps take
 * tiles of 32 positions in turn, lane l scoring position t0 + l against
 * every query head of the group (K read once per group), with an online
 * softmax per warp. For the values a lane owns 8 dims (chunk dc of the
 * row) of every PG-th position of the tile (position group pg), so each
 * of its loads is 16 contiguous bytes and independent of the others; the
 * position groups' sums meet in shuffles at the end.
 * The warps meet in shared memory at the end. With partials (part not
 * NULL) split s takes positions [s chunk, (s + 1) chunk) and writes (acc,
 * max, sum) partials that attn_reduce_kernel combines; a split past the
 * row's context writes an empty partial, which adds exact zeros. So a
 * row's result depends on its context and chunk only, not on n_split (the
 * other rows): batch invariant. Without partials the block writes the
 * output itself, which rounds otherwise.
 */
#define ATTN_WARPS 4
#define NEG_BIG (-1e30f)

template <int HD, int GM, bool Q8>
__global__ void __launch_bounds__(ATTN_WARPS * 32)
attn_kernel(const float *__restrict__ q, const void *__restrict__ kc, const void *__restrict__ vc,
            const __half *__restrict__ ksc, const __half *__restrict__ vsc,
            const int *__restrict__ pos, const int *__restrict__ tbl, float *__restrict__ out,
            float *__restrict__ part, int nq, int nk, int max_seq, int kv_ofs, int pos_elems,
            float scale, int n_split, int chunk, const int *__restrict__ rowmap, CuAttnOpt opt) {
    /* 16-byte chunks per row; lanes per row (a lane takes NC chunks of a row: 2 at 512 wide,
     * else 1); position groups. */
    constexpr int CPR = HD / 8, LPC = CPR < 32 ? CPR : 32, NC = CPR / LPC, PG = 32 / LPC;
    /* The warps' sums meet GW query heads at a time: all of them up to 256 wide, one at 512
     * (8 heads x 4 warps x 512 floats is 64 KiB, past the 48 KiB of static shared memory). */
    constexpr int GW = HD > 256 ? 1 : GM;
    __shared__ float qs[GM][HD];
    __shared__ float wm[ATTN_WARPS][GM], wl[ATTN_WARPS][GM];
    __shared__ float wacc[ATTN_WARPS][GW][HD];
    int r = rowmap ? rowmap[blockIdx.x] : (int)blockIdx.x, kvh = blockIdx.y, sp = blockIdx.z;
    int G = nq / nk, lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    int n_ctx = pos[r] + 1;
    /* A sliding layer reads [t_lo, n_ctx); a split's chunks stay at multiples of chunk, so a
     * chunk wholly before the window is as empty as one past the context. */
    int t_lo = opt.window > 0 && n_ctx > opt.window ? n_ctx - opt.window : 0;
    int t_beg = part ? sp * chunk : 0, t_end = part ? min(n_ctx, t_beg + chunk) : n_ctx;
    t_beg = max(t_beg, t_lo);
    if (t_beg >= t_end) {   /* outside the row's window: an empty partial (block-uniform) */
        for (int i = threadIdx.x; i < G * HD; i += blockDim.x) {
            float *pp = part + (((size_t)blockIdx.x * nq + kvh * G + i / HD) * n_split + sp) * (HD + 2);
            pp[i % HD] = 0.0f;
            if (i % HD == 0) { pp[HD] = NEG_BIG; pp[HD + 1] = 0.0f; }
        }
        return;
    }
    /* The row's table entries and the head's place in a block, read and computed once, before
     * the queries are staged so that the table reads overlap that. A tile that starts on a block
     * boundary (every tile, unless a sliding window moves t_beg) covers two whole blocks: their
     * ids are read once a tile, a tile ahead, and every K and V offset in it is arithmetic on
     * them, as in one contiguous region. */
    static_assert(2 * CU_KV_BS == 32, "a tile is two blocks");
    const int *rt = row_table(tbl, r);
    const size_t blk_elems = (size_t)pos_elems * CU_KV_BS;
    const size_t head0 = ((size_t)kv_ofs + (size_t)kvh * HD) * CU_KV_BS;
    const bool whole = t_beg % CU_KV_BS == 0;
    size_t nlo = 0, nhi = 0;   /* the next tile's offsets of the head in its two blocks */
    if (whole) tile_blocks(rt, t_beg + wi * 32, t_end, blk_elems, head0, nlo, nhi);
    for (int i = threadIdx.x; i < GM * HD; i += blockDim.x) {
        int g = i / HD;
        qs[g][i % HD] = g < G ? q[((size_t)r * nq + kvh * G + g) * HD + i % HD] * scale : 0.0f;
    }
    __syncthreads();
    (void)max_seq;
    int pg = lane / LPC, dc = lane % LPC;
    float m[GM], l[GM], acc[GM][8 * NC];
#pragma unroll
    for (int g = 0; g < GM; g++) {
        m[g] = NEG_BIG; l[g] = 0.0f;
#pragma unroll
        for (int e = 0; e < 8 * NC; e++) acc[g][e] = 0.0f;
    }
    for (int t0 = t_beg + wi * 32; t0 < t_end; t0 += ATTN_WARPS * 32) {
        CU_NO_HOIST();   /* qs stays in shared memory */
        int t = t0 + lane, valid = t < t_end;
        const size_t blo = nlo, bhi = nhi;
        if (whole) tile_blocks(rt, t0 + ATTN_WARPS * 32, t_end, blk_elems, head0, nlo, nhi);
        float sc[GM];
#pragma unroll
        for (int g = 0; g < GM; g++) sc[g] = 0.0f;
        if (valid) {
            const size_t kr = whole ? (lane < CU_KV_BS ? blo : bhi) + (size_t)(lane % CU_KV_BS) * HD
                                    : kv_pos(rt, t, blk_elems, head0, HD);
#pragma unroll 8
            for (int c = 0; c < HD / 8; c++) {
                float4 a, b;
                kv_load8<Q8>(kc, ksc, kr + c * 8, a, b);
#pragma unroll
                for (int g = 0; g < GM; g++) {
                    if (g < G) {
                        const float *qq = &qs[g][c * 8];
                        sc[g] += a.x * qq[0] + a.y * qq[1] + a.z * qq[2] + a.w * qq[3] +
                                 b.x * qq[4] + b.y * qq[5] + b.z * qq[6] + b.w * qq[7];
                    }
                }
            }
            /* Gemma 2's soft-cap after the scale (q was scaled): qwen3moe_attention.c's order. */
            if (opt.softcap > 0.0f)
#pragma unroll
                for (int g = 0; g < GM; g++) sc[g] = opt.softcap * tanhf(sc[g] / opt.softcap);
        }
        float p[GM];
#pragma unroll
        for (int g = 0; g < GM; g++) {
            if (g >= G) continue;
            float s = valid ? sc[g] : NEG_BIG;
            float mn = fmaxf(m[g], warp_max(s));
            float corr = expf(m[g] - mn);
            p[g] = valid ? expf(s - mn) : 0.0f;
            l[g] = l[g] * corr + warp_sum(p[g]);
            m[g] = mn;
#pragma unroll
            for (int e = 0; e < 8 * NC; e++) acc[g][e] *= corr;
        }
        /* Positions past the tile's end hold whatever the cache held (never
         * written: maybe NaN), so they are not loaded: 0 * NaN is NaN. The
         * loads are issued together before their use: raw codes (and
         * scales) for the 8-bit cache, raw halves for the F16 one. */
        /* Load i: position group pg's position i / NC of the tile, chunk i % NC of the lane. */
        constexpr int NL = 32 / PG * NC;   /* loads per lane: the tile's 32 / PG positions x NC */
        uint4 vv[NL];
        float vf[NL];
#pragma unroll
        for (int i = 0; i < NL; i++) {
            /* PG divides CU_KV_BS, so the block half (hi) is a constant of the unrolled i. */
            const int j = PG * (i / NC), hi = j >= CU_KV_BS;
            int t = t0 + pg + j;
            size_t o = whole ? (hi ? bhi : blo) + (size_t)(pg + j - hi * CU_KV_BS) * HD
                             : (t < t_end ? kv_pos(rt, t, blk_elems, head0, HD) : 0);
            o += (dc + LPC * (i % NC)) * 8;
            vv[i] = make_uint4(0, 0, 0, 0);
            vf[i] = 0.0f;
            if (t < t_end) {
                if (Q8) {
                    uint2 u = __ldg((const uint2 *)((const int8_t *)vc + o));
                    vv[i].x = u.x; vv[i].y = u.y;
                    vf[i] = __half2float(__ldg(vsc + o / 32));
                } else {
                    vv[i] = __ldg((const uint4 *)((const __half *)vc + o));
                }
            }
        }
#pragma unroll
        for (int i = 0; i < NL; i++) {
            float4 a, b;
            if (Q8) {
                float4 x = i8x4(vv[i].x), y = i8x4(vv[i].y);
                a = make_float4(x.x * vf[i], x.y * vf[i], x.z * vf[i], x.w * vf[i]);
                b = make_float4(y.x * vf[i], y.y * vf[i], y.z * vf[i], y.w * vf[i]);
            } else {
                a = h2x2(vv[i].x, vv[i].y);
                b = h2x2(vv[i].z, vv[i].w);
            }
            const int c8 = 8 * (i % NC);
#pragma unroll
            for (int g = 0; g < GM; g++) {
                if (g >= G) continue;
                float pi = CU_SHFL(p[g], pg + PG * (i / NC));
                float *ac = &acc[g][c8];
                ac[0] += pi * a.x; ac[1] += pi * a.y; ac[2] += pi * a.z; ac[3] += pi * a.w;
                ac[4] += pi * b.x; ac[5] += pi * b.y; ac[6] += pi * b.z; ac[7] += pi * b.w;
            }
        }
    }
    /* The position groups' sums: lanes dc, dc + LPC, ... hold dims (dc + LPC j) * 8 .. + 7. */
#pragma unroll
    for (int o = LPC; o < 32; o <<= 1)
#pragma unroll
        for (int g = 0; g < GM; g++)
#pragma unroll
            for (int e = 0; e < 8 * NC; e++) acc[g][e] += CU_SHFL_XOR(acc[g][e], o);
    if (lane == 0)
        for (int g = 0; g < GM; g++) { wm[wi][g] = m[g]; wl[wi][g] = l[g]; }
    /* Unrolled, so g0 is a constant and acc stays in registers; one pass up to 256 wide. */
#pragma unroll
    for (int g0 = 0; g0 < GM; g0 += GW) {
    if (g0 >= G) break;            /* G is the block's own: every thread leaves together */
    if (g0 > 0) __syncthreads();   /* the previous heads' wacc reads are done */
    if (pg == 0)
#pragma unroll
        for (int g = 0; g < GW; g++)
#pragma unroll
            for (int e = 0; e < 8 * NC; e++)
                if (g0 + g < GM) wacc[wi][g][(dc + LPC * (e / 8)) * 8 + e % 8] = acc[g0 + g][e];
    __syncthreads();
    for (int i = threadIdx.x; i < (G - g0 < GW ? G - g0 : GW) * HD; i += blockDim.x) {
        int gw = i / HD, g = g0 + gw, e = i % HD;
        int h = kvh * G + g;
        float M = NEG_BIG;
        for (int w = 0; w < ATTN_WARPS; w++) M = fmaxf(M, wm[w][g]);
        /* A sink (GPT-OSS) is one more logit in the sum, none in the output; split, the
         * reduce adds it once. */
        const int sk = opt.sinks && !part;
        if (sk) M = fmaxf(M, opt.sinks[h]);
        float L = sk ? expf(opt.sinks[h] - M) : 0.0f, A = 0.0f;
        for (int w = 0; w < ATTN_WARPS; w++) {
            float f = expf(wm[w][g] - M);
            L += wl[w][g] * f;
            A += wacc[w][gw][e] * f;
        }
        if (!part) {
            out[((size_t)r * nq + h) * HD + e] = A / L;
        } else {
            float *pp = part + (((size_t)blockIdx.x * nq + h) * n_split + sp) * (HD + 2);
            pp[e] = A;
            if (e == 0) { pp[HD] = M; pp[HD + 1] = L; }
        }
    }
    }
}

/* Block per (row, head): the splits' partials into out. */
__global__ void attn_reduce_kernel(const float *part, float *out, int nq, int hd, int n_split,
                                   const int *rowmap, const float *sinks) {
    int r = rowmap ? rowmap[blockIdx.x] : (int)blockIdx.x, h = blockIdx.y;
    const float *pp = part + ((size_t)blockIdx.x * nq + h) * n_split * (hd + 2);
    float M = sinks ? sinks[h] : NEG_BIG;
    for (int s = 0; s < n_split; s++) M = fmaxf(M, pp[(size_t)s * (hd + 2) + hd]);
    for (int e = threadIdx.x; e < hd; e += blockDim.x) {
        float L = sinks ? expf(sinks[h] - M) : 0.0f, A = 0.0f;
        for (int s = 0; s < n_split; s++) {
            const float *x = pp + (size_t)s * (hd + 2);
            float f = expf(x[hd] - M);
            L += x[hd + 1] * f;
            A += x[e] * f;
        }
        out[((size_t)r * nq + h) * hd + e] = A / L;
    }
}

template <int HD, bool Q8>
static void attn_launch_q(dim3 g, cudaStream_t s, int G, const float *q, const void *kc,
                          const void *vc, const __half *ksc, const __half *vsc, const int *pos,
                          const int *tbl, float *out, float *part, int nq, int nk, int max_seq,
                          int kv_ofs, int pos_elems, float scale, int n_split, int chunk,
                          const int *rowmap, CuAttnOpt o) {
    if (G <= 1)
        attn_kernel<HD, 1, Q8><<<g, ATTN_WARPS * 32, 0, s>>>(q, kc, vc, ksc, vsc, pos, tbl, out,
                                                             part, nq, nk, max_seq, kv_ofs,
                                                             pos_elems, scale, n_split, chunk,
                                                             rowmap, o);
    else if (G <= 2)
        attn_kernel<HD, 2, Q8><<<g, ATTN_WARPS * 32, 0, s>>>(q, kc, vc, ksc, vsc, pos, tbl, out,
                                                             part, nq, nk, max_seq, kv_ofs,
                                                             pos_elems, scale, n_split, chunk,
                                                             rowmap, o);
    else if (G <= 4)
        attn_kernel<HD, 4, Q8><<<g, ATTN_WARPS * 32, 0, s>>>(q, kc, vc, ksc, vsc, pos, tbl, out,
                                                             part, nq, nk, max_seq, kv_ofs,
                                                             pos_elems, scale, n_split, chunk,
                                                             rowmap, o);
    else
        attn_kernel<HD, 8, Q8><<<g, ATTN_WARPS * 32, 0, s>>>(q, kc, vc, ksc, vsc, pos, tbl, out,
                                                             part, nq, nk, max_seq, kv_ofs,
                                                             pos_elems, scale, n_split, chunk,
                                                             rowmap, o);
}

template <int HD>
static void attn_launch(dim3 g, cudaStream_t s, int G, const float *q, const void *kc,
                        const void *vc, const CuKvScales *sc, const int *pos, const int *tbl,
                        float *out, float *part, int nq, int nk, int max_seq, int kv_ofs,
                        int pos_elems, float scale, int n_split, int chunk, const int *rowmap,
                        CuAttnOpt o) {
    if (sc)
        attn_launch_q<HD, true>(g, s, G, q, kc, vc, (const __half *)sc->k, (const __half *)sc->v,
                                pos, tbl, out, part, nq, nk, max_seq, kv_ofs, pos_elems, scale,
                                n_split, chunk, rowmap, o);
    else
        attn_launch_q<HD, false>(g, s, G, q, kc, vc, NULL, NULL, pos, tbl, out, part, nq, nk,
                                 max_seq, kv_ofs, pos_elems, scale, n_split, chunk, rowmap, o);
}

extern "C" const char *cu_kernels_check(void) {
    cudaFuncAttributes a;
    cudaError_t e = cudaFuncGetAttributes(&a, rmsnorm_kernel);
    if (e == cudaSuccess) return NULL;
    (void)cudaGetLastError();
    return cudaGetErrorString(e);
}

extern "C" int cu_attn_ok(int hd, int group) {
    return (hd == 64 || hd == 128 || hd == 256 || hd == 512) && group >= 1 && group <= 8;
}

/*
 * Attention for prompt runs on tensor cores, FlashAttention-2's shape
 * (2026-11-24): one block of 4 warps per (run block, query head), a run
 * block being up to CU_ATTN_RB (64) rows of one slot at consecutive
 * positions p0 .. p0 + nr - 1 (a prompt chunk); warp w owns rows
 * 16w .. 16w + 15. The block stages tiles of AR_T positions of K and V in
 * shared memory once for its 64 rows. Each warp keeps its Q, its scores S,
 * its probabilities P and its output O in registers in the mma.sync
 * m16n8k16 fragment layouts (f16 inputs, f32 sums): S = Q K^T, an online
 * softmax over S's rows with the causal mask (row i sees positions
 * 0 .. p0 + i), then O += P V, where P's accumulator fragments are already
 * the A operand. A lane holds two rows (lane / 4 and lane / 4 + 8) and a
 * quarter of their columns, so a row's max meets in two shuffles and its
 * sum only at the end. Q is scaled before its f16 rounding.
 *
 * The tiles take 18 KiB (head width 64) or 34 KiB (128) of shared memory,
 * under the 48 KiB every device gives a block, so several blocks share a
 * multiprocessor and Turing runs it too. Head widths 64 and 128.
 */
#define AR_WARPS 4
#define AR_T 64
/* Halves per staged row: HD plus 8 of padding, so the 8 rows a fragment
 * load touches start in different banks (and rows stay 16-byte aligned for
 * ldmatrix). */
#define AR_LD(HD) ((HD) + 8)
template <int HD>
static size_t attn_rows_smem(void) {
    return (size_t)2 * AR_T * AR_LD(HD) * 2;
}

static __device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
    __half2 h = __floats2half2_rn(lo, hi);
    return *(uint32_t *)&h;
}

/* d += a b for one m16n8k16 tile: a 4 registers, b 2, d 4 floats. Turing
 * has no k16 form: two m16n8k8, whose fragments are the halves of these
 * (a[0], a[1] with b0; a[2], a[3] with b1). Volta has neither, nor
 * ldmatrix: the kernel is empty there and cu_attn_rows_setup reports it
 * unusable (AR_MMA_ARCH, in cudaFuncAttributes' 10 major + minor form;
 * __CUDA_ARCH__ is ten times that). */
#define AR_MMA_ARCH 75
static __device__ __forceinline__ void mma16816(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= AR_MMA_ARCH * 10
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[2]), "r"(a[3]), "r"(b1));
#else
    (void)d; (void)a; (void)b0; (void)b1;
    cu_trap();   /* as mma_s8 */
#endif
}

/* Four 8x8 b16 matrices from shared memory, transposed: lanes 8i .. 8i + 7
 * give the row addresses of matrix i. */
static __device__ __forceinline__ void ldsm_x4_t(uint32_t r[4], const void *p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= AR_MMA_ARCH * 10
    uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
#else
    (void)p;
    r[0] = r[1] = r[2] = r[3] = 0;
    cu_trap();   /* as mma_s8 */
#endif
}

/* Eight elements of an 8-bit cache at element offset o as the halves the
 * tiles hold: codes times their block's scale, rounded to F16 (the F16
 * cache's precision; the one-row kernel keeps them in f32). A block holds
 * up to 127 x 65504, so each saturates at +-65504 as the F16 store does:
 * an inf would turn the row's softmax into NaN. */
static __device__ __forceinline__ float kv_h_sat(float x) {
    return fminf(fmaxf(x, -65504.0f), 65504.0f);
}

static __device__ __forceinline__ uint4 kv_q8_to_h8(const int8_t *c, const __half *s, size_t o) {
    uint2 u = __ldg((const uint2 *)(c + o));
    float f = __half2float(__ldg(s + o / 32));
    float4 x = i8x4(u.x), y = i8x4(u.y);
    return make_uint4(pack_h2(kv_h_sat(x.x * f), kv_h_sat(x.y * f)),
                      pack_h2(kv_h_sat(x.z * f), kv_h_sat(x.w * f)),
                      pack_h2(kv_h_sat(y.x * f), kv_h_sat(y.y * f)),
                      pack_h2(kv_h_sat(y.z * f), kv_h_sat(y.w * f)));
}

template <int HD, bool Q8>
__global__ void __launch_bounds__(AR_WARPS * 32)
    attn_rows_kernel(const float *__restrict__ q, const void *__restrict__ kc,
                     const void *__restrict__ vc, const __half *__restrict__ ksc,
                     const __half *__restrict__ vsc, const int *__restrict__ pos,
                     const int *__restrict__ tbl, float *__restrict__ out,
                     const int *__restrict__ blocks, int nq, int nk, int max_seq, int kv_ofs,
                     int pos_elems, float scale, CuAttnOpt opt) {
    constexpr int LD = AR_LD(HD), KC = HD / 16, NT = AR_T / 8, NO = HD / 8;
    extern __shared__ __align__(16) unsigned char smem[];
    __half *ks = (__half *)smem, *vs = ks + AR_T * LD;
    int lane = threadIdx.x & 31, wi = threadIdx.x >> 5, qr = lane >> 2, qc = (lane & 3) * 2;
    int r0 = blocks[2 * blockIdx.x], nr = blocks[2 * blockIdx.x + 1], h = blockIdx.y;
    int kvh = h / (nq / nk);
    int p0 = pos[r0], n_ctx = p0 + nr;
    int w0 = 16 * wi, wn = nr - w0 < 16 ? nr - w0 : 16;   /* this warp's rows; wn <= 0: none */
    int w_last = p0 + w0 + wn - 1;                         /* the last position its rows see */
    /* Q as A fragments: a[0] row qr cols qc, a[1] row qr + 8, a[2] and a[3]
     * the same rows 8 columns on. Rows past wn are zeros. */
    uint32_t qa[KC][4];
#pragma unroll
    for (int kk = 0; kk < KC; kk++) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int rr = qr + (i & 1) * 8, cc = kk * 16 + qc + (i >> 1) * 8;
            float x0 = 0.0f, x1 = 0.0f;
            if (rr < wn) {
                const float *src = q + ((size_t)(r0 + w0 + rr) * nq + h) * HD + cc;
                x0 = src[0] * scale;
                x1 = src[1] * scale;
            }
            qa[kk][i] = pack_h2(x0, x1);
        }
    }
    float o[NO][4];
#pragma unroll
    for (int nb = 0; nb < NO; nb++) o[nb][0] = o[nb][1] = o[nb][2] = o[nb][3] = 0.0f;
    float mrow[2] = { NEG_BIG, NEG_BIG }, lrow[2] = { 0.0f, 0.0f };
    int lim[2] = { p0 + w0 + qr, p0 + w0 + qr + 8 };   /* row sees positions <= lim */
    (void)max_seq;   /* the run's rows are one sequence's: row r0's table serves them all */
    /* A sliding layer: a row sees positions (lim - window, lim]. The tiles stay at multiples of
     * AR_T and start at the one holding the block's first visible position: a tile a row sees
     * none of leaves its sums as they were (corr 1, weights 0), so its bits do not depend on
     * the block it runs in. */
    const int win = opt.window;
    const int t_start = win > 0 && p0 + 1 > win ? (p0 + 1 - win) / AR_T * AR_T : 0;
    for (int t0 = t_start; t0 < n_ctx; t0 += AR_T) {
        int nt = min(AR_T, n_ctx - t0);
        __syncthreads();
        for (int i = threadIdx.x; i < AR_T * HD / 8; i += blockDim.x) {
            int t = i / (HD / 8), c = i % (HD / 8);
            uint4 kz = make_uint4(0, 0, 0, 0), vz = kz;
            if (t < nt) {
                size_t o = kv_at(tbl, r0, t0 + t, pos_elems, kv_ofs, kvh, HD) + c * 8;
                if (Q8) {
                    kz = kv_q8_to_h8((const int8_t *)kc, ksc, o);
                    vz = kv_q8_to_h8((const int8_t *)vc, vsc, o);
                } else {
                    kz = __ldg((const uint4 *)((const __half *)kc + o));
                    vz = __ldg((const uint4 *)((const __half *)vc + o));
                }
            }
            *(uint4 *)(ks + t * LD + c * 8) = kz;
            *(uint4 *)(vs + t * LD + c * 8) = vz;
        }
        __syncthreads();
        if (wn <= 0 || t0 > w_last) continue;   /* warp-uniform */
        /* S = Q K^T: B fragment (k dims, n positions) is K row-major, so
         * b0 is two consecutive halves of position n's row. */
        float s[NT][4];
#pragma unroll
        for (int nb = 0; nb < NT; nb++) {
            s[nb][0] = s[nb][1] = s[nb][2] = s[nb][3] = 0.0f;
            const __half *kr = ks + (nb * 8 + qr) * LD + qc;
#pragma unroll
            for (int kk = 0; kk < KC; kk++)
                mma16816(s[nb], qa[kk], *(const uint32_t *)(kr + kk * 16), *(const uint32_t *)(kr + kk * 16 + 8));
        }
        /* The causal mask and the tile's end, then the online softmax. */
        float mx[2] = { NEG_BIG, NEG_BIG };
#pragma unroll
        for (int nb = 0; nb < NT; nb++)
#pragma unroll
            for (int i = 0; i < 4; i++) {
                int t = t0 + nb * 8 + qc + (i & 1), hr = i >> 1;
                /* Gemma 2's soft-cap on the scaled score (q was scaled), then the mask. */
                if (opt.softcap > 0.0f) s[nb][i] = opt.softcap * tanhf(s[nb][i] / opt.softcap);
                if (t > lim[hr] || t >= n_ctx || (win > 0 && t + win <= lim[hr]))
                    s[nb][i] = NEG_BIG;
                mx[hr] = fmaxf(mx[hr], s[nb][i]);
            }
        float corr[2];
#pragma unroll
        for (int hr = 0; hr < 2; hr++) {
            mx[hr] = fmaxf(mx[hr], CU_SHFL_XOR(mx[hr], 1));
            mx[hr] = fmaxf(mx[hr], CU_SHFL_XOR(mx[hr], 2));
            float mn = fmaxf(mrow[hr], mx[hr]);
            corr[hr] = expf(mrow[hr] - mn);
            mrow[hr] = mn;
            lrow[hr] *= corr[hr];
        }
        /* P, as A fragments of k16 chunks of positions: chunk j is n
         * tiles 2j (a[0], a[1]) and 2j + 1 (a[2], a[3]). */
        uint32_t pa[NT / 2][4];
#pragma unroll
        for (int nb = 0; nb < NT; nb++) {
            float e[4];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                int hr = i >> 1;
                e[i] = s[nb][i] == NEG_BIG ? 0.0f : expf(s[nb][i] - mrow[hr]);
                lrow[hr] += e[i];
            }
            pa[nb / 2][(nb & 1) * 2 + 0] = pack_h2(e[0], e[1]);
            pa[nb / 2][(nb & 1) * 2 + 1] = pack_h2(e[2], e[3]);
        }
#pragma unroll
        for (int nb = 0; nb < NO; nb++) {
            o[nb][0] *= corr[0]; o[nb][1] *= corr[0];
            o[nb][2] *= corr[1]; o[nb][3] *= corr[1];
        }
        /* O += P V: B fragment (k positions, n dims) from V row-major
         * through ldmatrix.trans, two n tiles per load. */
#pragma unroll
        for (int kk = 0; kk < NT / 2; kk++) {
#pragma unroll
            for (int nb = 0; nb < NO; nb += 2) {
                uint32_t b[4];
                int row = kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, col = nb * 8 + (lane >> 4) * 8;
                ldsm_x4_t(b, vs + row * LD + col);
                mma16816(o[nb], pa[kk], b[0], b[1]);
                mma16816(o[nb + 1], pa[kk], b[2], b[3]);
            }
        }
    }
    if (wn <= 0) return;
#pragma unroll
    for (int hr = 0; hr < 2; hr++) {
        lrow[hr] += CU_SHFL_XOR(lrow[hr], 1);
        lrow[hr] += CU_SHFL_XOR(lrow[hr], 2);
    }
#pragma unroll
    for (int hr = 0; hr < 2; hr++) {
        int rr = qr + hr * 8;
        if (rr >= wn) continue;
        /* A sink (GPT-OSS): one more logit in the sum at the end, the output rescaled to the
         * new max. */
        float sc = 1.0f;
        if (opt.sinks) {
            float mn = fmaxf(mrow[hr], opt.sinks[h]);
            sc = expf(mrow[hr] - mn);
            lrow[hr] = lrow[hr] * sc + expf(opt.sinks[h] - mn);
        }
        float inv = sc / lrow[hr];
        float *dst = out + ((size_t)(r0 + w0 + rr) * nq + h) * HD + qc;
#pragma unroll
        for (int nb = 0; nb < NO; nb++)
            *(float2 *)(dst + nb * 8) = make_float2(o[nb][hr * 2] * inv, o[nb][hr * 2 + 1] * inv);
    }
}

extern "C" int cu_attention(void *st, const float *q, const void *kc, const void *vc,
                            const CuKvScales *sc, const int *pos, const int *tbl, float *out,
                            float *part, int rows, int nq, int nk, int hd, int max_seq, int kv_ofs,
                            int pos_elems, float scale, int n_split, int chunk, const int *rowmap,
                            const CuAttnOpt *opt) {
    int G = nq / nk;
    const CuAttnOpt o = opt ? *opt : CuAttnOpt{ 0, NULL, 0.0f };
    if (!cu_attn_ok(hd, G)) return -1;
    if (rows <= 0) return 0;
    if (!part) n_split = 1;
    if (n_split < 1) return -1;
    dim3 g((unsigned)rows, (unsigned)nk, (unsigned)n_split);
    if (hd == 64)
        attn_launch<64>(g, ST(st), G, q, kc, vc, sc, pos, tbl, out, part, nq, nk, max_seq, kv_ofs,
                        pos_elems, scale, n_split, chunk, rowmap, o);
    else if (hd == 128)
        attn_launch<128>(g, ST(st), G, q, kc, vc, sc, pos, tbl, out, part, nq, nk, max_seq, kv_ofs,
                         pos_elems, scale, n_split, chunk, rowmap, o);
    else if (hd == 256)
        attn_launch<256>(g, ST(st), G, q, kc, vc, sc, pos, tbl, out, part, nq, nk, max_seq, kv_ofs,
                         pos_elems, scale, n_split, chunk, rowmap, o);
    else
        attn_launch<512>(g, ST(st), G, q, kc, vc, sc, pos, tbl, out, part, nq, nk, max_seq, kv_ofs,
                         pos_elems, scale, n_split, chunk, rowmap, o);
    if (part)
        attn_reduce_kernel<<<dim3((unsigned)rows, (unsigned)nq), (unsigned)(hd < 256 ? hd : 256), 0, ST(st)>>>(
            part, out, nq, hd, n_split, rowmap, o.sinks);
    return LAUNCHED();
}

/* Whether the current device runs attn_rows_kernel<HD>: code for Turing
 * or newer, and its tiles within smem_optin. They fit in the 48 KiB
 * default; the attribute call only matters if the tiles grow past it. */
template <int HD>
static int attn_rows_fits(int smem_optin) {
    size_t sm = attn_rows_smem<HD>();
    if (!CU_TENSOR_CORES) return 0;   /* as cu_gemv_q8_mma_usable */
    /* Named, so the HIP name mapping's macros see one argument each. */
    auto *const k16 = attn_rows_kernel<HD, false>, *const k8 = attn_rows_kernel<HD, true>;
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, k16) != cudaSuccess || code_arch(&fa) < AR_MMA_ARCH) return 0;
    if (sm > (size_t)smem_optin) return 0;
    return cudaFuncSetAttribute(k16, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) ==
               cudaSuccess &&
           cudaFuncSetAttribute(k8, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) ==
               cudaSuccess;
}

extern "C" unsigned cu_attn_rows_setup(int smem_optin) {
    unsigned mask = 0;
    if (attn_rows_fits<64>(smem_optin)) mask |= CU_ATTN_ROWS_HD64;
    if (attn_rows_fits<128>(smem_optin)) mask |= CU_ATTN_ROWS_HD128;
    (void)cudaGetLastError();   /* a refused attribute is an answer, not a sticky error */
    return mask;
}

extern "C" int cu_attn_rows_ok(int hd, unsigned mask) {
    return (hd == 64 && (mask & CU_ATTN_ROWS_HD64)) || (hd == 128 && (mask & CU_ATTN_ROWS_HD128));
}

template <int HD>
static void attn_rows_launch(cudaStream_t s, dim3 g, const float *q, const void *k, const void *v,
                             const CuKvScales *sc, const int *pos, const int *tbl, float *out,
                             const int *blocks, int nq, int nk, int max_seq, int kv_ofs,
                             int pos_elems, float scale, CuAttnOpt o) {
    if (sc)
        attn_rows_kernel<HD, true><<<g, AR_WARPS * 32, attn_rows_smem<HD>(), s>>>(
            q, k, v, (const __half *)sc->k, (const __half *)sc->v, pos, tbl, out, blocks, nq, nk,
            max_seq, kv_ofs, pos_elems, scale, o);
    else
        attn_rows_kernel<HD, false><<<g, AR_WARPS * 32, attn_rows_smem<HD>(), s>>>(
            q, k, v, NULL, NULL, pos, tbl, out, blocks, nq, nk, max_seq, kv_ofs, pos_elems, scale,
            o);
}

extern "C" int cu_attention_rows(void *st, const float *q, const void *kc, const void *vc,
                                 const CuKvScales *sc, const int *pos, const int *tbl, float *out,
                                 const int *blocks, int n_blocks, int nq, int nk, int hd,
                                 int max_seq, int kv_ofs, int pos_elems, float scale,
                                 const CuAttnOpt *opt) {
    if (n_blocks <= 0) return 0;
    if (hd != 64 && hd != 128) return -1;
    const CuAttnOpt o = opt ? *opt : CuAttnOpt{ 0, NULL, 0.0f };
    dim3 g((unsigned)n_blocks, (unsigned)nq);
    if (hd == 64)
        attn_rows_launch<64>(ST(st), g, q, kc, vc, sc, pos, tbl, out, blocks, nq, nk, max_seq,
                             kv_ofs, pos_elems, scale, o);
    else
        attn_rows_launch<128>(ST(st), g, q, kc, vc, sc, pos, tbl, out, blocks, nq, nk, max_seq,
                              kv_ofs, pos_elems, scale, o);
    return LAUNCHED();
}

/*
 * Quantized weights on F16 activations, for steps of 8 to CU_KQ_MAX_ROWS
 * rows (row 5-41): a GEMM that decodes the weights itself, where cuBLAS
 * needs an F16 copy of them (1.7 to 3x a K-quant model's weight bytes) or a
 * dequant pass into wtmp before every GEMM. A block owns 16 weight rows
 * and 8 NT input rows; its KQ_WARPS warps split K into contiguous ranges.
 * Each 32-element step a warp decodes its 16 x 32 weights (load16, two
 * lanes a row) and stages its rows' 32 activations in shared memory, then
 * runs two m16n8k16 per n tile. The warps' partials meet in a fixed order,
 * so an output's bits depend on n, not on the step's other rows or how
 * many there are: within one NT the same element sequence reaches every
 * row, and the NT a row count takes changes only which rows share a
 * block, never a row's own sums.
 */
#define KQ_WARPS 4
#define KQ_EXPERT_WR 2     /* cu_moe_gemm's 16-row weight tiles a block */
#define KQ_K 32            /* k elements a warp stages a step */
#define KQ_LD (KQ_K + 8)   /* halves a staged row: rows start in different banks, 16-byte aligned */

#if CU_TENSOR_CORES   /* HIP compiles kq_gemm_kernel as a trap only */
static __device__ __forceinline__ void ldsm_x4(uint32_t r[4], const void *p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= AR_MMA_ARCH * 10
    uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
#else
    (void)r; (void)p;
    cu_trap();   /* as mma_s8 */
#endif
}
#endif

/* kq_gemm_kernel's weight source: 16 elements, chunk c of weight row j
 * (j < d), and the output row j writes (map: a trellis group's rows). */
struct KqPlain {
    const uint8_t *w;
    int wt, d;
    static constexpr int SMEM = 1;   /* floats of shared memory the source stages (prepare) */
    static constexpr bool ENTRIES = false;   /* rows: the step's (KqExpert: an expert's entries) */
    __device__ void prepare(float *) const {}
    __device__ void load(int n, int j, int c, float4 f[4], const float *) const {
        load16(w, wt, n, d, j, c, f);
    }
    __device__ int out_row(int j) const { return j; }
    __device__ int first(int) const { return 0; }   /* KqExpert only */
    __device__ int in_row(int i) const { return i; }
    __device__ int out_entry(int i) const { return i; }
};

/* WR > 1: a block owns WR tiles of 16 weight rows, each warp decoding all
 * of them for its K range, so the staged activations serve 16 WR rows
 * (row 5-276: a 16-row block reread every expert entry's activations
 * from L2 once per 16 weight rows). A tile's MMAs, their order and the
 * warps' meeting order are WR = 1's, so the bits are too. */
template <int NT, class W, int WR = 1>
__global__ void __launch_bounds__(KQ_WARPS * 32)
kq_gemm_kernel(W src, const __half *__restrict__ xh, float *__restrict__ out, int n, int d,
               int rows, int dout, int acc) {
#if !CU_TENSOR_CORES
    (void)src; (void)xh; (void)out; (void)n; (void)d; (void)rows; (void)dout; (void)acc;
    cu_trap();   /* HIP: cu_kq_gemm_usable is 0 */
#else
    constexpr int BN = 8 * (NT < 2 ? 2 : NT);   /* staged rows: an x4 ldmatrix takes two n tiles */
    __shared__ __align__(16) __half as[KQ_WARPS][16 * WR][KQ_LD];
    __shared__ __align__(16) __half bs[KQ_WARPS][BN][KQ_LD];
    __shared__ float red[KQ_WARPS][16][8 * NT];
    __shared__ float wsm[W::SMEM];
    src.prepare(wsm);
    __syncthreads();
    int lane = threadIdx.x & 31, wi = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
    int j0 = blockIdx.x * 16 * WR, r0 = blockIdx.y * 8 * NT;
    /* KqExpert: block z is expert z, its rows the entries ofs[z] .. ofs[z + 1]. */
    const int i0 = W::ENTRIES ? src.first(blockIdx.z) : 0;
    if (W::ENTRIES) rows = src.first(blockIdx.z + 1) - i0;
    if (r0 >= rows) return;   /* block-uniform: no barrier is skipped by part of a block */
    int steps = n / KQ_K, per = (steps + KQ_WARPS - 1) / KQ_WARPS;
    int s0 = wi * per, s1 = min(steps, s0 + per);
    float v[WR][NT][4];
#pragma unroll
    for (int w = 0; w < WR; w++)
#pragma unroll
        for (int t = 0; t < NT; t++) v[w][t][0] = v[w][t][1] = v[w][t][2] = v[w][t][3] = 0.0f;
    /* Lane l stages 16 elements of weight row l / 2 of each tile and XE
     * 16-byte pieces of the input rows (NULL: zeros past rows) a step. A
     * step's loads go out before the previous step's MMAs (a register
     * double buffer), so their latency overlaps the tensor cores. */
    constexpr int XE = BN * 4 / 32;
    const int jr = lane >> 1;
    const __half *xp[XE];
#pragma unroll
    for (int i = 0; i < XE; i++) {
        const int e = lane + 32 * i, rr = e >> 2, r = r0 + rr;
        xp[i] = NULL;
        if (rr < 8 * NT && r < rows) {
            const size_t xr = W::ENTRIES ? (size_t)src.in_row(i0 + r) : (size_t)r;
            xp[i] = xh + xr * n + (e & 3) * 8;
        }
    }
    float4 f[WR][4];
    uint4 xs[XE];
    auto fetch = [&](int s) {
#pragma unroll
        for (int w = 0; w < WR; w++)
            src.load(n, min(j0 + 16 * w + jr, d - 1), s * 2 + (lane & 1), f[w], wsm);
#pragma unroll
        for (int i = 0; i < XE; i++)
            xs[i] = xp[i] ? __ldg((const uint4 *)(xp[i] + (size_t)s * KQ_K))
                          : make_uint4(0, 0, 0, 0);
    };
    if (s0 < s1) fetch(s0);
    for (int s = s0; s < s1; s++) {
#pragma unroll
        for (int w = 0; w < WR; w++) {
            uint4 *dst = (uint4 *)&as[wi][16 * w + jr][(lane & 1) * 16];
            dst[0] = make_uint4(pack_h2(f[w][0].x, f[w][0].y), pack_h2(f[w][0].z, f[w][0].w),
                                pack_h2(f[w][1].x, f[w][1].y), pack_h2(f[w][1].z, f[w][1].w));
            dst[1] = make_uint4(pack_h2(f[w][2].x, f[w][2].y), pack_h2(f[w][2].z, f[w][2].w),
                                pack_h2(f[w][3].x, f[w][3].y), pack_h2(f[w][3].z, f[w][3].w));
        }
#pragma unroll
        for (int i = 0; i < XE; i++) {
            const int e = lane + 32 * i;
            *(uint4 *)&bs[wi][e >> 2][(e & 3) * 8] = xs[i];
        }
        __syncwarp();
        if (s + 1 < s1) fetch(s + 1);
#pragma unroll
        for (int kk = 0; kk < KQ_K; kk += 16) {
            uint32_t a[WR][4];
#pragma unroll
            for (int w = 0; w < WR; w++)
                ldsm_x4(a[w], &as[wi][16 * w + (lane & 7) + ((lane >> 3) & 1) * 8]
                                 [kk + (lane >> 4) * 8]);
#pragma unroll
            for (int t = 0; t < NT; t += 2) {
                uint32_t b[4];
                int br = t * 8 + (lane & 7) + (lane >> 4) * 8;
                ldsm_x4(b, &bs[wi][br][kk + ((lane >> 3) & 1) * 8]);
#pragma unroll
                for (int w = 0; w < WR; w++) {
                    mma16816(v[w][t], a[w], b[0], b[1]);
                    if (t + 1 < NT) mma16816(v[w][t + 1], a[w], b[2], b[3]);
                }
            }
        }
        __syncwarp();   /* the next step overwrites as and bs */
    }
    /* The warps' partials meet one tile at a time, through red. */
#pragma unroll
    for (int w = 0; w < WR; w++) {
        if (w) __syncthreads();   /* the previous tile's sums have read red */
#pragma unroll
        for (int t = 0; t < NT; t++) {
            red[wi][g][t * 8 + 2 * q] = v[w][t][0];
            red[wi][g][t * 8 + 2 * q + 1] = v[w][t][1];
            red[wi][g + 8][t * 8 + 2 * q] = v[w][t][2];
            red[wi][g + 8][t * 8 + 2 * q + 1] = v[w][t][3];
        }
        __syncthreads();
        for (int e = threadIdx.x; e < 16 * 8 * NT; e += blockDim.x) {
            int jr = e % 16, rc = e / 16, j = j0 + 16 * w + jr, r = r0 + rc;
            if (j >= d || r >= rows) continue;
            float x = (red[0][jr][rc] + red[1][jr][rc]) + (red[2][jr][rc] + red[3][jr][rc]);
            const size_t orow = W::ENTRIES ? (size_t)src.out_entry(i0 + r) : (size_t)r;
            float *o = out + orow * dout + src.out_row(j);
            *o = acc ? *o + x : x;
        }
    }
#endif
}

/* kq_gemm_kernel's source for routed experts (row 5-123): block z is
 * expert z, weights at w + z stride in the GEMV's layout, its rows the
 * sorted entries ofs[z] .. ofs[z + 1]: entry i reads row er[i] / k of the
 * input (gather) or row i, and writes row er[i] (scatter) or row i. */
struct KqExpert {
    const uint8_t *w;
    size_t stride;
    int wt, d, k, gather, scatter;
    const int *ofs, *er;
    static constexpr int SMEM = 1;
    static constexpr bool ENTRIES = true;
    __device__ void prepare(float *) const {}
    __device__ void load(int n, int j, int c, float4 f[4], const float *) const {
        load16(w + (size_t)blockIdx.z * stride, wt, n, d, j, c, f);
    }
    __device__ int out_row(int j) const { return j; }
    __device__ int first(int e) const { return __ldg(ofs + e); }
    __device__ int in_row(int i) const { return gather ? __ldg(er + i) / k : i; }
    __device__ int out_entry(int i) const { return scatter ? __ldg(er + i) : i; }
};

extern "C" int cu_moe_gemm(void *st, const void *w, size_t stride, int wt, const void *xh,
                           float *out, const int *ofs, const int *er, int n, int d, int ne, int k,
                           int max_entries, int gather, int scatter) {
    if (max_entries <= 0) return 0;
    if (n % KQ_K) return -1;
    /* Each expert's entries in tiles of 32: the grid covers the most an
     * expert can hold (every row picks it), blocks past its count return.
     * A block takes KQ_EXPERT_WR tiles of 16 weight rows. */
    dim3 g((unsigned)((d + 16 * KQ_EXPERT_WR - 1) / (16 * KQ_EXPERT_WR)),
           (unsigned)((max_entries + 31) / 32), (unsigned)ne);
    dim3 b(KQ_WARPS * 32);
    const KqExpert src = { (const uint8_t *)w, stride, wt, d, k, gather, scatter, ofs, er };
    kq_gemm_kernel<4, KqExpert, KQ_EXPERT_WR>
        <<<g, b, 0, ST(st)>>>(src, (const __half *)xh, out, n, d, 0, d, 0);
    return LAUNCHED();
}

extern "C" int cu_kq_gemm_usable(void) {
    if (!CU_TENSOR_CORES) return 0;   /* as cu_gemv_q8_mma_usable */
    cudaFuncAttributes fa;
    /* Named, so the HIP name mapping's macros see one argument. */
    auto *const k = kq_gemm_kernel<1, KqPlain>;
    int ok = cudaFuncGetAttributes(&fa, k) == cudaSuccess && code_arch(&fa) >= AR_MMA_ARCH;
    (void)cudaGetLastError();
    return ok;
}

extern "C" int cu_kq_gemm(void *st, const void *w, int wt, const void *xh, float *out, int n, int d,
                          int rows, int acc) {
    if (rows <= 0) return 0;
    if (rows > CU_KQ_MAX_ROWS || n % KQ_K) return -1;
    int nt = rows <= 8 ? 1 : rows <= 16 ? 2 : 4;
    dim3 g((unsigned)((d + 15) / 16), (unsigned)((rows + 8 * nt - 1) / (8 * nt))), b(KQ_WARPS * 32);
    const KqPlain src = { (const uint8_t *)w, wt, d };
    const __half *x = (const __half *)xh;
    if (nt == 1) kq_gemm_kernel<1><<<g, b, 0, ST(st)>>>(src, x, out, n, d, rows, d, acc);
    else if (nt == 2) kq_gemm_kernel<2><<<g, b, 0, ST(st)>>>(src, x, out, n, d, rows, d, acc);
    else kq_gemm_kernel<4><<<g, b, 0, ST(st)>>>(src, x, out, n, d, rows, d, acc);
    return LAUNCHED();
}

__global__ void gather_rows_kernel(const float *src, float *dst, const int *idx, int width) {
    const float *s = src + (size_t)idx[blockIdx.x] * width;
    float *d = dst + (size_t)blockIdx.x * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) d[i] = s[i];
}

/* MLA's row helpers (record_mla, 2026-12-21), a block per row: mode 0, x[r][0 .. n) =
 * rmsnorm(x[r][0 .. n)) * w in place, rows of xs elements (rmsnorm_kernel's sum and scale);
 * mode 1, out[r][oo .. oo + n) = x[r][xo .. xo + n), rows of xs and os elements. */
__global__ void mla_rows_kernel(float *x, const float *w, float *out, int n, int xs, int xo,
                                int os, int oo, float eps, int mode) {
    float *xr = x + (size_t)blockIdx.x * xs;
    if (mode == 1) {
        float *o = out + (size_t)blockIdx.x * os + oo;
        for (int i = threadIdx.x; i < n; i += blockDim.x) o[i] = xr[xo + i];
        return;
    }
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
    ss = block_sum(ss);
    const float sc = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) xr[i] = xr[i] * sc * w[i];
}

extern "C" int cu_mla_rows(void *st, float *x, const float *w, float *out, int rows, int n, int xs,
                           int xo, int os, int oo, float eps, int mode) {
    if (rows <= 0) return 0;
    mla_rows_kernel<<<(unsigned)rows, 256, 0, ST(st)>>>(x, w, out, n, xs, xo, os, oo, eps, mode);
    return LAUNCHED();
}

/* Absorbed MLA attention (2026-12-21), a block of 256 threads per (row, head), as
 * mla_attention.c's mla_absorbed_items: s[t] = (q_abs . c[t] + q_pe . k_pe[t]) * scale over
 * the row's positions 0 .. pos, out = sum_t softmax(s)[t] c[t]. The cache keeps one F16 row of
 * W = lora + rope elements a position (kv_store_kernel's [CU_KV_BS][hd] in a block, one head):
 * c serves as both K and V. q [rows][nq][W] holds [q_abs | q_pe], out [rows][nq][lora]. Online
 * softmax over tiles of 256 positions: a thread a position for the scores, MLA_DPT output dims
 * a thread for the sums (lora <= 256 * MLA_DPT: DeepSeek's and GigaChat's 512). */
#define MLA_DPT 2
__global__ void __launch_bounds__(256)
attn_mla_kernel(const float *q, const __half *kc, const int *pos, const int *tbl, float *out,
                int nq, int w, int lora, int max_seq, int kv_ofs, int pos_elems, float scale) {
    __shared__ float qs[640];
    __shared__ float sc[256];
    const int r = blockIdx.x, h = blockIdx.y, t = threadIdx.x;
    const int n_ctx = pos[r] + 1;
    (void)max_seq;
    const int *rt = row_table(tbl, r);
    const size_t blk_elems = (size_t)pos_elems * CU_KV_BS, head0 = (size_t)kv_ofs * CU_KV_BS;
    const float *qh = q + ((size_t)r * nq + h) * w;
    for (int i = t; i < w; i += blockDim.x) qs[i] = qh[i];
    __syncthreads();
    float acc[MLA_DPT] = { 0.0f }, m = -3.402823e38f, l = 0.0f;
    for (int t0 = 0; t0 < n_ctx; t0 += 256) {
        const int nt = min(256, n_ctx - t0);
        if (t < nt) {
            const __half *row = kc + kv_pos(rt, t0 + t, blk_elems, head0, w);
            float s = 0.0f;
            for (int d = 0; d < w; d++) s += qs[d] * __half2float(row[d]);
            sc[t] = s * scale;
        }
        __syncthreads();
        float tm = -3.402823e38f;
        for (int i = t; i < nt; i += blockDim.x) tm = fmaxf(tm, sc[i]);
        tm = block_max(tm);
        const float mn = fmaxf(m, tm), corr = expf(m - mn);
#pragma unroll
        for (int j = 0; j < MLA_DPT; j++) acc[j] *= corr;
        l *= corr;
        float ls = 0.0f;
        if (t < nt) { const float e = expf(sc[t] - mn); sc[t] = e; ls = e; }
        ls = block_sum(ls);
        l += ls;
        m = mn;
        __syncthreads();   /* sc[] holds the weights */
#pragma unroll
        for (int j = 0; j < MLA_DPT; j++) {
            const int d = t + j * 256;
            if (d < lora)
                for (int i = 0; i < nt; i++)
                    acc[j] += sc[i] * __half2float(kc[kv_pos(rt, t0 + i, blk_elems, head0, w) + d]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < MLA_DPT; j++)
        if (t + j * 256 < lora) out[((size_t)r * nq + h) * lora + t + j * 256] = acc[j] / l;
}

extern "C" int cu_attn_mla(void *st, const float *q, const void *kc, const int *pos,
                           const int *tbl, float *out, int rows, int nq, int w, int lora,
                           int max_seq, int kv_ofs, int pos_elems, float scale) {
    if (rows <= 0) return 0;
    if (w > 640 || lora > 256 * MLA_DPT) return -1;
    attn_mla_kernel<<<dim3((unsigned)rows, (unsigned)nq), 256, 0, ST(st)>>>(
        q, (const __half *)kc, pos, tbl, out, nq, w, lora, max_seq, kv_ofs, pos_elems, scale);
    return LAUNCHED();
}

extern "C" int cu_gather_rows(void *st, const float *src, float *dst, const int *idx, int count, int width) {
    if (count <= 0) return 0;
    gather_rows_kernel<<<(unsigned)count, 256, 0, ST(st)>>>(src, dst, idx, width);
    return LAUNCHED();
}

/* Block k of up to cap: when k < list[0], with e = list[1 + k], row e of src into row k of
 * dst (mode 0, gather), row k of src into row e of dst (1, scatter), or row e of src into row
 * e of dst (2); rows of width floats at src_stride and dst_stride apart (0: width). */
__global__ void list_rows_kernel(const float *src, float *dst, const int *list, int width,
                                 size_t src_stride, size_t dst_stride, int mode) {
    const int k = blockIdx.x;
    if (k >= list[0]) return;
    const size_t e = (size_t)list[1 + k];
    const size_t from = mode == 1 ? (size_t)k : e, to = mode == 0 ? (size_t)k : e;
    const float *s = src + from * src_stride;
    float *d = dst + to * dst_stride;
    const size_t step = (size_t)gridDim.y * blockDim.x;
    for (size_t i = (size_t)blockIdx.y * blockDim.x + threadIdx.x; i < (size_t)width; i += step)
        d[i] = s[i];
}

extern "C" int cu_list_rows(void *st, const float *src, float *dst, const int *list, int cap,
                            int width, size_t src_stride, size_t dst_stride, int mode) {
    if (cap <= 0 || width <= 0) return 0;
    if (!src_stride) src_stride = (size_t)width;
    if (!dst_stride) dst_stride = (size_t)width;
    /* Wide rows (a slot's whole recurrent state) take several blocks each. */
    unsigned by = (unsigned)(((size_t)width + 256 * 16 - 1) / (256 * 16));
    if (by > 256) by = 256;
    list_rows_kernel<<<dim3((unsigned)cap, by), 256, 0, ST(st)>>>(src, dst, list, width,
                                                                 src_stride, dst_stride, mode);
    return LAUNCHED();
}

/* ── Qwen3.5's Gated DeltaNet (2026-12-15, row 5-231) ────────────────── */

#define Q35_KMAX 8
#define Q35_SS 128

/* Row r's conv input at channel c: x itself, or under gated (LFM2's short conv) b * x of
 * its [b | c | x] row of 3 C. */
__device__ __forceinline__ float conv_in(const float *x, int r, int C, int c, int gated) {
    return gated ? x[(size_t)r * 3 * C + c] * x[(size_t)r * 3 * C + 2 * C + c]
                 : x[(size_t)r * C + c];
}

/* Row r's output from its conv sum acc: SiLU(acc), or under gated the row's c * acc. */
__device__ __forceinline__ float conv_out(const float *x, int r, int C, int c, int gated,
                                          float acc) {
    return gated ? x[(size_t)r * 3 * C + C + c] * acc : acc / (1.0f + expf(-acc));
}

/* A thread per channel walks the step's rows in order, the history in
 * registers (q35_conv.comp). cu_q35_conv_ref: the bits q35_conv_rows_kernel
 * must give. */
__global__ void q35_conv_kernel(const float *x, float *out, float *hist, const float *kern,
                                const int *pos, const int *slot, const int *ord, int rows, int C,
                                int K, int li, int nlin, int gated) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int nh = K - 1;
    float h[Q35_KMAX - 1], w[Q35_KMAX];
    for (int i = 0; i < K; i++) w[i] = kern[(size_t)c * K + i];
    for (int k = 0; k < rows; k++) {
        const int r = ord[k], sl = slot[r];
        float *hs = hist + ((size_t)sl * nlin + li) * nh * C;
        const int fresh = pos[r] == 0;
        if (fresh || k == 0 || slot[ord[k - 1]] != sl)
            for (int i = 0; i < nh; i++) h[i] = fresh ? 0.0f : hs[(size_t)i * C + c];
        const float xv = conv_in(x, r, C, c, gated);
        float acc = 0.0f;
        for (int i = 0; i < nh; i++) acc += w[i] * h[i];
        acc += w[nh] * xv;
        for (int i = 0; i + 1 < nh; i++) h[i] = h[i + 1];
        if (nh > 0) h[nh - 1] = xv;
        out[(size_t)r * C + c] = conv_out(x, r, C, c, gated, acc);
        if (k + 1 == rows || slot[ord[k + 1]] != sl)
            for (int i = 0; i < nh; i++) hs[(size_t)i * C + c] = h[i];
    }
}

extern "C" int cu_q35_conv_ref(void *st, const float *x, float *out, float *hist, const float *kern,
                               const int *pos, const int *slot, const int *ord, int rows,
                               int c, int k, int li, int nlin, int gated) {
    if (rows <= 0) return 0;
    if (k < 1 || k > Q35_KMAX) return -1;
    q35_conv_kernel<<<(unsigned)((c + 255) / 256), 256, 0, ST(st)>>>(x, out, hist, kern, pos, slot,
                                                                    ord, rows, c, k, li, nlin,
                                                                    gated);
    return LAUNCHED();
}

/* q35_conv_kernel's conv with the rows in parallel: a block takes 32
 * channels (x) and 8 lanes of rows (y). A row's taps are the inputs of its
 * slot's previous rows in the step, or before the slot's first row its
 * stored history (zeros at position 0); each output's sum runs in
 * q35_conv_kernel's order, so its bits are that kernel's. Once every row
 * has read the stored history, each slot's last row writes the new one. */
#define Q35_CONV_RY 8
__global__ void __launch_bounds__(32 * Q35_CONV_RY) q35_conv_rows_kernel(
    const float *x, float *out, float *hist, const float *kern, const int *pos, const int *slot,
    const int *ord, int rows, int C, int K, int li, int nlin, int gated) {
    const int c = blockIdx.x * 32 + threadIdx.x, nh = K - 1;
    const int cc = c < C ? c : C - 1;   /* threads past C compute a copy and store nothing */
    float w[Q35_KMAX];
    for (int i = 0; i < K; i++) w[i] = kern[(size_t)cc * K + i];
    /* The slot run of step row k: m rows of it before k (at most nh). */
    for (int k = threadIdx.y; k < rows; k += Q35_CONV_RY) {
        const int r = ord[k], sl = slot[r];
        int m = 0;
        while (m < nh && k - m - 1 >= 0 && slot[ord[k - m - 1]] == sl) m++;
        const float *hs = hist + ((size_t)sl * nlin + li) * nh * C;
        const int fresh = m < nh && pos[ord[k - m]] == 0;
        float acc = 0.0f;
        for (int i = 0; i < nh; i++) {
            /* Tap i is the sequence element nh - i rows back. */
            const int back = nh - i;
            const float h = back <= m ? conv_in(x, ord[k - back], C, cc, gated)
                            : fresh ? 0.0f : hs[(size_t)(i + m) * C + cc];
            acc += w[i] * h;
        }
        const float xv = conv_in(x, r, C, cc, gated);
        acc += w[nh] * xv;
        if (c < C) out[(size_t)r * C + c] = conv_out(x, r, C, c, gated, acc);
    }
    __syncthreads();   /* every row's reads of the stored histories are done */
    /* Each slot's last row in the step: the history its next step reads. */
    for (int k = threadIdx.y; k < rows; k += Q35_CONV_RY) {
        const int r = ord[k], sl = slot[r];
        if (c >= C || (k + 1 < rows && slot[ord[k + 1]] == sl)) continue;
        int m = 0;
        while (m < nh && k - m - 1 >= 0 && slot[ord[k - m - 1]] == sl) m++;
        float *hs = hist + ((size_t)sl * nlin + li) * nh * C;
        const int fresh = m < nh && pos[ord[k - m]] == 0;
        float h[Q35_KMAX - 1];
        /* The run's last nh inputs, row k's own the newest. */
        for (int i = 0; i < nh; i++) {
            const int back = nh - 1 - i;
            h[i] = back <= m ? conv_in(x, ord[k - back], C, c, gated)
                   : fresh ? 0.0f : hs[(size_t)(i + m + 1) * C + c];
        }
        for (int i = 0; i < nh; i++) hs[(size_t)i * C + c] = h[i];
    }
}

extern "C" int cu_q35_conv(void *st, const float *x, float *out, float *hist, const float *kern,
                           const int *pos, const int *slot, const int *ord, int rows, int c,
                           int k, int li, int nlin, int gated) {
    if (rows <= 0) return 0;
    if (k < 1 || k > Q35_KMAX) return -1;
    /* Both kernels give the same bits; a decode-sized step is faster as one
     * pass a channel (3.9 against 4.3 us at 1 to 4 rows, Qwen4 on sm_120). */
    if (rows < Q35_CONV_RY)
        q35_conv_kernel<<<(unsigned)((c + 255) / 256), 256, 0, ST(st)>>>(
            x, out, hist, kern, pos, slot, ord, rows, c, k, li, nlin, gated);
    else
        q35_conv_rows_kernel<<<(unsigned)((c + 31) / 32), dim3(32, Q35_CONV_RY), 0, ST(st)>>>(
            x, out, hist, kern, pos, slot, ord, rows, c, k, li, nlin, gated);
    return LAUNCHED();
}

/* A block of 128 threads per v-head; thread d owns column d of the head's
 * state, S[i][d] in registers (q35_delta.comp). cu_q35_delta_ref: the
 * bits q35_scan_kernel must give. */
__global__ void __launch_bounds__(Q35_SS) q35_delta_kernel(
    const float *xc, const float *z, const float *beta, const float *alpha, float *state,
    float *out, const float *a, const float *dtb, const float *nw, const int *pos,
    const int *slot, const int *ord, int rows, int nk, int nv, int li, int nlin, int block_heads,
    int sig_gate, float eps) {
    __shared__ float qs[Q35_SS], ks[Q35_SS];
    const int hv = blockIdx.x, d = threadIdx.x;
    const int kh = block_heads ? hv / (nv / nk) : hv % nk;
    const size_t C = (size_t)(2 * nk + nv) * Q35_SS;
    const float qscale = 1.0f / sqrtf((float)Q35_SS);
    float S[Q35_SS];
    for (int k = 0; k < rows; k++) {
        const int r = ord[k], sl = slot[r];
        float *sp = state + (((size_t)sl * nlin + li) * nv + hv) * Q35_SS * Q35_SS;
        const int fresh = pos[r] == 0;
        if (fresh || k == 0 || slot[ord[k - 1]] != sl) {
#pragma unroll
            for (int i = 0; i < Q35_SS; i++) S[i] = fresh ? 0.0f : sp[(size_t)i * Q35_SS + d];
        }
        const float *row = xc + (size_t)r * C;
        const float qd = row[kh * Q35_SS + d], kd = row[(nk + kh) * Q35_SS + d];
        const float vd = row[(2 * nk + hv) * Q35_SS + d];
        const float qn = block_sum(qd * qd), kn = block_sum(kd * kd);
        qs[d] = qd / fmaxf(sqrtf(qn), eps) * qscale;
        ks[d] = kd / fmaxf(sqrtf(kn), eps);
        __syncthreads();
        const float bh = 1.0f / (1.0f + expf(-beta[(size_t)r * nv + hv]));
        const float ab = alpha[(size_t)r * nv + hv] + dtb[hv];
        const float spl = ab > 20.0f ? ab : log1pf(expf(ab));
        const float g = expf(a[hv] * spl);
        float vp = 0.0f;
#pragma unroll
        for (int i = 0; i < Q35_SS; i++) {
            S[i] *= g;
            vp += S[i] * ks[i];
        }
        const float delta = bh * (vd - vp);
        float o = 0.0f;
#pragma unroll
        for (int i = 0; i < Q35_SS; i++) {
            S[i] += ks[i] * delta;
            o += S[i] * qs[i];
        }
        const float ss2 = block_sum(o * o);   /* its first barrier orders the reads of qs, ks */
        const float zd = z[((size_t)r * nv + hv) * Q35_SS + d];
        const float sg = 1.0f / (1.0f + expf(-zd));
        o = o / sqrtf(ss2 / (float)Q35_SS + eps) * nw[d];
        out[((size_t)r * nv + hv) * Q35_SS + d] = o * (sig_gate ? sg : zd * sg);
        if (k + 1 == rows || slot[ord[k + 1]] != sl) {
#pragma unroll
            for (int i = 0; i < Q35_SS; i++) sp[(size_t)i * Q35_SS + d] = S[i];
        }
    }
}

extern "C" int cu_q35_delta_ref(void *st, const float *xc, const float *z, const float *beta,
                                const float *alpha, float *state, float *out, const float *a,
                                const float *dtb, const float *nw, const int *pos,
                                const int *slot, const int *ord, int rows, int nk, int nv, int li,
                                int nlin, int block_heads, int sig_gate, float eps) {
    if (rows <= 0) return 0;
    if (nk < 1 || nv < 1 || nv % nk) return -1;
    q35_delta_kernel<<<(unsigned)nv, Q35_SS, 0, ST(st)>>>(xc, z, beta, alpha, state, out, a, dtb,
                                                         nw, pos, slot, ord, rows, nk, nv, li,
                                                         nlin, block_heads, sig_gate, eps);
    return LAUNCHED();
}

/* q35_delta_kernel's recurrence, a block per (v-head, slot): block y takes
 * the step's rows of slot y, which come together and in position order
 * (cu_q35_conv's rule), so only the first can start a sequence. The slots
 * of a step scan at once, and a row costs two barriers instead of six:
 * row k's output norm sums with row k + 1's q and k norms, and row k + 1's
 * inputs load while row k computes. Each sum keeps block_sum's order and
 * each thread q35_delta_kernel's arithmetic, so the bits are its. */
__global__ void __launch_bounds__(Q35_SS) q35_scan_kernel(
    const float *xc, const float *z, const float *beta, const float *alpha, float *state,
    float *out, const float *a, const float *dtb, const float *nw, const int *pos,
    const int *slot, const int *ord, int rows, int nk, int nv, int li, int nlin, int block_heads,
    int sig_gate, float eps) {
    __shared__ float qs[Q35_SS], ks[Q35_SS], pq[Q35_SS / 32], pk[Q35_SS / 32], po[Q35_SS / 32];
    __shared__ int span[2];   /* the slot's first and last step row */
    const int hv = blockIdx.x, sl = blockIdx.y, d = threadIdx.x, lane = d & 31, w = d >> 5;
    const int kh = block_heads ? hv / (nv / nk) : hv % nk;
    const size_t C = (size_t)(2 * nk + nv) * Q35_SS;
    const float qscale = 1.0f / sqrtf((float)Q35_SS);
    /* The slot's rows: every thread looks at some, the extremes by atomics. */
    if (d == 0) { span[0] = rows; span[1] = -1; }
    __syncthreads();
    for (int k = d; k < rows; k += Q35_SS) {
        if (slot[ord[k]] == sl) {
            atomicMin(&span[0], k);
            atomicMax(&span[1], k);
        }
    }
    __syncthreads();
    const int k0 = span[0], k1 = span[1] + 1;
    if (k1 <= k0) return;   /* block-uniform: the slot has no rows */
    float *sp = state + (((size_t)sl * nlin + li) * nv + hv) * Q35_SS * Q35_SS;
    const float ah = a[hv], dh = dtb[hv], nd = nw[d];
    float S[Q35_SS];
    /* The next row's inputs, raw. */
    int r = ord[k0], rp = -1;
    float qd, kd, vd, bt, al, zd, o = 0.0f, zp = 0.0f;
    auto load = [&](int rr) {
        const float *row = xc + (size_t)rr * C;
        qd = row[kh * Q35_SS + d];
        kd = row[(nk + kh) * Q35_SS + d];
        vd = row[(2 * nk + hv) * Q35_SS + d];
        bt = beta[(size_t)rr * nv + hv];
        al = alpha[(size_t)rr * nv + hv];
        zd = z[((size_t)rr * nv + hv) * Q35_SS + d];
    };
    /* Row rp's gated norm and output, its warps' sums of o * o in po. */
    auto finish = [&]() {
        const float ss2 = warp_sum(lane < Q35_SS / 32 ? po[lane] : 0.0f);
        const float sg = 1.0f / (1.0f + expf(-zp));
        const float y = o / sqrtf(ss2 / (float)Q35_SS + eps) * nd;
        out[((size_t)rp * nv + hv) * Q35_SS + d] = y * (sig_gate ? sg : zp * sg);
    };
    load(r);
    if (pos[r] == 0) {
#pragma unroll
        for (int i = 0; i < Q35_SS; i++) S[i] = 0.0f;
    } else {
#pragma unroll
        for (int i = 0; i < Q35_SS; i++) S[i] = sp[(size_t)i * Q35_SS + d];
    }
    for (int k = k0; k < k1;) {
        /* This row's q and k norms, and the previous row's output norm. */
        const float sq = warp_sum(qd * qd), sk = warp_sum(kd * kd);
        const float so = rp >= 0 ? warp_sum(o * o) : 0.0f;
        if (lane == 0) { pq[w] = sq; pk[w] = sk; po[w] = so; }
        __syncthreads();   /* the previous row's reads of qs and ks are done too */
        if (rp >= 0) finish();
        const float qn = warp_sum(lane < Q35_SS / 32 ? pq[lane] : 0.0f);
        const float kn = warp_sum(lane < Q35_SS / 32 ? pk[lane] : 0.0f);
        qs[d] = qd / fmaxf(sqrtf(qn), eps) * qscale;
        ks[d] = kd / fmaxf(sqrtf(kn), eps);
        __syncthreads();   /* qs, ks in place; pq, pk, po read */
        const float v = vd, bh = 1.0f / (1.0f + expf(-bt)), ab = al + dh;
        rp = r;
        zp = zd;
        if (k + 1 < k1) {
            r = ord[k + 1];
            load(r);
        }
        const float spl = ab > 20.0f ? ab : log1pf(expf(ab));
        const float g = expf(ah * spl);
        float vp = 0.0f;
#pragma unroll
        for (int i = 0; i < Q35_SS; i++) {
            S[i] *= g;
            vp += S[i] * ks[i];
        }
        const float delta = bh * (v - vp);
        o = 0.0f;
#pragma unroll
        for (int i = 0; i < Q35_SS; i++) {
            S[i] += ks[i] * delta;
            o += S[i] * qs[i];
        }
        k++;
    }
    const float so = warp_sum(o * o);
    if (lane == 0) po[w] = so;
    __syncthreads();
    finish();
#pragma unroll
    for (int i = 0; i < Q35_SS; i++) sp[(size_t)i * Q35_SS + d] = S[i];
}

extern "C" int cu_q35_delta(void *st, const float *xc, const float *z, const float *beta,
                            const float *alpha, float *state, float *out, const float *a,
                            const float *dtb, const float *nw, const int *pos, const int *slot,
                            const int *ord, int rows, int nk, int nv, int li, int nlin,
                            int block_heads, int sig_gate, float eps, int n_slots) {
    if (rows <= 0) return 0;
    if (nk < 1 || nv < 1 || nv % nk || n_slots < 1) return -1;
    q35_scan_kernel<<<dim3((unsigned)nv, (unsigned)n_slots), Q35_SS, 0, ST(st)>>>(
        xc, z, beta, alpha, state, out, a, dtb, nw, pos, slot, ord, rows, nk, nv, li, nlin,
        block_heads, sig_gate, eps);
    return LAUNCHED();
}

__global__ void q35_gate_kernel(const float *qg, float *q, int rows, int nq, int hd, int mode) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x, w = (size_t)nq * hd;
    if (i >= (size_t)rows * w) return;
    const size_t r = i / w, e = i % w, h = e / hd, d = e % hd;
    const size_t at = r * 2 * w + h * 2 * hd + d;
    if (mode == 0) q[i] = qg[at];
    else q[i] *= 1.0f / (1.0f + expf(-qg[at + hd]));
}

extern "C" int cu_q35_gate(void *st, const float *qg, float *q, int rows, int nq, int hd,
                           int mode) {
    const size_t n = (size_t)rows * nq * hd;
    if (n == 0) return 0;
    q35_gate_kernel<<<(unsigned)((n + 255) / 256), 256, 0, ST(st)>>>(qg, q, rows, nq, hd, mode);
    return LAUNCHED();
}

/* ── Qwen4's hyper-connections and n-gram embedding (row 5-231) ───────── */

static __device__ __forceinline__ float sigm(float v) { return 1.0f / (1.0f + expf(-v)); }

/* A block per (row, stream): out's stream s = rmsnorm(x's stream s) by
 * gamma's stream s (qwen4.c hc_norm). out may be x. */
/* As rmsnorm_kernel, four of a thread's loads in flight and its squares
 * summed in index order: the one-at-a-time loop's bits. */
__global__ void hc_norm_kernel(const float *x, const float *gamma, float *out, int hc, int dim,
                               float eps) {
    const size_t o = (size_t)blockIdx.x * dim;   /* block = row * hc + stream */
    const float *g = gamma + (size_t)(blockIdx.x % hc) * dim;
    const float *xr = x + o;
    const int B = (int)blockDim.x;
    float ss = 0.0f;
    int i = threadIdx.x;
    for (; i + 3 * B < dim; i += 4 * B) {
        const float a = xr[i], b = xr[i + B], c = xr[i + 2 * B], e = xr[i + 3 * B];
        ss += a * a;
        ss += b * b;
        ss += c * c;
        ss += e * e;
    }
    for (; i < dim; i += B) ss += xr[i] * xr[i];
    ss = block_sum(ss);
    const float sc = 1.0f / sqrtf(ss / (float)dim + eps);
    i = threadIdx.x;
    for (; i + 3 * B < dim; i += 4 * B) {
        float v[4], w[4];
#pragma unroll
        for (int t = 0; t < 4; t++) {
            v[t] = xr[i + t * B];
            w[t] = g[i + t * B];
        }
#pragma unroll
        for (int t = 0; t < 4; t++) out[o + i + t * B] = v[t] * sc * w[t];
    }
    for (; i < dim; i += B) out[o + i] = xr[i] * sc * g[i];
}

extern "C" int cu_hc_norm(void *st, const float *x, const float *gamma, float *out, int rows,
                          int hc, int dim, float eps) {
    if (rows <= 0) return 0;
    hc_norm_kernel<<<(unsigned)(rows * hc), 256, 0, ST(st)>>>(x, gamma, out, hc, dim, eps);
    return LAUNCHED();
}

/* A thread per (row, value) of lo [rows][lr + ni]: the down projection's
 * output over hc; the ni injection logits into inject [rows][ni], the lr
 * low-rank values SiLU'd into lr_out [rows][lr]. */
__global__ void hc_act_kernel(const float *lo, float *lr_out, float *inject, int rows, int lr,
                              int ni, float inv_hc) {
    const int w = lr + ni;
    const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)rows * w) return;
    const size_t r = t / w;
    const int i = (int)(t % w);
    const float v = lo[t] * inv_hc;
    if (i < lr) lr_out[r * lr + i] = v * sigm(v);
    else inject[r * ni + (i - lr)] = v;
}

extern "C" int cu_hc_act(void *st, const float *lo, float *lr_out, float *inject, int rows, int lr,
                         int ni, int hc) {
    const size_t n = (size_t)rows * (lr + ni);
    if (n == 0) return 0;
    hc_act_kernel<<<(unsigned)((n + 255) / 256), 256, 0, ST(st)>>>(lo, lr_out, inject, rows, lr,
                                                                  ni, 1.0f / (float)hc);
    return LAUNCHED();
}

/* out[r][d] = (1 / hc) sum_s res[r][s][d], streams in order (qwen4.c
 * taps_hc_mean, llama.cpp's hc_stream_mean): a DFlash draft's tap. */
__global__ void hc_mean_kernel(const float *res, float *out, int rows, int hc, int dim) {
    const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)rows * dim) return;
    const size_t r = t / dim, d = t % dim, row = r * (size_t)hc * dim;
    float acc = 0.0f;
    for (int s = 0; s < hc; s++) acc += res[row + (size_t)s * dim + d];
    out[t] = acc * (1.0f / (float)hc);
}

extern "C" int cu_hc_mean(void *st, const float *res, float *out, int rows, int hc, int dim) {
    const size_t n = (size_t)rows * dim;
    if (n == 0) return 0;
    hc_mean_kernel<<<(unsigned)((n + 255) / 256), 256, 0, ST(st)>>>(res, out, rows, hc, dim);
    return LAUNCHED();
}

/* out[r][d] = (1 / hc) sum_s xn[r][s][d] sigmoid(gate[r][s][d]), streams in
 * order (qwen4.c hc_mix). */
__global__ void hc_mix_kernel(const float *xn, const float *gate, float *out, int rows, int hc,
                              int dim) {
    const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)rows * dim) return;
    const size_t r = t / dim, d = t % dim, row = r * (size_t)hc * dim;
    float acc = 0.0f;
    for (int s = 0; s < hc; s++) {
        const size_t o = row + (size_t)s * dim + d;
        acc += xn[o] * sigm(gate[o]);
    }
    out[t] = acc * (1.0f / (float)hc);
}

extern "C" int cu_hc_mix(void *st, const float *xn, const float *gate, float *out, int rows, int hc,
                         int dim) {
    const size_t n = (size_t)rows * dim;
    if (n == 0) return 0;
    hc_mix_kernel<<<(unsigned)((n + 255) / 256), 256, 0, ST(st)>>>(xn, gate, out, rows, hc, dim);
    return LAUNCHED();
}

/* res[r][s][d] += 2 sigmoid(inject[r][s]) y[r][d] (qwen4.c hc_combine);
 * inject NULL: res[r][s][d] = y[r][d] (the embedding into every stream). */
__global__ void hc_combine_kernel(float *res, const float *y, const float *inject, int rows, int hc,
                                  int dim) {
    const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)rows * hc * dim) return;
    const size_t r = t / ((size_t)hc * dim), s = t / dim % hc, d = t % dim;
    const float v = y[r * dim + d];
    if (!inject) res[t] = v;
    else res[t] += 2.0f * sigm(inject[r * hc + s]) * v;
}

extern "C" int cu_hc_combine(void *st, float *res, const float *y, const float *inject, int rows,
                             int hc, int dim) {
    const size_t n = (size_t)rows * hc * dim;
    if (n == 0) return 0;
    hc_combine_kernel<<<(unsigned)((n + 255) / 256), 256, 0, ST(st)>>>(res, y, inject, rows, hc,
                                                                      dim);
    return LAUNCHED();
}

/* A block per (row, stream) of the n-gram embedding's gate (qwen4.c
 * ple_apply step 3): key's and res's streams normed (by nk and nq), their
 * dot over sqrt(dim), g = sigmoid(sign(dot) sqrt(max(|dot|, 1e-6))), gv's
 * stream = v g. key is normed in place. */
__global__ void ple_gate_kernel(float *key, const float *res, const float *val, const float *nk,
                                const float *nq, float *gv, int hc, int dim, float eps) {
    const size_t row = blockIdx.x / hc, o = (size_t)blockIdx.x * dim;
    const size_t gs = (size_t)(blockIdx.x % hc) * dim;
    float sk = 0.0f, sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        sk += key[o + i] * key[o + i];
        sq += res[o + i] * res[o + i];
    }
    sk = block_sum(sk);
    sq = block_sum(sq);
    const float ck = 1.0f / sqrtf(sk / (float)dim + eps), cq = 1.0f / sqrtf(sq / (float)dim + eps);
    float dot = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float kn = key[o + i] * ck * nk[gs + i];
        key[o + i] = kn;
        dot += kn * (res[o + i] * cq * nq[gs + i]);
    }
    dot = block_sum(dot) / sqrtf((float)dim);
    const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
    const float g = sigm(dot > 0.0f ? mag : (dot < 0.0f ? -mag : 0.0f));
    for (int i = threadIdx.x; i < dim; i += blockDim.x) gv[o + i] = val[row * dim + i] * g;
}

extern "C" int cu_ple_gate(void *st, float *key, const float *res, const float *val,
                           const float *nk, const float *nq, float *gv, int rows, int hc, int dim,
                           float eps) {
    if (rows <= 0) return 0;
    ple_gate_kernel<<<(unsigned)(rows * hc), 256, 0, ST(st)>>>(key, res, val, nk, nq, gv, hc, dim,
                                                              eps);
    return LAUNCHED();
}

/* A thread per channel c of hc * dim walks the step's rows in step order
 * (ord): res[r][c] += gv[r][c] + silu(w[c][k-1] cn[r][c] + sum_j w[c][j]
 * hist(pos - (k - 1 - j) dil)), then hist(pos) = cn[r][c]. The history is
 * a ring of (k - 1) dil + 1 rows a slot keyed by position (hist [slot][kh
 * + 1][C], row pos % (kh + 1)), so writing pos keeps pos - kh; a position
 * before 0 reads 0, so a sequence needs no reset, and a row run again
 * (no later position run since) reads what it read the first time. */
__global__ void ple_conv_kernel(float *res, const float *gv, const float *cn, float *hist,
                                const float *w, const int *pos, const int *slot,
                                const int *ord, int rows, int C, int K, int dil) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int kr = (K - 1) * dil + 1;
    for (int k = 0; k < rows; k++) {
        const int r = ord[k], p = pos[r];
        float *hs = hist + (size_t)slot[r] * kr * C;
        const size_t o = (size_t)r * C + c;
        float acc = w[(size_t)c * K + K - 1] * cn[o];
        for (int j = 0; j < K - 1; j++) {
            const int q = p - (K - 1 - j) * dil;
            if (q >= 0) acc += w[(size_t)c * K + j] * hs[(size_t)(q % kr) * C + c];
        }
        res[o] += gv[o] + acc * sigm(acc);
        hs[(size_t)(p % kr) * C + c] = cn[o];
    }
}

extern "C" int cu_ple_conv(void *st, float *res, const float *gv, const float *cn, float *hist,
                           const float *w, const int *pos, const int *slot, const int *ord,
                           int rows, int c, int k, int dil) {
    if (rows <= 0) return 0;
    if (k < 2 || dil < 1) return -1;
    ple_conv_kernel<<<(unsigned)((c + 255) / 256), 256, 0, ST(st)>>>(res, gv, cn, hist, w, pos,
                                                                    slot, ord, rows, c, k, dil);
    return LAUNCHED();
}

/* ── Qwen4's sparse attention indexer (transformer/qwen4_qsa.h) ────────── */

#define QSA_THREADS 256

/* The raw keys kraw [rows][d] into each row's slot's keys raw [slot][max_seq][d]
 * at its position (a block per row). */
__global__ void qsa_raw_kernel(const float *kraw, float *raw, const int *pos, const int *slot,
                               int d, int max_seq) {
    const int r = blockIdx.x;
    float *rw = raw + ((size_t)slot[r] * max_seq + (size_t)pos[r]) * d;
    for (int i = threadIdx.x; i < d; i += blockDim.x) rw[i] = kraw[(size_t)r * d + i];
}

/* A block per row whose position completes a block of ratio cells: that
 * block's pooled key [slot][max_seq / ratio + 1][d], the mean of its raw
 * keys in member order (qwen4_qsa_store: the sum, then times 1 / ratio),
 * RMS-normed by kn, NEOX-rotated over rot dims at the block's first cell.
 * It runs after qsa_raw_kernel's launch, so the step's own raw keys are in. */
__global__ void qsa_pool_kernel(const float *raw, float *pooled, const float *kn,
                                const float *freq, const int *pos, const int *slot, int d,
                                int ratio, int max_seq, int rot, float eps) {
    __shared__ float pk[512];
    const int r = blockIdx.x, p = pos[r], t = threadIdx.x;
    if ((p + 1) % ratio != 0) return;
    const size_t nb = (size_t)max_seq / ratio + 1;
    const float *rw = raw + (size_t)slot[r] * max_seq * d;
    const int first = p - ratio + 1;
    for (int i = t; i < d; i += blockDim.x) {
        float s = rw[(size_t)first * d + i];
        for (int c = 1; c < ratio; c++) s += rw[(size_t)(first + c) * d + i];
        pk[i] = s * (1.0f / (float)ratio);
    }
    float ss = 0.0f;
    for (int i = t; i < d; i += blockDim.x) ss += pk[i] * pk[i];
    ss = block_sum(ss);
    const float sc = 1.0f / sqrtf(ss / (float)d + eps);
    __syncthreads();
    for (int i = t; i < d; i += blockDim.x) pk[i] = pk[i] * sc * kn[i];
    __syncthreads();
    float *po = pooled + ((size_t)slot[r] * nb + (size_t)(p / ratio)) * d;
    const int half_ = rot / 2;
    for (int i = t; i < d; i += blockDim.x) {
        float v = pk[i];
        if (i < rot) {
            const int j = i < half_ ? i : i - half_;
            const float th = (float)first * freq[j], c = cosf(th), s = sinf(th);
            v = i < half_ ? pk[j] * c - pk[j + half_] * s : pk[j] * s + pk[j + half_] * c;
        }
        po[i] = v;
    }
}

extern "C" int cu_qsa_store(void *st, const float *kraw, float *raw, float *pooled, const float *kn,
                            const float *freq, const int *pos, const int *slot, int rows, int d,
                            int ratio, int max_seq, int rot, float eps) {
    if (rows <= 0) return 0;
    if (d > 512 || ratio < 1 || rot > d) return -1;
    qsa_raw_kernel<<<(unsigned)rows, 128, 0, ST(st)>>>(kraw, raw, pos, slot, d, max_seq);
    qsa_pool_kernel<<<(unsigned)rows, 128, 0, ST(st)>>>(raw, pooled, kn, freq, pos, slot, d, ratio,
                                                       max_seq, rot, eps);
    return LAUNCHED();
}

/* A block per row: the row's visible complete blocks nv = (pos + 1) /
 * ratio scored against its normed, rotated query heads q [rows][nh][d]
 * (qwen4_qsa_pick: sum over heads of relu(q_h . pooled_b) times 1 /
 * sqrt(d), each dot in index order), and when nv passes the budget n_top
 * the n_top best blocks (every block above the n_top-th score, then
 * blocks at it, earliest first), each expanded to its ratio cells in
 * block order, then the tail (the newest (pos + 1) % ratio cells), into
 * sel [rows][stride], their count into nsel (0: dense, every cell). The
 * n_top-th score: a binary search over the scores' order-preserving
 * integer keys, so the count of scores above it and the cut are exact. */
__global__ void __launch_bounds__(QSA_THREADS) qsa_pick_kernel(
    const float *q, const float *pooled, const int *pos, const int *slot, float *score, int *sel,
    int *nsel, int nh, int d, int ratio, int n_top, int max_seq, int stride) {
    __shared__ int cnt[QSA_THREADS / 32];
    __shared__ unsigned cut_k;
    __shared__ int above;
    const int r = blockIdx.x, t = threadIdx.x, lane = t & 31, w = t >> 5;
    const int p = pos[r], nv = (p + 1) / ratio;
    if (nv <= n_top) {
        if (t == 0) nsel[r] = 0;
        return;
    }
    const size_t nb = (size_t)max_seq / ratio + 1;
    const float *pb = pooled + (size_t)slot[r] * nb * d;
    const float *qr = q + (size_t)r * nh * d, wsc = 1.0f / sqrtf((float)d);
    float *sc = score + (size_t)r * nb;
    /* Step 1: each block's score, a warp a block (the CPU's tn_vec_dot is a
     * SIMD sum too: a score may differ from it in its last bits, so a pick
     * may part from the CPU's only at a near tie). */
    for (int b = w; b < nv; b += QSA_THREADS / 32) {
        float s = 0.0f;
        for (int h = 0; h < nh; h++) {
            float qk = 0.0f;
            for (int i = lane; i < d; i += 32) qk += qr[(size_t)h * d + i] * pb[(size_t)b * d + i];
            qk = warp_sum(qk);
            s += (qk > 0.0f ? qk : 0.0f) * wsc;
        }
        if (lane == 0) sc[b] = s;
    }
    __syncthreads();
    /* Step 2: the n_top-th largest score's key by bisection over 32 bits. */
    unsigned lo = 0, hi = 0xffffffffu;
    while (lo < hi) {
        const unsigned mid = lo + (hi - lo) / 2 + 1;
        int c = 0;
        for (int b = t; b < nv; b += QSA_THREADS) {
            const unsigned u = __float_as_uint(sc[b]);
            const unsigned key = u & 0x80000000u ? ~u : u | 0x80000000u;
            c += key >= mid;
        }
        for (int o = 16; o > 0; o >>= 1) c += CU_SHFL_XOR(c, o);
        if (lane == 0) cnt[w] = c;
        __syncthreads();
        int tot = 0;
        for (int i = 0; i < QSA_THREADS / 32; i++) tot += cnt[i];
        __syncthreads();
        if (tot >= n_top) lo = mid;
        else hi = mid - 1;
    }
    if (t == 0) {
        cut_k = lo;
        int a = 0;
        for (int b = 0; b < nv; b++) {
            const unsigned u = __float_as_uint(sc[b]);
            a += (u & 0x80000000u ? ~u : u | 0x80000000u) > lo;
        }
        above = a;
    }
    __syncthreads();
    /* Step 3, one thread (block order): the picks' cells, then the tail. */
    if (t != 0) return;
    int ties = n_top - above, n = 0;
    int *sr = sel + (size_t)r * stride;
    for (int b = 0; b < nv; b++) {
        const unsigned u = __float_as_uint(sc[b]);
        const unsigned key = u & 0x80000000u ? ~u : u | 0x80000000u;
        if (key < cut_k || (key == cut_k && ties-- <= 0)) continue;
        for (int i = 0; i < ratio; i++) sr[n++] = b * ratio + i;
    }
    for (int c = nv * ratio; c <= p; c++) sr[n++] = c;
    nsel[r] = n;
}

extern "C" int cu_qsa_pick(void *st, const float *q, const float *pooled, const int *pos,
                           const int *slot, float *score, int *sel, int *nsel, int rows, int nh,
                           int d, int ratio, int n_top, int max_seq, int stride) {
    if (rows <= 0) return 0;
    qsa_pick_kernel<<<(unsigned)rows, QSA_THREADS, 0, ST(st)>>>(q, pooled, pos, slot, score, sel,
                                                               nsel, nh, d, ratio, n_top, max_seq,
                                                               stride);
    return LAUNCHED();
}

/* Attention of the rows with picks (nsel[r] > 0) over their cells only (a
 * block per (row, query head), the cells' scores, softmax, weighted sum of
 * V, as q35_full_head's sparse branch), written over out's rows; the rows
 * with nsel 0 keep the dense attention's output. K and V in the cache's
 * layout (F16, or 8-bit codes and scales). */
template <int HD, bool Q8>
__global__ void __launch_bounds__(128) attn_sel_kernel(
    const float *q, const void *kc, const void *vc, const __half *ksc, const __half *vsc,
    const int *tbl, const int *sel, const int *nsel, float *out, int nq, int nk, int max_seq,
    int kv_ofs, int pos_elems, int stride, float scale) {
    const int r = blockIdx.x, h = blockIdx.y, t = threadIdx.x, ns = nsel[r];
    if (ns <= 0) return;
    extern __shared__ float att[];   /* [stride]: the cells' scores, then weights */
    __shared__ float qs[HD];
    __shared__ float red[4];
    const int kvh = h / (nq / nk);
    for (int i = t; i < HD; i += blockDim.x) qs[i] = q[((size_t)r * nq + h) * HD + i];
    __syncthreads();
    (void)max_seq;
    const int *sr = sel + (size_t)r * stride;
    /* Scores: a thread a cell. */
    float mx = -3.402823e38f;
    for (int c = t; c < ns; c += blockDim.x) {
        const size_t kr = kv_at(tbl, r, sr[c], pos_elems, kv_ofs, kvh, HD);
        float s = 0.0f;
        for (int e = 0; e < HD; e += 8) {
            float4 a, b;
            kv_load8<Q8>(kc, ksc, kr + e, a, b);
            s += a.x * qs[e] + a.y * qs[e + 1] + a.z * qs[e + 2] + a.w * qs[e + 3] +
                 b.x * qs[e + 4] + b.y * qs[e + 5] + b.z * qs[e + 6] + b.w * qs[e + 7];
        }
        s *= scale;
        att[c] = s;
        mx = fmaxf(mx, s);
    }
    mx = warp_max(mx);
    if ((t & 31) == 0) red[t >> 5] = mx;
    __syncthreads();
    mx = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    __syncthreads();
    float z = 0.0f;
    for (int c = t; c < ns; c += blockDim.x) {
        const float e = expf(att[c] - mx);
        att[c] = e;
        z += e;
    }
    z = block_sum(z);
    __syncthreads();
    /* Values: a thread a dim (HD up to 256: 2 dims a thread at 128 threads). */
    for (int i = t; i < HD; i += blockDim.x) {
        float acc = 0.0f;
        for (int c = 0; c < ns; c++) {
            const size_t o = kv_at(tbl, r, sr[c], pos_elems, kv_ofs, kvh, HD) + i;
            const float v = Q8 ? (float)((const int8_t *)vc)[o] * __half2float(vsc[o / 32])
                               : __half2float(((const __half *)vc)[o]);
            acc += att[c] * v;
        }
        out[((size_t)r * nq + h) * HD + i] = acc / z;
    }
}

extern "C" int cu_attention_sel(void *st, const float *q, const void *kc, const void *vc,
                                const CuKvScales *sc, const int *tbl, const int *sel,
                                const int *nsel, float *out, int rows, int nq, int nk, int hd,
                                int max_seq, int kv_ofs, int pos_elems, int stride, float scale) {
    if (rows <= 0) return 0;
    if ((size_t)stride * 4 > 40 * 1024) return -1;   /* the cells' scores in shared memory */
    const dim3 g((unsigned)rows, (unsigned)nq);
    const size_t shm = (size_t)stride * 4;
    const __half *ks = sc ? (const __half *)sc->k : NULL, *vs = sc ? (const __half *)sc->v : NULL;
#define SEL_LAUNCH(H)                                                                           \
    do {                                                                                        \
        if (sc) attn_sel_kernel<H, true><<<g, 128, shm, ST(st)>>>(q, kc, vc, ks, vs, tbl,   \
                    sel, nsel, out, nq, nk, max_seq, kv_ofs, pos_elems, stride, scale);         \
        else attn_sel_kernel<H, false><<<g, 128, shm, ST(st)>>>(q, kc, vc, ks, vs, tbl,     \
                    sel, nsel, out, nq, nk, max_seq, kv_ofs, pos_elems, stride, scale);         \
    } while (0)
    if (hd == 64) SEL_LAUNCH(64);
    else if (hd == 128) SEL_LAUNCH(128);
    else if (hd == 256) SEL_LAUNCH(256);
    else return -1;
#undef SEL_LAUNCH
    return LAUNCHED();
}

/* Greedy sampling on the device (row 5-193): block r writes ids[r], the
 * index sample_argmax (sampling/argmax.c) picks from row r of logits:
 * the first index of the largest value, a NaN never chosen unless
 * logits[0] is (every compare is a strict >, seeded with element 0).
 * Each thread keeps the first maximum of its strided elements; the merge
 * takes the larger value, and on equal values the lower index, which is
 * the first maximum overall whatever the thread count. */
#define ARGMAX_THREADS 256
__global__ void __launch_bounds__(ARGMAX_THREADS)
argmax_kernel(const float *__restrict__ logits, int *__restrict__ ids, int n, size_t pitch) {
    __shared__ float sv[ARGMAX_THREADS];
    __shared__ int si[ARGMAX_THREADS];
    const float *l = logits + (size_t)blockIdx.x * pitch;
    float bv = l[0];
    int bi = 0;
    for (int i = (int)threadIdx.x; i < n; i += ARGMAX_THREADS) {
        float v = l[i];
        if (v > bv) { bv = v; bi = i; }
    }
    sv[threadIdx.x] = bv;
    si[threadIdx.x] = bi;
    __syncthreads();
    for (int s = ARGMAX_THREADS / 2; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) {
            float v = sv[threadIdx.x + s];
            int i = si[threadIdx.x + s];
            if (v > sv[threadIdx.x] || (v == sv[threadIdx.x] && i < si[threadIdx.x])) {
                sv[threadIdx.x] = v;
                si[threadIdx.x] = i;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) ids[blockIdx.x] = si[0];
}

extern "C" int cu_argmax(void *st, const float *logits, int *ids, int rows, int n, size_t pitch) {
    if (rows <= 0 || n <= 0) return 0;
    argmax_kernel<<<(unsigned)rows, ARGMAX_THREADS, 0, ST(st)>>>(logits, ids, n, pitch);
    return LAUNCHED();
}

/* -inf at each of list[0] offsets list[1..] (at most max of them): one
 * thread an entry, grid-stride, so the count may change between replays
 * of a captured launch. */
__global__ void mask_ids_kernel(float *__restrict__ logits, const int *__restrict__ list, int max) {
    const int k = min(list[0], max);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < k; i += gridDim.x * blockDim.x)
        logits[list[1 + i]] = -INFINITY;
}

extern "C" int cu_mask_ids(void *st, float *logits, const int *list, int max) {
    if (max <= 0) return 0;
    const unsigned blocks = (unsigned)((max + ARGMAX_THREADS - 1) / ARGMAX_THREADS);
    mask_ids_kernel<<<blocks < 32 ? blocks : 32, ARGMAX_THREADS, 0, ST(st)>>>(logits, list, max);
    return LAUNCHED();
}

/* ── Trellis codes (2026-11-23) ───────────────────────────────────────────
 * LookAtMyQuant's row trellis codes (quant/trellis.h); the design of its
 * CUDA decode kernels (runtime_cuda/inkling/gemv.py and matvec.ptx; MIT,
 * Copyright (c) 2026 Shin Megami Boson; see NOTICE): a chunk of 8 columns
 * reads one 64-bit window of the row's bit stream and takes each 12-bit
 * state with fixed shifts. */

/* The 64 stream bits of row (words long) from the word holding bit `bit`. */
static __device__ __forceinline__ unsigned long long tr_window(const uint32_t *row, uint32_t words, uint32_t bit) {
    uint32_t w = bit >> 5;
    unsigned long long v = __ldg(row + w);
    if (w + 1 < words) v |= (unsigned long long)__ldg(row + w + 1) << 32;
    return v >> (bit & 31u);
}

/* out[r] = H (s .* x[r]) (quant/rht.h): a block per row, the signed row in
 * shared memory (n floats, dynamic). For p > 2 each row of its [a][p] view
 * then becomes sum_l row[l] B[j][l] in the CPU's order (bt = B^T, entries
 * -1, 0 and 1: exact products), blockDim / p rows a pass, then the
 * butterflies along a, as tr_rht: the CPU's bits. p <= blockDim. */
__global__ void tr_rht_kernel(const float *x, float *out, const uint32_t *signs, const float *bt, int n, int a,
                              int p, float norm) {
    extern __shared__ float s[];
    const float *xr = x + (size_t)blockIdx.x * n;
    for (int e = threadIdx.x; e < n; e += blockDim.x)
        s[e] = (__ldg(signs + (e >> 5)) >> (e & 31)) & 1u ? -xr[e] : xr[e];
    __syncthreads();
    if (p > 2) {
        const int R = blockDim.x / p, i0 = threadIdx.x / p, j = threadIdx.x % p;
        for (int base = 0; base < a; base += R) {
            const int i = base + i0;
            const bool live = i0 < R && i < a;
            float acc = 0.0f;
            if (live)
                for (int l = 0; l < p; l++) acc = __fadd_rn(acc, __fmul_rn(__ldg(bt + l * p + j), s[i * p + l]));
            __syncthreads();
            if (live) s[i * p + j] = acc;
            __syncthreads();
        }
    }
    int rows = p <= 2 ? n : a, width = p <= 2 ? 1 : p;
    for (int h = 1; h < rows; h <<= 1) {
        int hw = h * width;
        for (int q = threadIdx.x; q < n / 2; q += blockDim.x) {
            int u = (q / hw) * 2 * hw + q % hw, v = u + hw;
            float l = s[u], r = s[v];
            s[u] = l + r;
            s[v] = l - r;
        }
        __syncthreads();
    }
    float *o = out + (size_t)blockIdx.x * n;
    for (int e = threadIdx.x; e < n; e += blockDim.x) o[e] = s[e] * norm;
}

#ifndef TR_RHT_THREADS
#define TR_RHT_THREADS 576   /* RTX 3070 Ti sweep of 256, 576, 1024 (2026-11-23) */
#endif
extern "C" int cu_tr_rht(void *st, const float *x, float *out, const uint32_t *signs, const float *bt, int n,
                         int a, int p, float norm, int rows) {
    /* The default dynamic shared limit, and a thread per Paley output. */
    if ((size_t)n * 4 > 48 * 1024 || p > TR_RHT_THREADS) return -1;
    tr_rht_kernel<<<(unsigned)rows, TR_RHT_THREADS, (size_t)n * 4, ST(st)>>>(x, out, signs, bt, n, a, p, norm);
    return LAUNCHED();
}

/* The trellis GEMV: a warp per WR adjacent weight rows of one row group,
 * lane L taking chunks L, L + 32, ... of all WR rows, so one load of x (32
 * bytes a chunk, against 3 bytes of codes at k = 3) serves WR rows; R
 * input rows per pass. The table is read through the read-only data
 * cache: on an RTX 3070 Ti that beat staging it in shared memory per block
 * by 20% of a SmolLM2-135M decode step (the 16 KiB copy per block cost
 * more than the L1 misses it saved). Each lane sums a row's chunks in
 * order and the warp sums lanes in a fixed tree, so a row's result does
 * not depend on how many input rows the launch has (batch invariant). */
#define TR_WARPS 8
#ifndef TR_WR
#define TR_WR 2
#endif
template <int R>
__global__ void __launch_bounds__(TR_WARPS * 32)
tr_gemv_kernel(const uint32_t *__restrict__ codes, const float *__restrict__ scales, const int *__restrict__ map,
               const float *__restrict__ table, const float *__restrict__ x, float *__restrict__ out, int n, int d,
               int k, int grows, int rows, int acc) {
    int lane = threadIdx.x & 31;
    int j0 = (blockIdx.x * TR_WARPS + (threadIdx.x >> 5)) * TR_WR;
    if (j0 >= grows) return;
    const uint32_t P = ((uint32_t)n + 31u) / 32u * 32u, words = P / 32u * (uint32_t)k;
    float s[TR_WR][R];
#pragma unroll
    for (int w = 0; w < TR_WR; w++)
#pragma unroll
        for (int r = 0; r < R; r++) s[w][r] = 0.0f;
    for (int c = lane; c < n / 8; c += 32) {
        float4 xa[R], xb[R];
#pragma unroll
        for (int r = 0; r < R; r++)
            if (r < rows) {
                const float4 *xv = (const float4 *)(x + (size_t)r * n + (size_t)c * 8);
                xa[r] = xv[0];
                xb[r] = xv[1];
            }
        const uint32_t bit = (P - 8u - 8u * (uint32_t)c) * (uint32_t)k;
#pragma unroll
        for (int w = 0; w < TR_WR; w++) {
            const int j = min(j0 + w, grows - 1);
            unsigned long long v = tr_window(codes + (size_t)j * words, words, bit);
            float wv[8];
#pragma unroll
            for (int i = 0; i < 8; i++) wv[i] = __ldg(table + ((uint32_t)(v >> ((7 - i) * k)) & 4095u));
#pragma unroll
            for (int r = 0; r < R; r++)
                if (r < rows) {
                    float4 a = xa[r], b = xb[r];
                    float t = wv[0] * a.x + wv[1] * a.y + wv[2] * a.z + wv[3] * a.w +
                              wv[4] * b.x + wv[5] * b.y + wv[6] * b.z + wv[7] * b.w;
                    s[w][r] += t;
                }
        }
    }
#pragma unroll
    for (int w = 0; w < TR_WR; w++) {
#pragma unroll
        for (int r = 0; r < R; r++) s[w][r] = warp_sum(s[w][r]);
        const int j = j0 + w;
        if (j < grows && lane < rows && lane < R) {
            float v = 0.0f;
#pragma unroll
            for (int r = 0; r < R; r++) if (r == lane) v = s[w][r];
            v *= __ldg(scales + j);
            float *o = out + (size_t)lane * d + (map ? map[j] : j);
            *o = acc ? *o + v : v;
        }
    }
}

extern "C" int cu_tr_gemv(void *st, const uint32_t *codes, const float *scales, const int *map, const float *table,
                          const float *x, float *out, int n, int d, int k, int grows, int rows, int acc) {
    const int per = TR_WARPS * TR_WR;
    dim3 g((unsigned)((grows + per - 1) / per)), b(TR_WARPS * 32);
    for (int r0 = 0; r0 < rows; r0 += CU_GEMV_MAX_ROWS) {
        int nr = rows - r0 < CU_GEMV_MAX_ROWS ? rows - r0 : CU_GEMV_MAX_ROWS;
        const float *xr = x + (size_t)r0 * n;
        float *o = out + (size_t)r0 * d;
        if (nr == 1) tr_gemv_kernel<1><<<g, b, 0, ST(st)>>>(codes, scales, map, table, xr, o, n, d, k, grows, nr, acc);
        else if (nr == 2) tr_gemv_kernel<2><<<g, b, 0, ST(st)>>>(codes, scales, map, table, xr, o, n, d, k, grows, nr, acc);
        else if (nr <= 4) tr_gemv_kernel<4><<<g, b, 0, ST(st)>>>(codes, scales, map, table, xr, o, n, d, k, grows, nr, acc);
        else if (nr <= 8) tr_gemv_kernel<8><<<g, b, 0, ST(st)>>>(codes, scales, map, table, xr, o, n, d, k, grows, nr, acc);
        else tr_gemv_kernel<16><<<g, b, 0, ST(st)>>>(codes, scales, map, table, xr, o, n, d, k, grows, nr, acc);
    }
    return LAUNCHED();
}

/* Rows of one group to F16 at their matrix rows: dst[map(j)][c] =
 * half(table[state] * scale[j]). Thread per 8-column chunk. */
__global__ void tr_dequant_kernel(const uint32_t *codes, const float *scales, const int *map, const float *table,
                                  int n, int k, int grows, __half *dst) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x, per = (size_t)n / 8;
    if (i >= (size_t)grows * per) return;
    int j = (int)(i / per), c = (int)(i % per);
    const uint32_t P = ((uint32_t)n + 31u) / 32u * 32u, words = P / 32u * (uint32_t)k;
    unsigned long long v = tr_window(codes + (size_t)j * words, words, (P - 8u - 8u * (uint32_t)c) * (uint32_t)k);
    float s = scales[j];
    __half2 *o = (__half2 *)(dst + (size_t)(map ? map[j] : j) * n + (size_t)c * 8);
#pragma unroll
    for (int q = 0; q < 4; q++)
        o[q] = __floats2half2_rn(__ldg(table + ((uint32_t)(v >> ((7 - 2 * q) * k)) & 4095u)) * s,
                                 __ldg(table + ((uint32_t)(v >> ((6 - 2 * q) * k)) & 4095u)) * s);
}

extern "C" int cu_tr_dequant_f16(void *st, const uint32_t *codes, const float *scales, const int *map,
                                 const float *table, int n, int k, int grows, void *dst) {
    size_t total = (size_t)grows * (size_t)(n / 8);
    tr_dequant_kernel<<<(unsigned)((total + 255) / 256), 256, 0, ST(st)>>>(codes, scales, map, table, n, k, grows,
                                                                          (__half *)dst);
    return LAUNCHED();
}

/* kq_gemm_kernel's source for one trellis row group (row 5-82): elements
 * 16c .. 16c + 15 of group row j as tr_dequant_kernel decodes them (two
 * 8-element windows, times the row's scale), written at matrix row
 * map[j]. The 4096-entry table goes to shared memory once a block: from
 * global memory its gathers made the 8-row step of SmolLM2-1.7B TR3 47.8
 * ms (T4); staged, 32.7. */
struct KqTrellis {
    const uint32_t *codes;
    const float *scales, *table;
    const int *map;
    int k;
    static constexpr int SMEM = 4096;   /* the 12-bit trellis table, staged once a block */
    static constexpr bool ENTRIES = false;
    __device__ void prepare(float *t) const {
        for (int i = threadIdx.x; i < 4096; i += blockDim.x) t[i] = __ldg(table + i);
    }
    __device__ void load(int n, int j, int c, float4 f[4], const float *t) const {
        const uint32_t P = ((uint32_t)n + 31u) / 32u * 32u, words = P / 32u * (uint32_t)k;
        const float s = __ldg(scales + j);
        float v[16];
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const uint32_t c8 = 2u * (uint32_t)c + (uint32_t)h;
            const uint32_t bit = (P - 8u - 8u * c8) * (uint32_t)k;
            unsigned long long win = tr_window(codes + (size_t)j * words, words, bit);
#pragma unroll
            for (int i = 0; i < 8; i++)
                v[h * 8 + i] = t[(uint32_t)(win >> ((7 - i) * k)) & 4095u] * s;
        }
        f[0] = make_float4(v[0], v[1], v[2], v[3]);
        f[1] = make_float4(v[4], v[5], v[6], v[7]);
        f[2] = make_float4(v[8], v[9], v[10], v[11]);
        f[3] = make_float4(v[12], v[13], v[14], v[15]);
    }
    __device__ int out_row(int j) const { return map ? map[j] : j; }
    __device__ int first(int) const { return 0; }   /* KqExpert only */
    __device__ int in_row(int i) const { return i; }
    __device__ int out_entry(int i) const { return i; }
};

extern "C" int cu_tr_gemm(void *st, const uint32_t *codes, const float *scales, const int *map,
                          const float *table, const void *xh, float *out, int n, int d, int k,
                          int grows, int rows, int acc) {
    if (rows <= 0) return 0;
    if (rows > CU_KQ_MAX_ROWS || n % KQ_K) return -1;
    int nt = rows <= 8 ? 1 : rows <= 16 ? 2 : 4;
    dim3 g((unsigned)((grows + 15) / 16), (unsigned)((rows + 8 * nt - 1) / (8 * nt)));
    dim3 b(KQ_WARPS * 32);
    const KqTrellis src = { codes, scales, table, map, k };
    const __half *x = (const __half *)xh;
    if (nt == 1) kq_gemm_kernel<1><<<g, b, 0, ST(st)>>>(src, x, out, n, grows, rows, d, acc);
    else if (nt == 2) kq_gemm_kernel<2><<<g, b, 0, ST(st)>>>(src, x, out, n, grows, rows, d, acc);
    else kq_gemm_kernel<4><<<g, b, 0, ST(st)>>>(src, x, out, n, grows, rows, d, acc);
    return LAUNCHED();
}

/* ── Encoders (2026-11-25, ROADMAP 5.13) ──────────────────────────────────
 * The kernels cuda/cu_encoder.c runs besides cu_gemv and cuBLAS; the same
 * operations as the Vulkan module's enc_*.comp and the CPU's encoder.c. */

__global__ void enc_ln_kernel(const float *x, const float *w, const float *b, float *out, int n, float eps) {
    const float *xr = x + (size_t)blockIdx.x * n;
    float *o = out + (size_t)blockIdx.x * n;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xr[i];
    const float mean = block_sum(s) / (float)n;
    float v = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { float d = xr[i] - mean; v += d * d; }
    const float inv = 1.0f / sqrtf(block_sum(v) / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float y = (xr[i] - mean) * inv;
        if (w) y *= w[i];
        if (b) y += b[i];
        o[i] = y;
    }
}

extern "C" int cu_enc_layernorm(void *st, const float *x, const float *w, const float *b, float *out, int n,
                                int rows, float eps) {
    if (rows <= 0) return 0;
    enc_ln_kernel<<<(unsigned)rows, 256, 0, ST(st)>>>(x, w, b, out, n, eps);
    return LAUNCHED();
}

static __device__ __forceinline__ float enc_gelu_tanh(float v) {
    return 0.5f * v * (1.0f + tanhf(0.79788456080286535587989211986876f * v * (1.0f + 0.044715f * v * v)));
}

static __device__ __forceinline__ float enc_gelu_erf(float v) { return 0.5f * v * (1.0f + erff(v * 0.70710678118654752440f)); }

/* GELU with erf as the CPU's bert FFN computes it (transformer/encoder.c
 * enc_gelu_erf_vec and enc_exp_neg; the Vulkan module's gelu_erf_bert):
 * Abramowitz and Stegun 7.1.26 for erf(|z|), exp(-z^2) by the same Cephes
 * polynomial with n rounded by truncating y - 0.5, in the same order, so
 * the device and the CPU differ only where their float units do (nvcc
 * contracts to FMA). Within 4.7e-7 of the exact GELU. The clamp is fmaxf:
 * the CPU clamps the float's bits as an unsigned integer only so gcc 13
 * vectorizes its loop, and the two agree on every input but a NaN. */
static __device__ __forceinline__ float enc_exp_neg_cephes(float x) {
    x = fmaxf(x, -87.0f);
    const int ni = (int)(x * 1.44269504088896341f - 0.5f);
    const float n = (float)ni;
    const float f = x - n * 0.693359375f + n * 2.12194440e-4f;
    float p = 1.9875691500e-4f;
    p = p * f + 1.3981999507e-3f;
    p = p * f + 8.3334519073e-3f;
    p = p * f + 4.1665795894e-2f;
    p = p * f + 1.6666665459e-1f;
    p = p * f + 5.0000001201e-1f;
    p = p * f * f + f + 1.0f;
    return p * __int_as_float((ni + 127) << 23);
}

static __device__ __forceinline__ float enc_gelu_erf_bert(float v) {
    const float z = fabsf(v) * 0.70710678118654752440f;
    const float t = 1.0f / (1.0f + 0.3275911f * z);
    float p = 1.061405429f;
    p = p * t - 1.453152027f;
    p = p * t + 1.421413741f;
    p = p * t - 0.284496736f;
    p = p * t + 0.254829592f;
    const float erfc = p * t * enc_exp_neg_cephes(-z * z);
    return 0.5f * (v + fabsf(v) * (1.0f - erfc));
}

/* op as CU_ENC_EW_*: element i of n. */
__global__ void enc_ew_kernel(float *x, const float *y, size_t n, int m, int op, int sub) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    switch (op) {
    case CU_ENC_EW_ADD: x[i] += y[i]; break;
    case CU_ENC_EW_BIAS: x[i] += y[i % (size_t)m]; break;
    case CU_ENC_EW_GELU: x[i] = enc_gelu_erf_bert(x[i]); break;
    case CU_ENC_EW_RELU: x[i] = fmaxf(x[i], 0.0f); break;
    case CU_ENC_EW_MUL_SILU: { float g = y[i]; x[i] *= g / (1.0f + expf(-g)); break; }
    default: {   /* CU_ENC_EW_GLU: value half first */
        size_t r = i / (size_t)m, c = i % (size_t)m, at = r * 2 * (size_t)m + c;
        float a = y[at], g = y[at + (size_t)m];
        float f = sub == 0 ? enc_gelu_tanh(a) : sub == 1 ? enc_gelu_erf(a) : a / (1.0f + expf(-a));
        x[i] = f * g;
    }
    }
}

extern "C" int cu_enc_ew(void *st, float *x, const float *y, size_t n, int m, int op, int sub) {
    if (n == 0) return 0;
    enc_ew_kernel<<<(unsigned)((n + 255) / 256), 256, 0, ST(st)>>>(x, y, n, m, op, sub);
    return LAUNCHED();
}

/* NEOX RoPE from the host's (cos, sin) table cs [position][hd / 2][2]. */
__global__ void enc_rope_kernel(float *q, float *k, const int *pos, const float *cs, int nh, int hd) {
    const int r = blockIdx.x, half_ = hd / 2, total = 2 * nh * half_;
    const float *c = cs + (size_t)pos[r] * half_ * 2;
    for (int t = threadIdx.x; t < total; t += blockDim.x) {
        const int which = t / (nh * half_), h = (t / half_) % nh, i = t % half_;
        float *v = (which ? k : q) + ((size_t)r * nh + h) * hd;
        const float co = c[2 * i], si = c[2 * i + 1], v0 = v[i], v1 = v[i + half_];
        v[i] = v0 * co - v1 * si;
        v[i + half_] = v0 * si + v1 * co;
    }
}

extern "C" int cu_enc_rope(void *st, float *q, float *k, const int *pos, const float *cs, int rows, int nh, int hd) {
    if (rows <= 0) return 0;
    enc_rope_kernel<<<(unsigned)rows, 256, 0, ST(st)>>>(q, k, pos, cs, nh, hd);
    return LAUNCHED();
}

/* Bidirectional attention, one block per (up to QB query rows of one
 * sequence from blk[], head), as enc_attn.comp: each row's key range from
 * lo, hi and the window, the
 * block walking their union in tiles of TK keys staged in shared memory,
 * an online softmax per row in f32. q, k, v, out [n][nh * HD]. */
#define ENC_QB 16
#define ENC_TK 32
#define ENC_THREADS 256

template <int HD>
__global__ void __launch_bounds__(ENC_THREADS)
enc_attn_kernel(const float *__restrict__ q, const float *__restrict__ k, const float *__restrict__ v,
                float *__restrict__ out, const int *__restrict__ lo, const int *__restrict__ hi,
                const int *__restrict__ blk, int nh, int half_window, int blk0, float scale) {
    constexpr int H4 = HD / 4, NO = (ENC_QB * H4 + ENC_THREADS - 1) / ENC_THREADS;
    constexpr int SPT = ENC_QB * ENC_TK / ENC_THREADS;
    __shared__ float4 Qs[ENC_QB * H4], Ks[H4 * ENC_TK], Vs[ENC_TK * H4];
    __shared__ float S[ENC_QB * ENC_TK], Ms[ENC_QB], Cs[ENC_QB], Ls[ENC_QB];
    __shared__ int R0[ENC_QB], R1[ENC_QB], U[2];
    const int i0 = blk[blk0 + (int)blockIdx.x], h = blockIdx.y, tid = threadIdx.x;
    const int nr = min(ENC_QB, hi[i0] - i0), dim = nh * HD;
    if (tid < ENC_QB) {
        int a = 0, b = 0;
        if (tid < nr) {
            const int i = i0 + tid;
            a = lo[i]; b = hi[i];
            if (half_window > 0) { a = max(a, i - half_window); b = min(b, i + half_window + 1); }
        }
        R0[tid] = a; R1[tid] = b;
        Ms[tid] = NEG_BIG; Ls[tid] = 0.0f;
    }
    for (int e = tid; e < ENC_QB * H4; e += ENC_THREADS) {
        const int i = e / H4, d = e % H4;
        float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (i < nr) {
            x = ((const float4 *)(q + (size_t)(i0 + i) * dim + h * HD))[d];
            x.x *= scale; x.y *= scale; x.z *= scale; x.w *= scale;
        }
        Qs[e] = x;
    }
    __syncthreads();
    if (tid == 0) {
        int a = R0[0], b = R1[0];
        for (int i = 1; i < nr; i++) { a = min(a, R0[i]); b = max(b, R1[i]); }
        U[0] = a; U[1] = b;
    }
    float4 acc[NO];
#pragma unroll
    for (int kk = 0; kk < NO; kk++) acc[kk] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    __syncthreads();
    const int st = tid % ENC_TK, si = tid / ENC_TK;
    for (int t0 = U[0]; t0 < U[1]; t0 += ENC_TK) {
        const int nt = min(ENC_TK, U[1] - t0);
        for (int e = tid; e < H4 * ENC_TK; e += ENC_THREADS) {
            const int d = e / ENC_TK, t = e % ENC_TK, t2 = e / H4, d2 = e % H4;
            const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            Ks[e] = t < nt ? ((const float4 *)(k + (size_t)(t0 + t) * dim + h * HD))[d] : z;
            Vs[e] = t2 < nt ? ((const float4 *)(v + (size_t)(t0 + t2) * dim + h * HD))[d2] : z;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < SPT; kk++) {
            const int i = si + kk * (ENC_THREADS / ENC_TK), j = t0 + st;
            float s = 0.0f;
#pragma unroll
            for (int d = 0; d < H4; d++) {
                const float4 a = Qs[i * H4 + d], b = Ks[d * ENC_TK + st];
                s += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
            }
            S[i * ENC_TK + st] = st < nt && j >= R0[i] && j < R1[i] ? s : NEG_BIG;
        }
        __syncthreads();
        if (tid < ENC_QB) {
            float mx = Ms[tid];
            for (int t = 0; t < ENC_TK; t++) mx = fmaxf(mx, S[tid * ENC_TK + t]);
            Cs[tid] = mx == NEG_BIG ? 1.0f : expf(Ms[tid] - mx);
            Ms[tid] = mx;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < SPT; kk++) {
            const int i = si + kk * (ENC_THREADS / ENC_TK);
            const float s = S[i * ENC_TK + st];
            S[i * ENC_TK + st] = s == NEG_BIG ? 0.0f : expf(s - Ms[i]);
        }
        __syncthreads();
        if (tid < ENC_QB) {
            float ls = 0.0f;
            for (int t = 0; t < ENC_TK; t++) ls += S[tid * ENC_TK + t];
            Ls[tid] = Ls[tid] * Cs[tid] + ls;
        }
#pragma unroll
        for (int kk = 0; kk < NO; kk++) {
            const int e = tid + kk * ENC_THREADS;
            if (e < ENC_QB * H4) {
                const int i = e / H4, d = e % H4;
                const float c = Cs[i];
                float4 a = make_float4(acc[kk].x * c, acc[kk].y * c, acc[kk].z * c, acc[kk].w * c);
                for (int t = 0; t < ENC_TK; t++) {
                    const float p = S[i * ENC_TK + t];
                    const float4 b = Vs[t * H4 + d];
                    a.x += p * b.x; a.y += p * b.y; a.z += p * b.z; a.w += p * b.w;
                }
                acc[kk] = a;
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int kk = 0; kk < NO; kk++) {
        const int e = tid + kk * ENC_THREADS;
        if (e < ENC_QB * H4) {
            const int i = e / H4, d = e % H4;
            if (i < nr) {
                const float l = Ls[i] > 0.0f ? 1.0f / Ls[i] : 0.0f;
                ((float4 *)(out + (size_t)(i0 + i) * dim + h * HD))[d] =
                    make_float4(acc[kk].x * l, acc[kk].y * l, acc[kk].z * l, acc[kk].w * l);
            }
        }
    }
}

extern "C" int cu_enc_attn_ok(int hd) { return hd == 32 || hd == 64 || hd == 128; }

extern "C" int cu_enc_attention(void *st, const float *q, const float *k, const float *v,
                                float *out, const int *lo, const int *hi, const int *blk, int nh,
                                int hd, int half_window, int blk0, int n_blk, float scale) {
    if (n_blk <= 0) return 0;
    dim3 g((unsigned)n_blk, (unsigned)nh);
    if (hd == 32)
        enc_attn_kernel<32><<<g, ENC_THREADS, 0, ST(st)>>>(q, k, v, out, lo, hi, blk, nh,
                                                           half_window, blk0, scale);
    else if (hd == 64)
        enc_attn_kernel<64><<<g, ENC_THREADS, 0, ST(st)>>>(q, k, v, out, lo, hi, blk, nh,
                                                           half_window, blk0, scale);
    else if (hd == 128)
        enc_attn_kernel<128><<<g, ENC_THREADS, 0, ST(st)>>>(q, k, v, out, lo, hi, blk, nh,
                                                            half_window, blk0, scale);
    else
        return -1;
    return LAUNCHED();
}

/* ── Tensor parallel (2026-11-30, ROADMAP 5.6) ─────────────────────────────
 * The all-reduce of a TP group's partial sums through host memory that
 * every rank maps (cuda/cu_kernels.h cu_tp_allreduce). A rank's three
 * launches for one sync point c: publish copies its partial into its row
 * of the slot, and its last block to finish raises the rank's flag to c
 * once every block's stores are visible system-wide; wait spins until
 * every rank's flag reached c; reduce adds the ranks' rows in rank order
 * into x, so every rank gets the same bits. Two slots, alternating, are
 * enough: a rank publishes c + 2 into c's slot only after its wait for
 * c + 1, which every other rank passes only after its reduce of c. The
 * sync point lives in device memory (counter[0]; counter[1] counts the
 * publish grid's finished blocks), so a captured graph replays with the
 * next sync point's numbers. Loads and stores of the mapped memory are
 * volatile (PTX relaxed, system scope): no stale cached line. */

static __device__ __forceinline__ size_t tp_slot(unsigned c) { return (size_t)(c & 1u); }

__global__ void tp_publish_kernel(const float *part, float *hbuf, volatile unsigned *flags,
                                  unsigned *counter, int rank, int n_ranks, size_t count) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned c = counter[0] + 1u;
    const size_t row = (tp_slot(c) * (size_t)n_ranks + (size_t)rank) * count;
    if (i < count) ((volatile float *)hbuf)[row + i] = part[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(&counter[1], 1u) == gridDim.x - 1) {
        counter[1] = 0;
        __threadfence_system();
        flags[rank * 32] = c;
    }
}

/* Wall-clock nanoseconds on the device (PTX %globaltimer), unlike
 * clock64(), which counts the SM's current clock. */
static __device__ __forceinline__ long long tp_now_ns(void) {
#if defined(__HIPCC__)
    /* shortcut: wall_clock64() ticks at hipDeviceAttributeWallClockRate, not 1 GHz; scale the
     * budget by it when tensor parallel is enabled on HIP (cu_tp_supported refuses it now). */
    return (long long)wall_clock64();
#else
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return (long long)t;
#endif
}

/* One thread: every rank's flag at the next sync point, or past budget_ns
 * of wall time the error flag; once it is set, later waits return at once
 * (the step fails rather than hangs). Then the sync point advances. */
__global__ void tp_wait_kernel(volatile const unsigned *flags, unsigned *counter, volatile int *err,
                               int n_ranks, long long budget_ns) {
    unsigned c = counter[0] + 1u;
    long long t0 = tp_now_ns();
    for (int r = 0; r < n_ranks && !*err; r++)
        while ((int)(flags[r * 32] - c) < 0)
            if (tp_now_ns() - t0 > budget_ns) {
                *err = 1;
                break;
            }
    __threadfence_system();
    counter[0] = c;
}

/* Thread per float: x[i] += the ranks' hbuf[slot][r][i] summed in rank
 * order (the sync point already advanced by tp_wait_kernel). */
__global__ void tp_reduce_kernel(float *x, const float *hbuf, const unsigned *counter, int n_ranks,
                                 size_t count) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const volatile float *h = (const volatile float *)hbuf +
                              tp_slot(counter[0]) * (size_t)n_ranks * count;
    float s = 0.0f;
    for (int r = 0; r < n_ranks; r++) s += h[(size_t)r * count + i];
    x[i] = x[i] + s;
}

/* Loading a kernel on its first launch (CUDA's lazy module loading, the
 * default since 12.2) may wait for the whole context: with one rank's
 * wait kernel already spinning on ranks not yet launched, that wait ends
 * only at its budget. So the group loads the three kernels before any
 * step. */
extern "C" int cu_tp_kernels_load(void) {
    cudaFuncAttributes a;
    int ok = cudaFuncGetAttributes(&a, tp_publish_kernel) == cudaSuccess &&
             cudaFuncGetAttributes(&a, tp_wait_kernel) == cudaSuccess &&
             cudaFuncGetAttributes(&a, tp_reduce_kernel) == cudaSuccess;
    if (!ok) (void)cudaGetLastError();
    return ok ? 0 : -1;
}

extern "C" int cu_tp_allreduce(void *st, float *x, const float *part, float *hbuf, unsigned *flags,
                               unsigned *counter, int *err, int rank, int n_ranks, size_t count,
                               long long budget_ns) {
    unsigned blocks = (unsigned)((count + 255) / 256);
    tp_publish_kernel<<<blocks, 256, 0, ST(st)>>>(part, hbuf, flags, counter, rank, n_ranks, count);
    tp_wait_kernel<<<1, 1, 0, ST(st)>>>(flags, counter, err, n_ranks, budget_ns);
    tp_reduce_kernel<<<blocks, 256, 0, ST(st)>>>(x, hbuf, counter, n_ranks, count);
    return LAUNCHED();
}
