/*
 * cuda/cu_kernels.cu: see cuda/cu_kernels.h.
 *
 * Compiled without fast math: RoPE's sin and cos and the softmax's exp
 * keep the libm accuracy the CPU reference has.
 */
#include "cuda/cu_kernels.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define ST(s) ((cudaStream_t)(s))
#define LAUNCHED() (cudaPeekAtLastError() == cudaSuccess ? 0 : -1)

static __device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

static __device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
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

/* Elements 16c .. 16c + 15 of weight row j, dequantized into o[4]. The
 * layouts are the header's. */
static __device__ __forceinline__ void load16(const uint8_t *w, int wt, int n, int d, int j, int c,
                                              float4 o[4]) {
    if (wt == CU_WT_F16) {
        const uint4 *p = (const uint4 *)(w + ((size_t)j * n + (size_t)c * 16) * 2);
        uint4 a = __ldg(p), b = __ldg(p + 1);
        o[0] = h2x2(a.x, a.y); o[1] = h2x2(a.z, a.w); o[2] = h2x2(b.x, b.y); o[3] = h2x2(b.z, b.w);
    } else if (wt == CU_WT_Q8_0) {
        uint4 q = __ldg((const uint4 *)(w + (size_t)j * n + (size_t)c * 16));
        const __half *sc = (const __half *)(w + (size_t)d * n);
        float s = __half2float(sc[(size_t)j * (n / 32) + (c >> 1)]);
        o[0] = scale4(s, i8x4(q.x), 0.0f); o[1] = scale4(s, i8x4(q.y), 0.0f);
        o[2] = scale4(s, i8x4(q.z), 0.0f); o[3] = scale4(s, i8x4(q.w), 0.0f);
    } else if (wt == CU_WT_Q4K) {
        uint32_t e = (uint32_t)c * 16u, nb = (uint32_t)n / 256u, b = e / 256u, r = e % 256u;
        const uint8_t *a = w + ((size_t)j * nb + b) * 144u;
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
        uint4 qs = __ldg((const uint4 *)(a + 16u + 32u * q + l0));
        uint32_t sh = 4u * hi;
        o[0] = scale4(s, u8x4((qs.x >> sh) & 0x0f0f0f0fu), m);
        o[1] = scale4(s, u8x4((qs.y >> sh) & 0x0f0f0f0fu), m);
        o[2] = scale4(s, u8x4((qs.z >> sh) & 0x0f0f0f0fu), m);
        o[3] = scale4(s, u8x4((qs.w >> sh) & 0x0f0f0f0fu), m);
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

static __device__ __forceinline__ float dot16(const float4 w[4], const float *x) {
    const float4 *v = (const float4 *)x;
    float4 a = v[0], b = v[1], c = v[2], e = v[3];
    return w[0].x * a.x + w[0].y * a.y + w[0].z * a.z + w[0].w * a.w +
           w[1].x * b.x + w[1].y * b.y + w[1].z * b.z + w[1].w * b.w +
           w[2].x * c.x + w[2].y * c.y + w[2].z * c.z + w[2].w * c.w +
           w[3].x * e.x + w[3].y * e.y + w[3].z * e.z + w[3].w * e.w;
}

/* GEMV: one warp per weight row j, lanes over 16-element chunks, R input
 * rows per pass (the weights are read once for all of them). */
#define GEMV_WARPS 4
template <int R>
__global__ void __launch_bounds__(GEMV_WARPS * 32)
gemv_kernel(const uint8_t *__restrict__ w, int wt, const float *__restrict__ x, float *__restrict__ out,
            int n, int d, int rows, int acc) {
    int lane = threadIdx.x & 31;
    int j = blockIdx.x * GEMV_WARPS + (threadIdx.x >> 5);
    if (j >= d) return;
    float s[R];
#pragma unroll
    for (int r = 0; r < R; r++) s[r] = 0.0f;
    for (int c = lane; c < n / 16; c += 32) {
        float4 wv[4];
        load16(w, wt, n, d, j, c, wv);
#pragma unroll
        for (int r = 0; r < R; r++)
            if (r < rows) s[r] += dot16(wv, x + (size_t)r * n + (size_t)c * 16);
    }
#pragma unroll
    for (int r = 0; r < R; r++) s[r] = warp_sum(s[r]);
    if (lane < rows && lane < R) {
        float v = 0.0f;
#pragma unroll
        for (int r = 0; r < R; r++) if (r == lane) v = s[r];
        float *o = out + (size_t)lane * d + j;
        *o = acc ? *o + v : v;
    }
}

extern "C" int cu_gemv(void *st, const void *w, int wt, const float *x, float *out, int n, int d, int rows,
                       int acc) {
    dim3 g((unsigned)((d + GEMV_WARPS - 1) / GEMV_WARPS)), b(GEMV_WARPS * 32);
    for (int r0 = 0; r0 < rows; r0 += CU_GEMV_MAX_ROWS) {
        int nr = rows - r0 < CU_GEMV_MAX_ROWS ? rows - r0 : CU_GEMV_MAX_ROWS;
        const float *xr = x + (size_t)r0 * n;
        float *o = out + (size_t)r0 * d;
        const uint8_t *wb = (const uint8_t *)w;
        if (nr == 1) gemv_kernel<1><<<g, b, 0, ST(st)>>>(wb, wt, xr, o, n, d, nr, acc);
        else if (nr == 2) gemv_kernel<2><<<g, b, 0, ST(st)>>>(wb, wt, xr, o, n, d, nr, acc);
        else if (nr <= 4) gemv_kernel<4><<<g, b, 0, ST(st)>>>(wb, wt, xr, o, n, d, nr, acc);
        else if (nr <= 8) gemv_kernel<8><<<g, b, 0, ST(st)>>>(wb, wt, xr, o, n, d, nr, acc);
        else gemv_kernel<16><<<g, b, 0, ST(st)>>>(wb, wt, xr, o, n, d, nr, acc);
    }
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

__global__ void f32_to_f16_kernel(const float *x, __half *y, size_t count) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) y[i] = __float2half_rn(x[i]);
}

extern "C" int cu_f32_to_f16(void *st, const float *x, void *dst, size_t count) {
    f32_to_f16_kernel<<<(unsigned)((count + 255) / 256), 256, 0, ST(st)>>>(x, (__half *)dst, count);
    return LAUNCHED();
}

__global__ void rmsnorm_kernel(const float *x, const float *w, float *out, int n, float eps) {
    const float *xr = x + (size_t)blockIdx.x * n;
    float *o = out + (size_t)blockIdx.x * n;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
    ss = block_sum(ss);
    float sc = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) o[i] = xr[i] * sc * w[i];
}

extern "C" int cu_rmsnorm(void *st, const float *x, const float *w, float *out, int n, int rows, float eps) {
    rmsnorm_kernel<<<(unsigned)rows, 256, 0, ST(st)>>>(x, w, out, n, eps);
    return LAUNCHED();
}

/* Block per (row, head), q heads then k heads; hd <= 256 threads. */
__global__ void qk_norm_kernel(float *q, float *k, const float *qn, const float *kn, int nq, int nk, int hd,
                               float eps) {
    int r = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    int isq = h < nq;
    float *x = isq ? q + ((size_t)r * nq + h) * hd : k + ((size_t)r * nk + h - nq) * hd;
    const float *w = isq ? qn : kn;
    float v = i < hd ? x[i] : 0.0f;
    float ss = block_sum(v * v);
    if (i < hd) x[i] = v / sqrtf(ss / (float)hd + eps) * w[i];
}

extern "C" int cu_qk_norm(void *st, float *q, float *k, const float *qn, const float *kn, int rows, int nq,
                          int nk, int hd, float eps) {
    int t = (hd + 31) / 32 * 32;
    qk_norm_kernel<<<dim3((unsigned)rows, (unsigned)(nq + nk)), (unsigned)t, 0, ST(st)>>>(q, k, qn, kn, nq, nk, hd,
                                                                                      eps);
    return LAUNCHED();
}

/* theta = freq_scale * (pos * freq[i]), in the CPU's order (math/rope.c). */
__global__ void rope_kernel(float *q, float *k, const int *pos, const float *freq, int nq, int nk, int hd,
                            int layout, float freq_scale) {
    int r = blockIdx.x, half_ = hd / 2, total = (nq + nk) * half_;
    float fpos = (float)pos[r];
    for (int t = threadIdx.x; t < total; t += blockDim.x) {
        int h = t / half_, i = t % half_;
        float th = freq_scale * (fpos * freq[i]);
        float c = cosf(th), s = sinf(th);
        int a = layout == 1 ? i : 2 * i, b = layout == 1 ? i + half_ : 2 * i + 1;
        float *v = h < nq ? q + ((size_t)r * nq + h) * hd : k + ((size_t)r * nk + (h - nq)) * hd;
        float v0 = v[a], v1 = v[b];
        v[a] = v0 * c - v1 * s;
        v[b] = v0 * s + v1 * c;
    }
}

extern "C" int cu_rope(void *st, float *q, float *k, const int *pos, const float *freq, int rows, int nq, int nk,
                       int hd, int layout, float freq_scale) {
    rope_kernel<<<(unsigned)rows, 256, 0, ST(st)>>>(q, k, pos, freq, nq, nk, hd, layout, freq_scale);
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

/* SiLU as the CPU's tn_silu: x / (1 + exp(-x)). */
__global__ void act_mul_kernel(float *g, const float *u, size_t n, int act) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = g[i];
    float a = act == 1 ? (x > 0.0f ? x * x : 0.0f) : x / (1.0f + expf(-x));
    g[i] = a * u[i];
}

extern "C" int cu_act_mul(void *st, float *g, const float *u, size_t n, int act) {
    act_mul_kernel<<<(unsigned)((n + 255) / 256), 256, 0, ST(st)>>>(g, u, n, act);
    return LAUNCHED();
}

/* Saturated to the F16 range: an inf in the cache would turn every later
 * softmax over it into NaN. */
__global__ void kv_store_kernel(const float *k, const float *v, __half *kc, __half *vc, const int *pos,
                                const int *slot, int nk, int hd, int max_seq, int layer, int n_layers) {
    int r = blockIdx.x, total = nk * hd;
    size_t p = (size_t)pos[r], sl = (size_t)slot[r];
    for (int t = threadIdx.x; t < total; t += blockDim.x) {
        int h = t / hd, e = t % hd;
        size_t o = (((sl * n_layers + layer) * nk + h) * max_seq + p) * hd + e;
        kc[o] = __float2half_rn(fminf(fmaxf(k[(size_t)r * total + t], -65504.0f), 65504.0f));
        vc[o] = __float2half_rn(fminf(fmaxf(v[(size_t)r * total + t], -65504.0f), 65504.0f));
    }
}

extern "C" int cu_kv_store(void *st, const float *k, const float *v, void *kc, void *vc, const int *pos,
                           const int *slot, int rows, int nk, int hd, int max_seq, int layer, int n_layers) {
    kv_store_kernel<<<(unsigned)rows, 256, 0, ST(st)>>>(k, v, (__half *)kc, (__half *)vc, pos, slot, nk, hd,
                                                        max_seq, layer, n_layers);
    return LAUNCHED();
}

/*
 * Attention, one block per (row, KV head, split): the block's warps take
 * tiles of 32 positions in turn, lane l scoring position t0 + l against
 * every query head of the group (K read once per group), with an online
 * softmax per warp; values are added with each lane owning HD / 32 dims.
 * The warps meet in shared memory at the end. With n_split > 1 each split
 * takes a chunk of the positions and writes (acc, max, sum) partials that
 * attn_reduce_kernel combines.
 */
#define ATTN_WARPS 4
#define NEG_BIG (-1e30f)

template <int HD>
static __device__ __forceinline__ void load_v(const __half *row, int lane, float *v) {
    constexpr int DPL = HD / 32;
    const __half *p = row + lane * DPL;
    if (DPL == 2) {
        float2 a = __half22float2(*(const __half2 *)p);
        v[0] = a.x; v[1] = a.y;
    } else if (DPL == 4) {
        uint2 u = *(const uint2 *)p;
        float4 a = h2x2(u.x, u.y);
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
    } else {
        uint4 u = *(const uint4 *)p;
        float4 a = h2x2(u.x, u.y), b = h2x2(u.z, u.w);
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    }
}

template <int HD, int GM>
__global__ void __launch_bounds__(ATTN_WARPS * 32)
attn_kernel(const float *__restrict__ q, const __half *__restrict__ kc, const __half *__restrict__ vc,
            const int *__restrict__ pos, const int *__restrict__ slot, float *__restrict__ out,
            float *__restrict__ part, int nq, int nk, int max_seq, int layer, int n_layers, float scale,
            int n_split) {
    constexpr int DPL = HD / 32;
    __shared__ float qs[GM][HD];
    __shared__ float wm[ATTN_WARPS][GM], wl[ATTN_WARPS][GM];
    __shared__ float wacc[ATTN_WARPS][GM][HD];
    int r = blockIdx.x, kvh = blockIdx.y, sp = blockIdx.z;
    int G = nq / nk, lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    int n_ctx = pos[r] + 1;
    int chunk = (n_ctx + n_split - 1) / n_split;
    int t_beg = sp * chunk, t_end = min(n_ctx, t_beg + chunk);
    for (int i = threadIdx.x; i < GM * HD; i += blockDim.x) {
        int g = i / HD;
        qs[g][i % HD] = g < G ? q[((size_t)r * nq + kvh * G + g) * HD + i % HD] * scale : 0.0f;
    }
    __syncthreads();
    size_t base = (((size_t)slot[r] * n_layers + layer) * nk + kvh) * (size_t)max_seq * HD;
    const __half *kb = kc + base, *vb = vc + base;
    float m[GM], l[GM], acc[GM][DPL];
#pragma unroll
    for (int g = 0; g < GM; g++) {
        m[g] = NEG_BIG; l[g] = 0.0f;
#pragma unroll
        for (int e = 0; e < DPL; e++) acc[g][e] = 0.0f;
    }
    for (int t0 = t_beg + wi * 32; t0 < t_end; t0 += ATTN_WARPS * 32) {
        int t = t0 + lane, valid = t < t_end;
        float sc[GM];
#pragma unroll
        for (int g = 0; g < GM; g++) sc[g] = 0.0f;
        if (valid) {
            const uint4 *kr = (const uint4 *)(kb + (size_t)t * HD);
#pragma unroll 4
            for (int c = 0; c < HD / 8; c++) {
                uint4 u = kr[c];
                float4 a = h2x2(u.x, u.y), b = h2x2(u.z, u.w);
#pragma unroll
                for (int g = 0; g < GM; g++) {
                    if (g < G) {
                        const float *qq = &qs[g][c * 8];
                        sc[g] += a.x * qq[0] + a.y * qq[1] + a.z * qq[2] + a.w * qq[3] +
                                 b.x * qq[4] + b.y * qq[5] + b.z * qq[6] + b.w * qq[7];
                    }
                }
            }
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
            for (int e = 0; e < DPL; e++) acc[g][e] *= corr;
        }
        int nt = min(32, t_end - t0);
        for (int i = 0; i < nt; i++) {
            float v[DPL];
            load_v<HD>(vb + (size_t)(t0 + i) * HD, lane, v);
#pragma unroll
            for (int g = 0; g < GM; g++) {
                if (g >= G) continue;
                float pi = __shfl_sync(0xffffffffu, p[g], i);
#pragma unroll
                for (int e = 0; e < DPL; e++) acc[g][e] += pi * v[e];
            }
        }
    }
    if (lane == 0)
        for (int g = 0; g < GM; g++) { wm[wi][g] = m[g]; wl[wi][g] = l[g]; }
#pragma unroll
    for (int g = 0; g < GM; g++)
#pragma unroll
        for (int e = 0; e < DPL; e++) wacc[wi][g][lane * DPL + e] = acc[g][e];
    __syncthreads();
    for (int i = threadIdx.x; i < G * HD; i += blockDim.x) {
        int g = i / HD, e = i % HD;
        float M = NEG_BIG;
        for (int w = 0; w < ATTN_WARPS; w++) M = fmaxf(M, wm[w][g]);
        float L = 0.0f, A = 0.0f;
        for (int w = 0; w < ATTN_WARPS; w++) {
            float f = expf(wm[w][g] - M);
            L += wl[w][g] * f;
            A += wacc[w][g][e] * f;
        }
        int h = kvh * G + g;
        if (n_split == 1) {
            out[((size_t)r * nq + h) * HD + e] = A / L;
        } else {
            float *pp = part + (((size_t)r * nq + h) * n_split + sp) * (HD + 2);
            pp[e] = A;
            if (e == 0) { pp[HD] = M; pp[HD + 1] = L; }
        }
    }
}

/* Block per (row, head): the splits' partials into out. */
__global__ void attn_reduce_kernel(const float *part, float *out, int nq, int hd, int n_split) {
    int r = blockIdx.x, h = blockIdx.y;
    const float *pp = part + ((size_t)r * nq + h) * n_split * (hd + 2);
    float M = NEG_BIG;
    for (int s = 0; s < n_split; s++) M = fmaxf(M, pp[(size_t)s * (hd + 2) + hd]);
    for (int e = threadIdx.x; e < hd; e += blockDim.x) {
        float L = 0.0f, A = 0.0f;
        for (int s = 0; s < n_split; s++) {
            const float *x = pp + (size_t)s * (hd + 2);
            float f = expf(x[hd] - M);
            L += x[hd + 1] * f;
            A += x[e] * f;
        }
        out[((size_t)r * nq + h) * hd + e] = A / L;
    }
}

template <int HD>
static void attn_launch(dim3 g, cudaStream_t s, int G, const float *q, const __half *kc, const __half *vc,
                        const int *pos, const int *slot, float *out, float *part, int nq, int nk, int max_seq,
                        int layer, int n_layers, float scale, int n_split) {
    if (G <= 1)
        attn_kernel<HD, 1><<<g, ATTN_WARPS * 32, 0, s>>>(q, kc, vc, pos, slot, out, part, nq, nk, max_seq, layer,
                                                         n_layers, scale, n_split);
    else if (G <= 2)
        attn_kernel<HD, 2><<<g, ATTN_WARPS * 32, 0, s>>>(q, kc, vc, pos, slot, out, part, nq, nk, max_seq, layer,
                                                         n_layers, scale, n_split);
    else if (G <= 4)
        attn_kernel<HD, 4><<<g, ATTN_WARPS * 32, 0, s>>>(q, kc, vc, pos, slot, out, part, nq, nk, max_seq, layer,
                                                         n_layers, scale, n_split);
    else
        attn_kernel<HD, 8><<<g, ATTN_WARPS * 32, 0, s>>>(q, kc, vc, pos, slot, out, part, nq, nk, max_seq, layer,
                                                         n_layers, scale, n_split);
}

extern "C" int cu_attn_ok(int hd, int group) {
    return (hd == 64 || hd == 128 || hd == 256) && group >= 1 && group <= 8;
}

extern "C" int cu_attention(void *st, const float *q, const void *kc, const void *vc, const int *pos,
                                  const int *slot, float *out, float *part, int rows, int nq, int nk, int hd,
                                  int max_seq, int layer, int n_layers, float scale, int n_split) {
    int G = nq / nk;
    if (!cu_attn_ok(hd, G)) return -1;
    dim3 g((unsigned)rows, (unsigned)nk, (unsigned)n_split);
    const __half *k = (const __half *)kc, *v = (const __half *)vc;
    if (hd == 64) attn_launch<64>(g, ST(st), G, q, k, v, pos, slot, out, part, nq, nk, max_seq, layer, n_layers, scale, n_split);
    else if (hd == 128) attn_launch<128>(g, ST(st), G, q, k, v, pos, slot, out, part, nq, nk, max_seq, layer, n_layers, scale, n_split);
    else attn_launch<256>(g, ST(st), G, q, k, v, pos, slot, out, part, nq, nk, max_seq, layer, n_layers, scale, n_split);
    if (n_split > 1)
        attn_reduce_kernel<<<dim3((unsigned)rows, (unsigned)nq), (unsigned)(hd < 256 ? hd : 256), 0, ST(st)>>>(
            part, out, nq, hd, n_split);
    return LAUNCHED();
}

__global__ void gather_rows_kernel(const float *src, float *dst, const int *idx, int width) {
    const float *s = src + (size_t)idx[blockIdx.x] * width;
    float *d = dst + (size_t)blockIdx.x * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) d[i] = s[i];
}

extern "C" int cu_gather_rows(void *st, const float *src, float *dst, const int *idx, int count, int width) {
    if (count <= 0) return 0;
    gather_rows_kernel<<<(unsigned)count, 256, 0, ST(st)>>>(src, dst, idx, width);
    return LAUNCHED();
}
