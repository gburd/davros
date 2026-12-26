/*
 * tests/test_vk_ops.c — the Vulkan matmul kernels against a CPU reference
 * (2026-11-11). Needs a Vulkan build (make VULKAN=1); skipped otherwise. Any
 * device works (llvmpipe in CI). DAVROS_VK_DEVICE=n picks a device.
 *
 * matvec (rows <= 16), the tiled matmul and, where the device has
 * cooperative matrices, matmul_cm, for F32, F16, repacked Q8_0, Q4_K and
 * Q6_K weights (the K-quants against the CPU's GGUF dequantizers),
 * with sizes that leave partial tiles at every edge, plain and
 * accumulating. matmul_cm rounds its inputs to f16, so its reference rounds
 * them too; with that the kernels must agree to float accumulation error.
 * Where the device has integer dot products (forced on with DAVROS_VK_IDOT=1
 * so llvmpipe runs it too): quant_q8 + matvec_q8 for Q8_0 weights against a
 * reference that quantizes the activations the same way, for each of the
 * pipelines vk_model.c makes (1, 2, 4, 8 and 16 input rows per pass; steps
 * past 16 rows on the 16-row pass, 2026-11-29), and batch invariance: a
 * row's output is the same bits whichever of them ran it, alone or with
 * 15 or 63 other rows (2026-11-15). matmul_q8, the tiled integer-dot
 * matmul for longer Q8_0 steps (2026-11-29), and matmul_q8_cm, its int8
 * cooperative-matrix form (2026-11-30), against the same reference and for
 * batch invariance across step sizes.
 * Trellis codes (2026-11-23): trellis_rht against tr_rht (same bits),
 * trellis_mv against tr_matmul (float tolerance, and the same bits for a
 * row alone or with 15 others), trellis_dq against tr_decode_row (within
 * one f16 step as F16, the same bits as F32), for one row group and for
 * two groups with row maps,
 * at widths with and without Paley's factor.
 */
#include "test_harness.h"
#include "core/f16.h"
#include "core/gguf_quant.h"
#include "gpu/vk.h"
#include "gpu/vk_model.h"
#include "math/matmul_trellis.h"
#include "math/rope.h"
#include "transformer/moe_router.h"
#include "transformer/mxfp4_dot.h"
#include "quant/rht.h"
#include "quant/trellis.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(DAVROS_HAS_VULKAN)
#include "gpu/vk_shaders.h"

typedef struct { uint64_t w, x, out; uint32_t n, d, rows, wtype, accumulate; uint32_t pad; } PMatmul;

static uint32_t rng = 12345;
static float frand(void) { rng = rng * 1664525u + 1013904223u; return (float)((rng >> 8) & 0xffff) / 32768.0f - 1.0f; }

/* float -> f16 bits, round to nearest even (normal range only: test data is small). */
static uint16_t to_f16(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int e = (int)((u >> 23) & 0xff) - 127 + 15;
    if (e <= 0) return (uint16_t)sign;             /* tiny -> 0 */
    uint32_t m = u & 0x7fffffu, hm = m >> 13, rem = m & 0x1fffu;
    uint32_t h = sign | ((uint32_t)e << 10) | hm;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1))) h++;
    return (uint16_t)h;
}
static float from_f16(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ffu, u;
    if (e == 0) u = sign;                           /* zeros (no subnormals in test data) */
    else u = sign | ((e - 15 + 127) << 23) | (m << 13);
    float f; memcpy(&f, &u, 4);
    return f;
}
static float r16(float f) { return from_f16(to_f16(f)); }

/* Shader weight types 3 and 4 (kquant.glsl): Q4_K blocks as in GGUF;
 * Q6_K as GGUF blocks of 210 bytes on the host, uploaded split in two
 * planes (q6k_planes). Their values come from the CPU's dequantizers. */
#define WT_Q4K 3
#define WT_Q6K 4
#define WT_Q5K 7   /* Q5_K blocks as GGUF stores them (kquant.glsl) */
#define WT_MXFP4 8 /* MXFP4 blocks as GGUF stores them, experts only (moe_w.glsl) */
#define WT_Q5_0 9  /* Q5_0 and Q5_1 blocks, experts only (moe_w.glsl, vk_q5_planes) */
#define WT_Q5_1 10
static const int KQ_TYPES[3] = { WT_Q4K, WT_Q6K, WT_Q5K };   /* the 8-bit K-quant kernels' */
static const char *kq_name(int wt) {
    return wt == WT_Q4K ? "q4_k" : wt == WT_Q6K ? "q6_k" : "q5_k";
}
static float *kq_deq;   /* make_w's K-quant matrix, dequantized, [d][n] */

/* Weight j, element k as the kernels see it. */
static float wval(int wt, const void *w, int n, int d, int j, int k) {
    if (wt >= WT_Q4K) return kq_deq[(size_t)j * n + k];   /* K-quants and MXFP4 */
    if (wt == 0) return ((const float *)w)[(size_t)j * n + k];
    if (wt == 1) return from_f16(((const uint16_t *)w)[(size_t)j * n + k]);
    const int8_t *q = (const int8_t *)w;
    const uint16_t *sc = (const uint16_t *)((const char *)w + (size_t)n * d);
    return from_f16(sc[(size_t)j * (n / 32) + k / 32]) * (float)q[(size_t)j * n + k];
}

static size_t wbytes(int wt, int n, int d) {
    size_t e = (size_t)n * d;
    if (wt == WT_MXFP4) return e / 32 * 17;
    if (wt == WT_Q5_0 || wt == WT_Q5_1) return e / 32 * (wt == WT_Q5_0 ? 22 : 24);
    if (wt == WT_Q4K) return e / 256 * 144;
    if (wt == WT_Q5K) return e / 256 * 176;
    if (wt == WT_Q6K) return e / 256 * 210;
    return wt == 0 ? e * 4 : wt == 1 ? e * 2 : e + (size_t)d * (n / 32) * 2;
}

/* A random Q4_K or Q6_K matrix: random quants and scales, block scales
 * small enough that the products stay well inside f16 (matmul_cm). */
static void *make_kq(int wt, int n, int d) {
    size_t nb = (size_t)n * d / 256, bb = wt == WT_Q4K ? 144 : wt == WT_Q5K ? 176 : 210;
    unsigned char *w = (unsigned char *)malloc(nb * bb);
    for (size_t i = 0; i < nb * bb; i++) { rng = rng * 1664525u + 1013904223u; w[i] = (unsigned char)(rng >> 24); }
    for (size_t b = 0; b < nb; b++) {
        unsigned char *k = w + b * bb;
        uint16_t s0 = to_f16(0.002f + 0.002f * (frand() + 1.0f)), s1 = to_f16(0.004f * (frand() + 1.0f));
        if (wt == WT_Q4K || wt == WT_Q5K) { memcpy(k, &s0, 2); memcpy(k + 2, &s1, 2); }
        else memcpy(k + 208, &s0, 2);
    }
    free(kq_deq);
    kq_deq = (float *)malloc((size_t)n * d * sizeof(float));
    if (wt == WT_Q4K) gguf_dequant_q4_k(kq_deq, w, (size_t)n * d);
    else if (wt == WT_Q5K) gguf_dequant_q5_k(kq_deq, w, (size_t)n * d);
    else gguf_dequant_q6_k(kq_deq, w, (size_t)n * d);
    return w;
}

/* Q6_K blocks into the device layout (vk_model.c q6k_split): the 192
 * quant bytes of every block, then per block 16 scales and the f32 d. */
static void *q6k_planes(const void *w, int n, int d) {
    size_t nb = (size_t)n * d / 256;
    unsigned char *h = (unsigned char *)malloc(nb * 212);
    const unsigned char *s = (const unsigned char *)w;
    for (size_t i = 0; i < nb; i++) {
        memcpy(h + i * 192, s + i * 210, 192);
        memcpy(h + nb * 192 + i * 20, s + i * 210 + 192, 16);
        uint16_t f; memcpy(&f, s + i * 210 + 208, 2);
        float v = from_f16(f);
        memcpy(h + nb * 192 + i * 20 + 16, &v, 4);
    }
    return h;
}

/* A random MXFP4 matrix (GPT-OSS's experts): random codes, exponents 120..129 (scales 2^-9 ..
 * 2^0, as the 20B's experts' range), the reference from the CPU's tn_dequant_mxfp4. */
static void *make_mxfp4(int n, int d) {
    size_t nb = (size_t)n * d / 32;
    unsigned char *w = (unsigned char *)malloc(nb * 17);
    for (size_t i = 0; i < nb * 17; i++) {
        rng = rng * 1664525u + 1013904223u;
        w[i] = (unsigned char)(rng >> 24);
    }
    for (size_t b = 0; b < nb; b++) w[b * 17] = (unsigned char)(120 + (w[b * 17] % 10));
    free(kq_deq);
    kq_deq = (float *)malloc((size_t)n * d * sizeof(float));
    tn_dequant_mxfp4(kq_deq, w, (size_t)n * d);
    return w;
}

/* A random Q5_0 or Q5_1 matrix (row 5-239's routed experts): random codes and fifth bits,
 * scales 0.002..0.006 and (Q5_1) mins -0.04..0.04, the reference from the CPU's
 * gguf_dequant_q5_0 / _q5_1. */
static void *make_q5(int wt, int n, int d) {
    const size_t nb = (size_t)n * d / 32, bb = wt == WT_Q5_0 ? 22 : 24;
    unsigned char *w = (unsigned char *)malloc(nb * bb);
    for (size_t i = 0; i < nb * bb; i++) {
        rng = rng * 1664525u + 1013904223u;
        w[i] = (unsigned char)(rng >> 24);
    }
    for (size_t b = 0; b < nb; b++) {
        uint16_t s = to_f16(0.004f + 0.002f * frand()), m = to_f16(0.04f * frand());
        memcpy(w + b * bb, &s, 2);
        if (wt == WT_Q5_1) memcpy(w + b * bb + 2, &m, 2);
    }
    free(kq_deq);
    kq_deq = (float *)malloc((size_t)n * d * sizeof(float));
    if (wt == WT_Q5_0) gguf_dequant_q5_0(kq_deq, w, (size_t)n * d);
    else gguf_dequant_q5_1(kq_deq, w, (size_t)n * d);
    return w;
}

static void *make_w(int wt, int n, int d) {
    if (wt == WT_MXFP4) return make_mxfp4(n, d);
    if (wt == WT_Q5_0 || wt == WT_Q5_1) return make_q5(wt, n, d);
    if (wt >= WT_Q4K) return make_kq(wt, n, d);
    void *w = malloc(wbytes(wt, n, d));
    for (size_t i = 0; i < (size_t)n * d; i++) {
        if (wt == 0) ((float *)w)[i] = frand();
        else if (wt == 1) ((uint16_t *)w)[i] = to_f16(frand());
        else ((int8_t *)w)[i] = (int8_t)((int)(frand() * 127.0f));
    }
    if (wt == 2) {
        uint16_t *sc = (uint16_t *)((char *)w + (size_t)n * d);
        for (int i = 0; i < d * (n / 32); i++) sc[i] = to_f16(0.01f + 0.02f * (frand() + 1.0f));
    }
    return w;
}

/* Runs pipe on (w, x) -> out, compares with the reference. Returns relative L2 error. */
/* An activation run() plants at x[0] (0: none), and the f16 inputs' reference saturates it. */
static float run_big_x;

static double run(VkCtx *vk, VkPipe *pipe, int kind, int wt, int n, int d, int rows, int acc, uint32_t rpw) {
    void *w = make_w(wt, n, d);
    float *x = (float *)malloc((size_t)rows * n * 4), *o = (float *)malloc((size_t)rows * d * 4);
    float *o0 = (float *)malloc((size_t)rows * d * 4);
    for (int i = 0; i < rows * n; i++) x[i] = frand();
    if (run_big_x != 0.0f) x[0] = run_big_x;
    for (int i = 0; i < rows * d; i++) o0[i] = frand();
    size_t wb = wt == WT_Q6K ? (size_t)n * d / 256 * 212 : wbytes(wt, n, d);
    void *wdev = wt == WT_Q6K ? q6k_planes(w, n, d) : w;
    VkBuf *bw = vk_buf_new(vk, wb, 0), *bx = vk_buf_new(vk, (size_t)rows * n * 4, 0);
    VkBuf *bo = vk_buf_new(vk, (size_t)rows * d * 4, 0);
    vk_upload(vk, bw, 0, wdev, wb);
    if (wdev != w) free(wdev);
    vk_upload(vk, bx, 0, x, (size_t)rows * n * 4);
    vk_upload(vk, bo, 0, o0, (size_t)rows * d * 4);
    PMatmul p = { vk_buf_addr(bw), vk_buf_addr(bx), vk_buf_addr(bo), (uint32_t)n, (uint32_t)d,
                  (uint32_t)rows, (uint32_t)wt, (uint32_t)acc, 0 };
    vk_begin(vk);
    if (kind == 0) vk_dispatch(vk, pipe, &p, ((uint32_t)d + rpw - 1) / rpw, 1, 1);
    else if (kind == 1) vk_dispatch(vk, pipe, &p, ((uint32_t)d + 63) / 64, ((uint32_t)rows + 63) / 64, 1);
    else if (kind == 2) vk_dispatch(vk, pipe, &p, ((uint32_t)d + 127) / 128, ((uint32_t)rows + 127) / 128, 1);
    else vk_dispatch(vk, pipe, &p, ((uint32_t)d + 63) / 64, ((uint32_t)rows + 15) / 16, 1);
    vk_submit_wait(vk);
    vk_download(vk, bo, 0, o, (size_t)rows * d * 4);
    double num = 0, den = 0;
    for (int r = 0; r < rows; r++)
        for (int j = 0; j < d; j++) {
            double s = 0;
            for (int k = 0; k < n; k++) {
                float a = x[(size_t)r * n + k], b = wval(wt, w, n, d, j, k);
                if (kind >= 2) { a = r16(fminf(fmaxf(a, -65504.0f), 65504.0f)); b = r16(b); }
                s += (double)a * b;
            }
            if (acc) s += o0[(size_t)r * d + j];
            double e = o[(size_t)r * d + j] - s;
            num += e * e; den += s * s;
        }
    vk_buf_free(vk, bw); vk_buf_free(vk, bx); vk_buf_free(vk, bo);
    free(w); free(x); free(o); free(o0);
    return sqrt(num / (den > 0 ? den : 1));
}

typedef struct { uint64_t x, xq; uint32_t n, rows; } PQuant;

/* matmul.comp's row-tile split (2026-12-10, row 5-205): vk_model.c's mm runs a long step's
 * tiled matmul as several dispatches over row tiles (push y0). 200 rows (four tiles, the last
 * partial) of an F32 and a Q8_0 matrix, accumulating: one dispatch a tile must give one
 * dispatch's bits. */
static void test_matmul_y0(VkCtx *vk, VkPipe *pm) {
    enum { N = 96, D = 130, R = 200 };
    for (int wt = 0; pm && wt < 3; wt += 2) {
        void *w = make_w(wt, N, D);
        float *x = (float *)malloc((size_t)R * N * 4), *o0 = (float *)malloc((size_t)R * D * 4);
        float *a = (float *)malloc((size_t)R * D * 4), *b = (float *)malloc((size_t)R * D * 4);
        for (int i = 0; i < R * N; i++) x[i] = frand();
        for (int i = 0; i < R * D; i++) o0[i] = frand();
        size_t wb = wbytes(wt, N, D);
        VkBuf *bw = vk_buf_new(vk, wb, 0), *bx = vk_buf_new(vk, (size_t)R * N * 4, 0);
        VkBuf *b1 = vk_buf_new(vk, (size_t)R * D * 4, 0);
        VkBuf *b2 = vk_buf_new(vk, (size_t)R * D * 4, 0);
        vk_upload(vk, bw, 0, w, wb);
        vk_upload(vk, bx, 0, x, (size_t)R * N * 4);
        vk_upload(vk, b1, 0, o0, (size_t)R * D * 4);
        vk_upload(vk, b2, 0, o0, (size_t)R * D * 4);
        PMatmul p = { vk_buf_addr(bw), vk_buf_addr(bx), vk_buf_addr(b1), N, D, R, (uint32_t)wt, 1,
                      0 };
        const uint32_t gx = (D + 63) / 64, gy = (R + 63) / 64;
        vk_begin(vk);
        vk_dispatch(vk, pm, &p, gx, gy, 1);
        p.out = vk_buf_addr(b2);
        for (uint32_t y = 0; y < gy; y++) { p.pad = y; vk_dispatch(vk, pm, &p, gx, 1, 1); }
        vk_submit_wait(vk);
        vk_download(vk, b1, 0, a, (size_t)R * D * 4);
        vk_download(vk, b2, 0, b, (size_t)R * D * 4);
        char what[96];
        snprintf(what, sizeof(what), "matmul %s, %d rows: a dispatch per row tile gives one "
                 "dispatch's bits", wt ? "q8_0" : "f32", R);
        TEST_ASSERT(memcmp(a, b, (size_t)R * D * 4) == 0, what);
        vk_buf_free(vk, bw); vk_buf_free(vk, bx); vk_buf_free(vk, b1); vk_buf_free(vk, b2);
        free(w); free(x); free(o0); free(a); free(b);
    }
}

/* rms_q8.comp (2026-12-02): one dispatch that norms rows of x and
 * quantizes them, against rmsnorm.comp then quant_q8.comp, the two
 * dispatches it replaces in vk_model.c. Both its outputs, the normed rows
 * and the 8-bit blocks with their scales, must have the bits of theirs:
 * a model's logits on the 8-bit path then do not change. n: SmolLM2-135M's
 * 576 (18 blocks, fewer than the workgroup), 896, and 2048 (64 blocks, a
 * workgroup's 256 invocations with some idle). */
static void test_rms_q8(VkCtx *vk, VkPipe *pq) {
    typedef struct { uint64_t x, w, out; uint32_t n, rows; float eps; } PRms;
    typedef struct { uint64_t x, w, out, xq; uint32_t n, rows; float eps; } PRmsQ8;
    const uint32_t loc[1] = { 256 };
    VkPipe *pr = vk_pipe_new(vk, VKS_RMSNORM, VKS_RMSNORM_LEN, sizeof(PRms), loc, 1);
    VkPipe *pf = vk_pipe_new(vk, VKS_RMS_Q8, VKS_RMS_Q8_LEN, sizeof(PRmsQ8), loc, 1);
    TEST_ASSERT(pr && pf, "rmsnorm and rms_q8 pipelines");
    static const int ns[3] = { 576, 896, 2048 };
    for (int s = 0; pr && pf && s < 3; s++) {
        int n = ns[s], rows = 7;
        /* xq: the codes, the scales and (2026-12-03) the blocks' code sums. */
        size_t xb = (size_t)rows * n * 4, qb = (size_t)rows * n + (size_t)rows * (n / 32) * 8;
        float *x = (float *)malloc(xb), *w = (float *)malloc((size_t)n * 4);
        for (int i = 0; i < rows * n; i++) x[i] = 4.0f * frand();
        for (int i = 0; i < n; i++) w[i] = 0.5f + frand();
        for (int i = 0; i < 32; i++) x[2 * n + 32 + i] = 0.0f;   /* a zero block: scale 0 */
        VkBuf *bx = vk_buf_new(vk, xb, 0), *bw = vk_buf_new(vk, (size_t)n * 4, 0);
        VkBuf *o1 = vk_buf_new(vk, xb, 0), *o2 = vk_buf_new(vk, xb, 0);
        VkBuf *q1 = vk_buf_new(vk, qb, 0), *q2 = vk_buf_new(vk, qb, 0);
        vk_upload(vk, bx, 0, x, xb);
        vk_upload(vk, bw, 0, w, (size_t)n * 4);
        PRms p1 = { vk_buf_addr(bx), vk_buf_addr(bw), vk_buf_addr(o1), (uint32_t)n, (uint32_t)rows,
                    1e-5f };
        PQuant p2 = { vk_buf_addr(o1), vk_buf_addr(q1), (uint32_t)n, (uint32_t)rows };
        PRmsQ8 p3 = { vk_buf_addr(bx), vk_buf_addr(bw), vk_buf_addr(o2), vk_buf_addr(q2),
                      (uint32_t)n, (uint32_t)rows, 1e-5f };
        vk_begin(vk);
        vk_dispatch(vk, pr, &p1, (uint32_t)rows, 1, 1);
        vk_barrier(vk);
        vk_dispatch(vk, pq, &p2, ((uint32_t)(rows * n / 32) + 255) / 256, 1, 1);
        vk_dispatch(vk, pf, &p3, (uint32_t)rows, 1, 1);
        vk_submit_wait(vk);
        unsigned char *a = (unsigned char *)malloc(2 * (xb + qb)), *b = a + xb + qb;
        vk_download(vk, o1, 0, a, xb); vk_download(vk, q1, 0, a + xb, qb);
        vk_download(vk, o2, 0, b, xb); vk_download(vk, q2, 0, b + xb, qb);
        char what[96];
        snprintf(what, sizeof(what), "rms_q8 n=%d: normed rows have rmsnorm's bits", n);
        TEST_ASSERT(memcmp(a, b, xb) == 0, what);
        snprintf(what, sizeof(what), "rms_q8 n=%d: 8-bit blocks and scales have quant_q8's bits",
                 n);
        TEST_ASSERT(memcmp(a + xb, b + xb, qb) == 0, what);
        VkBuf *bs[6] = { bx, bw, o1, o2, q1, q2 };
        for (int i = 0; i < 6; i++) vk_buf_free(vk, bs[i]);
        free(a); free(x); free(w);
    }
    vk_pipe_free(vk, pr); vk_pipe_free(vk, pf);
}

/* BitNet ternary weights (shader type 6, kquant.glsl, 2026-12-02): rows of packed 2-bit
 * codes as core/unpack.h packs them, padded to 16 bytes, and the tensor's scale after the
 * last row, as vk_model.c's upload_tern lays them out. Through matvec, matmul and the two
 * cooperative-matrix shapes (pipes[0..3], kinds 0..3 as run()), against the CPU sum. n:
 * 2560 (BitNet 2B's width) and 160 (rows of 40 bytes, padded to 48: the padding is read
 * past). Codes 0..2 at random, with code 1 (zero) as often as the others. */
static void test_tern(VkCtx *vk, VkPipe *const pipes[4]) {
    static const int sh[2][3] = { { 2560, 70, 5 }, { 160, 33, 17 } };
    for (int s = 0; s < 2; s++) {
        int n = sh[s][0], d = sh[s][1], rows = sh[s][2];
        size_t pb = (size_t)n / 4, rb = (pb + 15) & ~(size_t)15;
        unsigned char *w = (unsigned char *)calloc((size_t)d * rb + 16, 1);
        int8_t *v = (int8_t *)malloc((size_t)n * d);
        float scale = 0.37f;
        for (int j = 0; j < d; j++)
            for (int k = 0; k < n; k++) {
                rng = rng * 1664525u + 1013904223u;
                int c = (int)((rng >> 16) % 3u);
                v[(size_t)j * n + k] = (int8_t)(c - 1);
                w[(size_t)j * rb + k / 4] |= (unsigned char)(c << (2 * (k % 4)));
            }
        memcpy(w + (size_t)d * rb, &scale, sizeof(scale));
        float *x = (float *)malloc((size_t)rows * n * 4);
        float *o = (float *)malloc((size_t)rows * d * 4);
        for (int i = 0; i < rows * n; i++) x[i] = frand();
        VkBuf *bw = vk_buf_new(vk, (size_t)d * rb + 16, 0);
        VkBuf *bx = vk_buf_new(vk, (size_t)rows * n * 4, 0);
        VkBuf *bo = vk_buf_new(vk, (size_t)rows * d * 4, 0);
        vk_upload(vk, bw, 0, w, (size_t)d * rb + 16);
        vk_upload(vk, bx, 0, x, (size_t)rows * n * 4);
        for (int kind = 0; kind < 4; kind++) {
            if (!pipes[kind]) continue;
            PMatmul p = { vk_buf_addr(bw), vk_buf_addr(bx), vk_buf_addr(bo), (uint32_t)n,
                          (uint32_t)d, (uint32_t)rows, 6, 0, 0 };
            uint32_t gx = kind == 0 ? ((uint32_t)d + 7) / 8 : kind == 2 ? ((uint32_t)d + 127) / 128
                                                             : ((uint32_t)d + 63) / 64;
            uint32_t gy = kind == 0 ? 1 : kind == 1 ? ((uint32_t)rows + 63) / 64
                        : kind == 2 ? ((uint32_t)rows + 127) / 128 : ((uint32_t)rows + 15) / 16;
            vk_begin(vk);
            vk_dispatch(vk, pipes[kind], &p, gx, gy, 1);
            vk_submit_wait(vk);
            vk_download(vk, bo, 0, o, (size_t)rows * d * 4);
            double num = 0, den = 0;
            for (int r = 0; r < rows; r++)
                for (int j = 0; j < d; j++) {
                    double sum = 0;
                    for (int k = 0; k < n; k++) {
                        float a = x[(size_t)r * n + k], b = scale * v[(size_t)j * n + k];
                        if (kind >= 2) { a = r16(a); b = r16(b); }
                        sum += (double)a * b;
                    }
                    double e = o[(size_t)r * d + j] - sum;
                    num += e * e; den += sum * sum;
                }
            double e = sqrt(num / (den > 0 ? den : 1));
            static const char *kn[4] = { "matvec", "matmul", "matmul_cm", "matmul_cm small" };
            char what[96];
            snprintf(what, sizeof(what), "%s ternary n=%d d=%d rows=%d: rel L2 %.1e", kn[kind],
                     n, d, rows, e);
            TEST_ASSERT(e < 1e-5, what);
        }
        vk_buf_free(vk, bw); vk_buf_free(vk, bx); vk_buf_free(vk, bo);
        free(w); free(v); free(x); free(o);
    }
}

/* moe_mv.comp against moe_mm.comp (2026-12-03, 5-113): E sorted entries of a MoE layer (expert
 * ids ascending, as moe_sort.comp writes them, several entries of one expert), gathered from
 * rows of x and scattered to rows of out, through both kernels; each output must be the CPU's
 * sum, and moe_mm's within 1e-5 (vk_model.c switches between them by entry count, a kernel
 * boundary: their last bits may differ). moe_mm runs over moe_sort's tiles (up to 32 entries
 * of one expert, built here as moe_sort.comp builds them, plus two past the last) in one
 * dispatch and in one dispatch per tile, as vk_model.c's moe_mm splits a step: the two must
 * give the same bits (2026-12-10).
 * Weights of each type the expert path takes (F32, F16, Q8_0, Q4_K, Q6_K, MXFP4, Q5_0, Q5_1),
 * n 256 (Q6_K: 512; Q5_0 and Q5_1: 224, not a multiple of 256, as 26B-A4B's 704-wide down), d
 * 200 (a partial 64-row slice), E 8 and 16 over 6 experts, and 80 with 40 on expert 0 (two
 * tiles of one expert). */
static void test_moe_mv(VkCtx *vk) {
    typedef struct { uint64_t w, x, out, eid, xr, er, wstride; uint32_t n, d, rows, wtype, gather,
                     scatter; uint64_t tl; uint32_t t0; } PMoeMm;
    VkPipe *pmm = vk_pipe_new(vk, VKS_MOE_MM, VKS_MOE_MM_LEN, sizeof(PMoeMm), NULL, 0);
    VkPipe *pmv = vk_pipe_new(vk, VKS_MOE_MV, VKS_MOE_MV_LEN, sizeof(PMoeMm), NULL, 0);
    TEST_ASSERT(pmm && pmv, "moe_mm and moe_mv pipelines");
    static const int wts[9] = { 0, 1, 2, WT_Q4K, WT_Q6K, WT_MXFP4, WT_Q5_0, WT_Q5_1, WT_Q5K };
    static const char *wn[9] = { "f32", "f16", "q8_0", "q4_k", "q6_k", "mxfp4", "q5_0", "q5_1",
                                 "q5_k" };
    enum { NE = 6, XROWS = 4, ME = 80 };
    for (int ti = 0; pmm && pmv && ti < 9; ti++)
        for (int ei = 0; ei < 3; ei++) {
            const int wt = wts[ti], q5 = wt == WT_Q5_0 || wt == WT_Q5_1;
            int n = wt == WT_Q6K ? 512 : q5 ? 224 : 256, d = 200, E = ei == 2 ? ME : ei ? 16 : 8;
            /* Every expert's matrix: make_w draws one (and kq_deq for K-quants), kept apart. */
            size_t wb = wt == WT_Q6K ? (size_t)n * d / 256 * 212
                        : wt == WT_MXFP4 ? (size_t)n * d / 2 + ((size_t)n * d / 32 + 15) / 16 * 16
                        : q5 ? (wbytes(wt, n, d) + 15) / 16 * 16
                        : wbytes(wt, n, d);
            unsigned char *wall = (unsigned char *)malloc(wb * NE);
            float *ref = (float *)malloc((size_t)NE * n * d * sizeof(float));
            for (int e = 0; e < NE; e++) {
                void *w = make_w(wt, n, d);
                void *wdev = wt == WT_Q6K ? q6k_planes(w, n, d) : w;
                if (wt == WT_MXFP4) {
                    wdev = malloc(wb);
                    vk_mxfp4_planes((unsigned char *)wdev, (const unsigned char *)w, n, d);
                }
                if (q5) {
                    wdev = malloc(wb);
                    vk_q5_planes((unsigned char *)wdev, (const unsigned char *)w, wt == WT_Q5_1, n,
                                 d);
                }
                memcpy(wall + (size_t)e * wb, wdev, wb);
                for (int j = 0; j < d; j++)
                    for (int k = 0; k < n; k++)
                        ref[((size_t)e * d + j) * n + k] = wval(wt, w, n, d, j, k);
                if (wdev != w) free(wdev);
                free(w);
            }
            /* Sorted entries: expert ids ascending, rows and output slots spread; at ME
             * entries, the first 40 on expert 0. tl: each expert's entries cut at 32. */
            int eid[ME], xr[ME], er[ME], tl[ME], nt = 0;
            for (int i = 0; i < E; i++) {
                eid[i] = E < ME ? (i * NE) / E : i < 40 ? 0 : 1 + ((i - 40) * (NE - 1)) / 40;
                xr[i] = (i * 3) % XROWS;
                er[i] = (i * 7 + 1) % E;
                if (i == 0 || eid[i] != eid[i - 1] || i - tl[nt - 1] == 32) tl[nt++] = i;
            }
            tl[nt++] = -1; tl[nt++] = -1;
            float *x = (float *)malloc((size_t)XROWS * n * 4);
            for (int i = 0; i < XROWS * n; i++) x[i] = frand();
            VkBuf *bw = vk_buf_new(vk, wb * NE, 0), *bx = vk_buf_new(vk, (size_t)XROWS * n * 4, 0);
            VkBuf *bi = vk_buf_new(vk, 4 * sizeof(eid), 0);
            VkBuf *o1 = vk_buf_new(vk, (size_t)E * d * 4, 0);
            VkBuf *o2 = vk_buf_new(vk, (size_t)E * d * 4, 0);
            VkBuf *o3 = vk_buf_new(vk, (size_t)E * d * 4, 0);
            vk_upload(vk, bw, 0, wall, wb * NE);
            vk_upload(vk, bx, 0, x, (size_t)XROWS * n * 4);
            vk_upload(vk, bi, 0, eid, sizeof(eid));
            vk_upload(vk, bi, sizeof(eid), xr, sizeof(eid));
            vk_upload(vk, bi, 2 * sizeof(eid), er, sizeof(eid));
            vk_upload(vk, bi, 3 * sizeof(eid), tl, sizeof(eid));
            uint64_t ia = vk_buf_addr(bi), is = sizeof(eid);
            PMoeMm p = { vk_buf_addr(bw), vk_buf_addr(bx), vk_buf_addr(o1), ia, ia + is,
                         ia + 2 * is, (uint64_t)wb, (uint32_t)n, (uint32_t)d, (uint32_t)E,
                         (uint32_t)wt, 1, 1, ia + 3 * is, 0 };
            const uint32_t gx = ((uint32_t)d + 63) / 64;
            vk_begin(vk);
            vk_dispatch(vk, pmm, &p, gx, (uint32_t)nt, 1);
            p.out = vk_buf_addr(o3);
            for (int t = 0; t < nt; t++) { p.t0 = (uint32_t)t; vk_dispatch(vk, pmm, &p, gx, 1, 1); }
            p.out = vk_buf_addr(o2);
            vk_dispatch(vk, pmv, &p, gx, (uint32_t)E, 1);
            vk_submit_wait(vk);
            float *a = (float *)malloc((size_t)E * d * 4), *b = (float *)malloc((size_t)E * d * 4);
            float *a1 = (float *)malloc((size_t)E * d * 4);
            vk_download(vk, o1, 0, a, (size_t)E * d * 4);
            vk_download(vk, o2, 0, b, (size_t)E * d * 4);
            vk_download(vk, o3, 0, a1, (size_t)E * d * 4);
            double num = 0, den = 0;
            for (int i = 0; i < E; i++)
                for (int j = 0; j < d; j++) {
                    double s = 0;
                    const float *wr = ref + ((size_t)eid[i] * d + j) * n;
                    for (int k = 0; k < n; k++) s += (double)wr[k] * x[(size_t)xr[i] * n + k];
                    double e = b[(size_t)er[i] * d + j] - s;
                    num += e * e; den += s * s;
                }
            double e = sqrt(num / (den > 0 ? den : 1));
            char what[112];
            snprintf(what, sizeof(what), "moe_mv %s, %d entries: rel L2 %.1e against the CPU",
                     wn[ti], E, e);
            TEST_ASSERT(e < 1e-5, what);
            /* moe_mm may contract differently (it is not `precise`, 2026-12-04): its outputs
             * within the same bound of moe_mv's, not its bits. */
            double nd = 0, dd = 0;
            for (size_t i = 0; i < (size_t)E * d; i++) {
                nd += ((double)a[i] - b[i]) * ((double)a[i] - b[i]);
                dd += (double)b[i] * b[i];
            }
            const double emm = sqrt(nd / (dd > 0 ? dd : 1));
            snprintf(what, sizeof(what), "moe_mv %s, %d entries: rel L2 %.1e against moe_mm",
                     wn[ti], E, emm);
            TEST_ASSERT(emm < 1e-5, what);
            snprintf(what, sizeof(what), "moe_mm %s, %d entries: a dispatch per tile gives the "
                     "one dispatch's bits", wn[ti], E);
            TEST_ASSERT(memcmp(a, a1, (size_t)E * d * 4) == 0, what);
            VkBuf *bs[6] = { bw, bx, bi, o1, o2, o3 };
            for (int q = 0; q < 6; q++) vk_buf_free(vk, bs[q]);
            free(wall); free(ref); free(x); free(a); free(b); free(a1);
        }
    vk_pipe_free(vk, pmm); vk_pipe_free(vk, pmv);
}

/* moe_sort.comp's tile list (2026-12-10): 96 entries of 3 picks over 8 experts, expert 0 picked
 * 40 times (two tiles), 1 never, a pick of -1 (a host-run pick: no tile), the rest spread;
 * each expert's sorted entries are cut at 32 from its first, tiles in expert order, then -1
 * up to the bound. Against a C walk of the sorted ids. */
static void test_moe_sort_tiles(VkCtx *vk) {
    typedef struct { uint64_t pick, eid, xr, er, ofs, tl; uint32_t n, ne, k, ntl; } PSort;
    enum { N = 96, NE = 8, K = 3, NTL = 12 };
    const uint32_t loc[1] = { 64 };
    VkPipe *ps = vk_pipe_new(vk, VKS_MOE_SORT, VKS_MOE_SORT_LEN, sizeof(PSort), loc, 1);
    TEST_ASSERT(ps != NULL, "moe_sort pipeline");
    if (!ps) return;
    int pick[N], cnt[NE] = { 0 }, want[NTL], got[NTL], nw = 0;
    for (int i = 0; i < N; i++) {
        pick[i] = i < 40 ? 0 : i == 50 ? -1 : 2 + (i * 5) % (NE - 2);
        if (pick[i] >= 0) cnt[pick[i]]++;
    }
    for (int e = 0, s = 0; e < NE; s += cnt[e], e++)
        for (int t = 0; t < cnt[e]; t += 32) want[nw++] = s + t;
    while (nw < NTL) want[nw++] = -1;
    VkBuf *b = vk_buf_new(vk, (size_t)(4 * N + NE + 1 + NTL) * 4, 0);
    vk_upload(vk, b, 0, pick, sizeof(pick));
    uint64_t a = vk_buf_addr(b);
    PSort p = { a, a + 4 * N, a + 8 * N, a + 12 * N, a + 16 * N, a + 16 * N + 4 * (NE + 1),
                N, NE, K, NTL };
    vk_begin(vk);
    vk_dispatch(vk, ps, &p, 1, 1, 1);
    vk_submit_wait(vk);
    vk_download(vk, b, 16 * N + 4 * (NE + 1), got, sizeof(got));
    TEST_ASSERT(memcmp(got, want, sizeof(got)) == 0,
                "moe_sort: tiles of up to 32 entries of one expert, then -1 to the bound");
    vk_buf_free(vk, b);
    vk_pipe_free(vk, ps);
}

/* GPT-OSS's MoE pieces (row 5-13, 2026-12-09): moe_route.comp's gating 2 (top 4 of 32 by raw
 * logit plus a per-expert logit bias, then a softmax of the 4 picks: moe_router.c's
 * SOFTMAX_WEIGHT order), moe_bias.comp on sorted and scattered rows, and silu_mul.comp's act 3
 * (moe_experts.c's swiglu_oai, inputs past its clamps at 7). Each against a C reference: the
 * picks exactly, the values within 1e-6 relative. */
static void test_gpt_oss_moe(VkCtx *vk) {
    typedef struct { uint64_t logits, pick, wgt; uint32_t rows, ne, k, gating, norm; float scale;
                     uint64_t bias, escale, sel; uint32_t n_grp, n_grp_used; } PRoute;
    typedef struct { uint64_t out, b, eid, er; uint32_t rows, d, scatter; } PBias;
    typedef struct { uint64_t g, u; uint32_t n, act, w, us; } PSilu;
    enum { R = 5, NE = 32, K = 4, D = 24, E = R * K, N = 64 };
    const uint32_t loc[1] = { 64 };
    VkPipe *pr = vk_pipe_new(vk, VKS_MOE_ROUTE, VKS_MOE_ROUTE_LEN, sizeof(PRoute), loc, 1);
    VkPipe *pb = vk_pipe_new(vk, VKS_MOE_BIAS, VKS_MOE_BIAS_LEN, sizeof(PBias), loc, 1);
    VkPipe *ps = vk_pipe_new(vk, VKS_SILU_MUL, VKS_SILU_MUL_LEN, sizeof(PSilu), loc, 1);
    TEST_ASSERT(pr && pb && ps, "moe_route, moe_bias and silu_mul pipelines");
    float lg[R * NE], bias[NE], wgt[E], eb[NE * D], y[E * D], yb[E * D], g[N], u[N], gg[N];
    int pick[E], eid[E], er[E];
    for (int i = 0; i < R * NE; i++) lg[i] = 3.0f * frand();
    for (int e = 0; e < NE; e++) bias[e] = frand();
    for (int i = 0; i < NE * D; i++) eb[i] = frand();
    for (int i = 0; i < E * D; i++) y[i] = frand();
    for (int i = 0; i < E; i++) { eid[i] = (i * 7) % NE; er[i] = (i * 3 + 2) % E; }
    for (int i = 0; i < N; i++) { g[i] = 12.0f * frand(); u[i] = 12.0f * frand(); }
    VkBuf *bl = vk_buf_new(vk, sizeof(lg), 0), *bbias = vk_buf_new(vk, sizeof(bias), 0);
    VkBuf *bp = vk_buf_new(vk, sizeof(pick), 0), *bw = vk_buf_new(vk, sizeof(wgt), 0);
    VkBuf *beb = vk_buf_new(vk, sizeof(eb), 0), *by = vk_buf_new(vk, sizeof(y), 0);
    VkBuf *bi = vk_buf_new(vk, sizeof(eid) * 2, 0), *bg = vk_buf_new(vk, sizeof(g), 0);
    VkBuf *bu = vk_buf_new(vk, sizeof(u), 0);
    int ok = pr && pb && ps && bl && bbias && bp && bw && beb && by && bi && bg && bu;
    double worst[3] = { 0, 0, 0 };
    int picks_same = ok;
    for (int scatter = 0; ok && scatter < 2; scatter++) {
        vk_upload(vk, bl, 0, lg, sizeof(lg)); vk_upload(vk, bbias, 0, bias, sizeof(bias));
        vk_upload(vk, beb, 0, eb, sizeof(eb)); vk_upload(vk, by, 0, y, sizeof(y));
        vk_upload(vk, bi, 0, eid, sizeof(eid)); vk_upload(vk, bi, sizeof(eid), er, sizeof(er));
        vk_upload(vk, bg, 0, g, sizeof(g)); vk_upload(vk, bu, 0, u, sizeof(u));
        PRoute a = { vk_buf_addr(bl), vk_buf_addr(bp), vk_buf_addr(bw), R, NE, K, 2, 0, 0.0f,
                     vk_buf_addr(bbias), 0, 0, 0, 0 };
        PBias b = { vk_buf_addr(by), vk_buf_addr(beb), vk_buf_addr(bi),
                    vk_buf_addr(bi) + sizeof(eid), E, D, (uint32_t)scatter };
        PSilu c = { vk_buf_addr(bg), vk_buf_addr(bu), N, 3, 0, 0 };
        vk_begin(vk);
        vk_dispatch(vk, pr, &a, R, 1, 1);   /* a workgroup per row */
        vk_dispatch(vk, pb, &b, (E * D + 63) / 64, 1, 1);
        vk_dispatch(vk, ps, &c, (N + 63) / 64, 1, 1);
        ok = vk_submit_wait(vk) == 0 && vk_download(vk, bp, 0, pick, sizeof(pick)) == 0 &&
             vk_download(vk, bw, 0, wgt, sizeof(wgt)) == 0 &&
             vk_download(vk, by, 0, yb, sizeof(yb)) == 0 &&
             vk_download(vk, bg, 0, gg, sizeof(gg)) == 0;
        for (int r = 0; ok && r < R; r++) {
            /* moe_router.c: raw logits plus the bias, top K (lowest index on a tie), softmax. */
            float sc[NE], sel[K], mx, sum = 0.0f;
            int used[NE] = { 0 };
            for (int e = 0; e < NE; e++) sc[e] = lg[r * NE + e] + bias[e];
            for (int i = 0; i < K; i++) {
                int best = -1;
                for (int e = 0; e < NE; e++)
                    if (!used[e] && (best < 0 || sc[e] > sc[best])) best = e;
                used[best] = 1;
                picks_same &= pick[r * K + i] == best;
                sel[i] = sc[best];
            }
            mx = sel[0];
            for (int i = 0; i < K; i++) { sel[i] = expf(sel[i] - mx); sum += sel[i]; }
            for (int i = 0; i < K; i++)
                worst[0] = fmax(worst[0], fabs(wgt[r * K + i] - sel[i] / sum));
        }
        for (int i = 0; ok && i < E; i++) {
            const int o = scatter ? er[i] : i;
            for (int j = 0; j < D; j++) {
                const float want = y[o * D + j] + eb[eid[i] * D + j];
                worst[1] = fmax(worst[1], fabs(yb[o * D + j] - want) / fmax(1.0, fabs(want)));
            }
        }
        for (int i = 0; ok && i < N; i++) {
            const float x = g[i] < 7.0f ? g[i] : 7.0f;
            const float v = u[i] < -7.0f ? -7.0f : u[i] > 7.0f ? 7.0f : u[i];
            const float want = x / (1.0f + expf(-1.702f * x)) * (v + 1.0f);
            worst[2] = fmax(worst[2], fabs(gg[i] - want) / fmax(1.0, fabs(want)));
        }
    }
    printf("  GPT-OSS MoE pieces: picks %s, weights %.1e, expert bias %.1e, swiglu_oai %.1e\n",
           picks_same ? "same" : "differ", worst[0], worst[1], worst[2]);
    TEST_ASSERT(ok && picks_same, "moe_route's softmax-of-the-picks gating picks as moe_router.c");
    TEST_ASSERT(ok && worst[0] < 1e-6, "moe_route's softmax-of-the-picks weights match the CPU's");
    TEST_ASSERT(ok && worst[1] < 1e-6,
                "moe_bias adds each entry's expert bias (sorted, scattered)");
    TEST_ASSERT(ok && worst[2] < 1e-6, "silu_mul's act 3 is moe_experts.c's swiglu_oai");
    VkBuf *bf[] = { bl, bbias, bp, bw, beb, by, bi, bg, bu };
    for (size_t i = 0; i < sizeof(bf) / sizeof(bf[0]); i++) vk_buf_free(vk, bf[i]);
    vk_pipe_free(vk, pr); vk_pipe_free(vk, pb); vk_pipe_free(vk, ps);
}

/* moe_route.comp (a workgroup per row, row 5-240) against moe_route_ref.comp (one invocation per
 * row): the same picks and weights, bit for bit, on 9 rows for 8 to 512 experts, top 1 to 8, the
 * three gatings, with and without a bias, renormalised or scaled, on uniform logits, on a grid of
 * halves (exact ties) and on that grid with some values one ulp up (near ties); at workgroups of
 * 64 and 256 (vk_model.c's LOCAL). */
static float route_logit(int fill) {
    if (fill == 0) return 2.0f * frand();
    float v = (float)(int)(4.0f * frand()) * 0.5f;
    return fill == 2 && frand() > 0.0f ? nextafterf(v, 1e9f) : v;
}

static void test_moe_route(VkCtx *vk) {
    typedef struct { uint64_t logits, pick, wgt; uint32_t rows, ne, k, gating, norm; float scale;
                     uint64_t bias, escale, sel; uint32_t n_grp, n_grp_used; } PRoute;
    enum { R = 9, NE = 512, K = 8, NNE = 7 };
    static const int nes[NNE] = { 8, 32, 60, 64, 128, 256, 512 }, ks[] = { 1, 2, 4, 6, 8 };
    const uint32_t l1[1] = { 64 }, l4[1] = { 256 };
    VkPipe *ref = vk_pipe_new(vk, VKS_MOE_ROUTE_REF, VKS_MOE_ROUTE_REF_LEN, sizeof(PRoute), l1, 1);
    VkPipe *pr[2] = { vk_pipe_new(vk, VKS_MOE_ROUTE, VKS_MOE_ROUTE_LEN, sizeof(PRoute), l1, 1),
                      vk_pipe_new(vk, VKS_MOE_ROUTE, VKS_MOE_ROUTE_LEN, sizeof(PRoute), l4, 1) };
    float *lg = (float *)malloc((size_t)R * NE * 4), bias[NE], esc[NE];
    VkBuf *bl = vk_buf_new(vk, (size_t)R * NE * 4, 0), *bb = vk_buf_new(vk, NE * 4, 0);
    VkBuf *be = vk_buf_new(vk, NE * 4, 0);
    VkBuf *bp = vk_buf_new(vk, 3 * R * K * 4, 0), *bw = vk_buf_new(vk, 3 * R * K * 4, 0);
    int ok = ref && pr[0] && pr[1] && lg && bl && bb && be && bp && bw, cases = 0, bad = 0;
    TEST_ASSERT(ok, "moe_route and moe_route_ref pipelines and buffers");
    for (int fill = 0; ok && fill < 3; fill++) {
        for (int i = 0; i < R * NE; i++) lg[i] = route_logit(fill);
        for (int i = 0; i < NE; i++)
            bias[i] = fill ? (float)(int)(2.0f * frand()) * 0.25f : frand();
        vk_upload(vk, bl, 0, lg, (size_t)R * NE * 4);
        vk_upload(vk, bb, 0, bias, sizeof(bias));
        for (int i = 0; i < NE; i++) esc[i] = 0.5f + frand();
        vk_upload(vk, be, 0, esc, sizeof(esc));
        /* Each case also with Gemma 4's per-expert weight scale (escale). */
        for (int c = 0; ok && c < NNE * 5 * 3 * 2 * 2 * 2; c++) {
            const int ne = nes[c % NNE], k = ks[c / NNE % 5], gating = c / (NNE * 5) % 3;
            const int with_bias = c / (NNE * 15) % 2, norm = c / (NNE * 30) % 2;
            const uint64_t b = with_bias ? vk_buf_addr(bb) : 0;
            const uint64_t e = c / (NNE * 60) % 2 ? vk_buf_addr(be) : 0;
            const size_t part = (size_t)R * K * 4;
            int p[3][R * K];
            float w[3][R * K];
            vk_begin(vk);
            for (int v = 0; v < 3; v++) {
                PRoute a = { vk_buf_addr(bl), vk_buf_addr(bp) + v * part,
                             vk_buf_addr(bw) + v * part, R, (uint32_t)ne, (uint32_t)k,
                             (uint32_t)gating, (uint32_t)norm, norm ? 0.0f : 2.5f, b, e, 0, 0,
                             0 };
                if (v == 0) vk_dispatch(vk, ref, &a, (R + 63) / 64, 1, 1);
                else vk_dispatch(vk, pr[v - 1], &a, R, 1, 1);
            }
            ok = vk_submit_wait(vk) == 0;
            for (int v = 0; ok && v < 3; v++)
                ok = vk_download(vk, bp, v * part, p[v], (size_t)R * k * 4) == 0 &&
                     vk_download(vk, bw, v * part, w[v], (size_t)R * k * 4) == 0;
            int differ = 0;
            for (int v = 1; ok && v < 3; v++)
                differ |= memcmp(p[v], p[0], (size_t)R * k * 4) != 0 ||
                          memcmp(w[v], w[0], (size_t)R * k * 4) != 0;
            cases++;
            bad += differ;
        }
    }
    printf("  moe_route: %d cases of %d rows (ne 8..512, k 1..8, gating 0/1/2, bias, escale, "
           "ties) at workgroups of 64 and 256: %d differ from moe_route_ref\n", cases, R, bad);
    TEST_ASSERT(ok, "moe_route steps ran");
    TEST_ASSERT(ok && bad == 0, "moe_route has moe_route_ref's picks and weights, bit for bit");
    vk_buf_free(vk, bl); vk_buf_free(vk, bb); vk_buf_free(vk, be); vk_buf_free(vk, bp);
    vk_buf_free(vk, bw);
    vk_pipe_free(vk, ref); vk_pipe_free(vk, pr[0]); vk_pipe_free(vk, pr[1]);
    free(lg);
}

/* moe_route.comp's DeepSeek-V3 routing (2026-12-21, row 5-10): sigmoid gating, a selection-only
 * bias (exp_probs_b) and group-limited routing (8 groups, the best 4 kept), renormalised and
 * scaled, against moe_router.c's moe_router_select: the picks exactly and the weights within
 * 1e-6 relative, on 9 rows of 256 experts top 8 and 64 experts top 4, groups on and off, on
 * uniform logits and on a grid of halves (ties). Each check fails when its piece is dropped:
 * without the bias or the groups the picks differ. */
static void test_moe_route_v3(VkCtx *vk) {
    typedef struct { uint64_t logits, pick, wgt; uint32_t rows, ne, k, gating, norm; float scale;
                     uint64_t bias, escale, sel; uint32_t n_grp, n_grp_used; } PRoute;
    enum { R = 9, NE = 256, K = 8 };
    const uint32_t l4[1] = { 256 };
    VkPipe *pr = vk_pipe_new(vk, VKS_MOE_ROUTE, VKS_MOE_ROUTE_LEN, sizeof(PRoute), l4, 1);
    float *lg = (float *)malloc((size_t)R * NE * 4), sel[NE];
    VkBuf *bl = vk_buf_new(vk, (size_t)R * NE * 4, 0), *bs = vk_buf_new(vk, NE * 4, 0);
    VkBuf *bp = vk_buf_new(vk, R * K * 4, 0), *bw = vk_buf_new(vk, R * K * 4, 0);
    int ok = pr && lg && bl && bs && bp && bw, cases = 0, bad = 0, nobias = 0, nogroup = 0;
    TEST_ASSERT(ok, "moe_route (DeepSeek-V3) pipeline and buffers");
    for (int c = 0; ok && c < 2 * 2 * 2; c++) {
        const int ne = c % 2 ? 64 : NE, k = c % 2 ? 4 : K, grp = c / 2 % 2 ? 8 : 0;
        const int fill = c / 4;
        for (int i = 0; i < R * ne; i++) lg[i] = route_logit(fill);
        for (int i = 0; i < ne; i++) sel[i] = 0.5f * frand();
        vk_upload(vk, bl, 0, lg, (size_t)R * ne * 4);
        vk_upload(vk, bs, 0, sel, (size_t)ne * 4);
        PRoute a = { vk_buf_addr(bl), vk_buf_addr(bp), vk_buf_addr(bw), R, (uint32_t)ne,
                     (uint32_t)k, 1, 1, 2.5f, 0, 0, vk_buf_addr(bs), (uint32_t)grp, 4 };
        vk_begin(vk);
        vk_dispatch(vk, pr, &a, R, 1, 1);
        ok = vk_submit_wait(vk) == 0;
        int p[R * K];
        float w[R * K];
        ok = ok && vk_download(vk, bp, 0, p, (size_t)R * k * 4) == 0 &&
             vk_download(vk, bw, 0, w, (size_t)R * k * 4) == 0;
        for (int r = 0; ok && r < R; r++) {
            float sc[NE], cw[K], s2[NE], w2[K];
            int cp[K], p2[K];
            const MoERouterOpts o = { MOE_GATING_SIGMOID, 1, 2.5f, sel, NULL, grp, 4 };
            memcpy(sc, lg + (size_t)r * ne, (size_t)ne * 4);
            moe_router_select(sc, cp, cw, ne, k, &o);
            for (int i = 0; i < k; i++) {
                const float d = fabsf(cw[i] - w[r * k + i]);
                bad += cp[i] != p[r * k + i] || d > 1e-6f * fabsf(cw[i]);
            }
            /* The same row without the bias, then without the groups: picks that differ show
             * this row's check sees each piece. */
            const MoERouterOpts o2 = { MOE_GATING_SIGMOID, 1, 2.5f, NULL, NULL, grp, 4 };
            memcpy(s2, lg + (size_t)r * ne, (size_t)ne * 4);
            moe_router_select(s2, p2, w2, ne, k, &o2);
            nobias += memcmp(p2, cp, (size_t)k * sizeof(int)) != 0;
            if (grp) {
                const MoERouterOpts o3 = { MOE_GATING_SIGMOID, 1, 2.5f, sel, NULL, 0, 0 };
                memcpy(s2, lg + (size_t)r * ne, (size_t)ne * 4);
                moe_router_select(s2, p2, w2, ne, k, &o3);
                nogroup += memcmp(p2, cp, (size_t)k * sizeof(int)) != 0;
            }
        }
        cases++;
    }
    printf("  moe_route DeepSeek-V3: %d cases of %d rows (sigmoid, selection bias, 8 groups keep "
           "4): %d picks or weights differ from moe_router_select; rows the bias moves %d, the "
           "groups %d\n", cases, R, bad, nobias, nogroup);
    TEST_ASSERT(ok, "moe_route (DeepSeek-V3) steps ran");
    TEST_ASSERT(ok && bad == 0, "moe_route's selection bias and groups pick as moe_router.c");
    TEST_ASSERT(nobias > 0 && nogroup > 0, "the selection bias and the groups move some picks");
    vk_buf_free(vk, bl); vk_buf_free(vk, bs); vk_buf_free(vk, bp); vk_buf_free(vk, bw);
    vk_pipe_free(vk, pr);
    free(lg);
}

/* RoPE (rope.comp) against the CPU's (math/rope.c, apply_rope_ex) on one random
 * q and k row at positions out to 300,000, SmolLM2-1.7B's shape (32 heads of 64, theta
 * 130000), NEOX and NORM pairs, values in [-1, 1). Both sides compute the same f32
 * angles, so the outputs differ by the two sin/cos implementations' errors (glibc's about
 * 3e-8, rope.comp's 1.3e-7) and rounding: each within ROPE_TOL of the CPU's. */
#define ROPE_TOL 2e-6
static void test_rope(VkCtx *vk) {
    typedef struct {
        uint64_t q, k, pos, freq;
        uint32_t rows, nq, nk, hd, layout;
        float freq_scale, ext_factor, attn_factor, corr0, corr1;
        uint32_t rot, qs, ks;
    } PRope;
    static const int ps[8] = { 0, 1, 37, 1000, 4095, 32767, 131071, 300000 };
    enum { NQ = 32, NK = 32, HD = 64, R = 8 };
    const uint32_t loc[1] = { 256 };
    VkPipe *pr = vk_pipe_new(vk, VKS_ROPE, VKS_ROPE_LEN, sizeof(PRope), loc, 1);
    TEST_ASSERT(pr != NULL, "rope pipeline");
    float freq[HD / 2];
    rope_precompute_freqs(freq, HD, 130000.0f);
    size_t qn = (size_t)R * NQ * HD, kn = (size_t)R * NK * HD;
    float *q = (float *)malloc((qn + kn) * 4 * 2), *k = q + qn, *gq = k + kn;
    VkBuf *bq = vk_buf_new(vk, qn * 4, 0), *bk = vk_buf_new(vk, kn * 4, 0);
    VkBuf *bp = vk_buf_new(vk, sizeof(ps), 0), *bf = vk_buf_new(vk, sizeof(freq), 0);
    for (int layout = 0; pr && layout < 2; layout++) {
        for (size_t i = 0; i < qn + kn; i++) q[i] = frand();
        vk_upload(vk, bq, 0, q, qn * 4);
        vk_upload(vk, bk, 0, k, kn * 4);
        vk_upload(vk, bp, 0, ps, sizeof(ps));
        vk_upload(vk, bf, 0, freq, sizeof(freq));
        PRope p = { vk_buf_addr(bq), vk_buf_addr(bk), vk_buf_addr(bp), vk_buf_addr(bf), R, NQ,
                    NK, HD, (uint32_t)layout, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f, HD, 0, 0 };
        vk_begin(vk);
        vk_dispatch(vk, pr, &p, R, 1, 1);
        vk_submit_wait(vk);
        vk_download(vk, bq, 0, gq, qn * 4);
        vk_download(vk, bk, 0, gq + qn, kn * 4);
        const float corr[2] = { 0.0f, 0.0f };
        double worst = 0;
        int at = 0;
        for (int r = 0; r < R; r++) {
            float *qr = q + (size_t)r * NQ * HD, *kr = k + (size_t)r * NK * HD;
            apply_rope_ex(qr, kr, freq, HD, ps[r], NQ, NK, 1.0f, 0.0f, 1.0f, corr, layout);
            const float *gr[2] = { gq + (size_t)r * NQ * HD, gq + qn + (size_t)r * NK * HD };
            const float *cr[2] = { qr, kr };
            for (int s = 0; s < 2; s++)
                for (int i = 0; i < NQ * HD; i++) {
                    double e = fabs((double)gr[s][i] - cr[s][i]);
                    if (e > worst) { worst = e; at = ps[r]; }
                }
        }
        printf("  rope (%s pairs), positions 0..300000: worst |gpu - cpu| %.2e (position %d)\n",
               layout ? "NEOX" : "NORM", worst, at);
        TEST_ASSERT(worst < ROPE_TOL, "rope.comp matches rope.c out to 300,000 positions");
    }
    VkBuf *bs[4] = { bq, bk, bp, bf };
    for (int i = 0; i < 4; i++) vk_buf_free(vk, bs[i]);
    free(q);
    vk_pipe_free(vk, pr);
}

/* Partial rotary (Phi-4-mini's shape, 2026-12-09): rope.comp with rot 96 of a head of 128
 * rotates each head's first 96 dims, NEOX pairs (i, i + 48), and keeps the last 32, as
 * qwen3moe_attention.c's q3_rope_partial (apply_rope_ex over the packed rotated parts). A
 * planted rot = hd fails the kept dims; a planted half of hd / 2 fails the pairs. */
static void test_rope_partial(VkCtx *vk) {
    typedef struct {
        uint64_t q, k, pos, freq;
        uint32_t rows, nq, nk, hd, layout;
        float freq_scale, ext_factor, attn_factor, corr0, corr1;
        uint32_t rot, qs, ks;
    } PRope;
    enum { NQ = 4, NK = 2, HD = 128, ROT = 96, R = 3 };
    static const int ps[R] = { 0, 17, 4000 };
    const uint32_t loc[1] = { 256 };
    VkPipe *pr = vk_pipe_new(vk, VKS_ROPE, VKS_ROPE_LEN, sizeof(PRope), loc, 1);
    TEST_ASSERT(pr != NULL, "rope pipeline (partial rotary)");
    float freq[ROT / 2], q[R * NQ * HD], k[R * NK * HD], g[R * (NQ + NK) * HD];
    rope_precompute_freqs(freq, ROT, 10000.0f);
    for (int i = 0; i < R * NQ * HD; i++) q[i] = frand();
    for (int i = 0; i < R * NK * HD; i++) k[i] = frand();
    VkBuf *bq = vk_buf_new(vk, sizeof(q), 0), *bk = vk_buf_new(vk, sizeof(k), 0);
    VkBuf *bp = vk_buf_new(vk, sizeof(ps), 0), *bf = vk_buf_new(vk, sizeof(freq), 0);
    double worst = 0;
    if (pr && bq && bk && bp && bf) {
        vk_upload(vk, bq, 0, q, sizeof(q));
        vk_upload(vk, bk, 0, k, sizeof(k));
        vk_upload(vk, bp, 0, ps, sizeof(ps));
        vk_upload(vk, bf, 0, freq, sizeof(freq));
        PRope p = { vk_buf_addr(bq), vk_buf_addr(bk), vk_buf_addr(bp), vk_buf_addr(bf), R, NQ,
                    NK, HD, ROPE_LAYOUT_NEOX, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f, ROT, 0, 0 };
        vk_begin(vk);
        vk_dispatch(vk, pr, &p, R, 1, 1);
        vk_submit_wait(vk);
        vk_download(vk, bq, 0, g, sizeof(q));
        vk_download(vk, bk, 0, g + R * NQ * HD, sizeof(k));
        const float corr[2] = { 0.0f, 0.0f };
        for (int r = 0; r < R; r++) {
            /* The CPU's form: the heads' rotated parts packed, rotated, unpacked. */
            float pq[NQ * ROT], pk[NK * ROT];
            float *qr = q + r * NQ * HD, *kr = k + r * NK * HD;
            for (int h = 0; h < NQ; h++) memcpy(pq + h * ROT, qr + h * HD, ROT * 4);
            for (int h = 0; h < NK; h++) memcpy(pk + h * ROT, kr + h * HD, ROT * 4);
            apply_rope_ex(pq, pk, freq, ROT, ps[r], NQ, NK, 1.0f, 0.0f, 1.0f, corr,
                          ROPE_LAYOUT_NEOX);
            for (int h = 0; h < NQ; h++) memcpy(qr + h * HD, pq + h * ROT, ROT * 4);
            for (int h = 0; h < NK; h++) memcpy(kr + h * HD, pk + h * ROT, ROT * 4);
        }
        for (int i = 0; i < R * NQ * HD; i++) worst = fmax(worst, fabs((double)g[i] - q[i]));
        for (int i = 0; i < R * NK * HD; i++)
            worst = fmax(worst, fabs((double)g[R * NQ * HD + i] - k[i]));
    }
    printf("  rope, partial rotary (96 of 128, NEOX): worst |gpu - cpu| %.2e\n", worst);
    TEST_ASSERT(pr && worst < ROPE_TOL, "rope.comp's partial rotary matches the CPU's");
    VkBuf *bs[4] = { bq, bk, bp, bf };
    for (int i = 0; i < 4; i++) vk_buf_free(vk, bs[i]);
    vk_pipe_free(vk, pr);
}

/* The last part's classifier step at one row, as vk_model.c records it
 * (2026-12-02): matvec on a Q6_K head into a device buffer of exactly one
 * row of logits, a barrier, and a copy into a host-readback buffer read
 * after the fence, 8 times. d: an odd vocabulary (TinyMixtral's 32003,
 * whose copy Mesa's ANV left partly unwritten before vk_copy split it)
 * and one a multiple of the workgroup's rows. */
static void test_head_copy(VkCtx *vk, VkPipe *pv, uint32_t rpw) {
    static const int ds[2] = { 32003, 32000 };
    for (int di = 0; di < 2; di++) {
        int n = 1024, d = ds[di], wt = WT_Q6K;
        void *w = make_w(wt, n, d);
        float *x = (float *)malloc((size_t)n * 4), *ref = (float *)malloc((size_t)d * 4);
        for (int i = 0; i < n; i++) x[i] = frand();
        for (int j = 0; j < d; j++) {
            double s = 0;
            for (int k = 0; k < n; k++) s += (double)x[k] * wval(wt, w, n, d, j, k);
            ref[j] = (float)s;
        }
        size_t wb = (size_t)n * d / 256 * 212;
        void *wdev = q6k_planes(w, n, d);
        VkBuf *bw = vk_buf_new(vk, wb, 0), *bx = vk_buf_new(vk, (size_t)n * 4, 0);
        VkBuf *bo = vk_buf_new(vk, (size_t)d * 4, 0);
        VkBuf *bh = vk_buf_new(vk, (size_t)d * 4, VK_BUF_READBACK);
        vk_upload(vk, bw, 0, wdev, wb);
        vk_upload(vk, bx, 0, x, (size_t)n * 4);
        PMatmul p = { vk_buf_addr(bw), vk_buf_addr(bx), vk_buf_addr(bo), (uint32_t)n, (uint32_t)d,
                      1, (uint32_t)wt, 0, 0 };
        int bad = 0;
        for (int round = 0; round < 8; round++) {
            memset(vk_buf_map(bh), 0xff, (size_t)d * 4);   /* NaNs: a missed copy shows */
            vk_begin(vk);
            vk_dispatch(vk, pv, &p, ((uint32_t)d + rpw - 1) / rpw, 1, 1);
            vk_barrier(vk);
            vk_copy(vk, bo, 0, bh, 0, (size_t)d * 4);
            vk_submit_wait(vk);
            const float *o = (const float *)vk_buf_map(bh);
            for (int j = 0; j < d; j++)
                bad += !(fabsf(o[j] - ref[j]) <= 1e-3f * (fabsf(ref[j]) + 1.0f));
        }
        char what[128];
        snprintf(what, sizeof(what), "classifier step (Q6_K, d=%d, one row, copied to the host, "
                 "8 rounds): %d logits wrong", d, bad);
        TEST_ASSERT(bad == 0, what);
        vk_buf_free(vk, bw); vk_buf_free(vk, bx); vk_buf_free(vk, bo); vk_buf_free(vk, bh);
        free(wdev); free(w); free(x); free(ref);
    }
}

/* quant_q8 then matvec_q8 (bn 0: workgroups of per_wg weight rows) or
 * matmul_q8 (bn > 0: tiles of per_wg weight rows by bn input rows) on Q8_0
 * weights. The reference quantizes x per
 * 32-block as tn_quantize_q8_0_act does, then sums over quant_q8's own
 * codes and scales where every code is within one of its own (else it
 * returns 1 + the count of codes further off). Returns relative L2 error. The
 * data comes from seed: the first rows of x, and w, are the same for any
 * row count. keep (rows x d floats, may be NULL) gets the output. */
static int g_q8_split;   /* run_q8_wt: weight-row tiles a dispatch, 0: one dispatch */

static double run_q8_wt(VkCtx *vk, VkPipe *pq, VkPipe *pv, int wt, uint32_t per_wg, uint32_t bn,
                        int n, int d, int rows, int acc, uint32_t seed, float *keep) {
    rng = seed;
    void *w = make_w(wt, n, d);
    float *x = (float *)malloc((size_t)rows * n * 4), *o = (float *)malloc((size_t)rows * d * 4);
    float *o0 = (float *)malloc((size_t)rows * d * 4), *xr = (float *)malloc((size_t)rows * n * 4);
    for (int i = 0; i < rows * n; i++) x[i] = frand() * (i % 7 == 0 ? 4.0f : 1.0f);
    for (int i = 0; i < rows * d; i++) o0[i] = frand();
    /* The codes as tn_quantize_q8_0_act makes them. */
    for (int b = 0; b < rows * n / 32; b++) {
        float amax = 0;
        for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(x[b * 32 + i]));
        float id = amax > 0 ? 127.0f / amax : 0.0f;
        for (int i = 0; i < 32; i++) xr[b * 32 + i] = nearbyintf(x[b * 32 + i] * id);
    }
    size_t xq_bytes = (size_t)rows * n + (size_t)rows * (n / 32) * 8;   /* codes, scales, sums */
    size_t wb = wt == WT_Q6K ? (size_t)n * d / 256 * 212 : wbytes(wt, n, d);
    void *wdev = wt == WT_Q6K ? q6k_planes(w, n, d) : w;
    VkBuf *bw = vk_buf_new(vk, wb, 0), *bx = vk_buf_new(vk, (size_t)rows * n * 4, 0);
    VkBuf *bq = vk_buf_new(vk, xq_bytes, 0), *bo = vk_buf_new(vk, (size_t)rows * d * 4, 0);
    vk_upload(vk, bw, 0, wdev, wb);
    if (wdev != w) free(wdev);
    vk_upload(vk, bx, 0, x, (size_t)rows * n * 4);
    vk_upload(vk, bo, 0, o0, (size_t)rows * d * 4);
    PQuant pqc = { vk_buf_addr(bx), vk_buf_addr(bq), (uint32_t)n, (uint32_t)rows };
    PMatmul p = { vk_buf_addr(bw), vk_buf_addr(bq), vk_buf_addr(bo), (uint32_t)n, (uint32_t)d,
                  (uint32_t)rows, (uint32_t)wt, (uint32_t)acc, 0 };
    vk_begin(vk);
    vk_dispatch(vk, pq, &pqc, ((uint32_t)(rows * n / 32) + 255) / 256, 1, 1);
    vk_barrier(vk);
    /* g_q8_split > 0: the grid's weight-row tiles over dispatches of that
     * many (p.pad: the first tile), as vk_model.c's mm on emulated dots. */
    const uint32_t gx = ((uint32_t)d + per_wg - 1) / per_wg;
    const uint32_t gy = bn ? ((uint32_t)rows + bn - 1) / bn : 1;
    const uint32_t step = g_q8_split > 0 ? (uint32_t)g_q8_split : gx;
    for (uint32_t x0 = 0; x0 < gx; x0 += step) {
        p.pad = x0;
        vk_dispatch(vk, pv, &p, gx - x0 < step ? gx - x0 : step, gy, 1);
    }
    vk_submit_wait(vk);
    vk_download(vk, bo, 0, o, (size_t)rows * d * 4);
    if (keep) memcpy(keep, o, (size_t)rows * d * 4);
    /* The reference reads quant_q8's own codes: the GPU's 127 / amax may
     * be an ulp off the CPU's (Vulkan allows 2.5 ulp for a division), which
     * moves an element on a rounding tie by one code. Codes more than one
     * apart are a quantizer bug. */
    int8_t *xq = (int8_t *)malloc(xq_bytes);
    vk_download(vk, bq, 0, xq, xq_bytes);
    const float *xs = (const float *)(const void *)(xq + (size_t)rows * n);
    const float *xsum = xs + (size_t)rows * (n / 32);   /* each block's code sum */
    int off = 0;
    for (int b = 0; b < rows * n / 32; b++) {
        int sum = 0;
        for (int i = 0; i < 32; i++) {
            off += fabsf(xr[b * 32 + i] - (float)xq[b * 32 + i]) > 1.0f;
            xr[b * 32 + i] = xs[b] * (float)xq[b * 32 + i];   /* x as matvec_q8 sees it */
            sum += xq[b * 32 + i];
        }
        off += xsum[b] != (float)sum;
    }
    free(xq);
    if (off) {
        vk_buf_free(vk, bw); vk_buf_free(vk, bx); vk_buf_free(vk, bq); vk_buf_free(vk, bo);
        free(w); free(x); free(o); free(o0); free(xr);
        return 1.0 + off;
    }
    double num = 0, den = 0;
    for (int r = 0; r < rows; r++)
        for (int j = 0; j < d; j++) {
            double s = acc ? o0[(size_t)r * d + j] : 0;
            for (int k = 0; k < n; k++)
                s += (double)xr[(size_t)r * n + k] * wval(wt, w, n, d, j, k);
            double e = o[(size_t)r * d + j] - s;
            num += e * e; den += s * s;
        }
    vk_buf_free(vk, bw); vk_buf_free(vk, bx); vk_buf_free(vk, bq); vk_buf_free(vk, bo);
    free(w); free(x); free(o); free(o0); free(xr);
    return sqrt(num / (den > 0 ? den : 1));
}

static double run_q8(VkCtx *vk, VkPipe *pq, VkPipe *pv, uint32_t per_wg, uint32_t bn, int n, int d,
                     int rows, int acc, uint32_t seed, float *keep) {
    return run_q8_wt(vk, pq, pv, 2, per_wg, bn, n, d, rows, acc, seed, keep);
}

/* matvec_kq (2026-11-30): Q4_K and Q6_K weights on quant_q8's 8-bit
 * activations, in the pipelines vk_model.c makes at subgroup size sg
 * (matvec_q8's shapes): against the reference over the same codes, and
 * batch invariance across the pass widths and a 64-row step, as for
 * matvec_q8. q5: the same for matvec_kq5 (the shader built with KQ_Q5K,
 * which vk_model.c takes where a part keeps Q5_K native), with Q5_K too. */
static void test_matvec_kq(VkCtx *vk, VkPipe *pq, uint32_t sg, int q5) {
    static const uint32_t wr[5] = { 2, 1, 1, 4, 4 };   /* MVQ_WR */
    VkPipe *pk[5];
    uint32_t per_wg[5];
    int ok = 1;
    const int nt = q5 ? 3 : 2;   /* KQ_TYPES: Q4_K, Q6_K, then Q5_K */
    const char *kn = q5 ? "matvec_kq5" : "matvec_kq";
    char what[128];
    for (int i = 0; i < 5; i++) {
        const uint32_t spec[4] = { 128, wr[i], 1u << i, 32 };
        pk[i] = q5 ? vk_pipe_new_sg(vk, VKS_MATVEC_KQ5, VKS_MATVEC_KQ5_LEN, sizeof(PMatmul), spec,
                                    4, sg)
                   : vk_pipe_new_sg(vk, VKS_MATVEC_KQ, VKS_MATVEC_KQ_LEN, sizeof(PMatmul), spec,
                                    4, sg);
        per_wg[i] = wr[i] * (128 / sg);
        ok = ok && pk[i];
    }
    snprintf(what, sizeof(what), "%s pipelines, subgroups of %u", kn, sg);
    TEST_ASSERT(ok, what);
    /* n: one super-block, a chunk and a half (48 blocks), two chunks; d:
     * partial row groups. */
    static const int kqs[][2] = { { 256, 70 }, { 1536, 33 }, { 2048, 130 } };
    static const int runs[][2] = { { 0, 1 }, { 1, 2 }, { 2, 3 }, { 3, 8 }, { 4, 11 }, { 4, 16 },
                                   { 4, 33 } };
    for (int t = 0; ok && t < nt; t++)
        for (size_t s = 0; s < sizeof(kqs) / sizeof(kqs[0]); s++)
            for (size_t k = 0; k < sizeof(runs) / sizeof(runs[0]); k++) {
                int wt = KQ_TYPES[t], i = runs[k][0], rows = runs[k][1], acc = (int)(k & 1);
                double e = run_q8_wt(vk, pq, pk[i], wt, per_wg[i], 0, kqs[s][0], kqs[s][1], rows,
                                     acc, 888u + (uint32_t)s, NULL);
                snprintf(what, sizeof(what),
                         "%s %s (sg %u, %d-row passes) n=%d d=%d rows=%d%s: rel L2 %.1e",
                         kn, kq_name(wt), sg, 1 << i, kqs[s][0], kqs[s][1], rows,
                         acc ? " acc" : "", e);
                TEST_ASSERT(e < 1e-4, what);
            }
    for (int t = 0; ok && t < nt; t++) {
        int wt = KQ_TYPES[t], n = 2048, d = 130;
        float *o16 = (float *)malloc((size_t)16 * d * 4), *oi = (float *)malloc((size_t)64 * d * 4);
        run_q8_wt(vk, pq, pk[4], wt, per_wg[4], 0, n, d, 16, 0, 4343u, o16);
        int same = 1;
        for (int i = 0; i < 4; i++) {
            run_q8_wt(vk, pq, pk[i], wt, per_wg[i], 0, n, d, 1 << i, 0, 4343u, oi);
            same &= memcmp(oi, o16, (size_t)(1 << i) * d * 4) == 0;
        }
        run_q8_wt(vk, pq, pk[4], wt, per_wg[4], 0, n, d, 64, 0, 4343u, oi);
        same &= memcmp(oi, o16, (size_t)16 * d * 4) == 0;
        snprintf(what, sizeof(what),
                 "%s %s (sg %u): 1-, 2-, 4-, 8- and 64-row steps give the 16-row pass's "
                 "bits", kn, kq_name(wt), sg);
        TEST_ASSERT(same, what);
        free(o16); free(oi);
    }
    for (int i = 0; i < 5; i++) vk_pipe_free(vk, pk[i]);
}

/* The matvec_q8 pipelines vk_model.c makes, at subgroup size sg: each
 * against the reference, and batch invariance across them. */
static void test_matvec_q8(VkCtx *vk, VkPipe *pq, uint32_t sg) {
    static const uint32_t wr[5] = { 2, 1, 1, 4, 4 };   /* MVQ_WR */
    VkPipe *pv8[5];
    uint32_t per_wg[5];
    int ok = 1;
    char what[128];
    for (int i = 0; i < 5; i++) {
        const uint32_t spec[4] = { 128, wr[i], 1u << i, 32 };
        pv8[i] = vk_pipe_new_sg(vk, VKS_MATVEC_Q8, VKS_MATVEC_Q8_LEN, sizeof(PMatmul), spec, 4, sg);
        per_wg[i] = wr[i] * (128 / sg);
        ok = ok && pv8[i];
    }
    snprintf(what, sizeof(what), "matvec_q8 pipelines, subgroups of %u", sg);
    TEST_ASSERT(ok, what);
    /* n: fewer blocks than a staged chunk, a partial chunk, two chunks;
     * d: partial row groups. Rows: full and partial passes of each width,
     * and 16 rows on two 8-row passes. */
    static const int q8s[][2] = { { 96, 70 }, { 1056, 33 }, { 2048, 130 } };
    /* { pipeline, rows } */
    static const int runs[][2] = { { 0, 1 }, { 1, 2 }, { 2, 3 }, { 2, 4 }, { 3, 5 }, { 3, 8 }, { 3, 16 },
                                   { 4, 11 }, { 4, 16 }, { 4, 17 }, { 4, 33 }, { 4, 64 } };
    for (size_t s = 0; ok && s < sizeof(q8s) / sizeof(q8s[0]); s++)
        for (size_t k = 0; k < sizeof(runs) / sizeof(runs[0]); k++) {
            int i = runs[k][0], rows = runs[k][1], acc = (int)(k & 1);
            double e = run_q8(vk, pq, pv8[i], per_wg[i], 0, q8s[s][0], q8s[s][1], rows, acc,
                              777u + (uint32_t)s, NULL);
            snprintf(what, sizeof(what),
                     "matvec_q8 (sg %u, %d-row passes) n=%d d=%d rows=%d%s: rel L2 %.1e", sg,
                     1 << i, q8s[s][0], q8s[s][1], rows, acc ? " acc" : "", e);
            TEST_ASSERT(e < 1e-4, what);
        }
    /* Batch invariance: the first rows of a 16-row pass, bit for bit, from
     * each narrower pass (same seed: same weights and rows), and a 64-row
     * step's (four 16-row passes, as vk_model.c runs steps past 16 rows)
     * from the 16-row pass. */
    if (ok) {
        int n = 2048, d = 130;
        float *o16 = (float *)malloc((size_t)16 * d * 4), *oi = (float *)malloc((size_t)64 * d * 4);
        run_q8(vk, pq, pv8[4], per_wg[4], 0, n, d, 16, 0, 4242u, o16);
        for (int i = 0; i < 4; i++) {
            int rows = 1 << i;
            run_q8(vk, pq, pv8[i], per_wg[i], 0, n, d, rows, 0, 4242u, oi);
            snprintf(what, sizeof(what), "matvec_q8 (sg %u): %d-row pass gives the 16-row pass's bits", sg, rows);
            TEST_ASSERT(memcmp(oi, o16, (size_t)rows * d * 4) == 0, what);
        }
        run_q8(vk, pq, pv8[4], per_wg[4], 0, n, d, 64, 0, 4242u, oi);
        snprintf(what, sizeof(what),
                 "matvec_q8 (sg %u): a 64-row step gives the 16-row pass's bits", sg);
        TEST_ASSERT(memcmp(oi, o16, (size_t)16 * d * 4) == 0, what);
        free(o16); free(oi);
    }
    for (int i = 0; i < 5; i++) vk_pipe_free(vk, pv8[i]);
}

/* matmul_q8 (2026-11-29), with vk_model.c's tile (64 x 64, 4 blocks a
 * stage): against the reference at shapes with partial tiles and stages,
 * and batch invariance: a row's output has the same bits in a 70-row and
 * a 200-row step (other tiles, other rows beside it). */
static void test_matmul_q8(VkCtx *vk, VkPipe *pq) {
    const uint32_t spec[4] = { 256, 64, 64, 4 };
    VkPipe *pm = vk_pipe_new(vk, VKS_MATMUL_Q8, VKS_MATMUL_Q8_LEN, sizeof(PMatmul), spec, 4);
    TEST_ASSERT(pm != NULL, "matmul_q8 pipeline");
    if (!pm) return;
    static const int sh[][3] = { { 96, 70, 17 }, { 1056, 33, 65 }, { 2048, 130, 200 },
                                 { 160, 257, 64 } };
    char what[128];
    for (size_t s = 0; s < sizeof(sh) / sizeof(sh[0]); s++)
        for (int acc = 0; acc < 2; acc++) {
            double e = run_q8(vk, pq, pm, 64, 64, sh[s][0], sh[s][1], sh[s][2], acc,
                              99u + (uint32_t)s, NULL);
            snprintf(what, sizeof(what), "matmul_q8 n=%d d=%d rows=%d%s: rel L2 %.1e", sh[s][0],
                     sh[s][1], sh[s][2], acc ? " acc" : "", e);
            TEST_ASSERT(e < 1e-4, what);
        }
    int n = 1056, d = 130;
    float *o70 = (float *)malloc((size_t)70 * d * 4), *o200 = (float *)malloc((size_t)200 * d * 4);
    run_q8(vk, pq, pm, 64, 64, n, d, 70, 0, 5151u, o70);
    run_q8(vk, pq, pm, 64, 64, n, d, 200, 0, 5151u, o200);
    TEST_ASSERT(memcmp(o70, o200, (size_t)70 * d * 4) == 0,
                "matmul_q8: a 70-row step gives the 200-row step's bits");
    /* Row 5-312: the 200-row step's 3 weight-row tiles one dispatch at a time. */
    g_q8_split = 1;
    run_q8(vk, pq, pm, 64, 64, n, d, 70, 0, 5151u, o70);
    g_q8_split = 0;
    TEST_ASSERT(memcmp(o70, o200, (size_t)70 * d * 4) == 0,
                "matmul_q8: a step split into one dispatch a weight-row tile has its bits");
    free(o70); free(o200);
    vk_pipe_free(vk, pm);
}
/* matmul_q8_cm (2026-11-30, int8 cooperative matrices), with vk_model.c's
 * shape (128 input rows by 64 weight rows in 8 subgroups, two blocks a
 * stage) and a second one (64 x 128, TM 2): against the reference at
 * shapes with partial tiles and an odd number of blocks, and batch
 * invariance as for matmul_q8. */
static void test_matmul_q8_cm_shape(VkCtx *vk, VkPipe *pq, const uint32_t spec[6]) {
    VkPipe *pm = vk_pipe_new(vk, VKS_MATMUL_Q8_CM, VKS_MATMUL_Q8_CM_LEN, sizeof(PMatmul), spec, 6);
    TEST_ASSERT(pm != NULL, "matmul_q8_cm pipeline");
    if (!pm) return;
    uint32_t in_rows = spec[1] * spec[3] * 16, w_rows = spec[2] * spec[4] * 16;
    static const int sh[][3] = { { 96, 70, 17 }, { 1056, 33, 65 }, { 2048, 130, 200 },
                                 { 160, 257, 129 } };
    char what[128];
    for (size_t s = 0; s < sizeof(sh) / sizeof(sh[0]); s++)
        for (int acc = 0; acc < 2; acc++) {
            double e = run_q8(vk, pq, pm, w_rows, in_rows, sh[s][0], sh[s][1], sh[s][2], acc,
                              99u + (uint32_t)s, NULL);
            snprintf(what, sizeof(what), "matmul_q8_cm %ux%u n=%d d=%d rows=%d%s: rel L2 %.1e",
                     in_rows, w_rows, sh[s][0], sh[s][1], sh[s][2], acc ? " acc" : "", e);
            TEST_ASSERT(e < 1e-4, what);
        }
    int n = 1056, d = 130;
    float *o70 = (float *)malloc((size_t)70 * d * 4), *o200 = (float *)malloc((size_t)200 * d * 4);
    run_q8(vk, pq, pm, w_rows, in_rows, n, d, 70, 0, 5151u, o70);
    run_q8(vk, pq, pm, w_rows, in_rows, n, d, 200, 0, 5151u, o200);
    TEST_ASSERT(memcmp(o70, o200, (size_t)70 * d * 4) == 0,
                "matmul_q8_cm: a 70-row step gives the 200-row step's bits");
    free(o70); free(o200);
    vk_pipe_free(vk, pm);
}

/* matmul_kq_cm, Q4_K, Q6_K and Q5_K weights (2026-12-01; the weight type is
 * spec 6), in matmul_q8_cm's shape and in the type's own (vk_model.c's
 * KQCM_SHAPE, 2026-12-02; for Q4_K and Q5_K also every shape kq_shape_probe may pick,
 * 2026-12-03): against the reference over quant_q8's codes at
 * shapes with partial tiles and several super-blocks, and a 70-row step's
 * rows with the bits of the same rows in a 200-row step: in the same shape
 * for Q4_K and Q5_K, and in Q6_K's other shape for Q6_K (vk_model.c picks Q6_K's
 * shape by the step's size, so its shapes must agree bit for bit; Q4_K's
 * do not on an RTX 3070 Ti, and vk_model.c gives Q4_K one shape). */
static void test_matmul_kq_cm(VkCtx *vk, VkPipe *pq) {
    static const int sh[][3] = { { 256, 70, 65 }, { 768, 130, 200 }, { 512, 257, 129 } };
    enum { NK = 4 };
    static const uint32_t shapes[3][NK][6] = {
        { { 256, 8, 1, 1, 4, 2 }, { 256, 4, 2, 2, 2, 4 }, { 256, 4, 2, 2, 2, 2 },
          { 128, 4, 1, 2, 4, 2 } },                                /* Q4_K */
        { { 256, 8, 1, 1, 4, 2 }, { 128, 4, 1, 2, 4, 2 } },     /* Q6_K */
        { { 256, 8, 1, 1, 4, 2 }, { 256, 4, 2, 2, 2, 4 }, { 256, 4, 2, 2, 2, 2 },
          { 128, 4, 1, 2, 4, 2 } } };                              /* Q5_K */
    char what[128];
    /* Each check for the fragment epilogue (EPI 0) and, where vk_kq_epi takes it, the
     * per-element one (EPI 1, 2026-12-03) with the dots read through the bias (EPI_BIAS 1)
     * and converted (0); each with the output staged in Aq (CS_ALIAS 1) and in its own array
     * (0), so either form stays tested, and the two must give the same bits: vk_model.c picks
     * Q6_K's wide pipeline's form per device (kq_cs_probe) while its narrow one keeps 0. */
    const uint32_t epi_hi = vk_kq_epi(vk) ? 2 : 0;
    float *own_bits[3][3][NK] = { { { NULL } } };   /* cs 0's 70-row outputs */
    for (uint32_t ev = 0; ev <= epi_hi; ev++)
    for (uint32_t cs = 0; cs < 2; cs++)
    for (int t = 0; t < 3; t++) {
        int wt = KQ_TYPES[t];
        const uint32_t epi = ev != 0, bias = ev != 2;
        char tn[32];
        snprintf(tn, sizeof(tn), "%s%s%s", kq_name(wt),
                 ev == 0 ? "" : ev == 1 ? " epi1" : " epi1 i2f", cs ? " cs-aq" : "");
        int nk = wt == WT_Q6K ? 2 : NK, ok = 1;
        VkPipe *pm[NK] = { NULL };
        for (int k = 0; k < nk; k++) {
            const uint32_t *q = shapes[t][k];
            const uint32_t spec[10] = { q[0], q[1], q[2], q[3], q[4], q[5], (uint32_t)wt, epi,
                                        bias, cs };
            pm[k] = vk_pipe_new(vk, VKS_MATMUL_KQ_CM, VKS_MATMUL_KQ_CM_LEN, sizeof(PMatmul),
                                spec, 10);
            snprintf(what, sizeof(what), "matmul_kq_cm %s pipeline, shape %u,%u,%u,%u,%u", tn,
                     q[1], q[2], q[3], q[4], q[5]);
            TEST_ASSERT(pm[k] != NULL, what);
            ok = ok && pm[k];
        }
        if (!ok) continue;
        for (int k = 0; k < nk; k++)
            for (size_t s = 0; s < sizeof(sh) / sizeof(sh[0]); s++)
                for (int acc = 0; acc < 2; acc++) {
                    double e = run_q8_wt(vk, pq, pm[k], wt, 64, 128, sh[s][0], sh[s][1],
                                         sh[s][2], acc, 61u + (uint32_t)s, NULL);
                    snprintf(what, sizeof(what),
                             "matmul_kq_cm %s shape %d n=%d d=%d rows=%d%s: rel L2 %.1e", tn, k,
                             sh[s][0], sh[s][1], sh[s][2], acc ? " acc" : "", e);
                    /* f32-like (T4: at most 1.3e-7): Q4_K's min term with only the high f16
                     * half of its input side reaches 5.8e-5 (2026-12-05, row 5-130). */
                    TEST_ASSERT(e < 1e-5, what);
                }
        int n = 768, d = 130;
        float *o70 = (float *)malloc((size_t)70 * d * 4);
        float *o200 = (float *)malloc((size_t)200 * d * 4);
        for (int k = 0; k < nk; k++) {
            int k2 = wt == WT_Q6K ? 1 - k : k;
            run_q8_wt(vk, pq, pm[k], wt, 64, 128, n, d, 70, 0, 7171u, o70);
            run_q8_wt(vk, pq, pm[k2], wt, 64, 128, n, d, 200, 0, 7171u, o200);
            snprintf(what, sizeof(what),
                     "matmul_kq_cm %s: a 70-row step in shape %d gives the bits of a 200-row "
                     "step in shape %d", tn, k, k2);
            TEST_ASSERT(memcmp(o70, o200, (size_t)70 * d * 4) == 0, what);
            float **ob = &own_bits[ev][t][k];
            if (cs == 0 && (*ob = (float *)malloc((size_t)70 * d * 4)) != NULL) {
                memcpy(*ob, o70, (size_t)70 * d * 4);
            } else if (cs == 1 && *ob) {
                snprintf(what, sizeof(what), "matmul_kq_cm %s shape %d: the bits of the output "
                         "staged in its own array", tn, k);
                TEST_ASSERT(memcmp(*ob, o70, (size_t)70 * d * 4) == 0, what);
            }
        }
        free(o70); free(o200);
        for (int k = 0; k < nk; k++) vk_pipe_free(vk, pm[k]);
    }
    for (int e = 0; e < 3; e++)
        for (int w = 0; w < 3; w++)
            for (int k = 0; k < NK; k++) free(own_bits[e][w][k]);
}

/* vk_acc_layout (2026-12-03, row 5-122): where the device keeps each element of a 16 x 16 f32
 * accumulator. Each of the 256 elements is held exactly once; the map is printed (lane 0 and
 * lane 1 in full, the rest as a checksum) for the epilogue's design. */
static void test_acc_layout(VkCtx *vk) {
    int map[256], seen[256] = { 0 };
    int n = vk_acc_layout(vk, map);
    if (!n) { printf("  (no 8-element f32 accumulator layout) acc_layout skipped\n"); return; }
    int ok = 1;
    for (int i = 0; i < 256; i++) ok &= map[i] >= 0 && map[i] < 256 && !seen[map[i]]++;
    TEST_ASSERT(ok, "acc_layout: every accumulator element is held by exactly one lane");
    for (int l = 0; l < 4; l++) {
        printf("  acc_layout lane %d:", l);
        for (int i = 0; i < 8; i++) printf(" (%d,%d)", map[l * 8 + i] / 16, map[l * 8 + i] % 16);
        printf("\n");
    }
    printf("  acc_layout lane 31:");
    for (int i = 0; i < 8; i++) printf(" (%d,%d)", map[248 + i] / 16, map[248 + i] % 16);
    printf("\n");
}

/* Every specialization constant id up to VK_PIPE_MAX_SPEC - 1 reaches the shader
 * (spec_consts.comp writes them back; an id the driver never got reads as its default,
 * id + 1000), and one more constant than that refuses the pipeline rather than dropping
 * one. matmul_kq_cm's EPI_BIAS is id 8: with the old cap of 8 it was never set. */
static void test_spec_consts(VkCtx *vk) {
    uint32_t spec[VK_PIPE_MAX_SPEC + 1];
    spec[0] = 32;
    for (uint32_t i = 1; i <= VK_PIPE_MAX_SPEC; i++) spec[i] = 7 * i + 3;
    VkPipe *pp = vk_pipe_new(vk, VKS_SPEC_CONSTS, VKS_SPEC_CONSTS_LEN, 8, spec, VK_PIPE_MAX_SPEC);
    VkBuf *out = vk_buf_new(vk, VK_PIPE_MAX_SPEC * 4, VK_BUF_READBACK);
    uint32_t got[VK_PIPE_MAX_SPEC] = { 0 };
    int ran = 0;
    TEST_ASSERT(pp && out, "spec_consts pipeline with VK_PIPE_MAX_SPEC constants");
    if (pp && out && vk_begin(vk) == 0) {
        uint64_t addr = vk_buf_addr(out);
        vk_dispatch(vk, pp, &addr, 1, 1, 1);
        ran = vk_submit_wait(vk) == 0 && vk_download(vk, out, 0, got, sizeof(got)) == 0;
    }
    int ok = ran;
    for (uint32_t i = 0; ok && i < VK_PIPE_MAX_SPEC; i++) {
        if (got[i] != spec[i]) {
            printf("  spec constant %u: %u, set %u\n", i, got[i], spec[i]);
            ok = 0;
        }
    }
    TEST_ASSERT(ok, "every specialization constant id reaches the shader");
    vk_buf_free(vk, out);
    vk_pipe_free(vk, pp);
    VkPipe *over = vk_pipe_new(vk, VKS_SPEC_CONSTS, VKS_SPEC_CONSTS_LEN, 8, spec,
                               VK_PIPE_MAX_SPEC + 1);
    TEST_ASSERT(over == NULL, "a pipeline with more than VK_PIPE_MAX_SPEC constants is refused");
    vk_pipe_free(vk, over);
}

/* The device's buffer limits (row 5-283): vk_max_buffer, the smaller of the advisory
 * maxMemoryAllocationSize and the hard maxBufferSize, at most the hard one; vk_buf_new
 * refuses one byte past the hard limit without asking the driver, remembering the size as a
 * hard refusal for the caller's message (vk_buf_too_big, which clears it). A buffer within
 * the limits is made as before. A device without a known hard limit (SIZE_MAX) skips the
 * refusal: asking for SIZE_MAX bytes would only test the driver. */
static void test_buf_limit(VkCtx *vk) {
    const char *why = NULL, *hwhy = NULL;
    const size_t lim = vk_max_buffer(vk, &why), hard = vk_max_buffer_hard(vk, &hwhy);
    printf("  largest buffer: %.2f GiB planned (%s), %.2f GiB hard (%s)\n",
           (double)lim / 1073741824.0, why, (double)hard / 1073741824.0, hwhy);
    TEST_ASSERT(lim >= ((size_t)1 << 30) && lim <= hard && why && strstr(why, "max") == why,
                "vk_max_buffer: at least the 1 GiB every device offers, at most the hard limit");
    int h = 0;
    (void)vk_buf_too_big(vk, NULL);
    if (hard < SIZE_MAX) {
        VkBuf *big = vk_buf_new(vk, hard + 1, 0);
        TEST_ASSERT(big == NULL && vk_buf_too_big(vk, &h) == hard + 1 && h == 1 &&
                        vk_buf_too_big(vk, NULL) == 0,
                    "vk_buf_new refuses a buffer past the hard limit, and vk_buf_too_big names "
                    "it once");
        vk_buf_free(vk, big);
    }
    VkBuf *small = vk_buf_new(vk, 4096, 0);
    TEST_ASSERT(small != NULL && vk_buf_too_big(vk, NULL) == 0,
                "a buffer within the limits is made and records no refusal");
    vk_buf_free(vk, small);
}

static void test_matmul_q8_cm(VkCtx *vk, VkPipe *pq) {
    static const uint32_t shapes[2][6] = { { 256, 8, 1, 1, 4, 2 }, { 256, 2, 4, 2, 2, 1 } };
    for (int i = 0; i < 2; i++) test_matmul_q8_cm_shape(vk, pq, shapes[i]);
    test_matmul_kq_cm(vk, pq);
}

/* kv_ofs: the layer's first element of a block's position; pos_elems: a position's elements
 * over every layer (vk_model.c's Layer.kv_ofs and pos_elems); tbl: the step's block tables
 * (kv_tables). */
typedef struct { uint64_t k, v, kc, vc, pos, tbl; uint32_t rows, nk, hd, max_seq, kv_ofs,
                 pos_elems; uint64_t kcs, vcs; } PKv;
typedef struct { uint64_t q, kc, vc, pos, tbl, out; uint32_t rows, nq, nk, window, max_seq,
                 kv_ofs, pos_elems; float scale; uint32_t chunk, n_split; uint64_t part, map;
                 uint64_t kcs, vcs, sinks; } PAttn;

/* A step's block tables in vk_model.c stage_tables' format (common.glsl kv_block) for n rows
 * of one sequence, whose block i is ids[i] (nb of them): int r holds row r's offset from r to
 * the entries, which follow the n row ints. */
static VkBuf *kv_tables(VkCtx *vk, int n, const int *ids, int nb) {
    const size_t bytes = (size_t)(n + nb) * sizeof(int);
    int *t = (int *)malloc(bytes);
    VkBuf *b = t ? vk_buf_new(vk, bytes, 0) : NULL;
    if (b) {
        for (int r = 0; r < n; r++) t[r] = n - r;
        memcpy(t + n, ids, (size_t)nb * sizeof(int));
        vk_upload(vk, b, 0, t, bytes);
    }
    free(t);
    return b;
}

/* The first element of KV head h's region in block blk (common.glsl kv_head_base): K inside
 * it is [hd / 4][DV_KV_BLOCK][4], V [DV_KV_BLOCK][hd]; an 8-bit cache's scales start at the
 * region's element / 32 in f16s. */
static size_t kv_head_at(int blk, uint32_t pos_elems, uint32_t kv_ofs, int h, int hd) {
    return ((size_t)blk * pos_elems + kv_ofs + (size_t)h * (size_t)hd) * DV_KV_BLOCK;
}

/* test_kv_q8's and kv_q8_attend's sequence: its blocks 0 and 1 in blocks 2 and 0 of a cache
 * of KVQ8_BLOCKS (block 1 unused), so a lookup that ignores the table reads another block. */
enum { KVQ8_BLOCKS = 3 };
static const int kvq8_ids[2] = { 2, 0 };

/* attn.comp (one head a workgroup) and attn_gqa.comp over the 8-bit cache kv_store wrote (pk's
 * buffers; codes and sc its host copies): one query row of 4 query heads (2 a KV head) at
 * position p1 of the same sequence (kvq8_ids) and layer, whose positions 0..p1 hold every
 * element, against an f64 attention over the dequantized codes. Positions kv_store did not
 * write are filled first, through the same pipeline. */
static void kv_q8_attend(VkCtx *vk, const PKv *pk, VkBuf *const cache[4], int p1) {
    enum { NQ = 4, BS = DV_KV_BLOCK };
    const int nk = (int)pk->nk, hd = (int)pk->hd, np = p1 + 1, nb = hd / 32;
    const size_t elems = (size_t)KVQ8_BLOCKS * pk->pos_elems * BS, row = (size_t)np * nk * hd;
    const uint32_t kspec[3] = { 64, 2, (uint32_t)hd }, aspec[3] = { 128, 2, (uint32_t)hd };
    const uint32_t gspec[4] = { 128, NQ / 2, 2, (uint32_t)hd };
    VkPipe *ps = vk_pipe_new(vk, VKS_KV_STORE, VKS_KV_STORE_LEN, sizeof(PKv), kspec, 3);
    VkPipe *pa = vk_pipe_new(vk, VKS_ATTN, VKS_ATTN_LEN, sizeof(PAttn), aspec, 3);
    VkPipe *pg = vk_pipe_new(vk, VKS_ATTN_GQA, VKS_ATTN_GQA_LEN, sizeof(PAttn), gspec, 4);
    TEST_ASSERT(ps && pa && pg, "kv_store and attention pipelines (8-bit KV)");
    float *kx = (float *)malloc(row * 4), *vx = (float *)malloc(row * 4);
    float q[NQ * 128], o[2][NQ * 128];
    int pos[2 * BS];
    for (size_t i = 0; i < row; i++) {
        const int b = (int)(i % (size_t)hd) / 32;
        const float r = b == 1 ? 1e-4f : b == 2 ? 30.0f : 1.0f;
        kx[i] = frand() * r; vx[i] = frand() * r;
    }
    for (int i = 0; i < NQ * hd; i++) q[i] = frand() * 0.2f;
    for (int i = 0; i < np; i++) pos[i] = i;
    VkBuf *bk = vk_buf_new(vk, row * 4, 0), *bv = vk_buf_new(vk, row * 4, 0);
    VkBuf *bp = vk_buf_new(vk, sizeof(pos), 0), *bt = kv_tables(vk, np, kvq8_ids, 2);
    VkBuf *bq = vk_buf_new(vk, sizeof(q), 0), *bo = vk_buf_new(vk, sizeof(o[0]), 0);
    vk_upload(vk, bk, 0, kx, row * 4);
    vk_upload(vk, bv, 0, vx, row * 4);
    vk_upload(vk, bp, 0, pos, sizeof(pos));
    vk_upload(vk, bq, 0, q, sizeof(q));
    /* Positions 0..p1, layer pk->layer, through kv_store; then one query row at p1 (pos[p1],
     * row 0 of the same tables) through each attention kernel. */
    PKv w = *pk;
    w.k = vk_buf_addr(bk); w.v = vk_buf_addr(bv); w.pos = vk_buf_addr(bp); w.tbl = vk_buf_addr(bt);
    w.rows = (uint32_t)np;
    const float scale = 1.0f / sqrtf((float)hd);
    PAttn a = { vk_buf_addr(bq), pk->kc, pk->vc, vk_buf_addr(bp) + (uint64_t)p1 * 4,
                vk_buf_addr(bt), vk_buf_addr(bo), 1, NQ, (uint32_t)nk, 0, pk->max_seq,
                pk->kv_ofs, pk->pos_elems, scale, 0, 0, 0, 0, pk->kcs, pk->vcs, 0 };
    for (int k = 0; ps && pa && pg && k < 2; k++) {
        vk_begin(vk);
        if (k == 0) {
            vk_dispatch(vk, ps, &w, (uint32_t)np, 1, 1);
            vk_barrier(vk);
            vk_dispatch(vk, pa, &a, 1, NQ, 1);
        } else {
            vk_dispatch(vk, pg, &a, 1, (uint32_t)nk, 1);
        }
        vk_submit_wait(vk);
        vk_download(vk, bo, 0, o[k], sizeof(o[0]));
    }
    /* The reference: the device's codes and scales, dequantized in common.glsl's layout, under
     * an f64 softmax. */
    signed char *kc = (signed char *)malloc(elems), *vc = (signed char *)malloc(elems);
    uint16_t *ks = (uint16_t *)malloc(elems / 16), *vs = (uint16_t *)malloc(elems / 16);
    double worst[2] = { 0, 0 };
    if (kc && vc && ks && vs && vk_download(vk, cache[0], 0, kc, elems) == 0 &&
        vk_download(vk, cache[1], 0, vc, elems) == 0 &&
        vk_download(vk, cache[2], 0, ks, elems / 16) == 0 &&
        vk_download(vk, cache[3], 0, vs, elems / 16) == 0) {
        for (int qh = 0; qh < NQ; qh++) {
            const int h = qh / (NQ / nk);
            double sc[2 * BS], mx = -1e300, den = 0, out[128] = { 0 };
            for (int t = 0; t < np; t++) {
                const size_t head = kv_head_at(kvq8_ids[t / BS], pk->pos_elems, pk->kv_ofs, h,
                                               hd);
                double d = 0;
                for (int e = 0; e < hd; e++) {
                    const size_t ci = head + ((size_t)(e / 4) * BS + t % BS) * 4 + e % 4;
                    const size_t si = head / 32 + (size_t)(e / 32) * BS + t % BS;
                    d += (double)q[qh * hd + e] * kc[ci] * tn_f16_to_f32(ks[si]);
                }
                sc[t] = d * scale;
                if (sc[t] > mx) mx = sc[t];
            }
            for (int t = 0; t < np; t++) {
                const size_t head = kv_head_at(kvq8_ids[t / BS], pk->pos_elems, pk->kv_ofs, h,
                                               hd);
                const double wt = exp(sc[t] - mx);
                den += wt;
                for (int e = 0; e < hd; e++) {
                    const size_t ci = head + (size_t)(t % BS) * hd + e;
                    const size_t si = head / 32 + (size_t)(t % BS) * nb + e / 32;
                    out[e] += wt * vc[ci] * tn_f16_to_f32(vs[si]);
                }
            }
            for (int k = 0; k < 2; k++) {
                double e2 = 0, n2 = 0;
                for (int e = 0; e < hd; e++) {
                    const double r = out[e] / den;
                    e2 += (o[k][qh * hd + e] - r) * (o[k][qh * hd + e] - r);
                    n2 += r * r;
                }
                if (sqrt(e2 / n2) > worst[k]) worst[k] = sqrt(e2 / n2);
            }
        }
    }
    char what[160];
    for (int k = 0; k < 2; k++) {
        snprintf(what, sizeof(what), "%s over the 8-bit cache: the attention of its dequantized "
                 "codes (worst head rel L2 %.1e)", k ? "attn_gqa" : "attn", worst[k]);
        TEST_ASSERT(worst[k] < 1e-5, what);
    }
    printf("  8-bit KV attention, head width %d: attn %.1e, attn_gqa %.1e\n", hd, worst[0],
           worst[1]);
    free(kx); free(vx); free(kc); free(vc); free(ks); free(vs);
    VkBuf *bb[] = { bk, bv, bp, bt, bq, bo };
    for (size_t i = 0; i < sizeof(bb) / sizeof(bb[0]); i++) vk_buf_free(vk, bb[i]);
    vk_pipe_free(vk, ps); vk_pipe_free(vk, pa); vk_pipe_free(vk, pg);
}

/* Sliding windows and attention sinks (row 5-09, 2026-12-09) in attn.comp, attn_gqa.comp (with
 * and without split-K) and attn_rows.comp, over an F32 cache written in kv_store's layout (K
 * [hd / 4][KV_BS][4], V [KV_BS][hd] per block, layer and KV head; the sequence's blocks in a
 * shuffled order): a 40-row prompt run at positions 260..299 of one sequence, 4 query heads
 * on 2 KV heads of width 64, window 100 (so row 0 reads from
 * position 161, a tile boundary of neither kernel) and a sink logit per head, against an f64
 * softmax over positions (p - window, p] plus exp(sink) in its sum. Every row of attn and
 * attn_gqa, the run's three blocks through attn_rows, and each kernel's split-K through
 * attn_reduce must match within 1e-5 relative L2. */
static void test_attn_window_sinks(VkCtx *vk) {
    enum { NQ = 4, NK = 2, HD = 64, MS = 320, P0 = 260, N = 40, WIN = 100, SPLIT = 5 };
    enum { BS = DV_KV_BLOCK, NBK = MS / BS };
    typedef struct { uint64_t part, out; uint32_t rows, nq, hd, n_split; uint64_t blocks; } PRed;
    const uint32_t aspec[3] = { 128, 0, HD }, gspec[4] = { 128, NQ / NK, 0, HD };
    const uint32_t rspec[3] = { 256, 0, HD }, lspec[1] = { 128 };
    VkPipe *pa = vk_pipe_new(vk, VKS_ATTN, VKS_ATTN_LEN, sizeof(PAttn), aspec, 3);
    VkPipe *pg = vk_pipe_new(vk, VKS_ATTN_GQA, VKS_ATTN_GQA_LEN, sizeof(PAttn), gspec, 4);
    VkPipe *pr = vk_pipe_new(vk, VKS_ATTN_ROWS, VKS_ATTN_ROWS_LEN, sizeof(PAttn), rspec, 3);
    VkPipe *pd = vk_pipe_new(vk, VKS_ATTN_REDUCE, VKS_ATTN_REDUCE_LEN, sizeof(PRed), lspec, 1);
    TEST_ASSERT(pa && pg && pr && pd, "attention pipelines (window, sinks)");
    const size_t kv = (size_t)NK * MS * HD, qn = (size_t)N * NQ * HD;
    float *kc = (float *)calloc(kv, 4), *vc = (float *)calloc(kv, 4), *q = (float *)malloc(qn * 4);
    float *o = (float *)malloc(qn * 4), sinks[NQ] = { 0.5f, -1.0f, 2.0f, 0.0f };
    double *ref = (double *)malloc(qn * sizeof(double));
    int pos[N], ids[NBK], blocks[2 * 3] = { 0, 16, 16, 16, 32, 8 };
    for (int i = 0; i < N; i++) pos[i] = P0 + i;
    /* Block i of the sequence is block 7i + 3 mod NBK: neighbours apart, none in place. */
    for (int i = 0; i < NBK; i++) ids[i] = (7 * i + 3) % NBK;
    for (int h = 0; h < NK; h++)
        for (int t = 0; t < MS; t++)
            for (int e = 0; e < HD; e++) {
                const size_t b = kv_head_at(ids[t / BS], NK * HD, 0, h, HD);
                kc[b + ((size_t)(e / 4) * BS + t % BS) * 4 + e % 4] = frand();
                vc[b + (size_t)(t % BS) * HD + e] = frand();
            }
    for (size_t i = 0; i < qn; i++) q[i] = frand() * 0.5f;
    const float scale = 1.0f / sqrtf((float)HD);
    for (int r = 0; r < N; r++)
        for (int qh = 0; qh < NQ; qh++) {
            const int h = qh / (NQ / NK);
            const int p = pos[r], t0 = p + 1 > WIN ? p + 1 - WIN : 0;
            double sc[MS], mx = sinks[qh], den = 0, acc[HD] = { 0 };
            for (int t = t0; t <= p; t++) {
                const size_t b = kv_head_at(ids[t / BS], NK * HD, 0, h, HD);
                double d = 0;
                for (int e = 0; e < HD; e++)
                    d += (double)q[((size_t)r * NQ + qh) * HD + e] *
                         kc[b + ((size_t)(e / 4) * BS + t % BS) * 4 + e % 4];
                sc[t] = d * scale;
                if (sc[t] > mx) mx = sc[t];
            }
            den = exp(sinks[qh] - mx);
            for (int t = t0; t <= p; t++) {
                const size_t b = kv_head_at(ids[t / BS], NK * HD, 0, h, HD);
                const double wt = exp(sc[t] - mx);
                den += wt;
                for (int e = 0; e < HD; e++) acc[e] += wt * vc[b + (size_t)(t % BS) * HD + e];
            }
            for (int e = 0; e < HD; e++) ref[((size_t)r * NQ + qh) * HD + e] = acc[e] / den;
        }
    VkBuf *bk = vk_buf_new(vk, kv * 4, 0), *bv = vk_buf_new(vk, kv * 4, 0);
    VkBuf *bq = vk_buf_new(vk, qn * 4, 0), *bo = vk_buf_new(vk, qn * 4, 0);
    VkBuf *bp = vk_buf_new(vk, sizeof(pos), 0), *bt = kv_tables(vk, N, ids, NBK);
    VkBuf *bb = vk_buf_new(vk, sizeof(blocks), 0), *bk2 = vk_buf_new(vk, sizeof(sinks), 0);
    VkBuf *bpart = vk_buf_new(vk, (size_t)N * NQ * SPLIT * (HD + 2) * 4, 0);
    const int ok = pa && pg && pr && pd && kc && vc && q && o && ref && bk && bv && bq && bo &&
                   bp && bt && bb && bk2 && bpart;
    static const char *const name[5] = { "attn", "attn_gqa", "attn_gqa split-K", "attn_rows",
                                         "attn_rows split-K" };
    double worst[5] = { 0, 0, 0, 0, 0 };
    for (int k = 0; ok && k < 5; k++) {
        vk_upload(vk, bk, 0, kc, kv * 4);
        vk_upload(vk, bv, 0, vc, kv * 4);
        vk_upload(vk, bq, 0, q, qn * 4);
        vk_upload(vk, bp, 0, pos, sizeof(pos));
        vk_upload(vk, bb, 0, blocks, sizeof(blocks));
        vk_upload(vk, bk2, 0, sinks, sizeof(sinks));
        PAttn a = { vk_buf_addr(bq), vk_buf_addr(bk), vk_buf_addr(bv), vk_buf_addr(bp),
                    vk_buf_addr(bt), vk_buf_addr(bo), N, NQ, NK, WIN, MS, 0, NK * HD, scale, 0, 0,
                    0, 0,
                    0, 0, vk_buf_addr(bk2) };
        vk_begin(vk);
        if (k == 0) {
            vk_dispatch(vk, pa, &a, N, NQ, 1);
        } else if (k == 1) {
            vk_dispatch(vk, pg, &a, N, NK, 1);
        } else if (k == 2) {
            /* Chunks of 48 from each row's window start: 3 of the 5 hold its 100 positions. */
            a.chunk = 48; a.n_split = SPLIT; a.part = vk_buf_addr(bpart);
            vk_dispatch(vk, pg, &a, N, NK, SPLIT);
            vk_barrier(vk);
            PRed d = { vk_buf_addr(bpart), vk_buf_addr(bo), N, NQ, HD, SPLIT, 0 };
            vk_dispatch(vk, pd, &d, N, NQ, 1);
        } else if (k == 3) {
            a.map = vk_buf_addr(bb);
            vk_dispatch(vk, pr, &a, 3, NQ, 1);
        } else {
            /* Chunks of 64 from position 0, as vk_model.c's rows split: the first two lie
             * before every row's window and the sink rides on chunk 0, which reads nothing. */
            a.map = vk_buf_addr(bb); a.chunk = 64; a.n_split = SPLIT; a.part = vk_buf_addr(bpart);
            vk_dispatch(vk, pr, &a, 3, NQ, SPLIT);
            vk_barrier(vk);
            PRed d = { vk_buf_addr(bpart), vk_buf_addr(bo), N, NQ, HD, SPLIT, vk_buf_addr(bb) };
            vk_dispatch(vk, pd, &d, 3 * 16, NQ, 1);
        }
        vk_submit_wait(vk);
        vk_download(vk, bo, 0, o, qn * 4);
        for (int r = 0; r < N; r++)
            for (int qh = 0; qh < NQ; qh++) {
                double e2 = 0, n2 = 0;
                for (int e = 0; e < HD; e++) {
                    const size_t i = ((size_t)r * NQ + qh) * HD + e;
                    e2 += (o[i] - ref[i]) * (o[i] - ref[i]);
                    n2 += ref[i] * ref[i];
                }
                if (sqrt(e2 / n2) > worst[k]) worst[k] = sqrt(e2 / n2);
            }
    }
    printf("  sliding window 100 and sinks, 40 rows at 260..299: attn %.1e, attn_gqa %.1e "
           "(split %.1e), attn_rows %.1e (split %.1e)\n", worst[0], worst[1], worst[2], worst[3],
           worst[4]);
    char what[160];
    for (int k = 0; k < 5; k++) {
        snprintf(what, sizeof(what), "%s: a sliding window with sinks matches the f64 softmax "
                 "(worst rel L2 %.1e)", name[k], worst[k]);
        TEST_ASSERT(ok && worst[k] < 1e-5, what);
    }
    free(kc); free(vc); free(q); free(o); free(ref);
    VkBuf *bf[] = { bk, bv, bq, bo, bp, bt, bb, bk2, bpart };
    for (size_t i = 0; i < sizeof(bf) / sizeof(bf[0]); i++) vk_buf_free(vk, bf[i]);
    vk_pipe_free(vk, pa); vk_pipe_free(vk, pg); vk_pipe_free(vk, pr); vk_pipe_free(vk, pd);
}

/* kv_store.comp into the 8-bit KV cache (row 5-144): two steps' K and V rows (2 KV heads of
 * head width 128 at layer 1 of 2, positions 3 and 20 of a sequence whose blocks are kvq8_ids),
 * each head row's 32-element blocks of very different ranges (a block of values near 1e-4,
 * whose amax / 127 is below f16's normal range, beside blocks near 1 and 30). Read back in the
 * layout common.glsl documents, every block's codes and scale must be that block's own
 * quantization (scale amax / 127 as f16, raised to 2^-14 where it is below: Mesa ANV stores
 * f16 subnormals as 0; codes round-to-even of x / scale): the codes exactly, the dequantized
 * block within half a code of its own scale. */
static void test_kv_q8(VkCtx *vk, const int HD) {
    enum { NK = 2, MAXHD = 128, NL = 2, LAYER = 1, ROWS = 2, BS = DV_KV_BLOCK };
    const int NB = HD / 32;
    static const float range[MAXHD / 32] = { 1.0f, 1e-4f, 30.0f, 0.25f };
    const uint32_t spec[3] = { 64, 2, (uint32_t)HD };   /* LOCAL, KVT = KV_Q8, HD */
    VkPipe *pk = vk_pipe_new(vk, VKS_KV_STORE, VKS_KV_STORE_LEN, sizeof(PKv), spec, 3);
    TEST_ASSERT(pk != NULL, "kv_store pipeline (8-bit KV)");
    if (!pk) return;
    const size_t elems = (size_t)KVQ8_BLOCKS * NL * NK * BS * HD;
    float x[2][ROWS * NK * MAXHD];
    for (int kv = 0; kv < 2; kv++)
        for (int i = 0; i < ROWS * NK * HD; i++) x[kv][i] = frand() * range[(i % HD) / 32];
    const int pos[ROWS] = { 3, 20 };
    VkBuf *bk = vk_buf_new(vk, sizeof(x[0]), 0), *bv = vk_buf_new(vk, sizeof(x[1]), 0);
    VkBuf *bkc = vk_buf_new(vk, elems, 0), *bvc = vk_buf_new(vk, elems, 0);
    VkBuf *bks = vk_buf_new(vk, elems / 16, 0), *bvs = vk_buf_new(vk, elems / 16, 0);
    VkBuf *bp = vk_buf_new(vk, sizeof(pos), 0), *bt = kv_tables(vk, ROWS, kvq8_ids, 2);
    vk_upload(vk, bk, 0, x[0], sizeof(x[0]));
    vk_upload(vk, bv, 0, x[1], sizeof(x[1]));
    vk_upload(vk, bp, 0, pos, sizeof(pos));
    PKv p = { vk_buf_addr(bk), vk_buf_addr(bv), vk_buf_addr(bkc), vk_buf_addr(bvc), vk_buf_addr(bp),
              vk_buf_addr(bt), ROWS, NK, HD, 2 * BS, LAYER * NK * HD, NL * NK * HD,
              vk_buf_addr(bks), vk_buf_addr(bvs) };
    vk_begin(vk);
    vk_dispatch(vk, pk, &p, ROWS, 1, 1);
    vk_submit_wait(vk);
    signed char *codes[2] = { (signed char *)malloc(elems), (signed char *)malloc(elems) };
    uint16_t *sc[2] = { (uint16_t *)malloc(elems / 16), (uint16_t *)malloc(elems / 16) };
    vk_download(vk, bkc, 0, codes[0], elems);
    vk_download(vk, bvc, 0, codes[1], elems);
    vk_download(vk, bks, 0, sc[0], elems / 16);
    vk_download(vk, bvs, 0, sc[1], elems / 16);
    /* common.glsl: per (block, layer, KV head), K codes [hd / 4][KV_BS] groups of four and K
     * scales [hd / 32][KV_BS]; V codes [KV_BS][hd / 4] groups of four and V scales
     * [KV_BS][hd / 32]. */
    int bad_codes = 0, bad_scale = 0;
    double bad_s = 0, bad_t = 0;   /* the first scale that differs: stored, wanted */
    double worst = 0;
    for (int kv = 0; kv < 2; kv++)
        for (int r = 0; r < ROWS; r++)
            for (int h = 0; h < NK; h++)
                for (int b = 0; b < NB; b++) {
                    const size_t head = kv_head_at(kvq8_ids[pos[r] / BS], p.pos_elems, p.kv_ofs,
                                                   h, HD);
                    const int pb = pos[r] % BS;
                    const size_t si = head / 32 + (kv == 0 ? (size_t)b * BS + pb
                                                           : (size_t)pb * NB + b);
                    const float *xb = &x[kv][(r * NK + h) * HD + b * 32];
                    float am = 0;
                    for (int i = 0; i < 32; i++) am = fmaxf(am, fabsf(xb[i]));
                    /* amax / 127 rounded to f16, raised to f16's smallest normal 2^-14
                     * where it is below (kv_store.comp's quant32), so no device's f16
                     * store can flush it. */
                    const double t = am > 0 && am < 127.0 * 0x1p-14 ? 0x1p-14 : am / 127.0;
                    const float s = tn_f16_to_f32(sc[kv][si]);
                    const double ulp = ldexp(1.0, ilogb(t) - 10);
                    if (!(fabs(s - t) <= 0.5 * ulp) && !bad_scale++) { bad_s = s; bad_t = t; }
                    for (int i = 0; i < 32; i++) {
                        const int d = b * 32 + i;
                        const size_t ci =
                            head + (kv == 0 ? ((size_t)(d / 4) * BS + pb) * 4 + d % 4
                                            : (size_t)pb * HD + d);
                        /* Round to nearest, ties to even, of x / t in f64. */
                        const int want = (int)nearbyint((double)xb[i] / t);
                        bad_codes += codes[kv][ci] != want;
                        /* Half a code, plus what the f16 rounding of the scale moves a code
                         * of at most 127 by. */
                        const double e = fabs((double)codes[kv][ci] * s - xb[i]) /
                                         (0.5 * s + 127.0 * fabs((double)s - t));
                        if (e > worst) worst = e;
                    }
                }
    char what[160];
    snprintf(what, sizeof(what), "kv_store 8-bit: every block's codes are its own quantization "
             "(%d of %d differ)", bad_codes, 2 * ROWS * NK * HD);
    TEST_ASSERT(bad_codes == 0, what);
    snprintf(what, sizeof(what), "kv_store 8-bit: every block's scale is its amax / 127 as f16, "
             "at least 2^-14 (%d of %d differ; first %.4g for %.4g)", bad_scale,
             2 * ROWS * NK * NB, bad_s, bad_t);
    TEST_ASSERT(bad_scale == 0, what);
    snprintf(what, sizeof(what), "kv_store 8-bit: dequantized within half a code and the scale's "
             "rounding (worst %.3f of the bound)", worst);
    TEST_ASSERT(worst <= 1.0 + 1e-6, what);
    printf("  kv_store 8-bit: codes %d of %d differ, scales %d of %d, worst %.3f of the bound\n",
           bad_codes, 2 * ROWS * NK * HD, bad_scale, 2 * ROWS * NK * NB, worst);
    VkBuf *const cache[4] = { bkc, bvc, bks, bvs };
    kv_q8_attend(vk, &p, cache, pos[ROWS - 1]);
    for (int kv = 0; kv < 2; kv++) { free(codes[kv]); free(sc[kv]); }
    VkBuf *bufs[] = { bk, bv, bkc, bvc, bks, bvs, bp, bt };
    for (size_t i = 0; i < sizeof(bufs) / sizeof(bufs[0]); i++) vk_buf_free(vk, bufs[i]);
    vk_pipe_free(vk, pk);
}
typedef struct { uint64_t x, out, signs, bt; uint32_t n, a, p, pad; float norm; } PTrRht;
typedef struct { uint64_t codes, x, out, scales, rowmap, table; uint32_t n, d, rows, k, grows, accumulate; } PTrMv;
typedef struct { uint64_t codes, out, scales, rowmap, table; uint32_t n, k, grows, f32; } PTrDq;

/* A random d x n matrix encoded at k bits, as groups row groups: with two,
 * rows alternate between them (row maps), the second at k - 1 bits (k = 1:
 * also 1) with a table of its own (the k table negated), as LookAtMyQuant's
 * mixed-width files have. The TrEncoded owns the codes; maps and the
 * second group's parts live in tr_test_bufs. */
static int32_t *tr_maps[2];
static TrEncoded tr_enc2;
static float tr_own_table[TR_STATES];
static int tr_make(TrMatrix *m, TrEncoded *e, int n, int d, int k, int groups) {
    float *w = (float *)malloc((size_t)n * d * 4);
    for (size_t i = 0; i < (size_t)n * d; i++) w[i] = frand();
    int rc = tr_encode(e, w, n, d, k, 77, NULL);
    if (rc == TN_OK && groups == 2) rc = tr_encode(&tr_enc2, w, n, d, k > 1 ? k - 1 : 1, 77, NULL);
    free(w);
    if (rc != TN_OK) return -1;
    *m = e->m;
    if (groups == 1) return 0;
    /* Group 0: the even rows from e; group 1: the odd rows from tr_enc2. */
    const int k2 = tr_enc2.m.g[0].k;
    const int h0 = (d + 1) / 2, h1 = d / 2;
    uint32_t *c0 = (uint32_t *)malloc((size_t)h0 * tr_row_words(n, k) * 4);
    uint32_t *c1 = (uint32_t *)malloc((size_t)h1 * tr_row_words(n, k2) * 4);
    float *s0 = (float *)malloc((size_t)h0 * 4), *s1 = (float *)malloc((size_t)h1 * 4);
    tr_maps[0] = (int32_t *)malloc((size_t)h0 * 4);
    tr_maps[1] = (int32_t *)malloc((size_t)h1 * 4);
    for (int r = 0; r < d; r++) {
        const int g = r & 1, i = r / 2;
        const TrEncoded *src = g ? &tr_enc2 : e;
        const size_t rw = tr_row_words(n, src->m.g[0].k);
        memcpy((g ? c1 : c0) + (size_t)i * rw, src->codes + (size_t)r * rw, rw * 4);
        (g ? s1 : s0)[i] = src->scales[r];
        tr_maps[g][i] = r;
    }
    const float *t2 = tr_table(k2);
    for (int i = 0; i < TR_STATES; i++) tr_own_table[i] = -t2[i];
    m->n_groups = 2;
    m->g[0] = (TrGroup){ k, h0, c0, s0, tr_maps[0], tr_table(k) };
    m->g[1] = (TrGroup){ k2, h1, c1, s1, tr_maps[1], tr_own_table };
    return 0;
}

static void tr_free(TrMatrix *m, TrEncoded *e) {
    if (m->n_groups == 2) {
        for (int g = 0; g < 2; g++) {
            free((void *)m->g[g].codes);
            free((void *)m->g[g].scales);
            free(tr_maps[g]);
        }
        tr_encoded_free(&tr_enc2);
    }
    tr_encoded_free(e);
}

/* An f16's value, subnormals included (from_f16 flushes them). */
static float half_value(uint16_t h) {
    const int e = (h >> 10) & 0x1f, mant = h & 0x3ff;
    const float v = e == 0 ? ldexpf((float)mant, -24) : ldexpf((float)(mant | 0x400), e - 25);
    return h & 0x8000u ? -v : v;
}

/* A buffer of bytes from src. */
static VkBuf *tr_up(VkCtx *vk, const void *src, size_t bytes) {
    VkBuf *b = vk_buf_new(vk, bytes, 0);
    vk_upload(vk, b, 0, src, bytes);
    return b;
}

static void test_trellis_one(VkCtx *vk, VkPipe *prht, VkPipe *pmv, VkPipe *pdq, int n, int d, int k, int groups) {
    TrMatrix m;
    TrEncoded e;
    char what[128];
    if (tr_make(&m, &e, n, d, k, groups) != 0) { TEST_ASSERT(0, "encode a trellis matrix"); return; }
    enum { R = 16 };
    float *x = (float *)malloc((size_t)R * n * 4), *xr = (float *)malloc((size_t)R * n * 4);
    float *ref = (float *)malloc((size_t)R * d * 4), *o = (float *)malloc((size_t)R * d * 4);
    float *o1 = (float *)malloc((size_t)d * 4), *tmp = (float *)malloc((size_t)n * 4);
    for (int i = 0; i < R * n; i++) x[i] = frand();
    /* The rotation: the GPU's bits against tr_rht's. */
    TrRhtPlan pl;
    tr_rht_plan_init(&pl, n);
    memcpy(xr, x, (size_t)R * n * 4);
    for (int r = 0; r < R; r++) tr_rht(&pl, xr + (size_t)r * n, m.sign_bits, tmp);
    VkBuf *bx = tr_up(vk, x, (size_t)R * n * 4), *bxr = vk_buf_new(vk, (size_t)R * n * 4, 0);
    VkBuf *bs = tr_up(vk, m.sign_bits, (size_t)(n + 31) / 32 * 4);
    VkBuf *bb = pl.p > 2 ? tr_up(vk, pl.bt, (size_t)pl.p * pl.p * 4) : NULL;
    PTrRht pr = { vk_buf_addr(bx), vk_buf_addr(bxr), vk_buf_addr(bs), vk_buf_addr(bb), (uint32_t)n,
                  (uint32_t)pl.a, (uint32_t)pl.p, 0, (float)(1.0 / sqrt((double)n)) };
    vk_begin(vk);
    vk_dispatch(vk, prht, &pr, R, 1, 1);
    vk_submit_wait(vk);
    float *gr = (float *)malloc((size_t)R * n * 4);
    vk_download(vk, bxr, 0, gr, (size_t)R * n * 4);
    snprintf(what, sizeof(what), "trellis_rht n=%d (a %d, p %d): the bits of tr_rht", n, pl.a, pl.p);
    TEST_ASSERT(memcmp(gr, xr, (size_t)R * n * 4) == 0, what);
    free(gr);
    /* Upload the codes of every group, then the GEMV at 16 rows and 1 row. */
    VkBuf *bc[2], *bsc[2], *bm[2] = { NULL, NULL }, *bt[2];
    for (int g = 0; g < m.n_groups; g++) {
        bc[g] = tr_up(vk, m.g[g].codes, (size_t)m.g[g].rows * tr_row_words(n, m.g[g].k) * 4);
        bsc[g] = tr_up(vk, m.g[g].scales, (size_t)m.g[g].rows * 4);
        if (m.g[g].row_map) bm[g] = tr_up(vk, m.g[g].row_map, (size_t)m.g[g].rows * 4);
        bt[g] = tr_up(vk, m.g[g].table, TR_STATES * 4);
    }
    tr_matmul(ref, x, &m, R, NULL);
    VkBuf *bo = vk_buf_new(vk, (size_t)R * d * 4, 0);
    for (int rows = R; rows >= 1; rows -= R - 1) {
        vk_begin(vk);
        for (int g = 0; g < m.n_groups; g++) {
            PTrMv p = { vk_buf_addr(bc[g]), vk_buf_addr(bxr), vk_buf_addr(bo), vk_buf_addr(bsc[g]),
                        vk_buf_addr(bm[g]), vk_buf_addr(bt[g]), (uint32_t)n, (uint32_t)d, (uint32_t)rows,
                        (uint32_t)m.g[g].k, (uint32_t)m.g[g].rows, 0 };
            uint32_t blocks = ((uint32_t)m.g[g].rows + 15) / 16;
            vk_dispatch(vk, pmv, &p, blocks < 4 ? blocks : 4, 1, 1);   /* few workgroups: the block loop */
        }
        vk_submit_wait(vk);
        if (rows == R) {
            vk_download(vk, bo, 0, o, (size_t)R * d * 4);
            double num = 0, den = 0;
            for (int i = 0; i < R * d; i++) {
                num += (double)(o[i] - ref[i]) * (o[i] - ref[i]);
                den += (double)ref[i] * ref[i];
            }
            snprintf(what, sizeof(what), "trellis_mv n=%d d=%d k=%d groups=%d: rel L2 %.1e vs tr_matmul", n, d, k,
                     groups, sqrt(num / den));
            TEST_ASSERT(sqrt(num / den) < 1e-5, what);
        } else {
            vk_download(vk, bo, 0, o1, (size_t)d * 4);
            snprintf(what, sizeof(what), "trellis_mv n=%d d=%d groups=%d: row 0 alone has its 16-row bits", n, d,
                     groups);
            TEST_ASSERT(memcmp(o1, o, (size_t)d * 4) == 0, what);
        }
    }
    /* Dequantization: f16 of table[state] * scale, at the matrix row. */
    /* f16 (within one f16 step of tr_decode_row: GLSL leaves
     * packHalf2x16's rounding to the device), then f32 (its bits). */
    void *h = malloc((size_t)n * d * 4);
    VkBuf *bh = vk_buf_new(vk, (size_t)n * d * 4, 0);
    for (uint32_t f32 = 0; f32 < 2; f32++) {
        vk_begin(vk);
        for (int g = 0; g < m.n_groups; g++) {
            PTrDq p = { vk_buf_addr(bc[g]), vk_buf_addr(bh), vk_buf_addr(bsc[g]), vk_buf_addr(bm[g]),
                        vk_buf_addr(bt[g]), (uint32_t)n, (uint32_t)m.g[g].k, (uint32_t)m.g[g].rows, f32 };
            uint32_t items = (uint32_t)m.g[g].rows * (uint32_t)(n / 8);
            vk_dispatch(vk, pdq, &p, (items + 255) / 256 < 3 ? (items + 255) / 256 : 3, 1, 1);   /* the chunk loop */
        }
        vk_submit_wait(vk);
        vk_download(vk, bh, 0, h, (size_t)n * d * (f32 ? 4 : 2));
        int dq_ok = 1;
        for (int g = 0; g < m.n_groups; g++)
            for (int r = 0; r < m.g[g].rows; r++) {
                const int row = m.g[g].row_map ? m.g[g].row_map[r] : r;
                tr_decode_row(&m, g, r, tmp);
                for (int j = 0; j < n; j++) {
                    const size_t i = (size_t)row * n + j;
                    const float v = tmp[j];
                    if (f32) {
                        if (memcmp(&v, (const float *)h + i, 4) != 0) dq_ok = 0;
                        continue;
                    }
                    /* One f16 step: 2^-10 relative, 2^-24 near zero. */
                    const float gv = half_value(((const uint16_t *)h)[i]);
                    if (fabsf(gv - v) > fmaxf(fabsf(v) * (1.0f / 1024.0f), 1.0f / 16777216.0f)) dq_ok = 0;
                }
            }
        snprintf(what, sizeof(what), "trellis_dq n=%d d=%d k=%d groups=%d: %s of tr_decode_row", n, d, k, groups,
                 f32 ? "the bits" : "f16");
        TEST_ASSERT(dq_ok, what);
    }
    vk_buf_free(vk, bh); vk_buf_free(vk, bo); vk_buf_free(vk, bx); vk_buf_free(vk, bxr); vk_buf_free(vk, bs);
    vk_buf_free(vk, bb);
    for (int g = 0; g < m.n_groups; g++) {
        vk_buf_free(vk, bc[g]); vk_buf_free(vk, bsc[g]); vk_buf_free(vk, bm[g]); vk_buf_free(vk, bt[g]);
    }
    free(h); free(x); free(xr); free(ref); free(o); free(o1); free(tmp);
    tr_rht_plan_free(&pl);
    tr_free(&m, &e);
}

static void test_trellis(VkCtx *vk) {
    const uint32_t rht_spec[2] = { 256, 1152 }, rht_glob[2] = { 256, 1 };
    /* As vk_model.c (table in shared memory, two rows a thread), then the
     * table from global memory with one row a thread. */
    const uint32_t mv_spec[4] = { 256, 16, 4096, 2 }, mv_glob[4] = { 256, 16, 1, 1 };
    const uint32_t dq_spec[2] = { 256, 4096 }, dq_glob[2] = { 256, 1 };
    VkPipe *prht = vk_pipe_new(vk, VKS_TRELLIS_RHT, VKS_TRELLIS_RHT_LEN, sizeof(PTrRht), rht_spec, 2);
    VkPipe *prg = vk_pipe_new(vk, VKS_TRELLIS_RHT, VKS_TRELLIS_RHT_LEN, sizeof(PTrRht), rht_glob, 2);
    VkPipe *pmv = vk_pipe_new(vk, VKS_TRELLIS_MV, VKS_TRELLIS_MV_LEN, sizeof(PTrMv), mv_spec, 4);
    VkPipe *pmg = vk_pipe_new(vk, VKS_TRELLIS_MV, VKS_TRELLIS_MV_LEN, sizeof(PTrMv), mv_glob, 4);
    VkPipe *pdq = vk_pipe_new(vk, VKS_TRELLIS_DQ, VKS_TRELLIS_DQ_LEN, sizeof(PTrDq), dq_spec, 2);
    VkPipe *pdg = vk_pipe_new(vk, VKS_TRELLIS_DQ, VKS_TRELLIS_DQ_LEN, sizeof(PTrDq), dq_glob, 2);
    TEST_ASSERT(prht && prg && pmv && pmg && pdq && pdg, "trellis pipelines");
    if (!prht || !prg || !pmv || !pmg || !pdq || !pdg) return;
    /* 576 = 8 x 72 (Paley 71), 1152 = 16 x 72, 256 Sylvester; d not a
     * multiple of the 16-row blocks. The table and the row in shared
     * memory, then both from global memory (spec constants 1). */
    static const int shapes[][4] = { { 576, 70, 3, 1 }, { 256, 37, 1, 1 }, { 1152, 45, 4, 2 }, { 576, 33, 2, 2 } };
    for (size_t i = 0; i < sizeof(shapes) / sizeof(shapes[0]); i++) {
        test_trellis_one(vk, prht, pmv, pdq, shapes[i][0], shapes[i][1], shapes[i][2], shapes[i][3]);
        test_trellis_one(vk, prg, pmg, pdg, shapes[i][0], shapes[i][1], shapes[i][2], shapes[i][3]);
    }
    vk_pipe_free(vk, prht); vk_pipe_free(vk, prg); vk_pipe_free(vk, pmv); vk_pipe_free(vk, pmg);
    vk_pipe_free(vk, pdq);
    vk_pipe_free(vk, pdg);
}
#endif

#if defined(DAVROS_HAS_VULKAN)
/* The large matmul_cm tile back to back for 30 s. NVIDIA's driver 620.70.10 loses the device
 * (Xid 109) on the 128 x 128 tile with k slices of 64, 4.4 to 16.6 s after the kernel's first
 * use: by time, not by count, so a case that runs the tile once cannot show it. F16 weights
 * [32][2048] on 256 rows, two dispatches a submit. Returns -1 when a submit failed: the
 * device is then lost, and the caller must not use it again. */
static int test_cm_big_soak(VkCtx *vk, VkPipe *pc, const uint32_t big[6]) {
    enum { N = 2048, D = 32, ROWS = 256, SECONDS = 30 };
    const uint32_t bm = big[1] * big[3] * 16, bn = big[2] * big[4] * 16;
    const size_t wb = wbytes(1, N, D), xb = (size_t)ROWS * N * 4, ob = (size_t)ROWS * D * 4;
    void *w = make_w(1, N, D);
    float *x = (float *)malloc(xb);
    for (size_t i = 0; i < xb / 4; i++) x[i] = frand();
    VkBuf *bw = vk_buf_new(vk, wb, 0), *bx = vk_buf_new(vk, xb, 0);
    VkBuf *bo[2] = { vk_buf_new(vk, ob, 0), vk_buf_new(vk, ob, 0) };
    vk_upload(vk, bw, 0, w, wb);
    vk_upload(vk, bx, 0, x, xb);
    free(w); free(x);
    const double t0 = vk_now_ns();
    long submits = 0;
    int lost = 0;
    while (!lost && vk_now_ns() - t0 < SECONDS * 1e9) {
        vk_begin(vk);
        for (int i = 0; i < 2; i++) {
            PMatmul p = { vk_buf_addr(bw), vk_buf_addr(bx), vk_buf_addr(bo[i]),
                          N, D, ROWS, 1, 0, 0 };
            vk_dispatch(vk, pc, &p, (D + bn - 1) / bn, (ROWS + bm - 1) / bm, 1);
        }
        lost = vk_submit_wait(vk) != 0;
        submits++;
    }
    char what[160];
    snprintf(what, sizeof(what),
             "matmul_cm, the large tile back to back for %d s: submit %ld %s %.1f s in",
             SECONDS, submits, lost ? "FAILED (device lost)" : "was the last,",
             (vk_now_ns() - t0) / 1e9);
    TEST_ASSERT(!lost, what);
    if (lost) return -1;
    printf("  %s\n", what);
    vk_buf_free(vk, bw); vk_buf_free(vk, bx); vk_buf_free(vk, bo[0]); vk_buf_free(vk, bo[1]);
    return 0;
}
#endif

#if defined(DAVROS_HAS_VULKAN) && defined(__linux__)
#include <sys/stat.h>
#include <unistd.h>

/* Writes text to path (one line). */
static void put(const char *path, const char *text) {
    FILE *f = fopen(path, "w");
    if (f) { fputs(text, f); fclose(f); }
}

/* vk_runtime_pm_risk against a planted sysfs tree: a nouveau device with
 * power/control "auto" is the risk (2026-11-25: arnold's GTX 1050 Ti was
 * runtime-suspended under long steps), "on", another driver or an absent
 * device is not. */
static void test_runtime_pm_risk(void) {
    char root[512], d[600], p[700], why[512];
    snprintf(root, sizeof(root), "%s", tn_test_tmp("davros_rpm_XXXXXX"));
    if (!mkdtemp(root)) { TEST_ASSERT(0, "temp dir"); return; }
    snprintf(d, sizeof(d), "%s/bus", root); mkdir(d, 0700);
    snprintf(d, sizeof(d), "%s/bus/pci", root); mkdir(d, 0700);
    snprintf(d, sizeof(d), "%s/bus/pci/devices", root); mkdir(d, 0700);
    snprintf(d, sizeof(d), "%s/bus/pci/devices/0000:01:00.0", root); mkdir(d, 0700);
    snprintf(p, sizeof(p), "%s/power", d); mkdir(p, 0700);
    snprintf(p, sizeof(p), "%s/power/control", d); put(p, "auto\n");
    snprintf(p, sizeof(p), "%s/driver", d);
    TEST_ASSERT(symlink("../../../../bus/pci/drivers/nouveau", p) == 0, "plant the driver link");
    TEST_ASSERT(vk_runtime_pm_risk(root, 0, 1, 0, 0, why, sizeof(why)) == 1 && strstr(why, "power/control") &&
                strstr(why, "nouveau.runpm=0"), "nouveau with runtime PM on: warned, with the fix");
    TEST_ASSERT(vk_runtime_pm_risk(root, 0, 2, 0, 0, why, sizeof(why)) == 0, "no such device: no warning");
    snprintf(p, sizeof(p), "%s/power/control", d); put(p, "on\n");
    TEST_ASSERT(vk_runtime_pm_risk(root, 0, 1, 0, 0, why, sizeof(why)) == 0 && why[0] == '\0',
                "nouveau with power/control on: no warning");
    put(p, "auto\n");
    snprintf(p, sizeof(p), "%s/driver", d); unlink(p);
    TEST_ASSERT(symlink("../../../../bus/pci/drivers/i915", p) == 0, "plant another driver");
    TEST_ASSERT(vk_runtime_pm_risk(root, 0, 1, 0, 0, why, sizeof(why)) == 0, "another driver: no warning");
    unlink(p);
    snprintf(p, sizeof(p), "%s/power/control", d); unlink(p);
    snprintf(p, sizeof(p), "%s/power", d); rmdir(p);
    rmdir(d);
    snprintf(d, sizeof(d), "%s/bus/pci/devices", root); rmdir(d);
    snprintf(d, sizeof(d), "%s/bus/pci", root); rmdir(d);
    snprintf(d, sizeof(d), "%s/bus", root); rmdir(d);
    rmdir(root);
}
#endif

int main(void) {
#if !defined(DAVROS_HAS_VULKAN)
    printf("  (built without Vulkan: make VULKAN=1) skipped\n");
    TEST_SUMMARY();
#else
#if defined(__linux__)
    test_runtime_pm_risk();
#endif
    char err[256] = "";
    const char *dv = getenv("DAVROS_VK_DEVICE");
    setenv("DAVROS_VK_IDOT", "1", 0);   /* the integer-dot kernels wherever the device has them */
    VkCtx *vk = vk_open(dv ? atoi(dv) : -1, err, sizeof(err));
    if (!vk) { printf("  (no Vulkan device: %s) skipped\n", err); TEST_SUMMARY(); }
    printf("  device: %s (subgroup %u, cooperative matrices %s%s, integer dots %s)\n",
           vk_device_name(vk), vk_subgroup_size(vk), vk_has_coopmat(vk) ? "yes" : "no",
           vk_has_coopmat_s8(vk) ? " with int8" : "", vk_has_idot(vk) ? "yes" : "no");
    uint32_t rpw = 8;   /* as vk_model.c */
    const uint32_t mv[2] = { 256, rpw };
    VkPipe *pv = vk_pipe_new(vk, VKS_MATVEC, VKS_MATVEC_LEN, sizeof(PMatmul), mv, 2);
    VkPipe *pm = vk_pipe_new(vk, VKS_MATMUL, VKS_MATMUL_LEN, sizeof(PMatmul), NULL, 0);
    const uint32_t big[6] = VK_CM_BIG;
    const uint32_t small[6] = { 128, 1, 4, 1, 1, 32 };   /* as in vk_model.c */
    VkPipe *pc = vk_has_coopmat(vk) ? vk_pipe_new(vk, VKS_MATMUL_CM, VKS_MATMUL_CM_LEN, sizeof(PMatmul), big, 6) : NULL;
    VkPipe *ps = vk_has_coopmat(vk) ? vk_pipe_new(vk, VKS_MATMUL_CM, VKS_MATMUL_CM_LEN, sizeof(PMatmul), small, 6) : NULL;
    TEST_ASSERT(pv && pm && ((pc && ps) || !vk_has_coopmat(vk)), "pipelines");
    static const char *wn[5] = { "f32", "f16", "q8_0", "q4_k", "q6_k" };
    /* n multiple of 32; d and rows leave partial tiles (64/128-wide, 16-row matvec groups). */
    static const int shapes[][3] = { { 96, 70, 1 }, { 64, 200, 5 }, { 160, 33, 16 }, { 128, 130, 17 }, { 96, 257, 70 }, { 64, 130, 200 } };
    /* K-quants: n % 256 == 0, and two or three super-blocks per row. */
    static const int kshapes[][3] = { { 256, 70, 1 }, { 512, 33, 5 }, { 256, 130, 17 }, { 768, 257, 70 }, { 512, 130, 200 } };
    for (int wt = 0; wt < 5; wt++)
        for (size_t s = 0; s < (wt < 3 ? sizeof(shapes) / sizeof(shapes[0]) : sizeof(kshapes) / sizeof(kshapes[0])); s++) {
            const int *sh = wt < 3 ? shapes[s] : kshapes[s];
            int n = sh[0], d = sh[1], rows = sh[2];
            for (int acc = 0; acc < 2; acc++) {
                char what[96];
                if (rows <= 16) {
                    double e = run(vk, pv, 0, wt, n, d, rows, acc, rpw);
                    snprintf(what, sizeof(what), "matvec %s n=%d d=%d rows=%d%s: rel L2 %.1e", wn[wt], n, d, rows, acc ? " acc" : "", e);
                    TEST_ASSERT(e < 1e-5, what);
                }
                double e = run(vk, pm, 1, wt, n, d, rows, acc, rpw);
                snprintf(what, sizeof(what), "matmul %s n=%d d=%d rows=%d%s: rel L2 %.1e", wn[wt], n, d, rows, acc ? " acc" : "", e);
                TEST_ASSERT(e < 1e-5, what);
                if (pc) {
                    e = run(vk, pc, 2, wt, n, d, rows, acc, rpw);
                    snprintf(what, sizeof(what), "matmul_cm %s n=%d d=%d rows=%d%s: rel L2 %.1e", wn[wt], n, d, rows, acc ? " acc" : "", e);
                    TEST_ASSERT(e < 1e-5, what);
                    e = run(vk, ps, 3, wt, n, d, rows, acc, rpw);
                    snprintf(what, sizeof(what), "matmul_cm small %s n=%d d=%d rows=%d%s: rel L2 %.1e", wn[wt], n, d, rows, acc ? " acc" : "", e);
                    TEST_ASSERT(e < 1e-5, what);
                }
            }
        }
    /* matmul_cm's f16 inputs saturate (2026-12-22, row 5-13): an activation of 1e5 would be
     * inf in f16 and every output of its row NaN; saturated at 65504, as the CUDA module's
     * half_sat, the row matches the reference that clamps it. */
    run_big_x = 1.0e5f;
    for (int k = 0; pc && k < 2; k++) {
        double e = run(vk, k ? ps : pc, 2 + k, 0, 96, 70, 5, 0, rpw);
        char what[96];
        snprintf(what, sizeof(what),
                 "matmul_cm%s: an input past f16's range saturates (rel L2 %.1e)",
                 k ? " small" : "", e);
        TEST_ASSERT(e < 1e-5, what);
    }
    run_big_x = 0.0f;
    test_matmul_y0(vk, pm);
    test_spec_consts(vk);
    test_buf_limit(vk);
    uint32_t sg_lo, sg_hi;
    vk_subgroup_range(vk, &sg_lo, &sg_hi);
    if (vk_has_idot(vk) && sg_lo > 0) {
        const uint32_t loc[1] = { 256 };
        VkPipe *pq = vk_pipe_new(vk, VKS_QUANT_Q8, VKS_QUANT_Q8_LEN, sizeof(PQuant), loc, 1);
        TEST_ASSERT(pq != NULL, "quant_q8 pipeline");
        /* Every subgroup size the device can require (vk_model.c picks
         * one), each with vk_model.c's pipelines: pass widths 1 << i,
         * MVQ_WR, MVQ_LOCAL, MVQ_KC. */
        for (uint32_t sg = sg_lo; pq && sg <= sg_hi && sg <= 128; sg *= 2) {
            test_matvec_q8(vk, pq, sg);
            test_matvec_kq(vk, pq, sg, 0);
            test_matvec_kq(vk, pq, sg, 1);
        }
        if (pq) test_matmul_q8(vk, pq);
        if (pq) test_rms_q8(vk, pq);
        if (pq && vk_has_coopmat_s8(vk)) test_matmul_q8_cm(vk, pq);
        else printf("  (no int8 cooperative matrices on this device) matmul_q8_cm skipped\n");
        test_acc_layout(vk);
        vk_pipe_free(vk, pq);
    } else {
        printf("  (no integer dot products or subgroup size control on this device) matvec_q8 skipped\n");
    }
    test_trellis(vk);
    test_head_copy(vk, pv, rpw);
    test_rope(vk);
    test_rope_partial(vk);
    test_kv_q8(vk, 128);
    test_kv_q8(vk, 64);
    test_attn_window_sinks(vk);
    VkPipe *const tp4[4] = { pv, pm, pc, ps };
    test_tern(vk, tp4);
    test_moe_mv(vk);
    test_moe_sort_tiles(vk);
    test_gpt_oss_moe(vk);
    test_moe_route(vk);
    test_moe_route_v3(vk);
    /* Last, because a device this case loses cannot be used again, not even to free. */
    if (!pc)
        printf("  (no cooperative matrices on this device) matmul_cm large-tile soak skipped\n");
    else if (test_cm_big_soak(vk, pc, big) != 0)
        TEST_SUMMARY();
    vk_pipe_free(vk, pv); vk_pipe_free(vk, pm); vk_pipe_free(vk, pc); vk_pipe_free(vk, ps);
    free(kq_deq);
    vk_close(vk);
    TEST_SUMMARY();
#endif
}
