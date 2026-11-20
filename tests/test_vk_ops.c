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
 * pipelines vk_model.c makes (1, 2, 4, 8 and 16 input rows per pass), and
 * batch invariance: a row's output is the same bits whichever of them ran
 * it, alone or with 15 other rows (2026-11-15).
 */
#include "test_harness.h"
#include "core/gguf_quant.h"
#include "gpu/vk.h"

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
static float *kq_deq;   /* make_w's K-quant matrix, dequantized, [d][n] */

/* Weight j, element k as the kernels see it. */
static float wval(int wt, const void *w, int n, int d, int j, int k) {
    if (wt >= WT_Q4K) return kq_deq[(size_t)j * n + k];
    if (wt == 0) return ((const float *)w)[(size_t)j * n + k];
    if (wt == 1) return from_f16(((const uint16_t *)w)[(size_t)j * n + k]);
    const int8_t *q = (const int8_t *)w;
    const uint16_t *sc = (const uint16_t *)((const char *)w + (size_t)n * d);
    return from_f16(sc[(size_t)j * (n / 32) + k / 32]) * (float)q[(size_t)j * n + k];
}

static size_t wbytes(int wt, int n, int d) {
    size_t e = (size_t)n * d;
    if (wt == WT_Q4K) return e / 256 * 144;
    if (wt == WT_Q6K) return e / 256 * 210;
    return wt == 0 ? e * 4 : wt == 1 ? e * 2 : e + (size_t)d * (n / 32) * 2;
}

/* A random Q4_K or Q6_K matrix: random quants and scales, block scales
 * small enough that the products stay well inside f16 (matmul_cm). */
static void *make_kq(int wt, int n, int d) {
    size_t nb = (size_t)n * d / 256, bb = wt == WT_Q4K ? 144 : 210;
    unsigned char *w = (unsigned char *)malloc(nb * bb);
    for (size_t i = 0; i < nb * bb; i++) { rng = rng * 1664525u + 1013904223u; w[i] = (unsigned char)(rng >> 24); }
    for (size_t b = 0; b < nb; b++) {
        unsigned char *k = w + b * bb;
        uint16_t s0 = to_f16(0.002f + 0.002f * (frand() + 1.0f)), s1 = to_f16(0.004f * (frand() + 1.0f));
        if (wt == WT_Q4K) { memcpy(k, &s0, 2); memcpy(k + 2, &s1, 2); }
        else memcpy(k + 208, &s0, 2);
    }
    free(kq_deq);
    kq_deq = (float *)malloc((size_t)n * d * sizeof(float));
    if (wt == WT_Q4K) gguf_dequant_q4_k(kq_deq, w, (size_t)n * d);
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

static void *make_w(int wt, int n, int d) {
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
static double run(VkCtx *vk, VkPipe *pipe, int kind, int wt, int n, int d, int rows, int acc, uint32_t rpw) {
    void *w = make_w(wt, n, d);
    float *x = (float *)malloc((size_t)rows * n * 4), *o = (float *)malloc((size_t)rows * d * 4);
    float *o0 = (float *)malloc((size_t)rows * d * 4);
    for (int i = 0; i < rows * n; i++) x[i] = frand();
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
                if (kind >= 2) { a = r16(a); b = r16(b); }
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

/* quant_q8 then matvec_q8 on Q8_0 weights; the reference quantizes x per
 * 32-block as tn_quantize_q8_0_act does. Returns relative L2 error. The
 * data comes from seed: the first rows of x, and w, are the same for any
 * row count. keep (rows x d floats, may be NULL) gets the output. */
static double run_q8(VkCtx *vk, VkPipe *pq, VkPipe *pv, uint32_t per_wg, int n, int d, int rows, int acc,
                     uint32_t seed, float *keep) {
    rng = seed;
    void *w = make_w(2, n, d);
    float *x = (float *)malloc((size_t)rows * n * 4), *o = (float *)malloc((size_t)rows * d * 4);
    float *o0 = (float *)malloc((size_t)rows * d * 4), *xr = (float *)malloc((size_t)rows * n * 4);
    for (int i = 0; i < rows * n; i++) x[i] = frand() * (i % 7 == 0 ? 4.0f : 1.0f);
    for (int i = 0; i < rows * d; i++) o0[i] = frand();
    for (int b = 0; b < rows * n / 32; b++) {        /* x as the kernel sees it after quantization */
        float amax = 0;
        for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(x[b * 32 + i]));
        float id = amax > 0 ? 127.0f / amax : 0.0f, sc = amax / 127.0f;
        for (int i = 0; i < 32; i++) xr[b * 32 + i] = sc * nearbyintf(x[b * 32 + i] * id);
    }
    size_t xq_bytes = (size_t)rows * n + (size_t)rows * (n / 32) * 4;
    VkBuf *bw = vk_buf_new(vk, wbytes(2, n, d), 0), *bx = vk_buf_new(vk, (size_t)rows * n * 4, 0);
    VkBuf *bq = vk_buf_new(vk, xq_bytes, 0), *bo = vk_buf_new(vk, (size_t)rows * d * 4, 0);
    vk_upload(vk, bw, 0, w, wbytes(2, n, d));
    vk_upload(vk, bx, 0, x, (size_t)rows * n * 4);
    vk_upload(vk, bo, 0, o0, (size_t)rows * d * 4);
    PQuant pqc = { vk_buf_addr(bx), vk_buf_addr(bq), (uint32_t)n, (uint32_t)rows };
    PMatmul p = { vk_buf_addr(bw), vk_buf_addr(bq), vk_buf_addr(bo), (uint32_t)n, (uint32_t)d,
                  (uint32_t)rows, 2, (uint32_t)acc, 0 };
    vk_begin(vk);
    vk_dispatch(vk, pq, &pqc, ((uint32_t)(rows * n / 32) + 255) / 256, 1, 1);
    vk_barrier(vk);
    vk_dispatch(vk, pv, &p, ((uint32_t)d + per_wg - 1) / per_wg, 1, 1);
    vk_submit_wait(vk);
    vk_download(vk, bo, 0, o, (size_t)rows * d * 4);
    if (keep) memcpy(keep, o, (size_t)rows * d * 4);
    double num = 0, den = 0;
    for (int r = 0; r < rows; r++)
        for (int j = 0; j < d; j++) {
            double s = acc ? o0[(size_t)r * d + j] : 0;
            for (int k = 0; k < n; k++) s += (double)xr[(size_t)r * n + k] * wval(2, w, n, d, j, k);
            double e = o[(size_t)r * d + j] - s;
            num += e * e; den += s * s;
        }
    vk_buf_free(vk, bw); vk_buf_free(vk, bx); vk_buf_free(vk, bq); vk_buf_free(vk, bo);
    free(w); free(x); free(o); free(o0); free(xr);
    return sqrt(num / (den > 0 ? den : 1));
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
    static const int runs[][2] = { { 0, 1 }, { 1, 2 }, { 2, 3 }, { 2, 4 }, { 3, 5 }, { 3, 8 }, { 3, 16 },
                                   { 4, 11 }, { 4, 16 } };   /* { pipeline, rows } */
    for (size_t s = 0; ok && s < sizeof(q8s) / sizeof(q8s[0]); s++)
        for (size_t k = 0; k < sizeof(runs) / sizeof(runs[0]); k++) {
            int i = runs[k][0], rows = runs[k][1], acc = (int)(k & 1);
            double e = run_q8(vk, pq, pv8[i], per_wg[i], q8s[s][0], q8s[s][1], rows, acc, 777u + (uint32_t)s, NULL);
            snprintf(what, sizeof(what), "matvec_q8 (sg %u, %d-row passes) n=%d d=%d rows=%d%s: rel L2 %.1e", sg,
                     1 << i, q8s[s][0], q8s[s][1], rows, acc ? " acc" : "", e);
            TEST_ASSERT(e < 1e-4, what);
        }
    /* Batch invariance: the first rows of a 16-row pass, bit for bit, from
     * each narrower pass (same seed: same weights and rows). */
    if (ok) {
        int n = 2048, d = 130;
        float *o16 = (float *)malloc((size_t)16 * d * 4), *oi = (float *)malloc((size_t)16 * d * 4);
        run_q8(vk, pq, pv8[4], per_wg[4], n, d, 16, 0, 4242u, o16);
        for (int i = 0; i < 4; i++) {
            int rows = 1 << i;
            run_q8(vk, pq, pv8[i], per_wg[i], n, d, rows, 0, 4242u, oi);
            snprintf(what, sizeof(what), "matvec_q8 (sg %u): %d-row pass gives the 16-row pass's bits", sg, rows);
            TEST_ASSERT(memcmp(oi, o16, (size_t)rows * d * 4) == 0, what);
        }
        free(o16); free(oi);
    }
    for (int i = 0; i < 5; i++) vk_pipe_free(vk, pv8[i]);
}
#endif

int main(void) {
#if !defined(DAVROS_HAS_VULKAN)
    printf("  (built without Vulkan: make VULKAN=1) skipped\n");
    TEST_SUMMARY();
#else
    char err[256] = "";
    const char *dv = getenv("DAVROS_VK_DEVICE");
    setenv("DAVROS_VK_IDOT", "1", 0);   /* the integer-dot kernels wherever the device has them */
    VkCtx *vk = vk_open(dv ? atoi(dv) : -1, err, sizeof(err));
    if (!vk) { printf("  (no Vulkan device: %s) skipped\n", err); TEST_SUMMARY(); }
    printf("  device: %s (subgroup %u, cooperative matrices %s, integer dots %s)\n", vk_device_name(vk),
           vk_subgroup_size(vk), vk_has_coopmat(vk) ? "yes" : "no", vk_has_idot(vk) ? "yes" : "no");
    uint32_t rpw = 8;   /* as vk_model.c */
    const uint32_t mv[2] = { 256, rpw };
    VkPipe *pv = vk_pipe_new(vk, VKS_MATVEC, VKS_MATVEC_LEN, sizeof(PMatmul), mv, 2);
    VkPipe *pm = vk_pipe_new(vk, VKS_MATMUL, VKS_MATMUL_LEN, sizeof(PMatmul), NULL, 0);
    const uint32_t big[6] = { 256, 4, 2, 2, 4, 32 }, small[6] = { 128, 1, 4, 1, 1, 32 };   /* as in vk_model.c */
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
    uint32_t sg_lo, sg_hi;
    vk_subgroup_range(vk, &sg_lo, &sg_hi);
    if (vk_has_idot(vk) && sg_lo > 0) {
        const uint32_t loc[1] = { 256 };
        VkPipe *pq = vk_pipe_new(vk, VKS_QUANT_Q8, VKS_QUANT_Q8_LEN, sizeof(PQuant), loc, 1);
        TEST_ASSERT(pq != NULL, "quant_q8 pipeline");
        /* Every subgroup size the device can require (vk_model.c picks
         * one), each with vk_model.c's pipelines: pass widths 1 << i,
         * MVQ_WR, MVQ_LOCAL, MVQ_KC. */
        for (uint32_t sg = sg_lo; pq && sg <= sg_hi && sg <= 128; sg *= 2)
            test_matvec_q8(vk, pq, sg);
        vk_pipe_free(vk, pq);
    } else {
        printf("  (no integer dot products or subgroup size control on this device) matvec_q8 skipped\n");
    }
    vk_pipe_free(vk, pv); vk_pipe_free(vk, pm); vk_pipe_free(vk, pc); vk_pipe_free(vk, ps);
    free(kq_deq);
    vk_close(vk);
    TEST_SUMMARY();
#endif
}
