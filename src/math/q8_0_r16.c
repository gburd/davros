/*
 * q8_0_r16.c: see include/math/q8_0_r16.h and backend/q8_0_r16.h.
 *
 * Three kernels read the R16 form, each block-exact:
 *   r16_run      one token, up to 4 groups of 16 rows (decode);
 *   r16_tile4    16 rows x 4 tokens (batched decode, prompts without AMX);
 *   r16_amx      16 rows x 16 tokens on the AMX tile unit (TDPBSUD: the
 *                tokens' signed bytes in place as the A tile, the group's
 *                512-byte block as the B tile, which is its layout).
 * Every kernel adds each block's int32 dot (from -128 * sum(a), the
 * weights being w + 128) and then applies acc = fma(dw * da, isum, acc)
 * per block, in block order, so all of them, and tn_dot_q8_0_q8_0 on the
 * GGUF rows, give the same bits.
 *
 * The kernel functions carry their ISA in a target attribute, so this file
 * builds at any baseline (the dist build's x86-64-v2 too); nothing here
 * runs an AVX-512 or AMX instruction unless tn_q8_0_r16_ok() (and, for the
 * tiles, tn_q8_0_amx_ok()) said so.
 */
#if defined(__linux__) && !defined(_GNU_SOURCE)
#  define _GNU_SOURCE
#endif
#include "math/q8_0_r16.h"
#include "backend/q8_0_r16.h"
#include "core/isa_check.h"
#include "math/matmul_q8_0.h"
#include "math/q8_0_act.h"
#include "math/q8_0_amx.h"
#include "memory/aligned_alloc.h"
#include "math/act_rows.h"
#include "memory/thread_buf.h"

#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) && !defined(_WIN32) && \
    ((defined(__clang__) && __clang_major__ >= (defined(__apple_build_version__) ? 13 : 12)) || \
     (!defined(__clang__) && defined(__GNUC__) && __GNUC__ >= 11))
#  define R16_ON 1
#  define R16_TARGET __attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma,f16c")))
#  include <immintrin.h>
#  if defined(__linux__)
#    define R16_AMX 1
#    define R16_AMX_TARGET \
         __attribute__((target("amx-tile,amx-int8,avx512f,avx512bw,avx512vl,avx2,fma,f16c")))
#  else
#    define R16_AMX 0
#  endif
#else
#  define R16_ON 0
#  define R16_AMX 0
#endif

#define R16_BLK   512     /* one block of a group: 8 lines of 64 bytes */
#define R16_RUN   4       /* groups a decode run shares one activation load over */
#define R16_TOK   4       /* tokens of r16_tile4 */
#define R16_AMX_T 16      /* tokens of an AMX tile */
/* Tokens from which a GEMM runs on AMX. Below 16 the 4-token vpdpbusd tile
 * is faster (8 cores of a Xeon 8488C, 2048 x 2048: 1.2 against 0.7 TOP/s
 * at 4 tokens, 1.7 against 1.6 at 12; AMX 1.9 against 1.8 at 16 and 2.6
 * against 1.9 at 128, 2026-12-01). */
#define R16_AMX_MIN_TOKENS 16

int tn_q8_0_r16_ok(void) {
#if R16_ON
    /* Cached: CPUID traps to the hypervisor on a VM, and every dispatch
     * asks. */
    static atomic_int s = -1;
    int v = atomic_load(&s);
    if (v < 0) {
        const uint32_t need = TN_ISA_AVX2 | TN_ISA_FMA | TN_ISA_F16C | TN_ISA_AVX512F |
                              TN_ISA_AVX512BW | TN_ISA_AVX512VL | TN_ISA_AVX512VNNI;
        v = (tn_isa_cpu() & need) == need;
        atomic_store(&s, v);
    }
    return v;
#else
    return 0;
#endif
}

int tn_q8_0_r16_wanted(void) {
    const char *env = getenv("DAVROS_Q8_R16");
    return tn_q8_0_r16_ok() && !(env && env[0] == '0');
}

/* One matrix of a GEMV or GEMM: its groups and where its rows go. */
typedef struct {
    const uint8_t *w;
    float *out;
    int groups;          /* d / 16 */
} R16Mat;

/* The work a dispatch shares: the quantized activations ([n_tok][nb]) with
 * each block's -128 * sum(qs) beside them ([n_tok][nb]), and the matrices
 * whose groups form one index space. */
typedef struct {
    const R16Mat *mats;
    int m;
    int first[5];        /* group index where matrix i starts; first[m] is the total */
    int nb;
    size_t gb;           /* bytes of one group */
    const TnQ8_0ActBlock *acts;
    const int32_t *nc;
    int n_tok, d;        /* GEMM: tokens and the matrix's rows (out is [n_tok][d]) */
} R16Args;

/* The activation's -128 * sum(qs) of each block: where a dot of the
 * unsigned weights starts so it ends at the signed sum. */
static void block_offsets(int32_t *nc, const TnQ8_0ActBlock *a, int nb) {
    for (int b = 0; b < nb; b++) {
        int32_t s = 0;
        for (int j = 0; j < TN_Q8_0_BLOCK; j++) s += a[b].qs[j];
        nc[b] = -128 * s;
    }
}

#if R16_ON

/* g groups of 16 rows from grp (g <= R16_RUN, gb bytes apart) for one
 * token: out[16 * c + r] for group c, row r. */
R16_TARGET static void r16_run(const uint8_t *grp, size_t gb, int nb, int g,
                               const TnQ8_0ActBlock *a, const int32_t *nc, float *out) {
    __m512 acc[R16_RUN];
    for (int c = 0; c < g; c++) acc[c] = _mm512_setzero_ps();
    for (int b = 0; b < nb; b++) {
        int32_t aq[8];
        memcpy(aq, a[b].qs, sizeof(aq));
        __m512i va[8];
        for (int k = 0; k < 8; k++) va[k] = _mm512_set1_epi32(aq[k]);
        const __m512i vnc = _mm512_set1_epi32(nc[b]);
        const __m512 da = _mm512_set1_ps(a[b].d);
        for (int c = 0; c < g; c++) {
            const uint8_t *q = grp + (size_t)c * gb + (size_t)b * R16_BLK;
            /* Two chains of four: the int32 sum is exact in any order. */
            __m512i s0 = vnc, s1 = _mm512_setzero_si512();
            for (int k = 0; k < 8; k += 2) {
                s0 = _mm512_dpbusd_epi32(s0, _mm512_loadu_si512(q + k * 64), va[k]);
                s1 = _mm512_dpbusd_epi32(s1, _mm512_loadu_si512(q + (k + 1) * 64), va[k + 1]);
            }
            const __m512 dw = _mm512_cvtph_ps(_mm256_loadu_si256(
                (const __m256i *)(grp + (size_t)c * gb + (size_t)nb * R16_BLK + (size_t)b * 32)));
            acc[c] = _mm512_fmadd_ps(_mm512_mul_ps(dw, da),
                                     _mm512_cvtepi32_ps(_mm512_add_epi32(s0, s1)), acc[c]);
        }
    }
    for (int c = 0; c < g; c++) _mm512_storeu_ps(out + (size_t)c * 16, acc[c]);
}

/* 16 rows of one group x R16_TOK tokens (a0: token 0, the others nb blocks
 * apart; nc0 likewise): out[t * out_stride + r]. */
R16_TARGET static void r16_tile4(const uint8_t *grp, int nb, const TnQ8_0ActBlock *a0,
                                 const int32_t *nc0, float *out, size_t out_stride) {
    __m512 acc[R16_TOK];
    for (int t = 0; t < R16_TOK; t++) acc[t] = _mm512_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const uint8_t *q = grp + (size_t)b * R16_BLK;
        __m512i wv[8];
        for (int k = 0; k < 8; k++) wv[k] = _mm512_loadu_si512(q + k * 64);
        const __m512 dw = _mm512_cvtph_ps(_mm256_loadu_si256(
            (const __m256i *)(grp + (size_t)nb * R16_BLK + (size_t)b * 32)));
        for (int t = 0; t < R16_TOK; t++) {
            const TnQ8_0ActBlock *ab = a0 + (size_t)t * nb + b;
            int32_t aq[8];
            memcpy(aq, ab->qs, sizeof(aq));
            __m512i s0 = _mm512_set1_epi32(nc0[(size_t)t * nb + b]), s1 = _mm512_setzero_si512();
            for (int k = 0; k < 8; k += 2) {
                s0 = _mm512_dpbusd_epi32(s0, wv[k], _mm512_set1_epi32(aq[k]));
                s1 = _mm512_dpbusd_epi32(s1, wv[k + 1], _mm512_set1_epi32(aq[k + 1]));
            }
            acc[t] = _mm512_fmadd_ps(_mm512_mul_ps(dw, _mm512_set1_ps(ab->d)),
                                     _mm512_cvtepi32_ps(_mm512_add_epi32(s0, s1)), acc[t]);
        }
    }
    for (int t = 0; t < R16_TOK; t++) _mm512_storeu_ps(out + (size_t)t * out_stride, acc[t]);
}

#else  /* no R16 kernels in this build: never reached (tn_q8_0_r16_ok is 0) */

static void r16_run(const uint8_t *grp, size_t gb, int nb, int g, const TnQ8_0ActBlock *a,
                    const int32_t *nc, float *out) {
    (void)grp; (void)gb; (void)nb; (void)g; (void)a; (void)nc; (void)out;
}

static void r16_tile4(const uint8_t *grp, int nb, const TnQ8_0ActBlock *a0, const int32_t *nc0,
                      float *out, size_t out_stride) {
    (void)grp; (void)nb; (void)a0; (void)nc0; (void)out; (void)out_stride;
}

#endif

#if R16_AMX

/* 16 rows of one group x 16 tokens (a0: token 0, the others nb blocks
 * apart, 16 of them readable; nc0 likewise) on the tile unit, between
 * tn_q8_0_amx_begin and _end: out[t * out_stride + r] for t < n_tok. The C
 * tile is 16 tokens x 16 rows of int32, so each token's 16 results are one
 * vector. Two tile sets alternate, so block b + 1's TDPBSUD runs while
 * block b's sums are scaled. */
R16_AMX_TARGET static void r16_amx(const uint8_t *grp, int nb, const TnQ8_0ActBlock *a0,
                                   const int32_t *nc0, int n_tok, float *out, size_t out_stride) {
    const size_t astride = (size_t)nb * sizeof(TnQ8_0ActBlock);
    const uint8_t *dws = grp + (size_t)nb * R16_BLK;
    __m512 acc[R16_AMX_T];
    for (int t = 0; t < R16_AMX_T; t++) acc[t] = _mm512_setzero_ps();
    int32_t c[2][R16_AMX_T][16] __attribute__((aligned(64)));
    /* The tile intrinsics take literal register numbers. */
#define ISSUE0(B) do { _tile_zero(0); _tile_loadd(2, a0[B].qs, astride);                   \
                       _tile_loadd(4, grp + (size_t)(B) * R16_BLK, 64);                     \
                       _tile_dpbsud(0, 2, 4); } while (0)
#define ISSUE1(B) do { _tile_zero(1); _tile_loadd(3, a0[B].qs, astride);                   \
                       _tile_loadd(5, grp + (size_t)(B) * R16_BLK, 64);                     \
                       _tile_dpbsud(1, 3, 5); } while (0)
    ISSUE0(0);
    for (int b = 0; b < nb; b++) {
        const int cur = b & 1;
        if (cur == 0) { _tile_stored(0, c[0], 64); if (b + 1 < nb) ISSUE1(b + 1); }
        else          { _tile_stored(1, c[1], 64); if (b + 1 < nb) ISSUE0(b + 1); }
        const __m512 dw =
            _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(dws + (size_t)b * 32)));
        for (int t = 0; t < R16_AMX_T; t++) {
            const size_t i = (size_t)t * nb + b;
            const __m512i s =
                _mm512_add_epi32(_mm512_load_si512(c[cur][t]), _mm512_set1_epi32(nc0[i]));
            acc[t] = _mm512_fmadd_ps(_mm512_mul_ps(dw, _mm512_set1_ps(a0[i].d)),
                                     _mm512_cvtepi32_ps(s), acc[t]);
        }
    }
#undef ISSUE0
#undef ISSUE1
    for (int t = 0; t < n_tok; t++) _mm512_storeu_ps(out + (size_t)t * out_stride, acc[t]);
}

#else

static void r16_amx(const uint8_t *grp, int nb, const TnQ8_0ActBlock *a0, const int32_t *nc0,
                    int n_tok, float *out, size_t out_stride) {
    (void)grp; (void)nb; (void)a0; (void)nc0; (void)n_tok; (void)out; (void)out_stride;
}

#endif

/* ── GEMV (one token, up to 4 matrices) ─────────────────────────────────── */

/* Groups [start, end) of the index space, in runs of up to R16_RUN groups
 * of one matrix. */
static void gemv_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const R16Args *a = (const R16Args *)arg;
    int i = 0;
    while (i + 1 < a->m && a->first[i + 1] <= start) i++;
    for (int g = start; g < end;) {
        while (g >= a->first[i + 1]) i++;
        const int stop = end < a->first[i + 1] ? end : a->first[i + 1];
        const int run = stop - g < R16_RUN ? stop - g : R16_RUN;
        const int local = g - a->first[i];
        r16_run(a->mats[i].w + (size_t)local * a->gb, a->gb, a->nb, run, a->acts, a->nc,
                a->mats[i].out + (size_t)local * 16);
        g += run;
    }
}

/* The quantized x and its block offsets, per dispatching thread. */
static TN_THREAD_LOCAL TnThreadBuf s_r16_act;

/* x quantized into the thread's buffer with its offsets; NULL on OOM. */
static TnQ8_0ActBlock *quantize_one(const float *x, int nb, int32_t **nc) {
    const size_t ab = ((size_t)nb * sizeof(TnQ8_0ActBlock) + 63) & ~(size_t)63;
    uint8_t *p = (uint8_t *)tn_thread_buf(&s_r16_act, ab + (size_t)nb * sizeof(int32_t));
    if (!p) return NULL;
    TnQ8_0ActBlock *acts = (TnQ8_0ActBlock *)(void *)p;
    *nc = (int32_t *)(void *)(p + ab);
    tn_quantize_q8_0_act(acts, x, nb);
    block_offsets(*nc, acts, nb);
    return acts;
}

/* Groups per claimed chunk: runs of R16_RUN where there are enough groups
 * for two chunks per thread, else smaller, so no thread sits idle. On a
 * Xeon 8488C (8 cores) runs of 4 read 2048 x 8192 at 96 GB/s, of 1 at 72
 * (2026-12-01, w8-cpuk probe). */
static int gemv_chunk(const ThreadPool *tp, int groups) {
    const int nt = tp ? tp->num_threads : 1;
    int c = groups / (2 * nt);
    return c < 1 ? 1 : c > R16_RUN ? R16_RUN : c;
}

int parallel_matmul_q8_0_r16_multi(float *const *outs, const float *x, const uint8_t *const *ws,
                                   const int *ds, int m, int n, ThreadPool *tp) {
    if (!tn_q8_0_r16_ok() || m <= 0 || m > 4 || n <= 0 || n % TN_Q8_0_BLOCK != 0) return -1;
    R16Mat mats[4];
    R16Args a;
    memset(&a, 0, sizeof(a));
    for (int i = 0; i < m; i++) {
        if (ds[i] <= 0 || ds[i] % DV_Q8_0_R16_ROWS != 0) return -1;
        mats[i].w = ws[i];
        mats[i].out = outs[i];
        mats[i].groups = ds[i] / DV_Q8_0_R16_ROWS;
        a.first[i + 1] = a.first[i] + mats[i].groups;
    }
    a.mats = mats;
    a.m = m;
    a.nb = n / TN_Q8_0_BLOCK;
    a.gb = dv_q8_0_r16_group_bytes(a.nb);
    int32_t *nc = NULL;
    a.acts = quantize_one(x, a.nb, &nc);
    if (!a.acts) return -1;
    a.nc = nc;
    const int total = a.first[m];
    if (tp) threadpool_dispatch_chunked(tp, gemv_task, &a, total, gemv_chunk(tp, total));
    else gemv_task(&a, 0, 0, total);
    return 0;
}

int parallel_matmul_q8_0_r16(float *out, const float *x, const uint8_t *w, int n, int d,
                             ThreadPool *tp) {
    return parallel_matmul_q8_0_r16_multi(&out, x, &w, &d, 1, n, tp);
}

/* ── GEMM (several tokens) ───────────────────────────────────────────────── */

/* One unit = one group x every token: whole runs of R16_TOK tokens on the
 * tile, the rest one token at a time. */
static void tokens_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const R16Args *a = (const R16Args *)arg;
    const R16Mat *mt = &a->mats[0];
    for (int g = start; g < end; g++) {
        const uint8_t *grp = mt->w + (size_t)g * a->gb;
        float *out = mt->out + (size_t)g * 16;
        int k = 0;
        for (; k + R16_TOK <= a->n_tok; k += R16_TOK)
            r16_tile4(grp, a->nb, a->acts + (size_t)k * a->nb, a->nc + (size_t)k * a->nb,
                      out + (size_t)k * a->d, (size_t)a->d);
        for (; k < a->n_tok; k++)
            r16_run(grp, a->gb, a->nb, 1, a->acts + (size_t)k * a->nb, a->nc + (size_t)k * a->nb,
                    out + (size_t)k * a->d);
    }
}

/* One unit = one group x every token, in AMX tiles of 16 tokens (the
 * activations are padded to a multiple of 16 with zero tokens). */
static void amx_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const R16Args *a = (const R16Args *)arg;
    const R16Mat *mt = &a->mats[0];
    tn_q8_0_amx_begin();
    for (int g = start; g < end; g++)
        for (int k = 0; k < a->n_tok; k += R16_AMX_T)
            r16_amx(mt->w + (size_t)g * a->gb, a->nb, a->acts + (size_t)k * a->nb,
                    a->nc + (size_t)k * a->nb, a->n_tok - k < R16_AMX_T ? a->n_tok - k : R16_AMX_T,
                    mt->out + (size_t)k * a->d + (size_t)g * 16, (size_t)a->d);
    tn_q8_0_amx_end();
}

/* The tokens quantized (rows past n_tokens up to n_pad zeroed) with their
 * offsets, per dispatching thread. */
static TN_THREAD_LOCAL TnThreadBuf s_r16_tok;

typedef struct {
    TnQ8_0ActBlock *acts;
    int32_t *nc;
    const float *x;
    int n, nb;
} R16QuantArgs;

/* Rows [start, end): each quantized and its block offsets, as one row. */
static void r16_quant_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const R16QuantArgs *q = (const R16QuantArgs *)arg;
    for (int k = start; k < end; k++) {
        tn_quantize_q8_0_act(q->acts + (size_t)k * q->nb, q->x + (size_t)k * q->n, q->nb);
        block_offsets(q->nc + (size_t)k * q->nb, q->acts + (size_t)k * q->nb, q->nb);
    }
}

int parallel_matmul_q8_0_r16_tokens(float *out, const float *x, const uint8_t *w, int n, int d,
                                    int n_tokens, ThreadPool *tp) {
    if (n_tokens == 1) return parallel_matmul_q8_0_r16(out, x, w, n, d, tp);
    if (!tn_q8_0_r16_ok() || n <= 0 || n % TN_Q8_0_BLOCK != 0 || d <= 0 ||
        d % DV_Q8_0_R16_ROWS != 0 || n_tokens <= 0)
        return -1;
    const int nb = n / TN_Q8_0_BLOCK;
    const int amx = n_tokens >= R16_AMX_MIN_TOKENS && tn_q8_0_amx_ok();
    const int n_pad = amx ? (n_tokens + R16_AMX_T - 1) / R16_AMX_T * R16_AMX_T : n_tokens;
    size_t ab, ib;
    if (tn_size_mul3((size_t)n_pad, (size_t)nb, sizeof(TnQ8_0ActBlock), &ab) ||
        tn_size_mul3((size_t)n_pad, (size_t)nb, sizeof(int32_t), &ib))
        return -1;
    ab = (ab + 63) & ~(size_t)63;
    uint8_t *p = (uint8_t *)tn_thread_buf(&s_r16_tok, ab + ib);
    if (!p) return -1;
    TnQ8_0ActBlock *acts = (TnQ8_0ActBlock *)(void *)p;
    int32_t *nc = (int32_t *)(void *)(p + ab);
    R16QuantArgs qa = { acts, nc, x, n, nb };
    if (tn_act_rows_pooled(tp, n, n_tokens))
        threadpool_dispatch_chunked(tp, r16_quant_task, &qa, n_tokens, 0);
    else
        r16_quant_task(&qa, 0, 0, n_tokens);
    const size_t done = (size_t)n_tokens * nb;
    memset(acts + done, 0, (size_t)(n_pad - n_tokens) * nb * sizeof(TnQ8_0ActBlock));
    memset(nc + done, 0, (size_t)(n_pad - n_tokens) * nb * sizeof(int32_t));
    R16Mat mt = { w, out, d / DV_Q8_0_R16_ROWS };
    R16Args a;
    memset(&a, 0, sizeof(a));
    a.mats = &mt;
    a.m = 1;
    a.first[1] = mt.groups;
    a.nb = nb;
    a.gb = dv_q8_0_r16_group_bytes(nb);
    a.acts = acts;
    a.nc = nc;
    a.n_tok = n_tokens;
    a.d = d;
    /* Chunks of one group: a small model's matrices have few (36 for
     * d = 576), and an even split leaves cores idle. */
    tn_task_fn fn = amx ? amx_task : tokens_task;
    if (tp) threadpool_dispatch_chunked(tp, fn, &a, mt.groups, 1);
    else fn(&a, 0, 0, mt.groups);
    return 0;
}

/* ── F32 activations (tests) ─────────────────────────────────────────────── */

static TN_THREAD_LOCAL TnThreadBuf s_r16_rows;

int parallel_matmul_q8_0_r16_f32(float *out, const float *x, const uint8_t *w, int n, int d,
                                 ThreadPool *tp) {
    if (n <= 0 || n % TN_Q8_0_BLOCK != 0 || d <= 0 || d % DV_Q8_0_R16_ROWS != 0) return -1;
    const int nb = n / TN_Q8_0_BLOCK;
    const size_t rb = (size_t)nb * 34, gb = dv_q8_0_r16_group_bytes(nb);
    uint8_t *rows = (uint8_t *)tn_thread_buf(&s_r16_rows, DV_Q8_0_R16_ROWS * rb);
    if (!rows) return -1;
    /* Group by group back to GGUF rows, then parallel_matmul_q8_0 on them:
     * its bits, at the cost of a copy (only tests take this path). */
    for (int g = 0; g < d / DV_Q8_0_R16_ROWS; g++) {
        dv_q8_0_unpack_r16(rows, w + (size_t)g * gb, n, DV_Q8_0_R16_ROWS);
        parallel_matmul_q8_0(out + (size_t)g * DV_Q8_0_R16_ROWS, x, rows, n, DV_Q8_0_R16_ROWS, tp);
    }
    return 0;
}
