/*
 * cuda/cu_encoder.c — see cuda/cu_encoder.h. The layer order follows
 * transformer/encoder.c and gpu/vk_encoder.c.
 */
#include "cuda/cu_encoder.h"

#include "backend/enc_blocks.h"
#include "cuda/cu_compat.h"
#include "cuda/cu_kernels.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Work per piece: a run waits for the stream after about this many flops
 * and polls its abort (about 10 ms on a T4). */
#define CU_ENC_SUBMIT_FLOPS 4e10
#define ENC_QB 16   /* query rows per attention block (cu_kernels.cu ENC_QB) */

/* One projection: [d][n] weights, F32 or F16, and the F32 bias (NULL: none). */
typedef struct {
    void  *w;
    float *b;
    int    f32, n, d;
} ELin;

typedef struct {
    ELin   q, k, v, o, up, gate, down;     /* gate.w NULL: not gated, or a fused GLU up */
    float *an_w, *an_b, *on_w, *on_b;      /* as EncLayer's attn_norm and out_norm */
    int    ff, swa;
} ELayer;

struct CuEnc {
    CuDev *dev;
    const EncoderWeights *ew;
    int dim, nh, hd, ff_max;
    ELayer *L, *D;                         /* encoder layers, decision head blocks */
    int n_l, n_d;
    /* Scratch for cap rows: x, t, q, k, v, ao [cap][dim]; hu [cap][2 ff];
     * hg [cap][ff]; xh, f16 inputs [cap][max(dim, ff)]; meta: lo, hi,
     * pos [cap] ints, then the attention's query blocks (each one's first
     * row, at most cap). */
    int cap, n_blk;
    float *x, *t, *q, *k, *v, *ao, *hu, *hg;
    void *xh;
    int *meta;
    int *blk_host;                         /* the query blocks' host copy [cap] */
    /* RoPE (cos, sin) tables [pos][hd / 2] for positions < cs_n. */
    float *cs, *cs_swa, *freq, *freq_swa;
    int cs_n;
    cudaEvent_t ev0, ev1;
    size_t weight_bytes, scratch_bytes;
};

/* A run in progress: the work queued since the last wait, the sticky
 * result (0 running, 1 stopped, -1 failed). */
typedef struct {
    CuEnc *e;
    const DvEncStep *s;
    double work;
    int rc;
} Rec;

static void *stream(const CuEnc *e) { return cu_dev_stream(e->dev); }

/* Waits for the queued work and polls the abort. */
static void rec_wait(Rec *r) {
    if (r->rc != 0) return;
    r->work = 0.0;
    if (cudaStreamSynchronize((cudaStream_t)stream(r->e)) != cudaSuccess) { r->rc = -1; return; }
    if (r->s->aborted && r->s->aborted(r->s->abort_arg)) r->rc = 1;
}

/* Before queueing `flops` of work: waits when the queue would pass
 * CU_ENC_SUBMIT_FLOPS. 0 to go on. */
static int rec_spend(Rec *r, double flops) {
    if (r->rc != 0) return -1;
    if (r->work > 0.0 && r->work + flops > CU_ENC_SUBMIT_FLOPS) rec_wait(r);
    if (r->rc != 0) return -1;
    r->work += flops;
    return 0;
}

static void chk(Rec *r, int launch_rc) {
    if (launch_rc != 0 && r->rc == 0) r->rc = -1;
}

static void ew(Rec *r, float *x, const float *y, size_t n, int m, int op, int sub) {
    if (rec_spend(r, (double)n) != 0) return;
    chk(r, cu_enc_ew(stream(r->e), x, y, n, m, op, sub));
}

/* out[rows][L->d] = in[rows][L->n] W^T (+ b), a call per sequence in row chunks of at most
 * CU_ENC_SUBMIT_FLOPS: cuBLAS in f32 for F32 weights, else over the F16 copy with the input
 * rounded to f16 (f32 accumulation). cuBLAS picks its algorithm by the call's shape, and a
 * row's bits change with m (a T4, CUDA 13.0: at every m of 1 to 512 tried, row 3-54), so
 * each sequence is a call of its own: a request coalesced with others gets the bits it
 * gets alone. */
static void lin(Rec *r, const ELin *L, const float *in, float *out, int rows) {
    CuEnc *e = r->e;
    cublasHandle_t h = (cublasHandle_t)cu_dev_blas(e->dev);
    const float one = 1.0f, zero = 0.0f;
    const double per_row = 2.0 * L->n * L->d;
    int chunk = (int)(CU_ENC_SUBMIT_FLOPS / per_row);
    chunk = chunk < 256 ? 256 : chunk - chunk % 64;
    for (int a = 0; a < rows; a = r->s->hi[a]) {
        const int end = r->s->hi[a];
        for (int r0 = a; r0 < end; r0 += chunk) {
            const int m = end - r0 < chunk ? end - r0 : chunk;
            if (rec_spend(r, per_row * m) != 0) return;
            const float *x = in + (size_t)r0 * L->n;
            float *o = out + (size_t)r0 * L->d;
            cublasStatus_t st;
            if (L->f32) {
                st = cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, L->d, m, L->n, &one,
                                 (const float *)L->w, L->n, x, L->n, &zero, o, L->d);
            } else {
                chk(r, cu_f32_to_f16(stream(e), x, e->xh, (size_t)m * L->n));
                st = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, L->d, m, L->n, &one, L->w,
                                  CUDA_R_16F, L->n, e->xh, CUDA_R_16F, L->n, &zero, o, CUDA_R_32F,
                                  L->d, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            }
            if (st != CUBLAS_STATUS_SUCCESS && r->rc == 0) r->rc = -1;
        }
    }
    if (L->b) ew(r, out, L->b, (size_t)rows * L->d, L->d, CU_ENC_EW_BIAS, 0);
}

static void ln(Rec *r, const float *x, const float *w, const float *b, float *out, int rows) {
    if (rec_spend(r, 8.0 * rows * r->e->dim) != 0) return;
    chk(r, cu_enc_layernorm(stream(r->e), x, w, b, out, r->e->dim, rows, r->e->ew->eps));
}

/* Attention of `in` into e->ao (Q, K, V, RoPE from cs when set), the query
 * blocks split over pieces by their work. keys: the keys the rows see. */
static void attention(Rec *r, const ELayer *L, const float *in, int n, const float *cs, int half_window,
                      double keys) {
    CuEnc *e = r->e;
    const int *lo = e->meta, *hi = e->meta + e->cap, *pos = e->meta + 2 * e->cap;
    const int *blk = e->meta + 3 * e->cap;
    lin(r, &L->q, in, e->q, n);
    lin(r, &L->k, in, e->k, n);
    lin(r, &L->v, in, e->v, n);
    if (cs && rec_spend(r, 6.0 * n * e->dim) == 0) chk(r, cu_enc_rope(stream(e), e->q, e->k, pos, cs, n, e->nh, e->hd));
    const int blocks = e->n_blk;
    const double total = 4.0 * keys * e->dim;
    int pieces = (int)ceil(total / CU_ENC_SUBMIT_FLOPS);
    if (pieces < 1) pieces = 1;
    if (pieces > blocks) pieces = blocks;
    const int per = (blocks + pieces - 1) / pieces;
    for (int b0 = 0; b0 < blocks; b0 += per) {
        const int nb = blocks - b0 < per ? blocks - b0 : per;
        if (rec_spend(r, total * nb / blocks) != 0) return;
        chk(r, cu_enc_attention(stream(e), e->q, e->k, e->v, e->ao, lo, hi, blk, e->nh, e->hd,
                                half_window, b0, nb, 1.0f / sqrtf((float)e->hd)));
    }
}

/* The FFN of L on `in` into e->q (encoder.c enc_ffn). */
static void ffn(Rec *r, const ELayer *L, int act, const float *in, int n) {
    CuEnc *e = r->e;
    const size_t nf = (size_t)n * L->ff;
    if (act == ENC_ACT_GEGLU_ERF || act == ENC_ACT_GEGLU || (act == ENC_ACT_SWIGLU && !L->gate.w)) {
        lin(r, &L->up, in, e->hu, n);
        ew(r, e->hg, e->hu, nf, L->ff, CU_ENC_EW_GLU, act == ENC_ACT_GEGLU ? 0 : act == ENC_ACT_GEGLU_ERF ? 1 : 2);
        lin(r, &L->down, e->hg, e->q, n);
        return;
    }
    lin(r, &L->up, in, e->hu, n);
    if (L->gate.w) {
        lin(r, &L->gate, in, e->hg, n);
        ew(r, e->hu, e->hg, nf, 0, CU_ENC_EW_MUL_SILU, 0);
    } else {
        ew(r, e->hu, NULL, nf, 0, act == ENC_ACT_RELU ? CU_ENC_EW_RELU : CU_ENC_EW_GELU, 0);
    }
    lin(r, &L->down, e->hu, e->q, n);
}

static void layer_post(Rec *r, const ELayer *L, int n, double keys) {
    CuEnc *e = r->e;
    const size_t nd = (size_t)n * e->dim;
    attention(r, L, e->x, n, e->ew->rope ? e->cs : NULL, 0, keys);
    lin(r, &L->o, e->ao, e->q, n);
    ew(r, e->x, e->q, nd, 0, CU_ENC_EW_ADD, 0);
    ln(r, e->x, L->an_w, L->an_b, e->x, n);
    ffn(r, L, e->ew->act, e->x, n);
    ew(r, e->x, e->q, nd, 0, CU_ENC_EW_ADD, 0);
    ln(r, e->x, L->on_w, L->on_b, e->x, n);
}

static void layer_pre(Rec *r, const ELayer *L, int act, int rope, int n, double keys, double keys_swa) {
    CuEnc *e = r->e;
    const size_t nd = (size_t)n * e->dim;
    const float *in = e->x;
    if (L->an_w) {
        ln(r, e->x, L->an_w, L->an_b, e->t, n);
        in = e->t;
    }
    const float *cs = !rope ? NULL : L->swa ? e->cs_swa : e->cs;
    attention(r, L, in, n, cs, L->swa ? e->ew->swa_window / 2 : 0, L->swa ? keys_swa : keys);
    lin(r, &L->o, e->ao, e->q, n);
    ew(r, e->x, e->q, nd, 0, CU_ENC_EW_ADD, 0);
    ln(r, e->x, L->on_w, L->on_b, e->ao, n);
    ffn(r, L, act, e->ao, n);
    ew(r, e->x, e->q, nd, 0, CU_ENC_EW_ADD, 0);
}

/* ── Upload ──────────────────────────────────────────────────────────── */

static float *up_f32(CuEnc *e, const float *src, size_t n, int *ok) {
    if (!src || !*ok) return NULL;
    void *p = NULL;
    if (cudaMalloc(&p, n * 4) != cudaSuccess || cudaMemcpy(p, src, n * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(p);
        *ok = 0;
        return NULL;
    }
    e->weight_bytes += n * 4;
    return (float *)p;
}

static void up_lin(CuEnc *e, ELin *o, const EncLinear *src, int cols, int rows, int *ok, const char **why) {
    memset(o, 0, sizeof(*o));
    if (!src->w || !*ok) return;
    o->n = cols;
    o->d = rows;
    o->f32 = src->type == WEIGHT_TYPE_F32;
    if (o->f32) {
        o->w = up_f32(e, (const float *)(const void *)src->w, (size_t)rows * cols, ok);
    } else if (cols % 32) {
        *why = "a quantized projection width that is not a multiple of 32";
        *ok = 0;
        return;
    } else {
        o->w = cu_weight_upload_f16(src->w, src->type, cols, rows, &e->weight_bytes);
        if (!o->w) {
            *why = src->type == WEIGHT_TYPE_TRELLIS ? "trellis weights are not on the " CU_API " encoder path"
                                                    : "a weight type or size the " CU_API " encoder cannot upload";
            *ok = 0;
            return;
        }
    }
    o->b = up_f32(e, src->b, (size_t)rows, ok);
}

static void up_layer(CuEnc *e, ELayer *o, const EncLayer *L, int fused, int *ok, const char **why) {
    const int dim = e->dim;
    o->ff = L->ff;
    o->swa = L->swa;
    up_lin(e, &o->q, &L->q, dim, dim, ok, why);
    up_lin(e, &o->k, &L->k, dim, dim, ok, why);
    up_lin(e, &o->v, &L->v, dim, dim, ok, why);
    up_lin(e, &o->o, &L->o, dim, dim, ok, why);
    up_lin(e, &o->up, &L->up, dim, fused ? 2 * L->ff : L->ff, ok, why);
    up_lin(e, &o->gate, &L->gate, dim, L->ff, ok, why);
    up_lin(e, &o->down, &L->down, L->ff, dim, ok, why);
    o->an_w = up_f32(e, L->attn_norm_w, (size_t)dim, ok);
    o->an_b = up_f32(e, L->attn_norm_b, (size_t)dim, ok);
    o->on_w = up_f32(e, L->out_norm_w, (size_t)dim, ok);
    o->on_b = up_f32(e, L->out_norm_b, (size_t)dim, ok);
}

static void free_layers(ELayer *L, int n) {
    for (int l = 0; L && l < n; l++) {
        ELin *ls[7] = { &L[l].q, &L[l].k, &L[l].v, &L[l].o, &L[l].up, &L[l].gate, &L[l].down };
        for (int i = 0; i < 7; i++) { cudaFree(ls[i]->w); cudaFree(ls[i]->b); }
        cudaFree(L[l].an_w); cudaFree(L[l].an_b); cudaFree(L[l].on_w); cudaFree(L[l].on_b);
    }
    free(L);
}

static void free_scratch(CuEnc *e) {
    void *ps[] = { e->x, e->t, e->q, e->k, e->v, e->ao, e->hu, e->hg, e->xh, e->meta };
    for (size_t i = 0; i < sizeof(ps) / sizeof(*ps); i++) cudaFree(ps[i]);
    e->x = e->t = e->q = e->k = e->v = e->ao = e->hu = e->hg = NULL;
    e->xh = NULL;
    e->meta = NULL;
    free(e->blk_host);
    e->blk_host = NULL;
    e->cap = 0;
    e->scratch_bytes = 0;
}

void cu_enc_free(CuEnc *e) {
    if (!e) return;
    cudaSetDevice(cu_dev_index(e->dev));
    cudaStreamSynchronize((cudaStream_t)stream(e));
    free_layers(e->L, e->n_l);
    free_layers(e->D, e->n_d);
    free_scratch(e);
    cudaFree(e->cs);
    cudaFree(e->cs_swa);
    if (e->ev0) cudaEventDestroy(e->ev0);
    if (e->ev1) cudaEventDestroy(e->ev1);
    free(e->freq);
    free(e->freq_swa);
    free(e);
}

/* A failed cudaMalloc or launch leaves the runtime's last error set, which
 * every later launch's check sees (cu_kernels.cu LAUNCHED): cleared here. */
#define FAIL(msg) do { if (err && err_cap) snprintf(err, err_cap, "%s", msg); cu_enc_free(e); \
                       (void)cudaGetLastError(); return NULL; } while (0)

CuEnc *cu_enc_create(CuDev *d, const EncoderWeights *ew, char *err, size_t err_cap) {
    if (!d || !ew || ew->n_heads <= 0) {
        if (err && err_cap) snprintf(err, err_cap, "no encoder weights");
        return NULL;
    }
    CuEnc *e = (CuEnc *)calloc(1, sizeof(*e));
    if (!e) return NULL;
    e->dev = d; e->ew = ew;
    e->dim = ew->dim; e->nh = ew->n_heads; e->hd = ew->dim / ew->n_heads;
    cudaSetDevice(cu_dev_index(d));
    /* Step 1: what the kernels take. */
    if (e->hd * e->nh != e->dim || !cu_enc_attn_ok(e->hd))
        FAIL("the " CU_API " encoder attention takes head widths 32, 64 and 128");
    if (ew->rms) FAIL("NeoBERT and EuroBERT (RMSNorm encoders) run on the CPU only");
    if (ew->rope && !cu_host())
        FAIL("the " CU_API " module was not given the host's helpers");
    if (cudaEventCreate(&e->ev0) != cudaSuccess || cudaEventCreate(&e->ev1) != cudaSuccess)
        FAIL("could not create " CU_API " events");
    /* Step 2: the layers (a modern-bert GLU has a fused up of 2 * ff rows). */
    const int fused = ew->act == ENC_ACT_GEGLU_ERF || ew->act == ENC_ACT_GEGLU ||
                      (ew->act == ENC_ACT_SWIGLU && ew->n_layers > 0 && !ew->layers[0].gate.w);
    const EncDecisionHead *dh = ew->decision;
    e->n_l = ew->n_layers;
    e->n_d = dh ? dh->n_layers : 0;
    e->L = (ELayer *)calloc((size_t)(e->n_l ? e->n_l : 1), sizeof(ELayer));
    e->D = (ELayer *)calloc((size_t)(e->n_d ? e->n_d : 1), sizeof(ELayer));
    if (!e->L || !e->D) FAIL("out of memory");
    int ok = 1;
    const char *why = "out of device memory uploading the weights";
    for (int l = 0; ok && l < e->n_l; l++) {
        up_layer(e, &e->L[l], &ew->layers[l], fused, &ok, &why);
        if (e->L[l].ff > e->ff_max) e->ff_max = e->L[l].ff;
    }
    for (int l = 0; ok && l < e->n_d; l++) {
        up_layer(e, &e->D[l], &dh->layers[l], 0, &ok, &why);
        if (e->D[l].ff > e->ff_max) e->ff_max = e->D[l].ff;
    }
    if (!ok) FAIL(why);
    /* Step 3: the RoPE frequencies, from the host's own function. */
    if (ew->rope) {
        e->freq = (float *)malloc((size_t)e->hd / 2 * sizeof(float));
        e->freq_swa = (float *)malloc((size_t)e->hd / 2 * sizeof(float));
        if (!e->freq || !e->freq_swa) FAIL("out of memory");
        cu_host()->rope_freqs(e->freq, e->hd, ew->rope_theta, NULL, 0);
        cu_host()->rope_freqs(e->freq_swa, e->hd, ew->rope_theta_swa > 0.0f ? ew->rope_theta_swa : ew->rope_theta,
                              NULL, 0);
    }
    /* The F32 uploads are pageable copies on the legacy stream, which the
     * runs' non-blocking stream does not wait for. */
    if (cudaDeviceSynchronize() != cudaSuccess) FAIL("a " CU_API " error while uploading the encoder");
    printf("[GPU] %s: encoder weights %.2f GB (F16 copies of the quantized ones for cuBLAS)\n", cu_dev_name(d),
           (double)e->weight_bytes / 1e9);
    return e;
}

size_t cu_enc_device_bytes(const CuEnc *e) { return e ? e->weight_bytes + e->scratch_bytes : 0; }

/* The scratch ensure_scratch makes for n rows: six [n][dim] buffers, the
 * FFN's up/gate pair and its output, the F16 copy of the widest input
 * (cuBLAS), and the rows' meta (16 bytes). */
size_t cu_enc_scratch_bytes(const CuEnc *e, int n) {
    if (!e || n <= 0) return 0;
    const size_t nd = (size_t)n * e->dim * 4, nf = (size_t)n * e->ff_max * 4;
    const size_t wide = (size_t)(e->ff_max > e->dim ? e->ff_max : e->dim);
    return 6 * nd + 3 * nf + (size_t)n * wide * 2 + (size_t)n * 16;
}

/* cudaMalloc into *pp, adding bytes to *sum on success. */
static int dmalloc(void *pp, size_t bytes, size_t *sum) {
    if (cudaMalloc((void **)pp, bytes) != cudaSuccess) return -1;
    *sum += bytes;
    return 0;
}

/* Scratch for n rows; 0, or -1 out of device memory. DAVROS_TEST_ENC_OOM
 * (test_enc_device) fails it as a real out of memory does: the scratch
 * goes, and cudaMalloc is asked for more than any GPU holds, which sets
 * the runtime's last error. */
static int ensure_scratch(CuEnc *e, int n) {
    const char *oom = getenv("DAVROS_TEST_ENC_OOM");
    if (oom && *oom) {
        free_scratch(e);
        void *p = NULL;
        if (cudaMalloc(&p, (size_t)1 << 60) == cudaSuccess) cudaFree(p);
        return -1;
    }
    /* A run under a quarter of the scratch gives it back for its own size, so one large
     * request does not hold its scratch for the model's lifetime (row 5-90). */
    if (n <= e->cap && 4 * (size_t)n >= (size_t)e->cap) return 0;
    free_scratch(e);
    const size_t nd = (size_t)n * e->dim * 4, nf = (size_t)n * e->ff_max * 4;
    const size_t wide = (size_t)(e->ff_max > e->dim ? e->ff_max : e->dim);
    float **six[6] = { &e->x, &e->t, &e->q, &e->k, &e->v, &e->ao };
    int bad = 0;
    size_t got = 0;   /* the allocations' own sizes: test_enc_device checks cu_enc_scratch_bytes */
    for (int i = 0; i < 6; i++) bad |= dmalloc(six[i], nd, &got);
    bad |= dmalloc(&e->hu, 2 * nf, &got) | dmalloc(&e->hg, nf, &got) |
           dmalloc(&e->xh, (size_t)n * wide * 2, &got) | dmalloc(&e->meta, (size_t)n * 16, &got);
    e->blk_host = (int *)malloc((size_t)n * sizeof(int));
    if (bad || !e->blk_host) {
        free_scratch(e);
        return -1;
    }
    e->cap = n;
    e->scratch_bytes = got;
    return 0;
}

/* The (cos, sin) tables for positions below n_pos (the host's cosf and
 * sinf of pos * freq, as apply_rope_ex). 0, or -1. */
static int ensure_rope(CuEnc *e, int n_pos) {
    if (n_pos <= e->cs_n) return 0;
    const int h = e->hd / 2;
    const size_t bytes = (size_t)n_pos * h * 2 * sizeof(float);
    float *t = (float *)malloc(bytes);
    if (!t) return -1;
    cudaFree(e->cs);
    cudaFree(e->cs_swa);
    e->cs = e->cs_swa = NULL;
    e->cs_n = 0;
    const float *fr[2] = { e->freq, e->freq_swa };
    float **dst[2] = { &e->cs, &e->cs_swa };
    for (int k = 0; k < 2; k++) {
        for (int p = 0; p < n_pos; p++)
            for (int i = 0; i < h; i++) {
                const float th = (float)p * fr[k][i];
                t[((size_t)p * h + i) * 2] = cosf(th);
                t[((size_t)p * h + i) * 2 + 1] = sinf(th);
            }
        /* On the run's stream, which does not wait for the legacy one; a
         * pageable source is staged before the call returns, so t can go. */
        size_t got = 0;   /* the RoPE tables are not in scratch_bytes */
        if (dmalloc(dst[k], bytes, &got) != 0 ||
            cudaMemcpyAsync(*dst[k], t, bytes, cudaMemcpyHostToDevice, (cudaStream_t)stream(e)) != cudaSuccess) {
            free(t);
            return -1;
        }
    }
    free(t);
    e->cs_n = n_pos;
    return 0;
}

static void count_keys(const CuEnc *e, const DvEncStep *s, double *keys, double *keys_swa) {
    const int hw = e->ew->swa_window / 2;
    *keys = *keys_swa = 0.0;
    for (int i = 0; i < s->n; i++) {
        int a = s->lo[i], b = s->hi[i];
        *keys += b - a;
        if (hw > 0) {
            if (i - hw > a) a = i - hw;
            if (i + hw + 1 < b) b = i + hw + 1;
        }
        *keys_swa += b - a;
    }
}

/* A run that failed: one line on stderr with the step, its rows and the
 * runtime's last error, which this clears, so that one out of memory or
 * refused launch does not fail every run after it. Returns -1. */
static int run_failed(const CuEnc *e, int n, const char *step) {
    const cudaError_t err = cudaGetLastError();
    fprintf(stderr, CU_TAG " %s: an encoder step of %d rows failed in %s: %s\n", cu_dev_name(e->dev), n, step,
            err != cudaSuccess ? cudaGetErrorString(err) : "no " CU_API " error recorded");
    return -1;
}

int cu_enc_run(CuEnc *e, const DvEncStep *s) {
    if (!e || !s || s->n <= 0 || !s->x || !s->lo || !s->hi || !s->pos) return -1;
    const int head = s->head != 0, nl = head ? e->n_d : e->n_l;
    if (s->l0 < 0 || s->l1 > nl || s->l0 > s->l1) return -1;
    const int n = s->n;
    cudaSetDevice(cu_dev_index(e->dev));
    /* Step 1: scratch, the RoPE tables, the rows and their bounds. */
    int max_pos = 0;
    for (int i = 0; i < n; i++) if (s->pos[i] + 1 > max_pos) max_pos = s->pos[i] + 1;
    if (ensure_scratch(e, n) != 0 || (e->ew->rope && !head && ensure_rope(e, max_pos) != 0))
        return run_failed(e, n, "the scratch (out of device memory)");
    /* The copies go on the stream the layers run on, so the kernels see
     * them: a non-blocking stream does not wait for the legacy stream's
     * copies. */
    cudaStream_t st = (cudaStream_t)stream(e);
    const size_t nd = (size_t)n * e->dim * 4;
    e->n_blk = dv_enc_blocks(s->hi, n, ENC_QB, e->blk_host);
    if (e->n_blk <= 0 ||
        cudaMemcpyAsync(e->x, s->x, nd, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(e->meta, s->lo, (size_t)n * 4, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(e->meta + e->cap, s->hi, (size_t)n * 4, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(e->meta + 2 * e->cap, s->pos, (size_t)n * 4, cudaMemcpyHostToDevice,
                        st) != cudaSuccess ||
        cudaMemcpyAsync(e->meta + 3 * e->cap, e->blk_host, (size_t)e->n_blk * 4,
                        cudaMemcpyHostToDevice, st) != cudaSuccess)
        return run_failed(e, n, "the rows' upload");
    double keys, keys_swa;
    count_keys(e, s, &keys, &keys_swa);
    /* Step 2: the layers, waited for in pieces. */
    cudaEventRecord(e->ev0, st);
    Rec r = { e, s, 0.0, 0 };
    for (int l = s->l0; l < s->l1 && r.rc == 0; l++) {
        if (head) layer_pre(&r, &e->D[l], ENC_ACT_RELU, 0, n, keys, keys);
        else if (e->ew->kind == ENC_KIND_MODERN) layer_pre(&r, &e->L[l], e->ew->act, 1, n, keys, keys_swa);
        else layer_post(&r, &e->L[l], n, keys);
    }
    cudaEventRecord(e->ev1, st);
    rec_wait(&r);
    if (r.rc == 1) return 1;
    if (r.rc != 0) return run_failed(e, n, "the layers");
    float ms = 0.0f;
    if (cudaEventElapsedTime(&ms, e->ev0, e->ev1) == cudaSuccess && ms >= 0.0f)
        cu_dev_add_busy(e->dev, (unsigned long long)((double)ms * 1e6));
    /* Step 3: the rows back. */
    if (cudaMemcpyAsync(s->x, e->x, nd, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess)
        return run_failed(e, n, "the rows' download");
    return 0;
}
