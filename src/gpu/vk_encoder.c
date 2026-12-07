/*
 * gpu/vk_encoder.c — see gpu/vk_encoder.h. The layer order and every
 * operation follow transformer/encoder.c (the CPU pass), whose results
 * these must equal within float rounding.
 */
#include "gpu/vk_encoder.h"

#include "backend/enc_blocks.h"
#include "gpu/vk_model.h"
#include "gpu/vk_shaders.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LOCAL 256
#define ENC_QB 16          /* QB in enc_attn.comp: query rows per workgroup */
#define ENC_TK 32          /* TK in enc_attn.comp: keys per tile */
#define MAX_WG 65535u      /* grid-stride kernels use at most this many workgroups */
/* Work per command buffer: a run submits and waits after about this many
 * flops and polls its abort, so a stop lands within one submit (about
 * 20 ms on a Radeon Vega M; 0.3 s on a UHD 630, up to 0.7 s on a busy
 * host). */
#define ENC_SUBMIT_FLOPS 1e10
/* matvec up to this many rows (as vk_model.c without cooperative
 * matrices), the tiled matmuls beyond. */
#define MV_ROWS 16
#define MV_ROWS_CM 4
#define CM_SMALL_ROWS 64

/* Push constants, scalar layout as in the shaders. */
typedef struct { uint64_t w, x, out; uint32_t n, d, rows, wtype, accumulate, pad; } PMatmul;
typedef struct { uint64_t x, w, b, out; uint32_t n, rows; float eps; } PLn;
typedef struct { uint64_t x, y; uint32_t n, m, op, sub; } PEw;
typedef struct { uint64_t q, k, pos, cs; uint32_t rows, nh, hd; } PRope;
typedef struct {
    uint64_t q, k, v, out, lo, hi, blk;
    uint32_t n, nh, half_window, blk0;
    float scale;
} PAttn;

enum { EW_ADD = 0, EW_BIAS = 1, EW_GELU = 2, EW_RELU = 3, EW_MUL_SILU = 4, EW_GLU = 5 };

/* One projection: the weights in the shaders' layout and type, and its
 * F32 bias (NULL: none). */
typedef struct {
    VkBuf *w, *b;
    int    wt, n, d;
} ELin;

typedef struct {
    ELin   q, k, v, o, up, gate, down;     /* gate.w NULL: not gated, or a fused GLU up */
    VkBuf *an_w, *an_b, *on_w, *on_b;      /* as EncLayer's attn_norm and out_norm */
    int    ff, swa;
} ELayer;

struct VkEnc {
    VkCtx *vk;
    const EncoderWeights *ew;
    int dim, nh, hd, ff_max;
    ELayer *L, *D;                         /* encoder layers, decision head blocks */
    int n_l, n_d;
    VkPipe *p_mv, *p_mm, *p_cm, *p_cm_s, *p_ln, *p_ew, *p_rope, *p_attn;
    uint32_t cm_bm, cm_bn;
    /* Scratch for cap rows: x, t, q, k, v, ao [cap][dim]; hu [cap][2 ff];
     * hg [cap][ff]; meta: lo, hi, pos [cap] ints, then the attention's
     * query blocks (each one's first row, at most cap). */
    int cap, n_blk;
    VkBuf *x, *t, *q, *k, *v, *ao, *hu, *hg, *meta;
    /* RoPE (cos, sin) tables [pos][hd / 2] for positions < cs_n: the
     * global layers' base and the windowed layers'. */
    VkBuf *cs, *cs_swa;
    int cs_n;
    float *freq, *freq_swa;                /* [hd / 2] each, the host's frequencies */
    size_t weight_bytes, scratch_bytes;
};

/* A run in progress: the open recording, the work in it, and the sticky
 * result (0 running, 1 stopped by the abort poll, -1 failed). */
typedef struct {
    VkEnc *e;
    const DvEncStep *s;
    int open, rc;
    double work;
} Rec;

/* Submits the open recording and waits for it, then polls the abort. */
static void rec_flush(Rec *r) {
    if (r->rc != 0 || !r->open) return;
    r->open = 0;
    r->work = 0.0;
    if (vk_submit_wait(r->e->vk) != 0) { r->rc = -1; return; }
    if (r->s->aborted && r->s->aborted(r->s->abort_arg)) r->rc = 1;
}

/* Before a dispatch of `flops` work: flushes the recording when it would
 * pass ENC_SUBMIT_FLOPS, opens one when none is open. 0 to go on. */
static int rec_spend(Rec *r, double flops) {
    if (r->rc != 0) return -1;
    if (r->open && r->work > 0.0 && r->work + flops > ENC_SUBMIT_FLOPS) rec_flush(r);
    if (r->rc != 0) return -1;
    if (!r->open) {
        if (vk_begin(r->e->vk) != 0) { r->rc = -1; return -1; }
        vk_barrier(r->e->vk);   /* the previous submit's writes, to this one's reads */
        r->open = 1;
    }
    r->work += flops;
    return 0;
}

static void rec_barrier(Rec *r) {
    if (r->rc == 0 && r->open) vk_barrier(r->e->vk);
}

static uint32_t groups(size_t items) {
    size_t g = (items + LOCAL - 1) / LOCAL;
    return g > MAX_WG ? MAX_WG : (uint32_t)(g ? g : 1);
}

/* An element-wise step over n elements (enc_ew.comp's op), then a barrier. */
static void ew(Rec *r, VkBuf *x, VkBuf *y, size_t n, int m, int op, int sub) {
    if (rec_spend(r, (double)n) != 0) return;
    PEw p = { vk_buf_addr(x), vk_buf_addr(y), (uint32_t)n, (uint32_t)m, (uint32_t)op, (uint32_t)sub };
    vk_dispatch(r->e->vk, r->e->p_ew, &p, groups(n), 1, 1);
    rec_barrier(r);
}

/* The projection kernels: matvec, the small and the large cooperative-matrix shapes, the
 * tiled matmul. */
enum { LIN_MV, LIN_CM_S, LIN_CM, LIN_MM };

/* The kernel lin() runs for a sequence of `rows` rows of L. Each kernel gives a row the
 * same bits whichever rows share its dispatch, but the kernels sum a row's products in
 * different orders, so the pick follows the row's own sequence (row 3-54): a request
 * coalesced with others takes the kernel it takes alone. */
static int lin_kind(const VkEnc *e, const ELin *L, int rows) {
    const int cm = e->p_cm && L->wt != 0;
    if (rows <= (cm ? MV_ROWS_CM : MV_ROWS)) return LIN_MV;
    if (cm) return rows <= CM_SMALL_ROWS ? LIN_CM_S : LIN_CM;
    return LIN_MM;
}

/* out[rows][L->d] = in[rows][L->n] W^T (+ b), then a barrier. F32 weights
 * stay on the f32 kernels; the others take cooperative matrices (inputs
 * rounded to f16, as the decoder's prompt steps) where the device has
 * them. Each run of whole sequences that take one kernel (lin_kind) is a
 * dispatch, so a row gets the same bits in any pass; rows go in chunks of
 * at most ENC_SUBMIT_FLOPS of work, so no single dispatch holds a submit
 * (and the abort poll) much longer. */
static void lin(Rec *r, const ELin *L, VkBuf *in, VkBuf *out, int rows) {
    VkEnc *e = r->e;
    const double per_row = 2.0 * L->n * L->d;
    int chunk = (int)(ENC_SUBMIT_FLOPS / per_row);
    chunk = chunk < 256 ? 256 : chunk - chunk % 64;
    /* Runs of whole sequences that take one kernel, each in chunks of rows. */
    for (int a = 0, b; a < rows; a = b) {
        const int kind = lin_kind(e, L, r->s->hi[a] - a);
        for (b = r->s->hi[a]; b < rows && lin_kind(e, L, r->s->hi[b] - b) == kind;) b = r->s->hi[b];
        for (int r0 = a; r0 < b; r0 += chunk) {
            const int m = b - r0 < chunk ? b - r0 : chunk;
            if (rec_spend(r, per_row * m) != 0) return;
            const uint64_t xa = vk_buf_addr(in) + (uint64_t)r0 * L->n * 4;
            const uint64_t oa = vk_buf_addr(out) + (uint64_t)r0 * L->d * 4;
            PMatmul p = { vk_buf_addr(L->w), xa, oa, (uint32_t)L->n, (uint32_t)L->d, (uint32_t)m,
                          (uint32_t)L->wt, 0, 0 };
            const uint32_t gm = (uint32_t)m, gd = (uint32_t)L->d;
            if (kind == LIN_MV)
                vk_dispatch(e->vk, e->p_mv, &p, (gd + 7) / 8, 1, 1);
            else if (kind == LIN_CM_S)
                vk_dispatch(e->vk, e->p_cm_s, &p, (gd + 63) / 64, (gm + 15) / 16, 1);
            else if (kind == LIN_CM)
                vk_dispatch(e->vk, e->p_cm, &p, (gd + e->cm_bn - 1) / e->cm_bn,
                            (gm + e->cm_bm - 1) / e->cm_bm, 1);
            else
                vk_dispatch(e->vk, e->p_mm, &p, (gd + 63) / 64, (gm + 63) / 64, 1);
        }
    }
    rec_barrier(r);
    if (L->b) ew(r, out, L->b, (size_t)rows * L->d, L->d, EW_BIAS, 0);
}

/* LayerNorm of rows of x into out (w NULL: none), then a barrier. */
static void ln(Rec *r, VkBuf *x, VkBuf *w, VkBuf *b, VkBuf *out, int rows) {
    if (rec_spend(r, 8.0 * rows * r->e->dim) != 0) return;
    PLn p = { vk_buf_addr(x), vk_buf_addr(w), vk_buf_addr(b), vk_buf_addr(out), (uint32_t)r->e->dim,
              (uint32_t)rows, r->e->ew->eps };
    vk_dispatch(r->e->vk, r->e->p_ln, &p, (uint32_t)rows < MAX_WG ? (uint32_t)rows : MAX_WG, 1, 1);
    rec_barrier(r);
}

/* Attention of the rows of `in` into e->ao: Q, K, V (RoPE from cs when
 * set), then the blocks of query rows in as many submits as their work
 * needs. keys: the sum over rows of the keys each sees. */
static void attention(Rec *r, const ELayer *L, VkBuf *in, int n, VkBuf *cs, int half_window, double keys) {
    VkEnc *e = r->e;
    lin(r, &L->q, in, e->q, n);
    lin(r, &L->k, in, e->k, n);
    lin(r, &L->v, in, e->v, n);
    if (cs) {
        if (rec_spend(r, 6.0 * n * e->dim) != 0) return;
        PRope p = { vk_buf_addr(e->q), vk_buf_addr(e->k), vk_buf_addr(e->meta) + (uint64_t)e->cap * 8,
                    vk_buf_addr(cs), (uint32_t)n, (uint32_t)e->nh, (uint32_t)e->hd };
        vk_dispatch(e->vk, e->p_rope, &p, groups((size_t)n * e->dim), 1, 1);
        rec_barrier(r);
    }
    /* Each submit takes a share of the blocks (rows of a block see about
     * the same keys, so the work splits about evenly). */
    const int blocks = e->n_blk;
    const double total = 4.0 * keys * e->dim;
    int pieces = (int)ceil(total / ENC_SUBMIT_FLOPS);
    if (pieces < 1) pieces = 1;
    if (pieces > blocks) pieces = blocks;
    const int per = (blocks + pieces - 1) / pieces;
    for (int b0 = 0; b0 < blocks; b0 += per) {
        const int nb = blocks - b0 < per ? blocks - b0 : per;
        if (rec_spend(r, total * nb / blocks) != 0) return;
        const uint64_t meta = vk_buf_addr(e->meta);
        PAttn p = { vk_buf_addr(e->q), vk_buf_addr(e->k), vk_buf_addr(e->v), vk_buf_addr(e->ao),
                    meta, meta + (uint64_t)e->cap * 4, meta + (uint64_t)e->cap * 12, (uint32_t)n,
                    (uint32_t)e->nh, (uint32_t)half_window, (uint32_t)b0, 1.0f / sqrtf((float)e->hd) };
        vk_dispatch(e->vk, e->p_attn, &p, (uint32_t)nb, (uint32_t)e->nh, 1);
    }
    rec_barrier(r);
}

/* The FFN of L on `in` into e->q (encoder.c enc_ffn). */
static void ffn(Rec *r, const ELayer *L, int act, VkBuf *in, int n) {
    VkEnc *e = r->e;
    const size_t nf = (size_t)n * L->ff;
    if (act == ENC_ACT_GEGLU_ERF || act == ENC_ACT_GEGLU || (act == ENC_ACT_SWIGLU && !L->gate.w)) {
        lin(r, &L->up, in, e->hu, n);
        ew(r, e->hg, e->hu, nf, L->ff, EW_GLU, act == ENC_ACT_GEGLU ? 0 : act == ENC_ACT_GEGLU_ERF ? 1 : 2);
        lin(r, &L->down, e->hg, e->q, n);
        return;
    }
    lin(r, &L->up, in, e->hu, n);
    if (L->gate.w) {
        lin(r, &L->gate, in, e->hg, n);
        ew(r, e->hu, e->hg, nf, 0, EW_MUL_SILU, 0);
    } else {
        ew(r, e->hu, NULL, nf, 0, act == ENC_ACT_RELU ? EW_RELU : EW_GELU, 0);
    }
    lin(r, &L->down, e->hu, e->q, n);
}

/* One post-norm bert / nomic-bert layer on e->x. */
static void layer_post(Rec *r, const ELayer *L, int n, double keys) {
    VkEnc *e = r->e;
    const size_t nd = (size_t)n * e->dim;
    attention(r, L, e->x, n, e->ew->rope ? e->cs : NULL, 0, keys);
    lin(r, &L->o, e->ao, e->q, n);
    ew(r, e->x, e->q, nd, 0, EW_ADD, 0);
    ln(r, e->x, L->an_w, L->an_b, e->x, n);
    ffn(r, L, e->ew->act, e->x, n);
    ew(r, e->x, e->q, nd, 0, EW_ADD, 0);
    ln(r, e->x, L->on_w, L->on_b, e->x, n);
}

/* One pre-norm layer on e->x: x += attn(norm(x)); x += ffn(norm(x)).
 * ModernBERT's layers (rope 1) and the decision head's blocks (rope 0,
 * ReLU). keys, keys_swa: the keys rows see on a global and on a windowed
 * layer. */
static void layer_pre(Rec *r, const ELayer *L, int act, int rope, int n, double keys, double keys_swa) {
    VkEnc *e = r->e;
    const size_t nd = (size_t)n * e->dim;
    VkBuf *in = e->x;
    if (L->an_w) {
        ln(r, e->x, L->an_w, L->an_b, e->t, n);
        in = e->t;
    }
    VkBuf *cs = !rope ? NULL : L->swa ? e->cs_swa : e->cs;
    attention(r, L, in, n, cs, L->swa ? e->ew->swa_window / 2 : 0, L->swa ? keys_swa : keys);
    lin(r, &L->o, e->ao, e->q, n);
    ew(r, e->x, e->q, nd, 0, EW_ADD, 0);
    ln(r, e->x, L->on_w, L->on_b, e->ao, n);
    ffn(r, L, act, e->ao, n);
    ew(r, e->x, e->q, nd, 0, EW_ADD, 0);
}

/* ── Upload ──────────────────────────────────────────────────────────── */

static VkBuf *up_f32(VkEnc *e, const float *src, size_t n, int *ok) {
    if (!src) return NULL;
    VkBuf *b = vk_buf_new(e->vk, n * 4, 0);
    if (!b || vk_upload(e->vk, b, 0, src, n * 4) != 0) {
        vk_buf_free(e->vk, b);
        *ok = 0;
        return NULL;
    }
    e->weight_bytes += n * 4;
    return b;
}

/* A projection of rows x cols (EncLinear), or nothing when src->w is
 * NULL. Sets *why for a shape or type the shaders do not take. */
static void up_lin(VkEnc *e, ELin *o, const EncLinear *src, int cols, int rows, int *ok, const char **why) {
    memset(o, 0, sizeof(*o));
    if (!src->w || !*ok) return;
    if (cols % 32) { *why = "a projection width that is not a multiple of 32"; *ok = 0; return; }
    o->n = cols;
    o->d = rows;
    o->w = vk_weight_upload(e->vk, src->w, src->type, cols, rows, &o->wt, &e->weight_bytes);
    if (!o->w) {
        *why = src->type == WEIGHT_TYPE_TRELLIS ? "trellis weights are not on the GPU encoder path"
                                                : "out of device memory uploading the weights";
        *ok = 0;
        return;
    }
    o->b = up_f32(e, src->b, (size_t)rows, ok);
}

/* Layer L of width dim, its FFN GLU-fused (fused: up has 2 * ff rows). */
static void up_layer(VkEnc *e, ELayer *o, const EncLayer *L, int fused, int *ok, const char **why) {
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

static void free_layers(VkCtx *vk, ELayer *L, int n) {
    for (int l = 0; L && l < n; l++) {
        ELin *ls[7] = { &L[l].q, &L[l].k, &L[l].v, &L[l].o, &L[l].up, &L[l].gate, &L[l].down };
        for (int i = 0; i < 7; i++) { vk_buf_free(vk, ls[i]->w); vk_buf_free(vk, ls[i]->b); }
        VkBuf *ns[4] = { L[l].an_w, L[l].an_b, L[l].on_w, L[l].on_b };
        for (int i = 0; i < 4; i++) vk_buf_free(vk, ns[i]);
    }
    free(L);
}

static void free_scratch(VkEnc *e) {
    VkBuf *bs[] = { e->x, e->t, e->q, e->k, e->v, e->ao, e->hu, e->hg, e->meta };
    for (size_t i = 0; i < sizeof(bs) / sizeof(*bs); i++) vk_buf_free(e->vk, bs[i]);
    e->x = e->t = e->q = e->k = e->v = e->ao = e->hu = e->hg = e->meta = NULL;
    e->cap = 0;
    e->scratch_bytes = 0;
}

void vk_enc_free(VkEnc *e) {
    if (!e) return;
    free_layers(e->vk, e->L, e->n_l);
    free_layers(e->vk, e->D, e->n_d);
    free_scratch(e);
    vk_buf_free(e->vk, e->cs);
    vk_buf_free(e->vk, e->cs_swa);
    VkPipe *ps[] = { e->p_mv, e->p_mm, e->p_cm, e->p_cm_s, e->p_ln, e->p_ew, e->p_rope, e->p_attn };
    for (size_t i = 0; i < sizeof(ps) / sizeof(*ps); i++) vk_pipe_free(e->vk, ps[i]);
    free(e->freq);
    free(e->freq_swa);
    free(e);
}

/* Shared bytes enc_attn.comp declares for head width hd. */
static size_t attn_shared_bytes(int hd) {
    const size_t h4 = (size_t)hd / 4;
    return (ENC_QB * h4 + 2 * h4 * ENC_TK) * 16 + ENC_QB * ENC_TK * 4 + ENC_QB * 20 + 8 + 64 * 4;
}

static int make_pipes(VkEnc *e) {
    VkCtx *vk = e->vk;
    const uint32_t local[1] = { LOCAL }, mv[2] = { LOCAL, 8 }, at[2] = { LOCAL, (uint32_t)e->hd };
    e->p_mv = vk_pipe_new(vk, VKS_MATVEC, VKS_MATVEC_LEN, sizeof(PMatmul), mv, 2);
    e->p_mm = vk_pipe_new(vk, VKS_MATMUL, VKS_MATMUL_LEN, sizeof(PMatmul), NULL, 0);
    e->p_ln = vk_pipe_new(vk, VKS_ENC_LN, VKS_ENC_LN_LEN, sizeof(PLn), local, 1);
    e->p_ew = vk_pipe_new(vk, VKS_ENC_EW, VKS_ENC_EW_LEN, sizeof(PEw), local, 1);
    e->p_rope = vk_pipe_new(vk, VKS_ENC_ROPE, VKS_ENC_ROPE_LEN, sizeof(PRope), local, 1);
    e->p_attn = vk_pipe_new(vk, VKS_ENC_ATTN, VKS_ENC_ATTN_LEN, sizeof(PAttn), at, 2);
    vk_pipe_set_name(e->p_mv, "matvec"); vk_pipe_set_name(e->p_mm, "matmul");
    vk_pipe_set_name(e->p_ln, "enc_ln"); vk_pipe_set_name(e->p_ew, "enc_ew");
    vk_pipe_set_name(e->p_rope, "enc_rope"); vk_pipe_set_name(e->p_attn, "enc_attn");
    if (vk_has_coopmat(vk)) {
        /* matmul_cm.comp's two shapes, as vk_model.c makes them. */
        const uint32_t big[6] = { 256, 4, 2, 2, 4, 64 }, small[6] = { 128, 1, 4, 1, 1, 32 };
        e->cm_bm = big[1] * big[3] * 16;
        e->cm_bn = big[2] * big[4] * 16;
        e->p_cm = vk_pipe_new(vk, VKS_MATMUL_CM, VKS_MATMUL_CM_LEN, sizeof(PMatmul), big, 6);
        e->p_cm_s = vk_pipe_new(vk, VKS_MATMUL_CM, VKS_MATMUL_CM_LEN, sizeof(PMatmul), small, 6);
        if (!e->p_cm || !e->p_cm_s) return -1;
    }
    return e->p_mv && e->p_mm && e->p_ln && e->p_ew && e->p_rope && e->p_attn ? 0 : -1;
}

#define FAIL(msg) do { if (err && err_cap) snprintf(err, err_cap, "%s", msg); vk_enc_free(e); return NULL; } while (0)

VkEnc *vk_enc_create(VkCtx *vk, const EncoderWeights *ew, char *err, size_t err_cap) {
    if (!vk || !ew || ew->n_heads <= 0) {
        if (err && err_cap) snprintf(err, err_cap, "no encoder weights");
        return NULL;
    }
    VkEnc *e = (VkEnc *)calloc(1, sizeof(*e));
    if (!e) return NULL;
    e->vk = vk; e->ew = ew;
    e->dim = ew->dim; e->nh = ew->n_heads; e->hd = ew->dim / ew->n_heads;
    /* Step 1: what the kernels take. */
    if (e->hd % 4 || e->hd > 128 || e->hd * e->nh != e->dim) FAIL("a head width the GPU attention does not take");
    if (ew->rms) FAIL("NeoBERT and EuroBERT (RMSNorm encoders) run on the CPU only");
    if (attn_shared_bytes(e->hd) > vk_shared_bytes(vk)) FAIL("the device has too little shared memory for this head width");
    if (ew->rope && !vk_model_host()) FAIL("the Vulkan module was not given the host's helpers");
    if (make_pipes(e) != 0) FAIL("could not create the encoder pipelines");
    /* Step 2: the layers. A modern-bert GLU (and SwiGLU without a gate)
     * has a fused up projection of 2 * ff rows (encoder.c enc_ffn). */
    const int fused = ew->act == ENC_ACT_GEGLU_ERF || ew->act == ENC_ACT_GEGLU ||
                      (ew->act == ENC_ACT_SWIGLU && ew->n_layers > 0 && !ew->layers[0].gate.w);
    const EncDecisionHead *d = ew->decision;
    e->n_l = ew->n_layers;
    e->n_d = d ? d->n_layers : 0;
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
        up_layer(e, &e->D[l], &d->layers[l], 0, &ok, &why);
        if (e->D[l].ff > e->ff_max) e->ff_max = e->D[l].ff;
    }
    if (!ok) FAIL(why);
    /* Step 3: the RoPE frequencies, from the host's own function. */
    if (ew->rope) {
        e->freq = (float *)malloc((size_t)e->hd / 2 * sizeof(float));
        e->freq_swa = (float *)malloc((size_t)e->hd / 2 * sizeof(float));
        if (!e->freq || !e->freq_swa) FAIL("out of memory");
        vk_model_host()->rope_freqs(e->freq, e->hd, ew->rope_theta, NULL, 0);
        vk_model_host()->rope_freqs(e->freq_swa, e->hd, ew->rope_theta_swa > 0.0f ? ew->rope_theta_swa : ew->rope_theta,
                                    NULL, 0);
    }
    vk_busy_reset(vk);   /* /metrics counts runs, not the weight upload */
    return e;
}

size_t vk_enc_device_bytes(const VkEnc *e) { return e ? e->weight_bytes + e->scratch_bytes : 0; }

/* The scratch ensure_scratch makes for n rows: six [n][dim] buffers, the
 * FFN's up/gate pair and its output, and the rows' meta (16 bytes). */
size_t vk_enc_scratch_bytes(const VkEnc *e, int n) {
    if (!e || n <= 0) return 0;
    const size_t nd = (size_t)n * e->dim * 4, nf = (size_t)n * e->ff_max * 4;
    return 6 * nd + 3 * nf + (size_t)n * 16;
}

/* Scratch for n rows; 0, or -1 out of device memory. DAVROS_TEST_ENC_OOM
 * (test_enc_device) fails it as out of memory: the scratch goes and none
 * is made. */
static int ensure_scratch(VkEnc *e, int n) {
    const char *oom = getenv("DAVROS_TEST_ENC_OOM");
    if (oom && *oom) {
        free_scratch(e);
        return -1;
    }
    /* A run under a quarter of the scratch gives it back for its own size, so one large
     * request does not hold its scratch for the model's lifetime (row 5-90). */
    if (n <= e->cap && 4 * (size_t)n >= (size_t)e->cap) return 0;
    free_scratch(e);
    const size_t nd = (size_t)n * e->dim * 4, nf = (size_t)n * e->ff_max * 4;
    VkBuf **six[6] = { &e->x, &e->t, &e->q, &e->k, &e->v, &e->ao };
    for (int i = 0; i < 6; i++) *six[i] = vk_buf_new(e->vk, nd, 0);
    e->hu = vk_buf_new(e->vk, 2 * nf, 0);
    e->hg = vk_buf_new(e->vk, nf, 0);
    e->meta = vk_buf_new(e->vk, (size_t)n * 16, 0);
    if (!e->x || !e->t || !e->q || !e->k || !e->v || !e->ao || !e->hu || !e->hg || !e->meta) {
        free_scratch(e);
        return -1;
    }
    e->cap = n;
    /* The buffers' own sizes, not vk_enc_scratch_bytes: test_enc_device
     * checks that function against this count. */
    e->scratch_bytes = 0;
    VkBuf *bs[] = { e->x, e->t, e->q, e->k, e->v, e->ao, e->hu, e->hg, e->meta };
    for (size_t i = 0; i < sizeof(bs) / sizeof(*bs); i++) e->scratch_bytes += vk_buf_size(bs[i]);
    return 0;
}

/* The (cos, sin) tables for positions below n_pos (the host's cosf and
 * sinf of pos * freq, as apply_rope_ex). 0, or -1. */
static int ensure_rope(VkEnc *e, int n_pos) {
    if (n_pos <= e->cs_n) return 0;
    const int h = e->hd / 2;
    float *t = (float *)malloc((size_t)n_pos * h * 2 * sizeof(float));
    if (!t) return -1;
    vk_buf_free(e->vk, e->cs);
    vk_buf_free(e->vk, e->cs_swa);
    e->cs = e->cs_swa = NULL;
    e->cs_n = 0;
    const float *fr[2] = { e->freq, e->freq_swa };
    VkBuf **dst[2] = { &e->cs, &e->cs_swa };
    for (int k = 0; k < 2; k++) {
        for (int p = 0; p < n_pos; p++)
            for (int i = 0; i < h; i++) {
                const float th = (float)p * fr[k][i];
                t[((size_t)p * h + i) * 2] = cosf(th);
                t[((size_t)p * h + i) * 2 + 1] = sinf(th);
            }
        const size_t bytes = (size_t)n_pos * h * 2 * sizeof(float);
        *dst[k] = vk_buf_new(e->vk, bytes, 0);
        if (!*dst[k] || vk_upload(e->vk, *dst[k], 0, t, bytes) != 0) { free(t); return -1; }
    }
    free(t);
    e->cs_n = n_pos;
    return 0;
}

/* The keys rows see: within their sequences, and within the window. */
static void count_keys(const VkEnc *e, const DvEncStep *s, double *keys, double *keys_swa) {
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

/* A run that failed: one line on stderr with the step and its rows, which
 * the reply (a 500) does not carry. Returns -1. */
static int run_failed(const VkEnc *e, int n, const char *step) {
    fprintf(stderr, "[vulkan] %s: an encoder step of %d rows failed in %s\n", vk_device_name(e->vk), n, step);
    return -1;
}

int vk_enc_run(VkEnc *e, const DvEncStep *s) {
    if (!e || !s || s->n <= 0 || !s->x || !s->lo || !s->hi || !s->pos) return -1;
    const int head = s->head != 0, nl = head ? e->n_d : e->n_l;
    if (s->l0 < 0 || s->l1 > nl || s->l0 > s->l1) return -1;
    const int n = s->n;
    /* Step 1: scratch, the RoPE tables, the rows and their bounds. */
    int max_pos = 0;
    for (int i = 0; i < n; i++) if (s->pos[i] + 1 > max_pos) max_pos = s->pos[i] + 1;
    if (ensure_scratch(e, n) != 0 || (e->ew->rope && !head && ensure_rope(e, max_pos) != 0))
        return run_failed(e, n, "the scratch (out of device memory)");
    const size_t nd = (size_t)n * e->dim * 4;
    /* lo, hi, pos and the query blocks in meta's layout, one upload (each is a submit). */
    int *mh = (int *)malloc((size_t)e->cap * 4 * sizeof(int));
    e->n_blk = mh ? dv_enc_blocks(s->hi, n, ENC_QB, mh + 3 * (size_t)e->cap) : -1;
    if (mh) {
        memcpy(mh, s->lo, (size_t)n * sizeof(int));
        memcpy(mh + e->cap, s->hi, (size_t)n * sizeof(int));
        memcpy(mh + 2 * (size_t)e->cap, s->pos, (size_t)n * sizeof(int));
    }
    const size_t meta_bytes = ((size_t)e->cap * 3 + (size_t)e->n_blk) * 4;
    const int up = e->n_blk > 0 && vk_upload(e->vk, e->x, 0, s->x, nd) == 0 &&
                   vk_upload(e->vk, e->meta, 0, mh, meta_bytes) == 0;
    free(mh);
    if (!up) return run_failed(e, n, "the rows' upload");
    double keys, keys_swa;
    count_keys(e, s, &keys, &keys_swa);
    /* Step 2: the layers, submitted in pieces. */
    Rec r = { e, s, 0, 0, 0.0 };
    for (int l = s->l0; l < s->l1 && r.rc == 0; l++) {
        if (head) layer_pre(&r, &e->D[l], ENC_ACT_RELU, 0, n, keys, keys);
        else if (e->ew->kind == ENC_KIND_MODERN) layer_pre(&r, &e->L[l], e->ew->act, 1, n, keys, keys_swa);
        else layer_post(&r, &e->L[l], n, keys);
    }
    rec_flush(&r);
    if (r.rc == 1) return 1;
    if (r.rc != 0) return run_failed(e, n, "the layers");
    /* Step 3: the rows back. */
    if (vk_download(e->vk, e->x, 0, s->x, nd) != 0) return run_failed(e, n, "the rows' download");
    return 0;
}
