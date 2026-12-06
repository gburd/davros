/*
 * quant/requant.c: see quant/requant.h.
 *
 * The steps follow llama.cpp's llama_model_quantize_impl
 * (src/llama-quant.cpp at 7d7f028) so the output bytes match:
 *
 *   1. metadata: the source's key-value pairs in order, without
 *      general.quantization_version and general.file_type (re-added at the
 *      end, as gguf_set_val_u32 does) and the split.* keys; then the
 *      quantize.imatrix.* keys llama-quantize adds when given an imatrix;
 *   2. tensors in llama_model_loader's order (layer, then name), each with
 *      the type quant/quant_mix.h picks; dims written without trailing 1s
 *      (ggml_n_dims);
 *   3. each tensor's data: copied when its type is unchanged, else expanded
 *      to F32 and quantized with its importance weights.
 *
 * davros's trellis types (TR1..TR4, quant/trellis.h) are written as
 * GGUF_TYPE_DV_TRELLIS by tr_encode, or with a calibration source by block
 * LDLQ (tr_encode_ldlq): the second moments H of a range of layers are
 * measured, the range's tensors encoded, then the next range.  q, k and v
 * (and gate, up) read one input and share its rotation and H.
 */
#include "quant/requant.h"
#include "core/gguf_quant.h"
#include "core/gguf_reader.h"
#include "quant/gguf_write.h"
#include "quant/imatrix.h"
#include "quant/kquant.h"
#include "core/src_tensor.h"
#include "quant/trellis.h"
#include "kv_cache/kv_strategy.h"
#include "threading/cpu_probe.h"
#include "threading/thread_pool.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define GGML_QNT_VERSION 2   /* llama.cpp ggml.h */

/* One output tensor: its source and the type it gets. */
typedef struct {
    SrcTensor src;
    int type;
    uint32_t n_dims;   /* ggml_n_dims of the source shape */
} Plan;

/* The GGUF type a plan type is written as. */
static int file_type_of(int type) {
    return qmix_trellis_k(type) ? GGUF_TYPE_DV_TRELLIS : type;
}

/* Bytes of a tensor of plan type `type`, 0 when the shape does not fit. */
static size_t out_bytes_of(int type, uint32_t n_dims, const uint64_t *dims) {
    const int k = qmix_trellis_k(type);
    if (k) return n_dims == 2 ? tr_tensor_bytes_encoded(k, (int)dims[0], (int)dims[1]) : 0;
    return gw_tensor_bytes(type, n_dims, dims);
}

static int cmp_plan(const void *a, const void *b) {
    return qmix_name_cmp(((const Plan *)a)->src.name, ((const Plan *)b)->src.name);
}

static uint32_t ggml_n_dims(const uint64_t *dims) {
    for (int i = 3; i >= 1; i--)
        if (dims[i] > 1) return (uint32_t)i + 1;
    return 1;
}

/* Keys write_meta sets again (llama.cpp's gguf_set_val_* removes the old
 * entry and appends the new one). */
static int skip_key(const char *k, int imatrix) {
    if (imatrix && strncmp(k, "quantize.imatrix.", 17) == 0) return 1;
    return strcmp(k, "general.quantization_version") == 0 || strcmp(k, "general.file_type") == 0 ||
           strcmp(k, "split.no") == 0 || strcmp(k, "split.count") == 0 ||
           strcmp(k, "split.tensors.count") == 0;
}

/* "<arch>.<key>" as a u32 (a per-layer array gives its first value). */
static uint32_t arch_u32(const GGUFHeader *h, const char *arch, const char *key, uint32_t dflt) {
    char k[GGUF_MAX_KEY_LEN];
    snprintf(k, sizeof(k), "%s.%s", arch, key);
    GGUFValType et;
    const void *a = gguf_meta_array_data(h, k, &et);
    if (a && gguf_meta_array_count(h, k) > 0 && (et == GGUF_VAL_UINT32 || et == GGUF_VAL_INT32)) {
        uint32_t v;
        memcpy(&v, a, 4);
        return v;
    }
    return gguf_meta_u32(h, k, dflt);
}

/* The hparams llama_tensor_get_type reads. */
static void model_params(QmixState *qs, const GGUFHeader *h) {
    const char *arch = gguf_meta_str(h, "general.architecture");
    if (!arch) arch = "";
    uint32_t n_head = arch_u32(h, arch, "attention.head_count", 0);
    uint32_t n_kv = arch_u32(h, arch, "attention.head_count_kv", n_head);
    qs->n_layer = (int)arch_u32(h, arch, "block_count", 0);
    qs->n_expert = (int)arch_u32(h, arch, "expert_count", 0);
    qs->n_gqa = n_kv ? (int)(n_head / n_kv) : 0;
    qs->falcon = strcmp(arch, "falcon") == 0;
    /* LLM_TYPE_70B, which bumps attn_v to Q5_K. */
    qs->is_70b = (strcmp(arch, "llama") == 0 && qs->n_layer == 80 && n_head != n_kv) ||
                 ((strcmp(arch, "qwen2") == 0 || strcmp(arch, "olmo") == 0 ||
                   strcmp(arch, "deci") == 0) && qs->n_layer == 80) ||
                 (strcmp(arch, "jais2") == 0 && qs->n_layer == 68);
}

/* Prints the tensors each --tensor-type pattern took (the first match
 * wins, so a later pattern lists only what the earlier ones left), and
 * warns about a pattern that took none, so a pattern that reaches more or
 * fewer tensors than meant shows before the file is written. */
static void report_overrides(const QmixState *qs, const Plan *p, int n) {
    for (int i = 0; i < qs->n_ov; i++) {
        int hits = 0;
        for (int k = 0; k < n; k++) {
            if (!qmix_allows(p[k].src.name, (int)p[k].n_dims) ||
                qmix_override_index(qs, p[k].src.name) != i)
                continue;
            if (hits++ == 0) printf("[quantize] --tensor-type %s=%s:", qs->ov[i].pattern,
                                    gguf_type_name((GGUFType)qs->ov[i].type));
            printf(" %s", p[k].src.name);
        }
        if (hits) printf(" (%d)\n", hits);
        else fprintf(stderr, "[quantize] warning: --tensor-type %s matched no tensor\n",
                     qs->ov[i].pattern);
    }
}

/* Steps 1-2: the type of every tensor, sorted.  NULL on error. */
static Plan *make_plan(const RequantOptions *o, const SrcModel *m, QmixState *qs, int *n_out) {
    int n = (int)src_model_n_tensors(m);
    Plan *p = calloc((size_t)(n ? n : 1), sizeof(Plan));
    const char **names = calloc((size_t)(n ? n : 1), sizeof(char *));
    if (!p || !names) { free(p); free(names); return NULL; }
    for (int i = 0; i < n; i++) src_model_tensor(m, (size_t)i, &p[i].src);
    qsort(p, (size_t)n, sizeof(Plan), cmp_plan);
    for (int i = 0; i < n; i++) names[i] = p[i].src.name;
    qmix_prepare(qs, names, n);
    free(names);
    for (int i = 0; i < n; i++) {
        p[i].n_dims = ggml_n_dims(p[i].src.dims);
        p[i].type = qmix_tensor_type(qs, p[i].src.name, (int)p[i].n_dims, (int64_t)p[i].src.dims[0],
                                     p[i].src.dtype);
        if (o->pick && qmix_allows(p[i].src.name, (int)p[i].n_dims))
            p[i].type = o->pick(o->ud, p[i].src.name, p[i].type);
        if (!o->imatrix_path && qmix_allows(p[i].src.name, (int)p[i].n_dims) &&
            qmix_requires_imatrix(p[i].src.name, p[i].type, o->ftype)) {
            fprintf(stderr, "Error: this file type needs an importance matrix (--imatrix): %s\n",
                    p[i].src.name);
            free(p);
            return NULL;
        }
    }
    *n_out = n;
    report_overrides(qs, p, n);
    return p;
}

static void write_meta(GgufWriter *w, const GGUFHeader *h, const RequantOptions *o, const ImatSet *im) {
    for (uint64_t i = 0; i < h->n_meta; i++)
        if (!skip_key(h->meta[i].key, o->imatrix_path != NULL)) gw_kv_copy(w, &h->meta[i]);
    gw_kv_u32(w, "general.quantization_version", GGML_QNT_VERSION);
    gw_kv_u32(w, "general.file_type", (uint32_t)(o->file_type ? o->file_type : o->ftype));
    if (o->meta) o->meta(o->ud, w);
    if (!o->imatrix_path) return;
    /* llama-quantize's kv overrides (strings are cut at 127 bytes there). */
    char v[128];
    snprintf(v, sizeof(v), "%s", o->imatrix_path);
    gw_kv_str(w, "quantize.imatrix.file", v);
    if (im->n_datasets > 0) {
        snprintf(v, sizeof(v), "%s", im->datasets[0]);
        gw_kv_str(w, "quantize.imatrix.dataset", v);
    }
    gw_kv_u32(w, "quantize.imatrix.entries_count", (uint32_t)im->n);
    if (im->chunk_count > 0) gw_kv_u32(w, "quantize.imatrix.chunks_count", (uint32_t)im->chunk_count);
}

/* The importance weights for a tensor into *qw (malloc'd), or NULL when the
 * imatrix has none.  -1 on a size mismatch llama-quantize also refuses. */
static int tensor_imatrix(const ImatSet *im, const Plan *p, float **qw) {
    *qw = NULL;
    if (!im) return 0;
    const ImatEntry *e = imat_find(im, p->src.name);
    if (!e) {
        printf("\n====== did not find weights for %s\n", p->src.name);
        return 0;
    }
    uint64_t want = p->src.dims[0] * p->src.dims[2] * p->src.dims[3];
    if ((uint64_t)e->ne0 * (uint64_t)e->n_mat != want) {
        if (strcmp(p->src.name, "token_embd.weight") == 0) return 0;
        fprintf(stderr, "Error: imatrix size %lld is different from tensor size %llu for %s\n",
                (long long)(e->ne0 * e->n_mat), (unsigned long long)want, p->src.name);
        return -1;
    }
    *qw = malloc(sizeof(float) * (size_t)want);
    if (!*qw) return -1;
    imat_weights(im, e, *qw);
    return 0;
}

/* ── Trellis tensors ─────────────────────────────────────────────────────── */

/* The calibration state of a run: H for a range of layers, and the LDLQ
 * environment of each input of the current layer. */
typedef struct {
    const TrhSource *src;
    float **h;                         /* [(l - l0) * TRH_PER_LAYER + i], or NULL */
    int l0, l1;                        /* the layers h holds */
    int env_layer;                     /* the layer env[] belongs to, -1 none */
    TrLdlqEnv env[TRH_PER_LAYER];
} TrCalib;

static void calib_free_h(TrCalib *c) {
    for (int k = 0; c->h && k < (c->l1 - c->l0) * TRH_PER_LAYER; k++) free(c->h[k]);
    free(c->h);
    c->h = NULL;
}

static void calib_free_env(TrCalib *c) {
    for (int i = 0; i < TRH_PER_LAYER; i++) tr_ldlq_env_free(&c->env[i]);
    c->env_layer = -1;
}

/* Layers per H pass: as many as a quarter of free RAM holds, at least one. */
static int layers_per_pass(const Config *cfg) {
    const long long free_ram = (long long)tn_get_free_ram();
    const size_t one = trh_bytes(cfg, 0, 1);
    long long n = one ? (free_ram / 4) / (long long)one : 1;
    if (n < 1) n = 1;
    return n > cfg->n_layers ? cfg->n_layers : (int)n;
}

/* The LDLQ environment of input i of layer l, measuring H when needed. */
static const TrLdlqEnv *calib_env(TrCalib *c, int l, int i, ThreadPool *tp) {
    if (c->env_layer != l) {
        calib_free_env(c);
        c->env_layer = l;
    }
    if (c->env[i].u) return &c->env[i];
    if (!c->h || l < c->l0 || l >= c->l1) {
        calib_free_h(c);
        const int n = layers_per_pass(c->src->cfg);
        c->l0 = l;
        c->l1 = l + n > c->src->cfg->n_layers ? c->src->cfg->n_layers : l + n;
        printf("\n[trellis] measuring H for layers %d-%d on %d chunks of %d tokens (%.1f GiB) ..\n",
               c->l0, c->l1 - 1, c->src->n_chunks, c->src->n_ctx,
               trh_bytes(c->src->cfg, c->l0, c->l1) / 1073741824.0);
        fflush(stdout);
        if (trh_collect(c->src, c->l0, c->l1, tp, &c->h) != TN_OK) {
            fprintf(stderr, "Error: measuring the calibration inputs failed\n");
            return NULL;
        }
    }
    float **slot = &c->h[(l - c->l0) * TRH_PER_LAYER + i];
    /* One sign seed per input, so the projections that share it share H's rotation. */
    const TernaryError e = tr_ldlq_env_init(&c->env[i], *slot, trh_input_width(c->src->cfg, i),
                                            0x7e115000u + (uint64_t)(l * TRH_PER_LAYER + i), tp);
    free(*slot);
    *slot = NULL;
    if (e != TN_OK) {
        fprintf(stderr, "Error: layer %d input %d: factoring H failed (%s)\n", l, i, tn_error_str(e));
        return NULL;
    }
    return &c->env[i];
}

/* f (d rows of n floats) as a DV_TRELLIS tensor at k bits into q. */
static int encode_trellis(const Plan *p, const float *f, int k, TrCalib *c, size_t index, void *q,
                          size_t q_bytes, ThreadPool *tp) {
    const int n = (int)p->src.dims[0], d = (int)p->src.dims[1];
    TrEncoded e;
    TernaryError er;
    int layer = -1;
    const int input = c->src ? trh_input_of(p->src.name, &layer) : -1;
    if (input >= 0) {
        const TrLdlqEnv *env = calib_env(c, layer, input, tp);
        if (!env) return -1;
        if (env->n != n) {
            fprintf(stderr, "Error: %s: %d columns, its input has %d\n", p->src.name, n, env->n);
            return -1;
        }
        er = tr_encode_ldlq(&e, f, d, k, env, tp);
    } else {
        er = tr_encode(&e, f, n, d, k, 0x7e110000u + (uint64_t)index, tp);
    }
    if (er != TN_OK) {
        fprintf(stderr, "Error: %s: trellis encoding failed (%s)\n", p->src.name, tn_error_str(er));
        return -1;
    }
    const int ok = tr_tensor_bytes(&e.m) == q_bytes;
    if (ok) tr_tensor_write(&e.m, q);
    tr_encoded_free(&e);
    return ok ? 0 : -1;
}

/* Rows of F32 a slab holds at most (64 MiB), so converting a K-quant
 * tensor needs bounded memory whatever its size (llama-quantize works in
 * slabs too).  A trellis tensor is encoded whole: its encoder reads every
 * row. */
#define SLAB_ELEMS ((size_t)16 << 20)

/* Rows per slab: whole experts of a 3-D tensor (each expert has its own
 * importance weights), else rows, at least one of either. */
static size_t slab_rows(const SrcTensor *s) {
    size_t row = (size_t)s->dims[0];
    size_t unit = s->dims[2] > 1 ? (size_t)s->dims[1] : 1;
    size_t units = SLAB_ELEMS / (row * unit);
    return (units ? units : 1) * unit;
}

/* Expands rows [r0, r0 + nr) of s to F32 in f and checks them.  0, or -1
 * with a message. */
static int slab_f32(const SrcTensor *s, size_t nrow, size_t r0, size_t nr, float *f) {
    size_t row_bytes = s->size_bytes / nrow, n = nr * (size_t)s->dims[0];
    if (gguf_dequant(f, (const char *)s->data + r0 * row_bytes, s->dtype, n) != 0) {
        fprintf(stderr, "Error: %s: no decoder for %s\n", s->name, gguf_type_name((GGUFType)s->dtype));
        return -1;
    }
    /* A NaN or Inf would quantize to an all-zero block without a word
     * (the release build skips the quantizers' asserts): refuse the tensor,
     * as llama-quantize refuses non-finite data. */
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(f[i])) {
            fprintf(stderr, "Error: %s: element %zu is not finite (%g); the source is damaged\n",
                    s->name, r0 * (size_t)s->dims[0] + i, (double)f[i]);
            return -1;
        }
    }
    return 0;
}

/* A K-quant (or legacy) tensor, a slab of rows at a time. */
static int convert_kquant(const Plan *p, const ImatSet *im, GgufWriter *w, ThreadPool *tp) {
    const SrcTensor *s = &p->src;
    size_t ne0 = (size_t)s->dims[0];
    size_t nrow = (size_t)(s->dims[1] * s->dims[2] * s->dims[3]);
    size_t per = slab_rows(s), out_row = kq_row_size(p->type, (int64_t)ne0);
    float *f = malloc(sizeof(float) * per * ne0), *qw = NULL;
    void *q = malloc(per * out_row);
    int rc = -1;
    if (!f || !q || out_row == 0) goto done;
    if (tensor_imatrix(im, p, &qw) != 0) goto done;
    for (size_t r0 = 0; r0 < nrow; r0 += per) {
        size_t nr = nrow - r0 < per ? nrow - r0 : per;
        if (slab_f32(s, nrow, r0, nr, f) != 0) goto done;
        /* A 3-D tensor's slab starts on an expert: its weights follow. */
        size_t expert = s->dims[2] > 1 ? r0 / (size_t)s->dims[1] : 0;
        KqTensorArgs a = { p->type, f, q, (int64_t)nr, (int64_t)ne0, (int64_t)s->dims[1],
                           qw ? qw + expert * ne0 : NULL };
        if (kq_quantize_tensor(&a, tp) != nr * out_row) goto done;
        if (gw_tensor_part(w, q, nr * out_row) != 0) goto done;
    }
    rc = 0;
done:
    free(f);
    free(q);
    free(qw);
    return rc;
}

/* A trellis tensor, whole. */
static int convert_trellis(const Plan *p, GgufWriter *w, ThreadPool *tp, TrCalib *calib,
                           size_t index) {
    const SrcTensor *s = &p->src;
    size_t nrow = (size_t)(s->dims[1] * s->dims[2] * s->dims[3]);
    size_t n = nrow * (size_t)s->dims[0];
    size_t out_bytes = out_bytes_of(p->type, p->n_dims, s->dims);
    float *f = malloc(sizeof(float) * n);
    void *q = malloc(out_bytes);
    int rc = -1;
    if (f && q && slab_f32(s, nrow, 0, nrow, f) == 0 &&
        encode_trellis(p, f, qmix_trellis_k(p->type), calib, index, q, out_bytes, tp) == 0)
        rc = gw_tensor_data(w, q, out_bytes);
    free(f);
    free(q);
    return rc;
}

/* Step 3 for one tensor whose type changes. */
static int convert(const RequantOptions *o, const Plan *p, const ImatSet *im, GgufWriter *w,
                   ThreadPool *tp, TrCalib *calib, size_t index) {
    const SrcTensor *s = &p->src;
    int quantized_src = s->dtype != GGUF_TYPE_F32 && s->dtype != GGUF_TYPE_F16 &&
                        s->dtype != GGUF_TYPE_BF16;
    if (quantized_src && !o->allow_requantize) {
        fprintf(stderr, "Error: requantizing from type %s is disabled (--allow-requantize)\n",
                gguf_type_name((GGUFType)s->dtype));
        return -1;
    }
    const int k = qmix_trellis_k(p->type);
    int rc = k ? convert_trellis(p, w, tp, calib, index) : convert_kquant(p, im, w, tp);
    if (rc == 0 && !o->quiet) {
        size_t out_bytes = out_bytes_of(p->type, p->n_dims, s->dims);
        if (k)
            printf("converting to TR%d .. size = %8.2f MiB -> %8.2f MiB\n", k,
                   s->size_bytes / 1048576.0, out_bytes / 1048576.0);
        else
            printf("converting to %s .. size = %8.2f MiB -> %8.2f MiB\n",
                   gguf_type_name((GGUFType)p->type), s->size_bytes / 1048576.0,
                   out_bytes / 1048576.0);
    }
    return rc;
}

static int write_tensors(const RequantOptions *o, const Plan *p, int n, const ImatSet *im,
                         GgufWriter *w, size_t *total_in, size_t *total_out) {
    int threads = o->threads > 0 ? o->threads : tn_get_optimal_thread_count();
    ThreadPool *tp = threads > 1 ? threadpool_create(threads) : NULL;
    TrCalib calib;
    memset(&calib, 0, sizeof(calib));
    calib.src = o->calib;
    calib.env_layer = -1;
    int rc = 0;
    for (int i = 0; i < n && rc == 0; i++) {
        if (!o->quiet)
            printf("[%4d/%4d] %-36s - [%5llu, %5llu, %5llu, %5llu], type = %6s, ", i + 1, n, p[i].src.name,
               (unsigned long long)p[i].src.dims[0], (unsigned long long)p[i].src.dims[1],
               (unsigned long long)p[i].src.dims[2], (unsigned long long)p[i].src.dims[3],
               gguf_type_name((GGUFType)p[i].src.dtype));
        *total_in += p[i].src.size_bytes;
        if (p[i].type == p[i].src.dtype) {
            if (!o->quiet) printf("size = %8.3f MiB\n", p[i].src.size_bytes / 1048576.0);
            rc = gw_tensor_data(w, p[i].src.data, p[i].src.size_bytes);
            *total_out += p[i].src.size_bytes;
        } else {
            rc = convert(o, &p[i], im, w, tp, &calib, (size_t)i);
            *total_out += out_bytes_of(p[i].type, p[i].n_dims, p[i].src.dims);
        }
    }
    calib_free_env(&calib);
    calib_free_h(&calib);
    if (tp) threadpool_destroy(tp);
    return rc;
}

int requant_run(const RequantOptions *o) {
    if (strcmp(o->in_path, o->out_path) == 0) {
        fprintf(stderr, "Error: input and output files are the same: %s\n", o->in_path);
        return 1;
    }
    SrcModel *m = NULL;
    if (src_model_open(&m, o->in_path) != TN_OK) return 1;
    ImatSet im;
    memset(&im, 0, sizeof(im));
    if (o->imatrix_path && imat_load(&im, o->imatrix_path) != 0) {
        src_model_close(m);
        return 1;
    }
    QmixState qs;
    memset(&qs, 0, sizeof(qs));
    qs.ftype = o->ftype;
    qs.pure = o->pure;
    qs.has_imatrix = o->imatrix_path != NULL;
    qs.ov = o->ov;
    qs.n_ov = o->n_ov;
    model_params(&qs, src_model_header(m));
    int n = 0, rc = 1;
    size_t tin = 0, tout = 0;
    GgufWriter w;
    Plan *p = make_plan(o, m, &qs, &n);
    if (p && gw_init(&w, o->out_path) == 0) {
        write_meta(&w, src_model_header(m), o, &im);
        int bad = 0;
        for (int i = 0; i < n && !bad; i++)
            bad = gw_tensor(&w, p[i].src.name, p[i].n_dims, p[i].src.dims, file_type_of(p[i].type),
                            p[i].type == p[i].src.dtype ? p[i].src.size_bytes
                                                        : out_bytes_of(p[i].type, p[i].n_dims,
                                                                       p[i].src.dims)) != 0;
        if (bad) {
            fprintf(stderr, "Error: a tensor's shape does not fit its type\n");
            w.failed = 1;
        } else if (gw_begin(&w) != 0 ||
                   write_tensors(o, p, n, o->imatrix_path ? &im : NULL, &w, &tin, &tout) != 0) {
            w.failed = 1;
        }
        rc = gw_finish(&w) == 0 ? 0 : 1;
        if (rc != 0) remove(o->out_path);
    }
    if (rc == 0 && !o->quiet) {
        printf("model size  = %8.2f MiB\nquant size  = %8.2f MiB\n", tin / 1048576.0, tout / 1048576.0);
        if (qs.n_fallback > 0)
            printf("WARNING: %d of %d tensor(s) required fallback quantization\n", qs.n_fallback, n);
    }
    free(p);
    imat_free(&im);
    src_model_close(m);
    return rc;
}
