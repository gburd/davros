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
 */
#include "quant/requant.h"
#include "core/gguf_quant.h"
#include "core/gguf_reader.h"
#include "quant/gguf_write.h"
#include "quant/imatrix.h"
#include "quant/kquant.h"
#include "quant/qsrc.h"
#include "threading/cpu_probe.h"
#include "threading/thread_pool.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define GGML_QNT_VERSION 2   /* llama.cpp ggml.h */

/* One output tensor: its source and the type it gets. */
typedef struct {
    QSrcTensor src;
    int type;
    uint32_t n_dims;   /* ggml_n_dims of the source shape */
} Plan;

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

/* Steps 1-2: the type of every tensor, sorted.  NULL on error. */
static Plan *make_plan(const RequantOptions *o, const QSrcModel *m, QmixState *qs, int *n_out) {
    int n = (int)qsrc_model_n_tensors(m);
    Plan *p = calloc((size_t)(n ? n : 1), sizeof(Plan));
    const char **names = calloc((size_t)(n ? n : 1), sizeof(char *));
    if (!p || !names) { free(p); free(names); return NULL; }
    for (int i = 0; i < n; i++) qsrc_model_tensor(m, (size_t)i, &p[i].src);
    qsort(p, (size_t)n, sizeof(Plan), cmp_plan);
    for (int i = 0; i < n; i++) names[i] = p[i].src.name;
    qmix_prepare(qs, names, n);
    free(names);
    for (int i = 0; i < n; i++) {
        p[i].n_dims = ggml_n_dims(p[i].src.dims);
        p[i].type = qmix_tensor_type(qs, p[i].src.name, (int)p[i].n_dims, (int64_t)p[i].src.dims[0],
                                     p[i].src.dtype);
        if (!o->imatrix_path && qmix_allows(p[i].src.name, (int)p[i].n_dims) &&
            qmix_requires_imatrix(p[i].src.name, p[i].type, o->ftype)) {
            fprintf(stderr, "Error: this file type needs an importance matrix (--imatrix): %s\n",
                    p[i].src.name);
            free(p);
            return NULL;
        }
    }
    *n_out = n;
    return p;
}

static void write_meta(GgufWriter *w, const GGUFHeader *h, const RequantOptions *o, const ImatSet *im) {
    for (uint64_t i = 0; i < h->n_meta; i++)
        if (!skip_key(h->meta[i].key, o->imatrix_path != NULL)) gw_kv_copy(w, &h->meta[i]);
    gw_kv_u32(w, "general.quantization_version", GGML_QNT_VERSION);
    gw_kv_u32(w, "general.file_type", (uint32_t)o->ftype);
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

/* Step 3 for one tensor whose type changes. */
static int convert(const RequantOptions *o, const Plan *p, const ImatSet *im, GgufWriter *w,
                   ThreadPool *tp) {
    const QSrcTensor *s = &p->src;
    int quantized_src = s->dtype != GGUF_TYPE_F32 && s->dtype != GGUF_TYPE_F16 &&
                        s->dtype != GGUF_TYPE_BF16;
    if (quantized_src && !o->allow_requantize) {
        fprintf(stderr, "Error: requantizing from type %s is disabled (--allow-requantize)\n",
                gguf_type_name((GGUFType)s->dtype));
        return -1;
    }
    size_t n = (size_t)(s->dims[0] * s->dims[1] * s->dims[2] * s->dims[3]);
    size_t out_bytes = gw_tensor_bytes(p->type, p->n_dims, s->dims);
    float *f = malloc(sizeof(float) * n), *qw = NULL;
    void *q = malloc(out_bytes);
    int rc = -1;
    if (!f || !q) goto done;
    if (gguf_dequant(f, s->data, s->dtype, n) != 0) {
        fprintf(stderr, "Error: %s: no decoder for %s\n", s->name, gguf_type_name((GGUFType)s->dtype));
        goto done;
    }
    /* A NaN or Inf would quantize to an all-zero block without a word
     * (the release build skips the quantizers' asserts): refuse the tensor,
     * as llama-quantize refuses non-finite data. */
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(f[i])) {
            fprintf(stderr, "Error: %s: element %zu is not finite (%g); the source is damaged\n",
                    s->name, i, (double)f[i]);
            goto done;
        }
    }
    if (tensor_imatrix(im, p, &qw) != 0) goto done;
    KqTensorArgs a = { p->type, f, q, (int64_t)(n / s->dims[0]), (int64_t)s->dims[0],
                       (int64_t)s->dims[1], qw };
    if (kq_quantize_tensor(&a, tp) != out_bytes) goto done;
    rc = gw_tensor_data(w, q, out_bytes);
    printf("converting to %s .. size = %8.2f MiB -> %8.2f MiB\n", gguf_type_name((GGUFType)p->type),
           s->size_bytes / 1048576.0, out_bytes / 1048576.0);
done:
    free(f);
    free(q);
    free(qw);
    return rc;
}

static int write_tensors(const RequantOptions *o, const Plan *p, int n, const ImatSet *im,
                         GgufWriter *w, size_t *total_in, size_t *total_out) {
    int threads = o->threads > 0 ? o->threads : tn_get_optimal_thread_count();
    ThreadPool *tp = threads > 1 ? threadpool_create(threads) : NULL;
    int rc = 0;
    for (int i = 0; i < n && rc == 0; i++) {
        printf("[%4d/%4d] %-36s - [%5llu, %5llu, %5llu, %5llu], type = %6s, ", i + 1, n, p[i].src.name,
               (unsigned long long)p[i].src.dims[0], (unsigned long long)p[i].src.dims[1],
               (unsigned long long)p[i].src.dims[2], (unsigned long long)p[i].src.dims[3],
               gguf_type_name((GGUFType)p[i].src.dtype));
        *total_in += p[i].src.size_bytes;
        if (p[i].type == p[i].src.dtype) {
            printf("size = %8.3f MiB\n", p[i].src.size_bytes / 1048576.0);
            rc = gw_tensor_data(w, p[i].src.data, p[i].src.size_bytes);
            *total_out += p[i].src.size_bytes;
        } else {
            rc = convert(o, &p[i], im, w, tp);
            *total_out += gw_tensor_bytes(p[i].type, p[i].n_dims, p[i].src.dims);
        }
    }
    if (tp) threadpool_destroy(tp);
    return rc;
}

int requant_run(const RequantOptions *o) {
    if (strcmp(o->in_path, o->out_path) == 0) {
        fprintf(stderr, "Error: input and output files are the same: %s\n", o->in_path);
        return 1;
    }
    QSrcModel *m = NULL;
    if (qsrc_model_open(&m, o->in_path) != TN_OK) return 1;
    ImatSet im;
    memset(&im, 0, sizeof(im));
    if (o->imatrix_path && imat_load(&im, o->imatrix_path) != 0) {
        qsrc_model_close(m);
        return 1;
    }
    QmixState qs;
    memset(&qs, 0, sizeof(qs));
    qs.ftype = o->ftype;
    qs.pure = o->pure;
    qs.has_imatrix = o->imatrix_path != NULL;
    qs.ov = o->ov;
    qs.n_ov = o->n_ov;
    model_params(&qs, qsrc_model_header(m));
    int n = 0, rc = 1;
    size_t tin = 0, tout = 0;
    GgufWriter w;
    Plan *p = make_plan(o, m, &qs, &n);
    if (p && gw_init(&w, o->out_path) == 0) {
        write_meta(&w, qsrc_model_header(m), o, &im);
        int bad = 0;
        for (int i = 0; i < n && !bad; i++)
            bad = gw_tensor(&w, p[i].src.name, p[i].n_dims, p[i].src.dims, p[i].type,
                            p[i].type == p[i].src.dtype ? p[i].src.size_bytes : 0) != 0;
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
    if (rc == 0) {
        printf("model size  = %8.2f MiB\nquant size  = %8.2f MiB\n", tin / 1048576.0, tout / 1048576.0);
        if (qs.n_fallback > 0)
            printf("WARNING: %d of %d tensor(s) required fallback quantization\n", qs.n_fallback, n);
    }
    free(p);
    imat_free(&im);
    qsrc_model_close(m);
    return rc;
}
