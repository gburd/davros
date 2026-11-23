/*
 * quant/imatrix.c: see quant/imatrix.h.  The file formats follow llama.cpp
 * at 7d7f028: IMatrixCollector::save_imatrix (tools/imatrix/imatrix.cpp),
 * common_imatrix_load and common_imatrix_load_legacy
 * (common/imatrix-loader.cpp), and llama-quantize's load_imatrix
 * normalization (tools/quantize/quantize.cpp).
 */
#include "quant/imatrix.h"
#include "core/gguf_reader.h"
#include "memory/mapped_file.h"
#include "quant/gguf_write.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

ImatEntry *imat_find(const ImatSet *s, const char *name) {
    for (int i = 0; i < s->n; i++)
        if (strcmp(s->e[i].name, name) == 0) return &s->e[i];
    return NULL;
}

ImatEntry *imat_get(ImatSet *s, const char *name, int64_t ne0, int n_mat) {
    ImatEntry *e = imat_find(s, name);
    if (e) return e->ne0 == ne0 && e->n_mat == n_mat ? e : NULL;
    if (ne0 <= 0 || n_mat <= 0) return NULL;
    if (s->n == s->cap) {
        int cap = s->cap ? s->cap * 2 : 64;
        ImatEntry *ne = realloc(s->e, sizeof(ImatEntry) * (size_t)cap);
        if (!ne) return NULL;
        s->e = ne;
        s->cap = cap;
    }
    e = &s->e[s->n];
    memset(e, 0, sizeof(*e));
    size_t nv = (size_t)ne0 * (size_t)n_mat;
    e->name = strdup(name);
    e->in_sum2 = calloc(nv, sizeof(float));
    e->in_sum = calloc(nv, sizeof(float));
    e->counts = calloc((size_t)n_mat, sizeof(int64_t));
    if (!e->name || !e->in_sum2 || !e->in_sum || !e->counts) {
        free(e->name);
        free(e->in_sum2);
        free(e->in_sum);
        free(e->counts);
        return NULL;
    }
    e->ne0 = ne0;
    e->n_mat = n_mat;
    s->n++;
    return e;
}

void imat_free(ImatSet *s) {
    for (int i = 0; i < s->n; i++) {
        free(s->e[i].name);
        free(s->e[i].in_sum2);
        free(s->e[i].in_sum);
        free(s->e[i].counts);
    }
    for (int i = 0; i < s->n_datasets; i++) free(s->datasets[i]);
    free(s->datasets);
    free(s->e);
    memset(s, 0, sizeof(*s));
}

static int add_dataset(ImatSet *s, const char *p, size_t n) {
    char **nd = realloc(s->datasets, sizeof(char *) * (size_t)(s->n_datasets + 1));
    if (!nd) return -1;
    s->datasets = nd;
    char *d = malloc(n + 1);
    if (!d) return -1;
    memcpy(d, p, n);
    d[n] = '\0';
    s->datasets[s->n_datasets++] = d;
    return 0;
}

/* ── .dat (legacy) ─────────────────────────────────────────────────────── */

/* A bounded reader over the file's bytes. */
typedef struct { const unsigned char *p, *end; } Rd;

static int rd(Rd *r, void *out, size_t n) {
    if ((size_t)(r->end - r->p) < n) return -1;
    memcpy(out, r->p, n);
    r->p += n;
    return 0;
}

/* One entry: [i32 len][name][i32 ncall][i32 nval][nval floats]. */
static int load_dat_entry(ImatSet *s, Rd *r) {
    int32_t len, ncall, nval;
    if (rd(r, &len, 4) || len <= 0 || len >= GGUF_MAX_KEY_LEN) return -1;
    char name[GGUF_MAX_KEY_LEN];
    if (rd(r, name, (size_t)len)) return -1;
    name[len] = '\0';
    if (rd(r, &ncall, 4) || rd(r, &nval, 4) || nval < 1 || ncall < 0) return -1;
    ImatEntry *e = imat_get(s, name, nval, 1);
    if (!e || rd(r, e->in_sum2, sizeof(float) * (size_t)nval)) return -1;
    free(e->in_sum);
    e->in_sum = NULL;
    e->counts[0] = ncall;
    return 0;
}

static int load_dat(ImatSet *s, const unsigned char *buf, size_t size, const char *path) {
    Rd r = { buf, buf + size };
    int32_t n_entries;
    if (rd(&r, &n_entries, 4) || n_entries < 1) {
        fprintf(stderr, "Error: %s: no imatrix data\n", path);
        return -1;
    }
    for (int i = 0; i < n_entries; i++)
        if (load_dat_entry(s, &r) != 0) {
            fprintf(stderr, "Error: %s: imatrix entry %d is malformed\n", path, i + 1);
            return -1;
        }
    /* The trailing chunk count and dataset name are optional. */
    int32_t n_calls, len;
    if (rd(&r, &n_calls, 4) == 0) {
        s->chunk_count = n_calls;
        if (rd(&r, &len, 4) == 0 && len > 0 && (size_t)(r.end - r.p) >= (size_t)len)
            if (add_dataset(s, (const char *)r.p, (size_t)len) != 0) return -1;
    }
    s->legacy = 1;
    return 0;
}

/* ── GGUF ──────────────────────────────────────────────────────────────── */

/* The F32 tensor `base` + suffix, or NULL. */
static const GGUFTensor *find_part(const GGUFHeader *h, const char *base, size_t blen, const char *suf) {
    char name[GGUF_MAX_KEY_LEN];
    if (blen + strlen(suf) >= sizeof(name)) return NULL;
    memcpy(name, base, blen);
    strcpy(name + blen, suf);
    const GGUFTensor *t = gguf_find_tensor(h, name);
    return t && t->type == GGUF_TYPE_F32 && t->data ? t : NULL;
}

static uint64_t n_elems(const GGUFTensor *t) {
    uint64_t n = 1;
    for (uint32_t d = 0; d < t->n_dims; d++) n *= t->dims[d];
    return n;
}

static int load_gguf_entry(ImatSet *s, const GGUFHeader *h, const GGUFTensor *t2, size_t blen) {
    const GGUFTensor *tc = find_part(h, t2->name, blen, ".counts");
    const GGUFTensor *ts = find_part(h, t2->name, blen, ".in_sum");
    uint64_t nval = n_elems(t2), nmat = tc ? n_elems(tc) : 0;
    if (t2->type != GGUF_TYPE_F32 || !tc || nmat == 0 || nval % nmat != 0 || nmat > INT32_MAX ||
        (ts && n_elems(ts) != nval)) {
        fprintf(stderr, "Error: imatrix: mismatched sums and counts for %.*s\n", (int)blen, t2->name);
        return -1;
    }
    char name[GGUF_MAX_KEY_LEN];
    memcpy(name, t2->name, blen);
    name[blen] = '\0';
    ImatEntry *e = imat_get(s, name, (int64_t)(nval / nmat), (int)nmat);
    if (!e) return -1;
    memcpy(e->in_sum2, t2->data, sizeof(float) * (size_t)nval);
    const float *c = (const float *)tc->data;
    for (uint64_t j = 0; j < nmat; j++) {
        if (!isfinite(c[j]) || c[j] < 0 || c[j] > 9.0e18f) {
            fprintf(stderr, "Error: imatrix: count %g of %s is not a row count\n", (double)c[j], name);
            return -1;
        }
        e->counts[j] = llroundf(c[j]);
    }
    if (ts) {
        memcpy(e->in_sum, ts->data, sizeof(float) * (size_t)nval);
    } else {
        free(e->in_sum);
        e->in_sum = NULL;
    }
    return 0;
}

static int load_gguf(ImatSet *s, const GGUFHeader *h, const char *path) {
    const char *suf = ".in_sum2";
    size_t sl = strlen(suf);
    for (uint64_t i = 0; i < h->n_tensors; i++) {
        const GGUFTensor *t = &h->tensors[i];
        size_t len = strlen(t->name);
        if (len <= sl || strcmp(t->name + len - sl, suf) != 0) continue;
        if (!t->data || load_gguf_entry(s, h, t, len - sl) != 0) return -1;
    }
    if (s->n == 0) {
        fprintf(stderr, "Error: %s: no imatrix data\n", path);
        return -1;
    }
    s->chunk_count = (int)gguf_meta_u32(h, "imatrix.chunk_count", 0);
    s->chunk_size = (int)gguf_meta_u32(h, "imatrix.chunk_size", 0);
    GGUFValType et;
    const unsigned char *p = gguf_meta_array_data(h, "imatrix.datasets", &et);
    uint64_t nd = gguf_meta_array_count(h, "imatrix.datasets");
    for (uint64_t i = 0; p && et == GGUF_VAL_STRING && i < nd; i++) {
        uint64_t len;
        memcpy(&len, p, 8);
        if (add_dataset(s, (const char *)p + 8, (size_t)len) != 0) return -1;
        p += 8 + len;
    }
    /* llama-quantize refuses a GGUF imatrix without its metadata. */
    if (!gguf_meta_find(h, "imatrix.datasets") || !gguf_meta_find(h, "imatrix.chunk_count") ||
        !gguf_meta_find(h, "imatrix.chunk_size")) {
        fprintf(stderr, "Error: %s: missing imatrix metadata\n", path);
        return -1;
    }
    return 0;
}

int imat_load(ImatSet *s, const char *path) {
    memset(s, 0, sizeof(*s));
    MappedFile mf;
    if (mapped_file_open(&mf, path) != TN_OK) {
        fprintf(stderr, "Error: cannot open imatrix %s\n", path);
        return -1;
    }
    int rc;
    if (mf.size >= 4 && gguf_magic_ok(mf.data)) {
        GGUFHeader *h = calloc(1, sizeof(*h));
        rc = !h || gguf_read_header(h, mf.data, mf.size) != TN_OK ? -1 : load_gguf(s, h, path);
        if (h) gguf_header_free(h);
        free(h);
        if (rc != 0 && s->n == 0) fprintf(stderr, "Error: %s is not an imatrix file\n", path);
    } else {
        rc = load_dat(s, mf.data, mf.size, path);
    }
    mapped_file_close(&mf);
    for (int i = 0; rc == 0 && i < s->n; i++)
        for (int64_t j = 0; j < s->e[i].ne0 * s->e[i].n_mat; j++)
            /* Sums of squares: a negative one is as damaged as a NaN. */
            if (!isfinite(s->e[i].in_sum2[j]) || s->e[i].in_sum2[j] < 0) {
                fprintf(stderr, "Error: %s: non-finite or negative value in %s\n", path,
                        s->e[i].name);
                rc = -1;
                break;
            }
    if (rc != 0) imat_free(s);
    return rc;
}

void imat_weights(const ImatSet *s, const ImatEntry *e, float *out) {
    for (int m = 0; m < e->n_mat; m++) {
        const float *src = e->in_sum2 + (size_t)m * (size_t)e->ne0;
        float *dst = out + (size_t)m * (size_t)e->ne0;
        if (s->legacy) {
            int64_t ncall = e->counts[0];
            for (int64_t i = 0; i < e->ne0; i++) dst[i] = ncall > 0 ? src[i] / (float)ncall : src[i];
        } else {
            float count = (float)e->counts[m];
            for (int64_t i = 0; i < e->ne0; i++) dst[i] = count > 0.0f ? src[i] / count : 1;
        }
    }
}

static int cmp_entry(const void *a, const void *b) {
    return strcmp((*(const ImatEntry *const *)a)->name, (*(const ImatEntry *const *)b)->name);
}

/* llama.cpp's ggml_n_dims: trailing dims of 1 are not written. */
static uint32_t dims2(uint64_t *d, uint64_t a, uint64_t b) {
    d[0] = a;
    d[1] = b;
    return b > 1 ? 2 : 1;
}

int imat_save(const ImatSet *s, const char *path) {
    const ImatEntry **order = malloc(sizeof(*order) * (size_t)(s->n ? s->n : 1));
    if (!order) return -1;
    for (int i = 0; i < s->n; i++) order[i] = &s->e[i];
    qsort(order, (size_t)s->n, sizeof(*order), cmp_entry);   /* llama.cpp sorts by name */
    GgufWriter w;
    if (gw_init(&w, path) != 0) {
        free(order);
        return -1;
    }
    gw_kv_str(&w, "general.type", "imatrix");
    gw_kv_str_array(&w, "imatrix.datasets", (const char *const *)s->datasets, s->n_datasets);
    gw_kv_u32(&w, "imatrix.chunk_count", (uint32_t)s->chunk_count);
    gw_kv_u32(&w, "imatrix.chunk_size", (uint32_t)s->chunk_size);
    char name[GGUF_MAX_KEY_LEN + 16];
    uint64_t d[2];
    for (int i = 0; i < s->n; i++) {
        const ImatEntry *e = order[i];
        snprintf(name, sizeof(name), "%s.in_sum2", e->name);
        gw_tensor(&w, name, dims2(d, (uint64_t)e->ne0, (uint64_t)e->n_mat), d, GGUF_TYPE_F32, 0);
        snprintf(name, sizeof(name), "%s.counts", e->name);
        gw_tensor(&w, name, dims2(d, 1, (uint64_t)e->n_mat), d, GGUF_TYPE_F32, 0);
        if (e->in_sum) {
            snprintf(name, sizeof(name), "%s.in_sum", e->name);
            gw_tensor(&w, name, dims2(d, (uint64_t)e->ne0, (uint64_t)e->n_mat), d, GGUF_TYPE_F32, 0);
        }
    }
    gw_begin(&w);
    for (int i = 0; i < s->n; i++) {
        const ImatEntry *e = order[i];
        size_t nv = (size_t)e->ne0 * (size_t)e->n_mat;
        float *c = malloc(sizeof(float) * (size_t)e->n_mat);
        if (!c) { w.failed = 1; break; }
        for (int m = 0; m < e->n_mat; m++) c[m] = (float)e->counts[m];
        gw_tensor_data(&w, e->in_sum2, nv * sizeof(float));
        gw_tensor_data(&w, c, (size_t)e->n_mat * sizeof(float));
        if (e->in_sum) gw_tensor_data(&w, e->in_sum, nv * sizeof(float));
        free(c);
    }
    free(order);
    return gw_finish(&w);
}
