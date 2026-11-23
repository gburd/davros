/*
 * quant/gguf_write.c: see quant/gguf_write.h.  The layout follows llama.cpp's
 * gguf_write_out (ggml/src/gguf.cpp): magic, version 3, tensor count, kv
 * count, the kv pairs, the tensor infos (name, n_dims, dims, type, offset),
 * zero padding to the alignment, then each tensor's bytes padded to the
 * alignment.  Offsets are the running sum of padded sizes.
 */
#include "quant/gguf_write.h"
#include "quant/kquant.h"

#include <stdlib.h>
#include <string.h>

int gw_init(GgufWriter *w, const char *path) {
    memset(w, 0, sizeof(*w));
    w->alignment = GGUF_DEFAULT_ALIGNMENT;
    w->f = fopen(path, "wb");
    if (!w->f) {
        fprintf(stderr, "Error: cannot create %s\n", path);
        return -1;
    }
    return 0;
}

static void kv_put(GgufWriter *w, const void *p, size_t n) {
    if (w->failed) return;
    if (w->kv_len + n > w->kv_cap) {
        size_t cap = w->kv_cap ? w->kv_cap * 2 : 4096;
        while (cap < w->kv_len + n) cap *= 2;
        unsigned char *nk = realloc(w->kv, cap);
        if (!nk) { w->failed = 1; return; }
        w->kv = nk;
        w->kv_cap = cap;
    }
    memcpy(w->kv + w->kv_len, p, n);
    w->kv_len += n;
}

static void kv_u32(GgufWriter *w, uint32_t v) { kv_put(w, &v, 4); }
static void kv_u64(GgufWriter *w, uint64_t v) { kv_put(w, &v, 8); }
static void kv_strn(GgufWriter *w, const char *s, uint64_t n) { kv_u64(w, n); kv_put(w, s, (size_t)n); }

static void kv_key(GgufWriter *w, const char *key, uint32_t type) {
    kv_strn(w, key, strlen(key));
    kv_u32(w, type);
    w->n_kv++;
}

/* A general.alignment the writer is given becomes the layout it writes, so
 * the file declares the alignment its offsets use.  Must come before the
 * first gw_tensor (offsets are computed there). */
static void take_alignment(GgufWriter *w, const char *key, uint32_t v) {
    if (strcmp(key, "general.alignment") == 0 && v > 0 && (v & (v - 1)) == 0 && w->n_t == 0)
        w->alignment = v;
}

void gw_kv_u32(GgufWriter *w, const char *key, uint32_t v) {
    take_alignment(w, key, v);
    kv_key(w, key, GGUF_VAL_UINT32);
    kv_u32(w, v);
}

void gw_kv_i32(GgufWriter *w, const char *key, int32_t v) {
    kv_key(w, key, GGUF_VAL_INT32);
    kv_put(w, &v, 4);
}

void gw_kv_u64(GgufWriter *w, const char *key, uint64_t v) {
    kv_key(w, key, GGUF_VAL_UINT64);
    kv_u64(w, v);
}

void gw_kv_f32(GgufWriter *w, const char *key, float v) {
    kv_key(w, key, GGUF_VAL_FLOAT32);
    kv_put(w, &v, 4);
}

void gw_kv_str(GgufWriter *w, const char *key, const char *v) {
    kv_key(w, key, GGUF_VAL_STRING);
    kv_strn(w, v, strlen(v));
}

void gw_kv_str_array(GgufWriter *w, const char *key, const char *const *v, int n) {
    kv_key(w, key, GGUF_VAL_ARRAY);
    kv_u32(w, GGUF_VAL_STRING);
    kv_u64(w, (uint64_t)n);
    for (int i = 0; i < n; i++) kv_strn(w, v[i], strlen(v[i]));
}

static size_t scalar_bytes(GGUFValType t) {
    switch (t) {
    case GGUF_VAL_UINT8: case GGUF_VAL_INT8: case GGUF_VAL_BOOL: return 1;
    case GGUF_VAL_UINT16: case GGUF_VAL_INT16: return 2;
    case GGUF_VAL_UINT32: case GGUF_VAL_INT32: case GGUF_VAL_FLOAT32: return 4;
    case GGUF_VAL_UINT64: case GGUF_VAL_INT64: case GGUF_VAL_FLOAT64: return 8;
    default: return 0;
    }
}

/* The bytes of a source array: scalars are packed; strings are
 * [u64 len][bytes] each and were bounds-checked by gguf_read_header. */
static size_t array_bytes(const GGUFMeta *m) {
    size_t s = scalar_bytes(m->val.array.elem_type);
    if (s) return s * (size_t)m->val.array.count;
    const unsigned char *p = m->val.array.data;
    size_t n = 0;
    for (uint64_t i = 0; i < m->val.array.count; i++) {
        uint64_t len;
        memcpy(&len, p + n, 8);
        n += 8 + (size_t)len;
    }
    return n;
}

void gw_kv_copy(GgufWriter *w, const GGUFMeta *m) {
    if (m->val_type == GGUF_VAL_UINT32) take_alignment(w, m->key, m->val.u32);
    kv_key(w, m->key, (uint32_t)m->val_type);
    if (m->val_type == GGUF_VAL_STRING) {
        kv_strn(w, m->val.string.str, m->val.string.len);
    } else if (m->val_type == GGUF_VAL_ARRAY) {
        kv_u32(w, (uint32_t)m->val.array.elem_type);
        kv_u64(w, m->val.array.count);
        kv_put(w, m->val.array.data, array_bytes(m));
    } else {
        kv_put(w, &m->val, scalar_bytes(m->val_type));
    }
}

size_t gw_header_bytes(const GGUFHeader *h, int extra_kv_bytes) {
    size_t n = 24 + (size_t)extra_kv_bytes;
    for (uint64_t i = 0; i < h->n_meta; i++) {
        const GGUFMeta *m = &h->meta[i];
        n += 8 + strlen(m->key) + 4;
        if (m->val_type == GGUF_VAL_STRING) n += 8 + (size_t)m->val.string.len;
        else if (m->val_type == GGUF_VAL_ARRAY) n += 12 + array_bytes(m);
        else n += scalar_bytes(m->val_type);
    }
    for (uint64_t i = 0; i < h->n_tensors; i++)
        n += 8 + strlen(h->tensors[i].name) + 4 + 8 * h->tensors[i].n_dims + 12;
    /* The header's padding and each tensor's, at most one alignment unit. */
    return n + GGUF_DEFAULT_ALIGNMENT * ((size_t)h->n_tensors + 1);
}

size_t gw_tensor_bytes(int type, uint32_t n_dims, const uint64_t *dims) {
    if (n_dims < 1 || n_dims > 4) return 0;
    size_t row = kq_row_size(type, (int64_t)dims[0]);
    size_t rows = 1;
    for (uint32_t i = 1; i < n_dims; i++) rows *= (size_t)dims[i];
    return row * rows;
}

static size_t pad_to(size_t n, size_t a) { return (n + a - 1) / a * a; }

int gw_tensor(GgufWriter *w, const char *name, uint32_t n_dims, const uint64_t *dims, int type,
              size_t size) {
    if (size == 0) size = gw_tensor_bytes(type, n_dims, dims);
    if (size == 0) return -1;
    if (w->n_t == w->cap_t) {
        int cap = w->cap_t ? w->cap_t * 2 : 64;
        GwTensor *nt = realloc(w->t, sizeof(GwTensor) * (size_t)cap);
        if (!nt) { w->failed = 1; return -1; }
        w->t = nt;
        w->cap_t = cap;
    }
    GwTensor *t = &w->t[w->n_t];
    memset(t, 0, sizeof(*t));
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->n_dims = n_dims;
    memcpy(t->dims, dims, sizeof(uint64_t) * n_dims);
    t->type = type;
    t->size = size;
    t->offset = w->n_t ? w->t[w->n_t - 1].offset + pad_to(w->t[w->n_t - 1].size, w->alignment) : 0;
    w->n_t++;
    return 0;
}

static void out(GgufWriter *w, const void *p, size_t n) {
    if (!w->failed && fwrite(p, 1, n, w->f) != n) w->failed = 1;
}

static void out_zeros(GgufWriter *w, size_t n) {
    static const unsigned char z[64];
    while (n) {
        size_t k = n < sizeof(z) ? n : sizeof(z);
        out(w, z, k);
        n -= k;
    }
}

int gw_begin(GgufWriter *w) {
    uint32_t version = 3;
    uint64_t nt = (uint64_t)w->n_t;
    out(w, "GGUF", 4);
    out(w, &version, 4);
    out(w, &nt, 8);
    out(w, &w->n_kv, 8);
    out(w, w->kv, w->kv_len);
    size_t written = 24 + w->kv_len;
    for (int i = 0; i < w->n_t; i++) {
        const GwTensor *t = &w->t[i];
        uint64_t len = strlen(t->name);
        uint32_t type = (uint32_t)t->type;
        out(w, &len, 8);
        out(w, t->name, (size_t)len);
        out(w, &t->n_dims, 4);
        out(w, t->dims, 8 * (size_t)t->n_dims);
        out(w, &type, 4);
        out(w, &t->offset, 8);
        written += 8 + (size_t)len + 4 + 8 * t->n_dims + 4 + 8;
    }
    out_zeros(w, pad_to(written, w->alignment) - written);
    return w->failed ? -1 : 0;
}

int gw_tensor_part(GgufWriter *w, const void *data, size_t n) {
    if (w->next >= w->n_t || n > w->t[w->next].size - w->cur) {
        w->failed = 1;
        return -1;
    }
    out(w, data, n);
    w->cur += n;
    if (w->cur == w->t[w->next].size) {
        out_zeros(w, pad_to(w->cur, w->alignment) - w->cur);
        w->cur = 0;
        w->next++;
    }
    return w->failed ? -1 : 0;
}

int gw_tensor_data(GgufWriter *w, const void *data, size_t n) {
    if (w->next >= w->n_t || w->cur != 0 || n != w->t[w->next].size) {
        w->failed = 1;
        return -1;
    }
    return gw_tensor_part(w, data, n);
}

int gw_finish(GgufWriter *w) {
    int bad = w->failed || w->next != w->n_t;
    if (w->f && fclose(w->f) != 0) bad = 1;
    w->f = NULL;
    free(w->kv);
    free(w->t);
    w->kv = NULL;
    w->t = NULL;
    if (bad) fprintf(stderr, "Error: writing the GGUF file failed (disk full?)\n");
    return bad ? -1 : 0;
}
