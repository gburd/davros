/*
 * core/safetensors.c: see core/safetensors.h.
 */
#include "core/safetensors.h"
#include "core/gguf_reader.h"
#include "api/json_value.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* "F32"/"F16"/"BF16" -> GGUFType, element size in *esz; -1 for any other. */
static int st_dtype(const char *s, size_t *esz) {
    if (strcmp(s, "F32") == 0) {
        *esz = 4;
        return GGUF_TYPE_F32;
    }
    if (strcmp(s, "F16") == 0) {
        *esz = 2;
        return GGUF_TYPE_F16;
    }
    if (strcmp(s, "BF16") == 0) {
        *esz = 2;
        return GGUF_TYPE_BF16;
    }
    /* GPT-OSS's MXFP4 expert blocks and scales; core/hf_config.c accepts
     * them only there. */
    if (strcmp(s, "U8") == 0) {
        *esz = 1;
        return GGUF_TYPE_I8;
    }
    /* Integer buffers (BERT's embeddings.position_ids): parsed so the
     * header is checked, never loaded (core/hf_config.c drops or refuses
     * them by name). */
    if (strcmp(s, "I64") == 0) {
        *esz = 8;
        return GGUF_TYPE_I64;
    }
    /* FP8 checkpoints' E4M3 weights; core/hf_config.c converts them with
     * their weight_scale(_inv). */
    if (strcmp(s, "F8_E4M3") == 0) {
        *esz = 1;
        return ST_DTYPE_F8_E4M3;
    }
    /* AWQ and GPTQ packed int4/int8 weights, zero points and g_idx;
     * core/hf_config.c reads them only with a quantization_config. */
    if (strcmp(s, "I32") == 0) {
        *esz = 4;
        return GGUF_TYPE_I32;
    }
    return -1;
}

/* A JSON number that is a non-negative integer below 2^63, into *out. */
static int st_uint(const JsonValue *v, uint64_t *out) {
    if (!v || v->type != JV_NUM || v->len == 0 || v->len > 19) return 0;
    uint64_t x = 0;
    for (size_t i = 0; i < v->len; i++) {
        char c = v->s[i];
        if (c < '0' || c > '9') return 0;
        x = x * 10 + (uint64_t)(c - '0');
    }
    *out = x;
    return 1;
}

/* One header member (name -> {dtype, shape, data_offsets}) into *e, against
 * a data region of data_size bytes at data. 0 and a message on refusal. */
static int st_entry(StEntry *e, const char *name, const JsonValue *v, const uint8_t *data,
                    size_t data_size, const char *label) {
    memset(e, 0, sizeof(*e));
    if (strlen(name) >= ST_MAX_NAME) {
        fprintf(stderr, "[safetensors] %s: tensor name longer than %d bytes\n", label,
                ST_MAX_NAME - 1);
        return 0;
    }
    snprintf(e->name, sizeof(e->name), "%s", name);
    const JsonValue *dt = json_value_get(v, "dtype");
    const JsonValue *sh = json_value_get(v, "shape");
    const JsonValue *of = json_value_get(v, "data_offsets");
    if (!dt || dt->type != JV_STR || !sh || sh->type != JV_ARR || !of || of->type != JV_ARR ||
        of->n != 2) {
        fprintf(stderr, "[safetensors] %s: tensor '%s' needs dtype, shape and two data_offsets\n",
                label, name);
        return 0;
    }
    size_t esz = 0;
    e->dtype = st_dtype(dt->s, &esz);
    if (e->dtype < 0) {
        fprintf(stderr,
                "[safetensors] %s: tensor '%s' has dtype %s; davros reads F32, F16 and "
                "BF16 safetensors (U8 only as MXFP4 blocks, I32 only as AWQ/GPTQ packed "
                "weights, F8_E4M3 only with a weight scale, I64 only as BERT's position "
                "ids)\n",
                label, name, dt->s);
        return 0;
    }
    if (sh->n > ST_MAX_DIMS) {
        fprintf(stderr, "[safetensors] %s: tensor '%s' has %d dims (at most %d)\n", label, name,
                sh->n, ST_MAX_DIMS);
        return 0;
    }
    /* Step: the element count, checked against overflow at every factor. */
    uint64_t elems = 1;
    e->n_dims = sh->n;
    for (int i = 0; i < sh->n; i++) {
        uint64_t d;
        if (!st_uint(&sh->v[i], &d) || (d && elems > UINT64_MAX / d)) {
            fprintf(stderr, "[safetensors] %s: tensor '%s' has a bad or overflowing shape\n", label,
                    name);
            return 0;
        }
        e->shape[i] = d;
        elems *= d;
    }
    uint64_t lo, hi;
    if (elems > UINT64_MAX / esz || !st_uint(&of->v[0], &lo) || !st_uint(&of->v[1], &hi) ||
        lo > hi || hi > data_size || hi - lo != elems * esz) {
        fprintf(stderr,
                "[safetensors] %s: tensor '%s' byte range does not match its shape or "
                "lies outside the file\n",
                label, name);
        return 0;
    }
    e->data = data + lo;
    e->size_bytes = (size_t)(hi - lo);
    return 1;
}

TernaryError st_parse(StFile *f, const void *buf, size_t size, const char *label) {
    f->e = NULL;
    f->n = 0;
    const uint8_t *b = (const uint8_t *)buf;
    if (size < 8) {
        fprintf(stderr, "[safetensors] %s: shorter than the 8-byte header length\n", label);
        return TN_ERR_INVALID_WEIGHTS;
    }
    uint64_t hlen = 0;
    for (int i = 7; i >= 0; i--) hlen = hlen << 8 | b[i];
    if (hlen < 2 || hlen > ST_MAX_HEADER || hlen > size - 8) {
        fprintf(stderr, "[safetensors] %s: header length %llu is out of range\n", label,
                (unsigned long long)hlen);
        return TN_ERR_INVALID_WEIGHTS;
    }
    char err[160] = "";
    JsonValue *root = json_value_parse((const char *)b + 8, (size_t)hlen, NULL, err, sizeof(err));
    if (!root || root->type != JV_OBJ) {
        fprintf(stderr, "[safetensors] %s: header is not a JSON object%s%s\n", label,
                err[0] ? ": " : "", err);
        json_value_free(root);
        return TN_ERR_INVALID_WEIGHTS;
    }
    const uint8_t *data = b + 8 + hlen;
    size_t data_size = size - 8 - (size_t)hlen;
    f->e = (StEntry *)calloc(root->n ? (size_t)root->n : 1, sizeof(StEntry));
    if (!f->e) {
        json_value_free(root);
        return TN_ERR_OOM;
    }
    for (int i = 0; i < root->n; i++) {
        if (strcmp(root->keys[i], "__metadata__") == 0) continue;
        if (root->v[i].type != JV_OBJ ||
            !st_entry(&f->e[f->n], root->keys[i], &root->v[i], data, data_size, label)) {
            if (root->v[i].type != JV_OBJ)
                fprintf(stderr, "[safetensors] %s: entry '%s' is not an object\n", label,
                        root->keys[i]);
            json_value_free(root);
            free(f->e);
            f->e = NULL;
            f->n = 0;
            return TN_ERR_INVALID_WEIGHTS;
        }
        f->n++;
    }
    json_value_free(root);
    return TN_OK;
}

TernaryError st_open(StFile *f, const char *path) {
    memset(f, 0, sizeof(*f));
    TernaryError e = mapped_file_open(&f->mf, path);
    if (e != TN_OK) {
        fprintf(stderr, "[safetensors] cannot map %s: %s\n", path, strerror(errno));
        return e;
    }
    e = st_parse(f, f->mf.data, f->mf.size, path);
    if (e != TN_OK) mapped_file_close(&f->mf);
    return e;
}

void st_close(StFile *f) {
    free(f->e);
    f->e = NULL;
    f->n = 0;
    mapped_file_close(&f->mf);
}
