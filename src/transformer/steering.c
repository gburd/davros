/*
 * transformer/steering.c — see transformer/steering.h.
 */
#include "transformer/steering.h"
#include "core/gguf_reader.h"
#include "memory/mapped_file.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void steer_vec_free(SteerVec *v) {
    if (!v) return;
    free(v->v);
    free(v->has);
    free(v->inv_norm2);
    memset(v, 0, sizeof(*v));
}

static int steer_vec_alloc(SteerVec *v, int n_layers, int dim) {
    memset(v, 0, sizeof(*v));
    v->n_layers = n_layers;
    v->dim = dim;
    v->v = (float *)calloc((size_t)n_layers * (size_t)dim, sizeof(float));
    v->has = (uint8_t *)calloc((size_t)n_layers, 1);
    v->inv_norm2 = (float *)calloc((size_t)n_layers, sizeof(float));
    if (v->v && v->has && v->inv_norm2) return 0;
    steer_vec_free(v);
    return -1;
}

/* 1 / dot(d, d) of every row that has a direction (for STEER_PROJECT). */
static void steer_vec_norms(SteerVec *v) {
    for (int l = 0; l < v->n_layers; l++) {
        const float *d = v->v + (size_t)l * v->dim;
        double n2 = 0.0;
        for (int i = 0; i < v->dim; i++) n2 += (double)d[i] * d[i];
        v->inv_norm2[l] = v->has[l] && n2 > 0.0 ? (float)(1.0 / n2) : 0.0f;
    }
}

/* The layer of a "direction.N" tensor (N - 1, llama.cpp's layer index), or
 * -1 for any other name or N outside 1..n_layers. */
static int direction_layer(const char *name, int n_layers) {
    if (strncmp(name, "direction.", 10) != 0) return -1;
    char *end = NULL;
    long n = strtol(name + 10, &end, 10);
    if (end == name + 10 || *end || n < 1 || n > n_layers) return -1;
    return (int)n;
}

/* Adds every direction tensor of hdr into v. Returns 0, or -1 (printed). */
static int add_directions(SteerVec *v, const GGUFHeader *hdr, const char *path) {
    for (uint64_t i = 0; i < hdr->n_tensors; i++) {
        const GGUFTensor *t = &hdr->tensors[i];
        int l = direction_layer(t->name, v->n_layers);
        const char *bad = l < 0 ? "is not direction.N with N in 1..the model's layers"
                        : t->type != GGUF_TYPE_F32 ? "is not F32"
                        : t->n_dims != 1 ? "is not 1-D"
                        : t->dims[0] != (uint64_t)v->dim ? "does not match the model's width"
                        : !t->data ? "is truncated" : NULL;
        if (bad) {
            fprintf(stderr, "Error: control vector %s: tensor '%s' %s (%d layers, width %d)\n", path,
                    t->name, bad, v->n_layers, v->dim);
            return -1;
        }
        /* llama.cpp's index N goes after layer N, which is our 0-based
         * layer N too: row N of v (layer 0's row stays empty). */
        if (l >= v->n_layers) continue;   /* after the last layer: unused, as in llama.cpp */
        const float *src = (const float *)t->data;
        float *dst = v->v + (size_t)l * v->dim;
        for (int k = 0; k < v->dim; k++) dst[k] += src[k];
        v->has[l] = 1;
    }
    if (hdr->n_tensors == 0) {
        fprintf(stderr, "Error: control vector %s has no direction tensors\n", path);
        return -1;
    }
    return 0;
}

TernaryError steer_vec_load(SteerVec *v, const char *path, int n_layers, int dim) {
    if (!v || !path || n_layers <= 0 || dim <= 0) return TN_ERR_INVALID_ARGS;
    if (steer_vec_alloc(v, n_layers, dim) != 0) return TN_ERR_OOM;
    MappedFile mf;
    TernaryError e = mapped_file_open(&mf, path);
    if (e != TN_OK) {
        fprintf(stderr, "Error: cannot open control vector %s\n", path);
        steer_vec_free(v);
        return e;
    }
    GGUFHeader *hdr = (GGUFHeader *)calloc(1, sizeof(*hdr));   /* ~1.6 MB: not the stack */
    e = !hdr ? TN_ERR_OOM : gguf_read_header(hdr, mf.data, mf.size);
    if (hdr && e != TN_OK) fprintf(stderr, "Error: control vector %s is not a GGUF file\n", path);
    if (e == TN_OK && add_directions(v, hdr, path) != 0) e = TN_ERR_INVALID_WEIGHTS;
    if (hdr) gguf_header_free(hdr);
    free(hdr);
    mapped_file_close(&mf);
    if (e != TN_OK) { steer_vec_free(v); return e; }
    const char *base = strrchr(path, '/');
    base = base ? base + 1 : path;
    snprintf(v->name, sizeof(v->name), "%s", base);
    char *dot = strstr(v->name, ".gguf");
    if (dot && dot[5] == '\0') *dot = '\0';
    steer_vec_norms(v);
    return TN_OK;
}

void steer_set_free(SteerSet *set) {
    if (!set) return;
    for (int i = 0; i < set->n; i++) steer_vec_free(&set->vec[i]);
    steer_vec_free(&set->sum);
    memset(set, 0, sizeof(*set));
}

/* Makes the names unique: a repeated name gets "#2", "#3" ... */
static void unique_name(SteerSet *set, int i) {
    SteerVec *v = &set->vec[i];
    char base[64];
    snprintf(base, sizeof(base), "%s", v->name);
    /* k <= STEER_MAX_VECTORS: two digits, so the name always fits. */
    for (unsigned k = 2; k <= STEER_MAX_VECTORS && steer_set_find(set, v->name) != v; k++)
        snprintf(v->name, sizeof(v->name), "%.52s#%02u", base, k % 100u);
}

TernaryError steer_set_load(SteerSet *set, const char *const *paths, const float *scales, int n,
                            int n_layers, int dim, int l0, int l1) {
    memset(set, 0, sizeof(*set));
    if (n <= 0) return TN_OK;
    if (n > STEER_MAX_VECTORS) {
        fprintf(stderr, "Error: at most %d control vectors\n", STEER_MAX_VECTORS);
        return TN_ERR_INVALID_ARGS;
    }
    set->l0 = l0 < 0 ? 0 : l0;
    set->l1 = l1 < 0 || l1 >= n_layers ? n_layers - 1 : l1;
    if (steer_vec_alloc(&set->sum, n_layers, dim) != 0) return TN_ERR_OOM;
    for (int i = 0; i < n; i++) {
        TernaryError e = steer_vec_load(&set->vec[i], paths[i], n_layers, dim);
        if (e != TN_OK) { steer_set_free(set); return e; }
        set->n = i + 1;
        unique_name(set, i);
        const SteerVec *v = &set->vec[i];
        for (size_t k = 0; k < (size_t)n_layers * dim; k++) set->sum.v[k] += scales[i] * v->v[k];
        for (int l = 0; l < n_layers; l++) set->sum.has[l] |= v->has[l];
    }
    steer_vec_norms(&set->sum);
    return TN_OK;
}

const SteerVec *steer_set_find(const SteerSet *set, const char *name) {
    for (int i = 0; set && name && i < set->n; i++)
        if (strcmp(set->vec[i].name, name) == 0) return &set->vec[i];
    return NULL;
}

SteerUse steer_set_default(const SteerSet *set) {
    SteerUse u = { NULL, 0.0f, STEER_ADD, 0, -1 };
    if (!set || set->n == 0) return u;
    u.v = &set->sum;
    u.scale = 1.0f;
    u.l0 = set->l0;
    u.l1 = set->l1;
    return u;
}

unsigned long long steer_use_key(const SteerUse *u) {
    if (!u || !u->v || u->scale == 0.0f) return 0;
    uint32_t sb;
    memcpy(&sb, &u->scale, sizeof(sb));
    const uint64_t words[4] = { (uint64_t)(uintptr_t)u->v, sb, (uint64_t)u->mode,
                                ((uint64_t)(uint32_t)u->l0 << 32) | (uint32_t)u->l1 };
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int i = 0; i < 4; i++) h = (h ^ words[i]) * 0x100000001b3ULL;
    h ^= h >> 31;
    return h ? h : 1;
}

void steer_apply(const SteerUse *u, int l, float *x, int n) {
    if (!u || !u->v || u->scale == 0.0f || l < u->l0 || l > u->l1 || l >= u->v->n_layers ||
        !u->v->has[l])
        return;
    const int dim = u->v->dim;
    const float *d = u->v->v + (size_t)l * dim;
    for (int r = 0; r < n; r++) {
        float *y = x + (size_t)r * dim;
        if (u->mode == STEER_ADD) {
            for (int i = 0; i < dim; i++) y[i] += u->scale * d[i];
            continue;
        }
        double dot = 0.0;
        for (int i = 0; i < dim; i++) dot += (double)d[i] * y[i];
        const float c = (float)(u->scale * dot * u->v->inv_norm2[l]);
        for (int i = 0; i < dim; i++) y[i] -= c * d[i];
    }
}
