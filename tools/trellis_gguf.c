/*
 * tools/trellis_gguf.c: a GGUF with every attention and FFN projection
 * (blk.N.attn_{q,k,v,output}, blk.N.ffn_{gate,up,down}) encoded to
 * DV_TRELLIS at k bits, every other tensor and all metadata copied as
 * they are (2026-11-22).
 *
 * shortcut: a stand-alone writer for measuring the trellis codes end to
 * end before wip/w3-quant's GGUF writer and requantize path merge; it is
 * replaced by a DV_TRELLIS output type there, then deleted.
 *
 * Build after `make release` (it links the release objects):
 *     cc -std=c99 -O3 -march=native -Iinclude -D_POSIX_C_SOURCE=200809L \
 *        -o build/tools/trellis_gguf tools/trellis_gguf.c \
 *        $(find build -name '*.o' -not -path 'build/tests/*' -not -name main.o) \
 *        build/xtc/libxtc.a -lstdc++ -pthread -lm -ldl
 *     build/tools/trellis_gguf in-f16.gguf out.gguf <k> [threads]
 *
 * The source projections must be F32, F16 or BF16.
 */
#include "core/gguf_quant.h"
#include "core/gguf_reader.h"
#include "core/f16.h"
#include "memory/mapped_file.h"
#include "quant/trellis.h"
#include "threading/thread_pool.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static GGUFHeader g_hdr;

static int is_projection(const char *name) {
    static const char *const roles[] = { ".attn_q.weight", ".attn_k.weight", ".attn_v.weight",
                                         ".attn_output.weight", ".ffn_gate.weight",
                                         ".ffn_up.weight", ".ffn_down.weight", NULL };
    if (strncmp(name, "blk.", 4) != 0) return 0;
    for (int i = 0; roles[i]; i++) {
        const size_t a = strlen(name), b = strlen(roles[i]);
        if (a > b && strcmp(name + a - b, roles[i]) == 0) return 1;
    }
    return 0;
}

static float *to_f32(const GGUFTensor *t, size_t n) {
    float *f = malloc(n * sizeof(float));
    if (!f) return NULL;
    if (t->type == GGUF_TYPE_F32) {
        memcpy(f, t->data, n * 4);
    } else if (t->type == GGUF_TYPE_F16) {
        const uint16_t *h = t->data;
        for (size_t i = 0; i < n; i++) f[i] = tn_f16_to_f32(h[i]);
    } else if (t->type == GGUF_TYPE_BF16) {
        gguf_dequant_bf16(f, t->data, n);
    } else {
        free(f);
        return NULL;
    }
    return f;
}

static void put(FILE *f, const void *p, size_t n) {
    if (fwrite(p, 1, n, f) != n) { perror("write"); exit(1); }
}

static void put_str(FILE *f, const char *s, size_t n) {
    const uint64_t len = n;
    put(f, &len, 8);
    put(f, s, n);
}

/* The metadata key-value pairs of the source, re-serialized. */
static void put_meta(FILE *f, const GGUFMeta *m) {
    put_str(f, m->key, strlen(m->key));
    const uint32_t vt = (uint32_t)m->val_type;
    put(f, &vt, 4);
    static const size_t sz[] = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 };
    if (m->val_type == GGUF_VAL_STRING) {
        put_str(f, m->val.string.str, m->val.string.len);
    } else if (m->val_type == GGUF_VAL_ARRAY) {
        const uint32_t et = (uint32_t)m->val.array.elem_type;
        put(f, &et, 4);
        put(f, &m->val.array.count, 8);
        const unsigned char *p = m->val.array.data;
        size_t n = 0;
        if (et == GGUF_VAL_STRING) {
            for (uint64_t i = 0; i < m->val.array.count; i++) {
                uint64_t len;
                memcpy(&len, p + n, 8);
                n += 8 + (size_t)len;
            }
        } else {
            n = sz[et] * (size_t)m->val.array.count;
        }
        put(f, p, n);
    } else {
        put(f, &m->val, sz[m->val_type]);
    }
}

typedef struct {
    void *data;
    size_t size;
    int type;
} OutTensor;

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s in.gguf out.gguf k [threads]\n", argv[0]);
        return 2;
    }
    const int k = atoi(argv[3]), threads = argc > 4 ? atoi(argv[4]) : 8;
    MappedFile mf;
    if (mapped_file_open(&mf, argv[1]) != TN_OK ||
        gguf_read_header(&g_hdr, mf.data, mf.size) != TN_OK) {
        fprintf(stderr, "cannot read %s\n", argv[1]);
        return 1;
    }
    ThreadPool *tp = threadpool_create(threads);
    OutTensor *out = calloc(g_hdr.n_tensors, sizeof(*out));
    double weights = 0.0, secs = 0.0, err = 0.0, ref = 0.0;
    for (uint64_t i = 0; i < g_hdr.n_tensors; i++) {
        const GGUFTensor *t = &g_hdr.tensors[i];
        out[i] = (OutTensor){ (void *)t->data, t->size_bytes, (int)t->type };
        if (!is_projection(t->name) || t->n_dims != 2) continue;
        const int n = (int)t->dims[0], d = (int)t->dims[1];
        float *w = to_f32(t, (size_t)n * d);
        if (!w) {
            fprintf(stderr, "%s: type %s is not F32/F16/BF16\n", t->name, gguf_type_name(t->type));
            return 1;
        }
        struct timespec a, b;
        clock_gettime(CLOCK_MONOTONIC, &a);
        TrEncoded e;
        if (tr_encode(&e, w, n, d, k, 0x5eed0000u + i, tp) != TN_OK) {
            fprintf(stderr, "%s: encode failed (%d columns)\n", t->name, n);
            return 1;
        }
        clock_gettime(CLOCK_MONOTONIC, &b);
        const double s = (double)(b.tv_sec - a.tv_sec) + 1e-9 * (double)(b.tv_nsec - a.tv_nsec);
        double r2 = 0.0;
        for (size_t j = 0; j < (size_t)n * d; j++) r2 += (double)w[j] * w[j];
        secs += s;
        weights += (double)n * d;
        err += e.sq_err;
        ref += r2;
        out[i].size = tr_tensor_bytes(&e.m);
        out[i].data = malloc(out[i].size);
        out[i].type = GGUF_TYPE_DV_TRELLIS;
        tr_tensor_write(&e.m, out[i].data);
        printf("%-28s %5d x %-5d rel err %.4f  %.2f Mw/s\n", t->name, d, n, e.sq_err / r2,
               (double)n * d / s / 1e6);
        tr_encoded_free(&e);
        free(w);
    }
    printf("encoded %.0f weights in %.1f s (%.2f Mweights/s, %d threads), rel err %.4f\n",
           weights, secs, weights / secs / 1e6, threads, err / ref);

    /* The GGUF: header, metadata, tensor infos, padding, data. */
    FILE *f = fopen(argv[2], "wb");
    if (!f) { perror(argv[2]); return 1; }
    const uint32_t ver = 3;
    put(f, "GGUF", 4);
    put(f, &ver, 4);
    put(f, &g_hdr.n_tensors, 8);
    put(f, &g_hdr.n_meta, 8);
    for (uint64_t i = 0; i < g_hdr.n_meta; i++) put_meta(f, &g_hdr.meta[i]);
    const size_t al = g_hdr.alignment;
    uint64_t off = 0;
    for (uint64_t i = 0; i < g_hdr.n_tensors; i++) {
        const GGUFTensor *t = &g_hdr.tensors[i];
        put_str(f, t->name, strlen(t->name));
        put(f, &t->n_dims, 4);
        put(f, t->dims, 8 * t->n_dims);
        const uint32_t ty = (uint32_t)out[i].type;
        put(f, &ty, 4);
        put(f, &off, 8);
        off += (out[i].size + al - 1) / al * al;
    }
    static const unsigned char zero[256];
    long pos = ftell(f);
    put(f, zero, (al - (size_t)pos % al) % al);
    for (uint64_t i = 0; i < g_hdr.n_tensors; i++) {
        put(f, out[i].data, out[i].size);
        put(f, zero, (al - out[i].size % al) % al);
    }
    if (fclose(f) != 0) { perror("close"); return 1; }
    threadpool_destroy(tp);
    return 0;
}
