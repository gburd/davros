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
 *        <every release object but build/cli/main.o and build/tests> \
 *        build/xtc/libxtc.a -lstdc++ -pthread -lm -ldl
 *     build/tools/trellis_gguf in-f16.gguf out.gguf <k> [threads [calib.txt chunks]]
 *
 * With calib.txt, block LDLQ (tr_encode_ldlq): the source model runs over
 * `chunks` chunks of 512 tokens of the text (BOS first) and each
 * projection's input second moment H = sum x x^T is collected through
 * tn_imatrix_hook; matrices that read one input share it.  shortcut: H
 * comes from the full-precision model, not re-measured after each layer is
 * quantized (LookAtMyQuant's "true sequential" order); fine for a first
 * measurement, revisit in the fit mode.
 *
 * The source projections must be F32, F16 or BF16.
 */
#include "cli/model_load.h"
#include "core/gguf_quant.h"
#include "core/text_file.h"
#include "kv_cache/sliding_window.h"
#include "math/simd_dispatch.h"
#include "speculative/spec_scratch.h"
#include "tokenizer/tokenizer.h"
#include "tokenizer/tokenizer_gguf.h"
#include "transformer/dense_matmul_dispatch.h"
#include "transformer/forward.h"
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

/* ── H collection ───────────────────────────────────────────────────────── */

/* One input of a layer: the projections that read it (by weight pointer)
 * and H, n x n.  Per layer: attn (q, k, v), o, ffn (gate, up), down. */
typedef struct {
    const tn_i8 *w[3];
    int n;
    float *h;
} HSlot;

static HSlot *g_hs;
static int g_n_hs;
static ThreadPool *g_tp;

typedef struct {
    float *h;
    const float *x;
    int n, n_tokens;
} HAdd;

/* Rows a of the lower triangle: h[a][b] += sum_t x_t[a] x_t[b], b <= a. */
static void h_add_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const HAdd *a = arg;
    for (int r = start; r < end; r++) {
        float *row = a->h + (size_t)r * a->n;
        for (int t = 0; t < a->n_tokens; t++) {
            const float *xt = a->x + (size_t)t * a->n;
            const float xa = xt[r];
            for (int b = 0; b <= r; b++) row[b] += xa * xt[b];
        }
    }
}

static void h_hook(const tn_i8 *w, const float *x, int n, int n_tokens) {
    for (int i = 0; i < g_n_hs; i++) {
        HSlot *s = &g_hs[i];
        if (s->w[0] != w) continue;   /* the first reader of an input adds it once */
        if (s->n != n) return;
        HAdd a = { s->h, x, n, n_tokens };
        threadpool_dispatch(g_tp, h_add_task, &a, n);
        return;
    }
}

/* Runs the model over the calibration text; fills g_hs (lower triangles,
 * then mirrored).  0, or -1 with a message. */
static int collect_h(const char *model_path, const char *calib, int chunks, ThreadPool *tp) {
    LoadedModel lm;
    if (load_gguf_model(&lm, model_path, false, 512, tp, false) != TN_OK) return -1;
    const Config *c = &lm.config;
    const TransformerWeights *w = &lm.weights;
    if (!transformer_forward_multi_supported(w, &lm.moe_config) || lm.moe_config.is_moe) {
        fprintf(stderr, "LDLQ needs a dense model on the batched forward\n");
        return -1;
    }
    const int dim = c->dim, qd = c->n_heads * config_head_dim(c), hid = c->hidden_dim;
    g_n_hs = 4 * c->n_layers;
    g_hs = calloc((size_t)g_n_hs, sizeof(HSlot));
    for (int l = 0; l < c->n_layers; l++) {
        HSlot *s = g_hs + 4 * l;
        s[0] = (HSlot){ { w->wq[l], w->wk[l], w->wv[l] }, dim, NULL };
        s[1] = (HSlot){ { w->wo[l], NULL, NULL }, qd, NULL };
        s[2] = (HSlot){ { w->w1[l], w->w3[l], NULL }, dim, NULL };
        s[3] = (HSlot){ { w->w2[l], NULL, NULL }, hid, NULL };
    }
    for (int i = 0; i < g_n_hs; i++) {
        g_hs[i].h = calloc((size_t)g_hs[i].n * g_hs[i].n, sizeof(float));
        if (!g_hs[i].h) { fprintf(stderr, "out of memory for H\n"); return -1; }
    }
    Tokenizer t;
    memset(&t, 0, sizeof(t));
    size_t len = 0;
    char *text = tn_read_text_file(calib, (size_t)64 << 20, &len);
    if (!text || tokenizer_load_from_gguf(&t, &lm.gguf_hdr) != TN_OK) return -1;
    const int n_ctx = 512;
    /* Enough text for the chunks (a token is under 16 bytes), all of it tokenized. */
    if (len > (size_t)chunks * n_ctx * 16) len = (size_t)chunks * n_ctx * 16;
    int *toks = malloc(sizeof(int) * (len + 1));
    const int got = tokenizer_encode(&t, text, len, toks, (int)len + 1);
    if (got < chunks * n_ctx) chunks = got / n_ctx;
    fprintf(stderr, "calibration: %d chunks of %d tokens (%d tokens read)\n", chunks, n_ctx, got);
    const int bos = c->bos_token_id >= 0 ? c->bos_token_id : t.bos_token_id;
    SpecBatchScratch sb;
    memset(&sb, 0, sizeof(sb));
    enum { ROWS = 64 };
    if (spec_batch_scratch_alloc(&sb, c, ROWS) != TN_OK) return -1;
    RunState *s = lm.state;
    run_state_kv_reserve(s, c, n_ctx);
    g_tp = tp;
    tn_imatrix_hook = h_hook;
    for (int ch = 0; ch < chunks; ch++) {
        sw_init(&s->sw, s->max_seq_len, 0);
        for (int j0 = 0; j0 < n_ctx; j0 += ROWS) {
            int tok[ROWS], pos[ROWS];
            RunState *st[ROWS];
            unsigned char want[ROWS] = { 0 };
            float dummy;
            for (int k = 0; k < ROWS; k++) {
                const int j = j0 + k;
                tok[k] = j == 0 && bos >= 0 ? bos : toks[ch * n_ctx + j];
                pos[k] = j;
                st[k] = s;
            }
            const TernaryError fe = transformer_forward_multi_ex(tok, pos, st, ROWS, want, c, w,
                                                                 &sb, &lm.moe_config, tp, &dummy);
            if (fe != TN_OK) {
                fprintf(stderr, "calibration forward failed: %s\n", tn_error_str(fe));
                return -1;
            }
        }
        fprintf(stderr, "\rcalibration chunk %d/%d", ch + 1, chunks);
    }
    fprintf(stderr, "\n");
    tn_imatrix_hook = NULL;
    for (int i = 0; i < g_n_hs; i++) {
        double tr = 0.0;
        for (int a = 0; a < g_hs[i].n; a++) tr += g_hs[i].h[(size_t)a * g_hs[i].n + a];
        if (tr == 0.0) {
            fprintf(stderr, "input %d of layer %d saw no rows (its projections did not run "
                            "through the batched dispatch)\n", i % 4, i / 4);
            return -1;
        }
    }
    for (int i = 0; i < g_n_hs; i++) {
        const int n = g_hs[i].n;
        float *h = g_hs[i].h;
        for (int a = 0; a < n; a++)
            for (int b = a + 1; b < n; b++) h[(size_t)a * n + b] = h[(size_t)b * n + a];
        for (int r = 0; r < 3; r++) g_hs[i].w[r] = NULL;   /* pointers die with the model */
    }
    spec_batch_scratch_free(&sb);
    tokenizer_free(&t);
    free(text);
    free(toks);
    loaded_model_free(&lm);
    return 0;
}

/* The H slot of projection `name` (blk.L.role): 4 L + its input. */
static int h_slot_of(const char *name) {
    int l = atoi(name + 4);
    const char *role = strchr(name + 4, '.') + 1;
    if (!strncmp(role, "attn_q.", 7) || !strncmp(role, "attn_k.", 7) || !strncmp(role, "attn_v.", 7))
        return 4 * l;
    if (!strncmp(role, "attn_output.", 12)) return 4 * l + 1;
    if (!strncmp(role, "ffn_gate.", 9) || !strncmp(role, "ffn_up.", 7)) return 4 * l + 2;
    return 4 * l + 3;
}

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
    tn_simd_init();
    ThreadPool *tp = threadpool_create(threads);
    const int ldlq = argc > 6;
    if (ldlq && collect_h(argv[1], argv[5], atoi(argv[6]), tp) != 0) {
        fprintf(stderr, "H collection failed\n");
        return 1;
    }
    /* One environment per input, built at its first matrix. */
    TrLdlqEnv *envs = ldlq ? calloc((size_t)g_n_hs, sizeof(TrLdlqEnv)) : NULL;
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
        TernaryError er;
        if (ldlq) {
            const int hs = h_slot_of(t->name);
            if (!envs[hs].u) {
                const int hn = g_hs[hs].n;
                if (hn != n ||
                    tr_ldlq_env_init(&envs[hs], g_hs[hs].h, n, 0x5eed0000u + (uint64_t)hs, tp) != TN_OK) {
                    fprintf(stderr, "%s: LDLQ environment failed\n", t->name);
                    return 1;
                }
                free(g_hs[hs].h);
                g_hs[hs].h = NULL;
            }
            er = tr_encode_ldlq(&e, w, d, k, &envs[hs], tp);
        } else {
            er = tr_encode(&e, w, n, d, k, 0x5eed0000u + i, tp);
        }
        if (er != TN_OK) {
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
