/*
 * src_compare.c: check that two sources of one model load the same model.
 *
 * Loads A and B (a .gguf file or a Hugging Face directory each, through
 * load_gguf_model), then:
 *   1. tokenizes a fixed set of texts (ASCII, CJK, emoji, code, whitespace
 *      runs, special tokens) with each model's tokenizer and requires equal
 *      ids;
 *   2. runs greedy decoding of N tokens from a prompt on both, one token at
 *      a time, and reports the largest absolute logit difference and its
 *      size relative to the largest logit, and whether the greedy ids agree.
 *   3. compares the two GGUF-shaped headers (core/src_tensor.h): every
 *      metadata key of B (but general.* provenance keys) must be in A with
 *      an equal value, and every tensor of B in A with the same type, dims
 *      and bytes. With --header-only, steps 1 and 2 are skipped.
 * Exit 0 when the ids agree everywhere, the logit difference is within
 * --tol (relative to the logit range) and the headers agree; 1 otherwise.
 *
 * Usage: build/tools/src_compare <A> <B> [--tokens N] [--tol T] [--threads K] [--header-only]
 *        (make src-compare)
 */
#include "cli/model_load.h"
#include "math/simd_dispatch.h"
#include "memory/mapped_file.h"
#include "runtime/xtc_rt.h"
#include "threading/thread_pool.h"
#include "tokenizer/tokenizer.h"
#include "tokenizer/tokenizer_gguf.h"
#include "tokenizer/pretokenize.h"
#include "transformer/forward.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *const k_texts[] = {
    "Hello, world! The quick brown fox jumps over the lazy dog.",
    "我想在apple工作1314151天～ 日本語のテキストも。한국어 문장.",
    "Emoji: 🚀 (normal) 😶\u200d🌫️ ✅ 🦙🦙 and flags 🇫🇷",
    "def f(x):\n    return [i ** 2 for i in range(x)]  # squares\n\tif x: pass\n",
    "   leading spaces,\t\ttabs,\n\n\nnewlines   and    runs     \n \n",
    "3 33 333 3333 33333 3.3 3..3 I've been 'told he's there, 'RE you sure? 'M not",
    "<|im_start|>user\nhi<|im_end|>\n<|begin_of_text|><|eot_id|>",
    "нещо на Български ------======= ''''''```````\"\"\"\"......!!!!!!??????",
};

static int encode(Tokenizer *t, const char *s, int *ids, int cap) {
    return tokenizer_encode(t, s, strlen(s), ids, cap);
}

/* Tokenizer ids of every text equal: 0 when they all match. */
static int compare_tokens(Tokenizer *ta, Tokenizer *tb) {
    int bad = 0;
    int a[2048], b[2048];
    for (size_t i = 0; i < sizeof(k_texts) / sizeof(k_texts[0]); i++) {
        int na = encode(ta, k_texts[i], a, 2048), nb = encode(tb, k_texts[i], b, 2048);
        int same = na == nb && na >= 0 && memcmp(a, b, (size_t)na * sizeof(int)) == 0;
        printf("tokens text %zu: %d vs %d ids %s\n", i, na, nb, same ? "equal" : "DIFFER");
        if (!same) {
            bad = 1;
            for (int k = 0; k < na || k < nb; k++) {
                if (k < na && k < nb && a[k] == b[k]) continue;
                printf("  first difference at %d: %d vs %d\n", k, k < na ? a[k] : -1,
                       k < nb ? b[k] : -1);
                break;
            }
        }
    }
    return bad;
}

/* Bytes of an array element run, for comparing metadata arrays: strings
 * are [u64 len][bytes] each. */
static size_t array_bytes(const GGUFMeta *m) {
    const uint8_t *p = (const uint8_t *)m->val.array.data;
    static const size_t sz[] = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 };
    if (m->val.array.elem_type != GGUF_VAL_STRING)
        return (size_t)m->val.array.count * sz[m->val.array.elem_type];
    size_t n = 0;
    for (uint64_t i = 0; i < m->val.array.count; i++) {
        uint64_t l;
        memcpy(&l, p + n, 8);
        n += 8 + (size_t)l;
    }
    return n;
}

/* Value of a scalar entry as a double, for numeric comparison across types
 * (the converter writes some keys as INT32 where davros writes UINT32). */
static int meta_num(const GGUFMeta *m, double *out) {
    switch (m->val_type) {
    case GGUF_VAL_UINT32:
        *out = m->val.u32;
        return 1;
    case GGUF_VAL_INT32:
        *out = m->val.i32;
        return 1;
    case GGUF_VAL_FLOAT32:
        *out = m->val.f32;
        return 1;
    case GGUF_VAL_BOOL:
        *out = m->val.boolean;
        return 1;
    case GGUF_VAL_UINT64:
        *out = (double)m->val.u64;
        return 1;
    default:
        return 0;
    }
}

/* Keys llama.cpp writes from the model card or for its own bookkeeping,
 * which do not change the model. */
static int key_ignored(const char *k) {
    static const char *const pre[] = { "general.", "tokenizer.ggml.padding_token_id",
                                       "tokenizer.ggml.clean_spaces",
                                       "tokenizer.ggml.add_sep_token", NULL };
    if (!strcmp(k, "general.architecture") || !strcmp(k, "general.file_type")) return 0;
    for (int i = 0; pre[i]; i++)
        if (!strncmp(k, pre[i], strlen(pre[i]))) return 1;
    return 0;
}

/* Header equality, B (the converter's GGUF) against A: 0 when equal. */
static int compare_headers(const GGUFHeader *a, const GGUFHeader *b) {
    int bad = 0, keys = 0, tensors = 0;
    for (uint64_t i = 0; i < b->n_meta; i++) {
        const GGUFMeta *mb = &b->meta[i];
        if (key_ignored(mb->key)) continue;
        keys++;
        const GGUFMeta *ma = gguf_meta_find(a, mb->key);
        double va, vb;
        int same = 0;
        if (!ma) {
            printf("meta %s: missing in A\n", mb->key);
            bad = 1;
            continue;
        }
        /* tokenizer.ggml.pre: llama.cpp names it by a hash of a vocabulary's
         * ids, davros by the pipeline; equal when davros runs the same one. */
        const char *tm = gguf_meta_str(b, "tokenizer.ggml.model");
        if (!strcmp(mb->key, "tokenizer.ggml.pre") && tm && strcmp(tm, "gpt2") != 0) {
            same = 1; /* only BPE reads it */
        } else if (!strcmp(mb->key, "tokenizer.ggml.pre") && ma->val_type == GGUF_VAL_STRING) {
            int fa, fb;
            same =
                pretok_lookup(ma->val.string.str, &fa) == pretok_lookup(mb->val.string.str, &fb) &&
                fa == fb;
        } else if (mb->val_type == GGUF_VAL_STRING)
            same = ma->val_type == GGUF_VAL_STRING && ma->val.string.len == mb->val.string.len &&
                   !memcmp(ma->val.string.str, mb->val.string.str, mb->val.string.len);
        else if (mb->val_type == GGUF_VAL_ARRAY)
            same = ma->val_type == GGUF_VAL_ARRAY && ma->val.array.count == mb->val.array.count &&
                   ma->val.array.elem_type == mb->val.array.elem_type &&
                   array_bytes(ma) == array_bytes(mb) &&
                   !memcmp(ma->val.array.data, mb->val.array.data, array_bytes(mb));
        else
            same = meta_num(ma, &va) && meta_num(mb, &vb) && va == vb;
        if (!same) {
            printf("meta %s: differs\n", mb->key);
            bad = 1;
        }
    }
    for (uint64_t i = 0; i < a->n_meta; i++)
        if (!key_ignored(a->meta[i].key) && !gguf_meta_find(b, a->meta[i].key)) {
            /* config.json's Mistral window, which llama.cpp's converter
             * drops (hf_config.c meta_mistral_window): a known difference. */
            const int window = !strcmp(a->meta[i].key, "llama.attention.sliding_window");
            printf("meta %s: only in A%s\n", a->meta[i].key,
                   window ? " (the converter drops Mistral's window)" : "");
            if (!window) bad = 1;
        }
    for (uint64_t i = 0; i < b->n_tensors; i++) {
        const GGUFTensor *tb = &b->tensors[i];
        const GGUFTensor *ta = gguf_find_tensor(a, tb->name);
        tensors++;
        if (!ta) {
            printf("tensor %s: missing in A\n", tb->name);
            bad = 1;
            continue;
        }
        int same = ta->type == tb->type && ta->n_dims == tb->n_dims &&
                   ta->size_bytes == tb->size_bytes && ta->data && tb->data;
        for (uint32_t d = 0; same && d < tb->n_dims; d++) same = ta->dims[d] == tb->dims[d];
        if (same) same = !memcmp(ta->data, tb->data, tb->size_bytes);
        if (!same) {
            printf("tensor %s: differs (A %s [%llu,%llu,%llu], B %s [%llu,%llu,%llu])\n", tb->name,
                   gguf_type_name(ta->type), (unsigned long long)ta->dims[0],
                   (unsigned long long)ta->dims[1], (unsigned long long)ta->dims[2],
                   gguf_type_name(tb->type), (unsigned long long)tb->dims[0],
                   (unsigned long long)tb->dims[1], (unsigned long long)tb->dims[2]);
            bad = 1;
        }
    }
    if (a->n_tensors != b->n_tensors) {
        printf("tensor count: A %llu, B %llu\n", (unsigned long long)a->n_tensors,
               (unsigned long long)b->n_tensors);
        bad = 1;
    }
    printf("header: %d keys, %d tensors compared: %s\n", keys, tensors, bad ? "DIFFER" : "equal");
    return bad;
}

static int argmax(const float *x, int n) {
    int best = 0;
    for (int i = 1; i < n; i++)
        if (x[i] > x[best]) best = i;
    return best;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <A> <B> [--tokens N] [--tol T] [--threads K] [--header-only]\n",
                argv[0]);
        return 2;
    }
    int n_gen = 32, threads = 4;
    double tol = 1e-2;
    const char *prompt = "The history of the Roman Empire begins";
    int header_only = 0;
    for (int i = 3; i < argc; i++)
        if (!strcmp(argv[i], "--header-only")) header_only = 1;
    if (header_only) {
        SrcModel *sa = NULL, *sb = NULL;
        if (src_model_open(&sa, argv[1]) != TN_OK || src_model_open(&sb, argv[2]) != TN_OK)
            return 1;
        int bad = compare_headers(src_model_header(sa), src_model_header(sb));
        printf("%s\n", bad ? "RESULT: DIFFER" : "RESULT: SAME");
        src_model_close(sa);
        src_model_close(sb);
        return bad;
    }
    for (int i = 3; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--tokens"))
            n_gen = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--tol"))
            tol = atof(argv[i + 1]);
        else if (!strcmp(argv[i], "--threads"))
            threads = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--prompt"))
            prompt = argv[i + 1];
    }
    tn_simd_init();
    davros_rt_init();
    ThreadPool *tp = threadpool_create(threads);
    int ctx = 512;
    LoadedModel ma, mb;
    if (load_gguf_model(&ma, argv[1], false, ctx, tp, false) != TN_OK ||
        load_gguf_model(&mb, argv[2], false, ctx, tp, false) != TN_OK) {
        fprintf(stderr, "load failed\n");
        return 1;
    }
    mapped_file_read_in();   /* as the CLI and the server do once start-up has sized the KV */
    Tokenizer ta, tb;
    memset(&ta, 0, sizeof(ta));
    memset(&tb, 0, sizeof(tb));
    if (tokenizer_load_from_gguf(&ta, &ma.gguf_hdr) != TN_OK ||
        tokenizer_load_from_gguf(&tb, &mb.gguf_hdr) != TN_OK) {
        fprintf(stderr, "tokenizer load failed\n");
        return 1;
    }
    int bad = compare_headers(&ma.gguf_hdr, &mb.gguf_hdr);
    bad |= compare_tokens(&ta, &tb);
    if (ma.config.vocab_size != mb.config.vocab_size) {
        printf("vocab sizes differ: %d vs %d\n", ma.config.vocab_size, mb.config.vocab_size);
        return 1;
    }
    /* Greedy decoding, both models fed the same (A's) token each step. */
    int ids[512];
    int n = encode(&ta, prompt, ids, 256);
    const int vocab = ma.config.vocab_size;
    double max_abs = 0.0, max_logit = 0.0;
    int id_diff = 0;
    for (int pos = 0; pos < n + n_gen - 1 && pos < ctx - 1; pos++) {
        float *la = transformer_forward(ids[pos], pos, &ma.config, &ma.weights, ma.state,
                                        &ma.moe_config, tp);
        float *lb = transformer_forward(ids[pos], pos, &mb.config, &mb.weights, mb.state,
                                        &mb.moe_config, tp);
        if (!la || !lb) {
            printf("forward pass failed at position %d\n", pos);
            return 1;
        }
        for (int v = 0; v < vocab; v++) {
            double d = fabs((double)la[v] - (double)lb[v]);
            if (d > max_abs) max_abs = d;
            if (fabs(la[v]) > max_logit) max_logit = fabs(la[v]);
        }
        if (pos >= n - 1) {
            int ga = argmax(la, vocab), gb = argmax(lb, vocab);
            if (ga != gb) id_diff++;
            ids[pos + 1] = ga;
        }
    }
    double rel = max_logit > 0 ? max_abs / max_logit : 0.0;
    printf(
        "greedy: %d of %d ids differ; max |logit A - logit B| = %.6g (%.3g of max |logit| %.4g)\n",
        id_diff, n_gen, max_abs, rel, max_logit);
    printf("text A:");
    for (int k = n; k < n + n_gen && k < ctx; k++) printf(" %d", ids[k]);
    printf("\n");
    if (id_diff || rel > tol) bad = 1;
    printf("%s\n", bad ? "RESULT: DIFFER" : "RESULT: SAME");
    tokenizer_free(&ta);
    tokenizer_free(&tb);
    loaded_model_free(&ma);
    loaded_model_free(&mb);
    threadpool_destroy(tp);
    return bad;
}
