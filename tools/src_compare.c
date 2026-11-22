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
 * Exit 0 when the ids agree everywhere and the logit difference is within
 * --tol (relative to the logit range); 1 otherwise.
 *
 * Usage: build/tools/src_compare <A> <B> [--tokens N] [--tol T] [--threads K]
 *        (make src-compare)
 */
#include "cli/model_load.h"
#include "math/simd_dispatch.h"
#include "runtime/xtc_rt.h"
#include "threading/thread_pool.h"
#include "tokenizer/tokenizer.h"
#include "tokenizer/tokenizer_gguf.h"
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
                printf("  first difference at %d: %d vs %d\n", k, k < na ? a[k] : -1, k < nb ? b[k] : -1);
                break;
            }
        }
    }
    return bad;
}

static int argmax(const float *x, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) if (x[i] > x[best]) best = i;
    return best;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <A> <B> [--tokens N] [--tol T] [--threads K]\n", argv[0]);
        return 2;
    }
    int n_gen = 32, threads = 4;
    double tol = 1e-2;
    const char *prompt = "The history of the Roman Empire begins";
    for (int i = 3; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--tokens")) n_gen = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--tol")) tol = atof(argv[i + 1]);
        else if (!strcmp(argv[i], "--threads")) threads = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--prompt")) prompt = argv[i + 1];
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
    Tokenizer ta, tb;
    memset(&ta, 0, sizeof(ta));
    memset(&tb, 0, sizeof(tb));
    if (tokenizer_load_from_gguf(&ta, &ma.gguf_hdr) != TN_OK ||
        tokenizer_load_from_gguf(&tb, &mb.gguf_hdr) != TN_OK) {
        fprintf(stderr, "tokenizer load failed\n");
        return 1;
    }
    int bad = compare_tokens(&ta, &tb);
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
        float *la = transformer_forward(ids[pos], pos, &ma.config, &ma.weights, ma.state, &ma.moe_config, tp);
        float *lb = transformer_forward(ids[pos], pos, &mb.config, &mb.weights, mb.state, &mb.moe_config, tp);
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
    printf("greedy: %d of %d ids differ; max |logit A - logit B| = %.6g (%.3g of max |logit| %.4g)\n",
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
