/*
 * bench_pp.c: prompt-processing and decode speed of one model, in process,
 * the way llama-bench measures pp<N> and tg<M>.
 *
 * Loads the model through load_gguf_model, then for each of --reps rounds:
 *   pp: a fresh sequence of --pp token ids (fixed pseudo-random ids below the
 *       vocabulary size, the first one BOS when the model has one) through
 *       transformer_forward_multi_ex in chunks of --chunk rows, as
 *       generate_ex's prefill does; only the last row's logits are computed;
 *   tg: --tg tokens decoded one at a time with transformer_forward from the
 *       end of that prompt, each fed back as the greedy pick.
 * Prints each round (with the greedy next token and a hash of the prompt's
 * last logits, to compare builds), then the best and the median of pp and
 * tg in tokens per second. The prompt ids do not depend on the tokenizer, so two builds or
 * two engines given the same --pp see the same work.
 *
 * With --batch B (2..64), the tg phase instead decodes B sequences at once,
 * one row each per step through transformer_forward_multi_ex (the batched
 * decode a server runs at concurrency B), and reports B * M tokens per
 * second; each sequence first prefills the same prompt.
 *
 * Usage: build/tools/bench_pp <model.gguf> [--pp N] [--tg M] [--reps R]
 *        [--threads T] [--chunk C] [--batch B] [--all-logits 1] [--kv-type T]
 * --kv-type f32 | i8 | i4 picks the KV cache's storage, as davros's
 * --kv-type does (default f32).
 * --all-logits 1 computes every prompt row's logits and prints a hash of
 * them all per round ("all logits", folded row by row, so equal floats give
 * one hash whatever --chunk), to compare builds or chunk sizes bit for bit
 * on every row rather than the last.
 *        (make build/tools/bench_pp)
 */
#include "cli/model_load.h"
#include "memory/mapped_file.h"
#include "core/step_timing.h"
#include "kv_cache/kv_quant_ops.h"
#include "kv_cache/kv_strategy.h"
#include "math/simd_dispatch.h"
#include "runtime/xtc_rt.h"
#include "speculative/spec_scratch.h"
#include "threading/thread_pool.h"
#include "transformer/forward.h"
#include "transformer/nemotron_h.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <xtc.h>

static double now_s(void) {
    return (double)xtc_clock_mono() * 1e-9;
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

/* FNV-1a over the bytes of n floats: two builds with equal hashes gave the
 * same logits bit for bit. */
static unsigned hash_floats(const float *v, int n) {
    unsigned h = 2166136261u;
    const unsigned char *p = (const unsigned char *)v;
    for (size_t i = 0; i < (size_t)n * sizeof(float); i++) h = (h ^ p[i]) * 16777619u;
    return h;
}

static int argmax(const float *v, int n) {
    int best = 0;
    for (int i = 1; i < n; i++)
        if (v[i] > v[best]) best = i;
    return best;
}

/* With --all-logits, every prompt row's logits are computed (into a
 * chunk-row buffer) and folded into this hash, pass by pass. */
static float *g_all_logits;
static unsigned g_all_hash;

/* Seconds to prefill ids[0..n) into s from position 0, chunk rows a pass;
 * the last row's logits in *last. Negative on a forward error. */
static double run_pp(const int *ids, int n, int chunk, LoadedModel *m, SpecBatchScratch *sb,
                     ThreadPool *tp, float *logits, int *last) {
    RunState *s = m->state;
    RunState **st = (RunState **)malloc((size_t)chunk * sizeof(*st));
    int *pos = (int *)malloc((size_t)chunk * sizeof(int));
    unsigned char *want = (unsigned char *)malloc((size_t)chunk);
    if (!st || !pos || !want) { free(st); free(pos); free(want); return -1.0; }
    for (int k = 0; k < chunk; k++) st[k] = s;
    sw_init(&s->sw, s->max_seq_len, 0);
    double t0 = now_s();
    for (int p = 0; p < n; p += chunk) {
        int rows = n - p < chunk ? n - p : chunk;
        for (int k = 0; k < rows; k++) {
            pos[k] = p + k;
            want[k] = g_all_logits || p + k == n - 1;
        }
        float *lo = g_all_logits ? g_all_logits : logits;
        if (transformer_forward_multi_ex(ids + p, pos, st, rows, want, &m->config, &m->weights,
                                         sb, &m->moe_config, tp, lo) != TN_OK) {
            free(st); free(pos); free(want);
            return -1.0;
        }
        if (g_all_logits) {
            const size_t v = (size_t)m->config.vocab_size;
            for (int k = 0; k < rows; k++)   /* row by row: the hash does not see the passes */
                g_all_hash = g_all_hash * 31u + hash_floats(lo + (size_t)k * v, (int)v);
            memcpy(logits, lo + (size_t)(rows - 1) * v, v * sizeof(float));
        }
    }
    double t = now_s() - t0;
    *last = argmax(logits, m->config.vocab_size);
    free(st); free(pos); free(want);
    return t;
}

/* Seconds to decode n tokens greedily after a prompt of n_prompt rows, or
 * -1 when a forward pass fails. */
static double run_tg(int first, int n_prompt, int n, LoadedModel *m, ThreadPool *tp) {
    int tok = first;
    double t0 = now_s();
    for (int i = 0; i < n; i++) {
        const float *lg = transformer_forward(tok, n_prompt + i, &m->config, &m->weights,
                                              m->state, &m->moe_config, tp);
        if (!lg) return -1.0;
        tok = argmax(lg, m->config.vocab_size);
    }
    return now_s() - t0;
}

/* Seconds to decode n steps of `batch` sequences at once, one row each per
 * step through the batched forward (a server's decode step). Each sequence
 * starts after its own copy of a prompt of n_prompt rows (states[k] must
 * have them) and feeds back its greedy pick. */
/* Seconds to decode n steps of batch sequences; *hash folds every step's
 * logits of every row (hash_floats), to compare builds bit for bit. */
static double run_batch(RunState **states, int batch, int first, int n_prompt, int n,
                        LoadedModel *m, SpecBatchScratch *sb, ThreadPool *tp, float *logits,
                        unsigned *hash) {
    int tok[64], pos[64];
    for (int k = 0; k < batch; k++) tok[k] = first;
    double t0 = now_s();
    for (int i = 0; i < n; i++) {
        for (int k = 0; k < batch; k++) pos[k] = n_prompt + i;
        if (transformer_forward_multi_ex(tok, pos, states, batch, NULL, &m->config, &m->weights,
                                         sb, &m->moe_config, tp, logits) != TN_OK)
            return -1.0;
        for (int k = 0; k < batch; k++)
            tok[k] = argmax(logits + (size_t)k * m->config.vocab_size, m->config.vocab_size);
        *hash = *hash * 31u + hash_floats(logits, batch * m->config.vocab_size);
    }
    return now_s() - t0;
}

static void report(const char *what, int n, double *t, int reps) {
    qsort(t, (size_t)reps, sizeof(double), cmp_double);
    printf("%s%d best %.1f tok/s  median %.1f tok/s  (%d rounds)\n", what, n, n / t[0],
           n / t[reps / 2], reps);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <model.gguf> [--pp N] [--tg M] [--reps R] [--threads T]"
                        " [--chunk C] [--batch B] [--all-logits 1] [--kv-type T]\n", argv[0]);
        return 2;
    }
    int n_pp = 512, n_tg = 64, reps = 5, threads = 4, chunk = 128, batch = 1, all_logits = 0;
    int kv_type = 0;
    for (int i = 2; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--pp")) n_pp = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--tg")) n_tg = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--reps")) reps = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--threads")) threads = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--chunk")) chunk = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--batch")) batch = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--all-logits")) all_logits = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--kv-type")) kv_type = kv_type_parse(argv[i + 1]);
        else { fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
    }
    if (n_pp < 2 || n_tg < 0 || reps < 1 || reps > 64 || threads < 1 || chunk < 1 ||
        batch < 1 || batch > 64 || kv_type < 0) {
        fprintf(stderr, "bad option value\n");
        return 2;
    }
#if defined(_WIN32)
    davros_rt_power_throttling_off();   /* time the CPU at full clock, as davros runs */
#endif
    printf("SIMD: %s\n", tn_simd_init());
    if (davros_rt_init() != 0) return 1;
    /* The context as --ctx-size and --batch's sequences as --parallel: the
     * loader's x8 expert repack then decides as for a server asked for
     * them (gguf_loader.c ex8_kv_ok). */
    KVStrategyOptions kv_opt = { n_pp + n_tg + 1, 0.0f, kv_type, NULL, 0 };
    kv_strategy_set_options(&kv_opt);
    kv_strategy_set_slots(batch);
    ThreadPool *tp = threadpool_create(threads);
    LoadedModel m;
    memset(&m, 0, sizeof(m));
    if (!tp || load_gguf_model(&m, argv[1], false, n_pp + n_tg + 1, tp, false) != TN_OK) {
        fprintf(stderr, "cannot load %s\n", argv[1]);
        return 1;
    }
    mapped_file_read_in();   /* as the CLI and the server do once start-up has sized the KV */
    if (!transformer_forward_multi_supported(&m.weights, &m.moe_config)) {
        fprintf(stderr, "the batched forward does not run this model\n");
        return 1;
    }
    const int vocab = m.config.vocab_size;
    int *ids = (int *)malloc((size_t)n_pp * sizeof(int));
    float *logits = (float *)malloc((size_t)vocab * sizeof(float));
    SpecBatchScratch sb;
    memset(&sb, 0, sizeof(sb));
    float *blogits = (float *)malloc((size_t)batch * (size_t)vocab * sizeof(float));
    if (all_logits) g_all_logits = (float *)malloc((size_t)chunk * (size_t)vocab * sizeof(float));
    RunState *states[64];
    states[0] = m.state;
    for (int k = 1; k < batch; k++) {
        states[k] = (RunState *)calloc(1, sizeof(RunState));
        if (!states[k] ||
            run_state_alloc_model(states[k], &m.config, &m.moe_config, n_pp + n_tg + 1) != TN_OK ||
            (m.weights.nemo && nemotron_h_state_alloc(&states[k]->nemo, m.weights.nemo, &m.config,
                                                      n_pp + n_tg + 1, 1) != TN_OK)) {
            fprintf(stderr, "out of memory\n");
            return 1;
        }
        run_state_kv_reserve(states[k], &m.config, n_pp + n_tg + 1);
    }
    if (!ids || !logits || !blogits || (all_logits && !g_all_logits) ||
        spec_batch_scratch_alloc(&sb, &m.config, chunk > batch ? chunk : batch) != TN_OK) {
        fprintf(stderr, "out of memory\n");
        return 1;
    }
    /* Fixed ids: a linear congruential walk over the vocabulary. */
    unsigned x = 12345u;
    for (int i = 0; i < n_pp; i++) {
        x = x * 1103515245u + 12345u;
        ids[i] = (int)((x >> 8) % (unsigned)vocab);
    }
    if (m.config.bos_token_id >= 0 && m.config.bos_token_id < vocab) ids[0] = m.config.bos_token_id;
    run_state_kv_reserve(m.state, &m.config, n_pp + n_tg + 1);

    double tpp[64], ttg[64];
    int last = 0;
    if (run_pp(ids, n_pp < chunk ? n_pp : chunk, chunk, &m, &sb, tp, logits, &last) < 0) {
        fprintf(stderr, "forward failed\n");   /* the warm-up pass: page in the weights */
        return 1;
    }
    /* The pool's time inside dispatches, its join wait and its dispatch
     * count over the pp phases only (threadpool_load), for the pool line. */
    long long pool_disp = 0, pool_join = 0, pool_n = 0;
    double pp_total = 0.0;
    for (int r = 0; r < reps; r++) {
        long long d0, b0, n0, d1, b1, n1;
        threadpool_load(tp, &d0, &b0, &n0);
        g_all_hash = 0;
        tpp[r] = run_pp(ids, n_pp, chunk, &m, &sb, tp, logits, &last);
        threadpool_load(tp, &d1, &b1, &n1);
        pool_disp += d1 - d0;
        pool_join += b1 - b0;
        pool_n += n1 - n0;
        pp_total += tpp[r];
        if (tpp[r] < 0) { fprintf(stderr, "forward failed\n"); return 1; }
        const unsigned lh = hash_floats(logits, vocab);
        unsigned bh = 0;
        if (batch > 1 && n_tg > 0) {
            /* The other sequences get the same prompt (its KV copied). */
            for (int k = 1; k < batch; k++) {
                m.state = states[k];
                int lk;
                if (run_pp(ids, n_pp, chunk, &m, &sb, tp, logits, &lk) < 0) {
                    fprintf(stderr, "forward failed\n");
                    return 1;
                }
            }
            m.state = states[0];
            bh = 0;
            ttg[r] = run_batch(states, batch, last, n_pp, n_tg, &m, &sb, tp, blogits, &bh) / batch;
            if (ttg[r] < 0) { fprintf(stderr, "forward failed\n"); return 1; }
        } else {
            ttg[r] = n_tg > 0 ? run_tg(last, n_pp, n_tg, &m, tp) : 0.0;
            if (ttg[r] < 0) { fprintf(stderr, "forward failed\n"); return 1; }
        }
        printf("round %d: pp%d %.3f s (%.1f tok/s)", r, n_pp, tpp[r], n_pp / tpp[r]);
        if (n_tg > 0) printf("  tg%d%s %.3f s (%.1f tok/s)", n_tg, batch > 1 ? "xB" : "",
                             ttg[r], n_tg / ttg[r]);
        printf("  next %d logits %08x", last, lh);
        if (batch > 1 && n_tg > 0) printf("  batch logits %08x", bh);
        if (g_all_logits) printf("  all logits %08x", g_all_hash);
        printf("\n");
    }
    tn_step_timing_report(stdout);   /* TN_STEP_TIMING=1: where the forward passes went */
    /* Wall time outside any dispatch ran on the calling thread alone. */
    printf("pool: pp %.1f ms a round, %.1f in %lld dispatches (%.1f us each, join %.1f), "
           "%.1f serial\n", pp_total * 1e3 / reps, pool_disp * 1e-6 / reps, pool_n / reps,
           pool_n ? pool_disp * 1e-3 / pool_n : 0.0, pool_join * 1e-6 / reps,
           (pp_total * 1e9 - (double)pool_disp) * 1e-6 / reps);
    report("pp", n_pp, tpp, reps);
    if (n_tg > 0) report("tg", n_tg, ttg, reps);
    spec_batch_scratch_free(&sb);
    for (int k = 1; k < batch; k++) {
        run_state_free_model(states[k], &m.config, &m.moe_config);
        free(states[k]);
    }
    free(blogits);
    free(g_all_logits);
    free(ids);
    free(logits);
    loaded_model_free(&m);
    threadpool_destroy(tp);
    return 0;
}
