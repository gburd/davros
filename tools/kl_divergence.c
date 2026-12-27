/*
 * kl_divergence.c: llama-perplexity's --kl-divergence for davros, on any
 * backend (the CPU, or a module: cuda, vulkan, hip), so a device's logits
 * can be scored against the CPU's, against another build's or against
 * llama.cpp's on the same tokens.
 *
 * The base file is llama-perplexity's --kl-divergence-base format, read
 * and written byte for byte as llama.cpp 0bc838c does: "_logits_", the
 * chunk length n_ctx (u32), n_vocab and n_chunk (i32), the n_chunk x n_ctx
 * token ids (i32), then per chunk the scored rows' log-probabilities,
 * each row two floats (scale, the smallest kept log-probability) and
 * n_vocab u16 codes, padded to 2 * ((n_vocab + 1) / 2) + 4 u16.
 *
 * As llama-perplexity: each chunk of n_ctx tokens runs from position 0
 * with its first token replaced by BOS when the tokenizer adds one, and
 * the second half is scored: row j (n_ctx / 2 <= j < n_ctx - 1) against
 * token j + 1. The rows run in steps of --rows rows (default: --ctx on the
 * CPU and host, 512 on a device module, as the server's steps) on slot 0 of
 * one part holding every layer.
 *
 * Usage:
 *   build/tools/kl_divergence <model> [--device cpu|host|cuda|...] [--threads T]
 *       [--ctx 512] [--chunks 40] [--rows R] [--n-cpu-moe N]
 *       (--text <file> --save <base>)   write a base from this run's logits
 *     | (--base <base> [--kl-out <f>])  score this run against a base; --kl-out
 *                                       writes each scored row's KL (f32), for
 *                                       tools/kl_bootstrap.py
 * --device host: the batched forward on the loaded model's state, without a
 * part (the CPU part refuses Qwen3.5 and Qwen4); a step's kernels are the
 * CPU server's.
 * --n-cpu-moe N: the MoE split, as the server's: the routed experts of the
 * first N layers on the host (engine/host_ffn), the rest of the part on
 * the device; the device's streamed prompt steps measure where they start.
 * A module is found in $DAVROS_BACKEND_PATH (absolute directories), e.g.
 * DAVROS_BACKEND_PATH=$PWD/build for a CUDA=1 build.  (make build/tools/kl_divergence)
 */
#include "backend/backend.h"
#include "api/server_config.h"
#include "backend/cpu_backend.h"
#include "cli/model_load.h"
#include "engine/host_ffn.h"
#include "core/text_file.h"
#include "kv_cache/kv_quant_ops.h"
#include "kv_cache/kv_strategy.h"
#include "math/simd_dispatch.h"
#include "memory/mapped_file.h"
#include "runtime/xtc_rt.h"
#include "threading/thread_pool.h"
#include "transformer/forward.h"
#include "speculative/spec_scratch.h"
#include "tokenizer/tokenizer.h"
#include "tokenizer/tokenizer_gguf.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const char *model, *device, *text, *save, *base, *kl_out;
    int threads, n_ctx, chunks, rows, cpu_moe;
} KlArgs;

/* The sums llama-perplexity's kl_divergence_result keeps, and every
 * scored row's KL for the percentiles. */
typedef struct {
    double sum_nll, sum_nll2, sum_nll_base, sum_nll_base2, sum_kld, sum_kld2;
    size_t same_top, count;
    float *kld;
} KlStats;

typedef struct {
    const DvBackendOps *ops;
    DvDevice *d;
    DvPart *p;
    HostFfn h;     /* --n-cpu-moe: the host's experts (h.layers NULL: no split) */
    /* --device host: the batched forward on the model's own state, no part
     * (so models the CPU part refuses, Qwen3.5 and Qwen4, run too). */
    LoadedModel *host;
    SpecBatchScratch sb;
    ThreadPool *tp;
    RunState **host_st;   /* [rows] the model's state, each row */
    float *host_logits;   /* [rows][vocab] a step's wanted rows */
} KlDev;

static int parse_args(int argc, char **argv, KlArgs *a) {
    memset(a, 0, sizeof(*a));
    a->device = "cpu";
    a->threads = 4;
    a->n_ctx = 512;
    a->chunks = 40;
    if (argc < 2) return -1;
    a->model = argv[1];
    for (int i = 2; i + 1 < argc; i += 2) {
        const char *k = argv[i], *v = argv[i + 1];
        if (!strcmp(k, "--device")) a->device = v;
        else if (!strcmp(k, "--threads")) a->threads = atoi(v);
        else if (!strcmp(k, "--ctx")) a->n_ctx = atoi(v);
        else if (!strcmp(k, "--chunks")) a->chunks = atoi(v);
        else if (!strcmp(k, "--rows")) a->rows = atoi(v);
        else if (!strcmp(k, "--n-cpu-moe")) a->cpu_moe = atoi(v);
        else if (!strcmp(k, "--text")) a->text = v;
        else if (!strcmp(k, "--save")) a->save = v;
        else if (!strcmp(k, "--base")) a->base = v;
        else if (!strcmp(k, "--kl-out")) a->kl_out = v;
        else return -1;
    }
    /* Without --rows the CPU and host step n_ctx rows; a device module takes the server's
     * steps on a GPU (DAVROS_PARALLEL_BATCH_GPU_DEFAULT rows, as many as the MoE split's
     * PLACEMENT_SPLIT_ROWS_MAX): a part of n_ctx rows holds scratch and logits for each of
     * them, which at a long --ctx is more than the server's part needs (Qwen4-35B as the split
     * at 4096 ran out of an 8 GB card's memory where the server fits). */
    const int on_gpu = strcmp(a->device, "cpu") != 0 && strcmp(a->device, "host") != 0;
    if (a->rows <= 0) a->rows = on_gpu ? DAVROS_PARALLEL_BATCH_GPU_DEFAULT : a->n_ctx;
    if (a->rows > a->n_ctx) a->rows = a->n_ctx;
    if (a->n_ctx < 4 || a->chunks < 1 || a->threads < 1) return -1;
    /* Exactly one mode: write a base from a text, or score against one. */
    return (a->text && a->save && !a->base) || (a->base && !a->text && !a->save) ? 0 : -1;
}

/* llama.cpp's nearest_int (round half to even through the float adder). */
static int nearest_int(float fval) {
    float val = fval + 12582912.f;
    int i;
    memcpy(&i, &val, sizeof(int));
    return (i & 0x007fffff) - 0x00400000;
}

/* A row's log-probabilities in the base file's form, as llama-perplexity's
 * log_softmax writer: codes over the 16 nats below the top logit. */
static void row_to_base(const float *logits, int n_vocab, uint16_t *out) {
    float max_logit = logits[0], min_logit = logits[0];
    for (int i = 1; i < n_vocab; ++i) {
        max_logit = fmaxf(max_logit, logits[i]);
        min_logit = fminf(min_logit, logits[i]);
    }
    min_logit = fmaxf(min_logit, max_logit - 16);
    double sum_exp = 0.0;
    for (int i = 0; i < n_vocab; ++i) sum_exp += expf(logits[i] - max_logit);
    const float log_sum_exp = (float)log(sum_exp);
    const float min_log_prob = min_logit - max_logit - log_sum_exp;
    const float scale = (max_logit - min_logit) / 65535.f;
    memcpy(out, &scale, 4);
    memcpy(out + 2, &min_log_prob, 4);
    out += 4;
    if (scale == 0.0f) {
        memset(out, 0, (size_t)n_vocab * sizeof(uint16_t));
        return;
    }
    const float inv_scale = 1 / scale;
    for (int i = 0; i < n_vocab; ++i)
        out[i] = logits[i] > min_logit
                     ? (uint16_t)nearest_int(inv_scale * (logits[i] - min_logit))
                     : 0;
}

/* Scores a row against its base row, as llama-perplexity's log_softmax
 * reader: KL(base || this run) over the base's kept probabilities, the two
 * NLLs of token tok and whether the top tokens agree. Returns the KL. */
static double row_score(const float *logits, int n_vocab, const uint16_t *base, int tok,
                        KlStats *st) {
    float max_logit = logits[0];
    int imax = 0;
    for (int i = 1; i < n_vocab; ++i)
        if (logits[i] > max_logit) {
            max_logit = logits[i];
            imax = i;
        }
    double sum_exp = 0.0;
    for (int i = 0; i < n_vocab; ++i) sum_exp += expf(logits[i] - max_logit);
    const float log_sum_exp = (float)log(sum_exp);
    float scale, min_log_prob;
    memcpy(&scale, base, 4);
    memcpy(&min_log_prob, base + 2, 4);
    base += 4;
    const float nll = max_logit + log_sum_exp - logits[tok];
    const float nll_base = -(scale * base[tok] + min_log_prob);
    st->sum_nll += nll;
    st->sum_nll2 += (double)nll * nll;
    st->sum_nll_base += nll_base;
    st->sum_nll_base2 += (double)nll_base * nll_base;
    max_logit += log_sum_exp;
    double sum = 0;
    int imax_base = -1;
    float p_log_base_max = 0;
    for (int i = 0; i < n_vocab; ++i) {
        const float p_log_base = scale * base[i] + min_log_prob;
        if (i == 0 || p_log_base > p_log_base_max) {
            p_log_base_max = p_log_base;
            imax_base = i;
        }
        if (p_log_base > -16.f) sum += expf(p_log_base) * (p_log_base - logits[i] + max_logit);
    }
    st->sum_kld += sum;
    st->sum_kld2 += sum * sum;
    st->same_top += imax == imax_base;
    st->kld[st->count++] = (float)sum;
    return sum;
}

/* The base file's header and tokens (n_chunk x n_ctx). Returns the open
 * file positioned at the first chunk's rows, or NULL. */
static FILE *read_base_header(const char *path, uint32_t *n_ctx, int *n_vocab, int *n_chunk,
                              int **tokens) {
    FILE *f = fopen(path, "rb");
    char magic[8];
    *tokens = NULL;
    if (!f || fread(magic, 1, 8, f) != 8 || memcmp(magic, "_logits_", 8) != 0 ||
        fread(n_ctx, 4, 1, f) != 1 || fread(n_vocab, 4, 1, f) != 1 ||
        fread(n_chunk, 4, 1, f) != 1 ||
        *n_ctx < 4 || *n_vocab < 1 || *n_chunk < 1) {
        fprintf(stderr, "%s: not a --kl-divergence-base file\n", path);
        if (f) fclose(f);
        return NULL;
    }
    const size_t nt = (size_t)*n_ctx * (size_t)*n_chunk;
    *tokens = (int *)malloc(nt * sizeof(int));
    if (!*tokens || fread(*tokens, sizeof(int), nt, f) != nt) {
        fprintf(stderr, "%s: short token list\n", path);
        free(*tokens);
        *tokens = NULL;
        fclose(f);
        return NULL;
    }
    return f;
}

/* The text's tokens as llama-perplexity takes them: BOS first when the
 * tokenizer adds one, then the text. Returns the count, or -1. */
static int text_tokens(const char *path, Tokenizer *t, int bos, int **out) {
    size_t rd = 0;
    char *text = tn_read_text_file(path, (size_t)64 << 20, &rd);
    *out = NULL;
    if (!text) {
        fprintf(stderr, "cannot read %s\n", path);
        return -1;
    }
    int *toks = (int *)malloc((rd + 2) * sizeof(int));
    int n = 0;
    if (toks && bos >= 0) toks[n++] = bos;
    const int k = toks ? tokenizer_encode(t, text, rd, toks + n, (int)rd + 1) : -1;
    free(text);
    if (k < 0) {
        fprintf(stderr, "cannot tokenize %s\n", path);
        free(toks);
        return -1;
    }
    *out = toks;
    return n + k;
}

/* One part with every layer of M on the device, one slot of n_ctx
 * positions, steps of up to rows rows. Returns 0, or -1 with a message. */
static void dev_close(KlDev *k);

static int dev_open(KlDev *k, const char *name, LoadedModel *M, int n_ctx, int rows,
                    int cpu_moe, ThreadPool *tp) {
    char err[512] = "";
    memset(k, 0, sizeof(*k));
    if (!strcmp(name, "host")) {
        if (cpu_moe > 0 || !transformer_forward_multi_supported(&M->weights, &M->moe_config) ||
            spec_batch_scratch_alloc(&k->sb, &M->config, rows) != TN_OK) {
            fprintf(stderr, "kl_divergence: --device host cannot run this model\n");
            return -1;
        }
        run_state_kv_reserve(M->state, &M->config, n_ctx);
        k->host_st = (RunState **)malloc((size_t)rows * sizeof(RunState *));
        k->host_logits = (float *)malloc((size_t)rows * (size_t)M->config.vocab_size *
                                         sizeof(float));
        if (!k->host_st || !k->host_logits) {
            dev_close(k);
            return -1;
        }
        k->host = M;
        k->tp = tp;
        return 0;
    }
    if (!strcmp(name, "cpu")) cpu_backend_set_pool(tp);
    k->ops = dv_backend_load(name, err, sizeof(err));
    if (k->ops) k->d = k->ops->open(-1, err, sizeof(err));
    if (k->d && cpu_moe > 0 &&
        host_ffn_init(&k->h, &M->config, &M->weights, &M->moe_config, tp, rows, cpu_moe) != 0)
        snprintf(err, sizeof(err), "--n-cpu-moe %d: the host cannot run this model's experts",
                 cpu_moe);
    const char *why =
        !k->d || (cpu_moe > 0 && !k->h.layers) ? NULL
        : cpu_moe > 0 ? (dv_op_has(k->ops, host_ffn_supported)
                             ? k->ops->host_ffn_supported(k->d, &M->config, &M->weights,
                                                          &M->moe_config)
                             : "the module has no MoE split")
                      : k->ops->supported(k->d, &M->config, &M->weights, &M->moe_config);
    if (why) snprintf(err, sizeof(err), "%s", why);
    if (k->d && !why && (cpu_moe <= 0 || k->h.layers)) {
        DvPartSpec spec;
        memset(&spec, 0, sizeof(spec));
        spec.l0 = 0;
        spec.l1 = M->config.n_layers;
        spec.n_slots = 1;
        spec.max_seq = n_ctx;
        spec.max_rows = rows;
        spec.mc = &M->moe_config;
        spec.host_ffn = cpu_moe > 0 ? &k->h.ffn : NULL;
        k->p = k->ops->part_create(k->d, &M->config, &M->weights, &spec, err, sizeof(err));
    }
    if (k->p) return 0;
    fprintf(stderr, "device %s: %s\n", name, err);
    return -1;
}

static void dev_close(KlDev *k) {
    if (k->host || k->host_st || k->host_logits) {
        spec_batch_scratch_free(&k->sb);
        free(k->host_st);
        free(k->host_logits);
        return;
    }
    if (k->p) k->ops->part_free(k->p);
    if (k->d) k->ops->close(k->d);
    if (k->h.layers) host_ffn_free(&k->h);
}

/* One chunk (tok, n_ctx tokens, BOS already in place) through the part in
 * steps of rows rows: the scored rows' logits [n_ctx - 1 - first][vocab]
 * into out. Returns 0, or -1 when a step failed. */
static int run_chunk(KlDev *k, const int *tok, int n_ctx, int rows, int vocab, float *out) {
    const int first = n_ctx / 2;
    int *pos = (int *)malloc((size_t)n_ctx * sizeof(int));
    int *slot = (int *)malloc((size_t)n_ctx * sizeof(int));
    unsigned char *want = (unsigned char *)malloc((size_t)n_ctx);
    int rc = pos && slot && want ? 0 : -1;
    for (int j = 0; rc == 0 && j < n_ctx; j++) {
        pos[j] = j;
        slot[j] = 0;
        want[j] = j >= first && j < n_ctx - 1;
    }
    for (int j0 = 0; rc == 0 && j0 < n_ctx; j0 += rows) {
        const int n = j0 + rows <= n_ctx ? rows : n_ctx - j0;
        int nw = 0;
        for (int j = j0; j < j0 + n; j++) nw += want[j];
        if (k->host) {
            /* Rows from position 0 restart the state, as a part's slot does. */
            const LoadedModel *M = k->host;
            RunState **sts = k->host_st;
            for (int j = 0; j < n; j++) sts[j] = M->state;
            if (j0 == 0) sw_init(&M->state->sw, M->state->max_seq_len, 0);
            if (transformer_forward_multi_ex(tok + j0, pos + j0, sts, n, want + j0, &M->config,
                                             &M->weights, &k->sb, &M->moe_config, k->tp,
                                             k->host_logits) != TN_OK) {
                rc = -1;
                break;
            }
            if (nw) {
                const int r0 = j0 > first ? j0 - first : 0;
                memcpy(out + (size_t)r0 * vocab, k->host_logits,
                       (size_t)nw * vocab * sizeof(float));
            }
            continue;
        }
        DvStep st = { n, tok + j0, NULL, pos + j0, slot + j0, want + j0, NULL, NULL, NULL, NULL };
        int fd = -1;
        if (k->ops->begin(k->p, &st, &fd) != 0 || (fd >= 0 && dv_fence_wait(fd) != 0)) {
            rc = -1;
            break;
        }
        const float *lg = k->ops->end(k->p);
        if (nw == 0) {
            if (k->ops->abi >= DV_ABI_STEP_STATUS && k->ops->step_failed &&
                k->ops->step_failed(k->p))
                rc = -1;
            continue;
        }
        if (!lg) {
            rc = -1;
            break;
        }
        const int r0 = j0 > first ? j0 - first : 0;
        memcpy(out + (size_t)r0 * vocab, lg, (size_t)nw * vocab * sizeof(float));
    }
    free(pos);
    free(slot);
    free(want);
    return rc;
}

static int cmp_float(const void *a, const void *b) {
    const float x = *(const float *)a, y = *(const float *)b;
    return x < y ? -1 : x > y;
}

/* The mean and standard error of sum / sum2 over n, as llama-perplexity's
 * mean_and_uncertainty. */
static void mean_unc(double sum, double sum2, size_t n, double *mean, double *unc) {
    *mean = sum / (double)n;
    const double var = sum2 / (double)n - *mean * *mean;
    *unc = n > 10 && var > 0 ? sqrt(var / (double)(n - 1)) : 0.0;
}

static void print_stats(KlStats *st) {
    double m, u, mb, ub, kl, klu;
    mean_unc(st->sum_nll, st->sum_nll2, st->count, &m, &u);
    mean_unc(st->sum_nll_base, st->sum_nll_base2, st->count, &mb, &ub);
    mean_unc(st->sum_kld, st->sum_kld2, st->count, &kl, &klu);
    qsort(st->kld, st->count, sizeof(float), cmp_float);
    const size_t n = st->count;
    printf("Mean PPL(Q)   : %10.6f\nMean PPL(base): %10.6f\n", exp(m), exp(mb));
    printf("Mean    KLD: %10.6f +- %10.6f\n", kl, klu);
    printf("Median  KLD: %10.6f\n99.0%%   KLD: %10.6f\nMaximum KLD: %10.6f\n", st->kld[n / 2],
           st->kld[(size_t)(0.99 * (double)(n - 1))], st->kld[n - 1]);
    printf("Same top p : %6.3f +- %5.3f %%\n", 100.0 * (double)st->same_top / (double)n,
           100.0 * sqrt((double)st->same_top * (double)(n - st->same_top) / (double)n / (double)n /
                        (double)(n - 1)));
    printf("Scored rows: %zu\n", n);
}

/* Every chunk through the device: written to the base (save), or scored
 * against it (each row's KL to kl_out when set). Returns 0 or 1. */
static int run_all(KlDev *k, const KlArgs *a, int *tok, int n_chunk, int vocab, int bos, FILE *base,
                   FILE *save, FILE *kl_out) {
    const int n_ctx = a->n_ctx, first = n_ctx / 2, ns = n_ctx - 1 - first;
    const size_t nv = (size_t)(2 * ((vocab + 1) / 2) + 4);
    float *lg = (float *)malloc((size_t)ns * vocab * sizeof(float));
    uint16_t *rows = (uint16_t *)calloc((size_t)ns * nv, sizeof(uint16_t));
    KlStats st;
    memset(&st, 0, sizeof(st));
    st.kld = (float *)malloc((size_t)ns * (size_t)n_chunk * sizeof(float));
    int rc = lg && rows && st.kld ? 0 : 1;
    for (int c = 0; rc == 0 && c < n_chunk; c++) {
        int *ct = tok + (size_t)c * n_ctx;
        const int orig = ct[0];
        if (bos >= 0) ct[0] = bos;
        rc = run_chunk(k, ct, n_ctx, a->rows, vocab, lg) == 0 ? 0 : 1;
        ct[0] = orig;
        if (rc == 0 && save) {
            for (int r = 0; r < ns; r++) row_to_base(lg + (size_t)r * vocab, vocab, rows + r * nv);
            rc = fwrite(rows, sizeof(uint16_t), (size_t)ns * nv, save) == (size_t)ns * nv ? 0 : 1;
        } else if (rc == 0) {
            rc = fread(rows, sizeof(uint16_t), (size_t)ns * nv, base) == (size_t)ns * nv ? 0 : 1;
            for (int r = 0; rc == 0 && r < ns; r++) {
                const float v = (float)row_score(lg + (size_t)r * vocab, vocab, rows + r * nv,
                                                 ct[first + r + 1], &st);
                if (kl_out && fwrite(&v, sizeof(v), 1, kl_out) != 1) rc = 1;
            }
            printf("chunk %d: KLD %.6f\n", c + 1, st.sum_kld / (double)st.count);
        }
        if (rc) fprintf(stderr, "chunk %d failed\n", c + 1);
    }
    if (rc == 0 && !save) print_stats(&st);
    free(lg);
    free(rows);
    free(st.kld);
    return rc;
}

/* The tokens to run, n_chunk chunks of n_ctx: from the base, or the
 * text's (then the base's header goes out first). Returns the open base
 * (score mode), NULL in save mode; *tok NULL on failure. */
static FILE *load_tokens(const KlArgs *a, Tokenizer *t, const Config *cfg, int bos, FILE *save,
                         int **tok, int *n_chunk) {
    if (a->base) {
        uint32_t n_ctx;
        int n_vocab;
        FILE *f = read_base_header(a->base, &n_ctx, &n_vocab, n_chunk, tok);
        if (f && ((int)n_ctx != a->n_ctx || n_vocab != cfg->vocab_size)) {
            fprintf(stderr, "%s: n_ctx %u, vocabulary %d; this run %d, %d\n", a->base, n_ctx,
                    n_vocab, a->n_ctx, cfg->vocab_size);
            free(*tok);
            *tok = NULL;
        }
        if (*tok && *n_chunk > a->chunks) *n_chunk = a->chunks;
        return f;
    }
    const int n = text_tokens(a->text, t, bos, tok);
    *n_chunk = n / a->n_ctx < a->chunks ? n / a->n_ctx : a->chunks;
    const uint32_t nc = (uint32_t)a->n_ctx;
    const int vocab = cfg->vocab_size, ch = *n_chunk;
    const size_t nt = (size_t)ch * nc;
    if (*tok && (ch < 1 || fwrite("_logits_", 1, 8, save) != 8 || fwrite(&nc, 4, 1, save) != 1 ||
                 fwrite(&vocab, 4, 1, save) != 1 || fwrite(&ch, 4, 1, save) != 1 ||
                 fwrite(*tok, sizeof(int), nt, save) != nt)) {
        fprintf(stderr, "%s: %d tokens, %d chunk(s): cannot write the header\n", a->save, n, ch);
        free(*tok);
        *tok = NULL;
    }
    return NULL;
}

int main(int argc, char **argv) {
    KlArgs a;
    if (parse_args(argc, argv, &a) != 0) {
        fprintf(stderr, "usage: %s <model> [--device D] [--threads T] [--ctx N] [--chunks C] "
                "[--rows R] [--n-cpu-moe N] (--text <file> --save <base> | --base <base> "
                "[--kl-out <f>])\n",
                argv[0]);
        return 2;
    }
    tn_simd_init();
    if (davros_rt_init() != 0) return 1;
    /* The hint as --ctx-size: the loader's x8 expert repack then decides as
     * for a server asked for this context (gguf_loader.c ex8_kv_ok). */
    KVStrategyOptions kv_opt = { a.n_ctx, 0.0f, KV_TYPE_F32, NULL, 0 };
    kv_strategy_set_options(&kv_opt);
    ThreadPool *tp = threadpool_create(a.threads);
    static LoadedModel M;
    static Tokenizer t;
    /* A device's upload reads GGUF rows, as a --device server loads them;
     * the CPU's runs (cpu, host) take the CPU's repacks. */
    const int on_cpu = !strcmp(a.device, "cpu") || !strcmp(a.device, "host");
    weights_gguf_set_r16_defer(!on_cpu);
    const TernaryError le = tp ? load_gguf_model(&M, a.model, false, a.n_ctx, tp, false) : TN_OK;
    weights_gguf_set_r16_defer(0);
    if (!tp || le != TN_OK ||
        tokenizer_load_from_gguf(&t, &M.gguf_hdr) != TN_OK) {
        fprintf(stderr, "cannot load %s and its tokenizer\n", a.model);
        return 1;
    }
    const int bos = !t.add_bos_token ? -1 : M.config.bos_token_id >= 0 ? M.config.bos_token_id
                                                                       : t.bos_token_id;
    FILE *save = a.save ? fopen(a.save, "wb") : NULL;
    FILE *kl_out = a.kl_out ? fopen(a.kl_out, "wb") : NULL;
    int *tok = NULL, n_chunk = 0, rc = 1;
    FILE *base = NULL;
    if ((a.save && !save) || (a.kl_out && !kl_out))
        fprintf(stderr, "cannot write %s\n", a.save && !save ? a.save : a.kl_out);
    else
        base = load_tokens(&a, &t, &M.config, bos, save, &tok, &n_chunk);
    KlDev k;
    if (tok && dev_open(&k, a.device, &M, a.n_ctx, a.rows, a.cpu_moe, tp) == 0) {
        mapped_file_read_in();   /* as the CLI and the server do once the device part is sized */
        printf("kl_divergence: %s on %s, %d chunk(s) of %d, steps of %d rows, BOS %d\n", a.model,
               a.device, n_chunk, a.n_ctx, a.rows, bos);
        if (k.p) printf("kl_divergence: the part holds %.2f GB of device memory\n",
                        k.ops->part_memory(k.p) / 1e9);
        rc = run_all(&k, &a, tok, n_chunk, M.config.vocab_size, bos, base, save, kl_out);
        dev_close(&k);
    }
    if (save && fclose(save) != 0) rc = 1;
    if (kl_out && fclose(kl_out) != 0) rc = 1;
    if (base) fclose(base);
    free(tok);
    tokenizer_free(&t);
    loaded_model_free(&M);
    threadpool_destroy(tp);
    return rc;
}
