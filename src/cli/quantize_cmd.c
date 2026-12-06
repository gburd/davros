/*
 * cli/quantize_cmd.c: see cli/quantize_cmd.h.
 */
#include "cli/quantize_cmd.h"
#include "cli/model_load.h"
#include "core/text_file.h"
#include "math/simd_dispatch.h"
#include "threading/cpu_probe.h"
#include "tokenizer/tokenizer_gguf.h"
#include "quant/imatrix_collect.h"
#include "quant/quant_mix.h"
#include "quant/requant.h"
#include "tokenizer/tokenizer.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void usage(void) {
    printf("Usage: davros --quantize <in.gguf|hf-dir> <out.gguf> --type <TYPE> [options]\n"
           "  Writes a GGUF with llama.cpp's quantizers and mixes (byte-identical to\n"
           "  llama-quantize for the same source, type, overrides and imatrix).\n"
           "  --type <TYPE>              Q4_K_M (= Q4_K), Q4_K_S, Q5_K_M (= Q5_K), Q5_K_S, Q6_K,\n"
           "                             Q3_K_S, Q3_K_M (= Q3_K), Q3_K_L, Q2_K, Q2_K_S, Q8_0,\n"
           "                             Q4_0, Q4_1, Q5_0, Q5_1, F16, BF16, F32;\n"
           "                             TR1, TR2, TR3, TR4: LookAtMyQuant trellis codes at 1-4\n"
           "                             bits for the attention and FFN projections (Q8_0 for\n"
           "                             the embedding and output head); davros-only files\n"
           "  --tensor-type <name=TYPE>  tensors with name as whole dot-separated parts of\n"
           "                             theirs get TYPE (output: output.weight only; repeatable)\n"
           "  --imatrix <file>           importance matrix (llama.cpp GGUF or .dat imatrix)\n"
           "  --pure                     every quantized tensor gets TYPE (no mix)\n"
           "  --allow-requantize         allow a quantized source tensor to be requantized\n"
           "  --threads <N>              quantize on N threads (default: as --threads 0)\n"
           "  --calib <text>             trellis types: encode by block LDLQ, weighting the\n"
           "                             error by each projection's inputs on this text\n"
           "  --calib-chunks <N>         chunks of 512 tokens of --calib to use (default 32)\n");
}

int quantize_cmd_wanted(int argc, char **argv) {
    return argc > 1 && strcmp(argv[1], "--quantize") == 0;
}

/* name=TYPE, the name lowercased as llama-quantize stores it. */
static int add_override(RequantOptions *o, char *arg) {
    char *eq = strchr(arg, '=');
    if (!eq || eq == arg || !eq[1]) {
        fprintf(stderr, "Error: --tensor-type wants name=TYPE, got '%s'\n", arg);
        return -1;
    }
    if (o->n_ov == REQUANT_MAX_OVERRIDES) {
        fprintf(stderr, "Error: at most %d --tensor-type overrides\n", REQUANT_MAX_OVERRIDES);
        return -1;
    }
    *eq = '\0';
    int t = qmix_type_parse(eq + 1);
    if (t < 0) {
        fprintf(stderr, "Error: --tensor-type %s: unknown or unsupported type '%s'\n", arg, eq + 1);
        return -1;
    }
    for (char *c = arg; *c; c++) *c = (char)tolower((unsigned char)*c);
    o->ov[o->n_ov].pattern = arg;
    o->ov[o->n_ov].type = t;
    o->n_ov++;
    return 0;
}

typedef struct {
    const char *calib;
    int chunks;
} CalibArgs;

static int parse(RequantOptions *o, CalibArgs *ca, int argc, char **argv) {
    const char *type = NULL;
    for (int i = 4; i < argc; i++) {
        int more = i + 1 < argc;
        if (strcmp(argv[i], "--type") == 0 && more) type = argv[++i];
        else if (strcmp(argv[i], "--imatrix") == 0 && more) o->imatrix_path = argv[++i];
        else if (strcmp(argv[i], "--threads") == 0 && more) o->threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--pure") == 0) o->pure = 1;
        else if (strcmp(argv[i], "--allow-requantize") == 0) o->allow_requantize = 1;
        else if (strcmp(argv[i], "--calib") == 0 && more) ca->calib = argv[++i];
        else if (strcmp(argv[i], "--calib-chunks") == 0 && more) ca->chunks = atoi(argv[++i]);
        else if (strcmp(argv[i], "--tensor-type") == 0 && more) {
            if (add_override(o, argv[++i]) != 0) return -1;
        } else {
            fprintf(stderr, "Error: --quantize: unknown argument %s\n", argv[i]);
            return -1;
        }
    }
    if (!type) {
        fprintf(stderr, "Error: --quantize needs --type\n");
        return -1;
    }
    if (qmix_ftype_parse(type, &o->ftype, NULL) != 0) {
        fprintf(stderr, "Error: --type %s is not a type davros writes\n", type);
        return -1;
    }
    if (o->threads < 0) {
        fprintf(stderr, "Error: --threads must be >= 0\n");
        return -1;
    }
    if (ca->chunks < 1 || ca->chunks > 4096) {
        fprintf(stderr, "Error: --calib-chunks must be 1..4096\n");
        return -1;
    }
    return 0;
}

/* The source model, loaded to measure the calibration inputs. */
typedef struct {
    LoadedModel lm;
    Tokenizer t;
    int *toks;
    ThreadPool *tp;
    TrhSource src;
} CalibModel;

static void calib_free(CalibModel *c) {
    tokenizer_free(&c->t);
    free(c->toks);
    if (c->tp) threadpool_destroy(c->tp);
    loaded_model_free(&c->lm);
}

/* Loads o->in_path and tokenizes chunks * 512 tokens of the text.  0, or
 * -1 with a message. */
static int calib_load(CalibModel *c, const RequantOptions *o, const CalibArgs *ca) {
    enum { N_CTX = 512 };
    memset(c, 0, sizeof(*c));
    tn_simd_init();
    const int threads = o->threads > 0 ? o->threads : tn_get_optimal_thread_count();
    c->tp = threads > 1 ? threadpool_create(threads) : NULL;
    if (load_gguf_model(&c->lm, o->in_path, false, N_CTX, c->tp, false) != TN_OK) return -1;
    if (tokenizer_load_from_gguf(&c->t, &c->lm.gguf_hdr) != TN_OK) {
        fprintf(stderr, "Error: --calib: the source has no tokenizer\n");
        return -1;
    }
    size_t len = 0;
    char *text = tn_read_text_file(ca->calib, (size_t)64 << 20, &len);
    if (!text) {
        fprintf(stderr, "Error: cannot read %s (must be 1 B..64 MiB)\n", ca->calib);
        return -1;
    }
    /* A token is rarely more than 16 bytes: read no more text than the chunks need. */
    if (len > (size_t)ca->chunks * N_CTX * 16) len = (size_t)ca->chunks * N_CTX * 16;
    c->toks = malloc(sizeof(int) * (len + 1));
    const int got = c->toks ? tokenizer_encode(&c->t, text, len, c->toks, (int)len + 1) : -1;
    free(text);
    const int chunks = got < 0 ? 0 : (got / N_CTX < ca->chunks ? got / N_CTX : ca->chunks);
    if (chunks < 1) {
        fprintf(stderr, "Error: --calib %s has fewer than %d tokens\n", ca->calib, N_CTX);
        return -1;
    }
    const Config *cfg = &c->lm.config;
    c->src = (TrhSource){ cfg, &c->lm.weights, &c->lm.moe_config, c->lm.state, c->toks, N_CTX,
                          chunks, cfg->bos_token_id >= 0 ? cfg->bos_token_id : c->t.bos_token_id };
    if (!trh_supported(&c->src)) {
        fprintf(stderr, "Error: --calib measures dense models on the batched CPU forward only\n");
        return -1;
    }
    printf("calibration: %d chunks of %d tokens from %s\n", chunks, N_CTX, ca->calib);
    return 0;
}

int quantize_cmd_run(int argc, char **argv) {
    if (argc < 4 || argv[2][0] == '-' || argv[3][0] == '-') {
        usage();
        return argc > 2 && (strcmp(argv[2], "--help") == 0 || strcmp(argv[2], "-h") == 0) ? 0 : 1;
    }
    RequantOptions o;
    memset(&o, 0, sizeof(o));
    o.in_path = argv[2];
    o.out_path = argv[3];
    CalibArgs ca = { NULL, 32 };
    if (parse(&o, &ca, argc, argv) != 0) return 1;
    if (!ca.calib) return requant_run(&o);
    CalibModel cm;
    int rc = 1;
    if (calib_load(&cm, &o, &ca) == 0) {
        o.calib = &cm.src;
        rc = requant_run(&o);
    }
    calib_free(&cm);
    return rc;
}

/* ── --imatrix-collect ─────────────────────────────────────────────────── */

typedef struct {
    ImatrixRun *run;
    const int *toks;
    int n;
    ImatSet set;
    TernaryError err;
} ImatJob;

static void imat_progress(int chunk, void *job) {
    char piece[32];
    snprintf(piece, sizeof(piece), "[%d]", chunk + 1);
    (void)cli_job_emit(piece, job);
}

/* Device thread: the whole measurement as one engine job. */
static void imat_job(EngineJob *job, void *arg) {
    ImatJob *ij = (ImatJob *)arg;
    const ImatrixRun *r = ij->run;
    const Tokenizer *t = r->t;
    int bos = !t->add_bos_token ? -1 : (r->cfg->bos_token_id >= 0 ? r->cfg->bos_token_id : t->bos_token_id);
    ImatCollectOptions o = { r->args->ppl_ctx, r->args->ppl_chunks, bos, r->args->imatrix_collect,
                             &job->cancel };
    ij->err = imatrix_collect(ij->toks, ij->n, &o, r->hdr, r->cfg, r->w, r->s, r->mc, r->tp,
                              imat_progress, job, &ij->set);
    job->stats.finish_reason = ij->err == TN_OK ? GEN_FINISH_STOP : GEN_FINISH_ERROR;
}

static int print_piece(const char *piece, void *ud) {
    (void)ud;
    fputs(piece, stdout);
    fflush(stdout);
    return 0;
}

/* For a MoE model: how many routed experts the text reached, over all
 * layers (an expert no row picked keeps the quantizer's flat weights). */
static void print_expert_coverage(const ImatSet *s) {
    long long seen = 0, total = 0;
    int tensors = 0;
    for (int i = 0; i < s->n; i++) {
        const ImatEntry *e = &s->e[i];
        if (e->n_mat < 2) continue;
        tensors++;
        for (int m = 0; m < e->n_mat; m++) seen += e->counts[m] > 0;
        total += e->n_mat;
    }
    if (tensors)
        printf("imatrix: %d expert tensors, %lld of %lld experts saw rows\n", tensors, seen, total);
}

int imatrix_collect_mode(CliApp *app, void *arg) {
    ImatrixRun *r = (ImatrixRun *)arg;
    const char *path = r->args->imatrix_collect;
    const char *out = r->args->imatrix_out ? r->args->imatrix_out : "imatrix.gguf";
    size_t rd = 0;
    char *text = tn_read_text_file(path, (size_t)64 << 20, &rd);
    if (!text) {
        fprintf(stderr, "Error: cannot read %s (must be 1 B..64 MiB)\n", path);
        return 1;
    }
    int *toks = malloc((rd + 2) * sizeof(int));
    int rc = 1, n = 0;
    ImatJob ij;
    memset(&ij, 0, sizeof(ij));
    ij.run = r;
    ij.err = TN_ERR_UNSUPPORTED;
    /* As llama-imatrix: the whole text tokenized with BOS, then chunked. */
    if (toks && r->t->add_bos_token) {
        int bos = r->cfg->bos_token_id >= 0 ? r->cfg->bos_token_id : r->t->bos_token_id;
        if (bos >= 0) toks[n++] = bos;
    }
    int k = toks ? tokenizer_encode(r->t, text, rd, toks + n, (int)rd + 1) : -1;
    if (k < 0) {
        fprintf(stderr, "Error: could not tokenize %s\n", path);
    } else {
        ij.toks = toks;
        ij.n = n + k;
        printf("imatrix: %d tokens, chunks of %d\n", ij.n, r->args->ppl_ctx);
        if (cli_job_run(app, imat_job, &ij, NULL, print_piece, NULL, NULL) != 0)
            fprintf(stderr, "\nError: the engine did not run the imatrix job\n");
        else if (ij.err == TN_OK && imat_save(&ij.set, out) == 0) {
            printf("\nimatrix: %d chunks, %d matrices -> %s\n", ij.set.chunk_count, ij.set.n, out);
            print_expert_coverage(&ij.set);
            rc = 0;
        }
    }
    imat_free(&ij.set);
    free(toks);
    free(text);
    return rc;
}
