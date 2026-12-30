#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "core/platform.h"
#include "core/config.h"
#include "core/moe_config.h"
#include "core/moe_weights.h"
#include "core/weights.h"
#include "core/run_state.h"
#include "core/lora.h"
#include "core/hardware_profile.h"
#include "core/calibration.h"
#include "core/text_file.h"
#include "core/debug.h"
#include "memory/mapped_file.h"
#include "memory/aligned_alloc.h"
#include "kv_cache/kv_strategy.h"
#include "kv_cache/kvstore.h"
#include "kv_cache/kv_quant_ops.h"
#include "kv_cache/prompt_store.h"
#include "threading/thread_pool.h"
#include "threading/cpu_probe.h"
#include "tokenizer/tokenizer.h"
#include "tokenizer/tokenizer_gguf.h"
#include "cli/config_cmd.h"
#include "api/conn_io.h"
#include "cli/batch_cmd.h"
#include "cli/args.h"
#include "transformer/attn_tiled.h"
#include "threading/cache_probe.h"
#include "runtime/xtc_rt.h"
#include "core/log.h"
#include "cli/device_setup.h"
#include "backend/backend.h"
#include "api/engine_child.h"
#include "api/otlp.h"
#include <xtc_xproc.h>
#include "sampling/watermark_text.h"
#include "sampling/gbnf.h"
#include "reasoning/best_of.h"
#include "reasoning/mcts.h"
#include "reasoning/prm.h"
#include "distributed/dist_plan.h"
#include "distributed/dist_worker.h"
#include "update/update_check.h"
#include "update/update_svr.h"
#include "math/rope.h"
#include "eval/perplexity.h"
#include "cli/eval_cmd.h"
#include "transformer/embed.h"
#include "cli/model_load.h"
#include "cli/fit_cmd.h"
#include "core/isa_check.h"
#include "math/kernel_copies.h"
#include "cli/quantize_cmd.h"
#include "api/served_model.h"
#include "cli/repl.h"
#include "cli/progress.h"
#include "cli/banner.h"
#include "cli/color.h"
#include "cli/cli_app.h"
#include "transformer/generate.h"
#include "transformer/forward.h"
#include "speculative/draft_model.h"
#include "speculative/spec_decode.h"
#include "math/simd_dispatch.h"

/* Phase 15 RAG */
#include "rag/rag_context.h"
#include "rag/vector_db.h"
#include "rag/embedder.h"

/* Phase 34 Multimodal (pipeline extracted to multimodal/vision_pipeline.c
 * in Phase 22.2 — see include/multimodal/vision_pipeline.h) */
#include "multimodal/vision_pipeline.h"

/* Phase 34.2 GGUF loader */
#include "core/gguf_reader.h"
#include "core/gguf_loader.h"
#include "transformer/moe_stream.h"

/* Phase 21: OpenAI-compatible API server */
#include "api/api_server.h"
#include "core/compat.h"

/* Version is injected unquoted by the build (-DDAVROS_VERSION, see Makefile) and
 * stringified here; falls back to "dev" for builds that don't pass it
 * (e.g. plain `make debug`). Two-level macro so the token is expanded first. */
#ifndef DAVROS_VERSION
#define DAVROS_VERSION dev
#endif
#define DAVROS_STRINGIFY2(x) #x
#define DAVROS_STRINGIFY(x) DAVROS_STRINGIFY2(x)
#define DAVROS_VERSION_STR DAVROS_STRINGIFY(DAVROS_VERSION)


/* --perplexity: tokenize the file (BOS-prefixed, no chat template), score it
 * like llama-perplexity and print running + final PPL. The scoring runs as
 * one engine job (cli/cli_app.h); its progress comes back as text pieces. */
typedef struct {
    const CliArgs            *args;
    const Config             *p;
    const TransformerWeights *w;
    RunState                 *s;
    const MoEConfig          *mc;
    Tokenizer                *t;
    ThreadPool               *tp;
    int                      *toks;
    int                       n;
    PplOptions                opt;
    TernaryError              err;
    PplResult                 r;
} PplRun;

/* Device thread: the running estimate after each chunk, for the mode's proc. */
static void ppl_progress(int chunk, const PplResult *r, void *job) {
    char piece[64];
    snprintf(piece, sizeof(piece), "[%d]%.4f,", chunk + 1, r->ppl);
    (void)cli_job_emit(piece, job);
}

static void ppl_job(EngineJob *job, void *arg) {
    PplRun *pr = (PplRun *)arg;
    pr->opt.abort = &job->cancel;   /* Ctrl-C: stop at the next pass, not the end of the file */
    pr->err = perplexity_eval(pr->toks, pr->n, &pr->opt, pr->p, pr->w, pr->s, pr->mc, pr->tp,
                              ppl_progress, job, &pr->r);
    job->stats.finish_reason = pr->err == TN_OK ? GEN_FINISH_STOP : GEN_FINISH_ERROR;
}

static int stdout_piece(const char *piece, void *ud);

/* The mode's proc. Returns 0 when a result was printed, 130 when Ctrl-C
 * cancelled the run, 1 otherwise (the exit code). */
static int perplexity_mode(CliApp *app, void *arg) {
    PplRun *pr = (PplRun *)arg;
    const CliArgs *args = pr->args;
    size_t rd = 0;
    char *text = tn_read_text_file(args->perplexity_file, (size_t)64 << 20, &rd);
    if (!text) { fprintf(stderr, "Error: cannot read %s (must be 1 B..64 MiB)\n", args->perplexity_file); return 1; }
    int *toks = (int *)malloc((rd + 2) * sizeof(int));
    if (!toks) { free(text); return 1; }
    int rc = 1;
    const Tokenizer *t = pr->t;
    int bos = !t->add_bos_token ? -1 : (pr->p->bos_token_id >= 0 ? pr->p->bos_token_id : t->bos_token_id);
    int n = 0;
    if (bos >= 0) toks[n++] = bos;
    int k = tokenizer_encode(pr->t, text, rd, toks + n, (int)rd + 1);
    if (k < 0) {
        fprintf(stderr, "Error: could not tokenize %s\n", args->perplexity_file);
    } else {
        n += k;
        PplOptions opt = { args->ppl_ctx, args->ppl_chunks, bos, NULL };
        printf("perplexity: %d tokens, n_ctx %d, %d chunk(s)\n", n,
               opt.n_ctx < pr->s->max_seq_len ? opt.n_ctx : pr->s->max_seq_len,
               args->ppl_chunks > 0 && args->ppl_chunks < n / opt.n_ctx ? args->ppl_chunks : n / opt.n_ctx);
        fflush(stdout);
        pr->toks = toks;
        pr->n = n;
        pr->opt = opt;
        pr->err = TN_ERR_UNSUPPORTED;
        memset(&pr->r, 0, sizeof(pr->r));
        if (cli_job_run(app, ppl_job, pr, NULL, stdout_piece, NULL, NULL) != 0) {
            fprintf(stderr, "\nError: the engine did not run the perplexity job\n");
        } else if (pr->r.cancelled) {
            fprintf(stderr, "\nperplexity: cancelled after %d chunk(s); no result\n", pr->r.n_chunks);
            rc = 130;
        } else if (pr->err == TN_ERR_SOCKET_CREATE) {
            fprintf(stderr, "\nError: a --remote-layers worker failed after %d chunk(s); no result\n",
                    pr->r.n_chunks);
        } else if (pr->err != TN_OK) {
            fprintf(stderr, "\nError: perplexity needs at least --ppl-ctx (%d) tokens\n", opt.n_ctx);
        } else {
            printf("\nFinal estimate: PPL = %.4f +/- %.5f  (%d tokens scored, %d chunks, %.1f s)\n",
                   pr->r.ppl, pr->r.ppl_err, pr->r.n_scored, pr->r.n_chunks, pr->r.seconds);
            rc = 0;
        }
    }
    free(text);
    free(toks);
    return rc;
}

/* --embed: each line of the text embedded as one engine job, the vectors
 * printed one line each (llama-embedding's raw output, embd_normalize 2). */
typedef struct {
    const CliArgs *args;
    const Config *p;
    const TransformerWeights *w;
    const MoEConfig *mc;
    RunState *s;
    Tokenizer *t;
    ThreadPool *tp;
    int rc;
} EmbedRun;

static int job_aborted(void *job) { return engine_job_cancelled((EngineJob *)job); }

/* --server: the adapters requests pick from (multi-LoRA, ROADMAP 3.8). A
 * bare --lora path is the default adapter, named after its file; each
 * --lora name=path is loaded under its name. Returns 0, or -1 (said why). */
static int server_loras(ApiContext *ctx, const CliArgs *a, const Config *p, const MoEConfig *mc) {
    int q_dim, kv_dim;
    lora_registry_shape(p, mc, &q_dim, &kv_dim);
    if (lora_registry_init(&ctx->loras, p->dim, q_dim, kv_dim, p->hidden_dim, p->n_layers) != 0) {
        fprintf(stderr, "Error: could not set up the LoRA adapters\n");
        return -1;
    }
    ctx->loras.max = a->lora_max;
    char why[160];
    if (a->lora_path) {
        const char *base = strrchr(a->lora_path, '/');
        char name[LORA_NAME_MAX];
        snprintf(name, sizeof(name), "%s", base ? base + 1 : a->lora_path);
        char *dot = strstr(name, ".lora.bin");
        if (dot) *dot = '\0';
        if (lora_registry_load(&ctx->loras, name, a->lora_path, LORA_REG_DEFAULT | LORA_REG_PINNED, why,
                               sizeof(why)) != 0) {
            fprintf(stderr, "Error: --lora %s: %s\n", a->lora_path, why);
            return -1;
        }
        printf("[lora] %s: default adapter (%s)\n", name, a->lora_path);
    }
    for (int i = 0; i < a->num_loras; i++) {
        char name[LORA_NAME_MAX];
        const char *eq = strchr(a->lora_spec[i], '=');
        size_t n = (size_t)(eq - a->lora_spec[i]);
        snprintf(name, sizeof(name), "%.*s", (int)(n < sizeof(name) ? n : sizeof(name) - 1), a->lora_spec[i]);
        if (n >= sizeof(name) ||
            lora_registry_load(&ctx->loras, name, eq + 1, LORA_REG_PINNED, why, sizeof(why)) != 0) {
            fprintf(stderr, "Error: --lora %s: %s\n", a->lora_spec[i], n >= sizeof(name) ? "name too long" : why);
            return -1;
        }
        printf("[lora] %s: %s\n", name, eq + 1);
    }
    return 0;
}

/* --serve-model, --models-dir, --keep-alive, --models-memory-mb: the
 * served-model registry, and the --serve-model models loaded (pinned).
 * Returns 0, or -1 after an error message. */
/* --serve-model name=path[,draft=path][,device=D][,ngl=N][,placement=M][,ctx_size=N]:
 * the name and the path into name and path, and spec's fields pointing
 * into keys (keys_cap bytes; NULL: not given). Each key is checked as its
 * primary flag checks it (served_model_spec_check). Returns 0, or -1 with
 * why (a name too long, an unknown key, an empty or invalid value). */
static int serve_model_split(const char *value, char *name, size_t name_cap, char *path,
                             size_t path_cap, ModelLoadSpec *spec, char *keys, size_t keys_cap,
                             char *why, size_t why_cap) {
    const char *eq = strchr(value, '=');
    size_t n = (size_t)(eq - value);
    if (n >= name_cap) { snprintf(why, why_cap, "name too long"); return -1; }
    snprintf(name, name_cap, "%.*s", (int)n, value);
    const char *rest = eq + 1, *comma = strchr(rest, ',');
    size_t pl = comma ? (size_t)(comma - rest) : strlen(rest);
    if (pl == 0 || pl >= path_cap) { snprintf(why, why_cap, "expected <name>=<path>"); return -1; }
    snprintf(path, path_cap, "%.*s", (int)pl, rest);
    memset(spec, 0, sizeof(*spec));
    if (!comma) return 0;
    /* The keys after the path, copied into keys with each ',' a NUL, so
     * spec's fields are strings of their own. A piece without '=' after
     * device= is the next entry of its device list (device=vulkan:0,
     * vulkan:1): its comma goes back. */
    if (strlen(comma + 1) >= keys_cap) { snprintf(why, why_cap, "too long"); return -1; }
    snprintf(keys, keys_cap, "%s", comma + 1);
    const char **last = NULL;
    for (char *k = keys; k;) {
        char *next = strchr(k, ',');
        if (next) *next++ = '\0';
        char *v = strchr(k, '=');
        if (!v && *k && last == &spec->device) {
            k[-1] = ',';
            k = next;
            continue;
        }
        const char **field = NULL;
        if (v) *v++ = '\0';
        if (v && strcmp(k, "draft") == 0) field = &spec->draft;
        else if (v && strcmp(k, "device") == 0) field = &spec->device;
        else if (v && strcmp(k, "ngl") == 0) field = &spec->gpu_layers;
        else if (v && strcmp(k, "placement") == 0) field = &spec->placement;
        else if (v && strcmp(k, "ctx_size") == 0) field = &spec->ctx_size;
        if (!field || !*v || *field) {
            snprintf(why, why_cap, "after the path, ,draft=, ,device=, ,ngl=, ,placement= and "
                     ",ctx_size= are known, each once with a value (got \"%s\")", comma);
            return -1;
        }
        *field = v;
        last = field;
        k = next;
    }
    return served_model_spec_check(spec, why, why_cap);
}

static int server_models(ApiContext *ctx, const CliArgs *a) {
    if (!a->num_serve_models && !a->models_dir) return 0;
    if (a->parallel < 2) {
        fprintf(stderr, "Error: --serve-model and --models-dir need --parallel 2 or more (each model "
                        "runs on a batched CPU engine)\n");
        return -1;
    }
    /* The budget counts each model's mapped files with its KV. A cgroup at
     * its limit leaves 0, which the registry reads as no budget: 1. */
    const tn_i64 mappable = tn_get_mappable_ram();
    size_t budget = a->models_memory_mb > 0 ? (size_t)a->models_memory_mb << 20
                                            : (size_t)(mappable ? mappable : 1);
    /* --isolate-engine: the server's registry holds the budget and evicts;
     * the engine process loads and unloads as the server says. */
    if (engine_child_is()) budget = 0;
    ModelLoaderOps ops = served_model_ops(ctx);
    if (model_registry_init(&ctx->models, &ops, budget) != 0 ||
        xtc_gate_create(&ctx->models_gate) != XTC_OK ||
        xtc_notify_create(NULL, &ctx->models_note) != XTC_OK) {
        fprintf(stderr, "Error: could not set up the model registry\n");
        return -1;
    }
    pthread_mutex_init(&ctx->models_mu, NULL);
    ctx->models_on = 1;
    ctx->keep_alive_ns = engine_child_is() ? 0 : (long long)a->keep_alive_s * 1000000000LL;
    if (a->models_dir) ctx->models_dir = strdup(a->models_dir);
    for (int i = 0; i < a->num_serve_models; i++) {
        char name[MODEL_NAME_MAX], path[4096], keys[4096], why[512];
        ModelLoadSpec spec;
        int bad = serve_model_split(a->serve_model[i], name, sizeof(name), path, sizeof(path),
                                    &spec, keys, sizeof(keys), why, sizeof(why)) != 0;
        spec.name = name;
        if (bad || model_registry_load(&ctx->models, name, path, &spec, MODEL_REG_PINNED, why,
                                       sizeof(why)) != MODEL_REG_OK) {
            fprintf(stderr, "Error: --serve-model %s: %s\n", a->serve_model[i], why);
            return -1;
        }
        printf("[models] %s: %s%s%s%s%s%s\n", name, path, spec.draft ? " (draft " : "",
               spec.draft ? spec.draft : "", spec.draft ? ")" : "",
               spec.device ? ", device " : "", spec.device ? spec.device : "");
    }
    return 0;
}

static void embed_job(EngineJob *job, void *arg) {
    EmbedRun *er = (EmbedRun *)arg;
    const char *text = er->args->embed_text;
    const int cap = (int)strlen(text) + 4;
    int *ids = (int *)malloc((size_t)cap * sizeof(int));
    float *v = (float *)malloc((size_t)er->p->dim * sizeof(float));
    char *line = (char *)malloc((size_t)er->p->dim * 16 + 2);
    er->rc = ids && v && line ? 0 : 1;
    for (const char *s0 = text; er->rc == 0 && *s0;) {
        const char *nl = strchr(s0, '\n');
        size_t len = nl ? (size_t)(nl - s0) : strlen(s0);
        int n = embed_tokenize(er->p, er->t, s0, len, ids, cap);
        if (n <= 0 || embed_ids(er->p, er->w, er->mc, er->s, ids, n, v, er->tp, job_aborted, job) != TN_OK) {
            er->rc = 1;
            break;
        }
        size_t at = 0;
        for (int i = 0; i < er->p->dim; i++)
            at += (size_t)snprintf(line + at, 16, "%s%.6f", i ? " " : "", (double)v[i]);
        line[at++] = '\n';
        line[at] = '\0';
        (void)cli_job_emit(line, job);
        s0 += len + (nl ? 1 : 0);
    }
    free(ids); free(v); free(line);
    job->stats.finish_reason = er->rc == 0 ? GEN_FINISH_STOP : GEN_FINISH_ERROR;
}

/* --calibrate and the first-run calibration (ROADMAP 2.8): the sweep runs
 * as the CLI app's one exclusive engine job, on the device thread, before
 * any model is loaded (the engine reads no model of its own). */
typedef struct {
    TnCalibrationResult    *calib;
    const TnHardwareProfile *hw;
} CalibRun;

static void calib_job(EngineJob *job, void *arg) {
    (void)job;
    const CalibRun *cr = (const CalibRun *)arg;
    tn_calibrate(cr->calib, cr->hw);
}

static int calib_mode(CliApp *app, void *arg) {
    if (cli_job_run(app, calib_job, arg, NULL, NULL, NULL, NULL) != 0) {
        fprintf(stderr, "Error: the engine did not run the calibration\n");
        return 1;
    }
    return 0;
}

/* Runs tn_calibrate(calib, hw) inside a CLI app (calib_mode). Returns 0
 * when it ran; 1 (calib untouched) when the app could not run it. */
static int calibrate_in_app(TnCalibrationResult *calib, const TnHardwareProfile *hw) {
    CalibRun cr = { calib, hw };
    CliAppModel cm;
    memset(&cm, 0, sizeof(cm));
    return cli_app_run(&cm, calib_mode, &cr);
}

static int embed_mode(CliApp *app, void *arg) {
    EmbedRun *er = (EmbedRun *)arg;
    if (!embed_supported(er->p, er->w)) {
        fprintf(stderr, "Error: this model has no embedding output (no pooling_type)\n");
        return 1;
    }
    if (cli_job_run(app, embed_job, er, NULL, stdout_piece, NULL, NULL) != 0 || er->rc != 0) {
        fprintf(stderr, "Error: could not embed the text\n");
        return 1;
    }
    return 0;
}

/* --image: the vision pipeline as the mode's first engine job (it runs the
 * model to prefill the image into the KV cache), before the text that
 * follows it. args->prompt becomes the prompt with the chat prefix the
 * pipeline fed in stripped. */
typedef struct {
    CliArgs                  *args;
    Config                   *p;
    TransformerWeights       *w;
    RunState                 *s;
    const MoEConfig          *mc;
    Tokenizer                *t;
    ThreadPool               *tp;
} VisionRun;

static void vision_job(EngineJob *job, void *arg) {
    VisionRun *v = (VisionRun *)arg;
    static char vis_prompt_buf[8192];
    const char *stripped_prompt = v->args->prompt;
    vision_pipeline_run(v->args->image_path, v->args->vision_path, v->args->proj_path,
                        v->p, v->w, v->s, v->mc, v->t, v->tp,
                        v->args->prompt, vis_prompt_buf, sizeof(vis_prompt_buf), &stripped_prompt,
                        job->gp.progress);
    v->args->prompt = (char *)stripped_prompt;
    job->stats.finish_reason = engine_job_cancelled(job) ? GEN_FINISH_CANCELLED : GEN_FINISH_STOP;
}

/* Returns 1 when Ctrl-C cancelled the image prefill (the vision encoder
 * runs to its end; the press is seen when it returns), else 0. */
static int run_vision(CliApp *app, VisionRun *v) {
    GenerationStats st;
    memset(&st, 0, sizeof(st));
    if (!v->args->image_path) return 0;
    if (cli_job_run(app, vision_job, v, NULL, NULL, NULL, &st) != 0)
        fprintf(stderr, "Error: the engine did not run the image prefill; text only\n");
    return st.finish_reason == GEN_FINISH_CANCELLED;
}

/* --prompt: one generation through the engine (cli/cli_app.h). The job
 * runs on the device thread; its text comes back to the mode's proc, which
 * writes it to stdout. */
typedef struct {
    CliArgs                  *args;
    const Config             *p;
    const TransformerWeights *w;
    RunState                 *s;
    const MoEConfig          *mc;
    Tokenizer                *t;
    ThreadPool               *tp;
    DraftModel               *draft;   /* --draft-model, or NULL */
    PrmModel                 *prm;     /* --prm, or NULL */
    int                       dist_active;
    VisionRun                 vision;
} OneShot;

/* Device thread: the generation --prompt asked for, as main ran it before. */
static void one_shot_job(EngineJob *job, void *arg) {
    OneShot *o = (OneShot *)arg;
    CliArgs *a = o->args;
    if (o->draft) {
        speculative_generate_with_callback(o->p, o->w, o->s, o->mc, o->t, o->tp, a->prompt,
                                            a->max_tokens, a->temperature, a->top_p, a->json_mode,
                                            o->draft, a->spec_length, cli_job_emit, job);
        (void)cli_job_emit("\n", job);
    } else if (a->mcts.simulations > 0) {
        MctsResult mr;
        TernaryError me = generate_mcts(o->p, o->w, o->s, o->mc, o->t, o->tp, a->prompt, a->prompt,
                                        &job->gp, &a->mcts, o->prm, cli_job_emit, job, job_aborted, &mr);
        (void)cli_job_emit("\n", job);
        fprintf(stderr, "[mcts] %d simulations, %d nodes, %d-step path (value %.3f, %s), %d search tokens%s\n",
                mr.simulations, mr.nodes, mr.steps, (double)mr.path_value,
                mr.used_prm ? "PRM" : "self-scored", mr.tokens_total, me == TN_OK ? "" : " (failed)");
        job->stats.finish_reason = GEN_FINISH_STOP;
    } else if (a->best_of > 1) {
        BestOfResult br;
        generate_best_of(o->p, o->w, o->s, o->mc, o->t, o->tp, a->prompt, &job->gp, a->best_of,
                         BEST_OF_SCORE_MEAN_LOGPROB, cli_job_emit, job, job_aborted, &br);
        (void)cli_job_emit("\n", job);
        fprintf(stderr, "[best-of] %d candidates, chose #%d (mean log-prob %.3f)\n",
                br.n, br.chosen, br.chosen >= 0 ? br.scores[br.chosen] : 0.0);
        job->stats.finish_reason = GEN_FINISH_STOP;
    } else {
        generate_ex(o->p, o->w, o->s, o->mc, o->t, o->tp, a->prompt, &job->gp, cli_job_emit, job);
        (void)cli_job_emit("\n", job);
    }
}

static int stdout_piece(const char *piece, void *ud) {
    (void)ud;
    fputs(piece, stdout);
    fflush(stdout);
    return 0;
}

/* The mode's proc: one job, then the exit code. */
static int one_shot_mode(CliApp *app, void *arg) {
    OneShot *o = (OneShot *)arg;
    GenerationParams gp;
    GenerationStats st;
    memset(&st, 0, sizeof(st));
    if (run_vision(app, &o->vision)) return 130;
    args_fill_gen_params(o->args, &gp);
    /* --device --lora: the engine's slot runs the job's adapter. */
    if (cli_app_dev(app)) gp.lora = o->s->active_lora;
    /* --device: the prompt goes through the engine's batch core, as a
     * server request does (row 5-11); its text ends as one_shot_job's. */
    const int rc = cli_app_dev(app)
                       ? cli_prompt_run(app, o->args->prompt, &gp, stdout_piece, NULL, &st)
                       : cli_job_run(app, one_shot_job, o, &gp, stdout_piece, NULL, &st);
    if (rc == 0 && cli_app_dev(app)) stdout_piece("\n", NULL);
    if (rc != 0) {
        fprintf(stderr, "Error: the engine did not run the generation\n");
        return 1;
    }
    if (st.finish_reason == GEN_FINISH_ERROR) {
        fprintf(stderr, "Error: generation failed after %d token(s)%s\n",
                st.completion_tokens, o->dist_active ? " (a --remote-layers worker failed)" : "");
        return 1;
    }
    return 0;
}

/* --kv-disk-dir for the REPL: a store keyed as the server keys it (the
 * model file's identity, the shape and RoPE; the --lora adapter goes in
 * each checkpoint's KvKey, repl_run), where the KV is F32 generic rows
 * (prompt_store_supported). Off otherwise (k disabled). */
static void repl_kv_setup(KvStore *k, const CliArgs *a, const Config *p, const RunState *s,
                          const MoEConfig *mc, uint64_t weights_id) {
    KvDiskModel m;
    memset(&m, 0, sizeof(m));
    int ok = a->kv_disk_dir && *a->kv_disk_dir && s->key_cache && s->kv_type == KV_TYPE_F32 &&
             prompt_store_supported(mc) && !dist_plan_active();
    if (ok) {
        kv_disk_model(&m, p, weights_id, 0);
    } else if (a->kv_disk_dir && *a->kv_disk_dir) {
        fprintf(stderr, "[kv-disk] --kv-disk-dir is ignored: this model's KV cache (or --kv-type) "
                        "has no F32 rows to checkpoint\n");
    }
    (void)kvstore_init(k, ok ? a->kv_disk_dir : NULL, (uint64_t)a->kv_disk_mb << 20, &m,
                       a->prompt_cache_min_tokens);
}

/* The REPL as the CLI app's mode. */
typedef struct {
    CliArgs            *args;
    Config             *p;
    TransformerWeights *w;
    RunState           *s;
    const MoEConfig    *mc;
    Tokenizer          *t;
    ThreadPool         *tp;
    RagContext         *rag;
    DraftModel         *draft;
    VisionRun           vision;
} ReplRun;

static int repl_mode(CliApp *app, void *arg) {
    ReplRun *r = (ReplRun *)arg;
    (void)run_vision(app, &r->vision);   /* cancelled: the REPL starts without the image */
    run_repl(app, r->p, r->w, r->mc, r->s, r->t, r->tp, r->args, r->rag, r->draft);
    return dist_plan_failed() ? 1 : 0;
}

/* The loaded model as main() holds it, for the helpers that place it on a
 * --device (place_devices). */
typedef struct {
    Config *p;
    TransformerWeights *w;
    MoEConfig *mc;
    ThreadPool *tp;
    RunState *s;
    const Config *loaded_cfg;          /* p as the GGUF loader returned it */
    const char *simd_forced;
    SrcKind src_kind;
    const GGUFHeader *gguf_hdr;
    GGUFWeightStore *gguf_store;
    SrcModel *src;
    const MappedFile *mf;
    uint64_t kv_weights_id;
} MainModel;

/* The engine's settings from the command line, as --server and the CLI's
 * --device run both start it (api_engine_setup reads them): its queue,
 * slots and steps, drafts, prompt cache and disk KV, and the request
 * defaults. a->parallel_batch becomes the effective --max-batched-tokens;
 * *batch_given says whether the user set it. */
static void engine_config(ApiContext *c, CliArgs *a, uint64_t kv_weights_id, int *batch_given) {
    ServerConfig *sc = &c->server_config;
    /* Generation flags become the defaults every request (and the web UI,
     * via GET /v1/config) starts from. */
    args_fill_gen_params(a, &sc->gen_defaults);
    sc->prompt_cache = a->prompt_cache ? 1 : 0;
    sc->queue_size = a->queue_size;
    sc->max_queued_tokens = a->max_queued_tokens;
    sc->queue_timeout_s = a->queue_timeout_s;
    sc->parallel = a->parallel;
    *batch_given = a->parallel_batch > 0;
    a->parallel_batch = args_batch_tokens(a);
    sc->parallel_batch = a->parallel_batch;
    sc->max_seqs = a->max_seqs;
    sc->prefill_budget = args_prefill_budget(a);
    sc->admission = a->admission;
    sc->sliding_kv = a->sliding_kv;
    sc->spec_ngram = a->spec_ngram;
    sc->spec_tokens = a->spec_length;
    sc->draft_threads = a->draft_threads;
    c->n_engines = a->engines;
    c->engine_threads = a->engine_threads;
    sc->kv_events = a->kv_events;
    sc->step_timeout_s = a->step_timeout_s;
    sc->isolate_engine = a->isolate_engine;
    sc->prompt_cache_mb = a->prompt_cache_mb;
    sc->prompt_cache_min_tokens = a->prompt_cache_min_tokens;
    sc->prompt_cache_admit_second = a->prompt_cache_admit_second;
    sc->kv_disk_dir = a->kv_disk_dir;
    sc->kv_disk_mb = a->kv_disk_mb;
    sc->kv_disk_weights_id = kv_weights_id;
}

/* --device: places the model's layers on the device (and the CPU, with
 * --gpu-layers), one KV region per --parallel request on each, then gives
 * the layers left on the CPU the Q8_0 16-row form. 0, or 1 when
 * device_setup failed (it said why). */
static int place_devices(ApiContext *c, const CliArgs *a, const MainModel *mm, int batch_given) {
    int slots = a->parallel > 1 ? a->parallel : 1;
    /* The model's content identity keys --placement auto's cached
     * decision (the --kv-disk-dir id, computed here when that flag did not
     * need it). */
    uint64_t model_id = mm->kv_weights_id ? mm->kv_weights_id
                      : mm->src ? src_model_id(mm->src)
                                : kv_disk_file_id(mm->mf->data, mm->mf->size, 4096);
    DeviceSetupOptions dso = { a->device, a->gpu_layers, a->gpu_attention, a->model_path, slots,
                               a->parallel_batch > slots ? a->parallel_batch : slots,
                               batch_given, a->placement, a->placement_reprobe,
                               model_id, mm->tp->num_threads,
                               a->gpu_layer_list, a->gpu_layer_n, a->gpu_layers_str,
                               mm->loaded_cfg, mm->simd_forced,
                               a->tensor_parallel, a->cpu_moe,
                               a->override_tensor, a->n_override_tensor,
                               mm->src_kind == SRC_KIND_GGUF ? mm->gguf_hdr : NULL,
                               a->moe_cache_mib, a->ctx_size > 0, a->parallel_given,
                               a->kv_disk_dir && *a->kv_disk_dir, a->sliding_kv };
    if (device_setup(c, mm->p, mm->w, mm->mc, mm->tp, mm->s->max_seq_len, &dso) != 0) return 1;
    /* The CLI's --lora and --control-vector, which the device's parts must
     * apply as the CPU would (a server's adapters device_setup checked). */
    if (mm->s->active_lora && !(c->extras & DV_STEP_LORA)) {
        fprintf(stderr, "Error: --device %s: --lora: %s\n", a->device, c->extras_why[0]);
        return 1;
    }
    if (a->steer && !(c->extras & DV_STEP_STEER)) {
        fprintf(stderr, "Error: --device %s: --control-vector: %s\n", a->device,
                c->extras_why[1]);
        return 1;
    }
    device_note_kv_types(c, mm->p, mm->mc);
    device_note_kernels(c, mm->p);
    /* The layers left on the CPU get the Q8_0 16-row form now. The parts
     * share the model's weight arrays (weights_layer_view), so the
     * repacked slots are what their steps read; a device part copied its
     * bytes at upload. Each part's range runs from its first layer to the
     * next part's, except in data mode, where every part runs the whole
     * model (http_server.c's metrics). */
    const int data = c->placement && strcmp(c->placement, "data") == 0;
    for (int k = 0; k < c->n_parts; k++) {
        if (c->part_ops[k] != dv_backend_cpu()) continue;
        const int l0 = data ? 0 : c->part_l0[k];
        const int l1 = data || k + 1 == c->n_parts ? mm->p->n_layers : c->part_l0[k + 1];
        (void)weights_gguf_r16_realize(mm->gguf_store, l0, l1);
    }
    if (c->n_parts == 0) (void)weights_gguf_r16_realize(mm->gguf_store, 0, mm->p->n_layers);
    return 0;
}

/* The CLI's --device run (row 5-11): an engine as --server starts it, with
 * one slot and no listener, whose batch core then runs the --prompt or each
 * REPL turn (cli_prompt_run), so the CLI's text comes from the server's
 * step path. 0 with c set up (the caller tears it down after cli_app_run:
 * cli_device_down), 1 when the device or the engine did not start (said),
 * 2 when the placement left no layer on a device (--gpu-layers 0, or auto
 * picked the CPU alone: its report said so), with c torn down: the CPU
 * CLI runs the prompt, as auto chose. */
static int cli_device_up(ApiContext *c, CliArgs *a, const MainModel *mm, Tokenizer *t) {
    api_context_init(c, mm->p, mm->w, mm->s, mm->mc, t, mm->tp);
    a->parallel = 1;
    int batch_given = 0;
    engine_config(c, a, mm->kv_weights_id, &batch_given);
    /* One prompt keeps no disk checkpoints, as on the CPU (the REPL's
     * store): the app runs no kvstore proc for this engine. */
    c->server_config.kv_disk_dir = NULL;
    if (place_devices(c, a, mm, batch_given) != 0) {
        metrics_fini(&c->metrics);
        return 1;
    }
    /* With --parallel 1 and no part the engine makes no batch core, and
     * cli_prompt_run has nothing to run on (row 5-226). */
    if (c->n_parts == 0 && !c->prefill_part) {
        device_teardown(c);
        metrics_fini(&c->metrics);
        return 2;
    }
    if (api_engine_setup(c) != TN_OK) {
        fprintf(stderr, "Error: the --device %s engine did not start\n", a->device);
        device_teardown(c);
        metrics_fini(&c->metrics);
        return 1;
    }
    return 0;
}

/* Stops cli_device_up's engine and its devices, after cli_app_run. */
static void cli_device_down(ApiContext *c) {
    api_engine_teardown(c);
    device_teardown(c);   /* after the engine stopped */
    metrics_fini(&c->metrics);   /* api_context_init's */
}

static int davros_main(int argc, char **argv);

int main(int argc, char **argv) {
    /* Line-buffer stdout: a server's log usually takes stdout and stderr in
     * one file or pipe, where a fully buffered stdout writes its lines late
     * and cut at buffer boundaries, around stderr's warnings. Windows' C
     * runtime has no line buffering (_IOLBF is full buffering there), so
     * its stdout is unbuffered.
     * shortcut: that runtime writes an unbuffered stream to a file a byte
     * at a time, so another thread's stderr line can still land inside a
     * stdout line; flush after each line instead if a log shows one. */
#if defined(_WIN32)
    setvbuf(stdout, NULL, _IONBF, 0);
#else
    setvbuf(stdout, NULL, _IOLBF, BUFSIZ);
#endif
    tn_isa_require();   /* also a constructor where the compiler has them */
    /* --isolate-engine's engine process is this binary re-exec'd by libxtc:
     * register its entry and let libxtc take the run when this is that
     * process (it never returns then; the entry runs davros_main() with
     * the server's prepared arguments). */
    engine_child_register(davros_main);
    (void)xtc_xproc_win_child_maybe(argc, argv);
    return davros_main(argc, argv);
}

/* The program, from the config merge on: main()'s, or in --isolate-engine's
 * engine process the server's arguments as prepared there (the child reads
 * no config file or DAVROS_* setting of its own: engine_child_args_set). */
static int davros_main(int argc, char **argv) {
#if defined(_WIN32)
    davros_rt_power_throttling_off();   /* before any thread starts */
#endif
    {   /* GGUF tensor data is used in host byte order. */
        const char *be = tn_big_endian_host_error();
        if (be) { fprintf(stderr, "%s\n", be); return 1; }
    }
    int exit_code = 0;
    /* Phase 40: `davros config ...` manages the settings file; every other run
     * reads it (and DAVROS_* env) as defaults placed before the user's flags. */
    if (argc > 1 && strcmp(argv[1], "config") == 0)
        return davros_config_command(argc - 1, argv + 1);
    if (quantize_cmd_wanted(argc, argv)) return quantize_cmd_run(argc, argv);
    if (fit_show_wanted(argc, argv)) return fit_show_run(argc, argv);
    /* `davros batch in out ...`: the server's setup, then the batch file
     * instead of the listener (cli/batch_cmd.h). */
    const char *batch_in = NULL, *batch_out = NULL;
    int batch = batch_cmd_take_args(&argc, argv, &batch_in, &batch_out);
    if (batch < 0) return 1;
    if (!engine_child_is()) argc = davros_config_prepare_argv(argc, argv, &argv);
    CliArgs args;
    if (parse_args(&args, argc, argv) != TN_OK) {
        return 1;
    }
    if (engine_child_is()) {
        args.server_mode = 1;   /* the server's engines, without its listener */
    } else if (args.isolate_engine) {
        if (!args.server_mode && !batch) {
            fprintf(stderr, "Error: --isolate-engine needs --server\n");
            return 1;
        }
        if (engine_child_args_set(argc, argv) != 0) {
            fprintf(stderr, "Error: out of memory\n");
            return 1;
        }
    }

    if (batch) {
        args.server_mode = 1;
        args.web_ui_mode = WEBUI_MODE_OFF;
        args.tls_cert = args.tls_key = NULL;   /* its own loopback client speaks plain HTTP */
        args.server_host = NULL;               /* and connects to 127.0.0.1 */
        args.api_key = NULL;                   /* batch_cmd_run makes a key for the run */
        args.no_update_check = true;
    }
    /* Diagnostics go through libxtc's logger from here on (core/log.h);
     * an atexit handler writes what is left in its ring. */
    if (args.verbose && args.log_level > XTC_LOG_DEBUG) args.log_level = XTC_LOG_DEBUG;
    davros_log_set_level((xtc_log_level_t)args.log_level);
    davros_log_set_cli(!args.server_mode && args.rpc_worker_port <= 0);
    if (davros_log_start(NULL) != 0)
        fprintf(stderr, "Warning: the logger did not start; diagnostics are lost\n");
    {
        /* The largest forward pass, the server's --parallel-batch or the
         * CLI's prompt pass: its scratch is left out of the room the KV
         * cache may take. */
        int pass_rows = args_batch_tokens(&args);
        if (generate_prefill_rows() > pass_rows) pass_rows = generate_prefill_rows();
        KVStrategyOptions kv_opt = { args.ctx_size, args.kv_ram_fraction, args.kv_type,
                                     args.kv_offload_dir, pass_rows };
        kv_strategy_set_options(&kv_opt);
        kv_strategy_set_slots(args.parallel);
    }
    dv_backend_set_device_cache_mb(args.device_cache_mb);   /* before any module loads */
    (void)tn_cache_info(); /* Phase 27.1: probe once, before any worker threads */

    /* --version: print version + the SIMD backend selected for this CPU, then
     * exit 0. tn_simd_init() only probes CPUID, so no model is required. */
    if (args.list_devices) return device_list();
    if (args.show_version) {
        printf("davros %s\n", DAVROS_VERSION_STR);
        printf("SIMD backend (this CPU): %s\n", tn_simd_init());
        char isa[256];
        printf("Built for: %s\n", tn_isa_names(tn_isa_needed(), isa, (int)sizeof(isa)));
        printf("Model kernels: %s\n", tn_kernel_copy_name());
        printf("libxtc %s\n", davros_rt_version());
        printf("TLS (--tls-cert): %s\n", conn_tls_available() ? "openssl" : "none (built without OpenSSL)");
        return 0;
    }

    /* Phase 38: --check-update — explicit, synchronous, no model needed. */
    if (args.check_update) {
        UpdateOptions uo;
        UpdateInfo ui;
        args_fill_update_options(&args, &uo);
        update_check(&uo, DAVROS_VERSION_STR, 1, &ui);
        printf("current : %s\n", DAVROS_VERSION_STR);
        printf("latest  : %s%s\n", ui.latest[0] ? ui.latest : "(none found)",
               ui.latest_prerelease ? " (pre-release)" : "");
        printf("channel : %s   repo: %s\n", update_channel_name(uo.channel), uo.repo);
        printf("status  : %s%s%s\n", update_status_name(ui.status),
               ui.error[0] ? " - " : "", ui.error);
        if (ui.url[0]) printf("release : %s\n", ui.url);
        if (ui.status == UPDATE_STATUS_AVAILABLE)
            printf("verify the download with the release's SHA256SUMS (sha256sum -c SHA256SUMS)\n");
        return ui.status == UPDATE_STATUS_AVAILABLE ? 3 : ui.status == UPDATE_STATUS_ERROR ? 1 : 0;
    }

    if (args.verbose) g_tn_verbose = 1;

    /* Open tensor dump file if requested */
    if (args.dump_tensors_path) {
        g_dump_fp = fopen(args.dump_tensors_path, "w");
        if (!g_dump_fp) {
            fprintf(stderr, "Warning: cannot open dump file '%s' — dumps disabled\n",
                    args.dump_tensors_path);
        } else {
            fprintf(g_dump_fp, "layer,step,n_elem,v0,v1,v2,v3,v4,v5,v6,v7,mean,absmax\n");
            fprintf(stderr, "[dump] Writing tensors to: %s\n", args.dump_tensors_path);
        }
    }

    /* Phase 22.5: startup banner — always shown, regardless of invocation
     * path (TTY, piped/redirected, one-shot --prompt, --server, REPL).
     * Branding must not depend on how the CLI is invoked: llama-cli (the
     * reference engine used throughout this project's head-to-head
     * benchmarks) prints its banner unconditionally regardless of -p/
     * single-turn mode — confirmed by reading its actual source
     * (tools/cli/cli.cpp's console::log(LLAMA_ASCII_LOGO) call has no gate
     * at all). tn_banner_print() itself branches on is_tty: animated reveal
     * for a real terminal, a single plain (no-ANSI) block otherwise — so
     * piped/redirected captures (e.g. benchmark screenshots built from
     * tools/make_screenshot.py) are self-identifying too, not just plain
     * generation output. */
    int stdout_is_tty = isatty(fileno(stdout));
    int color_enabled_early = tn_color_resolve(args.color_mode, stdout_is_tty, getenv("NO_COLOR"));
    tn_banner_print(stdout_is_tty, color_enabled_early);

    printf("davros Engine %s — Auto-Tuned Hardware\n", DAVROS_VERSION_STR);

    /* Detect model format by reading the 4-byte magic number, without a
     * full mmap (load_gguf_model() below does its own mapped_file_open() for
     * the GGUF case; the native case opens its own mf directly below) —
     * a plain 4-byte read is all this decision needs. Done before the
     * hardware probe and first-run calibration (2026-10-22) so a wrong
     * --model path fails at once instead of after a minutes-long sweep. */
    bool is_gguf = src_path_is_dir(args.model_path); /* a Hugging Face directory */
    if (!is_gguf) {
        FILE *magic_f = fopen(args.model_path, "rb");
        if (!magic_f) {
            fprintf(stderr, "Failed to open model file: %s\n", args.model_path);
            return 1;
        }
        unsigned char file_magic[4];
        size_t n = fread(file_magic, 1, sizeof(file_magic), magic_f);
        fclose(magic_f);
        /* "FUGG" (big-endian GGUF) goes to the GGUF reader, which says so. */
        is_gguf = (n == sizeof(file_magic) &&
                   (gguf_magic_ok(file_magic) || memcmp(file_magic, "FUGG", 4) == 0));
    }

    /* ── SIMD backend selection ─────────────────────────────────────────── */
    /* CLI --simd override takes precedence over calibration and auto-detect.
     * Order: --simd flag > TN_FORCE_BACKEND env > calibration cache > auto */
    const char *simd_forced = getenv("TN_FORCE_BACKEND");   /* what the device process repeats */
    if (args.simd_override) {
        setenv("TN_FORCE_BACKEND", args.simd_override, 1);
        simd_forced = args.simd_override;
        printf("SIMD override: %s (user-selected)\n", args.simd_override);
    }

    tn_simd_init();

    /* Hardware Profile: auto-detect cores, cache, bandwidth, classifier format.
     * The DRAM bandwidth comes from a per-host cache (core/bw_cache.h);
     * --calibrate re-measures it along with everything else. */
    if (args.calibrate) setenv("DAVROS_BW_REPROBE", "1", 1);
    /* The libxtc runtime first: the bandwidth probe runs on its blocking
     * pool, whose size is fixed at the pool's first use (DAVROS_BLOCKING_POOL). */
    int rt_err = davros_rt_init();
    if (rt_err != 0) fprintf(stderr, "Error: libxtc runtime init failed (%d)\n", rt_err);
    const TnHardwareProfile *hw = tn_hardware_profile_init();

    /* ── Calibration ────────────────────────────────────────────────────── */
    TnCalibrationResult calib;
    bool have_calib = false;

    if (args.calibrate) {
        /* User explicitly requested calibration */
        have_calib = calibrate_in_app(&calib, hw) == 0;
        /* A sanitizer build measures 5-20x slower than release: never let
         * it overwrite the cache release builds read (2026-10-22). */
        if (have_calib && !TN_SANITIZED) tn_calibration_save(&calib);
    } else {
        /* Try to load cached calibration */
        have_calib = tn_calibration_load(&calib, hw);
        if (!have_calib && TN_SANITIZED) {
            /* 2026-10-22: the first-run sweep took >2 min under ASan on a
             * fresh CI runner (the fuzzer counted it as a hang) and would
             * save meaningless timings. Auto-detected defaults instead. */
            printf("[Calibration] Skipped: sanitizer build (timings not representative)\n");
        } else if (!have_calib) {
            /* First run or hardware changed — auto-calibrate */
            printf("[Calibration] First run on this hardware — calibrating...\n");
            have_calib = calibrate_in_app(&calib, hw) == 0;
            if (have_calib) tn_calibration_save(&calib);
        }
    }

    /* Apply calibrated SIMD backend (if no CLI override) */
    if (have_calib && !args.simd_override && !getenv("TN_FORCE_BACKEND")) {
        const char *best = tn_calibration_best_simd(&calib);
        if (best) {
            setenv("TN_FORCE_BACKEND", best, 1);
            tn_simd_init();
            unsetenv("TN_FORCE_BACKEND");
            simd_forced = best;
            printf("SIMD: %s (calibrated optimal)\n", best);
        }
    }

    /* ── Classifier selection ───────────────────────────────────────────── */
    if (args.classifier_override == 3) {
        /* --classifier auto-fast: use calibration's fastest classifier */
        TnClassifierFormat fast_cls = have_calib
            ? tn_calibration_best_classifier(&calib)
            : (hw->cpu->avx512vnni || hw->cpu->avx_vnni || hw->cpu->arm_dotprod)
                ? TN_CLS_INT8 : TN_CLS_BF16;
        tn_hardware_profile_set_classifier(fast_cls);
        const char *names[] = {"BF16", "INT8", "INT4"};
        printf("Classifier: %s (auto-fast, calibrated)\n", names[fast_cls]);
    } else if (args.classifier_override >= 0 && args.classifier_override <= 2) {
        tn_hardware_profile_set_classifier((TnClassifierFormat)args.classifier_override);
        const char *names[] = {"BF16", "INT8", "INT4"};
        printf("Classifier: %s (user-selected)\n",
               names[args.classifier_override]);
    }
    /* else: default BF16 (from hardware_profile.c select_classifier) */

    tn_hardware_profile_report(hw);

    /* Thread count: CLI override > calibration > auto-detected */
    int active_threads;
    if (args.num_threads > 0) {
        active_threads = args.num_threads;
    } else if (have_calib && tn_calibration_threads(&calib) > 0) {
        active_threads = tn_calibration_threads(&calib);
    } else {
        active_threads = hw->optimal_threads;
    }
    printf("Active: %d threads | %s | model kernels %s\n", active_threads, hw->summary,
           tn_kernel_copy_name());

    /* Create Thread Pool */
    ThreadPool *tp = threadpool_create(active_threads);
    if (!tp) {
        fprintf(stderr, "Failed to create thread pool\n");
        return 1;
    }

    /* --expert-stream: what it cannot run beside, refused before the load.
     * A GPU --device serves the MoE split only (device_setup checks that):
     * the host's experts come through the cache, the rest is on the GPU. */
    {
        const int es_gpu = args.expert_stream && args.device && strcmp(args.device, "cpu") != 0;
        const char *es_no = !args.expert_stream ? NULL
                          : es_gpu && strchr(args.device, ',') ? "a --device list"
                          : args.imatrix_collect ? "--imatrix-collect"
                          : args.fit ? "--fit"
                          : args.remote_layers ? "--remote-layers"
                          : args.rpc_worker_port > 0 ? "--rpc-worker" : NULL;
        if (es_no) {
            fprintf(stderr, "Error: --expert-stream does not run with %s yet (it runs on the CPU "
                            "or beside one GPU --device as the MoE split, from a GGUF)\n",
                    es_no);
            threadpool_destroy(tp);
            return 1;
        }
    }

    /* --fit-measure: a mode of its own on the high-precision source. */
    if (args.fit_measure) {
        int mrc = fit_measure_mode(&args, tp);
        threadpool_destroy(tp);
        return mrc;
    }
    /* --fit: the high-precision source becomes a cached GGUF that fits
     * (cli/fit_cmd.h); from here on args.model_path names that file. */
    if (fit_cmd_prepare(&args, tp) != 0) {
        threadpool_destroy(tp);
        return 1;
    }

    /* Phase 22.3: coarse model-load progress (TTY-only in-place updates;
     * degrades to plain one-line-per-stage output otherwise). Stages are
     * named milestones, not fine-grained byte progress — threading a byte
     * callback into the loader internals would be a loader-logic change,
     * out of scope for CLI polish. (stdout_is_tty was already computed
     * above, ahead of the startup banner.) */
    tn_progress_stage(1, 4, "Opening model file...", stdout_is_tty);

    /* Detect model format by reading the 4-byte magic number, without a
     * full mmap (load_gguf_model() below does its own mapped_file_open() for
     * the GGUF case; the native case opens its own mf directly below) —
     * a plain 4-byte read is all this decision needs. */
    /* (is_gguf was decided before calibration, see above.) */

    tn_progress_stage(2, 4, "Loading weights...", stdout_is_tty);

    Config p;
    Config loaded_cfg;          /* p as the GGUF loader returned it */
    memset(&loaded_cfg, 0, sizeof(loaded_cfg));
    TransformerWeights w;
    memset(&w, 0, sizeof(w));   /* required before weights_alloc_pointers */
    MoEConfig mc;
    moe_config_init_dense(&mc); /* initialise to dense; overridden below for MoE models */
    /* Static, as every object here that holds a GGUFHeader (1.5 MB of tensor
     * and metadata slots): this function also runs on the engine process's
     * thread, and its frame must stay small (the Makefile's
     * -Wframe-larger-than on this file). */
    static GGUFHeader gguf_hdr;
    memset(&gguf_hdr, 0, sizeof(gguf_hdr));
    GGUFWeightStore *gguf_store = NULL;
    MappedFile mf;
    memset(&mf, 0, sizeof(mf));
#ifndef _WIN32
    mf.fd = -1;
#endif
    SrcModel *src = NULL;           /* the GGUF or safetensors files (LoadedModel.src) */
    SrcKind src_kind = SRC_KIND_GGUF;
    RunState *s = NULL;

    /* --isolate-engine's server keeps the models' headers, tokenizers and
     * contexts only; its engine process loads them whole (lite_parent:
     * the steps below that read weights are the engine process's). */
    const int lite_parent = args.isolate_engine && !engine_child_is();
    if (lite_parent) {
        model_load_set_lite(1);
        mapped_file_set_populate(0);   /* nothing here reads a tensor */
    }
    if (is_gguf) {
        static LoadedModel lm;
        /* --expert-stream: this model maps lazily (its routed experts are
         * read into the expert cache, never all at once through the
         * mapping). Every file opened later (served and draft models,
         * adapters) is read in at open as usual. */
        if (args.expert_stream) mapped_file_set_populate(0);
        /* --device: the Q8_0 16-row repack waits for the placement, which
         * decides the layers the CPU runs (device_setup below). */
        const int on_device = args.device && strcmp(args.device, "cpu") != 0;
        weights_gguf_set_r16_defer(on_device);
        TernaryError lerr = load_gguf_model(&lm, args.model_path, /*is_primary=*/true,
                                             0, tp, stdout_is_tty);
        weights_gguf_set_r16_defer(0);
        if (!lite_parent) mapped_file_set_populate(1);
        if (lerr != TN_OK) {
            fprintf(stderr, "Failed to load model: %s\n", tn_error_str(lerr));
            threadpool_destroy(tp);
            return 1;
        }
        p = lm.config;
        w = lm.weights;
        mc = lm.moe_config;
        loaded_cfg = lm.config;
        s = lm.state;
        src = lm.src;
        src_kind = lm.src_kind;
        gguf_hdr = lm.gguf_hdr;
        gguf_store = lm.gguf_store;
        /* The Nemotron-H stack runs as one unit on the CPU (no per-layer
         * entry point, no device module for Mamba-2 or the latent MoE);
         * dense LFM2 runs whole on a GPU too (sconv_layers). */
        const char *nemo_no = !mc.is_nemotron_h ? NULL
                            : args.remote_layers ? "--remote-layers"
                            : args.rpc_worker_port > 0 ? "--rpc-worker"
                            : args.draft_model_path ? "--draft-model"
                            : args.lora_path || args.num_loras ? "--lora"
                            : (args.device && strcmp(args.device, "cpu") != 0 &&
                               !mc.sconv_layers) ? "--device" : NULL;
        if (nemo_no) {
            fprintf(stderr, "Error: %s is not supported for nemotron_h_moe models yet; they run "
                            "on the CPU\n", nemo_no);
            loaded_model_free(&lm);
            threadpool_destroy(tp);
            return 1;
        }
        if (args.expert_stream && !lm.lite) {
            const MoeStreamOpts so = { (size_t)args.expert_cache_mb << 20, 1,
                                       args.expert_prefetch ? 1 : 0,
                                       args.server_mode ? args.engines : 1,
                                       args.server_mode && args.parallel > 1
                                           ? args_batch_tokens(&args) : 1,
                                       args.expert_hotlist,
                                       args.device && strcmp(args.device, "cpu") != 0 };
            if (moe_stream_attach(&lm.weights, &p, &mc, &lm.gguf_hdr, src, &so) != 0) {
                loaded_model_free(&lm);
                threadpool_destroy(tp);
                return 1;
            }
            w = lm.weights;
        }
    } else {
        printf("Model format: native ternary\n");

        if (mapped_file_open(&mf, args.model_path) != TN_OK) {
            fprintf(stderr, "Failed to map model file: %s\n", args.model_path);
            threadpool_destroy(tp);
            return 1;
        }

        if (config_read(&p, mf.data, mf.size) != TN_OK) {
            fprintf(stderr, "Invalid model configuration.\n");
            mapped_file_close(&mf);
            threadpool_destroy(tp);
            return 1;
        }
        config_print(&p);

        /* MoE model: scale_mode=2 → read 32-byte MoE header at offset 64,
         * weight data starts at byte 128 (64 header + 32 MoE + 32 padding).
         * Dense model: scale_mode=0 → weight data starts at byte 64. */
        tn_i8 *weight_data;
        size_t data_size;
        if (p.scale_mode == 2) {
            const size_t MOE_HDR_OFFSET = 64;
            const size_t WEIGHT_OFFSET  = 128;
            if (mf.size < WEIGHT_OFFSET) {
                fprintf(stderr, "MoE model file too small.\n");
                mapped_file_close(&mf);
                threadpool_destroy(tp);
                return 1;
            }
            size_t moe_size = mf.size - MOE_HDR_OFFSET;
            size_t moe_off  = 0;
            if (moe_config_read(&mc, (char *)mf.data + MOE_HDR_OFFSET, moe_size, &moe_off) != TN_OK) {
                fprintf(stderr, "Failed to read MoE config header.\n");
                mapped_file_close(&mf);
                threadpool_destroy(tp);
                return 1;
            }
            moe_config_print(&mc);
            weight_data = (tn_i8 *)mf.data + WEIGHT_OFFSET;
            data_size   = mf.size - WEIGHT_OFFSET;
        } else {
            weight_data = (tn_i8 *)mf.data + 64;
            data_size   = mf.size - 64;
        }

        if (weights_alloc_pointers(&w, &p) != TN_OK) {
            fprintf(stderr, "Failed to allocate weight pointers.\n");
            mapped_file_close(&mf);
            threadpool_destroy(tp);
            return 1;
        }

        if (mc.is_moe) {
            if (moe_weights_alloc(&w, &p, &mc) != TN_OK) {
                fprintf(stderr, "Failed to allocate MoE weight pointers.\n");
                if (mc.is_moe) moe_weights_free(&w, &mc);
                weights_free_pointers(&w);
                mapped_file_close(&mf);
                threadpool_destroy(tp);
                return 1;
            }
        }

        if (weights_map(&w, &p, &mc, weight_data, data_size) != TN_OK) {
            fprintf(stderr, "Failed to map weight structures from file.\n");
            moe_weights_free(&w, &mc);
            weights_free_pointers(&w);
            mapped_file_close(&mf);
            threadpool_destroy(tp);
            return 1;
        }

        /* Native-format twin of the GGUF set_model_bytes call above
         * (2026-07-17, independent-review finding: without this, any native
         * model that isn't exactly BitNet-2B kept the hardcoded pre-load
         * estimate forever). Per-token traffic = ternary layers + norms
         * (weight data minus the BF16 embedding table, which is read one
         * row per token) + the classifier at its selected precision (the
         * classifier is derived from that embedding: BF16 = full table,
         * INT8/INT4 = half/quarter). Native MoE (scale_mode==2) overcounts
         * inactive experts here — same TODO as the GGUF branch. */
        {
            double embed_bytes = (double)p.vocab_size * p.dim * 2.0;
            const TnHardwareProfile *hp_n = tn_hardware_profile_get();
            double cls_bytes = embed_bytes; /* BF16 default */
            if (hp_n && hp_n->classifier_fmt == TN_CLS_INT8) cls_bytes = embed_bytes / 2.0;
            if (hp_n && hp_n->classifier_fmt == TN_CLS_INT4) cls_bytes = embed_bytes / 4.0;
            double per_tok = ((double)data_size - embed_bytes) + cls_bytes;
            tn_hardware_profile_set_model_bytes(per_tok, cls_bytes);
            if (hp_n && per_tok > 0.0) {
                printf("[profile] Data/token (loaded model): %.0f MB -> "
                       "ceiling %.1f tok/s at %.1f GB/s\n",
                       per_tok / (1024.0 * 1024.0),
                       hp_n->theoretical_ceiling, hp_n->measured_bw_gbps);
            }
        }

        tn_progress_stage(3, 4, "Preparing runtime...", stdout_is_tty);

        /* KV Strategy — measured AFTER model weights are loaded so that any F32-dequantised
         * weight allocations (MLA projections, shared experts, norms) are already counted in
         * consumed RAM.  For mmap'd GGUF models the raw quantised expert bytes don't use
         * physical RAM until accessed, so only the upfront malloc'd F32 blocks matter here.
         * Re-measuring at this point prevents DeepSeek-style OOM where a 163840-token context
         * would require 7+ GB KV cache on a machine that only has 2–3 GB left after load.
         *
         * This is the native-format twin of load_gguf_model()'s identical KV-strategy/
         * RunState-allocation sequence (Phase 18 Stage 3) — native `.bin` models have no
         * draft-model use case (see cli/model_load.h), so this stays inline here rather
         * than sharing that GGUF-only helper. */
        {
            tn_i64 post_load_ram = tn_get_free_ram();
            KVStrategyResult kv_res = select_kv_strategy(&p, post_load_ram, &mc);
            p.seq_len = kv_res.max_seq_len;
            kv_strategy_print(&kv_res, p.seq_len);
        }

        /* Setup RunState */
        s = (RunState *)malloc(sizeof(RunState));
        if (!s) {
            fprintf(stderr, "Failed to allocate RunState header.\n");
            if (mc.is_moe) moe_weights_free(&w, &mc);
            weights_free_pointers(&w);
            mapped_file_close(&mf);
            threadpool_destroy(tp);
            return 1;
        }

        /* Qwen3.5/3.6 hybrid models and Qwen3-MoE models never read the generic
         * key_cache/value_cache (they use their own correctly-sized
         * q35_key_cache/q35_value_cache or qwen3moe_key_cache/
         * qwen3moe_value_cache, allocated below) — skip_kv_cache=true avoids a
         * multi-GB zeroed buffer nobody reads for those models' context. See
         * run_state_alloc_ex's header comment. */
        if (run_state_alloc_ex(s, &p, p.seq_len, mc.has_linear_attn || mc.has_qk_norm ||
                                               mc.mla_absorbed) != TN_OK) {
            fprintf(stderr, "Failed to allocate RunState buffers.\n");
            free(s);
            if (mc.is_moe) moe_weights_free(&w, &mc);
            weights_free_pointers(&w);
            mapped_file_close(&mf);
            threadpool_destroy(tp);
            return 1;
        }

        /* Phase 17.7: MLA k_rope_cache (allocated only when has_mla=1) */
        if (mc.has_mla) {
            if (mla_run_state_alloc(s, &p, &mc, p.seq_len) != TN_OK) {
                fprintf(stderr, "Failed to allocate MLA k_rope_cache.\n");
                run_state_free(s);
                free(s);
                if (mc.is_moe) moe_weights_free(&w, &mc);
                weights_free_pointers(&w);
                mapped_file_close(&mf);
                threadpool_destroy(tp);
                return 1;
            }
        }

        /* Qwen3.5/3.6 hybrid attention state (allocated only when has_linear_attn=1) */
        if (mc.has_linear_attn) {
            if (q35_run_state_alloc(s, &p, &mc, p.seq_len) != TN_OK) {
                fprintf(stderr, "Failed to allocate Qwen3.5/3.6 hybrid attention state.\n");
                run_state_free(s);
                free(s);
                if (mc.is_moe) moe_weights_free(&w, &mc);
                weights_free_pointers(&w);
                mapped_file_close(&mf);
                threadpool_destroy(tp);
                return 1;
            }
        }

        /* Qwen3-MoE attention state (allocated only when has_qk_norm=1) */
        if (mc.has_qk_norm) {
            if (qwen3moe_run_state_alloc(s, &p, &mc, p.seq_len) != TN_OK) {
                fprintf(stderr, "Failed to allocate Qwen3-MoE attention state.\n");
                run_state_free(s);
                free(s);
                if (mc.is_moe) moe_weights_free(&w, &mc);
                weights_free_pointers(&w);
                mapped_file_close(&mf);
                threadpool_destroy(tp);
                return 1;
            }
        }
    }

    /* RoPE pair layout: from the GGUF architecture unless --rope-layout says
     * otherwise (e.g. a GGUF converted with a non-standard Q/K order). */
    if (args.rope_layout >= 0) p.rope_layout = args.rope_layout;
    if (args.verbose || args.rope_layout >= 0)
        printf("RoPE layout: %s%s\n", rope_layout_name(p.rope_layout),
               args.rope_layout >= 0 ? " (--rope-layout)" : " (from model architecture)");

    /* The disk KV store's identity of these weights (--kv-disk-dir): see
     * src_model_id(); a native model's file is hashed the same way. */
    uint64_t kv_weights_id = 0;
    if (args.kv_disk_dir && *args.kv_disk_dir)
        kv_weights_id = src ? src_model_id(src) : kv_disk_file_id(mf.data, mf.size, 4096);

    /* Tokenizer */
    Tokenizer t;
    memset(&t, 0, sizeof(t));
    if (args.tokenizer_path) {
        if (tokenizer_load(&t, args.tokenizer_path) != TN_OK) {
            fprintf(stderr, "Failed to load tokenizer: %s\n", args.tokenizer_path);
            run_state_free(s);
            free(s);
            if (mc.is_moe) moe_weights_free(&w, &mc);
            weights_free_pointers(&w);
            mapped_file_close(&mf);
            threadpool_destroy(tp);
            return 1;
        }
        /* When the model is GGUF, pull chat_template and special token IDs
         * from the GGUF metadata if the .bin tokenizer did not supply them.
         * This keeps the tokenizer modular: external .bin files carry vocab/BPE
         * while the model file is the authoritative source for chat format. */
        if (is_gguf) {
            if (!t.chat_template) {
                const GGUFMeta *m = gguf_meta_find(&gguf_hdr, "tokenizer.chat_template");
                if (m && m->val_type == GGUF_VAL_STRING && m->val.string.len > 0) {
                    t.chat_template = (char *)malloc(m->val.string.len + 1);
                    if (t.chat_template) {
                        memcpy(t.chat_template, m->val.string.str, m->val.string.len);
                        t.chat_template[m->val.string.len] = '\0';
                        fprintf(stderr, "[tokenizer] chat_template patched from GGUF metadata\n");
                    }
                }
            }
            /* GGUF metadata is authoritative for BOS/EOS when the .bin vocab
             * scan did not find a match (eos_token_id < 0 means no candidate
             * from the BOS_CANDIDATES / EOS_PRIMARY lists was present in this
             * model's vocabulary, e.g. DeepSeek uses <｜begin▁of▁sentence｜>
             * which is not in the generic candidate lists). */
            if (t.bos_token_id < 0)
                t.bos_token_id = (int)gguf_meta_u32(&gguf_hdr, "tokenizer.ggml.bos_token_id", (uint32_t)-1);
            if (t.eos_token_id < 0) {
                t.eos_token_id = (int)gguf_meta_u32(&gguf_hdr, "tokenizer.ggml.eos_token_id", (uint32_t)-1);
                /* Ensure eos_list is populated so agent_loop.c EOS detection
                 * also fires — agent_loop only iterates eos_list, not eos_token_id */
                if (t.eos_token_id >= 0 && t.n_eos < TN_TOKENIZER_MAX_EOG) {
                    int already = 0;
                    for (int _i = 0; _i < t.n_eos; _i++)
                        if (t.eos_list[_i] == t.eos_token_id) { already = 1; break; }
                    if (!already)
                        t.eos_list[t.n_eos++] = t.eos_token_id;
                }
            }
        }
    } else if (is_gguf) {
        /* Phase 34.5: Auto-load tokenizer from GGUF when no external file given */
        TernaryError terr = tokenizer_load_from_gguf(&t, &gguf_hdr);
        /* A tokenizer davros cannot run exactly gives other ids than the
         * model was trained on. An encoder or a Unigram vocab is refused on
         * any other load error too: without its tokenizer such a server
         * answers every text request 400, and --embed fails each line. A
         * decoder keeps the warning below. */
        const char *tok_model = gguf_meta_str(&gguf_hdr, "tokenizer.ggml.model");
        if (terr == TN_ERR_UNSUPPORTED ||
            (terr != TN_OK && (p.is_encoder || (tok_model && strcmp(tok_model, "t5") == 0)))) {
            fprintf(stderr, terr == TN_ERR_UNSUPPORTED
                            ? "Error: the model's tokenizer is not supported (see above).\n"
                            : "Error: the model's tokenizer did not load (see above).\n");
            run_state_free(s);
            free(s);
            if (mc.is_moe) moe_weights_free(&w, &mc);
            weights_free_pointers(&w);
            mapped_file_close(&mf);
            threadpool_destroy(tp);
            return 1;
        }
        if (terr != TN_OK) {
            fprintf(stderr, "[WARN] GGUF tokenizer load failed (err=%d). "
                    "Run with --tokenizer <path> to specify one.\n", (int)terr);
            /* Non-fatal: engine can still run if tokens passed externally */
        }
    }

    /* --chat-template-file replaces the model's template for the CLI and
     * --server alike (both render from t.chat_template). Some GGUFs ship a
     * broken one — the official BitNet b1.58 2B-4T file appends eos_token
     * after the generation prompt (2026-10-19). */
    int chat_template_from_file = 0;
    if (args.chat_template_file) {
        size_t tl = 0;
        char *tmpl = tn_read_text_file(args.chat_template_file, (size_t)1 << 20, &tl);
        if (!tmpl) {
            fprintf(stderr, "[WARN] cannot read --chat-template-file '%s' (1 B..1 MiB); "
                    "keeping the model's template\n", args.chat_template_file);
        } else {
            free(t.chat_template);
            t.chat_template = tmpl;
            /* The file is the template for every request, as llama.cpp's
             * override is: the GGUF's tool_use variant no longer applies. */
            free(t.chat_template_tool_use);
            t.chat_template_tool_use = NULL;
            chat_template_from_file = 1;
            fprintf(stderr, "[tokenizer] chat template from %s (%zu bytes)\n",
                    args.chat_template_file, tl);
        }
    }

    tn_progress_stage(4, 4, "Ready.", stdout_is_tty);
    tn_progress_done(stdout_is_tty);

    /* ── Phase 18: speculative decoding draft model (optional) ──────────────
     * --draft-model is the only way this ever activates -- see cli/args.h.
     * Loaded once here so both call sites below (--prompt one-shot and the
     * REPL) can share it. */
    static DraftModel draft_model;
    bool draft_active = false;
    if (args.draft_model_path && lite_parent) {
        /* The engine process loads and runs the draft; /v1/config names it. */
        memset(&draft_model, 0, sizeof(draft_model));
    } else if (args.draft_model_path) {
        /* The server's slots draft whole requests: the model's context. */
        int draft_ctx = args.server_mode ? s->max_seq_len : args.max_tokens + args.spec_length + 64;
        if (draft_model_load(&draft_model, args.draft_model_path, p.vocab_size, draft_ctx, tp) != TN_OK) {
            fprintf(stderr, "Error: failed to load --draft-model '%s'.\n", args.draft_model_path);
            tokenizer_free(&t);
            if (mc.has_mla) mla_run_state_free(s, p.n_layers);
            if (mc.has_linear_attn) q35_run_state_free(s, &p, &mc);
            if (mc.has_qk_norm) qwen3moe_run_state_free(s, &p);
            run_state_free(s);
            free(s);
            if (mc.is_moe) moe_weights_free(&w, &mc);
            weights_free_pointers(&w);
            if (gguf_store) weights_free_gguf(gguf_store);
            if (is_gguf) gguf_header_free(&gguf_hdr);
            src_model_close(src);
            mapped_file_close(&mf);
            threadpool_destroy(tp);
            return 1;
        }
        draft_active = true;
    }

    /* ── Phase 30: process reward model for --mcts (optional) ───────────── */
    mcts_options_defaults(&args.mcts);
    static PrmModel prm;
    memset(&prm, 0, sizeof(prm));
    if (args.prm_path && !lite_parent &&
        prm_load(&prm, args.prm_path, args.prm_format, args.prm_good, args.prm_bad,
                 s->max_seq_len, tp) != TN_OK) {
        fprintf(stderr, "[prm] continuing without a PRM: steps are scored by the model itself\n");
    }

    /* ── Phase 19: LoRA adapter (optional) ───────────────────────────────────
     * --lora is the only way this ever activates -- see cli/args.h. Applies
     * to the *primary* model's RunState only (s->active_lora), never the
     * draft model's -- see docs/ai/decision-log.md for the scope rationale.
     * v1 covers the generic dense/GQA attention/FFN path only; lora_load()
     * itself doesn't know or care about the model's architecture family, so
     * loading succeeds even for MLA/Qwen3-MoE/hybrid models, but
     * attention_forward()/ffn_forward() only read active_lora on the
     * generic path -- the adapter would silently have no effect on those
     * architectures. */
    LoRAWeights lora;
    bool lora_active = false;
    if (args.num_loras && !args.server_mode) {
        fprintf(stderr, "Error: --lora name=path serves named adapters with --server; "
                        "without it give one --lora <path>\n");
        return 1;
    }
    /* --server loads its adapters into the API's registry (server_loras). */
    if (args.lora_path && !args.server_mode) {
        int l_q_dim, l_kv_dim;
        lora_registry_shape(&p, &mc, &l_q_dim, &l_kv_dim);
        if (lora_load_ex(&lora, args.lora_path, p.dim, l_q_dim, l_kv_dim, p.hidden_dim, p.n_layers) != TN_OK) {
            fprintf(stderr, "Error: failed to load --lora '%s'.\n", args.lora_path);
            if (draft_active) draft_model_free(&draft_model);
            prm_free(&prm);
            tokenizer_free(&t);
            if (mc.has_mla) mla_run_state_free(s, p.n_layers);
            if (mc.has_linear_attn) q35_run_state_free(s, &p, &mc);
            if (mc.has_qk_norm) qwen3moe_run_state_free(s, &p);
            run_state_free(s);
            free(s);
            if (mc.is_moe) moe_weights_free(&w, &mc);
            weights_free_pointers(&w);
            if (gguf_store) weights_free_gguf(gguf_store);
            if (is_gguf) gguf_header_free(&gguf_hdr);
            src_model_close(src);
            mapped_file_close(&mf);
            threadpool_destroy(tp);
            return 1;
        }
        lora_active = true;
        s->active_lora = &lora;
        fprintf(stderr, "[lora] '%s' active (rank %d, alpha %.1f, q_dim %d, kv_dim %d)\n",
                args.lora_path, lora.rank, (double)lora.alpha, l_q_dim, l_kv_dim);
    }

    /* ── Phase 15: RAG initialisation ────────────────────────────────────── */
    RagContext rag;
    memset(&rag, 0, sizeof(rag));
    int rag_ok = 0;
    SteerSet steer;   /* --control-vector (loaded below) */
    memset(&steer, 0, sizeof(steer));

    if (args.memory_db_path) {
        TernaryError err = vector_db_open(&rag.db, args.memory_db_path, p.dim);
        if (err != TN_OK) {
            fprintf(stderr, "[RAG] Warning: could not open vector DB '%s' (err=%d). "
                    "Memory features disabled.\n", args.memory_db_path, (int)err);
        } else {
            err = embedder_init(&rag.emb, &p, &mc);
            if (err != TN_OK) {
                fprintf(stderr, "[RAG] Warning: could not initialise embedder (%s). "
                        "Memory features disabled.\n", tn_error_str(err));
                vector_db_close(&rag.db);
            } else {
                rag.enabled = 1;
                rag_ok = 1;
                printf("[RAG] Memory enabled — %d entries in '%s'\n",
                       rag.db.num_entries, args.memory_db_path);
            }
        }
    }
    /* ─────────────────────────────────────────────────────────────────────── */

    /* ── Phase 34: Vision pipeline (extracted to multimodal/vision_pipeline.c
     * in Phase 22.2 so the HTTP API can reuse it for image_url uploads) ──── */
    /* Phase 27: attention kernel + head-parallel threshold (tile size from L1d). */
    attn_kernel_configure(args.attn_kernel ? (AttnKernel)attn_kernel_parse(args.attn_kernel)
                                           : ATTN_KERNEL_STANDARD,
                          args.attn_tile, config_head_dim(&p));
    attn_parallel_min_ctx_set(args.attn_parallel_min_ctx);
    if (args.verbose || args.attn_kernel) {
        const CacheInfo *ci = tn_cache_info();
        printf("Attention: %s kernel (tile %d), heads parallel from %d ctx; L1d %d KiB, L2 %d KiB (%s)\n",
               attn_kernel_name(attn_kernel_get()), attn_tile_get(), attn_parallel_min_ctx_get(),
               ci->l1d_bytes / 1024, ci->l2_bytes / 1024, tn_cache_source_name(ci->source));
    }

    /* ROADMAP 3.16: --control-vector files, the default steering of every
     * generation (args_fill_gen_params) and the vectors a server request
     * may pick by name. The CPU forward pass applies them, and a device's
     * parts where they say so (place_devices checks); a model that runs
     * elsewhere would silently ignore them, so those are refused. */
    if (args.n_cvec > 0) {
        const char *nosteer = mc.is_nemotron_h ? "nemotron_h_moe models"
                            : (mc.has_linear_attn || mc.has_mla || w.q35_is_q2_0_model) ? "this architecture"
                            : args.remote_layers ? "--remote-layers" : NULL;
        const char *paths[STEER_MAX_VECTORS];
        for (int i = 0; i < args.n_cvec; i++) paths[i] = args.cvec_path[i];
        if (nosteer) {
            fprintf(stderr, "Error: --control-vector is not supported with %s yet (the CPU forward "
                            "pass of llama-style, Qwen, Gemma and Phi models applies it)\n", nosteer);
            exit_code = 1;
            goto cleanup_after_run;
        }
        if (steer_set_load(&steer, paths, args.cvec_scale, args.n_cvec, p.n_layers, p.dim, args.cvec_l0,
                           args.cvec_l1) != TN_OK) {
            exit_code = 1;
            goto cleanup_after_run;
        }
        args.steer = &steer;
        fprintf(stderr, "[steer] %d control vector%s, layers %d-%d\n", steer.n, steer.n == 1 ? "" : "s",
                steer.l0, steer.l1);
    }

    /* An encoder (bert, nomic-bert) loads only its encoder weights: every
     * generation path would read the empty decoder fields. */
    if (p.is_encoder && !args.embed_text && !args.server_mode && !args.watermark_detect) {
        fprintf(stderr, "Error: this is an embedding model (%s); it cannot generate text. "
                "Use --embed <text> or --server (POST /v1/embeddings)\n", gguf_hdr.arch);
        exit_code = 1;
        goto cleanup_after_run;
    }
    /* A causal reranker (Qwen3-Reranker) scores pairs; its LM head may not
     * be in the file (http_server.c handle_chat_completions). */
    if (p.pooling == ENC_POOL_RANK && !args.server_mode) {
        fprintf(stderr, "Error: this is a reranker (%s); it cannot generate text. "
                "Use --server (POST /v1/rerank)\n", gguf_hdr.arch);
        exit_code = 1;
        goto cleanup_after_run;
    }

    /* Phase 28.1: --plan-layers prints a RAM-proportional split and exits. */
    if (args.plan_layers) {
        long long ram[DIST_MAX_NODES];
        int starts[DIST_MAX_NODES], ends[DIST_MAX_NODES], n = 0;
        char buf[256];
        snprintf(buf, sizeof(buf), "%s", args.plan_layers);
        char *save = NULL;
        for (char *t = strtok_r(buf, ",", &save); t && n < DIST_MAX_NODES; t = strtok_r(NULL, ",", &save))
            ram[n++] = (long long)(atof(t) * 1073741824.0);
        if (n == 0) {
            fprintf(stderr, "Error: --plan-layers needs GB,GB,... (max %d nodes)\n", DIST_MAX_NODES);
        } else {
            dist_plan_layers_by_ram(p.n_layers, ram, n, starts, ends);
            printf("Layer plan for %d layers over %d node(s):\n", p.n_layers, n);
            for (int i = 0; i < n; i++)
                printf("  node %d (%.1f GB): layers %d-%d%s\n", i, (double)ram[i] / 1073741824.0,
                       starts[i], ends[i], i == 0 ? "  (coordinator)" : "");
            if (n > 1) {
                printf("Coordinator: --remote-layers ");
                for (int i = 1; i < n; i++)
                    printf("%sHOST%d:PORT@%d-%d", i > 1 ? "," : "", i, starts[i], ends[i]);
                printf("\nWorker i:    --rpc-worker PORT --layers <its range>\n");
            }
        }
        args.prompt = NULL;
        args.server_mode = 0;
        goto cleanup_after_run;
    }

    /* Phase 28: worker mode serves a layer range and never generates. */
    if (args.rpc_worker_port > 0) {
        int a = 0, b = p.n_layers;
        if (!args.worker_layers || sscanf(args.worker_layers, "%d-%d", &a, &b) != 2 ||
            a < 0 || b > p.n_layers || a >= b) {
            fprintf(stderr, "Error: --rpc-worker needs --layers A-B within 0-%d\n", p.n_layers);
            exit_code = 1;
        } else {
            DistWorkerOpts wo = { args.rpc_worker_port, !args.rpc_bind_all, a, b,
                                  args.client_timeout_s, &p, &w, s, &mc, tp };
            if (rt_err != 0 || dist_worker_run(&wo) != TN_OK) exit_code = 1;
            davros_rt_shutdown();
        }
        args.prompt = NULL;
        args.server_mode = 0;
        goto cleanup_after_run;
    }

    /* Phase 28: coordinator — connect to the workers for remote layer ranges. */
    static DistPlan dist_plan;
    int dist_active = 0;
    if (args.remote_layers) {
        if (draft_active) {
            fprintf(stderr, "Error: --draft-model cannot be combined with --remote-layers\n");
            exit_code = 1;
            goto cleanup_after_run;
        }
        /* The embedder runs its own sequence from position 0 through every
         * layer, and a worker keeps one KV cache: memory search would
         * overwrite the conversation's remote KV. The CLI's image is read
         * above, before the workers are connected, into local layers only.
         * The --prm judge is another model: its forward passes would reach
         * the plan too, with its own hidden size. */
        if (rag_ok || args.image_path || prm.loaded) {
            fprintf(stderr, "Error: --%s cannot be combined with --remote-layers\n",
                    rag_ok ? "memory-db" : args.image_path ? "image" : "prm");
            exit_code = 1;
            goto cleanup_after_run;
        }
        int parsed = dist_plan_parse(&dist_plan, args.remote_layers, p.n_layers) == 0;
        dist_plan.retry_s = args.remote_retry_s;
        dist_plan.wire = args.remote_wire;
        /* Unless --remote-retry-s was given, the start-up wait outlasts a
         * worker's default --client-timeout: a coordinator stopped while it
         * held the worker frees the slot only then (review F1, 2026-11-26). */
        int startup_floor_s = DAVROS_CLIENT_TIMEOUT_DEFAULT + 5;
        dist_plan.startup_s = args.remote_retry_set || args.remote_retry_s >= startup_floor_s
                                  ? args.remote_retry_s : startup_floor_s;
        dist_plan.step_timeout_s = args.client_timeout_s;
        /* --isolate-engine: the engine process connects (a worker serves
         * one coordinator); the server checks the plan only. */
        if (!parsed || (!lite_parent && dist_plan_connect(&dist_plan, &p, &w, &mc, tp) != TN_OK)) {
            fprintf(stderr, "Error: could not set up --remote-layers\n");
            dist_plan_close(&dist_plan);
            exit_code = 1;
            goto cleanup_after_run;
        }
        if (!lite_parent) {
            dist_plan_set_active(&dist_plan);
            dist_active = 1;
        }
    }

    /* Phase 38: background update check for --prompt and the REPL, only
     * when a person is watching stderr: the same "update" xtc_svr as the
     * server's, a child of the CLI's app (cli_app.h). Never blocks. */
    static UpdateSvr cli_update;
    UpdateInfo update_info;
    memset(&update_info, 0, sizeof(update_info));
    int update_notice = 0;
    if (!args.watermark_detect && !args.perplexity_file && !args.eval_vectors &&
        !args.imatrix_collect && !args.embed_text && !args.server_mode &&
        isatty(fileno(stderr))) {
        UpdateOptions uo;
        args_fill_update_options(&args, &uo);
        update_notice = !update_checks_disabled(&uo);
        if (update_notice) update_svr_init(&cli_update, &uo, DAVROS_VERSION_STR);
    }

    /* Execution Mode */
    if (args.embed_text) {
        EmbedRun er = { &args, &p, &w, &mc, s, &t, tp, 1 };
        CliAppModel cm = { &p, &w, &mc, &t, tp, s, NULL, NULL, NULL, NULL };
        exit_code = davros_rt_init() == 0 ? cli_app_run(&cm, embed_mode, &er) : 1;
    } else if (args.imatrix_collect) {
        ImatrixRun ir = { &args, &gguf_hdr, &p, &w, s, &mc, &t, tp, 1 };
        CliAppModel cm = { &p, &w, &mc, &t, tp, s, NULL, NULL, NULL, NULL };
        exit_code = rt_err == 0 ? cli_app_run(&cm, imatrix_collect_mode, &ir) : 1;
    } else if (args.eval_vectors) {
        EvalVectorsRun er = { &args, &p, &w, s, &mc, &t, tp, 1 };
        CliAppModel cm = { &p, &w, &mc, &t, tp, s, NULL, NULL, NULL, NULL };
        exit_code = rt_err == 0 ? cli_app_run(&cm, eval_vectors_mode, &er) : 1;
    } else if (args.perplexity_file) {
        PplRun pr;
        memset(&pr, 0, sizeof(pr));
        pr.args = &args; pr.p = &p; pr.w = &w; pr.s = s; pr.mc = &mc; pr.t = &t; pr.tp = tp;
        CliAppModel cm = { &p, &w, &mc, &t, tp, s, NULL, NULL, NULL, NULL };
        exit_code = rt_err == 0 ? cli_app_run(&cm, perplexity_mode, &pr) : 1;
    } else if (args.watermark_detect) {
        /* Phase 33: offline watermark detection — tokenize the text with this
         * model's tokenizer and score it with the configured key/gamma. */
        GenerationParams gp;
        args_fill_gen_params(&args, &gp);
        WatermarkResult wr;
        if (watermark_detect_text(&gp.watermark, &t, args.watermark_detect, &wr) != TN_OK) {
            fprintf(stderr, "Error: could not tokenize --watermark-detect text.\n");
        } else {
            printf("watermark: tokens_scored=%d green=%d green_fraction=%.3f z=%.2f -> %s\n",
                   wr.n_scored, wr.n_green, wr.green_fraction, wr.z_score,
                   wr.z_score >= WATERMARK_DETECT_Z_THRESHOLD ? "WATERMARKED" : "not detected");
        }
    } else if (args.server_mode) {
        /* The libxtc runtime (design P0) started before the hardware probe;
         * the server runs without it when it failed (said above). */
        /* Phase 21: Start OpenAI-compatible API server */
        static ApiContext api_ctx;
        api_context_init(&api_ctx, &p, &w, s, &mc, &t, tp);
        const MainModel mm = { &p, &w, &mc, tp, s, &loaded_cfg, simd_forced, src_kind, &gguf_hdr,
                               gguf_store, src, &mf, kv_weights_id };
        if (server_loras(&api_ctx, &args, &p, &mc) != 0) return 1;
        /* Startup --lora on these is refused above (nemo_no); refuse the
         * run-time loads --lora-dir would allow as well. */
        if (mc.is_nemotron_h)
            lora_registry_refuse(&api_ctx.loras, "LoRA adapters are not supported for nemotron_h_moe "
                                 "models yet");
        if (args.lora_dir) api_ctx.server_config.lora_dir = strdup(args.lora_dir);
        {
            UpdateOptions uo;   /* the "update" xtc_svr's settings; it reads the cache file now */
            args_fill_update_options(&args, &uo);
            update_svr_init(&api_ctx.update, &uo, DAVROS_VERSION_STR);
        }

        /* Phase 22: API hardening knobs, off by default */
        api_ctx.server_config.cors.enabled = args.cors_enabled;
        for (int ci = 0; ci < args.num_cors_origins; ci++) {
            server_config_add_cors_origin(&api_ctx.server_config, args.cors_origins[ci]);
        }
        if (args.api_key) api_ctx.server_config.auth.api_key = strdup(args.api_key);
        api_ctx.server_config.metrics.enabled = args.metrics_enabled;
        api_ctx.server_config.otlp_endpoint = args.otlp_endpoint;
        if (args.otlp_endpoint) {
            const char *why = NULL;
            if (otlp_start(args.otlp_endpoint, &why) != 0) {
                fprintf(stderr, "Error: %s\n", why);
                return 1;
            }
            printf("[otlp] request spans go to %s\n", args.otlp_endpoint);
            /* The recorded path of each request rides on its span. */
            otlp_request_traces(args.trace_requests || args.debug_endpoints);
        }
        api_ctx.server_config.debug_endpoints = args.debug_endpoints;
        api_ctx.server_config.trace_requests = args.trace_requests;
        api_ctx.server_config.web_ui = args.web_ui_mode;
        int batch_given = 0;
        engine_config(&api_ctx, &args, kv_weights_id, &batch_given);
        api_ctx.server_config.steer = args.steer;
        for (int i = 0; args.steer && i < args.n_cvec; i++) {
            api_ctx.server_config.steer_paths[i] = args.cvec_path[i];
            api_ctx.server_config.steer_scales[i] = args.cvec_scale[i];
        }
        api_ctx.server_config.steer_n = args.steer ? args.n_cvec : 0;
        api_ctx.server_config.steer_l0 = args.cvec_l0;
        api_ctx.server_config.steer_l1 = args.cvec_l1;
        /* Phase 30: --mcts* are the request defaults; --prm the judge. */
        api_ctx.server_config.mcts = args.mcts;
        api_ctx.server_config.mcts_max = args.mcts_max;
        if (prm.loaded) {
            const char *pb = strrchr(args.prm_path, '/');
            api_ctx.prm = &prm;
            api_ctx.server_config.prm_model = pb ? pb + 1 : args.prm_path;
        }
        {
            /* A directory's id is its name: "dir/" ends in a slash. A
             * fitted model keeps its source's (--fit). */
            char *mp = strdup(fit_cmd_info()->on ? fit_cmd_info()->source : args.model_path);
            size_t ml = mp ? strlen(mp) : 0;
            while (ml > 1 && mp[ml - 1] == '/') mp[--ml] = '\0';
            const char *base = mp ? strrchr(mp, '/') : NULL;
            api_ctx.server_config.model_id = mp ? strdup(base ? base + 1 : mp) : NULL;
            free(mp);
            api_ctx.server_config.model_source = src_kind_name(src_kind);
            api_ctx.model_path = args.model_path;   /* the file served (a --fit copy's) */
            api_ctx.gguf_hdr = src_kind == SRC_KIND_GGUF ? &gguf_hdr : NULL;
            const FitInfo *fi = fit_cmd_info();
            if (fi->on) {
                struct ServerFitInfo *sf = &api_ctx.server_config.fit;
                sf->on = 1;
                sf->cached = fi->cached;
                sf->approximate = fi->approximate;
                sf->budget = fi->budget;
                sf->target = fi->target;
                sf->codes = fi->codes;
                sf->calib = fi->calib ? args.fit_calib : NULL;
                sf->sensitivity = fi->sensitivity;
                sf->source = fi->source;
                sf->file = fi->file;
                sf->plan = fi->plan;
                sf->seconds = fi->seconds;
                sf->cache_mb = fi->cache_mb;
            }
        }
        if (args.ui_title) api_ctx.server_config.ui_title = strdup(args.ui_title);
        api_ctx.server_config.ui_logo = args.ui_logo;
        api_ctx.server_config.chat_format = args.chat_format;
        api_ctx.server_config.allow_request_template = args.no_request_template ? 0 : 1;
        api_ctx.server_config.allow_config_write = args.no_config_write ? 0 : 1;
        api_ctx.server_config.chat_template_source =
            !t.chat_template ? "none" : (chat_template_from_file ? "file" : "gguf");
        api_ctx.server_config.best_of = args.best_of;
        if (draft_active) {
            api_ctx.draft_cfg = &draft_model.config;
            api_ctx.draft_w = &draft_model.weights;
            api_ctx.draft_mc = &draft_model.moe_config;
            api_ctx.draft_name = args.draft_model_path;
        } else if (lite_parent) {
            /* /v1/config names it; the engine process drafts with it. */
            api_ctx.draft_name = args.draft_model_path;
        }
        api_ctx.server_config.client_timeout_s = args.client_timeout_s;
        api_ctx.server_config.max_connections = args.max_connections;
        api_ctx.server_config.keepalive_timeout_s = args.keepalive_timeout_s;
        api_ctx.server_config.keepalive_requests = args.keepalive_requests;
        api_ctx.server_config.encoder_max_tokens = args.encoder_max_tokens;
        api_ctx.server_config.best_of_max = args.best_of_max;
        api_ctx.server_config.max_n = args.max_n;
        api_ctx.server_config.reasoning_format = args.reasoning_format;
        api_ctx.server_config.reasoning_budget = args.reasoning_budget;
        api_ctx.server_config.grammar_memory_mb = args.grammar_memory_mb;
        gbnf_memory_limit_set((size_t)args.grammar_memory_mb << 20);
        api_ctx.server_config.max_tokens_limit =
            (args.max_tokens_limit > 0 && args.max_tokens_limit < p.seq_len)
                ? args.max_tokens_limit : p.seq_len;
        if (args.static_dir) api_ctx.server_config.static_dir = strdup(args.static_dir);
        if (args.server_host) api_ctx.server_config.host = strdup(args.server_host);
        if (args.tls_cert) {
            api_ctx.server_config.tls_cert = strdup(args.tls_cert);
            api_ctx.server_config.tls_key = strdup(args.tls_key);
            api_ctx.server_config.tls_session_tickets = args.tls_session_tickets;
        }
        if (args.vision_path && args.proj_path) {
            api_ctx.server_config.vision_path = strdup(args.vision_path);
            api_ctx.server_config.proj_path   = strdup(args.proj_path);
        }

        /* --device vulkan: place the model's layers on the device (and the
         * CPU, with --gpu-layers) and give the server's batch core one KV
         * region per --parallel request on each. */
        /* --isolate-engine's server places nothing: the engine process
         * (this program re-run with the same arguments) does, as below. */
        const int engines_here = !args.isolate_engine || engine_child_is();
        if (engines_here && args.device && strcmp(args.device, "cpu") != 0 &&
            place_devices(&api_ctx, &args, &mm, batch_given) != 0)
            return 1;
        /* After the primary's parts: a served model on a device sizes its
         * own against what the device has free once the primary has its.
         * --isolate-engine's server loads its shells of them (the engine
         * process loads them whole). */
        if (server_models(&api_ctx, &args) != 0) return 1;

        /* The app runs on this thread; SIGINT/SIGTERM (on Windows Ctrl-C,
         * Ctrl-Break and closing the console) drain it. In the engine
         * process the engines' app runs until the server drains it. */
        TernaryError api_err = TN_OK;
        if (engine_child_is())
            exit_code = api_engine_child_run(&api_ctx, engine_child_ready);
        else if (batch)
            exit_code = batch_cmd_run(&api_ctx, batch_in, batch_out, args.parallel);
        else
            api_err = api_server_run(args.server_port, &api_ctx);
        if (api_err == TN_OK && atomic_load(&api_ctx.app_failed)) exit_code = 1;   /* not a requested stop */
        /* A lost GPU: the drain ran; 70 (EX_SOFTWARE) for a service manager. */
        if (api_err == TN_OK && atomic_load(&api_ctx.device_lost)) exit_code = 70;
        if (api_err != TN_OK) {
            fprintf(stderr, "Error: Failed to start API server on port %d: %s\n",
                    args.server_port, tn_error_str(api_err));
            exit_code = 1;
        }
        device_teardown(&api_ctx);   /* after the engine stopped */
        davros_rt_shutdown();
#if TN_SANITIZED
        /* A sanitizer build forgets the context here. It is static (for this
         * function's frame), and LeakSanitizer takes what a static object
         * still points to for live memory, so a member the teardown did not
         * free would end the run unreported (row 2-51). */
        memset(&api_ctx, 0, sizeof(api_ctx));
#endif
    } else if (args.prompt) {
        OneShot os = { &args, &p, &w, s, &mc, &t, tp, draft_active ? &draft_model : NULL,
                       prm.loaded ? &prm : NULL, dist_active, { &args, &p, &w, s, &mc, &t, tp } };
        CliAppModel cm = { &p, &w, &mc, &t, tp, s, &cli_update,
                           update_notice ? &update_info : NULL, NULL, NULL };
        /* --device names a GPU: the prompt runs on the server's engine (row 5-11).
         * Its placement report goes with the banner, before the blank line
         * that starts the text. */
        static ApiContext dev_ctx;
        const int on_dev = args.device && strcmp(args.device, "cpu") != 0;
        const MainModel mm = { &p, &w, &mc, tp, s, &loaded_cfg, simd_forced, src_kind, &gguf_hdr,
                               gguf_store, src, &mf, kv_weights_id };
        const int up = on_dev && rt_err == 0 ? cli_device_up(&dev_ctx, &args, &mm, &t) : 2;
        if (up == 1) rt_err = 1;
        if (up == 0) cm.dev = &dev_ctx;
        printf("\n");
        exit_code = rt_err == 0 ? cli_app_run(&cm, one_shot_mode, &os) : 1;
        if (cm.dev) cli_device_down(&dev_ctx);
        printf("\n");
    } else {
        ReplRun rr = { &args, &p, &w, s, &mc, &t, tp, rag_ok ? &rag : NULL,
                       draft_active ? &draft_model : NULL, { &args, &p, &w, s, &mc, &t, tp } };
        /* --kv-disk-dir: the REPL's /save and /load, and its turns'
         * checkpoints, on the same store as the server's (ROADMAP 3.15). */
        static KvStore repl_kv;
        repl_kv_setup(&repl_kv, &args, &p, s, &mc, kv_weights_id);
        CliAppModel cm = { &p, &w, &mc, &t, tp, s, &cli_update, update_notice ? &update_info : NULL,
                           kvstore_enabled(&repl_kv) ? &repl_kv : NULL, NULL };
        args.kv_store = cm.kv_store;
        exit_code = rt_err == 0 ? cli_app_run(&cm, repl_mode, &rr) : 1;
        kvstore_fini(&repl_kv);
    }

    if (dist_active) dist_plan_close(&dist_plan);
    moe_stream_report(&w, "run");

    /* Phase 38: one line after the output, from the update server's last
     * answer (the cache, or a check that finished during the run). */
    if (update_notice) {
        char notice[512];
        update_format_notice(&update_info, notice, sizeof(notice));
        if (notice[0]) fprintf(stderr, "\n%s", notice);
    }

cleanup_after_run:
    /* Cleanup */
    steer_set_free(&steer);
    if (draft_active) draft_model_free(&draft_model);
    prm_free(&prm);
    if (lora_active) lora_free(&lora);
    if (rag_ok) {
        embedder_free(&rag.emb);
        vector_db_close(&rag.db);
    }
    /* tokenizer_free is safe unconditionally: t was memset to zero above,
     * and both load paths (--tokenizer file, or GGUF auto-load) populate
     * the same fields it frees. Previously gated on args.tokenizer_path,
     * which skipped cleanup entirely for the GGUF-auto-load path — the
     * common case when no external --tokenizer is passed — leaking the
     * whole vocab (~49k strings) every run. */
    tokenizer_free(&t);
    /* mla_run_state_free/q35_run_state_free/qwen3moe_run_state_free must run
     * before run_state_free() (they free k_rope_cache and the q35_ / qwen3moe_
     * pointer arrays that run_state_free() doesn't know about).
     * mla_run_state_free was previously never called anywhere in the
     * shutdown path — a real leak of k_rope_cache (n_layers malloc'd
     * buffers) + mla_rope_freq on every DeepSeek/MLA run, only its own
     * OOM-cleanup path called it. Fixed here alongside the new
     * q35_run_state_free wiring (see docs/ai/mistakes.md). */
    if (mc.has_mla) mla_run_state_free(s, p.n_layers);
    if (mc.has_linear_attn) q35_run_state_free(s, &p, &mc);
    if (mc.has_qk_norm) qwen3moe_run_state_free(s, &p);
    run_state_free(s);
    free(s);
    if (mc.is_moe) moe_weights_free(&w, &mc);
    weights_free_pointers(&w);
    if (gguf_store) weights_free_gguf(gguf_store);
    if (is_gguf) gguf_header_free(&gguf_hdr);
    src_model_close(src);
    mapped_file_close(&mf);
    threadpool_destroy(tp);

    return exit_code;
}
