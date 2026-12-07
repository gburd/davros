/*
 * api/served_model.c — see api/served_model.h.
 */
#include "api/served_model.h"
#include "api/json_fields.h"
#include "cli/model_load.h"
#include "core/log.h"
#include "core/src_tensor.h"
#include "engine/batch_core.h"
#include "engine/device_worker.h"
#include "kv_cache/kv_strategy.h"
#include "kv_cache/prefix_cache.h"
#include "kv_cache/prompt_store.h"
#include "speculative/draft_model.h"
#include "transformer/encoder.h"
#include "tokenizer/tokenizer_gguf.h"

#include <stdatomic.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <xtc.h>
#include <xtc_app.h>
#include <xtc_fs.h>
#include <xtc_orc.h>
#include <xtc_proc.h>
#include <xtc_reg.h>
#ifdef __GLIBC__
#include <malloc.h>
#endif

/* Contexts a served model gets per slot at most: its trained length, or
 * this when the file names none longer (the primary sizes its own from
 * free RAM; served models share what is left, so they stay modest). */
#define SERVED_MODEL_CTX_MAX 8192

struct ServedModel {
    ApiContext   *ctx;
    LoadedModel   lm;           /* weights, config and slot 0's run state */
    Tokenizer     tok;
    int           tok_ok;
    PrefixCache   cache;
    PromptStore   store;
    LoraRegistry  loras;        /* its adapters, loaded at run time from --lora-dir */
    SteerSet      steer;        /* --control-vector files at its width (n 0: none fit) */
    DraftModel    draft;        /* its draft model (,draft= / "draft"); draft_on 0: none */
    int           draft_on;
    char          draft_file[256];   /* the draft's file name, for /v1/models */
    ThreadPool   *tp;
    EngineShared  sh;
    char          reg_name[MODEL_NAME_MAX + 32];   /* "model.<file>.<seq>" */
    char          dev[32];                         /* its device thread's name */
    atomic_int    started;      /* 0 none, 1 starting or started, -1 failed */
    xtc_pid_t     first_pid;
    size_t        bytes;        /* what the registry counts for it */
    /* Unloaded, its engine stopping (ApiContext.models_retired): down once
     * the engine's clean DOWN has been reported (served_model_engine_down). */
    atomic_int    down;
    struct ServedModel *next;
};

static atomic_int g_seq;

/* Frees what served_model_load built, in reverse order. The engine must
 * have stopped (or never started). */
static void served_free(ServedModel *m) {
    if (m->sh.device[0]) device_worker_stop_join(m->sh.device[0]);
    batch_core_destroy(m->sh.core);
    engine_shared_fini(&m->sh);
    threadpool_destroy(m->tp);
    prefix_cache_free(&m->cache);
    prompt_store_free(&m->store);
    lora_registry_fini(&m->loras);   /* no request holds the model, so none holds an adapter */
    steer_set_free(&m->steer);
    if (m->draft_on) draft_model_free(&m->draft);
    if (m->tok_ok) tokenizer_free(&m->tok);
    loaded_model_free(&m->lm);
    free(m);
}

/*
 * Loader callback: maps path, reads its tokenizer and builds the batch core
 * and the device thread. The engine proc starts later, from a request proc
 * (served_model_start), since this runs on the blocking pool. *bytes is the
 * weights' file bytes plus the KV the core may hold. NULL with why on failure.
 */
static void *served_model_load(void *ud, const char *path, const char *draft, size_t *bytes,
                               char *why, size_t why_cap) {
    ApiContext *ctx = (ApiContext *)ud;
    ServedModel *m = (ServedModel *)calloc(1, sizeof(*m));
    if (!m) { snprintf(why, why_cap, "out of memory"); return NULL; }
    m->ctx = ctx;
    /* Step 1: the weights, at the context the slots will use (the header
     * is read first, so its trained length bounds the hint). */
    if (load_gguf_model(&m->lm, path, false, SERVED_MODEL_CTX_MAX, ctx->tp, false) != TN_OK) {
        snprintf(why, why_cap, "could not load %s as a model (a GGUF or a Hugging Face directory)", path);
        free(m);
        return NULL;
    }
    Config *cfg = &m->lm.config;
    const MoEConfig *mc = &m->lm.moe_config;
    if (cfg->is_encoder || cfg->pooling == ENC_POOL_RANK ||
        !batch_core_supported(&m->lm.weights, mc)) {
        snprintf(why, why_cap,
                 "%s: only models the batched server runs (dense, Qwen3, Qwen3.5, MLA, "
                 "Mamba, Nemotron-H, routed experts) can be served beside the primary one", path);
        served_free(m);
        return NULL;
    }
    /* Step 2: the tokenizer the file carries. */
    m->tok_ok = tokenizer_load_from_gguf(&m->tok, &m->lm.gguf_hdr) == TN_OK;
    if (!m->tok_ok) {
        snprintf(why, why_cap, "%s carries no tokenizer davros reads", path);
        served_free(m);
        return NULL;
    }
    /* Step 3: its adapters' registry, of its shape (none loaded yet). */
    int q_dim, kv_dim;
    lora_registry_shape(cfg, mc, &q_dim, &kv_dim);
    if (lora_registry_init(&m->loras, cfg->dim, q_dim, kv_dim, cfg->hidden_dim,
                           cfg->n_layers) != 0) {
        snprintf(why, why_cap, "%s: could not set up its LoRA adapters", path);
        served_free(m);
        return NULL;
    }
    m->loras.max = ctx->loras.max;
    if (mc->is_nemotron_h)
        lora_registry_refuse(&m->loras,
                             "LoRA adapters are not supported for nemotron_h_moe models yet");
    /* The control vectors, when they fit it and its forward pass applies
     * them (main.c's rule for the primary). A file of another width
     * leaves the model with none; requests that steer it get a 400. */
    const ServerConfig *sc = &ctx->server_config;
    if (sc->steer_n > 0 && !mc->is_nemotron_h && !mc->has_linear_attn && !mc->has_mla &&
        !m->lm.weights.q35_is_q2_0_model &&
        steer_set_load(&m->steer, sc->steer_paths, sc->steer_scales, sc->steer_n, cfg->n_layers,
                       cfg->dim, sc->steer_l0, sc->steer_l1) != TN_OK)
        DLOG_WARN("[models] {}: the --control-vector files do not fit it (dim {}, {} layers); "
                  "requests to it cannot steer", path, cfg->dim, cfg->n_layers);
    /* Step 4: one batch core of --parallel slots on a pool of its own and a
     * device thread. */
    int slots = ctx->server_config.parallel;
    /* Its draft model, whose token ids must be this model's (draft_model_load
     * checks the vocabulary), at this model's context: a slot drafts whole
     * requests, as the primary's --draft-model does. */
    if (draft) {
        if (draft_model_load(&m->draft, draft, cfg->vocab_size, m->lm.state->max_seq_len,
                             ctx->tp) != TN_OK) {
            snprintf(why, why_cap, "%s: could not load its draft model %s (a GGUF of the same "
                     "vocabulary, %d tokens)", path, draft, cfg->vocab_size);
            served_free(m);
            return NULL;
        }
        m->draft_on = 1;
        const char *base = strrchr(draft, '/');
        snprintf(m->draft_file, sizeof(m->draft_file), "%s", base ? base + 1 : draft);
    }
    int rows = ctx->server_config.parallel_batch > slots ? ctx->server_config.parallel_batch : slots;
    int threads = ctx->engine_threads > 0 ? ctx->engine_threads : ctx->tp->num_threads;
    m->tp = threadpool_create(threads);
    int ok = m->tp && prefix_cache_init(&m->cache, m->lm.state->max_seq_len) == 0;
    prompt_store_init(&m->store, 0, 0);
    long long kv = (long long)slots * m->lm.state->max_seq_len;
    if (ok) {
        BatchCoreOptions o;
        memset(&o, 0, sizeof(o));
        o.n_slots = slots; o.max_batch_rows = rows; o.groups = 1;
        o.kv_budget_tokens = kv;
        o.max_seqs = ctx->server_config.max_seqs;
        /* --admission per model: estimate where this model's KV is paged;
         * a model whose slots keep contiguous KV takes reserve only. */
        o.admission = ctx->server_config.admission >= 0 ? ctx->server_config.admission
                    : batch_core_paged(mc, &o) ? BATCH_CORE_ADMIT_ESTIMATE
                    : BATCH_CORE_ADMIT_RESERVE;
        o.admit_second = ctx->server_config.prompt_cache_admit_second;
        const char *no = batch_core_admission_refusal(mc, &o);
        if (no) {
            snprintf(why, why_cap, "%s: %s", path, no);
            served_free(m);
            return NULL;
        }
        /* Its own draft model when it has one (,draft=), else prompt-lookup
         * drafts: --draft-model is the primary's. */
        o.spec_tokens = ctx->server_config.spec_tokens;
        if (m->draft_on) {
            o.draft_cfg = &m->draft.config;
            o.draft_w = &m->draft.weights;
            o.draft_mc = &m->draft.moe_config;
        }
        m->sh.core = batch_core_create(cfg, &m->lm.weights, m->lm.state, &m->cache, &m->store, mc,
                                       &m->tok, m->tp, &o);
    }
    int seq = atomic_fetch_add(&g_seq, 1);
    snprintf(m->dev, sizeof(m->dev), "model%d", seq);
    if (m->sh.core) m->sh.device[0] = device_worker_start(m->dev);
    if (!m->sh.device[0]) {
        snprintf(why, why_cap, "%s: could not set up its engine (out of memory?)", path);
        served_free(m);
        return NULL;
    }
    /* Step 5: the engine's shared state, as start_engines sets an extra
     * engine's. */
    EngineShared *sh = &m->sh;
    /* The last path part, trailing slashes dropped ("dir/" names dir). */
    size_t plen = strlen(path);
    while (plen > 1 && path[plen - 1] == '/') plen--;
    size_t bstart = plen;
    while (bstart > 0 && path[bstart - 1] != '/') bstart--;
    int blen = (int)(plen - bstart) < MODEL_NAME_MAX ? (int)(plen - bstart) : MODEL_NAME_MAX;
    snprintf(m->reg_name, sizeof(m->reg_name), "model.%.*s.%d", blen, path + bstart, seq);
    sh->cfg = cfg; sh->w = &m->lm.weights; sh->mc = mc; sh->tok = &m->tok;
    sh->tp = m->tp; sh->slot0 = m->lm.state; sh->slot0_cache = &m->cache; sh->pstore = &m->store;
    sh->capacity = slots;
    sh->reg_name = m->reg_name;
    /* The weights' files: a GGUF, or every shard of an HF directory. */
    /* The KV at the bytes per position the core's KV takes (MLA, Qwen3.5 and
     * --kv-type rows each their own). */
    *bytes = m->lm.src_bytes + (size_t)kv * (size_t)kv_strategy_bytes_per_token(cfg, mc);
    /* The draft's files and its slots' KV: what --draft-model adds for the
     * primary. Each slot's draft KV holds at most the draft's own context
     * (batch_core.c's draft slots) at the draft's bytes per position. */
    if (m->draft_on) {
        const int dseq = m->draft.config.seq_len < m->lm.state->max_seq_len
                       ? m->draft.config.seq_len : m->lm.state->max_seq_len;
        *bytes += src_path_bytes(draft) +
                  (size_t)slots * (size_t)dseq *
                  (size_t)kv_strategy_bytes_per_token(&m->draft.config, &m->draft.moe_config);
    }
    m->bytes = *bytes;
    return m;
}

/*
 * Unload callback: no request holds the model any more (the registry's
 * grace period has passed). A model whose engine never started, or whose
 * app is gone (server shutdown: its supervisor stopped the engine), is
 * freed now. Otherwise the engine gets the app's shutdown message and the
 * model joins ctx->models_retired: the engine drains (nothing is queued)
 * and returns, TRANSIENT, so the supervisor does not restart it, and its
 * clean DOWN marks the model down (served_model_engine_down) for
 * served_models_collect to free. Nothing here waits for the engine: it
 * runs on the app's loop, and this may run on any thread (2026-11-22,
 * review: a 10 s wait here on the loop thread stalled the whole server and
 * then leaked the model). The registry counts the model's bytes until
 * served_models_collect hands them back.
 */
/* Asks m's engine to stop (it drains and returns). Lost when the engine is
 * between incarnations or its mailbox is full; harmless when repeated. */
static void engine_stop(ServedModel *m) {
    xtc_pid_t p = engine_lookup(&m->sh);
    if (!xtc_pid_is_none(p)) (void)xtc_send(p, XTC_APP_SHUTDOWN_MSG, sizeof(XTC_APP_SHUTDOWN_MSG));
}

static int served_model_unload(void *ud, void *model) {
    ApiContext *ctx = (ApiContext *)ud;
    ServedModel *m = (ServedModel *)model;
    if (atomic_load(&m->started) != 1 || !m->sh.reg || !ctx->app) {
        if (m->sh.device[0]) device_worker_set_loop(m->sh.device[0], NULL);
        served_free(m);
        return MODEL_UNLOAD_DONE;
    }
    engine_stop(m);
    pthread_mutex_lock(&ctx->models_mu);
    m->next = ctx->models_retired;
    ctx->models_retired = m;
    pthread_mutex_unlock(&ctx->models_mu);
    return MODEL_UNLOAD_DEFERRED;
}

/* NB: once down is set, served_models_collect (on the blocking pool) may
 * free m at any time, the reg_name the supervisor's spec points to
 * included. The supervisor reads nothing of the spec's strings after its
 * on_child_down hook for a child it does not restart (libxtc sup.c
 * __child_down), and a clean TRANSIENT exit is not restarted. */
void served_model_engine_down(ApiContext *ctx, void *engine_arg, int clean) {
    ServedModel *m = (ServedModel *)(void *)((char *)engine_arg - offsetof(ServedModel, sh));
    if (!clean) return;   /* a crash: the supervisor restarts it, and collect stops the restart */
    atomic_store(&m->down, 1);
    xtc_pid_t k = XTC_PID_NONE;
    uint8_t wake = 1;
    if (ctx->engine.reg && xtc_reg_get(ctx->engine.reg, SERVED_MODELS_KEEPER, &k) == XTC_OK)
        (void)xtc_send(k, &wake, 1);   /* lost when full: the next sweep collects it */
}

int served_models_collect(void *ud) {
    ApiContext *ctx = (ApiContext *)ud;
    ServedModel *done = NULL;
    pthread_mutex_lock(&ctx->models_mu);
    for (ServedModel **pp = &ctx->models_retired; *pp;) {
        ServedModel *m = *pp;
        if (atomic_load(&m->down)) {
            *pp = m->next;
            m->next = done;
            done = m;
            continue;
        }
        engine_stop(m);   /* again: a restart or a full mailbox may have lost the first */
        pp = &m->next;
    }
    pthread_mutex_unlock(&ctx->models_mu);
#ifdef __GLIBC__
    const int freed = done != NULL;
#endif
    while (done) {
        ServedModel *nx = done->next;
        size_t b = done->bytes;
        served_free(done);
        model_registry_unloaded(&ctx->models, b);
        done = nx;
    }
#ifdef __GLIBC__
    /* glibc keeps a freed model's heap in the arena of the thread that
     * allocated it, so each model loaded and evicted in turn added about
     * its size to RSS (6.1 GB after 20 swaps of a 1.3 GB model). Give it
     * back; this runs on the blocking pool, off the loop and device threads. */
    if (freed) (void)malloc_trim(0);
#endif
    return atomic_load(&ctx->running);
}

static size_t served_model_estimate(void *ud, const char *path, const char *draft) {
    (void)ud;
    return src_path_bytes(path) + (draft ? src_path_bytes(draft) : 0);
}

ModelLoaderOps served_model_ops(ApiContext *ctx) {
    ModelLoaderOps ops = { served_model_load, served_model_unload, served_model_estimate,
                           served_models_collect, ctx };
    return ops;
}

ModelView served_model_view(const ModelEntry *e) {
    const ServedModel *m = (const ServedModel *)model_registry_model(e);
    ModelView v = { &m->lm.config, &m->lm.weights, &m->lm.moe_config, (Tokenizer *)&m->tok,
                    (EngineShared *)&m->sh, model_registry_entry_name(e),
                    (LoraRegistry *)&m->loras, m->steer.n > 0 ? &m->steer : NULL };
    return v;
}

LoraRegistry *served_model_loras(ApiContext *ctx, const char *name, ModelEntry **ref) {
    *ref = ctx->models_on && name && name[0] ? model_registry_acquire(&ctx->models, name) : NULL;
    if (!*ref) return NULL;
    return &((ServedModel *)model_registry_model(*ref))->loras;
}

int served_model_start(ApiContext *ctx, const ModelEntry *e) {
    ServedModel *m = (ServedModel *)model_registry_model(e);
    int expect = 0;
    if (!atomic_compare_exchange_strong(&m->started, &expect, 1)) {
        /* Started by another request, or failed: wait for the name. */
        if (expect < 0) return -1;
        xtc_pid_t p = XTC_PID_NONE;
        while (!m->sh.reg) (void)xtc_proc_sleep(1000000LL);   /* the starter sets it first */
        return xtc_reg_whereis_wait(m->sh.reg, m->reg_name, XTC_PID_NONE, 5LL * 1000 * 1000 * 1000, &p) ==
               XTC_OK ? 0 : -1;
    }
    /* The app's loop and registry exist only now (a --serve-model model
     * loads before the server starts), and so does the primary's
     * run_exclusive, which runs best_of, mcts and echo with logprobs on
     * this model's slot 0 as well. So do the primary's queue and watchdog
     * settings: a --serve-model model copied zeros at load (no queue, so a
     * second request while one ran got 429; no step timeout). */
    EngineShared *sh = &m->sh;
    sh->max_waiting = ctx->engine.max_waiting;
    sh->max_queued_tokens = ctx->engine.max_queued_tokens;
    sh->queue_timeout_s = ctx->engine.queue_timeout_s;
    sh->step_timeout_s = ctx->engine.step_timeout_s;
    sh->on_hang = ctx->engine.on_hang;
    sh->on_lost = ctx->engine.on_lost;
    sh->run_exclusive = ctx->engine.run_exclusive;
    sh->run_exclusive_ud = ctx->engine.run_exclusive_ud;
    sh->loop = ctx->engine.loop;
    sh->sched_class = ctx->engine.sched_class;
    sh->reg = ctx->engine.reg;
    device_worker_set_loop(sh->device[0], sh->loop);
    xtc_child_spec_t spec = XTC_CHILD_SPEC_INIT;
    spec.name = spec.reg_name = m->reg_name;
    spec.fn = engine_main;
    spec.arg = &m->sh;
    spec.policy = XTC_RESTART_TRANSIENT;
    spec.mailbox_cap = 65536;
    spec.sched_class = ctx->engine.sched_class;
    if (xtc_sup_add_child(xtc_app_supervisor(ctx->app), &spec, &m->first_pid) != XTC_OK) {
        atomic_store(&m->started, -1);
        DLOG_ERROR("[models] {}: could not start its engine", m->reg_name);
        return -1;
    }
    xtc_pid_t p = XTC_PID_NONE;
    return xtc_reg_whereis_wait(m->sh.reg, m->reg_name, XTC_PID_NONE, 5LL * 1000 * 1000 * 1000, &p) == XTC_OK
           ? 0 : -1;
}

/* ── Loads by name, the endpoints, the listing and the sweep ──────────── */

/* A file name --models-dir may serve: no directory parts. */
static int bare_file(const char *f) {
    return f && f[0] && !strchr(f, '/') && !strchr(f, '\\') && strcmp(f, ".") != 0 && strcmp(f, "..") != 0;
}

/* The path of a --models-dir model: <dir>/<file> when file is given, else
 * <dir>/<name>.gguf, else the Hugging Face directory <dir>/<name>/. Either
 * must be a regular file or a directory with a config.json. 0 and path
 * set, or -1 when there is none. */
static int models_dir_path(const char *dir, const char *name, const char *file, char *path,
                           size_t cap) {
    xtc_fs_stat_t st = XTC_FS_STAT_INIT;
    char cfg[4200];
    for (int i = file ? 1 : 0; i < 2; i++) {
        if (i == 0) snprintf(path, cap, "%s/%s.gguf", dir, name);
        else snprintf(path, cap, "%s/%s", dir, file ? file : name);
        if (xtc_fs_stat(path, &st) != XTC_OK) continue;
        if (!st.is_dir) return 0;
        snprintf(cfg, sizeof(cfg), "%s/config.json", path);
        if (xtc_fs_exists(cfg)) return 0;
    }
    return -1;
}

int api_models_load_named(ApiContext *ctx, const char *name, const char *file, const char *draft,
                          char *why, size_t why_cap) {
    char dummy[8];
    if (!why) { why = dummy; why_cap = sizeof(dummy); }
    if (!ctx->models_dir) {
        snprintf(why, why_cap, "loading models at run time needs --models-dir");
        return 403;
    }
    if (!bare_file(name) || (file && !bare_file(file)) || (draft && !bare_file(draft))) {
        snprintf(why, why_cap, "a model name, file and draft are bare names in --models-dir");
        return 400;
    }
    char path[4096], dpath[4096];
    if (models_dir_path(ctx->models_dir, name, file, path, sizeof(path)) != 0) {
        snprintf(why, why_cap, "no model %s in --models-dir (%s.gguf or a Hugging Face directory %s/)",
                 file ? file : name, file ? file : name, file ? file : name);
        return 404;
    }
    if (draft && models_dir_path(ctx->models_dir, draft, draft, dpath, sizeof(dpath)) != 0) {
        snprintf(why, why_cap, "no draft model %s in --models-dir", draft);
        return 404;
    }
    int rc = model_registry_load(&ctx->models, name, path, draft ? dpath : NULL, 0, why, why_cap);
    if (rc == MODEL_REG_E_TAKEN) return 0;   /* another request loaded it first */
    return rc == MODEL_REG_OK ? 0 : rc == MODEL_REG_E_BUDGET ? 409 : rc == MODEL_REG_E_NAME ? 400 : 422;
}

static char *models_error(const char *msg) {
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "{\"error\":{\"message\":");
    jb_str(&jb, msg);
    jb_raw(&jb, ",\"type\":\"invalid_request_error\"}}");
    return jb_finish(&jb);
}

static char *models_ok(const char *name) {
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "{\"id\":");
    jb_str(&jb, name);
    jb_raw(&jb, ",\"object\":\"model\"}");
    return jb_finish(&jb);
}

char *api_models_load(ApiContext *ctx, const char *body, int *status) {
    char *name = json_field_string(body, "name");
    char *file = json_field_string(body, "path");
    char *draft = json_field_string(body, "draft");
    int replace = 0;
    (void)json_field_bool(body, "replace", &replace);
    char why[256] = "";
    char *out;
    if (!name || !name[0]) {
        *status = 400;
        out = models_error("expected {\"name\": \"...\", \"path\": \"<file in --models-dir>\"}");
    } else if (replace) {
        /* A swap: the new model under the same name; requests holding the
         * old one finish with it (model_registry.h). */
        char path[4096], dpath[4096];
        *status = !ctx->models_dir ? 403
                : !bare_file(file ? file : name) || (draft && !bare_file(draft)) ? 400 : 0;
        if (*status == 0 && models_dir_path(ctx->models_dir, name, file, path, sizeof(path)) != 0) {
            *status = 404;
            snprintf(why, sizeof(why), "no model %s in --models-dir", file ? file : name);
        } else if (*status == 0 && draft &&
                   models_dir_path(ctx->models_dir, draft, draft, dpath, sizeof(dpath)) != 0) {
            *status = 404;
            snprintf(why, sizeof(why), "no draft model %s in --models-dir", draft);
        } else if (*status == 0) {
            int rc = model_registry_load(&ctx->models, name, path, draft ? dpath : NULL,
                                         MODEL_REG_REPLACE, why, sizeof(why));
            *status = rc == MODEL_REG_OK ? 200 : rc == MODEL_REG_E_BUDGET ? 409 : 422;
        } else {
            snprintf(why, sizeof(why), "%s", *status == 403 ? "loading models at run time needs --models-dir"
                                                         : "a model file is a bare name in --models-dir");
        }
        out = *status == 200 ? models_ok(name) : models_error(why);
    } else {
        ModelEntry *had = model_registry_acquire(&ctx->models, name);
        model_registry_release(had);
        int st = had ? 409 : api_models_load_named(ctx, name, file, draft, why, sizeof(why));
        if (had) snprintf(why, sizeof(why), "a model named %s is loaded (\"replace\": true swaps it)", name);
        *status = st == 0 ? 200 : st;
        out = st == 0 ? models_ok(name) : models_error(why);
    }
    free(name);
    free(file);
    free(draft);
    return out;
}

char *api_models_unload(ApiContext *ctx, const char *body, int *status) {
    char *name = json_field_string(body, "name");
    char *out;
    if (!name) {
        *status = 400;
        out = models_error("expected {\"name\": \"...\"}");
    } else if (model_registry_unload(&ctx->models, name) != 0) {
        *status = 404;
        out = models_error("no model of that name is served (the primary model cannot be unloaded)");
    } else {
        /* Requests holding it finish first; the weights go at a later
         * reclaim (the sweep, or the next load). */
        model_registry_reclaim(&ctx->models);
        *status = 200;
        out = models_ok(name);
    }
    free(name);
    return out;
}

void served_models_list(ApiContext *ctx, JsonBuf *jb) {
    if (!ctx->models_on) return;
    ModelInfo info[32];
    int n = model_registry_list(&ctx->models, info, 32);
    for (int i = 0; i < n; i++) {
        jb_raw(jb, ",{"); jb_key(jb, "id"); jb_str(jb, info[i].name);
        jb_raw(jb, ","); jb_key(jb, "object"); jb_str(jb, "model");
        jb_raw(jb, ","); jb_key(jb, "owned_by"); jb_str(jb, "davros");
        jb_raw(jb, ","); jb_key(jb, "state"); jb_str(jb, "loaded");
        jb_raw(jb, ","); jb_key(jb, "active"); jb_int(jb, info[i].active);
        jb_raw(jb, ","); jb_key(jb, "bytes"); jb_int(jb, (long long)info[i].bytes);
        jb_raw(jb, ","); jb_key(jb, "pinned"); jb_bool(jb, info[i].pinned);
        ModelEntry *e = model_registry_acquire(&ctx->models, info[i].name);   /* NULL: unloaded since */
        if (e) {
            ModelView v = served_model_view(e);
            jb_raw(jb, ","); jb_key(jb, "context_length"); jb_int(jb, v.cfg->seq_len);
            jb_raw(jb, ","); jb_key(jb, "vocab_size"); jb_int(jb, v.cfg->vocab_size);
            const ServedModel *sm = (const ServedModel *)model_registry_model(e);
            jb_raw(jb, ","); jb_key(jb, "draft_model");
            jb_str(jb, sm->draft_on ? sm->draft_file : NULL);
        }
        jb_raw(jb, "}");
        /* Its adapters, as "<model>:<adapter>" (a bare adapter name runs
         * on the primary). */
        char lname[LORA_NAME_MAX], id[MODEL_NAME_MAX + LORA_NAME_MAX];
        for (int j = 0; e && lora_registry_name(&((ServedModel *)model_registry_model(e))->loras, j,
                                                lname, sizeof(lname), NULL, NULL) == 0; j++) {
            snprintf(id, sizeof(id), "%.127s:%.63s", info[i].name, lname);
            jb_raw(jb, ",{"); jb_key(jb, "id"); jb_str(jb, id);
            jb_raw(jb, ","); jb_key(jb, "object"); jb_str(jb, "model");
            jb_raw(jb, ","); jb_key(jb, "owned_by"); jb_str(jb, "davros");
            jb_raw(jb, ","); jb_key(jb, "parent"); jb_str(jb, info[i].name);
            jb_raw(jb, "}");
        }
        model_registry_release(e);
    }
}

void served_models_load(ApiContext *ctx, int *running, int *waiting) {
    *running = *waiting = 0;
    if (!ctx->models_on) return;
    ModelInfo info[32];
    int n = model_registry_list(&ctx->models, info, 32);
    for (int i = 0; i < n; i++) {
        ModelEntry *e = model_registry_acquire(&ctx->models, info[i].name);   /* NULL: unloaded since */
        if (!e) continue;
        const EngineShared *sh = served_model_view(e).engine;
        *running += atomic_load(&sh->in_use);
        *waiting += atomic_load(&sh->waiting);
        model_registry_release(e);
    }
}

void served_models_spec(ApiContext *ctx, long long *proposed, long long *accepted) {
    *proposed = *accepted = 0;
    if (!ctx->models_on) return;
    ModelInfo info[32];
    int n = model_registry_list(&ctx->models, info, 32);
    for (int i = 0; i < n; i++) {
        ModelEntry *e = model_registry_acquire(&ctx->models, info[i].name);
        if (!e) continue;   /* unloaded since */
        const BatchCore *core = served_model_view(e).engine->core;
        *proposed += batch_core_spec_proposed(core);
        *accepted += batch_core_spec_accepted(core);
        model_registry_release(e);
    }
}

void served_models_sweep(ApiContext *ctx) {
    if (!ctx->models_on) return;
    if (ctx->keep_alive_ns > 0) (void)model_registry_expire(&ctx->models, xtc_clock_mono(), ctx->keep_alive_ns);
    model_registry_reclaim(&ctx->models);
    (void)served_models_collect(ctx);
}

void served_models_detach(ApiContext *ctx) {
    if (!ctx->models_on) return;
    ModelInfo info[32];
    int n = model_registry_list(&ctx->models, info, 32);
    for (int i = 0; i < n; i++) {
        ModelEntry *e = model_registry_acquire(&ctx->models, info[i].name);
        if (!e) continue;
        ServedModel *m = (ServedModel *)model_registry_model(e);
        if (m->sh.device[0]) device_worker_set_loop(m->sh.device[0], NULL);
        m->sh.reg = NULL;
        model_registry_release(e);
    }
    pthread_mutex_lock(&ctx->models_mu);
    for (ServedModel *m = ctx->models_retired; m; m = m->next) {
        if (m->sh.device[0]) device_worker_set_loop(m->sh.device[0], NULL);
        m->sh.reg = NULL;
    }
    pthread_mutex_unlock(&ctx->models_mu);
}

void served_models_fini(ApiContext *ctx) {
    if (!ctx->models_on) return;
    /* The app is gone, so is every engine: the retired models' memory goes
     * now, then the registry's. */
    pthread_mutex_lock(&ctx->models_mu);
    ServedModel *m = ctx->models_retired;
    ctx->models_retired = NULL;
    pthread_mutex_unlock(&ctx->models_mu);
    while (m) {
        ServedModel *nx = m->next;
        size_t b = m->bytes;
        served_free(m);
        model_registry_unloaded(&ctx->models, b);
        m = nx;
    }
    model_registry_fini(&ctx->models);
    xtc_gate_destroy(ctx->models_gate);
    ctx->models_gate = NULL;
    pthread_mutex_destroy(&ctx->models_mu);
    ctx->models_on = 0;
}
