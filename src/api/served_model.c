/*
 * api/served_model.c — see api/served_model.h.
 */
#include "api/served_model.h"
#include "memory/mapped_file.h"
#include "api/engine_child.h"
#include "api/json_fields.h"
#include "cli/args.h"
#include "cli/device_setup.h"
#include "cli/model_load.h"
#include "core/gguf_loader.h"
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
#include <xtc_blocking.h>
#include <xtc_fs.h>
#include <xtc_inject.h>
#include <xtc_orc.h>
#include <xtc_proc.h>
#include <xtc_reg.h>
#ifdef __GLIBC__
#include <malloc.h>
#endif

/* The longest device list a load may name ("cpu,vulkan:0,vulkan:1"). */
#define SERVED_DEVICE_MAX 64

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
    char          draft_file[256];   /* the draft's file name, for /v1/models ("": none) */
    ThreadPool   *tp;
    EngineShared  sh;
    /* Its device parts (,device= / "device"): device_setup's view of this
     * model, made on an ApiContext of its own (NULL: the CPU). */
    ApiContext   *dctx;
    char          device[SERVED_DEVICE_MAX];   /* as asked, for /v1/models ("": the CPU) */
    int           route[6];     /* data mode's routes (api_parts_options) */
    char          reg_name[MODEL_NAME_MAX + 32];   /* "model.<file>.<seq>" */
    char          dev[32];                         /* its CPU device thread's name */
    atomic_int    started;      /* 0 none, 1 starting or started, -1 failed */
    xtc_pid_t     first_pid;
    size_t        bytes;        /* what the registry counts for it */
    size_t        kv_bytes;     /* of those, its host KV's (and its draft's) */
    int           trained_ctx;  /* the context its file names (its config's is what it got) */
    /* Unloaded, its engine stopping (ApiContext.models_retired): down once
     * the engine's clean DOWN has been reported (served_model_engine_down). */
    atomic_int    down;
    int           freeing;      /* claimed by a collector (under models_mu) */
    char          name[MODEL_NAME_MAX];   /* its served name (ModelLoadSpec.name) */
    /* --isolate-engine: in the server, a shell (no core, threads or KV: its
     * engine runs in the engine process) at this link index; in the engine
     * process the index its engine has in the link. 0: none. */
    int           link_k;
    char          path[4096];             /* its file or directory (/api/show, /api/tags) */
    struct ServedModel *next;
    struct ServedModel *next_done;   /* a collector's own list */
};

static atomic_int g_seq;

/* Here, not in http_server.c beside start_parallel: the simulation build
 * (make check-dst) links this file and leaves http_server.c out. */
void api_parts_options(ApiContext *ctx, int want, BatchCoreOptions *o, int route[6]) {
    o->ops = ctx->part_ops;
    o->part = ctx->parts;
    o->n_parts = ctx->n_parts;
    o->host_experts = ctx->moe_split_n > 0;
    o->kv_budget_tokens = 0;          /* the parts' KV was sized when they were created */
    /* --placement layers: a CPU + GPU split runs as a two-group
     * pipeline, each part on its device's thread (cpu0 / gpu0), the
     * CPU stage of one group beside the GPU stage of the other.
     * single: the parts one after the other on gpu0's thread.
     * data: the CPU's whole model and the GPU's, each a route with
     * --parallel slots of its own; --parallel requests in all,
     * each on the route that gains the most from it. */
    int data = ctx->placement && strcmp(ctx->placement, "data") == 0 && ctx->n_parts == 2;
    int pipeline = !data && ctx->n_parts > 1 && want > 1 &&
                   !(ctx->placement && strcmp(ctx->placement, "single") == 0);
    /* A --device list (ROADMAP 5.6): each GPU part its own thread
     * (gpu0, gpu1, ... in layer order), the CPU's cpu0, whatever
     * the mode: a single run steps the parts in turn, each on its
     * device's thread, so a GPU's context is used from one thread. */
    int gpu_k = 0;
    for (int i = 0; i < ctx->n_parts; i++) {
        int cpu = strcmp(ctx->part_ops[i]->name, "cpu") == 0;
        if (ctx->multi_device) ctx->part_device[i] = cpu ? 0 : 1 + gpu_k++;
        else ctx->part_device[i] = (pipeline || data) && cpu ? 0 : 1;
    }
    o->device = ctx->part_device;
    /* The pipeline runs ctx->pipe_groups groups (plan_pipeline_n), at
     * least 2 and at most one per part; one group without it. */
    int groups = ctx->pipe_groups < 2 ? 2 : ctx->pipe_groups;
    if (groups > ctx->n_parts) groups = ctx->n_parts;
    o->groups = pipeline ? groups : 1;
    o->pipe_min_jobs = ctx->pipe_min_jobs;
    if (data) {
        route[0] = 0; route[1] = 1; route[2] = 2;
        route[3] = 0; route[4] = want; route[5] = 2 * want;
        o->n_slots = 2 * want;
        o->routes = 2;
        o->route_part = route;
        o->route_slot = route + 3;
        o->route_t1 = ctx->probe_t1;
        o->route_tn = ctx->probe_tn;
        o->route_probe_rows = ctx->probe_rows;
        o->route_drag = ctx->probe_drag;
    }
}

/* Stops and joins every device thread m started (cpu and its parts'). */
static void devices_stop(ServedModel *m) {
    for (int d = 0; d < ENGINE_MAX_DEVICES; d++) {
        if (m->sh.device[d]) device_worker_stop_join(m->sh.device[d]);
        m->sh.device[d] = NULL;
    }
}

/* Points every device thread of m at loop (NULL: detached). */
static void devices_set_loop(ServedModel *m, xtc_loop_t *loop) {
    for (int d = 0; d < ENGINE_MAX_DEVICES; d++)
        if (m->sh.device[d]) device_worker_set_loop(m->sh.device[d], loop);
}

/* The most a ctx_size may ask for (more than any trained length). */
#define SERVED_CTX_ASK_MAX 16777216

/* spec's ctx_size as a number: 0 when not given, -1 when not a context
 * length. */
static int served_ctx_ask(const ModelLoadSpec *spec) {
    if (!spec || !spec->ctx_size) return 0;
    char *end = NULL;
    const long v = strtol(spec->ctx_size, &end, 10);
    return end != spec->ctx_size && *end == '\0' && v >= 1 && v <= SERVED_CTX_ASK_MAX ? (int)v : -1;
}

int served_model_spec_check(const ModelLoadSpec *spec, char *why, size_t why_cap) {
    int gl, list[DEVICE_MULTI_MAX], nl;
    const int on_cpu = !spec->device || strcmp(spec->device, "cpu") == 0;
    if (spec->device &&
        (strlen(spec->device) >= SERVED_DEVICE_MAX || !device_spec_ok(spec->device)))
        snprintf(why, why_cap, "device %s: not a --device value", spec->device);
    else if (spec->gpu_layers &&
             gpu_layers_parse(spec->gpu_layers, &gl, list, DEVICE_MULTI_MAX, &nl) != 0)
        snprintf(why, why_cap, "ngl %s: not a --gpu-layers value", spec->gpu_layers);
    else if (spec->placement && !placement_ok(spec->placement))
        snprintf(why, why_cap, "placement %s: not a --placement value", spec->placement);
    else if ((spec->gpu_layers || spec->placement) && on_cpu)
        snprintf(why, why_cap, "ngl and placement place the model on its device, which is the CPU");
    else if (spec->ctx_size && served_ctx_ask(spec) <= 0)
        snprintf(why, why_cap, "ctx_size %s: not a context length (1 to %d tokens)", spec->ctx_size,
                 SERVED_CTX_ASK_MAX);
    else
        return 0;
    return -1;
}

/* Whether the host has every device of a device list (vulkan:1,
 * cuda:0,...): each entry's module loads and lists the entry's index. A
 * load that names one the host lacks is refused before its file is read.
 * Returns 0, or -1 with why. */
static int device_check(const char *device, char *why, size_t why_cap) {
    char list[SERVED_DEVICE_MAX];
    snprintf(list, sizeof(list), "%s", device);
    for (char *e = list; e;) {
        char *next = strchr(e, ',');
        if (next) *next++ = '\0';
        char *colon = strchr(e, ':');
        if (colon) *colon++ = '\0';
        const int index = colon && *colon >= '0' && *colon <= '9' ? atoi(colon) : 0;
        if (strcmp(e, "openvino") == 0) {
            snprintf(why, why_cap, "device %s: openvino runs the primary model's prompts only",
                     device);
            return -1;
        }
        char err[256] = "", buf[4096] = "";
        const DvBackendOps *ops =
            strcmp(e, "cpu") == 0 ? NULL : dv_backend_load(e, err, sizeof(err));
        const int n = ops ? ops->list(buf, sizeof(buf)) : 0;
        if (strcmp(e, "cpu") != 0 && !ops) {
            snprintf(why, why_cap, "device %s: this host has no %s module (%s)", device, e, err);
            return -1;
        }
        if (ops && n <= index) {
            snprintf(why, why_cap, "device %s: this host has %d %s device%s", device,
                     n > 0 ? n : 0, e, n == 1 ? "" : "s");
            return -1;
        }
        e = next;
    }
    return 0;
}

/* Appends to buf what each GPU of a device list has free for a part
 * (device_room): "vulkan:1 (NAME) 0.85 GB free; ...". For a load that did
 * not fit: device_setup printed its reason to the log only. */
static void device_room_note(const char *device, char *buf, size_t cap) {
    char list[SERVED_DEVICE_MAX];
    size_t used = 0;
    snprintf(list, sizeof(list), "%s", device);
    buf[0] = '\0';
    for (char *e = list; e && used < cap;) {
        char *next = strchr(e, ',');
        if (next) *next++ = '\0';
        char *colon = strchr(e, ':'), err[256] = "";
        if (colon) *colon++ = '\0';
        const DvBackendOps *ops =
            strcmp(e, "cpu") == 0 ? NULL : dv_backend_load(e, err, sizeof(err));
        DvDevice *d = ops ? ops->open(colon ? atoi(colon) : -1, err, sizeof(err)) : NULL;
        if (d) {
            int n = snprintf(buf + used, cap - used, "%s%s%s%s (%s) %.2f GB free", used ? "; " : "",
                             e, colon ? ":" : "", colon ? colon : "", ops->device_name(d),
                             (double)device_room(ops, d) / 1e9);
            used += n > 0 ? (size_t)n : 0;
            ops->close(d);
        }
        e = next;
    }
}

/* The Q8_0 16-row repack of the layers the CPU runs (main.c's rule for the
 * primary): the CPU parts' ranges (data mode: the whole model), or every
 * layer when no part was made. A device part copied its bytes at upload. */
static void realize_cpu_rows(ServedModel *m) {
    const ApiContext *d = m->dctx;
    const int n = m->lm.config.n_layers;
    const int data = d && d->placement && strcmp(d->placement, "data") == 0;
    for (int k = 0; d && k < d->n_parts; k++) {
        if (d->part_ops[k] != dv_backend_cpu()) continue;
        const int l0 = data ? 0 : d->part_l0[k];
        const int l1 = data || k + 1 == d->n_parts ? n : d->part_l0[k + 1];
        (void)weights_gguf_r16_realize(m->lm.gguf_store, l0, l1);
    }
    if (!d || d->n_parts == 0) (void)weights_gguf_r16_realize(m->lm.gguf_store, 0, n);
}

/* Whether device lists a and b ("cpu,vulkan:1") name one GPU in common:
 * an entry of each with the same backend and index, where an entry with
 * no index (the backend's default device) matches any index of its
 * backend, so a load waits rather than guess. The CPU is never in common:
 * host memory is the registry's budget, not a device's. */
static int devices_share_gpu(const char *a, const char *b) {
    char la[SERVED_DEVICE_MAX];
    snprintf(la, sizeof(la), "%s", a);
    for (char *e = la; e;) {
        char *next = strchr(e, ',');
        if (next) *next++ = '\0';
        char *colon = strchr(e, ':');
        const size_t kl = colon ? (size_t)(colon - e) : strlen(e);
        const int ia = colon ? atoi(colon + 1) : -1;
        const int cpu = kl == 3 && strncmp(e, "cpu", 3) == 0;
        for (const char *f = b; *f && !cpu;) {
            const char *fn = strchr(f, ',');
            const size_t fl = fn ? (size_t)(fn - f) : strlen(f);
            const char *fc = memchr(f, ':', fl);
            const size_t fk = fc ? (size_t)(fc - f) : fl;
            const int ib = fc ? atoi(fc + 1) : -1;
            if (fk == kl && strncmp(f, e, kl) == 0 && (ia < 0 || ib < 0 || ia == ib)) return 1;
            f = fn ? fn + 1 : f + fl;
        }
        e = next;
    }
    return 0;
}

/* The first retired model (unloaded, its memory not yet given back) with
 * parts on a GPU of device list dev, or with dev NULL any retired model
 * (each holds its host heap until it is collected), or NULL. Under
 * models_mu. */
static const ServedModel *retired_on(const ApiContext *ctx, const char *dev) {
    for (const ServedModel *m = ctx->models_retired; m; m = m->next)
        if (!dev || (m->dctx && devices_share_gpu(m->device, dev))) return m;
    return NULL;
}

/* How long a device load waits for an unloaded model's device memory: the
 * drain a server stop gives an engine (http_server.c SHUTDOWN_DRAIN_NS),
 * since that is what the unloaded model's engine does before its parts
 * are freed. A guard only: the wait ends on the event. */
#define SERVED_RETIRE_WAIT_NS (30LL * 1000 * 1000 * 1000)

/* Before a load sizes its parts against what device list dev has free:
 * waits until no retired model holds parts on one of its GPUs (dev NULL:
 * until no retired model holds memory at all, for a CPU load, whose
 * repacks size themselves from free RAM), collecting the downed ones
 * itself (served_models_collect) and parking on models_note between
 * looks. On the blocking pool only, never on a proc (a load runs there:
 * http_server.c pool_models, pool_load_named); a proc caller is refused
 * rather than park its loop. Returns 0, or -1 with why naming the model
 * and the device it waited for (*retry_s: the seconds a retry should
 * wait). */
static int served_wait_devices(ApiContext *ctx, const char *dev, char *why, size_t why_cap,
                               int *retry_s) {
    const int64_t end = xtc_clock_mono() + SERVED_RETIRE_WAIT_NS;
    char waited[MODEL_NAME_MAX + 32] = "";
    for (;;) {
        char held[MODEL_NAME_MAX + 32] = "", on[SERVED_DEVICE_MAX] = "";
        pthread_mutex_lock(&ctx->models_mu);
        const ServedModel *r = retired_on(ctx, dev);
        if (r) {
            snprintf(held, sizeof(held), "%s", r->name[0] ? r->name : r->reg_name);
            snprintf(on, sizeof(on), "%s", dev ? r->device : "the host");
        }
        pthread_mutex_unlock(&ctx->models_mu);
        if (!held[0]) {
            if (waited[0])
                DLOG_INFO("[models] a load waited {} ms for unloaded model {}'s memory",
                          (long long)((xtc_clock_mono() - (end - SERVED_RETIRE_WAIT_NS)) / 1000000),
                          waited);
            return 0;
        }
        memcpy(waited, held, sizeof(waited));
        const int64_t left = end - xtc_clock_mono();
        if (left <= 0 || !xtc_pid_is_none(xtc_self())) {
            snprintf(why, why_cap, "waiting for unloaded model %s's %s memory on %s: it is not "
                     "back yet; retry the load", held, dev ? "GPU" : "host", on);
            *retry_s = SERVED_RETRY_AFTER_S;
            return -1;
        }
        if (served_models_collect(ctx) == 0) {   /* the server is stopping */
            snprintf(why, why_cap, "waiting for unloaded model %s's %s memory on %s: the "
                     "server is stopping", held, dev ? "GPU" : "host", on);
            *retry_s = SERVED_RETRY_AFTER_S;
            return -1;
        }
        /* One signal wakes one waiter, so a second load waiting on another
         * GPU looks again within a second; each look also collects. */
        (void)xtc_notify_wait(ctx->models_note, left < 1000000000LL ? left : 1000000000LL);
    }
}
/*
 * ,device= ("device"): the model's parts, placed as main() places the
 * primary's (device_setup, on an ApiContext of the model's own, m->dctx),
 * for rows rows a step (given, so a MoE split keeps them). A placement
 * that leaves every layer on the CPU (ngl 0, or auto's pick) frees the
 * context: the model is a CPU one. Its parts' lack of LoRA or steering
 * (device_setup's extras check) refuses that for the model. Returns 0, -1 with
 * why, or the seconds a retry should wait (> 0) when an unloaded model's
 * memory on the device was not back in time (served_wait_devices).
 */
static int served_place(ServedModel *m, const char *path, const ModelLoadSpec *spec, int slots,
                        int rows, char *why, size_t why_cap) {
    ApiContext *ctx = m->ctx;
    /* The parts, sized against what the device has free now: the primary
     * and the models placed before this one took theirs, and a model the
     * registry evicted for this load has given its back (make_room waits
     * for its deferred unload). A model unloaded before this load may
     * still hold parts on the device: wait for them first, before any
     * sizing or auto's probe (served_wait_devices). */
    int retry_s = 0;
    if (served_wait_devices(ctx, spec->device, why, why_cap, &retry_s) != 0) return retry_s;
    ApiContext *d = (ApiContext *)calloc(1, sizeof(*d));
    if (!d) { snprintf(why, why_cap, "out of memory"); return -1; }
    m->dctx = d;
    d->server_config = ctx->server_config;   /* the server's strings: never freed through d */
    d->server_config.isolate_engine = 0;
    d->run_state = m->lm.state;
    int list[DEVICE_MULTI_MAX], nl = 0;
    DeviceSetupOptions o;
    memset(&o, 0, sizeof(o));
    o.device = spec->device;
    o.gpu_layers = GPU_LAYERS_UNSET;
    if (spec->gpu_layers)
        (void)gpu_layers_parse(spec->gpu_layers, &o.gpu_layers, list, DEVICE_MULTI_MAX, &nl);
    o.layer_list = list; o.layer_list_n = nl; o.layer_list_str = spec->gpu_layers;
    o.model_path = path; o.slots = slots; o.rows = rows; o.rows_given = 1;
    o.placement = spec->placement;
    o.model_id = m->lm.src ? src_model_id(m->lm.src) : 0;
    o.threads = m->tp->num_threads;
    o.tp = 1; o.cpu_moe = CPU_MOE_UNSET;
    o.sliding_kv = ctx->server_config.sliding_kv;
    o.gguf_hdr = m->lm.src_kind == SRC_KIND_GGUF ? &m->lm.gguf_hdr : NULL;
    if (device_setup(d, &m->lm.config, &m->lm.weights, &m->lm.moe_config, m->tp,
                     m->lm.state->max_seq_len, &o) != 0) {
        char room[256];
        device_room_note(spec->device, room, sizeof(room));
        snprintf(why, why_cap, "%s (%.2f GB): could not place it on device %s, which has: %s (it "
                 "does not fit what is free, or the device cannot run it: the server's log says "
                 "which)", path, (double)m->lm.src_bytes / 1e9, spec->device, room);
        return -1;
    }
    realize_cpu_rows(m);
    snprintf(m->device, sizeof(m->device), "%s", spec->device);
    if (d->n_parts == 0) {
        DLOG_INFO("[models] {}: device {} placed no layer on the device; it runs on the CPU",
                  path, spec->device);
        device_teardown(d);
        free(d);
        m->dctx = NULL;
        snprintf(m->device, sizeof(m->device), "cpu");
        return 0;
    }
    /* Its parts apply adapters and steering as the primary's do, or the
     * model refuses them with the parts' reason (device_setup's check). */
    if (!(d->extras & DV_STEP_LORA)) lora_registry_refuse(&m->loras, d->extras_why[0]);
    if (!(d->extras & DV_STEP_STEER) && m->steer.n > 0) {
        DLOG_WARN("[models] {}: requests to it cannot steer: {}", path, d->extras_why[1]);
        steer_set_free(&m->steer);
    }
    return 0;
}

/* The host bytes m's parts hold: a CPU part's, and an integrated GPU's
 * (its memory is the host's RAM). */
static size_t parts_host_bytes(const ApiContext *d) {
    size_t b = 0;
    for (int k = 0; k < d->n_parts; k++)
        if (d->part_ops[k] == dv_backend_cpu() ||
            dv_device_host_memory(d->part_ops[k], d->part_dev[k]))
            b += d->part_ops[k]->part_memory(d->parts[k]);
    return b;
}

/* m's device threads, as start_devices makes the primary's: "model<N>"
 * (the CPU's: exclusive jobs and a CPU core) and, for a core on device
 * parts, "model<N>.gpu<k>" for each engine device its parts name
 * (api_parts_options), so its GPU steps queue behind no other model's.
 * Returns 0, or -1 with every thread it started stopped. */
static int served_devices_start(ServedModel *m) {
    m->sh.device[0] = device_worker_start(m->dev);
    int top = 0;
    for (int i = 0; m->dctx && batch_core_gpu(m->sh.core) && i < m->dctx->n_parts; i++)
        if (m->dctx->part_device[i] > top) top = m->dctx->part_device[i];
    for (int d = 1; m->sh.device[0] && d <= top && d < ENGINE_MAX_DEVICES; d++) {
        char name[48];
        snprintf(name, sizeof(name), "%s.gpu%d", m->dev, d - 1);
        if (!(m->sh.device[d] = device_worker_start(name))) {
            devices_stop(m);
            return -1;
        }
    }
    return m->sh.device[0] ? 0 : -1;
}

/* Stops m's device threads, then frees its core and its parts (which give
 * their device memory back). The engine must have stopped. Idempotent:
 * served_free calls it again. */
static void served_free_parts(ServedModel *m) {
    devices_stop(m);
    batch_core_destroy(m->sh.core);
    m->sh.core = NULL;
    if (m->dctx) {
        device_teardown(m->dctx);
        free(m->dctx);
        m->dctx = NULL;
    }
}

/* Frees what served_model_load built, in reverse order, all but m itself.
 * The engine must have stopped (or never started). The parts go after the
 * core that steps them, and give their device memory back with their
 * devices. */
static void served_release(ServedModel *m) {
    atomic_fetch_sub(&m->ctx->models_kv_bytes, (long long)m->kv_bytes);
    m->kv_bytes = 0;
    served_free_parts(m);
    engine_shared_fini(&m->sh);
    threadpool_destroy(m->tp);
    prefix_cache_free(&m->cache);
    prompt_store_free(&m->store);
    lora_registry_fini(&m->loras);   /* no request holds the model, so none holds an adapter */
    steer_set_free(&m->steer);
    if (m->draft_on) draft_model_free(&m->draft);
    if (m->tok_ok) tokenizer_free(&m->tok);
    loaded_model_free(&m->lm);
}

/* served_release, then m. */
static void served_free(ServedModel *m) {
    served_release(m);
    free(m);
}

/* What served_ctx sizes a load against, and what it found. */
typedef struct {
    ApiContext          *ctx;
    const ModelLoadSpec *spec;
    const char          *path;
    int                  on_device;  /* its KV is in device parts, sized by device_setup */
    int                  slots;
    long long            pool;       /* out: the positions its slots hold together */
    int                  no_room;    /* out: refused for the memory budget (why says so) */
    int                  trained;    /* out: the context its file names */
    char                *why;
    size_t               why_cap;
} ServedSize;

/* The KV the server has reserved in host RAM, which the free count still
 * holds until it is touched (the pools zero lazily): the primary's pool,
 * or before its engines start the pool it will take (start_parallel: the
 * KV budget's positions, one to --parallel contexts), and the served
 * models' (ApiContext.models_kv_bytes, until each is freed). */
static tn_i64 served_reserved(ApiContext *ctx) {
    tn_i64 b = 0;
    const long long per = kv_strategy_bytes_per_token(ctx->cfg, ctx->moe_cfg);
    /* shortcut: a primary on device parts counts none (its CPU parts' KV
     * is host RAM); count parts_host_bytes of the primary if that bites. */
    if (ctx->cfg && ctx->run_state && !ctx->n_parts && per > 0) {
        const long long seq = ctx->run_state->max_seq_len;
        long long pos = ctx->parallel_kv_budget > 0
                      ? ctx->parallel_kv_budget * (ctx->xeng ? ctx->n_engines : 1)
                      : kv_strategy_budget_tokens(ctx->cfg, ctx->moe_cfg, tn_get_free_ram());
        const long long all = (long long)(ctx->server_config.parallel > 1
                                          ? ctx->server_config.parallel : 1) * seq;
        if (ctx->parallel_kv_budget <= 0) pos = pos < seq ? seq : pos > all ? all : pos;
        b += (tn_i64)(pos * per);
    }
    return b + (tn_i64)atomic_load(&ctx->models_kv_bytes);
}

/* The longest context a cut leaves: at least this (the KV sizer's floor),
 * or the trained length when that is shorter; less is refused. */
#define SERVED_CTX_MIN 512

/*
 * A served model's context (LoadCtxFn), by the primary's rule: the asked
 * ctx_size, else --ctx-size, else the sizer's tier, capped at the trained
 * length and at --kv-ram-fraction of the free RAM the other models' KV
 * leaves (kv_strategy_size). Its slots share that budget's positions (at
 * least one context, at most one per slot), as the primary's do
 * (start_parallel). Its KV in host RAM must then fit, with its files, the
 * registry's budget less the pinned models (model_registry_room): a load
 * that does not is cut to what does, with a warning, and refused below
 * SERVED_CTX_MIN (a 409 naming the numbers), never cut silently. On a
 * device the parts' placement then sizes the context to the device
 * (device_setup).
 */
static int served_ctx(const LoadedModel *lm, void *ud) {
    ServedSize *z = (ServedSize *)ud;
    const Config *cfg = &lm->config;
    const MoEConfig *mc = &lm->moe_config;
    const int trained = cfg->seq_len, ask = served_ctx_ask(z->spec);
    const tn_i64 held = served_reserved(z->ctx);
    KVRoom rm = kv_strategy_room(tn_get_free_ram());
    const long long left = (long long)rm.commit;
    rm.slots = z->slots;
    rm.avail = rm.avail > held ? rm.avail - held : 0;
    /* The commit left is already without every KV that is made. The
     * primary's pool, made after the --serve-model models load, takes what
     * they leave it: one context at the least. */
    if (rm.commit >= 0 && z->ctx->cfg && z->ctx->run_state && !z->ctx->startup_sized) {
        rm.commit -= (tn_i64)z->ctx->run_state->max_seq_len *
                     kv_strategy_bytes_per_token(z->ctx->cfg, z->ctx->moe_cfg);
        if (rm.commit < 0) rm.commit = 0;
    }
    tn_i64 tokens = 0;
    int ctx = kv_strategy_size(cfg, mc, rm, ask, &tokens).max_seq_len;
    /* Mamba and Nemotron-H slots each keep a whole context (batch_core_paged). */
    const int each = mc->is_ssm || mc->is_nemotron_h;
    const long long all = (long long)z->slots * ctx;
    long long pool = each || tokens > all ? all : tokens < ctx ? ctx : tokens;
    const long long per = kv_strategy_bytes_per_token(cfg, mc);
    /* The state's context and a pool of one, which the commit left must
     * hold (Windows): the allocations would fail after this. */
    if (!z->on_device && left >= 0 && 2 * per * ctx > left) {
        snprintf(z->why, z->why_cap,
                 "%s: not enough memory for a context of %d tokens: the process may commit "
                 "%lld MiB more, and that context's KV takes %lld MiB",
                 z->path, ctx, left >> 20, 2 * per * ctx >> 20);
        z->no_room = 1;
        return 0;
    }
    /* Step 1: the budget's room, when the KV is in host RAM. */
    size_t room = 0;
    const char *cut = NULL;
    if (!z->on_device && per > 0 &&
        model_registry_room(&z->ctx->models, z->spec ? z->spec->name : NULL, &room) == 0) {
        /* shortcut: a draft's KV is left out here (its file is in); the
         * registry refuses the load after if the draft's KV breaks the
         * budget. */
        const char *draft = z->spec ? z->spec->draft : NULL;
        const long long files =
            (long long)lm->src_bytes + (draft ? (long long)src_path_bytes(draft) : 0);
        const long long fit = ((long long)room > files ? ((long long)room - files) / per : 0) /
                              (each ? z->slots : 1);
        const int floor = trained < SERVED_CTX_MIN ? trained : SERVED_CTX_MIN;
        if (fit < floor) {
            snprintf(z->why, z->why_cap,
                     "%s: not enough room in the model memory budget (%zu MiB) for a context of "
                     "%d tokens: %lld MiB is left beside the pinned models, and its files take "
                     "%lld MiB and that context's KV %lld MiB",
                     z->path, z->ctx->models.budget_bytes >> 20, floor, (long long)(room >> 20),
                     files >> 20, (long long)floor * per * (each ? z->slots : 1) >> 20);
            z->no_room = 1;
            return 0;
        }
        if (pool > fit * (each ? z->slots : 1)) {
            pool = fit * (each ? z->slots : 1);
            if (ctx > fit) ctx = (int)fit;
            cut = "the model memory budget (--models-memory-mb)";
        }
    }
    /* Step 2: say what it got, and why when that is less than asked. */
    const int given = kv_strategy_ctx_size();
    const int want = ask > 0 ? ask : given > 0 ? given : trained;
    if (ctx < (want < trained ? want : trained))
        DLOG_WARN("[models] {}: context {} of the {} tokens {}: {} limits it", z->path, ctx,
                  want < trained ? want : trained,
                  ask > 0 ? "asked (ctx_size)" : given > 0 ? "asked (--ctx-size)"
                                                           : "it was trained for",
                  cut ? cut : "the free RAM (--kv-ram-fraction)");
    DLOG_INFO("[models] {}: context {} tokens per request (trained {}), KV for {} positions "
              "({} MiB)", z->path, ctx, trained, pool, pool * per >> 20);
    z->pool = pool;
    z->trained = trained;
    return ctx;
}

/*
 * Loader callback: maps path, reads its tokenizer and builds the batch core
 * and the device thread. The engine proc starts later, from a request proc
 * (served_model_start), since this runs on the blocking pool. *bytes is the
 * weights' file bytes plus the KV the core may hold. NULL with why on failure.
 */
static void *served_shell_load(ApiContext *ctx, const char *path, const ModelLoadSpec *spec,
                               size_t *bytes, char *why, size_t why_cap);

static void *served_model_load(void *ud, const char *path, const ModelLoadSpec *spec,
                               size_t *bytes, char *why, size_t why_cap) {
    ApiContext *ctx = (ApiContext *)ud;
    if (ctx->server_config.isolate_engine && !engine_child_is())
        return served_shell_load(ctx, path, spec, bytes, why, why_cap);
    const char *draft = spec ? spec->draft : NULL;
    const char *device = spec && spec->device && strcmp(spec->device, "cpu") != 0 ? spec->device
                                                                                  : NULL;
    if (device && device_check(device, why, why_cap) != 0) return NULL;
    ServedModel *m = (ServedModel *)calloc(1, sizeof(*m));
    if (!m) { snprintf(why, why_cap, "out of memory"); return NULL; }
    m->ctx = ctx;
    if (spec && spec->name) snprintf(m->name, sizeof(m->name), "%s", spec->name);
    snprintf(m->path, sizeof(m->path), "%s", path);
    /* Step 1: the weights, at the context the slots will use (the header
     * is read first, so its trained length bounds the hint). On a device
     * the Q8_0 16-row repack waits for the placement, which decides the
     * layers the CPU runs (main.c's rule for the primary). The repacks
     * size themselves from free RAM, so a model unloaded just before must
     * have given its heap back first, or this copy keeps GGUF rows where a
     * load a moment later repacks (5-164). */
    int retry_s = 0;
    if (served_wait_devices(ctx, NULL, why, why_cap, &retry_s) != 0) {
        *bytes = MODEL_LOAD_RETRY;
        free(m);
        return NULL;
    }
    weights_gguf_set_r16_defer(device != NULL);
    ServedSize z = { ctx, spec, path, device != NULL, ctx->server_config.parallel, 0, 0, 0, why,
                     why_cap };
    TernaryError lerr = load_gguf_model_ctx(&m->lm, path, served_ctx, &z, ctx->tp);
    weights_gguf_set_r16_defer(0);
    if (lerr != TN_OK) {
        if (z.no_room) *bytes = MODEL_LOAD_NO_ROOM;
        else
            snprintf(why, why_cap, "could not load %s as a model (a GGUF or a Hugging Face "
                     "directory)", path);
        free(m);
        return NULL;
    }
    m->trained_ctx = z.trained;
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
    const int placed = m->tp && device ? served_place(m, path, spec, slots, rows, why, why_cap) : 0;
    if (placed != 0) {
        if (placed > 0) *bytes = MODEL_LOAD_RETRY;
        served_free(m);
        return NULL;
    }
    int ok = m->tp && prefix_cache_init(&m->cache, m->lm.state->max_seq_len) == 0;
    prompt_store_init(&m->store, 0, 0);
    /* The pool served_ctx sized, within the context the state holds. */
    const long long one = m->lm.state->max_seq_len, kv_all = (long long)slots * one;
    long long kv = z.pool > kv_all || mc->is_ssm || mc->is_nemotron_h ? kv_all
                 : z.pool < one ? one : z.pool;
    if (ok) {
        BatchCoreOptions o;
        memset(&o, 0, sizeof(o));
        o.n_slots = slots; o.max_batch_rows = rows; o.groups = 1;
        o.kv_budget_tokens = kv;
        if (m->dctx) api_parts_options(m->dctx, slots, &o, m->route);
        o.max_seqs = ctx->server_config.max_seqs;
        o.prefill_budget = ctx->server_config.prefill_budget;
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
        /* The core drops a draft beside a CPU part (batch_core_drafts):
         * the draft and the part would share the model's pool. */
        if (m->sh.core && m->draft_on && !batch_core_drafts(m->sh.core)) {
            snprintf(why, why_cap, "%s: its draft model runs on the model's thread pool, which "
                     "its CPU part on device %s holds; drop draft= or place every layer on "
                     "the GPU", path, spec->device);
            served_free(m);
            return NULL;
        }
    }
    int seq = atomic_fetch_add(&g_seq, 1);
    snprintf(m->dev, sizeof(m->dev), "model%d", seq);
    /* --isolate-engine's engine process: the link index the server gave
     * the model (served_model_child_load), or at startup the next one, as
     * the server counts them (served_shell_load). */
    if (engine_child_is()) {
        pthread_mutex_lock(&ctx->models_mu);
        m->link_k = ctx->models_load_k ? ctx->models_load_k
                                       : EP_FIRST_SERVED + ctx->models_next_k++;
        pthread_mutex_unlock(&ctx->models_mu);
    }
    if (m->sh.core && served_devices_start(m) != 0) {
        snprintf(why, why_cap, "%s: could not start its device threads", path);
        served_free(m);
        return NULL;
    }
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
     * --kv-type rows each their own). On a device the KV is in the parts:
     * the host holds the CPU parts' and an integrated GPU's (its memory is
     * host RAM), and the slots' own KV is never touched (batch_core.c). */
    m->kv_bytes = m->dctx ? parts_host_bytes(m->dctx)
                          : (size_t)kv * (size_t)kv_strategy_bytes_per_token(cfg, mc);
    *bytes = m->lm.src_bytes + m->kv_bytes;
    /* The draft's files and its slots' KV: what --draft-model adds for the
     * primary. Each slot's draft KV holds at most the draft's own context
     * (batch_core.c's draft slots) at the draft's bytes per position. */
    if (m->draft_on) {
        const int dseq = m->draft.config.seq_len < m->lm.state->max_seq_len
                       ? m->draft.config.seq_len : m->lm.state->max_seq_len;
        const size_t dkv = (size_t)slots * (size_t)dseq *
                           (size_t)kv_strategy_bytes_per_token(&m->draft.config,
                                                               &m->draft.moe_config);
        m->kv_bytes += dkv;
        *bytes += src_path_bytes(draft) + dkv;
    }
    m->bytes = *bytes;
    atomic_fetch_add(&ctx->models_kv_bytes, (long long)m->kv_bytes);
    /* This model's context and placement are sized. A --serve-model model
     * loads before the primary's pools and the next such model are: its
     * files wait for api_engine_setup's read-in. */
    if (ctx->startup_sized) mapped_file_read_in();
    return m;
}

/* ── --isolate-engine: the server's shell of a served model ──────────────
 * The engine process loads the model whole (served_model_load, below as in
 * process) and runs its engine; the server keeps a shell of it: its
 * weights mapped for its Config and template, its tokenizer, its adapters'
 * names and its steering, and the EngineShared request procs admit to,
 * which the engine link serves at the model's link index. */

/* A free link index for a run-time load (-1: none), taken under models_mu. */
static int link_k_take(ApiContext *ctx) {
    pthread_mutex_lock(&ctx->models_mu);
    int k = -1;
    for (int i = 0; i < EP_MAX_ENGINES - EP_FIRST_SERVED && k < 0; i++)
        if (!(ctx->models_link_used & (1u << i))) {
            ctx->models_link_used |= 1u << i;
            k = EP_FIRST_SERVED + i;
        }
    pthread_mutex_unlock(&ctx->models_mu);
    return k;
}

static void link_k_give(ApiContext *ctx, int k) {
    if (k < EP_FIRST_SERVED) return;
    pthread_mutex_lock(&ctx->models_mu);
    ctx->models_link_used &= ~(1u << (k - EP_FIRST_SERVED));
    pthread_mutex_unlock(&ctx->models_mu);
}

/* The engine process's load (EP_STATE_MODEL_LOAD): name, the link index,
 * path, then the spec's strings ("" for NULL). */
static size_t spec_put(char *b, size_t off, size_t cap, const char *v) {
    size_t l = strlen(v ? v : "") + 1;
    if (off + l > cap) return cap + 1;
    memcpy(b + off, v ? v : "", l);
    return off + l;
}

static size_t model_load_body(char *b, size_t cap, const char *name, int k, const char *path,
                              const ModelLoadSpec *spec) {
    char kb[16];
    snprintf(kb, sizeof(kb), "%d", k);
    const char *f[8] = { name, kb, path, spec ? spec->draft : NULL, spec ? spec->device : NULL,
                         spec ? spec->gpu_layers : NULL, spec ? spec->placement : NULL,
                         spec ? spec->ctx_size : NULL };
    size_t n = 0;
    for (int i = 0; i < 8 && n <= cap; i++) n = spec_put(b, n, cap, f[i]);
    return n;
}

static void *served_shell_load(ApiContext *ctx, const char *path, const ModelLoadSpec *spec,
                               size_t *bytes, char *why, size_t why_cap) {
    const char *name = spec && spec->name ? spec->name : path;
    /* A --serve-model model loads in both processes from the same
     * arguments, before the engine process exists: it takes the next
     * startup index there too. A run-time load asks the engine process. */
    const int startup = !ctx->app;
    int k;
    if (startup) {
        pthread_mutex_lock(&ctx->models_mu);
        k = EP_FIRST_SERVED + ctx->models_next_k++;
        if (k < EP_MAX_ENGINES) ctx->models_link_used |= 1u << (k - EP_FIRST_SERVED);
        pthread_mutex_unlock(&ctx->models_mu);
    } else {
        k = link_k_take(ctx);
    }
    if (k < 0 || k >= EP_MAX_ENGINES) {
        snprintf(why, why_cap, "the engine process serves at most %d models beside the primary",
                 EP_MAX_ENGINES - EP_FIRST_SERVED);
        return NULL;
    }
    long long child_bytes = 0;
    int child_ctx = 0, trained = 0;
    if (!startup) {
        /* DAVROS_TEST_LOAD_ASK_MS=N: the server asks N ms later, as when a
         * load first waits for room (tests/e2e_models.sh: a SIGTERM before
         * the ask). */
        const char *late = getenv("DAVROS_TEST_LOAD_ASK_MS");
        if (late && atoi(late) > 0) {
            struct timespec ts = { atoi(late) / 1000, (long)(atoi(late) % 1000) * 1000000L };
            nanosleep(&ts, NULL);
        }
        char body[16384];
        size_t n = model_load_body(body, sizeof(body), name, k, path, spec);
        if (n > sizeof(body)) {
            snprintf(why, why_cap, "the model's path is too long");
            link_k_give(ctx, k);
            return NULL;
        }
        char *a = api_engine_state_call(ctx, EP_STATE_MODEL_LOAD, body, n,
                                        600LL * 1000 * 1000 * 1000);
        if (!a || a[0] != '+' ||
            sscanf(a + 1, "%lld %d %d", &child_bytes, &child_ctx, &trained) != 3) {
            /* The engine process's reason; a retry status it gave rides
             * in the text ("retry"). No answer at all means the engine
             * process ended (or none ran) before it answered: the next one
             * may load it, so that is a retry too. */
            snprintf(why, why_cap, "%s",
                     a && a[0] && a[0] != '+' ? a
                     : a ? "the engine process did not load it"
                         : "the engine process restarted before it answered the load; retry");
            if (!a || strstr(a, "retry")) *bytes = MODEL_LOAD_RETRY;
            free(a);
            link_k_give(ctx, k);
            return NULL;
        }
        free(a);
    }
    ServedModel *m = (ServedModel *)calloc(1, sizeof(*m));
    if (!m) { snprintf(why, why_cap, "out of memory"); link_k_give(ctx, k); return NULL; }
    m->ctx = ctx;
    m->link_k = k;
    snprintf(m->name, sizeof(m->name), "%s", name);
    snprintf(m->path, sizeof(m->path), "%s", path);
    if (spec && spec->device) snprintf(m->device, sizeof(m->device), "%s", spec->device);
    /* The context: the engine process's (a run-time load), else this
     * process sizes it by the same rule from the same arguments. */
    ServedSize z = { ctx, spec, path, spec && spec->device && strcmp(spec->device, "cpu") != 0,
                     ctx->server_config.parallel, 0, 0, 0, why, why_cap };
    char cbuf[16];
    ModelLoadSpec s2 = spec ? *spec : (ModelLoadSpec){ 0 };
    if (child_ctx > 0) { snprintf(cbuf, sizeof(cbuf), "%d", child_ctx); s2.ctx_size = cbuf; }
    z.spec = &s2;
    if (load_gguf_model_ctx(&m->lm, path, served_ctx, &z, ctx->tp) != TN_OK ||
        !(m->tok_ok = tokenizer_load_from_gguf(&m->tok, &m->lm.gguf_hdr) == TN_OK)) {
        snprintf(why, why_cap, "could not read %s in the server", path);
        served_free(m);
        return NULL;
    }
    m->trained_ctx = trained > 0 ? trained : z.trained;
    const Config *cfg = &m->lm.config;
    const MoEConfig *mc = &m->lm.moe_config;
    int q_dim, kv_dim;
    lora_registry_shape(cfg, mc, &q_dim, &kv_dim);
    if (lora_registry_init(&m->loras, cfg->dim, q_dim, kv_dim, cfg->hidden_dim,
                           cfg->n_layers) != 0) {
        snprintf(why, why_cap, "%s: could not set up its LoRA adapters", path);
        served_free(m);
        return NULL;
    }
    m->loras.max = ctx->loras.max;
    const ServerConfig *sc = &ctx->server_config;
    if (sc->steer_n > 0 && !mc->is_nemotron_h && !mc->has_linear_attn && !mc->has_mla)
        (void)steer_set_load(&m->steer, sc->steer_paths, sc->steer_scales, sc->steer_n,
                             cfg->n_layers, cfg->dim, sc->steer_l0, sc->steer_l1);
    /* The engine process holds the draft; the shell names it. */
    if (spec && spec->draft) {
        const char *base = strrchr(spec->draft, '/');
        snprintf(m->draft_file, sizeof(m->draft_file), "%s", base ? base + 1 : spec->draft);
    }
    EngineShared *sh = &m->sh;
    sh->cfg = cfg; sh->w = &m->lm.weights; sh->mc = mc; sh->tok = &m->tok;
    sh->capacity = ctx->server_config.parallel;
    sh->max_waiting = ctx->server_config.queue_size;
    sh->max_queued_tokens = ctx->server_config.max_queued_tokens;
    sh->queue_timeout_s = ctx->server_config.queue_timeout_s;
    sh->step_timeout_s = ctx->server_config.step_timeout_s;
    snprintf(m->reg_name, sizeof(m->reg_name), "model.link%d.%s", k, m->name);
    sh->reg_name = m->reg_name;
    atomic_store(&m->started, 1);   /* its engine is the link's: nothing to start here */
    /* A --serve-model model's cost, by served_model_load's rule (the
     * engine process's own load counts the same). */
    size_t cost = m->lm.src_bytes + (size_t)z.pool * (size_t)kv_strategy_bytes_per_token(cfg, mc);
    SrcModel *dsrc = NULL;
    if (child_bytes <= 0 && spec && spec->draft && src_model_open(&dsrc, spec->draft) == TN_OK) {
        GGUFHeader dh;
        Config dc;
        MoEConfig dm;
        moe_config_init_dense(&dm);
        src_model_take_header(dsrc, &dh);
        if (config_from_gguf(&dc, &dh) == TN_OK && moe_config_from_gguf(&dm, &dh) == TN_OK) {
            const int dseq = dc.seq_len < m->lm.config.seq_len ? dc.seq_len : m->lm.config.seq_len;
            cost += src_path_bytes(spec->draft) + (size_t)ctx->server_config.parallel *
                                                      (size_t)dseq *
                                                      (size_t)kv_strategy_bytes_per_token(&dc, &dm);
        }
        gguf_header_free(&dh);
        src_model_close(dsrc);
    }
    m->bytes = *bytes = child_bytes > 0 ? (size_t)child_bytes : cost;
    if (!startup) engine_link_set_engine(&ctx->elink, k, sh);
    return m;
}

/* The engine process's side of a run-time load: the model whole, its engine
 * started, at link index k (the server's shell of it has the same). A load
 * waits for room (model_registry_load's eviction is the server's: here the
 * budget is 0). On the blocking pool: the load reads gigabytes. */
typedef struct {
    ApiContext          *ctx;
    const char          *name, *path;
    const ModelLoadSpec *spec;
    int                  rc;
    char                *why;
    size_t               why_cap;
} ChildLoad;

static int child_load_pool(void *arg) {
    ChildLoad *cl = (ChildLoad *)arg;
    /* Inside models_gate, as every load is: the teardown drains it before
     * it frees the registry. */
    if (xtc_gate_enter(cl->ctx->models_gate) != XTC_OK) {
        snprintf(cl->why, cl->why_cap, "the engine process is stopping");
        return 0;
    }
    /* DAVROS_TEST_LOAD_MS=N: the load takes N ms more, as a large model's
     * would (tests/e2e_models.sh: the server's SIGTERM during it). */
    const char *slow = getenv("DAVROS_TEST_LOAD_MS");
    if (slow && atoi(slow) > 0) {
        struct timespec ts = { atoi(slow) / 1000, (long)(atoi(slow) % 1000) * 1000000L };
        nanosleep(&ts, NULL);
    }
    cl->rc = model_registry_load(&cl->ctx->models, cl->name, cl->path, cl->spec, 0, cl->why,
                                 cl->why_cap);
    (void)xtc_gate_leave(cl->ctx->models_gate);
    return 0;
}

static int child_unload_in_gate(ApiContext *ctx, const char *name, int k);

/* The engine process keys a run-time load by its name and link index
 * ("name@k"): a swap is a second entry beside the first, which the server
 * unloads once no request of its own holds the old one. */
void served_model_child_key(const char *name, int k, char *key, size_t cap) {
    snprintf(key, cap, "%s@%d", name, k);
}

int served_model_child_load(ApiContext *ctx, const char *name, int k, const char *path,
                            const ModelLoadSpec *spec, long long *bytes, int *got_ctx,
                            int *trained, char *why, size_t why_cap) {
    char key[MODEL_NAME_MAX];
    served_model_child_key(name, k, key, sizeof(key));
    ChildLoad cl = { ctx, key, path, spec, MODEL_REG_E_NAME, why, why_cap };
    pthread_mutex_lock(&ctx->models_mu);
    ctx->models_load_k = k;   /* served_model_load reads it for the new model */
    pthread_mutex_unlock(&ctx->models_mu);
    int r = 0;
    int ran = xtc_blocking_run(child_load_pool, &cl, &r) == XTC_OK;
    pthread_mutex_lock(&ctx->models_mu);
    ctx->models_load_k = 0;
    pthread_mutex_unlock(&ctx->models_mu);
    if (!ran) {
        snprintf(why, why_cap, "the engine process is busy; retry");
        return -1;
    }
    if (cl.rc != MODEL_REG_OK) {
        if (cl.rc == MODEL_REG_E_RETRY && !strstr(why, "retry"))
            snprintf(why + strlen(why), why_cap - strlen(why), " (retry)");
        return -1;
    }
    ModelEntry *e = model_registry_acquire(&ctx->models, key);
    if (!e) { snprintf(why, why_cap, "unloaded while it loaded"); return -1; }
    ServedModel *m = (ServedModel *)model_registry_model(e);
    *bytes = (long long)m->bytes;
    *got_ctx = m->lm.state ? m->lm.state->max_seq_len : m->lm.config.seq_len;
    *trained = m->trained_ctx;
    int rc = served_model_start(ctx, e);
    model_registry_release(e);
    if (rc != 0) { snprintf(why, why_cap, "its engine could not start"); return -1; }
    return engine_child_set_engine(k, &m->sh);
}

int served_model_child_unload(ApiContext *ctx, const char *name, int k) {
    if (xtc_gate_enter(ctx->models_gate) != XTC_OK) return -1;   /* the teardown frees them */
    int rc = child_unload_in_gate(ctx, name, k);
    (void)xtc_gate_leave(ctx->models_gate);
    return rc;
}

static int child_unload_in_gate(ApiContext *ctx, const char *name, int k) {
    /* A run-time load's key, else a --serve-model model's own name. */
    char key[MODEL_NAME_MAX];
    served_model_child_key(name, k, key, sizeof(key));
    ModelEntry *e = model_registry_acquire(&ctx->models, key);
    if (!e) {
        e = model_registry_acquire(&ctx->models, name);
        snprintf(key, sizeof(key), "%s", name);
    }
    if (!e) return -1;
    const int same = served_model_link_k(e) == k;
    model_registry_release(e);
    if (!same) return -1;
    (void)engine_child_set_engine(k, NULL);
    if (model_registry_unload(&ctx->models, key) != 0) return -1;
    model_registry_reclaim(&ctx->models);
    return 0;
}

/* The server's shells of the --serve-model models join the link before it
 * runs (elink_prepare); their engines have the same indices there. */
int served_models_link(ApiContext *ctx, EngineLink *l) {
    if (!ctx->models_on) return 0;
    ModelInfo info[32];
    int n = model_registry_list(&ctx->models, info, 32);
    for (int i = 0; i < n; i++) {
        ModelEntry *e = model_registry_acquire(&ctx->models, info[i].name);
        if (!e) continue;
        ServedModel *m = (ServedModel *)model_registry_model(e);
        if (m->link_k >= EP_FIRST_SERVED && m->link_k < EP_MAX_ENGINES) {
            while (l->n_eng <= m->link_k) l->eng[l->n_eng++] = NULL;
            l->eng[m->link_k] = &m->sh;
            atomic_store(&l->served[m->link_k], (uintptr_t)&m->sh);
            m->sh.link = l;
            m->sh.link_index = m->link_k;
            m->sh.reg = l->reg;   /* engine_wait_restart() follows a restart by name */
        }
        model_registry_release(e);
    }
    return 0;
}

void served_models_take_ctx(ApiContext *ctx, const int32_t *seq_len) {
    if (!ctx->models_on) return;
    ModelInfo info[32];
    int n = model_registry_list(&ctx->models, info, 32);
    for (int i = 0; i < n; i++) {
        ModelEntry *e = model_registry_acquire(&ctx->models, info[i].name);
        if (!e) continue;
        ServedModel *m = (ServedModel *)model_registry_model(e);
        const int k = m->link_k, got = k >= EP_FIRST_SERVED && k < EP_MAX_ENGINES ? seq_len[k] : 0;
        if (got > 0 && got != m->lm.config.seq_len) {
            DLOG_INFO("[models] {}: the engine process gave it a context of {} tokens (the "
                      "server sized {})", m->name, got, m->lm.config.seq_len);
            m->lm.config.seq_len = got;
            if (m->lm.state) m->lm.state->max_seq_len = got;
        }
        model_registry_release(e);
    }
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
    /* --isolate-engine's shell: the engine process unloads the model, and
     * then its engine leaves the link (in that order, so the index is not
     * given to another load before the engine process has unloaded this
     * one); the link holds the shell until it has left, and its left()
     * marks it down for served_models_collect (the registry's grace period
     * has passed, so no request runs on it). With no app (the server's
     * start or end) no link runs. */
    if (m->link_k && !engine_child_is()) {
        if (!ctx->app) {
            link_k_give(ctx, m->link_k);
            served_free(m);
            return MODEL_UNLOAD_DONE;
        }
        pthread_mutex_lock(&ctx->models_mu);
        m->next = ctx->models_retired;
        ctx->models_retired = m;
        pthread_mutex_unlock(&ctx->models_mu);
        char body[MODEL_NAME_MAX + 16];
        size_t n = (size_t)snprintf(body, sizeof(body), "%s", m->name) + 1;
        n += (size_t)snprintf(body + n, sizeof(body) - n, "%d", m->link_k) + 1;
        api_engine_state_post(ctx, EP_STATE_MODEL_UNLOAD, body, n, m->link_k);
        return MODEL_UNLOAD_DEFERRED;
    }
    if (atomic_load(&m->started) != 1 || !m->sh.reg || !ctx->app) {
        devices_set_loop(m, NULL);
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

/* Takes collected model m off models_retired. */
static void retired_remove(ApiContext *ctx, const ServedModel *m) {
    pthread_mutex_lock(&ctx->models_mu);
    for (ServedModel **pp = &ctx->models_retired; *pp; pp = &(*pp)->next)
        if (*pp == m) {
            *pp = m->next;
            break;
        }
    pthread_mutex_unlock(&ctx->models_mu);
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
    if (ctx->models_note) (void)xtc_notify_signal(ctx->models_note);   /* a device load waiting */
    xtc_pid_t k = XTC_PID_NONE;
    uint8_t wake = 1;
    if (ctx->engine.reg && xtc_reg_get(ctx->engine.reg, SERVED_MODELS_KEEPER, &k) == XTC_OK)
        (void)xtc_send(k, &wake, 1);   /* lost when full: the next sweep collects it */
}

int served_models_collect(void *ud) {
    ApiContext *ctx = (ApiContext *)ud;
    ServedModel *done = NULL;
    /* NB: two collectors may run at once (the keeper's sweep, a load
     * waiting in served_wait_devices). Each downed model is claimed under
     * models_mu (freeing 0 -> 1), so one collector frees it, and it stays
     * on models_retired until its parts are freed, so a waiting load never
     * sees the device as free while that memory is still held. */
    pthread_mutex_lock(&ctx->models_mu);
    for (ServedModel *m = ctx->models_retired; m; m = m->next) {
        if (m->freeing) continue;
        if (atomic_load(&m->down)) {
            m->freeing = 1;
            m->next_done = done;
            done = m;
            continue;
        }
        /* Again: a restart or a full mailbox may have lost the first. A
         * shell has no engine of its own: its name is the link's. */
        if (!m->link_k || engine_child_is()) engine_stop(m);
    }
    pthread_mutex_unlock(&ctx->models_mu);
    const int freed = done != NULL;
    while (done) {
        ServedModel *nx = done->next_done;
        size_t b = done->bytes;
        const int shell_k = engine_child_is() ? 0 : done->link_k;
        /* Tests (DAVROS_TEST_RETIRE_MS): a retired model's device memory
         * comes back that much later, as a slow driver teardown would. */
        XTC_INJECTION_POINT("davros.models.retire");
        served_release(done);
#ifdef __GLIBC__
        /* glibc keeps a freed model's heap in the arena of the thread that
         * allocated it, so each model loaded and evicted in turn added
         * about its size to RSS (6.1 GB after 20 swaps of a 1.3 GB model).
         * Give it back; this runs on the blocking pool, off the loop and
         * device threads. */
        (void)malloc_trim(0);
#endif
        /* Its device and host memory are back: a waiting load may place,
         * and a CPU load's repacks see the RAM free (5-164). */
        retired_remove(ctx, done);
        free(done);
        link_k_give(ctx, shell_k);   /* a shell's index: its engine has left the link */
        model_registry_unloaded(&ctx->models, b);
        done = nx;
    }
    if (freed && ctx->models_note) (void)xtc_notify_signal(ctx->models_note);
    return atomic_load(&ctx->running);
}

static size_t served_model_estimate(void *ud, const char *path, const ModelLoadSpec *spec) {
    (void)ud;
    return src_path_bytes(path) + (spec && spec->draft ? src_path_bytes(spec->draft) : 0);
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

int served_model_link_k(const ModelEntry *e) {
    return ((const ServedModel *)model_registry_model(e))->link_k;
}

const char *served_model_path(const ModelEntry *e) {
    return ((const ServedModel *)model_registry_model(e))->path;
}

const GGUFHeader *served_model_header(const ModelEntry *e) {
    const ServedModel *m = (const ServedModel *)model_registry_model(e);
    return m->lm.src_kind == SRC_KIND_GGUF ? &m->lm.gguf_hdr : NULL;
}

int served_model_start(ApiContext *ctx, const ModelEntry *e) {
    ServedModel *m = (ServedModel *)model_registry_model(e);
    if (m->link_k && !engine_child_is()) return 0;   /* a shell: the link is its engine */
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
    devices_set_loop(m, sh->loop);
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

/* A load's spec from --models-dir (its draft a bare file name there) as
 * the registry takes it: the draft's path in dpath. Returns 0, or an HTTP
 * status with why. */
static int models_dir_spec(const ApiContext *ctx, const ModelLoadSpec *in, ModelLoadSpec *out,
                           char *dpath, size_t cap, char *why, size_t why_cap) {
    memset(out, 0, sizeof(*out));
    if (!in) return 0;
    *out = *in;
    if (served_model_spec_check(in, why, why_cap) != 0) return 400;
    if (in->draft && !bare_file(in->draft)) {
        snprintf(why, why_cap, "a draft is a bare file name in --models-dir");
        return 400;
    }
    if (in->draft && models_dir_path(ctx->models_dir, in->draft, in->draft, dpath, cap) != 0) {
        snprintf(why, why_cap, "no draft model %s in --models-dir", in->draft);
        return 404;
    }
    if (in->draft) out->draft = dpath;
    return 0;
}

int api_models_load_named(ApiContext *ctx, const char *name, const char *file,
                          const ModelLoadSpec *spec, char *why, size_t why_cap) {
    char dummy[8];
    if (!why) { why = dummy; why_cap = sizeof(dummy); }
    if (!ctx->models_dir) {
        snprintf(why, why_cap, "loading models at run time needs --models-dir");
        return 403;
    }
    if (!bare_file(name) || (file && !bare_file(file))) {
        snprintf(why, why_cap, "a model name, file and draft are bare names in --models-dir");
        return 400;
    }
    char path[4096], dpath[4096];
    if (models_dir_path(ctx->models_dir, name, file, path, sizeof(path)) != 0) {
        snprintf(why, why_cap, "no model %s in --models-dir (%s.gguf or a Hugging Face directory %s/)",
                 file ? file : name, file ? file : name, file ? file : name);
        return 404;
    }
    ModelLoadSpec s;
    int st = models_dir_spec(ctx, spec, &s, dpath, sizeof(dpath), why, why_cap);
    if (st != 0) return st;
    s.name = name;
    int rc = model_registry_load(&ctx->models, name, path, &s, 0, why, why_cap);
    if (rc == MODEL_REG_E_TAKEN) return 0;   /* another request loaded it first */
    if (rc == MODEL_REG_E_RETRY) return 503;
    return rc == MODEL_REG_OK ? 0 : rc == MODEL_REG_E_BUDGET ? 409 : rc == MODEL_REG_E_NAME ? 400 : 422;
}

/* A load's or unload's error body; a 503 (memory not back yet) is the
 * server's, every other status the request's. */
static char *models_error_status(const char *msg, int status) {
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "{\"error\":{\"message\":");
    jb_str(&jb, msg);
    jb_raw(&jb, ",\"type\":");
    jb_str(&jb, status == 503 ? "server_error" : "invalid_request_error");
    jb_raw(&jb, "}}");
    return jb_finish(&jb);
}

static char *models_error(const char *msg) { return models_error_status(msg, 400); }

static char *models_ok(const char *name) {
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "{\"id\":");
    jb_str(&jb, name);
    jb_raw(&jb, ",\"object\":\"model\"}");
    return jb_finish(&jb);
}

/* A load's answer: models_ok and the context it got, beside the one its
 * file was trained for (a cut is said, as /v1/models says it). */
static char *models_loaded(ApiContext *ctx, const char *name) {
    ModelEntry *e = model_registry_acquire(&ctx->models, name);
    if (!e) return models_ok(name);   /* unloaded since */
    const ServedModel *m = (const ServedModel *)model_registry_model(e);
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "{\"id\":");
    jb_str(&jb, name);
    jb_raw(&jb, ",\"object\":\"model\",\"context_length\":");
    jb_int(&jb, m->lm.config.seq_len);
    jb_raw(&jb, ",\"trained_context_length\":");
    jb_int(&jb, m->trained_ctx);
    jb_raw(&jb, "}");
    model_registry_release(e);
    return jb_finish(&jb);
}

char *api_models_load(ApiContext *ctx, const char *body, int *status) {
    char *name = json_field_string(body, "name");
    char *file = json_field_string(body, "path");
    ModelLoadSpec spec = { json_field_string(body, "draft"), json_field_string(body, "device"),
                           json_field_string(body, "ngl"), json_field_string(body, "placement"),
                           NULL, json_field_string(body, "ctx_size") };
    /* "ngl": 99 as well as "ngl": "99" or "all"; "ctx_size" alike. */
    double ngl, cs;
    char nbuf[32];
    if (!spec.gpu_layers && json_field_number(body, "ngl", &ngl) && ngl >= 0 && ngl <= 1e6) {
        snprintf(nbuf, sizeof(nbuf), "%d", (int)ngl);
        spec.gpu_layers = strdup(nbuf);
    }
    if (!spec.ctx_size && json_field_number(body, "ctx_size", &cs) && cs >= 1 &&
        cs <= SERVED_CTX_ASK_MAX && cs == (double)(long)cs) {
        snprintf(nbuf, sizeof(nbuf), "%ld", (long)cs);
        spec.ctx_size = strdup(nbuf);
    } else if (!spec.ctx_size && json_field_number(body, "ctx_size", &cs)) {
        spec.ctx_size = strdup("-1");   /* served_model_spec_check refuses it */
    }
    int replace = 0;
    (void)json_field_bool(body, "replace", &replace);
    char why[512] = "";
    char *out;
    if (!name || !name[0]) {
        *status = 400;
        out = models_error("expected {\"name\": \"...\", \"path\": \"<file in --models-dir>\"}");
    } else if (replace) {
        /* A swap: the new model under the same name; requests holding the
         * old one finish with it (model_registry.h). */
        char path[4096], dpath[4096];
        ModelLoadSpec s;
        *status = !ctx->models_dir ? 403 : !bare_file(file ? file : name) ? 400 : 0;
        if (*status == 0 && models_dir_path(ctx->models_dir, name, file, path, sizeof(path)) != 0) {
            *status = 404;
            snprintf(why, sizeof(why), "no model %s in --models-dir", file ? file : name);
        } else if (*status == 0 &&
                   (*status = models_dir_spec(ctx, &spec, &s, dpath, sizeof(dpath), why,
                                              sizeof(why))) == 0) {
            s.name = name;
            int rc = model_registry_load(&ctx->models, name, path, &s, MODEL_REG_REPLACE, why,
                                         sizeof(why));
            *status = rc == MODEL_REG_OK ? 200 : rc == MODEL_REG_E_BUDGET ? 409
                    : rc == MODEL_REG_E_RETRY ? 503 : 422;
        } else if (!why[0]) {
            snprintf(why, sizeof(why), "%s", *status == 403 ? "loading models at run time needs --models-dir"
                                                         : "a model file is a bare name in --models-dir");
        }
        out = *status == 200 ? models_loaded(ctx, name) : models_error_status(why, *status);
    } else {
        ModelEntry *had = model_registry_acquire(&ctx->models, name);
        model_registry_release(had);
        int st = had ? 409 : api_models_load_named(ctx, name, file, &spec, why, sizeof(why));
        if (had) snprintf(why, sizeof(why), "a model named %s is loaded (\"replace\": true swaps it)", name);
        *status = st == 0 ? 200 : st;
        out = st == 0 ? models_loaded(ctx, name) : models_error_status(why, *status);
    }
    free(name);
    free(file);
    free((char *)spec.draft);
    free((char *)spec.device);
    free((char *)spec.gpu_layers);
    free((char *)spec.placement);
    free((char *)spec.ctx_size);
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

/* A served model's "device" (as its load named it, "cpu" without one)
 * and "parts": each part's backend, device name, first layer, layer
 * count and device bytes, in layer order ([]: the CPU path, no parts),
 * and "placement" (its mode, null without parts). */
static void served_device_json(const ServedModel *sm, JsonBuf *jb) {
    const ApiContext *d = sm->dctx;
    jb_raw(jb, ","); jb_key(jb, "device"); jb_str(jb, sm->device[0] ? sm->device : "cpu");
    jb_raw(jb, ","); jb_key(jb, "placement"); jb_str(jb, d ? d->placement : NULL);
    jb_raw(jb, ","); jb_key(jb, "parts"); jb_raw(jb, "[");
    for (int i = 0; d && i < d->n_parts; i++) {
        const int data = d->placement && strcmp(d->placement, "data") == 0;
        const int l0 = data ? 0 : d->part_l0[i];
        const int l1 = data || i + 1 == d->n_parts ? sm->lm.config.n_layers : d->part_l0[i + 1];
        if (i) jb_raw(jb, ",");
        jb_raw(jb, "{"); jb_key(jb, "kind"); jb_str(jb, d->part_ops[i]->name);
        jb_raw(jb, ","); jb_key(jb, "name");
        jb_str(jb, d->part_ops[i]->device_name(d->part_dev[i]));
        jb_raw(jb, ","); jb_key(jb, "first_layer"); jb_int(jb, l0);
        jb_raw(jb, ","); jb_key(jb, "layers"); jb_int(jb, l1 - l0);
        jb_raw(jb, ","); jb_key(jb, "bytes");
        jb_int(jb, (long long)d->part_ops[i]->part_memory(d->parts[i]));
        jb_raw(jb, "}");
    }
    jb_raw(jb, "]");
}

/* --isolate-engine, in the server: the engine process's view of the
 * devices of the served models it runs (served_models_child_text()), by
 * link index. jb_str() escapes tabs and newlines, so a line splits
 * cleanly. Empty without a live engine process or in process. */
typedef struct {
    char       *text;                  /* the answer, split in place */
    const char *dev[EP_MAX_ENGINES];   /* each index's device fields, or NULL */
    int         parts[EP_MAX_ENGINES];
} ChildServed;

static void child_served_get(ApiContext *ctx, ChildServed *cs) {
    memset(cs, 0, sizeof(*cs));
    if (!ctx->server_config.isolate_engine || engine_child_is()) return;
    cs->text = engine_link_text(&ctx->elink, EP_TEXT_SERVED, 2000LL * 1000 * 1000);
    for (char *l = cs->text; l && *l;) {
        char *nl = strchr(l, '\n');
        if (nl) *nl = '\0';
        int k = 0, parts = 0, off = 0;
        if (sscanf(l, "%d\t%d\t%n", &k, &parts, &off) == 2 && off > 0 &&
            k >= EP_FIRST_SERVED && k < EP_MAX_ENGINES) {
            cs->dev[k] = l + off;
            cs->parts[k] = parts;
        }
        l = nl ? nl + 1 : l + strlen(l);
    }
}

char *served_models_child_text(ApiContext *ctx) {
    if (!ctx->models_on) return NULL;
    JsonBuf jb;
    jb_init(&jb);
    ModelInfo info[32];
    int n = model_registry_list(&ctx->models, info, 32);
    for (int i = 0; i < n; i++) {
        ModelEntry *e = model_registry_acquire(&ctx->models, info[i].name);
        if (!e) continue;   /* unloaded since */
        const ServedModel *sm = (const ServedModel *)model_registry_model(e);
        char head[32];
        snprintf(head, sizeof(head), "%d\t%d\t", sm->link_k, sm->dctx ? sm->dctx->n_parts : 0);
        jb_raw(&jb, head);
        served_device_json(sm, &jb);
        jb_raw(&jb, "\n");
        model_registry_release(e);
    }
    return jb_finish(&jb);
}

void served_models_list(ApiContext *ctx, JsonBuf *jb) {
    if (!ctx->models_on) return;
    ModelInfo info[32];
    int n = model_registry_list(&ctx->models, info, 32);
    ChildServed cs;
    child_served_get(ctx, &cs);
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
            const ServedModel *sm = (const ServedModel *)model_registry_model(e);
            jb_raw(jb, ","); jb_key(jb, "trained_context_length"); jb_int(jb, sm->trained_ctx);
            jb_raw(jb, ","); jb_key(jb, "vocab_size"); jb_int(jb, v.cfg->vocab_size);
            jb_raw(jb, ","); jb_key(jb, "draft_model");
            jb_str(jb, sm->draft_file[0] ? sm->draft_file : NULL);
            if (cs.dev[sm->link_k]) jb_raw(jb, cs.dev[sm->link_k]);
            else served_device_json(sm, jb);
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
    free(cs.text);
}

void served_models_config(ApiContext *ctx, JsonBuf *jb) {
    jb_raw(jb, "[");
    ModelInfo info[32];
    int n = ctx && ctx->models_on && !engine_child_is()
            ? model_registry_list(&ctx->models, info, 32) : 0;
    ChildServed cs;
    if (n) child_served_get(ctx, &cs);
    else memset(&cs, 0, sizeof(cs));
    for (int i = 0, k = 0; i < n; i++) {
        ModelEntry *e = model_registry_acquire(&ctx->models, info[i].name);
        if (!e) continue;   /* unloaded since */
        const ServedModel *sm = (const ServedModel *)model_registry_model(e);
        if (k++) jb_raw(jb, ",");
        jb_raw(jb, "{"); jb_key(jb, "id"); jb_str(jb, info[i].name);
        jb_raw(jb, ","); jb_key(jb, "device"); jb_str(jb, sm->device[0] ? sm->device : "cpu");
        jb_raw(jb, ","); jb_key(jb, "parts");
        jb_int(jb, cs.dev[sm->link_k] ? cs.parts[sm->link_k] : sm->dctx ? sm->dctx->n_parts : 0);
        jb_raw(jb, ","); jb_key(jb, "context_length"); jb_int(jb, sm->lm.config.seq_len);
        jb_raw(jb, "}");
        model_registry_release(e);
    }
    jb_raw(jb, "]");
    free(cs.text);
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
        const EngineShared *sh = served_model_view(e).engine;
        if (sh->link) {   /* --isolate-engine's shell: the engine process's counts */
            EpEngineSnap c;
            engine_counters(sh, &c);
            *proposed += c.spec_proposed;
            *accepted += c.spec_accepted;
        } else {
            *proposed += batch_core_spec_proposed(sh->core);
            *accepted += batch_core_spec_accepted(sh->core);
        }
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
        devices_set_loop(m, NULL);
        m->sh.reg = NULL;
        model_registry_release(e);
    }
    pthread_mutex_lock(&ctx->models_mu);
    for (ServedModel *m = ctx->models_retired; m; m = m->next) {
        devices_set_loop(m, NULL);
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
    xtc_notify_destroy(ctx->models_note);
    ctx->models_note = NULL;
    pthread_mutex_destroy(&ctx->models_mu);
    ctx->models_on = 0;
}
