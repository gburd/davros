/*
 * api/engine_child.c: --isolate-engine's engine process (api/engine_child.h).
 */
#include "api/engine_child.h"

#include "api/api_info.h"
#include "api/grammar_ref.h"
#include "core/log.h"
#include "engine/batch_core.h"
#include "engine/engine_link.h"
#include "engine/lora_registry.h"
#include "runtime/rt_stats.h"
#include "runtime/xtc_rt.h"

#include <xtc.h>
#include <xtc_app.h>
#include <xtc_blocking.h>
#include <xtc_proc.h>
#include <xtc_xproc.h>

#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define ENGINE_CHILD_ENTRY "davros-engine"

int engine_child_supported(const char **why) {
#if defined(_WIN32)
    *why = "--isolate-engine runs on Linux, macOS and the BSDs; not on Windows yet";
    return 0;
#else
    *why = NULL;
    return 1;
#endif
}

/* ── The argument vector ──────────────────────────────────────────────── */

/* The parent's prepared argv as NUL-separated strings, the spawn's
 * argument bytes. */
static char  *g_args;
static size_t g_args_len;

/* Flags whose value the child must not get (it serves no HTTP), and the
 * one that would make it spawn a child of its own. */
static int arg_secret(const char *a) {
    return strcmp(a, "--api-key") == 0 || strcmp(a, "--tls-cert") == 0 ||
           strcmp(a, "--tls-key") == 0 || strcmp(a, "--watermark-key") == 0;
}

/* The block starts with the count of arguments (a uint32), since the
 * entry is handed the bytes without their length. */
int engine_child_args_set(int argc, char **argv) {
    size_t n = sizeof(uint32_t);
    for (int i = 0; i < argc; i++) n += strlen(argv[i]) + 1;
    char *b = (char *)malloc(n);
    if (!b) return -1;
    size_t off = sizeof(uint32_t);
    uint32_t count = 0;
    for (int i = 0; i < argc; i++) {
        if (i > 0 && strcmp(argv[i], "--isolate-engine") == 0) continue;
        if (i > 0 && arg_secret(argv[i])) {
            i += i + 1 < argc;   /* and its value */
            continue;
        }
        size_t l = strlen(argv[i]) + 1;
        memcpy(b + off, argv[i], l);
        off += l;
        count++;
    }
    memcpy(b, &count, sizeof(count));
    free(g_args);
    g_args = b;
    g_args_len = off;
    return 0;
}

/* ── The parent's transport ───────────────────────────────────────────── */

typedef struct {
    ApiContext   *ctx;
    xtc_xproc_t  *child;
} ParentLink;

static ParentLink g_parent;

/* One frame onto the channel from a blocking-pool thread, where a full
 * socket is waited for in poll(2). On a fiber, libxtc 2026.12.12 fails the
 * send instead of parking (libxtc report 57: the wait registers the
 * channel's fd, which libxtc's own reader of it has registered already). */
typedef struct { xtc_xproc_t *child; const void *frame; size_t len; } ChannelSend;

static int channel_send_off_loop(void *arg) {
    const ChannelSend *c = (const ChannelSend *)arg;
    return c->child ? xtc_xproc_send(c->child, c->frame, c->len)
                    : xtc_xproc_parent_send(c->frame, c->len);
}

static int channel_send(xtc_xproc_t *child, const void *frame, size_t len) {
    ChannelSend c = { child, frame, len };
    int rc = XTC_E_INTERNAL;
    if (xtc_blocking_run(channel_send_off_loop, &c, &rc) != XTC_OK) return -1;
    return rc == XTC_OK ? 0 : -1;
}

static int parent_send(void *ud, const void *frame, size_t len) {
    ParentLink *pl = (ParentLink *)ud;
    if (!pl->child) return -1;
    return channel_send(pl->child, frame, len);
}

static xtc_pid_t parent_start(void *ud) {
    ParentLink *pl = (ParentLink *)ud;
    xtc_xproc_t *child = NULL;
    xtc_pid_t from = XTC_PID_NONE;
    uint64_t ref;
    if (xtc_xproc_spawn_entry(xtc_proc_loop(), "davros-engine", ENGINE_CHILD_ENTRY, g_args,
                              g_args_len, &child) != XTC_OK) {
        DLOG_ERROR("[engine-link] cannot start the engine process");
        return XTC_PID_NONE;
    }
    if (xtc_xproc_recv_from(child, XTC_PID_NONE, &from) != XTC_OK ||
        xtc_xproc_monitor(child, &ref) != XTC_OK) {
        DLOG_ERROR("[engine-link] cannot watch the engine process");
        xtc_xproc_destroy(child);
        return XTC_PID_NONE;
    }
    pl->child = child;
    DLOG_INFO("[engine-link] engine process started (pid {})", (long long)xtc_xproc_os_pid(child));
    return from;
}

/* xtc_xproc_destroy waits up to 2 s for the child after its SIGTERM: on
 * the blocking pool, not the server's loop. */
static int destroy_on_pool(void *arg) {
    xtc_xproc_destroy((xtc_xproc_t *)arg);
    return 0;
}

static void parent_stop(void *ud) {
    ParentLink *pl = (ParentLink *)ud;
    xtc_xproc_t *child = pl->child;
    pl->child = NULL;
    if (!child) return;
    int r = 0;
    if (davros_blocking_run(destroy_on_pool, child, &r) != XTC_OK) xtc_xproc_destroy(child);
}

/* The names the child resolves: the grammar's GBNF and the adapter's. */
static void parent_refs(void *ud, const EngineJob *job, JobSpecRefs *refs) {
    ParentLink *pl = (ParentLink *)ud;
    api_job_refs(pl->ctx, job, refs);
}

/* A DONE's results: the EpDone's, as engine_link's default copies them,
 * and the outputs that follow it. */
static void parent_done(void *ud, EngineJob *job, const EpDone *d, const void *out,
                        size_t out_len) {
    ParentLink *pl = (ParentLink *)ud;
    job->stats = d->stats;
    job->best_of_result = d->best_of_result;
    job->mcts_result = d->mcts_result;
    api_job_take_output(pl->ctx, job, out, out_len);
}

static const engine_link_ops_t PARENT_OPS = { parent_send, parent_start, parent_stop,
                                              parent_refs, parent_done, &g_parent };

const engine_link_ops_t *engine_child_link_ops(ApiContext *ctx) {
    g_parent.ctx = ctx;
    return &PARENT_OPS;
}

/* ── The engine process ───────────────────────────────────────────────── */

/* The child's state. Its main() runs on a thread of its own (the setup
 * and then the engines' app), while libxtc's root proc, on the child's
 * own loop, takes the parent's frames: it is the only proc the pump
 * delivers them to. */
typedef struct {
    int         (*child_main)(int, char **);
    int           argc;
    char        **argv;
    xtc_notify_t *ready;       /* the engines run (or main gave up) */
    atomic_int    up;          /* 1: they run; -1: main ended first */
    atomic_int    exit_code;
    ApiContext   *ctx;         /* api_engine_child_run's, while it runs */
    xtc_app_t    *app;
    EngineChild   ec;
    engine_child_ops_t ops;
} ChildProc;

static ChildProc g_child;
static int g_is_child;

int engine_child_is(void) { return g_is_child; }

static int child_send(void *ud, const void *frame, size_t len) {
    (void)ud;
    return channel_send(NULL, frame, len);
}

static EngineJob *child_build(void *ud, int eng, const EngineJob *spec, JobSpecRead *rd) {
    ChildProc *cp = (ChildProc *)ud;
    return api_job_from_spec(cp->ctx, eng, spec, rd);
}

static void child_job_free(void *ud, EngineJob *job) {
    (void)ud;
    if (job->free_fn) job->free_fn(job);
}

static void child_output(void *ud, const EngineJob *job, void **out, size_t *len) {
    (void)ud;
    api_job_output(job, out, len);
}

/* What the parent's server reads of the engines and cannot ask the child
 * for each time: engine 0's batch core shape (its /v1/config, a job's
 * kind, the slots). */
static void child_hello_fill(EpHello *h) {
    ApiContext *ctx = g_child.ctx;
    const BatchCore *bc = ctx->engine.core;
    h->has_core = bc != NULL;
    h->slots = ctx->parallel_slots;
    h->kv_block = bc ? batch_core_kv_block(bc) : 0;
    h->groups = bc ? batch_core_groups(bc) : 0;
    h->paged = h->kv_block > 0;
    h->admission = bc ? batch_core_admission(bc) : 0;
    h->drafts = bc ? batch_core_drafts(bc) : 0;
    h->drafts_mtp = bc ? batch_core_drafts_mtp(bc) : 0;
    h->prefill_floor = bc ? batch_core_prefill_floor(bc) : 0;
    h->prefill_off = bc ? batch_core_prefill_off(bc) : 0;
    h->spec_ngram = ctx->server_config.spec_ngram;
    h->spec_draft = ctx->spec_draft;
    h->pool_rows = bc != NULL && !ctx->n_parts;
    h->kv_budget = bc ? batch_core_kv_budget(bc) : 0;
    const char *note = bc ? batch_core_spec_note(bc) : NULL;
    snprintf(h->spec_note, sizeof(h->spec_note), "%s", note ? note : "");
}

static char *child_config_json(void) { return api_config_json(g_child.ctx); }

static char *child_text(uint8_t what) {
    return what == EP_TEXT_METRICS ? api_engine_child_metrics(g_child.ctx) : NULL;
}

void engine_child_ready(ApiContext *ctx) {
    ChildProc *cp = &g_child;
    cp->ctx = ctx;
    cp->ops.send = child_send;
    cp->ops.build = child_build;
    cp->ops.job_free = child_job_free;
    cp->ops.output = child_output;
    cp->ops.ud = cp;
    cp->ec.ops = &cp->ops;
    cp->ec.n_eng = 1;   /* --engines N > 1 is refused under isolation for now */
    cp->ec.eng[0] = &ctx->engine;
    ctx->engine.link_child = 1;
    cp->ec.link_pid = XTC_PID_NONE;
    engine_child_hello_fill = child_hello_fill;
    engine_child_config_json = child_config_json;
    engine_child_text = child_text;
    atomic_store(&cp->up, 1);
    (void)xtc_notify_signal(cp->ready);
}

static void *child_main_thread(void *arg) {
    ChildProc *cp = (ChildProc *)arg;
    int rc = cp->child_main(cp->argc, cp->argv);
    atomic_store(&cp->exit_code, rc);
    /* main() returns once the engines' app stopped (the drain, a give-up),
     * or before it started (a model that did not load). */
    if (atomic_load(&cp->up) == 0) {
        atomic_store(&cp->up, -1);
        (void)xtc_notify_signal(cp->ready);
    }
    return NULL;
}

static void *child_stop_thread(void *arg) {
    (void)arg;
    api_engine_child_stop();
    return NULL;
}

/* The xtc_xproc root: starts main() with the parent's argv, waits for the
 * engines, then is the child root until the parent's drain or death. */
static void child_entry(void *arg) {
    ChildProc *cp = &g_child;
    g_is_child = 1;
    if (!arg) _exit(2);
    /* The spawn's bytes (engine_child_args_set): the count, then that many
     * NUL-terminated arguments. libxtc's copy lives as long as the root. */
    uint32_t count;
    memcpy(&count, arg, sizeof(count));
    char *args = (char *)arg + sizeof(count);
    cp->argv = (char **)calloc((size_t)count + 1, sizeof(char *));
    if (!cp->argv) _exit(2);
    for (uint32_t i = 0; i < count; i++) {
        cp->argv[i] = args;
        args += strlen(args) + 1;
    }
    cp->argc = (int)count;
    if (xtc_notify_create(NULL, &cp->ready) != XTC_OK) _exit(2);
    pthread_t th;
    if (davros_rt_thread_create(&th, child_main_thread, cp) != 0) _exit(2);
    while (atomic_load(&cp->up) == 0) (void)xtc_notify_wait(cp->ready, 100LL * 1000 * 1000);
    if (atomic_load(&cp->up) < 0) {
        const int code = atomic_load(&cp->exit_code);
        _exit(code ? code : 1);
    }
    engine_child_root(&cp->ec);
    /* Every job is answered and the engines have drained (or the parent
     * link died): the engines' app stops, and main() returns on its thread
     * after the teardown. An app does not end when its children return, so
     * the stop is asked for here. */
    pthread_t stopper;   /* xtc_app_shutdown runs on a thread, not a proc */
    if (davros_rt_thread_create(&stopper, child_stop_thread, NULL) == 0)
        (void)pthread_join(stopper, NULL);
    (void)pthread_join(th, NULL);
    _exit(atomic_load(&cp->exit_code));
}

void engine_child_register(int (*child_main)(int argc, char **argv)) {
    g_child.child_main = child_main;
    (void)xtc_xproc_register_entry(ENGINE_CHILD_ENTRY, child_entry);
}
