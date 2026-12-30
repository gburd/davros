/*
 * api/engine_child.c: --isolate-engine's engine process (api/engine_child.h).
 */
#include "api/engine_child.h"

#include "api/api_info.h"
#include "api/served_model.h"
#include "api/grammar_ref.h"
#include "core/log.h"
#include "engine/batch_core.h"
#include "engine/engine_link.h"
#include "engine/lora_registry.h"
#include "runtime/rt_stats.h"
#include "runtime/xtc_rt.h"

#include <xtc.h>
#include <xtc_app.h>
#include <xtc_proc.h>
#include <xtc_recovery.h>
#include <xtc_xproc.h>

#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define ENGINE_CHILD_ENTRY "davros-engine"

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
    int64_t       keep_until;   /* engine_child_status_keep()'s, for this child */
} ParentLink;

static ParentLink g_parent;

/* One frame onto the channel from the sending fiber, which parks while
 * the socket is full (child is NULL in the child: to the parent). */
static int channel_send(xtc_xproc_t *child, const void *frame, size_t len) {
    int rc = child ? xtc_xproc_send(child, frame, len) : xtc_xproc_parent_send(frame, len);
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
    /* The link learns that the child's channel ended when it ends, not
     * when the child is reaped (engine_link.c's on_child_ending). */
    if (xtc_xproc_notify_end(child) != XTC_OK)
        DLOG_WARN("[engine-link] no end notice: /ready follows the engine process's reaping");
    if (xtc_xproc_recv_from(child, XTC_PID_NONE, &from) != XTC_OK ||
        xtc_xproc_monitor(child, &ref) != XTC_OK) {
        DLOG_ERROR("[engine-link] cannot watch the engine process");
        xtc_xproc_destroy(child);
        return XTC_PID_NONE;
    }
    pl->child = child;
    pl->keep_until = 0;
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

/* A served model's shell may go: its engine left the link. */
static void parent_left(void *ud, EngineShared *sh) {
    ParentLink *pl = (ParentLink *)ud;
    served_model_engine_down(pl->ctx, sh, 1);
}

#if defined(__linux__)
/* How long an engine process on its way out is kept. After its last thread
 * gave up the memory map it is unreaped while the kernel and the drivers free
 * what it held: 8 to 43 ms with a 135M model on the CPU, 128 to 206 ms on an
 * A10G, and at most 377 ms with a 1.7B one. The link asks every ENGINE_STUCK_NS
 * (10 s), so the dump may have ended just before the next ask: a process still
 * there at the bound has had at least 10 s to end, 26 times the longest
 * measured. It is then ended as any other: a main thread that left its other
 * threads running has no memory map in its status either. */
#define ENGINE_EXIT_NS (20LL * 1000 * 1000 * 1000)

int engine_child_status_keep(FILE *status, int64_t now, int64_t *until) {
    int dumping = 0, map = 0, lines = 0;
    char line[128];
    for (; status && fgets(line, sizeof(line), status); lines++) {
        (void)sscanf(line, "CoreDumping: %d", &dumping);
        map |= !strncmp(line, "VmSize:", 7);
    }
    if (!lines) return 0;   /* unreadable: it says nothing */
    /* Seen dumping, it has its map for a moment after the dump too. */
    if (dumping == 1 || (!map && !*until)) *until = now + ENGINE_EXIT_NS;
    return now < *until;
}
#endif

/* 1 while the engine process must not be ended: the kernel writes its core
 * (it sends nothing and is not reaped for as long as that takes, 66-126 s
 * measured with systemd-coredump, and a kill would cut the core), or it is
 * past that and in its exit, where a kill does nothing. Only Linux says,
 * and only there is it asked (http_server.c's elink_prepare). */
static int parent_keep(void *ud) {
    int keep = 0;
#if defined(__linux__)
    ParentLink *pl = (ParentLink *)ud;
    char path[64];
    snprintf(path, sizeof(path), "/proc/%ld/status", pl->child ? xtc_xproc_os_pid(pl->child) : -1L);
    FILE *f = fopen(path, "r");
    keep = engine_child_status_keep(f, xtc_clock_mono(), &pl->keep_until);
    if (f) fclose(f);
#else
    (void)ud;
#endif
    return keep;
}

static const engine_link_ops_t PARENT_OPS = { parent_send, parent_start, parent_stop,
                                              parent_refs, parent_done, parent_left,
                                              &g_parent, parent_keep };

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
    api_job_output(g_child.ctx, job, out, len);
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
    h->kv_budget = ctx->parallel_kv_budget;
    const char *note = bc ? batch_core_spec_note(bc) : NULL;
    snprintf(h->spec_note, sizeof(h->spec_note), "%s", note ? note : "");
}

static char *child_config_json(void) { return api_config_json(g_child.ctx); }

static char *child_text(uint8_t what, const void *body, size_t n) {
    if (what == EP_TEXT_METRICS) return api_engine_child_metrics(g_child.ctx);
    if (what == EP_TEXT_SERVED) return served_models_child_text(g_child.ctx);
    if (what == EP_TEXT_PROMPT_CACHE) return api_engine_child_prompt_cache();
    if (what >= EP_STATE_FIRST) return api_engine_child_state(g_child.ctx, what, body, n);
    return NULL;
}

int engine_child_set_engine(int k, EngineShared *sh) {
    EngineChild *ch = &g_child.ec;
    if (k < EP_FIRST_SERVED || k >= EP_MAX_ENGINES) return -1;
    if (sh) {
        sh->link_child = 1;
        while (ch->n_eng <= k) ch->eng[ch->n_eng++] = NULL;
    }
    if (k < ch->n_eng) ch->eng[k] = sh;
    while (ch->n_eng > 0 && !ch->eng[ch->n_eng - 1]) ch->n_eng--;
    return 0;
}

/* The --serve-model models the engine process loaded at startup join its
 * side of the link at the indices served_model_load gave them in argv
 * order (the server's shells have the same). */
static void child_link_served(ApiContext *ctx) {
    if (!ctx->models_on) return;
    ModelInfo info[32];
    int n = model_registry_list(&ctx->models, info, 32);
    for (int i = 0; i < n; i++) {
        ModelEntry *e = model_registry_acquire(&ctx->models, info[i].name);
        if (!e) continue;
        /* Its engine starts at its first job (api_job_from_spec, on the
         * root proc: starting one needs a proc), as in process. */
        (void)engine_child_set_engine(served_model_link_k(e), served_model_view(e).engine);
        model_registry_release(e);
    }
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
    cp->ec.n_eng = api_engines_count(ctx);
    for (int k = 0; k < cp->ec.n_eng; k++) {
        cp->ec.eng[k] = api_engine_at(ctx, k);
        cp->ec.eng[k]->link_child = 1;
    }
    cp->ec.link_pid = XTC_PID_NONE;
    child_link_served(ctx);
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

#if !defined(_WIN32)
/* SIGINT or SIGTERM in the engine process. A terminal, a service manager
 * or `timeout` signals the server's whole process group or control group,
 * so the stop that the server drains reaches this process too: it is left
 * to the server, whose drain ends this process once its requests have
 * finished and its KV checkpoints are written. Only the server's own
 * signal (xtc_xproc_destroy, for an engine process that is stuck or
 * overstays the drain) ends it here, by the default action. */
static void child_on_stop_signal(int sig, siginfo_t *si, void *uc) {
    (void)uc;
    if (!si || si->si_pid != getppid()) return;
    (void)signal(sig, SIG_DFL);
    (void)raise(sig);   /* delivered when this handler returns */
}
#endif

/* The xtc_xproc root: starts main() with the parent's argv, waits for the
 * engines, then is the child root until the parent's drain or death. */
static void child_entry(void *arg) {
    ChildProc *cp = &g_child;
    g_is_child = 1;
#if !defined(_WIN32)
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_sigaction = child_on_stop_signal;
    sa.sa_flags = SA_SIGINFO | SA_RESTART;
    sigemptyset(&sa.sa_mask);
    (void)sigaction(SIGINT, &sa, NULL);
    (void)sigaction(SIGTERM, &sa, NULL);
#endif
    /* The server's log is this process's stdout too, a file or a pipe:
     * line-buffered, so each notice lands when it is printed, in order with
     * the server's, and none is lost to an _exit(). Unbuffered on Windows,
     * as in main(). */
#if defined(_WIN32)
    setvbuf(stdout, NULL, _IONBF, 0);
#else
    setvbuf(stdout, NULL, _IOLBF, BUFSIZ);
#endif
    if (!arg) _exit(2);
    /* The spawn's bytes (engine_child_args_set): the count, then that many
     * NUL-terminated arguments. libxtc's copy lives as long as the root. */
    uint32_t count;
    memcpy(&count, arg, sizeof(count));
    char *args = (char *)arg + sizeof(count);
    cp->argv = (char **)calloc((size_t)count + 5, sizeof(char *));
    if (!cp->argv) _exit(2);
    for (uint32_t i = 0; i < count; i++) {
        cp->argv[i] = args;
        args += strlen(args) + 1;
    }
    cp->argc = (int)count;
    /* DAVROS_TEST_ENGINE_CTX=N: the engine process alone runs with
     * --ctx-size N (the last one given wins), so its contexts differ from
     * the server's (tests/e2e_engine_process.sh). */
    static char ctx_flag[] = "--ctx-size";
    char *ctx_test = getenv("DAVROS_TEST_ENGINE_CTX");
    if (ctx_test && atoi(ctx_test) > 0) {
        cp->argv[cp->argc++] = ctx_flag;
        cp->argv[cp->argc++] = ctx_test;
    }
    /* DAVROS_TEST_ENGINE_KV_FILE=path: an engine process that finds the
     * file at its start runs with --kv-ram-fraction <its first word>. An
     * engine process is not told which start it is, so the test writes the
     * file between two starts: the restarted one then sizes another KV
     * pool than the one before it, as when the free memory moved
     * (tests/e2e_engine_process.sh). */
    static char kv_flag[] = "--kv-ram-fraction";
    static char kv_frac[32];
    const char *kv_path = getenv("DAVROS_TEST_ENGINE_KV_FILE");
    FILE *kv_file = kv_path && kv_path[0] ? fopen(kv_path, "r") : NULL;
    if (kv_file) {
        if (fscanf(kv_file, "%31s", kv_frac) == 1) {
            cp->argv[cp->argc++] = kv_flag;
            cp->argv[cp->argc++] = kv_frac;
        }
        fclose(kv_file);
    }
    if (xtc_notify_create(NULL, &cp->ready) != XTC_OK) _exit(2);
    pthread_t th;
    if (davros_rt_thread_create_stack(&th, DAVROS_RT_MAIN_STACK_BYTES, child_main_thread, cp) != 0)
        _exit(2);
    while (atomic_load(&cp->up) == 0) (void)xtc_notify_wait(cp->ready, 100LL * 1000 * 1000);
    if (atomic_load(&cp->up) < 0) {
        const int code = atomic_load(&cp->exit_code);
        _exit(code ? code : 1);
    }
    /* DAVROS_TEST_HELLO_MS=N: the engine process says hello N ms after it
     * loaded, so the server's gap between an engine process's death and
     * the next one's hello is long enough to act in (tests/
     * e2e_engine_process.sh). */
    const char *hold = getenv("DAVROS_TEST_HELLO_MS");
    if (hold && atoi(hold) > 0) (void)xtc_proc_sleep((int64_t)atoi(hold) * 1000000LL);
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

/* ── State calls: adapters and served models ──────────────────────────── */

/* A state call's body: NUL-terminated strings, then the call's flags. */
static size_t put_str(char *b, size_t off, size_t cap, const char *s) {
    size_t l = strlen(s) + 1;
    if (off + l > cap) return cap + 1;
    memcpy(b + off, s, l);
    return off + l;
}

/* A state call from any context: on a proc it calls at once; from a
 * thread (the blocking pool, where model loads run) a proc on the app's
 * loop makes it while the thread waits, at most the call's own bound and
 * a second more: a proc spawned as the app stops may never run, and the
 * thread must not outwait the server's teardown, which drains the pool
 * (models_gate) while the thread holds the model registry: it gives up as
 * soon as the server drains (the link marks engine 0 shut down when the
 * app's drain reaches it). The record is
 * the two sides' (refs): the last to let go frees it, so a proc that
 * answers after the thread gave up frees the late answer. */
typedef struct {
    ApiContext     *ctx;
    uint8_t         what;
    size_t          n;
    int64_t         timeout_ns;
    char           *answer;   /* the proc's, until it sets done */
    atomic_int      done, refs;
    xtc_notify_t   *done_note;   /* signalled with done */
    unsigned char   body[];
} StateCall;

static void state_call_unref(StateCall *sc) {
    if (atomic_fetch_sub(&sc->refs, 1) != 1) return;
    free(sc->answer);
    xtc_notify_destroy(sc->done_note);
    free(sc);
}

/* The proc's end, also when the app's forced stop kills it mid-wait: the
 * waiting thread is told (with no answer) and the proc's reference goes. */
static void state_call_exit(void *arg) {
    StateCall *sc = (StateCall *)arg;
    atomic_store(&sc->done, 1);
    (void)xtc_notify_signal(sc->done_note);
    state_call_unref(sc);
}

static void state_call_main(void *arg) {
    StateCall *sc = (StateCall *)arg;
    if (xtc_proc_at_exit(state_call_exit, sc) != XTC_OK) {
        state_call_exit(sc);
        return;
    }
    sc->answer = engine_link_state(&sc->ctx->elink, sc->what, sc->body, sc->n, sc->timeout_ns);
}

char *api_engine_state_call(ApiContext *ctx, uint8_t what, const void *body, size_t n,
                            int64_t timeout_ns) {
    if (!xtc_pid_is_none(xtc_self()))
        return engine_link_state(&ctx->elink, what, body, n, timeout_ns);
    if (!ctx->app || !atomic_load(&ctx->running) || atomic_load(&ctx->engine.shutdown))
        return NULL;   /* stopping: no proc runs it */
    StateCall *sc = (StateCall *)calloc(1, sizeof(*sc) + n);
    if (!sc) return NULL;
    sc->ctx = ctx; sc->what = what; sc->n = n; sc->timeout_ns = timeout_ns;
    memcpy(sc->body, body, n);
    sc->refs = 2;
    if (xtc_notify_create(NULL, &sc->done_note) != XTC_OK) {
        free(sc);
        return NULL;
    }
    char *a = NULL;
    if (xtc_proc_spawn(xtc_app_loop(ctx->app), state_call_main, sc, NULL, NULL) != XTC_OK) {
        atomic_store(&sc->refs, 1);   /* no proc holds it */
    } else {
        const int64_t until = xtc_clock_mono() + timeout_ns + 1000LL * 1000 * 1000;
        /* Woken every 100 ms to see whether the server stops: its
         * teardown drains the pool this thread runs on. */
        for (;;) {
            if (atomic_load(&sc->done) || !atomic_load(&ctx->running) ||
                atomic_load(&ctx->engine.shutdown))
                break;
            const int64_t left = until - xtc_clock_mono();
            if (left <= 0) break;
            (void)xtc_notify_wait(sc->done_note, left < 100000000LL ? left : 100000000LL);
        }
        /* The proc wrote its answer before it set done, and writes no more. */
        if (atomic_load(&sc->done)) {
            a = sc->answer;
            sc->answer = NULL;
        }
    }
    state_call_unref(sc);
    return a;
}

/* A state call nobody waits for (an unload from the registry's reclaim,
 * any thread): a proc makes it and drops the answer, then, with leave_k
 * set, has that served model's engine leave the link. */
typedef struct {
    ApiContext   *ctx;
    uint8_t       what;
    int           leave_k;
    size_t        n;
    unsigned char body[];
} StatePost;

static void state_post_main(void *arg) {
    StatePost *sp = (StatePost *)arg;
    free(engine_link_state(&sp->ctx->elink, sp->what, sp->body, sp->n, 60LL * 1000 * 1000 * 1000));
    if (sp->leave_k) engine_link_set_engine(&sp->ctx->elink, sp->leave_k, NULL);
    free(sp);
}

void api_engine_state_post(ApiContext *ctx, uint8_t what, const void *body, size_t n,
                           int leave_k) {
    StatePost *sp = (StatePost *)malloc(sizeof(*sp) + n);
    if (sp && ctx->app) {
        sp->ctx = ctx; sp->what = what; sp->leave_k = leave_k; sp->n = n;
        memcpy(sp->body, body, n);
        if (xtc_proc_spawn(xtc_app_loop(ctx->app), state_post_main, sp, NULL, NULL) == XTC_OK)
            return;
    }
    /* Not made: the call is lost, but the engine still leaves (its shell
     * waits for that to be freed). */
    free(sp);
    if (leave_k) engine_link_set_engine(&ctx->elink, leave_k, NULL);
}

int api_engine_lora_call(ApiContext *ctx, int load, const char *name, const char *model,
                         const char *path, int replace, char *why, size_t why_cap) {
    if (!ctx->server_config.isolate_engine || engine_child_is()) return 0;
    char body[8192];
    size_t n = put_str(body, 0, sizeof(body), name);
    if (n <= sizeof(body)) n = put_str(body, n, sizeof(body), model ? model : "");
    if (n <= sizeof(body)) n = put_str(body, n, sizeof(body), path ? path : "");
    if (n >= sizeof(body)) {
        snprintf(why, why_cap, "the adapter's name or path is too long");
        return -1;
    }
    body[n++] = (char)(replace != 0);
    char *a = engine_link_state(&ctx->elink, load ? EP_STATE_LORA_LOAD : EP_STATE_LORA_UNLOAD,
                                body, n, 60LL * 1000 * 1000 * 1000);
    int ok = a && a[0] == '+', answered = a != NULL;
    if (!ok) snprintf(why, why_cap, "the engine process: %s", a ? a : "did not answer");
    free(a);
    return ok ? 0 : answered ? -1 : -2;
}

/* The adapters of a body's model: the primary's, or a served model's
 * (*ref holds it). */
static LoraRegistry *state_loras(ApiContext *ctx, const char *model, ModelEntry **ref) {
    *ref = NULL;
    if (!model[0] || strcmp(model, api_model_id(ctx)) == 0) return &ctx->loras;
    return served_model_loras(ctx, model, ref);
}

static char *state_lora(ApiContext *ctx, int load, const char *b, size_t n) {
    const char *name = b, *end = b + n;
    const char *model = name + strnlen(name, n) + 1;
    const char *path = model < end ? model + strnlen(model, (size_t)(end - model)) + 1 : end;
    const char *flag = path < end ? path + strnlen(path, (size_t)(end - path)) + 1 : end;
    if (flag >= end) return strdup("a malformed adapter call");
    ModelEntry *ref;
    LoraRegistry *r = state_loras(ctx, model, &ref);
    if (!r) return strdup("no model of that name is served");
    char why[160] = "";
    int rc = load ? lora_registry_load(r, name, path, *flag ? LORA_REG_REPLACE : 0, why,
                                       sizeof(why))
                  : lora_registry_unload(r, name);
    model_registry_release(ref);
    if (rc == 0) return strdup("+");
    if (!why[0]) snprintf(why, sizeof(why), "no adapter %s", name);
    return strdup(why);
}

/* The body's NUL-terminated fields in f (count of them); "" reads as NULL
 * for the spec's. Returns the count. */
static int state_fields(const char *b, size_t n, const char **f, int max) {
    int c = 0;
    for (size_t off = 0; off < n && c < max;) {
        f[c++] = b + off;
        off += strnlen(b + off, n - off) + 1;
    }
    return c;
}

static const char *or_null(const char *s) { return s && s[0] ? s : NULL; }

static char *state_model(ApiContext *ctx, int load, const char *b, size_t n) {
    const char *f[8] = { 0 };
    const int c = state_fields(b, n, f, 8);
    if (c < 2) return strdup("a malformed model call");
    const int k = atoi(f[1]);
    if (k < EP_FIRST_SERVED || k >= EP_MAX_ENGINES) return strdup("a link index out of range");
    if (!load) return served_model_child_unload(ctx, f[0], k) == 0 ? strdup("+")
                                                                   : strdup("no such model");
    if (c < 8) return strdup("a malformed model load");
    ModelLoadSpec spec = { or_null(f[3]), or_null(f[4]), or_null(f[5]), or_null(f[6]), f[0],
                           or_null(f[7]) };
    char why[512] = "";
    long long bytes = 0;
    int got_ctx = 0, trained = 0;
    int st = served_model_child_load(ctx, f[0], k, f[2], &spec, &bytes, &got_ctx, &trained, why,
                                     sizeof(why));
    if (st != 0) return strdup(why[0] ? why : "the model did not load");
    char ok[96];
    snprintf(ok, sizeof(ok), "+%lld %d %d", bytes, got_ctx, trained);
    return strdup(ok);
}

char *api_engine_child_state(ApiContext *ctx, uint8_t what, const void *body, size_t n) {
    const char *b = (const char *)body;
    if (n == 0 || !memchr(b, 0, n)) return strdup("a malformed state call");
    switch (what & (uint8_t)~EP_STATE_REPLAY) {
    case EP_STATE_LORA_LOAD: return state_lora(ctx, 1, b, n);
    case EP_STATE_LORA_UNLOAD: return state_lora(ctx, 0, b, n);
    case EP_STATE_MODEL_LOAD: return state_model(ctx, 1, b, n);
    case EP_STATE_MODEL_UNLOAD: return state_model(ctx, 0, b, n);
    default: return strdup("an unknown state call");
    }
}
