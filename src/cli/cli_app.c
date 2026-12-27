/*
 * cli/cli_app.c — see cli/cli_app.h.
 */
#include "cli/cli_app.h"
#include "core/log.h"
#include "memory/mapped_file.h"

#include <xtc.h>
#include <xtc_app.h>
#include <xtc_proc.h>

#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* The app drains in well under a second: the mode's proc has returned and
 * the engine holds no job by then. */
#define CLI_DRAIN_NS (2LL * 1000 * 1000 * 1000)
#define CLI_FORCE_NS (1LL * 1000 * 1000 * 1000)
/* How long a job waits for a restarted engine before giving up. */
#define CLI_RESTART_WAIT_NS (10LL * 1000 * 1000 * 1000)
/* The update server answers from memory. */
#define CLI_UPDATE_CALL_NS (2LL * 1000 * 1000 * 1000)

struct CliApp {
    EngineShared  own;           /* the engine's tables without --device */
    EngineShared *sh;            /* own, or CliAppModel.dev's engine (--device) */
    ApiContext   *dev;           /* CliAppModel.dev */
    xtc_app_t    *app;
    CliModeFn     mode;
    void         *mode_arg;
    int           exit_code;
    unsigned long jobs;          /* public ids: "cli-<n>" */
    UpdateSvr    *update;        /* CliAppModel.update */
    KvStore      *kv_store;      /* CliAppModel.kv_store */
    UpdateInfo   *update_info;
    int           update_checking;  /* a check was in flight when the mode returned */
};

/* One exclusive job: the engine's view first, so EngineJob* == CliJob*. */
typedef struct {
    EngineJob job;
    CliJobFn  fn;
    void     *arg;
} CliJob;

/* ── Ctrl-C ─────────────────────────────────────────────────────────────
 * The handler only writes a byte to a self-pipe (async-signal-safe); the
 * mode's proc, which waits on the pipe beside its mailbox, cancels the job
 * through the engine. With no job running, or on a second press while the
 * cancel is still in progress, the handler restores the default action and
 * re-raises: the process ends as it always did on Ctrl-C. */
static int g_sig_pipe[2] = { -1, -1 };
static volatile sig_atomic_t g_job_running;
static volatile sig_atomic_t g_presses;

#if !defined(_WIN32)
static void on_sigint(int sig) {
    int saved = errno;
    if (!g_job_running || g_presses++ > 0) {
        signal(sig, SIG_DFL);
        raise(sig);
    } else {
        char b = 1;
        if (write(g_sig_pipe[1], &b, 1) < 0) { /* full: a press is pending already */ }
    }
    errno = saved;
}

static int sigint_install(void) {
    if (g_sig_pipe[0] < 0) {
        if (pipe(g_sig_pipe) != 0) return -1;
        for (int i = 0; i < 2; i++) {
            int fl = fcntl(g_sig_pipe[i], F_GETFL);
            (void)fcntl(g_sig_pipe[i], F_SETFL, fl | O_NONBLOCK);
            (void)fcntl(g_sig_pipe[i], F_SETFD, FD_CLOEXEC);
        }
    }
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_sigint;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_RESTART;
    return sigaction(SIGINT, &sa, NULL);
}

static void sigint_restore(void) {
    signal(SIGINT, SIG_DFL);
}

/* 1 when a press is waiting in the pipe (drained). */
static int sigint_take(void) {
    char buf[16];
    int got = 0;
    while (read(g_sig_pipe[0], buf, sizeof(buf)) > 0) got = 1;
    return got;
}
#else
static int sigint_install(void) { return 0; }
static void sigint_restore(void) {}
static int sigint_take(void) { return 0; }
#endif

/* ── Jobs ───────────────────────────────────────────────────────────────── */

/* The engine's run_exclusive: the job's own function, on the device thread. */
static void run_cli_job(EngineJob *job, void *ud) {
    (void)ud;
    CliJob *cj = (CliJob *)job;
    cj->fn(job, cj->arg);
}

int cli_job_emit(const char *piece, void *job) {
    return engine_job_piece((EngineJob *)job, piece);
}

static void cancel_job(CliApp *app, CliJob *cj) {
    EngineCancelMsg m;
    memset(&m, 0, sizeof(m));
    m.kind = ENGINE_CANCEL;
    snprintf(m.public_id, sizeof(m.public_id), "%s", cj->job.public_id);
    m.job = &cj->job;
    (void)xtc_send(engine_lookup(app->sh), &m, sizeof(m));
}

/* Returns non-zero when on_piece asked to cancel. */
static int deliver_pieces(const char *p, size_t len, CliPieceFn on_piece, void *ud) {
    int stop = 0;
    for (const char *e = p + len; p < e; p += strnlen(p, (size_t)(e - p)) + 1)
        if (on_piece && *p && on_piece(p, ud)) stop = 1;
    return stop;
}

/* Waits for the job's hand-back, delivering its pieces and turning a
 * Ctrl-C into a cancel. Returns 1 for DONE, 0 for REJECTED, -1 when the
 * engine went down and none came back (the job is then left to it). */
static int wait_job(CliApp *app, CliJob *cj, xtc_pid_t eng, CliPieceFn on_piece, void *ud) {
    for (;;) {
        uint32_t rev = 0;
        if (g_sig_pipe[0] >= 0) (void)xtc_proc_wait_fd(g_sig_pipe[0], XTC_IO_READABLE, -1, &rev);
        if (g_sig_pipe[0] >= 0 && sigint_take()) cancel_job(app, cj);
        void *msg = NULL;
        size_t sz = 0;
        while (xtc_recv(&msg, &sz, g_sig_pipe[0] >= 0 ? 0 : -1) == XTC_OK) {
            xtc_down_info_t di = XTC_DOWN_INFO_INIT;
            uint8_t kind = sz ? ((uint8_t *)msg)[0] : 0;
            int end = 0;
            if (xtc_down_info(msg, sz, &di) == XTC_OK) {
                if (xtc_pid_eq(di.pid, eng)) {
                    eng = engine_wait_restart(app->sh, eng, CLI_RESTART_WAIT_NS);
                    if (xtc_pid_is_none(eng)) end = -1;
                }
            } else if (kind == ENGINE_PIECES) {
                if (deliver_pieces((const char *)msg + 1, sz - 1, on_piece, ud)) cancel_job(app, cj);
            } else if ((kind == ENGINE_DONE || kind == ENGINE_REJECTED) && sz >= sizeof(EngineJobMsg) &&
                       ((EngineJobMsg *)msg)->job == &cj->job) {
                end = kind == ENGINE_DONE ? 1 : 2;
            }
            xtc_free(msg);
            if (end) return end == 2 ? 0 : end;
        }
    }
}

/* Admits cj (its kind and work set) and waits for it: cli_job_run's contract. */
static int run_job(CliApp *app, CliJob *cj, const GenerationParams *gp, CliPieceFn on_piece,
                   void *ud, GenerationStats *stats);

int cli_job_run(CliApp *app, CliJobFn fn, void *fn_arg, const GenerationParams *gp,
                CliPieceFn on_piece, void *ud, GenerationStats *stats) {
    CliJob *cj = (CliJob *)calloc(1, sizeof(*cj));
    if (!cj) return -1;
    cj->fn = fn;
    cj->arg = fn_arg;
    cj->job.kind = ENGINE_JOB_EXCLUSIVE;
    return run_job(app, cj, gp, on_piece, ud, stats);
}

ApiContext *cli_app_dev(const CliApp *app) { return app ? app->dev : NULL; }

int cli_prompt_run(CliApp *app, const char *prompt, const GenerationParams *gp, CliPieceFn on_piece,
                   void *ud, GenerationStats *stats) {
    CliJob *cj = (CliJob *)calloc(1, sizeof(*cj));
    if (!cj) return -1;
    /* Without a batch core the engine runs it as an exclusive job: there is
     * none here, so only a --device app (CliAppModel.dev) takes it. */
    if (!app->sh->core) { free(cj); return -1; }
    cj->job.kind = ENGINE_JOB_BATCHED;
    cj->job.prompt = prompt;
    cj->job.use_cache = 1;
    return run_job(app, cj, gp, on_piece, ud, stats);
}

static int run_job(CliApp *app, CliJob *cj, const GenerationParams *gp, CliPieceFn on_piece,
                   void *ud, GenerationStats *stats) {
    cj->job.requester = xtc_self();
    snprintf(cj->job.public_id, sizeof(cj->job.public_id), "cli-%lu", ++app->jobs);
    if (gp) cj->job.gp = *gp;
    else gen_params_default(&cj->job.gp);
    cj->job.gp.abort = &cj->job.cancel;   /* a cancel also stops a prefill (no token to refuse) */
    cj->job.free_fn = NULL;   /* the request proc never dies before its job */
    xtc_pid_t eng = engine_lookup(app->sh);
    uint64_t eref = 0;
    if (xtc_pid_is_none(eng)) eng = engine_wait_restart(app->sh, XTC_PID_NONE, CLI_RESTART_WAIT_NS);
    else if (xtc_monitor(eng, &eref) != XTC_OK) eng = XTC_PID_NONE;
    if (xtc_pid_is_none(eng) || engine_admit(app->sh, &cj->job) != 0) {
        free(cj);
        return -1;
    }
    g_presses = 0;
    g_job_running = 1;
    int r = wait_job(app, cj, eng, on_piece, ud);
    g_job_running = 0;
    if (eref) (void)xtc_demonitor(eref, XTC_DEMONITOR_FLUSH);
    if (r < 0) return -1;   /* shortcut: the dead engine's job is leaked; the CLI exits next */
    if (stats) *stats = cj->job.stats;
    int rc = r == 1 ? 0 : -1;
    if (r == 0) DLOG_ERROR("[cli] the engine refused the job: {}",
                           cj->job.reject_why ? cj->job.reject_why : "unknown");
    free(cj);
    return rc;
}

/* An app left running for an update check in flight (cli_app_run). */
CliApp *g_left_running;

/* ── The app ────────────────────────────────────────────────────────────── */

/* The mode's proc: runs the mode, then drains the app, which ends
 * xtc_app_run on the main thread. */
static void mode_main(void *arg) {
    CliApp *app = (CliApp *)arg;
    app->exit_code = app->mode(app, app->mode_arg);
    fflush(stdout);
    if (app->update) {
        memset(app->update_info, 0, sizeof(*app->update_info));
        if (update_svr_get(app->update, 0, CLI_UPDATE_CALL_NS, app->update_info, NULL,
                           &app->update_checking) != 0)
            memset(app->update_info, 0, sizeof(*app->update_info));
    }
    xtc_app_drain_report_t rep = XTC_APP_DRAIN_REPORT_INIT;
    (void)xtc_app_shutdown(app->app, CLI_DRAIN_NS, CLI_FORCE_NS, &rep);
}

static int app_start(CliApp *app) {
    xtc_app_opts_t ao = XTC_APP_OPTS_INIT;
    xtc_sup_opts_t so = XTC_SUP_OPTS_INIT;
    ao.name = "davros-cli";
    ao.no_tuning_check = 1;
    so.max_restarts = 5;
    so.period_ns = 60LL * 1000 * 1000 * 1000;
    ao.sup = &so;
    if (xtc_app_create(&ao, &app->app) != XTC_OK) return -1;
    xtc_loop_t *loop = xtc_app_loop(app->app);
    app->sh->loop = loop;
    app->sh->reg = xtc_app_registry(app->app);
    if (app->dev) api_engine_set_loop(app->dev, loop);
    else device_worker_set_loop(app->sh->device[0], loop);
    xtc_child_spec_t kids[4] = { XTC_CHILD_SPEC_INIT, XTC_CHILD_SPEC_INIT, XTC_CHILD_SPEC_INIT,
                                 XTC_CHILD_SPEC_INIT };
    int n = 1;
    kids[0].name = kids[0].reg_name = "engine";
    kids[0].fn = engine_main;
    kids[0].arg = app->sh;
    kids[0].policy = XTC_RESTART_TRANSIENT;
    if (app->update) {
        update_svr_prepare(app->update, loop, NULL, app->sh->reg);
        kids[1].name = kids[1].reg_name = "update";
        kids[1].fn = xtc_svr_child_main;
        kids[1].arg = &app->update->child;
        kids[1].policy = XTC_RESTART_TRANSIENT;
        n = 2;
    }
    if (app->kv_store && kvstore_enabled(app->kv_store)) {
        kvstore_prepare(app->kv_store, app->sh->reg);
        n += kvstore_child_specs(app->kv_store, NULL, &kids[n]);
    }
    xtc_pid_t pid;
    if (xtc_app_start(app->app, kids, n) != XTC_OK ||
        xtc_proc_spawn(loop, mode_main, app, NULL, &pid) != XTC_OK)
        return -1;
    return 0;
}

int cli_app_run(const CliAppModel *m, CliModeFn mode, void *arg) {
    CliApp *app = (CliApp *)calloc(1, sizeof(*app));
    if (!app) return 1;
    /* Every mode that runs a forward pass starts here, with its context
     * and any placement sized: the mapped files are read in now (off Linux
     * the open leaves that to this call), or the model's pages come in at
     * their first use and the MoE layers' read-ahead hints stay on. */
    mapped_file_read_in();
    /* --device: the engine and its batch core are the ApiContext's, set
     * up by api_engine_setup as the server's are; the CLI's exclusive jobs
     * (a draft model, MCTS, best-of) still run through run_cli_job. */
    app->dev = m->dev;
    EngineShared *sh = m->dev ? &m->dev->engine : &app->own;
    app->sh = sh;
    if (!m->dev) {
        sh->cfg = m->cfg;
        sh->w = m->w;
        sh->mc = m->mc;
        sh->tok = m->tok;
        sh->tp = m->tp;
        sh->slot0 = m->s;
        sh->capacity = 1;
    }
    sh->run_exclusive = run_cli_job;
    sh->run_exclusive_ud = app;
    app->mode = mode;
    app->mode_arg = arg;
    app->exit_code = 1;
    app->update = m->update_info ? m->update : NULL;
    app->update_info = m->update_info;
    app->kv_store = m->kv_store;
    if (!m->dev) sh->device[0] = device_worker_start("cpu0");
    int ok = sh->device[0] && sigint_install() == 0 && app_start(app) == 0;
    if (ok) (void)xtc_app_run(app->app);
    else fprintf(stderr, "Error: the CLI's runtime did not start\n");
    sigint_restore();
    /* No completion fiber may reach a loop about to be freed. With
     * --device the caller stops the workers (api_engine_teardown). */
    if (m->dev) {
        api_engine_set_loop(m->dev, NULL);
    } else {
        device_worker_set_loop(sh->device[0], NULL);
        device_worker_stop_join(sh->device[0]);
    }
    int rc = ok ? app->exit_code : 1;
    /* shortcut: an update check in flight keeps the app (destroy would wait
     * up to the fetch's --max-time for its blocking-pool call); the process
     * is about to exit. Upgrade if a caller runs a second app afterwards. */
    if (app->update_checking) {
        g_left_running = app;   /* reachable: not a leak */
        return rc;
    }
    if (app->app) xtc_app_destroy(app->app);
    if (!m->dev) engine_shared_fini(sh);
    free(app);
    return rc;
}
