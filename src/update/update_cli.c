/*
 * update/update_cli.c — see update/update_cli.h.
 */
#include "update/update_cli.h"
#include "runtime/xtc_rt.h"
#include "update/update_svr.h"

#include <xtc.h>
#include <xtc_app.h>
#include <xtc_blocking.h>
#include <xtc_future.h>

#include <pthread.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>

/* A GET waits this long for the server (it answers from memory). */
#define UPDATE_CLI_CALL_NS  (2LL * 1000 * 1000 * 1000)
/* The drain at the end: nothing is in flight by then, so it is quick. */
#define UPDATE_CLI_DRAIN_NS (1LL * 1000 * 1000 * 1000)

typedef struct {
    UpdateSvr      u;
    xtc_app_t     *app;
    pthread_t      thread;
    xtc_future_t  *started;    /* the loop thread's xtc_app_start result */
    int            start_rc;
} UpdateCli;

/* Reachable until stopped: a checker left running at exit is not a leak. */
static UpdateCli *g_cli;

/* The loop thread: creates the app with the keeper as its one child, tells
 * update_cli_finish how that went, and runs the loop until the drain. */
static void *loop_main(void *arg) {
    xtc_promise_t *prom = (xtc_promise_t *)((void **)arg)[0];
    UpdateCli *c = (UpdateCli *)((void **)arg)[1];
    free(arg);
    xtc_app_opts_t ao = XTC_APP_OPTS_DEFAULT;
    ao.name = "davros-update";
    ao.no_tuning_check = 1;
    int rc = xtc_app_create(&ao, &c->app);
    if (rc == XTC_OK) {
        update_svr_prepare(&c->u, xtc_app_loop(c->app), NULL);
        xtc_child_spec_t kid = XTC_CHILD_SPEC_INIT;
        kid.name = "update";
        kid.fn = svr_child_main;
        kid.arg = &c->u.child;
        kid.policy = XTC_RESTART_TRANSIENT;   /* the keeper never exits abnormally */
        rc = xtc_app_start(c->app, &kid, 1);
    }
    (void)xtc_promise_set(prom, 0, rc);
    if (rc == XTC_OK) (void)xtc_app_run(c->app);
    return NULL;
}

int update_cli_start(const UpdateOptions *o, const char *current) {
    if (g_cli || update_checks_disabled(o)) return -1;
    UpdateCli *c = (UpdateCli *)calloc(1, sizeof(*c));
    void **arg = (void **)malloc(2 * sizeof(void *));
    xtc_promise_t *prom = NULL;
    if (!c || !arg || xtc_future_new_pair(&prom, &c->started) != XTC_OK) {
        free(c);
        free(arg);
        return -1;
    }
    update_svr_init(&c->u, o, current);   /* reads the cache file */
    arg[0] = prom;
    arg[1] = c;
    /* Signals stay with the thread that handles them (Ctrl-C in the REPL). */
    sigset_t all, old;
    davros_rt_thread_sigmask(&all);
    pthread_sigmask(SIG_SETMASK, &all, &old);
    int ok = pthread_create(&c->thread, NULL, loop_main, arg) == 0;
    pthread_sigmask(SIG_SETMASK, &old, NULL);
    if (!ok) {
        xtc_promise_drop(prom);
        (void)xtc_future_wait(c->started, NULL, -1);
        free(arg);
        free(c);
        return -1;
    }
    g_cli = c;
    return 0;
}

/* After the loop thread returned: frees what is left. */
static void cli_free(UpdateCli *c) {
    pthread_join(c->thread, NULL);
    /* Every offload has finished before the app goes (libxtc report 17). */
    xtc_blocking_shutdown();
    if (c->app) xtc_app_destroy(c->app);
    update_svr_fini(&c->u);
    free(c);
    g_cli = NULL;
}

int update_cli_finish(UpdateInfo *out) {
    memset(out, 0, sizeof(*out));
    UpdateCli *c = g_cli;
    if (!c) return 1;
    if (c->started) {
        c->start_rc = xtc_future_wait(c->started, NULL, -1);
        c->started = NULL;
    }
    if (c->start_rc != XTC_OK) {   /* no app ran: nothing to stop */
        cli_free(c);
        return 1;
    }
    int checking = 0;
    if (update_svr_get(&c->u, 0, UPDATE_CLI_CALL_NS, out, NULL, &checking) != 0) {
        memset(out, 0, sizeof(*out));
        return 0;   /* the server is down or restarting: leave it */
    }
    if (checking) return 0;
    xtc_app_drain_report_t rep = XTC_APP_DRAIN_REPORT_INIT;
    if (xtc_app_shutdown(c->app, UPDATE_CLI_DRAIN_NS, UPDATE_CLI_DRAIN_NS, &rep) != XTC_OK)
        return 0;   /* a survivor may still be parked: not freed */
    cli_free(c);
    return 1;
}
