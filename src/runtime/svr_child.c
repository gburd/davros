/*
 * runtime/svr_child.c — see runtime/svr_child.h.
 */
#include "runtime/svr_child.h"

#include <xtc.h>
#include <xtc_app.h>

#include <stdio.h>
#include <string.h>

/* The link EXIT a trapping proc receives ('E', reason, pid, kind; packed). */
static int is_exit_of(const void *msg, size_t sz, xtc_pid_t pid, int *reason) {
    xtc_down_info_t di = XTC_DOWN_INFO_INIT;
    if (sz < 1 || ((const unsigned char *)msg)[0] != 'E') return 0;
    if (xtc_down_decode_ex(msg, sz, &di) != XTC_OK || !xtc_pid_eq(di.pid, pid)) return 0;
    *reason = di.reason;
    return 1;
}

/* Frees the previous incarnation's server: it is dead (its EXIT came, or it
 * died with the keeper the link killed), so the join usually returns at
 * once. A server killed while parked in xtc_blocking_run lives on until the
 * call returns (kills are masked there): the handle is kept, and the keeper
 * does not start a second server beside it. */
static void reap_previous(SvrChild *sc) {
    if (!sc->svr) return;
    if (xtc_svr_join(sc->svr, 2LL * 1000 * 1000 * 1000) == XTC_OK) sc->svr = NULL;
    else fprintf(stderr, "[%s] previous server is still finishing a call; waiting\n", sc->name);
}

/* Waits before the next start: 0.1 s after the first failure in a row,
 * doubling up to SVR_CHILD_BACKOFF_MAX_NS. Returns 1 if a drain message
 * arrived meanwhile (the keeper then stops), else 0. */
static int backoff(SvrChild *sc) {
    int n = sc->failures++;
    int64_t delay = (100LL * 1000 * 1000) << (n < 7 ? n : 7);
    if (delay > SVR_CHILD_BACKOFF_MAX_NS) delay = SVR_CHILD_BACKOFF_MAX_NS;
    int64_t end = xtc_clock_mono() + delay;
    for (int64_t left = delay; left > 0; left = end - xtc_clock_mono()) {
        void *msg = NULL;
        size_t sz = 0;
        if (xtc_recv(&msg, &sz, left) != XTC_OK) continue;
        int stop = xtc_app_is_shutdown_msg(msg, sz);
        xtc_free(msg);
        if (stop) return 1;
    }
    return 0;
}

/* Runs one server until it exits (returns 0: start the next one) or a
 * drain stops it (returns 1). */
static int run_one(SvrChild *sc) {
    xtc_svr_opts_t so = XTC_SVR_OPTS_INIT;
    so.name = sc->name;
    xtc_svr_t *svr = NULL;
    if (xtc_svr_start(sc->loop, sc->cb, sc->state, &so, &svr) != XTC_OK) {
        fprintf(stderr, "[%s] could not start the server\n", sc->name);
        return 0;
    }
    xtc_pid_t pid = xtc_svr_pid(svr);
    sc->svr = svr;
    if (xtc_link(pid) != XTC_OK) return 0;   /* gone already (init failed); reaped next round */
    if (sc->starts++ > 0) atomic_fetch_add(&sc->restarts, 1);
    xtc_atomic_pid_store(&sc->pid, pid);
    const int64_t started = xtc_clock_mono();
    for (;;) {
        void *msg = NULL;
        size_t sz = 0;
        if (xtc_recv(&msg, &sz, -1) != XTC_OK) continue;
        int reason = 0;
        if (xtc_app_is_shutdown_msg(msg, sz)) {
            xtc_free(msg);
            atomic_store(&sc->stopping, 1);
            xtc_atomic_pid_store(&sc->pid, XTC_PID_NONE);
            (void)xtc_unlink(pid);
            (void)xtc_svr_stop(svr);
            if (xtc_svr_join(svr, 5LL * 1000 * 1000 * 1000) == XTC_OK) sc->svr = NULL;
            return 1;
        }
        if (is_exit_of(msg, sz, pid, &reason)) {
            xtc_free(msg);
            xtc_atomic_pid_store(&sc->pid, XTC_PID_NONE);
            /* A server that ran a while starts a fresh run of backoff. */
            if (xtc_clock_mono() - started > SVR_CHILD_HEALTHY_NS) sc->failures = 0;
            fprintf(stderr, "[%s] server exited (reason %d); restarting it\n", sc->name, reason);
            return 0;
        }
        xtc_free(msg);
    }
}

/* The keeper restarts its own server, so a server that crashes or cannot
 * start never counts against the app's root supervisor: that budget (5
 * restarts in 60 s, then the whole server stops) belongs to the engine and
 * the listener. libxtc has no child spec for a nested supervisor with its
 * own budget (/tmp/libxtc-reports/15); the keeper is that supervisor. */
void svr_child_main(void *arg) {
    SvrChild *sc = (SvrChild *)arg;
    (void)xtc_proc_trap_exit(1);   /* the server's exit arrives as a message, not a kill */
    for (;;) {
        reap_previous(sc);
        /* A previous server still inside a call (kills are masked there)
         * must finish before a second one may start beside it. */
        if (!sc->svr && run_one(sc)) break;
        if (backoff(sc)) { atomic_store(&sc->stopping, 1); break; }
    }
    if (sc->on_stop) sc->on_stop(sc->state);
}

void svr_child_fini(SvrChild *sc) {
    if (!sc || !sc->svr) return;
    /* A kill ended the keeper and (through the link) the server: the
     * server's at-exit hook has signalled, so this join returns at once and
     * frees the handle. A server still running here (the app stopped
     * without a drain) cannot be joined after its loop is gone: leaked. */
    if (xtc_svr_join(sc->svr, 0) == XTC_OK) sc->svr = NULL;
}

xtc_pid_t svr_child_pid(SvrChild *sc, int64_t wait_ns) {
    int64_t end = xtc_clock_mono() + (wait_ns > 0 ? wait_ns : 0);
    for (;;) {
        xtc_pid_t p = xtc_atomic_pid_load(&sc->pid);
        if (!xtc_pid_is_none(p) || atomic_load(&sc->stopping) || xtc_clock_mono() >= end) return p;
        if (xtc_pid_is_none(xtc_self())) xtc_thrd_sleep_ns(5LL * 1000 * 1000);
        else (void)xtc_proc_sleep(5LL * 1000 * 1000);
    }
}
