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
 * died with the keeper the link killed), so the join returns at once. */
static void reap_previous(SvrChild *sc) {
    if (!sc->svr) return;
    if (xtc_svr_join(sc->svr, 2LL * 1000 * 1000 * 1000) != XTC_OK)
        fprintf(stderr, "[%s] previous server did not stop; leaking its handle\n", sc->name);
    sc->svr = NULL;
}

void svr_child_main(void *arg) {
    SvrChild *sc = (SvrChild *)arg;
    xtc_loop_t *loop = sc->loop;
    reap_previous(sc);
    (void)xtc_proc_trap_exit(1);   /* the server's exit arrives as a message, not a kill */
    xtc_svr_opts_t so = XTC_SVR_OPTS_INIT;
    so.name = sc->name;
    xtc_svr_t *svr = NULL;
    if (xtc_svr_start(loop, sc->cb, sc->state, &so, &svr) != XTC_OK) {
        fprintf(stderr, "[%s] could not start the server\n", sc->name);
        xtc_exit_self(2);   /* abnormal: the supervisor retries */
    }
    xtc_pid_t pid = xtc_svr_pid(svr);
    sc->svr = svr;
    if (xtc_link(pid) != XTC_OK) {   /* gone already (init failed) */
        xtc_exit_self(3);
    }
    if (sc->starts++ > 0) atomic_fetch_add(&sc->restarts, 1);
    xtc_atomic_pid_store(&sc->pid, pid);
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
            if (sc->on_stop) sc->on_stop(sc->state);
            return;
        }
        if (is_exit_of(msg, sz, pid, &reason)) {
            xtc_free(msg);
            xtc_atomic_pid_store(&sc->pid, XTC_PID_NONE);
            fprintf(stderr, "[%s] server exited (reason %d); restarting it\n", sc->name, reason);
            xtc_exit_self(reason != 0 ? reason : 4);   /* abnormal either way: restart */
        }
        xtc_free(msg);
    }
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
        if (xtc_pid_is_none(xtc_self())) xtc_sleep_ns(5LL * 1000 * 1000);
        else (void)xtc_proc_sleep(5LL * 1000 * 1000);
    }
}
