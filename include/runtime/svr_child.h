#ifndef DAVROS_RUNTIME_SVR_CHILD_H
#define DAVROS_RUNTIME_SVR_CHILD_H

/*
 * runtime/svr_child — an xtc_svr as a supervised child of the server's app
 * (2026-11-12).
 *
 * xtc_child_spec_t takes a proc body and xtc_svr_start spawns a proc of its
 * own; libxtc has no spec that makes a server a supervisor's child
 * (/tmp/libxtc-reports/15). svr_child_main is the body of a small "keeper"
 * child: it starts the server, links to it (trapping exits), and then
 *   - the server dies (a crash, a kill, or a return without being asked):
 *     the keeper starts a new one on the same state (state that must survive
 *     lives in the caller's struct, not in the server), after a pause of
 *     0.1 s doubling with each failure in a row up to
 *     SVR_CHILD_BACKOFF_MAX_NS (reset once a server ran SVR_CHILD_HEALTHY_NS).
 *     The keeper does not exit, so the app's restart budget, which ends the
 *     whole server when used up, stays the engine's and the listener's;
 *   - the app drains (XTC_APP_SHUTDOWN_MSG): the keeper stops the server, waits
 *     for it, runs on_stop, and returns;
 *   - the keeper is killed: the link kills the server; the next keeper (or
 *     svr_child_fini) frees it.
 */

#include <stdatomic.h>
#include <xtc_exec.h>
#include <xtc_proc.h>
#include <xtc_svr.h>

typedef struct {
    xtc_loop_t                *loop;     /* the app's loop: set before xtc_app_start */
    const char                *name;     /* the server's name (logs) */
    const xtc_svr_callbacks_t *cb;
    void                      *state;
    void                     (*on_stop)(void *state);   /* in the keeper, after a drain stopped the server */
    xtc_exec_class_t           cls;      /* scheduling class the server sets on itself (0 = none):
                                          * xtc_svr_opts_t has none (/tmp/libxtc-reports/15) */
    xtc_svr_t                 *svr;      /* the current or last server; freed by the next start or fini */
    xtc_atomic_pid_t           pid;      /* the server's pid; none while it is down */
    int                        starts;
    int                        failures; /* server failures in a row (backoff) */
    atomic_int                 restarts; /* servers started after the first */
    atomic_int                 stopping; /* a drain stopped the server: none will come back */
} SvrChild;

#define SVR_CHILD_BACKOFF_MAX_NS (10LL * 1000 * 1000 * 1000)
#define SVR_CHILD_HEALTHY_NS     (30LL * 1000 * 1000 * 1000)

/* The keeper child's body (xtc_child_spec_t.fn), arg = the SvrChild. */
void svr_child_main(void *arg);

/* The current server's pid, waiting up to wait_ns for a restarting one to
 * come back (a poll: libxtc has no wait-for-name, /tmp/libxtc-reports/08).
 * XTC_PID_NONE if none. From a proc (sleeps the fiber) or a plain thread. */
xtc_pid_t svr_child_pid(SvrChild *sc, int64_t wait_ns);

/* From a plain thread once the app has stopped: frees the handle of a
 * server that died with its keeper (a drain frees its own). */
void svr_child_fini(SvrChild *sc);

#endif /* DAVROS_RUNTIME_SVR_CHILD_H */
