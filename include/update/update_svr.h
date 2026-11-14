#ifndef DAVROS_UPDATE_SVR_H
#define DAVROS_UPDATE_SVR_H

/*
 * update/update_svr — the server's update checker as a libxtc gen_server
 * (xtc_svr), a supervised child of the server's app (2026-11-12; design
 * docs/design/libxtc-architecture.md §3.2, message table row 14).
 *
 * The server owns the UpdateInfo, the rate limit for "check now" and the
 * next-check timer. A check (update_check(): the cache file and the HTTPS
 * fetch through curl) runs on the libxtc blocking pool from a worker proc the
 * server spawns, never on the loop; the server keeps answering GET from its
 * copy while the check runs, and takes the result as a cast. A periodic timer
 * (self-cast, every interval or after an error, at most hourly) re-checks a
 * long-running server without a request.
 *
 * The state lives in UpdateSvr (not in the server), so a restarted server
 * starts from the last answer. Requests reach the server with xtc_svr_call
 * (update_svr_get). An interactive CLI run uses it too (update/update_cli.h).
 */

#include "runtime/svr_child.h"
#include "update/update_check.h"

#include <stdint.h>

/* Everything here survives a server restart. The server, its check worker
 * and the timer callback all run on the app's one loop thread, so the
 * fields need no lock; other procs go through update_svr_get. */
typedef struct UpdateSvr {
    UpdateOptions opts;
    char          current[64];
    UpdateInfo    info;          /* last answer */
    int           in_flight;     /* a check worker is running */
    xtc_pid_t     worker;        /* that worker, or none */
    int           timer_armed;   /* a tick is pending on the loop's timer heap */
    int           checks;        /* checks started (tests, /debug) */
    int           ticks;         /* timer ticks handled (tests) */
    int64_t       tick_ns;       /* timer period override (tests); 0 = from opts */
    SvrChild      child;         /* keeper: the supervised child */
} UpdateSvr;

/* Before the app starts: options, running version, the cached answer. */
void update_svr_init(UpdateSvr *u, const UpdateOptions *o, const char *current);

/* In the app thread, before xtc_app_start: the loop the server and its
 * workers run on and their scheduling class. Then add a child
 * { "update", svr_child_main, &u->child, XTC_RESTART_TRANSIENT }. */
void update_svr_prepare(UpdateSvr *u, xtc_loop_t *loop, xtc_exec_class_t cls);

/* GET (force = 0) or "check now" (force = 1), from a proc: *info, *opts and
 * *checking (a check started by this call or already running). Returns 0, or
 * -1 when the server did not answer within timeout_ns (restarting, or gone). */
int update_svr_get(UpdateSvr *u, int force, int64_t timeout_ns,
                   UpdateInfo *info, UpdateOptions *opts, int *checking);

/* Frees what a kill left (after the app stopped). */
void update_svr_fini(UpdateSvr *u);

#endif /* DAVROS_UPDATE_SVR_H */
