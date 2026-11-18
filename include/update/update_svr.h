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
 * starts from the last answer. The server is a supervised child itself
 * (xtc_svr_child_main with UpdateSvr.child, reg_name "update"); requests
 * find it by that name (update_svr_get). An interactive CLI run uses it too
 * (update/update_cli.h).
 */

#include "update/update_check.h"

#include <xtc_exec.h>
#include <xtc_reg.h>
#include <xtc_svr.h>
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
    xtc_loop_t       *loop;      /* the app's loop: the timer and the check workers */
    xtc_exec_class_t  cls;       /* the check workers' class (NULL = none) */
    xtc_reg_t        *reg;       /* the app registry, where the server is "update" */
    xtc_svr_child_t   child;     /* the spec's arg: callbacks and this state */
} UpdateSvr;

/* Before the app starts: options, running version, the cached answer. */
void update_svr_init(UpdateSvr *u, const UpdateOptions *o, const char *current);

/* In the app thread, before xtc_app_start: the loop the server and its
 * workers run on, the workers' scheduling class and the registry. Then add a
 * child { .fn = xtc_svr_child_main, .arg = &u->child, .reg_name = "update" }
 * (TRANSIENT) to a supervisor whose opts.registry is reg. */
void update_svr_prepare(UpdateSvr *u, xtc_loop_t *loop, xtc_exec_class_t cls, xtc_reg_t *reg);

/* GET (force = 0) or "check now" (force = 1), from a proc or a plain
 * thread: *info, *opts and *checking (a check started by this call or
 * already running). Waits up to timeout_ns for a restarting server. Returns
 * 0, or -1 when the server did not answer in time (restarting, or gone). */
int update_svr_get(UpdateSvr *u, int force, int64_t timeout_ns,
                   UpdateInfo *info, UpdateOptions *opts, int *checking);

#endif /* DAVROS_UPDATE_SVR_H */
