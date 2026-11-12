/*
 * update/update_svr.c — see update/update_svr.h.
 */
#include "update/update_svr.h"

#include <xtc.h>
#include <xtc_blocking.h>
#include <xtc_loop.h>
#include <xtc_proc.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { UPD_GET = 'G', UPD_RESULT = 'R', UPD_TICK = 'T' };

typedef struct {
    UpdateInfo    info;
    UpdateOptions opts;
    int           checking;
} UpdateReply;

typedef struct {
    UpdateSvr    *u;
    UpdateOptions opts;
    char          current[64];
    int           force;
    UpdateInfo    result;
} CheckJob;

void update_svr_init(UpdateSvr *u, const UpdateOptions *o, const char *current) {
    memset(u, 0, sizeof(*u));
    u->opts = *o;
    snprintf(u->current, sizeof(u->current), "%s", current ? current : "");
    update_info_initial(o, current, &u->info);   /* reads the cache file: before the app runs */
    u->child.name = "update";
    u->child.state = u;
}

/* ── The check: a worker proc runs update_check() on the blocking pool ── */

static int run_check(void *arg) {
    CheckJob *j = (CheckJob *)arg;
    update_check(&j->opts, j->current, j->force, &j->result);   /* cache file + curl */
    return 0;
}

static void worker_main(void *arg) {
    CheckJob *j = (CheckJob *)arg;
    int r = 0;
    if (xtc_blocking_run(run_check, j, &r) == XTC_OK) {
        /* The server that started us may have been restarted meanwhile:
         * report to the current one. */
        xtc_pid_t to = svr_child_pid(&j->u->child, 2LL * 1000 * 1000 * 1000);
        unsigned char msg[1 + sizeof(UpdateInfo)];
        msg[0] = UPD_RESULT;
        memcpy(msg + 1, &j->result, sizeof(UpdateInfo));
        if (!xtc_pid_is_none(to)) (void)xtc_svr_cast(to, msg, sizeof(msg));
    }
    free(j);   /* refused by the pool: the server's DOWN clears the flight */
}

static int maybe_start(UpdateSvr *u, int force) {
    if (u->in_flight) return 0;
    if (!update_should_start(&u->opts, &u->info, force, (long long)time(NULL))) return 0;
    CheckJob *j = (CheckJob *)calloc(1, sizeof(*j));
    if (!j) return 0;
    j->u = u;
    j->opts = u->opts;
    memcpy(j->current, u->current, sizeof(j->current));
    j->force = force;
    xtc_proc_opts_t po = XTC_PROC_OPTS_INIT;
    po.name = "update-check";
    po.sched_class = u->child.cls;
    uint64_t ref;
    xtc_pid_t pid;
    if (xtc_proc_spawn_monitor(u->child.loop, worker_main, j, &po, &pid, &ref) != XTC_OK) {
        free(j);
        return 0;
    }
    u->worker = pid;
    u->in_flight = 1;
    u->checks++;
    return 1;
}

/* ── The timer: re-checks a long-running server without a request ──── */

static void tick_cb(void *user) {
    UpdateSvr *u = (UpdateSvr *)user;
    u->timer_armed = 0;
    unsigned char t = UPD_TICK;
    xtc_pid_t to = xtc_atomic_pid_load(&u->child.pid);   /* a restarted server takes the chain over */
    if (!xtc_pid_is_none(to)) (void)xtc_svr_cast(to, &t, 1);
}

static void arm_timer(UpdateSvr *u) {
    if (u->timer_armed || update_checks_disabled(&u->opts)) return;
    int64_t ns;
    if (u->tick_ns > 0) {
        ns = u->tick_ns;
    } else {
        long long now = (long long)time(NULL);
        long long ttl = u->info.error[0] ? UPDATE_ERROR_RETRY_S : (long long)u->opts.interval_hours * 3600;
        long long due = u->info.checked_at > 0 ? u->info.checked_at + ttl - now : 1;
        if (u->in_flight) due = 60;
        if (due < 1) due = 1;
        if (due > 3600) due = 3600;   /* re-read the clock at least hourly (suspend, clock steps) */
        ns = (int64_t)due * 1000000000LL;
    }
    if (xtc_timer_set(u->child.loop, ns, tick_cb, u, NULL) == XTC_OK) u->timer_armed = 1;
}

/* ── Callbacks ────────────────────────────────────────────────────────── */

static int on_init(void *state) {
    UpdateSvr *u = (UpdateSvr *)state;
    if (u->child.cls) (void)xtc_proc_set_class(u->child.cls);
    /* A check from an earlier incarnation: watch it again (an immediate
     * DOWN if it is gone). */
    if (u->in_flight && !xtc_pid_is_none(u->worker)) {
        uint64_t ref;
        (void)xtc_monitor(u->worker, &ref);
    } else {
        u->in_flight = 0;
    }
    (void)xtc_svr_continue(u);   /* the first check runs after init has returned */
    return XTC_OK;
}

static int on_continue(void *state, void *cont) {
    (void)cont;
    UpdateSvr *u = (UpdateSvr *)state;
    (void)maybe_start(u, 0);   /* startup check when the cached answer is stale */
    arm_timer(u);
    return XTC_SVR_CONTINUE;
}

static int on_call(void *state, const void *req, size_t sz, xtc_svr_call_t *call) {
    UpdateSvr *u = (UpdateSvr *)state;
    const unsigned char *r = (const unsigned char *)req;
    if (sz < 2 || r[0] != UPD_GET) { (void)xtc_svr_reply(call, NULL, 0); return XTC_SVR_CONTINUE; }
    (void)maybe_start(u, r[1] != 0);
    UpdateReply rep;
    memset(&rep, 0, sizeof(rep));
    rep.info = u->info;
    rep.opts = u->opts;
    rep.checking = u->in_flight;
    (void)xtc_svr_reply(call, &rep, sizeof(rep));
    return XTC_SVR_CONTINUE;
}

static int on_cast(void *state, const void *msg, size_t sz) {
    UpdateSvr *u = (UpdateSvr *)state;
    const unsigned char *m = (const unsigned char *)msg;
    if (sz == 1 + sizeof(UpdateInfo) && m[0] == UPD_RESULT) {
        memcpy(&u->info, m + 1, sizeof(UpdateInfo));
        u->in_flight = 0;
        u->worker = XTC_PID_NONE;
    } else if (sz == 1 && m[0] == UPD_TICK) {
        u->ticks++;
        (void)maybe_start(u, 0);
        arm_timer(u);
    }
    return XTC_SVR_CONTINUE;
}

/* A DOWN of the worker: it ended. Its result, if any, came first (one
 * sender, FIFO); otherwise the pool refused the call, the worker was killed,
 * or no server was up to take the result. */
static int on_info(void *state, const void *msg, size_t sz) {
    UpdateSvr *u = (UpdateSvr *)state;
    xtc_down_info_t di = XTC_DOWN_INFO_INIT;
    if (xtc_down_decode_ex(msg, sz, &di) == XTC_OK && u->in_flight && xtc_pid_eq(di.pid, u->worker)) {
        u->in_flight = 0;
        u->worker = XTC_PID_NONE;
    }
    return XTC_SVR_CONTINUE;
}

/* The keeper, during a drain, after the server stopped: a check still on
 * the pool holds the worker's stack; let it finish before the loop goes. */
static void on_stop(void *state) {
    UpdateSvr *u = (UpdateSvr *)state;
    xtc_pid_t w = u->worker;
    if (xtc_pid_is_none(w)) return;
    int64_t end = xtc_clock_mono() + (int64_t)(u->opts.timeout_s + 5) * 1000000000LL;
    xtc_mailbox_stats_t st = XTC_MAILBOX_STATS_INIT;
    while (xtc_proc_mailbox_stats(w, &st) == XTC_OK && xtc_clock_mono() < end)
        (void)xtc_proc_sleep(20LL * 1000 * 1000);
}

static const xtc_svr_callbacks_t g_cb = {
    .size = sizeof(xtc_svr_callbacks_t),
    .init = on_init,
    .handle_call = on_call,
    .handle_cast = on_cast,
    .handle_info = on_info,
    .handle_continue = on_continue,
};

/* ── Client side and lifecycle ────────────────────────────────────────── */

int update_svr_get(UpdateSvr *u, int force, int64_t timeout_ns,
                   UpdateInfo *info, UpdateOptions *opts, int *checking) {
    xtc_pid_t pid = svr_child_pid(&u->child, timeout_ns);
    if (xtc_pid_is_none(pid)) return -1;
    unsigned char req[2] = { UPD_GET, (unsigned char)(force != 0) };
    void *rep = NULL;
    size_t sz = 0;
    if (xtc_svr_call(pid, req, sizeof(req), &rep, &sz, timeout_ns) != XTC_OK) return -1;
    int ok = rep && sz == sizeof(UpdateReply);
    if (ok) {
        const UpdateReply *r = (const UpdateReply *)rep;
        if (info) *info = r->info;
        if (opts) *opts = r->opts;
        if (checking) *checking = r->checking;
    }
    xtc_free(rep);
    return ok ? 0 : -1;
}

void update_svr_fini(UpdateSvr *u) {
    svr_child_fini(&u->child);
}

void update_svr_prepare(UpdateSvr *u, xtc_loop_t *loop, xtc_exec_class_t cls) {
    u->child.loop = loop;
    u->child.cls = cls;
    u->child.cb = &g_cb;
    u->child.on_stop = on_stop;
}
