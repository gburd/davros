/*
 * api/debug_endpoints.c — see api/debug_endpoints.h.
 */
#include "api/debug_endpoints.h"
#include "core/log.h"
#include "api/json_write.h"
#include "runtime/tail_kinds.h"

#include <xtc.h>
#include <xtc_app.h>
#include <xtc_dump.h>
#include <xtc_exec.h>
#include <xtc_fs.h>
#include <xtc_inspect.h>
#include <xtc_io.h>
#include <xtc_runtime.h>
#include <xtc_stats.h>
#include <xtc_tail.h>
#include <xtc_trace.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#if defined(_WIN32)
#include <direct.h>
#include <io.h>
/* No POSIX modes on Windows: a directory or file is the user's by its
 * profile's ACL. */
#define mkdir(p, mode) _mkdir(p)
#define chmod(p, mode) 0
#endif

static const char *run_state_name(int s) {
    switch (s) {
    case XTC_PROC_SCHEDULED: return "scheduled";
    case XTC_PROC_RUNNING:   return "running";
    case XTC_PROC_PARKED:    return "parked";
    case XTC_PROC_DONE:      return "done";
    default:                 return "unknown";
    }
}

static const char *park_name(int p) {
    switch (p) {
    case XTC_PROC_PARK_FD:      return "fd";
    case XTC_PROC_PARK_TIMER:   return "timer";
    case XTC_PROC_PARK_MAILBOX: return "mailbox";
    default:               return "none";
    }
}

static void pid_str(xtc_pid_t p, char *buf, size_t cap) {
    snprintf(buf, cap, "<%u.%u.%llu>", (unsigned)p.loop_id, (unsigned)p.local_id,
             (unsigned long long)p.gen);
}

typedef struct { JsonBuf *jb; int n; } ProcWalk;

/* A string field libxtc 2.2 added to xtc_proc_info_t: null when the library
 * is older (XTC_FIELD_OK) or the field is empty. */
#define INFO_STR(in, f) (XTC_FIELD_OK(in, f) && (in)->f[0] ? (in)->f : NULL)

static int proc_cb(const xtc_proc_info_t *in, void *user) {
    ProcWalk *w = (ProcWalk *)user;
    char id[64];
    pid_str(in->pid, id, sizeof(id));
    if (w->n++) jb_raw(w->jb, ",");
    jb_raw(w->jb, "{"); jb_key(w->jb, "pid"); jb_str(w->jb, id);
    jb_raw(w->jb, ","); jb_key(w->jb, "name"); jb_str(w->jb, INFO_STR(in, name));
    jb_raw(w->jb, ","); jb_key(w->jb, "label"); jb_str(w->jb, INFO_STR(in, label));
    jb_raw(w->jb, ","); jb_key(w->jb, "state"); jb_str(w->jb, run_state_name(in->run_state));
    jb_raw(w->jb, ","); jb_key(w->jb, "parked_on");
    jb_str(w->jb, in->run_state == XTC_PROC_PARKED ? park_name(in->park_reason) : NULL);
    jb_raw(w->jb, ","); jb_key(w->jb, "kill_pending"); jb_bool(w->jb, in->kill_pending);
    if (XTC_FIELD_OK(in, mask_deferred)) {
        jb_raw(w->jb, ","); jb_key(w->jb, "mask_depth"); jb_int(w->jb, in->mask_depth);
        jb_raw(w->jb, ","); jb_key(w->jb, "kill_deferred"); jb_bool(w->jb, in->mask_deferred);
    }
    if (XTC_FIELD_OK(in, crit_depth)) {
        jb_raw(w->jb, ","); jb_key(w->jb, "crit_depth"); jb_int(w->jb, in->crit_depth);
    }
    jb_raw(w->jb, ","); jb_key(w->jb, "mailbox"); jb_raw(w->jb, "{");
    jb_key(w->jb, "depth"); jb_int(w->jb, (long long)in->mbox_len);
    jb_raw(w->jb, ","); jb_key(w->jb, "peak"); jb_int(w->jb, (long long)in->mbox_peak);
    jb_raw(w->jb, ","); jb_key(w->jb, "cap"); jb_int(w->jb, (long long)in->mbox_cap);
    jb_raw(w->jb, ","); jb_key(w->jb, "saved"); jb_int(w->jb, (long long)in->mbox_saved);
    jb_raw(w->jb, ","); jb_key(w->jb, "received"); jb_int(w->jb, (long long)in->mbox_recv_total);
    jb_raw(w->jb, ","); jb_key(w->jb, "dropped"); jb_int(w->jb, (long long)in->mbox_drop_total);
    jb_raw(w->jb, "}}");
    return 0;
}

char *debug_procs_json(const ApiContext *ctx) {
    (void)ctx;
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "{\"procs\":[");
    ProcWalk w = { &jb, 0 };
    int n = xtc_inspect_procs(proc_cb, &w);
    jb_raw(&jb, "],"); jb_key(&jb, "count"); jb_int(&jb, n < 0 ? 0 : n);
    jb_raw(&jb, "}");
    return jb_finish(&jb);
}

typedef struct { JsonBuf *jb; int n; } LoopWalk;

static int loop_cb(const xtc_loop_info_t *in, void *user) {
    LoopWalk *w = (LoopWalk *)user;
    if (w->n++) jb_raw(w->jb, ",");
    jb_raw(w->jb, "{"); jb_key(w->jb, "loop_id"); jb_int(w->jb, in->loop_id);
    jb_raw(w->jb, ","); jb_key(w->jb, "procs"); jb_int(w->jb, in->n_procs);
    jb_raw(w->jb, ","); jb_key(w->jb, "tasks"); jb_int(w->jb, in->n_alive);
    jb_raw(w->jb, ","); jb_key(w->jb, "tasks_run"); jb_int(w->jb, (long long)in->tasks_run);
    jb_raw(w->jb, ","); jb_key(w->jb, "steals"); jb_int(w->jb, (long long)in->steals);
    jb_raw(w->jb, "}");
    return 0;
}

char *debug_loops_json(const ApiContext *ctx) {
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "{\"loops\":[");
    LoopWalk w = { &jb, 0 };
    (void)xtc_inspect_loops(loop_cb, &w);
    jb_raw(&jb, "],");
    jb_key(&jb, "libxtc"); jb_str(&jb, xtc_version_string());
    jb_raw(&jb, ","); jb_key(&jb, "io_backend"); jb_str(&jb, xtc_io_backend_name());
    jb_raw(&jb, ","); jb_key(&jb, "loop_stalls");
    jb_int(&jb, ctx && ctx->app ? (long long)xtc_loop_stall_count(xtc_app_loop(ctx->app)) : 0);
    xtc_runtime_info_t ri = XTC_RUNTIME_INFO_INIT;
    if (xtc_runtime_info(&ri) == XTC_OK) {
        jb_raw(&jb, ","); jb_key(&jb, "cpus"); jb_raw(&jb, "{");
        jb_key(&jb, "online"); jb_int(&jb, ri.n_cpus_online);
        jb_raw(&jb, ","); jb_key(&jb, "performance"); jb_int(&jb, ri.n_cpus_perf);
        jb_raw(&jb, ","); jb_key(&jb, "efficiency"); jb_int(&jb, ri.n_cpus_effic);
        jb_raw(&jb, ","); jb_key(&jb, "numa_nodes"); jb_int(&jb, ri.numa_nodes);
        jb_raw(&jb, "}");
    }
    if (ctx && ctx->cls_stream) {
        const xtc_exec_class_t cls[3] = { ctx->cls_stream, ctx->cls_request, ctx->cls_background };
        static const char *const names[3] = { "stream", "request", "background" };
        jb_raw(&jb, ","); jb_key(&jb, "classes"); jb_raw(&jb, "[");
        for (int i = 0; i < 3; i++) {
            if (i) jb_raw(&jb, ",");
            jb_raw(&jb, "{"); jb_key(&jb, "name"); jb_str(&jb, names[i]);
            jb_raw(&jb, ","); jb_key(&jb, "shares"); jb_int(&jb, xtc_exec_class_shares(cls[i]));
            jb_raw(&jb, ","); jb_key(&jb, "latency_ns"); jb_int(&jb, (long long)xtc_exec_class_latency(cls[i]));
            jb_raw(&jb, ","); jb_key(&jb, "runs"); jb_int(&jb, (long long)xtc_exec_class_runs(cls[i]));
            jb_raw(&jb, "}");
        }
        jb_raw(&jb, "]");
    }
    jb_raw(&jb, ","); jb_key(&jb, "tail"); jb_raw(&jb, "{");
    jb_key(&jb, "records"); jb_int(&jb, (long long)xtc_tail_count());
    jb_raw(&jb, ","); jb_key(&jb, "overwritten"); jb_int(&jb, (long long)xtc_tail_dropped());
    jb_raw(&jb, "}}");
    return jb_finish(&jb);
}

/* Runs writer(fd) into an unlinked temporary file and reads it back: both
 * libxtc dumps write to a file descriptor. Blocking I/O: pool only. */
static int capture(int (*writer)(int fd), char **out, size_t *len) {
    const char *dir = getenv("TMPDIR");
    char path[4096];
    snprintf(path, sizeof(path), "%s/davros-debug-XXXXXX", dir && *dir ? dir : "/tmp");
    int fd = mkstemp(path);
    if (fd < 0) return -1;
    (void)unlink(path);
    int rc = writer(fd);
    off_t end = lseek(fd, 0, SEEK_END);
    char *buf = (rc == 0 && end >= 0) ? (char *)malloc((size_t)end + 1) : NULL;
    size_t got = 0;
    if (buf && lseek(fd, 0, SEEK_SET) == 0) {
        while (got < (size_t)end) {
            ssize_t r = read(fd, buf + got, (size_t)end - got);
            if (r <= 0) break;
            got += (size_t)r;
        }
    }
    close(fd);
    if (!buf || got != (size_t)end) { free(buf); return -1; }
    buf[got] = '\0';
    *out = buf;
    *len = got;
    return 0;
}

static int write_dial9(int fd) { return xtc_tail_dump_dial9(fd) == XTC_OK ? 0 : -1; }
static int write_dump(int fd) { xtc_dump(fd); return 0; }

int debug_tail_dial9(char **out, size_t *len) { return capture(write_dial9, out, len); }
int debug_dump_text(char **out, size_t *len) { return capture(write_dump, out, len); }

/* <state dir>/traces: $DAVROS_STATE_DIR, else $XDG_DATA_HOME/davros, else
 * ~/.local/share/davros (where davros keeps downloaded models). */
int debug_traces_dir(char *buf, size_t cap) {
    const char *d = getenv("DAVROS_STATE_DIR"), *x = getenv("XDG_DATA_HOME"), *h = getenv("HOME");
    int n;
    if (d && *d) n = snprintf(buf, cap, "%s/traces", d);
    else if (x && *x) n = snprintf(buf, cap, "%s/davros/traces", x);
    else if (h && *h) n = snprintf(buf, cap, "%s/.local/share/davros/traces", h);
    else return -1;
    return (n < 0 || (size_t)n >= cap) ? -1 : 0;
}

static int g_tail_on;   /* set before the app runs; read at shutdown or on a hang */

static void mkdirs(const char *dir) {
    char tmp[1024];
    snprintf(tmp, sizeof(tmp), "%s", dir);
    for (char *p = tmp + 1; *p; p++) {
        if (*p != '/') continue;
        *p = '\0';
        (void)mkdir(tmp, 0700);
        *p = '/';
    }
    (void)mkdir(tmp, 0700);
}

/* Trace segments kept in the traces directory: the newest DEBUG_TRACES_KEEP
 * (each up to about 1 MB). libxtc leaves rotation to the caller
 * (xtc_tail.h). */
#define DEBUG_TRACES_KEEP 8

static int is_segment(const char *name) {
    size_t n = strlen(name);
    return strncmp(name, "xtc-tail-", 9) == 0 && n > 12 && strcmp(name + n - 3, ".d9") == 0;
}

/* Sets every segment to 0600 (libxtc creates them 0644: the umask decides
 * whether others can read scheduler events next to a 0600 config) and
 * removes all but the newest DEBUG_TRACES_KEEP by modification time. */
static void tidy_traces(const char *dir) {
    struct Seg { char name[96]; int64_t mtime; } segs[64];
    int n = 0;
    xtc_fs_dir_t *d = NULL;
    if (xtc_fs_dir_open(dir, &d) != XTC_OK) return;
    const char *name;
    char path[1024 + 256 + 2];
    while (xtc_fs_dir_next(d, &name) == XTC_OK && name) {
        if (!is_segment(name) || strlen(name) >= sizeof(segs[0].name)) continue;
        xtc_fs_stat_t st = XTC_FS_STAT_INIT;
        int w = snprintf(path, sizeof(path), "%s/%s", dir, name);
        if (w < 0 || (size_t)w >= sizeof(path) || xtc_fs_stat(path, &st) != XTC_OK) continue;
        (void)chmod(path, 0600);
        if (n < 64) {
            memcpy(segs[n].name, name, strlen(name) + 1);   /* length checked above */
            segs[n++].mtime = st.mtime_ns;
        }
    }
    xtc_fs_dir_close(d);
    /* Oldest first: at most 64 entries, so a plain insertion sort. */
    for (int i = 1; i < n; i++)
        for (int j = i; j > 0 && segs[j].mtime < segs[j - 1].mtime; j--) {
            struct Seg t = segs[j]; segs[j] = segs[j - 1]; segs[j - 1] = t;
        }
    for (int i = 0; i + DEBUG_TRACES_KEEP < n; i++) {
        int w = snprintf(path, sizeof(path), "%s/%s", dir, segs[i].name);
        if (w > 0 && (size_t)w < sizeof(path)) (void)unlink(path);
    }
}

int debug_tail_spill(const char *why) {
    if (!g_tail_on || xtc_tail_count() == 0) return 0;
    char dir[1024];
    if (debug_traces_dir(dir, sizeof(dir)) != 0) return -1;
    mkdirs(dir);
    int rc = xtc_tail_spill_dial9(dir);
    tidy_traces(dir);
    if (rc == XTC_OK)
        DLOG_INFO("[API] {}: scheduler trace ({} events, dial9) written to {}/xtc-tail-{}-*.d9",
                  why, xtc_tail_count(), dir, getpid());
    else
        DLOG_WARN("[API] {}: could not write the scheduler trace to {} ({})", why, dir, rc);
    return rc == XTC_OK ? 1 : -1;
}

int debug_tail_from_env(void) {
    if (xtc_tail_from_env() == 0) return 0;
    g_tail_on = 1;
    return 1;
}

/* The dial9 dump's and /debug/trace?id='s names of the APP kinds. */
static const char *const g_tail_kind[DV_TAIL_KINDS] = {
    NULL, "step", "request", "admit", "queued", "started", "pieces", "done", "rejected", "end"
};

/* The tail with `sources`, or XTC_TAIL_ENABLE's, plus APP; the kinds'
 * names; the message trace. */
static void tail_on(unsigned sources) {
    g_tail_on = 1;
    unsigned env = xtc_tail_from_env();
    (void)xtc_tail_enable((env ? env : sources) | XTC_TAIL_APP);
    for (unsigned k = 1; k < DV_TAIL_KINDS; k++) (void)xtc_tail_app_name(k, g_tail_kind[k]);
    (void)xtc_trace_enable(1);          /* causal message trace, /debug/trace */
}

void debug_tail_start(void) {
    tail_on(XTC_TAIL_SCHED | XTC_TAIL_MSG | XTC_TAIL_APP);
    (void)xtc_trace_causal_enable(1);   /* each fiber's recent park sites, in /debug/dump */
}

void debug_trace_requests_start(void) {
    tail_on(XTC_TAIL_APP);
}

uint64_t debug_request_key(const char *id) {
    uint64_t h = 0xcbf29ce484222325ULL;   /* FNV-1a */
    for (; id && *id; id++) h = (h ^ (unsigned char)*id) * 0x100000001b3ULL;
    return h;
}

static const char *trace_kind(int k) {
    switch (k) {
    case XTC_TRACE_SEND:  return "send";
    case XTC_TRACE_RECV:  return "recv";
    case XTC_TRACE_SPAWN: return "spawn";
    case XTC_TRACE_EXIT:  return "exit";
    default:              return "unknown";
    }
}

typedef struct { JsonBuf *jb; int n; } TraceWalk;

/* The name libxtc keeps for p: a live proc's spawn or child-spec name;
 * "thread" for a plain thread (a device worker: its registered name is in
 * /debug/tail's SPAWN record, as libxtc has no proc behind the pid); null
 * for a proc that has exited or has none. */
static void name_of(xtc_pid_t p, JsonBuf *jb) {
    xtc_proc_info_t in = XTC_PROC_INFO_INIT;
    if (xtc_pid_is_none(p) || p.loop_id == XTC_LOOP_FOREIGN) { jb_str(jb, "thread"); return; }
    jb_str(jb, xtc_proc_info(p, &in) == XTC_OK ? INFO_STR(&in, name) : NULL);
}

static int trace_cb(const xtc_trace_rec_t *r, void *user) {
    TraceWalk *w = (TraceWalk *)user;
    char a[64], b[64];
    pid_str(r->self, a, sizeof(a));
    pid_str(r->peer, b, sizeof(b));
    if (w->n++) jb_raw(w->jb, ",");
    jb_raw(w->jb, "{"); jb_key(w->jb, "hlc"); jb_int(w->jb, (long long)r->hlc);
    if (r->kind == XTC_TRACE_RECV) { jb_raw(w->jb, ","); jb_key(w->jb, "cause"); jb_int(w->jb, (long long)r->cause); }
    jb_raw(w->jb, ","); jb_key(w->jb, "kind"); jb_str(w->jb, trace_kind(r->kind));
    jb_raw(w->jb, ","); jb_key(w->jb, "self"); jb_str(w->jb, a);
    jb_raw(w->jb, ","); jb_key(w->jb, "self_name"); name_of(r->self, w->jb);
    jb_raw(w->jb, ","); jb_key(w->jb, "peer"); jb_str(w->jb, xtc_pid_is_none(r->peer) ? NULL : b);
    jb_raw(w->jb, ","); jb_key(w->jb, "peer_name"); name_of(r->peer, w->jb);
    jb_raw(w->jb, ","); jb_key(w->jb, "detail"); jb_int(w->jb, r->detail);
    jb_raw(w->jb, "}");
    return 0;
}

static const char *causal_kind(int k) {
    switch (k) {
    case XTC_CAUSAL_PARK_MAILBOX: return "park_mailbox";
    case XTC_CAUSAL_PARK_TIMER:   return "park_timer";
    case XTC_CAUSAL_PARK_FD:      return "park_fd";
    case XTC_CAUSAL_RESUME:       return "resume";
    default:                      return "unknown";
    }
}

typedef struct { JsonBuf *jb; int n; } CausalWalk;

static int causal_cb(const xtc_causal_rec_t *r, void *user) {
    CausalWalk *w = (CausalWalk *)user;
    if (w->n++) jb_raw(w->jb, ",");
    jb_raw(w->jb, "{"); jb_key(w->jb, "kind"); jb_str(w->jb, causal_kind(r->kind));
    jb_raw(w->jb, ","); jb_key(w->jb, "site"); jb_str(w->jb, r->site);
    jb_raw(w->jb, "}");
    return 0;
}

/* The per-fiber park/resume ring (xtc_trace_causal_dump) of every live proc,
 * with its name and label. */
typedef struct { JsonBuf *jb; int n; } CausalProcs;

static int causal_proc_cb(const xtc_proc_info_t *in, void *user) {
    CausalProcs *c = (CausalProcs *)user;
    char id[64];
    pid_str(in->pid, id, sizeof(id));
    if (c->n++) jb_raw(c->jb, ",");
    jb_raw(c->jb, "{"); jb_key(c->jb, "pid"); jb_str(c->jb, id);
    jb_raw(c->jb, ","); jb_key(c->jb, "name"); jb_str(c->jb, INFO_STR(in, name));
    jb_raw(c->jb, ","); jb_key(c->jb, "label"); jb_str(c->jb, INFO_STR(in, label));
    jb_raw(c->jb, ","); jb_key(c->jb, "chain"); jb_raw(c->jb, "[");
    CausalWalk w = { c->jb, 0 };
    (void)xtc_trace_causal_dump(in->pid, causal_cb, &w);   /* NOTFOUND if it just exited: empty */
    jb_raw(c->jb, "]}");
    return 0;
}

char *debug_trace_json(const ApiContext *ctx) {
    (void)ctx;
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "{\"events\":[");
    TraceWalk w = { &jb, 0 };
    (void)xtc_trace_dump(trace_cb, &w);
    jb_raw(&jb, "],"); jb_key(&jb, "causal"); jb_raw(&jb, "[");
    CausalProcs cp = { &jb, 0 };
    (void)xtc_inspect_procs(causal_proc_cb, &cp);
    jb_raw(&jb, "],"); jb_key(&jb, "note");
    jb_str(&jb, "HLC order. A plain thread's sends (a device worker's) are named thread");
    jb_raw(&jb, "}");
    return jb_finish(&jb);
}

/* /debug/trace?id=: one pass over the tail ring, oldest first. The newest
 * DV_TAIL_REQUEST with the id's key names the request proc and opens the
 * request; that proc's APP events follow until its DV_TAIL_END (or its next
 * request: a kept-alive connection serves several on one proc). Device
 * steps count while at least one of its choices is in the engine (between
 * a STARTED and its DONE). */
#define REQ_TRACE_STEPS_MAX 256   /* step records listed; all are counted */

typedef struct {
    uint64_t  key;
    xtc_pid_t pid;
    int       found, open, running, n_events, n_steps, status;
    int64_t   t0, t_end;
    long long step_rows;
    JsonBuf   events, steps;
} ReqWalk;

static void req_walk_reset(ReqWalk *w) {
    jb_free(&w->events);
    jb_free(&w->steps);
    jb_init(&w->events);
    jb_init(&w->steps);
    w->n_events = w->n_steps = w->running = 0;
    w->step_rows = 0;
    w->status = -1;
    w->t_end = INT64_MAX;
}

static void req_event(ReqWalk *w, const xtc_tail_rec_t *r) {
    if (w->n_events++) jb_raw(&w->events, ",");
    jb_raw(&w->events, "{"); jb_key(&w->events, "t_us");
    jb_int(&w->events, (long long)(((int64_t)r->ts_ns - w->t0) / 1000));
    jb_raw(&w->events, ","); jb_key(&w->events, "kind"); jb_str(&w->events, g_tail_kind[r->kind]);
    jb_raw(&w->events, ","); jb_key(&w->events, "detail"); jb_int(&w->events, (long long)r->detail);
    jb_raw(&w->events, "}");
}

static void req_step(ReqWalk *w, const xtc_tail_rec_t *r) {
    w->step_rows += (long long)r->detail;
    if (w->n_steps++ >= REQ_TRACE_STEPS_MAX) return;
    char tid[64];
    pid_str(r->pid, tid, sizeof(tid));
    if (w->n_steps > 1) jb_raw(&w->steps, ",");
    jb_raw(&w->steps, "{"); jb_key(&w->steps, "t_us");
    jb_int(&w->steps, (long long)(((int64_t)r->ts_ns - w->t0) / 1000));
    jb_raw(&w->steps, ","); jb_key(&w->steps, "rows"); jb_int(&w->steps, (long long)r->detail);
    jb_raw(&w->steps, ","); jb_key(&w->steps, "thread"); jb_str(&w->steps, tid);
    jb_raw(&w->steps, "}");
}

static int req_tail_cb(const xtc_tail_rec_t *r, void *user) {
    ReqWalk *w = (ReqWalk *)user;
    if (r->source != XTC_TAIL_APP || r->kind == 0 || r->kind >= DV_TAIL_KINDS) return 0;
    if (r->kind == DV_TAIL_REQUEST && r->detail == w->key) {
        req_walk_reset(w);
        w->found = w->open = 1;
        w->pid = r->pid;
        w->t0 = (int64_t)r->ts_ns;
    } else if (r->kind == DV_TAIL_STEP) {
        if (w->open && w->running > 0) req_step(w, r);
        return 0;
    } else if (!w->open || !xtc_pid_eq(r->pid, w->pid)) {
        return 0;
    } else if (r->kind == DV_TAIL_REQUEST) {   /* the proc's next request */
        w->open = 0;
        w->t_end = (int64_t)r->ts_ns;
        return 0;
    }
    req_event(w, r);
    if (r->kind == DV_TAIL_STARTED) w->running++;
    if (r->kind == DV_TAIL_DONE && w->running > 0) w->running--;
    if (r->kind == DV_TAIL_END) {
        w->open = 0;
        w->status = (int)r->detail;
        w->t_end = (int64_t)r->ts_ns;
    }
    return 0;
}

/* xtc_trace's sends and receives of the request proc within the request,
 * in HLC order (the HLC's high 48 bits are the same monotonic clock as the
 * tail's stamps, in microseconds). */
typedef struct { const ReqWalk *w; JsonBuf *jb; int n; } ReqMsgWalk;

static int req_msg_cb(const xtc_trace_rec_t *r, void *user) {
    ReqMsgWalk *m = (ReqMsgWalk *)user;
    int64_t t_us = (int64_t)(r->hlc >> 16);
    if (!xtc_pid_eq(r->self, m->w->pid) || t_us < m->w->t0 / 1000 || t_us > m->w->t_end / 1000)
        return 0;
    char b[64];
    pid_str(r->peer, b, sizeof(b));
    if (m->n++) jb_raw(m->jb, ",");
    jb_raw(m->jb, "{"); jb_key(m->jb, "hlc"); jb_int(m->jb, (long long)r->hlc);
    if (r->kind == XTC_TRACE_RECV) { jb_raw(m->jb, ","); jb_key(m->jb, "cause"); jb_int(m->jb, (long long)r->cause); }
    jb_raw(m->jb, ","); jb_key(m->jb, "t_us"); jb_int(m->jb, (long long)(t_us - m->w->t0 / 1000));
    jb_raw(m->jb, ","); jb_key(m->jb, "kind"); jb_str(m->jb, trace_kind(r->kind));
    jb_raw(m->jb, ","); jb_key(m->jb, "peer"); jb_str(m->jb, xtc_pid_is_none(r->peer) ? NULL : b);
    jb_raw(m->jb, ","); jb_key(m->jb, "peer_name"); name_of(r->peer, m->jb);
    jb_raw(m->jb, ","); jb_key(m->jb, "bytes"); jb_int(m->jb, r->detail);
    jb_raw(m->jb, "}");
    return 0;
}

char *debug_request_trace_json(const char *id, int *found) {
    ReqWalk w;
    memset(&w, 0, sizeof(w));
    jb_init(&w.events);
    jb_init(&w.steps);
    w.key = debug_request_key(id);
    w.status = -1;
    w.t_end = INT64_MAX;
    (void)xtc_tail_read(req_tail_cb, &w);
    *found = w.found;
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "{"); jb_key(&jb, "id"); jb_str(&jb, id);
    if (w.found) {
        char p[64];
        pid_str(w.pid, p, sizeof(p));
        char *ev = jb_finish(&w.events), *st = jb_finish(&w.steps);
        jb_raw(&jb, ","); jb_key(&jb, "pid"); jb_str(&jb, p);
        jb_raw(&jb, ","); jb_key(&jb, "complete"); jb_bool(&jb, w.status >= 0);
        jb_raw(&jb, ","); jb_key(&jb, "status");
        if (w.status >= 0) jb_int(&jb, w.status); else jb_raw(&jb, "null");
        jb_raw(&jb, ","); jb_key(&jb, "events"); jb_raw(&jb, "["); jb_raw(&jb, ev ? ev : "");
        jb_raw(&jb, "],"); jb_key(&jb, "steps"); jb_raw(&jb, "{");
        jb_key(&jb, "count"); jb_int(&jb, w.n_steps);
        jb_raw(&jb, ","); jb_key(&jb, "rows"); jb_int(&jb, w.step_rows);
        jb_raw(&jb, ","); jb_key(&jb, "list"); jb_raw(&jb, "["); jb_raw(&jb, st ? st : "");
        jb_raw(&jb, "]},"); jb_key(&jb, "messages"); jb_raw(&jb, "[");
        free(ev);
        free(st);
        ReqMsgWalk m = { &w, &jb, 0 };
        (void)xtc_trace_dump(req_msg_cb, &m);
        jb_raw(&jb, "]");
    } else {
        jb_free(&w.events);
        jb_free(&w.steps);
    }
    jb_raw(&jb, ","); jb_key(&jb, "overwritten"); jb_int(&jb, (long long)xtc_tail_dropped());
    jb_raw(&jb, "}");
    return jb_finish(&jb);
}

/* /debug/runtime: libxtc's host-tuning findings, each the advisor's sentence
 * in "tuning" and its probe, current and recommended values in "findings".
 * xtc_runtime_tuning_check_ex runs the probes on this thread and touches no
 * global state, so concurrent requests need no lock. */
typedef struct { JsonBuf *advice, *fields; int n; } TuningOut;

static int add_finding(const xtc_tuning_finding_t *f, void *user) {
    TuningOut *t = (TuningOut *)user;
    if (t->n++) { jb_raw(t->advice, ","); jb_raw(t->fields, ","); }
    jb_str(t->advice, f->advice ? f->advice : "");
    jb_raw(t->fields, "{"); jb_key(t->fields, "probe"); jb_str(t->fields, f->probe ? f->probe : "");
    jb_raw(t->fields, ","); jb_key(t->fields, "current"); jb_str(t->fields, f->current ? f->current : "");
    jb_raw(t->fields, ","); jb_key(t->fields, "recommended");
    jb_str(t->fields, f->recommended ? f->recommended : "");
    jb_raw(t->fields, "}");
    return 0;
}

char *debug_runtime_json(void) {
    JsonBuf jb, fields;
    jb_init(&jb);
    jb_init(&fields);
    jb_raw(&jb, "{\"tuning\":[");
    TuningOut t = { &jb, &fields, 0 };
    int captured = xtc_runtime_tuning_check_ex(add_finding, &t) >= 0;
    char *fj = jb_finish(&fields);
    jb_raw(&jb, "],"); jb_key(&jb, "findings"); jb_raw(&jb, "["); jb_raw(&jb, fj ? fj : ""); jb_raw(&jb, "]");
    free(fj);
    jb_raw(&jb, ","); jb_key(&jb, "count"); jb_int(&jb, t.n);
    jb_raw(&jb, ","); jb_key(&jb, "checked"); jb_bool(&jb, captured);
    jb_raw(&jb, ","); jb_key(&jb, "source");
    jb_str(&jb, "libxtc xtc_runtime_tuning_check_ex(): read-only host probes (CPU governor, intel_pstate, "
                "transparent hugepages, vm.swappiness, sched autogroup, io_uring under seccomp); "
                "an empty list means the host is tuned or the probes do not apply");
    jb_raw(&jb, ","); jb_key(&jb, "libxtc"); jb_str(&jb, xtc_version_string());
    jb_raw(&jb, "}");
    return jb_finish(&jb);
}
