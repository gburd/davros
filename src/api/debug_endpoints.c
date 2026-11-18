/*
 * api/debug_endpoints.c — see api/debug_endpoints.h.
 */
#include "api/debug_endpoints.h"
#include "api/json_write.h"

#include <xtc.h>
#include <xtc_app.h>
#include <xtc_dump.h>
#include <xtc_exec.h>
#include <xtc_fs.h>
#include <xtc_inspect.h>
#include <xtc_io.h>
#include <xtc_log.h>
#include <xtc_runtime.h>
#include <xtc_stats.h>
#include <xtc_tail.h>
#include <xtc_trace.h>

#include <pthread.h>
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

typedef struct { JsonBuf *jb; const ApiContext *ctx; int n; } ProcWalk;

static int proc_cb(const xtc_proc_info_t *in, void *user) {
    ProcWalk *w = (ProcWalk *)user;
    char id[64];
    pid_str(in->pid, id, sizeof(id));
    xtc_pid_t engine = xtc_atomic_pid_load(&w->ctx->engine.pid);
    xtc_pid_t listener = xtc_atomic_pid_load(&w->ctx->listener_pid);
    const char *role = xtc_pid_eq(in->pid, engine) ? "engine"
                     : xtc_pid_eq(in->pid, listener) ? "listener"
                     : xtc_pid_eq(in->pid, xtc_atomic_pid_load(&w->ctx->update.child.pid)) ? "update"
                     : xtc_pid_eq(in->pid, xtc_atomic_pid_load(&w->ctx->config_writer.child.pid)) ? "config"
                     : xtc_pid_eq(in->pid, xtc_atomic_pid_load(&w->ctx->engine.fence_waiter)) ? "gpu-fence" : NULL;
    if (w->n++) jb_raw(w->jb, ",");
    jb_raw(w->jb, "{"); jb_key(w->jb, "pid"); jb_str(w->jb, id);
    jb_raw(w->jb, ","); jb_key(w->jb, "role"); jb_str(w->jb, role);
    jb_raw(w->jb, ","); jb_key(w->jb, "state"); jb_str(w->jb, run_state_name(in->run_state));
    jb_raw(w->jb, ","); jb_key(w->jb, "parked_on");
    jb_str(w->jb, in->run_state == XTC_PROC_PARKED ? park_name(in->park_reason) : NULL);
    jb_raw(w->jb, ","); jb_key(w->jb, "kill_pending"); jb_bool(w->jb, in->kill_pending);
    if (XTC_FIELD_OK(in, mask_deferred)) {
        jb_raw(w->jb, ","); jb_key(w->jb, "mask_depth"); jb_int(w->jb, in->mask_depth);
        jb_raw(w->jb, ","); jb_key(w->jb, "kill_deferred"); jb_bool(w->jb, in->mask_deferred);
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
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "{\"procs\":[");
    ProcWalk w = { &jb, ctx, 0 };
    int n = xtc_inspect_procs(proc_cb, &w);
    jb_raw(&jb, "],"); jb_key(&jb, "count"); jb_int(&jb, n < 0 ? 0 : n);
    jb_raw(&jb, ","); jb_key(&jb, "note");
    jb_str(&jb, "request procs carry no name: libxtc does not keep xtc_proc_opts_t.name yet");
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
        fprintf(stderr, "[API] %s: scheduler trace (%zu events, dial9) written to %s/xtc-tail-%ld-*.d9\n",
                why, xtc_tail_count(), dir, (long)getpid());
    else
        fprintf(stderr, "[API] %s: could not write the scheduler trace to %s (%d)\n", why, dir, rc);
    return rc == XTC_OK ? 1 : -1;
}

int debug_tail_from_env(void) {
    if (xtc_tail_from_env() == 0) return 0;
    g_tail_on = 1;
    return 1;
}

void debug_tail_start(void) {
    g_tail_on = 1;
    if (xtc_tail_from_env() == 0) (void)xtc_tail_enable(XTC_TAIL_SCHED | XTC_TAIL_MSG);
    (void)xtc_trace_enable(1);          /* causal message trace, /debug/trace */
    (void)xtc_trace_causal_enable(1);   /* each fiber's recent park sites, in /debug/dump */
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

typedef struct { JsonBuf *jb; const ApiContext *ctx; int n; } TraceWalk;

static void role_of(const ApiContext *ctx, xtc_pid_t p, JsonBuf *jb) {
    if (xtc_pid_is_none(p)) { jb_str(jb, "thread"); return; }   /* not a proc: the device worker */
    if (ctx && xtc_pid_eq(p, xtc_atomic_pid_load(&ctx->engine.pid))) { jb_str(jb, "engine"); return; }
    if (ctx && xtc_pid_eq(p, xtc_atomic_pid_load(&ctx->listener_pid))) { jb_str(jb, "listener"); return; }
    if (ctx && xtc_pid_eq(p, xtc_atomic_pid_load(&ctx->update.child.pid))) { jb_str(jb, "update"); return; }
    if (ctx && xtc_pid_eq(p, xtc_atomic_pid_load(&ctx->config_writer.child.pid))) { jb_str(jb, "config"); return; }
    if (ctx && xtc_pid_eq(p, xtc_atomic_pid_load(&ctx->engine.fence_waiter))) { jb_str(jb, "gpu-fence"); return; }
    jb_raw(jb, "null");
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
    jb_raw(w->jb, ","); jb_key(w->jb, "self_role"); role_of(w->ctx, r->self, w->jb);
    jb_raw(w->jb, ","); jb_key(w->jb, "peer"); jb_str(w->jb, xtc_pid_is_none(r->peer) ? NULL : b);
    jb_raw(w->jb, ","); jb_key(w->jb, "peer_role"); role_of(w->ctx, r->peer, w->jb);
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
 * labelled where davros knows the role. */
typedef struct { JsonBuf *jb; const ApiContext *ctx; int n; } CausalProcs;

static int causal_proc_cb(const xtc_proc_info_t *in, void *user) {
    CausalProcs *c = (CausalProcs *)user;
    char id[64];
    pid_str(in->pid, id, sizeof(id));
    if (c->n++) jb_raw(c->jb, ",");
    jb_raw(c->jb, "{"); jb_key(c->jb, "pid"); jb_str(c->jb, id);
    jb_raw(c->jb, ","); jb_key(c->jb, "role"); role_of(c->ctx, in->pid, c->jb);
    jb_raw(c->jb, ","); jb_key(c->jb, "chain"); jb_raw(c->jb, "[");
    CausalWalk w = { c->jb, 0 };
    (void)xtc_trace_causal_dump(in->pid, causal_cb, &w);   /* NOTFOUND if it just exited: empty */
    jb_raw(c->jb, "]}");
    return 0;
}

char *debug_trace_json(const ApiContext *ctx) {
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "{\"events\":[");
    TraceWalk w = { &jb, ctx, 0 };
    (void)xtc_trace_dump(trace_cb, &w);
    jb_raw(&jb, "],"); jb_key(&jb, "causal"); jb_raw(&jb, "[");
    CausalProcs cp = { &jb, ctx, 0 };
    (void)xtc_inspect_procs(causal_proc_cb, &cp);
    jb_raw(&jb, "],"); jb_key(&jb, "note");
    jb_str(&jb, "HLC order. Sends from the device worker thread carry no sender (peer null, "
                "role thread): libxtc gives non-proc threads no trace identity yet");
    jb_raw(&jb, "}");
    return jb_finish(&jb);
}

/* /debug/runtime. xtc_runtime_tuning_check() returns nothing: each finding is one
 * XTC_LOG_INFO line to the process-wide default xtc_log (davros sets none,
 * so libxtc's lines are normally dropped). The capture points the default at
 * a logger whose sink collects the lines, runs the check, puts the previous
 * default back and drains (/tmp/libxtc-reports/14). The logger is created
 * once and never freed: a thread that loaded the default pointer during the
 * window may still be writing to it after the swap back. Lines such a thread
 * logs land here and are dropped by the "[tuning]" filter. */
static pthread_mutex_t g_tuning_mu = PTHREAD_MUTEX_INITIALIZER;
static xtc_log_t *g_tuning_log;

typedef struct { JsonBuf *jb; int n; } TuningOut;
static TuningOut *g_tuning_out;   /* under g_tuning_mu */

static int tuning_sink(void *user, xtc_log_level_t lvl, const char *buf, size_t len) {
    (void)user;
    (void)lvl;
    TuningOut *t = g_tuning_out;
    char line[1024];
    snprintf(line, sizeof(line), "%.*s", (int)len, buf);
    char *msg = strstr(line, "[tuning] ");
    if (!t || !msg) return 0;
    msg += 9;
    msg[strcspn(msg, "\n")] = '\0';
    if (t->n++) jb_raw(t->jb, ",");
    jb_str(t->jb, msg);
    return 0;
}

char *debug_runtime_json(void) {
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "{\"tuning\":[");
    TuningOut t = { &jb, 0 };
    int captured = 0;
    pthread_mutex_lock(&g_tuning_mu);
    if (!g_tuning_log) {
        xtc_log_opts_t lo = XTC_LOG_OPTS_INIT;
        lo.ring_size = 64;
        lo.record_max = 512;   /* the longest finding is about 240 bytes */
        lo.sink = tuning_sink;
        (void)xtc_log_create(&lo, &g_tuning_log);
    }
    if (g_tuning_log) {
        g_tuning_out = NULL;
        (void)xtc_log_drain(g_tuning_log);   /* strays from an earlier window */
        g_tuning_out = &t;
        xtc_log_t *prev = xtc_log_default();   /* xtc_log_set_default returns XTC_OK, not the old one */
        (void)xtc_log_set_default(g_tuning_log);
        xtc_runtime_tuning_check();
        (void)xtc_log_set_default(prev);
        (void)xtc_log_drain(g_tuning_log);
        g_tuning_out = NULL;
        captured = 1;
    }
    pthread_mutex_unlock(&g_tuning_mu);
    jb_raw(&jb, "],"); jb_key(&jb, "count"); jb_int(&jb, t.n);
    jb_raw(&jb, ","); jb_key(&jb, "checked"); jb_bool(&jb, captured);
    jb_raw(&jb, ","); jb_key(&jb, "source");
    jb_str(&jb, "libxtc xtc_runtime_tuning_check(): read-only host probes (CPU governor, intel_pstate, "
                "transparent hugepages, vm.swappiness, sched autogroup, io_uring under seccomp); "
                "an empty list means the host is tuned or the probes do not apply");
    jb_raw(&jb, ","); jb_key(&jb, "libxtc"); jb_str(&jb, xtc_version_string());
    jb_raw(&jb, "}");
    return jb_finish(&jb);
}
