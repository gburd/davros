/*
 * distributed/dist_worker.c — see distributed/dist_worker.h.
 */
#include "distributed/dist_worker.h"
#include "core/log.h"
#include "distributed/tensor_rpc.h"
#include "api/conn_io.h"
#include "core/run_state.h"
#include "engine/device_worker.h"
#include "kv_cache/sliding_window.h"
#include "speculative/spec_scratch.h"
#include "transformer/forward.h"

#include <xtc.h>
#include <xtc_app.h>
#include <xtc_net.h>
#include <xtc_proc.h>

#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The drain at SIGINT/SIGTERM: a FORWARD in flight takes milliseconds. */
#define WORKER_DRAIN_NS (3LL * 1000 * 1000 * 1000)
#define WORKER_FORCE_NS (1LL * 1000 * 1000 * 1000)
enum { MSG_FORWARD = 'F', MSG_FORWARDED = 'f' };
/* Keepalive on a coordinator's connection: the first probe after 4 s of
 * silence, then one a second; 6 unanswered probes close it. libxtc sets
 * the timings where the OS has TCP_KEEPIDLE (Linux, FreeBSD, illumos);
 * elsewhere the OS default (2 h) applies and --client-timeout frees it. */
#define WORKER_KEEPIDLE_S  4
#define WORKER_KEEPINTVL_S 1
#define WORKER_KEEPCNT     6
#define WORKER_PEER_DEAD_S 10

/* One FORWARD, from a connection proc to the compute proc and back. The
 * buffer and the socket are the connection's: it touches neither until the
 * answer comes. The device thread writes the reply frame to the socket
 * itself, right after the layers: the coordinator's next token does not
 * wait for the completion's trip through the loop (a parked loop thread's
 * wake, about 100 us on EC2), only the connection's next read does. */
typedef struct {
    uint8_t   kind;      /* MSG_FORWARD, then MSG_FORWARDED in the reply */
    xtc_pid_t from;      /* the connection proc */
    int32_t   pos;       /* the first row's */
    int32_t   n;         /* rows of a FORWARD_ROWS; 0 for a FORWARD */
    int32_t   status;    /* reply: TernaryError of the reply frame's write */
    int       fd;        /* the coordinator's socket */
    int       timeout_s; /* --client-timeout, for that write */
    int       wire;      /* RpcWire of the reply (the coordinator's choice) */
    /* max(n, 1) * dim + 1 floats: the hidden states, then the pinned
     * length; the encoded reply after. */
    float    *x;
} ForwardMsg;

typedef struct {
    DistWorkerOpts  o;
    xtc_app_t      *app;
    int             listen_fd;
    xtc_atomic_pid_t compute;      /* the compute proc, none while it restarts */
    DeviceWorker   *device;        /* runs the layers; outlives compute restarts */
    atomic_int      serving;       /* a coordinator holds the worker */
    int             sw_pinned;     /* last pinned length (compute proc only) */
    ForwardMsg      job;           /* the FORWARD on the device (compute proc only) */
    /* FORWARD_ROWS: the batched pass's scratch for RPC_ROWS_MAX rows, and
     * its positions and states. rows_ok 0 when the model or the scratch
     * does not allow it (RpcInfo.caps then lacks RPC_CAP_ROWS). */
    int             rows_ok;
    SpecBatchScratch sb;
    int             rows_pos[RPC_ROWS_MAX];
    RunState       *rows_st[RPC_ROWS_MAX];
} Worker;

/* ── Compute: the layer range, on the device thread ───────────────────── */

/* A FORWARD_ROWS job: m->n rows from m->pos through the layer range in one
 * batched pass, encoded into m->x as the reply's payload (the row count,
 * then the rows). Returns the payload's words, or 0 after *e is set. */
static uint32_t run_rows(Worker *wk, ForwardMsg *m, TernaryError *e) {
    const DistWorkerOpts *o = &wk->o;
    const int dim = o->cfg->dim;
    for (int k = 0; k < m->n; k++) {
        wk->rows_pos[k] = m->pos + k;
        wk->rows_st[k] = o->s;
    }
    *e = transformer_forward_layers(NULL, m->x, wk->rows_pos, wk->rows_st, m->n, o->start,
                                    o->end, 0, NULL, o->cfg, o->w, &wk->sb, o->mc, o->tp, NULL);
    if (*e != TN_OK) return 0;
    /* The output is in sb.x, so m->x takes the encoded reply. */
    const RpcWire wire = (RpcWire)m->wire;
    const uint32_t words = rpc_wire_words(wire, dim);
    uint32_t k = (uint32_t)m->n;
    memcpy(m->x, &k, sizeof(k));
    for (int r = 0; r < m->n; r++)
        rpc_wire_encode(wire, wk->sb.x + (size_t)r * dim, dim, m->x + 1 + (size_t)r * words);
    return 1 + k * words;
}

static void run_layers(void *arg) {
    Worker *wk = (Worker *)arg;
    const DistWorkerOpts *o = &wk->o;
    ForwardMsg *m = &wk->job;
    const int rows = m->n > 0 ? m->n : 1;
    int pinned = (int)m->x[(size_t)rows * o->cfg->dim];
    if (m->pos == 0 || pinned != wk->sw_pinned) {
        sw_init(&o->s->sw, o->s->max_seq_len, pinned);
        wk->sw_pinned = pinned;
    }
    /* Off a fiber, conn_io waits with poll(2): the socket is non-blocking.
     * A layer that could not run answers with its error, not its output.
     * The reply's deadline starts once the layers have run: it times the
     * coordinator's reading, not this host's compute. */
    const RpcWire wire = (RpcWire)m->wire;
    TernaryError e = TN_OK;
    if (m->n > 0) {
        uint32_t words = run_rows(wk, m, &e);
        const int64_t dl = conn_deadline(m->timeout_s);
        m->status = e != TN_OK ? rpc_send_by(m->fd, RPC_ERROR, e, NULL, 0, dl)
                               : rpc_send_by(m->fd, RPC_FORWARD_ROWS, m->pos, m->x, words, dl);
        return;
    }
    memcpy(o->s->x, m->x, (size_t)o->cfg->dim * sizeof(float));
    for (int l = o->start; l < o->end && e == TN_OK; l++)
        e = transformer_layer_forward(o->s, o->w, o->cfg, o->mc, l, m->pos, o->tp);
    const int64_t dl = conn_deadline(m->timeout_s);
    if (e != TN_OK) {
        m->status = rpc_send_by(m->fd, RPC_ERROR, e, NULL, 0, dl);
    } else {
        rpc_wire_encode(wire, o->s->x, o->cfg->dim, m->x);   /* m->x is free once copied in */
        m->status = rpc_send_by(m->fd, RPC_FORWARD, m->pos, m->x,
                                rpc_wire_words(wire, o->cfg->dim), dl);
    }
}

/* Owns the RunState. Takes one FORWARD at a time (a coordinator sends one
 * at a time, and only one coordinator is served), runs it on the device
 * thread, and answers the connection proc. A shutdown message ends it once
 * the step in flight (if any) has been answered. */
static void compute_main(void *arg) {
    Worker *wk = (Worker *)arg;
    xtc_atomic_pid_store(&wk->compute, xtc_self());
    int stopping = 0;
    int running = 0;
    while (!stopping || running) {
        void *msg = NULL;
        size_t sz = 0;
        if (xtc_recv(&msg, &sz, -1) != XTC_OK) continue;
        const unsigned char *b = (const unsigned char *)msg;
        if (xtc_app_is_shutdown_msg(msg, sz)) {
            stopping = 1;
        } else if (sz == sizeof(DeviceDone) && b[0] == DEVICE_MSG_DONE) {
            running = 0;
            wk->job.kind = MSG_FORWARDED;   /* status: run_layers' reply write */
            (void)xtc_send(wk->job.from, &wk->job, sizeof(wk->job));
        } else if (sz == sizeof(ForwardMsg) && b[0] == MSG_FORWARD && !running && !stopping) {
            memcpy(&wk->job, msg, sizeof(wk->job));
            if (device_worker_submit(wk->device, run_layers, wk, xtc_self(), 0) == 0) {
                running = 1;
            } else {
                wk->job.kind = MSG_FORWARDED;
                wk->job.status = TN_ERR_THREAD_CREATE;
                (void)xtc_send(wk->job.from, &wk->job, sizeof(wk->job));
            }
        }
        xtc_free(msg);
    }
    xtc_atomic_pid_store(&wk->compute, XTC_PID_NONE);
}

/* ── A coordinator connection ─────────────────────────────────────────── */

typedef struct {
    Worker *wk;
    int     fd;
    float  *x;      /* frame_max words: the frame read, then a FORWARD's state as floats */
    float  *xd;     /* frame_max floats: a narrow FORWARD's decoded state, or decoded rows */
    int     wire;   /* RpcWire the coordinator asked for in INFO (f32 before one) */
} Conn;

/* Sends a FORWARD to the compute proc and waits for its answer, the only
 * message this proc gets. The wait has no timeout: the device thread may be
 * writing to this socket until the answer comes, so the connection must
 * not close it before. The answer always comes (a step cannot be stopped
 * and the compute proc ends only after answering its step); a forward
 * that reaches a compute proc already stopping is dropped, and the app's
 * drain then stops the loop with this proc parked. */
static TernaryError forward(Conn *c, int pos, int n, float *x) {
    xtc_pid_t to = xtc_atomic_pid_load(&c->wk->compute);
    ForwardMsg m = { MSG_FORWARD, xtc_self(), pos, n, 0, c->fd, c->wk->o.client_timeout_s,
                     c->wire, x };
    if (xtc_pid_is_none(to) || xtc_send(to, &m, sizeof(m)) != XTC_OK) return TN_ERR_THREAD_CREATE;
    for (;;) {
        void *msg = NULL;
        size_t sz = 0;
        if (xtc_recv(&msg, &sz, -1) != XTC_OK) continue;
        int ours = sz == sizeof(ForwardMsg) && ((const unsigned char *)msg)[0] == MSG_FORWARDED;
        TernaryError e = ours ? (TernaryError)((const ForwardMsg *)msg)->status : TN_OK;
        xtc_free(msg);
        if (ours) return e;
    }
}

/* Words a connection's frame buffer holds: a FORWARD_ROWS of RPC_ROWS_MAX
 * f32 rows when the worker takes them, else a FORWARD. */
static uint32_t frame_max(const Worker *wk) {
    const uint32_t dim = (uint32_t)wk->o.cfg->dim;
    return wk->rows_ok ? 2 + RPC_ROWS_MAX * dim : dim + 1;
}

/* Answers a frame this worker does not take with an ERROR the coordinator
 * reads as "refused". Returns serve_frame's result. */
static int refuse_frame(Conn *c, int64_t dl) {
    return rpc_send_by(c->fd, RPC_ERROR, TN_ERR_DIMENSION_MISMATCH, NULL, 0, dl) == TN_OK ? 0 : -1;
}

/* Runs the job and answers a never-started one (the compute proc gone)
 * itself; the device thread wrote every other reply. */
static int forward_and_answer(Conn *c, int pos, int n, float *x, int64_t dl) {
    TernaryError e = forward(c, pos, n, x);
    if (e == TN_ERR_THREAD_CREATE) {           /* never ran: no reply was written */
        DLOG_ERROR("[dist-worker] forward at position {} failed: {}", pos, tn_error_str(e));
        (void)rpc_send_by(c->fd, RPC_ERROR, e, NULL, 0, dl);
    }
    return e == TN_OK ? 0 : -1;
}

/* A FORWARD_ROWS frame in c->x: k, the k rows in the wire format, the
 * pinned length. The rows are decoded into c->xd, the pinned length after
 * them, which is what run_layers reads. */
static int serve_rows(Conn *c, const RpcHeader *h, int64_t dl) {
    const Config *cfg = c->wk->o.cfg;
    const int dim = cfg->dim;
    const RpcWire wire = (RpcWire)c->wire;
    const uint32_t words = rpc_wire_words(wire, dim);
    uint32_t k = 0;
    if (h->count >= 1) memcpy(&k, c->x, sizeof(k));
    if (!c->wk->rows_ok || k < 1 || k > RPC_ROWS_MAX || h->count != 2 + k * words ||
        h->arg < 0 || h->arg > cfg->seq_len - (int)k)
        return refuse_frame(c, dl);
    for (uint32_t r = 0; r < k; r++)
        rpc_wire_decode(wire, c->x + 1 + (size_t)r * words, dim, c->xd + (size_t)r * dim);
    c->xd[(size_t)k * dim] = c->x[1 + (size_t)k * words];
    return forward_and_answer(c, h->arg, (int)k, c->xd, dl);
}

/* One frame and its answer. Returns 0 to keep the connection, -1 to close it. */
static int serve_frame(Conn *c) {
    const DistWorkerOpts *o = &c->wk->o;
    const Config *cfg = o->cfg;
    int64_t dl = conn_deadline(o->client_timeout_s);
    RpcHeader h;
    if (rpc_recv_by(c->fd, &h, c->x, frame_max(c->wk), dl) != TN_OK) return -1;
    dl = conn_deadline(o->client_timeout_s);
    if (h.type == RPC_INFO) {
        /* The coordinator names its wire format in arg (0, f32, from one
         * before 2026-12-02); a format this worker cannot hold for the
         * model's width is not offered, so the coordinator refuses it. */
        int wire = 0;
        for (int f = RPC_WIRE_F16; f <= RPC_WIRE_Q8; f++)
            if (rpc_wire_words((RpcWire)f, cfg->dim)) wire |= RPC_WIRE_BIT(f);
        c->wire = h.arg > 0 && (wire & RPC_WIRE_BIT(h.arg)) ? h.arg : RPC_WIRE_F32;
        RpcInfo info = { cfg->n_layers, cfg->dim, cfg->vocab_size, o->start, o->end,
                         o->mc && o->mc->is_ssm ? 1 : 0, wire,
                         c->wk->rows_ok ? RPC_CAP_ROWS : 0 };
        return rpc_send_by(c->fd, RPC_INFO, 0, &info, sizeof(info) / 4, dl) == TN_OK ? 0 : -1;
    }
    if (h.type == RPC_FORWARD_ROWS) return serve_rows(c, &h, dl);
    if (h.type != RPC_FORWARD) return -1;   /* BYE or unknown */
    const uint32_t words = rpc_wire_words((RpcWire)c->wire, cfg->dim);
    if (h.count != words + 1 || h.arg < 0 || h.arg >= cfg->seq_len) return refuse_frame(c, dl);
    /* run_layers reads dim floats and then the pinned length: decode the
     * hidden state in place (f16 and q8 are no longer than f32), behind
     * the pinned word, which moves to its f32 slot. */
    if (c->wire != RPC_WIRE_F32) {
        const float pinned = c->x[words];
        rpc_wire_decode((RpcWire)c->wire, c->x, cfg->dim, c->xd);
        memcpy(c->x, c->xd, (size_t)cfg->dim * sizeof(float));
        c->x[cfg->dim] = pinned;
    }
    return forward_and_answer(c, h.arg, 0, c->x, dl);
}

/* Releases the connection, after a normal return or a contained fault. */
static void conn_exited(void *arg) {
    Conn *c = (Conn *)arg;
    xtc_net_close(c->fd);
    free(c->x);
    free(c->xd);
    atomic_store(&c->wk->serving, 0);
    free(c);
}

static void conn_main(void *arg) {
    Conn *c = (Conn *)arg;
    if (xtc_proc_at_exit(conn_exited, c) != XTC_OK) {
        conn_exited(c);
        return;
    }
    (void)xtc_proc_recovery_track_fd(c->fd);
    while (serve_frame(c) == 0) {}
    (void)xtc_proc_recovery_untrack_fd(c->fd);
}

/* ── Listener ─────────────────────────────────────────────────────────── */

/* A second coordinator while one is served: tell it and close. The frame is
 * 16 bytes into a fresh socket's empty send buffer, so it never waits. */
static void refuse(int fd) {
    (void)rpc_send_by(fd, RPC_ERROR, TN_ERR_BUSY, NULL, 0, conn_deadline(1));
    DLOG_WARN("[dist-worker] refused a second coordinator (one at a time)");
    xtc_net_close(fd);
}

static void accept_one(Worker *wk, int fd) {
    if (atomic_exchange(&wk->serving, 1)) { refuse(fd); return; }
    Conn *c = (Conn *)calloc(1, sizeof(*c));
    float *x = (float *)malloc((size_t)frame_max(wk) * sizeof(float));
    float *xd = (float *)malloc((size_t)frame_max(wk) * sizeof(float));
    xtc_proc_opts_t po = XTC_PROC_OPTS_INIT;
    po.name = "coordinator";
    xtc_pid_t pid;
    uint64_t ref;
    if (c && x && xd) {
        c->wk = wk;
        c->fd = fd;
        c->x = x;
        c->xd = xd;
        if (xtc_proc_spawn_monitor(xtc_app_loop(wk->app), conn_main, c, &po, &pid, &ref) == XTC_OK) return;
    }
    free(c);
    free(x);
    free(xd);
    xtc_net_close(fd);
    atomic_store(&wk->serving, 0);
}

/* Accepts coordinators until the shutdown message. A connection proc's DOWN
 * (it is monitored) only wakes the loop here. */
static void listener_main(void *arg) {
    Worker *wk = (Worker *)arg;
    for (;;) {
        void *msg = NULL;
        size_t sz = 0;
        while (xtc_recv(&msg, &sz, 0) == XTC_OK) {
            int stop = xtc_app_is_shutdown_msg(msg, sz);
            xtc_free(msg);
            if (stop) return;
        }
        int fd = -1;
        int rc = xtc_net_accept(wk->listen_fd, &fd);
        if (rc == XTC_E_AGAIN) {
            uint32_t rev = 0;
            (void)xtc_proc_wait_fd(wk->listen_fd, XTC_IO_READABLE, -1, &rev);
            continue;
        }
        if (rc != XTC_OK) {   /* EMFILE and friends: back off */
            (void)xtc_proc_sleep(10LL * 1000 * 1000);
            continue;
        }
        xtc_tcp_opts_t co = XTC_TCP_OPTS_INIT;   /* nodelay: one small frame each way per token */
        co.reuseaddr = 0;
        /* A coordinator whose host lost power sends no FIN: keepalive (and,
         * for an unacknowledged reply, the user timeout) closes its
         * connection in about WORKER_PEER_DEAD_S, so the slot frees for the
         * next one well inside its default --remote-retry-s, whatever
         * --client-timeout says. A coordinator that hangs on a live host
         * still answers keepalive; --client-timeout drops that one. Note
         * that the user timeout (Linux only) also drops a live coordinator
         * that stops reading its reply for WORKER_PEER_DEAD_S, once the
         * reply fills its receive window (a zero window). A FORWARD reply
         * (16 + 4 * dim bytes) fits a default socket buffer; a FORWARD_ROWS
         * reply may not, and the coordinator reads it only after it ran the
         * next chunk's layers below this range (dist_prefill.c's pipeline).
         * dist_prefill sizes each chunk to about DIST_CHUNK_BUDGET_S of
         * compute, well inside WORKER_PEER_DEAD_S, so the window reopens
         * in time. */
        co.keepalive = 1;
        co.keepidle_s = WORKER_KEEPIDLE_S;
        co.keepintvl_s = WORKER_KEEPINTVL_S;
        co.keepcnt = WORKER_KEEPCNT;
        co.user_timeout_ms = WORKER_PEER_DEAD_S * 1000;
        (void)xtc_net_apply_tcp_opts(fd, &co, NULL);
        accept_one(wk, fd);
    }
}

/* ── The app ──────────────────────────────────────────────────────────── */

static int start_app(Worker *wk) {
    xtc_app_opts_t ao = XTC_APP_OPTS_INIT;
    xtc_sup_opts_t so = XTC_SUP_OPTS_INIT;
    ao.name = "davros-worker";
    ao.no_tuning_check = 1;
    so.max_restarts = 5;
    so.period_ns = 60LL * 1000 * 1000 * 1000;
    ao.sup = &so;
    if (xtc_app_create(&ao, &wk->app) != XTC_OK) return -1;
    xtc_child_spec_t kids[2] = { XTC_CHILD_SPEC_INIT, XTC_CHILD_SPEC_INIT };
    kids[0].name = "compute";
    kids[0].fn = compute_main;
    kids[0].arg = wk;
    kids[0].policy = XTC_RESTART_TRANSIENT;
    kids[1].name = "listener";
    kids[1].fn = listener_main;
    kids[1].arg = wk;
    kids[1].policy = XTC_RESTART_TRANSIENT;
    if (xtc_app_start(wk->app, kids, 2) != XTC_OK ||
        xtc_app_drain_on_signal(wk->app, WORKER_DRAIN_NS, WORKER_FORCE_NS, NULL) != XTC_OK)
        return -1;
    device_worker_set_loop(wk->device, xtc_app_loop(wk->app));
    return 0;
}

TernaryError dist_worker_run(const DistWorkerOpts *o) {
    Worker wk;
    memset(&wk, 0, sizeof(wk));
    wk.o = *o;
    wk.sw_pinned = -1;
    xtc_tcp_opts_t to = XTC_TCP_OPTS_INIT;
    int rc = xtc_net_listen(XTC_NET_INET, o->loopback_only ? "127.0.0.1" : "0.0.0.0", o->port,
                            &to, &wk.listen_fd);
    if (rc != XTC_OK) {
        fprintf(stderr, "[dist-worker] cannot listen on port %d: %s\n", o->port, xtc_strerror(rc));
        return TN_ERR_SOCKET_BIND;
    }
    /* DAVROS_TEST_NO_ROWS: a worker from before FORWARD_ROWS, for the e2e
     * check that a coordinator still gets one-row frames through. */
    wk.rows_ok = transformer_rows_supported(o->w, o->mc) && !moe_is_recurrent(o->mc) &&
                 !getenv("DAVROS_TEST_NO_ROWS") &&
                 spec_batch_scratch_alloc(&wk.sb, o->cfg, RPC_ROWS_MAX) == TN_OK;
    wk.device = device_worker_start("rpc0");
    TernaryError e = TN_OK;
    if (!wk.device || start_app(&wk) != 0) {
        fprintf(stderr, "[dist-worker] could not start the worker's runtime\n");
        e = TN_ERR_THREAD_CREATE;
    } else {
        printf("[dist-worker] serving layers %d-%d on %s:%d\n", o->start, o->end,
               o->loopback_only ? "127.0.0.1" : "0.0.0.0", o->port);
        fflush(stdout);
        (void)xtc_app_run(wk.app);   /* until SIGINT/SIGTERM drains it */
    }
    /* As in api_server_stop: no completion fiber may reach a freed loop. */
    device_worker_set_loop(wk.device, NULL);
    if (wk.app) xtc_app_destroy(wk.app);
    device_worker_stop_join(wk.device);
    xtc_net_close(wk.listen_fd);
    spec_batch_scratch_free(&wk.sb);
    return e;
}
