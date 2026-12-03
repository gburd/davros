/*
 * tests/test_tensor_rpc.c — Phase 28: framed tensor transport (round trip over
 * a loopback socket, oversized payload rejected, bad magic rejected, a
 * receive that gives up at its deadline) and the layer-plan helpers
 * (dist_plan_parse validation, dist_plan_layers_by_ram), and the
 * coordinator's recovery: a fake worker drops the connection mid-run and the
 * coordinator reconnects and replays the recorded tokens, or (retry off, or
 * the worker never comes back) fails. The worker side listens and accepts
 * with xtc_net (distributed/dist_worker.c), as here.
 * Multi-threaded; part of TSAN_TESTS.
 */
#include "test_harness.h"
#include "distributed/tensor_rpc.h"
#include "distributed/dist_plan.h"
#include "api/conn_io.h"
#include "core/weights.h"
#include <xtc.h>
#include <xtc_net.h>
#include <math.h>
#include <pthread.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#if defined(_WIN32)
#include <winsock2.h>
#define poll WSAPoll
typedef WSAPOLLFD pollfd_t;
typedef SOCKET sock_t;
#else
#include <poll.h>
typedef struct pollfd pollfd_t;
typedef int sock_t;
#endif

/* Bind the first free port in a small range so parallel runs don't collide. */
static int listen_any(int *server_fd) {
    xtc_tcp_opts_t to = XTC_TCP_OPTS_INIT;
    for (int port = 39100 + (int)(getpid() % 400); port < 39900; port++)
        if (xtc_net_listen(XTC_NET_INET, "127.0.0.1", port, &to, server_fd) == XTC_OK) return port;
    return -1;
}

/* xtc_net's listen socket is non-blocking: wait for the connection. */
static int accept_one(int server_fd, int *c) {
    pollfd_t p = { (sock_t)server_fd, POLLIN, 0 };
    if (poll(&p, 1, 5000) != 1) return -1;
    return xtc_net_accept(server_fd, c) == XTC_OK ? 0 : -1;
}

typedef struct { int server_fd; int ok; } EchoArgs;

/* Echo server: replies to each FORWARD with the payload doubled; stops on BYE. */
static void *echo_thread(void *arg) {
    EchoArgs *a = (EchoArgs *)arg;
    int c = -1;
    if (accept_one(a->server_fd, &c) != 0) return NULL;
    float buf[64];
    for (;;) {
        RpcHeader h;
        if (rpc_recv(c, &h, buf, 64) != TN_OK) break;
        if (h.type == RPC_BYE) { a->ok = 1; break; }
        for (uint32_t i = 0; i < h.count; i++) buf[i] *= 2.0f;
        if (rpc_send(c, RPC_FORWARD, h.arg + 1, buf, h.count) != TN_OK) break;
    }
    rpc_close(c);
    return NULL;
}

static void test_round_trip(void) {
    EchoArgs a = { -1, 0 };
    int port = listen_any(&a.server_fd);
    TEST_ASSERT(port > 0, "listen on a loopback port");
    if (port <= 0) return;
    pthread_t th;
    pthread_create(&th, NULL, echo_thread, &a);

    int fd = -1;
    TEST_ASSERT_EQ(rpc_connect("127.0.0.1", port, &fd), TN_OK, "connect");
    float x[16], y[16];
    for (int i = 0; i < 16; i++) x[i] = (float)i - 3.5f;
    TEST_ASSERT_EQ(rpc_send(fd, RPC_FORWARD, 41, x, 16), TN_OK, "send frame");
    RpcHeader h;
    TEST_ASSERT_EQ(rpc_recv(fd, &h, y, 16), TN_OK, "recv frame");
    TEST_ASSERT_EQ((int)h.type, RPC_FORWARD, "reply type");
    TEST_ASSERT_EQ(h.arg, 42, "reply arg");
    TEST_ASSERT_EQ((int)h.count, 16, "reply count");
    int same = 1;
    for (int i = 0; i < 16; i++) if (y[i] != 2.0f * x[i]) same = 0;
    TEST_ASSERT(same, "payload round-trips bit-exactly");

    /* Reply larger than the caller's buffer must be refused, not overflow. */
    TEST_ASSERT_EQ(rpc_send(fd, RPC_FORWARD, 0, x, 16), TN_OK, "send second frame");
    TEST_ASSERT(rpc_recv(fd, &h, y, 8) != TN_OK, "oversized payload rejected");
    rpc_close(fd);
    pthread_join(th, NULL);
    xtc_net_close(a.server_fd);
}

typedef struct { int server_fd; } RawArgs;

/* Writes a header with the wrong magic. */
static void *bad_magic_thread(void *arg) {
    RawArgs *a = (RawArgs *)arg;
    int c = -1;
    if (accept_one(a->server_fd, &c) != 0) return NULL;
    RpcHeader h = { 0xDEADBEEFu, RPC_FORWARD, 0, 0 };
    (void)conn_write_all(c, &h, sizeof(h), 0);   /* a socket on Windows: not write() */
    rpc_close(c);
    return NULL;
}

static void test_bad_magic(void) {
    RawArgs a = { -1 };
    int port = listen_any(&a.server_fd);
    TEST_ASSERT(port > 0, "listen on a loopback port");
    if (port <= 0) return;
    pthread_t th;
    pthread_create(&th, NULL, bad_magic_thread, &a);
    int fd = -1;
    TEST_ASSERT_EQ(rpc_connect("127.0.0.1", port, &fd), TN_OK, "connect");
    RpcHeader h;
    float buf[4];
    TEST_ASSERT(rpc_recv(fd, &h, buf, 4) != TN_OK, "bad magic rejected");
    rpc_close(fd);
    pthread_join(th, NULL);
    xtc_net_close(a.server_fd);
}

/* A peer that connects and sends nothing: the worker's receive gives up at
 * its deadline (--client-timeout) instead of holding the worker for good. */
static void test_recv_deadline(void) {
    int srv = -1;
    int port = listen_any(&srv);
    TEST_ASSERT(port > 0, "listen on a loopback port");
    if (port <= 0) return;
    int fd = -1;
    TEST_ASSERT_EQ(rpc_connect("127.0.0.1", port, &fd), TN_OK, "connect");
    int c = -1;
    TEST_ASSERT_EQ(accept_one(srv, &c), 0, "accept");
    RpcHeader h;
    float buf[4];
    int64_t t0 = xtc_clock_mono();
    TernaryError e = rpc_recv_by(c, &h, buf, 4, t0 + 200LL * 1000 * 1000);
    int64_t ms = (xtc_clock_mono() - t0) / 1000000;
    TEST_ASSERT(e != TN_OK, "a silent peer: the receive fails");
    TEST_ASSERT(ms >= 150 && ms < 2000, "at its deadline (200 ms)");
    xtc_net_close(c);
    rpc_close(fd);
    xtc_net_close(srv);
}

static void test_plan_parse(void) {
    DistPlan dp;
    TEST_ASSERT_EQ(dist_plan_parse(&dp, "127.0.0.1:9101@15-30", 30), 0, "single node");
    TEST_ASSERT_EQ(dp.n, 1, "one node");
    TEST_ASSERT(strcmp(dp.nodes[0].host, "127.0.0.1") == 0, "host parsed");
    TEST_ASSERT_EQ(dp.nodes[0].port, 9101, "port parsed");
    TEST_ASSERT_EQ(dp.nodes[0].start, 15, "start parsed");
    TEST_ASSERT_EQ(dp.nodes[0].end, 30, "end parsed");
    TEST_ASSERT_EQ(dp.nodes[0].fd, -1, "not connected yet");

    TEST_ASSERT_EQ(dist_plan_parse(&dp, "a:1@0-4,b:2@8-12", 12), 0, "two nodes");
    TEST_ASSERT_EQ(dp.n, 2, "two nodes parsed");

    TEST_ASSERT_EQ(dist_plan_parse(&dp, "a:1@0-4,b:2@3-8", 12), -1, "overlap rejected");
    TEST_ASSERT_EQ(dist_plan_parse(&dp, "a:1@0-40", 12), -1, "range past n_layers rejected");
    TEST_ASSERT_EQ(dist_plan_parse(&dp, "a:1@5-5", 12), -1, "empty range rejected");
    TEST_ASSERT_EQ(dist_plan_parse(&dp, "a:0@0-4", 12), -1, "port 0 rejected");
    TEST_ASSERT_EQ(dist_plan_parse(&dp, "a@0-4", 12), -1, "missing port rejected");
    TEST_ASSERT_EQ(dist_plan_parse(&dp, "", 12), -1, "empty spec rejected");

    TEST_ASSERT(dist_plan_parse(&dp, "a:1@0-1,b:1@1-2", 2) == 0 &&
                dist_plan_node_starting_at(&dp, 1) == &dp.nodes[1] &&
                dist_plan_node_starting_at(&dp, 3) == NULL, "node lookup by start layer");
}

static void check_cover(const int *s, const int *e, int n, int n_layers, const char *msg) {
    int ok = s[0] == 0 && e[n - 1] == n_layers;
    for (int i = 0; i < n; i++) {
        if (e[i] <= s[i]) ok = 0;
        if (i > 0 && s[i] != e[i - 1]) ok = 0;
    }
    TEST_ASSERT(ok, msg);
}

static void test_layers_by_ram(void) {
    int s[4], e[4];
    long long eq[2] = { 8LL << 30, 8LL << 30 };
    dist_plan_layers_by_ram(30, eq, 2, s, e);
    check_cover(s, e, 2, 30, "equal RAM covers all layers");
    TEST_ASSERT_EQ(e[0], 15, "equal RAM splits in half");

    long long skew[2] = { 24LL << 30, 8LL << 30 };
    dist_plan_layers_by_ram(32, skew, 2, s, e);
    check_cover(s, e, 2, 32, "skewed RAM covers all layers");
    TEST_ASSERT_EQ(e[0], 24, "3:1 RAM gives 3/4 of the layers");

    long long tiny[4] = { 1LL << 40, 1, 1, 1 };
    dist_plan_layers_by_ram(4, tiny, 4, s, e);
    check_cover(s, e, 4, 4, "every node keeps at least one layer");

    long long unknown[3] = { 0, -1, 0 };
    dist_plan_layers_by_ram(9, unknown, 3, s, e);
    check_cover(s, e, 3, 9, "unknown RAM treated as average");
    TEST_ASSERT(e[0] == 3 && e[1] == 6, "unknown RAM splits evenly");
}

/* ── Recovery ─────────────────────────────────────────────────────────── */

enum { FW_DIM = 4, FW_VOCAB = 8, FW_SEQ = 80, FW_MAX_SEEN = 80 };

/* A worker for layers 0-2 of a 2-layer model: answers INFO, and each FORWARD
 * at pos with x * 2 + pos. On its first connection it drops the socket when
 * the FORWARD at drop_at arrives, without answering. It then serves one more
 * connection (recording the positions and first inputs it sees), or with
 * never_back closes its listen socket and stops. rows: 0 it takes one-row
 * frames only (a worker from before FORWARD_ROWS), 1 it answers each
 * FORWARD_ROWS row as a FORWARD, 2 it says it takes them but refuses each.
 * l1 > 0: it serves layers [l0, l1) instead. busy_first: its first
 * connection's INFO gets an ERROR Busy (a worker held by another
 * coordinator), and the second connection is served. */
typedef struct {
    int server_fd;
    int drop_at;
    int never_back;
    int busy_first;
    int row_ms;       /* each FORWARD_ROWS row costs this many ms (a slow worker) */
    int rows;
    int l0, l1;
    int seen_pos[FW_MAX_SEEN];
    float seen_x0[FW_MAX_SEEN];
    int n_seen;
} FakeWorker;

/* Serves one connection. Returns 1 when it dropped the socket at drop_at. */
static void fake_seen(FakeWorker *fw, int pos, float x0) {
    if (fw->n_seen >= FW_MAX_SEEN) return;
    fw->seen_pos[fw->n_seen] = pos;
    fw->seen_x0[fw->n_seen] = x0;
    fw->n_seen++;
}

/* A FORWARD_ROWS in buf: each row r at pos + r becomes x * 2 + pos + r.
 * Returns 0, 1 when it holds drop_at (dropped unanswered), -1 on an error. */
static int fake_rows(FakeWorker *fw, int c, const RpcHeader *h, float *buf) {
    if (fw->rows == 2) return rpc_send(c, RPC_ERROR, TN_ERR_DIMENSION_MISMATCH, NULL, 0) ? -1 : 0;
    uint32_t k = 0;
    memcpy(&k, buf, sizeof(k));
    if (fw->drop_at >= h->arg && fw->drop_at < h->arg + (int)k) return 1;
    if (fw->row_ms > 0) {
        struct timespec ts = { 0, (long)k * fw->row_ms * 1000000L };
        while (ts.tv_nsec >= 1000000000L) { ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
        nanosleep(&ts, NULL);
    }
    for (uint32_t r = 0; r < k; r++) {
        float *x = buf + 1 + r * FW_DIM;
        fake_seen(fw, h->arg + (int)r, x[0]);
        for (int i = 0; i < FW_DIM; i++) x[i] = x[i] * 2.0f + (float)(h->arg + (int)r);
    }
    return rpc_send(c, RPC_FORWARD_ROWS, h->arg, buf, 1 + k * FW_DIM) == TN_OK ? 0 : -1;
}

static int fake_serve(FakeWorker *fw, int c, int drop_at) {
    float buf[2 + RPC_ROWS_MAX * FW_DIM];
    for (;;) {
        RpcHeader h;
        if (rpc_recv(c, &h, buf, 2 + RPC_ROWS_MAX * FW_DIM) != TN_OK || h.type == RPC_BYE) return 0;
        if (h.type == RPC_INFO && fw->busy_first) {
            fw->busy_first = 0;
            (void)rpc_send(c, RPC_ERROR, TN_ERR_BUSY, NULL, 0);
            return 0;
        }
        if (h.type == RPC_INFO) {
            RpcInfo info = { 2, FW_DIM, FW_VOCAB, fw->l1 ? fw->l0 : 0, fw->l1 ? fw->l1 : 2, 0, 0,
                             fw->rows ? RPC_CAP_ROWS : 0 };
            if (rpc_send(c, RPC_INFO, 0, &info, sizeof(info) / 4) != TN_OK) return 0;
            continue;
        }
        if (h.type == RPC_FORWARD_ROWS) {
            int rc = fake_rows(fw, c, &h, buf);
            if (rc != 0) return rc > 0;
            continue;
        }
        if (h.arg == drop_at) return 1;
        fake_seen(fw, h.arg, buf[0]);
        for (int i = 0; i < FW_DIM; i++) buf[i] = buf[i] * 2.0f + (float)h.arg;
        if (rpc_send(c, RPC_FORWARD, h.arg, buf, FW_DIM) != TN_OK) return 0;
    }
}

static void *fake_worker_thread(void *arg) {
    FakeWorker *fw = (FakeWorker *)arg;
    int c = -1;
    if (accept_one(fw->server_fd, &c) != 0) return NULL;
    (void)fake_serve(fw, c, fw->drop_at);
    rpc_close(c);
    if (fw->never_back) {
        xtc_net_close(fw->server_fd);
        fw->server_fd = -1;
        return NULL;
    }
    fw->n_seen = 0;   /* from here on: what the second connection sees */
    if (accept_one(fw->server_fd, &c) != 0) return NULL;
    (void)fake_serve(fw, c, -1);
    rpc_close(c);
    return NULL;
}

typedef struct {
    Config cfg;
    TransformerWeights w;
    RunState s;
    DistPlan dp;
    float table[FW_VOCAB * FW_DIM];
    float x[FW_DIM];
} Coordinator;

/* A coordinator for the fake worker: embedding row t is { 10t, 10t+1, ... }. */
static int coordinator_setup_spec(Coordinator *co, const char *spec, int retry_s);

static int coordinator_setup(Coordinator *co, int port, int retry_s) {
    char spec[64];
    snprintf(spec, sizeof(spec), "127.0.0.1:%d@0-2", port);
    return coordinator_setup_spec(co, spec, retry_s);
}

static int coordinator_setup_spec(Coordinator *co, const char *spec, int retry_s) {
    memset(co, 0, sizeof(*co));
    co->cfg.dim = FW_DIM;
    co->cfg.n_layers = 2;
    co->cfg.vocab_size = FW_VOCAB;
    co->cfg.hidden_dim = FW_DIM;   /* dist_prefill's batched scratch */
    co->cfg.seq_len = FW_SEQ;
    for (int i = 0; i < FW_VOCAB * FW_DIM; i++) co->table[i] = (float)(10 * (i / FW_DIM) + i % FW_DIM);
    co->w.embd_f32 = co->table;
    co->s.x = co->x;
    co->s.max_seq_len = FW_SEQ;
    sw_init(&co->s.sw, FW_SEQ, 0);
    if (dist_plan_parse(&co->dp, spec, 2) != 0) return -1;
    co->dp.retry_s = retry_s;
    co->dp.startup_s = retry_s;
    return dist_plan_connect(&co->dp, &co->cfg, &co->w, NULL, NULL) == TN_OK ? 0 : -1;
}

/* What forward.c does for one position: embed, then the remote range. */
static TernaryError coordinator_step(Coordinator *co, int token, int pos) {
    memcpy(co->x, co->table + token * FW_DIM, sizeof(co->x));
    return dist_forward_remote(&co->dp, &co->dp.nodes[0], &co->s, token, pos);
}

static const int k_tokens[6] = { 3, 1, 4, 1, 5, 2 };

/* The worker drops the connection at position 3: the coordinator reconnects,
 * replays positions 0-3 with the recorded tokens, and every step's output is
 * what an uninterrupted run gives. */
static void test_recover_and_replay(void) {
    FakeWorker fw;
    memset(&fw, 0, sizeof(fw));
    fw.drop_at = 3;
    int port = listen_any(&fw.server_fd);
    TEST_ASSERT(port > 0, "listen on a loopback port");
    if (port <= 0) return;
    pthread_t th;
    pthread_create(&th, NULL, fake_worker_thread, &fw);
    Coordinator co;
    TEST_ASSERT_EQ(coordinator_setup(&co, port, 5), 0, "coordinator connects");
    int outputs_ok = 1;
    for (int pos = 0; pos < 6; pos++) {
        if (coordinator_step(&co, k_tokens[pos], pos) != TN_OK) outputs_ok = 0;
        for (int i = 0; i < FW_DIM; i++)
            if (co.x[i] != (float)(10 * k_tokens[pos] + i) * 2.0f + (float)pos) outputs_ok = 0;
    }
    TEST_ASSERT(outputs_ok, "every step answers as without the drop");
    TEST_ASSERT_EQ(co.dp.failed, 0, "the plan is not failed");
    dist_plan_close(&co.dp);
    pthread_join(th, NULL);
    TEST_ASSERT_EQ(fw.n_seen, 6, "the new connection sees positions 0-3 replayed, then 4-5");
    int replay_ok = fw.n_seen == 6;
    for (int k = 0; k < fw.n_seen && k < 6; k++)
        if (fw.seen_pos[k] != k || fw.seen_x0[k] != (float)(10 * k_tokens[k])) replay_ok = 0;
    TEST_ASSERT(replay_ok, "replayed in order, from the recorded tokens' embeddings");
    xtc_net_close(fw.server_fd);
}

/* --remote-retry-s 0: the first failure is final, as before recovery. */
static void test_recover_off(void) {
    FakeWorker fw;
    memset(&fw, 0, sizeof(fw));
    fw.drop_at = 1;
    fw.never_back = 1;
    int port = listen_any(&fw.server_fd);
    TEST_ASSERT(port > 0, "listen on a loopback port");
    if (port <= 0) return;
    pthread_t th;
    pthread_create(&th, NULL, fake_worker_thread, &fw);
    Coordinator co;
    TEST_ASSERT_EQ(coordinator_setup(&co, port, 0), 0, "coordinator connects");
    TEST_ASSERT_EQ(coordinator_step(&co, 3, 0), TN_OK, "position 0 answered");
    int64_t t0 = xtc_clock_mono();
    TEST_ASSERT(coordinator_step(&co, 1, 1) != TN_OK, "position 1 fails");
    TEST_ASSERT((xtc_clock_mono() - t0) / 1000000 < 500, "at once (no reconnect)");
    TEST_ASSERT_EQ(co.dp.failed, 1, "the plan is failed");
    TEST_ASSERT(coordinator_step(&co, 4, 2) != TN_OK, "and stays failed");
    dist_plan_close(&co.dp);
    pthread_join(th, NULL);
}

/* A worker that never comes back: the step fails after the retry window. */
static void test_never_back(void) {
    FakeWorker fw;
    memset(&fw, 0, sizeof(fw));
    fw.drop_at = 2;
    fw.never_back = 1;
    int port = listen_any(&fw.server_fd);
    TEST_ASSERT(port > 0, "listen on a loopback port");
    if (port <= 0) return;
    pthread_t th;
    pthread_create(&th, NULL, fake_worker_thread, &fw);
    Coordinator co;
    TEST_ASSERT_EQ(coordinator_setup(&co, port, 1), 0, "coordinator connects");
    TEST_ASSERT_EQ(coordinator_step(&co, 3, 0), TN_OK, "position 0 answered");
    TEST_ASSERT_EQ(coordinator_step(&co, 1, 1), TN_OK, "position 1 answered");
    int64_t t0 = xtc_clock_mono();
    TEST_ASSERT(coordinator_step(&co, 4, 2) != TN_OK, "position 2 fails");
    int64_t ms = (xtc_clock_mono() - t0) / 1000000;
    TEST_ASSERT(ms >= 900 && ms < 3000, "after the 1 s retry window");
    TEST_ASSERT_EQ(co.dp.failed, 1, "the plan is failed");
    dist_plan_close(&co.dp);
    pthread_join(th, NULL);
}

/* --remote-wire: each format's size, and how close its round trip comes.
 * f32 is exact; f16 keeps a relative error under 2^-11 for normal values;
 * q8 an absolute error under half a step (amax / 254) of each 32-block. */
static void test_wire_formats(void) {
    enum { N = 96 };
    float x[N], y[N];
    uint32_t buf[N];
    for (int i = 0; i < N; i++) x[i] = (float)((i * 37) % 101 - 50) * 0.173f + (i == 40 ? 9.5f : 0);
    TEST_ASSERT_EQ((int)rpc_wire_words(RPC_WIRE_F32, N), N, "f32: a word a value");
    TEST_ASSERT_EQ((int)rpc_wire_words(RPC_WIRE_F16, N), N / 2, "f16: half a word a value");
    TEST_ASSERT_EQ((int)rpc_wire_words(RPC_WIRE_Q8, N), N / 32 * 9, "q8: 9 words per 32 values");
    TEST_ASSERT_EQ((int)rpc_wire_words(RPC_WIRE_Q8, 33), 0, "q8 needs a multiple of 32");
    rpc_wire_encode(RPC_WIRE_F32, x, N, buf);
    rpc_wire_decode(RPC_WIRE_F32, buf, N, y);
    TEST_ASSERT(memcmp(x, y, sizeof(x)) == 0, "f32 round-trips bit-exactly");
    rpc_wire_encode(RPC_WIRE_F16, x, N, buf);
    rpc_wire_decode(RPC_WIRE_F16, buf, N, y);
    int ok = 1;
    for (int i = 0; i < N; i++) ok &= fabsf(y[i] - x[i]) <= fabsf(x[i]) / 2048.0f;
    TEST_ASSERT(ok, "f16 within 2^-11 of each value");
    rpc_wire_encode(RPC_WIRE_Q8, x, N, buf);
    rpc_wire_decode(RPC_WIRE_Q8, buf, N, y);
    ok = 1;
    for (int b = 0; b < N / 32; b++) {
        float amax = 0.0f;
        for (int k = 0; k < 32; k++) amax = fmaxf(amax, fabsf(x[b * 32 + k]));
        const float half_step = amax / 254.0f * 1.001f;
        for (int k = 0; k < 32; k++) ok &= fabsf(y[b * 32 + k] - x[b * 32 + k]) <= half_step;
    }
    TEST_ASSERT(ok, "q8 within half a step of each 32-block's scale");
    float z[32] = { 0 }, w[32];
    rpc_wire_encode(RPC_WIRE_Q8, z, 32, buf);
    rpc_wire_decode(RPC_WIRE_Q8, buf, 32, w);
    TEST_ASSERT(memcmp(z, w, sizeof(z)) == 0, "q8 of an all-zero block is zero");
}

/* ── FORWARD_ROWS (ROADMAP 3.13) ──────────────────────────────────────── */

enum { PF_N = 70 };   /* several frames: 16 rows, then as dist_prefill sizes them */

typedef struct {
    int chunks, first[8], n[8];
} PfLog;

static int pf_done(void *ud, int first, int n, float *logits) {
    PfLog *l = (PfLog *)ud;
    (void)logits;
    if (l->chunks < 8) {
        l->first[l->chunks] = first;
        l->n[l->chunks] = n;
    }
    l->chunks++;
    return 0;
}

static int pf_tokens[PF_N];

/* A fake worker for layers [l0, l1) on a fresh port, served on a thread.
 * drop_at -2: busy at the first connection (busy_first), then served.
 * Returns the port, or -1. */
static int fake_start(FakeWorker *fw, pthread_t *th, int rows, int l0, int l1, int drop_at) {
    memset(fw, 0, sizeof(*fw));
    fw->busy_first = drop_at == -2;
    fw->drop_at = fw->busy_first ? -1 : drop_at;
    fw->never_back = drop_at == -1;
    fw->rows = rows;
    fw->l0 = l0;
    fw->l1 = l1;
    int port = listen_any(&fw->server_fd);
    if (port > 0) pthread_create(th, NULL, fake_worker_thread, fw);
    return port;
}

/* Two workers in a chain (layers 0-1, then 1-2): dist_prefill sends the 70
 * prompt rows to each as FORWARD_ROWS frames, in order, and reports the
 * chunks in order. The second worker receives what the first answered,
 * row by row: (10 t) * 2 + pos for token t at pos. */
static void test_rows_prefill(void) {
    for (int r = 0; r < PF_N; r++) pf_tokens[r] = (r * 3 + 1) % FW_VOCAB;
    FakeWorker a, b;
    pthread_t ta, tb;
    int pa = fake_start(&a, &ta, 1, 0, 1, -1);
    int pb = fake_start(&b, &tb, 1, 1, 2, -1);
    TEST_ASSERT(pa > 0 && pb > 0, "two fake workers listen");
    if (pa <= 0 || pb <= 0) return;
    char spec[96];
    snprintf(spec, sizeof(spec), "127.0.0.1:%d@0-1,127.0.0.1:%d@1-2", pa, pb);
    Coordinator co;
    TEST_ASSERT_EQ(coordinator_setup_spec(&co, spec, 0), 0, "coordinator connects to both");
    PfLog log;
    memset(&log, 0, sizeof(log));
    TEST_ASSERT_EQ(dist_prefill(&co.dp, &co.s, pf_tokens, 0, PF_N, 0, pf_done, &log), TN_OK,
                   "70 rows through the chain");
    /* The chunks' sizes depend on how long each took (chunk_resize): check
     * that they come in order, cover the 70 rows, and start at 16. */
    int covered = 0, in_order = log.chunks >= 2 && log.chunks <= 8 && log.n[0] == 16;
    for (int c = 0; c < log.chunks && c < 8 && in_order; c++) {
        in_order = log.first[c] == covered && log.n[c] >= 1 && log.n[c] <= RPC_ROWS_MAX;
        covered += log.n[c];
    }
    TEST_ASSERT(in_order && covered == PF_N, "reported in order, 16 rows first, every row once");
    dist_plan_close(&co.dp);
    pthread_join(ta, NULL);
    pthread_join(tb, NULL);
    int a_ok = a.n_seen == PF_N, b_ok = b.n_seen == PF_N;
    for (int r = 0; r < PF_N && a_ok && b_ok; r++) {
        float x0 = (float)(10 * pf_tokens[r]);
        if (a.seen_pos[r] != r || a.seen_x0[r] != x0) a_ok = 0;
        if (b.seen_pos[r] != r || b.seen_x0[r] != x0 * 2.0f + (float)r) b_ok = 0;
    }
    TEST_ASSERT(a_ok, "the first worker gets each row's embedding at its position");
    TEST_ASSERT(b_ok, "the second gets the first's answer for each row, in order");
}

/* A worker without RPC_CAP_ROWS gets no FORWARD_ROWS; one that says it
 * takes them but refuses the frame keeps its connection and gets one-row
 * frames from then on. */
static void test_rows_fallback(void) {
    for (int r = 0; r < PF_N; r++) pf_tokens[r] = (r * 3 + 1) % FW_VOCAB;
    for (int rows = 0; rows <= 2; rows += 2) {
        FakeWorker fw;
        pthread_t th;
        int port = fake_start(&fw, &th, rows, 0, 2, -1);
        TEST_ASSERT(port > 0, "listen on a loopback port");
        if (port <= 0) return;
        Coordinator co;
        TEST_ASSERT_EQ(coordinator_setup(&co, port, 0), 0, "coordinator connects");
        PfLog log;
        memset(&log, 0, sizeof(log));
        TernaryError e = dist_prefill(&co.dp, &co.s, pf_tokens, 0, PF_N, 0, pf_done, &log);
        TEST_ASSERT_EQ(e, rows ? TN_ERR_DIMENSION_MISMATCH : TN_ERR_UNSUPPORTED,
                       rows ? "a refused frame: the worker's error" : "no caps bit: UNSUPPORTED");
        TEST_ASSERT_EQ(log.chunks, 0, "no chunk reported");
        TEST_ASSERT_EQ(dist_prefill(&co.dp, &co.s, pf_tokens, 0, PF_N, 0, pf_done, &log),
                       TN_ERR_UNSUPPORTED, "and no FORWARD_ROWS after it");
        TEST_ASSERT_EQ(coordinator_step(&co, pf_tokens[0], 0), TN_OK, "a one-row frame answers");
        TEST_ASSERT(co.x[0] == (float)(10 * pf_tokens[0]) * 2.0f, "with the right output");
        TEST_ASSERT_EQ(co.dp.failed, 0, "the plan is not failed");
        dist_plan_close(&co.dp);
        pthread_join(th, NULL);
    }
}

/* A worker lost in the frame that holds row 66: dist_prefill reports the
 * chunks before it and fails; the next step reconnects and replays through
 * them, one row a frame, as a FORWARD's failure does. */
static void test_rows_drop(void) {
    for (int r = 0; r < PF_N; r++) pf_tokens[r] = (r * 3 + 1) % FW_VOCAB;
    FakeWorker fw;
    pthread_t th;
    int port = fake_start(&fw, &th, 1, 0, 2, 66);
    TEST_ASSERT(port > 0, "listen on a loopback port");
    if (port <= 0) return;
    Coordinator co;
    TEST_ASSERT_EQ(coordinator_setup(&co, port, 5), 0, "coordinator connects");
    PfLog log;
    memset(&log, 0, sizeof(log));
    TEST_ASSERT(dist_prefill(&co.dp, &co.s, pf_tokens, 0, PF_N, 0, pf_done, &log) != TN_OK,
                "the frame with row 66 fails");
    int done_rows = 0;
    for (int c = 0; c < log.chunks && c < 8; c++) done_rows += log.n[c];
    TEST_ASSERT(log.chunks >= 1 && done_rows <= 66, "the chunks before it were reported");
    TEST_ASSERT_EQ(co.dp.failed, 0, "the plan is not failed");
    const int q = done_rows;   /* the next position the session runs */
    TEST_ASSERT_EQ(coordinator_step(&co, pf_tokens[q], q), TN_OK, "the next position recovers");
    TEST_ASSERT(co.x[0] == (float)(10 * pf_tokens[q]) * 2.0f + (float)q, "with the right output");
    dist_plan_close(&co.dp);
    pthread_join(th, NULL);
    int replay_ok = fw.n_seen == q + 1;
    for (int r = 0; r < fw.n_seen && replay_ok; r++)
        if (fw.seen_pos[r] != r || fw.seen_x0[r] != (float)(10 * pf_tokens[r])) replay_ok = 0;
    TEST_ASSERT(replay_ok, "the new connection sees positions 0 to the next one replayed in order");
    xtc_net_close(fw.server_fd);
}

/* A worker that is busy at the first handshake (another coordinator held
 * it) and serves the retry: the plan keeps FORWARD_ROWS, so the prompt
 * goes by frames (a refused handshake once cleared rows for the run). */
static void test_rows_after_busy(void) {
    for (int r = 0; r < PF_N; r++) pf_tokens[r] = (r * 3 + 1) % FW_VOCAB;
    FakeWorker fw;
    pthread_t th;
    int port = fake_start(&fw, &th, 1, 0, 2, -2);
    TEST_ASSERT(port > 0, "listen on a loopback port");
    if (port <= 0) return;
    Coordinator co;
    TEST_ASSERT_EQ(coordinator_setup(&co, port, 5), 0, "coordinator connects after one Busy");
    TEST_ASSERT_EQ(co.dp.nodes[0].rows, 1, "rows stay on");
    PfLog log;
    memset(&log, 0, sizeof(log));
    TEST_ASSERT_EQ(dist_prefill(&co.dp, &co.s, pf_tokens, 0, PF_N, 0, pf_done, &log), TN_OK,
                   "the prompt goes by frames");
    TEST_ASSERT(log.chunks >= 2, "in chunks");
    dist_plan_close(&co.dp);
    pthread_join(th, NULL);
}

/* A slow worker (100 ms a row): the 16-row first chunk takes 1.6 s, so
 * the next ones hold about 2 s of rows (some 20), not 32 or 64; each wait on
 * the worker stays near the budget however slow it is (review w8-api8c-1
 * F2). */
static void test_rows_sized_by_time(void) {
    for (int r = 0; r < PF_N; r++) pf_tokens[r] = (r * 3 + 1) % FW_VOCAB;
    FakeWorker fw;
    pthread_t th;
    int port = fake_start(&fw, &th, 1, 0, 2, -1);
    fw.row_ms = 100;
    TEST_ASSERT(port > 0, "listen on a loopback port");
    if (port <= 0) return;
    Coordinator co;
    TEST_ASSERT_EQ(coordinator_setup(&co, port, 0), 0, "coordinator connects");
    PfLog log;
    memset(&log, 0, sizeof(log));
    TEST_ASSERT_EQ(dist_prefill(&co.dp, &co.s, pf_tokens, 0, PF_N, 0, pf_done, &log), TN_OK,
                   "70 rows through a slow worker");
    int max_k = 0;
    for (int c = 1; c < log.chunks && c < 8; c++) max_k = log.n[c] > max_k ? log.n[c] : max_k;
    TEST_ASSERT(log.n[0] == 16 && max_k >= 12 && max_k <= 26,
                "after a 1.6 s first chunk, the next hold about 2 s of rows");
    dist_plan_close(&co.dp);
    pthread_join(th, NULL);
}

int main(void) {
    printf("=== Tensor RPC / Distributed Plan (Phase 28) Tests ===\n");
    RUN_TEST(test_wire_formats);
    RUN_TEST(test_round_trip);
    RUN_TEST(test_bad_magic);
    RUN_TEST(test_recv_deadline);
    RUN_TEST(test_plan_parse);
    RUN_TEST(test_layers_by_ram);
    RUN_TEST(test_recover_and_replay);
    RUN_TEST(test_recover_off);
    RUN_TEST(test_never_back);
    RUN_TEST(test_rows_prefill);
    RUN_TEST(test_rows_fallback);
    RUN_TEST(test_rows_drop);
    RUN_TEST(test_rows_after_busy);
    RUN_TEST(test_rows_sized_by_time);
    TEST_SUMMARY();
}
