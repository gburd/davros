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
#include "distributed/chunk_cost.h"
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
    /* Windows' SO_REUSEADDR binds a port another socket listens on: both
     * fake workers of a chain got one port, and the coordinator hung. */
    to.reuseaddr = 0;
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

enum { FW_DIM = 4, FW_VOCAB = 8, FW_SEQ = 96, FW_MAX_SEEN = 96 };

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
        /* In ms first: k * row_ms * 1e6 ns does not fit a 32-bit long (Windows) from 2.15 s. */
        const long ms = (long)k * fw->row_ms;
        struct timespec ts = { ms / 1000, (ms % 1000) * 1000000L };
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
/* More rows than three chunks can carry (4, then at most 4 times the last, then at most
 * RPC_ROWS_MAX): a prompt this long has a fourth chunk however the first three are sized. */
enum { PF_STOP_N = 4 + 16 + RPC_ROWS_MAX + 6 };

typedef struct {
    int chunks, first[8], n[8];
    int stop_after;   /* stop the call after this many chunks (0: never) */
} PfLog;

static int pf_done(void *ud, int first, int n, float *logits) {
    PfLog *l = (PfLog *)ud;
    (void)logits;
    if (l->chunks < 8) {
        l->first[l->chunks] = first;
        l->n[l->chunks] = n;
    }
    l->chunks++;
    return l->stop_after && l->chunks >= l->stop_after;
}

static int pf_tokens[PF_STOP_N];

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
     * that they come in order, cover the 70 rows, and start at 4. */
    int covered = 0, in_order = log.chunks >= 2 && log.chunks <= 8 && log.n[0] == 4;
    for (int c = 0; c < log.chunks && c < 8 && in_order; c++) {
        in_order = log.first[c] == covered && log.n[c] >= 1 && log.n[c] <= RPC_ROWS_MAX;
        covered += log.n[c];
    }
    TEST_ASSERT(in_order && covered == PF_N, "reported in order, 4 rows first, every row once");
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

/* One remote range: the first two chunks run alone, then the chunks are
 * pipelined, the next one sent before this one is reported. A caller that
 * stops after the second chunk leaves nothing in flight (both ran alone,
 * so each side has two sizes before the pipeline: review w8-api8c-3 F12);
 * one that stops after the third leaves the fourth's reply in flight, and
 * dist_prefill reads it before returning. Either way a one-row FORWARD
 * after it gets its own answer. The worker takes 50 ms a row, so the
 * third chunk holds about 2 s of rows (40), or more when a chunk before
 * it ran late; the prompt has PF_STOP_N rows, so a fourth is always left. */
static void test_rows_pipelined_stop(void) {
    for (int r = 0; r < PF_STOP_N; r++) pf_tokens[r] = (r * 3 + 1) % FW_VOCAB;
    for (int stop = 2; stop <= 3; stop++) {
        FakeWorker fw;
        pthread_t th;
        int port = fake_start(&fw, &th, 1, 0, 2, -1);
        fw.row_ms = 50;
        TEST_ASSERT(port > 0, "listen on a loopback port");
        if (port <= 0) return;
        Coordinator co;
        TEST_ASSERT_EQ(coordinator_setup(&co, port, 0), 0, "coordinator connects");
        PfLog log;
        memset(&log, 0, sizeof(log));
        log.stop_after = stop;
        TEST_ASSERT_EQ(dist_prefill(&co.dp, &co.s, pf_tokens, 0, PF_STOP_N, 0, pf_done, &log),
                       TN_OK, "the caller stops after a chunk");
        TEST_ASSERT_EQ(log.chunks, stop, "the chunks up to it reported");
        const int q = log.first[stop - 1] + log.n[stop - 1];   /* the next position to run */
        TEST_ASSERT_EQ(coordinator_step(&co, pf_tokens[q], q), TN_OK, "a one-row frame answers");
        TEST_ASSERT(co.x[0] == (float)(10 * pf_tokens[q]) * 2.0f + (float)q,
                    "with its own output");
        TEST_ASSERT_EQ(co.dp.failed, 0, "the plan is not failed");
        dist_plan_close(&co.dp);
        pthread_join(th, NULL);
        /* The chunks reported, the one in flight when the caller stopped
         * (none after the second), then position q again. */
        const int seen_ok = stop == 2 ? fw.n_seen == q + 1 : fw.n_seen >= q + 2;
        TEST_ASSERT(q < PF_STOP_N && seen_ok && fw.seen_pos[fw.n_seen - 1] == q,
                    stop == 2 ? "the worker saw the two chunks, then position q"
                              : "the worker saw the fourth chunk, then position q again");
    }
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

/* A slow worker (100 ms a row): the 4-row first chunk takes 0.4 s, so the
 * next ones hold about 2 s of rows (some 20), not 32 or 64; each wait on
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
    TEST_ASSERT(log.n[0] == 4 && max_k >= 12 && max_k <= 26,
                "after a 0.4 s first chunk, the next hold about 2 s of rows");
    dist_plan_close(&co.dp);
    pthread_join(th, NULL);
}

/* A simulated pipelined prefill (review w8-api8c-3 F6): hosts whose chunk
 * of k rows costs w + k * r seconds a side, the coordinator's lower layers
 * slow times slower on chunks [slow_at, slow_to) (slow_to 0: to the end). */
typedef struct {
    double lo_w, lo_r, up_w, up_r, far_w, far_r;
    int    slow_at, slow_to;
    double slow;
} SimHosts;

typedef struct {
    int    chunks, k[96];
    double secs;        /* the prefill's wall time, the pipeline overlapping the hosts */
    double frame_max;   /* the longest any host spent on one chunk (lower + upper, or the worker) */
} SimRun;

static double sim_lo(const SimHosts *h, int c, int k) {
    const double t = h->lo_w + k * h->lo_r;
    return c >= h->slow_at && (h->slow_to == 0 || c < h->slow_to) ? t * h->slow : t;
}

static void sim_frame(SimRun *r, double t) {
    if (t > r->frame_max) r->frame_max = t;
}

/* Feeds chunk_cost_next the points dist_prefill would, in its order: the
 * first two chunks alone (4 rows, then as sized; each side its point), the
 * third chunk's lower layers, then per step the next chunk's lower layers,
 * the current one's upper layers, and the worker's flight when the
 * coordinator waited for it. Uses the real sizing; only the hosts are
 * simulated. */
static void sim_prefill(const SimHosts *h, int n, SimRun *r) {
    ChunkCost lo, up, far_c;
    memset(&lo, 0, sizeof(lo));
    memset(&up, 0, sizeof(up));
    memset(&far_c, 0, sizeof(far_c));
    memset(r, 0, sizeof(*r));
    int rows = n < 4 ? n : 4, done = 0;
    double tl, tu, tf;
    while (r->chunks < 2 && done < n) {
        const int k = n - done < rows ? n - done : rows;
        done += k;
        tl = sim_lo(h, r->chunks, k);
        tu = h->up_w + k * h->up_r;
        tf = h->far_w + k * h->far_r;
        chunk_cost_add(&lo, k, tl);
        chunk_cost_add(&up, k, tu);
        chunk_cost_add(&far_c, k, tf);
        r->k[r->chunks++] = k;
        r->secs += tl + tu + tf;
        sim_frame(r, tl + tu);
        sim_frame(r, tf);
        rows = chunk_cost_next(&lo, &up, &far_c, k, RPC_ROWS_MAX);
    }
    if (done >= n) return;
    int cur = n - done < rows ? n - done : rows;
    done += cur;
    tl = sim_lo(h, r->chunks, cur);
    chunk_cost_add(&lo, cur, tl);
    r->secs += tl;
    r->k[r->chunks++] = cur;
    for (;;) {
        int next = done < n ? (n - done < rows ? n - done : rows) : 0;
        done += next;
        tl = next ? sim_lo(h, r->chunks, next) : 0.0;
        tf = h->far_w + cur * h->far_r;
        tu = h->up_w + cur * h->up_r;
        if (next) chunk_cost_add(&lo, next, tl);
        chunk_cost_add(&up, cur, tu);
        const double flight = tl > tf ? tl : tf;
        if (flight - tl > flight / 8.0) chunk_cost_add(&far_c, cur, flight);
        r->secs += flight + tu;
        sim_frame(r, tl + tu);
        sim_frame(r, tf);
        rows = chunk_cost_next(&lo, &up, &far_c, next ? next : cur, RPC_ROWS_MAX);
        if (!next || r->chunks >= 96) return;
        r->k[r->chunks++] = next;
        cur = next;
    }
}

/* The smallest chunk from the fourth on, the last (the remainder) left out. */
static int sim_min_k(const SimRun *r) {
    int m = RPC_ROWS_MAX;
    for (int c = 3; c + 1 < r->chunks; c++) m = r->k[c] < m ? r->k[c] : m;
    return m;
}

/* The cases of review w8-api8c-3 F6 (a one-thread 7B coordinator, the
 * worker fast): its lower layers' fit from the review's c7i times, g (1
 * row 3.06 s, 16 rows 6.62 s) and s (1.84 s, 3.92 s). Sizing by the
 * average cost per row ratchets both down to one row, no faster than
 * one-row frames. Here no chunk falls under 4 rows, the prompt runs in
 * under half the one-row time, and every host's frame stays inside
 * CHUNK_CAP_S; a weight-bound worker likewise. A light coordinator and a
 * slow worker (per-row bound) keep frames near the budget. One that slows
 * threefold mid-prompt shrinks back under the cap. */
static void test_rows_fixed_plus_per_row(void) {
    static const struct {
        const char *name;
        SimHosts    h;
        int         n;
        double      frame_cap;   /* every frame within this (0: CHUNK_CAP_S) */
        double      speedup;     /* at least this much faster than one-row frames */
    } c[] = {
        { "g: 7B coordinator, 65 rows", { 2.82, 0.237, 0.0, 0.0, 0.05, 0.004, 0, 0, 1.0 }, 65,
          0.0, 2.0 },
        { "s: 7B coordinator, 185 rows", { 1.70, 0.139, 0.0, 0.0, 0.05, 0.004, 0, 0, 1.0 }, 185,
          0.0, 2.0 },
        { "a weight-bound worker", { 0.01, 0.002, 0.0, 0.0, 2.50, 0.200, 0, 0, 1.0 }, 120,
          0.0, 2.0 },
        /* Per-row bound: rows cost what they cost, so the gain is the
         * pipeline's overlap and the round trips saved, not 2x. */
        { "a light coordinator", { 0.02, 0.100, 0.01, 0.010, 0.05, 0.004, 0, 0, 1.0 }, 190,
          CHUNK_BUDGET_S * 1.25, 1.2 },
        { "a slow worker", { 0.01, 0.002, 0.0, 0.0, 0.02, 0.100, 0, 0, 1.0 }, 190,
          CHUNK_BUDGET_S * 1.25, 1.2 },
        /* 4 rows take the whole budget, so a chunk of 4 asks for 4 again
         * and no slope is read: without a larger chunk the frames stay at
         * 4 rows (100 s). */
        { "a coordinator whose 4 rows fill the budget",
          { 1.90, 0.025, 0.0, 0.0, 0.05, 0.004, 0, 0, 1.0 }, 200, 0.0, 8.0 },
        /* Review w8-api8c-3 F12: the coordinator never waits for the
         * worker, so the worker's side is measured only before the
         * pipeline; from one chunk it capped every chunk at 2 rows. */
        { "both weight-bound, the coordinator slower",
          { 2.62, 0.220, 0.0, 0.0, 2.04, 0.171, 0, 0, 1.0 }, 65, 0.0, 5.0 },
    };
    for (size_t i = 0; i < sizeof(c) / sizeof(c[0]); i++) {
        SimRun r;
        sim_prefill(&c[i].h, c[i].n, &r);
        const SimHosts *h = &c[i].h;
        const double one_row =
            c[i].n * (h->lo_w + h->lo_r + h->up_w + h->up_r + h->far_w + h->far_r);
        const double cap = c[i].frame_cap > 0.0 ? c[i].frame_cap : CHUNK_CAP_S * 1.05;
        int sum = 0;
        for (int k = 0; k < r.chunks; k++) sum += r.k[k];
        printf("    %s: %d chunks, smallest %d, %.0f s (one-row %.0f s), longest frame %.2f s\n",
               c[i].name, r.chunks, sim_min_k(&r), r.secs, one_row, r.frame_max);
        TEST_ASSERT(sum == c[i].n, "every row in one chunk");
        TEST_ASSERT(sim_min_k(&r) >= 4, "no chunk shrinks under 4 rows");
        TEST_ASSERT(r.secs * c[i].speedup <= one_row, "the prompt faster than one-row frames");
        TEST_ASSERT(r.frame_max <= cap, "every frame inside its cap");
    }
    /* The coordinator slows threefold from chunk 6: the frames shrink back
     * under the cap within two chunks (the one in flight when it slowed
     * cannot be foreseen). */
    SimHosts d = { 0.30, 0.060, 0.0, 0.0, 0.05, 0.004, 6, 0, 3.0 };
    SimRun r;
    sim_prefill(&d, 400, &r);
    double late = 0.0;
    for (int k = 8; k + 1 < r.chunks; k++) {
        const double t = sim_lo(&d, k, r.k[k]);
        if (t > late) late = t;
    }
    printf("    slows mid-prompt: %d chunks, after it %d %d %d rows, then at most %.2f s\n",
           r.chunks, r.k[6], r.k[7], r.k[8], late);
    TEST_ASSERT(r.chunks > 9 && late <= CHUNK_CAP_S * 1.05,
                "a coordinator that slows: two chunks later every frame is inside the cap");
    /* A slow start (review w8-api8c-3 F11): g's lower layers twice as slow
     * for the first chunk only (a burst of other work), or four times for
     * the first six. The slope read from the slow chunks puts the sizes at
     * one row; once a one-row chunk fits, the next takes two, a slope is
     * read again, and the sizes grow back (without that, 61 of 62 chunks
     * at one row: 194 s and 248 s against one-row frames' 202 s). The slow
     * chunks' own frames pass the cap: they cannot be foreseen. A heavier
     * coordinator's one row takes 4.1 s, so scaling it to two rows (8.2 s)
     * passed the bump's 1.5 caps where one more row costs 0.29 s (review
     * w8-api8c-4 F13: 260 s against 269 s one-row). */
    static const struct {
        const char *name;
        SimHosts    h;
        int         n;
        double      speedup;
    } t[] = {
        { "g, its first chunk 2x slow", { 2.82, 0.237, 0.0, 0.0, 0.05, 0.004, 0, 1, 2.0 }, 65,
          3.0 },
        { "s, its first chunk 2x slow", { 1.70, 0.139, 0.0, 0.0, 0.05, 0.004, 0, 1, 2.0 }, 185,
          3.0 },
        { "g, its first 6 chunks 4x slow", { 2.82, 0.237, 0.0, 0.0, 0.05, 0.004, 0, 6, 4.0 },
          65, 1.5 },
        { "a heavier coordinator, its first chunk 2x slow",
          { 3.80, 0.290, 0.0, 0.0, 0.05, 0.004, 0, 1, 2.0 }, 65, 2.0 },
    };
    for (size_t i = 0; i < sizeof(t) / sizeof(t[0]); i++) {
        sim_prefill(&t[i].h, t[i].n, &r);
        const SimHosts *h = &t[i].h;
        const double one_row =
            t[i].n * (h->lo_w + h->lo_r + h->up_w + h->up_r + h->far_w + h->far_r);
        int ones = 0;
        for (int k = 0; k < r.chunks; k++) ones += r.k[k] == 1;
        printf("    %s: %d chunks, %d of 1 row, %.0f s (one-row %.0f s)\n", t[i].name,
               r.chunks, ones, r.secs, one_row);
        TEST_ASSERT(r.secs * t[i].speedup <= one_row,
                    "a slow start: the sizes grow back, faster than one-row frames");
    }
    /* A coordinator whose one weight pass takes 7.1 s: one row 7.4 s, two
     * 7.7 s. Once six one-row chunks leave its slope frozen, the bump to two
     * rows would pass 1.5 caps and is not taken, so no frame after the
     * first 4-row chunk passes them (the worker's 10 s TCP user timeout). */
    const SimHosts w = { 7.10, 0.300, 0.0, 0.0, 0.05, 0.004, 0, 0, 1.0 };
    sim_prefill(&w, 40, &r);
    double worst = 0.0;
    for (int k = 1; k < r.chunks; k++) {
        const double t = sim_lo(&w, k, r.k[k]);
        if (t > worst) worst = t;
    }
    printf("    a 7.1 s weight pass: %d chunks, then at most %.2f s\n", r.chunks, worst);
    TEST_ASSERT(r.chunks > 8 && worst <= 1.5 * CHUNK_CAP_S,
                "a bump never takes a frame past 1.5 caps");
    /* One fast chunk (e2e_remote_layers' slow coordinator under load: sizes
     * 6 6 9 25 7): rows cost 0.3 s, and 8 rows took 1.85 s beside 6 rows'
     * 1.8. Their slope, 0.025 s a row, sized the next chunk at 32 rows (9.6
     * s, near the worker's 10 s TCP user timeout). */
    ChunkCost lo;
    memset(&lo, 0, sizeof(lo));
    chunk_cost_add(&lo, 4, 1.2);
    for (int i = 0; i < CHUNK_COST_POINTS; i++) chunk_cost_add(&lo, 6, 1.8);
    chunk_cost_add(&lo, 8, 1.85);
    const ChunkCost none = { 0 };
    const int after = chunk_cost_next(&lo, &none, NULL, 8, RPC_ROWS_MAX);
    printf("    one fast chunk of 8 rows: then %d rows (%.1f s)\n", after, after * 0.3);
    TEST_ASSERT(after * 0.3 <= CHUNK_CAP_S, "one fast chunk does not size the next past the cap");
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
    RUN_TEST(test_rows_pipelined_stop);
    RUN_TEST(test_rows_after_busy);
    RUN_TEST(test_rows_sized_by_time);
    RUN_TEST(test_rows_fixed_plus_per_row);
    TEST_SUMMARY();
}
