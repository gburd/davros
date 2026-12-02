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

enum { FW_DIM = 4, FW_VOCAB = 8, FW_SEQ = 16, FW_MAX_SEEN = 64 };

/* A worker for layers 0-2 of a 2-layer model: answers INFO, and each FORWARD
 * at pos with x * 2 + pos. On its first connection it drops the socket when
 * the FORWARD at drop_at arrives, without answering. It then serves one more
 * connection (recording the positions and first inputs it sees), or with
 * never_back closes its listen socket and stops. */
typedef struct {
    int server_fd;
    int drop_at;
    int never_back;
    int seen_pos[FW_MAX_SEEN];
    float seen_x0[FW_MAX_SEEN];
    int n_seen;
} FakeWorker;

/* Serves one connection. Returns 1 when it dropped the socket at drop_at. */
static int fake_serve(FakeWorker *fw, int c, int drop_at) {
    float buf[FW_DIM + 1];
    for (;;) {
        RpcHeader h;
        if (rpc_recv(c, &h, buf, FW_DIM + 1) != TN_OK || h.type == RPC_BYE) return 0;
        if (h.type == RPC_INFO) {
            RpcInfo info = { 2, FW_DIM, FW_VOCAB, 0, 2, 0, 0, 0 };
            if (rpc_send(c, RPC_INFO, 0, &info, sizeof(info) / 4) != TN_OK) return 0;
            continue;
        }
        if (h.arg == drop_at) return 1;
        if (fw->n_seen < FW_MAX_SEEN) {
            fw->seen_pos[fw->n_seen] = h.arg;
            fw->seen_x0[fw->n_seen] = buf[0];
            fw->n_seen++;
        }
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
static int coordinator_setup(Coordinator *co, int port, int retry_s) {
    memset(co, 0, sizeof(*co));
    co->cfg.dim = FW_DIM;
    co->cfg.n_layers = 2;
    co->cfg.vocab_size = FW_VOCAB;
    co->cfg.seq_len = FW_SEQ;
    for (int i = 0; i < FW_VOCAB * FW_DIM; i++) co->table[i] = (float)(10 * (i / FW_DIM) + i % FW_DIM);
    co->w.embd_f32 = co->table;
    co->s.x = co->x;
    co->s.max_seq_len = FW_SEQ;
    sw_init(&co->s.sw, FW_SEQ, 0);
    char spec[64];
    snprintf(spec, sizeof(spec), "127.0.0.1:%d@0-2", port);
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
    TEST_SUMMARY();
}
