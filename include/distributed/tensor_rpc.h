#ifndef TN_TENSOR_RPC_H
#define TN_TENSOR_RPC_H

/*
 * tensor_rpc.h — Phase 28.2: framed tensor transport over TCP.
 *
 * Frame = 16-byte little-endian header + payload:
 *   u32 magic 'DVT1' | u32 type | i32 arg | u32 count  then count floats.
 * Types: INFO (handshake: worker answers its model geometry + layer range),
 * FORWARD (arg = position, payload = hidden state + 1 float holding the
 * coordinator's sliding-window pinned length; reply = hidden state after the
 * worker's layers), ERROR (arg = TernaryError, no payload), BYE.
 * FORWARD's payload is f32 unless the coordinator asked for a narrower wire
 * format (--remote-wire, ROADMAP 3.13): then both directions carry the
 * hidden state as RPC_WIRE_F16 (dim halves) or RPC_WIRE_Q8 (per 32 values
 * an f32 scale and 32 int8, as Q8_0 with an f32 scale), packed in count
 * 32-bit words (rpc_wire_words), the request then one f32 word more for
 * the pinned length. The worker says which formats it decodes in
 * RpcInfo.wire (a bit per format; 0 from a worker before 2026-12-02, which
 * then takes f32 only), and the coordinator picks one in its INFO request's
 * arg.
 * FORWARD_ROWS (ROADMAP 3.13, 2026-12-03) carries k prompt rows at once:
 * arg = the first row's position (the rows are consecutive), payload = one
 * u32 word k (1..RPC_ROWS_MAX), the k hidden states in the wire format
 * (rpc_wire_words words each), then the pinned length as in FORWARD. The
 * worker runs them through its layers batched (each weight read once for
 * the k rows) and answers FORWARD_ROWS with k and the k rows. It takes them
 * when RpcInfo.caps has RPC_CAP_ROWS (0 from a worker before 2026-12-03,
 * which then gets one-row frames).
 * One request is outstanding per connection. The coordinator uses blocking
 * sockets (rpc_connect); the worker's are libxtc's non-blocking ones, read and
 * written with a deadline on a fiber (distributed/dist_worker.c).
 */

#include <stdint.h>
#include "core/error.h"

#define RPC_MAGIC 0x31545644u /* "DVT1" as little-endian bytes */

typedef enum {
    RPC_INFO    = 1,
    RPC_FORWARD = 2,
    RPC_ERROR   = 3,
    RPC_BYE     = 4,
    RPC_FORWARD_ROWS = 5
} RpcType;

typedef struct {
    uint32_t magic, type;
    int32_t  arg;
    uint32_t count;
} RpcHeader;

/* INFO payload (as floats would lose precision — sent as 8 int32 in place of floats).
 * wire: the RPC_WIRE_* formats the worker decodes beyond f32, a bit each.
 * caps: RPC_CAP_* bits. */
typedef struct {
    int32_t n_layers, dim, vocab_size, layer_start, layer_end, is_ssm, wire, caps;
} RpcInfo;

#define RPC_CAP_ROWS 1     /* takes FORWARD_ROWS */
#define RPC_ROWS_MAX 64    /* rows a FORWARD_ROWS frame may carry */

/* Activation formats on the wire. f32 is exact; f16 keeps 11 bits of
 * mantissa; q8 one byte a value and a scale per 32 (dim % 32 == 0). */
typedef enum { RPC_WIRE_F32 = 0, RPC_WIRE_F16 = 1, RPC_WIRE_Q8 = 2 } RpcWire;
#define RPC_WIRE_BIT(w) (1 << (w))

/* 32-bit words that n values take in format w (0 when w cannot hold n:
 * q8 needs n % 32 == 0). */
uint32_t rpc_wire_words(RpcWire w, int n);
/* Packs x[0..n) as format w into out (rpc_wire_words(w, n) words). */
void rpc_wire_encode(RpcWire w, const float *x, int n, void *out);
/* Unpacks format w from in into x[0..n). */
void rpc_wire_decode(RpcWire w, const void *in, int n, float *x);

TernaryError rpc_connect(const char *host, int port, int *sockfd);
/* rpc_connect that gives up at deadline_ns (xtc_clock_mono time, 0 = never):
 * a host that is down cannot hold a reconnect past its window (a blocking
 * connect waits out the kernel's SYN retries, about two minutes on Linux).
 * With a deadline the socket stays non-blocking, so the _by calls below
 * keep to theirs (on a blocking socket a read waits regardless); clear it
 * with rpc_set_blocking. */
TernaryError rpc_connect_by(const char *host, int port, int64_t deadline_ns, int *sockfd);
/* Clears O_NONBLOCK. Returns 0 or -1. */
int          rpc_set_blocking(int fd);
int          rpc_set_nonblocking(int fd);   /* for deadline-bounded rpc_*_by calls */
void         rpc_close(int fd);

/* Whole-message send/recv. `data` may be NULL when count == 0. recv checks
 * the magic and that the payload fits `max_count`. The _by forms give up at
 * deadline_ns (xtc_clock_mono time, 0 = never; api/conn_io.h). */
TernaryError rpc_send(int fd, RpcType type, int32_t arg, const void *data, uint32_t count);
TernaryError rpc_recv(int fd, RpcHeader *hdr, void *data, uint32_t max_count);
TernaryError rpc_send_by(int fd, RpcType type, int32_t arg, const void *data, uint32_t count,
                         int64_t deadline_ns);
TernaryError rpc_recv_by(int fd, RpcHeader *hdr, void *data, uint32_t max_count, int64_t deadline_ns);

#endif /* TN_TENSOR_RPC_H */
