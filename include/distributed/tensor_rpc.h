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
    RPC_BYE     = 4
} RpcType;

typedef struct {
    uint32_t magic, type;
    int32_t  arg;
    uint32_t count;
} RpcHeader;

/* INFO payload (as floats would lose precision — sent as 8 int32 in place of floats). */
typedef struct {
    int32_t n_layers, dim, vocab_size, layer_start, layer_end, is_ssm, reserved0, reserved1;
} RpcInfo;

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
