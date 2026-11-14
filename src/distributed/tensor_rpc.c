#include "distributed/tensor_rpc.h"
#include "api/conn_io.h"
#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

static int recv_all(int fd, void *buf, size_t len, int64_t deadline_ns) {
    char *p = (char *)buf;
    while (len > 0) {
        long n = conn_read_some(fd, p, len, deadline_ns);
        if (n <= 0) return -1;
        p += n;
        len -= (size_t)n;
    }
    return 0;
}

static void set_nodelay(int fd) {
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
}

TernaryError rpc_connect(const char *host, int port, int *sockfd) {
    if (!host || !sockfd) return TN_ERR_INVALID_ARGS;
    char ps[16];
    snprintf(ps, sizeof(ps), "%d", port);
    struct addrinfo hints, *res = NULL;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(host, ps, &hints, &res) != 0 || !res) return TN_ERR_SOCKET_CREATE;
    int fd = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    if (fd < 0) { freeaddrinfo(res); return TN_ERR_SOCKET_CREATE; }
    if (connect(fd, res->ai_addr, res->ai_addrlen) != 0) {
        close(fd);
        freeaddrinfo(res);
        return TN_ERR_SOCKET_CREATE;
    }
    freeaddrinfo(res);
    set_nodelay(fd);
    *sockfd = fd;
    return TN_OK;
}

void rpc_close(int fd) {
    if (fd >= 0) close(fd);
}

TernaryError rpc_send_by(int fd, RpcType type, int32_t arg, const void *data, uint32_t count,
                         int64_t deadline_ns) {
    RpcHeader h = { RPC_MAGIC, (uint32_t)type, arg, count };
    if (conn_write_all(fd, &h, sizeof(h), deadline_ns) != 0) return TN_ERR_SOCKET_CREATE;
    if (count && (!data || conn_write_all(fd, data, (size_t)count * 4u, deadline_ns) != 0))
        return TN_ERR_SOCKET_CREATE;
    return TN_OK;
}

TernaryError rpc_recv_by(int fd, RpcHeader *hdr, void *data, uint32_t max_count, int64_t deadline_ns) {
    if (!hdr) return TN_ERR_INVALID_ARGS;
    if (recv_all(fd, hdr, sizeof(*hdr), deadline_ns) != 0) return TN_ERR_SOCKET_CREATE;
    if (hdr->magic != RPC_MAGIC) return TN_ERR_INVALID_MAGIC;
    if (hdr->count > max_count || (hdr->count && !data)) return TN_ERR_DIMENSION_MISMATCH;
    if (hdr->count && recv_all(fd, data, (size_t)hdr->count * 4u, deadline_ns) != 0) return TN_ERR_SOCKET_CREATE;
    return TN_OK;
}

TernaryError rpc_send(int fd, RpcType type, int32_t arg, const void *data, uint32_t count) {
    return rpc_send_by(fd, type, arg, data, count, 0);
}

TernaryError rpc_recv(int fd, RpcHeader *hdr, void *data, uint32_t max_count) {
    return rpc_recv_by(fd, hdr, data, max_count, 0);
}
