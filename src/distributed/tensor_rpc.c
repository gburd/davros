#include "distributed/tensor_rpc.h"
#include "api/conn_io.h"
#include <xtc.h>
#include <xtc_net.h>
#include <errno.h>
#include <stdio.h>
#include <string.h>

#if defined(_WIN32)
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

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

#if defined(_WIN32)
/* Winsock: xtc_net_dial does the WSAStartup, the name lookup and the
 * non-blocking connect; WSAPoll waits for it. Sockets are ints, as xtc_net
 * hands them out. */
TernaryError rpc_connect_by(const char *host, int port, int64_t deadline_ns, int *sockfd) {
    if (!host || !sockfd) return TN_ERR_INVALID_ARGS;
    xtc_tcp_opts_t to = XTC_TCP_OPTS_DEFAULT;
    int fd = -1;
    if (xtc_net_dial(XTC_NET_INET, host, port, &to, &fd) != XTC_OK) return TN_ERR_SOCKET_CREATE;
    for (;;) {
        int64_t left = deadline_ns > 0 ? deadline_ns - xtc_clock_mono() : -1;
        if (deadline_ns > 0 && left <= 0) break;
        WSAPOLLFD p = { (SOCKET)fd, POLLOUT, 0 };
        int r = WSAPoll(&p, 1, left < 0 ? -1 : (int)((left + 999999) / 1000000));
        if (r <= 0) break;
        int err = 0, len = sizeof(err);
        if (getsockopt((SOCKET)fd, SOL_SOCKET, SO_ERROR, (char *)&err, &len) != 0 || err != 0) break;
        if (deadline_ns <= 0 && rpc_set_blocking(fd) != 0) break;
        *sockfd = fd;
        return TN_OK;
    }
    xtc_net_close(fd);
    return TN_ERR_SOCKET_CREATE;
}

static int set_nonblock(int fd, u_long on) {
    return ioctlsocket((SOCKET)fd, FIONBIO, &on) == 0 ? 0 : -1;
}
int rpc_set_blocking(int fd) { return set_nonblock(fd, 0); }
int rpc_set_nonblocking(int fd) { return set_nonblock(fd, 1); }
void rpc_close(int fd) { if (fd >= 0) xtc_net_close(fd); }
#else
static void set_nodelay(int fd) {
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
}

/* Waits for a non-blocking connect to finish. Returns 0 once connected. */
static int wait_connected(int fd, int64_t deadline_ns) {
    for (;;) {
        int64_t left = deadline_ns - xtc_clock_mono();
        if (left <= 0) return -1;
        struct pollfd p = { fd, POLLOUT, 0 };
        int r = poll(&p, 1, (int)((left + 999999) / 1000000));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return -1;
        int err = 0;
        socklen_t len = sizeof(err);
        if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &len) != 0 || err != 0) return -1;
        return 0;
    }
}

TernaryError rpc_connect_by(const char *host, int port, int64_t deadline_ns, int *sockfd) {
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
    int flags = fcntl(fd, F_GETFL);
    int timed = deadline_ns > 0 && flags >= 0 && fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0;
    int rc = connect(fd, res->ai_addr, res->ai_addrlen);
    if (rc != 0 && timed && errno == EINPROGRESS) rc = wait_connected(fd, deadline_ns);
    freeaddrinfo(res);
    if (rc != 0) {
        close(fd);
        return TN_ERR_SOCKET_CREATE;
    }
    set_nodelay(fd);
    *sockfd = fd;
    return TN_OK;
}

int rpc_set_blocking(int fd) {
    int flags = fcntl(fd, F_GETFL);
    return flags >= 0 && fcntl(fd, F_SETFL, flags & ~O_NONBLOCK) == 0 ? 0 : -1;
}

int rpc_set_nonblocking(int fd) {
    int flags = fcntl(fd, F_GETFL);
    return flags >= 0 && fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0 ? 0 : -1;
}

void rpc_close(int fd) {
    if (fd >= 0) close(fd);
}

#endif

TernaryError rpc_connect(const char *host, int port, int *sockfd) {
    return rpc_connect_by(host, port, 0, sockfd);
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
