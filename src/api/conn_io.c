/*
 * api/conn_io.c — see api/conn_io.h.
 */
#include "api/conn_io.h"

#include <xtc.h>
#include <xtc_io.h>
#include <xtc_proc.h>
#include <xtc_tls.h>

#include <errno.h>
#include <limits.h>

#if defined(_WIN32)
/* Winsock: the fd is a SOCKET carried as an int (as xtc_net hands it out),
 * read() and write() do not work on it, and the error is WSAGetLastError(),
 * not errno. Only sockets reach here on Windows (no pipe tests). */
#include <winsock2.h>
static long sock_read(int fd, void *buf, size_t cap) {
    return recv((SOCKET)fd, (char *)buf, cap > INT_MAX ? INT_MAX : (int)cap, 0);
}
static long sock_send(int fd, const void *buf, size_t len) {
    return send((SOCKET)fd, (const char *)buf, len > INT_MAX ? INT_MAX : (int)len, 0);
}
static int sock_would_block(void) { return WSAGetLastError() == WSAEWOULDBLOCK; }
static int sock_interrupted(void) { return WSAGetLastError() == WSAEINTR; }
static int sock_poll(int fd, int want_write, int ms) {
    WSAPOLLFD p = { (SOCKET)fd, (SHORT)(want_write ? POLLOUT : POLLIN), 0 };
    return WSAPoll(&p, 1, ms);
}
#else
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0   /* SIGPIPE is ignored server-wide as well */
#endif
static long sock_read(int fd, void *buf, size_t cap) { return (long)read(fd, buf, cap); }
static long sock_send(int fd, const void *buf, size_t len) {
    ssize_t n = send(fd, buf, len, MSG_NOSIGNAL);
    if (n < 0 && errno == ENOTSOCK) n = write(fd, buf, len);   /* pipes in tests */
    return (long)n;
}
static int sock_would_block(void) { return errno == EAGAIN || errno == EWOULDBLOCK; }
static int sock_interrupted(void) { return errno == EINTR; }
static int sock_poll(int fd, int want_write, int ms) {
    struct pollfd p = { fd, (short)(want_write ? POLLOUT : POLLIN), 0 };
    int rc;
    do rc = poll(&p, 1, ms); while (rc < 0 && errno == EINTR);
    return rc;
}
#endif

int64_t conn_deadline(int timeout_s) {
    return timeout_s > 0 ? xtc_clock_mono() + (int64_t)timeout_s * 1000000000LL : 0;
}

/* Waits until fd is ready for `interest`, or the deadline passes (-1). */
static int wait_ready(int fd, int want_write, int64_t deadline_ns) {
    int64_t left = -1;
    if (deadline_ns > 0) {
        left = deadline_ns - xtc_clock_mono();
        if (left <= 0) return -1;
    }
    if (!xtc_pid_is_none(xtc_self())) {
        uint32_t rev = 0;
        /* Mail-blind: messages that arrive meanwhile (pieces queued during a
         * slow write) are read after the I/O. A kill still ends the wait. */
        uint32_t interest = (want_write ? XTC_IO_WRITABLE : XTC_IO_READABLE) | XTC_IO_HUP | XTC_IO_ERR |
                            XTC_WAIT_FD_ONLY;
        int rc = xtc_proc_wait_fd(fd, interest, left, &rev);
        return rc == XTC_OK ? 0 : -1;   /* XTC_E_AGAIN: the deadline */
    }
    int ms = left < 0 ? -1 : (int)((left + 999999) / 1000000);
    return sock_poll(fd, want_write, ms) > 0 ? 0 : -1;
}

#if defined(XTC_TLS_ENABLED)
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>

/* ── TLS sessions by fd ───────────────────────────────────────────────────
 * The sessions of the TLS connections, indexed by fd. Every writer of a
 * connection passes only its fd (the SSE streams, the static assets on the
 * blocking pool), so the lookup is here, not in each caller. The table
 * grows under the mutex; n_sessions lets a server without TLS skip the
 * lock on every read and write (a session is attached before its fd's
 * first read and detached after its last write, on the same proc). */
static pthread_mutex_t tls_mu = PTHREAD_MUTEX_INITIALIZER;
static xtc_tls_t     **tls_by_fd;
static int             tls_cap;
static atomic_int      n_sessions;   /* attached sessions; changed under tls_mu */

static xtc_tls_t *tls_of(int fd) {
    xtc_tls_t *t = NULL;
    if (atomic_load(&n_sessions) == 0) return NULL;
    pthread_mutex_lock(&tls_mu);
    if (fd >= 0 && fd < tls_cap) t = tls_by_fd[fd];
    pthread_mutex_unlock(&tls_mu);
    return t;
}

/* Attaches t to fd. Returns 0, or -1 when the table cannot grow. */
static int tls_attach(int fd, xtc_tls_t *t) {
    int rc = 0;
    pthread_mutex_lock(&tls_mu);
    if (fd >= tls_cap) {
        int cap = tls_cap ? tls_cap : 256;
        while (cap <= fd) cap *= 2;
        xtc_tls_t **nt = (xtc_tls_t **)realloc(tls_by_fd, (size_t)cap * sizeof(*nt));
        if (!nt) rc = -1;
        else {
            for (int i = tls_cap; i < cap; i++) nt[i] = NULL;
            tls_by_fd = nt;
            tls_cap = cap;
        }
    }
    if (rc == 0) {
        tls_by_fd[fd] = t;
        atomic_fetch_add(&n_sessions, 1);
    }
    pthread_mutex_unlock(&tls_mu);
    return rc;
}

static xtc_tls_t *tls_detach(int fd) {
    xtc_tls_t *t = NULL;
    pthread_mutex_lock(&tls_mu);
    if (fd >= 0 && fd < tls_cap && tls_by_fd[fd]) {
        t = tls_by_fd[fd];
        tls_by_fd[fd] = NULL;
        atomic_fetch_sub(&n_sessions, 1);
    }
    pthread_mutex_unlock(&tls_mu);
    return t;
}

/* Drives one TLS operation until it is done: XTC_E_AGAIN parks on the
 * direction the session stalled in, until the deadline. Returns the
 * operation's final code (XTC_OK or an error), or XTC_E_AGAIN when the
 * deadline passed first. */
typedef int (*tls_op_fn)(xtc_tls_t *t, void *buf, size_t len, size_t *out_n);

static int tls_drive(xtc_tls_t *t, int fd, tls_op_fn op, void *buf, size_t len, size_t *out_n,
                     int64_t deadline_ns) {
    for (;;) {
        int rc = op(t, buf, len, out_n);
        if (rc != XTC_E_AGAIN) return rc;
        if (wait_ready(fd, xtc_tls_wants_write(t), deadline_ns) != 0) return XTC_E_AGAIN;
    }
}

static int op_handshake(xtc_tls_t *t, void *buf, size_t len, size_t *out_n) {
    (void)buf; (void)len; (void)out_n;
    return xtc_tls_handshake(t);
}

static int op_read(xtc_tls_t *t, void *buf, size_t len, size_t *out_n) {
    return xtc_tls_read(t, buf, len, out_n);
}

static int op_write(xtc_tls_t *t, void *buf, size_t len, size_t *out_n) {
    return xtc_tls_write(t, buf, len, out_n);
}

int conn_tls_accept(struct xtc_tls_ctx *ctx, int fd, int64_t deadline_ns) {
    xtc_tls_t *t = NULL;
    if (xtc_tls_create(ctx, fd, &t) != XTC_OK) return -1;
    /* Attached before the handshake parks, so a kill meanwhile frees it
     * through conn_tls_close (the request proc's recovery hook). */
    if (tls_attach(fd, t) != 0) {
        xtc_tls_destroy(t);
        return -1;
    }
    size_t n = 0;
    if (tls_drive(t, fd, op_handshake, NULL, 0, &n, deadline_ns) != XTC_OK) {
        xtc_tls_destroy(tls_detach(fd));
        return -1;
    }
    return 0;
}

void conn_tls_close(int fd) {
    xtc_tls_t *t = tls_detach(fd);
    if (!t) return;
    /* One close_notify attempt: the socket closes next, so a full shutdown
     * (waiting for the peer's close_notify) would only add a round trip. */
    (void)xtc_tls_shutdown(t);
    xtc_tls_destroy(t);
}

/* A session's read: the count, 0 at the peer's close_notify, -1 on error
 * or the deadline. */
static long tls_read_some(xtc_tls_t *t, int fd, void *buf, size_t cap, int64_t deadline_ns) {
    size_t n = 0;
    return tls_drive(t, fd, op_read, buf, cap, &n, deadline_ns) == XTC_OK ? (long)n : -1;
}

/* One read attempt: the count, 0 at close_notify, -1 on error, or
 * CONN_NO_DATA when the session has no whole record of data yet. */
static long tls_probe(xtc_tls_t *t, void *buf, size_t cap) {
    size_t n = 0;
    int rc = xtc_tls_read(t, buf, cap, &n);
    if (rc == XTC_E_AGAIN) return CONN_NO_DATA;
    return rc == XTC_OK ? (long)n : -1;
}

static int tls_write_all(xtc_tls_t *t, int fd, const char *p, size_t len, int64_t deadline_ns) {
    while (len > 0) {
        size_t n = 0;
        if (tls_drive(t, fd, op_write, (void *)p, len, &n, deadline_ns) != XTC_OK) return -1;
        p += n;
        len -= n;
    }
    return 0;
}
#else
/* libxtc without a TLS backend (--with-tls=none, MSVC): no session is ever
 * attached; the server refuses --tls-cert at start (conn_tls_available). */
static xtc_tls_t *tls_of(int fd) { (void)fd; return NULL; }
static long tls_read_some(xtc_tls_t *t, int fd, void *buf, size_t cap, int64_t deadline_ns) {
    (void)t; (void)fd; (void)buf; (void)cap; (void)deadline_ns;
    return -1;
}
static long tls_probe(xtc_tls_t *t, void *buf, size_t cap) {
    (void)t; (void)buf; (void)cap;
    return -1;
}
static int tls_write_all(xtc_tls_t *t, int fd, const char *p, size_t len, int64_t deadline_ns) {
    (void)t; (void)fd; (void)p; (void)len; (void)deadline_ns;
    return -1;
}
int conn_tls_accept(struct xtc_tls_ctx *ctx, int fd, int64_t deadline_ns) {
    (void)ctx; (void)fd; (void)deadline_ns;
    return -1;
}
void conn_tls_close(int fd) { (void)fd; }
#endif

int conn_tls_available(void) {
#if defined(XTC_TLS_ENABLED)
    return 1;
#else
    return 0;
#endif
}

long conn_read_some(int fd, void *buf, size_t cap, int64_t deadline_ns) {
    xtc_tls_t *t = tls_of(fd);
    if (t) return tls_read_some(t, fd, buf, cap, deadline_ns);
    for (;;) {
        long n = sock_read(fd, buf, cap);
        if (n >= 0) return (long)n;
        if (sock_interrupted()) continue;
        if (!sock_would_block()) return -1;
        if (wait_ready(fd, 0, deadline_ns) != 0) return -1;
    }
}

long conn_probe(int fd, void *buf, size_t cap) {
    xtc_tls_t *t = tls_of(fd);
    if (t) return tls_probe(t, buf, cap);
    for (;;) {
        long n = sock_read(fd, buf, cap);
        if (n >= 0) return n;
        if (sock_interrupted()) continue;
        return sock_would_block() ? CONN_NO_DATA : -1;
    }
}

int conn_write_all(int fd, const void *buf, size_t len, int64_t deadline_ns) {
    const char *p = (const char *)buf;
    xtc_tls_t *t = tls_of(fd);
    if (t) return tls_write_all(t, fd, p, len, deadline_ns);
    while (len > 0) {
        long n = sock_send(fd, p, len);
        if (n > 0) { p += n; len -= (size_t)n; continue; }
        if (n < 0 && sock_interrupted()) continue;
        if (n < 0 && sock_would_block()) {
            if (wait_ready(fd, 1, deadline_ns) != 0) return -1;
            continue;
        }
        return -1;
    }
    return 0;
}
