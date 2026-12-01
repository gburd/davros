#ifndef DAVROS_API_CONN_IO_H
#define DAVROS_API_CONN_IO_H

/*
 * api/conn_io — socket reads and writes with a deadline (2026-11-09, libxtc
 * migration P1, docs/design/libxtc-architecture.md §4).
 *
 * On a libxtc fiber both calls use non-blocking recv/send and park the fiber
 * with xtc_proc_wait_fd while the socket is not ready, so one slow client never
 * blocks the loop. The wait is mail-blind (XTC_WAIT_FD_ONLY): messages that
 * arrive meanwhile stay queued for after the I/O, and a kill still ends it. Off a fiber (unit tests, blocking-pool threads) they wait
 * with poll(2). deadline_ns is an absolute xtc_clock_mono() time; 0 = none.
 * Works on sockets and on pipes (tests).
 */

#include <stddef.h>
#include <stdint.h>

/* Absolute deadline timeout_s seconds from now (0 when timeout_s <= 0). */
int64_t conn_deadline(int timeout_s);

/* Reads at most cap bytes. Returns the count (> 0), 0 at end of stream, or -1
 * on error or when the deadline passes first. */
long conn_read_some(int fd, void *buf, size_t cap, int64_t deadline_ns);

/* conn_probe's result when the client is still there but sent no
 * application data yet (nothing to read, or only part of a TLS record, a
 * KeyUpdate or another post-handshake message). */
#define CONN_NO_DATA (-2L)

/* One non-blocking read for a "did the client hang up?" check while a job
 * runs: the count (> 0), 0 at end of stream, -1 on error, or CONN_NO_DATA.
 * Never parks. */
long conn_probe(int fd, void *buf, size_t cap);

/* 1 when the client has closed the socket fd (end of stream, or a
 * reset) with nothing unread before it; 0 while it is there or has sent
 * more (a pipelined request). Peeks: consumes nothing, never parks, so a
 * blocking-pool thread may call it while the fd's proc waits for that
 * thread. shortcut: it reads the raw socket, so under TLS the client's
 * unread close_notify counts as more data and a hang-up is not seen; give
 * xtc_tls a peek if a TLS client's hang-up must stop a parse. */
int conn_peer_closed(int fd);

/* Writes all len bytes. Returns 0, or -1 on error, a closed peer, or the
 * deadline passing first. */
int conn_write_all(int fd, const void *buf, size_t len, int64_t deadline_ns);

/*
 * TLS (--tls-cert/--tls-key, 2026-11-21): a socket with a TLS session
 * attached is read and written through libxtc's xtc_tls by the same two calls
 * above, so every writer (the SSE streams, static assets on the blocking
 * pool) works unchanged. libxtc finds a socket's session (xtc_tls_by_fd).
 */
struct xtc_tls_ctx;

/* Attaches a new session to fd, then runs the server side of the handshake
 * (xtc_tls_handshake_deadline: a fiber parks while the socket is not
 * ready). Returns 0, or -1 when the handshake fails (not TLS, a bad peer)
 * or the deadline passes; the session is then freed and detached. NB: a
 * proc killed while this parks must call conn_tls_close(fd) from its
 * recovery hook, or the session leaks. */
int conn_tls_accept(struct xtc_tls_ctx *ctx, int fd, int64_t deadline_ns);

/* Sends close_notify without waiting for the peer's, frees fd's session and
 * detaches it. Call before closing fd; a no-op for a plain socket. */
void conn_tls_close(int fd);

/* 1 when libxtc was built with a TLS backend (the Makefile asks for OpenSSL
 * when its headers are found), else 0. */
int conn_tls_available(void);

#endif /* DAVROS_API_CONN_IO_H */
