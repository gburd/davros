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

/* Writes all len bytes. Returns 0, or -1 on error, a closed peer, or the
 * deadline passing first. */
int conn_write_all(int fd, const void *buf, size_t len, int64_t deadline_ns);

#endif /* DAVROS_API_CONN_IO_H */
