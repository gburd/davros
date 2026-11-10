/*
 * api/conn_io.c — see api/conn_io.h.
 */
#include "api/conn_io.h"

#include <xtc.h>
#include <xtc_io.h>
#include <xtc_proc.h>

#include <errno.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0   /* SIGPIPE is ignored server-wide as well */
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
        uint32_t interest = (want_write ? XTC_IO_WRITABLE : XTC_IO_READABLE) | XTC_IO_HUP | XTC_IO_ERR;
        int rc = xtc_proc_wait_fd(fd, interest, left, &rev);
        if (rc == XTC_E_AGAIN) return -1;           /* deadline */
        if (rc != XTC_OK) return -1;
        /* wait_fd also returns at once while this proc's mailbox holds a
         * message (e.g. pieces queued during a slow write). Those are read
         * after the write; back off briefly so a full socket does not spin. */
        if (!(rev & (XTC_IO_READABLE | XTC_IO_WRITABLE | XTC_IO_HUP | XTC_IO_ERR)))
            (void)xtc_proc_sleep(1000000LL);
        return 0;
    }
    struct pollfd p = { fd, (short)(want_write ? POLLOUT : POLLIN), 0 };
    int ms = left < 0 ? -1 : (int)((left + 999999) / 1000000);
    int rc;
    do rc = poll(&p, 1, ms); while (rc < 0 && errno == EINTR);
    return rc > 0 ? 0 : -1;
}

long conn_read_some(int fd, void *buf, size_t cap, int64_t deadline_ns) {
    for (;;) {
        ssize_t n = read(fd, buf, cap);
        if (n >= 0) return (long)n;
        if (errno == EINTR) continue;
        if (errno != EAGAIN && errno != EWOULDBLOCK) return -1;
        if (wait_ready(fd, 0, deadline_ns) != 0) return -1;
    }
}

int conn_write_all(int fd, const void *buf, size_t len, int64_t deadline_ns) {
    const char *p = (const char *)buf;
    while (len > 0) {
        ssize_t n = send(fd, p, len, MSG_NOSIGNAL);
        if (n < 0 && errno == ENOTSOCK) n = write(fd, p, len);   /* pipes in tests */
        if (n > 0) { p += n; len -= (size_t)n; continue; }
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            if (wait_ready(fd, 1, deadline_ns) != 0) return -1;
            continue;
        }
        return -1;
    }
    return 0;
}
