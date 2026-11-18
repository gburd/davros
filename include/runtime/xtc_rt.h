#ifndef DAVROS_RUNTIME_XTC_RT_H
#define DAVROS_RUNTIME_XTC_RT_H

/*
 * runtime/xtc_rt — davros's process-wide libxtc settings (2026-11-08, design
 * docs/design/libxtc-architecture.md P0).
 *
 * Call davros_rt_init() once, before the first xtc_app/xtc_loop is created.
 * It sets the fiber stack size, leaves the blocking pool to size itself,
 * turns on stack reclamation for parked fibers (2026-11-12), and creates the
 * xtc_stats histograms of runtime/rt_stats.h. Model compute,
 * tokenization and template rendering never run on a fiber (they use device
 * threads or the blocking pool), so 256 KiB covers the HTTP and engine procs
 * with room to spare: one generation's peak was measured at 31 KB release,
 * 127 KB under ASan+UBSan (design §2.3).
 */

#include <pthread.h>
#include <signal.h>
#include <stddef.h>

#define DAVROS_RT_STACK_BYTES   (256u * 1024u)

/* Returns 0, or a negative libxtc error code. Idempotent. */
int davros_rt_init(void);

/* Joins the blocking pool's threads; for orderly exit and leak-checked tests. */
void davros_rt_shutdown(void);

/* libxtc's version string, e.g. "2.2.0". */
const char *davros_rt_version(void);

/* The mask a davros-owned thread (device, app loop, update loop) is
 * created with: every signal blocked, so SIGINT/SIGTERM reach the thread
 * that waits for them, except the synchronous fault signals (SIGSEGV,
 * SIGBUS, SIGFPE, SIGILL, SIGABRT). Those must stay deliverable on the
 * thread that raises them, or libxtc's crash handler never runs: a blocked
 * SIGABRT makes abort() reset the action and kill the process silently. */
#if !defined(_WIN32)
void davros_rt_thread_sigmask(sigset_t *set);
#endif

/* pthread_create for a davros-owned thread: created with that mask (POSIX;
 * the caller's own mask is restored). Windows has no signal masks and
 * creates it plainly. Returns 0 or an errno value, as pthread_create. */
int davros_rt_thread_create(pthread_t *th, void *(*fn)(void *), void *arg);

#endif /* DAVROS_RUNTIME_XTC_RT_H */
