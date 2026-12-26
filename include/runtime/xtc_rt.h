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

/* libxtc's release name, e.g. "2026.11.29" (CalVer since 2026.11.23; the ABI level is
 * XTC_VERSION_MAJOR/_MINOR). */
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

/* The stack of a thread that runs main() (the engine process's): what the
 * main thread has by default on Linux, and what CMake's /STACK and the
 * Makefile's musl -z stack-size ask for. */
#define DAVROS_RT_MAIN_STACK_BYTES   (8u * 1024u * 1024u)

/* Like davros_rt_thread_create(), but the thread gets stack_bytes of stack
 * (0: the platform's default, which is smaller than Linux's on FreeBSD,
 * illumos and macOS). NB: Windows ignores stack_bytes: there a thread
 * takes the executable's reserve. */
int davros_rt_thread_create_stack(pthread_t *th, size_t stack_bytes, void *(*fn)(void *),
                                  void *arg);

/* Opts the whole process, every thread it starts included, out of Windows
 * power throttling (EcoQoS).  Windows applies it to a process that is not in
 * the foreground (a server started from a service, a script or ssh), and on
 * a hybrid CPU such a process runs on the efficiency cores at a low clock:
 * SmolLM2-1.7B Q8_0 decoded at 14-17 tok/s instead of 37-40 on a Core Ultra
 * 7 258V (2026-11-27).  Call it first in main(), before any thread starts;
 * davros and the tools that time the CPU (ov_probe, ov_prefill) do.
 * Windows before 10 1709 has no such policy and fails the call, which
 * changes nothing. */
#if defined(_WIN32)
void davros_rt_power_throttling_off(void);
#endif

#endif /* DAVROS_RUNTIME_XTC_RT_H */
