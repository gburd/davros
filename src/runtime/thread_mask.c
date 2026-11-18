/*
 * runtime/thread_mask.c: davros_rt_thread_sigmask (see runtime/xtc_rt.h).
 * Kept apart from xtc_rt.c because it needs no libxtc header, so the
 * deterministic-simulation build (make check-dst), which rebuilds every
 * libxtc-facing file against the simulator, links it as it is.
 */
#include "runtime/xtc_rt.h"

#include <signal.h>
#include <stddef.h>

void davros_rt_thread_sigmask(sigset_t *set) {
    sigfillset(set);
    static const int keep[] = { SIGSEGV, SIGBUS, SIGFPE, SIGILL, SIGABRT };
    for (size_t i = 0; i < sizeof(keep) / sizeof(keep[0]); i++) sigdelset(set, keep[i]);
}
