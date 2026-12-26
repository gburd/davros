/*
 * runtime/thread_mask.c: davros_rt_thread_sigmask, davros_rt_thread_create
 * and davros_rt_power_throttling_off (see runtime/xtc_rt.h). Kept apart
 * from xtc_rt.c because it needs no libxtc header, so the
 * deterministic-simulation build (make check-dst), which rebuilds every
 * libxtc-facing file against the simulator, links it as it is.
 */
#include "runtime/xtc_rt.h"

#include <signal.h>
#include <stddef.h>

#if defined(_WIN32)
#include <windows.h>
#include <string.h>

void davros_rt_power_throttling_off(void) {
    PROCESS_POWER_THROTTLING_STATE st;
    memset(&st, 0, sizeof(st));
    st.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    st.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
    st.StateMask = 0;   /* controlled, and off */
    (void)SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &st, sizeof(st));
}

/* Windows has no per-thread signal mask: console control events arrive on
 * a thread of their own, and faults are structured exceptions on the
 * faulting thread, so a plain create keeps the same contract. */
int davros_rt_thread_create_stack(pthread_t *th, size_t stack_bytes, void *(*fn)(void *),
                                  void *arg) {
    (void)stack_bytes;
    return pthread_create(th, NULL, fn, arg);
}
#else
void davros_rt_thread_sigmask(sigset_t *set) {
    sigfillset(set);
    static const int keep[] = { SIGSEGV, SIGBUS, SIGFPE, SIGILL, SIGABRT };
    for (size_t i = 0; i < sizeof(keep) / sizeof(keep[0]); i++) sigdelset(set, keep[i]);
}

int davros_rt_thread_create_stack(pthread_t *th, size_t stack_bytes, void *(*fn)(void *),
                                  void *arg) {
    pthread_attr_t attr;
    int rc = pthread_attr_init(&attr);
    if (rc != 0) return rc;
    if (stack_bytes) rc = pthread_attr_setstacksize(&attr, stack_bytes);
    if (rc == 0) {
        sigset_t mask, old;
        davros_rt_thread_sigmask(&mask);
        pthread_sigmask(SIG_SETMASK, &mask, &old);
        rc = pthread_create(th, &attr, fn, arg);
        pthread_sigmask(SIG_SETMASK, &old, NULL);
    }
    pthread_attr_destroy(&attr);
    return rc;
}
#endif

int davros_rt_thread_create(pthread_t *th, void *(*fn)(void *), void *arg) {
    return davros_rt_thread_create_stack(th, 0, fn, arg);
}
