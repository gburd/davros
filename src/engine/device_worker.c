/*
 * engine/device_worker.c — see engine/device_worker.h.
 */
#include "engine/device_worker.h"
#include "runtime/rt_stats.h"

#include <xtc_inject.h>

#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

struct DeviceWorker {
    pthread_t       thread;
    pthread_mutex_t mu;
    pthread_cond_t  cv;
    char            name[16];
    /* One-slot hand-off, guarded by mu. */
    void          (*fn)(void *);
    void           *arg;
    xtc_atomic_pid_t owner;    /* gets DeviceDone; set_owner may move it mid-job */
    uint64_t        tag;
    int64_t         t_submit;  /* xtc_clock_mono at submit: davros_device_handoff_seconds */
    int             busy;      /* a job is queued or running */
    int             stopping;
};

static void sleep_ms(int ms) {
    struct timespec ts = { ms / 1000, (long)(ms % 1000) * 1000000L };
    nanosleep(&ts, NULL);
}

static void *device_main(void *arg) {
    DeviceWorker *dw = (DeviceWorker *)arg;
    pthread_mutex_lock(&dw->mu);
    for (;;) {
        while (!dw->fn && !dw->stopping) pthread_cond_wait(&dw->cv, &dw->mu);
        if (!dw->fn) break;                    /* stopping, nothing queued */
        void (*fn)(void *) = dw->fn;
        void *a = dw->arg;
        DeviceDone done = { DEVICE_MSG_DONE, dw->tag };
        int64_t t_submit = dw->t_submit;
        dw->fn = NULL;
        pthread_mutex_unlock(&dw->mu);
        xtc_hist_record(davros_stats.handoff, xtc_clock_mono() - t_submit);

        /* tests and fault injection: a step about to run on the device */
        XTC_INJECTION_POINT("davros.device.before_run");
        fn(a);

        pthread_mutex_lock(&dw->mu);
        dw->busy = 0;
        int stopping = dw->stopping;
        pthread_mutex_unlock(&dw->mu);
        /* The engine's mailbox is large; a full one only means it is behind.
         * A dead owner (engine restarting) is retried until the new engine
         * has taken over (set_owner) or the worker stops. */
        for (int tries = 0; !stopping; tries++) {
            xtc_pid_t to = xtc_atomic_pid_load(&dw->owner);
            int rc = xtc_send(to, &done, sizeof(done));
            if (rc == XTC_OK) break;
            if (rc != XTC_E_AGAIN && tries >= 10000) break;   /* about 100 s: nobody will take it */
            sleep_ms(tries < 100 ? 1 : 10);
            pthread_mutex_lock(&dw->mu);
            stopping = dw->stopping;
            pthread_mutex_unlock(&dw->mu);
        }
        pthread_mutex_lock(&dw->mu);
        pthread_cond_broadcast(&dw->cv);       /* idle waiters in stop_join */
    }
    pthread_mutex_unlock(&dw->mu);
    return NULL;
}

DeviceWorker *device_worker_start(const char *name) {
    DeviceWorker *dw = (DeviceWorker *)calloc(1, sizeof(*dw));
    if (!dw) return NULL;
    snprintf(dw->name, sizeof(dw->name), "%s", name ? name : "dev");
    pthread_mutex_init(&dw->mu, NULL);
    pthread_cond_init(&dw->cv, NULL);
    /* Created with every signal blocked (inherited mask), so process-directed
     * signals such as SIGINT/SIGTERM never land on the compute thread. */
    sigset_t all, old;
    sigfillset(&all);
    pthread_sigmask(SIG_SETMASK, &all, &old);
    int rc = pthread_create(&dw->thread, NULL, device_main, dw);
    pthread_sigmask(SIG_SETMASK, &old, NULL);
    if (rc != 0) {
        pthread_cond_destroy(&dw->cv);
        pthread_mutex_destroy(&dw->mu);
        free(dw);
        return NULL;
    }
    return dw;
}

int device_worker_submit(DeviceWorker *dw, void (*fn)(void *), void *arg,
                         xtc_pid_t reply_to, uint64_t tag) {
    if (!dw || !fn) return -1;
    pthread_mutex_lock(&dw->mu);
    int ok = !dw->busy && !dw->stopping;
    if (ok) {
        dw->fn = fn;
        dw->arg = arg;
        xtc_atomic_pid_store(&dw->owner, reply_to);
        dw->tag = tag;
        dw->t_submit = xtc_clock_mono();
        dw->busy = 1;
        pthread_cond_broadcast(&dw->cv);
    }
    pthread_mutex_unlock(&dw->mu);
    return ok ? 0 : -1;
}

void device_worker_set_owner(DeviceWorker *dw, xtc_pid_t pid) {
    if (dw) xtc_atomic_pid_store(&dw->owner, pid);
}

int device_worker_idle(DeviceWorker *dw) {
    if (!dw) return 1;
    pthread_mutex_lock(&dw->mu);
    int idle = !dw->busy;
    pthread_mutex_unlock(&dw->mu);
    return idle;
}

void device_worker_stop_join(DeviceWorker *dw) {
    if (!dw) return;
    pthread_mutex_lock(&dw->mu);
    dw->stopping = 1;
    pthread_cond_broadcast(&dw->cv);
    pthread_mutex_unlock(&dw->mu);
    pthread_join(dw->thread, NULL);
    pthread_cond_destroy(&dw->cv);
    pthread_mutex_destroy(&dw->mu);
    free(dw);
}
