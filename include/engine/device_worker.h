#ifndef DAVROS_ENGINE_DEVICE_WORKER_H
#define DAVROS_ENGINE_DEVICE_WORKER_H

/*
 * engine/device_worker — one persistent OS thread that runs model compute for
 * the engine proc (2026-11-09, libxtc migration P2, design §3.3(a)).
 *
 * Compute never runs on a libxtc fiber: a forward pass holds its thread
 * for milliseconds (on a fiber it would stall every connection on the loop)
 * and drives the K-5 SIMD spin pool, which must keep a stable, unpreempted
 * caller thread. The engine hands the worker one job at a time through an
 * xtc_notify (2026-11-13; it was a mutex and condvar). When the job returns,
 * the thread hands its completion to the loop with xtc_dispatch: a fiber
 * there sends DeviceDone to the owner, waiting for room in a full mailbox
 * (xtc_send_wait), so the device thread goes straight back to wait for the
 * next job. A DONE to an owner that died is dropped: its successor finds
 * the worker idle (device_worker_idle). The thread blocks all signals.
 *
 * A future GPU/NPU worker has the same shape: the run function submits work
 * and waits on the runtime's event on this thread.
 */

#include <xtc.h>
#include <xtc_loop.h>
#include <xtc_proc.h>
#include <stdint.h>

typedef struct DeviceWorker DeviceWorker;

/* First byte of the completion message; DEVICE_MSG_DONE never collides with
 * libxtc's DOWN ('D') / EXIT ('E') signals or the app shutdown message ('$'). */
#define DEVICE_MSG_DONE 0x01

/* A DONE nobody takes in this long is dropped (no engine came back). */
#define DEVICE_DONE_WAIT_NS (100LL * 1000 * 1000 * 1000)

typedef struct {
    uint8_t  kind;    /* DEVICE_MSG_DONE */
    uint64_t tag;     /* the submit's tag, echoed back */
} DeviceDone;

/* Starts the thread. name is for logs ("cpu0"). Returns NULL on failure. */
DeviceWorker *device_worker_start(const char *name);

/* device_worker_start with the thread pinned to cpu (xtc_thread_set_cpus;
 * -1: not pinned, as device_worker_start). */
DeviceWorker *device_worker_start_on(const char *name, int cpu);

/* The loop completion fibers run on (the engine's). Set it once the loop
 * exists and before the first submit; NULL (the default, and after the app
 * stopped) makes the device thread send DeviceDone itself, once. */
void device_worker_set_loop(DeviceWorker *dw, xtc_loop_t *loop);

/* Hands fn(arg) to the thread. Returns 0, or -1 when a job is still running
 * (one at a time) or the worker is stopping. When fn returns, the worker sends
 * DeviceDone{tag} to the current owner (see device_worker_set_owner), which
 * the submit sets to reply_to. */
int device_worker_submit(DeviceWorker *dw, void (*fn)(void *arg), void *arg,
                         xtc_pid_t reply_to, uint64_t tag);

/* Redirects the completion of the running job (if any) to pid. A restarted
 * engine calls it first, so the DONE of a job its predecessor submitted
 * reaches it instead of a dead pid (P3, design §3.3(h)). */
void device_worker_set_owner(DeviceWorker *dw, xtc_pid_t pid);

/* 1 when no job is running, queued, or being reported (its DeviceDone not
 * yet delivered). */
int device_worker_idle(DeviceWorker *dw);

/* Time the device thread spent inside jobs, and the number of jobs, since
 * start (any thread; for /metrics). */
void device_worker_busy(DeviceWorker *dw, int64_t *busy_ns, int64_t *jobs);

/* Waits for the running job (if any), stops the thread and frees the worker.
 * Call from a plain thread (not a fiber) after the app has stopped. */
void device_worker_stop_join(DeviceWorker *dw);

#endif /* DAVROS_ENGINE_DEVICE_WORKER_H */
