#ifndef DAVROS_ENGINE_DEVICE_WORKER_H
#define DAVROS_ENGINE_DEVICE_WORKER_H

/*
 * engine/device_worker — one persistent OS thread that runs model compute for
 * the engine proc (2026-11-09, libxtc migration P2, design §3.3(a)).
 *
 * Compute never runs on a libxtc fiber: a forward pass blocks for
 * milliseconds and drives the K-5 SIMD spin pool, which must keep a stable,
 * unpreempted caller thread. The engine hands the worker one job at a time;
 * the worker runs it and reports back with xtc_send(reply_to) of a
 * DeviceDone message (sending from a non-libxtc thread is supported and
 * wakes the receiver). The thread blocks all signals.
 *
 * A future GPU/NPU worker has the same shape: the run function submits work
 * and waits on the runtime's event on this thread.
 */

#include <xtc.h>
#include <xtc_proc.h>
#include <stdint.h>

typedef struct DeviceWorker DeviceWorker;

/* First byte of the completion message; DEVICE_MSG_DONE never collides with
 * libxtc's DOWN ('D') / EXIT ('E') signals or the app shutdown message ('$'). */
#define DEVICE_MSG_DONE 0x01

typedef struct {
    uint8_t  kind;    /* DEVICE_MSG_DONE */
    uint64_t tag;     /* the submit's tag, echoed back */
} DeviceDone;

/* Starts the thread. name is for logs ("cpu0"). Returns NULL on failure. */
DeviceWorker *device_worker_start(const char *name);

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

/* 1 when no job is running or queued. */
int device_worker_idle(DeviceWorker *dw);

/* Waits for the running job (if any), stops the thread and frees the worker.
 * Call from a plain thread (not a fiber) after the app has stopped. */
void device_worker_stop_join(DeviceWorker *dw);

#endif /* DAVROS_ENGINE_DEVICE_WORKER_H */
