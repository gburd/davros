#ifndef DAVROS_BACKEND_ISOLATE_H
#define DAVROS_BACKEND_ISOLATE_H

/*
 * backend/isolate: --isolate-engine, a GPU backend module in a child
 * process (ROADMAP 2.14, 2026-11-29).
 *
 * The parent holds a proxy DvBackendOps under the real module's name. Each
 * op is a request over libxtc's xproc channel to a child process (this
 * binary, re-exec'd through xtc_xproc_spawn_entry), which loads the model
 * from its file and the real module (dv_backend_load), and calls the real
 * op. A step's rows go through one shared mapping per part; the frames
 * carry only the shape.
 *
 * A driver crash or a GPU hang ends the child, not the server. The parent
 * fails the step in flight (begin or end returns failure, which the batch
 * core already handles), and kills the engine proc, whose restart answers
 * every running request with the retryable 503 and keeps the queued ones.
 * The relay that owns the child is a TRANSIENT child of a supervisor of its
 * own, so the next relay starts a fresh child, loads the model again and
 * re-creates every part the engine had, with empty KV. A child that dies on
 * every start spends the supervisor's restart budget (with libxtc's restart
 * backoff); the server then reports the device down and exits as after an
 * engine give-up.
 *
 * Threading: the proxy's ops run on the engine's device thread (begin, end)
 * and on the set-up thread (open, part_create), and block until the child
 * answers. The relay runs on a loop thread of its own, so a request never
 * waits for the server's loop.
 *
 * POSIX only: Windows refuses the flag.
 */

#include "backend/backend.h"

#include <xtc.h>
#include <xtc_proc.h>

/* What the child needs to load the parent's model again: the file the
 * parent loaded, and the parent's Config as loaded, which the child checks
 * its own load against. The Config fields the parent changes later
 * (seq_len, rope_layout) travel with each part. threads: the CPU
 * backend's pool in the child (--device cpu-isolated, tests). */
typedef struct {
    const char   *model_path;
    const Config *cfg;
    int           threads;
    /* The TN_FORCE_BACKEND value main() chose (--simd, calibration); NULL: auto. */
    const char   *simd_force;
} DvIsolateModel;

/* 1 when this platform can run --isolate-engine; 0 with the reason in why. */
int dv_isolate_supported(const char **why);

/* Registers the child's entry with libxtc. Call first thing in main(), in
 * the parent and the child image alike, before xtc_xproc_win_child_maybe. */
void dv_isolate_register(void);

/* Starts the relay and its child, and waits for the child to load the
 * model and the module `name` ("vulkan", "cuda", "hip", or "cpu" for
 * tests). Returns the proxy ops, or NULL with the reason in err. One
 * isolated backend per process. */
const DvBackendOps *dv_isolate_start(const char *name, const DvIsolateModel *m, char *err,
                                     size_t err_cap);

/* The engine proc to kill when the child dies (the restart forgets the KV
 * the dead child held), and --step-timeout (0: off), which bounds the
 * wait for a step's reply. Set by the server once the engine runs; any
 * thread. */
void dv_isolate_set_engine(xtc_atomic_pid_t *engine_pid, int step_timeout_s);

/* SIGKILLs the child: the hang watchdog's action under --isolate-engine.
 * Any thread. Returns 1 when a child was running, 0 while none is (a
 * restart is under way), and -1 when this child was first killed 10 s ago
 * or more and still runs: SIGKILL did not end it (a process in a driver's
 * uninterruptible sleep), so the device is lost, and the caller exits as
 * without the flag. */
int dv_isolate_kill_child(void);

/* When the device process now running came up and was given its devices and
 * parts again (xtc_clock_mono), or 0 while none runs. A step queued during a
 * restart reaches the device only then, so the hang watchdog counts its
 * time from here (EngineShared.device_live_since). Any thread. */
int64_t dv_isolate_live_since(void);

/* Child restarts after a crash or a kill since start, and 1 while the
 * relay has given up (the device is gone until the server restarts). Any
 * thread; for /metrics. */
void dv_isolate_stats(int *restarts, int *down);

/* DAVROS_TEST_FAULT=child-abort|child-segv|child-hang: the next step runs
 * the fault in the child (a marked request arms it). Any thread. */
void dv_isolate_test_fault_arm(void);

/* Stops the relay and the child. After every part is freed. */
void dv_isolate_stop(void);

#endif /* DAVROS_BACKEND_ISOLATE_H */
