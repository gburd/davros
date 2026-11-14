#ifndef DAVROS_DIST_WORKER_H
#define DAVROS_DIST_WORKER_H

/*
 * distributed/dist_worker — the --rpc-worker process as a libxtc app
 * (2026-11-14; design docs/design/libxtc-architecture.md).
 *
 * The app's supervisor keeps two children: a listener that accepts
 * coordinator connections with xtc_net and spawns one monitored proc for
 * each, and a "compute" proc that owns the layer range's RunState. A
 * connection proc reads frames with a deadline (conn_io), answers INFO
 * itself and hands each FORWARD to the compute proc, which runs the layers
 * on a device_worker thread (compute never runs on a fiber) and replies
 * when it is done. Only one coordinator is served at a time: the KV cache
 * holds one sequence, so a second connection gets an ERROR frame
 * (TN_ERR_BUSY) and is closed; its coordinator says so and exits 1.
 *
 * A coordinator that goes silent for --client-timeout seconds between
 * frames is dropped, and the worker takes the next one; before, a stuck
 * coordinator held the worker for good. SIGINT/SIGTERM drain the app.
 */

#include "core/config.h"
#include "core/error.h"
#include "core/moe_config.h"
#include "core/run_state.h"
#include "core/weights.h"
#include "threading/thread_pool.h"

typedef struct {
    int                       port;
    int                       loopback_only;
    int                       start, end;          /* layers [start, end) */
    int                       client_timeout_s;    /* idle coordinator limit; 0 = none */
    const Config             *cfg;
    const TransformerWeights *w;
    RunState                 *s;
    const MoEConfig          *mc;
    ThreadPool               *tp;
} DistWorkerOpts;

/* Serves until SIGINT/SIGTERM. Returns TN_OK after a drain, or an error when
 * the port cannot be bound or the app cannot start (message on stderr).
 * Call davros_rt_init() first. */
TernaryError dist_worker_run(const DistWorkerOpts *o);

#endif /* DAVROS_DIST_WORKER_H */
