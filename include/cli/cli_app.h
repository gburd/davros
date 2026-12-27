#ifndef DAVROS_CLI_CLI_APP_H
#define DAVROS_CLI_CLI_APP_H

/*
 * cli/cli_app — the CLI's modes as a libxtc app (2026-11-19, ROADMAP Stage 2
 * item 8).
 *
 * The CLI runs the server's engine: one supervised `engine` proc (engine.h)
 * and a cpu0 device worker, on an xtc_app whose loop runs on the calling
 * (main) thread. The mode itself (one-shot, REPL, ...) runs on a plain proc
 * of that loop, the CLI's one request proc. Model compute is handed to the
 * engine as exclusive jobs (cli_job_run): the job function runs on the
 * device thread and sends text back with cli_job_emit, which the mode's proc
 * gets as ENGINE_PIECES and writes to the terminal.
 *
 * Ctrl-C (POSIX): while a job runs, the first press cancels it through the
 * engine (ENGINE_CANCEL); a second press, or a press with no job running,
 * ends the process as SIGINT always did.
 */

#include "api/api_server.h"
#include "core/config.h"
#include "core/moe_config.h"
#include "core/run_state.h"
#include "core/weights.h"
#include "engine/engine.h"
#include "threading/thread_pool.h"
#include "tokenizer/tokenizer.h"
#include "update/update_svr.h"
#include "kv_cache/kvstore.h"

typedef struct CliApp CliApp;

/* Runs on the device thread inside an exclusive job: the model is the
 * job's. Deliver text with cli_job_emit(job, ...); poll
 * engine_job_cancelled(job) in long work. Set job->stats.finish_reason
 * (GEN_FINISH_ERROR for a failure) unless generate_ex fills job->stats. */
typedef void (*CliJobFn)(EngineJob *job, void *arg);

/* The mode, on the CLI's request proc. Returns the process exit code. */
typedef int (*CliModeFn)(CliApp *app, void *arg);

/* Called on the mode's proc for each text piece a job delivered. Returns
 * non-zero to cancel the job (the pieces already sent still arrive). */
typedef int (*CliPieceFn)(const char *piece, void *ud);

typedef struct {
    const Config             *cfg;
    const TransformerWeights *w;
    const MoEConfig          *mc;
    Tokenizer                *tok;
    ThreadPool               *tp;
    RunState                 *s;
    /* The update check (Phase 38), or NULL: an update_svr_init'ed server run
     * as the app's "update" child beside the engine. When the mode returns,
     * its latest answer goes to *update_info (status UNKNOWN when it has
     * none). A check still waiting on the network is not waited for: the
     * process leaves the app undestroyed and the check's thread ends with
     * it (its answer would have landed in the cache for the next run). */
    UpdateSvr                *update;
    UpdateInfo               *update_info;
    /* The disk KV checkpoints (--kv-disk-dir, ROADMAP 3.15), or NULL: a
     * kvstore_init'ed store run as the app's "kvstore" child. */
    struct KvStore           *kv_store;
    /* --device (row 5-11), or NULL: the CPU. An ApiContext whose parts
     * device_setup placed and whose engine api_engine_setup started: the
     * app runs that engine (its batch core and device workers), so the
     * CLI's text comes from the server's step path; the caller tears it
     * down after cli_app_run (api_engine_teardown, device_teardown). */
    ApiContext               *dev;
} CliAppModel;

/* Call davros_rt_init() first. Reads the mapped files in (mapped_file_read_in:
 * the caller has sized everything it sizes from the free memory), starts the
 * app, runs mode(app, arg) on its request
 * proc until it returns, drains the app and stops the device worker.
 * Returns the mode's exit code, or 1 when the app could not start. */
int cli_app_run(const CliAppModel *m, CliModeFn mode, void *arg);

/* From the mode's proc: runs fn(job, fn_arg) as an exclusive engine job,
 * gp as its parameters (NULL: gen_params_default), passing every piece it
 * emits to on_piece (may be NULL). *stats (may be NULL) gets job->stats.
 * Returns 0 when the job ran (finished, cancelled or failed: see stats),
 * -1 when the engine refused it or went down and did not come back. */
int cli_job_run(CliApp *app, CliJobFn fn, void *fn_arg, const GenerationParams *gp,
                CliPieceFn on_piece, void *ud, GenerationStats *stats);

/* With CliAppModel.dev: one generation of prompt through the engine's batch
 * core, as a server request is (the same sessions and steps), gp its
 * parameters and use_cache on (the core's slot keeps the prefix for the
 * next turn). Pieces, stats and the return as cli_job_run's; -1 also
 * without a --device engine. */
int cli_prompt_run(CliApp *app, const char *prompt, const GenerationParams *gp, CliPieceFn on_piece,
                   void *ud, GenerationStats *stats);

/* The --device engine the app runs (CliAppModel.dev), or NULL. */
ApiContext *cli_app_dev(const CliApp *app);

/* Device thread: a TokenCallback for generate_ex and friends, with the job
 * as userdata. Queues piece for the mode's proc; returns non-zero when the
 * job was cancelled (the generation should stop). */
int cli_job_emit(const char *piece, void *job);

#endif /* DAVROS_CLI_CLI_APP_H */
