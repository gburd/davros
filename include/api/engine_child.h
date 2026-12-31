#ifndef DAVROS_API_ENGINE_CHILD_H
#define DAVROS_API_ENGINE_CHILD_H

/*
 * api/engine_child — --isolate-engine's engine process (docs/design/
 * engine-process.md, 2026-12-19).
 *
 * The server runs its engines in a child process, this binary re-executed
 * by libxtc (xtc_xproc_spawn_entry), and keeps HTTP. engine/engine_link
 * carries the engine's messages; this module is what ties it to the
 * server: the child's entry, the transport (xtc_xproc frames each way),
 * and the server's half of a job (a ChatJob built from a JobSpec).
 *
 * The child re-runs main() with the argument vector the parent prepared
 * (davros_config_prepare_argv() already applied: the child reads no config
 * file and no DAVROS_* setting of its own), minus --isolate-engine and the
 * values the child must never hold (--api-key, --tls-cert, --tls-key,
 * --watermark-key: it serves no HTTP, and each job carries its own
 * watermark key). main() then loads and places the model as an in-process
 * server would, and api_engine_child_run() runs the engines in an app of
 * their own while the xtc_xproc root proc, engine_child_root(), takes the
 * parent's frames.
 */

#include "api/api_server.h"

#include <stdint.h>
#include <stdio.h>

/* Registers the engine process's entry with libxtc. main() calls it before
 * xtc_xproc_win_child_maybe(), which runs the entry when this process is
 * the child (and then never returns). */
void engine_child_register(int (*child_main)(int argc, char **argv));

/* The argument vector the parent passes (a copy of argv without what the
 * child must not see), as one NUL-separated block; 0, or -1 when memory
 * ran out. */
int engine_child_args_set(int argc, char **argv);

/* 1 in the engine process (its main() runs with ApiContext's engines and
 * no listener). */
int engine_child_is(void);

/* The parent: the link's transport (xtc_xproc_spawn_entry, recv_from,
 * monitor; xtc_xproc_send; xtc_xproc_destroy), for http_server.c's
 * app_prepare. */
const struct engine_link_ops *engine_child_link_ops(ApiContext *ctx);

#if defined(__linux__)
/* 1 when the process whose /proc/<pid>/status this is must not be ended at
 * now (xtc_clock_mono()): its core is being written, or it is in its exit,
 * for a bounded time that *until keeps between calls (0 for a new process).
 * 0 when status is NULL or empty. */
int engine_child_status_keep(FILE *status, int64_t now, int64_t *until);
#endif

/* The child: sets up ctx's engines (api_engine_setup()) and runs them in
 * an app with no listener until the parent's drain or death; ready() runs on
 * a proc of that app, so api_engine_child_stop() may follow it at once. 0, or
 * 1 when they did not start. main() calls it in the engine process instead of
 * api_server_run(). */
int api_engine_child_run(ApiContext *ctx, void (*ready)(ApiContext *ctx));

/* Stops the engine process's app, from any thread once ready() was called:
 * api_engine_child_run() then returns. */
void api_engine_child_stop(void);

/* The engine process's /metrics page (its registry and device mirrors),
 * malloc'd, or NULL. */
char *api_engine_child_metrics(ApiContext *ctx);
/* The engine process's GET /v1/prompt_cache body (malloc'd), or NULL
 * while its app stops. Parks for up to 2 s: call it from a proc. */
char *api_engine_child_prompt_cache(void);

/* The ready() main() passes to api_engine_child_run(). */
void engine_child_ready(ApiContext *ctx);

/* The parent under --isolate-engine: has the engine process load (load 1:
 * from path, replace as the endpoint's "replace") or unload (load 0) the
 * adapter name of model ("" or the primary's id: the primary's). 0 when it
 * did, and always when the server is not isolated; -1 with why when it
 * refused; -2 with why when no engine process answered (it is restarting:
 * a retry may load it). Kept for every later engine process
 * (engine_link_state()'s replay). */
int api_engine_lora_call(ApiContext *ctx, int load, const char *name, const char *model,
                         const char *path, int replace, char *why, size_t why_cap);

/* The engine process: a served model's engine joins (sh) or leaves (NULL)
 * the child's side of the link at index k. On a proc of the child's loop
 * (the root's, which reads the table). 0, or -1 for an index out of range. */
int engine_child_set_engine(int k, EngineShared *sh);

/* The parent: engine_link_state() from any context (from a thread, a proc
 * on the app's loop makes it and the thread waits); and the same without
 * a wait for the answer, after which (leave_k > 0) the served model's
 * engine at that link index leaves the link (engine_link_set_engine()). */
char *api_engine_state_call(ApiContext *ctx, uint8_t what, const void *body, size_t n,
                            int64_t timeout_ns);
void api_engine_state_post(ApiContext *ctx, uint8_t what, const void *body, size_t n,
                           int leave_k);

/* The engine process: makes a state call's change (EP_STATE_*, what may
 * carry EP_STATE_REPLAY) and answers it: "+" for done, else the reason;
 * malloc'd. */
char *api_engine_child_state(ApiContext *ctx, uint8_t what, const void *body, size_t n);

#endif /* DAVROS_API_ENGINE_CHILD_H */
