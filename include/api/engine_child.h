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

/* 1 where the engine process can run; else 0 with *why set (Windows:
 * libxtc report 50, a Windows parent never receives a live child's
 * xtc_xproc_parent_send). */
int engine_child_supported(const char **why);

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

/* The child: sets up ctx's engines (api_engine_setup()) and runs them in
 * an app with no listener until the parent's drain or death; ready() runs
 * once they serve. 0, or 1 when they did not start. main() calls it in the
 * engine process instead of api_server_run(). */
int api_engine_child_run(ApiContext *ctx, void (*ready)(ApiContext *ctx));

/* Drains the engine process's app (any thread). */
void api_engine_child_stop(void);

/* The engine process's /metrics page (its registry and device mirrors),
 * malloc'd, or NULL. */
char *api_engine_child_metrics(ApiContext *ctx);

/* The ready() main() passes to api_engine_child_run(). */
void engine_child_ready(ApiContext *ctx);

#endif /* DAVROS_API_ENGINE_CHILD_H */
