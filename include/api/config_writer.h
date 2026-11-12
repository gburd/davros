#ifndef DAVROS_API_CONFIG_WRITER_H
#define DAVROS_API_CONFIG_WRITER_H

/*
 * api/config_writer — POST /v1/config/defaults through a libxtc gen_server
 * (xtc_svr) that owns the config file's writes (2026-11-12; design
 * docs/design/libxtc-architecture.md §3.2, message table row 15).
 *
 * The server takes one SAVE at a time and runs api_config_save (read the
 * file, change one key, write a temp file, rename) on the blocking pool, so
 * concurrent saves are serialised by the server's mailbox instead of a lock,
 * and the loop never does file I/O. A supervised child keeps it
 * (runtime/svr_child.h), TRANSIENT: restarted after a crash, not after the
 * clean return that ends a drain.
 */

#include "runtime/svr_child.h"

#include <stdint.h>

typedef struct {
    const void *ctx;     /* the ApiContext (api_config_save reads its settings) */
    int         saves;   /* saves run (tests) */
    SvrChild    child;
} ConfigWriter;

/* Before the app starts. ctx is the server's ApiContext. */
void config_writer_init(ConfigWriter *w, const void *ctx);

/* In the app thread before xtc_app_start; then add a child
 * { "config", svr_child_main, &w->child, XTC_RESTART_TRANSIENT }. */
void config_writer_prepare(ConfigWriter *w, xtc_loop_t *loop, xtc_exec_class_t cls);

/* From a proc: one save (body is the request's JSON). Returns the heap JSON
 * reply (caller frees) and *status, or NULL when the server did not answer
 * within timeout_ns (restarting, or the pool refused the call: 503). */
char *config_writer_save(ConfigWriter *w, const char *body, int64_t timeout_ns, int *status);

/* After the app stopped. */
void config_writer_fini(ConfigWriter *w);

#endif /* DAVROS_API_CONFIG_WRITER_H */
