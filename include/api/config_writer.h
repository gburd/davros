#ifndef DAVROS_API_CONFIG_WRITER_H
#define DAVROS_API_CONFIG_WRITER_H

/*
 * api/config_writer — POST /v1/config/defaults through a libxtc gen_server
 * (xtc_svr) that owns the config file's writes (2026-11-12; design
 * docs/design/libxtc-architecture.md §3.2, message table row 15).
 *
 * The server takes one SAVE at a time and runs api_config_save (read the
 * file, change one key, write a temp file, rename) on its own proc with
 * xtc_aio, so concurrent saves are serialised by the server's mailbox
 * instead of a lock, the loop never blocks in file I/O, and a save holds no
 * blocking-pool thread while the I/O is native (io_uring). A kill during a
 * save takes effect once the save has replied. The server is a supervised
 * child itself (xtc_svr_child_main with ConfigWriter.child, reg_name "config"),
 * TRANSIENT: restarted after a crash, not after the clean return that ends
 * a drain.
 */

#include <xtc_reg.h>
#include <xtc_svr.h>
#include <stdint.h>

typedef struct {
    const void     *ctx;    /* the ApiContext (api_config_save reads its settings) */
    int             saves;  /* saves run (tests) */
    xtc_reg_t      *reg;    /* the app registry, where the server is "config" */
    xtc_svr_child_t child;  /* the spec's arg: callbacks and this state */
} ConfigWriter;

/* Before the app starts. ctx is the server's ApiContext. */
void config_writer_init(ConfigWriter *w, const void *ctx);

/* In the app thread before xtc_app_start; then add a child
 * { .fn = xtc_svr_child_main, .arg = &w->child, .reg_name = "config" }
 * (TRANSIENT) to a supervisor whose opts.registry is reg. */
void config_writer_prepare(ConfigWriter *w, xtc_reg_t *reg);

/* From a proc: one save (body is the request's JSON). Returns the heap JSON
 * reply (caller frees) and *status, or NULL when the server did not answer
 * within timeout_ns (restarting, or out of memory: 503). */
char *config_writer_save(ConfigWriter *w, const char *body, int64_t timeout_ns, int *status);

#endif /* DAVROS_API_CONFIG_WRITER_H */
