#ifndef DAVROS_UPDATE_CLI_H
#define DAVROS_UPDATE_CLI_H

/*
 * update/update_cli — the update check of an interactive CLI run
 * (2026-11-14).
 *
 * The CLI runs the same "update" xtc_svr as the server (update/update_svr.h),
 * kept by a supervised child of a one-loop libxtc app of its own. The app's
 * loop runs on one thread beside the generation; the check itself (cache file
 * and curl) runs on the libxtc blocking pool. One per process.
 *
 * Call davros_rt_init() first, and davros_rt_shutdown() after
 * update_cli_finish() returned 1.
 */

#include "update/update_check.h"

/* Starts the checker: the cached answer is read here, and a check starts at
 * once when it is stale. Returns 0, or -1 (checks are off, or no thread or
 * app: no notice this run). */
int update_cli_start(const UpdateOptions *o, const char *current);

/* The checker's latest answer into *out (status UNKNOWN when it has none).
 * Then stops the checker, unless a check is still waiting on the network:
 * that one is not waited for (its answer lands in the cache for the next
 * run). Returns 1 when the checker is stopped (or was never started), 0 when
 * it was left running; calling again later stops it once the check is done. */
int update_cli_finish(UpdateInfo *out);

#endif /* DAVROS_UPDATE_CLI_H */
