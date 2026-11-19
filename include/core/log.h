#ifndef DAVROS_CORE_LOG_H
#define DAVROS_CORE_LOG_H

/*
 * core/log: davros's diagnostics through libxtc's logger (2026-11-19,
 * libxtc 2.2.0 xtc_log / xtc_logf, report 09).
 *
 * One process-wide xtc_log_t, set as libxtc's default logger so libxtc's
 * own messages (the tuning advisor, a loop's over-budget warning, a slab
 * redzone report) land in it too. A write never blocks: it formats the
 * record and appends it to a lock-free ring, and a full ring drops a
 * record and counts it (davros_log_dropped(), /metrics
 * davros_log_dropped_total). One drainer thread writes the ring to stderr
 * every DAVROS_LOG_DRAIN_MS; davros_log_stop() (run at exit) stops it and
 * writes what is left. Each line reads "[<monotonic s.ns>] LEVEL text",
 * and the text keeps the "[engine]", "[API]" prefixes the call sites had;
 * newlines that lead the text go before the line instead.
 *
 * CLI mode (davros_log_set_cli(1): every run but --server and
 * --rpc-worker) has no loop to protect, and its stderr lines are output a
 * person reads next to stdout: a DLOG_* call writes its record before it
 * returns, as the bare text, so the CLI prints what it printed before the
 * logger, in the same order. libxtc's own records still wait for the
 * drainer.
 *
 * Which output goes where (the rule for every call site):
 *
 *   - Through the logger: diagnostics of the server, the engine, the
 *     device threads, the batch core, the runtime, the update checker,
 *     the RPC worker and the distributed code, i.e. anything that runs on
 *     a loop, a device thread or the blocking pool while serving. An
 *     fprintf on a loop thread blocks every fiber on that loop.
 *       DLOG_ERROR  a request or the server fails
 *       DLOG_WARN   a degraded mode, an option refused at startup
 *       DLOG_INFO   startup facts, restarts, and the per-step traces an
 *                   env var turns on (TN_PROFILE, DAVROS_STEP_TRACE, ...):
 *                   the env var is the opt-in, so a second one (the
 *                   floor) would only hide them
 *       DLOG_DEBUG  --verbose output ("[DBG]"); --verbose lowers the floor
 *   - Stays on stdio, synchronous: CLI usage errors and --help, REPL and
 *     CLI output, progress lines and the banner, anything printed right
 *     before exit(), and model-loading errors on the CLI path before any
 *     loop exists. A message the user must see before the process ends
 *     cannot sit in a ring that may drop it.
 *
 * The macros take xtc_logf's "{}" placeholders: each formats its argument
 * by the argument's type (any integer, size_t and int64_t included, a
 * double, a string, a pointer, an xtc_pid_t), with {:x}, {:8}, {:.3} for
 * base, width and precision. Before davros_log_start() there is no
 * default logger and a record is dropped uncounted.
 *
 * NB: a crash (a fatal signal, _exit) loses the records written since the
 * last drain, at most DAVROS_LOG_DRAIN_MS of them; call davros_log_flush()
 * before an _exit.
 */

#include <xtc.h>
#include <xtc_log.h>

#define DAVROS_LOG_RING        1024   /* records: a startup burst is ~100 lines */
#define DAVROS_LOG_RECORD_MAX  1024   /* bytes: libxtc's drain prints at most 1024 per line */
#define DAVROS_LOG_DRAIN_MS    5

/* xtc_logf uses _Generic (C11); under -std=c99 clang reports it as an
 * extension unless the expression is marked. */
#if defined(__GNUC__) || defined(__clang__)
#define DAVROS_LOG_EXT __extension__
#else
#define DAVROS_LOG_EXT
#endif

#define DAVROS_LOG(lvl, ...) \
    do { DAVROS_LOG_EXT xtc_logf((lvl), __VA_ARGS__); davros_log_written(); } while (0)
#define DLOG_ERROR(...) DAVROS_LOG(XTC_LOG_ERROR, __VA_ARGS__)
#define DLOG_WARN(...)  DAVROS_LOG(XTC_LOG_WARN, __VA_ARGS__)
#define DLOG_INFO(...)  DAVROS_LOG(XTC_LOG_INFO, __VA_ARGS__)
#define DLOG_DEBUG(...) DAVROS_LOG(XTC_LOG_DEBUG, __VA_ARGS__)

/* Create the logger (opts NULL: stderr through davros's sink,
 * DAVROS_LOG_RING records of DAVROS_LOG_RECORD_MAX bytes, the floor of
 * davros_log_set_level, default INFO), make it libxtc's default, start
 * the drainer thread and register davros_log_stop() with atexit. Returns 0,
 * or a negative libxtc error / positive errno (the drainer thread). Once a
 * logger exists a later call only restarts a stopped drainer; opts is then
 * ignored. Call from main before other threads exist. */
int davros_log_start(const xtc_log_opts_t *opts);

/* Stop the drainer thread and write every record still in the ring. The
 * logger stays the default (a later write waits for davros_log_flush() or
 * the next start). Idempotent; from a plain thread, never a loop thread. */
void davros_log_stop(void);

/* Write every finished record now (a blocking write(2): not from a loop
 * thread). For a path that ends the process without exit(). */
void davros_log_flush(void);

/* CLI mode on or off (see above). Set it before other threads log. */
void davros_log_set_cli(int on);

/* The DLOG_* macros call it after each record: in CLI mode it writes the
 * ring now. */
void davros_log_written(void);

/* Records dropped because the ring was full, since the logger was created. */
int davros_log_dropped(void);

/* The floor: records below it are not formatted. Set it before other
 * threads log (libxtc's floor is a plain field). */
void davros_log_set_level(xtc_log_level_t lvl);
xtc_log_level_t davros_log_level(void);

/* --log-level names: "error", "warn", "info", "debug". parse returns the
 * XTC_LOG_* level, or -1 for any other string. */
int davros_log_level_parse(const char *s);
const char *davros_log_level_name(xtc_log_level_t lvl);

#endif /* DAVROS_CORE_LOG_H */
