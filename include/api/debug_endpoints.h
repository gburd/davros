#ifndef DAVROS_API_DEBUG_ENDPOINTS_H
#define DAVROS_API_DEBUG_ENDPOINTS_H

/*
 * api/debug_endpoints — the server's libxtc runtime, live (2026-11-11).
 *
 * Behind --debug-endpoints (off by default: they show internals) and the
 * API key when one is set:
 *   GET /debug/procs  every libxtc proc (xtc_inspect_procs): its name (the
 *                     spawn or child-spec name: engine, listener, request,
 *                     ...), its label (a request proc's request id), run
 *                     state, park reason, mailbox depth/peak/drops, kill,
 *                     mask and critical-section depth
 *   GET /debug/loops  every scheduler loop (xtc_inspect_loops), stall count,
 *                     I/O backend, CPU topology (xtc_runtime_info), the
 *                     scheduling classes with their shares and run counts
 *   GET /debug/tail   the xtc_tail scheduler ring as a dial9 trace (opens in
 *                     the dial9 viewer); recording starts with the server
 *                     when --debug-endpoints is set (XTC_TAIL_ENABLE also works)
 *   GET /debug/trace  xtc_trace's causal message ring in HLC order, and each
 *                     proc's recent park/resume sites (xtc_trace_causal_dump);
 *                     with ?id=<request id>, that request's chain (below),
 *                     which --trace-requests serves without the other routes
 *   GET /debug/dump   xtc_dump text: loops, procs, the calling thread's stack
 *   GET /debug/runtime  libxtc's host-tuning advisor (xtc_tuning_check): one
 *                     string per setting that is not in the state libxtc
 *                     recommends for a low-latency server; runs the probes now
 */

#include "api/api_server.h"
#include <stddef.h>
#include <stdint.h>

/* JSON for /debug/procs and /debug/loops; heap strings (caller frees) or NULL. */
char *debug_procs_json(const ApiContext *ctx);
char *debug_loops_json(const ApiContext *ctx);
/* /debug/trace: xtc_trace's causal message ring (send/recv/spawn/exit with
 * hybrid-logical-clock stamps; a recv names the send that caused it). */
char *debug_trace_json(const ApiContext *ctx);

/* Writes a dial9 trace (/debug/tail) or the xtc_dump text (/debug/dump) to
 * a heap buffer: *out (caller frees), *len. Returns 0, or -1. Run on the
 * blocking pool: both write to a file descriptor. */
/* /debug/runtime: {"tuning": [advice, ...], "findings": [{probe, current,
 * recommended}, ...], "count", "checked", "source", "libxtc"}; heap string or NULL. Reads /proc and /sys: blocking pool only. */
char *debug_runtime_json(void);

int debug_tail_dial9(char **out, size_t *len);
int debug_dump_text(char **out, size_t *len);

/* Starts recording for --debug-endpoints: xtc_tail (SCHED, MSG and APP
 * sources, APP being the request and step events of runtime/tail_kinds.h,
 * unless XTC_TAIL_ENABLE chose others, to which APP is added), xtc_trace
 * and the per-fiber causal ring. Debug cost: xtc_tail and xtc_trace each
 * take a lock per recorded event. */
void debug_tail_start(void);

/* --trace-requests without --debug-endpoints: only the tail's APP source
 * (or XTC_TAIL_ENABLE's sources plus APP) and xtc_trace, which is what
 * /debug/trace?id= reads. The ring is spilled like debug_tail_start's. */
void debug_trace_requests_start(void);

/* The DV_TAIL_REQUEST detail of a request id (a 64-bit hash of it). */
uint64_t debug_request_key(const char *id);

/* GET /debug/trace?id=<request id> (--trace-requests or --debug-endpoints):
 * the request's chain from the tail and the message trace, times in us from
 * the request getting its id:
 *   {"id", "pid", "complete", "status", "events": [{t_us, kind, detail}],
 *    "steps": {"count", "rows", "list": [{t_us, rows, thread}]},
 *    "messages": [{hlc, cause, t_us, kind, peer, peer_name, bytes}],
 *    "overwritten"}
 * events are the request proc's own (request, admit, queued, started,
 * pieces, done, rejected, end); steps are the device steps planned while
 * one of its choices ran (the first 256 listed); messages are the request
 * proc's sends and receives in that time, each receive naming the send
 * that caused it. *found is 0 when the ring holds no such request (never
 * recorded, or overwritten: "overwritten" counts the records the ring has
 * dropped); the JSON then carries only id and overwritten. Heap string
 * (caller frees) or NULL. */
char *debug_request_trace_json(const char *id, int *found);

/* Without --debug-endpoints: XTC_TAIL_ENABLE=1|sched|all turns recording on
 * (zero-code), so the spill below has something to write. Returns 1 if on. */
int debug_tail_from_env(void);

/* The scheduler trace on the way out: xtc_tail_spill_dial9 into
 * <state dir>/traces (debug_traces_dir), when recording is on (--debug-
 * endpoints, or XTC_TAIL_ENABLE) and the ring holds events. `why` names the
 * occasion in the log line. Returns 1 written, 0 nothing to write, -1 error.
 * Blocking file I/O: call from a plain thread, or where the process is about
 * to exit anyway (the hang watchdog). */
int debug_tail_spill(const char *why);

/* $DAVROS_STATE_DIR/traces, else $XDG_DATA_HOME/davros/traces, else
 * ~/.local/share/davros/traces. 0, or -1 when none can be derived. */
int debug_traces_dir(char *buf, size_t cap);

#endif /* DAVROS_API_DEBUG_ENDPOINTS_H */
