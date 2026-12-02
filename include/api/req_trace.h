#ifndef DAVROS_API_REQ_TRACE_H
#define DAVROS_API_REQ_TRACE_H

/*
 * api/req_trace: one request's path through the server, read back from
 * libxtc's tail ring (2026-12-02, ROADMAP 2.7 and 2.15).
 *
 * With --trace-requests (or --debug-endpoints) a request proc records the
 * application events of runtime/tail_kinds.h as its request runs, and the
 * device threads record each batched step. req_trace_collect walks the ring
 * once and gives each asked-for request its events and the steps its
 * engine's batch core ran while one of its choices was in the engine. GET /debug/trace?id= shows
 * the result as JSON (debug_endpoints.h); the OTLP exporter turns it into
 * span events on the request's span (otlp.h).
 *
 * A request starts at the newest DV_TAIL_REQUEST event carrying its key;
 * the events of the proc that recorded it follow, up to its DV_TAIL_END or
 * that proc's next DV_TAIL_REQUEST (a kept-alive connection serves several
 * requests on one proc). A request the ring no longer holds is not found:
 * the ring keeps the newest 16384 events of every source together.
 */

#include <stdint.h>
#include <xtc_proc.h>

/* One of the request proc's own events. */
typedef struct {
    int64_t  t_ns;     /* xtc_clock_mono() when recorded */
    unsigned kind;     /* DV_TAIL_* */
    uint64_t detail;
} ReqTraceEvent;

/* One device step that ran while a choice of the request was in the engine. */
typedef struct {
    int64_t   t_ns;
    uint64_t  rows;
    xtc_pid_t thread;   /* the device thread's xtc_thread_register pseudo-pid */
} ReqTraceStep;

typedef struct {
    uint64_t       key;          /* in: req_trace_key() of the request id */
    int            max_steps;    /* in: steps kept in steps[] (all are counted) */
    int            found;        /* the ring holds the request's DV_TAIL_REQUEST */
    int            status;       /* the reply's HTTP status; -1 while it runs */
    xtc_pid_t      pid;          /* the request proc */
    int64_t        t0_ns;        /* the DV_TAIL_REQUEST event */
    int64_t        t_end_ns;     /* its DV_TAIL_END, or INT64_MAX while it runs */
    ReqTraceEvent *events;       /* n_events, oldest first */
    int            n_events, cap_events;
    ReqTraceStep  *steps;        /* the first max_steps of n_steps */
    int            n_steps, cap_steps;
    long long      step_rows;    /* rows of all n_steps */
    int            open, running;   /* the walk's state */
    uint64_t       core;         /* the batch core its choices run on (DV_TAIL_STARTED), 0: any */
} ReqTrace;

/* The DV_TAIL_REQUEST detail of a request id: a 64-bit hash of it. */
uint64_t req_trace_key(const char *id);

/* "request", "admit", ... for a DV_TAIL_* kind; NULL for one not named. */
const char *req_trace_kind_name(unsigned kind);

/* Names every DV_TAIL_* kind for the dial9 dump (xtc_tail_app_name). */
void req_trace_name_kinds(void);

/* Fills t[0..n) (each with key and max_steps set, the rest zero) from one
 * pass over the tail ring. Returns 0, or -1 when the ring could not be read
 * or memory ran out (what was found so far stays). Any thread; the ring copy
 * is made under libxtc's tail lock. Free with req_trace_free. */
int  req_trace_collect(ReqTrace *t, int n);
void req_trace_free(ReqTrace *t, int n);

#endif /* DAVROS_API_REQ_TRACE_H */
