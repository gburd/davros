/*
 * api/req_trace.c: one request's path from libxtc's tail ring. See
 * api/req_trace.h.
 */
#include "api/req_trace.h"
#include "runtime/tail_kinds.h"

#include <xtc.h>
#include <xtc_tail.h>

#include <stdlib.h>
#include <string.h>

uint64_t req_trace_key(const char *id) {
    uint64_t h = 0xcbf29ce484222325ULL;   /* FNV-1a */
    for (; id && *id; id++) h = (h ^ (unsigned char)*id) * 0x100000001b3ULL;
    return h;
}

static const char *const g_kind[DV_TAIL_KINDS] = {
    NULL, "step", "request", "admit", "queued", "started", "pieces", "done", "rejected", "end",
    "steps"
};

const char *req_trace_kind_name(unsigned kind) {
    return kind < DV_TAIL_KINDS ? g_kind[kind] : NULL;
}

void req_trace_name_kinds(void) {
    for (unsigned k = 1; k < DV_TAIL_KINDS; k++) (void)xtc_tail_app_name(k, g_kind[k]);
}

/* Starts (or, for a newer DV_TAIL_REQUEST with the same key, restarts) the
 * request at r: its proc, its start, nothing recorded yet. */
static void begin(ReqTrace *t, const xtc_tail_rec_t *r) {
    t->found = t->open = 1;
    t->pid = r->pid;
    t->t0_ns = (int64_t)r->ts_ns;
    t->t_end_ns = INT64_MAX;
    t->status = -1;
    t->n_events = t->n_steps = t->running = 0;
    t->step_rows = 0;
    t->core = 0;
}

/* Appends to a growing array; -1 when memory runs out (the record is
 * dropped, the walk goes on). */
static int grow(void **arr, int *cap, int n, size_t elem) {
    if (n < *cap) return 0;
    int nc = *cap ? *cap * 2 : 16;
    void *p = realloc(*arr, (size_t)nc * elem);
    if (!p) return -1;
    *arr = p;
    *cap = nc;
    return 0;
}

typedef struct { ReqTrace *t; int n; int failed; } Walk;

/* A step goes to every request with a choice running on the core that ran
 * it (DV_TAIL_STEP_CORE; a request whose core is unknown, 0, takes every
 * core's). */
static void add_step(Walk *w, const xtc_tail_rec_t *r) {
    const uint64_t rows = DV_TAIL_STEP_ROWS(r->detail), core = DV_TAIL_STEP_CORE(r->detail);
    for (int i = 0; i < w->n; i++) {
        ReqTrace *t = &w->t[i];
        if (!t->open || t->running <= 0 || (t->core && core != t->core)) continue;
        t->step_rows += (long long)rows;
        if (t->n_steps++ >= t->max_steps) continue;
        if (grow((void **)&t->steps, &t->cap_steps, t->n_steps - 1, sizeof(ReqTraceStep)) != 0) {
            t->n_steps--;
            w->failed = 1;
            continue;
        }
        t->steps[t->n_steps - 1] = (ReqTraceStep){ (int64_t)r->ts_ns, rows, r->pid };
    }
}

/* One of a request proc's own events, for the open request of that proc. */
static void add_event(Walk *w, const xtc_tail_rec_t *r) {
    for (int i = 0; i < w->n; i++) {
        ReqTrace *t = &w->t[i];
        if (!t->open || !xtc_pid_eq(r->pid, t->pid)) continue;
        if (r->kind == DV_TAIL_REQUEST && t->n_events > 0) {   /* the proc's next request */
            t->open = 0;
            t->t_end_ns = (int64_t)r->ts_ns;
            continue;
        }
        if (grow((void **)&t->events, &t->cap_events, t->n_events, sizeof(ReqTraceEvent)) != 0) {
            w->failed = 1;
            continue;
        }
        t->events[t->n_events++] = (ReqTraceEvent){ (int64_t)r->ts_ns, r->kind, r->detail };
        if (r->kind == DV_TAIL_STARTED) {
            t->running++;
            t->core = r->detail;
        }
        if (r->kind == DV_TAIL_DONE && t->running > 0) t->running--;
        if (r->kind == DV_TAIL_END) {
            t->open = 0;
            t->status = (int)r->detail;
            t->t_end_ns = (int64_t)r->ts_ns;
        }
    }
}

static int walk_cb(const xtc_tail_rec_t *r, void *user) {
    Walk *w = (Walk *)user;
    if (r->source != XTC_TAIL_APP || r->kind == 0 || r->kind >= DV_TAIL_KINDS) return 0;
    if (r->kind == DV_TAIL_STEP) {
        add_step(w, r);
        return 0;
    }
    if (r->kind == DV_TAIL_STEPS) {   /* steps the engine process counted for a choice */
        for (int i = 0; i < w->n; i++) {
            ReqTrace *t = &w->t[i];
            if (!t->open || !xtc_pid_eq(r->pid, t->pid)) continue;
            t->n_steps += (int)DV_TAIL_STEP_CORE(r->detail);
            t->step_rows += (long long)DV_TAIL_STEP_ROWS(r->detail);
        }
        return 0;
    }
    /* A request's own DV_TAIL_REQUEST first closes the proc's previous
     * request (add_event), then starts it. */
    add_event(w, r);
    if (r->kind != DV_TAIL_REQUEST) return 0;
    for (int i = 0; i < w->n; i++) {
        if (w->t[i].key != r->detail) continue;
        begin(&w->t[i], r);
        add_event(w, r);   /* now that the request is open: its first event */
    }
    return 0;
}

int req_trace_collect(ReqTrace *t, int n) {
    for (int i = 0; i < n; i++) {
        t[i].status = -1;
        t[i].t_end_ns = INT64_MAX;
    }
    Walk w = { t, n, 0 };
    if (xtc_tail_read(walk_cb, &w) != XTC_OK) return -1;
    return w.failed ? -1 : 0;
}

void req_trace_free(ReqTrace *t, int n) {
    for (int i = 0; i < n; i++) {
        free(t[i].events);
        free(t[i].steps);
        t[i].events = NULL;
        t[i].steps = NULL;
        t[i].n_events = t[i].cap_events = t[i].n_steps = t[i].cap_steps = 0;
    }
}
