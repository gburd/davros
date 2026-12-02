#ifndef DAVROS_RUNTIME_TAIL_KINDS_H
#define DAVROS_RUNTIME_TAIL_KINDS_H

/*
 * runtime/tail_kinds: davros's xtc_tail application events (source
 * XTC_TAIL_APP), numbered in one place so every TU that records them, the
 * dial9 dump and GET /debug/trace?id= agree on what each kind is.
 *
 * A request proc records its request's life (DV_TAIL_REQUEST when the
 * request has its id, then ADMIT, QUEUED, STARTED, PIECES, DONE or
 * REJECTED, and END when its reply is over); a device thread records each
 * batched step it plans (DV_TAIL_STEP). Each call is one relaxed load in
 * libxtc while the tail's APP source is off, which it is unless
 * --debug-endpoints, --trace-requests or XTC_TAIL_ENABLE turned it on.
 */
enum {
    DV_TAIL_STEP = 1,   /* device thread: a batched step planned; detail = its rows */
    DV_TAIL_REQUEST,    /* request proc: the request has its id; detail = debug_request_key */
    DV_TAIL_ADMIT,      /* a choice handed to the engine; detail = the choice's index */
    DV_TAIL_QUEUED,     /* the engine queued a choice; detail = its queue position */
    DV_TAIL_STARTED,    /* the engine started a choice */
    DV_TAIL_PIECES,     /* a message of tokens arrived; detail = its bytes */
    DV_TAIL_DONE,       /* the engine handed a finished choice back; detail = its index */
    DV_TAIL_REJECTED,   /* the engine refused a choice; detail = the HTTP status */
    DV_TAIL_END,        /* the request's reply is over; detail = the HTTP status */
    DV_TAIL_KINDS
};

#endif /* DAVROS_RUNTIME_TAIL_KINDS_H */
