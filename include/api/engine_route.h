#ifndef DAVROS_ENGINE_ROUTE_H
#define DAVROS_ENGINE_ROUTE_H

/*
 * api/engine_route.h - the engine pick of --engines N (http_server.c
 * engine_for_job): which engine a batched request should go to, from what
 * the router has charged to each engine, by request "priority".
 */

/* Priorities are counted in buckets -8..8; a priority outside that range
 * counts in the end bucket. */
#define ENGINE_ROUTE_PRIO_MIN   (-8)
#define ENGINE_ROUTE_PRIO_MAX   8
#define ENGINE_ROUTE_BUCKETS    (ENGINE_ROUTE_PRIO_MAX - ENGINE_ROUTE_PRIO_MIN + 1)

/* The bucket of a request's priority. */
int engine_route_bucket(int priority);

/*
 * The engine (0..n-1) where a request of `units` choices in bucket `b` would
 * start soonest. load[k][j]: units charged to engine k in bucket j (running
 * or queued); cap[k]: engine k's slots; h: the engine its prefix hashes to.
 *
 * An engine whose slots hold the request now wins, the hashed one first,
 * then the one with the most free slots. When none does, the request waits
 * for a slot behind the queued work of its priority or a more urgent one
 * (each engine's queue is sorted by priority; running work is not
 * preempted): the engine with the least of that work wins; on a tie the
 * hashed engine, then the one with less load in all. With every request at
 * one priority this is the least loaded engine.
 */
int engine_route_pick(int n, const int (*load)[ENGINE_ROUTE_BUCKETS], const int *cap, int h,
                      int b, int units);

#endif /* DAVROS_ENGINE_ROUTE_H */
