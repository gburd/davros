/*
 * api/engine_route.c - see api/engine_route.h.
 */
#include "api/engine_route.h"

int engine_route_bucket(int priority) {
    if (priority < ENGINE_ROUTE_PRIO_MIN) priority = ENGINE_ROUTE_PRIO_MIN;
    if (priority > ENGINE_ROUTE_PRIO_MAX) priority = ENGINE_ROUTE_PRIO_MAX;
    return priority - ENGINE_ROUTE_PRIO_MIN;
}

/* How soon a request starts on one engine: below 0 it starts now (minus the
 * slots left after it), else 1 + the queued work that starts before it.
 * The queue holds total - cap units, and at most `ahead` of them are of the
 * request's priority or more urgent; priority does not preempt running work,
 * so the smaller of the two bounds what it waits behind. */
static int start_rank(const int *load, int cap, int b, int units) {
    int total = 0, ahead = 0;
    for (int j = 0; j < ENGINE_ROUTE_BUCKETS; j++) {
        total += load[j];
        if (j <= b) ahead += load[j];
    }
    if (total + units <= cap) return total + units - cap - 1;
    int queued = total > cap ? total - cap : 0;
    return 1 + (ahead < queued ? ahead : queued);
}

static int total_load(const int *load) {
    int t = 0;
    for (int j = 0; j < ENGINE_ROUTE_BUCKETS; j++) t += load[j];
    return t;
}

int engine_route_pick(int n, const int (*load)[ENGINE_ROUTE_BUCKETS], const int *cap, int h,
                      int b, int units) {
    int best = h, best_rank = start_rank(load[h], cap[h], b, units);
    if (best_rank < 0) return h;   /* the hashed engine has room: keep its cache */
    for (int k = 0; k < n; k++) {
        int r = start_rank(load[k], cap[k], b, units);
        if (r < best_rank || (r == best_rank && k != h && best != h &&
                              total_load(load[k]) < total_load(load[best]))) {
            best = k;
            best_rank = r;
        }
    }
    return best;
}
