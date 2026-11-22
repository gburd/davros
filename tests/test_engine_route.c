/*
 * tests/test_engine_route.c - api/engine_route.c, the --engines N pick:
 *   - the hashed engine while it has room, else the one with free slots;
 *   - all full, one priority: the least loaded engine;
 *   - all full: an urgent request (priority -1) goes where the least work
 *     of its priority or more urgent waits, not where the least work waits;
 *   - priorities outside -8..8 count in the end buckets.
 */
#include "test_harness.h"
#include "api/engine_route.h"

#include <string.h>

#define B(p) engine_route_bucket(p)

static void test_hashed_engine_while_it_has_room(void) {
    int load[2][ENGINE_ROUTE_BUCKETS], cap[2] = { 4, 4 };
    memset(load, 0, sizeof(load));
    load[1][B(0)] = 3;
    TEST_ASSERT(engine_route_pick(2, (const int (*)[ENGINE_ROUTE_BUCKETS])load, cap, 1, B(0), 1) == 1,
                "the hashed engine keeps a request it has a slot for");
    load[1][B(0)] = 4;
    TEST_ASSERT(engine_route_pick(2, (const int (*)[ENGINE_ROUTE_BUCKETS])load, cap, 1, B(0), 1) == 0,
                "a full hashed engine sends it to the one with a free slot");
    load[0][B(0)] = 2;
    TEST_ASSERT(engine_route_pick(2, (const int (*)[ENGINE_ROUTE_BUCKETS])load, cap, 1, B(0), 3) == 1,
                "3 choices fit nowhere: the hashed engine (equal wait) keeps them");
}

static void test_all_full_least_loaded(void) {
    int load[3][ENGINE_ROUTE_BUCKETS], cap[3] = { 2, 2, 2 };
    memset(load, 0, sizeof(load));
    load[0][B(0)] = 5; load[1][B(0)] = 3; load[2][B(0)] = 4;
    TEST_ASSERT(engine_route_pick(3, (const int (*)[ENGINE_ROUTE_BUCKETS])load, cap, 0, B(0), 1) == 1,
                "every engine full, one priority: the least loaded");
}

static void test_urgent_goes_where_urgent_work_is_least(void) {
    int load[2][ENGINE_ROUTE_BUCKETS], cap[2] = { 2, 2 };
    memset(load, 0, sizeof(load));
    /* Engine 0: 2 running + 1 queued urgent. Engine 1: 2 running + 4 queued
     * at priority 0, which an urgent request overtakes. */
    load[0][B(-1)] = 1; load[0][B(0)] = 2;
    load[1][B(0)] = 6;
    TEST_ASSERT(engine_route_pick(2, (const int (*)[ENGINE_ROUTE_BUCKETS])load, cap, 0, B(-1), 1) == 1,
                "priority -1 goes behind no urgent work, past more priority-0 work");
    TEST_ASSERT(engine_route_pick(2, (const int (*)[ENGINE_ROUTE_BUCKETS])load, cap, 1, B(0), 1) == 0,
                "priority 0 goes where less waits in all");
}

static void test_buckets_clamp(void) {
    TEST_ASSERT(B(-100) == B(ENGINE_ROUTE_PRIO_MIN) && B(100) == B(ENGINE_ROUTE_PRIO_MAX) &&
                B(0) == -ENGINE_ROUTE_PRIO_MIN, "priorities clamp to the end buckets");
}

int main(void) {
    RUN_TEST(test_hashed_engine_while_it_has_room);
    RUN_TEST(test_all_full_least_loaded);
    RUN_TEST(test_urgent_goes_where_urgent_work_is_least);
    RUN_TEST(test_buckets_clamp);
    TEST_SUMMARY();
}
