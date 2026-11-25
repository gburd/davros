#include "test_harness.h"
#include "threading/thread_pool.h"
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <unistd.h>

/**
 * Audit Test: AUD-THR-01 (Thread Pool Stress & Re-dispatch)
 * Tests if rapid-fire dispatching causes any race conditions or deadlocks.
 */

static void stress_task(void *arg, int thread_id, int start, int end) {
  (void)thread_id;
  atomic_int *counter = (atomic_int *)arg;
  /* Count the items covered: chunks partition 0..total exactly once. */
  atomic_fetch_add(counter, end - start);
}

static void aud_threadpool_stress(void) {
  int n_threads = 8;
  ThreadPool *tp = threadpool_create(n_threads);
  TEST_ASSERT(tp != NULL, "Threadpool created");

  atomic_int counter;
  atomic_init(&counter, 0);
  int iterations = 1000;

  printf("[Auditor] Running %d rapid-fire dispatches...\n", iterations);
  for (int i = 0; i < iterations; i++) {
    threadpool_dispatch(tp, stress_task, (void *)&counter, 16);
  }

  printf("[Auditor] Final counter value: %d (Expected: %d)\n", atomic_load(&counter),
         iterations * 16);
  TEST_ASSERT(atomic_load(&counter) == iterations * 16,
              "All worker iterations completed");

  threadpool_destroy(tp);
}

int main(void) {
  RUN_TEST(aud_threadpool_stress);
  TEST_SUMMARY();
}
