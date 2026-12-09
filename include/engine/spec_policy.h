#ifndef DAVROS_ENGINE_SPEC_POLICY_H
#define DAVROS_ENGINE_SPEC_POLICY_H

/*
 * engine/spec_policy — how many draft tokens a batched step should carry
 * (ROADMAP 3.7, 2026-11-21).
 *
 * A draft row costs step time and pays only when it is kept. Whether it
 * pays depends on the device (a CPU step at 16 rows is compute bound, a
 * GPU step is not), the model, the number of requests and the text, and
 * no model of step time predicted it well (a one-row step runs another
 * kernel than a two-row one). So the policy measures instead: for each
 * bucket of drafting requests (1, 2, 3-4, 5-8, ..., 33-64) and each draft
 * depth 0..k, a running average of the tokens per second that decode
 * steps at that depth produced (tokens: one per drafting request plus the
 * drafts kept; requests that do not draft add the same rows at every
 * depth and are not counted; a step that carried no draft row counts at
 * depth 0, what it cost). Each step takes the best depth of its bucket; a
 * depth not tried yet in the bucket is tried first, and every 32nd step
 * tries in turn the depth below the best, the one above, and depth 0, so
 * the averages follow the load and the text. A depth's average is the
 * plain mean of its first 10 steps, then a running average.
 */

#define SPEC_POLICY_MAX_DEPTH 8
#define SPEC_POLICY_BUCKETS   7

typedef struct SpecPolicy {
    double   rate[SPEC_POLICY_BUCKETS][SPEC_POLICY_MAX_DEPTH + 1];   /* tokens/s, 0: not tried */
    unsigned samples[SPEC_POLICY_BUCKETS][SPEC_POLICY_MAX_DEPTH + 1];   /* counted up to 10 */
    unsigned steps;
} SpecPolicy;

void spec_policy_init(SpecPolicy *p);

/* The draft depth (0..k) for every request of the next decode step,
 * which has n decoding requests. */
int spec_policy_depth(SpecPolicy *p, int n, int k);

/* A decode step of n requests at depth d produced `tokens` tokens in
 * `secs` seconds. */
void spec_policy_step(SpecPolicy *p, int n, int d, int tokens, double secs);

#endif /* DAVROS_ENGINE_SPEC_POLICY_H */
