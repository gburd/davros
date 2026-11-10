#ifndef TN_RNG_H
#define TN_RNG_H

/**
 * Xorshift128+ pseudo-random number generator.
 * Fast, no external dependencies, good enough for sampling.
 */

/**
 * Seed the RNG state. Must be called before rng_float().
 * @param state  Pointer to 64-bit RNG state
 * @param seed   Seed value (must be non-zero)
 */
void rng_seed(unsigned long long *state, unsigned long long seed);

/**
 * Generate a uniform random float in [0, 1).
 * @param state  Pointer to 64-bit RNG state (modified in-place)
 * @return       Random float in [0, 1)
 */
float rng_float(unsigned long long *state);

/**
 * A seed for a sampling run that did not ask for one: distinct for every call
 * in the process (a counter mixed with the monotonic clock and the pid), so
 * two runs started in the same second do not draw the same numbers.
 * (2026-11-10: the fallback was time(NULL); concurrent server requests
 * without a "seed" returned identical text.) In 1 .. 2^53 - 1, so it
 * survives a round trip through a JSON double.
 */
unsigned long long rng_fresh_seed(void);

/** SplitMix64 hash of a string: a seed derived from an id, deterministic. */
unsigned long long rng_seed_from_string(const char *s);

#endif /* TN_RNG_H */
