#include "sampling/rng.h"

#include <stdatomic.h>
#include <xtc.h>
#include <unistd.h>

static unsigned long long splitmix64(unsigned long long x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

/* Seeds are reported as JSON integers and accepted back as "seed": keep them
 * positive, non-zero and below 2^53 so a JavaScript client (numbers are
 * doubles) can send one back unchanged. */
static unsigned long long as_seed(unsigned long long x) {
  x &= 0x1FFFFFFFFFFFFFULL;
  return x ? x : 1;
}

unsigned long long rng_fresh_seed(void) {
  static atomic_ullong counter;
  unsigned long long n = atomic_fetch_add(&counter, 1) + 1;
  unsigned long long t = (unsigned long long)xtc_clock_mono();
  return as_seed(splitmix64(t ^ splitmix64(n) ^ ((unsigned long long)getpid() << 40)));
}

unsigned long long rng_seed_from_string(const char *s) {
  unsigned long long h = 0x6A09E667F3BCC908ULL;
  for (; s && *s; s++) h = splitmix64(h ^ (unsigned char)*s);
  return as_seed(h);
}

void rng_seed(unsigned long long *state, unsigned long long seed) {
  /* Ensure non-zero state */
  *state = (seed == 0) ? 1 : seed;
}

float rng_float(unsigned long long *state) {
  /* Xorshift64* — simple, fast, and sufficient for sampling */
  unsigned long long s = *state;
  s ^= s >> 12;
  s ^= s << 25;
  s ^= s >> 27;
  *state = s;
  /* Map to [0, 1) by taking upper bits and dividing. A float holds 24
   * bits, so the 64 values nearest 2^31 round up to 1.0: those take the
   * largest float below 1, which keeps every other value as it was. */
  float f = (float)((s * 0x2545F4914F6CDD1DULL) >> 33) / (float)(1u << 31);
  return f < 1.0f ? f : 0x1.fffffep-1f;
}
