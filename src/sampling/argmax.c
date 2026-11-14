#include "sampling/sampling.h"

/* Index of the largest logit; the first one on ties, NaN never chosen
 * unless logits[0] is (the old scalar loop's result, bit for bit).
 *
 * 2026-11-15: sixteen independent lanes, so the compiler can keep the
 * compare-and-select in vector registers; the scalar loop's dependency on
 * the running maximum held it to one element per cycle (47 us for 49k
 * logits, about a third of a decode row's host time at 8 sequences on the
 * GPU path). Lane j sees elements j, j + 16, ...; each lane keeps its first
 * maximum (strict >), and the merge takes the larger value, and on equal
 * values the lower index, which is the first maximum overall. */
#define ARGMAX_LANES 16

int sample_argmax(const float *logits, int vocab_size) {
  if (vocab_size < 2 * ARGMAX_LANES) {
    int best_idx = 0;
    float best_val = logits[0];
    for (int i = 1; i < vocab_size; i++) {
      if (logits[i] > best_val) {
        best_val = logits[i];
        best_idx = i;
      }
    }
    return best_idx;
  }
  /* Seed every lane with logits[0] so a NaN in [0] stays the answer and a
   * lane that only sees NaN never wins, as in the scalar loop. */
  float bv[ARGMAX_LANES];
  int bi[ARGMAX_LANES];
  for (int j = 0; j < ARGMAX_LANES; j++) { bv[j] = logits[0]; bi[j] = 0; }
  int i = 0;
  for (; i + ARGMAX_LANES <= vocab_size; i += ARGMAX_LANES)
    for (int j = 0; j < ARGMAX_LANES; j++) {
      float v = logits[i + j];
      int up = v > bv[j];
      bv[j] = up ? v : bv[j];
      bi[j] = up ? i + j : bi[j];
    }
  float best_val = bv[0];
  int best_idx = bi[0];
  for (int j = 1; j < ARGMAX_LANES; j++)
    if (bv[j] > best_val || (bv[j] == best_val && bi[j] < best_idx)) {
      best_val = bv[j];
      best_idx = bi[j];
    }
  for (; i < vocab_size; i++)
    if (logits[i] > best_val) { best_val = logits[i]; best_idx = i; }
  return best_idx;
}
