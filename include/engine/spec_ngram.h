#ifndef DAVROS_ENGINE_SPEC_NGRAM_H
#define DAVROS_ENGINE_SPEC_NGRAM_H

/*
 * engine/spec_ngram — prompt-lookup (n-gram) draft tokens for speculative
 * decoding in the batch core (ROADMAP 3.7, 2026-11-21), as llama.cpp's
 * lookup decoding and vLLM's ngram proposer do.
 *
 * The draft is read from the sequence itself: the longest suffix of the
 * context, between nmin and nmax tokens long, that also occurs earlier in
 * the context; the tokens that followed its most recent earlier occurrence
 * are the proposal. Code edits, quoting and repeated structure make such
 * continuations likely; plain chat rarely does, and then nothing is
 * proposed and the step costs what it did.
 */

/* SPEC_NGRAM_MIN..SPEC_NGRAM_MAX: the suffix lengths tried, longest first.
 * A one-token suffix matches nearly anywhere and its continuation is
 * rarely right, so it is not tried. */
#define SPEC_NGRAM_MIN 2
#define SPEC_NGRAM_MAX 4

/* Proposes up to k tokens to follow ctx[0..n) into out[0..k). Returns how
 * many (0: no earlier occurrence of any suffix). Pure: reads only ctx. */
int spec_ngram_propose(const int *ctx, int n, int k, int *out);

#endif /* DAVROS_ENGINE_SPEC_NGRAM_H */
