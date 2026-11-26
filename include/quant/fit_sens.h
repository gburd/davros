#ifndef DAVROS_QUANT_FIT_SENS_H
#define DAVROS_QUANT_FIT_SENS_H

/*
 * quant/fit_sens: --fit-sens, a LookAtMyQuant measurement file
 * (compiler.py measure, or gguf_compiler.py measure; MIT, Copyright (c)
 * 2026 Shin Megami Boson; see NOTICE) as the fit mode's sensitivities.
 *
 * Items: "<layer>.<module>" (12.mlp.down_proj, 3.self_attn.q_proj) map to
 * blk.<layer>.<GGUF role>.weight; the "embed.<bucket>" records, summed over
 * the buckets, give token_embd.weight; "head.0" is output.weight; KV
 * records are skipped.  Options: llama.cpp types (gguf_compiler's menu:
 * Q2_K .. Q8_0, BF16) are davros types as they are; LookAtMyQuant's own
 * codes map to the K-quant of their nominal bits (lm4, tr4 -> Q4_K; tr2 ->
 * Q2_K; tr3 -> Q3_K; lm5 -> Q5_K; lm6 -> Q6_K; lm8 -> Q8_0; fp16 -> F16;
 * the smaller KL when two map to one type) and are marked approximate.
 * An option of an item the file has no value for takes the value of the
 * K-quant of its nominal bits (Q4_0, Q4_1 -> Q4_K; Q5_0, Q5_1 -> Q5_K),
 * else of the measured type with the nearest bits a weight.  An item the
 * file lacks keeps the proxy's loss.  A trellis option TR<k> takes the KL
 * at tr<k> as it is (the same code).  davros's own measurement files
 * (--fit-measure) name items by their GGUF names and options by davros's
 * type names (Q4_0, TR3, ...): those are read as they are, not marked
 * approximate.
 */

#include "quant/fit.h"

/* Reads files (a comma-separated list of JSON paths) and sets the loss of
 * every option of every item it can map.  *approx gets 1 when an option was
 * mapped from a LookAtMyQuant code rather than measured as that type.
 * *n_mapped: items the files covered.  *own: 1 when every file is davros's
 * own (--fit-measure's "method"), so the plan is labelled as measured by
 * davros rather than by LookAtMyQuant.  0, or -1 with a message. */
int fit_sens_apply(FitItems *it, const char *files, int *approx, int *n_mapped, int *own);

/* "12.mlp.down_proj" -> "blk.12.ffn_down.weight"; "embed.3" ->
 * "token_embd.weight"; 0, or -1 when the item names no GGUF tensor davros
 * knows.  Exposed for tests. */
int fit_sens_gguf_name(const char *item, char *out, size_t cap);

/* A LookAtMyQuant option name to a GGUFType, *approx 1 when it is one of
 * its own codes mapped to the nearest K-quant; -1 when unknown. */
int fit_sens_option_type(const char *option, int *approx);

#endif /* DAVROS_QUANT_FIT_SENS_H */
