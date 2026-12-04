#ifndef DAVROS_QUANT_FIT_MEASURE_H
#define DAVROS_QUANT_FIT_MEASURE_H

/*
 * quant/fit_measure: davros's own per-tensor sensitivity, LookAtMyQuant's
 * protocol (compiler.py measure; MIT, Copyright (c) 2026 Shin Megami Boson;
 * see NOTICE) on the CPU (docs/design/fit-quantization.md, "The mode" step
 * 3b, ROADMAP 5.17).
 *
 * For every fit item and every option: quantize that one tensor as the fit
 * writes it (quant/kquant.h with its importance weights; a trellis code by
 * tr_encode), leave every other tensor at the source's precision, and take
 * the mean KL divergence, over every position of a calibration text, of the
 * quantized model's next-token distribution from the source model's.  The
 * text is cut into chunks of n_ctx tokens run from position 0 with BOS first,
 * as --perplexity and --imatrix-collect do.
 *
 * The reference pass runs layer by layer and keeps each layer's input rows
 * for the whole text, so a tensor of layer l reruns only layers l..L-1 and
 * the head.  The quantized tensor runs through davros's own kernel for its
 * type: the measurement sees what the fitted file will run.
 *
 * Results are LookAtMyQuant's measurement records ({"item", "option",
 * "dkl"}; item the GGUF name, option the davros type name, TR2..TR4 for the
 * trellis codes), which quant/fit_sens.h reads as --fit-sens reads
 * LookAtMyQuant's files.  The file is rewritten (atomically) after every
 * item, so a killed run resumes where it stopped (fit_measure_load).
 *
 * Not measured (the proxy keeps them): the token embedding and the output
 * head (a vocabulary-sized tensor quantized for every option, and on a tied
 * model one tensor in two roles), and MoE shared experts.  A stacked MoE
 * expert tensor is measured whole: every expert at one type, as the fit
 * plans it.
 */

#include "core/config.h"
#include "core/error.h"
#include "core/moe_config.h"
#include "core/run_state.h"
#include "core/src_tensor.h"
#include "core/weights.h"
#include "quant/fit.h"
#include "quant/imatrix.h"
#include "threading/thread_pool.h"

/* Bump when the quantizers or the forward pass change what a measurement
 * holds: measurement files carry it in their name (cli/fit_cmd.c), so old
 * ones stop matching.  It is not FIT_QUANT_VERSION, which also moves with
 * the planner and the floors: a measurement takes hours, and a planner
 * change leaves it valid. */
#define FIT_MEASURE_VERSION 2   /* 2: MoE measurements with fixed routing (2026-12-04) */

/* The model to measure, as loaded from its source (BF16/F16/F32), and the
 * calibration text.  Borrowed. */
typedef struct {
    const Config *cfg;
    TransformerWeights *w;  /* weights are swapped in place one at a time, then restored */
    const MoEConfig *mc;
    RunState *s;
    const SrcModel *src;    /* the tensors the options are quantized from */
    const ImatSet *im;      /* importance weights for the quantizers; NULL for none */
    const int *tokens;      /* n_chunks * n_ctx */
    int n_ctx, n_chunks, bos;
} FitMeasureSource;

/* 1 when src can be measured: the batched CPU forward runs it (dense and GQA
 * MoE models; not MLA, Mamba, Qwen3.5 or Nemotron-H). */
int fit_measure_supported(const FitMeasureSource *src);

/* The bytes fit_measure_run holds for the whole text: the reference
 * distribution (positions x vocabulary floats) and every layer's input rows
 * (layers x positions x width floats).  TN_OK, or TN_ERR_INVALID_ARGS when
 * the size overflows or the positions pass INT32_MAX. */
TernaryError fit_measure_bytes(const FitMeasureSource *src, size_t *bytes);

/* One measurement. */
typedef struct {
    char item[GGUF_MAX_KEY_LEN];
    int type; /* GGUFType or QMIX_TYPE_TR(k) */
    double dkl;
} FitMeasureRec;

typedef struct {
    FitMeasureRec *r;
    int n, cap;
    double floor; /* the file's "kl floor", for fit_measure_load */
} FitMeasureSet;

void fit_measure_set_free(FitMeasureSet *s);

/* The records of a measurement file (davros's or LookAtMyQuant's shape;
 * records with an option name davros does not know are skipped), and its
 * KL floor (NAN when the file has none).  0, -1 when the file cannot be
 * read (*out is then empty). */
int fit_measure_load(FitMeasureSet *out, const char *path);

/* Writes s as a measurement file through a temp name and a rename; header
 * fields name the source, the text's chunks and the floor (the KL of a
 * rerun with nothing quantized, LookAtMyQuant's "kl floor"; NAN when not
 * known yet).  0, or -1 with a message. */
int fit_measure_save(const FitMeasureSet *s, const char *path, const char *model,
                     const FitMeasureSource *src, double floor);

/* Progress after each item: done of total items, seconds so far, the
 * floor (see fit_measure_save), and for a MoE model the largest share, over
 * the item's options, of experts the quantized pass's routers would have
 * chosen that the reference pass did not (they ran the reference's: the
 * routing is fixed); -1 for a dense model. */
typedef void (*FitMeasureProgress)(int done, int total, const char *item, double seconds,
                                   double floor, double differ, void *user);

/* Measures every option of every item of it that has no record in *set yet
 * (measurable items only: see the header comment and fit_measure_item_ok;
 * also not a layer's ffn_up when it has no ffn_gate, Phi-3's fused gate+up),
 * appending to *set and
 * calling save(set) after each item.  A record for every option of an item
 * is written together, so an item is either complete or absent.  TN_OK,
 * TN_ERR_UNSUPPORTED, TN_ERR_OOM or the forward pass's error. */
TernaryError fit_measure_run(const FitMeasureSource *src, const FitItems *it, FitMeasureSet *set,
                             int (*save)(const FitMeasureSet *set, double floor, void *user),
                             FitMeasureProgress progress, void *user, ThreadPool *tp);

/* 1 when fit_measure_run measures tensor name: a layer's q, k, v, output,
 * gate, up or down projection, or a stacked routed-expert tensor.  Not the
 * embedding, the head, a shared expert or a fused tensor (attn_qkv). */
int fit_measure_item_ok(const char *name);

/* Sets the losses of it's options from set (a record per option of an item:
 * the item is "measured"); items set does not cover keep their losses.
 * Options without a record of their own (a type measured under another
 * name) take the loss of the measured option with the nearest bits, as
 * quant/fit_sens.h does.  The number of items set, through *n_mapped. */
void fit_measure_apply(FitItems *it, const FitMeasureSet *set, int *n_mapped);

/* The prior's check against a measurement of this model (ROADMAP 5.17):
 * for each role (attn_q .. ffn_down, the routed experts' gate+up pair and
 * down), the median over the measured K-quant options of measured KL over
 * the proxy's estimate, into ratio[role] (0 when no option of the role was
 * measured), names into role_name. Call it before fit_measure_apply, which
 * replaces the proxy's estimates. Returns the number of roles filled. A
 * report, not a correction: --fit plans from the measurement where it has
 * one and from the prior elsewhere. */
#define FIT_MEASURE_ROLES 9
int fit_measure_prior_check(const FitItems *it, const FitMeasureSet *set,
                            double ratio[FIT_MEASURE_ROLES],
                            const char *role_name[FIT_MEASURE_ROLES]);

/* KL(p || q) of two rows of logits (natural log), computed as
 * LookAtMyQuant's kl(): sum p (log p - log q).  Exposed for tests. */
double fit_measure_kl(const float *ref_logits, const float *q_logits, int vocab);

#endif /* DAVROS_QUANT_FIT_MEASURE_H */
