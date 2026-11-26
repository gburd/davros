#ifndef DAVROS_QUANT_FIT_PROXY_H
#define DAVROS_QUANT_FIT_PROXY_H

/*
 * quant/fit_proxy: the fit mode's cheap sensitivity, computed at load
 * (docs/design/fit-quantization.md, "The mode" step 3c).
 *
 * For every item and option: quantize the tensor (quant/kquant.h, with its
 * importance weights, as the output file will be) and take the relative
 * weighted squared error
 *
 *     rel = sum_rows sum_j imatrix[j] (w_ij - q_ij)^2 / sum_rows sum_j imatrix[j] w_ij^2,
 *
 * the output error of the matrix on inputs whose columns are uncorrelated
 * with mean squares imatrix[j] (what llama.cpp's quantizers minimize).  The
 * loss is rel times a prior: KL per unit of rel for the tensor's role and
 * depth, fitted once by pairing this rel on SmolLM2-360M with the KL
 * LookAtMyQuant measured for the same matrices at the code of the same bits
 * (tools/fit_priors.py, src/quant/fit_priors.inc).  A tensor with no
 * importance weights (the token embedding, the output head) uses 1 for
 * every column and the embedding prior.  A trellis code (TR2..TR4, offered
 * by --fit-codes trellis|all for CPU tensors) is measured by encoding the
 * sampled rows with tr_encode; its plain relative error gets the role and
 * depth prior times a factor per k (k_trellis_prior).  The losses are then made
 * non-increasing in the type's size (a cheaper type never scores better).
 *
 * A MoE layer's stacked expert tensor is scored expert by expert, each on
 * its own rows and importance weights, and the experts' rel are weighted
 * by router frequency: each expert's rows in the imatrix (its count) over
 * the layer's (equal weights without counts), so an expert the text rarely
 * routes to costs little.  A gate item that carries its layer's up tensor
 * (FitItem.also) scores the sum of the two.
 *
 * shortcut: rel is estimated on at most FIT_PROXY_ROWS evenly spaced rows
 * of each tensor (of a stacked expert tensor, FIT_PROXY_ROWS / experts of
 * each expert, at least 32); upgrade to every row when the measured
 * ranking says the sample costs accuracy.
 */

#include "core/src_tensor.h"
#include "quant/fit.h"
#include "quant/imatrix.h"
#include "threading/thread_pool.h"

#define FIT_PROXY_ROWS 1024
#define FIT_PROXY_TRELLIS_ROWS 256 /* of those, the first ones for a trellis code */

/* Fills every item's losses from m's tensors (im may be NULL).  Runs the
 * items in parallel on tp.  0, or -1 with a message. */
int fit_proxy_losses(FitItems *it, const SrcModel *m, const ImatSet *im, ThreadPool *tp);

/* The prior for a tensor name in a model of n_layers layers (exposed for
 * tests). */
double fit_proxy_prior(const char *name, int n_layers);

/* The same for one type: a trellis code's error is unweighted (its
 * rotation mixes the columns), so its prior has a factor of its own per k. */
double fit_proxy_prior_of(const char *name, int type, int n_layers);

/* rel of `type` on nrow x ncol F32 rows (weights w, NULL for ones); -1 when
 * the type does not fit.  Exposed for tests. */
double fit_proxy_rel(int type, const float *x, int64_t nrow, int64_t ncol, const float *w);

/* Raises each option's loss to at least that of the next dearer option, so
 * a cheaper type never scores better (fit_proxy_losses calls it). */
void fit_proxy_monotone(FitItem *x);

#endif /* DAVROS_QUANT_FIT_PROXY_H */
