#ifndef DAVROS_QUANT_REQUANT_H
#define DAVROS_QUANT_REQUANT_H

/*
 * quant/requant: davros --quantize, a GGUF in and a GGUF out with every
 * tensor at the type llama-quantize's mix rules give for a file type
 * (quant/quant_mix.h), quantized with llama.cpp's algorithms
 * (quant/kquant.h) and, when given, an importance matrix
 * (quant/imatrix.h).  From the same source, file type, overrides and
 * imatrix, the output file is byte-identical to llama-quantize's
 * (llama.cpp 7d7f028).
 */

#include "quant/quant_mix.h"
#include "quant/trellis_hessian.h"

#define REQUANT_MAX_OVERRIDES 64

typedef struct {
    const char *in_path, *out_path;
    int ftype;                     /* QMIX_FTYPE_* */
    int pure;                      /* --pure */
    int allow_requantize;          /* --allow-requantize: a quantized source tensor may be requantized */
    const char *imatrix_path;      /* --imatrix, or NULL */
    QmixOverride ov[REQUANT_MAX_OVERRIDES];
    int n_ov;
    int threads;                   /* 0: every online CPU */
    /* Trellis tensors (TR1..TR4): with calib, block LDLQ on the inputs'
     * second moments measured on its tokens (quant/trellis_hessian.h);
     * NULL, the per-row MSE encoder.  Borrowed. */
    const TrhSource *calib;
} RequantOptions;

/* Runs the conversion, printing one line per tensor.  0 on success, else 1
 * (the reason on stderr; a partial output file is removed). */
int requant_run(const RequantOptions *o);

#endif /* DAVROS_QUANT_REQUANT_H */
