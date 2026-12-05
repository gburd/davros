#ifndef DAVROS_CUDA_CU_ENCODER_H
#define DAVROS_CUDA_CU_ENCODER_H

/*
 * cuda/cu_encoder — an encoder model's layers (BERT, nomic-bert,
 * ModernBERT and the laya decision head's blocks; transformer/encoder.h)
 * on an NVIDIA GPU (2026-11-25, ROADMAP 5.13), and on an AMD GPU in
 * davros-hip.so (cuda/cu_compat.h maps the names). The CUDA twin of
 * gpu/vk_encoder.h, with the same split: the host keeps the embeddings,
 * the final norm, the pooling and the heads' scorers; every layer runs
 * here.
 *
 * Projections run on cuBLAS: F32 weights in f32 (cublasSgemm), the others
 * as F16 copies made at upload (the stored type decoded on the device, as
 * the decoder's copies for cuBLAS) with f32 accumulation. LayerNorm, RoPE
 * (from a table of the host's cosf and sinf), the activations and the
 * bidirectional tiled attention with each row's sequence bounds and
 * ModernBERT's window are cu_kernels' cu_enc_*.
 *
 * A run queues about CU_ENC_SUBMIT_FLOPS of work, waits for the stream and
 * polls the step's abort, until its layers are done, so a stop takes
 * effect within one piece; a stopped run leaves the rows unchanged.
 *
 * Threading: one caller at a time, on the engine's device thread.
 */

#include "backend/backend.h"
#include "cuda/cu_model.h"
#include "transformer/encoder.h"

typedef struct CuEnc CuEnc;

/* Uploads ew's layers to d. NULL with the reason in err. ew and d must
 * outlive it. */
CuEnc *cu_enc_create(CuDev *d, const EncoderWeights *ew, char *err, size_t err_cap);
void   cu_enc_free(CuEnc *e);
size_t cu_enc_device_bytes(const CuEnc *e);
/* DvBackendOps.enc_scratch_bytes: the scratch a run of n rows takes. */
size_t cu_enc_scratch_bytes(const CuEnc *e, int n);
/* DvBackendOps.enc_run: 0, 1 (stopped by s->aborted) or -1. */
int    cu_enc_run(CuEnc *e, const DvEncStep *s);

#endif /* DAVROS_CUDA_CU_ENCODER_H */
