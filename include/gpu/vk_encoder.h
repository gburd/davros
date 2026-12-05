#ifndef DAVROS_GPU_VK_ENCODER_H
#define DAVROS_GPU_VK_ENCODER_H

/*
 * gpu/vk_encoder — the layers of an encoder model (BERT, nomic-bert,
 * ModernBERT and the laya decision head's blocks; transformer/encoder.h)
 * on a Vulkan device (2026-11-25, ROADMAP 5.13).
 *
 * The host keeps the token embeddings and their LayerNorm, ModernBERT's
 * final norm, the pooling, the rank head and the decision scorer: they
 * touch a few rows each. Everything per layer runs here, in f32: the
 * LayerNorms, the projections (the matmul shaders of gpu/vk_model.c on the
 * weights in their device layout), NEOX RoPE from a table of the host's
 * cosf and sinf, bidirectional attention in tiles with each row's own
 * sequence bounds and ModernBERT's symmetric window, and the FFN
 * activations (bert's GELU with erf, GeGLU, SwiGLU, ReLU).
 *
 * A run (vk_enc_run) uploads its rows, records the layers into command
 * buffers of about ENC_SUBMIT_FLOPS of work each, submits and waits for
 * each in turn, and polls the step's abort between them, so a stop or a
 * deadline takes effect within one submit's time. The scratch grows to the
 * largest run.
 *
 * Threading: one caller at a time, on the engine's device thread.
 */

#include "backend/backend.h"
#include "gpu/vk.h"
#include "transformer/encoder.h"

typedef struct VkEnc VkEnc;

/* Uploads ew's layers (the encoder's and the decision head's). NULL with
 * the reason in err: a shape or weight type the shaders do not take, or
 * out of device memory. ew and vk must outlive it. */
VkEnc *vk_enc_create(VkCtx *vk, const EncoderWeights *ew, char *err, size_t err_cap);
void   vk_enc_free(VkEnc *e);
size_t vk_enc_device_bytes(const VkEnc *e);
/* DvBackendOps.enc_scratch_bytes: the scratch a run of n rows takes. */
size_t vk_enc_scratch_bytes(const VkEnc *e, int n);
/* DvBackendOps.enc_run: 0, 1 (stopped by s->aborted) or -1. */
int    vk_enc_run(VkEnc *e, const DvEncStep *s);

#endif /* DAVROS_GPU_VK_ENCODER_H */
