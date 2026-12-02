#ifndef TN_GGUF_LOADER_H
#define TN_GGUF_LOADER_H

#include "core/config.h"
#include "core/weights.h"
#include "core/moe_config.h"
#include "core/gguf_reader.h"
#include "core/error.h"

/* Opaque store tracking all heap buffers allocated during GGUF weight loading.
 * Pass to weights_free_gguf() after weights_free_pointers(). */
typedef struct GGUFWeightStore GGUFWeightStore;

/* Populate Config from GGUF metadata (llama.* keys). */
TernaryError config_from_gguf(Config *cfg, const GGUFHeader *hdr);

/* Populate MoEConfig from GGUF metadata for DeepSeek-V2 models.
 * Sets is_moe=false and returns TN_OK for non-deepseek2 architectures.
 * For deepseek2: reads expert counts, MLA dimensions, etc. */
TernaryError moe_config_from_gguf(MoEConfig *mc, const GGUFHeader *hdr);

/* Allocate and populate TransformerWeights from a parsed GGUFHeader.
 * Supported tensor types: F32, F16, BF16 (others emit error and return TN_ERR).
 * F16/BF16 tensors are dequantized to float32 at load time (heap-allocated).
 * *store is set to a handle that must be freed with weights_free_gguf(). */
TernaryError weights_from_gguf(TransformerWeights *w, const Config *cfg,
                                const GGUFHeader *hdr, GGUFWeightStore **store);

/* Number of tensors the last successful weights_from_gguf() call did not
 * use (they are also listed on stderr as a warning). */
int weights_gguf_last_unused_count(void);

/* The Q8_0 16-row form (WEIGHT_TYPE_Q8_0_R16, 2026-12-02). With defer on,
 * weights_from_gguf() keeps the Q8_0 projections it would repack as GGUF
 * rows and records them in the store; weights_gguf_r16_realize() repacks
 * those of layers [l0, l1) once the caller knows the CPU runs them (a
 * --device placement that leaves layers on the CPU). Without defer the
 * load ends with a realize of every layer. It repacks nothing where the
 * model is not resident or the range's copies do not fit the memory left
 * (gguf_loader.c, "The Q8_0 16-row form"), and returns how many it
 * repacked. The caller sets defer before the load and
 * clears it after; nothing else may run the model's layers meanwhile. */
void weights_gguf_set_r16_defer(int on);
int weights_gguf_r16_realize(GGUFWeightStore *store, int l0, int l1);

/* Free all dequantized buffers allocated by weights_from_gguf(). */
void weights_free_gguf(GGUFWeightStore *store);

#endif /* TN_GGUF_LOADER_H */
