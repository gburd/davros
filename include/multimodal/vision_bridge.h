#ifndef TN_VISION_BRIDGE_H
#define TN_VISION_BRIDGE_H

#include "core/config.h"
#include "core/moe_config.h"
#include "core/run_state.h"
#include "core/weights.h"
#include "threading/thread_pool.h"

#include <stdatomic.h>

/**
 * Context holding the final projected vision embeddings ready for LLM processing.
 */
typedef struct {
    int num_patches;         /* Number of image patches */
    int embed_dim;           /* Must perfectly match Config->dim */
    float *patch_embeddings; /* [num_patches * embed_dim] */
} VisionContext;

/**
 * Sequentially copies each visual patch embedding into the LLM's scratch vector and
 * runs the standard forward pass to populate the AI's short-term KV memory.
 *
 * @param s RunState (modified in-place, advances current_pos)
 * @param p LLM Config
 * @param w LLM Weights
 * @param mc The model's MoE configuration (NULL for a dense model)
 * @param v Vision Context containing projected embeddings
 * @param tp Thread Pool
 * @param progress Non-NULL: xtc_clock_mono() is stored here after each
 *        forward pass, as generate_ex does (the engine's hang watchdog)
 * @return 0, or -1 (embed_dim mismatch, a layer that could not run, or a
 *         --remote-layers worker failed)
 */
int inject_vision_into_kv_cache(RunState *s, Config *p, TransformerWeights *w,
                                const MoEConfig *mc, const VisionContext *v, ThreadPool *tp,
                                atomic_llong *progress);

#endif /* TN_VISION_BRIDGE_H */
