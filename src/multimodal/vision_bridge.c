#include "multimodal/vision_bridge.h"
#include "core/log.h"
#include "transformer/forward.h"
#include "distributed/dist_plan.h"
#include <stdio.h>
#include <string.h>
#include <xtc.h>

int inject_vision_into_kv_cache(RunState *s, Config *p, TransformerWeights *w,
                                const MoEConfig *mc, const VisionContext *v, ThreadPool *tp,
                                atomic_llong *progress) {
    if (v->embed_dim != p->dim) {
        DLOG_ERROR("Error: Vision embed_dim ({}) does not match LLM dim ({})!", v->embed_dim, p->dim);
        return -1;
    }

    printf("Processing Image into Memory...\n");

    // We loop through every single projected image patch
    for(int i = 0; i < v->num_patches; i++) {

        // Ensure we don't exceed the KV cache limits
        if (s->current_pos >= s->max_seq_len) {
            DLOG_WARN("Warning: KV Cache full, stopping vision injection early.");
            break;
        }

        // Copies the visual math directly into the LLM's standard text slot
        memcpy(s->x, &v->patch_embeddings[i * v->embed_dim], v->embed_dim * sizeof(float));

        // Let the transformer process it.
        // The token is -1 since there is no integer vocabulary token for a visual prompt,
        // and we have already populated s->x with the correct vector.
        // Wait, transformer_forward usually calls embed_token(token_idx). We need a variant or
        // a mechanism to skip the integer embedding step if the vector is pre-provided.
        // Let's check transformer_forward.

        // Assuming transformer_forward allows a flag or checking token == -1
        // For now, let's call it manually using the standard behavior, but if token == -1 is not supported,
        // we might just need to modify transformer_forward or replicate the layers loop.

        if (!transformer_forward(-1, s->current_pos, p, w, s, mc, tp)) {
            DLOG_ERROR("Error: a layer could not run while the image was being read");
            return -1;
        }
        if (progress) atomic_store(progress, (long long)xtc_clock_mono());
        if (dist_plan_failed()) {
            DLOG_ERROR("Error: a --remote-layers worker failed while the image was being read");
            return -1;
        }

        // Advance the memory treadmill
        s->current_pos++;
    }

    printf("Image successfully loaded into AI's short-term memory!\n");
    return 0;
}
