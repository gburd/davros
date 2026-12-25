#ifndef DAVROS_ENGINE_HOST_FFN_H
#define DAVROS_ENGINE_HOST_FFN_H

/*
 * engine/host_ffn: the host's half of the MoE split (ROADMAP 5.4,
 * docs/design/moe-split.md). A GPU part runs attention and the dense parts
 * of every layer it holds, and hands the hidden states of each
 * routed-expert layer it was told to leave on the host to HostFfn's run
 * callback (DvHostFfn, backend/backend.h), which adds that layer's FFN
 * (RMSNorm, router, the picked experts, a shared expert, the residual; and
 * Gemma 4's dense branch beside the experts and its layer output scale)
 * with the CPU's own batched kernels (ffn_forward_batch). Qwen4's layer
 * (w->q4) differs: x is its FFN mixer's output and run leaves the FFN's
 * output there, with no norm and no residual (moe_ffn.c). Those experts'
 * weights stay in the model's mmap: they never take device memory.
 *
 * The callback runs on the GPU part's device thread, inside its begin, and
 * dispatches on the SIMD pool it was made with. That thread must be the
 * pool's only dispatcher while it runs: no CPU part may run beside the GPU
 * part on another thread (the CLI makes the split a single GPU part).
 *
 * Each row gets the bits the CPU's batched FFN gives it whatever the
 * step's other rows (moe_ffn_forward_rows). Its input is the GPU's
 * attention output, so the split's text is neither the CPU's nor the GPU
 * alone's.
 */

#include "backend/backend.h"
#include "core/config.h"
#include "core/moe_config.h"
#include "core/run_state.h"
#include "core/weights.h"
#include "speculative/spec_scratch.h"
#include "threading/thread_pool.h"

#include <stdatomic.h>

typedef struct {
    DvHostFfn                 ffn;      /* what DvPartSpec.host_ffn points at */
    unsigned char            *layers;   /* [n_layers] ffn.layers */
    unsigned char            *partial_ok;   /* [n_layers] ffn.partial_ok */
    int                      *pick;     /* [max_rows][top_k] run_cached's routing */
    float                    *wgt;      /* [max_rows][top_k] its weights */
    const Config             *cfg;
    const TransformerWeights *w;
    const MoEConfig          *mc;
    ThreadPool               *tp;
    SpecBatchScratch          sb;       /* max_rows rows of scratch */
    RunState                  rs;       /* one-row scratch for a layer without fused kernels */
    int                       max_rows;
    /* ffn.stream_rows points here: DV_STREAM_FIXED (the device's fixed
     * count) unless DAVROS_MOE_STREAM_ROWS says otherwise (0: never, N, or
     * -1 measure); the device part writes what it uses. */
    int                       stream_rows;
    int                       stream_asked;   /* stream_rows as init set it, before the part */
    /* ffn.groups_rows points here: -1 (the device measures) unless the
     * caller set a cached decision; the device writes what it uses. */
    int                       groups_rows;
    /* Layer runs since init (the device thread writes it; logs read it as
     * a rough figure), and the nanoseconds inside them, which /metrics
     * reads from another thread as cpu0's busy time in a MoE split. */
    unsigned long long        calls;
    atomic_llong              busy_ns;
    atomic_llong              stream_gets;   /* experts the device read through ffn.expert_get */
    /* ffn.shared_used points here: the host layers whose shared expert the
     * device part runs (row 5-305); run_cached reads on_dev's shared entry
     * only when it is above 0. */
    int                       shared_used;
} HostFfn;

/* Sets up h to run the FFN of the routed-expert layers among the model's
 * first n_first layers (llama.cpp's --n-cpu-moe N; n_first >= n_layers:
 * every MoE layer, --cpu-moe). max_rows: the most rows a step holds.
 * Prompt steps may stream the experts to the device (DvHostFfn): from the
 * device's fixed row count, or DAVROS_MOE_STREAM_ROWS (0: never).
 * Returns 0, or -1 on bad arguments or out of memory (h is then empty and
 * host_ffn_free is safe). The model and tp must outlive h. */
int  host_ffn_init(HostFfn *h, const Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                   ThreadPool *tp, int max_rows, int n_first);
/* host_ffn_init for the routed-expert layers l with layers[l] set
 * (--override-tensor), whatever their position. */
int  host_ffn_init_mask(HostFfn *h, const Config *cfg, const TransformerWeights *w,
                        const MoEConfig *mc, ThreadPool *tp, int max_rows,
                        const unsigned char *layers);
void host_ffn_free(HostFfn *h);

/* The layers whose FFN h runs. */
int  host_ffn_count(const HostFfn *h);

/* NULL when the host can run the FFN of this model's routed-expert layers
 * for a device part (a MoE model the batch core serves), else why not. */
const char *host_ffn_model_ok(const TransformerWeights *w, const MoEConfig *mc);

#endif /* DAVROS_ENGINE_HOST_FFN_H */
