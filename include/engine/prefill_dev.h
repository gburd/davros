#ifndef DAVROS_ENGINE_PREFILL_DEV_H
#define DAVROS_ENGINE_PREFILL_DEV_H

/*
 * engine/prefill_dev: a prefill device beside the CPU (ROADMAP 5.7,
 * docs/design/npu-openvino.md). A prefill part (DvBackendOps.prefill_begin,
 * the davros-openvino module on an NPU) runs one sequence's prompt chunk
 * through every layer and keeps no KV; the sequence's KV stays in its
 * host RunState, where the CPU decodes from. This file is the glue: the
 * KV callbacks over a RunState, and one chunk run end to end (embed, the
 * device, the KV handed back, the final norm and classifier for the last
 * row), so the batch core and the tests share it.
 *
 * The host KV must be F32 (--kv-type f32, the default) and contiguous or
 * paged; a quantized KV is refused (prefill_dev_supported).
 */

#include "backend/backend.h"
#include "core/run_state.h"
#include "speculative/spec_scratch.h"
#include "threading/thread_pool.h"

/* NULL when a prefill part can write into s's KV, else why not. */
const char *prefill_dev_supported(const RunState *s);

/* One chunk in flight (caller-owned, alive from begin to end). */
typedef struct {
    const DvBackendOps *ops;
    DvPart             *p;
    RunState           *s;
    int                 pos0, n, n_kv, hd, dim;
} PrefillDevRun;

/* Starts tokens[0 .. n) of the sequence in s, at positions pos0 .. pos0 +
 * n - 1, on part p of ops (a prefill part): embeds them and hands them to
 * the device, which reads the past KV from s now. Returns 0 (call
 * prefill_dev_end before touching s again), 1 when the part declined the
 * chunk (no graph ready for it: nothing changed, run it elsewhere), -1 on
 * failure. */
int prefill_dev_begin(PrefillDevRun *run, const DvBackendOps *ops, DvPart *p, RunState *s,
                      const int *tokens, int n, int pos0, const Config *cfg, const TransformerWeights *w);

/* Waits for the chunk; its K and V land in s's KV. With logits set, the
 * last row's logits ([vocab]) from the host head (final norm and
 * classifier with the CPU's kernels, sb's first row as scratch, on tp).
 * Returns 0, or -1 on failure. */
int prefill_dev_end(PrefillDevRun *run, const Config *cfg, const TransformerWeights *w,
                    SpecBatchScratch *sb, ThreadPool *tp, float *logits);

#endif /* DAVROS_ENGINE_PREFILL_DEV_H */
