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
    double              t0;   /* seconds (monotonic) when the device took the chunk */
    double              t1;   /* when prefill_dev_end had its output back */
    int                 exact;    /* t1 - t0 is the device's time: the caller's own work
                                   * before prefill_dev_end took under half of it; else
                                   * an upper bound (the device finished earlier) */
    /* The module's wait when it handed one over (prefill_dev_begin's f
     * runs it through prefill_dev's own, which stamps tw at its first call
     * and td when it returned done: the times prefill_dev_end reads in
     * place of its own when the wait ran before it). */
    DvWaitFn            wfn;
    void               *warg;
    double              tw, td;
} PrefillDevRun;

/* Starts tokens[0 .. n) of the sequence in s, at positions pos0 .. pos0 +
 * n - 1, on part p of ops (a prefill part): embeds them and hands them to
 * the device, which reads the past KV from s now. Returns 0 (call
 * prefill_dev_end before touching s again), 1 when the part declined the
 * chunk (no graph ready for it: nothing changed, run it elsewhere), -1 on
 * failure. f takes the chunk's wait when the module hands it over
 * (dv_part_prefill_begin): the caller then waits on f (dv_fence_wait_any)
 * before prefill_dev_end. */
int prefill_dev_begin(PrefillDevRun *run, const DvBackendOps *ops, DvPart *p, RunState *s,
                      const int *tokens, int n, int pos0, const Config *cfg,
                      const TransformerWeights *w, DvFence *f);

/* Waits for the chunk; its K and V land in s's KV. With logits set, the
 * last row's logits ([vocab]) from the host head (final norm and
 * classifier with the CPU's kernels, sb's first row as scratch, on tp).
 * Returns 0, or -1 on failure. */
int prefill_dev_end(PrefillDevRun *run, const Config *cfg, const TransformerWeights *w,
                    SpecBatchScratch *sb, ThreadPool *tp, float *logits);

/* The fewest rows a prompt chunk must have to run on the prefill device
 * (row 5-47): the smallest k in [lo, hi] for which the CPU's prompt step
 * of k rows (cpu_w + k * cpu_r seconds, its fitted line) takes at least
 * the device's chunk (dev_s seconds, whatever its rows: a fixed-shape
 * graph). hi when even a full chunk is cheaper on the CPU. 0 when a cost
 * is not known (dev_s or cpu_r not above 0): keep the floor there is. */
int prefill_dev_floor(double dev_s, double cpu_w, double cpu_r, int lo, int hi);

/* Whether the prefill device is off (row 5-48), from its chunk's time
 * dev_s and the CPU's step over as many rows cpu_s, off its state now: it
 * turns off when dev_s is over PREFILL_OFF_MARGIN times cpu_s and back on
 * once dev_s is at most cpu_s (each change moves new requests' KV to
 * another cache key, so it should not flip on noise). A cost not known
 * (not above 0) keeps off as it is. */
#define PREFILL_OFF_MARGIN 1.1
int prefill_dev_off(double dev_s, double cpu_s, int off);
/* While off, one prompt chunk in this many the CPU runs goes to the device
 * as a probe (the batch core, row 5-48): at most one device chunk's time
 * in that many CPU chunks. */
#define PREFILL_PROBE_CHUNKS 32

/* The device's chunk time after one more chunk took s seconds (row 5-47):
 * an average (0.7 est + 0.3 s). A chunk collected after the device had
 * finished (exact 0: the CPU's rows beside it ran longer) gives only an
 * upper bound, which can lower est but neither raise nor start it. */
double prefill_dev_cost(double est, double s, int exact);

#endif /* DAVROS_ENGINE_PREFILL_DEV_H */
