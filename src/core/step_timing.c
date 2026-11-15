#include "core/step_timing.h"

#include <stdatomic.h>
#include <stdlib.h>
#include <time.h>

/* Summed over every thread that runs a forward pass (relaxed atomics: a
 * report taken while another thread adds can see a total and a count one
 * step apart). */
typedef struct {
    atomic_llong total_ns;
    atomic_llong count;
} TnStepTimingStat;

static int g_step_timing_enabled = -1;
static TnStepTimingStat g_step_stats[TN_STEP_COUNT];

static const char *g_step_names[TN_STEP_COUNT] = {
    "",
    "Tokenization",
    "BOS injection / chat template",
    "Token embedding",
    "Pre-attention RMSNorm",
    "Q projection",
    "KV-A compression",
    "KV-A latent norm",
    "KV-B expansion",
    "YaRN RoPE",
    "KV cache write",
    "Attention score / softmax",
    "Post-attention output / residual",
    "Pre-FFN RMSNorm",
    "Dense FFN",
    "MoE routing",
    "MoE routed experts",
    "Shared expert",
    "Final RMSNorm",
    "LM head",
    "Greedy sampling",
    "EOS check",
    "DeltaNet conv1d",
    "DeltaNet delta-rule recurrence",
    "Speculative: draft phase",
    "Speculative: verify batch",
    "Speculative: accept/reject",
    "Speculative: commit",
};

int tn_step_timing_enabled(void) {
    if (g_step_timing_enabled < 0) {
        const char *env = getenv("TN_STEP_TIMING");
        g_step_timing_enabled = (env && env[0] == '1') ? 1 : 0;
    }
    return g_step_timing_enabled;
}

int64_t tn_step_timing_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

void tn_step_timing_reset(void) {
    if (!tn_step_timing_enabled()) return;
    for (int i = 0; i < TN_STEP_COUNT; i++) {
        atomic_store_explicit(&g_step_stats[i].total_ns, 0, memory_order_relaxed);
        atomic_store_explicit(&g_step_stats[i].count, 0, memory_order_relaxed);
    }
}

void tn_step_timing_add(TnStepTimingId step, int64_t ns) {
    if (!tn_step_timing_enabled()) return;
    if (step <= 0 || step >= TN_STEP_COUNT) return;
    if (ns < 0) return;
    atomic_fetch_add_explicit(&g_step_stats[step].total_ns, ns, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_step_stats[step].count, 1, memory_order_relaxed);
}

const char *tn_step_timing_name(TnStepTimingId step) {
    if (step <= 0 || step >= TN_STEP_COUNT) return "";
    return g_step_names[step];
}

void tn_step_timing_report(FILE *out) {
    if (!tn_step_timing_enabled() || !out) return;
    fprintf(out, "\n[STEP_TIMING_BEGIN]\n");
    for (int step = 1; step < TN_STEP_COUNT; step++) {
        long long count = atomic_load_explicit(&g_step_stats[step].count, memory_order_relaxed);
        double total_ms =
            (double)atomic_load_explicit(&g_step_stats[step].total_ns, memory_order_relaxed) / 1e6;
        double avg_ms = count > 0 ? total_ms / (double)count : 0.0;
        fprintf(out,
                "step=%d name=\"%s\" total_ms=%.6f count=%lld avg_ms=%.6f\n",
                step,
                g_step_names[step],
                total_ms,
                count,
                avg_ms);
    }
    fprintf(out, "[STEP_TIMING_END]\n");
}
