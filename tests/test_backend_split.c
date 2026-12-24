/*
 * tests/test_backend_split.c: a model split into two parts by layer range
 * (backend/backend.h, 2026-11-15) against the model on one device.
 *
 * Model: DAVROS_TEST_MODEL or models/smollm2-q8_0.gguf (skipped when
 * absent). The split point k is the middle layer (DAVROS_SPLIT_K
 * overrides).
 *
 * Checked:
 *   1. CPU [0, k) + CPU [k, n) vs one CPU part [0, n): the bits of the
 *      logits are identical, for a prefill step mixing two slots and for
 *      32 greedy decode steps (same tokens).
 *   2. With a Vulkan device (davros-vulkan.so beside this binary, in build/
 *      or in $DAVROS_BACKEND_PATH; skipped without one): CPU [0, k) + GPU
 *      [k, n) vs the whole model on the GPU: logits within test_vk_model's
 *      bounds (relative L2 1e-3, 1e-2 with cooperative matrices) and the
 *      same greedy 32 tokens; the GPU part's device counts a busy step for
 *      each of the split's steps. DAVROS_VK_DEVICE=n picks the device.
 *      With F32 KV on the GPU (DAVROS_VK_KV=f32) and f32 activations on
 *      both, the split's greedy text on 3 prompts in the model's own
 *      tokenizer x 32 tokens equals the whole model's on one CPU part (a
 *      QK-norm model's first k layers run through the wide-head path),
 *      but for at most one prompt that leaves it at a near tie; the same
 *      on CUDA (F16 KV) when davros-cuda.so loads.
 *   3. Each backend's kv_bytes_per_pos (the CLI's context sizing) matches
 *      the KV its part_create allocates: the CPU at --kv-type, the GPU with
 *      F16, with F32 (DAVROS_VK_KV=f32) and with 8-bit (--kv-type i8)
 *      elements.
 *   4. DAVROS_SPLIT_BENCH=1: decode tok/s at 1 and 16 rows for the whole
 *      model on the CPU, on the GPU, and split (printed, not checked);
 *      DAVROS_SPLIT_THREADS sets the CPU pool (default 4).
 *
 * Parts 1 and 2 also check that a part's output is right when its rows'
 * slots and positions differ (two sequences in one step). Without a
 * model, the CPU part's refusals: supported() takes QK-norm models and
 * refuses routed experts, MLA and linear attention; part_create refuses a
 * wide-head range that cannot run alone (Gemma 4's per-layer embeddings
 * past layer 0, a layer reading the KV of a layer before the range, a
 * slice of Gemma 3n). With a Gemma 4 model that has per-layer embeddings
 * (E2B, E4B), parts 1-4 are replaced by the check that the CPU's and the
 * GPU's parts both refuse a range past layer 0.
 *
 * With a MoE model (DAVROS_TEST_MODEL=TinyMixtral-4x248M-MoE.Q4_K_M.gguf),
 * which the CPU parts do not take, part 5 replaces 1-4: the MoE split
 * (DvPartSpec.host_ffn, engine/host_ffn) on the Vulkan device, the FFN of
 * every routed-expert layer on the host (--cpu-moe) and of the first half
 * (--n-cpu-moe n/2), against the whole model on the GPU: the median row's
 * logits within 2e-2, or within the CPU's own whole model's distance from
 * the GPU's where the CPU's parts take the model and that is larger
 * (trace_match, cpu_whole_bound), the same picks wherever the whole
 * model's are not near ties, less device memory, and the host ran each of
 * its layers once per step. Both slots decode (two rows a step) on the
 * whole model's tokens, each slot is compared alone, and every row the
 * host returns has the bits of that row's FFN run alone (RowCheck).
 * Each split also runs its steps in two groups of rows (DAVROS_VK_MOE_GROUPS=16, and as the
 * part measures, and on a context without a sync_file: DAVROS_VK_NO_FENCE_FD=1), which must
 * give the one-group split's logits bit for bit. And with a
 * hot-expert cache (DvHostFfn.cache_bytes: room for half of each layer's experts), in one group
 * and in two, against the uncached split by slot_match's bounds; the cache must stay within its
 * bytes and serve picks (partial host runs).
 * Gemma 4 26B-A4B's layout (a dense branch beside the experts, the host's layer output
 * scale) takes the split's checks but the streamed and cached ones, which it refuses: the
 * cached split must make no cache. Its tiny test model in F32 (g4m2-f32): a quantized one's
 * random router flips picks under the host's 8-bit activations past slot_match's median.
 * Then the split with every step streamed (DvHostFfn.stream_rows 1: the host layers'
 * experts copied to the GPU each step and run there): the GPU's own
 * kernels on the same weights, so the logits equal the whole model's bit
 * for bit and the host runs no layer.
 */
#include "test_harness.h"
#include <xtc.h>
#include "backend/backend.h"
#include "backend/cpu_backend.h"
#include "cli/model_load.h"
#include "engine/host_ffn.h"
#include "kv_cache/kv_quant_ops.h"
#include "kv_cache/kv_strategy.h"
#include "math/simd_dispatch.h"
#include "speculative/spec_scratch.h"
#include "threading/thread_pool.h"
#include "transformer/dense_matmul_dispatch.h"
#include "transformer/ffn.h"
#include "transformer/forward.h"
#include "transformer/gemma3n.h"
#include "transformer/gemma4.h"
#include "transformer/moe_stream.h"
#include "tokenizer/tokenizer.h"
#include "tokenizer/tokenizer_gguf.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

enum { SEQ = 128, ROWS = 16, DECODE = 32 };

static LoadedModel M;
static ThreadPool *TP;
static int V;

/* A model placed as parts, with the device each part was opened on. */
typedef struct {
    const DvBackendOps *ops[2];
    DvDevice           *dev[2];
    DvPart             *part[2];
    int                 n;
    int                 kv_blocks;   /* the parts' DvPartSpec.kv_blocks (0: the fixed table) */
} Placement;

/* A paged placement's block tables: slots 0 and 1, out of id order, so a
 * block read through the wrong row or as the slot's fixed block shows. */
static const int TBL0[8] = { 5, 2, 7, 1, 9, 11, 13, 15 }, TBL1[8] = { 0, 6, 3, 4, 8, 10, 12, 14 };
static const int *const TBLS[2] = { TBL0, TBL1 };
enum { PAGED_BLOCKS = 16 };

static void placement_free(Placement *pl) {
    for (int i = pl->n - 1; i >= 0; i--) {
        pl->ops[i]->part_free(pl->part[i]);
        (pl->ops[i]->close)(pl->dev[i]);
    }
    pl->n = 0;
}

/* The device index to open on ops: DAVROS_VK_DEVICE for the GPU. */
static int dev_index(const DvBackendOps *ops) {
    const char *dv = getenv("DAVROS_VK_DEVICE");
    return ops == dv_backend_cpu() || !dv ? -1 : atoi(dv);
}

/* Adds layers [l0, l1) on ops' device with `slots` KV regions. Returns 0,
 * or -1 (reason printed). */
static int place_n(Placement *pl, const DvBackendOps *ops, int l0, int l1, int slots) {
    char err[256] = "";
    DvDevice *d = ops->open(dev_index(ops), err, sizeof(err));
    if (!d) { printf("  (%s: %s)\n", ops->name, err); return -1; }
    const char *why = ops->supported(d, &M.config, &M.weights, &M.moe_config);
    DvPartSpec spec = { l0, l1, slots, SEQ, ROWS, &M.moe_config, NULL, DV_ATTN_HEAD, NULL,
                        pl->kv_blocks, 0 };
    DvPart *p = why ? NULL : ops->part_create(d, &M.config, &M.weights, &spec, err, sizeof(err));
    if (!p) {
        printf("  (%s layers %d-%d: %s)\n", ops->name, l0, l1 - 1, why ? why : err);
        (ops->close)(d);
        return -1;
    }
    pl->ops[pl->n] = ops;
    pl->dev[pl->n] = d;
    pl->part[pl->n] = p;
    pl->n++;
    return 0;
}

static int place(Placement *pl, const DvBackendOps *ops, int l0, int l1) {
    return place_n(pl, ops, l0, l1, 2);
}

/* One step through the placement; the last part's output (logits rows of
 * the rows that want them). NULL on a failure. */
static float *run(const Placement *pl, const DvStep *s) {
    int fd = -1;
    if (dv_parts_begin(pl->ops, pl->part, pl->n, s, &fd) != 0) return NULL;
    if (fd >= 0 && dv_fence_wait(fd) != 0) return NULL;
    return pl->ops[pl->n - 1]->end(pl->part[pl->n - 1]);
}

static int argmax(const float *x, int n) {
    int b = 0;
    for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i;
    return b;
}

static double rel_l2(const float *a, const float *b, int n) {
    double num = 0, den = 0;
    for (int i = 0; i < n; i++) { double d = (double)a[i] - b[i]; num += d * d; den += (double)b[i] * b[i]; }
    return sqrt(num / (den > 0 ? den : 1));
}

/* The trace of a placement: the prefill step's two logits rows (slot 0's
 * 6 tokens, slot 1's 3, mixed in one step) and DECODE greedy tokens of
 * slot 0 after it, with their logits. With `both`, each decode step holds
 * slot 1's next token too (two rows), and decode1 and tokens1 are slot
 * 1's. */
typedef struct {
    float *prefill;            /* [2][V] */
    float *decode;             /* [DECODE][V] */
    float *decode1;            /* [DECODE][V], with both */
    int    tokens[DECODE];
    int    tokens1[DECODE];
    int    ok;
} Trace;

static void trace_free(Trace *t) { free(t->prefill); free(t->decode); free(t->decode1); }

/* With force, each decode step feeds force's tokens (its greedy picks)
 * instead of the placement's own, so both traces see the same contexts and
 * a near tie cannot send them down different text; tokens and tokens1 are
 * still the placement's own picks. */
static Trace trace_rows(const Placement *pl, int both, const Trace *force) {
    Trace t;
    memset(&t, 0, sizeof(t));
    t.prefill = (float *)malloc((size_t)2 * V * sizeof(float));
    t.decode = (float *)malloc((size_t)DECODE * V * sizeof(float));
    t.decode1 = both ? (float *)malloc((size_t)DECODE * V * sizeof(float)) : NULL;
    if (!t.prefill || !t.decode || (both && !t.decode1)) return t;
    static const int tk[9] = { 1, 504, 3458, 314, 260, 3575, 1, 9690, 314 };
    static const int ps[9] = { 0, 1, 2, 3, 4, 5, 0, 1, 2 }, sl[9] = { 0, 0, 0, 0, 0, 0, 1, 1, 1 };
    static const unsigned char wt[9] = { 0, 0, 0, 0, 0, 1, 0, 0, 1 };
    const int *rt[9];
    for (int r = 0; r < 9; r++) rt[r] = TBLS[sl[r]];
    DvStep s = { 9, tk, NULL, ps, sl, wt, NULL, NULL, pl->kv_blocks ? rt : NULL, NULL };
    float *l = run(pl, &s);
    if (!l) return t;
    memcpy(t.prefill, l, (size_t)2 * V * sizeof(float));
    const float *fp = force ? force->prefill : l;
    int tok[2] = { argmax(fp, V), argmax(fp + V, V) };
    for (int i = 0; i < DECODE; i++) {
        int pos[2] = { 6 + i, 3 + i }, slot[2] = { 0, 1 };
        DvStep d = { both ? 2 : 1, tok, NULL, pos, slot, NULL, NULL, NULL,
                     pl->kv_blocks ? TBLS : NULL, NULL };
        l = run(pl, &d);
        if (!l) return t;
        memcpy(t.decode + (size_t)i * V, l, (size_t)V * sizeof(float));
        tok[0] = t.tokens[i] = argmax(l, V);
        if (both) {
            memcpy(t.decode1 + (size_t)i * V, l + V, (size_t)V * sizeof(float));
            tok[1] = t.tokens1[i] = argmax(l + V, V);
        }
        if (force) {
            tok[0] = force->tokens[i];
            tok[1] = force->tokens1[i];
        }
    }
    t.ok = 1;
    return t;
}

static Trace trace(const Placement *pl) { return trace_rows(pl, 0, NULL); }

/* The CPU part's refusals, without a model: supported() takes a QK-norm
 * (wide-head) model and routed experts, and refuses MLA, recurrent layers
 * and shared experts; part_create refuses a wide-head range that cannot
 * run alone: Gemma 4's per-layer embeddings past layer 0, a layer reading
 * the KV of a layer before the range, and a slice of Gemma 3n's AltUp
 * stack. */
static void test_cpu_refusals(void) {
    const DvBackendOps *cpu = dv_backend_cpu();
    Config c;
    TransformerWeights w;
    MoEConfig mc;
    memset(&c, 0, sizeof(c));
    memset(&w, 0, sizeof(w));
    memset(&mc, 0, sizeof(mc));
    c.n_layers = 4;
    TEST_ASSERT(cpu->supported(NULL, &c, &w, &mc) == NULL, "CPU part: a dense model runs");
    mc.has_qk_norm = 1;
    mc.attn_head_dim = 64;
    TEST_ASSERT(cpu->supported(NULL, &c, &w, &mc) == NULL,
                "CPU part: a QK-norm (wide-head) model runs");
    MoEConfig moe = mc;
    moe.is_moe = true;
    TEST_ASSERT(cpu->supported(NULL, &c, &w, &moe) == NULL, "CPU part: routed experts run");
    static const struct { int shared, mla, lin, sconv; const char *what; } bad[] = {
        { 1, 0, 0, 0, "shared experts" }, { 0, 1, 0, 0, "MLA" },
        { 0, 0, 1, 0, "linear attention" }, { 0, 0, 0, 1, "LFM2's short convolutions" },
    };
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        MoEConfig m = mc;
        m.is_moe = bad[i].shared != 0;
        m.n_shared_experts = bad[i].shared;
        m.has_mla = bad[i].mla;
        m.has_linear_attn = bad[i].lin;
        m.sconv_layers = bad[i].sconv ? 0x5u : 0u;
        char what[96];
        snprintf(what, sizeof(what), "CPU part: %s refused", bad[i].what);
        const char *why = cpu->supported(NULL, &c, &w, &m);
        TEST_ASSERT(why != NULL, what);
        /* LFM2's reason names the model and where it runs instead (Qwen3.5's form). */
        if (bad[i].sconv)
            TEST_ASSERT(why && strstr(why, "LFM2") && strstr(why, "whole model fits"),
                        "CPU part: LFM2's refusal says it runs whole on the GPU or on the CPU");
    }
    char err[256] = "";
    DvDevice *d = cpu->open(0, err, sizeof(err));
    TEST_ASSERT(d != NULL, "open the CPU device");
    if (!d) return;
    /* Gemma 4's layout: every other layer slides, layers from kv_layers on
     * read the last such layer's KV before kv_layers. */
    c.dim = 64; c.n_heads = 4; c.n_kv_heads = 2; c.vocab_size = 8;
    c.swa_window = 16; c.swa_pattern = 2;
    struct { int l0, l1, ple, kv_layers, g3n; const char *want, *what; } cases[] = {
        { 2, 4, 8, 0, 0, "per-layer embeddings", "per-layer embeddings past layer 0" },
        { 2, 4, 0, 2, 0, "reads the KV", "a layer reading the KV of a layer before the range" },
        { 0, 2, 0, 0, 1, "AltUp", "a slice of Gemma 3n's layers" },
    };
    Gemma3nWeights g3n;
    memset(&g3n, 0, sizeof(g3n));
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        Config ci = c;
        TransformerWeights wi = w;
        ci.ple_dim = cases[i].ple;
        ci.kv_layers = cases[i].kv_layers;
        wi.g3n = cases[i].g3n ? &g3n : NULL;
        DvPartSpec spec = { cases[i].l0, cases[i].l1, 1, 16, 2, &mc, NULL, DV_ATTN_HEAD, NULL,
                            0, 0 };
        err[0] = '\0';
        DvPart *p = cpu->part_create(d, &ci, &wi, &spec, err, sizeof(err));
        char what[128 + sizeof(err)];
        snprintf(what, sizeof(what), "CPU part refuses %s (%s)", cases[i].what, err);
        TEST_ASSERT(p == NULL && strstr(err, cases[i].want) != NULL, what);
        cpu->part_free(p);
    }
    (cpu->close)(d);
}

static void test_cpu_split(int k) {
    const DvBackendOps *cpu = dv_backend_cpu();
    Placement whole = { 0 }, split = { 0 };
    int n = M.config.n_layers;
    TEST_ASSERT(place(&whole, cpu, 0, n) == 0, "whole model on one CPU part");
    TEST_ASSERT(place(&split, cpu, 0, k) == 0 && place(&split, cpu, k, n) == 0, "CPU split in two parts");
    if (whole.n == 1 && split.n == 2) {
        Trace a = trace(&whole), b = trace(&split);
        TEST_ASSERT(a.ok && b.ok, "both placements ran");
        if (a.ok && b.ok) {
            TEST_ASSERT(memcmp(a.prefill, b.prefill, (size_t)2 * V * sizeof(float)) == 0,
                        "CPU split: prefill logits bit-identical to one part");
            TEST_ASSERT(memcmp(a.decode, b.decode, (size_t)DECODE * V * sizeof(float)) == 0,
                        "CPU split: 32 decode steps' logits bit-identical to one part");
            TEST_ASSERT(memcmp(a.tokens, b.tokens, sizeof(a.tokens)) == 0, "CPU split: same 32 tokens");
        }
        trace_free(&a);
        trace_free(&b);
    }
    placement_free(&whole);
    placement_free(&split);
}

/* ops' split at k with paged parts (blocks taken out of id order, slot 1's
 * interleaved with slot 0's) against the same split with the fixed table:
 * the same logits, bit for bit, and the parts report their blocks. */
static void test_paged_split(const DvBackendOps *ops, int k, const char *what) {
    const DvBackendOps *cpu = dv_backend_cpu();
    Placement fixed = { 0 }, paged = { 0 };
    paged.kv_blocks = PAGED_BLOCKS;
    int n = M.config.n_layers;
    if (place(&fixed, cpu, 0, k) != 0 || place(&fixed, ops, k, n) != 0 ||
        place(&paged, cpu, 0, k) != 0 || place(&paged, ops, k, n) != 0) {
        TEST_ASSERT(0, "paged split: parts made");
    } else {
        for (int i = 0; i < 2; i++)
            TEST_ASSERT(dv_op_has(paged.ops[i], kv_blocks) &&
                        paged.ops[i]->kv_blocks(paged.part[i]) == PAGED_BLOCKS &&
                        fixed.ops[i]->kv_blocks(fixed.part[i]) == 0,
                        "paged split: kv_blocks reports the blocks (0 for the fixed table)");
        Trace a = trace_rows(&fixed, 1, NULL), b = trace_rows(&paged, 1, NULL);
        TEST_ASSERT(a.ok && b.ok, "paged split: both placements ran");
        if (a.ok && b.ok) {
            printf("  %s paged split at %d\n", what, k);
            TEST_ASSERT(memcmp(a.prefill, b.prefill, (size_t)2 * V * sizeof(float)) == 0,
                        "paged split: prefill logits bit-identical to the fixed table");
            TEST_ASSERT(memcmp(a.decode, b.decode, (size_t)DECODE * V * sizeof(float)) == 0 &&
                        memcmp(a.decode1, b.decode1, (size_t)DECODE * V * sizeof(float)) == 0,
                        "paged split: 32 two-row decode steps' logits bit-identical");
        }
        trace_free(&a);
        trace_free(&b);
    }
    placement_free(&fixed);
    placement_free(&paged);
}

static void test_gpu_split(const DvBackendOps *vk, int k) {
    const DvBackendOps *cpu = dv_backend_cpu();
    Placement whole = { 0 }, split = { 0 };
    int n = M.config.n_layers;
    if (place(&whole, vk, 0, n) != 0) { printf("  (no usable Vulkan device) GPU split skipped\n"); return; }
    printf("  GPU: %s\n", vk->device_name(whole.dev[0]));
    TEST_ASSERT(place(&split, cpu, 0, k) == 0 && place(&split, vk, k, n) == 0, "CPU + GPU split");
    if (split.n == 2) {
        size_t whole_b = vk->part_memory(whole.part[0]), split_b = vk->part_memory(split.part[1]);
        printf("  GPU memory: whole model %.1f MB, layers %d-%d %.1f MB\n", whole_b / 1e6, k, n - 1, split_b / 1e6);
        TEST_ASSERT(split_b < whole_b, "a GPU part holds less than the whole model");
        Trace a = trace(&whole);
        /* The split's GPU part must run on the GPU: its device counts one
         * timed step per prefill and decode step (vk_busy). */
        unsigned long long ns0 = 0, st0 = 0, ns1 = 0, st1 = 0;
        vk->busy(split.dev[1], &ns0, &st0);
        Trace b = trace(&split);
        vk->busy(split.dev[1], &ns1, &st1);
        printf("  GPU part: %llu steps, %.1f ms on the device\n", st1 - st0, (double)(ns1 - ns0) / 1e6);
        TEST_ASSERT(st1 - st0 == 1 + DECODE && ns1 > ns0,
                    "the split's GPU part ran its steps on the GPU (busy steps advanced)");
        TEST_ASSERT(a.ok && b.ok, "both placements ran");
        if (a.ok && b.ok) {
            /* f16 inputs on cooperative-matrix devices (test_vk_model's bound). */
            double bound = 1e-2, worst = 0;
            for (int r = 0; r < 2; r++) {
                double e = rel_l2(b.prefill + (size_t)r * V, a.prefill + (size_t)r * V, V);
                if (e > worst) worst = e;
            }
            for (int i = 0; i < DECODE; i++) {
                double e = rel_l2(b.decode + (size_t)i * V, a.decode + (size_t)i * V, V);
                if (e > worst) worst = e;
            }
            printf("  CPU + GPU split vs GPU: worst relative L2 %.2e\n", worst);
            TEST_ASSERT(worst < bound, "CPU + GPU split: logits within the GPU tests' bound");
            int same = memcmp(a.tokens, b.tokens, sizeof(a.tokens)) == 0;
            if (!same)
                for (int i = 0; i < DECODE; i++)
                    if (a.tokens[i] != b.tokens[i]) {
                        printf("  diverged at decode step %d: gpu %d split %d\n", i, a.tokens[i], b.tokens[i]);
                        break;
                    }
            TEST_ASSERT(same, "CPU + GPU split: same greedy 32 tokens as the whole model on the GPU");
        }
        trace_free(&a);
        trace_free(&b);
    }
    placement_free(&whole);
    placement_free(&split);
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

/* A pick a placement may make differently: the reference's top two
 * logits within this many nats (TinyMixtral on the RTX 3070 Ti: 0.12 at
 * slot 1's second decode step with --n-cpu-moe n/2). */
#define TIE_MARGIN 0.5

/* The gap between x's two largest values. */
static double top2_gap(const float *x, int n) {
    float a = x[0] > x[1] ? x[0] : x[1], b = x[0] > x[1] ? x[1] : x[0];
    for (int i = 2; i < n; i++) {
        if (x[i] > a) { b = a; a = x[i]; }
        else if (x[i] > b) b = x[i];
    }
    return (double)a - b;
}

/* Greedy text of a placement for one prompt: the prompt in steps of up to
 * ROWS rows on slot 0 from position 0, then DECODE tokens, each fed back.
 * gap (when set) gets each pick's top-two margin. Returns 0, or -1 when a
 * step failed. */
static int greedy_text(const Placement *pl, const int *prompt, int n, int *out, double *gap) {
    int pos[ROWS], slot[ROWS] = { 0 };
    unsigned char want[ROWS];
    const float *l = NULL;
    for (int p0 = 0; p0 < n; p0 += ROWS) {
        const int m = n - p0 < ROWS ? n - p0 : ROWS;
        for (int r = 0; r < m; r++) {
            pos[r] = p0 + r;
            want[r] = p0 + r == n - 1;
        }
        DvStep s = { m, prompt + p0, NULL, pos, slot, want, NULL, NULL, NULL, NULL };
        l = run(pl, &s);
        if (p0 + m < n) continue;
        if (!l) return -1;
    }
    for (int i = 0; i < DECODE; i++) {
        out[i] = argmax(l, V);
        if (gap) gap[i] = top2_gap(l, V);
        if (i + 1 == DECODE) break;
        int p = n + i;
        DvStep d = { 1, &out[i], NULL, &p, slot, NULL, NULL, NULL, NULL, NULL };
        if (!(l = run(pl, &d))) return -1;
    }
    return 0;
}

/* The split's greedy text against the CPU alone's (the whole model in one
 * CPU part), on 3 prompts of the model's own tokenizer x DECODE tokens:
 * the CPU's first k layers, then the device's, must write what the CPU
 * writes. The caller sets f32 activations on both sides and the widest KV
 * the device keeps; the device's arithmetic still differs from the CPU's
 * (ROADMAP 3.18 promises equal text only within one kernel choice), so a
 * prompt may leave the CPU's text only at a near tie, the CPU's top two
 * within TIE_MARGIN, and at most one prompt may. A part that runs a layer
 * wrong leaves it at once with a clear margin. */
static void test_split_text(const DvBackendOps *ops, int k) {
    static const char *const prompts[3] = {
        "The capital of France is",
        "Here is a short poem about the sea:",
        "def fibonacci(n):",
    };
    static Tokenizer T;
    memset(&T, 0, sizeof(T));
    if (tokenizer_load_from_gguf(&T, &M.gguf_hdr) != TN_OK) {
        printf("  (no tokenizer in the file) split text skipped\n");
        return;
    }
    const DvBackendOps *cpu = dv_backend_cpu();
    const int n_l = M.config.n_layers;
    Placement whole = { 0 }, split = { 0 };
    if (place(&whole, cpu, 0, n_l) != 0 || place(&split, cpu, 0, k) != 0 ||
        place(&split, ops, k, n_l) != 0) {
        printf("  (no CPU + %s placement) split text skipped\n", ops->name);
        placement_free(&whole);
        placement_free(&split);
        tokenizer_free(&T);
        return;
    }
    int same = 0, ties = 0, clear = 0;
    for (int i = 0; i < 3; i++) {
        int ids[64], n = 0;
        int bos = M.config.bos_token_id >= 0 ? M.config.bos_token_id : T.bos_token_id;
        if (T.add_bos_token && bos >= 0) ids[n++] = bos;
        const int got = tokenizer_encode(&T, prompts[i], strlen(prompts[i]), ids + n, 64 - n);
        n = got < 0 ? 0 : n + got;
        int a[DECODE], b[DECODE];
        double gap[DECODE];
        if (n < 1 || n + DECODE > SEQ || greedy_text(&whole, ids, n, a, gap) != 0 ||
            greedy_text(&split, ids, n, b, NULL) != 0) {
            printf("  prompt %d: a step failed\n", i);
            continue;
        }
        int at = 0;
        while (at < DECODE && a[at] == b[at]) at++;
        if (at == DECODE) {
            same++;
            continue;
        }
        if (gap[at] < TIE_MARGIN) ties++;
        else clear++;
        printf("  prompt %d: the split's text leaves the CPU's at token %d (%d against %d, "
               "the CPU's margin %.3f)\n", i, at, b[at], a[at], gap[at]);
    }
    printf("  CPU layers 0-%d + %s layers %d-%d: %d of 3 prompts x %d tokens as the CPU "
           "alone, %d leave it at a near tie\n", k - 1, ops->name, k, n_l - 1, same, DECODE,
           ties);
    TEST_ASSERT(clear == 0 && same + ties == 3 && ties <= 1,
                "CPU + device split: the CPU's greedy text on 3 prompts (one near tie at most)");
    placement_free(&whole);
    placement_free(&split);
    tokenizer_free(&T);
}

/* The median row's bound in slot_match, per slot: 2e-2, or the CPU's own
 * whole model's median distance from the GPU's where that is larger
 * (cpu_whole_bound). */
static double g_split_bound[2] = { 2e-2, 2e-2 };

/* The MoE split's logits against the whole model on the GPU, each slot
 * alone, on the whole model's tokens (trace_rows' force): the median
 * row's relative L2 within g_split_bound, and the same pick wherever the
 * whole model's top two are more than TIE_MARGIN apart. Not every row
 * within it: the host's experts run on 8-bit activations (Q8_K) and the
 * GPU's on f32, so a near-tied router pick flips now and then and moves
 * that row's logits by 1e-1 (TinyMixtral: 1 to 6 of the 34 rows above
 * 1e-2, the median 7e-3). A segment wired wrong moves every row; a row
 * handed over wrong moves that slot's rows (both slots decode, so the
 * second row of each step is one). The host's rows are checked bit for
 * bit apart (RowCheck). */
static void slot_match(const Trace *a, const Trace *b, int k, const char *what) {
    const float *da = k ? a->decode1 : a->decode, *db = k ? b->decode1 : b->decode;
    double e[1 + DECODE];
    int ties = 0, clear = 0;
    for (int i = 0; i <= DECODE; i++) {
        const float *ra = i ? da + (size_t)(i - 1) * V : a->prefill + (size_t)k * V;
        const float *rb = i ? db + (size_t)(i - 1) * V : b->prefill + (size_t)k * V;
        e[i] = rel_l2(rb, ra, V);
        if (argmax(ra, V) == argmax(rb, V)) continue;
        double gap = top2_gap(ra, V);
        if (gap < TIE_MARGIN) { ties++; continue; }
        if (clear++ < 3)
            printf("  row %d picks %d against %d, a margin of %.3f\n", i, argmax(rb, V),
                   argmax(ra, V), gap);
    }
    qsort(e, 1 + DECODE, sizeof(e[0]), cmp_double);
    double median = e[(1 + DECODE) / 2];
    printf("  %s, slot %d: relative L2 median %.2e (bound %.2e), worst %.2e; %d other pick%s at "
           "a near tie\n", what, k, median, g_split_bound[k], e[DECODE], ties,
           ties == 1 ? "" : "s");
    TEST_ASSERT(median < g_split_bound[k],
                "the median row's logits within the split's bound of the whole model on the GPU");
    TEST_ASSERT(clear == 0, "the whole model's picks wherever its top two are TIE_MARGIN apart");
}

/* Sets g_split_bound from the CPU's own whole model (its parts, where they
 * take the model) against a, the GPU's whole: each slot's median row
 * distance, when above 2e-2. The split runs its host layers' experts as
 * the CPU's whole model does (8-bit activations) and the rest as the GPU's,
 * so it lies between the two, and over many layers the CPU's whole model
 * sits far from the GPU's with no fault in either (Qwen3-0.9B-A0.6B, 28
 * layers: 6.2e-2, the split 4.2e-2 at most). A split that runs the wrong
 * layer's FFN, or whose host rows are 2% off, still lands past it (row
 * 1-49). */
static void cpu_whole_bound(const Trace *a) {
    Placement cw = { 0 };
    if (dv_backend_cpu()->supported(NULL, &M.config, &M.weights, &M.moe_config) != NULL ||
        place(&cw, dv_backend_cpu(), 0, M.config.n_layers) != 0) {
        placement_free(&cw);
        return;
    }
    Trace c = trace_rows(&cw, 1, a);
    placement_free(&cw);
    for (int k = 0; c.ok && c.decode1 && k < 2; k++) {
        const float *da = k ? a->decode1 : a->decode, *dc = k ? c.decode1 : c.decode;
        double e[1 + DECODE];
        for (int i = 0; i <= DECODE; i++)
            e[i] = i ? rel_l2(dc + (size_t)(i - 1) * V, da + (size_t)(i - 1) * V, V)
                     : rel_l2(c.prefill + (size_t)k * V, a->prefill + (size_t)k * V, V);
        qsort(e, 1 + DECODE, sizeof(e[0]), cmp_double);
        const double median = e[(1 + DECODE) / 2];
        if (median > g_split_bound[k]) g_split_bound[k] = median;
        printf("  the CPU's whole model vs the GPU's, slot %d: relative L2 median %.2e\n", k,
               median);
    }
    trace_free(&c);
}

static void trace_match(const Trace *a, const Trace *b, const char *what) {
    TEST_ASSERT(a->ok && b->ok && a->decode1 && b->decode1, "both placements ran");
    if (!a->ok || !b->ok || !a->decode1 || !b->decode1) return;
    slot_match(a, b, 0, what);
    slot_match(a, b, 1, what);
}

/* The host's half row by row: wraps the split's DvHostFfn.run and checks
 * each row it returns against ffn_forward_batch on that row alone, which
 * engine/host_ffn.h promises gives the same bits whatever the step's other
 * rows. That covers every row of every step without a tolerance. */
typedef struct {
    DvHostFfn         ffn;      /* what the part gets */
    const DvHostFfn  *inner;    /* the HostFfn's own */
    SpecBatchScratch  sb;       /* one row */
    RunState          rs;
    float            *in;       /* [ROWS][dim] the rows as the device handed them */
    unsigned long long rows, bad;
    unsigned long long partial, on_dev_max;   /* run_partial calls, experts on the device summed */
} RowCheck;

static int rowcheck_run(void *ud, int layer, float *x, int n) {
    RowCheck *c = (RowCheck *)ud;
    const int dim = M.config.dim;
    const size_t row = (size_t)dim * sizeof(float);
    if (n < 1 || n > ROWS) return -1;
    memcpy(c->in, x, (size_t)n * row);
    if (c->inner->run(c->inner->ud, layer, x, n) != 0) return -1;
    for (int r = 0; r < n; r++) {
        memcpy(c->sb.x, c->in + (size_t)r * dim, row);
        if (ffn_forward_batch(&c->rs, &c->sb, &M.weights, &M.config, &M.moe_config, layer, 1, TP) !=
            TN_OK)
            return -1;
        /* Gemma 4 26B-A4B: and the layer's output scale, as host_ffn's run. */
        if (M.weights.g4 &&
            gemma4_layer_tail(c->sb.x, NULL, 1, layer, &M.config, M.weights.g4, TP) != TN_OK)
            return -1;
        c->rows++;
        c->bad += memcmp(c->sb.x, x + (size_t)r * dim, row) != 0;
    }
    return 0;
}

/* The partial runs (the hot-expert cache) pass through: their rows hold
 * only the host's half, which no one-row reference gives. */
static int rowcheck_partial(void *ud, int layer, float *x, int n, const unsigned char *on_dev,
                            int *pick, float *wgt) {
    RowCheck *c = (RowCheck *)ud;
    c->partial++;
    for (int e = 0; on_dev && e < M.moe_config.num_experts; e++) c->on_dev_max += on_dev[e];
    /* A layer the host's batched path refuses fails, as host_ffn's does. */
    if (c->ffn.partial_ok && !c->ffn.partial_ok[layer]) return -1;
    return c->inner->run_partial(c->inner->ud, layer, x, n, on_dev, pick, wgt);
}

static void rowcheck_par(void *ud, void (*fn)(void *arg, int i0, int i1), void *arg, int n) {
    RowCheck *c = (RowCheck *)ud;
    c->inner->par(c->inner->ud, fn, arg, n);
}

/* --expert-stream's expert reads pass through to the host. */
static int rowcheck_get(void *ud, int layer, int expert, const void *mats[3]) {
    RowCheck *c = (RowCheck *)ud;
    return c->inner->expert_get(c->inner->ud, layer, expert, mats);
}

static void rowcheck_put(void *ud, int ref) {
    RowCheck *c = (RowCheck *)ud;
    c->inner->expert_put(c->inner->ud, ref);
}

static int rowcheck_init(RowCheck *c, const DvHostFfn *inner) {
    memset(c, 0, sizeof(*c));
    c->ffn = *inner;
    c->ffn.run = rowcheck_run;
    c->ffn.par = rowcheck_par;
    if (inner->run_partial) c->ffn.run_partial = rowcheck_partial;
    if (inner->expert_get) {
        c->ffn.expert_get = rowcheck_get;
        c->ffn.expert_put = rowcheck_put;
    }
    c->ffn.ud = c;
    c->inner = inner;
    c->in = (float *)malloc((size_t)ROWS * M.config.dim * sizeof(float));
    if (!c->in || spec_batch_scratch_alloc(&c->sb, &M.config, 1) != TN_OK ||
        run_state_alloc_ex(&c->rs, &M.config, 1, true) != TN_OK)
        return -1;
    return 0;
}

static void rowcheck_free(RowCheck *c) {
    free(c->in);
    spec_batch_scratch_free(&c->sb);
    run_state_free(&c->rs);
}

/* Host FFN runs per host layer that a's steps took: 1 + DECODE in one
 * group, 1 + 2 x DECODE (the two-row decode steps in two groups; the
 * prefill step's 6 + 3 rows in one or two) in two, as
 * DAVROS_VK_MOE_GROUPS says; unset (measured), either. A Qwen4 part runs
 * one group whatever the variable says (vk_model.c's group_cut). */
static int calls_ok(unsigned long long calls, int nh) {
    const char *g = M.weights.q4 ? "0" : getenv("DAVROS_VK_MOE_GROUPS");
    unsigned long long one = (unsigned long long)(1 + DECODE) * nh;
    unsigned long long lo = (unsigned long long)(1 + 2 * DECODE) * nh, hi = lo + nh;
    if (g && atoi(g) < 2) return calls == one;
    if (g) return calls >= lo && calls <= hi;
    return calls == one || (calls >= lo && calls <= hi);
}

/* Part 5, the MoE split: the model on vk with the FFN of the routed-expert
 * layers among the first n_first run by the host, against the whole model
 * on vk (a). Returns the split's trace (the caller frees it). */
static Trace moe_split_case_c(const DvBackendOps *vk, const Trace *a, size_t whole_b, int n_first,
                              int stream, size_t cache_bytes, size_t *cache_used,
                              unsigned long long *partial);

/* Clears the host's partial_ok for every layer (test hook): what a model
 * whose experts have no fused kernels (DAVROS_MOE_FUSED=0) gives. */
static int g_no_partial;
/* The experts the device read through expert_get, summed (moe_split_case_c). */
static long long g_stream_gets;

static Trace moe_split_case(const DvBackendOps *vk, const Trace *a, size_t whole_b, int n_first,
                            int stream) {
    return moe_split_case_c(vk, a, whole_b, n_first, stream, 0, NULL, NULL);
}

static Trace moe_split_case_c(const DvBackendOps *vk, const Trace *a, size_t whole_b, int n_first,
                              int stream, size_t cache_bytes, size_t *cache_used,
                              unsigned long long *partial) {
    HostFfn h;
    RowCheck rc;
    int n = M.config.n_layers;
    TEST_ASSERT(host_ffn_init(&h, &M.config, &M.weights, &M.moe_config, TP, ROWS, n_first) == 0,
                "the host FFN of the split");
    TEST_ASSERT(rowcheck_init(&rc, &h.ffn) == 0, "the row check's scratch");
    h.stream_rows = stream;
    if (g_no_partial) memset(h.partial_ok, 0, (size_t)n);
    size_t used = 0;
    rc.ffn.cache_bytes = cache_bytes;
    rc.ffn.cache_used = &used;
    char err[256] = "";
    DvDevice *d = vk->open(dev_index(vk), err, sizeof(err));
    DvPartSpec spec = { 0, n, 2, SEQ, ROWS, &M.moe_config, &rc.ffn, DV_ATTN_HEAD, NULL, 0, 0 };
    Placement split = { 0 };
    split.part[0] = d ? vk->part_create(d, &M.config, &M.weights, &spec, err, sizeof(err)) : NULL;
    TEST_ASSERT(split.part[0] != NULL, "a GPU part with its experts on the host");
    if (!split.part[0]) {
        printf("  (%s)\n", err);
        if (d) (vk->close)(d);
        rowcheck_free(&rc);
        host_ffn_free(&h);
        Trace none;
        memset(&none, 0, sizeof(none));
        return none;
    }
    split.ops[0] = vk;
    split.dev[0] = d;
    split.n = 1;
    /* A recurrent model's split part records nothing to undo drafts from: it refuses an arm,
     * a disarm too (batch_core_spec_refusal's probe). */
    if (M.moe_config.has_linear_attn && dv_op_has(vk, seq_arm))
        TEST_ASSERT(vk->seq_arm(split.part[0], 0, 0, 0) == -1 &&
                    vk->seq_arm(split.part[0], 0, 4, 2) == -1,
                    "the MoE split part refuses the draft undo (seq_arm)");
    size_t split_b = vk->part_memory(split.part[0]);
    int nh = host_ffn_count(&h);
    printf("  MoE split, the experts of %d of %d layers on the host: GPU %.1f MB (whole model "
           "%.1f MB)\n", nh, n, split_b / 1e6, whole_b / 1e6);
    TEST_ASSERT(nh > 0 && split_b < whole_b,
                "the split's GPU part holds less than the whole model");
    /* Count from here: part_create's probes run the host's FFN too. */
    h.calls = 0;
    rc.rows = rc.bad = 0;
    rc.partial = 0;
    Trace b = trace_rows(&split, 1, a);
    if (cache_used) *cache_used = used;
    if (partial) *partial = rc.partial;
    g_stream_gets += atomic_load(&h.stream_gets);
    char what[64];
    if (stream) {
        const size_t dv = (size_t)DECODE * V * sizeof(float);
        TEST_ASSERT(h.stream_rows == stream, "the part streams the steps it was asked to");
        TEST_ASSERT(a->ok && b.ok, "both placements ran");
        if (a->ok && b.ok) {
            TEST_ASSERT(memcmp(a->prefill, b.prefill, (size_t)2 * V * sizeof(float)) == 0 &&
                        memcmp(a->decode, b.decode, dv) == 0 &&
                        memcmp(a->decode1, b.decode1, dv) == 0,
                        "streamed MoE split: logits bit-identical to the whole model on the GPU");
            TEST_ASSERT(memcmp(a->tokens, b.tokens, sizeof(a->tokens)) == 0 &&
                        memcmp(a->tokens1, b.tokens1, sizeof(a->tokens1)) == 0,
                        "streamed MoE split: same 32 tokens on both slots");
        }
        TEST_ASSERT(h.calls == 0, "streamed: the host ran no layer's FFN");
    } else {
        snprintf(what, sizeof(what), "MoE split (%d host layers) vs GPU", nh);
        trace_match(a, &b, what);
        printf("  host layer runs: %llu (%d host layers, %d steps)\n", h.calls, nh, 1 + DECODE);
        TEST_ASSERT(calls_ok(h.calls, nh), "the host ran each of its layers' FFN once per group");
        if (cache_bytes)
            printf("  hot-expert cache: %.1f MB on the device, %llu partial runs, %llu experts "
                   "cached over them\n", (double)used / 1e6, rc.partial, rc.on_dev_max);
        printf("  host rows checked alone: %llu, %llu with other bits\n", rc.rows, rc.bad);
        if (cache_bytes == 0)
            TEST_ASSERT(rc.rows == (unsigned long long)(9 + 2 * DECODE) * (unsigned long long)nh &&
                            rc.bad == 0,
                        "every row the host returns has the bits of its FFN run alone");
        else
            TEST_ASSERT(rc.bad == 0, "every row the host ran whole has the bits of its FFN alone");
    }
    placement_free(&split);
    rowcheck_free(&rc);
    host_ffn_free(&h);
    return b;
}

/* The split's steps in two groups of rows (DAVROS_VK_MOE_GROUPS groups,
 * NULL: as the part measures) against one group (one): each row runs the
 * same kernels in the same order, so the logits are bit-identical. */
static void moe_groups_case(const DvBackendOps *vk, const Trace *a, size_t whole_b, int n_first,
                            const Trace *one, const char *groups) {
    const size_t dv = (size_t)DECODE * V * sizeof(float);
    if (groups) setenv("DAVROS_VK_MOE_GROUPS", groups, 1);
    else unsetenv("DAVROS_VK_MOE_GROUPS");
    Trace b = moe_split_case(vk, a, whole_b, n_first, 0);
    TEST_ASSERT(one->ok && b.ok && one->decode1 && b.decode1, "both splits ran");
    if (one->ok && b.ok && one->decode1 && b.decode1)
        TEST_ASSERT(memcmp(one->prefill, b.prefill, (size_t)2 * V * sizeof(float)) == 0 &&
                        memcmp(one->decode, b.decode, dv) == 0 &&
                        memcmp(one->decode1, b.decode1, dv) == 0,
                    groups ? "two groups: logits bit-identical to one group"
                           : "groups as measured: logits bit-identical to one group");
    trace_free(&b);
    setenv("DAVROS_VK_MOE_GROUPS", "0", 1);
}

/* The hot-expert cache (DvHostFfn.cache_bytes, ABI 15): the split with
 * room for half of every host layer's experts on the device, in one group
 * and in two, against the split without it. A cached pick's output comes
 * from the GPU's expert kernels and the sum runs in another order, so the
 * check is slot_match's (median row within 2e-2, the same picks away from
 * near ties) against the uncached split, and the cache must have held and
 * served experts (partial runs with experts on the device). */
static void moe_cache_cases(const DvBackendOps *vk, const Trace *a, size_t whole_b, int n) {
    const int ne = M.moe_config.num_experts;
    /* At least an expert's device form (3 matrices of a byte a weight). */
    const size_t per = (size_t)M.config.dim * M.moe_config.expert_hidden_dim * 3;
    const size_t want = per * (size_t)(ne / 2) * (size_t)n;
    setenv("DAVROS_VK_MOE_GROUPS", "0", 1);
    Trace ref = moe_split_case(vk, a, whole_b, n, 0);
    for (int g = 0; g < 2; g++) {
        setenv("DAVROS_VK_MOE_GROUPS", g ? "16" : "0", 1);
        size_t used = 0;
        unsigned long long partial = 0;
        Trace b = moe_split_case_c(vk, a, whole_b, n, 0, want, &used, &partial);
        char what[64];
        snprintf(what, sizeof(what), "cached (%s) vs uncached split",
                 g ? "two groups" : "one group");
        trace_match(&ref, &b, what);
        /* The slots fit in want; the step buffers (picks, xa, one refill's
         * staging) come on top: a few MB at most for TinyMixtral. */
        printf("  cache given %.1f MB, used %.1f MB\n", (double)want / 1e6, (double)used / 1e6);
        TEST_ASSERT(used > 0 && used <= want + ((size_t)16 << 20),
                    "the cache took device memory within what it was given");
        TEST_ASSERT(partial > 0, "the host ran partial layers (the device held some experts)");
        trace_free(&b);
    }
    /* No layer the host runs partially (no fused kernels): no cache, and
     * the uncached split's logits bit for bit. */
    g_no_partial = 1;
    size_t used = 0;
    unsigned long long partial = 0;
    Trace c = moe_split_case_c(vk, a, whole_b, n, 0, want, &used, &partial);
    g_no_partial = 0;
    TEST_ASSERT(c.ok && used == 0 && partial == 0,
                "no layer runs partially on the host: no cache, no partial runs");
    if (ref.ok && c.ok && ref.decode1 && c.decode1)
        TEST_ASSERT(memcmp(ref.decode1, c.decode1, (size_t)DECODE * V * sizeof(float)) == 0,
                    "no layer runs partially on the host: the uncached split's logits");
    trace_free(&c);
    /* --expert-stream (5-56): the cache's refills read through the host's
     * RAM cache (DvHostFfn.expert_get) instead of the mapping: the same
     * bytes, so the cached split's logits bit for bit, and every refill
     * asked the host. */
    Trace d0 = moe_split_case_c(vk, a, whole_b, n, 0, want, NULL, NULL);
    const MoeStreamOpts so = { 64u << 20, 0, 0, 1, ROWS, NULL, 1 };
    if (moe_stream_attach(&M.weights, &M.config, &M.moe_config, &M.gguf_hdr, M.src, &so) == 0) {
        g_stream_gets = 0;
        Trace d = moe_split_case_c(vk, a, whole_b, n, 0, want, NULL, NULL);
        moe_stream_detach(&M.weights);
        printf("  --expert-stream: %lld experts the device read through the host's cache\n",
               g_stream_gets);
        TEST_ASSERT(g_stream_gets > 0, "--expert-stream: the refills read through expert_get");
        if (d0.ok && d.ok && d0.decode1 && d.decode1)
            TEST_ASSERT(memcmp(d0.decode1, d.decode1, (size_t)DECODE * V * sizeof(float)) == 0,
                        "--expert-stream: the cached split's logits bit for bit");
        trace_free(&d);
    } else {
        TEST_ASSERT(0, "--expert-stream attached to the test model");
    }
    trace_free(&d0);
    setenv("DAVROS_VK_MOE_GROUPS", "0", 1);
    trace_free(&ref);
}

static void test_moe_split(const DvBackendOps *vk) {
    int n = M.config.n_layers;
    Placement whole = { 0 };
    char err[256] = "";
    DvDevice *d = vk->open(dev_index(vk), err, sizeof(err));
    const char *why = !d ? err
                    : !dv_op_has(vk, host_ffn_supported)
                        ? "the module has no host_ffn_supported"
                        : vk->host_ffn_supported(d, &M.config, &M.weights, &M.moe_config);
    if (d) (vk->close)(d);
    if (why) { printf("  (%s) MoE split skipped\n", why); return; }
    if (place(&whole, vk, 0, n) != 0) {
        printf("  (the whole model does not run on the GPU) MoE split skipped\n");
        return;
    }
    printf("  GPU: %s\n", vk->device_name(whole.dev[0]));
    size_t whole_b = vk->part_memory(whole.part[0]);
    Trace a = trace_rows(&whole, 1, NULL);
    placement_free(&whole);
    cpu_whole_bound(&a);
    setenv("DAVROS_VK_MOE_GROUPS", "0", 1);
    for (int half = 0; half < 2; half++) {
        int n_first = half ? n / 2 : n;
        Trace one = moe_split_case(vk, &a, whole_b, n_first, 0);
        moe_groups_case(vk, &a, whole_b, n_first, &one, "16");
        if (!half) moe_groups_case(vk, &a, whole_b, n_first, &one, NULL);
        /* A context whose step waits go to the host (no sync_file: NVIDIA's
         * datacenter driver): the two-group step's end must still wait. */
        if (!half) {
            setenv("DAVROS_VK_NO_FENCE_FD", "1", 1);
            moe_groups_case(vk, &a, whole_b, n_first, &one, "16");
            unsetenv("DAVROS_VK_NO_FENCE_FD");
        }
        trace_free(&one);
    }
    /* shortcut: a layer with a shared expert, or Gemma 4's dense branch beside its experts,
     * does not stream (vk_model.c stream_layout), and Gemma 4's host layers run no partial
     * FFN (host_ffn.c), so no cache. */
    const int g4 = M.weights.g4 && M.weights.g4->router_scale;
    if (M.moe_config.n_shared_experts > 0 || g4) {
        printf("  (shared experts and Gemma 4's experts do not stream yet) the streamed split "
               "skipped\n");
    } else {
        Trace st = moe_split_case(vk, &a, whole_b, n, 1);
        trace_free(&st);
    }
    if (g4) {
        const size_t want = (size_t)M.config.dim * M.moe_config.expert_hidden_dim * 3 *
                            (size_t)M.moe_config.num_experts * (size_t)n;
        size_t used = 0;
        unsigned long long partial = 0;
        Trace c = moe_split_case_c(vk, &a, whole_b, n, 0, want, &used, &partial);
        TEST_ASSERT(c.ok && used == 0 && partial == 0,
                    "Gemma 4: no hot-expert cache, no partial host runs");
        trace_free(&c);
    } else {
        moe_cache_cases(vk, &a, whole_b, n);
    }
    unsetenv("DAVROS_VK_MOE_GROUPS");
    trace_free(&a);
}

/* kv_bytes_per_pos is what the CLI sizes the context by: it must match
 * what part_create allocates. Layers [l0, l1) are placed with SEQ and then
 * 2 x SEQ positions for 2 slots; the part's memory must grow by exactly
 * 2 x SEQ x kv_bytes_per_pos. */
/* kv_read and kv_write (ABI DV_ABI_KV_IO): slot 0's KV of a prompt, read
 * from each part of one placement and written into slot 1 of a fresh one
 * of the same parts, then one decode step there gives the logits of the
 * same step on slot 0 of the first. tol: the relative L2 allowed (0: bit
 * equal); the KV crosses in the part's own type, so a device's step is
 * the same arithmetic on the same bits. */
static void test_kv_io(const DvBackendOps *ops, int k, double tol, const char *what) {
    Placement a = { 0 }, b = { 0 };
    int n = M.config.n_layers;
    if (!dv_op_has(ops, kv_read) || place(&a, ops, 0, k) != 0 || place(&a, ops, k, n) != 0 ||
        place(&b, ops, 0, k) != 0 || place(&b, ops, k, n) != 0) {
        printf("  (%s: no kv_read, or no placement) kv_io skipped\n", what);
        placement_free(&a);
        placement_free(&b);
        return;
    }
    static const int tk[6] = { 1, 504, 3458, 314, 260, 3575 }, ps[6] = { 0, 1, 2, 3, 4, 5 };
    static const int s0[6] = { 0 };
    DvStep pre = { 6, tk, NULL, ps, s0, NULL, NULL, NULL, NULL, NULL };
    int ok = run(&a, &pre) != NULL;
    for (int i = 0; i < a.n && ok; i++) {
        DvKvIo io;
        ok = ops->kv_io_info(a.part[i], &io) == 0 && io.bytes_per_pos > 0;
        void *buf = ok ? malloc(6 * io.bytes_per_pos) : NULL;
        ok = buf && ops->kv_read(a.part[i], 0, 0, 6, buf) == 0 &&
             ops->kv_write(b.part[i], 1, 0, 6, buf) == 0;
        free(buf);
    }
    TEST_ASSERT(ok, "kv_io: slot 0's prompt KV read from one placement, written to slot 1 of "
                    "another");
    /* A range from inside the prompt (positions 2 .. 5), moved within one
     * placement into slot 1 and read back whole: equal to slot 0 at 2 .. 5
     * (a copy that ignored p0, or a write past p1, would not be). */
    for (int i = 0; i < a.n && ok; i++) {
        DvKvIo io;
        ok = ops->kv_io_info(a.part[i], &io) == 0;
        const size_t bp = io.bytes_per_pos;
        unsigned char *s = ok ? malloc(6 * bp) : NULL, *t = s ? malloc(6 * bp) : NULL;
        ok = t && ops->kv_read(a.part[i], 0, 0, 6, s) == 0 &&
             ops->kv_write(a.part[i], 1, 0, 6, s) == 0 &&
             ops->kv_write(a.part[i], 1, 1, 2, s + 4 * bp) == 0 &&
             ops->kv_write(a.part[i], 1, 2, 6, s + 2 * bp) == 0 &&
             ops->kv_read(a.part[i], 1, 0, 6, t) == 0 &&
             memcmp(t + 2 * bp, s + 2 * bp, 4 * bp) == 0 && memcmp(t, s, bp) == 0 &&
             memcmp(t + bp, s + 4 * bp, bp) == 0;
        free(s);
        free(t);
    }
    TEST_ASSERT(ok, "kv_io: a range inside the prompt moves those positions and no others");
    int tok = 9690, pa = 6, sa = 0, sb = 1;
    DvStep da = { 1, &tok, NULL, &pa, &sa, NULL, NULL, NULL, NULL, NULL };
    DvStep db = { 1, &tok, NULL, &pa, &sb, NULL, NULL, NULL, NULL, NULL };
    float *la = ok ? run(&a, &da) : NULL, *ka = la ? malloc((size_t)V * sizeof(float)) : NULL;
    if (ka) memcpy(ka, la, (size_t)V * sizeof(float));
    float *lb = ka ? run(&b, &db) : NULL;
    double d = lb ? rel_l2(ka, lb, V) : 1.0;
    printf("  kv_io %s: decode after the moved KV, relative L2 %.3g\n", what, d);
    TEST_ASSERT(lb && (tol == 0.0 ? memcmp(ka, lb, (size_t)V * sizeof(float)) == 0 : d <= tol),
                "kv_io: the next step on the moved KV gives the source slot's logits");
    free(ka);
    DvKvIo io;
    void *one = ops->kv_io_info(a.part[0], &io) == 0 ? malloc(io.bytes_per_pos) : NULL;
    int refused = one && ops->kv_read(a.part[0], 0, SEQ, SEQ + 1, one) == -1 &&
                  ops->kv_read(a.part[0], 2, 0, 1, one) == -1 &&
                  ops->kv_write(a.part[0], 0, 1, 1, one) == -1;
    TEST_ASSERT(refused && io.l0 == 0 && io.l1 == k,
                "kv_io: the part's layers; a range or slot out of bounds is refused");
    free(one);
    placement_free(&a);
    placement_free(&b);
}

/* The CPU part's kv_read and kv_write against backend.h's DvKvIo order,
 * not just against each other (test_kv_io moves bytes between parts of
 * one backend, so a layout both ops share passes it): a prompt run by the
 * CPU's own forward pass on a host RunState, its KV packed here in the
 * documented order (per position, per layer, K then V, each [heads][hd]),
 * written into a CPU part's slot and read back; the step after it on the
 * part must give the host's logits, and the read must give the packed
 * bytes. This is how the batch core moves KV between a host RunState and
 * any part (kvio_run, the prefill device beside parts). */
static void test_kv_io_layout(void) {
    const DvBackendOps *cpu = dv_backend_cpu();
    const MoEConfig *mc = &M.moe_config;
    const int wide = mc->has_qk_norm;
    Placement a = { 0 };
    const int n = M.config.n_layers, P = 6;
    RunState rs;
    memset(&rs, 0, sizeof(rs));
    if (place(&a, cpu, 0, n) != 0 || run_state_alloc_model(&rs, &M.config, mc, SEQ) != TN_OK) {
        TEST_ASSERT(0, "kv_io layout: a CPU part and a host RunState");
        placement_free(&a);
        return;
    }
    static const int tk[6] = { 1, 504, 3458, 314, 260, 3575 };
    for (int p = 0; p < P; p++)
        (void)transformer_forward(tk[p], p, &M.config, &M.weights, &rs, wide ? mc : NULL, TP);
    DvKvIo io;
    int ok = cpu->kv_io_info(a.part[0], &io) == 0 && io.type == DV_KV_F32;
    float *doc = ok ? (float *)malloc((size_t)P * io.bytes_per_pos) : NULL;
    float *back = doc ? (float *)malloc((size_t)P * io.bytes_per_pos) : NULL;
    ok = back != NULL;
    /* Per position, per layer with a cache of its own, K then V, each the
     * layer's KV heads x its head width (a wide-head model's layers may
     * differ: Gemma 4). */
    size_t at = 0;
    for (int p = 0; ok && p < P; p++)
        for (int l = 0; l < n; l++) {
            if (wide && config_kv_source(&M.config, l) != l) continue;
            const int nh = wide ? config_layer_kv_heads(&M.config, l) : io.n_kv_heads;
            const int hd = wide ? config_layer_head_dim(&M.config, mc->attn_head_dim,
                                                        mc->attn_head_dim_swa, l)
                                : io.head_dim;
            for (int kv = 0; kv < 2; kv++)
                for (int h = 0; h < nh; h++, at += (size_t)hd) {
                    const float *src =
                        wide ? (kv ? rs.qwen3moe_value_cache[l] : rs.qwen3moe_key_cache[l]) +
                                   ((size_t)h * SEQ + (size_t)p) * (size_t)hd
                             : (kv ? rs.value_cache : rs.key_cache) +
                                   kv_row(&rs, l, h, p, nh) * (size_t)hd;
                    memcpy(doc + at, src, (size_t)hd * sizeof(float));
                }
        }
    ok = ok && at * sizeof(float) == (size_t)P * io.bytes_per_pos;
    ok = ok && cpu->kv_write(a.part[0], 1, 0, P, doc) == 0;
    ok = ok && cpu->kv_read(a.part[0], 1, 0, P, back) == 0;
    TEST_ASSERT(ok && memcmp(doc, back, (size_t)P * io.bytes_per_pos) == 0,
                "kv_io layout: the CPU part reads back the documented order it was written");
    int tok = 9690, pa = P, sl = 1;
    DvStep st = { 1, &tok, NULL, &pa, &sl, NULL, NULL, NULL, NULL, NULL };
    float *want = ok ? transformer_forward(tok, P, &M.config, &M.weights, &rs, wide ? mc : NULL,
                                           TP)
                     : NULL;
    float *host = want ? (float *)malloc((size_t)M.config.vocab_size * sizeof(float)) : NULL;
    if (host) memcpy(host, want, (size_t)M.config.vocab_size * sizeof(float));
    float *got = host ? run(&a, &st) : NULL;
    const double d = got ? rel_l2(got, host, M.config.vocab_size) : 1.0;
    printf("  kv_io layout (CPU part, documented order): next step relative L2 %.3g\n", d);
    TEST_ASSERT(got && d < 1e-3, "kv_io layout: the host's KV in the documented order decodes "
                                 "as on the host");
    free(host);
    free(doc);
    free(back);
    run_state_free_model(&rs, &M.config, mc);
    placement_free(&a);
}

/* dv_kv_to_f32 / dv_kv_from_f32: F32 exact, F16 and Q8 within their
 * rounding, and a Q8 count that is not a multiple of 32 refused. */
static void test_kv_convert(void) {
    float x[64], y[64];
    unsigned char b[64 * 4];
    for (int i = 0; i < 64; i++) x[i] = (float)((i * 37) % 64 - 32) / 7.0f;
    int ok = 1;
    for (int t = DV_KV_F32; t <= DV_KV_Q8 && ok; t++) {
        ok = dv_kv_from_f32(t, x, 64, b) == 0 && dv_kv_to_f32(t, b, 64, y) == 0;
        double err = 0.0, amax = 0.0;
        for (int i = 0; i < 64 && ok; i++) {
            err = fabs(y[i] - x[i]) > err ? fabs(y[i] - x[i]) : err;
            amax = fabs(x[i]) > amax ? fabs(x[i]) : amax;
        }
        ok = ok && err <= (t == DV_KV_F32 ? 0.0 : t == DV_KV_F16 ? amax / 1024.0 : amax / 127.0);
    }
    TEST_ASSERT(ok, "dv_kv_to_f32 / from_f32 round trips within each type's rounding");
    TEST_ASSERT(dv_kv_bytes(DV_KV_Q8, 64) == 68 && dv_kv_from_f32(DV_KV_Q8, x, 40, b) == -1 &&
                dv_kv_from_f32(7, x, 4, b) == -1, "Q8 sizes; a bad count or type refused");
}

static void test_kv_bytes(const DvBackendOps *ops, int l0, int l1, const char *what) {
    char err[256] = "";
    DvDevice *d = ops->open(dev_index(ops), err, sizeof(err));
    if (!d) { printf("  (%s: %s) KV size check skipped\n", ops->name, err); return; }
    const char *why = ops->supported(d, &M.config, &M.weights, &M.moe_config);
    if (why) {
        printf("  (%s: %s) KV size check skipped\n", ops->name, why);
        (ops->close)(d);
        return;
    }
    size_t mem[2] = { 0, 0 };
    for (int i = 0; i < 2; i++) {
        DvPartSpec spec = { l0, l1, 2, SEQ << i, ROWS, &M.moe_config, NULL, DV_ATTN_HEAD, NULL,
                            0, 0 };
        DvPart *p = ops->part_create(d, &M.config, &M.weights, &spec, err, sizeof(err));
        if (p) mem[i] = ops->part_memory(p);
        ops->part_free(p);
    }
    size_t per = ops->kv_bytes_per_pos(d, &M.config, &M.moe_config, l0, l1);
    printf("  %s %s, layers %d-%d: %zu KV bytes per position, part %zu -> %zu bytes\n", ops->name, what,
           l0, l1 - 1, per, mem[0], mem[1]);
    /* A GPU part's step tables hold an int per block of each slot (part_fixed_bytes counts
     * them): 2 slots of SEQ / DV_KV_BLOCK more blocks. */
    const size_t tables = ops == dv_backend_cpu() ? 0 : (size_t)2 * (SEQ / DV_KV_BLOCK) * 4;
    TEST_ASSERT(per > 0 && mem[0] > 0 && mem[1] - mem[0] == (size_t)2 * SEQ * per + tables,
                "kv_bytes_per_pos matches the KV the part allocates");
    (ops->close)(d);
}

static double now_s(void) {
    return (double)xtc_clock_mono() * 1e-9;
}

/* Decode tok/s of a placement at `rows` rows (one per slot), after a
 * prefill of 4 tokens per slot. */
static double bench(const Placement *pl, int rows) {
    int tk[ROWS], ps[ROWS], sl[ROWS];
    for (int r = 0; r < rows; r++) { tk[r] = 504 + r; sl[r] = r; ps[r] = 0; }
    for (int p = 0; p < 4; p++) {
        for (int r = 0; r < rows; r++) ps[r] = p;
        DvStep s = { rows, tk, NULL, ps, sl, NULL, NULL, NULL, NULL, NULL };
        if (!run(pl, &s)) return 0;
    }
    int steps = 0;
    double t0 = now_s();
    while (now_s() - t0 < 3.0 && 4 + steps < SEQ) {
        for (int r = 0; r < rows; r++) ps[r] = 4 + steps;
        DvStep s = { rows, tk, NULL, ps, sl, NULL, NULL, NULL, NULL, NULL };
        if (!run(pl, &s)) return 0;
        steps++;
    }
    return (double)steps * rows / (now_s() - t0);
}

/* Decode tok/s at 1 and ROWS rows: the whole model on the CPU, on the GPU,
 * and split at k (CPU first). */
static void bench_all(const DvBackendOps *vk, int k) {
    const DvBackendOps *cpu = dv_backend_cpu();
    int n = M.config.n_layers;
    struct { const char *name; const DvBackendOps *a, *b; } cases[3] = {
        { "all CPU", cpu, NULL }, { "all GPU", vk, NULL }, { "CPU+GPU", cpu, vk } };
    for (int c = 0; c < 3; c++) {
        if (!cases[c].a || (c > 0 && !vk)) continue;
        Placement pl = { 0 };
        int ok = cases[c].b ? place_n(&pl, cases[c].a, 0, k, ROWS) == 0 && place_n(&pl, cases[c].b, k, n, ROWS) == 0
                            : place_n(&pl, cases[c].a, 0, n, ROWS) == 0;
        if (ok)
            printf("  bench %-8s decode: 1 row %.1f tok/s, %d rows %.1f tok/s\n", cases[c].name,
                   bench(&pl, 1), ROWS, bench(&pl, ROWS));
        placement_free(&pl);
    }
}

int main(void) {
    tn_simd_init();
    /* The checks compare f32 activations on both devices (integer dots off
     * on the GPU, tn_q8_0_f32_activations on the CPU, as test_vk_model):
     * 8-bit rounding on one side only flips near-tie tokens. The benchmark
     * runs with the caller's DAVROS_VK_IDOT (the driver's default if unset). */
    const char *idot_env = getenv("DAVROS_VK_IDOT");
    int idot_set = idot_env != NULL;
    char idot_saved[8] = "";
    if (idot_set) snprintf(idot_saved, sizeof(idot_saved), "%s", idot_env);
    setenv("DAVROS_VK_IDOT", "0", 1);
    test_cpu_refusals();
    /* The module beside ./davros: build/ under the root the tests run from
     * (DAVROS_BACKEND_PATH takes absolute directories only). */
    char build_dir[4096];
    if (getcwd(build_dir, sizeof(build_dir) - 8)) {
        strcat(build_dir, "/build");
        setenv("DAVROS_BACKEND_PATH", build_dir, 0);
    }
    const char *path = getenv("DAVROS_TEST_MODEL");
    if (!path) path = "models/smollm2-q8_0.gguf";
    FILE *f = fopen(path, "rb");
    if (!f) { printf("  (no model at %s) skipped\n", path); TEST_SUMMARY(); }
    fclose(f);
    TP = threadpool_create(getenv("DAVROS_SPLIT_THREADS") ? atoi(getenv("DAVROS_SPLIT_THREADS")) : 4);
    memset(&M, 0, sizeof(M));
    /* GGUF rows for the device's upload, as a --device server loads them: the
     * Q8_0 16-row and Q4_K expert x8 forms are the CPU's (weights_gguf_r16_realize). */
    weights_gguf_set_r16_defer(1);
    TEST_ASSERT(load_gguf_model(&M, path, true, 0, TP, false) == TN_OK, "load model");
    weights_gguf_set_r16_defer(0);
    V = M.config.vocab_size;
    cpu_backend_set_pool(TP);
    int k = getenv("DAVROS_SPLIT_K") ? atoi(getenv("DAVROS_SPLIT_K")) : M.config.n_layers / 2;
    printf("  split at layer %d of %d\n", k, M.config.n_layers);
    if (M.moe_config.is_moe) {
        char err[512] = "";
        /* Routed experts in CPU parts (row 5-233 step 2), when the CPU's
         * parts take the model: split against whole, the KV sizes and
         * kv_io; then the MoE split on the GPU, and the CPU's first layers
         * beside the GPU's last (experts on the GPU) where it runs them. */
        const int parts = dv_backend_cpu()->supported(NULL, &M.config, &M.weights,
                                                      &M.moe_config) == NULL;
        if (parts) {
            test_cpu_split(k);
            test_paged_split(dv_backend_cpu(), k, "CPU + CPU");
            test_kv_bytes(dv_backend_cpu(), 0, k, "--kv-type");
            test_kv_bytes(dv_backend_cpu(), k, M.config.n_layers, "--kv-type");
            test_kv_io(dv_backend_cpu(), k, 0.0, "CPU");
        } else {
            printf("  (the CPU's parts refuse this MoE model) CPU split skipped\n");
        }
        const DvBackendOps *vk = dv_backend_load("vulkan", err, sizeof(err));
        if (!vk) printf("  (%s) MoE split skipped\n", err);
        else {
            test_moe_split(vk);
            if (parts) {
                tn_q8_0_f32_activations = 1;
                setenv("DAVROS_VK_KV", "f32", 1);
                test_split_text(vk, k);
                unsetenv("DAVROS_VK_KV");
                tn_q8_0_f32_activations = 0;
            }
        }
    } else if (dv_backend_cpu()->supported(NULL, &M.config, &M.weights, &M.moe_config)) {
        printf("  (model not batchable) skipped\n");
    } else if (M.config.ple_dim > 0) {
        /* Gemma 4 E2B/E4B: the per-layer embeddings come from the tokens, so no part but the
         * first may hold a layer range; the CPU's and the GPU's parts refuse it alike. */
        char err[512] = "";
        const DvBackendOps *vk = dv_backend_load("vulkan", err, sizeof(err));
        const DvBackendOps *ops[2] = { dv_backend_cpu(), vk };
        for (int i = 0; i < 2 && ops[i]; i++) {
            DvDevice *d = ops[i]->open(dev_index(ops[i]), err, sizeof(err));
            if (!d) { printf("  (%s: %s)\n", ops[i]->name, err); continue; }
            DvPartSpec spec = { k, M.config.n_layers, 1, SEQ, ROWS, &M.moe_config, NULL,
                                DV_ATTN_HEAD, NULL, 0, 0 };
            err[0] = '\0';
            DvPart *p = ops[i]->part_create(d, &M.config, &M.weights, &spec, err, sizeof(err));
            char what[160];
            snprintf(what, sizeof(what), "%s: a per-layer-embedding model's part past layer 0 "
                     "is refused", ops[i]->name);
            TEST_ASSERT(p == NULL && strstr(err, "per-layer embeddings") != NULL, what);
            ops[i]->part_free(p);
            (ops[i]->close)(d);
        }
        printf("  (Gemma 4's per-layer embeddings: no part past layer 0) split skipped\n");
    } else {
        test_cpu_split(k);
        test_paged_split(dv_backend_cpu(), k, "CPU + CPU");
        test_kv_bytes(dv_backend_cpu(), 0, k, "--kv-type");
        test_kv_io(dv_backend_cpu(), k, 0.0, "CPU");
        test_kv_io_layout();
        test_kv_convert();
        char err[512] = "";
        const DvBackendOps *vk = dv_backend_load("vulkan", err, sizeof(err));
        if (!vk) printf("  (%s) GPU split skipped\n", err);
        else {
            /* F16 KV (the default) and DAVROS_VK_KV=f32 below; the caller's
             * value comes back after. */
            char kv_env[16] = "";
            const char *kv_was = getenv("DAVROS_VK_KV");
            if (kv_was) snprintf(kv_env, sizeof(kv_env), "%s", kv_was);
            tn_q8_0_f32_activations = 1;
            test_gpu_split(vk, k);
            setenv("DAVROS_VK_KV", "f32", 1);
            test_split_text(vk, k);
            tn_q8_0_f32_activations = 0;
            unsetenv("DAVROS_VK_KV");
            test_kv_bytes(vk, k, M.config.n_layers, "F16 KV");
            test_kv_io(vk, k, 0.0, "Vulkan F16 KV");
            setenv("DAVROS_VK_KV", "f32", 1);
            test_kv_bytes(vk, k, M.config.n_layers, "F32 KV");
            test_kv_io(vk, k, 0.0, "Vulkan F32 KV");
            unsetenv("DAVROS_VK_KV");
            /* --kv-type i8 reaches the module through DvHost.kv_type. */
            KVStrategyOptions ko = { 0, 0.0f, KV_TYPE_I8, NULL, 0 };
            kv_strategy_set_options(&ko);
            test_kv_bytes(vk, k, M.config.n_layers, "8-bit KV (--kv-type i8)");
            test_kv_io(vk, k, 0.0, "Vulkan 8-bit KV");
            kv_strategy_set_options(NULL);
            if (kv_env[0]) setenv("DAVROS_VK_KV", kv_env, 1);
            else unsetenv("DAVROS_VK_KV");
        }
        /* The CUDA module's kv_io (DAVROS_BACKEND_PATH holding davros-cuda.so),
         * F16 KV and 8-bit KV. */
        const DvBackendOps *cu = dv_backend_load("cuda", err, sizeof(err));
        if (!cu) {
            printf("  (%s) CUDA kv_io skipped\n", err);
        } else {
            test_kv_io(cu, k, 0.0, "CUDA F16 KV");
            KVStrategyOptions ko = { 0, 0.0f, KV_TYPE_I8, NULL, 0 };
            kv_strategy_set_options(&ko);
            test_kv_io(cu, k, 0.0, "CUDA 8-bit KV");
            kv_strategy_set_options(NULL);
            /* F16 KV (its widest) and f32 activations on both sides. */
            setenv("DAVROS_CU_Q8_F32", "1", 1);
            tn_q8_0_f32_activations = 1;
            test_split_text(cu, k);
            tn_q8_0_f32_activations = 0;
            unsetenv("DAVROS_CU_Q8_F32");
        }
        if (getenv("DAVROS_SPLIT_BENCH")) {
            if (idot_set) setenv("DAVROS_VK_IDOT", idot_saved, 1);
            else unsetenv("DAVROS_VK_IDOT");
            bench_all(vk, k);
        }
    }
    cpu_backend_set_pool(NULL);
    loaded_model_free(&M);
    threadpool_destroy(TP);
    TEST_SUMMARY();
}
