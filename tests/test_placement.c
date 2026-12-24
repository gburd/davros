/*
 * tests/test_placement.c: the --placement auto planner's arithmetic
 * (engine/placement.h, ROADMAP 5.4).
 */
#include "test_harness.h"
#include "cli/device_setup.h"
#include "engine/batch_core.h"
#include "engine/placement.h"
#include "engine/placement_cache.h"
#include "backend/backend.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <math.h>

/* Field by field: a struct copy need not keep padding, so memcmp is not
 * a test of what the cache stores. */
static int cmp_eq(const PlacementCmp *x, const PlacementCmp *y) {
    return x->a == y->a && x->b == y->b && x->gain == y->gain && x->spread == y->spread && x->need == y->need &&
           x->won == y->won;
}

static int choice_eq(const PlacementChoice *x, const PlacementChoice *y) {
    return x->pick == y->pick && cmp_eq(&x->cpu, &y->cpu) && cmp_eq(&x->data, &y->data) &&
           cmp_eq(&x->prompt, &y->prompt) && x->tps[0] == y->tps[0] &&
           x->tps[1] == y->tps[1] && x->tps[2] == y->tps[2] && x->cpu_rows == y->cpu_rows && x->rounds == y->rounds;
}

static void test_cost_fit(void) {
    /* 4 layers 10 ms, 12 layers 26 ms: 2 ms a layer, 2 ms fixed. */
    PlacementCost c = placement_cost_fit(4, 0.010, 12, 0.026);
    TEST_ASSERT(fabs(c.per_layer - 0.002) < 1e-12 && fabs(c.fixed - 0.002) < 1e-12, "two points give the line");
    c = placement_cost_fit(4, 0.012, 8, 0.011);
    TEST_ASSERT(c.per_layer == 0 && c.fixed == 0.012, "an inverted pair is clamped at 0 per layer");
}

static void test_pick_split(void) {
    /* 24 layers. At 8 rows (a pipeline group of 16) the CPU takes 1.5 ms a
     * layer and the GPU 0.25 + 2 ms; at 16 rows twice that, so a group
     * costs half a serial step and the pipeline pays. g = 20: two groups
     * of max(cpu 6 ms, gpu 7 ms), 14 ms a step, against 12 + 14 serially. */
    static const PlacementProbe two[2] = {
        { 8, { 0.0015, 0 }, { 0.00025, 0.002 } },
        { 16, { 0.003, 0 }, { 0.0005, 0.004 } },
    };
    PlacementLayers pl = { 24, 23, 0.072, { 1, 1, 1, 1 }, { 0, 0 }, { 0, 0 }, 0, 0, 0, 0 };
    TEST_ASSERT_EQ(placement_pick_layers_at(&pl, two, 2, 16, PLACEMENT_SPLIT_MARGIN), 20,
                   "16 requests, rows cost time: the balanced pipeline, 20 layers");
    TEST_ASSERT(pl.piped && fabs(pl.split_step - 0.014) < 1e-9 && fabs(pl.serial - 0.026) < 1e-9,
                "its step is the pipeline's round, 14 ms (26 serially)");
    pl.g_max = 12;
    TEST_ASSERT_EQ(placement_pick_layers_at(&pl, two, 2, 16, PLACEMENT_SPLIT_MARGIN), 12,
                   "VRAM caps the GPU at 12 layers: all 12 go there");
    /* Bandwidth-bound: a group of 8 rows costs what 16 do, so two groups
     * would read the weights twice a step; the parts run in turn, and
     * every layer the GPU holds goes there. */
    static const PlacementProbe flat[1] = { { 16, { 0.003, 0 }, { 0.0005, 0.004 } } };
    pl.g_max = 23;
    TEST_ASSERT_EQ(placement_pick_layers_at(&pl, flat, 1, 16, PLACEMENT_SPLIT_MARGIN), 23,
                   "bandwidth-bound: serial, the most GPU layers");
    TEST_ASSERT(!pl.piped && fabs(pl.split_step - 0.0185) < 1e-9, "its serial step, 18.5 ms");

    /* Row 5-25: arnold's UHD 630 beside its i7-8850H, SmolLM2-1.7B Q8_0
     * at 1 request (the probe's lines: CPU 4.53 ms a layer + 4.11, GPU
     * 8.28 + 12.85; the CPU alone 112.8 ms). One request runs the parts in
     * turn, so the best split is 1 layer, 129.4 ms, slower than the CPU
     * alone: the CPU. The pipeline's cost picked 8 layers (79.1 ms by it,
     * 155.7 as served). */
    static const PlacementProbe uhd[1] = { { 1, { 0.00453, 0.00411 }, { 0.00828, 0.01285 } } };
    PlacementLayers ul = { 24, 8, 0.1128, { 1, 1, 1, 1 }, { 0, 0 }, { 0, 0 }, 0, 0, 0, 0 };
    TEST_ASSERT_EQ(placement_pick_layers_at(&ul, uhd, 1, 1, PLACEMENT_SPLIT_MARGIN), 0,
                   "a GPU slower than the CPU, 1 request: the CPU alone");
    TEST_ASSERT(ul.split == 1 && !ul.piped && fabs(ul.split_step - 0.12943) < 1e-9,
                "the best split as it runs: 1 layer, serially, 129.4 ms");
    ul.cpu_all = 0.150;
    TEST_ASSERT_EQ(placement_pick_layers_at(&ul, uhd, 1, 1, PLACEMENT_SPLIT_MARGIN), 1,
                   "the CPU alone at 150 ms: the 1-layer split beats it by 16%");
    ul.cpu_all = 0.135;
    TEST_ASSERT_EQ(placement_pick_layers_at(&ul, uhd, 1, 1, PLACEMENT_SPLIT_MARGIN), 0,
                   "by 4%, within the margin: the CPU alone");
    ul.cpu_all = 0;
    TEST_ASSERT_EQ(placement_pick_layers_at(&ul, uhd, 1, 1, PLACEMENT_SPLIT_MARGIN), 1,
                   "no CPU probe: the best split");
    /* Review w8-place-6 F6: probe noise clamped a slope at 0 ("CPU 0.00 ms
     * a layer + 62.12 ms"), which prices a CPU part of any size the same
     * and made a 2-layer split look 18% faster than the CPU alone. */
    static const PlacementProbe flat_cpu[1] = { { 1, { 0, 0.06212 }, { 0.00828, 0.01285 } } };
    static const PlacementProbe flat_gpu[1] = { { 1, { 0.00453, 0.00411 }, { 0, 0.02113 } } };
    ul.cpu_all = 0.150;
    TEST_ASSERT_EQ(placement_pick_layers_at(&ul, flat_cpu, 1, 1, PLACEMENT_SPLIT_MARGIN), 0,
                   "a CPU line clamped flat: the measured CPU alone, not its 83 ms split");
    TEST_ASSERT_EQ(placement_pick_layers_at(&ul, flat_gpu, 1, 1, PLACEMENT_SPLIT_MARGIN), 0,
                   "a GPU line clamped flat: the measured CPU alone");
    ul.cpu_all = 0;
    TEST_ASSERT_EQ(placement_pick_layers_at(&ul, flat_cpu, 1, 1, PLACEMENT_SPLIT_MARGIN), 1,
                   "a flat line and no CPU probe: the best split");

    /* An integrated GPU's stages beside each other (floki's Iris Xe at 8
     * requests): at 4 rows a group, 10 layers take CPU 18.2 and GPU 12.5 ms
     * alone, a round of 36.4 ms against 41.0 serially, which beats the CPU
     * alone's 44 by 21%. With the CPU's stage 1.6x and the GPU's 1.3x
     * slower beside the other the round is 58.2 ms, so the parts run in
     * turn, 41.0 ms, within 10% of the CPU alone: the CPU. A drag that
     * could not be measured leaves the pipeline out. */
    static const PlacementProbe iris[2] = {
        { 4, { 0.0013, 0 }, { 0.0010, 0.0025 } },
        { 8, { 0.00184, 0 }, { 0.00125, 0.00275 } },
    };
    PlacementLayers il = { 24, 10, 0.044, { 1, 1, 1, 1 }, { 0, 0 }, { 0, 0 }, 0, 0, 0, 0 };
    TEST_ASSERT_EQ(placement_pick_layers_at(&il, iris, 2, 8, PLACEMENT_SPLIT_MARGIN), 10,
                   "stages that do not slow each other: the pipelined split");
    TEST_ASSERT(il.piped && fabs(il.split_step - 0.0364) < 1e-9, "its round, 36.4 ms");
    il.scale.drag_cpu = 1.6;
    il.scale.drag_gpu = 1.3;
    TEST_ASSERT_EQ(placement_pick_layers_at(&il, iris, 2, 8, PLACEMENT_SPLIT_MARGIN), 0,
                   "the stages' drag: the round no longer pays, and the CPU alone wins");
    TEST_ASSERT(!il.piped && fabs(il.split_step - 0.04101) < 1e-9, "the split costed serially");
    il.scale.drag_cpu = -1;
    il.scale.drag_gpu = 1;
    TEST_ASSERT_EQ(placement_pick_layers_at(&il, iris, 2, 8, PLACEMENT_SPLIT_MARGIN), 0,
                   "a drag not measured: no pipeline, the CPU alone");
    TEST_ASSERT(!il.piped, "not costed as two groups");
    static const int pr8[4] = { 1, 2, 4, 8 };
    static const double pc[4] = { 0.012, 0.016, 0.018, 0.026 };
    static const double pg[4] = { 0.010, 0.011, 0.012, 0.015 };
    /* In turn: the CPU part 1.66x slower after each GPU step (the Iris
     * Xe's chain probe), so with the drags above 10 layers take 42.8 + 15.3
     * = 58.0 ms against the CPU alone's 44; a CPU alone at 70 ms keeps the
     * split. */
    il.scale = (PlacementStageScale){ 1.6, 1.3, 1.66, 1 };
    TEST_ASSERT_EQ(placement_pick_layers_at(&il, iris, 2, 8, PLACEMENT_SPLIT_MARGIN), 0,
                   "the CPU part slower in turn: the CPU alone");
    il.cpu_all = 0.070;
    TEST_ASSERT_EQ(placement_pick_layers_at(&il, iris, 2, 8, PLACEMENT_SPLIT_MARGIN), 10,
                   "a slower CPU alone: the split stands");
    TEST_ASSERT(!il.piped && fabs(il.split_step - 0.0580116) < 1e-9,
                "costed in turn with the CPU part's chain factor, 58.0 ms");
    static const PlacementStageScale drag = { 1.6, 1.3, 1, 1 }, lost = { -1, 1, 1, 1 };
    TEST_ASSERT_EQ(placement_pipe_min(pr8, pc, pg, 4, NULL, PLACEMENT_PIPE_MARGIN), 8,
                   "plan_pipeline without drag: two groups from 8 requests");
    TEST_ASSERT_EQ(placement_pipe_min(pr8, pc, pg, 4, &drag, PLACEMENT_PIPE_MARGIN), 0,
                   "with the stages' drag: never");
    TEST_ASSERT_EQ(placement_pipe_min(pr8, pc, pg, 4, &lost, PLACEMENT_PIPE_MARGIN), 0,
                   "a drag not measured: never");
}

static void test_pick_fit(void) {
    double tps[3];
    int m = 0;
    /* floki, SmolLM2-1.7B Q8_0 at --parallel 32 (review F9): the RTX takes
     * 10.8 ms + 0.65 ms a row, the CPU 34.7 ms at 1 row and 237.6 at 16.
     * The GPU alone, with a context cut to fit (master's behaviour). */
    PlacementFit rtx = { 32, 1, placement_cost_fit(1, 0.0108, 16, 0.0206),
                         placement_cost_fit(1, 0.0347, 16, 0.2376), 1.09, 1.0, 0 };
    TEST_ASSERT_EQ(placement_pick_fit(&rtx, PLACEMENT_DATA_MARGIN, tps, &m), PLACEMENT_GPU,
                   "RTX 1.7B c32: the GPU alone");
    TEST_ASSERT(tps[PLACEMENT_GPU] > 1000 && tps[PLACEMENT_CPU] < 100, "its rates");
    /* arnold, the same model: the GTX 1050 Ti on NVK takes 240 ms at 1 row
     * and 1284 at 16, the CPU 78 and 437 (quiet host); running both slows
     * the CPU's steps 8%. At 16 requests the CPU alone gives 36.6 tok/s,
     * the GPU 12.5, and 10 on the CPU with 6 on the GPU 41.8: data. */
    PlacementFit nvk = { 16, 1, placement_cost_fit(1, 0.240, 16, 1.284),
                         placement_cost_fit(1, 0.0777, 16, 0.437), 1.0, 1.08, 0 };
    TEST_ASSERT_EQ(placement_pick_fit(&nvk, PLACEMENT_DATA_MARGIN, tps, &m), PLACEMENT_DATA,
                   "arnold 1.7B c16: data");
    TEST_ASSERT(fabs(tps[PLACEMENT_CPU] - 16 / 0.437) < 0.05 && fabs(tps[PLACEMENT_GPU] - 16 / 1.284) < 0.05,
                "the two devices alone at 16 rows");
    TEST_ASSERT_EQ(m, 10, "data: 10 of the 16 on the CPU");
    /* If feeding the GPU slowed the CPU by 25%, the mix would give 37.5:
     * 2% over the CPU alone, so the CPU alone. */
    nvk.drag_cpu = 1.25;
    TEST_ASSERT_EQ(placement_pick_fit(&nvk, PLACEMENT_DATA_MARGIN, tps, &m), PLACEMENT_CPU,
                   "the GPU's thread drags the CPU 25%: the CPU alone");
    /* With an explicit --gpu-layers (cpu_ok 0) the CPU alone is not a
     * choice; data still is, as it keeps the whole model on the GPU. */
    nvk.cpu_ok = 0;
    TEST_ASSERT_EQ(placement_pick_fit(&nvk, PLACEMENT_DATA_MARGIN, tps, &m), PLACEMENT_DATA,
                   "cpu_ok 0: data (3x the GPU alone)");
    nvk.slots = 1;
    TEST_ASSERT_EQ(placement_pick_fit(&nvk, PLACEMENT_DATA_MARGIN, tps, &m), PLACEMENT_GPU,
                   "cpu_ok 0, one request: the GPU alone, however slow");
    nvk.cpu_ok = 1;
    TEST_ASSERT_EQ(placement_pick_fit(&nvk, PLACEMENT_DATA_MARGIN, tps, &m), PLACEMENT_CPU,
                   "one request: the CPU alone (12.9 against 4.2 tok/s)");
    /* Two devices of about the same speed and no drag: data, with the
     * requests split about evenly. */
    PlacementFit even = { 16, 1, { 0.020, 0.040 }, { 0.022, 0.040 }, 1.0, 1.0, 0 };
    TEST_ASSERT_EQ(placement_pick_fit(&even, PLACEMENT_DATA_MARGIN, tps, &m), PLACEMENT_DATA, "even: data");
    TEST_ASSERT(m >= 6 && m <= 10, "even: about half the requests on the CPU");
    /* Data must beat the better device alone: a mix that beats the slow
     * GPU 3.5x but the CPU alone by 2% is the CPU alone. */
    PlacementFit near_cpu = { 16, 1, { 0.080, 0.2 }, { 0.026, 0.02 }, 1.0, 1.25, 0 };
    TEST_ASSERT_EQ(placement_pick_fit(&near_cpu, PLACEMENT_DATA_MARGIN, tps, &m), PLACEMENT_CPU,
                   "data over the slow GPU, not over the CPU: the CPU alone");
    TEST_ASSERT(tps[PLACEMENT_DATA] > tps[PLACEMENT_GPU] * 1.1 &&
                tps[PLACEMENT_DATA] < tps[PLACEMENT_CPU] * 1.1, "the rates that make it so");
    /* One request: never data (nothing to share). */
    even.slots = 1;
    TEST_ASSERT(placement_pick_fit(&even, PLACEMENT_DATA_MARGIN, tps, &m) != PLACEMENT_DATA, "1 request: not data");
}

static void test_pick_layers_at(void) {
    /* A GPU faster per layer than the CPU at 1 row (both read weights:
     * bandwidth) and slower at 16 (compute), probed at 1, 4 and 16 rows. */
    static const PlacementProbe pr[3] = {
        { 1, { 0.0015, 0 }, { 0.0008, 0.001 } },
        { 4, { 0.0020, 0 }, { 0.0020, 0.001 } },
        { 16, { 0.0040, 0 }, { 0.0060, 0.001 } },
    };
    PlacementCost c, g;
    placement_costs_at(pr, 3, 1, &c, &g);
    TEST_ASSERT(c.per_layer == 0.0015 && g.per_layer == 0.0008 && g.fixed == 0.001, "1 row: that probe");
    placement_costs_at(pr, 3, 8, &c, &g);
    TEST_ASSERT(fabs(c.per_layer - 0.0020 - 0.0020 / 3) < 1e-12 && fabs(g.per_layer - 0.0020 - 0.0040 / 3) < 1e-12,
                "8 rows: a third of the way from 4 to 16");
    placement_costs_at(pr, 3, 28, &c, &g);
    TEST_ASSERT(fabs(c.per_layer - 0.0060) < 1e-12 && fabs(g.per_layer - 0.0100) < 1e-12,
                "28 rows: on along the 4-16 line");
    placement_costs_at(pr, 1, 16, &c, &g);
    TEST_ASSERT(c.per_layer == 0.0015 && g.per_layer == 0.0008, "one probe: its lines at any size");
    static const PlacementProbe down[2] = { { 1, { 0.004, 0.002 }, { 0.001, 0 } }, { 4, { 0.001, 0.001 }, { 0.001, 0 } } };
    placement_costs_at(down, 2, 16, &c, &g);
    TEST_ASSERT(c.per_layer == 0 && c.fixed == 0, "a falling line extrapolated: clamped at 0");

    /* 24 layers, the GPU holds at most 20, no CPU probe. 1 request: the
     * GPU faster per layer, so the parts in turn are fastest with all 20
     * there (CPU 6 ms + GPU 17). 16 requests: the GPU slower per layer;
     * two groups of 8 rows (lines a third of the way from 4 to 16) are
     * balanced at 10 layers, 74.7 ms a step against 117 serially. */
    PlacementLayers pl = { 24, 20, 0, { 1, 1, 1, 1 }, { 0, 0 }, { 0, 0 }, 0, 0, 0, 0 };
    TEST_ASSERT_EQ(placement_pick_layers_at(&pl, pr, 3, 1, PLACEMENT_SPLIT_MARGIN), 20,
                   "1 request: serial, all 20 layers the GPU holds");
    TEST_ASSERT(!pl.piped && fabs(pl.split_step - 0.023) < 1e-9, "its serial step, 23 ms");
    TEST_ASSERT_EQ(placement_pick_layers_at(&pl, pr, 3, 16, PLACEMENT_SPLIT_MARGIN), 10,
                   "16 requests: the pipeline, 10 layers");
    TEST_ASSERT(pl.piped && fabs(pl.serial - 0.117) < 1e-9, "its parts in turn: 117 ms");
    /* That pick against a CPU alone of 100 ms (74.7 ms as two groups wins
     * it): served only where the pipeline runs at 16 requests. */
    pl.cpu_all = 0.100;
    TEST_ASSERT(placement_split_serves(&pl, 8, 16, PLACEMENT_SPLIT_MARGIN) &&
                    placement_split_serves(&pl, 16, 16, PLACEMENT_SPLIT_MARGIN),
                "the pipeline from 8 or 16 of 16 requests: the split");
    TEST_ASSERT(!placement_split_serves(&pl, 0, 16, PLACEMENT_SPLIT_MARGIN) &&
                    !placement_split_serves(&pl, 32, 16, PLACEMENT_SPLIT_MARGIN),
                "the pipeline never, or from 32: 117 ms serially, the CPU alone");
    pl.cpu_all = 0.125;
    TEST_ASSERT(!placement_split_serves(&pl, 0, 16, PLACEMENT_SPLIT_MARGIN),
                "serially 7% faster than the CPU alone, within the margin: the CPU alone");
    pl.cpu_all = 0.200;
    TEST_ASSERT(placement_split_serves(&pl, 0, 16, PLACEMENT_SPLIT_MARGIN),
                "serially still faster by more than the margin: the split");
    pl.cpu_all = 0;
    TEST_ASSERT(placement_split_serves(&pl, 0, 16, PLACEMENT_SPLIT_MARGIN),
                "no CPU-alone step: the split stands");
    pl.g_max = 6;
    TEST_ASSERT_EQ(placement_pick_layers_at(&pl, pr, 3, 16, PLACEMENT_SPLIT_MARGIN), 6,
                   "VRAM holds 6: 6");
}

static void test_pick_data(void) {
    TEST_ASSERT(placement_pick_data(779, 870, PLACEMENT_DATA_MARGIN), "the CPU adds 11.7%: data");
    TEST_ASSERT(!placement_pick_data(779, 849, PLACEMENT_DATA_MARGIN), "the CPU adds 9%: single");
    TEST_ASSERT(!placement_pick_data(779, 800, PLACEMENT_DATA_MARGIN), "the CPU adds 2.7%: single");
    TEST_ASSERT(!placement_pick_data(72, 43, PLACEMENT_DATA_MARGIN), "both at once slower than the GPU alone: single");
    TEST_ASSERT(!placement_pick_data(0, 43, PLACEMENT_DATA_MARGIN), "no GPU measurement: single");
}

static void test_mix(void) {
    /* floki's RTX and CPU on SmolLM2-1.7B (probe): GPU 10.8 ms + 0.65 ms a
     * row, CPU 34.7 ms at 1 row. At 16 requests, 15 GPU rows + 1 CPU row
     * gain under 1% over 16 GPU rows: single. */
    PlacementCost gpu = placement_cost_fit(1, 0.0108, 16, 0.0206), cpu = placement_cost_fit(1, 0.0347, 16, 0.2376);
    int m = 0;
    double mix = placement_mix_tps(16, gpu, cpu, &m), alone = 16 / (gpu.fixed + 16 * gpu.per_layer);
    TEST_ASSERT_EQ(m, 1, "RTX: the best mix puts one request on the CPU");
    TEST_ASSERT(!placement_pick_data(alone, mix, PLACEMENT_DATA_MARGIN), "RTX: the CPU adds under 2%: single");
    /* A slow GPU (Iris Xe probe: 51 ms at 1 row, 113 ms at 16) and the same
     * CPU: the CPU adds when it does not slow the GPU... */
    PlacementCost xe = placement_cost_fit(1, 0.0511, 16, 0.1135), cpu2 = placement_cost_fit(1, 0.0483, 16, 0.4335);
    double xe_alone = 16 / (xe.fixed + 16 * xe.per_layer);
    TEST_ASSERT(placement_pick_data(xe_alone, placement_mix_tps(16, xe, cpu2, &m), PLACEMENT_DATA_MARGIN),
                "Xe, devices independent: data");
    /* ...and not when running both makes the GPU 40% slower (same die). */
    PlacementCost xe_slow = { xe.per_layer * 1.4, xe.fixed * 1.4 };
    TEST_ASSERT(!placement_pick_data(xe_alone, placement_mix_tps(16, xe_slow, cpu2, &m), PLACEMENT_DATA_MARGIN),
                "Xe slowed 40% by the CPU's load: single");
}

static void test_pick_pipeline(void) {
    /* Balanced and bandwidth-bound: half the rows take nearly the full
     * time (decode reads every weight once a step), so overlap wins. */
    TEST_ASSERT(placement_pick_pipeline(0.020, 0.018, 0.022, 0.020, 0.03), "balanced: the pipeline");
    /* floki 7B, 9 CPU layers + 19 GPU layers at 16 rows: CPU-bound; the
     * halves cost 2 x 70 ms against 80 + 14 ms serial. */
    TEST_ASSERT(!placement_pick_pipeline(0.070, 0.010, 0.080, 0.014, 0.03), "CPU-bound: serial");
    TEST_ASSERT(!placement_pick_pipeline(0, 0.010, 0.080, 0.014, 0.03), "no measurement: serial");
    /* A 7B-like split (ms at 1..16 rows): bandwidth-bound up to 4 rows, so
     * two half groups read the CPU weights twice for little (4 rows: a
     * round of 2 x 72 ms against 76 + 17 serial); from 8 the CPU part's
     * time grows with rows and overlap wins (2 x 76 against 141 + 22). */
    static const int rows[5] = { 1, 2, 4, 8, 16 };
    static const double c[5] = { 0.070, 0.072, 0.076, 0.141, 0.279 }, g[5] = { 0.014, 0.015, 0.017, 0.022, 0.030 };
    TEST_ASSERT_EQ(placement_pipe_min(rows, c, g, 5, NULL, 0.03), 8,
                   "7B-like: the pipeline from 8 requests");
    static const double c2[5] = { 0.070, 0.140, 0.280, 0.560, 1.120 }, g2[5] = { 0.070, 0.140, 0.280, 0.560, 1.120 };
    TEST_ASSERT_EQ(placement_pipe_min(rows, c2, g2, 5, NULL, 0.03), 2,
                   "compute-bound and balanced: from 2");
    static const double c3[5] = { 0.07, 0.07, 0.07, 0.07, 0.07 }, g3[5] = { 0.001, 0.001, 0.001, 0.001, 0.001 };
    TEST_ASSERT_EQ(placement_pipe_min(rows, c3, g3, 5, NULL, 0.03), 0,
                   "CPU-bound at every size: never");
}

static void test_pick_route(void) {
    /* floki's 1.7B at c16: the GPU route (1) has 15 requests, 15.6 ms a
     * step (962 tok/s), 16.2 ms with one more (988); the CPU route (0) is
     * idle, 32 ms at 1 row (31 tok/s), and its forward pass slows the GPU
     * route 9%. The coin flip that sent requests to the CPU: never. */
    int n[2] = { 0, 15 };
    double tps[2] = { 0, 962 }, next[2] = { 31, 988 }, drag[2] = { 1.09, 1.0 };
    TEST_ASSERT_EQ(placement_pick_route(2, n, tps, next, drag, 1.25), 1, "RTX c16: the GPU route");
    double nodrag[2] = { 1.0, 1.0 };
    next[1] = 962 + 26;
    TEST_ASSERT_EQ(placement_pick_route(2, n, tps, next, nodrag, 1.25), 1,
                   "no drag, 31 vs 26 tok/s (1.19x): under the 1.25x margin, the GPU route");
    next[1] = 962 + 20;
    TEST_ASSERT_EQ(placement_pick_route(2, n, tps, next, nodrag, 1.25), 0,
                   "no drag, 31 vs 20 tok/s (1.55x): the CPU route");
    /* The same numbers with the CPU's 9% drag on the GPU route: waking the
     * CPU costs 962 x (1 - 1 / 1.09) = 79 tok/s, so its gain is 31 - 79 =
     * -48 and the GPU route keeps the request. Only the drag decides. */
    TEST_ASSERT_EQ(placement_pick_route(2, n, tps, next, drag, 1.25), 1,
                   "31 vs 20 tok/s, CPU drag 1.09: the GPU route");
    /* The live drag: the probe said 1.0 (no drag), but the GPU route has
     * since stepped 1.2x slower while the CPU ran than while it was idle. */
    double live[2] = { placement_route_drag(1.0, 1.32, 1.10), 1.0 };
    TEST_ASSERT(fabs(live[0] - 1.2) < 1e-12, "live drag: shared over alone");
    TEST_ASSERT_EQ(placement_pick_route(2, n, tps, next, live, 1.25), 1,
                   "31 vs 20 tok/s, live drag 1.2: the GPU route");
    TEST_ASSERT(placement_route_drag(1.09, 0, 1.1) == 1.09, "live drag: shared not seen yet, the probe's");
    TEST_ASSERT(placement_route_drag(1.09, 1.1, 0) == 1.09, "live drag: alone not seen yet, the probe's");
    TEST_ASSERT(placement_route_drag(1.09, 1.0, 1.0) == 1.09, "live drag below the probe's: the probe's");
    /* The GPU route full (no slot): the CPU route even with drag. */
    next[1] = -1;
    TEST_ASSERT_EQ(placement_pick_route(2, n, tps, next, drag, 1.25), 0, "GPU route full: the CPU route");
    /* A slow GPU near saturation (Iris Xe: 15 rows 107 ms, 16 rows 113):
     * one more row there adds about 1 tok/s, the idle CPU 31 minus 3% of
     * 140: the CPU route. */
    double xt[2] = { 0, 140 }, xn[2] = { 31, 141.6 }, xd[2] = { 1.03, 1.0 };
    TEST_ASSERT_EQ(placement_pick_route(2, n, xt, xn, xd, 1.25), 0, "saturated slow GPU: the CPU route");
    /* Both idle: the faster first row (no drag to pay: nothing runs). */
    int z[2] = { 0, 0 };
    double zt[2] = { 0, 0 }, zn[2] = { 31, 116 };
    TEST_ASSERT_EQ(placement_pick_route(2, z, zt, zn, drag, 1.25), 1, "both idle: the GPU route");
    /* Both busy: the larger marginal gain, no margin. */
    int b[2] = { 2, 10 };
    double bt[2] = { 50, 900 }, bn[2] = { 60, 905 };
    TEST_ASSERT_EQ(placement_pick_route(2, b, bt, bn, drag, 1.25), 0, "both busy: the larger gain");
    double none[2] = { -1, -1 };
    TEST_ASSERT_EQ(placement_pick_route(2, b, bt, none, drag, 1.25), -1, "no free slot anywhere");
}

static void test_pick_route_cached(void) {
    /* Two routes of one speed, both idle: route 0 by speed (the tie), but
     * route 1's free slot holds 30 tokens of the prompt: route 1. */
    PlacementRoute eq[2] = { { 0, 0, 100, 1.0, 0 }, { 0, 0, 100, 1.0, 30 } };
    TEST_ASSERT_EQ(placement_pick_route_cached(2, eq, 1.25), 1, "equal routes: the one with the prefix");
    eq[1].match = 0;
    TEST_ASSERT_EQ(placement_pick_route_cached(2, eq, 1.25), 0, "no prefix anywhere: the speed pick");
    /* floki's RTX (route 1, 116 tok/s for a first row) against the CPU
     * (31) with the prefix: the GPU, the gap is far beyond the margin. */
    PlacementRoute rtx[2] = { { 0, 0, 31, 1.09, 30 }, { 0, 0, 116, 1.0, 0 } };
    TEST_ASSERT_EQ(placement_pick_route_cached(2, rtx, 1.25), 1, "a much faster route: the speed pick");
    /* The CPU route idle while the GPU's is busy: never woken for a
     * prefix, even with a gain within the margin (its drag would be paid). */
    PlacementRoute wake[2] = { { 0, 0, 31, 1.09, 30 }, { 15, 962, 990, 1.0, 0 } };
    TEST_ASSERT_EQ(placement_pick_route_cached(2, wake, 1.25), 1, "an idle route is not woken for a prefix");
    /* Both busy, gains 25 and 28 (within 1.25x): the prefix's route. */
    PlacementRoute busy[2] = { { 2, 50, 75, 1.0, 40 }, { 3, 60, 88, 1.0, 2 } };
    TEST_ASSERT_EQ(placement_pick_route_cached(2, busy, 1.25), 0, "both busy, gains within the margin: the prefix");
    busy[0].next = 70;   /* gain 20: 20 x 1.25 < 28 */
    TEST_ASSERT_EQ(placement_pick_route_cached(2, busy, 1.25), 1, "both busy, gain beyond the margin: speed");
    busy[1].next = -1;   /* the speed pick's route is full now: route 0 by speed already */
    TEST_ASSERT_EQ(placement_pick_route_cached(2, busy, 1.25), 0, "the other route full: route 0");
    /* The prefix's route has no free slot: its match does not count. */
    PlacementRoute full[2] = { { 1, 50, 75, 1.0, 0 }, { 8, 300, -1, 1.0, 40 } };
    TEST_ASSERT_EQ(placement_pick_route_cached(2, full, 1.25), 0, "the prefix's route full: the free one");
    full[0].next = -1;
    TEST_ASSERT_EQ(placement_pick_route_cached(2, full, 1.25), -1, "no free slot anywhere");
}

static void test_route_step(void) {
    /* floki's RTX probe: 10.8 ms at 1 row, 20.6 ms at 16; past 16 rows
     * the line goes on. */
    TEST_ASSERT(fabs(placement_route_step(0.0108, 0.0206, 16, 1) - 0.0108) < 1e-12, "1 row: t1");
    TEST_ASSERT(fabs(placement_route_step(0.0108, 0.0206, 16, 16) - 0.0206) < 1e-12, "probe_rows: tn");
    TEST_ASSERT(fabs(placement_route_step(0.0108, 0.0206, 16, 31) - 0.0304) < 1e-12, "31 rows: extrapolated");
    TEST_ASSERT(placement_route_step(0.0108, 0.0206, 16, 0) == 0, "no rows: 0");
    TEST_ASSERT(placement_route_step(0.0108, 0.0206, 1, 8) == 0.0108, "one probe size: t1 at every size");
    /* The RTX 1-row probe at a low clock: 53 ms against 12 ms at 16 rows.
     * Through both points the line would reach 0 near 20 rows and go
     * negative past it (admission at --parallel 32 then saw infinite or
     * negative tokens per second). */
    int ok = 1;
    for (int n = 1; n <= 64; n++) ok &= placement_route_step(0.053, 0.012, 16, n) == 0.012;
    TEST_ASSERT(ok, "t1 > tn: every size takes tn, never 0 or below");
}

/* One probe round of two devices: the true decode step seconds at 1 and 16
 * rows (gpu1, gpu16, cpu1, cpu16), each timing scaled by its own noise
 * factor in [1 - noise, 1 + noise] from a fixed LCG, and no drag. */
static PlacementFit noisy_round(unsigned *seed, const double t[4], double noise, int slots) {
    double x[4];
    for (int i = 0; i < 4; i++) {
        *seed = *seed * 1103515245u + 12345u;
        double u = (double)((*seed >> 8) & 0xffff) / 65535.0;   /* [0, 1] */
        x[i] = t[i] * (1.0 + noise * (2.0 * u - 1.0));
    }
    PlacementFit f = { slots, 1, placement_cost_fit(1, x[0], 16, x[1]), placement_cost_fit(1, x[2], 16, x[3]),
                       1.0, 1.0, 0 };
    return f;
}

/* plan_fit's probe loop on synthetic rounds: PLACEMENT_PROBE_ROUNDS, then
 * more up to PLACEMENT_PROBE_MAX while a deciding comparison is within its
 * noise of the bar. Each round's timings are t scaled by noise, and with
 * probability hit / 100 the CPU's are slower by 1-5x (another process's
 * burst during the round). Returns the pick; *rounds gets the count. */
static int probe_loop_budget(unsigned *seed, const double t[4], double noise, int hit, int slots,
                             int *rounds, double round_s, double budget_s, int *cut) {
    PlacementFit r[PLACEMENT_PROBE_MAX];
    PlacementChoice c;
    int n = 0;
    *cut = 0;
    for (;;) {
        r[n] = noisy_round(seed, t, noise, slots);
        *seed = *seed * 1103515245u + 12345u;
        if ((int)((*seed >> 8) % 100) < hit) {
            double s = 1.0 + (double)((*seed >> 16) % 400) / 100.0;
            r[n].cpu.per_layer *= s;
            r[n].cpu.fixed *= s;
        }
        n++;
        if (n < PLACEMENT_PROBE_ROUNDS) continue;
        (void)placement_pick_stable(r, n, PLACEMENT_DATA_MARGIN, &c);
        int next = placement_probe_next(n, &c, (n - PLACEMENT_PROBE_ROUNDS) * round_s, budget_s);
        if (next == PLACEMENT_PROBE_CUT) *cut = 1;
        if (next != PLACEMENT_PROBE_MORE) break;
    }
    if (rounds) *rounds = n;
    return c.pick;
}

/* probe_loop with rounds that take no time: never cut by the budget. */
static int probe_loop(unsigned *seed, const double t[4], double noise, int hit, int slots,
                      int *rounds) {
    int cut;
    return probe_loop_budget(seed, t, noise, hit, slots, rounds, 0.0, PLACEMENT_PROBE_BUDGET_S,
                             &cut);
}

/* ROADMAP 3.18: auto's choice must not move with probe noise. 1000 starts
 * of one host, each PLACEMENT_PROBE_ROUNDS noisy rounds of the same
 * devices. Near the margin (data 8.5% over the GPU alone at 16 requests,
 * under the 10% margin; each timing within 6% of true) the one-round rule
 * picks data on some starts and the GPU on others; the stable rule picks
 * the GPU on every start. Far from it (data 21% over) it picks data on
 * every start. */
static void test_pick_stable_noise(void) {
    /* GPU 20 ms at 1 row, 40 at 16; CPU 25 and 160: at 16 requests the
     * GPU alone gives 400 tok/s and the best mix 434. */
    const double near_t[4] = { 0.020, 0.040, 0.025, 0.160 };
    const double far_t[4] = { 0.020, 0.040, 0.022, 0.060 };
    double tps[3];
    PlacementFit t0 = noisy_round(&(unsigned){ 1 }, near_t, 0.0, 16);
    (void)placement_pick_fit(&t0, PLACEMENT_DATA_MARGIN, tps, NULL);
    TEST_ASSERT(tps[PLACEMENT_DATA] > tps[PLACEMENT_GPU] * 1.08 &&
                tps[PLACEMENT_DATA] < tps[PLACEMENT_GPU] * 1.09, "near: data 8.5% over the GPU");
    unsigned seed = 7;
    int old_n[3] = { 0, 0, 0 }, new_n[3] = { 0, 0, 0 }, far_n[3] = { 0, 0, 0 };
    for (int s = 0; s < 1000; s++) {
        PlacementFit r[PLACEMENT_PROBE_ROUNDS], q[PLACEMENT_PROBE_ROUNDS];
        for (int k = 0; k < PLACEMENT_PROBE_ROUNDS; k++)
            r[k] = noisy_round(&seed, near_t, 0.06, 16);
        for (int k = 0; k < PLACEMENT_PROBE_ROUNDS; k++) q[k] = noisy_round(&seed, far_t, 0.06, 16);
        old_n[placement_pick_fit(&r[0], PLACEMENT_DATA_MARGIN, NULL, NULL)]++;
        PlacementChoice c;
        new_n[placement_pick_stable(r, PLACEMENT_PROBE_ROUNDS, PLACEMENT_DATA_MARGIN, &c)]++;
        far_n[placement_pick_stable(q, PLACEMENT_PROBE_ROUNDS, PLACEMENT_DATA_MARGIN, &c)]++;
    }
    printf("  near: one round GPU %d data %d; stable GPU %d data %d; far: data %d of 1000\n",
           old_n[PLACEMENT_GPU], old_n[PLACEMENT_DATA], new_n[PLACEMENT_GPU], new_n[PLACEMENT_DATA],
           far_n[PLACEMENT_DATA]);
    TEST_ASSERT(old_n[PLACEMENT_GPU] > 0 && old_n[PLACEMENT_DATA] > 0, "the one-round rule flips near the margin");
    /* A quiet host (the T4, SmolLM2-1.7B Q4_K_M at 16 requests): data 11.7%
     * over the GPU, rounds within 0.5% of each other. The range of three
     * rounds moved the bar more than that, and data won 8 of 10 starts;
     * with the floor the bar is 13% on every start: the GPU alone. */
    const double quiet[4] = { 0.020, 0.040, 0.025, 0.100 };
    int quiet_n[3] = { 0, 0, 0 };
    for (int s = 0; s < 1000; s++) {
        PlacementFit r[PLACEMENT_PROBE_ROUNDS];
        for (int k = 0; k < PLACEMENT_PROBE_ROUNDS; k++) r[k] = noisy_round(&seed, quiet, 0.005, 16);
        PlacementChoice c;
        quiet_n[placement_pick_stable(r, PLACEMENT_PROBE_ROUNDS, PLACEMENT_DATA_MARGIN, &c)]++;
    }
    printf("  quiet, data +11.7%%: stable GPU %d data %d\n", quiet_n[PLACEMENT_GPU], quiet_n[PLACEMENT_DATA]);
    TEST_ASSERT_EQ(quiet_n[PLACEMENT_GPU], 1000, "a quiet host, a gain inside the floor: the GPU on every start");
    TEST_ASSERT_EQ(new_n[PLACEMENT_GPU], 1000, "the stable rule: the GPU alone on every start");
    TEST_ASSERT_EQ(far_n[PLACEMENT_DATA], 1000, "a clear gain: data on every start");
    /* arnold, a quiet host by its load average, where another worker's
     * burst hit a third of the rounds' CPU steps (the CPU alone read 7 to
     * 478 tok/s across ten starts of SmolLM2-135M). A clear gain (data 43%
     * over the GPU) must not lose to those rounds: the first rule (bar =
     * margin + half the range) picked the GPU on 2 of those 10 starts. */
    const double clear[4] = { 0.020, 0.040, 0.020, 0.035 };
    int clear_n[3] = { 0, 0, 0 }, extra = 0;
    for (int s = 0; s < 1000; s++) {
        int rounds = 0;
        clear_n[probe_loop(&seed, clear, 0.06, 33, 16, &rounds)]++;
        extra += rounds - PLACEMENT_PROBE_ROUNDS;
    }
    printf("  clear gain, CPU bursts in 1 of 3 rounds: data %d GPU %d of 1000, %.2f extra rounds a start\n",
           clear_n[PLACEMENT_DATA], clear_n[PLACEMENT_GPU], extra / 1000.0);
    TEST_ASSERT(clear_n[PLACEMENT_DATA] >= 950, "CPU bursts: data on at least 95% of starts");

    /* The extra rounds' time budget (PLACEMENT_PROBE_BUDGET_S): the same
     * clear gain with CPU bursts (3.3 extra rounds a start above), rounds
     * of 11 s each (the UHD 630's 1.7B at 16 requests: 78 s for 7). A start
     * stops after one extra round (11 s > 10 s) and says its decision is
     * tentative; data still wins on most starts. */
    int cut_n = 0, cut_data = 0, most = 0;
    for (int s = 0; s < 1000; s++) {
        int rounds = 0, cut = 0;
        int pick = probe_loop_budget(&seed, clear, 0.06, 33, 16, &rounds, 11.0,
                                     PLACEMENT_PROBE_BUDGET_S, &cut);
        cut_n += cut;
        cut_data += pick == PLACEMENT_DATA;
        if (rounds > most) most = rounds;
    }
    printf("  the same in 11 s rounds: %d of 1000 starts cut by the budget, at most %d "
           "rounds, data %d\n", cut_n, most, cut_data);
    TEST_ASSERT(most <= PLACEMENT_PROBE_ROUNDS + 1,
                "11 s rounds: at most one round past the first");
    TEST_ASSERT(cut_n > 0, "the budget cut some starts");
    TEST_ASSERT(cut_data >= 900, "with the budget, data on at least 90% of starts");
}

/* The stable rule's comparisons on exact numbers. */
static void test_pick_stable(void) {
    /* arnold's UHD 630 with SmolLM2-135M F16 at --parallel 16, three logged
     * rounds (ms at 1 and 16 rows, GPU then CPU, and the drags). The
     * third round's concurrent run met a load spike (x1.61, x1.68): alone,
     * it makes data 10% slower than the GPU and the one-round rule picks
     * the GPU; the other two give data +40%. The best round (each timing
     * at its least, each drag paired with it) gives data +40%: data, on any
     * start whose noisy round is one of three. */
    static const double uhd[3][6] = { { 34.4, 230.4, 56.9, 334.4, 1.04, 1.20 },
                                      { 34.1, 230.6, 58.3, 362.2, 1.04, 1.12 },
                                      { 34.3, 230.4, 88.7, 341.6, 1.61, 1.68 } };
    PlacementFit u[3];
    for (int k = 0; k < 3; k++) {
        const double *x = uhd[k];
        PlacementFit f = { 16, 1, placement_cost_fit(1, x[0] / 1e3, 16, x[1] / 1e3),
                           placement_cost_fit(1, x[2] / 1e3, 16, x[3] / 1e3), x[4], x[5], 0 };
        u[k] = f;
    }
    PlacementChoice uc;
    TEST_ASSERT_EQ(placement_pick_fit(&u[2], PLACEMENT_DATA_MARGIN, NULL, NULL), PLACEMENT_GPU,
                   "UHD: the noisy round alone picks the GPU");
    TEST_ASSERT_EQ(placement_pick_fit(&u[0], PLACEMENT_DATA_MARGIN, NULL, NULL), PLACEMENT_DATA,
                   "UHD: a quiet round alone picks data");
    TEST_ASSERT_EQ(placement_pick_stable(u, 3, PLACEMENT_DATA_MARGIN, &uc), PLACEMENT_DATA,
                   "UHD: the three rounds pick data");
    TEST_ASSERT(uc.data.gain > 0.38 && uc.data.gain < 0.44 && uc.data.spread < 0.01 &&
                !placement_more_rounds(&uc.data), "UHD: gain 40% on the best round, far from the bar: no more rounds");
    const double v[4] = { 3, 1, 4, 2 };
    TEST_ASSERT(placement_median(v, 4) == 2.5 && placement_median(v, 3) == 3 && placement_median(v, 1) == 3,
                "median of even, odd and one");
    /* arnold's 1.7B c16 (test_pick_fit): data 14% over the CPU alone,
     * which beats the GPU 3x; three equal rounds have no spread. */
    PlacementFit nvk = { 16, 1, placement_cost_fit(1, 0.240, 16, 1.284),
                         placement_cost_fit(1, 0.0777, 16, 0.437), 1.0, 1.08, 0 };
    PlacementFit r[3] = { nvk, nvk, nvk };
    PlacementChoice c;
    TEST_ASSERT_EQ(placement_pick_stable(r, 3, PLACEMENT_DATA_MARGIN, &c), PLACEMENT_DATA, "arnold 1.7B: data");
    TEST_ASSERT(c.cpu.won && c.cpu.b == PLACEMENT_GPU && c.data.b == PLACEMENT_CPU && c.data.won &&
                c.data.spread == 0 && fabs(c.data.need - PLACEMENT_DATA_MARGIN - PLACEMENT_NOISE_FLOOR) < 1e-12,
                "the CPU beat the GPU, data the CPU, no spread: the floor");
    /* Two rounds whose GPU steps ran 50% and 30% slower (another process
     * on the GPU): the best round is the first, data +14% over the CPU,
     * over the 13% bar; the rounds disagree (5% and 8% in the slow ones),
     * so the gain sits within their deviation of the bar: more rounds. */
    r[1].gpu.per_layer *= 1.5;
    r[1].gpu.fixed *= 1.5;
    r[2].gpu.per_layer *= 1.3;
    r[2].gpu.fixed *= 1.3;
    TEST_ASSERT_EQ(placement_pick_stable(r, 3, PLACEMENT_DATA_MARGIN, &c), PLACEMENT_DATA,
                   "slowed GPU rounds drop out of the best round: data");
    TEST_ASSERT(c.data.gain > 0.13 && c.data.gain < 0.15 && c.data.spread > 0.02 &&
                placement_more_rounds(&c.data), "a gain within two deviations of the bar: more rounds");
    /* The GPU 30% slower in every round (its true speed): data gains 8%
     * over the CPU, under the bar: the CPU alone. */
    for (int k = 0; k < 3; k++) {
        r[k] = nvk;
        r[k].gpu.per_layer *= 1.3;
        r[k].gpu.fixed *= 1.3;
    }
    TEST_ASSERT_EQ(placement_pick_stable(r, 3, PLACEMENT_DATA_MARGIN, &c), PLACEMENT_CPU,
                   "data 8% over the CPU: the CPU alone");
    TEST_ASSERT(c.data.gain > 0.07 && c.data.gain < 0.09 && !c.data.won && c.data.spread == 0,
                "its gain, no spread");
    /* The CPU's copy does not fit the RAM left (data_no_room): never data,
     * however much it would gain; the CPU alone still beats the GPU. */
    for (int k = 0; k < 3; k++) { r[k] = nvk; r[k].data_no_room = 1; }
    TEST_ASSERT_EQ(placement_pick_stable(r, 3, PLACEMENT_DATA_MARGIN, &c), PLACEMENT_CPU,
                   "no room for data: the CPU alone");
    TEST_ASSERT(c.data.a < 0, "data not compared");
    TEST_ASSERT_EQ(placement_pick_fit(&r[0], PLACEMENT_DATA_MARGIN, NULL, NULL), PLACEMENT_CPU,
                   "the one-round rule: not data either");
    /* cpu_ok 0 (an explicit --gpu-layers): no CPU comparison; one request:
     * no data comparison. */
    for (int k = 0; k < 3; k++) { r[k] = nvk; r[k].cpu_ok = 0; r[k].slots = 1; }
    TEST_ASSERT_EQ(placement_pick_stable(r, 3, PLACEMENT_DATA_MARGIN, &c), PLACEMENT_GPU, "neither: the GPU");
    TEST_ASSERT(c.cpu.a < 0 && c.data.a < 0, "no comparison made");
}

/* The stable rule's drags pair with a measured step (w5-place review F1).
 * True rates: GPU 20/40 ms at 1/16 rows, CPU 22/60 ms, the CPU's step 84
 * ms beside the GPU in every round (drag 1.4): data +10.7% over the GPU,
 * under the 13% bar. Round 2 measured the CPU alone during a burst (78
 * ms), so its drag reads 84 / 78 = 1.08. The least drag with round 1's
 * least step alone made a concurrent CPU step nobody measured: data +18.6%,
 * taken. */
static void test_pick_stable_paired(void) {
    const double t[4] = { 0.020, 0.040, 0.022, 0.060 };
    PlacementFit r[3];
    PlacementChoice c;
    for (int k = 0; k < 3; k++) {
        PlacementFit f = { 16, 1, placement_cost_fit(1, t[0], 16, t[1]), placement_cost_fit(1, t[2], 16, t[3]),
                           1.0, 1.15, 0 };
        r[k] = f;
    }
    TEST_ASSERT_EQ(placement_pick_stable(r, 3, PLACEMENT_DATA_MARGIN, &c), PLACEMENT_DATA,
                   "three steady rounds, the CPU 15% slower beside the GPU: data +16%");
    for (int k = 0; k < 3; k++) r[k].drag_cpu = 1.4;
    r[1].cpu = placement_cost_fit(1, t[2] * 1.3, 16, t[3] * 1.3);
    r[1].drag_cpu = 0.084 / 0.078;
    int mixed = placement_pick_stable(r, 3, PLACEMENT_DATA_MARGIN, &c);
    printf("  drag and step alone from different rounds: pick %d gain %.1f%%\n", mixed, c.data.gain * 100);
    TEST_ASSERT_EQ(mixed, PLACEMENT_GPU, "a burst in one round's CPU alone phase: data at +10.7% not taken");
    TEST_ASSERT(c.data.gain > 0.10 && c.data.gain < 0.115, "the gain of the concurrent step measured");
}

/* A gain on the bar is a tie (the T4, SmolLM2-135M Q8_0 at --parallel 16:
 * data 12.2-13.8% over the GPU on ten starts, the bar 13%). Seven rounds
 * whose CPU step at 16 rows alternates 87 and 89 ms (data +13.3% and
 * +12.9%) leave the best round over the bar but within its noise band:
 * the GPU, called a tie. A gain clear of the band after seven rounds, or
 * one the loop stopped on before seven, keeps the plain rule. */
static void test_pick_stable_tie(void) {
    PlacementFit r[PLACEMENT_PROBE_MAX];
    PlacementChoice c;
    for (int k = 0; k < PLACEMENT_PROBE_MAX; k++) {
        double c16 = k % 2 ? 0.089 : 0.087;
        PlacementFit f = { 16, 1, placement_cost_fit(1, 0.020, 16, 0.040), placement_cost_fit(1, 0.025, 16, c16),
                           1.0, 1.0, 0 };
        r[k] = f;
    }
    int pick = placement_pick_stable(r, PLACEMENT_PROBE_MAX, PLACEMENT_DATA_MARGIN, &c);
    printf("  on the bar, %d rounds: pick %d gain %.1f%% band %.1f%%\n", c.rounds, pick, c.data.gain * 100,
           placement_tie_band(&c.data) * 100);
    TEST_ASSERT(c.data.gain > c.data.need && c.data.gain < c.data.need + placement_tie_band(&c.data),
                "the gain is over the bar, in its tie band");
    TEST_ASSERT_EQ(pick, PLACEMENT_GPU, "a tie after the most rounds: the GPU alone");
    TEST_ASSERT(placement_tie(&c.data) && !placement_tie(&c.cpu), "data is the tie, the CPU lost outright");
    /* Fewer rounds than the most: the loop would take another, so no tie
     * yet; the gain over the bar is taken for now. */
    TEST_ASSERT_EQ(placement_pick_stable(r, PLACEMENT_PROBE_ROUNDS, PLACEMENT_DATA_MARGIN, &c), PLACEMENT_DATA,
                   "three rounds: not yet a tie");
    /* Clear of the band (CPU 80 ms at 16 rows, data +14.3%): data. */
    for (int k = 0; k < PLACEMENT_PROBE_MAX; k++) r[k].cpu = placement_cost_fit(1, 0.025, 16, 0.080);
    TEST_ASSERT_EQ(placement_pick_stable(r, PLACEMENT_PROBE_MAX, PLACEMENT_DATA_MARGIN, &c), PLACEMENT_DATA,
                   "clear of the band after seven rounds: data");
    TEST_ASSERT(!placement_tie(&c.data), "no tie");
}

/* Data's second test (placement_pick_prompts): data on decode steps must
 * also beat the device alone on prompt rows. */
static void test_pick_prompts(void) {
    /* wini, SmolLM2-135M Q8_0 at --parallel 16: the probe's three rounds
     * (Arc 140V 2.7 / 9.4 ms at 1 and 16 rows, the CPU 2.7 / 10.3, both at
     * once GPU x1.05-1.21, CPU x1.25-1.30) read data +36% on decode. */
    const double x[3][6] = { { 2.7, 11.2, 2.7, 11.4, 1.05, 1.25 },
                             { 2.7, 9.4, 2.7, 10.5, 1.06, 1.30 },
                             { 2.8, 9.4, 2.7, 10.3, 1.21, 1.27 } };
    PlacementFit r[3];
    for (int k = 0; k < 3; k++) {
        PlacementFit f = { 16, 1, placement_cost_fit(1, x[k][0] / 1e3, 16, x[k][1] / 1e3),
                           placement_cost_fit(1, x[k][2] / 1e3, 16, x[k][3] / 1e3), x[k][4],
                           x[k][5], 0 };
        r[k] = f;
    }
    PlacementChoice c;
    TEST_ASSERT_EQ(placement_pick_stable(r, 3, PLACEMENT_DATA_MARGIN, &c), PLACEMENT_DATA,
                   "wini 135M decode: data");
    TEST_ASSERT(c.data.gain > 0.3 && c.prompt.a < 0,
                "data +36% on decode; prompts not compared yet");
    PlacementChoice d = c;
    /* Its prompt rows (served, c1 TTFT against the prompt length): the Arc
     * 0.048 ms a row, the CPU 0.69; together, each slowed by its drag, 12%
     * below the Arc. The Arc alone. */
    PlacementPrompt wini = { 0.048e-3, 0.69e-3, 1.21, 1.30 };
    TEST_ASSERT_EQ(placement_pick_prompts(&c, &wini, PLACEMENT_DATA_MARGIN), PLACEMENT_GPU,
                   "wini 135M: the CPU's prompt rows are 14x the Arc's: the GPU alone");
    TEST_ASSERT(c.pick == PLACEMENT_GPU && c.prompt.a == PLACEMENT_DATA &&
                c.prompt.b == PLACEMENT_GPU && !c.prompt.won && c.prompt.gain < 0 && c.data.won,
                "the prompt comparison lost, decode won");
    /* Two devices as fast on prompts as on decode keep data. */
    c = d;
    PlacementPrompt even = { 0.1e-3, 0.12e-3, 1.21, 1.30 };
    TEST_ASSERT_EQ(placement_pick_prompts(&c, &even, PLACEMENT_DATA_MARGIN), PLACEMENT_DATA,
                   "prompt rows of about one speed: data");
    TEST_ASSERT(c.prompt.won && c.prompt.gain > 0.4, "data +46% on prompt rows");
    /* Against the CPU alone the CPU's rate is the base. */
    c = d;
    c.data.b = PLACEMENT_CPU;
    PlacementPrompt cpu_fast = { 2e-3, 0.5e-3, 1.0, 1.0 };
    TEST_ASSERT_EQ(placement_pick_prompts(&c, &cpu_fast, PLACEMENT_DATA_MARGIN), PLACEMENT_DATA,
                   "against the CPU alone: data +25% on prompt rows");
    TEST_ASSERT(fabs(c.prompt.gain - 0.25) < 1e-9, "the GPU adds a quarter of the CPU's rate");
    /* A prompt step that failed (0) loses; a choice that is not data stays. */
    c = d;
    PlacementPrompt failed = { 0, 0.69e-3, 1.0, 1.0 };
    TEST_ASSERT_EQ(placement_pick_prompts(&c, &failed, PLACEMENT_DATA_MARGIN), PLACEMENT_GPU,
                   "a prompt step not measured: the GPU alone");
    c = d;
    c.pick = PLACEMENT_GPU;
    TEST_ASSERT_EQ(placement_pick_prompts(&c, &even, PLACEMENT_DATA_MARGIN), PLACEMENT_GPU,
                   "not data: unchanged");
    TEST_ASSERT(c.prompt.a == d.prompt.a, "and not compared");
    /* Row 3-147: data chosen, but this start cannot build it (auto's GPU part pages its KV
     * and the fixed table data's routes need does not hold the context): the device data
     * was compared with, the measurements kept. */
    c = d;
    TEST_ASSERT_EQ(placement_drop_data(&c), PLACEMENT_GPU, "data dropped: the GPU alone");
    TEST_ASSERT(c.pick == PLACEMENT_GPU && !c.data.won && c.data.gain == d.data.gain &&
                c.tps[PLACEMENT_DATA] == d.tps[PLACEMENT_DATA], "the comparison's numbers stay");
    c = d;
    c.cpu.won = 1;
    TEST_ASSERT_EQ(placement_drop_data(&c), PLACEMENT_CPU,
                   "data dropped where the CPU beat the GPU: the CPU alone");
    c = d;
    c.pick = PLACEMENT_GPU;
    TEST_ASSERT(placement_drop_data(&c) == PLACEMENT_GPU && c.data.won == d.data.won,
                "not data: unchanged");
}

/* Rewrites the cache line at path with its field i (0-based, by spaces)
 * replaced by v. */
static void edit_field(const char *path, int i, const char *v) {
    char line[1024] = "", out[1100] = "";
    FILE *f = fopen(path, "r");
    if (!f) return;
    if (!fgets(line, sizeof(line), f)) line[0] = '\0';
    fclose(f);
    size_t len = 0;
    int k = 0;
    for (char *t = strtok(line, " \n"); t; t = strtok(NULL, " \n"), k++)
        len += (size_t)snprintf(out + len, sizeof(out) - len, "%s%s", k ? " " : "", k == i ? v : t);
    f = fopen(path, "w");
    if (f) { fprintf(f, "%s\n", out); fclose(f); }
}

/* The placement cache: a saved decision comes back bit for bit under its
 * key; another model, driver, thread count, --parallel or --gpu-attention
 * gqa is another key; a damaged file is a miss. */
static void test_cache(void) {
    PlacementKey k = { 0x1234, "Intel(R) Core(TM) i7-8850H|avx2|cls0", "NVIDIA GeForce GTX 1050 Ti",
                       "NVK Mesa 25.2 1 api 4206592", "vulkan", 12, 4, 256, -1 };
    uint64_t key = placement_cache_key(&k, NULL);
    PlacementKey o = k;
    o.model_id = 0x1235;
    TEST_ASSERT(placement_cache_key(&o, NULL) != key, "another model: another key");
    o = k; o.driver = "NVK Mesa 25.3 1 api 4206592";
    TEST_ASSERT(placement_cache_key(&o, NULL) != key, "another driver: another key");
    o = k; o.threads = 8;
    TEST_ASSERT(placement_cache_key(&o, NULL) != key, "another thread count: another key");
    o = k; o.slots = 16;
    TEST_ASSERT(placement_cache_key(&o, NULL) != key, "another --parallel: another key");
    o = k; o.device = "NVIDIA GeForce GTX 1050"; o.driver = " Ti NVK Mesa 25.2 1 api 4206592";
    TEST_ASSERT(placement_cache_key(&o, NULL) != key, "a name boundary moved: another key");
    TEST_ASSERT(placement_cache_key(&k, NULL) == key, "the same key twice");
    TEST_ASSERT(placement_cache_key(&k, "head") == key, "--gpu-attention head: the default key");
    TEST_ASSERT(placement_cache_key(&k, "gqa") != key, "--gpu-attention gqa: another key");

    char dir[600];
    snprintf(dir, sizeof(dir), "%s", tn_test_tmp("placement-cache"));
    setenv("DAVROS_CACHE_DIR", dir, 1);
    char got_dir[1024];
    TEST_ASSERT(placement_cache_dir(got_dir, sizeof(got_dir)) == 0, "the cache directory is made");
    PlacementFit nvk = { 4, 1, placement_cost_fit(1, 0.240, 4, 0.5), placement_cost_fit(1, 0.0777, 4, 0.13), 1.0,
                         1.08, 0 };
    PlacementFit r[3] = { nvk, nvk, nvk };
    PlacementEntry e, back;
    memset(&e, 0, sizeof(e));
    (void)placement_pick_stable(r, 3, PLACEMENT_DATA_MARGIN, &e.choice);
    /* A prompt comparison as placement_pick_prompts fills one, so the
     * round trip covers it. */
    PlacementCmp prompt = { PLACEMENT_DATA, PLACEMENT_CPU, 0.25, 0, 0.13, 1 };
    e.choice.prompt = prompt;
    e.t1[0] = 0.0777; e.tn[0] = 0.13; e.t1[1] = 0.240; e.tn[1] = 0.5; e.drag[0] = 1.0; e.drag[1] = 1.08;
    e.probe_rows = 4;
    char path[1200];
    snprintf(path, sizeof(path), "%s/%016llx", got_dir, (unsigned long long)key);
    remove(path);
    TEST_ASSERT(placement_cache_load(got_dir, key, 4, &back) == 0, "nothing saved: a miss");
    TEST_ASSERT(placement_cache_save(got_dir, key, &e) == 0, "saved");
    memset(&back, 0, sizeof(back));
    TEST_ASSERT(placement_cache_load(got_dir, key, 4, &back) == 1, "a hit");
    TEST_ASSERT(choice_eq(&back.choice, &e.choice) && back.t1[1] == e.t1[1] &&
                back.tn[0] == e.tn[0] && back.drag[1] == e.drag[1] && back.probe_rows == 4,
                "the entry comes back exactly");
    TEST_ASSERT(placement_cache_load(got_dir, key ^ 1, 4, &back) == 0, "another key: a miss");
    /* Hand edits a well-formed line can carry: a comparison's mode index
     * past the name tables (field 9, the CPU comparison's challenger), a
     * rate that is not a number (field 6, the GPU's tok/s), and data's CPU
     * requests over --parallel (field 4). */
    edit_field(path, 9, "9");
    TEST_ASSERT(placement_cache_load(got_dir, key, 4, &back) == 0, "a comparison index of 9: a miss");
    TEST_ASSERT(placement_cache_save(got_dir, key, &e) == 0, "saved again");
    edit_field(path, 6, "nan");
    TEST_ASSERT(placement_cache_load(got_dir, key, 4, &back) == 0, "a rate of nan: a miss");
    TEST_ASSERT(placement_cache_save(got_dir, key, &e) == 0, "saved again");
    edit_field(path, 4, "5");
    TEST_ASSERT(placement_cache_load(got_dir, key, 4, &back) == 0, "5 requests on the CPU of 4: a miss");
    TEST_ASSERT(placement_cache_save(got_dir, key, &e) == 0 && placement_cache_load(got_dir, key, 4, &back) == 1,
                "an unedited line still loads");
    FILE *f = fopen(path, "w");
    if (f) { fputs("davros-placement 4 00000000 0 1\n", f); fclose(f); }
    TEST_ASSERT(placement_cache_load(got_dir, key, 4, &back) == 0, "a truncated file: a miss");
    remove(path);

    /* The layer split's entry: its own key and file beside plan_fit's,
     * the layer count and pipeline request count back as saved, and a
     * count out of range a miss. */
    uint64_t sk = placement_split_key(&k, NULL);
    TEST_ASSERT(sk != key, "the split's key is not the decision's");
    o = k; o.gpu_layers = 20;
    TEST_ASSERT(placement_split_key(&o, NULL) != sk, "another GPU layer bound: another split key");
    TEST_ASSERT(placement_split_key(&k, "gqa") != sk && placement_split_key(&k, "gqa") !=
                    placement_split_key(&k, "head"),
                "another --gpu-attention: another split key");
    PlacementSplit sp = { 19, 3 }, sb = { 0, 0 };
    snprintf(path, sizeof(path), "%s/%016llx", got_dir, (unsigned long long)sk);
    remove(path);
    TEST_ASSERT(placement_split_load(got_dir, sk, 28, &sb) == 0, "no split saved: a miss");
    TEST_ASSERT(placement_split_save(got_dir, sk, &sp) == 0, "split saved");
    TEST_ASSERT(placement_split_load(got_dir, sk, 28, &sb) == 1 && sb.gpu_layers == 19 &&
                    sb.pipe_min == 3,
                "the split comes back: 19 layers, the pipeline from 3 requests");
    TEST_ASSERT(placement_cache_load(got_dir, sk, 4, &back) == 0,
                "a split's file is not a decision");
    TEST_ASSERT(placement_split_load(got_dir, sk, 19, &sb) == 0,
                "19 GPU layers of a 19-layer model: not a split, a miss");
    PlacementSplit none = { 0, 0 };
    TEST_ASSERT(placement_split_save(got_dir, sk, &none) == 0 &&
                    placement_split_load(got_dir, sk, 28, &sb) == 1 && sb.gpu_layers == 0,
                "0 GPU layers (the CPU alone beat every split) comes back");
    FILE *sf = fopen(path, "w");
    if (sf) { fputs("davros-placement-split 3 0 19 -1\n", sf); fclose(sf); }
    TEST_ASSERT(placement_split_load(got_dir, sk, 28, &sb) == 0, "another key's line: a miss");
    sf = fopen(path, "w");
    if (sf) {
        fprintf(sf, "davros-placement-split 1 %016llx 19 3\n", (unsigned long long)sk);
        fclose(sf);
    }
    TEST_ASSERT(placement_split_load(got_dir, sk, 28, &sb) == 0, "an older tag's line: a miss");
    PlacementSplit neg = { 19, -1 };
    TEST_ASSERT(placement_split_save(got_dir, sk, &neg) == 0 &&
                    placement_split_load(got_dir, sk, 28, &sb) == 0,
                "a negative pipeline count: a miss");
    remove(path);

    /* The MoE split's two-group entry: keyed on the host layers' mask, the
     * row bound back as saved, 1 (not a group count) neither saved nor
     * read. */
    unsigned char mask[28], mask2[28];
    memset(mask, 1, sizeof(mask));
    memcpy(mask2, mask, sizeof(mask));
    mask2[27] = 0;
    uint64_t mk = placement_moe_key(&k, NULL, mask, 28, 0);
    TEST_ASSERT(mk != sk && mk != key,
                "the MoE split's key is neither the split's nor the decision's");
    TEST_ASSERT(placement_moe_key(&k, NULL, mask2, 28, 0) != mk,
                "another host-layer mask: another key");
    TEST_ASSERT(placement_moe_key(&k, "gqa", mask, 28, 0) != mk,
                "another --gpu-attention: another key");
    TEST_ASSERT(placement_moe_key(&k, NULL, mask, 28, 1) != mk,
                "--expert-stream (the probe's row limit): another key");
    int mr = -1;
    snprintf(path, sizeof(path), "%s/%016llx", got_dir, (unsigned long long)mk);
    remove(path);
    TEST_ASSERT(placement_moe_load(got_dir, mk, &mr) == 0, "no two-group entry: a miss");
    TEST_ASSERT(placement_moe_save(got_dir, mk, 1) != 0, "1 row is not a group bound: not saved");
    TEST_ASSERT(placement_moe_save(got_dir, mk, 16) == 0 && placement_moe_load(got_dir, mk, &mr) &&
                    mr == 16,
                "two groups up to 16 rows come back");
    TEST_ASSERT(placement_moe_save(got_dir, mk, 0) == 0 && placement_moe_load(got_dir, mk, &mr) &&
                    mr == 0,
                "never two groups (0) comes back");
    TEST_ASSERT(placement_split_load(got_dir, mk, 28, &sb) == 0, "a two-group file is not a split");
    remove(path);
    unsetenv("DAVROS_CACHE_DIR");
}

/* The hot-expert cache's bytes (placement_cache_bytes): floki's RTX 3070
 * Ti (7.6 GB room) with Qwen3-30B-A3B's split part (1.9 GB without
 * experts), 16 requests of 1024 positions at 98 KB a position (1.6 GB of
 * KV). auto takes what is left, a number is capped by it, and nothing is
 * taken from the KV: with the context's KV filling the room, no cache. */
static void test_cache_bytes(void) {
    const double room = 7.6e9, part = 1.9e9, kvp = 98304;
    const double kv = 16.0 * 1024 * kvp, left = room - part - kv;
    TEST_ASSERT(fabs(placement_cache_bytes(room, part, kvp, 16, 1024, PLACEMENT_CACHE_AUTO) -
                     left) < 1,
                "auto: the room left after the weights and every request's KV");
    TEST_ASSERT(placement_cache_bytes(room, part, kvp, 16, 1024, 1e9) == 1e9, "1 GB asked: 1 GB");
    TEST_ASSERT(fabs(placement_cache_bytes(room, part, kvp, 16, 1024, 9e9) - left) < 1,
                "more than is left: what is left, never the KV's");
    TEST_ASSERT(placement_cache_bytes(room, part, kvp, 16, 1024, 0) == 0, "0: none");
    const double tight = part + kv + 32e6;
    TEST_ASSERT(placement_cache_bytes(tight, part, kvp, 16, 1024, PLACEMENT_CACHE_AUTO) == 0,
                "32 MB left: under the minimum, none");
    TEST_ASSERT(placement_cache_bytes(part + kv - 1e6, part, kvp, 16, 1024, 1e9) == 0,
                "the KV does not fit: no cache (the context is cut first, by the caller)");
}

/* A mode's parts on a device's free memory (2026-11-25): nuc's RX Vega M
 * (4.3 GB heap) went down under SmolLM2-1.7B Q8_0 with 16 requests; the
 * device heap's free size bounds weights plus every request's KV, and a
 * mode that does not fit is refused, not allocated past the heap. */
static void test_heap_room(void) {
    PlacementHeap known = { 4.3e9, 2.0e9 }, unknown = { 4.3e9, 0 };
    TEST_ASSERT(fabs(placement_heap_room(known) - 1.7e9) < 1, "85% of the free bytes");
    TEST_ASSERT(fabs(placement_heap_room(unknown) - 3.655e9) < 1, "free not known: 85% of the size");
    /* 1.7B Q8_0: 1.82 GB of weights, 24 layers x 2 x 2048 x 4 bytes of F32
     * K and V a position (393 KB). On the whole heap (3.66 GB) 16 requests
     * get 256 positions each (2048 is 13.9 GB); on a heap 2 GB free none
     * fit, and 4 requests get 256 positions. */
    double w = 1.82e9, kv = 24.0 * 2 * 2048 * 4;
    TEST_ASSERT_EQ(placement_fit_positions(placement_heap_room(unknown), w, kv, 16, 8192, 256), 256,
                   "whole heap, 16 requests: 256 positions");
    TEST_ASSERT_EQ(placement_fit_positions(placement_heap_room(known), w, kv, 16, 8192, 256), 0,
                   "2 GB free, 16 requests: refused");
    TEST_ASSERT_EQ(placement_fit_positions(placement_heap_room(known), w, kv, 4, 8192, 256), 0,
                   "2 GB free, 4 requests: still refused (the weights take 1.82 of 1.7 GB)");
    PlacementHeap roomy = { 8.0e9, 6.0e9 };
    TEST_ASSERT_EQ(placement_fit_positions(placement_heap_room(roomy), w, kv, 4, 8192, 256), 2048,
                   "6 GB free, 4 requests: 2048 positions");
    TEST_ASSERT_EQ(placement_fit_positions(placement_heap_room(roomy), w, kv, 4, 100, 256), 100,
                   "a context shorter than the least: kept whole");
    /* 5-163: 8192 positions are 41 MB over 5.0 GB; the fit keeps 7936,
     * where halving kept 4096. */
    TEST_ASSERT_EQ(placement_fit_positions(5.0e9, w, kv, 1, 8192, 256), 7936,
                   "a little over the room: one 256-position step less");
    TEST_ASSERT_EQ(placement_fit_positions(1e9, 2e9, kv, 1, 4096, 256), 0, "weights alone over the room: 0");
}

/* The MoE split's auto fit and rows. Qwen3-30B-A3B Q4_K_M on an RTX 3070
 * Ti Laptop (8.07 GB free, 2026-11-30): 1.0 GB besides the experts, 48
 * layers of 340 or 392 MB of experts, 16 requests of 1024 positions of
 * F16 KV (1.61 GB), in 85% of it. With nothing else counted, 11 layers'
 * experts fit on the GPU (37 on the host); a part with 12 held 7.94 GB with
 * half the context. With 1.33 GB of step scratch and two 393 MB stream
 * buffers besides, 5. */
static void test_moe_cpu_layers(void) {
    double lb[48];
    for (int l = 0; l < 48; l++) lb[l] = l % 2 ? 391.6e6 : 339.7e6;
    double room = 0.85 * 8.07e9, kv = 16.0 * 1024 * 98304;
    TEST_ASSERT_EQ(placement_moe_cpu_layers(room, 1.0e9, lb, 48, kv, 0), 37,
                   "no scratch: 11 layers on the GPU");
    /* 5-224: GPT-OSS-20B's CUDA probe (7.89 GB free): 3.17 GB own bytes
     * measured, 1.41 GB of them F16 copies the real part does not get. */
    TEST_ASSERT(fabs(placement_moe_split_own(3.21e9, 3.20e9, 0.04e9, 1.76e9) - 1.77e9) < 1,
                "a count: the probe's elastic copies do not count, the runtime's 10 MB do");
    TEST_ASSERT(fabs(placement_moe_split_own(3.21e9, 3.20e9, 0.04e9, 0) - 3.17e9) < 1,
                "no count: the measured drop less the KV");
    TEST_ASSERT(fabs(placement_moe_split_own(1.5e9, 1.5e9, 0.04e9, 1.6e9) - 1.46e9) < 1,
                "a count above the drop: the drop");
    TEST_ASSERT(fabs(placement_moe_split_own(1.0e9, 1.4e9, 0.04e9, 0.9e9) - 0.96e9) < 1,
                "a part holding bytes outside the drop (Vulkan's readback): the drop");
    TEST_ASSERT_EQ(placement_moe_cpu_layers(room, 1.0e9, lb, 48, kv, 1.33e9 + 2 * 393e6), 43,
                   "scratch and stream buffers: 5 layers on the GPU");
    TEST_ASSERT_EQ(placement_moe_cpu_layers(1e9, 2e9, lb, 48, 0, 0), 48,
                   "nothing fits: every layer on the host");
    TEST_ASSERT_EQ(placement_moe_cpu_layers(1e12, 1e9, lb, 48, kv, 0), 0,
                   "everything fits: none on the host");
    double dense_first[4] = { 0, 5e8, 5e8, 5e8 };
    TEST_ASSERT_EQ(placement_moe_cpu_layers(1.1e9, 0, dense_first, 4, 0, 0), 2,
                   "a leading dense layer counts toward the leading layers");
    TEST_ASSERT_EQ(placement_split_rows(256, 16), 512, "crossover 256: 512 rows");
    TEST_ASSERT_EQ(placement_split_rows(512, 16), 512, "crossover 512: capped at 512");
    TEST_ASSERT_EQ(placement_split_rows(64, 16), 256, "crossover 64: at least 256");
    TEST_ASSERT_EQ(placement_split_rows(0, 16), 256, "no streaming: 256");
    TEST_ASSERT_EQ(placement_split_rows(0, 600), 600, "more slots than rows: a row each");
    /* Row 5-278: the default pass follows the model's count, not the one a
     * part streams from. Each of today's cases, by the model's count (the
     * shared rule) and what master gave its pass (placement_split_rows of
     * the part's count, which was the model's): the pass is master's, and
     * it stays so whichever count the part streams from (CUDA lowers it to
     * 128 on a PCIe 5.0 x16 link). A count DAVROS_MOE_STREAM_ROWS set still
     * sets the pass, and a part that does not stream keeps 256. */
    static const struct { const char *what; int model, master; } pc[] = {
        { "GPT-OSS-20B, 32 MXFP4 experts top 4", 64, 256 },
        { "DeepSeek-V2-Lite, 64 experts top 6", 170, 340 },
        { "Qwen3-30B-A3B, 128 experts top 8 (CUDA's 256 cap)", 256, 512 },
        { "Qwen3.6-35B-A3B, 256 experts top 8 (Vulkan's 512)", 512, 512 },
    };
    TEST_ASSERT_EQ(dv_stream_rows_fixed(32, 4, 1, 0), 64, "GPT-OSS-20B's count");
    TEST_ASSERT_EQ(dv_stream_rows_fixed(64, 6, 0, 0), 170, "DeepSeek-V2-Lite's count");
    for (size_t k = 0; k < sizeof(pc) / sizeof(pc[0]); k++) {
        TEST_ASSERT_EQ(placement_split_rows(pc[k].model, 4), pc[k].master, pc[k].what);
        const int streams[] = { pc[k].model, 256, 128, 64, 8 };
        for (size_t j = 0; j < sizeof(streams) / sizeof(streams[0]); j++)
            TEST_ASSERT_EQ(
                placement_split_rows(placement_split_basis(streams[j], 0, pc[k].model), 4),
                pc[k].master, "the default pass does not move with the stream count");
    }
    TEST_ASSERT_EQ(placement_split_rows(placement_split_basis(0, 0, 256), 4), 256,
                   "a split that does not stream: 256 rows a pass, as master");
    TEST_ASSERT_EQ(placement_split_rows(placement_split_basis(96, 1, 256), 4),
                   placement_split_rows(96, 4), "DAVROS_MOE_STREAM_ROWS=96 sets the pass");
    TEST_ASSERT_EQ(placement_split_rows(placement_split_basis(0, 1, 256), 4), 256,
                   "DAVROS_MOE_STREAM_ROWS=0: no streaming, 256 rows a pass, as master");
}

/* Several devices (5.6): arnold-like numbers, per layer of SmolLM2-1.7B
 * at 4 rows: the GTX 1050 Ti on NVK 9 ms a layer + 20 ms, the UHD 630
 * 14 ms + 10 ms, the CPU 3 ms + 2 ms. */
static void test_split_n(void) {
    PlacementCost c[3] = { { 0.009, 0.020 }, { 0.014, 0.010 }, { 0.003, 0.002 } };
    int cap[3] = { 24, 24, 24 }, l[3] = { 0, 0, 0 };
    double step = 0;
    TEST_ASSERT_EQ(placement_split_n(24, 2, c, cap, l, &step), 0, "two GPUs hold 24 layers");
    /* 14 x 9 + 20 = 146 ms against 10 x 14 + 10 = 150: the best max. */
    TEST_ASSERT(l[0] == 14 && l[1] == 10, "two GPUs: 14 on the faster per layer, 10 on the other");
    TEST_ASSERT(fabs(step - 0.150) < 1e-9, "its largest stage");
    int best = 1000000;
    for (int a = 0; a <= 24; a++) {
        double t0 = a ? 20 + 9 * a : 0, t1 = 24 - a ? 10 + 14 * (24 - a) : 0;
        int m = (int)(t0 > t1 ? t0 : t1);
        if (m < best) best = m;
    }
    TEST_ASSERT_EQ((int)(step * 1000 + 0.5), best, "the greedy finds the exhaustive optimum");
    cap[0] = 6;
    l[0] = l[1] = 0;
    TEST_ASSERT_EQ(placement_split_n(24, 2, c, cap, l, &step), 0, "a 6-layer cap");
    TEST_ASSERT(l[0] == 6 && l[1] == 18, "the capped device is full, the other takes the rest");
    cap[0] = 6; cap[1] = 6;
    l[0] = l[1] = 0;
    TEST_ASSERT_EQ(placement_split_n(24, 2, c, cap, l, &step), -1, "12 layers of room for 24: -1");
    cap[0] = cap[1] = cap[2] = 24;
    l[0] = l[1] = l[2] = 0;
    TEST_ASSERT_EQ(placement_split_n(24, 3, c, cap, l, &step), 0, "two GPUs and the CPU");
    TEST_ASSERT(l[2] > l[0] && l[2] > l[1] && l[0] + l[1] + l[2] == 24,
                "the fastest device (the CPU here) takes the most layers");
    /* A device too slow to help is left out. */
    PlacementCost slow[2] = { { 0.001, 0.0 }, { 0.050, 0.500 } };
    l[0] = l[1] = 0;
    TEST_ASSERT_EQ(placement_split_n(24, 2, slow, cap, l, &step), 0, "a slow second device");
    TEST_ASSERT(l[0] == 24 && l[1] == 0, "a device whose one layer costs more than all on the other: 0");
    /* The output layer's device keeps one layer however slow it is. */
    l[0] = 0; l[1] = 1;
    TEST_ASSERT_EQ(placement_split_n(24, 2, slow, cap, l, &step), 0, "a minimum of one on the last");
    TEST_ASSERT(l[0] == 23 && l[1] == 1 && fabs(step - 0.550) < 1e-9, "the minimum kept, the rest by speed");
    l[0] = 25; l[1] = 0;
    TEST_ASSERT_EQ(placement_split_n(24, 2, slow, cap, l, &step), -1, "a minimum above the cap: -1");
    /* Identical cards: every other layer is a tie, and the earlier device
     * takes the odd one. */
    PlacementCost same[2] = { { 0.005, 0.002 }, { 0.005, 0.002 } };
    int cap25[2] = { 25, 25 };
    l[0] = 0; l[1] = 1;
    TEST_ASSERT_EQ(placement_split_n(25, 2, same, cap25, l, &step), 0, "two identical devices, 25 layers");
    TEST_ASSERT(l[0] == 13 && l[1] == 12, "ties go to the earlier device: 13 and 12");
}

/* The 72B context cap (2026-11-29, w6 report): Qwen2.5-72B Q4_K_M over
 * four T4s at --parallel 16. A layer as cu_model stores it is 614.9 MB
 * (Q4_K projections and ffn_down converted to Q8_0: 29568 columns are not
 * a multiple of 256), every part adds 621.2 MB (256-row scratch, the RoPE
 * table, split attention's partials, the dequant scratch for the 29568 x
 * 8192 down projection), the last part 1187.3 MB (its Q6_K head and 256
 * rows of logits), and a layer's F16 K and V take 4096 bytes a position.
 * Each T4 is taken as 15.3 GB free less the 512 MiB reserve. */
static void dev72(PlacementDevFit *f, const int *layers, int n) {
    for (int i = 0; i < n; i++) {
        f[i].room = 15.3e9 - 512.0 * 1048576.0;
        f[i].fixed = 614899712.0 * layers[i] + 621218048.0 + (i == n - 1 ? 1187348480.0 : 0);
        f[i].kv_per_pos = 4096.0 * layers[i];
        f[i].max_pos = 0;
    }
}

static void test_context_72b(void) {
    PlacementDevFit f[4];
    static const int w6[4] = { 22, 22, 21, 15 }, even[4] = { 21, 21, 21, 17 };
    dev72(f, even, 4);
    TEST_ASSERT_EQ(placement_fit_ctx(f, 4, 16, 2048, 256), 768,
                   "21/21/21/17, 16 requests: 768 positions");
    /* Halving from 2048 (the rule before) gets 512 here, and from the
     * w6 run's 1024 too: the largest multiple is what gives 768. */
    int halved = 2048;
    for (int ok = 0; !ok && halved > 256; ) {
        ok = 1;
        for (int i = 0; i < 4; i++) ok &= f[i].fixed + 16.0 * halved * f[i].kv_per_pos <= f[i].room;
        if (!ok) halved /= 2;
    }
    TEST_ASSERT_EQ(halved, 512, "halving stops at 512 where 768 fits");
    TEST_ASSERT_EQ(placement_fit_ctx(f, 4, 4, 2048, 256), 2048, "4 requests: the whole 2048");
    dev72(f, w6, 4);
    TEST_ASSERT_EQ(placement_fit_ctx(f, 4, 16, 2048, 256), 256,
                   "the w6 split 22/22/21/15: device 0 is full at 256");
    TEST_ASSERT_EQ(placement_fit_ctx(f, 4, 16, 200, 256), 200,
                   "a context below the step: kept whole when it fits");
    f[0].room = 1e9;
    TEST_ASSERT_EQ(placement_fit_ctx(f, 4, 16, 2048, 256), 0, "a part over its room: 0 (refused)");
    dev72(f, even, 4);
    f[2].fixed = -1;
    TEST_ASSERT_EQ(placement_fit_ctx(f, 4, 16, 2048, 256), 0,
                   "a part the backend cannot size: 0 (refused)");
    /* A CPU part: its KV budget bounds every request's positions together. */
    PlacementDevFit cpu[2] = { { 1, 0, 0, 16 * 600 }, { 1e12, 0, 1, 0 } };
    TEST_ASSERT_EQ(placement_fit_ctx(cpu, 2, 16, 2048, 256), 512,
                   "a CPU budget of 9600 positions: 512 each");
}

/* 5-135: a GPU part's bytes are the backend's own count (part_fixed_bytes)
 * when it has one; a backend without it is estimated by the file's share,
 * with an F16 head only on a part that has the last layer and not the
 * first (the share of a whole model holds its embedding, which stands in
 * for the head: review w8-place-5, F3). A backend's count takes the room
 * less a fixed 512 MiB on a device with its own memory, and 85% of it on a
 * host-memory device or for the estimate (F4). */
static size_t stub_fixed(const DvDevice *d, const Config *cfg, const TransformerWeights *w,
                         const DvPartSpec *spec) {
    (void)d; (void)cfg; (void)w;
    return (size_t)(spec->l1 - spec->l0) * 1000 + (size_t)spec->max_seq +
           (spec->attention == DV_ATTN_GQA ? 7 : 0);   /* GQA's partials */
}

static size_t stub_fixed_none(const DvDevice *d, const Config *cfg, const TransformerWeights *w,
                              const DvPartSpec *spec) {
    (void)d; (void)cfg; (void)w; (void)spec;
    return 0;
}

static int stub_host_mem;
static size_t stub_free_b;
static int stub_host_memory(const DvDevice *d) { (void)d; return stub_host_mem; }
static size_t stub_free(const DvDevice *d) { (void)d; return stub_free_b; }

static void test_part_bytes(void) {
    enum { L = 24 };
    Config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.dim = 2560; cfg.hidden_dim = 6912; cfg.n_layers = L; cfg.n_heads = 20;
    cfg.n_kv_heads = 5; cfg.vocab_size = 128256;
    TransformerWeights w;
    memset(&w, 0, sizeof(w));
    DvBackendOps est;
    memset(&est, 0, sizeof(est));
    est.size = sizeof(est);
    est.name = "estimate";
    /* Step 1: a backend without a count: the file's share. */
    const size_t file = 1187801280, head = (size_t)128256 * 2560 * 2;
    GpuPartSize all = { 0, L, 256, 512, file, DV_ATTN_HEAD, 1, NULL };
    TEST_ASSERT_EQ(device_part_bytes(&est, NULL, &cfg, &w, NULL, &all), file / L * L,
                   "a whole model without a count: the file's share, no head on top");
    GpuPartSize back = { 12, L, 256, 512, file, DV_ATTN_HEAD, 1, NULL };
    TEST_ASSERT_EQ(device_part_bytes(&est, NULL, &cfg, &w, NULL, &back), file / L * 12 + head,
                   "the last layers without the first: their share and the F16 head");
    GpuPartSize front = { 0, 12, 256, 512, file, DV_ATTN_HEAD, 1, NULL };
    TEST_ASSERT_EQ(device_part_bytes(&est, NULL, &cfg, &w, NULL, &front), file / L * 12,
                   "the first layers: their share, no head");
    /* Step 2: a backend's own count, and its estimate when the count fails. */
    DvBackendOps cnt = est;
    cnt.name = "counted";
    cnt.part_fixed_bytes = stub_fixed;
    TEST_ASSERT_EQ(device_part_bytes(&cnt, NULL, &cfg, &w, NULL, &all), (size_t)L * 1000 + 256,
                   "a backend's own count when it has one");
    /* 5-154: --gpu-attention gqa reaches the count of a module that reads
     * DvPartSpec.attention (ABI 20); one of ABI 19 is asked for head, what
     * its create makes. The default is head either way. */
    cnt.abi = DV_ABI_PART_ATTENTION;
    GpuPartSize gqa = all;
    gqa.attention = DV_ATTN_GQA;
    TEST_ASSERT_EQ(device_part_bytes(&cnt, NULL, &cfg, &w, NULL, &gqa), (size_t)L * 1000 + 256 + 7,
                   "--gpu-attention gqa: an ABI 20 module counts the part with GQA");
    TEST_ASSERT_EQ(device_part_bytes(&cnt, NULL, &cfg, &w, NULL, &all), (size_t)L * 1000 + 256,
                   "the default: an ABI 20 module counts the part with head attention");
    cnt.abi = DV_ABI_PART_ATTENTION - 1;
    TEST_ASSERT_EQ(device_part_bytes(&cnt, NULL, &cfg, &w, NULL, &gqa), (size_t)L * 1000 + 256,
                   "--gpu-attention gqa: an ABI 19 module is asked for head attention");
    cnt.part_fixed_bytes = stub_fixed_none;
    TEST_ASSERT_EQ(device_part_bytes(&cnt, NULL, &cfg, &w, NULL, &back), file / L * 12 + head,
                   "a count of 0: the estimate");
    /* Step 3: the room a part may take. */
    const size_t gb = (size_t)1 << 30, mib = (size_t)1 << 20;
    TEST_ASSERT_EQ(device_part_room(&est, NULL, 20 * gb), 20 * gb / 100 * 85,
                   "an estimate keeps 15% spare");
    cnt.device_host_memory = stub_host_memory;
    cnt.device_free = stub_free;
    stub_host_mem = 0;
    stub_free_b = 20 * gb;
    TEST_ASSERT_EQ(device_part_room(&cnt, NULL, 20 * gb), 20 * gb - 512 * mib,
                   "a count on the device's own memory keeps 512 MiB spare");
    TEST_ASSERT_EQ(device_part_room(&cnt, NULL, 256 * mib), 0, "a room under the reserve: none");
    stub_free_b = 0;
    TEST_ASSERT_EQ(device_part_room(&cnt, NULL, 20 * gb), 20 * gb / 100 * 85,
                   "a device that cannot say what is free keeps 15% spare");
    stub_free_b = 20 * gb;
    stub_host_mem = 1;
    TEST_ASSERT_EQ(device_part_room(&cnt, NULL, 20 * gb), 20 * gb / 100 * 85,
                   "a count on a host-memory device keeps 15% spare");
}

/* A count with a Vulkan part's split-K scratch: 136 MB more from 1024
 * positions (review w8-place-5b, F8), and 1 KB of KV a position. */
static size_t stub_fixed_split(const DvDevice *d, const Config *cfg, const TransformerWeights *w,
                               const DvPartSpec *spec) {
    (void)d; (void)cfg; (void)w;
    return (size_t)1000000000 + (spec->max_seq >= 1024 ? (size_t)136000000 : 0);
}

static size_t stub_kv_1k(const DvDevice *d, const Config *cfg, const MoEConfig *mc, int l0,
                         int l1) {
    (void)d; (void)cfg; (void)mc; (void)l0; (void)l1;
    return 1000;
}

static void test_part_ctx(void) {
    Config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.n_layers = 24;
    TransformerWeights w;
    memset(&w, 0, sizeof(w));
    DvBackendOps cnt;
    memset(&cnt, 0, sizeof(cnt));
    cnt.size = sizeof(cnt);
    cnt.name = "counted";
    cnt.part_fixed_bytes = stub_fixed_split;
    cnt.kv_bytes_per_pos = stub_kv_1k;
    GpuPartSize ps = { 0, 24, 4096, 512, 0, DV_ATTN_HEAD, 1, NULL };
    /* 1.1 GB: 1.0 GB and the KV of 4096 positions fit only without the
     * scratch; the count at 4096 (1.14 GB) alone is over. */
    TEST_ASSERT_EQ(device_part_ctx(&cnt, NULL, &cfg, &w, NULL, &ps, 1100000000, 1, 0), 768,
                   "a part over its room at 4096 positions fits at 768, its count without the "
                   "scratch");
    TEST_ASSERT_EQ(device_part_ctx(&cnt, NULL, &cfg, &w, NULL, &ps, 1200000000, 1, 0), 4096,
                   "room for the scratch: the whole 4096");
    /* 5-163: 96 KB short of 4096 positions costs one 256-position step,
     * not half the context. */
    TEST_ASSERT_EQ(device_part_ctx(&cnt, NULL, &cfg, &w, NULL, &ps, 1140000000, 1, 0), 3840,
                   "a part a little over its room loses one step");
    TEST_ASSERT_EQ(device_part_ctx(&cnt, NULL, &cfg, &w, NULL, &ps, 1150000000, 4, 0), 3328,
                   "4 requests: the largest multiple of 256 that fits (halving gave 2048)");
    /* Row 3-13: paged, the 4 requests need one context and 256 positions each, not 4 whole
     * contexts, so the whole 4096 fits where contiguous KV cut it to 3328. */
    TEST_ASSERT_EQ(device_part_ctx(&cnt, NULL, &cfg, &w, NULL, &ps, 1150000000, 4, 1), 4096,
                   "4 requests, paged: the whole context fits");
    TEST_ASSERT_EQ(device_part_ctx(&cnt, NULL, &cfg, &w, NULL, &ps, 1000100000, 1, 0), 0,
                   "not even 256 positions: refused");
    ps.max_seq = 100;
    TEST_ASSERT_EQ(device_part_ctx(&cnt, NULL, &cfg, &w, NULL, &ps, 1000100000, 1, 0), 100,
                   "a context under 256 is its own floor");
}

/* Row 5-274: Gemma 4 31B's KV on thor's card, by device_swa_ctx. Its 60 layers keep 901120
 * bytes of F16 KV a position, 819200 of them in the 50 sliding layers (window 1024). With
 * 18.3 GB of weights and buffers and 23.5 GB of room, 4 x 2048 does not fit as one kind
 * (every request's whole context: 7.4 GB; device_part_ctx cuts it to 1280, as master does),
 * and fits with sliding blocks: 4 x 2048 of the other layers and 4 x 70 sliding blocks
 * (64 kept after a step and one more during it) and a 512-row chunk's 32, all of which the
 * room buys. A room too small for even the floor gives 0. */
static size_t stub_fixed_g31(const DvDevice *d, const Config *cfg, const TransformerWeights *w,
                             const DvPartSpec *spec) {
    (void)d; (void)cfg; (void)w;
    return (size_t)18300000000ULL + (spec->kv_blocks_swa > 0 ? (size_t)8 << 20 : 0);
}

static size_t stub_kv_g31(const DvDevice *d, const Config *cfg, const MoEConfig *mc, int l0,
                          int l1) {
    (void)d; (void)cfg; (void)mc; (void)l0; (void)l1;
    return 901120;
}

static size_t stub_kv_g31_swa(const DvDevice *d, const Config *cfg, const MoEConfig *mc, int l0,
                              int l1) {
    (void)d; (void)cfg; (void)mc; (void)l0; (void)l1;
    return 819200;
}

static void test_swa_ctx(void) {
    Config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.n_layers = 60;
    cfg.swa_window = 1024;
    TransformerWeights w;
    memset(&w, 0, sizeof(w));
    DvBackendOps g;
    memset(&g, 0, sizeof(g));
    g.size = sizeof(g);
    g.name = "counted";
    g.part_fixed_bytes = stub_fixed_g31;
    g.kv_bytes_per_pos = stub_kv_g31;
    g.kv_bytes_per_pos_swa = stub_kv_g31_swa;
    GpuPartSize ps = { 0, 60, 2048, 512, 0, DV_ATTN_HEAD, 4, NULL };
    const size_t room = 23500000000ULL;
    TEST_ASSERT_EQ(device_part_ctx(&g, NULL, &cfg, &w, NULL, &ps, room, 4, 0), 1280,
                   "one kind: 4 requests of 2048 do not fit, 1280 do");
    int full = 0, swa = 0;
    TEST_ASSERT_EQ(device_swa_ctx(&g, NULL, &cfg, &w, NULL, &ps, room, 4, 1, &full, &swa), 2048,
                   "sliding blocks: 4 requests of 2048 fit");
    TEST_ASSERT_EQ(batch_core_swa_keep(1024, 2048), 69, "a sequence keeps 69 sliding blocks");
    TEST_ASSERT(full == 4 * 128 && swa == 4 * 70 + 32,
                "sliding blocks: every request's whole context of each kind fits");
    TEST_ASSERT_EQ(device_swa_ctx(&g, NULL, &cfg, &w, NULL, &ps, 18400000000ULL, 4, 1, &full,
                                  &swa), 0, "sliding blocks: a room short of the floor: 0");
    /* A core with two kinds keeps no prefix cache, so one kind stays wherever it starts the
     * asked context: paged, one kind starts 4 x 2048 here (360 of the 512 blocks), and only
     * --sliding-kv capacity takes two kinds there (all 512 full blocks). */
    DeviceSetupOptions o;
    memset(&o, 0, sizeof(o));
    o.slots = 4;
    o.rows = 512;
    o.ctx_given = 1;
    TEST_ASSERT_EQ(device_part_ctx(&g, NULL, &cfg, &w, NULL, &ps, room, 4, 1), 2048,
                   "one kind, paged: 4 requests of 2048 start");
    const long long least = 2048;   /* gpu_kv_plan's floor with --ctx-size given */
    full = swa = 0;
    TEST_ASSERT(device_swa_plan(&g, NULL, &cfg, &w, NULL, &ps, room, &o, 2048, least, &full,
                                &swa) == 0 && full == 0 && swa == 0,
                "sliding blocks: one kind where one kind starts the asked context");
    o.sliding_kv = 1;
    TEST_ASSERT(device_swa_plan(&g, NULL, &cfg, &w, NULL, &ps, room, &o, 2048, least, &full,
                                &swa) == 2048 && full == 4 * 128 && swa == 4 * 70 + 32,
                "sliding blocks: --sliding-kv capacity takes two kinds there");
    /* A10G's counts at 4 x 1024 (2026-12-26): one kind's 242 blocks hold 3.8 whole contexts,
     * two kinds' 217 + 244 hold 3.3: no gain, one kind. With room for every request's whole
     * context in one kind, two kinds hold no more either. */
    full = swa = 0;
    TEST_ASSERT(device_swa_plan(&g, NULL, &cfg, &w, NULL, &ps, 40000000000ULL, &o, 2048, least,
                                &full, &swa) == 0 && full == 0,
                "sliding blocks: capacity keeps one kind where two hold no more");
    /* Past what one kind starts (4 x 8192: one kind stops at 5632), two kinds by default. */
    o.sliding_kv = 0;
    ps.max_seq = 8192;
    const int one8k = device_part_ctx(&g, NULL, &cfg, &w, NULL, &ps, room, 4, 1);
    TEST_ASSERT_EQ(one8k, 5632, "one kind, paged: 4 requests of 8192 are cut to 5632");
    TEST_ASSERT(device_swa_plan(&g, NULL, &cfg, &w, NULL, &ps, room, &o, one8k, one8k, &full,
                                &swa) == 8192 && full > 0 && swa > 0,
                "sliding blocks: two kinds where one kind cannot start the asked context");
}

static void test_pick_pipeline_n(void) {
    /* k = 2 agrees with placement_pick_pipeline. */
    const double h2[2] = { 0.020, 0.018 }, f2[2] = { 0.022, 0.020 };
    TEST_ASSERT_EQ(placement_pick_pipeline_n(2, h2, f2, 0.03), placement_pick_pipeline(0.020, 0.018, 0.022, 0.020, 0.03),
                   "two stages: as placement_pick_pipeline");
    /* Three equal bandwidth-bound stages: a round is the sum of the halves
     * (3 x 20 ms) against 3 x 20.5 ms serial: two groups overlap only two
     * stages at a time, so 3 stages gain less than 2 do. */
    const double h3[3] = { 0.020, 0.020, 0.020 }, f3[3] = { 0.0205, 0.0205, 0.0205 };
    TEST_ASSERT(!placement_pick_pipeline_n(3, h3, f3, 0.03), "three stages, half rows nearly as slow: serial");
    const double f3b[3] = { 0.035, 0.035, 0.035 };
    TEST_ASSERT(placement_pick_pipeline_n(3, h3, f3b, 0.03), "three stages, rows cost time: the pipeline");
    const double hz[3] = { 0.020, 0, 0.020 };
    TEST_ASSERT(!placement_pick_pipeline_n(3, hz, f3b, 0.03), "a failed probe: serial");
    static const int rows[3] = { 1, 2, 4 };
    static const double t[9] = { 0.020, 0.020, 0.020, 0.0205, 0.0205, 0.0205, 0.035, 0.035, 0.035 };
    TEST_ASSERT_EQ(placement_pipe_min_n(rows, t, 3, 3, 0.03), 4, "three stages: the pipeline from 4 requests");
}

int main(void) {
    RUN_TEST(test_part_bytes);
    RUN_TEST(test_part_ctx);
    RUN_TEST(test_swa_ctx);
    RUN_TEST(test_split_n);
    RUN_TEST(test_context_72b);
    RUN_TEST(test_pick_pipeline_n);
    RUN_TEST(test_heap_room);
    RUN_TEST(test_cache);
    RUN_TEST(test_cache_bytes);
    RUN_TEST(test_pick_stable);
    RUN_TEST(test_pick_stable_paired);
    RUN_TEST(test_pick_stable_tie);
    RUN_TEST(test_pick_prompts);
    RUN_TEST(test_pick_stable_noise);
    RUN_TEST(test_route_step);
    RUN_TEST(test_pick_route);
    RUN_TEST(test_pick_route_cached);
    RUN_TEST(test_pick_pipeline);
    RUN_TEST(test_mix);
    RUN_TEST(test_cost_fit);
    RUN_TEST(test_pick_split);
    RUN_TEST(test_pick_fit);
    RUN_TEST(test_pick_layers_at);
    RUN_TEST(test_pick_data);
    RUN_TEST(test_moe_cpu_layers);
    TEST_SUMMARY();
}
