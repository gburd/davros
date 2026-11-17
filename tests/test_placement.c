/*
 * tests/test_placement.c: the --placement auto planner's arithmetic
 * (engine/placement.h, ROADMAP 5.4).
 */
#include "test_harness.h"
#include "engine/placement.h"

#include <math.h>

static void test_cost_fit(void) {
    /* 4 layers 10 ms, 12 layers 26 ms: 2 ms a layer, 2 ms fixed. */
    PlacementCost c = placement_cost_fit(4, 0.010, 12, 0.026);
    TEST_ASSERT(fabs(c.per_layer - 0.002) < 1e-12 && fabs(c.fixed - 0.002) < 1e-12, "two points give the line");
    c = placement_cost_fit(4, 0.012, 8, 0.011);
    TEST_ASSERT(c.per_layer == 0 && c.fixed == 0.012, "an inverted pair is clamped at 0 per layer");
}

static void test_pick_split(void) {
    /* 24 layers. CPU 3 ms a layer, GPU 0.5 ms a layer + 4 ms fixed: g = 20
     * gives max(cpu 12 ms, gpu 14 ms); g = 19 max(15, 13.5), g = 21
     * max(9, 14.5). */
    PlacementCost cpu = { 0.003, 0.0 }, gpu = { 0.0005, 0.004 };
    double step = 0;
    int g = placement_pick_split(24, 1, 23, cpu, gpu, &step);
    TEST_ASSERT_EQ(g, 20, "balanced split: the smallest max(cpu, gpu)");
    TEST_ASSERT(fabs(step - 0.014) < 1e-9, "its predicted step");
    g = placement_pick_split(24, 1, 12, cpu, gpu, &step);
    TEST_ASSERT_EQ(g, 12, "VRAM caps the GPU at 12 layers: all 12 go there");
    g = placement_pick_split(24, 5, 3, cpu, gpu, &step);
    TEST_ASSERT_EQ(g, 3, "no room for the minimum: the cap");
    /* A GPU slower per layer than the CPU still takes layers while its
     * fixed cost leaves the CPU stage the longer one. */
    PlacementCost slow = { 0.004, 0.0 };
    g = placement_pick_split(10, 1, 9, cpu, slow, &step);
    TEST_ASSERT_EQ(g, 4, "slow GPU: 4 layers (cpu 18 ms, gpu 16 ms)");
}

static void test_pick_layers(void) {
    double step[2];
    /* floki, SmolLM2-1.7B Q8_0 at --parallel 32 (review F9): 32 x 1024
     * positions do not fit the RTX with the whole model, but its weights
     * do. Probe at 16 rows: CPU 8.84 ms a layer, GPU 0.37 ms a layer +
     * 2.11 ms. The best split (20 on the GPU) takes 35.4 + 9.5 ms against
     * 11.0 ms for all 24 layers on the GPU: the whole model. */
    PlacementLayers rtx = { 24, 20, 1, { 0.00884, 0 }, { 0.00037, 0.00211 } };
    TEST_ASSERT_EQ(placement_pick_layers(&rtx, PLACEMENT_SPLIT_MARGIN, step), 24,
                   "RTX 1.7B c32: the whole model, its context cut");
    TEST_ASSERT(fabs(step[0] - 0.04487) < 1e-6 && fabs(step[1] - 0.01099) < 1e-6, "its two predicted steps");
    /* The same probe when the whole model does not fit (the 7B): split. */
    rtx.whole_fits = 0;
    TEST_ASSERT_EQ(placement_pick_layers(&rtx, PLACEMENT_SPLIT_MARGIN, step), 20,
                   "whole model does not fit: the split");
    TEST_ASSERT(step[1] == 0, "no whole-model step then");
    /* A weak GPU (3 ms a layer + 2 ms) beside a CPU at 1 ms a layer: 5
     * layers on the GPU (CPU 19 ms, GPU 17 ms) take 36 ms serially
     * against 74 ms for the whole model: the split, even though it fits. */
    PlacementLayers weak = { 24, 20, 1, { 0.001, 0 }, { 0.003, 0.002 } };
    TEST_ASSERT_EQ(placement_pick_layers(&weak, PLACEMENT_SPLIT_MARGIN, step), 5, "weak GPU: the split");
    /* CPU 2 ms a layer, GPU 1 ms: the pipeline's best (16 on the GPU, 16
     * ms a stage) would beat 24 ms, but serially it takes 32: the whole
     * model (only a pipeline could win, and that is data mode's place). */
    PlacementLayers half = { 24, 20, 1, { 0.002, 0 }, { 0.001, 0 } };
    TEST_ASSERT_EQ(placement_pick_layers(&half, PLACEMENT_SPLIT_MARGIN, step), 24,
                   "a split that wins only as a pipeline: the whole model");
    /* The margin, with that weak GPU (whole model 74 ms): a CPU at 2.8 ms
     * a layer gives a split (11 on the GPU) of 71.4 ms, 3.5% faster: the
     * whole model. At 2.2 ms (10 on the GPU) 62.8 ms, 15% faster: split. */
    PlacementLayers m4 = { 24, 20, 1, { 0.0028, 0 }, { 0.003, 0.002 } };
    TEST_ASSERT_EQ(placement_pick_layers(&m4, PLACEMENT_SPLIT_MARGIN, step), 24, "a split 3.5% faster: the whole model");
    PlacementLayers m15 = { 24, 20, 1, { 0.0022, 0 }, { 0.003, 0.002 } };
    TEST_ASSERT_EQ(placement_pick_layers(&m15, PLACEMENT_SPLIT_MARGIN, step), 10, "a split 15% faster: the split");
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

    /* 24 layers, the GPU holds 20 with the full context, the whole model
     * with a shorter one. 1 request: the best split (15 on the GPU) takes
     * 13.5 + 13 ms serially against 20.2 for the whole model on the GPU.
     * 4: 24 + 25 against 49, no gain. 16: 9 on the GPU, 60 + 55 against
     * 145: the split. */
    double step[2];
    PlacementLayers pl = { 24, 20, 1, { 0, 0 }, { 0, 0 } };
    TEST_ASSERT_EQ(placement_pick_layers_at(&pl, pr, 3, 1, PLACEMENT_SPLIT_MARGIN, step), 24,
                   "1 request: the whole model on the GPU");
    TEST_ASSERT(fabs(step[1] - 0.0202) < 1e-9, "its step");
    TEST_ASSERT_EQ(placement_pick_layers_at(&pl, pr, 3, 4, PLACEMENT_SPLIT_MARGIN, step), 24,
                   "4 requests: the split ties the whole model: whole");
    TEST_ASSERT_EQ(placement_pick_layers_at(&pl, pr, 3, 16, PLACEMENT_SPLIT_MARGIN, step), 9,
                   "16 requests: 9 layers on the GPU");
    TEST_ASSERT(fabs(step[0] - 0.115) < 1e-9 && fabs(step[1] - 0.145) < 1e-9, "its two steps");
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
    TEST_ASSERT_EQ(placement_pipe_min(rows, c, g, 5, 0.03), 8, "7B-like: the pipeline from 8 requests");
    static const double c2[5] = { 0.070, 0.140, 0.280, 0.560, 1.120 }, g2[5] = { 0.070, 0.140, 0.280, 0.560, 1.120 };
    TEST_ASSERT_EQ(placement_pipe_min(rows, c2, g2, 5, 0.03), 2, "compute-bound and balanced: from 2");
    static const double c3[5] = { 0.07, 0.07, 0.07, 0.07, 0.07 }, g3[5] = { 0.001, 0.001, 0.001, 0.001, 0.001 };
    TEST_ASSERT_EQ(placement_pipe_min(rows, c3, g3, 5, 0.03), 0, "CPU-bound at every size: never");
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

int main(void) {
    RUN_TEST(test_route_step);
    RUN_TEST(test_pick_route);
    RUN_TEST(test_pick_pipeline);
    RUN_TEST(test_mix);
    RUN_TEST(test_cost_fit);
    RUN_TEST(test_pick_split);
    RUN_TEST(test_pick_layers);
    RUN_TEST(test_pick_layers_at);
    RUN_TEST(test_pick_data);
    TEST_SUMMARY();
}
