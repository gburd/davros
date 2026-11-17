#ifndef DAVROS_ENGINE_PLACEMENT_H
#define DAVROS_ENGINE_PLACEMENT_H

/*
 * engine/placement: the --placement auto planner's arithmetic (ROADMAP 5.4,
 * 2026-11-16), apart from any device so it can be tested on numbers.
 *
 * device_setup measures the devices and asks these functions what to do:
 *   - a model that fits on the GPU runs there alone (single), unless the
 *     CPU running its own requests beside the GPU adds throughput (data):
 *     placement_pick_data compares the GPU alone with both devices running
 *     at the same time (so a CPU that slows a GPU on the same die, or the
 *     fence-waiting thread, is counted);
 *   - a model that does not fit is split by layers: placement_pick_split
 *     takes per-layer step times on each device and the most layers the
 *     GPU holds, and returns the GPU layer count with the smallest
 *     max(cpu stage, gpu stage), the two-group pipeline's step;
 *   - a model whose weights fit, but not with a full context for every
 *     request, stays whole on the GPU with a shorter context unless the
 *     split is clearly faster (placement_pick_layers).
 */

/* A device's step time for a range of layers, from two measured ranges:
 * seconds = layers * per_layer + fixed (embedding, classifier, launch and
 * fence costs on the GPU). */
typedef struct {
    double per_layer;
    double fixed;
} PlacementCost;

/* The cost model through two measurements: t_a seconds for a layers and t_b
 * for b layers (a != b). per_layer is clamped at 0 (noise can invert two
 * close measurements). */
PlacementCost placement_cost_fit(int a, double t_a, int b, double t_b);

/* GPU layers g in [g_min, g_max] (layers n - g .. n - 1 on the GPU, the
 * rest on the CPU) that minimise the pipeline's step, max(cpu(n - g),
 * gpu(g)); the larger g on a tie (less host traffic). g_max < g_min
 * returns g_max. *step gets the predicted step seconds (may be NULL). */
int placement_pick_split(int n, int g_min, int g_max, PlacementCost cpu, PlacementCost gpu,
                         double *step);

/* auto's layer split from the probe's cost lines (2026-11-16, review F9):
 * n layers; the GPU holds at most g_max of them with a full context per
 * request; whole_fits: the whole model fits the GPU with a shorter
 * context (what the server does without a split). */
typedef struct {
    int n, g_max, whole_fits;
    PlacementCost cpu, gpu;
} PlacementLayers;

/* The GPU layer count auto runs: placement_pick_split's g, or n (the whole
 * model on the GPU) when it fits and the split is not faster by more
 * than margin even with its parts run one after the other, cpu(n - g) +
 * gpu(g) against gpu(n): the pipeline only makes a split faster than
 * that, and auto may run it serially (placement_pipe_min), so a split
 * taken here is never slower than the whole model by the probe. A split
 * that wins only as a pipeline (a CPU slower per layer than the GPU) is
 * not taken for a model that fits: there it buys context, not speed, and
 * data mode is how such a CPU adds throughput. step[0] gets the split's
 * serial step, step[1] the whole model's (0 when it does not fit). auto
 * uses PLACEMENT_SPLIT_MARGIN: the lines are fits through two short
 * ranges, and a split keeps a CPU busy beside the GPU. */
#define PLACEMENT_SPLIT_MARGIN 0.10
int placement_pick_layers(const PlacementLayers *pl, double margin, double step[2]);

/* Both devices' cost lines measured at one row count per step (auto's
 * probe, 2026-11-17: at 1, 4 and 16 rows, so the split fits the load). */
typedef struct {
    int rows;
    PlacementCost cpu, gpu;
} PlacementProbe;

/* The cost lines at `rows` rows a step, from n probes in increasing rows:
 * linear in rows between the two probes around it, along the nearest two
 * beyond either end (one probe: its lines). Per-layer and fixed seconds
 * are clamped at 0. */
void placement_costs_at(const PlacementProbe *pr, int n, int rows, PlacementCost *cpu,
                        PlacementCost *gpu);

/* auto's GPU layer count for `rows` decode rows a step (one per active
 * request): pl->cpu and pl->gpu become the lines at that row count
 * (placement_costs_at), then placement_pick_layers decides. pl->g_max
 * and pl->whole_fits are the VRAM bound for that many requests. A GPU
 * that is faster per layer at 1 row (bandwidth) can be the slower one at
 * 16 (compute): one request then keeps the whole model on it, sixteen
 * split it. */
int placement_pick_layers_at(PlacementLayers *pl, const PlacementProbe *pr, int n, int rows,
                             double margin, double step[2]);

/* 1 when serving on both devices at once (tokens per second both_tps, the
 * two together) beats the GPU alone (gpu_tps) by more than margin, else 0.
 * auto uses PLACEMENT_DATA_MARGIN: data mode costs a second copy of the
 * model in RAM and a CPU busy beside the GPU, and the probe's estimate
 * is a model, so a small predicted gain is not taken. */
#define PLACEMENT_DATA_MARGIN 0.10
int placement_pick_data(double gpu_tps, double both_tps, double margin);

/* A split's step at `rows` rows: the pipeline's two groups of rows / 2
 * each run their CPU and GPU stages beside each other's, so a round of two
 * steps takes 2 x max(cpu(rows / 2), gpu(rows / 2)) and does what one
 * serial step, cpu(rows) + gpu(rows), does. Returns 1 when the pipeline
 * is faster by more than margin, from the parts' measured step seconds at
 * rows / 2 (c_half, g_half) and rows (c_full, g_full). A CPU-bound split
 * loses: each half group reads the CPU's weights again. */
int placement_pick_pipeline(double c_half, double g_half, double c_full, double g_full, double margin);

/* The fewest active requests from which the pipeline pays: rows[0..n-1]
 * are row counts in doubling order (1, 2, 4, ...), c[] and g[] the CPU and
 * GPU parts' step seconds at each. Returns the smallest rows[k] (k >= 1)
 * such that placement_pick_pipeline holds for it and every larger probed
 * count, or 0 when it holds for none (the split runs serially). */
int placement_pipe_min(const int *rows, const double *c, const double *g, int n, double margin);

/* The margin auto asks of the pipeline over the split run serially. */
#define PLACEMENT_PIPE_MARGIN 0.03

/* Data mode's best decode throughput with `slots` requests split between
 * the devices, at least one on the CPU: max over m in [1, slots] of
 * (slots - m) / gpu(slots - m) + m / cpu(m), where a PlacementCost here is
 * a step's seconds per row (per_layer) and fixed seconds. The caller
 * scales each device's cost by how much slower it ran with the other
 * busy. *cpu_rows gets the best m (may be NULL). */
double placement_mix_tps(int slots, PlacementCost gpu, PlacementCost cpu, int *cpu_rows);

/* Data mode's step model: the seconds of a step at n rows, linear through
 * the startup probe's t1 at 1 row and tn at probe_rows rows, extrapolated
 * past probe_rows (--parallel may exceed it); 0 for n <= 0. A step never
 * gets faster with more rows: when tn < t1 (an RTX probed at 1 row before
 * its clock rose measured 53 ms against 12 ms at 16 rows), t1 is taken as
 * tn, so the line never reaches zero or below. */
double placement_route_step(double t1, double tn, int probe_rows, int n);

/* Data mode's live drag of a route on the other: the other route's
 * step-time scale while this one was busy (shared) over while it was idle
 * (alone), once both were measured (> 0); before that, or when the ratio
 * comes out lower, the startup probe's drag. */
double placement_route_drag(double probe, double shared, double alone);

/* Data mode's admission (2026-11-16): the route a new request goes to.
 * Route r has n[r] requests, gives tps[r] tokens per second now and
 * next[r] with one more (next[r] < 0: no free slot); drag[r] >= 1 is how
 * much slower the other routes step while r is busy. A busy route's gain
 * is next - tps. An idle route (n 0, when another is busy) pays first the
 * drag it would put on the busy ones, total x (1 - 1 / drag), and then
 * must beat the best busy route's gain by wake_margin (1.25): the step
 * model's noise must never wake a CPU route whose forward pass slows the
 * GPU's for a few tokens a second. Returns the route, or -1 when none has
 * a free slot. */
int placement_pick_route(int routes, const int *n, const double *tps, const double *next,
                         const double *drag, double wake_margin);

#endif /* DAVROS_ENGINE_PLACEMENT_H */
