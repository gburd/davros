#ifndef DAVROS_CLI_PLACEMENT_H
#define DAVROS_CLI_PLACEMENT_H

/*
 * cli/placement: the --placement auto planner's arithmetic (ROADMAP 5.4,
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
 *     max(cpu stage, gpu stage), the two-group pipeline's step.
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

/* 1 when serving on both devices at once (tokens per second both_tps, the
 * two together) beats the GPU alone (gpu_tps) by more than margin (0.02:
 * 2%), else 0. */
int placement_pick_data(double gpu_tps, double both_tps, double margin);

/* Data mode's best decode throughput with `slots` requests split between
 * the devices, at least one on the CPU: max over m in [1, slots] of
 * (slots - m) / gpu(slots - m) + m / cpu(m), where a PlacementCost here is
 * a step's seconds per row (per_layer) and fixed seconds. The caller
 * scales each device's cost by how much slower it ran with the other
 * busy. *cpu_rows gets the best m (may be NULL). */
double placement_mix_tps(int slots, PlacementCost gpu, PlacementCost cpu, int *cpu_rows);

#endif /* DAVROS_CLI_PLACEMENT_H */
