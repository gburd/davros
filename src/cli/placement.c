/*
 * cli/placement.c: see cli/placement.h.
 */
#include "cli/placement.h"

PlacementCost placement_cost_fit(int a, double t_a, int b, double t_b) {
    PlacementCost c = { 0.0, t_a };
    if (a == b) return c;
    c.per_layer = (t_b - t_a) / (double)(b - a);
    if (c.per_layer < 0) c.per_layer = 0;
    c.fixed = t_a - c.per_layer * (double)a;
    if (c.fixed < 0) c.fixed = 0;
    return c;
}

static double cost_at(PlacementCost c, int layers) {
    return layers <= 0 ? 0.0 : c.fixed + c.per_layer * (double)layers;
}

int placement_pick_split(int n, int g_min, int g_max, PlacementCost cpu, PlacementCost gpu,
                         double *step) {
    if (g_max < g_min) {
        if (step) *step = 0;
        return g_max;
    }
    int best = g_max;
    double best_t = -1;
    for (int g = g_max; g >= g_min; g--) {
        double c = cost_at(cpu, n - g), gt = cost_at(gpu, g);
        double t = c > gt ? c : gt;
        if (best_t < 0 || t < best_t) {
            best_t = t;
            best = g;
        }
    }
    if (step) *step = best_t;
    return best;
}

int placement_pick_data(double gpu_tps, double both_tps, double margin) {
    return gpu_tps > 0 && both_tps > gpu_tps * (1.0 + margin);
}

double placement_mix_tps(int slots, PlacementCost gpu, PlacementCost cpu, int *cpu_rows) {
    double best = 0;
    int best_m = 0;
    for (int m = 1; m <= slots; m++) {
        double tps = (double)m / cost_at(cpu, m);
        if (slots - m > 0) tps += (double)(slots - m) / cost_at(gpu, slots - m);
        if (tps > best) {
            best = tps;
            best_m = m;
        }
    }
    if (cpu_rows) *cpu_rows = best_m;
    return best;
}

int placement_pick_pipeline(double c_half, double g_half, double c_full, double g_full, double margin) {
    double round = 2.0 * (c_half > g_half ? c_half : g_half), serial = c_full + g_full;
    return c_half > 0 && g_half > 0 && round * (1.0 + margin) < serial;
}

int placement_pipe_min(const int *rows, const double *c, const double *g, int n, double margin) {
    int min = 0;
    for (int k = n - 1; k >= 1; k--) {
        if (!placement_pick_pipeline(c[k - 1], g[k - 1], c[k], g[k], margin)) break;
        min = rows[k];
    }
    return min;
}
