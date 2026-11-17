/*
 * engine/placement.c: see engine/placement.h.
 */
#include "engine/placement.h"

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

int placement_pick_layers(const PlacementLayers *pl, double margin, double step[2]) {
    double pipe = 0;
    int n = pl->n, g = placement_pick_split(n, 1, pl->g_max, pl->cpu, pl->gpu, &pipe);
    step[0] = cost_at(pl->cpu, n - g) + cost_at(pl->gpu, g);
    step[1] = pl->whole_fits ? cost_at(pl->gpu, n) : 0;
    if (!pl->whole_fits || g >= n) return g;
    return step[0] > 0 && step[0] * (1.0 + margin) < step[1] ? g : n;
}

/* Linear in rows through (r0, a) and (r1, b), clamped at 0. */
static double lerp_rows(int r0, double a, int r1, double b, int rows) {
    double v = r1 == r0 ? a : a + (b - a) * (double)(rows - r0) / (double)(r1 - r0);
    return v > 0 ? v : 0;
}

void placement_costs_at(const PlacementProbe *pr, int n, int rows, PlacementCost *cpu,
                        PlacementCost *gpu) {
    /* The pair of probes to go through: the two around rows, or the
     * nearest two beyond an end. */
    int i = 0;
    while (i + 2 < n && pr[i + 1].rows < rows) i++;
    const PlacementProbe *a = &pr[i], *b = &pr[n > 1 ? i + 1 : i];
    cpu->per_layer = lerp_rows(a->rows, a->cpu.per_layer, b->rows, b->cpu.per_layer, rows);
    cpu->fixed = lerp_rows(a->rows, a->cpu.fixed, b->rows, b->cpu.fixed, rows);
    gpu->per_layer = lerp_rows(a->rows, a->gpu.per_layer, b->rows, b->gpu.per_layer, rows);
    gpu->fixed = lerp_rows(a->rows, a->gpu.fixed, b->rows, b->gpu.fixed, rows);
}

int placement_pick_layers_at(PlacementLayers *pl, const PlacementProbe *pr, int n, int rows,
                             double margin, double step[2]) {
    placement_costs_at(pr, n, rows, &pl->cpu, &pl->gpu);
    return placement_pick_layers(pl, margin, step);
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

double placement_route_step(double t1, double tn, int probe_rows, int n) {
    if (n <= 0) return 0;
    if (tn < t1) t1 = tn;
    if (probe_rows <= 1) return t1;
    return t1 + (tn - t1) * (double)(n - 1) / (double)(probe_rows - 1);
}

double placement_route_drag(double probe, double shared, double alone) {
    double d = shared > 0 && alone > 0 ? shared / alone : probe;
    return d > probe ? d : probe;
}

int placement_pick_route(int routes, const int *n, const double *tps, const double *next,
                         const double *drag, double wake_margin) {
    double total = 0, best_busy = -1, best_idle = -1;
    int busy = -1, idle = -1, any_busy = 0;
    for (int r = 0; r < routes; r++) {
        total += tps[r];
        any_busy |= n[r] > 0;
    }
    for (int r = 0; r < routes; r++) {
        if (next[r] < 0) continue;
        double gain = next[r] - tps[r];
        if (n[r] > 0 || !any_busy) {
            if (busy < 0 || gain > best_busy) { busy = r; best_busy = gain; }
            continue;
        }
        double d = drag && drag[r] > 1.0 ? drag[r] : 1.0;
        gain -= (total - tps[r]) * (1.0 - 1.0 / d);
        if (idle < 0 || gain > best_idle) { idle = r; best_idle = gain; }
    }
    if (busy < 0) return idle;
    if (idle >= 0 && best_idle > best_busy * wake_margin) return idle;
    return busy;
}
