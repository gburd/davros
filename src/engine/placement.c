/*
 * engine/placement.c: see engine/placement.h.
 */
#include "engine/placement.h"

#include <math.h>
#include <stddef.h>
#include <string.h>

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
                             double *serial) {
    placement_costs_at(pr, n, rows, &pl->cpu, &pl->gpu);
    int g = placement_pick_split(pl->n, 1, pl->g_max, pl->cpu, pl->gpu, NULL);
    if (serial) *serial = cost_at(pl->cpu, pl->n - g) + cost_at(pl->gpu, g);
    return g;
}

int placement_pick_data(double gpu_tps, double both_tps, double margin) {
    return gpu_tps > 0 && both_tps > gpu_tps * (1.0 + margin);
}

int placement_pick_fit(const PlacementFit *f, double margin, double tps[3], int *cpu_rows) {
    double t[3] = { 0, 0, 0 };
    int m = 0, n = f->slots > 0 ? f->slots : 1;
    t[PLACEMENT_GPU] = (double)n / cost_at(f->gpu, n);
    t[PLACEMENT_CPU] = (double)n / cost_at(f->cpu, n);
    if (n > 1) {
        PlacementCost g = { f->gpu.per_layer * f->drag_gpu, f->gpu.fixed * f->drag_gpu };
        PlacementCost c = { f->cpu.per_layer * f->drag_cpu, f->cpu.fixed * f->drag_cpu };
        t[PLACEMENT_DATA] = placement_mix_tps(n, g, c, &m);
    }
    if (tps) for (int i = 0; i < 3; i++) tps[i] = t[i];
    if (cpu_rows) *cpu_rows = m;
    int alone = f->cpu_ok && placement_pick_data(t[PLACEMENT_GPU], t[PLACEMENT_CPU], margin)
              ? PLACEMENT_CPU : PLACEMENT_GPU;
    if (f->data_no_room) return alone;
    /* Data's mix has at least one request on the CPU and may have none on
     * the GPU: it must beat the better device alone, not only the GPU. */
    return placement_pick_data(t[alone], t[PLACEMENT_DATA], margin) ? PLACEMENT_DATA : alone;
}

double placement_median(const double *v, int n) {
    double s[64];
    if (n > 64) n = 64;
    /* Insertion sort of a copy: n is a handful of probe rounds. */
    for (int i = 0; i < n; i++) {
        int j = i;
        while (j > 0 && s[j - 1] > v[i]) {
            s[j] = s[j - 1];
            j--;
        }
        s[j] = v[i];
    }
    return n % 2 ? s[n / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2]);
}

/* Challenger a against mode b over the rounds' rates t[mode][round]: the
 * median and spread of the per-round gains. */
static PlacementCmp compare(double t[3][64], int n, int a, int b, double margin) {
    double g[64], lo = 0, hi = 0;
    for (int r = 0; r < n; r++) {
        g[r] = t[b][r] > 0 ? t[a][r] / t[b][r] - 1.0 : 0.0;
        if (r == 0 || g[r] < lo) lo = g[r];
        if (r == 0 || g[r] > hi) hi = g[r];
    }
    PlacementCmp c = { a, b, placement_median(g, n), 0.5 * (hi - lo), 0, 0 };
    c.need = margin + (c.spread > PLACEMENT_NOISE_FLOOR ? c.spread : PLACEMENT_NOISE_FLOOR);
    c.won = c.gain > c.need;
    return c;
}

int placement_pick_stable(const PlacementFit *rounds, int n, double margin, PlacementChoice *out) {
    double t[3][64];
    int rows[64];
    if (n > 64) n = 64;
    if (n < 1) n = 1;
    /* Step 1: each round's rates by placement_pick_fit's cost model. */
    for (int r = 0; r < n; r++) {
        double tps[3];
        (void)placement_pick_fit(&rounds[r], margin, tps, &rows[r]);
        for (int m = 0; m < 3; m++) t[m][r] = tps[m];
    }
    PlacementChoice c;
    memset(&c, 0, sizeof(c));
    c.rounds = n;
    for (int m = 0; m < 3; m++) c.tps[m] = placement_median(t[m], n);
    /* data's CPU share: the round whose data rate is nearest its median. */
    int mid = 0;
    for (int r = 1; r < n; r++)
        if (fabs(t[PLACEMENT_DATA][r] - c.tps[PLACEMENT_DATA]) <
            fabs(t[PLACEMENT_DATA][mid] - c.tps[PLACEMENT_DATA])) mid = r;
    c.cpu_rows = rows[mid];
    /* Step 2: the simplest choice (the GPU, or the CPU when it beats it),
     * then data against that one. */
    const PlacementCmp none = { -1, -1, 0, 0, 0, 0 };
    const PlacementFit *f = &rounds[0];
    c.cpu = f->cpu_ok ? compare(t, n, PLACEMENT_CPU, PLACEMENT_GPU, margin) : none;
    int alone = c.cpu.won ? PLACEMENT_CPU : PLACEMENT_GPU;
    c.data = f->slots > 1 && !f->data_no_room ? compare(t, n, PLACEMENT_DATA, alone, margin) : none;
    c.pick = c.data.won ? PLACEMENT_DATA : alone;
    *out = c;
    return c.pick;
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

int placement_pick_route_cached(int routes, const PlacementRoute *r, double wake_margin) {
    int n[2], any_busy = 0;
    double tps[2], next[2], drag[2];
    if (routes < 1 || routes > 2) return -1;
    for (int i = 0; i < routes; i++) {
        n[i] = r[i].n; tps[i] = r[i].tps; next[i] = r[i].next; drag[i] = r[i].drag;
        any_busy |= r[i].n > 0;
    }
    int p = placement_pick_route(routes, n, tps, next, drag, wake_margin), c = p;
    if (p < 0) return p;
    for (int i = 0; i < routes; i++)
        if (r[i].next >= 0 && r[i].match > r[c].match) c = i;
    if (c == p || (r[c].n == 0 && any_busy)) return p;
    return (r[c].next - r[c].tps) * wake_margin >= r[p].next - r[p].tps ? c : p;
}
