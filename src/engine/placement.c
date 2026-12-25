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

/* A scale factor as applied: below 1 (none, or not measured) is 1. */
static double scale_of(double f) { return f > 1 ? f : 1; }

static double cost_at(PlacementCost c, int layers) {
    return layers <= 0 ? 0.0 : c.fixed + c.per_layer * (double)layers;
}

/* Rows per second at rows >= 1 rows. Not rows / cost_at(): MSVC sees
 * cost_at's 0.0 arm as a divisor and warns C4723 (row 4-25). */
static double rate_at(PlacementCost c, int rows) {
    return (double)rows / (c.fixed + c.per_layer * (double)rows);
}

/* A split's seconds for a step of rows rows as it runs, with g of pl's n
 * layers on the GPU: its parts one after the other at rows (pl's lines),
 * or the two-group pipeline's round, 2 x max of the parts at half the
 * rows (ch, gh), each slowed by its drag, when that pays by
 * placement_pick_pipeline's rule. *serial gets the first, *piped whether
 * the pipeline's is taken. */
static double split_step(const PlacementLayers *pl, PlacementCost ch, PlacementCost gh, int rows,
                         int g, double *serial, int *piped) {
    const PlacementStageScale *s = &pl->scale;
    double c = cost_at(pl->cpu, pl->n - g) * scale_of(s->chain_cpu);
    double gt = cost_at(pl->gpu, g) * scale_of(s->chain_gpu);
    double c_half = cost_at(ch, pl->n - g) * scale_of(s->drag_cpu);
    double g_half = cost_at(gh, g) * scale_of(s->drag_gpu);
    *serial = c + gt;
    *piped = rows >= 2 && s->drag_cpu >= 0 && s->drag_gpu >= 0 &&
             placement_pick_pipeline(c_half, g_half, c, gt, PLACEMENT_PIPE_MARGIN);
    return *piped ? 2.0 * (c_half > g_half ? c_half : g_half) : *serial;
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
                             double margin) {
    /* The lines at the step's rows, and at the pipeline groups' (the
     * larger group of an odd count). */
    PlacementCost ch = { 0, 0 }, gh = { 0, 0 };
    placement_costs_at(pr, n, rows, &pl->cpu, &pl->gpu);
    if (rows >= 2) placement_costs_at(pr, n, (rows + 1) / 2, &ch, &gh);
    pl->split = 0;
    pl->split_step = pl->serial = 0;
    pl->piped = 0;
    /* The fastest split as it runs; from the most GPU layers down, so a
     * tie keeps the larger count. */
    for (int g = pl->g_max; g >= 1; g--) {
        double serial = 0;
        int piped = 0;
        double t = split_step(pl, ch, gh, rows, g, &serial, &piped);
        if (pl->split == 0 || t < pl->split_step) {
            pl->split = g;
            pl->split_step = t;
            pl->serial = serial;
            pl->piped = piped;
        }
    }
    /* The CPU alone unless the split beats it by more than margin. */
    if (pl->cpu_all > 0 && pl->split_step * (1.0 + margin) >= pl->cpu_all) return 0;
    /* A line whose slope noise clamped at 0 prices any layer count the
     * same (arnold's UHD at 8 rows: a CPU part of any size at 62 ms):
     * no measured win, so the measured CPU alone. */
    int flat = pl->cpu.per_layer <= 0 || pl->gpu.per_layer <= 0 ||
               (rows >= 2 && (ch.per_layer <= 0 || gh.per_layer <= 0));
    if (pl->cpu_all > 0 && flat) return 0;
    return pl->split;
}

int placement_split_serves(const PlacementLayers *pl, int pipe_min, int slots, double margin) {
    /* Only a two-group pick that the pipeline decision does not serve at
     * full load is costed again, as the parts run: one after the other. */
    if (!pl->piped || pl->cpu_all <= 0 || (pipe_min > 0 && pipe_min <= slots)) return 1;
    return pl->serial * (1.0 + margin) < pl->cpu_all;
}

int placement_pick_data(double gpu_tps, double both_tps, double margin) {
    return gpu_tps > 0 && both_tps > gpu_tps * (1.0 + margin);
}

int placement_pick_fit(const PlacementFit *f, double margin, double tps[3], int *cpu_rows) {
    double t[3] = { 0, 0, 0 };
    int m = 0, n = f->slots > 0 ? f->slots : 1;
    t[PLACEMENT_GPU] = rate_at(f->gpu, n);
    t[PLACEMENT_CPU] = rate_at(f->cpu, n);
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

/* The line through each device's fastest step over the rounds at 1 row
 * and at k rows (dev 0 the GPU, 1 the CPU). */
static PlacementCost line_min(const PlacementFit *r, int n, int dev, int k) {
    double t1 = -1, tk = -1;
    for (int i = 0; i < n; i++) {
        PlacementCost c = dev ? r[i].cpu : r[i].gpu;
        double a = cost_at(c, 1), b = cost_at(c, k);
        if (t1 < 0 || a < t1) t1 = a;
        if (tk < 0 || b < tk) tk = b;
    }
    return placement_cost_fit(1, t1, k, tk);
}

/* Challenger a against mode b: the gain on the best round's rates (tps)
 * and the median absolute deviation of the per-round gains t[mode][round]
 * about their median. */
/* Pointer parameters, not array ones: gcc 11 checks these array bounds
 * against the wrong argument (-Wstringop-overflow, t's 1536 bytes against
 * tps's 24) at the calls in placement_pick_stable(). */
static PlacementCmp compare(const double *tps, double (*t)[64], int n, int a, int b,
                           double margin) {
    double g[64], dev[64];
    for (int r = 0; r < n; r++) g[r] = t[b][r] > 0 ? t[a][r] / t[b][r] - 1.0 : 0.0;
    double med = placement_median(g, n);
    for (int r = 0; r < n; r++) dev[r] = fabs(g[r] - med);
    double gain = tps[b] > 0 ? tps[a] / tps[b] - 1.0 : 0.0;
    PlacementCmp c = { a, b, gain, placement_median(dev, n), margin + PLACEMENT_NOISE_FLOOR, 0 };
    c.won = c.gain > c.need;
    return c;
}

double placement_heap_room(PlacementHeap h) {
    double base = h.free > 0 ? h.free : h.total;
    return base > 0 ? base * 0.85 : 0;
}

int placement_fit_positions(double room, double weights, double kv_per_pos, int slots, int want, int least) {
    int floor = want < least ? want : least, pos = want;
    /* Down by multiples of least (placement_fit_ctx's walk), not halves:
     * a part a little over its room loses a step, not half its context. */
    while (pos > floor && weights + (double)slots * pos * kv_per_pos > room)
        pos = (pos - 1) / least * least;
    if (pos < floor) pos = floor;
    return weights + (double)slots * pos * kv_per_pos <= room ? pos : 0;
}

/* Whether pos positions for each of slots requests fit device d. */
static int dev_fits(const PlacementDevFit *d, int slots, int pos) {
    if (d->fixed < 0) return 0;
    if (d->max_pos > 0 && (long long)slots * pos > d->max_pos) return 0;
    return d->fixed + (double)slots * pos * d->kv_per_pos <= d->room;
}

int placement_fit_ctx(const PlacementDevFit *d, int n, int slots, int want, int step) {
    if (n < 1 || slots < 1 || want < 1 || step < 1) return 0;
    int pos = want;
    for (;;) {
        int fits = 1;
        for (int i = 0; i < n && fits; i++) fits = dev_fits(&d[i], slots, pos);
        if (fits) return pos;
        if (pos <= step) return 0;
        /* The next multiple of step below pos. */
        pos = (pos - 1) / step * step;
    }
}

int placement_moe_cpu_layers(double room, double rest, const double *layer_bytes, int n,
                             double kv_bytes, double extra) {
    double need = rest + kv_bytes + extra;
    for (int l = 0; l < n; l++) need += layer_bytes[l];
    int cpu = 0;
    for (int l = 0; l < n && need > room; l++) {
        need -= layer_bytes[l];
        cpu = l + 1;
    }
    return need > room ? n : cpu;
}

double placement_moe_split_own(double fell, double held, double kv, double count) {
    const double own = fell - kv;
    /* Every byte the part holds is in the drop (CUDA; a discrete Vulkan
     * part holds its logits readback in host RAM, outside it). */
    if (count <= 0 || fell < held) return own;
    const double counted = count + (fell - held);
    return counted < own ? counted : own;
}

int placement_split_rows(int stream_from, int slots) {
    int r = stream_from > 0 ? 2 * stream_from : PLACEMENT_SPLIT_ROWS_MIN;
    if (r < PLACEMENT_SPLIT_ROWS_MIN) r = PLACEMENT_SPLIT_ROWS_MIN;
    if (r > PLACEMENT_SPLIT_ROWS_MAX) r = PLACEMENT_SPLIT_ROWS_MAX;
    return r < slots ? slots : r;
}

int placement_split_basis(int streams_from, int user_set, int model_rows) {
    if (streams_from <= 0) return 0;
    return user_set ? streams_from : model_rows;
}

int placement_more_rounds(const PlacementCmp *c) {
    return c->a >= 0 && fabs(c->gain - c->need) < PLACEMENT_MORE_MADS * c->spread + PLACEMENT_MORE_SLACK;
}

double placement_tie_band(const PlacementCmp *c) {
    /* Rounds that disagree by more than the floor were hit by bursts,
     * which the best round's gain leaves out: not a tie. */
    return fmin(PLACEMENT_MORE_MADS * c->spread + PLACEMENT_MORE_SLACK, PLACEMENT_NOISE_FLOOR);
}

int placement_tie(const PlacementCmp *c) {
    return c->a >= 0 && !c->won && c->gain > c->need;
}

/* After the most rounds, a challenger over the bar by less than its tie
 * band is a tie, and a tie goes to the simpler mode: another probe would
 * land on either side of the bar. */
static void settle_tie(PlacementCmp *c, int n) {
    if (n >= PLACEMENT_PROBE_MAX && c->won && c->gain - c->need < placement_tie_band(c)) c->won = 0;
}

int placement_probe_next(int n, const PlacementChoice *c, double extra_s, double budget_s) {
    if (n < PLACEMENT_PROBE_ROUNDS) return PLACEMENT_PROBE_MORE;
    if (n >= PLACEMENT_PROBE_MAX ||
        (!placement_more_rounds(&c->cpu) && !placement_more_rounds(&c->data)))
        return PLACEMENT_PROBE_DONE;
    return extra_s >= budget_s ? PLACEMENT_PROBE_CUT : PLACEMENT_PROBE_MORE;
}

int placement_pick_stable(const PlacementFit *rounds, int n, double margin, PlacementChoice *out) {
    double t[3][64];
    if (n > 64) n = 64;
    if (n < 1) n = 1;
    /* Step 1: each round's rates by placement_pick_fit's cost model, for
     * the spread. */
    for (int r = 0; r < n; r++) {
        double tps[3];
        (void)placement_pick_fit(&rounds[r], margin, tps, NULL);
        for (int m = 0; m < 3; m++) t[m][r] = tps[m];
    }
    /* Step 2: the best round: every step time at its least over the
     * rounds. Another process can only slow a step, so the least is the
     * devices' own speed; a burst that hit some rounds drops out. */
    const PlacementFit *f = &rounds[0];
    int k = f->slots > 1 ? f->slots : 2;
    PlacementFit best = *f;
    best.gpu = line_min(rounds, n, 0, k);
    best.cpu = line_min(rounds, n, 1, k);
    /* Each drag is the least step beside the other device over the least
     * step alone, both at k rows. The least drag of any round would pair
     * one round's drag with another round's step alone: a burst in a
     * round's alone phase reads as no drag, and every extra round would
     * raise data's gain (w5-place review F1). */
    double bg = -1, bc = -1;
    for (int r = 0; r < n; r++) {
        double g = rounds[r].drag_gpu * cost_at(rounds[r].gpu, k);
        double c = rounds[r].drag_cpu * cost_at(rounds[r].cpu, k);
        if (bg < 0 || g < bg) bg = g;
        if (bc < 0 || c < bc) bc = c;
    }
    double ga = cost_at(best.gpu, k), ca = cost_at(best.cpu, k);
    best.drag_gpu = ga > 0 && bg > ga ? bg / ga : 1.0;
    best.drag_cpu = ca > 0 && bc > ca ? bc / ca : 1.0;
    PlacementChoice c;
    memset(&c, 0, sizeof(c));
    c.rounds = n;
    (void)placement_pick_fit(&best, margin, c.tps, &c.cpu_rows);
    /* Step 3: the simplest choice (the GPU, or the CPU when it beats it),
     * then data against that one. */
    const PlacementCmp none = { -1, -1, 0, 0, 0, 0 };
    c.cpu = f->cpu_ok ? compare(c.tps, t, n, PLACEMENT_CPU, PLACEMENT_GPU, margin) : none;
    settle_tie(&c.cpu, n);
    int alone = c.cpu.won ? PLACEMENT_CPU : PLACEMENT_GPU;
    c.data = f->slots > 1 && !f->data_no_room ? compare(c.tps, t, n, PLACEMENT_DATA, alone, margin) : none;
    settle_tie(&c.data, n);
    c.pick = c.data.won ? PLACEMENT_DATA : alone;
    c.prompt = none;
    *out = c;
    return c.pick;
}

int placement_pick_prompts(PlacementChoice *c, const PlacementPrompt *pr, double margin) {
    if (c->pick != PLACEMENT_DATA) return c->pick;
    int alone = c->data.b;
    double gain = -1;
    if (pr->gpu > 0 && pr->cpu > 0) {
        double g = 1.0 / pr->gpu, k = 1.0 / pr->cpu;
        double both = g / scale_of(pr->drag_gpu) + k / scale_of(pr->drag_cpu);
        gain = both / (alone == PLACEMENT_CPU ? k : g) - 1.0;
    }
    PlacementCmp p = { PLACEMENT_DATA, alone, gain, 0, margin + PLACEMENT_NOISE_FLOOR, 0 };
    p.won = p.gain > p.need;
    c->prompt = p;
    if (!p.won) c->pick = alone;
    return c->pick;
}

int placement_drop_data(PlacementChoice *c) {
    if (c->pick != PLACEMENT_DATA) return c->pick;
    c->pick = c->cpu.won ? PLACEMENT_CPU : PLACEMENT_GPU;
    c->data.won = 0;
    return c->pick;
}

double placement_mix_tps(int slots, PlacementCost gpu, PlacementCost cpu, int *cpu_rows) {
    double best = 0;
    int best_m = 0;
    for (int m = 1; m <= slots; m++) {
        double tps = rate_at(cpu, m);
        if (slots - m > 0) tps += rate_at(gpu, slots - m);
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

int placement_pipe_min(const int *rows, const double *c, const double *g, int n,
                       const PlacementStageScale *s, double margin) {
    static const PlacementStageScale none = { 1, 1, 1, 1 };
    if (!s) s = &none;
    if (s->drag_cpu < 0 || s->drag_gpu < 0) return 0;
    double dc = scale_of(s->drag_cpu), dg = scale_of(s->drag_gpu);
    double sc = scale_of(s->chain_cpu), sg = scale_of(s->chain_gpu);
    int min = 0;
    for (int k = n - 1; k >= 1; k--) {
        if (!placement_pick_pipeline(c[k - 1] * dc, g[k - 1] * dg, c[k] * sc, g[k] * sg, margin))
            break;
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

int placement_split_n(int n, int k, const PlacementCost *cost, const int *cap, int *layers,
                      double *step) {
    long total = 0, given = 0;
    int bad = k < 1;
    for (int d = 0; d < k; d++) {
        if (layers[d] < 0) layers[d] = 0;
        bad |= layers[d] > cap[d];
        given += layers[d];
        total += cap[d] > 0 ? cap[d] : 0;
    }
    if (step) *step = 0;
    if (bad || total < n || given > n) return -1;
    /* One layer at a time to the device whose stage stays the shortest. */
    for (long l = given; l < n; l++) {
        int best = -1;
        double best_t = 0;
        for (int d = 0; d < k; d++) {
            if (layers[d] >= cap[d]) continue;
            double t = cost_at(cost[d], layers[d] + 1);
            if (best < 0 || t < best_t) {
                best = d;
                best_t = t;
            }
        }
        layers[best]++;
    }
    double worst = 0;
    for (int d = 0; d < k; d++) {
        double t = cost_at(cost[d], layers[d]);
        if (t > worst) worst = t;
    }
    if (step) *step = worst;
    return 0;
}

int placement_pick_pipeline_n(int k, const double *half, const double *full, double margin) {
    double big = 0, sum_half = 0, serial = 0;
    for (int d = 0; d < k; d++) {
        if (half[d] <= 0) return 0;
        if (half[d] > big) big = half[d];
        sum_half += half[d];
        serial += full[d];
    }
    double round = 2.0 * big > sum_half ? 2.0 * big : sum_half;
    return k > 1 && round * (1.0 + margin) < serial;
}

int placement_pipe_min_n(const int *rows, const double *t, int n, int k, double margin) {
    int min = 0;
    for (int i = n - 1; i >= 1; i--) {
        if (!placement_pick_pipeline_n(k, t + (size_t)(i - 1) * (size_t)k, t + (size_t)i * (size_t)k, margin))
            break;
        min = rows[i];
    }
    return min;
}

double placement_cache_bytes(double room, double weights, double kv_per_pos, int slots, int want,
                             double asked) {
    if (asked == 0 || room <= 0 || slots < 1 || want < 1) return 0;
    double left = room - weights - (double)slots * want * kv_per_pos;
    double b = asked < 0 || asked > left ? left : asked;
    return b >= PLACEMENT_CACHE_MIN ? b : 0;
}
