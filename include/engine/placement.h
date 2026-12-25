#ifndef DAVROS_ENGINE_PLACEMENT_H
#define DAVROS_ENGINE_PLACEMENT_H

/*
 * engine/placement: the --placement auto planner's arithmetic (ROADMAP 5.4,
 * 2026-11-16), apart from any device so it can be tested on numbers.
 *
 * device_setup measures the devices and asks these functions what to do:
 *   - data mode is taken only when both devices running at the same time
 *     beat the better one alone (placement_pick_data: so a CPU that slows
 *     a GPU on the same die, or the fence-waiting thread, is counted);
 *   - a model that does not fit is split by layers: placement_pick_layers_at
 *     takes per-layer step times on each device, the most layers the GPU
 *     holds and the CPU's step for the whole model, and returns the GPU
 *     layer count whose step, as the split runs (its parts in turn, or
 *     the two-group pipeline), is the smallest, or 0 when the CPU alone
 *     is faster;
 *   - a model whose weights fit, with a full context for every request or
 *     a shorter one, runs whole on the faster device, or on both
 *     (placement_pick_fit): a split of a model both devices hold beats
 *     neither the better device alone nor data mode by the cost model.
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

/* How much slower a split's stages run than each alone (2026-12-06, floki's
 * Iris Xe, which shares the CPU's power and memory): beside each other, as
 * the pipeline's two groups run them (drag_*), and in turn, as a serial
 * split runs them (chain_*: SmolLM2-1.7B's CPU part x1.66 after each GPU
 * step). 1 or less: none, or not measured. A drag below 0: its measurement
 * failed, and the pipeline is not costed. */
typedef struct {
    double drag_cpu, drag_gpu, chain_cpu, chain_gpu;
} PlacementStageScale;

/* auto's layer split for a model that does not fit the GPU whole: n
 * layers, the GPU holds at most g_max of them with the KV of every
 * request, cpu_all, the whole model's step on the CPU at the rows the
 * split is picked for (0: the CPU alone is not a choice), and how its
 * stages slow each other (PlacementStageScale). The pick fills the rest. */
typedef struct {
    int n, g_max;
    double cpu_all;
    PlacementStageScale scale;
    PlacementCost cpu, gpu;   /* the lines at the rows picked for */
    int    split;             /* the best split's GPU layers (0: none) */
    double split_step;        /* its seconds a step at those rows, as it runs */
    double serial;            /* its parts one after the other */
    int    piped;             /* its step is the two-group pipeline's */
} PlacementLayers;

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
 * request), each split costed the way it runs (row 5-25, 2026-12-06): its
 * parts one after the other, cpu(rows) + gpu(rows), or, from 2 rows, the
 * two-group pipeline, 2 x max(cpu(rows / 2), gpu(rows / 2)), when that is
 * faster by PLACEMENT_PIPE_MARGIN (placement_pick_pipeline's rule), with
 * each stage scaled as pl->scale says (floki's Iris Xe at 8 requests: a
 * split predicted 30-60% faster than the CPU alone without it served 1-3%
 * slower, and one costed serially from lone stages 13-23% slower). The
 * lines at each row count come from the probes (placement_costs_at), so
 * the probes should hold rows and rows / 2. The best split over
 * [1, pl->g_max] (the larger count on a tie: less host traffic) goes in
 * pl->split, and is returned when it beats pl->cpu_all by more than
 * margin and every line it used has a slope above 0; else 0, the CPU
 * alone (with no pl->cpu_all, the best split). On a UHD 630 beside an
 * i7-8850H,
 * SmolLM2-1.7B Q8_0 at 1 request took 155.7 ms a step with 8 of 24
 * layers on the GPU against 112.8 on the CPU alone, while the pipeline's
 * cost the old rule ranked by said 79.1. pl->g_max is the VRAM bound for
 * that many requests. Fills pl's lines at rows and the split's fields. */
int placement_pick_layers_at(PlacementLayers *pl, const PlacementProbe *pr, int n, int rows,
                             double margin);

/* The margin a split must beat the CPU alone by (row 5-25): a split costs
 * host traffic every step, and its predicted step is a model of two
 * probed parts, so a small predicted gain is not taken. */
#define PLACEMENT_SPLIT_MARGIN 0.10

/* Whether auto's split pick pl (placement_pick_layers_at's, which chose
 * a split) still beats the CPU alone in the mode the server runs it: the
 * pipeline decision, measured after the pick on the real parts, serves
 * two groups from pipe_min requests (0: never). A pick costed as two
 * groups that runs one part after the other at `slots` requests (pipe_min
 * 0 or above slots) is weighed again at its serial step, by margin; any
 * other pick, or one with no CPU-alone step, stands. Returns 1 to serve
 * the split, 0 for the CPU alone (review w8-place-6 F2: on a UHD 630 at
 * 8 requests a pick of 215 ms a step as two groups against the CPU's 264
 * served serially, at 505, and 25% below the CPU alone). */
int placement_split_serves(const PlacementLayers *pl, int pipe_min, int slots, double margin);

/* 1 when serving on both devices at once (tokens per second both_tps, the
 * two together) beats the GPU alone (gpu_tps) by more than margin, else 0.
 * auto uses PLACEMENT_DATA_MARGIN: data mode costs a second copy of the
 * model in RAM and a CPU busy beside the GPU, and the probe's estimate
 * is a model, so a small predicted gain is not taken. */
#define PLACEMENT_DATA_MARGIN 0.10
int placement_pick_data(double gpu_tps, double both_tps, double margin);

/* auto, a model that runs whole on either device (2026-11-17): which
 * devices serve it. A GPU can be slower than the CPU beside it (arnold's
 * GTX 1050 Ti on NVK: SmolLM2-1.7B 240 ms a decode step at 1 row against
 * the CPU's 78), so the CPU alone is a choice too. */
enum { PLACEMENT_GPU = 0, PLACEMENT_CPU = 1, PLACEMENT_DATA = 2 };

/* The probe of both whole-model copies: decode step cost lines with seconds
 * per row in per_layer (placement_mix_tps), measured alone; drag_gpu is how
 * much slower the GPU's steps ran with the CPU busy beside it, drag_cpu the
 * reverse (>= 1). slots: --parallel. cpu_ok: the CPU alone may be chosen
 * (not with an explicit --gpu-layers). data_no_room: data mode is not a
 * choice, as the CPU's copy's KV for --parallel requests does not fit the
 * RAM left (2026-11-25: an integrated GPU's memory is that RAM too). */
typedef struct {
    int slots, cpu_ok;
    PlacementCost gpu, cpu;
    double drag_gpu, drag_cpu;
    int data_no_room;   /* the CPU's copy's KV does not fit the host's RAM: never data */
} PlacementFit;

/* Data's second test (placement_pick_prompts): each device's seconds a
 * prompt row, one sequence's rows in one step as a prompt chunk runs them
 * (0: not measured), and how much slower each device's prompt step ran
 * with the other's beside it (>= 1). */
typedef struct {
    double gpu, cpu;
    double drag_gpu, drag_cpu;
} PlacementPrompt;

/* PLACEMENT_DATA when both devices serving their own requests at once
 * (each slowed by its drag) beat the faster device alone by more than
 * margin (and slots > 1); else PLACEMENT_CPU when the CPU alone beats the
 * GPU alone by more than margin (and cpu_ok); else PLACEMENT_GPU. tps
 * gets the GPU alone, the CPU alone and data's tokens per second at
 * `slots` requests (may be NULL); *cpu_rows data's best count of requests
 * on the CPU (may be NULL). */
int placement_pick_fit(const PlacementFit *f, double margin, double tps[3], int *cpu_rows);

/* auto's choice from several probe rounds (ROADMAP 3.18, 2026-11-25). One
 * round is too noisy to decide on: two starts of one server measured gains
 * on either side of PLACEMENT_DATA_MARGIN and served different text. */
/* One comparison of the stable rule: a challenger against a mode. */
typedef struct {
    int    a, b;        /* challenger and mode (PLACEMENT_*); a < 0: not compared */
    double gain;        /* tps[a] / tps[b] - 1 on the best round's rates */
    double spread;      /* the median absolute deviation of the per-round gains */
    double need;        /* the gain a had to exceed: margin + PLACEMENT_NOISE_FLOOR */
    int    won;
} PlacementCmp;

typedef struct {
    int    pick;        /* PLACEMENT_GPU, PLACEMENT_CPU or PLACEMENT_DATA */
    PlacementCmp cpu;   /* the CPU alone against the GPU alone (a < 0 when !cpu_ok) */
    PlacementCmp data;  /* data against the better device alone (a < 0 when slots == 1) */
    PlacementCmp prompt;   /* data against that device on prompt rows (a < 0: not measured) */
    double tps[3];      /* each mode's tokens per second on the best round */
    int    cpu_rows;    /* data: requests on the CPU on the best round */
    int    rounds;      /* rounds the decision used */
} PlacementChoice;

/* The stable rule over n rounds of PlacementFit (1 <= n <= 64), each a
 * probe of the same devices. The rates come from placement_pick_fit's
 * cost model on the best round: each device's step times at 1 and at
 * --parallel rows at their least over the rounds, since another process
 * can only slow a step (on arnold a worker's burst cut the CPU's rate from
 * 478 to 7 tok/s in some rounds), and each drag as the least step beside
 * the other device over that least step alone. A challenger wins when
 * its gain there exceeds a fixed bar, margin + PLACEMENT_NOISE_FLOOR: a
 * bar that grew with the rounds' range (the first form) jumped from 13% to
 * 240% on a start with one disturbed round, and the choice flipped with
 * it. The per-round gains' median absolute deviation (spread) tells
 * placement_more_rounds whether another round may still move the gain
 * across the bar. The simplest choice is one device: the GPU, unless the
 * CPU beats it (and f->cpu_ok); data must beat that device (and slots > 1,
 * and !data_no_room). At PLACEMENT_PROBE_MAX rounds a challenger over the
 * bar by less than its tie band (placement_tie_band) is a tie and is not
 * taken (placement_tie): on the T4, SmolLM2-135M Q8_0 at --parallel 16 read
 * data 12.2-13.8% over the GPU against the 13% bar over ten starts, so a
 * fresh probe landed on either side. Fills *out; returns out->pick.
 * NB: the least step assumes noise only slows a step. A device that runs
 * faster in one round than it can hold (a GPU at a boost clock) is rated
 * at that round's speed: a GPU 15% fast in one of three rounds turns a
 * data gain of 16% into 12%, and data loses a clear win. The median step
 * would not, but it loses the case of another process on the GPU in most
 * rounds. And since the least step is the device's speed on a quiet host,
 * the rule chooses for the unloaded host: on a shared one the CPU serves
 * slower than it was rated. */
int placement_pick_stable(const PlacementFit *rounds, int n, double margin, PlacementChoice *out);

/* After placement_pick_stable chose data on decode steps: whether data
 * also beats the device it was compared with (c->data.b) on prompt rows,
 * by margin + PLACEMENT_NOISE_FLOOR. Data serves each request on one
 * device, prompt and decode, and the start cannot know the mix of prompt
 * and output lengths to come, so data must win at both ends: on decode
 * alone (the stable rule) and on prompts alone (here: the two devices'
 * prompt rates added, each slowed by its drag, over that device's rate).
 * Between the ends data's gain can dip a little below both (a model of
 * random devices passing both at 13% kept 11.9% or more at every mix).
 * Fills c->prompt (a missing time loses); when data loses it, c->pick
 * becomes that device. Returns c->pick. On wini's Arc 140V, SmolLM2-135M
 * Q8_0 read data +36% on decode, while the CPU's prompt rows took 0.69 ms
 * against the Arc's 0.05: served, data was 32% below the Arc alone at one
 * request and a tie at 16. */
int placement_pick_prompts(PlacementChoice *c, const PlacementPrompt *pr, double margin);

/* A data choice this start cannot build (the CPU's copy's KV does not fit
 * the RAM left, or the GPU part's fixed table does not hold the context
 * asked): the better device alone, the one data was compared with, and
 * c->data.won 0. The measured comparisons stay, so the cached entry keeps
 * its meaning for a start that can build data. Returns c->pick; a choice
 * that is not data is unchanged. */
int placement_drop_data(PlacementChoice *c);

/* The noise the stable rule's bar allows for above margin (2026-11-25): on
 * a quiet T4 host data's gain over the GPU for SmolLM2-1.7B Q4_K_M at 16
 * requests read 11.2-11.9% from start to start, so a 10% bar alone took
 * data on some starts and the GPU on others. */
#define PLACEMENT_NOISE_FLOOR 0.03

/* 1 when c's median gain is within PLACEMENT_MORE_MADS median absolute
 * deviations (plus PLACEMENT_MORE_SLACK) of its bar, so another round may
 * still move it across: the probe takes rounds while this holds for a
 * comparison that decides, up to PLACEMENT_PROBE_MAX. A gain far from its
 * bar stops after PLACEMENT_PROBE_ROUNDS. */
#define PLACEMENT_MORE_MADS  2.0
#define PLACEMENT_MORE_SLACK 0.01
int placement_more_rounds(const PlacementCmp *c);

/* How far over its bar c's gain must be, after the most rounds, not to be
 * a tie: the band placement_more_rounds uses, at most
 * PLACEMENT_NOISE_FLOOR (CPU bursts on arnold spread the rounds' gains by
 * tens of percent around a clear 43% win). */
double placement_tie_band(const PlacementCmp *c);

/* 1 when c's challenger gained more than its bar and was not taken: the
 * stable rule called it a tie after the most rounds. */
int placement_tie(const PlacementCmp *c);

/* The most probe rounds a cold start takes (placement_more_rounds). */
#define PLACEMENT_PROBE_MAX 7

/* How long the rounds after the first PLACEMENT_PROBE_ROUNDS may take, in
 * seconds (2026-12-02): a round is a fixed number of steps, so on a slow
 * device seven rounds took 70 to 106 s (SmolLM2-1.7B at 16 requests on a
 * UHD 630 under load). Past the budget the probe decides on the rounds it
 * has, and the decision is not cached (the next start probes again). */
#define PLACEMENT_PROBE_BUDGET_S 10.0

/* After n probe rounds with decision c (placement_pick_stable over them)
 * and extra_s seconds spent in the rounds past the first
 * PLACEMENT_PROBE_ROUNDS: PLACEMENT_PROBE_MORE (another round),
 * PLACEMENT_PROBE_DONE (c stands), or PLACEMENT_PROBE_CUT (another round
 * was wanted but the budget is spent: c stands as a tentative decision,
 * which the caller does not cache). */
enum { PLACEMENT_PROBE_MORE, PLACEMENT_PROBE_DONE, PLACEMENT_PROBE_CUT };
int placement_probe_next(int n, const PlacementChoice *c, double extra_s, double budget_s);

/* A device's memory for placement (2026-11-25): its heap's size and what
 * is free on it now (other processes' buffers, a desktop). free 0: not
 * known (the module cannot say), and the size stands in for it. */
typedef struct {
    double total, free;
} PlacementHeap;

/* The bytes parts may take on h: 85% of the free bytes, or of the total
 * when the free bytes are not known. A part sized by the total of a heap
 * that is half in use allocates past it, and a driver that oversubscribes
 * VRAM can stall or hang the device instead of failing the allocation. */
double placement_heap_room(PlacementHeap h);

/* The positions per request a part may hold: want when weights plus the
 * KV of slots requests (kv_per_pos bytes a position each) fit room, else
 * the largest multiple of least below it that fits, but not below
 * min(least, want); 0 when not even that fits, and the mode that needs
 * the part is refused. */
int placement_fit_positions(double room, double weights, double kv_per_pos, int slots, int want, int least);

/* The MoE split's hot-expert cache (2026-12-03): the device bytes it may
 * take beside weights (the part's bytes without a cache) and the KV of
 * slots requests of want positions each (kv_per_pos bytes a position), in
 * room. asked: --moe-cache-mib in bytes, or PLACEMENT_CACHE_AUTO (what is
 * left), or 0 (none). The KV of want positions always comes first, so
 * the cache never shortens the context; asked beyond what is left gets
 * what is left. Under PLACEMENT_CACHE_MIN, 0 (not worth its buffers). */
#define PLACEMENT_CACHE_AUTO ((double)-1)
#define PLACEMENT_CACHE_MIN (64.0 * 1024 * 1024)
double placement_cache_bytes(double room, double weights, double kv_per_pos, int slots, int want,
                             double asked);

/* One device of a layer split, for placement_fit_ctx (2026-11-29): the
 * bytes its part may take (room), what the part takes besides its KV
 * (fixed), and its KV bytes a position a request (kv_per_pos); max_pos > 0
 * bounds the positions of every request together instead (the CPU's KV
 * budget, whose room the host's RAM sizes). fixed < 0: the backend could
 * not size the part, which then fits nowhere. */
typedef struct {
    double    room, fixed, kv_per_pos;
    long long max_pos;
} PlacementDevFit;

/* The positions per request every device of a split holds for `slots`
 * requests: the largest multiple of step up to want (want itself when it
 * fits) such that fixed + slots x positions x kv_per_pos <= room on each
 * device and slots x positions <= max_pos where max_pos > 0. 0 when not
 * even min(step, want) fits. */
int placement_fit_ctx(const PlacementDevFit *d, int n, int slots, int want, int step);

/* The MoE split's auto fit (2026-11-30): the fewest leading MoE layers
 * whose experts stay on the host so that the rest of the model (`rest`:
 * the file less every layer's experts), the other layers' experts
 * (layer_bytes[l]; 0 for a layer without routed experts), the KV of
 * `slots` x ctx positions and `extra` bytes of scratch fit room. Returns
 * that count, or n when not even every layer's experts on the host fit.
 * The leading layers go first (llama.cpp's --n-cpu-moe rule). */
int placement_moe_cpu_layers(double room, double rest, const double *layer_bytes, int n,
                             double kv_bytes, double extra);

/* The MoE split's own bytes from its probe part (every layer's experts on
 * the host; row 5-224): fell, the drop in the device's free bytes over its
 * creation, less kv, its KV. count > 0 is the backend's count of the part
 * without its KV (part_fixed_bytes), which leaves out the copies a part
 * makes only from memory left over (CUDA's F16 copies for cuBLAS): the
 * probe gets far more of those than the real part, whose experts take the
 * room first, so then the result is at most count plus what fell past the
 * part's own bytes (held, part_memory: the runtime's), when the drop holds
 * every byte the part holds (fell >= held). */
double placement_moe_split_own(double fell, double held, double kv, double count);

/* The rows a MoE split's step takes when --parallel-batch is not given:
 * twice the row count from which its prompt steps stream their experts to
 * the GPU (stream_from; 0: they do not), so a prompt chunk is past the
 * crossover with room, within [PLACEMENT_SPLIT_ROWS_MIN,
 * PLACEMENT_SPLIT_ROWS_MAX], and at least slots. 1024-row steps cost
 * about 1 GB of device scratch for Qwen3-30B-A3B and stalled the decode
 * rows sharing them (floki, 2026-11-30: inter-token p99 at 16 requests 3.5
 * s against 1.4 s at 512). */
#define PLACEMENT_SPLIT_ROWS_MIN 256
#define PLACEMENT_SPLIT_ROWS_MAX 512
int placement_split_rows(int stream_from, int slots);

/* The row count placement_split_rows takes: the pass budget's basis, not
 * the count the part streams from. streams_from is the part's count (0: it
 * does not stream, which gives 0); user_set, when DAVROS_MOE_STREAM_ROWS set
 * it, gives it back; otherwise model_rows, the model's count by the shared
 * rule (dv_stream_rows_fixed). A backend may stream from fewer rows than
 * that (CUDA on a PCIe 5.0 x16 link, row 5-278) without changing the pass. */
int placement_split_basis(int streams_from, int user_set, int model_rows);

/* Probe rounds auto takes at a cold start (device_setup's plan_fit). */
#define PLACEMENT_PROBE_ROUNDS 3

/* The median of v[0..n-1] (1 <= n <= 64; the mean of the middle two for an
 * even n). v is not changed. */
double placement_median(const double *v, int n);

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
 * GPU parts' step seconds at each, measured alone and scaled by s (may be
 * NULL: none): a group's stages at rows[k - 1] by the drags, the serial
 * step at rows[k] by the chain factors. Returns the smallest rows[k]
 * (k >= 1) such that placement_pick_pipeline holds for it and every
 * larger probed count, or 0 when it holds for none or a drag failed (the
 * split runs serially). */
int placement_pipe_min(const int *rows, const double *c, const double *g, int n,
                       const PlacementStageScale *s, double margin);

/* Several devices (ROADMAP 5.6, 2026-11-25): the layers of a model over k
 * devices in a fixed order (part d holds the layers after part d - 1's).
 * cost[d] is device d's step time for a layer range at the load, cap[d]
 * the most layers its memory holds. layers[d] holds on entry the fewest
 * layers device d must take (0 or more; the device with the output layer
 * keeps one), and gets its count (0: the device is left out), summing to
 * n, chosen to make the largest stage,
 * max over d of cost[d](layers[d]), as small as it can be: the pipeline's
 * step. The greedy that adds each layer to the device whose stage stays
 * the shortest is optimal for that, because every stage cost grows with
 * its layers (a ranged argument: while the counts are short of an optimum
 * L*, some device has layers[d] < L*[d], and its next stage is at most the
 * optimum's). Ties go to the earlier device. Returns 0 with *step the
 * largest stage (may be NULL), or -1 when the caps hold fewer than n or a
 * minimum exceeds its cap or the minimums exceed n. */
int placement_split_n(int n, int k, const PlacementCost *cost, const int *cap, int *layers,
                      double *step);

/* placement_pick_pipeline for k stages: two groups of rows / 2 each, so at
 * most two stages run at once and a round of two steps takes the longer of
 * 2 x the largest half stage and the sum of the half stages. half[d] and
 * full[d]: stage d's seconds at rows / 2 and rows. 1 when the round beats
 * one serial step, sum(full), by more than margin. k = 2 is
 * placement_pick_pipeline. */
int placement_pick_pipeline_n(int k, const double *half, const double *full, double margin);

/* placement_pipe_min for k stages: t[i * k + d] is stage d's seconds at
 * rows[i] rows (rows doubling from 1). The smallest rows[i] (i >= 1) from
 * which placement_pick_pipeline_n holds for it and every larger count, or
 * 0 for none. */
int placement_pipe_min_n(const int *rows, const double *t, int n, int k, double margin);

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

/* One data-mode route at an admission (placement_pick_route_cached). */
typedef struct {
    int    n;           /* requests on it */
    double tps, next;   /* tokens per second now, and with one more (next < 0: no free slot) */
    double drag;        /* how much slower the other routes step while it is busy (>= 1) */
    int    match;       /* prompt tokens its best free slot holds already (prefix cache) */
} PlacementRoute;

/* Data mode's admission with the prefix cache (review F7, 2026-11-17):
 * placement_pick_route's choice p, unless another route c holds more of
 * the prompt (match) and taking it costs nothing the step model can see:
 * c wakes no idle route while another is busy (its drag), and its gain
 * (next - tps) is within wake_margin of p's, the step model's noise band.
 * Returns the route, or -1 when none has a free slot. At most 2 routes. */
int placement_pick_route_cached(int routes, const PlacementRoute *r, double wake_margin);

#endif /* DAVROS_ENGINE_PLACEMENT_H */
