/*
 * quant/fit.c: see quant/fit.h.  The items, their prices, the per-device
 * plan, the cache key and the output file.  Sensitivities come from
 * quant/fit_proxy.c or quant/fit_sens.c.
 */
#include "quant/fit.h"
#include "core/gguf_reader.h"
#include "core/text_file.h"
#include "kv_cache/kv_disk.h"
#include "memory/mapped_file.h"
#include "quant/gguf_write.h"
#include "quant/kquant.h"
#include "quant/quant_mix.h"
#include "quant/requant.h"
#include "quant/trellis.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <xtc.h>
#include <xtc_fs.h>

#include "core/compat.h" /* strtok_r, strcasecmp on MSVC */

/* ── Options and prices ──────────────────────────────────────────────── */

/* A code family: its types for rows that are whole 256-blocks, and for
 * rows that are only whole 32-blocks (llama.cpp's own fallbacks for the
 * K-quants: Q2_K/Q3_K to Q4_0, Q4_K to Q5_0, Q5_K to Q5_1, Q6_K to Q8_0).
 * Cheapest first in bits, but K-quants and trellis types interleave after
 * the trellis types are added (item_options sorts by price). */
typedef struct {
    const char *name;
    int trellis; /* also TR2..TR4 for CPU tensors they fit */
    int n256, t256[FIT_MAX_OPTIONS];
    int n32, t32[FIT_MAX_OPTIONS];
} FitCodes;

#define KQ_256                                                                          \
    7, {                                                                                \
        GGUF_TYPE_Q2_K, GGUF_TYPE_Q3_K, GGUF_TYPE_Q4_K, GGUF_TYPE_Q5_K, GGUF_TYPE_Q6_K, \
            GGUF_TYPE_Q8_0, GGUF_TYPE_F16                                               \
    }
#define KQ_32                                                                           \
    6, {                                                                                \
        GGUF_TYPE_Q4_0, GGUF_TYPE_Q4_1, GGUF_TYPE_Q5_0, GGUF_TYPE_Q5_1, GGUF_TYPE_Q8_0, \
            GGUF_TYPE_F16                                                               \
    }

/* Trellis (LookAtMyQuant's codes, quant/trellis.h) decodes on the CPU only
 * and 3-4x slower than the K-quants, so it is offered only when asked for
 * (trellis, all) and only for tensors placed on the CPU.  "trellis" is
 * "all": the tensors trellis cannot hold (the embedding, the head, rows
 * the RHT does not cover) still need the K-quants. */
static const FitCodes k_codes[] = {
    { "kquant", 0, KQ_256, KQ_32 },
    { "trellis", 1, KQ_256, KQ_32 },
    { "all", 1, KQ_256, KQ_32 },
};

static const FitCodes *codes_find(const char *s) {
    for (size_t i = 0; i < sizeof(k_codes) / sizeof(k_codes[0]); i++)
        if (s && strcmp(s, k_codes[i].name) == 0) return &k_codes[i];
    return NULL;
}

int fit_codes_types(const char *codes, int *types) {
    const FitCodes *c = codes_find(codes);
    if (!c) return -1;
    memcpy(types, c->t256, sizeof(int) * (size_t)c->n256);
    return c->n256;
}

const char *fit_codes_list(void) { return "kquant, trellis, all"; }

int fit_target_parse(const char *s) {
    if (!s) return -1;
    if (strcmp(s, "ram") == 0) return FIT_TARGET_RAM;
    if (strcmp(s, "vram") == 0) return FIT_TARGET_VRAM;
    if (strcmp(s, "disk") == 0) return FIT_TARGET_DISK;
    return -1;
}

const char *fit_target_name(int t) {
    return t == FIT_TARGET_VRAM ? "vram" : t == FIT_TARGET_DISK ? "disk" : "ram";
}

int fit_parse_size(const char *s, int64_t *out) {
    char *end = NULL;
    if (!s || !isdigit((unsigned char)s[0])) return -1;
    /* Digits and one decimal point only: strtod would also take hex
     * ("0x10") and exponents ("1e3"). */
    size_t n = 0;
    int dots = 0;
    while (isdigit((unsigned char)s[n]) || (s[n] == '.' && !dots++)) n++;
    double v = strtod(s, &end);
    if (end != s + n) return -1;
    /* Units in any case: 6gb, 6G and 6GB are the same. */
    static const struct {
        const char *u;
        double m;
    } units[] = {
        { "GB", 1e9 },        { "MB", 1e6 }, { "GiB", 1073741824.0 },
        { "MiB", 1048576.0 }, { "G", 1e9 },  { "M", 1e6 },
        { "B", 1 },           { "", 1 },
    };
    for (size_t i = 0; i < sizeof(units) / sizeof(units[0]); i++)
        if (strcasecmp(end, units[i].u) == 0 && v > 0 && v * units[i].m < 9.0e18) {
            *out = (int64_t)(v * units[i].m);
            return 0;
        }
    return -1;
}

static uint64_t n_elems(const SrcTensor *t) {
    return t->dims[0] * t->dims[1] * t->dims[2] * t->dims[3];
}

static uint64_t file_bytes(const SrcTensor *t, int type) {
    const int k = qmix_trellis_k(type);
    if (k) return t->n_dims == 2 ? tr_tensor_bytes_encoded(k, (int)t->dims[0], (int)t->dims[1]) : 0;
    size_t row = kq_row_size(type, (int64_t)t->dims[0]);
    return row ? (uint64_t)row * (n_elems(t) / t->dims[0]) : 0;
}

/* The GPU modules run Q4_K, Q6_K, Q8_0 and F16 as they are and convert
 * the other block types to Q8_0 at upload (vk_model.c and cu_model.c
 * map_type), but CUDA keeps Q4_0 and Q5_0 in their own bits (row 5-77).
 * shortcut: a Vulkan device whose VK_DEV_TUNE entry kept Q5_K in its own
 * format (row 5-07; none does yet) would hold a Q5_K tensor in 176 bytes
 * per 256 weights, not Q8_0's 272, so this would over-count those tensors
 * about 1.5x there (a plan still fits); take the device when fit gains one. */
static int gpu_resident_type(int type, int gpu_kind) {
    switch (type) {
    case GGUF_TYPE_Q4_K:
    case GGUF_TYPE_Q6_K:
    case GGUF_TYPE_Q8_0:
    case GGUF_TYPE_F16:
        return type;
    case GGUF_TYPE_Q4_0:
    case GGUF_TYPE_Q5_0:
        return gpu_kind == FIT_GPU_CUDA ? type : GGUF_TYPE_Q8_0;
    default:
        return GGUF_TYPE_Q8_0;
    }
}

int fit_gpu_kind(const char *device) {
    if (!device) return FIT_GPU_VULKAN;
    size_t n = strcspn(device, ":");
    return (n == 4 && strncmp(device, "cuda", 4) == 0) || (n == 3 && strncmp(device, "hip", 3) == 0)
               ? FIT_GPU_CUDA
               : FIT_GPU_VULKAN;
}

/* A head the loader keeps in its own format (classifier_keep_raw), else
 * it widens it to BF16 (CPU) or F16 (GPU). */
static int head_raw(const SrcTensor *t, int type) {
    if (type == GGUF_TYPE_Q8_0) return t->dims[0] % 32 == 0;
    return (type == GGUF_TYPE_Q6_K || type == GGUF_TYPE_Q4_K) && t->dims[0] % 256 == 0;
}

uint64_t fit_price(const SrcTensor *t, int type, int target, int tied, int gpu_kind) {
    uint64_t fb = file_bytes(t, type), n = n_elems(t);
    if (fb == 0 || target == FIT_TARGET_DISK) return fb;
    int embd = strcmp(t->name, "token_embd.weight") == 0;
    int head = strcmp(t->name, "output.weight") == 0 || (embd && tied);
    /* The head: kept in its own format when a kernel exists
     * (classifier_keep_raw), else widened to BF16 on the CPU and F16 on
     * the GPU. */
    uint64_t head_bytes = head_raw(t, type) ? fb : 2 * n;
    if (target == FIT_TARGET_VRAM) {
        /* The token table stays on the host: on the GPU an embedding
         * costs only the head it is, when tied (else its file bytes, an
         * upper bound for a table the plan must still hold somewhere). */
        if (embd) return tied ? head_bytes : fb;
        if (head) return head_bytes;
        return file_bytes(t, gpu_resident_type(type, gpu_kind));
    }
    if (embd) {
        /* gguf_loader.c: an F16 table becomes a BF16 copy; a quantized one
         * an F32 copy for lookups plus the head (the mapped table itself
         * when tied and a kernel reads it, else a BF16 copy).
         * shortcut: Gemma's and GPT-OSS's raw Q8_0 tables (gemma_raw) are
         * priced as the others; upgrade when the fit mode serves them. */
        if (type == GGUF_TYPE_F16) return 2 * n;
        return 4 * n + (tied && head_raw(t, type) ? fb : 2 * n);
    }
    if (head) return head_bytes;
    return fb;
}

/* ── Items ───────────────────────────────────────────────────────────── */

/* The types the loader reads a token embedding in (gguf_loader.c). */
static int embd_type_ok(int type) {
    return type == GGUF_TYPE_Q2_K || type == GGUF_TYPE_Q3_K ||
           type == GGUF_TYPE_Q4_K || type == GGUF_TYPE_Q5_K || type == GGUF_TYPE_Q6_K ||
           type == GGUF_TYPE_Q8_0 || type == GGUF_TYPE_Q4_0 || type == GGUF_TYPE_Q5_0 ||
           type == GGUF_TYPE_Q5_1 || type == GGUF_TYPE_F16;
}

/* Bits a weight, for the floors (a trellis code's nominal k). */
static double type_bpw(int type) {
    if (qmix_trellis_k(type)) return qmix_trellis_k(type);
    int blk = kq_type_block(type);
    return blk ? 8.0 * (double)kq_row_size(type, blk) / blk : 0;
}

/* The types vk_model.c's routed-expert shaders read (expert_type): an
 * expert tensor on the GPU gets only these. */
static int gpu_expert_type_ok(int type) {
    return type == GGUF_TYPE_F16 || type == GGUF_TYPE_Q8_0 || type == GGUF_TYPE_Q4_K ||
           type == GGUF_TYPE_Q6_K;
}

/* The options of tensor t: the family's types that fit its rows, above the
 * floor.  The output head and a tied embedding (which is the head) keep at
 * least Q6_K's bits, as llama.cpp's mixes do (output Q6_K at every size);
 * an untied embedding takes any type the loader reads (embd_type_ok), as
 * llama.cpp's Q3_K_M and Q2_K give it Q3_K and Q2_K.  A MoE layer's shared
 * expert (ffn_*_shexp), which every token runs, keeps Q6_K's bits too. */
static int item_options(FitItem *it, const SrcTensor *t, const FitCodes *c, int target, int tied) {
    int embd = strcmp(t->name, "token_embd.weight") == 0;
    int head = strcmp(t->name, "output.weight") == 0 || (embd && tied);
    int shexp = strstr(t->name, "_shexp.") != NULL;
    double floor = head || shexp ? type_bpw(GGUF_TYPE_Q6_K) : 0;
    const int *ty = t->dims[0] % 256 == 0 ? c->t256 : c->t32;
    int nt = t->dims[0] % 256 == 0 ? c->n256 : c->n32;
    int cand[FIT_MAX_OPTIONS], nc = 0;
    for (int k = 0; k < nt; k++) cand[nc++] = ty[k];
    if (c->trellis && !it->gpu_types && target != FIT_TARGET_VRAM && !head && !embd &&
        qmix_trellis_fits(t->name, t->n_dims, (int64_t)t->dims[0]))
        for (int k = 2; k <= 4 && nc < FIT_MAX_OPTIONS; k++) cand[nc++] = QMIX_TYPE_TR(k);
    it->n_opt = 0;
    for (int k = 0; k < nc; k++) {
        if (type_bpw(cand[k]) < floor - 1e-9 || (embd && !embd_type_ok(cand[k]))) continue;
        if (it->gpu_types && strstr(t->name, "_exps") && !gpu_expert_type_ok(cand[k])) continue;
        /* F16 doubles Q8_0's bytes for a loss Q8_0 already all but removes;
         * in memory it is offered only to rows Q8_0 does not fit, so a large
         * budget does not rewrite a BF16 source as an F16 copy of the same
         * size.  --fit-target disk keeps it. */
        if (cand[k] == GGUF_TYPE_F16 && target != FIT_TARGET_DISK && t->dims[0] % 32 == 0)
            continue;
        uint64_t cost = fit_price(t, cand[k], target, tied, it->gpu_kind);
        if (cost == 0) continue;
        /* Insert by price, so options stay cheapest first. */
        int at = it->n_opt;
        while (at > 0 && it->opt[at - 1].cost > (double)cost) {
            it->type[at] = it->type[at - 1];
            it->opt[at] = it->opt[at - 1];
            at--;
        }
        it->type[at] = cand[k];
        it->opt[at].cost = (double)cost;
        it->opt[at].loss = 0;
        it->n_opt++;
    }
    return it->n_opt > 0 ? 0 : -1;
}

static int layer_of(const char *name) {
    int l = -1;
    return sscanf(name, "blk.%d.", &l) == 1 ? l : -1;
}

/* The index of the ffn_gate_exps item of the layer whose ffn_up_exps item
 * is x, or -1. */
static int gate_of(const FitItems *it, const FitItem *x) {
    const char *s = strstr(x->name, ".ffn_up_exps.weight");
    if (!s) return -1;
    const size_t pre = (size_t)(s - x->name);
    for (int k = 0; k < it->n; k++) {
        const char *n = it->items[k].name;
        if (strncmp(n, x->name, pre) == 0 && strcmp(n + pre, ".ffn_gate_exps.weight") == 0)
            return k;
    }
    return -1;
}

/* Folds each layer's ffn_up_exps item into its ffn_gate_exps item: one type
 * for both (gguf_loader.c refuses a layer whose two differ), both tensors'
 * bytes in each option.  They have one shape, so one option list; a pair
 * whose lists differ stays apart.  Two passes: mark, then compact. */
static void join_gate_up(FitItems *it) {
    for (int i = 0; i < it->n; i++) {
        FitItem *x = &it->items[i];
        const int k = gate_of(it, x);
        FitItem *g = k >= 0 ? &it->items[k] : NULL;
        int same = g && g->n_opt == x->n_opt && g->device == x->device && !g->also;
        for (int o = 0; same && o < x->n_opt; o++) same = g->type[o] == x->type[o];
        if (!same) continue;
        for (int o = 0; o < x->n_opt; o++) g->opt[o].cost += x->opt[o].cost;
        g->also = x->name;
        x->n_opt = 0; /* folded: dropped below */
    }
    int out = 0;
    for (int i = 0; i < it->n; i++)
        if (it->items[i].n_opt > 0) it->items[out++] = it->items[i];
    it->n = out;
}

int fit_items_build(FitItems *it, const SrcModel *m, const char *codes, int target,
                    const FitGpu *gpu) {
    const int gpu_from = gpu ? gpu->from : -1;
    memset(it, 0, sizeof(*it));
    const FitCodes *c = codes_find(codes);
    if (!c) {
        fprintf(stderr, "Error: --fit-codes %s: not one of %s\n", codes, fit_codes_list());
        return -1;
    }
    size_t n = src_model_n_tensors(m);
    const GGUFHeader *h = src_model_header(m);
    /* gemma4_moe_ffn() routes on its own: no fixed routing for --fit-measure's
     * replay, and no item joins its fused ffn_gate_up_exps. */
    if (strcmp(h->arch, "gemma4") == 0 && gguf_find_tensor(h, "blk.0.ffn_gate_inp.weight")) {
        fprintf(stderr, "Error: --fit: Gemma 4's MoE layers are not measured yet\n");
        return -1;
    }
    it->items = calloc(n ? n : 1, sizeof(FitItem));
    if (!it->items) return -1;
    it->tied = gguf_find_tensor(src_model_header(m), "output.weight") == NULL;
    /* On disk the file's header (the tokenizer, mostly) counts too: 1 KiB
     * covers the davros.fit.* keys fit_write adds. */
    if (target == FIT_TARGET_DISK) it->fixed[0] += gw_header_bytes(src_model_header(m), 1024);
    for (size_t i = 0; i < n; i++) {
        SrcTensor t;
        src_model_tensor(m, i, &t);
        int l = layer_of(t.name);
        int dev = gpu_from >= 0 && (l >= gpu_from || strcmp(t.name, "output.weight") == 0) ? 1 : 0;
        int nd = 1;
        for (int d = 3; d >= 1; d--)
            if (t.dims[d] > 1) {
                nd = d + 1;
                break;
            }
        if (!qmix_allows(t.name, nd)) {
            it->fixed[dev] += target == FIT_TARGET_DISK ? t.size_bytes : n_elems(&t) * 4;
            continue;
        }
        FitItem *x = &it->items[it->n];
        x->name = t.name;
        x->device = dev;
        x->gpu_types = gpu_from != -1;
        x->gpu_kind = gpu ? gpu->kind : FIT_GPU_VULKAN;
        int on_gpu = dev || gpu_from == FIT_GPU_ALL;
        int price_on = on_gpu && target != FIT_TARGET_DISK ? FIT_TARGET_VRAM : target;
        if (item_options(x, &t, c, price_on, it->tied) != 0) {
            fprintf(stderr, "Error: --fit: no %s type fits %s (%llu columns)\n", codes, t.name,
                    (unsigned long long)t.dims[0]);
            fit_items_free(it);
            return -1;
        }
        it->n++;
    }
    join_gate_up(it);
    return 0;
}

void fit_items_bounds(const FitItems *it, uint64_t lo[2], uint64_t hi[2]) {
    /* Options are cheapest first: the first is each tensor's least, the
     * last its most. */
    for (int d = 0; d < 2; d++) lo[d] = hi[d] = it->fixed[d];
    for (int i = 0; i < it->n; i++) {
        const FitItem *x = &it->items[i];
        lo[x->device] += (uint64_t)x->opt[0].cost;
        hi[x->device] += (uint64_t)x->opt[x->n_opt - 1].cost;
    }
}

int fit_items_split(const FitItems *it, uint64_t total, uint64_t budget[2]) {
    /* shortcut: a fixed share per device, not one knapsack over both;
     * upgrade if split plans at a fixed size show a measurable loss. */
    uint64_t lo[2], hi[2];
    fit_items_bounds(it, lo, hi);
    double room = (double)total - (double)lo[0] - (double)lo[1];
    if (room < 0) {
        fprintf(stderr, "Error: --fit: the budget is %.1f MB below the smallest plan\n",
                -room / 1e6);
        return -1;
    }
    double span0 = (double)(hi[0] - lo[0]), span1 = (double)(hi[1] - lo[1]);
    double share = span0 + span1 > 0 ? span0 / (span0 + span1) : 0.5;
    budget[0] = (uint64_t)((double)lo[0] + room * share);
    budget[1] = total - budget[0];
    return 0;
}

void fit_items_free(FitItems *it) {
    free(it->items);
    memset(it, 0, sizeof(*it));
}

/* The knapsack over the items of device d. */
static int plan_device(FitItems *it, int d, uint64_t budget) {
    int n = 0;
    for (int i = 0; i < it->n; i++) n += it->items[i].device == d;
    if (n == 0) return 0;
    FitGroup *g = malloc(sizeof(FitGroup) * (size_t)n);
    int *idx = malloc(sizeof(int) * (size_t)n), *choice = malloc(sizeof(int) * (size_t)n);
    int rc = -1;
    if (!g || !idx || !choice) goto done;
    for (int i = 0, k = 0; i < it->n; i++)
        if (it->items[i].device == d) {
            g[k].opt = it->items[i].opt;
            g[k].n_opt = it->items[i].n_opt;
            idx[k++] = i;
        }
    double short_by = 0, room = (double)budget - (double)it->fixed[d];
    rc = fit_knapsack(g, n, room, FIT_KNAPSACK_CELLS, choice, &short_by);
    if (rc == -1)
        fprintf(stderr, "Error: --fit: the budget%s is %.1f MB below the smallest plan\n",
                d ? " of the GPU" : "", short_by / 1e6);
    for (int k = 0; rc == 0 && k < n; k++) it->items[idx[k]].choice = choice[k];
done:
    free(g);
    free(idx);
    free(choice);
    return rc == 0 ? 0 : -1;
}

int fit_items_plan(FitItems *it, const uint64_t budget[2], int n_devices) {
    for (int d = 0; d < n_devices; d++)
        if (plan_device(it, d, budget[d]) != 0) return -1;
    return 0;
}

int fit_items_check(const FitItems *it) {
    for (int i = 0; i < it->n; i++) {
        const FitItem *x = &it->items[i];
        int t = x->type[x->choice];
        if (!x->gpu_types) continue;
        if (qmix_trellis_k(t) || (strstr(x->name, "_exps") && !gpu_expert_type_ok(t))) {
            fprintf(stderr, "Error: --fit: the plan puts %s on %s, which the GPU does not run\n",
                    qmix_trellis_k(t) ? "a trellis code" : gguf_type_name((GGUFType)t), x->name);
            return -1;
        }
    }
    return 0;
}

void fit_items_totals(const FitItems *it, uint64_t cost[2], double *loss) {
    cost[0] = it->fixed[0];
    cost[1] = it->fixed[1];
    *loss = 0;
    for (int i = 0; i < it->n; i++) {
        const FitItem *x = &it->items[i];
        cost[x->device] += (uint64_t)x->opt[x->choice].cost;
        *loss += x->opt[x->choice].loss;
    }
}

uint64_t fit_cache_key(const FitKey *k) {
    /* Hashed field by field: the struct's padding is not part of it.  The
     * last slot is the GPU kind, nonzero for CUDA only, so the CPU's and
     * Vulkan's keys (and cached files) stay as they were. */
    uint64_t v[10] = { k->src_id,
                       k->budget[0],
                       k->budget[1],
                       (uint64_t)k->target,
                       (uint64_t)k->n_devices,
                       (uint64_t)(int64_t)k->gpu_from,
                       k->sens_id,
                       k->imatrix_id,
                       FIT_QUANT_VERSION,
                       (uint64_t)k->gpu_kind };
    char buf[sizeof(v) + sizeof(k->codes)];
    memcpy(buf, v, sizeof(v));
    memcpy(buf + sizeof(v), k->codes, sizeof(k->codes));
    return kv_disk_file_id(buf, sizeof(buf), sizeof(buf));
}

int fit_files_id(const char *list, uint64_t *out) {
    *out = 0;
    if (!list) return 0;
    char *copy = strdup(list);
    if (!copy) return -1;
    /* Each file's content hash, folded in order: a,b and b,a differ. */
    uint64_t acc[2] = { 0, 0 };
    int rc = 0;
    for (char *save = NULL, *p = strtok_r(copy, ",", &save); p && rc == 0;
         p = strtok_r(NULL, ",", &save)) {
        size_t len = 0;
        char *t = tn_read_text_file(p, (size_t)1 << 30, &len);
        if (!t) {
            fprintf(stderr, "Error: --fit: cannot read %s\n", p);
            rc = -1;
            break;
        }
        acc[1] = kv_disk_file_id(t, len, len);
        free(t);
        acc[0] = kv_disk_file_id(acc, sizeof(acc), sizeof(acc));
    }
    free(copy);
    *out = rc == 0 ? acc[0] : 0;
    return rc;
}

int fit_budget_step(uint64_t budget, uint64_t lo, uint64_t hi) {
    if (budget < lo) return -1;
    if (budget >= hi) return FIT_AUTO_STEPS;
    uint64_t step = (hi - lo) / FIT_AUTO_STEPS;
    if (step == 0) return FIT_AUTO_STEPS - 1;
    uint64_t j = (budget - lo) / step;
    return j >= FIT_AUTO_STEPS ? FIT_AUTO_STEPS - 1 : (int)j;
}

uint64_t fit_step_budget(int j, uint64_t lo, uint64_t hi) {
    if (j >= FIT_AUTO_STEPS) return hi;
    return lo + (uint64_t)j * ((hi - lo) / FIT_AUTO_STEPS);
}

static uint64_t meta_u64(const GGUFHeader *h, const char *key) {
    const GGUFMeta *m = gguf_meta_find(h, key);
    return m && m->val_type == GGUF_VAL_UINT64 ? m->val.u64 : 0;
}

int fit_file_check(const char *path, uint64_t key, FitFileInfo *out) {
    memset(out, 0, sizeof(*out));
    xtc_fs_stat_t st = XTC_FS_STAT_INIT;
    if (xtc_fs_stat(path, &st) != XTC_OK || st.is_dir) return -1;
    MappedFile mf;
    if (st.bytes == 0 || mapped_file_open(&mf, path) != TN_OK) {
        snprintf(out->why, sizeof(out->why), "empty or unreadable");
        return -2;
    }
    GGUFHeader h;
    memset(&h, 0, sizeof(h));
    int rc = -2;
    if (mf.size < 4 || !gguf_magic_ok(mf.data) || gguf_read_header(&h, mf.data, mf.size) != TN_OK) {
        snprintf(out->why, sizeof(out->why), "not a GGUF file");
        goto done;
    }
    /* Every tensor inside the file, and the file no longer than its last
     * tensor plus padding: a truncated copy, or a damaged tensor count that
     * moves the data region, fails one of the two. */
    uint64_t end = 0;
    for (uint64_t i = 0; i < h.n_tensors; i++) {
        if (!h.tensors[i].data) {
            snprintf(out->why, sizeof(out->why), "tensor %s lies past the end (truncated?)",
                     h.tensors[i].name);
            goto done;
        }
        uint64_t e = h.tensors[i].offset + h.tensors[i].size_bytes;
        if (e > end) end = e;
    }
    if (h.n_tensors == 0 || h.data_region_size - end >= h.alignment) {
        snprintf(out->why, sizeof(out->why), "its tensors do not span the file");
        goto done;
    }
    if (gguf_meta_u32(&h, "davros.fit.version", 0) != FIT_QUANT_VERSION ||
        meta_u64(&h, "davros.fit.key") != key) {
        snprintf(out->why, sizeof(out->why), "its davros.fit.version or davros.fit.key differ");
        goto done;
    }
    out->cost[0] = meta_u64(&h, "davros.fit.cost");
    out->cost[1] = meta_u64(&h, "davros.fit.cost_gpu");
    const char *sens = gguf_meta_str(&h, "davros.fit.sensitivity");
    snprintf(out->sensitivity, sizeof(out->sensitivity), "%s", sens ? sens : "proxy");
    out->calib = gguf_meta_u32(&h, "davros.fit.ldlq", 0) != 0;
    rc = 0;
done:
    gguf_header_free(&h);
    mapped_file_close(&mf);
    return rc;
}

/* ── The file ────────────────────────────────────────────────────────── */

typedef struct {
    const FitWriteOptions *o;
    const FitItems *it;
} FitWriteCtx;

static int write_pick(void *ud, const char *name, int mix_type) {
    const FitWriteCtx *c = ud;
    for (int i = 0; i < c->it->n; i++) {
        const FitItem *x = &c->it->items[i];
        if (strcmp(x->name, name) == 0 || (x->also && strcmp(x->also, name) == 0))
            return x->type[x->choice];
    }
    return mix_type;
}

/* A hash of the chosen types in item order: two runs with the same plan
 * have the same id. */
static uint64_t plan_id(const FitItems *it) {
    int *t = malloc(sizeof(int) * (size_t)(it->n ? it->n : 1));
    if (!t) return 0;
    for (int i = 0; i < it->n; i++) t[i] = it->items[i].type[it->items[i].choice];
    size_t n = sizeof(int) * (size_t)it->n;
    uint64_t h = kv_disk_file_id(t, n, n);
    free(t);
    return h;
}

static void write_meta(void *ud, GgufWriter *w) {
    const FitWriteCtx *c = ud;
    uint64_t cost[2];
    double loss;
    fit_items_totals(c->it, cost, &loss);
    gw_kv_u32(w, "davros.fit.version", FIT_QUANT_VERSION);
    gw_kv_str(w, "davros.fit.target", fit_target_name(c->o->key->target));
    gw_kv_str(w, "davros.fit.codes", c->o->key->codes);
    gw_kv_str(w, "davros.fit.sensitivity", c->o->sens_kind);
    if (c->o->calib) gw_kv_u32(w, "davros.fit.ldlq", 1);
    gw_kv_u64(w, "davros.fit.budget", c->o->key->budget[0]);
    gw_kv_u64(w, "davros.fit.budget_gpu", c->o->key->n_devices > 1 ? c->o->key->budget[1] : 0);
    gw_kv_u64(w, "davros.fit.cost", cost[0]);
    gw_kv_u64(w, "davros.fit.cost_gpu", cost[1]);
    gw_kv_f32(w, "davros.fit.predicted_loss", (float)loss);
    gw_kv_u64(w, "davros.fit.source_id", c->o->key->src_id);
    gw_kv_u64(w, "davros.fit.plan_id", plan_id(c->it));
    gw_kv_u64(w, "davros.fit.key", fit_cache_key(c->o->key));
    const char *b = strrchr(c->o->src_path, '/');
    gw_kv_str(w, "davros.fit.source", b && b[1] ? b + 1 : c->o->src_path);
}

int fit_write(const FitWriteOptions *o, const FitItems *it) {
    FitWriteCtx c = { o, it };
    RequantOptions r;
    memset(&r, 0, sizeof(r));
    r.in_path = o->src_path;
    r.out_path = o->out_path;
    r.ftype = QMIX_FTYPE_Q4_K_M; /* the mix is only the fallback for tensors not in the plan */
    r.file_type = QMIX_FTYPE_Q4_K_M;
    r.imatrix_path = o->imatrix_path;
    r.threads = o->threads;
    r.calib = o->calib;
    r.pick = write_pick;
    r.meta = write_meta;
    r.ud = &c;
    r.quiet = 1;
    return requant_run(&r) == 0 ? 0 : -1;
}

/* ── --fit-show ──────────────────────────────────────────────────────── */

static void show_key(const GGUFMeta *m) {
    switch (m->val_type) {
    case GGUF_VAL_STRING:
        printf("  %-28s %s\n", m->key, m->val.string.str);
        break;
    case GGUF_VAL_UINT32:
        printf("  %-28s %u\n", m->key, m->val.u32);
        break;
    case GGUF_VAL_UINT64:
        printf("  %-28s %llu\n", m->key, (unsigned long long)m->val.u64);
        break;
    case GGUF_VAL_FLOAT32:
        printf("  %-28s %g\n", m->key, (double)m->val.f32);
        break;
    default:
        break;
    }
}

int fit_show(const char *path) {
    SrcModel *m = NULL;
    if (src_model_open(&m, path) != TN_OK) return 1;
    const GGUFHeader *h = src_model_header(m);
    if (!gguf_meta_find(h, "davros.fit.version")) {
        fprintf(stderr, "Error: %s was not written by --fit (no davros.fit.* keys)\n", path);
        src_model_close(m);
        return 1;
    }
    printf("%s\n", path);
    for (uint64_t i = 0; i < h->n_meta; i++)
        if (strncmp(h->meta[i].key, "davros.fit.", 11) == 0) show_key(&h->meta[i]);
    /* Tensors per type, then each quantized tensor's type. */
    /* Slot 64: DV_TRELLIS, whatever its k. */
    uint64_t bytes[65] = { 0 }, count[65] = { 0 };
    for (uint64_t i = 0; i < h->n_tensors; i++) {
        unsigned t = (unsigned)h->tensors[i].type;
        if (t == GGUF_TYPE_DV_TRELLIS) t = 64;
        if (t <= 64) {
            bytes[t] += h->tensors[i].size_bytes;
            count[t]++;
        }
    }
    for (unsigned t = 0; t <= 64; t++)
        if (count[t])
            printf("  %-10s %4llu tensors %10.2f MB\n",
                   t == 64 ? "DV_TRELLIS" : gguf_type_name((GGUFType)t),
                   (unsigned long long)count[t], (double)bytes[t] / 1e6);
    for (uint64_t i = 0; i < h->n_tensors; i++)
        if (h->tensors[i].n_dims >= 2)
            printf("  %-40s %s\n", h->tensors[i].name, gguf_type_name(h->tensors[i].type));
    src_model_close(m);
    return 0;
}
