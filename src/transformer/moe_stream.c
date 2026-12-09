/*
 * transformer/moe_stream.c: see transformer/moe_stream.h.
 */
#include "transformer/moe_stream.h"
#include "kv_cache/kv_strategy.h"
#include "memory/mapped_file.h"
#include "runtime/file_io.h"
#include "transformer/moe_experts.h"
#include "transformer/moe_ffn.h"

#include <xtc.h>
#include <xtc_fs.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The share of free memory the auto budget leaves to everything else (the
 * KV cache grows, other processes run, the kernel needs its own). */
#define MOE_STREAM_AUTO_MARGIN 0.20

/* One layer's three stacked expert tensors, copied out of the header (the
 * caller's GGUFHeader may move: main.c copies it by value). */
typedef struct {
    int            ok;          /* 0: not a MoE layer */
    int            file[3];     /* gate, up, down: the model file each lies in */
    uint64_t       off[3];      /* their offsets in that file */
    const uint8_t *data[3];     /* their first byte in the mapping */
    size_t         bytes[3];    /* the whole tensor */
    size_t         stride[3];   /* one expert */
} LayerTensors;

struct MoeStream {
    ExpertCache  *cache;
    int           n_layers, n_experts;
    const char  **paths;      /* the model's files (src_model_gguf_file), for the cache */
    int           n_paths;
    LayerTensors *layers;
    int           prefetch;
    char         *hotlist_out;   /* --expert-hotlist file to write at detach, or NULL */
};

static const char *const k_suffix[3] = { "ffn_gate_exps.weight", "ffn_up_exps.weight",
                                         "ffn_down_exps.weight" };

/* Layer l's stacked experts, when the file has all three. */
static int layer_tensors(const GGUFHeader *hdr, int l, LayerTensors *out) {
    memset(out, 0, sizeof(*out));
    for (int m = 0; m < 3; m++) {
        char name[96];
        snprintf(name, sizeof(name), "blk.%d.%s", l, k_suffix[m]);
        const GGUFTensor *t = gguf_find_tensor(hdr, name);
        if (!t || t->n_dims != 3 || t->dims[2] == 0 || !t->data) {
            memset(out, 0, sizeof(*out));
            return 0;
        }
        out->data[m] = (const uint8_t *)t->data;
        out->bytes[m] = t->size_bytes;
        out->stride[m] = t->size_bytes / (size_t)t->dims[2];
    }
    out->ok = 1;
    return 1;
}

size_t moe_stream_routed_bytes(const GGUFHeader *hdr, int n_layers, size_t *max_expert) {
    size_t total = 0, most = 0;
    for (int l = 0; l < n_layers; l++) {
        LayerTensors lt;
        if (!layer_tensors(hdr, l, &lt)) continue;
        size_t one = 0;
        for (int m = 0; m < 3; m++) {
            total += lt.bytes[m];
            one += lt.stride[m];
        }
        if (one > most) most = one;
    }
    if (max_expert) *max_expert = most;
    return total;
}

/* Finds the file of src each of lt's matrices lies in (its mapping holds the
 * tensor's bytes) and the matrix's offset there. 0, or -1 when a matrix lies
 * in none of them (a tensor the loader converted into a buffer of its own). */
static int place_layer(const SrcModel *src, int n_files, LayerTensors *lt) {
    for (int m = 0; m < 3; m++) {
        lt->file[m] = -1;
        for (int k = 0; k < n_files && lt->file[m] < 0; k++) {
            const char *path;
            const uint8_t *base;
            size_t size;
            if (src_model_gguf_file(src, k, &path, &base, &size) != 0) return -1;
            if (lt->data[m] >= base && lt->bytes[m] <= size &&
                (size_t)(lt->data[m] - base) <= size - lt->bytes[m]) {
                lt->file[m] = k;
                lt->off[m] = (uint64_t)(lt->data[m] - base);
            }
        }
        if (lt->file[m] < 0) return -1;
    }
    return 0;
}

/* ExpertSrcFn: expert e of layer l in the file and in the mapping. */
static int expert_src(void *user, int layer, int e, ExpertSrc *out) {
    const MoeStream *ms = (const MoeStream *)user;
    if (layer < 0 || layer >= ms->n_layers || e < 0 || e >= ms->n_experts) return -1;
    const LayerTensors *lt = &ms->layers[layer];
    if (!lt->ok) return -1;
    for (int m = 0; m < 3; m++) {
        const size_t at = (size_t)e * lt->stride[m];
        out->file[m] = lt->file[m];
        out->off[m] = lt->off[m] + at;
        out->bytes[m] = lt->stride[m];
        out->mapped[m] = lt->data[m] + at;
    }
    return 0;
}

const char *moe_stream_unsupported(const TransformerWeights *w, const Config *cfg,
                                   const MoEConfig *mc, const GGUFHeader *hdr) {
    if (!mc || !mc->is_moe || mc->is_nemotron_h)
        return "--expert-stream needs a mixture-of-experts model (llama/Mixtral, qwen3moe, "
               "deepseek2, gpt-oss)";
    if (!w->has_expert_quant || !hdr || !hdr->data_region)
        return "--expert-stream needs the routed experts in a GGUF file";
    if (w->g4)   /* gemma4_moe_ffn reads the experts from the mapping */
        return "--expert-stream does not run Gemma 4's experts yet";
    /* The cached experts run only on the fused kernels (moe_experts.c);
     * the legacy per-expert path reads the mapping. */
    if (!moe_fused_enabled())
        return "--expert-stream needs the fused expert kernels, which DAVROS_MOE_FUSED=0 turns off";
    for (int l = 0; l < w->moe_alloc_layers; l++) {
        if (!moe_layer_is_moe(mc, l)) continue;
        int w13 = w->expert_w13_quant_per_layer && w->expert_w13_quant_per_layer[l]
                  ? w->expert_w13_quant_per_layer[l] : w->expert_w13_quant_type;
        int w2 = w->expert_w2_quant_per_layer && w->expert_w2_quant_per_layer[l]
                 ? w->expert_w2_quant_per_layer[l] : w->expert_w2_quant_type;
        if (!moe_experts_type_ok(w13, cfg->dim) || !moe_experts_type_ok(w2, mc->expert_hidden_dim))
            return "--expert-stream: this model's expert types have no fused kernel";
    }
    return NULL;
}

/* The dense projections LOAD_PROJ_T fills the slots of (gguf_loader.c),
 * in the order of the slots in replaced(). */
static const char *const k_dense_proj[7] = { "attn_q.weight", "attn_k.weight", "attn_v.weight",
                                             "attn_output.weight", "ffn_gate.weight",
                                             "ffn_down.weight", "ffn_up.weight" };

/* 1 when tensor blk.l.<suffix> is a dense projection whose slot of layer l
 * holds a form the loader built in a buffer of its own (Q8_0_R16, Q4_K_X8),
 * so the forward pass no longer reads the tensor's bytes. Every other
 * reader of such a name (MLA's mla_wq, a shared expert, a GGUF-row slot)
 * keeps it (2026-12-02, review w8-cpuk-2 F6). */
static int replaced(const TransformerWeights *w, int l, const char *suffix) {
    const int *const types[7] = { w->wq_type, w->wk_type, w->wv_type, w->wo_type,
                                  w->w1_type, w->w2_type, w->w3_type };
    for (int i = 0; i < 7; i++) {
        if (strcmp(suffix, k_dense_proj[i]) != 0) continue;
        const int t = types[i] ? types[i][l] : -1;
        return t == WEIGHT_TYPE_Q8_0_R16 || t == WEIGHT_TYPE_Q4K_X8;
    }
    return 0;
}

/* 1 when the forward pass reads tensor t from the mapping, so streaming
 * keeps it resident: every tensor but the routed experts, a heap copy of a
 * Hugging Face source, a token embedding or output table the loader
 * decoded into buffers of its own (Qwen3-MoE's token_embd becomes F32 and
 * BF16 copies, and its raw bytes are never read again), and a dense
 * projection the loader repacked into a buffer of its own (replaced()). */
int moe_stream_keeps(const TransformerWeights *w, const GGUFTensor *t) {
    if (!t->data || t->owned || strstr(t->name, "_exps.")) return 0;
    const void *d = t->data;
    /* moe_alloc_layers is the model's layer count: --expert-stream runs
     * MoE models only (moe_stream_supported). */
    int l = -1, len = 0;
    if (sscanf(t->name, "blk.%d.%n", &l, &len) == 1 && len > 0 && l >= 0 &&
        l < w->moe_alloc_layers && replaced(w, l, t->name + len))
        return 0;
    if (strcmp(t->name, "token_embd.weight") == 0)
        return d == (const void *)w->token_embedding_table || d == (const void *)w->embd_f32 ||
               d == w->embd_raw || d == w->wcls_raw || d == (const void *)w->wcls ||
               d == w->q35_token_embd_raw;
    if (strcmp(t->name, "output.weight") == 0)
        return d == (const void *)w->wcls || d == w->wcls_raw || d == w->q35_output_raw;
    return 1;
}

/* Beside a GPU (MoeStreamOpts.host_ffn_only) the host reads only its MoE
 * layers' FFN tensors (blk.N.ffn_*: norm, router, shared expert) and the
 * token embedding (the device's step embeds on the host); the GPU read
 * everything else once at its upload and holds it. */
static int keeps(const TransformerWeights *w, const GGUFTensor *t, int host_ffn) {
    if (!moe_stream_keeps(w, t)) return 0;
    if (!host_ffn) return 1;
    return strcmp(t->name, "token_embd.weight") == 0 ||
           (strncmp(t->name, "blk.", 4) == 0 && strstr(t->name, ".ffn_") != NULL);
}

/* The bytes of the tensors moe_stream_keeps (host_ffn: of those, what the
 * host reads beside a GPU): what pin_others will copy into anonymous
 * memory, on top of the expert cache. */
size_t moe_stream_kept_bytes(const TransformerWeights *w, const GGUFHeader *hdr, int host_ffn) {
    size_t kept = 0;
    for (uint64_t i = 0; i < hdr->n_tensors; i++)
        if (keeps(w, &hdr->tensors[i], host_ffn)) kept += hdr->tensors[i].size_bytes;
    return kept;
}

/* Every tensor the forward pass reads from the mapping, read in and kept
 * in RAM: they are used by every token, and left as file pages the kernel
 * drops them under the memory the expert cache takes and faults them back
 * 4 KiB at a time (Qwen3-30B-A3B in 5 GiB: 53 GB read for 23 GB of
 * experts). Returns the bytes made resident. */
static size_t pin_others(const TransformerWeights *w, const GGUFHeader *hdr, int host_ffn) {
    size_t pinned = 0;
    for (uint64_t i = 0; i < hdr->n_tensors; i++) {
        const GGUFTensor *t = &hdr->tensors[i];
        if (!keeps(w, t, host_ffn)) continue;
        if (mapped_file_make_resident(t->data, t->size_bytes)) pinned += t->size_bytes;
        else mapped_file_willneed(t->data, t->size_bytes);
    }
    return pinned;
}

/* The memory the process may still take now (xtc_mem_avail: MemAvailable,
 * or less under a cgroup limit); DAVROS_TEST_FREE_RAM (bytes) stands in for
 * it in tests. 0 when the platform cannot say. */
static size_t mem_room(void) {
    const char *fake = getenv("DAVROS_TEST_FREE_RAM");
    if (fake && *fake) return (size_t)strtoull(fake, NULL, 10);
    int64_t avail = 0;
    if (xtc_mem_avail(&avail) != XTC_OK || avail <= 0) avail = (int64_t)tn_get_free_ram();
    return avail > 0 ? (size_t)avail : 0;
}

/* The budget the user gave, or the auto one: what is free (`room`) less a
 * margin, less `rest` (the tensors kept resident and the KV cache, which
 * are not resident yet: the load maps lazily and the KV pages are
 * committed on first write). 0 when none fits. */
static size_t plan_budget(const MoeStreamOpts *o, size_t routed, size_t rest, size_t room) {
    if (o->cache_bytes) return o->cache_bytes < routed ? o->cache_bytes : routed;
    if (room == 0) return 0;
    double left = (double)room * (1.0 - MOE_STREAM_AUTO_MARGIN) - (double)rest;
    if (left <= 0) return 0;
    return (size_t)left < routed ? (size_t)left : routed;
}

/* An explicit --expert-cache-mb that cannot fit: the cache's slots plus the
 * tensors kept resident are more than the memory the process may take, so
 * it would be killed on the first requests (a cgroup's OOM killer) instead
 * of refused. The KV cache is left out: the server sizes it from what is
 * free after the cache. Prints the figures and returns 1, or returns 0. */
static int budget_too_big(size_t asked, size_t budget, size_t kept, size_t room) {
    if (room == 0 || budget + kept <= room) return 0;
    fprintf(stderr, "Error: --expert-cache-mb %zu does not fit: the cache and the %zu MiB of other "
                    "tensors kept in RAM need %zu MiB, and the process may take %zu MiB more "
                    "(less under a cgroup limit). Use --expert-cache-mb %zu or less, or 0 for the "
                    "auto size.\n",
            asked >> 20, kept >> 20, (budget + kept) >> 20, room >> 20,
            room > kept ? (room - kept) >> 20 : 0);
    return 1;
}

/* Says, once at attach, when the cache is smaller than what the forward
 * passes can pin at once: each engine's step pins every expert any of its
 * rows picked (up to all of a layer's experts), and a pick that finds every
 * slot pinned is served from the mapping (the same bytes, read through the
 * page cache). Text is unchanged; reads are what grows. */
static void note_overflow(const MoeStreamOpts *o, const MoEConfig *mc, int n_slots) {
    const long rows = o->step_rows > 0 ? o->step_rows : 1;
    const long engines = o->engines > 0 ? o->engines : 1;
    long per_step = rows * (long)mc->num_experts_per_tok;
    if (per_step > mc->num_experts) per_step = mc->num_experts;
    const long want = engines * per_step;
    if (want <= n_slots) return;
    printf("[expert-stream] %ld engine(s) x %ld rows a step can pin up to %ld experts a layer, "
           "more than the cache's %d: the rest are read from the mapping (same text)\n",
           engines, rows, want, n_slots);
}

/* ── hotlists (--expert-hotlist) ────────────────────────────────────── */

/* The largest hotlist file read: a line per expert of a model of up to
 * 2^20 experts in all, at most 40 bytes each, and the header. */
#define HOTLIST_MAX_BYTES ((size_t)40 << 20)

typedef struct {
    int      layer, expert;
    uint64_t picks;
} HotEntry;

/* Most picked first; ties in file order (layer, then expert). */
static int hot_cmp(const void *a, const void *b) {
    const HotEntry *x = (const HotEntry *)a, *y = (const HotEntry *)b;
    if (x->picks != y->picks) return x->picks > y->picks ? -1 : 1;
    if (x->layer != y->layer) return x->layer < y->layer ? -1 : 1;
    return x->expert < y->expert ? -1 : x->expert > y->expert;
}

int moe_stream_hotlist_write(const char *path, int n_layers, int n_experts,
                             const uint64_t *counts) {
    if (!path || !counts || n_layers <= 0 || n_experts <= 0) return -1;
    const size_t total = (size_t)n_layers * (size_t)n_experts;
    HotEntry *e = (HotEntry *)malloc(total * sizeof(*e));
    char *text = (char *)malloc(64 + total * 44);
    if (!e || !text) {
        free(e);
        free(text);
        return -1;
    }
    size_t n = 0;
    for (size_t i = 0; i < total; i++)
        if (counts[i]) e[n++] = (HotEntry){ (int)(i / (size_t)n_experts),
                                            (int)(i % (size_t)n_experts), counts[i] };
    qsort(e, n, sizeof(*e), hot_cmp);
    size_t len = (size_t)sprintf(text, "davros-hotlist 1 %d %d\n", n_layers, n_experts);
    for (size_t i = 0; i < n; i++)
        len += (size_t)sprintf(text + len, "%d %d %llu\n", e[i].layer, e[i].expert,
                               (unsigned long long)e[i].picks);
    const int rc = davros_file_replace(path, text, len);
    free(e);
    free(text);
    return rc;
}

/* Parses hotlist text (NUL-terminated) for an n_layers x n_experts model
 * into layers[]/experts[] (room for n_layers * n_experts). Returns the
 * count, or -1 with err set. */
static int hotlist_parse(const char *text, int n_layers, int n_experts, int *layers,
                         int *experts, char *err, size_t err_cap) {
    int v = 0, nl = 0, ne = 0, used = 0;
    if (sscanf(text, "davros-hotlist %d %d %d%n", &v, &nl, &ne, &used) != 3 || v != 1) {
        snprintf(err, err_cap, "not a davros-hotlist 1 file");
        return -1;
    }
    if (nl != n_layers || ne != n_experts) {
        snprintf(err, err_cap, "made for %d layers of %d experts; this model has %d of %d", nl,
                 ne, n_layers, n_experts);
        return -1;
    }
    const size_t total = (size_t)n_layers * (size_t)n_experts;
    const char *p = text + used;
    int n = 0, line = 1;
    for (;;) {
        while (*p == ' ' || *p == '\t' || *p == '\r') p++;
        if (*p == '\n') {
            p++;
            line++;
            continue;
        }
        if (*p == '\0') break;
        int l = -1, e = -1;
        unsigned long long picks = 0;
        if (sscanf(p, "%d %d %llu%n", &l, &e, &picks, &used) != 3 || l < 0 || l >= n_layers ||
            e < 0 || e >= n_experts || (size_t)n >= total) {
            snprintf(err, err_cap, "line %d is not \"<layer> <expert> <picks>\" for this model",
                     line);
            return -1;
        }
        layers[n] = l;
        experts[n++] = e;
        p += used;
    }
    return n;
}

int moe_stream_hotlist_read(const char *path, int n_layers, int n_experts, int **layers,
                            int **experts, char *err, size_t err_cap) {
    *layers = *experts = NULL;
    char *text = NULL;
    const int rd = davros_file_read(path, HOTLIST_MAX_BYTES, &text, NULL);
    if (rd != 0) {
        snprintf(err, err_cap, rd == 1 ? "no such file" : "cannot read it (or over 40 MiB)");
        return -1;
    }
    const size_t total = (size_t)n_layers * (size_t)n_experts;
    int *l = (int *)malloc(total * sizeof(int)), *e = (int *)malloc(total * sizeof(int));
    int n = -1;
    if (l && e) n = hotlist_parse(text, n_layers, n_experts, l, e, err, err_cap);
    else snprintf(err, err_cap, "out of memory");
    free(text);
    if (n < 0) {
        free(l);
        free(e);
        return -1;
    }
    *layers = l;
    *experts = e;
    return n;
}

/* --expert-hotlist at attach: an existing file preloads the cache in its
 * order; a missing one is written at detach from this run's picks. Returns
 * 0, or -1 after printing why the file cannot be used. */
static int hotlist_attach(MoeStream *ms, const char *path) {
    if (!xtc_fs_exists(path)) {
        ms->hotlist_out = strdup(path);
        if (!ms->hotlist_out) return -1;
        printf("[expert-stream] hotlist %s: none yet; this run's picks are written there at "
               "exit\n", path);
        return 0;
    }
    int *layers = NULL, *experts = NULL;
    char err[160];
    const int n = moe_stream_hotlist_read(path, ms->n_layers, ms->n_experts, &layers, &experts,
                                          err, sizeof(err));
    if (n < 0) {
        fprintf(stderr, "Error: --expert-hotlist %s: %s\n", path, err);
        return -1;
    }
    const int64_t t0 = xtc_clock_mono();
    const int got = expert_cache_preload(ms->cache, layers, experts, n);
    ExpertCacheStats st;
    expert_cache_stats(ms->cache, &st);
    printf("[expert-stream] hotlist %s: preloaded %d of its %d experts into %d slots in "
           "%.1f s\n", path, got, n, st.n_slots, (double)(xtc_clock_mono() - t0) / 1e9);
    free(layers);
    free(experts);
    return 0;
}

/* At detach: this run's picks into the file --expert-hotlist named. */
static void hotlist_save(MoeStream *ms) {
    const size_t total = (size_t)ms->n_layers * (size_t)ms->n_experts;
    uint64_t *counts = (uint64_t *)calloc(total, sizeof(*counts));
    int rc = -1;
    if (counts) {
        expert_cache_picks(ms->cache, counts);
        rc = moe_stream_hotlist_write(ms->hotlist_out, ms->n_layers, ms->n_experts, counts);
    }
    if (rc == 0)
        fprintf(stderr, "[expert-stream] hotlist written to %s\n", ms->hotlist_out);
    else
        fprintf(stderr, "[expert-stream] cannot write the hotlist %s\n", ms->hotlist_out);
    free(counts);
}

/* Frees what moe_stream_attach built before the cache. NULL-safe. */
static void ms_free(MoeStream *ms) {
    if (!ms) return;
    free(ms->layers);
    free(ms->paths);
    free(ms);
}

/* The files of src (each split of a split GGUF) into ms->paths, and each MoE
 * layer's matrices placed in them. 0, or -1 with the reason printed. */
static int ms_place(MoeStream *ms, const SrcModel *src) {
    const int n = src && src_model_kind(src) == SRC_KIND_GGUF ? src_model_n_files(src) : 0;
    if (n < 1 || n > EXPERT_CACHE_MAX_FILES) {
        fprintf(stderr, "Error: --expert-stream needs a GGUF model (one file or a split GGUF)\n");
        return -1;
    }
    ms->paths = (const char **)calloc((size_t)n, sizeof(char *));
    if (!ms->paths) return -1;
    ms->n_paths = n;
    for (int k = 0; k < n; k++) {
        const uint8_t *base;
        size_t size;
        if (src_model_gguf_file(src, k, &ms->paths[k], &base, &size) != 0) return -1;
    }
    for (int l = 0; l < ms->n_layers; l++) {
        if (!ms->layers[l].ok || place_layer(src, n, &ms->layers[l]) == 0) continue;
        fprintf(stderr, "Error: --expert-stream: layer %d's experts are not in the model's "
                        "files\n", l);
        return -1;
    }
    return 0;
}

int moe_stream_attach(TransformerWeights *w, const Config *cfg, const MoEConfig *mc,
                      const GGUFHeader *hdr, const SrcModel *src, const MoeStreamOpts *o) {
    const char *why = moe_stream_unsupported(w, cfg, mc, hdr);
    if (why) {
        fprintf(stderr, "Error: %s\n", why);
        return -1;
    }
    MoeStream *ms = (MoeStream *)calloc(1, sizeof(*ms));
    if (!ms) return -1;
    ms->n_layers = cfg->n_layers;
    ms->n_experts = mc->num_experts;
    ms->prefetch = o->prefetch;
    ms->layers = (LayerTensors *)calloc((size_t)cfg->n_layers, sizeof(LayerTensors));
    if (!ms->layers) {
        free(ms);
        return -1;
    }
    for (int l = 0; l < cfg->n_layers; l++) (void)layer_tensors(hdr, l, &ms->layers[l]);
    if (ms_place(ms, src) != 0) {
        ms_free(ms);
        return -1;
    }
    size_t max_expert = 0;
    const size_t routed = moe_stream_routed_bytes(hdr, cfg->n_layers, &max_expert);
    const tn_i64 kv_tok = kv_strategy_bytes_per_token(cfg, mc);
    /* Beside a GPU the KV cache is the device's. */
    const size_t kv = kv_tok > 0 && !o->host_ffn_only ? (size_t)kv_tok * (size_t)cfg->seq_len : 0;
    const size_t kept = moe_stream_kept_bytes(w, hdr, o->host_ffn_only);
    const size_t room = mem_room();
    const size_t budget = plan_budget(o, routed, kept + kv, room);
    if (o->cache_bytes && budget_too_big(o->cache_bytes, budget, kept, room)) {
        ms_free(ms);
        return -1;
    }
    ExpertCacheOpts co = { ms->paths, ms->n_paths, cfg->n_layers, mc->num_experts, budget,
                           max_expert, mc->num_experts_per_tok + 1, expert_src, ms, o->direct, 0 };
    ms->cache = routed && max_expert ? expert_cache_create(&co) : NULL;
    if (!ms->cache) {
        fprintf(stderr, "Error: --expert-stream: no expert cache (budget %zu MiB, routed experts "
                        "%zu MiB)\n", budget >> 20, routed >> 20);
        ms_free(ms);
        return -1;
    }
    const size_t resident = pin_others(w, hdr, o->host_ffn_only);
    ExpertCacheStats st;
    expert_cache_stats(ms->cache, &st);
    printf("[expert-stream] routed experts %.1f GiB; cache %d experts of %.1f MiB (%.1f GiB, "
           "%.0f%% of them), %s reads%s; %.2f GiB of other tensors kept in RAM\n",
           (double)routed / (1u << 30), st.n_slots, (double)max_expert / (1u << 20),
           (double)st.n_slots * (double)max_expert / (1u << 30),
           100.0 * (double)st.n_slots * (double)max_expert / (double)routed,
           st.direct ? "direct" : "buffered", ms->prefetch ? ", next layer read ahead" : "",
           (double)resident / (1u << 30));
#if defined(_WIN32)
    /* libxtc report 45 (not fixed in 2.7): xtc_aio_preadn parks for good
     * when IOCP finishes the reads inline, which a cached read does. */
    fprintf(stderr, "[expert-stream] warning: on Windows the expert reads hang (libxtc report "
                    "45): each layer waits up to %.0f s for them, then serves its experts from "
                    "the mapping\n",
            (double)EXPERT_CACHE_WAIT_NS / 1e9);
#endif
    note_overflow(o, mc, st.n_slots);
    if (o->hotlist && hotlist_attach(ms, o->hotlist) != 0) {
        expert_cache_destroy(ms->cache);
        ms_free(ms);
        return -1;
    }
    w->expert_stream = ms;
    return 0;
}

void moe_stream_detach(TransformerWeights *w) {
    MoeStream *ms = w ? (MoeStream *)w->expert_stream : NULL;
    if (!ms) return;
    if (ms->hotlist_out) hotlist_save(ms);
    free(ms->hotlist_out);
    expert_cache_destroy(ms->cache);
    ms_free(ms);
    w->expert_stream = NULL;
}

ExpertCache *moe_stream_cache(const TransformerWeights *w) {
    const MoeStream *ms = w ? (const MoeStream *)w->expert_stream : NULL;
    return ms ? ms->cache : NULL;
}

int moe_stream_prefetch_on(const TransformerWeights *w) {
    const MoeStream *ms = w ? (const MoeStream *)w->expert_stream : NULL;
    return ms ? ms->prefetch : 0;
}

void moe_stream_report(const TransformerWeights *w, const char *what) {
    ExpertCache *c = moe_stream_cache(w);
    if (!c) return;
    ExpertCacheStats st;
    expert_cache_stats(c, &st);
    const uint64_t asks = st.hits + st.misses + st.waits + st.fallbacks;
    const double mib = (double)st.read_bytes / (1u << 20);
    const uint64_t reads = st.misses + st.prefetched;
    fprintf(stderr, "[expert-stream] %s: %llu experts asked, %.1f%% hits, %llu read and %llu "
                    "read ahead (%.0f MiB; %.1f ms per expert read, %.0f MiB/s while waiting), "
                    "%llu from the mapping, %llu evicted, %.2f s waiting\n",
            what, (unsigned long long)asks, asks ? 100.0 * (double)st.hits / (double)asks : 0.0,
            (unsigned long long)st.misses, (unsigned long long)st.prefetched, mib,
            reads ? (double)st.read_ns / 1e6 / (double)reads : 0.0,
            st.wait_ns > 0 ? mib / ((double)st.wait_ns / 1e9) : 0.0,
            (unsigned long long)st.fallbacks, (unsigned long long)st.evictions,
            (double)st.wait_ns / 1e9);
}
