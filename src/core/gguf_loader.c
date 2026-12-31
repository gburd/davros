#include "core/gguf_loader.h"
#include "core/f16.h"
#include "transformer/mamba.h"
#include "transformer/nemotron_h.h"
#include "transformer/inkling2.h"
#include "transformer/rwkv7.h"
#include "transformer/rwkv6.h"
#include "transformer/gemma4.h"
#include "transformer/gemma3n.h"
#include "core/gguf_quant.h"
#include "core/moe_config.h"
#include "core/platform.h"
#include "core/hardware_profile.h"
#include "math/matmul_q4k_x8.h"
#include "math/q8_0_r16.h"
#include "backend/q8_0_r16.h"
#include "backend/to_q8_0.h"
#include "core/gguf_i2s.h"
#include "memory/aligned_alloc.h"
#include "memory/mapped_file.h"
#include "math/rope.h"
#include "core/unpack.h"
#include "transformer/qwen3moe_attention.h"
#include "transformer/qwen35_attention.h"
#include "transformer/qwen4.h"
#include "transformer/qwen4_qsa.h"
#include "transformer/encoder.h"
#include "quant/rht.h"
#include "quant/trellis.h"
#include "transformer/dense_matmul_dispatch.h"
#include "transformer/moe_experts.h"
#include "transformer/moe_ffn.h"
#include "kv_cache/kv_strategy.h"
#include "threading/thread_pool.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <xtc.h>

/* ── Consumed-tensor tracking (2026-11-10) ─────────────────────────────────
 * Every tensor lookup in this file goes through loader_find_tensor(), which
 * marks the tensor as used while weights_from_gguf() runs; afterwards the
 * tensors nobody looked up are reported. shortcut: file-static state, so two
 * loads must not run concurrently (they run one after the other today:
 * primary, then draft / PRM model); move it into a load context if that
 * changes. */
static unsigned char   *g_used;
static const GGUFHeader *g_used_hdr;
/* The bytes of each of g_used_hdr's tensors the load dropped from the
 * resident set (release_converted), while a load whose weights the KV
 * sizer is told of (weights_from_gguf, not deferred) runs; else NULL. */
static size_t *g_released;
/* The weights the load in progress fills (loader_mapped_bytes reads its
 * classifier pointers). */
static const TransformerWeights *g_load_w;

static const GGUFTensor *loader_find_tensor(const GGUFHeader *hdr, const char *name) {
    const GGUFTensor *t = gguf_find_tensor(hdr, name);
    if (t && g_used && hdr == g_used_hdr) g_used[t - hdr->tensors] = 1;
    return t;
}
#define gguf_find_tensor(hdr, name) loader_find_tensor((hdr), (name))

static uint64_t tensor_elems(const GGUFTensor *t) {
    uint64_t n = 1;
    for (uint32_t i = 0; i < t->n_dims; i++) n *= t->dims[i];
    return n;
}

static int tensor_has_data(const GGUFTensor *t) {
    if (t->data) return 1;
    fprintf(stderr, "[gguf_loader] tensor '%s' has no data in the file (truncated?)\n", t->name);
    return 0;
}

/* Shape check: ne0 is the innermost (input) dimension, ne1 the row count
 * (0 for a 1-D tensor). Dimensions past n_dims count as 1, as in ggml. */
static int tensor_shape_ok(const GGUFTensor *t, uint64_t ne0, uint64_t ne1) {
    if (!tensor_has_data(t)) return 0;
    const uint64_t want[4] = { ne0, ne1 ? ne1 : 1, 1, 1 };
    int ok = 1;
    for (int i = 0; i < 4; i++)
        if ((i < (int)t->n_dims ? t->dims[i] : 1) != want[i]) ok = 0;
    if (!ok) {
        fprintf(stderr, "[gguf_loader] tensor '%s' has shape [", t->name);
        for (uint32_t i = 0; i < t->n_dims; i++)
            fprintf(stderr, "%s%llu", i ? ", " : "", (unsigned long long)t->dims[i]);
        if (ne1) fprintf(stderr, "], expected [%llu, %llu]\n",
                         (unsigned long long)ne0, (unsigned long long)ne1);
        else     fprintf(stderr, "], expected [%llu]\n", (unsigned long long)ne0);
    }
    return ok;
}

/* Embedding / output tables: [dim, rows] with at least `rows` rows. The
 * loader reads the first `rows` (vocab_size) rows; files whose table is
 * padded past the vocabulary loaded that way before the shape checks. */
static int tensor_table_ok(const GGUFTensor *t, uint64_t dim, uint64_t rows) {
    if (t->n_dims == 2 && t->dims[0] == dim && t->dims[1] > rows) return tensor_has_data(t);
    return tensor_shape_ok(t, dim, rows);
}

/* Element-count check for tensors whose dimension split varies between
 * converters (norm vectors, conv kernels, stacked experts). */
static int tensor_elems_ok(const GGUFTensor *t, size_t n_elems) {
    if (!tensor_has_data(t)) return 0;
    if (tensor_elems(t) == (uint64_t)n_elems) return 1;
    fprintf(stderr, "[gguf_loader] tensor '%s' has %llu elements, expected %zu\n",
            t->name, (unsigned long long)tensor_elems(t), n_elems);
    return 0;
}

/* Round-to-nearest-even float32 -> bf16 (truncate the low 16 mantissa bits
 * after rounding, not a plain truncation — avoids a small but real one-sided
 * bias across the whole classifier tensor). */
static inline tn_u16 f32_to_bf16_round(float f) {
    tn_u32 bits;
    memcpy(&bits, &f, sizeof(bits));
    /* A NaN stays a (quiet) NaN: the bias would carry some into Inf or 0. */
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return (tn_u16)((bits >> 16) | 0x0040u);
    tn_u32 rounding_bias = ((bits >> 16) & 1u) + 0x7FFFu;
    bits += rounding_bias;
    return (tn_u16)(bits >> 16);
}

/* ── GGUFWeightStore — growable list of heap buffers to free on cleanup ──── */

/* A projection the loader left as GGUF rows for a later repack (the Q8_0
 * 16-row form or the Q4_K x8 form, by t.type): its weight slot and type
 * slot, its layer and shape, and a copy of its tensor (whose pages the
 * repack drops). A copy: the header that holds the tensor is the loader's,
 * and the caller may copy it elsewhere before the realize. */
typedef struct {
    tn_i8 **field;
    int *type;
    GGUFTensor t;
    int layer, n_inner, d_rows, done;
} R16Deferred;

/* A Q4_K expert slab (ffn_gate_exps, ffn_up_exps or ffn_down_exps of one
 * layer) left as GGUF rows for the x8 repack: the layer's expert pointers
 * (n_experts of them, each rows x n_inner, e x stride into the slab), the
 * layer's type slot for them, and a copy of the tensor. Gate and up share
 * the type slot, so the realize repacks a layer's slabs together or not at
 * all (one of gate and up in x8 and the other in rows has no kernel). */
typedef struct {
    tn_i8 **experts;
    int *type;
    GGUFTensor t;
    size_t stride, off;   /* bytes between experts; the first one's offset */
    int layer, n_experts, rows, n_inner, done;
} ExpX8Deferred;

struct GGUFWeightStore {
    void **bufs;
    size_t count;
    size_t cap;
    void **abufs;       /* buffers from tn_aligned_alloc (store_add_aligned) */
    size_t acount, acap;
    R16Deferred *r16;   /* deferred repacks (weights_gguf_set_r16_defer) */
    size_t n_r16, cap_r16;
    ExpX8Deferred *ex8; /* deferred expert repacks, realized with the r16 ones */
    size_t n_ex8, cap_ex8;
    Config r16_cfg;     /* the model, for the realize's KV sizing test */
    MoEConfig r16_mc;
    int track;          /* the load counts its weights for the KV sizer (g_released) */
    int loading;        /* the realize runs inside weights_from_gguf, before the KV sizing */
    double mapped;      /* loader_mapped_bytes at the load's end */
    tn_i64 pub_mapped;  /* told to kv_strategy_add_mapped */
};

static GGUFWeightStore *store_alloc(void) {
    GGUFWeightStore *s = (GGUFWeightStore *)calloc(1, sizeof(GGUFWeightStore));
    if (!s) return NULL;
    s->cap   = 64;
    s->count = 0;
    s->track = g_released != NULL;
    s->bufs  = (void **)malloc(s->cap * sizeof(void *));
    if (!s->bufs) { free(s); return NULL; }
    return s;
}

static int store_add(GGUFWeightStore *s, void *ptr) {
    if (s->count == s->cap) {
        size_t new_cap = s->cap * 2;
        void **nb = (void **)realloc(s->bufs, new_cap * sizeof(void *));
        if (!nb) return -1;
        s->bufs = nb;
        s->cap  = new_cap;
    }
    s->bufs[s->count++] = ptr;
    return 0;
}

/* Records a buffer from tn_aligned_alloc: weights_free_gguf frees these with
 * tn_aligned_free, which only POSIX lets free() stand in for. */
static int store_add_aligned(GGUFWeightStore *s, void *ptr) {
    if (s->acount == s->acap) {
        size_t new_cap = s->acap ? s->acap * 2 : 64;
        void **nb = (void **)realloc(s->abufs, new_cap * sizeof(void *));
        if (!nb) return -1;
        s->abufs = nb;
        s->acap = new_cap;
    }
    s->abufs[s->acount++] = ptr;
    return 0;
}

/* Adds n bytes from p to the released count of the tensor of the load in
 * progress that holds p (a fused tensor's view lands in its tensor). */
static void note_released(const void *p, size_t n) {
    if (!g_released || !g_used_hdr) return;
    const char *c = (const char *)p;
    for (uint64_t i = 0; i < g_used_hdr->n_tensors; i++) {
        const GGUFTensor *t = &g_used_hdr->tensors[i];
        const char *d = (const char *)t->data;
        if (!d || c < d || c >= d + t->size_bytes) continue;
        const size_t left = (size_t)(d + t->size_bytes - c);
        g_released[i] += n < left ? n : left;
        return;
    }
}

/* Drops the resident pages of t's data once the loader has converted it
 * into a buffer of its own (memory/mapped_file.h). A buffer a Hugging Face
 * SrcModel owns (t->owned) is left as it is: its pages would read back as
 * zeros, not refault from a file. */
static void release_converted(const GGUFTensor *t) {
    if (t->owned) return;
    mapped_file_release(t->data, t->size_bytes);
    note_released(t->data, t->size_bytes);
}

/* The bytes of the load's mapped file tensors the forward pass reads for
 * each token: every tensor the load looked up and did not release, routed
 * experts at their top-k share (a token reads k of n), and a token table at
 * none (a row a token) unless the pass reads it whole as the classifier.
 * MemAvailable counts these pages free, though the KV cache can only take
 * their room by evicting them (5-161). A tensor read whole keeps the OS's
 * read granule around each of its ends resident too (mapped_file_granule:
 * 2 MiB on Linux), so whole tensors count as the granules they touch, each
 * granule once (row 5-177: Gemma 4 31B's x8 load read 3905 MiB, held 4255,
 * and counts 4400); a partly released tensor counts the bytes it keeps. */
static double loader_mapped_bytes(const MoEConfig *mc) {
    const GGUFHeader *h = g_used_hdr;
    if (!h || !g_used || !g_released) return 0.0;
    const double share = mc && mc->num_experts > 0 && mc->num_experts_per_tok > 0
                             ? (double)mc->num_experts_per_tok / (double)mc->num_experts
                             : 1.0;
    const void *cls = g_load_w ? g_load_w->wcls_raw : NULL;
    const void *q35_cls = g_load_w ? g_load_w->q35_output_raw : NULL;
    /* One bit per granule of the file that maps the data region, by file
     * offset (the OS aligns its granules to the file, not to addresses);
     * file_base is the address of the file's first byte. A region in no
     * known mapping (a test's buffer, a platform with no table) counts
     * bytes, unrounded. */
    const uintptr_t g = (uintptr_t)mapped_file_granule();
    const long long region_off = mapped_file_offset(h->data_region);
    const uintptr_t file_base =
        (uintptr_t)h->data_region - (uintptr_t)(region_off > 0 ? region_off : 0);
    const uintptr_t end = (uintptr_t)h->data_region + h->data_region_size;
    const size_t n_gr = (size_t)((end - file_base + g - 1) / g);
    unsigned char *seen = region_off >= 0 ? (unsigned char *)calloc(n_gr / 8 + 1, 1) : NULL;
    double sum = 0.0;
    for (uint64_t i = 0; i < h->n_tensors; i++) {
        const GGUFTensor *t = &h->tensors[i];
        if (!g_used[i] || !t->data || t->owned || g_released[i] >= t->size_bytes) continue;
        const double b = (double)(t->size_bytes - g_released[i]);
        const size_t len = strlen(t->name);
        if (strstr(t->name, "_exps.")) {
            sum += b * share;
            continue;
        }
        if (len >= 17 && strcmp(t->name + len - 17, "token_embd.weight") == 0 &&
            t->data != cls && t->data != q35_cls)
            continue;
        const uintptr_t p = (uintptr_t)t->data;
        /* A split GGUF's later shards are other mappings: their tensors
         * count their bytes, unrounded. */
        if (g_released[i] > 0 || !seen || p < (uintptr_t)h->data_region ||
            p + t->size_bytes > end) {
            sum += b;
            continue;
        }
        const size_t g0 = (size_t)((p - file_base) / g);
        const size_t g1 = (size_t)((p + t->size_bytes - 1 - file_base) / g);
        for (size_t k = g0; k <= g1; k++) {
            if (seen[k / 8] & (1u << (k % 8))) continue;
            seen[k / 8] |= (unsigned char)(1u << (k % 8));
            sum += (double)g;
        }
    }
    free(seen);
    return sum;
}

/* Tells the KV sizer this store's mapped bytes (s->mapped), once. */
static void store_publish(GGUFWeightStore *s) {
    s->pub_mapped = (tn_i64)s->mapped;
    kv_strategy_add_mapped(s->pub_mapped);
}

void weights_free_gguf(GGUFWeightStore *s) {
    if (!s) return;
    if (s->pub_mapped) kv_strategy_add_mapped(-s->pub_mapped);
    for (size_t i = 0; i < s->count; i++) free(s->bufs[i]);
    free(s->bufs);
    for (size_t i = 0; i < s->acount; i++) tn_aligned_free(s->abufs[i]);
    free(s->abufs);
    free(s->r16);
    free(s->ex8);
    free(s);
}

/* ── The Q8_0 16-row form (WEIGHT_TYPE_Q8_0_R16) ─────────────────────────────
 *
 * The repack turns a projection's file pages (reclaimable, shared between
 * processes on one file) into an anonymous copy only swap can evict. So the
 * loader records each eligible projection (r16_defer) and repacks a layer
 * range only once it knows the CPU runs it (weights_gguf_r16_realize: at
 * the end of the load, or after device_setup under --device) and only when
 * both hold: the mapping was read in at open and fits (mapped_file_
 * resident(), so not --expert-stream's lazy mapping nor a model larger than
 * the room), and the range's 16-row copies fit in R16_ROOM_SHARE of the
 * memory the process may still take, counting reclaimable file pages as
 * free (tn_get_free_ram; DAVROS_TEST_FREE_RAM stands in for it in tests).
 * The rest of the room is left for the KV cache and scratch, sized after
 * the load (2026-12-02, review w8-cpuk-2 F1: with only the first test, a
 * no-swap cgroup at 1.07x-1.13x a SmolLM2-1.7B Q8_0 file OOM-killed the
 * load that GGUF rows survive). And the copies must not cut that KV
 * sizing past what ex8_kv_ok allows, the rule the x8 experts share: the
 * sizing after the load reads the free memory the copies take and the
 * file pages they drop, so a 9-10 GB cgroup for SmolLM2-1.7B Q8_0 that
 * would go from 8192 tokens to a 1024-token window keeps GGUF rows
 * (review w8-cpuk-3 F1), while a change of the sizing tier alone does
 * not. */
static int g_r16_defer;

void weights_gguf_set_r16_defer(int on) { g_r16_defer = on ? 1 : 0; }

#define R16_ROOM_SHARE 0.8

static int r16_wanted(void) { return tn_q8_0_r16_wanted() && mapped_file_resident(); }

/* The memory the process may still take; -1 unknown. */
static long long r16_room(void) {
    const char *fake = getenv("DAVROS_TEST_FREE_RAM");
    return fake && *fake ? atoll(fake) : (long long)tn_get_free_ram();
}

/* Repacks one Q8_0 projection into the 16-row form and drops its tensor's
 * pages. TN_ERR_OOM leaves the slot as it was. */
static TernaryError r16_repack(GGUFWeightStore *store, tn_i8 **field, int *type,
                               const GGUFTensor *t, int n_inner, int d_rows) {
    const size_t rb = dv_q8_0_r16_bytes(n_inner, d_rows);
    uint8_t *r16 = (uint8_t *)tn_aligned_alloc(rb, TN_SIMD_ALIGN);
    if (!r16) return TN_ERR_OOM;
    dv_q8_0_pack_r16(r16, (const unsigned char *)t->data, n_inner, d_rows);
    if (store_add_aligned(store, r16) != 0) { tn_aligned_free(r16); return TN_ERR_OOM; }
    release_converted(t);
    *field = (tn_i8 *)r16;
    *type = WEIGHT_TYPE_Q8_0_R16;
    return TN_OK;
}

/* The bytes of a Q4_K projection's x8 form: one TnQ4KX8Block per 8 rows
 * and 256 columns. */
static size_t x8_bytes(int n_inner, int d_rows) {
    return (size_t)(d_rows / 8) * (size_t)(n_inner / 256) * sizeof(TnQ4KX8Block);
}

/* Repacks one Q4_K projection into the x8 form (matmul_q4k_x8.c) and drops
 * its tensor's pages, as r16_repack does. */
static TernaryError x8_repack(GGUFWeightStore *store, tn_i8 **field, int *type,
                              const GGUFTensor *t, int n_inner, int d_rows) {
    const int n_blocks = n_inner / 256, groups = d_rows / 8;
    const size_t row_bytes = (size_t)n_blocks * 144;
    TnQ4KX8Block *x8 = (TnQ4KX8Block *)malloc(x8_bytes(n_inner, d_rows));
    if (!x8) return TN_ERR_OOM;
    for (int g = 0; g < groups; g++) {
        const uint8_t *rows[8];
        for (int i = 0; i < 8; i++)
            rows[i] = (const uint8_t *)t->data + (size_t)(g * 8 + i) * row_bytes;
        tn_q4k_repack_x8(x8 + (size_t)g * (size_t)n_blocks, rows, n_blocks);
    }
    if (store_add(store, x8) != 0) { free(x8); return TN_ERR_OOM; }
    release_converted(t);
    *field = (tn_i8 *)x8;
    *type = WEIGHT_TYPE_Q4K_X8;
    return TN_OK;
}

/* Records a projection for weights_gguf_r16_realize (the slot stays GGUF
 * rows meanwhile). */
static TernaryError r16_defer(GGUFWeightStore *s, tn_i8 **field, int *type, const GGUFTensor *t,
                              int layer, int n_inner, int d_rows) {
    if (s->n_r16 == s->cap_r16) {
        size_t cap = s->cap_r16 ? 2 * s->cap_r16 : 64;
        R16Deferred *n = (R16Deferred *)realloc(s->r16, cap * sizeof(*n));
        if (!n) return TN_ERR_OOM;
        s->r16 = n;
        s->cap_r16 = cap;
    }
    s->r16[s->n_r16++] = (R16Deferred){ field, type, *t, layer, n_inner, d_rows, 0 };
    return TN_OK;
}

/* Records a Q4_K expert slab for the x8 repack (ExpX8Deferred). */
static TernaryError ex8_defer(GGUFWeightStore *s, const ExpX8Deferred *d) {
    if (s->n_ex8 == s->cap_ex8) {
        size_t cap = s->cap_ex8 ? 2 * s->cap_ex8 : 64;
        ExpX8Deferred *n = (ExpX8Deferred *)realloc(s->ex8, cap * sizeof(*n));
        if (!n) return TN_ERR_OOM;
        s->ex8 = n;
        s->cap_ex8 = cap;
    }
    s->ex8[s->n_ex8++] = *d;
    return TN_OK;
}

/* Repacks one expert slab into the x8 form, expert by expert into one
 * buffer, points the layer's expert pointers at the copies and drops the
 * slab's pages. The type slot is the caller's to set. TN_ERR_OOM leaves
 * the pointers as they were. The 8-row groups are cut on tp (NULL: on
 * this thread), each group's bytes the same either way. */
typedef struct {
    const ExpX8Deferred *d;
    TnQ4KX8Block *x8;
} Ex8RepackJob;

static void ex8_repack_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const Ex8RepackJob *j = (const Ex8RepackJob *)arg;
    const ExpX8Deferred *d = j->d;
    const int nb = d->n_inner / 256, groups = d->rows / 8;
    const size_t per = x8_bytes(d->n_inner, d->rows), row_b = (size_t)nb * 144;
    for (int i = start; i < end; i++) {
        const int e = i / groups, g = i % groups;
        const uint8_t *src = (const uint8_t *)d->t.data + d->off + (size_t)e * d->stride;
        TnQ4KX8Block *dst = (TnQ4KX8Block *)((uint8_t *)j->x8 + (size_t)e * per);
        const uint8_t *rows[8];
        for (int r = 0; r < 8; r++) rows[r] = src + (size_t)(g * 8 + r) * row_b;
        tn_q4k_repack_x8(dst + (size_t)g * (size_t)nb, rows, nb);
    }
}

static TernaryError ex8_repack(GGUFWeightStore *store, ExpX8Deferred *d, ThreadPool *tp) {
    const size_t per = x8_bytes(d->n_inner, d->rows);
    TnQ4KX8Block *x8 = (TnQ4KX8Block *)tn_aligned_alloc(per * (size_t)d->n_experts,
                                                        TN_SIMD_ALIGN);
    if (!x8) return TN_ERR_OOM;
    Ex8RepackJob j = { d, x8 };
    threadpool_dispatch_chunked(tp, ex8_repack_task, &j, d->n_experts * (d->rows / 8), 0);
    if (store_add_aligned(store, x8) != 0) { tn_aligned_free(x8); return TN_ERR_OOM; }
    for (int e = 0; e < d->n_experts; e++) d->experts[e] = (tn_i8 *)x8 + (size_t)e * per;
    d->done = 1;
    return TN_OK;
}

/* Points a repacked slab's experts back at the file's rows (whose pages
 * refault from the mapping): the other slab of its type slot failed. */
static void ex8_undo(ExpX8Deferred *d) {
    for (int e = 0; e < d->n_experts; e++)
        d->experts[e] = (tn_i8 *)d->t.data + d->off + (size_t)e * d->stride;
    d->done = 0;
}

/* The bytes of the x8 copies of layers [l0, l1)'s deferred expert slabs,
 * and in *freed the part of the file's slabs they replace that
 * loader_mapped_bytes counts (a token reads k of n experts). */
static double ex8_need(const GGUFWeightStore *s, int l0, int l1, double *freed) {
    const MoEConfig *mc = &s->r16_mc;
    const double share = mc->num_experts > 0 && mc->num_experts_per_tok > 0
                             ? (double)mc->num_experts_per_tok / (double)mc->num_experts
                             : 1.0;
    double need = 0.0, slabs = 0.0;
    for (size_t i = 0; i < s->n_ex8; i++) {
        const ExpX8Deferred *d = &s->ex8[i];
        if (!d->done && d->layer >= l0 && d->layer < l1) {
            need += (double)x8_bytes(d->n_inner, d->rows) * d->n_experts;
            slabs += (double)d->t.size_bytes;
        }
    }
    *freed = share * slabs;
    return need;
}

/* The least context, or pool, a repack's copies may leave where the KV
 * sizer bounds it by RAM rather than by the trained length or an ask (rule
 * 3 of ex8_kv_ok): such a context of hundreds of thousands of tokens is a
 * ceiling no request reaches, and the copies make every prompt 1.2-1.4x
 * faster (the x8 experts, row 5-255) or decode 1.3x (the 16-row form),
 * but a cut below this, or below half the context without the copies, is
 * one a user would notice. */
#define EX8_CTX_FLOOR 32768

/* What the KV sizer gives after the load from free_ram and mapped bytes:
 * the context, and the positions the server's pool takes for
 * kv_strategy_slots() requests (start_parallel: the budget, at least one
 * context and at most one per slot). */
typedef struct {
    KVStrategyResult r;
    long long pool;
} Ex8Kv;

static Ex8Kv ex8_kv_at(const GGUFWeightStore *s, long long free_ram, long long mapped) {
    Ex8Kv k;
    k.r = select_kv_strategy_w(&s->r16_cfg, free_ram, mapped, &s->r16_mc);
    const long long ctx = k.r.max_seq_len, all = ctx * kv_strategy_slots();
    const long long b = kv_strategy_budget_tokens_w(&s->r16_cfg, &s->r16_mc, free_ram, mapped);
    k.pool = b < ctx ? ctx : b > all ? all : b;
    return k;
}

/* NULL when the copies may leave `with` positions of one request's
 * context that has `without` without them, `ask` asked (--ctx-size when
 * `asked`, else the trained context); else why not. */
static const char *ex8_ctx_why(long long without, long long with, long long ask, int asked) {
    if (with >= without) return NULL;
    if (asked) return "the --ctx-size asked would be cut";
    if (without >= ask) return "the trained context would no longer fit";
    const long long least = without / 2 > EX8_CTX_FLOOR ? without / 2 : EX8_CTX_FLOOR;
    return with >= least ? NULL : "the cut falls below the floor";
}

/* The same for the pool a server's slots share: a budget, not a promise
 * of a whole context each (master sizes Qwen3-30B-A3B's 16 slots at 74656
 * positions in 24 GB), whose cut shows only as preemption when long
 * requests overlap. Only an explicit capacity ask (--ctx-size C and
 * --parallel N, `asked`) is kept whole: N x C where the rows' pool held
 * it. Otherwise the pool keeps half of itself; it never holds less than
 * one request's context (ex8_kv_at, as start_parallel). */
static const char *ex8_pool_why(long long without, long long with, long long ask, int asked) {
    if (with >= without) return NULL;
    if (asked && without >= ask) return "the --ctx-size x --parallel asked would no longer fit";
    return with >= without / 2 ? NULL : "the pool would fall below half";
}

/* The names a repack's [GGUF] lines give: the weights and their form. */
typedef struct {
    const char *what, *form;
} RepackName;

/* Whether a repack's copies (need bytes) may change the KV sizing that
 * follows the load, which reads the free memory the copies take and the
 * mapped bytes they release (freed: what dropping their file pages takes
 * off loader_mapped_bytes inside a load), and prints the [GGUF] line when
 * they cut it or are refused. The x8 experts (ex8_realize) and the 16-row
 * form (weights_gguf_r16_realize) share the rule:
 * - a request's context: never a cut of an explicit --ctx-size, nor of
 *   the trained context where it fits without the copies (so a sliding
 *   tier's 1024 tokens never replaces a whole context: Qwen3-30B-A3B in a
 *   21 GB cgroup went from 40960 to 1024); a context the sizer bounds by
 *   RAM with and without the copies keeps max(EX8_CTX_FLOOR, half of it);
 * - the --parallel pool: ex8_pool_why.
 * A change of the sizing tier alone is no reason: Full F32 and Quantized
 * I8 give the same context (kv_select), and the cache's storage is
 * --kv-type's whatever the tier.
 * A deferred realize (a --device load's CPU part) comes after its KV was
 * sized from the rows, so there the copies may change nothing.
 * shortcut: a served model's own ask (its ctx_size) and the other models'
 * KV (served_ctx) are not seen here, only --ctx-size and the trained
 * context, and an --isolate-engine CPU child realizes inside its load as a
 * CPU-only process does; pass them in if a repack there bites. */
static int ex8_kv_ok(const GGUFWeightStore *s, long long room, double need, double freed,
                     const RepackName *nm) {
    /* Inside a tracked load this model's bytes are not published yet. */
    const long long mine = s->loading ? (long long)loader_mapped_bytes(&s->r16_mc) : 0;
    const long long mapped = (long long)kv_strategy_mapped() + mine;
    const Ex8Kv a = ex8_kv_at(s, room, mapped);
    const Ex8Kv b = ex8_kv_at(s, room - (long long)need,
                              mapped - (mine > 0 ? (long long)freed : 0));
    const int given = kv_strategy_ctx_size(), trained = s->r16_cfg.seq_len;
    const long long ask = given > 0 && given < trained ? given : trained;
    const int n = kv_strategy_slots();
    const char *why = NULL;
    if (!s->loading && (b.r.max_seq_len < a.r.max_seq_len || b.pool < a.pool))
        why = "the KV cache was sized before the copies";
    else why = ex8_ctx_why(a.r.max_seq_len, b.r.max_seq_len, ask, given > 0);
    if (!why) why = ex8_pool_why(a.pool, b.pool, ask * n, given > 0 && n > 1);
    if (why) {
        printf("[GGUF] %s: GGUF rows kept: the %s's %.2f GB would take the KV cache from %s, "
               "%d tokens (pool %lld) to %s, %d (pool %lld): %s\n", nm->what, nm->form,
               need / 1e9, kv_strategy_name(a.r.strategy), a.r.max_seq_len, a.pool,
               kv_strategy_name(b.r.strategy), b.r.max_seq_len, b.pool, why);
        return 0;
    }
    if (b.r.max_seq_len < a.r.max_seq_len || b.pool < a.pool || a.r.strategy != b.r.strategy)
        printf("[GGUF] %s: %s: max context %d -> %d tokens, pool %lld -> %lld, sizing tier "
               "%s -> %s: kept\n", nm->what, nm->form, a.r.max_seq_len, b.r.max_seq_len,
               a.pool, b.pool, kv_strategy_name(a.r.strategy),
               kv_strategy_name(b.r.strategy));
    return 1;
}

/* The x8 form of layers [l0, l1)'s Q4_K expert slabs (row 5-255), on the
 * CPU's layers as the 16-row form (weights_gguf_r16_realize): gate, up and
 * down of a layer that is all Q4_K and repackable, or nothing of it. Each
 * slab's file pages are dropped as its copy is made, so the resident set
 * holds one slab twice at most. Where the release keeps the pages (macOS:
 * mapped_file_release_drops) the process holds the slabs' file
 * pages and the copies until the system trims the file's, and the KV rule
 * is told that nothing is given back. Returns the slabs repacked. */
static int ex8_realize(GGUFWeightStore *s, int l0, int l1, long long room) {
    double freed = 0.0;
    const double need = ex8_need(s, l0, l1, &freed);
    if (!mapped_file_release_drops()) freed = 0.0;
    if (need == 0.0) return 0;
    if (room < 0 || need > R16_ROOM_SHARE * (double)room) {
        printf("[GGUF] Q4_K experts: GGUF rows kept: the x8 form needs %.2f GB, more than %.0f%% "
               "of the %.2f GB the process may take\n", need / 1e9, R16_ROOM_SHARE * 100.0,
               room < 0 ? 0.0 : (double)room / 1e9);
        return 0;
    }
    static const RepackName nm = { "Q4_K experts", "x8 form" };
    if (!ex8_kv_ok(s, room, need, freed, &nm)) return 0;
    const long long t0 = (long long)xtc_clock_mono();
    /* The repack is a load-time copy no forward pass is waiting on, so it
     * takes every CPU the process may use (a NULL pool: this thread). */
    ThreadPool *tp = xtc_ncpus() > 1 ? threadpool_create(xtc_ncpus()) : NULL;
    /* A type slot's slabs (a layer's gate and up, or its down) are recorded
     * next to each other and change type together: all repacked, or none. */
    int done = 0;
    for (size_t i = 0; i < s->n_ex8;) {
        size_t j = i + 1;
        while (j < s->n_ex8 && s->ex8[j].type == s->ex8[i].type) j++;
        ExpX8Deferred *d = &s->ex8[i];
        if (d->done || d->layer < l0 || d->layer >= l1) { i = j; continue; }
        size_t k = i;
        while (k < j && ex8_repack(s, &s->ex8[k], tp) == TN_OK) k++;
        if (k < j) {
            while (k-- > i) ex8_undo(&s->ex8[k]);
            break;
        }
        for (k = i; k < j; k++) release_converted(&s->ex8[k].t);
        *d->type = TN_MOE_TYPE_Q4K_X8;
        done += (int)(j - i);
        i = j;
    }
    if (tp) threadpool_destroy(tp);
    if (done)
        printf("[GGUF] Q4_K experts: %d slabs (%.2f GB) repacked for the x8 kernels in %.1f s\n",
               done, need / 1e9, (double)((long long)xtc_clock_mono() - t0) * 1e-9);
    return done;
}

/* What dropping the file pages of layers [l0, l1)'s deferred Q8_0
 * projections takes off loader_mapped_bytes inside a tracked load, 0
 * outside one. Measured rather than summed: dense tensors count as the
 * granules they touch, and a granule a kept tensor shares (a norm between
 * two projections) stays counted. Out of memory it gives 0, which predicts
 * the larger cut. */
static double r16_freed(const GGUFWeightStore *s, int l0, int l1) {
    if (!s->loading || !g_released || !g_used_hdr || !mapped_file_release_drops()) return 0.0;
    const size_t n = (size_t)(g_used_hdr->n_tensors ? g_used_hdr->n_tensors : 1);
    size_t *was = (size_t *)malloc(n * sizeof(size_t));
    if (!was) return 0.0;
    memcpy(was, g_released, n * sizeof(size_t));
    const double before = loader_mapped_bytes(&s->r16_mc);
    for (size_t i = 0; i < s->n_r16; i++) {
        const R16Deferred *r = &s->r16[i];
        if (r->t.type == GGUF_TYPE_Q8_0 && !r->done && r->layer >= l0 && r->layer < l1)
            note_released(r->t.data, r->t.size_bytes);
    }
    const double after = loader_mapped_bytes(&s->r16_mc);
    memcpy(g_released, was, n * sizeof(size_t));
    free(was);
    return before - after;
}

int weights_gguf_r16_realize(GGUFWeightStore *s, int l0, int l1) {
    /* The expert slabs first (where the x8 kernels run: they were recorded
     * only there); each repack under the KV rule of ex8_kv_ok. */
    if (s && s->n_ex8 && mapped_file_resident()) (void)ex8_realize(s, l0, l1, r16_room());
    if (!s || !r16_wanted()) return 0;
    double need = 0.0;
    for (size_t i = 0; i < s->n_r16; i++) {
        const R16Deferred *r = &s->r16[i];
        if (r->t.type == GGUF_TYPE_Q8_0 && !r->done && r->layer >= l0 && r->layer < l1)
            need += (double)dv_q8_0_r16_bytes(r->n_inner, r->d_rows);
    }
    if (need == 0.0) return 0;
    const long long room = r16_room();
    if (room < 0 || need > R16_ROOM_SHARE * (double)room) {
        printf("[GGUF] Q8_0: GGUF rows kept: the 16-row form needs %.2f GB, more than %.0f%% "
               "of the %.2f GB the process may take\n", need / 1e9, R16_ROOM_SHARE * 100.0,
               room < 0 ? 0.0 : (double)room / 1e9);
        return 0;
    }
    static const RepackName nm = { "Q8_0", "16-row form" };
    if (!ex8_kv_ok(s, room, need, r16_freed(s, l0, l1), &nm)) return 0;
    int done = 0;
    for (size_t i = 0; i < s->n_r16; i++) {
        R16Deferred *r = &s->r16[i];
        if (r->t.type != GGUF_TYPE_Q8_0 || r->done || r->layer < l0 || r->layer >= l1) continue;
        if (r16_repack(s, r->field, r->type, &r->t, r->n_inner, r->d_rows) != TN_OK) break;
        r->done = 1;
        done++;
    }
    if (done) printf("[GGUF] Q8_0: %d projections repacked for the AVX-512 VNNI kernels\n", done);
    return done;
}

/* The Q4_K x8 form, at the end of the load (2026-12-06, row 5-149): each
 * repacked projection's file pages are dropped as its copy is made, so
 * the resident set is the file's other tensors plus the copies, never
 * both (on macOS both, until the system trims the file's pages:
 * mapped_file_release keeps them there). The peak at any moment is
 * one projection of both, and the copies
 * must fit in R16_ROOM_SHARE of the room as the 16-row form's do; past it
 * every projection stays GGUF rows (the row kernel reads them as they
 * are). Unlike the 16-row form, x8 runs where master always ran it: no
 * KV-context test, since a context the sizer gives the rows path counts
 * the rows' own resident file pages as free room. */
static int x8_realize(GGUFWeightStore *s) {
    double need = 0.0;
    for (size_t i = 0; i < s->n_r16; i++)
        if (s->r16[i].t.type == GGUF_TYPE_Q4_K && !s->r16[i].done)
            need += (double)x8_bytes(s->r16[i].n_inner, s->r16[i].d_rows);
    if (need == 0.0) return 0;
    const long long room = r16_room();
    if (room >= 0 && need > R16_ROOM_SHARE * (double)room) {
        printf("[GGUF] Q4_K: GGUF rows kept: the x8 form needs %.2f GB, more than %.0f%% of "
               "the %.2f GB the process may take\n", need / 1e9, R16_ROOM_SHARE * 100.0,
               (double)room / 1e9);
        return 0;
    }
    int done = 0;
    for (size_t i = 0; i < s->n_r16; i++) {
        R16Deferred *r = &s->r16[i];
        if (r->t.type != GGUF_TYPE_Q4_K || r->done) continue;
        if (x8_repack(s, r->field, r->type, &r->t, r->n_inner, r->d_rows) != TN_OK) break;
        r->done = 1;
        done++;
    }
    return done;
}

/* ── Dequantization helpers ───────────────────────────────────────────────── */

static inline float f16_to_f32(uint16_t h) { return tn_f16_to_f32(h); }   /* core/f16.h */

/* Allocate a float32 buffer (n_elems floats), fill it from the first n_elems
 * elements of the tensor, add to store. The caller has checked the tensor
 * holds at least that many. Returns NULL and prints a message for
 * unsupported types. */
static float *tensor_decode_f32(const GGUFTensor *t, size_t n_elems,
                                GGUFWeightStore *store) {
    float *buf = (float *)malloc(n_elems * sizeof(float));
    if (!buf) return NULL;

    switch (t->type) {
    case GGUF_TYPE_F32:
        memcpy(buf, t->data, n_elems * sizeof(float));
        break;
    case GGUF_TYPE_F16: {
        const uint16_t *s = (const uint16_t *)t->data;
        for (size_t i = 0; i < n_elems; i++) buf[i] = f16_to_f32(s[i]);
        break;
    }
    case GGUF_TYPE_BF16:
        gguf_dequant_bf16(buf, t->data, n_elems);
        break;
    case GGUF_TYPE_Q8_0:
        gguf_dequant_q8_0(buf, t->data, n_elems);
        break;
    case GGUF_TYPE_Q4_K:
        gguf_dequant_q4_k(buf, t->data, n_elems);
        break;
    case GGUF_TYPE_Q4_0:
        gguf_dequant_q4_0(buf, t->data, n_elems);
        break;
    case GGUF_TYPE_Q5_0:
        gguf_dequant_q5_0(buf, t->data, n_elems);
        break;
    case GGUF_TYPE_Q5_1:
        gguf_dequant_q5_1(buf, t->data, n_elems);
        break;
    case GGUF_TYPE_Q5_K:
        gguf_dequant_q5_k(buf, t->data, n_elems);
        break;
    case GGUF_TYPE_Q6_K:
        gguf_dequant_q6_k(buf, t->data, n_elems);
        break;
    case GGUF_TYPE_Q2_K:
        gguf_dequant_q2_k(buf, t->data, n_elems);
        break;
    case GGUF_TYPE_Q3_K:
        gguf_dequant_q3_k(buf, t->data, n_elems);
        break;
    case GGUF_TYPE_IQ4_NL:
        gguf_dequant_iq4_nl(buf, t->data, n_elems);
        break;
    case GGUF_TYPE_Q2_0:
        if (t->q2_0_group == 64) gguf_dequant_q2_0_g64(buf, t->data, n_elems);
        else                     gguf_dequant_q2_0(buf, t->data, n_elems);
        break;
    case GGUF_TYPE_Q4_1:
        gguf_dequant_q4_1(buf, t->data, n_elems);
        break;
    case GGUF_TYPE_Q8_1:
        gguf_dequant_q8_1(buf, t->data, n_elems);
        break;
    case GGUF_TYPE_Q8_K:
        gguf_dequant_q8_k(buf, t->data, n_elems);
        break;
    case GGUF_TYPE_IQ4_XS:
        gguf_dequant_iq4_xs(buf, t->data, n_elems);
        break;
    case GGUF_TYPE_IQ2_XXS:
        gguf_dequant_iq2_xxs(buf, t->data, n_elems);
        break;
    case GGUF_TYPE_IQ2_XS:
        gguf_dequant_iq2_xs(buf, t->data, n_elems);
        break;
    case GGUF_TYPE_IQ2_S:
        gguf_dequant_iq2_s(buf, t->data, n_elems);
        break;
    case GGUF_TYPE_IQ3_XXS:
        gguf_dequant_iq3_xxs(buf, t->data, n_elems);
        break;
    case GGUF_TYPE_IQ3_S:
        gguf_dequant_iq3_s(buf, t->data, n_elems);
        break;
    case GGUF_TYPE_IQ1_S:
        gguf_dequant_iq1_s(buf, t->data, n_elems);
        break;
    case GGUF_TYPE_IQ1_M:
        gguf_dequant_iq1_m(buf, t->data, n_elems);
        break;
    case GGUF_TYPE_TQ1_0:
        gguf_dequant_tq1_0(buf, t->data, n_elems);
        break;
    default:
        fprintf(stderr,
            "[gguf_loader] unsupported quant type %d ('%s') for tensor '%s'\n"
            "[gguf_loader] Supported: F32, F16, BF16, Q8_0, Q4_K, Q4_0, Q5_0, Q5_1, Q5_K, Q6_K, Q2_K, Q3_K, IQ4_NL\n"
            "[gguf_loader] Convert with: llama-quantize model.gguf out.gguf Q4_K_S\n",
            (int)t->type, gguf_type_name(t->type), t->name);
        free(buf);
        return NULL;
    }

    if (store_add(store, buf) != 0) { free(buf); return NULL; }
    /* The forward pass reads the copy, not the tensor's pages. */
    note_released(t->data, t->size_bytes);
    return buf;
}

/* tensor_decode_f32() of a tensor that has exactly n_elems elements. */
static float *tensor_to_f32(const GGUFTensor *t, size_t n_elems,
                              GGUFWeightStore *store) {
    if (!tensor_elems_ok(t, n_elems)) return NULL;
    return tensor_decode_f32(t, n_elems, store);
}

/* ── Norm-weight helper: F32 → zero-copy; F16/BF16 → dequant into store ─── */

static float *norm_to_f32(const GGUFHeader *hdr, const char *name,
                            size_t n_elems, GGUFWeightStore *store) {
    const GGUFTensor *t = gguf_find_tensor(hdr, name);
    if (!t) {
        fprintf(stderr, "[gguf_loader] missing norm tensor '%s'\n", name);
        return NULL;
    }
    if (!tensor_elems_ok(t, n_elems)) return NULL;
    if (t->type == GGUF_TYPE_F32) {
        return (float *)t->data; /* zero-copy from mmap */
    }
    return tensor_to_f32(t, n_elems, store);
}

/* An F32 tensor of exactly n values, zero-copy (NULL with a message when
 * missing or not that). */
static float *f32_exact(const GGUFHeader *hdr, const char *name, size_t n) {
    const GGUFTensor *t = gguf_find_tensor(hdr, name);
    if (!t) { fprintf(stderr, "[gguf_loader] missing tensor '%s'\n", name); return NULL; }
    if (t->type != GGUF_TYPE_F32 || !tensor_elems_ok(t, n)) {
        fprintf(stderr, "[gguf_loader] '%s' must be %zu F32 values\n", name, n);
        return NULL;
    }
    return (float *)t->data;
}

/* ── Architecture allow-list (2026-11-10) ─────────────────────────────────
 * Only architectures with a loader and a forward path that match the model
 * are accepted; anything else used to run the generic dense path whenever
 * the tensor names matched, and produced wrong text. Sources: the special
 * loaders below (deepseek2, mamba, qwen35, qwen3moe), the generic path's
 * Qwen2 biases and Qwen3 QK-norm, the BitNet ReLU² branch, and the README
 * model table (llama: SmolLM2, Falcon3-1.58bit I2_S). */
static const char *const k_supported_archs[] = {
    "llama", "llama4", "qwen2", "qwen2moe", "qwen3", "qwen3moe", "qwen35", "qwen35moe", "qwen3next",
    "qwen4exp",
    "deepseek2", "mamba", "mamba2", "granitehybrid", "falcon-h1", "jamba", "lfm2", "lfm2moe",
    "zamba2",
    "rwkv6", "rwkv7",
    "nemotron_h_moe", "gemma", "gemma2", "gemma3", "gemma3n", "gemma4", "phi2", "phi3", "phimoe",
    "gpt-oss",
    "smollm3", "starcoder2", "granite", "granitemoe", "olmo2", "olmoe", "minimax-m2", "falcon",
    "command-r", "cohere2", "inkling2_loop", "dflash",
    "bert", "nomic-bert", "modern-bert", "neo-bert", "eurobert", "bitnet*", NULL
};

/* Families whose names the generic path would accept but whose models it
 * runs wrong; refused with the reason (research report §1.1). */
static const struct { const char *prefix; const char *why; } k_refused_archs[] = {
    { "gemma", "only the Gemma 1, 2, 3, 3n and 4 text architectures (gemma, gemma2, gemma3, "
               "gemma3n, gemma4) are implemented" },
    { "phi",   "only Phi-2, Phi-3/3.5/4 and Phi-3.5-MoE (phi2, phi3, phimoe) are implemented" },
    { NULL, NULL }
};

/* The hybrid stack of transformer/nemotron_h.h: Nemotron-H (Mamba-2,
 * attention and latent MoE layers), Mamba-2 alone (every layer a Mamba-2
 * mixer, llama.cpp mamba.cpp's LLM_ARCH_MAMBA2), Granite-4.0-H
 * (granitehybrid: a Mamba-2 or attention mixer, then a dense FFN),
 * Falcon-H1 (falcon-h1: both mixers in parallel, then a dense FFN) and
 * Jamba (jamba: a Mamba-1 or attention mixer, then a dense FFN) and LFM2
 * (lfm2: a short convolution or attention, then a dense FFN) and Zamba2
 * (zamba2: Mamba-2 layers, some after a shared transformer block) and
 * Inkling 2 (inkling2_loop, transformer/inkling2.h: its own layers, the
 * stack's state and plumbing). */
/* LFM2 and LFM2-MoE (lfm2moe: LFM2's layers, routed experts in the
 * layers past leading_dense_block_count). */
static int arch_is_lfm2(const char *arch) {
    return strcmp(arch, "lfm2") == 0 || strcmp(arch, "lfm2moe") == 0;
}

static int arch_is_nemo_stack(const char *arch) {
    return strcmp(arch, "nemotron_h_moe") == 0 || strcmp(arch, "mamba2") == 0 ||
           strcmp(arch, "granitehybrid") == 0 || strcmp(arch, "falcon-h1") == 0 ||
           strcmp(arch, "jamba") == 0 || arch_is_lfm2(arch) ||
           strcmp(arch, "zamba2") == 0 || inkling2_arch(arch);
}

/* Gemma 1, 2 and 3: the generic loader, post-norms on Gemma 2 and 3, and
 * always the independent-head-width attention (their key_length is rarely
 * dim/n_heads). */
static int arch_is_gemma(const char *arch) {
    return strcmp(arch, "gemma") == 0 || strcmp(arch, "gemma2") == 0 ||
           strcmp(arch, "gemma3") == 0 || strcmp(arch, "gemma3n") == 0 ||
           strcmp(arch, "gemma4") == 0;
}

/* Gemma 4 and Gemma 3n: Gemma 4's layer (unscaled queries, V norm, shared
 * KV layers, per-layer embeddings), which Gemma 3n wraps in AltUp. */
static int arch_is_gemma4_layer(const char *arch) {
    return strcmp(arch, "gemma4") == 0 || strcmp(arch, "gemma3n") == 0;
}

/* Command-R and Cohere2 (Command R7B): LayerNorm without a bias, a parallel
 * block with a SwiGLU FFN, a logit scale. */
static int arch_is_cohere(const char *arch) {
    return strcmp(arch, "command-r") == 0 || strcmp(arch, "cohere2") == 0;
}

/* Phi-2, Phi-3/3.5/4 and Phi-3.5-MoE: partial rotary embedding. */
static int arch_is_phi(const char *arch) {
    return strcmp(arch, "phi2") == 0 || strcmp(arch, "phi3") == 0 || strcmp(arch, "phimoe") == 0;
}

/* Architectures that always run the independent-head-width attention
 * (qwen3moe_attention.c), whatever their head width: Gemma (key_length is
 * rarely dim/n_heads; soft-caps, windows) and Phi (partial rotary; Phi-3's
 * LongRoPE, Phi-2's parallel FFN). */
static int arch_wide_attention(const char *arch) {
    return arch_is_gemma(arch) || arch_is_phi(arch) || strcmp(arch, "gpt-oss") == 0 ||
           strcmp(arch, "llama4") == 0 || strcmp(arch, "smollm3") == 0 ||
           strcmp(arch, "granite") == 0 || strcmp(arch, "olmo2") == 0 ||
           strcmp(arch, "olmoe") == 0 || strcmp(arch, "granitemoe") == 0 ||
           strcmp(arch, "minimax-m2") == 0 || strcmp(arch, "dflash") == 0 ||
           strcmp(arch, "falcon") == 0 || arch_is_cohere(arch);
}

/* NeoBERT and EuroBERT: encoders of RMSNorm pre-norm layers with a SwiGLU
 * FFN and RoPE (llama.cpp neo-bert.cpp, eurobert.cpp). */
static int arch_is_rms_encoder(const char *arch) {
    return strcmp(arch, "neo-bert") == 0 || strcmp(arch, "eurobert") == 0;
}

/* Bidirectional encoders (embedding models only, transformer/encoder.h). */
static int arch_is_encoder(const char *arch) {
    return strcmp(arch, "bert") == 0 || strcmp(arch, "nomic-bert") == 0 ||
           strcmp(arch, "modern-bert") == 0 || arch_is_rms_encoder(arch);
}

/* Architectures loaded by the generic dense path of weights_from_gguf(). */
static int arch_uses_generic_loader(const char *arch) {
    return strcmp(arch, "llama") == 0 || strcmp(arch, "qwen2") == 0 ||
           strcmp(arch, "qwen2moe") == 0 ||
           strcmp(arch, "qwen3") == 0 || strncmp(arch, "bitnet", 6) == 0 ||
           strcmp(arch, "starcoder2") == 0 || arch_wide_attention(arch);
}

/* Phi-2, StarCoder2 and Falcon: LayerNorm with biases and a gateless GELU
 * FFN; the projections of Phi-2 and StarCoder2 have biases too. */
static int arch_gelu_layernorm(const char *arch) {
    return strcmp(arch, "phi2") == 0 || strcmp(arch, "starcoder2") == 0 ||
           strcmp(arch, "falcon") == 0;
}

/* Phi-2, Falcon, Command-R and Cohere2: one pre-norm feeds the attention
 * and the FFN, their outputs added to the residual together
 * (Config.parallel_ffn). */
static int arch_parallel_block(const char *arch) {
    return strcmp(arch, "phi2") == 0 || strcmp(arch, "falcon") == 0 || arch_is_cohere(arch);
}

static int arch_supported(const char *arch) {
    for (int i = 0; k_supported_archs[i]; i++) {
        const char *a = k_supported_archs[i];
        size_t n = strlen(a);
        if (a[n - 1] == '*' ? strncmp(arch, a, n - 1) == 0 : strcmp(arch, a) == 0) return 1;
    }
    return 0;
}

static void print_supported_archs(void) {
    fprintf(stderr, "[gguf_loader] supported architectures:");
    for (int i = 0; k_supported_archs[i]; i++)
        fprintf(stderr, "%s %s", i ? "," : "", k_supported_archs[i]);
    fprintf(stderr, "\n");
}

static TernaryError arch_refuse(const char *arch, const char *why) {
    fprintf(stderr, "[gguf_loader] unsupported model architecture '%s'%s%s\n",
            arch, why ? ": " : "", why ? why : "");
    print_supported_archs();
    return TN_ERR_UNSUPPORTED;
}

static TernaryError gguf_arch_check(const GGUFHeader *hdr) {
    const char *arch = hdr->arch;
    for (int i = 0; !arch_supported(arch) && k_refused_archs[i].prefix; i++)
        if (strncmp(arch, k_refused_archs[i].prefix, strlen(k_refused_archs[i].prefix)) == 0)
            return arch_refuse(arch, k_refused_archs[i].why);
    if (!arch_supported(arch)) return arch_refuse(arch, NULL);

    /* Granite-4.0-H Tiny and Small route experts beside the shared FFN
     * (granite-hybrid.cpp); only the dense Micro is implemented. */
    if (strcmp(arch, "granitehybrid") == 0) {
        char k[128];
        snprintf(k, sizeof(k), "%s.expert_count", arch);
        if (gguf_meta_u32(hdr, k, 0) > 0 || gguf_find_tensor(hdr, "blk.0.ffn_gate_inp.weight"))
            return arch_refuse(arch, "the routed experts of Granite-4.0-H Tiny and Small are not "
                                     "implemented");
    }
    /* Jamba v0.1, Mini and Large route 16 experts every other layer;
     * Jamba Reasoning 3B (expert_count 1) is dense. */
    if (strcmp(arch, "jamba") == 0) {
        char k[128];
        snprintf(k, sizeof(k), "%s.expert_count", arch);
        if (gguf_meta_u32(hdr, k, 0) > 1 || gguf_find_tensor(hdr, "blk.1.ffn_gate_inp.weight"))
            return arch_refuse(arch, "the routed experts of Jamba v0.1, Mini and Large are not "
                                     "implemented");
    }
    /* LFM2's decision models (decision.block_count > 0) end in non-causal
     * layers and a classifier (llama.cpp lfm2.cpp); the causal LMs run. */
    if (arch_is_lfm2(arch)) {
        char k[128];
        snprintf(k, sizeof(k), "%s.decision.block_count", arch);
        if (gguf_meta_u32(hdr, k, 0) > 0)
            return arch_refuse(arch, "LFM2 decision models (non-causal layers and a "
                                     "classifier head) are not implemented");
    }
    /* Routed experts in a dense architecture: llama (Mixtral, converted as
     * "llama" plus *_exps tensors) runs them through the generic loader
     * (generic_moe_config); llama.cpp defines no MoE for the other generic
     * archs. */
    if (strcmp(arch, "deepseek2") != 0 && strcmp(arch, "qwen3moe") != 0 &&
        strcmp(arch, "llama") != 0 && strcmp(arch, "nemotron_h_moe") != 0 &&
        strcmp(arch, "gpt-oss") != 0 && strcmp(arch, "llama4") != 0 &&
        strcmp(arch, "olmoe") != 0 && strcmp(arch, "granitemoe") != 0 &&
        strcmp(arch, "phimoe") != 0 && strcmp(arch, "minimax-m2") != 0 &&
        strcmp(arch, "qwen2moe") != 0 && strcmp(arch, "jamba") != 0 &&
        strcmp(arch, "qwen35moe") != 0 && strcmp(arch, "qwen3next") != 0 &&
        strcmp(arch, "qwen4exp") != 0 && strcmp(arch, "inkling2_loop") != 0 &&
        strcmp(arch, "lfm2moe") != 0 &&
        strcmp(arch, "gemma4") != 0) {
        char k[128];
        snprintf(k, sizeof(k), "%s.expert_count", arch);
        if (gguf_meta_u32(hdr, k, 0) > 0 || gguf_find_tensor(hdr, "blk.0.ffn_gate_inp.weight") ||
            gguf_find_tensor(hdr, "blk.0.ffn_up_exps.weight"))
            return arch_refuse(arch, "mixture-of-experts layers are only supported for llama "
                                     "(Mixtral), llama4, olmoe, granitemoe, phimoe, "
                                     "minimax-m2, qwen2moe, qwen35moe, qwen3next, qwen4exp, "
                                     "deepseek2, "
                                     "qwen3moe, gemma4 and nemotron_h_moe");
    }
    /* DeepSeek: the split layout of current conversions (key_length_mla,
     * attn_k_b / attn_v_b, optional query LoRA) runs the absorbed MLA; the
     * legacy layout (unsplit attn_kv_b) the fused MLA, or with a query LoRA
     * the absorbed one on its attn_kv_b split at load. */
    if (strcmp(arch, "deepseek2") == 0) {
        const int split = gguf_meta_find(hdr, "deepseek2.attention.key_length_mla") != NULL;
        if (!split && gguf_find_tensor(hdr, "blk.0.attn_k_b.weight"))
            return arch_refuse(arch, "attn_k_b/attn_v_b without attention.key_length_mla metadata");
        if (gguf_meta_find(hdr, "deepseek2.attention.temperature_scale"))
            return arch_refuse(arch, "attention temperature tuning (attention.temperature_scale) "
                                     "is not implemented");
    }
    return TN_OK;
}

/* Largest element of an integer metadata array (or the scalar value), 0
 * when absent: Nemotron-H stores some shape keys once per layer. */
static int meta_array_max(const GGUFHeader *hdr, const char *key) {
    GGUFValType et;
    const void *d = gguf_meta_array_data(hdr, key, &et);
    uint64_t n = gguf_meta_array_count(hdr, key);
    if (!d) return (int)gguf_meta_u32(hdr, key, 0);
    int mx = 0;
    for (uint64_t i = 0; i < n; i++) {
        int32_t v = 0;
        if (et == GGUF_VAL_INT32 || et == GGUF_VAL_UINT32) memcpy(&v, (const char *)d + 4 * i, 4);
        else return 0;
        if (v > mx) mx = v;
    }
    return mx;
}

/* Element l of an integer metadata array, or the scalar value for every l;
 * -1 when the key is absent, not integer, or too short. */
static int meta_array_at(const GGUFHeader *hdr, const char *key, int l) {
    GGUFValType et;
    const void *d = gguf_meta_array_data(hdr, key, &et);
    if (!d) {
        const GGUFMeta *m = gguf_meta_find(hdr, key);
        return m ? (int)gguf_meta_u32(hdr, key, (uint32_t)-1) : -1;
    }
    if ((et != GGUF_VAL_INT32 && et != GGUF_VAL_UINT32) || l < 0 ||
        (uint64_t)l >= gguf_meta_array_count(hdr, key))
        return -1;
    int32_t v;
    memcpy(&v, (const char *)d + 4 * (size_t)l, 4);
    return v;
}

/* Gemma settings (2026-11-20), keys and defaults as llama.cpp's gemma.cpp,
 * gemma2.cpp and gemma3.cpp load_arch_hparams: GeGLU, sqrt(dim) embedding
 * scale, logit soft-capping (Gemma 2: attention 50, final 30), sliding
 * window layers (Gemma 2: every other layer, window 4096; Gemma 3: five
 * of every six when the file names a window) whose RoPE base is
 * rope.freq_base_swa (Gemma 3, default 10000). The query scale is
 * 1/sqrt(head_dim) except for the 27B models (46 / 62 layers), which use
 * 1/sqrt(dim/n_heads) (query_pre_attn_scalar), as llama.cpp decides it.
 * Gemma 1 files carry no soft-cap or window keys, so it takes Gemma 3's
 * defaults: neither. */
static TernaryError gemma_config(Config *cfg, const GGUFHeader *hdr) {
    const int g2 = strcmp(hdr->arch, "gemma2") == 0;
    char k[128];
#define MK(suffix) (snprintf(k, sizeof(k), "%s." suffix, hdr->arch), k)
    cfg->act_type      = 2;
    cfg->embd_scale    = sqrtf((float)cfg->dim);
    cfg->attn_softcap  = g2 ? gguf_meta_f32(hdr, MK("attn_logit_softcapping"), 50.0f) : 0.0f;
    cfg->final_softcap = gguf_meta_f32(hdr, MK("final_logit_softcapping"), g2 ? 30.0f : 0.0f);
    const uint32_t win = gguf_meta_u32(hdr, MK("attention.sliding_window"), g2 ? 4096 : 0);
    const GGUFMeta *pm = gguf_meta_find(hdr, MK("attention.sliding_window_pattern"));
    if (pm && pm->val_type != GGUF_VAL_UINT32 && pm->val_type != GGUF_VAL_INT32) {
        fprintf(stderr, "[gguf_loader] %s: a per-layer attention.sliding_window_pattern array "
                        "is not supported\n", hdr->arch);
        return TN_ERR_UNSUPPORTED;
    }
    cfg->swa_window  = (int)win;
    cfg->swa_pattern = (int)gguf_meta_u32(hdr, MK("attention.sliding_window_pattern"), g2 ? 2 : 6);
    cfg->rope_theta_swa = g2 ? cfg->rope_theta
                             : gguf_meta_f32(hdr, MK("rope.freq_base_swa"), 10000.0f);
    uint32_t hd = gguf_meta_u32(hdr, MK("attention.key_length"), (uint32_t)(cfg->dim / cfg->n_heads));
#undef MK
    const int big = cfg->n_layers == (g2 ? 46 : 62);
    cfg->attn_scale = 1.0f / sqrtf((float)(big ? cfg->dim / cfg->n_heads : (int)hd));
    if (cfg->final_softcap < 0.0f || cfg->attn_softcap < 0.0f || cfg->swa_window < 0) {
        fprintf(stderr, "[gguf_loader] %s: negative soft-cap or sliding window\n", hdr->arch);
        return TN_ERR_INVALID_CONFIG;
    }
    return TN_OK;
}

/* Gemma 4's per-layer FFN widths (feed_forward_length as an array: E2B's
 * last 20 layers are twice as wide), into w->ffn_dim; a scalar key leaves
 * it NULL. Each must be positive and at most cfg->hidden_dim, the widest. */
static TernaryError gemma4_ffn_dims(TransformerWeights *w, const Config *cfg,
                                    const GGUFHeader *hdr) {
    char k[128];
    snprintf(k, sizeof(k), "%s.feed_forward_length", hdr->arch);
    if (gguf_meta_array_count(hdr, k) == 0) return TN_OK;
    w->ffn_dim = (int *)calloc((size_t)cfg->n_layers, sizeof(int));
    if (!w->ffn_dim) return TN_ERR_OOM;
    for (int l = 0; l < cfg->n_layers; l++) {
        w->ffn_dim[l] = meta_array_at(hdr, k, l);
        if (w->ffn_dim[l] <= 0 || w->ffn_dim[l] > cfg->hidden_dim) {
            fprintf(stderr, "[gguf_loader] gemma4: feed_forward_length[%d] = %d is not between 1 "
                            "and %d\n", l, w->ffn_dim[l], cfg->hidden_dim);
            return TN_ERR_INVALID_CONFIG;
        }
    }
    return TN_OK;
}

/* Gemma 4's per-layer embedding tables (gemma4.h) and the model-wide
 * tensors: the per-token table stays in the file as it is (a Q8_0 table is
 * 2.3 GB for E2B) and is decoded a row at a time; the layer loop loads the
 * per-layer tensors. */
static TernaryError gemma4_weights_alloc(TransformerWeights *w, const Config *cfg,
                                         const GGUFHeader *hdr, GGUFWeightStore *store) {
    const int nl = cfg->n_layers, dim = cfg->dim, pd = cfg->ple_dim;
    Gemma4Weights *g = (Gemma4Weights *)calloc(1, sizeof(*g));
    if (!g) return TN_ERR_OOM;
    w->g4 = g;   /* freed by weights_free_pointers() from here on */
    g->out_scale = (const float **)calloc((size_t)nl, sizeof(float *));
    if (!g->out_scale) return TN_ERR_OOM;
    if (gguf_find_tensor(hdr, "blk.0.ffn_gate_inp.weight")) {   /* 26B-A4B */
        g->router_scale = (const float **)calloc((size_t)nl, sizeof(float *));
        g->expert_scale = (const float **)calloc((size_t)nl, sizeof(float *));
        g->pre_norm_2 = (float **)calloc((size_t)nl, sizeof(float *));
        g->post_norm_1 = (float **)calloc((size_t)nl, sizeof(float *));
        g->post_norm_2 = (float **)calloc((size_t)nl, sizeof(float *));
        if (!g->router_scale || !g->expert_scale || !g->pre_norm_2 || !g->post_norm_1 ||
            !g->post_norm_2)
            return TN_ERR_OOM;
    }
    if (pd == 0) return TN_OK;
    g->gate = (tn_i8 **)calloc((size_t)nl, sizeof(tn_i8 *));
    g->gate_type = (int *)calloc((size_t)nl, sizeof(int));
    g->gate_s = (float *)calloc((size_t)nl, sizeof(float));
    g->proj = (tn_i8 **)calloc((size_t)nl, sizeof(tn_i8 *));
    g->proj_type = (int *)calloc((size_t)nl, sizeof(int));
    g->proj_s = (float *)calloc((size_t)nl, sizeof(float));
    g->post_norm = (float **)calloc((size_t)nl, sizeof(float *));
    if (!g->gate || !g->gate_type || !g->gate_s || !g->proj || !g->proj_type || !g->proj_s ||
        !g->post_norm)
        return TN_ERR_OOM;
    const uint64_t width = (uint64_t)nl * (uint64_t)pd;
    const GGUFTensor *t = gguf_find_tensor(hdr, "per_layer_token_embd.weight");
    if (!t || !tensor_table_ok(t, width, (uint64_t)cfg->vocab_size) ||
        gguf_row_bytes(t->type, (size_t)width) == 0) {
        fprintf(stderr, "[gguf_loader] gemma4: per_layer_token_embd.weight must be a "
                        "[%llu x vocab] table of a type with whole rows\n",
                (unsigned long long)width);
        return TN_ERR_INVALID_WEIGHTS;
    }
    g->tok = t->data;
    g->tok_type = (int)t->type;
    g->proj_norm = norm_to_f32(hdr, "per_layer_proj_norm.weight", (size_t)pd, store);
    if (!g->proj_norm) return TN_ERR_INVALID_WEIGHTS;
    t = gguf_find_tensor(hdr, "per_layer_model_proj.weight");
    if (!t || !tensor_shape_ok(t, (uint64_t)dim, width)) {
        fprintf(stderr, "[gguf_loader] gemma4: per_layer_model_proj.weight must be [%d x %llu]\n",
                dim, (unsigned long long)width);
        return TN_ERR_INVALID_WEIGHTS;
    }
    return TN_OK;
}

/* Gemma 4's sliding-window layers from its per-layer bool pattern
 * (attention.sliding_window_pattern), as Config.swa_pattern: every
 * period-th layer global, the rest sliding, the last layer global. 0 when
 * the pattern has no such period (refused by the caller). */
static int gemma4_swa_period(const GGUFHeader *hdr, const char *key, int n_layers) {
    GGUFValType et;
    const uint8_t *b = (const uint8_t *)gguf_meta_array_data(hdr, key, &et);
    if (!b || et != GGUF_VAL_BOOL || gguf_meta_array_count(hdr, key) != (uint64_t)n_layers)
        return 0;
    int period = 0;
    while (period < n_layers && b[period]) period++;
    period++;
    for (int l = 0; l < n_layers; l++)
        if (!b[l] != (l % period == period - 1)) return 0;
    return period;
}

/* Gemma 4 31B's attention.head_count_kv, one count per layer: every
 * sliding layer has one count and every global layer another, at most the
 * sliding one, each dividing head_count. Sets n_kv_heads to the sliding
 * count and kv_heads_global to the global one (0 when they are equal).
 * Returns NULL, or why the array is not supported. A scalar key leaves
 * config_from_gguf's n_kv_heads as it is. */
static const char *gemma4_kv_heads(Config *cfg, const GGUFHeader *hdr) {
    char k[128];
    snprintf(k, sizeof(k), "%s.attention.head_count_kv", hdr->arch);
    if (gguf_meta_array_count(hdr, k) == 0) return NULL;
    if (gguf_meta_array_count(hdr, k) != (uint64_t)cfg->n_layers)
        return "an attention.head_count_kv array whose length is not block_count";
    int swa = -1, global = -1;
    for (int l = 0; l < cfg->n_layers; l++) {
        int *want = config_layer_is_swa(cfg, l) ? &swa : &global;
        const int n = meta_array_at(hdr, k, l);
        if (*want < 0) *want = n;
        if (n != *want || n <= 0 || cfg->n_heads % n != 0)
            return "a per-layer KV head count other than one count for the sliding layers "
                   "and one for the global ones, each dividing head_count";
    }
    if (global > swa) return "global layers with more KV heads than the sliding ones";
    cfg->n_kv_heads = swa;
    cfg->kv_heads_global = global > 0 && global < swa ? global : 0;
    return NULL;
}

/* Gemma 4 dense settings (2026-12-02), as llama.cpp's gemma4.cpp
 * load_arch_hparams: Gemma 3's layer with queries unscaled (scale 1),
 * V RMS-normed per head, sliding layers by a per-layer bool pattern with
 * their own head width (attention.key_length_swa, MoEConfig) and RoPE
 * base, the last attention.shared_kv_layers layers reading an earlier
 * layer's KV (Config.kv_layers) and per-layer embeddings of
 * embedding_length_per_layer_input values (Config.ple_dim). The global
 * layers' proportional RoPE is rope_freqs.weight (config_from_gguf).
 * Gemma 3n (2026-12-06) takes the same settings and its AltUp stream count
 * (altup.num_inputs, Config.altup_n); llama.cpp's gemma3n.cpp reads stream
 * 0 as the active one whatever altup.active_idx says, so another index is
 * refused. */
static TernaryError gemma4_config(Config *cfg, const GGUFHeader *hdr) {
    char k[128];
#define MK(suffix) (snprintf(k, sizeof(k), "%s." suffix, hdr->arch), k)
    cfg->act_type      = 2;
    cfg->embd_scale    = sqrtf((float)cfg->dim);
    cfg->attn_scale    = 1.0f;
    cfg->v_norm        = 1;
    /* llama.cpp's gemma3n.cpp always soft-caps at its default 30 (the E2B
     * and E4B files have no key); gemma4.cpp reads the key, else none. */
    const int g3n = strcmp(hdr->arch, "gemma3n") == 0;
    cfg->final_softcap = gguf_meta_f32(hdr, MK("final_logit_softcapping"), g3n ? 30.0f : 0.0f);
    cfg->swa_window    = (int)gguf_meta_u32(hdr, MK("attention.sliding_window"), 0);
    cfg->swa_pattern   = gemma4_swa_period(hdr, MK("attention.sliding_window_pattern"),
                                           cfg->n_layers);
    cfg->rope_theta_swa = gguf_meta_f32(hdr, MK("rope.freq_base_swa"), 10000.0f);
    /* Gemma 3n's converter writes shared_kv_layers as an F32 (10.0). */
    const float shared_f = gguf_meta_f32(hdr, MK("attention.shared_kv_layers"), 0.0f);
    const int shared = (int)shared_f;
    cfg->ple_dim       = (int)gguf_meta_u32(hdr, MK("embedding_length_per_layer_input"), 0);
    const int altup_n  = (int)gguf_meta_u32(hdr, MK("altup.num_inputs"), 0);
    const int altup_act = (int)gguf_meta_u32(hdr, MK("altup.active_idx"), 0);
#undef MK
    const char *why = NULL;
    if (cfg->swa_window <= 0 || cfg->swa_pattern <= 1)
        why = "a sliding-window pattern other than every n-th layer global";
    else if (shared_f != (float)shared || shared < 0 || shared > cfg->n_layers - 2)
        why = "attention.shared_kv_layers leaves fewer than 2 layers with their own KV";
    else if (cfg->final_softcap < 0.0f || cfg->ple_dim < 0)
        why = "a negative soft-cap or per-layer embedding width";
    else if (g3n && (altup_n < 2 || altup_n > 8))
        why = "an altup.num_inputs outside 2 to 8";
    else if (g3n && altup_act != 0)
        why = "an altup.active_idx other than 0";
    else if (g3n && cfg->ple_dim <= 0)
        why = "Gemma 3n without per-layer embeddings";
    cfg->altup_n = g3n ? altup_n : 0;
    if (!why && shared > 0) {
        /* config_kv_source reads layer kv_layers - 1 as global and
         * kv_layers - 2 as sliding (llama.cpp's assumption). */
        cfg->kv_layers = cfg->n_layers - shared;
        if (config_layer_is_swa(cfg, cfg->kv_layers - 1) ||
            !config_layer_is_swa(cfg, cfg->kv_layers - 2))
            why = "the last layers with their own KV are not a sliding then a global one";
    }
    if (!why) why = gemma4_kv_heads(cfg, hdr);
    if (why) {
        fprintf(stderr, "[gguf_loader] %s: %s is not supported\n", hdr->arch, why);
        return TN_ERR_UNSUPPORTED;
    }
    return TN_OK;
}

/* One F32 LongRoPE factor table of n values (rope_factors_long/short), or
 * NULL with *bad set when the tensor is there but not that. */
static const float *rope_factor_table(const GGUFHeader *hdr, const char *name, uint64_t n, int *bad) {
    const GGUFTensor *t = gguf_find_tensor(hdr, name);
    if (!t) return NULL;
    if (t->type != GGUF_TYPE_F32 || tensor_elems(t) != n || !t->data) {
        fprintf(stderr, "[gguf_loader] %s must be %llu F32 values\n", name, (unsigned long long)n);
        *bad = 1;
        return NULL;
    }
    return (const float *)t->data;
}

/* Phi-3/3.5/4 settings (2026-11-20), as llama.cpp's phi3.cpp: partial
 * rotary (rope.dimension_count below the head width: Phi-4-mini rotates 96
 * of 128), LongRoPE (rope_factors_short, rope_factors_long once the context
 * exceeds rope.scaling.original_context_length), and the RoPE amplitude
 * rope.scaling.attn_factor (applied by config_from_gguf for every arch). The
 * sliding_window key is ignored, as llama.cpp does for Phi-3. */
static TernaryError phi3_config(Config *cfg, const GGUFHeader *hdr) {
    char k[128];
    snprintf(k, sizeof(k), "%s.attention.key_length", hdr->arch);
    const int hd = (int)gguf_meta_u32(hdr, k, (uint32_t)(cfg->dim / cfg->n_heads));
    snprintf(k, sizeof(k), "%s.rope.dimension_count", hdr->arch);
    const int rd = (int)gguf_meta_u32(hdr, k, (uint32_t)hd);
    cfg->rope_dim = rd > 0 && rd < hd ? rd : 0;
    int bad = 0;
    const float *sf = rope_factor_table(hdr, "rope_factors_short.weight", (uint64_t)rd / 2, &bad);
    const float *lf = rope_factor_table(hdr, "rope_factors_long.weight", (uint64_t)rd / 2, &bad);
    if (bad) return TN_ERR_INVALID_WEIGHTS;
    if (sf && cfg->rope_freq_factors) {
        fprintf(stderr, "[gguf_loader] phi3: both rope_freqs and rope_factors_short\n");
        return TN_ERR_INVALID_WEIGHTS;
    }
    if (sf) {
        cfg->rope_freq_factors = sf;
        cfg->rope_n_freq_factors = rd / 2;
        cfg->rope_factors_long = lf;
    }
    return TN_OK;
}

/* Command-R and Cohere2 (2026-12-02), as llama.cpp's command-r.cpp and
 * cohere2.cpp: LayerNorm without a bias, the attention and a SwiGLU FFN
 * fed from it in parallel, the tied head's logits times logit_scale.
 * Cohere2 (Command R7B) slides three of every four layers over
 * attention.sliding_window positions with RoPE and gives the fourth full
 * attention without RoPE. Command R+'s per-head QK LayerNorms are refused. */
static TernaryError cohere_config(Config *cfg, const GGUFHeader *hdr) {
    char k[128];
    const int c2 = strcmp(hdr->arch, "cohere2") == 0;
    if (gguf_find_tensor(hdr, "blk.0.attn_q_norm.weight")) {
        fprintf(stderr, "[gguf_loader] %s: per-head query and key LayerNorms (Command R+) are "
                        "not supported\n", hdr->arch);
        return TN_ERR_UNSUPPORTED;
    }
    cfg->layer_norm   = 1;
    cfg->parallel_ffn = 1;
    snprintf(k, sizeof(k), "%s.attention.layer_norm_epsilon", hdr->arch);
    cfg->rms_norm_eps = gguf_meta_f32(hdr, k, 1e-5f);
    snprintf(k, sizeof(k), "%s.logit_scale", hdr->arch);
    const GGUFMeta *ls = gguf_meta_find(hdr, k);
    if ((c2 && !ls) || (ls && (ls->val_type != GGUF_VAL_FLOAT32 || !(ls->val.f32 > 0.0f)))) {
        fprintf(stderr, "[gguf_loader] %s: logit_scale must be a positive float\n", hdr->arch);
        return TN_ERR_INVALID_CONFIG;
    }
    cfg->logit_scale = ls ? ls->val.f32 : 0.0f;
    if (!(cfg->rms_norm_eps > 0.0f && cfg->rms_norm_eps <= 1e-3f)) {
        fprintf(stderr, "[gguf_loader] %s: attention.layer_norm_epsilon out of range\n", hdr->arch);
        return TN_ERR_INVALID_CONFIG;
    }
    if (!c2) return TN_OK;
    snprintf(k, sizeof(k), "%s.attention.sliding_window", hdr->arch);
    const uint32_t win = gguf_meta_u32(hdr, k, 0);
    snprintf(k, sizeof(k), "%s.attention.sliding_window_pattern", hdr->arch);
    const uint32_t pat = gguf_meta_u32(hdr, k, 4);
    if (win == 0 || win > (uint32_t)INT32_MAX || pat < 2) {
        fprintf(stderr, "[gguf_loader] cohere2: attention.sliding_window must be positive and "
                        "the pattern at least 2\n");
        return TN_ERR_INVALID_CONFIG;
    }
    /* The windowed layers rotate with the global base and scale (llama.cpp
     * cohere2.cpp get_rope_params), so rope_theta_swa stays 0. */
    cfg->swa_window  = (int)win;
    cfg->swa_pattern = (int)pat;
    cfg->nope_step   = (int)pat;
    return TN_OK;
}

/* A DFlash draft (transformer/dflash.h), as llama.cpp's dflash.cpp loads
 * one: NEOX pairs, and sliding-window layers from a per-layer pattern whose
 * layers all slide or follow a period (sliding layers, then one global). */
static TernaryError dflash_config(Config *cfg, const GGUFHeader *hdr) {
    cfg->rope_layout = ROPE_LAYOUT_NEOX;
    cfg->swa_window = (int)gguf_meta_u32(hdr, "dflash.attention.sliding_window", 0);
    if (cfg->swa_window <= 0) return TN_OK;
    const char *key = "dflash.attention.sliding_window_pattern";
    GGUFValType et;
    const uint8_t *b = (const uint8_t *)gguf_meta_array_data(hdr, key, &et);
    int all = b && et == GGUF_VAL_BOOL &&
              gguf_meta_array_count(hdr, key) == (uint64_t)cfg->n_layers;
    for (int l = 0; all && l < cfg->n_layers; l++) all = b[l] != 0;
    cfg->swa_pattern = all ? 0 : gemma4_swa_period(hdr, key, cfg->n_layers);
    if (!all && cfg->swa_pattern <= 1) {
        fprintf(stderr, "[gguf_loader] dflash: %s must be per layer, all sliding or sliding "
                        "layers then one global in a period\n", key);
        return TN_ERR_UNSUPPORTED;
    }
    return TN_OK;
}

/* Granite 3.x and Granite-MoE (2026-12-02), as llama.cpp's granite.cpp:
 * the embedding times embedding_scale, attention.scale instead of
 * 1/sqrt(head width), each block's output times residual_scale before its
 * residual add, and the logits divided by logit_scale (required).
 * rope.scaling.finetuned false turns RoPE off, a case no published file
 * has: refused. So are the optional attention-output and FFN biases
 * granite.cpp reads, which no published Granite 3.x file has either. */
static TernaryError granite_config(Config *cfg, const GGUFHeader *hdr) {
    static const char *const keys[4] = { "embedding_scale", "attention.scale", "residual_scale",
                                         "logit_scale" };
    float *dst[4] = { &cfg->embd_scale, &cfg->attn_scale, &cfg->residual_scale, &cfg->logit_scale };
    char k[128];
    for (int i = 0; i < 4; i++) {
        snprintf(k, sizeof(k), "%s.%s", hdr->arch, keys[i]);
        const GGUFMeta *m = gguf_meta_find(hdr, k);
        if (!m && i < 3) continue;
        if (!m || m->val_type != GGUF_VAL_FLOAT32 || !(m->val.f32 > 0.0f)) {
            fprintf(stderr, "[gguf_loader] %s: %s must be a positive float\n", hdr->arch, keys[i]);
            return TN_ERR_INVALID_CONFIG;
        }
        *dst[i] = i == 3 ? 1.0f / m->val.f32 : m->val.f32;
    }
    snprintf(k, sizeof(k), "%s.rope.scaling.finetuned", hdr->arch);
    const GGUFMeta *ft = gguf_meta_find(hdr, k);
    /* Granite-4.0-H's attention has no RoPE (finetuned false), the only
     * kind the hybrid stack runs; the other Granites need it. */
    const int no_rope = ft && ft->val_type == GGUF_VAL_BOOL && !ft->val.boolean;
    if (strcmp(hdr->arch, "granitehybrid") == 0 && !no_rope) {
        fprintf(stderr, "[gguf_loader] granitehybrid: attention with RoPE "
                        "(rope.scaling.finetuned true) is not supported\n");
        return TN_ERR_UNSUPPORTED;
    }
    if (strcmp(hdr->arch, "granitehybrid") != 0 && no_rope) {
        fprintf(stderr, "[gguf_loader] %s: rope.scaling.finetuned false (no RoPE) is not "
                        "supported\n", hdr->arch);
        return TN_ERR_UNSUPPORTED;
    }
    static const char *const biases[4] = { "blk.0.attn_output.bias", "blk.0.ffn_gate.bias",
                                           "blk.0.ffn_up.bias", "blk.0.ffn_down.bias" };
    for (int i = 0; i < 4; i++) {
        if (gguf_find_tensor(hdr, biases[i])) {
            fprintf(stderr, "[gguf_loader] %s: %s (an attention-output or FFN bias) is not "
                            "supported\n", hdr->arch, biases[i]);
            return TN_ERR_UNSUPPORTED;
        }
    }
    return TN_OK;
}

/* Llama 4 (2026-11-29), as llama.cpp's llama4.cpp load_arch_hparams: with
 * no attention.sliding_window key (or a nonzero one), three of every four
 * layers rotate and attend within 8192-position chunks and the fourth has
 * no RoPE, full attention and temperature-tuned queries (floor 8192, scale
 * 0.1); attention.sliding_window = 0 (MobileLLM) means RoPE and full
 * attention everywhere. The QK RMS norm after RoPE is on unless the model
 * has 128 experts (Maverick). attention.sliding_window_pattern and an
 * attention scale are not read by llama.cpp either. */
static TernaryError llama4_config(Config *cfg, const GGUFHeader *hdr) {
    char k[128];
    snprintf(k, sizeof(k), "%s.attention.sliding_window", hdr->arch);
    const GGUFMeta *sw = gguf_meta_find(hdr, k);
    if (!(sw && gguf_meta_u32(hdr, k, 0) == 0)) {
        cfg->nope_step = 4;
        cfg->attn_chunk = 8192;
        cfg->attn_temp_floor = 8192;
        cfg->attn_temp_scale = 0.1f;
    }
    snprintf(k, sizeof(k), "%s.expert_count", hdr->arch);
    cfg->qk_l2_norm = gguf_meta_u32(hdr, k, 0) != 128;
    snprintf(k, sizeof(k), "%s.attention.sliding_window_pattern", hdr->arch);
    if (gguf_meta_find(hdr, k)) {
        fprintf(stderr, "[gguf_loader] llama4: attention.sliding_window_pattern is not "
                        "supported\n");
        return TN_ERR_UNSUPPORTED;
    }
    return TN_OK;
}

/* ── config_from_gguf() ───────────────────────────────────────────────────── */

TernaryError config_from_gguf(Config *cfg, const GGUFHeader *hdr) {
    memset(cfg, 0, sizeof(*cfg));
    {
        TernaryError ae = gguf_arch_check(hdr);
        if (ae != TN_OK) return ae;
    }

    /* Architecture prefix — "llama" for most models, "deepseek2" for DeepSeek */
    const char *arch = hdr->arch;
    char emb_key[128], blk_key[128], head_key[128], ffn_key[128];
    char kv_head_key[128], ctx_key[128], vocab_key[128], rope_key[128];
    snprintf(emb_key,    sizeof(emb_key),    "%s.embedding_length",       arch);
    snprintf(blk_key,    sizeof(blk_key),    "%s.block_count",             arch);
    snprintf(head_key,   sizeof(head_key),   "%s.attention.head_count",    arch);
    snprintf(ffn_key,    sizeof(ffn_key),    "%s.feed_forward_length",     arch);
    snprintf(kv_head_key,sizeof(kv_head_key),"%s.attention.head_count_kv", arch);
    snprintf(ctx_key,    sizeof(ctx_key),    "%s.context_length",          arch);
    snprintf(vocab_key,  sizeof(vocab_key),  "%s.vocab_size",              arch);
    snprintf(rope_key,   sizeof(rope_key),   "%s.rope.freq_base",          arch);

    cfg->dim       = (int)gguf_meta_u32(hdr, emb_key,  0);
    cfg->n_layers  = (int)gguf_meta_u32(hdr, blk_key,  0);
    /* DeepSeek-V3 / GLM conversions, and ggml-org's Qwen3.5 (2026-11), with
     * their MTP block keep it as the last nextn_predict_layers blocks
     * (llama.cpp n_layer()); davros runs the trunk only, and those tensors
     * stay unused. MiniMax-M2 (use_mtp) is read the same way. */
    if (strcmp(arch, "deepseek2") == 0 || strcmp(arch, "qwen35") == 0 ||
        strcmp(arch, "qwen35moe") == 0 || strcmp(arch, "qwen3next") == 0 ||
        strcmp(arch, "qwen4exp") == 0 || strcmp(arch, "minimax-m2") == 0) {
        char nk[128];
        snprintf(nk, sizeof(nk), "%s.nextn_predict_layers", arch);
        const int nextn = (int)gguf_meta_u32(hdr, nk, 0);
        if (nextn < 0 || nextn >= cfg->n_layers) {
            fprintf(stderr, "[gguf_loader] %s: nextn_predict_layers %d must be below "
                            "block_count %d\n", arch, nextn, cfg->n_layers);
            return TN_ERR_INVALID_CONFIG;
        }
        cfg->n_layers -= nextn;
    }
    cfg->n_heads   = (int)gguf_meta_u32(hdr, head_key, 0);
    cfg->hidden_dim= (int)gguf_meta_u32(hdr, ffn_key,  0);

    /* Nemotron-H: head_count_kv and feed_forward_length are per-layer arrays
     * (0 marks a layer without attention / without an FFN); the generic
     * RunState gets the widest of them. The hybrid stack keeps its own
     * per-layer view (transformer/nemotron_h.h). */
    if (strcmp(arch, "nemotron_h_moe") == 0 || strcmp(arch, "granitehybrid") == 0 ||
        strcmp(arch, "jamba") == 0 || arch_is_lfm2(arch) || strcmp(arch, "zamba2") == 0 ||
        inkling2_arch(arch)) {
        /* Inkling 2: head_count is per layer too. */
        if (inkling2_arch(arch)) cfg->n_heads = meta_array_max(hdr, head_key);
        cfg->hidden_dim = meta_array_max(hdr, ffn_key);
        cfg->n_kv_heads = meta_array_max(hdr, kv_head_key);
        if (cfg->hidden_dim <= 0) {
            char ik[128];
            snprintf(ik, sizeof(ik), "%s.ssm.inner_size", arch);
            cfg->hidden_dim = (int)gguf_meta_u32(hdr, ik, 0);
        }
    }

    /* Phase 22-SSM: Mamba has no attention heads or FFN (head_count = 0,
     * feed_forward_length = 0 in the file). Give the generic RunState a single
     * notional head (sized buffers stay valid; the KV cache is skipped for SSMs)
     * and size hb/hb2 by the SSM inner width so they are never zero-length. */
    /* A laya decision model (modern-bert) lists one FFN width per layer:
     * the encoder's, then the decision head's 4 x dim. */
    if ((strcmp(arch, "modern-bert") == 0 || arch_is_gemma4_layer(arch)) &&
        gguf_meta_array_count(hdr, ffn_key) > 0)
        cfg->hidden_dim = meta_array_max(hdr, ffn_key);
    /* Qwen2-57B-A14B's shared expert (20480) is wider than its
     * feed_forward_length (18944): the FFN buffers take the wider. */
    if (strcmp(arch, "qwen2moe") == 0) {
        char sk[128];
        snprintf(sk, sizeof(sk), "%s.expert_shared_feed_forward_length", arch);
        const int shff = (int)gguf_meta_u32(hdr, sk, 0);
        if (shff > cfg->hidden_dim) cfg->hidden_dim = shff;
    }
    /* Qwen3.5-MoE writes no feed_forward_length: the FFN buffers take the
     * wider of an expert and the shared expert. */
    if (strcmp(arch, "qwen35moe") == 0 || strcmp(arch, "qwen3next") == 0 ||
        strcmp(arch, "qwen4exp") == 0) {
        char ek[128], sk[128];
        snprintf(ek, sizeof(ek), "%s.expert_feed_forward_length", arch);
        snprintf(sk, sizeof(sk), "%s.expert_shared_feed_forward_length", arch);
        const int eff = (int)gguf_meta_u32(hdr, ek, 0), shff = (int)gguf_meta_u32(hdr, sk, 0);
        if (eff > cfg->hidden_dim) cfg->hidden_dim = eff;
        if (shff > cfg->hidden_dim) cfg->hidden_dim = shff;
    }
    /* RWKV-7 has no attention heads (head_count 0): one notional head, as
     * Mamba's, for the generic RunState; its LayerNorms take
     * attention.layer_norm_epsilon. */
    if ((strcmp(arch, "rwkv7") == 0 || strcmp(arch, "rwkv6") == 0) && cfg->n_heads <= 0)
        cfg->n_heads = 1;
    if (strcmp(arch, "mamba") == 0 || strcmp(arch, "mamba2") == 0) {
        char ik[128];
        snprintf(ik, sizeof(ik), "%s.ssm.inner_size", arch);
        if (cfg->n_heads <= 0) cfg->n_heads = 1;
        if (cfg->hidden_dim <= 0) cfg->hidden_dim = (int)gguf_meta_u32(hdr, ik, 0);
    }

    if (cfg->dim <= 0 || cfg->n_layers <= 0 ||
        cfg->n_heads <= 0 || cfg->hidden_dim <= 0) {
        fprintf(stderr,
            "[gguf_loader] missing required metadata (embedding_length / "
            "block_count / head_count / feed_forward_length)\n"
            "[gguf_loader] Architecture in file: '%s'\n", arch);
        return TN_ERR_INVALID_CONFIG;
    }
    /* Every layer has tensors of its own in the file's table of at most
     * GGUF_MAX_TENSORS, so a larger block_count cannot load; refused here,
     * before weights_alloc_pointers() sizes its per-layer arrays by it. */
    if (cfg->n_layers > GGUF_MAX_TENSORS) {
        fprintf(stderr, "[gguf_loader] %s: block_count %d is more than the %d tensors a GGUF "
                        "can hold\n", arch, cfg->n_layers, GGUF_MAX_TENSORS);
        return TN_ERR_INVALID_CONFIG;
    }
    /* The single-row attention and FFN quantize the normed row into stack
     * buffers of 16384 inputs (attention.c, ffn.c, qwen3moe_attention.c,
     * the dense dispatch's Q8K blocks): a wider model would write past them. */
    if (cfg->dim > TN_DENSE_DISPATCH_MAX_Q8K_BLOCKS * 256) {
        fprintf(stderr, "[gguf_loader] %s: embedding_length %d is wider than the %d this build "
                        "supports\n", arch, cfg->dim, TN_DENSE_DISPATCH_MAX_Q8K_BLOCKS * 256);
        return TN_ERR_UNSUPPORTED;
    }

    if (strcmp(arch, "nemotron_h_moe") != 0 && strcmp(arch, "granitehybrid") != 0 &&
        strcmp(arch, "jamba") != 0 && !arch_is_lfm2(arch) && strcmp(arch, "zamba2") != 0 &&
        !inkling2_arch(arch))
        cfg->n_kv_heads = (int)gguf_meta_u32(hdr, kv_head_key, (uint32_t)cfg->n_heads);
    if ((strcmp(arch, "mamba") == 0 || strcmp(arch, "mamba2") == 0 ||
         strcmp(arch, "rwkv7") == 0 || strcmp(arch, "rwkv6") == 0) && cfg->n_kv_heads <= 0)
        cfg->n_kv_heads = cfg->n_heads;
    /* 2026-11-10: attention divides n_heads by n_kv_heads and maps head h to
     * KV head h / (n_heads / n_kv_heads); 0 raised SIGFPE and a count that
     * does not divide n_heads indexed past the KV cache. */
    if (cfg->n_kv_heads <= 0 || cfg->n_heads % cfg->n_kv_heads != 0) {
        fprintf(stderr, "[gguf_loader] %s: attention.head_count_kv %d must divide "
                        "attention.head_count %d\n", arch, cfg->n_kv_heads, cfg->n_heads);
        return TN_ERR_INVALID_CONFIG;
    }
    cfg->seq_len    = (int)gguf_meta_u32(hdr, ctx_key,     4096);
    cfg->vocab_size = (int)gguf_meta_u32(hdr, vocab_key,   0);

    /* Vocab size fallback: read from token_embd.weight tensor (dims[1] = rows) */
    if (cfg->vocab_size <= 0) {
        const GGUFTensor *embd = gguf_find_tensor(hdr, "token_embd.weight");
        if (embd && embd->n_dims >= 2)
            cfg->vocab_size = (int)embd->dims[1];
    }
    /* A DFlash draft has no embedding: its vocabulary is its tokenizer's
     * (the target's, which the converter copies). */
    if (cfg->vocab_size <= 0 && strcmp(arch, "dflash") == 0)
        cfg->vocab_size = (int)gguf_meta_array_count(hdr, "tokenizer.ggml.tokens");
    if (cfg->vocab_size <= 0) {
        fprintf(stderr, "[gguf_loader] cannot determine vocab_size\n");
        return TN_ERR_INVALID_CONFIG;
    }

    /* rope_theta: stored as FLOAT32 in GGUF, not uint32 — scan meta manually */
    cfg->rope_theta = 10000.0f;
    for (uint64_t i = 0; i < hdr->n_meta; i++) {
        if (strcmp(hdr->meta[i].key, rope_key) == 0) {
            if (hdr->meta[i].val_type == GGUF_VAL_FLOAT32)
                cfg->rope_theta = hdr->meta[i].val.f32;
            else if (hdr->meta[i].val_type == GGUF_VAL_UINT32)
                cfg->rope_theta = (float)hdr->meta[i].val.u32;
            break;
        }
    }

    cfg->scale_mode    = 1; /* non-ternary float path */
    cfg->act_type      = 0; /* SiLU */
    /* Rotary pair layout follows the architecture (llama.cpp convention):
     * llama-family GGUFs have Q/K permuted for NORM; Qwen/Phi/Gemma/BitNet/...
     * keep NEOX. 2026-10-18: everything used NORM before — wrong for those. */
    cfg->rope_layout   = rope_layout_for_arch(hdr->arch);
    /* Llama 3.1+ frequency factors (rope_freqs.weight, one F32 per rotary
     * pair). Ignored before 2026-11-15, which changed long-context output;
     * a tensor of another type or size is refused rather than misread. */
    {
        const GGUFTensor *rf = gguf_find_tensor(hdr, "rope_freqs.weight");
        if (rf) {
            uint64_t n = tensor_elems(rf), want = (uint64_t)(cfg->dim / (cfg->n_heads > 0 ? cfg->n_heads : 1)) / 2;
            char kl[128];
            snprintf(kl, sizeof(kl), "%s.rope.dimension_count", hdr->arch);
            uint32_t rot = gguf_meta_u32(hdr, kl, 0);
            if (rot > 0) want = rot / 2;
            if (rf->type != GGUF_TYPE_F32 || n != want || !rf->data) {
                fprintf(stderr, "[gguf_loader] rope_freqs.weight must be %llu F32 values "
                                "(got %llu of type %d)\n", (unsigned long long)want,
                        (unsigned long long)n, (int)rf->type);
                return TN_ERR_INVALID_WEIGHTS;
            }
            cfg->rope_freq_factors = (const float *)rf->data;
            cfg->rope_n_freq_factors = (int)n;
        }
    }
    /* BitNet b1.58 GGUF (arch "bitnet-b1.58", bitnet.cpp's I2_S release):
     * squared-ReLU FFN and matrix-scaled ternary projections. */
    if (strncmp(hdr->arch, "bitnet", 6) == 0) {
        cfg->act_type   = 1; /* ReLU2 */
        cfg->scale_mode = 0;
    }
    if (arch_is_gemma(hdr->arch)) {
        TernaryError ge = arch_is_gemma4_layer(hdr->arch) ? gemma4_config(cfg, hdr)
                                                           : gemma_config(cfg, hdr);
        if (ge != TN_OK) return ge;
    }
    if (arch_is_phi(hdr->arch)) {
        TernaryError pe = phi3_config(cfg, hdr);
        if (pe != TN_OK) return pe;
    }
    /* Phi-3.5-MoE's norms are LayerNorms with biases and rms_norm_eps
     * (transformers modeling_phimoe.py nn.LayerNorm); llama.cpp's phi3.cpp
     * runs RMSNorm plus the bias. */
    if (strcmp(hdr->arch, "phimoe") == 0) cfg->layer_norm = 1;
    /* Inkling 2: the tables are padded past the vocabulary; only the
     * tokenizer's vocab_size_unpadded rows are read (llama.cpp drops the
     * padded logits). Then the final soft cap. */
    if (inkling2_arch(hdr->arch)) {
        char k[128];
        snprintf(k, sizeof(k), "%s.vocab_size_unpadded", hdr->arch);
        const int unp = (int)gguf_meta_u32(hdr, k, 0);
        if (unp <= 0 || unp > cfg->vocab_size) {
            fprintf(stderr, "[gguf_loader] inkling2_loop: vocab_size_unpadded %d must be in "
                            "1..vocab_size %d\n", unp, cfg->vocab_size);
            return TN_ERR_INVALID_CONFIG;
        }
        cfg->vocab_size = unp;
        snprintf(k, sizeof(k), "%s.final_logit_softcapping", hdr->arch);
        cfg->final_softcap = gguf_meta_f32(hdr, k, 0.0f);
        if (!(cfg->final_softcap >= 0.0f)) return TN_ERR_INVALID_CONFIG;
    }
    if (strcmp(hdr->arch, "gpt-oss") == 0) {
        /* llama.cpp openai-moe.cpp: every other layer, from layer 0, slides
         * over attention.sliding_window positions; experts use the clamped
         * SwiGLU. */
        char k[128];
        snprintf(k, sizeof(k), "%s.attention.sliding_window", hdr->arch);
        cfg->swa_window  = (int)gguf_meta_u32(hdr, k, 0);
        cfg->swa_pattern = 2;
        cfg->act_type    = 3;
        /* NEOX pairs (llama.cpp llama_model_rope_type: OPENAI_MOE);
         * rope_layout_for_arch (math/rope.c) does not list gpt-oss. */
        cfg->rope_layout = ROPE_LAYOUT_NEOX;
    }
    if (strcmp(hdr->arch, "llama4") == 0) {
        TernaryError le = llama4_config(cfg, hdr);
        if (le != TN_OK) return le;
    }
    /* SmolLM3 (llama.cpp smollm3.cpp): every fourth layer, from layer 3,
     * has no RoPE; with attn_temp_scale 0 its queries keep their scale. */
    if (strcmp(hdr->arch, "smollm3") == 0) cfg->nope_step = 4;
    if (strcmp(hdr->arch, "dflash") == 0) {
        TernaryError de = dflash_config(cfg, hdr);
        if (de != TN_OK) return de;
    }
    if (strcmp(hdr->arch, "granite") == 0 || strcmp(hdr->arch, "granitemoe") == 0 ||
        strcmp(hdr->arch, "granitehybrid") == 0) {
        TernaryError ge = granite_config(cfg, hdr);
        if (ge != TN_OK) return ge;
    }
    if (arch_is_cohere(hdr->arch)) {
        TernaryError ce = cohere_config(cfg, hdr);
        if (ce != TN_OK) return ce;
    }
    /* OLMoE (llama.cpp olmoe.cpp): OLMo 2's QK-norm over all of Q and of
     * K, with the usual pre-norms. */
    if (strcmp(hdr->arch, "olmoe") == 0 || strcmp(hdr->arch, "minimax-m2") == 0)
        cfg->qk_norm_full = 1;
    /* MiniMax-M2 rotates the first rope.dimension_count dims of a head
     * (64 of 128), as Phi-3 does. */
    if (strcmp(hdr->arch, "minimax-m2") == 0) {
        TernaryError pe = phi3_config(cfg, hdr);
        if (pe != TN_OK) return pe;
    }
    if (strcmp(hdr->arch, "olmo2") == 0) {
        /* llama.cpp olmo2.cpp: QK-norm over all of Q and of K. OLMo 3's
         * sliding window (attention.sliding_window) is not implemented. */
        cfg->qk_norm_full = 1;
        char k[128];
        snprintf(k, sizeof(k), "%s.attention.sliding_window", hdr->arch);
        if (gguf_meta_u32(hdr, k, 0) > 0) {
            fprintf(stderr, "[gguf_loader] olmo2: attention.sliding_window (OLMo 3) is not "
                            "supported\n");
            return TN_ERR_UNSUPPORTED;
        }
    }
    if (strcmp(hdr->arch, "llama") == 0 || strcmp(hdr->arch, "starcoder2") == 0) {
        /* Mistral 7B v0.1 (config.json sliding_window 4096) and StarCoder2
         * (4096 in every bigcode checkpoint): every layer attends to its
         * last attention.sliding_window positions, as transformers and vLLM
         * run them. llama.cpp's converter writes no such key for
         * MistralForCausalLM or Starcoder2ForCausalLM and its llama and
         * starcoder2 graphs read none, so the GGUFs it makes run with full
         * attention here as there; a Hugging Face directory gets the key
         * from config.json. */
        char k[128];
        snprintf(k, sizeof(k), "%s.attention.sliding_window", hdr->arch);
        const GGUFMeta *sw = gguf_meta_find(hdr, k);
        if (sw && sw->val_type != GGUF_VAL_UINT32 && sw->val_type != GGUF_VAL_INT32) {
            fprintf(stderr, "[gguf_loader] %s: attention.sliding_window must be an "
                            "integer\n", hdr->arch);
            return TN_ERR_INVALID_CONFIG;
        }
        const int32_t win = sw ? (int32_t)gguf_meta_u32(hdr, k, 0) : 0;
        if (win < 0) {
            fprintf(stderr, "[gguf_loader] %s: negative attention.sliding_window\n", hdr->arch);
            return TN_ERR_INVALID_CONFIG;
        }
        cfg->swa_window  = win;
        cfg->swa_pattern = 0;
    }
    cfg->bos_token_id  = (int)gguf_meta_u32(hdr, "tokenizer.ggml.bos_token_id", (uint32_t)-1);
    cfg->eos_token_id  = (int)gguf_meta_u32(hdr, "tokenizer.ggml.eos_token_id", (uint32_t)-1);

    /* RMSNorm epsilon — DeepSeek uses 1e-6, most others use 1e-5 */
    {
        char eps_key[128];
        snprintf(eps_key, 128, "%s.attention.layer_norm_rms_epsilon", hdr->arch);
        cfg->rms_norm_eps = gguf_meta_f32(hdr, eps_key, 1e-5f);
        if (cfg->rms_norm_eps <= 0.0f || cfg->rms_norm_eps > 1e-3f)
            cfg->rms_norm_eps = 1e-5f; /* sanity clamp */
    }
    /* RWKV-7 and RWKV-6: LayerNorms everywhere (output_norm with a bias,
     * the other norms in rwkv7.c / rwkv6.c), their epsilon
     * attention.layer_norm_epsilon. */
    if (strcmp(hdr->arch, "rwkv7") == 0 || strcmp(hdr->arch, "rwkv6") == 0) {
        char ek[128];
        snprintf(ek, sizeof(ek), "%s.attention.layer_norm_epsilon", hdr->arch);
        cfg->layer_norm = 1;   /* output_norm is a LayerNorm with a bias */
        cfg->rms_norm_eps = gguf_meta_f32(hdr, ek, 1e-5f);
    }
    if (arch_gelu_layernorm(hdr->arch)) {
        /* llama.cpp phi2.cpp, starcoder2.cpp and falcon.cpp: LayerNorm
         * with biases and a gateless GELU FFN. The one pre-norm of Phi-2 and
         * Falcon feeds both the attention and the FFN, their outputs added
         * to the residual together; StarCoder2's blocks are sequential, each
         * with its own norm. Falcon-40B's second attention norm
         * (attn_norm_2) is not implemented. */
        char ek[128];
        snprintf(ek, sizeof(ek), "%s.attention.layer_norm_epsilon", hdr->arch);
        if (gguf_find_tensor(hdr, "blk.0.attn_norm_2.weight")) {
            fprintf(stderr, "[gguf_loader] %s: a second attention norm (attn_norm_2, "
                            "Falcon-40B) is not supported\n", hdr->arch);
            return TN_ERR_UNSUPPORTED;
        }
        /* Falcon-RW (1B/7B RefinedWeb) has projection biases, ALiBi and
         * sequential blocks; the falcon path runs Falcon-7B's layout only,
         * and llama.cpp's converter writes no key that tells them apart. */
        if (strcmp(hdr->arch, "falcon") == 0 &&
            (gguf_find_tensor(hdr, "blk.0.attn_qkv.bias") ||
             gguf_find_tensor(hdr, "blk.0.attn_output.bias") ||
             gguf_find_tensor(hdr, "blk.0.ffn_up.bias") ||
             gguf_meta_find(hdr, "falcon.attention.max_alibi_bias"))) {
            fprintf(stderr, "[gguf_loader] falcon: projection biases or ALiBi (the Falcon-RW "
                            "RefinedWeb layout) are not supported\n");
            return TN_ERR_UNSUPPORTED;
        }
        cfg->layer_norm   = 1;
        cfg->parallel_ffn = arch_parallel_block(hdr->arch);
        cfg->act_type     = 2;
        cfg->rms_norm_eps = gguf_meta_f32(hdr, ek, 1e-5f);
        if (!(cfg->rms_norm_eps > 0.0f && cfg->rms_norm_eps <= 1e-3f)) {
            fprintf(stderr, "[gguf_loader] %s: attention.layer_norm_epsilon %g out of range\n",
                    hdr->arch, (double)cfg->rms_norm_eps);
            return TN_ERR_INVALID_CONFIG;
        }
    }
    /* Embedding models: pooling type; encoders take LayerNorm's epsilon
     * (layer_norm_epsilon, 1e-12 for BERT) instead of the RMSNorm one. */
    {
        char pk[128];
        snprintf(pk, sizeof(pk), "%s.pooling_type", hdr->arch);
        cfg->pooling = (int)gguf_meta_u32(hdr, pk, 0);
        cfg->is_encoder = arch_is_encoder(hdr->arch);
        cfg->sep_token_id = (int)gguf_meta_u32(hdr, "tokenizer.ggml.seperator_token_id", (uint32_t)-1);
        const GGUFMeta *ae = gguf_meta_find(hdr, "tokenizer.ggml.add_eos_token");
        cfg->add_eos_token = ae && ae->val_type == GGUF_VAL_BOOL && ae->val.boolean;
        /* llama.cpp's default is on for WordPiece, off otherwise. */
        const GGUFMeta *as = gguf_meta_find(hdr, "tokenizer.ggml.add_sep_token");
        const char *tm = gguf_meta_str(hdr, "tokenizer.ggml.model");
        cfg->add_sep_token = as && as->val_type == GGUF_VAL_BOOL ? as->val.boolean
                                                                  : tm && strcmp(tm, "bert") == 0;
        /* pooling_type rank on a decoder: llama.cpp builds a causal
         * reranker's head (last token, softmax) for qwen3 alone. */
        if (!cfg->is_encoder && cfg->pooling == ENC_POOL_RANK && strcmp(hdr->arch, "qwen3") != 0) {
            fprintf(stderr, "[gguf_loader] %s: pooling_type rank (a causal reranker) is "
                            "supported for qwen3 only\n", hdr->arch);
            return TN_ERR_UNSUPPORTED;
        }
        if (cfg->is_encoder) {
            /* NeoBERT and EuroBERT: RMSNorm's epsilon (1e-5 on both). */
            const int rms = arch_is_rms_encoder(hdr->arch);
            snprintf(pk, sizeof(pk), "%s.attention.%s", hdr->arch,
                     rms ? "layer_norm_rms_epsilon" : "layer_norm_epsilon");
            cfg->rms_norm_eps = gguf_meta_f32(hdr, pk, rms ? 1e-6f : 1e-12f);
            if (cfg->pooling < ENC_POOL_MEAN || cfg->pooling > ENC_POOL_LAST) cfg->pooling = ENC_POOL_MEAN;
        }
        if (strcmp(hdr->arch, "modern-bert") == 0) {
            /* llama.cpp modern-bert.cpp: symmetric windows on every layer
             * but each swa_pattern-th (from layer 0), their own RoPE base. */
            snprintf(pk, sizeof(pk), "%s.attention.sliding_window", hdr->arch);
            cfg->swa_window = (int)gguf_meta_u32(hdr, pk, 0);
            snprintf(pk, sizeof(pk), "%s.attention.sliding_window_pattern", hdr->arch);
            cfg->swa_pattern = (int)gguf_meta_u32(hdr, pk, 3);
            snprintf(pk, sizeof(pk), "%s.rope.freq_base_swa", hdr->arch);
            cfg->rope_theta_swa = gguf_meta_f32(hdr, pk, cfg->rope_theta);
        }
    }

    /* ── YaRN RoPE scaling parameters ─────────────────────────────────── */
    /* Build arch-prefixed keys for rope.scaling.* */
    char scale_key[128], scale_type_key[128], log_mul_key[128], orig_ctx_key[128];
    snprintf(scale_key,     128,     "%s.rope.scaling.factor",                   hdr->arch);
    snprintf(scale_type_key,128, "%s.rope.scaling.type",                    hdr->arch);
    snprintf(log_mul_key,   128,    "%s.rope.scaling.yarn_log_multiplier",      hdr->arch);
    snprintf(orig_ctx_key,  128,   "%s.rope.scaling.original_context_length",  hdr->arch);

    float rope_scale_factor = gguf_meta_f32(hdr, scale_key, 1.0f);
    const char *scale_type  = gguf_meta_str(hdr, scale_type_key);
    float yarn_log_mul      = gguf_meta_f32(hdr, log_mul_key, 0.0f);
    int   orig_ctx          = (int)gguf_meta_u32(hdr, orig_ctx_key, (uint32_t)cfg->seq_len);

    /* freq_scale = 1/factor; ext_factor=1 for yarn scaling, 0 otherwise */
    cfg->rope_freq_scale      = (rope_scale_factor > 1.0f) ? (1.0f / rope_scale_factor) : 1.0f;
    cfg->rope_yarn_ext_factor = (scale_type && strcmp(scale_type, "yarn") == 0) ? 1.0f : 0.0f;
    cfg->rope_orig_ctx_len    = (orig_ctx > 0) ? orig_ctx : cfg->seq_len;
    cfg->rope_yarn_beta_fast  = 32.0f;
    cfg->rope_yarn_beta_slow  = 1.0f;
    /* Store raw yarn_log_multiplier for kq_scale computation in attention.
     * Used as: mscale_kq = 1 + rope_yarn_log_mul * ln(factor)
     * then:    iscale = mscale_kq^2 / sqrt(head_dim)  (matches llama.cpp deepseek2.cpp) */
    cfg->rope_yarn_log_mul = yarn_log_mul;

    /* rope_yarn_attn_factor is the RoPE amplitude passed to ggml_rope_ext.
     * In our rope code: mscale = attn_factor * (1 + 0.1 * ln(1/freq_scale))
     * To match llama.cpp (RoPE mscale = 1.0 for DeepSeek YaRN):
     *   attn_factor = 1 / (1 + 0.1 * ln(factor))
     * so that: attn_factor * (1 + 0.1 * ln(factor)) = 1.0
     * This cancels out the YaRN correction and applies no amplitude scaling to RoPE,
     * consistent with llama.cpp's deepseek2 approach where kq_scale carries mscale^2. */
    /* 2026-11-20: llama.cpp (llama-context.cpp) sets the amplitude to
     * get_mscale(f, m) / get_mscale(f, log_mul) / (1 + 0.1 ln f), with
     * get_mscale(f, m) = 1 + 0.1 m ln f and m = log_mul for deepseek2, 1
     * otherwise; without a log multiplier the second factor is 1, so the
     * net amplitude after rope.c's YaRN term is 1 + 0.1 ln f (GPT-OSS:
     * 1.35). Before, every YaRN file got the deepseek2 value (net 1). */
    if (cfg->rope_yarn_ext_factor != 0.0f && rope_scale_factor > 1.0f) {
        const float lnf = logf(rope_scale_factor);
        const float m = strcmp(hdr->arch, "deepseek2") == 0 ? yarn_log_mul : 1.0f;
        const float ratio = yarn_log_mul != 0.0f ? (1.0f + 0.1f * m * lnf) /
                                                   (1.0f + 0.1f * yarn_log_mul * lnf)
                                                 : 1.0f + 0.1f * lnf;
        cfg->rope_yarn_attn_factor = ratio / (1.0f + 0.1f * lnf);
    } else {
        cfg->rope_yarn_attn_factor = 1.0f;
    }
    /* rope.scaling.attn_factor (Phi-3 LongRoPE: 1.19) scales every rotated
     * Q and K value, on top of the YaRN term (llama.cpp llama-context.cpp:
     * yarn_attn_factor *= rope_attn_factor). */
    {
        char ak[128];
        snprintf(ak, sizeof(ak), "%s.rope.scaling.attn_factor", hdr->arch);
        float af = gguf_meta_f32(hdr, ak, 1.0f);
        if (!(af > 0.0f && af < 16.0f)) {
            fprintf(stderr, "[gguf_loader] %s out of range: %g\n", ak, (double)af);
            return TN_ERR_INVALID_CONFIG;
        }
        cfg->rope_yarn_attn_factor *= af;
    }

    return TN_OK;
}

/* ── MoE router weighting keys (2026-10-21) ─────────────────────────────────
 * Reads <arch>.expert_gating_func / expert_weights_norm / expert_weights_scale
 * with llama.cpp's per-arch defaults (see MoEConfig). An unsupported gating
 * function falls back to the default with a warning instead of silently
 * misrouting. */
/* Inkling 2's full-attention layer visits: the full layers outside the
 * loop core once, those inside it loop.count times. */
static int inkling2_full_visits(const GGUFHeader *hdr) {
    char k[128];
    snprintf(k, sizeof(k), "%s.attention.sliding_window_pattern", hdr->arch);
    GGUFValType et;
    const uint8_t *pat = (const uint8_t *)gguf_meta_array_data(hdr, k, &et);
    if (!pat || et != GGUF_VAL_BOOL) return 0;
    const uint64_t n = gguf_meta_array_count(hdr, k);
    snprintf(k, sizeof(k), "%s.loop.start", hdr->arch);
    const uint64_t a = gguf_meta_u32(hdr, k, 0);
    snprintf(k, sizeof(k), "%s.loop.end", hdr->arch);
    const uint64_t b = gguf_meta_u32(hdr, k, 0);
    snprintf(k, sizeof(k), "%s.loop.count", hdr->arch);
    const int passes = (int)gguf_meta_u32(hdr, k, 1);
    int full = 0;
    for (uint64_t l = 0; l < n; l++)
        if (!pat[l]) full += l >= a && l < b ? passes : 1;
    return full;
}

static void moe_config_read_gating(MoEConfig *mc, const GGUFHeader *hdr,
                                   int default_gating, int default_norm) {
    char k[128];
    snprintf(k, sizeof(k), "%s.expert_gating_func", hdr->arch);
    int g = (int)gguf_meta_u32(hdr, k, 0);
    if (g == 0) g = default_gating;
    if (g != MOE_GATING_SOFTMAX && g != MOE_GATING_SIGMOID) {
        fprintf(stderr, "[gguf_loader] %s: expert_gating_func=%d not supported, "
                        "using softmax\n", hdr->arch, g);
        g = MOE_GATING_SOFTMAX;
    }
    mc->expert_gating_func = g;

    snprintf(k, sizeof(k), "%s.expert_weights_norm", hdr->arch);
    const GGUFMeta *m = gguf_meta_find(hdr, k);
    mc->expert_weights_norm = default_norm;
    if (m && m->val_type == GGUF_VAL_BOOL) mc->expert_weights_norm = m->val.boolean ? 1 : 0;
    else if (m) mc->expert_weights_norm = gguf_meta_u32(hdr, k, (uint32_t)default_norm) ? 1 : 0;

    snprintf(k, sizeof(k), "%s.expert_weights_scale", hdr->arch);
    mc->expert_weights_scale = gguf_meta_f32(hdr, k, 0.0f);
}

/* ── Independent-head-width attention limits (2026-11-10) ─────────────────
 * qwen3moe_attention_forward() works in fixed static buffers
 * (QWEN3MOE_MAX_*). A file whose head count or attention.key_length went
 * past them overflowed those buffers: any llama/qwen2/qwen3/bitnet file with
 * a key_length other than dim/n_heads runs that attention, so the check
 * covers it as well as qwen3moe. */
static TernaryError wide_head_shape_check(const GGUFHeader *hdr, uint32_t heads,
                                          uint32_t head_dim) {
    char k[128];
    snprintf(k, sizeof(k), "%s.attention.head_count_kv", hdr->arch);
    /* Gemma 4 31B lists one count per layer: the largest bounds them all. */
    uint64_t kv = gguf_meta_array_count(hdr, k) > 0 ? (uint64_t)meta_array_max(hdr, k)
                                                    : gguf_meta_u32(hdr, k, heads);
    if (heads <= QWEN3MOE_MAX_HEADS && head_dim <= QWEN3MOE_MAX_HEAD_DIM &&
        (uint64_t)heads * head_dim <= QWEN3MOE_MAX_Q_WIDTH &&
        kv * head_dim <= QWEN3MOE_MAX_KV_WIDTH)
        return TN_OK;
    fprintf(stderr, "[gguf_loader] %s: attention shape (%u heads, %llu KV heads, head width %u) "
                    "is larger than supported: at most %d heads, head width %d, "
                    "heads x width %d, KV heads x width %d\n",
            hdr->arch, heads, (unsigned long long)kv, head_dim, QWEN3MOE_MAX_HEADS,
            QWEN3MOE_MAX_HEAD_DIM, QWEN3MOE_MAX_Q_WIDTH, QWEN3MOE_MAX_KV_WIDTH);
    return TN_ERR_UNSUPPORTED;
}

/* Same for qwen35_attention.c's static buffers (Q35_MAX_*). */
static TernaryError qwen35_shape_check(const GGUFHeader *hdr, const MoEConfig *mc) {
    char k[128];
    snprintf(k, sizeof(k), "%s.attention.head_count", hdr->arch);
    uint64_t heads = gguf_meta_u32(hdr, k, 0);
    snprintf(k, sizeof(k), "%s.attention.head_count_kv", hdr->arch);
    uint64_t kv = gguf_meta_u32(hdr, k, (uint32_t)heads);
    uint64_t hd = (uint64_t)mc->attn_head_dim, st = (uint64_t)mc->ssm_state_size;
    uint64_t inner = (uint64_t)mc->ssm_inner_size;
    uint64_t conv = 2 * (uint64_t)mc->ssm_group_count * st + inner;
    if (heads <= Q35_MAX_HEADS && hd <= Q35_MAX_HEAD_DIM && 2 * heads * hd <= Q35_MAX_Q_WIDTH &&
        kv * hd <= Q35_MAX_KV_WIDTH && st <= Q35_MAX_HEAD_DIM && inner <= Q35_MAX_KV_WIDTH &&
        conv <= Q35_MAX_CONV_DIM && (uint64_t)mc->ssm_time_step_rank <= Q35_MAX_HEADS &&
        (uint64_t)mc->ssm_time_step_rank * st == inner)   /* value heads x state = inner */
        return TN_OK;
    fprintf(stderr, "[gguf_loader] qwen35: attention/ssm shape is larger than supported "
                    "(%llu heads, %llu KV heads, head width %llu, ssm state %llu, inner %llu, "
                    "groups %d, time_step_rank %d): at most %d heads, head width %d, "
                    "2 x heads x width %d, KV heads x width %d, ssm state %d, inner %d, "
                    "conv width %d, time_step_rank %d; time_step_rank x state = inner\n",
            (unsigned long long)heads, (unsigned long long)kv, (unsigned long long)hd,
            (unsigned long long)st, (unsigned long long)inner, mc->ssm_group_count,
            mc->ssm_time_step_rank, Q35_MAX_HEADS, Q35_MAX_HEAD_DIM, Q35_MAX_Q_WIDTH,
            Q35_MAX_KV_WIDTH, Q35_MAX_HEAD_DIM, Q35_MAX_KV_WIDTH, Q35_MAX_CONV_DIM, Q35_MAX_HEADS);
    return TN_ERR_UNSUPPORTED;
}

/* Qwen4's sparse attention (transformer/qwen4_qsa.h): the indexer's
 * shape and its one block size, as llama.cpp qwen4exp.cpp's
 * load_arch_hparams checks it. No attention.compress_ratios, or all 0:
 * no indexer. */
static TernaryError qwen4_qsa_config(const GGUFHeader *hdr, MoEConfig *mc, int n_layers) {
    char k[128];
#define MK(suffix) (snprintf(k, sizeof(k), "%s." suffix, hdr->arch), k)
    const uint64_t n = gguf_meta_array_count(hdr, MK("attention.compress_ratios"));
    GGUFValType et;
    const void *cr = n ? gguf_meta_array_data(hdr, k, &et) : NULL;
    if (cr && (n < (uint64_t)n_layers || (et != GGUF_VAL_INT32 && et != GGUF_VAL_UINT32))) {
        fprintf(stderr, "[gguf_loader] qwen4exp: attention.compress_ratios must hold an "
                        "integer for each of the %d layers\n", n_layers);
        return TN_ERR_INVALID_CONFIG;
    }
    int ratio = 0;
    for (int l = 0; cr && l < n_layers; l++) {
        const int r = meta_array_at(hdr, k, l);
        if (r == 0) continue;
        if (r < 2 || (ratio && r != ratio) || !q35_layer_is_full_attn(mc, l)) {
            fprintf(stderr, "[gguf_loader] qwen4exp: compress ratio %d at layer %d: the "
                            "full-attention layers must share one ratio above 1\n", r, l);
            return TN_ERR_UNSUPPORTED;
        }
        ratio = r;
    }
    if (ratio == 0) return TN_OK;
    mc->qsa_heads = (int)gguf_meta_u32(hdr, MK("attention.indexer.head_count"), 0);
    mc->qsa_dim   = (int)gguf_meta_u32(hdr, MK("attention.indexer.key_length"), 0);
    mc->qsa_top_k = (int)gguf_meta_u32(hdr, MK("attention.indexer.top_k"), 0);
#undef MK
    if (mc->qsa_heads < 1 || mc->qsa_heads > Q35_MAX_HEADS || mc->qsa_dim < 2 ||
        mc->qsa_dim > Q35_MAX_HEAD_DIM || mc->qsa_dim % 2 || mc->attn_rope_dim > mc->qsa_dim ||
        mc->qsa_top_k < ratio || mc->qsa_top_k % ratio || mc->qsa_top_k > (1 << 24)) {
        fprintf(stderr, "[gguf_loader] qwen4exp: indexer head_count %d, key_length %d (even, "
                        "at least the rotary width %d, at most %d), top_k %d (a multiple of "
                        "the compress ratio %d) are not supported\n", mc->qsa_heads,
                mc->qsa_dim, mc->attn_rope_dim, Q35_MAX_HEAD_DIM, mc->qsa_top_k, ratio);
        return TN_ERR_UNSUPPORTED;
    }
    mc->qsa_ratio = ratio;
    return TN_OK;
}

/* MoE and MLA widths the forward pass assumes (2026-11-10; unchecked before,
 * so crafted metadata overflowed buffers): per-expert scores and picks live
 * in MOE_MAX_EXPERTS arrays (moe_router.c, moe_ffn.c); routed and shared
 * expert outputs, the MLA KV-compress / KV-expand / Q rows go into
 * RunState's hidden_dim-wide hb/hb2; the MLA value concat into the
 * dim-wide xb2; K-nope and V into a KV cache with dim/n_heads per head. */
#define MLA_MAX_WIDTH 4096
/* The absorbed path's head count and its products with the per-head widths
 * (q rows, the value concat, a k_b/v_b stack's rows) reach int arithmetic in
 * the loader and mla_attention.c: DeepSeek-V3 has 128 heads. */
#define MLA_MAX_HEADS 1024
#define MLA_MAX_HEADS_WIDTH (1u << 24)

/* OLMoE and Qwen2-MoE weight the top-k without renormalizing them, as
 * llama.cpp's graphs do whatever the file says: a file asking for
 * expert_weights_norm is refused rather than run without it. */
static TernaryError moe_norm_refused(const GGUFHeader *hdr) {
    fprintf(stderr, "[gguf_loader] %s: expert_weights_norm true is not supported for this "
                    "architecture\n", hdr->arch);
    return TN_ERR_UNSUPPORTED;
}

static TernaryError moe_shape_check(const GGUFHeader *hdr, const MoEConfig *mc) {
    char k[128];
#define MV(suffix, def) (snprintf(k, sizeof(k), "%s." suffix, hdr->arch), \
                         (uint64_t)gguf_meta_u32(hdr, k, (def)))
    const uint64_t dim = MV("embedding_length", 0);
    /* Gemma 4 lists feed_forward_length per layer: the widest bounds the experts. */
    snprintf(k, sizeof(k), "%s.feed_forward_length", hdr->arch);
    const uint64_t ff = (uint64_t)meta_array_max(hdr, k);
    const uint64_t heads = MV("attention.head_count", 0);
    snprintf(k, sizeof(k), "%s.attention.head_count_kv", hdr->arch);
    const uint64_t kv = gguf_meta_array_count(hdr, k) > 0
                      ? (uint64_t)meta_array_max(hdr, k)
                      : MV("attention.head_count_kv", (uint32_t)heads);
    /* The FFN buffers' width (config_from_gguf): Qwen2-MoE's is the wider
     * of feed_forward_length and the shared expert's; Qwen3.5-MoE has no
     * feed_forward_length, so an expert's and the shared expert's. */
    const int q35m = strcmp(hdr->arch, "qwen35moe") == 0 || strcmp(hdr->arch, "qwen3next") == 0 ||
                     strcmp(hdr->arch, "qwen4exp") == 0;
    const uint64_t shff = strcmp(hdr->arch, "qwen2moe") == 0 || q35m
                        ? MV("expert_shared_feed_forward_length", 0) : 0;
    const uint64_t eff = q35m ? MV("expert_feed_forward_length", 0) : 0;
    uint64_t hid = shff > ff ? shff : ff;
    if (eff > hid) hid = eff;
#undef MV
    const uint64_t eh = (uint64_t)(mc->expert_hidden_dim > 0 ? mc->expert_hidden_dim : 0);
    const uint64_t sh = mc->n_shared_experts <= 0 ? 0
                      : mc->shared_expert_hidden_dim > 0 ? (uint64_t)mc->shared_expert_hidden_dim
                      : (uint64_t)mc->n_shared_experts * eh;
    const char *bad = NULL;
    if (mc->num_experts <= 0 || mc->num_experts > MOE_MAX_EXPERTS) {
        fprintf(stderr, "[gguf_loader] %s: expert_count %d must be between 1 and %d\n",
                hdr->arch, mc->num_experts, MOE_MAX_EXPERTS);
        return TN_ERR_UNSUPPORTED;
    }
    if (mc->num_experts_per_tok <= 0 || mc->num_experts_per_tok > mc->num_experts)
        bad = "expert_used_count must be between 1 and expert_count";
    else if (eh == 0 || eh > hid)
        bad = "expert_feed_forward_length must be between 1 and feed_forward_length";
    else if (mc->n_shared_experts < 0 || sh > hid)
        bad = "the shared expert's width exceeds feed_forward_length";
    else if (mc->has_mla && mc->mla_absorbed) {
        /* The absorbed path sizes its own scratch (mla_attention.c); only
         * widths no model has are refused, before they size an allocation. */
        if (mc->qk_nope_head_dim <= 0 || mc->qk_rope_head_dim <= 0 || mc->v_head_dim <= 0 ||
            mc->kv_lora_rank <= 0 || mc->q_lora_rank < 0)
            bad = "MLA key/value/rope widths and kv_lora_rank must be positive";
        else if (mc->qk_rope_head_dim % 2 != 0)
            bad = "MLA rope.dimension_count must be even";
        else if (mc->qk_nope_head_dim > MLA_MAX_WIDTH || mc->qk_rope_head_dim > MLA_MAX_WIDTH ||
                 mc->v_head_dim > MLA_MAX_WIDTH || mc->kv_lora_rank > MLA_MAX_WIDTH ||
                 mc->q_lora_rank > 4 * MLA_MAX_WIDTH)
            bad = "MLA widths past 4096 (query LoRA past 16384)";
        else if (heads == 0 || heads > MLA_MAX_HEADS ||
                 heads * (uint64_t)(mc->qk_nope_head_dim + mc->qk_rope_head_dim) >
                     MLA_MAX_HEADS_WIDTH ||
                 heads * (uint64_t)mc->v_head_dim > MLA_MAX_HEADS_WIDTH ||
                 heads * (uint64_t)mc->kv_lora_rank > MLA_MAX_HEADS_WIDTH)
            bad = "MLA head_count must be between 1 and 1024, and heads x (key, value or "
                  "kv_lora_rank) width at most 2^24";
    }
    else if (mc->has_mla) {
        const uint64_t nope = (uint64_t)mc->qk_nope_head_dim, rope = (uint64_t)mc->qk_rope_head_dim;
        const uint64_t v = (uint64_t)mc->v_head_dim, lora = (uint64_t)mc->kv_lora_rank;
        const uint64_t head = heads ? dim / heads : 0;
        if (mc->qk_nope_head_dim <= 0 || mc->qk_rope_head_dim <= 0 || mc->v_head_dim <= 0 ||
            mc->kv_lora_rank <= 0)
            bad = "MLA key/value/rope widths and kv_lora_rank must be positive";
        else if (lora + rope > hid || kv * (nope + v) > hid || heads * (nope + rope) > hid)
            bad = "MLA kv_lora_rank + rope, KV heads x (key + value) or heads x key width "
                  "exceeds feed_forward_length";
        else if (heads * v > dim || nope > head || v > head)
            bad = "MLA value or key width exceeds embedding_length / head_count";
    }
    if (!bad) return TN_OK;
    fprintf(stderr, "[gguf_loader] %s: %s\n", hdr->arch, bad);
    return TN_ERR_UNSUPPORTED;
}

/* ── Routed experts in the generic loader (2026-11-16, llama only) ───────
 * Mixtral and the other MixtralForCausalLM conversions (llama.cpp
 * src/models/llama.cpp, build_moe_ffn with SILU, norm_w = true, softmax):
 * every layer routes; softmax over all experts, top-k, the k weights
 * renormalized to sum to 1; no shared experts. Experts are
 * feed_forward_length wide unless the file says otherwise (Mixtral files
 * carry no expert_feed_forward_length). Parts of other MoE designs that
 * could appear in such a file are refused, not ignored. Reads the header
 * only. */
/* Llama 4's experts (llama.cpp llama4.cpp, build_moe_ffn for LLM_ARCH_LLAMA4):
 * every interleave_moe_layer_step-th layer routes; top-k on the raw router
 * logits, each pick weighted by the sigmoid of its logit, not renormalized,
 * and that weight scales the expert's input; one shared expert of the
 * expert width in every MoE layer. The other layers are dense SwiGLU of
 * feed_forward_length. */
static TernaryError llama4_moe_config(MoEConfig *mc, const GGUFHeader *hdr) {
    char k[128];
#define MK(suffix) (snprintf(k, sizeof(k), "%s." suffix, hdr->arch), k)
    mc->num_experts         = (int)gguf_meta_u32(hdr, MK("expert_count"), 0);
    mc->num_experts_per_tok = (int)gguf_meta_u32(hdr, MK("expert_used_count"), 0);
    mc->expert_hidden_dim   = (int)gguf_meta_u32(hdr, MK("expert_feed_forward_length"), 0);
    mc->moe_layer_step      = (int)gguf_meta_u32(hdr, MK("interleave_moe_layer_step"), 0);
#undef MK
    if (mc->moe_layer_step <= 0) {
        fprintf(stderr, "[gguf_loader] llama4: missing interleave_moe_layer_step\n");
        return TN_ERR_INVALID_CONFIG;
    }
    mc->expert_gating_func  = MOE_GATING_LLAMA4;
    mc->expert_weights_norm = 0;
    mc->expert_weights_scale = 0.0f;
    mc->weight_before_ffn   = 1;
    mc->n_shared_experts    = 1;
    mc->shared_expert_hidden_dim = mc->expert_hidden_dim;
    mc->first_k_dense_replace = 0;
    mc->is_moe = true;
    return moe_shape_check(hdr, mc);
}

/* Qwen3.5-MoE's experts (llama.cpp qwen35moe.cpp), on top of the qwen35
 * hybrid config: every layer routed, softmax top-k renormalized (times
 * expert_weights_scale when given), and a shared SwiGLU expert of
 * expert_shared_feed_forward_length rows scaled by
 * sigmoid(ffn_gate_inp_shexp . x) when the file has one. */
static TernaryError qwen35moe_config(MoEConfig *mc, const GGUFHeader *hdr) {
    char k[128];
#define MK(suffix) (snprintf(k, sizeof(k), "%s." suffix, hdr->arch), k)
    mc->num_experts         = (int)gguf_meta_u32(hdr, MK("expert_count"), 0);
    mc->num_experts_per_tok = (int)gguf_meta_u32(hdr, MK("expert_used_count"), 0);
    mc->expert_hidden_dim   = (int)gguf_meta_u32(hdr, MK("expert_feed_forward_length"), 0);
    const uint32_t shff = gguf_meta_u32(hdr, MK("expert_shared_feed_forward_length"), 0);
#undef MK
    if (mc->num_experts <= 0 || mc->num_experts_per_tok <= 0 ||
        mc->num_experts_per_tok > mc->num_experts || mc->expert_hidden_dim <= 0) {
        fprintf(stderr, "[gguf_loader] qwen35moe: missing/invalid expert_count, "
                        "expert_used_count or expert_feed_forward_length\n");
        return TN_ERR_INVALID_CONFIG;
    }
    if (gguf_find_tensor(hdr, "blk.0.ffn_gate_up_exps.weight")) {
        fprintf(stderr, "[gguf_loader] qwen35moe: fused gate+up expert tensors "
                        "(ffn_gate_up_exps) are not supported\n");
        return TN_ERR_UNSUPPORTED;
    }
    moe_config_read_gating(mc, hdr, MOE_GATING_SOFTMAX, 1);
    if (shff > 0 && gguf_find_tensor(hdr, "blk.0.ffn_up_shexp.weight")) {
        mc->n_shared_experts = 1;
        mc->shared_expert_hidden_dim = (int)shff;
    }
    mc->first_k_dense_replace = 0;
    mc->is_moe = true;
    return moe_shape_check(hdr, mc);
}

static TernaryError generic_moe_config(MoEConfig *mc, const GGUFHeader *hdr) {
    char k[128];
    const char *why = NULL;
#define MK(suffix) (snprintf(k, sizeof(k), "%s." suffix, hdr->arch), k)
    mc->num_experts         = (int)gguf_meta_u32(hdr, MK("expert_count"), 0);
    mc->num_experts_per_tok = (int)gguf_meta_u32(hdr, MK("expert_used_count"), 0);
    uint32_t ff             = gguf_meta_u32(hdr, MK("feed_forward_length"), 0);
    /* Qwen2-MoE files without the key size an expert as feed_forward_length
     * over expert_used_count (llama.cpp qwen2moe.cpp load_arch_tensors). */
    const uint32_t ff_exp = strcmp(hdr->arch, "qwen2moe") == 0 && mc->num_experts_per_tok > 0
                          ? ff / (uint32_t)mc->num_experts_per_tok : ff;
    mc->expert_hidden_dim   = (int)gguf_meta_u32(hdr, MK("expert_feed_forward_length"), ff_exp);
    uint32_t gating         = gguf_meta_u32(hdr, MK("expert_gating_func"), 0);
    const int minimax = strcmp(hdr->arch, "minimax-m2") == 0;
    if (gating != 0 && gating != MOE_GATING_SOFTMAX && !(minimax && gating == MOE_GATING_SIGMOID))
        why = "expert_gating_func other than softmax (1) is not supported for this architecture";
    else if (strcmp(hdr->arch, "granitemoe") != 0 && strcmp(hdr->arch, "qwen2moe") != 0 &&
             (gguf_meta_u32(hdr, MK("expert_shared_count"), 0) > 0 ||
              gguf_find_tensor(hdr, "blk.0.ffn_up_shexp.weight")))
        why = "shared experts are not supported for this architecture";
    else if (gguf_meta_u32(hdr, MK("expert_group_count"), 0) > 1)
        why = "expert groups (expert_group_count) are not supported";
    else if (!minimax && gguf_find_tensor(hdr, "blk.0.exp_probs_b.bias"))
        why = "expert selection biases (exp_probs_b) are not supported";
    else if (strcmp(hdr->arch, "gemma4") != 0 &&
             gguf_find_tensor(hdr, "blk.0.ffn_gate_up_exps.weight"))
        why = "fused gate+up expert tensors (ffn_gate_up_exps) are not supported";
    else if (!gguf_find_tensor(hdr, "blk.0.ffn_gate_exps.weight") &&
             gguf_find_tensor(hdr, "blk.0.ffn_gate.0.weight"))
        why = "one tensor per expert (blk.N.ffn_gate.E.weight, older llama.cpp conversions) is "
              "not supported; use a file with stacked ffn_*_exps tensors";
#undef MK
    if (why) {
        fprintf(stderr, "[gguf_loader] %s: %s\n", hdr->arch, why);
        return TN_ERR_UNSUPPORTED;
    }
    if (strcmp(hdr->arch, "gpt-oss") == 0) {
        /* llama.cpp openai-moe.cpp hardcodes SOFTMAX_WEIGHT, no renormalization,
         * no scale, whatever the keys say. */
        mc->expert_gating_func = MOE_GATING_SOFTMAX_WEIGHT;
        mc->expert_weights_norm = 0;
        mc->expert_weights_scale = 0.0f;
        mc->first_k_dense_replace = 0;
        mc->is_moe = true;
        return moe_shape_check(hdr, mc);
    }
    if (strcmp(hdr->arch, "granitemoe") == 0) {
        /* llama.cpp granite.cpp (Granite-MoE): softmax top-k renormalized,
         * plus, in Granite-MoE-Shared, an ungated shared SwiGLU expert of
         * expert_shared_feed_forward_length rows added to the routed sum. */
        snprintf(k, sizeof(k), "%s.expert_shared_feed_forward_length", hdr->arch);
        const uint32_t shff = gguf_meta_u32(hdr, k, 0);
        if (shff > 0) {
            mc->n_shared_experts = 1;
            mc->shared_expert_hidden_dim = (int)shff;
        }
    }
    if (strcmp(hdr->arch, "qwen2moe") == 0) {
        /* llama.cpp qwen2moe.cpp: softmax top-k, not renormalized, times
         * expert_weights_scale when given, and in every layer a shared
         * SwiGLU expert of expert_shared_feed_forward_length rows
         * (feed_forward_length when absent) scaled by
         * sigmoid(ffn_gate_inp_shexp . x). */
        moe_config_read_gating(mc, hdr, MOE_GATING_SOFTMAX, 0);
        if (mc->expert_weights_norm) return moe_norm_refused(hdr);
        snprintf(k, sizeof(k), "%s.feed_forward_length", hdr->arch);
        const uint32_t ff = gguf_meta_u32(hdr, k, 0);
        snprintf(k, sizeof(k), "%s.expert_shared_feed_forward_length", hdr->arch);
        mc->n_shared_experts = 1;
        mc->shared_expert_hidden_dim = (int)gguf_meta_u32(hdr, k, ff);
        mc->first_k_dense_replace = 0;
        mc->is_moe = true;
        return moe_shape_check(hdr, mc);
    }
    if (strcmp(hdr->arch, "minimax-m2") == 0) {
        /* llama.cpp minimax-m2.cpp: DeepSeek-V3's routing: the gating of
         * expert_gating_func (sigmoid in the published files), the top-k
         * picked on the scores plus exp_probs_b, their unbiased scores
         * renormalized, times expert_weights_scale when given. */
        moe_config_read_gating(mc, hdr, MOE_GATING_SIGMOID, 1);
        mc->expert_weights_norm = 1;
        mc->first_k_dense_replace = 0;
        mc->is_moe = true;
        return moe_shape_check(hdr, mc);
    }
    if (strcmp(hdr->arch, "gemma4") == 0) {
        /* llama.cpp gemma4.cpp: softmax top-k renormalized, every layer
         * routed beside its dense FFN (transformer/gemma4.h). */
        mc->expert_gating_func = MOE_GATING_SOFTMAX;
        mc->expert_weights_norm = 1;
        mc->expert_weights_scale = 0.0f;
        mc->first_k_dense_replace = 0;
        mc->is_moe = true;
        return moe_shape_check(hdr, mc);
    }
    if (strcmp(hdr->arch, "olmoe") == 0) {
        /* llama.cpp olmoe.cpp: softmax over the router logits, the top-k
         * probabilities as they are (norm_w false), times
         * expert_weights_scale when the file has one. */
        moe_config_read_gating(mc, hdr, MOE_GATING_SOFTMAX, 0);
        if (mc->expert_weights_norm) return moe_norm_refused(hdr);
        mc->first_k_dense_replace = 0;
        mc->is_moe = true;
        return moe_shape_check(hdr, mc);
    }
    if (strcmp(hdr->arch, "phimoe") == 0) {
        /* Phi-3.5-MoE routes by sparsemixer (transformers
         * modeling_phimoe.py, vLLM phimoe.py), top-2. llama.cpp's phi3.cpp
         * renormalizes a softmax top-2 instead: the same experts, other
         * weights. The converter writes no gating keys. */
        if (mc->num_experts_per_tok != 2) {
            fprintf(stderr, "[gguf_loader] phimoe: expert_used_count %d (sparsemixer routes "
                            "2 experts)\n", mc->num_experts_per_tok);
            return TN_ERR_UNSUPPORTED;
        }
        mc->expert_gating_func = MOE_GATING_SPARSEMIXER;
        mc->expert_weights_norm = 0;
        mc->expert_weights_scale = 0.0f;
        mc->first_k_dense_replace = 0;
        mc->is_moe = true;
        return moe_shape_check(hdr, mc);
    }
    /* llama.cpp hardcodes this weighting for llama and reads none of the
     * three keys; a file whose keys ask for another one is refused. */
    moe_config_read_gating(mc, hdr, MOE_GATING_SOFTMAX, 1);
    if (!mc->expert_weights_norm ||
        (mc->expert_weights_scale != 0.0f && mc->expert_weights_scale != 1.0f)) {
        fprintf(stderr, "[gguf_loader] %s: expert_weights_norm false or an expert_weights_scale "
                        "(%g) is not supported for this architecture\n", hdr->arch,
                (double)mc->expert_weights_scale);
        return TN_ERR_UNSUPPORTED;
    }
    mc->first_k_dense_replace = 0;
    mc->is_moe = true;
    return moe_shape_check(hdr, mc);
}

/* ── moe_config_from_gguf() ───────────────────────────────────────────────── */

/* Gemma 4's attention shape (2026-12-02): the sliding layers' own head
 * width (attention.key_length_swa, at most the global one, value and
 * rotary widths equal to it, as llama.cpp requires). The per-layer KV head
 * counts are gemma4_kv_heads'; the experts of 26B-A4B are refused by
 * gguf_arch_check. */
static TernaryError gemma4_moe_config(MoEConfig *mc, const GGUFHeader *hdr) {
    char k[128];
#define MK(suffix) (snprintf(k, sizeof(k), "%s." suffix, hdr->arch), k)
    const uint32_t ks = gguf_meta_u32(hdr, MK("attention.key_length_swa"), 0);
    const uint32_t vs = gguf_meta_u32(hdr, MK("attention.value_length_swa"), ks);
    const uint32_t rs = gguf_meta_u32(hdr, MK("rope.dimension_count_swa"), ks);
    const uint32_t rd = gguf_meta_u32(hdr, MK("rope.dimension_count"), (uint32_t)mc->attn_head_dim);
#undef MK
    const char *why = NULL;
    if (!mc->has_qk_norm || ks == 0 || (int)ks > mc->attn_head_dim || ks % 2 != 0 ||
        vs != ks || rs != ks || rd != (uint32_t)mc->attn_head_dim)
        why = "this head-width layout (key_length_swa, value and rotary widths) is not "
              "supported";
    if (why) {
        fprintf(stderr, "[gguf_loader] gemma4: %s\n", why);
        return TN_ERR_UNSUPPORTED;
    }
    mc->attn_head_dim_swa = (int)ks;
    return TN_OK;
}

TernaryError moe_config_from_gguf(MoEConfig *mc, const GGUFHeader *hdr) {
    moe_config_init_dense(mc);

    if (strcmp(hdr->arch, "rwkv7") == 0 || strcmp(hdr->arch, "rwkv6") == 0) {
        mc->is_rwkv7 = 1;   /* the RWKV stack and its recurrent state, either version */
        return TN_OK;
    }
    if (strcmp(hdr->arch, "mamba") == 0) {
        /* Phase 22-SSM: Mamba-1. Key names per llama.cpp (mamba.ssm.*),
         * verified against a real mamba-130m-hf GGUF header dump. */
        char k[128];
#define MK(suffix) (snprintf(k, sizeof(k), "%s." suffix, hdr->arch), k)
        mc->ssm_conv_kernel    = (int)gguf_meta_u32(hdr, MK("ssm.conv_kernel"), 0);
        mc->ssm_inner_size     = (int)gguf_meta_u32(hdr, MK("ssm.inner_size"), 0);
        mc->ssm_state_size     = (int)gguf_meta_u32(hdr, MK("ssm.state_size"), 0);
        mc->ssm_time_step_rank = (int)gguf_meta_u32(hdr, MK("ssm.time_step_rank"), 0);
#undef MK
        if (mc->ssm_conv_kernel <= 0 || mc->ssm_inner_size <= 0 ||
            mc->ssm_state_size <= 0 || mc->ssm_time_step_rank <= 0) {
            fprintf(stderr, "[gguf_loader] mamba: missing/invalid ssm.* metadata\n");
            return TN_ERR_INVALID_CONFIG;
        }
        mc->is_ssm = 1;
        return TN_OK;
    }

    if (arch_is_nemo_stack(hdr->arch)) {
        /* Nemotron-H (2026-11-17): Mamba-2 + attention + latent MoE, the
         * layer kinds from the per-layer arrays (weights_from_gguf_nemotron_h).
         * Key names per llama.cpp's nemotron-h.cpp load_arch_hparams. */
        char k[128];
#define MK(suffix) (snprintf(k, sizeof(k), "%s." suffix, hdr->arch), k)
        mc->ssm_conv_kernel    = (int)gguf_meta_u32(hdr, MK("ssm.conv_kernel"), 0);
        mc->ssm_inner_size     = (int)gguf_meta_u32(hdr, MK("ssm.inner_size"), 0);
        mc->ssm_state_size     = (int)gguf_meta_u32(hdr, MK("ssm.state_size"), 0);
        mc->ssm_time_step_rank = (int)gguf_meta_u32(hdr, MK("ssm.time_step_rank"), 0);
        mc->ssm_group_count    = (int)gguf_meta_u32(hdr, MK("ssm.group_count"), 0);
        mc->attn_head_dim      = (int)gguf_meta_u32(hdr, MK("attention.key_length"), 0);
#undef MK
#define MK2(suffix) (snprintf(k, sizeof(k), "%s." suffix, hdr->arch), k)
        moe_config_read_gating(mc, hdr, MOE_GATING_SIGMOID, 0);
        const int nl = (int)gguf_meta_u32(hdr, MK2("block_count"), 0);
        for (int l = 0; l < nl; l++)
            mc->n_attn_layers += meta_array_at(hdr, MK2("attention.head_count_kv"), l) > 0;
        if (strcmp(hdr->arch, "lfm2") == 0 && nl <= 64)
            for (int l = 0; l < nl; l++)
                if (meta_array_at(hdr, MK2("attention.head_count_kv"), l) == 0)
                    mc->sconv_layers |= (uint64_t)1 << l;
        /* LFM2-MoE's routed layers (weights_from_gguf_nemotron_h); the
         * stack runs them itself (is_moe stays 0). */
        if (strcmp(hdr->arch, "lfm2moe") == 0) {
            mc->num_experts = (int)gguf_meta_u32(hdr, MK2("expert_count"), 0);
            mc->num_experts_per_tok = (int)gguf_meta_u32(hdr, MK2("expert_used_count"), 0);
            mc->expert_hidden_dim = (int)gguf_meta_u32(hdr, MK2("expert_feed_forward_length"), 0);
        }
        /* Inkling 2: a position's KV is that of its full-attention layer
         * visits (the sliding ones keep a fixed ring). */
        if (inkling2_arch(hdr->arch)) mc->n_attn_layers = inkling2_full_visits(hdr);
        mc->is_nemotron_h = 1;
#undef MK2
        return TN_OK;
    }

    if (strcmp(hdr->arch, "qwen35") == 0 || strcmp(hdr->arch, "qwen35moe") == 0 ||
        strcmp(hdr->arch, "qwen3next") == 0 || strcmp(hdr->arch, "qwen4exp") == 0) {
        /* Qwen3.5/3.6 hybrid Gated-DeltaNet + Gated-Attention.
         * Not MoE (is_moe/has_mla stay 0) — a distinct 3rd attention family,
         * gated purely by has_linear_attn. Key names verified against
         * llama.cpp src/models/qwen35.cpp + a real Ternary-Bonsai-27B-Q2_0.gguf
         * header dump (see docs/ai/decision-log.md). Qwen3.5-MoE (qwen35moe,
         * llama.cpp qwen35moe.cpp) has the same layers with a routed FFN in
         * every one: softmax top-k renormalized, plus a shared SwiGLU expert
         * scaled by sigmoid(ffn_gate_inp_shexp . x), as Qwen2-MoE's. */
        char k[128];
#define MK(suffix) (snprintf(k, sizeof(k), "%s." suffix, hdr->arch), k)
        mc->full_attention_interval = (int)gguf_meta_u32(hdr, MK("full_attention_interval"), 4);
        mc->attn_head_dim  = (int)gguf_meta_u32(hdr, MK("attention.key_length"), 0);
        mc->attn_rope_dim  = (int)gguf_meta_u32(hdr, MK("rope.dimension_count"), mc->attn_head_dim);
        mc->ssm_conv_kernel    = (int)gguf_meta_u32(hdr, MK("ssm.conv_kernel"), 4);
        mc->ssm_group_count    = (int)gguf_meta_u32(hdr, MK("ssm.group_count"), 0);
        mc->ssm_inner_size     = (int)gguf_meta_u32(hdr, MK("ssm.inner_size"), 0);
        mc->ssm_state_size     = (int)gguf_meta_u32(hdr, MK("ssm.state_size"), 0);
        mc->ssm_time_step_rank = (int)gguf_meta_u32(hdr, MK("ssm.time_step_rank"), 0);
#undef MK
        if (mc->attn_head_dim <= 0 || mc->ssm_group_count <= 0 ||
            mc->ssm_inner_size <= 0 || mc->ssm_state_size <= 0 ||
            mc->ssm_time_step_rank <= 0) {
            fprintf(stderr, "[gguf_loader] qwen35: missing/invalid ssm.* or "
                            "attention.key_length metadata\n");
            return TN_ERR_INVALID_CONFIG;
        }
        TernaryError se = qwen35_shape_check(hdr, mc);
        if (se != TN_OK) return se;
        mc->has_linear_attn = 1;
        /* Qwen3-Next (llama.cpp qwen3next.cpp): Qwen3.5-MoE's layers with a
         * q/k-head repeated over a block of v-heads, and beta and alpha in
         * one ssm_ba tensor grouped by q/k-head (weights_from_gguf_qwen35). */
        mc->q35_block_heads = strcmp(hdr->arch, "qwen3next") == 0;
        if (mc->q35_block_heads && mc->ssm_time_step_rank % mc->ssm_group_count != 0) {
            fprintf(stderr, "[gguf_loader] qwen3next: ssm.time_step_rank %d is not a multiple of "
                            "ssm.group_count %d\n", mc->ssm_time_step_rank, mc->ssm_group_count);
            return TN_ERR_INVALID_CONFIG;
        }
        if (strcmp(hdr->arch, "qwen4exp") == 0) {
            snprintf(k, sizeof(k), "%s.block_count", hdr->arch);
            const int nl = (int)gguf_meta_u32(hdr, k, 0);
            snprintf(k, sizeof(k), "%s.nextn_predict_layers", hdr->arch);
            TernaryError qe = qwen4_qsa_config(hdr, mc, nl - (int)gguf_meta_u32(hdr, k, 0));
            if (qe != TN_OK) return qe;
        }
        if (strcmp(hdr->arch, "qwen35") != 0) return qwen35moe_config(mc, hdr);
        return TN_OK;
    }

    /* Generic-path architectures whose head width is not dim/n_heads (e.g.
     * Qwen3-0.6B: key_length 128, 1024/16 = 64; Mistral-Nemo: 128 vs
     * 5120/32 = 160). attention.c derives head_dim from dim/n_heads, so these
     * run on the independent-head_dim attention of the Qwen3-MoE path
     * (q_rows-wide wq/wo, own KV cache; QK-norm only when the file has it)
     * with a dense FFN. 2026-10-19: qwen3 only, before that silent garbage;
     * 2026-11-10: every generic-path arch, and head widths the attention
     * cannot run are refused. */
    if (arch_uses_generic_loader(hdr->arch)) {
        char k[128];
#define MK(suffix) (snprintf(k, sizeof(k), "%s." suffix, hdr->arch), k)
        uint32_t emb   = gguf_meta_u32(hdr, MK("embedding_length"), 0);
        uint32_t heads = gguf_meta_u32(hdr, MK("attention.head_count"), 0);
        uint32_t kl    = gguf_meta_u32(hdr, MK("attention.key_length"), 0);
        uint32_t vl    = gguf_meta_u32(hdr, MK("attention.value_length"), 0);
        uint32_t rd    = gguf_meta_u32(hdr, MK("rope.dimension_count"), 0);
#undef MK
        uint32_t head  = kl ? kl : (heads ? emb / heads : 0);
        if (vl && vl != head) {
            fprintf(stderr, "[gguf_loader] %s: attention.value_length %u differs from the key "
                            "head width %u; separate K and V head widths are not supported\n",
                    hdr->arch, vl, head);
            return TN_ERR_UNSUPPORTED;
        }
        const int partial_ok = arch_is_phi(hdr->arch) || strcmp(hdr->arch, "minimax-m2") == 0;
        if (rd && rd != head && !(partial_ok && rd < head && rd % 2 == 0)) {
            fprintf(stderr, "[gguf_loader] %s: rope.dimension_count %u differs from the head "
                            "width %u; partial rotary embedding is not supported for this "
                            "architecture\n", hdr->arch, rd, head);
            return TN_ERR_UNSUPPORTED;
        }
        if (!kl && heads && arch_wide_attention(hdr->arch)) kl = emb / heads;
        if (kl > 0 && heads > 0 && (kl != emb / heads || arch_wide_attention(hdr->arch))) {
            TernaryError se = wide_head_shape_check(hdr, heads, kl);
            if (se != TN_OK) return se;
            mc->attn_head_dim = (int)kl;
            mc->has_qk_norm   = 1;
        }
        if (strcmp(hdr->arch, "gemma4") == 0) {
            TernaryError ge = gemma4_moe_config(mc, hdr);
            if (ge != TN_OK) return ge;
        }
        /* gguf_arch_check let experts through for llama only */
        snprintf(k, sizeof(k), "%s.expert_count", hdr->arch);
        if (strcmp(hdr->arch, "llama4") == 0) return llama4_moe_config(mc, hdr);
        if (gguf_meta_u32(hdr, k, 0) > 0 || gguf_find_tensor(hdr, "blk.0.ffn_gate_inp.weight"))
            return generic_moe_config(mc, hdr);
        return TN_OK;
    }

    if (strcmp(hdr->arch, "qwen3moe") == 0) {
        /* Qwen3-MoE (e.g. Qwen3-30B-A3B): routed MoE, no shared experts, no
         * leading dense layers (all layers routed), plain GQA attention with
         * per-head QK-norm — not MLA, gated purely by has_qk_norm. Key names
         * follow the same expert_count/expert_used_count/
         * expert_feed_forward_length convention as deepseek2 above; NOT yet
         * confirmed against a real Qwen3-30B-A3B GGUF header dump (no such
         * file available in this environment — see docs/ai/decision-log.md
         * and docs/ai/mistakes.md for the follow-up verification needed
         * before fully trusting these against a real file). */
        char k[128];
#define MK(suffix) (snprintf(k, sizeof(k), "%s." suffix, hdr->arch), k)
        mc->num_experts         = (int)gguf_meta_u32(hdr, MK("expert_count"), 0);
        mc->num_experts_per_tok = (int)gguf_meta_u32(hdr, MK("expert_used_count"), 0);
        mc->expert_hidden_dim   = (int)gguf_meta_u32(hdr, MK("expert_feed_forward_length"), 0);
        mc->attn_head_dim       = (int)gguf_meta_u32(hdr, MK("attention.key_length"), 0);
#undef MK
        mc->first_k_dense_replace    = 0; /* all layers routed */
        mc->n_shared_experts         = 0; /* no shared experts */
        mc->shared_expert_hidden_dim = 0;
        /* llama.cpp qwen3moe.cpp: softmax gating, norm_w hardcoded true */
        moe_config_read_gating(mc, hdr, MOE_GATING_SOFTMAX, 1);

        if (mc->num_experts <= 0 || mc->num_experts_per_tok <= 0 ||
            mc->expert_hidden_dim <= 0 || mc->attn_head_dim <= 0) {
            fprintf(stderr, "[gguf_loader] qwen3moe: missing/invalid expert_count / "
                            "expert_used_count / expert_feed_forward_length / "
                            "attention.key_length metadata\n");
            return TN_ERR_INVALID_CONFIG;
        }
        {
            snprintf(k, sizeof(k), "%s.attention.head_count", hdr->arch);
            TernaryError se = wide_head_shape_check(hdr, gguf_meta_u32(hdr, k, 0),
                                                    (uint32_t)mc->attn_head_dim);
            if (se != TN_OK) return se;
        }
        mc->is_moe      = true;
        mc->has_mla     = 0;
        mc->has_qk_norm = 1;
        return moe_shape_check(hdr, mc);
    }

    if (strcmp(hdr->arch, "deepseek2") != 0) return TN_OK;

    /* All keys use the model architecture prefix from the GGUF header */
    char k[128];
#define MK(suffix) (snprintf(k, sizeof(k), "%s." suffix, hdr->arch), k)

    mc->num_experts         = (int)gguf_meta_u32(hdr, MK("expert_count"),               64);
    mc->num_experts_per_tok = (int)gguf_meta_u32(hdr, MK("expert_used_count"),            6);
    mc->expert_hidden_dim   = (int)gguf_meta_u32(hdr, MK("expert_feed_forward_length"), 1408);
    mc->first_k_dense_replace=(int)gguf_meta_u32(hdr, MK("leading_dense_block_count"),   1);
    mc->n_shared_experts    = (int)gguf_meta_u32(hdr, MK("expert_shared_count"),          2);
    mc->kv_lora_rank        = (int)gguf_meta_u32(hdr, MK("attention.kv_lora_rank"),     512);
    mc->qk_rope_head_dim    = (int)gguf_meta_u32(hdr, MK("rope.dimension_count"),        64);
    mc->v_head_dim          = (int)gguf_meta_u32(hdr, MK("attention.value_length"),     128);

    /* qk_nope = total_key_length - rope_dim. In the split layout
     * key_length / value_length are the absorbed widths (latent + rope,
     * latent) and the per-head ones carry the _mla suffix (llama.cpp
     * llama_hparams::is_mla); a legacy file's key_length / value_length are
     * the per-head ones. The split layout runs absorbed, and so does a
     * legacy file with a query LoRA (load_mla_split_layer splits its
     * attn_kv_b): the fused path has no query LoRA. A legacy file without
     * one keeps the fused path, whose prompt steps are faster at long
     * contexts (5-171: V2-Lite pp4096 60 tok/s fused, 38 absorbed). */
    const int split = gguf_meta_find(hdr, MK("attention.key_length_mla")) != NULL;
    const int q_lora = gguf_find_tensor(hdr, "blk.0.attn_q_a.weight") != NULL;
    mc->mla_absorbed        = split || q_lora;
    int key_length          = (int)gguf_meta_u32(hdr, MK("attention.key_length"),       192);
    if (split) {
        key_length       = (int)gguf_meta_u32(hdr, MK("attention.key_length_mla"), 0);
        mc->v_head_dim   = (int)gguf_meta_u32(hdr, MK("attention.value_length_mla"), 0);
    }
    /* The query LoRA's width (the Lite models carry no rank key and an
     * attn_q). */
    if (q_lora) {
        mc->q_lora_rank = (int)gguf_meta_u32(hdr, MK("attention.q_lora_rank"), 0);
        if (mc->q_lora_rank <= 0) {
            fprintf(stderr, "[gguf_loader] deepseek2: attn_q_a without attention.q_lora_rank\n");
            return TN_ERR_INVALID_CONFIG;
        }
    }
    mc->qk_nope_head_dim    = key_length - mc->qk_rope_head_dim;
    if (mc->qk_nope_head_dim <= 0 && !mc->mla_absorbed) mc->qk_nope_head_dim = 128; /* fallback */

#undef MK

    /* shared hidden = n_shared * expert_hidden */
    mc->shared_expert_hidden_dim = mc->n_shared_experts * mc->expert_hidden_dim;

    /* llama.cpp deepseek2.cpp: gating from metadata, softmax when absent
     * (V2 / V2.5 GGUFs carry no gating key) except GLM-4.7-Flash (47 or 48
     * layers, a 154880-token vocabulary: sigmoid); norm defaults to false. */
    {
        snprintf(k, sizeof(k), "%s.block_count", hdr->arch);
        const uint32_t nl = gguf_meta_u32(hdr, k, 0);
        snprintf(k, sizeof(k), "%s.vocab_size", hdr->arch);
        const uint32_t nv = gguf_meta_u32(hdr, k, 0);
        const int glm47 = (nl == 47 || nl == 48) && nv == 154880;
        moe_config_read_gating(mc, hdr, glm47 ? MOE_GATING_SIGMOID : MOE_GATING_SOFTMAX, 0);
    }

    /* DeepSeek-V3 group-limited routing (llama-model.cpp: expert_count must
     * divide into the groups, and fewer groups are used than exist). */
    {
        char gk[128];
        snprintf(gk, sizeof(gk), "%s.expert_group_count", hdr->arch);
        mc->n_expert_groups = (int)gguf_meta_u32(hdr, gk, 0);
        snprintf(gk, sizeof(gk), "%s.expert_group_used_count", hdr->arch);
        mc->n_group_used = (int)gguf_meta_u32(hdr, gk, 0);
        if (mc->n_expert_groups > 1 &&
            (mc->num_experts % mc->n_expert_groups != 0 || mc->n_group_used <= 0 ||
             mc->n_group_used >= mc->n_expert_groups)) {
            fprintf(stderr, "[gguf_loader] %s: expert_group_count %d must divide expert_count %d "
                            "and expert_group_used_count %d must be between 1 and it\n",
                    hdr->arch, mc->n_expert_groups, mc->num_experts, mc->n_group_used);
            return TN_ERR_INVALID_CONFIG;
        }
    }

    mc->is_moe  = true;
    mc->has_mla = 1;
    return moe_shape_check(hdr, mc);
}

/* ── Byte-count helper for quantised blocks ──────────────────────────────── */

static size_t quant_bytes_for_elems(GGUFType type, size_t n_elems) {
    switch (type) {
    case GGUF_TYPE_F32:  return n_elems * 4;
    case GGUF_TYPE_F16:  return n_elems * 2;
    case GGUF_TYPE_BF16: return n_elems * 2;
    case GGUF_TYPE_Q8_0: return (n_elems / 32)  * 34;
    case GGUF_TYPE_Q4_0: return (n_elems / 32)  * 18;
    case GGUF_TYPE_Q5_0: return (n_elems / 32)  * 22;
    case GGUF_TYPE_Q5_1: return (n_elems / 32)  * 24;
    case GGUF_TYPE_Q4_K: return (n_elems / 256) * 144;
    case GGUF_TYPE_Q5_K: return (n_elems / 256) * 176;
    case GGUF_TYPE_Q6_K: return (n_elems / 256) * 210;
    case GGUF_TYPE_Q2_K: return (n_elems / 256) * 84;
    case GGUF_TYPE_Q3_K: return (n_elems / 256) * 110;
    case GGUF_TYPE_IQ4_NL: return (n_elems / 32) * 18;
    case GGUF_TYPE_Q4_1: return (n_elems / 32) * 20;
    case GGUF_TYPE_Q8_1: return (n_elems / 32) * 36;
    case GGUF_TYPE_Q8_K: return (n_elems / 256) * 292;
    case GGUF_TYPE_IQ4_XS: return (n_elems / 256) * 136;
    case GGUF_TYPE_IQ2_XXS: return (n_elems / 256) * 66;
    case GGUF_TYPE_IQ2_XS: return (n_elems / 256) * 74;
    case GGUF_TYPE_IQ2_S: return (n_elems / 256) * 82;
    case GGUF_TYPE_IQ3_XXS: return (n_elems / 256) * 98;
    case GGUF_TYPE_IQ3_S: return (n_elems / 256) * 110;
    case GGUF_TYPE_IQ1_S: return (n_elems / 256) * 50;
    case GGUF_TYPE_IQ1_M: return (n_elems / 256) * 56;
    case GGUF_TYPE_TQ1_0: return (n_elems / 256) * 54;
    case GGUF_TYPE_MXFP4: return (n_elems / 32) * 17;
    default: return 0;
    }
}

/* *v = rows [row0, row0 + n_rows) of the 2-D tensor t, sharing its data:
 * the fused attn_qkv and gate+up tensors of Phi-3 hold several
 * projections one after the other, and a row of every supported type is a
 * whole number of blocks. Returns 0 (with a message) for a type whose row
 * size is unknown here or a range past the tensor. */
static int fused_rows(GGUFTensor *v, const GGUFTensor *t, int row0, int n_rows) {
    const size_t rb = quant_bytes_for_elems(t->type, (size_t)t->dims[0]);
    if (rb == 0 || t->n_dims != 2 || row0 < 0 || (uint64_t)row0 + (uint64_t)n_rows > t->dims[1] ||
        (size_t)(row0 + n_rows) * rb > t->size_bytes) {
        fprintf(stderr, "[gguf_loader] cannot split fused tensor '%s' (type %s)\n", t->name,
                gguf_type_name(t->type));
        return 0;
    }
    *v = *t;
    v->data = (const char *)t->data + (size_t)row0 * rb;
    v->dims[1] = (uint64_t)n_rows;
    v->size_bytes = (size_t)n_rows * rb;
    return 1;
}

/* The MoE forward pass decodes a layer's up experts with the gate experts'
 * type (expert_w13_quant_per_layer); down has its own. A file whose up type
 * differs from gate decoded up wrongly, and could read the last expert past
 * the end of its tensor (strides come from each tensor's own type). */
static int expert_gate_up_types_ok(const GGUFTensor *tg, const GGUFTensor *tu) {
    if (tg->type == tu->type) return 1;
    fprintf(stderr, "[gguf_loader] expert tensors '%s' (%s) and '%s' (%s) have different types; "
                    "gate and up experts of a layer must have the same type\n",
            tg->name, gguf_type_name(tg->type), tu->name, gguf_type_name(tu->type));
    return 0;
}

/* ── Routed experts of one layer (deepseek2, qwen3moe, generic llama) ────
 * Points w->moe_gate_w[l] at the F32 router blk.l.ffn_gate_inp.weight
 * ([dim, num_experts]; an F16 or BF16 one decoded into store) and
 * w->moe_w{1,3,2}[l][e] at expert e's slice of the
 * stacked blk.l.ffn_{gate,up,down}_exps.weight tensors, which stay in the
 * mapped file in their own type; records the layer's gate/up and down types
 * in expert_w13/w2_quant_per_layer.
 *
 * NB: the caller has run moe_weights_alloc() and allocated the two
 * per-layer type arrays. The stacked tensors are checked by element count
 * (converters split their dimensions differently), the router by shape. */
/* Records layer l's Q4_K expert slabs for the x8 repack (ex8_realize), where
 * the x8 kernels run (tn_q4k_x8_has_simd) and the MoE runs through the fused
 * executor (moe_experts: DAVROS_MOE_FUSED=0 keeps the per-row path's GGUF
 * rows). Gate and up go together; the down slab goes when it is Q4_K too,
 * and its rows stay where it is not (Q6_K, the usual Q4_K_M mix). A fused
 * gate_up slab (Gemma 4) keeps its rows. */
static TernaryError ex8_defer_layer(TransformerWeights *w, GGUFWeightStore *store, int l,
                                    int dim, int ne, int hid, const GGUFTensor *tg,
                                    const GGUFTensor *tu, const GGUFTensor *td, int fused) {
    if (fused || !store || !tn_q4k_x8_has_simd() || !moe_fused_enabled() ||
        tg->type != GGUF_TYPE_Q4_K || tu->type != GGUF_TYPE_Q4_K || dim % 256 || hid % 8)
        return TN_OK;
    const size_t gu_stride = quant_bytes_for_elems(GGUF_TYPE_Q4_K, (size_t)hid * dim);
    ExpX8Deferred d = { w->moe_w1[l], &w->expert_w13_quant_per_layer[l], *tg, gu_stride, 0,
                        l, ne, hid, dim, 0 };
    TernaryError e = ex8_defer(store, &d);
    d.experts = w->moe_w3[l];
    d.t = *tu;
    if (e == TN_OK) e = ex8_defer(store, &d);
    if (e != TN_OK || td->type != GGUF_TYPE_Q4_K || hid % 256 || dim % 8) return e;
    ExpX8Deferred dd = { w->moe_w2[l], &w->expert_w2_quant_per_layer[l], *td, gu_stride, 0,
                         l, ne, dim, hid, 0 };
    return ex8_defer(store, &dd);
}

static TernaryError load_routed_experts(TransformerWeights *w, const GGUFHeader *hdr,
                                        GGUFWeightStore *store, int l, int dim,
                                        int num_experts, int exp_hid) {
    char name_buf[128];

    /* Router: F32 zero-copy; F16 or BF16 (the F16 conversion of
     * Qwen1.5-MoE) decoded once. A smaller tensor was read past its end
     * before 2026-11-16 (only the type was checked). */
    snprintf(name_buf, sizeof(name_buf), "blk.%d.ffn_gate_inp.weight", l);
    const GGUFTensor *tgate = gguf_find_tensor(hdr, name_buf);
    if (!tgate) {
        fprintf(stderr, "[gguf_loader] missing tensor '%s'\n", name_buf);
        return TN_ERR_INVALID_WEIGHTS;
    }
    if (tgate->type != GGUF_TYPE_F32 && tgate->type != GGUF_TYPE_F16 &&
        tgate->type != GGUF_TYPE_BF16) {
        fprintf(stderr, "[gguf_loader] ffn_gate_inp.weight must be F32, F16 or BF16 (got %s)\n",
                gguf_type_name(tgate->type));
        return TN_ERR_INVALID_WEIGHTS;
    }
    if (!tensor_shape_ok(tgate, (uint64_t)dim, (uint64_t)num_experts))
        return TN_ERR_INVALID_WEIGHTS;
    w->moe_gate_w[l] = (tn_i8 *)tgate->data;
    if (tgate->type != GGUF_TYPE_F32) {
        float *r = tensor_decode_f32(tgate, (size_t)dim * (size_t)num_experts, store);
        if (!r) return TN_ERR_OOM;
        w->moe_gate_w[l] = (tn_i8 *)r;
    }
    w->moe_gate_s[l] = 1.0f;

    /* Stacked experts: expert e starts e x (one expert's bytes) in. A
     * fused ffn_gate_up_exps (Gemma 4 26B-A4B) holds each expert's gate
     * rows then its up rows: 2 x exp_hid rows of dim, one type. */
    size_t expert_elems = (size_t)exp_hid * (size_t)dim;
    snprintf(name_buf, sizeof(name_buf), "blk.%d.ffn_gate_up_exps.weight", l);
    const GGUFTensor *tgu_exps = gguf_find_tensor(hdr, name_buf);
    snprintf(name_buf, sizeof(name_buf), "blk.%d.ffn_gate_exps.weight", l);
    const GGUFTensor *tg_exps = tgu_exps ? tgu_exps : gguf_find_tensor(hdr, name_buf);
    snprintf(name_buf, sizeof(name_buf), "blk.%d.ffn_up_exps.weight", l);
    const GGUFTensor *tu_exps = tgu_exps ? tgu_exps : gguf_find_tensor(hdr, name_buf);
    snprintf(name_buf, sizeof(name_buf), "blk.%d.ffn_down_exps.weight", l);
    const GGUFTensor *td_exps = gguf_find_tensor(hdr, name_buf);
    if (!tg_exps || !tu_exps || !td_exps) {
        fprintf(stderr, "[gguf_loader] missing expert tensors for layer %d\n", l);
        return TN_ERR_INVALID_WEIGHTS;
    }
    const size_t gu_parts = tgu_exps ? 2 : 1;
    if (!tensor_elems_ok(tg_exps, gu_parts * expert_elems * (size_t)num_experts) ||
        !tensor_elems_ok(tu_exps, gu_parts * expert_elems * (size_t)num_experts) ||
        !tensor_elems_ok(td_exps, expert_elems * (size_t)num_experts))
        return TN_ERR_INVALID_WEIGHTS;
    if (!expert_gate_up_types_ok(tg_exps, tu_exps)) return TN_ERR_UNSUPPORTED;

    size_t g_stride = quant_bytes_for_elems(tg_exps->type, gu_parts * expert_elems);
    size_t u_stride = quant_bytes_for_elems(tu_exps->type, gu_parts * expert_elems);
    size_t d_stride = quant_bytes_for_elems(td_exps->type, expert_elems);
    /* The up half of a fused slab: exp_hid rows in, whole rows apart. */
    const size_t u_off = tgu_exps ? quant_bytes_for_elems(tu_exps->type, expert_elems) : 0;
    if (g_stride == 0 || u_stride == 0 || d_stride == 0) {
        const GGUFTensor *bad = !g_stride ? tg_exps : !u_stride ? tu_exps : td_exps;
        fprintf(stderr, "[gguf_loader] expert tensor '%s' has type %s, which the MoE path "
                        "cannot decode\n", bad->name, gguf_type_name(bad->type));
        return TN_ERR_UNSUPPORTED;
    }
    /* The expert pointers below point into the mapped file: set the flag
     * that tells moe_weights_free not to free() them before wiring any, so
     * a refusal later in the load unwinds cleanly (review 2026-11-16: a
     * file refused after layer 0 crashed in free()). */
    w->has_expert_quant = true;
    for (int e = 0; e < num_experts; e++) {
        w->moe_w1[l][e] = (tn_i8 *)tg_exps->data + (size_t)e * g_stride;
        w->moe_w3[l][e] = (tn_i8 *)tu_exps->data + (size_t)e * u_stride + u_off;
        w->moe_w2[l][e] = (tn_i8 *)td_exps->data + (size_t)e * d_stride;
        /* moe_s{1,2,3} unused: has_expert_quant drives the decode path */
        w->moe_s1[l][e] = w->moe_s2[l][e] = w->moe_s3[l][e] = 0.0f;
    }
    w->expert_w2_quant_per_layer[l]  = (int)td_exps->type;
    w->expert_w13_quant_per_layer[l] = (int)tg_exps->type;
    return ex8_defer_layer(w, store, l, dim, num_experts, exp_hid, tg_exps, tu_exps, td_exps,
                           tgu_exps != NULL);
}

/* Llama 4's routed experts (MoEConfig.weight_before_ffn) run only on the
 * fused expert executor, which has no dot for some types load_routed_experts()
 * accepts (IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_M): such a layer is refused here, by
 * tensor and type, instead of contributing nothing at every token. */
static TernaryError fused_expert_types_ok(const TransformerWeights *w, int l, int dim,
                                          int hdim) {
    const int w13 = w->expert_w13_quant_per_layer[l], w2 = w->expert_w2_quant_per_layer[l];
    const int gate_ok = moe_experts_type_ok(w13, dim);
    if (gate_ok && moe_experts_type_ok(w2, hdim)) return TN_OK;
    fprintf(stderr, "[gguf_loader] expert tensor 'blk.%d.ffn_%s_exps.weight' has type %s, "
                    "which the expert kernels do not run\n", l, gate_ok ? "down" : "gate",
            gguf_type_name((GGUFType)(gate_ok ? w2 : w13)));
    return TN_ERR_UNSUPPORTED;
}

/* A Gemma 4 26B-A4B layer's tensors beside its routed experts and its
 * dense branch (gemma4.h gemma4_moe_ffn): the router's input scale, each
 * expert's output scale and the three branch norms. The experts must have
 * dots in the fused executor, which runs them. */
static TernaryError gemma4_moe_layer(TransformerWeights *w, const GGUFHeader *hdr,
                                     GGUFWeightStore *store, int l, int dim, int n_experts,
                                     int expert_hidden) {
    char name_buf[128];
    Gemma4Weights *g = w->g4;
    TernaryError e = fused_expert_types_ok(w, l, dim, expert_hidden);
    if (e != TN_OK) return e;
#define G4N(suffix) (snprintf(name_buf, sizeof(name_buf), "blk.%d." suffix, l), name_buf)
    if (!g->router_scale) return TN_ERR_INVALID_WEIGHTS;   /* experts past layer 0 only */
    g->router_scale[l] = f32_exact(hdr, G4N("ffn_gate_inp.scale"), (size_t)dim);
    g->expert_scale[l] = f32_exact(hdr, G4N("ffn_down_exps.scale"), (size_t)n_experts);
    g->pre_norm_2[l] = norm_to_f32(hdr, G4N("pre_ffw_norm_2.weight"), (size_t)dim, store);
    g->post_norm_1[l] = norm_to_f32(hdr, G4N("post_ffw_norm_1.weight"), (size_t)dim, store);
    g->post_norm_2[l] = norm_to_f32(hdr, G4N("post_ffw_norm_2.weight"), (size_t)dim, store);
#undef G4N
    if (!g->router_scale[l] || !g->expert_scale[l] || !g->pre_norm_2[l] || !g->post_norm_1[l] ||
        !g->post_norm_2[l])
        return TN_ERR_INVALID_WEIGHTS;
    return TN_OK;
}

/* A shared expert of hdim kept in the file's own type (Llama 4): zero-copy
 * gate, up and down in w->moe_shared_w{1,3,2}[l], their GGUF types in the
 * shared_w*_type_per_layer arrays, for the fused expert executor, which
 * refuses (and the layer falls back) a type it has no dot for. */
static TernaryError load_shared_expert_raw(TransformerWeights *w, const GGUFHeader *hdr, int l,
                                           int dim, int hdim) {
    static const char *const names[3] = { "ffn_gate_shexp.weight", "ffn_up_shexp.weight",
                                          "ffn_down_shexp.weight" };
    tn_i8 **dst[3] = { w->moe_shared_w1, w->moe_shared_w3, w->moe_shared_w2 };
    int *types[3] = { w->shared_w1_type_per_layer, w->shared_w3_type_per_layer,
                      w->shared_w2_type_per_layer };
    char nb[128];
    for (int i = 0; i < 3; i++) {
        snprintf(nb, sizeof(nb), "blk.%d.%s", l, names[i]);
        const GGUFTensor *t = gguf_find_tensor(hdr, nb);
        if (!t) {
            fprintf(stderr, "[gguf_loader] missing tensor '%s'\n", nb);
            return TN_ERR_INVALID_WEIGHTS;
        }
        const int down = i == 2;
        if (!tensor_shape_ok(t, (uint64_t)(down ? hdim : dim), (uint64_t)(down ? dim : hdim)))
            return TN_ERR_INVALID_WEIGHTS;
        if (!moe_experts_type_ok((int)t->type, down ? hdim : dim)) {
            fprintf(stderr, "[gguf_loader] shared expert '%s' has type %s, which the expert "
                            "kernels do not run\n", nb, gguf_type_name(t->type));
            return TN_ERR_UNSUPPORTED;
        }
        dst[i][l] = (tn_i8 *)t->data;
        types[i][l] = (int)t->type;
    }
    w->moe_shared_s1[l] = w->moe_shared_s2[l] = w->moe_shared_s3[l] = 1.0f;
    return TN_OK;
}

/* ── Raw quantized LM head (2026-10-21) ──────────────────────────────────
 * Keep output.weight zero-copy in its own Q4_K/Q6_K format when a fused
 * kernel exists and the user did not explicitly ask for a --classifier
 * format (which needs the BF16 table to derive INT8/INT4 copies). Returns 1
 * when w->wcls_raw was set. Previously every quantized head was widened to
 * BF16: 2.4x the bytes streamed per token for a Q6_K head. */
static int classifier_keep_raw(TransformerWeights *w, const Config *cfg,
                               const GGUFTensor *t) {
    const TnHardwareProfile *hw = tn_hardware_profile_get();
    if (!t || (hw && hw->classifier_explicit)) return 0;
    /* Q8_0 (2026-11-15): the integer kernels of math/q8_0_act.c, AMX when
     * several rows want logits. A tied Q8_0 embedding was widened to a BF16
     * copy (201 MB per token on SmolLM2-1.7B, 1.5 ms of a 17.7 ms step);
     * the raw table is 107 MB. */
    if (t->type == GGUF_TYPE_Q8_0) {
        if (cfg->dim % 32 != 0) return 0;
    } else if (t->type != GGUF_TYPE_Q6_K && t->type != GGUF_TYPE_Q4_K) {
        return 0;
    } else if (cfg->dim % 256 != 0) {
        return 0;
    }
    w->wcls_raw      = t->data;
    w->wcls_raw_type = (int)t->type;
    return 1;
}

/* A BF16 copy (truncated, as the other BF16 heads are) of n values: f32
 * when the table was decoded, else t's own, decoded one row of dim at a
 * time. The tied head when no kernel runs the table's own type. */
static tn_u16 *bf16_table(const float *f32, const GGUFTensor *t, size_t n, int dim,
                          GGUFWeightStore *store) {
    tn_u16 *b = (tn_u16 *)malloc(n * sizeof(tn_u16));
    float *row = f32 ? NULL : (float *)malloc((size_t)dim * sizeof(float));
    if (!b || (!f32 && !row)) { free(b); free(row); return NULL; }
    const size_t rb = gguf_row_bytes(t->type, (size_t)dim);
    for (size_t r = 0; r < n / (size_t)dim; r++) {
        const float *src = f32 ? f32 + r * (size_t)dim : row;
        if (!f32) gguf_dequant(row, (const uint8_t *)t->data + r * rb, (int)t->type, (size_t)dim);
        for (int i = 0; i < dim; i++) {
            b[r * (size_t)dim + (size_t)i] = f32_to_bf16_round(src[i]);
        }
    }
    free(row);
    if (store_add(store, b) != 0) { free(b); return NULL; }
    return b;
}

/* ── Token embedding and head of the MoE-family loaders ─────────────────
 * deepseek2, qwen3moe, mamba and qwen35 (other than PrismML's Q2_0). The
 * lookup reads the file's values, as llama.cpp's get_rows does: with
 * raw_lookup the table stays in the file (embd_raw) and each token decodes
 * its row, else it is decoded to F32 once (embd_f32). The head is
 * output.weight, the tied table in its own type when a kernel runs it
 * (classifier_keep_raw), or else a BF16 copy of the table, built only then.
 *
 * NB: raw_lookup only for architectures no GPU module runs: the modules'
 * embedding reads embd_f32 or the BF16 table (DvHost.embed_token). Qwen3.5's
 * 248320-row tables took 3 bytes per weight as F32 + BF16 next to the file's
 * Q8_0 or Q6_K one, which is the head (2026-11-30 review). */
static TernaryError load_bf16_embedding_and_output(
        TransformerWeights *w, const Config *cfg, const GGUFHeader *hdr,
        GGUFWeightStore *store, int raw_lookup) {
    const GGUFTensor *temb = gguf_find_tensor(hdr, "token_embd.weight");
    if (!temb) {
        fprintf(stderr, "[gguf_loader] missing 'token_embd.weight'\n");
        return TN_ERR_INVALID_WEIGHTS;
    }
    if (!tensor_table_ok(temb, (uint64_t)cfg->dim, (uint64_t)cfg->vocab_size))
        return TN_ERR_INVALID_WEIGHTS;
    size_t n_emb = (size_t)cfg->vocab_size * (size_t)cfg->dim;
    if (raw_lookup && gguf_row_bytes(temb->type, (size_t)cfg->dim) != 0) {
        w->embd_raw      = temb->data;
        w->embd_raw_type = (int)temb->type;
    } else {
        w->embd_f32 = tensor_decode_f32(temb, n_emb, store);
        if (!w->embd_f32) return TN_ERR_INVALID_WEIGHTS;
    }

    const GGUFTensor *toutw = gguf_find_tensor(hdr, "output.weight");
    if (toutw && !tensor_table_ok(toutw, (uint64_t)cfg->dim, (uint64_t)cfg->vocab_size))
        return TN_ERR_INVALID_WEIGHTS;
    if (toutw && classifier_keep_raw(w, cfg, toutw)) {
        w->wcls = NULL;   /* forward.c dispatches on wcls_raw */
    } else if (toutw) {
        float *fout = tensor_decode_f32(toutw, n_emb, store);
        if (!fout) return TN_ERR_INVALID_WEIGHTS;
        tn_u16 *obuf = (tn_u16 *)malloc(n_emb * sizeof(tn_u16));
        if (!obuf) return TN_ERR_OOM;
        for (size_t i = 0; i < n_emb; i++) {
            obuf[i] = f32_to_bf16_round(fout[i]);
        }
        if (store_add(store, obuf) != 0) { free(obuf); return TN_ERR_OOM; }
        w->wcls = obuf;
    } else if (classifier_keep_raw(w, cfg, temb)) {
        /* A tied head in a type with a kernel (Qwen3.5's Q6_K and Q8_0
         * tables) runs as it is, as llama.cpp runs it, not as BF16. */
        w->wcls = NULL;
    } else {
        w->token_embedding_table = bf16_table(w->embd_f32, temb, n_emb, cfg->dim, store);
        if (!w->token_embedding_table) return TN_ERR_OOM;
        w->wcls = w->token_embedding_table;
    }
    return TN_OK;
}

/* A DV_TRELLIS projection: its TrMatrix (pointing into the mapping) in the
 * store, checked against the expected shape. */
static TernaryError trellis_proj(const GGUFTensor *t, int d_rows, int n_inner,
                                 GGUFWeightStore *store, tn_i8 **out, int *type_out) {
    TrMatrix *m = (TrMatrix *)malloc(sizeof(*m));
    if (!m) return TN_ERR_OOM;
    size_t sz;
    int a, p;
    TernaryError e = tr_tensor_parse(m, t->name, t->data, t->size_bytes, (uint64_t)n_inner,
                                     (uint64_t)d_rows, &sz);
    if (e == TN_OK && tr_rht_factor(n_inner, &a, &p) != 0) {
        fprintf(stderr, "[gguf_loader] trellis tensor '%s': no Hadamard construction for "
                        "%d columns\n", t->name, n_inner);
        e = TN_ERR_INVALID_WEIGHTS;
    }
    if (e == TN_OK && store_add(store, m) != 0) e = TN_ERR_OOM;
    if (e != TN_OK) { free(m); return e; }
    *out = (tn_i8 *)m;
    *type_out = WEIGHT_TYPE_TRELLIS;
    return TN_OK;
}

/* ── Typed zero-copy projection loader (shared) ──────────────────────────
 * F16/BF16/F32 zero-copy; Q4_K / Q6_K zero-copy when n_inner % 256 == 0;
 * Q5_0 / Q5_1 / Q8_0 zero-copy when n_inner % 32 == 0 (2026-10-21: run by
 * the Q8_0-activation integer kernels, math/q8_0_act.c); anything else is
 * dequantized to F32 once. `d_rows` x `n_inner` (output x input). Used by
 * the mamba loader and DeepSeek-V2's leading dense FFN layers (which were
 * F32-dequantized before: 269 MB/token for DeepSeek-V2-Lite's layer 0
 * instead of 42 MB). */
static TernaryError tensor_typed(const GGUFTensor *t, int d_rows, int n_inner,
                                 GGUFWeightStore *store, tn_i8 **out, int *type_out);

static TernaryError load_proj_typed(const GGUFHeader *hdr, GGUFWeightStore *store,
                                    const char *name, int d_rows, int n_inner,
                                    tn_i8 **out, int *type_out) {
    const GGUFTensor *t = gguf_find_tensor(hdr, name);
    if (!t) {
        fprintf(stderr, "[gguf_loader] missing tensor '%s'\n", name);
        return TN_ERR_INVALID_WEIGHTS;
    }
    if (!tensor_shape_ok(t, (uint64_t)n_inner, (uint64_t)d_rows)) return TN_ERR_INVALID_WEIGHTS;
    return tensor_typed(t, d_rows, n_inner, store, out, type_out);
}

/* The WEIGHT_TYPE_* a GGUF IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S or IQ1_M projection
 * runs as (zero-copy, math/matmul_iq23.h), or -1 for another type. */
static int iq23_weight_type(int gguf_type) {
    switch (gguf_type) {
    case GGUF_TYPE_IQ2_XS:  return WEIGHT_TYPE_IQ2XS;
    case GGUF_TYPE_IQ2_S:   return WEIGHT_TYPE_IQ2S;
    case GGUF_TYPE_IQ3_XXS: return WEIGHT_TYPE_IQ3XXS;
    case GGUF_TYPE_IQ3_S:   return WEIGHT_TYPE_IQ3S;
    case GGUF_TYPE_IQ1_M:   return WEIGHT_TYPE_IQ1M;
    case GGUF_TYPE_IQ2_XXS: return WEIGHT_TYPE_IQ2XXS;
    case GGUF_TYPE_IQ1_S:   return WEIGHT_TYPE_IQ1S;
    default:                return -1;
    }
}

/* t's d_rows rows of n_inner weights, zero-copy in a type a dense kernel
 * runs (WEIGHT_TYPE_*), or decoded to F32 into the store. The shape is the
 * caller's to check. */
static TernaryError tensor_typed(const GGUFTensor *t, int d_rows, int n_inner,
                                 GGUFWeightStore *store, tn_i8 **out, int *type_out) {
    size_t n = (size_t)d_rows * (size_t)n_inner;
    const int k_ok = n_inner % 256 == 0, l_ok = n_inner % 32 == 0;
    if (t->type == GGUF_TYPE_DV_TRELLIS)
        return trellis_proj(t, d_rows, n_inner, store, out, type_out);
    if (t->type == GGUF_TYPE_F16) { *out = (tn_i8 *)t->data; *type_out = WEIGHT_TYPE_F16; }
    else if (t->type == GGUF_TYPE_F32) { *out = (tn_i8 *)t->data; *type_out = WEIGHT_TYPE_F32; }
    else if (t->type == GGUF_TYPE_BF16 && (uintptr_t)t->data % 2 == 0) { *out = (tn_i8 *)t->data; *type_out = WEIGHT_TYPE_BF16; }
    else if (t->type == GGUF_TYPE_Q4_K && k_ok) { *out = (tn_i8 *)t->data; *type_out = WEIGHT_TYPE_Q4K; }
    else if (t->type == GGUF_TYPE_Q6_K && k_ok) { *out = (tn_i8 *)t->data; *type_out = WEIGHT_TYPE_Q6K; }
    else if (t->type == GGUF_TYPE_Q5_0 && l_ok) { *out = (tn_i8 *)t->data; *type_out = WEIGHT_TYPE_Q5_0; }
    else if (t->type == GGUF_TYPE_Q5_1 && l_ok) { *out = (tn_i8 *)t->data; *type_out = WEIGHT_TYPE_Q5_1; }
    else if (t->type == GGUF_TYPE_Q8_0 && l_ok) { *out = (tn_i8 *)t->data; *type_out = WEIGHT_TYPE_Q8_0; }
    else if (t->type == GGUF_TYPE_Q4_0 && l_ok) { *out = (tn_i8 *)t->data; *type_out = WEIGHT_TYPE_Q4_0; }
    else if (t->type == GGUF_TYPE_Q4_1 && l_ok) { *out = (tn_i8 *)t->data; *type_out = WEIGHT_TYPE_Q4_1; }
    else if (t->type == GGUF_TYPE_Q5_K && k_ok) { *out = (tn_i8 *)t->data; *type_out = WEIGHT_TYPE_Q5K; }
    else if (t->type == GGUF_TYPE_Q3_K && k_ok) { *out = (tn_i8 *)t->data; *type_out = WEIGHT_TYPE_Q3K; }
    else if (t->type == GGUF_TYPE_Q2_K && k_ok) { *out = (tn_i8 *)t->data; *type_out = WEIGHT_TYPE_Q2K; }
    else if (t->type == GGUF_TYPE_IQ4_XS && k_ok) {
        *out = (tn_i8 *)t->data;
        *type_out = WEIGHT_TYPE_IQ4XS;
    } else if (t->type == GGUF_TYPE_IQ4_NL && l_ok) {
        *out = (tn_i8 *)t->data;
        *type_out = WEIGHT_TYPE_IQ4NL;
    } else if (iq23_weight_type(t->type) >= 0 && k_ok) {
        *out = (tn_i8 *)t->data;
        *type_out = iq23_weight_type(t->type);
    }
    else {
        float *f = tensor_to_f32(t, n, store);
        if (!f) return TN_ERR_INVALID_WEIGHTS;
        *out = (tn_i8 *)f;
        *type_out = WEIGHT_TYPE_F32;
    }
    return TN_OK;
}

/* ── MLA in the split layout (2026-11-29, B14b) ──────────────────────────
 * One layer's attention tensors of a current llama.cpp deepseek2
 * conversion (llama.cpp deepseek2.cpp load_arch_tensors): the query as
 * attn_q or, with a query LoRA, attn_q_a + attn_q_a_norm + attn_q_b; the KV
 * compression attn_kv_a_mqa; the absorbed key attn_k_b [nope, lora, heads]
 * and value attn_v_b [lora, v, heads]; attn_output. Everything stays in the
 * file's type (tensor_typed); k_b and v_b in a type whose rows a dense
 * kernel can step through per head. */
static TernaryError mla_head_stack(const GGUFHeader *hdr, GGUFWeightStore *store,
                                   const char *name, uint64_t inner, uint64_t rows,
                                   uint64_t heads, tn_i8 **out, int *type_out) {
    const GGUFTensor *t = gguf_find_tensor(hdr, name);
    if (!t) {
        fprintf(stderr, "[gguf_loader] missing tensor '%s'\n", name);
        return TN_ERR_INVALID_WEIGHTS;
    }
    if (!tensor_has_data(t)) return TN_ERR_INVALID_WEIGHTS;
    if (t->n_dims != 3 || t->dims[0] != inner || t->dims[1] != rows || t->dims[2] != heads) {
        fprintf(stderr, "[gguf_loader] tensor '%s' must have shape [%llu, %llu, %llu]\n", name,
                (unsigned long long)inner, (unsigned long long)rows, (unsigned long long)heads);
        return TN_ERR_INVALID_WEIGHTS;
    }
    TernaryError e = tensor_typed(t, (int)(rows * heads), (int)inner, store, out, type_out);
    if (e == TN_OK && tn_dense_row_bytes(*type_out, (int)inner) == 0) {
        fprintf(stderr, "[gguf_loader] '%s' (%s) cannot be split per head\n", name,
                gguf_type_name(t->type));
        return TN_ERR_UNSUPPORTED;
    }
    return e;
}

/* A legacy file's attn_kv_b [lora, heads x (nope + v)], the layout before
 * llama.cpp's converter split it (conversion/deepseek.py: kv_b viewed as
 * [heads, nope + v, lora], split along dim 1, the key part transposed):
 * head h's rows are its nope key rows, then its v value rows. Builds the
 * split layout's stacks from it, as the converter would have written them.
 * v_b [lora, v, heads] is the value rows' bytes in the file's type (a row of
 * lora weights is whole blocks). k_b [nope, lora, heads] is the key rows
 * transposed: element by element for an F32, F16 or BF16 file (its values
 * exactly), else from their values as F16. F16 rounds them about 100 times
 * finer than a Q8_0 copy would, and its kernel keeps the query in F32: on
 * V2-Lite Q4_K_M a Q8_0 k_b flipped near-tied greedy picks the converted
 * file and the file's own values agree on. It costs nope x lora x heads x 2
 * bytes a layer (V2-Lite 57 MB in all). The file's pages are released after;
 * both copies stay in the store. */
static TernaryError mla_split_kv_b(const GGUFTensor *t, GGUFWeightStore *store, int heads,
                                   const MoEConfig *mc, TransformerWeights *w, int l) {
    const int lora = mc->kv_lora_rank, nope = mc->qk_nope_head_dim, v = mc->v_head_dim;
    if (!tensor_shape_ok(t, (uint64_t)lora, (uint64_t)heads * (uint64_t)(nope + v)))
        return TN_ERR_INVALID_WEIGHTS;
    const size_t rb = gguf_row_bytes(t->type, (size_t)lora);
    const size_t es = t->type == GGUF_TYPE_F32 ? 4
                    : t->type == GGUF_TYPE_F16 || t->type == GGUF_TYPE_BF16 ? 2 : 0;
    if (rb == 0) {
        fprintf(stderr, "[gguf_loader] '%s' (%s) cannot be split per head\n", t->name,
                gguf_type_name(t->type));
        return TN_ERR_UNSUPPORTED;
    }
    const size_t kb_row = (size_t)nope * (es ? es : 2);
    const size_t kb_head = (size_t)lora * kb_row;
    uint8_t *k_b = (uint8_t *)malloc((size_t)heads * kb_head);
    uint8_t *v_b = (uint8_t *)malloc((size_t)heads * v * rb);
    float *rows = es ? NULL : (float *)malloc((size_t)nope * lora * sizeof(float));
    float *col = es ? NULL : (float *)malloc((size_t)nope * sizeof(float));
    int ok = k_b && v_b && (es || (rows && col));

    /* Head by head: each latent index r gives a k_b row of the nope key
     * rows' r-th weights; the value rows' bytes as they are. */
    for (int h = 0; ok && h < heads; h++) {
        const uint8_t *head = (const uint8_t *)t->data + (size_t)h * (size_t)(nope + v) * rb;
        uint8_t *kh = k_b + (size_t)h * kb_head;
        if (!es) ok = gguf_dequant(rows, head, (int)t->type, (size_t)nope * lora) == 0;
        for (int r = 0; ok && r < lora; r++) {
            uint8_t *dst = kh + (size_t)r * kb_row;
            for (int d = 0; es && d < nope; d++)
                memcpy(dst + (size_t)d * es, head + (size_t)d * rb + (size_t)r * es, es);
            for (int d = 0; !es && d < nope; d++) col[d] = rows[(size_t)d * lora + r];
            for (int d = 0; !es && d < nope; d++) {
                const uint16_t hv = dv_float_to_half(col[d]);
                memcpy(dst + (size_t)d * 2, &hv, 2);
            }
        }
        memcpy(v_b + (size_t)h * v * rb, head + (size_t)nope * rb, (size_t)v * rb);
    }
    free(rows);
    free(col);
    if (!ok || store_add(store, k_b) != 0) {
        free(k_b);
        free(v_b);
        return TN_ERR_OOM;
    }
    if (store_add(store, v_b) != 0) { free(v_b); return TN_ERR_OOM; }

    /* Both stacks in their type where a dense kernel steps through the
     * rows, else decoded to F32 (tensor_typed on the copies). */
    GGUFTensor kt = *t, vt = *t;
    kt.type = es ? t->type : GGUF_TYPE_F16;
    kt.data = k_b;
    kt.size_bytes = (size_t)heads * kb_head;
    kt.dims[0] = (uint64_t)nope;
    kt.dims[1] = (uint64_t)heads * (uint64_t)lora;
    kt.owned = 1;
    vt.data = v_b;
    vt.size_bytes = (size_t)heads * v * rb;
    vt.dims[1] = (uint64_t)heads * (uint64_t)v;
    vt.owned = 1;
    TernaryError e = tensor_typed(&kt, heads * lora, nope, store, &w->mla_wk_b[l],
                                  &w->mla_wk_b_type[l]);
    if (e == TN_OK)
        e = tensor_typed(&vt, heads * v, lora, store, &w->mla_wv_b[l], &w->mla_wv_b_type[l]);
    if (e == TN_OK) release_converted(t);
    return e;
}

static TernaryError load_mla_split_layer(TransformerWeights *w, const GGUFHeader *hdr,
                                         GGUFWeightStore *store, const Config *cfg,
                                         const MoEConfig *mc, int l) {
    const int dim = cfg->dim, heads = cfg->n_heads, lora = mc->kv_lora_rank;
    const int nope = mc->qk_nope_head_dim, rope = mc->qk_rope_head_dim, v = mc->v_head_dim;
    const int q_rows = heads * (nope + rope), ql = mc->q_lora_rank;
    char nb[128];
    TernaryError e;
#define MLA_NAME(suffix) (snprintf(nb, sizeof(nb), "blk.%d." suffix, l), nb)
    if (ql > 0) {
        e = load_proj_typed(hdr, store, MLA_NAME("attn_q_a.weight"), ql, dim, &w->mla_wq_a[l],
                            &w->mla_wq_a_type[l]);
        if (e != TN_OK) return e;
        w->mla_q_a_norm[l] = norm_to_f32(hdr, MLA_NAME("attn_q_a_norm.weight"), (size_t)ql, store);
        if (!w->mla_q_a_norm[l]) return TN_ERR_INVALID_WEIGHTS;
        e = load_proj_typed(hdr, store, MLA_NAME("attn_q_b.weight"), q_rows, ql, &w->mla_wq_b[l],
                            &w->mla_wq_b_type[l]);
    } else {
        e = load_proj_typed(hdr, store, MLA_NAME("attn_q.weight"), q_rows, dim, &w->mla_wq[l],
                            &w->mla_wq_type[l]);
    }
    if (e != TN_OK) return e;
    e = load_proj_typed(hdr, store, MLA_NAME("attn_kv_a_mqa.weight"), lora + rope, dim,
                        &w->mla_wkv_a[l], &w->mla_wkv_a_type[l]);
    const GGUFTensor *kv_b = gguf_find_tensor(hdr, MLA_NAME("attn_k_b.weight"))
                                 ? NULL : gguf_find_tensor(hdr, MLA_NAME("attn_kv_b.weight"));
    if (e == TN_OK && kv_b) e = mla_split_kv_b(kv_b, store, heads, mc, w, l);
    if (e == TN_OK && !kv_b)
        e = mla_head_stack(hdr, store, MLA_NAME("attn_k_b.weight"), (uint64_t)nope,
                           (uint64_t)lora, (uint64_t)heads, &w->mla_wk_b[l], &w->mla_wk_b_type[l]);
    if (e == TN_OK && !kv_b)
        e = mla_head_stack(hdr, store, MLA_NAME("attn_v_b.weight"), (uint64_t)lora, (uint64_t)v,
                           (uint64_t)heads, &w->mla_wv_b[l], &w->mla_wv_b_type[l]);
    if (e == TN_OK)
        e = load_proj_typed(hdr, store, MLA_NAME("attn_output.weight"), dim, heads * v, &w->wo[l],
                            &w->wo_type[l]);
#undef MLA_NAME
    w->mla_sq[l] = w->mla_skv_a[l] = w->mla_skv_b[l] = w->so[l] = 1.0f;
    return e;
}

/* ── weights_from_gguf_deepseek2() — DeepSeek-V2 MLA+MoE weight loader ─── */

static TernaryError weights_from_gguf_deepseek2(
        TransformerWeights *w, const Config *cfg, const GGUFHeader *hdr,
        const MoEConfig *mc, GGUFWeightStore *store) {

    int dim        = cfg->dim;
    int hidden_dim = cfg->hidden_dim;
    int nl         = cfg->n_layers;
    int n_heads    = cfg->n_heads;
    int n_kv_heads = cfg->n_kv_heads;
    int first_dense= mc->first_k_dense_replace;
    int num_experts= mc->num_experts;
    int exp_hid    = mc->expert_hidden_dim;
    int sh_hid     = mc->shared_expert_hidden_dim;
    int lora       = mc->kv_lora_rank;
    int nope       = mc->qk_nope_head_dim;
    int rope_dim   = mc->qk_rope_head_dim;
    int v_dim      = mc->v_head_dim;
    char name_buf[128];

    /* MLA dimension sizes */
    int q_rows   = n_heads  * (nope + rope_dim);  /* e.g. 16*192=3072 */
    int kva_rows = lora + rope_dim;               /* e.g. 576          */
    int kvb_rows = n_kv_heads * (nope + v_dim);  /* e.g. 16*256=4096  */

#define DS_LOAD_PROJ(field, tname, n_elems) do {                            \
    snprintf(name_buf, sizeof(name_buf), "blk.%d." tname, l);              \
    const GGUFTensor *_t = gguf_find_tensor(hdr, name_buf);                \
    if (!_t) {                                                              \
        fprintf(stderr, "[gguf_loader] missing tensor '%s'\n", name_buf);  \
        return TN_ERR_INVALID_WEIGHTS;                                      \
    }                                                                       \
    float *_f = tensor_to_f32(_t, (n_elems), store);                       \
    if (!_f) return TN_ERR_INVALID_WEIGHTS;                                 \
    (field)[l] = (tn_i8 *)_f;                                              \
} while(0)

/* Heap-copy loader for shared expert weights.
 * Stores raw Q4_K bytes when tensor is Q4_K (type 12), else dequantizes to F32.
 * Records the actual GGUF type per-layer in type_arr[l] for correct dispatch.
 * This avoids the global-flag pitfall where mixed-type layers cause wrong kernel dispatch
 * (e.g. ffn_down_shexp is Q5_K on layer 1 but Q4_K on all other layers). */
#define DS_LOAD_SHEXP_HEAP(field, tname, n_elems, type_arr) do {            \
    snprintf(name_buf, sizeof(name_buf), "blk.%d." tname, l);              \
    const GGUFTensor *_t = gguf_find_tensor(hdr, name_buf);                \
    if (!_t) {                                                              \
        fprintf(stderr, "[gguf_loader] missing tensor '%s'\n", name_buf);  \
        return TN_ERR_INVALID_WEIGHTS;                                      \
    }                                                                       \
    if (!tensor_elems_ok(_t, (n_elems))) return TN_ERR_INVALID_WEIGHTS;      \
    if (_t->type == GGUF_TYPE_Q4_K) {                                      \
        size_t _q4k_bytes = ((size_t)(n_elems) / 256) * 144;               \
        uint8_t *_heap = (uint8_t *)malloc(_q4k_bytes);                    \
        if (!_heap) return TN_ERR_OOM;                                      \
        memcpy(_heap, (const uint8_t *)_t->data, _q4k_bytes);              \
        if (store_add(store, _heap) != 0) { free(_heap); return TN_ERR_OOM; } \
        (field)[l] = (tn_i8 *)_heap;                                       \
        (type_arr)[l] = GGUF_TYPE_Q4_K;                                    \
    } else {                                                                \
        /* The type of what the field holds, F32, not the file's: the     \
         * fused executor reads a Q5_K or Q6_K type as those blocks. */     \
        float *_f = tensor_to_f32(_t, (n_elems), store);                   \
        if (!_f) return TN_ERR_INVALID_WEIGHTS;                             \
        (field)[l] = (tn_i8 *)_f;                                          \
        (type_arr)[l] = GGUF_TYPE_F32;                                     \
    }                                                                       \
} while(0)

/* Generic heap-copy loader for any Q4_K tensor → flag pointer.
 * Sets *flag_ptr = true when tensor is Q4_K (no-op for other types).
 * Used for MLA projections where all layers have consistent type. */
#define DS_LOAD_Q4K_HEAP(field, tname, n_elems, flag_ptr) do {             \
    snprintf(name_buf, sizeof(name_buf), "blk.%d." tname, l);              \
    const GGUFTensor *_t = gguf_find_tensor(hdr, name_buf);                \
    if (!_t) {                                                              \
        fprintf(stderr, "[gguf_loader] missing tensor '%s'\n", name_buf);  \
        return TN_ERR_INVALID_WEIGHTS;                                      \
    }                                                                       \
    if (!tensor_elems_ok(_t, (n_elems))) return TN_ERR_INVALID_WEIGHTS;      \
    if (_t->type == GGUF_TYPE_Q4_K) {                                      \
        size_t _q4k_bytes = ((size_t)(n_elems) / 256) * 144;               \
        uint8_t *_heap = (uint8_t *)malloc(_q4k_bytes);                    \
        if (!_heap) return TN_ERR_OOM;                                      \
        memcpy(_heap, (const uint8_t *)_t->data, _q4k_bytes);              \
        if (store_add(store, _heap) != 0) { free(_heap); return TN_ERR_OOM; } \
        (field)[l] = (tn_i8 *)_heap;                                       \
        *(flag_ptr) = true;                                                 \
    } else {                                                                \
        float *_f = tensor_to_f32(_t, (n_elems), store);                   \
        if (!_f) return TN_ERR_INVALID_WEIGHTS;                             \
        (field)[l] = (tn_i8 *)_f;                                          \
    }                                                                       \
} while(0)

    /* Allocate per-layer w2 and w13 quant type arrays */
    w->expert_w2_quant_per_layer  = (int *)calloc((size_t)nl, sizeof(int));
    w->expert_w13_quant_per_layer = (int *)calloc((size_t)nl, sizeof(int));
    if (!w->expert_w2_quant_per_layer || !w->expert_w13_quant_per_layer) return TN_ERR_OOM;
    /* Allocate per-layer type arrays for shared expert projections */
    w->shared_w1_type_per_layer = (int *)calloc((size_t)nl, sizeof(int));
    w->shared_w2_type_per_layer = (int *)calloc((size_t)nl, sizeof(int));
    w->shared_w3_type_per_layer = (int *)calloc((size_t)nl, sizeof(int));
    if (!w->shared_w1_type_per_layer || !w->shared_w2_type_per_layer ||
        !w->shared_w3_type_per_layer) return TN_ERR_OOM;

    for (int l = 0; l < nl; l++) {
        /* Attention norm */
        snprintf(name_buf, sizeof(name_buf), "blk.%d.attn_norm.weight", l);
        w->rms_att_weight[l] = norm_to_f32(hdr, name_buf, (size_t)dim, store);
        if (!w->rms_att_weight[l]) return TN_ERR_INVALID_WEIGHTS;

        /* FFN norm */
        snprintf(name_buf, sizeof(name_buf), "blk.%d.ffn_norm.weight", l);
        w->rms_ffn_weight[l] = norm_to_f32(hdr, name_buf, (size_t)dim, store);
        if (!w->rms_ffn_weight[l]) return TN_ERR_INVALID_WEIGHTS;

        /* KV-A sub-norm (applied to kv_latent after KV-A projection) */
        snprintf(name_buf, sizeof(name_buf), "blk.%d.attn_kv_a_norm.weight", l);
        w->rms_attn_sub_norm[l] = norm_to_f32(hdr, name_buf, (size_t)lora, store);
        if (!w->rms_attn_sub_norm[l]) return TN_ERR_INVALID_WEIGHTS;

        /* MLA attention projections, each in the file's type where a dense
         * kernel runs it (zero-copy: Q4_K, BF16, F16, Q8_0, ...), else an
         * F32 copy (2026-12-02; they were a Q4_K heap copy or F32, so BF16
         * widened). MLA_MATMUL dispatches on the per-layer types. */
        if (mc->mla_absorbed) {
            TernaryError ae = load_mla_split_layer(w, hdr, store, cfg, mc, l);
            if (ae != TN_OK) return ae;
        } else {
            TernaryError pe;
            snprintf(name_buf, sizeof(name_buf), "blk.%d.attn_q.weight", l);
            pe = load_proj_typed(hdr, store, name_buf, q_rows, dim, &w->mla_wq[l],
                                 &w->mla_wq_type[l]);
            if (pe != TN_OK) return pe;
            snprintf(name_buf, sizeof(name_buf), "blk.%d.attn_kv_a_mqa.weight", l);
            pe = load_proj_typed(hdr, store, name_buf, kva_rows, dim, &w->mla_wkv_a[l],
                                 &w->mla_wkv_a_type[l]);
            if (pe != TN_OK) return pe;
            snprintf(name_buf, sizeof(name_buf), "blk.%d.attn_kv_b.weight", l);
            pe = load_proj_typed(hdr, store, name_buf, kvb_rows, lora, &w->mla_wkv_b[l],
                                 &w->mla_wkv_b_type[l]);
            if (pe != TN_OK) return pe;
            snprintf(name_buf, sizeof(name_buf), "blk.%d.attn_output.weight", l);
            pe = load_proj_typed(hdr, store, name_buf, dim, n_heads * v_dim, &w->wo[l],
                                 &w->wo_type[l]);
            if (pe != TN_OK) return pe;
        }
        w->mla_sq[l]    = 1.0f;
        w->mla_skv_a[l] = 1.0f;
        w->mla_skv_b[l] = 1.0f;
        w->so[l]        = 1.0f;

        if (l < first_dense) {
            /* Dense FFN layer — typed zero-copy (ffn.c dispatches on
             * w{1,2,3}_type via tn_dense_matmul_dispatch). */
            TernaryError pe;
            snprintf(name_buf, sizeof(name_buf), "blk.%d.ffn_gate.weight", l);
            pe = load_proj_typed(hdr, store, name_buf, hidden_dim, dim, &w->w1[l], &w->w1_type[l]);
            if (pe != TN_OK) return pe;
            snprintf(name_buf, sizeof(name_buf), "blk.%d.ffn_down.weight", l);
            pe = load_proj_typed(hdr, store, name_buf, dim, hidden_dim, &w->w2[l], &w->w2_type[l]);
            if (pe != TN_OK) return pe;
            snprintf(name_buf, sizeof(name_buf), "blk.%d.ffn_up.weight", l);
            pe = load_proj_typed(hdr, store, name_buf, hidden_dim, dim, &w->w3[l], &w->w3_type[l]);
            if (pe != TN_OK) return pe;
            w->s1[l] = w->s2[l] = w->s3[l] = 1.0f;
        } else {
            /* MoE FFN layer: router and routed experts, and the DeepSeek-V3
             * selection bias when the file has one. */
            TernaryError re = load_routed_experts(w, hdr, store, l, dim, num_experts, exp_hid);
            if (re != TN_OK) return re;
            snprintf(name_buf, sizeof(name_buf), "blk.%d.exp_probs_b.bias", l);
            if (gguf_find_tensor(hdr, name_buf)) {
                w->moe_probs_b[l] = f32_exact(hdr, name_buf, (size_t)num_experts);
                if (!w->moe_probs_b[l]) return TN_ERR_INVALID_WEIGHTS;
            }

            /* Shared expert weights — heap-copy as Q4_K when available.
             * Uses DS_LOAD_SHEXP_HEAP which records per-layer type for correct dispatch.
             * Different projections can have different quant types (e.g. gate/up=Q4_K, down=Q5_K). */
            DS_LOAD_SHEXP_HEAP(w->moe_shared_w1, "ffn_gate_shexp.weight",
                               (size_t)sh_hid * (size_t)dim, w->shared_w1_type_per_layer);
            DS_LOAD_SHEXP_HEAP(w->moe_shared_w2, "ffn_down_shexp.weight",
                               (size_t)sh_hid * (size_t)dim, w->shared_w2_type_per_layer);
            DS_LOAD_SHEXP_HEAP(w->moe_shared_w3, "ffn_up_shexp.weight",
                               (size_t)sh_hid * (size_t)dim, w->shared_w3_type_per_layer);
            w->moe_shared_s1[l] = w->moe_shared_s2[l] = w->moe_shared_s3[l] = 1.0f;
        }
    }

#undef DS_LOAD_PROJ

    /* Final RMS norm */
    w->rms_final_weight = norm_to_f32(hdr, "output_norm.weight", (size_t)dim, store);
    if (!w->rms_final_weight) return TN_ERR_INVALID_WEIGHTS;

    /* A nextn layer's model (gguf_nextn_view): its input projection and norms. */
    if (gguf_find_tensor(hdr, "blk.0.nextn.eh_proj.weight")) {
        w->nextn = (struct NextnWeights *)calloc(1, sizeof(*w->nextn));
        if (!w->nextn) return TN_ERR_OOM;
        const GGUFTensor *te = gguf_find_tensor(hdr, "blk.0.nextn.eh_proj.weight");
        if (!tensor_shape_ok(te, (uint64_t)(2 * dim), (uint64_t)dim))
            return TN_ERR_INVALID_WEIGHTS;
        TernaryError ne = tensor_typed(te, dim, 2 * dim, store, &w->nextn->eh, &w->nextn->eh_type);
        if (ne != TN_OK) return ne;
        w->nextn->enorm = norm_to_f32(hdr, "blk.0.nextn.enorm.weight", (size_t)dim, store);
        w->nextn->hnorm = norm_to_f32(hdr, "blk.0.nextn.hnorm.weight", (size_t)dim, store);
        if (!w->nextn->enorm || !w->nextn->hnorm) return TN_ERR_INVALID_WEIGHTS;
    }

    /* Set expert quant flags */
    {
        /* Determine gate/up quant type from blk.first_dense.ffn_gate_exps */
        char tn[128];
        snprintf(tn, sizeof(tn), "blk.%d.ffn_gate_exps.weight", first_dense);
        const GGUFTensor *tg = gguf_find_tensor(hdr, tn);
        snprintf(tn, sizeof(tn), "blk.%d.ffn_down_exps.weight", first_dense);
        const GGUFTensor *td = gguf_find_tensor(hdr, tn);
        w->expert_w13_quant_type = tg ? (int)tg->type : GGUF_TYPE_Q4_K;
        w->expert_w2_quant_type  = td ? (int)td->type : GGUF_TYPE_Q5_1;
        w->has_expert_quant      = true;

        /* (per-layer quant types stored in expert_w13/w2_quant_per_layer for dispatch) */
    }

    w->layers_are_ternary = false;
    w->wcls_is_ternary    = false;
    w->wcls_scale         = 1.0f;

    printf("[GGUF-DS2] Weights loaded (%d layers, %d dense + %d MoE, "
           "%d experts/layer, experts=quantized)\n",
           nl, first_dense, nl - first_dense, num_experts);
    return TN_OK;
}

/* ── weights_from_gguf_qwen35() — Qwen3.5/3.6 hybrid attention loader ───── */

/* One Qwen3.5 projection of d_rows x n_inner, in whatever type the file
 * gives it (2026-11-29, B19): PrismML's 128-element Q2_0 zero-copy for the
 * Bonsai models, every other type through tensor_typed (Q4_K, Q5_K, Q6_K
 * and Q8_0 zero-copy). Mainline ggml's 64-element Q2_0 has no kernel and
 * is refused. */
/* q35_proj on a tensor whose shape the caller checked (or a row view of
 * a fused one: fused_rows()). */
static TernaryError q35_proj_t(const GGUFTensor *t, GGUFWeightStore *store, int d_rows,
                               int n_inner, tn_i8 **out, int *type_out) {
    if (t->type != GGUF_TYPE_Q2_0) return tensor_typed(t, d_rows, n_inner, store, out, type_out);
    if (t->q2_0_group != 128) {
        fprintf(stderr, "[gguf_loader] qwen35: '%s' uses mainline ggml's 64-element Q2_0 "
                        "blocks; only PrismML's 128-element Q2_0 is supported\n", t->name);
        return TN_ERR_UNSUPPORTED;
    }
    *out = (tn_i8 *)t->data;
    *type_out = WEIGHT_TYPE_Q2_0;
    return TN_OK;
}

static TernaryError q35_proj(const GGUFHeader *hdr, GGUFWeightStore *store, const char *name,
                             int d_rows, int n_inner, tn_i8 **out, int *type_out) {
    const GGUFTensor *t = gguf_find_tensor(hdr, name);
    if (!t) {
        fprintf(stderr, "[gguf_loader] missing tensor '%s'\n", name);
        return TN_ERR_INVALID_WEIGHTS;
    }
    if (!tensor_shape_ok(t, (uint64_t)n_inner, (uint64_t)d_rows)) return TN_ERR_INVALID_WEIGHTS;
    return q35_proj_t(t, store, d_rows, n_inner, out, type_out);
}

/* Two projections of layer l stored as one tensor `fused` of rows_a + rows_b
 * rows over dim inputs, a's rows first (ggml-org's conversions since
 * 2026-11: attn_qkv_gate = [attn_qkv | attn_gate], ssm_beta_alpha =
 * [ssm_beta | ssm_alpha], as llama.cpp's create_merged), as row views into
 * the file. Returns 1 when the file has no such tensor (the caller loads
 * the separate ones), 0 when both views loaded, -1 on an error (message
 * printed, *err set). */
static int q35_fused_pair(const GGUFHeader *hdr, GGUFWeightStore *store, int l, const char *fused,
                          int rows_a, int rows_b, int dim, tn_i8 **out_a, int *type_a,
                          tn_i8 **out_b, int *type_b, TernaryError *err) {
    char nb[128];
    snprintf(nb, sizeof(nb), "blk.%d.%s", l, fused);
    const GGUFTensor *t = gguf_find_tensor(hdr, nb);
    if (!t) return 1;
    GGUFTensor va, vb;
    *err = TN_ERR_INVALID_WEIGHTS;
    if (!tensor_shape_ok(t, (uint64_t)dim, (uint64_t)rows_a + (uint64_t)rows_b) ||
        !fused_rows(&va, t, 0, rows_a) || !fused_rows(&vb, t, rows_a, rows_b))
        return -1;
    *err = q35_proj_t(&va, store, rows_a, dim, out_a, type_a);
    if (*err == TN_OK) *err = q35_proj_t(&vb, store, rows_b, dim, out_b, type_b);
    return *err == TN_OK ? 0 : -1;
}

/* Qwen3-Next's ssm_ba of layer l (llama.cpp qwen3next.cpp): [dim, 2 * n_v]
 * rows grouped by q/k-head, each group r = n_v / n_k beta rows then r alpha
 * rows. Its rows are copied, in the file's type, into a beta and an alpha
 * tensor of n_v rows each (v-head order), so the forward pass reads them as
 * Qwen3.5's ssm_beta and ssm_alpha. Returns 1 when the file has no ssm_ba,
 * 0 when both loaded, -1 on an error (message printed, *err set). */
static int q3next_ba(const GGUFHeader *hdr, GGUFWeightStore *store, int l, int n_k, int n_v,
                     int dim, tn_i8 **beta, int *type_b, tn_i8 **alpha, int *type_a,
                     TernaryError *err) {
    char nb[128];
    snprintf(nb, sizeof(nb), "blk.%d.ssm_ba.weight", l);
    const GGUFTensor *t = gguf_find_tensor(hdr, nb);
    if (!t) return 1;
    *err = TN_ERR_INVALID_WEIGHTS;
    const size_t rb = quant_bytes_for_elems(t->type, (size_t)dim);
    if (!tensor_shape_ok(t, (uint64_t)dim, 2u * (uint64_t)n_v) || rb == 0 || n_k <= 0 ||
        n_v % n_k != 0 || t->size_bytes < 2 * (size_t)n_v * rb)
        return -1;
    const int r = n_v / n_k;
    unsigned char *buf = (unsigned char *)malloc(2 * (size_t)n_v * rb);
    if (!buf || store_add(store, buf) != 0) {
        free(buf);
        *err = TN_ERR_OOM;
        return -1;
    }
    const unsigned char *src = (const unsigned char *)t->data;
    for (int g = 0; g < n_k; g++)
        for (int i = 0; i < r; i++) {
            const size_t v = (size_t)g * r + (size_t)i;
            const size_t row = (size_t)g * 2 * r + (size_t)i;   /* beta; alpha r rows on */
            memcpy(buf + v * rb, src + row * rb, rb);
            memcpy(buf + ((size_t)n_v + v) * rb, src + (row + (size_t)r) * rb, rb);
        }
    GGUFTensor vb = *t, va = *t;
    vb.data = buf;
    va.data = buf + (size_t)n_v * rb;
    vb.dims[1] = va.dims[1] = (uint64_t)n_v;
    vb.size_bytes = va.size_bytes = (size_t)n_v * rb;
    *err = q35_proj_t(&vb, store, n_v, dim, beta, type_b);
    if (*err == TN_OK) *err = q35_proj_t(&va, store, n_v, dim, alpha, type_a);
    return *err == TN_OK ? 0 : -1;
}

/* ── Qwen4 (qwen4exp) ─────────────────────────────────────────────────────
 * The hyper-connection mixers and the n-gram embedding around Qwen3.5-MoE's
 * layers (transformer/qwen4.h), as llama.cpp qwen4exp.cpp's
 * load_arch_hparams and load_arch_tensors read them. */

/* One mixer's tensors: <prefix>_norm [hc * dim], <prefix>_down (with the
 * injection rows when inject) and <prefix>_up. */
static TernaryError q4_mixer(Qwen4Mixer *m, const GGUFHeader *hdr, GGUFWeightStore *store,
                             const char *prefix, int inject, int hc, int lr, int dim) {
    char nb[128];
    const int wide = hc * dim;
    snprintf(nb, sizeof(nb), "%s_norm.weight", prefix);
    m->norm = norm_to_f32(hdr, nb, (size_t)wide, store);
    if (!m->norm) return TN_ERR_INVALID_WEIGHTS;
    snprintf(nb, sizeof(nb), inject ? "%s_down_inject.weight" : "%s_down.weight", prefix);
    if (inject && !gguf_find_tensor(hdr, nb)) {
        fprintf(stderr, "[gguf_loader] qwen4exp: '%s' is missing (separate hc down and inject "
                        "tensors are not supported)\n", nb);
        return TN_ERR_UNSUPPORTED;
    }
    TernaryError e = q35_proj(hdr, store, nb, lr + (inject ? hc : 0), wide, &m->down,
                              &m->down_type);
    if (e != TN_OK) return e;
    snprintf(nb, sizeof(nb), "%s_up.weight", prefix);
    return q35_proj(hdr, store, nb, wide, lr, &m->up, &m->up_type);
}

/* A u64 array key of exactly n values (the PLE hash constants). */
static int q4_u64_array(const GGUFHeader *hdr, const char *key, uint64_t *out, int n) {
    GGUFValType et;
    const void *p = gguf_meta_array_data(hdr, key, &et);
    if (!p || et != GGUF_VAL_UINT64 || gguf_meta_array_count(hdr, key) != (uint64_t)n) {
        fprintf(stderr, "[gguf_loader] qwen4exp: '%s' must hold %d uint64 values\n", key, n);
        return -1;
    }
    memcpy(out, p, (size_t)n * sizeof(uint64_t));
    return 0;
}

/* The n-gram embedding's constants and tensors (q->ple_layer stays -1 when
 * the file has no ple.layers). */
static TernaryError q4_ple(Qwen4Weights *q, const Config *cfg, const MoEConfig *mc,
                           const GGUFHeader *hdr, GGUFWeightStore *store) {
    char k[128], nb[128];
#define MK(suffix) (snprintf(k, sizeof(k), "%s." suffix, hdr->arch), k)
    q->ple_layer = -1;
    const uint64_t n_ple = gguf_meta_array_count(hdr, MK("ple.layers"));
    if (n_ple == 0) return TN_OK;
    GGUFValType et;
    const void *lp = gguf_meta_array_data(hdr, k, &et);
    if (n_ple != 1 || !lp || (et != GGUF_VAL_INT32 && et != GGUF_VAL_UINT32)) {
        fprintf(stderr, "[gguf_loader] qwen4exp: ple.layers lists %llu layers; only one n-gram "
                        "embedding layer is supported\n", (unsigned long long)n_ple);
        return TN_ERR_UNSUPPORTED;
    }
    const int layer = meta_array_at(hdr, k, 0);
    q->ngram    = (int)gguf_meta_u32(hdr, MK("ple.ngram_size"), 0);
    q->per_gram = (int)gguf_meta_u32(hdr, MK("ple.heads_per_ngram"), 0);
    q->conv_k   = (int)gguf_meta_u32(hdr, MK("ple.conv_kernel"), 0);
    q->eos      = (int)gguf_meta_u32(hdr, MK("ple.eos_token_id"), 0);
    q->row_dim  = (int)gguf_meta_u32(hdr, MK("embedding_length_per_layer_input"), 0);
    q->n_heads  = (q->ngram - 1) * q->per_gram;
    if (layer < 0 || layer >= cfg->n_layers || q35_layer_is_full_attn(mc, layer) ||
        q->ngram < 2 || q->ngram > Q4_MAX_NGRAM || q->per_gram <= 0 || q->conv_k < 2 ||
        q->n_heads > Q4_MAX_PLE_HEADS || q->row_dim <= 0) {
        fprintf(stderr, "[gguf_loader] qwen4exp: invalid n-gram embedding metadata (layer %d, "
                        "ngram %d, heads %d, conv %d, row %d)\n", layer, q->ngram, q->n_heads,
                q->conv_k, q->row_dim);
        return TN_ERR_INVALID_CONFIG;
    }
    if (q4_u64_array(hdr, MK("ple.layer_multipliers"), q->mult, q->ngram) != 0 ||
        q4_u64_array(hdr, MK("ple.head_offsets"), q->head_off, q->n_heads) != 0 ||
        q4_u64_array(hdr, MK("ple.head_vocab_sizes"), q->head_vocab, q->n_heads) != 0)
        return TN_ERR_INVALID_CONFIG;
#undef MK
    /* The table: [row_dim, rows], rows covering every head's range, in a
     * type gguf_dequant decodes a row of. An FP8 table's scale is not read. */
    if (gguf_find_tensor(hdr, "per_layer_token_embd.scale")) {
        fprintf(stderr, "[gguf_loader] qwen4exp: a scaled (FP8) n-gram table is not supported\n");
        return TN_ERR_UNSUPPORTED;
    }
    const GGUFTensor *t = gguf_find_tensor(hdr, "per_layer_token_embd.weight");
    const size_t rb = t ? quant_bytes_for_elems(t->type, (size_t)q->row_dim) : 0;
    if (!t || t->n_dims != 2 || t->dims[0] != (uint64_t)q->row_dim || rb == 0 ||
        t->size_bytes / rb < t->dims[1]) {
        fprintf(stderr, "[gguf_loader] qwen4exp: per_layer_token_embd.weight is missing or not "
                        "[%d, rows] in a supported type\n", q->row_dim);
        return TN_ERR_INVALID_WEIGHTS;
    }
    for (int h = 0; h < q->n_heads; h++)
        if (q->head_vocab[h] == 0 || q->head_off[h] + q->head_vocab[h] > t->dims[1]) {
            fprintf(stderr, "[gguf_loader] qwen4exp: n-gram head %d's rows pass the table's "
                            "%llu\n", h, (unsigned long long)t->dims[1]);
            return TN_ERR_INVALID_WEIGHTS;
        }
    float probe[256];
    if (q->row_dim > 256 || gguf_dequant(probe, t->data, (int)t->type, (size_t)q->row_dim) != 0) {
        fprintf(stderr, "[gguf_loader] qwen4exp: the n-gram table's type %s has no row decoder\n",
                gguf_type_name(t->type));
        return TN_ERR_UNSUPPORTED;
    }
    q->table = (const uint8_t *)t->data;
    q->table_type = (int)t->type;
    q->table_row_bytes = rb;
    q->table_rows = t->dims[1];

    /* The layer's key, value, norms and conv. */
    const int dim = cfg->dim, wide = q->hc * dim, emb_w = q->n_heads * q->row_dim;
    TernaryError e;
    snprintf(nb, sizeof(nb), "blk.%d.ple_key.weight", layer);
    if ((e = q35_proj(hdr, store, nb, wide, emb_w, &q->key, &q->key_type)) != TN_OK) return e;
    snprintf(nb, sizeof(nb), "blk.%d.ple_value.weight", layer);
    if ((e = q35_proj(hdr, store, nb, dim, emb_w, &q->value, &q->value_type)) != TN_OK) return e;
    const float **norms[3] = { &q->norm_key, &q->norm_query, &q->norm_conv };
    static const char *const nn[3] = { "key", "query", "conv" };
    for (int i = 0; i < 3; i++) {
        snprintf(nb, sizeof(nb), "blk.%d.ple_norm_%s.weight", layer, nn[i]);
        *norms[i] = norm_to_f32(hdr, nb, (size_t)wide, store);
        if (!*norms[i]) return TN_ERR_INVALID_WEIGHTS;
    }
    snprintf(nb, sizeof(nb), "blk.%d.ple_conv1d.weight", layer);
    q->conv = norm_to_f32(hdr, nb, (size_t)wide * (size_t)q->conv_k, store);
    if (!q->conv) return TN_ERR_INVALID_WEIGHTS;
    q->ple_layer = layer;
    return TN_OK;
}

/* w->q4: the hc constants, every layer's two mixers, the head's mixer and
 * the n-gram embedding. */
/* The sparse attention's indexer of every layer with a compress ratio
 * (transformer/qwen4_qsa.h). */
static TernaryError q4_indexer(Qwen4Weights *q, const Config *cfg, const MoEConfig *mc,
                               const GGUFHeader *hdr, GGUFWeightStore *store) {
    char nb[128];
    q->qsa = (Qwen4Indexer *)calloc((size_t)cfg->n_layers, sizeof(*q->qsa));
    if (!q->qsa) return TN_ERR_OOM;
    const int d = mc->qsa_dim;
    for (int l = 0; l < cfg->n_layers; l++) {
        if (!q35_layer_is_full_attn(mc, l)) continue;
        Qwen4Indexer *ix = &q->qsa[l];
        snprintf(nb, sizeof(nb), "blk.%d.indexer.q_proj.weight", l);
        TernaryError e = q35_proj(hdr, store, nb, mc->qsa_heads * d, cfg->dim, &ix->q_proj,
                                  &ix->q_type);
        if (e != TN_OK) return e;
        snprintf(nb, sizeof(nb), "blk.%d.indexer.k_proj.weight", l);
        if ((e = q35_proj(hdr, store, nb, d, cfg->dim, &ix->k_proj, &ix->k_type)) != TN_OK)
            return e;
        snprintf(nb, sizeof(nb), "blk.%d.indexer.q_norm.weight", l);
        ix->q_norm = norm_to_f32(hdr, nb, (size_t)d, store);
        snprintf(nb, sizeof(nb), "blk.%d.indexer.k_norm.weight", l);
        ix->k_norm = norm_to_f32(hdr, nb, (size_t)d, store);
        if (!ix->q_norm || !ix->k_norm) return TN_ERR_INVALID_WEIGHTS;
    }
    return TN_OK;
}

static TernaryError weights_from_gguf_qwen4(TransformerWeights *w, const Config *cfg,
                                            const MoEConfig *mc, const GGUFHeader *hdr,
                                            GGUFWeightStore *store) {
    char k[128], nb[128];
    snprintf(k, sizeof(k), "%s.hyper_connection.count", hdr->arch);
    const int hc = (int)gguf_meta_u32(hdr, k, 0);
    snprintf(k, sizeof(k), "%s.hyper_connection.low_rank", hdr->arch);
    const int lr = (int)gguf_meta_u32(hdr, k, 0);
    if (hc < 2 || hc > 16 || lr <= 0) {
        fprintf(stderr, "[gguf_loader] qwen4exp: hyper_connection.count %d (2..16) or .low_rank "
                        "%d is invalid\n", hc, lr);
        return TN_ERR_INVALID_CONFIG;
    }
    Qwen4Weights *q = (Qwen4Weights *)calloc(1, sizeof(*q));
    if (!q) return TN_ERR_OOM;
    w->q4 = q;   /* freed by weights_free_pointers() from here on */
    q->hc = hc;
    q->low_rank = lr;
    q->attn = (Qwen4Mixer *)calloc((size_t)cfg->n_layers, sizeof(*q->attn));
    q->ffn = (Qwen4Mixer *)calloc((size_t)cfg->n_layers, sizeof(*q->ffn));
    if (!q->attn || !q->ffn) return TN_ERR_OOM;
    for (int l = 0; l < cfg->n_layers; l++) {
        TernaryError e;
        snprintf(nb, sizeof(nb), "blk.%d.hc_attn", l);
        if ((e = q4_mixer(&q->attn[l], hdr, store, nb, 1, hc, lr, cfg->dim)) != TN_OK) return e;
        snprintf(nb, sizeof(nb), "blk.%d.hc_ffn", l);
        if ((e = q4_mixer(&q->ffn[l], hdr, store, nb, 1, hc, lr, cfg->dim)) != TN_OK) return e;
    }
    TernaryError e = q4_mixer(&q->head, hdr, store, "output_hc", 0, hc, lr, cfg->dim);
    if (e != TN_OK) return e;
    /* An MTP block's file (gguf_qwen4_mtp_view): its input projection and
     * norms. */
    if (gguf_find_tensor(hdr, "blk.0.nextn.eh_proj.weight")) {
        e = q35_proj(hdr, store, "blk.0.nextn.eh_proj.weight", cfg->dim, 2 * cfg->dim, &q->mtp_eh,
                     &q->mtp_eh_type);
        if (e != TN_OK) return e;
        q->mtp_enorm = norm_to_f32(hdr, "blk.0.nextn.enorm.weight", (size_t)cfg->dim, store);
        q->mtp_hnorm = norm_to_f32(hdr, "blk.0.nextn.hnorm.weight", (size_t)hc * cfg->dim, store);
        if (!q->mtp_enorm || !q->mtp_hnorm) return TN_ERR_INVALID_WEIGHTS;
    }
    if (mc->qsa_ratio > 0 && (e = q4_indexer(q, cfg, mc, hdr, store)) != TN_OK) return e;
    return q4_ple(q, cfg, mc, hdr, store);
}

/* A tensor name's "blk.<from>." prefix as "blk.<to>.", in place; 1 when it
 * had it. */
static int blk_rename(char *name, size_t cap, int from, int to) {
    char pre[24], to_pre[24];
    const int np = snprintf(pre, sizeof(pre), "blk.%d.", from);
    const int nt = snprintf(to_pre, sizeof(to_pre), "blk.%d.", to);
    const size_t rest = strlen(name) - (size_t)np;
    if (strncmp(name, pre, (size_t)np) != 0 || (size_t)nt + rest + 1 > cap) return 0;
    memmove(name + nt, name + np, rest + 1);
    memcpy(name, to_pre, (size_t)nt);
    return 1;
}

int gguf_qwen4_mtp_view(GGUFHeader *hdr) {
    if (strcmp(hdr->arch, "qwen4exp") != 0) return 0;
    char k[128], nb[GGUF_MAX_KEY_LEN];
    snprintf(k, sizeof(k), "%s.block_count", hdr->arch);
    GGUFMeta *bc = (GGUFMeta *)gguf_meta_find(hdr, k);
    snprintf(k, sizeof(k), "%s.nextn_predict_layers", hdr->arch);
    GGUFMeta *nx = (GGUFMeta *)gguf_meta_find(hdr, k);
    if (!bc || !nx || bc->val_type != GGUF_VAL_UINT32 || nx->val_type != GGUF_VAL_UINT32 ||
        nx->val.u32 != 1 || bc->val.u32 < 2)
        return 0;
    const int last = (int)bc->val.u32 - 1;
    snprintf(nb, sizeof(nb), "blk.%d.nextn.eh_proj.weight", last);
    if (!gguf_find_tensor(hdr, nb) || gguf_find_tensor(hdr, "blk.0.attn_q.weight")) return 0;
    /* The block's tensors as layer 0's, its head mixer as the model's. */
    static const char *const head[3][2] = {
        { "blk.0.nextn.hc_head_norm.weight", "output_hc_norm.weight" },
        { "blk.0.nextn.hc_head_down.weight", "output_hc_down.weight" },
        { "blk.0.nextn.hc_head_up.weight", "output_hc_up.weight" },
    };
    for (uint64_t i = 0; i < hdr->n_tensors; i++) {
        char *name = hdr->tensors[i].name;
        if (!blk_rename(name, sizeof(hdr->tensors[i].name), last, 0)) continue;
        for (int h = 0; h < 3; h++)
            if (strcmp(name, head[h][0]) == 0) snprintf(name, GGUF_MAX_KEY_LEN, "%s", head[h][1]);
    }
    /* One full-attention layer, no MTP layer past it. */
    bc->val.u32 = 1;
    nx->val.u32 = 0;
    snprintf(k, sizeof(k), "%s.full_attention_interval", hdr->arch);
    GGUFMeta *fi = (GGUFMeta *)gguf_meta_find(hdr, k);
    if (fi && fi->val_type == GGUF_VAL_UINT32) fi->val.u32 = 1;
    return 1;
}

int gguf_nextn_view(GGUFHeader *hdr) {
    if (strcmp(hdr->arch, "deepseek2") != 0) return 0;
    char k[128], nb[GGUF_MAX_KEY_LEN];
    snprintf(k, sizeof(k), "%s.block_count", hdr->arch);
    GGUFMeta *bc = (GGUFMeta *)gguf_meta_find(hdr, k);
    snprintf(k, sizeof(k), "%s.nextn_predict_layers", hdr->arch);
    GGUFMeta *nx = (GGUFMeta *)gguf_meta_find(hdr, k);
    if (!bc || !nx || bc->val_type != GGUF_VAL_UINT32 || nx->val_type != GGUF_VAL_UINT32 ||
        nx->val.u32 != 1 || bc->val.u32 < 2)
        return 0;
    const int last = (int)bc->val.u32 - 1;
    snprintf(nb, sizeof(nb), "blk.%d.nextn.eh_proj.weight", last);
    if (!gguf_find_tensor(hdr, nb)) return 0;
    /* The trunk's own head and layers out of the way, then the layer's
     * tensors as layer 0's and its head (when it has one) as the model's. */
    static const char *const head[3][2] = {
        { "blk.0.nextn.shared_head_norm.weight", "output_norm.weight" },
        { "blk.0.nextn.shared_head_head.weight", "output.weight" },
        { "blk.0.nextn.embed_tokens.weight", "token_embd.weight" },
    };
    snprintf(nb, sizeof(nb), "blk.%d.", last);
    const size_t np = strlen(nb);
    for (uint64_t i = 0; i < hdr->n_tensors; i++) {
        char *name = hdr->tensors[i].name;
        if (strncmp(name, "blk.", 4) == 0 && strncmp(name, nb, np) != 0) name[0] = '~';
    }
    for (int h = 0; h < 3; h++) {
        snprintf(nb, sizeof(nb), "blk.%d.%s", last, head[h][0] + 6);
        GGUFTensor *own = (GGUFTensor *)gguf_find_tensor(hdr, head[h][1]);
        if (own && gguf_find_tensor(hdr, nb)) own->name[0] = '~';
    }
    for (uint64_t i = 0; i < hdr->n_tensors; i++) {
        char *name = hdr->tensors[i].name;
        if (!blk_rename(name, sizeof(hdr->tensors[i].name), last, 0)) continue;
        for (int h = 0; h < 3; h++)
            if (strcmp(name, head[h][0]) == 0) snprintf(name, GGUF_MAX_KEY_LEN, "%s", head[h][1]);
    }
    /* One layer, dense or MoE as the file's last layer is, no nextn layer
     * past it. */
    bc->val.u32 = 1;
    nx->val.u32 = 0;
    snprintf(k, sizeof(k), "%s.leading_dense_block_count", hdr->arch);
    GGUFMeta *ld = (GGUFMeta *)gguf_meta_find(hdr, k);
    if (ld && ld->val_type == GGUF_VAL_UINT32)
        ld->val.u32 = gguf_find_tensor(hdr, "blk.0.ffn_gate_exps.weight") ? 0 : 1;
    return 1;
}

#define Q35_PROJ(field, types, tname, d_rows, n_inner) do {                \
    snprintf(name_buf, sizeof(name_buf), "blk.%d." tname, l);             \
    TernaryError _e = q35_proj(hdr, store, name_buf, (d_rows), (n_inner), \
                               &(field)[l], &(types)[l]);                 \
    if (_e != TN_OK) return _e;                                            \
} while(0)

#define Q35_LOAD_NORM(field, tname, n_elems) do {                          \
    snprintf(name_buf, sizeof(name_buf), "blk.%d." tname, l);             \
    (field)[l] = norm_to_f32(hdr, name_buf, (size_t)(n_elems), store);    \
    if (!(field)[l]) return TN_ERR_INVALID_WEIGHTS;                        \
} while(0)

/* The Bonsai models' PrismML Q2_0 embedding and head, zero-copy (the
 * forward pass's q35_is_q2_0_model branches); a BF16 head only when the
 * user asked for a --classifier format. */
static TernaryError q35_q2_0_tables(TransformerWeights *w, const Config *cfg,
                                    const GGUFHeader *hdr, GGUFWeightStore *store) {
    const GGUFTensor *temb = gguf_find_tensor(hdr, "token_embd.weight");
    const GGUFTensor *tout = gguf_find_tensor(hdr, "output.weight");
    if (!tout || tout->type != GGUF_TYPE_Q2_0 || tout->q2_0_group != 128) {
        fprintf(stderr, "[gguf_loader] qwen35: a PrismML Q2_0 token_embd.weight needs a "
                        "PrismML Q2_0 output.weight\n");
        return TN_ERR_INVALID_WEIGHTS;
    }
    w->q35_token_embd_raw = temb->data;
    w->q35_output_raw = tout->data;
    w->q35_is_q2_0_model = true;
    const TnHardwareProfile *hw_cls = tn_hardware_profile_get();
    if (!hw_cls || !hw_cls->classifier_explicit) return TN_OK;
    const size_t n = (size_t)cfg->vocab_size * (size_t)cfg->dim;
    float *tmp_f32 = (float *)malloc(n * sizeof(float));
    tn_u16 *bf16_buf = (tn_u16 *)malloc(n * sizeof(tn_u16));
    if (tmp_f32 && bf16_buf) {
        gguf_dequant_q2_0(tmp_f32, tout->data, n);
        for (size_t i = 0; i < n; i++) bf16_buf[i] = f32_to_bf16_round(tmp_f32[i]);
        if (store_add(store, bf16_buf) == 0) {
            w->wcls = bf16_buf;
            weights_build_classifier_quant(w, cfg);
        } else {
            free(bf16_buf);
        }
    } else {
        free(bf16_buf);
    }
    free(tmp_f32);
    return TN_OK;
}

static TernaryError weights_from_gguf_qwen35(
        TransformerWeights *w, const Config *cfg, const GGUFHeader *hdr,
        const MoEConfig *mc, GGUFWeightStore *store) {

    int dim        = cfg->dim;
    int hidden_dim = cfg->hidden_dim;
    int nl         = cfg->n_layers;
    int n_head     = cfg->n_heads;
    int n_kv       = cfg->n_kv_heads;
    int head_dim   = mc->attn_head_dim;             /* NOT dim/n_heads for this arch */
    int key_dim    = mc->ssm_group_count * mc->ssm_state_size;
    int value_dim  = mc->ssm_inner_size;
    int conv_dim   = key_dim * 2 + value_dim;
    int n_v_heads  = mc->ssm_time_step_rank;
    char name_buf[128];

    /* Qwen3.5-MoE: the per-layer expert and shared-expert type arrays that
     * load_routed_experts and load_shared_expert_raw fill (as the generic
     * loader allocates them). */
    if (mc->is_moe) {
        w->expert_w2_quant_per_layer  = (int *)calloc((size_t)nl, sizeof(int));
        w->expert_w13_quant_per_layer = (int *)calloc((size_t)nl, sizeof(int));
        if (!w->expert_w2_quant_per_layer || !w->expert_w13_quant_per_layer) return TN_ERR_OOM;
    }
    if (mc->n_shared_experts > 0) {
        w->shared_w1_type_per_layer = (int *)calloc((size_t)nl, sizeof(int));
        w->shared_w2_type_per_layer = (int *)calloc((size_t)nl, sizeof(int));
        w->shared_w3_type_per_layer = (int *)calloc((size_t)nl, sizeof(int));
        if (!w->shared_w1_type_per_layer || !w->shared_w2_type_per_layer ||
            !w->shared_w3_type_per_layer)
            return TN_ERR_OOM;
    }

    /* Qwen4: hyper-connection mixers in place of the layer norms. */
    const int q4 = strcmp(hdr->arch, "qwen4exp") == 0;
    if (q4) {
        TernaryError qe = weights_from_gguf_qwen4(w, cfg, mc, hdr, store);
        if (qe != TN_OK) return qe;
    }
    for (int l = 0; l < nl; l++) {
        if (!q4) {
            Q35_LOAD_NORM(w->rms_att_weight, "attn_norm.weight", dim);
            Q35_LOAD_NORM(w->rms_ffn_weight, "post_attention_norm.weight", dim);
        }

        if (mc->is_moe) {
            /* Qwen3.5-MoE: the router and routed experts, and the shared
             * expert with its sigmoid gate, in place of the dense FFN. */
            TernaryError re = load_routed_experts(w, hdr, store, l, dim, mc->num_experts,
                                                  mc->expert_hidden_dim);
            if (re == TN_OK && mc->n_shared_experts > 0) {
                re = load_shared_expert_raw(w, hdr, l, dim, mc->shared_expert_hidden_dim);
                if (re == TN_OK) {
                    /* F32 as bartowski's files store it; F16/BF16 decoded. */
                    snprintf(name_buf, sizeof(name_buf), "blk.%d.ffn_gate_inp_shexp.weight", l);
                    w->moe_shared_gate[l] = norm_to_f32(hdr, name_buf, (size_t)dim, store);
                    if (!w->moe_shared_gate[l]) re = TN_ERR_INVALID_WEIGHTS;
                }
            }
            if (re != TN_OK) return re;
        } else {
            /* Dense SwiGLU FFN, shared by both layer types, as the generic path's */
            Q35_PROJ(w->w1, w->w1_type, "ffn_gate.weight", hidden_dim, dim);
            Q35_PROJ(w->w3, w->w3_type, "ffn_up.weight", hidden_dim, dim);
            Q35_PROJ(w->w2, w->w2_type, "ffn_down.weight", dim, hidden_dim);
            w->s1[l] = w->s2[l] = w->s3[l] = 1.0f;
        }

        if (q35_layer_is_full_attn(mc, l)) {
            /* Full attention: GQA + QK-norm + partial rotary + gated output.
             * wq holds the combined [Q | gate] projection (width 2*n_head*head_dim). */
            Q35_PROJ(w->wq, w->wq_type, "attn_q.weight", 2 * n_head * head_dim, dim);
            Q35_PROJ(w->wk, w->wk_type, "attn_k.weight", n_kv * head_dim, dim);
            Q35_PROJ(w->wv, w->wv_type, "attn_v.weight", n_kv * head_dim, dim);
            Q35_PROJ(w->wo, w->wo_type, "attn_output.weight", dim, n_head * head_dim);
            Q35_LOAD_NORM(w->q35_attn_q_norm, "attn_q_norm.weight", head_dim);
            Q35_LOAD_NORM(w->q35_attn_k_norm, "attn_k_norm.weight", head_dim);
            w->sq[l] = w->sk[l] = w->sv[l] = w->so[l] = 1.0f;
        } else {
            /* Linear attention (Gated DeltaNet): qkv and gate, and beta and
             * alpha, as separate tensors or each pair fused. */
            TernaryError fe = TN_OK;
            int r = q35_fused_pair(hdr, store, l, "attn_qkv_gate.weight", conv_dim, value_dim, dim,
                                   &w->q35_ssm_qkv[l], &w->q35_ssm_type[0][l],
                                   &w->q35_ssm_gate[l], &w->q35_ssm_type[1][l], &fe);
            if (r < 0) return fe;
            if (r > 0) {
                Q35_PROJ(w->q35_ssm_qkv,  w->q35_ssm_type[0], "attn_qkv.weight", conv_dim, dim);
                Q35_PROJ(w->q35_ssm_gate, w->q35_ssm_type[1], "attn_gate.weight", value_dim, dim);
            }
            Q35_LOAD_NORM(w->q35_ssm_conv1d, "ssm_conv1d.weight", (size_t)mc->ssm_conv_kernel * conv_dim);
            Q35_LOAD_NORM(w->q35_ssm_dt_bias, "ssm_dt.bias", n_v_heads);
            Q35_LOAD_NORM(w->q35_ssm_a,      "ssm_a", n_v_heads);
            r = q35_fused_pair(hdr, store, l, "ssm_beta_alpha.weight", n_v_heads, n_v_heads, dim,
                               &w->q35_ssm_beta[l], &w->q35_ssm_type[3][l],
                               &w->q35_ssm_alpha[l], &w->q35_ssm_type[2][l], &fe);
            if (r < 0) return fe;
            if (r > 0 && mc->q35_block_heads)
                r = q3next_ba(hdr, store, l, mc->ssm_group_count, n_v_heads, dim,
                              &w->q35_ssm_beta[l], &w->q35_ssm_type[3][l],
                              &w->q35_ssm_alpha[l], &w->q35_ssm_type[2][l], &fe);
            if (r < 0) return fe;
            if (r > 0) {
                Q35_PROJ(w->q35_ssm_alpha, w->q35_ssm_type[2], "ssm_alpha.weight", n_v_heads, dim);
                Q35_PROJ(w->q35_ssm_beta,  w->q35_ssm_type[3], "ssm_beta.weight", n_v_heads, dim);
            }
            Q35_LOAD_NORM(w->q35_ssm_norm,   "ssm_norm.weight", mc->ssm_state_size);
            Q35_PROJ(w->q35_ssm_out,   w->q35_ssm_type[4], "ssm_out.weight", dim, value_dim);
        }
    }

    w->rms_final_weight = q4 ? NULL : norm_to_f32(hdr, "output_norm.weight", (size_t)dim, store);
    if (!q4 && !w->rms_final_weight) return TN_ERR_INVALID_WEIGHTS;

    /* Token embedding and head: the Bonsai models' PrismML Q2_0 pair stays
     * zero-copy; any other file decodes the embedding to F32 for the lookup
     * and keeps its head (or the tied embedding) as load_bf16_embedding_and_output
     * does for the other MoE-family loaders. */
    const GGUFTensor *temb = gguf_find_tensor(hdr, "token_embd.weight");
    if (!temb) {
        fprintf(stderr, "[gguf_loader] missing 'token_embd.weight'\n");
        return TN_ERR_INVALID_WEIGHTS;
    }
    if (!tensor_table_ok(temb, (uint64_t)dim, (uint64_t)cfg->vocab_size))
        return TN_ERR_INVALID_WEIGHTS;
    TernaryError te;
    if (temb->type == GGUF_TYPE_Q2_0 && temb->q2_0_group == 128) {
        te = q35_q2_0_tables(w, cfg, hdr, store);
    } else {
        te = load_bf16_embedding_and_output(w, cfg, hdr, store, 1);
        if (te == TN_OK) weights_build_classifier_quant(w, cfg);
    }
    if (te != TN_OK) return te;

    w->layers_are_ternary = false;
    w->wcls_is_ternary    = false;
    w->wcls_scale         = 1.0f;

    printf("[GGUF-Q35] Weights loaded (%d layers, full_attention_interval=%d%s)\n", nl,
           mc->full_attention_interval, w->q35_is_q2_0_model ? ", PrismML Q2_0" : "");
    return TN_OK;
}

#undef Q35_PROJ
#undef Q35_LOAD_NORM

/* ── weights_from_gguf_qwen3moe() — Qwen3-MoE (e.g. Qwen3-30B-A3B) loader ─
 *
 * Plain GQA attention (per-head QK-norm, no MLA compression) + routed MoE
 * FFN (no shared experts, no leading dense layers). head_dim is independent
 * of dim/n_heads (see MoEConfig.attn_head_dim), so wq/wo widths are q_rows-
 * based, NOT dim*dim like the generic dense loader assumes — consumed by
 * qwen3moe_attention.c's dedicated forward function, not attention.c's
 * generic GQA branch (see that file's header comment for why). */

static TernaryError weights_from_gguf_qwen3moe(
        TransformerWeights *w, const Config *cfg, const GGUFHeader *hdr,
        const MoEConfig *mc, GGUFWeightStore *store) {

    int dim         = cfg->dim;
    int nl          = cfg->n_layers;
    int n_heads     = cfg->n_heads;
    int n_kv_heads  = cfg->n_kv_heads;
    int head_dim    = mc->attn_head_dim;   /* NOT dim/n_heads for this arch */
    int q_rows      = n_heads    * head_dim;
    int kv_rows     = n_kv_heads * head_dim;
    int num_experts = mc->num_experts;
    int exp_hid     = mc->expert_hidden_dim;
    char name_buf[128];

    w->expert_w2_quant_per_layer  = (int *)calloc((size_t)nl, sizeof(int));
    w->expert_w13_quant_per_layer = (int *)calloc((size_t)nl, sizeof(int));
    if (!w->expert_w2_quant_per_layer || !w->expert_w13_quant_per_layer) return TN_ERR_OOM;

    for (int l = 0; l < nl; l++) {
        /* Attention/FFN norms */
        snprintf(name_buf, sizeof(name_buf), "blk.%d.attn_norm.weight", l);
        w->rms_att_weight[l] = norm_to_f32(hdr, name_buf, (size_t)dim, store);
        if (!w->rms_att_weight[l]) return TN_ERR_INVALID_WEIGHTS;

        snprintf(name_buf, sizeof(name_buf), "blk.%d.ffn_norm.weight", l);
        w->rms_ffn_weight[l] = norm_to_f32(hdr, name_buf, (size_t)dim, store);
        if (!w->rms_ffn_weight[l]) return TN_ERR_INVALID_WEIGHTS;

        /* Per-head QK-norm */
        snprintf(name_buf, sizeof(name_buf), "blk.%d.attn_q_norm.weight", l);
        w->qwen3moe_attn_q_norm[l] = norm_to_f32(hdr, name_buf, (size_t)head_dim, store);
        if (!w->qwen3moe_attn_q_norm[l]) return TN_ERR_INVALID_WEIGHTS;

        snprintf(name_buf, sizeof(name_buf), "blk.%d.attn_k_norm.weight", l);
        w->qwen3moe_attn_k_norm[l] = norm_to_f32(hdr, name_buf, (size_t)head_dim, store);
        if (!w->qwen3moe_attn_k_norm[l]) return TN_ERR_INVALID_WEIGHTS;

        /* GQA attention projections, q_rows/kv_rows wide (head_dim is
         * independent of dim/n_heads for this arch), kept in their file
         * types for the quantized kernels (load_proj_typed). */
        static const char *const proj[4] = { "attn_q.weight", "attn_k.weight", "attn_v.weight",
                                             "attn_output.weight" };
        tn_i8 **field[4] = { w->wq, w->wk, w->wv, w->wo };
        int *type[4] = { w->wq_type, w->wk_type, w->wv_type, w->wo_type };
        const int rows[4] = { q_rows, kv_rows, kv_rows, dim }, cols[4] = { dim, dim, dim, q_rows };
        for (int i = 0; i < 4; i++) {
            snprintf(name_buf, sizeof(name_buf), "blk.%d.%s", l, proj[i]);
            TernaryError pe = load_proj_typed(hdr, store, name_buf, rows[i], cols[i], &field[i][l],
                                              &type[i][l]);
            if (pe != TN_OK) return pe;
        }
        w->sq[l] = w->sk[l] = w->sv[l] = w->so[l] = 1.0f;

        /* Router and routed experts (no shared experts for this arch) */
        TernaryError re = load_routed_experts(w, hdr, store, l, dim, num_experts, exp_hid);
        if (re != TN_OK) return re;
    }

    w->rms_final_weight = norm_to_f32(hdr, "output_norm.weight", (size_t)dim, store);
    if (!w->rms_final_weight) return TN_ERR_INVALID_WEIGHTS;

    /* Set expert quant flags from layer 0 (first_k_dense_replace=0 means
     * every layer is MoE for this arch, unlike deepseek2's leading-dense
     * layers). */
    {
        const GGUFTensor *tg = gguf_find_tensor(hdr, "blk.0.ffn_gate_exps.weight");
        const GGUFTensor *td = gguf_find_tensor(hdr, "blk.0.ffn_down_exps.weight");
        w->expert_w13_quant_type = tg ? (int)tg->type : GGUF_TYPE_Q4_K;
        w->expert_w2_quant_type  = td ? (int)td->type : GGUF_TYPE_Q4_K;
        w->has_expert_quant      = true;
    }

    w->layers_are_ternary = false;
    w->wcls_is_ternary    = false;
    w->wcls_scale         = 1.0f;
    /* wq_type/wk_type/wv_type/wo_type were set per-layer by load_proj_typed
     * above; w1_type/w2_type/w3_type stay at their zero-init default
     * (WEIGHT_TYPE_F32) since this arch has no dense FFN layers to read
     * them — every layer routes through moe_ffn_forward instead. */

    printf("[GGUF-Q3MOE] Weights loaded (%d layers, %d experts/layer, top-%d, "
           "head_dim=%d)\n", nl, num_experts, mc->num_experts_per_tok, head_dim);
    return TN_OK;
}

/* ── weights_from_gguf() ──────────────────────────────────────────────────── */

/* ── weights_from_gguf_mamba() — Phase 22-SSM Mamba-1 loader ─────────────── */

/* Mamba projection: shared typed policy (load_proj_typed above). */
static TernaryError mamba_load_proj(const GGUFHeader *hdr, GGUFWeightStore *store,
                                    const char *name, int d_rows, int n_inner,
                                    tn_i8 **out, int *type_out) {
    return load_proj_typed(hdr, store, name, d_rows, n_inner, out, type_out);
}

/* RWKV-7 (llama.cpp rwkv7.cpp load_arch_tensors): every layer's
 * LayerNorms, lerps, LoRAs and projections (transformer/rwkv7.h); the
 * projections in any type the dense kernels run. */
static TernaryError weights_from_gguf_rwkv7(TransformerWeights *w, const Config *cfg,
                                            const GGUFHeader *hdr, GGUFWeightStore *store) {
    char k[128], nm[128];
#define MK(suffix) (snprintf(k, sizeof(k), "%s." suffix, hdr->arch), k)
    Rwkv7Weights *rw = (Rwkv7Weights *)calloc(1, sizeof(*rw));
    if (!rw) return TN_ERR_OOM;
    w->rwkv7 = rw;   /* owned by w from here on (weights_free_pointers) */
    const int D = cfg->dim;
    rw->n_layers = cfg->n_layers;
    rw->dim = D;
    rw->ffn = cfg->hidden_dim;
    rw->head_size = (int)gguf_meta_u32(hdr, MK("wkv.head_size"), 0);
    rw->n_decay = (int)gguf_meta_u32(hdr, MK("attention.decay_lora_rank"), 0);
    rw->n_iclr = (int)gguf_meta_u32(hdr, MK("attention.iclr_lora_rank"), 0);
    rw->n_vres = (int)gguf_meta_u32(hdr, MK("attention.value_residual_mix_lora_rank"), 0);
    rw->n_gate = (int)gguf_meta_u32(hdr, MK("attention.gate_lora_rank"), 0);
    rw->norm_eps = gguf_meta_f32(hdr, MK("attention.layer_norm_epsilon"), 1e-5f);
#undef MK
    if (rw->head_size <= 0 || D % rw->head_size != 0 || rw->head_size > 1024 ||
        rw->n_decay <= 0 || rw->n_iclr <= 0 || rw->n_vres <= 0 || rw->n_gate <= 0 ||
        rw->n_decay > D || rw->n_iclr > D || rw->n_vres > D || rw->n_gate > D || rw->ffn <= 0) {
        fprintf(stderr, "[gguf_loader] rwkv7: missing or unsupported wkv.head_size, LoRA ranks "
                        "or feed_forward_length\n");
        return TN_ERR_INVALID_CONFIG;
    }
    rw->layers = (Rwkv7Layer *)calloc((size_t)cfg->n_layers, sizeof(Rwkv7Layer));
    if (!rw->layers) return TN_ERR_OOM;
    rw->emb_norm = norm_to_f32(hdr, "token_embd_norm.weight", (size_t)D, store);
    rw->emb_norm_b = norm_to_f32(hdr, "token_embd_norm.bias", (size_t)D, store);
    w->rms_final_weight = norm_to_f32(hdr, "output_norm.weight", (size_t)D, store);
    w->final_norm_b = norm_to_f32(hdr, "output_norm.bias", (size_t)D, store);
    if (!rw->emb_norm || !rw->emb_norm_b || !w->rms_final_weight || !w->final_norm_b)
        return TN_ERR_INVALID_WEIGHTS;
#define RN(dst, suffix, n) do { snprintf(nm, sizeof(nm), "blk.%d." suffix, l);              \
        if (!((dst) = norm_to_f32(hdr, nm, (size_t)(n), store))) return TN_ERR_INVALID_WEIGHTS; \
    } while (0)
#define RP(dst, type, suffix, rows, cols) do { tn_i8 *p_;                                    \
        snprintf(nm, sizeof(nm), "blk.%d." suffix, l);                                       \
        TernaryError pe_ = load_proj_typed(hdr, store, nm, (rows), (cols), &p_, &(type));   \
        if (pe_ != TN_OK) return pe_;                                                        \
        (dst) = (const uint8_t *)p_; } while (0)
    for (int l = 0; l < cfg->n_layers; l++) {
        Rwkv7Layer *L = &rw->layers[l];
        RN(L->att_norm, "attn_norm.weight", D);
        RN(L->att_norm_b, "attn_norm.bias", D);
        RN(L->ffn_norm, "attn_norm_2.weight", D);
        RN(L->ffn_norm_b, "attn_norm_2.bias", D);
        RN(L->lerp, "time_mix_lerp_fused.weight", (size_t)6 * D);
        RN(L->w0, "time_mix_w0.weight", D);
        RN(L->a0, "time_mix_a0.weight", D);
        RN(L->v0, "time_mix_v0.weight", D);
        RN(L->k_k, "time_mix_k_k.weight", D);
        RN(L->k_a, "time_mix_k_a.weight", D);
        RN(L->r_k, "time_mix_r_k.weight", D);
        RN(L->ln, "time_mix_ln.weight", D);
        RN(L->ln_b, "time_mix_ln.bias", D);
        RN(L->cm_lerp, "channel_mix_lerp_k.weight", D);
        RP(L->wr, L->wr_t, "time_mix_receptance.weight", D, D);
        RP(L->wk, L->wk_t, "time_mix_key.weight", D, D);
        RP(L->wv, L->wv_t, "time_mix_value.weight", D, D);
        RP(L->wo, L->wo_t, "time_mix_output.weight", D, D);
        RP(L->w1, L->w1_t, "time_mix_w1.weight", rw->n_decay, D);
        RP(L->w2, L->w2_t, "time_mix_w2.weight", D, rw->n_decay);
        RP(L->a1, L->a1_t, "time_mix_a1.weight", rw->n_iclr, D);
        RP(L->a2, L->a2_t, "time_mix_a2.weight", D, rw->n_iclr);
        RP(L->g1, L->g1_t, "time_mix_g1.weight", rw->n_gate, D);
        RP(L->g2, L->g2_t, "time_mix_g2.weight", D, rw->n_gate);
        RP(L->ck, L->ck_t, "channel_mix_key.weight", rw->ffn, D);
        RP(L->cv, L->cv_t, "channel_mix_value.weight", D, rw->ffn);
        /* Layer 0's value-residual LoRA exists in the file but is unused
         * (it is the one that sets v_first), with the iclr rank there. */
        if (l > 0) {
            RP(L->v1, L->v1_t, "time_mix_v1.weight", rw->n_vres, D);
            RP(L->v2, L->v2_t, "time_mix_v2.weight", D, rw->n_vres);
        }
    }
#undef RN
#undef RP
    /* The embedding (rows decoded per token) and the head, as Mamba's. */
    return load_bf16_embedding_and_output(w, cfg, hdr, store, 1);
}

/* RWKV-6 (llama.cpp rwkv6.cpp load_arch_tensors): every layer's LayerNorms,
 * lerps, the token-shift and decay LoRAs and the projections
 * (transformer/rwkv6.h), held in an Rwkv7Weights whose v6 member is them
 * (the RWKV stack's recurrent state and refusals cover both versions). The
 * projections in any type the dense kernels run; time_mix_w2 decoded to F32
 * (its five [dim][extra] matrices are read row by row). */
static TernaryError weights_from_gguf_rwkv6(TransformerWeights *w, const Config *cfg,
                                            const GGUFHeader *hdr, GGUFWeightStore *store) {
    char k[128], nm[128];
#define MK(suffix) (snprintf(k, sizeof(k), "%s." suffix, hdr->arch), k)
    Rwkv7Weights *r7 = (Rwkv7Weights *)calloc(1, sizeof(*r7));
    Rwkv6Weights *rw = (Rwkv6Weights *)calloc(1, sizeof(*rw));
    if (!r7 || !rw) {
        free(r7);
        free(rw);
        return TN_ERR_OOM;
    }
    r7->v6 = rw;
    w->rwkv7 = r7;   /* owned by w from here on (weights_free_pointers) */
    const int D = cfg->dim;
    rw->n_layers = r7->n_layers = cfg->n_layers;
    rw->dim = r7->dim = D;
    rw->ffn = r7->ffn = cfg->hidden_dim;
    rw->head_size = r7->head_size = (int)gguf_meta_u32(hdr, MK("wkv.head_size"), 0);
    rw->n_extra = (int)gguf_meta_u32(hdr, MK("time_mix_extra_dim"), 0);
    rw->n_decay = (int)gguf_meta_u32(hdr, MK("time_decay_extra_dim"), 0);
    rw->rescale_every = (int)gguf_meta_u32(hdr, MK("rescale_every_n_layers"), 0);
    rw->norm_eps = gguf_meta_f32(hdr, MK("attention.layer_norm_epsilon"), 1e-5f);
    const uint32_t kv = gguf_meta_u32(hdr, MK("attention.head_count_kv"), 0);
#undef MK
    if (rw->head_size <= 0 || D % rw->head_size != 0 || rw->head_size > 1024 ||
        rw->n_extra <= 0 || rw->n_decay <= 0 || 5 * rw->n_extra > D || rw->n_decay > D ||
        rw->ffn <= 0 || rw->rescale_every < 0) {
        fprintf(stderr, "[gguf_loader] rwkv6: missing or unsupported wkv.head_size, LoRA ranks "
                        "or feed_forward_length\n");
        return TN_ERR_INVALID_CONFIG;
    }
    /* QRWKV-6 (rwkv6qwen2) and grouped K/V heads are another layout. */
    if (kv != 0 && kv != (uint32_t)(D / rw->head_size)) {
        fprintf(stderr, "[gguf_loader] rwkv6: grouped key/value heads (head_count_kv %u) are "
                        "not supported\n", kv);
        return TN_ERR_UNSUPPORTED;
    }
    rw->layers = (Rwkv6Layer *)calloc((size_t)cfg->n_layers, sizeof(Rwkv6Layer));
    if (!rw->layers) return TN_ERR_OOM;
    rw->emb_norm = norm_to_f32(hdr, "token_embd_norm.weight", (size_t)D, store);
    rw->emb_norm_b = norm_to_f32(hdr, "token_embd_norm.bias", (size_t)D, store);
    w->rms_final_weight = norm_to_f32(hdr, "output_norm.weight", (size_t)D, store);
    w->final_norm_b = norm_to_f32(hdr, "output_norm.bias", (size_t)D, store);
    if (!rw->emb_norm || !rw->emb_norm_b || !w->rms_final_weight || !w->final_norm_b)
        return TN_ERR_INVALID_WEIGHTS;
#define RN(dst, suffix, n) do { snprintf(nm, sizeof(nm), "blk.%d." suffix, l);              \
        if (!((dst) = norm_to_f32(hdr, nm, (size_t)(n), store))) return TN_ERR_INVALID_WEIGHTS; \
    } while (0)
#define RP(dst, type, suffix, rows, cols) do { tn_i8 *p_;                                    \
        snprintf(nm, sizeof(nm), "blk.%d." suffix, l);                                       \
        TernaryError pe_ = load_proj_typed(hdr, store, nm, (rows), (cols), &p_, &(type));   \
        if (pe_ != TN_OK) return pe_;                                                        \
        (dst) = (const uint8_t *)p_; } while (0)
    for (int l = 0; l < cfg->n_layers; l++) {
        Rwkv6Layer *L = &rw->layers[l];
        RN(L->att_norm, "attn_norm.weight", D);
        RN(L->att_norm_b, "attn_norm.bias", D);
        RN(L->ffn_norm, "attn_norm_2.weight", D);
        RN(L->ffn_norm_b, "attn_norm_2.bias", D);
        RN(L->lerp_x, "time_mix_lerp_x.weight", D);
        RN(L->lerp, "time_mix_lerp_fused.weight", (size_t)5 * D);
        RN(L->decay, "time_mix_decay.weight", D);
        RN(L->first, "time_mix_first.weight", D);
        RN(L->ln, "time_mix_ln.weight", D);
        RN(L->ln_b, "time_mix_ln.bias", D);
        RN(L->cm_lerp_k, "channel_mix_lerp_k.weight", D);
        RN(L->cm_lerp_r, "channel_mix_lerp_r.weight", D);
        RN(L->w2, "time_mix_w2.weight", (size_t)5 * D * rw->n_extra);
        RP(L->wr, L->wr_t, "time_mix_receptance.weight", D, D);
        RP(L->wk, L->wk_t, "time_mix_key.weight", D, D);
        RP(L->wv, L->wv_t, "time_mix_value.weight", D, D);
        RP(L->wg, L->wg_t, "time_mix_gate.weight", D, D);
        RP(L->wo, L->wo_t, "time_mix_output.weight", D, D);
        RP(L->w1, L->w1_t, "time_mix_w1.weight", 5 * rw->n_extra, D);
        RP(L->d1, L->d1_t, "time_mix_decay_w1.weight", rw->n_decay, D);
        RP(L->d2, L->d2_t, "time_mix_decay_w2.weight", D, rw->n_decay);
        RP(L->ck, L->ck_t, "channel_mix_key.weight", rw->ffn, D);
        RP(L->cv, L->cv_t, "channel_mix_value.weight", D, rw->ffn);
        RP(L->cr, L->cr_t, "channel_mix_receptance.weight", D, D);
    }
#undef RN
#undef RP
    return load_bf16_embedding_and_output(w, cfg, hdr, store, 1);
}

static TernaryError weights_from_gguf_mamba(TransformerWeights *w, const Config *cfg,
                                            const GGUFHeader *hdr, const MoEConfig *mc,
                                            GGUFWeightStore *store) {
    TernaryError e = load_bf16_embedding_and_output(w, cfg, hdr, store, 1);
    if (e != TN_OK) return e;
    w->rms_final_weight = norm_to_f32(hdr, "output_norm.weight", (size_t)cfg->dim, store);
    if (!w->rms_final_weight) return TN_ERR_INVALID_WEIGHTS;

    MambaWeights *mw = NULL;
    e = mamba_weights_alloc(&mw, cfg->n_layers);
    if (e != TN_OK) return e;
    w->mamba = mw; /* owned by w from here on (weights_free_pointers) */

    const int dim = cfg->dim, di = mc->ssm_inner_size, ds = mc->ssm_state_size;
    const int dc = mc->ssm_conv_kernel, dr = mc->ssm_time_step_rank;
    char nm[128];
#define MAMBA_NORM(dst, suffix, count) do {                                       \
        snprintf(nm, sizeof(nm), "blk.%d." suffix, l);                            \
        (dst) = norm_to_f32(hdr, nm, (size_t)(count), store);                     \
        if (!(dst)) return TN_ERR_INVALID_WEIGHTS;                                \
    } while (0)
#define MAMBA_PROJ(dst, type, suffix, rows, cols) do {                            \
        snprintf(nm, sizeof(nm), "blk.%d." suffix, l);                            \
        TernaryError pe = mamba_load_proj(hdr, store, nm, (rows), (cols), &(dst), &(type)); \
        if (pe != TN_OK) return pe;                                               \
    } while (0)
    for (int l = 0; l < cfg->n_layers; l++) {
        MAMBA_NORM(mw->norm[l],   "attn_norm.weight",       dim);
        MAMBA_NORM(mw->conv_w[l], "ssm_conv1d.weight",      (size_t)di * dc);
        MAMBA_NORM(mw->conv_b[l], "ssm_conv1d.bias",        di);
        MAMBA_NORM(mw->dt_b[l],   "ssm_dt.bias",            di);
        MAMBA_NORM(mw->A[l],      "ssm_a",                  (size_t)di * ds);
        MAMBA_NORM(mw->D[l],      "ssm_d",                  di);
        MAMBA_PROJ(mw->in_proj[l],  mw->in_type[l],  "ssm_in.weight",  2 * di,      dim);
        MAMBA_PROJ(mw->x_proj[l],   mw->x_type[l],   "ssm_x.weight",   dr + 2 * ds, di);
        MAMBA_PROJ(mw->dt_proj[l],  mw->dt_type[l],  "ssm_dt.weight",  di,          dr);
        MAMBA_PROJ(mw->out_proj[l], mw->out_type[l], "ssm_out.weight", dim,         di);
    }
#undef MAMBA_NORM
#undef MAMBA_PROJ
    weights_build_classifier_quant(w, cfg);
    return TN_OK;
}


/* ── weights_from_gguf_nemotron_h() — Nemotron-H hybrid (2026-11-17) ──────
 * Layer kinds as llama.cpp's nemotron-h.cpp: head_count_kv[l] > 0 is an
 * attention layer, feed_forward_length[l] > 0 a latent-MoE layer, and the
 * rest Mamba-2. Every tensor stays in the mmap: NVFP4 (Mamba projections,
 * with their F32 ".scale"), IQ2_XXS (experts), Q8_0 (attention, latent
 * projections, embedding, output), F32 (norms, router, conv, A, D). */

/* A projection the hybrid stack runs: rows x cols of Q8_0, F16, F32 or
 * NVFP4 (then *scale from "<name>.scale", 1 when absent). */
static TernaryError nemo_proj(const GGUFHeader *hdr, const char *name, int rows, int cols,
                              const uint8_t **out, int *type, float *scale) {
    const GGUFTensor *t = gguf_find_tensor(hdr, name);
    if (!t) {
        fprintf(stderr, "[gguf_loader] missing tensor '%s'\n", name);
        return TN_ERR_INVALID_WEIGHTS;
    }
    if (!tensor_shape_ok(t, (uint64_t)cols, (uint64_t)rows)) return TN_ERR_INVALID_WEIGHTS;
    if (scale) *scale = 1.0f;
    switch (t->type) {
    case GGUF_TYPE_Q8_0: if (cols % 32) goto bad; *type = WEIGHT_TYPE_Q8_0; break;
    case GGUF_TYPE_F16:  *type = WEIGHT_TYPE_F16; break;
    case GGUF_TYPE_F32:  *type = WEIGHT_TYPE_F32; break;
    case GGUF_TYPE_BF16: if ((uintptr_t)t->data % 2) goto bad; *type = WEIGHT_TYPE_BF16; break;
    case GGUF_TYPE_NVFP4: {
        if (!scale || cols % 64) goto bad;
        char sn[160];
        snprintf(sn, sizeof(sn), "%.*s.scale", (int)(strlen(name) - strlen(".weight")), name);
        const GGUFTensor *st = gguf_find_tensor(hdr, sn);
        if (st) {
            if (st->type != GGUF_TYPE_F32 || !tensor_elems_ok(st, 1)) return TN_ERR_INVALID_WEIGHTS;
            memcpy(scale, st->data, sizeof(float));
        }
        *type = MAMBA2_W_NVFP4;
        break;
    }
    default:
        goto bad;
    }
    *out = (const uint8_t *)t->data;
    return TN_OK;
bad:
    fprintf(stderr, "[gguf_loader] nemotron_h_moe: tensor '%s' has type %s, which this "
                    "layer does not run\n", name, gguf_type_name(t->type));
    return TN_ERR_UNSUPPORTED;
}

/* A stacked expert tensor [cols, rows, n_expert] of IQ2_XXS, Q4_K, Q6_K or
 * Q8_0 in the mmap. */
static TernaryError nemo_experts(const GGUFHeader *hdr, const char *name, int cols, int rows,
                                 int n_expert, const uint8_t **out, int *type) {
    const GGUFTensor *t = gguf_find_tensor(hdr, name);
    if (!t) {
        fprintf(stderr, "[gguf_loader] missing tensor '%s'\n", name);
        return TN_ERR_INVALID_WEIGHTS;
    }
    if (!tensor_has_data(t)) return TN_ERR_INVALID_WEIGHTS;
    int ok = n_expert > 0 ? t->n_dims == 3 && t->dims[0] == (uint64_t)cols &&
                            t->dims[1] == (uint64_t)rows && t->dims[2] == (uint64_t)n_expert
                          : t->n_dims == 2 && t->dims[0] == (uint64_t)cols && t->dims[1] == (uint64_t)rows;
    if (!ok) {
        fprintf(stderr, "[gguf_loader] tensor '%s' does not have shape [%d, %d%s]\n", name, cols,
                rows, n_expert > 0 ? ", n_expert" : "");
        return TN_ERR_INVALID_WEIGHTS;
    }
    if (t->type != GGUF_TYPE_IQ2_XXS && t->type != GGUF_TYPE_Q4_K &&
        t->type != GGUF_TYPE_Q6_K && t->type != GGUF_TYPE_Q8_0) {
        fprintf(stderr, "[gguf_loader] nemotron_h_moe: experts '%s' of type %s are not supported\n",
                name, gguf_type_name(t->type));
        return TN_ERR_UNSUPPORTED;
    }
    *out = (const uint8_t *)t->data;
    *type = (int)t->type;
    return TN_OK;
}

/* One layer's tensors, by kind. */
/* One adapter "blk.<l>.<base>_a/_b.weight": down [rank][in], up
 * [out][rank]. */
static TernaryError zamba_lora(const GGUFHeader *hdr, GGUFWeightStore *store, int l,
                               const char *base, int in, int out, int rank, NemoLora *A) {
    char nm[128];
    tn_i8 *pd, *pu;
    snprintf(nm, sizeof(nm), "blk.%d.%s_a.weight", l, base);
    TernaryError e = load_proj_typed(hdr, store, nm, rank, in, &pd, &A->down_type);
    if (e != TN_OK) return e;
    snprintf(nm, sizeof(nm), "blk.%d.%s_b.weight", l, base);
    e = load_proj_typed(hdr, store, nm, out, rank, &pu, &A->up_type);
    A->down = (const uint8_t *)pd, A->up = (const uint8_t *)pu;
    return e;
}

/* Zamba2's hybrid layer l: the shared block's tensors (shared.*, the same
 * for every hybrid layer) and the layer's own adapters and linear
 * (hf_config.c's zamba2 names). */
static TernaryError zamba_layer(const GGUFHeader *hdr, NemotronHWeights *nw, int l, int dim,
                                GGUFWeightStore *store) {
    NemoLayer *L = &nw->layers[l];
    NemoAttnLayer *A = &L->attn;
    NemoZamba *Z = &L->zamba;
    const int in = 2 * dim, qd = nw->n_heads * nw->head_dim, kvd = nw->n_kv_heads * nw->head_dim;
    const int hid = nw->zamba_hidden, rk = nw->lora_rank;
    tn_i8 *pq, *pk, *pv, *po, *pgu, *pd, *pl;
#define TRY(x) do { TernaryError te_ = (x); if (te_ != TN_OK) return te_; } while (0)
    TRY(load_proj_typed(hdr, store, "shared.attn_q.weight", qd, in, &pq, &A->wq_type));
    TRY(load_proj_typed(hdr, store, "shared.attn_k.weight", kvd, in, &pk, &A->wk_type));
    TRY(load_proj_typed(hdr, store, "shared.attn_v.weight", kvd, in, &pv, &A->wv_type));
    TRY(load_proj_typed(hdr, store, "shared.attn_output.weight", dim, qd, &po, &A->wo_type));
    TRY(load_proj_typed(hdr, store, "shared.ffn_gate_up.weight", 2 * hid, dim, &pgu,
                        &Z->gate_up_type));
    TRY(load_proj_typed(hdr, store, "shared.ffn_down.weight", dim, hid, &pd, &Z->down_type));
    char nm[128];
    snprintf(nm, sizeof(nm), "blk.%d.zamba_linear.weight", l);
    TRY(load_proj_typed(hdr, store, nm, dim, dim, &pl, &Z->linear_type));
    A->wq = (const uint8_t *)pq, A->wk = (const uint8_t *)pk;
    A->wv = (const uint8_t *)pv, A->wo = (const uint8_t *)po;
    Z->gate_up = (const uint8_t *)pgu, Z->down = (const uint8_t *)pd;
    Z->linear = (const uint8_t *)pl;
    Z->in_norm = norm_to_f32(hdr, "shared.attn_norm.weight", (size_t)in, store);
    Z->ffn_norm = norm_to_f32(hdr, "shared.ffn_norm.weight", (size_t)dim, store);
    if (!Z->in_norm || !Z->ffn_norm) return TN_ERR_INVALID_WEIGHTS;
    TRY(zamba_lora(hdr, store, l, "zamba_q_lora", in, qd, rk, &Z->q));
    TRY(zamba_lora(hdr, store, l, "zamba_k_lora", in, kvd, rk, &Z->k));
    TRY(zamba_lora(hdr, store, l, "zamba_v_lora", in, kvd, rk, &Z->v));
    TRY(zamba_lora(hdr, store, l, "zamba_gate_up_lora", dim, 2 * hid, rk, &Z->gate_up_lora));
#undef TRY
    return TN_OK;
}

static TernaryError ink_experts(const GGUFHeader *hdr, const char *name, int cols, int rows,
                                int n_expert, const uint8_t **out, int *type);

static TernaryError nemo_layer(const GGUFHeader *hdr, const Config *cfg, NemotronHWeights *nw,
                               int l, int ff, int n_used, int sh_ff, int latent,
                               const MoEConfig *mc, GGUFWeightStore *store) {
    NemoLayer *L = &nw->layers[l];
    char nm[128];
    const int dim = cfg->dim;
#define NM(suffix) (snprintf(nm, sizeof(nm), "blk.%d." suffix, l), nm)
#define TRY(x) do { TernaryError te_ = (x); if (te_ != TN_OK) return te_; } while (0)
    L->norm = norm_to_f32(hdr, NM("attn_norm.weight"), (size_t)dim, store);
    if (!L->norm) return TN_ERR_INVALID_WEIGHTS;
    if (L->kind == NEMO_ATTN || L->kind == NEMO_PARALLEL) {
        const int qd = nw->n_heads * nw->head_dim, kvd = nw->n_kv_heads * nw->head_dim;
        NemoAttnLayer *A = &L->attn;
        if (strcmp(hdr->arch, "nemotron_h_moe") == 0) {
            TRY(nemo_proj(hdr, NM("attn_q.weight"), qd, dim, &A->wq, &A->wq_type, NULL));
            TRY(nemo_proj(hdr, NM("attn_k.weight"), kvd, dim, &A->wk, &A->wk_type, NULL));
            TRY(nemo_proj(hdr, NM("attn_v.weight"), kvd, dim, &A->wv, &A->wv_type, NULL));
            TRY(nemo_proj(hdr, NM("attn_output.weight"), dim, qd, &A->wo, &A->wo_type, NULL));
        } else {   /* the other hybrids: any type the dense kernels run */
            tn_i8 *pq, *pk, *pv, *po;
            TRY(load_proj_typed(hdr, store, NM("attn_q.weight"), qd, dim, &pq, &A->wq_type));
            TRY(load_proj_typed(hdr, store, NM("attn_k.weight"), kvd, dim, &pk, &A->wk_type));
            TRY(load_proj_typed(hdr, store, NM("attn_v.weight"), kvd, dim, &pv, &A->wv_type));
            TRY(load_proj_typed(hdr, store, NM("attn_output.weight"), dim, qd, &po, &A->wo_type));
            A->wq = (const uint8_t *)pq, A->wk = (const uint8_t *)pk;
            A->wv = (const uint8_t *)pv, A->wo = (const uint8_t *)po;
        }
        /* LFM2: per-head Q and K RMSNorms, both or neither. */
        if (gguf_find_tensor(hdr, NM("attn_q_norm.weight"))) {
            A->q_norm = norm_to_f32(hdr, NM("attn_q_norm.weight"), (size_t)nw->head_dim, store);
            A->k_norm = norm_to_f32(hdr, NM("attn_k_norm.weight"), (size_t)nw->head_dim, store);
            if (!A->q_norm || !A->k_norm) return TN_ERR_INVALID_WEIGHTS;
        }
        if (gguf_find_tensor(hdr, NM("attn_q.bias")) || gguf_find_tensor(hdr, NM("attn_output.bias"))) {
            fprintf(stderr, "[gguf_loader] nemotron_h_moe: attention biases are not supported\n");
            return TN_ERR_UNSUPPORTED;
        }
    }
    if (L->kind == NEMO_ZAMBA) TRY(zamba_layer(hdr, nw, l, dim, store));
    if (L->kind == NEMO_MAMBA || L->kind == NEMO_PARALLEL || L->kind == NEMO_ZAMBA) {
        const Mamba2Shape *sh = &nw->ssm;
        const int di = sh->d_inner, conv_dim = di + 2 * sh->n_group * sh->d_state;
        const int d_in = 2 * di + 2 * sh->n_group * sh->d_state + sh->n_head;
        Mamba2Layer *M = &L->mamba;
        TRY(nemo_proj(hdr, NM("ssm_in.weight"), d_in, dim, &M->in_proj, &M->in_type, &M->in_scale));
        TRY(nemo_proj(hdr, NM("ssm_out.weight"), dim, di, &M->out_proj, &M->out_type, &M->out_scale));
        M->conv_w = norm_to_f32(hdr, NM("ssm_conv1d.weight"), (size_t)conv_dim * sh->d_conv, store);
        M->dt_b = norm_to_f32(hdr, NM("ssm_dt.bias"), (size_t)sh->n_head, store);
        M->A = norm_to_f32(hdr, NM("ssm_a"), (size_t)sh->n_head, store);
        M->D = norm_to_f32(hdr, NM("ssm_d"), (size_t)sh->n_head, store);
        if (!M->conv_w || !M->dt_b || !M->A || !M->D) return TN_ERR_INVALID_WEIGHTS;
        M->conv_b = gguf_find_tensor(hdr, NM("ssm_conv1d.bias"))
                  ? norm_to_f32(hdr, nm, (size_t)conv_dim, store) : NULL;
        M->ssm_norm = gguf_find_tensor(hdr, NM("ssm_norm.weight"))
                    ? norm_to_f32(hdr, nm, (size_t)di, store) : NULL;
        if ((gguf_find_tensor(hdr, NM("ssm_conv1d.bias")) && !M->conv_b) ||
            (gguf_find_tensor(hdr, NM("ssm_norm.weight")) && !M->ssm_norm))
            return TN_ERR_INVALID_WEIGHTS;
    }
    if (L->kind == NEMO_MAMBA1) {
        /* Jamba's Mamba-1 mixer (llama.cpp jamba.cpp load_arch_tensors). */
        const Mamba1Shape *sh = &nw->ssm1;
        const int di = sh->d_inner, ds = sh->d_state, dr = sh->dt_rank;
        Mamba1Layer *M = &L->mamba1;
        tn_i8 *pin, *px, *pdt, *pout;
        TRY(load_proj_typed(hdr, store, NM("ssm_in.weight"), 2 * di, dim, &pin, &M->in_type));
        TRY(load_proj_typed(hdr, store, NM("ssm_x.weight"), dr + 2 * ds, di, &px, &M->x_type));
        TRY(load_proj_typed(hdr, store, NM("ssm_dt.weight"), di, dr, &pdt, &M->dt_type));
        TRY(load_proj_typed(hdr, store, NM("ssm_out.weight"), dim, di, &pout, &M->out_type));
        M->in_proj = pin, M->x_proj = px, M->dt_proj = pdt, M->out_proj = pout;
        M->conv_w = norm_to_f32(hdr, NM("ssm_conv1d.weight"), (size_t)di * sh->d_conv, store);
        M->dt_b = norm_to_f32(hdr, NM("ssm_dt.bias"), (size_t)di, store);
        M->A = norm_to_f32(hdr, NM("ssm_a"), (size_t)di * ds, store);
        M->D = norm_to_f32(hdr, NM("ssm_d"), (size_t)di, store);
        if (!M->conv_w || !M->dt_b || !M->A || !M->D) return TN_ERR_INVALID_WEIGHTS;
        M->conv_b = gguf_find_tensor(hdr, NM("ssm_conv1d.bias"))
                  ? norm_to_f32(hdr, nm, (size_t)di, store) : NULL;
        /* The dt, B and C RMSNorms come together or not at all. */
        const int normed = gguf_find_tensor(hdr, NM("ssm_dt_norm.weight")) != NULL;
        if (normed) {
            M->dt_norm = norm_to_f32(hdr, NM("ssm_dt_norm.weight"), (size_t)dr, store);
            M->b_norm = norm_to_f32(hdr, NM("ssm_b_norm.weight"), (size_t)ds, store);
            M->c_norm = norm_to_f32(hdr, NM("ssm_c_norm.weight"), (size_t)ds, store);
            if (!M->dt_norm || !M->b_norm || !M->c_norm) return TN_ERR_INVALID_WEIGHTS;
        }
        if (gguf_find_tensor(hdr, NM("ssm_conv1d.bias")) && !M->conv_b)
            return TN_ERR_INVALID_WEIGHTS;
    }
    if (L->kind == NEMO_SHORTCONV) {
        /* LFM2 (llama.cpp lfm2.cpp load_arch_tensors): conv [l_cache, dim]. */
        NemoShortConv *C = &L->conv;
        tn_i8 *pin, *pout;
        TRY(load_proj_typed(hdr, store, NM("shortconv.in_proj.weight"), 3 * dim, dim, &pin,
                            &C->in_type));
        TRY(load_proj_typed(hdr, store, NM("shortconv.out_proj.weight"), dim, dim, &pout,
                            &C->out_type));
        C->in_proj = (const uint8_t *)pin, C->out_proj = (const uint8_t *)pout;
        C->conv = norm_to_f32(hdr, NM("shortconv.conv.weight"),
                              (size_t)dim * (size_t)nw->conv_len, store);
        if (!C->conv) return TN_ERR_INVALID_WEIGHTS;
    }
    if (L->kind == NEMO_MOE) {
        LatentMoELayer *E = &L->moe;
        const GGUFTensor *router = gguf_find_tensor(hdr, NM("ffn_gate_inp.weight"));
        if (!router || router->n_dims != 2 || router->dims[0] != (uint64_t)dim ||
            router->type != GGUF_TYPE_F32 || !tensor_has_data(router)) {
            fprintf(stderr, "[gguf_loader] nemotron_h_moe: %s must be an F32 [%d, n_expert] router\n",
                    nm, dim);
            return TN_ERR_INVALID_WEIGHTS;
        }
        E->n_expert = (int)router->dims[1];
        E->router = (const float *)router->data;
        E->top_k = n_used;
        E->hdim = ff;
        if (E->n_expert > MOE_MAX_EXPERTS || n_used <= 0 || n_used > E->n_expert) {
            fprintf(stderr, "[gguf_loader] nemotron_h_moe: layer %d has %d experts, top %d "
                            "(at most %d experts)\n", l, E->n_expert, n_used, MOE_MAX_EXPERTS);
            return TN_ERR_UNSUPPORTED;
        }
        E->sel_bias = gguf_find_tensor(hdr, NM("exp_probs_b.bias"))
                    ? norm_to_f32(hdr, nm, (size_t)E->n_expert, store) : NULL;
        if (gguf_find_tensor(hdr, NM("exp_probs_b.bias")) && !E->sel_bias) return TN_ERR_INVALID_WEIGHTS;
        if (ff <= 0 || ff > MAMBA2_MAX_WIDTH || latent > MAMBA2_MAX_WIDTH || sh_ff < 0 ||
            sh_ff > MAMBA2_MAX_WIDTH) {
            fprintf(stderr, "[gguf_loader] nemotron_h_moe: layer %d's expert widths are out of range "
                            "(hidden %d, latent %d, shared %d)\n", l, ff, latent, sh_ff);
            return TN_ERR_INVALID_CONFIG;
        }
        if (!gguf_find_tensor(hdr, NM("ffn_latent_down.weight")) || latent <= 0) {
            fprintf(stderr, "[gguf_loader] nemotron_h_moe: layer %d has no latent projections "
                            "(non-latent Nemotron-H MoE is not supported)\n", l);
            return TN_ERR_UNSUPPORTED;
        }
        E->latent = latent;
        TRY(nemo_proj(hdr, NM("ffn_latent_down.weight"), latent, dim, &E->latent_down,
                      &E->latent_down_type, NULL));
        TRY(nemo_proj(hdr, NM("ffn_latent_up.weight"), dim, latent, &E->latent_up,
                      &E->latent_up_type, NULL));
        TRY(nemo_experts(hdr, NM("ffn_up_exps.weight"), latent, ff, E->n_expert, &E->up_exps, &E->up_type));
        TRY(nemo_experts(hdr, NM("ffn_down_exps.weight"), ff, latent, E->n_expert, &E->down_exps,
                         &E->down_type));
        if (sh_ff > 0) {
            TRY(nemo_experts(hdr, NM("ffn_up_shexp.weight"), dim, sh_ff, 0, &E->up_sh, &E->sh_type));
            TRY(nemo_experts(hdr, NM("ffn_down_shexp.weight"), sh_ff, dim, 0, &E->down_sh,
                             &E->sh_down_type));
            E->sh_hdim = sh_ff;
        }
        E->ropts.gating_func = mc->expert_gating_func;
        E->ropts.norm_weights = mc->expert_weights_norm;
        E->ropts.weights_scale = mc->expert_weights_scale;
        if (!latent_moe_layer_ok(E, dim)) {
            fprintf(stderr, "[gguf_loader] nemotron_h_moe: layer %d's MoE shapes or types are not "
                            "supported (experts %s/%s, hidden %d, latent %d)\n", l,
                    gguf_type_name((GGUFType)E->up_type), gguf_type_name((GGUFType)E->down_type), ff,
                    latent);
            return TN_ERR_UNSUPPORTED;
        }
    }
    /* Granite-4.0-H: every layer's dense SwiGLU FFN after the mixer. */
    /* LFM2-MoE: routed experts past the leading dense layers. */
    if (strcmp(hdr->arch, "lfm2moe") == 0 && l >= nw->n_dense_lead) {
        NemoFfn *F = &L->ffn;
        char k[128];
        F->norm = norm_to_f32(hdr, NM("ffn_norm.weight"), (size_t)dim, store);
        F->n_expert = mc->num_experts;
        F->top_k = mc->num_experts_per_tok;
        F->hidden = mc->expert_hidden_dim;
        snprintf(k, sizeof(k), "%s.expert_weights_scale", hdr->arch);
        F->w_scale = gguf_meta_f32(hdr, k, 0.0f);
        F->router = f32_exact(hdr, NM("ffn_gate_inp.weight"), (size_t)F->n_expert * (size_t)dim);
        F->sel_bias = f32_exact(hdr, NM("exp_probs_b.bias"), (size_t)F->n_expert);
        if (!F->norm || !F->router || !F->sel_bias) return TN_ERR_INVALID_WEIGHTS;
        TRY(ink_experts(hdr, NM("ffn_gate_exps.weight"), dim, F->hidden, F->n_expert, &F->gate,
                        &F->gate_type));
        TRY(ink_experts(hdr, NM("ffn_up_exps.weight"), dim, F->hidden, F->n_expert, &F->up,
                        &F->up_type));
        TRY(ink_experts(hdr, NM("ffn_down_exps.weight"), F->hidden, dim, F->n_expert, &F->down,
                        &F->down_type));
    } else if (strcmp(hdr->arch, "granitehybrid") == 0 || strcmp(hdr->arch, "falcon-h1") == 0 ||
        strcmp(hdr->arch, "jamba") == 0 || arch_is_lfm2(hdr->arch)) {
        NemoFfn *F = &L->ffn;
        const int hid = nw->ffn_hidden;
        /* Falcon-H1 GGUFs name it blk.N.ffn_norm, without .weight. */
        F->norm = norm_to_f32(hdr, gguf_find_tensor(hdr, NM("ffn_norm.weight"))
                                   ? nm : NM("ffn_norm"), (size_t)dim, store);
        if (!F->norm) return TN_ERR_INVALID_WEIGHTS;
        /* Any type the dense kernels run (K-quants too: Jamba Reasoning
         * 3B's Q4_K_M), others widened to F32 (tensor_typed). */
        tn_i8 *pg, *pu, *pd;
        TRY(load_proj_typed(hdr, store, NM("ffn_gate.weight"), hid, dim, &pg, &F->gate_type));
        TRY(load_proj_typed(hdr, store, NM("ffn_up.weight"), hid, dim, &pu, &F->up_type));
        TRY(load_proj_typed(hdr, store, NM("ffn_down.weight"), dim, hid, &pd, &F->down_type));
        F->gate = (const uint8_t *)pg, F->up = (const uint8_t *)pu, F->down = (const uint8_t *)pd;
        F->hidden = hid;
    }
#undef NM
#undef TRY
    return TN_OK;
}

/* ── Inkling 2 (inkling2_loop, transformer/inkling2.h), 2026-12-15 ─────
 * Keys and tensors as llama.cpp's inkling2.cpp and inkling2-loop.cpp
 * load_arch_hparams / load_arch_tensors (1579b02). */

/* A routed-expert tensor [cols, rows, n_expert] whose type the expert
 * executor runs. */
static TernaryError ink_experts(const GGUFHeader *hdr, const char *name, int cols, int rows,
                                int n_expert, const uint8_t **out, int *type) {
    const GGUFTensor *t = gguf_find_tensor(hdr, name);
    if (!t || !tensor_has_data(t)) {
        fprintf(stderr, "[gguf_loader] missing tensor '%s'\n", name);
        return TN_ERR_INVALID_WEIGHTS;
    }
    if (t->n_dims != 3 || t->dims[0] != (uint64_t)cols || t->dims[1] != (uint64_t)rows ||
        t->dims[2] != (uint64_t)n_expert) {
        fprintf(stderr, "[gguf_loader] tensor '%s' does not have shape [%d, %d, %d]\n", name, cols,
                rows, n_expert);
        return TN_ERR_INVALID_WEIGHTS;
    }
    if (!moe_experts_type_ok((int)t->type, cols)) {
        fprintf(stderr, "[gguf_loader] %s: experts '%s' of type %s are not supported\n",
                hdr->arch, name, gguf_type_name(t->type));
        return TN_ERR_UNSUPPORTED;
    }
    *out = (const uint8_t *)t->data;
    *type = (int)t->type;
    return TN_OK;
}

/* A projection rows x cols through tensor_typed, into *w and *type. */
static TernaryError ink_proj(const GGUFHeader *hdr, GGUFWeightStore *store, const char *name,
                             int rows, int cols, const uint8_t **w, int *type) {
    tn_i8 *p = NULL;
    TernaryError e = load_proj_typed(hdr, store, name, rows, cols, &p, type);
    *w = (const uint8_t *)p;
    return e;
}

/* Layer l's tensors (l < n_phys). */
static TernaryError ink_layer(const GGUFHeader *hdr, InklingWeights *ink, int l,
                              GGUFWeightStore *store) {
    InkLayer *L = &ink->layers[l];
    const int dim = ink->dim, hd = ink->head_dim, K = ink->l_cache;
    const int qd = L->n_heads * hd, kvd = L->n_kv_heads * hd;
    char nm[128];
#define NM(suffix) (snprintf(nm, sizeof(nm), "blk.%d." suffix, l), nm)
#define TRY(x) do { TernaryError te_ = (x); if (te_ != TN_OK) return te_; } while (0)
#define F32(dst, suffix, n) do { if (!((dst) = f32_exact(hdr, NM(suffix), (size_t)(n)))) \
                                     return TN_ERR_INVALID_WEIGHTS; } while (0)
#define NRM(dst, suffix) do { if (!((dst) = norm_to_f32(hdr, NM(suffix), (size_t)dim, store))) \
                                  return TN_ERR_INVALID_WEIGHTS; } while (0)
    TRY(ink_proj(hdr, store, NM("attn_q.weight"), qd, dim, &L->wq, &L->wq_type));
    TRY(ink_proj(hdr, store, NM("attn_k.weight"), kvd, dim, &L->wk, &L->wk_type));
    TRY(ink_proj(hdr, store, NM("attn_v.weight"), kvd, dim, &L->wv, &L->wv_type));
    TRY(ink_proj(hdr, store, NM("attn_output.weight"), dim, qd, &L->wo, &L->wo_type));
    TRY(ink_proj(hdr, store, NM("attn_gate.weight"), qd, dim, &L->wgate, &L->wgate_type));
    TRY(ink_proj(hdr, store, NM("attn_rel.weight"), L->n_heads * ink->n_rel, dim, &L->wrel,
                 &L->wrel_type));
    TRY(ink_proj(hdr, store, NM("attn_sink_proj.weight"), L->n_heads, dim, &L->wsink,
                 &L->wsink_type));
    F32(L->q_clip, "attn_q_clip.weight", qd);
    F32(L->rel_bias, "attn_rel_bias.weight", (size_t)L->extent * ink->n_rel);
    F32(L->rel_clip, "attn_rel_clip.weight", L->n_heads * ink->n_rel);
    F32(L->k_conv, "attn_k_conv.weight", kvd * K);
    F32(L->v_conv, "attn_v_conv.weight", kvd * K);
    F32(L->attn_conv, "attn_post_conv.weight", dim * K);
    F32(L->ffn_conv, "ffn_post_conv.weight", dim * K);
    if (L->swa) {
        NRM(L->attn_norm, "attn_norm.weight");
    } else {
        NRM(L->q_norm, "attn_q_inp_norm.weight");
        NRM(L->k_norm, "attn_k_inp_norm.weight");
        NRM(L->v_norm, "attn_v_inp_norm.weight");
        TRY(ink_proj(hdr, store, NM("attn_k_conv_proj.weight"), L->n_kv_heads * K, dim, &L->wkc,
                     &L->wkc_type));
        TRY(ink_proj(hdr, store, NM("attn_v_conv_proj.weight"), L->n_kv_heads * K, dim, &L->wvc,
                     &L->wvc_type));
    }
    if (l > 0) F32(L->attn_res_q, "attn_res_query.weight", (L->swa ? 1 : 3) * dim);
    F32(L->ffn_res_q, "ffn_res_query.weight", dim);
    NRM(L->ffn_norm, "ffn_norm.weight");
    F32(L->router, "ffn_gate_inp.weight", (size_t)ink->n_expert * dim);
    if (gguf_find_tensor(hdr, NM("exp_probs_b.bias")))
        F32(L->sel_bias, "exp_probs_b.bias", ink->n_expert);
    TRY(ink_experts(hdr, NM("ffn_gate_up_exps.weight"), dim, 2 * L->ff, ink->n_expert, &L->gate_up,
                    &L->gate_up_type));
    TRY(ink_experts(hdr, NM("ffn_down_exps.weight"), L->ff, dim, ink->n_expert, &L->down,
                    &L->down_type));
    if (gguf_find_tensor(hdr, NM("ffn_gate_up_exps.scale")) ||
        gguf_find_tensor(hdr, NM("ffn_down_exps.scale"))) {
        fprintf(stderr, "[gguf_loader] inkling2_loop: per-expert scales (NVFP4 experts) are not "
                        "supported\n");
        return TN_ERR_UNSUPPORTED;
    }
    /* The loop's controllers on the core layers. */
    if (ink->n_passes > 1 && l >= ink->loop_start && l < ink->loop_end) {
        static const char *const kind[INK_CTRL_N] = { "q", "k", "v", "ffn" };
        const int rk = ink->gate_rank;
        for (int c = 0; c < INK_CTRL_N; c++) {
            char sfx[64];
            snprintf(sfx, sizeof(sfx), "loop_%s_ctrl_down.weight", kind[c]);
            snprintf(nm, sizeof(nm), "blk.%d.%s", l, sfx);
            if (!(L->ctrl[c].down = f32_exact(hdr, nm, (size_t)rk * 2 * dim)))
                return TN_ERR_INVALID_WEIGHTS;
            snprintf(nm, sizeof(nm), "blk.%d.loop_%s_ctrl_gain.weight", l, kind[c]);
            if (!(L->ctrl[c].gain = f32_exact(hdr, nm, (size_t)dim * rk)))
                return TN_ERR_INVALID_WEIGHTS;
            snprintf(nm, sizeof(nm), "blk.%d.loop_%s_ctrl_forget.weight", l, kind[c]);
            if (!(L->ctrl[c].forget = f32_exact(hdr, nm, (size_t)dim * rk)))
                return TN_ERR_INVALID_WEIGHTS;
        }
        F32(L->msg_query, "loop_msg_query.weight", INK_CTRL_N * dim);
    }
#undef NRM
#undef F32
#undef TRY
#undef NM
    return TN_OK;
}

/* The scalar keys; 0 or a message. */
static const char *ink_hparams(const GGUFHeader *hdr, InklingWeights *ink, const Config *cfg) {
    char k[128];
#define MK(suffix) (snprintf(k, sizeof(k), "%s." suffix, hdr->arch), k)
    ink->n_phys = cfg->n_layers;
    ink->dim = cfg->dim;
    ink->head_dim = (int)gguf_meta_u32(hdr, MK("attention.key_length"), 0);
    ink->n_expert = (int)gguf_meta_u32(hdr, MK("expert_count"), 0);
    ink->top_k = (int)gguf_meta_u32(hdr, MK("expert_used_count"), 0);
    ink->n_rel = (int)gguf_meta_u32(hdr, MK("attention.relative_length"), 0);
    const int extent = (int)gguf_meta_u32(hdr, MK("attention.relative_extent"), 0);
    ink->n_swa = (int)gguf_meta_u32(hdr, MK("attention.sliding_window"), 0);
    ink->block = (int)gguf_meta_u32(hdr, MK("attn_res.block_size"), 0);
    ink->l_cache = (int)gguf_meta_u32(hdr, MK("shortconv.l_cache"), 0);
    ink->eps = cfg->rms_norm_eps;
    ink->qk_clip = gguf_meta_f32(hdr, MK("attention.qk_clip"), 0.0f);
    ink->rel_clip = gguf_meta_f32(hdr, MK("attention.relative_clip"), 0.0f);
    ink->tau_floor = (float)gguf_meta_u32(hdr, MK("attention.log_scale_floor"), 0);
    ink->tau_alpha = gguf_meta_f32(hdr, MK("attention.log_scale_alpha"), -1.0f);
    ink->situ_beta = gguf_meta_f32(hdr, MK("activation.situ_beta"), 0.0f);
    ink->situ_lbeta = gguf_meta_f32(hdr, MK("activation.situ_linear_beta"), -1.0f);
    ink->w_scale = gguf_meta_f32(hdr, MK("expert_weights_scale"), 1.0f);
    ink->loop_start = (int)gguf_meta_u32(hdr, MK("loop.start"), 0);
    ink->loop_end = (int)gguf_meta_u32(hdr, MK("loop.end"), 0);
    ink->n_passes = (int)gguf_meta_u32(hdr, MK("loop.count"), 0);
    ink->gate_rank = (int)gguf_meta_u32(hdr, MK("loop.gate_rank"), 0);
    const GGUFMeta *vm = gguf_meta_find(hdr, MK("loop.varying"));
    if (vm && vm->val_type == GGUF_VAL_BOOL && vm->val.boolean)
        return "a loop trained for a varying pass count (loop.varying) is not implemented";
    const int value_len = (int)gguf_meta_u32(hdr, MK("attention.value_length"),
                                             (uint32_t)ink->head_dim);
#undef MK
    if (ink->head_dim <= 0 || ink->head_dim > 1024 || value_len != ink->head_dim)
        return "attention.key_length must equal value_length (1..1024)";
    if (ink->n_expert <= 0 || ink->n_expert > MOE_MAX_EXPERTS || ink->top_k <= 0 ||
        ink->top_k > ink->n_expert)
        return "expert_count / expert_used_count out of range";
    if (ink->n_rel <= 0 || ink->n_rel > 256 || extent <= 0 || ink->n_swa <= 0 || ink->block <= 0 ||
        ink->l_cache < 2 || ink->l_cache > INK_MAX_CONV)
        return "relative_length, relative_extent, sliding_window, attn_res.block_size or "
               "shortconv.l_cache out of range";
    if (!(ink->qk_clip > 0.0f) || !(ink->rel_clip > 0.0f) || !(ink->situ_beta > 0.0f) ||
        !(ink->situ_lbeta >= 0.0f) || !(ink->tau_floor > 0.0f) || !(ink->tau_alpha >= 0.0f) ||
        !isfinite(ink->qk_clip) || !isfinite(ink->rel_clip) || !isfinite(ink->w_scale))
        return "clip, SITU or log-scale parameters out of range";
    if (ink->n_passes < 2 || ink->gate_rank <= 0 || ink->loop_start <= 0 ||
        ink->loop_start >= ink->loop_end || ink->loop_end > ink->n_phys ||
        ink->loop_start % ink->block || ink->loop_end % ink->block)
        return "the loop core (loop.start, loop.end, loop.count, loop.gate_rank) is invalid";
    ink->n_slots = ink->n_phys + (ink->n_passes - 1) * (ink->loop_end - ink->loop_start);
    if (ink->n_slots > INK_MAX_SLOTS || ink->n_phys / ink->block + 2 > INK_MAX_SLOTS)
        return "too many layer visits";
    ink->layers = (InkLayer *)calloc((size_t)ink->n_phys, sizeof(InkLayer));
    ink->slot_layer = (int *)calloc((size_t)ink->n_slots, sizeof(int));
    ink->slot_full = (int *)calloc((size_t)ink->n_slots, sizeof(int));
    if (!ink->layers || !ink->slot_layer || !ink->slot_full) return "out of memory";
    /* Per layer: heads, the sliding pattern and the expert width. */
    GGUFValType et;
    char ka[128];
    snprintf(ka, sizeof(ka), "%s.attention.sliding_window_pattern", hdr->arch);
    const uint8_t *pat = (const uint8_t *)gguf_meta_array_data(hdr, ka, &et);
    if (!pat || et != GGUF_VAL_BOOL || gguf_meta_array_count(hdr, ka) != (uint64_t)ink->n_phys)
        return "attention.sliding_window_pattern must be a bool per layer";
    char kh[128], kk[128], kf[128];
    snprintf(kh, sizeof(kh), "%s.attention.head_count", hdr->arch);
    snprintf(kk, sizeof(kk), "%s.attention.head_count_kv", hdr->arch);
    snprintf(kf, sizeof(kf), "%s.expert_feed_forward_length", hdr->arch);
    for (int l = 0; l < ink->n_phys; l++) {
        InkLayer *L = &ink->layers[l];
        L->swa = pat[l] != 0;
        L->extent = L->swa ? ink->n_swa : extent;
        L->n_heads = meta_array_at(hdr, kh, l);
        L->n_kv_heads = meta_array_at(hdr, kk, l);
        L->ff = meta_array_at(hdr, kf, l);
        if (L->n_heads <= 0 || L->n_kv_heads <= 0 || L->n_heads % L->n_kv_heads ||
            L->ff <= 0 || (long long)L->n_heads * ink->head_dim > MAMBA2_MAX_WIDTH)
            return "per-layer head counts or expert widths out of range";
        const int kvd = L->n_kv_heads * ink->head_dim;
        if (kvd > ink->kv_max) ink->kv_max = kvd;
    }
    ink->conv_ch = 2 * ink->kv_max + 2 * ink->dim;
    for (int s = 0, full = 0; s < ink->n_slots; s++) {
        const int span = ink->loop_end - ink->loop_start;
        ink->slot_layer[s] = s < ink->n_phys ? s : ink->loop_start + (s - ink->n_phys) % span;
        ink->slot_full[s] = full;
        full += !ink->layers[ink->slot_layer[s]].swa;
        ink->n_full = full;
    }
    return NULL;
}

static TernaryError weights_from_gguf_inkling2(TransformerWeights *w, const Config *cfg,
                                               const GGUFHeader *hdr, GGUFWeightStore *store) {
    NemotronHWeights *nw = (NemotronHWeights *)calloc(1, sizeof(*nw));
    InklingWeights *ink = (InklingWeights *)calloc(1, sizeof(*ink));
    if (!nw || !ink) { free(nw); free(ink); return TN_ERR_OOM; }
    w->nemo = nw;   /* owned by w from here on (weights_free_pointers) */
    nw->ink = ink;
    nw->n_layers = cfg->n_layers;
    /* Step 1: the keys and the per-layer shapes. */
    const char *why = ink_hparams(hdr, ink, cfg);
    if (why) {
        fprintf(stderr, "[gguf_loader] inkling2_loop: %s\n", why);
        return TN_ERR_INVALID_CONFIG;
    }
    nw->n_heads = cfg->n_heads;
    nw->n_kv_heads = cfg->n_kv_heads;
    nw->head_dim = ink->head_dim;
    /* Step 2: every layer's tensors, then the stack-wide ones. */
    for (int l = 0; l < ink->n_phys; l++) {
        TernaryError e = ink_layer(hdr, ink, l, store);
        if (e != TN_OK) return e;
    }
    ink->res_query = f32_exact(hdr, "output_res_query.weight", (size_t)cfg->dim);
    ink->tok_norm = norm_to_f32(hdr, "token_embd_norm.weight", (size_t)cfg->dim, store);
    w->rms_final_weight = norm_to_f32(hdr, "output_norm.weight", (size_t)cfg->dim, store);
    if (!ink->res_query || !ink->tok_norm || !w->rms_final_weight) return TN_ERR_INVALID_WEIGHTS;
    /* Step 3: the embedding and the head over the unpadded vocabulary (the
     * padded rows of both tables are never read). */
    return load_bf16_embedding_and_output(w, cfg, hdr, store, 1);
}

/*
 * Dense LFM2's layers in the standard per-layer arrays as well: each
 * attention layer's projections and per-head Q/K norms (q35_attn_*_norm),
 * every layer's norms and FFN, pointing at the hybrid stack's own tensors.
 * The CPU runs LFM2 through w->nemo alone; the GPU modules read these, and
 * a short-conv layer's mixer from w->nemo (wq .. wo stay NULL there).
 */
static void lfm2_layer_views(TransformerWeights *w, const NemotronHWeights *nw) {
    for (int l = 0; l < nw->n_layers; l++) {
        const NemoLayer *L = &nw->layers[l];
        w->rms_att_weight[l] = (float *)L->norm;
        w->rms_ffn_weight[l] = (float *)L->ffn.norm;
        w->w1[l] = (tn_i8 *)L->ffn.gate, w->w1_type[l] = L->ffn.gate_type;
        w->w3[l] = (tn_i8 *)L->ffn.up, w->w3_type[l] = L->ffn.up_type;
        w->w2[l] = (tn_i8 *)L->ffn.down, w->w2_type[l] = L->ffn.down_type;
        if (L->kind != NEMO_ATTN) continue;
        const NemoAttnLayer *A = &L->attn;
        w->wq[l] = (tn_i8 *)A->wq, w->wq_type[l] = A->wq_type;
        w->wk[l] = (tn_i8 *)A->wk, w->wk_type[l] = A->wk_type;
        w->wv[l] = (tn_i8 *)A->wv, w->wv_type[l] = A->wv_type;
        w->wo[l] = (tn_i8 *)A->wo, w->wo_type[l] = A->wo_type;
        w->q35_attn_q_norm[l] = (float *)A->q_norm;
        w->q35_attn_k_norm[l] = (float *)A->k_norm;
    }
}

static TernaryError weights_from_gguf_nemotron_h(TransformerWeights *w, const Config *cfg,
                                                 const GGUFHeader *hdr, const MoEConfig *mc,
                                                 GGUFWeightStore *store) {
    char k[128];
#define MK(suffix) (snprintf(k, sizeof(k), "%s." suffix, hdr->arch), k)
    NemotronHWeights *nw = (NemotronHWeights *)calloc(1, sizeof(*nw));
    if (!nw) return TN_ERR_OOM;
    w->nemo = nw;   /* owned by w from here on (weights_free_pointers) */
    nw->n_layers = cfg->n_layers;
    nw->n_heads = cfg->n_heads;
    nw->n_kv_heads = cfg->n_kv_heads;
    nw->head_dim = mc->attn_head_dim > 0 ? mc->attn_head_dim : cfg->dim / cfg->n_heads;
    nw->ssm.d_inner = mc->ssm_inner_size;
    nw->ssm.d_state = mc->ssm_state_size;
    nw->ssm.n_group = mc->ssm_group_count;
    nw->ssm.n_head = mc->ssm_time_step_rank;
    nw->ssm.d_conv = mc->ssm_conv_kernel;
    nw->ssm.norm_eps = cfg->rms_norm_eps;
    nw->layers = (NemoLayer *)calloc((size_t)cfg->n_layers, sizeof(NemoLayer));
    if (!nw->layers) return TN_ERR_OOM;
    const int sh_ff = (int)gguf_meta_u32(hdr, MK("expert_shared_feed_forward_length"), 0);
    const int latent = (int)gguf_meta_u32(hdr, MK("moe_latent_size"), 0);

    /* Step 1: the kind of every layer, from the per-layer arrays; Mamba-2
     * alone has none (every layer a Mamba-2 mixer). */
    const int all_mamba = strcmp(hdr->arch, "mamba2") == 0;
    /* Granite-4.0-H: the mixer by head_count_kv[l]; its feed_forward_length
     * is the dense FFN every layer has after the mixer (granite-hybrid.cpp);
     * gguf_arch_check refused routed experts. */
    const int granite = strcmp(hdr->arch, "granitehybrid") == 0;
    const int falcon_h1 = strcmp(hdr->arch, "falcon-h1") == 0;
    /* Jamba: a Mamba-1 mixer (ssm.* without group_count, dt_rank =
     * time_step_rank) or attention by head_count_kv[l], then the FFN. */
    const int jamba = strcmp(hdr->arch, "jamba") == 0;
    /* LFM2: a short convolution of shortconv.l_cache taps or attention by
     * head_count_kv[l], then the FFN (feed_forward_length, one width). */
    const int lfm2 = arch_is_lfm2(hdr->arch);
    if (strcmp(hdr->arch, "lfm2moe") == 0) {
        nw->n_dense_lead = (int)gguf_meta_u32(hdr, MK("leading_dense_block_count"), 0);
        if (nw->n_dense_lead < 0 || nw->n_dense_lead > cfg->n_layers || mc->num_experts <= 0 ||
            mc->num_experts > MOE_MAX_EXPERTS || mc->num_experts_per_tok <= 0 ||
            mc->num_experts_per_tok > mc->num_experts || mc->expert_hidden_dim <= 0 ||
            mc->expert_gating_func != MOE_GATING_SIGMOID) {
            fprintf(stderr, "[gguf_loader] lfm2moe: leading_dense_block_count, the expert counts "
                            "or widths are out of range, or the gating is not sigmoid\n");
            return TN_ERR_INVALID_CONFIG;
        }
    }
    /* Zamba2: Mamba-2 in every layer, the shared block before it in the
     * layers with head_count_kv[l] > 0 (the hybrid layers, hf_config.c). */
    const int zamba2 = strcmp(hdr->arch, "zamba2") == 0;
    if (zamba2) {
        nw->ssm.dt_min = gguf_meta_f32(hdr, MK("ssm.dt_min"), 0.0f);
        /* Zamba2Attention.scaling: (head_dim / 2)^-0.5, the head being
         * twice as wide as the hidden state it came from. */
        nw->attn_scale = 1.0f / sqrtf((float)nw->head_dim / 2.0f);
        nw->lora_rank = (int)gguf_meta_u32(hdr, MK("adapter_rank"), 0);
        const GGUFTensor *gu = gguf_find_tensor(hdr, "shared.ffn_gate_up.weight");
        nw->zamba_hidden = gu && gu->n_dims == 2 ? (int)(gu->dims[1] / 2) : 0;
        if (nw->lora_rank <= 0 || nw->lora_rank > 4096 || nw->zamba_hidden <= 0 ||
            nw->zamba_hidden > MAMBA2_MAX_WIDTH || !(nw->ssm.dt_min >= 0.0f)) {
            fprintf(stderr, "[gguf_loader] zamba2: adapter_rank, ssm.dt_min or the shared "
                            "block's FFN (shared.ffn_gate_up.weight) is missing or out of "
                            "range\n");
            return TN_ERR_INVALID_CONFIG;
        }
    }
    if (lfm2) {
        nw->conv_len = (int)gguf_meta_u32(hdr, MK("shortconv.l_cache"), 0);
        nw->qk_norm_eps = cfg->rms_norm_eps;
        if (nw->conv_len < 2 || nw->conv_len > MAMBA2_MAX_CONV) {
            fprintf(stderr, "[gguf_loader] lfm2: shortconv.l_cache %d is not between 2 and "
                            "%d\n", nw->conv_len, MAMBA2_MAX_CONV);
            return TN_ERR_INVALID_CONFIG;
        }
    }
    if (jamba) {
        nw->ssm1 = (Mamba1Shape){ mc->ssm_inner_size, mc->ssm_state_size, mc->ssm_conv_kernel,
                                  mc->ssm_time_step_rank, cfg->rms_norm_eps };
    }
    if (granite || falcon_h1 || jamba || lfm2) {
        nw->residual_scale = cfg->residual_scale;
        nw->attn_scale = cfg->attn_scale;
        nw->ffn_hidden = cfg->hidden_dim;
    }
    for (int l = 0; l < cfg->n_layers; l++) {
        const int kv = all_mamba || falcon_h1
                     ? 0 : meta_array_at(hdr, MK("attention.head_count_kv"), l);
        const int ff = all_mamba || granite || falcon_h1 || jamba || lfm2 || zamba2
                     ? 0 : meta_array_at(hdr, MK("feed_forward_length"), l);
        if (kv < 0 || ff < 0) {
            fprintf(stderr, "[gguf_loader] nemotron_h_moe: attention.head_count_kv and "
                            "feed_forward_length need an entry for layer %d\n", l);
            return TN_ERR_INVALID_CONFIG;
        }
        NemoLayer *L = &nw->layers[l];
        if (zamba2) {
            L->kind = kv > 0 ? NEMO_ZAMBA : NEMO_MAMBA;
            if (kv > 0) L->attn_index = nw->n_attn++;
            L->ssm_index = nw->n_ssm++;
        } else if (falcon_h1) {
            L->kind = NEMO_PARALLEL;
            L->attn_index = nw->n_attn++;
            L->ssm_index = nw->n_ssm++;
        } else if (kv > 0) {
            if (kv != nw->n_kv_heads) {
                fprintf(stderr, "[gguf_loader] nemotron_h_moe: attention layers with different "
                                "KV head counts are not supported\n");
                return TN_ERR_UNSUPPORTED;
            }
            L->kind = NEMO_ATTN;
            L->attn_index = nw->n_attn++;
        } else if (ff > 0) {
            L->kind = NEMO_MOE;
        } else if (jamba) {
            L->kind = NEMO_MAMBA1;
            L->ssm_index = nw->n_ssm1++;
        } else if (lfm2) {
            L->kind = NEMO_SHORTCONV;
            L->ssm_index = nw->n_conv++;
        } else {
            L->kind = NEMO_MAMBA;
            L->ssm_index = nw->n_ssm++;
        }
    }
    const Mamba1Shape *s1 = &nw->ssm1;
    if (nw->n_ssm1 > 0 && (s1->d_inner <= 0 || s1->d_state <= 0 || s1->dt_rank <= 0 ||
                           s1->d_conv < 2 || s1->d_conv > MAMBA2_MAX_CONV ||
                           s1->d_inner > MAMBA2_MAX_WIDTH || s1->d_state > 1024 ||
                           s1->dt_rank > s1->d_inner)) {
        fprintf(stderr, "[gguf_loader] %s: missing or unsupported ssm.* metadata\n", hdr->arch);
        return TN_ERR_INVALID_CONFIG;
    }
    if (nw->n_ssm > 0 && !mamba2_shape_ok(&nw->ssm)) {
        fprintf(stderr, "[gguf_loader] nemotron_h_moe: missing or unsupported ssm.* metadata\n");
        return TN_ERR_INVALID_CONFIG;
    }
    if (nw->n_attn > 0 && (nw->n_kv_heads <= 0 || nw->n_heads <= 0 ||
                           nw->n_heads % nw->n_kv_heads != 0 || nw->head_dim <= 0 ||
                           nw->head_dim > 1024 ||
                           (long long)nw->n_heads * nw->head_dim > MAMBA2_MAX_WIDTH)) {
        fprintf(stderr, "[gguf_loader] nemotron_h_moe: bad attention shape\n");
        return TN_ERR_INVALID_CONFIG;
    }

    /* Falcon-H1 and LFM2 rotate NEOX pairs over the whole head (llama.cpp:
     * LLAMA_ROPE_TYPE_NEOX, no frequency factors); so does Zamba2's shared
     * block (transformers' rotate_half over attention_head_dim). */
    if (falcon_h1 || lfm2 || zamba2) {
        nw->rope_freq = (float *)malloc((size_t)(nw->head_dim / 2) * sizeof(float));
        if (!nw->rope_freq) return TN_ERR_OOM;
        rope_precompute_freqs(nw->rope_freq, nw->head_dim, cfg->rope_theta);
    }
    /* Step 2: the tensors of every layer. */
    for (int l = 0; l < cfg->n_layers; l++) {
        const int ff = meta_array_at(hdr, MK("feed_forward_length"), l);
        int ffe = meta_array_at(hdr, MK("expert_feed_forward_length"), l);
        const int used = meta_array_at(hdr, MK("expert_used_count"), l);
        if (ffe <= 0 && used > 0) ffe = ff / used;
        TernaryError e = nemo_layer(hdr, cfg, nw, l, ffe, used, sh_ff, latent, mc, store);
        if (e != TN_OK) return e;
    }
#undef MK

    /* Step 3: the embedding (rows decoded per token) and the output head:
     * Q8_0, Q4_K or Q6_K as it is, any other type widened to BF16. */
    const GGUFTensor *temb = gguf_find_tensor(hdr, "token_embd.weight");
    if (!temb || gguf_row_bytes(temb->type, (size_t)cfg->dim) == 0) {
        fprintf(stderr, "[gguf_loader] %s: token_embd of type %s is not supported\n", hdr->arch,
                temb ? gguf_type_name(temb->type) : "(missing)");
        return TN_ERR_UNSUPPORTED;
    }
    TernaryError ee = load_bf16_embedding_and_output(w, cfg, hdr, store, 1);
    if (ee != TN_OK) return ee;
    /* LFM2's final norm is named token_embd_norm (llama.cpp
     * LLM_TENSOR_OUTPUT_NORM_LFM2); it still runs after the last layer. */
    const char *fn = arch_is_lfm2(hdr->arch) ? "token_embd_norm.weight" : "output_norm.weight";
    w->rms_final_weight = norm_to_f32(hdr, fn, (size_t)cfg->dim, store);
    if (!w->rms_final_weight) return TN_ERR_INVALID_WEIGHTS;
    if (mc->sconv_layers) lfm2_layer_views(w, nw);
    return TN_OK;
}


/* ── weights_from_gguf() ── */
/* GPT-OSS's per-layer extras (llama.cpp openai-moe.cpp load_arch_tensors):
 * attention output bias, attention sinks, router bias and the gate / up /
 * down expert biases, all F32. */
static TernaryError gpt_oss_layer_extras(TransformerWeights *w, const GGUFHeader *hdr,
                                         GGUFWeightStore *store, int l, int dim, int n_heads,
                                         int ne, int eh) {
    (void)store;
    char nb[128];
#define GX(field, suffix, n) do { snprintf(nb, sizeof(nb), "blk.%d." suffix, l); \
        if (!((field)[l] = f32_exact(hdr, nb, (size_t)(n)))) return TN_ERR_INVALID_WEIGHTS; } while (0)
    GX(w->bo, "attn_output.bias", dim);
    GX(w->attn_sinks, "attn_sinks.weight", n_heads);
    GX(w->moe_gate_b, "ffn_gate_inp.bias", ne);
    GX(w->moe_b1, "ffn_gate_exps.bias", (size_t)ne * (size_t)eh);
    GX(w->moe_b3, "ffn_up_exps.bias", (size_t)ne * (size_t)eh);
    GX(w->moe_b2, "ffn_down_exps.bias", (size_t)ne * (size_t)dim);
#undef GX
    return TN_OK;
}

/* "blk.<l>.<suffix>" into buf (128 bytes), returned. */
static const char *name_with(char *buf, int l, const char *suffix) {
    snprintf(buf, 128, "blk.%d.%s", l, suffix);
    return buf;
}

/* One encoder projection: rows x cols, zero-copy in the dense kernels'
 * types (load_proj_typed), with its optional F32 bias "<base>.bias". */
static TernaryError enc_linear_load(const GGUFHeader *hdr, GGUFWeightStore *store, int l,
                                    const char *base, int rows, int cols, EncLinear *out) {
    char nb[128];
    snprintf(nb, sizeof(nb), "blk.%d.%s.weight", l, base);
    TernaryError e = load_proj_typed(hdr, store, nb, rows, cols, (tn_i8 **)&out->w, &out->type);
    if (e != TN_OK) return e;
    snprintf(nb, sizeof(nb), "blk.%d.%s.bias", l, base);
    out->b = NULL;
    if (gguf_find_tensor(hdr, nb)) {
        out->b = norm_to_f32(hdr, nb, (size_t)rows, store);
        if (!out->b) return TN_ERR_INVALID_WEIGHTS;
    }
    return TN_OK;
}

/* "<name>.weight" and "<name>.bias" norm pair of length n (both required). */
static TernaryError enc_norm_load(const GGUFHeader *hdr, GGUFWeightStore *store, const char *name,
                                  int n, const float **wo, const float **bo) {
    char nb[160];
    snprintf(nb, sizeof(nb), "%s.weight", name);
    *wo = norm_to_f32(hdr, nb, (size_t)n, store);
    snprintf(nb, sizeof(nb), "%s.bias", name);
    *bo = norm_to_f32(hdr, nb, (size_t)n, store);
    return *wo && *bo ? TN_OK : TN_ERR_INVALID_WEIGHTS;
}

/* An optional "<name>.weight" vector of length n (NULL when absent);
 * TN_ERR_INVALID_WEIGHTS when present with another size. */
static TernaryError enc_vec_opt(const GGUFHeader *hdr, GGUFWeightStore *store, const char *name,
                                int n, const float **out) {
    char nb[160];
    snprintf(nb, sizeof(nb), "%s", name);
    *out = NULL;
    if (!gguf_find_tensor(hdr, nb)) return TN_OK;
    *out = norm_to_f32(hdr, nb, (size_t)n, store);
    return *out ? TN_OK : TN_ERR_INVALID_WEIGHTS;
}

/* A top-level projection "<name>.weight" (rows x cols) with its optional
 * "<name>.bias"; out->w stays NULL when the weight is absent and
 * !required. */
static TernaryError enc_top_linear(const GGUFHeader *hdr, GGUFWeightStore *store, const char *name,
                                   int rows, int cols, int required, EncLinear *out) {
    char nb[128];
    memset(out, 0, sizeof(*out));
    snprintf(nb, sizeof(nb), "%s.weight", name);
    if (!gguf_find_tensor(hdr, nb)) {
        if (!required) return TN_OK;
        fprintf(stderr, "[gguf_loader] missing tensor '%s'\n", nb);
        return TN_ERR_INVALID_WEIGHTS;
    }
    TernaryError e = load_proj_typed(hdr, store, nb, rows, cols, (tn_i8 **)&out->w, &out->type);
    if (e != TN_OK) return e;
    snprintf(nb, sizeof(nb), "%s.bias", name);
    return enc_vec_opt(hdr, store, nb, rows, &out->b);
}

/* Layer l's fused attn_qkv (3 * dim rows) split into q, k and v, each in a
 * dense kernel type or decoded to F32, with the split of "attn_qkv.bias"
 * when the file has it. */
static TernaryError enc_qkv_load(const GGUFHeader *hdr, GGUFWeightStore *store, int l, int dim,
                                 EncLayer *L) {
    char nb[128];
    snprintf(nb, sizeof(nb), "blk.%d.attn_qkv.weight", l);
    const GGUFTensor *fq = gguf_find_tensor(hdr, nb);
    GGUFTensor vq, vk, vv;
    if (!fq) {
        fprintf(stderr, "[gguf_loader] missing tensor '%s'\n", nb);
        return TN_ERR_INVALID_WEIGHTS;
    }
    if (!tensor_shape_ok(fq, (uint64_t)dim, 3u * (uint64_t)dim) ||
        !fused_rows(&vq, fq, 0, dim) || !fused_rows(&vk, fq, dim, dim) || !fused_rows(&vv, fq, 2 * dim, dim))
        return TN_ERR_INVALID_WEIGHTS;
    EncLinear *dst[3] = { &L->q, &L->k, &L->v };
    const GGUFTensor *src[3] = { &vq, &vk, &vv };
    for (int i = 0; i < 3; i++) {
        if (src[i]->type == GGUF_TYPE_F32 || src[i]->type == GGUF_TYPE_F16 || src[i]->type == GGUF_TYPE_Q8_0) {
            dst[i]->w = (const tn_i8 *)src[i]->data;
            dst[i]->type = src[i]->type == GGUF_TYPE_F32 ? WEIGHT_TYPE_F32
                         : src[i]->type == GGUF_TYPE_F16 ? WEIGHT_TYPE_F16 : WEIGHT_TYPE_Q8_0;
        } else {
            float *f = tensor_decode_f32(src[i], (size_t)dim * (size_t)dim, store);
            if (!f) return TN_ERR_INVALID_WEIGHTS;
            dst[i]->w = (const tn_i8 *)f;
            dst[i]->type = WEIGHT_TYPE_F32;
        }
    }
    snprintf(nb, sizeof(nb), "blk.%d.attn_qkv.bias", l);
    const float *b = NULL;
    TernaryError e = enc_vec_opt(hdr, store, nb, 3 * dim, &b);
    if (e != TN_OK) return e;
    if (b) { L->q.b = b; L->k.b = b + dim; L->v.b = b + 2 * dim; }
    return TN_OK;
}

/* NeoBERT's fused QKV (chandar-lab/NeoBERT model.py: qkv(x).view(..., heads,
 * 3 * head_dim).chunk(3)): rows are per head, [q_h | k_h | v_h], not the
 * [Q | K | V] blocks enc_qkv_load splits. llama.cpp's converter keeps that
 * order and its neo-bert graph splits blocks (its embeddings are not
 * transformers'). Decodes the rows to F32 and points q, k and v at the
 * reordered blocks. No bias. */
static TernaryError enc_qkv_per_head(const GGUFHeader *hdr, GGUFWeightStore *store, int l,
                                     int dim, int n_heads, EncLayer *L) {
    char nb[128];
    snprintf(nb, sizeof(nb), "blk.%d.attn_qkv.weight", l);
    const GGUFTensor *t = gguf_find_tensor(hdr, nb);
    if (!t || !tensor_shape_ok(t, (uint64_t)dim, 3u * (uint64_t)dim)) {
        fprintf(stderr, "[gguf_loader] neo-bert: missing or malformed '%s'\n", nb);
        return TN_ERR_INVALID_WEIGHTS;
    }
    const size_t row = (size_t)dim, hd = (size_t)(dim / n_heads);
    /* src belongs to the store; the reordered rows go back into it. */
    float *src = tensor_decode_f32(t, 3 * row * row, store);
    float *tmp = (float *)malloc(3 * row * row * sizeof(float));
    if (!src || !tmp) { free(tmp); return TN_ERR_OOM; }
    /* Head h's rows i in [0, 3 hd): part i / hd (q, k, v), row i % hd of that head. */
    for (size_t h = 0; h < (size_t)n_heads; h++)
        for (size_t i = 0; i < 3 * hd; i++) {
            const size_t part = i / hd, r = h * hd + i % hd;
            memcpy(tmp + (part * row + r) * row, src + (h * 3 * hd + i) * row, row * sizeof(float));
        }
    memcpy(src, tmp, 3 * row * row * sizeof(float));
    free(tmp);
    EncLinear *out[3] = { &L->q, &L->k, &L->v };
    for (int i = 0; i < 3; i++) {
        out[i]->w = (const tn_i8 *)(src + (size_t)i * row * row);
        out[i]->type = WEIGHT_TYPE_F32;
        out[i]->b = NULL;
    }
    return TN_OK;
}

/* NeoBERT's and EuroBERT's layers (llama.cpp neo-bert.cpp, eurobert.cpp):
 * RMSNorm before attention and before the FFN, no biases, a SwiGLU FFN.
 * NeoBERT fuses QKV per head (enc_qkv_per_head) and packs the FFN's gate
 * and up halves in one ffn_up of 2 * ff rows (gate first, xformers'
 * SwiGLU w12); EuroBERT has separate q, k, v and ffn_gate / ffn_up. */
static TernaryError enc_rms_layers(const GGUFHeader *hdr, GGUFWeightStore *store, int neo,
                                   EncoderWeights *ew) {
    char nb[128];
    const int dim = ew->dim;
    for (int l = 0; l < ew->n_layers; l++) {
        EncLayer *L = &ew->layers[l];
        L->ff = ew->ff;
        snprintf(nb, sizeof(nb), "blk.%d.attn_norm.weight", l);
        L->attn_norm_w = norm_to_f32(hdr, nb, (size_t)dim, store);
        snprintf(nb, sizeof(nb), "blk.%d.ffn_norm.weight", l);
        L->out_norm_w = norm_to_f32(hdr, nb, (size_t)dim, store);
        if (!L->attn_norm_w || !L->out_norm_w) return TN_ERR_INVALID_WEIGHTS;
        TernaryError e = neo ? enc_qkv_per_head(hdr, store, l, dim, ew->n_heads, L)
                       : enc_linear_load(hdr, store, l, "attn_q", dim, dim, &L->q);
        if (e == TN_OK && !neo) e = enc_linear_load(hdr, store, l, "attn_k", dim, dim, &L->k);
        if (e == TN_OK && !neo) e = enc_linear_load(hdr, store, l, "attn_v", dim, dim, &L->v);
        if (e == TN_OK) e = enc_linear_load(hdr, store, l, "attn_output", dim, dim, &L->o);
        if (e == TN_OK) e = enc_linear_load(hdr, store, l, "ffn_up", (neo ? 2 : 1) * L->ff, dim,
                                            &L->up);
        if (e == TN_OK && !neo)
            e = enc_linear_load(hdr, store, l, "ffn_gate", L->ff, dim, &L->gate);
        if (e == TN_OK) e = enc_linear_load(hdr, store, l, "ffn_down", dim, L->ff, &L->down);
        if (e != TN_OK) return e;
    }
    return TN_OK;
}

/* modern-bert's encoder layers (llama.cpp modern-bert.cpp
 * load_arch_tensors): optional attn_norm on layer 0, fused QKV, output,
 * ffn_norm, a GLU up projection of 2 * ff rows and the down projection; no
 * biases. Layer l is windowed unless l % swa_pattern == 0. */
static TernaryError enc_modern_layers(const GGUFHeader *hdr, GGUFWeightStore *store,
                                      const Config *cfg, EncoderWeights *ew) {
    char nb[128];
    const int dim = ew->dim;
    char fk[128];
    snprintf(fk, sizeof(fk), "%s.feed_forward_length", hdr->arch);
    for (int l = 0; l < ew->n_layers; l++) {
        EncLayer *L = &ew->layers[l];
        const int ffl = meta_array_at(hdr, fk, l);
        L->ff = ffl > 0 ? ffl : cfg->hidden_dim;
        L->swa = ew->swa_window > 0 && (cfg->swa_pattern <= 0 || l % cfg->swa_pattern != 0);
        snprintf(nb, sizeof(nb), "blk.%d.attn_norm.weight", l);
        TernaryError e = enc_vec_opt(hdr, store, nb, dim, &L->attn_norm_w);
        if (e != TN_OK) return e;
        if (!L->attn_norm_w && l != 0) {
            fprintf(stderr, "[gguf_loader] modern-bert: layer %d has no attn_norm\n", l);
            return TN_ERR_INVALID_WEIGHTS;
        }
        snprintf(nb, sizeof(nb), "blk.%d.ffn_norm.weight", l);
        L->out_norm_w = norm_to_f32(hdr, nb, (size_t)dim, store);
        if (!L->out_norm_w) return TN_ERR_INVALID_WEIGHTS;
        /* A decision head's blocks (ffn_up as wide as ffn_down, no GLU)
         * read as encoder blocks, or one feed_forward_length for blocks of
         * two widths: say which key makes them so. */
        snprintf(nb, sizeof(nb), "blk.%d.ffn_up.weight", l);
        const GGUFTensor *up = gguf_find_tensor(hdr, nb);
        snprintf(nb, sizeof(nb), "blk.%d.ffn_down.weight", l);
        const GGUFTensor *dn = gguf_find_tensor(hdr, nb);
        if (up && dn && up->n_dims == 2 && dn->n_dims == 2 &&
            (up->dims[1] != 2u * dn->dims[0] || dn->dims[0] != (uint64_t)L->ff)) {
            fprintf(stderr, "[gguf_loader] blk.%d: ffn_up has %llu rows and ffn_down %llu columns, "
                            "feed_forward_length says %d (a GLU needs 2 x): is %s.decision.block_count "
                            "missing, or feed_forward_length not one value per block?\n",
                    l, (unsigned long long)up->dims[1], (unsigned long long)dn->dims[0], L->ff, hdr->arch);
            return TN_ERR_INVALID_WEIGHTS;
        }
        if ((e = enc_qkv_load(hdr, store, l, dim, L)) != TN_OK ||
            (e = enc_linear_load(hdr, store, l, "attn_output", dim, dim, &L->o)) != TN_OK ||
            (e = enc_linear_load(hdr, store, l, "ffn_up", 2 * L->ff, dim, &L->up)) != TN_OK ||
            (e = enc_linear_load(hdr, store, l, "ffn_down", dim, L->ff, &L->down)) != TN_OK)
            return e;
    }
    return TN_OK;
}

/* The laya decision head (llama.cpp modern-bert.cpp): blocks
 * [n_enc, n_enc + n_dec) are pre-norm with biases (attn_norm, attn_qkv,
 * attn_output, ffn_norm, ffn_up, ffn_down), token_types holds one row per
 * question type, and the scorer is cls_norm, cls and cls_output. This part
 * reads the header only: the cut, the token ids, the template and the
 * fitted temperatures. */
static TernaryError enc_decision_meta(const GGUFHeader *hdr, EncoderWeights *ew) {
    char nb[128];
    EncDecisionHead *d = (EncDecisionHead *)calloc(1, sizeof(*d));
    if (!d) return TN_ERR_OOM;
    ew->decision = d;
    snprintf(nb, sizeof(nb), "%s.decision.max_head_tokens", hdr->arch);
    d->max_head_tokens = (int)gguf_meta_u32(hdr, nb, 0);
    if (d->max_head_tokens <= 0) {
        fprintf(stderr, "[gguf_loader] decision model has no valid max_head_tokens\n");
        return TN_ERR_INVALID_CONFIG;
    }
    /* laya's max_len (rl_agent_config.json), which tools/convert_laya.sh
     * writes; llama.cpp's converter does not, and a file without it cuts
     * no state. */
    snprintf(nb, sizeof(nb), "%s.decision.max_len", hdr->arch);
    d->max_len = (int)gguf_meta_u32(hdr, nb, 0);
    if (d->max_len < 0 || (d->max_len > 0 && d->max_len <= d->max_head_tokens)) {
        fprintf(stderr, "[gguf_loader] decision.max_len %d leaves no room past "
                        "max_head_tokens %d\n", d->max_len, d->max_head_tokens);
        return TN_ERR_INVALID_CONFIG;
    }
    snprintf(nb, sizeof(nb), "%s.decision.type", hdr->arch);
    const char *type = gguf_meta_str(hdr, nb);
    if (!type || strcmp(type, "laya") != 0) {
        fprintf(stderr, "[gguf_loader] unsupported decision model type: %s\n", type ? type : "(none)");
        return TN_ERR_UNSUPPORTED;
    }
    d->mask_token_id = (int)gguf_meta_u32(hdr, "tokenizer.ggml.mask_token_id", (uint32_t)-1);
    if (d->mask_token_id < 0 || d->mask_token_id >= ew->vocab || ew->vocab <= 0) {
        fprintf(stderr, "[gguf_loader] decision model has no mask token\n");
        return TN_ERR_INVALID_CONFIG;
    }
    d->sep_token_id = (int)gguf_meta_u32(hdr, "tokenizer.ggml.seperator_token_id", (uint32_t)-1);
    /* The whole string: gguf_meta_str() cuts at GGUF_MAX_KEY_LEN. */
    const GGUFMeta *tm = gguf_meta_find(hdr, "tokenizer.chat_template.systemone");
    const int has_tmpl = tm && tm->val_type == GGUF_VAL_STRING && tm->val.string.str;
    if (d->sep_token_id < 0 || d->sep_token_id >= ew->vocab || !has_tmpl) {
        fprintf(stderr, "[gguf_loader] decision model has no %s\n",
                has_tmpl ? "sep token" : "\"systemone\" template");
        return TN_ERR_INVALID_CONFIG;
    }
    char *tc = (char *)malloc(tm->val.string.len + 1);
    if (!tc) return TN_ERR_OOM;
    memcpy(tc, tm->val.string.str, tm->val.string.len);
    tc[tm->val.string.len] = '\0';
    d->tmpl = tc;
    /* The fitted temperatures (llama.cpp server_decision_context::init). */
    snprintf(nb, sizeof(nb), "%s.decision.temperature.", hdr->arch);
    const size_t pl = strlen(nb);
    for (uint64_t i = 0; i < hdr->n_meta; i++) {
        const GGUFMeta *m = &hdr->meta[i];
        if (strncmp(m->key, nb, pl) != 0) continue;
        const float t = m->val_type == GGUF_VAL_FLOAT32 ? m->val.f32 : -1.0f;
        if (!(t > 0.0f) || strlen(m->key + pl) >= sizeof(d->temp_name[0]) ||
            d->n_temps >= ENC_DECISION_MAX_TEMPS) {
            fprintf(stderr, "[gguf_loader] invalid decision temperature: %s\n", m->key);
            return TN_ERR_INVALID_CONFIG;
        }
        snprintf(d->temp_name[d->n_temps], sizeof(d->temp_name[0]), "%s", m->key + pl);
        /* laya mode (a file from tools/convert_laya.sh, which writes
         * max_len): laya confines every fitted temperature to [0.5, 5]
         * (common.py clamp_temperature, TEMP_MIN and TEMP_MAX), so answer
         * as laya-serve does. llama.cpp uses the fitted value as is. */
        const float lo = 0.5f, hi = 5.0f;
        float used = t;
        if (d->max_len > 0 && (t < lo || t > hi)) {
            used = t < lo ? lo : hi;
            fprintf(stderr, "[gguf_loader] decision temperature %s %g outside laya's "
                    "[%g, %g]; using %g, as laya does\n", m->key + pl, (double)t,
                    (double)lo, (double)hi, (double)used);
        }
        d->temp[d->n_temps++] = used;
    }
    return TN_OK;
}

static TernaryError enc_decision_load(const GGUFHeader *hdr, GGUFWeightStore *store, int n_enc,
                                      int n_dec, EncoderWeights *ew) {
    const int dim = ew->dim;
    char nb[128], fk[128];
    TernaryError e = enc_decision_meta(hdr, ew);
    if (e != TN_OK) return e;
    EncDecisionHead *d = ew->decision;
    d->layers = (EncLayer *)calloc((size_t)n_dec, sizeof(EncLayer));
    if (!d->layers) return TN_ERR_OOM;
    d->n_layers = n_dec;
    snprintf(fk, sizeof(fk), "%s.feed_forward_length", hdr->arch);
    for (int i = 0; i < n_dec; i++) {
        const int l = n_enc + i;
        EncLayer *L = &d->layers[i];
        L->ff = meta_array_at(hdr, fk, l);
        if (L->ff <= 0) L->ff = 4 * dim;
        snprintf(nb, sizeof(nb), "blk.%d.ffn_up.weight", l);
        const GGUFTensor *up = gguf_find_tensor(hdr, nb);
        if (up && up->n_dims == 2 && up->dims[1] != (uint64_t)L->ff) {
            fprintf(stderr, "[gguf_loader] decision block %d: ffn_up has %llu rows, feed_forward_length "
                            "says %d: is feed_forward_length not one value per block?\n",
                    l, (unsigned long long)up->dims[1], L->ff);
            return TN_ERR_INVALID_WEIGHTS;
        }
        snprintf(nb, sizeof(nb), "blk.%d.attn_norm", l);
        if ((e = enc_norm_load(hdr, store, nb, dim, &L->attn_norm_w, &L->attn_norm_b)) != TN_OK) return e;
        snprintf(nb, sizeof(nb), "blk.%d.ffn_norm", l);
        if ((e = enc_norm_load(hdr, store, nb, dim, &L->out_norm_w, &L->out_norm_b)) != TN_OK) return e;
        if ((e = enc_qkv_load(hdr, store, l, dim, L)) != TN_OK ||
            (e = enc_linear_load(hdr, store, l, "attn_output", dim, dim, &L->o)) != TN_OK ||
            (e = enc_linear_load(hdr, store, l, "ffn_up", L->ff, dim, &L->up)) != TN_OK ||
            (e = enc_linear_load(hdr, store, l, "ffn_down", dim, L->ff, &L->down)) != TN_OK)
            return e;
        if (!L->q.b || !L->o.b || !L->up.b || !L->down.b) {
            fprintf(stderr, "[gguf_loader] decision block %d is missing a bias\n", l);
            return TN_ERR_INVALID_WEIGHTS;
        }
    }
    const GGUFTensor *tt = gguf_find_tensor(hdr, "token_types.weight");
    if (!tt || !tensor_shape_ok(tt, (uint64_t)dim, ENC_DECISION_TYPES)) {
        fprintf(stderr, "[gguf_loader] decision model must have one token type per question type\n");
        return TN_ERR_INVALID_WEIGHTS;
    }
    d->type_rows = tensor_decode_f32(tt, (size_t)dim * ENC_DECISION_TYPES, store);
    if (!d->type_rows) return TN_ERR_INVALID_WEIGHTS;
    if ((e = enc_norm_load(hdr, store, "cls.norm", dim, &d->cls_norm_w, &d->cls_norm_b)) != TN_OK ||
        (e = enc_top_linear(hdr, store, "cls", dim, dim, 1, &d->cls)) != TN_OK ||
        (e = enc_top_linear(hdr, store, "cls.output", 1, dim, 1, &d->cls_out)) != TN_OK)
        return e;
    if (!d->cls.b || !d->cls_out.b) {
        fprintf(stderr, "[gguf_loader] decision model is missing the scorer biases\n");
        return TN_ERR_INVALID_WEIGHTS;
    }
    return TN_OK;
}

/* The classifier head of a reranker (llama.cpp build_pooling RANK):
 * cls (+ bias), cls.norm (modern-bert, no bias) and cls.output. None of
 * them in the file: no head (ew->rank stays NULL). This part reads the
 * header only: the outputs, the pooling and the activation. */
static TernaryError enc_rank_meta(const GGUFHeader *hdr, EncoderWeights *ew) {
    const int dim = ew->dim;
    const GGUFTensor *co = gguf_find_tensor(hdr, "cls.output.weight");
    if (!co) return TN_OK;
    /* llama-quantize writes a one-row head as [dim], the converter as [dim, 1]. */
    const uint64_t rows = co->n_dims == 1 ? 1 : co->n_dims == 2 ? co->dims[1] : 0;
    if (co->dims[0] != (uint64_t)dim || rows < 1 || rows > 1024) {
        fprintf(stderr, "[gguf_loader] cls.output.weight has a bad shape\n");
        return TN_ERR_INVALID_WEIGHTS;
    }
    EncRankHead *r = (EncRankHead *)calloc(1, sizeof(*r));
    if (!r) return TN_ERR_OOM;
    ew->rank = r;
    r->n_out = (int)rows;
    r->dim = dim;
    char k[128];
    snprintf(k, sizeof(k), "%s.classifier.pooling_type", hdr->arch);
    r->pooling = (int)gguf_meta_u32(hdr, k, ew->kind == ENC_KIND_MODERN ? ENC_POOL_MEAN : ENC_POOL_CLS);
    if (r->pooling != ENC_POOL_MEAN) r->pooling = ENC_POOL_CLS;
    snprintf(k, sizeof(k), "%s.classifier.activation", hdr->arch);
    const char *act = gguf_meta_str(hdr, k);
    r->act = !act ? (ew->kind == ENC_KIND_MODERN ? ENC_RANK_ACT_GELU : ENC_RANK_ACT_TANH)
           : strcmp(act, "gelu") == 0 ? ENC_RANK_ACT_GELU
           : strcmp(act, "silu") == 0 ? ENC_RANK_ACT_SILU
           : strcmp(act, "tanh") == 0 ? ENC_RANK_ACT_TANH : -1;
    if (r->act < 0) {
        fprintf(stderr, "[gguf_loader] unsupported classifier activation '%s'\n", act);
        return TN_ERR_UNSUPPORTED;
    }
    return TN_OK;
}

static TernaryError enc_rank_load(const GGUFHeader *hdr, GGUFWeightStore *store,
                                  EncoderWeights *ew) {
    const int dim = ew->dim;
    TernaryError e = enc_rank_meta(hdr, ew);
    EncRankHead *r = ew->rank;
    if (e != TN_OK || !r) return e;
    if ((e = enc_top_linear(hdr, store, "cls", dim, dim, 0, &r->cls)) != TN_OK ||
        (e = enc_top_linear(hdr, store, "cls.output", r->n_out, dim, 1, &r->cls_out)) != TN_OK ||
        (e = enc_vec_opt(hdr, store, "cls.norm.weight", dim, &r->cls_norm_w)) != TN_OK ||
        (e = enc_vec_opt(hdr, store, "cls.norm.bias", dim, &r->cls_norm_b)) != TN_OK)
        return e;
    return TN_OK;
}


/* A causal reranker's head (llama.cpp qwen3.cpp cls_out, build_pooling
 * RANK with causal attention): cls.output ([dim, n_out], the converter's
 * "yes" and "no" rows of the LM head), the softmax llama.cpp applies for
 * qwen3, and tokenizer.chat_template.rerank, which formats each pair
 * (config_from_gguf refuses pooling_type rank on other decoders). This
 * part reads the header only: all of it but cls.output's rows. */
static TernaryError decoder_rank_meta(const GGUFHeader *hdr, const Config *cfg,
                                      TransformerWeights *w) {
    const GGUFTensor *co = gguf_find_tensor(hdr, "cls.output.weight");
    if (!co) {
        fprintf(stderr, "[gguf_loader] %s: pooling_type rank without cls.output.weight\n",
                hdr->arch);
        return TN_ERR_INVALID_WEIGHTS;
    }
    const GGUFMeta *tm = gguf_meta_find(hdr, "tokenizer.chat_template.rerank");
    if (!tm || tm->val_type != GGUF_VAL_STRING || !tm->val.string.str) {
        fprintf(stderr, "[gguf_loader] a causal reranker needs tokenizer.chat_template.rerank\n");
        return TN_ERR_INVALID_CONFIG;
    }
    const uint64_t rows = co->n_dims == 2 ? co->dims[1] : 0;
    if (co->dims[0] != (uint64_t)cfg->dim || rows < 1 || rows > 1024) {
        fprintf(stderr, "[gguf_loader] cls.output.weight has a bad shape\n");
        return TN_ERR_INVALID_WEIGHTS;
    }
    EncRankHead *r = (EncRankHead *)calloc(1, sizeof(*r));
    if (!r) return TN_ERR_OOM;
    w->rank = r;   /* freed with w from here on */
    r->pooling = ENC_POOL_LAST;
    r->n_out = (int)rows;
    r->dim = cfg->dim;
    r->softmax = 1;
    char *tc = (char *)malloc(tm->val.string.len + 1);
    if (!tc) return TN_ERR_OOM;
    memcpy(tc, tm->val.string.str, tm->val.string.len);
    tc[tm->val.string.len] = '\0';
    r->tmpl = tc;
    return TN_OK;
}

static TernaryError decoder_rank_load(const GGUFHeader *hdr, GGUFWeightStore *store,
                                      const Config *cfg, TransformerWeights *w) {
    TernaryError e = decoder_rank_meta(hdr, cfg, w);
    if (e != TN_OK) return e;
    return enc_top_linear(hdr, store, "cls.output", w->rank->n_out, cfg->dim, 1, &w->rank->cls_out);
}

/* The bert / nomic-bert layers (llama.cpp bert.cpp, nomic-bert.cpp
 * load_arch_tensors): Q/K/V (or one fused attn_qkv), output, two
 * LayerNorms, FFN with an optional gate. */
static TernaryError enc_bert_layers(const GGUFHeader *hdr, GGUFWeightStore *store, EncoderWeights *ew) {
    const int dim = ew->dim, ff = ew->ff;
    char nb[128];
    TernaryError e;
    for (int l = 0; l < ew->n_layers; l++) {
        EncLayer *L = &ew->layers[l];
        L->ff = ff;
        snprintf(nb, sizeof(nb), "blk.%d.attn_qkv.weight", l);
        if (gguf_find_tensor(hdr, nb)) {
            if ((e = enc_qkv_load(hdr, store, l, dim, L)) != TN_OK) return e;
        } else if ((e = enc_linear_load(hdr, store, l, "attn_q", dim, dim, &L->q)) != TN_OK ||
                   (e = enc_linear_load(hdr, store, l, "attn_k", dim, dim, &L->k)) != TN_OK ||
                   (e = enc_linear_load(hdr, store, l, "attn_v", dim, dim, &L->v)) != TN_OK) {
            return e;
        }
        if ((e = enc_linear_load(hdr, store, l, "attn_output", dim, dim, &L->o)) != TN_OK ||
            (e = enc_linear_load(hdr, store, l, "ffn_up", ff, dim, &L->up)) != TN_OK ||
            (e = enc_linear_load(hdr, store, l, "ffn_down", dim, ff, &L->down)) != TN_OK)
            return e;
        snprintf(nb, sizeof(nb), "blk.%d.ffn_gate.weight", l);
        if (gguf_find_tensor(hdr, nb) &&
            (e = enc_linear_load(hdr, store, l, "ffn_gate", ff, dim, &L->gate)) != TN_OK)
            return e;
        if (ew->kind == ENC_KIND_NOMIC && !L->gate.w) {
            fprintf(stderr, "[gguf_loader] nomic-bert: layer %d has no ffn_gate\n", l);
            return TN_ERR_INVALID_WEIGHTS;
        }
        snprintf(nb, sizeof(nb), "blk.%d.attn_output_norm", l);
        if ((e = enc_norm_load(hdr, store, nb, dim, &L->attn_norm_w, &L->attn_norm_b)) != TN_OK) return e;
        snprintf(nb, sizeof(nb), "blk.%d.layer_output_norm", l);
        if ((e = enc_norm_load(hdr, store, nb, dim, &L->out_norm_w, &L->out_norm_b)) != TN_OK) return e;
    }
    return TN_OK;
}

/* modern-bert's FFN activation from "<arch>.hidden_activation" (llama.cpp
 * LLM_FFN_OP_TYPES_FROM_STRING; GeGLU with erf when absent), or -1. */
static int enc_modern_act(const GGUFHeader *hdr) {
    char k[128];
    snprintf(k, sizeof(k), "%s.hidden_activation", hdr->arch);
    const char *a = gguf_meta_str(hdr, k);
    if (!a || strcmp(a, "gelu") == 0 || strcmp(a, "gelu_python") == 0) return ENC_ACT_GEGLU_ERF;
    if (strcmp(a, "silu") == 0 || strcmp(a, "swish") == 0 || strcmp(a, "swiglu") == 0) return ENC_ACT_SWIGLU;
    if (strncmp(a, "gelu", 4) == 0 || strcmp(a, "geglu") == 0) return ENC_ACT_GEGLU;
    fprintf(stderr, "[gguf_loader] modern-bert: hidden_activation '%s' is not supported\n", a);
    return -1;
}

/* bert / nomic-bert / modern-bert (llama.cpp src/models/bert.cpp,
 * nomic-bert.cpp, modern-bert.cpp load_arch_tensors): token embedding
 * (decoded to F32), token-type row 0 (bert, nomic-bert), position rows
 * (bert) or RoPE, embedding LayerNorm, the layers, ModernBERT's
 * output_norm, a laya decision head or a reranker's classifier head.
 * Builds w->enc; the decoder fields stay empty. */
/* The part of weights_from_gguf_encoder() that reads the header only:
 * w->enc with its shape and kind (no layers, no tables), and the number of
 * decision blocks in *n_dec. */
static TernaryError enc_shape(TransformerWeights *w, const Config *cfg, const GGUFHeader *hdr,
                              int *n_dec_out) {
    const int dim = cfg->dim, nl = cfg->n_layers;
    if (cfg->n_kv_heads != cfg->n_heads || dim % cfg->n_heads != 0) {
        fprintf(stderr, "[gguf_loader] %s: grouped KV heads or a head width other than dim/heads "
                        "are not supported for encoders\n", hdr->arch);
        return TN_ERR_UNSUPPORTED;
    }
    const int modern = strcmp(hdr->arch, "modern-bert") == 0;
    char k[128];
    snprintf(k, sizeof(k), "%s.decision.block_count", hdr->arch);
    const int n_dec = modern ? (int)gguf_meta_u32(hdr, k, 0) : 0;
    if (n_dec < 0 || n_dec >= nl) {
        fprintf(stderr, "[gguf_loader] invalid number of decision blocks (%d of %d)\n", n_dec, nl);
        return TN_ERR_INVALID_CONFIG;
    }
    EncoderWeights *ew = (EncoderWeights *)calloc(1, sizeof(*ew));
    if (!ew) return TN_ERR_OOM;
    w->enc = ew;   /* freed with w from here on */
    *n_dec_out = n_dec;
    ew->n_layers = nl - n_dec; ew->dim = dim; ew->n_heads = cfg->n_heads; ew->ff = cfg->hidden_dim;
    ew->vocab = cfg->vocab_size; ew->eps = cfg->rms_norm_eps;
    ew->kind = modern ? ENC_KIND_MODERN : arch_is_rms_encoder(hdr->arch) ? ENC_KIND_RMS
             : strcmp(hdr->arch, "nomic-bert") == 0 ? ENC_KIND_NOMIC : ENC_KIND_BERT;
    const int swiglu = ew->kind == ENC_KIND_NOMIC || ew->kind == ENC_KIND_RMS;
    ew->act = modern ? enc_modern_act(hdr) : swiglu ? ENC_ACT_SWIGLU : ENC_ACT_GELU;
    if (ew->act < 0) return TN_ERR_UNSUPPORTED;
    ew->rope = ew->kind != ENC_KIND_BERT;
    ew->rms = ew->kind == ENC_KIND_RMS;
    /* NeoBERT rotates (v[2i], v[2i+1]) pairs (its rotary.py's complex
     * view; llama.cpp ROPE_TYPE_NORM), EuroBERT rotates halves. */
    ew->rope_norm = strcmp(hdr->arch, "neo-bert") == 0;
    ew->rope_theta = cfg->rope_theta;
    ew->rope_theta_swa = modern ? cfg->rope_theta_swa : cfg->rope_theta;
    ew->swa_window = modern ? cfg->swa_window : 0;
    return TN_OK;
}

static TernaryError weights_from_gguf_encoder(TransformerWeights *w, const Config *cfg,
                                              const GGUFHeader *hdr, GGUFWeightStore *store) {
    const int dim = cfg->dim, nl = cfg->n_layers;
    const int modern = strcmp(hdr->arch, "modern-bert") == 0;
    int n_dec = 0;
    TernaryError e = enc_shape(w, cfg, hdr, &n_dec);
    if (e != TN_OK) return e;
    EncoderWeights *ew = w->enc;
    ew->layers = (EncLayer *)calloc((size_t)nl, sizeof(EncLayer));
    if (!ew->layers) return TN_ERR_OOM;

    /* Step 1: the embedding tables and their LayerNorm. */
    const GGUFTensor *te = gguf_find_tensor(hdr, "token_embd.weight");
    if (!te || !tensor_table_ok(te, (uint64_t)dim, (uint64_t)cfg->vocab_size))
        return TN_ERR_INVALID_WEIGHTS;
    ew->tok_embd = tensor_decode_f32(te, (size_t)dim * (size_t)cfg->vocab_size, store);
    if (!ew->tok_embd) return TN_ERR_INVALID_WEIGHTS;
    /* modern-bert adds no token type (build_inp_embd only); a decision
     * model's token_types rows are its question types. */
    const GGUFTensor *tt = modern ? NULL : gguf_find_tensor(hdr, "token_types.weight");
    if (tt) {
        const float *types = tensor_decode_f32(tt, tensor_elems(tt), store);
        if (!types || tt->dims[0] != (uint64_t)dim) return TN_ERR_INVALID_WEIGHTS;
        ew->type_row0 = types;
    }
    if (!ew->rope) {
        const GGUFTensor *tp = gguf_find_tensor(hdr, "position_embd.weight");
        if (!tp || tp->n_dims != 2 || tp->dims[0] != (uint64_t)dim) {
            fprintf(stderr, "[gguf_loader] %s: missing or malformed position_embd.weight\n", hdr->arch);
            return TN_ERR_INVALID_WEIGHTS;
        }
        ew->n_pos = (int)tp->dims[1];
        ew->pos_embd = tensor_decode_f32(tp, tensor_elems(tp), store);
        if (!ew->pos_embd) return TN_ERR_INVALID_WEIGHTS;
    }
    if (ew->rms) {
        /* No embedding norm; a final RMSNorm (llama.cpp's neo-bert names it
         * enc.output_norm, eurobert output_norm). */
        ew->out_norm_w = gguf_find_tensor(hdr, "enc.output_norm.weight")
                       ? norm_to_f32(hdr, "enc.output_norm.weight", (size_t)dim, store)
                       : norm_to_f32(hdr, "output_norm.weight", (size_t)dim, store);
        if (!ew->out_norm_w) return TN_ERR_INVALID_WEIGHTS;
    } else if (modern) {
        ew->embd_norm_w = norm_to_f32(hdr, "token_embd_norm.weight", (size_t)dim, store);
        ew->out_norm_w = norm_to_f32(hdr, "output_norm.weight", (size_t)dim, store);
        if (!ew->embd_norm_w || !ew->out_norm_w) return TN_ERR_INVALID_WEIGHTS;
    } else if ((e = enc_norm_load(hdr, store, "token_embd_norm", dim, &ew->embd_norm_w,
                                  &ew->embd_norm_b)) != TN_OK) {
        return e;
    }

    /* Step 2: the layers, then the heads. */
    e = modern     ? enc_modern_layers(hdr, store, cfg, ew)
        : ew->rms ? enc_rms_layers(hdr, store, strcmp(hdr->arch, "neo-bert") == 0, ew)
                  : enc_bert_layers(hdr, store, ew);
    if (e == TN_OK && n_dec > 0) e = enc_decision_load(hdr, store, nl - n_dec, n_dec, ew);
    else if (e == TN_OK) e = enc_rank_load(hdr, store, ew);
    if (e != TN_OK) return e;
    printf("[GGUF] Weights loaded (%d layers, arch=%s, encoder, pooling %d%s%s)\n", ew->n_layers,
           hdr->arch, cfg->pooling, ew->decision ? ", decision head" : "", ew->rank ? ", rank head" : "");
    return TN_OK;
}

/* One projection of a Gemma 3n tensor (tensor_typed's forms): t whole, or
 * slab k of a 3-D [n_inner][d_rows][n] one (altup_proj and
 * altup_unembd_proj stack a [dim][dim] matrix per stream). */
static TernaryError g3n_proj(const GGUFTensor *t, int slab, int d_rows, int n_inner,
                             GGUFWeightStore *store, tn_i8 **out, int *type_out) {
    GGUFTensor v = *t;
    if (slab >= 0) {
        const size_t rb = quant_bytes_for_elems(t->type, (size_t)n_inner) * (size_t)d_rows;
        if (rb == 0 || (size_t)(slab + 1) * rb > t->size_bytes) return TN_ERR_INVALID_WEIGHTS;
        v.data = (const char *)t->data + (size_t)slab * rb;
        v.n_dims = 2;
        v.dims[2] = 1;
        v.size_bytes = rb;
    }
    return tensor_typed(&v, d_rows, n_inner, store, out, type_out);
}

/* Gemma 3n's model-wide AltUp tensors and per-layer tables (gemma3n.h),
 * and the FFN's activation sparsity per layer (activation_sparsity_scale:
 * a finite value keeps the gate's top values, -inf none). The LAuReL rank
 * is laurel_l's row count. */
static TernaryError gemma3n_weights_alloc(TransformerWeights *w, const Config *cfg,
                                          const GGUFHeader *hdr, GGUFWeightStore *store) {
    const int nl = cfg->n_layers, dim = cfg->dim, ns = cfg->altup_n - 1;
    Gemma3nWeights *g = (Gemma3nWeights *)calloc(1, sizeof(*g));
    if (!g) return TN_ERR_OOM;
    w->g3n = g;   /* freed by weights_free_pointers() from here on */

    /* Step 1: the tables, one entry per stream past the first or per layer. */
#define G3N_TAB(f, n) ((g->f = calloc((size_t)(n), sizeof(*g->f))) != NULL)
    if (!G3N_TAB(proj, ns) || !G3N_TAB(proj_type, ns) || !G3N_TAB(unembd, ns) ||
        !G3N_TAB(unembd_type, ns) || !G3N_TAB(router, nl) || !G3N_TAB(router_type, nl) ||
        !G3N_TAB(router_norm, nl) || !G3N_TAB(predict_coef, nl) ||
        !G3N_TAB(correct_coef, nl) || !G3N_TAB(correct_scale, nl) || !G3N_TAB(laurel_l, nl) ||
        !G3N_TAB(laurel_r, nl) || !G3N_TAB(laurel_l_type, nl) || !G3N_TAB(laurel_r_type, nl) ||
        !G3N_TAB(laurel_norm, nl))
        return TN_ERR_OOM;
#undef G3N_TAB

    /* Step 2: the stream projections, a [dim][dim] slab per stream. */
    static const char *const wide[2] = { "altup_proj.weight", "altup_unembd_proj.weight" };
    for (int i = 0; i < 2; i++) {
        const GGUFTensor *t = gguf_find_tensor(hdr, wide[i]);
        if (!t || t->n_dims != 3 || t->dims[0] != (uint64_t)dim || t->dims[1] != (uint64_t)dim ||
            t->dims[2] != (uint64_t)ns || !t->data) {
            fprintf(stderr, "[gguf_loader] gemma3n: %s must be [%d x %d x %d]\n", wide[i], dim,
                    dim, ns);
            return TN_ERR_INVALID_WEIGHTS;
        }
        for (int k = 0; k < ns; k++) {
            TernaryError e = g3n_proj(t, k, dim, dim, store, i ? &g->unembd[k] : &g->proj[k],
                                      i ? &g->unembd_type[k] : &g->proj_type[k]);
            if (e != TN_OK) return e;
        }
    }

    /* Step 3: the LAuReL rank, and the sparsity multipliers. */
    const GGUFTensor *ll = gguf_find_tensor(hdr, "blk.0.laurel_l.weight");
    if (!ll || ll->n_dims != 2 || ll->dims[0] != (uint64_t)dim || ll->dims[1] == 0 ||
        ll->dims[1] > (uint64_t)dim) {
        fprintf(stderr, "[gguf_loader] gemma3n: blk.0.laurel_l.weight must be [%d x rank], "
                        "rank at most %d\n", dim, dim);
        return TN_ERR_INVALID_WEIGHTS;
    }
    g->laurel_rank = (int)ll->dims[1];
    char k[128];
    snprintf(k, sizeof(k), "%s.activation_sparsity_scale", hdr->arch);
    GGUFValType et;
    const char *sp = (const char *)gguf_meta_array_data(hdr, k, &et);
    if (sp && (et != GGUF_VAL_FLOAT32 || gguf_meta_array_count(hdr, k) != (uint64_t)nl)) {
        fprintf(stderr, "[gguf_loader] gemma3n: %s must be %d F32 values\n", k, nl);
        return TN_ERR_INVALID_CONFIG;
    }
    for (int l = 0; sp && l < nl; l++) {
        float v;
        memcpy(&v, sp + 4 * (size_t)l, sizeof(v));
        if (isinf(v) && v < 0.0f) continue;
        if (!isfinite(v)) return TN_ERR_INVALID_CONFIG;
        if (!w->ffn_sparsity) {
            w->ffn_sparsity = (float *)malloc((size_t)nl * sizeof(float));
            if (!w->ffn_sparsity) return TN_ERR_OOM;
            for (int j = 0; j < nl; j++) w->ffn_sparsity[j] = -INFINITY;
        }
        w->ffn_sparsity[l] = v;
    }
    return TN_OK;
}

/* Layer l's AltUp and LAuReL tensors (gemma3n.h). */
static TernaryError gemma3n_layer_tensors(TransformerWeights *w, const Config *cfg,
                                          const GGUFHeader *hdr, GGUFWeightStore *store, int l) {
    Gemma3nWeights *g = w->g3n;
    const int dim = cfg->dim, n = cfg->altup_n, r = g->laurel_rank;
    char name[128];
    TernaryError e = load_proj_typed(hdr, store, name_with(name, l, "altup_router.weight"), n,
                                     dim, &g->router[l], &g->router_type[l]);
    if (e == TN_OK)
        e = load_proj_typed(hdr, store, name_with(name, l, "laurel_l.weight"), r, dim,
                            &g->laurel_l[l], &g->laurel_l_type[l]);
    if (e == TN_OK)
        e = load_proj_typed(hdr, store, name_with(name, l, "laurel_r.weight"), dim, r,
                            &g->laurel_r[l], &g->laurel_r_type[l]);
    if (e != TN_OK) return e;
    g->predict_coef[l] = f32_exact(hdr, name_with(name, l, "altup_predict_coef.weight"),
                                   (size_t)n * (size_t)n * (size_t)n);
    g->correct_coef[l] = f32_exact(hdr, name_with(name, l, "altup_correct_coef.weight"),
                                   (size_t)n * (size_t)n);
    g->router_norm[l] = norm_to_f32(hdr, name_with(name, l, "altup_router_norm.weight"),
                                    (size_t)dim, store);
    g->correct_scale[l] = norm_to_f32(hdr, name_with(name, l, "altup_correct_scale.weight"),
                                      (size_t)dim, store);
    g->laurel_norm[l] = norm_to_f32(hdr, name_with(name, l, "laurel_post_norm.weight"),
                                    (size_t)dim, store);
    if (!g->predict_coef[l] || !g->correct_coef[l] || !g->router_norm[l] ||
        !g->correct_scale[l] || !g->laurel_norm[l])
        return TN_ERR_INVALID_WEIGHTS;
    return TN_OK;
}

/* A DFlash draft's own tensors and keys (TransformerWeights.dflash): the
 * projection of the target's taps (fc, [n_taps * target dim] -> dim, the
 * target's width read from fc's shape), its norm, the taps (llama.cpp's
 * dflash.target_layers: target layer-input indices), the block size, the
 * mask token and whether the block attends causally. The file's layers
 * load as the generic path's. */
static TernaryError dflash_weights_load(TransformerWeights *w, const Config *cfg,
                                        const GGUFHeader *hdr, GGUFWeightStore *store) {
    struct DflashWeights *d = (struct DflashWeights *)calloc(1, sizeof(*d));
    if (!d) return TN_ERR_OOM;
    w->dflash = d;
    GGUFValType et;
    const void *taps = gguf_meta_array_data(hdr, "dflash.target_layers", &et);
    const uint64_t nt = gguf_meta_array_count(hdr, "dflash.target_layers");
    if (!taps || (et != GGUF_VAL_INT32 && et != GGUF_VAL_UINT32) || nt == 0 ||
        nt > DFLASH_MAX_TAPS) {
        fprintf(stderr, "[gguf_loader] dflash: dflash.target_layers must hold 1..%d layer "
                        "indices (a llama.cpp v1.1 conversion)\n", DFLASH_MAX_TAPS);
        return TN_ERR_INVALID_CONFIG;
    }
    d->n_taps = (int)nt;
    for (int j = 0; j < d->n_taps; j++) {
        d->tap_layer[j] = meta_array_at(hdr, "dflash.target_layers", j);
        if (d->tap_layer[j] < 0) return TN_ERR_INVALID_CONFIG;
    }
    d->block_size = (int)gguf_meta_u32(hdr, "dflash.block_size", 16);
    d->mask_token = (int)gguf_meta_u32(hdr, "tokenizer.ggml.mask_token_id", UINT32_MAX);
    const GGUFMeta *cm = gguf_meta_find(hdr, "dflash.attention.causal");
    d->causal = cm && cm->val_type == GGUF_VAL_BOOL && cm->val.boolean;
    if (d->block_size < 2 || d->mask_token < 0 || d->mask_token >= cfg->vocab_size) {
        fprintf(stderr, "[gguf_loader] dflash: block_size %d or mask_token_id %d out of range\n",
                d->block_size, d->mask_token);
        return TN_ERR_INVALID_CONFIG;
    }
    /* DFlash 2's convolutions and selector, DSpark's Markov head, the
     * per-layer context K/V of Inkling's drafts and a draft vocabulary of
     * its own are other heads on the block: not implemented yet. */
    static const char *const other[] = { "blk.0.attn_conv_proj.weight", "markov_w1.weight",
                                         "blk.0.ctx_mix.weight", "d2t", "token_embd.weight",
                                         "token_embd_norm.weight", /* gitleaks:allow */
                                         "blk.0.attn_sinks.weight",
                                         "blk.0.post_attention_norm.weight",
                                         "blk.0.post_ffw_norm.weight",
                                         "blk.0.layer_output_scale.weight" };
    for (size_t i = 0; i < sizeof(other) / sizeof(other[0]); i++)
        if (gguf_find_tensor(hdr, other[i])) {
            fprintf(stderr, "[gguf_loader] dflash: '%s': DFlash 2, DSpark and the other heads "
                            "and norms are not implemented yet, only plain DFlash drafts\n",
                    other[i]);
            return TN_ERR_UNSUPPORTED;
        }
    static const char *const keys[] = { "dflash.attention.value_scale", "dflash.embedding_scale",
                                        "dflash.attention.scale", "dflash.logit_scale",
                                        "dflash.final_logit_softcapping",
                                        "dflash.rope.dimension_sections" };
    for (size_t i = 0; i < sizeof(keys) / sizeof(keys[0]); i++)
        if (gguf_meta_find(hdr, keys[i])) {
            fprintf(stderr, "[gguf_loader] dflash: %s is not implemented yet\n", keys[i]);
            return TN_ERR_UNSUPPORTED;
        }
    const GGUFTensor *fc = gguf_find_tensor(hdr, "fc.weight");
    if (!fc || fc->n_dims != 2 || fc->dims[1] != (uint64_t)cfg->dim ||
        fc->dims[0] % (uint64_t)d->n_taps != 0) {
        fprintf(stderr, "[gguf_loader] dflash: fc.weight must be [n_taps * target dim, dim]\n");
        return TN_ERR_INVALID_WEIGHTS;
    }
    d->target_dim = (int)(fc->dims[0] / (uint64_t)d->n_taps);
    TernaryError e = tensor_typed(fc, cfg->dim, (int)fc->dims[0], store, &d->fc, &d->fc_type);
    if (e != TN_OK) return e;
    d->fc_norm = norm_to_f32(hdr, "enc.output_norm.weight", (size_t)cfg->dim, store);
    return d->fc_norm ? TN_OK : TN_ERR_INVALID_WEIGHTS;
}

static TernaryError weights_from_gguf_impl(TransformerWeights *w, const Config *cfg,
                                           const GGUFHeader *hdr, GGUFWeightStore **store_out) {
    GGUFWeightStore *store = store_alloc();
    if (!store) return TN_ERR_OOM;
    *store_out = store;

    /* Dispatch to DeepSeek-V2 specific loader for that architecture. */
    if (strcmp(hdr->arch, "deepseek2") == 0) {
        MoEConfig mc;
        TernaryError e = moe_config_from_gguf(&mc, hdr);
        if (e != TN_OK) return e;

        TernaryError ee = load_bf16_embedding_and_output(w, cfg, hdr, store, 1);
        if (ee != TN_OK) return ee;

        TernaryError e2 = weights_from_gguf_deepseek2(w, cfg, hdr, &mc, store);
        if (e2 != TN_OK) return e2;
        weights_build_classifier_quant(w, cfg);
        return TN_OK;
    }

    if (inkling2_arch(hdr->arch)) return weights_from_gguf_inkling2(w, cfg, hdr, store);
    if (arch_is_nemo_stack(hdr->arch)) {
        MoEConfig mc;
        TernaryError e = moe_config_from_gguf(&mc, hdr);
        if (e != TN_OK) return e;
        return weights_from_gguf_nemotron_h(w, cfg, hdr, &mc, store);
    }

    if (arch_is_encoder(hdr->arch)) return weights_from_gguf_encoder(w, cfg, hdr, store);

    if (strcmp(hdr->arch, "rwkv7") == 0) return weights_from_gguf_rwkv7(w, cfg, hdr, store);
    if (strcmp(hdr->arch, "rwkv6") == 0) return weights_from_gguf_rwkv6(w, cfg, hdr, store);

    /* Phase 22-SSM: Mamba (pure state-space model). */
    if (strcmp(hdr->arch, "mamba") == 0) {
        MoEConfig mc;
        TernaryError e = moe_config_from_gguf(&mc, hdr);
        if (e != TN_OK) return e;
        return weights_from_gguf_mamba(w, cfg, hdr, &mc, store);
    }

    /* Dispatch to Qwen3.5/3.6 hybrid Gated-DeltaNet + Gated-Attention loader.
     * No classifier-quant build here: the LM head stays zero-copy Q2_0
     * (see weights_from_gguf_qwen35 / forward.c's q35_is_q2_0_model branch),
     * not the BF16 table weights_build_classifier_quant() expects. */
    if (strcmp(hdr->arch, "qwen35") == 0 || strcmp(hdr->arch, "qwen35moe") == 0 ||
        strcmp(hdr->arch, "qwen3next") == 0 || strcmp(hdr->arch, "qwen4exp") == 0) {
        MoEConfig mc;
        TernaryError e = moe_config_from_gguf(&mc, hdr);
        if (e != TN_OK) return e;
        return weights_from_gguf_qwen35(w, cfg, hdr, &mc, store);
    }

    /* Dispatch to Qwen3-MoE (e.g. Qwen3-30B-A3B) loader — routed MoE,
     * plain GQA + QK-norm attention, dense-BF16-like embedding/output.weight
     * handling (same as deepseek2, reused via the shared helper). */
    if (strcmp(hdr->arch, "qwen3moe") == 0) {
        MoEConfig mc;
        TernaryError e = moe_config_from_gguf(&mc, hdr);
        if (e != TN_OK) return e;

        TernaryError ee = load_bf16_embedding_and_output(w, cfg, hdr, store, 0);
        if (ee != TN_OK) return ee;

        TernaryError e2 = weights_from_gguf_qwen3moe(w, cfg, hdr, &mc, store);
        if (e2 != TN_OK) return e2;
        weights_build_classifier_quant(w, cfg);
        return TN_OK;
    }

    int dim        = cfg->dim;
    int head_dim   = config_head_dim(cfg);
    int nl         = cfg->n_layers;
    char name_buf[128];
    /* Independent head width (dense Qwen3 with key_length != dim/n_heads):
     * Q/K/V/O widths and the per-head norms follow it, and the forward pass
     * routes to the QK-norm attention (MoEConfig.has_qk_norm). The layer
     * loop takes each layer's widths from it. */
    int wide_heads = 0;
    MoEConfig gmc;   /* is_moe: routed experts in every layer (generic_moe_config) */
    {
        memset(&gmc, 0, sizeof(gmc));
        TernaryError me = moe_config_from_gguf(&gmc, hdr);
        if (me != TN_OK) return me;   /* e.g. a head shape past the attention's buffers */
        if (gmc.has_qk_norm && gmc.attn_head_dim > 0) {
            wide_heads = 1;
            head_dim = gmc.attn_head_dim;
        }
        if (gmc.is_moe) {
            w->expert_w2_quant_per_layer  = (int *)calloc((size_t)nl, sizeof(int));
            w->expert_w13_quant_per_layer = (int *)calloc((size_t)nl, sizeof(int));
            if (!w->expert_w2_quant_per_layer || !w->expert_w13_quant_per_layer)
                return TN_ERR_OOM;
        }
        if (gmc.n_shared_experts > 0) {
            w->shared_w1_type_per_layer = (int *)calloc((size_t)nl, sizeof(int));
            w->shared_w2_type_per_layer = (int *)calloc((size_t)nl, sizeof(int));
            w->shared_w3_type_per_layer = (int *)calloc((size_t)nl, sizeof(int));
            if (!w->shared_w1_type_per_layer || !w->shared_w2_type_per_layer ||
                !w->shared_w3_type_per_layer)
                return TN_ERR_OOM;
        }
    }

    /* 1. Token embedding table (vocab_size × dim).
     *
     * BF16/F16/F32 on-disk → stored as BF16 (tn_u16) for classifier (wcls),
     * embd_f32 stays NULL → embed_token uses BF16 bit-shift path.
     *
     * Quantized on-disk (Q4_K etc.) → dequant to F32 kept in embd_f32 so that
     * embed_token does a direct memcpy — exactly llama.cpp's ggml_get_rows path
     * (Q4_K → F32, no BF16 intermediate, no precision loss from truncation).
     * A separate BF16 copy is still built and kept in token_embedding_table for
     * the classifier (wcls weight-tied path). A DFlash draft has neither
     * (dflash_bind lends it the target's). */
    const int dflash = strcmp(hdr->arch, "dflash") == 0;
    if (!dflash) {
        const GGUFTensor *t = gguf_find_tensor(hdr, "token_embd.weight");
        if (!t) {
            fprintf(stderr, "[gguf_loader] missing 'token_embd.weight'\n");
            return TN_ERR_INVALID_WEIGHTS;
        }
        if (!tensor_table_ok(t, (uint64_t)dim, (uint64_t)cfg->vocab_size))
            return TN_ERR_INVALID_WEIGHTS;
        size_t n = (size_t)cfg->vocab_size * (size_t)dim;
        /* Gemma's tables hold 256k rows (2.4 GB as F32 for Gemma 2 2B): a
         * Q8_0 one stays in the file and is decoded one row per token, and
         * serves as the tied head as it is (classifier_keep_raw). */
        /* GPT-OSS's (201k rows, its own output.weight) too. Llama 4's
         * (202048 rows; no GPU module runs it) in any type with a row size,
         * not only Q8_0: a Q4_K or Q6_K table was an F32 copy. */
        const int has_out = gguf_find_tensor(hdr, "output.weight") != NULL;
        const int llama4_raw = strcmp(hdr->arch, "llama4") == 0 &&
                               gguf_row_bytes(t->type, (size_t)dim) != 0 &&
                               (has_out || classifier_keep_raw(w, cfg, t));
        const int gemma_raw = arch_wide_attention(hdr->arch) && t->type == GGUF_TYPE_Q8_0 &&
                              dim % 32 == 0 && (has_out || classifier_keep_raw(w, cfg, t));
        if (gemma_raw || llama4_raw) {
            w->embd_raw      = t->data;
            w->embd_raw_type = (int)t->type;
        } else if (t->type == GGUF_TYPE_BF16) {
            /* Zero-copy: BF16 is already uint16 layout, identical to tn_u16 */
            w->token_embedding_table = (tn_u16 *)t->data;
        } else if (t->type == GGUF_TYPE_F32) {
            /* The lookup reads the file's F32 rows in the mapping (llama.cpp
             * get_rows), so its pages stay; a tied head gets a BF16 copy (the
             * upper 16 bits). */
            const float *src = (const float *)t->data;
            if (!has_out) {
                tn_u16 *buf = (tn_u16 *)malloc(n * sizeof(tn_u16));
                if (!buf) return TN_ERR_OOM;
                for (size_t i = 0; i < n; i++) {
                    buf[i] = f32_to_bf16_round(src[i]);
                }
                if (store_add(store, buf) != 0) { free(buf); return TN_ERR_OOM; }
                w->token_embedding_table = buf;
            }
            w->embd_f32 = (float *)src;
        } else if (t->type == GGUF_TYPE_F16) {
            /* Dequant F16 → F32 → BF16 */
            tn_u16 *buf = (tn_u16 *)malloc(n * sizeof(tn_u16));
            if (!buf) return TN_ERR_OOM;
            const uint16_t *src = (const uint16_t *)t->data;
            for (size_t i = 0; i < n; i++) {
                float f = f16_to_f32(src[i]);
                buf[i] = f32_to_bf16_round(f);
            }
            if (store_add(store, buf) != 0) { free(buf); return TN_ERR_OOM; }
            w->token_embedding_table = buf;
            release_converted(t);
        } else if (t->type == GGUF_TYPE_Q4_K || t->type == GGUF_TYPE_Q8_0 ||
                   t->type == GGUF_TYPE_Q4_0 || t->type == GGUF_TYPE_Q4_1 ||
                   t->type == GGUF_TYPE_Q5_0 ||
                   t->type == GGUF_TYPE_Q5_1 || t->type == GGUF_TYPE_Q2_K ||
                   t->type == GGUF_TYPE_Q3_K ||
                   t->type == GGUF_TYPE_Q5_K || t->type == GGUF_TYPE_Q6_K) {
            /* Dequantise → F32 kept as embd_f32 (exact llama.cpp path).
             * Also build BF16 copy for the classifier (wcls weight-tied). */
            float *ftmp = (float *)malloc(n * sizeof(float));
            if (!ftmp) return TN_ERR_OOM;
            switch (t->type) {
                case GGUF_TYPE_Q4_K: gguf_dequant_q4_k(ftmp, t->data, n); break;
                case GGUF_TYPE_Q8_0: gguf_dequant_q8_0(ftmp, t->data, n); break;
                case GGUF_TYPE_Q5_0: gguf_dequant_q5_0(ftmp, t->data, n); break;
                case GGUF_TYPE_Q5_1: gguf_dequant_q5_1(ftmp, t->data, n); break;
                case GGUF_TYPE_Q5_K: gguf_dequant_q5_k(ftmp, t->data, n); break;
                case GGUF_TYPE_Q6_K: gguf_dequant_q6_k(ftmp, t->data, n); break;
                case GGUF_TYPE_Q2_K: gguf_dequant_q2_k(ftmp, t->data, n); break;
                case GGUF_TYPE_Q3_K: gguf_dequant_q3_k(ftmp, t->data, n); break;
                case GGUF_TYPE_Q4_1: gguf_dequant_q4_1(ftmp, t->data, n); break;
                default:             gguf_dequant_q4_0(ftmp, t->data, n); break;
            }
            /* Keep F32 buffer for embedding lookup — registered in store for cleanup */
            if (store_add(store, ftmp) != 0) { free(ftmp); return TN_ERR_OOM; }
            w->embd_f32 = ftmp;

            /* A tied Q8_0 table is the classifier as it is (classifier_keep_raw;
             * the mmap stays): no BF16 copy, and step 4, seeing no
             * output.weight, leaves wcls NULL. With an output.weight nothing
             * reads a BF16 copy either. */
            const int tied_raw = !has_out && classifier_keep_raw(w, cfg, t);
            if (!has_out && !tied_raw) {
                /* BF16 copy for classifier (wcls weight-tied) */
                tn_u16 *buf = (tn_u16 *)malloc(n * sizeof(tn_u16));
                if (!buf) return TN_ERR_OOM;
                for (size_t i = 0; i < n; i++) {
                    buf[i] = f32_to_bf16_round(ftmp[i]);
                }
                if (store_add(store, buf) != 0) { free(buf); return TN_ERR_OOM; }
                w->token_embedding_table = buf;
            }
            if (!tied_raw) release_converted(t);
        } else {
            fprintf(stderr,
                "[gguf_loader] unsupported embedding type %d ('%s')\n"
                "[gguf_loader] Supported embedding types: F32, F16, BF16\n",
                (int)t->type, gguf_type_name(t->type));
            return TN_ERR_INVALID_WEIGHTS;
        }
    }

    /* 2. Per-layer weights */
    /* OLMo2: no pre-norms, post-norms after the attention and the FFN as
     * Gemma's, and its QK-norm over all of Q and all of K. */
    const int post_norm_only = strcmp(hdr->arch, "olmo2") == 0;
    /* Gemma 4: per-layer FFN widths (the model-wide hidden_dim is their
     * maximum) and the sliding layers' own head width. */
    const int model_head_dim = head_dim, model_hidden_dim = cfg->hidden_dim;
    const int gemma4 = arch_is_gemma4_layer(hdr->arch);
    if (gemma4) {
        TernaryError ge = gemma4_ffn_dims(w, cfg, hdr);
        if (ge == TN_OK) ge = gemma4_weights_alloc(w, cfg, hdr, store);
        if (ge == TN_OK && cfg->altup_n > 0) ge = gemma3n_weights_alloc(w, cfg, hdr, store);
        if (ge != TN_OK) return ge;
    }
    for (int l = 0; l < nl; l++) {
        const int head_dim = gmc.attn_head_dim_swa > 0 && config_layer_is_swa(cfg, l)
                           ? gmc.attn_head_dim_swa : model_head_dim;
        const int q_rows = wide_heads ? cfg->n_heads * head_dim : dim;
        const int kv_dim = wide_heads ? config_layer_kv_heads(cfg, l) * head_dim
                                      : config_kv_dim(cfg);
        const int hidden_dim = w->ffn_dim ? w->ffn_dim[l] : model_hidden_dim;
        /* Attention norm (rms_att_weight): F32 zero-copy or dequant */
        snprintf(name_buf, sizeof(name_buf), "blk.%d.attn_norm.weight", l);
        if (!post_norm_only) {
            w->rms_att_weight[l] = norm_to_f32(hdr, name_buf, (size_t)dim, store);
            if (!w->rms_att_weight[l]) return TN_ERR_INVALID_WEIGHTS;
        }

        /* FFN norm (rms_ffn_weight); GPT-OSS names it post_attention_norm.
         * Phi-2 has none (a parallel FFN reads the attention's norm), and
         * LayerNorm biases. */
        /* Phi-3.5-MoE's RMSNorms carry biases too (llama.cpp phi3.cpp). */
        const int phimoe = strcmp(hdr->arch, "phimoe") == 0;
        if ((cfg->layer_norm && !arch_is_cohere(hdr->arch)) || phimoe) {
            snprintf(name_buf, sizeof(name_buf), "blk.%d.attn_norm.bias", l);
            w->att_norm_b[l] = f32_exact(hdr, name_buf, (size_t)dim);
            if (!w->att_norm_b[l]) return TN_ERR_INVALID_WEIGHTS;
        }
        if (!cfg->parallel_ffn && !post_norm_only) {
            snprintf(name_buf, sizeof(name_buf), strcmp(hdr->arch, "gpt-oss") == 0
                     ? "blk.%d.post_attention_norm.weight" : "blk.%d.ffn_norm.weight", l);
            w->rms_ffn_weight[l] = norm_to_f32(hdr, name_buf, (size_t)dim, store);
            if (!w->rms_ffn_weight[l]) return TN_ERR_INVALID_WEIGHTS;
        }
        if (!cfg->parallel_ffn && (cfg->layer_norm || phimoe)) {
            snprintf(name_buf, sizeof(name_buf), "blk.%d.ffn_norm.bias", l);
            w->ffn_norm_b[l] = f32_exact(hdr, name_buf, (size_t)dim);
            if (!w->ffn_norm_b[l]) return TN_ERR_INVALID_WEIGHTS;
        }

        /* Gemma 2/3 and OLMo2 post-norms: required there, absent elsewhere. */
        if ((arch_is_gemma(hdr->arch) && strcmp(hdr->arch, "gemma") != 0) || post_norm_only) {
            snprintf(name_buf, sizeof(name_buf), "blk.%d.post_attention_norm.weight", l);
            w->rms_post_att_weight[l] = norm_to_f32(hdr, name_buf, (size_t)dim, store);
            snprintf(name_buf, sizeof(name_buf), "blk.%d.post_ffw_norm.weight", l);
            w->rms_post_ffn_weight[l] = norm_to_f32(hdr, name_buf, (size_t)dim, store);
            if (!w->rms_post_att_weight[l] || !w->rms_post_ffn_weight[l])
                return TN_ERR_INVALID_WEIGHTS;
        }

        /* Qwen3 (dense) per-head QK-norm — optional: present for "qwen3" arch,
         * absent for llama/mistral/gemma/phi. Reuses the q35_attn_{q,k}_norm
         * fields the Qwen3.5/3.6 hybrid loader already populates; attention.c's
         * generic forward path applies them the same way when non-NULL. */
        snprintf(name_buf, sizeof(name_buf), "blk.%d.attn_q_norm.weight", l);
        if (gguf_find_tensor(hdr, name_buf)) {
            float **qn = wide_heads ? w->qwen3moe_attn_q_norm : w->q35_attn_q_norm;
            float **kn = wide_heads ? w->qwen3moe_attn_k_norm : w->q35_attn_k_norm;
            const size_t qw = cfg->qk_norm_full ? (size_t)q_rows : (size_t)head_dim;
            const size_t kw = cfg->qk_norm_full ? (size_t)kv_dim : (size_t)head_dim;
            qn[l] = norm_to_f32(hdr, name_buf, qw, store);
            if (!qn[l]) return TN_ERR_INVALID_WEIGHTS;
            snprintf(name_buf, sizeof(name_buf), "blk.%d.attn_k_norm.weight", l);
            kn[l] = norm_to_f32(hdr, name_buf, kw, store);
            if (!kn[l]) return TN_ERR_INVALID_WEIGHTS;
        }

/* Helper macro: load a projection weight tensor.
 * F16/F32: zero-copy pointer into mmap'd data (no heap allocation needed).
 * Q4_K: zero-copy raw bytes — attention.c/ffn.c dispatch to parallel_matmul_q4k
 * (2026-07-30: dequanting every Q4_K tensor to F32 here needed ~28 GB heap for
 * an 8B-parameter model — attn+ffn tensors alone — and reliably OOM-killed the
 * process; Q4_K already has a fused zero-copy kernel, it just wasn't wired into
 * this generic dense-model path, only the DeepSeek MLA/MoE path).
 * Other (quantized) types: dequantize to a heap F32 buffer via tensor_to_f32().
 * Sets type_out[l] (a per-layer, per-PROJECTION array, e.g. w->wv_type) —
 * not a single model-wide flag: Q4_K_M-style GGUF files assign different
 * tensor roles different quant types (attn_v/ffn_down commonly Q6_K while
 * everything else is Q4_K), AND that assignment varies layer to layer for
 * the same role (see weights.h for the full incident note). */
/* d_rows: output dimension (rows) of this projection; n_inner: input
 * dimension (columns per row) — needed separately (not just their product)
 * so a Q4_K tensor with d_rows a multiple of 8 can be repacked into the
 * x8-interleaved layout (matmul_q4k_x8.c) for the real multi-row GEMV
 * kernel; see docs/ai/mistakes.md 2026-07-31 "attempt 6". */
#define LOAD_PROJ(field, tname, d_rows, n_inner, type_out, scale_out) do { \
    snprintf(name_buf, sizeof(name_buf), "blk.%d." tname, l);              \
    const GGUFTensor *_lt = gguf_find_tensor(hdr, name_buf);               \
    if (!_lt) {                                                             \
        fprintf(stderr, "[gguf_loader] missing tensor '%s'\n", name_buf);  \
        return TN_ERR_INVALID_WEIGHTS;                                      \
    }                                                                       \
    if (!tensor_shape_ok(_lt, (uint64_t)(n_inner), (uint64_t)(d_rows)))    \
        return TN_ERR_INVALID_WEIGHTS;                                      \
    LOAD_PROJ_T(field, _lt, d_rows, n_inner, type_out, scale_out);          \
} while (0)
/* The projection in tensor _t (shape already checked, or a row view of a
 * fused tensor: fused_rows()). */
#define LOAD_PROJ_T(field, tensor, d_rows, n_inner, type_out, scale_out) do { \
    const GGUFTensor *_t = (tensor);                                        \
    size_t _n_elems = (size_t)(d_rows) * (size_t)(n_inner);                \
    if (_t->type == GGUF_TYPE_I2_S) {                                       \
        /* BitNet I2_S: lossless repack into the engine's packed ternary   \
         * rows (2026-10-18) — runs on the native ternary kernels.         */ \
        size_t _pb = (size_t)(d_rows) * packed_bytes((int)(n_inner));     \
        if (_t->size_bytes < tn_i2s_tensor_bytes(_n_elems)) {               \
            fprintf(stderr, "[gguf_loader] I2_S tensor '%s' too small\n", name_buf); \
            return TN_ERR_INVALID_WEIGHTS;                                  \
        }                                                                   \
        uint8_t *_pk = (uint8_t *)malloc(_pb);                              \
        if (!_pk) return TN_ERR_OOM;                                        \
        if (tn_i2s_repack(_pk, &(scale_out)[l], (const uint8_t *)_t->data,  \
                          (int)(d_rows), (int)(n_inner)) != 0) {            \
            free(_pk);                                                      \
            fprintf(stderr, "[gguf_loader] I2_S tensor '%s' malformed (needs columns %% 128 == 0)\n", name_buf); \
            return TN_ERR_INVALID_WEIGHTS;                                  \
        }                                                                   \
        if (store_add(store, _pk) != 0) { free(_pk); return TN_ERR_OOM; }   \
        release_converted(_t); /* raw I2_S unused now */                    \
        (field)[l] = (tn_i8 *)_pk;                                         \
        (type_out)[l] = WEIGHT_TYPE_TERNARY;                                \
    } else if (_t->type == GGUF_TYPE_DV_TRELLIS) {                          \
        TernaryError _te = trellis_proj(_t, (d_rows), (n_inner), store,     \
                                        &(field)[l], &(type_out)[l]);       \
        if (_te != TN_OK) return _te;                                       \
    } else if (_t->type == GGUF_TYPE_F16) {                                 \
        /* Zero-copy: F16 data lives in mmap for model lifetime */          \
        (field)[l] = (tn_i8 *)_t->data;                                    \
        (type_out)[l] = WEIGHT_TYPE_F16;                                    \
    } else if (_t->type == GGUF_TYPE_F32) {                                 \
        /* Zero-copy: F32 data lives in mmap for model lifetime */          \
        (field)[l] = (tn_i8 *)_t->data;                                    \
        (type_out)[l] = WEIGHT_TYPE_F32;                                    \
    } else if (_t->type == GGUF_TYPE_BF16 && (uintptr_t)_t->data % 2 == 0) { \
        /* Zero-copy BF16 (2026-11-29): was an F32 heap copy, 2x the RAM. */ \
        (field)[l] = (tn_i8 *)_t->data;                                    \
        (type_out)[l] = WEIGHT_TYPE_BF16;                                   \
    } else if (_t->type == GGUF_TYPE_Q4_K && tn_q4k_x8_has_simd() &&        \
               _n_elems % 256 == 0 && (size_t)(n_inner) % 256 == 0 &&      \
               (size_t)(d_rows) % 8 == 0) {                                 \
        /* Only where the x8 kernel runs its SIMD form; elsewhere the row   \
         * kernel runs on the raw bytes (below). GGUF rows until x8_realize \
         * at the end of the load, which repacks them into the x8 layout    \
         * (llama.cpp's block_q4_Kx8, the multi-row SIMD-lane GEMV) and     \
         * drops the file's pages. */                                       \
        (field)[l] = (tn_i8 *)_t->data;                                    \
        (type_out)[l] = WEIGHT_TYPE_Q4K;                                    \
        TernaryError _xe = r16_defer(store, &(field)[l], &(type_out)[l], _t, l, \
                                     (int)(n_inner), (int)(d_rows));        \
        if (_xe != TN_OK) return _xe;                                       \
    } else if (_t->type == GGUF_TYPE_Q4_K && _n_elems % 256 == 0) {        \
        /* Zero-copy: raw Q4_K bytes live in mmap for model lifetime */     \
        (field)[l] = (tn_i8 *)_t->data;                                    \
        (type_out)[l] = WEIGHT_TYPE_Q4K;                                    \
    } else if ((_t->type == GGUF_TYPE_Q5_K || _t->type == GGUF_TYPE_Q3_K || \
                _t->type == GGUF_TYPE_Q2_K || _t->type == GGUF_TYPE_IQ4_XS) && \
               (size_t)(n_inner) % 256 == 0) {                              \
        /* Zero-copy, integer row dots (math/matmul_kq.c) — 2026-11-20,   \
         * IQ4_XS 2026-12-02; these were dequantized to F32 (5.8-12x). */   \
        (field)[l] = (tn_i8 *)_t->data;                                    \
        (type_out)[l] = _t->type == GGUF_TYPE_Q5_K ? WEIGHT_TYPE_Q5K        \
                      : _t->type == GGUF_TYPE_Q3_K ? WEIGHT_TYPE_Q3K        \
                      : _t->type == GGUF_TYPE_IQ4_XS ? WEIGHT_TYPE_IQ4XS    \
                      : WEIGHT_TYPE_Q2K;                                    \
    } else if (iq23_weight_type(_t->type) >= 0 && (size_t)(n_inner) % 256 == 0) { \
        /* Zero-copy IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ1_M (math/matmul_iq23.c), \
         * 2026-12-03; these were dequantized to F32. */                     \
        (field)[l] = (tn_i8 *)_t->data;                                    \
        (type_out)[l] = iq23_weight_type(_t->type);                          \
    } else if (_t->type == GGUF_TYPE_Q6_K && (size_t)(n_inner) % 256 == 0) { \
        /* Zero-copy Q6_K, fused kernel (matmul_q6k.c) — 2026-10-18 */      \
        (field)[l] = (tn_i8 *)_t->data;                                    \
        (type_out)[l] = WEIGHT_TYPE_Q6K;                                    \
    } else if (_t->type == GGUF_TYPE_Q8_0 && (size_t)(n_inner) % 32 == 0 &&  \
               (size_t)(d_rows) % 16 == 0 && !_t->owned && r16_wanted()) {    \
        /* The 16-row form for the AVX-512 VNNI kernels (2026-12-01; see   \
         * r16_wanted). A Hugging Face buffer (owned) stays as it is: no   \
         * second copy. GGUF rows until weights_gguf_r16_realize, at the  \
         * end of the load or (deferred) once the CPU is known to run it. */ \
        (field)[l] = (tn_i8 *)_t->data;                                    \
        (type_out)[l] = WEIGHT_TYPE_Q8_0;                                   \
        TernaryError _re = r16_defer(store, &(field)[l], &(type_out)[l], _t, l, \
                                     (int)(n_inner), (int)(d_rows));        \
        if (_re != TN_OK) return _re;                                       \
    } else if ((_t->type == GGUF_TYPE_Q8_0 || _t->type == GGUF_TYPE_Q5_0 || \
                _t->type == GGUF_TYPE_Q5_1 || _t->type == GGUF_TYPE_Q4_0 || \
                _t->type == GGUF_TYPE_Q4_1 || _t->type == GGUF_TYPE_IQ4_NL) && \
               (size_t)(n_inner) % 32 == 0) {                               \
        /* Zero-copy, Q8_0-activation integer kernels (math/q8_0_act.c) —  \
         * 2026-11-10, IQ4_NL 2026-12-02; these were dequantized to F32    \
         * (4-8x the RAM). */                                              \
        (field)[l] = (tn_i8 *)_t->data;                                    \
        (type_out)[l] = _t->type == GGUF_TYPE_Q8_0 ? WEIGHT_TYPE_Q8_0       \
                      : _t->type == GGUF_TYPE_Q5_0 ? WEIGHT_TYPE_Q5_0       \
                      : _t->type == GGUF_TYPE_Q5_1 ? WEIGHT_TYPE_Q5_1       \
                      : _t->type == GGUF_TYPE_Q4_0 ? WEIGHT_TYPE_Q4_0       \
                      : _t->type == GGUF_TYPE_IQ4_NL ? WEIGHT_TYPE_IQ4NL    \
                      : WEIGHT_TYPE_Q4_1;                                   \
    } else {                                                                \
        float *_f = tensor_to_f32(_t, _n_elems, store);                    \
        if (!_f) return TN_ERR_INVALID_WEIGHTS;                             \
        (field)[l] = (tn_i8 *)_f;                                          \
        (type_out)[l] = WEIGHT_TYPE_F32; /* dequanted to F32 heap */        \
    }                                                                       \
} while(0)

        /* Attention projections: Q, K and V, or one fused attn_qkv (Phi-3)
         * whose rows are Q, then K, then V. */
        snprintf(name_buf, sizeof(name_buf), "blk.%d.attn_qkv.weight", l);
        const GGUFTensor *fqkv = gguf_find_tensor(hdr, name_buf);
        if (fqkv) {
            GGUFTensor vq, vk, vv;
            if (!tensor_shape_ok(fqkv, (uint64_t)dim, (uint64_t)q_rows + 2u * (uint64_t)kv_dim) ||
                !fused_rows(&vq, fqkv, 0, q_rows) || !fused_rows(&vk, fqkv, q_rows, kv_dim) ||
                !fused_rows(&vv, fqkv, q_rows + kv_dim, kv_dim))
                return TN_ERR_INVALID_WEIGHTS;
            LOAD_PROJ_T(w->wq, &vq, q_rows, dim, w->wq_type, w->sq);
            LOAD_PROJ_T(w->wk, &vk, kv_dim, dim, w->wk_type, w->sk);
            LOAD_PROJ_T(w->wv, &vv, kv_dim, dim, w->wv_type, w->sv);
        } else {
            LOAD_PROJ(w->wq, "attn_q.weight",      q_rows, dim,    w->wq_type, w->sq);
            LOAD_PROJ(w->wk, "attn_k.weight",      kv_dim, dim,    w->wk_type, w->sk);
            /* Gemma 4 31B's global layers have no attn_v: V is K's
             * projection (qwen3moe_attention.c). */
            if (!gemma4 || gguf_find_tensor(hdr, name_with(name_buf, l, "attn_v.weight")))
                LOAD_PROJ(w->wv, "attn_v.weight",  kv_dim, dim,    w->wv_type, w->sv);
        }
        LOAD_PROJ(w->wo, "attn_output.weight", dim,    q_rows, w->wo_type, w->so);

        /* FFN projections, or the router and routed experts */
        if (moe_layer_is_moe(&gmc, l)) {
            TernaryError re = load_routed_experts(w, hdr, store, l, dim, gmc.num_experts,
                                                  gmc.expert_hidden_dim);
            if (re == TN_OK && gmc.weight_before_ffn)
                re = fused_expert_types_ok(w, l, dim, gmc.expert_hidden_dim);
            if (re == TN_OK && strcmp(hdr->arch, "gpt-oss") == 0)
                re = gpt_oss_layer_extras(w, hdr, store, l, dim, cfg->n_heads, gmc.num_experts,
                                          gmc.expert_hidden_dim);
            if (re == TN_OK && gmc.n_shared_experts > 0)
                re = load_shared_expert_raw(w, hdr, l, dim, gmc.shared_expert_hidden_dim);
            if (re != TN_OK) return re;
            if (strcmp(hdr->arch, "phimoe") == 0) {
                w->bo[l] = f32_exact(hdr, name_with(name_buf, l, "attn_output.bias"), (size_t)dim);
                if (!w->bo[l]) return TN_ERR_INVALID_WEIGHTS;
            }
            if (strcmp(hdr->arch, "qwen2moe") == 0) {   /* the shared expert's gate */
                w->moe_shared_gate[l] = f32_exact(hdr, name_with(name_buf, l,
                                                  "ffn_gate_inp_shexp.weight"), (size_t)dim);
                if (!w->moe_shared_gate[l]) return TN_ERR_INVALID_WEIGHTS;
            }
            if (re == TN_OK && gemma4)
                re = gemma4_moe_layer(w, hdr, store, l, dim, gmc.num_experts,
                                      gmc.expert_hidden_dim);
            if (re != TN_OK) return re;
            if (gemma4) {   /* the dense branch beside the experts */
                LOAD_PROJ(w->w1, "ffn_gate.weight", hidden_dim, dim,        w->w1_type, w->s1);
                LOAD_PROJ(w->w2, "ffn_down.weight", dim,        hidden_dim, w->w2_type, w->s2);
                LOAD_PROJ(w->w3, "ffn_up.weight",   hidden_dim, dim,        w->w3_type, w->s3);
            }
            if (strcmp(hdr->arch, "minimax-m2") == 0) {   /* the selection bias */
                w->moe_probs_b[l] = f32_exact(hdr, name_with(name_buf, l, "exp_probs_b.bias"),
                                              (size_t)gmc.num_experts);
                if (!w->moe_probs_b[l]) return TN_ERR_INVALID_WEIGHTS;
            }
        } else if (arch_gelu_layernorm(hdr->arch)) {
            /* Phi-2, StarCoder2, Falcon: a gateless GELU FFN; w1 is the up
             * projection, w3 stays NULL. Both projections and the attention
             * output have biases, but Falcon's. */
            LOAD_PROJ(w->w1, "ffn_up.weight",   hidden_dim, dim,        w->w1_type, w->s1);
            LOAD_PROJ(w->w2, "ffn_down.weight", dim,        hidden_dim, w->w2_type, w->s2);
            if (strcmp(hdr->arch, "falcon") != 0) {
                w->b1[l] = f32_exact(hdr, name_with(name_buf, l, "ffn_up.bias"),
                                     (size_t)hidden_dim);
                w->b2[l] = f32_exact(hdr, name_with(name_buf, l, "ffn_down.bias"), (size_t)dim);
                w->bo[l] = f32_exact(hdr, name_with(name_buf, l, "attn_output.bias"), (size_t)dim);
                if (!w->b1[l] || !w->b2[l] || !w->bo[l]) return TN_ERR_INVALID_WEIGHTS;
            }
        } else if (!gguf_find_tensor(hdr, name_with(name_buf, l, "ffn_gate.weight"))) {
            /* Phi-3: no ffn_gate; ffn_up holds the gate rows, then the up rows. */
            GGUFTensor vg, vu;
            const GGUFTensor *fup = gguf_find_tensor(hdr, name_with(name_buf, l, "ffn_up.weight"));
            if (!fup) {
                fprintf(stderr, "[gguf_loader] missing tensor 'blk.%d.ffn_gate.weight'\n", l);
                return TN_ERR_INVALID_WEIGHTS;
            }
            if (!tensor_shape_ok(fup, (uint64_t)dim, 2u * (uint64_t)hidden_dim) ||
                !fused_rows(&vg, fup, 0, hidden_dim) || !fused_rows(&vu, fup, hidden_dim, hidden_dim))
                return TN_ERR_INVALID_WEIGHTS;
            LOAD_PROJ_T(w->w1, &vg, hidden_dim, dim, w->w1_type, w->s1);
            LOAD_PROJ_T(w->w3, &vu, hidden_dim, dim, w->w3_type, w->s3);
            LOAD_PROJ(w->w2, "ffn_down.weight", dim, hidden_dim, w->w2_type, w->s2);
        } else {
            LOAD_PROJ(w->w1, "ffn_gate.weight", hidden_dim, dim,        w->w1_type, w->s1);
            LOAD_PROJ(w->w2, "ffn_down.weight", dim,        hidden_dim, w->w2_type, w->s2);
            LOAD_PROJ(w->w3, "ffn_up.weight",   hidden_dim, dim,        w->w3_type, w->s3);
        }

        /* Gemma 4: the per-layer embedding's gate, projection and norm, and
         * the layer's output scale (gemma4.h); with layer 0, the model-wide
         * projection (LOAD_PROJ_T's entry 0). */
        if (w->g4) {
            Gemma4Weights *g = w->g4;
            if (cfg->ple_dim > 0 && l == 0) {
                const GGUFTensor *mp = gguf_find_tensor(hdr, "per_layer_model_proj.weight");
                LOAD_PROJ_T(g->model_proj, mp, cfg->n_layers * cfg->ple_dim, dim,
                            g->model_proj_type, g->model_proj_s);
            }
            if (cfg->ple_dim > 0) {
                LOAD_PROJ(g->gate, "inp_gate.weight", cfg->ple_dim, dim, g->gate_type, g->gate_s);
                LOAD_PROJ(g->proj, "proj.weight", dim, cfg->ple_dim, g->proj_type, g->proj_s);
                g->post_norm[l] = norm_to_f32(hdr, name_with(name_buf, l, "post_norm.weight"),
                                              (size_t)dim, store);
                if (!g->post_norm[l]) return TN_ERR_INVALID_WEIGHTS;
            }
            snprintf(name_buf, sizeof(name_buf), "blk.%d.layer_output_scale.weight", l);
            if (gguf_find_tensor(hdr, name_buf)) {
                g->out_scale[l] = f32_exact(hdr, name_buf, 1);
                if (!g->out_scale[l]) return TN_ERR_INVALID_WEIGHTS;
            }
        }
        if (w->g3n) {
            TernaryError ge = gemma3n_layer_tensors(w, cfg, hdr, store, l);
            if (ge != TN_OK) return ge;
        }

        /* Q/K/V biases (Qwen2/2.5) — optional; 2026-10-19: previously never
         * loaded, so such models produced garbage instead of being refused.
         * A fused attn_qkv's bias (Phi-2) splits as its rows do. */
        snprintf(name_buf, sizeof(name_buf), "blk.%d.attn_qkv.bias", l);
        if (fqkv && gguf_find_tensor(hdr, name_buf)) {
            float *b = norm_to_f32(hdr, name_buf, (size_t)q_rows + 2u * (size_t)kv_dim, store);
            if (!b) return TN_ERR_INVALID_WEIGHTS;
            w->bq[l] = b;
            w->bk[l] = b + q_rows;
            w->bv[l] = b + q_rows + kv_dim;
        } else {
            static const char *const bias_names[3] = { "attn_q.bias", "attn_k.bias", "attn_v.bias" };
            float **dst[3] = { w->bq, w->bk, w->bv };
            const int lens[3] = { q_rows, kv_dim, kv_dim };
            for (int b = 0; b < 3; b++) {
                snprintf(name_buf, sizeof(name_buf), "blk.%d.%s", l, bias_names[b]);
                if (!gguf_find_tensor(hdr, name_buf)) continue;
                dst[b][l] = norm_to_f32(hdr, name_buf, (size_t)lens[b], store);
                if (!dst[b][l]) return TN_ERR_INVALID_WEIGHTS;
            }
        }

        /* BitNet sub-norms (before attn_output / ffn_down) — optional. */
        snprintf(name_buf, sizeof(name_buf), "blk.%d.attn_sub_norm.weight", l);
        if (gguf_find_tensor(hdr, name_buf)) {
            w->rms_attn_sub_norm[l] = norm_to_f32(hdr, name_buf, (size_t)dim, store);
            if (!w->rms_attn_sub_norm[l]) return TN_ERR_INVALID_WEIGHTS;
        }
        snprintf(name_buf, sizeof(name_buf), "blk.%d.ffn_sub_norm.weight", l);
        if (gguf_find_tensor(hdr, name_buf)) {
            w->rms_ffn_sub_norm[l] = norm_to_f32(hdr, name_buf, (size_t)hidden_dim, store);
            if (!w->rms_ffn_sub_norm[l]) return TN_ERR_INVALID_WEIGHTS;
        }
        /* The independent-head-width attention does not apply the attention
         * sub-norm (its Q/K/V biases since 2026-11-20). */
        if (wide_heads && w->rms_attn_sub_norm[l]) {
            fprintf(stderr, "[gguf_loader] %s: attn_sub_norm with a head width (%d) other than "
                            "dim/n_heads is not supported\n", hdr->arch, head_dim);
            return TN_ERR_UNSUPPORTED;
        }

#undef LOAD_PROJ
#undef LOAD_PROJ_T
    }

    /* 3. Final RMS norm; Phi-2's LayerNorm and classifier have biases. */
    w->rms_final_weight = norm_to_f32(hdr, "output_norm.weight", (size_t)dim, store);
    if (!w->rms_final_weight) return TN_ERR_INVALID_WEIGHTS;
    const int phimoe = strcmp(hdr->arch, "phimoe") == 0;
    if (arch_gelu_layernorm(hdr->arch) || phimoe) {
        w->final_norm_b = f32_exact(hdr, "output_norm.bias", (size_t)dim);
        if (!w->final_norm_b) return TN_ERR_INVALID_WEIGHTS;
    }
    if (strcmp(hdr->arch, "phi2") == 0 || phimoe) {
        w->wcls_b = f32_exact(hdr, "output.bias", (size_t)cfg->vocab_size);
        if (!w->wcls_b) return TN_ERR_INVALID_WEIGHTS;
    }

    /* Gemma 3's sliding layers rotate with their own base (rope.freq_base_swa),
     * Gemma 4's over their own head width. */
    if (cfg->swa_window > 0 && cfg->rope_theta_swa > 0.0f) {
        const int swa_hd = gmc.attn_head_dim_swa > 0 ? gmc.attn_head_dim_swa : head_dim;
        float *f = (float *)malloc((size_t)(swa_hd / 2) * sizeof(float));
        if (!f) return TN_ERR_OOM;
        if (store_add(store, f) != 0) { free(f); return TN_ERR_OOM; }
        rope_precompute_freqs(f, swa_hd, cfg->rope_theta_swa);
        w->rope_freq_swa = f;
    }

    /* 4. Output classifier — use output.weight if present; else weight-tie. */
    if (dflash) {
        TernaryError de = dflash_weights_load(w, cfg, hdr, store);
        if (de != TN_OK) return de;
    } else {
        const GGUFTensor *t = gguf_find_tensor(hdr, "output.weight");
        if (t && !tensor_table_ok(t, (uint64_t)dim, (uint64_t)cfg->vocab_size))
            return TN_ERR_INVALID_WEIGHTS;
        if (t) {
            size_t n = (size_t)cfg->vocab_size * (size_t)dim;
            if (classifier_keep_raw(w, cfg, t)) {
                w->wcls = NULL;   /* forward.c dispatches on wcls_raw */
            } else if (t->type == GGUF_TYPE_BF16) {
                w->wcls = (tn_u16 *)t->data; /* zero-copy */
            } else if (t->type == GGUF_TYPE_F32) {
                tn_u16 *buf = (tn_u16 *)malloc(n * sizeof(tn_u16));
                if (!buf) return TN_ERR_OOM;
                const float *src = (const float *)t->data;
                for (size_t i = 0; i < n; i++) {
                    buf[i] = f32_to_bf16_round(src[i]);
                }
                if (store_add(store, buf) != 0) { free(buf); return TN_ERR_OOM; }
                w->wcls = buf;
                release_converted(t);
            } else if (t->type == GGUF_TYPE_F16) {
                tn_u16 *buf = (tn_u16 *)malloc(n * sizeof(tn_u16));
                if (!buf) return TN_ERR_OOM;
                const uint16_t *src = (const uint16_t *)t->data;
                for (size_t i = 0; i < n; i++) {
                    float f = f16_to_f32(src[i]);
                    buf[i] = f32_to_bf16_round(f);
                }
                if (store_add(store, buf) != 0) { free(buf); return TN_ERR_OOM; }
                w->wcls = buf;
                release_converted(t);
            } else {
                /* Quantized types → F32 → BF16 */
                float *ftmp = tensor_decode_f32(t, n, store);
                if (!ftmp) return TN_ERR_INVALID_WEIGHTS;
                tn_u16 *buf = (tn_u16 *)malloc(n * sizeof(tn_u16));
                if (!buf) return TN_ERR_OOM;
                for (size_t i = 0; i < n; i++) {
                    buf[i] = f32_to_bf16_round(ftmp[i]);
                }
                if (store_add(store, buf) != 0) { free(buf); return TN_ERR_OOM; }
                w->wcls = buf;
                release_converted(t);
            }
        } else if (!w->wcls_raw) {
            w->wcls = w->token_embedding_table; /* weight-tied */
        }
    }

    /* 5. Set inference flags. All-I2_S projections (BitNet GGUF) run on the
     * ternary path; a mix of ternary and float projections has no kernel
     * path, so it is refused rather than misdispatched. */
    (void)x8_realize(store);
    {
        int n_tern = 0, n_proj = 0, n_x8 = 0;
        for (int l = 0; l < nl; l++) {
            const int t7[7] = { w->wq_type[l], w->wk_type[l], w->wv_type[l], w->wo_type[l],
                                w->w1_type[l], w->w2_type[l], w->w3_type[l] };
            for (int k = 0; k < 7; k++) {
                n_proj++;
                n_tern += (t7[k] == WEIGHT_TYPE_TERNARY);
                n_x8   += (t7[k] == WEIGHT_TYPE_Q4K_X8);
            }
        }
        /* Names the kernel a Q4_K file runs (the dist smoke test reads it). */
        if (n_x8)
            printf("[GGUF] Q4_K: %d projections repacked for the x8 kernel\n", n_x8);
        if (n_tern && n_tern != n_proj) {
            fprintf(stderr, "[gguf_loader] mixed I2_S and non-ternary projections are not supported\n");
            return TN_ERR_UNSUPPORTED;
        }
        w->layers_are_ternary = (n_tern == n_proj && n_proj > 0);
    }
    if (gmc.is_moe) {
        /* moe_ffn.c dispatches on the per-layer types; these are the first
         * MoE layer's. */
        int l0 = 0;
        while (l0 < nl - 1 && !moe_layer_is_moe(&gmc, l0)) l0++;
        w->expert_w13_quant_type = w->expert_w13_quant_per_layer[l0];
        w->expert_w2_quant_type  = w->expert_w2_quant_per_layer[l0];
        w->has_expert_quant      = true;
    }
    w->wcls_is_ternary    = false;
    w->wcls_scale         = 1.0f;
    /* wq_type/wk_type/.../w3_type were set per-projection by LOAD_PROJ above;
     * sq/sk/.../s3 hold the I2_S tensor scales on the ternary path (0 otherwise);
     * rms_*_sub_norm are set only when the file has them (BitNet). */

    /* 6. Build INT8 / INT4 quantized classifier variants */
    weights_build_classifier_quant(w, cfg);
    if (cfg->pooling == ENC_POOL_RANK) {
        TernaryError re = decoder_rank_load(hdr, store, cfg, w);
        if (re != TN_OK) return re;
    }

    if (gmc.is_moe)
        printf("[GGUF] Weights loaded (%d layers, arch=%s, %d experts/layer, top-%d)\n", nl,
               hdr->arch, gmc.num_experts, gmc.num_experts_per_tok);
    else
        printf("[GGUF] Weights loaded (%d layers, arch=%s)\n", nl, hdr->arch);
    return TN_OK;
}

/* ── Unused-tensor report (2026-11-10) ───────────────────────────────────
 * A tensor the loader never looked up is a part of the model davros does
 * not run (e.g. MTP layers, expert biases).
 * Not a failure: some are harmless; say which, so wrong output is not a
 * mystery. */
#define UNUSED_REPORT_MAX 8
static int g_last_unused;

int weights_gguf_last_unused_count(void) { return g_last_unused; }

static void report_unused_tensors(const GGUFHeader *hdr, const unsigned char *used) {
    int n = 0;
    for (uint64_t i = 0; i < hdr->n_tensors; i++) n += !used[i];
    g_last_unused = n;
    if (n == 0) return;
    fprintf(stderr, "[gguf_loader] warning: %d tensor(s) in this '%s' file are not used by davros:",
            n, hdr->arch);
    int shown = 0;
    for (uint64_t i = 0; i < hdr->n_tensors; i++) {
        if (used[i]) continue;
        if (shown < UNUSED_REPORT_MAX)
            fprintf(stderr, "%s %s", shown ? "," : "", hdr->tensors[i].name);
        shown++;
    }
    if (shown > UNUSED_REPORT_MAX) fprintf(stderr, " (and %d more)", shown - UNUSED_REPORT_MAX);
    fprintf(stderr, "\n");
}

TernaryError weights_heads_from_gguf(TransformerWeights *w, const Config *cfg,
                                     const GGUFHeader *hdr) {
    if (cfg->pooling == ENC_POOL_RANK && !cfg->is_encoder) return decoder_rank_meta(hdr, cfg, w);
    if (!cfg->is_encoder) return TN_OK;
    int n_dec = 0;
    TernaryError e = enc_shape(w, cfg, hdr, &n_dec);
    if (e != TN_OK) return e;
    w->enc->n_layers = 0;   /* no layer is read */
    return n_dec > 0 ? enc_decision_meta(hdr, w->enc) : enc_rank_meta(hdr, w->enc);
}

TernaryError weights_from_gguf(TransformerWeights *w, const Config *cfg,
                                const GGUFHeader *hdr, GGUFWeightStore **store_out) {
    g_last_unused = 0;
    unsigned char *used = (unsigned char *)calloc(hdr->n_tensors ? hdr->n_tensors : 1, 1);
    if (!used) return TN_ERR_OOM;
    g_used = used;
    g_used_hdr = hdr;
    g_load_w = w;
    /* The KV sizer counts this load's weights (5-161) where the free count
     * holds the mapped file's pages and the model is meant to stay
     * resident on the CPU: not on a deferred (--device) load, whose GPU
     * layers' pages no token reads, nor once the mapping pages
     * (mapped_file_resident: --expert-stream, a model past the room). */
    if (!g_r16_defer && kv_strategy_counts_mapped() && mapped_file_resident()) {
        g_released = (size_t *)calloc(hdr->n_tensors ? hdr->n_tensors : 1, sizeof(size_t));
        if (!g_released) {
            free(used);
            g_used = NULL;
            g_used_hdr = NULL;
            g_load_w = NULL;
            return TN_ERR_OOM;
        }
    }
    /* Read by config_from_gguf (into Config), before tracking started. */
    if (cfg->rope_freq_factors) {
        (void)gguf_find_tensor(hdr, "rope_freqs.weight");
        (void)gguf_find_tensor(hdr, "rope_factors_short.weight");
        (void)gguf_find_tensor(hdr, "rope_factors_long.weight");
    }
    TernaryError e = weights_from_gguf_impl(w, cfg, hdr, store_out);
    /* The realize sizes the KV cache as the load's caller will: from this
     * model's Config and MoEConfig (every caller reads the same MoEConfig
     * from hdr before the load). */
    if (e == TN_OK && *store_out) {
        (*store_out)->r16_cfg = *cfg;
        if (moe_config_from_gguf(&(*store_out)->r16_mc, hdr) != TN_OK)
            moe_config_init_dense(&(*store_out)->r16_mc);
    }
    /* The Q8_0 16-row form for every layer, unless the caller defers it
     * (weights_gguf_set_r16_defer). */
    if (e == TN_OK && !g_r16_defer && *store_out) {
        (*store_out)->loading = 1;
        (void)weights_gguf_r16_realize(*store_out, 0, cfg->n_layers);
        (*store_out)->loading = 0;
    }
    if (e == TN_OK && *store_out && (*store_out)->track) {
        (*store_out)->mapped = loader_mapped_bytes(&(*store_out)->r16_mc);
        store_publish(*store_out);
    }
    free(g_released);
    g_released = NULL;
    g_load_w = NULL;
    g_used = NULL;
    g_used_hdr = NULL;
    if (e == TN_OK) report_unused_tensors(hdr, used);
    free(used);
    return e;
}
