/*
 * tests/test_gguf_loader_qwen3moe.c
 *
 * Fast, deterministic loader test for Qwen3-MoE (qwen3moe) GGUF support
 * (fixes issue #32: "missing tensor 'blk.0.ffn_gate.weight'"). Hand-builds
 * a tiny synthetic in-memory GGUFHeader (no real .gguf file, no mmap, no
 * multi-GB download) and exercises config_from_gguf/moe_config_from_gguf/
 * weights_from_gguf directly, then runs one real forward-pass token through
 * the new qwen3moe_attention_forward() path — all under make test's
 * ASan/UBSan build. Real-model golden-output verification against
 * Qwen3-30B-A3B-Q4_K_M.gguf is a separate, non-CI follow-up (see
 * docs/ai/decision-log.md) — GGUFHeader's tensors[]/meta[] are plain
 * fixed-size embedded arrays (see include/core/gguf_reader.h), so this
 * synthetic fixture needs no byte-level GGUF serialization at all.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stddef.h>
#include <math.h>
#include "core/gguf_reader.h"
#include "core/gguf_loader.h"
#include "core/gguf_quant.h"
#include "core/moe_config.h"
#include "core/moe_weights.h"
#include "core/weights.h"
#include "core/run_state.h"
#include "transformer/forward.h"
#include "math/simd_dispatch.h"
#include "threading/thread_pool.h"

#define PASS(name)  printf("[PASS] %s\n", name)
#define FAIL(name, msg) do { printf("[FAIL] %s: %s\n", name, msg); g_failures++; } while(0)

static int g_failures = 0;

/* Tiny synthetic model dims — deliberately small, just large enough to
 * exercise every code path (2 heads, 1 kv head -> GQA, 2 experts -> stride
 * slicing, head_dim=4 independent of dim/n_heads=4 by coincidence here, but
 * the loader/attention code never assumes they're equal). */
#define T_DIM        8
#define T_LAYERS     1
#define T_HEADS      2
#define T_KV_HEADS   1
#define T_HEAD_DIM   4
#define T_HIDDEN     8
#define T_VOCAB      6
#define T_EXPERTS    2
#define T_EXPERTS_PER_TOK 1
#define T_EXP_HID    4

#define T_Q_ROWS  (T_HEADS * T_HEAD_DIM)
#define T_KV_ROWS (T_KV_HEADS * T_HEAD_DIM)

static void add_meta_u32(GGUFHeader *hdr, const char *key, uint32_t val) {
    GGUFMeta *m = &hdr->meta[hdr->n_meta++];
    memset(m, 0, sizeof(*m));
    strncpy(m->key, key, GGUF_MAX_KEY_LEN - 1);
    m->val_type = GGUF_VAL_UINT32;
    m->val.u32 = val;
}

/* Allocates and fills an F32 tensor with `n_elems` floats, registers it in
 * hdr->tensors[], and returns the buffer (caller must free after the test —
 * GGUFHeader.tensors[].data is just a pointer, no ownership semantics of
 * its own, matching the real zero-copy-mmap convention this loader
 * otherwise relies on). Fill pattern: buf[i] = base + i * 0.01f, so
 * different tensors/experts produce distinguishable (non-aliased) values. */
static float *add_f32_tensor(GGUFHeader *hdr, const char *name,
                              uint64_t n_elems, float base,
                              uint64_t dim0, uint64_t dim1) {
    float *buf = (float *)malloc(n_elems * sizeof(float));
    for (uint64_t i = 0; i < n_elems; i++) buf[i] = base + (float)i * 0.01f;

    GGUFTensor *t = &hdr->tensors[hdr->n_tensors++];
    memset(t, 0, sizeof(*t));
    strncpy(t->name, name, GGUF_MAX_KEY_LEN - 1);
    t->type = GGUF_TYPE_F32;
    t->data = buf;
    t->size_bytes = n_elems * sizeof(float);
    if (dim1 > 0) {
        t->n_dims = 2;
        t->dims[0] = dim0;
        t->dims[1] = dim1;
    } else {
        t->n_dims = 1;
        t->dims[0] = dim0;
    }
    return buf;
}

/* Tracks every heap buffer add_f32_tensor() allocated, so the test can free
 * them all at the end regardless of which assertion path returns early. */
#define MAX_BUFS 32
static float *g_bufs[MAX_BUFS];
static int g_nbufs = 0;

static float *tracked_tensor(GGUFHeader *hdr, const char *name,
                              uint64_t n_elems, float base,
                              uint64_t dim0, uint64_t dim1) {
    float *b = add_f32_tensor(hdr, name, n_elems, base, dim0, dim1);
    g_bufs[g_nbufs++] = b;
    return b;
}

static void free_tracked_bufs(void) {
    for (int i = 0; i < g_nbufs; i++) free(g_bufs[i]);
    g_nbufs = 0;
}

static void build_synthetic_header(GGUFHeader *hdr) {
    memset(hdr, 0, sizeof(*hdr));
    hdr->version = 3;
    strncpy(hdr->arch, "qwen3moe", sizeof(hdr->arch) - 1);

    add_meta_u32(hdr, "qwen3moe.embedding_length", T_DIM);
    add_meta_u32(hdr, "qwen3moe.block_count", T_LAYERS);
    add_meta_u32(hdr, "qwen3moe.attention.head_count", T_HEADS);
    add_meta_u32(hdr, "qwen3moe.attention.head_count_kv", T_KV_HEADS);
    add_meta_u32(hdr, "qwen3moe.feed_forward_length", T_HIDDEN);
    add_meta_u32(hdr, "qwen3moe.expert_count", T_EXPERTS);
    add_meta_u32(hdr, "qwen3moe.expert_used_count", T_EXPERTS_PER_TOK);
    add_meta_u32(hdr, "qwen3moe.expert_feed_forward_length", T_EXP_HID);
    add_meta_u32(hdr, "qwen3moe.attention.key_length", T_HEAD_DIM);

    /* token_embd.weight / output.weight: dims[0]=innermost=dim, dims[1]=vocab
     * — vocab_size is derived from this tensor's dims[1] since no explicit
     * qwen3moe.vocab_size meta key is set here (matches config_from_gguf's
     * documented fallback path). */
    tracked_tensor(hdr, "token_embd.weight", (uint64_t)T_VOCAB * T_DIM, 0.1f, T_DIM, T_VOCAB);
    tracked_tensor(hdr, "output.weight",     (uint64_t)T_VOCAB * T_DIM, 0.2f, T_DIM, T_VOCAB);
    tracked_tensor(hdr, "output_norm.weight", T_DIM, 1.0f, T_DIM, 0);

    tracked_tensor(hdr, "blk.0.attn_norm.weight", T_DIM, 1.0f, T_DIM, 0);
    tracked_tensor(hdr, "blk.0.ffn_norm.weight",  T_DIM, 1.0f, T_DIM, 0);
    tracked_tensor(hdr, "blk.0.attn_q_norm.weight", T_HEAD_DIM, 1.0f, T_HEAD_DIM, 0);
    tracked_tensor(hdr, "blk.0.attn_k_norm.weight", T_HEAD_DIM, 1.0f, T_HEAD_DIM, 0);

    tracked_tensor(hdr, "blk.0.attn_q.weight", (uint64_t)T_Q_ROWS  * T_DIM, 0.05f, T_DIM, T_Q_ROWS);
    tracked_tensor(hdr, "blk.0.attn_k.weight", (uint64_t)T_KV_ROWS * T_DIM, 0.05f, T_DIM, T_KV_ROWS);
    tracked_tensor(hdr, "blk.0.attn_v.weight", (uint64_t)T_KV_ROWS * T_DIM, 0.05f, T_DIM, T_KV_ROWS);
    tracked_tensor(hdr, "blk.0.attn_output.weight", (uint64_t)T_DIM * T_Q_ROWS, 0.05f, T_Q_ROWS, T_DIM);

    /* Router: dim -> num_experts, must be F32 (checked by the loader). */
    tracked_tensor(hdr, "blk.0.ffn_gate_inp.weight", (uint64_t)T_DIM * T_EXPERTS, 0.1f, T_DIM, T_EXPERTS);

    /* Stacked expert tensors: base + e-dependent-looking values via the
     * shared fill pattern already gives distinguishable per-expert regions
     * because each is a contiguous slice of one bigger tensor (stride =
     * exp_hid*dim floats per expert, exactly what the loader's stride-slice
     * arithmetic must reproduce). */
    tracked_tensor(hdr, "blk.0.ffn_gate_exps.weight",
                   (uint64_t)T_EXPERTS * T_EXP_HID * T_DIM, 1.0f, T_DIM, (uint64_t)T_EXP_HID * T_EXPERTS);
    tracked_tensor(hdr, "blk.0.ffn_up_exps.weight",
                   (uint64_t)T_EXPERTS * T_EXP_HID * T_DIM, 2.0f, T_DIM, (uint64_t)T_EXP_HID * T_EXPERTS);
    tracked_tensor(hdr, "blk.0.ffn_down_exps.weight",
                   (uint64_t)T_EXPERTS * T_EXP_HID * T_DIM, 3.0f, T_EXP_HID, (uint64_t)T_DIM * T_EXPERTS);
}

/* ── Q4_K expert-tensor fixture ──────────────────────────────────────────
 * Everything above builds expert tensors as F32, which never exercises
 * moe_ffn_forward()'s batched Q4_K path (moe_ffn.c: w->expert_w13_quant_type
 * == GGUF_TYPE_Q4_K) — the exact path a real Q4_K_M-quantized GGUF (the
 * only format anyone reports loading in practice, e.g. GitHub issue #32)
 * takes. That path had zero test coverage before this. Reuses the Q4_K
 * super-block encoder from test_q4k_matmul.c (own copy — tests don't share
 * translation units). */
#define TQ4K_SUPER 256
#define TQ4K_NSUB  8
#define TQ4K_BYTES 144

static uint16_t tq4k_f32_to_fp16(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    uint32_t sign  = (u >> 16) & 0x8000;
    uint32_t exp   = ((u >> 23) & 0xFF);
    uint32_t mant  = u & 0x7FFFFF;
    if (exp >= 143) return (uint16_t)(sign | 0x7BFF);
    if (exp <= 102) return (uint16_t)sign;
    return (uint16_t)(sign | ((exp - 112) << 10) | (mant >> 13));
}

static void tq4k_pack_scales(uint8_t *sc12, const uint8_t *sc, const uint8_t *mn) {
    for (int i = 0; i < 4; i++) {
        sc12[i]     = (uint8_t)((sc[i] & 0x3F) | (((sc[i + 4] >> 4) & 0x3) << 6));
        sc12[i + 4] = (uint8_t)((mn[i] & 0x3F) | (((mn[i + 4] >> 4) & 0x3) << 6));
    }
    for (int k = 0; k < 4; k++) {
        sc12[k + 8] = (uint8_t)((sc[k + 4] & 0xF) | ((mn[k + 4] & 0xF) << 4));
    }
}

/* Fills one valid (if arbitrary) 144-byte Q4_K super-block. Values don't
 * need to be numerically meaningful — this test is about crash/ASan
 * safety of the batched dispatch path, not output correctness (that's
 * test_q4k_matmul.c's job for the kernel itself). */
static void tq4k_make_block(uint8_t *blk, int seed) {
    float d    = 0.01f + (float)(seed % 11) * 0.011f;
    float dmin = 0.002f + (float)(seed % 7) * 0.003f;
    uint16_t d_h    = tq4k_f32_to_fp16(d);
    uint16_t dmin_h = tq4k_f32_to_fp16(dmin);
    memcpy(blk,     &d_h,    2);
    memcpy(blk + 2, &dmin_h, 2);

    uint8_t sc[TQ4K_NSUB], mn[TQ4K_NSUB];
    for (int j = 0; j < TQ4K_NSUB; j++) {
        sc[j] = (uint8_t)((seed * 7 + j * 5) % 64);
        mn[j] = (uint8_t)((seed * 3 + j * 11) % 64);
    }
    tq4k_pack_scales(blk + 4, sc, mn);

    uint8_t *qs = blk + 16;
    for (int i = 0; i < 128; i++) {
        int lo = (i * 5 + seed) & 0xF;
        int hi = (i * 7 + seed + 3) & 0xF;
        qs[i] = (uint8_t)(lo | (hi << 4));
    }
}

/* Builds one Q4_K-quantized "stacked experts" tensor: num_experts back-to-
 * back slices, each `rows` rows of `n_blocks_per_row` super-blocks —
 * exactly the row-major-per-expert layout weights_from_gguf_qwen3moe()'s
 * stride-slicing assumes (see gguf_loader.c: g_stride/u_stride/d_stride via
 * quant_bytes_for_elems(GGUF_TYPE_Q4_K, exp_hid*dim)). */
static uint8_t *tq4k_add_expert_tensor(GGUFHeader *hdr, const char *name,
                                        int num_experts, int rows,
                                        int n_blocks_per_row) {
    size_t row_bytes    = (size_t)n_blocks_per_row * TQ4K_BYTES;
    size_t expert_bytes = row_bytes * (size_t)rows;
    size_t total_bytes  = expert_bytes * (size_t)num_experts;

    uint8_t *buf = (uint8_t *)malloc(total_bytes);
    int seed = 1;
    for (size_t off = 0; off < total_bytes; off += TQ4K_BYTES) {
        tq4k_make_block(buf + off, seed++);
    }

    GGUFTensor *t = &hdr->tensors[hdr->n_tensors++];
    memset(t, 0, sizeof(*t));
    strncpy(t->name, name, GGUF_MAX_KEY_LEN - 1);
    t->type = GGUF_TYPE_Q4_K;
    t->data = buf;
    t->size_bytes = total_bytes;
    t->n_dims = 2;
    t->dims[0] = (uint64_t)(n_blocks_per_row * TQ4K_SUPER);
    t->dims[1] = (uint64_t)(rows * num_experts);
    return buf;
}

#define TQ_DIM        512
#define TQ_LAYERS     1
#define TQ_HEADS      4
#define TQ_KV_HEADS   2
#define TQ_HEAD_DIM   32
#define TQ_VOCAB      6
#define TQ_EXPERTS    128
#define TQ_EXPERTS_PER_TOK 8
#define TQ_EXP_HID    256

#define TQ_Q_ROWS  (TQ_HEADS    * TQ_HEAD_DIM)
#define TQ_KV_ROWS (TQ_KV_HEADS * TQ_HEAD_DIM)

static void build_synthetic_header_q4k_experts(GGUFHeader *hdr, uint8_t **out_bufs, int *out_n) {
    memset(hdr, 0, sizeof(*hdr));
    hdr->version = 3;
    strncpy(hdr->arch, "qwen3moe", sizeof(hdr->arch) - 1);

    add_meta_u32(hdr, "qwen3moe.embedding_length", TQ_DIM);
    add_meta_u32(hdr, "qwen3moe.block_count", TQ_LAYERS);
    add_meta_u32(hdr, "qwen3moe.attention.head_count", TQ_HEADS);
    add_meta_u32(hdr, "qwen3moe.attention.head_count_kv", TQ_KV_HEADS);
    add_meta_u32(hdr, "qwen3moe.feed_forward_length", TQ_DIM);
    add_meta_u32(hdr, "qwen3moe.expert_count", TQ_EXPERTS);
    add_meta_u32(hdr, "qwen3moe.expert_used_count", TQ_EXPERTS_PER_TOK);
    add_meta_u32(hdr, "qwen3moe.expert_feed_forward_length", TQ_EXP_HID);
    add_meta_u32(hdr, "qwen3moe.attention.key_length", TQ_HEAD_DIM);

    tracked_tensor(hdr, "token_embd.weight", (uint64_t)TQ_VOCAB * TQ_DIM, 0.1f, TQ_DIM, TQ_VOCAB);
    tracked_tensor(hdr, "output.weight",     (uint64_t)TQ_VOCAB * TQ_DIM, 0.2f, TQ_DIM, TQ_VOCAB);
    tracked_tensor(hdr, "output_norm.weight", TQ_DIM, 1.0f, TQ_DIM, 0);

    tracked_tensor(hdr, "blk.0.attn_norm.weight", TQ_DIM, 1.0f, TQ_DIM, 0);
    tracked_tensor(hdr, "blk.0.ffn_norm.weight",  TQ_DIM, 1.0f, TQ_DIM, 0);
    tracked_tensor(hdr, "blk.0.attn_q_norm.weight", TQ_HEAD_DIM, 1.0f, TQ_HEAD_DIM, 0);
    tracked_tensor(hdr, "blk.0.attn_k_norm.weight", TQ_HEAD_DIM, 1.0f, TQ_HEAD_DIM, 0);

    tracked_tensor(hdr, "blk.0.attn_k.weight", (uint64_t)TQ_KV_ROWS * TQ_DIM, 0.05f, TQ_DIM, TQ_KV_ROWS);
    tracked_tensor(hdr, "blk.0.attn_v.weight", (uint64_t)TQ_KV_ROWS * TQ_DIM, 0.05f, TQ_DIM, TQ_KV_ROWS);
    tracked_tensor(hdr, "blk.0.attn_output.weight", (uint64_t)TQ_DIM * TQ_Q_ROWS, 0.05f, TQ_Q_ROWS, TQ_DIM);

    tracked_tensor(hdr, "blk.0.ffn_gate_inp.weight", (uint64_t)TQ_DIM * TQ_EXPERTS, 0.1f, TQ_DIM, TQ_EXPERTS);

    int n = 0;
    /* A Q4_K attention projection (Qwen3-30B-A3B's Q4_K_M has Q4_K Q/K/O
     * and Q6_K V), as one "expert" of q_rows rows: the loader keeps it
     * zero-copy in its file type. out_bufs[0]. */
    out_bufs[n++] = tq4k_add_expert_tensor(hdr, "blk.0.attn_q.weight", 1, TQ_Q_ROWS,
                                           TQ_DIM / TQ4K_SUPER);

    /* Real Q4_K expert tensors — the untested path. gate/up: expert_hdim
     * rows x (dim/256) blocks/row. down: dim rows x (expert_hdim/256)
     * blocks/row. Both total exp_hid*dim/256 blocks per expert, matching
     * quant_bytes_for_elems()'s stride formula in gguf_loader.c. */
    out_bufs[n++] = tq4k_add_expert_tensor(hdr, "blk.0.ffn_gate_exps.weight",
                                            TQ_EXPERTS, TQ_EXP_HID, TQ_DIM / TQ4K_SUPER);
    out_bufs[n++] = tq4k_add_expert_tensor(hdr, "blk.0.ffn_up_exps.weight",
                                            TQ_EXPERTS, TQ_EXP_HID, TQ_DIM / TQ4K_SUPER);
    out_bufs[n++] = tq4k_add_expert_tensor(hdr, "blk.0.ffn_down_exps.weight",
                                            TQ_EXPERTS, TQ_DIM, TQ_EXP_HID / TQ4K_SUPER);
    *out_n = n;
}

static void test_moe_ffn_q4k_batched_path(void) {
    GGUFHeader *hdr = (GGUFHeader *)malloc(sizeof(GGUFHeader));
    uint8_t *q4k_bufs[8];
    int n_q4k_bufs = 0;
    build_synthetic_header_q4k_experts(hdr, q4k_bufs, &n_q4k_bufs);

    Config cfg;
    MoEConfig mc;
    TransformerWeights w;
    GGUFWeightStore *store = NULL;
    RunState s;
    int rs_alloc_ok = 0, qwen3moe_rs_alloc_ok = 0, w_alloc_ok = 0, moe_alloc_ok = 0;
    ThreadPool *tp = NULL;

    if (config_from_gguf(&cfg, hdr) != TN_OK) { FAIL("moe_ffn_q4k_batched", "config_from_gguf failed"); goto cleanup; }
    if (moe_config_from_gguf(&mc, hdr) != TN_OK) { FAIL("moe_ffn_q4k_batched", "moe_config_from_gguf failed"); goto cleanup; }
    if (mc.num_experts != TQ_EXPERTS || mc.num_experts_per_tok != TQ_EXPERTS_PER_TOK) {
        FAIL("moe_ffn_q4k_batched", "MoEConfig expert counts mismatch"); goto cleanup;
    }

    memset(&w, 0, sizeof(w));
    if (weights_alloc_pointers(&w, &cfg) != TN_OK) { FAIL("moe_ffn_q4k_batched", "weights_alloc_pointers failed"); goto cleanup; }
    w_alloc_ok = 1;
    if (moe_weights_alloc(&w, &cfg, &mc) != TN_OK) { FAIL("moe_ffn_q4k_batched", "moe_weights_alloc failed"); goto cleanup; }
    moe_alloc_ok = 1;
    if (weights_from_gguf(&w, &cfg, hdr, &store) != TN_OK) { FAIL("moe_ffn_q4k_batched", "weights_from_gguf failed"); goto cleanup; }

    if (w.expert_w13_quant_type != GGUF_TYPE_Q4_K) {
        FAIL("moe_ffn_q4k_batched", "expert_w13_quant_type != Q4_K -- fixture didn't hit the batched path"); goto cleanup;
    }
    /* 2026-11-29: the attention projections were dequantized to F32 (8x
     * the bytes read per token for Q4_K). */
    if (w.wq_type[0] != WEIGHT_TYPE_Q4K || w.wq[0] != (tn_i8 *)q4k_bufs[0]) {
        FAIL("moe_ffn_q4k_batched", "the Q4_K attn_q was not kept zero-copy as Q4_K"); goto cleanup;
    }

    cfg.seq_len = 16;
    if (run_state_alloc_ex(&s, &cfg, cfg.seq_len, mc.has_qk_norm) != TN_OK) {
        FAIL("moe_ffn_q4k_batched", "run_state_alloc_ex failed"); goto cleanup;
    }
    rs_alloc_ok = 1;
    if (qwen3moe_run_state_alloc(&s, &cfg, &mc, cfg.seq_len) != TN_OK) {
        FAIL("moe_ffn_q4k_batched", "qwen3moe_run_state_alloc failed"); goto cleanup;
    }
    qwen3moe_rs_alloc_ok = 1;

    /* Real usage always runs the batched Q4K matmul through a real
     * ThreadPool (main.c: 9 active threads in the reported crash) —
     * matmul_q4k_batch_task then executes via threadpool_dispatch's
     * chunked start/end ranges rather than the single-shot [0,k*d) call
     * a NULL tp takes, so a race or chunking bug wouldn't show with
     * tp=NULL. */
    tp = threadpool_create(8);

    /* Several tokens/positions, to also exercise the KV-cache write path
     * (mapped_pos, sliding window bookkeeping) across more than pos=0. */
    for (int pos = 0; pos < 4; pos++) {
        float *logits = transformer_forward(pos % TQ_VOCAB, pos, &cfg, &w, &s, &mc, tp);
        if (!logits) { FAIL("moe_ffn_q4k_batched", "transformer_forward returned NULL"); goto cleanup; }
        for (int i = 0; i < cfg.vocab_size; i++) {
            if (!isfinite(logits[i])) {
                FAIL("moe_ffn_q4k_batched", "logits contain non-finite value"); goto cleanup;
            }
        }
    }
    PASS("moe_ffn_q4k_batched_path");

cleanup:
    if (tp) threadpool_destroy(tp);
    if (qwen3moe_rs_alloc_ok) qwen3moe_run_state_free(&s, &cfg);
    if (rs_alloc_ok) run_state_free(&s);
    if (store) weights_free_gguf(store);
    if (moe_alloc_ok) moe_weights_free(&w, &mc);
    if (w_alloc_ok) weights_free_pointers(&w);
    free_tracked_bufs();
    for (int i = 0; i < n_q4k_bufs; i++) free(q4k_bufs[i]);
    free(hdr);
}

static void test_config_and_moe_config(void) {
    GGUFHeader *hdr = (GGUFHeader *)malloc(sizeof(GGUFHeader));
    build_synthetic_header(hdr);

    Config cfg;
    if (config_from_gguf(&cfg, hdr) != TN_OK) {
        FAIL("config_and_moe_config", "config_from_gguf failed"); goto done;
    }
    if (cfg.dim != T_DIM || cfg.n_layers != T_LAYERS || cfg.n_heads != T_HEADS ||
        cfg.n_kv_heads != T_KV_HEADS || cfg.vocab_size != T_VOCAB) {
        FAIL("config_and_moe_config", "Config fields mismatch"); goto done;
    }

    MoEConfig mc;
    if (moe_config_from_gguf(&mc, hdr) != TN_OK) {
        FAIL("config_and_moe_config", "moe_config_from_gguf failed"); goto done;
    }
    if (!mc.is_moe || mc.has_mla != 0 || mc.has_qk_norm != 1 ||
        mc.n_shared_experts != 0 || mc.first_k_dense_replace != 0 ||
        mc.num_experts != T_EXPERTS || mc.num_experts_per_tok != T_EXPERTS_PER_TOK ||
        mc.expert_hidden_dim != T_EXP_HID || mc.attn_head_dim != T_HEAD_DIM) {
        FAIL("config_and_moe_config", "MoEConfig fields mismatch"); goto done;
    }
    PASS("config_and_moe_config");

done:
    free_tracked_bufs();
    free(hdr);
}

static void test_weights_from_gguf_and_expert_stride(void) {
    GGUFHeader *hdr = (GGUFHeader *)malloc(sizeof(GGUFHeader));
    build_synthetic_header(hdr);

    Config cfg;
    MoEConfig mc;
    TransformerWeights w;
    GGUFWeightStore *store = NULL;

    if (config_from_gguf(&cfg, hdr) != TN_OK) { FAIL("weights_from_gguf", "config_from_gguf failed"); goto done_hdr; }
    if (moe_config_from_gguf(&mc, hdr) != TN_OK) { FAIL("weights_from_gguf", "moe_config_from_gguf failed"); goto done_hdr; }

    memset(&w, 0, sizeof(w));
    if (weights_alloc_pointers(&w, &cfg) != TN_OK) { FAIL("weights_from_gguf", "weights_alloc_pointers failed"); goto done_hdr; }
    if (moe_weights_alloc(&w, &cfg, &mc) != TN_OK) { FAIL("weights_from_gguf", "moe_weights_alloc failed"); goto done_w; }

    if (weights_from_gguf(&w, &cfg, hdr, &store) != TN_OK) {
        FAIL("weights_from_gguf", "weights_from_gguf returned non-TN_OK"); goto done_moe;
    }

    if (!w.qwen3moe_attn_q_norm || !w.qwen3moe_attn_k_norm) {
        FAIL("weights_from_gguf", "expected qwen3moe_attn_q_norm/k_norm arrays to be allocated"); goto done_store;
    }
    if (!w.qwen3moe_attn_q_norm[0] || !w.qwen3moe_attn_k_norm[0]) {
        FAIL("weights_from_gguf", "qwen3moe_attn_q_norm/k_norm[0] is NULL"); goto done_store;
    }
    if (!w.moe_gate_w[0]) {
        FAIL("weights_from_gguf", "moe_gate_w[0] is NULL"); goto done_store;
    }
    if (!w.moe_w1[0][0] || !w.moe_w1[0][1]) {
        FAIL("weights_from_gguf", "moe_w1[0][0 or 1] is NULL"); goto done_store;
    }
    /* Per-expert stride correctness: expert 0 and expert 1 must be distinct
     * offsets into the stacked tensor, not aliasing the same base pointer
     * (the exact bug class this stride-slicing scheme is prone to). */
    if (w.moe_w1[0][0] == w.moe_w1[0][1]) {
        FAIL("weights_from_gguf", "moe_w1[0][0] aliases moe_w1[0][1] (stride bug)"); goto done_store;
    }
    ptrdiff_t stride_bytes = (const tn_i8 *)w.moe_w1[0][1] - (const tn_i8 *)w.moe_w1[0][0];
    ptrdiff_t expected_stride = (ptrdiff_t)((size_t)T_EXP_HID * T_DIM * sizeof(float));
    if (stride_bytes != expected_stride) {
        FAIL("weights_from_gguf", "expert stride does not match expert_hidden_dim*dim*sizeof(float)");
        goto done_store;
    }
    PASS("weights_from_gguf_and_expert_stride");

done_store:
    weights_free_gguf(store);
done_moe:
    moe_weights_free(&w, &mc);
done_w:
    weights_free_pointers(&w);
done_hdr:
    free_tracked_bufs();
    free(hdr);
}

static void test_end_to_end_forward_pass(void) {
    GGUFHeader *hdr = (GGUFHeader *)malloc(sizeof(GGUFHeader));
    build_synthetic_header(hdr);

    Config cfg;
    MoEConfig mc;
    TransformerWeights w;
    GGUFWeightStore *store = NULL;
    RunState s;
    int rs_alloc_ok = 0, qwen3moe_rs_alloc_ok = 0, w_alloc_ok = 0, moe_alloc_ok = 0;

    if (config_from_gguf(&cfg, hdr) != TN_OK) { FAIL("end_to_end_forward", "config_from_gguf failed"); goto cleanup; }
    if (moe_config_from_gguf(&mc, hdr) != TN_OK) { FAIL("end_to_end_forward", "moe_config_from_gguf failed"); goto cleanup; }

    memset(&w, 0, sizeof(w));
    if (weights_alloc_pointers(&w, &cfg) != TN_OK) { FAIL("end_to_end_forward", "weights_alloc_pointers failed"); goto cleanup; }
    w_alloc_ok = 1;
    if (moe_weights_alloc(&w, &cfg, &mc) != TN_OK) { FAIL("end_to_end_forward", "moe_weights_alloc failed"); goto cleanup; }
    moe_alloc_ok = 1;
    if (weights_from_gguf(&w, &cfg, hdr, &store) != TN_OK) { FAIL("end_to_end_forward", "weights_from_gguf failed"); goto cleanup; }

    cfg.seq_len = 16; /* small context, plenty for a 1-token forward pass */
    if (run_state_alloc_ex(&s, &cfg, cfg.seq_len, mc.has_qk_norm) != TN_OK) {
        FAIL("end_to_end_forward", "run_state_alloc_ex failed"); goto cleanup;
    }
    rs_alloc_ok = 1;
    if (qwen3moe_run_state_alloc(&s, &cfg, &mc, cfg.seq_len) != TN_OK) {
        FAIL("end_to_end_forward", "qwen3moe_run_state_alloc failed"); goto cleanup;
    }
    qwen3moe_rs_alloc_ok = 1;

    float *logits = transformer_forward(0 /* token */, 0 /* pos */, &cfg, &w, &s, &mc, NULL /* tp */);
    if (!logits) { FAIL("end_to_end_forward", "transformer_forward returned NULL"); goto cleanup; }

    for (int i = 0; i < cfg.vocab_size; i++) {
        if (!isfinite(logits[i])) {
            FAIL("end_to_end_forward", "logits contain non-finite value"); goto cleanup;
        }
    }
    PASS("end_to_end_forward");

cleanup:
    if (qwen3moe_rs_alloc_ok) qwen3moe_run_state_free(&s, &cfg);
    if (rs_alloc_ok) run_state_free(&s);
    if (store) weights_free_gguf(store);
    if (moe_alloc_ok) moe_weights_free(&w, &mc);
    if (w_alloc_ok) weights_free_pointers(&w);
    free_tracked_bufs();
    free(hdr);
}

/* ── Non-fused expert types (2026-11-10) ─────────────────────────────────
 * Expert types without a fused kernel go through dequant_expert_weight(),
 * which read Q4_1, Q8_1, Q8_K and most IQ types as raw F32. Build the F32
 * fixture, re-encode its expert tensors as Q4_1, write the decoded values
 * back into an F32 twin, and require identical logits from both. */
static void encode_q4_1(uint8_t *dst, const float *x, size_t n) {
    for (size_t b = 0; b < n / 32; b++) {
        const float *v = x + b * 32;
        float lo = v[0], hi = v[0];
        for (int i = 1; i < 32; i++) { if (v[i] < lo) lo = v[i]; if (v[i] > hi) hi = v[i]; }
        float d = (hi - lo) / 15.0f;
        uint16_t dh = tq4k_f32_to_fp16(d), mh = tq4k_f32_to_fp16(lo);
        uint8_t *blk = dst + b * 20;
        memcpy(blk, &dh, 2);
        memcpy(blk + 2, &mh, 2);
        for (int i = 0; i < 16; i++) {
            int q0 = d > 0 ? (int)((v[i] - lo) / d + 0.5f) : 0;
            int q1 = d > 0 ? (int)((v[i + 16] - lo) / d + 0.5f) : 0;
            if (q0 > 15) q0 = 15;
            if (q1 > 15) q1 = 15;
            blk[4 + i] = (uint8_t)(q0 | (q1 << 4));
        }
    }
}

/* >0: after loading, set the model-wide gate/up expert type to this value
 * (what a file whose first MoE layer has another type produces). */
static int g_force_w13_model_type = 0;

static float *run_logits(GGUFHeader *hdr, float *out, int *ok) {
    Config cfg; MoEConfig mc; TransformerWeights w; GGUFWeightStore *store = NULL; RunState s;
    *ok = 0;
    memset(&w, 0, sizeof(w));
    if (config_from_gguf(&cfg, hdr) != TN_OK || moe_config_from_gguf(&mc, hdr) != TN_OK) return NULL;
    if (weights_alloc_pointers(&w, &cfg) != TN_OK) return NULL;
    if (moe_weights_alloc(&w, &cfg, &mc) == TN_OK &&
        weights_from_gguf(&w, &cfg, hdr, &store) == TN_OK) {
        if (g_force_w13_model_type) w.expert_w13_quant_type = g_force_w13_model_type;
        cfg.seq_len = 8;
        if (run_state_alloc_ex(&s, &cfg, cfg.seq_len, mc.has_qk_norm) == TN_OK) {
            if (qwen3moe_run_state_alloc(&s, &cfg, &mc, cfg.seq_len) == TN_OK) {
                float *lg = NULL;
                for (int pos = 0; pos < 3; pos++) lg = transformer_forward(pos + 1, pos, &cfg, &w, &s, &mc, NULL);
                if (lg) { memcpy(out, lg, sizeof(float) * T_VOCAB); *ok = 1; }
                qwen3moe_run_state_free(&s, &cfg);
            }
            run_state_free(&s);
        }
    }
    if (store) weights_free_gguf(store);
    moe_weights_free(&w, &mc);
    weights_free_pointers(&w);
    return out;
}

static void test_q4_1_experts_match_f32(void) {
    static const char *const names[3] = { "blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight",
                                          "blk.0.ffn_down_exps.weight" };
    const size_t n = (size_t)T_EXPERTS * T_EXP_HID * T_DIM;
    GGUFHeader *hdr = (GGUFHeader *)malloc(sizeof(GGUFHeader));
    build_synthetic_header(hdr);
    uint8_t *q[3];
    for (int k = 0; k < 3; k++) {
        GGUFTensor *t = NULL;
        for (uint64_t i = 0; i < hdr->n_tensors; i++)
            if (strcmp(hdr->tensors[i].name, names[k]) == 0) t = &hdr->tensors[i];
        float *f = (float *)t->data;
        for (size_t i = 0; i < n; i++) f[i] = 0.3f * sinf((float)i * 0.7f + (float)k); /* varied values */
        q[k] = (uint8_t *)malloc(n / 32 * 20);
        encode_q4_1(q[k], f, n);
        gguf_dequant_q4_1(f, q[k], n);   /* the F32 twin holds exactly what Q4_1 decodes to */
    }
    float ref[T_VOCAB], got[T_VOCAB];
    int ok_ref, ok_got;
    run_logits(hdr, ref, &ok_ref);
    for (int k = 0; k < 3; k++) {
        for (uint64_t i = 0; i < hdr->n_tensors; i++) {
            GGUFTensor *t = &hdr->tensors[i];
            if (strcmp(t->name, names[k]) != 0) continue;
            t->type = GGUF_TYPE_Q4_1;
            t->data = q[k];
            t->size_bytes = n / 32 * 20;
        }
    }
    run_logits(hdr, got, &ok_got);
    float maxd = 0.0f;
    for (int i = 0; i < T_VOCAB; i++) {   /* !(d <= maxd): a NaN counts as a mismatch */
        float d = fabsf(ref[i] - got[i]);
        if (!(d <= maxd)) maxd = isfinite(d) ? d : INFINITY;
    }
    if (!ok_ref || !ok_got) FAIL("q4_1_experts_match_f32", "forward pass did not run");
    else if (maxd > 1e-4f) FAIL("q4_1_experts_match_f32", "Q4_1 experts give different logits than their F32 decode");
    else PASS("q4_1_experts_match_f32");

    /* Same layer, but the model-wide type says Q4_K (a file whose first MoE
     * layer is Q4_K): the layer must still decode as Q4_1. moe_ffn.c's
     * batched branch used the model-wide type and ran the Q4_K kernel. */
    g_force_w13_model_type = GGUF_TYPE_Q4_K;
    run_logits(hdr, got, &ok_got);
    g_force_w13_model_type = 0;
    maxd = 0.0f;
    for (int i = 0; i < T_VOCAB; i++) {
        float d = fabsf(ref[i] - got[i]);
        if (!(d <= maxd)) maxd = isfinite(d) ? d : INFINITY;
    }
    if (!ok_got || maxd > 1e-4f)
        FAIL("expert_type_per_layer", "a Q4_1 layer was decoded with the model-wide Q4_K type");
    else PASS("expert_type_per_layer");
    for (int k = 0; k < 3; k++) free(q[k]);
    free_tracked_bufs();
    free(hdr);
}

static void test_undecodable_expert_type_refused(void) {
    GGUFHeader *hdr = (GGUFHeader *)malloc(sizeof(GGUFHeader));
    build_synthetic_header(hdr);
    for (uint64_t i = 0; i < hdr->n_tensors; i++)
        if (strcmp(hdr->tensors[i].name, "blk.0.ffn_up_exps.weight") == 0)
            hdr->tensors[i].type = GGUF_TYPE_I2_S;   /* no expert decoder for I2_S */
    float out[T_VOCAB];
    int ok;
    run_logits(hdr, out, &ok);
    if (ok) FAIL("undecodable_expert_type_refused", "I2_S expert tensor was accepted");
    else PASS("undecodable_expert_type_refused");
    free_tracked_bufs();
    free(hdr);
}

/* The forward pass reads expert_count x dim router floats; a router with
 * fewer rows (only its type was checked) was read past its end. */
static void test_short_router_refused(void) {
    GGUFHeader *hdr = (GGUFHeader *)malloc(sizeof(GGUFHeader));
    build_synthetic_header(hdr);
    for (uint64_t i = 0; i < hdr->n_tensors; i++)
        if (strcmp(hdr->tensors[i].name, "blk.0.ffn_gate_inp.weight") == 0)
            hdr->tensors[i].dims[1] = T_EXPERTS - 1;
    float out[T_VOCAB];
    int ok;
    run_logits(hdr, out, &ok);
    if (ok) FAIL("short_router_refused", "a router with fewer rows than experts was accepted");
    else PASS("short_router_refused");
    free_tracked_bufs();
    free(hdr);
}

/* Re-encodes one expert tensor of the fixture as Q4_1 and writes the decoded
 * values back into its F32 buffer; returns the Q4_1 bytes (caller frees). */
static uint8_t *expert_to_q4_1(GGUFHeader *hdr, const char *name, float *f32_twin_out[1]) {
    const size_t n = (size_t)T_EXPERTS * T_EXP_HID * T_DIM;
    GGUFTensor *t = NULL;
    for (uint64_t i = 0; i < hdr->n_tensors; i++)
        if (strcmp(hdr->tensors[i].name, name) == 0) t = &hdr->tensors[i];
    float *f = (float *)t->data;
    for (size_t i = 0; i < n; i++) f[i] = 0.3f * sinf((float)i * 0.3f);
    uint8_t *q = (uint8_t *)malloc(n / 32 * 20);
    encode_q4_1(q, f, n);
    gguf_dequant_q4_1(f, q, n);
    f32_twin_out[0] = f;
    return q;
}

static void point_at(GGUFHeader *hdr, const char *name, int type, const void *data, size_t bytes) {
    for (uint64_t i = 0; i < hdr->n_tensors; i++) {
        GGUFTensor *t = &hdr->tensors[i];
        if (strcmp(t->name, name) != 0) continue;
        t->type = (GGUFType)type;
        t->data = data;
        t->size_bytes = bytes;
    }
}

/* moe_ffn.c decodes a layer's up experts with the gate experts' type. A file
 * with gate F32 and up Q4_1 decoded up as F32 (wrong values, and the last
 * expert read 4/0.625 = 6.4x past its slice): refused at load. */
static void test_gate_up_type_mismatch_refused(void) {
    const size_t n = (size_t)T_EXPERTS * T_EXP_HID * T_DIM;
    GGUFHeader *hdr = (GGUFHeader *)malloc(sizeof(GGUFHeader));
    build_synthetic_header(hdr);
    float *twin[1];
    uint8_t *q = expert_to_q4_1(hdr, "blk.0.ffn_up_exps.weight", twin);
    point_at(hdr, "blk.0.ffn_up_exps.weight", GGUF_TYPE_Q4_1, q, n / 32 * 20);
    float out[T_VOCAB];
    int ok;
    run_logits(hdr, out, &ok);
    if (ok) FAIL("gate_up_type_mismatch_refused", "gate F32 + up Q4_1 experts were accepted");
    else PASS("gate_up_type_mismatch_refused");
    free(q);
    free_tracked_bufs();
    free(hdr);
}

/* Down experts carry their own type everywhere: gate/up F32 with down Q4_1
 * loads and matches the F32 decode. */
static void test_down_type_differs_ok(void) {
    const size_t n = (size_t)T_EXPERTS * T_EXP_HID * T_DIM;
    GGUFHeader *hdr = (GGUFHeader *)malloc(sizeof(GGUFHeader));
    build_synthetic_header(hdr);
    float *twin[1];
    uint8_t *q = expert_to_q4_1(hdr, "blk.0.ffn_down_exps.weight", twin);
    float ref[T_VOCAB], got[T_VOCAB];
    int ok_ref, ok_got;
    run_logits(hdr, ref, &ok_ref);
    point_at(hdr, "blk.0.ffn_down_exps.weight", GGUF_TYPE_Q4_1, q, n / 32 * 20);
    run_logits(hdr, got, &ok_got);
    float maxd = 0.0f;
    for (int i = 0; i < T_VOCAB; i++) {
        float d = fabsf(ref[i] - got[i]);
        if (!(d <= maxd)) maxd = isfinite(d) ? d : INFINITY;
    }
    if (!ok_ref || !ok_got) FAIL("down_type_differs_ok", "forward pass did not run");
    else if (maxd > 1e-4f) FAIL("down_type_differs_ok", "Q4_1 down experts give different logits");
    else PASS("down_type_differs_ok");
    free(q);
    free_tracked_bufs();
    free(hdr);
}

/* load_bf16_embedding_and_output() (qwen3moe, deepseek2, mamba): token_embd
 * and output.weight with more rows than vocab_size load; the first
 * vocab_size rows are used. */
static void test_tables_past_vocab_load(void) {
    GGUFHeader *hdr = (GGUFHeader *)malloc(sizeof(GGUFHeader));
    build_synthetic_header(hdr);
    add_meta_u32(hdr, "qwen3moe.vocab_size", T_VOCAB - 2);
    Config cfg; MoEConfig mc; TransformerWeights w; GGUFWeightStore *store = NULL;
    memset(&w, 0, sizeof(w));
    int ok = config_from_gguf(&cfg, hdr) == TN_OK && moe_config_from_gguf(&mc, hdr) == TN_OK &&
             cfg.vocab_size == T_VOCAB - 2 && weights_alloc_pointers(&w, &cfg) == TN_OK;
    int alloc_ok = ok;
    ok = ok && moe_weights_alloc(&w, &cfg, &mc) == TN_OK;
    int moe_ok = ok;
    ok = ok && weights_from_gguf(&w, &cfg, hdr, &store) == TN_OK;
    /* row 1, element 0 of token_embd is 0.1 + 8 * 0.01 (fill base + i * 0.01) */
    float e = 0.0f;
    if (ok && w.embd_f32) e = w.embd_f32[T_DIM];
    if (!ok) FAIL("tables_past_vocab_load", "token_embd/output.weight with rows > vocab_size refused");
    else if (fabsf(e - 0.18f) > 1e-3f) FAIL("tables_past_vocab_load", "embedding row 1 has the wrong values");
    else PASS("tables_past_vocab_load");
    if (store) weights_free_gguf(store);
    if (moe_ok) moe_weights_free(&w, &mc);
    if (alloc_ok) weights_free_pointers(&w);
    free_tracked_bufs();
    free(hdr);
}

int main(void) {
    tn_simd_init(); /* tn_rmsnorm/tn_vec_dot/etc. are NULL function pointers
                      * until this runs — every real entrypoint (main.c) calls
                      * it before any forward pass; this test must too. */
    printf("=== Qwen3-MoE GGUF Loader Tests ===\n");
    test_config_and_moe_config();
    test_weights_from_gguf_and_expert_stride();
    test_end_to_end_forward_pass();
    test_moe_ffn_q4k_batched_path();
    test_q4_1_experts_match_f32();
    test_undecodable_expert_type_refused();
    test_gate_up_type_mismatch_refused();
    test_short_router_refused();
    test_down_type_differs_ok();
    test_tables_past_vocab_load();

    printf("\n");
    if (g_failures == 0) { printf("=== All qwen3moe loader tests passed ===\n"); return 0; }
    printf("=== %d test(s) FAILED ===\n", g_failures);
    return 1;
}
