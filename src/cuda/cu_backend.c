/*
 * cuda/cu_backend.c: the CUDA device as a backend module (2026-11-21,
 * ROADMAP 5.5), davros-cuda.so (make CUDA=1); from the same sources the
 * AMD device as davros-hip.so (make HIP=1, cuda/cu_compat.h). Its one
 * exported symbol is DV_BACKEND_ENTRY_SYMBOL; everything else is hidden
 * (-fvisibility=hidden), so the module links only libc, libm, the CUDA
 * runtime and cuBLAS (HIP's and hipBLAS). A device is a CuDev, a part a
 * CuModel or a tensor-parallel CuTp over several CuDevs (cuda/cu_model.h),
 * an encoder a CuEnc (cuda/cu_encoder.h).
 */
#include "backend/backend.h"
#include "cuda/cu_compat.h"
#include "cuda/cu_encoder.h"
#include "cuda/cu_model.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static CuDev *dev(const DvDevice *d) { return (CuDev *)(void *)(uintptr_t)d; }

/* A part: a model on one device, or a tensor-parallel group (tp set). */
typedef struct {
    CuModel *m;
    CuTp    *tp;
} CbPart;

static CbPart *part(const DvPart *p) { return (CbPart *)(void *)(uintptr_t)p; }

static int cb_list(char *buf, size_t cap) { return cu_list_devices(buf, cap); }

static DvDevice *cb_open(int index, char *err, size_t err_cap) {
    return (DvDevice *)(void *)cu_dev_open(index, err, err_cap);
}

static void cb_close(DvDevice *d) { cu_dev_close(dev(d)); }
static const char *cb_device_name(const DvDevice *d) { return cu_dev_name(dev(d)); }
static size_t cb_device_memory(const DvDevice *d) { return cu_dev_memory(dev(d)); }
static void cb_device_driver(const DvDevice *d, char *buf, size_t cap) { cu_dev_driver(dev(d), buf, cap); }
static int cb_device_host_memory(const DvDevice *d) { return cu_dev_integrated(dev(d)); }
static size_t cb_device_free(const DvDevice *d) { return cu_dev_free(dev(d)); }

static const char *cb_supported(const DvDevice *d, const Config *cfg, const TransformerWeights *w,
                                const MoEConfig *mc) {
    (void)d;
    return cu_model_supported(cfg, w, mc);
}

static DvPart *cb_part_create(DvDevice *d, const Config *cfg, const TransformerWeights *w,
                              const DvPartSpec *spec, char *err, size_t err_cap) {
    if (!spec) {
        if (err && err_cap) snprintf(err, err_cap, "no part spec");
        return NULL;
    }
    CbPart *p = (CbPart *)calloc(1, sizeof(*p));
    if (!p) return NULL;
    const DvDraft *dr = spec->draft;
    /* DvPartSpec.kv_blocks only from a host of DV_ABI_PAGED_KV or later, kv_blocks_swa from
     * DV_ABI_SWA_BLOCKS. */
    const DvHost *h = cu_host();
    const int kv_blocks[2] = { h && h->abi >= DV_ABI_PAGED_KV ? spec->kv_blocks : 0,
                               h && h->abi >= DV_ABI_SWA_BLOCKS ? spec->kv_blocks_swa : 0 };
    p->m = cu_model_create_draft(dev(d), cfg, w, spec->mc, spec->l0, spec->l1, spec->n_slots,
                                 spec->max_seq, spec->max_rows, kv_blocks, spec->host_ffn,
                                 dr ? dr->cfg : NULL, dr ? dr->w : NULL, dr ? dr->mc : NULL, err,
                                 err_cap);
    if (!p->m) {
        free(p);
        return NULL;
    }
    return (DvPart *)(void *)p;
}

/* Every routed-expert layer's FFN on the host (the MoE split). */
static const char *cb_host_ffn_supported(const DvDevice *d, const Config *cfg,
                                         const TransformerWeights *w, const MoEConfig *mc) {
    (void)d;
    if (!cfg || !mc || !mc->is_moe) return "not a routed-expert (MoE) model";
    unsigned char *host = (unsigned char *)calloc((size_t)cfg->n_layers, 1);
    if (!host) return "out of memory";
    for (int l = 0; l < cfg->n_layers; l++) host[l] = moe_layer_is_moe(mc, l);
    const char *why = cu_model_supported_split(cfg, w, mc, host);
    free(host);
    return why;
}

static DvPart *cb_part_create_tp(DvDevice *const *d, int n, const Config *cfg,
                                 const TransformerWeights *w, const DvPartSpec *spec, char *err,
                                 size_t err_cap) {
    CuDev *cd[CU_TP_MAX];
    if (!spec || n < 2 || n > CU_TP_MAX) {
        if (err && err_cap)
            snprintf(err, err_cap, "a tensor-parallel part is 2 to %d devices", CU_TP_MAX);
        return NULL;
    }
    for (int i = 0; i < n; i++) cd[i] = dev(d[i]);
    CbPart *p = (CbPart *)calloc(1, sizeof(*p));
    if (!p) return NULL;
    p->tp = cu_tp_create(cd, n, cfg, w, spec->mc, spec->l0, spec->l1, spec->n_slots, spec->max_seq,
                         spec->max_rows, err, err_cap);
    if (!p->tp) {
        free(p);
        return NULL;
    }
    return (DvPart *)(void *)p;
}

static void cb_part_free(DvPart *dp) {
    CbPart *p = part(dp);
    if (!p) return;
    if (p->tp) cu_tp_free(p->tp);
    else cu_model_free(p->m);
    free(p);
}

/* A group's bytes: every rank's (placement sums a part's memory). */
static size_t cb_part_memory(const DvPart *dp) {
    CbPart *p = part(dp);
    if (!p->tp) return cu_model_device_bytes(p->m);
    size_t b = 0;
    for (int r = 0; r < cu_tp_ranks(p->tp); r++) b += cu_tp_device_bytes(p->tp, r);
    return b;
}

static const char *cb_tp_supported(const Config *cfg, const TransformerWeights *w,
                                   const MoEConfig *mc, int n) {
    return cu_tp_supported(cfg, w, mc, n);
}

static size_t cb_tp_fixed_bytes(const Config *cfg, const TransformerWeights *w,
                                const DvPartSpec *spec, int rank, int n) {
    return spec ? cu_tp_fixed_bytes(cfg, w, spec->mc, spec->l0, spec->l1, spec->max_seq,
                                    spec->max_rows, rank, n)
                : 0;
}

static size_t cb_tp_kv_bytes_per_pos(const Config *cfg, const MoEConfig *mc, int l0, int l1,
                                     int rank, int n) {
    return cu_tp_kv_bytes_per_pos(cfg, mc, l0, l1, rank, n);
}

static size_t cb_kv_bytes_per_pos(const DvDevice *d, const Config *cfg, const MoEConfig *mc, int l0, int l1) {
    (void)d;
    return cu_model_kv_bytes_per_pos(cfg, mc, l0, l1);
}

static size_t cb_part_fixed_bytes(const DvDevice *d, const Config *cfg, const TransformerWeights *w,
                                  const DvPartSpec *spec) {
    (void)d;
    if (!spec) return 0;
    const size_t b = cu_model_fixed_bytes(cfg, w, spec->mc, spec->l0, spec->l1, spec->n_slots,
                                          spec->max_seq, spec->max_rows, spec->host_ffn);
    /* A part asked for sliding blocks (from a host of DV_ABI_SWA_BLOCKS) holds more. */
    const DvHost *h = cu_host();
    if (b == 0 || !h || h->abi < DV_ABI_SWA_BLOCKS || spec->kv_blocks <= 0 ||
        spec->kv_blocks_swa <= 0)
        return b;
    return b + cu_model_swa_fixed_bytes(cfg, spec->mc, spec->l0, spec->l1, spec->n_slots,
                                        spec->max_seq, spec->max_rows);
}

static int cb_begin(DvPart *dp, const DvStep *s, int *fence_fd) {
    CbPart *p = part(dp);
    if (p->tp) return s->extras ? -1 : cu_tp_begin(p->tp, s, fence_fd);
    if (cu_model_set_extras(p->m, s->extras, s->n) != 0) return -1;
    const DvHost *h = cu_host();
    cu_model_set_tables(p->m, h && h->abi >= DV_ABI_PAGED_KV ? s->table : NULL);
    cu_model_set_tables_swa(p->m, h && h->abi >= DV_ABI_SWA_BLOCKS ? s->table_swa : NULL);
    return cu_model_begin(p->m, s, fence_fd);
}

/* A tensor-parallel part keeps the fixed table. */
static int cb_kv_blocks(const DvPart *dp) {
    const CbPart *p = part(dp);
    return p->tp ? 0 : cu_model_kv_blocks(p->m);
}

static int cb_kv_blocks_swa(const DvPart *dp) {
    const CbPart *p = part(dp);
    return p->tp ? 0 : cu_model_kv_blocks_swa(p->m);
}

static size_t cb_kv_bytes_per_pos_swa(const DvDevice *d, const Config *cfg, const MoEConfig *mc,
                                      int l0, int l1) {
    (void)d;
    return cu_model_kv_bytes_per_pos_swa(cfg, mc, l0, l1);
}

static int cb_kv_block_copy(DvPart *dp, int src, int dst, int n) {
    CbPart *p = part(dp);
    return p->tp ? -1 : cu_model_kv_block_copy(p->m, src, dst, n);
}

static float *cb_end(DvPart *dp) {
    CbPart *p = part(dp);
    return p->tp ? cu_tp_end(p->tp) : cu_model_end(p->m);
}

static int cb_device_lost(const DvPart *dp) {
    CbPart *p = part(dp);
    return p->tp ? cu_tp_device_lost(p->tp) : cu_model_device_lost(p->m);
}

static int cb_step_failed(DvPart *dp) {
    CbPart *p = part(dp);
    return p->tp ? cu_tp_step_failed(p->tp) : cu_model_step_failed(p->m);
}

/* A tensor-parallel group returns logits only (each rank holds a slice of
 * the vocabulary, so no rank has a row's argmax). */
static const int *cb_end_ids(DvPart *dp) {
    CbPart *p = part(dp);
    return p->tp ? NULL : cu_model_end_ids(p->m);
}

/* One attention kernel, grouped by KV head (K and V read once per group). */
static int cb_set_attention(DvPart *p, DvAttention kind) {
    (void)p;
    return kind == DV_ATTN_GQA ? 0 : -1;
}

static DvAttention cb_attention(const DvPart *p) {
    (void)p;
    return DV_ATTN_GQA;
}

static void cb_busy(const DvDevice *d, unsigned long long *busy_ns, unsigned long long *steps) {
    cu_dev_busy(dev(d), busy_ns, steps);
}

/* A group: the fewest rows any rank keeps its kernels to (the ranks'
 * weights are shares, so their switch points may differ). */
static int cb_same_kernel_rows(const DvPart *dp, int rows) {
    CbPart *p = part(dp);
    return p->tp ? cu_tp_same_kernel_rows(p->tp, rows) : cu_model_same_kernel_rows(p->m, rows);
}

static DvEnc *cb_enc_create(DvDevice *d, const EncoderWeights *ew, char *err, size_t err_cap) {
    return (DvEnc *)(void *)cu_enc_create(dev(d), ew, err, err_cap);
}

static CuEnc *enc(const DvEnc *e) { return (CuEnc *)(void *)(uintptr_t)e; }
static void cb_enc_free(DvEnc *e) { cu_enc_free(enc(e)); }
static size_t cb_enc_memory(const DvEnc *e) { return cu_enc_device_bytes(enc(e)); }
static int cb_enc_run(DvEnc *e, const DvEncStep *s) { return cu_enc_run(enc(e), s); }
static size_t cb_enc_scratch_bytes(const DvEnc *e, int n) {
    return cu_enc_scratch_bytes(enc(e), n);
}

/* KV by position (ABI DV_ABI_KV_IO): cu_model_kv_read's canonical
 * layout; a tensor-parallel group has none. */
static int cb_kv_io_info(const DvPart *p, DvKvIo *info) {
    const CbPart *cp = part(p);
    int q8;
    size_t bpp;
    if (!info || cp->tp || cu_model_kv_info(cp->m, &q8, &bpp) != 0) return -1;
    memset(info, 0, sizeof(*info));
    info->type = q8 ? DV_KV_Q8 : DV_KV_F16;
    info->bytes_per_pos = bpp;
    return cu_model_kv_shape(cp->m, &info->l0, &info->l1, &info->n_kv_heads, &info->head_dim);
}
static int cb_kv_read(DvPart *p, int slot, int p0, int p1, void *dst) {
    return part(p)->tp ? -1 : cu_model_kv_read(part(p)->m, slot, p0, p1, dst);
}
static int cb_kv_write(DvPart *p, int slot, int p0, int p1, const void *src) {
    return part(p)->tp ? -1 : cu_model_kv_write(part(p)->m, slot, p0, p1, src);
}

/* A recurrent state's draft undo (ABI DV_ABI_SEQ_ROLLBACK): a tensor-parallel part has none. */
static int cb_seq_arm(DvPart *p, int slot, int p0, int n) {
    return part(p)->tp ? -1 : cu_model_seq_arm(part(p)->m, slot, p0, n);
}
static int cb_seq_settle(DvPart *p, int slot, int keep) {
    return part(p)->tp ? -1 : cu_model_seq_settle(part(p)->m, slot, keep);
}

static int cb_set_taps(DvPart *p, const int *tap, int n) {
    return part(p)->tp ? -1 : cu_model_set_taps(part(p)->m, tap, n);
}

static const float *cb_end_taps(DvPart *p) {
    return part(p)->tp ? NULL : cu_model_end_taps(part(p)->m);
}

static size_t cb_draft_bytes(const DvDevice *d, const DvPartSpec *spec) {
    (void)d;
    const DvDraft *dr = spec ? spec->draft : NULL;
    return dr ? cu_model_draft_bytes(dr->cfg, dr->w, dr->mc, spec->n_slots, spec->max_seq,
                                     spec->max_rows)
              : 0;
}

static int cb_draft_ctx(DvPart *p, const int *rows, const int *pos, const int *slot, int n) {
    return part(p)->tp ? -1 : cu_model_draft_ctx(part(p)->m, rows, pos, slot, n);
}

static int cb_draft_block(DvPart *p, const int *anchor, const int *pos0, const int *slot,
                          const int *want, int nb, int *ids) {
    return part(p)->tp ? -1
                       : cu_model_draft_block(part(p)->m, anchor, pos0, slot, want, nb, 1, ids,
                                              NULL);
}

static void cb_part_kernels(const DvPart *p, char *buf, size_t cap) {
    if (part(p)->tp) cu_tp_kernels(part(p)->tp, buf, cap);
    else cu_model_kernels(part(p)->m, buf, cap);
}

static unsigned cb_step_extras(const DvPart *p, const char *why[2]) {
    if (part(p)->tp) {
        if (why) why[0] = why[1] = "LoRA adapters and steering do not run on a tensor-parallel "
                                   "part yet";
        return 0;
    }
    return cu_model_extras(part(p)->m, why);
}

static const DvBackendOps g_ops = {
    sizeof(DvBackendOps), DV_BACKEND_ABI, CU_BACKEND_NAME,
    cb_list, cb_open, cb_close, cb_device_name, cb_device_memory,
    cb_supported, cb_part_create, cb_part_free, cb_part_memory, cb_kv_bytes_per_pos,
    cb_begin, cb_end, cb_set_attention, cb_attention, cb_busy, cb_same_kernel_rows,
    cb_device_driver, cb_device_host_memory, cb_device_free,
    cb_enc_create, cb_enc_free, cb_enc_memory, cb_enc_run,
    NULL, NULL,   /* no prefill ops */
    cb_part_fixed_bytes,
    cb_tp_supported, cb_part_create_tp, cb_tp_fixed_bytes, cb_tp_kv_bytes_per_pos,
    cb_host_ffn_supported,
    cb_device_lost,
    cb_kv_io_info, cb_kv_read, cb_kv_write,
    cb_enc_scratch_bytes,
    cb_step_failed,
    cb_end_ids,
    cb_seq_arm, cb_seq_settle,
    cb_part_kernels,
    cb_step_extras,
    cb_set_taps, cb_end_taps,
    cb_draft_bytes, cb_draft_ctx, cb_draft_block,
    cb_kv_blocks,
    cb_kv_block_copy,
    cb_kv_blocks_swa,
    cb_kv_bytes_per_pos_swa,
};

#if defined(_WIN32)
__declspec(dllexport)
#else
__attribute__((visibility("default")))
#endif
const DvBackendOps *davros_backend_entry(const DvHost *host, uint32_t abi, char *err, size_t err_cap);

/* Refuses a host of another ABI or another build (the model structs this
 * module reads must be the ones it was compiled against). */
const DvBackendOps *davros_backend_entry(const DvHost *host, uint32_t abi, char *err, size_t err_cap) {
    static const DvBuild mine = DV_BUILD_THIS;
    if (dv_host_refused(host, abi, &mine, err, err_cap)) return NULL;
    if (!host->embed_token || !host->rope_freqs || !host->dequant) {
        snprintf(err, err_cap, "the host gave no model helpers");
        return NULL;
    }
    cu_set_host(host);
    return &g_ops;
}
