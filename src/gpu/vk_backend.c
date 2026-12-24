/*
 * gpu/vk_backend.c: the Vulkan device as a backend module (2026-11-15,
 * ROADMAP 5.1). Built only into davros-vulkan.so (make VULKAN=1, CMake
 * -DDAVROS_VULKAN=ON); its one exported symbol is DV_BACKEND_ENTRY_SYMBOL.
 * A device is a VkCtx, a part a VkModel. Everything else in the module is
 * hidden (-fvisibility=hidden), so the module's code binds to itself and
 * links only libc, libm and libvulkan.
 */
#include "backend/backend.h"
#include "gpu/vk.h"
#include "gpu/vk_encoder.h"
#include "gpu/vk_model.h"
#include "kv_cache/kv_quant_ops.h"

#include <stdio.h>
#include <stdlib.h>

/* DvDevice and DvPart are opaque to the engine; here they are the vk types. */
static VkCtx *ctx(const DvDevice *d) { return (VkCtx *)(void *)(uintptr_t)d; }
static VkModel *model(const DvPart *p) { return (VkModel *)(void *)(uintptr_t)p; }

static int vb_list(char *buf, size_t cap) {
    int n = vk_list_devices(buf, cap);
    if (n < 0 && buf && cap) snprintf(buf, cap, "no Vulkan instance (no driver for this machine?)");
    return n;
}

static DvDevice *vb_open(int index, char *err, size_t err_cap) {
    return (DvDevice *)(void *)vk_open(index, err, err_cap);
}

static void vb_close(DvDevice *d) { vk_close(ctx(d)); }
static const char *vb_device_name(const DvDevice *d) { return vk_device_name(ctx(d)); }
static size_t vb_device_memory(const DvDevice *d) { return vk_device_local_bytes(ctx(d)); }
static void vb_device_driver(const DvDevice *d, char *buf, size_t cap) { vk_device_driver(ctx(d), buf, cap); }
static int vb_device_host_memory(const DvDevice *d) { return vk_device_is_host_memory(ctx(d)); }
static size_t vb_device_free(const DvDevice *d) { return vk_device_free_bytes(ctx(d)); }

static const char *vb_supported(const DvDevice *d, const Config *cfg, const TransformerWeights *w,
                                const MoEConfig *mc) {
    (void)d;
    return vk_model_supported(cfg, w, mc);
}

/* The KV elements --kv-type asks for (DvHost.kv_type): 8-bit for i8 and
 * i4 (the GPU has no 4-bit KV), else the module's default. */
static int kv_request(void) {
    const DvHost *h = vk_model_host();
    return h && h->kv_type && h->kv_type() != KV_TYPE_F32 ? VK_KV_Q8 : VK_KV_DEFAULT;
}

/* The attention kernel the spec asks for at create (DvPartSpec.attention:
 * this module's host is never older than its ABI, so the field is there). */
static int attn_request(const DvPartSpec *spec) {
    return spec->attention == DV_ATTN_GQA ? VK_ATTN_GQA : VK_ATTN_HEAD;
}

/* The blocks the spec asks for (DvPartSpec.kv_blocks, a host of ABI
 * DV_ABI_PAGED_KV or later); 0: the fixed table. */
static int paged_request(const DvPartSpec *spec) {
    const DvHost *h = vk_model_host();
    return h && h->abi >= DV_ABI_PAGED_KV && spec->kv_blocks > 0 ? spec->kv_blocks : 0;
}

/* The sliding blocks it asks for beside them (DvPartSpec.kv_blocks_swa, a host of ABI
 * DV_ABI_SWA_BLOCKS or later); 0: one kind. */
static int swa_request(const DvPartSpec *spec) {
    const DvHost *h = vk_model_host();
    return paged_request(spec) > 0 && h->abi >= DV_ABI_SWA_BLOCKS && spec->kv_blocks_swa > 0
               ? spec->kv_blocks_swa : 0;
}

static DvPart *vb_part_create(DvDevice *d, const Config *cfg, const TransformerWeights *w,
                              const DvPartSpec *spec, char *err, size_t err_cap) {
    if (!spec) {
        if (err && err_cap) snprintf(err, err_cap, "no part spec");
        return NULL;
    }
    const int kb[2] = { paged_request(spec), swa_request(spec) };
    return (DvPart *)(void *)vk_model_create_swa(ctx(d), cfg, w, spec->mc, spec->l0, spec->l1,
                                                 spec->n_slots, spec->max_seq, spec->max_rows,
                                                 kv_request(), attn_request(spec), kb,
                                                 spec->host_ffn, err, err_cap);
}

/* Every routed-expert layer's FFN on the host (the MoE split). */
static const char *vb_host_ffn_supported(const DvDevice *d, const Config *cfg,
                                         const TransformerWeights *w, const MoEConfig *mc) {
    (void)d;
    if (!cfg || !mc || !mc->is_moe) return "not a routed-expert (MoE) model";
    unsigned char *host = (unsigned char *)calloc((size_t)cfg->n_layers, 1);
    if (!host) return "out of memory";
    for (int l = 0; l < cfg->n_layers; l++) host[l] = moe_layer_is_moe(mc, l);
    const char *why = vk_model_supported_split(cfg, w, mc, host);
    free(host);
    return why;
}

static void vb_part_free(DvPart *p) { vk_model_free(model(p)); }
static size_t vb_part_memory(const DvPart *p) { return vk_model_device_bytes(model(p)); }

static size_t vb_kv_bytes_per_pos(const DvDevice *d, const Config *cfg, const MoEConfig *mc,
                                  int l0, int l1) {
    (void)d;
    return vk_model_kv_bytes_per_pos(cfg, mc, l0, l1, kv_request());
}

static size_t vb_kv_bytes_per_pos_swa(const DvDevice *d, const Config *cfg, const MoEConfig *mc,
                                      int l0, int l1) {
    (void)d;
    return vk_model_kv_bytes_per_pos_swa(cfg, mc, l0, l1, kv_request());
}

static size_t vb_part_fixed_bytes(const DvDevice *d, const Config *cfg, const TransformerWeights *w,
                                  const DvPartSpec *spec) {
    if (!spec) return 0;
    const size_t b = vk_model_fixed_bytes(ctx(d), cfg, w, spec->mc, spec->l0, spec->l1,
                                          spec->n_slots, spec->max_seq, spec->max_rows,
                                          attn_request(spec),
                                          spec->host_ffn ? spec->host_ffn->layers : NULL,
                                          vk_device_is_host_memory(ctx(d)));
    if (b == 0 || swa_request(spec) == 0) return b;
    return b + vk_model_swa_fixed_bytes(cfg, spec->mc, spec->l0, spec->l1, spec->n_slots,
                                        spec->max_seq, spec->max_rows);
}

static int vb_begin(DvPart *p, const DvStep *s, int *fence_fd) {
    *fence_fd = -1;
    if (!s) return -1;
    if (vk_model_set_extras(model(p), s->extras, s->n) != 0) return -1;
    /* The host sends tables only to a paged part (kv_blocks), and only a host of
     * DV_ABI_PAGED_KV has the field. */
    const DvHost *h = vk_model_host();
    vk_model_set_tables(model(p), h && h->abi >= DV_ABI_PAGED_KV ? s->table : NULL);
    vk_model_set_tables_swa(model(p), h && h->abi >= DV_ABI_SWA_BLOCKS ? s->table_swa : NULL);
    return vk_model_forward_begin_x(model(p), s->tokens, s->x, s->pos, s->slot, s->want, s->n, fence_fd);
}

static float *vb_end(DvPart *p) { return vk_model_forward_end_view(model(p)); }

static int vb_device_lost(const DvPart *p) { return vk_model_device_lost(model(p)); }

static int vb_step_failed(DvPart *p) { return vk_model_step_failed(model(p)); }

static int vb_set_attention(DvPart *p, DvAttention kind) {
    return vk_model_set_attention(model(p), kind == DV_ATTN_GQA ? VK_ATTN_GQA : VK_ATTN_HEAD);
}

static DvAttention vb_attention(const DvPart *p) {
    return vk_model_attention(model(p)) == VK_ATTN_GQA ? DV_ATTN_GQA : DV_ATTN_HEAD;
}

static void vb_busy(const DvDevice *d, unsigned long long *busy_ns, unsigned long long *steps) {
    vk_busy(ctx(d), busy_ns, steps);
}

static int vb_same_kernel_rows(const DvPart *p, int rows) {
    return vk_model_same_kernel_rows(model(p), rows);
}

static DvEnc *vb_enc_create(DvDevice *d, const EncoderWeights *ew, char *err, size_t err_cap) {
    return (DvEnc *)(void *)vk_enc_create(ctx(d), ew, err, err_cap);
}

static VkEnc *enc(const DvEnc *e) { return (VkEnc *)(void *)(uintptr_t)e; }
static void vb_enc_free(DvEnc *e) { vk_enc_free(enc(e)); }
static size_t vb_enc_memory(const DvEnc *e) { return vk_enc_device_bytes(enc(e)); }
static int vb_enc_run(DvEnc *e, const DvEncStep *s) { return vk_enc_run(enc(e), s); }
static size_t vb_enc_scratch_bytes(const DvEnc *e, int n) {
    return vk_enc_scratch_bytes(enc(e), n);
}

/* A recurrent state's draft undo (ABI DV_ABI_SEQ_ROLLBACK). */
static int vb_seq_arm(DvPart *p, int slot, int p0, int n) {
    return vk_model_seq_arm(model(p), slot, p0, n);
}
static int vb_seq_settle(DvPart *p, int slot, int keep) {
    return vk_model_seq_settle(model(p), slot, keep);
}

/* KV by position (ABI DV_ABI_KV_IO): vk_model_kv_read's canonical layout. */
static int vb_kv_blocks(const DvPart *p) { return vk_model_kv_blocks(model(p)); }
static int vb_kv_blocks_swa(const DvPart *p) { return vk_model_kv_blocks_swa(model(p)); }

static int vb_kv_block_copy(DvPart *p, int src, int dst, int n) {
    return vk_model_kv_block_copy(model(p), src, dst, n);
}

static int vb_kv_io_info(const DvPart *p, DvKvIo *info) {
    const VkModel *m = model(p);
    int type;
    size_t bpp;
    if (!info || vk_model_kv_info(m, &type, &bpp) != 0) return -1;
    memset(info, 0, sizeof(*info));
    info->type = type == VK_KV_F32 ? DV_KV_F32 : type == VK_KV_F16 ? DV_KV_F16 : DV_KV_Q8;
    info->bytes_per_pos = bpp;
    return vk_model_kv_shape(m, &info->l0, &info->l1, &info->n_kv_heads, &info->head_dim);
}
static int vb_kv_read(DvPart *p, int slot, int p0, int p1, void *dst) {
    return vk_model_kv_read(model(p), slot, p0, p1, dst);
}
static int vb_kv_write(DvPart *p, int slot, int p0, int p1, const void *src) {
    return vk_model_kv_write(model(p), slot, p0, p1, src);
}

static int vb_set_taps(DvPart *p, const int *tap, int n) {
    return vk_model_set_taps(model(p), tap, n);
}

static const float *vb_end_taps(DvPart *p) { return vk_model_end_taps(model(p)); }

static void vb_part_kernels(const DvPart *p, char *buf, size_t cap) {
    vk_model_kernels(model(p), buf, cap);
}

static unsigned vb_step_extras(const DvPart *p, const char *why[2]) {
    return vk_model_extras(model(p), why);
}

static const DvBackendOps g_ops = {
    sizeof(DvBackendOps), DV_BACKEND_ABI, "vulkan",
    vb_list, vb_open, vb_close, vb_device_name, vb_device_memory,
    vb_supported, vb_part_create, vb_part_free, vb_part_memory, vb_kv_bytes_per_pos,
    vb_begin, vb_end, vb_set_attention, vb_attention, vb_busy, vb_same_kernel_rows,
    vb_device_driver, vb_device_host_memory, vb_device_free,
    vb_enc_create, vb_enc_free, vb_enc_memory, vb_enc_run,
    NULL, NULL,   /* no prefill ops */
    vb_part_fixed_bytes,
    NULL, NULL, NULL, NULL,   /* no tensor parallel yet */
    vb_host_ffn_supported,
    vb_device_lost,
    vb_kv_io_info, vb_kv_read, vb_kv_write,
    vb_enc_scratch_bytes,
    vb_step_failed,
    NULL,   /* end_ids: not on Vulkan yet (row 5-193 is CUDA first) */
    vb_seq_arm, vb_seq_settle,
    vb_part_kernels,
    vb_step_extras,
    vb_set_taps, vb_end_taps,
    NULL, NULL, NULL,   /* draft_*: the device draft is CUDA's only so far (row 3-134) */
    vb_kv_blocks,
    vb_kv_block_copy,
    vb_kv_blocks_swa,
    vb_kv_bytes_per_pos_swa,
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
    vk_model_set_host(host);
    vk_set_step_gap_sink(host->step_gap);
    return &g_ops;
}
