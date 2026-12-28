#ifndef DAVROS_GPU_VK_MODEL_H
#define DAVROS_GPU_VK_MODEL_H

/*
 * gpu/vk_model — a dense transformer's forward pass on a Vulkan device
 * (2026-11-11, ROADMAP Stage 5, first slice).
 *
 * Supported: the generic dense path (Llama, SmolLM2, Qwen2/3-dense, Mistral)
 * with F32, F16, Q8_0, Q4_K or Q6_K projection weights (2026-11-19: the
 * K-quants, as a Q4_K_M file has them), Qwen3's per-head QK-norm and head
 * width, routed-expert MoE FFNs in every layer (Mixtral, Qwen3-MoE; no
 * shared experts), plain RoPE (NORM or NEOX, no YaRN), optional Q/K/V bias,
 * SiLU or ReLU^2 gate. Everything else stays on the CPU (vk_model_supported
 * says why).
 *
 * Weights are uploaded once. Each slot (a concurrent sequence, the batch
 * core's slots) owns a KV cache on the device, F16 by default, 8-bit on
 * request (VK_KV_Q8: int8 codes and an f16 scale per 32 elements), F32 for
 * the tests (DAVROS_VK_KV=f32): per (slot, layer, kv head), V is [pos][hd]
 * and K is [hd / 4][pos][4].
 * vk_model_forward runs one batched step: n rows (token, position, slot),
 * every layer, and returns logits for the rows that want them. Embedding
 * rows are gathered on the host (the table stays in host memory).
 *
 * Threading: one caller at a time, on the device worker thread.
 */

#include "backend/backend.h"
#include "core/config.h"
#include "core/moe_config.h"
#include "core/weights.h"
#include "gpu/vk.h"
#include <stddef.h>

typedef struct VkModel VkModel;

/* The host's helpers (embedding rows, RoPE frequencies), set once before
 * the first vk_model_create: by the module's entry, or by a test that links
 * the objects. host must outlive every model. */
void vk_model_set_host(const DvHost *host);
/* The helpers vk_model_set_host was given (NULL before). */
const DvHost *vk_model_host(void);

/* Q4_K rows in the loader's x8-interleaved layout (TnQ4KX8Block, groups
 * of 8 rows, math/matmul_q4k_x8.h) back into GGUF Q4_K blocks, 144 bytes
 * per row and super-block: the inverse of tn_q4k_repack_x8, for a weight
 * of d rows (d % 8 == 0) of n elements (n % 256 == 0). The upload uses it;
 * the tests too. */
void vk_q4k_unpack_x8(unsigned char *dst, const unsigned char *src, int n, int d);

/* MXFP4 blocks (17 bytes per 32 elements: an E8M0 exponent, then 16 bytes of E2M1 codes) of a
 * weight of d rows of n elements (n % 32 == 0) into the experts' device form (moe_w.glsl):
 * every block's 16 code bytes in GGUF order, then every block's exponent byte, zero-padded to
 * a multiple of 16 bytes, (n * d / 2) + (n * d / 32 rounded up to 16) bytes in all. The
 * upload uses it; the tests too. */
void vk_mxfp4_planes(unsigned char *dst, const unsigned char *src, int n, int d);

/* Q5_0 blocks (22 bytes per 32 elements: an f16 scale, 4 bytes of fifth bits, 16 nibble bytes)
 * or, q5_1 set, Q5_1 blocks (24 bytes: f16 scale and min, then the same) of a weight of d rows
 * of n elements (n % 32 == 0) into the experts' device form (moe_w.glsl): every block's 16
 * nibble bytes in GGUF order, then every block's 4 fifth-bit bytes, then every block's scale
 * (Q5_1: scale and min), zero-padded to a multiple of 16 bytes: n * d / 32 * 22 (Q5_1: 24)
 * bytes rounded up to 16 in all, the bits GGUF has. The upload uses it; the tests too. */
void vk_q5_planes(unsigned char *dst, const unsigned char *src, int q5_1, int n, int d);

/* The element layout of the device's 16 x 16 f32 accumulator cooperative matrix on a
 * subgroup of 32 (acc_layout.comp, 2026-12-03): fills map[32 * 8] with each lane's element
 * i as row * 16 + col and returns 8, the elements a lane holds; 0 when the device has no
 * cooperative matrices, the shader does not run, or a lane holds other than 8 elements. */
int vk_acc_layout(VkCtx *vk, int map[256]);
/* matmul_kq_cm's EPI spec constant for vk's device (1: the per-element epilogue, whose
 * layout vk_acc_layout confirmed; 0: the fragment one). DAVROS_VK_KQ_EPI=0 forces 0. */
uint32_t vk_kq_epi(VkCtx *vk);

/* The choices measured per device (vk_model.c's VK_DEV_TUNE): for the
 * device of these PCI IDs (vk_vendor_id, vk_device_id), its entry, else
 * the defaults, with vendor and device set to the IDs asked. */
typedef struct {
    uint32_t vendor, device;
    int attn_rows_min;   /* shortest prompt run on attn_rows.comp; DAVROS_VK_ATTN_ROWS wins */
    int q5k_native;      /* Q5_K kept in its own format (else Q8_0); see vk_q5k_native */
    int mv_rows_q8;      /* with cooperative matrices: 8-bit steps of up to this many rows run
                          * matvec, longer ones the GEMM; 0 the default (MVQ_ROWS_CM, 64);
                          * DAVROS_VK_MV_Q8_ROWS wins */
} VkDevTune;
VkDevTune vk_dev_tune(uint32_t vendor, uint32_t device);
/* 1 when parts on vk keep Q5_K in its own format, else 0: the upload converts Q5_K to Q8_0.
 * Native needs the 8-bit kernels (integer dots, int8 cooperative matrices, subgroup size
 * control: the only kernels built for it), and then the device's q5k_native, or
 * DAVROS_VK_Q5K=native or q8 (read once at vk_open, for tests) decides. A forced native the
 * context cannot run falls back to the copy with one warning. The same answer every call for
 * one vk, so a part's count and its upload agree. */
int vk_q5k_native(const VkCtx *vk);

/* The GGUF type of a projection the upload converts to Q8_0 (WEIGHT_TYPE_Q4_0,
 * Q4_1, Q5_0, Q5_1, Q5K, Q3K, Q2K: the shaders read none of them; Q5K
 * stays as it is on a device that keeps it, VkDevTune.q5k_native), else -1. */
int vk_q8_0_source_type(int weight_type);

/* d rows of n elements of GGUF type gguf_type (vk_q8_0_source_type's
 * value) as GGUF Q8_0 blocks into dst (d * n / 32 * 34 bytes). Q4_0 and
 * Q5_0 convert exactly; the others are requantized from the host's
 * dequantizer (vk_model_set_host first). Returns 0, or -1 for another type
 * or out of memory. The upload uses it; the tests too. */
int vk_to_q8_0(unsigned char *dst, const void *src, int gguf_type, int n, int d);

/* One n x d projection of loader type weight_type (a WEIGHT_TYPE_*: F32,
 * F16, Q8_0, Q4_K, Q5_K, Q6_K, or a vk_q8_0_source_type) in the shaders'
 * layout, as the decoder's upload makes it (the encoder's too,
 * gpu/vk_encoder.h): *wt gets the matmul shaders' weight type (0 F32, 1 F16,
 * 2 Q8_0, 3 Q4_K, 4 Q6_K; Q5_K as its Q8_0 copy) and *total the
 * buffer's bytes added. NULL
 * for another type (trellis) or out of device memory. */
VkBuf *vk_weight_upload(VkCtx *vk, const void *src, int weight_type, int n, int d, int *wt, size_t *total);

/* NULL when the model can be run on the device, else the reason. */
const char *vk_model_supported(const Config *cfg, const TransformerWeights *w, const MoEConfig *mc);
/* The same with the FFN of the layers marked in host ([n_layers], NULL:
 * none) run by the host (the MoE split, DvHostFfn): those layers' experts
 * need no GPU kernel. */
const char *vk_model_supported_split(const Config *cfg, const TransformerWeights *w,
                                     const MoEConfig *mc, const unsigned char *host);

/* Uploads the weights and allocates KV for n_slots sequences of max_seq
 * positions and scratch for max_rows rows per step. mc (NULL: none) gives
 * the head width and the QK-norm of a Qwen3. Returns NULL (reason in err)
 * on failure. The context and mc must outlive the model. */
VkModel *vk_model_create(VkCtx *vk, const Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                         int n_slots, int max_seq, int max_rows, char *err, size_t err_cap);
/* The KV cache's elements (vk_model_create_range's kv): the default
 * (F16), F32, F16, or 8-bit (2026-11-29; head widths that are multiples of
 * 32, else F16). DAVROS_VK_KV=f32|f16|q8 overrides the request. */
enum { VK_KV_DEFAULT = -1, VK_KV_F32 = 0, VK_KV_F16 = 1, VK_KV_Q8 = 2 };

/* The same for layers [l0, l1) of the model (2026-11-15): only those
 * layers' weights are uploaded and only their KV allocated, of kind kv
 * (VK_KV_*). l0 > 0: steps take hidden-state rows
 * (vk_model_forward_begin_x) instead of embedding tokens. l1 < n_layers:
 * no final norm or classifier; a step's output is its rows' hidden
 * states, [n][dim]. */
VkModel *vk_model_create_range(VkCtx *vk, const Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                               int l0, int l1, int n_slots, int max_seq, int max_rows, int kv,
                               char *err, size_t err_cap);
/* vk_model_create_range for the MoE split (DvHostFfn): the FFN of
 * each layer marked in host->layers runs on the host, inside
 * vk_model_forward_begin_x (host->run on the calling thread), and its
 * router and experts are not uploaded. host (NULL: none) must outlive the
 * model. attn: the attention kernel from create (VK_ATTN_HEAD or
 * VK_ATTN_GQA, its partials made here; DAVROS_VK_ATTN=gqa asks for GQA
 * too); a model past ATTN_GQA_MAXG query heads per KV head keeps head.
 * kv_blocks > 0: the KV in that many blocks the host's tables name
 * (DvPartSpec.kv_blocks; vk_model_forward_begin_x's table); 0: the fixed
 * table, as many blocks as n_slots whole contexts. */
VkModel *vk_model_create_split(VkCtx *vk, const Config *cfg, const TransformerWeights *w,
                               const MoEConfig *mc, int l0, int l1, int n_slots, int max_seq,
                               int max_rows, int kv, int attn, int kv_blocks,
                               const DvHostFfn *host, char *err, size_t err_cap);
/* vk_model_create_split with its sliding-window layers' KV in blocks of their own (row
 * 5-274): kv_blocks[0] blocks for its other layers, kv_blocks[1] for its sliding ones
 * (DvPartSpec.kv_blocks, kv_blocks_swa), each kind named by its own tables
 * (vk_model_set_tables, vk_model_set_tables_swa). A part without both kinds of layer, or
 * kv_blocks[1] 0, keeps one kind (vk_model_kv_blocks_swa 0). */
VkModel *vk_model_create_swa(VkCtx *vk, const Config *cfg, const TransformerWeights *w,
                             const MoEConfig *mc, int l0, int l1, int n_slots, int max_seq,
                             int max_rows, int kv, int attn, const int kv_blocks[2],
                             const DvHostFfn *host, char *err, size_t err_cap);
void vk_model_free(VkModel *m);
/* The block tables the next vk_model_forward_begin_x reads (DvStep.table: [n] pointers,
 * row r's sequence's block ids), for a model made with kv_blocks > 0; NULL: the fixed
 * table. Used by that begin only. */
void vk_model_set_tables(VkModel *m, const int *const *table);
/* The blocks a model made with kv_blocks > 0 holds; 0 for the fixed table. */
int vk_model_kv_blocks(const VkModel *m);
/* Tests: fills every KV buffer with NaN (all bytes 0xff), so that a read of a position no step
 * wrote shows in the logits. Returns 0, or -1. */
int vk_model_test_kv_fill(VkModel *m);
/* The buffers each of the model's KV arrays takes: 1, or more where one would pass the
 * device's largest buffer (vk_max_buffer); 0 for NULL. */
int vk_model_kv_buffers(const VkModel *m);
/* The same for its sliding blocks' arrays (row 5-274); 0 when it keeps one kind. */
int vk_model_kv_buffers_swa(const VkModel *m);
/* The KV shaders' KV_SPLIT constant the model's pipelines were made with (common.glsl kv_buf:
 * the buffers' block shift plus one), with its table of buffer addresses built; 0 when every KV
 * array is one buffer. A model whose KV takes several buffers must answer non-zero. */
int vk_model_kv_split(const VkModel *m);
/* The sliding tables the next vk_model_forward_begin_x reads (DvStep.table_swa), for a
 * model with sliding blocks; an entry below a row's window less DV_SWA_MARGIN is not read. */
void vk_model_set_tables_swa(VkModel *m, const int *const *table);
/* The sliding blocks it holds; 0 when it keeps one kind. */
int vk_model_kv_blocks_swa(const VkModel *m);
/* Copies block src's rows into block dst of a paged model (DvBackendOps kv_block_copy,
 * the first n positions of which a copy-on-write reads), blocking. 0 or -1. */
int vk_model_kv_block_copy(VkModel *m, int src, int dst, int n);

/* One step. tokens/pos/slot have n entries; want[i] != 0 for rows whose
 * logits are returned, packed in order into logits [n_want x vocab].
 * Returns 0, or -1 on a device error. */
int vk_model_forward(VkModel *m, const int *tokens, const int *pos, const int *slot,
                     const unsigned char *want, int n, float *logits);

/* vk_model_forward in two halves (2026-11-12), so the wait for the device
 * can happen elsewhere: begin records and submits the step and returns its
 * completion as a sync_file fd in *fence_fd (-1: already complete, or the
 * device cannot export one; then on a wait-offload context begin offers
 * the host the wait, DvHost.wait_offload). After the fd signalled (or the
 * host's wait returned, or at once for -1), end copies the logits out
 * (logits NULL: discards them), waiting for the device first if nobody
 * did. The caller closes the fd. One step in flight at a time; the next
 * begin needs the previous end. */
int vk_model_forward_begin(VkModel *m, const int *tokens, const int *pos, const int *slot,
                           const unsigned char *want, int n, int *fence_fd);
int vk_model_forward_end(VkModel *m, float *logits);
/* begin for any part: tokens when the part starts at layer 0, else x
 * ([n][dim] hidden states from the part before). want: the rows whose
 * logits the step returns (the part that ends the model) and whose
 * attention always takes attn.comp (every part); NULL: every row. */
/* The next step's rows' LoRA adapters and steering (row 5-93; ex NULL:
 * none), n rows as the step's: what that step's begin applies (only that
 * one: every begin clears them). Between steps, none in flight. Uploads an
 * adapter or vector the part has not met (it keeps n_slots adapters by id
 * and every vector it met). Returns 0, or -1 (out of device memory, an
 * adapter rank past 256, or a part that runs neither: vk_model_extras):
 * the step must not run. */
int vk_model_set_extras(VkModel *m, const DvRowExtras *ex, int n);
/* The DV_STEP_* features m's steps apply, and for the others why into
 * why[0] (LoRA) and why[1] (steering) when why is not NULL. */
unsigned vk_model_extras(const VkModel *m, const char *why[2]);
int vk_model_forward_begin_x(VkModel *m, const int *tokens, const float *x, const int *pos,
                             const int *slot, const unsigned char *want, int n, int *fence_fd);
/* end without the copy (2026-11-15): the step's logits rows in place, in the
 * host-visible readback buffer, or NULL when it had none (or on error). The
 * rows stay valid, and may be written (sampling masks them), until the next
 * vk_model_forward_begin. A part that does not end the model: its hidden
 * states, [n][dim]. */
float *vk_model_forward_end_view(VkModel *m);
/* After vk_model_forward_end_view: 1 when that step failed (its collect
 * read an error), which a NULL view of a step without logits rows cannot
 * show (DvBackendOps.step_failed). */
int vk_model_step_failed(const VkModel *m);

/* The multiply-adds one submit of a step may hold (2026-12-10): a step whose work passes it
 * runs as several submits cut at layer halves and classifier passes, each waited on before the
 * next is recorded; the kernels and their order are the same, so are the logits' bits. A
 * device whose memory is the host's (vk_device_is_host_memory) starts at 1e10, so a slow
 * integrated GPU keeps each submit well inside i915's 20 s request timeout; any other at 0
 * (none). Set takes 0 or less as none; it applies from the next step. */
double vk_model_submit_budget(const VkModel *m);
void vk_model_set_submit_budget(VkModel *m, double fmas);

/* The most rows (rows .. max_rows) a step may have and still run every
 * kernel a step of `rows` rows runs (DvBackendOps.same_kernel_rows). Each
 * kernel gives a row the same bits at any row count; attention takes
 * attn.comp for every row that wants logits, and GQA split-K cuts each
 * row's context by that context alone, so only the matmuls' switches (by
 * weight type and row count) bound it. */
int vk_model_same_kernel_rows(const VkModel *m, int rows);
/* The kernels the part runs (DvBackendOps.part_kernels, backend/backend.h). */
void vk_model_kernels(const VkModel *m, char *buf, size_t cap);

/* Bytes of device memory the model holds (weights + KV + scratch). */
size_t vk_model_device_bytes(const VkModel *m);
/* The part's Q5_K projections (the experts' excluded): how many it uploaded, and in *own
 * whether they stayed in their own format (vk_q5k_native at create) rather than the Q8_0
 * copy. create prints the same ("[GPU] <device>, layers a-b: N Q5_K projections ...") when
 * there are any. */
int vk_model_q5k_form(const VkModel *m, int *own);
/* The projection the load-time prompt-shape probe timed for Q4_K (q5k 0) or Q5_K (1): the
 * part's layer index x 7 + the projection (0..6: q, k, v, o, gate, down, up), or -1 when it
 * timed none (no such projection, no int8 cooperative matrices, steps within mv_rows_q8). */
int vk_model_kq_probed(const VkModel *m, int q5k);
/* After a failed step: whether m's device is lost (vk_device_lost). */
int vk_model_device_lost(VkModel *m);
/* Bytes the KV cache of layers [l0, l1) takes per position per slot, at the
 * elements vk_model_create_range picks for kv (VK_KV_*, DAVROS_VK_KV), scales
 * included. */
size_t vk_model_kv_bytes_per_pos(const Config *cfg, const MoEConfig *mc, int l0, int l1, int kv);
/* The share of it that layers [l0, l1)'s sliding-window layers take when a paged part keeps
 * them in blocks of their own (vk_model_create_swa); 0 when it would keep one kind. */
size_t vk_model_kv_bytes_per_pos_swa(const Config *cfg, const MoEConfig *mc, int l0, int l1,
                                     int kv);
/* What such a part holds beyond vk_model_fixed_bytes besides its KV: the second tables
 * region. 0 when it keeps one kind. */
size_t vk_model_swa_fixed_bytes(const Config *cfg, const MoEConfig *mc, int l0, int l1,
                                int n_slots, int max_seq, int max_rows);
/* The device bytes vk_model_create_split would take for layers [l0, l1)
 * with n_slots sequences at max_seq positions and max_rows rows a step, all but the KV
 * (vk_model_kv_bytes_per_pos's): each buffer it makes, at its size
 * (weights as stored, norms, the head on the last part, the step and
 * attention scratch). host (NULL: none) is the MoE split's host->layers:
 * those layers' experts are not counted, nor are the split's stream and
 * cache buffers (sized by measurement, device_setup's moe_split_fixed).
 * host_bufs: also the host-visible readbacks, which take the device's
 * memory only where it is host RAM. vk (NULL: none) says whether the
 * part would make the 8-bit input codes and which trellis copy it makes.
 * attn is create's: GQA counts its partials. NB: a switch to GQA after
 * create (vk_model_set_attention) takes them from what is left. A
 * recurrent model's per-slot state (Qwen3.5) counts n_slots times. 0 for a
 * bad range. */
size_t vk_model_fixed_bytes(const VkCtx *vk, const Config *cfg, const TransformerWeights *w,
                            const MoEConfig *mc, int l0, int l1, int n_slots, int max_seq,
                            int max_rows, int attn, const unsigned char *host, int host_bufs);
/* The KV elements the model holds (VK_KV_F32, VK_KV_F16 or VK_KV_Q8). */
int vk_model_kv_kind(const VkModel *m);
/* The part's KV by position for DvBackendOps kv_io_info / kv_read /
 * kv_write (backend.h DvKvIo): kv_info gives the element type (VK_KV_*,
 * the same numbers as DvKvType) and bytes per position, kv_shape the
 * layers and heads; kv_read and kv_write copy positions [p0, p1) of slot
 * between the device and a buffer in the canonical layout. With per-layer
 * shapes (Gemma 4) each layer's K then V hold that layer's own heads x
 * width, and kv_shape gives the widest layer's (the DvKvIo shape check of
 * a disk checkpoint then fails, as Gemma 4 keeps none). A part with
 * Qwen3.5's Gated DeltaNet layers refuses all three (-1): its slots hold a
 * recurrent state and conv history no per-position copy carries. No step
 * may be in flight. Return 0 or -1. */
int vk_model_kv_info(const VkModel *m, int *type, size_t *bytes_per_pos);
int vk_model_kv_shape(const VkModel *m, int *l0, int *l1, int *n_kv_heads, int *head_dim);
/* Tests: the last step's picked cells of Qwen4's last indexer layer, rows
 * [0, rows) in the device's row order (sel [rows][*stride], nsel [rows], 0:
 * the row attended densely). 0, or -1 without an indexer. */
int vk_model_qsa_sel(VkModel *m, int rows, int *sel, int *nsel, int *stride);
int vk_model_kv_read(VkModel *m, int slot, int p0, int p1, void *dst);
int vk_model_kv_write(VkModel *m, int slot, int p0, int p1, const void *src);
/* Draft rows' undo for a part with Qwen3.5's Gated DeltaNet layers (DvBackendOps.seq_arm and
 * seq_settle). seq_arm: the next step's rows of slot at positions [p0, p0 + n) are drafts (n
 * 0: none; at most 8, after at least one row of the slot before p0). That step keeps what an
 * undo needs (the slot's state before it and its rows' inputs; Qwen4's n-gram rings too).
 * seq_settle, after that step: the slot's state as if only its rows before p0 and the first
 * keep drafts had run (every draft kept: as it is). Both between steps, no step in flight. 0,
 * or -1 (no such state, a slot out of range, n too large, a device error, a MoE split part:
 * seq_arm, even to disarm; a settle that must replay a step that took no snapshot). */
/* DvBackendOps.set_taps and end_taps (backend/backend.h): the hidden rows a
 * draft reads, kept by every step from the next one on. Refused (-1) on the
 * MoE split, a tap outside the part, DV_TAP_HC_OUT off Qwen4 or
 * DV_TAP_NORM_OUT on it, or a step in flight. */
int vk_model_set_taps(VkModel *m, const int *tap, int n);
const float *vk_model_end_taps(const VkModel *m);

int vk_model_seq_arm(VkModel *m, int slot, int p0, int n);
int vk_model_seq_settle(VkModel *m, int slot, int keep);
/* The context the model runs on (for vk_busy and the device name). */
VkCtx *vk_model_ctx(const VkModel *m);

/* Attention kernel. VK_ATTN_HEAD (default): one workgroup per (row, query
 * head). VK_ATTN_GQA: one workgroup per (row, KV head) doing that head's
 * whole query group, so K and V are read once per group. Also chosen at
 * create time by DAVROS_VK_ATTN=gqa. Returns 0, or -1 for an unknown kind. */
enum { VK_ATTN_HEAD = 0, VK_ATTN_GQA = 1 };
int vk_model_set_attention(VkModel *m, int kind);
int vk_model_attention(const VkModel *m);
/* With DAVROS_VK_PROFILE=1: per-kernel GPU time since the last report. */
void vk_model_profile_report(VkModel *m, FILE *f);

#endif /* DAVROS_GPU_VK_MODEL_H */
