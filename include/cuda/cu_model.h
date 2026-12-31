#ifndef DAVROS_CUDA_CU_MODEL_H
#define DAVROS_CUDA_CU_MODEL_H

/*
 * cuda/cu_model: a dense transformer's forward pass on an NVIDIA GPU
 * through the CUDA runtime and cuBLAS (2026-11-21, ROADMAP 5.5). Built only
 * into davros-cuda.so (make CUDA=1); cu_backend.c wraps it as a DvBackendOps.
 *
 * Supported (cu_model_supported says why not): Llama-family dense models
 * (Llama, SmolLM2, Qwen2, Mistral, dense Qwen3 with its QK-norm and head
 * width) with F16, Q8_0, Q4_K or Q6_K projections, plain RoPE (NORM or NEOX),
 * optional Q/K/V bias, SiLU or ReLU^2 gate, head widths 64, 128 and 256 with
 * at most 8 query heads per KV head.
 *
 * A step of n rows runs every layer of the part: projections on custom
 * GEMV kernels over the stored weights for few rows, on cuBLAS (f16 inputs,
 * f32 accumulation) from CU_GEMM_ROWS rows on; attention over each slot's
 * F16 KV cache. The work is queued on the device's stream (as a CUDA graph
 * for shapes seen before) and its completion handed to the host as a wait
 * (DvHost.wait_offload): CUDA has no pollable completion of its own.
 *
 * Threading: a device and its parts are used by one thread at a time (the
 * engine's device thread); the host's wait for a step in flight may run on
 * another thread meanwhile.
 */

#include "backend/backend.h"
#include "core/config.h"
#include "core/moe_config.h"
#include "core/weights.h"

#include <stddef.h>
#include <stdio.h>

typedef struct CuDev CuDev;
typedef struct CuModel CuModel;

/* The host's helpers (embedding rows, RoPE frequencies, the step-gap
 * sink), set once before the first model: by the module's entry, or by a
 * test that links the objects. host must outlive every model. */
void cu_set_host(const DvHost *host);
/* The helpers cu_set_host was given (NULL before). */
const DvHost *cu_host(void);

/* Devices, one "i: name (N GB)" line each, into buf. The count, or -1 when
 * the runtime is unusable (reason in buf). */
int cu_list_devices(char *buf, size_t cap);
/* index -1: device 0. NULL with the reason in err. */
CuDev *cu_dev_open(int index, char *err, size_t err_cap);
void cu_dev_close(CuDev *d);
const char *cu_dev_name(const CuDev *d);
/* "cuda driver <v> runtime <v> sm_<major><minor>" into buf. */
void cu_dev_driver(const CuDev *d, char *buf, size_t cap);
/* 1 for a GPU that shares the host's memory (Jetson: cudaDevAttrIntegrated). */
int cu_dev_integrated(const CuDev *d);
/* Bytes free on the device now (cudaMemGetInfo), 0 when it cannot say. */
size_t cu_dev_free(const CuDev *d);
size_t cu_dev_memory(const CuDev *d);
/* Device time inside steps and the number of steps since the last model
 * was created. */
void cu_dev_busy(const CuDev *d, unsigned long long *busy_ns, unsigned long long *steps);

/* For cuda/cu_encoder.c: the device's stream (a cudaStream_t) and cuBLAS
 * handle (a cublasHandle_t), its CUDA index, and a run's device time into
 * the busy counters (one step). */
void *cu_dev_stream(const CuDev *d);
void *cu_dev_blas(const CuDev *d);
int   cu_dev_index(const CuDev *d);
/* The most rows a step runs on cu_kq_gemm on d (0: none), fixed at open. */
int   cu_dev_kq_rows(const CuDev *d);
void  cu_dev_add_busy(CuDev *d, unsigned long long ns);
/* A projection of loader type weight_type (F16, Q8_0, Q4_K, Q6_K or a type
 * converted to Q8_0; not trellis or F32), d rows of n, as [d][n] F16 on
 * the device (the stored type decoded there, as the decoder's F16 copies
 * for cuBLAS), its bytes added to *total. NULL for another type or out of
 * device memory. Current device: the caller's. */
void *cu_weight_upload_f16(const void *src, int weight_type, int n, int d, size_t *total);

const char *cu_model_supported(const Config *cfg, const TransformerWeights *w, const MoEConfig *mc);
/* Layers [l0, l1) of the model on d, KV for n_slots sequences of max_seq
 * positions, scratch for max_rows rows per step. NULL with the reason in
 * err. cfg, w, mc and d must outlive the model. */
CuModel *cu_model_create(CuDev *d, const Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                         int l0, int l1, int n_slots, int max_seq, int max_rows, char *err, size_t err_cap);
/* The MoE split (DvHostFfn): routed experts never run on the
 * device, so a MoE model needs every MoE layer marked in host (NULL:
 * none). */
const char *cu_model_supported_split(const Config *cfg, const TransformerWeights *w,
                                     const MoEConfig *mc, const unsigned char *host);
/* cu_model_create with the FFN of each layer marked in host->layers run on
 * the host, inside cu_model_begin (host->run on the calling thread); those
 * FFN weights are not uploaded. host (NULL: none) must outlive the model. */
CuModel *cu_model_create_split(CuDev *d, const Config *cfg, const TransformerWeights *w,
                               const MoEConfig *mc, int l0, int l1, int n_slots, int max_seq,
                               int max_rows, const DvHostFfn *host, char *err, size_t err_cap);
/* cu_model_create_split with the KV in kv_blocks blocks that the host's tables name
 * (DvPartSpec.kv_blocks; cu_model_set_tables before each begin); kv_blocks 0: the fixed
 * table, as many blocks as n_slots whole contexts (docs/design/gpu-paged-kv.md). */
CuModel *cu_model_create_paged(CuDev *d, const Config *cfg, const TransformerWeights *w,
                               const MoEConfig *mc, int l0, int l1, int n_slots, int max_seq,
                               int max_rows, int kv_blocks, const DvHostFfn *host, char *err,
                               size_t err_cap);
/* The block tables the next cu_model_begin reads (DvStep.table: [n] pointers, row r's
 * sequence's block ids), for a paged model; NULL: the fixed table. That begin only. */
void cu_model_set_tables(CuModel *m, const int *const *table);
/* cu_model_create_paged with its sliding-window layers' KV in blocks of their own (row
 * 5-274): kv_blocks[0] blocks for its other layers, kv_blocks[1] for its sliding ones
 * (DvPartSpec.kv_blocks, kv_blocks_swa), each kind named by its own tables
 * (cu_model_set_tables, cu_model_set_tables_swa). A part without both kinds of layer, or
 * kv_blocks[1] 0, keeps one kind (cu_model_kv_blocks_swa 0). */
CuModel *cu_model_create_swa(CuDev *d, const Config *cfg, const TransformerWeights *w,
                             const MoEConfig *mc, int l0, int l1, int n_slots, int max_seq,
                             int max_rows, const int kv_blocks[2], char *err, size_t err_cap);
/* The sliding tables the next cu_model_begin reads (DvStep.table_swa), for a model with
 * sliding blocks; an entry below a row's window less DV_SWA_MARGIN is not read. */
void cu_model_set_tables_swa(CuModel *m, const int *const *table);
/* The blocks a paged model holds; 0 for the fixed table. */
int cu_model_kv_blocks(const CuModel *m);
/* Tests: fills the KV buffers with one byte value, so that a read of a position no step wrote
 * has a known value. Returns 0, or -1. */
int cu_model_test_kv_fill(CuModel *m, int byte);
/* Tests: which of cuBLASLt's algorithms m's prompt GEMM takes per weight shape (offer[0 .. cap),
 * -1: none) when the trial that picks it reads output row `row` one bit wrong for the first `bad`
 * of them. Returns the shapes; 0 on HIP, which has no cuBLASLt. */
int cu_model_test_lt_offers(CuModel *m, int bad, int row, int *offer, int cap);
/* Tests: the most rows of one cuBLASLt call of m's prompt GEMM, `rows` for every weight shape from
 * here on (0: no change). Returns the least of the shapes before; 0 on HIP. */
int cu_model_test_lt_call(CuModel *m, int rows);
/* The sliding blocks it holds; 0 when it keeps one kind. */
int cu_model_kv_blocks_swa(const CuModel *m);
/* Copies positions [0, n) of block src into block dst of a paged model (DvBackendOps
 * kv_block_copy), on its stream, ordered before its next step. 0 or -1. */
int cu_model_kv_block_copy(CuModel *m, int src, int dst, int n);
void cu_model_free(CuModel *m);
/* The device memory the part holds: each of its allocations (one arena,
 * the K and V caches, the dequant scratch, each F16 copy) in whole 2 MiB
 * granules, as cudaMalloc takes them. */
size_t cu_model_device_bytes(const CuModel *m);
/* The picks the MoE split's expert cache ran on the device (row 5-245) since create. */
unsigned long long cu_model_hc_device_picks(const CuModel *m);
/* Tests: the experts streamed prompt steps took from the cache's slots
 * rather than from the host (row 5-257). */
unsigned long long cu_model_st_gathered(const CuModel *m);
/* Tests: the experts streamed prompt steps copied from the host (only the
 * ones a row picks). */
unsigned long long cu_model_st_copied(const CuModel *m);
/* Tests: the MoE split's segments whose end the device thread's poll saw,
 * rather than its sleep on the event, since create. */
unsigned long long cu_model_seg_polled(const CuModel *m);
/* Tests: the host layers' shared-expert picks the part ran with the host's
 * bits (row 5-305) since create. */
unsigned long long cu_model_sx_picks(const CuModel *m);
/* The MoE split's fixed stream row count for a model of ne experts, top_k
 * a row (mxfp4: MXFP4 experts), on a device whose memory is the host's
 * (integrated) or not: dv_stream_rows_fixed, at most 256 (a streamed step
 * copies only the experts its rows pick). */
int cu_stream_rows_fixed(int ne, int top_k, int mxfp4, int integrated);
/* Row 5-278: the stream row count a part takes by default, from fixed
 * (cu_stream_rows_fixed) and the device's host link (cu_dev_link: GT/s a
 * lane and lanes, 0 when unknown): 128 on PCIe 5.0 x16 or wider, else
 * fixed. */
int cu_stream_rows_link(int fixed, int gts, int width);
/* The device's PCIe link to the host, the slowest and narrowest of its own
 * and the bridges' above it: GT/s a lane and lanes, both 0 when unknown
 * (not Linux, a virtual device, an unreadable link). */
void cu_dev_link(const CuDev *d, int *gts, int *width);
/* Tests: arena bytes no piece took (0 when the count that sized it is
 * exact). */
size_t cu_model_arena_unused(const CuModel *m);
/* Tests: the part's allocations of its own (outside the arena) under one
 * allocation granule, each counted a whole granule though the driver may
 * place it in a page it has mapped already. */
int cu_model_small_allocs(const CuModel *m);
/* Of those bytes: the weights as stored, and their F16 copies for cuBLAS
 * (capped: cu_model.c make_f16_copies); copies_want is what copies of
 * every quantized weight would take. */
void cu_model_memory(const CuModel *m, size_t *weights, size_t *copies, size_t *copies_want);
/* KV bytes per position of layers [l0, l1): F16, or 8-bit codes and
 * their scales when cu_kv_q8 says so. */
size_t cu_model_kv_bytes_per_pos(const Config *cfg, const MoEConfig *mc, int l0, int l1);
/* The share of it that layers [l0, l1)'s sliding-window layers take when a paged part keeps
 * them in blocks of their own (cu_model_create_swa); 0 when it would keep one kind. */
size_t cu_model_kv_bytes_per_pos_swa(const Config *cfg, const MoEConfig *mc, int l0, int l1);
/* What such a part holds beyond cu_model_fixed_bytes besides its KV: the sliding blocks'
 * allocations at their granule cost and the second tables region. 0 when it keeps one kind. */
size_t cu_model_swa_fixed_bytes(const Config *cfg, const MoEConfig *mc, int l0, int l1,
                                int n_slots, int max_seq, int max_rows);
/* Whether a part of head width hd keeps its KV in 8 bits: --kv-type i8
 * or i4 (the host's DvHost.kv_type), or DAVROS_CU_KV=q8 (tests; f16
 * forces F16), and hd a multiple of 32. */
int cu_kv_q8(int hd);
/* Whether m's KV cache is 8-bit. */
int cu_model_kv_q8(const CuModel *m);
/* The part's KV by position for DvBackendOps kv_io_info / kv_read /
 * kv_write (backend.h DvKvIo): kv_info gives whether it is 8-bit (else
 * F16) and the bytes per position, kv_shape the layers and heads;
 * kv_read and kv_write copy positions [p0, p1) of slot between the device
 * and a buffer in the canonical layout. No step may be in flight. Return
 * 0, or -1 (also for a tensor-parallel rank, which holds some heads only). */
int cu_model_kv_info(const CuModel *m, int *q8, size_t *bytes_per_pos);
int cu_model_kv_shape(const CuModel *m, int *l0, int *l1, int *n_kv_heads, int *head_dim);
/* Tests: the last step's picked cells of Qwen4's last indexer layer, rows
 * [0, rows) in the device's row order (sel [rows][*stride], nsel [rows], 0:
 * the row attended densely). 0, or -1 without an indexer. */
int cu_model_qsa_sel(const CuModel *m, int rows, int *sel, int *nsel, int *stride);
int cu_model_kv_read(CuModel *m, int slot, int p0, int p1, void *dst);
int cu_model_kv_write(CuModel *m, int slot, int p0, int p1, const void *src);
/* Draft rows' undo for a part with Qwen3.5's Gated DeltaNet layers (DvBackendOps.seq_arm and
 * seq_settle; the Vulkan module's vk_model_seq_arm, the same contract and bits). seq_arm: the
 * next step's rows of slot at positions [p0, p0 + n) are drafts (n 0: none, at most 8, after
 * the slot's decode row), so that step keeps what an undo needs (the slot's state before it,
 * its rows' inputs, Qwen4's n-gram rings). seq_settle, after that step: the slot's state as if
 * only its rows before p0 and the first keep drafts had run (every draft kept: as it is).
 * Both between steps, no step in flight. 0, or -1 (no such state: a part without Qwen3.5's
 * layers, a MoE split or tensor-parallel part, even to disarm; a slot out of range, n too
 * large, a device error; a settle that must replay a step that took no snapshot). */
int cu_model_seq_arm(CuModel *m, int slot, int p0, int n);
int cu_model_seq_settle(CuModel *m, int slot, int keep);
/* The device memory cu_model_create(l0, l1, ..., max_seq, max_rows) takes
 * besides the KV and the F16 copies (DvBackendOps.part_fixed_bytes): one
 * allocation holding the weights as stored, norms, biases, RoPE table,
 * the classifier on the last part and the scratch (each piece counted
 * exactly, as the part lays it out), the dequant scratch for a weight
 * without a copy (the largest quantized projection: what is left when no
 * copy fits), each in whole 2 MiB granules, and a granule for each KV
 * allocation's rounding. Never below cu_model_device_bytes less
 * kv_bytes_per_pos's KV. host (NULL: none) is cu_model_create_split's:
 * its layers' FFN weights are not counted, and where the part would
 * stream their prompt steps (row 5-223), the set's device buffer and the
 * experts' scratch are. 0 for a bad range. */
size_t cu_model_fixed_bytes(const Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                            int l0, int l1, int n_slots, int max_seq, int max_rows,
                            const DvHostFfn *host);

/* The next step's rows' LoRA adapters and steering (row 5-93; ex NULL:
 * none), n rows as the step's: what that step's begin applies (only that
 * one: every begin clears them). Between steps, none in flight. Uploads an
 * adapter or vector the part has not met (it keeps n_slots adapters by id
 * and every vector it met). Returns 0, or -1 (out of device memory, an
 * adapter rank past 256, or a part that runs neither: cu_model_extras):
 * the step must not run. */
int cu_model_set_extras(CuModel *m, const DvRowExtras *ex, int n);
/* The DV_STEP_* features m's steps apply, and for the others why into
 * why[0] (LoRA) and why[1] (steering) when why is not NULL. */
unsigned cu_model_extras(const CuModel *m, const char *why[2]);

/* One step, as DvBackendOps begin/end (backend/backend.h): begin queues it,
 * offers the host its wait (DvHost.wait_offload) and returns *fence_fd -1;
 * end (after the host's wait, or waiting itself) returns the logits of the
 * wanted rows, packed (last part), or the rows' hidden states (other
 * parts), valid until the next begin; NULL when no row wanted logits or on
 * a device error. */
int cu_model_begin(CuModel *m, const DvStep *s, int *fence_fd);
float *cu_model_end(CuModel *m);
/* After cu_model_end: 1 when that step failed, which a NULL end of a step
 * without logits rows cannot show (DvBackendOps.step_failed). */
int cu_model_step_failed(const CuModel *m);
/* After cu_model_end: the wanted rows' greedy ids (DvBackendOps.end_ids):
 * each row's sample_argmax where its want was 2, else -1; NULL when the
 * step had no such row. */
const int *cu_model_end_ids(const CuModel *m);

/* DvBackendOps.set_taps and end_taps (backend/backend.h): the hidden rows a
 * draft reads, kept by every step (graphs included) from the next one on.
 * Refused (-1) on the MoE split, tensor parallel, a tap outside the part,
 * DV_TAP_HC_OUT off Qwen4 or DV_TAP_NORM_OUT on it, or a step in flight. */
int cu_model_set_taps(CuModel *m, const int *tap, int n);
const float *cu_model_end_taps(const CuModel *m);

/* cu_model_create_swa (kv_blocks NULL: the fixed table) with the MoE split's host FFNs
 * (cu_model_create_split's host) and a DFlash draft on the part's device (row 3-134; dc NULL:
 * none): its layers, fc and norms beside the model's weights, F16 KV for the part's slots
 * and positions, on the part's stream, made after the part's F16 copies, which leave its
 * bytes free; its block pass ends in the part's head. dc, dw (dflash_bind's: the model's
 * embedding and head) and dmc must outlive the part, which must hold the whole model (no
 * split, not Qwen4). NULL with the reason in err when the part or its draft cannot be
 * made. cu_model_free frees both. */
CuModel *cu_model_create_draft(CuDev *d, const Config *cfg, const TransformerWeights *w,
                               const MoEConfig *mc, int l0, int l1, int n_slots, int max_seq,
                               int max_rows, const int kv_blocks[2], const DvHostFfn *host,
                               const Config *dc, const TransformerWeights *dw,
                               const MoEConfig *dmc, char *err, size_t err_cap);
/* The device memory cu_model_create_draft's draft takes for a part of n_slots x max_seq and
 * max_rows rows: its fixed bytes (cu_model_fixed_bytes) and its KV. 0: not a draft. */
size_t cu_model_draft_bytes(const Config *dc, const TransformerWeights *dw, const MoEConfig *dmc,
                            int n_slots, int max_seq, int max_rows);
/* After cu_model_end of a step that kept taps (cu_model_set_taps with the draft's
 * tap_layer): the context rows of n of its rows (dflash_inject's), row k from the step's
 * row rows[k] into slot slot[k]'s draft KV at position pos[k]. Queued on the stream; 0,
 * or -1 (no draft, no taps from the last step, a row out of range, a device error). */
int cu_model_draft_ctx(CuModel *m, const int *rows, const int *pos, const int *slot, int n);
/* One block pass for each of nb slots (dflash_propose's): block b is anchor[b] at
 * position pos0[b] of slot slot[b] and block_size - 1 masks after it, through the draft
 * and m's head; its rows 1 .. want[b] (want[b] < block_size) give, in block order, their
 * argmax into ids (greedy) or their logits [vocab] into logits. Waits for the pass.
 * Returns the rows given, or -1. The block's K and V stay in the draft's KV at pos0 ..
 * pos0 + block_size - 1 until the next context step or block writes over them. */
int cu_model_draft_block(CuModel *m, const int *anchor, const int *pos0, const int *slot,
                         const int *want, int nb, int greedy, int *ids, float *logits);
/* Tests: layer l's draft K and V rows (n_kv_heads x head width floats each) of slot at
 * pos, after the stream's work. */
int cu_model_draft_kv(CuModel *m, int slot, int l, int pos, float *k, float *v);
/* BF16 weights past F16's range m's upload and its draft's saturated to +-65504. */
size_t cu_model_bf16_saturated(const CuModel *m);
/* After a failed step: 1 when m's device (any rank's, for a group) holds a
 * sticky error, which leaves its context unusable for the process
 * (cudaErrorIllegalAddress, cudaErrorLaunchFailure, ...): the error is
 * cleared and the device synchronized, and a device whose synchronize still
 * fails is lost (DvBackendOps.device_lost). Waits for the device: call it
 * only after a failure. cu_tp_device_lost (below) is the same for a group. */
int cu_model_device_lost(CuModel *m);
/* How far a step of `rows` decode rows may grow and run the same kernels
 * (DvBackendOps.same_kernel_rows, backend/backend.h). */
int cu_model_same_kernel_rows(const CuModel *m, int rows);
/* Tests: the fewest decode rows at which a device MoE layer of m runs its routed experts on
 * cu_moe_gemm (the least over its layers), or 0 when none does (no device MoE layer, or
 * no cu_moe_gemm on the device). */
int cu_model_moe_gemm_rows(const CuModel *m);
/* The kernels the part runs (DvBackendOps.part_kernels, backend/backend.h). */
void cu_model_kernels(const CuModel *m, char *buf, size_t cap);
/* begin and end, copying the result into out (NULL: discard). Returns 0 or
 * -1. For tests. */
int cu_model_forward(CuModel *m, const DvStep *s, float *out);

/* Tensor parallel (2026-11-30, ROADMAP 5.6): layers [l0, l1) over n GPUs
 * as one part. Rank r holds KV heads [r nk / n, (r + 1) nk / n) with
 * their query heads, FFN rows in the same shares (multiples of 32), and
 * the matching columns of the attention output and FFN down projections;
 * after each of those two projections the ranks' partial sums are added
 * (through NCCL where it loads, cuda/cu_nccl.h; else by cu_tp_allreduce
 * through host memory every rank maps, no peer access needed), so every
 * rank's hidden rows hold the same bits. Each head rank runs the
 * classifier on its slice of the vocabulary, written into rank 0's
 * logits. A step queues every rank's work on its own stream; rank 0's
 * end waits for the others', and its fence is the group's. The ranks'
 * KV is a share of each layer's, so the group holds n times the context
 * one GPU would at the same memory. The devices must outlive the group;
 * each stays usable by one thread at a time (the group's caller). */
#define CU_TP_MAX DV_TP_MAX
#define CU_TP_MAX_STR DV_TP_MAX_STR
typedef struct CuTp CuTp;
/* NULL when layers of this model split over n GPUs, else why not. */
const char *cu_tp_supported(const Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                            int n);
CuTp *cu_tp_create(CuDev *const *d, int n, const Config *cfg, const TransformerWeights *w,
                   const MoEConfig *mc, int l0, int l1, int n_slots, int max_seq, int max_rows,
                   char *err, size_t err_cap);
/* The NCCL version a group's all-reduce runs on (e.g. 22809), or 0 when it
 * runs through mapped host memory (no libnccl.so.2, DAVROS_NCCL=0, ranks
 * sharing a device). */
int cu_tp_nccl(const CuTp *g);
/* same_kernel_rows of the group: the least of its ranks', and under NCCL
 * above 2 ranks the step's own rows (cu_nccl_same_kernel_rows). */
int cu_tp_same_kernel_rows(CuTp *g, int rows);
void cu_tp_free(CuTp *g);
/* cu_model_device_lost for a group: any rank's device. */
int cu_tp_device_lost(CuTp *g);
/* As cu_model_begin / cu_model_end / cu_model_step_failed / cu_model_forward for the group. */
int cu_tp_begin(CuTp *g, const DvStep *s, int *fence_fd);
float *cu_tp_end(CuTp *g);
int cu_tp_step_failed(const CuTp *g);
int cu_tp_forward(CuTp *g, const DvStep *s, float *out);
int cu_tp_ranks(const CuTp *g);
/* cu_model_kernels for a group (its first rank's, as every rank's are alike). */
void cu_tp_kernels(const CuTp *g, char *buf, size_t cap);
/* Rank r's model (tests, the memory line), and its device bytes. */
CuModel *cu_tp_rank(CuTp *g, int rank);
size_t cu_tp_device_bytes(const CuTp *g, int rank);
/* Tests: rank's next step queues nothing (a rank that failed to queue;
 * -1: none), and with budget_s > 0 every rank's all-reduce waits give up
 * after budget_s seconds (steps and graphs recorded after the call). A
 * failed step resets the group's sync state, so the step after it runs. */
void cu_tp_test_fault(CuTp *g, int rank, double budget_s);
/* Tests: rank's next step starts late_s seconds late on its stream, as a
 * slow but healthy rank's would (-1: none). */
void cu_tp_test_slow(CuTp *g, int rank, double late_s);
/* Tests: 1 when every rank's residual rows x[0..rows) after the last step
 * hold rank 0's bits (the all-reduce's promise), else 0. */
int cu_tp_test_same_x(CuTp *g, int rows);
/* cu_model_fixed_bytes and cu_model_kv_bytes_per_pos for rank r of n. */
size_t cu_tp_fixed_bytes(const Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                         int l0, int l1, int max_seq, int max_rows, int rank, int n);
size_t cu_tp_kv_bytes_per_pos(const Config *cfg, const MoEConfig *mc, int l0, int l1, int rank,
                              int n);

/* Tests: whether Q8_0, Q4_0, Q5_0, Q4_K and Q6_K GEMVs round activations
 * to 8 bits (on by default, as the CPU's paths for them; off: F32
 * activations). A change drops the part's recorded graphs. */
void cu_model_set_q8_activations(CuModel *m, int on);
/* Tests: whether steps replay CUDA graphs (on by default). */
void cu_model_set_graphs(CuModel *m, int on);
/* Graph launches and captures since create. */
void cu_model_graph_stats(const CuModel *m, unsigned long long *replays, unsigned long long *captures);
/* Prompt-run blocks the steps sent to the tensor-core attention since
 * create (tests: whether it ran). */
unsigned long long cu_model_run_blocks(const CuModel *m);
/* Tests: the step-done host functions m's device queued and the ones that
 * ran (one per step: a host function captured into a graph would run on
 * every replay too). */
void cu_model_wait_stats(const CuModel *m, unsigned *queued, unsigned *ran);

#endif /* DAVROS_CUDA_CU_MODEL_H */
