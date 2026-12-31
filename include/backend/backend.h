#ifndef DAVROS_BACKEND_BACKEND_H
#define DAVROS_BACKEND_BACKEND_H

/*
 * backend/backend: the interface between the engine and a compute device
 * (ROADMAP 5.1, 2026-11-15).
 *
 * The unit of work is a contiguous range of a model's layers, [l0, l1), run
 * for a batch of rows (one token each, from up to n_slots sequences). The
 * range that starts at layer 0 embeds its rows' tokens; the range that ends
 * at the last layer runs the final norm and the classifier and returns
 * logits for the rows that want them. Between ranges, rows travel as hidden
 * states, [n][dim] floats in host memory. A model can therefore run whole on
 * one device, or split across devices (5.4: a GPU takes the layers that fit,
 * the CPU the rest, and both work at once on different rows).
 *
 * Every device keeps the KV cache of its own layers, one region per slot, so
 * a slot's cache never moves between devices.
 *
 * GPU and NPU backends are dlopen modules, `davros-<name>.so` (decision
 * 2026-11-15): the main binary links no vendor runtime and runs on a host
 * that has none. dv_backend_load() finds a module next to the executable or
 * in $DAVROS_BACKEND_PATH (absolute directories), and calls its one exported symbol,
 * DV_BACKEND_ENTRY_SYMBOL, with the host's DvHost table; the module gets
 * everything it needs from the host through that table and links nothing of
 * davros. The CPU backend is part of the binary and has the same interface.
 *
 * Threading: a backend's functions run on the engine's device thread, one
 * caller per DvPart. begin may return a pollable fence (a GPU's sync_file);
 * the caller waits on it (libxtc parks a fiber on it) and then calls end.
 * Where a device has no pollable completion (CUDA; Vulkan without SYNC_FD
 * export) begin hands the host a wait instead (DvHost.wait_offload), and
 * the host runs it off the device thread. busy may be read from any thread
 * (metrics).
 */

#include "core/config.h"
#include "core/lora.h"
#include "core/moe_config.h"
#include "core/weights.h"
#include "transformer/encoder.h"
#include "transformer/steering.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* Bumped whenever DvHost, DvBackendOps or the types defined here change
 * layout or meaning; a module built for another ABI is refused. The model
 * structs the ops read (Config, TransformerWeights, MoEConfig, and the
 * encoder's) change far more often than anyone would bump this: DvBuild
 * and DvHost's encoder sizes cover them. */
/* The ABI that added DvHostFfn.cache_bytes and run_partial (the GPU's
 * cache of hot experts): a module of an older ABI never reads them, so the
 * host sizes no cache for it (ops->abi). */
#define DV_ABI_HOST_FFN_CACHE 15
/* The ABI that added DvBackendOps.device_lost (row 5-132): a module of an
 * older ABI has none, so a failed step of its parts is a step error. */
#define DV_ABI_DEVICE_LOST 16
/* The ABI that added kv_io_info, kv_read and kv_write (a part's KV by
 * position: disk checkpoints, ROADMAP 3.15; moving a slot between
 * devices, 5.4). */
#define DV_ABI_KV_IO 17
/* The ABI that added DvHostFfn.expert_get and expert_put (--expert-stream
 * beside the device: a module of an older ABI reads the mapping) and
 * groups_rows (an older one measures every start). */
#define DV_ABI_HOST_FFN_STREAM 18
/* The ABI that added enc_scratch_bytes (--placement auto sizes an
 * encoder's largest pass against the device's room; for a module of an
 * older ABI, which has none, auto skips that check). */
#define DV_ABI_ENC_SCRATCH 19
/* The ABI that added DvPartSpec.attention (--gpu-attention at create, so
 * part_fixed_bytes counts what the kernel needs, row 5-154): a module of
 * an older ABI never reads it, so the host switches its part after
 * create (set_attention) as before. */
#define DV_ABI_PART_ATTENTION 20
/* The ABI that added step_failed (row 5-159): for a module of an older
 * ABI, a last part's step whose rows want no logits cannot report a
 * failure (its end returns NULL either way). */
#define DV_ABI_STEP_STATUS 21
/* The ABI that added DvHost.run_par (row 5-186: a tensor-parallel step
 * launches its ranks at once on the host's pool): a host of an older ABI
 * has none, and the caller runs the items itself. */
#define DV_ABI_RUN_PAR 22
/* The ABI that added DvHost.device_cache_bytes (row 5-50, --device-cache-mb):
 * a module in a host of an older ABI keeps its own default cap. */
#define DV_ABI_DEVICE_CACHE 23
/* The ABI that added end_ids and DvStep.mask (row 5-193, greedy sampling on
 * the device): a host sends DvStep.want 2 only to a module whose table has
 * end_ids, so a module of an older ABI never sees a 2 (nor reads a mask)
 * and returns every wanted row's logits. */
#define DV_ABI_END_IDS 24
/* The ABI that added seq_arm and seq_settle (row 5-215, the draft undo of a
 * recurrent state on a device part): for a module of an older ABI the host
 * drafts nothing for a recurrent model on its parts. */
#define DV_ABI_SEQ_ROLLBACK 25
/* The ABI that added DvHostFfn.run_cached, expert_ref, cache_why, and
 * cache_exact (row 5-245: the GPU's expert cache with the host's bits,
 * overlapped with the host's experts): a module of an older ABI never
 * reads them. */
#define DV_ABI_HOST_FFN_ROUTE 26
/* The ABI that added part_kernels (row 3-131): for a module of an older
 * ABI the host reports a part's kernels as unknown. */
#define DV_ABI_PART_KERNELS 27
/* The ABI that added DvStep.extras and step_extras (row 5-93: LoRA
 * adapters and steering on a part): a host sends extras only to a part
 * whose step_extras applies them, and refuses adapters and steering for a
 * model with any other part. */
#define DV_ABI_STEP_EXTRAS 28
/* The ABI that added set_taps and end_taps (rows 3-113, 5-265: a DFlash or
 * MTP draft beside a device part reads the part's hidden rows): for a
 * module of an older ABI the host drafts nothing with such a draft. The
 * lead renumbers ABIs in merge order: code names this constant only. */
#define DV_ABI_HIDDEN_ROWS 29
/* The ABI that added DvPartSpec.draft, draft_bytes, draft_ctx and
 * draft_block (row 3-134: a DFlash draft on its target's device part). The
 * lead renumbers ABIs in merge order: code names this constant only. */
#define DV_ABI_DEVICE_DRAFT 30
/* The ABI that added DvPartSpec.kv_blocks, DvStep.table and the kv_blocks
 * op (row 3-13, docs/design/gpu-paged-kv.md): a part's KV in blocks of
 * DV_KV_BLOCK positions, named by the host's block tables. A module reads
 * the two fields only from a host of this ABI or later (DvHost.abi). */
#define DV_ABI_PAGED_KV 31
/* The ABI that added DvHostRoute.x0 and x0_row and DvHostFfn.shared_used
 * (row 5-305: the MoE split's shared expert on the device with the host's
 * bits): a module of an older ABI never writes shared_used, so the host
 * runs every shared expert itself. The lead renumbers ABIs in merge order:
 * code names this constant only. */
#define DV_ABI_SHARED_EXPERT_ROWS 32
/* The ABI that added DvPartSpec.kv_blocks_swa, DvStep.table_swa and the
 * kv_blocks_swa op (row 5-274, docs/design/sliding-window-kv.md): a paged
 * part keeps its sliding-window layers' KV in blocks of their own, which
 * the host gives back once they fall behind every coming row's window. The
 * lead renumbers ABIs in merge order: code names this constant only. */
#define DV_ABI_SWA_BLOCKS 33
#define DV_BACKEND_ABI DV_ABI_SWA_BLOCKS
/* The oldest ops table this host still loads. From it on an ABI only
 * appends ops to DvBackendOps and fields to DvHost, so a module built for
 * an older one in that range loads, and an op past its table's size is
 * absent (dv_op_has). */
#define DV_BACKEND_ABI_MIN 7

/* The most devices of a tensor-parallel group (--tensor-parallel, the
 * part_create_tp op), and the same as a string for messages. */
#define DV_TP_MAX 8
#define DV_TP_MAX_STR "8"
#define DV_BACKEND_ENTRY_SYMBOL "davros_backend_entry"

/* The build a binary or module comes from: the davros version string
 * (DAVROS_VERSION, git describe, as `davros --version` prints; "dev" when
 * the build does not pass it, e.g. the sanitizer builds). */
#define DV_STR2_(x) #x
#define DV_STR_(x) DV_STR2_(x)
#ifdef DAVROS_VERSION
#define DV_BUILD_ID DV_STR_(DAVROS_VERSION)
#else
#define DV_BUILD_ID "dev"
#endif

typedef struct DvDevice DvDevice;   /* an opened device (backend-private) */
typedef struct DvPart   DvPart;     /* one model layer range on a device (backend-private) */
typedef struct DvEnc    DvEnc;      /* an encoder model's layers on a device (backend-private) */

/* What a binary or module was built against (DV_BUILD_THIS). A module reads
 * the host's model structs directly, so it runs only with the build it came
 * from: the sizes catch a field added or removed in a dev tree, where the
 * version string stays the same ("-dirty", "dev"); the version catches
 * everything else between releases (a reordered field, a changed meaning).
 * Module and binary ship together, so the strict rule costs nothing. */
typedef struct {
    uint32_t    config_size;       /* sizeof(Config) */
    uint32_t    weights_size;      /* sizeof(TransformerWeights) */
    uint32_t    moe_config_size;   /* sizeof(MoEConfig) */
    const char *id;                /* DV_BUILD_ID */
} DvBuild;

#define DV_BUILD_THIS { (uint32_t)sizeof(Config), (uint32_t)sizeof(TransformerWeights), \
                        (uint32_t)sizeof(MoEConfig), DV_BUILD_ID }

/* A step's completion wait that a module hands the host (DvHost.wait_offload,
 * ABI 14). fn(arg, timeout_ns) waits at most timeout_ns for the step begin
 * started and returns 0 when it is done, 1 while it still runs, or -1 when
 * the device failed it. It runs on a thread of the host's choosing, never
 * the device thread and never two at once for one step; arg stays valid
 * until the part's end. */
typedef int (*DvWaitFn)(void *arg, int64_t timeout_ns);

/* What the host gives a module: its build, the few model-format helpers a
 * device needs to read the host's weights, and where its measurements go. */
typedef struct {
    uint32_t size;                  /* sizeof(DvHost) */
    uint32_t abi;                   /* DV_BACKEND_ABI */
    DvBuild  build;                 /* DV_BUILD_THIS of the binary */
    /* One embedding row, as transformer/embedding.h embed_token. */
    void (*embed_token)(float *out, int token, const float *embd_f32,
                        const tn_u16 *embedding_table, int dim);
    /* RoPE base frequencies with per-dimension factors (Llama 3.1+; NULL:
     * none), as math/rope.h rope_precompute_freqs_ff. */
    void (*rope_freqs)(float *out, int head_dim, float theta, const float *factors,
                       int n_factors);
    /* One GPU step that followed another: seconds the device sat idle from
     * the previous step's end to this one's start, on the device's clock
     * (/metrics davros_gpu_step_gap_seconds). Device thread. */
    void (*step_gap)(double seconds);
    /* n_elems values of a GGUF tensor of type gguf_type as F32, as
     * core/gguf_quant.h gguf_dequant (0 on success, -1 for a type it does
     * not know). For weights the device converts at upload. ABI 6. */
    int (*dequant)(float *out, const void *data, int gguf_type, size_t n_elems);
    /* The encoder structs enc_create reads directly, checked as DvBuild's
     * sizes are; here rather than in DvBuild so that DvHost only grows.
     * ABI 9. */
    uint32_t encoder_size;          /* sizeof(EncoderWeights) */
    uint32_t enc_layer_size;        /* sizeof(EncLayer) */
    /* --kv-type as a KVCacheType (kv_cache/kv_quant_ops.h): KV_TYPE_F32,
     * the default, leaves a device's KV at the backend's own default (F16
     * on Vulkan); I8 or I4 asks for 8-bit KV where the backend has it
     * (Vulkan). part_create and kv_bytes_per_pos read it alike. ABI 11. */
    int (*kv_type)(void);
    /* Called by begin (or prefill_begin), on the device thread, for a step
     * whose completion no fd can signal: returns 0 when the host takes the
     * wait (the step's caller runs fn until it returns 0 or -1, then calls
     * end or prefill_end), or -1 when it does not (begin's caller is not
     * the engine, or it is not the step it can wait on): end then waits
     * itself. begin returns *fence_fd -1 either way. ABI 14. */
    int (*wait_offload)(DvWaitFn fn, void *arg);
    /* Runs fn(arg, i) once for each i in [0, n) at once, the caller taking
     * part as one of the workers, and returns when every call has
     * returned: 0, or -1 when it ran none (n out of range, or another
     * run_par in flight), and the caller then runs them itself. For a few
     * calls of tens of microseconds to a millisecond each that must not
     * wait for one another, such as one launch per device (5-186); the
     * calls may not wait on each other. From the device thread, whose
     * device worker keeps the pool between calls (dv_par_pool_bind); off a
     * device thread each call makes and frees a pool of its own, so it is
     * cheap only on a device thread and has no place in a hot path
     * elsewhere. ABI 22. */
    int (*run_par)(void (*fn)(void *arg, int i), void *arg, int n);
    /* Bytes a module's cache of compiled device graphs (the OpenVINO
     * module's .ovblob files) may take on disk: --device-cache-mb, 0 when
     * the user set none (the module's own default cap applies), or
     * UINT64_MAX when the user turned the cap off (--device-cache-mb 0).
     * Read at a part's create. ABI 23. */
    uint64_t (*device_cache_bytes)(void);
} DvHost;

/* What DvHostFfn.run_cached gives the device for one host layer's step
 * (ABI 26): the rows' activations in the host's own format and the picks
 * the device runs, all in host memory the host owns until the call
 * returns.
 *   xq: n_rows rows of the normed input, each xq_row bytes, as the host's
 *       experts read it (K-quant experts: dim / 256 blocks of
 *       TnQ8KActBlock, 292 bytes: f32 scale, 256 int8 codes, 16 int16
 *       block sums).
 *   expert, row: [n_dev] the device's picks, grouped by expert in
 *       ascending order, rows ascending within an expert. Expert n_experts
 *       is the layer's shared expert (ABI 32, DvHostFfn.shared_used), so
 *       its picks come last.
 *   x0: with shared picks, the same rows as Q8_0 (dim / 32 blocks of
 *       TnQ8_0ActBlock, 40 bytes: f32 scale, f32 scale x sum, 32 int8
 *       codes), x0_row bytes each, which the shared expert reads; else
 *       NULL (ABI 32).
 * The device writes pick i's down-projection output, before the routing
 * weight (and before GPT-OSS's down bias), to y + i * dim. */
typedef struct DvHostRoute {
    const void *xq;
    size_t      xq_row;
    int         n_dev;
    const int  *expert, *row;
    const int  *pick;   /* [n_rows][top_k] every row's picks, for the device's hit counts */
    const void *x0;
    size_t      x0_row;
} DvHostRoute;

/* The device's half of DvHostFfn.run_cached (ABI 26): launch starts the
 * device's picks (0, or -1 to fail the step); wait returns their outputs
 * ([n_dev][dim], host memory valid until the next launch), or NULL on a
 * device error. */
typedef struct DvHostDev {
    int          (*launch)(void *arg, const DvHostRoute *dv);
    const float *(*wait)(void *arg);
    void          *arg;
} DvHostDev;

/* The MoE split (docs/design/moe-split.md): the host runs the
 * FFN of some layers, the device the rest of the part. For each layer l
 * of the part with layers[l] set, the device runs l's attention (its
 * residual add included), then hands the step's hidden states x [n][dim]
 * to run(ud, l, x, n), which adds the layer's FFN (norm, router, experts)
 * into x in place, and goes on from that x. Qwen4 (w->q4): x is the
 * layer's FFN mixer output, and run replaces it with the FFN's output (no
 * norm, no residual), which the device folds into its streams. run is
 * called on the thread that called begin, inside begin, once per such
 * layer in layer order; it returns 0, or -1 to fail the step (begin then
 * returns -1).
 *
 * A step of many rows (a prompt chunk) may instead run those layers' FFN
 * on the device, their router and experts copied from the host's memory
 * for the step (streamed: what llama.cpp's op offload does for batches of
 * 32 and more): stream_rows says from how many rows. par(ud, fn, arg, n)
 * runs fn(arg, i0, i1) over disjoint ranges covering [0, n) on the host's
 * threads, from the thread that called begin (the copies). */
typedef struct {
    const unsigned char *layers;   /* [the model's n_layers] 1: the host runs layer l's FFN */
    int  (*run)(void *ud, int layer, float *x, int n);
    void  *ud;
    void (*par)(void *ud, void (*fn)(void *arg, int i0, int i1), void *arg, int n);
    /* NULL: never stream. In: 0 never, N >= 1 from N rows, -1 the device
     * measures where streaming starts to pay (tuning), DV_STREAM_FIXED
     * the device's fixed count for the model (dv_stream_rows_fixed);
     * part_create writes what the part uses (0: never, also for a device
     * that cannot). A measured count makes a prompt step's kernels, and so
     * its bits, depend on a timing at start: the default is the fixed
     * count, which depends only on the device's kind and the model. */
    int   *stream_rows;
    /* The GPU's cache of hot experts (ABI 15): cache_bytes is the device
     * memory the part may give to copies of host layers' experts (0: no
     * cache; a module of an older ABI never reads it). run_partial(ud, l,
     * x, n, on_dev, pick, wgt) is run for layer l, except that the
     * experts e with on_dev[e] set are left to the device: x gets the
     * residual, the shared expert and the other picks' sum, and pick and
     * wgt get every row's top-k experts and weights ([n][top_k]), from
     * which the device adds the picks it holds. */
    size_t cache_bytes;
    int  (*run_partial)(void *ud, int layer, float *x, int n, const unsigned char *on_dev,
                        int *pick, float *wgt);
    /* NULL, or where part_create writes the device bytes it gave the cache
     * (0: none; also from a module that has no cache, which never writes
     * it: the host sets 0 first). */
    size_t *cache_used;
    /* [the model's n_layers] 1: run_partial runs layer l (the host's
     * batched path takes it); the device caches no experts of a layer
     * without it, whose run_partial would fail. */
    const unsigned char *partial_ok;
    /* --expert-stream beside the device (ABI 18): expert_get(ud, l, e,
     * mats) points mats[0..2] at expert e of layer l's gate, up and down
     * matrices as the host holds them (its RAM cache's slot, pinned until
     * expert_put(ud, ref), or the mapping), and returns ref (>= -1), or
     * returns -2 when it cannot (the device then reads w's mapping). NULL
     * without --expert-stream: the device reads the mapping. Called from
     * par's threads. */
    int  (*expert_get)(void *ud, int layer, int expert, const void *mats[3]);
    void (*expert_put)(void *ud, int ref);
    /* Steps of 2 to N rows in two overlapped row groups (ABI 18; Vulkan's
     * probe, forward_groups). NULL or -1 in: the part measures N; 0 or
     * N >= 2 in: it takes that. part_create writes N only when it
     * measured it (0: one group), so the host caches measurements and
     * never a tuning override (DAVROS_VK_MOE_GROUPS) in their place. */
    int   *groups_rows;
    /* The cache with the host's bits (ABI 26, row 5-245). run_cached(ud,
     * l, x, n, on_dev, dev) is run for layer l with the experts e with
     * on_dev[e] set run on the device, and the device's outputs summed by
     * the host: after routing, the host calls dev->launch(dev->arg, &dv)
     * (DvHostRoute: the rows' activations as the host's experts read them,
     * and the device's picks), which queues the device's picks; the host
     * runs the other picks on its threads, calls dev->wait(dev->arg) for
     * the device's outputs, and adds every pick's output into x in pick
     * order with the residual. So the device's picks run while the host
     * runs its own, and x gets run's bits wherever an expert ran, if the
     * device's arithmetic is the host's (expert_ref). launch is called
     * once a call (n_dev may be 0) and wait after it.
     *
     * expert_ref(ud, l, e, x, n, xq, y): the host's arithmetic for one
     * expert, for the device's check at create: x [n][dim] (normed rows)
     * into xq as run_cached gives them (dv.xq_row bytes a row), and expert
     * e's output for each row into y [n][dim], on the kernels its picks
     * run on. Returns 0, or -1 when layer l has no such path. NULL (an
     * older host): no cache with the host's bits. */
    int  (*run_cached)(void *ud, int layer, float *x, int n, const unsigned char *on_dev,
                       const DvHostDev *dev);
    int  (*expert_ref)(void *ud, int layer, int expert, const float *x, int n, void *xq,
                       float *y);
    /* NULL, or where part_create writes why the device made no cache with
     * the host's bits though asked (a string it owns for the part's life;
     * NULL when it made one): the check at create, or a weight type it has
     * no kernels for. The host reports it (/v1/config). */
    const char **cache_why;
    /* NULL, or where part_create writes 1 when the cache it made runs its
     * picks through run_cached with the host's bits (the host sets 0
     * first). A module that runs its cache on its own kernels (Vulkan's,
     * whose results depend on which experts were cached) never writes it.
     * The host labels the cache from this, not from the module's ABI. */
    int *cache_exact;
    /* The shared expert on the device with the host's bits (ABI 32, row
     * 5-305): where part_create writes how many host layers' shared experts
     * it runs (0: none; the host sets 0 first). Once it wrote more than 0,
     * every on_dev run_cached gets has one entry past the routed experts,
     * the shared expert's; when that entry is set, the host hands the
     * layer's shared picks out as expert n_experts with the rows' Q8_0
     * activations (DvHostRoute.x0). The module reads this field only from
     * a host of this ABI (DvHost.abi) and checks its kernels against
     * expert_ref(ud, l, n_experts, ...) first, which gives the shared
     * expert's output (xq then gets the rows' Q8_0 activations). */
    int *shared_used;
} DvHostFfn;

/* The layer range a DvPart holds and the batch shape it serves. */
typedef struct {
    int l0, l1;          /* layers [l0, l1); 0 <= l0 < l1 <= cfg->n_layers */
    int n_slots;         /* sequences with a KV region on this part */
    int max_seq;         /* positions per slot */
    int max_rows;        /* rows per step */
    /* The model's MoEConfig (NULL: a plain dense model). What a backend
     * reads of it: the head width when it differs from dim/n_heads (Qwen3),
     * whether attention has a per-head QK-norm, the experts. ABI 5. */
    const MoEConfig *mc;
    /* NULL: the device runs every layer whole. Else the layers whose FFN
     * the host runs (DvHostFfn); set only when the backend's
     * host_ffn_supported accepted the model. Must outlive the part.
     * Same ABI as host_ffn_supported. */
    const DvHostFfn *host_ffn;
    /* The attention kernel the part runs from create (ABI
     * DV_ABI_PART_ATTENTION; 0, DV_ATTN_HEAD, the default): part_create
     * makes its buffers and part_fixed_bytes counts them. A part that
     * cannot run it (GQA past 8 query heads per KV head) keeps head. */
    int attention;
    /* A DFlash draft for the part to hold beside the model (ABI
     * DV_ABI_DEVICE_DRAFT, row 3-134; NULL: none): part_create makes it
     * before the buffers it sizes from what is free, and fails when it
     * cannot (the host then makes the part without it); draft_bytes counts
     * it. Must outlive the part. */
    const struct DvDraft *draft;
    /* The blocks of DV_KV_BLOCK positions the part's slots share (ABI
     * DV_ABI_PAGED_KV), position p of a step row's sequence in block
     * DvStep.table[r][p / DV_KV_BLOCK]; 0: the fixed table, slot s's
     * position p in block s x ceil(max_seq / DV_KV_BLOCK) + p / DV_KV_BLOCK
     * (today's capacity). A part that cannot page keeps the fixed table
     * (the kv_blocks op says which). */
    int kv_blocks;
    /* With kv_blocks > 0 (ABI DV_ABI_SWA_BLOCKS): the blocks of DV_KV_BLOCK
     * positions that the part's sliding-window layers share, named by
     * DvStep.table_swa; kv_blocks then counts the blocks of its other
     * layers only. 0: every layer in kv_blocks. A part with only one kind
     * of layer keeps one kind of block (the kv_blocks_swa op says which). */
    int kv_blocks_swa;
} DvPartSpec;

/* Positions a KV block holds (DvPartSpec.kv_blocks; the host's KvPool
 * block size whenever there are parts). */
#define DV_KV_BLOCK 16

/* The positions below a row's window (cfg->swa_window) that a prompt
 * attention kernel's first tile may still load: a sliding table's entries
 * are valid from (pos + 1 - window - DV_SWA_MARGIN) / DV_KV_BLOCK on. */
#define DV_SWA_MARGIN 64

/* A DvPartSpec's DFlash draft: its Config, its weights with the model's
 * embedding and head bound (dflash_bind), its MoEConfig. */
typedef struct DvDraft {
    const Config             *cfg;
    const TransformerWeights *w;
    const MoEConfig          *mc;
} DvDraft;

/* The token ids a greedy row's sample may not take (ignore_eos, or below
 * min_tokens: its end-of-generation ids), each in [0, vocab): its argmax is
 * the largest of the other entries, as if these held -inf (they do on the
 * host: gen_session's EOS masks). A session's list, valid while it runs. */
typedef struct {
    int        n;
    const int *ids;
} DvMask;

/* What a step's row runs beside the model's own weights (ABI
 * DV_ABI_STEP_EXTRAS): its sequence's LoRA adapter (NULL: none) and its
 * steering (v NULL or scale 0: none), the host's objects, valid during
 * begin. A part keeps what it copies of them by the adapter's id (an
 * address can be reused by other weights, an id only by the same) and by
 * the vector's address (vectors are never freed while parts exist). */
typedef struct {
    const LoRAWeights *lora;
    SteerUse           steer;
} DvRowExtras;

/* step_extras' features. */
enum { DV_STEP_LORA = 1, DV_STEP_STEER = 2 };

/* One step's rows. Exactly one of tokens (l0 == 0) and x (l0 > 0) is set. */
typedef struct {
    int                  n;       /* rows, 1..max_rows */
    const int           *tokens;  /* [n] token ids, for the part that embeds */
    const float         *x;       /* [n][dim] hidden states from the previous part */
    const int           *pos;     /* [n] position of each row */
    const int           *slot;    /* [n] KV slot of each row */
    const unsigned char *want;    /* [n] rows whose logits are wanted (NULL: every
                                   * row): the last part returns them, every part
                                   * may choose kernels by them. 2: the row samples
                                   * greedily, and the last part may return its
                                   * token id instead (end_ids; never sent to a
                                   * module without it) */
    const DvMask        *mask;    /* [n] or NULL: each want-2 row's ids its sample
                                   * may not take (n 0: none); the argmax then
                                   * skips them. A module that cannot (too many)
                                   * gives the row -1 from end_ids. Read only for
                                   * a want-2 row, which an older host never
                                   * sends. ABI DV_ABI_END_IDS */
    const DvRowExtras   *extras;  /* [n] or NULL (no row has any): each row's
                                   * adapter and steering, sent only to a
                                   * part whose step_extras applies them.
                                   * ABI DV_ABI_STEP_EXTRAS */
    const int *const    *table;   /* [n] or NULL: row r's sequence's block ids,
                                   * valid up to pos[r] / DV_KV_BLOCK; rows of
                                   * one sequence share the pointer. Read during
                                   * begin only. Set only for a part whose
                                   * kv_blocks op is non-zero; NULL: the fixed
                                   * table of slot[r]. ABI DV_ABI_PAGED_KV */
    const int *const    *table_swa;   /* [n] or NULL: as table, for the sliding
                                   * layers' blocks; entries below the row's
                                   * window less DV_SWA_MARGIN may be -1 (given
                                   * back). Set only for a part whose
                                   * kv_blocks_swa op is non-zero. ABI
                                   * DV_ABI_SWA_BLOCKS */
} DvStep;

typedef enum { DV_ATTN_HEAD = 0, DV_ATTN_GQA = 1 } DvAttention;

/* A part's KV as kv_read and kv_write move it (ABI DV_ABI_KV_IO): per
 * position, for each of its layers l0..l1-1, K then V, each n_kv_heads x
 * head_dim elements in head order, in the part's own element type, whatever
 * layout the device keeps them in:
 *   DV_KV_F32  4-byte floats
 *   DV_KV_F16  IEEE halves
 *   DV_KV_Q8   per 32 elements an F16 scale then 32 int8 codes (34 bytes),
 *              the value code * scale; head_dim is a multiple of 32
 * A move between parts of one type copies bytes; dv_kv_to_f32 and
 * dv_kv_from_f32 convert for everything else (a disk checkpoint keeps the
 * parts' type when they share one, else F32: kv_disk.h's KvDiskKvType). */
typedef enum { DV_KV_F32 = 0, DV_KV_F16 = 1, DV_KV_Q8 = 2 } DvKvType;

typedef struct {
    int    type;            /* DvKvType */
    int    l0, l1;          /* the part's layers */
    int    n_kv_heads, head_dim;
    size_t bytes_per_pos;   /* (l1 - l0) x 2 x n_kv_heads x head_dim elements in type */
} DvKvIo;

/* One prompt chunk for a prefill device (ABI 10, docs/design/npu-openvino.md):
 * n rows of one sequence at positions pos0 .. pos0 + n - 1 through every
 * layer. The sequence's KV stays where it is (the host's): the device reads
 * the past through kv_get and hands the rows' K and V back through kv_put,
 * both on the caller's thread, inside prefill_begin and prefill_end. */
typedef struct {
    int          n, pos0;
    const float *x;      /* [n][dim] the rows' embeddings */
    /* Layer l's K (v 0) or V (v 1) at positions [0, pos0) into out, laid out
     * [n_kv_heads][stride][head_dim] (stride >= pos0; the rest untouched). */
    void (*kv_get)(void *ud, int l, int v, float *out, int stride);
    /* Layer l's K or V of the chunk's n rows from src, laid out
     * [n_kv_heads][stride][head_dim], position pos0 + r at row r. */
    void (*kv_put)(void *ud, int l, int v, const float *src, int stride);
    void        *ud;
} DvPrefill;

/* One run of an encoder's layers (enc_run, ABI 9): rows x [n][dim] of
 * several sequences one after the other, run through layers [l0, l1) of
 * the encoder (head 0) or of the decision head's blocks (head 1) in
 * place. Row r attends to rows [lo[r], hi[r]) (its own sequence) and, on
 * a windowed layer, only to those within the window; pos[r] is its
 * position within its sequence (RoPE). aborted (NULL: never) is polled
 * between the device's submits; it must be thread-safe and sticky. */
typedef struct {
    int          n;
    float       *x;
    const int   *lo, *hi, *pos;
    int          head, l0, l1;
    int        (*aborted)(void *arg);
    void        *abort_arg;
} DvEncStep;

typedef struct DvBackendOps {
    uint32_t    size;             /* sizeof(DvBackendOps) */
    uint32_t    abi;              /* DV_BACKEND_ABI */
    const char *name;             /* "cpu", "vulkan" */

    /* Devices this backend sees, one "i: name (type)" line each, into buf.
     * Returns the count, or -1 when the runtime is unusable (reason in buf). */
    int         (*list)(char *buf, size_t cap);
    /* index -1: the backend's default device. NULL with a reason in err. */
    DvDevice   *(*open)(int index, char *err, size_t err_cap);
    void        (*close)(DvDevice *d);
    const char *(*device_name)(const DvDevice *d);
    size_t      (*device_memory)(const DvDevice *d);   /* local memory, bytes; 0 = host RAM */

    /* NULL when the backend can run every layer of this model, else why not
     * (the engine checks first that the model can be served batched). */
    const char *(*supported)(const DvDevice *d, const Config *cfg,
                             const TransformerWeights *w, const MoEConfig *mc);
    /* Places layers [spec->l0, spec->l1) of the model on the device (weights
     * uploaded or mapped, KV and scratch allocated). NB: cfg and the
     * weights must outlive the part (the GPU modules keep both pointers and
     * read cfg at every step). NULL with a reason in err. */
    DvPart     *(*part_create)(DvDevice *d, const Config *cfg, const TransformerWeights *w,
                               const DvPartSpec *spec, char *err, size_t err_cap);
    void        (*part_free)(DvPart *p);
    size_t      (*part_memory)(const DvPart *p);       /* device bytes it holds */
    /* Device bytes the KV cache of layers [l0, l1) takes per position per
     * slot, at the element size part_create will use: what a caller sizes
     * the context by before it creates the part. */
    size_t      (*kv_bytes_per_pos)(const DvDevice *d, const Config *cfg, const MoEConfig *mc,
                                    int l0, int l1);

    /* Starts one step. Returns 0 with *fence_fd a pollable fd that becomes
     * readable when the step is done (the caller closes it), or -1 in
     * *fence_fd when the step already finished; -1 on failure. One step in
     * flight per part: the next begin needs the previous end. */
    int         (*begin)(DvPart *p, const DvStep *s, int *fence_fd);
    /* After the fence: the step's output, valid until the next begin. The
     * last part: the wanted rows' logits, packed, [n_want][vocab] (NULL when
     * no row wanted logits; step_failed then says whether the step ran). Any
     * other part: [n][dim] hidden states. NULL on a device error. */
    float      *(*end)(DvPart *p);

    /* Attention kernel choice; -1 when the part cannot use kind. */
    int         (*set_attention)(DvPart *p, DvAttention kind);
    DvAttention (*attention)(const DvPart *p);

    /* Device time inside steps and the number of steps, since part_create. */
    void        (*busy)(const DvDevice *d, unsigned long long *busy_ns,
                        unsigned long long *steps);

    /* The most rows (rows .. max_rows) a step of the part may have and
     * still run every kernel a step of `rows` rows runs, so each row gets
     * the bits it gets in the smaller step: how far draft rows may grow a
     * decode step without changing its text (ROADMAP 3.18). ABI 7. */
    int         (*same_kernel_rows)(const DvPart *p, int rows);

    /* The device's driver and its version as one line into buf ("" when
     * there is none, as for the CPU): a driver update changes a device's
     * speed, so --placement auto's cached decision is keyed by it. ABI 8. */
    void        (*device_driver)(const DvDevice *d, char *buf, size_t cap);
    /* 1 when the device's memory is the host's RAM (an integrated GPU, a
     * software device), so what a part holds there comes out of the RAM
     * the host has free; 0 for a device with memory of its own. ABI 8. */
    int         (*device_host_memory)(const DvDevice *d);
    /* Bytes free on the device's memory now (Vulkan VK_EXT_memory_budget,
     * cudaMemGetInfo; host RAM for the CPU), 0 when it cannot say: what a
     * caller sizes a part by before it creates it. ABI 8. */
    size_t      (*device_free)(const DvDevice *d);

    /* Encoder models (ABI 9; NULL where the backend runs none): the
     * layers of ew (encoder and decision head) uploaded to the device.
     * NULL with the reason in err; ew must outlive it. Scratch grows with
     * the longest run. Without them (NULL, or an older module's shorter
     * table) an encoder model refuses --device; nothing falls back to the
     * CPU. */
    DvEnc      *(*enc_create)(DvDevice *d, const EncoderWeights *ew, char *err, size_t err_cap);
    void        (*enc_free)(DvEnc *e);
    size_t      (*enc_memory)(const DvEnc *e);   /* device bytes it holds */
    /* Runs s's layers and waits for them. Returns 0 (s->x holds the
     * result), 1 when s->aborted stopped it, or -1 on a device error or
     * out of device memory; s->x is unchanged unless it returns 0. */
    int         (*enc_run)(DvEnc *e, const DvEncStep *s);

    /* Prefill devices (ABI 10): a part that runs prompt chunks of one
     * sequence and keeps no KV (an NPU: docs/design/npu-openvino.md); NULL
     * in every other backend, whose parts run DvSteps. Created with l0 0,
     * l1 the layer count and max_rows the largest chunk. prefill_begin
     * returns 0 when the chunk started, 1 when the part cannot take it now
     * (no graph compiled yet for its rows or past: run it elsewhere), -1 on
     * failure (nothing of the chunk was written: the caller may run it
     * elsewhere too). prefill_end waits for it, hands its K and V over (kv_put)
     * and returns the rows' hidden states after the last layer, before the
     * final norm, [n][dim], valid until the next begin; NULL on failure.
     * One chunk in flight per part. prefill_begin may hand the host the
     * chunk's wait (DvHost.wait_offload, from dv_part_prefill_begin's
     * caller only): the host then runs it off the device thread and calls
     * prefill_end once it returned, and prefill_end does not wait again. */
    int         (*prefill_begin)(DvPart *p, const DvPrefill *s);
    const float *(*prefill_end)(DvPart *p);

    /* The device bytes part_create would take for spec, all but its KV
     * (kv_bytes_per_pos x n_slots x max_seq) and the copies a part makes
     * only from memory left over (CUDA's F16 copies for cuBLAS): weights
     * as the device stores them, norms, scratch for max_rows rows, the
     * classifier on the last part. 0 when the backend cannot say; the
     * caller then estimates from the file. What a caller sizes the
     * context by (cli/device_multi.c). NULL in backends without it.
     * ABI 12. */
    size_t (*part_fixed_bytes)(const DvDevice *d, const Config *cfg, const TransformerWeights *w,
                               const DvPartSpec *spec);

    /* Tensor parallel (ABI 12, ROADMAP 5.6; NULL in backends without it;
     * n is 2 to DV_TP_MAX):
     * layers [spec->l0, spec->l1) over the n devices d[0..n-1] of this
     * backend as one part, each layer's attention heads and FFN rows split
     * over them and their partial sums all-reduced after the attention
     * output and the FFN down projections. The part's begin, end and the
     * rest work as any part's, on one thread; part_free frees it, not the
     * devices. tp_supported says why a model cannot split over n devices
     * (NULL when it can). tp_fixed_bytes and tp_kv_bytes_per_pos are
     * part_fixed_bytes and kv_bytes_per_pos for device `rank` of the n. */
    const char *(*tp_supported)(const Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                                int n);
    DvPart *(*part_create_tp)(DvDevice *const *d, int n, const Config *cfg,
                              const TransformerWeights *w, const DvPartSpec *spec, char *err,
                              size_t err_cap);
    size_t (*tp_fixed_bytes)(const Config *cfg, const TransformerWeights *w, const DvPartSpec *spec,
                             int rank, int n);
    size_t (*tp_kv_bytes_per_pos)(const Config *cfg, const MoEConfig *mc, int l0, int l1, int rank,
                                  int n);

    /* The MoE split (ABI 13; NULL where the backend has none): NULL when
     * the device can run this model with the FFN of every routed-expert
     * layer on the host (DvPartSpec.host_ffn), else why not. When the
     * device also runs experts itself (supported() accepts the model), a
     * part may leave some MoE layers' FFN on the device. */
    const char *(*host_ffn_supported)(const DvDevice *d, const Config *cfg,
                                      const TransformerWeights *w, const MoEConfig *mc);

    /* After a step of p failed (begin -1, or end NULL where output was
     * due): 1 when p's device is lost (a GPU reset, VK_ERROR_DEVICE_LOST, a
     * sticky CUDA error), so no later step on it can succeed and only a new
     * process brings the device back; 0 for a step error the next step may
     * not repeat. Asked only after a failure. ABI 16 (DV_ABI_DEVICE_LOST);
     * NULL: never lost. */
    int (*device_lost)(const DvPart *p);
    /* A slot's KV by position (ABI DV_ABI_KV_IO; NULL where the backend
     * has none): kv_io_info describes it (DvKvIo); kv_read copies
     * positions [p0, p1) of slot `slot` out to dst ((p1 - p0) x
     * bytes_per_pos bytes), kv_write copies them in from src. 0 <= p0 <
     * p1 <= max_seq. On the part's device thread, between steps (no step
     * in flight). Return 0, or -1 (an argument out of range, a device
     * error); a failed write leaves those positions undefined. */
    int (*kv_io_info)(const DvPart *p, DvKvIo *info);
    int (*kv_read)(DvPart *p, int slot, int p0, int p1, void *dst);
    int (*kv_write)(DvPart *p, int slot, int p0, int p1, const void *src);
    /* The device bytes enc_run takes beyond enc_memory's weights for a
     * run of n rows (its scratch: what enc_memory grows by during such a
     * run). ABI DV_ABI_ENC_SCRATCH; NULL where the backend has no
     * encoder. */
    size_t (*enc_scratch_bytes)(const DvEnc *e, int n);
    /* After end returned NULL for a step of the last part whose rows
     * wanted no logits (a prompt chunk before its last row): 1 when that
     * step failed (its submission, or a fence that signalled an error:
     * i915 cancels a request past its 20 s timeout), 0 when it ran. ABI
     * DV_ABI_STEP_STATUS; NULL: never asked, such a step counts as run. */
    int (*step_failed)(DvPart *p);
    /* After end, on the last part: one int per wanted row, in end's order,
     * the row's greedy token id where its want was 2 and the part took the
     * argmax itself (sampling/argmax.c's pick, its tie rule included, over
     * the row with its DvStep.mask ids at -inf), else -1, and end then holds
     * that row's logits in its place as before. A row with an id has
     * nothing in end's buffer worth reading. NULL: no ids this step (every
     * wanted row's logits are in end's). Valid until the next begin. ABI
     * DV_ABI_END_IDS; NULL op: the host sends no 2. */
    const int *(*end_ids)(DvPart *p);
    /* A recurrent model's draft undo (Qwen3.5's Gated DeltaNet state on the
     * part; NULL where the part has none). seq_arm before a step: slot's
     * rows at positions [p0, p0 + n) in it are drafts (n 0: none), at most
     * 8, after the slot's decode row. seq_settle after that step: the slot's
     * state as if only the first keep drafts had run. On the part's device
     * thread, between steps. 0, or -1 (the next step's text would then not
     * be the one without drafts: the host ends the slot's job). A part that
     * cannot undo (the Vulkan MoE split's) fails every seq_arm, a disarm
     * too: the host probes it with a disarm of slot 0 before the first step.
     * ABI DV_ABI_SEQ_ROLLBACK. */
    int (*seq_arm)(DvPart *p, int slot, int p0, int n);
    int (*seq_settle)(DvPart *p, int slot, int keep);
    /* The kernels the part runs, as one line into buf: space-separated
     * key=value pairs, a key of [a-z0-9_] and a value of [a-z0-9_.:+-]
     * (no spaces, no '='), the same keys for the same part every time.
     * A switch is "on" or "off:<why>", the why being "device" (the
     * device or driver lacks it), "build" (the module holds no code for
     * this device), "weights" (no weight of the part reaches it), "shape"
     * (the model's shape: a head width or layers the kernel does not
     * take), or the environment variable that turned it off. The keys:
     *   cpu_copy (the CPU): runtime.model_kernels, lower case;
     *   coopmat, int8_coopmat, idot (Vulkan): f16 and int8 cooperative
     *     matrices, integer dot products;
     *   cublaslt (CUDA): "on" when every weight the prompt rows run on
     *     cuBLAS has its shape's fixed cuBLASLt algorithm, "partial" when
     *     some do (cublasGemmEx picks the others' per step); int8_mma:
     *     the int8 tensor-core GEMV of Q8_0 weights; kq_gemm: the F16
     *     tensor-core GEMM that decodes K-quant and 8-bit blocks itself
     *     (steps up to 32 rows); mma_attention: runs of prompt rows'
     *     attention on the tensor cores;
     *   prompt_<type> (both): for each weight type on the part's device
     *     (f32, f16, q8_0, q4_0, q5_0, q5_1, q4_k, q5_k, q6_k, mxfp4,
     *     tr, tern), the kernel the prompt rows of a step of max_rows
     *     rows run it on, several joined by '+' where weights of one type
     *     differ;
     *   experts_prompt, experts_decode (a part that runs routed experts,
     *     its own or the MoE split's streamed ones; decode only for its
     *     own): what a step's prompt rows and a one-row decode step run
     *     them on: CUDA's gemm (F16 tensor cores), kq8 (K-quants on 8-bit
     *     activations) or gemv, joined by '+' where layers differ;
     *     Vulkan's moe_mv or moe_mm; experts_cached=hx (CUDA): the MoE
     *     split's expert cache, which runs the host's arithmetic.
     * ABI DV_ABI_PART_KERNELS; NULL: unknown (dv_part_kernels). */
    void (*part_kernels)(const DvPart *p, char *buf, size_t cap);
    /* The DV_STEP_* features p applies to a step's rows from
     * DvStep.extras; for each one it does not, why (a static string, the
     * feature's name in it) into why[0] (LoRA) and why[1] (steering) when
     * why is not NULL. ABI DV_ABI_STEP_EXTRAS; NULL: none
     * (dv_part_step_extras). */
    unsigned (*step_extras)(const DvPart *p, const char *why[2]);
    /* A draft's hidden rows (ABI DV_ABI_HIDDEN_ROWS; NULL where the backend
     * has none). set_taps, between steps (none in flight): from then on each
     * step also keeps, for every row, the part's hidden state at each of
     * tap[0..n): the input of layer tap[j] (l0 <= tap[j] < l1; Qwen4: the
     * mean of its hc streams there), or DV_TAP_HC_OUT / DV_TAP_NORM_OUT on
     * the last part. 0, or -1 when the part cannot (n 0: taps off).
     * end_taps, after end (or after a step that wanted no logits): the
     * step's rows in its order, each row its taps side by side
     * ([n_rows][sum of widths]: dim a layer input or DV_TAP_NORM_OUT, hc *
     * dim DV_TAP_HC_OUT), valid until the next begin; NULL when the step
     * failed or no taps are set. */
    int (*set_taps)(DvPart *p, const int *tap, int n);
    const float *(*end_taps)(DvPart *p);
    /* A DFlash draft on the part's device (ABI DV_ABI_DEVICE_DRAFT; NULL
     * where the backend has none; DvPartSpec.draft asks part_create for one).
     * draft_bytes: the device memory spec->draft takes beside a part of
     * spec's shape, its weights and its KV for the part's slots and
     * positions (0: none). draft_ctx, after end of a step that
     * kept the draft's taps (set_taps): the context rows of n of the step's
     * rows, row k from step row rows[k] into slot slot[k] at position
     * pos[k]; queued, 0 or -1. draft_block: dflash_propose's block pass for
     * nb slots (anchor[b] at pos0[b] of slot[b], then masks) through the
     * draft and p's head, the argmax of rows 1 .. want[b] of each into ids
     * in block order; waits, returns the ids given or -1. */
    size_t (*draft_bytes)(const DvDevice *d, const DvPartSpec *spec);
    int (*draft_ctx)(DvPart *p, const int *rows, const int *pos, const int *slot, int n);
    int (*draft_block)(DvPart *p, const int *anchor, const int *pos0, const int *slot,
                       const int *want, int nb, int *ids);
    /* The blocks of DV_KV_BLOCK positions part p holds over its layers
     * when it pages (DvPartSpec.kv_blocks > 0 and the part took it), 0
     * when it keeps the fixed table (DvStep.table). ABI DV_ABI_PAGED_KV;
     * NULL: 0. */
    int (*kv_blocks)(const DvPart *p);
    /* Copies positions [0, n) of block src into block dst (n at most
     * DV_KV_BLOCK), every layer's K and V (an MLA part's one row), on the
     * part's device, in order before the part's next step: a cache hit
     * whose match ends inside a registered block takes a private copy of
     * its first n rows and writes past them. The part must not be in a
     * step (the caller holds it). 0, or -1 (src or dst out of range, or a
     * failed copy). ABI DV_ABI_PAGED_KV; NULL: no such hit. */
    int (*kv_block_copy)(DvPart *p, int src, int dst, int n);
    /* The sliding layers' blocks part p holds when it pages them apart
     * (DvPartSpec.kv_blocks_swa > 0 and the part took it), 0 when every
     * layer is in its kv_blocks. The host makes no kv_block_copy call to
     * such a part. ABI DV_ABI_SWA_BLOCKS; NULL: 0. */
    int (*kv_blocks_swa)(const DvPart *p);
    /* The share of kv_bytes_per_pos that layers [l0, l1)'s sliding-window
     * layers take, when a part of them would keep those in blocks of their
     * own (DvPartSpec.kv_blocks_swa); 0 when it would keep one kind. ABI
     * DV_ABI_SWA_BLOCKS; NULL: 0. */
    size_t (*kv_bytes_per_pos_swa)(const DvDevice *d, const Config *cfg, const MoEConfig *mc,
                                   int l0, int l1);
} DvBackendOps;

/* DvBackendOps.set_taps' ids beside a layer-input index: Qwen4's hc streams
 * after the last layer, before the head's mixer ([hc * dim] a row, the
 * stream of the MTP block's pairing), and the hidden after the final norm
 * ([dim] a row, a nextn layer's pairing). Valid on the last part only. */
#define DV_TAP_HC_OUT (-1)
#define DV_TAP_NORM_OUT (-2)

/* DvHostFfn.stream_rows' "the device's fixed count" (row 5-259). A module
 * of an older ABI reads it as a measurement request, as -1. */
#define DV_STREAM_FIXED (-2)

/* Where a MoE split's prompt steps stream their host layers' experts to a
 * GPU of its own memory (row 5-259): k rows for each expert a row's picks
 * leave unread, k x ne / top_k, at least 8; k is 16, or 8 for MXFP4
 * experts (mxfp4), whose multiply-adds the host runs at about half the
 * rate of Q4_K's (the probe's host times at 64 rows on floki: GPT-OSS-20B
 * 83-128 GMAC/s, Qwen3-30B-A3B Q4_K_M 147-218). A streamed layer copies all ne experts once
 * a step, where the host runs rows x top_k picks, so the copy pays from a
 * row count that grows with ne / top_k and with the host's rate. Crossovers the probe measured on
 * an RTX 3070 Ti Laptop beside an i7-12800H (60 starts, the probe being
 * the count before): Qwen3-30B-A3B Q4_K_M (128 experts, top 8) 256 (128
 * once), GPT-OSS-20B (32, top 4) 64 (32 twice), Qwen3-0.9B-A0.6B (2, top
 * 2) 8 to 64. A device whose memory is the host's RAM gets 0: streaming
 * there never won (arnold's UHD 630). */
static inline int dv_stream_rows_fixed(int ne, int top_k, int mxfp4, int host_memory) {
    if (host_memory || ne <= 0 || top_k <= 0) return 0;
    const int r = (mxfp4 ? 8 : 16) * ne / top_k;
    return r < 8 ? 8 : r;
}

/* 1 when ops' table (a module of an older ABI may have a shorter one)
 * holds a non-NULL op `field`. */
#define dv_op_has(ops, field) \
    ((ops)->size >= offsetof(DvBackendOps, field) + sizeof((ops)->field) && (ops)->field != NULL)

/* The size of the oldest table the host loads (DV_BACKEND_ABI_MIN): every
 * op up to same_kernel_rows. */
#define DV_BACKEND_OPS_MIN_SIZE (offsetof(DvBackendOps, same_kernel_rows) + sizeof(void (*)(void)))

/* Whether only the KV of rows that wanted no logits may outlive a request
 * on ops' parts: the CUDA module (and HIP, the same source) runs a row that
 * wants logits on other kernels than a prompt row that wants none
 * (cu_model.c stage_meta), so the two leave other bits for the same token
 * at the same position. The CPU's kernels are the same for both. Where a
 * prompt row's bits follow its step's row count, the rule would cost time
 * and still not give a cold run's answer: Vulkan, and a part beside a MoE
 * split (host_experts: some layer's experts run on the host), which runs
 * the experts of long prompt steps on the device and of short ones on the
 * host. That holds for every split, streaming now or not, since a split
 * without room for its buffers does not stream. */
static inline int dv_keeps_prompt_rows(const DvBackendOps *ops, int host_experts) {
    return !host_experts && (strcmp(ops->name, "cuda") == 0 || strcmp(ops->name, "hip") == 0);
}

/* Whether d's memory is host RAM (DvBackendOps.device_host_memory); 0
 * when the module predates the op. */
static inline int dv_device_host_memory(const DvBackendOps *ops, const DvDevice *d) {
    return dv_op_has(ops, device_host_memory) ? ops->device_host_memory(d) : 0;
}

/* Bytes free on d now (DvBackendOps.device_free); 0 (not known) when the
 * module predates the op. */
static inline size_t dv_device_free(const DvBackendOps *ops, const DvDevice *d) {
    return dv_op_has(ops, device_free) ? ops->device_free(d) : 0;
}

/* Part p's kernels (DvBackendOps.part_kernels) into buf; "" (unknown)
 * when ops' module has no such op. */
static inline void dv_part_kernels(const DvBackendOps *ops, const DvPart *p, char *buf,
                                   size_t cap) {
    if (cap) buf[0] = '\0';
    if (dv_op_has(ops, part_kernels) && cap) ops->part_kernels(p, buf, cap);
}

/* The DV_STEP_* features part p applies (DvBackendOps.step_extras), why[]
 * set for the others; 0 with "<module> parts do not" reasons when ops'
 * module has no such op (an older module, the isolate proxy). */
static inline unsigned dv_part_step_extras(const DvBackendOps *ops, const DvPart *p,
                                           const char *why[2]) {
    if (why) {
        why[0] = "LoRA adapters do not run on this backend's parts";
        why[1] = "steering does not run on this backend's parts";
    }
    return dv_op_has(ops, step_extras) ? ops->step_extras(p, why) : 0u;
}

/* Appends "key=value" to a part_kernels line in buf (a space before it
 * unless buf is empty), cut at cap. */
static inline void dv_kernels_add(char *buf, size_t cap, const char *key, const char *value) {
    size_t n = strlen(buf);
    if (n + 1 < cap) snprintf(buf + n, cap - n, "%s%s=%s", n ? " " : "", key, value);
}

/* The DvPartSpec.attention to give a part of ops's module for `want` (the
 * --gpu-attention kind): want for a module of ABI DV_ABI_PART_ATTENTION
 * or later, else DV_ATTN_HEAD, which such a module's create took anyway
 * (it never reads the field); its caller switches the part after create
 * (set_attention). */
static inline int dv_spec_attention(const DvBackendOps *ops, int want) {
    return ops && ops->abi >= DV_ABI_PART_ATTENTION ? want : DV_ATTN_HEAD;
}

/* d's driver line (DvBackendOps.device_driver) into buf, or "unknown" when
 * the module predates the op. */
static inline void dv_device_driver(const DvBackendOps *ops, const DvDevice *d, char *buf, size_t cap) {
    if (dv_op_has(ops, device_driver)) ops->device_driver(d, buf, cap);
    else snprintf(buf, cap, "unknown");
}

/* The function a module exports under DV_BACKEND_ENTRY_SYMBOL. Returns its
 * ops, or NULL with the reason in err when it cannot serve this host
 * (dv_host_refused). */
typedef const DvBackendOps *(*DvBackendEntryFn)(const DvHost *host, uint32_t abi, char *err,
                                                size_t err_cap);

/* For a module's entry, before it touches the host: whether host is the
 * ABI and the build `mine` (the module's DV_BUILD_THIS) was made for.
 * Returns 0, or 1 with the reason in err, naming the field that differs. */
static inline int dv_host_refused(const DvHost *host, uint32_t abi, const DvBuild *mine,
                                  char *err, size_t err_cap) {
    /* A newer host loads this module (DV_BACKEND_ABI_MIN); an older one
     * lacks what it was built for. */
    if (abi < DV_BACKEND_ABI || !host || host->abi < DV_BACKEND_ABI || host->size < sizeof(DvHost)) {
        snprintf(err, err_cap, "built for backend ABI %d, this davros has %u: rebuild the module",
                 DV_BACKEND_ABI, (unsigned)abi);
        return 1;
    }
    const DvBuild *h = &host->build;
    static const char *const name[5] = { "Config", "TransformerWeights", "MoEConfig", "EncoderWeights",
                                         "EncLayer" };
    const uint32_t want[5] = { mine->config_size, mine->weights_size, mine->moe_config_size,
                               (uint32_t)sizeof(EncoderWeights), (uint32_t)sizeof(EncLayer) };
    const uint32_t got[5] = { h->config_size, h->weights_size, h->moe_config_size, host->encoder_size,
                              host->enc_layer_size };
    for (int i = 0; i < 5; i++)
        if (want[i] != got[i]) {
            snprintf(err, err_cap, "built against a %s of %u bytes, this davros has %u: rebuild "
                     "the module with this davros", name[i], (unsigned)want[i], (unsigned)got[i]);
            return 1;
        }
    if (!h->id || strcmp(h->id, mine->id) != 0) {
        snprintf(err, err_cap, "built by davros %s, this is davros %s: use the module built with "
                 "this davros", mine->id, h->id ? h->id : "(unknown)");
        return 1;
    }
    return 0;
}

/* The backend called name: "cpu" (built in) or a module davros-<name>.so,
 * the first candidate that loads and accepts this host (backend.c has the
 * search order). NULL with a reason in err ("davros-vulkan.so not found
 * next to the binary or in $DAVROS_BACKEND_PATH", or why the first
 * candidate failed). A module stays loaded for the life of the process. */
const DvBackendOps *dv_backend_load(const char *name, char *err, size_t err_cap);

/* The built-in CPU backend. */
const DvBackendOps *dv_backend_cpu(void);

/* One step through parts 0 .. n-1 of a model, in layer order (2026-11-15):
 * part 0 gets s's tokens, each later part the previous part's hidden
 * states, and only the last part sees s->want. Every part but the last is
 * run to its end here (its fence waited for on this thread); the last is
 * begun and its fence returned in *fence_fd, as begin does: the caller
 * waits on it and calls the last part's end. Returns 0, or -1 when a part
 * failed. NB: the parts do not overlap yet (ROADMAP 5.4). */
int dv_parts_begin(const DvBackendOps *const *ops, DvPart *const *part, int n, const DvStep *s,
                   int *fence_fd);

/* Waits for a fence fd from begin (60 s at most) and closes it. Returns 0,
 * or -1 when it did not signal. A fence is a pollable sync_file, which only
 * Linux has; elsewhere begin returns -1 and nothing calls this with an fd. */
int dv_fence_wait(int fd);

/* dv_fence_wait with a limit of timeout_ms (-1: none). */
int dv_fence_wait_ms(int fd, int timeout_ms);

/* A step in flight: the fence begin returned (fd >= 0), or the wait a module
 * handed over (fn), or neither (the step is done, or end waits). */
typedef struct {
    int       fd;
    DvWaitFn  fn;
    void     *arg;
} DvFence;

#define DV_FENCE_NONE { -1, NULL, NULL }

/* ops->begin(p, s, ...), taking the module's wait into *f (DvHost.
 * wait_offload) as well as its fence fd: for a caller that waits for the
 * step off the device thread. Any other caller's begin gets no wait
 * offload, and end waits. Returns begin's result. */
int dv_part_begin(const DvBackendOps *ops, DvPart *p, const DvStep *s, DvFence *f);

/* ops->prefill_begin(p, s), taking the module's wait into *f as
 * dv_part_begin does (a prefill part has no fence fd: f->fd stays -1).
 * With f->fn set, the caller waits for the chunk (dv_fence_wait_any, or the
 * engine's waiter) before prefill_end, which then does not wait. Returns
 * prefill_begin's result; f holds no wait unless it returned 0. */
int dv_part_prefill_begin(const DvBackendOps *ops, DvPart *p, const DvPrefill *s, DvFence *f);

/* Waits for *f with a limit of timeout_ms (-1: none) on this thread and
 * releases it (closes the fd). Returns 0, or -1 when it did not complete
 * or the device failed it. */
int dv_fence_wait_any(DvFence *f, int timeout_ms);

/* The host table dv_backend_load hands a module (for tests that link a
 * backend's objects instead of loading it). */
const DvHost *dv_backend_host(void);

/* --device-cache-mb for DvHost.device_cache_bytes: mb > 0 caps a module's
 * compiled-graph cache at mb MiB, 0 turns the cap off, -1 (the default)
 * leaves the module's own default cap. Set before a module loads. */
void dv_backend_set_device_cache_mb(long long mb);
/* What dv_backend_set_device_cache_mb() was given (-1: never). */
long long dv_backend_device_cache_mb(void);

/* The pool DvHost.run_par uses on one device thread. dv_par_pool_bind
 * names it the calling thread's (NULL unbinds): the device thread binds
 * its worker's at start and unbinds it before it returns, and run_par
 * makes the pool at its first call there. dv_par_pool_free frees it and
 * may run only once that thread has stopped calling run_par (after the
 * join). A zeroed DvParPool is an unused one. */
typedef struct DvParPool DvParPool;
struct DvParPool {
    struct xtc_par *par;
    int             failed;   /* the pool could not be made: run_par runs none here */
};
void dv_par_pool_bind(DvParPool *pool);
void dv_par_pool_free(DvParPool *pool);

/* Bytes n elements of DvKvType type take (Q8: n a multiple of 32), and
 * the conversions to and from F32 for KV that kv_read and kv_write move
 * (DvKvIo): to_f32 reads n elements of src into dst, from_f32 writes n
 * floats as type (F16 and Q8 round to nearest; Q8's scale is amax / 127).
 * Return 0, or -1 for an unknown type or a Q8 n that is not a multiple of
 * 32. */
size_t dv_kv_bytes(int type, size_t n);
int    dv_kv_to_f32(int type, const void *src, size_t n, float *dst);
int    dv_kv_from_f32(int type, const float *src, size_t n, void *dst);

#endif /* DAVROS_BACKEND_BACKEND_H */
