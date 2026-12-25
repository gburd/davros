#ifndef TN_GGUF_LOADER_H
#define TN_GGUF_LOADER_H

#include "core/config.h"
#include "core/weights.h"
#include "core/moe_config.h"
#include "core/gguf_reader.h"
#include "core/error.h"

/* Opaque store tracking all heap buffers allocated during GGUF weight loading.
 * Pass to weights_free_gguf() after weights_free_pointers(). */
typedef struct GGUFWeightStore GGUFWeightStore;

/* Populate Config from GGUF metadata (llama.* keys). */
TernaryError config_from_gguf(Config *cfg, const GGUFHeader *hdr);

/* Populate MoEConfig from GGUF metadata for DeepSeek-V2 models.
 * Sets is_moe=false and returns TN_OK for non-deepseek2 architectures.
 * For deepseek2: reads expert counts, MLA dimensions, etc. */
TernaryError moe_config_from_gguf(MoEConfig *mc, const GGUFHeader *hdr);

/* Qwen4's MTP block file (ggml-org's mtp-*.gguf sidecar: arch qwen4exp,
 * block_count N with nextn_predict_layers 1 and only blk.<N-1>.* layer
 * tensors): rewrites hdr in place as a one-layer full-attention Qwen4 model
 * (blk.<N-1>.* as blk.0.*, its nextn.hc_head_* mixer as output_hc_*,
 * block_count 1), whose loader then also reads the block's nextn.eh_proj,
 * enorm and hnorm (Qwen4Weights.mtp_*). Returns 1 when hdr was such a file,
 * else 0 (hdr unchanged). */
int gguf_qwen4_mtp_view(GGUFHeader *hdr);

/* A DeepSeek-V3 / GLM file (arch deepseek2) with its nextn (MTP) layer,
 * blk.<N-1> with nextn_predict_layers 1: rewrites hdr in place as that
 * layer's one-layer MoE model, as gguf_qwen4_mtp_view does for Qwen4. The
 * trunk's layers are hidden (their names start with '~'), the layer's
 * nextn.shared_head_norm, shared_head_head and embed_tokens, when present,
 * replace output_norm, output and token_embd, and the loader reads its
 * nextn.eh_proj, enorm and hnorm (TransformerWeights.nextn). Returns 1
 * when hdr was such a file, else 0 (hdr unchanged). */
int gguf_nextn_view(GGUFHeader *hdr);

/* Allocate and populate TransformerWeights from a parsed GGUFHeader.
 * Supported tensor types: F32, F16, BF16 (others emit error and return TN_ERR).
 * F16/BF16 tensors are dequantized to float32 at load time (heap-allocated).
 * *store is set to a handle that must be freed with weights_free_gguf(). */
TernaryError weights_from_gguf(TransformerWeights *w, const Config *cfg,
                                const GGUFHeader *hdr, GGUFWeightStore **store);

/* The heads a server's request paths read of an encoder or a reranker
 * (the rank head's outputs and template, the decision head's cut, token
 * ids, template and temperatures), from the header alone: w->enc with its
 * shape and no layers or tables, or a causal reranker's w->rank without
 * cls.output's rows. A decoder that is no reranker gets nothing. For a
 * lite load (model_load_set_lite()); weights_free_pointers() frees them. */
TernaryError weights_heads_from_gguf(TransformerWeights *w, const Config *cfg,
                                     const GGUFHeader *hdr);

/* Number of tensors the last successful weights_from_gguf() call did not
 * use (they are also listed on stderr as a warning). */
int weights_gguf_last_unused_count(void);

/* The Q8_0 16-row form (WEIGHT_TYPE_Q8_0_R16, 2026-12-02). With defer on,
 * weights_from_gguf() keeps the Q8_0 projections it would repack as GGUF
 * rows and records them in the store; weights_gguf_r16_realize() repacks
 * those of layers [l0, l1) once the caller knows the CPU runs them (a
 * --device placement that leaves layers on the CPU). Without defer the
 * load ends with a realize of every layer. It repacks nothing where the
 * model is not resident or the range's copies do not fit the memory left
 * (gguf_loader.c, "The Q8_0 16-row form"), and returns how many it
 * repacked. The caller sets defer before the load and
 * clears it after; nothing else may run the model's layers meanwhile. */
void weights_gguf_set_r16_defer(int on);
int weights_gguf_r16_realize(GGUFWeightStore *store, int l0, int l1);

/* Free all dequantized buffers allocated by weights_from_gguf(). */
void weights_free_gguf(GGUFWeightStore *store);

#endif /* TN_GGUF_LOADER_H */
