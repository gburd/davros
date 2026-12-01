#ifndef DAVROS_TRANSFORMER_MOE_STREAM_H
#define DAVROS_TRANSFORMER_MOE_STREAM_H

/*
 * transformer/moe_stream: a model's routed experts read from its file into
 * a bounded cache (--expert-stream, --expert-cache-mb; ROADMAP 5.8).
 *
 * moe_stream_attach builds the cache (memory/expert_cache.h) for a loaded
 * GGUF MoE model and hangs it on TransformerWeights.expert_stream; the MoE
 * forward pass (moe_ffn.c) then takes each layer's picked experts from the
 * cache instead of the mapping, and the routed bytes stay out of the page
 * cache. The rest of the model (attention, norms, router, embeddings, the
 * head, dense layers) stays in the mapping as before.
 */

#include "core/config.h"
#include "core/gguf_reader.h"
#include "core/moe_config.h"
#include "core/weights.h"
#include "memory/expert_cache.h"

#include <stddef.h>
#include <stdint.h>

typedef struct MoeStream MoeStream;

typedef struct {
    size_t cache_bytes;   /* --expert-cache-mb in bytes; 0: auto (free RAM) */
    int    direct;        /* O_DIRECT reads where the file system allows it */
    int    prefetch;      /* read the next layer's predicted experts ahead */
    int    engines;       /* forward passes that share the cache (--engines; 0: 1) */
    int    step_rows;     /* rows one pass may carry (--max-batched-tokens; 0: 1) */
} MoeStreamOpts;

/* Why `w` cannot stream its experts (a message for the user), or NULL when
 * it can: a GGUF MoE model whose routed experts are kept quantized in the
 * mapping, in types the fused expert kernels run. */
const char *moe_stream_unsupported(const TransformerWeights *w, const Config *cfg,
                                   const MoEConfig *mc, const GGUFHeader *hdr);

/* Builds the cache over the file at `path` (whose header is hdr, and whose
 * tensor data starts at file offset data_off) and sets
 * w->expert_stream. The auto budget is what xtc_mem_avail reports after the
 * load, less the bytes the model's other tensors take and a margin, at most
 * the routed bytes. Prints the plan (one line) and returns 0, or prints the
 * reason and returns -1 (w unchanged). */
int moe_stream_attach(TransformerWeights *w, const Config *cfg, const MoEConfig *mc,
                      const GGUFHeader *hdr, const char *path, uint64_t data_off,
                      const MoeStreamOpts *o);

/* Stops the cache and clears w->expert_stream. NULL-safe. */
void moe_stream_detach(TransformerWeights *w);

/* The cache of a model, or NULL when it does not stream. */
ExpertCache *moe_stream_cache(const TransformerWeights *w);

/* 1 when the next layer's experts are predicted and read ahead. */
int moe_stream_prefetch_on(const TransformerWeights *w);

/* One line of counters (hits, misses, read MiB and rate, waits) on stderr,
 * prefixed by `what`. */
void moe_stream_report(const TransformerWeights *w, const char *what);

/* 1 when --expert-stream keeps tensor t of w's file resident (copied out
 * of the mapping at attach): the tensors the forward pass reads from the
 * mapping, that is, not the routed experts, a Hugging Face heap copy, or
 * an embedding or output table the loader decoded into its own buffers. */
int moe_stream_keeps(const TransformerWeights *w, const GGUFTensor *t);

/* The bytes of the tensors moe_stream_keeps. */
size_t moe_stream_kept_bytes(const TransformerWeights *w, const GGUFHeader *hdr);

/* Bytes of the routed experts of every layer (what streaming keeps out of
 * RAM), and of the largest one expert's three matrices. */
size_t moe_stream_routed_bytes(const GGUFHeader *hdr, int n_layers, size_t *max_expert);

#endif /* DAVROS_TRANSFORMER_MOE_STREAM_H */
