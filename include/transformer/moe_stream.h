#ifndef DAVROS_TRANSFORMER_MOE_STREAM_H
#define DAVROS_TRANSFORMER_MOE_STREAM_H

/*
 * transformer/moe_stream: a model's routed experts read from its file into
 * a bounded cache (--expert-stream, --expert-cache-mb; ROADMAP 5.8).
 *
 * moe_stream_attach builds the cache (memory/expert_cache.h) for a loaded
 * GGUF MoE model and hangs it on TransformerWeights.expert_stream; the MoE
 * forward pass (moe_ffn.c) then takes each layer's picked experts from the
 * cache instead of the mapping. The tensors the forward pass reads from the
 * mapping (attention, norms, router, the head, dense layers) are kept
 * resident (moe_stream_keeps).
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
    int    direct;        /* open for direct I/O (used when the fd reports it) */
    int    prefetch;      /* read the next layer's predicted experts ahead */
    int    engines;       /* forward passes that share the cache (--engines; 0: 1) */
    int    step_rows;     /* rows one pass may carry (--max-batched-tokens; 0: 1) */
    const char *hotlist;  /* --expert-hotlist: preload from it, or write it at detach */
    /* Beside a GPU --device (the MoE split): keep resident only what the
     * host reads, its layers' FFN tensors and the token embedding; the
     * GPU holds the rest after it read them once at its upload. */
    int    host_ffn_only;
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
 * reason and returns -1 (w unchanged). With o->hotlist naming a file that
 * exists, it then preloads the cache from it (moe_stream_hotlist_read) and
 * prints how many it read; a file it cannot use is refused (-1). */
int moe_stream_attach(TransformerWeights *w, const Config *cfg, const MoEConfig *mc,
                      const GGUFHeader *hdr, const char *path, uint64_t data_off,
                      const MoeStreamOpts *o);

/* Stops the cache and clears w->expert_stream. When the attach named a
 * hotlist file that did not exist, it first writes this run's picks there
 * (moe_stream_hotlist_write). NULL-safe. */
void moe_stream_detach(TransformerWeights *w);

/* A hotlist file: text, "davros-hotlist 1 <n_layers> <n_experts>", then one
 * "<layer> <expert> <picks>" line per expert picked at least once, the most
 * picked first. moe_stream_hotlist_write writes counts[layer * n_experts +
 * expert] so (davros_file_replace). Returns 0 or -1. */
int moe_stream_hotlist_write(const char *path, int n_layers, int n_experts,
                             const uint64_t *counts);

/* Reads a hotlist for a model of n_layers x n_experts into malloc'd
 * *layers and *experts (in the file's order; the caller frees both).
 * Returns the entry count, or -1 with the reason in err for a file that
 * is missing, unreadable, malformed or made for another shape. */
int moe_stream_hotlist_read(const char *path, int n_layers, int n_experts, int **layers,
                            int **experts, char *err, size_t err_cap);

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

/* The bytes of the tensors moe_stream_keeps; host_ffn 1: only those the
 * host reads beside a GPU (MoeStreamOpts.host_ffn_only). */
size_t moe_stream_kept_bytes(const TransformerWeights *w, const GGUFHeader *hdr, int host_ffn);

/* Bytes of the routed experts of every layer (what streaming keeps out of
 * RAM), and of the largest one expert's three matrices. */
size_t moe_stream_routed_bytes(const GGUFHeader *hdr, int n_layers, size_t *max_expert);

#endif /* DAVROS_TRANSFORMER_MOE_STREAM_H */
