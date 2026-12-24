#ifndef TN_CLI_MODEL_LOAD_H
#define TN_CLI_MODEL_LOAD_H

#include <stdbool.h>
#include "core/config.h"
#include "core/error.h"
#include "core/gguf_loader.h"
#include "core/gguf_reader.h"
#include "core/moe_config.h"
#include "core/run_state.h"
#include "core/src_tensor.h"
#include "core/weights.h"
#include "memory/mapped_file.h"
#include "threading/thread_pool.h"

/**
 * Phase 18 (speculative decoding), Stage 3: the GGUF model-load sequence
 * factored out of main() so it can be reused for a second (draft) model —
 * mmap -> GGUF header -> Config/MoEConfig -> weight allocation/load ->
 * KV-strategy sizing -> RunState (+ MLA/Qwen3.5/Qwen3-MoE state) allocation.
 *
 * Every field a caller needs to keep the loaded model alive and usable is
 * bundled here; `state` is heap-allocated (mirrors main()'s existing
 * `RunState *s = malloc(...)` pattern) so callers hold a stable pointer.
 */
typedef struct {
    Config config;
    TransformerWeights weights;
    MoEConfig moe_config;
    RunState *state;
    SrcModel *src;      /* the model's files (mapped .gguf, or the safetensors shards); the
                           tensor data of gguf_hdr points into it */
    SrcKind   src_kind;
    size_t    src_bytes; /* bytes of the model's files */
    GGUFHeader gguf_hdr;
    GGUFWeightStore *gguf_store; /* NULL if weights_from_gguf() didn't need one */
    int       lite;      /* a lite load (model_load_set_lite): no weights, a bare state */
} LoadedModel;

/**
 * Loads a GGUF model end-to-end; model_path may also name a Hugging Face
 * checkpoint directory (core/src_tensor.h), read as the GGUF of it. Native (raw ternary `.bin`) models are NOT
 * handled here — that format has no speculative-decoding draft-model use
 * case (Phase 18 targets GGUF-only draft models), so main()'s existing
 * native-`.bin` branch stays as its own separate inline path.
 *
 * @param out              Populated on TN_OK; left in an unspecified but
 *                          safe-to-ignore state on error (nothing needs
 *                          freeing on failure — this function cleans up
 *                          after itself on every error path).
 * @param model_path       Path to the `.gguf` file to load.
 * @param is_primary        true for the main/verifier model: prints the
 *                          usual load-progress/config/profiler output and
 *                          sizes the KV cache from currently-free RAM via
 *                          select_kv_strategy() (tn_hardware_profile_set_model_bytes()
 *                          is also only ever called for the primary model —
 *                          it measures *this* load's bytes/token for the
 *                          profiler's ceiling display, which must reflect
 *                          the verifier, not a draft model loaded alongside
 *                          it). false for a secondary (draft) model: loads
 *                          silently and sizes its context from
 *                          `max_seq_len_hint` instead of probing free RAM —
 *                          a draft model never needs a large context, and
 *                          two independent free-RAM probes during the same
 *                          startup would double-count the same headroom.
 * @param max_seq_len_hint  Only consulted when is_primary is false: the
 *                          draft model's `Config.seq_len` is clamped to
 *                          this value (clamped to at least 1) instead of
 *                          being sized by select_kv_strategy(). Ignored
 *                          when is_primary is true.
 * @param tp               Thread pool used while loading weights (passed
 *                          through to weights_from_gguf()); not owned by
 *                          this function — the caller creates and destroys
 *                          it independently of any load_gguf_model() call.
 * @param stdout_is_tty    Only consulted when is_primary is true: forwarded
 *                          to tn_progress_stage()/tn_progress_done() for
 *                          the in-place vs. line-per-stage progress output.
 */
TernaryError load_gguf_model(LoadedModel *out, const char *model_path,
                              bool is_primary, int max_seq_len_hint,
                              ThreadPool *tp, bool stdout_is_tty);

/* A load's context, from what load_gguf_model_ctx() has read: lm's
 * config (seq_len the trained length), moe_config, src_bytes, and its
 * weights, mapped. Returns the positions slot 0's state holds, or <= 0 to
 * refuse the load (the callback keeps its own reason). */
typedef int (*LoadCtxFn)(const LoadedModel *lm, void *ud);

/* load_gguf_model() for a secondary model whose context ctx_fn sizes once
 * the weights are in (a served model, row 3-125). A refusal returns
 * TN_ERR_OOM with nothing left to free. */
TernaryError load_gguf_model_ctx(LoadedModel *out, const char *model_path, LoadCtxFn ctx_fn,
                                 void *ctx_ud, ThreadPool *tp);

/**
 * Frees everything load_gguf_model() allocated into `*m` on a TN_OK return,
 * in the correct order (MLA/Qwen3.5/Qwen3-MoE run-state extras before the
 * generic RunState, weights before the GGUF store/header they may still
 * reference, mmap last) — mirrors main()'s existing end-of-program cleanup
 * sequence. Safe to call on a zero-initialized LoadedModel (e.g. if the
 * caller never successfully loaded one) since every underlying free() is
 * itself NULL/zero-safe.
 */
void loaded_model_free(LoadedModel *m);

/* With on 1, every later load in this process is lite (LoadedModel.lite),
 * except an encoder's or a reranker's: it opens the file and reads the
 * header, the Config, the MoEConfig and the context the KV sizer (or the
 * caller's LoadCtxFn) gives, and no weights: weights stays zeroed,
 * gguf_store NULL and state a RunState with only max_seq_len and kv_type
 * set. For --isolate-engine's server, whose engine process loads the
 * models whole. */
void model_load_set_lite(int on);

#endif /* TN_CLI_MODEL_LOAD_H */
