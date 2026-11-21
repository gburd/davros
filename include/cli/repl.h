#ifndef DAVROS_REPL_H
#define DAVROS_REPL_H

#include "core/config.h"
#include "core/moe_config.h"
#include "core/weights.h"
#include "core/run_state.h"
#include "tokenizer/tokenizer.h"
#include "threading/thread_pool.h"
#include "cli/args.h"
#include "cli/cli_app.h"
#include "rag/rag_context.h"  /* Phase 15 */
#include "speculative/draft_model.h"  /* Phase 18 */

/**
 * Run the interactive Read-Eval-Print-Loop (REPL), on the CLI app's request
 * proc (cli/cli_app.h): every forward pass runs as an engine job.
 *
 * @param mc     MoE config — NULL or zero-init for dense models.
 * @param rag    Optional RAG context (Phase 15).  Pass NULL to disable memory.
 * @param draft  Optional draft model (Phase 18, speculative decoding).
 *               Pass NULL to use plain generation (the default —
 *               speculative decoding is opt-in only via --draft-model).
 */
void run_repl(CliApp *app, Config *p, TransformerWeights *w,
              const MoEConfig *mc,
              RunState *s, Tokenizer *t, ThreadPool *tp,
              CliArgs *args, RagContext *rag, DraftModel *draft);

#endif // DAVROS_REPL_H
