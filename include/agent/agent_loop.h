#ifndef AGENT_LOOP_H
#define AGENT_LOOP_H

#include "core/config.h"
#include "core/weights.h"
#include "core/run_state.h"
#include "tokenizer/tokenizer.h"
#include "threading/thread_pool.h"
#include "rag/rag_context.h"
#include "cli/cli_app.h"
#include "core/moe_config.h"
#include "transformer/gen_params.h"  /* Phase 15: RagContext (may be NULL to disable) */

#ifdef __cplusplus
extern "C" {
#endif

/* The model and settings the agent runs with. */
typedef struct {
    const Config             *cfg;
    const TransformerWeights *w;
    const MoEConfig          *mc;
    RunState                 *s;
    Tokenizer                *tok;
    ThreadPool               *tp;
    const GenerationParams   *gp;          /* sampling (the CLI's flags) */
    int                       max_tokens;  /* generated tokens over every round */
    RagContext               *rag;         /* Phase 15; NULL or disabled: no memory */
    /* Sessions on the checkpoint store (--kv-disk-dir, ROADMAP 3.15): with
     * kv_store set, every round may load its KV from disk, and save_as
     * (a session name, or NULL) writes the conversation to
     * <sessions_dir>/<save_as>.agent.json and its KV to the store when the
     * loop ends. resume (a name, or NULL) starts from that file's
     * conversation, the prompt appended to it. */
    struct KvStore           *kv_store;
    const char               *sessions_dir;
    const char               *save_as;
    const char               *resume;
} AgentModel;

/**
 * Run an agentic generation loop on the CLI app's request proc
 * (cli/cli_app.h): the generation runs as engine jobs, and the tags the
 * model writes (<exec>, <save_memory>, <search_memory>) are acted on
 * between them, their results appended to the conversation.
 *
 * @return 0 on success, -1 when a round failed (a --remote-layers worker
 *         gone, the engine down) or a session could not be read or written.
 */
int run_agent_loop(CliApp *app, const AgentModel *m, const char *prompt);

/* Prompt the user for approval of a command. Returns 1 if approved, 0 otherwise. */
int user_approval_prompt(const char *cmd);

#ifdef __cplusplus
}
#endif

#endif /* AGENT_LOOP_H */
