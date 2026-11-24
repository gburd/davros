#include "agent/agent_loop.h"
#include "agent/tool_interceptor.h"
#include "agent/cmd_exec.h"

#include "transformer/generate.h"
#include "kv_cache/prefix_cache.h"
#include "distributed/dist_plan.h"
#include "core/log.h"

/* Phase 15 RAG */
#include "rag/auto_save.h"
#include "rag/memory_search.h"

#include <xtc_blocking.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/compat.h" /* strtok_r on MSVC */

/*
 * The agent loop (2026-11-19, ROADMAP 2.8): the model writes text; when it
 * closes a tag (<exec>, <save_memory>, <search_memory>) the generation is
 * cancelled, the tag is acted on here, its <result>...</result> is appended
 * to the conversation, and the generation goes on from there. Every forward
 * pass runs through the engine (cli/cli_app.h): the conversation is a
 * prompt (BOS + its text, no chat template) that grows each round, and a prefix cache keeps each round's
 * prefill to the new text. This proc only reads pieces and acts on tags.
 */

/* The conversation and the round's state. */
typedef struct {
    const AgentModel *m;
    char  *conv;            /* prompt + every round's text and results */
    size_t len, cap;
    int    generated;       /* tokens (pieces) generated so far, every round */
    TI_Tag tag;             /* the tag that ended this round, or TI_TAG_NONE */
    char   tag_buf[4096];
    int    failed;          /* a round's generation failed */
} Agent;

static int conv_append(Agent *a, const char *text) {
    size_t n = strlen(text);
    if (a->len + n + 1 > a->cap) {
        size_t c = a->cap ? a->cap * 2 : 4096;
        while (c < a->len + n + 1) c *= 2;
        char *nb = (char *)realloc(a->conv, c);
        if (!nb) return -1;
        a->conv = nb;
        a->cap = c;
    }
    memcpy(a->conv + a->len, text, n + 1);
    a->len += n;
    return 0;
}

/* Mode proc: one generated piece. Text goes to the terminal and the
 * conversation; a closed tag ends the round (returns 1: cancel). Pieces
 * that arrive after the cancel are dropped. */
static int agent_piece(const char *piece, void *ud) {
    Agent *a = (Agent *)ud;
    if (a->tag != TI_TAG_NONE) return 1;
    a->generated++;
    (void)conv_append(a, piece);
    TI_Tag tag = ti_process_piece(piece, a->tag_buf, sizeof(a->tag_buf));
    if (tag == TI_TAG_NONE) {
        printf("%s", piece);
        fflush(stdout);
        return a->generated >= a->m->max_tokens;
    }
    if (tag == TI_TAG_THINK || tag == TI_TAG_RESULT) return 0;   /* hidden reasoning, echoed results */
    a->tag = tag;
    return 1;
}

/* Device thread: the next round of the conversation. */
typedef struct { Agent *a; PrefixCache *pc; } AgentGen;

/* The conversation as token ids: BOS first whenever the model has one,
 * then the text. The agent always fed BOS, add_bos_token or not (Qwen2.5
 * and SmolLM2 say false): without it a round no longer ends where it did.
 * Returns the count, or -1 when it does not fit in the context. */
static int agent_prompt_ids(const AgentModel *m, const char *conv, int *ids) {
    int n = 0;
    int bos = m->tok->bos_token_id >= 0 ? m->tok->bos_token_id
            : m->cfg->bos_token_id > 0  ? m->cfg->bos_token_id : -1;
    if (bos >= 0) ids[n++] = bos;
    int k = tokenizer_encode(m->tok, conv, strlen(conv), ids + n, m->cfg->seq_len - n);
    return k < 0 ? -1 : n + k;
}

static void agent_gen_job(EngineJob *job, void *arg) {
    AgentGen *g = (AgentGen *)arg;
    const AgentModel *m = g->a->m;
    int *ids = (int *)malloc(((size_t)m->cfg->seq_len + 1) * sizeof(int));
    int n = ids ? agent_prompt_ids(m, g->a->conv, ids) : -1;
    if (n < 1) {
        DLOG_ERROR("[agent] the conversation does not fit in the model's context of {} tokens",
                   m->cfg->seq_len);
        job->stats.finish_reason = GEN_FINISH_ERROR;
        free(ids);
        return;
    }
    job->gp.prefix_cache = g->pc;
    job->gp.prompt_ids = ids;
    job->gp.n_prompt_ids = n;
    generate_ex(m->cfg, m->w, m->s, m->mc, m->tok, m->tp, "", &job->gp, cli_job_emit, job);
    free(ids);
}

/* Device thread: a memory search or save (the embedder runs the model). */
typedef struct { Agent *a; int save; int rc; MemoryResult results[3]; } AgentMem;

static void agent_mem_job(EngineJob *job, void *arg) {
    AgentMem *am = (AgentMem *)arg;
    const AgentModel *m = am->a->m;
    RagContext *rag = m->rag;
    job->stats.finish_reason = GEN_FINISH_STOP;
    if (am->save)
        am->rc = auto_save_memory(am->a->tag_buf, &rag->db, m->cfg, m->w, &rag->emb, m->tok, m->tp);
    else
        am->rc = memory_search(&rag->db, am->a->tag_buf, m->cfg, m->w, &rag->emb, m->tok, m->tp,
                               am->results, 3);
}

/* Helper: split a command string into argv[] using strtok_r (re-entrant).
 * Caller must free returned array and its elements. */
static char **build_argv_from_command(const char *cmd, int *out_argc) {
    if (!cmd) return NULL;
    char *copy = strdup(cmd);
    if (!copy) return NULL;
    char **argv = (char **)calloc(64, sizeof(char *));
    if (!argv) { free(copy); return NULL; }
    int argc = 0;
    char *saveptr = NULL;
    char *tok_s = strtok_r(copy, " \t\n", &saveptr);
    while (tok_s && argc < 63) {
        argv[argc++] = strdup(tok_s);
        tok_s = strtok_r(NULL, " \t\n", &saveptr);
    }
    argv[argc] = NULL;
    free(copy);
    *out_argc = argc;
    return argv;
}

static void free_argv(char **argv, int argc) {
    if (!argv) return;
    for (int i = 0; i < argc; i++) free(argv[i]);
    free(argv);
}

/* Blocking pool: ask the user, then run the command (both block). */
typedef struct { const char *cmd; char out[8192]; int ran; } ExecWork;

static int exec_blocking(void *arg) {
    ExecWork *x = (ExecWork *)arg;
    x->out[0] = '\0';
    if (!user_approval_prompt(x->cmd)) {
        printf("[AGENT] Execution denied by user.\n");
        return 0;
    }
    int argc = 0;
    char **argv = build_argv_from_command(x->cmd, &argc);
    if (!argv) {
        printf("[AGENT] Failed to parse command\n");
        return 0;
    }
    ExecResult er = execute_command(argv, 5, x->out, sizeof(x->out));
    printf("[AGENT] Command exit=%d timed_out=%d\n", er.exit_code, er.timed_out);
    if (er.stdout_len > 0) printf("[AGENT] Output:\n%s\n", x->out);
    x->ran = er.stdout_len > 0;
    free_argv(argv, argc);
    return 0;
}

/* Acts on the tag that ended a round and appends its <result>. Returns 0,
 * or -1 when the engine refused a memory job. */
static int handle_tag(CliApp *app, Agent *a) {
    const AgentModel *m = a->m;
    char buf[8192 + 32];   /* an <exec>'s whole output, in <result> */
    buf[0] = '\0';
    if (a->tag == TI_TAG_EXEC) {
        printf("\n[AGENT] <exec> detected: %s\n", a->tag_buf);
        ExecWork *x = (ExecWork *)calloc(1, sizeof(*x));
        if (!x) return -1;
        x->cmd = a->tag_buf;
        int ignored = 0;
        (void)xtc_blocking_run(exec_blocking, x, &ignored);
        if (x->ran) snprintf(buf, sizeof(buf), "<result>%s</result>", x->out);
        free(x);
    } else if (a->tag == TI_TAG_SAVE_MEMORY || a->tag == TI_TAG_SEARCH_MEMORY) {
        int save = a->tag == TI_TAG_SAVE_MEMORY;
        if (!m->rag || !m->rag->enabled) {
            printf("[AGENT] <%s> (RAG disabled): %s\n", save ? "save_memory" : "search_memory",
                   a->tag_buf);
            return 0;
        }
        AgentMem am;
        memset(&am, 0, sizeof(am));
        am.a = a;
        am.save = save;
        if (cli_job_run(app, agent_mem_job, &am, NULL, NULL, NULL, NULL) != 0) return -1;
        if (save) {
            const char *how = am.rc == 0 ? "saved" : am.rc == 1 ? "duplicate detected, skipped"
                                                               : "error saving memory";
            printf("[AGENT] <save_memory>: %s.\n", how);
            snprintf(buf, sizeof(buf), "<result>%s</result>",
                     am.rc == 0 ? "Memory saved." : am.rc == 1 ? "Memory already known (duplicate skipped)."
                                                              : "Memory save failed.");
        } else if (am.rc <= 0) {
            printf("[AGENT] <search_memory>: no relevant memories found.\n");
            snprintf(buf, sizeof(buf), "<result>No relevant memories found.</result>");
        } else {
            int off = snprintf(buf, sizeof(buf), "<result>\nMemory search results for \"%s\":\n",
                               a->tag_buf);
            printf("[AGENT] <search_memory> results (%d found):\n", am.rc);
            for (int i = 0; i < am.rc && off < (int)sizeof(buf) - 128; i++) {
                const char *tx = am.results[i].text ? am.results[i].text : "";
                printf("  [%.3f] %s\n", am.results[i].score, tx);
                off += snprintf(buf + off, sizeof(buf) - (size_t)off, "  [%.2f] %s\n",
                                am.results[i].score, tx);
            }
            if (off < (int)sizeof(buf)) snprintf(buf + off, sizeof(buf) - (size_t)off, "</result>");
        }
    }
    fflush(stdout);
    /* Tool output and memories are untrusted text: the tokenizer keeps their
     * control-token strings as text when the round renders the prompt. */
    return buf[0] ? conv_append(a, buf) : 0;
}

int run_agent_loop(CliApp *app, const AgentModel *m, const char *prompt) {
    if (!m || !m->cfg || !m->w || !m->s || !m->tok) return -1;
    Agent a;
    memset(&a, 0, sizeof(a));
    a.m = m;
    PrefixCache pc;
    memset(&pc, 0, sizeof(pc));
    (void)prefix_cache_init(&pc, m->s->max_seq_len);
    int rc = conv_append(&a, prompt ? prompt : "");
    ti_init();
    m->s->current_pos = 0;
    while (rc == 0) {
        a.tag = TI_TAG_NONE;
        GenerationParams gp = *m->gp;   /* the prompt goes as ids (agent_gen_job) */
        gp.max_tokens = m->max_tokens - a.generated;
        GenerationStats st;
        memset(&st, 0, sizeof(st));
        AgentGen g = { &a, &pc };
        if (gp.max_tokens <= 0) break;
        if (cli_job_run(app, agent_gen_job, &g, &gp, agent_piece, &a, &st) != 0) { rc = -1; break; }
        if (st.finish_reason == GEN_FINISH_ERROR && a.tag == TI_TAG_NONE) {
            fprintf(stderr, "\n[AGENT] the generation failed%s; stopping\n",
                    dist_plan_failed() ? " (a --remote-layers worker failed)" : "");
            rc = -1;
            break;
        }
        if (a.tag == TI_TAG_NONE) break;   /* the model finished, or the budget is spent */
        rc = handle_tag(app, &a);
    }
    prefix_cache_free(&pc);
    free(a.conv);
    printf("\n");
    fflush(stdout);
    return rc;
}
