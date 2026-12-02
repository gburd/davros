#include "agent/agent_loop.h"
#include "agent/tool_interceptor.h"
#include "agent/cmd_exec.h"

#include "transformer/generate.h"
#include "kv_cache/kvstore.h"
#include "kv_cache/prefix_cache.h"
#include "api/json_value.h"
#include "api/json_write.h"
#include "runtime/file_io.h"
#include "distributed/dist_plan.h"
#include "core/debug.h"
#include "core/log.h"

/* Phase 15 RAG */
#include "rag/auto_save.h"
#include "rag/memory_search.h"

#include <xtc_blocking.h>
#include <xtc_fs.h>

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

/* ── Sessions (ROADMAP 3.15) ─────────────────────────────────────────────
 * A session is the conversation text, in <sessions_dir>/<name>.agent.json
 * as {"version": 1, "model": "<16 hex>", "conversation": "..."}, and its
 * KV, a KV_DISK_SESSION checkpoint on the store keyed by the conversation's
 * tokens. "model" is the store's model key (the weights, shape and RoPE
 * settings, kv_disk_model). A resumed session's first round loads that KV
 * instead of prefilling it; a session another model saved is refused. */

#define AGENT_SESSION_MAX_BYTES ((size_t)16 << 20)
#define AGENT_SESSION_VERSION   1

static int session_file(const AgentModel *m, const char *name, char *out, size_t cap) {
    int w = snprintf(out, cap, "%s/%s.agent.json", m->sessions_dir, name);
    return w > 0 && (size_t)w < cap ? 0 : -1;
}

static void session_model_id(const AgentModel *m, char out[17]) {
    snprintf(out, 17, "%016llx", (unsigned long long)m->kv_store->model.key);
}

/* 0 when the session file v is version 1 and was saved by this model; -1
 * with a message naming what differs. A session without "model" (saved
 * before it was written) resumes on any model, as it did then. */
static int session_check(const Agent *a, const JsonValue *v, const char *name) {
    const JsonValue *ver = json_value_get(v, "version");
    if (!ver || ver->type != JV_NUM || strcmp(ver->s, "1") != 0) {
        printf("[AGENT] the session '%s' has a format this davros does not read "
               "(version %s; this one reads %d)\n", name,
               ver && ver->type == JV_NUM ? ver->s : "none", AGENT_SESSION_VERSION);
        return -1;
    }
    const JsonValue *mv = json_value_get(v, "model");
    char mine[17];
    session_model_id(a->m, mine);
    if (mv && mv->type == JV_STR && strcmp(mv->s, mine) != 0) {
        printf("[AGENT] the session '%s' was saved by another model (%s; this one is %s); "
               "resume it with that model, or start a new session\n", name, mv->s, mine);
        return -1;
    }
    return 0;
}

/* Appends the saved conversation called name to a. Returns 0, or -1 with
 * a message when there is none, it is not a session file, or another
 * model or format wrote it. */
static int session_resume(Agent *a, const char *name) {
    char path[1200], err[160];
    if (session_file(a->m, name, path, sizeof(path)) != 0) return -1;
    char *text = NULL;
    size_t len = 0;
    if (davros_file_read(path, AGENT_SESSION_MAX_BYTES, &text, &len) != 0) {
        printf("[AGENT] no session '%s'\n", name);
        free(text);
        return -1;
    }
    JsonValue *v = json_value_parse(text, len, NULL, err, sizeof(err));
    free(text);
    const JsonValue *c = v ? json_value_get(v, "conversation") : NULL;
    if (c && c->type == JV_STR && session_check(a, v, name) != 0) {
        json_value_free(v);
        return -1;
    }
    int rc = c && c->type == JV_STR ? conv_append(a, c->s) : -1;
    if (rc != 0) printf("[AGENT] '%s' is not a saved agent session\n", name);
    json_value_free(v);
    return rc;
}

/* Device thread: the KV the state holds for the conversation, to the
 * store. */
typedef struct { const AgentModel *m; const PrefixCache *pc; int rc; } AgentSave;

static void agent_save_job(EngineJob *job, void *arg) {
    AgentSave *sv = (AgentSave *)arg;
    job->stats.finish_reason = GEN_FINISH_STOP;
    sv->rc = kvstore_put_state(sv->m->kv_store, sv->pc->key, sv->m->s, sv->pc->tokens, sv->pc->n,
                               KV_DISK_SESSION);
}

/* Writes a's conversation as the session called name, then its KV.
 * Returns 0, or -1 with a message. */
static int session_save(CliApp *app, const Agent *a, const PrefixCache *pc, const char *name) {
    char path[1200];
    (void)xtc_fs_mkdir(a->m->sessions_dir);
    JsonBuf jb;
    jb_init(&jb);
    char model_id[17];
    session_model_id(a->m, model_id);
    jb_raw(&jb, "{"); jb_key(&jb, "version"); jb_int(&jb, AGENT_SESSION_VERSION);
    jb_raw(&jb, ","); jb_key(&jb, "model"); jb_str(&jb, model_id);
    jb_raw(&jb, ","); jb_key(&jb, "conversation"); jb_str(&jb, a->conv ? a->conv : "");
    jb_raw(&jb, "}\n");
    char *json = jb_finish(&jb);
    int ok = json && session_file(a->m, name, path, sizeof(path)) == 0 &&
             davros_file_replace(path, json, strlen(json)) == 0;
    free(json);
    if (!ok) {
        printf("[AGENT] cannot write the session '%s'\n", name);
        return -1;
    }
    /* The store keeps no sequence shorter than --prompt-cache-min-tokens;
     * such a session resumes by prefilling its few tokens. */
    if (pc->n < a->m->kv_store->min_tokens) {
        printf("[AGENT] saved the session '%s' (%d tokens: too short to keep its KV)\n", name,
               pc->n);
        return 0;
    }
    AgentSave sv = { a->m, pc, 0 };
    if (cli_job_run(app, agent_save_job, &sv, NULL, NULL, NULL, NULL) != 0 || sv.rc != 0) {
        printf("[AGENT] saved the conversation as '%s' but not its KV\n", name);
        return -1;
    }
    printf("[AGENT] saved the session '%s' (%d tokens of KV)\n", name, pc->n);
    return 0;
}

int run_agent_loop(CliApp *app, const AgentModel *m, const char *prompt) {
    if (!m || !m->cfg || !m->w || !m->s || !m->tok) return -1;
    Agent a;
    memset(&a, 0, sizeof(a));
    a.m = m;
    PrefixCache pc;
    memset(&pc, 0, sizeof(pc));
    (void)prefix_cache_init(&pc, m->s->max_seq_len);
    int rc = m->resume ? session_resume(&a, m->resume) : 0;
    if (rc == 0) rc = conv_append(&a, prompt ? prompt : "");
    ti_init();
    m->s->current_pos = 0;
    while (rc == 0) {
        a.tag = TI_TAG_NONE;
        GenerationParams gp = *m->gp;   /* the prompt goes as ids (agent_gen_job) */
        gp.max_tokens = m->max_tokens - a.generated;
        gp.kv_store = m->kv_store;   /* a resumed session's KV, or a checkpoint this run made */
        GenerationStats st;
        memset(&st, 0, sizeof(st));
        AgentGen g = { &a, &pc };
        if (gp.max_tokens <= 0) break;
        if (cli_job_run(app, agent_gen_job, &g, &gp, agent_piece, &a, &st) != 0) { rc = -1; break; }
        if (m->kv_store && g_tn_verbose)
            fprintf(stderr, "[AGENT] %d of %d prompt tokens reused\n", st.cached_tokens,
                    st.prompt_tokens);
        if (st.finish_reason == GEN_FINISH_ERROR && a.tag == TI_TAG_NONE) {
            fprintf(stderr, "\n[AGENT] the generation failed%s; stopping\n",
                    dist_plan_failed() ? " (a --remote-layers worker failed)" : "");
            rc = -1;
            break;
        }
        if (a.tag == TI_TAG_NONE) break;   /* the model finished, or the budget is spent */
        rc = handle_tag(app, &a);
    }
    if (rc == 0 && m->save_as) rc = session_save(app, &a, &pc, m->save_as);
    prefix_cache_free(&pc);
    free(a.conv);
    printf("\n");
    fflush(stdout);
    return rc;
}
