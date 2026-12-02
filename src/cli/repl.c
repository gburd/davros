#include "cli/repl.h"
#include "cli/timer.h"
#include "cli/color.h"
#include "cli/live_stats.h"
#include "cli/md_render.h"
#include "cli/cli_app.h"
#include "transformer/generate.h"
#include "speculative/spec_decode.h"
#include "agent/agent_loop.h"
#include "rag/auto_retrieve.h"
#include "rag/auto_save.h"
#include "rag/memory_search.h"
#include "rag/vector_db.h"
#include "distributed/dist_plan.h"
#include "kv_cache/kvstore.h"
#include "kv_cache/prefix_cache.h"
#include "api/json_value.h"
#include "api/json_write.h"
#include "runtime/file_io.h"
#include <xtc_fs.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <xtc_blocking.h>

#define MAX_REPL_LINE 4096

/* Composite generate_with_callback callback: renders markdown/color and
 * tracks a live tok/s indicator. REPL never requests early cancellation. */
typedef struct {
    MdRenderState md;
    TnLiveStats   live;
    int           is_tty;
    int           color_enabled;
} ReplGenContext;

static int repl_token_callback(const char *piece, void *userdata) {
    ReplGenContext *rc = (ReplGenContext *)userdata;
    md_render_feed(&rc->md, piece);
    tn_live_stats_tick(&rc->live);
    tn_live_stats_render(&rc->live, rc->is_tty, rc->color_enabled);
    return 0;
}

/* ── Conversation (ROADMAP 3.15) ─────────────────────────────────────────
 * With a chat template the REPL keeps the turns of the conversation and
 * renders all of them for each line, as a chat client does; a prefix cache
 * on the model's state reuses the KV the previous turn left, so a turn
 * computes only its new text. /clear starts over. With --kv-disk-dir,
 * /save NAME writes the conversation to <dir>/sessions/NAME.json and its
 * KV to the checkpoint store, and /load NAME restores the turns, the next
 * line then loading the KV from disk instead of recomputing it. */

#define REPL_MAX_TURNS 64              /* user + assistant messages kept */
#define REPL_SESSION_MAX_BYTES ((size_t)16 << 20)

typedef struct ReplSession {
    char       *role[REPL_MAX_TURNS];
    char       *content[REPL_MAX_TURNS];
    int         n;
    PrefixCache pc;                    /* what the model state's KV holds */
    char        reply[1 << 16];        /* the reply being generated */
    size_t      reply_len;
} ReplSession;

static void session_clear(ReplSession *ss) {
    for (int i = 0; i < ss->n; i++) { free(ss->role[i]); free(ss->content[i]); }
    ss->n = 0;
    prefix_cache_reset(&ss->pc);
}

/* Forgets the k oldest messages. */
static void session_drop_oldest(ReplSession *ss, int k) {
    if (k > ss->n) k = ss->n;
    for (int i = 0; i < k; i++) { free(ss->role[i]); free(ss->content[i]); }
    memmove(ss->role, ss->role + k, (size_t)(ss->n - k) * sizeof(char *));
    memmove(ss->content, ss->content + k, (size_t)(ss->n - k) * sizeof(char *));
    ss->n -= k;
}

/* Appends a turn, dropping the oldest user/assistant pair when full. */
static int session_add(ReplSession *ss, const char *role, const char *text) {
    if (ss->n == REPL_MAX_TURNS) {
        session_drop_oldest(ss, 2);
        prefix_cache_reset(&ss->pc);   /* the next prompt starts differently */
    }
    ss->role[ss->n] = strdup(role);
    ss->content[ss->n] = strdup(text);
    if (!ss->role[ss->n] || !ss->content[ss->n]) {
        free(ss->role[ss->n]); free(ss->content[ss->n]);
        return -1;
    }
    ss->n++;
    return 0;
}

/* A session name is a file name: letters, digits, '-', '_' and '.', not
 * starting with '.'. */
static int session_name_ok(const char *name) {
    if (!name[0] || name[0] == '.' || strlen(name) > 64) return 0;
    for (const char *p = name; *p; p++)
        if (!((*p >= 'a' && *p <= 'z') || (*p >= 'A' && *p <= 'Z') || (*p >= '0' && *p <= '9') ||
              *p == '-' || *p == '_' || *p == '.'))
            return 0;
    return 1;
}

static int session_path(const CliArgs *a, const char *name, char *out, size_t cap) {
    int w = snprintf(out, cap, "%s/sessions/%s.json", a->kv_disk_dir, name);
    return w > 0 && (size_t)w < cap ? 0 : -1;
}

static void cmd_load(ReplSession *ss, const CliArgs *a, const char *name) {
    char path[1200], err[160];
    if (!a->kv_store) { printf("[Session] /load needs --kv-disk-dir\n"); return; }
    if (!session_name_ok(name) || session_path(a, name, path, sizeof(path)) != 0) {
        printf("[Session] name: letters, digits, '-', '_', '.'\n");
        return;
    }
    char *text = NULL;
    size_t len = 0;
    int rd = davros_file_read(path, REPL_SESSION_MAX_BYTES, &text, &len);
    if (rd != 0) { printf("[Session] no session '%s'\n", name); free(text); return; }
    JsonValue *v = json_value_parse(text, len, NULL, err, sizeof(err));
    free(text);
    const JsonValue *msgs = v ? json_value_get(v, "messages") : NULL;
    if (!msgs || msgs->type != JV_ARR) {
        printf("[Session] '%s' is not a saved session%s%s\n", name, v ? "" : ": ", v ? "" : err);
        json_value_free(v);
        return;
    }
    session_clear(ss);
    for (int i = 0; i < msgs->n; i++) {
        const JsonValue *r = json_value_get(&msgs->v[i], "role"), *c = json_value_get(&msgs->v[i], "content");
        if (r && c && r->type == JV_STR && c->type == JV_STR) (void)session_add(ss, r->s, c->s);
    }
    json_value_free(v);
    printf("[Session] loaded '%s': %d messages; the next line reuses its KV from disk\n", name, ss->n);
}

static void print_kv_stats(RunState *s, Config *p, const ReplSession *ss) {
    printf("[Context] Used: %d / %d tokens\n", ss && ss->pc.n ? ss->pc.n : s->current_pos, p->seq_len);
}

/* Print the contents of the vector DB (Phase 15 /memory list) */
static void print_memory_list(RagContext *rag) {
    if (!rag || !rag->enabled) {
        printf("[Memory] RAG not enabled (pass --memory-db <path> to enable).\n");
        return;
    }
    VectorDB *db = &rag->db;
    if (db->num_entries == 0) {
        printf("[Memory] Vector DB is empty.\n");
        return;
    }
    printf("[Memory] %d entries stored:\n", db->num_entries);
    for (int i = 0; i < db->num_entries; i++) {
        const char *text = vector_db_text(db, i);
        printf("  [%d] %s\n", i, text ? text : "(null)");
    }
}

/* Every forward pass of a REPL line runs on the engine's device thread as an
 * exclusive job (cli/cli_app.h); the REPL's own proc only reads lines and
 * renders text. ReplWork names what the job does. */
typedef enum { RW_GENERATE, RW_RETRIEVE, RW_SEARCH, RW_SAVE, RW_SESSION_SAVE } ReplWorkKind;

typedef struct {
    ReplWorkKind        kind;
    const char         *text;
    Config             *p;
    TransformerWeights *w;
    const MoEConfig    *mc;
    RunState           *s;
    Tokenizer          *t;
    ThreadPool         *tp;
    CliArgs            *args;
    RagContext         *rag;
    DraftModel         *draft;
    int                 rc;           /* RW_RETRIEVE / RW_SAVE / RW_SEARCH result */
    MemoryResult        results[5];
    ReplSession        *sess;         /* the conversation (chat-template models), or NULL */
    int                 dropped;      /* RW_GENERATE: oldest messages left out to fit the context */
} ReplWork;

static int session_checkpoint(ReplWork *rw);

/* Device thread, before a turn: when the conversation's tokens (each
 * message's text plus a few for the template's markup) and the reply's
 * --max-tokens would pass the context, the oldest user/assistant pairs are
 * left out of this turn's prompt (the system prompt is not a message and
 * always stays; so does the newest message). Returns how many messages
 * were left out; the REPL proc drops them from the session afterwards. */
#define REPL_TEMPLATE_TOKENS 8   /* per message: role markers and separators, roughly */
static int fit_context(ReplWork *rw, GenerationParams *gp) {
    const int ctx = rw->p->seq_len, n = gp->n_messages;
    int *scratch = (int *)malloc((size_t)ctx * sizeof(int));
    int *cost = (int *)calloc((size_t)(n > 0 ? n : 1), sizeof(int));
    int total = rw->args->max_tokens > 0 ? rw->args->max_tokens : 0, drop = 0;
    for (int i = 0; scratch && cost && i < n; i++) {
        int k = tokenizer_encode(rw->t, gp->contents[i], strlen(gp->contents[i]), scratch, ctx);
        cost[i] = (k < 0 ? ctx : k) + REPL_TEMPLATE_TOKENS;
        total += cost[i];
    }
    while (scratch && cost && total > ctx && n - drop > 2) {
        total -= cost[drop] + cost[drop + 1];
        drop += 2;
    }
    free(scratch);
    free(cost);
    gp->roles += drop;
    gp->contents += drop;
    gp->n_messages -= drop;
    return drop;
}

static void repl_job(EngineJob *job, void *arg) {
    ReplWork *rw = (ReplWork *)arg;
    CliArgs *a = rw->args;
    job->stats.finish_reason = GEN_FINISH_STOP;
    switch (rw->kind) {
    case RW_GENERATE:
        rw->dropped = rw->sess && job->gp.n_messages > 0 ? fit_context(rw, &job->gp) : 0;
        if (rw->dropped) prefix_cache_reset(&rw->sess->pc);   /* the prompt no longer starts as it did */
        if (rw->draft)
            speculative_generate_with_callback(rw->p, rw->w, rw->s, rw->mc, rw->t, rw->tp, rw->text,
                                                a->max_tokens, a->temperature, a->top_p, a->json_mode,
                                                rw->draft, a->spec_length, cli_job_emit, job);
        else
            generate_ex(rw->p, rw->w, rw->s, rw->mc, rw->t, rw->tp, rw->text, &job->gp, cli_job_emit, job);
        /* The KV now holds this conversation only when the prefix record
         * was kept up to date (generate_ex with the session's cache). */
        if (rw->sess && (rw->draft || !job->gp.prefix_cache)) prefix_cache_reset(&rw->sess->pc);
        break;
    case RW_RETRIEVE:
        rw->rc = auto_retrieve_and_inject(rw->text, &rw->rag->db, rw->p, rw->w, rw->mc, rw->s,
                                          &rw->rag->emb, rw->t, rw->tp);
        if (rw->sess && rw->rc > 0) prefix_cache_reset(&rw->sess->pc);   /* it wrote the KV */
        break;
    case RW_SEARCH:
        rw->rc = memory_search(&rw->rag->db, rw->text, rw->p, rw->w, &rw->rag->emb, rw->t, rw->tp,
                               rw->results, 5);
        break;
    case RW_SAVE:
        rw->rc = auto_save_memory(rw->text, &rw->rag->db, rw->p, rw->w, &rw->rag->emb, rw->t, rw->tp);
        break;
    case RW_SESSION_SAVE:
        rw->rc = session_checkpoint(rw);
        break;
    }
}

/* Runs one ReplWork as an engine job; pieces go to on_piece. */
static void repl_run(CliApp *app, ReplWork *rw, ReplWorkKind kind, const char *text,
                     CliPieceFn on_piece, void *ud) {
    GenerationParams gp;
    args_fill_gen_params(rw->args, &gp);
    gp.lora = rw->s->active_lora;   /* --lora: in the caches' KvKey, as the server keys it */
    ReplSession *ss = rw->sess;
    if (kind == RW_GENERATE && ss && ss->n > 0) {
        /* The whole conversation, rendered by the chat template; the KV the
         * last turn left (and the disk store's) is reused. */
        gp.roles = (const char *const *)ss->role;
        gp.contents = (const char *const *)ss->content;
        gp.n_messages = ss->n;
        if (ss->pc.tokens && rw->s->current_pos == 0) {
            gp.prefix_cache = &ss->pc;
            gp.kv_store = rw->args->kv_store;
        }
    }
    rw->kind = kind;
    rw->text = text;
    rw->rc = -1;
    GenerationStats st;
    memset(&st, 0, sizeof(st));
    if (cli_job_run(app, repl_job, rw, &gp, on_piece, ud, &st) != 0)
        fprintf(stderr, "[REPL] the engine did not run the request\n");
    else if (kind == RW_GENERATE && rw->args->verbose && gp.prefix_cache)
        fprintf(stderr, "[Session] %d of %d prompt tokens reused\n", st.cached_tokens, st.prompt_tokens);
}

/* Pieces also collect into the session's reply (the next turn's history). */
typedef struct { ReplGenContext rc; ReplSession *ss; int64_t first_us; } ReplPieceCtx;

static int repl_piece(const char *piece, void *ud) {
    ReplPieceCtx *pc = (ReplPieceCtx *)ud;
    if (!pc->first_us && *piece) pc->first_us = timer_now_us();
    if (pc->ss) {
        size_t n = strlen(piece), room = sizeof(pc->ss->reply) - 1 - pc->ss->reply_len;
        if (n > room) n = room;
        memcpy(pc->ss->reply + pc->ss->reply_len, piece, n);
        pc->ss->reply_len += n;
        pc->ss->reply[pc->ss->reply_len] = '\0';
    }
    return repl_token_callback(piece, &pc->rc);
}

/* Device thread (RW_SESSION_SAVE): the KV the state holds for this
 * conversation, to the checkpoint store. */
static int session_checkpoint(ReplWork *rw) {
    ReplSession *ss = rw->sess;
    if (!ss || ss->pc.n <= 0 || !rw->args->kv_store) return -1;
    return kvstore_put_state(rw->args->kv_store, ss->pc.key, rw->s, ss->pc.tokens, ss->pc.n,
                             KV_DISK_SESSION);
}

static void cmd_save(CliApp *app, ReplWork *rw, ReplSession *ss, const char *name) {
    char path[1200], dir[1100];
    if (!rw->args->kv_store) { printf("[Session] /save needs --kv-disk-dir\n"); return; }
    if (!session_name_ok(name)) { printf("[Session] name: letters, digits, '-', '_', '.'\n"); return; }
    if (!ss->n) { printf("[Session] nothing to save yet\n"); return; }
    snprintf(dir, sizeof(dir), "%s/sessions", rw->args->kv_disk_dir);
    (void)xtc_fs_mkdir(dir);
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "{"); jb_key(&jb, "version"); jb_int(&jb, 1);
    jb_raw(&jb, ","); jb_key(&jb, "messages"); jb_raw(&jb, "[");
    for (int i = 0; i < ss->n; i++) {
        if (i) jb_raw(&jb, ",");
        jb_raw(&jb, "{"); jb_key(&jb, "role"); jb_str(&jb, ss->role[i]);
        jb_raw(&jb, ","); jb_key(&jb, "content"); jb_str(&jb, ss->content[i]);
        jb_raw(&jb, "}");
    }
    jb_raw(&jb, "]}\n");
    char *json = jb_finish(&jb);
    int ok = json && session_path(rw->args, name, path, sizeof(path)) == 0 &&
             davros_file_replace(path, json, strlen(json)) == 0;
    free(json);
    if (!ok) { printf("[Session] cannot write %s\n", path); return; }
    repl_run(app, rw, RW_SESSION_SAVE, NULL, NULL, NULL);
    printf("[Session] saved %d messages as '%s'%s\n", ss->n, name,
           ss->pc.n > 0 ? "" : " (no KV yet: the next /load computes it)");
}

/* /agent's leading "--resume NAME" and "--save NAME": each name, checked as
 * /save's, into names[0] (resume) and names[1] (save) and am, and *prompt
 * past them. With --kv-disk-dir every agent round may load its KV from
 * the store. Returns 0, or -1 having said why. */
static int agent_session_args(const CliArgs *a, const char **prompt, char names[2][80],
                              AgentModel *am) {
    am->kv_store = a->kv_store;
    for (;;) {
        int which = strncmp(*prompt, "--resume ", 9) == 0 ? 0
                  : strncmp(*prompt, "--save ", 7) == 0   ? 1 : -1;
        if (which < 0) return 0;
        const char *n = *prompt + (which ? 7 : 9);
        size_t len = strcspn(n, " ");
        snprintf(names[which], 80, "%.*s", (int)(len < 79 ? len : 79), n);
        if (!a->kv_store) { printf("[AGENT] sessions need --kv-disk-dir\n"); return -1; }
        if (len >= 79 || !session_name_ok(names[which])) {
            printf("[Session] name: letters, digits, '-', '_', '.'\n");
            return -1;
        }
        if (which) am->save_as = names[1];
        else am->resume = names[0];
        *prompt = n + len + (n[len] == ' ');
    }
}

/* fgets on the blocking pool: the REPL's proc parks instead of holding the
 * loop while the user types. */
typedef struct { char *buf; int cap; } LineRead;

static int read_line(void *arg) {
    LineRead *lr = (LineRead *)arg;
    return fgets(lr->buf, lr->cap, stdin) != NULL;
}

void run_repl(CliApp *app, Config *p, TransformerWeights *w,
              const MoEConfig *mc,
              RunState *s, Tokenizer *t, ThreadPool *tp,
              CliArgs *args, RagContext *rag, DraftModel *draft) {
    ReplWork rw;
    memset(&rw, 0, sizeof(rw));
    rw.p = p; rw.w = w; rw.mc = mc; rw.s = s; rw.t = t; rw.tp = tp;
    rw.args = args; rw.rag = rag; rw.draft = draft;
    /* A conversation needs a chat template to render its turns; raw
     * prompts, --raw-prompt and --repl-single-turn keep one line per
     * prompt. */
    static ReplSession sess;
    int multi_turn = t->chat_template && !args->raw_prompt && !args->repl_single_turn && !draft;
    if (multi_turn && prefix_cache_init(&sess.pc, s->max_seq_len) == 0) rw.sess = &sess;

    char line[MAX_REPL_LINE];
    printf("\n--- davros Interactive REPL ---\n");
    if (rag && rag->enabled) {
        printf("[Memory] RAG enabled — %d memories loaded from '%s'\n",
               rag->db.num_entries, rag->db.path);
    }
    printf("Type /quit to exit, /help for commands.\n");

    while (1) {
        if (dist_plan_failed()) {   /* every later forward pass would fail too */
            fprintf(stderr, "\nError: a --remote-layers worker failed; leaving the REPL\n");
            break;
        }
        printf("\n> ");
        fflush(stdout);
        LineRead lr = { line, (int)sizeof(line) };
        int got = 0;
        if (xtc_blocking_run(read_line, &lr, &got) != XTC_OK || !got) {
            break;
        }

        /* Strip trailing newline */
        size_t len = strlen(line);
        if (len > 0 && line[len-1] == '\n') {
            line[len-1] = '\0';
        }

        if (strlen(line) == 0) continue;

        if (strcmp(line, "/quit") == 0 || strcmp(line, "/exit") == 0) {
            break;
        }

        if (strcmp(line, "/help") == 0) {
            printf("Commands:\n");
            printf("  /quit               Exit the REPL\n");
            printf("  /context            Show KV cache usage\n");
            printf("  /think              Toggle reasoning mode\n");
            printf("  /json               Toggle JSON-constrained output mode\n");
            printf("  /agent <prompt>     Run agentic tool loop; --resume NAME and --save NAME\n");
            printf("                      (first) continue and keep a session (--kv-disk-dir)\n");
            printf("  /memory list        List all stored memories (Phase 15)\n");
            printf("  /memory search <q>  Manually search memories (Phase 15)\n");
            printf("  /memory save <text> Manually save a memory (Phase 15)\n");
            if (rw.sess) {
                printf("  /clear              Start a new conversation\n");
                printf("  /save <name>        Save the conversation and its KV (--kv-disk-dir)\n");
                printf("  /load <name>        Restore a saved conversation\n");
            }
            continue;
        }

        if (strcmp(line, "/context") == 0) {
            print_kv_stats(s, p, rw.sess);
            continue;
        }

        if (rw.sess && strcmp(line, "/clear") == 0) {
            session_clear(rw.sess);
            printf("[Session] new conversation\n");
            continue;
        }
        if (rw.sess && strncmp(line, "/save ", 6) == 0) {
            cmd_save(app, &rw, rw.sess, line + 6);
            continue;
        }
        if (rw.sess && strncmp(line, "/load ", 6) == 0) {
            cmd_load(rw.sess, args, line + 6);
            continue;
        }

        if (strcmp(line, "/think") == 0) {
            args->enable_reasoning = !args->enable_reasoning;
            printf("[Config] Reasoning mode %s\n", args->enable_reasoning ? "ENABLED" : "DISABLED");
            continue;
        }

        if (strcmp(line, "/json") == 0) {
            args->json_mode = !args->json_mode;
            printf("[Config] JSON-constrained mode %s\n", args->json_mode ? "ENABLED" : "DISABLED");
            continue;
        }

        /* /memory list */
        if (strcmp(line, "/memory list") == 0) {
            print_memory_list(rag);
            continue;
        }

        /* /memory search <query> */
        if (strncmp(line, "/memory search ", 15) == 0) {
            if (!rag || !rag->enabled) {
                printf("[Memory] RAG not enabled.\n");
            } else {
                const char *query = line + 15;
                repl_run(app, &rw, RW_SEARCH, query, NULL, NULL);
                int n = rw.rc;
                const MemoryResult *results = rw.results;
                if (n <= 0) {
                    printf("[Memory] No results for: %s\n", query);
                } else {
                    printf("[Memory] %d result(s) for: %s\n", n, query);
                    for (int i = 0; i < n; i++) {
                        printf("  [%.3f] %s\n", results[i].score,
                               results[i].text ? results[i].text : "");
                    }
                }
            }
            continue;
        }

        /* /memory save <text> — Phase 15 manual save */
        if (strncmp(line, "/memory save ", 13) == 0) {
            if (!rag || !rag->enabled) {
                printf("[Memory] RAG not enabled (pass --memory-db <path> to enable).\n");
            } else {
                const char *save_text = line + 13;
                repl_run(app, &rw, RW_SAVE, save_text, NULL, NULL);
                int ret = rw.rc;
                if (ret == 0)
                    printf("[Memory] Saved: \"%s\"\n", save_text);
                else if (ret == 1)
                    printf("[Memory] Duplicate detected — entry not saved.\n");
                else
                    printf("[Memory] Error saving memory.\n");
            }
            continue;
        }

        /* /agent [--resume NAME] [--save NAME] <prompt> */
        if (strncmp(line, "/agent ", 7) == 0 || strcmp(line, "/agent") == 0) {
            const char *agent_prompt = (strncmp(line, "/agent ", 7) == 0) ? (line + 7) : "";
            GenerationParams agp;
            args_fill_gen_params(args, &agp);
            AgentModel am = { p, w, mc, s, t, tp, &agp, args->max_tokens, rag,
                              NULL, NULL, NULL, NULL };
            char names[2][80], sdir[1100];
            if (agent_session_args(args, &agent_prompt, names, &am) != 0) continue;
            if (am.kv_store) {
                snprintf(sdir, sizeof(sdir), "%s/sessions", args->kv_disk_dir);
                am.sessions_dir = sdir;
            }
            (void)run_agent_loop(app, &am, agent_prompt);
            if (rw.sess) prefix_cache_reset(&rw.sess->pc);   /* the agent used the KV */
            continue;
        }

        /* Standard generation — optionally prepend retrieved memories */
        if (rag && rag->enabled) {
            repl_run(app, &rw, RW_RETRIEVE, line, NULL, NULL);
            int injected = rw.rc;
            if (injected > 0 && args->verbose) {
                printf("[Memory] Injected %d tokens of relevant context.\n", injected);
            }
        }

        int is_tty = isatty(fileno(stdout));
        int color_enabled = tn_color_resolve(args->color_mode, is_tty, getenv("NO_COLOR"));

        ReplPieceCtx pctx;
        ReplGenContext *rcp = &pctx.rc;
        pctx.ss = rw.sess;
        pctx.first_us = 0;
        md_render_init(&rcp->md, stdout, color_enabled);
        tn_live_stats_init(&rcp->live);
        rcp->is_tty = is_tty;
        rcp->color_enabled = color_enabled;
        int turn = rw.sess && session_add(rw.sess, "user", line) == 0;
        if (rw.sess) rw.sess->reply_len = 0;

        int64_t start_time = timer_now_us();
        repl_run(app, &rw, RW_GENERATE, line, repl_piece, &pctx);
        md_render_flush(&rcp->md);
        if (rcp->is_tty && rcp->live.count >= 2) fprintf(stderr, "\n"); /* move past the live tok/s line */
        md_render_free(&rcp->md);
        if (rw.sess && rw.dropped > 0) {
            session_drop_oldest(rw.sess, rw.dropped);
            printf("\n[Session] left out the %d oldest messages to fit the %d-token context\n",
                   rw.dropped, p->seq_len);
        }
        if (turn) (void)session_add(rw.sess, "assistant", rw.sess->reply);
        int64_t end_time = timer_now_us();
        printf("\n");

        if (args->verbose) {
            if (pctx.first_us)
                fprintf(stderr, "[Session] first token after %lld ms\n",
                        (long long)((pctx.first_us - start_time) / 1000));
            printf("\n[Generation took %.2fs]\n", (end_time - start_time) / 1000000.0);
        }

    }
}
