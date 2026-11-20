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

static void print_kv_stats(RunState *s, Config *p) {
    printf("[Context] Used: %d / %d tokens\n", s->current_pos, p->seq_len);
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
typedef enum { RW_GENERATE, RW_RETRIEVE, RW_SEARCH, RW_SAVE, RW_AGENT } ReplWorkKind;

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
} ReplWork;

static void repl_job(EngineJob *job, void *arg) {
    ReplWork *rw = (ReplWork *)arg;
    CliArgs *a = rw->args;
    job->stats.finish_reason = GEN_FINISH_STOP;
    switch (rw->kind) {
    case RW_GENERATE:
        if (rw->draft)
            speculative_generate_with_callback(rw->p, rw->w, rw->s, rw->mc, rw->t, rw->tp, rw->text,
                                                a->max_tokens, a->temperature, a->top_p, a->json_mode,
                                                rw->draft, a->spec_length, cli_job_emit, job);
        else
            generate_ex(rw->p, rw->w, rw->s, rw->mc, rw->t, rw->tp, rw->text, &job->gp, cli_job_emit, job);
        break;
    case RW_RETRIEVE:
        rw->rc = auto_retrieve_and_inject(rw->text, &rw->rag->db, rw->p, rw->w, rw->s, &rw->rag->emb,
                                          rw->t, rw->tp);
        break;
    case RW_SEARCH:
        rw->rc = memory_search(&rw->rag->db, rw->text, rw->p, rw->w, &rw->rag->emb, rw->t, rw->tp,
                               rw->results, 5);
        break;
    case RW_SAVE:
        rw->rc = auto_save_memory(rw->text, &rw->rag->db, rw->p, rw->w, &rw->rag->emb, rw->t, rw->tp);
        break;
    case RW_AGENT:
        rw->rc = run_agent_loop(rw->text, rw->p, rw->w, rw->s, rw->t, rw->tp, a->max_tokens,
                                a->temperature, a->top_p, rw->rag);
        break;
    }
}

/* Runs one ReplWork as an engine job; pieces go to on_piece. */
static void repl_run(CliApp *app, ReplWork *rw, ReplWorkKind kind, const char *text,
                     CliPieceFn on_piece, void *ud) {
    GenerationParams gp;
    args_fill_gen_params(rw->args, &gp);
    rw->kind = kind;
    rw->text = text;
    rw->rc = -1;
    if (cli_job_run(app, repl_job, rw, &gp, on_piece, ud, NULL) != 0)
        fprintf(stderr, "[REPL] the engine did not run the request\n");
}

static void repl_piece(const char *piece, void *ud) {
    (void)repl_token_callback(piece, ud);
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
            printf("  /agent <prompt>     Run agentic tool loop\n");
            printf("  /memory list        List all stored memories (Phase 15)\n");
            printf("  /memory search <q>  Manually search memories (Phase 15)\n");
            printf("  /memory save <text> Manually save a memory (Phase 15)\n");
            continue;
        }

        if (strcmp(line, "/context") == 0) {
            print_kv_stats(s, p);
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

        /* /agent <prompt> */
        if (strncmp(line, "/agent ", 7) == 0 || strcmp(line, "/agent") == 0) {
            const char *agent_prompt = (strncmp(line, "/agent ", 7) == 0) ? (line + 7) : "";
            repl_run(app, &rw, RW_AGENT, agent_prompt, NULL, NULL);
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

        ReplGenContext rc;
        md_render_init(&rc.md, stdout, color_enabled);
        tn_live_stats_init(&rc.live);
        rc.is_tty = is_tty;
        rc.color_enabled = color_enabled;

        int64_t start_time = timer_now_us();
        repl_run(app, &rw, RW_GENERATE, line, repl_piece, &rc);
        md_render_flush(&rc.md);
        if (rc.is_tty && rc.live.count >= 2) fprintf(stderr, "\n"); /* move past the live tok/s line */
        md_render_free(&rc.md);
        int64_t end_time = timer_now_us();
        printf("\n");

        if (args->verbose) {
            printf("\n[Generation took %.2fs]\n", (end_time - start_time) / 1000000.0);
        }

    }
}
