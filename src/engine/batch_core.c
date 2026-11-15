/*
 * engine/batch_core.c — see engine/batch_core.h. The slot, KV-budget and
 * step logic is the Phase 23 stage 2b scheduler's (api/batch_scheduler.c,
 * 2026-10-22), rehosted without its thread, mutex and condition variables.
 */
#include "engine/batch_core.h"
#include "transformer/forward.h"
#include "speculative/spec_scratch.h"
#include "core/run_state.h"

#include <errno.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct {
    RunState    *s;
    int          owned;        /* allocated by the core (slots >= 1) */
    PrefixCache *pc;
    PrefixCache  own_pc;
    BatchCoreJob *job;         /* NULL when idle */
    unsigned long long admit_seq;
} Slot;

struct BatchCore {
    const Config *cfg;
    const TransformerWeights *w;
    const MoEConfig *mc;
    Tokenizer *tok;
    ThreadPool *tp;
    PromptStore *pstore;
    BatchCoreOptions opt;

    Slot *slots;
    SpecBatchScratch sb;
    int       *row_tok, *row_pos;
    RunState **row_state;
    int       *row_slot;
    unsigned char *row_want;
    int       *order, *count;
    float     *logits;

    BatchCoreJob *pend_head, *pend_tail;   /* added, not prepared yet */
    BatchCoreJob *staged;                  /* prepared, waiting for room */
    BatchCoreJob *done_head, *done_tail;
    int n_active;
    int last_rows;                         /* rows of the last step, for metrics */
    /* A GPU step submitted by batch_core_iterate_async, waiting for
     * batch_core_complete (rows planned in row_*, order/count). */
    int pending, pending_order;
    unsigned long long seq;
};

int batch_core_supported(const TransformerWeights *w, const MoEConfig *mc) {
    return transformer_forward_multi_supported(w, mc);
}

/* ── Output ───────────────────────────────────────────────────────────── */

/* GenSession callback (device thread): keep the piece for the engine.
 * Returns non-zero to stop once the job was cancelled. */
static int job_piece(const char *piece, void *userdata) {
    BatchCoreJob *job = (BatchCoreJob *)userdata;
    if (atomic_load_explicit(job->abort, memory_order_relaxed) || job->out_oom) return 1;
    if (!piece) return 0;
    size_t n = strlen(piece);
    if (job->out_len + n + 1 > job->out_cap) {
        size_t cap = job->out_cap ? job->out_cap * 2 : 1024;
        while (cap < job->out_len + n + 1) cap *= 2;
        char *nb = (char *)realloc(job->out, cap);
        if (!nb) { job->out_oom = 1; return 1; }
        job->out = nb;
        job->out_cap = cap;
    }
    memcpy(job->out + job->out_len, piece, n + 1);
    job->out_len += n + 1;
    job->out_pieces++;
    return 0;
}

static void push_done(BatchCore *bc, BatchCoreJob *j) {
    j->next = NULL;
    if (bc->done_tail) bc->done_tail->next = j; else bc->done_head = j;
    bc->done_tail = j;
}

/* ── Slots and KV budget ──────────────────────────────────────────────── */

static long long kv_need(const GenSession *g, const Config *cfg) {
    long long need = (long long)g->n_prompt + (g->max_tokens > 0 ? g->max_tokens : 0);
    return need < cfg->seq_len ? need : cfg->seq_len;
}

long long batch_core_kv_committed(const BatchCore *bc) {
    long long t = 0;
    for (int i = 0; bc && i < bc->opt.n_slots; i++) t += bc->slots[i].s->kv_committed;
    return t;
}

long long batch_core_kv_budget(const BatchCore *bc) { return bc ? bc->opt.kv_budget_tokens : 0; }

static void slot_release_kv(BatchCore *bc, Slot *sl) {
    prefix_cache_reset(sl->pc);   /* the cached prefix is about to vanish */
    if (!bc->opt.n_parts) run_state_kv_release(sl->s, bc->cfg);
}

/* KV positions all slots would hold if job started on slot idx. */
static long long kv_after(const BatchCore *bc, int idx, const BatchCoreJob *job) {
    long long own = bc->slots[idx].s->kv_committed, need = kv_need(&job->g, bc->cfg);
    return batch_core_kv_committed(bc) - own + (own > need ? own : need);
}

/* Free slot for job (2026-11-11). Taking a slot keeps the part of its cache
 * this prompt shares and discards the rest, so:
 *  1. the slot sharing the most with the prompt, when that is at least half
 *     of what the slot holds (llama.cpp keeps a slot when f_keep >= 0.5,
 *     server-context.cpp); a repeated prompt matches its old slot's prompt
 *     but not the reply tokens after it;
 *  2. else an empty slot, if the job fits there without evicting another
 *     slot's KV (an eviction would lose that prefix anyway);
 *  3. else the slot sharing the most, the least recently used on a tie.
 * Before, the longest match always won: prompts sharing only the chat
 * template and "Request " (26 tokens) all went to one slot, each overwrote
 * the last one's prefix, and repeating a prompt reused 26 of 516 tokens
 * while the other slots sat empty. */
static int pick_slot(BatchCore *bc, const BatchCoreJob *job, int *match_out) {
    int empty = -1, keep = -1, keep_m = 0, any = -1, any_m = -1;
    long long budget = bc->opt.kv_budget_tokens;
    for (int i = 0; i < bc->opt.n_slots; i++) {
        Slot *sl = &bc->slots[i];
        if (sl->job) continue;
        int held = sl->pc ? sl->pc->n : 0;
        int m = job->use_cache ? prefix_cache_match(sl->pc, job->g.prompt_tokens, job->g.n_prompt) : 0;
        if (m > any_m || (m == any_m && sl->admit_seq < bc->slots[any].admit_seq)) { any = i; any_m = m; }
        if (held == 0) {
            if (empty < 0 && (budget <= 0 || kv_after(bc, i, job) <= budget)) empty = i;
            continue;
        }
        if (2 * m >= held && m > keep_m) { keep = i; keep_m = m; }
    }
    int best = keep >= 0 ? keep : empty >= 0 ? empty : any;
    *match_out = best == any ? any_m
               : best >= 0 && job->use_cache
               ? prefix_cache_match(bc->slots[best].pc, job->g.prompt_tokens, job->g.n_prompt) : 0;
    return best;
}

/* Makes room for job on slot `idx`; returns 1 when it may start now. */
static int kv_make_room(BatchCore *bc, int idx, int match, const BatchCoreJob *job) {
    long long budget = bc->opt.kv_budget_tokens;
    if (budget <= 0) return 1;
    long long need = kv_need(&job->g, bc->cfg);
    for (;;) {
        Slot *own = &bc->slots[idx];
        long long own_c = own->s->kv_committed;
        if (kv_after(bc, idx, job) <= budget) return 1;
        /* Release the idle slot holding the most memory. */
        int victim = -1;
        for (int i = 0; i < bc->opt.n_slots; i++) {
            Slot *sl = &bc->slots[i];
            if (i == idx || sl->job || sl->s->kv_committed <= 0) continue;
            if (victim < 0 || sl->s->kv_committed > bc->slots[victim].s->kv_committed) victim = i;
        }
        if (victim >= 0) { slot_release_kv(bc, &bc->slots[victim]); continue; }
        if (own_c > need && match == 0 && !bc->opt.n_parts && run_state_kv_release(own->s, bc->cfg) > 0) {
            prefix_cache_reset(own->pc);
            continue;
        }
        /* Active jobs hold the rest: wait for one to finish, unless none is
         * running (then nothing would ever free it). */
        return bc->n_active == 0;
    }
}

static void start_job(BatchCore *bc, int idx, BatchCoreJob *job) {
    Slot *sl = &bc->slots[idx];
    sl->s->current_pos = 0;       /* every request is a fresh conversation */
    if (!job->use_cache) prefix_cache_reset(sl->pc);   /* KV is about to be overwritten */
    gen_session_start(&job->g, sl->s, job->use_cache ? sl->pc : NULL,
                      job->use_cache ? bc->pstore : NULL);
    sl->job = job;
    sl->admit_seq = ++bc->seq;
    bc->n_active++;
}

static void admit(BatchCore *bc) {
    for (;;) {
        int free_slots = 0;
        for (int i = 0; i < bc->opt.n_slots; i++) if (!bc->slots[i].job) free_slots++;
        if (!free_slots) return;
        if (!bc->staged) {
            BatchCoreJob *j = bc->pend_head;
            if (!j) return;
            bc->pend_head = j->next;
            if (!bc->pend_head) bc->pend_tail = NULL;
            j->next = NULL;
            if (atomic_load(j->abort)) {          /* gone before it started */
                if (j->gp && j->gp->stats) j->gp->stats->finish_reason = GEN_FINISH_CANCELLED;
                push_done(bc, j);
                continue;
            }
            j->prepared = 1;
            if (gen_session_prepare(&j->g, bc->cfg, bc->w, bc->mc, bc->tok, bc->tp,
                                    j->prompt, j->gp, job_piece, j) != 0) {
                gen_session_end(&j->g);
                push_done(bc, j);
                continue;
            }
            bc->staged = j;
        }
        int match = 0;
        int idx = pick_slot(bc, bc->staged, &match);
        if (!kv_make_room(bc, idx, match, bc->staged)) return;   /* wait for a finish */
        BatchCoreJob *j = bc->staged;
        bc->staged = NULL;
        start_job(bc, idx, j);
    }
}

/* One batched forward pass over every active job. */
/* Hands each row's logits to its session (or ends the session on err).
 * single: one row's logits; else rows: the packed wanted rows (bc->logits,
 * or the GPU's readback buffer in place). */
static void consume(BatchCore *bc, int n_order, TernaryError err, float *single, float *rows) {
    int *order = bc->order, *count = bc->count;
    int r = 0, out = 0;
    for (int o = 0; o < n_order; o++) {
        GenSession *g = &bc->slots[order[o]].job->g;
        for (int k = 0; k < count[order[o]]; k++, r++) {
            float *lg = !bc->row_want[r] ? NULL
                      : single ? single : rows + (size_t)(out++) * bc->cfg->vocab_size;
            if (err != TN_OK) { g->finish = GEN_FINISH_ERROR; g->done = 1; }
            else if (!g->done) gen_session_consume(g, lg);
        }
    }
}

/* Plans the step's rows. Returns the number of slots in order[] (0: no rows). */
static int plan(BatchCore *bc) {
    int n_slots = bc->opt.n_slots, cap = bc->opt.max_batch_rows;
    int *order = bc->order, *count = bc->count;
    int n_order = 0, rows = 0;
    memset(count, 0, (size_t)n_slots * sizeof(int));

    /* Decode rows first (one each), so generation never waits behind a
     * long prompt; prefill chunks take what is left, oldest job first. */
    for (int pass = 0; pass < 2 && rows < cap; pass++) {
        for (;;) {
            int pick = -1;
            for (int i = 0; i < n_slots; i++) {
                Slot *sl = &bc->slots[i];
                if (!sl->job || count[i] || sl->job->g.done) continue;
                if (gen_session_needs_logits(&sl->job->g) != (pass == 0)) continue;
                if (pick < 0 || sl->admit_seq < bc->slots[pick].admit_seq) pick = i;
            }
            if (pick < 0 || rows >= cap) break;
            const GenSession *g = &bc->slots[pick].job->g;
            int n = gen_session_input_rows(g, bc->row_tok + rows, bc->row_pos + rows, cap - rows);
            if (n <= 0) { count[pick] = -1; continue; }
            for (int k = 0; k < n; k++) {
                bc->row_state[rows + k] = bc->slots[pick].s;
                bc->row_slot[rows + k] = pick;
                bc->row_want[rows + k] = (g->step + k >= g->n_prompt - 1);
            }
            count[pick] = n;
            order[n_order++] = pick;
            rows += n;
        }
    }
    bc->last_rows = rows;
    return rows ? n_order : 0;
}

/* Waits for a part's fence fd and closes it. */
static void wait_fence(int fd) {
    struct pollfd pf = { fd, POLLIN, 0 };
    int r;
    do r = poll(&pf, 1, 60 * 1000);
    while (r < 0 && errno == EINTR);
    close(fd);
}

/* Runs the planned rows through parts 0 .. n-2 (a device part there is
 * waited for here), feeding each part's hidden states to the next, and
 * begins the last part. Returns 0 with the last part's fence in *fence_fd
 * (-1: already done), or -1 on a failure. */
static int parts_begin(BatchCore *bc, int *fence_fd) {
    int n = bc->opt.n_parts;
    DvStep s = { bc->last_rows, bc->row_tok, NULL, bc->row_pos, bc->row_slot, NULL };
    for (int i = 0; i < n; i++) {
        const DvBackendOps *ops = bc->opt.ops[i];
        int fd = -1;
        s.want = i == n - 1 ? bc->row_want : NULL;
        if (ops->begin(bc->opt.part[i], &s, &fd) != 0) return -1;
        if (i == n - 1) { *fence_fd = fd; return 0; }
        if (fd >= 0) wait_fence(fd);
        const float *h = ops->end(bc->opt.part[i]);
        if (!h) return -1;
        s.tokens = NULL;
        s.x = h;
    }
    return -1;
}

/* Device parts: plans and begins the step. Returns 1 with the step in
 * flight (its completion in *fence_fd), 0 when there were no rows, -1 when
 * a part failed (the rows' sessions were ended with an error). */
static int step_submit(BatchCore *bc, int *fence_fd) {
    *fence_fd = -1;
    int n_order = plan(bc);
    if (n_order == 0) return 0;
    if (parts_begin(bc, fence_fd) != 0) {
        fprintf(stderr, "[parallel] batched forward failed: %s\n", tn_error_str(TN_ERR_UNSUPPORTED));
        consume(bc, n_order, TN_ERR_UNSUPPORTED, NULL, bc->logits);
        return -1;
    }
    bc->pending = 1;
    bc->pending_order = n_order;
    return 1;
}

/* The sessions sample straight from the last part's output (a GPU's
 * readback buffer, host-cached memory): copying 8 rows of a 49k vocabulary
 * out first cost ~140 us a step on floki's laptop, more than the sampling.
 * The buffer is not touched again until the next step's begin, after every
 * row is consumed. */
static void step_finish(BatchCore *bc) {
    int last = bc->opt.n_parts - 1;
    float *rows = bc->opt.ops[last]->end(bc->opt.part[last]);
    int n_order = bc->pending_order, any_want = 0;
    bc->pending = 0;
    bc->pending_order = 0;
    for (int r = 0; r < bc->last_rows; r++) any_want |= bc->row_want[r];
    TernaryError err = any_want && !rows ? TN_ERR_UNSUPPORTED : TN_OK;
    if (err != TN_OK) fprintf(stderr, "[parallel] the device step failed\n");
    consume(bc, n_order, err, NULL, rows);
}

static void step(BatchCore *bc) {
    int rows, n_order;
    if (bc->opt.n_parts) {
        int fd;
        if (step_submit(bc, &fd) == 1) {
            if (fd >= 0) wait_fence(fd);   /* synchronous caller: wait here */
            step_finish(bc);
        }
        return;
    }
    n_order = plan(bc);
    rows = bc->last_rows;
    if (n_order == 0) return;

    /* One row (a lone job decoding): the single-sequence forward is ~5%
     * faster than a one-row batch and is exactly what generate_ex runs. */
    TernaryError err = TN_OK;
    float *single = NULL;
    if (rows == 1)
        single = transformer_forward(bc->row_tok[0], bc->row_pos[0], bc->cfg, bc->w,
                                     bc->row_state[0], bc->mc, bc->tp);
    else
        err = transformer_forward_multi_ex(bc->row_tok, bc->row_pos, bc->row_state, rows,
                                           bc->row_want, bc->cfg, bc->w, &bc->sb, bc->mc,
                                           bc->tp, bc->logits);
    if (err != TN_OK)
        fprintf(stderr, "[parallel] batched forward failed: %s\n", tn_error_str(err));
    consume(bc, n_order, err, single, bc->logits);
}

static void finish_done(BatchCore *bc) {
    for (int i = 0; i < bc->opt.n_slots; i++) {
        Slot *sl = &bc->slots[i];
        if (!sl->job || !sl->job->g.done) continue;
        BatchCoreJob *j = sl->job;
        gen_session_end(&j->g);               /* flush, snapshot, stats */
        sl->job = NULL;
        bc->n_active--;
        push_done(bc, j);
    }
}

int batch_core_last_rows(const BatchCore *bc) { return bc ? bc->last_rows : 0; }

/* Everything an iteration does before the step. Returns 1 if it should step. */
static int iterate_begin(BatchCore *bc) {
    bc->last_rows = 0;
    /* A job whose client stopped listening ends now, even mid-prompt. */
    for (int i = 0; i < bc->opt.n_slots; i++) {
        BatchCoreJob *j = bc->slots[i].job;
        if (j && atomic_load(j->abort) && !j->g.done) { j->g.finish = GEN_FINISH_CANCELLED; j->g.done = 1; }
    }
    if (bc->staged && atomic_load(bc->staged->abort)) {   /* prepared but never started */
        BatchCoreJob *j = bc->staged;
        bc->staged = NULL;
        gen_session_end(&j->g);
        if (j->gp && j->gp->stats) j->gp->stats->finish_reason = GEN_FINISH_CANCELLED;
        push_done(bc, j);
    }
    admit(bc);
    int any_done = 0;
    for (int i = 0; i < bc->opt.n_slots; i++)
        if (bc->slots[i].job && bc->slots[i].job->g.done) any_done = 1;
    return bc->n_active > 0 && !any_done;
}

void batch_core_iterate(BatchCore *bc) {
    if (iterate_begin(bc)) step(bc);
    finish_done(bc);
}

int batch_core_iterate_async(BatchCore *bc, int *fence_fd) {
    *fence_fd = -1;
    if (!bc->opt.n_parts) { batch_core_iterate(bc); return 0; }
    if (iterate_begin(bc) && step_submit(bc, fence_fd) == 1) {
        if (*fence_fd >= 0) return 1;   /* in flight: batch_core_complete after the fd signals */
        step_finish(bc);                /* already complete */
    }
    finish_done(bc);
    return 0;
}

void batch_core_complete(BatchCore *bc) {
    if (!bc->pending) return;
    step_finish(bc);
    finish_done(bc);
}

int batch_core_pending(const BatchCore *bc) { return bc && bc->pending; }

int batch_core_gpu(const BatchCore *bc) { return bc && bc->opt.n_parts > 0; }

void batch_core_add(BatchCore *bc, BatchCoreJob *job) {
    job->next = NULL;
    job->prepared = 0;
    if (job->gp && job->gp->stats) {
        memset(job->gp->stats, 0, sizeof(*job->gp->stats));
        job->gp->stats->finish_reason = GEN_FINISH_CANCELLED;  /* until the session reports */
    }
    if (bc->pend_tail) bc->pend_tail->next = job; else bc->pend_head = job;
    bc->pend_tail = job;
}

int batch_core_busy(const BatchCore *bc) {
    return bc && (bc->pend_head || bc->staged || bc->n_active > 0);
}

BatchCoreJob *batch_core_take_done(BatchCore *bc) {
    BatchCoreJob *j = bc ? bc->done_head : NULL;
    if (!j) return NULL;
    bc->done_head = j->next;
    if (!bc->done_head) bc->done_tail = NULL;
    j->next = NULL;
    return j;
}

void batch_core_reset_caches(BatchCore *bc) {
    for (int i = 0; bc && i < bc->opt.n_slots; i++) prefix_cache_reset(bc->slots[i].pc);
}

void batch_core_reset(BatchCore *bc) {
    if (!bc) return;
    /* Pending jobs were never prepared; the staged one and the active ones
     * hold sessions. A session ended here would snapshot into the prompt
     * store, so drop the store link first: the caches are being discarded. */
    if (bc->staged) {
        bc->staged->g.pstore = NULL;
        gen_session_end(&bc->staged->g);
        bc->staged = NULL;
    }
    for (int i = 0; i < bc->opt.n_slots; i++) {
        Slot *sl = &bc->slots[i];
        if (sl->job) {
            sl->job->g.pstore = NULL;
            gen_session_end(&sl->job->g);
            sl->job = NULL;
        }
        prefix_cache_reset(sl->pc);
        sl->s->current_pos = 0;
    }
    bc->pend_head = bc->pend_tail = NULL;
    bc->done_head = bc->done_tail = NULL;
    bc->n_active = 0;
    /* A step whose fence the caller saw signal but never completed: its
     * rows belonged to the sessions just ended. The GPU is done with it
     * (the caller waited), so only the bookkeeping goes. */
    if (bc->pending && bc->opt.n_parts)
        (void)bc->opt.ops[bc->opt.n_parts - 1]->end(bc->opt.part[bc->opt.n_parts - 1]);
    bc->pending = 0;
    bc->pending_order = 0;
}

/* ── Lifetime ─────────────────────────────────────────────────────────── */

static void free_all(BatchCore *bc) {
    if (bc->slots) {
        for (int i = 0; i < bc->opt.n_slots; i++) {
            Slot *sl = &bc->slots[i];
            if (!sl->owned) continue;
            if (sl->s) { run_state_free(sl->s); free(sl->s); }
            prefix_cache_free(&sl->own_pc);
        }
        free(bc->slots);
    }
    spec_batch_scratch_free(&bc->sb);
    free(bc->row_tok); free(bc->row_pos); free(bc->row_state); free(bc->row_slot); free(bc->row_want);
    free(bc->order); free(bc->count); free(bc->logits);
    free(bc);
}

BatchCore *batch_core_create(const Config *cfg, const TransformerWeights *w,
                             RunState *slot0, PrefixCache *slot0_cache,
                             PromptStore *pstore, const MoEConfig *mc,
                             Tokenizer *tok, ThreadPool *tp, const BatchCoreOptions *opt) {
    if (!cfg || !w || !slot0 || !slot0_cache || !tok || !opt || opt->n_slots < 1 ||
        opt->max_batch_rows < opt->n_slots || !batch_core_supported(w, mc) ||
        opt->n_parts < 0 || (opt->n_parts > 0 && (!opt->ops || !opt->part)))
        return NULL;
    BatchCore *bc = (BatchCore *)calloc(1, sizeof(*bc));
    if (!bc) return NULL;
    bc->cfg = cfg; bc->w = w; bc->mc = mc; bc->tok = tok; bc->tp = tp; bc->pstore = pstore;
    bc->opt = *opt;
    int n = opt->n_slots, rows = opt->max_batch_rows;
    bc->slots = (Slot *)calloc((size_t)n, sizeof(Slot));
    bc->row_tok = (int *)malloc((size_t)rows * sizeof(int));
    bc->row_pos = (int *)malloc((size_t)rows * sizeof(int));
    bc->row_state = (RunState **)malloc((size_t)rows * sizeof(RunState *));
    bc->row_slot = (int *)malloc((size_t)rows * sizeof(int));
    bc->row_want = (unsigned char *)malloc((size_t)rows);
    bc->order = (int *)malloc((size_t)n * sizeof(int));
    bc->count = (int *)malloc((size_t)n * sizeof(int));
    bc->logits = (float *)malloc((size_t)n * (size_t)cfg->vocab_size * sizeof(float));
    if (opt->n_parts) bc->pstore = NULL;   /* snapshots copy host KV; the parts hold their own */
    int ok = bc->slots && bc->row_tok && bc->row_pos && bc->row_state && bc->row_slot && bc->row_want &&
             bc->order && bc->count && bc->logits &&
             spec_batch_scratch_alloc(&bc->sb, cfg, rows) == TN_OK;
    if (ok && !slot0_cache->tokens) prefix_cache_init(slot0_cache, slot0->max_seq_len);
    for (int i = 0; ok && i < n; i++) {
        Slot *sl = &bc->slots[i];
        if (i == 0) { sl->s = slot0; sl->pc = slot0_cache; continue; }
        sl->owned = 1;
        sl->s = (RunState *)malloc(sizeof(RunState));
        if (!sl->s) { ok = 0; break; }
        memset(sl->s, 0, sizeof(*sl->s));
        if (run_state_alloc(sl->s, cfg, slot0->max_seq_len) != TN_OK) {
            free(sl->s); sl->s = NULL; ok = 0; break;
        }
        sl->s->active_lora = slot0->active_lora;   /* one adapter for every sequence */
        prefix_cache_init(&sl->own_pc, sl->s->max_seq_len);
        sl->pc = &sl->own_pc;
    }
    /* With parts the KV lives in the parts: mark the host KV resident so
     * gen_session_start never commits pages nothing reads. */
    for (int i = 0; ok && opt->n_parts && i < n; i++) bc->slots[i].s->kv_committed = bc->slots[i].s->max_seq_len;
    if (!ok) {
        fprintf(stderr, "[parallel] could not set up %d slots (out of memory?)\n", n);
        free_all(bc);
        return NULL;
    }
    return bc;
}

void batch_core_destroy(BatchCore *bc) {
    if (bc) free_all(bc);
}
