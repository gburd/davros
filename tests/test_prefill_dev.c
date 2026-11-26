/*
 * tests/test_prefill_dev.c: a prefill device beside the CPU in the batch
 * core (engine/prefill_dev.h, ROADMAP 5.7). Needs a model: DAVROS_TEST_MODEL
 * or models/smollm2-q8_0.gguf (skipped when absent).
 *
 * The device is a fake prefill part (the davros-openvino module's ops,
 * prefill_begin / prefill_end) that computes on the CPU: it reads the past
 * through kv_get into a RunState of its own, runs the chunk with
 * transformer_forward_multi_rows (head 0) and hands the chunk's K and V
 * back through kv_put. Its arithmetic is the CPU's, so the server's text
 * must not change at all; what is checked is the plumbing: the KV the
 * device writes into the host's RunState is the KV decode reads.
 *
 * Checked, greedy, four requests at once with prompts of about 150 tokens
 * and 24 tokens each, steps of 128 rows, chunks of 16 to 128 rows (the
 * second chunk of a prompt reads the first one's KV from the host):
 *   1. the text equals the batch core without a device, contiguous and
 *      paged KV (rows reach the device: its row counter);
 *   2. a device that declines every chunk (its graphs "not compiled"):
 *      the text is unchanged and the CPU ran every row (the declined
 *      counter);
 *   3. a device that drops its K and V (plants the bug the KV callbacks
 *      guard against): the text changes.
 */
#include "test_harness.h"
#include "cli/model_load.h"
#include "engine/batch_core.h"
#include "math/simd_dispatch.h"
#include "speculative/spec_scratch.h"
#include "threading/thread_pool.h"
#include "tokenizer/tokenizer_gguf.h"
#include "transformer/forward.h"
#include "transformer/gen_params.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define N 4
#define MAX_TOK 24
#define CHUNK 128

static LoadedModel M;
static Tokenizer T;
static ThreadPool *TP;

/* ── The fake prefill part ───────────────────────────────────────────── */

enum { FAKE_OK = 0, FAKE_DECLINE = 1, FAKE_DROP_KV = 2 };

struct DvPart {
    int              mode;
    RunState         rs;    /* the device's own KV, filled from kv_get each chunk */
    SpecBatchScratch sb;
    DvPrefill        cur;
    float           *out, *buf;
    int              hd, n_kv;
};

static int fake_begin(DvPart *p, const DvPrefill *s) {
    if (p->mode == FAKE_DECLINE) return 1;
    const Config *cfg = &M.config;
    const int L = cfg->n_layers, ms = p->rs.max_seq_len;
    /* The past, through the host's callback, into the device's own KV. */
    for (int l = 0; l < L && s->pos0 > 0; l++)
        for (int v = 0; v < 2; v++) {
            s->kv_get(s->ud, l, v, p->buf, ms);
            float *dst = v ? p->rs.value_cache : p->rs.key_cache;
            for (int h = 0; h < p->n_kv; h++)
                for (int t = 0; t < s->pos0; t++)
                    memcpy(dst + kv_row(&p->rs, l, h, t, p->n_kv) * p->hd,
                           p->buf + ((size_t)h * ms + t) * p->hd, (size_t)p->hd * sizeof(float));
        }
    int *pos = (int *)malloc((size_t)s->n * sizeof(int));
    RunState **st = (RunState **)malloc((size_t)s->n * sizeof(RunState *));
    for (int r = 0; r < s->n; r++) { pos[r] = s->pos0 + r; st[r] = &p->rs; }
    TernaryError e = transformer_forward_multi_rows(NULL, s->x, pos, st, s->n, 0, NULL, cfg, &M.weights,
                                                    &p->sb, &M.moe_config, TP, NULL);
    free(pos);
    free(st);
    if (e != TN_OK) return -1;
    memcpy(p->out, p->sb.x, (size_t)s->n * cfg->dim * sizeof(float));
    p->cur = *s;
    return 0;
}

static const float *fake_end(DvPart *p) {
    const DvPrefill *s = &p->cur;
    const int L = M.config.n_layers;
    for (int l = 0; l < L && p->mode != FAKE_DROP_KV; l++)
        for (int v = 0; v < 2; v++) {
            const float *src = v ? p->rs.value_cache : p->rs.key_cache;
            for (int h = 0; h < p->n_kv; h++)
                for (int r = 0; r < s->n; r++)
                    memcpy(p->buf + ((size_t)h * CHUNK + r) * p->hd,
                           src + kv_row(&p->rs, l, h, s->pos0 + r, p->n_kv) * p->hd, (size_t)p->hd * sizeof(float));
            s->kv_put(s->ud, l, v, p->buf, CHUNK);
        }
    return p->out;
}

static DvBackendOps g_fake;

static DvPart *fake_part(int mode) {
    DvPart *p = (DvPart *)calloc(1, sizeof(*p));
    p->mode = mode;
    p->hd = M.config.dim / M.config.n_heads;
    p->n_kv = M.config.n_kv_heads;
    if (run_state_alloc(&p->rs, &M.config, M.state->max_seq_len) != TN_OK ||
        spec_batch_scratch_alloc(&p->sb, &M.config, CHUNK) != TN_OK)
        return NULL;
    sw_init(&p->rs.sw, p->rs.max_seq_len, 0);
    p->out = (float *)malloc((size_t)CHUNK * M.config.dim * sizeof(float));
    p->buf = (float *)malloc((size_t)p->n_kv * p->rs.max_seq_len * p->hd * sizeof(float));
    return p;
}

static void fake_free(DvPart *p) {
    run_state_free(&p->rs);
    spec_batch_scratch_free(&p->sb);
    free(p->out);
    free(p->buf);
    free(p);
}

/* ── Serving ─────────────────────────────────────────────────────────── */

/* The four prompts through a core (paged or contiguous KV, with the part
 * or without), all at once; each one's text into text. */
static void serve(int paged, DvPart *part, char prompts[N][2048], char text[N][1024], long long *rows,
                  long long *declined) {
    static PrefixCache pc;
    prefix_cache_init(&pc, M.state->max_seq_len);
    BatchCoreOptions o;
    memset(&o, 0, sizeof(o));
    o.n_slots = N; o.max_batch_rows = 128; o.groups = 1;
    o.kv_block_size = paged ? 16 : -1;
    if (part) {
        o.prefill_ops = &g_fake;
        o.prefill_part = part;
        o.prefill_min_rows = 16;
        o.prefill_max_rows = CHUNK;
    }
    BatchCore *bc = batch_core_create(&M.config, &M.weights, M.state, &pc, NULL, &M.moe_config, &T, TP, &o);
    TEST_ASSERT(bc != NULL, "batch core");
    if (!bc) return;
    static GenerationParams gp[N];
    static GenerationStats st[N];
    static BatchCoreJob jobs[N];
    static atomic_int ab[N];
    for (int i = 0; i < N; i++) {
        memset(&jobs[i], 0, sizeof(jobs[i]));
        gen_params_default(&gp[i]);
        gp[i].max_tokens = MAX_TOK;
        gp[i].sampler.temperature = 0.0f;
        memset(&st[i], 0, sizeof(st[i]));
        gp[i].stats = &st[i];
        atomic_store(&ab[i], 0);
        jobs[i].prompt = prompts[i];
        jobs[i].gp = &gp[i];
        jobs[i].abort = &ab[i];
        text[i][0] = '\0';
        batch_core_add(bc, &jobs[i]);
    }
    int finished = 0;
    for (int it = 0; finished < N && it < 10000; it++) {
        batch_core_iterate(bc);
        for (int i = 0; i < N; i++) {
            BatchCoreJob *j = &jobs[i];
            size_t used = strlen(text[i]);
            for (size_t q = 0; q < j->out_len; q += strlen(j->out + q) + 1) {
                size_t n = strlen(j->out + q);
                if (used + n < 1024) { memcpy(text[i] + used, j->out + q, n + 1); used += n; }
            }
            j->out_len = 0;
            j->out_pieces = 0;
        }
        while (batch_core_take_done(bc)) finished++;
    }
    TEST_ASSERT(finished == N, "every request finishes");
    *rows = batch_core_prefill_rows(bc);
    *declined = batch_core_prefill_declined(bc);
    for (int i = 0; i < N; i++) free(jobs[i].out);
    batch_core_destroy(bc);
    prefix_cache_free(&pc);
}

static int same(char a[N][1024], char b[N][1024]) {
    for (int i = 0; i < N; i++)
        if (strcmp(a[i], b[i]) != 0) return 0;
    return 1;
}

int main(void) {
    tn_simd_init();
    const char *path = getenv("DAVROS_TEST_MODEL");
    if (!path) path = "models/smollm2-q8_0.gguf";
    FILE *f = fopen(path, "rb");
    if (!f) { printf("  (no model at %s; set DAVROS_TEST_MODEL) skipped\n", path); TEST_SUMMARY(); }
    fclose(f);
    TP = threadpool_create(4);
    memset(&M, 0, sizeof(M));
    if (load_gguf_model(&M, path, true, 512, TP, false) != TN_OK ||
        tokenizer_load_from_gguf(&T, &M.gguf_hdr) != TN_OK ||
        !batch_core_supported(&M.weights, &M.moe_config)) {
        printf("  (model %s not usable for batching) skipped\n", path);
        threadpool_destroy(TP);
        TEST_SUMMARY();
    }
    g_fake.size = sizeof(DvBackendOps);
    g_fake.abi = DV_BACKEND_ABI;
    g_fake.name = "fakeprefill";
    g_fake.prefill_begin = fake_begin;
    g_fake.prefill_end = fake_end;

    static char prompts[N][2048];
    static const char *const words[] = { "lighthouse", "keeper", "storm", "harbour", "lantern",
                                         "ship", "wave", "rock", "night", "tide", "fog", "bell" };
    unsigned seed = 11;
    for (int i = 0; i < N; i++) {
        int n = snprintf(prompts[i], sizeof(prompts[i]), "Story %d:", i);
        for (int w = 0; w < 110 + 7 * i; w++) {
            seed = seed * 1103515245u + 12345u;
            n += snprintf(prompts[i] + n, sizeof(prompts[i]) - (size_t)n, " %s", words[(seed >> 16) % 12]);
        }
    }

    static char base[N][1024], got[N][1024];
    long long rows = 0, declined = 0;
    for (int paged = 0; paged < 2; paged++) {
        serve(paged, NULL, prompts, base, &rows, &declined);
        DvPart *p = fake_part(FAKE_OK);
        serve(paged, p, prompts, got, &rows, &declined);
        fake_free(p);
        printf("  %s: the device ran %lld prompt rows\n", paged ? "paged" : "contiguous", rows);
        TEST_ASSERT(rows >= 2 * CHUNK, paged ? "paged: prompt chunks ran on the device"
                                           : "contiguous: prompt chunks ran on the device");
        TEST_ASSERT(same(base, got), paged ? "paged: text with the prefill device == the CPU's"
                                           : "contiguous: text with the prefill device == the CPU's");
    }
    DvPart *p = fake_part(FAKE_DECLINE);
    serve(1, p, prompts, got, &rows, &declined);
    fake_free(p);
    TEST_ASSERT(rows == 0 && declined > 0, "a device that declines runs no rows; the CPU runs them");
    TEST_ASSERT(same(base, got), "declined chunks: text unchanged");
    p = fake_part(FAKE_DROP_KV);
    serve(1, p, prompts, got, &rows, &declined);
    fake_free(p);
    TEST_ASSERT(rows > 0 && !same(base, got), "a device that drops its KV changes the text (the check bites)");

    tokenizer_free(&T);
    loaded_model_free(&M);
    threadpool_destroy(TP);
    TEST_SUMMARY();
}
