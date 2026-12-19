/*
 * engine/job_spec — an engine job's request half as bytes (job_spec.h).
 *
 * Layout: a fixed header (magic, version, the sizes of the structs that
 * cross as bytes, the job's scalars), the GenerationParams and MctsOptions
 * bytes with every pointer cleared, then the pointed-at data as blobs in a
 * fixed order. A blob is a u32 length and a u32 presence flag, then the
 * bytes padded to 8, so every blob starts 8-aligned in the reader's copy
 * and an int or float array can be used where it lies. Strings carry their
 * NUL. Integers are in host order: both ends are one build on one host.
 */
#include "engine/job_spec.h"

#include "sampling/gbnf.h"
#include "transformer/steering.h"

#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define JS_MAGIC   0x534a5644u   /* "DVJS" */
#define JS_VERSION 1u
#define JS_ALIGN   8u

/* The GenerationParams strings that cross as they are, in blob order. The
 * writer and the reader both walk this list. */
static const size_t k_gp_strings[] = {
    offsetof(GenerationParams, grammar_trigger.word),
    offsetof(GenerationParams, grammar_trigger.skip_open),
    offsetof(GenerationParams, grammar_trigger.skip_close),
    offsetof(GenerationParams, grammar_trigger.lead),
    offsetof(GenerationParams, grammar_trigger.alt),
    offsetof(GenerationParams, messages_json),
    offsetof(GenerationParams, tools_json),
    offsetof(GenerationParams, template_kwargs),
    offsetof(GenerationParams, system_prompt),
    offsetof(GenerationParams, chat_template),
    offsetof(GenerationParams, assistant_prefix),
    offsetof(GenerationParams, session_id),
};
#define N_GP_STRINGS (sizeof(k_gp_strings) / sizeof(k_gp_strings[0]))

static const char **gp_string(GenerationParams *gp, size_t i) {
    return (const char **)(void *)((char *)gp + k_gp_strings[i]);
}

/* Clears every pointer GenerationParams and MctsOptions hold. A pointer
 * field added to either struct must be added here and, when its data must
 * cross, to the blobs below. */
static void clear_pointers(GenerationParams *gp, MctsOptions *mcts) {
    for (size_t i = 0; i < N_GP_STRINGS; i++) *gp_string(gp, i) = NULL;
    gp->grammar = NULL;
    gp->roles = gp->contents = NULL;
    for (int i = 0; i < GEN_MAX_STOP; i++) gp->stop[i] = NULL;
    gp->bias_ids = NULL;
    gp->bias_vals = NULL;
    gp->stop_token_ids = NULL;
    gp->prompt_ids = NULL;
    gp->prefix_cache = NULL;
    gp->prompt_store = NULL;
    gp->steer.v = NULL;
    gp->lora = NULL;
    gp->kv_store = NULL;
    gp->pool_out = NULL;
    gp->stats = NULL;
    gp->abort = NULL;
    gp->progress = NULL;
    mcts->step_delim = NULL;
}

/* ── Writing ───────────────────────────────────────────────────────────── */

typedef struct { unsigned char *p; size_t n, cap; int oom; } Enc;

static void put(Enc *e, const void *src, size_t n) {
    size_t pad = (JS_ALIGN - n % JS_ALIGN) % JS_ALIGN;
    if (e->oom) return;
    if (e->n + n + pad > e->cap) {
        size_t c = e->cap ? e->cap : 1024;
        while (c < e->n + n + pad) c *= 2;
        unsigned char *np = (unsigned char *)realloc(e->p, c);
        if (!np) { e->oom = 1; return; }
        e->p = np;
        e->cap = c;
    }
    if (n) memcpy(e->p + e->n, src, n);
    memset(e->p + e->n + n, 0, pad);
    e->n += n + pad;
}

static void put_blob(Enc *e, const void *data, size_t len) {
    uint32_t h[2] = { (uint32_t)len, data != NULL };
    if (len > UINT32_MAX) { e->oom = 1; return; }
    put(e, h, sizeof(h));
    if (data) put(e, data, len);
}

static void put_str(Enc *e, const char *s) { put_blob(e, s, s ? strlen(s) + 1 : 0); }

/* A count of elements of size el at p: NULL when there are none. */
static void put_array(Enc *e, const void *p, int count, size_t el) {
    put_blob(e, count > 0 ? p : NULL, count > 0 ? (size_t)count * el : 0);
}

typedef struct {
    uint32_t magic, version, gp_size, mcts_size;
    int32_t  kind, priority, best_of, use_cache, prompt_tokens;
    uint32_t want;
    char     public_id[48];
    int64_t  link_deadline_ns;
} JsHeader;

int job_spec_write(const EngineJob *job, const JobSpecRefs *refs, unsigned char **out,
                   size_t *len) {
    const GenerationParams *gp = &job->gp;
    if ((gp->grammar != NULL) != (refs->grammar_text != NULL) ||
        (gp->lora != NULL) != (refs->lora_name != NULL))
        return -1;
    JsHeader h;
    memset(&h, 0, sizeof(h));
    h.magic = JS_MAGIC;
    h.version = JS_VERSION;
    h.gp_size = (uint32_t)sizeof(GenerationParams);
    h.mcts_size = (uint32_t)sizeof(MctsOptions);
    h.kind = (int32_t)job->kind;
    h.priority = job->priority;
    h.best_of = job->best_of;
    h.use_cache = job->use_cache;
    h.prompt_tokens = job->prompt_tokens;
    h.want = (gp->kv_store ? JOB_SPEC_WANT_KV_STORE : 0u) |
             (gp->pool_out ? JOB_SPEC_WANT_POOL_OUT : 0u);
    memcpy(h.public_id, job->public_id, sizeof(h.public_id));
    h.link_deadline_ns = job->link_deadline_ns;
    GenerationParams g = *gp;
    MctsOptions m = job->mcts;
    clear_pointers(&g, &m);

    Enc e = { NULL, 0, 0, 0 };
    put(&e, &h, sizeof(h));
    put(&e, &g, sizeof(g));
    put(&e, &m, sizeof(m));
    put_str(&e, job->prompt);
    for (size_t i = 0; i < N_GP_STRINGS; i++) put_str(&e, *gp_string((GenerationParams *)gp, i));
    for (int i = 0; i < gp->n_stop && i < GEN_MAX_STOP; i++) put_str(&e, gp->stop[i]);
    for (int i = 0; i < gp->n_messages; i++) put_str(&e, gp->roles ? gp->roles[i] : NULL);
    for (int i = 0; i < gp->n_messages; i++) put_str(&e, gp->contents ? gp->contents[i] : NULL);
    put_array(&e, gp->bias_ids, gp->n_bias, sizeof(int));
    put_array(&e, gp->bias_vals, gp->n_bias, sizeof(float));
    put_array(&e, gp->stop_token_ids, gp->n_stop_token_ids, sizeof(int));
    put_array(&e, gp->prompt_ids, gp->n_prompt_ids, sizeof(int));
    put_str(&e, job->mcts.step_delim);
    put_str(&e, refs->grammar_text);
    put_str(&e, refs->lora_name);
    put_str(&e, gp->steer.v ? gp->steer.v->name : NULL);
    put_str(&e, refs->model_id);
    put_blob(&e, refs->payload, refs->payload ? refs->payload_len : 0);
    if (e.oom) { free(e.p); return -1; }
    *out = e.p;
    *len = e.n;
    return 0;
}

/* ── Reading ───────────────────────────────────────────────────────────── */

typedef struct {
    const unsigned char *p;   /* the reader's copy (8-aligned) */
    size_t n, off;
    char  *err;
    size_t err_cap;
    int    bad;
} Dec;

static void dec_fail(Dec *d, const char *fmt, ...) {
    if (d->bad) return;
    d->bad = 1;
    if (!d->err || !d->err_cap) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(d->err, d->err_cap, fmt, ap);
    va_end(ap);
}

static void get(Dec *d, void *dst, size_t n) {
    size_t pad = (JS_ALIGN - n % JS_ALIGN) % JS_ALIGN;
    if (d->bad) return;
    if (n + pad > d->n - d->off) { dec_fail(d, "job spec truncated at byte %zu", d->off); return; }
    memcpy(dst, d->p + d->off, n);
    d->off += n + pad;
}

/* A blob in place: *data NULL when absent (or on a malformed spec). */
static void get_blob(Dec *d, const void **data, size_t *len) {
    uint32_t h[2] = { 0, 0 };
    *data = NULL;
    *len = 0;
    get(d, h, sizeof(h));
    if (d->bad || !h[1]) return;
    size_t pad = (JS_ALIGN - h[0] % JS_ALIGN) % JS_ALIGN;
    if ((size_t)h[0] + pad > d->n - d->off) {
        dec_fail(d, "job spec blob of %u bytes past its end", (unsigned)h[0]);
        return;
    }
    *data = d->p + d->off;
    *len = h[0];
    d->off += (size_t)h[0] + pad;
}

static const char *get_str(Dec *d) {
    const void *s;
    size_t n;
    get_blob(d, &s, &n);
    if (s && (n == 0 || ((const char *)s)[n - 1] != '\0')) {
        dec_fail(d, "job spec string not terminated at byte %zu", d->off);
        return NULL;
    }
    return d->bad ? NULL : (const char *)s;
}

/* An array of count elements of size el, or NULL when count is 0. */
static const void *get_array(Dec *d, int count, size_t el) {
    const void *p;
    size_t n;
    get_blob(d, &p, &n);
    if (d->bad) return NULL;
    if (count < 0 || n != (size_t)(count > 0 ? count : 0) * el || (count > 0) != (p != NULL)) {
        dec_fail(d, "job spec array of %zu bytes for %d elements", n, count);
        return NULL;
    }
    return p;
}

static int read_header(Dec *d, EngineJob *job, JobSpecRead *rd) {
    JsHeader h;
    memset(&h, 0, sizeof(h));   /* get() leaves it alone on a short spec */
    get(d, &h, sizeof(h));
    if (d->bad) return -1;
    if (h.magic != JS_MAGIC || h.version != JS_VERSION) {
        dec_fail(d, "not a job spec of this version (magic %08x, version %u)", h.magic,
                 (unsigned)h.version);
        return -1;
    }
    if (h.gp_size != sizeof(GenerationParams) || h.mcts_size != sizeof(MctsOptions)) {
        dec_fail(d, "job spec from another build (GenerationParams %u bytes, here %zu)",
                 (unsigned)h.gp_size, sizeof(GenerationParams));
        return -1;
    }
    if (h.kind < ENGINE_JOB_EXCLUSIVE || h.kind > ENGINE_JOB_ENCODER) {
        dec_fail(d, "job spec of kind %d", (int)h.kind);
        return -1;
    }
    job->kind = (EngineJobKind)h.kind;
    job->priority = h.priority;
    job->best_of = h.best_of;
    job->use_cache = h.use_cache;
    job->prompt_tokens = h.prompt_tokens;
    memcpy(job->public_id, h.public_id, sizeof(job->public_id));
    job->public_id[sizeof(job->public_id) - 1] = '\0';
    job->link_deadline_ns = h.link_deadline_ns;
    rd->want = h.want;
    get(d, &job->gp, sizeof(job->gp));
    get(d, &job->mcts, sizeof(job->mcts));
    if (d->bad) return -1;
    clear_pointers(&job->gp, &job->mcts);
    return 0;
}

/* The counts the blobs depend on, checked before any is read. */
static int counts_ok(Dec *d, const GenerationParams *gp) {
    if (gp->n_stop < 0 || gp->n_stop > GEN_MAX_STOP || gp->n_messages < 0 || gp->n_bias < 0 ||
        gp->n_stop_token_ids < 0 || gp->n_prompt_ids < 0) {
        dec_fail(d, "job spec with a negative count");
        return 0;
    }
    /* Each message is two blobs of at least a header each. */
    if ((size_t)gp->n_messages > (d->n - d->off) / 16) {
        dec_fail(d, "job spec claims %d messages", gp->n_messages);
        return 0;
    }
    return 1;
}

static int read_messages(Dec *d, GenerationParams *gp, JobSpecRead *rd) {
    if (gp->n_messages == 0) return 0;
    rd->messages = (const char **)calloc((size_t)gp->n_messages * 2, sizeof(char *));
    if (!rd->messages) { dec_fail(d, "out of memory"); return -1; }
    for (int i = 0; i < 2 * gp->n_messages; i++) rd->messages[i] = get_str(d);
    gp->roles = rd->messages;
    gp->contents = rd->messages + gp->n_messages;
    return d->bad ? -1 : 0;
}

static int read_body(Dec *d, EngineJob *job, JobSpecRead *rd) {
    GenerationParams *gp = &job->gp;
    if (!counts_ok(d, gp)) return -1;
    job->prompt = get_str(d);
    for (size_t i = 0; i < N_GP_STRINGS; i++) *gp_string(gp, i) = get_str(d);
    for (int i = 0; i < gp->n_stop; i++) gp->stop[i] = get_str(d);
    if (read_messages(d, gp, rd) != 0) return -1;
    gp->bias_ids = (const int *)get_array(d, gp->n_bias, sizeof(int));
    gp->bias_vals = (const float *)get_array(d, gp->n_bias, sizeof(float));
    gp->stop_token_ids = (const int *)get_array(d, gp->n_stop_token_ids, sizeof(int));
    gp->prompt_ids = (const int *)get_array(d, gp->n_prompt_ids, sizeof(int));
    job->mcts.step_delim = get_str(d);
    const char *gbnf = get_str(d);
    rd->lora_name = get_str(d);
    rd->steer_name = get_str(d);
    rd->model_id = get_str(d);
    get_blob(d, &rd->payload, &rd->payload_len);
    if (d->bad) return -1;
    if (d->off != d->n) {
        dec_fail(d, "job spec has %zu bytes past its last field", d->n - d->off);
        return -1;
    }
    if (gbnf) {
        char why[160] = "";
        rd->grammar = gbnf_compile(gbnf, why, sizeof(why));
        if (!rd->grammar) { dec_fail(d, "job spec grammar does not compile: %s", why); return -1; }
        gp->grammar = rd->grammar;
    }
    return 0;
}

int job_spec_read(const void *buf, size_t len, EngineJob *job, JobSpecRead *rd, char *err,
                  size_t err_cap) {
    memset(job, 0, sizeof(*job));
    job_spec_release(rd);
    Dec d = { NULL, len, 0, err, err_cap, 0 };
    rd->arena = (unsigned char *)malloc(len ? len : 1);
    if (!rd->arena) { dec_fail(&d, "out of memory"); return -1; }
    if (len) memcpy(rd->arena, buf, len);
    d.p = rd->arena;
    if (read_header(&d, job, rd) != 0 || read_body(&d, job, rd) != 0) {
        job_spec_release(rd);
        memset(job, 0, sizeof(*job));
        return -1;
    }
    return 0;
}

void job_spec_release(JobSpecRead *rd) {
    if (!rd) return;
    if (rd->grammar) gbnf_free(rd->grammar);
    free(rd->messages);
    free(rd->arena);
    memset(rd, 0, sizeof(*rd));
}
