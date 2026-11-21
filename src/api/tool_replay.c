/*
 * api/tool_replay.c — see api/tool_replay.h.
 */
#include "api/tool_replay.h"
#include "api/json_value.h"
#include "api/json_write.h"

#include <pthread.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    char   owner[65];
    char  *raw, *content;
    ToolCall *calls;      /* heap copies */
    int    n;
    size_t bytes;
} Turn;

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static Turn   g_ring[TOOL_REPLAY_MAX];   /* oldest at g_head */
static int    g_head, g_n;
static size_t g_bytes;

static void turn_free(Turn *t) {
    for (int i = 0; i < t->n; i++) {
        free(t->calls[i].id);
        free(t->calls[i].name);
        free(t->calls[i].arguments);
    }
    free(t->calls);
    free(t->raw);
    free(t->content);
    memset(t, 0, sizeof(*t));
}

static void drop_oldest(void) {
    g_bytes -= g_ring[g_head].bytes;
    turn_free(&g_ring[g_head]);
    g_head = (g_head + 1) % TOOL_REPLAY_MAX;
    g_n--;
}

/* A heap copy of the turn, or 0 out of memory. */
static int turn_make(Turn *t, const char *owner, const char *raw, const char *content, const ToolCall *calls,
                     int n) {
    memset(t, 0, sizeof(*t));
    strncpy(t->owner, owner ? owner : "", sizeof(t->owner) - 1);
    t->raw = strdup(raw);
    t->content = strdup(content ? content : "");
    t->calls = (ToolCall *)calloc((size_t)n, sizeof(ToolCall));
    int ok = t->raw && t->content && t->calls;
    t->bytes = ok ? strlen(raw) + strlen(t->content) + sizeof(*t) : 0;
    for (int i = 0; ok && i < n; i++) {
        t->calls[i].id = strdup(calls[i].id);
        t->calls[i].name = strdup(calls[i].name);
        t->calls[i].arguments = strdup(calls[i].arguments);
        t->n = i + 1;
        ok = t->calls[i].id && t->calls[i].name && t->calls[i].arguments;
        if (ok) t->bytes += strlen(calls[i].id) + strlen(calls[i].name) + strlen(calls[i].arguments);
    }
    if (!ok) turn_free(t);
    return ok;
}

void tool_replay_put(const char *owner, const char *raw, const char *content, const ToolCall *calls, int n) {
    if (!raw || !calls || n <= 0 || strstr(raw, "</think>")) return;
    Turn t;
    if (!turn_make(&t, owner, raw, content, calls, n)) return;
    if (t.bytes > TOOL_REPLAY_MAX_BYTES) { turn_free(&t); return; }
    pthread_mutex_lock(&g_mu);
    while (g_n > 0 && (g_n == TOOL_REPLAY_MAX || g_bytes + t.bytes > TOOL_REPLAY_MAX_BYTES)) drop_oldest();
    g_ring[(g_head + g_n) % TOOL_REPLAY_MAX] = t;
    g_n++;
    g_bytes += t.bytes;
    pthread_mutex_unlock(&g_mu);
}

void tool_replay_clear(void) {
    pthread_mutex_lock(&g_mu);
    while (g_n > 0) drop_oldest();
    g_head = 0;
    pthread_mutex_unlock(&g_mu);
}

/* 1 when the client's call (an OpenAI tool_calls entry) is c: the same id,
 * name and arguments (compared as compact JSON, as the turn keeps them). */
static int call_matches(const JsonValue *tc, const ToolCall *c) {
    const JsonValue *id = json_value_get(tc, "id"), *fn = json_value_get(tc, "function");
    const JsonValue *name = json_value_get(fn, "name"), *args = json_value_get(fn, "arguments");
    if (!json_value_is_str(id, c->id) || !json_value_is_str(name, c->name) || !args) return 0;
    char *compact = NULL;
    if (args->type == JV_STR) {
        JsonValue *p = json_value_parse(args->s, args->len, NULL, NULL, 0);
        compact = p ? json_value_dump(p) : NULL;
        json_value_free(p);
    } else {
        compact = json_value_dump(args);
    }
    int same = compact && strcmp(compact, c->arguments) == 0;
    free(compact);
    return same;
}

/* 1 when assistant message m (with tool_calls) is turn t, as the client
 * was given it: the calls in order, and the same content ("" for null). */
static int turn_matches(const JsonValue *m, const Turn *t) {
    const JsonValue *tc = json_value_get(m, "tool_calls"), *ct = json_value_get(m, "content");
    if (!tc || tc->type != JV_ARR || tc->n != t->n) return 0;
    const char *content = !ct || ct->type == JV_NULL ? "" : ct->type == JV_STR ? ct->s : NULL;
    if (!content || strcmp(content, t->content) != 0) return 0;
    for (int i = 0; i < t->n; i++)
        if (!call_matches(&tc->v[i], &t->calls[i])) return 0;
    return 1;
}

/* The raw text of owner's turn that m is (heap), or NULL. */
static char *find_raw(const JsonValue *m, const char *owner) {
    char *raw = NULL;
    pthread_mutex_lock(&g_mu);
    for (int k = g_n - 1; k >= 0 && !raw; k--) {   /* newest first */
        const Turn *t = &g_ring[(g_head + k) % TOOL_REPLAY_MAX];
        if (strcmp(t->owner, owner) == 0 && turn_matches(m, t)) raw = strdup(t->raw);
    }
    pthread_mutex_unlock(&g_mu);
    return raw;
}

char *tool_replay_apply(const char *messages_json, const char *owner, int *n_replayed) {
    *n_replayed = 0;
    pthread_mutex_lock(&g_mu);
    int empty = g_n == 0;
    pthread_mutex_unlock(&g_mu);
    if (!messages_json || empty) return NULL;   /* nothing kept: no parse */
    JsonValue *m = json_value_parse(messages_json, strlen(messages_json), NULL, NULL, 0);
    if (!m || m->type != JV_ARR) { json_value_free(m); return NULL; }
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "[");
    for (int i = 0; i < m->n; i++) {
        const JsonValue *msg = &m->v[i];
        char *raw = json_value_is_str(json_value_get(msg, "role"), "assistant") &&
                    json_value_get(msg, "tool_calls") ? find_raw(msg, owner ? owner : "") : NULL;
        if (i) jb_raw(&jb, ",");
        if (raw) {
            jb_raw(&jb, "{\"role\":\"assistant\",\"content\":");
            jb_str(&jb, raw);
            jb_raw(&jb, "}");
            free(raw);
            (*n_replayed)++;
            continue;
        }
        char *one = json_value_dump(msg);
        if (!one) { jb.err = 1; break; }
        jb_raw(&jb, one);
        free(one);
    }
    jb_raw(&jb, "]");
    json_value_free(m);
    char *out = jb_finish(&jb);
    if (*n_replayed == 0) { free(out); return NULL; }
    return out;
}
