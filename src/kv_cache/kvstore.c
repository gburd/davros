/*
 * kv_cache/kvstore.c — see kv_cache/kvstore.h.
 */
#include "kv_cache/kvstore.h"
#include "core/log.h"
#include "kv_cache/kv_quant_ops.h"

#include <xtc.h>
#include <xtc_app.h>
#include <xtc_proc.h>

#include <stdlib.h>
#include <string.h>

/* Requests (the first byte):
 *   'P' cast: KvDiskCkpt * (the server owns it)
 *   'T' call: KvTextReq, reply KvTextRep
 *   'L' call: KvLoadReq, reply KvLoadRep
 *   'C' call: KvLoadReq (have, max unused), reply int: the longest prefix
 *       of tokens[0..n) a checkpoint holds
 * Pointers travel in the messages: client and server share the process,
 * and every call waits for its reply (no timeout), so what a request
 * points at outlives its handling. */
typedef struct { char kind; KvDiskCkpt *c; } KvPutMsg;
typedef struct { char kind; uint64_t key; const char *text; size_t len; } KvTextReq;
typedef struct { int n; int *tokens; size_t text_len; } KvTextRep;
typedef struct { char kind; uint64_t key; const int *tokens; int n, have, max; } KvLoadReq;
typedef struct { int m; float *kv; } KvLoadRep;

static void ckpt_free(KvDiskCkpt *c) {
    if (!c) return;
    free(c->text);
    free(c->tokens);
    free(c->kv);
    free(c);
}

static int64_t now_s(void) { return xtc_clock_real() / 1000000000LL; }

static void publish(KvStore *k) {
    KvDiskStats st;
    kv_disk_stats(k->disk, &st);
    atomic_store(&k->entries, st.entries);
    atomic_store(&k->bytes, (long long)st.bytes);
    atomic_store(&k->evictions, st.evictions);
    atomic_store(&k->corrupt, st.corrupt);
}

static int on_init(void *state) {
    KvStore *k = (KvStore *)state;
    kv_disk_close(k->disk);   /* a killed predecessor's index (it ran no terminate) */
    k->disk = NULL;
    k->engine_ref = 0;
    if (kv_disk_open(&k->disk, k->dir, k->budget, &k->model) != 0) {
        DLOG_ERROR("[kv-disk] cannot use {}: KV checkpoints are off", k->dir);
        k->disk = NULL;
    }
    if (k->disk) publish(k);
    return XTC_OK;   /* a server without a directory answers every call with a miss */
}

static void on_terminate(void *state, int reason) {
    (void)reason;
    KvStore *k = (KvStore *)state;
    kv_disk_close(k->disk);
    k->disk = NULL;
}

/* A checkpoint to write. Masked: a kill waits for the rename. */
static int on_cast(void *state, const void *msg, size_t sz) {
    KvStore *k = (KvStore *)state;
    if (sz == 1 && ((const char *)msg)[0] == 'Z') return XTC_SVR_STOP;   /* on_info: the drain ends */
    if (sz != sizeof(KvPutMsg) || ((const char *)msg)[0] != 'P') return XTC_SVR_CONTINUE;
    KvPutMsg m;
    memcpy(&m, msg, sizeof(m));
    (void)xtc_mask_enter();
    if (k->disk && kv_disk_put(k->disk, m.c, now_s()) == 0) atomic_fetch_add(&k->puts, 1);
    else atomic_fetch_add(&k->put_drops, 1);
    ckpt_free(m.c);
    if (k->disk) publish(k);
    (void)xtc_mask_leave();
    return XTC_SVR_CONTINUE;
}

static int on_call(void *state, const void *req, size_t sz, xtc_svr_call_t *call) {
    KvStore *k = (KvStore *)state;
    const char kind = sz ? ((const char *)req)[0] : 0;
    (void)xtc_mask_enter();
    if (kind == 'T' && sz == sizeof(KvTextReq)) {
        KvTextReq r;
        memcpy(&r, req, sizeof(r));
        KvTextRep rep = { 0, NULL, 0 };
        if (k->disk)
            rep.n = kv_disk_match_text(k->disk, r.key, r.text, r.len, &rep.tokens, &rep.text_len);
        (void)xtc_svr_reply(call, &rep, sizeof(rep));
    } else if (kind == 'L' && sz == sizeof(KvLoadReq)) {
        KvLoadReq r;
        memcpy(&r, req, sizeof(r));
        KvLoadRep rep = { r.have, NULL };
        int id = -1, m = k->disk ? kv_disk_match_tokens(k->disk, r.key, r.tokens, r.n, r.max, &id) : 0;
        if (m > r.have && kv_disk_load(k->disk, id, m, &rep.kv, now_s()) == 0) rep.m = m;
        if (k->disk) publish(k);
        (void)xtc_svr_reply(call, &rep, sizeof(rep));
    } else if (kind == 'C' && sz == sizeof(KvLoadReq)) {
        KvLoadReq r;
        memcpy(&r, req, sizeof(r));
        int id = -1;
        int held = k->disk ? kv_disk_match_tokens(k->disk, r.key, r.tokens, r.n, r.n, &id) : 0;
        (void)xtc_svr_reply(call, &held, sizeof(held));
    } else {
        (void)xtc_svr_reply(call, NULL, 0);
    }
    (void)xtc_mask_leave();
    return XTC_SVR_CONTINUE;
}

/* The app's drain: the engine writes its shutdown checkpoints as it
 * stops, so stay until the engine is gone (its DOWN), then stop. Without
 * an engine, stop at once. */
static int on_info(void *state, const void *msg, size_t sz) {
    KvStore *k = (KvStore *)state;
    if (xtc_app_is_shutdown_msg(msg, sz)) {
        xtc_pid_t eng;
        if (k->reg && xtc_reg_get(k->reg, "engine", &eng) == XTC_OK &&
            xtc_monitor(eng, &k->engine_ref) == XTC_OK)
            return XTC_SVR_CONTINUE;
        /* The engine is gone: what it sent is already in the mailbox,
         * ahead of this marker. */
        static const char stop = 'Z';
        return xtc_svr_cast(xtc_self(), &stop, 1) == XTC_OK ? XTC_SVR_CONTINUE : XTC_SVR_STOP;
    }
    xtc_down_info_t di = XTC_DOWN_INFO_INIT;
    if (k->engine_ref && xtc_down_decode_ex(msg, sz, &di) == XTC_OK && di.ref == k->engine_ref)
        return XTC_SVR_STOP;
    return XTC_SVR_CONTINUE;
}

static const xtc_svr_callbacks_t g_cb = {
    .size = sizeof(xtc_svr_callbacks_t),
    .init = on_init,
    .handle_call = on_call,
    .handle_cast = on_cast,
    .handle_info = on_info,
    .terminate = on_terminate,
};

int kvstore_init(KvStore *k, const char *dir, uint64_t budget_bytes, const KvDiskModel *m,
                 int min_tokens) {
    memset(k, 0, sizeof(*k));
    if (dir && *dir) snprintf(k->dir, sizeof(k->dir), "%s", dir);
    k->budget = budget_bytes;
    if (m) k->model = *m;
    k->min_tokens = min_tokens > 0 ? min_tokens : 1;
    k->child.size = sizeof(k->child);
    k->child.cb = &g_cb;
    k->child.state = k;
    return 0;
}

int kvstore_enabled(const KvStore *k) { return k && k->dir[0] && k->budget > 0; }

void kvstore_prepare(KvStore *k, xtc_reg_t *reg) { k->reg = reg; }

static int server(KvStore *k, xtc_pid_t *pid) {
    return kvstore_enabled(k) && k->reg && xtc_reg_get(k->reg, "kvstore", pid) == XTC_OK;
}

int kvstore_put(KvStore *k, KvDiskCkpt *c) {
    xtc_pid_t pid;
    KvPutMsg m = { 'P', c };
    if (!c || !server(k, &pid) || xtc_svr_cast(pid, &m, sizeof(m)) != XTC_OK) {
        ckpt_free(c);
        if (k) atomic_fetch_add(&k->put_drops, 1);
        return -1;
    }
    return 0;
}

int kvstore_key(KvKey k, uint64_t *out) {
    *out = 0;
    if (k.steer) return -1;
    if (!k.lora && !k.salt) return 0;   /* the base model, unsalted: key 0 */
    uint64_t h = 0xcbf29ce484222325ULL;
    h = (h ^ k.lora) * 0x100000001b3ULL;
    h = (h ^ k.salt) * 0x100000001b3ULL;
    h ^= h >> 29;
    *out = h ? h : 1;
    return 0;
}

/* The longest prefix of tokens[0..n) a checkpoint under key holds. */
static int held_prefix(KvStore *k, xtc_pid_t pid, uint64_t key, const int *tokens, int n) {
    KvLoadReq r = { 'C', key, tokens, n, 0, n };
    void *rep = NULL;
    size_t sz = 0;
    int c = 0;
    if (xtc_svr_call(pid, &r, sizeof(r), &rep, &sz, -1) == XTC_OK && rep && sz == sizeof(int))
        memcpy(&c, rep, sizeof(c));
    xtc_free(rep);
    (void)k;
    return c;
}

int kvstore_put_state(KvStore *k, KvKey key, const RunState *s, const int *tokens, int n,
                      const char *text, size_t text_len, int text_tokens, int reason) {
    xtc_pid_t pid;
    uint64_t dk;
    if (!s || !s->key_cache || s->kv_type != KV_TYPE_F32 || !tokens || !kvstore_enabled(k) ||
        n < k->min_tokens || kvstore_key(key, &dk) != 0 || !server(k, &pid))
        return -1;
    /* Worth a write only when it adds enough to what the store holds; a
     * prompt also only when that is a quarter of it, so a conversation's
     * checkpoint is rewritten each time it grows by a quarter, not every
     * turn (the rewrites cost O(conversation) in total). */
    int held = held_prefix(k, pid, dk, tokens, n), fresh = n - held;
    if (fresh < k->min_tokens || (reason == KV_DISK_COLD && fresh * 4 < n)) return 0;
    KvDiskCkpt *c = (KvDiskCkpt *)calloc(1, sizeof(*c));
    if (!c) return -1;
    c->n_tokens = n;
    c->reason = reason;
    c->kv_key = dk;
    c->tokens = (int *)malloc((size_t)n * sizeof(int));
    c->kv = (float *)malloc((size_t)n * kv_disk_bytes_per_pos(&k->model));
    if (text && text_len && text_tokens > 0 && text_tokens <= n) {
        c->text = (char *)malloc(text_len);
        if (c->text) memcpy(c->text, text, text_len);
        c->text_len = text_len;
        c->text_tokens = text_tokens;
    }
    if (!c->tokens || !c->kv || (c->text_len && !c->text)) { ckpt_free(c); return -1; }
    memcpy(c->tokens, tokens, (size_t)n * sizeof(int));
    kv_disk_gather(&k->model, s, 0, n, c->kv);
    return kvstore_put(k, c);
}

int kvstore_text(KvStore *k, KvKey key, const char *text, size_t len, int **tokens,
                 size_t *text_len) {
    *tokens = NULL;
    *text_len = 0;
    xtc_pid_t pid;
    uint64_t dk;
    if (!text || kvstore_key(key, &dk) != 0 || !server(k, &pid)) return 0;
    KvTextReq r = { 'T', dk, text, len };
    void *rep = NULL;
    size_t sz = 0;
    int n = 0;
    if (xtc_svr_call(pid, &r, sizeof(r), &rep, &sz, -1) == XTC_OK && rep && sz == sizeof(KvTextRep)) {
        KvTextRep t;
        memcpy(&t, rep, sizeof(t));
        n = t.n;
        *tokens = t.tokens;
        *text_len = t.text_len;
        if (n > 0) atomic_fetch_add(&k->text_hits, 1);
    }
    xtc_free(rep);
    return n;
}

int kvstore_load(KvStore *k, KvKey key, RunState *s, const int *tokens, int n, int have, int max) {
    xtc_pid_t pid;
    uint64_t dk;
    if (!s || !s->key_cache || !tokens || n <= have + 1 || kvstore_key(key, &dk) != 0 ||
        !server(k, &pid))
        return have;
    KvLoadReq r = { 'L', dk, tokens, n, have, max };
    void *rep = NULL;
    size_t sz = 0;
    int m = have;
    if (xtc_svr_call(pid, &r, sizeof(r), &rep, &sz, -1) == XTC_OK && rep && sz == sizeof(KvLoadRep)) {
        KvLoadRep l;
        memcpy(&l, rep, sizeof(l));
        if (l.kv && l.m > have) {
            /* Positions below have already hold these tokens' KV (and may
             * be blocks other sequences share): only the rest is copied. */
            const size_t per = kv_disk_bytes_per_pos(&k->model) / sizeof(float);
            kv_disk_scatter(&k->model, s, have, l.m, l.kv + (size_t)have * per);
            m = l.m;
            atomic_fetch_add(&k->loads, 1);
            atomic_fetch_add(&k->load_tokens, m);
        }
        free(l.kv);
    }
    xtc_free(rep);
    return m;
}

void kvstore_fini(KvStore *k) {
    if (!k) return;
    kv_disk_close(k->disk);
    k->disk = NULL;
}
