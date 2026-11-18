/*
 * api/config_writer.c — see api/config_writer.h.
 */
#include "api/config_writer.h"
#include "api/config_endpoint.h"

#include <xtc.h>
#include <xtc_blocking.h>
#include <xtc_inject.h>
#include <xtc_proc.h>

#include <stdlib.h>
#include <string.h>

/* SAVE request: 'S' then the JSON body (NUL-terminated). Reply: int status,
 * then the JSON reply (NUL-terminated). */

typedef struct { const ApiContext *ctx; const char *body; int status; char *json; } SaveJob;

static int run_save(void *arg) {
    SaveJob *j = (SaveJob *)arg;
    XTC_INJECTION_POINT("davros.config.save");   /* tests: a slow save */
    j->json = api_config_save(j->ctx, j->body, &j->status);   /* file read, temp write, rename */
    return 0;
}

static int on_init(void *state) {
    ConfigWriter *w = (ConfigWriter *)state;
    if (w->child.cls) (void)xtc_proc_set_class(w->child.cls);
    return XTC_OK;
}

static void free_save_job(void *arg) {
    SaveJob *j = (SaveJob *)arg;
    free(j->json);
    free(j);
}

/* One save at a time: the server parks in xtc_blocking_run, so the next
 * SAVE waits in the mailbox until this one has renamed its file. A kill
 * during the save is held until the call returns and then unwinds the
 * server from there; the job (and the reply the pool thread built) is on
 * the heap and freed by a scope, since a finalizer runs after this frame
 * is gone. */
static int on_call(void *state, const void *req, size_t sz, xtc_svr_call_t *call) {
    ConfigWriter *w = (ConfigWriter *)state;
    const char *r = (const char *)req;
    if (sz < 2 || r[0] != 'S' || r[sz - 1] != '\0') { (void)xtc_svr_reply(call, NULL, 0); return XTC_SVR_CONTINUE; }
    SaveJob *j = (SaveJob *)calloc(1, sizeof(*j));
    if (!j) { (void)xtc_svr_reply(call, NULL, 0); return XTC_SVR_CONTINUE; }
    j->ctx = (const ApiContext *)w->ctx;
    j->body = r + 1;
    j->status = 500;
    xtc_scope_t *sc = xtc_scope_enter();
    if (sc && xtc_scope_defer(sc, free_save_job, j) != XTC_OK) { xtc_scope_leave(sc); sc = NULL; }
    int res = 0;
    int rc = xtc_blocking_run(run_save, j, &res);
    char *json = j->json;
    int status = j->status;
    j->json = NULL;   /* ours from here */
    if (sc) xtc_scope_leave(sc);   /* frees j */
    else free_save_job(j);
    if (rc != XTC_OK || !json) {
        free(json);
        (void)xtc_svr_reply(call, NULL, 0);   /* the pool refused it, or OOM: the route answers 503 */
        return XTC_SVR_CONTINUE;
    }
    w->saves++;
    size_t n = strlen(json) + 1;
    char *rep = (char *)malloc(sizeof(int) + n);
    if (rep) {
        memcpy(rep, &status, sizeof(int));
        memcpy(rep + sizeof(int), json, n);
        (void)xtc_svr_reply(call, rep, sizeof(int) + n);
    } else {
        (void)xtc_svr_reply(call, NULL, 0);
    }
    free(rep);
    free(json);
    return XTC_SVR_CONTINUE;
}

static const xtc_svr_callbacks_t g_cb = {
    .size = sizeof(xtc_svr_callbacks_t),
    .init = on_init,
    .handle_call = on_call,
};

void config_writer_init(ConfigWriter *w, const void *ctx) {
    memset(w, 0, sizeof(*w));
    w->ctx = ctx;
    w->child.name = "config";
    w->child.state = w;
}

void config_writer_prepare(ConfigWriter *w, xtc_loop_t *loop, xtc_exec_class_t cls) {
    w->child.loop = loop;
    w->child.cls = cls;
    w->child.cb = &g_cb;
}

char *config_writer_save(ConfigWriter *w, const char *body, int64_t timeout_ns, int *status) {
    xtc_pid_t pid = svr_child_pid(&w->child, timeout_ns);
    if (xtc_pid_is_none(pid) || !body) return NULL;
    size_t n = strlen(body);
    char *req = (char *)malloc(n + 2);
    if (!req) return NULL;
    req[0] = 'S';
    memcpy(req + 1, body, n + 1);
    void *rep = NULL;
    size_t sz = 0;
    int rc = xtc_svr_call(pid, req, n + 2, &rep, &sz, timeout_ns);
    free(req);
    char *json = NULL;
    if (rc == XTC_OK && rep && sz > sizeof(int) && ((char *)rep)[sz - 1] == '\0') {
        memcpy(status, rep, sizeof(int));
        json = strdup((char *)rep + sizeof(int));
    }
    xtc_free(rep);
    return json;
}

void config_writer_fini(ConfigWriter *w) {
    svr_child_fini(&w->child);
}
