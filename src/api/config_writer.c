/*
 * api/config_writer.c — see api/config_writer.h.
 */
#include "api/config_writer.h"
#include "api/config_endpoint.h"

#include <xtc.h>
#include <xtc_inject.h>
#include <xtc_proc.h>

#include <stdlib.h>
#include <string.h>

/* SAVE request: 'S' then the JSON body (NUL-terminated). Reply: int status,
 * then the JSON reply (NUL-terminated). */

/* One save at a time, on this proc: the file I/O goes through xtc_aio
 * (api_config_save), so the proc parks on each read and write while the
 * loop runs other procs, and the next SAVE waits in the mailbox until this
 * one has renamed its file. Kills are masked for the whole call: a kill
 * during a save is held until the reply is sent and then unwinds the
 * server, so a save is never cut off between its temp-file write and the
 * rename, and nothing it allocated outlives the frame. */
static int on_call(void *state, const void *req, size_t sz, xtc_svr_call_t *call) {
    ConfigWriter *w = (ConfigWriter *)state;
    const char *r = (const char *)req;
    if (sz < 2 || r[0] != 'S' || r[sz - 1] != '\0') { (void)xtc_svr_reply(call, NULL, 0); return XTC_SVR_CONTINUE; }
    (void)xtc_mask_enter();
    XTC_INJECTION_POINT("davros.config.save");   /* tests: a slow save */
    int status = 500;
    char *json = api_config_save((const ApiContext *)w->ctx, r + 1, &status);
    size_t n = json ? strlen(json) + 1 : 0;
    char *rep = json ? (char *)malloc(sizeof(int) + n) : NULL;
    if (rep) {
        w->saves++;
        memcpy(rep, &status, sizeof(int));
        memcpy(rep + sizeof(int), json, n);
        (void)xtc_svr_reply(call, rep, sizeof(int) + n);
    } else {
        (void)xtc_svr_reply(call, NULL, 0);   /* OOM: the route answers 503 */
    }
    free(rep);
    free(json);
    (void)xtc_mask_leave();   /* a kill held during the save unwinds here */
    return XTC_SVR_CONTINUE;
}

static const xtc_svr_callbacks_t g_cb = {
    .size = sizeof(xtc_svr_callbacks_t),
    .handle_call = on_call,
};

void config_writer_init(ConfigWriter *w, const void *ctx) {
    memset(w, 0, sizeof(*w));
    w->ctx = ctx;
    w->child.size = sizeof(w->child);
    w->child.cb = &g_cb;
    w->child.state = w;
}

void config_writer_prepare(ConfigWriter *w, xtc_reg_t *reg) {
    w->reg = reg;
}

char *config_writer_save(ConfigWriter *w, const char *body, int64_t timeout_ns, int *status) {
    xtc_pid_t pid = XTC_PID_NONE;   /* a restarting server: wait for the next one */
    if (!body || !w->reg || xtc_reg_whereis_wait(w->reg, "config", XTC_PID_NONE, timeout_ns, &pid) != XTC_OK)
        return NULL;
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
