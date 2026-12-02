/*
 * cli/batch_cmd.c — see cli/batch_cmd.h.
 */
#include "cli/batch_cmd.h"
#include "api/conn_io.h"
#include "api/json_value.h"
#include "api/json_write.h"
#include "core/os_random.h"
#include "core/text_file.h"
#include "distributed/tensor_rpc.h"
#include "runtime/xtc_rt.h"
#include "transformer/encoder.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#if defined(_WIN32)
#define SOCKFD SOCKET
#else
#define SOCKFD int
#endif

#define BATCH_MAX_FILE   (1024u * 1024u * 1024u)  /* OpenAI's batch input limit is 200 MB */
#define BATCH_MAX_REPLY  (256u * 1024u * 1024u)
#define BATCH_MAX_PARALLEL 64

int batch_cmd_take_args(int *argc, char **argv, const char **in_path, const char **out_path) {
    if (*argc < 2 || strcmp(argv[1], "batch") != 0) return 0;
    if (*argc < 4 || argv[2][0] == '-' || argv[3][0] == '-') {
        fprintf(stderr, "Usage: %s batch <in.jsonl> <out.jsonl> --model <file> [options]\n", argv[0]);
        return -1;
    }
    *in_path = argv[2];
    *out_path = argv[3];
    for (int i = 4; i <= *argc; i++) argv[i - 3] = argv[i];   /* argv[argc] is NULL */
    *argc -= 3;
    return 1;
}

/* One input line and, once sent, its answer. */
typedef struct {
    const char *line;           /* into the input buffer, NUL-terminated */
    char       *custom_id;      /* JSON text of custom_id (as sent), heap */
    char       *url;
    char       *body;           /* compact JSON, heap */
    const char *error;          /* why the line was not sent; NULL = sent */
    int         status;         /* the HTTP status, 0 = no answer */
    char       *reply_body;     /* heap */
    char        request_id[64]; /* the reply's "id", if it has one */
} BatchLine;

typedef struct {
    BatchLine      *lines;
    int             n;
    int             next;       /* the next line to send, under mu */
    int             port;
    const char     *key;        /* the run's API key, which only these senders know */
    pthread_mutex_t mu;
} BatchRun;

/* Fills custom_id, url and body from the line, or sets error. */
static void parse_line(BatchLine *b) {
    char err[128];
    JsonValue *v = json_value_parse(b->line, strlen(b->line), NULL, err, sizeof(err));
    if (!v || v->type != JV_OBJ) { b->error = "the line is not a JSON object"; json_value_free(v); return; }
    const JsonValue *id = json_value_get(v, "custom_id"), *m = json_value_get(v, "method");
    const JsonValue *u = json_value_get(v, "url"), *body = json_value_get(v, "body");
    if (id) b->custom_id = json_value_dump(id);
    if (!m || !json_value_is_str(m, "POST")) b->error = "method must be \"POST\"";
    else if (!u || u->type != JV_STR || !api_batch_route(u->s))
        b->error = "url must be /v1/chat/completions, /v1/completions, /v1/embeddings, "
                   "/v1/responses, /v1/messages, /v1/rerank, /v1/systemone or /v1/systemone/batch";
    else if (!body || body->type != JV_OBJ) b->error = "body must be an object";
    else {
        b->url = strdup(u->s);
        b->body = json_value_dump(body);
        if (!b->url || !b->body) b->error = "out of memory";
        /* The server would answer 413 and close; the write of the rest
         * then fails before the reply is read. */
        else if (strlen(b->body) > API_MAX_BODY_BYTES)
            b->error = "the body is larger than 8 MiB, the server's limit";
    }
    json_value_free(v);
}

/* POSTs the line to the server and reads the whole reply (the server
 * closes the connection after it). Returns 0 with status and reply_body
 * set, or -1. */
static int post_line(BatchLine *b, int port, const char *key) {
    int fd = -1;
    if (rpc_connect("127.0.0.1", port, &fd) != TN_OK) return -1;
    size_t blen = strlen(b->body);
    char hdr[384];
    int hl = snprintf(hdr, sizeof(hdr),
                      "POST %s HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                      "Authorization: Bearer %s\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
                      b->url, key, blen);
    int ok = conn_write_all(fd, hdr, (size_t)hl, 0) == 0 && conn_write_all(fd, b->body, blen, 0) == 0;
    size_t cap = 64 * 1024, len = 0;
    char *buf = ok ? (char *)malloc(cap) : NULL;
    while (buf) {
        if (len + 1 >= cap) {
            char *nb = cap < BATCH_MAX_REPLY ? (char *)realloc(buf, cap * 2) : NULL;
            if (!nb) { free(buf); buf = NULL; break; }
            buf = nb;
            cap *= 2;
        }
        long n = conn_read_some(fd, buf + len, cap - 1 - len, 0);
        if (n < 0) { free(buf); buf = NULL; break; }
        if (n == 0) break;
        len += (size_t)n;
    }
    rpc_close(fd);
    if (!buf) return -1;
    buf[len] = '\0';
    const char *sp = strchr(buf, ' '), *body = strstr(buf, "\r\n\r\n");
    if (strncmp(buf, "HTTP/1.", 7) != 0 || !sp || !body) { free(buf); return -1; }
    b->status = atoi(sp + 1);
    body += 4;
    memmove(buf, body, strlen(body) + 1);
    b->reply_body = buf;
    JsonValue *v = json_value_parse(buf, strlen(buf), NULL, NULL, 0);
    const JsonValue *rid = json_value_get(v, "id");
    if (rid && rid->type == JV_STR) snprintf(b->request_id, sizeof(b->request_id), "%s", rid->s);
    json_value_free(v);
    return 0;
}

/* A sender: takes the next unsent line until none is left. */
static void *sender_main(void *arg) {
    BatchRun *r = (BatchRun *)arg;
    for (;;) {
        pthread_mutex_lock(&r->mu);
        int i = r->next < r->n ? r->next++ : -1;
        pthread_mutex_unlock(&r->mu);
        if (i < 0) return NULL;
        BatchLine *b = &r->lines[i];
        if (!b->error && post_line(b, r->port, r->key) != 0) b->error = "the server did not answer";
    }
}

/* The output line of b (n-th, from 1), as OpenAI's batch output writes it. */
static char *output_line(const BatchLine *b, int n) {
    JsonBuf jb;
    jb_init(&jb);
    char id[48];
    snprintf(id, sizeof(id), "batch_req_%d", n);
    jb_raw(&jb, "{\"id\":"); jb_str(&jb, id);
    jb_raw(&jb, ",\"custom_id\":"); jb_raw(&jb, b->custom_id ? b->custom_id : "null");
    if (b->error) {
        jb_raw(&jb, ",\"response\":null,\"error\":{\"code\":\"invalid_request\",\"message\":");
        jb_str(&jb, b->error);
        jb_raw(&jb, "}}");
        return jb_finish(&jb);
    }
    jb_raw(&jb, ",\"response\":{\"status_code\":"); jb_int(&jb, b->status);
    jb_raw(&jb, ",\"request_id\":"); jb_str(&jb, b->request_id);
    jb_raw(&jb, ",\"body\":");
    /* A body that is not JSON (it should always be) goes in as a string. */
    JsonValue *v = json_value_parse(b->reply_body, strlen(b->reply_body), NULL, NULL, 0);
    if (v) jb_raw(&jb, b->reply_body);
    else jb_str(&jb, b->reply_body);
    json_value_free(v);
    jb_raw(&jb, "},\"error\":null}");
    return jb_finish(&jb);
}

/* Splits buf into lines (in place), skipping blank ones. Returns the count
 * and *out (heap), or -1 out of memory. */
static int split_lines(char *buf, BatchLine **out) {
    int cap = 64, n = 0;
    BatchLine *v = (BatchLine *)calloc((size_t)cap, sizeof(*v));
    for (char *p = buf; v && *p;) {
        char *e = strchr(p, '\n');
        if (e) *e = '\0';
        if (e && e > p && e[-1] == '\r') e[-1] = '\0';
        if (p[strspn(p, " \t\r")]) {
            if (n == cap) {
                BatchLine *nv = (BatchLine *)realloc(v, (size_t)cap * 2 * sizeof(*v));
                if (!nv) { free(v); v = NULL; break; }
                memset(nv + cap, 0, (size_t)cap * sizeof(*v));
                v = nv;
                cap *= 2;
            }
            v[n++].line = p;
        }
        if (!e) break;
        p = e + 1;
    }
    *out = v;
    return v ? n : -1;
}

static int server_port(int fd) {
    struct sockaddr_in a;
    socklen_t al = sizeof(a);
    if (getsockname((SOCKFD)fd, (struct sockaddr *)&a, &al) != 0) return -1;
    return ntohs(a.sin_port);
}

static int write_output(const char *path, const BatchLine *lines, int n) {
    FILE *f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "Error: cannot write %s\n", path); return -1; }
    int ok = 1;
    for (int i = 0; i < n && ok; i++) {
        char *ol = output_line(&lines[i], i + 1);
        ok = ol && fprintf(f, "%s\n", ol) > 0;
        free(ol);
    }
    if (fclose(f) != 0) ok = 0;
    if (!ok) fprintf(stderr, "Error: writing %s failed\n", path);
    return ok ? 0 : -1;
}

/* Sends every line, `parallel` at a time, then waits for the senders. */
static void send_all(BatchRun *r, int parallel) {
    pthread_t th[BATCH_MAX_PARALLEL];
    int started = 0;
    for (int i = 0; i < parallel && i < BATCH_MAX_PARALLEL; i++)
        if (davros_rt_thread_create(&th[started], sender_main, r) == 0) started++;
    if (started == 0) (void)sender_main(r);   /* no thread: send them from here */
    for (int i = 0; i < started; i++) pthread_join(th[i], NULL);
}

int batch_cmd_run(ApiContext *ctx, const char *in_path, const char *out_path, int parallel) {
    size_t len = 0;
    char *buf = tn_read_text_file(in_path, BATCH_MAX_FILE, &len);
    if (!buf) { fprintf(stderr, "Error: cannot read %s (missing, empty or over 1 GiB)\n", in_path); return 1; }
    BatchRun r;
    memset(&r, 0, sizeof(r));
    r.n = split_lines(buf, &r.lines);
    if (r.n < 0) { free(buf); fprintf(stderr, "Error: out of memory\n"); return 1; }
    for (int i = 0; i < r.n; i++) parse_line(&r.lines[i]);
    /* The loopback port is open to every local user for the run: requests
     * need a random key only this process knows, and the server answers
     * only the batch routes (no config writes, no admin routes). */
    unsigned char rnd[32];
    char key[2 * sizeof(rnd) + 1];
    if (tn_os_random(rnd, sizeof(rnd)) != 0) {
        free(r.lines);
        free(buf);
        fprintf(stderr, "Error: no random source for the batch server's key\n");
        return 1;
    }
    for (size_t i = 0; i < sizeof(rnd); i++) snprintf(key + 2 * i, 3, "%02x", rnd[i]);
    free(ctx->server_config.auth.api_key);
    ctx->server_config.auth.api_key = strdup(key);
    ctx->server_config.allow_config_write = 0;
    ctx->server_config.batch_routes_only = 1;
    /* An encoder, and a causal reranker (whose /v1/rerank is its only
     * route), run each request as an exclusive job, one at a time: a second
     * line in flight would get 429 (no queue), or 503 after --queue-timeout
     * behind a long one (a queue), and gains nothing. So their lines go one
     * at a time. */
    int senders = parallel > 0 ? parallel : 1;
    const char *kind = !ctx->cfg ? NULL
                     : ctx->cfg->is_encoder ? "an encoder"
                     : ctx->cfg->pooling == ENC_POOL_RANK ? "a causal reranker" : NULL;
    if (kind && senders > 1) {
        fprintf(stderr, "[batch] %s answers one request at a time: sending the lines "
                        "one by one (--parallel %d ignored)\n", kind, senders);
        senders = 1;
    }
    r.key = key;
    int rc = 1;
    TernaryError e = ctx->server_config.auth.api_key ? api_server_start(0, ctx) : TN_ERR_OOM;
    if (e != TN_OK) {
        fprintf(stderr, "Error: the batch server did not start: %s\n", tn_error_str(e));
    } else {
        r.port = server_port(ctx->server_fd);
        pthread_mutex_init(&r.mu, NULL);
        if (r.port > 0) send_all(&r, senders);
        pthread_mutex_destroy(&r.mu);
        api_server_stop(ctx);
        int answered = 0, failed = 0;
        for (int i = 0; i < r.n; i++) {
            answered += r.lines[i].status != 0;
            failed += r.lines[i].status >= 400 || r.lines[i].error != NULL;
        }
        rc = r.port > 0 && write_output(out_path, r.lines, r.n) == 0 ? 0 : 1;
        fprintf(stderr, "[batch] %d line%s: %d answered (%d with an error)\n", r.n, r.n == 1 ? "" : "s",
                answered, failed);
    }
    for (int i = 0; i < r.n; i++) {
        free(r.lines[i].custom_id);
        free(r.lines[i].url);
        free(r.lines[i].body);
        free(r.lines[i].reply_body);
    }
    free(r.lines);
    free(buf);
    return rc;
}
