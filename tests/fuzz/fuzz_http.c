/*
 * tests/fuzz/fuzz_http.c — the API server's HTTP request head parser
 * (api/http_request.h), row 1-21.
 *
 * The input is the bytes a client sends on one connection. They are fed
 * the way read_request() in api/http_server.c reads them: into a growing
 * NUL-terminated buffer, http_head_length() looked at after every read,
 * http_parse() once the head is in, then the Content-Length body framed,
 * and the bytes past it kept as the next pipelined request. The read
 * sizes come from the input's first byte, so the fuzzer also splits a
 * request at every byte (a line end across two reads included). Each
 * request is then run through the helpers http_server.c hands the
 * parsed fields to before dispatch: the CORS headers, the API key check
 * and owner, and the traceparent parser.
 *
 * Checked on every request: a head length is within what was read, a
 * parsed head has NUL-terminated fields within their arrays, and a body
 * never runs past the buffer. The connection is then framed again with
 * reads as large as the buffer allows, and must give the same requests:
 * how the bytes were split across reads must not change what the server
 * sees. Chunked request bodies are refused by http_parse() with 501, so
 * there is no chunk parser to reach.
 */
#include "api/auth.h"
#include "api/cors.h"
#include "api/http_request.h"
#include "api/otlp.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define FUZZ_NAME "http"

/* As in http_server.c: the receive buffer starts at 8 KiB and doubles, a
 * head and body past HTTP_MAX_BODY_BYTES + 8 KiB is refused with 413. */
#define FUZZ_RECV_BUF 8192
#define FUZZ_MAX_REQUESTS 64
/* Bytes read past a request that are kept for the next one
 * (HTTP_PIPELINE_MAX); above it the server closes the connection, so
 * the requests framed depend on the read sizes past this many bytes. */
#define FUZZ_PIPELINE_MAX (64 * 1024)

static void check_field(const char *field, size_t cap) {
    if (memchr(field, '\0', cap) == NULL) abort();
}

/* Runs the parsed request through what handle_connection() calls on its
 * header fields before dispatch, under a fixed server configuration. */
static void dispatch_fields(const HttpRequest *req) {
    check_field(req->method, sizeof(req->method));
    check_field(req->path, sizeof(req->path));
    check_field(req->origin, sizeof(req->origin));
    check_field(req->authorization, sizeof(req->authorization));
    check_field(req->content_type, sizeof(req->content_type));
    check_field(req->host, sizeof(req->host));
    check_field(req->traceparent, sizeof(req->traceparent));
    check_field(req->session_id, sizeof(req->session_id));
    check_field(req->last_event_id, sizeof(req->last_event_id));

    static char star[] = "*", local[] = "http://localhost:8080";
    CorsConfig cors;
    memset(&cors, 0, sizeof(cors));
    cors.enabled = 1;
    cors.origins[0] = local;
    cors.origins[1] = star;
    cors.num_origins = 2;
    char extra[512];
    (void)cors_format_headers(&cors, req->has_origin ? req->origin : NULL, extra, sizeof(extra));

    static char key[] = "sk-fuzz";
    AuthConfig auth = { key };
    const char *authz = req->has_authorization ? req->authorization : NULL;
    (void)auth_check_request(&auth, authz);
    char owner[65];
    auth_request_owner(&auth, authz, owner);
    check_field(owner, sizeof(owner));

    uint8_t trace[16], parent[8];
    if (req->traceparent[0]) (void)otlp_traceparent_parse(req->traceparent, trace, parent);
}

/* The size of the k-th read, 1 to 97 bytes, from the read pattern: 0
 * sends one byte at a time, so every split of a request is reachable.
 * FUZZ_WHOLE reads as much as the buffer takes. */
#define FUZZ_WHOLE 256
static size_t next_read(unsigned pattern, size_t k) {
    if (pattern == FUZZ_WHOLE) return (size_t)-1;
    return 1 + ((size_t)pattern * (k + 1)) % 97u;
}

/* FNV-1a over n bytes into *h: what a framing produced, to compare. */
static void digest(uint64_t *h, const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) *h = (*h ^ b[i]) * 1099511628211ull;
}

static void digest_request(uint64_t *h, const HttpRequest *req) {
    digest(h, req->method, strlen(req->method) + 1);
    digest(h, req->path, strlen(req->path) + 1);
    digest(h, &req->content_length, sizeof(req->content_length));
    digest(h, req->body, req->body_len);
    digest(h, req->authorization, strlen(req->authorization) + 1);
    digest(h, req->origin, strlen(req->origin) + 1);
    int flags[5] = { req->has_origin, req->has_authorization, req->http11, req->conn_close,
                     req->conn_keep };
    digest(h, flags, sizeof(flags));
}

/* http_parse() must read the head only: the same head parsed on its own
 * (NUL right after it) gives the same request. Bytes past it are the body
 * or the next request, and depend on how much one read brought. */
static void head_alone(const char *buf, size_t head, const HttpRequest *with_rest) {
    char *copy = (char *)malloc(head + 1);
    if (!copy) return;
    memcpy(copy, buf, head);
    copy[head] = '\0';
    HttpRequest alone;
    if (http_parse(copy, &alone) != 0 || memcmp(&alone, with_rest, sizeof(alone)) != 0) abort();
    free(copy);
}

/* One request read as read_request() reads it, from in[*pos..n), after
 * the `extra` bytes a previous request read past its end. Returns 1 when
 * a request was framed (the connection may go on), 0 at the end of the
 * input or after a refusal. */
static int read_one(const uint8_t *in, size_t n, size_t *pos, unsigned pattern,
                    char **extra, size_t *extra_len, uint64_t *h) {
    size_t cap = FUZZ_RECV_BUF, total = *extra_len, end = 0, scan = 0, k = 0;
    while (cap < *extra_len + 1024) cap *= 2;
    char *buf = (char *)malloc(cap);
    if (!buf) return 0;
    if (*extra_len) memcpy(buf, *extra, *extra_len);
    buf[total] = '\0';
    free(*extra);
    *extra = NULL;
    *extra_len = 0;
    long head = 0;
    HttpRequest req;
    int ok = 0, status = 0;
    for (;;) {
        if (!head) {
            head = http_head_length(buf, total, &scan);
            if (head < 0) { status = 400; break; }
            if (head > 0) {
                if ((size_t)head > total) abort();
                if ((status = http_parse(buf, &req)) != 0) break;
                end = (size_t)head + (size_t)(req.content_length > 0 ? req.content_length : 0);
                head_alone(buf, (size_t)head, &req);
            }
        }
        if (head && total >= end) { ok = 1; break; }
        if (cap - total < 1024) {
            size_t new_cap = cap * 2;
            if (new_cap > HTTP_MAX_BODY_BYTES + 8192) break;
            char *nb = (char *)realloc(buf, new_cap);
            if (!nb) break;
            buf = nb;
            cap = new_cap;
        }
        if (*pos >= n) break;
        size_t want = next_read(pattern, k++), room = cap - total - 1, left = n - *pos;
        size_t got = want < room ? want : room;
        if (got > left) got = left;
        memcpy(buf + total, in + *pos, got);
        *pos += got;
        total += got;
        buf[total] = '\0';
    }
    if (ok) {
        if (end > total) abort();
        size_t rest = total - end;
        if (rest > FUZZ_PIPELINE_MAX) ok = 0;   /* the server closes after this reply */
        if (rest > 0 && ok && (*extra = (char *)malloc(rest)) != NULL) {
            memcpy(*extra, buf + end, rest);
            *extra_len = rest;
        }
        buf[end] = '\0';
        req.body = buf + head;
        req.body_len = end - (size_t)head;
        if (strlen(req.body) > req.body_len) abort();
        dispatch_fields(&req);
        digest_request(h, &req);
    }
    digest(h, &status, sizeof(status));
    free(buf);
    return ok;
}

/* Frames the whole connection with one read pattern; returns its digest. */
static uint64_t frame(const uint8_t *data, size_t size, unsigned pattern) {
    uint64_t h = 1469598103934665603ull;
    size_t pos = 0;
    char *extra = NULL;
    size_t extra_len = 0;
    for (int r = 0; r < FUZZ_MAX_REQUESTS; r++)
        if (!read_one(data, size, &pos, pattern, &extra, &extra_len, &h)) break;
    free(extra);
    return h;
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (size < 1) return 0;
    uint64_t split = frame(data + 1, size - 1, data[0]);
    /* Past FUZZ_PIPELINE_MAX bytes the read sizes legitimately decide
     * where the server stops. */
    if (size - 1 < FUZZ_PIPELINE_MAX && frame(data + 1, size - 1, FUZZ_WHOLE) != split) abort();
    return 0;
}

#include "fuzz_main.h"
