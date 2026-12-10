/*
 * api/http_request.c — see api/http_request.h.
 */

/* _GNU_SOURCE for strcasestr / strncasecmp on Linux. */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "api/http_request.h"

#include <string.h>
#include "core/compat.h"

/* Copies a header value starting at *p up to (not including) \r or \n into
 * dst (NUL-terminated, truncated to dst_cap - 1). */
static void copy_header_value(const char *p, char *dst, size_t dst_cap) {
    size_t i = 0;
    while (*p == ' ') p++;
    while (*p && *p != '\r' && *p != '\n' && i < dst_cap - 1) dst[i++] = *p++;
    dst[i] = '\0';
}

/* A Content-Length value (RFC 9110 8.6): one decimal number, no sign and
 * no list, with optional blanks around it. Returns the length, -1 when it
 * is not such a number, or -2 when it is above HTTP_MAX_BODY_BYTES. */
static long long parse_content_length(const char *v) {
    while (*v == ' ' || *v == '\t') v++;
    if (*v < '0' || *v > '9') return -1;
    long long n = 0;
    for (; *v >= '0' && *v <= '9'; v++)
        if (n <= HTTP_MAX_BODY_BYTES) n = n * 10 + (*v - '0');   /* stops growing past the cap */
    while (*v == ' ' || *v == '\t') v++;
    if (*v != '\r' && *v != '\n') return -1;
    return n > HTTP_MAX_BODY_BYTES ? -2 : n;
}

long http_head_length(const char *buf, size_t total, size_t *scan) {
    size_t i = *scan;
    for (; i < total; i++) {
        if (buf[i] == '\0' || (buf[i] == '\r' && i + 1 < total && buf[i + 1] != '\n')) return -1;
        if (buf[i] != '\n') continue;
        if (i + 1 < total && buf[i + 1] == '\n') return (long)(i + 2);
        if (i + 2 < total && buf[i + 1] == '\r' && buf[i + 2] == '\n') return (long)(i + 3);
    }
    *scan = i > 2 ? i - 2 : 0;   /* a line end split across reads is looked at again */
    return 0;
}

int http_parse(const char *buf, HttpRequest *req) {
    memset(req, 0, sizeof(*req));
    req->content_length = -1;

    /* Method */
    const char *p = buf;
    size_t i = 0;
    while (*p && *p != ' ' && *p != '\r' && *p != '\n' && i < sizeof(req->method) - 1)
        req->method[i++] = *p++;
    req->method[i] = '\0';
    if (*p != ' ') return 400;
    p++;

    /* Path */
    i = 0;
    while (*p && *p != ' ' && *p != '\r' && *p != '\n' && i < sizeof(req->path) - 1)
        req->path[i++] = *p++;
    req->path[i] = '\0';
    if (*p != ' ') return 400;
    req->http11 = strncmp(p + 1, "HTTP/1.", 7) == 0 && p[8] >= '1' && p[8] <= '9';

    /* Skip to end of request line */
    while (*p && *p != '\n') p++;
    if (*p) p++;

    /* Parse headers until blank line */
    while (*p) {
        if (*p == '\r' && *(p+1) == '\n') break;
        if (*p == '\n') break;
        /* name ":" value, the name a run of non-blank characters. */
        size_t name = strcspn(p, ": \t\r\n");
        if (name == 0 || p[name] != ':') return 400;

        if (strncasecmp(p, "content-length:", 15) == 0) {
            long long n = parse_content_length(p + 15);
            if (n == -2) return 413;
            if (n < 0 || (req->content_length >= 0 && n != req->content_length)) return 400;
            req->content_length = n;
        } else if (strncasecmp(p, "origin:", 7) == 0) {
            copy_header_value(p + 7, req->origin, sizeof(req->origin));
            req->has_origin = 1;
        } else if (strncasecmp(p, "authorization:", 14) == 0) {
            copy_header_value(p + 14, req->authorization, sizeof(req->authorization));
            req->has_authorization = 1;
        } else if (strncasecmp(p, "content-type:", 13) == 0) {
            copy_header_value(p + 13, req->content_type, sizeof(req->content_type));
        } else if (strncasecmp(p, "host:", 5) == 0) {
            copy_header_value(p + 5, req->host, sizeof(req->host));
        } else if (strncasecmp(p, "connection:", 11) == 0) {
            char v[64];
            copy_header_value(p + 11, v, sizeof(v));
            req->conn_close |= strcasestr(v, "close") != NULL;
            req->conn_keep |= strcasestr(v, "keep-alive") != NULL;
        } else if (strncasecmp(p, "x-session-id:", 13) == 0) {
            copy_header_value(p + 13, req->session_id, sizeof(req->session_id));
        } else if (strncasecmp(p, "last-event-id:", 14) == 0) {
            copy_header_value(p + 14, req->last_event_id, sizeof(req->last_event_id));
        } else if (strncasecmp(p, "transfer-encoding:", 18) == 0) {
            return 501;
        } else if (strncasecmp(p, "traceparent:", 12) == 0) {
            copy_header_value(p + 12, req->traceparent, sizeof(req->traceparent));
        }
        /* Skip to next line */
        while (*p && *p != '\n') p++;
        if (*p) p++;
    }
    return 0;
}
