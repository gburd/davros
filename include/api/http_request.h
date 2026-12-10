#ifndef DAVROS_API_HTTP_REQUEST_H
#define DAVROS_API_HTTP_REQUEST_H

/*
 * api/http_request — the HTTP/1.x request head parser of the API server
 * (http_server.c's read_request), apart from the socket code so the fuzz
 * harness (tests/fuzz/fuzz_http.c) drives the same parser the server runs.
 */

#include "api/api_server.h"

#include <stddef.h>

/* 8 MiB max request body (413 above it): raised from 512 KiB (Phase 21) to
 * fit base64 image uploads (Phase 22.2). */
#define HTTP_MAX_BODY_BYTES API_MAX_BODY_BYTES

typedef struct {
    char method[16];
    char path[256];
    char *body;          /* pointer into recv_buf or separately allocated */
    size_t body_len;
    long long content_length; /* from Content-Length header, -1 if not present */
    char origin[256];
    char authorization[512];
    char content_type[128];
    char host[256];
    char traceparent[64];   /* W3C trace context (--otlp-endpoint) */
    int  has_origin;
    int  has_authorization;
    int  http11;         /* the request line says HTTP/1.1 (or later) */
    int  conn_close;     /* Connection: close */
    int  conn_keep;      /* Connection: keep-alive (an HTTP/1.0 client's opt-in) */
    char session_id[128];   /* X-Session-ID (vLLM's header for session_id) */
    char last_event_id[24]; /* Last-Event-ID: an SSE client resuming /v1/kv_events */
} HttpRequest;

/* Where the head (request line and headers) of buf[0..total) ends: one
 * past the empty line after the last header. A line ends in \n, with or
 * without a \r before it, here and in http_parse() alike. Returns the head's
 * length, 0 while it is not all in, or -1 when it holds a NUL byte or a \r
 * that does not end a line (RFC 9112 2.2). *scan is where the next call on
 * the same buffer starts (0 the first time), so a head that arrives in many
 * reads is looked at once. */
long http_head_length(const char *buf, size_t total, size_t *scan);

/*
 * Parses the head of a request (http_head_length() bytes of a NUL-terminated
 * buffer), the one parse that both frames the request and feeds its
 * handler. Returns 0, or the status to refuse it with: 400 for a malformed
 * request line or header line (no colon, blanks in or before the name, an
 * obs-fold continuation), a Content-Length that is not a number or two
 * that differ (RFC 9112 6.3); 413 for a Content-Length above
 * HTTP_MAX_BODY_BYTES; 501 for any Transfer-Encoding, since request bodies
 * other than Content-Length ones are not read. The body itself is not
 * looked at (req->body is set by the caller).
 */
int http_parse(const char *buf, HttpRequest *req);

#endif /* DAVROS_API_HTTP_REQUEST_H */
