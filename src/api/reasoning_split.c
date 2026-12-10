/*
 * api/reasoning_split.c — see api/reasoning_split.h.
 *
 * Modes: RS_START (nothing but whitespace yet: the reply may still open
 * with the block's tag), RS_REASON_LEAD and RS_CONTENT_LEAD (inside a side,
 * dropping the whitespace after its tag), RS_REASON, RS_CONTENT.
 */
#include "api/reasoning_split.h"
#include <stdlib.h>
#include <string.h>

enum { RS_START = 0, RS_REASON_LEAD, RS_REASON, RS_CONTENT_LEAD, RS_CONTENT };


static int is_ws(char c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t'; }

/* Appends n bytes to a growable buffer; sets rs->oom on failure. */
static void buf_add(ReasonSplit *rs, char **b, size_t *len, size_t *cap, const char *s, size_t n) {
    if (rs->oom || n == 0) return;
    if (*len + n + 1 > *cap) {
        size_t c = *cap ? *cap * 2 : 256;
        while (c < *len + n + 1) c *= 2;
        char *nb = (char *)realloc(*b, c);
        if (!nb) { rs->oom = 1; return; }
        *b = nb;
        *cap = c;
    }
    memcpy(*b + *len, s, n);
    *len += n;
    (*b)[*len] = '\0';
}

/* Drops the first n held bytes. */
static void hold_drop(ReasonSplit *rs, size_t n) {
    memmove(rs->hold, rs->hold + n, rs->hlen - n);
    rs->hlen -= n;
}

static size_t lead_ws(const char *s, size_t n) {
    size_t i = 0;
    while (i < n && is_ws(s[i])) i++;
    return i;
}

/* How much of the held reasoning can go out now: everything but a tail
 * that may be the start of </think>, and the whitespace before it (it
 * goes out once more reasoning follows; before the tag it is dropped). */
static size_t reason_ready(const ReasonSplit *rs) {
    size_t k = rs->hlen;
    const size_t cl = strlen(rs->close);
    for (size_t m = cl - 1; m > 0; m--)
        if (m <= rs->hlen && memcmp(rs->hold + rs->hlen - m, rs->close, m) == 0) {
            k = rs->hlen - m;
            break;
        }
    while (k > 0 && is_ws(rs->hold[k - 1])) k--;
    return k;
}

/* One pass over the held text in the current mode. Returns 1 when the mode
 * changed (run again), 0 when the rest waits for more text. */
static int step(ReasonSplit *rs) {
    const size_t ol = strlen(rs->open), cl = strlen(rs->close);
    switch (rs->mode) {
    case RS_START: {
        size_t w = lead_ws(rs->hold, rs->hlen), rest = rs->hlen - w;
        if (rest == 0) return 0;
        if (rest < ol && memcmp(rs->hold + w, rs->open, rest) == 0) return 0;
        if (rest >= ol && memcmp(rs->hold + w, rs->open, ol) == 0) {
            hold_drop(rs, w + ol);
            rs->mode = RS_REASON_LEAD;
        } else {
            rs->mode = RS_CONTENT;
        }
        return 1;
    }
    case RS_REASON_LEAD:
    case RS_CONTENT_LEAD: {
        hold_drop(rs, lead_ws(rs->hold, rs->hlen));
        if (rs->hlen == 0) return 0;
        rs->mode = rs->mode == RS_REASON_LEAD ? RS_REASON : RS_CONTENT;
        return 1;
    }
    case RS_REASON: {
        char *end = NULL;
        for (size_t i = 0; i + cl <= rs->hlen && !end; i++)
            if (memcmp(rs->hold + i, rs->close, cl) == 0) end = rs->hold + i;
        if (end) {
            size_t k = (size_t)(end - rs->hold);
            size_t t = k;
            while (t > 0 && is_ws(rs->hold[t - 1])) t--;
            buf_add(rs, &rs->reason, &rs->rlen, &rs->rcap, rs->hold, t);
            hold_drop(rs, k + cl);
            rs->mode = RS_CONTENT_LEAD;
            return 1;
        }
        size_t k = reason_ready(rs);
        buf_add(rs, &rs->reason, &rs->rlen, &rs->rcap, rs->hold, k);
        hold_drop(rs, k);
        return 0;
    }
    default:
        buf_add(rs, &rs->content, &rs->clen, &rs->ccap, rs->hold, rs->hlen);
        rs->hlen = 0;
        return 0;
    }
}

int reasoning_format_parse(const char *s) {
    if (!s) return -1;
    if (strcmp(s, "none") == 0) return REASONING_FORMAT_NONE;
    if (strcmp(s, "deepseek") == 0) return REASONING_FORMAT_DEEPSEEK;
    return -1;
}

const char *reasoning_format_name(int f) {
    return f == REASONING_FORMAT_NONE ? "none" : "deepseek";
}

void reason_split_init_tags(ReasonSplit *rs, int open, const char *open_tag,
                            const char *close_tag) {
    memset(rs, 0, sizeof(*rs));
    rs->mode = open ? RS_REASON_LEAD : RS_START;
    rs->open = open_tag;
    rs->close = close_tag;
}

void reason_split_init(ReasonSplit *rs, int open) {
    reason_split_init_tags(rs, open, "<think>", "</think>");
}

int reason_split_template_tags(const char *tmpl, const char **open_tag, const char **close_tag) {
    if (tmpl && strstr(tmpl, "<|START_THINKING|>")) {
        *open_tag = "<|START_THINKING|>";
        *close_tag = "<|END_THINKING|>";
        return 1;
    }
    if (!tmpl || !strstr(tmpl, "<|channel>thought")) return 0;
    *open_tag = "<|channel>thought";
    *close_tag = "<channel|>";
    return 1;
}

void reason_split_feed(ReasonSplit *rs, const char *text, size_t n) {
    buf_add(rs, &rs->hold, &rs->hlen, &rs->hcap, text, n);
    while (!rs->oom && step(rs)) {}
}

void reason_split_finish(ReasonSplit *rs) {
    if (rs->mode == RS_REASON || rs->mode == RS_REASON_LEAD) {
        size_t t = rs->hlen;
        while (t > 0 && is_ws(rs->hold[t - 1])) t--;
        buf_add(rs, &rs->reason, &rs->rlen, &rs->rcap, rs->hold, t);
    } else if (rs->mode != RS_CONTENT_LEAD) {
        buf_add(rs, &rs->content, &rs->clen, &rs->ccap, rs->hold, rs->hlen);
    }
    rs->hlen = 0;
    rs->mode = RS_CONTENT;
}

static char *take(char **b, size_t *len, size_t *cap) {
    if (*len == 0) return NULL;
    char *r = *b;
    *b = NULL;
    *len = *cap = 0;
    return r;
}

char *reason_split_take_reasoning(ReasonSplit *rs) { return take(&rs->reason, &rs->rlen, &rs->rcap); }
char *reason_split_take_content(ReasonSplit *rs) { return take(&rs->content, &rs->clen, &rs->ccap); }

void reason_split_free(ReasonSplit *rs) {
    free(rs->hold);
    free(rs->reason);
    free(rs->content);
    memset(rs, 0, sizeof(*rs));
}
