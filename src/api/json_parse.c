/*
 * Phase 21 — OpenAI-Compatible API Layer
 * src/api/json_parse.c
 *
 * Purpose-built, zero-dependency JSON parser that extracts only the fields
 * needed to handle POST /v1/chat/completions requests.  Designed for
 * correctness over generality — the parser handles valid JSON produced by
 * well-behaved HTTP clients and returns TN_ERR_JSON_PARSE for anything
 * structurally wrong.
 *
 * Parsed fields
 * ─────────────
 *   .model          string
 *   .messages[]     array of {role, content} objects
 *   .temperature    number  (default 1.0)
 *   .top_p          number  (default 1.0)
 *   .max_tokens     integer (default 512)
 *   .stream         boolean (default false)
 *   .top_k .min_p .repetition_penalty .presence_penalty .frequency_penalty
 *   .penalty_last_n .seed .stop .watermark .response_format
 *                   optional; presence recorded in .set_mask so the server's
 *                   own defaults apply to anything the client omits
 *   .logprobs .top_logprobs
 *                   recorded as sent; the server checks them per endpoint
 *   .logit_bias .stop_token_ids .min_tokens
 *                   token ids are checked against the vocabulary by the server
 *   .n              choices; checked against --max-n by the server
 *   .tools .functions .tool_choice .function_call .parallel_tool_calls
 *                   tools kept as JSON text; the server checks them
 *   .stream_options include_usage; any other key is recorded in
 *                   .unsupported (the server answers 400)
 */

#include "api/chat_request.h"
#include "api/json_fields.h"
#include "api/reasoning_split.h"
#include "core/error.h"
#include "core/sha256.h"
#include "transformer/steering.h"
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <ctype.h>
#include <limits.h>

/* ── Internal helpers ────────────────────────────────────────────────────── */

/* Skip whitespace; advance *p. */
static void skip_ws(const char **p) {
    while (**p && (unsigned char)**p <= ' ') (*p)++;
}

/* Expect and consume a literal character.  Returns 0 on mismatch. */
static int expect_char(const char **p, char c) {
    skip_ws(p);
    if (**p != c) return 0;
    (*p)++;
    return 1;
}

static int hex4(const char *s, unsigned *out) {
    unsigned v = 0;
    for (int k = 0; k < 4; k++) {
        char h = s[k];
        v <<= 4;
        if (h >= '0' && h <= '9') v |= (unsigned)(h - '0');
        else if (h >= 'a' && h <= 'f') v |= (unsigned)(h - 'a' + 10);
        else if (h >= 'A' && h <= 'F') v |= (unsigned)(h - 'A' + 10);
        else return 0;
    }
    *out = v;
    return 1;
}

static int utf8_encode(unsigned cp, char *o) {
    if (cp < 0x80)    { o[0] = (char)cp; return 1; }
    if (cp < 0x800)   { o[0] = (char)(0xC0 | (cp >> 6)); o[1] = (char)(0x80 | (cp & 0x3F)); return 2; }
    if (cp < 0x10000) { o[0] = (char)(0xE0 | (cp >> 12)); o[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
                        o[2] = (char)(0x80 | (cp & 0x3F)); return 3; }
    o[0] = (char)(0xF0 | (cp >> 18)); o[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
    o[2] = (char)(0x80 | ((cp >> 6) & 0x3F)); o[3] = (char)(0x80 | (cp & 0x3F));
    return 4;
}

/*
 * Parse a JSON string starting at *p (which must point to the opening '"').
 * Writes up to (dst_cap - 1) decoded bytes into dst and NUL-terminates.
 * Advances *p past the closing '"'.
 * Returns 0 on error.
 */
static int parse_string(const char **p, char *dst, size_t dst_cap) {
    skip_ws(p);
    if (**p != '"') return 0;
    (*p)++; /* skip opening quote */

    size_t i = 0;
    while (**p && **p != '"') {
        char c = **p;
        if (c == '\\') {
            (*p)++;
            /* 2026-10-18: a trailing backslash used to step past the NUL and
             * keep reading beyond the buffer. */
            if (**p == '\0') return 0;
            switch (**p) {
                case '"':  c = '"';  break;
                case '\\': c = '\\'; break;
                case '/':  c = '/';  break;
                case 'n':  c = '\n'; break;
                case 'r':  c = '\r'; break;
                case 't':  c = '\t'; break;
                case 'b':  c = '\b'; break;
                case 'f':  c = '\f'; break;
                case 'u': {
                    /* \uXXXX (+ optional low surrogate) -> UTF-8. The
                     * escape is >= 6 input bytes and UTF-8 output <= 4 per
                     * code point, so parse_string_heap's length bound holds.
                     * (2026-10-18: previously every \u escape became '?'.) */
                    unsigned cp = 0;
                    if (!hex4(*p + 1, &cp)) { c = '?'; break; }
                    (*p) += 4;
                    if (cp >= 0xD800 && cp <= 0xDBFF && (*p)[1] == '\\' && (*p)[2] == 'u') {
                        unsigned lo = 0;
                        if (hex4(*p + 3, &lo) && lo >= 0xDC00 && lo <= 0xDFFF) {
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                            (*p) += 6;
                        }
                    }
                    if (cp >= 0xD800 && cp <= 0xDFFF) cp = 0xFFFD; /* lone surrogate */
                    char u8[4];
                    int nb = utf8_encode(cp, u8);
                    for (int k = 0; k < nb - 1; k++)
                        if (i < dst_cap - 1) dst[i++] = u8[k];
                    c = u8[nb - 1];
                    break;
                }
                default:   c = **p; break;
            }
        }
        if (i < dst_cap - 1) dst[i++] = c;
        (*p)++;
    }
    if (**p != '"') return 0;
    (*p)++; /* skip closing quote */
    if (dst) dst[i] = '\0';
    return 1;
}

/*
 * Heap-allocate a copy of a JSON string (may be longer than fixed buffers).
 * Returns NULL on error.  Caller must free().
 */
static char *parse_string_heap(const char **p) {
    skip_ws(p);
    if (**p != '"') return NULL;

    /* First pass: measure length */
    const char *scan = *p + 1; /* skip opening quote */
    size_t len = 0;
    while (*scan && *scan != '"') {
        if (*scan == '\\') { scan++; if (!*scan) return NULL; }
        len++;
        scan++;
    }
    if (*scan != '"') return NULL;

    /* Second pass: fill buffer */
    char *buf = (char *)malloc(len + 1);
    if (!buf) return NULL;

    if (!parse_string(p, buf, len + 1)) {
        free(buf);
        return NULL;
    }
    return buf;
}

/* A cache_salt's 64-bit key: the first 8 bytes of its SHA-256, so a tenant
 * cannot pick a salt whose key equals another's without knowing that salt.
 * Never 0 (0 means no salt). */
static unsigned long long cache_salt_hash(const char *salt) {
    Sha256 h;
    unsigned char d[32];
    sha256_init(&h);
    sha256_update(&h, salt, strlen(salt));
    sha256_final(&h, d);
    unsigned long long k = 0;
    for (int i = 0; i < 8; i++) k = (k << 8) | d[i];
    return k ? k : 1;
}

/* Parse a JSON number and return its double value. Advances *p. */
/* An integer field read exactly (strtoll), not through double: a "seed"
 * above 2^53 used to come back rounded (2026-11-10). A fraction or exponent
 * falls back to the double value, truncated. */
static long long parse_integer(const char **p) {
    skip_ws(p);
    const char *start = *p;
    char *end = NULL;
    long long v = strtoll(start, &end, 10);
    if (end && end != start && *end != '.' && *end != 'e' && *end != 'E') { *p = end; return v; }
    *p = start;
    double d;
    {
        char buf[64];
        size_t i = 0;
        while (**p && (isdigit((unsigned char)**p) || **p == '.' || **p == '-'
                       || **p == '+' || **p == 'e' || **p == 'E')) {
            if (i < sizeof(buf) - 1) buf[i++] = **p;
            (*p)++;
        }
        buf[i] = '\0';
        d = atof(buf);
    }
    if (d >= 9.2e18) return LLONG_MAX;
    if (d <= -9.2e18) return LLONG_MIN;
    return (long long)d;
}

static double parse_number(const char **p) {
    skip_ws(p);
    char buf[64];
    size_t i = 0;
    while (**p && (isdigit((unsigned char)**p) || **p == '.' || **p == '-'
                   || **p == '+' || **p == 'e' || **p == 'E')) {
        if (i < sizeof(buf) - 1) buf[i++] = **p;
        (*p)++;
    }
    buf[i] = '\0';
    return atof(buf);
}

/* An int field from untrusted JSON, clamped to the int range: (int) of a
 * double outside it is undefined behaviour (UBSan float-cast-overflow on
 * "max_tokens": 1e30, found 2026-11-10). The callers range-check later. */
static int parse_int(const char **p) {
    long long v = parse_integer(p);
    if (v > INT_MAX) return INT_MAX;
    if (v < INT_MIN) return INT_MIN;
    return (int)v;
}


/* Parse a JSON boolean (true/false). Returns -1 on error, 0/1 on success. */
static int parse_bool(const char **p) {
    skip_ws(p);
    if (strncmp(*p, "true", 4) == 0)  { *p += 4; return 1; }
    if (strncmp(*p, "false", 5) == 0) { *p += 5; return 0; }
    return -1;
}

/* Skip an arbitrary JSON value (used to skip unknown keys). */
static void skip_value(const char **p) {
    skip_ws(p);
    char c = **p;
    if (c == '"') {
        char discard[4096];
        parse_string(p, discard, sizeof(discard));
    } else if (c == '{') {
        /* Skip object */
        int depth = 0;
        while (**p) {
            if (**p == '{') depth++;
            else if (**p == '}') { depth--; (*p)++; if (depth == 0) return; continue; }
            else if (**p == '"') { char d[4096]; parse_string(p, d, sizeof(d)); continue; }
            (*p)++;
        }
    } else if (c == '[') {
        int depth = 0;
        while (**p) {
            if (**p == '[') depth++;
            else if (**p == ']') { depth--; (*p)++; if (depth == 0) return; continue; }
            else if (**p == '"') { char d[4096]; parse_string(p, d, sizeof(d)); continue; }
            (*p)++;
        }
    } else {
        /* number, bool, null */
        while (**p && **p != ',' && **p != '}' && **p != ']') (*p)++;
    }
}

/*
 * Phase 22.2 — parses the OpenAI "content parts" array form, used for image
 * uploads:
 *   "content": [
 *     {"type": "text", "text": "..."},
 *     {"type": "image_url", "image_url": {"url": "data:image/...;base64,..."}}
 *   ]
 * Populates msg->content (the text parts joined with "\n", as vLLM does) and
 * msg->image_data_url (from the image_url part's nested "url" field). Assumes
 * *p already points past the "content": key, at the opening '['.
 * 2026-11-10: each text part replaced the one before, so only the last part
 * reached the model.
 */
static TernaryError parse_content_parts(const char **p, ChatMessage *msg) {
    if (!expect_char(p, '[')) return TN_ERR_JSON_PARSE;
    skip_ws(p);

    while (**p && **p != ']') {
        if (!expect_char(p, '{')) return TN_ERR_JSON_PARSE;

        while (**p && **p != '}') {
            skip_ws(p);
            if (**p == '}') break;

            char key[64];
            if (!parse_string(p, key, sizeof(key))) return TN_ERR_JSON_PARSE;
            if (!expect_char(p, ':'))               return TN_ERR_JSON_PARSE;
            skip_ws(p);

            if (strcmp(key, "text") == 0) {
                char *text = parse_string_heap(p);
                if (!text) return TN_ERR_JSON_PARSE;
                if (!msg->content) { msg->content = text; }
                else {
                    /* both strings come from one request body, so a + b + 2
                     * cannot wrap */
                    size_t a = strlen(msg->content), b = strlen(text);
                    char *joined = (char *)realloc(msg->content, a + b + 2);
                    if (!joined) { free(text); return TN_ERR_OOM; }
                    joined[a] = '\n';
                    memcpy(joined + a + 1, text, b + 1);
                    msg->content = joined;
                    free(text);
                }
            } else if (strcmp(key, "image_url") == 0 && **p == '{') {
                (*p)++; /* enter the nested {"url": "..."} object */
                while (**p && **p != '}') {
                    skip_ws(p);
                    if (**p == '}') break;
                    char nkey[32];
                    if (!parse_string(p, nkey, sizeof(nkey))) return TN_ERR_JSON_PARSE;
                    if (!expect_char(p, ':'))                 return TN_ERR_JSON_PARSE;
                    skip_ws(p);
                    if (strcmp(nkey, "url") == 0) {
                        char *url = parse_string_heap(p);
                        if (!url) return TN_ERR_JSON_PARSE;
                        free(msg->image_data_url);
                        msg->image_data_url = url;
                    } else {
                        skip_value(p);
                    }
                    skip_ws(p);
                    if (**p == ',') (*p)++;
                }
                if (!expect_char(p, '}')) return TN_ERR_JSON_PARSE;
            } else {
                skip_value(p);
            }

            skip_ws(p);
            if (**p == ',') (*p)++;
        }
        if (!expect_char(p, '}')) return TN_ERR_JSON_PARSE;

        skip_ws(p);
        if (**p == ',') { (*p)++; skip_ws(p); }
    }
    if (!expect_char(p, ']')) return TN_ERR_JSON_PARSE;
    return TN_OK;
}

static int value_is_empty(const char *p);

/* ── Message array parser ────────────────────────────────────────────────── */
static TernaryError parse_messages(const char **p, ChatRequest *req) {
    if (!expect_char(p, '[')) return TN_ERR_JSON_PARSE;
    skip_ws(p);

    while (**p && **p != ']') {
        if (!expect_char(p, '{')) return TN_ERR_JSON_PARSE;

        if (req->num_messages >= CHAT_MAX_MESSAGES) {
            /* Too many messages — skip remainder of array */
            while (**p && **p != ']') (*p)++;
            break;
        }

        ChatMessage *msg = &req->messages[req->num_messages];
        msg->role[0]        = '\0';
        msg->content        = NULL;
        msg->image_data_url = NULL;

        /* Parse key-value pairs inside the message object */
        while (**p && **p != '}') {
            skip_ws(p);
            if (**p == '}') break;

            char key[64];
            if (!parse_string(p, key, sizeof(key))) return TN_ERR_JSON_PARSE;
            if (!expect_char(p, ':'))               return TN_ERR_JSON_PARSE;
            skip_ws(p);

            if (strcmp(key, "role") == 0) {
                if (!parse_string(p, msg->role, sizeof(msg->role)))
                    return TN_ERR_JSON_PARSE;
                if (strcmp(msg->role, "tool") == 0 || strcmp(msg->role, "function") == 0)
                    req->has_tool_turns = 1;
            } else if (strcmp(key, "tool_calls") == 0 || strcmp(key, "function_call") == 0) {
                skip_ws(p);
                if (strncmp(*p, "null", 4) != 0 && !value_is_empty(*p)) req->has_tool_turns = 1;
                skip_value(p);
            } else if (strcmp(key, "content") == 0) {
                skip_ws(p);
                free(msg->content);   /* a repeated "content": the last one wins */
                msg->content = NULL;
                if (**p == '[') {
                    /* Phase 22.2: OpenAI "content parts" array (text + image_url) */
                    TernaryError err = parse_content_parts(p, msg);
                    if (err != TN_OK) return err;
                } else if (strncmp(*p, "null", 4) == 0) {
                    /* OpenAI allows "content": null (e.g. assistant turns
                     * that only carried tool calls) — treat as empty. */
                    *p += 4;
                    msg->content = strdup("");
                    if (!msg->content) return TN_ERR_OOM;
                } else {
                    msg->content = parse_string_heap(p);
                    if (!msg->content) return TN_ERR_JSON_PARSE;
                }
            } else {
                skip_value(p);
            }

            skip_ws(p);
            if (**p == ',') { (*p)++; }
        }
        if (!expect_char(p, '}')) return TN_ERR_JSON_PARSE;
        req->num_messages++;

        skip_ws(p);
        if (**p == ',') { (*p)++; skip_ws(p); }
    }
    if (!expect_char(p, ']')) return TN_ERR_JSON_PARSE;
    return TN_OK;
}

/* ── Public API ──────────────────────────────────────────────────────────── */

void chat_request_init(ChatRequest *req) {
    if (!req) return;
    memset(req, 0, sizeof(*req));
    req->temperature = 1.0f;
    req->top_p       = 1.0f;
    req->max_tokens  = 512;
    req->n           = 1;
    req->stream      = 0;
    req->parallel_tool_calls = 1;
    req->reasoning_format = -1;
    req->reasoning_budget = -2;
    strncpy(req->model, "local", sizeof(req->model) - 1);
}

void chat_request_free(ChatRequest *req) {
    if (!req) return;
    /* A parse that failed inside a message leaves that message's buffers in
     * the slot after the last counted one (parse_messages sets each slot's
     * pointers before it fills them, and init zeroes the rest). */
    const int n_slots = req->num_messages < CHAT_MAX_MESSAGES ? req->num_messages + 1
                                                              : req->num_messages;
    for (int i = 0; i < n_slots; i++) {
        free(req->messages[i].content);
        req->messages[i].content = NULL;
        free(req->messages[i].image_data_url);
        req->messages[i].image_data_url = NULL;
    }
    req->num_messages = 0;
    for (int i = 0; i < req->n_stop; i++) {
        free(req->stop[i]);
        req->stop[i] = NULL;
    }
    req->n_stop = 0;
    free(req->watermark_key);
    req->watermark_key = NULL;
    free(req->chat_template);
    req->chat_template = NULL;
    free(req->json_schema);
    req->json_schema = NULL;
    free(req->guided_text);
    req->guided_text = NULL;
    free(req->tools_json);
    req->tools_json = NULL;
    free(req->messages_json);
    req->messages_json = NULL;
    free(req->template_kwargs);
    req->template_kwargs = NULL;
    free(req->bias_ids);
    free(req->bias_vals);
    free(req->stop_ids);
    req->bias_ids = req->stop_ids = NULL;
    req->bias_vals = NULL;
    req->n_bias = req->n_stop_ids = 0;
}

/* "stop": "x" | ["x", "y", ...] | null */
static TernaryError parse_stop(const char **p, ChatRequest *req) {
    skip_ws(p);
    if (strncmp(*p, "null", 4) == 0) { *p += 4; return TN_OK; }
    if (**p == '"') {
        char *s = parse_string_heap(p);
        if (!s) return TN_ERR_JSON_PARSE;
        if (req->n_stop < CHAT_MAX_STOP && s[0]) req->stop[req->n_stop++] = s;
        else free(s);
        req->set_mask |= CHAT_SET_STOP;
        return TN_OK;
    }
    if (!expect_char(p, '[')) return TN_ERR_JSON_PARSE;
    skip_ws(p);
    while (**p && **p != ']') {
        char *s = parse_string_heap(p);
        if (!s) return TN_ERR_JSON_PARSE;
        if (req->n_stop < CHAT_MAX_STOP && s[0]) req->stop[req->n_stop++] = s;
        else free(s);
        skip_ws(p);
        if (**p == ',') { (*p)++; skip_ws(p); }
    }
    if (!expect_char(p, ']')) return TN_ERR_JSON_PARSE;
    req->set_mask |= CHAT_SET_STOP;
    return TN_OK;
}

/* "watermark": {"enabled": bool, "key": str, "gamma": n, "delta": n} | bool */
static TernaryError parse_watermark(const char **p, ChatRequest *req) {
    skip_ws(p);
    int b = parse_bool(p);
    if (b >= 0) {
        req->watermark_enabled = (b == 1);
        req->set_mask |= CHAT_SET_WATERMARK;
        return TN_OK;
    }
    if (!expect_char(p, '{')) return TN_ERR_JSON_PARSE;
    while (**p && **p != '}') {
        skip_ws(p);
        if (**p == '}') break;
        char key[32];
        if (!parse_string(p, key, sizeof(key))) return TN_ERR_JSON_PARSE;
        if (!expect_char(p, ':')) return TN_ERR_JSON_PARSE;
        skip_ws(p);
        if (strcmp(key, "enabled") == 0) {
            int e = parse_bool(p);
            if (e < 0) return TN_ERR_JSON_PARSE;
            req->watermark_enabled = (e == 1);
            req->set_mask |= CHAT_SET_WATERMARK;
        } else if (strcmp(key, "key") == 0) {
            char *k = parse_string_heap(p);
            if (!k) return TN_ERR_JSON_PARSE;
            free(req->watermark_key);
            req->watermark_key = k;
        } else if (strcmp(key, "gamma") == 0) {
            req->watermark_gamma = (float)parse_number(p);
            req->set_mask |= CHAT_SET_WM_GAMMA;
        } else if (strcmp(key, "delta") == 0) {
            req->watermark_delta = (float)parse_number(p);
            req->set_mask |= CHAT_SET_WM_DELTA;
        } else {
            skip_value(p);
        }
        skip_ws(p);
        if (**p == ',') (*p)++;
    }
    if (!expect_char(p, '}')) return TN_ERR_JSON_PARSE;
    return TN_OK;
}

/* Records the first unsupported field; later ones keep the first. */
static void unsupported(ChatRequest *req, const char *field, const char *why) {
    if (!req->unsupported) { req->unsupported = field; req->unsupported_why = why; }
}

/* Records the first invalid field; later ones keep the first. */
static void invalid(ChatRequest *req, const char *field, const char *why) {
    if (!req->invalid) { req->invalid = field; req->invalid_why = why; }
}

/* "steering": null, or {"vector": name|null, "scale": n, "mode":
 * "add"|"project", "layers": [a, b]}. A wrong member type marks the request
 * invalid (400 naming "steering"). */
static TernaryError parse_steering(const char **pp, ChatRequest *req) {
    const char *p = *pp;
    skip_ws(&p);
    req->has_steering = 1;
    req->steer_scale = 1.0f;
    req->steer_l0 = req->steer_l1 = -1;
    req->steer_vector[0] = '\0';
    if (strncmp(p, "null", 4) == 0) { *pp = p + 4; return TN_OK; }
    if (*p != '{') {
        invalid(req, "steering", "steering must be an object or null");
        skip_value(&p);
        *pp = p;
        return TN_OK;
    }
    p++;
    while (*p) {
        skip_ws(&p);
        if (*p == '}') break;
        char k[16];
        if (!parse_string(&p, k, sizeof(k)) || !expect_char(&p, ':')) return TN_ERR_JSON_PARSE;
        skip_ws(&p);
        if (strcmp(k, "vector") == 0 && strncmp(p, "null", 4) == 0) {
            p += 4;
        } else if (strcmp(k, "vector") == 0 && *p == '"') {
            if (!parse_string(&p, req->steer_vector, sizeof(req->steer_vector))) return TN_ERR_JSON_PARSE;
        } else if (strcmp(k, "scale") == 0 && (*p == '-' || (*p >= '0' && *p <= '9'))) {
            double sc = parse_number(&p);
            if (!(sc >= -STEER_MAX_SCALE && sc <= STEER_MAX_SCALE))   /* NaN fails too */
                invalid(req, "steering", "steering.scale must be a finite number in [-1000, 1000]");
            else
                req->steer_scale = (float)sc;
        } else if (strcmp(k, "mode") == 0 && *p == '"') {
            char m[16];
            if (!parse_string(&p, m, sizeof(m))) return TN_ERR_JSON_PARSE;
            if (strcmp(m, "project") == 0) req->steer_project = 1;
            else if (strcmp(m, "add") != 0) invalid(req, "steering", "steering.mode must be \"add\" or \"project\"");
        } else if (strcmp(k, "layers") == 0 && *p == '[') {
            p++;
            skip_ws(&p);
            req->steer_l0 = parse_int(&p);
            if (!expect_char(&p, ',')) return TN_ERR_JSON_PARSE;
            skip_ws(&p);
            req->steer_l1 = parse_int(&p);
            if (!expect_char(&p, ']')) return TN_ERR_JSON_PARSE;
            if (req->steer_l0 < 0 || req->steer_l1 < req->steer_l0)
                invalid(req, "steering", "steering.layers must be [start, end] with 0 <= start <= end");
        } else {
            invalid(req, "steering", "steering takes vector (a name), scale, mode and layers");
            skip_value(&p);
        }
        skip_ws(&p);
        if (*p == ',') p++;
    }
    if (*p != '}') return TN_ERR_JSON_PARSE;
    *pp = p + 1;
    return TN_OK;
}


/* 1 when the value at *p is an empty array or object ([] / {}); does not
 * consume it. */
static int value_is_empty(const char *p) {
    char open = *p;
    if (open != '[' && open != '{') return 0;
    p++;
    while (*p && (unsigned char)*p <= ' ') p++;
    return *p == (open == '[' ? ']' : '}');
}

/* An exact integer at *p (no fraction or exponent) in [0, INT_MAX]: returns 1
 * and advances past it, else 0. */
static int parse_token_id(const char **p, int *out) {
    skip_ws(p);
    char *end = NULL;
    long long v = strtoll(*p, &end, 10);
    if (!end || end == *p || *end == '.' || *end == 'e' || *end == 'E' || v < 0 || v > INT_MAX)
        return 0;
    *p = end;
    *out = (int)v;
    return 1;
}

/* "logit_bias": {"<token id>": bias, ...} | null. A key that is not a token
 * id, a non-number bias or more than CHAT_MAX_LOGIT_BIAS entries makes the
 * field invalid. */
static TernaryError parse_logit_bias(const char **p, ChatRequest *req) {
    if (**p != '{') { invalid(req, "logit_bias", "logit_bias must be an object of token id -> bias"); skip_value(p); return TN_OK; }
    (*p)++;
    while (**p && **p != '}') {
        skip_ws(p);
        if (**p == '}') break;
        char k[32];
        if (!parse_string(p, k, sizeof(k))) return TN_ERR_JSON_PARSE;
        if (!expect_char(p, ':')) return TN_ERR_JSON_PARSE;
        skip_ws(p);
        const char *kp = k;
        int id = -1;
        int key_ok = parse_token_id(&kp, &id) && *kp == '\0';
        int num_ok = **p == '-' || isdigit((unsigned char)**p);
        double bias = num_ok ? parse_number(p) : 0.0;
        if (!num_ok) skip_value(p);
        if (!key_ok || !num_ok)
            invalid(req, "logit_bias", "logit_bias keys must be token ids and values numbers");
        else if (req->n_bias >= CHAT_MAX_LOGIT_BIAS)
            invalid(req, "logit_bias", "logit_bias may have at most 300 entries");
        else {
            if (!req->bias_ids) {
                req->bias_ids = (int *)malloc(CHAT_MAX_LOGIT_BIAS * sizeof(int));
                req->bias_vals = (float *)malloc(CHAT_MAX_LOGIT_BIAS * sizeof(float));
                if (!req->bias_ids || !req->bias_vals) return TN_ERR_OOM;
            }
            req->bias_ids[req->n_bias] = id;
            req->bias_vals[req->n_bias++] = (float)(bias < -100.0 ? -100.0 : bias > 100.0 ? 100.0 : bias);
        }
        skip_ws(p);
        if (**p == ',') (*p)++;
    }
    if (!expect_char(p, '}')) return TN_ERR_JSON_PARSE;
    return TN_OK;
}

/* "stop_token_ids": [id, ...] | null. */
static TernaryError parse_stop_ids(const char **p, ChatRequest *req) {
    if (**p != '[') { invalid(req, "stop_token_ids", "stop_token_ids must be an array of token ids"); skip_value(p); return TN_OK; }
    (*p)++;
    skip_ws(p);
    while (**p && **p != ']') {
        int id;
        if (!parse_token_id(p, &id)) {
            invalid(req, "stop_token_ids", "stop_token_ids must be an array of token ids");
            skip_value(p);
        } else if (req->n_stop_ids >= CHAT_MAX_STOP_IDS) {
            invalid(req, "stop_token_ids", "stop_token_ids may have at most 128 entries");
        } else {
            if (!req->stop_ids) {
                req->stop_ids = (int *)malloc(CHAT_MAX_STOP_IDS * sizeof(int));
                if (!req->stop_ids) return TN_ERR_OOM;
            }
            req->stop_ids[req->n_stop_ids++] = id;
        }
        skip_ws(p);
        if (**p == ',') { (*p)++; skip_ws(p); }
        else if (**p != ']') return TN_ERR_JSON_PARSE;
    }
    if (!expect_char(p, ']')) return TN_ERR_JSON_PARSE;
    return TN_OK;
}

/* "stream_options": {"include_usage": bool}; any other key is unsupported. */
/* A heap copy of the JSON value at *p, as sent (skipped past). */
static char *value_text_heap(const char **p) {
    skip_ws(p);
    const char *start = *p;
    skip_value(p);
    size_t n = (size_t)(*p - start);
    char *t = (char *)malloc(n + 1);
    if (t) { memcpy(t, start, n); t[n] = '\0'; }
    return t;
}

/* "tool_choice": "none" | "auto" | "required" | {"type": "function",
 * "function": {"name": N}}; legacy "function_call": "none" | "auto" |
 * {"name": N}. */
static TernaryError parse_tool_choice(const char **p, ChatRequest *req, const char *key) {
    int legacy = key[0] == 'f';
    skip_ws(p);
    if (**p == '"') {
        char v[16];
        if (!parse_string(p, v, sizeof(v))) return TN_ERR_JSON_PARSE;
        if (strcmp(v, "none") == 0) req->tool_choice = TOOL_CHOICE_NONE;
        else if (strcmp(v, "auto") == 0) req->tool_choice = TOOL_CHOICE_AUTO;
        else if (strcmp(v, "required") == 0 && !legacy) req->tool_choice = TOOL_CHOICE_REQUIRED;
        else invalid(req, key, legacy ? "function_call must be none, auto or {\"name\": ...}"
                                      : "tool_choice must be none, auto, required or a named function");
        return TN_OK;
    }
    const char *start = *p;
    char *obj = value_text_heap(p);
    if (!obj) return TN_ERR_OOM;
    /* The name is the "name" member of the object (legacy) or of its
     * "function" member. */
    const char *q = obj;
    const char *f = legacy ? obj : strstr(obj, "\"function\"");
    int ok = 0;
    if (*start == '{' && f) {
        const char *n = strstr(f, "\"name\"");
        if (n) {
            q = n + 6;
            if (expect_char(&q, ':')) {
                skip_ws(&q);
                ok = parse_string(&q, req->tool_choice_name, sizeof(req->tool_choice_name)) &&
                     req->tool_choice_name[0];
            }
        }
    }
    free(obj);
    if (ok) req->tool_choice = TOOL_CHOICE_NAMED;
    else invalid(req, key, legacy ? "function_call must be none, auto or {\"name\": ...}"
                                  : "tool_choice must be none, auto, required or {\"type\": \"function\", \"function\": {\"name\": ...}}");
    return TN_OK;
}

/* response_format.json_schema: {"name", "schema", "strict", "description"};
 * keeps "schema" as text (an absent one means any JSON value). */
static TernaryError parse_json_schema_field(const char **p, ChatRequest *req) {
    skip_ws(p);
    if (**p != '{') {
        invalid(req, "response_format", "response_format.json_schema must be an object");
        skip_value(p);
        return TN_OK;
    }
    (*p)++;
    while (**p && **p != '}') {
        skip_ws(p);
        if (**p == '}') break;
        char k[64];
        if (!parse_string(p, k, sizeof(k))) return TN_ERR_JSON_PARSE;
        if (!expect_char(p, ':')) return TN_ERR_JSON_PARSE;
        skip_ws(p);
        if (strcmp(k, "schema") == 0) {
            free(req->json_schema);
            req->json_schema = value_text_heap(p);
            if (!req->json_schema) return TN_ERR_OOM;
        } else {
            skip_value(p);   /* name, description, strict: nothing to do */
        }
        skip_ws(p);
        if (**p == ',') (*p)++;
    }
    if (!expect_char(p, '}')) return TN_ERR_JSON_PARSE;
    return TN_OK;
}

static TernaryError parse_stream_options(const char **p, ChatRequest *req) {
    if (**p != '{') { skip_value(p); return TN_OK; }
    (*p)++;
    while (**p && **p != '}') {
        skip_ws(p);
        if (**p == '}') break;
        char k[64];
        if (!parse_string(p, k, sizeof(k))) return TN_ERR_JSON_PARSE;
        if (!expect_char(p, ':')) return TN_ERR_JSON_PARSE;
        skip_ws(p);
        if (strcmp(k, "include_usage") == 0) {
            int b = parse_bool(p);
            if (b < 0) skip_value(p);
            else req->include_usage = (b == 1);
        } else {
            unsupported(req, "stream_options", "Only stream_options.include_usage is supported");
            skip_value(p);
        }
        skip_ws(p);
        if (**p == ',') (*p)++;
    }
    if (!expect_char(p, '}')) return TN_ERR_JSON_PARSE;
    return TN_OK;
}

/* Whether the JSON string at p (its opening quote) has a \u0000 escape,
 * which parse_string decodes into a NUL that would end the C string early. */
static int json_string_has_nul(const char *p) {
    for (p++; *p && *p != '"'; p++) {
        if (*p != '\\') continue;
        if (!*++p) return 0;
        if (*p == 'u' && strncmp(p + 1, "0000", 4) == 0) return 1;
    }
    return 0;
}

/* One structured-output constraint (vLLM): kind "regex" / "grammar" (a
 * string), "choice" (an array of strings, kept as JSON text), or "json" (a
 * schema object or its JSON text, to json_schema). `field` names it in an
 * error. A second constraint of any kind makes the request invalid. */
static TernaryError parse_guided(const char **p, ChatRequest *req, const char *kind,
                                 const char *field) {
    skip_ws(p);
    if (**p == 'n') { skip_value(p); return TN_OK; }   /* null: none */
    if (++req->n_constraints > 1) {
        invalid(req, field, "only one structured output constraint (response_format, "
                            "structured_outputs or a guided_* field) may be given");
        skip_value(p);
        return TN_OK;
    }
    req->constraint_param = field;
    if (strcmp(kind, "json") == 0) {
        free(req->json_schema);
        req->json_schema = NULL;
        if (**p == '"') req->json_schema = parse_string_heap(p);
        else if (**p == '{') req->json_schema = value_text_heap(p);
        if (!req->json_schema) {
            invalid(req, field, "a json constraint must be a JSON schema object or its text");
            skip_value(p);
        }
        return TN_OK;
    }
    int choice = strcmp(kind, "choice") == 0;
    if (choice ? **p != '[' : **p != '"') {
        invalid(req, field, choice ? "choice must be an array of strings"
                                   : "regex and grammar must be strings");
        skip_value(p);
        return TN_OK;
    }
    if (!choice && json_string_has_nul(*p)) {
        invalid(req, field,
                "regex and grammar strings cannot contain NUL (write \\x00 in a regex)");
        skip_value(p);
        return TN_OK;
    }
    free(req->guided_text);
    req->guided_text = choice ? value_text_heap(p) : parse_string_heap(p);
    if (!req->guided_text) return TN_ERR_JSON_PARSE;
    req->guided_kind = GUIDED_GRAMMAR;
    if (choice) req->guided_kind = GUIDED_CHOICE;
    else if (strcmp(kind, "regex") == 0) req->guided_kind = GUIDED_REGEX;
    return TN_OK;
}

/* "structured_outputs": {"regex" | "choice" | "grammar" | "json" |
 * "json_object": ...}, plus options davros does not need
 * (disable_any_whitespace, ...), which are ignored; "structural_tag" is
 * refused. */
static TernaryError parse_structured_outputs(const char **p, ChatRequest *req) {
    skip_ws(p);
    if (**p != '{') {
        if (**p != 'n') invalid(req, "structured_outputs", "structured_outputs must be an object");
        skip_value(p);
        return TN_OK;
    }
    (*p)++;
    while (**p && **p != '}') {
        skip_ws(p);
        if (**p == '}') break;
        char k[64];
        if (!parse_string(p, k, sizeof(k))) return TN_ERR_JSON_PARSE;
        if (!expect_char(p, ':')) return TN_ERR_JSON_PARSE;
        skip_ws(p);
        if (strcmp(k, "regex") == 0 || strcmp(k, "choice") == 0 || strcmp(k, "grammar") == 0 ||
            strcmp(k, "json") == 0) {
            TernaryError e = parse_guided(p, req, k, "structured_outputs");
            if (e != TN_OK) return e;
        } else if (strcmp(k, "json_object") == 0) {
            int b = parse_bool(p);
            if (b == 1 && ++req->n_constraints > 1)
                invalid(req, "structured_outputs",
                        "only one structured output constraint may be given");
            if (b == 1) { req->json_mode = true; req->set_mask |= CHAT_SET_JSON_MODE; }
            if (b < 0) skip_value(p);
        } else if (strcmp(k, "structural_tag") == 0) {
            unsupported(req, "structured_outputs",
                        "structured_outputs.structural_tag is not supported");
            skip_value(p);
        } else {
            skip_value(p);
        }
        skip_ws(p);
        if (**p == ',') (*p)++;
    }
    if (!expect_char(p, '}')) return TN_ERR_JSON_PARSE;
    return TN_OK;
}

/*
 * Parse a raw JSON request body into *req.
 * req must have been initialised with chat_request_init() first.
 */
TernaryError chat_request_parse(const char *json_body, ChatRequest *req) {
    if (!json_body || !req) return TN_ERR_INVALID_ARGS;

    const char *p = json_body;
    skip_ws(&p);
    if (*p != '{') return TN_ERR_JSON_PARSE;
    p++; /* skip '{' */

    while (*p && *p != '}') {
        skip_ws(&p);
        if (*p == '}') break;

        char key[128];
        if (!parse_string(&p, key, sizeof(key))) return TN_ERR_JSON_PARSE;
        if (!expect_char(&p, ':'))               return TN_ERR_JSON_PARSE;
        skip_ws(&p);

        if (strcmp(key, "model") == 0) {
            if (!parse_string(&p, req->model, sizeof(req->model)))
                return TN_ERR_JSON_PARSE;
        } else if (strcmp(key, "lora") == 0) {
            if (!parse_string(&p, req->lora, sizeof(req->lora)))
                return TN_ERR_JSON_PARSE;
        } else if (strcmp(key, "messages") == 0) {
            const char *start = p;
            TernaryError err = parse_messages(&p, req);
            if (err != TN_OK) return err;
            free(req->messages_json);
            req->messages_json = (char *)malloc((size_t)(p - start) + 1);
            if (!req->messages_json) return TN_ERR_OOM;
            memcpy(req->messages_json, start, (size_t)(p - start));
            req->messages_json[p - start] = '\0';
        } else if (strncmp(p, "null", 4) == 0) {
            p += 4; /* explicit null = "use the default" for any field */
        } else if (strcmp(key, "temperature") == 0) {
            req->temperature = (float)parse_number(&p);
            req->set_mask |= CHAT_SET_TEMPERATURE;
        } else if (strcmp(key, "top_p") == 0) {
            req->top_p = (float)parse_number(&p);
            req->set_mask |= CHAT_SET_TOP_P;
        } else if (strcmp(key, "max_tokens") == 0 || strcmp(key, "max_completion_tokens") == 0) {
            req->max_tokens = parse_int(&p);
            req->set_mask |= CHAT_SET_MAX_TOKENS;
        } else if (strcmp(key, "top_k") == 0) {
            req->top_k = parse_int(&p);
            req->set_mask |= CHAT_SET_TOP_K;
        } else if (strcmp(key, "min_p") == 0) {
            req->min_p = (float)parse_number(&p);
            req->set_mask |= CHAT_SET_MIN_P;
        } else if (strcmp(key, "repetition_penalty") == 0 || strcmp(key, "repeat_penalty") == 0) {
            req->repetition_penalty = (float)parse_number(&p);
            req->set_mask |= CHAT_SET_REP_PENALTY;
        } else if (strcmp(key, "presence_penalty") == 0) {
            req->presence_penalty = (float)parse_number(&p);
            req->set_mask |= CHAT_SET_PRES_PENALTY;
        } else if (strcmp(key, "frequency_penalty") == 0) {
            req->frequency_penalty = (float)parse_number(&p);
            req->set_mask |= CHAT_SET_FREQ_PENALTY;
        } else if (strcmp(key, "penalty_last_n") == 0 || strcmp(key, "repeat_last_n") == 0) {
            req->penalty_last_n = parse_int(&p);
            req->set_mask |= CHAT_SET_PENALTY_N;
        } else if (strcmp(key, "seed") == 0) {
            req->seed = parse_integer(&p);
            req->set_mask |= CHAT_SET_SEED;
        } else if (strcmp(key, "stop") == 0) {
            TernaryError err = parse_stop(&p, req);
            if (err != TN_OK) return err;
        } else if (strcmp(key, "watermark") == 0) {
            TernaryError err = parse_watermark(&p, req);
            if (err != TN_OK) return err;
        } else if (strcmp(key, "best_of") == 0) {
            req->best_of = parse_int(&p);
            req->set_mask |= CHAT_SET_BEST_OF;
        } else if (strcmp(key, "steering") == 0) {
            TernaryError err = parse_steering(&p, req);
            if (err != TN_OK) return err;
        } else if (strcmp(key, "mcts") == 0) {
            skip_ws(&p);
            if (*p == '{') {
                p++;
                while (*p && *p != '}') {
                    skip_ws(&p);
                    if (*p == '}') break;
                    char mk[32];
                    if (!parse_string(&p, mk, sizeof(mk))) return TN_ERR_JSON_PARSE;
                    if (!expect_char(&p, ':')) return TN_ERR_JSON_PARSE;
                    skip_ws(&p);
                    if (strcmp(mk, "simulations") == 0)      req->mcts.simulations = parse_int(&p);
                    else if (strcmp(mk, "expand") == 0)      req->mcts.expand = parse_int(&p);
                    else if (strcmp(mk, "max_depth") == 0)   req->mcts.max_depth = parse_int(&p);
                    else if (strcmp(mk, "step_tokens") == 0) req->mcts.step_tokens = parse_int(&p);
                    else if (strcmp(mk, "c") == 0)           req->mcts.c_ucb = (float)parse_number(&p);
                    else if (strcmp(mk, "temperature") == 0) req->mcts.temperature = (float)parse_number(&p);
                    else skip_value(&p);
                    skip_ws(&p);
                    if (*p == ',') p++;
                }
                if (*p != '}') return TN_ERR_JSON_PARSE;
                p++;
            } else {
                req->mcts.simulations = parse_int(&p);
            }
            req->set_mask |= CHAT_SET_MCTS;
        } else if (strcmp(key, "chat_template") == 0) {
            skip_ws(&p);
            if (strncmp(p, "null", 4) == 0) {
                p += 4;                         /* null = use the server's template */
            } else {
                char *t = parse_string_heap(&p);
                if (!t) return TN_ERR_JSON_PARSE;
                if (strlen(t) > CHAT_MAX_TEMPLATE) { free(t); return TN_ERR_INVALID_ARGS; }
                free(req->chat_template);
                req->chat_template = NULL;
                if (t[0]) { req->chat_template = t; req->set_mask |= CHAT_SET_CHAT_TEMPLATE; }
                else free(t);                   /* "" = use the server's template */
            }
        } else if (strcmp(key, "ignore_eos") == 0) {
            int b = parse_bool(&p);
            if (b < 0) return TN_ERR_JSON_PARSE;
            req->ignore_eos = (b == 1);
            req->set_mask |= CHAT_SET_IGNORE_EOS;
        } else if (strcmp(key, "cache_prompt") == 0) {
            int b = parse_bool(&p);
            if (b < 0) return TN_ERR_JSON_PARSE;
            req->cache_prompt = (b == 1);
            req->set_mask |= CHAT_SET_CACHE_PROMPT;
        } else if (strcmp(key, "stream") == 0) {
            int b = parse_bool(&p);
            if (b < 0) return TN_ERR_JSON_PARSE;
            req->stream = (b == 1);
        } else if (strcmp(key, "n") == 0) {
            req->n = parse_int(&p);
        } else if (strcmp(key, "logprobs") == 0) {
            int b = parse_bool(&p);
            if (b >= 0) {
                req->logprobs_kind = 1;
                req->logprobs_value = b;
            } else if (*p == '-' || isdigit((unsigned char)*p)) {
                req->logprobs_kind = 2;
                req->logprobs_value = parse_int(&p);
            } else {
                invalid(req, "logprobs", "logprobs must be a boolean (chat) or an integer (completions)");
                skip_value(&p);
            }
        } else if (strcmp(key, "top_logprobs") == 0) {
            req->top_logprobs = parse_int(&p);
        } else if (strcmp(key, "tools") == 0 || strcmp(key, "functions") == 0) {
            int legacy = key[0] == 'f';
            if (*p != '[') {
                invalid(req, key, legacy ? "functions must be an array" : "tools must be an array");
                skip_value(&p);
            } else if (value_is_empty(p)) {
                skip_value(&p);
            } else {
                free(req->tools_json);
                req->tools_json = value_text_heap(&p);
                if (!req->tools_json) return TN_ERR_OOM;
                req->tools_legacy = legacy;
            }
        } else if (strcmp(key, "tool_choice") == 0 || strcmp(key, "function_call") == 0) {
            TernaryError err = parse_tool_choice(&p, req, key);
            if (err != TN_OK) return err;
        } else if (strcmp(key, "parallel_tool_calls") == 0) {
            int b = parse_bool(&p);
            if (b < 0) { invalid(req, "parallel_tool_calls", "parallel_tool_calls must be a boolean"); skip_value(&p); }
            else req->parallel_tool_calls = (b == 1);
        } else if (strcmp(key, "logit_bias") == 0) {
            TernaryError err = parse_logit_bias(&p, req);
            if (err != TN_OK) return err;
        } else if (strcmp(key, "stop_token_ids") == 0) {
            TernaryError err = parse_stop_ids(&p, req);
            if (err != TN_OK) return err;
        } else if (strcmp(key, "speculative") == 0) {
            int b = parse_bool(&p);
            if (b < 0) { invalid(req, "speculative", "speculative must be a boolean"); skip_value(&p); }
            else { req->speculative = (b == 1); req->set_mask |= CHAT_SET_SPECULATIVE; }
        } else if (strcmp(key, "min_tokens") == 0) {
            req->min_tokens = parse_int(&p);
            req->set_mask |= CHAT_SET_MIN_TOKENS;
        } else if (strcmp(key, "priority") == 0) {
            req->priority = parse_int(&p);
        } else if (strcmp(key, "cache_salt") == 0) {
            char *salt = parse_string_heap(&p);
            if (!salt) return TN_ERR_JSON_PARSE;
            req->cache_salt = salt[0] ? cache_salt_hash(salt) : 0;
            free(salt);
        } else if (strcmp(key, "session_id") == 0) {
            skip_ws(&p);
            if (*p == 'n') skip_value(&p);
            else if (*p != '"') {
                invalid(req, "session_id", "session_id must be a string");
                skip_value(&p);
            }
            else {
                char *sid = parse_string_heap(&p);
                if (!sid) return TN_ERR_JSON_PARSE;
                if (strlen(sid) >= sizeof(req->session_id))
                    invalid(req, "session_id", "session_id is longer than 127 bytes");
                else
                    snprintf(req->session_id, sizeof(req->session_id), "%s", sid);
                free(sid);
            }
        } else if (strcmp(key, "chat_template_kwargs") == 0) {
            if (*p != '{') {
                invalid(req, "chat_template_kwargs", "chat_template_kwargs must be an object");
                skip_value(&p);
            } else {
                free(req->template_kwargs);
                req->template_kwargs = value_text_heap(&p);
                if (!req->template_kwargs) return TN_ERR_OOM;
            }
        } else if (strcmp(key, "reasoning_format") == 0) {
            char rf[32] = "";
            if (*p == '"') (void)parse_string(&p, rf, sizeof(rf));
            else skip_value(&p);
            req->reasoning_format = reasoning_format_parse(rf);
            if (req->reasoning_format < 0)
                invalid(req, "reasoning_format", "reasoning_format must be \"none\" or \"deepseek\"");
        } else if (strcmp(key, "reasoning_budget_tokens") == 0 || strcmp(key, "thinking_budget_tokens") == 0) {
            int v = parse_int(&p);
            if (v < -1 || v > REASONING_BUDGET_MAX) {
                invalid(req, key[0] == 'r' ? "reasoning_budget_tokens" : "thinking_budget_tokens",
                        "the reasoning budget must be -1 (no limit) or 0..16777216 tokens");
            } else {
                req->reasoning_budget = v;
            }
        } else if (strcmp(key, "stream_options") == 0) {
            TernaryError err = parse_stream_options(&p, req);
            if (err != TN_OK) return err;
        } else if (strcmp(key, "structured_outputs") == 0) {
            TernaryError err = parse_structured_outputs(&p, req);
            if (err != TN_OK) return err;
        } else if (strcmp(key, "guided_regex") == 0 || strcmp(key, "guided_choice") == 0 ||
                   strcmp(key, "guided_grammar") == 0 || strcmp(key, "guided_json") == 0) {
            static const char *const names[] = { "guided_regex", "guided_choice",
                                                 "guided_grammar", "guided_json" };
            const char *field = NULL;
            for (int k = 0; k < 4; k++) if (strcmp(key, names[k]) == 0) field = names[k];
            TernaryError err = parse_guided(&p, req, key + 7, field);
            if (err != TN_OK) return err;
        } else if (strcmp(key, "response_format") == 0) {
            /* {"type": "json_object"}, {"type": "json_schema", "json_schema":
             * {...}}, or "text" (the default). */
            skip_ws(&p);
            int rf_schema = 0, rf_has_schema = 0, jo = 0;
            TernaryError rf_err = TN_OK;
            /* A schema given before (guided_json, structured_outputs) is set
             * aside, so a json_schema member here never replaces it. Every
             * exit puts it back where chat_request_free finds it. */
            char *before = req->json_schema;
            req->json_schema = NULL;
            if (*p == '{') {
                p++;
                while (*p && *p != '}') {
                    skip_ws(&p);
                    if (*p == '}') break;
                    char rf_key[64];
                    if (!parse_string(&p, rf_key, sizeof(rf_key)) || !expect_char(&p, ':')) {
                        rf_err = TN_ERR_JSON_PARSE;
                        break;
                    }
                    skip_ws(&p);
                    if (strcmp(rf_key, "type") == 0) {
                        char type_val[32];
                        if (!parse_string(&p, type_val, sizeof(type_val))) {
                            rf_err = TN_ERR_JSON_PARSE;
                            break;
                        }
                        jo = strcmp(type_val, "json_object") == 0;
                        if (jo || req->n_constraints == 0) req->json_mode = jo;
                        req->set_mask |= CHAT_SET_JSON_MODE;
                        rf_schema = strcmp(type_val, "json_schema") == 0;
                        if (!jo && !rf_schema && strcmp(type_val, "text") != 0)
                            unsupported(req, "response_format",
                                        "Unknown response_format type; use text, json_object or json_schema");
                    } else if (strcmp(rf_key, "json_schema") == 0) {
                        rf_err = parse_json_schema_field(&p, req);
                        if (rf_err != TN_OK) break;
                        rf_has_schema = 1;
                    } else {
                        skip_value(&p);
                    }
                    skip_ws(&p);
                    if (*p == ',') p++;
                }
                if (*p == '}') p++;
            } else {
                skip_value(&p);
            }
            if (rf_err != TN_OK) {
                free(req->json_schema);
                req->json_schema = before;
                return rf_err;
            }
            /* type json_schema with no json_schema object, or the other way
             * round: the schema is only honoured with its type. */
            if (rf_schema && !rf_has_schema)
                invalid(req, "response_format", "response_format json_schema needs a json_schema object");
            if ((rf_schema || jo) && ++req->n_constraints > 1)
                invalid(req, "response_format",
                        "only one structured output constraint (response_format, "
                        "structured_outputs or a guided_* field) may be given");
            /* The schema is honoured only with its type; otherwise the one
             * set aside stays. */
            if (rf_schema) {
                if (!req->json_schema) req->json_schema = strdup("{}");
                free(before);
                req->constraint_param = "response_format";
            } else {
                free(req->json_schema);
                req->json_schema = before;
            }
        } else {
            skip_value(&p);
        }

        skip_ws(&p);
        if (*p == ',') { p++; }
    }
    return TN_OK;
}

/* ── Generic top-level field access (api/json_fields.h) ──────────────────── */

/* Positions *p at the value of top-level `key`. Returns 1 if found. */
static int find_top_level(const char *json_body, const char *key, const char **p) {
    if (!json_body || !key) return 0;
    const char *q = json_body;
    skip_ws(&q);
    if (*q != '{') return 0;
    q++;
    while (*q && *q != '}') {
        skip_ws(&q);
        if (*q == '}') break;
        char k[128];
        if (!parse_string(&q, k, sizeof(k))) return 0;
        if (!expect_char(&q, ':')) return 0;
        skip_ws(&q);
        if (strcmp(k, key) == 0) { *p = q; return 1; }
        skip_value(&q);
        skip_ws(&q);
        if (*q == ',') q++;
    }
    return 0;
}

char *json_field_string(const char *json_body, const char *key) {
    const char *p;
    if (!find_top_level(json_body, key, &p) || *p != '"') return NULL;
    return parse_string_heap(&p);
}

int json_field_number(const char *json_body, const char *key, double *out) {
    const char *p;
    if (!find_top_level(json_body, key, &p)) return 0;
    if (!(*p == '-' || isdigit((unsigned char)*p))) return 0;
    *out = parse_number(&p);
    return 1;
}

int json_field_bool(const char *json_body, const char *key, int *out) {
    const char *p;
    if (!find_top_level(json_body, key, &p)) return 0;
    int b = parse_bool(&p);
    if (b < 0) return 0;
    *out = b;
    return 1;
}

char *json_field_number_text(const char *json_body, const char *key) {
    const char *p;
    if (!find_top_level(json_body, key, &p)) return NULL;
    if (!(*p == '-' || isdigit((unsigned char)*p))) return NULL;
    const char *start = p;
    while (*p && (isdigit((unsigned char)*p) || strchr("+-.eE", *p))) p++;
    size_t n = (size_t)(p - start);
    char *out = (char *)malloc(n + 1);
    if (!out) return NULL;
    memcpy(out, start, n);
    out[n] = '\0';
    return out;
}

int json_field_string_list(const char *json_body, const char *key, char **out, int max) {
    const char *p;
    if (!find_top_level(json_body, key, &p) || !expect_char(&p, '[')) return -1;
    int n = 0;
    skip_ws(&p);
    while (*p && *p != ']') {
        char *s = (*p == '"') ? parse_string_heap(&p) : NULL;
        if (!s || n >= max) {
            free(s);
            while (n > 0) free(out[--n]);
            return -1;
        }
        out[n++] = s;
        skip_ws(&p);
        if (*p == ',') { p++; skip_ws(&p); }
    }
    if (*p != ']') { while (n > 0) free(out[--n]); return -1; }
    return n;
}

/* One [id, ...] at *p into a heap array. Returns the count (>= 0) or -1. */
static int parse_id_array(const char **p, int **out) {
    *out = NULL;
    if (!expect_char(p, '[')) return -1;
    int n = 0, cap = 0;
    skip_ws(p);
    while (**p && **p != ']') {
        int id;
        if (!parse_token_id(p, &id)) { free(*out); *out = NULL; return -1; }
        if (n == cap) {
            cap = cap ? cap * 2 : 64;
            int *nv = (int *)realloc(*out, (size_t)cap * sizeof(int));
            if (!nv) { free(*out); *out = NULL; return -1; }
            *out = nv;
        }
        (*out)[n++] = id;
        skip_ws(p);
        if (**p == ',') { (*p)++; skip_ws(p); }
        else if (**p != ']') { free(*out); *out = NULL; return -1; }
    }
    if (!expect_char(p, ']')) { free(*out); *out = NULL; return -1; }
    return n;
}

int json_field_token_prompts(const char *json_body, const char *key, int **ids, int *lens, int max) {
    const char *p;
    if (!find_top_level(json_body, key, &p) || *p != '[') return 0;
    const char *q = p + 1;
    skip_ws(&q);
    if (*q != '[' && !isdigit((unsigned char)*q) && *q != '-') return 0;   /* strings, or [] */
    if (*q != '[') {                                                       /* one prompt */
        if (max < 1) return -2;
        lens[0] = parse_id_array(&p, &ids[0]);
        return lens[0] < 0 ? -1 : 1;
    }
    p++;
    int n = 0;
    skip_ws(&p);
    while (*p && *p != ']') {
        if (n >= max) { while (n > 0) free(ids[--n]); return -2; }
        lens[n] = parse_id_array(&p, &ids[n]);
        if (lens[n] < 0) { while (n > 0) free(ids[--n]); return -1; }
        n++;
        skip_ws(&p);
        if (*p == ',') { p++; skip_ws(&p); }
        else if (*p != ']') { while (n > 0) free(ids[--n]); return -1; }
    }
    if (*p != ']') { while (n > 0) free(ids[--n]); return -1; }
    return n;
}

int json_field_int_list(const char *json_body, const char *key, long long *out, int max) {
    const char *p;
    if (!find_top_level(json_body, key, &p) || !expect_char(&p, '[')) return -1;
    int n = 0;
    skip_ws(&p);
    while (*p && *p != ']') {
        char *end = NULL;
        long long v = strtoll(p, &end, 10);
        if (!end || end == p || *end == '.' || *end == 'e' || *end == 'E') return -1;
        if (n >= max) return -2;
        out[n++] = v;
        p = end;
        skip_ws(&p);
        if (*p == ',') { p++; skip_ws(&p); }
        else if (*p != ']') return -1;
    }
    return *p == ']' ? n : -1;
}
