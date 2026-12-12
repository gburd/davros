#ifndef TN_JSON_VALUE_H
#define TN_JSON_VALUE_H

/*
 * api/json_value — a JSON document as a tree (2026-11-16).
 *
 * For the parts of a request that are themselves JSON documents to walk:
 * a response_format schema, tool definitions, a model's tool-call arguments.
 * RFC 8259, strictly: one value, nothing after it but whitespace; numbers
 * in JSON's own syntax (kept as their literal text, so a value is written
 * back exactly as sent); strings decoded to UTF-8 (\u escapes and surrogate
 * pairs; a lone surrogate becomes U+FFFD). Nesting is limited to
 * JSON_VALUE_MAX_DEPTH. Object members keep their order; a key that holds a
 * NUL byte is refused.
 */

#include <stddef.h>

#define JSON_VALUE_MAX_DEPTH 128

typedef enum { JV_NULL = 0, JV_BOOL, JV_NUM, JV_STR, JV_ARR, JV_OBJ } JvType;

typedef struct JsonValue {
    JvType            type;
    int               b;      /* JV_BOOL */
    char             *s;      /* JV_STR: the bytes (NUL-terminated, may hold NUL); JV_NUM: the literal */
    size_t            len;    /* bytes at s */
    int               n;      /* JV_ARR / JV_OBJ: entries */
    char            **keys;   /* JV_OBJ: n keys */
    struct JsonValue *v;      /* JV_ARR / JV_OBJ: n values */
} JsonValue;

/* Parses text[0..len). Returns the tree (free with json_value_free), or NULL
 * with a reason ("at byte N: ...") in err when err_size > 0. With end
 * non-NULL, text after the value is allowed and *end is set past it (and
 * past the whitespace that follows). */
JsonValue *json_value_parse(const char *text, size_t len, const char **end, char *err, size_t err_size);
void json_value_free(JsonValue *v);

/* Duplicate keys of every object in v (v and the objects nested in it)
 * collapse into one member at the first one's position holding the last
 * one's value, as nlohmann's ordered_json builds an object (llama.cpp's
 * request parser). */
void json_value_keep_last(JsonValue *v);

/* Member `key` of an object, or NULL (also when v is not an object). */
const JsonValue *json_value_get(const JsonValue *v, const char *key);

/* 1 when v is a string equal to s. */
int json_value_is_str(const JsonValue *v, const char *s);

/* Finds the first key or string in v whose bytes are not UTF-8 (RFC 3629:
 * no overlong forms, surrogates, or code points above U+10FFFF). Returns 1
 * and writes its path from v ("/properties/a\x91", "/enum/2"; a byte
 * that is not UTF-8 shown as \xHH) into path (path_size > 0), or 0 when
 * every one is. The
 * parser keeps a raw string's bytes as sent, so a caller that copies them
 * into a grammar refuses here and names what the client sent. */
int json_value_bad_utf8(const JsonValue *v, char *path, size_t path_size);

/* The value as compact JSON text (no spaces; numbers as sent; non-ASCII
 * unescaped), heap; NULL out of memory. */
char *json_value_dump(const JsonValue *v);

/* The same with Python json.dumps' default separators (", " and ": "), the
 * form a model card's prompt shows tools in. */
char *json_value_dump_spaced(const JsonValue *v);

#endif /* TN_JSON_VALUE_H */
