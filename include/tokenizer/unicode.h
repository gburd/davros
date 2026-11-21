#ifndef TN_UNICODE_H
#define TN_UNICODE_H

/*
 * unicode.h — code-point classification for the tokenizers, with the same
 * tables and UTF-8 rules as llama.cpp (src/unicode.cpp, unicode-data.cpp), so
 * pre-tokenizer splits and WordPiece normalization agree with it exactly.
 * Tables: src/tokenizer/unicode_tables.inc, from tools/gen_unicode_tables.py.
 */

#include <stddef.h>
#include <stdint.h>

/* Category flags (one per code point) plus the White_Space bit. */
enum {
    TN_UNI_UNDEFINED  = 0x001,   /* Cn */
    TN_UNI_NUMBER     = 0x002,   /* \p{N} */
    TN_UNI_LETTER     = 0x004,   /* \p{L} */
    TN_UNI_SEPARATOR  = 0x008,   /* \p{Z} */
    TN_UNI_MARK       = 0x010,   /* \p{M} */
    TN_UNI_PUNCT      = 0x020,   /* \p{P} */
    TN_UNI_SYMBOL     = 0x040,   /* \p{S} */
    TN_UNI_CONTROL    = 0x080,   /* \p{C} */
    TN_UNI_WHITESPACE = 0x100    /* \s */
};

#define TN_UNI_REPLACEMENT 0xFFFDu

/* Flags of a code point; 0 for values above U+10FFFF. */
unsigned tn_uni_flags(uint32_t cp);

/* Simple lowercase mapping (UnicodeData field 13), as llama.cpp's
 * unicode_tolower(). */
uint32_t tn_uni_tolower(uint32_t cp);

/* First code point of the canonical decomposition, as llama.cpp's
 * unicode_cpts_normalize_nfd() (used to strip accents). */
uint32_t tn_uni_nfd_first(uint32_t cp);

/* Decodes the code point at s[0..len) (len > 0) and stores its byte length
 * in *adv. Malformed, overlong or out-of-range sequences give U+FFFD with
 * *adv = 1, as llama.cpp's unicode_cpts_from_utf8(). */
uint32_t tn_utf8_decode(const char *s, size_t len, size_t *adv);

/* Encodes cp as UTF-8 into out (4 bytes); returns the length (0 if invalid). */
int tn_utf8_encode(uint32_t cp, char *out);

/* Byte length of the UTF-8 sequence a lead byte announces (1-4), from its
 * high nibble only, as llama.cpp's unicode_len_utf8(). */
size_t tn_utf8_len(unsigned char lead);

/* Decodes the character at s[0..n) (n > 0) into *cp and returns its byte
 * length. A malformed sequence gives U+FFFD and spans its lead byte plus the
 * continuation bytes that lead announced (Python's errors="replace" for a
 * cut-off character). */
size_t tn_utf8_next(const char *s, size_t n, uint32_t *cp);

/* Copies s[0..n) to out with every malformed sequence replaced by U+FFFD
 * (tn_utf8_next), NUL-terminates it and returns its length. NB: out needs
 * room for 3 * n + 1 bytes. */
size_t tn_utf8_sanitize(const char *s, size_t n, char *out);

/* Length (0-3) of the incomplete character that ends s[0..n): a lead byte
 * C2..F4 followed by fewer continuation bytes than it announces, which the
 * next bytes may complete. 0 when s ends on a whole or malformed one. */
size_t tn_utf8_partial_tail(const char *s, size_t n);

/* Incremental detokenization: byte-level BPE tokens can end inside a
 * character, so text streamed token by token holds back an incomplete
 * trailing character until the next token completes it (llama.cpp's
 * validate_utf8, vLLM's incremental detokenizer). Zero-initialize. */
typedef struct {
    char   b[4];   /* the held bytes of one incomplete character */
    size_t n;
} TnUtf8Hold;

/* Writes to out the valid UTF-8 that the held bytes plus s[0..n) give, with
 * an incomplete trailing character held back for the next call and every
 * malformed sequence replaced by U+FFFD; final (the end of the text) flushes
 * the held bytes, an incomplete character becoming U+FFFD. Returns the
 * length written (0 when everything is held). NB: out needs room for
 * 3 * (n + 4) + 1 bytes. */
size_t tn_utf8_hold_feed(TnUtf8Hold *h, const char *s, size_t n, int final, char *out);

typedef int (*TnUtf8EmitFn)(const char *text, void *userdata);

/* tn_utf8_hold_feed() on the string s (NULL: empty), then emit(text, ud)
 * when it gave any text. Returns emit's verdict, 0 when nothing went out,
 * or 1 out of memory. */
int tn_utf8_hold_emit(TnUtf8Hold *h, const char *s, int final, TnUtf8EmitFn emit, void *ud);

#endif /* TN_UNICODE_H */
