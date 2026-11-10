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

#endif /* TN_UNICODE_H */
