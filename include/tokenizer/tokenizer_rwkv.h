#ifndef TN_TOKENIZER_RWKV_H
#define TN_TOKENIZER_RWKV_H

/*
 * tokenizer_rwkv.h — the RWKV "world" tokenizer of GGUF model "rwkv"
 * (RWKV-6 and RWKV-7 files), as llama.cpp's llm_tokenizer_rwkv
 * (src/llama-vocab.cpp). Internal to src/tokenizer/.
 *
 * Each vocab entry is an escaped byte string: "\t", "\n", "\r", "\xHH" and
 * "\c" (any other character c) stand for one byte, every other character
 * for itself. Encoding walks a byte trie of the unescaped entries and
 * takes the longest match at each position; a byte that starts no entry
 * becomes t->unk_token_id (none in the published vocabularies, which hold
 * every byte). Decoding returns an entry's unescaped bytes.
 */

#include "core/error.h"
#include "tokenizer/tokenizer.h"
#include <stddef.h>

struct TnRwkv;

/* Builds t->rwkv from t->vocab (t->vocab_size entries). Returns TN_OK or
 * TN_ERR_OOM. */
TernaryError tn_rwkv_build(Tokenizer *t);

/* Encodes text[0..len) (no special tokens in it) into ids, at most room of
 * them; *overflow is set when more were produced. Returns the count
 * written. */
int tn_rwkv_encode(const Tokenizer *t, const char *text, size_t len, int *ids, int room,
                   int *overflow);

/* The unescaped bytes of token id (*len of them, not NUL-terminated), or
 * NULL for an id out of range. */
const char *tn_rwkv_piece(const Tokenizer *t, int id, size_t *len);

void tn_rwkv_free(struct TnRwkv *r);

#endif /* TN_TOKENIZER_RWKV_H */
