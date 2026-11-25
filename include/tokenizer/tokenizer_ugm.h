#ifndef TN_TOKENIZER_UGM_H
#define TN_TOKENIZER_UGM_H

/*
 * tokenizer_ugm.h — the SentencePiece Unigram tokenizer of GGUF model "t5"
 * (XLM-RoBERTa: bge-m3, bge-reranker-v2-m3; T5), as llama.cpp 7d7f028's
 * llm_tokenizer_ugm (src/llama-vocab.cpp). Internal to src/tokenizer/.
 *
 * Encoding one plain-text fragment: normalize it (the precompiled charsmap's
 * longest-prefix replacements, spaces to U+2581 with a prefix before each
 * word and runs merged when the GGUF says so), then the Viterbi best
 * segmentation over the vocabulary's NORMAL, USER_DEFINED and UNUSED pieces
 * by summed log-probability; a code point no
 * piece covers is <unk> at the lowest normal score minus 10, and adjacent
 * <unk>s merge into one. llama.cpp's Unigram has no byte fallback, so none
 * is done here either.
 */

#include "core/error.h"
#include "core/gguf_reader.h"
#include "tokenizer/tokenizer.h"
#include <stddef.h>

struct TnUgm;

/* Builds t->ugm from the GGUF metadata (the token types, the charsmap, the
 * whitespace options); t->vocab, t->vocab_scores and t->vocab_size must be
 * set, and t->unk_token_id a token. TN_ERR_INVALID_ARGS for a malformed
 * charsmap or no <unk>, TN_ERR_UNSUPPORTED for
 * a normalizer davros does not implement (NFC), TN_ERR_OOM. */
TernaryError tn_ugm_build(Tokenizer *t, const GGUFHeader *hdr);

/* Encodes text[0..len) (no special tokens in it) into ids, at most room of
 * them; *overflow is set when more were produced. Returns the count written,
 * or -1 when out of memory or the charsmap points outside itself. */
int tn_ugm_encode(const Tokenizer *t, const char *text, size_t len, int *ids, int room, int *overflow);

void tn_ugm_free(struct TnUgm *u);

#endif /* TN_TOKENIZER_UGM_H */
