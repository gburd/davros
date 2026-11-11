#ifndef TN_TOKENIZER_INDEX_H
#define TN_TOKENIZER_INDEX_H

/*
 * tokenizer_index.h — lookup tables built once at GGUF load: token text -> id
 * and (left, right) -> BPE merge rank, both open-addressing hash maps. The
 * encoders (tokenizer_encode.c) query them with byte ranges, so no NUL-copy
 * or strcmp chain runs per lookup. Internal to src/tokenizer/.
 */

#include "tokenizer/tokenizer.h"
#include <stddef.h>
#include <stdint.h>

struct TnTokTables {
    uint32_t *tok_slot;     /* token id + 1 per slot, 0 = empty */
    uint32_t *tok_len;      /* byte length of each vocab entry */
    size_t    tok_mask;     /* slot count - 1 (power of two) */
    uint64_t *merge_key;    /* (left id + 1) << 32 | (right id + 1), 0 = empty */
    int32_t  *merge_rank;
    int32_t  *merge_result; /* id of left+right, -1 if not a vocab entry */
    size_t    merge_mask;
    int       merge_partial;/* some merge's result is no vocab entry */
    int       newline_whole;/* PRETOK_F_GEMMA4: a run of newlines that is a token is kept whole */
    int       byte_ids[256];/* per raw byte: GPT-2 mapped-char token (byte-encoded BPE)
                               or <0xHH> token (SentencePiece styles); -1 if none */
    /* Special tokens bucketed by first byte, longest first within a bucket:
     * spec_idx[spec_start[b] .. spec_start[b+1]) index t->special_tokens. */
    int      *spec_idx;
    uint32_t *spec_len;     /* byte length per special_tokens entry */
    unsigned char *spec_rstrip; /* 1 = whitespace after this special is dropped (llama.cpp RSTRIP) */
    int       spec_start[257];
};

/* Builds the token map; vocab entries must be set. Returns TN_OK or TN_ERR_OOM. */
TernaryError tn_tables_build_tokens(Tokenizer *t);

/* Byte-token ids (byte_ids) for the tokenizer's vocab type: the raw
 * one-byte entry (byte-level BPE, as llama.cpp's fallback) or <0xHH>
 * (SentencePiece styles; SPM then the raw byte, as byte_to_token). */
void tn_tables_build_bytes(Tokenizer *t);

/* Buckets t->special_tokens by first byte. Returns TN_OK or TN_ERR_OOM. */
TernaryError tn_tables_build_specials(Tokenizer *t);

/* Adds BPE merges from a GGUF string array ("left right" each, as
 * llama.cpp splits it: at the first space after the first byte). Pairs whose
 * halves are not vocab entries are skipped (they could never apply). */
TernaryError tn_tables_build_merges(Tokenizer *t, const void *merges, uint64_t n);

/* Id of the vocab entry whose text is exactly s[0..len), or -1. When several
 * entries share a text, the highest id wins, as llama.cpp's token_to_id. */
int tn_token_lookup(const struct TnTokTables *tb, const Tokenizer *t, const char *s, size_t len);

/* Rank of the merge (left, right) and the id of its result, or -1. */
int tn_merge_rank(const struct TnTokTables *tb, int left, int right, int *result);

void tn_tables_free(struct TnTokTables *tb);

#endif /* TN_TOKENIZER_INDEX_H */
