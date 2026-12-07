#ifndef TN_PRETOKENIZE_H
#define TN_PRETOKENIZE_H

/*
 * pretokenize.h — BPE pre-tokenization (the regex split that runs before byte
 * pair merges), selected by the GGUF key tokenizer.ggml.pre exactly as
 * llama.cpp's llama-vocab.cpp does. Without it, BPE merges across word,
 * digit and punctuation boundaries the model never saw in training (e.g.
 * "?\n\n" as one token where llama.cpp — and the model's training data —
 * have "?", "\n", "\n"), shifting outputs away from the reference engine.
 *
 * The GPT-2 / Llama-3 / Qwen2 / Qwen3.5 / newline splitters are ports of
 * llama.cpp's hand-written ones (unicode.cpp unicode_regex_split_custom_*);
 * the other patterns of each pipeline (digits, punctuation runs, DeepSeek's
 * explicit ranges) are matched the way llama.cpp's std::regex fallback
 * matches them. Character classes come from the same Unicode tables as
 * llama.cpp (tokenizer/unicode.h).
 */

#include <stddef.h>

typedef enum {
    PRETOK_NONE = 0,       /* no split (SentencePiece models, legacy .bin tokenizers) */
    PRETOK_DEFAULT,        /* GGUF without tokenizer.ggml.pre (llama.cpp "default") */
    PRETOK_GPT2,           /* "gpt2", "olmo", "mpt", ... */
    PRETOK_LLAMA3,         /* "llama3", "llama-bpe", "smaug-bpe", "falcon3", ... */
    PRETOK_QWEN2,          /* "qwen2", "stablelm2", "hunyuan" */
    PRETOK_SMOLLM,         /* "smollm", "starcoder", "refact", "command-r", ... */
    PRETOK_QWEN35,         /* "qwen35": Qwen2 with combining marks in letter runs */
    PRETOK_FALCON,         /* "falcon" */
    PRETOK_DEEPSEEK_LLM,   /* "deepseek-llm" */
    PRETOK_DEEPSEEK_CODER, /* "deepseek-coder" */
    PRETOK_NEWLINES,       /* "gemma4", "sarvam-moe": [^\n]+|[\n]+ only */
    PRETOK_TEKKEN,         /* "tekken", "pixtral": case-aware letter runs, single digits */
    PRETOK_GPT4O,          /* "gpt-4o", "llama4": TEKKEN with contractions, 1-3 digit runs */
    PRETOK_DEEPSEEK_V3,    /* "deepseek-v3" (DeepSeek-V3/R1): 1-3 digits, CJK and kana runs */
    PRETOK_KIMI_K2         /* "kimi-k2": Han runs apart from other letters */
} PretokType;

/* Per-name options llama.cpp sets alongside the pre-tokenizer type. */
enum {
    PRETOK_F_IGNORE_MERGES = 1, /* a pre-token that is a vocab entry is emitted whole */
    PRETOK_F_ADD_BOS       = 2, /* default add_bos_token when the GGUF has none */
    PRETOK_F_SPM_STYLE     = 4, /* spaces -> U+2581, raw UTF-8 pieces, <0xHH> bytes */
    PRETOK_F_UNKNOWN       = 8, /* name not known to davros: DEFAULT used */
    PRETOK_F_APPROX        = 16,/* known name, pipeline only approximated */
    PRETOK_F_GEMMA4        = 32,/* llama.cpp GEMMA4 quirks: newline runs whole, BOS forced on */
    PRETOK_F_PREPEND       = 64 /* a U+2581 before each text fragment (an HF Prepend normalizer) */
};

/* tokenizer.ggml.pre value (NULL or "" = key absent) -> type and PRETOK_F_*
 * options (flags may be NULL). Unknown names give DEFAULT with
 * PRETOK_F_UNKNOWN set; the caller logs it. */
PretokType pretok_lookup(const char *pre, int *flags);
PretokType pretok_type_from_name(const char *pre);
const char *pretok_type_name(PretokType t);

/* Split text[0..len) into fragments. Writes up to max_frags (start, length)
 * byte pairs into starts/lens and returns the fragment count, or -1 when
 * max_frags is too small. Fragments cover the input exactly, in order, and
 * never split a UTF-8 sequence. */
int pretokenize(PretokType type, const char *text, size_t len,
                size_t *starts, size_t *lens, int max_frags);

#endif /* TN_PRETOKENIZE_H */
