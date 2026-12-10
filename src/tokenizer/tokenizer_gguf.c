/*
 * tokenizer_gguf.c — Universal GGUF Tokenizer Loader (Phase 34.5)
 *
 * Reads tokenizer vocab, scores, and merge rules directly from the GGUF model
 * file's metadata arrays. Eliminates dependency on an external .bin file.
 *
 * Supported tokenizer types (auto-detected from tokenizer.ggml.model):
 *   "gpt2"   → BPE: merges array gives rank ordering (lower index = higher priority)
 *   "gemma4" → BPE over raw UTF-8, spaces as U+2581, <0xHH> byte tokens
 *   "llama"  → SPM: scores array gives log-prob weights
 *   "bert"   → WPM: greedy longest match, BERT normalization
 *   "t5"     → UGM: Viterbi over piece scores (tokenizer_ugm.c)
 *   "rwkv"   → escaped byte strings, greedy longest match (tokenizer_rwkv.c)
 *   others   → refused
 *
 * BPE merges go into a (left, right) -> rank table (tokenizer_index.c); the
 * encoders in tokenizer_encode.c follow llama.cpp's llama-vocab.cpp.
 *
 * GGUF string array format:
 *   Each element: [len: uint64_t][bytes: char[len]]   (no NUL in file)
 *
 * GGUF float32 array format:
 *   Packed float32 values — direct pointer cast after verifying elem_type.
 */

#include "tokenizer/tokenizer_gguf.h"
#include "tokenizer/pretokenize.h"
#include "tokenizer/tokenizer_index.h"
#include "tokenizer/tokenizer_ugm.h"
#include "tokenizer/tokenizer_rwkv.h"
#include "core/gguf_reader.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

/* ── Internal sort (duplicated from tokenizer_load.c for independence) ──── */

static void swap_int_g(int *a, int *b) { int t = *a; *a = *b; *b = t; }

static void vocab_isort(int *arr, int n, char **vocab) {
    for (int i = 1; i < n; i++) {
        int key = arr[i], j = i - 1;
        while (j >= 0 && strcmp(vocab[arr[j]], vocab[key]) > 0) {
            arr[j + 1] = arr[j]; j--;
        }
        arr[j + 1] = key;
    }
}

static void vocab_qsort(int *arr, int n, char **vocab) {
    while (n > 16) {
        int mid = n / 2;
        if (strcmp(vocab[arr[0]], vocab[arr[mid]])   > 0) swap_int_g(&arr[0], &arr[mid]);
        if (strcmp(vocab[arr[0]], vocab[arr[n-1]])   > 0) swap_int_g(&arr[0], &arr[n-1]);
        if (strcmp(vocab[arr[mid]], vocab[arr[n-1]]) > 0) swap_int_g(&arr[mid], &arr[n-1]);
        swap_int_g(&arr[mid], &arr[n-2]);
        int pivot = arr[n-2], i = 0, j = n-2;
        for (;;) {
            while (strcmp(vocab[arr[++i]], vocab[pivot]) < 0) {}
            while (strcmp(vocab[arr[--j]], vocab[pivot]) > 0) {}
            if (i >= j) break;
            swap_int_g(&arr[i], &arr[j]);
        }
        swap_int_g(&arr[i], &arr[n-2]);
        if (i < n - i - 1) { vocab_qsort(arr, i, vocab); arr += i+1; n -= i+1; }
        else                { vocab_qsort(arr+i+1, n-i-1, vocab); n = i; }
    }
    vocab_isort(arr, n, vocab);
}

static void build_sorted(Tokenizer *t) {
    for (int i = 0; i < t->vocab_size; i++) t->sorted_vocab_indices[i] = i;
    vocab_qsort(t->sorted_vocab_indices, t->vocab_size, t->vocab);
    t->sorted = 1;
}

/* ── String array walker ────────────────────────────────────────────────── */

/* Walk a GGUF string array at `data`, advancing *cursor past element `idx`.
 * Returns the idx-th string as a malloc'd NUL-terminated copy.
 * Elements must be read sequentially (cursor-style) for O(n) total cost. */
typedef struct {
    const uint8_t *p;     /* current cursor position within mmap */
    uint64_t       count; /* total elements */
    uint64_t       cur;   /* current index */
} StrArrayCursor;

static void str_cursor_init(StrArrayCursor *c, const void *data, uint64_t count) {
    c->p = (const uint8_t *)data;
    c->count = count;
    c->cur = 0;
}

/* Advance cursor by one string element, returning it as a heap-allocated copy. */
static char *str_cursor_next(StrArrayCursor *c) {
    if (c->cur >= c->count) return NULL;
    uint64_t slen;
    memcpy(&slen, c->p, 8);
    c->p += 8;
    char *s = (char *)malloc(slen + 1);
    if (s) {
        memcpy(s, c->p, slen);
        s[slen] = '\0';
    }
    c->p += slen;
    c->cur++;
    return s;
}

/* The model card's chat template for BitNet b1.58 2B-4T (the HF repo's
 * tokenizer_config.json, the same text as docs/templates/bitnet-b1.58.jinja;
 * test_tokenizer_types checks that the two stay equal). */
static const char BITNET_CHAT_TEMPLATE[] =
    "{%- for message in messages -%}\n"
    "{%- if loop.first -%}{{ bos_token }}{%- endif -%}\n"
    "{%- if message['role'] == 'system' -%}{{ 'System: ' + message['content'] | trim"
    " + '<|eot_id|>' }}\n"
    "{%- elif message['role'] == 'user' -%}{{ 'User: ' + message['content'] | trim"
    " + '<|eot_id|>' }}\n"
    "{%- elif message['role'] == 'assistant' -%}{{ 'Assistant: '"
    " + message['content'] | trim + '<|eot_id|>' }}\n"
    "{%- endif -%}\n"
    "{%- endfor -%}\n"
    "{%- if add_generation_prompt -%}{{ 'Assistant: ' }}{%- endif -%}\n";

/* Replaces a GGUF chat template known to be broken with a working one.
 *
 * The official BitNet b1.58 2B-4T GGUF's template writes eos_token right
 * after the generation prompt "BITNETAssistant: ", so the model starts a new
 * document: its first token is BOS, which ends the turn, and every chat answer
 * comes back empty. bitnet.cpp's built-in "bitnet" format and transformers
 * (the HF repo's template) both write "User: ...<|eot_id|>Assistant: "
 * instead; use that. An explicit --chat-template-file still wins, since it
 * replaces t->chat_template after this loader runs. */
static void replace_broken_template(Tokenizer *t) {
    if (!t->chat_template || !strstr(t->chat_template, "BITNETAssistant: ' + eos_token"))
        return;
    char *fixed = strdup(BITNET_CHAT_TEMPLATE);
    if (!fixed) return;
    free(t->chat_template);
    t->chat_template = fixed;
    fprintf(stderr, "[gguf-tok] the GGUF's BitNet chat template ends the prompt with "
            "eos_token; using the model card's template instead\n");
}

/* ── Main loader ─────────────────────────────────────────────────────────── */

TernaryError tokenizer_load_from_gguf(Tokenizer *t, const GGUFHeader *hdr) {
    /* 1. Detect tokenizer type */
    /* Copied: gguf_meta_str() returns a shared static buffer that the next
     * call (e.g. tokenizer.ggml.pre below) overwrites. */
    char tok_model_buf[32];
    const char *tok_model_meta = gguf_meta_str(hdr, "tokenizer.ggml.model");
    snprintf(tok_model_buf, sizeof(tok_model_buf), "%s", tok_model_meta ? tok_model_meta : "llama");
    const char *tok_model = tok_model_buf; /* "llama" = safe default */

    /* llama.cpp llama_vocab::impl::load: "gemma4" is BPE over raw UTF-8 with
     * spaces as U+2581 (2026-11-10: davros took it for SentencePiece). */
    int is_bpe = (strcmp(tok_model, "gpt2") == 0 || strcmp(tok_model, "gemma4") == 0);
    int is_spm = (!is_bpe);  /* SPM, WPM, UGM, RWKV — all use scores array */
    if (is_bpe)                                t->vocab_type = TN_VOCAB_BPE;
    else if (strcmp(tok_model, "bert") == 0)   t->vocab_type = TN_VOCAB_WPM;
    else if (strcmp(tok_model, "llama") == 0)  t->vocab_type = TN_VOCAB_SPM;
    else if (strcmp(tok_model, "t5") == 0)     t->vocab_type = TN_VOCAB_UGM;
    else if (strcmp(tok_model, "rwkv") == 0)   t->vocab_type = TN_VOCAB_RWKV;
    else {
        /* rwkv, plamo2, ...: another algorithm would give other ids. */
        fprintf(stderr, "[gguf-tok] ERROR: tokenizer '%s' is not supported\n", tok_model);
        return TN_ERR_UNSUPPORTED;
    }
    t->unk_token_id = -1;

    /* Gemma 1 GGUFs converted before mid-2024 (ggml-org's, bartowski's and
     * lmstudio's gemma-1.1-2b-it among them) carry no add_space_prefix and
     * type <start_of_turn> and <end_of_turn> NORMAL, so the turn markers
     * encode as text and every text gets a leading U+2581. transformers'
     * tokenizer for the same model has no dummy prefix and both markers
     * special, and llama.cpp's converter now writes add_space_prefix false and
     * the markers CONTROL (conversion/gemma.py, base.py); read the old files
     * as it writes them now. */
    const char *arch = gguf_meta_str(hdr, "general.architecture");
    const int gemma1 = arch && strcmp(arch, "gemma") == 0;

    /* 2. Load vocab tokens array */
    GGUFValType elem_type = GGUF_VAL_STRING;
    const void *tokens_data = gguf_meta_array_data(hdr, "tokenizer.ggml.tokens", &elem_type);
    uint64_t    vocab_count = gguf_meta_array_count(hdr, "tokenizer.ggml.tokens");

    if (!tokens_data || vocab_count == 0) {
        fprintf(stderr, "[gguf-tok] ERROR: no tokenizer.ggml.tokens array found in GGUF\n");
        return TN_ERR_INVALID_ARGS;
    }
    if (elem_type != GGUF_VAL_STRING) {
        fprintf(stderr, "[gguf-tok] ERROR: tokenizer.ggml.tokens is not a string array\n");
        return TN_ERR_INVALID_ARGS;
    }

    t->vocab_size = (int)vocab_count;
    t->vocab      = (char **)calloc((size_t)vocab_count, sizeof(char *));
    t->vocab_scores       = (float *)calloc((size_t)vocab_count, sizeof(float));
    t->sorted_vocab_indices = (int *)calloc((size_t)vocab_count, sizeof(int));

    if (!t->vocab || !t->vocab_scores || !t->sorted_vocab_indices) {
        tokenizer_free(t);
        return TN_ERR_OOM;
    }

    /* Walk the string array sequentially with a cursor for O(n) total */
    StrArrayCursor sc;
    str_cursor_init(&sc, tokens_data, vocab_count);
    t->max_token_len = 0;
    for (uint64_t i = 0; i < vocab_count; i++) {
        char *s = str_cursor_next(&sc);
        if (!s) {
            /* OOM or truncated array — fail gracefully */
            tokenizer_free(t);
            return TN_ERR_OOM;
        }
        t->vocab[i] = s;
        int slen = (int)strlen(s);
        if (slen > t->max_token_len) t->max_token_len = slen;
    }

    /* 3a. SPM path: read scores array */
    if (is_spm) {
        GGUFValType stype = GGUF_VAL_FLOAT32;
        const void *scores_data = gguf_meta_array_data(hdr, "tokenizer.ggml.scores", &stype);
        uint64_t    scores_count = gguf_meta_array_count(hdr, "tokenizer.ggml.scores");

        if (scores_data && stype == GGUF_VAL_FLOAT32 && scores_count == vocab_count) {
            /* Packed float32 in mmap, but NOT necessarily 4-byte aligned —
             * GGUF packs metadata byte-tight with no padding, so this
             * array's start offset depends on whatever preceded it in the
             * file. A raw `((const float *)scores_data)[i]` is an unaligned
             * load, undefined behavior in C (UBSan: "misaligned address...
             * requires 4 byte alignment") and a real crash risk on
             * strict-alignment targets. memcpy into a local is the same
             * fix gguf_reader.c's own read_u32/read_u64 already use for
             * header fields — copies out at whatever alignment, compiles to
             * a single unaligned-load instruction on x86/ARM. */
            const char *bytes = (const char *)scores_data;
            for (uint64_t i = 0; i < vocab_count; i++) {
                float sc;
                memcpy(&sc, bytes + i * sizeof(float), sizeof(float));
                t->vocab_scores[i] = sc;
            }
        } else if (scores_count > 0) {
            fprintf(stderr, "[gguf-tok] WARN: scores array type mismatch or wrong count "
                    "(%llu vs %llu vocab), using zeros\n",
                    (unsigned long long)scores_count, (unsigned long long)vocab_count);
            /* scores remain zero-initialized */
        }
        /* If no scores array: all zeros (valid for uniform-weight SPM or RWKV) */
    }

    /* Sorted index for binary-search encode and merge resolution below */
    build_sorted(t);
    /* Hash index for the encoders (tokenizer_index.c) */
    if (tn_tables_build_tokens(t) != TN_OK) { tokenizer_free(t); return TN_ERR_OOM; }

    /* 3b. BPE path: merge ranks into the (left, right) -> rank table. Until
     * 2026-11-10 ranks became vocab scores of the merged token (-rank) and
     * encoding merged by score, which is not llama.cpp's rule: a pair only
     * merges when that exact pair is a listed merge. */
    if (is_bpe) {
        GGUFValType mtype = GGUF_VAL_STRING;
        const void *merges_data = gguf_meta_array_data(hdr, "tokenizer.ggml.merges", &mtype);
        uint64_t    merges_count = gguf_meta_array_count(hdr, "tokenizer.ggml.merges");

        if (merges_data && mtype == GGUF_VAL_STRING && merges_count > 0) {
            if (tn_tables_build_merges(t, merges_data, merges_count) != TN_OK) {
                tokenizer_free(t);
                return TN_ERR_OOM;
            }
        } else {
            fprintf(stderr, "[gguf-tok] WARN: BPE tokenizer but no tokenizer.ggml.merges "
                    "array — text will encode as single characters\n");
        }
    }

    /* 5. Read chat template and special token metadata
     * Use gguf_meta_find + exact length copy to get the full string from the
     * model exactly as llama.cpp does — no reliance on NUL termination. */

    /* chat_template — copy exact bytes from the GGUF metadata string */
    {
        const GGUFMeta *m = gguf_meta_find(hdr, "tokenizer.chat_template");
        if (m && m->val_type == GGUF_VAL_STRING && m->val.string.len > 0) {
            /* string.str is already NUL-terminated (gguf_reader allocates it so),
             * but we use string.len to be explicit about the true length. */
            t->chat_template = (char *)malloc(m->val.string.len + 1);
            if (t->chat_template) {
                memcpy(t->chat_template, m->val.string.str, m->val.string.len);
                t->chat_template[m->val.string.len] = '\0';
            }
        }
        replace_broken_template(t);
        m = gguf_meta_find(hdr, "tokenizer.chat_template.tool_use");
        if (m && m->val_type == GGUF_VAL_STRING && m->val.string.len > 0) {
            t->chat_template_tool_use = (char *)malloc(m->val.string.len + 1);
            if (t->chat_template_tool_use) {
                memcpy(t->chat_template_tool_use, m->val.string.str, m->val.string.len);
                t->chat_template_tool_use[m->val.string.len] = '\0';
            }
        }
    }

    /* BOS / EOS token IDs — prefer tokenizer.ggml.*_token_id; fall back to
     * searching the vocab for the BOS/EOS token strings */
    t->bos_token_id = (int)gguf_meta_u32(hdr, "tokenizer.ggml.bos_token_id", (uint32_t)-1);
    t->eos_token_id = (int)gguf_meta_u32(hdr, "tokenizer.ggml.eos_token_id", (uint32_t)-1);

    /* add_bos_token boolean */
    {
        const GGUFMeta *abm = gguf_meta_find(hdr, "tokenizer.ggml.add_bos_token");
        if (abm && abm->val_type == GGUF_VAL_BOOL)
            t->add_bos_token = abm->val.boolean ? 1 : 0;
        else
            t->add_bos_token = -1; /* resolved below from the vocab type, as llama.cpp */
    }

    /* token_type array → dynamic special tokens list.
     * Tokens with type != 1 (NORMAL) are matched verbatim before BPE.
     * Types: 0=UNDEFINED, 1=NORMAL, 2=UNKNOWN, 3=CONTROL, 4=USER_DEFINED, 5=UNUSED, 6=BYTE */
    {
        GGUFValType tt_elem = GGUF_VAL_UINT32;
        const void *tt_data = gguf_meta_array_data(hdr, "tokenizer.ggml.token_type", &tt_elem);
        uint64_t tt_count   = gguf_meta_array_count(hdr, "tokenizer.ggml.token_type");

        if (tt_data && (tt_elem == GGUF_VAL_INT32 || tt_elem == GGUF_VAL_UINT32)) {
            /* Same unaligned-load hazard as the scores array above — GGUF's
             * byte-tight packing gives no alignment guarantee for this
             * array's start offset, so index via memcpy, not a raw
             * (const int32_t *) cast + subscript. */
            const char *tt_bytes = (const char *)tt_data;
            int cap = 128;
            t->special_tokens    = (char **)malloc((size_t)cap * sizeof(char *));
            t->special_token_ids = (int *)   malloc((size_t)cap * sizeof(int));
            t->special_is_control = (unsigned char *)malloc((size_t)cap);
            if (t->special_tokens && t->special_token_ids && t->special_is_control) {
                for (int i = 0; i < t->vocab_size && (uint64_t)i < tt_count; i++) {
                    int32_t ttype;
                    memcpy(&ttype, tt_bytes + (size_t)i * sizeof(int32_t), sizeof(int32_t));
                    if (gemma1 && ttype == 1 && t->vocab[i] &&
                        (strcmp(t->vocab[i], "<start_of_turn>") == 0 ||
                         strcmp(t->vocab[i], "<end_of_turn>") == 0))
                        ttype = 3;
                    /* Include: UNKNOWN(2), CONTROL(3), USER_DEFINED(4), as
                     * llama.cpp's special-token cache (<unk> in text is id 0
                     * for Llama 2). Exclude: NORMAL(1), BYTE(6), UNUSED(5). */
                    if ((ttype == 2 || ttype == 3 || ttype == 4) && t->vocab[i] && t->vocab[i][0]) {
                        if (t->n_special >= cap) {
                            /* Grow each array separately; on failure keep what
                             * was collected (2026-10-22: assigning realloc's
                             * result in place leaked the old arrays and left
                             * NULLs that tokenizer_free then walked). */
                            int ncap = cap * 2;
                            char **ns = (char **)realloc(t->special_tokens, (size_t)ncap * sizeof(char *));
                            if (ns) t->special_tokens = ns;
                            int *ni = ns ? (int *)realloc(t->special_token_ids, (size_t)ncap * sizeof(int)) : NULL;
                            if (ni) t->special_token_ids = ni;
                            unsigned char *nc = ni ? (unsigned char *)realloc(t->special_is_control, (size_t)ncap) : NULL;
                            if (nc) t->special_is_control = nc;
                            if (!nc) break;
                            cap = ncap;
                        }
                        char *dup = strdup(t->vocab[i]);
                        if (!dup) break;   /* match_special_token strlen()s every entry */
                        t->special_tokens[t->n_special]    = dup;
                        t->special_token_ids[t->n_special] = i;
                        /* UNKNOWN counts as control: llama.cpp leaves both
                         * unparsed in untrusted text (parse_special off) */
                        t->special_is_control[t->n_special] = (unsigned char)(ttype == 2 || ttype == 3);
                        t->n_special++;
                    }
                }
            }
        }
    }

    /* 6. Pre-tokenizer and per-type options, as llama.cpp's
     * llama_vocab::impl::load. tokenizer.ggml.pre absent means llama.cpp's
     * "default" pipeline; model "gemma4" implies pre "gemma4". */
    int pre_flags = 0;
    if (is_bpe) {
        char pre_buf[64];
        const char *pre = gguf_meta_str(hdr, "tokenizer.ggml.pre");
        snprintf(pre_buf, sizeof(pre_buf), "%s", strcmp(tok_model, "gemma4") == 0 ? "gemma4" : pre ? pre : "");
        t->pretok_type = (int)pretok_lookup(pre_buf, &pre_flags);
        if (pre_flags & PRETOK_F_UNKNOWN)
            fprintf(stderr, "[gguf-tok] WARN: pre-tokenizer '%s' is not known to davros; using 'default' "
                    "(token ids may differ from llama.cpp)\n", pre_buf);
        else if (pre_flags & PRETOK_F_APPROX)
            fprintf(stderr, "[gguf-tok] WARN: pre-tokenizer '%s' is approximated by '%s' "
                    "(token ids may differ from llama.cpp)\n", pre_buf,
                    pretok_type_name((PretokType)t->pretok_type));
        t->byte_encode = !(pre_flags & PRETOK_F_SPM_STYLE);
        t->escape_whitespace = (pre_flags & PRETOK_F_SPM_STYLE) != 0;
        t->prepend_space = (pre_flags & PRETOK_F_PREPEND) != 0;
        t->ignore_merges = (pre_flags & PRETOK_F_IGNORE_MERGES) != 0;
        t->tables->newline_whole = (pre_flags & PRETOK_F_GEMMA4) != 0;
    }
    {
        const GGUFMeta *m = gguf_meta_find(hdr, "tokenizer.ggml.add_space_prefix");
        t->add_space_prefix = (m && m->val_type == GGUF_VAL_BOOL) ? m->val.boolean != 0
                            : (t->vocab_type == TN_VOCAB_SPM && !gemma1) || t->prepend_space;
        m = gguf_meta_find(hdr, "tokenizer.ggml.normalizer.lowercase");
        t->wpm_lowercase = (m && m->val_type == GGUF_VAL_BOOL) ? m->val.boolean != 0 : 1;
        m = gguf_meta_find(hdr, "tokenizer.ggml.normalizer.strip_accents");
        t->wpm_strip_accents = (m && m->val_type == GGUF_VAL_BOOL) ? m->val.boolean != 0 : t->wpm_lowercase;
        uint32_t unk = gguf_meta_u32(hdr, "tokenizer.ggml.unknown_token_id",
                                     t->vocab_type == TN_VOCAB_WPM ? 100u
                                     : t->vocab_type == TN_VOCAB_UGM ? 2u : (uint32_t)-1);
        t->unk_token_id = unk < (uint32_t)t->vocab_size ? (int)unk : -1;
    }
    /* Missing add_bos_token: llama.cpp adds BOS for SentencePiece/WordPiece
     * and for the BPE pre-tokenizers it flags (Llama-3, tekken); Gemma 4
     * always gets it. */
    if (t->add_bos_token < 0 || (pre_flags & PRETOK_F_GEMMA4))
        t->add_bos_token = is_bpe ? (pre_flags & PRETOK_F_ADD_BOS) != 0 : t->vocab_type != TN_VOCAB_UGM;
    if (t->vocab_type == TN_VOCAB_UGM) {
        TernaryError ue = tn_ugm_build(t, hdr);
        if (ue != TN_OK) { tokenizer_free(t); return ue; }
    }
    /* RWKV (llama.cpp llama_vocab::impl::load): no BOS added, no space
     * prefix, no special ids but the file's own. */
    if (t->vocab_type == TN_VOCAB_RWKV) {
        t->add_bos_token = 0;
        t->add_space_prefix = 0;
        if (tn_rwkv_build(t) != TN_OK) { tokenizer_free(t); return TN_ERR_OOM; }
    }

    tn_tables_build_bytes(t);
    if (t->n_special > 0 && tn_tables_build_specials(t) != TN_OK) { tokenizer_free(t); return TN_ERR_OOM; }
    /* llama.cpp sets RSTRIP on Phi-3's added tokens (by general.name), so
     * "<|user|>\nhi" encodes the newline away. */
    {
        char name[128];
        const char *gn = gguf_meta_str(hdr, "general.name");
        size_t k = 0;
        for (; gn && gn[k] && k + 1 < sizeof(name); k++)
            name[k] = (char)((gn[k] >= 'A' && gn[k] <= 'Z') ? gn[k] + 32 : gn[k]);
        name[k] = '\0';
        if (t->n_special > 0 && (strstr(name, "phi-3") || strstr(name, "phi3"))) {
            t->tables->spec_rstrip = (unsigned char *)calloc((size_t)t->n_special, 1);
            if (!t->tables->spec_rstrip) { tokenizer_free(t); return TN_ERR_OOM; }
            for (int i = 0; i < t->n_special; i++) {
                const char *st = t->special_tokens[i];
                t->tables->spec_rstrip[i] = strcmp(st, "<unk>") && strcmp(st, "<s>") && strcmp(st, "<|endoftext|>");
            }
        }
    }

    /* 7. End-of-generation set: declared EOS/EOT/EOM + end-of-turn control
     * tokens (a Llama-3-vocab model whose eos is <|end_of_text|> must still
     * stop on <|eot_id|>; GGUF loads never filled this list before
     * 2026-10-19, so such models ran to --max-tokens). */
    {
        int ids[3] = {
            t->eos_token_id,
            (int)gguf_meta_u32(hdr, "tokenizer.ggml.eot_token_id", (uint32_t)-1),
            (int)gguf_meta_u32(hdr, "tokenizer.ggml.eom_token_id", (uint32_t)-1),
        };
        tokenizer_collect_eog(t, ids, 3, t->n_special > 0);
    }

    /* 8. Log summary */
    fprintf(stderr, "[gguf-tok] Loaded %d tokens (%s, pre=%s), %d special — BOS=%d EOS=%d chat_template=%s\n",
            t->vocab_size, tok_model, is_bpe ? pretok_type_name((PretokType)t->pretok_type) : "none", t->n_special,
            t->bos_token_id, t->eos_token_id,
            t->chat_template ? "yes" : "no");

    return TN_OK;
}
