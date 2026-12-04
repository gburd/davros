/*
 * tokenizer/hf_tokenizer.c: a Hugging Face tokenizer.json (with
 * tokenizer_config.json and config.json) as the tokenizer.ggml.* metadata
 * llama.cpp's convert_hf_to_gguf.py writes for it, so tokenizer_gguf.c reads
 * an HF checkpoint's tokenizer the way it reads a GGUF's
 * (core/src_model_build.h).
 *
 * Follows conversion/base.py at llama.cpp 7d7f028: get_vocab_base (the
 * token list padded to config.json's vocab_size with "[PAD<i>]" UNUSED
 * entries; added tokens CONTROL when special or does_token_look_special,
 * else USER_DEFINED), _set_vocab_gpt2, and gguf-py's SpecialVocab
 * (merges, bos/eos/unk/sep/pad/cls/mask ids, add_bos/add_eos from the
 * post-processor and tokenizer_config.json, the chat template).
 *
 * The converter names the pre-tokenizer (tokenizer.ggml.pre) by hashing the
 * token ids of a test string. davros cannot run the HF tokenizer, so it
 * names it from tokenizer.json's whole pre_tokenizer and normalizer
 * instead, which must equal one of the pipelines davros has
 * (tokenizer/pretokenize.c; k_pipelines), split regexes compared
 * literally; anything else is refused.
 *
 * A directory with a tokenizer.model (a SentencePiece model: Llama 2,
 * Mistral, Gemma 2, Phi-3) is read the converter's way instead
 * (_create_vocab_sentencepiece, Phi3MiniModel.set_vocab): pieces, scores
 * and types from the protobuf, then the added tokens. WordPiece and
 * Unigram tokenizer.json files are refused with a message.
 */
#include "core/src_model_build.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* llama_token_type */
enum { TT_NORMAL = 1, TT_CONTROL = 3, TT_USER_DEFINED = 4, TT_UNUSED = 5 };

/* ── Pre-tokenizer name ──────────────────────────────────────────────────── */

/* The Split regexes of the pipelines davros runs, as tokenizer.json holds
 * them (the HF spelling, not llama.cpp's). */
static const struct {
    const char *regex, *pre;
} k_split_regex[] = {
    { "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+"
      "[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
      "llama-bpe" },
    { "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+"
      "[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
      "qwen2" },
    /* o200k (GPT-OSS, GPT-4o) */
    { "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+"
      "(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+"
      "[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+"
      "[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
      "gpt-4o" },
};

/* A pre_tokenizer entry of type t, depth-first through Sequences. */
static const JsonValue *pre_find(const JsonValue *p, const char *type) {
    if (!p || p->type != JV_OBJ) return NULL;
    if (json_value_is_str(json_value_get(p, "type"), type)) return p;
    const JsonValue *seq = json_value_get(p, "pretokenizers");
    for (int i = 0; seq && seq->type == JV_ARR && i < seq->n; i++) {
        const JsonValue *r = pre_find(&seq->v[i], type);
        if (r) return r;
    }
    return NULL;
}

/* The whole pre_tokenizer (and normalizer) of each byte-level BPE or
 * SentencePiece-style BPE tokenizer.json davros reproduces, written as
 * pre_sig() writes them. Only an exact match loads: a pipeline with an
 * extra, missing or reconfigured step would tokenize differently from HF
 * tokenizers with no message (an extra Punctuation step, ByteLevel's
 * add_prefix_space, a Split that removes its matches). Decoders change
 * the text of ids, never the ids, and are not checked.
 *
 * norm NULL: no normalizer, or NFC (Qwen). llama.cpp runs the converted
 * GGUF without NFC too, so ids differ from HF only on input that is not
 * already NFC. */
static const struct {
    const char *sig, *norm, *pre;
} k_pipelines[] = {
    { "Digits(individual_digits=1) ByteLevel(add_prefix_space=0,use_regex=1)", NULL, "smollm" },
    { "ByteLevel(add_prefix_space=0,use_regex=1)", NULL, "gpt-2" },
    { "Split(Regex=llama-bpe,Isolated,invert=0) ByteLevel(add_prefix_space=0,use_regex=0)", NULL,
      "llama-bpe" },
    { "Split(Regex=qwen2,Isolated,invert=0) ByteLevel(add_prefix_space=0,use_regex=0)", NULL,
      "qwen2" },
    { "Split(Regex=gpt-4o,Isolated,invert=0) ByteLevel(add_prefix_space=0,use_regex=0)", NULL,
      "gpt-4o" },
    /* SentencePiece-style BPE in tokenizer.json (Gemma 3/4 without a
     * tokenizer.model): split after each space, spaces as U+2581 by the
     * normalizer, <0xHH> byte fallback. llama.cpp's hash names it gemma4
     * (or a vocabulary-specific alias with the same pipeline). */
    { "Split(String= ,MergedWithPrevious,invert=0)", "Replace( =\xe2\x96\x81)", "gemma4" },
    /* SentencePiece-style BPE with no pre-tokenizer (Llama 2's tokenizer as
     * tokenizer.json alone, e.g. Zamba2): the whole text one word, U+2581
     * put before it and for every space by the normalizer. llama.cpp has no
     * name for it (its converter turns such a file into an SPM vocabulary
     * with equal scores), so the name is davros's own. */
    { "", "Prepend(\xe2\x96\x81) Replace( =\xe2\x96\x81)", "davros-spm-bpe" },
};

/* A growing signature string; full is set when it no longer fits. */
typedef struct {
    char s[1024];
    size_t n;
    int full;
} Sig;

static void sig_add(Sig *g, const char *s) {
    size_t l = strlen(s);
    if (g->n + l + 1 >= sizeof(g->s)) {
        g->full = 1;
        return;
    }
    memcpy(g->s + g->n, s, l + 1);
    g->n += l;
}

/* 1 when every key of o is one of keys (NULL-terminated); else names the
 * first other key in g and returns 0. */
static int keys_known(Sig *g, const JsonValue *o, const char *const *keys) {
    for (int i = 0; i < o->n; i++) {
        int ok = 0;
        for (int k = 0; keys[k] && !ok; k++) ok = strcmp(o->keys[i], keys[k]) == 0;
        if (!ok) {
            sig_add(g, "{unknown field ");
            sig_add(g, o->keys[i]);
            sig_add(g, "}");
            return 0;
        }
    }
    return 1;
}

/* A JSON bool field as "0"/"1"; def when absent; -1 (not a bool) as "?". */
static const char *bool_field(const JsonValue *o, const char *key, int def) {
    const JsonValue *v = json_value_get(o, key);
    if (!v) return def ? "1" : "0";
    return v->type != JV_BOOL ? "?" : v->b ? "1" : "0";
}

/* One pre-tokenizer step into g, in k_pipelines' form; Sequences flattened.
 * An unknown type or field goes in as its name, so it matches nothing and
 * the message shows it. HF's defaults stand for absent fields. */
static void pre_sig(Sig *g, const JsonValue *p) {
    if (!p || p->type == JV_NULL) return;   /* no pre-tokenizer: "" */
    const JsonValue *t = p->type == JV_OBJ ? json_value_get(p, "type") : NULL;
    if (!t || t->type != JV_STR) {
        sig_add(g, g->n ? " ?" : "?");
        return;
    }
    if (strcmp(t->s, "Sequence") == 0) {
        static const char *const k[] = { "type", "pretokenizers", NULL };
        const JsonValue *seq = json_value_get(p, "pretokenizers");
        if (!keys_known(g, p, k) || !seq || seq->type != JV_ARR) return;
        for (int i = 0; i < seq->n; i++) pre_sig(g, &seq->v[i]);
        return;
    }
    if (g->n) sig_add(g, " ");
    sig_add(g, t->s);
    if (strcmp(t->s, "ByteLevel") == 0) {
        static const char *const k[] = { "type", "add_prefix_space", "trim_offsets", "use_regex",
                                         NULL };
        if (!keys_known(g, p, k)) return;
        /* trim_offsets moves offsets only. */
        sig_add(g, "(add_prefix_space=");
        sig_add(g, bool_field(p, "add_prefix_space", 1));
        sig_add(g, ",use_regex=");
        sig_add(g, bool_field(p, "use_regex", 1));
        sig_add(g, ")");
    } else if (strcmp(t->s, "Digits") == 0) {
        static const char *const k[] = { "type", "individual_digits", NULL };
        if (!keys_known(g, p, k)) return;
        sig_add(g, "(individual_digits=");
        sig_add(g, bool_field(p, "individual_digits", 0));
        sig_add(g, ")");
    } else if (strcmp(t->s, "Split") == 0) {
        static const char *const k[] = { "type", "pattern", "behavior", "invert", NULL };
        if (!keys_known(g, p, k)) return;
        const JsonValue *pat = json_value_get(p, "pattern");
        const JsonValue *rx = pat ? json_value_get(pat, "Regex") : NULL;
        const JsonValue *str = pat ? json_value_get(pat, "String") : NULL;
        const JsonValue *bh = json_value_get(p, "behavior");
        sig_add(g, "(");
        if (rx && rx->type == JV_STR) {
            const char *name = NULL;
            for (size_t i = 0; !name && i < sizeof(k_split_regex) / sizeof(k_split_regex[0]); i++)
                if (strcmp(rx->s, k_split_regex[i].regex) == 0) name = k_split_regex[i].pre;
            sig_add(g, "Regex=");
            sig_add(g, name ? name : "{unknown regex}");
        } else if (str && str->type == JV_STR) {
            sig_add(g, "String=");
            sig_add(g, str->s);
        } else {
            sig_add(g, "?");
        }
        sig_add(g, ",");
        sig_add(g, bh && bh->type == JV_STR ? bh->s : "?");
        sig_add(g, ",invert=");
        sig_add(g, bool_field(p, "invert", 0));
        sig_add(g, ")");
    } else {
        sig_add(g, "{unknown step}");
    }
}

/* The normalizer in k_pipelines' form: "" for none, NFC, or a Replace of a
 * String; anything else by its type, so that it matches nothing. */
static void norm_sig(Sig *g, const JsonValue *n) {
    if (!n || n->type == JV_NULL) return;
    const JsonValue *t = n->type == JV_OBJ ? json_value_get(n, "type") : NULL;
    if (json_value_is_str(t, "Sequence")) {
        static const char *const k[] = { "type", "normalizers", NULL };
        const JsonValue *seq = json_value_get(n, "normalizers");
        if (!keys_known(g, n, k) || !seq || seq->type != JV_ARR) return;
        for (int i = 0; i < seq->n; i++) norm_sig(g, &seq->v[i]);
        return;
    }
    if (g->n) sig_add(g, " ");
    sig_add(g, t && t->type == JV_STR ? t->s : "?");
    if (json_value_is_str(t, "Prepend")) {
        static const char *const k[] = { "type", "prepend", NULL };
        const JsonValue *pp = json_value_get(n, "prepend");
        if (!keys_known(g, n, k)) return;
        sig_add(g, "(");
        sig_add(g, pp && pp->type == JV_STR ? pp->s : "?");
        sig_add(g, ")");
        return;
    }
    if (!json_value_is_str(t, "Replace")) return;
    static const char *const k[] = { "type", "pattern", "content", NULL };
    if (!keys_known(g, n, k)) return;
    const JsonValue *pat = json_value_get(n, "pattern");
    const JsonValue *str = pat ? json_value_get(pat, "String") : NULL;
    const JsonValue *c = json_value_get(n, "content");
    sig_add(g, "(");
    sig_add(g, str && str->type == JV_STR ? str->s : "?");
    sig_add(g, "=");
    sig_add(g, c && c->type == JV_STR ? c->s : "?");
    sig_add(g, ")");
}

/* tokenizer.ggml.pre for tokenizer.json's whole pre_tokenizer and
 * normalizer, or NULL (with a message naming them) when they are not one of
 * k_pipelines. */
static const char *pre_name(const JsonValue *tj) {
    Sig pre, norm;
    memset(&pre, 0, sizeof(pre));
    memset(&norm, 0, sizeof(norm));
    pre_sig(&pre, json_value_get(tj, "pre_tokenizer"));
    norm_sig(&norm, json_value_get(tj, "normalizer"));
    for (size_t i = 0; !pre.full && !norm.full && i < sizeof(k_pipelines) / sizeof(k_pipelines[0]);
         i++)
        if (strcmp(pre.s, k_pipelines[i].sig) == 0 &&
            (k_pipelines[i].norm ? strcmp(norm.s, k_pipelines[i].norm) == 0
                                 : norm.s[0] == '\0' || strcmp(norm.s, "NFC") == 0))
            return k_pipelines[i].pre;
    fprintf(stderr,
            "[hf-tok] tokenizer.json: pre-tokenizer [%s] with normalizer [%s] is not a pipeline "
            "davros reproduces (it would give other token ids than HF tokenizers)\n",
            pre.full ? "too long" : pre.s, norm.full ? "too long" : norm.s);
    const JsonValue *rx = NULL;
    const JsonValue *split = pre_find(json_value_get(tj, "pre_tokenizer"), "Split");
    const JsonValue *pat = split ? json_value_get(split, "pattern") : NULL;
    if (pat) rx = json_value_get(pat, "Regex");
    if (strstr(pre.s, "{unknown regex}") && rx && rx->type == JV_STR)
        fprintf(stderr, "[hf-tok] the split regex davros does not know: %s\n", rx->s);
    return NULL;
}

/* ── Vocabulary ──────────────────────────────────────────────────────────── */

/* conversion/base.py does_token_look_special. */
static int looks_special(const char *s) {
    size_t n = strlen(s);
    if (!strcmp(s, "<pad>") || !strcmp(s, "<mask>") || !strcmp(s, "<2mass>") ||
        !strcmp(s, "[@BOS@]"))
        return 1;
    if (n >= 4 && !strncmp(s, "<|", 2) && !strcmp(s + n - 2, "|>")) return 1;
    /* "<｜" ... "｜>" (fullwidth bar, deepseek-coder) */
    if (n >= 8 && !strncmp(s, "<\xef\xbd\x9c", 4) && !strcmp(s + n - 4, "\xef\xbd\x9c>")) return 1;
    if (n >= 8 && !strncmp(s, "<unused", 7) && s[n - 1] == '>') return 1;
    return 0;
}

typedef struct {
    const char **tok; /* [vocab] borrowed strings, NULL = a gap */
    int32_t *type; /* [vocab] */
    int n;
} Vocab;

/* id in [0, n) from a JSON number, or -1. */
static int json_id(const JsonValue *v, int n) {
    if (!v || v->type != JV_NUM) return -1;
    char *end = NULL;
    long id = strtol(v->s, &end, 10);
    return end && *end == '\0' && id >= 0 && id < n ? (int)id : -1;
}

/* s with every U+2581 replaced by a space, owned by m (get_vocab_base's
 * "pre-normalize user-defined spaces"). */
static const char *unmetaspace(SrcModel *m, const char *s) {
    if (!strstr(s, "\xe2\x96\x81")) return s;
    char *o = (char *)src_own(m, malloc(strlen(s) + 1));
    if (!o) return NULL;
    size_t n = 0;
    for (const char *p = s; *p; p++) {
        if ((uint8_t)p[0] == 0xE2 && (uint8_t)p[1] == 0x96 && (uint8_t)p[2] == 0x81) {
            o[n++] = ' ';
            p += 2;
        } else
            o[n++] = *p;
    }
    o[n] = '\0';
    return o;
}

/* model.vocab and added_tokens into vb (strings borrowed from tj or owned
 * by m). */
static TernaryError vocab_fill(SrcModel *m, Vocab *vb, const JsonValue *tj) {
    const JsonValue *model = json_value_get(tj, "model");
    const JsonValue *vocab = model ? json_value_get(model, "vocab") : NULL;
    if (!vocab || vocab->type != JV_OBJ) {
        fprintf(stderr, "[hf-tok] tokenizer.json has no model.vocab object\n");
        return TN_ERR_TOKENIZER_LOAD;
    }
    for (int i = 0; i < vocab->n; i++) {
        int id = json_id(&vocab->v[i], vb->n);
        if (id < 0 || (vb->tok[id] && strcmp(vb->tok[id], vocab->keys[i]) != 0)) {
            fprintf(stderr,
                    "[hf-tok] tokenizer.json: token '%s' has an id that is out of range "
                    "(vocab_size %d) or taken\n",
                    vocab->keys[i], vb->n);
            return TN_ERR_TOKENIZER_LOAD;
        }
        vb->tok[id] = vocab->keys[i];
        vb->type[id] = TT_NORMAL;
    }
    const JsonValue *added = json_value_get(tj, "added_tokens");
    for (int i = 0; added && added->type == JV_ARR && i < added->n; i++) {
        const JsonValue *a = &added->v[i];
        const JsonValue *c = json_value_get(a, "content");
        int id = json_id(json_value_get(a, "id"), vb->n);
        if (id < 0 || !c || c->type != JV_STR || strlen(c->s) != c->len) {
            fprintf(stderr, "[hf-tok] tokenizer.json: added token %d has no usable id/content\n",
                    i);
            return TN_ERR_TOKENIZER_LOAD;
        }
        const JsonValue *sp = json_value_get(a, "special");
        int special = sp && sp->type == JV_BOOL && sp->b;
        vb->type[id] = special || looks_special(c->s) ? TT_CONTROL : TT_USER_DEFINED;
        vb->tok[id] = vb->type[id] == TT_USER_DEFINED ? unmetaspace(m, c->s) : c->s;
        if (!vb->tok[id]) return TN_ERR_OOM;
    }
    return TN_OK;
}

/* tokenizer.ggml.tokens and token_type. */
static TernaryError write_vocab(SrcModel *m, const Vocab *vb) {
    SrcStrArray a;
    memset(&a, 0, sizeof(a));
    for (int i = 0; i < vb->n; i++) {
        char pad[32];
        const char *s = vb->tok[i];
        if (!s) {
            snprintf(pad, sizeof(pad), "[PAD%d]", i);
            s = pad;
            vb->type[i] = TT_UNUSED;
        }
        if (src_strarr_push(&a, s, strlen(s))) {
            free(a.b);
            return TN_ERR_OOM;
        }
    }
    if (!src_own(m, a.b)) return TN_ERR_OOM;
    if (src_meta_array(m, "tokenizer.ggml.tokens", GGUF_VAL_STRING, a.b, a.count) ||
        src_meta_array(m, "tokenizer.ggml.token_type", GGUF_VAL_INT32, vb->type, (uint64_t)vb->n))
        return TN_ERR_TOKENIZER_LOAD;
    return TN_OK;
}

/* tokenizer.ggml.merges: "a b" strings as they are; [a, b] pairs joined by a
 * space, a space inside a part written U+0120 (SpecialVocab). */
static TernaryError write_merges(SrcModel *m, const JsonValue *tj) {
    const JsonValue *model = json_value_get(tj, "model");
    const JsonValue *mg = model ? json_value_get(model, "merges") : NULL;
    if (!mg || mg->type != JV_ARR || mg->n == 0) {
        fprintf(stderr, "[hf-tok] tokenizer.json has no model.merges\n");
        return TN_ERR_TOKENIZER_LOAD;
    }
    SrcStrArray a;
    memset(&a, 0, sizeof(a));
    char *buf = NULL;
    size_t cap = 0;
    TernaryError e = TN_OK;
    for (int i = 0; i < mg->n && e == TN_OK; i++) {
        const JsonValue *v = &mg->v[i];
        if (v->type == JV_STR) {
            if (src_strarr_push(&a, v->s, v->len)) e = TN_ERR_OOM;
            continue;
        }
        if (v->type != JV_ARR || v->n != 2 || v->v[0].type != JV_STR || v->v[1].type != JV_STR) {
            fprintf(stderr, "[hf-tok] tokenizer.json: merge %d is not a string or a pair\n", i);
            e = TN_ERR_TOKENIZER_LOAD;
            break;
        }
        size_t need = 2 * (v->v[0].len + v->v[1].len) + 2;
        if (need > cap) {
            char *nb = (char *)realloc(buf, need);
            if (!nb) {
                e = TN_ERR_OOM;
                break;
            }
            buf = nb;
            cap = need;
        }
        size_t n = 0;
        for (int p = 0; p < 2; p++) {
            if (p) buf[n++] = ' ';
            for (size_t k = 0; k < v->v[p].len; k++) {
                if (v->v[p].s[k] == ' ') {
                    buf[n++] = (char)0xC4;
                    buf[n++] = (char)0xA0;
                } else
                    buf[n++] = v->v[p].s[k];
            }
        }
        if (src_strarr_push(&a, buf, n)) e = TN_ERR_OOM;
    }
    free(buf);
    if (e != TN_OK || !src_own(m, a.b)) {
        if (e != TN_OK) free(a.b);
        return e != TN_OK ? e : TN_ERR_OOM;
    }
    return src_meta_array(m, "tokenizer.ggml.merges", GGUF_VAL_STRING, a.b, a.count)
               ? TN_ERR_TOKENIZER_LOAD
               : TN_OK;
}

/* ── Special tokens ──────────────────────────────────────────────────────── */

static const char *const k_special_types[] = { "bos", "eos", "unk", "sep", "pad", "cls", "mask" };
#define N_SPECIAL 7

typedef struct {
    int id[N_SPECIAL]; /* -1 = unset */
    int add_bos, add_eos; /* -1 = unset */
} Specials;

/* The id of the added token whose content is s, or -1. */
static int added_id(const JsonValue *tj, const char *s, int n) {
    const JsonValue *added = json_value_get(tj, "added_tokens");
    for (int i = 0; s && added && added->type == JV_ARR && i < added->n; i++)
        if (json_value_is_str(json_value_get(&added->v[i], "content"), s))
            return json_id(json_value_get(&added->v[i], "id"), n);
    return -1;
}

/* A tokenizer_config.json "<typ>_token" value: a string or {"content": s}. */
static const char *config_token(const JsonValue *tc, const char *typ) {
    char k[32];
    snprintf(k, sizeof(k), "%s_token", typ);
    const JsonValue *v = tc ? json_value_get(tc, k) : NULL;
    if (v && v->type == JV_OBJ) v = json_value_get(v, "content");
    return v && v->type == JV_STR ? v->s : NULL;
}

/* add_bos / add_eos from post_processor (SpecialVocab: ByteLevel defaults
 * both off; a TemplateProcessing whose single template starts with the BOS
 * token turns add_bos on, and one ending in the EOS token add_eos). */
static void post_processor_adds(Specials *sp, const JsonValue *tj, const char *bos,
                                const char *eos) {
    const JsonValue *pp = json_value_get(tj, "post_processor");
    if (!pp || pp->type != JV_OBJ) return;
    const JsonValue *procs = json_value_get(pp, "processors");
    int n = procs && procs->type == JV_ARR ? procs->n : 1;
    for (int i = 0; i < n; i++) {
        const JsonValue *p = procs && procs->type == JV_ARR ? &procs->v[i] : pp;
        const JsonValue *t = json_value_get(p, "type");
        if (json_value_is_str(t, "ByteLevel")) {
            if (sp->add_bos < 0) sp->add_bos = 0;
            if (sp->add_eos < 0) sp->add_eos = 0;
        } else if (json_value_is_str(t, "TemplateProcessing")) {
            const JsonValue *single = json_value_get(p, "single");
            if (!single || single->type != JV_ARR || single->n < 2) continue;
            const JsonValue *f = json_value_get(&single->v[0], "SpecialToken");
            const JsonValue *l = json_value_get(&single->v[single->n - 1], "SpecialToken");
            const JsonValue *fid = f ? json_value_get(f, "id") : NULL;
            const JsonValue *lid = l ? json_value_get(l, "id") : NULL;
            if (fid && fid->type == JV_STR) sp->add_bos = bos && strcmp(fid->s, bos) == 0;
            if (lid && lid->type == JV_STR) sp->add_eos = eos && strcmp(lid->s, eos) == 0;
        }
    }
}

static TernaryError write_specials(SrcModel *m, const JsonValue *tj, const JsonValue *tc,
                                   const JsonValue *cfg, int n, const char *arch) {
    Specials sp;
    for (int i = 0; i < N_SPECIAL; i++) sp.id[i] = -1;
    sp.add_bos = sp.add_eos = -1;
    /* SpecialVocab: no bos_token means the cls token, no eos_token the sep
     * token (BERT). */
    const char *bos = config_token(tc, "bos"), *eos = config_token(tc, "eos");
    if (!bos) bos = config_token(tc, "cls");
    if (!eos) eos = config_token(tc, "sep");
    post_processor_adds(&sp, tj, bos, eos);
    char k[64];
    for (int i = 0; i < N_SPECIAL; i++) {
        /* tokenizer_config.json first, then config.json's <typ>_token_id. */
        snprintf(k, sizeof(k), "add_%s_token", k_special_types[i]);
        const JsonValue *add = tc ? json_value_get(tc, k) : NULL;
        if (add && add->type == JV_BOOL) {
            if (i == 0 && sp.add_bos < 0) sp.add_bos = add->b;
            if (i == 1 && sp.add_eos < 0) sp.add_eos = add->b;
        }
        sp.id[i] = added_id(tj,
                            i == 0   ? bos
                            : i == 1 ? eos
                                     : config_token(tc, k_special_types[i]),
                            n);
        snprintf(k, sizeof(k), "%s_token_id", k_special_types[i]);
        if (sp.id[i] < 0) sp.id[i] = json_id(json_value_get(cfg, k), n);
    }
    /* conversion/llama.py: "granite small models" (SmolLM2's 49152-token
     * vocabulary) never add BOS. */
    if (strcmp(arch, "llama") == 0 && n == 49152) sp.add_bos = 0;
    static const char *const keys[N_SPECIAL] = {
        "tokenizer.ggml.bos_token_id",     "tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.unknown_token_id", "tokenizer.ggml.seperator_token_id",
        "tokenizer.ggml.padding_token_id", "tokenizer.ggml.cls_token_id",
        "tokenizer.ggml.mask_token_id",
    };
    int bad = 0;
    /* gguf-py has no writer for a cls token id: it is never written. */
    for (int i = 0; i < N_SPECIAL; i++)
        if (sp.id[i] >= 0 && i != 5) bad |= src_meta_u32(m, keys[i], (uint32_t)sp.id[i]);
    if (sp.add_bos >= 0) bad |= src_meta_bool(m, "tokenizer.ggml.add_bos_token", sp.add_bos);
    if (sp.add_eos >= 0) bad |= src_meta_bool(m, "tokenizer.ggml.add_eos_token", sp.add_eos);
    return bad ? TN_ERR_TOKENIZER_LOAD : TN_OK;
}

/* tokenizer.chat_template: chat_template.jinja, else tokenizer_config.json's
 * chat_template (a string, or the "default" entry of a named list). */
static TernaryError write_template(SrcModel *m, const char *dir, const JsonValue *tc) {
    char p[4096];
    size_t len = 0;
    snprintf(p, sizeof(p), "%s/chat_template.jinja", dir);
    char *t = src_read_file(p, 16u * 1024u * 1024u, &len);
    if (t) {
        int bad = src_meta_str(m, "tokenizer.chat_template", t);
        free(t);
        return bad ? TN_ERR_TOKENIZER_LOAD : TN_OK;
    }
    const JsonValue *ct = tc ? json_value_get(tc, "chat_template") : NULL;
    for (int i = 0; ct && ct->type == JV_ARR && i < ct->n; i++)
        if (json_value_is_str(json_value_get(&ct->v[i], "name"), "default")) {
            ct = json_value_get(&ct->v[i], "template");
            break;
        }
    if (!ct || ct->type != JV_STR) return TN_OK;
    return src_meta_str(m, "tokenizer.chat_template", ct->s) ? TN_ERR_TOKENIZER_LOAD : TN_OK;
}

/* SpecialVocab._parse_normalizer: NFC / Lowercase / StripAccents, alone, in
 * a Sequence, or as BertNormalizer attributes. */
static void normalizer_flags(const JsonValue *n, int *nfc, int *lower, int *strip) {
    if (!n || n->type != JV_OBJ) return;
    const JsonValue *t = json_value_get(n, "type");
    if (json_value_is_str(t, "NFC"))
        *nfc = 1;
    else if (json_value_is_str(t, "Lowercase"))
        *lower = 1;
    else if (json_value_is_str(t, "StripAccents"))
        *strip = 1;
    else if (json_value_is_str(t, "BertNormalizer")) {
        const JsonValue *l = json_value_get(n, "lowercase"),
                        *s = json_value_get(n, "strip_accents");
        if (l && l->type == JV_BOOL) *lower = l->b;
        if (s && s->type == JV_BOOL) *strip = s->b;
    } else if (json_value_is_str(t, "Sequence")) {
        const JsonValue *seq = json_value_get(n, "normalizers");
        for (int i = 0; seq && seq->type == JV_ARR && i < seq->n; i++)
            normalizer_flags(&seq->v[i], nfc, lower, strip);
    }
}

static TernaryError write_normalizer(SrcModel *m, const JsonValue *tj) {
    int nfc = -1, lower = -1, strip = -1, bad = 0;
    normalizer_flags(json_value_get(tj, "normalizer"), &nfc, &lower, &strip);
    if (nfc >= 0) bad |= src_meta_bool(m, "tokenizer.ggml.normalizer.nfc", nfc);
    if (lower >= 0) bad |= src_meta_bool(m, "tokenizer.ggml.normalizer.lowercase", lower);
    if (strip >= 0) bad |= src_meta_bool(m, "tokenizer.ggml.normalizer.strip_accents", strip);
    return bad ? TN_ERR_TOKENIZER_LOAD : TN_OK;
}

/* ── SentencePiece tokenizer.model ───────────────────────────────────────── */

/* A protobuf varint at *p (< end) into *v; 0 on a malformed one. */
static int pb_varint(const uint8_t **p, const uint8_t *end, uint64_t *v) {
    *v = 0;
    for (int sh = 0; sh < 64 && *p < end; sh += 7) {
        uint8_t b = *(*p)++;
        *v |= (uint64_t)(b & 0x7f) << sh;
        if (!(b & 0x80)) return 1;
    }
    return 0;
}

/* Skips a field of wire type wt; 0 on a malformed one. */
static int pb_skip(const uint8_t **p, const uint8_t *end, unsigned wt) {
    uint64_t v;
    switch (wt) {
    case 0:
        return pb_varint(p, end, &v);
    case 1:
        if (end - *p < 8) return 0;
        *p += 8;
        return 1;
    case 5:
        if (end - *p < 4) return 0;
        *p += 4;
        return 1;
    case 2:
        if (!pb_varint(p, end, &v) || v > (uint64_t)(end - *p)) return 0;
        *p += v;
        return 1;
    default:
        return 0;
    }
}

/* One SentencePiece message [p, end): piece (1), score (2), type (3). The
 * converter's type mapping: UNKNOWN, CONTROL, UNUSED and BYTE kept, every
 * other (USER_DEFINED included) NORMAL. */
static int sp_piece(const uint8_t *p, const uint8_t *end, const uint8_t **piece, size_t *plen,
                    float *score, int32_t *type) {
    *piece = NULL;
    *plen = 0;
    *score = 0.0f;
    *type = TT_NORMAL;
    while (p < end) {
        uint64_t key, v;
        if (!pb_varint(&p, end, &key)) return 0;
        unsigned field = (unsigned)(key >> 3), wt = (unsigned)(key & 7);
        if (field == 1 && wt == 2) {
            if (!pb_varint(&p, end, &v) || v > (uint64_t)(end - p)) return 0;
            *piece = p;
            *plen = (size_t)v;
            p += v;
        } else if (field == 2 && wt == 5) {
            if (end - p < 4) return 0;
            memcpy(score, p, 4);
            p += 4;
        } else if (field == 3 && wt == 0) {
            if (!pb_varint(&p, end, &v)) return 0;
            *type = v == 2 || v == 3 || v == 5 || v == 6 ? (int32_t)v : TT_NORMAL;
        } else if (!pb_skip(&p, end, wt)) {
            return 0;
        }
    }
    return *piece != NULL;
}

/* The SentencePiece vocabulary: tokens (owned strings), scores and types for
 * ids [0, n), padded as the converter pads ([PAD<i>], -10000, UNUSED). */
typedef struct {
    char **tok;
    float *score;
    int32_t *type;
    int n;
} SpVocab;

static void sp_free(SpVocab *v) {
    for (int i = 0; v->tok && i < v->n; i++) free(v->tok[i]);
    free(v->tok);
}

static TernaryError sp_set(SpVocab *v, int id, const char *s, size_t len, float score,
                           int32_t type) {
    char *c = (char *)malloc(len + 1);
    if (!c) return TN_ERR_OOM;
    memcpy(c, s, len);
    c[len] = '\0';
    free(v->tok[id]);
    v->tok[id] = c;
    v->score[id] = score;
    v->type[id] = type;
    return TN_OK;
}

/* tokenizer.model's pieces into v (v->n set, arrays allocated). */
static TernaryError sp_read_model(SpVocab *v, const char *path) {
    size_t len = 0;
    char *buf = src_read_file(path, 64u * 1024u * 1024u, &len);
    if (!buf) {
        fprintf(stderr, "[hf-tok] cannot read %s\n", path);
        return TN_ERR_TOKENIZER_LOAD;
    }
    const uint8_t *p = (const uint8_t *)buf, *end = p + len;
    int id = 0;
    TernaryError e = TN_OK;
    while (p < end && e == TN_OK) {
        uint64_t key, n;
        if (!pb_varint(&p, end, &key)) {
            e = TN_ERR_TOKENIZER_LOAD;
            break;
        }
        if ((key >> 3) != 1 || (key & 7) != 2) {
            if (!pb_skip(&p, end, (unsigned)(key & 7))) e = TN_ERR_TOKENIZER_LOAD;
            continue;
        }
        if (!pb_varint(&p, end, &n) || n > (uint64_t)(end - p)) {
            e = TN_ERR_TOKENIZER_LOAD;
            break;
        }
        const uint8_t *piece;
        size_t plen;
        float score;
        int32_t type;
        if (!sp_piece(p, p + n, &piece, &plen, &score, &type)) {
            e = TN_ERR_TOKENIZER_LOAD;
            break;
        }
        p += n;
        /* Pieces past the model's vocab_size are dropped, as the converter does. */
        if (id < v->n) e = sp_set(v, id, (const char *)piece, plen, score, type);
        id++;
    }
    free(buf);
    if (e != TN_OK) fprintf(stderr, "[hf-tok] %s is not a valid SentencePiece model\n", path);
    return e;
}

/* added_tokens.json ({"text": id}): USER_DEFINED, score -1000. */
static TernaryError sp_added_json(SpVocab *v, const char *dir) {
    char p[4096];
    snprintf(p, sizeof(p), "%s/added_tokens.json", dir);
    JsonValue *a = src_read_json(p, 1);
    TernaryError e = TN_OK;
    for (int i = 0; a && a->type == JV_OBJ && i < a->n && e == TN_OK; i++) {
        int id = json_id(&a->v[i], v->n);
        if (id >= 0) e = sp_set(v, id, a->keys[i], strlen(a->keys[i]), -1000.0f, TT_USER_DEFINED);
    }
    json_value_free(a);
    return e;
}

/* tokenizer_config.json's added_tokens_decoder ({"id": {content, special}}).
 * phi3 = 0: _create_vocab_sentencepiece (CONTROL when special or
 * does_token_look_special, else USER_DEFINED with U+2581 as spaces);
 * phi3 = 1: Phi3MiniModel.set_vocab (CONTROL when special, content as is). */
static TernaryError sp_added_decoder(SpVocab *v, const JsonValue *tc, int phi3) {
    const JsonValue *d = tc ? json_value_get(tc, "added_tokens_decoder") : NULL;
    TernaryError e = TN_OK;
    for (int i = 0; d && d->type == JV_OBJ && i < d->n && e == TN_OK; i++) {
        char *end = NULL;
        long id = strtol(d->keys[i], &end, 10);
        const JsonValue *c = json_value_get(&d->v[i], "content");
        const JsonValue *sp = json_value_get(&d->v[i], "special");
        if (!end || *end || id < 0 || id >= v->n || !c || c->type != JV_STR) continue;
        int special = sp && sp->type == JV_BOOL && sp->b;
        if (special || (!phi3 && looks_special(c->s))) {
            e = sp_set(v, (int)id, c->s, c->len, -1000.0f, TT_CONTROL);
            continue;
        }
        if (phi3) {
            e = sp_set(v, (int)id, c->s, c->len, -1000.0f, TT_USER_DEFINED);
            continue;
        }
        /* U+2581 -> ' ' */
        char *t = (char *)malloc(c->len + 1);
        if (!t) return TN_ERR_OOM;
        size_t n = 0;
        for (size_t k = 0; k < c->len; k++) {
            if (k + 2 < c->len && (uint8_t)c->s[k] == 0xE2 && (uint8_t)c->s[k + 1] == 0x96 &&
                (uint8_t)c->s[k + 2] == 0x81) {
                t[n++] = ' ';
                k += 2;
            } else
                t[n++] = c->s[k];
        }
        e = sp_set(v, (int)id, t, n, -1000.0f, TT_USER_DEFINED);
        free(t);
    }
    return e;
}

/* Phi3MiniModel.set_vocab, last step: tokenizer.json's added_tokens. */
static TernaryError sp_added_tokenizer_json(SpVocab *v, const JsonValue *tj) {
    const JsonValue *added = tj ? json_value_get(tj, "added_tokens") : NULL;
    TernaryError e = TN_OK;
    for (int i = 0; added && added->type == JV_ARR && i < added->n && e == TN_OK; i++) {
        const JsonValue *c = json_value_get(&added->v[i], "content");
        const JsonValue *sp = json_value_get(&added->v[i], "special");
        int id = json_id(json_value_get(&added->v[i], "id"), v->n);
        if (id < 0 || !c || c->type != JV_STR) continue;
        e = sp_set(v, id, c->s, c->len, -1000.0f,
                   sp && sp->type == JV_BOOL && sp->b ? TT_CONTROL : TT_USER_DEFINED);
    }
    return e;
}

/* tokenizer.ggml.* for a SentencePiece model (model "llama", pre "default",
 * no merges). */
static TernaryError sp_build(SrcModel *m, const char *dir, const JsonValue *tj, const JsonValue *tc,
                             int vocab_size, const char *arch) {
    SpVocab v;
    memset(&v, 0, sizeof(v));
    v.n = vocab_size;
    v.tok = (char **)calloc((size_t)vocab_size, sizeof(char *));
    v.score = (float *)src_own(m, malloc((size_t)vocab_size * sizeof(float)));
    v.type = (int32_t *)src_own(m, malloc((size_t)vocab_size * sizeof(int32_t)));
    if (!v.tok || !v.score || !v.type) {
        free(v.tok);
        return TN_ERR_OOM;
    }
    for (int i = 0; i < vocab_size; i++) {
        v.score[i] = -10000.0f;
        v.type[i] = TT_UNUSED;
    }
    char p[4096];
    snprintf(p, sizeof(p), "%s/tokenizer.model", dir);
    const int phi3 = strcmp(arch, "phi3") == 0;
    TernaryError e = sp_read_model(&v, p);
    if (e == TN_OK) e = sp_added_json(&v, dir);
    if (e == TN_OK) e = sp_added_decoder(&v, tc, phi3);
    if (e == TN_OK && phi3) e = sp_added_tokenizer_json(&v, tj);
    SrcStrArray a;
    memset(&a, 0, sizeof(a));
    for (int i = 0; e == TN_OK && i < vocab_size; i++) {
        char pad[32];
        const char *s = v.tok[i];
        if (!s) {
            snprintf(pad, sizeof(pad), "[PAD%d]", i);
            s = pad;
        }
        if (src_strarr_push(&a, s, strlen(s))) e = TN_ERR_OOM;
    }
    sp_free(&v);
    if (e != TN_OK) {
        free(a.b);
        return e;
    }
    if (!src_own(m, a.b)) return TN_ERR_OOM;
    if (src_meta_str(m, "tokenizer.ggml.model", "llama") ||
        src_meta_str(m, "tokenizer.ggml.pre", "default") ||
        src_meta_array(m, "tokenizer.ggml.tokens", GGUF_VAL_STRING, a.b, a.count) ||
        src_meta_array(m, "tokenizer.ggml.scores", GGUF_VAL_FLOAT32, v.score,
                       (uint64_t)vocab_size) ||
        src_meta_array(m, "tokenizer.ggml.token_type", GGUF_VAL_INT32, v.type,
                       (uint64_t)vocab_size))
        return TN_ERR_TOKENIZER_LOAD;
    return TN_OK;
}

/* tokenizer.ggml.add_space_prefix: conversion/llama.py copies
 * tokenizer_config.json's add_prefix_space; Gemma 2 always writes false. */
static TernaryError write_space_prefix(SrcModel *m, const JsonValue *tc, const char *arch) {
    const JsonValue *aps = tc ? json_value_get(tc, "add_prefix_space") : NULL;
    int bad = 0;
    if (strcmp(arch, "gemma2") == 0)
        bad = src_meta_bool(m, "tokenizer.ggml.add_space_prefix", 0);
    else if (strcmp(arch, "llama") == 0 && aps && aps->type == JV_BOOL)
        bad = src_meta_bool(m, "tokenizer.ggml.add_space_prefix", aps->b);
    return bad ? TN_ERR_TOKENIZER_LOAD : TN_OK;
}

/* SpecialVocab._parse_pre_tokenizer: a Metaspace's prepend_scheme. */
static TernaryError write_metaspace(SrcModel *m, const JsonValue *tj) {
    const JsonValue *ms = pre_find(json_value_get(tj, "pre_tokenizer"), "Metaspace");
    const JsonValue *ps = ms ? json_value_get(ms, "prepend_scheme") : NULL;
    if (!ps || ps->type != JV_STR) return TN_OK;
    return src_meta_str(m, "tokenizer.ggml.metaspace.prepend_scheme", ps->s) ? TN_ERR_TOKENIZER_LOAD
                                                                             : TN_OK;
}

/* ── WordPiece (BERT) ────────────────────────────────────────────────────── */

/* BertModel.set_vocab: the vocabulary in llama.cpp's "phantom space" form
 * (CONTROL tokens as they are, "##x" as "x", any other "w" as U+2581 "w"),
 * model "bert". Its pre-tokenizer name is not used for WordPiece. */
static TernaryError wpm_build(SrcModel *m, Vocab *vb, const JsonValue *tj) {
    TernaryError e = vocab_fill(m, vb, tj);
    for (int i = 0; e == TN_OK && i < vb->n; i++) {
        /* get_vocab_base pads first ([PAD<i>], UNUSED), so padding gets the
         * phantom space too. */
        if (!vb->tok[i]) {
            char *pad = (char *)src_own(m, malloc(32));
            if (!pad) return TN_ERR_OOM;
            snprintf(pad, 32, "[PAD%d]", i);
            vb->tok[i] = pad;
            vb->type[i] = TT_UNUSED;
        }
        const char *t = vb->tok[i];
        if (vb->type[i] == TT_CONTROL) continue;
        size_t len = strlen(t);
        char *o = (char *)src_own(m, malloc(len + 4));
        if (!o) return TN_ERR_OOM;
        if (len >= 2 && t[0] == '#' && t[1] == '#')
            memcpy(o, t + 2, len - 1);
        else {
            memcpy(o, "\xe2\x96\x81", 3);
            memcpy(o + 3, t, len + 1);
        }
        vb->tok[i] = o;
    }
    if (e == TN_OK && (src_meta_str(m, "tokenizer.ggml.model", "bert") ||
                       src_meta_str(m, "tokenizer.ggml.pre", "default")))
        e = TN_ERR_TOKENIZER_LOAD;
    if (e == TN_OK) e = write_vocab(m, vb);
    return e;
}

/* ── Entry ───────────────────────────────────────────────────────────────── */

TernaryError hf_tokenizer_build(SrcModel *m, const char *dir, const JsonValue *cfg, int vocab_size,
                                const char *arch) {
    char p[4096];
    snprintf(p, sizeof(p), "%s/tokenizer.json", dir);
    errno = 0;
    JsonValue *tj = src_read_json(p, 1);
    if (!tj && errno != ENOENT) return TN_ERR_TOKENIZER_LOAD; /* unreadable, not missing */
    if (!tj) {
        fprintf(stderr,
                "[hf-tok] %s: no readable tokenizer.json; the model loads without a "
                "tokenizer\n",
                dir);
        return TN_OK;
    }
    snprintf(p, sizeof(p), "%s/tokenizer_config.json", dir);
    JsonValue *tc = src_read_json(p, 1);
    TernaryError e = TN_OK;
    snprintf(p, sizeof(p), "%s/tokenizer.model", dir);
    errno = 0;
    const int has_spm = src_regular_file(p);
    if (!has_spm && errno != ENOENT) {
        json_value_free(tc);
        json_value_free(tj);
        return TN_ERR_TOKENIZER_LOAD;
    }
    if (has_spm) {
        /* The converter prefers tokenizer.model, except where a model class
         * reads tokenizer.json (Phi-4's GPT2Tokenizer). */
        const JsonValue *cls = tc ? json_value_get(tc, "tokenizer_class") : NULL;
        if (!json_value_is_str(cls, "GPT2Tokenizer")) {
            e = sp_build(m, dir, tj, tc, vocab_size, arch);
            if (e == TN_OK) e = write_specials(m, tj, tc, cfg, vocab_size, arch);
            if (e == TN_OK) e = write_template(m, dir, tc);
            if (e == TN_OK) e = write_normalizer(m, tj);
            if (e == TN_OK) e = write_metaspace(m, tj);
            if (e == TN_OK) e = write_space_prefix(m, tc, arch);
            json_value_free(tc);
            json_value_free(tj);
            return e;
        }
    }
    const JsonValue *model = json_value_get(tj, "model");
    const char *pre = NULL;
    const int wpm = model && json_value_is_str(json_value_get(model, "type"), "WordPiece");
    if (!model || (!wpm && !json_value_is_str(json_value_get(model, "type"), "BPE"))) {
        fprintf(stderr, "[hf-tok] tokenizer.json: only BPE and WordPiece models are read so far\n");
        e = TN_ERR_TOKENIZER_LOAD;
    } else if (!wpm && !(pre = pre_name(tj))) {
        e = TN_ERR_TOKENIZER_LOAD;
    }
    Vocab vb;
    memset(&vb, 0, sizeof(vb));
    vb.n = vocab_size;
    if (e == TN_OK) {
        vb.tok = (const char **)calloc((size_t)vocab_size, sizeof(char *));
        vb.type = (int32_t *)src_own(m, calloc((size_t)vocab_size, sizeof(int32_t)));
        if (!vb.tok || !vb.type) e = TN_ERR_OOM;
    }
    if (e == TN_OK && wpm) {
        e = wpm_build(m, &vb, tj);
    } else if (e == TN_OK) {
        e = vocab_fill(m, &vb, tj);
        if (e == TN_OK && (src_meta_str(m, "tokenizer.ggml.model", "gpt2") ||
                           src_meta_str(m, "tokenizer.ggml.pre", pre)))
            e = TN_ERR_TOKENIZER_LOAD;
        if (e == TN_OK) e = write_vocab(m, &vb);
        if (e == TN_OK) e = write_merges(m, tj);
    }
    if (e == TN_OK) e = write_specials(m, tj, tc, cfg, vocab_size, arch);
    if (e == TN_OK) e = write_template(m, dir, tc);
    if (e == TN_OK) e = write_normalizer(m, tj);
    if (e == TN_OK) e = write_space_prefix(m, tc, arch);
    free(vb.tok);
    json_value_free(tc);
    json_value_free(tj);
    return e;
}
