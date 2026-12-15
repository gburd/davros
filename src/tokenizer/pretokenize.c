#include "tokenizer/pretokenize.h"
#include "tokenizer/unicode.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ── Code points ───────────────────────────────────────────────────────── */

#define OUT_OF_RANGE 0xFFFFFFFFu

typedef struct {
    uint32_t *cp;      /* code points (malformed UTF-8 bytes: U+FFFD, as llama.cpp) */
    uint16_t *fl;      /* tn_uni_flags of each code point */
    size_t   *off;     /* byte offset of each code point (n + 1 entries) */
    size_t    n;
} Cpts;

static int cpts_decode(Cpts *c, const char *s, size_t len) {
    c->cp = (uint32_t *)malloc((len + 1) * sizeof(uint32_t));
    c->fl = (uint16_t *)malloc((len + 1) * sizeof(uint16_t));
    c->off = (size_t *)malloc((len + 1) * sizeof(size_t));
    c->n = 0;
    if (!c->cp || !c->fl || !c->off) { free(c->cp); free(c->fl); free(c->off); return -1; }
    for (size_t i = 0; i < len;) {
        size_t k;
        uint32_t v = tn_utf8_decode(s + i, len - i, &k);
        c->off[c->n] = i;
        c->fl[c->n] = (uint16_t)tn_uni_flags(v);
        c->cp[c->n++] = v;
        i += k;
    }
    c->off[c->n] = len;
    return 0;
}

static void cpts_free(Cpts *c) { free(c->cp); free(c->fl); free(c->off); }

/* ── Character classes (llama.cpp unicode_cpt_flags) ───────────────────── */

enum {
    F_LETTER = TN_UNI_LETTER, F_NUMBER = TN_UNI_NUMBER, F_SPACE = TN_UNI_WHITESPACE,
    F_PUNCT = TN_UNI_PUNCT, F_MARK = TN_UNI_MARK, F_SYMBOL = TN_UNI_SYMBOL
};

/* ── Splitter state ────────────────────────────────────────────────────── */

typedef struct {
    const Cpts *c;
    size_t ini, end;        /* code-point range of the fragment being split */
    size_t prev;            /* end of the last emitted piece */
    size_t *out;            /* piece lengths in code points */
    int n, cap, overflow;
} Split;

static uint32_t get_cp(const Split *s, size_t pos) {
    return (pos >= s->ini && pos < s->end) ? s->c->cp[pos] : OUT_OF_RANGE;
}
/* 0 outside the fragment, as llama.cpp's unicode_cpt_flags{} */
static int get_fl(const Split *s, size_t pos) {
    return (pos >= s->ini && pos < s->end) ? s->c->fl[pos] : 0;
}

static size_t add_tok(Split *s, size_t end) {
    size_t len = end - s->prev;
    if (len > 0) {
        if (s->n < s->cap) s->out[s->n++] = len;
        else s->overflow = 1;
    }
    s->prev = end;
    return len;
}

static uint32_t lower(uint32_t c) { return tn_uni_tolower(c); }

/* Contractions 's 't 're 've 'm 'll 'd (case-insensitive when ci). Returns the
 * match length or 0. */
static size_t contraction(const Split *s, size_t pos, int ci) {
    if (get_cp(s, pos) != '\'' || pos + 1 >= s->end) return 0;
    uint32_t a = ci ? lower(get_cp(s, pos + 1)) : get_cp(s, pos + 1);
    if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
    if (pos + 2 < s->end) {
        uint32_t b = ci ? lower(get_cp(s, pos + 2)) : get_cp(s, pos + 2);
        if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return 3;
    }
    return 0;
}

/* llama.cpp unicode_regex_split_custom_gpt2:
 *   's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S) (and \s+) */
static void split_gpt2(Split *s) {
    for (size_t pos = s->ini; pos < s->end;) {
        uint32_t cpt = get_cp(s, pos);
        int fl = get_fl(s, pos);
        size_t k = contraction(s, pos, 0);
        if (k) { pos += add_tok(s, pos + k); continue; }
        int fl2 = (cpt == ' ') ? get_fl(s, pos + 1) : fl;
        if (fl2 & F_LETTER) {
            pos += (cpt == ' ');
            while (fl2 & F_LETTER) fl2 = get_fl(s, ++pos);
            add_tok(s, pos);
            continue;
        }
        if (fl2 & F_NUMBER) {
            pos += (cpt == ' ');
            while (fl2 & F_NUMBER) fl2 = get_fl(s, ++pos);
            add_tok(s, pos);
            continue;
        }
        if (!(fl2 & (F_SPACE | F_LETTER | F_NUMBER)) && fl2) {
            pos += (cpt == ' ');
            while (!(fl2 & (F_SPACE | F_LETTER | F_NUMBER)) && fl2) fl2 = get_fl(s, ++pos);
            add_tok(s, pos);
            continue;
        }
        size_t nws = 0;
        while (get_fl(s, pos + nws) & F_SPACE) nws++;
        if (nws > 1 && get_cp(s, pos + nws) != OUT_OF_RANGE) { pos += nws - 1; add_tok(s, pos); continue; }
        if (nws > 0) { pos += nws; add_tok(s, pos); continue; }
        add_tok(s, ++pos);
    }
}

/* llama.cpp unicode_regex_split_custom_llama3 (max_digits = 3), _qwen2
 * (max_digits = 1) and _qwen35 (marks join letter runs):
 *   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,max}|
 *   ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+ */
static void split_llama3(Split *s, int max_digits, int marks) {
    const int word = marks ? (F_LETTER | F_MARK) : F_LETTER;
    for (size_t pos = s->ini; pos < s->end;) {
        uint32_t cpt = get_cp(s, pos);
        int fl = get_fl(s, pos);
        size_t k = contraction(s, pos, 1);
        if (k) { pos += add_tok(s, pos + k); continue; }
        if (!(cpt == '\r' || cpt == '\n' || (fl & F_NUMBER))) {
            if ((fl & word) || (get_fl(s, pos + 1) & word)) {
                pos++;
                while (get_fl(s, pos) & word) pos++;
                add_tok(s, pos);
                continue;
            }
        }
        if (fl & F_NUMBER) {
            size_t ini = pos;
            while (get_fl(s, pos) & F_NUMBER) {
                if (++pos - ini >= (size_t)max_digits) { add_tok(s, pos); ini = pos; }
            }
            add_tok(s, pos);
            continue;
        }
        int fl2 = (cpt == ' ') ? get_fl(s, pos + 1) : fl;
        if (!(fl2 & (F_SPACE | word | F_NUMBER)) && fl) {
            pos += (cpt == ' ');
            while (!(fl2 & (F_SPACE | word | F_NUMBER)) && fl2) fl2 = get_fl(s, ++pos);
            uint32_t c2 = get_cp(s, pos);
            while (c2 == '\r' || c2 == '\n') c2 = get_cp(s, ++pos);
            add_tok(s, pos);
            continue;
        }
        size_t nws = 0, last_rn = 0;
        while (get_fl(s, pos + nws) & F_SPACE) {
            uint32_t c2 = get_cp(s, pos + nws);
            if (c2 == '\r' || c2 == '\n') last_rn = pos + nws + 1;
            nws++;
        }
        if (last_rn > 0) { pos = last_rn; add_tok(s, pos); continue; }
        if (nws > 1 && get_cp(s, pos + nws) != OUT_OF_RANGE) { pos += nws - 1; add_tok(s, pos); continue; }
        if (nws > 0) { pos += nws; add_tok(s, pos); continue; }
        add_tok(s, ++pos);
    }
}

/* llama.cpp's TEKKEN regex ("tekken", "pixtral"; Mistral Nemo, Nemotron-H),
 * 2026-11-17:
 *   [^\r\n\p{L}\p{N}]?U*L+ | [^\r\n\p{L}\p{N}]?U+L* | \p{N} |
 *    ?[^\s\p{L}\p{N}]+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+
 * where U = a letter or mark other than a-z and L = a letter or mark other
 * than A-Z. llama.cpp runs it through std::regex on the "collapsed" text,
 * where every non-ASCII code point is replaced by its category byte, so a
 * non-ASCII letter counts as both U and L (no case), and a mark too. */
static int tk_letter(const Split *s, size_t pos) { return (get_fl(s, pos) & (F_LETTER | F_MARK)) != 0; }
static int tk_upper(const Split *s, size_t pos) {   /* U: not a-z */
    uint32_t c = get_cp(s, pos);
    return tk_letter(s, pos) && !(c >= 'a' && c <= 'z');
}
static int tk_lower(const Split *s, size_t pos) {   /* L: not A-Z */
    uint32_t c = get_cp(s, pos);
    return tk_letter(s, pos) && !(c >= 'A' && c <= 'Z');
}

/* Length of U*L+ (lazy = 0) or U+L* (lazy = 1) at pos, leftmost-longest
 * as a backtracking matcher takes it: greedy U run, then L run, backing
 * off the U run until the pattern holds. 0 when no match. */
static size_t tk_word(const Split *s, size_t pos, int second) {
    size_t u = 0;
    while (tk_upper(s, pos + u)) u++;
    for (size_t k = u + 1; k-- > 0;) {        /* k = U chars taken, greedy first */
        if (second && k == 0) break;
        size_t l = 0;
        while (tk_lower(s, pos + k + l)) l++;
        if (second || l > 0) return k + l;
    }
    return 0;
}

/* (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])? at pos: its length. */
static size_t g4_contraction(const Split *s, size_t pos) {
    if (get_cp(s, pos) != '\'') return 0;
    uint32_t a = get_cp(s, pos + 1), b = get_cp(s, pos + 2);
    a = (a >= 'A' && a <= 'Z') ? a + 32 : a;
    b = (b >= 'A' && b <= 'Z') ? b + 32 : b;
    if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
    if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return 3;
    return 0;
}

/* gpt4o = 0: TEKKEN. gpt4o = 1: llama.cpp's GPT4O regex (2026-11-20; Phi-4,
 * GPT-OSS, Llama 4), the same alternatives except that each word takes an
 * optional English contraction and numbers go in runs of up to three. */
static void split_tekken_ex(Split *s, int gpt4o) {
    for (size_t pos = s->ini; pos < s->end;) {
        uint32_t cpt = get_cp(s, pos);
        int fl = get_fl(s, pos);
        /* alternatives 1-2: an optional prefix char, then a word */
        size_t pre = (pos < s->end && !(fl & (F_LETTER | F_NUMBER)) && cpt != '\r' && cpt != '\n') ? 1 : 0;
        /* ECMAScript order: alternative 1 with the prefix, then without
         * it, then alternative 2 the same way */
        size_t w = 0;
        for (int alt = 0; alt < 2 && !w; alt++)
            for (size_t p = pre + 1; p-- > 0 && !w;) {
                size_t a = tk_word(s, pos + p, alt);
                if (a) w = p + a;
            }
        if (w && gpt4o) w += g4_contraction(s, pos + w);
        if (w) { pos += add_tok(s, pos + w); continue; }
        if (fl & F_NUMBER) {
            size_t nd = 1;
            while (gpt4o && nd < 3 && (get_fl(s, pos + nd) & F_NUMBER)) nd++;
            pos += add_tok(s, pos + nd);
            continue;
        }
        /* ` ?[^\s\p{L}\p{N}]+[\r\n/]*` */
        int fl2 = (cpt == ' ') ? get_fl(s, pos + 1) : fl;
        if (!(fl2 & (F_SPACE | F_LETTER | F_NUMBER)) && fl2) {
            pos += (cpt == ' ');
            while (!(fl2 & (F_SPACE | F_LETTER | F_NUMBER)) && fl2) fl2 = get_fl(s, ++pos);
            uint32_t c2 = get_cp(s, pos);
            while (c2 == '\r' || c2 == '\n' || c2 == '/') c2 = get_cp(s, ++pos);
            add_tok(s, pos);
            continue;
        }
        /* \s*[\r\n]+ | \s+(?!\S) | \s+ */
        size_t nws = 0, last_rn = 0;
        while (get_fl(s, pos + nws) & F_SPACE) {
            uint32_t c2 = get_cp(s, pos + nws);
            if (c2 == '\r' || c2 == '\n') last_rn = pos + nws + 1;
            nws++;
        }
        if (last_rn > 0) { pos = last_rn; add_tok(s, pos); continue; }
        if (nws > 1 && get_cp(s, pos + nws) != OUT_OF_RANGE) { pos += nws - 1; add_tok(s, pos); continue; }
        if (nws > 0) { pos += nws; add_tok(s, pos); continue; }
        add_tok(s, ++pos);
    }
}

static void split_tekken(Split *s) { split_tekken_ex(s, 0); }
static void split_gpt4o(Split *s) { split_tekken_ex(s, 1); }

/* llama.cpp's unicode_cpt_is_han: the CJK ideograph blocks. */
static int is_han(uint32_t c) {
    return (c >= 0x4E00 && c <= 0x9FFF) || (c >= 0x3400 && c <= 0x4DBF) ||
           (c >= 0x20000 && c <= 0x2A6DF) || (c >= 0x2A700 && c <= 0x2EBEF) ||
           (c >= 0xF900 && c <= 0xFAFF) || (c >= 0x2F800 && c <= 0x2FA1F);
}

static int k2_letter(const Split *s, size_t pos) {
    return (get_fl(s, pos) & F_LETTER) && !is_han(get_cp(s, pos));
}

/* llama.cpp unicode_regex_split_custom_kimi_k2 ("kimi-k2", 2026-12-07), the
 * hand-written form of tokenization_kimi.py's regex:
 *   \p{Han}+ | [^\r\n\p{L}\p{N}]?<letters but Han>+ with a contraction? |
 *   \p{N}{1,3} |  ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
 * Note that its letter runs test \p{L} only (no marks), as llama.cpp's code
 * does, although the regex it names also takes \p{M}. */
static void split_kimi_k2(Split *s) {
    for (size_t pos = s->ini; pos < s->end;) {
        uint32_t cpt = get_cp(s, pos);
        int fl = get_fl(s, pos);
        if (is_han(cpt)) {
            while (is_han(get_cp(s, pos))) pos++;
            add_tok(s, pos);
            continue;
        }
        /* One leading character that is not \r, \n, a letter or a number,
         * then the letters (Han excluded) and an optional contraction. */
        int lead = !(cpt == '\r' || cpt == '\n' || (fl & (F_LETTER | F_NUMBER)));
        if (k2_letter(s, pos) || (lead && k2_letter(s, pos + 1))) {
            if (lead) pos++;
            while (k2_letter(s, pos)) pos++;
            pos += contraction(s, pos, 1);
            add_tok(s, pos);
            continue;
        }
        if (fl & F_NUMBER) {
            size_t ini = pos;
            while (get_fl(s, pos) & F_NUMBER) {
                if (++pos - ini >= 3) { add_tok(s, pos); ini = pos; }
            }
            add_tok(s, pos);
            continue;
        }
        int fl2 = (cpt == ' ') ? get_fl(s, pos + 1) : fl;
        if (!(fl2 & (F_SPACE | F_LETTER | F_NUMBER)) && fl2) {
            pos += (cpt == ' ');
            while (!(fl2 & (F_SPACE | F_LETTER | F_NUMBER)) && fl2) fl2 = get_fl(s, ++pos);
            uint32_t c2 = get_cp(s, pos);
            while (c2 == '\r' || c2 == '\n') c2 = get_cp(s, ++pos);
            add_tok(s, pos);
            continue;
        }
        size_t nws = 0, last_rn = 0;
        while (get_fl(s, pos + nws) & F_SPACE) {
            uint32_t c2 = get_cp(s, pos + nws);
            if (c2 == '\r' || c2 == '\n') last_rn = pos + nws + 1;
            nws++;
        }
        if (last_rn > 0) {
            pos = last_rn;
        } else if (nws > 1 && get_cp(s, pos + nws) != OUT_OF_RANGE) {
            pos += nws - 1;
        } else {
            pos += nws > 0 ? nws : 1;
        }
        add_tok(s, pos);
    }
}

/* llama.cpp unicode_regex_split_custom_newlines: [^\n]+|[\n]+ */
static void split_newlines(Split *s) {
    for (size_t pos = s->ini; pos < s->end;) {
        int nl = get_cp(s, pos) == '\n';
        while (pos < s->end && (get_cp(s, pos) == '\n') == nl) pos++;
        add_tok(s, pos);
    }
}

/* ── Single-alternative patterns, matched like std::regex_search ──────────
 * llama.cpp runs these through std::regex: each match becomes a piece and
 * the text between matches stays as its own pieces. The \p{..} classes
 * there use the collapsed text, where a non-ASCII code point only keeps its
 * category, so \p{P}+ there equals the flag test here. */

/* DeepSeek-LLM letter class (llama-vocab.cpp LLAMA_VOCAB_PRE_TYPE_DEEPSEEK_LLM):
 * explicit ranges, not \p{L}. */
static const uint32_t DS_LETTERS[][2] = {
    {0x0041,0x005A},{0x0061,0x007A},{0x00B5,0x00B5},{0x00C0,0x00D6},{0x00D8,0x00F6},{0x00F8,0x01BA},
    {0x01BC,0x01BF},{0x01C4,0x0293},{0x0295,0x02AF},{0x0370,0x0373},{0x0376,0x0377},{0x037B,0x037D},
    {0x037F,0x037F},{0x0386,0x0386},{0x0388,0x038A},{0x038C,0x038C},{0x038E,0x03A1},{0x03A3,0x03F5},
    {0x03F7,0x0481},{0x048A,0x052F},{0x0531,0x0556},{0x10A0,0x10C5},{0x13A0,0x13F5},{0x13F8,0x13FD},
    {0x1C90,0x1CBA},{0x1CBD,0x1CBF},{0x1D00,0x1D2B},{0x1D6B,0x1D77},{0x1D79,0x1D9A},{0x1E00,0x1F15},
    {0x1F18,0x1F1D},{0x1F20,0x1F45},{0x1F48,0x1F4D},{0x1F50,0x1F57},{0x1F59,0x1F59},{0x1F5B,0x1F5B},
    {0x1F5D,0x1F5D},{0x1F5F,0x1F7D},{0x1F80,0x1FB4},{0x1FB6,0x1FBC},{0x1FBE,0x1FBE},{0x1FC2,0x1FC4},
    {0x1FC6,0x1FCC},{0x1FD0,0x1FD3},{0x1FD6,0x1FDB},{0x1FE0,0x1FEC},{0x1FF2,0x1FF4},{0x1FF6,0x1FFC},
    {0x2102,0x2102},{0x2107,0x2107},{0x210A,0x2113},{0x2115,0x2115},{0x2119,0x211D},{0x2124,0x2124},
    {0x2126,0x2126},{0x2128,0x2128},{0x212A,0x212D},{0x212F,0x2134},{0x2139,0x2139},{0x213C,0x213F},
    {0x2145,0x2149},{0x214E,0x214E},{0x2183,0x2184},{0x2C00,0x2C7B},{0x2C7E,0x2CE4},{0x2CEB,0x2CEE},
    {0x2CF2,0x2CF3},{0xA640,0xA66D},{0xA680,0xA69B},{0xA722,0xA76F},{0xA771,0xA787},{0xA78B,0xA78E},
    {0xAB70,0xABBF},{0xFB00,0xFB06},{0xFB13,0xFB17},{0xFF21,0xFF3A},{0xFF41,0xFF5A},{0x10400,0x1044F},
    {0x104B0,0x104D3},{0x104D8,0x104FB},{0x10C80,0x10CB2},{0x10CC0,0x10CF2},{0x118A0,0x118DF},
    {0x1E900,0x1E943},
};

static int ds_letter(uint32_t c) {
    for (size_t i = 0; i < sizeof(DS_LETTERS) / sizeof(DS_LETTERS[0]); i++)
        if (c >= DS_LETTERS[i][0] && c <= DS_LETTERS[i][1]) return 1;
    return 0;
}

/* [!-/:-~！-／：-～‘-‟　-。] */
static int ds_punct(uint32_t c) {
    return (c >= 0x21 && c <= 0x2F) || (c >= 0x3A && c <= 0x7E) || (c >= 0xFF01 && c <= 0xFF0F) ||
           (c >= 0xFF1A && c <= 0xFF5E) || (c >= 0x2018 && c <= 0x201F) || (c >= 0x3000 && c <= 0x3002);
}

/* [一-龥ࠀ-一가-퟿] */
static int ds_cjk(uint32_t c) {
    return (c >= 0x4E00 && c <= 0x9FA5) || (c >= 0x0800 && c <= 0x4E00) || (c >= 0xAC00 && c <= 0xD7FF);
}

/* std::regex \s: ASCII whitespace; llama.cpp maps other Unicode whitespace
 * to \v before matching, so it counts too, and never matches an explicit
 * code-point range. */
static int re_space(const Split *s, size_t pos) { return (get_fl(s, pos) & F_SPACE) != 0; }

/* deepseek-v3's second regex, [一-龥぀-ゟ゠-ヿ]+: two ranges, the kana ones adjacent. */
static int ds3_cjk(uint32_t c) {
    return (c >= 0x4E00 && c <= 0x9FA5) || (c >= 0x3040 && c <= 0x30FF);
}

static int ascii_alpha(uint32_t c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }

/* The 32 ASCII punctuation characters, [!-/:-@\[-`{-~]. */
static int ascii_punct(uint32_t c) {
    return (c >= 0x21 && c <= 0x2F) || (c >= 0x3A && c <= 0x40) || (c >= 0x5B && c <= 0x60) ||
           (c >= 0x7B && c <= 0x7E);
}

/* Length of the match at pos (0 = none) of deepseek-v3's third regex
 * (llama-vocab.cpp LLAMA_VOCAB_PRE_TYPE_DEEPSEEK3_LLM, 2026-12-07):
 *   [!-/:-@\[-`{-~][A-Za-z]+ | [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+ |
 *    ?[\p{P}\p{S}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
 * with the alternatives tried in order, as std::regex does. llama.cpp runs
 * it on the collapsed text, where an ASCII character keeps its own class:
 * \p{P} and \p{S} there split the 32 ASCII punctuation characters as
 * Unicode does, so the flag tests below equal its classes. */
static size_t ds3_words(const Split *s, size_t pos) {
    const int lm = F_LETTER | F_MARK, ps = F_PUNCT | F_SYMBOL;
    const uint32_t c = get_cp(s, pos);
    const int fl = get_fl(s, pos);
    size_t q = pos + 1;
    if (ascii_punct(c) && ascii_alpha(get_cp(s, q))) {
        while (ascii_alpha(get_cp(s, q))) q++;
        return q - pos;
    }
    /* A mark both leads and joins, so a mark at pos gives the same length
     * with or without the optional lead. */
    const int lead = c != OUT_OF_RANGE && c != '\r' && c != '\n' && !(fl & (F_LETTER | ps));
    if ((fl & lm) || (lead && (get_fl(s, q) & lm))) {
        while (get_fl(s, q) & lm) q++;
        return q - pos;
    }
    q = (c == ' ' && (get_fl(s, pos + 1) & ps)) ? pos + 1 : pos;
    if (get_fl(s, q) & ps) {
        while (get_fl(s, q) & ps) q++;
        while (get_cp(s, q) == '\r' || get_cp(s, q) == '\n') q++;
        return q - pos;
    }
    /* \s*[\r\n]+ ends after the run's last \r or \n; \s+(?!\S) leaves the
     * run's last space to the next match unless the piece ends there. */
    size_t nws = 0, last_rn = 0;
    while (re_space(s, pos + nws)) {
        const uint32_t c2 = get_cp(s, pos + nws);
        if (c2 == '\r' || c2 == '\n') last_rn = nws + 1;
        nws++;
    }
    if (last_rn > 0) return last_rn;
    if (nws > 1 && get_cp(s, pos + nws) != OUT_OF_RANGE) return nws - 1;
    return nws;
}

typedef enum {
    CLS_NUMBER_ONE,   /* \p{N} */
    CLS_NUMBER_RUN,   /* \p{N}+ */
    CLS_PUNCT_RUN,    /* [\p{P}\$\+<=>\^~\|]+ (default) */
    CLS_PUNCT_RUN_BQ, /* [\p{P}\$\+<=>\^~\|`]+ (falcon) */
    CLS_DIGIT3,       /* [0-9][0-9][0-9] */
    CLS_CR_LF,        /* [\r\n] */
    CLS_DS_LETTERS,   /* \s?[A-Za-zµÀ-Ö...]+ */
    CLS_DS_PUNCT,     /* \s?[!-/:-~！-／：-～‘-‟　-。]+ */
    CLS_TRAIL_SPACE,  /* \s+$ */
    CLS_DS_CJK,       /* [一-龥ࠀ-一가-퟿]+ */
    CLS_SP_LETTERS,   /* \s?\p{L}+ */
    CLS_SP_PUNCT,     /* \s?\p{P}+ */
    CLS_NUMBER_1_3,   /* \p{N}{1,3} */
    CLS_DS3_CJK,      /* [一-龥぀-ゟ゠-ヿ]+ */
    CLS_DS3_WORDS     /* deepseek-v3's third regex, see ds3_words() */
} ClassPat;

static int punct_ext(uint32_t d, int f, int backquote) {
    return (f & F_PUNCT) || d == '$' || d == '+' || d == '<' || d == '=' || d == '>' ||
           d == '^' || d == '~' || d == '|' || (backquote && d == '`');
}

/* Length of the match of p at pos (0 = none). */
static size_t cls_match(const Split *s, size_t pos, ClassPat p) {
    size_t q = pos;
    switch (p) {
    case CLS_NUMBER_ONE: return (get_fl(s, pos) & F_NUMBER) ? 1 : 0;
    case CLS_NUMBER_RUN: while (get_fl(s, q) & F_NUMBER) q++; return q - pos;
    case CLS_PUNCT_RUN:
    case CLS_PUNCT_RUN_BQ:
        while (q < s->end && punct_ext(get_cp(s, q), get_fl(s, q), p == CLS_PUNCT_RUN_BQ)) q++;
        return q - pos;
    case CLS_DIGIT3:
        for (int i = 0; i < 3; i++) {
            uint32_t d = get_cp(s, pos + (size_t)i);
            if (d < '0' || d > '9') return 0;
        }
        return 3;
    case CLS_CR_LF: { uint32_t c = get_cp(s, pos); return (c == '\r' || c == '\n') ? 1 : 0; }
    case CLS_DS_LETTERS:
    case CLS_DS_PUNCT:
    case CLS_SP_LETTERS:
    case CLS_SP_PUNCT: {
        /* \s? then one or more class members; the optional space backtracks
         * when no member follows it */
        if (q < s->end && re_space(s, q)) q++;
        size_t body = q;
        for (; q < s->end; q++) {
            uint32_t c = get_cp(s, q);
            int f = get_fl(s, q);
            int m = p == CLS_DS_LETTERS ? ds_letter(c) : p == CLS_DS_PUNCT ? ds_punct(c)
                  : p == CLS_SP_LETTERS ? (f & F_LETTER) != 0 : (f & F_PUNCT) != 0;
            if (!m || (f & F_SPACE)) break;
        }
        /* With no member after it, \s? backtracks to empty, and a space is
         * never a member: no match at pos. */
        return q > body ? q - pos : 0;
    }
    case CLS_DS_CJK:
        while (q < s->end && ds_cjk(get_cp(s, q)) && !re_space(s, q)) q++;
        return q - pos;
    case CLS_NUMBER_1_3:
        while (q - pos < 3 && (get_fl(s, q) & F_NUMBER)) q++;
        return q - pos;
    case CLS_DS3_CJK:
        while (ds3_cjk(get_cp(s, q))) q++;
        return q - pos;
    case CLS_DS3_WORDS: return ds3_words(s, pos);
    case CLS_TRAIL_SPACE: break;   /* split_class handles it */
    }
    return 0;
}

static void split_class(Split *s, ClassPat p) {
    if (p == CLS_TRAIL_SPACE) {
        /* \s+$: only the final whitespace run can match */
        size_t q = s->end;
        while (q > s->ini && re_space(s, q - 1)) q--;
        add_tok(s, q);
        add_tok(s, s->end);
        return;
    }
    for (size_t pos = s->ini; pos < s->end;) {
        size_t m = cls_match(s, pos, p);
        if (m > 0) {
            add_tok(s, pos);                 /* unmatched text before the match */
            pos += m;
            add_tok(s, pos);
        } else {
            pos++;
        }
    }
    add_tok(s, s->end);
}

/* ── Pipeline ──────────────────────────────────────────────────────────── */

typedef enum { STEP_GPT2, STEP_LLAMA3, STEP_QWEN2, STEP_QWEN35, STEP_NEWLINES, STEP_TEKKEN,
               STEP_GPT4O, STEP_KIMI_K2, STEP_CLASS } StepKind;
typedef struct { StepKind kind; ClassPat cls; } Step;

/* Runs one step over the current piece list (lengths in code points). */
static int run_step(const Cpts *c, Step st, size_t **pieces, int *n_pieces) {
    size_t cap = c->n + 1;
    size_t *out = (size_t *)malloc(cap * sizeof(size_t));
    if (!out) return -1;
    int n_out = 0;
    size_t start = 0;
    for (int i = 0; i < *n_pieces; i++) {
        Split s = { c, start, start + (*pieces)[i], start, out + n_out, 0, (int)(cap - (size_t)n_out), 0 };
        switch (st.kind) {
        case STEP_GPT2:     split_gpt2(&s); break;
        case STEP_LLAMA3:   split_llama3(&s, 3, 0); break;
        case STEP_QWEN2:    split_llama3(&s, 1, 0); break;
        case STEP_QWEN35:   split_llama3(&s, 1, 1); break;
        case STEP_NEWLINES: split_newlines(&s); break;
        case STEP_TEKKEN:   split_tekken(&s); break;
        case STEP_GPT4O:    split_gpt4o(&s); break;
        case STEP_KIMI_K2:  split_kimi_k2(&s); break;
        case STEP_CLASS:    split_class(&s, st.cls); break;
        }
        if (s.overflow) { free(out); return -1; }
        n_out += s.n;
        start += (*pieces)[i];
    }
    free(*pieces);
    *pieces = out;
    *n_pieces = n_out;
    return 0;
}

#define CLS(x) { STEP_CLASS, x }
#define RUN(x) { x, CLS_NUMBER_ONE }

/* Regex lists of llama-vocab.cpp llm_tokenizer_bpe, in order. */
static const Step P_DEFAULT[] = { CLS(CLS_PUNCT_RUN), RUN(STEP_GPT2), CLS(CLS_NUMBER_RUN), CLS(CLS_DIGIT3) };
static const Step P_GPT2[]    = { RUN(STEP_GPT2) };
static const Step P_LLAMA3[]  = { RUN(STEP_LLAMA3) };
static const Step P_QWEN2[]   = { RUN(STEP_QWEN2) };
static const Step P_QWEN35[]  = { RUN(STEP_QWEN35) };
static const Step P_SMOLLM[]  = { CLS(CLS_NUMBER_ONE), RUN(STEP_GPT2) };
static const Step P_FALCON[]  = { CLS(CLS_PUNCT_RUN_BQ), RUN(STEP_GPT2), CLS(CLS_DIGIT3) };
static const Step P_DS_LLM[]  = { CLS(CLS_CR_LF), CLS(CLS_DS_LETTERS), CLS(CLS_DS_PUNCT),
                                  CLS(CLS_TRAIL_SPACE), CLS(CLS_DS_CJK), CLS(CLS_NUMBER_RUN) };
static const Step P_DS_CODER[] = { CLS(CLS_CR_LF), CLS(CLS_SP_LETTERS), CLS(CLS_SP_PUNCT),
                                   CLS(CLS_DS_CJK), CLS(CLS_NUMBER_ONE) };
static const Step P_NEWLINES[] = { RUN(STEP_NEWLINES) };
static const Step P_TEKKEN[]   = { RUN(STEP_TEKKEN) };
static const Step P_GPT4O[]    = { RUN(STEP_GPT4O) };
static const Step P_DS_V3[]    = { CLS(CLS_NUMBER_1_3), CLS(CLS_DS3_CJK), CLS(CLS_DS3_WORDS) };
static const Step P_KIMI_K2[]  = { RUN(STEP_KIMI_K2) };

#define PIPE(a) a, (int)(sizeof(a) / sizeof(a[0]))

static const struct { PretokType type; const char *name; const Step *steps; int n; } PIPES[] = {
    { PRETOK_DEFAULT,        "default",        PIPE(P_DEFAULT) },
    { PRETOK_GPT2,           "gpt2",           PIPE(P_GPT2) },
    { PRETOK_LLAMA3,         "llama3",         PIPE(P_LLAMA3) },
    { PRETOK_QWEN2,          "qwen2",          PIPE(P_QWEN2) },
    { PRETOK_SMOLLM,         "smollm",         PIPE(P_SMOLLM) },
    { PRETOK_QWEN35,         "qwen35",         PIPE(P_QWEN35) },
    { PRETOK_FALCON,         "falcon",         PIPE(P_FALCON) },
    { PRETOK_DEEPSEEK_LLM,   "deepseek-llm",   PIPE(P_DS_LLM) },
    { PRETOK_DEEPSEEK_CODER, "deepseek-coder", PIPE(P_DS_CODER) },
    { PRETOK_NEWLINES,       "newlines",       PIPE(P_NEWLINES) },
    { PRETOK_TEKKEN,         "tekken",         PIPE(P_TEKKEN) },
    { PRETOK_GPT4O,          "gpt-4o",         PIPE(P_GPT4O) },
    { PRETOK_DEEPSEEK_V3,    "deepseek-v3",    PIPE(P_DS_V3) },
    { PRETOK_KIMI_K2,        "kimi-k2",        PIPE(P_KIMI_K2) },
};

int pretokenize(PretokType type, const char *text, size_t len,
                size_t *starts, size_t *lens, int max_frags) {
    if (!text || !starts || !lens || max_frags <= 0) return -1;
    if (len == 0) return 0;
    if (type == PRETOK_NONE) { starts[0] = 0; lens[0] = len; return 1; }

    const Step *steps = P_DEFAULT;
    int n_steps = (int)(sizeof(P_DEFAULT) / sizeof(P_DEFAULT[0]));
    for (size_t i = 0; i < sizeof(PIPES) / sizeof(PIPES[0]); i++)
        if (PIPES[i].type == type) { steps = PIPES[i].steps; n_steps = PIPES[i].n; }

    Cpts c;
    if (cpts_decode(&c, text, len) != 0) return -1;
    size_t *pieces = (size_t *)malloc(sizeof(size_t));
    if (!pieces) { cpts_free(&c); return -1; }
    pieces[0] = c.n;
    int n = 1;
    int rc = 0;
    for (int i = 0; i < n_steps && rc == 0; i++) rc = run_step(&c, steps[i], &pieces, &n);

    int out = -1;
    if (rc == 0 && n <= max_frags) {
        size_t cp = 0;
        for (int i = 0; i < n; i++) {
            starts[i] = c.off[cp];
            lens[i] = c.off[cp + pieces[i]] - c.off[cp];
            cp += pieces[i];
        }
        out = n;
    }
    free(pieces);
    cpts_free(&c);
    return out;
}

/* tokenizer.ggml.pre names (llama-vocab.cpp llama_vocab::impl::load) whose
 * regex list one of the pipelines above reproduces, with llama.cpp's per-name
 * options. */
static const struct { const char *name; PretokType type; int flags; } NAMES[] = {
    { "default", PRETOK_DEFAULT, 0 },
    /* LLAMA3 (ignore_merges, add_bos) */
    { "llama3", PRETOK_LLAMA3, PRETOK_F_IGNORE_MERGES | PRETOK_F_ADD_BOS },
    { "llama-v3", PRETOK_LLAMA3, PRETOK_F_IGNORE_MERGES | PRETOK_F_ADD_BOS },
    { "llama-bpe", PRETOK_LLAMA3, PRETOK_F_IGNORE_MERGES | PRETOK_F_ADD_BOS },
    { "falcon3", PRETOK_LLAMA3, PRETOK_F_IGNORE_MERGES | PRETOK_F_ADD_BOS },
    { "falcon-h1", PRETOK_LLAMA3, PRETOK_F_IGNORE_MERGES | PRETOK_F_ADD_BOS },
    { "midm-2.0", PRETOK_LLAMA3, PRETOK_F_IGNORE_MERGES | PRETOK_F_ADD_BOS },
    { "jina-v5-nano", PRETOK_LLAMA3, PRETOK_F_IGNORE_MERGES | PRETOK_F_ADD_BOS },
    { "lfm2", PRETOK_LLAMA3, PRETOK_F_IGNORE_MERGES | PRETOK_F_ADD_BOS },
    /* same regex as LLAMA3 (DBRX, SMAUG, CHATGLM4) */
    { "dbrx", PRETOK_LLAMA3, 0 },
    { "smaug-bpe", PRETOK_LLAMA3, 0 },
    { "chatglm-bpe", PRETOK_LLAMA3, 0 },
    { "glm4", PRETOK_LLAMA3, PRETOK_F_IGNORE_MERGES },
    { "glm5", PRETOK_LLAMA3, PRETOK_F_IGNORE_MERGES },
    /* TEKKEN (case-aware letter runs, single digits) */
    { "tekken", PRETOK_TEKKEN, PRETOK_F_IGNORE_MERGES | PRETOK_F_ADD_BOS },
    { "pixtral", PRETOK_TEKKEN, PRETOK_F_IGNORE_MERGES | PRETOK_F_ADD_BOS },
    { "gpt-4o", PRETOK_GPT4O, 0 }, { "llama4", PRETOK_GPT4O, 0 }, { "minimax-m2", PRETOK_GPT4O, 0 },
    { "inkling2", PRETOK_GPT4O, PRETOK_F_IGNORE_MERGES },
    /* GPT2, MPT, OLMO, JAIS, TRILLION, GRANITE_DOCLING */
    { "gpt-2", PRETOK_GPT2, 0 }, { "gpt2", PRETOK_GPT2, 0 }, { "phi-2", PRETOK_GPT2, 0 },
    { "jina-es", PRETOK_GPT2, 0 }, { "jina-de", PRETOK_GPT2, 0 }, { "gigachat", PRETOK_GPT2, 0 },
    { "jina-v2-es", PRETOK_GPT2, 0 }, { "jina-v2-de", PRETOK_GPT2, 0 }, { "a.x-4.0", PRETOK_GPT2, 0 },
    { "mellum", PRETOK_GPT2, 0 }, { "modern-bert", PRETOK_GPT2, 0 }, { "jina-v1-en", PRETOK_GPT2, 0 },
    { "jina-v2-code", PRETOK_GPT2, 0 }, { "roberta-bpe", PRETOK_GPT2, 0 }, { "exaone4", PRETOK_GPT2, 0 },
    { "mpt", PRETOK_GPT2, 0 }, { "olmo", PRETOK_GPT2, 0 }, { "jais", PRETOK_GPT2, 0 },
    { "trillion", PRETOK_GPT2, 0 }, { "granite-docling", PRETOK_GPT2, 0 },
    /* QWEN2, STABLELM2, HUNYUAN, SOLAR_OPEN, GROK_2 */
    { "qwen2", PRETOK_QWEN2, 0 }, { "deepseek-r1-qwen", PRETOK_QWEN2, 0 }, { "kormo", PRETOK_QWEN2, 0 },
    { "f2llmv2", PRETOK_QWEN2, 0 }, { "megrez", PRETOK_QWEN2, 0 }, { "stablelm2", PRETOK_QWEN2, 0 },
    { "hunyuan", PRETOK_QWEN2, 0 }, { "solar-open", PRETOK_QWEN2, 0 }, { "grok-2", PRETOK_QWEN2, 0 },
    { "qwen35", PRETOK_QWEN35, 0 }, { "qwen4", PRETOK_QWEN35, 0 },
    /* STARCODER, REFACT, COMMAND_R, SMOLLM, CODESHELL, EXAONE, MINERVA, MELLUM2 */
    { "smollm", PRETOK_SMOLLM, 0 }, { "starcoder", PRETOK_SMOLLM, 0 }, { "refact", PRETOK_SMOLLM, 0 },
    { "command-r", PRETOK_SMOLLM, 0 }, { "codeshell", PRETOK_SMOLLM, 0 }, { "exaone", PRETOK_SMOLLM, 0 },
    { "minerva-7b", PRETOK_SMOLLM, 0 }, { "mellum2", PRETOK_SMOLLM, 0 },
    { "falcon", PRETOK_FALCON, 0 },
    { "deepseek-llm", PRETOK_DEEPSEEK_LLM, 0 },
    { "deepseek-coder", PRETOK_DEEPSEEK_CODER, 0 },
    /* DEEPSEEK3_LLM, HUNYUAN_DENSE, JOYAI_LLM, HY_V4: one regex list */
    { "deepseek-v3", PRETOK_DEEPSEEK_V3, 0 }, { "hunyuan-dense", PRETOK_DEEPSEEK_V3, 0 },
    { "joyai-llm", PRETOK_DEEPSEEK_V3, 0 }, { "hy_v4", PRETOK_DEEPSEEK_V3, 0 },
    { "kimi-k2", PRETOK_KIMI_K2, 0 },
    /* SentencePiece-style BPE: newline split, spaces as U+2581, raw UTF-8 */
    { "gemma4", PRETOK_NEWLINES, PRETOK_F_SPM_STYLE | PRETOK_F_GEMMA4 | PRETOK_F_ADD_BOS },
    { "granite-embed-multi-311m", PRETOK_NEWLINES, PRETOK_F_SPM_STYLE | PRETOK_F_GEMMA4 | PRETOK_F_ADD_BOS },
    { "sarvam-moe", PRETOK_NEWLINES, PRETOK_F_SPM_STYLE },
    { "domyn-small", PRETOK_NEWLINES, PRETOK_F_SPM_STYLE },
    /* davros's name for a tokenizer.json with no pre-tokenizer and a
     * Prepend + Replace normalizer (hf_tokenizer.c): one word per fragment. */
    { "davros-spm-bpe", PRETOK_NONE, PRETOK_F_SPM_STYLE | PRETOK_F_PREPEND | PRETOK_F_ADD_BOS },
};

PretokType pretok_lookup(const char *pre, int *flags) {
    int f = 0;
    PretokType t = PRETOK_DEFAULT;
    if (pre && *pre) {
        f = PRETOK_F_UNKNOWN;
        for (size_t i = 0; i < sizeof(NAMES) / sizeof(NAMES[0]); i++)
            if (strcmp(pre, NAMES[i].name) == 0) { t = NAMES[i].type; f = NAMES[i].flags; break; }
    }
    if (flags) *flags = f;
    return t;
}

PretokType pretok_type_from_name(const char *pre) { return pretok_lookup(pre, NULL); }

const char *pretok_type_name(PretokType t) {
    if (t == PRETOK_NONE) return "none";
    for (size_t i = 0; i < sizeof(PIPES) / sizeof(PIPES[0]); i++)
        if (PIPES[i].type == t) return PIPES[i].name;
    return "default";
}
