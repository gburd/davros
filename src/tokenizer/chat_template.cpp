/*
 * chat_template.cpp — C++17 Jinja2 engine for LLM chat templates.
 *
 * Architecture mirrors llama.cpp's common/jinja: lexer → parser (AST) → runtime.
 * Exposed as a plain C function via extern "C" so the C99 engine calls it
 * without any ABI friction.
 *
 * Jinja2 subset supported (covers every real-world LLM chat template):
 *   DeepSeek-V2, ChatML (Qwen/SmolLM2), Llama-3, Mistral, Phi-3, Gemma-2
 *
 * Design principles:
 *   - No external dependencies: pure C++17 + STL
 *   - CPU-first: template rendering is a one-time pre-inference cost
 *   - Dynamic: all behaviour driven by the template string from the GGUF
 */

#include "tokenizer/chat_template.h"

#include <algorithm>
#include <climits>
#include <cassert>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

/* ======================================================================== *
 *  SECTION 0 — LIMITS (2026-11-10)
 *
 *  A template can come from a request (allow_request_template is on by
 *  default), so parsing and rendering are a trust boundary. Each limit makes
 *  a hostile template fail closed (chat_template_apply returns NULL → HTTP
 *  400) instead of exhausting the stack, the CPU or memory:
 *    - TN_JINJA_MAX_DEPTH: parser recursion and macro-call nesting.
 *    - TN_JINJA_MAX_AST_HEIGHT: height of any parsed tree. `x+1+1+...`,
 *      `x.a.a...`, `x|f|f...` are parsed by loops, not recursion, but
 *      evaluating or freeing them recurses once per level.
 *    - TN_JINJA_MAX_FRAMES: nested eval/exec calls at render time.
 *    - TN_JINJA_MAX_STEPS: total eval/exec calls (nested loops, range()).
 *    - TN_JINJA_MAX_WORK_BYTES: bytes copied or created while rendering;
 *      bounds memory and the CPU spent on string and list work.
 *    - TN_JINJA_MAX_STRING_BYTES: size of any one string value.
 *    - TN_JINJA_MAX_VALUE_DEPTH: nesting of lists/objects in one value
 *      (copying and freeing a value recurse once per level).
 *    - TN_JINJA_MAX_RANGE: elements one range() call may create.
 *  Substring search is linear (tn_find) and charged, so no string operation
 *  costs more than the bytes it is charged for.
 *  Measured on llama.cpp's 75 reference templates with 64 messages of
 *  64 KiB each: at most 29 frames, 6.4k steps and 116 MiB of work bytes.
 *  At the frame and height caps a release build needs about 192 KiB of
 *  stack (ASan builds about 2 MiB); renders run on the device thread.
 * ======================================================================== */

#define TN_JINJA_MAX_AST_HEIGHT 128
#define TN_JINJA_MAX_FRAMES     128
#define TN_JINJA_MAX_STEPS      500000LL
#define TN_JINJA_MAX_WORK_BYTES ((size_t)256 << 20)
#define TN_JINJA_MAX_STRING_BYTES ((size_t)64 << 20)
#define TN_JINJA_MAX_VALUE_DEPTH 64
#define TN_JINJA_MAX_RANGE      65536

/* Usage of one render; set for the duration of chat_template_apply() on the
 * calling thread (a render never yields, so thread-local is per render). */
struct RenderBudget {
    long long steps = 0;
    size_t    bytes = 0;
    int       frames = 0;
};
static thread_local RenderBudget* g_rb = nullptr;

static void tn_charge(size_t n) {
    RenderBudget* b = g_rb;
    if (!b) return;
    if (n > TN_JINJA_MAX_STRING_BYTES)
        throw std::runtime_error("chat template built an oversized string");
    if (n > TN_JINJA_MAX_WORK_BYTES - b->bytes)
        throw std::runtime_error("chat template used too much memory or time");
    b->bytes += n;
}

/* Overflow-checked int64 arithmetic: templates are untrusted, and signed
 * overflow (or INT64_MIN / -1, which traps) must not be reachable. */
[[noreturn]] static void tn_int_overflow() { throw std::runtime_error("chat template integer overflow"); }
static long long tn_sub(long long a, long long b) {
    if ((b < 0 && a > LLONG_MAX + b) || (b > 0 && a < LLONG_MIN + b)) tn_int_overflow();
    return a - b;
}
static long long tn_mul(long long a, long long b) {
    if (a > 0 ? (b > 0 ? a > LLONG_MAX / b : b < LLONG_MIN / a)
              : (b > 0 ? a < LLONG_MIN / b : (a != 0 && b < LLONG_MAX / a)))
        tn_int_overflow();
    return a * b;
}

/* Linear-time substring search (Knuth-Morris-Pratt), charged to the render
 * budget. std::string::find is O(len(hay) * len(needle)) in the worst case,
 * and both strings may come from a request. */
static size_t tn_find(const std::string& hay, const std::string& nee, size_t from = 0) {
    tn_charge(hay.size() + 2 * nee.size());
    size_t m = nee.size();
    if (m == 0) return from <= hay.size() ? from : std::string::npos;
    if (from >= hay.size() || hay.size() - from < m) return std::string::npos;
    if (m == 1) return hay.find(nee[0], from);
    std::vector<size_t> fail(m, 0);
    for (size_t i = 1, k = 0; i < m; i++) {
        while (k && nee[i] != nee[k]) k = fail[k - 1];
        if (nee[i] == nee[k]) k++;
        fail[i] = k;
    }
    for (size_t i = from, k = 0; i < hay.size(); i++) {
        while (k && hay[i] != nee[k]) k = fail[k - 1];
        if (hay[i] == nee[k]) k++;
        if (k == m) return i + 1 - m;
    }
    return std::string::npos;
}

/* Python str.strip/lstrip/rstrip with a byte set; linear in both inputs. */
static std::string tn_strip(const std::string& s, const std::string& chars, bool left, bool right) {
    tn_charge(s.size() + chars.size());
    bool in[256] = {false};
    for (unsigned char c : chars) in[c] = true;
    size_t a = 0, b = s.size();
    if (left)  while (a < b && in[(unsigned char)s[a]]) a++;
    if (right) while (b > a && in[(unsigned char)s[b - 1]]) b--;
    return s.substr(a, b - a);
}

/* ======================================================================== *
 *  SECTION 1 — RUNTIME VALUE
 * ======================================================================== */

enum class VType { Undef, None, Bool, Int, Float, Str, Array, Object };

struct Value {
    VType type = VType::Undef;
    bool b = false;
    long long i = 0;
    double f = 0.0;
    std::string s;
    std::vector<Value> arr;
    std::map<std::string, Value> obj;
    int depth = 0;   /* list/object nesting below this value (TN_JINJA_MAX_VALUE_DEPTH) */

    Value() = default;
    explicit Value(VType t)          : type(t)                {}
    explicit Value(bool b_)          : type(VType::Bool),  b(b_)      {}
    explicit Value(long long i_)     : type(VType::Int),   i(i_)      {}
    explicit Value(double f_)        : type(VType::Float), f(f_)      {}
    Value(const std::string& s_)     : type(VType::Str),   s((tn_charge(s_.size()), s_)) {} // NOLINT
    Value(std::string&& s_)          : type(VType::Str),   s((tn_charge(s_.size()), std::move(s_))) {} // NOLINT
    Value(const char* s_)            : type(VType::Str),   s(s_ ? s_ : "") { tn_charge(s.size()); } // NOLINT
    /* Copies are deep (vector/map members), so each one is charged to the
     * render budget; moves are free. */
    Value(const Value& o) : type(o.type), b(o.b), i(o.i), f(o.f),
                            s((tn_charge(sizeof(Value) + o.s.size()), o.s)), arr(o.arr), obj(o.obj),
                            depth(o.depth) {}
    Value(Value&&) noexcept = default;
    Value& operator=(const Value& o) { if (this != &o) { Value t(o); *this = std::move(t); } return *this; }
    Value& operator=(Value&&) noexcept = default;

    /* Records that `child` now lives inside this list/object. */
    void nest(const Value& child) {
        if (child.depth + 1 > depth) {
            if (child.depth + 1 > TN_JINJA_MAX_VALUE_DEPTH)
                throw std::runtime_error("chat template value nested too deeply");
            depth = child.depth + 1;
        }
    }

    bool truthy() const {
        switch (type) {
            case VType::Undef:  return false;
            case VType::None:   return false;
            case VType::Bool:   return b;
            case VType::Int:    return i != 0;
            case VType::Float:  return f != 0.0;
            case VType::Str:    return !s.empty();
            case VType::Array:  return !arr.empty();
            case VType::Object: return !obj.empty();
        }
        return false;
    }

    std::string to_str() const {
        switch (type) {
            case VType::Undef:  return "";
            case VType::None:   return "";
            case VType::Bool:   return b ? "True" : "False";
            case VType::Int:    return std::to_string(i);
            case VType::Float: {
                char buf[64]; snprintf(buf, sizeof(buf), "%g", f); return buf;
            }
            case VType::Str:    tn_charge(s.size()); return s;
            case VType::Array:  return "";
            case VType::Object: return "";
        }
        return "";
    }

    long long to_int() const {
        switch (type) {
            case VType::Int:   return i;
            case VType::Bool:  return b ? 1 : 0;
            case VType::Float: return (long long)f;
            case VType::Str:
                try { return std::stoll(s); } catch (...) { return 0; }
            default: return 0;
        }
    }

    bool equals(const Value& o) const {
        if (type == VType::Str || o.type == VType::Str)
            return to_str() == o.to_str();
        if (type == VType::Bool && o.type == VType::Bool) return b == o.b;
        if (type == VType::Int  && o.type == VType::Int)  return i == o.i;
        if (type == VType::None && o.type == VType::None) return true;
        if (type == VType::Undef && o.type == VType::Undef) return true;
        return false;
    }

    int cmp(const Value& o) const {
        if (type == VType::Int && o.type == VType::Int)
            return (i < o.i) ? -1 : (i > o.i) ? 1 : 0;
        return to_str().compare(o.to_str());
    }
};

/* ======================================================================== *
 *  SECTION 2 — LEXER
 * ======================================================================== */

enum class TK {
    Eof, Text, Str, Int, Ident,
    EqEq, Neq, Lt, Le, Gt, Ge, Eq,
    Plus, Tilde, Minus, Star, Slash, Percent,
    Pipe, Comma, Dot, Colon,
    Lbracket, Rbracket, Lparen, Rparen, Lbrace, Rbrace,
    StmtOpen, StmtClose, ExprOpen, ExprClose
};

struct Token {
    TK type = TK::Eof;
    std::string sval;
    long long ival = 0;
};

static std::vector<Token> lex(const std::string& tmpl) {
    std::vector<Token> toks;
    const char* p   = tmpl.c_str();
    const char* end = p + tmpl.size();

    while (p < end) {
        /* Accumulate text until next tag */
        const char* text_start = p;
        while (p < end) {
            if (p[0] == '{' && p+1 < end &&
                (p[1] == '{' || p[1] == '%' || p[1] == '#')) break;
            ++p;
        }

        if (p > text_start) {
            std::string txt(text_start, (size_t)(p - text_start));
            if (!txt.empty()) {
                Token t; t.type = TK::Text; t.sval = std::move(txt);
                toks.push_back(std::move(t));
            }
        }
        if (p >= end) break;

        /* Comment {# ... #} — skip silently */
        if (p[1] == '#') {
            p += 2;
            while (p < end && !(p[0]=='#' && p+1<end && p[1]=='}')) ++p;
            if (p < end) p += 2;
            continue;
        }

        bool is_expr = (p[1] == '{');
        p += 2;

        /* Whitespace control: {%- or {{- strips trailing WS from previous text */
        if (p < end && *p == '-') {
            ++p;
            if (!toks.empty() && toks.back().type == TK::Text) {
                std::string& ts = toks.back().sval;
                while (!ts.empty() &&
                       (ts.back()==' '||ts.back()=='\t'||
                        ts.back()=='\r'||ts.back()=='\n'))
                    ts.pop_back();
                if (ts.empty()) toks.pop_back();
            }
        }
        {
            Token t; t.type = is_expr ? TK::ExprOpen : TK::StmtOpen;
            toks.push_back(std::move(t));
        }

        /* Lex tokens inside the tag */
        char c1 = is_expr ? '}' : '%';
        while (p < end) {
            while (p < end && (*p==' '||*p=='\t'||*p=='\r'||*p=='\n')) ++p;
            if (p >= end) break;

            /* Closing delimiter (with optional - for WS control). The
             * stripped whitespace is consumed directly from the source
             * cursor right here, rather than via a flag applied to
             * whatever Text token happens to be lexed next — two tags can
             * be source-adjacent with zero characters between them (e.g.
             * `{%- endmacro -%}{{- foo }}`), and a deferred flag would
             * incorrectly strip leading whitespace off a LATER, unrelated
             * text run instead of the (empty) gap actually following this
             * tag. See docs/ai/mistakes.md. */
            bool close_strip = (p[0]=='-' && p+2<end && p[1]==c1 && p[2]=='}');
            if (close_strip) ++p;
            if (p[0]==c1 && p+1<end && p[1]=='}') {
                p += 2;
                Token t; t.type = is_expr ? TK::ExprClose : TK::StmtClose;
                toks.push_back(std::move(t));
                if (close_strip)
                    while (p < end && (*p==' '||*p=='\t'||*p=='\r'||*p=='\n')) ++p;
                break;
            }

            /* String literal */
            if (*p == '\'' || *p == '"') {
                char delim = *p++;
                std::string sv;
                while (p < end && *p != delim) {
                    if (*p == '\\' && p+1 < end) {
                        ++p;
                        switch (*p) {
                            case 'n': sv += '\n'; break;
                            case 't': sv += '\t'; break;
                            case 'r': sv += '\r'; break;
                            default:  sv += *p;   break;
                        }
                    } else { sv += *p; }
                    ++p;
                }
                if (p < end) ++p;
                Token t; t.type = TK::Str; t.sval = std::move(sv);
                toks.push_back(std::move(t));
                continue;
            }

            /* Integer */
            if (std::isdigit((unsigned char)*p)) {
                long long v = 0;
                while (p < end && std::isdigit((unsigned char)*p)) {
                    int d = *p++ - '0';
                    if (v > (LLONG_MAX - d) / 10) tn_int_overflow();
                    v = v*10 + d;
                }
                Token t; t.type = TK::Int; t.ival = v;
                toks.push_back(std::move(t));
                continue;
            }

            /* Identifier / keyword */
            if (std::isalpha((unsigned char)*p) || *p == '_') {
                const char* s = p;
                while (p < end && (std::isalnum((unsigned char)*p) || *p=='_')) ++p;
                Token t; t.type = TK::Ident; t.sval = std::string(s, (size_t)(p-s));
                toks.push_back(std::move(t));
                continue;
            }

            /* Two-char operators */
            if (p+1 < end) {
                TK tk2 = TK::Eof;
                if (p[0]=='='&&p[1]=='=') tk2=TK::EqEq;
                else if(p[0]=='!'&&p[1]=='=') tk2=TK::Neq;
                else if(p[0]=='<'&&p[1]=='=') tk2=TK::Le;
                else if(p[0]=='>'&&p[1]=='=') tk2=TK::Ge;
                if (tk2 != TK::Eof) {
                    p += 2;
                    Token t; t.type = tk2; toks.push_back(std::move(t));
                    continue;
                }
            }

            /* Single-char operators */
            TK tk = TK::Eof;
            switch (*p++) {
                case '<': tk = TK::Lt;       break;
                case '>': tk = TK::Gt;       break;
                case '=': tk = TK::Eq;       break;
                case '+': tk = TK::Plus;     break;
                case '~': tk = TK::Tilde;    break;
                case '-': tk = TK::Minus;    break;
                case '*': tk = TK::Star;     break;
                case '/': tk = TK::Slash;    break;
                case '%': tk = TK::Percent;  break;
                case '|': tk = TK::Pipe;     break;
                case ',': tk = TK::Comma;    break;
                case '.': tk = TK::Dot;      break;
                case ':': tk = TK::Colon;    break;
                case '[': tk = TK::Lbracket; break;
                case ']': tk = TK::Rbracket; break;
                case '(': tk = TK::Lparen;   break;
                case ')': tk = TK::Rparen;   break;
                case '{': tk = TK::Lbrace;   break;
                case '}': tk = TK::Rbrace;   break;
                default: continue; /* skip unknown */
            }
            Token t; t.type = tk; toks.push_back(std::move(t));
        }
    }
    { Token t; t.type = TK::Eof; toks.push_back(std::move(t)); }
    return toks;
}

/* ======================================================================== *
 *  SECTION 3 — AST
 * ======================================================================== */

enum class NT {
    /* Statements */
    Block, Text, ExprOut, For, IfChain, Set, Noop, MacroDef,
    /* Expressions */
    LitStr, LitInt, LitBool, LitNone,
    Ident, Getitem, Getslice, Getattr, Binop, Unop, Call, IsDef, Filter, Ternary, Kwarg,
    /* Macro-parameter descriptor: sval=name, ch=[] (required) or
     * ch[0]=default-value expr. Only ever appears inside a MacroDef's
     * ch[1..]; never fed through eval() as a normal expression. */
    Param
};

struct Node {
    NT type = NT::Noop;
    std::string sval;          /* string literal / ident name / op / filter / var */
    long long   ival = 0;      /* integer literal */
    bool        bval = false;  /* bool literal; also "negated" flag in IsDef */
    int         height = 1;    /* 1 + tallest child; capped by TN_JINJA_MAX_AST_HEIGHT */
    std::vector<std::unique_ptr<Node>> ch;

    explicit Node(NT t) : type(t) {}
};

/* Every child is attached through here, after it is complete (the parser
 * builds bottom-up), so `height` is exact and checked at each level. */
static void add_child(Node& par, std::unique_ptr<Node> c) {
    if (c && c->height >= par.height) {
        par.height = c->height + 1;
        if (par.height > TN_JINJA_MAX_AST_HEIGHT)
            throw std::runtime_error("chat template expression nested too deeply");
    }
    par.ch.push_back(std::move(c));
}

using NodePtr = std::unique_ptr<Node>;

/* ======================================================================== *
 *  SECTION 4 — PARSER
 * ======================================================================== */

/* Nesting bound for the recursive-descent parser and for macro calls at
 * render time (2026-11-08). Templates can come from a request
 * (allow_request_template), so "{{ ((((...)))) }}" or a self-calling macro
 * must fail closed, not overflow the stack. Each parser level costs ~1 KiB
 * of stack across its ~12 frames (eval/exec more), so 64 keeps the worst
 * case well inside a 1 MiB stack; real chat templates nest under 10. */
#define TN_JINJA_MAX_DEPTH 64

struct Parser {
    const std::vector<Token>& toks;
    size_t pos = 0;
    int depth = 0;

    const Token& peek(int off = 0) const {
        size_t i = pos + (size_t)off;
        return (i < toks.size()) ? toks[i] : toks.back();
    }
    Token& peek_mut(int off = 0) {
        size_t i = pos + (size_t)off;
        return (i < toks.size()) ? const_cast<Token&>(toks[i]) : const_cast<Token&>(toks.back());
    }
    const Token& next() {
        const Token& t = peek();
        if (pos < toks.size()) ++pos;
        return t;
    }
    bool is(TK t, int off=0)  const { return peek(off).type == t; }
    bool kw(const char* s, int off=0) const {
        return is(TK::Ident, off) && peek(off).sval == s;
    }
    void skip_to_stmt_close() {
        while (!is(TK::StmtClose) && !is(TK::Eof)) next();
        if (is(TK::StmtClose)) next();
    }
    /* True if next tokens are {%  <block-terminator>  (without consuming) */
    bool at_block_end() const {
        if (!is(TK::StmtOpen)) return false;
        if (!is(TK::Ident, 1)) return false;
        const std::string& k = peek(1).sval;
        return k=="endif"||k=="endfor"||k=="else"||k=="elif"
              ||k=="endblock"||k=="endmacro"||k=="endcall"
              ||k=="endfilter"||k=="endset";
    }
};

/* Counts one nesting level for the scope of a parse/render call. */
struct DepthGuard {
    int& d;
    explicit DepthGuard(int& depth) : d(depth) {
        if (++d > TN_JINJA_MAX_DEPTH) { --d; throw std::runtime_error("chat template nested too deeply"); }
    }
    ~DepthGuard() { --d; }
    DepthGuard(const DepthGuard&) = delete;
    DepthGuard& operator=(const DepthGuard&) = delete;
};

/* Forward declarations */
static NodePtr parse_expr(Parser& p);
static NodePtr parse_block(Parser& p);

/*
 * Skip an entire {% kw ... %} ... {% endkw %} construct (block/call/filter/
 * raw), handling nested occurrences of the same construct.
 *
 * block/call/filter/raw are not supported by this engine's runtime, so the
 * correct behaviour for their *definition* is "skip the whole thing,
 * produce no AST nodes". (macro used to be skipped here too; it is now
 * actually parsed and executed — see parse_macro() and NT::MacroDef —
 * because Qwen 3.6's real chat_template.jinja routes every message's
 * rendered content through a `render_content` macro, so skipping it meant
 * every message rendered as empty content. See docs/ai/mistakes.md.)
 * Previously the caller only did p.skip_to_stmt_close() on the *opening*
 * tag, which skipped just e.g. "{% filter upper %}" and then let
 * parse_block keep going — parsing the construct's own body (its nested
 * for/if/text) as literal top-level statements of whatever block happened
 * to be parsing at that point, and letting the body's own "{% endfilter %}"
 * terminate that enclosing block early (at_block_end() matches it). For a
 * template that defines one of these before its main per-message loop,
 * that silently truncates the whole template to "everything up to the end
 * tag", with the body's own control-flow constructs executing
 * unconditionally against an out-of-scope Scope. See docs/ai/mistakes.md.
 */
static void skip_matching_block(Parser& p, const std::string& kw) {
    std::string end_kw = "end" + kw;
    p.skip_to_stmt_close(); /* finish the opening "{% kw ... %}" tag */
    int depth = 1;
    size_t max_iters = p.toks.size() + 1000;
    size_t iters = 0;
    while (depth > 0 && !p.is(TK::Eof)) {
        if (++iters > max_iters)
            throw std::runtime_error("chat template macro-skip exceeded iteration bound");
        if (p.is(TK::StmtOpen) && p.is(TK::Ident, 1)) {
            const std::string& k = p.peek(1).sval;
            if (k == kw) {
                depth++;
                p.next(); p.next();
                p.skip_to_stmt_close();
                continue;
            }
            if (k == end_kw) {
                depth--;
                p.next(); p.next();
                p.skip_to_stmt_close();
                continue;
            }
        }
        p.next();
    }
}

/*
 * Parse one argument inside a call `(...)` or filter `(...)` argument list.
 * Handles Python/Jinja keyword-argument syntax `name=expr` (e.g.
 * `namespace(multi_step_tool=true, last_query_index=...)`,
 * `is_system_content=false`) by wrapping it in an NT::Kwarg node (sval=name,
 * ch[0]=value expr) — eval() treats a bare Kwarg as a transparent pass-
 * through to its value (see NT::Kwarg's case), so every existing positional
 * consumer (range()/dict()/list(), builtin filters' arg(i) lookup) keeps
 * working unchanged even when handed a Kwarg node; only namespace() and
 * macro-call argument binding actually look at the name (see their eval()
 * cases). Consuming the `name =` pair here is also what guarantees forward
 * progress — `=` (TK::Eq) is not a valid expression-start token, so without
 * this, parse_expr() would fall through to parse_primary's literal-none
 * fallback without advancing the parser, spinning the caller's
 * `while (!Rparen)` loop forever while it keeps allocating AST nodes (this
 * is exactly what happened parsing Qwen 3.6's real chat_template.jinja,
 * which OOM'd the process — see docs/ai/mistakes.md).
 */
static NodePtr parse_call_arg(Parser& p) {
    if (p.is(TK::Ident) && p.is(TK::Eq, 1)) {
        auto kw = std::make_unique<Node>(NT::Kwarg);
        kw->sval = p.next().sval;
        p.next(); /* consume '=' */
        add_child(*kw, parse_expr(p));
        return kw;
    }
    return parse_expr(p);
}

/* ---- Primary / postfix ---- */
static NodePtr parse_primary(Parser& p) {
    /* Parenthesised expression */
    if (p.is(TK::Lparen)) {
        p.next();
        auto e = parse_expr(p);
        if (p.is(TK::Rparen)) p.next();
        return e;
    }

    NodePtr n;

    /* Literals */
    if (p.is(TK::Str)) {
        n = std::make_unique<Node>(NT::LitStr);
        n->sval = p.next().sval;
    } else if (p.is(TK::Int)) {
        n = std::make_unique<Node>(NT::LitInt);
        n->ival = p.next().ival;
    } else if (p.is(TK::Ident)) {
        const std::string& sv = p.peek().sval;
        if (sv=="true"||sv=="True")  { p.next(); n=std::make_unique<Node>(NT::LitBool); n->bval=true; }
        else if (sv=="false"||sv=="False"){ p.next(); n=std::make_unique<Node>(NT::LitBool); n->bval=false; }
        else if (sv=="none"||sv=="None")  { p.next(); n=std::make_unique<Node>(NT::LitNone); }
        else {
            n = std::make_unique<Node>(NT::Ident);
            n->sval = p.next().sval;
        }
    } else {
        /* Fallback */
        return std::make_unique<Node>(NT::LitNone);
    }

    /* Postfixes: [key], .attr, (args) — applied uniformly to any primary
     * (identifier or string/int/bool/none literal), not just identifiers,
     * so e.g. `'abcdef'.startswith('abc')` or `content.split(...)` parse
     * the same way. (eval()'s NT::Call only special-cases method calls
     * whose receiver is a Getattr — see that case for which string methods
     * are actually implemented; other literal-postfix combinations just
     * evaluate through the existing Getitem/Getattr/Call machinery.) */
    for (;;) {
        if (p.is(TK::Lbracket)) {
            p.next();
            /* Python slice syntax `[start:stop:step]` (each part
             * optional), e.g. Qwen 3.6's chat_template.jinja uses
             * `messages[::-1]` to scan history in reverse. Only enters
             * the slice path once a ':' is actually seen, so plain
             * `[key]` indexing (the common case) is unaffected. */
            NodePtr start, stop, step;
            bool is_slice = false;
            if (p.is(TK::Colon)) {
                is_slice = true;
            } else {
                start = parse_expr(p);
                if (p.is(TK::Colon)) is_slice = true;
            }
            if (is_slice) {
                p.next(); /* consume first ':' */
                if (!p.is(TK::Colon) && !p.is(TK::Rbracket)) stop = parse_expr(p);
                if (p.is(TK::Colon)) {
                    p.next();
                    if (!p.is(TK::Rbracket)) step = parse_expr(p);
                }
                if (p.is(TK::Rbracket)) p.next();
                auto gs = std::make_unique<Node>(NT::Getslice);
                add_child(*gs, std::move(n));
                add_child(*gs, std::move(start));
                add_child(*gs, std::move(stop));
                add_child(*gs, std::move(step));
                n = std::move(gs);
            } else {
                if (p.is(TK::Rbracket)) p.next();
                auto gi = std::make_unique<Node>(NT::Getitem);
                add_child(*gi, std::move(n));
                add_child(*gi, std::move(start));
                n = std::move(gi);
            }
        } else if (p.is(TK::Dot)) {
            p.next();
            std::string attr = p.is(TK::Ident) ? p.next().sval
                             : p.is(TK::Int)   ? std::to_string(p.next().ival)
                             : "";
            auto ga = std::make_unique<Node>(NT::Getattr);
            ga->sval = attr;
            add_child(*ga, std::move(n));
            n = std::move(ga);
        } else if (p.is(TK::Lparen)) {
            p.next();
            auto call = std::make_unique<Node>(NT::Call);
            add_child(*call, std::move(n));
            while (!p.is(TK::Rparen) && !p.is(TK::Eof)) {
                size_t before = p.pos;
                add_child(*call, parse_call_arg(p));
                if (p.is(TK::Comma)) p.next();
                if (p.pos == before) throw std::runtime_error("chat_template: call-arg parse stalled (no forward progress)");
            }
            if (p.is(TK::Rparen)) p.next();
            n = std::move(call);
        } else { break; }
    }
    return n;
}

/* ---- Filter: primary | fname(args) ---- */
static NodePtr parse_filter(Parser& p) {
    auto n = parse_primary(p);
    while (p.is(TK::Pipe)) {
        p.next();
        std::string fname = p.is(TK::Ident) ? p.next().sval : "";
        auto f = std::make_unique<Node>(NT::Filter);
        f->sval = fname;
        add_child(*f, std::move(n));
        if (p.is(TK::Lparen)) {
            p.next();
            while (!p.is(TK::Rparen) && !p.is(TK::Eof)) {
                size_t before = p.pos;
                add_child(*f, parse_call_arg(p));
                if (p.is(TK::Comma)) p.next();
                if (p.pos == before) throw std::runtime_error("chat_template: filter-arg parse stalled (no forward progress)");
            }
            if (p.is(TK::Rparen)) p.next();
        }
        n = std::move(f);
    }
    return n;
}

/* ---- Unary minus ---- */
static NodePtr parse_unary(Parser& p) {
    DepthGuard g(p.depth);
    if (p.is(TK::Minus)) {
        p.next();
        auto u = std::make_unique<Node>(NT::Unop);
        u->sval = "-";
        add_child(*u, parse_filter(p));
        return u;
    }
    return parse_filter(p);
}

/* ---- Multiply / divide / modulo ---- */
static NodePtr parse_mul(Parser& p) {
    auto n = parse_unary(p);
    while (p.is(TK::Star)||p.is(TK::Slash)||p.is(TK::Percent)) {
        std::string op = p.is(TK::Star)?  "*" : p.is(TK::Slash)? "/" : "%";
        p.next();
        auto b = std::make_unique<Node>(NT::Binop); b->sval=op;
        add_child(*b, std::move(n)); add_child(*b, parse_unary(p));
        n = std::move(b);
    }
    return n;
}

/* ---- Add / subtract / tilde (string concat) ---- */
static NodePtr parse_add(Parser& p) {
    auto n = parse_mul(p);
    while (p.is(TK::Plus)||p.is(TK::Minus)||p.is(TK::Tilde)) {
        std::string op = p.is(TK::Plus)?"+": p.is(TK::Minus)?"-":"~";
        p.next();
        auto b = std::make_unique<Node>(NT::Binop); b->sval=op;
        add_child(*b, std::move(n)); add_child(*b, parse_mul(p));
        n = std::move(b);
    }
    return n;
}

/* ---- Comparison + is-test + in ---- */
static NodePtr parse_compare(Parser& p) {
    auto n = parse_add(p);

    /* Comparison operators */
    if (p.is(TK::EqEq)||p.is(TK::Neq)||p.is(TK::Lt)||
        p.is(TK::Le)  ||p.is(TK::Gt) ||p.is(TK::Ge)) {
        std::string op;
        switch (p.peek().type) {
            case TK::EqEq: op="=="; break; case TK::Neq: op="!="; break;
            case TK::Lt:   op="<";  break; case TK::Le:  op="<="; break;
            case TK::Gt:   op=">";  break; case TK::Ge:  op=">="; break;
            default: break;
        }
        p.next();
        auto b = std::make_unique<Node>(NT::Binop); b->sval=op;
        add_child(*b, std::move(n)); add_child(*b, parse_add(p));
        n = std::move(b);
    }

    /* is [not] <test_name> */
    if (p.kw("is")) {
        p.next();
        bool neg = false;
        if (p.kw("not")) { neg=true; p.next(); }
        std::string test = p.is(TK::Ident) ? p.next().sval : "";
        auto t = std::make_unique<Node>(NT::IsDef);
        t->sval = test; t->bval = neg;
        add_child(*t, std::move(n));
        return t;
    }

    /* [not] in <iterable> */
    if (p.kw("not") && p.kw("in",1)) {
        p.next(); p.next();
        auto b = std::make_unique<Node>(NT::Binop); b->sval="not_in";
        add_child(*b, std::move(n)); add_child(*b, parse_add(p));
        return b;
    }
    if (p.kw("in")) {
        p.next();
        auto b = std::make_unique<Node>(NT::Binop); b->sval="in";
        add_child(*b, std::move(n)); add_child(*b, parse_add(p));
        return b;
    }

    return n;
}

/* ---- not ---- */
static NodePtr parse_not(Parser& p) {
    DepthGuard g(p.depth);
    if (p.kw("not")) {
        p.next();
        auto u = std::make_unique<Node>(NT::Unop); u->sval="not";
        add_child(*u, parse_not(p));
        return u;
    }
    return parse_compare(p);
}

/* ---- and ---- */
static NodePtr parse_and(Parser& p) {
    auto n = parse_not(p);
    while (p.kw("and")) {
        p.next();
        auto b = std::make_unique<Node>(NT::Binop); b->sval="and";
        add_child(*b, std::move(n)); add_child(*b, parse_not(p));
        n = std::move(b);
    }
    return n;
}

/* ---- or ---- */
static NodePtr parse_or(Parser& p) {
    auto n = parse_and(p);
    while (p.kw("or")) {
        p.next();
        auto b = std::make_unique<Node>(NT::Binop); b->sval="or";
        add_child(*b, std::move(n)); add_child(*b, parse_and(p));
        n = std::move(b);
    }
    return n;
}

/* ---- Ternary: value if cond else other ---- */
static NodePtr parse_expr(Parser& p) {
    DepthGuard g(p.depth);
    auto n = parse_or(p);
    if (p.kw("if")) {
        p.next();
        auto cond = parse_or(p);
        auto t = std::make_unique<Node>(NT::Ternary);
        add_child(*t, std::move(n));
        add_child(*t, std::move(cond));
        if (p.kw("else")) {
            p.next(); add_child(*t, parse_or(p));
        } else {
            add_child(*t, std::make_unique<Node>(NT::LitStr)); /* "" */
        }
        return t;
    }
    return n;
}

/* ---- Statement parsers (called after {%…} open and keyword consumed) ---- */

static NodePtr parse_for(Parser& p) {
    p.next(); /* consume "for" */
    std::string var = p.is(TK::Ident) ? p.next().sval : "";
    /* Tuple unpacking: `for k, v in dict|items` (real chat templates use
     * exactly this for tool-call argument serialization). Both names are
     * encoded into sval as "k,v" — Ident tokens never contain a literal
     * ',', so it's an unambiguous separator at exec() time (same trick
     * parse_set uses for dotted targets). */
    if (p.is(TK::Comma)) {
        p.next();
        if (p.is(TK::Ident)) { var += ","; var += p.next().sval; }
    }
    if (p.kw("in")) p.next();
    auto iter = parse_expr(p);
    p.skip_to_stmt_close();
    auto body = parse_block(p);
    if (p.is(TK::StmtOpen)) { p.next(); if (p.kw("endfor")) p.next(); p.skip_to_stmt_close(); }
    auto n = std::make_unique<Node>(NT::For); n->sval = var;
    add_child(*n, std::move(iter));
    add_child(*n, std::move(body));
    return n;
}

static NodePtr parse_if(Parser& p) {
    p.next(); /* consume "if" */
    auto n = std::make_unique<Node>(NT::IfChain);
    /* if branch */
    add_child(*n, parse_expr(p));
    p.skip_to_stmt_close();
    add_child(*n, parse_block(p));
    /* elif / else */
    while (p.is(TK::StmtOpen)) {
        if (p.kw("elif",1)) {
            p.next(); p.next();
            add_child(*n, parse_expr(p));
            p.skip_to_stmt_close();
            add_child(*n, parse_block(p));
        } else if (p.kw("else",1)) {
            p.next(); p.next();
            p.skip_to_stmt_close();
            add_child(*n, nullptr); /* null cond = else */
            add_child(*n, parse_block(p));
        } else { break; }
    }
    if (p.is(TK::StmtOpen)) { p.next(); if (p.kw("endif")) p.next(); p.skip_to_stmt_close(); }
    return n;
}

static NodePtr parse_set(Parser& p) {
    p.next(); /* consume "set" */
    /* Dotted target (`set ns.attr = ...`, used by every real chat template
     * that mutates a namespace() object, e.g. Qwen 3.6's `ns.multi_step_tool`
     * / `image_count.value`) is encoded as "var.attr1.attr2" in sval — Ident
     * tokens never contain a literal '.', so '.' is an unambiguous separator
     * at exec() time. See NT::Set's exec() case for the mutate-in-place
     * semantics this requires. */
    std::string var = p.is(TK::Ident) ? p.next().sval : "";
    while (p.is(TK::Dot)) {
        p.next();
        var += ".";
        var += p.is(TK::Ident) ? p.next().sval : "";
    }
    if (p.is(TK::Eq)) p.next();
    auto val = parse_expr(p);
    p.skip_to_stmt_close();
    auto n = std::make_unique<Node>(NT::Set); n->sval = var;
    add_child(*n, std::move(val));
    return n;
}

/* {% macro name(param, param2=default) %} body {% endmacro %}
 * ch[0] = body Block; ch[1..] = Param descriptors, in declaration order. */
static NodePtr parse_macro(Parser& p) {
    p.next(); /* consume "macro" */
    auto def = std::make_unique<Node>(NT::MacroDef);
    def->sval = p.is(TK::Ident) ? p.next().sval : "";
    add_child(*def, nullptr); /* body placeholder, filled in below */
    if (p.is(TK::Lparen)) {
        p.next();
        while (!p.is(TK::Rparen) && !p.is(TK::Eof)) {
            size_t before = p.pos;
            if (p.is(TK::Ident)) {
                auto param = std::make_unique<Node>(NT::Param);
                param->sval = p.next().sval;
                if (p.is(TK::Eq)) { p.next(); add_child(*param, parse_expr(p)); }
                add_child(*def, std::move(param));
            }
            if (p.is(TK::Comma)) p.next();
            if (p.pos == before) throw std::runtime_error("chat_template: macro-param parse stalled (no forward progress)");
        }
        if (p.is(TK::Rparen)) p.next();
    }
    p.skip_to_stmt_close();
    { auto body = parse_block(p); if (body->height >= def->height) def->height = body->height + 1; def->ch[0] = std::move(body); } /* stops at {% endmacro %} via at_block_end() */
    if (p.is(TK::StmtOpen)) { p.next(); if (p.kw("endmacro")) p.next(); p.skip_to_stmt_close(); }
    return def;
}

static NodePtr parse_stmt(Parser& p) {
    if (p.is(TK::Eof)) return nullptr;

    /* Text token */
    if (p.is(TK::Text)) {
        auto n = std::make_unique<Node>(NT::Text); n->sval = p.next().sval; return n;
    }

    /* {{ expr }} */
    if (p.is(TK::ExprOpen)) {
        p.next();
        auto expr = parse_expr(p);
        if (p.is(TK::ExprClose)) p.next();
        auto n = std::make_unique<Node>(NT::ExprOut);
        add_child(*n, std::move(expr));
        return n;
    }

    /* {% ... %} */
    if (p.is(TK::StmtOpen)) {
        if (p.at_block_end()) return nullptr; /* signal end-of-block */
        p.next(); /* consume {% */
        if (!p.is(TK::Ident)) { p.skip_to_stmt_close(); return std::make_unique<Node>(NT::Noop); }
        const std::string& kw = p.peek().sval;
        if (kw=="for")  return parse_for(p);
        if (kw=="if")   return parse_if(p);
        if (kw=="set")  return parse_set(p);
        if (kw=="macro") return parse_macro(p);
        if (kw=="block"||kw=="call"||kw=="filter"||kw=="raw") {
            /* Not supported by the runtime — skip the whole construct
             * (including its body) rather than just its opening tag, so
             * the body doesn't leak into the enclosing block. See
             * skip_matching_block()'s comment. */
            skip_matching_block(p, kw);
            return std::make_unique<Node>(NT::Noop);
        }
        /* Other unrecognized statement keywords — skip just the tag. */
        p.skip_to_stmt_close();
        return std::make_unique<Node>(NT::Noop);
    }
    return nullptr;
}

static NodePtr parse_block(Parser& p) {
    DepthGuard g(p.depth);
    auto blk = std::make_unique<Node>(NT::Block);
    /* Deterministic non-termination guard: parse_stmt must strictly advance
     * p.pos every call (Parser::next() is a no-op once pos==toks.size()-1,
     * the trailing Eof token — every other token consumes at least one).
     * A parser bug that returns a Noop without advancing pos would spin
     * here forever, which for a real GGUF chat_template.jinja is a genuine
     * multi-GB memory blow-up in the caller (chat_template_apply builds a
     * result string only after this returns, but the runaway CPU spin
     * itself was observed alongside runaway RSS during verification —
     * see docs/ai/mistakes.md). Bound iterations to comfortably more than
     * any real template could need (tokens.size() would already bound a
     * *correct* parser; this is 4x that plus a floor, purely defensive)
     * and fail closed (caught by chat_template_apply, returns nullptr)
     * rather than hang/leak unboundedly. */
    size_t max_iters = p.toks.size() * 4 + 10000;
    size_t iters = 0;
    for (;;) {
        if (p.is(TK::Eof) || p.at_block_end()) break;
        if (++iters > max_iters)
            throw std::runtime_error("chat template parser exceeded iteration bound");
        auto s = parse_stmt(p);
        if (!s) break;
        if (s->type != NT::Noop) add_child(*blk, std::move(s));
    }
    return blk;
}

/* ======================================================================== *
 *  SECTION 5 — RUNTIME
 * ======================================================================== */

class Scope {
public:
    explicit Scope(Scope* par = nullptr) : parent_(par) {}

    Value get(const std::string& name) const {
        auto it = vars_.find(name);
        if (it != vars_.end()) return it->second;
        if (parent_) return parent_->get(name);
        return Value(); /* Undef */
    }
    void set(const std::string& name, Value v) { vars_[name] = std::move(v); }
    bool has(const std::string& name) const {
        if (vars_.count(name)) return true;
        if (parent_) return parent_->has(name);
        return false;
    }
    /* Pointer to the live storage backing `name`, walking up the parent
     * chain (nullptr if unset anywhere). Needed for dotted-target
     * assignment (`set ns.attr = ...`) to mutate the namespace object in
     * place rather than through get()'s by-value copy. */
    Value* get_ref(const std::string& name) {
        auto it = vars_.find(name);
        if (it != vars_.end()) return &it->second;
        if (parent_) return parent_->get_ref(name);
        return nullptr;
    }
    Scope& root() { return parent_ ? parent_->root() : *this; }
    const Scope& root() const { return parent_ ? parent_->root() : *this; }

    /* Macros are registered (and looked up) at the root scope: real Jinja
     * macros execute in their definition scope, not the call site's, and
     * every macro this engine has seen is defined once at template
     * top-level and called from anywhere — root-scoped storage matches
     * that without threading a separate registry through every eval/exec
     * call site. */
    void def_macro(const std::string& name, const Node* def) { root().macros_[name] = def; }
    const Node* find_macro(const std::string& name) const {
        auto it = root().macros_.find(name);
        return it != root().macros_.end() ? it->second : nullptr;
    }

    /* Live macro-call depth, kept on the root (TN_JINJA_MAX_DEPTH). */
    int& macro_depth() { return root().macro_depth_; }

private:
    std::map<std::string, Value> vars_;
    std::map<std::string, const Node*> macros_;
    Scope* parent_ = nullptr;
    int macro_depth_ = 0;
};

static Value eval(const Node* n, Scope& sc);
static const Value* eval_ref(const Node* n, Scope& sc, Value& tmp);
static void  exec(const Node* n, Scope& sc, std::string& out);

/* Deterministic runaway guard: a well-formed chat template's rendered
 * output is at most a few hundred KB even for a long conversation (this
 * engine's own seq_len ceilings are far smaller than that in tokens). This
 * bounds output growth from any interpreter bug (this file's Jinja subset
 * is intentionally incomplete — e.g. macros are skipped, not executed —
 * see skip_matching_block()'s comment) the same way run_state.c traps
 * pathological allocations deterministically rather than discovering them
 * via OOM: throws (caught by chat_template_apply, returns nullptr) instead
 * of growing without bound. See docs/ai/mistakes.md. */
#define TN_JINJA_MAX_OUTPUT_BYTES (64u * 1024u * 1024u)
static void tn_jinja_check_output_bound(const std::string& out) {
    if (out.size() > TN_JINJA_MAX_OUTPUT_BYTES)
        throw std::runtime_error("chat template output exceeded sanity bound");
}

/* One eval/exec call: counts a step and a nesting frame (TN_JINJA_MAX_STEPS,
 * TN_JINJA_MAX_FRAMES). */
struct FrameGuard {
    RenderBudget* b;
    FrameGuard() : b(g_rb) {
        if (!b) return;
        if (++b->steps > TN_JINJA_MAX_STEPS) throw std::runtime_error("chat template took too many steps");
        if (++b->frames > TN_JINJA_MAX_FRAMES) { --b->frames; throw std::runtime_error("chat template nested too deeply"); }
    }
    ~FrameGuard() { if (b) --b->frames; }
    FrameGuard(const FrameGuard&) = delete;
    FrameGuard& operator=(const FrameGuard&) = delete;
};

/* Member `n` (Getattr or Getitem) of `obj`: a pointer into obj, or the
 * computed value stored in *tmp (array .length), or nullptr if absent. */
static const Value* member_of(const Value& obj, const Node* n, Scope& sc, Value& tmp) {
    if (n->type == NT::Getattr) {
        if (obj.type == VType::Object) {
            auto it = obj.obj.find(n->sval);
            if (it != obj.obj.end()) return &it->second;
        }
        if (obj.type == VType::Array && (n->sval=="length"||n->sval=="size")) {
            tmp = Value((long long)obj.arr.size());
            return &tmp;
        }
        return nullptr;
    }
    Value key = eval(n->ch[1].get(), sc);
    if (obj.type == VType::Object) {
        auto it = obj.obj.find(key.to_str());
        return it != obj.obj.end() ? &it->second : nullptr;
    }
    if (obj.type == VType::Array && key.type == VType::Int) {
        long long idx = key.i;
        if (idx < 0) idx += (long long)obj.arr.size();
        if (idx >= 0 && (size_t)idx < obj.arr.size()) return &obj.arr[(size_t)idx];
    }
    return nullptr;
}

/* Evaluates `n` without copying when it names stored data (a variable, or
 * an attribute/index path into one): returns a pointer into the scope.
 * Otherwise the value is computed into `tmp` and &tmp is returned. A
 * template reads `messages` many times; copying it on each read made long
 * conversations cost hundreds of MiB of the render budget. */
static const Value* eval_ref(const Node* n, Scope& sc, Value& tmp) {
    FrameGuard fg;
    if (n && n->type == NT::Ident) {
        if (const Value* v = sc.get_ref(n->sval)) return v;
        tmp = Value();
        return &tmp;
    }
    if (n && (n->type == NT::Getattr || n->type == NT::Getitem)) {
        Value base_tmp;
        const Value* base = eval_ref(n->ch[0].get(), sc, base_tmp);
        Value mtmp;
        const Value* m = member_of(*base, n, sc, mtmp);
        if (!m) { tmp = Value(); return &tmp; }
        if (m == &mtmp) { tmp = std::move(mtmp); return &tmp; }
        if (base == &base_tmp) { tmp = std::move(*const_cast<Value*>(m)); return &tmp; }
        return m;
    }
    tmp = eval(n, sc);
    return &tmp;
}

static Value eval(const Node* n, Scope& sc) {
    FrameGuard fg;
    if (!n) return Value();
    switch (n->type) {
        case NT::LitStr:  return Value(n->sval);
        case NT::LitInt:  return Value(n->ival);
        case NT::LitBool: return Value(n->bval);
        case NT::LitNone: return Value(VType::None);

        case NT::Ident:   return sc.get(n->sval);

        case NT::Getitem:
        case NT::Getattr: {
            Value tmp;
            const Value* r = eval_ref(n, sc, tmp);
            return r == &tmp ? std::move(tmp) : *r;
        }

        case NT::Getslice: {
            /* Python slice `obj[start:stop:step]`, any part optional.
             * Arrays only (the one real-world use seen, Qwen 3.6's
             * `messages[::-1]`, is array reversal) — mirrors CPython's
             * clamping/negative-index rules (PySlice_GetIndicesEx). */
            Value obj = eval(n->ch[0].get(), sc);
            if (obj.type != VType::Array) return Value();
            long long len = (long long)obj.arr.size();
            long long step = n->ch[3] ? eval(n->ch[3].get(), sc).to_int() : 1;
            if (step == 0) step = 1;
            long long start, stop;
            if (step > 0) {
                start = n->ch[1] ? eval(n->ch[1].get(), sc).to_int() : 0;
                stop  = n->ch[2] ? eval(n->ch[2].get(), sc).to_int() : len;
                start = (start < 0) ? std::max<long long>(0, start + len) : std::min(start, len);
                stop  = (stop  < 0) ? std::max<long long>(0, stop  + len) : std::min(stop,  len);
            } else {
                start = n->ch[1] ? eval(n->ch[1].get(), sc).to_int() : len - 1;
                stop  = n->ch[2] ? eval(n->ch[2].get(), sc).to_int() : -1; /* -1 = "before index 0" */
                start = (start < 0) ? std::max<long long>(-1, start + len) : std::min(start, len - 1);
                if (n->ch[2]) stop = (stop < 0) ? std::max<long long>(-1, stop + len) : std::min(stop, len - 1);
            }
            Value out; out.type = VType::Array; out.depth = obj.depth;
            for (long long i = start; step > 0 ? (i < stop) : (i > stop); ) {
                out.arr.push_back(obj.arr[(size_t)i]);
                /* i stays within [-1, len] while in range; stop before an
                 * oversized step overflows it. */
                if (step > 0 ? (step >= stop - i) : (step <= stop - i)) break;
                i += step;
            }
            return out;
        }

        case NT::Binop: {
            const std::string& op = n->sval;
            /* Short-circuit boolean ops */
            if (op=="and") { Value l=eval(n->ch[0].get(),sc); return l.truthy()?eval(n->ch[1].get(),sc):l; }
            if (op=="or")  { Value l=eval(n->ch[0].get(),sc); return l.truthy()?l:eval(n->ch[1].get(),sc); }

            Value lt, rt;
            const Value& l = *eval_ref(n->ch[0].get(), sc, lt);
            const Value& r = *eval_ref(n->ch[1].get(), sc, rt);

            if (op=="+"||op=="~") return Value(l.to_str() + r.to_str());
            if (op=="-") { if(l.type==VType::Int&&r.type==VType::Int) return Value(tn_sub(l.i, r.i)); return Value(); }
            if (op=="*") { if(l.type==VType::Int&&r.type==VType::Int) return Value(tn_mul(l.i, r.i)); return Value(); }
            /* r == -1 is handled apart: LLONG_MIN / -1 traps (SIGFPE). */
            if (op=="/") { if(l.type==VType::Int&&r.type==VType::Int&&r.i) return Value(r.i == -1 ? tn_sub(0, l.i) : l.i/r.i); return Value(); }
            if (op=="%") { if(l.type==VType::Int&&r.type==VType::Int&&r.i) return Value(r.i == -1 ? 0LL : l.i%r.i); return Value(); }
            if (op=="==") return Value(l.equals(r));
            if (op=="!=") return Value(!l.equals(r));
            if (op=="<")  return Value(l.cmp(r)<0);
            if (op=="<=") return Value(l.cmp(r)<=0);
            if (op==">")  return Value(l.cmp(r)>0);
            if (op==">=") return Value(l.cmp(r)>=0);
            if (op=="in") {
                std::string ls = l.to_str();
                if (r.type==VType::Str)    return Value(tn_find(r.s, ls)!=std::string::npos);
                if (r.type==VType::Array)  { for(auto& x:r.arr) if(x.equals(l)) return Value(true); return Value(false); }
                if (r.type==VType::Object) return Value(r.obj.count(ls)>0);
                return Value(false);
            }
            if (op=="not_in") {
                std::string ls = l.to_str();
                bool found = false;
                if (r.type==VType::Str)   found = tn_find(r.s, ls)!=std::string::npos;
                if (r.type==VType::Array) { for(auto& x:r.arr) if(x.equals(l)) { found=true; break; } }
                return Value(!found);
            }
            return Value();
        }

        case NT::Unop: {
            Value v = eval(n->ch[0].get(), sc);
            if (n->sval=="not") return Value(!v.truthy());
            if (n->sval=="-" && v.type==VType::Int) return Value(tn_sub(0, v.i));
            return Value();
        }

        case NT::IsDef: {
            bool result = false;
            const std::string& test = n->sval;
            Value vt;
            const Value& v = n->ch.empty() ? vt : *eval_ref(n->ch[0].get(), sc, vt);
            if (test=="defined") {
                result = (v.type != VType::Undef);
            } else if (test=="none"||test=="None") {
                result = v.type==VType::None;
            } else if (test=="string") {
                result = v.type==VType::Str;
            } else if (test=="integer"||test=="number") {
                result = (v.type==VType::Int||v.type==VType::Float);
            } else if (test=="iterable") {
                result = (v.type==VType::Array||v.type==VType::Str);
            } else if (test=="mapping") {
                result = v.type==VType::Object;
            } else if (test=="odd") {
                result = !n->ch.empty() && (v.to_int()%2!=0);
            } else if (test=="even") {
                result = !n->ch.empty() && (v.to_int()%2==0);
            }
            return Value(n->bval ? !result : result);
        }

        case NT::Filter: {
            Value vt;
            const Value& v = *eval_ref(n->ch[0].get(), sc, vt);
            const std::string& fn = n->sval;
            auto arg = [&](int i) -> Value {
                return (i+1 < (int)n->ch.size()) ? eval(n->ch[i+1].get(),sc) : Value();
            };
            if (fn=="trim") {
                std::string s = v.to_str();
                size_t a = s.find_first_not_of(" \t\r\n");
                size_t b = s.find_last_not_of(" \t\r\n");
                return (a==std::string::npos) ? Value(std::string("")) : Value(s.substr(a,b-a+1));
            }
            if (fn=="upper") { std::string s=v.to_str(); for(char& c:s) c=(char)toupper((unsigned char)c); return Value(s); }
            if (fn=="lower") { std::string s=v.to_str(); for(char& c:s) c=(char)tolower((unsigned char)c); return Value(s); }
            if (fn=="length"||fn=="count") {
                if (v.type==VType::Array)  return Value((long long)v.arr.size());
                if (v.type==VType::Object) return Value((long long)v.obj.size());
                return Value((long long)v.to_str().size());
            }
            if (fn=="default"||fn=="d") {
                bool use_default = (v.type==VType::Undef||v.type==VType::None);
                /* default(value, boolean) — second arg=true also triggers on falsy */
                if (!use_default && n->ch.size()>2 && arg(1).truthy())
                    use_default = !v.truthy();
                return use_default ? arg(0) : v;
            }
            if (fn=="replace") {
                std::string s=v.to_str(), from=arg(0).to_str(), to=arg(1).to_str();
                if (from.empty()) return Value(s);
                std::string r;
                size_t pos = 0;
                for (size_t hit; (hit = tn_find(s, from, pos)) != std::string::npos; pos = hit + from.size()) {
                    tn_charge(hit - pos + to.size());
                    r.append(s, pos, hit - pos);
                    r += to;
                }
                r.append(s, pos, std::string::npos);
                return Value(std::move(r));
            }
            if (fn=="join") {
                std::string sep = arg(0).to_str();
                if (v.type==VType::Array) {
                    std::string r;
                    for (size_t i=0;i<v.arr.size();i++) { if(i) { tn_charge(sep.size()); r+=sep; } r+=v.arr[i].to_str(); }
                    return Value(r);
                }
                return v;
            }
            if (fn=="int")   return Value(v.to_int());
            if (fn=="string") return Value(v.to_str());
            if (fn=="tojson"||fn=="safe"||fn=="e"||fn=="escape") return v;
            if (fn=="items") {
                /* dict.items() -> array of [key, value] pairs, consumed by
                 * `{% for k, v in x|items %}` (tuple-unpacking for, see
                 * NT::For's exec() case) — real chat templates use exactly
                 * this for tool-call argument serialization. Object keys
                 * iterate in std::map's sorted order (this engine's Value
                 * has no ordered-map type anywhere), matching this file's
                 * existing general object-iteration behavior elsewhere. */
                Value out_arr; out_arr.type = VType::Array;
                if (v.type == VType::Object) {
                    for (auto& kv : v.obj) {
                        Value pair; pair.type = VType::Array;
                        pair.arr.push_back(Value(kv.first));
                        pair.nest(kv.second);
                        pair.arr.push_back(kv.second);
                        out_arr.nest(pair);
                        out_arr.arr.push_back(std::move(pair));
                    }
                }
                return out_arr;
            }
            if (fn=="indent") {
                /* indent(width, first=false) */
                long long width = arg(0).to_int(); if (width<=0) width=4;
                tn_charge((size_t)std::min<long long>(width, (long long)TN_JINJA_MAX_WORK_BYTES));
                std::string s=v.to_str(), pad((size_t)width,' '), r;
                for (char c:s) { r+=c; if(c=='\n') { tn_charge(pad.size()); r+=pad; } }
                return Value(r);
            }
            /* Unknown filter — pass through */
            return v;
        }

        case NT::Call: {
            /* ch[0] = function expr, ch[1..] = args */

            /* Python string method calls (`content.split(...)`,
             * `.rstrip(...)`, `.startswith(...)`, etc.) — the callee is a
             * Getattr rather than a plain Ident. Qwen 3.6's
             * chat_template.jinja uses these to split an assistant
             * message's `<think>...</think>` reasoning block out of its
             * visible content on every multi-turn render (real Jinja/
             * Python str semantics, not a filter). */
            if (!n->ch.empty() && n->ch[0]->type==NT::Getattr) {
                const Node* ga = n->ch[0].get();
                Value rt;
                const Value& recv = *eval_ref(ga->ch[0].get(), sc, rt);
                const std::string& method = ga->sval;
                const std::string& s = recv.type == VType::Str ? recv.s : (rt = Value(recv.to_str()), rt.s);
                auto marg = [&](int i) -> Value { return (i+1 < (int)n->ch.size()) ? eval(n->ch[i+1].get(),sc) : Value(); };
                if (method=="split") {
                    std::string sep = marg(0).to_str();
                    Value out; out.type = VType::Array;
                    if (sep.empty()) { out.arr.push_back(Value(s)); return out; }
                    size_t pos = 0;
                    for (;;) {
                        size_t next = tn_find(s, sep, pos);
                        if (next == std::string::npos) { out.arr.push_back(Value(s.substr(pos))); break; }
                        tn_charge(sizeof(Value));
                        out.arr.push_back(Value(s.substr(pos, next-pos)));
                        pos = next + sep.size();
                    }
                    return out;
                }
                if (method=="strip"||method=="rstrip"||method=="lstrip") {
                    std::string chars = (n->ch.size()>1) ? marg(0).to_str() : std::string(" \t\r\n");
                    return Value(tn_strip(s, chars, method != "rstrip", method != "lstrip"));
                }
                if (method=="startswith") { std::string pre=marg(0).to_str(); return Value(s.size()>=pre.size() && s.compare(0,pre.size(),pre)==0); }
                if (method=="endswith")   { std::string suf=marg(0).to_str(); return Value(s.size()>=suf.size() && s.compare(s.size()-suf.size(),suf.size(),suf)==0); }
                /* Unknown method — fall through to Undef, matching this
                 * engine's general unknown-callee behavior. */
                return Value();
            }

            std::string fname;
            if (!n->ch.empty() && n->ch[0]->type==NT::Ident) fname=n->ch[0]->sval;
            if (fname=="raise_exception") return Value(); /* no-op */
            if (fname=="namespace") {
                /* namespace(k=v, ...) seeds the returned object from its
                 * keyword args (e.g. Qwen 3.6's
                 * `namespace(multi_step_tool=true, last_query_index=...)`)
                 * — positional args aren't valid namespace() syntax in
                 * Jinja, so only Kwarg children are consulted. */
                Value o; o.type=VType::Object;
                for (size_t i = 1; i < n->ch.size(); i++)
                    if (n->ch[i]->type == NT::Kwarg) {
                        Value v = eval(n->ch[i]->ch[0].get(), sc);
                        o.nest(v);
                        o.obj[n->ch[i]->sval] = std::move(v);
                    }
                return o;
            }
            if (fname=="range") {
                long long start=0, end_v=0, step=1;
                size_t nargs = n->ch.size()-1;
                if (nargs==1) end_v = eval(n->ch[1].get(),sc).to_int();
                else if (nargs>=2) { start=eval(n->ch[1].get(),sc).to_int(); end_v=eval(n->ch[2].get(),sc).to_int(); }
                if (nargs>=3) step=eval(n->ch[3].get(),sc).to_int();
                if (step==0) return Value();
                Value a; a.type=VType::Array;
                for (long long i=start; step>0?(i<end_v):(i>end_v); ) {
                    if (a.arr.size() >= TN_JINJA_MAX_RANGE) throw std::runtime_error("chat template range() too long");
                    tn_charge(sizeof(Value));
                    a.arr.push_back(Value(i));
                    if (step > 0 ? (i > LLONG_MAX - step) : (i < LLONG_MIN - step)) break;
                    i += step;
                }
                return a;
            }
            if (fname=="dict") { Value o; o.type=VType::Object; return o; }
            if (fname=="list") { Value a; a.type=VType::Array; return a; }

            if (const Node* def = sc.find_macro(fname)) {
                DepthGuard g(sc.macro_depth());
                /* Macros execute in their *definition* scope (root), not
                 * the call site's — matches real Jinja and keeps this
                 * simple (no closures to capture). ch[0]=body,
                 * ch[1..]=Param descriptors. Bind Kwarg call args to their
                 * named param first, then fill remaining params
                 * positionally in declaration order from the leftover
                 * (non-Kwarg) call args, then defaults for anything still
                 * unbound. */
                Scope msc(&sc.root());
                std::vector<std::string> bound_names;
                std::vector<size_t> positional_arg_idx;
                for (size_t i = 1; i < n->ch.size(); i++) {
                    if (n->ch[i]->type == NT::Kwarg) {
                        msc.set(n->ch[i]->sval, eval(n->ch[i]->ch[0].get(), sc));
                        bound_names.push_back(n->ch[i]->sval);
                    } else {
                        positional_arg_idx.push_back(i);
                    }
                }
                size_t pos_i = 0;
                for (size_t i = 1; i < def->ch.size(); i++) {
                    const Node* param = def->ch[i].get();
                    if (std::find(bound_names.begin(), bound_names.end(), param->sval) != bound_names.end())
                        continue;
                    Value pv = (pos_i < positional_arg_idx.size())
                                   ? eval(n->ch[positional_arg_idx[pos_i++]].get(), sc)
                                   : (!param->ch.empty() ? eval(param->ch[0].get(), msc) : Value());
                    msc.set(param->sval, std::move(pv));
                }
                std::string macro_out;
                exec(def->ch[0].get(), msc, macro_out);
                return Value(std::move(macro_out));
            }
            return Value();
        }

        case NT::Ternary: {
            Value cond = eval(n->ch[1].get(), sc);
            return cond.truthy() ? eval(n->ch[0].get(),sc) : eval(n->ch[2].get(),sc);
        }

        /* Transparent pass-through: only namespace() and macro-call
         * argument binding (see NT::Call) actually inspect a Kwarg's name;
         * every other positional consumer (range()/dict()/list(), builtin
         * filters' arg(i)) just wants the value. */
        case NT::Kwarg: return eval(n->ch[0].get(), sc);

        default: return Value();
    }
}

static void exec(const Node* n, Scope& sc, std::string& out) {
    FrameGuard fg;
    if (!n) return;
    switch (n->type) {

        case NT::Block:
            for (auto& c : n->ch) exec(c.get(), sc, out);
            break;

        case NT::Text:
            tn_charge(n->sval.size());
            out += n->sval;
            tn_jinja_check_output_bound(out);
            break;

        case NT::ExprOut:
            out += eval(n->ch[0].get(), sc).to_str();
            tn_jinja_check_output_bound(out);
            break;

        case NT::For: {
            Value iter = eval(n->ch[0].get(), sc);
            if (iter.type == VType::Array) {
                size_t sz = iter.arr.size();
                /* Tuple-unpacking target ("k,v" from parse_for, see its
                 * comment) vs. a single loop variable. */
                size_t comma = n->sval.find(',');
                std::string var1 = (comma == std::string::npos) ? n->sval : n->sval.substr(0, comma);
                std::string var2 = (comma == std::string::npos) ? "" : n->sval.substr(comma + 1);

                for (size_t i = 0; i < sz; i++) {
                    tn_charge(16 * sizeof(Value));   /* scope + loop object */
                    Scope child(&sc);
                    if (var2.empty()) {
                        child.set(var1, iter.arr[i]);
                    } else if (iter.arr[i].type == VType::Array && iter.arr[i].arr.size() >= 2) {
                        child.set(var1, iter.arr[i].arr[0]);
                        child.set(var2, iter.arr[i].arr[1]);
                    } else {
                        /* Not actually a pair (e.g. plain array iterated
                         * with a tuple target) — bind the whole item to
                         * var1, leave var2 undefined, rather than crash. */
                        child.set(var1, iter.arr[i]);
                    }
                    /* Loop variable object */
                    Value lv; lv.type = VType::Object;
                    lv.obj["index"]     = Value((long long)(i+1));
                    lv.obj["index0"]    = Value((long long)i);
                    lv.obj["first"]     = Value(i==0);
                    lv.obj["last"]      = Value(i==sz-1);
                    lv.obj["length"]    = Value((long long)sz);
                    lv.obj["revindex"]  = Value((long long)(sz-i));
                    lv.obj["revindex0"] = Value((long long)(sz-i-1));
                    lv.depth = iter.depth;
                    if (i > 0)      lv.obj["previtem"] = iter.arr[i-1];
                    if (i+1 < sz)   lv.obj["nextitem"] = iter.arr[i+1];
                    child.set("loop", std::move(lv));
                    exec(n->ch[1].get(), child, out);
                }
            }
            break;
        }

        case NT::IfChain: {
            /* Children: [cond0, body0, cond1, body1, ..., ?else_body]
             * null condition ptr means "else" branch */
            bool done = false;
            size_t i = 0;
            while (i+1 < n->ch.size()) {
                if (n->ch[i] == nullptr) {          /* else */
                    if (!done) exec(n->ch[i+1].get(), sc, out);
                    done = true;
                } else {
                    Value cond = eval(n->ch[i].get(), sc);
                    if (cond.truthy() && !done) {
                        exec(n->ch[i+1].get(), sc, out);
                        done = true;
                    }
                }
                i += 2;
            }
            break;
        }

        case NT::Set: {
            Value v = eval(n->ch[0].get(), sc);
            size_t dot = n->sval.find('.');
            if (dot == std::string::npos) {
                sc.set(n->sval, std::move(v));
            } else {
                /* `base.attr1.attr2 = v` — mutate the namespace object in
                 * place via get_ref() rather than sc.set(base, ...), which
                 * would silently replace the whole object with `v`. If the
                 * base var doesn't exist, no-op (matches this engine's
                 * undefined-tolerant behavior elsewhere). */
                Value* target = sc.get_ref(n->sval.substr(0, dot));
                std::vector<Value*> chain;
                size_t start = dot + 1;
                while (target) {
                    chain.push_back(target);
                    size_t next_dot = n->sval.find('.', start);
                    std::string attr = n->sval.substr(start, next_dot == std::string::npos ? std::string::npos : next_dot - start);
                    if (next_dot == std::string::npos) {
                        /* Re-derive depths bottom-up along the path. */
                        int d = v.depth;
                        for (size_t k = chain.size(); k-- > 0; ) {
                            if (d + 1 > TN_JINJA_MAX_VALUE_DEPTH)
                                throw std::runtime_error("chat template value nested too deeply");
                            if (chain[k]->depth < d + 1) chain[k]->depth = d + 1;
                            d = chain[k]->depth;
                        }
                        target->obj[attr] = std::move(v);
                        break;
                    }
                    target = &target->obj[attr];
                    start = next_dot + 1;
                }
            }
            break;
        }

        case NT::MacroDef:
            sc.def_macro(n->sval, n);
            break;

        default: break;
    }
}

/* ======================================================================== *
 *  SECTION 6 — PUBLIC C API
 * ======================================================================== */

extern "C" {

char *chat_template_apply(const char *tmpl_cstr,
                          const char * const *roles,
                          const char * const *contents,
                          int n_messages,
                          const char *bos_token_str,
                          const char *eos_token_str,
                          int add_generation_prompt)
{
    if (!tmpl_cstr) return nullptr;

    RenderBudget budget;
    struct Install {
        RenderBudget* prev;
        explicit Install(RenderBudget* b) : prev(g_rb) { g_rb = b; }
        ~Install() { g_rb = prev; }
    } install(&budget);
    try {
        auto toks = lex(std::string(tmpl_cstr));
        Parser p{toks, 0};
        auto ast = parse_block(p);

        Scope sc;
        sc.set("bos_token", Value(bos_token_str ? bos_token_str : ""));
        sc.set("eos_token", Value(eos_token_str ? eos_token_str : ""));
        sc.set("add_generation_prompt", Value(add_generation_prompt != 0));

        /* Build messages array */
        Value msgs; msgs.type = VType::Array;
        for (int i = 0; i < n_messages; i++) {
            Value msg; msg.type = VType::Object;
            msg.obj["role"]    = Value(roles    && roles[i]    ? roles[i]    : "");
            msg.obj["content"] = Value(contents && contents[i] ? contents[i] : "");
            msgs.arr.push_back(std::move(msg));
        }
        sc.set("messages", std::move(msgs));

        std::string out;
        exec(ast.get(), sc, out);

        char *result = (char*)malloc(out.size() + 1);
        if (result) memcpy(result, out.c_str(), out.size() + 1);
        return result;

    } catch (...) {
        return nullptr;
    }
}

} /* extern "C" */
