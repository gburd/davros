/*
 * chat_template.cpp — Jinja2 engine for LLM chat templates (C++17).
 *
 * Lexer → parser (AST) → tree-walking renderer, exposed to the C99 engine
 * through extern "C" (include/tokenizer/chat_template.h). Semantics follow
 * Jinja2 as Hugging Face transformers configures it for chat templates
 * (trim_blocks, lstrip_blocks, raise_exception, strftime_now, tojson
 * without ASCII escaping). The reference is Jinja2 3.1 itself: the corpus
 * test (tests/test_chat_template_corpus.c) compares against its output.
 *
 * Pure C++17 + STL; rendering is a one-time pre-inference cost.
 */

#include "tokenizer/chat_template.h"

#include <algorithm>
#include <charconv>
#include <cctype>
#include <climits>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

/* ======================================================================== *
 *  SECTION 0 — LIMITS (2026-11-10)
 *
 *  A template can come from a request (allow_request_template is on by
 *  default), so parsing and rendering are a trust boundary. Each limit makes
 *  a hostile template fail closed (NULL → HTTP 400) instead of exhausting
 *  the stack, the CPU or memory:
 *    - TN_JINJA_MAX_DEPTH: parser recursion and macro-call nesting.
 *    - TN_JINJA_MAX_AST_HEIGHT: height of any parsed tree. `x+1+1+...`,
 *      `x.a.a...`, `x|f|f...` are parsed by loops, not recursion, but
 *      evaluating or freeing them recurses once per level.
 *    - TN_JINJA_MAX_FRAMES: nested eval/exec calls at render time.
 *    - TN_JINJA_MAX_STEPS: total eval/exec calls (nested loops, range()).
 *    - TN_JINJA_MAX_WORK_BYTES: bytes copied or created while rendering;
 *      bounds memory and the CPU spent on string and list work. Charged
 *      before allocating.
 *    - TN_JINJA_MAX_STRING_BYTES: size of any one string value.
 *    - TN_JINJA_MAX_VALUE_DEPTH: nesting of lists/objects in one value
 *      (copying, printing and freeing a value recurse once per level).
 *    - TN_JINJA_MAX_RANGE: elements one range() call may create.
 *  Substring search is linear (tn_find) and charged, so no string operation
 *  costs more than the bytes it is charged for.
 *  Measured on llama.cpp's 75 reference templates with 64 messages of
 *  64 KiB each: at most 29 frames, 19.3k steps and 115 MiB of work bytes.
 *  At the frame and height caps a release build needs about 192 KiB of
 *  stack (ASan builds about 2 MiB); renders run on the device thread.
 *  TN_JINJA_MAX_STEPS is sized so the slowest step-bound render (a tight
 *  nested loop) stops within about 50 ms in a release build (measured
 *  2026-11-10 on a Xeon, gcc -O3).
 * ======================================================================== */

#define TN_JINJA_MAX_DEPTH      64
#define TN_JINJA_MAX_AST_HEIGHT 128
#define TN_JINJA_MAX_FRAMES     128
#define TN_JINJA_MAX_STEPS      100000LL
#define TN_JINJA_MAX_WORK_BYTES ((size_t)128 << 20)
#define TN_JINJA_MAX_STRING_BYTES ((size_t)64 << 20)
#define TN_JINJA_MAX_VALUE_DEPTH 64
#define TN_JINJA_MAX_RANGE      65536

/* Usage of one render; set for the duration of a render on the calling
 * thread (a render never yields, so thread-local is per render). */
struct RenderBudget {
    long long steps = 0;
    size_t    bytes = 0;
    int       frames = 0;
};
static thread_local RenderBudget* g_rb = nullptr;

/* Error with a source position (byte offset; -1 = unknown). */
struct TmplError : std::runtime_error {
    long pos;
    TmplError(const std::string& m, long p = -1) : std::runtime_error(m), pos(p) {}
};
/* raise_exception() from the template itself. */
struct TmplRaise : TmplError {
    using TmplError::TmplError;
};

/* Source position of the node being evaluated, for errors raised without
 * one (integer overflow, budget). */
static thread_local long g_pos = -1;
[[noreturn]] static void fail(const std::string& m, long pos = -1) { throw TmplError(m, pos >= 0 ? pos : g_pos); }

static void tn_charge(size_t n) {
    RenderBudget* b = g_rb;
    if (!b) return;
    if (n > TN_JINJA_MAX_STRING_BYTES) fail("chat template built an oversized value");
    if (n > TN_JINJA_MAX_WORK_BYTES - b->bytes) fail("chat template used too much memory or time");
    b->bytes += n;
}

/* Overflow-checked int64 arithmetic: templates are untrusted, and signed
 * overflow (or INT64_MIN / -1, which traps) must not be reachable. */
[[noreturn]] static void tn_int_overflow() { fail("chat template integer overflow"); }
static long long tn_add(long long a, long long b) {
    if ((b > 0 && a > LLONG_MAX - b) || (b < 0 && a < LLONG_MIN - b)) tn_int_overflow();
    return a + b;
}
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
/* Python floor division and modulo (result takes the divisor's sign). */
static long long tn_floordiv(long long a, long long b) {
    if (b == 0) fail("division by zero");
    if (b == -1) return tn_sub(0, a);
    long long q = a / b;
    if ((a % b != 0) && ((a < 0) != (b < 0))) q--;
    return q;
}
static long long tn_mod(long long a, long long b) {
    if (b == 0) fail("modulo by zero");
    if (b == -1) return 0;
    long long r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) r += b;
    return r;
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
    std::vector<size_t> failv(m, 0);
    for (size_t i = 1, k = 0; i < m; i++) {
        while (k && nee[i] != nee[k]) k = failv[k - 1];
        if (nee[i] == nee[k]) k++;
        failv[i] = k;
    }
    for (size_t i = from, k = 0; i < hay.size(); i++) {
        while (k && hay[i] != nee[k]) k = failv[k - 1];
        if (hay[i] == nee[k]) k++;
        if (k == m) return i + 1 - m;
    }
    return std::string::npos;
}

/* Last occurrence of nee in hay[0, end); linear (reverse KMP). */
static size_t tn_rfind(const std::string& hay, const std::string& nee, size_t end = std::string::npos) {
    if (end > hay.size()) end = hay.size();
    std::string h(hay.rbegin() + (long)(hay.size() - end), hay.rend()), n(nee.rbegin(), nee.rend());
    size_t p = tn_find(h, n);
    return p == std::string::npos ? p : end - p - nee.size();
}

/* Parses a double from [first, last) with std::from_chars's grammar: an
 * optional '-', then decimal digits with an optional fraction and exponent,
 * "inf"/"infinity" or "nan" (case-insensitive, nan with an optional
 * "(chars)"); no leading '+', whitespace or hex.  Returns the end of the
 * number, or nullptr when there is none or it is out of range (overflow, or
 * nonzero digits that round to zero), the cases from_chars reports as errors.
 *
 * Not from_chars itself: FreeBSD's libc++ (and others before LLVM 20) deletes
 * the floating-point overloads.  strtod does the conversion, correctly rounded
 * on every libc davros builds on, and the scan above fixes the extent so its
 * wider grammar (hex, "+", whitespace) never applies.  The decimal point is
 * swapped for the current locale's so a setlocale() elsewhere cannot change
 * what a template's numbers mean. */
static const char* tn_parse_double(const char* first, const char* last, double* out) {
    const char* p = first;
    if (p < last && *p == '-') p++;
    auto word = [&](const char* w) {
        size_t n = strlen(w);
        if ((size_t)(last - p) < n) return false;
        for (size_t i = 0; i < n; i++)
            if (std::tolower((unsigned char)p[i]) != w[i]) return false;
        p += n;
        return true;
    };
    bool nonzero = false, special = false;
    if (word("infinity") || word("inf")) {
        special = true;
    } else if (word("nan")) {
        special = true;
        const char* q = p;
        if (q < last && *q == '(') {
            q++;
            while (q < last && (std::isalnum((unsigned char)*q) || *q == '_')) q++;
            if (q < last && *q == ')') p = q + 1;
        }
    } else {
        int digits = 0;
        for (; p < last && *p >= '0' && *p <= '9'; p++, digits++) nonzero |= *p != '0';
        if (p < last && *p == '.')
            for (p++; p < last && *p >= '0' && *p <= '9'; p++, digits++) nonzero |= *p != '0';
        if (digits == 0) return nullptr;
        if (p < last && (*p == 'e' || *p == 'E')) {
            const char* q = p + 1;
            if (q < last && (*q == '+' || *q == '-')) q++;
            if (q < last && *q >= '0' && *q <= '9') {
                while (q < last && *q >= '0' && *q <= '9') q++;
                p = q;
            }
        }
    }
    std::string buf(first, p);
    const char* dp = localeconv()->decimal_point;
    size_t dot = buf.find('.');
    if (!special && dot != std::string::npos && dp && strcmp(dp, ".") != 0) buf.replace(dot, 1, dp);
    double d = strtod(buf.c_str(), nullptr);
    if (!special && (std::isinf(d) || (d == 0 && nonzero))) return nullptr;
    *out = d;
    return p;
}

static bool is_space_ch(unsigned char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v'; }

/* Python str.strip/lstrip/rstrip with a byte set (NULL = whitespace). */
static std::string tn_strip(const std::string& s, const std::string* chars, bool left, bool right) {
    tn_charge(s.size() + (chars ? chars->size() : 0));
    bool in[256] = {false};
    if (chars) for (unsigned char c : *chars) in[c] = true;
    else for (int c = 0; c < 256; c++) in[c] = is_space_ch((unsigned char)c);
    size_t a = 0, b = s.size();
    if (left)  while (a < b && in[(unsigned char)s[a]]) a++;
    if (right) while (b > a && in[(unsigned char)s[b - 1]]) b--;
    return s.substr(a, b - a);
}

/* ======================================================================== *
 *  SECTION 1 — VALUES
 * ======================================================================== */

enum class VType { Undef, None, Bool, Int, Float, Str, Array, Object, Func };

struct Node;
struct Value;

/* Lists and dicts are shared by reference, as in Python (`ns.ids.append(x)`
 * mutates the list that `ns` holds). Objects keep insertion order.
 * Nesting is bounded so that printing, comparing and freeing a value (all
 * recursive) stay within the stack: `depth` bounds the nesting below a
 * container. When a container is first placed inside another it gets a
 * `limit` (its depth plus a small reserve, so `ns.items.append({...})`
 * works) and may never grow past it; the holder's depth counts the limit.
 * So recorded depths stay upper bounds, and no cycle can form (a container
 * would have to hold something deeper than its own limit). */
#define TN_JINJA_NEST_RESERVE 4
struct ListData { std::vector<Value> v; int depth = 1, limit = 0; bool nested = false; };
struct DictData { std::vector<std::pair<std::string, Value>> kv; int depth = 1, limit = 0; bool nested = false; };

struct Value {
    VType type = VType::Undef;
    bool b = false;
    long long i = 0;
    double f = 0.0;
    std::string s;                                    /* Str; Func: builtin name */
    std::shared_ptr<ListData> arr;                    /* Array */
    std::shared_ptr<DictData> obj;                    /* Object */
    const Node* fn = nullptr;                         /* Func: macro definition */
    void* closure = nullptr;                          /* Func: Scope the macro was defined in */
    bool ns = false;                                  /* Object made by namespace() */
    bool markup = false;                              /* Str from |safe or |escape (Jinja2 Markup) */
    bool tuple = false;                               /* Array printed as a tuple */

    Value() = default;
    explicit Value(VType t) : type(t) {
        if (t == VType::Array) { tn_charge(sizeof(ListData)); arr = std::make_shared<ListData>(); }
        if (t == VType::Object) { tn_charge(sizeof(DictData)); obj = std::make_shared<DictData>(); }
    }
    explicit Value(bool v) : type(VType::Bool), b(v) {}
    explicit Value(long long v) : type(VType::Int), i(v) {}
    explicit Value(double v) : type(VType::Float), f(v) {}
    Value(const std::string& v) : type(VType::Str), s((tn_charge(v.size()), v)) {} // NOLINT
    Value(std::string&& v) : type(VType::Str), s((tn_charge(v.size()), std::move(v))) {} // NOLINT
    Value(const char* v) : type(VType::Str), s(v ? v : "") { tn_charge(s.size()); } // NOLINT
    Value(const Value& o) : type(o.type), b(o.b), i(o.i), f(o.f),
                            s((tn_charge(sizeof(Value) + o.s.size()), o.s)), arr(o.arr), obj(o.obj),
                            fn(o.fn), closure(o.closure), ns(o.ns), markup(o.markup), tuple(o.tuple) {}
    Value(Value&&) noexcept = default;
    Value& operator=(const Value& o) { if (this != &o) { Value t(o); *this = std::move(t); } return *this; }
    Value& operator=(Value&&) noexcept = default;

    static Value list() { return Value(VType::Array); }
    static Value dict() { return Value(VType::Object); }

    bool is_undef() const { return type == VType::Undef; }
    bool is_none() const { return type == VType::None; }
    bool is_str() const { return type == VType::Str; }
    bool is_num() const { return type == VType::Int || type == VType::Float || type == VType::Bool; }
    bool is_list() const { return type == VType::Array; }
    bool is_dict() const { return type == VType::Object; }
    std::vector<Value>& L() const { return arr->v; }

    int depth() const { return is_list() ? arr->depth : is_dict() ? obj->depth : 0; }
    /* Record that `c` is being placed inside this container. `reserve` is
     * set when storing into a namespace attribute, whose lists are then
     * typically appended to (`ns.calls.append({...})`). */
    void hold(const Value& c, bool reserve = false) {
        int need = 1;
        if (c.is_list() || c.is_dict()) {
            int cd = c.is_list() ? c.arr->depth : c.obj->depth;
            int& cl = c.is_list() ? c.arr->limit : c.obj->limit;
            bool& cn = c.is_list() ? c.arr->nested : c.obj->nested;
            if (!cn) { cn = true; cl = std::min(TN_JINJA_MAX_VALUE_DEPTH, cd + (reserve ? TN_JINJA_NEST_RESERVE : 0)); }
            need = cl + 1;
        }
        /* read after the update above: c may be this container */
        int& my_depth = is_list() ? arr->depth : obj->depth;
        bool my_nested = is_list() ? arr->nested : obj->nested;
        int my_limit = is_list() ? arr->limit : obj->limit;
        if (need <= my_depth) return;
        if (need > (my_nested ? my_limit : TN_JINJA_MAX_VALUE_DEPTH)) fail("chat template value nested too deeply");
        my_depth = need;
    }
    void push(Value c) { hold(c); tn_charge(sizeof(Value)); arr->v.push_back(std::move(c)); }

    bool truthy() const {
        switch (type) {
            case VType::Undef: case VType::None: return false;
            case VType::Bool:  return b;
            case VType::Int:   return i != 0;
            case VType::Float: return f != 0.0;
            case VType::Str:   return !s.empty();
            case VType::Array: return !arr->v.empty();
            case VType::Object: return !obj->kv.empty();
            case VType::Func:  return true;
        }
        return false;
    }
    double num() const { return type == VType::Float ? f : type == VType::Bool ? (b ? 1 : 0) : (double)i; }

    /* Dict lookups are linear (dicts in templates are small) and charged,
     * so a huge dict cannot make lookups an unbounded cost. */
    const Value* get(const std::string& k) const {
        if (type != VType::Object) return nullptr;
        tn_charge(obj->kv.size() * 8);
        for (auto& kv : obj->kv) if (kv.first == k) return &kv.second;
        return nullptr;
    }
    void put(const std::string& k, Value v, bool reserve = false) {
        hold(v, reserve);
        for (auto& kv : obj->kv) if (kv.first == k) { kv.second = std::move(v); return; }
        tn_charge(sizeof(Value) + k.size() + obj->kv.size() * 8);
        obj->kv.emplace_back(k, std::move(v));
    }
};

/* Dict keys are strings; a key written as a number or bool literal
 * ({0: 0, 512: 128}) is stored tagged with a leading \x01, which cannot
 * occur in a JSON key (control characters are escaped) or in a template
 * string literal that matters for chat formatting. */
static std::string key_of(const Value& k) {
    if (k.is_str()) return k.s;
    if (k.type == VType::Int) return "\x01i" + std::to_string(k.i);
    if (k.type == VType::Bool) return "\x01i" + std::to_string(k.b ? 1 : 0);
    if (k.is_none()) return "\x01n";
    fail("unsupported dict key type");
}
static Value key_value(const std::string& k) {
    if (k.size() >= 2 && k[0] == '\x01') {
        if (k[1] == 'n') return Value(VType::None);
        return Value(std::strtoll(k.c_str() + 2, nullptr, 10));
    }
    return Value(k);
}

/* Python float repr: shortest round-trip digits, "1.0" style for integral
 * values, exponent form outside [1e-4, 1e16). */
static std::string float_repr(double d) {
    if (std::isnan(d)) return "nan";
    if (std::isinf(d)) return d < 0 ? "-inf" : "inf";
    if (d == 0) return std::signbit(d) ? "-0.0" : "0.0";
    char buf[64];
    double a = std::fabs(d);
    std::to_chars_result r;
    if (a >= 1e16 || a < 1e-4) {
        r = std::to_chars(buf, buf + sizeof buf, d, std::chars_format::scientific);
        std::string s(buf, r.ptr);
        /* C++ "1e+20" / "1.5e-07" already match Python's exponent form. */
        return s;
    }
    r = std::to_chars(buf, buf + sizeof buf, d, std::chars_format::fixed);
    std::string s(buf, r.ptr);
    if (s.find('.') == std::string::npos) s += ".0";
    return s;
}

static void append_str(std::string& out, const std::string& s) { tn_charge(s.size()); out += s; }

/* Python repr of a string: single quotes unless it contains ' and no ". */
static void repr_str(std::string& out, const std::string& s) {
    char q = (s.find('\'') != std::string::npos && s.find('"') == std::string::npos) ? '"' : '\'';
    tn_charge(s.size() + 2);
    out += q;
    for (unsigned char c : s) {
        if (c == (unsigned char)q || c == '\\') { out += '\\'; out += (char)c; }
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20 || c == 0x7f) { char b[8]; snprintf(b, sizeof b, "\\x%02x", c); out += b; }
        else out += (char)c;
    }
    out += q;
}

static void to_str_into(std::string& out, const Value& v, int depth);

/* Python repr, used for items inside lists/dicts and for `{{ list }}`. */
static void repr_into(std::string& out, const Value& v, int depth) {
    if (depth > TN_JINJA_MAX_VALUE_DEPTH) fail("chat template value nested too deeply");
    if (v.type == VType::Str) { repr_str(out, v.s); return; }
    to_str_into(out, v, depth);
}

static void to_str_into(std::string& out, const Value& v, int depth) {
    if (depth > TN_JINJA_MAX_VALUE_DEPTH) fail("chat template value nested too deeply");
    switch (v.type) {
        case VType::Undef: return;
        case VType::None:  append_str(out, "None"); return;
        case VType::Bool:  append_str(out, v.b ? "True" : "False"); return;
        case VType::Int:   append_str(out, std::to_string(v.i)); return;
        case VType::Float: append_str(out, float_repr(v.f)); return;
        case VType::Str:   append_str(out, v.s); return;
        case VType::Func:  append_str(out, "<function>"); return;
        case VType::Array: {
            out += v.tuple ? '(' : '[';
            for (size_t k = 0; k < v.L().size(); k++) {
                if (k) append_str(out, ", ");
                repr_into(out, v.L()[k], depth + 1);
            }
            if (v.tuple && v.L().size() == 1) out += ',';
            out += v.tuple ? ')' : ']';
            return;
        }
        case VType::Object: {
            if (v.ns) append_str(out, "<Namespace ");
            out += '{';
            bool first = true;
            for (auto& kv : v.obj->kv) {
                if (!first) append_str(out, ", ");
                first = false;
                repr_into(out, key_value(kv.first), depth + 1);
                append_str(out, ": ");
                repr_into(out, kv.second, depth + 1);
            }
            out += '}';
            if (v.ns) out += '>';
            return;
        }
    }
}

static std::string to_str(const Value& v) {
    if (v.type == VType::Str) { tn_charge(v.s.size()); return v.s; }
    std::string out;
    to_str_into(out, v, 0);
    return out;
}

/* Number of UTF-8 code points (Python len of str). */
static size_t u8_len(const std::string& s) {
    size_t n = 0;
    for (unsigned char c : s) if ((c & 0xC0) != 0x80) n++;
    return n;
}
/* Splits s into code points. */
static std::vector<std::string> u8_chars(const std::string& s) {
    tn_charge(s.size() * 2 + s.size() * sizeof(std::string));
    std::vector<std::string> out;
    for (size_t k = 0; k < s.size();) {
        size_t e = k + 1;
        while (e < s.size() && ((unsigned char)s[e] & 0xC0) == 0x80) e++;
        out.emplace_back(s, k, e - k);
        k = e;
    }
    return out;
}

/* JSON (Python json.dumps, ensure_ascii=False by default). */
struct JsonOpts {
    int indent = -1;               /* -1: compact one-line form */
    std::string indent_str;
    std::string item_sep = ", ", key_sep = ": ";
    bool ensure_ascii = false;
    bool sort_keys = false;
};

static void json_str(std::string& out, const std::string& s, bool ascii) {
    tn_charge(s.size() * 2 + 2);
    out += '"';
    for (size_t k = 0; k < s.size(); k++) {
        unsigned char c = (unsigned char)s[k];
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            default:
                if (c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); out += b; }
                else if (c >= 0x80 && ascii) {
                    /* decode one UTF-8 sequence → \uXXXX (surrogate pairs) */
                    unsigned cp = 0; int extra = 0;
                    if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; extra = 1; }
                    else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; extra = 2; }
                    else if ((c & 0xF8) == 0xF0) { cp = c & 0x07; extra = 3; }
                    else { cp = 0xFFFD; }
                    for (int e = 0; e < extra && k + 1 < s.size(); e++) cp = (cp << 6) | ((unsigned char)s[++k] & 0x3F);
                    char b[16];
                    if (cp >= 0x10000) {
                        cp -= 0x10000;
                        snprintf(b, sizeof b, "\\u%04x\\u%04x", 0xD800 + (cp >> 10), 0xDC00 + (cp & 0x3FF));
                    } else snprintf(b, sizeof b, "\\u%04x", cp);
                    out += b;
                } else out += (char)c;
        }
    }
    out += '"';
}

static void json_into(std::string& out, const Value& v, const JsonOpts& o, int depth) {
    if (depth > TN_JINJA_MAX_VALUE_DEPTH) fail("chat template value nested too deeply");
    auto nl = [&](int d) {
        if (o.indent < 0) return;
        tn_charge(1 + o.indent_str.size() * (size_t)d);
        out += '\n';
        for (int k = 0; k < d; k++) out += o.indent_str;
    };
    switch (v.type) {
        case VType::Undef: case VType::None: append_str(out, "null"); return;
        case VType::Bool: append_str(out, v.b ? "true" : "false"); return;
        case VType::Int: append_str(out, std::to_string(v.i)); return;
        case VType::Float:
            if (std::isnan(v.f)) append_str(out, "NaN");
            else if (std::isinf(v.f)) append_str(out, v.f < 0 ? "-Infinity" : "Infinity");
            else append_str(out, float_repr(v.f));
            return;
        case VType::Str: json_str(out, v.s, o.ensure_ascii); return;
        case VType::Func: fail("Object of type function is not JSON serializable");
        case VType::Array: {
            if (v.L().empty()) { append_str(out, "[]"); return; }
            out += '[';
            for (size_t k = 0; k < v.L().size(); k++) {
                if (k) append_str(out, o.item_sep);
                nl(depth + 1);
                json_into(out, v.L()[k], o, depth + 1);
            }
            nl(depth);
            out += ']';
            return;
        }
        case VType::Object: {
            if (v.obj->kv.empty()) { append_str(out, "{}"); return; }
            std::vector<const std::pair<std::string, Value>*> items;
            for (auto& kv : v.obj->kv) items.push_back(&kv);
            if (o.sort_keys) std::stable_sort(items.begin(), items.end(), [](auto a, auto b) { return a->first < b->first; });
            out += '{';
            for (size_t k = 0; k < items.size(); k++) {
                if (k) append_str(out, o.item_sep);
                nl(depth + 1);
                Value kk = key_value(items[k]->first);
                if (kk.is_str()) json_str(out, kk.s, o.ensure_ascii);
                else { std::string ks; to_str_into(ks, kk, depth + 1); json_str(out, kk.is_none() ? "null" : ks, o.ensure_ascii); }
                append_str(out, o.key_sep);
                json_into(out, items[k]->second, o, depth + 1);
            }
            nl(depth);
            out += '}';
            return;
        }
    }
}

/* ---- JSON parsing (input messages/tools, `from_json`) ---- */
struct JsonParser {
    const char* p;
    const char* end;
    int depth = 0;
    [[noreturn]] void bad(const char* what) { fail(std::string("invalid JSON: ") + what); }
    void ws() { while (p < end && is_space_ch((unsigned char)*p)) p++; }
    static void put_utf8(std::string& s, unsigned cp) {
        if (cp < 0x80) s += (char)cp;
        else if (cp < 0x800) { s += (char)(0xC0 | (cp >> 6)); s += (char)(0x80 | (cp & 0x3F)); }
        else if (cp < 0x10000) { s += (char)(0xE0 | (cp >> 12)); s += (char)(0x80 | ((cp >> 6) & 0x3F)); s += (char)(0x80 | (cp & 0x3F)); }
        else { s += (char)(0xF0 | (cp >> 18)); s += (char)(0x80 | ((cp >> 12) & 0x3F)); s += (char)(0x80 | ((cp >> 6) & 0x3F)); s += (char)(0x80 | (cp & 0x3F)); }
    }
    unsigned hex4() {
        if (end - p < 4) bad("short \\u escape");
        unsigned v = 0;
        for (int k = 0; k < 4; k++) {
            char c = *p++;
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (unsigned)(c - '0');
            else if (c >= 'a' && c <= 'f') v |= (unsigned)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (unsigned)(c - 'A' + 10);
            else bad("bad \\u escape");
        }
        return v;
    }
    std::string str() {
        if (p >= end || *p != '"') bad("expected string");
        p++;
        std::string s;
        while (p < end && *p != '"') {
            char c = *p++;
            if (c != '\\') { s += c; continue; }
            if (p >= end) bad("bad escape");
            char e = *p++;
            switch (e) {
                case '"': s += '"'; break;  case '\\': s += '\\'; break; case '/': s += '/'; break;
                case 'b': s += '\b'; break; case 'f': s += '\f'; break;  case 'n': s += '\n'; break;
                case 'r': s += '\r'; break; case 't': s += '\t'; break;
                case 'u': {
                    unsigned cp = hex4();
                    if (cp >= 0xD800 && cp < 0xDC00 && end - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                        p += 2;
                        unsigned lo = hex4();
                        if (lo >= 0xDC00 && lo < 0xE000) cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        else { put_utf8(s, 0xFFFD); cp = lo; }
                    }
                    put_utf8(s, cp);
                    break;
                }
                default: bad("bad escape");
            }
        }
        if (p >= end) bad("unterminated string");
        p++;
        tn_charge(s.size());
        return s;
    }
    Value parse() {
        ws();
        if (p >= end) bad("unexpected end");
        if (++depth > TN_JINJA_MAX_VALUE_DEPTH) bad("nested too deeply");
        Value v;
        char c = *p;
        if (c == '{') {
            p++;
            v = Value::dict();
            ws();
            if (p < end && *p == '}') { p++; }
            else for (;;) {
                ws();
                std::string k = str();
                ws();
                if (p >= end || *p != ':') bad("expected ':'");
                p++;
                Value item = parse();
                v.put(k, std::move(item));
                ws();
                if (p < end && *p == ',') { p++; continue; }
                if (p < end && *p == '}') { p++; break; }
                bad("expected ',' or '}'");
            }
        } else if (c == '[') {
            p++;
            v = Value::list();
            ws();
            if (p < end && *p == ']') { p++; }
            else for (;;) {
                v.push(parse());
                ws();
                if (p < end && *p == ',') { p++; continue; }
                if (p < end && *p == ']') { p++; break; }
                bad("expected ',' or ']'");
            }
        } else if (c == '"') {
            v = Value(str());
        } else if (end - p >= 4 && !strncmp(p, "true", 4)) { p += 4; v = Value(true); }
        else if (end - p >= 5 && !strncmp(p, "false", 5)) { p += 5; v = Value(false); }
        else if (end - p >= 4 && !strncmp(p, "null", 4)) { p += 4; v = Value(VType::None); }
        else if (c == '-' || (c >= '0' && c <= '9')) {
            const char* s0 = p;
            bool isf = false;
            if (*p == '-') p++;
            while (p < end && ((*p >= '0' && *p <= '9') || *p == '.' || *p == 'e' || *p == 'E' || *p == '+' || *p == '-')) {
                if (*p == '.' || *p == 'e' || *p == 'E') isf = true;
                p++;
            }
            long long iv = 0;
            if (!isf && std::from_chars(s0, p, iv).ec == std::errc()) v = Value(iv);
            else {
                double d = 0;
                if (!tn_parse_double(s0, p, &d)) bad("bad number");
                v = Value(d);
            }
        } else bad("unexpected character");
        depth--;
        return v;
    }
};

static Value json_parse(const std::string& s) {
    JsonParser jp{s.data(), s.data() + s.size()};
    Value v = jp.parse();
    jp.ws();
    if (jp.p != jp.end) jp.bad("trailing characters");
    return v;
}

/* Python equality (1 == 1.0 == True; lists/dicts element-wise). */
static bool val_eq(const Value& a, const Value& b, int depth = 0) {
    if (depth > TN_JINJA_MAX_VALUE_DEPTH) fail("chat template value nested too deeply");
    if (a.is_num() && b.is_num()) {
        if (a.type == VType::Float || b.type == VType::Float) return a.num() == b.num();
        long long x = a.type == VType::Bool ? a.b : a.i, y = b.type == VType::Bool ? b.b : b.i;
        return x == y;
    }
    if (a.type != b.type) return false;
    switch (a.type) {
        case VType::Undef: case VType::None: return true;
        case VType::Str: return a.s == b.s;
        case VType::Func: return a.fn == b.fn && a.s == b.s;
        case VType::Array:
            if (a.arr == b.arr) return true;
            if (a.L().size() != b.L().size()) return false;
            for (size_t k = 0; k < a.L().size(); k++) if (!val_eq(a.L()[k], b.L()[k], depth + 1)) return false;
            return true;
        case VType::Object:
            if (a.obj == b.obj) return true;
            if (a.obj->kv.size() != b.obj->kv.size()) return false;
            for (auto& kv : a.obj->kv) {
                const Value* o = b.get(kv.first);
                if (!o || !val_eq(kv.second, *o, depth + 1)) return false;
            }
            return true;
        default: return false;
    }
}

/* Python ordering; raises on incomparable types. */
static int val_cmp(const Value& a, const Value& b, int depth = 0) {
    if (depth > TN_JINJA_MAX_VALUE_DEPTH) fail("chat template value nested too deeply");
    if (a.is_num() && b.is_num()) {
        if (a.type == VType::Float || b.type == VType::Float) { double x = a.num(), y = b.num(); return x < y ? -1 : x > y; }
        long long x = a.type == VType::Bool ? a.b : a.i, y = b.type == VType::Bool ? b.b : b.i;
        return x < y ? -1 : x > y;
    }
    if (a.is_str() && b.is_str()) { int c = a.s.compare(b.s); return c < 0 ? -1 : c > 0; }
    if (a.is_list() && b.is_list()) {
        size_t n = std::min(a.L().size(), b.L().size());
        for (size_t k = 0; k < n; k++) if (int c = val_cmp(a.L()[k], b.L()[k], depth + 1)) return c;
        return a.L().size() < b.L().size() ? -1 : a.L().size() > b.L().size();
    }
    fail("'<' not supported between these types");
}


/* ======================================================================== *
 *  SECTION 2 — LEXER
 *
 *  Whitespace handling matches Jinja2 with trim_blocks=True and
 *  lstrip_blocks=True (the Hugging Face chat-template configuration):
 *  - one trailing newline of the template is dropped;
 *  - a newline right after a block or comment tag (%} #}) is dropped;
 *  - spaces/tabs from the start of a line up to a block or comment tag
 *    ({% {#) are dropped (not before {{);
 *  - "-" strips all whitespace on that side; "+" disables lstrip/trim.
 * ======================================================================== */

enum class TK {
    Eof, Text, Str, Int, Float, Name,
    EqEq, Neq, Lt, Le, Gt, Ge, Eq,
    Plus, Minus, Star, Slash, SlashSlash, Percent, Pow, Tilde,
    Pipe, Comma, Dot, Colon, Lbracket, Rbracket, Lparen, Rparen, Lbrace, Rbrace,
    StmtOpen, StmtClose, ExprOpen, ExprClose
};

struct Token {
    TK type = TK::Eof;
    std::string s;
    long long iv = 0;
    double fv = 0;
    long pos = 0;
};

static std::vector<Token> lex(const std::string& src_in) {
    std::string src = src_in;
    if (!src.empty() && src.back() == '\n') {          /* keep_trailing_newline=False */
        src.pop_back();
        if (!src.empty() && src.back() == '\r') src.pop_back();
    }
    std::vector<Token> toks;
    const char* base = src.c_str();
    const char* p = base;
    const char* end = base + src.size();
    auto push = [&](TK t, const char* at) { Token k; k.type = t; k.pos = (long)(at - base); toks.push_back(std::move(k)); };
    bool trim_next_nl = false;     /* previous tag was %} or #} (trim_blocks) */
    bool strip_next_ws = false;    /* previous tag ended with -%} -}} -#} */

    while (p < end) {
        /* Text up to the next tag opener. */
        const char* t0 = p;
        while (p < end && !(p[0] == '{' && p + 1 < end && (p[1] == '{' || p[1] == '%' || p[1] == '#'))) ++p;
        std::string text(t0, (size_t)(p - t0));
        if (p < end) {
            char kind = p[1];
            char ctl = (p + 2 < end) ? p[2] : 0;
            if (ctl == '-') {
                size_t k = text.size();
                while (k > 0 && is_space_ch((unsigned char)text[k - 1])) k--;
                text.resize(k);
            } else if (ctl != '+' && kind != '{') {
                /* lstrip_blocks: spaces/tabs between line start and the tag */
                size_t k = text.size();
                while (k > 0 && (text[k - 1] == ' ' || text[k - 1] == '\t')) k--;
                if (k > 0 ? text[k - 1] == '\n' : t0 == base) text.resize(k);
            }
        }
        if (strip_next_ws) {
            size_t k = 0;
            while (k < text.size() && is_space_ch((unsigned char)text[k])) k++;
            text.erase(0, k);
        } else if (trim_next_nl) {
            if (!text.empty() && text[0] == '\n') text.erase(0, 1);
            else if (text.size() >= 2 && text[0] == '\r' && text[1] == '\n') text.erase(0, 2);
        }
        strip_next_ws = trim_next_nl = false;
        if (!text.empty()) {
            Token k; k.type = TK::Text; k.s = std::move(text); k.pos = (long)(t0 - base);
            toks.push_back(std::move(k));
        }
        if (p >= end) break;

        const char* tag = p;
        char kind = p[1];
        p += 2;
        if (p < end && (*p == '-' || *p == '+')) ++p;

        if (kind == '#') {
            const char* e = p;
            while (e + 1 < end && !(e[0] == '#' && e[1] == '}')) ++e;
            if (e + 1 >= end) fail("unterminated comment", (long)(tag - base));
            bool minus = e > p && e[-1] == '-';
            bool plus = e > p && e[-1] == '+';
            p = e + 2;
            strip_next_ws = minus;
            trim_next_nl = !minus && !plus;
            continue;
        }
        push(kind == '{' ? TK::ExprOpen : TK::StmtOpen, tag);
        char close = kind == '{' ? '}' : '%';
        int bal = 0;   /* brackets inside an expression: "}}" may close a dict */
        for (;;) {
            while (p < end && is_space_ch((unsigned char)*p)) ++p;
            if (p >= end) fail(kind == '{' ? "unterminated '{{'" : "unterminated '{%'", (long)(tag - base));
            /* closing delimiter, with optional '-' (or '+' for %}) */
            if (bal == 0) {
                const char* q = p;
                char c2 = 0;
                if (end - q >= 3 && (q[0] == '-' || (q[0] == '+' && close == '%')) && q[1] == close && q[2] == '}') c2 = *q++;
                if (end - q >= 2 && q[0] == close && q[1] == '}') {
                    push(kind == '{' ? TK::ExprClose : TK::StmtClose, p);
                    p = q + 2;
                    strip_next_ws = (c2 == '-');
                    trim_next_nl = (kind == '%' && c2 == 0);
                    break;
                }
            }
            const char* at = p;
            char c = *p;
            if (c == '\'' || c == '"') {
                ++p;
                std::string sv;
                while (p < end && *p != c) {
                    if (*p == '\\' && p + 1 < end) {
                        ++p;
                        switch (*p) {
                            case 'n': sv += '\n'; break;
                            case 't': sv += '\t'; break;
                            case 'r': sv += '\r'; break;
                            case '\\': sv += '\\'; break;
                            case '\'': sv += '\''; break;
                            case '"': sv += '"'; break;
                            case '\n': break;
                            case 'u': case 'x': {
                                int nd = *p == 'u' ? 4 : 2;
                                unsigned cp = 0; int k = 0;
                                for (; k < nd && p + 1 < end && std::isxdigit((unsigned char)p[1]); k++) {
                                    char h = *++p;
                                    cp = cp * 16 + (unsigned)(h <= '9' ? h - '0' : (h | 0x20) - 'a' + 10);
                                }
                                if (k != nd) fail("bad escape in string", (long)(at - base));
                                JsonParser::put_utf8(sv, cp);
                                break;
                            }
                            default: sv += '\\'; sv += *p; break;
                        }
                    } else sv += *p;
                    ++p;
                }
                if (p >= end) fail("unterminated string", (long)(at - base));
                ++p;
                Token k; k.type = TK::Str; k.s = std::move(sv); k.pos = (long)(at - base);
                toks.push_back(std::move(k));
                continue;
            }
            if (std::isdigit((unsigned char)c)) {
                const char* s0 = p;
                while (p < end && (std::isdigit((unsigned char)*p) || *p == '_')) ++p;
                bool isf = false;
                if (p + 1 < end && *p == '.' && std::isdigit((unsigned char)p[1])) {
                    isf = true; ++p;
                    while (p < end && std::isdigit((unsigned char)*p)) ++p;
                }
                if (p < end && (*p == 'e' || *p == 'E')) {
                    const char* q = p + 1;
                    if (q < end && (*q == '+' || *q == '-')) ++q;
                    if (q < end && std::isdigit((unsigned char)*q)) {
                        isf = true; p = q;
                        while (p < end && std::isdigit((unsigned char)*p)) ++p;
                    }
                }
                std::string num;
                for (const char* q = s0; q < p; q++) if (*q != '_') num += *q;
                Token k; k.pos = (long)(at - base);
                if (isf) {
                    k.type = TK::Float;
                    if (!tn_parse_double(num.data(), num.data() + num.size(), &k.fv))
                        fail("bad number", k.pos);
                } else {
                    k.type = TK::Int;
                    if (std::from_chars(num.data(), num.data() + num.size(), k.iv).ec != std::errc())
                        fail("chat template integer overflow", k.pos);
                }
                toks.push_back(std::move(k));
                continue;
            }
            if (std::isalpha((unsigned char)c) || c == '_') {
                const char* s0 = p;
                while (p < end && (std::isalnum((unsigned char)*p) || *p == '_')) ++p;
                Token k; k.type = TK::Name; k.s.assign(s0, (size_t)(p - s0)); k.pos = (long)(at - base);
                toks.push_back(std::move(k));
                continue;
            }
            TK t = TK::Eof;
            if (p + 1 < end) {
                char d = p[1];
                if (c == '=' && d == '=') t = TK::EqEq;
                else if (c == '!' && d == '=') t = TK::Neq;
                else if (c == '<' && d == '=') t = TK::Le;
                else if (c == '>' && d == '=') t = TK::Ge;
                else if (c == '/' && d == '/') t = TK::SlashSlash;
                else if (c == '*' && d == '*') t = TK::Pow;
                if (t != TK::Eof) { p += 2; push(t, at); continue; }
            }
            switch (c) {
                case '<': t = TK::Lt; break;      case '>': t = TK::Gt; break;
                case '=': t = TK::Eq; break;      case '+': t = TK::Plus; break;
                case '-': t = TK::Minus; break;   case '*': t = TK::Star; break;
                case '/': t = TK::Slash; break;   case '%': t = TK::Percent; break;
                case '~': t = TK::Tilde; break;   case '|': t = TK::Pipe; break;
                case ',': t = TK::Comma; break;   case '.': t = TK::Dot; break;
                case ':': t = TK::Colon; break;
                case '[': t = TK::Lbracket; bal++; break;
                case ']': t = TK::Rbracket; bal--; break;
                case '(': t = TK::Lparen; bal++; break;
                case ')': t = TK::Rparen; bal--; break;
                case '{': t = TK::Lbrace; bal++; break;
                case '}': t = TK::Rbrace; bal--; break;
                default: fail(std::string("unexpected character '") + c + "'", (long)(at - base));
            }
            if (bal < 0) bal = 0;
            ++p;
            push(t, at);
        }
    }
    { Token k; k.type = TK::Eof; k.pos = (long)src.size(); toks.push_back(std::move(k)); }
    return toks;
}

/* ======================================================================== *
 *  SECTION 3 — AST
 * ======================================================================== */

enum class NT {
    /* statements */
    Block, Text, Output, If, For, Set, SetBlock, Macro, FilterBlock, Break, Continue,
    /* expressions */
    Const, ListLit, TupleLit, DictLit, Name, Attr, Item, Slice, Call, Filter, Test,
    BinOp, Concat, Compare, And, Or, Not, Neg, Pos, CondExpr, Kwarg
};

struct Node {
    NT type;
    long pos = -1;
    std::string s;          /* name / op / attribute / filter / test */
    Value val;              /* Const */
    int height = 1;
    std::vector<std::unique_ptr<Node>> ch;
    std::vector<std::string> names;   /* For/Set targets, Macro params, Compare ops */
    explicit Node(NT t, long p = -1) : type(t), pos(p) {}
};
using NodePtr = std::unique_ptr<Node>;

/* Children are attached after they are complete (the parser builds
 * bottom-up), so `height` is exact and checked at each level. */
static void add_child(Node& par, NodePtr c) {
    if (c && c->height >= par.height) {
        par.height = c->height + 1;
        if (par.height > TN_JINJA_MAX_AST_HEIGHT) fail("chat template expression nested too deeply", par.pos);
    }
    par.ch.push_back(std::move(c));
}

/* ======================================================================== *
 *  SECTION 4 — PARSER (recursive descent, Jinja2 precedence)
 * ======================================================================== */

struct Parser {
    const std::vector<Token>& t;
    size_t pos = 0;
    int depth = 0;
    std::vector<std::string> blocks;   /* open block keywords, for error messages */

    const Token& peek(size_t off = 0) const { size_t k = pos + off; return k < t.size() ? t[k] : t.back(); }
    const Token& next() { const Token& k = peek(); if (pos < t.size() - 1) ++pos; return k; }
    bool is(TK k, size_t off = 0) const { return peek(off).type == k; }
    bool kw(const char* s, size_t off = 0) const { return is(TK::Name, off) && peek(off).s == s; }
    [[noreturn]] void err(const std::string& m) const { fail(m, peek().pos); }
    void expect(TK k, const char* what) { if (!is(k)) err(std::string("expected ") + what); next(); }
    std::string name(const char* what) { if (!is(TK::Name)) err(std::string("expected ") + what); return next().s; }
    void end_stmt() { expect(TK::StmtClose, "'%}'"); }
};

struct DepthGuard {
    int& d;
    DepthGuard(int& depth, long pos) : d(depth) {
        if (++d > TN_JINJA_MAX_DEPTH) { --d; fail("chat template nested too deeply", pos); }
    }
    ~DepthGuard() { --d; }
    DepthGuard(const DepthGuard&) = delete;
    DepthGuard& operator=(const DepthGuard&) = delete;
};

static NodePtr parse_expr(Parser& p);
static NodePtr parse_or(Parser& p);
static NodePtr parse_unary(Parser& p, bool with_filter);
static NodePtr parse_primary(Parser& p);
static NodePtr parse_postfix(Parser& p, NodePtr n);
static NodePtr parse_block(Parser& p, const std::vector<std::string>& enders);

static NodePtr mk(NT t, long pos) { return std::make_unique<Node>(t, pos); }

/* Call arguments: positional, then name=value (Kwarg nodes). */
static void parse_args(Parser& p, Node& call) {
    p.expect(TK::Lparen, "'('");
    while (!p.is(TK::Rparen)) {
        if (p.is(TK::Eof)) p.err("unterminated argument list");
        if (p.is(TK::Star) || p.is(TK::Pow)) p.err("*args/**kwargs are not supported");
        if (p.is(TK::Name) && p.is(TK::Eq, 1)) {
            auto kwn = mk(NT::Kwarg, p.peek().pos);
            kwn->s = p.next().s;
            p.next();
            add_child(*kwn, parse_expr(p));
            add_child(call, std::move(kwn));
        } else {
            add_child(call, parse_expr(p));
        }
        if (!p.is(TK::Comma)) break;
        p.next();
    }
    p.expect(TK::Rparen, "')'");
}

/* Comma list inside (...) / [...]; returns the items. */
static NodePtr parse_seq(Parser& p, NT kind, TK close, long pos, bool* had_comma) {
    auto n = mk(kind, pos);
    bool comma = false;
    while (!p.is(close)) {
        if (p.is(TK::Eof)) p.err("unterminated list");
        add_child(*n, parse_expr(p));
        if (!p.is(TK::Comma)) break;
        p.next();
        comma = true;
    }
    p.expect(close, close == TK::Rparen ? "')'" : "']'");
    if (had_comma) *had_comma = comma;
    return n;
}

/* Not depth-guarded itself: reached only through parse_unary or a test
 * argument, and recursion goes back through the guarded parse_expr. */
static NodePtr parse_primary(Parser& p) {
    const Token& k = p.peek();
    long pos = k.pos;
    switch (k.type) {
        case TK::Name: {
            std::string s = p.next().s;
            auto n = mk(NT::Const, pos);
            if (s == "true" || s == "True") n->val = Value(true);
            else if (s == "false" || s == "False") n->val = Value(false);
            else if (s == "none" || s == "None") n->val = Value(VType::None);
            else { n->type = NT::Name; n->s = s; }
            return n;
        }
        case TK::Str: {
            std::string s = p.next().s;
            while (p.is(TK::Str)) s += p.next().s;     /* 'a' 'b' concatenation */
            auto n = mk(NT::Const, pos);
            n->val = Value(std::move(s));
            return n;
        }
        case TK::Int: { auto n = mk(NT::Const, pos); n->val = Value(p.next().iv); return n; }
        case TK::Float: { auto n = mk(NT::Const, pos); n->val = Value(p.next().fv); return n; }
        case TK::Lparen: {
            p.next();
            if (p.is(TK::Rparen)) { p.next(); return mk(NT::TupleLit, pos); }
            NodePtr first = parse_expr(p);
            if (p.is(TK::Rparen)) { p.next(); return first; }
            auto tup = mk(NT::TupleLit, pos);
            add_child(*tup, std::move(first));
            while (p.is(TK::Comma)) {
                p.next();
                if (p.is(TK::Rparen)) break;
                add_child(*tup, parse_expr(p));
            }
            p.expect(TK::Rparen, "')'");
            return tup;
        }
        case TK::Lbracket: { p.next(); return parse_seq(p, NT::ListLit, TK::Rbracket, pos, nullptr); }
        case TK::Lbrace: {
            p.next();
            auto d = mk(NT::DictLit, pos);
            while (!p.is(TK::Rbrace)) {
                if (p.is(TK::Eof)) p.err("unterminated dict");
                add_child(*d, parse_expr(p));
                p.expect(TK::Colon, "':'");
                add_child(*d, parse_expr(p));
                if (!p.is(TK::Comma)) break;
                p.next();
            }
            p.expect(TK::Rbrace, "'}'");
            return d;
        }
        default: break;
    }
    p.err("unexpected token in expression");
}

static NodePtr parse_postfix(Parser& p, NodePtr n) {
    for (;;) {
        long pos = p.peek().pos;
        if (p.is(TK::Dot)) {
            p.next();
            auto a = mk(NT::Attr, pos);
            if (p.is(TK::Name)) a->s = p.next().s;
            else if (p.is(TK::Int)) a->s = std::to_string(p.next().iv);
            else p.err("expected attribute name");
            add_child(*a, std::move(n));
            n = std::move(a);
        } else if (p.is(TK::Lbracket)) {
            p.next();
            NodePtr a, b, c;
            bool slice = false;
            if (!p.is(TK::Colon)) a = parse_expr(p);
            if (p.is(TK::Colon)) {
                slice = true;
                p.next();
                if (!p.is(TK::Colon) && !p.is(TK::Rbracket)) b = parse_expr(p);
                if (p.is(TK::Colon)) { p.next(); if (!p.is(TK::Rbracket)) c = parse_expr(p); }
            }
            p.expect(TK::Rbracket, "']'");
            auto it = mk(slice ? NT::Slice : NT::Item, pos);
            add_child(*it, std::move(n));
            add_child(*it, std::move(a));
            if (slice) { add_child(*it, std::move(b)); add_child(*it, std::move(c)); }
            n = std::move(it);
        } else if (p.is(TK::Lparen)) {
            auto call = mk(NT::Call, pos);
            add_child(*call, std::move(n));
            parse_args(p, *call);
            n = std::move(call);
        } else break;
    }
    return n;
}

/* `x | f(args)` and `x is [not] test(args)` chains. */
static NodePtr parse_filters_tests(Parser& p, NodePtr n) {
    for (;;) {
        long pos = p.peek().pos;
        if (p.is(TK::Pipe)) {
            p.next();
            auto f = mk(NT::Filter, pos);
            f->s = p.name("filter name");
            add_child(*f, std::move(n));
            if (p.is(TK::Lparen)) parse_args(p, *f);
            n = std::move(f);
        } else if (p.kw("is")) {
            p.next();
            bool neg = false;
            if (p.kw("not")) { p.next(); neg = true; }
            auto t = mk(NT::Test, pos);
            t->s = p.name("test name");
            add_child(*t, std::move(n));
            if (p.is(TK::Lparen)) parse_args(p, *t);
            else if ((p.is(TK::Name) && !p.kw("and") && !p.kw("or") && !p.kw("else") && !p.kw("if") &&
                      !p.kw("in") && !p.kw("not") && !p.kw("is")) ||
                     p.is(TK::Str) || p.is(TK::Int) || p.is(TK::Float) || p.is(TK::Lbracket) || p.is(TK::Lbrace)) {
                add_child(*t, parse_postfix(p, parse_primary(p)));
            }
            n = std::move(t);
            if (neg) { auto nn = mk(NT::Not, pos); add_child(*nn, std::move(n)); n = std::move(nn); }
        } else if (p.is(TK::Lparen)) {
            auto call = mk(NT::Call, pos);
            add_child(*call, std::move(n));
            parse_args(p, *call);
            n = std::move(call);
        } else break;
    }
    return n;
}

static NodePtr parse_unary(Parser& p, bool with_filter) {
    DepthGuard g(p.depth, p.peek().pos);
    long pos = p.peek().pos;
    NodePtr n;
    if (p.is(TK::Minus) || p.is(TK::Plus)) {
        bool minus = p.is(TK::Minus);
        p.next();
        n = mk(minus ? NT::Neg : NT::Pos, pos);
        add_child(*n, parse_unary(p, false));
    } else {
        n = parse_postfix(p, parse_primary(p));
    }
    if (with_filter) n = parse_filters_tests(p, std::move(n));
    return n;
}

static NodePtr binop(const char* op, long pos, NodePtr l, NodePtr r) {
    auto b = mk(NT::BinOp, pos);
    b->s = op;
    add_child(*b, std::move(l));
    add_child(*b, std::move(r));
    return b;
}

static NodePtr parse_pow(Parser& p) {
    auto n = parse_unary(p, true);
    while (p.is(TK::Pow)) { long pos = p.next().pos; n = binop("**", pos, std::move(n), parse_unary(p, true)); }
    return n;
}
static NodePtr parse_mul(Parser& p) {
    auto n = parse_pow(p);
    for (;;) {
        const char* op = p.is(TK::Star) ? "*" : p.is(TK::Slash) ? "/" : p.is(TK::SlashSlash) ? "//" : p.is(TK::Percent) ? "%" : nullptr;
        if (!op) return n;
        long pos = p.next().pos;
        n = binop(op, pos, std::move(n), parse_pow(p));
    }
}
static NodePtr parse_concat(Parser& p) {
    auto n = parse_mul(p);
    if (!p.is(TK::Tilde)) return n;
    auto c = mk(NT::Concat, p.peek().pos);
    add_child(*c, std::move(n));
    while (p.is(TK::Tilde)) { p.next(); add_child(*c, parse_mul(p)); }
    return c;
}
static NodePtr parse_add(Parser& p) {
    auto n = parse_concat(p);
    while (p.is(TK::Plus) || p.is(TK::Minus)) {
        const char* op = p.is(TK::Plus) ? "+" : "-";
        long pos = p.next().pos;
        n = binop(op, pos, std::move(n), parse_concat(p));
    }
    return n;
}
static NodePtr parse_compare(Parser& p) {
    auto n = parse_add(p);
    NodePtr cmp;
    for (;;) {
        std::string op;
        if (p.is(TK::EqEq)) op = "==";
        else if (p.is(TK::Neq)) op = "!=";
        else if (p.is(TK::Lt)) op = "<";
        else if (p.is(TK::Le)) op = "<=";
        else if (p.is(TK::Gt)) op = ">";
        else if (p.is(TK::Ge)) op = ">=";
        else if (p.kw("in")) op = "in";
        else if (p.kw("not") && p.kw("in", 1)) { op = "not in"; p.next(); }
        else break;
        long pos = p.next().pos;
        if (!cmp) { cmp = mk(NT::Compare, pos); add_child(*cmp, std::move(n)); }
        cmp->names.push_back(op);
        add_child(*cmp, parse_add(p));
    }
    return cmp ? std::move(cmp) : std::move(n);
}
static NodePtr parse_not(Parser& p) {
    DepthGuard g(p.depth, p.peek().pos);
    if (p.kw("not")) {
        long pos = p.next().pos;
        auto n = mk(NT::Not, pos);
        add_child(*n, parse_not(p));
        return n;
    }
    return parse_compare(p);
}
static NodePtr parse_and(Parser& p) {
    auto n = parse_not(p);
    while (p.kw("and")) {
        auto b = mk(NT::And, p.next().pos);
        add_child(*b, std::move(n));
        add_child(*b, parse_not(p));
        n = std::move(b);
    }
    return n;
}
static NodePtr parse_or(Parser& p) {
    auto n = parse_and(p);
    while (p.kw("or")) {
        auto b = mk(NT::Or, p.next().pos);
        add_child(*b, std::move(n));
        add_child(*b, parse_and(p));
        n = std::move(b);
    }
    return n;
}
/* `a if cond else b`; a missing else yields undefined. */
static NodePtr parse_expr(Parser& p) {
    DepthGuard g(p.depth, p.peek().pos);
    auto n = parse_or(p);
    while (p.kw("if")) {
        auto c = mk(NT::CondExpr, p.next().pos);
        add_child(*c, std::move(n));
        add_child(*c, parse_or(p));
        if (p.kw("else")) { p.next(); add_child(*c, parse_expr(p)); }
        n = std::move(c);
    }
    return n;
}

/* `a, b = ...` / `for a, b in ...` targets. */
static std::vector<std::string> parse_targets(Parser& p) {
    std::vector<std::string> names;
    bool paren = p.is(TK::Lparen);
    if (paren) p.next();
    names.push_back(p.name("variable name"));
    while (p.is(TK::Comma)) { p.next(); if (!p.is(TK::Name)) break; names.push_back(p.next().s); }
    if (paren) p.expect(TK::Rparen, "')'");
    return names;
}

/* Expression that may be an unparenthesised tuple: `set x = 1, 2`. A for
 * loop's iterable is parsed without `a if b else c`, so that
 * `for x in xs if cond` keeps `if cond` as the loop filter (Jinja2). */
static NodePtr parse_tuple_expr(Parser& p, bool condexpr = true) {
    long pos = p.peek().pos;
    auto item = [&]() { return condexpr ? parse_expr(p) : parse_or(p); };
    auto first = item();
    if (!p.is(TK::Comma)) return first;
    auto tup = mk(NT::TupleLit, pos);
    add_child(*tup, std::move(first));
    while (p.is(TK::Comma)) { p.next(); if (p.is(TK::StmtClose) || p.kw("if")) break; add_child(*tup, item()); }
    return tup;
}

/* Consumes `{% kw` of the closing tag; the caller checks the keyword. */
static std::string open_tag_kw(Parser& p) {
    p.expect(TK::StmtOpen, "'{%'");
    return p.name("statement");
}

static NodePtr parse_stmt(Parser& p) {
    long pos = p.peek().pos;
    std::string kw = p.peek().s;
    if (kw == "if") {
        p.next();
        auto n = mk(NT::If, pos);
        add_child(*n, parse_expr(p));
        p.end_stmt();
        add_child(*n, parse_block(p, {"elif", "else", "endif"}));
        for (;;) {
            std::string k = open_tag_kw(p);
            if (k == "elif") {
                add_child(*n, parse_expr(p));
                p.end_stmt();
                add_child(*n, parse_block(p, {"elif", "else", "endif"}));
            } else if (k == "else") {
                p.end_stmt();
                add_child(*n, nullptr);
                add_child(*n, parse_block(p, {"endif"}));
            } else { p.end_stmt(); break; }   /* endif */
        }
        return n;
    }
    if (kw == "for") {
        p.next();
        auto n = mk(NT::For, pos);
        n->names = parse_targets(p);
        if (!p.kw("in")) p.err("expected 'in'");
        p.next();
        add_child(*n, parse_tuple_expr(p, false));
        NodePtr cond;
        if (p.kw("if")) { p.next(); cond = parse_expr(p); }
        if (p.kw("recursive")) p.err("recursive for loops are not supported");
        p.end_stmt();
        add_child(*n, std::move(cond));
        p.blocks.push_back("for");
        add_child(*n, parse_block(p, {"else", "endfor"}));
        std::string k = open_tag_kw(p);
        p.end_stmt();
        if (k == "else") {
            add_child(*n, parse_block(p, {"endfor"}));
            open_tag_kw(p);
            p.end_stmt();
        }
        p.blocks.pop_back();
        return n;
    }
    if (kw == "set") {
        p.next();
        std::vector<std::string> names;
        std::string attr;
        names = parse_targets(p);
        if (names.size() == 1 && p.is(TK::Dot)) { p.next(); attr = p.name("attribute"); }
        if (p.is(TK::StmtClose)) {
            if (!attr.empty() || names.size() != 1) p.err("block set needs a single name");
            p.next();
            auto n = mk(NT::SetBlock, pos);
            n->names = names;
            add_child(*n, parse_block(p, {"endset"}));
            open_tag_kw(p);
            p.end_stmt();
            return n;
        }
        p.expect(TK::Eq, "'='");
        auto n = mk(NT::Set, pos);
        n->names = names;
        n->s = attr;
        add_child(*n, parse_tuple_expr(p));
        p.end_stmt();
        return n;
    }
    if (kw == "macro") {
        p.next();
        auto n = mk(NT::Macro, pos);
        n->s = p.name("macro name");
        add_child(*n, nullptr);     /* body, below */
        p.expect(TK::Lparen, "'('");
        while (!p.is(TK::Rparen)) {
            n->names.push_back(p.name("parameter name"));
            NodePtr def;
            if (p.is(TK::Eq)) { p.next(); def = parse_expr(p); }
            add_child(*n, std::move(def));
            if (!p.is(TK::Comma)) break;
            p.next();
        }
        p.expect(TK::Rparen, "')'");
        p.end_stmt();
        auto body = parse_block(p, {"endmacro"});
        if (body->height >= n->height) {
            n->height = body->height + 1;
            if (n->height > TN_JINJA_MAX_AST_HEIGHT) fail("chat template nested too deeply", pos);
        }
        n->ch[0] = std::move(body);
        open_tag_kw(p);
        if (p.is(TK::Name)) p.next();
        p.end_stmt();
        return n;
    }
    if (kw == "filter") {
        p.next();
        auto n = mk(NT::FilterBlock, pos);
        auto f = mk(NT::Filter, p.peek().pos);
        f->s = p.name("filter name");
        add_child(*f, nullptr);
        if (p.is(TK::Lparen)) parse_args(p, *f);
        p.end_stmt();
        add_child(*n, std::move(f));
        add_child(*n, parse_block(p, {"endfilter"}));
        open_tag_kw(p);
        p.end_stmt();
        return n;
    }
    if (kw == "generation") {        /* HF assistant-mask marker: renders its body */
        p.next();
        p.end_stmt();
        auto n = mk(NT::FilterBlock, pos);
        add_child(*n, nullptr);
        add_child(*n, parse_block(p, {"endgeneration"}));
        open_tag_kw(p);
        p.end_stmt();
        return n;
    }
    if (kw == "break" || kw == "continue") {
        if (std::find(p.blocks.begin(), p.blocks.end(), "for") == p.blocks.end())
            p.err("'" + kw + "' outside a for loop");
        p.next();
        p.end_stmt();
        return mk(kw == "break" ? NT::Break : NT::Continue, pos);
    }
    p.err("unsupported statement '" + kw + "'");
}

/* Statements until one of `enders` ({% ender ...); stops before it. */
static NodePtr parse_block(Parser& p, const std::vector<std::string>& enders) {
    DepthGuard g(p.depth, p.peek().pos);
    auto blk = mk(NT::Block, p.peek().pos);
    for (;;) {
        const Token& k = p.peek();
        if (k.type == TK::Eof) {
            if (!enders.empty()) p.err("missing '{% " + enders.back() + " %}'");
            return blk;
        }
        if (k.type == TK::Text) {
            auto n = mk(NT::Text, k.pos);
            n->s = p.next().s;
            add_child(*blk, std::move(n));
            continue;
        }
        if (k.type == TK::ExprOpen) {
            long pos = p.next().pos;
            auto n = mk(NT::Output, pos);
            add_child(*n, parse_expr(p));
            p.expect(TK::ExprClose, "'}}'");
            add_child(*blk, std::move(n));
            continue;
        }
        if (k.type == TK::StmtOpen) {
            if (!p.is(TK::Name, 1)) { p.next(); p.err("expected statement name"); }
            const std::string& s = p.peek(1).s;
            if (std::find(enders.begin(), enders.end(), s) != enders.end()) return blk;
            if (s.compare(0, 3, "end") == 0 || s == "elif" || s == "else")
                fail("unexpected '{% " + s + " %}'", k.pos);
            p.next();
            add_child(*blk, parse_stmt(p));
            continue;
        }
        p.err("unexpected token");
    }
}

/* ======================================================================== *
 *  SECTION 5 — RUNTIME
 * ======================================================================== */

struct Scope {
    std::map<std::string, Value> vars;
    Scope* parent = nullptr;
    bool captured = false;     /* a macro defined here keeps a pointer to it */
    Value* find(const std::string& k) {
        for (Scope* s = this; s; s = s->parent) {
            auto it = s->vars.find(k);
            if (it != s->vars.end()) return &it->second;
        }
        return nullptr;
    }
    void set(const std::string& k, Value v) { tn_charge(sizeof(Value) + k.size()); vars[k] = std::move(v); }
};

/* State of one render. Scopes live in an arena until the render ends, so a
 * macro can keep a plain pointer to the scope it was defined in. */
struct Render {
    RenderBudget budget;
    std::vector<std::unique_ptr<Scope>> arena;
    int macro_depth = 0;
    long long now = 0;
    Scope* new_scope(Scope* parent) {
        tn_charge(sizeof(Scope) + 64);
        arena.push_back(std::make_unique<Scope>());
        arena.back()->parent = parent;
        return arena.back().get();
    }
    /* Frees scopes created after `mark` unless a macro captured one (its
     * parents then stay too, as they come earlier in the arena). */
    void release(size_t mark) {
        bool keep = false;
        for (size_t k = mark; k < arena.size(); k++) keep = keep || arena[k]->captured;
        if (!keep) arena.resize(mark);
    }
};
static thread_local Render* g_r = nullptr;

/* One eval/exec call: counts a step and a nesting frame. */
struct FrameGuard {
    RenderBudget* b;
    long pos;
    explicit FrameGuard(long p) : b(g_rb), pos(p) {
        if (p >= 0) g_pos = p;
        if (!b) return;
        if (++b->steps > TN_JINJA_MAX_STEPS) fail("chat template took too many steps", p);
        if (++b->frames > TN_JINJA_MAX_FRAMES) { --b->frames; fail("chat template nested too deeply", p); }
    }
    ~FrameGuard() { if (b) --b->frames; }
    FrameGuard(const FrameGuard&) = delete;
    FrameGuard& operator=(const FrameGuard&) = delete;
};

enum Flow { FLOW_NORMAL, FLOW_BREAK, FLOW_CONTINUE };

static Value eval(const Node* n, Scope& sc);
static const Value& eval_cref(const Node* n, Scope& sc, Value& tmp);
static Flow exec(const Node* n, Scope& sc, std::string& out);

/* Call arguments, evaluated. */
struct Args {
    std::vector<Value> pos;
    std::vector<std::pair<std::string, Value>> kw;
    long at = -1;
    /* Binds to `names` (positional first, then by keyword). */
    std::vector<const Value*> bind(const char* what, std::initializer_list<const char*> names) const {
        std::vector<const char*> nm(names);
        std::vector<const Value*> out(nm.size(), nullptr);
        if (pos.size() > nm.size()) fail(std::string(what) + ": too many arguments", at);
        for (size_t k = 0; k < pos.size(); k++) out[k] = &pos[k];
        for (auto& kv : kw) {
            size_t k = 0;
            while (k < nm.size() && kv.first != nm[k]) k++;
            if (k == nm.size()) fail(std::string(what) + ": unexpected argument '" + kv.first + "'", at);
            out[k] = &kv.second;
        }
        return out;
    }
};

static Args eval_args(const Node* n, size_t first, Scope& sc) {
    Args a;
    a.at = n->pos;
    for (size_t k = first; k < n->ch.size(); k++) {
        const Node* c = n->ch[k].get();
        if (c->type == NT::Kwarg) a.kw.emplace_back(c->s, eval(c->ch[0].get(), sc));
        else {
            if (!a.kw.empty()) fail("positional argument after keyword argument", c->pos);
            a.pos.push_back(eval(c, sc));
        }
    }
    return a;
}

static const char* type_name(const Value& v) {
    switch (v.type) {
        case VType::Undef: return "undefined"; case VType::None: return "none";
        case VType::Bool: return "bool";       case VType::Int: return "int";
        case VType::Float: return "float";     case VType::Str: return "str";
        case VType::Array: return "list";      case VType::Object: return "dict";
        case VType::Func: return "function";
    }
    return "?";
}
[[noreturn]] static void type_error(const std::string& op, const Value& a, const Value& b, long pos) {
    fail(std::string("unsupported operand types for ") + op + ": " + type_name(a) + " and " + type_name(b), pos);
}

static long long need_int(const Value* v, const char* what, long pos) {
    if (!v) fail(std::string(what) + ": missing argument", pos);
    if (v->type == VType::Int) return v->i;
    if (v->type == VType::Bool) return v->b;
    fail(std::string(what) + ": expected an integer", pos);
}

/* ---- arithmetic ---- */

static Value repeat(const Value& seq, long long n, long pos) {
    if (n < 0) n = 0;
    if ((seq.is_str() && seq.s.empty()) || (seq.is_list() && seq.L().empty())) n = 0;
    if (seq.is_str()) {
        if (!seq.s.empty() && (unsigned long long)n > TN_JINJA_MAX_STRING_BYTES / seq.s.size())
            fail("chat template built an oversized value", pos);
        tn_charge(seq.s.size() * (size_t)n);           /* before allocating */
        std::string r;
        r.reserve(seq.s.size() * (size_t)n);
        for (long long k = 0; k < n; k++) r += seq.s;
        Value v; v.type = VType::Str; v.s = std::move(r);
        return v;
    }
    size_t m = seq.L().size();
    if (m && (unsigned long long)n > (TN_JINJA_MAX_WORK_BYTES / sizeof(Value)) / m)
        fail("chat template built an oversized value", pos);
    tn_charge(sizeof(Value) * m * (size_t)n);
    Value out = Value::list();
    for (long long k = 0; k < n; k++)
        for (size_t j = 0; j < m; j++) out.push(seq.L()[j]);
    return out;
}

static long long ipow(long long b, long long e) {
    long long r = 1;
    while (e > 0) {
        if (e & 1) r = tn_mul(r, b);
        e >>= 1;
        if (e) b = tn_mul(b, b);
    }
    return r;
}

static bool is_intlike(const Value& v) { return v.type == VType::Int || v.type == VType::Bool; }
static long long as_i(const Value& v) { return v.type == VType::Bool ? v.b : v.i; }

static Value apply_filter(const std::string& f, const Value& v, const Args& a, long pos);

static Value arith(const std::string& op, const Value& a, const Value& b, long pos) {
    if (a.is_num() && b.is_num()) {
        bool ints = is_intlike(a) && is_intlike(b);
        if (ints) {
            long long x = as_i(a), y = as_i(b);
            if (op == "+") return Value(tn_add(x, y));
            if (op == "-") return Value(tn_sub(x, y));
            if (op == "*") return Value(tn_mul(x, y));
            if (op == "//") return Value(tn_floordiv(x, y));
            if (op == "%") return Value(tn_mod(x, y));
            if (op == "**") {
                if (y >= 0) return Value(ipow(x, y));
                if (x == 0) fail("0 cannot be raised to a negative power", pos);
                return Value(std::pow((double)x, (double)y));
            }
            if (op == "/") { if (y == 0) fail("division by zero", pos); return Value((double)x / (double)y); }
        }
        double x = a.num(), y = b.num();
        if (op == "+") return Value(x + y);
        if (op == "-") return Value(x - y);
        if (op == "*") return Value(x * y);
        if (op == "/") { if (y == 0) fail("division by zero", pos); return Value(x / y); }
        if (op == "//") { if (y == 0) fail("division by zero", pos); return Value(std::floor(x / y)); }
        if (op == "%") {
            if (y == 0) fail("modulo by zero", pos);
            double r = std::fmod(x, y);
            if (r != 0 && ((r < 0) != (y < 0))) r += y;
            return Value(r);
        }
        if (op == "**") {
            if (x == 0 && y < 0) fail("0 cannot be raised to a negative power", pos);
            return Value(std::pow(x, y));
        }
    }
    if (op == "+") {
        if (a.is_str() && b.is_str()) {
            /* Jinja2 Markup: `x|safe + s` HTML-escapes s (Markup.__add__);
             * functionary-v3.1's tool list depends on it. */
            if (a.markup != b.markup) {
                Value esc = apply_filter("escape", a.markup ? b : a, Args(), pos);
                return a.markup ? arith(op, a, esc, pos) : arith(op, esc, b, pos);
            }
            tn_charge(a.s.size() + b.s.size());
            Value v; v.type = VType::Str; v.s = a.s + b.s;
            v.markup = a.markup;
            if (v.s.size() > TN_JINJA_MAX_STRING_BYTES) fail("chat template built an oversized value", pos);
            return v;
        }
        /* llama.cpp's leniency: a missing value next to a string counts as "". */
        if (a.is_str() && (b.is_undef() || b.is_none())) return a;
        if (b.is_str() && (a.is_undef() || a.is_none())) return b;
        if (a.is_list() && b.is_list()) {
            Value out = Value::list();
            tn_charge(sizeof(Value) * (a.L().size() + b.L().size()));
            for (auto& x : a.L()) out.push(x);
            for (auto& x : b.L()) out.push(x);
            out.tuple = a.tuple && b.tuple;
            return out;
        }
    }
    if (op == "*") {
        if ((a.is_str() || a.is_list()) && is_intlike(b)) return repeat(a, as_i(b), pos);
        if ((b.is_str() || b.is_list()) && is_intlike(a)) return repeat(b, as_i(a), pos);
    }
    if (op == "%" && a.is_str()) fail("string % formatting is not supported", pos);
    type_error(op, a, b, pos);
}

/* `x in y` */
static bool contains(const Value& hay, const Value& x, long pos) {
    switch (hay.type) {
        case VType::Undef: case VType::None: return false;
        case VType::Str:
            if (!x.is_str()) fail("'in <string>' requires a string", pos);
            return tn_find(hay.s, x.s) != std::string::npos;
        case VType::Array:
            tn_charge(hay.L().size() * 8);
            for (auto& e : hay.L()) if (val_eq(e, x)) return true;
            return false;
        case VType::Object:
            return (x.is_str() || is_intlike(x) || x.is_none()) && hay.get(key_of(x)) != nullptr;
        default: fail(std::string("argument of type ") + type_name(hay) + " is not iterable", pos);
    }
}

/* ---- attribute / item access ---- */

static const char* const k_str_methods[] = {"split", "rsplit", "strip", "lstrip", "rstrip", "startswith",
    "endswith", "replace", "lower", "upper", "title", "capitalize", "find", "rfind", "index", "count",
    "format", "join", "splitlines", "isdigit", "isalpha", "isalnum", "isspace", "islower", "isupper", nullptr};
static const char* const k_list_methods[] = {"append", "pop", "extend", "index", "count", nullptr};
static const char* const k_dict_methods[] = {"get", "items", "keys", "values", nullptr};

static bool in_list(const char* const* l, const std::string& s) {
    for (; *l; l++) if (s == *l) return true;
    return false;
}
static bool has_method(const Value& v, const std::string& name) {
    if (v.is_str()) return in_list(k_str_methods, name);
    if (v.is_list()) return in_list(k_list_methods, name);
    if (v.is_dict() && !v.ns) return in_list(k_dict_methods, name);
    return false;
}

static Value func_value(const char* name) { Value v; v.type = VType::Func; v.s = name; return v; }

/* obj[key] (Jinja: item first, then attribute). */
static Value get_item(const Value& obj, const Value& key) {
    if (obj.is_dict()) {
        if (key.is_str() || is_intlike(key) || key.is_none()) { if (const Value* v = obj.get(key_of(key))) return *v; }
        if (key.is_str() && has_method(obj, key.s)) return func_value("method");
        return Value();
    }
    if ((obj.is_list() || obj.is_str()) && is_intlike(key)) {
        long long idx = as_i(key);
        if (obj.is_list()) {
            long long n = (long long)obj.L().size();
            if (idx < 0) idx += n;
            if (idx >= 0 && idx < n) return obj.L()[(size_t)idx];
            return Value();
        }
        std::vector<std::string> cs = u8_chars(obj.s);
        long long n = (long long)cs.size();
        if (idx < 0) idx += n;
        if (idx >= 0 && idx < n) return Value(cs[(size_t)idx]);
        return Value();
    }
    if (key.is_str() && has_method(obj, key.s)) return func_value("method");
    return Value();
}

/* obj.name (Jinja: attribute first — dict methods win over keys, except on
 * namespace objects — then item). */
static Value get_attr(const Value& obj, const std::string& name) {
    if (has_method(obj, name)) return func_value("method");
    if (obj.is_dict()) { if (const Value* v = obj.get(name)) return *v; return Value(); }
    if (!name.empty() && std::isdigit((unsigned char)name[0])) {
        long long idx = 0;
        if (std::from_chars(name.data(), name.data() + name.size(), idx).ec == std::errc())
            return get_item(obj, Value(idx));
    }
    return Value();
}

/* Python slice bounds (PySlice_AdjustIndices). */
static std::vector<size_t> slice_indices(long long len, const Value* a, const Value* b, const Value* c, long pos) {
    long long step = (c && !c->is_none() && !c->is_undef()) ? need_int(c, "slice", pos) : 1;
    if (step == 0) fail("slice step cannot be zero", pos);
    auto bound = [&](const Value* v, long long def, bool is_start) -> long long {
        if (!v || v->is_none() || v->is_undef()) return def;
        long long x = need_int(v, "slice", pos);
        if (x < 0) { x += len; if (x < 0) x = (step < 0) ? -1 : 0; }
        else if (x >= len) x = (step < 0) ? len - 1 : len;
        (void)is_start;
        return x;
    };
    long long start = bound(a, step < 0 ? len - 1 : 0, true);
    long long stop = bound(b, step < 0 ? -1 : len, false);
    std::vector<size_t> idx;
    for (long long k = start; step > 0 ? k < stop : k > stop; ) {
        idx.push_back((size_t)k);
        if (step > 0 ? (step >= stop - k) : (step <= stop - k)) break;
        k += step;
    }
    tn_charge(idx.size() * sizeof(size_t));
    return idx;
}

static Value do_slice(const Value& obj, const Value* a, const Value* b, const Value* c, long pos) {
    if (obj.is_list()) {
        auto idx = slice_indices((long long)obj.L().size(), a, b, c, pos);
        Value out = Value::list();
        for (size_t k : idx) out.push(obj.L()[k]);
        out.tuple = obj.tuple;
        return out;
    }
    if (obj.is_str()) {
        std::vector<std::string> cs = u8_chars(obj.s);
        auto idx = slice_indices((long long)cs.size(), a, b, c, pos);
        std::string r;
        for (size_t k : idx) r += cs[k];
        return Value(std::move(r));
    }
    if (obj.is_undef()) return Value();
    fail(std::string("cannot slice a ") + type_name(obj), pos);
}

/* Items of an iterable, for `for`, filters and list(). */
static std::vector<Value> iterate(const Value& v, long pos) {
    std::vector<Value> out;
    if (v.is_list()) { tn_charge(v.L().size() * sizeof(Value)); out = v.L(); }
    else if (v.is_dict()) { for (auto& kv : v.obj->kv) out.push_back(key_value(kv.first)); }
    else if (v.is_str()) { for (auto& c : u8_chars(v.s)) out.emplace_back(std::move(c)); }
    else if (v.is_undef() || v.is_none()) {}
    else fail(std::string("'") + type_name(v) + "' object is not iterable", pos);
    return out;
}

static Value make_list(std::vector<Value> items) {
    Value out = Value::list();
    for (auto& x : items) out.push(std::move(x));
    return out;
}
static Value make_tuple(Value a, Value b) {
    Value t = Value::list();
    t.push(std::move(a));
    t.push(std::move(b));
    t.tuple = true;
    return t;
}

/* ---- tests ---- */

static bool is_lower_str(const std::string& s) {
    bool cased = false;
    for (unsigned char c : s) { if (c >= 'A' && c <= 'Z') return false; if (c >= 'a' && c <= 'z') cased = true; }
    return cased;
}
static bool is_upper_str(const std::string& s) {
    bool cased = false;
    for (unsigned char c : s) { if (c >= 'a' && c <= 'z') return false; if (c >= 'A' && c <= 'Z') cased = true; }
    return cased;
}

static bool run_test(const std::string& t, const Value& v, const std::vector<Value>& a, long pos) {
    auto arg = [&](size_t k) -> const Value& {
        if (k >= a.size()) fail("test '" + t + "' needs an argument", pos);
        return a[k];
    };
    if (t == "defined") return !v.is_undef();
    if (t == "undefined") return v.is_undef();
    if (t == "none") return v.is_none();
    if (t == "string") return v.is_str();
    if (t == "number") return v.is_num();
    if (t == "integer") return v.type == VType::Int;
    if (t == "float") return v.type == VType::Float;
    if (t == "boolean") return v.type == VType::Bool;
    if (t == "true") return v.type == VType::Bool && v.b;
    if (t == "false") return v.type == VType::Bool && !v.b;
    if (t == "mapping") return v.is_dict() && !v.ns;
    if (t == "iterable") return v.is_list() || v.is_dict() || v.is_str() || v.is_undef();
    if (t == "sequence") return v.is_list() || (v.is_dict() && !v.ns) || v.is_str() || v.is_undef();
    if (t == "callable") return v.type == VType::Func;
    if (t == "lower") return v.is_str() && is_lower_str(v.s);
    if (t == "upper") return v.is_str() && is_upper_str(v.s);
    if (t == "odd" || t == "even") {
        if (!is_intlike(v)) fail("test '" + t + "' needs an integer", pos);
        return (tn_mod(as_i(v), 2) != 0) == (t == "odd");
    }
    if (t == "divisibleby") {
        const Value& d = arg(0);
        if (!is_intlike(v) || !is_intlike(d)) fail("divisibleby needs integers", pos);
        return tn_mod(as_i(v), as_i(d)) == 0;
    }
    if (t == "eq" || t == "equalto" || t == "==") return val_eq(v, arg(0));
    if (t == "ne" || t == "!=") return !val_eq(v, arg(0));
    if (t == "lt" || t == "lessthan" || t == "<") return val_cmp(v, arg(0)) < 0;
    if (t == "le" || t == "<=") return val_cmp(v, arg(0)) <= 0;
    if (t == "gt" || t == "greaterthan" || t == ">") return val_cmp(v, arg(0)) > 0;
    if (t == "ge" || t == ">=") return val_cmp(v, arg(0)) >= 0;
    if (t == "in") return contains(arg(0), v, pos);
    if (t == "sameas") {
        const Value& o = arg(0);
        if (v.type != o.type) return false;
        switch (v.type) {
            case VType::None: case VType::Undef: return true;
            case VType::Bool: return v.b == o.b;
            case VType::Int: return v.i == o.i;
            case VType::Array: return v.arr == o.arr;
            case VType::Object: return v.obj == o.obj;
            default: return false;
        }
    }
    fail("unknown test '" + t + "'", pos);
}

/* ---- filters ---- */

static std::string lower_ascii(std::string s) { for (char& c : s) c = (char)std::tolower((unsigned char)c); return s; }
static std::string upper_ascii(std::string s) { for (char& c : s) c = (char)std::toupper((unsigned char)c); return s; }

/* attribute path "a.b.0" (Jinja make_attrgetter). */
static Value attr_path(const Value& v, const std::string& path) {
    Value cur = v;
    size_t st = 0;
    for (;;) {
        size_t dot = path.find('.', st);
        std::string part = path.substr(st, dot == std::string::npos ? std::string::npos : dot - st);
        long long idx;
        if (!part.empty() && std::from_chars(part.data(), part.data() + part.size(), idx).ec == std::errc() &&
            std::to_string(idx) == part)
            cur = get_item(cur, Value(idx));
        else
            cur = get_item(cur, Value(part));
        if (dot == std::string::npos) return cur;
        st = dot + 1;
    }
}

static std::string title_jinja(const std::string& s) {
    /* Jinja do_title: words split at runs of [-\s({\[<]; first char upper,
     * rest lower (ASCII). */
    std::string r;
    tn_charge(s.size());
    bool start = true;
    for (unsigned char c : s) {
        bool sep = c == '-' || is_space_ch(c) || c == '(' || c == '{' || c == '[' || c == '<';
        if (sep) { r += (char)c; start = true; continue; }
        r += (char)(start ? std::toupper(c) : std::tolower(c));
        start = false;
    }
    return r;
}
static std::string title_py(const std::string& s) {
    std::string r;
    tn_charge(s.size());
    bool prev_cased = false;
    for (unsigned char c : s) {
        bool alpha = std::isalpha(c);
        r += (char)(alpha ? (prev_cased ? std::tolower(c) : std::toupper(c)) : c);
        prev_cased = alpha || c >= 0x80;
    }
    return r;
}
static std::string capitalize(const std::string& s) {
    std::string r = lower_ascii(s);
    if (!r.empty()) r[0] = (char)std::toupper((unsigned char)r[0]);
    return r;
}

static Value apply_filter(const std::string& f, const Value& v, const Args& a, long pos);

/* Python json.dumps options from tojson's arguments. */
static Value do_tojson(const Value& v, const Args& a, long pos) {
    /* Hugging Face's tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False) */
    auto b = a.bind("tojson", {"ensure_ascii", "indent", "separators", "sort_keys"});
    JsonOpts o;
    if (b[1] && !b[1]->is_none()) {
        if (b[1]->is_str()) { o.indent = 1; o.indent_str = b[1]->s.substr(0, 64); }
        else { long long w = need_int(b[1], "tojson indent", pos); if (w < 0) w = 0; if (w > 64) w = 64; o.indent = (int)w; o.indent_str.assign((size_t)w, ' '); }
        o.item_sep = ",";
    }
    if (b[0]) o.ensure_ascii = b[0]->truthy();
    if (b[2] && b[2]->is_list() && b[2]->L().size() == 2 && b[2]->L()[0].is_str() && b[2]->L()[1].is_str()) {
        o.item_sep = b[2]->L()[0].s;
        o.key_sep = b[2]->L()[1].s;
    }
    if (b[3]) o.sort_keys = b[3]->truthy();
    std::string out;
    json_into(out, v, o, 0);
    return Value(std::move(out));
}

static Value do_indent(const Value& v, const Args& a, long pos) {
    auto b = a.bind("indent", {"width", "first", "blank"});
    std::string ind;
    if (b[0] && b[0]->is_str()) ind = b[0]->s;
    else {
        long long w = b[0] ? need_int(b[0], "indent", pos) : 4;
        if (w < 0) w = 0;
        if (w > 1024) fail("indent width too large", pos);
        ind.assign((size_t)w, ' ');
    }
    bool first = b[1] && b[1]->truthy(), blank = b[2] && b[2]->truthy();
    std::string s = to_str(v) + "\n";
    std::vector<std::string> lines;
    for (size_t st = 0;;) {
        size_t nl = s.find('\n', st);
        if (nl == std::string::npos) { if (st < s.size()) lines.push_back(s.substr(st)); break; }
        lines.push_back(s.substr(st, nl - st));
        st = nl + 1;
    }
    tn_charge(s.size() + lines.size() * (ind.size() + 1));
    std::string r;
    for (size_t k = 0; k < lines.size(); k++) {
        if (k) { r += '\n'; if (blank || !lines[k].empty()) r += ind; }
        r += lines[k];
    }
    if (first) r = ind + r;
    return Value(std::move(r));
}

static Value do_sort(std::vector<Value> items, bool reverse, bool case_sensitive, const Value* attribute) {
    tn_charge(items.size() * sizeof(Value) * 2);
    auto key = [&](const Value& x) -> Value {
        Value k = attribute ? attr_path(x, to_str(*attribute)) : x;
        if (!case_sensitive && k.is_str()) return Value(lower_ascii(k.s));
        return k;
    };
    std::vector<std::pair<Value, Value>> kv;
    for (auto& x : items) kv.emplace_back(key(x), x);
    std::stable_sort(kv.begin(), kv.end(), [&](const auto& l, const auto& r) {
        int c = val_cmp(l.first, r.first);
        return reverse ? c > 0 : c < 0;
    });
    Value out = Value::list();
    for (auto& p : kv) out.push(std::move(p.second));
    return out;
}

static Value apply_filter(const std::string& f, const Value& v, const Args& a, long pos) {
    if (f == "safe" || f == "string") {
        if (f == "safe") { a.bind("safe", {}); Value r = v.is_str() ? v : Value(to_str(v)); r.markup = true; return r; }
        a.bind("string", {});
        return Value(to_str(v));
    }
    if (f == "tojson") return do_tojson(v, a, pos);
    if (f == "trim") {
        auto b = a.bind("trim", {"chars"});
        std::string chars;
        if (b[0] && !b[0]->is_none()) chars = to_str(*b[0]);
        return Value(tn_strip(to_str(v), (b[0] && !b[0]->is_none()) ? &chars : nullptr, true, true));
    }
    if (f == "length" || f == "count") {
        a.bind(f.c_str(), {});
        if (v.is_str()) return Value((long long)u8_len(v.s));
        if (v.is_list()) return Value((long long)v.L().size());
        if (v.is_dict()) return Value((long long)v.obj->kv.size());
        if (v.is_undef()) return Value(0LL);
        fail("object of type " + std::string(type_name(v)) + " has no len()", pos);
    }
    if (f == "default" || f == "d") {
        auto b = a.bind("default", {"default_value", "boolean"});
        bool use = v.is_undef() || (b[1] && b[1]->truthy() && !v.truthy());
        return use ? (b[0] ? *b[0] : Value(std::string())) : v;
    }
    if (f == "upper") { a.bind("upper", {}); return Value(upper_ascii(to_str(v))); }
    if (f == "lower") { a.bind("lower", {}); return Value(lower_ascii(to_str(v))); }
    if (f == "title") { a.bind("title", {}); return Value(title_jinja(to_str(v))); }
    if (f == "capitalize") { a.bind("capitalize", {}); return Value(capitalize(to_str(v))); }
    if (f == "replace") {
        auto b = a.bind("replace", {"old", "new", "count"});
        if (!b[0] || !b[1]) fail("replace needs two arguments", pos);
        std::string s = to_str(v), from = to_str(*b[0]), to = to_str(*b[1]);
        long long cnt = (b[2] && !b[2]->is_none()) ? need_int(b[2], "replace", pos) : -1;
        std::string r;
        if (from.empty()) {
            /* Python inserts `to` between characters and at both ends. */
            std::vector<std::string> cs = u8_chars(s);
            long long done = 0;
            for (size_t k = 0; k <= cs.size(); k++) {
                if (cnt < 0 || done < cnt) { tn_charge(to.size()); r += to; done++; }
                if (k < cs.size()) r += cs[k];
            }
            return Value(std::move(r));
        }
        size_t at = 0;
        long long done = 0;
        for (size_t hit; (cnt < 0 || done < cnt) && (hit = tn_find(s, from, at)) != std::string::npos; at = hit + from.size(), done++) {
            tn_charge(hit - at + to.size());
            r.append(s, at, hit - at);
            r += to;
            if (r.size() > TN_JINJA_MAX_STRING_BYTES) fail("chat template built an oversized value", pos);
        }
        r.append(s, at, std::string::npos);
        return Value(std::move(r));
    }
    if (f == "format") {
        /* Jinja2's format filter: Python's printf-style `s % args`. Only %s,
         * %d, %i and %% (Llama 4's template writes `"%s" | format(v)`).
         * shortcut: no width, precision or other conversions; add them when a
         * template needs one. */
        std::string fmt = to_str(v), r;
        size_t next = 0;
        for (size_t k = 0; k < fmt.size(); k++) {
            if (fmt[k] != '%') { r += fmt[k]; continue; }
            char c = k + 1 < fmt.size() ? fmt[++k] : '\0';
            if (c == '%') { r += '%'; continue; }
            if (c != 's' && c != 'd' && c != 'i') fail("format: unsupported conversion", pos);
            if (next >= a.pos.size()) fail("format: not enough arguments", pos);
            const Value& x = a.pos[next++];
            if (c != 's' && x.type != VType::Int) fail("format: %d needs an integer", pos);
            std::string piece = to_str(x);
            tn_charge(piece.size());
            r += piece;
            if (r.size() > TN_JINJA_MAX_STRING_BYTES)
                fail("chat template built an oversized value", pos);
        }
        if (next != a.pos.size() || !a.kw.empty()) fail("format: not all arguments converted", pos);
        return Value(std::move(r));
    }
    if (f == "join") {
        auto b = a.bind("join", {"d", "attribute"});
        std::string sep = b[0] ? to_str(*b[0]) : "";
        std::string r;
        bool first = true;
        for (auto& x : iterate(v, pos)) {
            if (!first) append_str(r, sep);
            first = false;
            append_str(r, to_str(b[1] ? attr_path(x, to_str(*b[1])) : x));
            if (r.size() > TN_JINJA_MAX_STRING_BYTES) fail("chat template built an oversized value", pos);
        }
        return Value(std::move(r));
    }
    if (f == "int") {
        auto b = a.bind("int", {"default", "base"});
        long long def = b[0] ? need_int(b[0], "int", pos) : 0;
        if (is_intlike(v)) return Value(as_i(v));
        if (v.type == VType::Float) {
            if (!std::isfinite(v.f) || std::fabs(v.f) >= 9.2e18) return Value(def);
            return Value((long long)v.f);
        }
        if (v.is_str()) {
            std::string s = tn_strip(v.s, nullptr, true, true);
            long long x;
            const char* b0 = s.data();
            if (!s.empty() && s[0] == '+') b0++;
            auto r = std::from_chars(b0, s.data() + s.size(), x);
            if (r.ec == std::errc() && r.ptr == s.data() + s.size()) return Value(x);
            double d;
            if (tn_parse_double(b0, s.data() + s.size(), &d) == s.data() + s.size() && std::isfinite(d) && std::fabs(d) < 9.2e18)
                return Value((long long)d);
        }
        return Value(def);
    }
    if (f == "float") {
        auto b = a.bind("float", {"default"});
        if (v.is_num()) return Value(v.num());
        if (v.is_str()) {
            std::string s = tn_strip(v.s, nullptr, true, true);
            double d;
            if (tn_parse_double(s.data(), s.data() + s.size(), &d) == s.data() + s.size()) return Value(d);
        }
        return b[0] ? *b[0] : Value(0.0);
    }
    if (f == "abs") {
        a.bind("abs", {});
        if (is_intlike(v)) { long long x = as_i(v); return Value(x < 0 ? tn_sub(0, x) : x); }
        if (v.type == VType::Float) return Value(std::fabs(v.f));
        fail("bad operand type for abs()", pos);
    }
    if (f == "round") {
        auto b = a.bind("round", {"precision", "method"});
        long long prec = b[0] ? need_int(b[0], "round", pos) : 0;
        std::string m = b[1] ? to_str(*b[1]) : "common";
        if (!v.is_num()) fail("round needs a number", pos);
        if (prec < 0 || prec > 15) fail("round precision out of range", pos);
        double x = v.num(), sc10 = std::pow(10.0, (double)prec), y = x * sc10;
        if (m == "common") y = std::nearbyint(y);
        else if (m == "floor") y = std::floor(y);
        else if (m == "ceil") y = std::ceil(y);
        else fail("round method must be common, ceil or floor", pos);
        return Value(y / sc10);
    }
    if (f == "first" || f == "last") {
        a.bind(f.c_str(), {});
        std::vector<Value> it = iterate(v, pos);
        if (it.empty()) return Value();
        return f == "first" ? it.front() : it.back();
    }
    if (f == "list") { a.bind("list", {}); return make_list(iterate(v, pos)); }
    if (f == "reverse") {
        a.bind("reverse", {});
        if (v.is_str()) { auto cs = u8_chars(v.s); std::string r; for (size_t k = cs.size(); k-- > 0;) r += cs[k]; return Value(std::move(r)); }
        auto it = iterate(v, pos);
        std::reverse(it.begin(), it.end());
        return make_list(std::move(it));
    }
    if (f == "items") {
        a.bind("items", {});
        Value out = Value::list();
        if (v.is_dict()) for (auto& kv : v.obj->kv) out.push(make_tuple(key_value(kv.first), kv.second));
        else if (!v.is_undef()) fail("items needs a mapping", pos);
        return out;
    }
    if (f == "dictsort") {
        auto b = a.bind("dictsort", {"case_sensitive", "by", "reverse"});
        if (!v.is_dict()) fail("dictsort needs a mapping", pos);
        bool cs = b[0] && b[0]->truthy(), rev = b[2] && b[2]->truthy();
        bool by_value = b[1] && to_str(*b[1]) == "value";
        std::vector<Value> items;
        for (auto& kv : v.obj->kv) items.push_back(make_tuple(key_value(kv.first), kv.second));
        Value attr(by_value ? "1" : "0");
        return do_sort(std::move(items), rev, cs, &attr);
    }
    if (f == "sort") {
        auto b = a.bind("sort", {"reverse", "case_sensitive", "attribute"});
        return do_sort(iterate(v, pos), b[0] && b[0]->truthy(), b[1] && b[1]->truthy(), b[2]);
    }
    if (f == "unique") {
        auto b = a.bind("unique", {"case_sensitive", "attribute"});
        bool cs = b[0] && b[0]->truthy();
        std::vector<Value> seen;
        Value out = Value::list();
        for (auto& x : iterate(v, pos)) {
            Value k = b[1] ? attr_path(x, to_str(*b[1])) : x;
            if (!cs && k.is_str()) k = Value(lower_ascii(k.s));
            bool dup = false;
            tn_charge(seen.size() * 8);
            for (auto& s2 : seen) if (val_eq(s2, k)) { dup = true; break; }
            if (!dup) { seen.push_back(k); out.push(x); }
        }
        return out;
    }
    if (f == "min" || f == "max") {
        auto b = a.bind(f.c_str(), {"case_sensitive", "attribute"});
        Value srt = do_sort(iterate(v, pos), f == "max", b[0] && b[0]->truthy(), b[1]);
        if (srt.L().empty()) return Value();
        return srt.L().front();
    }
    if (f == "sum") {
        auto b = a.bind("sum", {"attribute", "start"});
        Value acc = b[1] ? *b[1] : Value(0LL);
        for (auto& x : iterate(v, pos)) acc = arith("+", acc, b[0] ? attr_path(x, to_str(*b[0])) : x, pos);
        return acc;
    }
    if (f == "e" || f == "escape") {
        a.bind(f.c_str(), {});
        if (v.markup) return v;
        std::string s = to_str(v), r;
        tn_charge(s.size() * 6);
        for (char c : s) {
            switch (c) {
                case '&': r += "&amp;"; break;  case '<': r += "&lt;"; break;
                case '>': r += "&gt;"; break;   case '"': r += "&#34;"; break;
                case '\'': r += "&#39;"; break; default: r += c;
            }
        }
        Value out(std::move(r));
        out.markup = true;
        return out;
    }
    if (f == "indent") return do_indent(v, a, pos);
    if (f == "from_json") {          /* llama.cpp extension */
        a.bind("from_json", {});
        if (!v.is_str()) fail("from_json needs a string", pos);
        return json_parse(v.s);
    }
    if (f == "map") {
        Value out = Value::list();
        const Value* attr = nullptr;
        const Value* def = nullptr;
        for (auto& kv : a.kw) {
            if (kv.first == "attribute") attr = &kv.second;
            else if (kv.first == "default") def = &kv.second;
        }
        if (attr) {
            for (auto& x : iterate(v, pos)) {
                Value r = attr_path(x, to_str(*attr));
                if (r.is_undef() && def) r = *def;
                out.push(std::move(r));
            }
            return out;
        }
        if (a.pos.empty() || !a.pos[0].is_str()) fail("map needs a filter name or attribute=", pos);
        Args rest;
        rest.at = a.at;
        rest.pos.assign(a.pos.begin() + 1, a.pos.end());
        rest.kw = a.kw;
        for (auto& x : iterate(v, pos)) out.push(apply_filter(a.pos[0].s, x, rest, pos));
        return out;
    }
    if (f == "select" || f == "reject" || f == "selectattr" || f == "rejectattr") {
        bool attr_mode = f == "selectattr" || f == "rejectattr";
        bool want = f == "select" || f == "selectattr";
        size_t k = 0;
        std::string attr;
        if (attr_mode) {
            if (a.pos.empty()) fail(f + " needs an attribute name", pos);
            attr = to_str(a.pos[k++]);
        }
        std::string test = k < a.pos.size() ? to_str(a.pos[k++]) : "";
        std::vector<Value> targs(a.pos.begin() + (long)std::min(k, a.pos.size()), a.pos.end());
        Value out = Value::list();
        for (auto& x : iterate(v, pos)) {
            Value s2 = attr_mode ? attr_path(x, attr) : x;
            bool ok = test.empty() ? s2.truthy() : run_test(test, s2, targs, pos);
            if (ok == want) out.push(x);
        }
        return out;
    }
    fail("unknown filter '" + f + "'", pos);
}

/* ---- methods ---- */

static std::vector<std::string> py_split(const std::string& s, const Value* sepv, long long maxsplit, bool right) {
    std::vector<std::string> out;
    if (!sepv || sepv->is_none()) {
        /* whitespace split, empty strings removed */
        std::vector<std::pair<size_t, size_t>> words;
        for (size_t k = 0; k < s.size();) {
            while (k < s.size() && is_space_ch((unsigned char)s[k])) k++;
            if (k >= s.size()) break;
            size_t st = k;
            while (k < s.size() && !is_space_ch((unsigned char)s[k])) k++;
            words.emplace_back(st, k);
        }
        if (maxsplit < 0 || (size_t)maxsplit >= words.size()) {
            for (auto& w : words) out.push_back(s.substr(w.first, w.second - w.first));
        } else if (!right) {
            for (long long k = 0; k < maxsplit; k++) out.push_back(s.substr(words[k].first, words[k].second - words[k].first));
            out.push_back(tn_strip(s.substr(words[maxsplit].first), nullptr, false, true));
        } else {
            size_t keep = words.size() - (size_t)maxsplit;
            out.push_back(tn_strip(s.substr(0, words[keep - 1].second), nullptr, true, false));
            for (size_t k = keep; k < words.size(); k++) out.push_back(s.substr(words[k].first, words[k].second - words[k].first));
        }
        tn_charge(s.size() + out.size() * sizeof(std::string));
        return out;
    }
    std::string sep = to_str(*sepv);
    if (sep.empty()) fail("empty separator");
    if (!right) {
        size_t st = 0;
        long long n = 0;
        for (size_t hit; (maxsplit < 0 || n < maxsplit) && (hit = tn_find(s, sep, st)) != std::string::npos; st = hit + sep.size(), n++) {
            tn_charge(sizeof(std::string) + hit - st);
            out.push_back(s.substr(st, hit - st));
        }
        out.push_back(s.substr(st));
    } else {
        size_t e = s.size();
        long long n = 0;
        std::vector<std::string> rev;
        for (size_t hit; (maxsplit < 0 || n < maxsplit) && e >= sep.size() && (hit = tn_rfind(s, sep, e)) != std::string::npos; n++) {
            tn_charge(sizeof(std::string) + e - hit - sep.size());
            rev.push_back(s.substr(hit + sep.size(), e - hit - sep.size()));
            e = hit;
        }
        rev.push_back(s.substr(0, e));
        out.assign(rev.rbegin(), rev.rend());
    }
    return out;
}

static Value str_format(const std::string& fmt, const Args& a, long pos) {
    std::string r;
    size_t auto_idx = 0;
    tn_charge(fmt.size());
    for (size_t k = 0; k < fmt.size(); k++) {
        char c = fmt[k];
        if (c == '{' && k + 1 < fmt.size() && fmt[k + 1] == '{') { r += '{'; k++; continue; }
        if (c == '}' && k + 1 < fmt.size() && fmt[k + 1] == '}') { r += '}'; k++; continue; }
        if (c != '{') { r += c; continue; }
        size_t e = fmt.find('}', k);
        if (e == std::string::npos) fail("format: unmatched '{'", pos);
        std::string field = fmt.substr(k + 1, e - k - 1);
        if (field.find_first_of(":!") != std::string::npos) fail("format specs are not supported", pos);
        const Value* v = nullptr;
        if (field.empty()) { if (auto_idx >= a.pos.size()) fail("format: not enough arguments", pos); v = &a.pos[auto_idx++]; }
        else if (std::isdigit((unsigned char)field[0])) {
            size_t ix = (size_t)std::strtoul(field.c_str(), nullptr, 10);
            if (ix >= a.pos.size()) fail("format: index out of range", pos);
            v = &a.pos[ix];
        } else {
            for (auto& kv : a.kw) if (kv.first == field) v = &kv.second;
            if (!v) fail("format: missing argument '" + field + "'", pos);
        }
        append_str(r, to_str(*v));
        if (r.size() > TN_JINJA_MAX_STRING_BYTES) fail("chat template built an oversized value", pos);
        k = e;
    }
    return Value(std::move(r));
}

static bool str_prefix_test(const std::string& s, const Value& p, bool end) {
    auto one = [&](const std::string& x) {
        return s.size() >= x.size() && s.compare(end ? s.size() - x.size() : 0, x.size(), x) == 0;
    };
    if (p.is_list()) { for (auto& x : p.L()) if (x.is_str() && one(x.s)) return true; return false; }
    if (!p.is_str()) fail("startswith/endswith needs a string or tuple");
    return one(p.s);
}

static Value call_method(Value& recv, const std::string& m, const Args& a, long pos) {
    if (recv.is_str()) {
        const std::string& s = recv.s;
        if (m == "split" || m == "rsplit") {
            auto b = a.bind(m.c_str(), {"sep", "maxsplit"});
            long long ms = b[1] ? need_int(b[1], m.c_str(), pos) : -1;
            Value out = Value::list();
            for (auto& x : py_split(s, b[0], ms, m == "rsplit")) out.push(Value(std::move(x)));
            return out;
        }
        if (m == "strip" || m == "lstrip" || m == "rstrip") {
            auto b = a.bind(m.c_str(), {"chars"});
            std::string chars;
            bool have = b[0] && !b[0]->is_none();
            if (have) chars = to_str(*b[0]);
            return Value(tn_strip(s, have ? &chars : nullptr, m != "rstrip", m != "lstrip"));
        }
        if (m == "startswith" || m == "endswith") {
            auto b = a.bind(m.c_str(), {"prefix", "start"});
            if (!b[0]) fail(m + " needs an argument", pos);
            std::string sub = s;
            if (b[1]) {
                long long st = need_int(b[1], m.c_str(), pos);
                auto cs = u8_chars(s);
                if (st < 0) st = std::max<long long>(0, st + (long long)cs.size());
                sub.clear();
                for (size_t k = (size_t)std::min<long long>(st, (long long)cs.size()); k < cs.size(); k++) sub += cs[k];
            }
            return Value(str_prefix_test(sub, *b[0], m == "endswith"));
        }
        if (m == "replace") {
            return apply_filter("replace", recv, a, pos);
        }
        if (m == "lower") { a.bind("lower", {}); return Value(lower_ascii(s)); }
        if (m == "upper") { a.bind("upper", {}); return Value(upper_ascii(s)); }
        if (m == "title") { a.bind("title", {}); return Value(title_py(s)); }
        if (m == "capitalize") { a.bind("capitalize", {}); return Value(capitalize(s)); }
        if (m == "find" || m == "rfind" || m == "index") {
            auto b = a.bind(m.c_str(), {"sub"});
            if (!b[0] || !b[0]->is_str()) fail(m + " needs a string", pos);
            size_t at = m == "rfind" ? tn_rfind(s, b[0]->s) : tn_find(s, b[0]->s);
            if (at == std::string::npos) {
                if (m == "index") fail("substring not found", pos);
                return Value(-1LL);
            }
            return Value((long long)u8_len(s.substr(0, at)));
        }
        if (m == "count") {
            auto b = a.bind("count", {"sub"});
            if (!b[0] || !b[0]->is_str()) fail("count needs a string", pos);
            if (b[0]->s.empty()) return Value((long long)u8_len(s) + 1);
            long long n = 0;
            for (size_t at = 0, hit; (hit = tn_find(s, b[0]->s, at)) != std::string::npos; at = hit + b[0]->s.size()) n++;
            return Value(n);
        }
        if (m == "format") return str_format(s, a, pos);
        if (m == "join") {
            auto b = a.bind("join", {"iterable"});
            if (!b[0]) fail("join needs an argument", pos);
            std::string r;
            bool first = true;
            for (auto& x : iterate(*b[0], pos)) {
                if (!x.is_str()) fail("join: sequence item is not a string", pos);
                if (!first) append_str(r, s);
                first = false;
                append_str(r, x.s);
                if (r.size() > TN_JINJA_MAX_STRING_BYTES) fail("chat template built an oversized value", pos);
            }
            return Value(std::move(r));
        }
        if (m == "splitlines") {
            a.bind("splitlines", {});
            Value out = Value::list();
            size_t st = 0;
            for (size_t k = 0; k < s.size(); k++) {
                if (s[k] == '\n' || s[k] == '\r') {
                    out.push(Value(s.substr(st, k - st)));
                    if (s[k] == '\r' && k + 1 < s.size() && s[k + 1] == '\n') k++;
                    st = k + 1;
                }
            }
            if (st < s.size()) out.push(Value(s.substr(st)));
            return out;
        }
        auto all = [&](int (*pred)(int)) {
            if (s.empty()) return false;
            for (unsigned char c : s) if (!pred(c)) return false;
            return true;
        };
        if (m == "isdigit") { a.bind(m.c_str(), {}); return Value(all(::isdigit)); }
        if (m == "isalpha") { a.bind(m.c_str(), {}); return Value(all(::isalpha)); }
        if (m == "isalnum") { a.bind(m.c_str(), {}); return Value(all(::isalnum)); }
        if (m == "isspace") { a.bind(m.c_str(), {}); return Value(all(::isspace)); }
        if (m == "islower") { a.bind(m.c_str(), {}); return Value(is_lower_str(s)); }
        if (m == "isupper") { a.bind(m.c_str(), {}); return Value(is_upper_str(s)); }
    }
    if (recv.is_list()) {
        std::vector<Value>& l = recv.L();
        if (m == "append") {
            auto b = a.bind("append", {"item"});
            if (!b[0]) fail("append needs an argument", pos);
            recv.push(*b[0]);
            return Value(VType::None);
        }
        if (m == "extend") {
            auto b = a.bind("extend", {"items"});
            if (!b[0]) fail("extend needs an argument", pos);
            for (auto& x : iterate(*b[0], pos)) recv.push(std::move(x));
            return Value(VType::None);
        }
        if (m == "pop") {
            auto b = a.bind("pop", {"index"});
            long long ix = b[0] ? need_int(b[0], "pop", pos) : -1;
            long long n = (long long)l.size();
            if (ix < 0) ix += n;
            if (ix < 0 || ix >= n) fail("pop index out of range", pos);
            Value r = std::move(l[(size_t)ix]);
            l.erase(l.begin() + ix);
            return r;
        }
        if (m == "index") {
            auto b = a.bind("index", {"value"});
            if (!b[0]) fail("index needs an argument", pos);
            for (size_t k = 0; k < l.size(); k++) if (val_eq(l[k], *b[0])) return Value((long long)k);
            fail("value is not in list", pos);
        }
        if (m == "count") {
            auto b = a.bind("count", {"value"});
            if (!b[0]) fail("count needs an argument", pos);
            long long n = 0;
            for (auto& x : l) n += val_eq(x, *b[0]);
            return Value(n);
        }
    }
    if (recv.is_dict() && !recv.ns) {
        if (m == "get") {
            auto b = a.bind("get", {"key", "default"});
            if (!b[0]) fail("get needs a key", pos);
            const Value* v = (b[0]->is_str() || is_intlike(*b[0]) || b[0]->is_none()) ? recv.get(key_of(*b[0])) : nullptr;
            return v ? *v : (b[1] ? *b[1] : Value(VType::None));
        }
        if (m == "items" || m == "keys" || m == "values") {
            a.bind(m.c_str(), {});
            Value out = Value::list();
            for (auto& kv : recv.obj->kv) {
                if (m == "items") out.push(make_tuple(key_value(kv.first), kv.second));
                else if (m == "keys") out.push(key_value(kv.first));
                else out.push(kv.second);
            }
            return out;
        }
    }
    if (recv.is_dict() && m == "cycle" && recv.get("index0")) {     /* loop.cycle(...) */
        if (a.pos.empty()) fail("cycle needs arguments", pos);
        return a.pos[(size_t)(recv.get("index0")->i % (long long)a.pos.size())];
    }
    fail(std::string("'") + type_name(recv) + "' has no method '" + m + "'", pos);
}

/* ---- builtins and macro calls ---- */

static std::string render_body(const Node* body, Scope& sc) {
    std::string out;
    Flow f = exec(body, sc, out);
    if (f != FLOW_NORMAL) fail("'break'/'continue' outside a for loop", body->pos);
    return out;
}

static Value call_macro(const Value& fv, const Args& a, long pos) {
    const Node* def = fv.fn;
    DepthGuard g(g_r->macro_depth, pos);
    size_t mark = g_r->arena.size();
    Scope* ms = g_r->new_scope((Scope*)fv.closure);
    size_t np = def->names.size();
    if (a.pos.size() > np) fail("macro '" + def->s + "' takes at most " + std::to_string(np) + " arguments", pos);
    std::vector<bool> bound(np, false);
    for (size_t k = 0; k < a.pos.size(); k++) { ms->set(def->names[k], a.pos[k]); bound[k] = true; }
    for (auto& kv : a.kw) {
        size_t k = 0;
        while (k < np && def->names[k] != kv.first) k++;
        if (k == np) fail("macro '" + def->s + "' has no parameter '" + kv.first + "'", pos);
        ms->set(kv.first, kv.second);
        bound[k] = true;
    }
    for (size_t k = 0; k < np; k++) {
        if (bound[k]) continue;
        const Node* d = def->ch[k + 1].get();
        ms->set(def->names[k], d ? eval(d, *ms) : Value());
    }
    Value r(render_body(def->ch[0].get(), *ms));
    g_r->release(mark);
    return r;
}

static Value call_builtin(const std::string& name, const Args& a, long pos) {
    if (name == "range") {
        a.bind("range", {"a", "b", "c"});
        long long start = 0, stop, step = 1;
        if (a.pos.empty()) fail("range needs an argument", pos);
        if (a.pos.size() == 1) stop = need_int(&a.pos[0], "range", pos);
        else {
            start = need_int(&a.pos[0], "range", pos);
            stop = need_int(&a.pos[1], "range", pos);
            if (a.pos.size() > 2) step = need_int(&a.pos[2], "range", pos);
        }
        if (step == 0) fail("range() step must not be zero", pos);
        Value out = Value::list();
        for (long long k = start; step > 0 ? k < stop : k > stop; ) {
            if (out.L().size() >= TN_JINJA_MAX_RANGE) fail("chat template range() too long", pos);
            out.push(Value(k));
            if (step > 0 ? (k > LLONG_MAX - step) : (k < LLONG_MIN - step)) break;
            k += step;
        }
        return out;
    }
    if (name == "namespace" || name == "dict") {
        Value o = Value::dict();
        o.ns = name == "namespace";
        for (auto& p : a.pos) {
            if (!p.is_dict()) fail(name + "() positional arguments must be mappings", pos);
            for (auto& kv : p.obj->kv) o.put(kv.first, kv.second, o.ns);
        }
        for (auto& kv : a.kw) o.put(kv.first, kv.second, o.ns);
        return o;
    }
    if (name == "raise_exception") {
        throw TmplRaise(a.pos.empty() ? std::string("raise_exception") : to_str(a.pos[0]), pos);
    }
    if (name == "strftime_now") {
        auto b = a.bind("strftime_now", {"format"});
        if (!b[0] || !b[0]->is_str()) fail("strftime_now needs a format string", pos);
        time_t t = g_r->now ? (time_t)g_r->now : time(nullptr);
        struct tm tmv;
#ifdef _MSC_VER
        if (g_r->now) gmtime_s(&tmv, &t); else localtime_s(&tmv, &t);
#else
        if (g_r->now) gmtime_r(&t, &tmv); else localtime_r(&t, &tmv);
#endif
        char buf[256];
        size_t n = b[0]->s.size() < 128 ? strftime(buf, sizeof buf, b[0]->s.c_str(), &tmv) : 0;
        if (n == 0 && !b[0]->s.empty()) fail("strftime_now: cannot format time", pos);
        return Value(std::string(buf, n));
    }
    fail("'" + name + "' is not callable", pos);
}

static const char* const k_builtins[] = {"range", "namespace", "dict", "raise_exception", "strftime_now", nullptr};

static Value eval_call(const Node* n, Scope& sc) {
    const Node* callee = n->ch[0].get();
    if (callee->type == NT::Attr) {
        Value rt;
        const Value& r0 = eval_cref(callee->ch[0].get(), sc, rt);
        Args a = eval_args(n, 1, sc);
        /* Lists and dicts share their data, so mutating methods work on a
         * borrowed receiver too; strings are never modified. */
        return call_method(const_cast<Value&>(r0), callee->s, a, n->pos);
    }
    Value f = eval(callee, sc);
    Args a = eval_args(n, 1, sc);
    if (f.type != VType::Func) {
        std::string what = callee->type == NT::Name ? "'" + callee->s + "' is undefined or not callable"
                                                     : std::string("object is not callable");
        fail(what, n->pos);
    }
    if (f.fn) return call_macro(f, a, n->pos);
    return call_builtin(f.s, a, n->pos);
}

/* ---- expressions ---- */

/* Stored value a Name or an Attr/Item path names, without copying it
 * (templates read `messages` and `ns.out` many times; a copy per read
 * made long conversations cost hundreds of MiB). nullptr when `n` is not
 * such a path or the value does not exist. */
static const Value* lookup_ref(const Node* n, Scope& sc) {
    if (n->type == NT::Name) return sc.find(n->s);
    if (n->type == NT::Attr) {
        const Value* base = lookup_ref(n->ch[0].get(), sc);
        if (!base || !base->is_dict() || has_method(*base, n->s)) return nullptr;
        return base->get(n->s);
    }
    if (n->type == NT::Item && n->ch[1]->type == NT::Const) {
        const Value* base = lookup_ref(n->ch[0].get(), sc);
        const Value& key = n->ch[1]->val;
        if (!base) return nullptr;
        if (base->is_dict() && (key.is_str() || is_intlike(key))) return base->get(key_of(key));
        if (base->is_list() && is_intlike(key)) {
            long long idx = as_i(key), len = (long long)base->L().size();
            if (idx < 0) idx += len;
            if (idx >= 0 && idx < len) return &base->L()[(size_t)idx];
        }
    }
    return nullptr;
}

/* eval() that borrows stored values: returns a pointer to the stored value
 * or to `tmp` holding the computed one. Valid until the scope changes. */
static const Value& eval_cref(const Node* n, Scope& sc, Value& tmp) {
    if (n && (n->type == NT::Name || n->type == NT::Attr || n->type == NT::Item)) {
        FrameGuard fg(n->pos);
        if (const Value* v = lookup_ref(n, sc)) return *v;
    }
    tmp = eval(n, sc);
    return tmp;
}

static Value eval(const Node* n, Scope& sc) {
    FrameGuard fg(n ? n->pos : -1);
    if (!n) return Value();
    switch (n->type) {
        case NT::Const: return n->val;
        case NT::Name: {
            if (Value* v = sc.find(n->s)) return *v;
            if (in_list(k_builtins, n->s)) return func_value(n->s.c_str());
            return Value();
        }
        case NT::ListLit: case NT::TupleLit: {
            Value out = Value::list();
            for (auto& c : n->ch) out.push(eval(c.get(), sc));
            out.tuple = n->type == NT::TupleLit;
            return out;
        }
        case NT::DictLit: {
            Value out = Value::dict();
            for (size_t k = 0; k + 1 < n->ch.size(); k += 2) {
                Value key = eval(n->ch[k].get(), sc);
                out.put(key_of(key), eval(n->ch[k + 1].get(), sc));
            }
            return out;
        }
        case NT::Attr: return get_attr(eval(n->ch[0].get(), sc), n->s);
        case NT::Item: {
            Value o = eval(n->ch[0].get(), sc);
            return get_item(o, eval(n->ch[1].get(), sc));
        }
        case NT::Slice: {
            Value o = eval(n->ch[0].get(), sc);
            Value a, b, c;
            if (n->ch[1]) a = eval(n->ch[1].get(), sc);
            if (n->ch[2]) b = eval(n->ch[2].get(), sc);
            if (n->ch[3]) c = eval(n->ch[3].get(), sc);
            return do_slice(o, n->ch[1] ? &a : nullptr, n->ch[2] ? &b : nullptr, n->ch[3] ? &c : nullptr, n->pos);
        }
        case NT::Call: return eval_call(n, sc);
        case NT::Filter: {
            Value vt;
            const Value& v = eval_cref(n->ch[0].get(), sc, vt);
            Args a = eval_args(n, 1, sc);
            return apply_filter(n->s, v, a, n->pos);
        }
        case NT::Test: {
            Value vt;
            const Value& v = eval_cref(n->ch[0].get(), sc, vt);
            Args a = eval_args(n, 1, sc);
            return Value(run_test(n->s, v, a.pos, n->pos));
        }
        case NT::BinOp: {
            Value lt, rt;
            const Value& l = eval_cref(n->ch[0].get(), sc, lt);
            const Value& r = eval_cref(n->ch[1].get(), sc, rt);
            return arith(n->s, l, r, n->pos);
        }
        case NT::Concat: {
            std::string out;
            for (auto& c : n->ch) {
                Value tmp;
                const Value& v = eval_cref(c.get(), sc, tmp);
                if (v.is_str()) append_str(out, v.s); else append_str(out, to_str(v));
                if (out.size() > TN_JINJA_MAX_STRING_BYTES) fail("chat template built an oversized value", n->pos);
            }
            Value v; v.type = VType::Str; v.s = std::move(out);
            return v;
        }
        case NT::Compare: {
            Value l = eval(n->ch[0].get(), sc);
            for (size_t k = 0; k < n->names.size(); k++) {
                Value r = eval(n->ch[k + 1].get(), sc);
                const std::string& op = n->names[k];
                bool ok;
                if (op == "==") ok = val_eq(l, r);
                else if (op == "!=") ok = !val_eq(l, r);
                else if (op == "in") ok = contains(r, l, n->pos);
                else if (op == "not in") ok = !contains(r, l, n->pos);
                else {
                    if (l.is_undef() || r.is_undef()) fail("cannot compare undefined values", n->pos);
                    int c = val_cmp(l, r);
                    ok = op == "<" ? c < 0 : op == "<=" ? c <= 0 : op == ">" ? c > 0 : c >= 0;
                }
                if (!ok) return Value(false);
                l = std::move(r);
            }
            return Value(true);
        }
        case NT::And: { Value l = eval(n->ch[0].get(), sc); return l.truthy() ? eval(n->ch[1].get(), sc) : l; }
        case NT::Or:  { Value l = eval(n->ch[0].get(), sc); return l.truthy() ? l : eval(n->ch[1].get(), sc); }
        case NT::Not: return Value(!eval(n->ch[0].get(), sc).truthy());
        case NT::Neg: case NT::Pos: {
            Value v = eval(n->ch[0].get(), sc);
            if (is_intlike(v)) return Value(n->type == NT::Neg ? tn_sub(0, as_i(v)) : as_i(v));
            if (v.type == VType::Float) return Value(n->type == NT::Neg ? -v.f : v.f);
            fail(std::string("bad operand type for unary ") + (n->type == NT::Neg ? "-" : "+") + ": " + type_name(v), n->pos);
        }
        case NT::CondExpr:
            if (eval(n->ch[1].get(), sc).truthy()) return eval(n->ch[0].get(), sc);
            return n->ch.size() > 2 ? eval(n->ch[2].get(), sc) : Value();
        default: break;
    }
    fail("internal: not an expression", n->pos);
}

/* ---- statements ---- */

static void out_append(std::string& out, const std::string& s, long pos) {
    tn_charge(s.size());
    out += s;
    if (out.size() > TN_JINJA_MAX_STRING_BYTES) fail("chat template output too large", pos);
}

static void assign_targets(Scope& sc, const std::vector<std::string>& names, const Value& v, long pos) {
    if (names.size() == 1) { sc.set(names[0], v); return; }
    if (!v.is_list() || v.L().size() != names.size())
        fail("cannot unpack into " + std::to_string(names.size()) + " names", pos);
    for (size_t k = 0; k < names.size(); k++) sc.set(names[k], v.L()[k]);
}

static Flow exec(const Node* n, Scope& sc, std::string& out) {
    FrameGuard fg(n ? n->pos : -1);
    if (!n) return FLOW_NORMAL;
    switch (n->type) {
        case NT::Block:
            for (auto& c : n->ch) {
                Flow f = exec(c.get(), sc, out);
                if (f != FLOW_NORMAL) return f;
            }
            return FLOW_NORMAL;
        case NT::Text: out_append(out, n->s, n->pos); return FLOW_NORMAL;
        case NT::Output: {
            Value tmp;
            const Value& v = eval_cref(n->ch[0].get(), sc, tmp);
            if (v.is_str()) out_append(out, v.s, n->pos); else out_append(out, to_str(v), n->pos);
            return FLOW_NORMAL;
        }
        case NT::If:
            for (size_t k = 0; k + 1 < n->ch.size(); k += 2) {
                if (!n->ch[k] || eval(n->ch[k].get(), sc).truthy()) return exec(n->ch[k + 1].get(), sc, out);
            }
            return FLOW_NORMAL;
        case NT::For: {
            Value it = eval(n->ch[0].get(), sc);
            std::vector<Value> items = iterate(it, n->pos);
            const Node* cond = n->ch[1].get();
            if (cond) {
                std::vector<Value> kept;
                for (auto& x : items) {
                    size_t mark = g_r->arena.size();
                    Scope* cs = g_r->new_scope(&sc);
                    assign_targets(*cs, n->names, x, n->pos);
                    bool ok = eval(cond, *cs).truthy();
                    g_r->release(mark);
                    if (ok) kept.push_back(std::move(x));
                }
                items.swap(kept);
            }
            size_t sz = items.size();
            for (size_t k = 0; k < sz; k++) {
                size_t mark = g_r->arena.size();
                Scope* cs = g_r->new_scope(&sc);
                assign_targets(*cs, n->names, items[k], n->pos);
                Value lv = Value::dict();
                lv.put("index", Value((long long)k + 1));
                lv.put("index0", Value((long long)k));
                lv.put("revindex", Value((long long)(sz - k)));
                lv.put("revindex0", Value((long long)(sz - k - 1)));
                lv.put("first", Value(k == 0));
                lv.put("last", Value(k + 1 == sz));
                lv.put("length", Value((long long)sz));
                lv.put("depth", Value(1LL));
                lv.put("depth0", Value(0LL));
                if (k > 0) lv.put("previtem", items[k - 1]);
                if (k + 1 < sz) lv.put("nextitem", items[k + 1]);
                cs->set("loop", std::move(lv));
                Flow f = exec(n->ch[2].get(), *cs, out);
                g_r->release(mark);
                if (f == FLOW_BREAK) break;
            }
            if (sz == 0 && n->ch.size() > 3) return exec(n->ch[3].get(), sc, out);
            return FLOW_NORMAL;
        }
        case NT::Set: {
            /* `set ns.out = ns.out ~ a ~ b`: append in place. Building a new
             * string each time is quadratic in the output, which made long
             * conversations exceed the byte budget (Reka-Edge). */
            const Node* e = n->ch[0].get();
            if (!n->s.empty() && e->type == NT::Concat && e->ch[0]->type == NT::Attr && e->ch[0]->s == n->s &&
                e->ch[0]->ch[0]->type == NT::Name && e->ch[0]->ch[0]->s == n->names[0]) {
                Value* target = sc.find(n->names[0]);
                Value* cur = nullptr;
                if (target && target->is_dict() && target->ns)
                    for (auto& kv : target->obj->kv) if (kv.first == n->s) cur = &kv.second;
                if (cur && cur->is_str()) {
                    std::string tail;
                    for (size_t k = 1; k < e->ch.size(); k++) {
                        Value tmp;
                        const Value& v = eval_cref(e->ch[k].get(), sc, tmp);
                        if (v.is_str()) append_str(tail, v.s); else append_str(tail, to_str(v));
                    }
                    /* re-find: evaluating the parts may have changed ns */
                    cur = nullptr;
                    for (auto& kv : target->obj->kv) if (kv.first == n->s) cur = &kv.second;
                    if (cur && cur->is_str()) {
                        if (cur->s.size() + tail.size() > TN_JINJA_MAX_STRING_BYTES) fail("chat template built an oversized value", n->pos);
                        cur->s += tail;
                        return FLOW_NORMAL;
                    }
                }
            }
            Value v = eval(e, sc);
            if (n->s.empty()) { assign_targets(sc, n->names, v, n->pos); return FLOW_NORMAL; }
            Value* target = sc.find(n->names[0]);
            if (!target || !target->is_dict() || !target->ns)
                fail("cannot assign attribute on non-namespace object", n->pos);
            target->put(n->s, std::move(v), true);
            return FLOW_NORMAL;
        }
        case NT::SetBlock: {
            size_t mark = g_r->arena.size();
            Scope* cs = g_r->new_scope(&sc);
            std::string body;
            Flow f = exec(n->ch[0].get(), *cs, body);
            g_r->release(mark);
            sc.set(n->names[0], Value(std::move(body)));
            return f;
        }
        case NT::FilterBlock: {
            size_t mark = g_r->arena.size();
            Scope* cs = g_r->new_scope(&sc);
            std::string body;
            Flow f = exec(n->ch[1].get(), *cs, body);
            g_r->release(mark);
            const Node* fl = n->ch[0].get();
            if (!fl) { out_append(out, body, n->pos); return f; }   /* {% generation %} */
            Args a = eval_args(fl, 1, sc);
            out_append(out, to_str(apply_filter(fl->s, Value(std::move(body)), a, fl->pos)), n->pos);
            return f;
        }
        case NT::Macro: {
            Value fv;
            fv.type = VType::Func;
            fv.fn = n;
            fv.closure = &sc;
            sc.captured = true;
            sc.set(n->s, std::move(fv));
            return FLOW_NORMAL;
        }
        case NT::Break: return FLOW_BREAK;
        case NT::Continue: return FLOW_CONTINUE;
        default: break;
    }
    fail("internal: not a statement", n->pos);
}

/* ======================================================================== *
 *  SECTION 6 — PUBLIC C API
 * ======================================================================== */

/* "line N: message", printable ASCII only (the message may quote a
 * template or user text). */
static void format_error(const std::string& src, const TmplError& e, char* err, size_t err_size) {
    if (!err || err_size == 0) return;
    std::string m;
    if (e.pos >= 0 && (size_t)e.pos <= src.size()) {
        long line = 1 + (long)std::count(src.begin(), src.begin() + e.pos, '\n');
        m = "line " + std::to_string(line) + ": ";
    }
    m += e.what();
    std::string clean;
    for (unsigned char c : m) clean += (c >= 0x20 && c < 0x7f) ? (char)c : '?';
    if (clean.size() > 255) clean.resize(255);
    snprintf(err, err_size, "%s", clean.c_str());
}

/* Every string in v (keys too) mapped through fn, in place. */
static void sanitize_value(Value& v, chat_template_text_fn fn, void* ud) {
    auto map = [&](std::string& s) {
        char* r = fn(s.c_str(), ud);
        if (!r) throw std::bad_alloc();
        s = r;
        free(r);
    };
    if (v.is_str()) map(v.s);
    else if (v.is_list()) for (auto& x : v.L()) sanitize_value(x, fn, ud);
    else if (v.is_dict()) for (auto& kv : v.obj->kv) { map(kv.first); sanitize_value(kv.second, fn, ud); }
}

struct Prepared {
    std::string src;
    std::vector<Token> toks;
    NodePtr ast;
};

static std::string render_once(const Prepared& pr, const Value& messages, const Value* tools, const Value* extra,
                               const ChatTemplateInput* in) {
    Scope* g = g_r->new_scope(nullptr);
    if (extra && extra->is_dict())
        for (auto& kv : extra->obj->kv) g->set(kv.first, kv.second);
    g->set("messages", messages);
    if (tools) g->set("tools", *tools);
    g->set("bos_token", Value(in->bos_token ? in->bos_token : ""));
    g->set("eos_token", Value(in->eos_token ? in->eos_token : ""));
    g->set("add_generation_prompt", Value(in->add_generation_prompt != 0));
    std::string out;
    if (exec(pr.ast.get(), *g, out) != FLOW_NORMAL) fail("'break'/'continue' outside a for loop");
    return out;
}

/* llama.cpp's fallback for templates without a system role
 * (common/chat.cpp system_message_not_supported). */
static bool merge_leading_system(Value& messages) {
    if (!messages.is_list() || messages.L().empty()) return false;
    const Value* role = messages.L()[0].get("role");
    if (!role || !role->is_str() || role->s != "system") return false;
    Value first = messages.L()[0];
    Value out = Value::list();
    if (messages.L().size() > 1) {
        const Value* c0 = first.get("content");
        Value second = Value::dict();
        for (auto& kv : messages.L()[1].obj->kv) second.put(kv.first, kv.second);
        const Value* c1 = second.get("content");
        if (c0 && c0->is_str() && c1 && c1->is_str()) second.put("content", Value(c0->s + "\n" + c1->s));
        else return false;
        out.push(std::move(second));
        for (size_t k = 2; k < messages.L().size(); k++) out.push(messages.L()[k]);
    }
    messages = std::move(out);
    return true;
}

/* Builds the messages list as llama.cpp does before rendering:
 * - content null/absent on a tool-call turn becomes "";
 * - content made only of text parts becomes one string, the parts joined
 *   with "\n" (common/chat.cpp concat_content_parts). Most templates
 *   concatenate content as a string; a list with any other part (image)
 *   is passed through unchanged. */
static Value load_messages(const char* json) {
    Value m = json_parse(json);
    if (!m.is_list()) fail("messages must be a JSON array");
    for (auto& msg : m.L()) {
        if (!msg.is_dict()) fail("each message must be a JSON object");
        const Value* c = msg.get("content");
        if ((!c || c->is_none()) && msg.get("tool_calls")) { msg.put("content", Value(std::string())); continue; }
        if (!c || !c->is_list()) continue;
        std::string text;
        bool all_text = true;
        for (auto& part : c->L()) {
            const Value* type = part.get("type");
            const Value* t = part.get("text");
            if (!type || !type->is_str() || type->s != "text" || !t || !t->is_str()) { all_text = false; break; }
            if (!text.empty()) text += '\n';
            append_str(text, t->s);
        }
        if (all_text) msg.put("content", Value(std::move(text)));
    }
    return m;
}

static char* to_c_string(const std::string& s) {
    char* r = (char*)malloc(s.size() + 1);
    if (r) memcpy(r, s.c_str(), s.size() + 1);
    return r;
}

struct RenderScope {
    Render r;
    RenderBudget* prev_b;
    Render* prev_r;
    RenderScope() : prev_b(g_rb), prev_r(g_r) { g_rb = &r.budget; g_r = &r; g_pos = -1; }
    ~RenderScope() { g_rb = prev_b; g_r = prev_r; }
};

extern "C" {

char *chat_template_render(const char *tmpl, const ChatTemplateInput *in, char *err, size_t err_size) {
    if (err && err_size) err[0] = '\0';
    if (!tmpl || !in || !in->messages_json) {
        if (err && err_size) snprintf(err, err_size, "missing template or messages");
        return nullptr;
    }
    Prepared pr;
    pr.src = tmpl;
    try {
        RenderScope rs;
        rs.r.now = in->now;
        pr.toks = lex(pr.src);
        Parser p{pr.toks, 0, 0, {}};
        pr.ast = parse_block(p, {});
        if (pr.ast->height >= TN_JINJA_MAX_AST_HEIGHT) fail("chat template nested too deeply");

        Value messages = load_messages(in->messages_json);
        Value tools, extra;
        if (in->tools_json) tools = json_parse(in->tools_json);
        if (in->extra_json) {
            extra = json_parse(in->extra_json);
            if (!extra.is_dict()) fail("extra variables must be a JSON object");
        }
        if (in->sanitize) {
            sanitize_value(messages, in->sanitize, in->sanitize_ud);
            if (in->tools_json) sanitize_value(tools, in->sanitize, in->sanitize_ud);
            if (in->extra_json) sanitize_value(extra, in->sanitize, in->sanitize_ud);
        }
        try {
            return to_c_string(render_once(pr, messages, in->tools_json ? &tools : nullptr,
                                           in->extra_json ? &extra : nullptr, in));
        } catch (const TmplRaise&) {
            if (!merge_leading_system(messages)) throw;
        }
        RenderScope rs2;          /* fresh budget for the second attempt */
        rs2.r.now = in->now;
        return to_c_string(render_once(pr, messages, in->tools_json ? &tools : nullptr,
                                       in->extra_json ? &extra : nullptr, in));
    } catch (const TmplError& e) {
        format_error(pr.src, e, err, err_size);
    } catch (const std::bad_alloc&) {
        if (err && err_size) snprintf(err, err_size, "out of memory");
    } catch (const std::exception& e) {
        format_error(pr.src, TmplError(e.what()), err, err_size);
    } catch (...) {
        if (err && err_size) snprintf(err, err_size, "unknown error");
    }
    return nullptr;
}

char *chat_template_apply(const char *tmpl_cstr,
                          const char * const *roles,
                          const char * const *contents,
                          int n_messages,
                          const char *bos_token_str,
                          const char *eos_token_str,
                          int add_generation_prompt)
{
    return chat_template_apply_at(tmpl_cstr, roles, contents, n_messages, bos_token_str,
                                  eos_token_str, add_generation_prompt, 0);
}

char *chat_template_apply_at(const char *tmpl_cstr, const char * const *roles,
                             const char * const *contents, int n_messages,
                             const char *bos_token_str, const char *eos_token_str,
                             int add_generation_prompt, long long now)
{
    char err[256];
    char *r = chat_template_apply_err(tmpl_cstr, roles, contents, n_messages, bos_token_str,
                                      eos_token_str, add_generation_prompt, now, err, sizeof err);
    if (!r) fprintf(stderr, "[chat-template] %s\n", err);
    return r;
}

char *chat_template_apply_err(const char *tmpl_cstr, const char * const *roles,
                              const char * const *contents, int n_messages,
                              const char *bos_token_str, const char *eos_token_str,
                              int add_generation_prompt, long long now, char *err,
                              size_t err_size)
{
    if (err_size) err[0] = '\0';
    if (!tmpl_cstr) {
        if (err_size) snprintf(err, err_size, "no template");
        return nullptr;
    }
    std::string json;
    try {
        /* Build the messages JSON; the strings go through json_str so any
         * byte sequence survives the round trip. */
        RenderScope rs;            /* charges json_str's work to a throwaway budget */
        json = "[";
        for (int k = 0; k < n_messages; k++) {
            if (k) json += ',';
            json += "{\"role\":";
            json_str(json, roles && roles[k] ? roles[k] : "", false);
            json += ",\"content\":";
            json_str(json, contents && contents[k] ? contents[k] : "", false);
            json += '}';
        }
        json += ']';
    } catch (...) {
        if (err_size) snprintf(err, err_size, "messages too large");
        return nullptr;
    }
    ChatTemplateInput in;
    memset(&in, 0, sizeof in);
    in.messages_json = json.c_str();
    in.bos_token = bos_token_str;
    in.eos_token = eos_token_str;
    in.add_generation_prompt = add_generation_prompt;
    in.now = now;
    char* r = chat_template_render(tmpl_cstr, &in, err, err_size);
    if (!r && err_size && !err[0]) snprintf(err, err_size, "render failed");
    return r;
}

} /* extern "C" */
