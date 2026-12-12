#!/usr/bin/env python3
"""Writes the seed corpora of the fuzz harnesses (tests/fuzz/corpus/<target>/).

The seeds come from the repository's own tests and assets: the string
literals the unit tests pass to the same entry points (check_schema() in
test_json_schema.c, check() in test_regex_gbnf.c, the grammars of
test_gbnf.c), the chat templates of tests/assets/chat_templates, and small
GGUF files built here the way the C tests build theirs. Each seed is named
seed-<n>; a crash reproducer a campaign found is added beside them by hand
as crash-<what> and is never rewritten by this script.

    python3 tests/fuzz/make_corpus.py          # rewrite every seed-* file

Run from the repository root.
"""

import ast
import glob
import os
import re
import struct
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CORPUS = os.path.join(ROOT, "tests", "fuzz", "corpus")
MAX_SEEDS = 40


def c_strings(path, call):
    """The first string argument of every call(...) in a C file, decoded.

    Adjacent literals are joined, as the C compiler does. Arguments that
    are not plain literals are skipped.
    """
    text = open(os.path.join(ROOT, path), encoding="utf-8").read()
    out = []
    for m in re.finditer(re.escape(call) + r"\(\s*((?:\"(?:[^\"\\]|\\.)*\"\s*)+)", text):
        lits = re.findall(r"\"((?:[^\"\\]|\\.)*)\"", m.group(1))
        try:
            out.append(b"".join(c_literal(s) for s in lits))
        except (ValueError, SyntaxError):
            continue
    return out


def c_all_strings(path):
    """Every string literal of a C file (adjacent literals joined), decoded."""
    text = open(os.path.join(ROOT, path), encoding="utf-8").read()
    out = []
    for m in re.finditer(r"(?:\"(?:[^\"\\\n]|\\.)*\"\s*)+", text):
        lits = re.findall(r"\"((?:[^\"\\\n]|\\.)*)\"", m.group(0))
        try:
            out.append(b"".join(c_literal(s) for s in lits))
        except (ValueError, SyntaxError):
            continue
    return out


def c_literal(s):
    """The bytes of a C string literal's body (escapes as C reads them)."""
    out = bytearray()
    i = 0
    while i < len(s):
        c = s[i]
        if c != "\\":
            out += c.encode("utf-8")
            i += 1
            continue
        n = s[i + 1]
        if n == "x":
            j = i + 2
            while j < len(s) and s[j] in "0123456789abcdefABCDEF":
                j += 1
            out.append(int(s[i + 2 : j], 16) & 0xFF)
            i = j
        elif n in "01234567":
            j = i + 1
            while j < len(s) and j < i + 4 and s[j] in "01234567":
                j += 1
            out.append(int(s[i + 1 : j], 8) & 0xFF)
            i = j
        else:
            out += ast.literal_eval('"\\' + n + '"').encode("latin-1")
            i += 2
    return bytes(out)


def write(target, seeds):
    """Replaces target's seed-* files with seeds (at most MAX_SEEDS)."""
    d = os.path.join(CORPUS, target)
    os.makedirs(d, exist_ok=True)
    for old in glob.glob(os.path.join(d, "seed-*")):
        os.remove(old)
    uniq = []
    for s in seeds:
        if s not in uniq:
            uniq.append(s)
    for i, s in enumerate(uniq[:MAX_SEEDS]):
        with open(os.path.join(d, "seed-%02d" % i), "wb") as f:
            f.write(s)
    print("%-12s %d seeds" % (target, min(len(uniq), MAX_SEEDS)))


# ── GGUF ─────────────────────────────────────────────────────────────────

GGUF_U32, GGUF_F32, GGUF_STR, GGUF_ARR = 4, 6, 8, 9


class Gguf:
    """A little-endian GGUF v3 writer: metadata, then tensor infos and data."""

    def __init__(self):
        self.kv = []
        self.tensors = []

    def u32(self, k, v):
        self.kv.append(self._key(k, GGUF_U32) + struct.pack("<I", v))

    def f32(self, k, v):
        self.kv.append(self._key(k, GGUF_F32) + struct.pack("<f", v))

    def str(self, k, v):
        self.kv.append(self._key(k, GGUF_STR) + self._s(v))

    def strs(self, k, vs):
        body = struct.pack("<IQ", GGUF_STR, len(vs)) + b"".join(self._s(v) for v in vs)
        self.kv.append(self._key(k, GGUF_ARR) + body)

    def i32s(self, k, vs):
        body = struct.pack("<IQ", 5, len(vs)) + b"".join(struct.pack("<i", v) for v in vs)
        self.kv.append(self._key(k, GGUF_ARR) + body)

    def f32s(self, k, vs):
        body = struct.pack("<IQ", GGUF_F32, len(vs)) + b"".join(struct.pack("<f", v) for v in vs)
        self.kv.append(self._key(k, GGUF_ARR) + body)

    def tensor(self, name, dims, value=0.01):
        """An F32 tensor of shape dims (ne0 first), filled with value."""
        n = 1
        for d in dims:
            n *= d
        self.tensors.append((name, dims, struct.pack("<f", value) * n))

    @staticmethod
    def _s(v):
        b = v.encode("utf-8") if isinstance(v, str) else v
        return struct.pack("<Q", len(b)) + b

    def _key(self, k, t):
        return self._s(k) + struct.pack("<I", t)

    def bytes(self):
        head = b"GGUF" + struct.pack("<IQQ", 3, len(self.tensors), len(self.kv)) + b"".join(self.kv)
        infos, data, off = b"", b"", 0
        for name, dims, blob in self.tensors:
            infos += self._s(name) + struct.pack("<I", len(dims))
            infos += b"".join(struct.pack("<Q", d) for d in dims)
            infos += struct.pack("<IQ", 0, off)  # type 0 = F32
            pad = (-len(blob)) % 32
            data += blob + b"\0" * pad
            off += len(blob) + pad
        out = head + infos
        out += b"\0" * ((-len(out)) % 32)
        return out + data


def gpt2_vocab(g, pre="gpt2"):
    """A small byte-level BPE vocabulary (as tests/test_tokenizer_types.c)."""
    toks = ["<|endoftext|>", "h", "i", "\u0120", "hi", "\u0120hi", "!", "\u00e2"]
    g.str("tokenizer.ggml.model", "gpt2")
    g.str("tokenizer.ggml.pre", pre)
    g.strs("tokenizer.ggml.tokens", toks)
    g.i32s("tokenizer.ggml.token_type", [3, 1, 1, 1, 1, 1, 1, 1])
    g.strs("tokenizer.ggml.merges", ["h i", "\u0120 hi"])
    g.u32("tokenizer.ggml.eos_token_id", 0)
    return len(toks)


def spm_vocab(g):
    toks = ["<unk>", "<s>", "</s>", "\u2581", "h", "e", "\u2581he", "llo", "\u2581hello"]
    g.str("tokenizer.ggml.model", "llama")
    g.strs("tokenizer.ggml.tokens", toks)
    g.f32s("tokenizer.ggml.scores", [0, 0, 0, -1, -2, -2, -3, -4, -1])
    g.i32s("tokenizer.ggml.token_type", [2, 3, 3, 1, 1, 1, 1, 1, 1])
    g.u32("tokenizer.ggml.bos_token_id", 1)
    g.u32("tokenizer.ggml.eos_token_id", 2)
    return len(toks)


def llama_model(arch="llama", vocab=gpt2_vocab, d=8, ff=16, heads=2, kv=1, layers=1, tmpl=None):
    """A one-layer llama-shaped F32 model, as tests/test_fit.c writes one."""
    g = Gguf()
    g.str("general.architecture", arch)
    g.u32(arch + ".block_count", layers)
    g.u32(arch + ".embedding_length", d)
    g.u32(arch + ".feed_forward_length", ff)
    g.u32(arch + ".attention.head_count", heads)
    g.u32(arch + ".attention.head_count_kv", kv)
    g.u32(arch + ".context_length", 64)
    g.f32(arch + ".attention.layer_norm_rms_epsilon", 1e-5)
    nv = vocab(g)
    if tmpl:
        g.str("tokenizer.chat_template", tmpl)
    hd = d // heads
    g.tensor("token_embd.weight", [d, nv])
    g.tensor("output_norm.weight", [d], 1.0)
    for layer in range(layers):
        b = "blk.%d." % layer
        g.tensor(b + "attn_norm.weight", [d], 1.0)
        g.tensor(b + "ffn_norm.weight", [d], 1.0)
        g.tensor(b + "attn_q.weight", [d, heads * hd])
        g.tensor(b + "attn_k.weight", [d, kv * hd])
        g.tensor(b + "attn_v.weight", [d, kv * hd])
        g.tensor(b + "attn_output.weight", [heads * hd, d])
        g.tensor(b + "ffn_gate.weight", [d, ff])
        g.tensor(b + "ffn_up.weight", [d, ff])
        g.tensor(b + "ffn_down.weight", [ff, d])
    return g


def gguf_seeds():
    chatml = (
        "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n"
        "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
    )
    seeds = [
        llama_model().bytes(),
        llama_model(vocab=spm_vocab).bytes(),
        llama_model(arch="qwen2", tmpl=chatml).bytes(),
        llama_model(arch="mistral", heads=2, kv=2).bytes(),
        llama_model(layers=2).bytes(),
    ]
    # A tokenizer alone, and a header with no tensors.
    g = Gguf()
    g.str("general.architecture", "llama")
    gpt2_vocab(g, "llama3")
    seeds.append(g.bytes())
    g = Gguf()
    g.u32("general.alignment", 64)
    seeds.append(g.bytes())
    return seeds


# ── HTTP ─────────────────────────────────────────────────────────────────


def http_seeds():
    body = b'{"model":"m","messages":[{"role":"user","content":"hi"}]}'
    reqs = [
        b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n",
        b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r"
        b"\n"
        b"Authorization: Bearer sk-fuzz\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body),
        b"POST /v1/completions HTTP/1.0\r\nConnection: keep-alive\r\nContent-Length: 13\r\n\r\n"
        b'{"prompt":""}GET /v1/models HTTP/1.1\r\n\r\n',
        b"GET /v1/kv_events HTTP/1.1\nLast-Event-ID: 42\nOrigin: http://localhost:8080\n\n",
        b"POST /v1/embeddings HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n"
        b"5\r\nhello\r\n0\r\n\r\n",
        b"GET /metrics HTTP/1.1\r\n"
        b"traceparent: 00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01\r\n"
        b"X-Session-ID: abc\r\nConnection: close\r\n\r\n",
        b"POST /v1/config/defaults HTTP/1.1\r\nContent-Length: 2\r\nContent-Length: 2\r\n\r\n{}",
        b"GET / HTTP/1.1\r\n Folded: header\r\n\r\n",
        b"POST /x HTTP/1.1\r\nContent-Length: 99999999999\r\n\r\n",
        b"GET /v1/models HTTP/1.1\r\nHost: a\r\n\r\nGET /health HTTP/1.1\r\n\r\n",
    ]
    # The first byte is the read pattern: 0 (byte at a time), 7 and 96.
    return [bytes([p]) + r for r in reqs for p in (0, 7, 96)][:30]


# ── JSON ─────────────────────────────────────────────────────────────────


def json_seeds():
    seeds = [
        b'{"model":"m","messages":[{"role":"system","content":"S"},{"role":"user","content":"hi"}],'
        b'"temperature":0.7,"top_p":0.9,"max_tokens":16,"stream":true,"stop":["\\n","END"],'
        b'"seed":42,"n":2,"logprobs":true,"top_logprobs":3}',
        b'{"messages":[{"role":"user","content":[{"type":"text","text":"a"},{"type":"image_url",'
        b'"image_url":{"url":"data:image/png;base64,iVBORw0KGgo="}}]}]}',
        b'{"messages":[{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function'
        b'",'
        b'"function":{"name":"f","arguments":"{\\"a\\":1}"}}]},{"role":"tool","tool_call_id":"c1",'
        b'"content":"2"}],"tools":[{"type":"function","function":{"name":"f","parameters":{}}}],'
        b'"tool_choice":"required","parallel_tool_calls":false}',
        b'{"prompt":[[1,2,3],[4,5]],"echo":true,"suffix":"x","logit_bias":{"10":-100,"11":5}}',
        b'{"prompt":["a","b"],"stop_token_ids":[1,2],"response_format":{"type":"json_schema",'
        b'"json_schema":{"name":"x","schema":{"type":"object","properties":{"a":{"type":"integer"}}'
        b"}}}}",
        b'{"messages":[{"role":"user","content":"x"}],"guided_regex":"[a-z]+","guided_choice":["a",'
        b'"b"],'
        b'"structured_outputs":{"grammar":"root ::= \\"a\\""}}',
        b'{"messages":[],"chat_template":"{{ messages }}","chat_template_kwargs":{"enable_thinking"'
        b":false},"
        b'"reasoning_format":"deepseek","mcts":{"simulations":4},"best_of":2,"watermark":{"enabled"'
        b":true}}",
        b'{"model":"m","max_tokens":8,"messages":[{"role":"user","content":[{"type":"text","text":"'
        b'hi"}]}],'
        b'"system":"be brief","stream":true,"tools":[{"name":"f","input_schema":{"type":"object"}}]'
        b"}",
        b'{"model":"m","input":[{"role":"user","content":[{"type":"input_text","text":"hi"}]}],'
        b'"instructions":"x","previous_response_id":"resp_1","store":true,"stream":false}',
        b'{"input":"hello","text":{"format":{"type":"json_schema","schema":{"type":"string"}}}}',
        b'{"a":"\\ud83d\\ude00\\u00e9\\n\\t\\"","b":[1e10,-0.5,1E-3,null,true,false,{}],"c":{"d":[]'
        b"}}",
        b'{"steering":{"name":"v","scale":2.5,"layers":[1,2]},"lora":"x","cache_prompt":false}',
        b"[" * 130 + b"]" * 130,
        b'{"a":1,"a":2,"b":{"c":1,"c":[2]}}',
        b'{"tokens":[1,2,-3],"value":12.5e3,"temperature":"x"}',
    ]
    # Ollama's /api/chat, /api/generate and /api/embed bodies (row 1-41): the
    # e2e test's and the dialect test's.
    seeds += [
        b'{"model":"m","messages":[{"role":"user","content":"hi"}],'
        b'"options":{"temperature":0,"seed":42,"num_predict":24,"num_ctx":2048}}',
        b'{"model":"m","prompt":"The capital of France is","raw":true,"stream":false,'
        b'"options":{"temperature":0,"num_predict":4}}',
        b'{"model":"m","stream":false,"format":"json","options":{"temperature":0,'
        b'"num_predict":64},"messages":[{"role":"user","content":"Give a JSON object"}]}',
        b'{"model":"m","prompt":"hi","images":["aGk="],"suffix":"x","keep_alive":"5m"}',
        b'{"model":"m","messages":[{"role":"assistant","content":"","tool_calls":[{"function"'
        b':{"name":"w","arguments":{"city":"Paris"}}}]},{"role":"tool","content":"sunny"}],'
        b'"tools":[{"type":"function","function":{"name":"w","parameters":{}}}],"think":false,'
        b'"format":{"type":"object"}}',
        b'{"model":"m","input":["a","b"],"dimensions":8,"truncate":true}',
    ]
    seeds += c_strings("tests/test_api_dialect.c", "dialect_ollama_to_chat")
    return seeds


# ── Grammars ─────────────────────────────────────────────────────────────


def gbnf_seeds():
    seeds = [s for s in c_all_strings("tests/test_gbnf.c") if s.startswith(b"root ::=")]
    walk = b"\0" + bytes(range(32, 127))
    return [s + walk for s in seeds[:30]] + seeds[:8]


def regex_seeds():
    pats = c_strings("tests/test_regex_gbnf.c", "check")
    lines = (
        open(os.path.join(ROOT, "tests/assets/regex_lang/fullmatch.txt"), "rb").read().splitlines()
    )
    pats += [ln.split(b"\t")[-1] for ln in lines[:200:10] if b"\t" in ln]
    walk = b"\0" + b"abc123-_.@XYZ"
    seeds = [b"\0" + p + walk for p in pats[:28]]
    seeds += [b"\1" + b'["yes","no","maybe"]' + walk, b"\1" + b'["\\u00e9", "a\\"b"]']
    return seeds


def schema_seeds():
    seeds = c_strings("tests/test_json_schema.c", "check_schema")
    walk = b"\0" + b'{"name":"a","age":3,"tags":["x"]}'
    return [s + walk for s in seeds[:30]] + seeds[:6]


# ── Templates ────────────────────────────────────────────────────────────


def template_seeds():
    files = sorted(glob.glob(os.path.join(ROOT, "tests/assets/chat_templates/*.jinja")))
    sized = sorted(files, key=os.path.getsize)
    pick = sized[:20] + sized[-6:]
    seeds = [open(f, "rb").read() for f in pick]
    seeds += [
        b"{% for i in range(100000) %}{% for j in range(100000) %}x{% endfor %}{% endfor %}",
        b"{% set ns = namespace(a=[]) %}{% for m in messages %}{% set ns.a = ns.a + [m] %}{% endfor"
        b" %}"
        b"{{ ns.a | tojson }}",
        b"{% macro f(n) %}{{ f(n + 1) }}{% endmacro %}{{ f(0) }}",
        b"{{ 'a' * 1000000000 }}{{ (messages | map(attribute='content') | join('x')) * 99 }}",
        b"{{ raise_exception('no system role') }}",
        b"{{ strftime_now('%Y-%m-%d') }}{{ bos_token }}{{ tools[0].function.name | upper }}",
    ]
    return seeds


def messages_seeds():
    base = json_seeds()[:3]
    # byte 0 picks the template (fuzz_messages.c's TEMPLATE_FILES, 18 of them)
    return [bytes([i]) + base[i % len(base)] for i in range(18)] + [b"\5" + json_seeds()[6]]


# ── Tool calls ───────────────────────────────────────────────────────────


def tool_call_seeds():
    """One reply per ToolFormat (TOOL_FMT_HERMES = 1 ... TOOL_FMT_PHI4): the
    first literal reply each format's check_all_steps() case in
    tests/test_tool_calls.c parses, with text before and after."""
    hdr = open(os.path.join(ROOT, "include/api/tool_calls.h"), encoding="utf-8").read()
    enum = hdr[hdr.index("TOOL_FMT_HERMES = 1") : hdr.index("} ToolFormat;")]
    names = re.findall(r"TOOL_FMT_[A-Z0-9_]+", enum)
    text = open(os.path.join(ROOT, "tests/test_tool_calls.c"), encoding="utf-8").read()
    # Formats whose test cases name their reply through a constant.
    known = {
        "TOOL_FMT_HARMONY": b"<|channel|>analysis<|message|>Think.<|end|><|start|>assistant"
        b"<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>"
        b'{"location":"Paris"}<|call|>',
        "TOOL_FMT_KIMI": b"<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0"
        b'<|tool_call_argument_begin|>{"location":"Paris"}<|tool_call_end|>'
        b"<|tool_calls_section_end|>",
        "TOOL_FMT_GLM": b"<tool_call>get_weather\n<arg_key>location</arg_key>\n"
        b"<arg_value>Paris</arg_value>\n<arg_key>metric</arg_key><arg_value>true</arg_value>"
        b"</tool_call>",
    }
    seeds = []
    for k, name in enumerate(names):
        m = re.search(r"check_all_steps\(\s*%s,\s*((?:\"(?:[^\"\\\n]|\\.)*\"\s*)+)," % name, text)
        if m:
            lits = re.findall(r"\"((?:[^\"\\\n]|\\.)*)\"", m.group(1))
            reply = b"".join(c_literal(x) for x in lits)
        else:
            reply = known.get(name, b"")
        if not reply:
            continue
        # byte 0: the format; byte 1: piece size (low 4 bits), keep (16), calls off (32)
        seeds.append(bytes([k, 3]) + b"<think>plan</think>Sure. " + reply + b" Done.")
        seeds.append(bytes([k, 0x10]) + reply)
    return seeds


# ── Pre-tokenizer ────────────────────────────────────────────────────────


def pretok_seeds():
    texts = [
        "Hello, world! It's 2026-12-10, 12345 apples.\n\n\tdon't  STOP",
        "日本語のテキストと한국어 and Ελληνικά, العربية 123",
        "  leading spaces\r\n\r\ntrailing  ",
        "<|im_start|>user\nhi<|im_end|><think>x</think>",
        "emoji 😀👍🏽 and combining e\u0301 \u00e9",
    ]
    raw = [t.encode("utf-8") for t in texts]
    raw += [b"\xff\xfe\xc3\x28\xa0\xa1\xe2\x28\xa1\xf0\x90\x28\xbc\xed\xa0\x80 overlong \xc0\xaf"]
    seeds = []
    for i, t in enumerate(raw):
        for k in range(3):
            seeds.append(bytes([(i * 3 + k) % 13, (i + k * 4) % 11]) + t)
    return seeds


def main():
    os.chdir(ROOT)
    write("gguf", gguf_seeds())
    write("http", http_seeds())
    write("json", json_seeds())
    write("gbnf", gbnf_seeds())
    write("regex", regex_seeds())
    write("schema", schema_seeds())
    write("template", template_seeds())
    write("messages", messages_seeds())
    write("tool_calls", tool_call_seeds())
    write("pretokenize", pretok_seeds())
    return 0


if __name__ == "__main__":
    sys.exit(main())
