# tests/fuzz: fuzz harnesses for the untrusted-input parsers

Each `fuzz_<target>.c` here drives one parser through the same entry point
the server or the loader calls, so a finding is a bug in the code that
runs, not in a copy of it. Every harness builds two ways:

- `make fuzz CC=clang` builds `build/fuzz/fuzz_<target>`, a libFuzzer
  binary with ASan and UBSan, every library object instrumented for
  coverage. It needs clang with libFuzzer (`libclang_rt.fuzzer`; FreeBSD's
  base clang and Fedora's clang ship it).
- `make test` (gcc or clang) builds `build/tests/fuzz/fuzz_<target>`, a
  replay binary: a `main()` (fuzz_main.h) that runs every file of
  `corpus/<target>/` once under ASan and UBSan, and fails when one takes
  over 10 s of CPU (a campaign's `-timeout=10`). This is the regression
  test once a campaign is over: each crash a campaign finds is minimized
  into the corpus as `crash-<what>`, beside its fix.

| target | entry point | input |
|---|---|---|
| gguf | `load_gguf_model()`, `tokenizer_load_from_gguf()`, `gguf_read_header()` | a model file; the replay also cuts the seeds short through their heads and data |
| http | `http_head_length()`, `http_parse()` (api/http_request.h), as `read_request()` frames a connection | byte 0 picks the read sizes; the rest is what a client sends |
| json | `chat_request_parse()`, `json_value_parse()`, the json_fields readers, the /v1/messages, /v1/responses and Ollama (/api/chat, /api/generate, /api/embed) translations | a request body |
| template | `chat_template_apply_at()`, `chat_template_render()` | a request's `chat_template` text |
| messages | `tools_normalize()`, `tool_messages_json()`, `tool_grammar()`, `chat_template_render()` on 18 real templates | byte 0 picks the template; the rest is a chat body |
| gbnf | `grammar_ref_from_gbnf()` and a constrained walk | grammar text, NUL, walk bytes |
| regex | `grammar_ref_from_regex()`, `grammar_ref_from_choices()` | byte 0 picks which; pattern, NUL, walk bytes |
| schema | `grammar_ref_from_schema()` | schema text, NUL, walk bytes |
| tool_calls | `ToolStream` in every `ToolFormat`, `ReasonSplit` | byte 0 the format, byte 1 the piece size and flags; the rest is a reply |
| pretokenize | `pretokenize()`, `tokenizer_encode()` of GGUF-loaded vocabularies | byte 0 the pre-tokenizer, byte 1 the vocabulary; the rest is text |

Besides ASan and UBSan, the harnesses check what the parser promises: the
HTTP framing must not depend on how the bytes were split across reads, a
JSON dump must parse back to itself, a token mask must agree with the
grammar state, a tool-call reply must parse the same whole and in pieces
with JSON arguments, and pre-tokenizer fragments must cover the input
along code point boundaries.

## Running a campaign

```sh
make fuzz CC=clang
mkdir -p /scratch/$USER/fuzz/json
./build/fuzz/fuzz_json -dict=tests/fuzz/dict/json.dict -max_total_time=3600 \
    -timeout=10 -rss_limit_mb=2048 -fork=4 \
    -artifact_prefix=/scratch/$USER/fuzz/ /scratch/$USER/fuzz/json tests/fuzz/corpus/json
```

Run from the repository root (the messages harness reads its templates
from tests/assets). The first directory is the working corpus libFuzzer
grows; the committed corpus stays small (a few dozen seeds per target).
A crash, a hang over 10 s or an allocation over 2 GB leaves an artifact;
minimize it with `-minimize_crash=1 -runs=10000 <artifact>`, fix the
cause, and add the minimized input as `corpus/<target>/crash-<what>`.

## The seed corpus

`python3 tests/fuzz/make_corpus.py` rewrites every `seed-*` file from the
repository's own tests and assets (the literals test_gbnf.c,
test_regex_gbnf.c and test_json_schema.c compile, the chat templates of
tests/assets, GGUF files built the way test_fit.c builds them). It never
touches the `crash-*` reproducers.
