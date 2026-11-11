# Chat template corpus

The `*.jinja` files are llama.cpp's reference chat templates, copied unchanged from
`models/templates/` of llama.cpp at commit `7d7f0287530bc8981690f361d8c1627dbae1c99a`
(https://github.com/ggml-org/llama.cpp). llama.cpp is MIT licensed:

    MIT License

    Copyright (c) 2023-2026 The ggml authors

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

Each template was written by its model's authors and published with the model; llama.cpp
collected them (see its `models/templates/README.md`).

`expected/<name>.<variant>.txt` is what Jinja2 3.1.6 renders, configured as Hugging Face
transformers renders chat templates, for the conversations in
`tests/test_chat_template_corpus.c` (`basic`: system/user/assistant/user; `tools`: a tool
definition, a tool call and its result). Regenerate with
`python3 tools/chat_template_reference.py tests/assets/chat_templates` (needs `jinja2`). A
template that raises under Jinja2 for a conversation has no file for it:

- `IFM-K2-Horizon`: requires a thinking field on every assistant message.
- `fireworks-ai-llama-3-firefunction-v2`: requires a `functions` variable.
- `google-translategemma-4b-it`: requires structured translation content.
- `google-gemma-2-2b-it` (tools only): roles must alternate; a tool turn breaks that.
- `llama-cpp-deepseek-r1` (tools only): `map(...)|tojson` fails in Jinja2 (generator).
- `meetkai-functionary-medium-v3.2` (tools only): adds a string to object arguments.
