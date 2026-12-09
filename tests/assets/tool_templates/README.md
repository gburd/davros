# Tool-call templates

Chat templates of tool-calling model families that llama.cpp's corpus
(`tests/assets/chat_templates`) does not hold, for `tests/test_tool_calls.c` and
`tests/test_tool_replay.c`. Each is copied unchanged from the model's own repository.

- `Qwen4-35B-A3B.jinja`: `tokenizer-compat/chat_template.jinja` of
  https://huggingface.co/Qwen/Qwen4-35B-A3B at revision
  `c93e56b88723044caa5fb44d752795e41f7a0cc8`, Apache-2.0 (Copyright the Qwen team,
  Alibaba Cloud; http://www.apache.org/licenses/LICENSE-2.0).
