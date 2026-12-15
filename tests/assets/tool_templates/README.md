# Tool-call templates

Chat templates of tool-calling model families that llama.cpp's corpus
(`tests/assets/chat_templates`) does not hold, for `tests/test_tool_calls.c` and
`tests/test_tool_replay.c`. Each is copied unchanged from the model's own repository.

- `Qwen4-35B-A3B.jinja`: `tokenizer-compat/chat_template.jinja` of
  https://huggingface.co/Qwen/Qwen4-35B-A3B at revision
  `c93e56b88723044caa5fb44d752795e41f7a0cc8`, Apache-2.0 (Copyright the Qwen team,
  Alibaba Cloud; http://www.apache.org/licenses/LICENSE-2.0).
- `LFM2-1.2B.jinja`: `chat_template.jinja` of https://huggingface.co/LiquidAI/LFM2-1.2B at
  revision `40f3da0d0164913923aee9462c23077868b816a3`, LFM Open License v1.0 (Copyright Liquid
  AI; https://huggingface.co/LiquidAI/LFM2-1.2B/blob/main/LICENSE).
- `Llama-4-Scout-17B-16E-Instruct.jinja`: `chat_template.jinja` of
  https://huggingface.co/unsloth/Llama-4-Scout-17B-16E-Instruct (Meta's template, mirrored) at
  revision `afd8e498c87bda51c7ea8ec68ea2f7c066e6340b`, Llama 4 Community License (Copyright Meta
  Platforms, Inc.; https://www.llama.com/llama4/license/).
- `Phi-4-mini-instruct.jinja`: the `chat_template` of `tokenizer_config.json` in
  https://huggingface.co/microsoft/Phi-4-mini-instruct at revision
  `cfbefacb99257ffa30c83adab238a50856ac3083`, MIT (Copyright Microsoft Corporation;
  https://huggingface.co/microsoft/Phi-4-mini-instruct/blob/main/LICENSE). The same text as the
  `tokenizer.chat_template` of bartowski's microsoft_Phi-4-mini-instruct-Q4_K_M.gguf.
- `Inkling-2-Mini.jinja`: `chat_template.jinja` of https://huggingface.co/thinkingmachines/Inkling-2-Mini
  at revision `5703cc202c340ac1bfcaa761345d5fd4cfc1d21c`, Apache-2.0 (Copyright Thinking Machines
  Lab; http://www.apache.org/licenses/LICENSE-2.0). The same text as the `tokenizer.chat_template`
  of ggml-org's Inkling-2-Mini-IQ4_NL.gguf.
