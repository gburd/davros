# Changelog

All notable changes to davros are documented in this file. davros is a fork of Project Zero;
releases 0.1.0 and 0.2.0 below were published as Project Zero.

The format is based on [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/), and this
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html). While the major
version is 0, a minor bump (0.x.0) may carry breaking changes; they are always listed under
**Changed**, **Deprecated** or **Removed**.

Every user-facing change adds a line under **[Unreleased]** in the same commit; at release time the
section becomes the version's entry and is published as its release notes. Writing rules:
[`docs/ai/changelog-guidance.md`](docs/ai/changelog-guidance.md); release steps:
[`docs/RELEASING.md`](docs/RELEASING.md).

## [Unreleased]

### Changed

- With `--parallel N`, the requests' KV caches share one pool of 16-position blocks, sized by the KV budget (`--kv-ram-fraction` of free RAM, at most N whole contexts), instead of each request slot keeping a whole context of its own. A request takes blocks as its text grows and gives them back when it ends; the output is the same. Qwen3 models, `--kv-offload` and `--gpu-layers` splits keep one cache per slot.
- With `--parallel N`, a prompt reuses the KV of every full 16-token block it shares with any earlier request, whichever slot ran that request and even while that slot serves another one (`usage.prompt_tokens_details.cached_tokens` counts them): blocks are found by a hash of the whole prefix up to them and kept after their request ends until the pool needs the room, oldest first. Before, a prompt could reuse only what its own slot still held. The `--prompt-cache-mb` snapshots now apply only when requests run one at a time.
- With `--parallel N`, a request starts as soon as the KV pool has room for its prompt instead of waiting until its prompt plus `max_tokens` fit. When a running request then needs a block and none is free, the most recently started request not yet scheduled for that step gives its blocks back (decode is scheduled before prompts, so a request still reading a long prompt can be the one), waits ahead of new requests, and is recomputed when it resumes (from its cached blocks where they survive); its output is the same as if it had never been interrupted. `/metrics` reports `davros_preemptions_total`.
- `--max-batched-tokens N` is a new name for `--parallel-batch N` (tokens per batched pass, default 128; the old name still works), and `--max-seqs N` caps how many requests one pass serves, oldest first (default 0: all). Both can be saved from Settings → Server defaults and `davros config`; `GET /v1/config` reports `max_seqs` and the KV block size (`kv_block_tokens`) under `features.parallel`.
- Qwen3 models (dense Qwen3, whose attention normalizes each query and key head) and Mixtral and other llama-style models with routed experts serve `--parallel N` requests together in batched steps instead of one at a time, and their prompts are processed in batches of up to 128 tokens in the CLI and the server too. A batched step runs each expert once for all the requests and prompt tokens that picked it, instead of once per token. Each request's text is the same as when it runs alone (checked with 8 concurrent greedy requests on Qwen3-0.6B Q8_0, TinyMixtral-4x248M Q8_0 and stories15M_MOE; Qwen3-30B-A3B Q4_K_M with 4). DeepSeek-V2 (MLA attention), Qwen3.5 and Mamba models still run one request at a time.
- Single-request decode of Qwen3 models is faster too: their attention heads run in parallel on long contexts and Q8_0 query, key and value projections run as one pass over the threads (Qwen3-0.6B Q8_0 on 16 threads after a 500-token prompt: 57 to 149 tokens/s; 8 threads, short prompt: 92 to 100).

- JSON mode (`--json`, `response_format: {"type": "json_object"}`) chooses the allowed tokens by walking the vocabulary as a byte trie, skipping every token that starts with a rejected byte, and keeps the last few results by grammar state, instead of decoding and checking every token at every step. On EC2 c7i.8xlarge with 8 threads, Qwen3-0.6B Q8_0 (151 936 tokens) decodes JSON at 74-75 tokens/s instead of 39-44 (75 without JSON mode); a mask step on SmolLM2's 49 152 tokens takes 5-10 µs for a state seen before and 10-80 µs (1.5 ms inside a string) for a new one, instead of 1.6-2.2 ms. The output is unchanged.

- With `--device vulkan`, the GPU gets a device thread of its own (`gpu0`) next to the CPU's (`cpu0`): GPU steps no longer queue behind CPU work on one thread. `/metrics` reports `davros_device_busy_seconds_total`, `davros_device_jobs_total` and `davros_device_idle_with_work_seconds_total` per device thread (`device="cpu0"` always, `device="gpu0"` with a GPU); before, one series was labelled `gpu0` or `cpu0`.

- The Vulkan backend is now a separate file, `davros-vulkan.so`, next to the `davros` binary (built by `make VULKAN=1` or CMake `-DDAVROS_VULKAN=ON`). `davros` itself no longer links the Vulkan loader, so the same binary runs on a machine without one; `--device vulkan` and `--list-devices` load the module from the binary's directory or from the directories in `DAVROS_BACKEND_PATH` (absolute paths; relative entries are ignored), skip a copy that does not load and try the next, and say so when none does (naming the Vulkan loader when that is what is missing). Copy `davros-vulkan.so` along with `davros` when you install a Vulkan build: a module from another davros build is refused, with a message naming both versions (or the data structure whose size differs). `install.sh` installs the modules a release ships and, on an update, removes those the new release does not ship; `--uninstall` removes them too.

- With `--device vulkan`, decoding many requests at once is faster on Q8_0 models: the GPU reads each layer's 8-bit activations once per batch instead of once per weight row, and keeps the KV cache in F16 instead of F32, so attention reads half the bytes (`DAVROS_VK_KV=f32` keeps F32). On an RTX 3070 Ti laptop GPU with SmolLM2-1.7B Q8_0 at a 512-token context, a decode step for 16 requests takes 18.5 ms instead of 36.3 (one request: 8.9 instead of 9.3); at 2048 tokens, 4 requests take 15.0 ms instead of 21.7, and 8 requests now fit in its 8 GB (`--parallel 8 --ctx-size 2048` keeps 2048 tokens per request instead of being cut to 1024). On the laptop's Iris Xe, 16 requests take 133 ms instead of 314 (one: 42 instead of 57). Serving 16 concurrent requests (`--parallel 16`, 128 tokens each) on the RTX goes from about 700 to 1410 output tokens/s; one request is unchanged at 145. A request's output does not depend on how many others share its step as long as the step holds at most 16 rows (decoding requests and prompt tokens together) and attention is per head (the default, `--gpu-attention head`); larger steps, `--gpu-attention gqa` and F16 weights do not give that guarantee.

- Models whose output layer is a Q8_0 table (including a Q8_0 token embedding the output layer reuses, as SmolLM2's does) run that layer in Q8_0 on the CPU and the GPU, instead of a BF16 copy twice its size: the copy is no longer built, which saves 170 MB of RAM and 100 MB of GPU memory on SmolLM2-1.7B. Q8_0 attention and gate/up projections each run as one pass over the thread pool instead of three and two. Single-request decode of SmolLM2-1.7B Q8_0 on 16 threads goes from 56.8 to 60.1 tokens/s; wikitext-2 perplexity moves from 10.791 to 10.801, the same 8-bit rounding the other layers already used.

- With `--device vulkan` the GPU waits about half as long between decode steps: each step's 400 GPU commands are recorded once per batch shape and then replayed, instead of being recorded again on every step (`DAVROS_VK_CMD_CACHE=0` turns that off), the sampler reads the logits where the GPU left them instead of copying them out first, and greedy sampling scans the vocabulary about twice as fast. On an RTX 3070 Ti laptop GPU serving SmolLM2-1.7B Q8_0, the gap went from 0.95 to 0.5 ms at one request and from 1.6 to 0.8 ms at eight, and the GPU is busy 94% of the time instead of 89%; output speed rises by 3 to 10% (the laptop's clocks move more than that between runs).

- Prompt processing and batched decode on Q8_0 models use Intel AMX on CPUs that have it (Sapphire Rapids and later Xeons, Linux): a 561-token prompt on SmolLM2-1.7B Q8_0 with 16 threads (EC2 c7i.8xlarge) goes from 2.10 s to 1.01 s (268 to 553 tokens/s). `DAVROS_AMX=0` turns it off. Single-request decode is a little faster too (54.1 to 55.9 tokens/s), from a Q8_0 kernel that works on four weight rows at a time. Output is unchanged, and still the same whichever kernel or batch computes a token.

- `--rpc-worker` runs on libxtc: a coordinator that goes silent for `--client-timeout` seconds is dropped and the worker serves the next one (before, a stuck coordinator held the worker until it was restarted); a second coordinator while one is served is refused at once with "Busy serving another client" and exits 1 (before, it waited in the kernel's backlog); SIGINT/SIGTERM stop the worker cleanly with exit 0. Decode speed through a worker is unchanged.

- An interactive CLI run checks for updates with the same libxtc service as the server (the `update` server, on a small app of its own), instead of a thread per check. What it prints is unchanged: one notice after the output when an update is known, and a check still waiting on the network when the run ends is not waited for.

- The compute thread now takes its work from libxtc and hands each finished step back to the server's event loop as a libxtc process, instead of a mutex and condition variable and a retry loop that slept on the compute thread when the scheduler was busy. The compute thread starts its next step without waiting for the scheduler to read the last one. Serving SmolLM2-1.7B Q8_0 on an RTX 3070 Ti, four concurrent requests go from about 335 to 357 tokens/s; on the CPU throughput is unchanged.

- With `--device vulkan`, decode steps of up to 16 sequences on Q8_0 models round activations to 8 bits and use the GPU's integer dot products where the driver reports them as fast (NVIDIA, Intel, AMD), as llama.cpp does and as davros's CPU path already did. On an RTX 3070 Ti serving SmolLM2-1.7B Q8_0, output speed goes from about 101 to 113 tokens/s for one request and from 197 to 343 for four; wikitext-2 perplexity moves from 10.785 to 10.796. `DAVROS_VK_IDOT=0` turns it off.

- The server's pool for side work (prompt preparation, tokenization, file writes) now starts with one thread per CPU and grows under load, instead of a fixed four threads, so many requests arriving together no longer wait behind four preparations.

- With `--device vulkan` on Linux, the wait for each GPU step no longer holds the compute thread: a small server process (shown as `gpu-fence` in `/debug/procs`) waits for the step on the GPU's completion fence through libxtc, and `/metrics` counts these waits in `davros_gpu_fence_waits_total`. `DAVROS_VK_NO_FENCE_FD=1` goes back to waiting on the compute thread. `--list-devices` and `/v1/config` (`features.accel`) also list the kernel's GPU and NPU device nodes. Decode speed is unchanged (RTX 3070 Ti, SmolLM2-1.7B: 108.9 vs 106.8 tokens/s for one request, 196.7 vs 198.1 for four).

- Top-p sampling sorts only the tokens that can be in the nucleus instead of every candidate: 2.5 to 0.34 ms per token on a 49k vocabulary and 8.0 to 1.0 ms on 152k, at the default temperature 0.7 and top_p 0.9. The sampled token is the same for the same seed. Ties between equally likely tokens now go to the lower token id on every platform (before, it depended on the C library's sort).

- **Breaking:** Rename the project to davros. The binary is `davros` (was `pz`), `davros --version` prints `davros <version>`, and release downloads are `davros-<version>-<target>.tar.gz`. Update scripts that call `pz`.
- **Breaking:** Rename environment variables from `PZ_*` to `DAVROS_*` (for example `DAVROS_THREADS`, `DAVROS_CONFIG`, `DAVROS_NO_UPDATE_CHECK`) and `PROJECT_ZERO_AGENT_AUTO_APPROVE` to `DAVROS_AGENT_AUTO_APPROVE`; the old names are ignored.
- **Breaking:** Move settings, caches and downloaded models to `davros` directories: `~/.config/davros/config.toml`, `~/.cache/davros/`, `~/.local/share/davros/models`, `~/.davros/calibration.bin`. Copy `~/.config/project-zero/config.toml` to keep saved settings; the first run re-measures memory bandwidth and re-calibrates.
- **Breaking:** Rename the `/metrics` series from `project_zero_*` to `davros_*`, the `/v1/models` `owned_by` value and the default `--ui-title` to `davros`. The web UI's saved settings (browser storage) start fresh.
- **Breaking:** The calibration cache and the `--rpc-worker` wire format carry davros magic numbers (`DVCA`, `DVT1`); a cache written by Project Zero is ignored (davros re-calibrates once), and Project Zero and davros processes cannot be mixed in one `--remote-layers` pipeline.
- **Breaking:** Answer `400` (`type: invalid_request_error`, `code: unsupported_parameter`, `param` naming the field) to chat requests that set a field davros does not support yet: `n` > 1, `logprobs`, `top_logprobs`, `tools`/`functions`, `tool_choice` other than `none`/`auto`, `logit_bias`, or a `response_format` other than `text`/`json_object`. Before, these were ignored; `json_schema` in particular returned free text. Unknown fields are still ignored, and `stream_options: {"include_usage": true}` is accepted.
- Batched decode and prefill on Q8_0 models are faster: the multi-token Q8_0 matrix multiply works on 4 weight rows by 4 tokens at a time. SmolLM2-1.7B Q8_0 with 16 concurrent requests: 107 to 160 output tok/s; a 460-word prompt: 5.3 s to 3.6 s (werk, 24 threads). Output is bit-identical.
- Rotary position embedding computes each token's rotation angles once instead of once per head: batched decode on SmolLM2-1.7B Q8_0 with 16 concurrent requests 165 to 180 output tok/s. Output is bit-identical.
- Check for updates against the Codeberg releases of `gregburd/davros` (`--update-api` default `https://codeberg.org/api/v1`); `--update-api https://api.github.com` still works for GitHub-hosted forks.
- `install.sh` installs from `codeberg.org/gregburd/davros` releases; `DAVROS_INSTALL_WEB` sets another forge.
- Build with the libxtc concurrency runtime (git submodule `third_party/libxtc`, statically linked; clone with `--recurse-submodules` or run `git submodule update --init third_party/libxtc`). `davros --version` prints its version.
- Run the server on libxtc: each connection is served on its own lightweight process instead of an OS thread, and one supervised scheduler admits, queues and cancels requests. Responses are unchanged. A client that disconnects while its request waits in the queue now leaves the queue at once.
- Run Q8_0, Q5_0 and Q5_1 weights of dense GGUF models (Llama, Qwen2/3, SmolLM2, ...) on the integer kernels without expanding them to F32: SmolLM2-135M Q8_0 runs at 272 tok/s instead of 140 (8 threads, `--max-tokens 128`) and uses 308 MiB instead of 696. Greedy output can differ after a few dozen tokens, since activations are now quantized to 8 bits as in llama.cpp.
- Encode prompts 5–30× faster with byte-level BPE vocabularies, with the same token ids: 100 KB of text takes 9.5 ms instead of 54 ms with SmolLM2, 5.7 ms instead of 176 ms with Llama 3 and 10 ms instead of 193 ms with Qwen2 (one core, Xeon 8375C). Loading the tokenizer is about 30 % faster.
- Log a warning when a model's `tokenizer.ggml.pre` pre-tokenizer or `tokenizer.ggml.model` tokenizer is one davros does not implement, naming it; such models still load, with the `default` pre-tokenizer or SentencePiece encoding.
- Label the web UI's per-reply usage line in tokens ("7 reply tokens · 37 prompt tokens" instead of "7 tokens · 37 prompt"); hovering it explains that the prompt count includes the chat template and any system message.
- Render chat templates the way Hugging Face transformers does (Jinja2 with `trim_blocks` and `lstrip_blocks`): a newline after a `{% ... %}` tag and the indentation before it are no longer copied into the prompt. All 72 of llama.cpp's reference templates that Jinja2 renders now give byte-identical prompts (was 19 of 75). SmolLM2's prompt is unchanged.
- `raise_exception()` in a chat template now fails the render (HTTP 400 in the server) instead of being ignored. When a template rejects a system message, the system text is merged into the first user turn and the template is rendered again, as llama.cpp does.
- The `--max-connections` cap is enforced by libxtc's resource accountant (`XTC_RES_FDS` on every server socket, `xtc_net_accept` defers at the cap) instead of a counter of davros's own; `davros_loop_stalls_total` is libxtc's `xtc_loop_stall_count`.
- The server's event loop uses libxtc scheduling classes: token streaming and the scheduler get 4 shares and a 1 ms latency bound, requests being read and parsed 2, the listener 1 (`/debug/loops` lists them with their run counts). Measured with 16 streams beside 200 clients uploading 200 KB bodies, inter-token latency p99 was unchanged (66 vs 72 ms over 3 rounds, within noise): the loop is not the bottleneck at that load.

### Removed

- Remove the `adaptive_ai_engine` alias (deprecated in 0.2.0).

### Added

- `tools` and `tool_choice` (`none`, `auto`, `required`, a named function) on `/v1/chat/completions`, with the legacy `functions` and `function_call` and `parallel_tool_calls`. The tools are given to the model's chat template; the calls it writes come back in `choices[].message.tool_calls` (streamed as `delta.tool_calls`, one call per chunk) with `finish_reason: "tool_calls"`, for the formats of Qwen2.5 and Qwen3 (`<tool_call>`), Llama 3.1 and later (JSON and `<|python_tag|>`) and Mistral and Mixtral (`[TOOL_CALLS]`). With `required` or a named function the reply is constrained to a call whose arguments match the tool's `parameters` schema. Assistant messages with `tool_calls` and `role: "tool"` messages in the history render through the template. Checked with the openai Python client against Qwen3-0.6B and Llama-3.2-1B-Instruct. `GET /v1/config` lists `tools` under features.

- `response_format: {"type": "json_schema", "json_schema": {"name", "schema", "strict"}}` on `/v1/chat/completions` and `/v1/completions`: the output is constrained to the schema, as llama.cpp's server does (type, properties, required, additionalProperties, items, minItems/maxItems, enum, const, anyOf/oneOf, minLength/maxLength, the date, time, date-time and uuid formats, and `$ref` to `$defs`). A schema keyword outside that set is answered 400 naming it, instead of the 400 every json_schema request got before. A schema whose grammar passes a limit during generation (too much work for one token, too many states) is answered 400 with `param: response_format` (`tools` for a tool-call grammar) and the limit's name; a stream that already started ends with an error event carrying the same, then `[DONE]`. `GET /v1/config` lists `json_schema` under features.

- Mixtral and other Mixtral-architecture GGUFs (`llama` files with `expert_count` and stacked `ffn_*_exps` expert tensors) load and run on the CPU: every layer routes each token to its top experts (softmax, the chosen weights renormalized to sum to 1, as llama.cpp does). Mixtral-8x7B-Instruct Q4_K_M answers the golden prompt, and its wikitext-2 perplexity matches llama.cpp's. Such a file that also has shared experts, expert groups, expert selection biases, fused gate+up expert tensors, a gating function other than softmax, or one tensor per expert (older conversions) is refused with a message naming the part. F16 expert weights have no fused kernel and are much slower than Q8_0 or Q4_K experts.

- `--placement auto|data|layers|single` (with `--device vulkan`, default `auto`): for a model that fits on the GPU (with the context per request cut as far as 256 positions, as without `--placement`), `auto` measures a decode step on the GPU and on the CPU, alone and both at once, and serves on the faster device alone, or on both when each serving its own requests gives more than 10% over the faster one alone (with `--gpu-layers all` the GPU always keeps the model); a GPU slower than the CPU beside it (a GTX 1050 Ti on the NVK driver, llvmpipe) leaves the model on the CPU. The CPU's side of that probe uses a copy with one 64-position slot, not `--parallel` slots of KV. A model that does not fit is split by layers, as many on the GPU as its memory holds with the KV of `--parallel` requests and the split point chosen from each device's measured time per layer at up to three step sizes (1, 4 and 16 rows, those up to `--parallel`), for `--parallel` requests at once: a GPU slower than the CPU per layer only at many rows keeps more layers when `--parallel` is small. The server prints the probe numbers and the choice (`[placement]` lines; when a probe step fails it warns and serves on the GPU alone), and `/v1/config` shows it as `features.placement` (`mode`, `gpu_layers`, `devices`). `data` loads the whole model on the CPU and on the GPU, and each serves its own requests; a new request goes to the device where one more request adds the most tokens per second, or, when the two gain about the same and neither would be woken from idle, to the one that holds its prompt's prefix in its cache. `layers` runs a `--gpu-layers` split as a two-group pipeline; `single` runs the GPU alone, or the split's parts one after the other. `/metrics` counts each device's requests as `davros_placement_requests_total{device="cpu0"|"gpu0"}`.

- `/v1/completions` takes token-id prompts (`[1, 2, 3]`) and several prompts in one request (`["a", "b"]` or `[[1, 2], [3, 4]]`, at most 64 choices counting `n`), and `echo`: the reply starts with the prompt (a token-id prompt longer than the context gets `400` naming `prompt`), and with `logprobs` each prompt token's log-probability comes too (the first is `null`); `"max_tokens": 0` with `echo` returns the prompt alone, which is how lm-eval-harness scores text. A request with `echo` and `logprobs` runs alone, not batched with `--parallel`. These used to get `400`.

- `n` on `/v1/chat/completions` and `/v1/completions`: up to `--max-n` choices (default 8) for one prompt, each with its own `index`, streamed chunks interleaved by index, usage counting every choice's tokens. With `"seed": s` choice i samples with seed s + i, so a repeat gives the same choices. With `--parallel` the choices run together in the batch; each still computes its own prompt (choices on different slots do not share prompt work yet). `n` above 1 used to get `400`.

- `logit_bias` (token id to a bias in -100..100, at most 300 entries), `min_tokens` (no end of generation or stop string before that many tokens) and `stop_token_ids` (end the reply on any of these token ids, like the end-of-sequence token) on `/v1/chat/completions` and `/v1/completions`. A token id outside the model's vocabulary, or `min_tokens` above `max_tokens`, gets `400` naming the field. `logit_bias` used to be refused with `400`.

- `logprobs` on `/v1/chat/completions` (`"logprobs": true` with `"top_logprobs": 0..20`) and on `/v1/completions` (`"logprobs": N`, 0..20), streamed and not, in OpenAI's response shapes. The values are log-probabilities under the model's raw output (before `logit_bias`, penalties and temperature), as vLLM reports them by default. Chat responses now also carry `created` and `model`. With logprobs on, SmolLM2-1.7B (Q8_0) serving `n` 4 for 96 tokens takes 1.3% longer than without (1.5% with `top_logprobs` 20), Llama-3.2-1B 9.5% (EC2 c7i.8xlarge, 16 threads).

- A `--remote-layers` coordinator survives a worker restart or a hung worker: when a worker drops the connection, or sends no reply within `--client-timeout` seconds (a hung process, or a host that lost power or the network), it reconnects for up to `--remote-retry-s` seconds (default 30, `0` stops at once as before), replays the tokens so far so the worker rebuilds its cache, and goes on; a greedy generation or `--perplexity` gives what it would have without the restart. The log says `reconnected ... replayed N positions`. Replaying costs one pass through the layers up to the worker's last, per token so far: 45 positions of SmolLM2-135M took 0.43 s on two threads (EC2 c7i.8xlarge). A worker that does not come back in time fails the run as before. Qwen3.5 models, runs that read an image, and runs that reached the end of the context are not replayed; they fail as before, with a message saying why. The setting is `remote-retry-s` in `davros config`, and `/v1/config` lists it for each node as `retry_s`.

- `--gpu-layers N` (with `--device vulkan`): the last N layers and the output layer run on the GPU and the earlier layers on the CPU, as llama.cpp's `-ngl`; `all` puts the whole model on the GPU (`--placement auto` never splits it then), `0` runs it on the CPU, and without the flag `--placement auto` decides. Use it when the model does not fit in GPU memory. The CPU layers' KV cache counts against `--kv-ram-fraction` as an all-CPU server's does: the context per request shrinks until it fits (the server prints a `[CPU] context per request` line), and the server refuses to start when not even 256 positions per request fit. `/v1/config` reports the count as `features.device.gpu_layers`, and `/metrics` each part's busy time as `davros_part_busy_seconds_total{device="cpu0",layers="0-17"}` and `{device="gpu0",layers="18-29"}`. By default (`--placement auto`) the two devices take turns on each step, unless the startup probe finds that running them at the same time pays from some number of requests on: then, from that many on, requests form two groups, and while the GPU runs one group's last layers the CPU runs the other group's first layers (`--placement layers` does that from 2 requests, `--placement single` never). Greedy replies are the same either way while each GPU step holds at most 16 rows.

- `tools/bench_serve.py` runs vLLM, SGLang and TensorRT-LLM too (`--server vllm:IMAGE`, `sglang:IMAGE`, `trtllm:IMAGE`, with `--hf-model` naming the Hugging Face checkpoint they load), each in Docker with the same slot count and context as the other servers. `docs/reports/serve-l4-2026-11-15.md` has the first results: on an NVIDIA L4 serving SmolLM2-1.7B, davros (Q8_0) gives 90 tokens/s to one request against 67 for the three CUDA engines (BF16), and 300 tokens/s to sixteen against their 590-607.

- `/metrics` shows how busy the server kept its device: `davros_device_busy_seconds_total` (time the compute thread ran steps), `davros_device_idle_with_work_seconds_total` and the `davros_device_idle_gap_seconds` histogram (time the device sat idle between steps while requests waited or ran), `davros_gpu_busy_seconds_total` and the `davros_gpu_step_gap_seconds` histogram (GPU time per command buffer and the GPU-clock gap between consecutive steps, with `--device vulkan`), and `davros_simd_pool_dispatch_seconds_total` / `davros_simd_pool_barrier_seconds_total` (CPU kernel time, and the part spent waiting for the slowest thread). `tools/bench_serve.py` reports these per level, plus GPU utilisation from `nvidia-smi` and the CPU cores each server used, measured the same way for every server.

- The server lets at most 48 request calls into its side-work pool at once (`DAVROS_POOL_WINDOW` changes it); more wait their turn, and one that waits over 10 s gets `503`. A burst of uploads or `/tokenize` calls no longer queues ahead of the update check and config saves. `/metrics` adds `davros_blocking_pool_calls_in_flight`, `davros_blocking_pool_calls_peak` and `davros_blocking_pool_window`.

- When the server aborts (an internal assertion, a heap-corruption check, an `abort()` in a driver), it now writes libxtc's crash dump to stderr before the core file: the signal, a backtrace with function names, and every scheduler loop and server process with what it was waiting on.

- Add `--gpu-attention head|gqa` (with `--device vulkan`; default `head`): `gqa` runs attention with one GPU workgroup per KV head, reading each key and value once for all the query heads that share it, and splits each request's context across workgroups so the GPU stays busy. On an RTX 3070 Ti with SmolLM2-135M it takes 1.6 ms per step against 4.8 for `head` at one request and a 2048-token context, and the same at 16 requests and 512 tokens; `/v1/config` reports the kernel in `features.device.attention`.

- `/metrics` reports `davros_request_buffer_bytes` and `davros_request_buffer_bytes_peak`: bytes of request buffers held by open connections (libxtc memory contexts, one per connection).

- Add `--device vulkan[:N]` (with `--server`, in builds made with `make VULKAN=1` or CMake `-DDAVROS_VULKAN=ON`): the model runs on a Vulkan GPU. Every request goes through the batched scheduler, with one KV cache per `--parallel` slot on the device; the context is shortened when the device cannot hold the KV cache for every slot. Dense attention models with F32, F16 or Q8_0 weights are supported (Llama, Qwen2, SmolLM and similar). On GPUs with cooperative matrices (`VK_KHR_cooperative_matrix`: NVIDIA RTX, recent AMD and Intel) batched steps run on the matrix units. On an RTX 3070 Ti Laptop GPU, SmolLM2-1.7B Q8_0 decodes 110 tokens/s for one request and 377 tokens/s for 16. `--list-devices` prints the Vulkan devices; `/v1/config` reports the device in `features.device`.

- The server drops its prompt-snapshot store (`--prompt-cache-mb`) when the host stalls on memory, through libxtc's Linux PSI listener; `/metrics` counts it in `davros_prompt_cache_pressure_drops_total`. Today the listener only starts for root: libxtc registers a system-wide trigger the kernel refuses to other users, and the server logs that it is unavailable.
- Add `--debug-endpoints` (off by default; behind `--api-key`): `GET /debug/procs` lists the server's libxtc procs (run state, what each waits on, mailbox depth, peak, drops; the engine and listener labelled), `/debug/loops` the scheduler loops, scheduling classes, I/O backend and CPU topology, `/debug/trace` the causal message trace (`xtc_trace`), `/debug/tail` the scheduler event ring as a dial9 trace, `/debug/dump` an `xtc_dump` with each proc's recent park sites.
- `/metrics`: `davros_connections_peak` and `davros_connections_deferred_total` (accepts deferred at `--max-connections`).
- The server's update checker runs as its own supervised libxtc service (labelled `update` in `/debug/procs`): `GET /v1/update` answers at once from its last result even while a check waits on the network, and a server that runs for days re-checks on its own at `--update-interval` instead of only when the web UI asks. If the checker crashes it is restarted with its last answer, after a pause that grows if it keeps crashing; a crashing checker or config writer never stops the server. While one restarts, `/v1/update` or `POST /v1/config/defaults` may answer `503`.
- The server writes libxtc's scheduler event ring as a dial9 trace (`xtc-tail-<pid>-<ns>.d9`) to `$DAVROS_STATE_DIR/traces` (default `~/.local/share/davros/traces`; mode 0600, the newest 8 kept) when it shuts down and before `--step-timeout` ends it with exit code 70, whenever recording is on (`--debug-endpoints`, or `XTC_TAIL_ENABLE=1` without it). `GET /debug/trace` also lists each libxtc process's recent park and resume sites.
- `/metrics` adds the latency of the device step (`davros_device_step_seconds_*`), of handing a step to the compute thread (`davros_device_handoff_seconds_*`) and of waiting for a blocking-pool thread (`davros_blocking_pool_wait_seconds_*`), each as `_p50`, `_p99` and `_max` gauges in seconds plus a `_samples_total` counter, from libxtc's per-CPU `xtc_hist`. The request and token counters are now libxtc `xtc_counter`s; their names and values are unchanged. `GET /debug/runtime` (with `--debug-endpoints`) lists the host settings libxtc's tuning advisor flags for a low-latency server, such as `vm.swappiness` above 10.
- Add `--client-timeout <s>` (default 30): the server closes a connection whose client sends nothing, or reads nothing of a reply, for that long. Before, an idle client held its connection forever.
- Add `--max-connections <N>` (default 256): client connections served at once; more wait in the listen backlog until one closes. Before, there was no limit.
- Add the `davros_connections` gauge to `/metrics`.
- Process the prompt in chunks of 128 tokens through the batched forward pass for one-at-a-time generation (the CLI, `--parallel 1`, best-of, tree search) on dense models: a 500-token prompt on SmolLM2-135M Q8_0 now takes 0.5 s instead of 3.1 s. Output is unchanged.
- Fix a request that could wait forever after the scheduler restarted: a request handed to the scheduler just before it crashed was lost with it. Requests now reach the scheduler through a queue that outlives a restart. Found by the new deterministic-simulation test.
- Keep serving when the scheduler crashes: the server restarts it, answers the requests that were generating with `503`, `Retry-After: 1` and an error of type `engine_restarted` with `"retryable": true` (an SSE error event for streams), and keeps queued requests in order. More than five crashes in a minute stop the server with exit code 1. A crash in the code that serves one connection now ends only that connection. `/metrics` counts restarts in `davros_engine_restarts_total`.
- Add `POST /v1/completions`: a text prompt is continued as it is, without the chat template, with the same sampling fields as chat requests; responses use the OpenAI `text_completion` shape, streamed or not; a stream carries the usage on its last chunk, or with `stream_options.include_usage` in a chunk of its own with no choices (on chat streams too). `vllm bench serve --backend openai` runs against it.
- Add `POST /tokenize` and `POST /detokenize` in vLLM's shapes (`{prompt, add_special_tokens, return_token_strs}` → `{count, max_model_len, tokens, token_strs}`; `{tokens}` → `{prompt}`), which `vllm bench serve` uses to match prompts to the server's tokenizer.
- Add `GET /ready`: `200` while the server accepts generation work, `503` while its scheduler restarts, after a hung step, or during shutdown. `/health` stays a liveness check.
- Add `--step-timeout <s>` (default 300, `0` = off): when one generation step runs longer, the server logs the state of its processes and exits with code 70 so a service manager can restart it.
- Add serving metrics to `/metrics`, with vLLM's meanings and bucket bounds so dashboards carry over: histograms `davros_time_to_first_token_seconds`, `davros_inter_token_latency_seconds`, `davros_e2e_request_latency_seconds`, `davros_request_queue_time_seconds`, `davros_request_time_per_output_token_seconds`, `davros_request_prompt_tokens`, `davros_request_generation_tokens`, `davros_step_seconds` and `davros_iteration_tokens` (tokens per batched step); counters `davros_prompt_tokens_total`, `davros_prefix_cache_queries_total`, `davros_prefix_cache_hits_total` and `davros_admission_rejections_total{code}`; gauges `davros_engine_mailbox_depth` and `davros_engine_mailbox_peak`.
- Add `davros_loop_stalls_total` to `/metrics`: times a server event-loop run took over 20 ms (a sign that blocking work ran on the loop).
- Warn at load time about tensors in a GGUF file that davros does not use (up to 8 names, plus a note when `rope_freqs.weight` is among them, whose RoPE frequency factors are not applied).

### Fixed

- A crash on the server's compute or loop thread (an `abort()`) prints libxtc's crash banner, backtrace and proc listing again; the threads were created with SIGABRT blocked, so the process died without them.
- Top-p sampling on models with a vocabulary of more than 200 000 tokens (Qwen3.5 and Qwen3.6: 248 320) always picked the most likely token, as if the temperature were 0. It now samples as on any other model.

- Llama 3.1, 3.2 and 3.3 models apply their RoPE frequency factors (`rope_freqs.weight`), on the CPU and the GPU. They were ignored, which drifted the output as the context grew past the original 8192 positions. On wikitext-2 with a 12288-position context, the 1B Llama 3.2 Instruct model (Q8_0) scored perplexity 16.05 and now scores 9.51 (llama.cpp 9.50); with 2048 positions, 11.87 (llama.cpp 11.86).

- With `--remote-layers`, the interactive REPL and its `/agent` loop kept generating from the last good logits after a worker died; they now stop with an error and exit 1. Text injected into the cache (tool output, retrieved memories) and an image's tokens stop at the failure too. `--memory-db`, `--image` and `--prm` are refused with `--remote-layers`: memory search runs its own sequence through every layer, which would overwrite the worker's cache, the CLI's image is read before the workers are connected, and the `--prm` judge model's passes would reach the worker too.

- A streamed request whose prompt does not fit in the context got `200` with no tokens and `finish_reason: "error"`; it now gets `400` as a non-streamed one does, with `"type": "invalid_request_error"` (all 4xx errors except 429 now use that type, as OpenAI and vLLM do). A generation that fails in the server after the prompt was accepted (a `--remote-layers` worker that went away) gets `500` instead of the `400` that blamed the prompt. `tools/bench_serve.py` no longer counts a request that streamed no tokens as completed.
- With `--remote-layers`, a worker that dies mid-run no longer goes unnoticed: `--perplexity` printed a final PPL computed from stale logits, and a cut-short generation, a worker that could not listen and a coordinator that could not connect all exited 0. They now print an error and exit 1. The worker's error printed as `(null)`; socket and JSON errors now have messages.

- Debug builds under clang's AddressSanitizer could crash with a jump to address 0: libxtc's stack reclamation took a fake-stack heap address for a fiber's stack pointer and discarded other fibers' live stack pages. Stack reclamation is now off when ASan's fake stack is on (libxtc report 16).

- With `--device vulkan`, a scheduler crash right after a GPU step was submitted could leave that step running unowned; the restarted scheduler then reused the GPU's command buffer too early and the next requests failed. The restarted scheduler now waits for the step to finish first.
- A request that crashed and was contained by the server (the rest keeps serving) no longer leaks its request and reply buffers.
- On shutdown (SIGTERM or Ctrl-C) the server waits up to 28 s for responses being written: a streamed reply that was cut off before now ends with its last tokens, its finish reason and `[DONE]`. Connections that have not sent a request yet are closed, and a reply still running at the deadline is stopped so the server always exits.
- Saving a default from the web UI (`POST /v1/config/defaults`) while `davros config set` or another server writes the same config file no longer risks leaving a half-written file: each writer uses its own temporary file. The update-check cache gets the same fix. Within one server, saves now go through one libxtc service (`config` in `/debug/procs`), one at a time.
- `--device vulkan` gave wrong output on Intel GPUs with Mesa (seen on a UHD 630): the decode matmul summed with subgroup operations, assuming each subgroup is a run of consecutive threads inside one weight row, which Vulkan does not promise. It now sums through shared memory.
- `davros --version` named whichever commit last rebuilt `main.c`; it now names the commit that was built.

- Fix half-precision values below 6.1e-5 (subnormals) being read as about 10^-34 of their value by ten of the engine's F16 converters: F16 weights and embeddings, LoRA adapters, Q8_0 block scales in mixture-of-experts layers, and Q5_0, Q5_1, Q5_K and Q2_0 block scales. Qwen2.5 Q8_0 files have thousands of such scales; the default dense Q8_0 path was already exact (Qwen2.5-0.5B Q8_0 perplexity unchanged).

- Fix requests lost when the scheduler crashed while admitting them: a request taken from the admission inbox but not yet queued or started was never answered by the restarted scheduler, and every request admitted in the same batch after it was dropped. The restarted scheduler now admits them. Cancelling by id and clearing the prompt cache fail at once when the scheduler dies mid-call instead of after 5 s.
- Close client connections whose peer vanished without closing (no FIN, no ACKs): accepted sockets get TCP keepalive and `TCP_USER_TIMEOUT` set to `--client-timeout`, so a reply stuck in the kernel send buffer no longer holds a connection slot until the OS gives up (minutes).
- When the server's blocking pool is full (65 536 queued calls) or has no thread, `/tokenize`, `/detokenize`, watermark detection, saving a default, the update check, large request bodies and `--static-dir` files get `503 Server busy; retry the request` instead of running on the event loop.
- Fix a request that could wait forever: when the device refused a job (a full queue under load), the scheduler retried only when its next message arrived, so with nothing else in flight the granted request never ran. It now retries within 1 ms. Found by the deterministic simulation with libxtc's buggify turned on.
- Fix `--parallel` servers forgetting cached prompts: a request went to the free slot whose cache shared the most tokens with it, so prompts sharing only a short head (the chat template, "Request ") all used one slot, each overwrote the previous prefix, and repeating a 516-token prompt reused 2 tokens (2.6 s) instead of 515 (0.15 s). A request now keeps a slot whose cache it shares at least half of, else takes an empty slot, else the least recently used one.
- Fix chat messages whose `content` is a list of parts: only the last text part reached the model; all text parts are now sent, joined with a newline (as vLLM does).
- Fix prompt tokenization for SentencePiece models (Llama 2, Mistral, Phi-3, Gemma 1–3 and other `tokenizer.ggml.model = "llama"` GGUFs): text was split into the wrong tokens (1 of llama.cpp's 46 test strings matched), so these models got prompts they were not trained on. Ids now match llama.cpp on all 46.
- Fix tokenization for BERT-style WordPiece vocabularies (`bert`) and Gemma 4 (`gemma4`), and for the `command-r`, `deepseek-llm`, `deepseek-coder`, `starcoder`, `refact`, `falcon` and `qwen35` pre-tokenizers; ids match llama.cpp on all of its test strings for these vocabularies.
- Fix decoded text of SentencePiece-style models showing `▁` instead of spaces.
- Fix prompts with invalid UTF-8 for byte-level BPE models (SmolLM2, Llama 3, Qwen, Gemma 4): each invalid byte now becomes the `�` token as in llama.cpp. Before, some bytes (`0xFF`, `0xC0`, ...) were dropped without a token and others got a different token.
- Fix `<unk>` in a prompt not becoming the unknown token for SentencePiece models (Llama 2, Mistral, Phi-3), as llama.cpp does; in chat messages it stays plain text, like other control tokens.
- Fix `--simd scalar` / `TN_FORCE_BACKEND=scalar` being ignored on ARM CPUs with dotprod (Apple Silicon, Graviton 2+); the dotprod kernel was used anyway.
- Fix AVX2/AVX-512 kernels being selected when the CPU has them but the OS has not enabled their register state (XGETBV check); such hosts now fall back to a supported tier instead of crashing with SIGILL.
- Align the right border of the startup "Hardware Profile" box; rows were padded to different widths.
- Fix requests without a `seed` that arrived in the same second sampling the same numbers (the seed came from the clock in seconds): concurrent requests with the same prompt returned identical text. Each request now gets its own seed, reported in the `X-Davros-Seed` response header; sending it back as `seed` repeats the output.
- Fix a `seed` above 2^53 being rounded when read, and integer request fields far out of range (such as `"max_tokens": 1e30`) overflowing a conversion; they are clamped and then range-checked as before.
- Accept `1`/`0`, `yes`/`no` and `on`/`off` for boolean `DAVROS_*` environment variables; the documented `DAVROS_NO_UPDATE_CHECK=1` was ignored with a warning.
- Fix GGUF files whose `general.alignment` is not 32 loading with every tensor read from the wrong offset; the key is now honoured, and a value that is not a power of two is refused.
- Refuse a big-endian GGUF file with a message saying how to convert it, and refuse to start on a big-endian host ("davros does not support big-endian hosts yet"), instead of failing with `bad magic` or producing wrong output.
- Fix a GGUF file cut off inside a metadata value being read past its end; it is now rejected as malformed.
- Fix tokenizer-only GGUF files (no tensors, such as llama.cpp's `models/ggml-vocab-*.gguf`) being rejected with "Failed to parse GGUF header" unless padded to 32 bytes.
- Fix a model that fails to load reporting "Invalid arguments": the message now names the cause ("Unsupported file version", "Invalid or corrupted weights", ...), and a big-endian GGUF gets the GGUF reader's explanation instead of "Invalid model configuration."
- Refuse GGUF v1 files ("GGUF v1 is not supported"); they were read with the v2 layout and failed later with unrelated errors.
- Refuse GGUF models whose architecture davros cannot run, instead of running them and producing wrong text: unknown architectures, Gemma, Phi, Mixtral-style experts in a `llama` file, and DeepSeek files in the current llama.cpp layout (split `attn_k_b`/`attn_v_b`) or with query LoRA (DeepSeek-V2 full, V3). The error lists the supported architectures: `llama`, `qwen2`, `qwen3`, `qwen3moe`, `qwen35`, `deepseek2` (V2-Lite legacy layout), `mamba`, `bitnet*`.
- Fix `llama`, `qwen2` and BitNet GGUF models whose attention head width differs from `embedding_length / head_count` (for example Mistral-Nemo and Ministral, 128 instead of 160) loading with the wrong head width: `attention.key_length` is now honoured as it was for Qwen3. A file whose value width or rotary dimension differs from the key width is refused with a message.
- Fix MoE models (DeepSeek-V2, Qwen3-MoE) whose expert weights are F16, BF16, Q4_0, Q4_1, Q8_1, Q8_K or an IQ type other than IQ4_NL producing wrong text: those experts were read as raw F32. They are now decoded; an expert type with no decoder is refused at load, as is a layer whose gate and up experts have different types. A layer whose expert type differs from the first MoE layer's is now decoded with its own type.
- Fix GGUF files whose weight tensors have the wrong shape (for example a transposed projection, or an embedding with fewer rows than the vocabulary) loading and producing wrong text: the load now fails and names the tensor with its expected and actual dimensions. Embedding and output tables with more rows than the vocabulary still load.
- Fix Q2_0 GGUF files from mainline llama.cpp (64-element blocks) being decoded as PrismML's 128-element Q2_0 and producing wrong text: the block size is now detected per tensor; Qwen3.5 models in that layout are refused with a message, and truncated Q2_0 tensors are refused like other types.
- Fix chat templates that failed to render or dropped message text: gpt-oss, Gemma 4, Kimi-K2/K3, Hermes 2/3 and Command-R tool use, Apertus, GigaChat3, LFM2.5/3, functionary v3.2, Solar Open, Reka Edge, llm-jp, Nemotron Nano v2, MiniCPM5, Apriel, Cohere2 and others. Added: `{% set x %}...{% endset %}`, `{% filter %}`, `{% generation %}`, `break`/`continue`, `for ... if`/`else`, list, tuple and dict literals, `.get()`/`.items()`/`.append()` and other string, list and dict methods, `tojson` options, `selectattr`/`map`/`dictsort`/`sort`/`unique` and more filters and tests, `strftime_now()`, and Python arithmetic (`'ab' * 3`, `7 // 2`, `2 ** 10`, `7 / 2` = 3.5). An unsupported operation now fails the render instead of producing empty text.
- Print why a chat template failed (`[chat-template] line N: ...` on stderr) instead of failing silently.

### Security

- Refuse crafted GGUF files that crashed or misled the loader: a metadata array nested in arrays (about 200,000 levels overflowed the stack), a tensor shape whose byte size wraps around (2^32 × 2^32 F32 was accepted as 0 bytes), a tensor with more than 4 dimensions (the rest of the file was then misread), and tensor data not aligned for its type (read through misaligned pointers; a fault on strict-alignment CPUs). Each is now refused with a message saying why.
- Fix out-of-bounds writes from a crafted GGUF file: a model whose head count or `attention.key_length` was larger than the attention buffers (Qwen3, Qwen3-MoE, Qwen3.5, and Llama/Qwen2/BitNet files with a head width other than `embedding_length / head_count`), whose expert count exceeded 512, whose DeepSeek MLA widths exceeded the layer buffers, or whose `head_count_kv` was 0 or did not divide `head_count` wrote past fixed buffers or crashed. Such files are now refused at load with a message naming the limit. Affects Project Zero 0.2.0 and earlier.
- Fix a server crash from one request: a `chat_template` with deeply nested parentheses (thousands of `(`) or a macro that calls itself overflowed the stack in the template parser and renderer. Nesting is now capped at 64 levels and such a template is refused with HTTP 400. Affects Project Zero 0.2.0 and earlier with `--server`, where per-request templates are allowed by default.
- Fix more server crashes and hangs from one request's `chat_template`: a long chain such as `x+1+1+…`, `x.a.a…`, `x|trim|trim…` or `x[0][0]…` (about 30 000 links, under the 64 KiB template cap) overflowed the stack, `INT64_MIN / -1` killed the process with SIGFPE, and a huge slice step read out of bounds. Rendering now has CPU and memory limits too (steps, bytes built, `range()` length, value nesting), so loops and string doubling stop instead of running for minutes or allocating gigabytes. Such templates are refused with HTTP 400. Affects Project Zero 0.2.0 and earlier with `--server`.

## [0.2.0] - 2026-10-22

### Changed

- **Breaking:** Rename the binary to `pz` (was `adaptive_ai_engine`); `pz --version` prints `Project Zero <version>`.
- **Breaking:** Rename release downloads to `project-zero-<version>-x86_64-unknown-linux-gnu.tar.gz`, unpacking into a directory of the same name (was `adaptive_ai_engine-<version>-x86_64-linux.tar.gz`).
- Publish each GitHub release's notes from this changelog instead of an auto-generated commit list.
- Cut startup from 20–70 s to under 1–8 s by caching the DRAM bandwidth probe per host (`--calibrate` or `PZ_BW_REPROBE=1` re-measures), zeroing large buffers lazily and indexing tokenizer lookups.
- Reduce resident memory by releasing the file pages of converted tensors and committing KV cache rows only as far as a generation can reach.
- Quantize the INT8/INT4 classifier (LM head) block-wise instead of with one scale per row.
- Speed up long-context decode with `--kv-type i4` by about 27% with AVX2/AVX-512 int4 KV kernels: SmolLM2-1.7B Q4_K_M, about 2,200-token context, 4 threads: 8.32 → 10.58 tok/s on a 4-vCPU AVX-512 Xeon.
- Speed up mixture-of-experts decode about 1.7–1.8× with a fused expert FFN, 8-bit-activation integer kernels and dynamic expert scheduling: DeepSeek-V2-Lite-Chat Q4_K_S at 4 threads goes from 6.3–7.3 to 11.7–12.6 tok/s (llama.cpp: 9.4–10.5) on a 4-vCPU AVX-512 VNNI Xeon.
- Keep Q4_K/Q6_K output layers and Q5_0/Q5_1/Q8_0 projections in their quantized format instead of widening them, reducing DeepSeek-V2-Lite resident memory from 12.0 to 10.6 GB.

### Deprecated

- Deprecate the `adaptive_ai_engine` name: `make` and the release archive still provide it as a symlink to `pz` that prints a notice; replaced by `pz` and removed in v0.3.0.

### Added

- Add Qwen 3.5/3.6 hybrid-attention models (e.g. Ternary-Bonsai-27B) and the Q2_0 quant.
- Add Qwen3-MoE GGUF models.
- Add Mamba-1 state-space models.
- Add every remaining mainline GGUF quant type: Q4_1, Q8_1, Q8_K, BF16 and the IQ1–IQ4 families.
- Add `--perplexity <file>` (with `--ppl-ctx`, `--ppl-chunks`) and `--raw-prompt` for accuracy checks against llama.cpp.
- Add speculative decoding with `--draft-model` and `--spec-length`.
- Add hot-swappable LoRA adapters (`--lora`).
- Add grammar-constrained JSON mode.
- Add a configurable sampler chain (`--top-k`, `--min-p`, `--repeat-penalty`, `--presence-penalty`, `--frequency-penalty`, `--repeat-last-n`) and stop sequences (`--stop`).
- Add toggleable cryptographic watermarking (`--watermark*`, `POST /v1/watermark/detect`).
- Add best-of-N selection and step-level tree search with an optional process reward model (`--mcts*`, `--prm*`, request field `mcts`).
- Add chat-template overrides from a file (`--chat-template-file`) or per request (`chat_template`; disable with `--no-request-template`).
- Add context sizing flags `--ctx-size` and `--kv-ram-fraction`.
- Add int8 and int4 KV cache storage (`--kv-type f32|i8|i4`).
- Add disk-backed KV cache (`--kv-offload <dir>`).
- Add KV prefix reuse across API requests and a multi-entry prompt snapshot cache (`--prompt-cache`, request field `cache_prompt`).
- Add opt-in CORS (`--cors`, `--cors-origin`) and API-key auth (`--api-key`), `/metrics`, OpenAPI docs at `/docs` and request cancellation.
- Add `GET /v1/config`, publishing server defaults, valid ranges and feature flags.
- Add a FIFO generation queue (`--queue-size`, `--queue-timeout`).
- Add parallel serving (`--parallel N`, `--parallel-batch N`): up to N chat requests generate at once, batched into one forward pass per token for dense attention models, with per-slot KV memory taken from a shared budget; `/v1/config`, `/metrics` and Settings → Server defaults show and save it. With 4 concurrent clients aggregate throughput rises from 45 to 101 tok/s (SmolLM2-135M Q8_0) and from 12.7 to 29.8 tok/s (SmolLM2-1.7B Q4_K_M) on a 4-vCPU Xeon at 4 threads.
- Add graceful shutdown on Ctrl+C/SIGTERM in `--server` mode.
- Add distributed pipeline inference over TCP (`--remote-layers`, `--rpc-worker`).
- Add notify-only update checks (`--check-update`, `GET /v1/update`, `--no-update-check`, `--update-*`).
- Add `CHANGELOG.md` to the release archive.
- Add release-notes and changelog links for the running build to `GET /v1/update` (`release_notes_url`, `changelog_url`) and to the web UI under Settings → Updates.
- Add the web chat UI with image upload, settings rendered from `/v1/config` (including the chat-template editor and tree search), a watermark panel, a usage footer and an update banner.
- Add colour, progress, live token statistics, markdown rendering and a startup banner to the CLI.
- Add persistent settings: `pz config` (interactive setup), `pz config list|get|set|add|unset|path`, a config file at `~/.config/project-zero/config.toml` (`PZ_CONFIG` overrides the location) and `PZ_<KEY>` environment variables. Precedence is command-line flag > environment > file > default; `--no-config` ignores the file and environment.
- Add Settings → Server defaults to the web UI: see whether each server value comes from the config file, an environment variable or a command-line flag, and save changed settings (and the web UI title) as server defaults for the next start (`GET /v1/config` `config`, `POST /v1/config/defaults`; disable with `--no-config-write`).
- Add `install.sh`: a one-line, checksum-verified installer for Linux x86-64 that puts `pz` in `~/.local/bin` without root, finds the newest release, offers `pz config`, and uninstalls with `--uninstall`; it ships with each release and is listed in `SHA256SUMS`.
- Add a guided `pz config` setup for non-technical users: each step explains in plain words what it means, shows example choices and their effect, and says how to change it later; it can download a checksum-verified starter model sized to the computer's free memory (list replaceable with `PZ_MODEL_CATALOG`) and open the chat page when done. The installer hands over to it.
- Add faster kernels: K-6 5-trit LUT ternary (AVX-512BW), plain NEON ternary, AVX-512 VNNI Q2_0, llama.cpp-compatible Q4_K x8 repack, fused zero-copy Q6_K and batched speculative-verify kernels.

### Fixed

- Fix chat replies running past the end of the answer when a model ends its turn with a control token its metadata does not declare (e.g. Falcon3-1.58bit's `>>UNUSED_1<<`): in chat mode any control token the chat template never writes now ends the turn, so no `--stop` workaround is needed.
- Fix BitNet I2_S GGUF files (the official BitNet b1.58 2B-4T GGUF, Falcon3-1.58bit) producing incoherent text: weights are now read in bitnet.cpp's interleaved 128-weight layout with the per-tensor scale stored after the packed data.
- Fix `pz config set repeat-last-n -1` being rejected although `--repeat-last-n -1` is valid.
- Fix JSON mode (`--json`, `response_format: json_object`) sometimes starting with a bare string or padding with whitespace at high temperature: output now always starts with `{` or `[` and ends at the matching bracket.
- Fix a nonexistent or unreadable `--model` path being reported only after the first-run hardware calibration, which can take minutes.
- Fix a `SIGILL` crash on CPUs that advertise AVX-512 VBMI in CPUID but cannot execute it.
- Fix the macOS build, broken by a Linux-only call in the disk-backed KV cache (`--kv-offload`).
- Fix oversized buffer requests on macOS and Windows getting the process killed instead of failing with an out-of-memory error.
- Fix AVX-512 VNNI kernels being disabled on every CPU by a startup self-test that expected the wrong result.
- Fix mixture-of-experts routing ignoring the GGUF gating function, weight normalization and weight scale (affected Qwen3-MoE and DeepSeek-V2).
- Fix generation not stopping at a GGUF model's end-of-turn tokens.
- Fix the CLI silently generating nothing when a prompt cannot be tokenized; it now prints an error (the API already returned 400).
- Fix `--lora` being ignored when combined with `--draft-model`.
- Fix the INT8/INT4/BF16 classifier option having no effect on Q2_0-native models.
- Fix wrong output from IQ4_NL weights and mojibake from byte-level BPE detokenizing.
- Fix JSON mode accepting numbers with leading zeros.
- Fix a data race in thread pool shutdown.
- Fix a saved calibration overriding the automatically chosen SIMD tier.
- Fix the DRAM bandwidth probe under-reporting about 3× and hardware ceilings using fixed BitNet-2B sizes for every model.
- Fix release builds silently linking objects compiled for a different build variant.
- Fix a streaming API reply continuing to generate after its client disconnected, holding the generation slot until `max_tokens`.
- Fix stopping the server (Ctrl+C/SIGTERM) while a request was generating: the generation now stops before the model is unloaded instead of running on freed memory.
- Fix `pz config set best-of-max` accepting values up to 1024 that `--best-of-max` then rejects at startup (the limit is 64 in both).

### Security

- Fix prompt injection through chat messages: control tokens such as `<|im_start|>` or `<|eot_id|>` typed or pasted into a message (or returned by a tool) are now read as plain text, so they can no longer end a turn or start a forged system turn; prompts containing unknown `<|...|>` text are no longer rejected.
- Fix path traversal out of `--static-dir` when serving web assets.
- Harden the agent tool sandbox with an argument-level command policy and fix an exit-code race, a symlink escape and `PATH` hijacking.

## [0.1.0] - 2026-06-20

_First release with a prebuilt, portable x86-64 Linux binary (`adaptive_ai_engine-0.1.0-x86_64-linux.tar.gz`)._

### Added

- Add BitNet b1.58 ternary inference with packed 2-bit weights and int8 activation quantization.
- Add runtime SIMD dispatch across scalar, AVX2, AVX-512F, AVX-512 VNNI, AVX-VNNI, ARM NEON and dotprod.
- Add GGUF loading (Q8_0, Q4_K, I2_S, embedded tokenizer) with an architecture router.
- Add DeepSeek-V2 mixture-of-experts routing and multi-head latent attention.
- Add KV cache strategies (int8, sliding window) chosen from available RAM.
- Add hidden reasoning, agentic tool execution, local RAG memory and a vision encoder bridge.
- Add an OpenAI-compatible HTTP API, the CLI and the REPL.
- Add conversion tools for HuggingFace BitNet and dense models, tokenizers and one-click model import.

### Fixed

- Fix a stack overflow in top-k sampling and a buffer overflow in the thought filter.
- Fix file-handle and descriptor leaks in model and tokenizer loading.
- Fix a NULL dereference in token decoding.
- Fix wrong value-cache indexing in attention.
- Fix the sampling RNG being re-seeded on every call.

[Unreleased]: https://codeberg.org/gregburd/davros/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/shifulegend/project-zero/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/shifulegend/project-zero/releases/tag/v0.1.0
