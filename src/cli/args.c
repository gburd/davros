#include "cli/args.h"
#include "cli/tensor_override.h"
#include "backend/backend.h"   /* DV_TP_MAX */
#include "transformer/attn_tiled.h"
#include "kv_cache/kv_quant_ops.h"
#include "api/chat_compile.h"
#include "reasoning/best_of.h"
#include "api/server_config.h"
#include "engine/batch_core.h"   /* BATCH_CORE_ADMIT_* */
#include "update/update_check.h"
#include "math/rope.h"
#include "distributed/dist_plan.h"
#include "distributed/tensor_rpc.h"
#include "core/log.h"
#include "core/src_tensor.h"
#include "engine/placement.h"   /* PLACEMENT_SPLIT_ROWS_* */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void print_usage(const char *prog_name) {
    printf("Usage: %s [options]\n", prog_name);
    printf("       %s batch <in.jsonl> <out.jsonl> [options]  (OpenAI batch file through the\n"
           "       server's engine; server options apply, --parallel lines at a time)\n", prog_name);
    printf("       %s config        set up defaults interactively (davros config --help)\n", prog_name);
    printf("Saved settings (davros config) and DAVROS_<KEY> environment variables act as defaults;\n"
           "flags given here override them. --no-config ignores both.\n");

    printf("\nModel & Generation:\n");
    printf("  --model <path>      Path to the .bin/.gguf model file, or a Hugging Face model\n");
    printf("                      directory (config.json + *.safetensors + tokenizer.json:\n");
    printf("                      llama, mistral, mixtral, qwen2, qwen3, qwen3_moe, gemma2,\n");
    printf("                      gemma3, phi3, gpt_oss, bert, nomic_bert) (required)\n");
    printf("  --tokenizer <path>  Path to the tokenizer.bin file (optional for GGUF)\n");
    printf("  --prompt <string>   Initial prompt string (optional, starts REPL if omitted)\n");
    printf("  --temperature <val> Temperature for sampling (default: 0.7)\n");
    printf("  --top-p <val>       Top-p nucleus sampling cutoff (default: 0.9)\n");
    printf("  --max-tokens <int>  Maximum tokens to generate (default: 512)\n");
    printf("  --seed <int>        RNG seed for reproducible sampling (default: random)\n");
    printf("  --top-k <int>       Keep only the k most likely tokens (default: 0 = off)\n");
    printf("  --min-p <val>       Drop tokens below min_p * p(max) (default: 0 = off)\n");
    printf("  --repeat-penalty <r> Repetition penalty (default: 1.0 = off)\n");
    printf("  --presence-penalty <v>  OpenAI presence penalty, -2..2 (default: 0)\n");
    printf("  --frequency-penalty <v> OpenAI frequency penalty, -2..2 (default: 0)\n");
    printf("  --repeat-last-n <N> Penalty window in generated tokens (default: 64,\n");
    printf("                      -1 = all generated tokens, 0 = penalties off)\n");
    printf("  --system-prompt <s> System prompt for chat-template models (default: none)\n");
    printf("  --chat-template-file <f>  Jinja chat template replacing the model's own\n");
    printf("                      (e.g. docs/templates/bitnet-b1.58.jinja); default: GGUF\n");
    printf("  --no-request-template  Server: ignore a request's \"chat_template\" field and refuse\n");
    printf("                      \"chat_template_kwargs\" (400)\n");
    printf("  --no-config-write   Server: the web UI may not save defaults to the config file\n");
    printf("  --stop <text>       Stop generation at this string; repeatable (max %d)\n", GEN_MAX_STOP);
    printf("  --best-of <N>       Generate N candidates, keep the one the model finds\n");
    printf("                      most likely (mean log-prob). Default 1 (off).\n");
    printf("  --best-of-max <N>   Server: largest best_of a request may ask for (default %d)\n", BEST_OF_MAX_DEFAULT);
    printf("  --max-n <N>         Server: most choices (\"n\") one request may ask for (default %d)\n", CHAT_MAX_N_DEFAULT);
    printf("  --reasoning-format <f>  Server: deepseek (default) returns a <think> block as\n");
    printf("                      reasoning_content; none leaves it in the content\n");
    printf("  --reasoning-budget <N>  Server: thinking tokens before </think> is forced\n");
    printf("                      (-1 = no limit, the default; 0 = no thinking)\n");
    printf("  --encoder-max-tokens <N>  Server: tokens one /v1/systemone, /v1/rerank or (on an\n");
    printf("                      encoder) /v1/embeddings request may run, all questions,\n");
    printf("                      pairs or inputs together; more gets 400\n");
    printf("                      (default %d, 0 = no limit)\n", DAVROS_ENCODER_MAX_TOKENS_DEFAULT);
    printf("  --grammar-memory-mb <N>  Server: memory all requests' grammars (json_schema,\n");
    printf("                      required tool calls) may hold together; past it a request\n");
    printf("                      gets 429 (default %d, 0 = no limit)\n", DAVROS_GRAMMAR_MEMORY_MB_DEFAULT);
    printf("  --mcts <N>          Step-level tree search with N simulations (0 = off): sample\n");
    printf("                      --mcts-expand children per step, score each step, answer\n");
    printf("                      along the most visited path\n");
    printf("  --mcts-expand <k> --mcts-depth <d> --mcts-step-tokens <n> --mcts-c <c>\n");
    printf("  --mcts-temperature <t> --mcts-delim <s>   search shape (defaults %d %d %d %.1f %.1f \"\\n\")\n",
           MCTS_DEFAULT_EXPAND, MCTS_DEFAULT_DEPTH, MCTS_DEFAULT_STEP_TOKENS,
           (double)MCTS_DEFAULT_C, (double)MCTS_DEFAULT_TEMPERATURE);
    printf("  --mcts-max <N>      Server: largest \"mcts\" simulations a request may ask for\n");
    printf("  --prm <gguf>        Process reward model scoring each step (default: the policy's\n");
    printf("                      own token probability). --prm-format <s> with {question}\n");
    printf("                      {steps}; --prm-good <s> / --prm-bad <s> answer strings\n");
    printf("  --reasoning         Enable hidden reasoning mode via <think> tags\n");
    printf("  --json              Constrain output to syntactically valid JSON\n");
    printf("  --perplexity <file> Report perplexity on a text file, then exit (llama.cpp's\n");
    printf("                      llama-perplexity method: chunks of --ppl-ctx tokens\n");
    printf("                      (default 512), second half of each chunk scored;\n");
    printf("                      --ppl-chunks N limits the chunk count).\n");
    printf("  --eval-vectors <json> Check the model against a reference engine's top-logprob\n");
    printf("                      vectors (tests/eval/*.json): prompt token ids, then KL and\n");
    printf("                      top-1 agreement of the decode and prefill paths; exit 0\n");
    printf("                      when within the file's limits (docs/EVAL.md)\n");
    printf("  --imatrix-collect <file> Measure an importance matrix on a text file, as\n");
    printf("                      llama-imatrix does (chunks of --ppl-ctx tokens, --ppl-chunks\n");
    printf("                      N of them), write it to --imatrix-out <file> (default\n");
    printf("                      imatrix.gguf, llama.cpp's GGUF imatrix), then exit.\n");
    printf("  --fit auto|<size>   Quantize a BF16/F16/F32 --model (a GGUF or a Hugging Face\n");
    printf("                      directory) at load so it fits: <size> (6GB, 6000MB, 5.5GiB),\n");
    printf("                      or auto (free RAM, or the GPU's memory with --device, less\n");
    printf("                      the KV of --ctx-size x --parallel and a margin). Each tensor\n");
    printf("                      gets the type with the least predicted damage; the result\n");
    printf("                      is cached and reused (docs/QUANTIZE.md)\n");
    printf("  --fit-target ram|vram|disk  What the budget counts (default ram: resident bytes)\n");
    printf("  --fit-cache <dir>   Where fitted files go (default $XDG_CACHE_HOME/davros/fit)\n");
    printf("  --fit-cache-mb <N>  MiB the fitted files in the cache may take; the least\n");
    printf("                      recently used go first (default 4x the source)\n");
    printf("  --fit-sens <json>   LookAtMyQuant measurement file(s), comma-separated, instead\n");
    printf("                      of davros's proxy for the tensors they cover\n");
    printf("  --fit-imatrix <f>   Importance matrix for the fit (default: measured at load on\n");
    printf("                      a built-in text)\n");
    printf("  --fit-codes kquant|trellis|all  The types the fit chooses from: K-quants\n");
    printf("                      (Q2_K..Q8_0, F16); trellis or all add TR2..TR4 for the\n");
    printf("                      tensors that run on the CPU (smaller, ~3-4x slower to decode)\n");
    printf("  --fit-calib <text>  Encode the plan's trellis tensors by block LDLQ on 32 chunks\n");
    printf("                      of 512 tokens of a text (as --quantize --calib; default: the\n");
    printf("                      per-row encoder).  Dense models only; about 4x the write\n");
    printf("                      time; give a text of 32 chunks or more (a short one can do\n");
    printf("                      worse than the per-row encoder)\n");
    printf("  --fit-show <file>   Print a fitted file's plan, then exit (first argument)\n");
    printf("  --fit-measure <text> Measure each tensor's sensitivity of a BF16/F16/F32 --model\n");
    printf("                      on the CPU: the KL to the source when that tensor alone is\n");
    printf("                      quantized to each --fit-codes type, over --ppl-chunks N\n");
    printf("                      (default 2; 4 or more rank better) chunks of --ppl-ctx\n");
    printf("                      tokens of the text; saved as a --fit-sens file next to the\n");
    printf("                      source (or in --fit-cache), resumed after a stop, and used\n");
    printf("                      by --fit; then exit\n");
    printf("  --quantize <in> <out> --type <T>  Write a quantized GGUF, as llama-quantize\n");
    printf("                      does (first argument; davros --quantize --help).\n");
    printf("  --embed <text>      Print the embedding of each line of text (embedding models:\n");
    printf("                      bert, nomic-bert, a GGUF with pooling_type), one line of\n");
    printf("                      L2-normalized floats per input, then exit.\n");
    printf("  --ignore-eos        Never sample end-of-sequence: generate exactly --max-tokens\n");
    printf("                      (fixed-length benchmarks; server default, per-request too).\n");
    printf("  --raw-prompt        Feed --prompt verbatim (BOS + text) instead of wrapping it in\n");
    printf("                      the model's chat template -- plain completion, as\n");
    printf("                      llama-completion does (benchmarks, base models).\n");
    printf("  --repl-single-turn  Answer each REPL line (or piped stdin line) on its own,\n");
    printf("                      without the earlier turns (scripts; default: one\n");
    printf("                      conversation).\n");
    printf("                      (grammar-masked sampling; physically cannot emit\n");
    printf("                      invalid JSON syntax, not just prompted to try)\n");

    printf("  --ctx-size <int>    Context length to allocate (default: auto from free RAM;\n");
    printf("                      capped at the model's own context and the RAM budget;\n");
    printf("                      with --device, a start whose devices hold less is refused)\n");
    printf("  --kv-ram-fraction <f> Share of free RAM the KV cache may use (default 0.60)\n");
    printf("  --device <d>        Where the model runs: cpu (default), vulkan (the first\n");
    printf("                      discrete GPU, else integrated), vulkan:N (device N; see\n");
    printf("                      --list-devices), cuda or cuda:N (an NVIDIA GPU), hip\n");
    printf("                      or hip:N (an AMD GPU, ROCm), or a comma list of them\n");
    printf("                      (vulkan:0,vulkan:1; cpu first if listed; backends may\n");
    printf("                      mix): the layers over the devices in list order; or\n");
    printf("                      openvino[:NPU|GPU|CPU|N] alone (prompt chunks on an Intel\n");
    printf("                      NPU through OpenVINO; the CPU decodes; greedy text can\n");
    printf("                      differ from a CPU-only server's: the CPU rounds\n");
    printf("                      activations to 8 bits, the NPU computes in f16). With\n");
    printf("                      --server, or --prompt on a GPU (the server's engine; not\n");
    printf("                      the REPL yet). Vulkan: dense and routed-MoE models of F32,\n");
    printf("                      F16, legacy (Q4_0..Q8_0) and K-quant (Q2_K..Q6_K)\n");
    printf("                      weights; CUDA, HIP and OpenVINO: dense Llama-family\n");
    printf("                      models of the same weights; on Vulkan, CUDA and HIP, an\n");
    printf("                      encoder's layers (embeddings, rerank, systemone; one\n");
    printf("                      device). Needs davros-vulkan, davros-cuda, davros-hip or\n");
    printf("                      davros-openvino (.so, .dll) next to the binary (VULKAN=1,\n");
    printf("                      CUDA=1, HIP=1 builds; CMake -DDAVROS_OPENVINO_DIR= for\n");
    printf("                      OpenVINO).\n");
    printf("  --device-cache-mb <N> MiB the compiled device graphs in the cache may take\n");
    printf("                      (--device openvino; default 32768); the least recently\n");
    printf("                      used go first, never the running model's. 0: no cap\n");
    printf("  --gpu-layers <n>    With a GPU --device: put the last n layers (and the output\n");
    printf("                      layer) on the GPU and the rest on the CPU; all puts the\n");
    printf("                      whole model on the GPU, 0 none. Not given, or auto: the\n");
    printf("                      whole model, unless --placement auto splits it. Also\n");
    printf("                      spelled --n-gpu-layers and -ngl (llama.cpp's names).\n");
    printf("                      With a --device list: n1,n2,... layers per device, in\n");
    printf("                      order (not given: from free memory and a speed probe).\n");
    printf("                      An encoder model runs whole on the GPU with any n but 0,\n");
    printf("                      and on the CPU with 0.\n");
    printf("  --placement <p>     With a GPU --device, how the CPU and the GPU share the\n");
    printf("                      model: auto (default: when the model fits, the faster of\n");
    printf("                      the GPU and the CPU, or both serving their own requests,\n");
    printf("                      by a startup probe; when it does not fit, a layer split\n");
    printf("                      sized by memory and measured speed, or the CPU alone\n");
    printf("                      when that is faster), single (the GPU\n");
    printf("                      alone, or the --gpu-layers split's parts in turn), data\n");
    printf("                      (each device holds the whole model and serves its own\n");
    printf("                      requests), layers (the split as a pipeline: two groups\n");
    printf("                      of requests, one per device with a --device list).\n");
    printf("                      With --device openvino: auto (default) runs prompts on\n");
    printf("                      the CPU instead while the device's chunk takes longer\n");
    printf("                      than the CPU's, probing the device every 32 CPU chunks;\n");
    printf("                      single gives the device every chunk it can take.\n");
    printf("                      An encoder model under auto runs on the CPU when its\n");
    printf("                      largest pass does not fit the GPU, the CPU is faster, or\n");
    printf("                      the GPU fails the probe's pass.\n");
    printf("                      auto's choice (and its layer split for a model that does\n");
    printf("                      not fit) is cached per model, host and --parallel\n");
    printf("                      ($XDG_CACHE_HOME/davros/placement); probe rounds past the\n");
    printf("                      first three stop after 10 s and that choice is not cached.\n");
    printf("                      A --device list: single, layers or auto (the pipeline\n");
    printf("                      from the request count the probe says it pays at).\n");
    printf("  --tensor-parallel <n> With a --device list of CUDA GPUs: split each layer's\n");
    printf("                      attention heads and FFN over n GPUs (tensor parallel,\n");
    printf("                      vLLM's --tensor-parallel-size), the partial sums added\n");
    printf("                      after the attention output and the FFN down projections\n");
    printf("                      (through NCCL where libnccl.so.2 loads, else through host\n");
    printf("                      memory). The list is taken in runs of n,\n");
    printf("                      each run one part of the layer split (all of the list:\n");
    printf("                      one part; cuda:0,..,cuda:3 with 2: two runs of two, run\n");
    printf("                      as the pipeline). Default 1 (layers only).\n");
    printf("  --placement-reprobe With --placement auto: measure the devices again instead\n");
    printf("                      of using the cached choice, and cache the new one (also\n");
    printf("                      the MoE split's two-row-group decision).\n");
    printf("  --cpu-moe           With a GPU --device and a MoE model: the routed experts of\n");
    printf("                      every layer run on the CPU from the mapped file, attention\n");
    printf("                      and everything else on the GPU (the MoE split; auto picks\n");
    printf("                      it for a MoE model that does not fit the GPU).\n");
    printf("  --n-cpu-moe <n>     The same for the experts of the first n layers only; the\n");
    printf("                      other layers' experts go on the GPU (Vulkan only); 0: no\n");
    printf("                      split. With --cpu-moe, the later of the two wins.\n");
    printf("  --override-tensor <p> PATTERN=TARGET,... (also -ot; repeatable; llama.cpp's):\n");
    printf("                      tensors whose GGUF name matches the regular expression\n");
    printf("                      go to TARGET, CPU or the --device (CUDA0, Vulkan0); the\n");
    printf("                      first match wins. CPU takes a MoE layer's routed experts\n");
    printf("                      (all of a layer's _exps tensors, with its other FFN\n");
    printf("                      tensors), as the MoE split; other tensors stay on the\n");
    printf("                      device (--gpu-layers moves whole layers). For example\n");
    printf("                      -ot 'blk\\.(1[0-9])\\.ffn_.*_exps=CPU' (layers 10-19).\n");
    printf("  --moe-cache-mib <n> With the MoE split on CUDA or Vulkan: n MiB of the GPU for\n");
    printf("                      its most used routed experts, which the GPU then runs while\n");
    printf("                      the CPU runs the rest (llama.cpp's --moe-cache-mib); auto:\n");
    printf("                      what is left after the weights and the KV of the full\n");
    printf("                      context. Never shortens the context. Default 0 (none).\n");
    printf("                      CUDA: results are the uncached split's (Q4_K and Q6_K\n");
    printf("                      experts; MXFP4, GPT-OSS, gets no cache yet). Vulkan: they\n");
    printf("                      depend on which experts were cached ([KNOWN] row 5-250).\n");
    printf("  --list-devices      List the Vulkan, CUDA, HIP and OpenVINO devices and exit.\n");
    printf("  --gpu-attention <k> GPU attention kernel: head (default; one workgroup per\n");
    printf("                      query head) | gqa (one per KV head: K/V read once per\n");
    printf("                      group; slower today, see docs/ROADMAP.md Stage 5).\n");
    printf("  --kv-type <t>       KV cache storage: f32 (default) | i8 (4x smaller, per-row\n");
    printf("                      absmax scale) | i4 (~7x smaller, 32-value groups; needs\n");
    printf("                      head_dim %% 32 == 0, else i8). Dense/GQA attention path.\n");
    printf("                      On a Vulkan or CUDA GPU, i8 and i4 keep its KV in 8 bits\n");
    printf("                      (32-value blocks; head_dim %% 32 == 0, else F16), about\n");
    printf("                      half of F16.\n");
    printf("  --expert-stream     MoE models: keep the routed experts on disk and read the\n");
    printf("                      ones each token picks into a bounded RAM cache, so a model\n");
    printf("                      larger than RAM runs. Text is the same as without it. On\n");
    printf("                      the CPU, or with one GPU --device in --server as the MoE\n");
    printf("                      split (--cpu-moe, --n-cpu-moe, -ot or auto), whose host\n");
    printf("                      layers read through the cache. The reads bypass the page\n");
    printf("                      cache where the file system takes direct I/O;\n");
    printf("                      /v1/config's runtime.expert_stream.direct says.\n");
    printf("  --expert-cache-mb <N> RAM for --expert-stream's cache in MiB (default 0: what\n");
    printf("                      is free after the load, less 20%%, at most the experts).\n");
    printf("                      On top of it the other tensors are kept in RAM; a size\n");
    printf("                      that does not fit beside them is refused at start\n");
    printf("  --expert-prefetch on|off  With --expert-stream, read the experts the next\n");
    printf("                      layer's router would pick from this layer's input while\n");
    printf("                      this layer runs (default off)\n");
    printf("  --expert-hotlist <file>  With --expert-stream: when FILE exists, fill the cache\n");
    printf("                      at start with the experts it lists, most picked first;\n");
    printf("                      when it does not, write this run's picks there at exit\n");
    printf("  --kv-offload <dir>  Keep the KV cache in a disk-backed file in <dir> (NVMe/SSD):\n");
    printf("                      the OS keeps hot pages in RAM, so context is bounded by\n");
    printf("                      free disk (x --kv-ram-fraction), not RAM.\n");
    printf("  --rope-layout <l>   auto (default: from the GGUF architecture, as llama.cpp) |\n");
    printf("                      norm (adjacent pairs) | neox (rotate-half pairs)\n");
    printf("  --attn-kernel <k>   standard (default) | tiled (single-pass online softmax)\n");
    printf("  --attn-tile <int>   Positions per tile for --attn-kernel tiled (0 = from L1d)\n");
    printf("  --attn-parallel-min-ctx <N> Spread attention heads over threads once the\n");
    printf("                      context reaches N tokens (default %d, 0 = never)\n", ATTN_PARALLEL_MIN_CTX_DEFAULT);

    printf("\nWatermarking (off by default):\n");
    printf("  --watermark         Bias sampling toward a keyed green list so output can\n");
    printf("                      later be identified (statistical, not visible).\n");
    printf("  --watermark-key <s> Secret passphrase for the green list.\n");
    printf("  --watermark-gamma <g> Green-list fraction (default: 0.25).\n");
    printf("  --watermark-delta <d> Logit bias for green tokens (default: 2.0).\n");
    printf("  --watermark-detect <text> Score <text> for the watermark (needs --model for\n");
    printf("                      the tokenizer and the same key/gamma), then exit.\n");

    printf("\nHardware & Performance:\n");
    printf("  --threads <int>     Number of threads (default: auto)\n");
    printf("  --classifier <fmt>  Classifier quantization: auto, bf16, int8, int4, auto-fast\n");
    printf("                      Default: auto (BF16, full intelligence, zero loss).\n");
    printf("                      int8/int4: faster but quantizes classifier weights.\n");
    printf("                      auto-fast: let engine pick fastest quantized mode.\n");
    printf("  --simd <backend>    Force SIMD backend: auto, avx2, avx512f, vnni, scalar\n");
    printf("                      Default: auto (highest tier). Use avx2 on Tiger Lake\n");
    printf("                      to avoid AVX-512 frequency throttle.\n");
    printf("  --calibrate         Run micro-benchmarks to find optimal settings for\n");
    printf("                      this hardware. Results cached in ~/.davros/\n");
    printf("                      Runs automatically on first use or hardware change.\n");

    printf("\nServer (OpenAI-compatible HTTP API):\n");
    printf("  --server            Run as an HTTP API server (--prompt is ignored).\n");
    printf("  --port <int>        Listen port when --server is used (default: 8080).\n");
    printf("  --host <addr>       Address to listen on (default: 127.0.0.1): an IPv4 or IPv6\n");
    printf("                      address (::1, [::], 0.0.0.0) or a name. Off loopback the\n");
    printf("                      server refuses to start without --api-key.\n");
    printf("  --cors              Enable CORS response headers (off by default).\n");
    printf("  --cors-origin <o>   Allowed origin for CORS; repeatable, or \"*\" for any.\n");
    printf("                      Requires --cors.\n");
    printf("  --api-key <key>     Require 'Authorization: Bearer <key>' on API requests\n");
    printf("                      (off by default — loopback experimentation is open).\n");
    printf("  --metrics           Enable GET /metrics (Prometheus text exposition).\n");
    printf("  --otlp-endpoint <url> Send a span per generation request to an OpenTelemetry\n");
    printf("                      collector, OTLP/HTTP JSON to <url>/v1/traces (http://\n");
    printf("                      host:4318). Honours a request's W3C traceparent header.\n");
    printf("                      Off by default; a slow or down collector costs requests\n");
    printf("                      nothing (davros_otlp_spans_dropped_total counts losses).\n");
    printf("  --debug-endpoints   Enable GET /debug/procs, /debug/loops, /debug/trace,\n");
    printf("                      /debug/runtime (host tuning advice), /debug/tail (a dial9\n");
    printf("                      trace of the scheduler) and /debug/dump: the server's\n");
    printf("                      libxtc runtime state. Off by default; behind --api-key.\n");
    printf("  --trace-requests    Record each generation request's path through the server\n");
    printf("                      (admission, queue, start, tokens, the device steps it\n");
    printf("                      shared, end) and serve it at GET /debug/trace?id=<id>\n");
    printf("                      (the response's id). Off by default; costs a lock per\n");
    printf("                      recorded event. Behind --api-key.\n");
    printf("  --web-ui <mode>     Web chat UI: auto (default, on with --server), on, off.\n");
    printf("  --max-tokens-limit <N> Per-request max_tokens cap (default: 0 = model\n");
    printf("                      context length). Generation flags above become the\n");
    printf("                      server defaults; requests/the web UI may override them.\n");
    printf("  --queue-size <N>    Let up to N chat requests wait (in order) while one is\n");
    printf("                      generating, instead of answering 429 (default: 0)\n");
    printf("  --queue-timeout <s> Seconds a queued request waits before giving up (120)\n");
    printf("  --max-queued-tokens <N> Answer a chat request 503 with Retry-After while an\n");
    printf("                      engine's requests that have not run their prompts yet\n");
    printf("                      hold N prompt tokens or more (a time-to-first-token\n");
    printf("                      bound: N = target seconds x prompt tokens/s; text counts\n");
    printf("                      4 bytes a token). Retry-After is the backlog over the\n");
    printf("                      engine's measured prompt rate, 1-60 s (default: 0 = off)\n");
    printf("  --client-timeout <s> Close a connection whose client sends or accepts nothing\n");
    printf("                      for this many seconds (default: %d); with --remote-layers,\n", DAVROS_CLIENT_TIMEOUT_DEFAULT);
    printf("                      also the wait for a worker's reply before it counts as lost\n");
    printf("  --max-connections <N> Client connections served at once; more wait to be\n");
    printf("                      accepted (default: %d). A kept-alive connection waiting\n",
           DAVROS_MAX_CONNECTIONS_DEFAULT);
    printf("                      for its next request is closed to make room for a new one.\n");
    printf("  --timeout-keep-alive <s> Keep a connection open this long after a reply for\n");
    printf("                      the client's next request (HTTP/1.1 keep-alive; default:\n");
    printf("                      %d, uvicorn's; 0 = close after every reply).\n",
           DAVROS_KEEPALIVE_TIMEOUT_DEFAULT);
    printf("  --keep-alive-requests <N> Requests one connection may carry (default: %d)\n",
           DAVROS_KEEPALIVE_REQUESTS_DEFAULT);
    printf("  --kv-events         Publish KV block events for an external KV-cache router:\n");
    printf("                      GET /v1/kv_events (SSE, vLLM's BlockStored / BlockRemoved /\n");
    printf("                      AllBlocksCleared as JSON) and GET /v1/kv_blocks (a snapshot).\n");
    printf("                      Any --parallel (without the paged KV: each slot's KV and\n");
    printf("                      prompt snapshot); behind --api-key.\n");
    printf("                      The events carry prompt token ids: every key holder can\n");
    printf("                      read every request's prompt.\n");
    printf("  --step-timeout <s>  Exit with an error when one generation step runs longer\n");
    printf("                      than this (a hung kernel); a supervisor restarts the\n");
    printf("                      process (default: %d; 0 = never). With\n",
           DAVROS_STEP_TIMEOUT_DEFAULT);
    printf("                      --isolate-engine the device process is killed and\n");
    printf("                      restarted instead, and the server keeps serving.\n");
    printf("  --isolate-engine    With a GPU --device and --server: run the device module\n");
    printf("                      (Vulkan, CUDA, HIP) in a child process, so a driver\n");
    printf("                      crash, a hung step or a lost GPU restarts that process,\n");
    printf("                      not the server (without it a lost GPU exits 70);\n");
    printf("                      running requests get a retryable 503, queued\n");
    printf("                      ones are kept. Each step waits for the device in the\n");
    printf("                      child, so the CPU does not prepare the next step while\n");
    printf("                      the GPU runs (see CHANGELOG for the cost). Up to 5\n");
    printf("                      restarts a minute; a 6th failure exits 70. A device\n");
    printf("                      list runs every GPU in the one child (one backend, no\n");
    printf("                      cpu entry); decoder models; Linux, macOS and the BSDs.\n");
    printf("                      Implies --placement single (any other is refused).\n");
    printf("  --parallel <N>      Serve up to N chat requests at once, batched into one\n");
    printf("                      forward pass per token (default: 1 = one at a time;\n");
    printf("                      max %d). Dense models only; others stay sequential.\n", DAVROS_PARALLEL_MAX);
    printf("  --max-batched-tokens <N> Tokens per batched pass: every active reply's next\n");
    printf("                      token, then chunks of waiting prompts, so no pass is\n");
    printf("                      larger (default: %d, %d with --device <gpu>, %d with\n",
           DAVROS_PARALLEL_BATCH_DEFAULT, DAVROS_PARALLEL_BATCH_GPU_DEFAULT,
           DAVROS_PARALLEL_BATCH_PREFILL_DEFAULT);
    printf("                      --device openvino, the prompt chunk it runs; twice the\n");
    printf("                      rows from which the MoE split's prompt steps stream, %d\n",
           PLACEMENT_SPLIT_ROWS_MIN);
    printf("                      to %d, for the split; --parallel-batch is the same;\n",
           PLACEMENT_SPLIT_ROWS_MAX);
    printf("                      256 on a GPU keeps a stream's token gaps shorter)\n");
    printf("  --prefill-budget <N> Rows of a batched pass that has a reply's next token in\n");
    printf("                      it: prompt chunks take what the replies leave, so a long\n");
    printf("                      prompt does not stretch the gap between a reply's tokens;\n");
    printf("                      a pass of prompts only still takes --max-batched-tokens\n");
    printf("                      (default %d on the CPU, 0 = none with --device <gpu>)\n",
           DAVROS_PREFILL_BUDGET_CPU_DEFAULT);
    printf("  --max-seqs <N>      Requests that get tokens in one batched pass, at most;\n");
    printf("                      oldest first, the others wait (default: 0 = all of --parallel)\n");
    printf("  --admission <mode>  When a --parallel request starts: estimate (the default)\n");
    printf("                      once the KV pool holds its prompt, growing as it generates;\n");
    printf("                      the newest is recomputed later if the pool runs out.\n");
    printf("                      reserve: only once the pool also holds its max_tokens beside\n");
    printf("                      what the running requests may grow to; none is recomputed.\n");
    printf("                      Mamba and Nemotron-H models and --device parts keep\n");
    printf("                      contiguous KV and always reserve (estimate is refused)\n");
    printf("  --engines <N>       Run N engines, each with its own scheduler, device thread,\n");
    printf("                      SIMD pool and 1/N of the KV budget, restarted on its own; a\n");
    printf("                      request goes to the engine its first user message hashes to\n");
    printf("                      while it has a free slot, else the least loaded (default: 1;\n");
    printf("                      max %d; CPU models served with --parallel >= 2, without\n", DAVROS_ENGINES_MAX);
    printf("                      --device; each engine's threads on cores of their own, one\n");
    printf("                      NUMA node's while it has room; one engine is faster on one\n");
    printf("                      socket)\n");
    printf("  --engine-threads <N> SIMD pool threads per engine (default: --threads / --engines)\n");
    printf("  --ui-title <name>   Brand name shown in the web UI (default: davros)\n");
    printf("  --ui-logo <m>       ascii (default: the block wordmark of --ui-title, as in the\n");
    printf("                      terminal banner; falls back to text for other letters) | text\n");
    printf("  --chat-format <f>   Prompt format for models without an embedded chat\n");
    printf("                      template: auto (default: llama3 or mistral when the\n");
    printf("                      vocabulary has their markers, else chatml, as\n");
    printf("                      llama-server), chatml, llama3, deepseek, mistral, plain\n");
    printf("  --prompt-cache <m>  on (default) | off: reuse the KV cache for the prompt\n");
    printf("                      prefix shared with the previous request (multi-turn\n");
    printf("                      chat skips re-reading the history). Per request:\n");
    printf("                      \"cache_prompt\": false.\n");
    printf("  --prompt-cache-mb <N> RAM for snapshots of several conversations' prompt\n");
    printf("                      KV so switching between them skips re-reading\n");
    printf("                      (default: 256, 0 = only the live conversation).\n");
    printf("                      With --parallel it also bounds the idle blocks the\n");
    printf("                      KV block cache keeps (0: idle blocks are reused first).\n");
    printf("  --prompt-cache-min-tokens <N> Shortest sequence worth storing (default 32)\n");
    printf("  --prompt-cache-admit <m> With --parallel, which idle blocks the KV block\n");
    printf("                      cache drops first: first (default) the least recently\n");
    printf("                      used; second: blocks no other request has read yet,\n");
    printf("                      so prompt prefixes many requests share outlast\n");
    printf("                      one-off prompts.\n");
    printf("  --tls-cert <pem>    Serve HTTPS (TLS 1.2+) on --port with this PEM certificate\n");
    printf("                      chain instead of plain HTTP; needs --tls-key.\n");
    printf("  --tls-key <pem>     PEM private key of --tls-cert (unencrypted). Read at start;\n");
    printf("                      restart to rotate. --host makes HTTPS reachable off-host.\n");
    printf("  --tls-session-tickets <s> Let an HTTPS client that reconnects resume its TLS\n");
    printf("                      session for this many seconds instead of a full handshake\n");
    printf("                      (TLS 1.3 tickets; a session cache for TLS 1.2). Default 0:\n");
    printf("                      off. The ticket key is this process's own and changes every\n");
    printf("                      <s> seconds; a ticket under the one before still resumes.\n");
    printf("  --kv-disk-dir <dir> Keep prompt KV checkpoints in DIR, one file each, so a\n");
    printf("                      restarted server (or another one on the same DIR)\n");
    printf("                      skips re-reading prompts it has seen (default: off)\n");
    printf("  --kv-disk-mb <N>    Disk budget for --kv-disk-dir in MiB (default 4096)\n");
    printf("  --static-dir <path> Serve the web UI from disk instead of the embedded\n");
    printf("                      bundle (dev mode, for iterating on webui/dist/).\n");

    printf("\nDistributed layers (pipeline across processes/machines):\n");
    printf("  --rpc-worker <port> Serve a layer range for one coordinator at a time, until\n");
    printf("                      SIGINT/SIGTERM. --client-timeout drops a silent one, and\n");
    printf("                      TCP keepalive one whose host is gone (about 10 s). On\n");
    printf("                      Linux one that stops reading its reply for 10 s is\n");
    printf("                      dropped too, whatever --client-timeout says.\n");
    printf("  --layers <A-B>      Layers [A, B) this worker runs (with --rpc-worker).\n");
    printf("  --rpc-bind-all      Worker listens on all interfaces (default: 127.0.0.1 only;\n");
    printf("                      the protocol has no authentication -- trusted LANs only).\n");
    printf("  --remote-layers <s> Coordinator: host:port@A-B[,host:port@C-D...] — run those\n");
    printf("                      layers on workers started with the same model file.\n");
    printf("  --remote-retry-s <s> When a worker is lost, reconnect for up to this many\n");
    printf("                      seconds and replay the tokens so far to rebuild its\n");
    printf("                      cache, then go on (default: %d; 0 = stop at once).\n", DIST_RETRY_S_DEFAULT);
    printf("                      At start-up, wait as long for a worker that is down\n");
    printf("                      or busy (default: %d s, past a worker's default\n", DAVROS_CLIENT_TIMEOUT_DEFAULT + 5);
    printf("                      --client-timeout; 0 = one attempt).\n");
    printf("  --remote-wire <f>   Activations between --remote-layers stages as f32 (exact,\n");
    printf("                      default), f16 (half the bytes) or q8 (a byte a value and\n");
    printf("                      a scale per 32: about a quarter). Workers from before\n");
    printf("                      2026-12-02 take f32 only.\n");
    printf("  --plan-layers <s>   Print a layer split proportional to each node's RAM in GB\n");
    printf("                      (e.g. 16,8,8 — first entry is this coordinator), then exit.\n");

    printf("\nMultimodal (vision):\n");
    printf("  --image <path>      Path to image file for multimodal queries (optional)\n");
    printf("  --vision <path>     Path to vision.bin encoder weights\n");
    printf("  --proj <path>       Path to projector.bin weights\n");
    printf("                      Both --vision and --proj required to use --image.\n");
    printf("                      Extract with: python tools/extract_multimodal.py\n");

    printf("\nMemory & RAG:\n");
    printf("  --memory-db <path>  Path to vector DB file for RAG memory.\n");
    printf("                      File is created if it does not exist.\n");

    printf("\nSpeculative decoding:\n");
    printf("  --draft-model <path> Path to a small GGUF draft model. Disabled by default --\n");
    printf("                      this is the ONLY way to enable speculative decoding;\n");
    printf("                      there is no default/embedded draft model. The draft\n");
    printf("                      model must share the verifier's tokenizer (same\n");
    printf("                      vocab_size) and be GGUF (native .bin models cannot be\n");
    printf("                      used as a draft). Qwen3.5/3.6 and Qwen4 (linear attention)\n");
    printf("                      draft and verify in the server (--parallel 2 or more)\n");
    printf("                      only; Mamba, Nemotron-H and RWKV-7 are refused. For\n");
    printf("                      Qwen4, the model's MTP block file (mtp-*.gguf) drafts too.\n");
    printf("                      So does a DFlash draft (a llama.cpp 'dflash' GGUF made for\n");
    printf("                      the model), in the server, on the CPU.\n");
    printf("  --draft-threads <N> With --draft-model beside a --gpu-layers split or\n");
    printf("                      --placement data: a pool of N threads of its own for the\n");
    printf("                      draft, since the CPU part holds the main one; only when N\n");
    printf("                      cores are left beside --threads (default 0: no draft\n");
    printf("                      beside a CPU part)\n");
    printf("  --spec-length <int> Tokens drafted per round (--draft-model) or per step\n");
    printf("                      (--spec ngram, at most 8 in the server); --spec-tokens is\n");
    printf("                      the same (default: 5)\n");
    printf("  --spec <m>          auto (default) | ngram | off: with --server --parallel,\n");
    printf("                      requests draft tokens from their own text (prompt lookup)\n");
    printf("                      and keep those the model would have chosen, as many per\n");
    printf("                      step as pays; the text is the same. auto: ngram with a GPU\n");
    printf("                      --device, off on the CPU. A request sets \"speculative\"\n");
    printf("                      (true or false) itself\n");

    printf("\nLoRA adapters:\n");
    printf("  --lora <path>       Path to a .lora.bin adapter every request runs. Disabled\n");
    printf("                      by default. The adapter must have\n");
    printf("                      been built for this exact base model (n_layers, dim,\n");
    printf("                      hidden_dim all checked at load time).\n");
    printf("  --lora <name>=<path> With --server, repeatable (up to %d): load an adapter\n", CLI_MAX_LORAS);
    printf("                      under a name; a request picks it with \"model\":\n");
    printf("                      \"<model>:<name>\" or \"<name>\", or \"lora\": \"<name>\", and\n");
    printf("                      requests with different adapters share a batch. More at\n");
    printf("                      run time: POST /v1/lora/load {\"name\",\"path\"},\n");
    printf("                      /v1/lora/unload; \"replace\": true swaps a loaded adapter\n");
    printf("                      while requests run.\n");
    printf("  --lora-dir <dir>    With --server: POST /v1/lora/load may load .lora.bin files\n");
    printf("                      from this directory (by file name). Unset: refused.\n");
    printf("                      Adapters given with --lora stay loaded (unload: 409).\n");
    printf("  --lora-max <N>      With --server: adapters loaded at once, startup and run\n");
    printf("                      time together (default %d); a load past it answers 409.\n",
           DAVROS_LORA_MAX_DEFAULT);
    printf("                      Scope: the\n");
    printf("                      generic dense/GQA attention/FFN path only -- not MLA,\n");
    printf("                      Qwen3-MoE, Qwen3.5/3.6 hybrid, or MoE-FFN layers.\n");

    printf("\nSeveral models (--server; a request's \"model\" picks one; with these flags a name\n");
    printf("that is not served, not in --models-dir and not --model's answers 404):\n");
    printf("  --serve-model <name>=<path>[,draft=<path>][,device=<D>][,ngl=<N>][,placement=<M>]\n");
    printf("                [,ctx_size=<N>]\n");
    printf("                      Repeatable (up to %d): also serve this GGUF or HF\n",
           CLI_MAX_SERVED_MODELS);
    printf("                      directory under name, on its own engine of --parallel\n");
    printf("                      slots (2 or more); never unloaded. draft=: its own draft\n");
    printf("                      model (same vocabulary), as --draft-model is the\n");
    printf("                      primary's. device=, ngl=, placement=: its own --device,\n");
    printf("                      --gpu-layers and --placement (default: the CPU), sized to\n");
    printf("                      what the device has free after --model's parts, on\n");
    printf("                      device threads of its own. ctx_size=: its context\n");
    printf("                      (default --ctx-size, else auto from the free RAM left\n");
    printf("                      and --models-memory-mb, at most its trained length).\n");
    printf("                      No images on it\n");
    printf("                      (--spec ngram drafts without draft=, best_of\n");
    printf("                      and mcts run on its slot 0; --control-vector files that\n");
    printf("                      fit it steer it by name). Its LoRA\n");
    printf("                      adapters load from --lora-dir with\n");
    printf("                      POST /v1/lora/load {\"model\": \"<name>\", ...}.\n");
    printf("  --models-dir <dir>  A request for \"model\": \"<name>\" loads <dir>/<name>.gguf\n");
    printf("                      (else the HF directory <dir>/<name>/) on first use;\n");
    printf("                      POST /v1/models/load {\"name\",\"path\"?, \"replace\"?,\n");
    printf("                      \"draft\"?, \"device\"?, \"ngl\"?, \"placement\"?,\n");
    printf("                      \"ctx_size\"?} loads or\n");
    printf("                      swaps one (on the CPU unless it names a device),\n");
    printf("                      /v1/models/unload removes it (and frees its device memory)\n");
    printf("                      (any --api-key holder may: there is no separate key)\n");
    printf("  --keep-alive <s>    Run-time models idle this long unload (default %d; 0 never)\n",
           DAVROS_KEEP_ALIVE_DEFAULT_S);
    printf("  --models-memory-mb <N> Memory for the served models together (default 0: the\n");
    printf("                      free RAM at start); a load past it unloads idle ones\n");
    printf("                      (least recently used) or answers 409\n");

    printf("\nActivation steering (llama.cpp control vectors, GGUF direction.N tensors):\n");
    printf("  --control-vector <f[,f...]>   Add each control vector after its layer, scale 1.\n");
    printf("  --control-vector-scaled <f:s[,f:s...]>  The same with scale s each (repeatable).\n");
    printf("  --control-vector-layer-range <a> <b>  Apply them to layers a..b only (0-based,\n");
    printf("                      inclusive; default: every layer). Server requests may pick\n");
    printf("                      one by name with \"steering\": {\"vector\", \"scale\", \"mode\"}.\n");

    printf("\nOutput:\n");
    printf("  --color <mode>      Color output: auto (default), always, never.\n");
    printf("                      auto respects the NO_COLOR env var and disables\n");
    printf("                      color when stdout isn't a terminal.\n");
    printf("  --verbose           Enable verbose logging (and --log-level debug)\n");
    printf("  --log-level <l>     Diagnostics on stderr at this level and above: error, warn,\n");
    printf("                      info (default) or debug (--verbose output)\n");
    printf("  --dump-tensors <f>  Write intermediate tensor stats to a CSV file\n");
    printf("  --version, -v       Print version and the SIMD backend for this CPU, then exit.\n");
    printf("  --help, -h          Print this help and exit.\n");

    printf("\nUpdates (notify only -- nothing is downloaded or installed):\n");
    printf("  --check-update      Check for a newer release now, print the result, exit\n");
    printf("                      (0 up to date/unknown, 3 update available, 1 error).\n");
    printf("  --no-update-check   Never check. Also: DAVROS_NO_UPDATE_CHECK=1, DO_NOT_TRACK=1;\n");
    printf("                      always off when CI is set. Otherwise interactive runs and\n");
    printf("                      --server check in the background at most once per\n");
    printf("                      --update-interval (sends only a User-Agent with the version).\n");
    printf("  --update-interval <h> Hours between checks (default %d, 0 = off).\n", UPDATE_DEFAULT_INTERVAL_H);
    printf("  --update-channel <c> auto (default: pre-releases while on 0.x) | stable | prerelease\n");
    printf("  --update-repo <o/n> Releases source (default: upstream; forks set their own).\n");
    printf("  --update-api <url>  Releases API base (default %s;\n"
           "                      GitHub: https://api.github.com).\n", UPDATE_DEFAULT_API_BASE);

    printf("\nExamples:\n");
    printf("  %s --model models/smollm2.gguf --prompt \"What is the capital of France?\"\n", prog_name);
    printf("  %s --model models/smollm2.gguf --threads 4          # interactive REPL\n", prog_name);
    printf("  %s --model models/smollm2.gguf --server --port 8080 --cors --cors-origin \"*\"\n", prog_name);
}

/* One --device entry: cpu, vulkan, vulkan:N, cuda, cuda:N, hip or hip:N. */
static int device_item_ok(const char *s, size_t len) {
    static const char *const names[4] = { "cpu", "vulkan", "cuda", "hip" };
    for (int k = 0; k < 4; k++) {
        size_t n = strlen(names[k]);
        if (len < n || strncmp(s, names[k], n) != 0) continue;
        if (len == n) return 1;
        if (k == 0 || s[n] != ':' || len == n + 1) return 0;
        for (size_t i = n + 1; i < len; i++)
            if (s[i] < '0' || s[i] > '9') return 0;
        return len - n - 1 <= 3;
    }
    return 0;
}

int device_spec_ok(const char *s) {
    /* cpu-isolated: the CPU backend behind --isolate-engine's child
     * process, for tests of that path on hosts with no GPU. Not
     * documented: tests only. */
    if (s && strcmp(s, "cpu-isolated") == 0) return 1;
    /* A prefill device (openvino, openvino:NPU, openvino:1) stands alone:
     * it runs prompt chunks beside the CPU, not a range of layers. */
    if (s && strncmp(s, "openvino", 8) == 0 && (!s[8] || (s[8] == ':' && s[9] && !strchr(s, ','))))
        return 1;
    int n = 0;
    while (s && *s) {
        const char *c = strchr(s, ',');
        size_t len = c ? (size_t)(c - s) : strlen(s);
        if (!device_item_ok(s, len) || ++n > 16) return 0;
        if (n > 1 && len == 3 && strncmp(s, "cpu", 3) == 0) return 0;   /* cpu first, if listed */
        if (c && !c[1]) return 0;
        s = c ? c + 1 : NULL;
    }
    return n > 0;
}

const char *device_spec_refusal(const char *s) {
    if (!device_spec_gpu_npu(s)) return NULL;
    return "--device with a GPU and openvino together is not supported: on Lunar Lake the NPU "
           "beside the Arc was measured to lose "
           "(docs/reports/npu-arc-contention-wini-2026-12-10.md); use one of them";
}

int device_spec_gpu_npu(const char *s) {
    if (!s || !strchr(s, ',')) return 0;
    int gpu = 0, npu = 0;
    while (*s) {
        const char *c = strchr(s, ',');
        size_t len = c ? (size_t)(c - s) : strlen(s);
        char item[48];
        if (len >= sizeof(item)) return 0;
        memcpy(item, s, len);
        item[len] = '\0';
        if (device_spec_ok(item) && strncmp(item, "openvino", 8) == 0) npu = 1;
        else if (device_item_ok(s, len) && strncmp(s, "cpu", 3) != 0) gpu = 1;
        if (!c) break;
        s = c + 1;
    }
    return gpu && npu;
}

int layer_list_parse(const char *s, int *layers, int cap) {
    int n = 0;
    while (s && *s) {
        char *end = NULL;
        long v = strtol(s, &end, 10);
        if (end == s || v < 0 || v > 1000000 || n >= cap || (*end != ',' && *end != '\0')) return -1;
        layers[n++] = (int)v;
        if (*end == ',' && !end[1]) return -1;
        s = *end ? end + 1 : NULL;
    }
    return n;
}

int gpu_layers_parse(const char *v, int *gpu_layers, int *list, int cap, int *n_list) {
    char *end = NULL;
    long n = strtol(v, &end, 10);
    *n_list = 0;
    if (strcmp(v, "all") == 0) *gpu_layers = GPU_LAYERS_ALL;
    else if (strcmp(v, "auto") == 0) *gpu_layers = GPU_LAYERS_UNSET;
    else if (end != v && *end == '\0' && n >= 0 && n <= 1000000) *gpu_layers = (int)n;
    else if (strchr(v, ',') && (*n_list = layer_list_parse(v, list, cap)) > 1)
        *gpu_layers = GPU_LAYERS_UNSET;
    else {
        *n_list = 0;
        return -1;
    }
    return 0;
}

int placement_ok(const char *v) {
    return strcmp(v, "auto") == 0 || strcmp(v, "single") == 0 || strcmp(v, "data") == 0 ||
           strcmp(v, "layers") == 0;
}

/* Adds the comma-separated control vectors of list, each "file" (scale 1)
 * or, when scaled, "file:scale". Returns 0, or -1 (printed). */
static int add_cvecs(CliArgs *args, const char *list, int scaled) {
    const char *p = list;
    while (*p) {
        const char *e = strchr(p, ',');
        size_t n = e ? (size_t)(e - p) : strlen(p);
        if (args->n_cvec >= STEER_MAX_VECTORS) {
            fprintf(stderr, "Error: at most %d control vectors\n", STEER_MAX_VECTORS);
            return -1;
        }
        char item[512];
        if (n == 0 || n >= sizeof(item)) {
            fprintf(stderr, "Error: --control-vector%s: empty or too long entry\n", scaled ? "-scaled" : "");
            return -1;
        }
        memcpy(item, p, n);
        item[n] = '\0';
        float scale = 1.0f;
        if (scaled) {
            char *colon = strrchr(item, ':'), *end = NULL;
            if (colon) scale = strtof(colon + 1, &end);
            if (!colon || end == colon + 1 || *end || !(scale >= -STEER_MAX_SCALE && scale <= STEER_MAX_SCALE)) {
                fprintf(stderr, "Error: --control-vector-scaled wants FILE:SCALE with a finite SCALE in "
                                "[-1000, 1000], got '%s'\n", item);
                return -1;
            }
            *colon = '\0';
        }
        snprintf(args->cvec_path[args->n_cvec], sizeof(args->cvec_path[0]), "%s", item);
        args->cvec_scale[args->n_cvec++] = scale;
        p += n;
        if (*p == ',') p++;
    }
    return 0;
}

TernaryError parse_args(CliArgs *args, int argc, char **argv) {
    if (!args) return TN_ERR_INVALID_CONFIG;

    /* Every field starts zeroed (NULL, false, 0): callers pass an
     * uninitialised struct, and a field with no default line below would
     * otherwise read whatever was on the stack. */
    memset(args, 0, sizeof(*args));
    // Set defaults
    args->model_path = NULL;
    args->tokenizer_path = NULL;
    args->prompt = NULL;
    args->image_path = NULL;
    args->vision_path = NULL;
    args->proj_path = NULL;
    args->memory_db_path = NULL;
    args->temperature = 0.7f;
    args->top_p = 0.9f;
    args->max_tokens = 512;
    args->num_threads = 0; // auto
    args->enable_reasoning = false;
    args->json_mode = false;
    args->raw_prompt = false;
    args->repl_single_turn = false;
    args->ignore_eos = false;
    args->rope_layout = -1;
    args->perplexity_file = NULL;
    args->eval_vectors = NULL;
    args->embed_text = NULL;
    args->ppl_ctx = 512;
    args->ppl_chunks = 0;
    args->imatrix_collect = NULL;
    args->imatrix_out = NULL;
    args->fit = args->fit_target = args->fit_cache = NULL;
    args->fit_sens = args->fit_imatrix = args->fit_codes = args->fit_measure = args->fit_calib = NULL;
    args->fit_cache_mb = 0;
    args->device_cache_mb = -1;
    args->verbose = false;
    args->log_level = XTC_LOG_INFO;
    args->seed = -1;
    args->classifier_override = -1; // auto (BF16)
    args->simd_override = NULL;     // auto
    args->calibrate = false;
    args->show_version = false;
    args->check_update = false;
    args->no_update_check = false;
    args->update_repo = NULL;
    args->update_api = NULL;
    args->update_interval_h = -1;
    args->update_channel = UPDATE_CHANNEL_AUTO;
    args->dump_tensors_path = NULL;
    args->server_mode = 0;
    args->server_port = 8080;
    args->cors_enabled = false;
    args->num_cors_origins = 0;
    args->api_key = NULL;
    args->metrics_enabled = false;
    args->otlp_endpoint = NULL;
    args->debug_endpoints = false;
    args->trace_requests = false;
    args->static_dir = NULL;
    args->tls_cert = NULL;
    args->tls_key = NULL;
    args->cvec_l0 = args->cvec_l1 = -1;
    args->web_ui_mode = WEBUI_MODE_AUTO;
    args->color_mode = TN_COLOR_AUTO;
    args->draft_model_path = NULL; /* disabled by default -- the ONLY way to enable
                                       speculative decoding is --draft-model */
    args->spec_length = 5;
    args->spec_ngram = -1;   /* auto */
    args->lora_path = NULL; /* disabled by default -- the ONLY way to enable a
                                LoRA adapter is --lora */
    {
        SamplerSettings ss;
        sampler_settings_default(&ss);
        args->top_k = ss.top_k;
        args->min_p = ss.min_p;
        args->repeat_penalty = ss.repetition_penalty;
        args->presence_penalty = ss.presence_penalty;
        args->frequency_penalty = ss.frequency_penalty;
        args->repeat_last_n = ss.penalty_last_n;
    }
    args->system_prompt = NULL;
    args->chat_template_file = NULL;
    args->no_request_template = false;
    args->n_stop = 0;
    args->max_tokens_limit = 0;
    args->watermark = false;
    args->watermark_key = NULL;
    args->watermark_gamma = WATERMARK_DEFAULT_GAMMA;
    args->watermark_delta = WATERMARK_DEFAULT_DELTA;
    args->watermark_detect = NULL;
    args->ui_title = NULL;
    args->ui_logo = 0;
    args->chat_format = -1;
    args->best_of = 1;
    args->queue_size = 0;
    args->max_queued_tokens = 0;
    args->rpc_worker_port = 0;
    args->worker_layers = NULL;
    args->rpc_bind_all = false;
    args->remote_layers = NULL;
    args->remote_retry_s = DIST_RETRY_S_DEFAULT;
    args->plan_layers = NULL;
    args->queue_timeout_s = 120;
    args->client_timeout_s = DAVROS_CLIENT_TIMEOUT_DEFAULT;
    args->max_connections = DAVROS_MAX_CONNECTIONS_DEFAULT;
    args->keepalive_timeout_s = DAVROS_KEEPALIVE_TIMEOUT_DEFAULT;
    args->keepalive_requests = DAVROS_KEEPALIVE_REQUESTS_DEFAULT;
    args->step_timeout_s = DAVROS_STEP_TIMEOUT_DEFAULT;
    args->isolate_engine = false;
    args->encoder_max_tokens = DAVROS_ENCODER_MAX_TOKENS_DEFAULT;
    args->parallel = 1;
    args->parallel_batch = 0;   /* unset: 128, or 512 with a GPU device (main.c) */
    args->max_seqs = 0;
    args->prefill_budget = -1;   /* auto: args_prefill_budget */
    args->admission = -1;   /* unset: estimate where the KV is paged */
    args->engines = 1;
    args->engine_threads = 0;
    args->best_of_max = BEST_OF_MAX_DEFAULT;
    args->max_n = CHAT_MAX_N_DEFAULT;
    args->reasoning_format = REASONING_FORMAT_DEEPSEEK;
    args->reasoning_budget = -1;
    args->grammar_memory_mb = DAVROS_GRAMMAR_MEMORY_MB_DEFAULT;
    args->lora_max = DAVROS_LORA_MAX_DEFAULT;
    args->keep_alive_s = DAVROS_KEEP_ALIVE_DEFAULT_S;
    memset(&args->mcts, 0, sizeof(args->mcts));
    args->mcts_max = 64;
    args->prm_path = args->prm_format = args->prm_good = args->prm_bad = NULL;
    args->prompt_cache = true;
    args->prompt_cache_mb = 256;
    args->prompt_cache_min_tokens = 32;
    args->prompt_cache_admit_second = false;
    args->kv_disk_dir = NULL;
    args->kv_disk_mb = 4096;
    args->expert_stream = false;
    args->expert_cache_mb = 0;
    args->expert_prefetch = false;
    args->expert_hotlist = NULL;
    args->ctx_size = 0;
    args->kv_type = 0;
    args->kv_offload_dir = NULL;
    args->attn_kernel = NULL;
    args->attn_tile = 0;
    args->attn_parallel_min_ctx = ATTN_PARALLEL_MIN_CTX_DEFAULT;
    args->kv_ram_fraction = 0.0f;
    args->gpu_layers = GPU_LAYERS_UNSET;
    args->tensor_parallel = 1;
    args->cpu_moe = CPU_MOE_UNSET;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            args->model_path = argv[++i];
        } else if (strcmp(argv[i], "--tokenizer") == 0 && i + 1 < argc) {
            args->tokenizer_path = argv[++i];
        } else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) {
            args->prompt = argv[++i];
        } else if (strcmp(argv[i], "--image") == 0 && i + 1 < argc) {
            args->image_path = argv[++i];
        } else if (strcmp(argv[i], "--vision") == 0 && i + 1 < argc) {
            args->vision_path = argv[++i];
        } else if (strcmp(argv[i], "--proj") == 0 && i + 1 < argc) {
            args->proj_path = argv[++i];
        } else if (strcmp(argv[i], "--temperature") == 0 && i + 1 < argc) {
            args->temperature = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) {
            args->top_p = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) {
            args->max_tokens = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            args->num_threads = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            args->seed = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) {
            args->top_k = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--min-p") == 0 && i + 1 < argc) {
            args->min_p = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--repeat-penalty") == 0 && i + 1 < argc) {
            args->repeat_penalty = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--presence-penalty") == 0 && i + 1 < argc) {
            args->presence_penalty = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--frequency-penalty") == 0 && i + 1 < argc) {
            args->frequency_penalty = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--repeat-last-n") == 0 && i + 1 < argc) {
            args->repeat_last_n = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--system-prompt") == 0 && i + 1 < argc) {
            args->system_prompt = argv[++i];
        } else if (strcmp(argv[i], "--no-request-template") == 0) {
            args->no_request_template = true;
        } else if (strcmp(argv[i], "--no-config-write") == 0) {
            args->no_config_write = true;
        } else if (strcmp(argv[i], "--chat-template-file") == 0 && i + 1 < argc) {
            args->chat_template_file = argv[++i];
        } else if (strcmp(argv[i], "--stop") == 0 && i + 1 < argc) {
            if (args->n_stop >= GEN_MAX_STOP) {
                fprintf(stderr, "Error: too many --stop values (max %d)\n", GEN_MAX_STOP);
                return TN_ERR_INVALID_CONFIG;
            }
            args->stop[args->n_stop++] = argv[++i];
        } else if (strcmp(argv[i], "--max-tokens-limit") == 0 && i + 1 < argc) {
            args->max_tokens_limit = atoi(argv[++i]);
            if (args->max_tokens_limit < 0) {
                fprintf(stderr, "Error: --max-tokens-limit must be >= 0\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--watermark") == 0) {
            args->watermark = true;
        } else if (strcmp(argv[i], "--watermark-key") == 0 && i + 1 < argc) {
            args->watermark_key = argv[++i];
        } else if (strcmp(argv[i], "--watermark-gamma") == 0 && i + 1 < argc) {
            args->watermark_gamma = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--watermark-delta") == 0 && i + 1 < argc) {
            args->watermark_delta = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--perplexity") == 0 && i + 1 < argc) {
            args->perplexity_file = argv[++i];
        } else if (strcmp(argv[i], "--eval-vectors") == 0 && i + 1 < argc) {
            args->eval_vectors = argv[++i];
        } else if (strcmp(argv[i], "--imatrix-collect") == 0 && i + 1 < argc) {
            args->imatrix_collect = argv[++i];
        } else if (strcmp(argv[i], "--imatrix-out") == 0 && i + 1 < argc) {
            args->imatrix_out = argv[++i];
        } else if (strcmp(argv[i], "--fit") == 0 && i + 1 < argc) {
            args->fit = argv[++i];
        } else if (strcmp(argv[i], "--fit-target") == 0 && i + 1 < argc) {
            args->fit_target = argv[++i];
        } else if (strcmp(argv[i], "--fit-cache") == 0 && i + 1 < argc) {
            args->fit_cache = argv[++i];
        } else if (strcmp(argv[i], "--fit-cache-mb") == 0 && i + 1 < argc) {
            args->fit_cache_mb = atoi(argv[++i]);
            if (args->fit_cache_mb < 1) {
                fprintf(stderr, "Error: --fit-cache-mb must be >= 1\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--fit-sens") == 0 && i + 1 < argc) {
            args->fit_sens = argv[++i];
        } else if (strcmp(argv[i], "--fit-imatrix") == 0 && i + 1 < argc) {
            args->fit_imatrix = argv[++i];
        } else if (strcmp(argv[i], "--fit-codes") == 0 && i + 1 < argc) {
            args->fit_codes = argv[++i];
        } else if (strcmp(argv[i], "--fit-measure") == 0 && i + 1 < argc) {
            args->fit_measure = argv[++i];
        } else if (strcmp(argv[i], "--fit-calib") == 0 && i + 1 < argc) {
            args->fit_calib = argv[++i];
        } else if (strcmp(argv[i], "--embed") == 0 && i + 1 < argc) {
            args->embed_text = argv[++i];
        } else if (strcmp(argv[i], "--ppl-ctx") == 0 && i + 1 < argc) {
            args->ppl_ctx = atoi(argv[++i]);
            if (args->ppl_ctx < 4) {
                fprintf(stderr, "Error: --ppl-ctx must be >= 4\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--ppl-chunks") == 0 && i + 1 < argc) {
            args->ppl_chunks = atoi(argv[++i]);
            if (args->ppl_chunks < 0) {
                fprintf(stderr, "Error: --ppl-chunks must be >= 0\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--rope-layout") == 0 && i + 1 < argc) {
            const char *m = argv[++i];
            args->rope_layout = strcmp(m, "auto") == 0 ? -1 : rope_layout_parse(m);
            if (strcmp(m, "auto") != 0 && args->rope_layout < 0) {
                fprintf(stderr, "Error: --rope-layout must be auto, norm or neox\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--attn-kernel") == 0 && i + 1 < argc) {
            args->attn_kernel = argv[++i];
            if (attn_kernel_parse(args->attn_kernel) < 0) {
                fprintf(stderr, "Error: --attn-kernel must be standard or tiled\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--attn-tile") == 0 && i + 1 < argc) {
            args->attn_tile = atoi(argv[++i]);
            if (args->attn_tile < 0) {
                fprintf(stderr, "Error: --attn-tile must be >= 0\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--attn-parallel-min-ctx") == 0 && i + 1 < argc) {
            args->attn_parallel_min_ctx = atoi(argv[++i]);
            if (args->attn_parallel_min_ctx < 0) {
                fprintf(stderr, "Error: --attn-parallel-min-ctx must be >= 0\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            args->device = argv[++i];
            const char *why = device_spec_refusal(args->device);
            if (why) {
                fprintf(stderr, "Error: %s\n", why);
                return TN_ERR_INVALID_CONFIG;
            }
            if (!device_spec_ok(args->device)) {
                fprintf(stderr, "Error: --device must be cpu, vulkan, vulkan:N, cuda, cuda:N, hip or "
                        "hip:N, or a comma list of 2 to 16 of them (cpu first, if listed), or "
                        "openvino[:NPU|GPU|CPU|N] alone\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if ((strcmp(argv[i], "--gpu-layers") == 0 ||
                    strcmp(argv[i], "--n-gpu-layers") == 0 || strcmp(argv[i], "-ngl") == 0) &&
                   i + 1 < argc) {
            const char *v = argv[++i];
            args->gpu_layers_str = v;
            if (gpu_layers_parse(v, &args->gpu_layers, args->gpu_layer_list, 16,
                                 &args->gpu_layer_n) != 0) {
                fprintf(stderr, "Error: --gpu-layers must be a number of layers (0 or more), "
                        "all, auto, or one count per --device list entry (n1,n2,...)\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--tensor-parallel") == 0 && i + 1 < argc) {
            const char *v = argv[++i];
            char *end = NULL;
            long n = strtol(v, &end, 10);
            if (end == v || *end != '\0' || n < 1 || n > DV_TP_MAX) {
                fprintf(stderr, "Error: --tensor-parallel must be 1 to " DV_TP_MAX_STR
                                " (GPUs per group)\n");
                return TN_ERR_INVALID_CONFIG;
            }
            args->tensor_parallel = (int)n;
        } else if (strcmp(argv[i], "--placement-reprobe") == 0) {
            args->placement_reprobe = true;
        } else if ((strcmp(argv[i], "--override-tensor") == 0 || strcmp(argv[i], "-ot") == 0) &&
                   i + 1 < argc) {
            if (args->n_override_tensor >= 16) {
                fprintf(stderr, "Error: --override-tensor: at most 16 of them (each may hold a "
                        "comma list)\n");
                return TN_ERR_INVALID_CONFIG;
            }
            args->override_tensor[args->n_override_tensor++] = argv[++i];
        } else if (strcmp(argv[i], "--moe-cache-mib") == 0 && i + 1 < argc) {
            const char *v = argv[++i];
            char *end = NULL;
            long n = strtol(v, &end, 10);
            if (strcmp(v, "auto") == 0) {
                args->moe_cache_mib = MOE_CACHE_AUTO;
            } else if (end == v || *end != '\0' || n < 0 || n > 16L * 1024 * 1024) {
                fprintf(stderr, "Error: --moe-cache-mib must be a size in MiB (0 or more) or "
                        "auto\n");
                return TN_ERR_INVALID_CONFIG;
            } else {
                args->moe_cache_mib = n;
            }
        } else if (strcmp(argv[i], "--cpu-moe") == 0) {
            args->cpu_moe = CPU_MOE_ALL;
        } else if (strcmp(argv[i], "--n-cpu-moe") == 0 && i + 1 < argc) {
            const char *v = argv[++i];
            char *end = NULL;
            long n = strtol(v, &end, 10);
            if (end == v || *end != '\0' || n < 0 || n > 1000000) {
                fprintf(stderr, "Error: --n-cpu-moe must be a number of layers (0 or more)\n");
                return TN_ERR_INVALID_CONFIG;
            }
            args->cpu_moe = (int)n;
        } else if (strcmp(argv[i], "--placement") == 0 && i + 1 < argc) {
            args->placement = argv[++i];
            if (!placement_ok(args->placement)) {
                fprintf(stderr, "Error: --placement must be auto, single, data or layers\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--gpu-attention") == 0 && i + 1 < argc) {
            args->gpu_attention = argv[++i];
            if (strcmp(args->gpu_attention, "head") != 0 && strcmp(args->gpu_attention, "gqa") != 0) {
                fprintf(stderr, "Error: --gpu-attention must be head or gqa\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--device-cache-mb") == 0 && i + 1 < argc) {
            args->device_cache_mb = atoll(argv[++i]);
            if (args->device_cache_mb < 0 || args->device_cache_mb > 1LL << 40) {
                fprintf(stderr, "Error: --device-cache-mb must be 0..%lld\n", 1LL << 40);
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--kv-type") == 0 && i + 1 < argc) {
            args->kv_type = kv_type_parse(argv[++i]);
            if (args->kv_type < 0) {
                fprintf(stderr, "Error: --kv-type must be f32, i8 or i4\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--expert-stream") == 0) {
            args->expert_stream = true;
        } else if (strcmp(argv[i], "--expert-cache-mb") == 0 && i + 1 < argc) {
            args->expert_cache_mb = atoi(argv[++i]);
            if (args->expert_cache_mb < 0) {
                fprintf(stderr, "Error: --expert-cache-mb must be >= 0\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--expert-prefetch") == 0 && i + 1 < argc) {
            const char *mode = argv[++i];
            if (strcmp(mode, "on") == 0) args->expert_prefetch = true;
            else if (strcmp(mode, "off") == 0) args->expert_prefetch = false;
            else {
                fprintf(stderr, "Error: --expert-prefetch must be on or off\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--expert-hotlist") == 0 && i + 1 < argc) {
            args->expert_hotlist = argv[++i];
        } else if (strcmp(argv[i], "--kv-offload") == 0 && i + 1 < argc) {
            args->kv_offload_dir = argv[++i];
        } else if (strcmp(argv[i], "--ctx-size") == 0 && i + 1 < argc) {
            args->ctx_size = atoi(argv[++i]);
            if (args->ctx_size < 0) {
                fprintf(stderr, "Error: --ctx-size must be >= 0\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--kv-ram-fraction") == 0 && i + 1 < argc) {
            args->kv_ram_fraction = (float)atof(argv[++i]);
            if (!(args->kv_ram_fraction > 0.0f && args->kv_ram_fraction <= 0.95f)) {
                fprintf(stderr, "Error: --kv-ram-fraction must be in (0, 0.95]\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--prompt-cache-mb") == 0 && i + 1 < argc) {
            args->prompt_cache_mb = atoi(argv[++i]);
            if (args->prompt_cache_mb < 0) {
                fprintf(stderr, "Error: --prompt-cache-mb must be >= 0\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--prompt-cache-min-tokens") == 0 && i + 1 < argc) {
            args->prompt_cache_min_tokens = atoi(argv[++i]);
            if (args->prompt_cache_min_tokens < 1) {
                fprintf(stderr, "Error: --prompt-cache-min-tokens must be >= 1\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--kv-disk-dir") == 0 && i + 1 < argc) {
            args->kv_disk_dir = argv[++i];
        } else if (strcmp(argv[i], "--kv-disk-mb") == 0 && i + 1 < argc) {
            args->kv_disk_mb = atoi(argv[++i]);
            if (args->kv_disk_mb < 1) {
                fprintf(stderr, "Error: --kv-disk-mb must be >= 1\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--prompt-cache-admit") == 0 && i + 1 < argc) {
            const char *mode = argv[++i];
            if (strcmp(mode, "first") == 0) args->prompt_cache_admit_second = false;
            else if (strcmp(mode, "second") == 0) args->prompt_cache_admit_second = true;
            else {
                fprintf(stderr, "Error: --prompt-cache-admit must be first or second\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--prompt-cache") == 0 && i + 1 < argc) {
            const char *mode = argv[++i];
            if (strcmp(mode, "on") == 0) args->prompt_cache = true;
            else if (strcmp(mode, "off") == 0) args->prompt_cache = false;
            else {
                fprintf(stderr, "Error: --prompt-cache must be on or off\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--rpc-worker") == 0 && i + 1 < argc) {
            args->rpc_worker_port = atoi(argv[++i]);
            if (args->rpc_worker_port <= 0 || args->rpc_worker_port > 65535) {
                fprintf(stderr, "Error: --rpc-worker must be a port 1-65535\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--layers") == 0 && i + 1 < argc) {
            args->worker_layers = argv[++i];
        } else if (strcmp(argv[i], "--rpc-bind-all") == 0) {
            args->rpc_bind_all = true;
        } else if (strcmp(argv[i], "--remote-layers") == 0 && i + 1 < argc) {
            args->remote_layers = argv[++i];
        } else if (strcmp(argv[i], "--remote-retry-s") == 0 && i + 1 < argc) {
            args->remote_retry_s = atoi(argv[++i]);
            args->remote_retry_set = true;
            if (args->remote_retry_s < 0 || args->remote_retry_s > DIST_RETRY_S_MAX) {
                fprintf(stderr, "Error: --remote-retry-s must be 0..%d seconds\n", DIST_RETRY_S_MAX);
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--remote-wire") == 0 && i + 1 < argc) {
            const char *f = argv[++i];
            args->remote_wire = strcmp(f, "f32") == 0 ? RPC_WIRE_F32
                              : strcmp(f, "f16") == 0 ? RPC_WIRE_F16
                              : strcmp(f, "q8") == 0  ? RPC_WIRE_Q8 : -1;
            if (args->remote_wire < 0) {
                fprintf(stderr, "Error: --remote-wire must be f32, f16 or q8 (got '%s')\n", f);
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--plan-layers") == 0 && i + 1 < argc) {
            args->plan_layers = argv[++i];
        } else if (strcmp(argv[i], "--queue-size") == 0 && i + 1 < argc) {
            args->queue_size = atoi(argv[++i]);
            if (args->queue_size < 0) {
                fprintf(stderr, "Error: --queue-size must be >= 0\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--max-queued-tokens") == 0 && i + 1 < argc) {
            char *end = NULL;
            args->max_queued_tokens = strtoll(argv[++i], &end, 10);
            if (!end || *end || args->max_queued_tokens < 0 ||
                args->max_queued_tokens > DAVROS_MAX_QUEUED_TOKENS_MAX) {
                fprintf(stderr, "Error: --max-queued-tokens must be 0..%lld\n",
                        (long long)DAVROS_MAX_QUEUED_TOKENS_MAX);
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--queue-timeout") == 0 && i + 1 < argc) {
            args->queue_timeout_s = atoi(argv[++i]);
            if (args->queue_timeout_s < 1) {
                fprintf(stderr, "Error: --queue-timeout must be >= 1 second\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--client-timeout") == 0 && i + 1 < argc) {
            args->client_timeout_s = atoi(argv[++i]);
            if (args->client_timeout_s < 1 || args->client_timeout_s > DAVROS_CLIENT_TIMEOUT_MAX) {
                fprintf(stderr, "Error: --client-timeout must be 1..%d seconds\n", DAVROS_CLIENT_TIMEOUT_MAX);
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--max-connections") == 0 && i + 1 < argc) {
            args->max_connections = atoi(argv[++i]);
            if (args->max_connections < 1 || args->max_connections > DAVROS_MAX_CONNECTIONS_MAX) {
                fprintf(stderr, "Error: --max-connections must be 1..%d\n", DAVROS_MAX_CONNECTIONS_MAX);
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--timeout-keep-alive") == 0 && i + 1 < argc) {
            args->keepalive_timeout_s = atoi(argv[++i]);
            if (args->keepalive_timeout_s < 0 ||
                args->keepalive_timeout_s > DAVROS_CLIENT_TIMEOUT_MAX) {
                fprintf(stderr, "Error: --timeout-keep-alive must be 0..%d seconds\n",
                        DAVROS_CLIENT_TIMEOUT_MAX);
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--kv-events") == 0) {
            args->kv_events = true;
        } else if (strcmp(argv[i], "--keep-alive-requests") == 0 && i + 1 < argc) {
            args->keepalive_requests = atoi(argv[++i]);
            if (args->keepalive_requests < 1 ||
                args->keepalive_requests > DAVROS_KEEPALIVE_REQUESTS_MAX) {
                fprintf(stderr, "Error: --keep-alive-requests must be 1..%d\n",
                        DAVROS_KEEPALIVE_REQUESTS_MAX);
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--isolate-engine") == 0) {
            args->isolate_engine = true;
        } else if (strcmp(argv[i], "--step-timeout") == 0 && i + 1 < argc) {
            args->step_timeout_s = atoi(argv[++i]);
            if (args->step_timeout_s < 0 || args->step_timeout_s > DAVROS_STEP_TIMEOUT_MAX) {
                fprintf(stderr, "Error: --step-timeout must be 0..%d seconds\n", DAVROS_STEP_TIMEOUT_MAX);
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--parallel") == 0 && i + 1 < argc) {
            args->parallel = atoi(argv[++i]);
            if (args->parallel < 1 || args->parallel > DAVROS_PARALLEL_MAX) {
                fprintf(stderr, "Error: --parallel must be 1..%d\n", DAVROS_PARALLEL_MAX);
                return TN_ERR_INVALID_CONFIG;
            }
        } else if ((strcmp(argv[i], "--parallel-batch") == 0 ||
                    strcmp(argv[i], "--max-batched-tokens") == 0) && i + 1 < argc) {
            const char *flag = argv[i];
            args->parallel_batch = atoi(argv[++i]);
            if (args->parallel_batch < 1 || args->parallel_batch > DAVROS_PARALLEL_BATCH_MAX) {
                fprintf(stderr, "Error: %s must be 1..%d\n", flag, DAVROS_PARALLEL_BATCH_MAX);
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--engines") == 0 && i + 1 < argc) {
            args->engines = atoi(argv[++i]);
            if (args->engines < 1 || args->engines > DAVROS_ENGINES_MAX) {
                fprintf(stderr, "Error: --engines must be 1..%d\n", DAVROS_ENGINES_MAX);
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--engine-threads") == 0 && i + 1 < argc) {
            args->engine_threads = atoi(argv[++i]);
            if (args->engine_threads < 0 || args->engine_threads > 1024) {
                fprintf(stderr, "Error: --engine-threads must be 0..1024\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--admission") == 0 && i + 1 < argc) {
            const char *mode = argv[++i];
            if (strcmp(mode, "estimate") == 0) args->admission = BATCH_CORE_ADMIT_ESTIMATE;
            else if (strcmp(mode, "reserve") == 0) args->admission = BATCH_CORE_ADMIT_RESERVE;
            else {
                fprintf(stderr, "Error: --admission must be one of: estimate, reserve\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--max-seqs") == 0 && i + 1 < argc) {
            args->max_seqs = atoi(argv[++i]);
            if (args->max_seqs < 0 || args->max_seqs > DAVROS_PARALLEL_MAX) {
                fprintf(stderr, "Error: --max-seqs must be 0..%d\n", DAVROS_PARALLEL_MAX);
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--prefill-budget") == 0 && i + 1 < argc) {
            args->prefill_budget = atoi(argv[++i]);
            if (args->prefill_budget < 0 || args->prefill_budget > DAVROS_PARALLEL_BATCH_MAX) {
                fprintf(stderr, "Error: --prefill-budget must be 0..%d\n",
                        DAVROS_PARALLEL_BATCH_MAX);
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--best-of") == 0 && i + 1 < argc) {
            args->best_of = atoi(argv[++i]);
            if (args->best_of < 1 || args->best_of > BEST_OF_N_MAX) {
                fprintf(stderr, "Error: --best-of must be 1..%d\n", BEST_OF_N_MAX);
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--mcts") == 0 && i + 1 < argc) {
            args->mcts.simulations = atoi(argv[++i]);
            if (args->mcts.simulations < 0 || args->mcts.simulations > 4096) {
                fprintf(stderr, "Error: --mcts must be 0..4096\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--mcts-max") == 0 && i + 1 < argc) {
            args->mcts_max = atoi(argv[++i]);
            if (args->mcts_max < 0 || args->mcts_max > 4096) {
                fprintf(stderr, "Error: --mcts-max must be 0..4096\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--mcts-expand") == 0 && i + 1 < argc) {
            args->mcts.expand = atoi(argv[++i]);
            if (args->mcts.expand < 1 || args->mcts.expand > 16) {
                fprintf(stderr, "Error: --mcts-expand must be 1..16\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--mcts-depth") == 0 && i + 1 < argc) {
            args->mcts.max_depth = atoi(argv[++i]);
            if (args->mcts.max_depth < 1 || args->mcts.max_depth > 256) {
                fprintf(stderr, "Error: --mcts-depth must be 1..256\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--mcts-step-tokens") == 0 && i + 1 < argc) {
            args->mcts.step_tokens = atoi(argv[++i]);
            if (args->mcts.step_tokens < 1 || args->mcts.step_tokens > 4096) {
                fprintf(stderr, "Error: --mcts-step-tokens must be 1..4096\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--mcts-c") == 0 && i + 1 < argc) {
            args->mcts.c_ucb = (float)atof(argv[++i]);
            if (!(args->mcts.c_ucb > 0.0f && args->mcts.c_ucb <= 10.0f)) {
                fprintf(stderr, "Error: --mcts-c must be in (0, 10]\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--mcts-temperature") == 0 && i + 1 < argc) {
            args->mcts.temperature = (float)atof(argv[++i]);
            if (!(args->mcts.temperature > 0.0f && args->mcts.temperature <= 2.0f)) {
                fprintf(stderr, "Error: --mcts-temperature must be in (0, 2]\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--mcts-delim") == 0 && i + 1 < argc) {
            /* "\n" in the argument means a newline */
            const char *d = argv[++i];
            size_t k = 0;
            for (; *d && k + 1 < sizeof(args->mcts_delim_buf); d++) {
                if (d[0] == '\\' && d[1] == 'n') { args->mcts_delim_buf[k++] = '\n'; d++; }
                else args->mcts_delim_buf[k++] = *d;
            }
            args->mcts_delim_buf[k] = '\0';
            if (k == 0) {
                fprintf(stderr, "Error: --mcts-delim must not be empty\n");
                return TN_ERR_INVALID_CONFIG;
            }
            args->mcts.step_delim = args->mcts_delim_buf;
        } else if (strcmp(argv[i], "--prm") == 0 && i + 1 < argc) {
            args->prm_path = argv[++i];
        } else if (strcmp(argv[i], "--prm-format") == 0 && i + 1 < argc) {
            args->prm_format = argv[++i];
        } else if (strcmp(argv[i], "--prm-good") == 0 && i + 1 < argc) {
            args->prm_good = argv[++i];
        } else if (strcmp(argv[i], "--prm-bad") == 0 && i + 1 < argc) {
            args->prm_bad = argv[++i];
        } else if (strcmp(argv[i], "--best-of-max") == 0 && i + 1 < argc) {
            args->best_of_max = atoi(argv[++i]);
            if (args->best_of_max < 1 || args->best_of_max > BEST_OF_N_MAX) {
                fprintf(stderr, "Error: --best-of-max must be 1..%d\n", BEST_OF_N_MAX);
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--max-n") == 0 && i + 1 < argc) {
            args->max_n = atoi(argv[++i]);
            if (args->max_n < 1 || args->max_n > CHAT_MAX_N) {
                fprintf(stderr, "Error: --max-n must be 1..%d\n", CHAT_MAX_N);
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--reasoning-format") == 0 && i + 1 < argc) {
            args->reasoning_format = reasoning_format_parse(argv[++i]);
            if (args->reasoning_format < 0) {
                fprintf(stderr, "Error: --reasoning-format must be none or deepseek\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--reasoning-budget") == 0 && i + 1 < argc) {
            char *end = NULL;
            long v = strtol(argv[++i], &end, 10);
            if (!end || *end || v < -1 || v > REASONING_BUDGET_MAX) {
                fprintf(stderr, "Error: --reasoning-budget must be -1..%d\n", REASONING_BUDGET_MAX);
                return TN_ERR_INVALID_CONFIG;
            }
            args->reasoning_budget = (int)v;
        } else if (strcmp(argv[i], "--encoder-max-tokens") == 0 && i + 1 < argc) {
            char *end = NULL;
            long v = strtol(argv[++i], &end, 10);
            if (!end || *end || v < 0 || v > DAVROS_ENCODER_MAX_TOKENS_MAX) {
                fprintf(stderr, "Error: --encoder-max-tokens must be 0..%d\n", DAVROS_ENCODER_MAX_TOKENS_MAX);
                return TN_ERR_INVALID_CONFIG;
            }
            args->encoder_max_tokens = (int)v;
        } else if (strcmp(argv[i], "--grammar-memory-mb") == 0 && i + 1 < argc) {
            char *end = NULL;
            long v = strtol(argv[++i], &end, 10);
            if (!end || *end || v < 0 || v > DAVROS_GRAMMAR_MEMORY_MB_MAX) {
                fprintf(stderr, "Error: --grammar-memory-mb must be 0..%d\n", DAVROS_GRAMMAR_MEMORY_MB_MAX);
                return TN_ERR_INVALID_CONFIG;
            }
            args->grammar_memory_mb = (int)v;
        } else if (strcmp(argv[i], "--chat-format") == 0 && i + 1 < argc) {
            args->chat_format = chat_template_parse(argv[++i]);
            if (args->chat_format < -1) {
                fprintf(stderr, "Error: --chat-format must be auto, chatml, llama3, deepseek, mistral or plain\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--ui-title") == 0 && i + 1 < argc) {
            args->ui_title = argv[++i];
        } else if (strcmp(argv[i], "--ui-logo") == 0 && i + 1 < argc) {
            const char *m = argv[++i];
            if (strcmp(m, "ascii") == 0) args->ui_logo = 0;
            else if (strcmp(m, "text") == 0) args->ui_logo = 1;
            else {
                fprintf(stderr, "Error: --ui-logo must be ascii or text\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--watermark-detect") == 0 && i + 1 < argc) {
            args->watermark_detect = argv[++i];
        } else if (strcmp(argv[i], "--memory-db") == 0 && i + 1 < argc) {
            args->memory_db_path = argv[++i];
        } else if (strcmp(argv[i], "--classifier") == 0 && i + 1 < argc) {
            const char *fmt = argv[++i];
            if (strcmp(fmt, "auto") == 0)           args->classifier_override = -1;
            else if (strcmp(fmt, "bf16") == 0)       args->classifier_override = 0;
            else if (strcmp(fmt, "int8") == 0)       args->classifier_override = 1;
            else if (strcmp(fmt, "int4") == 0)       args->classifier_override = 2;
            else if (strcmp(fmt, "auto-fast") == 0)  args->classifier_override = 3;
            else {
                fprintf(stderr, "Error: --classifier must be one of: auto, bf16, int8, int4, auto-fast\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--simd") == 0 && i + 1 < argc) {
            const char *backend = argv[++i];
            if (strcmp(backend, "auto") == 0) {
                args->simd_override = NULL;
            } else if (strcmp(backend, "avx2") == 0 || strcmp(backend, "avx512f") == 0 ||
                       strcmp(backend, "vnni") == 0 || strcmp(backend, "scalar") == 0) {
                args->simd_override = (char *)backend;
            } else {
                fprintf(stderr, "Error: --simd must be one of: auto, avx2, avx512f, vnni, scalar\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--calibrate") == 0) {
            args->calibrate = true;
        } else if (strcmp(argv[i], "--reasoning") == 0) {
            args->enable_reasoning = true;
        } else if (strcmp(argv[i], "--json") == 0) {
            args->json_mode = true;
        } else if (strcmp(argv[i], "--raw-prompt") == 0) {
            args->raw_prompt = true;
        } else if (strcmp(argv[i], "--repl-single-turn") == 0) {
            args->repl_single_turn = true;
        } else if (strcmp(argv[i], "--ignore-eos") == 0) {
            args->ignore_eos = true;
        } else if (strcmp(argv[i], "--verbose") == 0) {
            args->verbose = true;
        } else if (strcmp(argv[i], "--log-level") == 0 && i + 1 < argc) {
            args->log_level = davros_log_level_parse(argv[++i]);
            if (args->log_level < 0) {
                fprintf(stderr, "Error: --log-level must be error, warn, info or debug\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--dump-tensors") == 0 && i + 1 < argc) {
            args->dump_tensors_path = argv[++i];
        } else if (strcmp(argv[i], "--server") == 0) {
            args->server_mode = 1;
        } else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) {
            args->server_port = atoi(argv[++i]);
            if (args->server_port <= 0 || args->server_port > 65535) {
                fprintf(stderr, "Error: --port must be 1–65535\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) {
            args->server_host = argv[++i];
        } else if (strcmp(argv[i], "--cors") == 0) {
            args->cors_enabled = true;
        } else if (strcmp(argv[i], "--cors-origin") == 0 && i + 1 < argc) {
            if (args->num_cors_origins >= CLI_MAX_CORS_ORIGINS) {
                fprintf(stderr, "Error: too many --cors-origin values (max %d)\n", CLI_MAX_CORS_ORIGINS);
                return TN_ERR_INVALID_CONFIG;
            }
            args->cors_origins[args->num_cors_origins++] = argv[++i];
        } else if (strcmp(argv[i], "--api-key") == 0 && i + 1 < argc) {
            args->api_key = argv[++i];
        } else if (strcmp(argv[i], "--metrics") == 0) {
            args->metrics_enabled = true;
        } else if (strcmp(argv[i], "--otlp-endpoint") == 0 && i + 1 < argc) {
            args->otlp_endpoint = argv[++i];
        } else if (strcmp(argv[i], "--debug-endpoints") == 0) {
            args->debug_endpoints = true;
        } else if (strcmp(argv[i], "--trace-requests") == 0) {
            args->trace_requests = true;
        } else if (strcmp(argv[i], "--tls-cert") == 0 && i + 1 < argc) {
            args->tls_cert = argv[++i];
        } else if (strcmp(argv[i], "--tls-key") == 0 && i + 1 < argc) {
            args->tls_key = argv[++i];
        } else if (strcmp(argv[i], "--tls-session-tickets") == 0 && i + 1 < argc) {
            const char *v = argv[++i];
            char *end = NULL;
            long n = strtol(v, &end, 10);
            args->tls_session_tickets = (end != v && *end == '\0') ? (int)n : -1;
            if (n < 0 || n > DAVROS_TLS_SESSION_TICKETS_MAX || args->tls_session_tickets < 0) {
                fprintf(stderr, "Error: --tls-session-tickets must be 0..%d seconds\n",
                        DAVROS_TLS_SESSION_TICKETS_MAX);
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--static-dir") == 0 && i + 1 < argc) {
            args->static_dir = argv[++i];
        } else if (strcmp(argv[i], "--web-ui") == 0 && i + 1 < argc) {
            const char *mode = argv[++i];
            if (strcmp(mode, "auto") == 0)      args->web_ui_mode = WEBUI_MODE_AUTO;
            else if (strcmp(mode, "on") == 0)   args->web_ui_mode = WEBUI_MODE_ON;
            else if (strcmp(mode, "off") == 0)  args->web_ui_mode = WEBUI_MODE_OFF;
            else {
                fprintf(stderr, "Error: --web-ui must be one of: auto, on, off\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--draft-model") == 0 && i + 1 < argc) {
            args->draft_model_path = argv[++i];
        } else if (strcmp(argv[i], "--draft-threads") == 0 && i + 1 < argc) {
            char *end = NULL;
            long v = strtol(argv[++i], &end, 10);
            if (end == argv[i] || *end != '\0' || v < 0 || v > 256) {
                fprintf(stderr, "Error: --draft-threads must be 0..256\n");
                return TN_ERR_INVALID_CONFIG;
            }
            args->draft_threads = (int)v;
        } else if ((strcmp(argv[i], "--spec-length") == 0 ||
                    strcmp(argv[i], "--spec-tokens") == 0) && i + 1 < argc) {
            const char *flag = argv[i];
            args->spec_length = atoi(argv[++i]);
            if (args->spec_length <= 0 || args->spec_length > SPEC_TOKENS_MAX) {
                fprintf(stderr, "Error: %s must be 1..%d\n", flag, SPEC_TOKENS_MAX);
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--spec") == 0 && i + 1 < argc) {
            const char *mode = argv[++i];
            if (strcmp(mode, "ngram") == 0) args->spec_ngram = 1;
            else if (strcmp(mode, "off") == 0) args->spec_ngram = 0;
            else if (strcmp(mode, "auto") == 0) args->spec_ngram = -1;
            else {
                fprintf(stderr, "Error: --spec must be one of: auto, ngram, off\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--control-vector") == 0 && i + 1 < argc) {
            if (add_cvecs(args, argv[++i], 0) != 0) return TN_ERR_INVALID_CONFIG;
        } else if (strcmp(argv[i], "--control-vector-scaled") == 0 && i + 1 < argc) {
            if (add_cvecs(args, argv[++i], 1) != 0) return TN_ERR_INVALID_CONFIG;
        } else if (strcmp(argv[i], "--control-vector-layer-range") == 0 && i + 2 < argc) {
            args->cvec_l0 = atoi(argv[++i]);
            args->cvec_l1 = atoi(argv[++i]);
            if (args->cvec_l0 < 0 || args->cvec_l1 < args->cvec_l0) {
                fprintf(stderr, "Error: --control-vector-layer-range wants 0 <= START <= END\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--lora") == 0 && i + 1 < argc) {
            /* "path" is the adapter every request runs; "name=path" a named
             * one (a path holding '=' needs a name: "name=a=b.lora.bin"). */
            const char *v = argv[++i];
            const char *eq = strchr(v, '=');
            if (!eq) {
                args->lora_path = argv[i];   /* the last one wins (a flag overrides the config file) */
            } else if (eq == v || eq[1] == '\0') {
                fprintf(stderr, "Error: --lora %s: expected <name>=<path>\n", v);
                return TN_ERR_INVALID_CONFIG;
            } else if (args->num_loras >= CLI_MAX_LORAS) {
                fprintf(stderr, "Error: too many --lora adapters (max %d)\n", CLI_MAX_LORAS);
                return TN_ERR_INVALID_CONFIG;
            } else {
                args->lora_spec[args->num_loras++] = argv[i];
            }
        } else if (strcmp(argv[i], "--lora-dir") == 0 && i + 1 < argc) {
            args->lora_dir = argv[++i];
        } else if (strcmp(argv[i], "--lora-max") == 0 && i + 1 < argc) {
            char *end;
            long v = strtol(argv[++i], &end, 10);
            if (*end || v < 1 || v > DAVROS_LORA_MAX_MAX) {
                fprintf(stderr, "Error: --lora-max must be 1..%d\n", DAVROS_LORA_MAX_MAX);
                return TN_ERR_INVALID_CONFIG;
            }
            args->lora_max = (int)v;
        } else if (strcmp(argv[i], "--serve-model") == 0 && i + 1 < argc) {
            const char *v = argv[++i];
            const char *eq = strchr(v, '=');
            if (!eq || eq == v || eq[1] == '\0' || eq[1] == ',') {
                fprintf(stderr, "Error: --serve-model %s: expected <name>=<path>[,draft=<path>]"
                        "[,device=<D>][,ngl=<N>][,placement=<M>][,ctx_size=<N>]\n", v);
                return TN_ERR_INVALID_CONFIG;
            }
            if (args->num_serve_models >= CLI_MAX_SERVED_MODELS) {
                fprintf(stderr, "Error: too many --serve-model models (max %d)\n", CLI_MAX_SERVED_MODELS);
                return TN_ERR_INVALID_CONFIG;
            }
            args->serve_model[args->num_serve_models++] = argv[i];
        } else if (strcmp(argv[i], "--models-dir") == 0 && i + 1 < argc) {
            args->models_dir = argv[++i];
        } else if ((strcmp(argv[i], "--keep-alive") == 0 || strcmp(argv[i], "--models-memory-mb") == 0) &&
                   i + 1 < argc) {
            const char *flag = argv[i];
            char *end;
            long v = strtol(argv[++i], &end, 10);
            if (*end || v < 0 || v > 100000000L) {
                fprintf(stderr, "Error: %s wants a whole number >= 0\n", flag);
                return TN_ERR_INVALID_CONFIG;
            }
            if (flag[2] == 'k') args->keep_alive_s = (int)v;
            else args->models_memory_mb = (int)v;
        } else if (strcmp(argv[i], "--color") == 0 && i + 1 < argc) {
            const char *mode = argv[++i];
            if (strcmp(mode, "auto") != 0 && strcmp(mode, "always") != 0 && strcmp(mode, "never") != 0) {
                fprintf(stderr, "Error: --color must be one of: auto, always, never\n");
                return TN_ERR_INVALID_CONFIG;
            }
            args->color_mode = tn_color_mode_parse(mode);
        } else if (strcmp(argv[i], "--check-update") == 0) {
            args->check_update = true;
        } else if (strcmp(argv[i], "--no-update-check") == 0) {
            args->no_update_check = true;
        } else if (strcmp(argv[i], "--update-repo") == 0 && i + 1 < argc) {
            args->update_repo = argv[++i];
            if (!update_repo_valid(args->update_repo)) {
                fprintf(stderr, "Error: --update-repo must be owner/name\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--update-api") == 0 && i + 1 < argc) {
            args->update_api = argv[++i];
            if (!update_api_base_valid(args->update_api)) {
                fprintf(stderr, "Error: --update-api must be an https:// URL\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--update-interval") == 0 && i + 1 < argc) {
            args->update_interval_h = atoi(argv[++i]);
            if (args->update_interval_h < 0 || args->update_interval_h > 24 * 365) {
                fprintf(stderr, "Error: --update-interval must be 0-8760 hours\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--update-channel") == 0 && i + 1 < argc) {
            args->update_channel = update_channel_parse(argv[++i]);
            if (args->update_channel < 0) {
                fprintf(stderr, "Error: --update-channel must be auto, stable or prerelease\n");
                return TN_ERR_INVALID_CONFIG;
            }
        } else if (strcmp(argv[i], "--list-devices") == 0) {
            args->list_devices = true;   /* like --version: no --model needed */
            return TN_OK;
        } else if (strcmp(argv[i], "--version") == 0 || strcmp(argv[i], "-v") == 0) {
            /* Short-circuit: --version must work without --model so the release
             * binary is smoke-testable on a clean machine with no model file.
             * main() prints the version and exits 0 before any model load. */
            args->show_version = true;
            return TN_OK;
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            return TN_ERR_INVALID_CONFIG;
        } else {
            fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            print_usage(argv[0]);
            return TN_ERR_INVALID_CONFIG;
        }
    }

    if (args->check_update) return TN_OK; /* needs no model */

    if (!args->model_path) {
        fprintf(stderr, "Error: --model <path> is required.\n");
        print_usage(argv[0]);
        return TN_ERR_INVALID_CONFIG;
    }
    if (!args->tls_cert != !args->tls_key) {
        fprintf(stderr, "Error: --tls-cert and --tls-key go together\n");
        return TN_ERR_INVALID_CONFIG;
    }
    if (args->tls_session_tickets > 0 && !args->tls_cert) {
        fprintf(stderr, "Error: --tls-session-tickets needs --tls-cert\n");
        return TN_ERR_INVALID_CONFIG;
    }
    if (args->expert_hotlist && !args->expert_stream) {
        fprintf(stderr, "Error: --expert-hotlist needs --expert-stream\n");
        return TN_ERR_INVALID_CONFIG;
    }
    if (args->device && strncmp(args->device, "openvino", 8) == 0 && !args->server_mode) {
        fprintf(stderr, "Error: --device %s runs with --server only so far\n", args->device);
        return TN_ERR_INVALID_CONFIG;
    }
    if (args->device && strcmp(args->device, "cpu") != 0 && !args->server_mode) {
        /* --prompt runs on the server's engine (row 5-11); the REPL, the
         * modes that run the model their own way and the request features
         * that need the CPU's state do not yet. */
        const char *no = args->embed_text                ? "--embed"
                         : args->imatrix_collect      ? "--imatrix-collect"
                         : args->eval_vectors         ? "--eval-vectors"
                         : args->perplexity_file      ? "--perplexity"
                         : args->watermark_detect     ? "--watermark-detect"
                         : !args->prompt              ? "the interactive REPL"
                         : args->draft_model_path     ? "--draft-model"
                         : args->mcts.simulations > 0 ? "--mcts"
                         : args->best_of > 1          ? "--best-of"
                         : args->image_path           ? "--image"
                         : args->memory_db_path       ? "--memory-db"
                         : args->remote_layers        ? "--remote-layers"
                         : args->isolate_engine       ? "--isolate-engine"
                                                      : NULL;
        if (no) {
            fprintf(stderr, "Error: --device %s runs %s with --server only so far\n", args->device,
                    no);
            return TN_ERR_INVALID_CONFIG;
        }
    }
    /* The device process holds one GPU, and its ops table (isolate.c) has
     * no tensor-parallel ops. */
    if (args->tensor_parallel > 1 && args->isolate_engine) {
        fprintf(stderr, "Error: --tensor-parallel %d cannot be combined with --isolate-engine, "
                "whose device process runs one GPU\n", args->tensor_parallel);
        return TN_ERR_INVALID_CONFIG;
    }
    /* The device process is there to contain the GPU, so the GPU serves every
     * step: auto could pick the in-process CPU and leave the child idle, and
     * data and layers would run the CPU beside a child that cannot overlap
     * with it (no fence crosses the process boundary). */
    if (args->isolate_engine) {
        if (args->placement && strcmp(args->placement, "single") != 0) {
            fprintf(stderr, "Error: --placement %s cannot be combined with --isolate-engine, "
                    "which runs every step on the isolated GPU (--placement single)\n",
                    args->placement);
            return TN_ERR_INVALID_CONFIG;
        }
        args->placement = "single";
    }
    if (args->tensor_parallel > 1 && (!args->device || !strchr(args->device, ','))) {
        fprintf(stderr, "Error: --tensor-parallel %d needs a --device list of that many GPUs or "
                "more (cuda:0,cuda:1,...)\n", args->tensor_parallel);
        return TN_ERR_INVALID_CONFIG;
    }
    if (args->cpu_moe != CPU_MOE_UNSET && (!args->device || strcmp(args->device, "cpu") == 0 ||
                                           strchr(args->device, ','))) {
        fprintf(stderr, "Error: --cpu-moe and --n-cpu-moe split a MoE model between the CPU and "
                "one GPU --device; give --device vulkan or cuda\n");
        return TN_ERR_INVALID_CONFIG;
    }
    if (args->moe_cache_mib != 0 &&
        (!args->device || (strncmp(args->device, "vulkan", 6) != 0 &&
                           strncmp(args->device, "cuda", 4) != 0) ||
         strchr(args->device, ','))) {
        fprintf(stderr, "Error: --moe-cache-mib caches the MoE split's experts on one GPU "
                "--device; give --device cuda or vulkan\n");
        return TN_ERR_INVALID_CONFIG;
    }
    if (args->cpu_moe != CPU_MOE_UNSET && args->isolate_engine) {
        fprintf(stderr, "Error: --cpu-moe and --n-cpu-moe cannot be combined with "
                "--isolate-engine: the device process cannot call the host's experts\n");
        return TN_ERR_INVALID_CONFIG;
    }
    if (args->n_override_tensor > 0) {
        char err[512];
        if (!args->device || strcmp(args->device, "cpu") == 0 || strchr(args->device, ',')) {
            fprintf(stderr, "Error: --override-tensor places tensors between the CPU and one GPU "
                    "--device; give --device vulkan or cuda\n");
            return TN_ERR_INVALID_CONFIG;
        }
        if (tensor_override_check(args->override_tensor, args->n_override_tensor, args->device,
                                  err, sizeof(err)) != 0) {
            fprintf(stderr, "Error: %s\n", err);
            return TN_ERR_INVALID_CONFIG;
        }
        if (args->cpu_moe != CPU_MOE_UNSET) {
            fprintf(stderr, "Error: --override-tensor and --cpu-moe / --n-cpu-moe both say which "
                    "layers' experts run on the CPU; give one\n");
            return TN_ERR_INVALID_CONFIG;
        }
        if (args->isolate_engine) {
            fprintf(stderr, "Error: --override-tensor cannot be combined with --isolate-engine: "
                    "the device process cannot call the host's experts\n");
            return TN_ERR_INVALID_CONFIG;
        }
        if (args->placement && strcmp(args->placement, "auto") != 0 &&
            strcmp(args->placement, "single") != 0) {
            fprintf(stderr, "Error: --override-tensor runs the model as one GPU part; --placement "
                    "%s does not apply\n", args->placement);
            return TN_ERR_INVALID_CONFIG;
        }
    }

    /* Only warn about missing tokenizer for non-GGUF models.
     * GGUF files embed tokenizer metadata (vocab, BPE merges, chat template,
     * BOS/EOS token IDs) and are loaded automatically via tokenizer_load_from_gguf(). */
    if (!args->tokenizer_path) {
        const char *mp = args->model_path ? args->model_path : "";
        int is_gguf = (strstr(mp, ".gguf") != NULL) || src_path_is_dir(mp);
        if (!is_gguf) {
            fprintf(stderr, "Warning: --tokenizer <path> not provided. "
                    "Text generation will fail without a vocabulary file.\n");
        }
    }

    return TN_OK;
}

int args_batch_tokens(const CliArgs *args) {
    if (args->parallel_batch > 0) return args->parallel_batch;
    if (args->device && strncmp(args->device, "openvino", 8) == 0)
        return DAVROS_PARALLEL_BATCH_PREFILL_DEFAULT;
    return args->device && strcmp(args->device, "cpu") != 0 ? DAVROS_PARALLEL_BATCH_GPU_DEFAULT
                                                            : DAVROS_PARALLEL_BATCH_DEFAULT;
}

int args_prefill_budget(const CliArgs *args) {
    if (args->prefill_budget >= 0) return args->prefill_budget;
    return args->device && strcmp(args->device, "cpu") != 0 ? 0 : DAVROS_PREFILL_BUDGET_CPU_DEFAULT;
}

void args_fill_gen_params(const CliArgs *args, GenerationParams *gp) {
    gen_params_default(gp);
    if (!args) return;
    gp->max_tokens                 = args->max_tokens;
    gp->sampler.temperature        = args->temperature;
    gp->sampler.top_p              = args->top_p;
    gp->sampler.top_k              = args->top_k;
    gp->sampler.min_p              = args->min_p;
    gp->sampler.repetition_penalty = args->repeat_penalty;
    gp->sampler.presence_penalty   = args->presence_penalty;
    gp->sampler.frequency_penalty  = args->frequency_penalty;
    gp->sampler.penalty_last_n     = args->repeat_last_n;
    sampler_settings_sanitize(&gp->sampler);
    gp->seed      = args->seed;
    gp->json_mode = args->json_mode;
    gp->raw_prompt = args->raw_prompt;
    gp->ignore_eos = args->ignore_eos;
    gp->system_prompt = args->system_prompt;
    for (int i = 0; i < args->n_stop && i < GEN_MAX_STOP; i++) gp->stop[i] = args->stop[i];
    gp->n_stop = args->n_stop < GEN_MAX_STOP ? args->n_stop : GEN_MAX_STOP;
    gp->steer = steer_set_default(args->steer);
    gp->watermark.enabled = args->watermark;
    gp->watermark.key     = watermark_key_from_string(args->watermark_key);
    gp->watermark.gamma   = args->watermark_gamma;
    gp->watermark.delta   = args->watermark_delta;
    watermark_config_sanitize(&gp->watermark);
}

void args_fill_update_options(const CliArgs *args, UpdateOptions *o) {
    update_options_default(o);
    if (args->no_update_check) o->enabled = 0;
    if (args->update_interval_h >= 0) o->interval_hours = args->update_interval_h;
    o->channel = args->update_channel;
    if (args->update_repo) snprintf(o->repo, sizeof(o->repo), "%s", args->update_repo);
    if (args->update_api) snprintf(o->api_base, sizeof(o->api_base), "%s", args->update_api);
}
