# Installing davros

The short version is in the [README](../README.md#quick-start). This page has the details.

## Installer (Linux x86-64, no compiler, no root)

```bash
curl -fsSL https://codeberg.org/gregburd/davros/raw/branch/master/install.sh | sh
```

It finds the newest release (pre-releases included), checks the archive against the release's
`SHA256SUMS` (and refuses to install on a mismatch or a missing entry), puts `davros` in
`~/.local/bin` (and tells you if that is not on your `PATH`), and offers the optional `davros config`
setup. Options: `--version X.Y.Z`, `--prefix DIR`, `--repo OWNER/NAME`, `--yes`, `--no-wizard`,
`--uninstall` (`sh install.sh --help`). Your settings and models are never touched.

## By hand

```bash
VER=0.3.0   # example: use the version shown on the Releases page
NAME=davros-$VER-x86_64-unknown-linux-gnu
wget https://codeberg.org/gregburd/davros/releases/download/v$VER/$NAME.tar.gz
wget https://codeberg.org/gregburd/davros/releases/download/v$VER/SHA256SUMS
sha256sum -c --ignore-missing SHA256SUMS && tar xf $NAME.tar.gz && cd $NAME
./davros --model /path/to/model.gguf --prompt "What is the capital of France?"
```

The archive holds `davros`, `LICENSE`, `README.md` and `CHANGELOG.md`. Every model runs on any
x86-64-v2 CPU; the SIMD kernels need AVX2, FMA and F16C (Haswell, 2013+), and below that the scalar
ones run, several times slower. AVX-512 and VNNI are used automatically when present.

## Hugging Face models

`--model` also takes a Hugging Face model directory as downloaded from the hub (`config.json`,
`model.safetensors` or the `model-*-of-*.safetensors` shards with `model.safetensors.index.json`,
and `tokenizer.json` with `tokenizer_config.json`, or `tokenizer.model`). davros reads it as the
GGUF that llama.cpp's `convert_hf_to_gguf.py` writes for it, so the model runs the same as that
GGUF, with no conversion step:

```bash
./davros --model ~/models/SmolLM2-1.7B-Instruct --prompt "What is the capital of France?"
./davros --model ~/models/SmolLM2-1.7B-Instruct --server      # /v1/models reports "source": "safetensors"
```

Weights may be BF16, F16 or F32 (GPT-OSS: its MXFP4 experts), or AWQ and GPTQ int4/int8
linears (a `quantization_config` with `quant_method` `awq` or `gptq`), which are repacked into
GGUF blocks when the directory opens. AWQ ("gemm" packing, groups and zero points) becomes Q5_0,
GPTQ 4-bit Q4_0 (symmetric) or Q5_0, GPTQ 8-bit Q8_0, all holding the checkpoint's values
exactly. A GPTQ act-order checkpoint (`desc_act`, a `g_idx` that mixes groups inside 32 inputs)
and an asymmetric 8-bit one are requantized to Q8_0 instead, within about 0.56 of a Q8_0 step
of the checkpoint (half a step, plus the F16 rounding of the block scale). FP8 checkpoints (E4M3 weights: `quant_method` `fp8` with a `weight_block_size`, as
Qwen3 and DeepSeek-V3 ship them, or compressed-tensors `float-quantized` with a per-tensor,
per-channel or per-block scale, as RedHat's and Neural Magic's do) are read as F16: each weight
times its scale, rounded to F16, which keeps the FP8 values (E4M3 has 3 mantissa bits, F16 10) at
twice their bytes. Quantized MoE experts and Marlin-packed GPTQ files are refused. The
architectures read so far are
llama (SmolLM2, Llama 3.x), mistral, mixtral, qwen2, qwen3, qwen3_moe, gemma2, gemma3, phi3,
gpt_oss and the bert and nomic_bert embedding models; any other is refused with a message, and can
still be converted to GGUF with llama.cpp. A BF16 directory holds two bytes a weight, and BF16
weights stay BF16 in memory: quantize it to GGUF for a smaller, faster model.

A llama-family directory (llama, mistral, mixtral) takes more memory than its GGUF: the GGUF
stores attn_q and attn_k with their rows reordered, so davros keeps a reordered copy of those two
matrices for the model's life. For SmolLM2-1.7B in BF16 that is about 390 MB (peak RSS 3.76 GB
from the directory, 3.37 GB from its BF16 GGUF). The BF16 kernels read that copy in place, so it
cannot be dropped after loading.

## Older releases

v0.1.0 and v0.2.0 were released as Project Zero (binary `pz`, then `adaptive_ai_engine` in 0.1.0)
from [github.com/shifulegend/project-zero](https://github.com/shifulegend/project-zero/releases).
davros does not read Project Zero's settings: copy `~/.config/project-zero/config.toml` to
`~/.config/davros/config.toml` and rename `PZ_*` environment variables to `DAVROS_*`.

The installer is [`install.sh`](../install.sh); release assets and checksums are described in
[`RELEASING.md`](RELEASING.md#what-gets-shipped).

## Build from source

```bash
git clone --recurse-submodules https://codeberg.org/gregburd/davros.git
cd davros
make demo   # builds engine + downloads SmolLM2-135M + runs a test prompt
```

Expected output: `The capital of France is Paris.` Requirements: GCC or Clang (C and C++
compilers), `make`, and `curl` or `wget`. The build compiles the libxtc runtime from the
`third_party/libxtc` submodule; in a clone made without `--recurse-submodules`, run
`git submodule update --init third_party/libxtc`. Build targets are listed in the
[README](../README.md#build).

HTTPS (`--tls-cert`, `--tls-key`) needs OpenSSL 3 at build time. `make` and CMake both find
it with `pkg-config openssl` (install `libssl-dev`, `openssl-devel`, or put Nix's
`openssl.dev` on `PKG_CONFIG_PATH`) and build without it when it is missing; `make TLS=1`
fails instead, and `make TLS=0` or `cmake -DDAVROS_TLS=OFF` leaves it out. The released
binaries (`make dist`) have no HTTPS, so they need no libssl; build with
`make dist DIST_TLS=auto` to include it. `davros --version` prints `TLS (--tls-cert): openssl`
or `none`, and `GET /v1/config` reports it as `features.tls_available`. The MSVC build has no
TLS.

## Guided setup and persistent settings

`davros config` walks you through five plain-language steps (model,
processor use, memory for long chats, chat-page port, update notices). Each step says what it
means, shows example choices and their effect, and how to change it later. It can download a
checksum-verified starter model suited to your computer's free memory and open the chat page
when you are done. It writes
`~/.config/davros/config.toml` (on Windows without `HOME`, `%APPDATA%\davros\config.toml`;
`DAVROS_CONFIG` overrides the location); `davros config
list|get|set|add|unset|path` edits it non-interactively, and every key can also be set as a
`DAVROS_<KEY>` environment variable. Precedence: command-line flag > environment > file > default;
`--no-config` ignores the file and environment.

Implementation: [`src/cli/config_cmd.c`](../src/cli/config_cmd.c) (guided setup),
[`src/config/davros_config.c`](../src/config/davros_config.c) (keys, validation, file format).
