#!/bin/bash
set -eu
sudo DEBIAN_FRONTEND=noninteractive apt-get update -q >/dev/null
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q build-essential clang cmake git curl rsync unzip python3-venv libvulkan-dev vulkan-tools glslc spirv-headers mesa-vulkan-drivers jq cuda-nvcc-13-0 libcublas-dev-13-0 cuda-cudart-dev-13-0 >/dev/null
ls -d /usr/local/cuda-13.0
mkdir -p ~/w/models ~/w/hf ~/w/wt && cd ~/w
python3 -m venv venv && ./venv/bin/pip -q install aiohttp regex tqdm numpy huggingface_hub sentencepiece transformers 'torch' --extra-index-url https://download.pytorch.org/whl/cpu >/dev/null
./venv/bin/python -c 'from huggingface_hub import snapshot_download as s; s("HuggingFaceTB/SmolLM2-1.7B-Instruct", local_dir="hf/SmolLM2-1.7B-Instruct"); s("Qwen/Qwen3-0.6B", local_dir="hf/Qwen3-0.6B")' >/dev/null 2>&1
[ -d llama.cpp ] || git clone -q https://github.com/ggml-org/llama.cpp.git llama.cpp
(cd llama.cpp && git checkout -q 7d7f02875 && ../venv/bin/pip -q install ./gguf-py >/dev/null)
[ -d vllm ] || git clone -q --depth 1 https://github.com/vllm-project/vllm.git vllm
cd ~/w/models
[ -s wiki.train.raw ] || { curl -fsSL -o wt.zip https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip && unzip -qjo wt.zip && rm -f wt.zip; }
cd ~/w
for m in SmolLM2-1.7B-Instruct Qwen3-0.6B; do
  [ -s models/$m-bf16.gguf ] || ./venv/bin/python llama.cpp/convert_hf_to_gguf.py hf/$m --outtype bf16 --outfile models/$m-bf16.gguf >/dev/null 2>&1
done
ls -la models
echo SETUP-DONE
