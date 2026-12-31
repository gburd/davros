#!/bin/bash
# gate3-leg.sh (started by gate.sh on an NVIDIA host: Ubuntu 24.04 with the driver, sudo for
# apt, a card whose Vulkan ICD has cooperative matrices; W is this script's directory):
# release-candidate gate 3.
#   setup    CUDA 13 toolkit, Vulkan loader/headers/glslc (no Mesa: the NVIDIA ICD is the only
#            one), the models, the e2e venv
#   cuda     cuda-leg.sh at GATE3_ARCH (its lines get a verdict), then the e2e
#            scripts that take a device and that cuda-leg.sh does not run, on cuda
#   vulkan   release VULKAN=1 and the test binaries at release flags (an ASan binary cannot load
#            the NVIDIA ICD), test_vk_ops x10 (0 crashes, 10 count lines), test_vk_model on
#            SmolLM2-135M Q8_0, Qwen3-4B Q8_0, a MoE, MLA models and an LFM2 model,
#            test_enc_device, then every e2e script that takes a device, on vulkan
# Files no public URL has, which gate.sh's GATE_MODELS copies into $W/models: mla-tiny.gguf
# (tools/mktiny_mla.py), Qwen3-4B-DFlash-bf16.gguf, and encoders/ (ModernBERT embed and rerank,
# typed-decisions). Environment: GATE3_ARCH, nvcc's architecture flags (default sm_86, an
# A10G); E2E_PORT (8982).
# Result lines in $W/gate3.out, logs in $W/logs; ends GATE3-LEG-END.
set -u
W=$(cd "$(dirname "$0")" && pwd)
O=$W/gate3.out; L=$W/logs; mkdir -p "$L" "$W/models"; : > "$O"
. "$W/rlib.sh"
ulimit -c 0
J=$(nproc); M=$W/models; ENC=$M/encoders
export PATH=/usr/local/cuda/bin:$PATH LD_LIBRARY_PATH=/usr/local/cuda/lib64

# ---- setup ----
t0=$(date +%s)
sudo cloud-init status --wait > /dev/null 2>&1
while sudo fuser /var/lib/dpkg/lock-frontend > /dev/null 2>&1; do sleep 10; done
{ sudo DEBIAN_FRONTEND=noninteractive apt-get update -q
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q build-essential clang cmake git curl \
      rsync python3-venv jq glslc libvulkan-dev vulkan-tools openssl
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q cuda-nvcc-13-0 libcublas-dev-13-0 \
      cuda-cudart-dev-13-0 cuda-profiler-api-13-0 ||
    sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q cuda-toolkit-13-0
} > "$L/apt.log" 2>&1
[ -e /usr/local/cuda ] || sudo ln -sfn /usr/local/cuda-13.0 /usr/local/cuda
nvcc --version > /dev/null 2>&1 || say "FAIL setup: no nvcc (log $L/apt.log)"
B=$HF/bartowski; MR=$HF/mradermacher
get smollm2.gguf $B/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-f16.gguf
get smollm2-q8_0.gguf $B/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q8_0.gguf
get smollm2-1.7b-q8_0.gguf $B/SmolLM2-1.7B-Instruct-GGUF/resolve/main/SmolLM2-1.7B-Instruct-Q8_0.gguf
get smollm2-1.7b-q4_k_m.gguf \
    $B/SmolLM2-1.7B-Instruct-GGUF/resolve/main/SmolLM2-1.7B-Instruct-Q4_K_M.gguf
get Qwen3-0.6B-Q8_0.gguf $HF/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf
get Qwen3-4B-Q8_0.gguf $HF/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q8_0.gguf
get Qwen3-0.9B-A0.6B.Q4_K_M.gguf $MR/Qwen3-0.9B-A0.6B-GGUF/resolve/main/Qwen3-0.9B-A0.6B.Q4_K_M.gguf
get TinyMixtral-4x248M-MoE.Q4_K_M.gguf \
    $MR/TinyMixtral-4x248M-MoE-GGUF/resolve/main/TinyMixtral-4x248M-MoE.Q4_K_M.gguf
get LFM2-1.2B-Q8_0.gguf $HF/LiquidAI/LFM2-1.2B-GGUF/resolve/main/LFM2-1.2B-Q8_0.gguf
get DeepSeek-V2-Lite-Chat-Q4_K_M.gguf \
    $HF/second-state/DeepSeek-V2-Lite-Chat-GGUF/resolve/main/DeepSeek-V2-Lite-Chat-Q4_K_M.gguf
get bge-small-en-v1.5-f16.gguf \
    $HF/CompendiumLabs/bge-small-en-v1.5-gguf/resolve/main/bge-small-en-v1.5-f16.gguf
[ -x $W/venv-e2e/bin/python ] || python3 -m venv $W/venv-e2e > /dev/null 2>&1
$W/venv-e2e/bin/pip -q install openai anthropic jsonschema numpy > "$L/pip.log" 2>&1 ||
  say "FAIL setup venv (log $L/pip.log)"
cd "$W" && find V -depth -delete 2> /dev/null
tar xf V.tar && tar xf Vx.tar && cd V || { say "FAIL untar"; say GATE3-LEG-END; exit 1; }
ln -sfn "$M" models
for f in Qwen3-4B-DFlash-bf16.gguf mla-tiny.gguf encoders/typed-decisions-f32.gguf; do
  [ -s "$M/$f" ] || say "FAIL setup: no $M/$f (GATE_MODELS copies it)"
done
say "INFO host $(nproc) vCPU, $(nvidia-smi --query-gpu=name,driver_version,memory.total \
    --format=csv,noheader), $(nvcc --version | tail -1)"
say "INFO Vulkan: $(vulkaninfo --summary 2> /dev/null | grep -m1 deviceName | sed 's/^ *//')"
say "INFO setup $(( $(date +%s) - t0 )) s"

export E2E_PORT=${E2E_PORT:-8982} E2E_PYTHON=$W/venv-e2e/bin/python


# ---- CUDA ----
t0=$(date +%s)
export CUDA_ARCH_FLAGS="${GATE3_ARCH:--gencode arch=compute_86,code=sm_86}"
DFLASH_MODEL=$M/Qwen3-4B-Q8_0.gguf DFLASH_DRAFT=$M/Qwen3-4B-DFlash-bf16.gguf ENC=$ENC J=$J \
  timeout 7200 bash "$W/cuda-leg.sh" 2>&1 | tee "$L/cuda-leg.out" |
  mx_class | sed -u 's/^\([A-Z]*\) \( *\)/\1 cuda-leg: /' >> "$O"
grep -q '^DONE' "$L/cuda-leg.out" || say "FAIL cuda-leg.sh did not reach DONE (log $L/cuda-leg.out)"
say "INFO cuda-leg $(( $(date +%s) - t0 )) s"
t0=$(date +%s)
export DAVROS_BACKEND_PATH=$PWD/build
if [ -x davros ] && [ -f build/davros-cuda.so ]; then
  # cuda-leg.sh ran these four on cuda already.
  dev_e2e cuda cuda "e2e_gpu_split e2e_gpu_spec e2e_prompt_cache_device e2e_parallel"
else
  say "FAIL cuda e2e: no CUDA=1 build left by cuda-leg.sh"
fi
say "INFO cuda e2e $(( $(date +%s) - t0 )) s"

# ---- Vulkan on the NVIDIA ICD, release flags ----
t0=$(date +%s)
make clean > /dev/null 2>&1
REL=$(make -s -p VULKAN=1 2> /dev/null | sed -n 's/^CFLAGS_RELEASE *= *//p' | head -1)
step "release VULKAN=1 (gcc)" make release CC=gcc VULKAN=1 -j"$J"
step "Vulkan test binaries (release flags)" make CC=gcc VULKAN=1 CFLAGS_DEBUG="$REL" -j"$J" \
    build/tests/test_vk_ops build/tests/test_vk_model build/tests/test_vk_prefill \
    build/tests/test_enc_device
c=0; ok=0
for i in 1 2 3 4 5 6 7 8 9 10; do
  timeout 900 ./build/tests/test_vk_ops > "$L/vkops-$i.log" 2>&1; rc=$?
  [ $rc -ge 128 ] && c=$((c + 1))
  grep -aqE '=== ([0-9]+)/\1 tests passed' "$L/vkops-$i.log" && [ $rc = 0 ] && ok=$((ok + 1))
done
dv=$(grep -a -m1 -i 'device:' "$L/vkops-1.log" | sed 's/^ *//' | cut -c1-100)
r=$(grep -a 'tests passed' "$L/vkops-1.log" | tail -1)
if [ $ok = 10 ] && [ $c = 0 ] && printf '%s' "$dv" | grep -qi nvidia; then
  say "PASS test_vk_ops x10: 10 clean runs, 0 crashes; $r; $dv"
else
  say "FAIL test_vk_ops x10: $ok clean runs, $c crashes; $r; $dv (logs $L/vkops-*.log)"
fi
tvm() { local m=$1; shift
  run "test_vk_model $m" env "$@" DAVROS_TEST_MODEL="$M/$m" timeout 3600 ./build/tests/test_vk_model; }
tvm smollm2-q8_0.gguf DAVROS_TEST_MLA_MODEL="$M/mla-tiny.gguf"
grep -aqF "MLA model's run ended (wait status 0)" "$(slog 'test_vk_model smollm2-q8_0.gguf')" ||
  say "INFO test_vk_model smollm2-q8_0.gguf: no MLA child run that passed in its log"
tvm Qwen3-4B-Q8_0.gguf
tvm Qwen3-0.9B-A0.6B.Q4_K_M.gguf
tvm mla-tiny.gguf
tvm DeepSeek-V2-Lite-Chat-Q4_K_M.gguf
tvm LFM2-1.2B-Q8_0.gguf
EL=$(find "$ENC" -maxdepth 1 -name '*.gguf' | sort | paste -sd: -)
run "test_enc_device vulkan" env DAVROS_TEST_ENC_DEVICE=vulkan DAVROS_TEST_ENCODERS="$EL" \
    timeout 1800 ./build/tests/test_enc_device
say "INFO vulkan tests $(( $(date +%s) - t0 )) s"
t0=$(date +%s)
dev_e2e vulkan vulkan
say "INFO vulkan e2e $(( $(date +%s) - t0 )) s"
say GATE3-LEG-END
