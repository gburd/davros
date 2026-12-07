#!/usr/bin/env bash
# tools/bench_host_setup.sh — prepare a fresh Ubuntu 24.04 x86-64 host (a bare
# metal cloud instance) for tools/bench_serve.py and run it (ROADMAP 3.0b).
#
# Run on the bench host as the default user:
#   DAVROS_REV=<sha> LLAMA_REV=<sha> VLLM_REV=<sha|tag> bash bench_host_setup.sh
# The davros source comes from Codeberg at DAVROS_REV; llama.cpp and vLLM from
# GitHub at the given revisions (vLLM only for its benchmark client file).
# Results: ~/bench/out/<name>/ (results.json, summary.md, meta.json, logs).
# SETUP_ONLY=1 stops after the models, before the runs (a run of your own follows).
set -euo pipefail
DAVROS_REV=${DAVROS_REV:?set DAVROS_REV}
LLAMA_REV=${LLAMA_REV:?set LLAMA_REV}
VLLM_REV=${VLLM_REV:-main}
CPUS=${CPUS:-}                  # e.g. 0-23 (one socket's physical cores); empty = all
THREADS=${THREADS:-24}
ROUNDS=${ROUNDS:-3}
W=$HOME/bench
mkdir -p "$W" && cd "$W"

echo "== packages"
sudo apt-get update -q
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q build-essential cmake git curl python3-venv \
    python3-pip linux-tools-common "linux-tools-$(uname -r)" numactl jq >/dev/null || true

echo "== OS tuning (tune-os-for-benchmark)"
for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo performance | sudo tee "$g" >/dev/null 2>&1 || true; done
echo never | sudo tee /sys/kernel/mm/transparent_hugepage/enabled >/dev/null || true
echo 0 | sudo tee /proc/sys/kernel/numa_balancing >/dev/null || true
sudo systemctl stop unattended-upgrades apt-daily.timer apt-daily-upgrade.timer snapd 2>/dev/null || true

echo "== sources"
[ -d davros ] || git clone -q --recurse-submodules https://codeberg.org/gregburd/davros.git davros
(cd davros && git fetch -q origin && git checkout -q "$DAVROS_REV" && git submodule update -q --init third_party/libxtc)
[ -d llama.cpp ] || git clone -q https://github.com/ggml-org/llama.cpp.git llama.cpp
(cd llama.cpp && git fetch -q origin && git checkout -q "$LLAMA_REV")
[ -d vllm ] || git clone -q --depth 50 https://github.com/vllm-project/vllm.git vllm
(cd vllm && { git checkout -q "$VLLM_REV" 2>/dev/null || { git fetch -q --depth 50 origin "$VLLM_REV" && git checkout -q FETCH_HEAD; }; })

echo "== build"
(cd davros && make release CC=gcc -j"$(nproc)" >/dev/null)
(cd llama.cpp && cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF >/dev/null && \
    cmake --build build --target llama-server llama-bench -j"$(nproc)" >/dev/null)

echo "== client env"
python3 -m venv venv && ./venv/bin/pip -q install aiohttp regex tqdm

echo "== models"
mkdir -p models
get() { [ -s "models/$1" ] || curl -fsSL --retry 3 -o "models/$1" "$2"; }
get smollm2-135m-q8_0.gguf https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q8_0.gguf
get smollm2-1.7b-q8_0.gguf https://huggingface.co/bartowski/SmolLM2-1.7B-Instruct-GGUF/resolve/main/SmolLM2-1.7B-Instruct-Q8_0.gguf

[ "${SETUP_ONLY:-0}" = 1 ] && { echo "== setup done: $W"; exit 0; }

run() {   # run <name> <model> <parallel> <concurrency> <requests> <in> <out>
    ./venv/bin/python davros/tools/bench_serve.py --vllm vllm --model "models/$2" --out "out/$1" \
        --server davros:davros/davros --server llama:llama.cpp/build/bin/llama-server \
        ${CPUS:+--cpus "$CPUS"} --threads "$THREADS" --parallel "$3" --concurrency "$4" \
        --requests "$5" --input-len "$6" --output-len "$7" --rounds "$ROUNDS"
}
echo "== runs (load $(cut -d' ' -f1-3 /proc/loadavg))"
run b1-135m smollm2-135m-q8_0.gguf 1 1 16 512 256
run b2-135m smollm2-135m-q8_0.gguf 16 1,4,16 64 512 128
run b1-1.7b smollm2-1.7b-q8_0.gguf 1 1 8 512 256
run b2-1.7b smollm2-1.7b-q8_0.gguf 16 1,4,16 48 512 128
echo "== llama-bench (decode, same threads)"
for m in smollm2-135m-q8_0.gguf smollm2-1.7b-q8_0.gguf; do
    ${CPUS:+taskset -c "$CPUS"} llama.cpp/build/bin/llama-bench -m "models/$m" -t "$THREADS" -p 512 -n 128 -r 3 -o json \
        > "out/llama-bench-$m.json" 2>/dev/null || true
done
lscpu > out/lscpu.txt; uname -a > out/uname.txt; cat /proc/loadavg > out/loadavg-end.txt
echo "== done: $W/out"
