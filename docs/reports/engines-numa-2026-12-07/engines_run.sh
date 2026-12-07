#!/usr/bin/env bash
# engines_run.sh (row 3-19): on a 2-socket c7i.metal-48xl, davros --engines 2 (one engine per
# NUMA node, 48 cores each, 16 slots each) against --engines 1 (96 threads, 32 slots), c1/c4/c16/c32,
# 2 rounds interleaved by bench_serve.py, SmolLM2-1.7B Q8_0 (plus an A/A arm) and Qwen2.5-7B Q8_0.
# End marker: "w9tools-engines DONE".
set -euo pipefail
sudo -n shutdown -h +180   # dead-man: replaces the boot one
DAVROS_REV=426291cd4bb48f4b25346cad4964a46c73e6cb93
LLAMA_REV=4f4b5b261909eadb92758631c13506a7291b0c87
VLLM_REV=83630ab85eb27e456d99008cc0a27e025e73c0b4
echo "== setup $(date -u +%FT%TZ)"
SETUP_ONLY=1 DAVROS_REV=$DAVROS_REV LLAMA_REV=$LLAMA_REV VLLM_REV=$VLLM_REV THREADS=96 \
    bash "$HOME/bench_host_setup.sh"
cd "$HOME/bench"
[ -s models/qwen2.5-7b-q8_0.gguf ] || curl -fsSL --retry 3 -o models/qwen2.5-7b-q8_0.gguf \
    https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-Q8_0.gguf
printf '#!/bin/sh\nexec %s/davros/davros "$@" --engines 2 --parallel 16\n' "$PWD" > e2.sh
chmod +x e2.sh
mkdir -p out/engines
numactl -H > out/engines/numactl-H.txt
lscpu > out/engines/lscpu.txt
cat /sys/kernel/mm/transparent_hugepage/enabled /proc/sys/kernel/numa_balancing > out/engines/os.txt
cpupower frequency-info -p >> out/engines/os.txt 2>&1 || true
echo "== calibrate $(date -u +%FT%TZ)"
davros/davros --model models/smollm2-1.7b-q8_0.gguf --prompt "The capital of France is" \
    --max-tokens 8 --temperature 0 --threads 96 > out/engines/calibrate.log 2>&1

# Where each running server's pages live, every 20 s (numastat per node).
( while :; do
    for p in $(pgrep -x davros); do
        { echo "== $(date -u +%T) pid $p: $(tr '\0' ' ' < "/proc/$p/cmdline" | cut -c1-200)"
          numastat -p "$p" | tail -n 4; } >> out/engines/numastat.txt 2>/dev/null || true
    done
    sleep 20
  done ) &
SAMPLER=$!

bs() {   # bs <name> <model> <concurrency> <requests> <server...>
    local name=$1 model=$2 conc=$3 req=$4; shift 4
    local srv=(); for s in "$@"; do srv+=(--server "$s"); done
    echo "== $name $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg)"
    ./venv/bin/python davros/tools/bench_serve.py --vllm vllm --model "models/$model" \
        --out "out/engines/$name" "${srv[@]}" --threads 96 --parallel 32 --concurrency "$conc" \
        --requests "$req" --input-len 512 --output-len 128 --rounds 2
}
E1=davros#e1:davros/davros
E1B=davros#e1b:davros/davros
E2=davros#e2:$PWD/e2.sh
bs smol-c1 smollm2-1.7b-q8_0.gguf 1 8 "$E1" "$E2" "$E1B"
bs smol-cN smollm2-1.7b-q8_0.gguf 4,16,32 64 "$E1" "$E2" "$E1B"
bs qwen7b-c1 qwen2.5-7b-q8_0.gguf 1 8 "$E1" "$E2"
bs qwen7b-cN qwen2.5-7b-q8_0.gguf 4,16,32 64 "$E1" "$E2"
kill "$SAMPLER" || true
cat /proc/loadavg > out/engines/loadavg-end.txt
echo "w9tools-engines DONE $(date -u +%FT%TZ)"
