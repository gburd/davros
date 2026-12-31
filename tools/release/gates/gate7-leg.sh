#!/bin/bash
# gate7-leg.sh (started by gate.sh on a host with a 24 GB NVIDIA card; RD is this script's
# directory, gate-env.sh in it names the host's toolchain: gate-env.example.sh): release-
# candidate gate 7.
#   cudaleg  cuda-leg.sh at the card's architecture, each of its lines with a verdict; the
#            device draft part with Qwen3-4B Q8_0 and its DFlash draft
#   build    release CUDA=1 VULKAN=1: one binary and both modules, 0 warnings
#   greedy   greedy.sh on greedy-models.txt: for each agent family, davros and llama.cpp on the
#            CPU, on CUDA and on Vulkan answer three chat prompts greedily; EQUAL or PARTS lines
#            with the facts, and no verdict (see greedy.sh)
# Environment: GATE7_PARTS (default "cudaleg greedy"; the build always runs), E2E_PORT (8982),
# GREEDY_DATE, GREEDY_KL.
# Result lines in $RD/gate7.out, logs in $RD/logs; ends GATE7-LEG-END.
set -u
RD=$(cd "$(dirname "$0")" && pwd)
O=$RD/gate7.out; L=$RD/logs; mkdir -p "$L"; : > "$O"
. "$RD/rlib.sh"
. "$RD/gate-env.sh"
ulimit -c 0
PORT=${E2E_PORT:-8982}; M=$GATE_MODELS_DIR
cd "$RD" && find V -depth -delete 2> /dev/null
if ! { tar xf V.tar && tar xf Vx.tar && cd V; }; then say "FAIL untar"; say GATE7-LEG-END; exit 1; fi
ln -sfn "$M" models
say "INFO host $(nproc --all) CPUs, $(nvidia-smi --query-gpu=name,driver_version,memory.used \
    --format=csv,noheader), $(nvcc --version | tail -1 | cut -c1-50)"
case " ${GATE7_PARTS:-cudaleg greedy} " in *" cudaleg "*)
  t0=$(date +%s)
  pin "$J" env CUDA_ARCH_FLAGS="$ARCH" DFLASH_MODEL="$M/Qwen3-4B-Q8_0.gguf" \
    DFLASH_DRAFT="$M/Qwen3-4B-DFlash-bf16.gguf" ENC="$M/encoders" E2E_PORT="$PORT" J="$J" \
    timeout 4200 bash "$RD/cuda-leg.sh" 2>&1 | tee "$L/cuda-leg.out" | mx_class |
    sed -u 's/^\([A-Z]*\) \( *\)/\1 cuda-leg: /' >> "$O"
  grep -q '^DONE' "$L/cuda-leg.out" ||
    say "FAIL cuda-leg.sh did not reach DONE (log $L/cuda-leg.out)"
  say "INFO cuda-leg $(( $(date +%s) - t0 )) s";;
*) say "SKIP cuda-leg: left out of this run (GATE7_PARTS=${GATE7_PARTS:-})";;
esac
t0=$(date +%s)
make clean > /dev/null 2>&1
step "release CUDA=1 VULKAN=1 (gcc)" pin "$J" make release "${CU[@]}" "${VK[@]}" -j"$J"
if ! { [ -f build/davros-cuda.so ] && [ -f build/davros-vulkan.so ]; }; then
  say "FAIL build: a module is missing"
fi
say "INFO build $(( $(date +%s) - t0 )) s"
case " ${GATE7_PARTS:-cudaleg greedy} " in *" greedy "*)
  t0=$(date +%s)
  pin 16 env GREEDY_MODELS="$M" GREEDY_PORT="$PORT" GREEDY_THREADS=16 \
    LLAMA_SERVER="$LLAMA_SERVER" VK_ICD_FILENAMES="$NVICD" VK_DRIVER_FILES="$NVICD" \
    timeout 7200 bash "$RD/greedy.sh" "$PWD" "$RD/greedy-models.txt" "$L/greedy" \
    > "$L/greedy.stdout" 2>&1 || say "FAIL greedy.sh ended $? (log $L/greedy.stdout)"
  grep -v '^GREEDY-END' "$L/greedy/greedy.out" >> "$O"
  grep -q '^GREEDY-END' "$L/greedy/greedy.out" || say "FAIL greedy.sh did not reach its end"
  say "INFO greedy $(( $(date +%s) - t0 )) s";;
esac
say GATE7-LEG-END
