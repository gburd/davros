#!/bin/bash
# gate4-leg.sh [part] (started by gate.sh on a Fedora host with podman, llvmpipe and an Intel
# GPU; RD is this script's directory): release-candidate gate 4. With no argument it runs its
# three parts in order; GATE4_PARTS picks the parts of a rerun (igpu1 and igpu2 need cpu's
# build). Hold the GPU for the igpu parts: nothing else may use it meanwhile.
#   cpu   the HIP module in the image GATE4_HIP_IMAGE (0 warnings, no undefined cuda*
#         symbol, the CUDA tests build for HIP); `make dist` in the image GATE4_DIST_IMAGE
#         and RELEASING.md's checks of the binary; the e2e scripts that need a Hugging Face
#         directory and the Mamba file; release VULKAN=1 and the Vulkan test binaries at
#         release flags; the llvmpipe leg (test_vk_ops, test_vk_model, three e2e scripts)
#   igpu1 the Intel GPU: test_vk_ops, test_vk_prefill, test_vk_model on SmolLM2-135M Q8_0 (+ the MLA
#         tiny), Qwen3-0.6B Q8_0 and LFM2-1.2B Q8_0, test_enc_device
#   igpu2 the Intel GPU: every e2e script that takes a device
# Environment:
#   GATE4_MODELS      the host's model directory (the names are listed below; a missing file
#                     gives its steps a SKIP or FAIL line)
#   GATE4_HIP_IMAGE   default localhost/davros-hip:7.2.4; GATE4_DIST_IMAGE default
#                     localhost/davros-dist:f44
#   GATE4_VK          make variables for a Vulkan toolchain outside /usr (GLSLC=, VK_HEADERS=,
#                     VK_LOADER=); GATE4_MOUNT: a directory the containers must also see
#   E2E_PYTHON        a python with the e2e scripts' packages; E2E_PORT (8982)
# Result lines in $RD/gate4.out, ending GATE4-LEG-END; logs in $RD/logs.
set -u
P=${1:-all}
RD=$(cd "$(dirname "$0")" && pwd)
O=$RD/gate4.out; L=$RD/logs; mkdir -p "$L"
. "$RD/rlib.sh"
ulimit -c 0
J=${GATE4_J:-6}; A=${GATE4_MODELS:?the model directory of this host}; M=$RD/models; ENC=$M/encoders
EA=${GATE4_ENC:-$A/encoders}   # the encoder files (ModernBERT embed and rerank, typed-decisions, bge-small)
# shellcheck disable=SC2206  # GATE4_VK is a list of make variables
VKA=(${GATE4_VK:-})
HIPI=${GATE4_HIP_IMAGE:-localhost/davros-hip:7.2.4}; DISTI=${GATE4_DIST_IMAGE:-localhost/davros-dist:f44}
MNT=(-v "$RD:$RD:z"); [ -n "${GATE4_MOUNT:-}" ] && MNT+=(-v "$GATE4_MOUNT:$GATE4_MOUNT:z")
if [ "$P" = all ]; then
  : > "$O"
  cd "$RD" && find V -depth -delete 2> /dev/null
  tar xf V.tar && tar xf Vx.tar || { say "FAIL untar"; say GATE4-LEG-END; exit 1; }
  for p in ${GATE4_PARTS:-cpu igpu1 igpu2}; do bash "$RD/gate4-leg.sh" "$p"; done
  say GATE4-LEG-END
  exit 0
fi
ICD=/usr/share/vulkan/icd.d
LVP=$(ls $ICD/lvp_icd*.json 2> /dev/null | head -1)
IGPU=$ICD/intel_icd.x86_64.json
W='^[^ :]+:[0-9]+:[0-9]+: warning:'
export E2E_PORT=${E2E_PORT:-8982} E2E_PYTHON=${E2E_PYTHON:-python3}
cd "$RD/V" || { say "FAIL no tree"; exit 1; }
export DAVROS_BACKEND_PATH=$PWD/build

# The models under the names rlib.sh's dev_e2e uses.
mkdir -p "$M"
lnk() { [ -e "$1" ] && ln -sfn "$1" "$M/$2"; }
lnk $A/SmolLM2-135M-Instruct-f16.gguf smollm2.gguf
lnk $A/SmolLM2-135M-Instruct-Q8_0.gguf smollm2-q8_0.gguf
lnk $A/SmolLM2-1.7B-Instruct-Q8_0.gguf smollm2-1.7b-q8_0.gguf
lnk $A/SmolLM2-1.7B-Instruct-Q4_K_M.gguf smollm2-1.7b-q4_k_m.gguf
lnk $A/Qwen3-0.6B-Q8_0.gguf Qwen3-0.6B-Q8_0.gguf
lnk $A/Qwen3-0.9B-A0.6B.Q4_K_M.gguf Qwen3-0.9B-A0.6B.Q4_K_M.gguf
lnk $A/TinyMixtral-4x248M-MoE.Q4_K_M.gguf TinyMixtral-4x248M-MoE.Q4_K_M.gguf
lnk $A/lfm2/LFM2-1.2B-Q8_0.gguf LFM2-1.2B-Q8_0.gguf
lnk $EA/bge-small-f32.gguf bge-small-en-v1.5-f16.gguf
lnk $EA encoders
lnk $A/mla-tiny.gguf mla-tiny.gguf
ln -sfn "$M" models

tvm() { local lb=$1 m=$2; shift 2
  run "$lb test_vk_model $m" env "$@" DAVROS_VK_DEVICE=0 DAVROS_TEST_MODEL="$M/$m" timeout 3600 \
      ./build/tests/test_vk_model; }
# vk_ops <label>: test_vk_ops with its device line; a missing count line is a crash.
vk_ops() {
  run "$1 test_vk_ops" env DAVROS_VK_DEVICE=0 timeout 2400 ./build/tests/test_vk_ops
  say "INFO $1 $(grep -a -m1 -i 'device:' "$(slog "$1 test_vk_ops")" 2> /dev/null |
      sed 's/^ *//' | cut -c1-110)"
}
hangs() { journalctl -k --no-pager 2> /dev/null | grep -c 'GPU HANG'; }

case $P in
cpu)
  say "INFO host $(nproc) CPUs, load $(cut -d' ' -f1-3 /proc/loadavg), $(gcc --version | head -1)"
  # ---- HIP in podman ----
  t0=$(date +%s)
  make clean > /dev/null 2>&1
  nice -n 10 podman run --rm --userns=keep-id "${MNT[@]}" -w "$PWD" \
      "$HIPI" bash -c '
        make build/davros-hip.so HIP=1 HIP_ARCH="gfx90a gfx942 gfx1100" -j6; echo "hip-module rc=$?"
        for b in test_cu_ops test_cu_model; do
          make build/tests/$b HIP=1 HIP_ARCH="gfx90a gfx942 gfx1100" -j6; echo "hip-$b rc=$?"
        done' > "$L/hip.log" 2>&1
  w=$(grep -c ' warning' "$L/hip.log"); u=$(nm -D build/davros-hip.so 2> /dev/null | grep -cE ' U cuda')
  if grep -q '^hip-module rc=0' "$L/hip.log" && [ "$w" = 0 ] && [ "$u" = 0 ] && [ -f build/davros-hip.so ]; then
    say "PASS HIP module (podman davros-hip:7.2.4): 0 warnings, 0 undefined cuda* symbols"
  else
    say "FAIL HIP module: $(grep -o '^hip-module rc=[0-9]*' "$L/hip.log"), $w warnings, $u undefined" \
        "cuda* symbols (log $L/hip.log)"
  fi
  for b in test_cu_ops test_cu_model; do
    grep -q "^hip-$b rc=0" "$L/hip.log" && say "PASS HIP build of $b" ||
      say "FAIL HIP build of $b (log $L/hip.log)"
  done
  say "INFO HIP $(( $(date +%s) - t0 )) s"

  # ---- make dist in the f44 image, then docs/RELEASING.md's checks of the binary ----
  t0=$(date +%s)
  make clean > /dev/null 2>&1
  nice -n 10 podman run --rm --userns=keep-id "${MNT[@]}" -w "$PWD" \
      "$DISTI" bash -c '
        make dist CC=gcc -j6; echo "dist rc=$?"
        make check-dist-vnni CC=gcc -j6; echo "dist-vnni rc=$?"' > "$L/dist.log" 2>&1
  w=$(grep -cE "$W" "$L/dist.log")
  if grep -q '^dist rc=0' "$L/dist.log" && [ "$w" = 0 ] && [ -x davros ]; then
    say "PASS make dist (podman davros-dist:f44): 0 warnings"
  else
    say "FAIL make dist: $(grep -o '^dist rc=[0-9]*' "$L/dist.log"), $w warnings (log $L/dist.log)"
  fi
  # Two runs of the program, the second with VNNI turned off; a CPU without VNNI skips the kernels.
  r=$(grep -cE '^=== ([0-9]+)/\1 tests passed ===$' "$L/dist.log")
  sk=$(grep -c '(no AVX-512 VNNI on this CPU' "$L/dist.log")
  if grep -q '^dist-vnni rc=0' "$L/dist.log" && [ "$r" = 2 ]; then
    say "PASS make check-dist-vnni: $r runs passed, $sk of them without VNNI"
  else
    say "FAIL make check-dist-vnni: $r of 2 runs passed (log $L/dist.log)"
  fi
  if [ -x davros ]; then
    d=$(ldd ./davros | grep -vE 'libc\.so|libm\.so|ld-linux|linux-vdso|libdl|libpthread|librt' |
        awk '{print $1}' | paste -sd' ' -)
    [ -z "$d" ] && say "PASS dist ldd: only libc, libm and ld" || say "FAIL dist ldd: also $d"
    ./davros --version > "$L/dist-version.log" 2>&1 && say "PASS dist --version:" \
        "$(head -1 "$L/dist-version.log" | cut -c1-60)" || say "FAIL dist --version"
    ok=1
    for b in scalar avx2 avx512f vnni; do
      TN_FORCE_BACKEND=$b ./davros --version > /dev/null 2>&1 || { ok=0; say "FAIL dist TN_FORCE_BACKEND=$b"; }
    done
    [ $ok = 1 ] && say "PASS dist TN_FORCE_BACKEND scalar, avx2, avx512f, vnni"
    k=
    for c in "" avx512f avx2; do
      k="$k [$(TN_CPU_DISABLE=$c ./davros --version 2>&1 | grep -m1 'Model kernels' | sed 's/^ *//')]"
    done
    case $k in *"[]"*) say "FAIL dist Model kernels line missing:$k";;
               *) say "PASS dist kernels with TN_CPU_DISABLE '', avx512f, avx2:$k";; esac
    for m in smollm2.gguf smollm2-q8_0.gguf; do
      ./davros --model "$M/$m" --prompt "What is the capital of France?" --max-tokens 16 \
        --temperature 0 --threads 2 --no-update-check 2> /dev/null | grep -q Paris &&
        say "PASS dist golden Paris ($m)" || say "FAIL dist golden Paris ($m)"
    done
  fi
  say "INFO dist $(( $(date +%s) - t0 )) s"

  # ---- e2e scripts that need this host's files, on a native release build ----
  t0=$(date +%s)
  make clean > /dev/null 2>&1
  step "gcc release (native)" make release CC=gcc -j$J
  H=$A/hf/SmolLM2-135M-Instruct
  run "e2e_safetensors" timeout 1800 bash tests/e2e_safetensors.sh $H \
      $A/hfgguf/SmolLM2-135M-Instruct-bf16.gguf
  run "e2e_fit" timeout 2400 bash tests/e2e_fit.sh $H "$M/smollm2-q8_0.gguf"
  run "e2e_mamba_reference" timeout 900 bash tests/e2e_mamba_reference.sh $A/mamba-130m-hf.f16.gguf
  grep -aq 'PASS\|OK\|match' "$(slog e2e_mamba_reference)" 2> /dev/null
  say "INFO host-only e2e $(( $(date +%s) - t0 )) s"

  # ---- the Vulkan build (the host's toolchain) and the llvmpipe leg ----
  t0=$(date +%s)
  make clean > /dev/null 2>&1
  REL=$(make -s -p VULKAN=1 2> /dev/null | sed -n 's/^CFLAGS_RELEASE *= *//p' | head -1)
  step "release VULKAN=1 (gcc)" make release VULKAN=1 "${VKA[@]}" CC=gcc -j$J
  step "Vulkan test binaries (release flags)" make VULKAN=1 "${VKA[@]}" CC=gcc CFLAGS_DEBUG="$REL" \
      -j$J build/tests/test_vk_ops build/tests/test_vk_model build/tests/test_vk_prefill \
      build/tests/test_enc_device
  say "INFO devices: $(./davros --list-devices 2>&1 | grep -E '^[0-9]+ ' | cut -c1-60 | paste -sd';' -)"
  export VK_ICD_FILENAMES=$LVP VK_DRIVER_FILES=$LVP
  vk_ops llvmpipe
  tvm llvmpipe smollm2-q8_0.gguf DAVROS_TEST_MLA_MODEL="$M/mla-tiny.gguf"
  run "llvmpipe e2e_gpu_split" env DAVROS_GPU_SPLIT_QKNORM_MODEL="$M/Qwen3-0.6B-Q8_0.gguf" \
      timeout 1800 bash tests/e2e_gpu_split.sh "$M/smollm2.gguf"
  run "llvmpipe e2e_prompt_cache_device" timeout 1800 bash tests/e2e_prompt_cache_device.sh \
      "$M/smollm2-q8_0.gguf" --placement single
  run "llvmpipe e2e_cli_device" timeout 1200 bash tests/e2e_cli_device.sh "$M/smollm2-q8_0.gguf" vulkan
  say "INFO Vulkan build + llvmpipe $(( $(date +%s) - t0 )) s"
  ;;
igpu1)
  t0=$(date +%s); h0=$(hangs)
  export VK_ICD_FILENAMES=$IGPU VK_DRIVER_FILES=$IGPU
  vk_ops IGPU
  tvm IGPU smollm2-q8_0.gguf DAVROS_TEST_MLA_MODEL="$M/mla-tiny.gguf"
  tvm IGPU Qwen3-0.6B-Q8_0.gguf
  tvm IGPU LFM2-1.2B-Q8_0.gguf
  EL=$(find "$EA" -maxdepth 1 -name '*f32.gguf' | sort | paste -sd: -)
  run "IGPU test_enc_device" env DAVROS_VK_DEVICE=0 DAVROS_TEST_ENC_DEVICE=vulkan \
      DAVROS_TEST_ENCODERS="$EL" timeout 2400 ./build/tests/test_enc_device
  h1=$(hangs)
  [ "$h1" = "$h0" ] && say "PASS IGPU tests: no i915 GPU HANG during them ($h1 since boot)" ||
    say "FAIL IGPU tests: $((h1 - h0)) i915 GPU HANG line(s) during them (journalctl -k)"
  say "INFO IGPU tests $(( $(date +%s) - t0 )) s"
  ;;
igpu2)
  t0=$(date +%s); h0=$(hangs)
  export VK_ICD_FILENAMES=$IGPU VK_DRIVER_FILES=$IGPU
  dev_e2e IGPU vulkan
  h1=$(hangs)
  [ "$h1" = "$h0" ] && say "PASS IGPU e2e: no i915 GPU HANG during them ($h1 since boot)" ||
    say "FAIL IGPU e2e: $((h1 - h0)) i915 GPU HANG line(s) during them (journalctl -k)"
  say "INFO IGPU e2e $(( $(date +%s) - t0 )) s"
  ;;
*) say "FAIL unknown part $P";;
esac
:
