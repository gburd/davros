#!/bin/bash
# gate1-leg.sh (started by gate.sh on an x86-64 host with AVX-512, Ubuntu 24.04, sudo for apt;
# W is this script's directory, the tree's tars are in it): release-candidate gate 1.
#   setup     apt (clang, glslc, Vulkan headers, llvmpipe), the models, the e2e venv
#   matrix    matrix.sh: gcc and clang release/test/debug, golden Paris,
#             golden_regression, every e2e it names, VULKAN=1 on llvmpipe, check-dst 50 seeds
#             with each compiler, check-eval; each of its lines gets a verdict (rlib.sh mx_class)
#   replay    tests/fuzz corpus replay, gcc and clang, one line per target
#   fuzz      make fuzz CC=clang, then FUZZ_SECS (600) of libFuzzer per target, all at once
# e2e_encoders wants files no public URL has: $W/models/encoders/ (ModernBERT embed and rerank,
# typed-decisions) and $W/models/encoders-api/ (qwen3-reranker-0.6b-f32, typed-decisions-f32);
# gate.sh's GATE_MODELS copies them. Without them the matrix prints no e2e_encoders line: SKIP.
# Environment: FUZZ_SECS (600), E2E_PORT (8982).
# Result lines in $W/gate1.out, logs in $W/logs; ends GATE1-LEG-END.
set -u
W=$(cd "$(dirname "$0")" && pwd)
O=$W/gate1.out; L=$W/logs; mkdir -p "$L" "$W/models" "$W/fuzz"; : > "$O"
. "$W/rlib.sh"
ulimit -c 0
J=$(nproc)

# ---- setup ----
sudo -n cloud-init status --wait > /dev/null 2>&1
while sudo -n fuser /var/lib/dpkg/lock-frontend > /dev/null 2>&1; do sleep 10; done
# shellcheck disable=SC2024  # the log is ours to write; only apt-get needs root
sudo -n env DEBIAN_FRONTEND=noninteractive apt-get install -y -q clang lld build-essential \
    libclang-rt-18-dev python3-venv glslc libvulkan-dev mesa-vulkan-drivers openssl \
    > "$L/apt.log" 2>&1 || say "FAIL setup apt (log $L/apt.log)"
B=$HF/bartowski
get smollm2.gguf $B/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-f16.gguf
get smollm2-q8_0.gguf $B/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q8_0.gguf
get SmolLM2-1.7B-Instruct-Q8_0.gguf \
    $B/SmolLM2-1.7B-Instruct-GGUF/resolve/main/SmolLM2-1.7B-Instruct-Q8_0.gguf
get Qwen3-0.6B-Q8_0.gguf $HF/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf
get Qwen3.5-0.8B-Q8_0.gguf $HF/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q8_0.gguf
get Llama-3.2-1B-Instruct-Q8_0.gguf \
    $B/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q8_0.gguf
get gpt-oss-20b-MXFP4.gguf $HF/ggml-org/gpt-oss-20b-GGUF/resolve/main/gpt-oss-20b-MXFP4.gguf
mkdir -p "$W/models/encoders-api" "$W/models/encoders"
get encoders-api/qwen3-embedding-0.6b-q8_0.gguf \
    $HF/Qwen/Qwen3-Embedding-0.6B-GGUF/resolve/main/Qwen3-Embedding-0.6B-Q8_0.gguf
get encoders-api/qwen3-reranker-0.6b-q8_0.gguf \
    $HF/ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF/resolve/main/qwen3-reranker-0.6b-q8_0.gguf
get qwen2.5-0.5b-instruct-q8_0.gguf \
    $HF/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q8_0.gguf
get TinyMixtral-4x248M-MoE.Q4_K_M.gguf \
    $HF/mradermacher/TinyMixtral-4x248M-MoE-GGUF/resolve/main/TinyMixtral-4x248M-MoE.Q4_K_M.gguf
get bge-small-en-v1.5-f16.gguf \
    $HF/CompendiumLabs/bge-small-en-v1.5-gguf/resolve/main/bge-small-en-v1.5-f16.gguf
[ -x $W/venv-e2e/bin/python ] || python3 -m venv $W/venv-e2e > /dev/null 2>&1
$W/venv-e2e/bin/pip -q install openai anthropic jsonschema ollama numpy > "$L/pip.log" 2>&1 ||
  say "FAIL setup venv (log $L/pip.log)"
cd "$W" && find V -depth -delete 2> /dev/null
tar xf V.tar && tar xf Vx.tar && cd V || { say "FAIL untar"; say GATE1-LEG-END; exit 1; }
ln -sfn "$W/models" models
say "INFO host $(nproc) vCPU, $(gcc --version | head -1), $(clang --version | head -1)"
say "INFO models: $(find $W/models -name '*.gguf' | wc -l) files, encoders" \
    "$(find "$W/models/encoders" -name '*.gguf' | wc -l) and" \
    "$(find "$W/models/encoders-api" -name '*.gguf' | wc -l) of them encoder files"

# ---- the DoD matrix ----
export E2E_PORT=${E2E_PORT:-8982} E2E_PYTHON=$W/venv-e2e/bin/python
export MATRIX_MODELS=$W/models
t0=$(date +%s)
J=$J MATRIX_LOGS=$L/mx DST_SEEDS=50 bash "$W/matrix.sh" 2>&1 | tee "$L/matrix.out" | mx_class >> "$O"
grep -q '^matrix: [0-9]* log(s) kept' "$L/matrix.out" || say "FAIL matrix: did not reach its end"
for e in e2e_encoders 'e2e_tools (gpt-oss-20b harmony)' e2e_rows_beside_gen 'check-dst clang' \
         e2e_long_context e2e_two_turn_device e2e_ops e2e_expert_stream; do
  grep -qF "  $e:" "$L/matrix.out" || say "SKIP matrix $e: matrix.sh printed no line for it"
done
say "INFO matrix $(( $(date +%s) - t0 )) s"

# ---- the portable build's VNNI kernels: the second of the two runs has VNNI turned off ----
if grep -qw avx512_vnni /proc/cpuinfo; then
  make clean > /dev/null 2>&1
  make check-dist-vnni CC=gcc -j"$J" > "$L/dist-vnni.log" 2>&1; rc=$?
  r=$(grep -cE '^=== ([0-9]+)/\1 tests passed ===$' "$L/dist-vnni.log")
  sk=$(grep -c '(no AVX-512 VNNI on this CPU' "$L/dist-vnni.log")
  if [ $rc = 0 ] && [ "$r" = 2 ] && [ "$sk" = 1 ]; then
    say "PASS make check-dist-vnni: one run on the VNNI kernels, one with VNNI turned off"
  else
    say "FAIL make check-dist-vnni: exit $rc, $r of 2 runs passed, $sk without VNNI" \
        "(1 expected; log $L/dist-vnni.log)"
  fi
else
  say "SKIP make check-dist-vnni: this CPU has no AVX-512 VNNI"
fi

# ---- fuzz corpus replay (also inside make test; here one line per target and compiler) ----
t0=$(date +%s)
FZ=$(ls tests/fuzz/fuzz_*.c | sed 's|^tests/\(.*\)\.c$|build/tests/\1|')
for cc in gcc clang; do
  cxx=$([ $cc = clang ] && echo clang++ || echo g++)
  make clean > /dev/null 2>&1
  # shellcheck disable=SC2086  # FZ is a list of targets
  step "fuzz replay build ($cc)" sh -c "make test-objs CC=$cc CXX=$cxx -j$J &&
      make CC=$cc CXX=$cxx -j$J $(echo $FZ)"
  for b in $FZ; do
    n=$(basename "$b"); lg=$L/replay-$cc-$n.log
    timeout 1200 "./$b" > "$lg" 2>&1; rc=$?
    r=$(grep -a 'inputs replayed, no failure' "$lg" | tail -1 | cut -c1-100)
    if [ $rc = 0 ] && [ -n "$r" ]; then say "PASS replay $cc $r"
    else say "FAIL replay $cc $n (exit $rc; log $lg)"; fi
  done
done
say "INFO fuzz replay $(( $(date +%s) - t0 )) s"

# ---- libFuzzer: FUZZ_SECS per target, every target at once (one core each) ----
t0=$(date +%s)
S=${FUZZ_SECS:-600}
make clean > /dev/null 2>&1
step "make fuzz CC=clang" make fuzz CC=clang -j"$J"
mkdir -p "$L/fuzz-art"; pids=()
for src in tests/fuzz/fuzz_*.c; do
  t=$(basename "$src" .c); t=${t#fuzz_}
  [ -x build/fuzz/fuzz_$t ] || { say "FAIL fuzz $t: no binary"; continue; }
  mkdir -p $W/fuzz/$t
  d=; [ -f tests/fuzz/dict/$t.dict ] && d=-dict=tests/fuzz/dict/$t.dict
  ( # shellcheck disable=SC2086  # d is one optional flag
    timeout $((S + 300)) ./build/fuzz/fuzz_$t $d -max_total_time=$S -timeout=10 \
      -rss_limit_mb=2048 -print_final_stats=1 -artifact_prefix="$L/fuzz-art/$t-" \
      $W/fuzz/$t tests/fuzz/corpus/$t > "$L/fuzz-$t.log" 2>&1
    echo $? > "$L/fuzz-$t.rc" ) &
  pids+=($!)
done
[ ${#pids[@]} -gt 0 ] && wait "${pids[@]}"
for src in tests/fuzz/fuzz_*.c; do
  t=$(basename "$src" .c); t=${t#fuzz_}
  [ -f "$L/fuzz-$t.rc" ] || continue
  rc=$(cat "$L/fuzz-$t.rc")
  art=$(find "$L/fuzz-art" -name "$t-*" | wc -l)
  ex=$(sed -n 's/^stat::number_of_executed_units: *//p' "$L/fuzz-$t.log" | tail -1)
  if [ "$rc" = 0 ] && [ "$art" = 0 ] && [ -n "$ex" ]; then say "PASS fuzz $t: $ex runs in $S s"
  else say "FAIL fuzz $t: exit $rc, $art artifact(s), ${ex:-no} runs (log $L/fuzz-$t.log)"; fi
done
say "INFO libFuzzer $(( $(date +%s) - t0 )) s"
say GATE1-LEG-END
