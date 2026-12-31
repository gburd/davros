#!/bin/bash
# rlib.sh: sourced by the gate legs on the host under test. W is the leg's directory (models in
# $W/models), O its result file, L its log directory.
# floor <name>: that name's least count in floors.txt (beside this file); nothing if it has none.
RLIB_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
floor() { awk -v n="$1" '$1 == n { print $2 }' "$RLIB_DIR/floors.txt" 2> /dev/null; }
# say <text>: a line of the result file.
say() { echo "$*" >> "$O"; }
# timing <what>: the next part is timed. gate.sh polls once a minute: the wait lets it read this
# line first, and it then stays away for five minutes at a time.
timing() { say "INFO timing: $*"; sleep 90; }
# step <label> <cmd...>: PASS or FAIL by the exit status; the output in $L/<label>.log, kept on
# a failure; the count of compiler warnings (file:line:col: warning:) fails the step too.
slog() { echo "$L/$(printf '%s' "$1" | tr -c 'A-Za-z0-9._-' '_').log"; }
step() {
  local n=$1 lg w; shift; lg=$(slog "$n")
  if "$@" > "$lg" 2>&1; then
    w=$(grep -cE '^[^ :]+:[0-9]+:[0-9]+: warning:' "$lg")
    if [ "$w" -gt 0 ]; then say "FAIL $n: $w compiler warnings (log $lg)"; else say "PASS $n"; fi
  else
    say "FAIL $n (exit $?; log $lg)"
  fi
}
# run <label> <cmd...>: a test binary or an e2e script. PASS needs exit 0 and a clean count line
# ("N passed, 0 failed", "N/N [tests] passed"); a skip line with exit 0 is SKIP (it did not run);
# anything else is FAIL, a missing result line included (a crash or a timeout). matrix.sh's rule.
run() {
  local label=$1 lg r rc sk; shift; lg=$(slog "$label")
  "$@" > "$lg" 2>&1; rc=$?
  r=$(grep -aE '[0-9]+ passed, [0-9]+ failed|[0-9]+/[0-9]+ (tests )?passed' "$lg" | tail -1 |
      sed 's/^ *//' | cut -c1-120)
  # Three scripts print [PASS] and [FAIL] lines and no count (e2e_prompt_cache,
  # e2e_mamba_reference, e2e_ollama_api's python part): count them.
  if [ -z "$r" ] && grep -aqE '^ *\[(PASS|FAIL)\]' "$lg"; then
    r="$(grep -acE '^ *\[PASS\]' "$lg") passed, $(grep -acE '^ *\[FAIL\]' "$lg") failed ([PASS] lines)"
  fi
  if [ -z "$r" ] && [ "$rc" = 0 ]; then
    r=$(grep -aiE 'skipp' "$lg" | tail -1 | sed 's/^ *//' | cut -c1-160)
    if [ -n "$r" ]; then say "SKIP $label: $r"; return; fi
  fi
  if [ -z "$r" ]; then say "FAIL $label: no result line (exit $rc; log $lg)"; return; fi
  # A count of nothing ("0/0 tests passed", "0 passed, 0 failed") is a run that checked nothing.
  if [ "$rc" = 0 ] && printf '%s' "$r" | grep -qE '(^|[^0-9])0/0 |(^|[^0-9])0 passed, 0 failed'; then
    say "SKIP $label: $r (it ran no check)"; return
  fi
  # A script that passes with a leg of it skipped says so on its line: a skip is not a pass.
  sk=$(grep -aiE '\(skipped|\) skipped|^ *skipped' "$lg" | head -1 | sed 's/^ *//' | cut -c1-110)
  [ -n "$sk" ] && sk=" [$(grep -aicE '\(skipped|\) skipped|^ *skipped' "$lg") skip line(s): $sk]"
  if [ "$rc" = 0 ] && printf '%s' "$r" | grep -qE ' 0 failed, [1-9][0-9]* expected failures'; then
    say "XFAIL $label: $r$sk"
  elif [ "$rc" = 0 ] && printf '%s' "$r" |
       grep -qE ' 0 failed|(^|[^0-9])([0-9]+)/\2 (tests )?passed'; then
    say "PASS $label: $r$sk"
  else
    say "FAIL $label: $r (exit $rc; log $lg)"
  fi
}
# mx_class: matrix.sh's or cuda-leg.sh's output on stdin, each line with a verdict in front.
mx_class() {
  local l f
  while IFS= read -r l; do
    case $l in
      PASS\ *|FAIL\ *) echo "$l";;
      *"COMPILER warnings:"*) echo "FAIL $l";;
      "matrix: 0 log(s) kept"*|"matrix: E2E_PORT"*|"matrix: logs of"*) echo "INFO $l";;
      "matrix: "*"log(s) kept"*) echo "FAIL $l";;
      "  test binaries:"*)   # make test's count of result lines, against its floor
        f=$(floor linux-test-result-lines)
        if [ -n "$f" ] && [ "${l##*: }" -ge "$f" ] 2> /dev/null; then echo "PASS $l (floor $f)"
        else echo "FAIL $l: under the floor of ${f:-(none in floors.txt)} (floors.txt)"; fi;;
      "  model-less skips: 0") echo "PASS $l";;
      # A gate's host has the models: a binary that skipped its model checks did not run them.
      "  model-less skips:"*) echo "FAIL $l: test binaries skipped their model checks";;
      "  test-tsan:"*)   # ThreadSanitizer's count line: no report, no fewer tests than the floor
        f=$(floor linux-tsan-tests); n=${l#*: }; n=${n%% *}
        if printf '%s' "$l" | grep -qE ', 0 ThreadSanitizer reports$' && [ -n "$f" ] &&
           [ "$n" -ge "$f" ] 2> /dev/null; then echo "PASS $l (floor $f)"
        else echo "FAIL $l: a report, or under the floor of ${f:-(none)} (floors.txt)"; fi;;
      "  kept:"*|"  whole log:"*) echo "INFO $l";;
      *"compiler warnings: 0") echo "PASS $l";;
      *"compiler warnings: "*) echo "FAIL $l";;
      *"NOT RUN"*) echo "SKIP $l";;
      DONE) ;;
      "  "*:*)
        if printf '%s' "$l" | grep -qE '\(exit [0-9]+;'; then echo "FAIL $l"
        elif printf '%s' "$l" | grep -qE ': [1-9][0-9]* pass, 0 fail$'; then echo "PASS $l"
        elif printf '%s' "$l" | grep -qE '\(skipped|\) skipped|: skipped'; then echo "SKIP $l"
        elif printf '%s' "$l" | grep -qE 'check-dst' &&
             ! printf '%s' "$l" | grep -qE 'seeds passed.*; 0 COMPILER warnings'; then echo "FAIL $l"
        elif printf '%s' "$l" | grep -qE '(^|[^0-9])0/0 |(^|[^0-9])0 passed, 0 failed'; then
          echo "SKIP $l"
        elif printf '%s' "$l" | grep -qE ' 0 failed, [1-9][0-9]* expected failures'; then
          echo "XFAIL $l"
        elif printf '%s' "$l" |
             grep -qE ' 0 failed|seeds passed|(^|[^0-9])([0-9]+)/\2 (tests )?passed'; then
          echo "PASS $l"
        else echo "FAIL $l"; fi;;
      *) echo "INFO $l";;
    esac
  done
}
# get <file under $W/models> <url>: a model from Hugging Face, once.
get() {
  [ -s "$W/models/$1" ] ||
    curl -fsSL --retry 3 --max-time 2400 -o "$W/models/$1" "$2" || say "FAIL download $1"
}
# shellcheck disable=SC2034  # the legs use it
HF=https://huggingface.co

# dev_e2e <label> <device> [names to leave out]: every e2e script that takes a device, on
# <device> (cuda, vulkan, vulkan:N), with the models of $M (the names gate3-leg.sh's setup gives
# them) and the encoder files of $ENC. A script whose model is not there gets a SKIP line.
dev_e2e() {
  local lb=$1 k=$2 not=" ${3:-} " moe
  e() {
    local n=$1 f p; shift
    case $not in *" $n "*) return;; esac
    for f in "$@"; do
      case $f in "$M"/*|*="$M"/*|*="$ENC"/*) p=${f#*=}; [ -e "$p" ] || { say "SKIP $lb $n: no $p"; return; };;
      esac
    done
    run "$lb $n" "$@"
  }
  moe=$M/TinyMixtral-4x248M-MoE.Q4_K_M.gguf
  # CUDA's attention takes head widths 64, 128 and 256 only (e2e_moe_split.sh's usage).
  [ "${k%%:*}" = cuda ] && moe=$M/Qwen3-0.9B-A0.6B.Q4_K_M.gguf
  e e2e_cli_device timeout 1200 bash tests/e2e_cli_device.sh "$M/smollm2-q8_0.gguf" "$k"
  e e2e_gpu_split env E2E_DEVICE="$k" DAVROS_GPU_SPLIT_QKNORM_MODEL="$M/Qwen3-0.6B-Q8_0.gguf" \
      timeout 1800 bash tests/e2e_gpu_split.sh "$M/smollm2.gguf"
  e e2e_gpu_spec env E2E_DEVICE="$k" timeout 1800 bash tests/e2e_gpu_spec.sh \
      "$M/smollm2-1.7b-q8_0.gguf"
  e e2e_prompt_cache_device env E2E_DEVICE="$k" timeout 1200 \
      bash tests/e2e_prompt_cache_device.sh "$M/smollm2-q8_0.gguf" --placement single
  e e2e_parallel env E2E_PARALLEL_ARGS="--device $k --placement single" timeout 900 \
      bash tests/e2e_parallel.sh "$M/smollm2.gguf"
  # The draft on the device is CUDA's (row 3-134); Vulkan's is row 3-140, not on master.
  [ "${k%%:*}" = cuda ] && e "e2e_gpu_spec (device DFlash draft)" env E2E_DEVICE="$k" E2E_DEVICE_DRAFT=1 \
      E2E_HIDDEN_DRAFT="$M/Qwen3-4B-DFlash-bf16.gguf" timeout 2400 \
      bash tests/e2e_gpu_spec.sh "$M/Qwen3-4B-Q8_0.gguf"
  e e2e_moe_split env E2E_DEVICE="$k" timeout 1800 bash tests/e2e_moe_split.sh "$moe"
  e e2e_multi_gpu env E2E_DEVICE="$k" timeout 900 bash tests/e2e_multi_gpu.sh "$M/smollm2-q8_0.gguf"
  e e2e_engine_process env E2E_DEVICE="$k" timeout 1500 \
      bash tests/e2e_engine_process.sh "$M/smollm2-q8_0.gguf"
  e "e2e_engine_restart (pipeline)" env E2E_MODE=pipeline E2E_DEVICE="$k" timeout 1500 \
      bash tests/e2e_engine_restart.sh "$M/smollm2-q8_0.gguf"
  e e2e_batch_invariance env E2E_BI_DEVICE="$k" timeout 1800 \
      bash tests/e2e_batch_invariance.sh "$M/smollm2-q8_0.gguf"
  e e2e_lora env E2E_LORA_DEVICE="$k" timeout 1800 bash tests/e2e_lora.sh "$M/smollm2.gguf"
  e e2e_steering env E2E_STEER_DEVICE="$k" timeout 1500 bash tests/e2e_steering.sh "$M/smollm2.gguf"
  e e2e_kv_disk env E2E_KV_DEVICE="$k" timeout 2400 bash tests/e2e_kv_disk.sh "$M/smollm2.gguf"
  e e2e_embeddings env E2E_DEVICE="$k" DAVROS_EMBED_MODEL="$M/bge-small-en-v1.5-f16.gguf" \
      timeout 1500 bash tests/e2e_embeddings.sh "$M/smollm2-q8_0.gguf"
  e e2e_encoders env E2E_DEVICE="$k" DAVROS_MODERNBERT_EMBED="$ENC/modernbert-embed-base-f32.gguf" \
      DAVROS_MODERNBERT_RERANK="$ENC/gte-reranker-modernbert-base-f32.gguf" \
      DAVROS_DECISION_MODEL="$ENC/typed-decisions-f32.gguf" timeout 2400 bash tests/e2e_encoders.sh
  # Its MoE case (a step in several submits) skips without the model: give it one.
  [ "${k%%:*}" = vulkan ] && e e2e_gpu_step_fail env \
      E2E_STEP_FAIL_MOE="$M/TinyMixtral-4x248M-MoE.Q4_K_M.gguf" timeout 1200 \
      bash tests/e2e_gpu_step_fail.sh "$M/smollm2-q8_0.gguf"
}
