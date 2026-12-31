#!/bin/bash
# matrix.sh: the definition-of-done matrix in the current tree. Prints one line per step.
# Models come from ./models, then from MATRIX_MODELS (default $HOME/models); the encoder files
# from MATRIX_ENC, MATRIX_ENC_API and MATRIX_ENC_BERT (default: encoders, encoders-api and
# encoders-bert under MATRIX_MODELS). A model or a test the host or the tree lacks prints a
# "skipped" line. Logs go under MATRIX_LOGS (default $HOME/matrix-logs/<time>-<pid>).
J=${J:-16}
# Each run gets its own e2e port, so two matrices on one host do not collide on the scripts'
# default 8099 (2026-11-30: e2e_utf8 0/11 and e2e_parallel 2/15 under four concurrent matrices).
# A caller's E2E_PORT wins.  Below 32768, where Linux takes the local ports of outgoing
# connections from: one of those on the port makes a server's bind fail.
export E2E_PORT=${E2E_PORT:-$((20000 + $$ % 12000))}
echo "matrix: E2E_PORT=$E2E_PORT"
# Every step's, script's and test's whole output goes to a file in one directory a run
# (MATRIX_LOGS wins); a passing one's is removed, so what stays there is what failed and the
# matrix's FAIL line names it (row 1-91: a one-off e2e_engine_process 48/1 left nothing to read).
# E2E_KEEP_LOGS: the scripts that take it keep the server's log at the failing check there too.
MX_MODELS=${MATRIX_MODELS:-$HOME/models}
MX_LOGS=${MATRIX_LOGS:-$HOME/matrix-logs/$(date -u +%Y%m%dT%H%M%SZ)-$$}
mkdir -p "$MX_LOGS"
export E2E_KEEP_LOGS=${E2E_KEEP_LOGS:-$MX_LOGS/server}
echo "matrix: logs of what fails in $MX_LOGS"
mxlog() { echo "$MX_LOGS/$(printf '%s' "$1" | tr -c 'A-Za-z0-9._-' '_').log"; }
# A compiler warning is file:line:col: warning: (gcc, clang); the loader's runtime
# '[gguf_loader] warning:' lines from the test fixtures are expected and not counted.
step() { local name=$1; shift; if "$@" > /tmp/matrix-$$.log 2>&1; then echo "PASS $name"; else echo "FAIL $name"; tail -15 /tmp/matrix-$$.log; cp /tmp/matrix-$$.log "$(mxlog "$name")"; echo "  whole log: $(mxlog "$name")"; fi; w=$(grep -cE '^[^ :]+:[0-9]+:[0-9]+: warning:' /tmp/matrix-$$.log); [ "$w" -gt 0 ] && { echo "  $w COMPILER warnings:"; grep -E '^[^ :]+:[0-9]+:[0-9]+: warning:' /tmp/matrix-$$.log | sort -u | head -5; }; }
# run <label> <cmd...>: an e2e script or test binary, its output in its log; prints "  <label>:
# <result>", the last "N passed, M failed" or "N/M passed" line, or, with exit 0 and no count, its
# skip line. With neither it prints "FAIL <label>: no result line" (a crash, a timeout, a missing
# python package; row 1-95). A non-zero exit is added to the line. The log stays unless the exit
# is 0 and the line a clean result.
run() {
  local label=$1 lg r rc; shift
  lg=$(mxlog "$label")
  "$@" > "$lg" 2>&1; rc=$?
  r=$(grep -aE '[0-9]+ passed, [0-9]+ failed|[0-9]+/[0-9]+ (tests )?passed' "$lg" | tail -1)
  [ -z "$r" ] && [ "$rc" = 0 ] && r=$(grep -aE '\(skipped|\) skipped' "$lg" | tail -1)
  if [ -z "$r" ]; then echo "FAIL $label: no result line (exit $rc; log $lg)"; return; fi
  r=$(printf '%s' "$r" | sed 's/^ *//')
  if [ "$rc" != 0 ]; then echo "  $label: $r (exit $rc; log $lg)"; return; fi
  # A run that checked nothing ("0/0 tests passed", "0 passed, 0 failed") is a skip, not a pass
  # (row 1-106: test_vk_prefill counted as clean in the rc gates). Its log is kept, with the reason.
  if printf '%s' "$r" | grep -qE '(^|[^0-9])0/0 (tests )?passed|(^|[^0-9])0 passed, 0 failed'; then
    echo "SKIP $label: ran no checks: $(grep -aiE 'skipp' "$lg" | tail -1 | sed 's/^ *//' | cut -c1-120) (log $lg)"
    return
  fi
  echo "  $label: $r"
  # Kept unless the line is a clean result: "0 failed", "N/N passed" or a skip.
  printf '%s' "$r" | grep -qE ' 0 failed|(^|[^0-9])([0-9]+)/\2 (tests )?passed( ===)?$|^\(skipped|\) skipped' &&
    rm -f "$lg"
}
# The count is of result lines ("tests passed"), one a binary that reports. A binary that skipped its
# model checks still counts there, so the skips are named beside it: 0 on a host with the models.
summ() { grep -cE 'tests passed' /tmp/matrix-$$.log | sed 's/^/  test binaries: /'
         echo "  model-less skips: $(grep -cE '\(no model[^)]*\) skipped' /tmp/matrix-$$.log)"; }
for cc in ${MATRIX_CCS:-gcc clang}; do
  cxx=$([ $cc = clang ] && echo clang++ || echo g++)
  make clean >/dev/null 2>&1
  step "$cc release" make release CC=$cc CXX=$cxx -j$J
  step "$cc test" make test CC=$cc CXX=$cxx -j$J; summ
  step "$cc debug" make debug CC=$cc CXX=$cxx -j$J
done
# ThreadSanitizer over the Makefile's TSAN_TESTS, with clang and clang++ (the tests link with $(CXX):
# with CC=clang alone that is g++, and the binary carries gcc's runtime). `setarch -R`: Ubuntu 24.04's
# address-space randomisation is too wide for clang 18's runtime. The target fails on any report.
# About 4 minutes on 16 cores. MATRIX_TSAN=0 skips it.
if [ "${MATRIX_TSAN:-1}" = 1 ] && grep -q '^test-tsan:' Makefile; then
  make clean >/dev/null 2>&1
  step "clang test-tsan" setarch "$(uname -m)" -R make test-tsan CC=clang CXX=clang++ -j$J
  echo "  test-tsan: $(grep -c '^=== Running .* under TSan' /tmp/matrix-$$.log) tests," \
       "$(grep -c 'WARNING: ThreadSanitizer' /tmp/matrix-$$.log) ThreadSanitizer reports"
else
  echo "  clang test-tsan: skipped (MATRIX_TSAN=0, or a tree without the target)"
fi
make clean >/dev/null 2>&1
step "gcc release (final)" make release CC=gcc -j$J
./davros --model models/smollm2.gguf --prompt "What is the capital of France?" --max-tokens 16 --temperature 0 --threads 1 --no-update-check 2>/dev/null | grep -q Paris && echo "PASS golden Paris" || echo "FAIL golden Paris"
for t in golden_regression e2e_utf8 e2e_parallel e2e_api_concurrency e2e_completions e2e_engine_restart e2e_server_io e2e_json_mode e2e_remote_layers e2e_sampling_api; do
  run $t timeout 900 bash tests/$t.sh $PWD/models/smollm2-q8_0.gguf
done
[ -f tests/e2e_crash_dump.sh ] && run e2e_crash_dump timeout 300 bash tests/e2e_crash_dump.sh $PWD/models/smollm2-q8_0.gguf
# Scripts newer than some branches: run each only where the tree has it.
for t in e2e_engine_process e2e_otlp; do
  [ -f tests/$t.sh ] || { echo "  $t: (no tests/$t.sh) skipped"; continue; }
  run $t timeout 900 bash tests/$t.sh $PWD/models/smollm2-q8_0.gguf
done
# e2e_dialects and e2e_tools need a model that follows tool prompts (row 1-17): Qwen3-0.6B and
# Llama-3.2-1B-Instruct Q8_0 where the host has them, and Qwen3.5-0.8B for the Qwen XML tool
# format (row 3-91); e2e_models needs a second batched model.
# Their python client packages: a fresh EC2 host has none, so make a venv once (E2E_PYTHON wins).
if [ -z "${E2E_PYTHON:-}" ] && ! python3 -c 'import openai, anthropic, jsonschema' 2>/dev/null; then
  [ -x ~/venv-e2e/bin/python ] || python3 -m venv ~/venv-e2e >/dev/null 2>&1
  ~/venv-e2e/bin/pip -q install openai anthropic jsonschema ollama >/dev/null 2>&1 \
    && export E2E_PYTHON=$HOME/venv-e2e/bin/python
fi
for QN in Qwen3-0.6B-Q8_0.gguf Llama-3.2-1B-Instruct-Q8_0.gguf Qwen3.5-0.8B-Q8_0.gguf; do
  QM=$PWD/models/$QN; [ -f $QM ] || QM=$MX_MODELS/$QN
  [ -f $QM ] || continue
  for t in e2e_dialects e2e_tools; do
    [ -f tests/$t.sh ] || continue
    A=; [ $t = e2e_tools ] && case $QN in Qwen3*) A="schema tools reasoning";; esac
    # No result line: often no openai/jsonschema on the host (set E2E_PYTHON to a venv with them).
    run "$t ($(basename $QM))" timeout 900 bash tests/$t.sh $QM $A
  done
done
# GPT-OSS harmony tool calls (row 3-91) where the host has the 20B (12 GB): e2e_tools only.
GO=$PWD/models/gpt-oss-20b-MXFP4.gguf; [ -f $GO ] || GO=$MX_MODELS/gpt-oss-20b-MXFP4.gguf
[ -f $GO ] && [ -f tests/e2e_tools.sh ] && run "e2e_tools (gpt-oss-20b harmony)" timeout 2400 bash tests/e2e_tools.sh $GO harmony
S17=$PWD/models/SmolLM2-1.7B-Instruct-Q8_0.gguf; [ -f $S17 ] || S17=$MX_MODELS/SmolLM2-1.7B-Instruct-Q8_0.gguf
[ -f $S17 ] && [ -f tests/e2e_models.sh ] && run e2e_models timeout 1500 bash tests/e2e_models.sh $PWD/models/smollm2-q8_0.gguf $S17
# e2e_encoders: the ModernBERT models (MATRIX_ENC), plus Qwen3-Reranker and the laya-converted
# typed-decisions (MATRIX_ENC_API, rows 3-34 and 3-37) where the host has them.
M=${MATRIX_ENC:-$MX_MODELS/encoders}; N=${MATRIX_ENC_API:-$MX_MODELS/encoders-api}
Q3R=; LAYA=; [ -f $N/qwen3-reranker-0.6b-f32.gguf ] && Q3R=$N/qwen3-reranker-0.6b-f32.gguf && LAYA=$N/typed-decisions-f32.gguf
# NeoBERT and EuroBERT (row 5-88) where the host has them (MATRIX_ENC_BERT).
W9=${MATRIX_ENC_BERT:-$MX_MODELS/encoders-bert}; NEO=; EURO=; [ -f $W9/neobert-f32.gguf ] && NEO=$W9/neobert-f32.gguf; [ -f $W9/eurobert-210m-f32.gguf ] && EURO=$W9/eurobert-210m-f32.gguf
[ -f tests/e2e_encoders.sh ] && [ -f $M/typed-decisions-f32.gguf ] && run e2e_encoders env DAVROS_MODERNBERT_EMBED=$M/modernbert-embed-base-f32.gguf DAVROS_MODERNBERT_RERANK=$M/gte-reranker-modernbert-base-f32.gguf DAVROS_DECISION_MODEL=$M/typed-decisions-f32.gguf DAVROS_QWEN3_RERANK=$Q3R DAVROS_LAYA_MODEL=$LAYA DAVROS_NEOBERT_EMBED=$NEO DAVROS_EUROBERT_EMBED=$EURO timeout 1800 bash tests/e2e_encoders.sh
# e2e_rows_beside_gen (3-36 B): a decoder embedder and Qwen3-Reranker, where the host has them.
QE=$N/qwen3-embedding-0.6b-q8_0.gguf; QR=$N/qwen3-reranker-0.6b-q8_0.gguf
[ -f tests/e2e_rows_beside_gen.sh ] && [ -f $QE ] && run e2e_rows_beside_gen timeout 1800 bash tests/e2e_rows_beside_gen.sh $QE $([ -f $QR ] && echo $QR)
# Row 1-105 (2026-12-26): the CPU e2e scripts no matrix named, about 20 minutes on a c7i (rows
# 5-324, 2-47 and 2-48 were found only because the rc gates ran them). e2e_ollama_api's client
# checks need the `ollama` package (the venv above installs it; without it the script's count
# line says they were skipped). A model the host lacks prints a skip line.
# pick <file> <label>: P = the file under models/ or MATRIX_MODELS, else a skip line.
pick() {
  P=$PWD/models/$1; [ -f "$P" ] || P=$MX_MODELS/$1
  [ -f "$P" ] || { echo "  $2: skipped (no $1 on this host)"; return 1; }
}
# e2e_prompt_cache prints its count line only from row 1-105's commit on.
if grep -q 'passed, {fails} failed' tests/e2e_prompt_cache.sh 2>/dev/null; then
  run e2e_prompt_cache timeout 900 bash tests/e2e_prompt_cache.sh $PWD/models/smollm2-q8_0.gguf
else
  echo "  e2e_prompt_cache: skipped (this tree's script prints no count line: before row 1-105)"
fi
for t in e2e_ops e2e_kv_disk e2e_steering e2e_tls e2e_cli_cancel e2e_repl_session e2e_lora \
         e2e_batch_invariance e2e_ollama_api; do
  run $t timeout 900 bash tests/$t.sh $PWD/models/smollm2-q8_0.gguf
done
run e2e_quantize timeout 2400 bash tests/e2e_quantize.sh $PWD/models/smollm2.gguf
# Row 3-164: a two-turn conversation, cached against cold, on the CPU (exact there: hard checks).
if [ -f tests/e2e_two_turn_device.sh ]; then
  run e2e_two_turn_device timeout 900 bash tests/e2e_two_turn_device.sh $PWD/models/smollm2-q8_0.gguf
else
  echo "  e2e_two_turn_device: skipped (this tree has no tests/e2e_two_turn_device.sh: before row 3-164)"
fi
# Row 1-130: the long-context retrieval check (a code planted in 4704 tokens), on the CPU's block pool.
if [ -f tests/e2e_long_context.sh ]; then
  run e2e_long_context timeout 900 bash tests/e2e_long_context.sh $PWD/models/smollm2-q8_0.gguf
else
  echo "  e2e_long_context: skipped (this tree has no tests/e2e_long_context.sh: before row 1-130)"
fi
pick qwen2.5-0.5b-instruct-q8_0.gguf e2e_replay && run e2e_replay timeout 900 bash tests/e2e_replay.sh "$P"
# On x86 a tree before row 5-324's fix fails this one 16/5 (GGUF rows against the x8 repack).
if grep -q 'max-tokens 128' tests/e2e_expert_stream.sh 2>/dev/null; then
  pick TinyMixtral-4x248M-MoE.Q4_K_M.gguf e2e_expert_stream &&
    run e2e_expert_stream timeout 1800 bash tests/e2e_expert_stream.sh "$P"
else
  echo "  e2e_expert_stream: skipped (this tree is before row 5-324's fix)"
fi
pick bge-small-en-v1.5-f16.gguf e2e_embeddings &&
  run e2e_embeddings env DAVROS_EMBED_MODEL="$P" timeout 900 bash tests/e2e_embeddings.sh $PWD/models/smollm2-q8_0.gguf
# The Vulkan module builds on any host with glslc and the Vulkan headers, GPU or not (glslc only
# compiles): a shader the host's glslc rejects fails here (2026-12-02: Ubuntu 24.04's glslc,
# shaderc 2023.8, rejected matmul_kq_cm.comp, and no gate built Vulkan with it). Where Mesa's
# llvmpipe is installed, test_vk_ops runs on it. On Ubuntu 24.04:
# sudo apt-get install -y glslc libvulkan-dev mesa-vulkan-drivers. Skipped without glslc or
# vulkan.h; the release binary is rebuilt after it for the steps below.
if command -v ${GLSLC:-glslc} > /dev/null && [ -f ${VK_HEADERS:-/usr}/include/vulkan/vulkan.h ]; then
  make clean >/dev/null 2>&1
  step "gcc release VULKAN=1 ($(${GLSLC:-glslc} --version 2>/dev/null | head -1))" make release VULKAN=1 CC=gcc -j$J
  LVP=$(ls /usr/share/vulkan/icd.d/lvp_icd*.json 2>/dev/null | head -1)
  if [ -n "$LVP" ] && [ -x davros ]; then
    if make VULKAN=1 CC=gcc -j$J build/tests/test_vk_ops > /tmp/matrix-$$.log 2>&1; then
      run "test_vk_ops (llvmpipe)" env VK_ICD_FILENAMES=$LVP VK_DRIVER_FILES=$LVP DAVROS_VK_DEVICE=0 timeout 1800 build/tests/test_vk_ops
    else
      echo "FAIL test_vk_ops build (VULKAN=1)"; tail -15 /tmp/matrix-$$.log
      cp /tmp/matrix-$$.log "$(mxlog "test_vk_ops build")"; echo "  whole log: $(mxlog "test_vk_ops build")"
    fi
  elif [ -n "$LVP" ]; then
    echo "  test_vk_ops: skipped (the VULKAN=1 build failed)"
  else
    echo "  test_vk_ops: skipped (no llvmpipe ICD: mesa-vulkan-drivers)"
  fi
  # Runs on an NVIDIA card build the Vulkan test binaries with the release flags (an ASan binary cannot
  # load the NVIDIA ICD); build them that way here too, with both compilers, so their warnings
  # count (row 1-68, 09a936c03).
  REL=$(make -s -p VULKAN=1 2>/dev/null | sed -n 's/^CFLAGS_RELEASE *= *//p' | head -1)
  for cc in gcc clang; do
    step "$cc VULKAN=1 test binaries (release flags)" make VULKAN=1 CC=$cc CFLAGS_DEBUG="$REL" -j$J \
        build/tests/test_vk_model build/tests/test_vk_ops build/tests/test_vk_prefill
  done
  # e2e_gpu_split needs this VULKAN=1 build and the F16 model; until 2026-12-06 it ran after the
  # plain build and always skipped. The IQ case (row 5-135) runs where the IQ2_XS file is
  # (MATRIX_IQ_MODEL). llvmpipe is listed so the test finds a device on a GPU-less host.
  if [ -x davros ] && [ -n "$LVP" ]; then
    IQ=${MATRIX_IQ_MODEL:-$MX_MODELS/smol17-iq2_xs.gguf}; QKN=$MX_MODELS/Qwen3-0.6B-Q8_0.gguf
    GE=("VK_DRIVER_FILES=${VK_DRIVER_FILES:+$VK_DRIVER_FILES:}$LVP")
    [ -f $IQ ] && GE+=("DAVROS_GPU_SPLIT_IQ_MODEL=$IQ")
    [ -f $QKN ] && GE+=("DAVROS_GPU_SPLIT_QKNORM_MODEL=$QKN")
    run e2e_gpu_split env "${GE[@]}" timeout 1800 bash tests/e2e_gpu_split.sh $PWD/models/smollm2.gguf
    # Row 1-130 on llvmpipe as a two-part pipeline (10 GPU layers: with SmolLM2-135M both parts'
    # tables are read; the whole model on llvmpipe takes the same stage_tables() path and 225 s).
    if [ -f tests/e2e_long_context.sh ]; then
      run "e2e_long_context (llvmpipe pipeline)" env "${GE[@]}" E2E_DEVICE=vulkan timeout 1800 \
          bash tests/e2e_long_context.sh $PWD/models/smollm2-q8_0.gguf --gpu-layers 10 --placement layers
    else
      echo "  e2e_long_context (llvmpipe pipeline): skipped (no tests/e2e_long_context.sh: before row 1-130)"
    fi
  else
    echo "  e2e_gpu_split: skipped (no VULKAN=1 build or no llvmpipe ICD)"
  fi
  make clean >/dev/null 2>&1
  make release CC=gcc -j$J >/dev/null 2>&1
else
  echo "  VULKAN=1 build: skipped (no ${GLSLC:-glslc} or ${VK_HEADERS:-/usr}/include/vulkan/vulkan.h)"
fi
# The simulation build links a different object set (DST_OBJS): run it too.
# Each compiler in turn (it ran with the loop's last one only before 2026-12-05), and its own
# compiler warnings counted: libxtc's C11 headers warned there until 4-31 (ec8dd155).
if grep -q "^check-dst:" Makefile; then
  for dcc in ${MATRIX_CCS:-gcc clang}; do
    dcxx=$([ $dcc = clang ] && echo clang++ || echo g++)
    make check-dst CC=$dcc CXX=$dcxx DST_SEEDS=${DST_SEEDS:-50} > /tmp/matrix-dst-$$.log 2>&1
    r=$(grep -E "seeds passed|FAIL|Error" /tmp/matrix-dst-$$.log | tail -1)
    dw=$(grep -cE '^[^ :]+:[0-9]+:[0-9]+: warning:' /tmp/matrix-dst-$$.log)
    [ -n "$r" ] || r="FAIL: no result line (crashed or timed out)"
    case $r in
      *"seeds passed"*) ;;
      *) cp /tmp/matrix-dst-$$.log "$(mxlog "check-dst $dcc")"; r="$r (log $(mxlog "check-dst $dcc"))";;
    esac
    echo "  check-dst $dcc: $r; $dw COMPILER warnings"
  done
  rm -f /tmp/matrix-dst-$$.log
fi
# check-eval (ROADMAP 1.8): the two SmolLM2 fixtures against llama.cpp's vectors; it needs the
# release binary, which check-dst's variant switch removes, so it builds it again first. Exit 2
# means no fixture's model was found (every one skipped).
if [ -f tests/check_eval.sh ]; then
  make release CC=gcc -j$J >/dev/null 2>&1
  run check-eval timeout 1800 bash tests/check_eval.sh tests/eval/smollm2-135m-instruct-q8_0.json tests/eval/smollm2-1.7b-instruct-q8_0.json
fi
# Llama-3.2-1B's check-eval fixture (row 1-08, master 95bd9b79)
# (the generic attention path and a chat template that writes the day) and the day's e2e, where
# MATRIX_MODELS has the model. Hashes the one directory only.
L=$MX_MODELS/Llama-3.2-1B-Instruct-Q8_0.gguf
if [ -f tests/e2e_eval_now.sh ] && [ -f $L ]; then
  run "check-eval llama-3.2-1b" env EVAL_MODELS_DIRS=$MX_MODELS timeout 1800 bash tests/check_eval.sh tests/eval/llama-3.2-1b-instruct-q8_0.json
  run e2e_eval_now timeout 900 bash tests/e2e_eval_now.sh $L
fi
# What stayed in the log directory is what failed; an empty one goes.
kept=$(find "$MX_LOGS" -type f | wc -l)
rmdir "$MX_LOGS/server" "$MX_LOGS" 2> /dev/null
echo "matrix: $kept log(s) kept in $MX_LOGS"
if [ "$kept" -gt 0 ]; then find "$MX_LOGS" -type f -printf '  kept: %P\n' | sort; fi
