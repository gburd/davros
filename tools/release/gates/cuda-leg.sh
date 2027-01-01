#!/bin/bash
# cuda-leg.sh: the CUDA=1 leg of the definition-of-done matrix, in the current worktree on an
# NVIDIA host. Prints one line per step.
# Needs the CUDA toolkit (nvcc; CUDA_HOME, default /usr/local/cuda) and in models/: smollm2.gguf
# (F16), smollm2-q8_0.gguf, smollm2-1.7b-q8_0.gguf, smollm2-1.7b-q4_k_m.gguf; encoder files in
# $ENC (default models/encoders), skipped when absent. The test binaries are built with the release flags (CFLAGS_DEBUG overridden): a
# plain `make build/tests/test_cu_ops` after `make release` links an -O0 ASan driver to the
# release library objects, and a sanitized CUDA run takes several times longer (the tests set
# protect_shadow_gap=0 themselves, so ASan does run). --device runs with --server only, so
# golden Paris asks a --device cuda server.
set -u
export E2E_PORT=${E2E_PORT:-8890}
J=${J:-$(nproc)}
ARCH=${CUDA_ARCH_FLAGS:--gencode arch=compute_75,code=sm_75 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89}
CH=${CUDA_HOME:-/usr/local/cuda}
B=(CC="${CC:-gcc}" CXX="${CXX:-g++}" CUDA=1 CUDA_HOME="$CH" CUDA_ARCH_FLAGS="$ARCH")
[ -n "${NVCC:-}" ] && B+=(NVCC="$NVCC")
ENC=${ENC:-$PWD/models/encoders}
LOG=/tmp/cuda-leg-$$.log
step() { local n=$1; shift; if "$@" > "$LOG" 2>&1; then echo "PASS $n"; else echo "FAIL $n"; tail -12 "$LOG"; fi; }
make clean >/dev/null 2>&1
step "release CUDA=1" make release "${B[@]}" -j"$J"
echo "  compiler warnings: $(grep -cE ' warning:' "$LOG")"
REL=$(make -s -p CUDA=1 2>/dev/null | sed -n 's/^CFLAGS_RELEASE *= *//p' | head -1)
step "test binaries (release flags)" make "${B[@]}" CFLAGS_DEBUG="$REL" build/tests/test_cu_ops \
    build/tests/test_cu_model build/tests/test_enc_device -j"$J"
echo "  compiler warnings: $(grep -cE ' warning:' "$LOG")"
export DAVROS_BACKEND_PATH=$PWD/build
echo "  test_cu_ops: $(timeout 600 ./build/tests/test_cu_ops 2>&1 | grep -E 'tests passed|FAIL' | tail -1)"
# The MLA tiny (tools/mktiny_mla.py, needs numpy + llama.cpp's gguf-py at $GGUF_PY): made when
# missing; test_cu_model's MLA parts read it from DAVROS_TEST_MLA_MODEL and skip without it.
T=$PWD/models/mla-tiny.gguf
if [ ! -f "$T" ] && [ -f tools/mktiny_mla.py ] && [ -n "${GGUF_PY:-}" ]; then
  python3 tools/mktiny_mla.py "$T" > /dev/null 2>&1 || echo "  mktiny_mla.py failed: MLA parts skip"
fi
[ -f "$T" ] && export DAVROS_TEST_MLA_MODEL=$T
# The Qwen4 tiny (tools/mktiny_qwen4.py, the same needs): its indexer keeps 32 positions, so
# test_cu_model's part 22 runs the sparse attention (it skips on every other model here).
T4=$PWD/models/qwen4-tiny.gguf
if [ ! -f "$T4" ] && [ -f tools/mktiny_qwen4.py ] && [ -n "${GGUF_PY:-}" ]; then
  python3 tools/mktiny_qwen4.py "$T4" > /dev/null 2>&1 || echo "  mktiny_qwen4.py failed: Qwen4 parts skip"
fi
[ -f "$T4" ] && export DAVROS_TEST_QWEN4_MODEL=$T4
# The last is a MoE file: test_cu_model reaches its MoE parts (the split, the GPU's expert cache)
# only with one. On a dense model it names them in one line, printed here without the indent of a
# result: rlib.sh's mx_class() reads an indented line with neither a count nor a skip as a failure.
for m in models/smollm2-q8_0.gguf models/smollm2.gguf models/smollm2-1.7b-q4_k_m.gguf \
    models/Qwen3-0.9B-A0.6B.Q4_K_M.gguf; do
  [ -f "$m" ] || { echo "  test_cu_model $m: (no model) skipped"; continue; }
  DAVROS_TEST_MODEL=$m timeout 1500 ./build/tests/test_cu_model > "$LOG" 2>&1
  echo "  test_cu_model $m: $(grep -E 'tests passed|FAIL' "$LOG" | tail -1)"
  grep -F '(not a MoE model)' "$LOG" | sed "s|^ *|test_cu_model $m: |"
done
# The device DFlash draft (row 3-134, test_cu_model part 24) needs a target and its draft; it
# skips without DAVROS_TEST_DFLASH, which hid a paged-KV bug in the draft's context rows
# (2026-12-23). DFLASH_MODEL and DFLASH_DRAFT name them (default: Qwen3-4B Q8_0 and its draft in models/).
DFM=${DFLASH_MODEL:-$PWD/models/Qwen3-4B-Q8_0.gguf}
DFD=${DFLASH_DRAFT:-$PWD/models/Qwen3-4B-DFlash-bf16.gguf}
if [ -f "$DFM" ] && [ -f "$DFD" ]; then
  echo "  test_cu_model part 24 (device DFlash draft): $(DAVROS_TEST_MODEL=$DFM DAVROS_TEST_DFLASH=$DFD \
      DAVROS_CU_TEST_PART=dflash timeout 900 ./build/tests/test_cu_model 2>&1 | grep -E 'tests passed|FAIL' |
      tail -1)"
else
  echo "  test_cu_model part 24: NOT RUN (no $DFM / $DFD on this host)"
fi
# A prompt-cache hit keeps a cold reply's text on CUDA (row 5-290).
[ -f models/smollm2-q8_0.gguf ] && echo "  e2e_prompt_cache_device cuda: $(E2E_DEVICE=cuda \
    timeout 1200 bash tests/e2e_prompt_cache_device.sh models/smollm2-q8_0.gguf --placement single 2>&1 |
    grep -cE '\[PASS\]') pass, $(E2E_DEVICE=cuda timeout 1200 bash tests/e2e_prompt_cache_device.sh \
    models/smollm2-q8_0.gguf --placement single 2>&1 | grep -cE '\[FAIL\]') fail"
if [ -d "$ENC" ]; then
  L=$(find "$ENC" -maxdepth 1 -name '*.gguf' | sort | paste -sd: -)
  echo "  test_enc_device: $(DAVROS_TEST_ENC_DEVICE=cuda DAVROS_TEST_ENCODERS=$L timeout 1500 \
      ./build/tests/test_enc_device 2>&1 | grep -E 'tests passed|FAIL|skipped' | tail -1)"
else
  echo "  test_enc_device: (no $ENC) skipped"
fi
timeout 300 ./davros --model models/smollm2.gguf --device cuda --placement single --server --port "$E2E_PORT" \
  --web-ui off --no-update-check > "$LOG" 2>&1 < /dev/null & sp=$!
for _ in $(seq 1 240); do curl -s -o /dev/null "http://127.0.0.1:$E2E_PORT/health" && break; sleep 0.5; done
curl -s -m 60 -X POST "http://127.0.0.1:$E2E_PORT/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":16,"temperature":0}' |
  grep -q Paris && echo "PASS golden Paris cuda" || { echo "FAIL golden Paris cuda"; tail -5 "$LOG"; }
kill "$sp" 2>/dev/null; wait "$sp" 2>/dev/null
for t in e2e_gpu_split:smollm2.gguf e2e_gpu_spec:smollm2-1.7b-q8_0.gguf; do
  s=${t%%:*}; m=models/${t#*:}
  [ -f "tests/$s.sh" ] || { echo "  $s: (no tests/$s.sh) skipped"; continue; }
  [ -f "$m" ] || { echo "  $s: (no $m) skipped"; continue; }
  echo "  $s: $(E2E_DEVICE=cuda timeout 1800 bash "tests/$s.sh" "$PWD/$m" 2>&1 | tail -1)"
done
echo "  e2e_parallel cuda: $(E2E_PARALLEL_ARGS='--device cuda --placement single' timeout 900 \
    bash tests/e2e_parallel.sh "$PWD/models/smollm2.gguf" 2>&1 | tail -1)"
# Row 1-130: the long-context retrieval check on the GPU, whole and as a two-part pipeline; with two
# or more CUDA GPUs also under tensor parallel (a wrong table in rank 0 alone is not seen: row 1-135).
if [ -f tests/e2e_long_context.sh ] && [ -f models/smollm2-q8_0.gguf ]; then
  echo "  e2e_long_context cuda: $(E2E_DEVICE=cuda timeout 900 bash tests/e2e_long_context.sh \
      "$PWD/models/smollm2-q8_0.gguf" --placement single 2>&1 | tail -1)"
  echo "  e2e_long_context cuda pipeline: $(E2E_DEVICE=cuda timeout 900 bash tests/e2e_long_context.sh \
      "$PWD/models/smollm2-q8_0.gguf" --gpu-layers 10 --placement layers 2>&1 | tail -1)"
  if [ "$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | grep -c .)" -ge 2 ]; then
    echo "  e2e_long_context cuda tensor parallel 2: $(E2E_DEVICE=cuda:0,cuda:1 timeout 900 \
        bash tests/e2e_long_context.sh "$PWD/models/smollm2-q8_0.gguf" --tensor-parallel 2 2>&1 | tail -1)"
  fi
else
  echo "  e2e_long_context cuda: skipped (no tests/e2e_long_context.sh or no models/smollm2-q8_0.gguf)"
fi
# Row 1-135: a wrong block table in ONE tensor-parallel rank, at a long context (the e2e survives rank 0
# alone on a 3-KV-head model and either rank alone on a 2-KV-head one). Needs two CUDA GPUs. The line is
# as the worker ran it on 2 x T4 (101/101 on both models); the child-model variables are left set: the
# part is selected by DAVROS_CU_TEST_PART, as part 24's line above does.
if [ "$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | grep -c .)" -ge 2 ]; then
  for m in models/smollm2-q8_0.gguf models/qwen2.5-0.5b-instruct-q8_0.gguf; do
    [ -f "$m" ] || { echo "  test_cu_model tensor parallel at a long context $m: (no model) skipped"; continue; }
    echo "  test_cu_model tensor parallel at a long context $m: $(DAVROS_TEST_MODEL=$m DAVROS_CU_DEVICE2=1 \
        DAVROS_CU_TEST_PART=tplong timeout 600 ./build/tests/test_cu_model 2>&1 |
        grep -E 'tests passed|FAIL' | tail -1)"
  done
else
  echo "  test_cu_model tensor parallel at a long context: skipped (one GPU)"
fi
# Rows 3-164, 3-172: a follow-up turn, and a prompt that extends an earlier one, cached against cold:
# identical on CUDA.
if [ -f tests/e2e_two_turn_device.sh ] && [ -f models/smollm2-q8_0.gguf ]; then
  echo "  e2e_two_turn_device cuda: $(E2E_DEVICE=cuda timeout 900 bash tests/e2e_two_turn_device.sh \
      "$PWD/models/smollm2-q8_0.gguf" --placement single 2>&1 | tail -1)"
  echo "  e2e_two_turn_device cuda pipeline: $(E2E_DEVICE=cuda timeout 900 bash tests/e2e_two_turn_device.sh \
      "$PWD/models/smollm2-q8_0.gguf" --gpu-layers 10 --placement layers 2>&1 | tail -1)"
  # The cut of a disk checkpoint shows only with --kv-disk-dir, and the rule's exception for a MoE
  # split only with --cpu-moe (its cached pairs are expected failures, row 5-361).
  KD=$(mktemp -d)
  echo "  e2e_two_turn_device cuda disk: $(E2E_DEVICE=cuda timeout 900 bash tests/e2e_two_turn_device.sh \
      "$PWD/models/smollm2-q8_0.gguf" --placement single --kv-disk-dir "$KD" 2>&1 | tail -1)"
  find "$KD" -depth -delete
  if [ -f "$PWD/models/Qwen3-0.9B-A0.6B.Q4_K_M.gguf" ]; then
    echo "  e2e_two_turn_device cuda split: $(E2E_DEVICE=cuda timeout 900 bash tests/e2e_two_turn_device.sh \
        "$PWD/models/Qwen3-0.9B-A0.6B.Q4_K_M.gguf" --cpu-moe 2>&1 | tail -1)"
  else
    echo "  e2e_two_turn_device cuda split: skipped (no Qwen3-0.9B-A0.6B.Q4_K_M.gguf)"
  fi
else
  echo "  e2e_two_turn_device cuda: skipped (no tests/e2e_two_turn_device.sh or no models/smollm2-q8_0.gguf)"
fi
unlink "$LOG" 2>/dev/null
echo DONE
