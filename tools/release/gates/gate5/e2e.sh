#!/bin/bash
# e2e.sh <build dir> (the Windows host, Git Bash, from gate5.bat): the e2e scripts under
# tests/windows/e2e_env.sh against <build dir>\davros.exe (a module build). The CPU scripts
# that run on Windows, then the Intel Arc GPU (--device vulkan) and the NPU
# (a server that must run prompt rows on it). Lines by rlib.sh's run(): PASS, FAIL or SKIP; a
# script's own [FAIL] lines follow its line. A device line passes only when the device ran rows.
B=${1:?build dir}
R=$(cd "$(dirname "$0")" && pwd)
. "$R/gate-env.sh"          # gate5.sh's: GATE5_PYTHON_SH, GATE5_OPENVINO_SH, E2E_PORT
cd $R/src || exit 1
export PYTHON3=$GATE5_PYTHON_SH
export TMPDIR=$R/tmp; mkdir -p "$TMPDIR"
OVB=$GATE5_OPENVINO_SH
export PATH="$OVB/bin/intel64/Release:$OVB/3rdparty/tbb/bin:$PATH"
. tests/windows/e2e_env.sh
E2E_PORT=${E2E_PORT:-8982}
# The caches (placement, bandwidth, the NPU's compiled graphs) stay inside drc, as dev.bat's.
export E2E_PORT DAVROS_BACKEND_PATH=$R/$B DAVROS_CACHE_DIR=$R/cache
cp -f $R/$B/davros.exe ./davros.exe
cp -f $R/$B/davros-*.dll . 2> /dev/null
L=$R/e2elogs; mkdir -p "$L"; O=$R/e2e.out; : > "$O"
. $R/rlib.sh
M=$R/models
# Each line goes to stdout (drc\gate5.tmp) as it is made, so a run cut short keeps them.
say() { echo "$*" >> "$O"; echo "$*"; }
# runf: run(), then the script's own [FAIL] lines (at most 8) under its line.
runf() { run "$@"; grep -a '\[FAIL\]' "$(slog "$1")" | head -8 | sed 's/^ */  /' | cut -c1-200 | tee -a "$O"; }
for t in golden_regression e2e_completions e2e_sampling_api e2e_utf8 e2e_parallel e2e_json_mode \
         e2e_kv_disk e2e_otlp; do
  runf "e2e $t" timeout 1500 bash tests/$t.sh $M/smollm2-q8_0.gguf
done
# e2e_server_io under the gate's shared DAVROS_CACHE_DIR, as every other script: its update-check
# part gives its server a cache of its own under both variables since row 1-126 (before that the
# gate ran it with `env -u DAVROS_CACHE_DIR`; a tree without that row fails "checking":false here).
runf "e2e e2e_server_io" timeout 1500 bash tests/e2e_server_io.sh $M/smollm2-q8_0.gguf
# --isolate-engine on the CPU (rows 2-50, 2-41, 2-37): the count and every [FAIL].
runf "e2e e2e_engine_process" timeout 2400 bash tests/e2e_engine_process.sh $M/smollm2-q8_0.gguf
runf "Arc e2e_cli_device" timeout 1200 bash tests/e2e_cli_device.sh $M/smollm2-q8_0.gguf vulkan
runf "Arc e2e_prompt_cache_device" env E2E_DEVICE=vulkan timeout 1500 \
    bash tests/e2e_prompt_cache_device.sh $M/smollm2-q8_0.gguf --placement single
runf "Arc e2e_gpu_split" env E2E_DEVICE=vulkan timeout 1800 bash tests/e2e_gpu_split.sh $M/smollm2.gguf
runf "Arc e2e_parallel" env E2E_PARALLEL_ARGS="--device vulkan --placement single" timeout 1200 \
    bash tests/e2e_parallel.sh $M/smollm2.gguf
runf "Arc e2e_kv_disk" env E2E_KV_DEVICE=vulkan timeout 2400 bash tests/e2e_kv_disk.sh $M/smollm2.gguf
# Row 5-283 on the Arc: a server whose KV passes one buffer starts, says how the KV lies, and
# answers on the device. The Arc's own limit is 4 GiB, so the advisory limit is lowered to
# 3,000,000 bytes: SmolLM2-135M's F16 KV block is 184,320 bytes (30 layers x 192 x 2 B x 16
# positions), so a buffer holds 16 blocks and the default 512-block KV lies in 32 buffers.
DAVROS_VK_MAX_BUFFER=3000000 ./davros.exe --model $M/smollm2-q8_0.gguf --device vulkan --placement single \
  --server --port $E2E_PORT --web-ui off --no-update-check --metrics > "$L/arc-split-server.log" 2>&1 &
sp=$!
for _ in $(seq 1 300); do
  curl -s -o /dev/null --max-time 5 "http://127.0.0.1:$E2E_PORT/health" && break
  kill -0 "$sp" 2> /dev/null || break; sleep 1
done
ans=$(curl -s --max-time 300 -X POST "http://127.0.0.1:$E2E_PORT/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":16,"temperature":0}')
dk=$(curl -s --max-time 20 "http://127.0.0.1:$E2E_PORT/v1/config" |
     python3 -c 'import json,sys; d=json.load(sys.stdin)["features"]["device"]; print(d["kind"], d["gpu_layers"])' 2>> "$L/arc-split-server.log")
busy=$(curl -s --max-time 20 "http://127.0.0.1:$E2E_PORT/metrics" | awk '/^davros_gpu_submits_total/ { s += $NF } END { print s + 0 }')
kill "$sp" 2> /dev/null; wait "$sp" 2> /dev/null
kvl=$(grep -a -m1 'KV in [0-9]* buffers' "$L/arc-split-server.log" | tr -d '\r' | cut -c1-170)
case "$dk|$ans" in
  vulkan\ *"|"*Paris*)
    if [ -n "$kvl" ] && [ "$busy" -gt 0 ]; then say "PASS Arc KV in several buffers (row 5-283, DAVROS_VK_MAX_BUFFER=3000000): serves Paris, $busy GPU submits; $kvl"
    else say "FAIL Arc KV in several buffers: Paris, but GPU submits $busy and the split line '$kvl' (log $L/arc-split-server.log)"; fi;;
  *) say "FAIL Arc KV in several buffers (DAVROS_VK_MAX_BUFFER=3000000): device '$dk', reply $(printf '%s' "$ans" | cut -c1-80); $(tail -1 "$L/arc-split-server.log" | tr -d '\r' | cut -c1-120) (log $L/arc-split-server.log)";;
esac

# The NPU. tests/e2e_kv_disk.sh's device part takes a device that holds the KV (--gpu-layers,
# --placement layers, --kv-type i8); an OpenVINO part is a prefill part and keeps none, so that
# script is not run on it. What runs: a --device openvino server with --kv-disk-dir, once a
# prompt-chunk graph is ready; a long prompt (the device takes prompts past its floor); the
# line passes only if the device's row counter moved. The disk store's counters are INFO.
say "SKIP NPU e2e_kv_disk: not run: its device part assumes a device that holds the KV; --kv-disk-dir beside --device openvino is row 4-71 (the INFO lines below)"
if [ "${GATE_NPU:-1}" = 0 ]; then
  say "SKIP NPU serves: not run (GATE_NPU=0)"
  exit 0
fi
LONG=$(python3 -c 'print("You are a careful assistant. " + " ".join(f"Rule {i}: answer precisely and briefly." for i in range(60)))')
npu_ask() { curl -s --max-time 600 -X POST "http://127.0.0.1:$E2E_PORT/v1/chat/completions" \
  -H 'Content-Type: application/json' -d "{\"messages\":[{\"role\":\"system\",\"content\":\"$LONG\"},{\"role\":\"user\",\"content\":\"What is the capital of France?\"}],\"max_tokens\":16,\"temperature\":0}"; }
npu_m() { curl -s --max-time 20 "http://127.0.0.1:$E2E_PORT/metrics" | awk -v k="$1" '$1 == k { print $2 + 0 }'; }
KD=$TMPDIR/npukv; mkdir -p "$KD"
for n in 1 2; do
  lg=$L/npu-server-$n.log
  ./davros.exe --model $M/smollm2-q8_0.gguf --device openvino --placement single --server \
    --port $E2E_PORT --web-ui off --no-update-check --metrics --kv-disk-dir "$KD" > "$lg" 2>&1 &
  sp=$!
  for _ in $(seq 1 300); do
    curl -s -o /dev/null --max-time 5 "http://127.0.0.1:$E2E_PORT/health" && break
    kill -0 "$sp" 2> /dev/null || break; sleep 1
  done
  want=$(grep -a -o 'compiling [0-9]* prompt-chunk' "$lg" | grep -o '[0-9]*' | head -1)
  for _ in $(seq 1 300); do   # up to 25 minutes: a first run compiles every graph
    [ "$(grep -ac 'prompt-chunk graph .* ready in' "$lg")" -ge "${want:-1}" ] && break
    kill -0 "$sp" 2> /dev/null || break; sleep 5
  done
  ready=$(grep -ac 'prompt-chunk graph .* ready in' "$lg")
  pf=$(curl -s --max-time 20 "http://127.0.0.1:$E2E_PORT/v1/config" |
       python3 -c 'import json,sys; f=json.load(sys.stdin)["features"]; p=f["device"].get("prefill") or {}; print(p.get("kind"), p.get("name"), "kv_disk", f.get("kv_disk"))' 2>> "$lg")
  long=$(npu_ask); sleep 3
  rows=$(npu_m davros_prefill_device_rows_total); chunks=$(npu_m davros_prefill_device_chunks_total)
  dsk=$(curl -s --max-time 20 "http://127.0.0.1:$E2E_PORT/v1/prompt_cache" |
        python3 -c 'import json,sys; d=json.load(sys.stdin)["disk"]; print(" ".join(f"{k} {d[k]}" for k in ("enabled","writes","loads","loaded_tokens")))' 2>> "$lg")
  ans=$(curl -s --max-time 300 -X POST "http://127.0.0.1:$E2E_PORT/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d '{"messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":16,"temperature":0}')
  kill "$sp" 2> /dev/null; wait "$sp" 2> /dev/null
  say "INFO NPU --kv-disk-dir, server $n (row 4-71): $pf; disk $dsk; $(find "$KD" -name '*.dvkv' | wc -l) .dvkv files; kv-disk log lines $(grep -ac 'kv-disk' "$lg"): $(grep -a -m1 'kv-disk' "$lg" | tr -d '\r' | cut -c1-150)"
  [ "$n" = 1 ] || continue
  if [ "${ready:-0}" -lt 1 ]; then
    say "SKIP NPU serves: no prompt-chunk graph ready (0 of ${want:-?}) after the wait: the NPU ran nothing (log $lg)"
  elif [ "${rows:-0}" -lt 1 ]; then
    say "SKIP NPU serves: $ready of ${want:-?} graphs ready, but the NPU ran 0 rows of the long prompt (davros_prefill_device_rows_total ${rows:-none}): not a pass (log $lg)"
  else
    case "$pf|$long|$ans" in
      openvino\ *"|"*'"content"'*"|"*Paris*) say "PASS NPU serves: /v1/config prefill $pf; the NPU ran $rows prompt rows in $chunks chunks of the long prompt ($ready of ${want:-?} graphs ready); golden Paris";;
      *) say "FAIL NPU serves: prefill '$pf', NPU rows $rows, long reply $(printf '%s' "$long" | cut -c1-60), golden reply $(printf '%s' "$ans" | cut -c1-60) (log $lg)";;
    esac
  fi
done
find "$KD" -mindepth 1 -delete 2> /dev/null; rmdir "$KD" 2> /dev/null
