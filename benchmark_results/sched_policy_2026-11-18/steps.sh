#!/bin/bash
# steps.sh: libxtc loop steps (tasks_run over every loop, /debug/loops) per output token of a
# GPU c16 run (SmolLM2-1.7B Q8_0 on the RTX, 32 requests, 128 in / 64 out), to turn a per-step
# cost into a per-token one. Output: $R/steps.txt.
set -u
R=${R:-/scratch/davros/x22-batch/res}
P=18977
taskset -c 0-11 timeout 300 "$R/on/davros" --model models/smollm2-1.7b-q8_0.gguf --server --port $P \
    --threads 4 --parallel 16 --ctx-size 2048 --device vulkan:1 --debug-endpoints --web-ui off \
    --no-update-check > "$R/steps-server.log" 2>&1 &
srv=$!
for _ in $(seq 300); do curl -sf http://127.0.0.1:$P/health > /dev/null && break; sleep 0.2; done
runs() { curl -s http://127.0.0.1:$P/debug/loops | python3 -c \
    'import json,sys; print(sum(l["tasks_run"] for l in json.load(sys.stdin)["loops"]))'; }
a=$(runs)
taskset -c 12-19 python3 /scratch/davros/load2.py $P 16 32 64 100 > "$R/steps-load.txt"
b=$(runs)
kill $srv; wait $srv 2> /dev/null
tok=$(sed 's/.*out_tok=\([0-9]*\).*/\1/' "$R/steps-load.txt")
echo "tasks_run $a -> $b: $((b - a)) steps, $tok output tokens, $(((b - a) / tok)) steps per token" \
    | tee "$R/steps.txt"
cat "$R/steps-load.txt"
