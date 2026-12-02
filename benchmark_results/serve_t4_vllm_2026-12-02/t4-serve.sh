#!/bin/bash
# t4-serve.sh <rounds> (T4, from ~/w/wt/w8-cu8): 5-30, davros-cuda (this tree, Q8_0 GGUF) against
# vLLM 0.34.0 (vllm/vllm-openai:latest, fp16 on Turing, from the BF16 checkpoint), SmolLM2-1.7B,
# tools/bench_serve.py c1/4/16, 512 in / 128 out, 32 requests per level, 16 slots of 2048, the
# order alternated per round, a fresh seed per round. Output ~/w/serve/t4/<who>-r<round>/.
set -u
R=${1:?rounds}; OUT=~/w/serve/t4; mkdir -p "$OUT"
cd ~/w/wt/w8-cu8 || exit 1
uptime; nvidia-smi --query-gpu=name,driver_version,clocks.max.sm --format=csv,noheader
for r in $(seq 1 "$R"); do
  case $(( r % 2 )) in 1) who="davros vllm";; *) who="vllm davros";; esac
  for w in $who; do
    if [ "$w" = vllm ]; then srv=(--server vllm:vllm/vllm-openai:latest); else srv=(--server davros-cuda:./davros); fi
    o=$OUT/$w-r$r
    timeout 2700 ~/w/venv/bin/python tools/bench_serve.py --vllm ~/w/vllm --model ~/w/models/smollm2-1.7b-q8_0.gguf \
      --hf-model ~/w/hf/SmolLM2-1.7B-Instruct "${srv[@]}" --gpu --threads 4 --parallel 16 --ctx 2048 \
      --concurrency 1,4,16 --requests 32 --input-len 512 --output-len 128 --rounds 1 --seed $((r * 101)) \
      --out "$o" > "$o.txt" 2>&1 || echo "FAILED $w r$r: $(tail -2 "$o.txt")"
    grep -E '^\| (davros|vllm)' "$o/summary.md" 2>/dev/null | sed "s/^/$w r$r /"
  done
done
uptime
echo SERVE-DONE
