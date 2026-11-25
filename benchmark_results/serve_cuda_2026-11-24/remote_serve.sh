#!/bin/bash
# remote_serve.sh <rounds> <models...>: (on the L4) bench_serve c1/4/16/32, 512 in / 128 out, 32 requests,
# 16 slots of 2048. Per round and model: davros-cuda at base, davros-cuda at the branch, vLLM (BF16),
# order rotated per round. Output in ~/w/serve/<date>/<model>-<who>-r<round>/.
R=$1; shift
OUT=~/w/serve/$(date -u +%Y%m%d); mkdir -p "$OUT"
declare -A HF=([smollm2-1.7b-q8_0]=SmolLM2-1.7B-Instruct [llama-3.2-1b-q8_0]=Llama-3.2-1B-Instruct [qwen2.5-7b-q8_0]=Qwen2.5-7B-Instruct)
uptime; nvidia-smi --query-gpu=name,driver_version,clocks.max.sm --format=csv,noheader
for r in $(seq 1 "$R"); do
  for m in "$@"; do
    case $(( r % 3 )) in 1) who="base branch vllm";; 2) who="branch vllm base";; *) who="vllm base branch";; esac
    for w in $who; do
      if [ "$w" = vllm ]; then dir=~/w/wt/w4-cuda; srv=(--server vllm:vllm/vllm-openai:latest); else
        dir=~/w/wt/$([ "$w" = base ] && echo base || echo w4-cuda); srv=(--server davros-cuda:./davros); fi
      par=16; [ "$m" = qwen2.5-7b-q8_0 ] && par=8
      o=$OUT/$m-$w-r$r
      (cd "$dir" && timeout 2700 ~/w/venv/bin/python tools/bench_serve.py --vllm ~/w/vllm --model ~/w/models/$m.gguf \
        --hf-model ~/w/hf/${HF[$m]} "${srv[@]}" --gpu --threads 4 --parallel $par --ctx 2048 \
        --concurrency 1,4,16,32 --requests 32 --input-len 512 --output-len 128 --rounds 1 --seed $((r * 101)) \
        --out "$o" > "$o.txt" 2>&1) || echo "FAILED $m $w r$r: $(tail -2 "$o.txt")"
      grep -E '^\| (davros|vllm)' "$o/summary.md" 2>/dev/null | sed "s/^/$m $w r$r /"
    done
  done
done
uptime
