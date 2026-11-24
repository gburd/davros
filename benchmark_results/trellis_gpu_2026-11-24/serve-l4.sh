#!/bin/bash
# serve-l4.sh ROUNDS: bench_serve c1/c4/c16, 512-token prompts, 128 out, SmolLM2-1.7B
# TR3 (--calib) / TR4 / Q3_K_M / Q4_K_M, davros --device vulkan and --device cuda
# (servers interleaved inside a run), the four models interleaved inside each round.
R=${1:-2}
D=~/w/models
cd ~/w/wt/w3-trgpu
OUT=~/w/serve; mkdir -p $OUT
uptime
for r in $(seq 1 $R); do
  for M in smol17-tr3c smol17-tr4 smol17-q3km smol17-q4km; do
    timeout 2400 ~/w/venv/bin/python tools/bench_serve.py --vllm ~/w/vllm --model $D/$M.gguf \
      --server davros:./davros --server davros-cuda:./davros --gpu --threads 4 --parallel 16 --ctx 2048 \
      --concurrency 1,4,16 --requests 32 --input-len 512 --output-len 128 --rounds 1 --seed $((r * 101)) \
      --out $OUT/r$r-$M > $OUT/r$r-$M.txt 2>&1 || echo "FAILED r$r $M"
    grep -E '^\[' $OUT/r$r-$M.txt | sed "s/^/r$r $M /"
  done
done
uptime
