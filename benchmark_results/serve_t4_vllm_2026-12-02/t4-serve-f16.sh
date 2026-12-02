#!/bin/bash
# t4-serve-f16.sh (T4, from ~/w/wt/w8-cu8): review F5's like-for-like row. davros CUDA on the F16
# and Q8_0 GGUFs of SmolLM2-1.7B, 5-30's workload (tools/bench_serve.py with vLLM's request
# functions at 16463f0, c1/4/16, 512 in / 128 out, 32 requests, 16 slots of 2048), 3 rounds, the
# order alternated. Output ~/w/serve/t4f16/<who>-r<round>/.
set -u
cd ~/w || exit 1
[ -d vllm ] || git clone -q --filter=blob:none https://github.com/vllm-project/vllm.git vllm
git -C vllm checkout -q 16463f0 && git -C vllm log -1 --format='vllm %h %cd'
~/w/venv/bin/pip -q install regex tqdm aiohttp > /dev/null 2>&1
OUT=~/w/serve/t4f16; mkdir -p "$OUT"
cd ~/w/wt/w8-cu8 || exit 1
export DAVROS_BACKEND_PATH=$PWD/build
uptime; nvidia-smi --query-gpu=name,driver_version,clocks.max.sm --format=csv,noheader
for r in 1 2 3; do
  case $(( r % 2 )) in 1) who="f16 q8";; *) who="q8 f16";; esac
  for w in $who; do
    m=~/w/models/smollm2-1.7b-$([ $w = f16 ] && echo f16 || echo q8_0).gguf
    o=$OUT/$w-r$r
    timeout 2700 ~/w/venv/bin/python tools/bench_serve.py --vllm ~/w/vllm --model $m \
      --server davros-cuda:./davros --gpu --threads 4 --parallel 16 --ctx 2048 \
      --concurrency 1,4,16 --requests 32 --input-len 512 --output-len 128 --rounds 1 --seed $((r * 101)) \
      --out "$o" > "$o.txt" 2>&1 || echo "FAILED $w r$r: $(tail -2 "$o.txt")"
    grep -E '^\| davros' "$o/summary.md" 2>/dev/null | cut -d'|' -f2-8 | sed "s/^/$w r$r /"
  done
done
uptime
echo SERVE-DONE
