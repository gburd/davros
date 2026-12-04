#!/usr/bin/env bash
# ttft557.sh: on floki under benchlock (5-57, part 2). The first request after a server start,
# cold (no hotlist) against warm (--expert-hotlist from ab557's recording on another prompt),
# Qwen3-30B-A3B Q4_K_M, --expert-stream, caches 2/4/8 GiB in cgroups of cache + 3 GiB, model
# file dropped from the page cache first, 12 threads on CPUs 0-11, 3 rounds alternating.
# Records the start time (exec to /health), the first request's prompt_ms and decode tok/s.
set -u
W=/scratch/davros/w8-xtc8d-floki
OUT=$W/ttft557.tsv
M=/scratch/davros/models/Qwen3-30B-A3B-Q4_K_M.gguf
PORT=8803
BODY='{"messages":[{"role":"user","content":"Write a short story about a lighthouse keeper who finds a message in a bottle."}],"max_tokens":64,"temperature":0}'
: > $OUT
one() {   # one <label> <cache MiB> [args]
  local l=$1 c=$2; shift 2
  python3 /scratch/davros/w7-ssd/dropcache.py $M
  sleep 15
  local t0; t0=$(date +%s.%N)
  HOME=$W/home systemd-run --user --scope -q -p MemoryMax=$(( c / 1024 + 3 ))G -p MemorySwapMax=0 \
    taskset -c 0-11 $W/hl/davros --model $M --server --port $PORT --threads 12 --no-update-check \
    --web-ui off --expert-stream --expert-cache-mb $c "$@" > $W/runs/ttft-$l-c$c.log 2>&1 < /dev/null &
  local p=$!
  for _ in $(seq 1 600); do curl -sf --max-time 2 http://127.0.0.1:$PORT/health > /dev/null && break; sleep 0.1; done
  local t1; t1=$(date +%s.%N)
  local r; r=$(curl -s --max-time 300 http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' -d "$BODY" | grep -o '"timings":{[^}]*}')
  kill -TERM $p; wait $p
  printf '%s-c%s\tstart_s=%.1f\t%s\n' "$l" "$c" "$(echo "$t0 $t1" | awk '{print $2-$1}')" "$r" | tee -a $OUT
}
for r in 1 2 3; do
  for c in 2048 4096 8192; do
    if [ $((r % 2)) = 1 ]; then one r$r-cold $c; one r$r-hot $c --expert-hotlist $W/hl-$c.hotlist
    else one r$r-hot $c --expert-hotlist $W/hl-$c.hotlist; one r$r-cold $c; fi
  done
done
echo TTFT557-DONE
