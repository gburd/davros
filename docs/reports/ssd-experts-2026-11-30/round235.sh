#!/bin/bash
# round235.sh <out> <round>: Qwen3-235B-A22B Q2_K (85.7 GB, larger than floki's 62 GB)
# on floki, under benchlock. Decode tokens after a short prompt; each run starts with
# the model out of the page cache. No cgroup cap: the model does not fit either way.
set -uo pipefail
OUT=$1 R=$2
D=/scratch/davros/w7-ssd
M=/scratch/davros/models/Qwen3-235B-A22B-Q2_K.gguf
B=$D/ssdbench.sh
LB=/scratch/davros/refs/llama.cpp/build-cpu/bin/llama-bench
export NTOK=${NTOK:-16} RUN_TIMEOUT=${RUN_TIMEOUT:-1200}
for c in 8192 16384 24576; do
    bash $B $M "$OUT" "r$R-235-stream-c$c" --expert-stream --expert-cache-mb $c
done
# The uring build is measured on the 30B only (abio.sh).
bash $B $M "$OUT" "r$R-235-ahead-c16384" --expert-stream --expert-cache-mb 16384 \
    --expert-prefetch on
# davros from the mapping, then llama.cpp (default mmap, and --repack 0 which keeps the
# weights in the mapping), both bounded by RUN_TIMEOUT.
bash $B $M "$OUT" "r$R-235-mmap"
for extra in "" "--repack 0"; do
    python3 $D/dropcache.py $M
    sleep 20
    log=$D/runs/r$R-235-llama${extra// /}.log
    # shellcheck disable=SC2086  # extra is a list of flags
    timeout "$RUN_TIMEOUT" taskset -c 0-11 $LB -m $M -t 12 -p 0 -n "$NTOK" -r 1 $extra -o csv \
        > "$log" 2>&1 < /dev/null
    rc=$?
    t=$(grep '^"' "$log" | tail -1 | python3 -c \
        'import csv,sys; r=list(csv.reader(sys.stdin)); print(r[-1][-2] if r else "NA")')
    printf 'r%s-235-llama%s\trc=%s\ttok/s=%s\n' "$R" "${extra// /}" "$rc" "$t" | tee -a "$OUT"
done
