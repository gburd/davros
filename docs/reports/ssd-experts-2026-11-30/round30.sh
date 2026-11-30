#!/bin/bash
# round30.sh <out> <round>: one round of Qwen3-30B-A3B Q4_K_M measurements on floki
# (run it under benchlock). Each capped run starts with the model out of the page cache.
#
# The cache sweep: --expert-cache-mb C, with the run's cgroup capped at C + 3 GiB (RSS
# plus the page cache it charges; the rest of the model, KV and scratch take about
# 1.5 GiB). The mapped davros and llama.cpp runs get the same cap, so each column
# compares the engines with the same memory. Every line records the 1-minute load at
# its start.
# Not -e: a run the cgroup kills (llama.cpp repacking past the cap) must not end the round.
set -uo pipefail
OUT=$1 R=$2
D=/scratch/davros/w7-ssd
M=/scratch/davros/models/Qwen3-30B-A3B-Q4_K_M.gguf
B=$D/ssdbench.sh
LB=/scratch/davros/refs/llama.cpp/build-cpu/bin/llama-bench
export NTOK=${NTOK:-32}
llama() {   # llama <label> <load-mode> [cap]
    local label=$1 lm=$2 cap=${3:-} log=$D/runs/r$R-$1.llama.log scope=()
    [ -n "$cap" ] && scope=(systemd-run --user --scope -q -p "MemoryMax=$cap" -p MemorySwapMax=0)
    python3 $D/dropcache.py $M
    local l
    l=$(cut -d' ' -f1 /proc/loadavg)
    # shellcheck disable=SC2086  # LLAMA_EXTRA is a list of flags
    timeout 600 "${scope[@]}" taskset -c 0-11 $LB -m $M -t 12 -p 0 -n "$NTOK" -r 1 -lm "$lm" \
        ${LLAMA_EXTRA:-} -o csv > "$log" 2>&1 < /dev/null
    local rc=$?
    local t
    t=$(grep '^"' "$log" | tail -1 | python3 -c \
        'import csv,sys; r=list(csv.reader(sys.stdin)); print(r[-1][-2] if r else "NA")')
    [ "$rc" = 137 ] && t="killed(rc137)"
    printf 'r%s-%s\tload=%s\trc=%s\ttok/s=%s\n' "$R" "$label" "$l" "$rc" "$t" | tee -a "$OUT"
}
# Warm reference, no cap, the model cached: the base binary and this branch without
# --expert-stream (the A/B of the default path), then llama.cpp.
python3 -c 'import sys; f=open(sys.argv[1],"rb"); [0 for _ in iter(lambda: f.read(64<<20), b"")]' $M
BIN=/scratch/davros/wt/w7-ssd-base/davros NODROP=1 bash $B $M "$OUT" "r$R-warm-base"
BIN=/scratch/davros/wt/w7-ssd/davros NODROP=1 bash $B $M "$OUT" "r$R-warm-ssd"
llama warm-llama-mmap mmap
for c in 2048 4096 8192 12288; do
    cap=$(( c / 1024 + 3 ))G
    MEMMAX=$cap bash $B $M "$OUT" "r$R-mmap-cap$cap"
    MEMMAX=$cap bash $B $M "$OUT" "r$R-stream-c$c" --expert-stream --expert-cache-mb $c
    llama "llama-mmap-cap$cap" mmap "$cap"
    # llama.cpp's CPU repack copies the weights into anonymous memory: with a cap below
    # the model it is OOM-killed, so it also runs with --repack 0.
    LLAMA_EXTRA="--repack 0" llama "llama-mmap-norepack-cap$cap" mmap "$cap"
done
# Read-ahead and llama.cpp --no-mmap (which needs the whole model in RAM) at one point.
MEMMAX=7G bash $B $M "$OUT" "r$R-ahead-c4096" --expert-stream --expert-cache-mb 4096 \
    --expert-prefetch on
llama llama-nommap none
