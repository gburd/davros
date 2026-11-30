#!/bin/bash
# abio.sh <out> <rounds>: --expert-stream with the epoll backend (xtc_aio on the
# blocking pool) against io_uring, Qwen3-30B-A3B Q4_K_M, caches of 2 and 8 GiB in a
# cgroup of cache + 3 GiB, interleaved, the model out of the page cache before each run.
set -uo pipefail
OUT=$1 N=$2
D=/scratch/davros/w7-ssd
M=/scratch/davros/models/Qwen3-30B-A3B-Q4_K_M.gguf
export NTOK=${NTOK:-32}
for r in $(seq 1 "$N"); do
    for c in 2048 8192; do
        cap=$(( c / 1024 + 3 ))G
        for be in epoll uring; do
            bin=/scratch/davros/wt/w7-ssd/davros
            [ $be = uring ] && bin=/scratch/davros/wt/wt-uring/davros
            BIN=$bin MEMMAX=$cap bash $D/ssdbench.sh $M "$OUT" "ab$r-$be-c$c" \
                --expert-stream --expert-cache-mb $c
        done
    done
done
