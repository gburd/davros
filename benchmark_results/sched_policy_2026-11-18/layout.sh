#!/bin/bash
# layout.sh ROUNDS: which part of --enable-sched-policy costs the micro cells. Three libxtc
# builds: off, on, and on with struct xtc_sched_state moved from the head of struct xtc_loop to
# its tail (onmoved: a copy of the vendored libxtc with that one edit in src/inc/loop_int.h).
# bench_micro pinned to CPU 2, the order rotated per round. Output: $R/layout-<v>-r<n>.csv.
set -u
R=${R:-/scratch/davros/x22-batch/res}
vs=(off on onmoved)
for n in $(seq 1 "${1:?rounds}"); do
    for k in 0 1 2; do
        v=${vs[$(((n + k) % 3))]}
        echo "layout r$n $v | load $(cut -d' ' -f1-3 /proc/loadavg)"
        taskset -c 2 "$R/xtc-$v/bench_micro" 1 > "$R/layout-$v-r$n.csv"
    done
done
