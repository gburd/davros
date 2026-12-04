#!/usr/bin/env bash
# ab555.sh: on floki under benchlock (5-55). Builds master 63aa365a (libxtc 2.6: --expert-stream
# reads direct) and its twin with MoeStreamOpts.direct = 0 (buffered; the only source change),
# then Qwen3-30B-A3B Q4_K_M --expert-stream at caches 2/4/8/12 GiB in cgroups of cache + 3 GiB,
# cold file, 64 tokens, 12 threads on CPUs 0-11, 3 rounds, arm order alternating per round.
set -u
W=/scratch/davros/w8-xtc8d-floki
OUT=$W/ab555.tsv
M=/scratch/davros/models/Qwen3-30B-A3B-Q4_K_M.gguf
for a in dio buf; do
  (cd $W/$a && make release CC=gcc -j16 > $W/build-$a.log 2>&1) || { echo "build $a failed"; tail -5 $W/build-$a.log; exit 1; }
  echo "build $a ok, warnings $(grep -c ' warning:' $W/build-$a.log)"
done
export NTOK=64 QUIET_S=15
: > $OUT; : > $OUT.detail
arm() {   # arm <label> <arm dir> <cache MiB>
  local c=$3 cap=$(( $3 / 1024 + 3 ))G
  BIN=$W/$2/davros MEMMAX=$cap bash $W/ssdbench.sh $M $OUT "$1-c$c" --expert-stream \
    --expert-cache-mb $c > /dev/null
  local log=$W/runs/$1-c$c.log
  printf '  %s: %s | %s\n' "$1-c$c" "$(grep -o '\(direct\|buffered\) reads' $log | head -1)" \
    "$(grep -o '[0-9]* read and [0-9]* read ahead ([0-9]* MiB; [0-9.]* ms per expert read, [0-9]* MiB/s while waiting)' $log | tail -1)" >> $OUT.detail
}
for r in 1 2 3; do
  for c in 2048 4096 8192 12288; do
    if [ $((r % 2)) = 1 ]; then arm r$r-buf buf $c; arm r$r-dio dio $c
    else arm r$r-dio dio $c; arm r$r-buf buf $c; fi
  done
done
cat $OUT.detail
echo AB555-DONE
