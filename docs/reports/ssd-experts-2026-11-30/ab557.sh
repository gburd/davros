#!/usr/bin/env bash
# ab557.sh: on floki under benchlock (5-57). wip/w8-xtc8d (hotlist) built in $W/hl. For caches of
# 2, 4 and 8 GiB (cgroups of cache + 3 GiB): one recording run per size on a DIFFERENT prompt
# (64 tokens) writes $W/hl-<c>.hotlist; then 3 rounds, arm order alternating, of the measured
# prompt cold (no hotlist) and warm (--expert-hotlist), each from a cold file.
set -u
W=/scratch/davros/w8-xtc8d-floki
OUT=$W/ab557.tsv
M=/scratch/davros/models/Qwen3-30B-A3B-Q4_K_M.gguf
(cd $W/hl && make release CC=gcc -j16 > $W/build-hl.log 2>&1) || { echo "build failed"; tail -5 $W/build-hl.log; exit 1; }
echo "build hl ok, warnings $(grep -c ' warning:' $W/build-hl.log)"
export NTOK=64 QUIET_S=15
: > $OUT; : > $OUT.detail
note() {   # note <label>
  local log=$W/runs/$1.log
  printf '  %s: %s | %s\n' "$1" "$(grep -o 'preloaded [0-9]* of its [0-9]* experts into [0-9]* slots in [0-9.]* s' $log | head -1)" \
    "$(grep -o '[0-9]* experts asked, [0-9.]*% hits, [0-9]* read' $log | tail -1)" >> $OUT.detail
}
for c in 2048 4096 8192; do
  rm -f $W/hl-$c.hotlist
  PROMPT="Explain how a refrigerator keeps food cold, step by step." BIN=$W/hl/davros \
    MEMMAX=$(( c / 1024 + 3 ))G bash $W/ssdbench.sh $M $OUT "rec-c$c" --expert-stream \
    --expert-cache-mb $c --expert-hotlist $W/hl-$c.hotlist > /dev/null
  note rec-c$c
done
arm() {   # arm <label> <cache MiB> [args]
  local l=$1 c=$2; shift 2
  BIN=$W/hl/davros MEMMAX=$(( c / 1024 + 3 ))G bash $W/ssdbench.sh $M $OUT "$l-c$c" \
    --expert-stream --expert-cache-mb $c "$@" > /dev/null
  note $l-c$c
}
for r in 1 2 3; do
  for c in 2048 4096 8192; do
    if [ $((r % 2)) = 1 ]; then arm r$r-cold $c; arm r$r-hot $c --expert-hotlist $W/hl-$c.hotlist
    else arm r$r-hot $c --expert-hotlist $W/hl-$c.hotlist; arm r$r-cold $c; fi
  done
done
cat $OUT.detail
echo AB557-DONE
