#!/usr/bin/env bash
# ab557b.sh: on floki under benchlock (5-57 follow-up). Qwen3-30B-A3B Q4_K_M --expert-stream, cache
# 8 GiB (cgroup 11 GiB), the lighthouse prompt, cold file, 64 tokens, 12 threads, 3 rounds with
# the arm order rotating. Arms: m420 (master 420f27d9, no flag); hl (the branch, no flag); hot
# (the branch, --expert-hotlist hl-8192.hotlist, 2785 preloaded); quarter (the same list cut to
# its first 696 experts, so the preload fills a quarter of the cache).
set -u
W=/scratch/davros/w8-xtc8d-floki
OUT=$W/ab557b.tsv
M=/scratch/davros/models/Qwen3-30B-A3B-Q4_K_M.gguf
(cd $W/m420 && make release CC=gcc -j16 > $W/build-m420.log 2>&1) || { echo "build m420 failed"; tail -5 $W/build-m420.log; exit 1; }
echo "build m420 ok, warnings $(grep -c ' warning:' $W/build-m420.log)"
head -697 $W/hl-8192.hotlist > $W/hl-8192-q.hotlist
export NTOK=64 QUIET_S=15
: > $OUT; : > $OUT.detail
arm() {   # arm <label> <dir> [args]
  local l=$1 b=$2; shift 2
  BIN=$W/$b/davros MEMMAX=11G bash $W/ssdbench.sh $M $OUT "$l" --expert-stream --expert-cache-mb 8192 "$@" > /dev/null
  printf '  %s: %s | %s\n' "$l" "$(grep -o 'preloaded [0-9]* of its [0-9]*' $W/runs/$l.log | head -1)" \
    "$(grep -o '[0-9]* experts asked, [0-9.]*% hits, [0-9]* read' $W/runs/$l.log | tail -1)" >> $OUT.detail
}
A=(m420 hl hot quarter)
for r in 0 1 2; do
  for k in 0 1 2 3; do
    a=${A[$(( (k + r) % 4 ))]}
    case $a in
      m420) arm r$r-m420 m420;;
      hl) arm r$r-hl hl;;
      hot) arm r$r-hot hl --expert-hotlist $W/hl-8192.hotlist;;
      quarter) arm r$r-quarter hl --expert-hotlist $W/hl-8192-q.hotlist;;
    esac
  done
done
cat $OUT.detail
echo AB557B-DONE
