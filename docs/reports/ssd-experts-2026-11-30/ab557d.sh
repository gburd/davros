#!/usr/bin/env bash
# ab557d.sh: on floki under benchlock. hl0 = hl + uses0.patch (preloaded experts start at CLOCK
# count 0). 8 GiB, 64 tokens, 3 rounds rotating: hl (no flag), hot (old), hot0 (new).
set -u
W=/scratch/davros/w8-xtc8d-floki
OUT=$W/ab557d.tsv
M=/scratch/davros/models/Qwen3-30B-A3B-Q4_K_M.gguf
rsync -a --delete $W/hl/ $W/hl0/ && (cd $W/hl0 && git apply ../uses0.patch && make release CC=gcc -j16 > $W/build-hl0.log 2>&1) || { echo "build hl0 failed"; exit 1; }
echo "build hl0 ok, warnings $(grep -c ' warning:' $W/build-hl0.log)"
export NTOK=64 QUIET_S=15
: > $OUT; : > $OUT.detail
arm() {   # arm <label> <dir> [args]
  local l=$1 b=$2; shift 2
  BIN=$W/$b/davros MEMMAX=11G bash $W/ssdbench.sh $M $OUT "$l" --expert-stream --expert-cache-mb 8192 "$@" > /dev/null
  printf '  %s: %s\n' "$l" "$(grep -o '\] run: .*' $W/runs/$l.log | cut -c8-130)" >> $OUT.detail
}
A=(hl hot hot0)
for r in 0 1 2; do
  for k in 0 1 2; do
    case ${A[$(( (k + r) % 3 ))]} in
      hl) arm d$r-hl hl;;
      hot) arm d$r-hot hl --expert-hotlist $W/hl-8192.hotlist;;
      hot0) arm d$r-hot0 hl0 --expert-hotlist $W/hl-8192.hotlist;;
    esac
  done
done
cat $OUT.detail
echo AB557D-DONE
