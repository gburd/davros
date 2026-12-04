#!/usr/bin/env bash
# ab557c.sh: on floki under benchlock. The prefill-only half of ab557b: the same arms (branch no
# flag, hot, quarter) at 8 GiB with --max-tokens 1, so the 64-token run's counters minus these
# are the decode's (the picks are deterministic: every round of ab557b read the same counts).
set -u
W=/scratch/davros/w8-xtc8d-floki
OUT=$W/ab557c.tsv
M=/scratch/davros/models/Qwen3-30B-A3B-Q4_K_M.gguf
export NTOK=1 QUIET_S=15
: > $OUT; : > $OUT.detail
arm() {   # arm <label> [args]
  local l=$1; shift
  BIN=$W/hl/davros MEMMAX=11G bash $W/ssdbench.sh $M $OUT "$l" --expert-stream --expert-cache-mb 8192 "$@" > /dev/null
  printf '  %s: %s\n' "$l" "$(grep -o '\] run: .*' $W/runs/$l.log | cut -c8-)" >> $OUT.detail
}
for r in 0 1; do
  arm p$r-hl; arm p$r-hot --expert-hotlist $W/hl-8192.hotlist; arm p$r-quarter --expert-hotlist $W/hl-8192-q.hotlist
done
for l in r0-hl r0-hot r0-quarter r1-hl r1-hot r1-quarter; do printf '  %s: %s\n' "$l" "$(grep -o '\] run: .*' $W/runs/$l.log | cut -c8-)" >> $OUT.detail; done
cat $OUT.detail
echo AB557C-DONE
