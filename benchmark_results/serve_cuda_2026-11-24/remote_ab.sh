#!/bin/bash
# remote_ab.sh <base dir> <rounds>: (on the L4, from the branch tree) interleaved GPU step times,
# base then branch per round, SmolLM2-1.7B and Llama-3.2-1B Q8_0: prefill 512 rows, decode 1/4/8/16
# rows at ctx 512. Prints one line per (model, shape, tree, round): the GPU median in ms.
B=$1; R=${2:-6}; T=$(pwd)
export ASAN_OPTIONS=verify_asan_link_order=0:protect_shadow_gap=0
one() {  # dir model decode-rows(0: prefill)
  local e=(DAVROS_CU_BENCH=1 "DAVROS_TEST_MODEL=$T/$2")
  [ "$3" != 0 ] && e+=("DAVROS_CU_BENCH_DECODE=$3")
  (cd "$1" && env "${e[@]}" ./build/tests/test_cu_prefill 2>&1 | sed -n 's/.*gpu median \([0-9.]*\) ms.*/\1/p')
}
for r in $(seq 1 "$R"); do
  for m in models/smollm2-1.7b-q8_0.gguf models/llama-3.2-1b-q8_0.gguf; do
    for s in 0 1 4 8 16; do
      echo "$(basename "$m" .gguf) rows=$s base r$r $(one "$B" "$m" $s)"
      echo "$(basename "$m" .gguf) rows=$s branch r$r $(one "$T" "$m" $s)"
    done
  done
done
