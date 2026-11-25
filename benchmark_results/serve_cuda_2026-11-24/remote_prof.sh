#!/bin/bash
# remote_prof.sh <tag> [env...]: (on the L4, from a tree) nsys kernel summaries, SmolLM2-1.7B Q8_0:
# 16-row decode at ctx 512 and the 512-row prefill. Reports in ~/prof-<tag>-*.nsys-rep.
TAG=$1; shift
export ASAN_OPTIONS=verify_asan_link_order=0:protect_shadow_gap=0
M=$(pwd)/models/smollm2-1.7b-q8_0.gguf
for shape in dec16 pre512; do
  e=(DAVROS_CU_BENCH=1 "DAVROS_TEST_MODEL=$M" "$@"); [ $shape = dec16 ] && e+=(DAVROS_CU_BENCH_DECODE=16)
  env "${e[@]}" timeout 600 nsys profile -t cuda --capture-range=cudaProfilerApi --cuda-graph-trace=node \
      -o "$HOME/prof-$TAG-$shape" -f true ./build/tests/test_cu_prefill > /dev/null 2>&1
  echo "=== $TAG $shape (time %, instances, avg ns, kernel)"
  nsys stats -q --force-export=true --report cuda_gpu_kern_sum --format csv "$HOME/prof-$TAG-$shape.nsys-rep" 2>/dev/null |
    python3 -c 'import csv,sys
for x in list(csv.DictReader(sys.stdin))[:12]: print(x["Time (%)"][:5], x["Instances"], x["Avg (ns)"][:9], x["Name"][:90])'
done
