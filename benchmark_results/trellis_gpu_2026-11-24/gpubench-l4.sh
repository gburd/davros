#!/bin/bash
# gpubench-l4.sh ROUNDS: decode step times (test_vk_prefill / test_cu_prefill DECODE=1/4/16,
# ctx 512) and the 512-row prefill step, Vulkan and CUDA, on the L4, models interleaved
# within each round. The floki gpubench.sh with DAVROS_VK_DEVICE=0 (the L4) and a prefill leg.
R=${1:-6}
D=~/w/models
cd ~/w/wt/w3-trgpu
uptime; nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,temperature.gpu --format=csv,noheader
for r in $(seq 1 $R); do
  for M in smol17-tr3c smol17-tr4 smol17-q3km smol17-q4km; do
    for s in 1 4 16; do
      v=$(DAVROS_VK_BENCH=1 DAVROS_VK_BENCH_DECODE=$s DAVROS_VK_DEVICE=0 DAVROS_TEST_MODEL=$D/$M.gguf build/rel/test_vk_prefill 2>&1 | grep -E "decode $s rows" | sed 's/.*gpu median \([0-9.]*\).*/\1/')
      c=$(DAVROS_CU_BENCH=1 DAVROS_CU_BENCH_DECODE=$s DAVROS_TEST_MODEL=$D/$M.gguf build/rel/test_cu_prefill 2>&1 | grep -E "decode $s rows" | sed 's/.*gpu median \([0-9.]*\).*/\1/')
      echo "$r $M c$s vulkan $v cuda $c"
    done
    v=$(DAVROS_VK_BENCH=1 DAVROS_VK_DEVICE=0 DAVROS_TEST_MODEL=$D/$M.gguf build/rel/test_vk_prefill 2>&1 | grep -E "prefill 512 rows" | sed 's/.*rows: median \([0-9.]*\).*gpu median \([0-9.]*\).*/\1 \2/')
    c=$(DAVROS_CU_BENCH=1 DAVROS_TEST_MODEL=$D/$M.gguf build/rel/test_cu_prefill 2>&1 | grep -E "prefill 512 rows" | sed 's/.*rows: median \([0-9.]*\).*gpu median \([0-9.]*\).*/\1 \2/')
    echo "$r $M p512 vulkan $v cuda $c"
  done
done
uptime
