#!/bin/bash
# rel-l4.sh: non-sanitized test binaries (build/rel/) on the L4 after
# `make release VULKAN=1 CUDA=1`: the floki relbuild.sh/rel.sh recipe with the
# Ubuntu system Vulkan headers/loader and CUDA 13.0 from apt.
set -e
C=/usr/local/cuda-13.0
mkdir -p build/rel
O=$(find build -name '*.o' -not -path 'build/vkmod/*' -not -path 'build/cumod/*' -not -path 'build/tests/*' \
      -not -path 'build/rel/*' -not -path 'build/xtc/*' -not -path 'build/bench*' -not -name main.o | sort)
V=$(find build/vkmod -name '*.o' -not -name hist.o | sort)
U=$(find build/cumod -name '*.o' | sort)
B="-O2 -march=native -D_POSIX_C_SOURCE=200809L -Iinclude -isystem third_party/libxtc/src/inc -isystem build/xtc"
for n in test_vk_prefill test_vk_model test_vk_ops; do
  gcc -std=c99 $B -DDAVROS_HAS_VULKAN -Ibuild/gpu -o build/rel/$n tests/$n.c $O $V build/xtc/libxtc.a -pthread -lm -ldl -lstdc++ -lvulkan -lssl -lcrypto
done
for n in test_cu_prefill test_cu_model; do
  g++ $B -DDAVROS_HAS_CUDA -isystem $C/include -x c tests/$n.c -x none -o build/rel/$n $O $U build/xtc/libxtc.a \
      -pthread -lm -ldl -lssl -lcrypto -L$C/lib64 -Wl,-rpath,$C/lib64 -lcublas -lcudart
done
ls build/rel
