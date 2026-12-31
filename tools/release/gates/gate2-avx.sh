#!/bin/bash
# gate2-avx.sh (run by hand on an x86-64 host with AVX and F16C and no AVX2, in a directory that
# holds the two tarballs gate.sh 2 fetched; GATE2_MODELS = a directory with smollm2.gguf,
# smollm2-q8_0.gguf (SmolLM2-135M) and smollm2-1.7b-q4_k_m.gguf (SmolLM2-1.7B)): the release's
# glibc and musl tarballs on a CPU below every SIMD copy but the baseline. For each:
# --version exits 0 and its model kernels are the baseline's, and the golden prompt answers
# Paris on an F16, a Q8_0 and a Q4_K_M model. Prints PASS / FAIL lines, then GATE2-AVX-END.
set -u
cd "$(dirname "$0")" || exit 1
A=${GATE2_MODELS:?the directory of the three SmolLM2 files}
grep -m1 -qw avx2 /proc/cpuinfo && echo "FAIL avx: this host has AVX2 (not the AVX-only host the gate wants)"
echo "INFO avx $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | cut -c2-50), glibc $(ldd --version | head -1 | awk '{print $NF}')"
for t in gnu musl; do
  f=$(ls davros-*-linux-$t.tar.gz 2> /dev/null | head -1)
  [ -n "$f" ] || { echo "FAIL avx $t: no tarball"; continue; }
  mkdir -p "x-$t" && tar xzf "$f" -C "x-$t"
  b=$(find "x-$t" -type f -name davros | head -1)
  v=$("$b" --version 2>&1); rc=$?
  k=$(printf '%s\n' "$v" | sed -n 's/^Model kernels: //p')
  if [ $rc = 0 ] && [ "$k" = baseline ]; then
    echo "PASS avx $t --version: $(printf '%s\n' "$v" | head -1 | cut -c1-50), model kernels $k"
  else
    echo "FAIL avx $t --version: exit $rc, model kernels '$k'"
  fi
  for m in smollm2.gguf smollm2-q8_0.gguf smollm2-1.7b-q4_k_m.gguf; do
    if timeout 900 "$b" --model "$A/$m" --prompt "What is the capital of France?" --max-tokens 16 \
         --temperature 0 --threads 4 --no-update-check 2> "x-$t/golden-$m.err" | grep -q Paris; then
      echo "PASS avx $t golden Paris ($m)"
    else
      echo "FAIL avx $t golden Paris ($m): $(tail -1 "x-$t/golden-$m.err" | cut -c1-120)"
    fi
  done
  find "x-$t" -depth -delete
done
echo GATE2-AVX-END
