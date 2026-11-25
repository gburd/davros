# vs_llama.sh <rounds> <model>...: decode tok/s, davros (this branch) against llama.cpp
# 7d7f028 (GGML_RVV=ON) on 8 threads pinned to cores 0-7, interleaved per round.
# davros: 64 tokens after a 17-token prompt; llama-bench: tg64 (no prompt).
R=$1; shift
LB=/scratch/davros/refs/llama.cpp/build/bin/llama-bench
P="Write a short story about a lighthouse keeper who finds a message in a bottle."
for m in "$@"; do
  for r in $(seq 1 "$R"); do
    v=$(taskset -c 0-7 ./davros --model "models/$m.gguf" --prompt "$P" --max-tokens 64 --temperature 0 \
        --threads 8 --no-update-check 2>&1 | sed -n 's/.*\[gen\] \([0-9.]*\) tok\/s.*/\1/p' | tail -1)
    echo "$m davros r=$r $v"
    v=$(taskset -c 0-7 $LB -m "models/$m.gguf" -t 8 -p 0 -n 64 -r 1 -o csv 2>/dev/null | tail -1 | awk -F, '{print $(NF-1)}' | tr -d '"')
    echo "$m llama r=$r $v"
  done
done
