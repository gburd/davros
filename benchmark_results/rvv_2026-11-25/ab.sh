# ab.sh <rounds> <threads> <model>...: interleaved decode A/B of ./davros against the
# master build $MASTER (default ../w5-rvv-base/davros), 64 tokens, temperature 0,
# pinned to cores 0..T-1.  Run from the branch's build directory.
R=$1; T=$2; shift 2
CPUS=$(seq -s, 0 $((T - 1)))
P="Write a short story about a lighthouse keeper who finds a message in a bottle."
for m in "$@"; do
  for r in $(seq 1 "$R"); do
    for b in branch master; do
      bin=./davros; [ $b = master ] && bin=${MASTER:-../w5-rvv-base/davros}
      v=$(taskset -c "$CPUS" $bin --model "models/$m.gguf" --prompt "$P" --max-tokens 64 --temperature 0 \
          --threads "$T" --no-update-check 2>&1 | sed -n 's/.*\[gen\] \([0-9.]*\) tok\/s.*/\1/p' | tail -1)
      echo "$m t=$T $b r=$r $v"
    done
  done
done
