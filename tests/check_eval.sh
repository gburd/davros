#!/usr/bin/env bash
# tests/check_eval.sh [fixture.json ...] — `make check-eval` (ROADMAP 1.8).
#
# Runs `davros --eval-vectors` on each fixture (default: every
# tests/eval/*.json but cases.json) whose model is on this host: the
# fixture's "model" is the GGUF file name, found under models/ (symlinks
# resolved) or a directory in EVAL_MODELS_DIRS (colon-separated; default
# /scratch/davros/models; set and empty, models/ only). One line per fixture: PASS, FAIL (with the
# summary rows) or SKIP; the last line counts them. Exit 1 when any
# fixture fails. EVAL_THREADS sets --threads (4).
set -u
BIN=./davros
THREADS=${EVAL_THREADS:-4}
DIRS=${EVAL_MODELS_DIRS-/scratch/davros/models}   # set and empty: models/ only
if [ ! -x "$BIN" ]; then
    echo "FAIL: $BIN not found (run 'make release' first)"
    exit 1
fi
fixtures=("$@")
if [ ${#fixtures[@]} -eq 0 ]; then
    for f in tests/eval/*.json; do
        [ "$(basename "$f")" = cases.json ] || fixtures+=("$f")
    done
fi

# The path of a model file named $1, or nothing.
find_model() {
    local want=$1 f d
    for f in models/*; do
        [ -e "$f" ] || continue
        [ "$(basename "$(readlink -f "$f")")" = "$want" ] && { echo "$f"; return; }
    done
    IFS=: read -r -a dirs <<< "$DIRS"
    for d in "${dirs[@]}"; do
        [ -f "$d/$want" ] && { echo "$d/$want"; return; }
    done
}

n_pass=0; n_fail=0; n_skip=0
for fx in "${fixtures[@]}"; do
    model=$(head -c 4096 "$fx" | sed -n 's/.*"model": *"\([^"]*\)".*/\1/p' | head -1)
    path=$(find_model "$model")
    if [ -z "$path" ]; then
        echo "SKIP $(basename "$fx") (no $model here)"
        n_skip=$((n_skip + 1))
        continue
    fi
    # The reference's context (LongRoPE models pick their factors by it).
    ctx=$(head -c 4096 "$fx" | sed -n 's/.*"ctx": *\([0-9]*\).*/\1/p' | head -1)
    out=$($BIN --model "$path" --eval-vectors "$fx" --threads "$THREADS" ${ctx:+--ctx-size "$ctx"} \
          --no-update-check 2>&1)
    rc=$?
    if [ $rc = 0 ]; then
        echo "PASS $(basename "$fx") $(echo "$out" | sed -n 's/^all  *//p')"
        n_pass=$((n_pass + 1))
    else
        echo "FAIL $(basename "$fx") (exit $rc)"
        echo "$out" | sed -n '/^case /,$p' | grep -E 'LIMITS|DIFF|ERROR|Error|^all|RESULT|differs' | head -12
        echo "$out" | grep -E '^Error' | head -3
        n_fail=$((n_fail + 1))
    fi
done
echo "check-eval: $n_pass passed, $n_fail failed, $n_skip skipped"
[ $n_fail = 0 ]
