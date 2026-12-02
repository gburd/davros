#!/usr/bin/env bash
# tests/check_eval.sh [fixture.json ...] — `make check-eval` (ROADMAP 1.8).
#
# Runs `davros --eval-vectors` on each fixture (default: every
# tests/eval/*.json but cases.json) whose model is on this host. A fixture
# names its model file by the SHA-256 of its first 16 MiB
# (model_sha256_16MiB), so a link or a copy under another name is found and
# another quant of the same model is not: the files hashed are models/*
# (symlinks followed) and the *.gguf files of each directory in
# EVAL_MODELS_DIRS (colon-separated; default /scratch/davros/models; set and
# empty, models/ only), each once. One line per fixture: PASS, FAIL (with
# the summary rows) or SKIP; the last line counts them. Exit 1 when any
# fixture fails, 2 when every fixture was skipped (nothing was checked).
# EVAL_THREADS sets --threads (4).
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

# SHA-256 (hex) of the first 16 MiB of file $1.
head_sha() {
    if command -v sha256sum > /dev/null; then
        head -c 16777216 "$1" | sha256sum | cut -d' ' -f1
    else
        head -c 16777216 "$1" | shasum -a 256 | cut -d' ' -f1
    fi
}

# "<hash> <path>" lines, one per candidate model file, models/ first. A file
# reached twice (a models/ link into a listed directory) is hashed once.
INDEX=
SEEN=
add_candidate() {
    local real
    [ -f "$1" ] || return 0
    real=$(readlink -f "$1")
    case "$SEEN" in *"|$real|"*) return 0;; esac
    SEEN="$SEEN|$real|"
    INDEX="$INDEX$(head_sha "$1") $1
"
}
for f in models/*; do add_candidate "$f"; done
IFS=: read -r -a dirs <<< "$DIRS"
for d in "${dirs[@]}"; do
    [ -n "$d" ] || continue
    for f in "$d"/*.gguf; do add_candidate "$f"; done
done

# The path of the model file whose head hash is $1, or nothing.
find_model() {
    printf '%s' "$INDEX" | awk -v h="$1" '$1 == h { sub(/^[^ ]* /, ""); print; exit }'
}

n_pass=0; n_fail=0; n_skip=0
for fx in "${fixtures[@]}"; do
    model=$(head -c 4096 "$fx" | sed -n 's/.*"model": *"\([^"]*\)".*/\1/p' | head -1)
    sha=$(head -c 4096 "$fx" | sed -n 's/.*"model_sha256_16MiB": *"\([0-9a-f]*\)".*/\1/p' | head -1)
    path=
    [ -n "$sha" ] && path=$(find_model "$sha")
    if [ -z "$path" ]; then
        echo "SKIP $(basename "$fx") (no $model here, SHA-256 of 16 MiB ${sha:0:16})"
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
        echo "$out" | sed -n '/^case /,$p' \
            | grep -E 'LIMITS|DIFF|ERROR|Error|^all|RESULT|differs' | head -12
        echo "$out" | grep -E '^Error' | head -3
        n_fail=$((n_fail + 1))
    fi
done
if [ $((n_pass + n_fail)) = 0 ]; then
    echo "check-eval: 0 passed, 0 failed, $n_skip skipped: NOTHING CHECKED"
    exit 2
fi
echo "check-eval: $n_pass passed, $n_fail failed, $n_skip skipped"
[ $n_fail = 0 ]
