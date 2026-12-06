#!/usr/bin/env bash
# e2e_eval_now.sh: --eval-vectors renders a chat template's strftime_now() day from the fixture's
# "now" (ROADMAP 1.8, row 1-08). Llama 3.2's template writes "Today Date: <day>" into every chat
# prompt, so its fixture's chat cases match only on the recorded day. Three runs of
# tests/eval/llama-3.2-1b-instruct-q8_0.json:
#   - as recorded: every case's prompt tokens match and the run passes;
#   - with "now" one day later: the chat cases fail on their prompt tokens ("prompt tokens differ"),
#     are not scored, and the run fails;
#   - with no "now": the run warns that the template calls strftime_now.
#
# Usage: tests/e2e_eval_now.sh <Llama-3.2-1B-Instruct-Q8_0.gguf>
set -u
MODEL="${1:?usage: e2e_eval_now.sh <Llama-3.2-1B-Instruct-Q8_0.gguf>}"
FX=tests/eval/llama-3.2-1b-instruct-q8_0.json
THREADS=${EVAL_THREADS:-4}
TMP=$(mktemp -d "${TMPDIR:-/tmp}/e2e_eval_now.XXXXXX")
trap 'rm -f "$TMP"/*.json "$TMP"/*.out; rmdir "$TMP"' EXIT
fails=0
pass() { echo "  [PASS] $1"; }
fail() { echo "  [FAIL] $1"; fails=$((fails + 1)); }

# A copy of the fixture with its "now" replaced (or removed when $2 is empty).
variant() {
    python3 - "$FX" "$1" "$2" <<'PY'
import json, sys
src, out, day = sys.argv[1:4]
lines = open(src, encoding="utf-8").read().split("\n")
head = json.loads(lines[0] + "]}")
assert "now" in head, "the fixture records no now"
old = '"now": "%s", ' % head["now"]
lines[0] = lines[0].replace(old, '"now": "%s", ' % day if day else "", 1)
open(out, "w", encoding="utf-8").write("\n".join(lines))
PY
}
run() { # <fixture> <out>: the exit code of --eval-vectors
    ./davros --model "$MODEL" --eval-vectors "$1" --threads "$THREADS" --ctx-size 2048 \
        --no-update-check > "$2" 2>&1
}

run "$FX" "$TMP/ok.out"; rc=$?
if [ $rc = 0 ] && grep -q '^chat-turns *ok ' "$TMP/ok.out" && grep -q 'RESULT: PASS' "$TMP/ok.out"
then pass "as recorded: the chat prompts match and the run passes"
else fail "as recorded: exit $rc"; grep -E '^(chat|  chat|RESULT)' "$TMP/ok.out" | head -6
fi
if grep -q 'chat template date: 2026-11-29' "$TMP/ok.out"; then pass "it names the fixture's day"
else fail "no 'chat template date: 2026-11-29' line"
fi

variant "$TMP/day.json" 2026-11-30
run "$TMP/day.json" "$TMP/day.out"; rc=$?
if [ $rc = 1 ] && grep -q 'chat: prompt tokens differ at 19' "$TMP/day.out" &&
   grep -q '^chat-turns *DIFF@19 *- ' "$TMP/day.out" && grep -q '^capital *ok ' "$TMP/day.out"
then pass "a day off: the chat cases fail on their prompt tokens and are not scored"
else fail "a day off: exit $rc"; grep -E '^(chat|  chat|capital|RESULT)' "$TMP/day.out" | head -6
fi

variant "$TMP/none.json" ""
run "$TMP/none.json" "$TMP/none.out"
if grep -q 'warning: the chat template calls strftime_now' "$TMP/none.out"
then pass "no now: the strftime_now warning"
else fail "no now: no strftime_now warning"
fi

echo "e2e_eval_now: $((4 - fails))/4 passed"
[ $fails = 0 ]
