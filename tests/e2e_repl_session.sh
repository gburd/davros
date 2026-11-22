#!/usr/bin/env bash
# tests/e2e_repl_session.sh — the REPL's conversation and /save, /load
# (ROADMAP 3.15) on --kv-disk-dir:
#   - a second turn sees the first (the REPL renders the whole conversation);
#   - /save NAME writes the session file and a KV checkpoint;
#   - a new REPL that /load's NAME answers the next turn with the reply a
#     REPL that typed both turns gives, its KV loaded from disk;
#   - /clear forgets the conversation;
#   - the next turn's first token comes sooner after /load than in a REPL
#     that prefills the whole conversation (no full prefill);
#   - when the history would pass the context, the oldest turns are left
#     out with a notice and the REPL goes on;
#   - --repl-single-turn answers each piped line on its own;
#   - a bad name (a relative or absolute path) and a missing session are
#     refused, and nothing is written outside the sessions directory.
# Usage: tests/e2e_repl_session.sh <model.gguf>
set -u
MODEL="${1:?usage: e2e_repl_session.sh <model.gguf>}"
BIN="./davros"
TMP=$(mktemp -d)
DIR="$TMP/kv"
n_pass=0
n_fail=0
pass() { echo "  [PASS] $1"; n_pass=$((n_pass + 1)); }
fail() { echo "  [FAIL] $1"; n_fail=$((n_fail + 1)); }
cleanup() {
    find "$TMP" -mindepth 1 -delete 2>/dev/null
    rmdir "$TMP" 2>/dev/null
}
trap cleanup EXIT

# repl <out> <lines...>: one REPL run (greedy) fed the lines, then /quit.
# REPL_ARGS: extra flags.
repl() {
    local out=$1
    shift
    # shellcheck disable=SC2086  # REPL_ARGS is a flag list
    printf '%s\n' "$@" /quit | timeout 300 "$BIN" --model "$MODEL" --threads 4 --temperature 0 \
        --max-tokens 24 --no-update-check --kv-disk-dir "$DIR" --verbose ${REPL_ARGS:-} >"$out" 2>"$out.err"
}
# ttft_of <err> <n>: the n-th turn's first-token time in ms.
ttft_of() { sed -n 's/^\[Session\] first token after \([0-9]*\) ms$/\1/p' "$1" | sed -n "${2}p"; }
# reply <out> <n>: the text of the n-th reply (between prompts).
reply() {
    python3 - "$1" "$2" <<'PY'
import sys
text = open(sys.argv[1], encoding="utf-8", errors="replace").read()
parts = text.split("\n> ")
n = int(sys.argv[2])
print(parts[n].split("[Generation took")[0].strip() if n < len(parts) else "")
PY
}

SYSTEM_TURN="My name is Zebulon and I keep forty-two goats. Remember both facts."
Q2="What is my name, and how many goats do I keep?"

# 1. Both turns in one REPL: the reference.
repl "$TMP/ref.out" "$SYSTEM_TURN" "$Q2"
ref=$(reply "$TMP/ref.out" 2)
echo "$ref" | grep -qi zebulon && pass "the second turn sees the first: $ref" ||
    fail "the second turn lost the first: '$ref'"

# 1a. --repl-single-turn: the second line does not see the first.
REPL_ARGS="--repl-single-turn" repl "$TMP/one.out" "$SYSTEM_TURN" "$Q2"
one=$(reply "$TMP/one.out" 2)
[ -n "$one" ] && ! echo "$one" | grep -qi zebulon && pass "--repl-single-turn answers each line alone: $one" ||
    fail "--repl-single-turn kept the first turn: '$one'"

# 1b. /clear forgets it.
repl "$TMP/clr.out" "$SYSTEM_TURN" "/clear" "$Q2"
grep -q "\[Session\] new conversation" "$TMP/clr.out" && ! reply "$TMP/clr.out" 3 | grep -qi zebulon &&
    pass "/clear forgets the first turn: $(reply "$TMP/clr.out" 3)" || fail "/clear: $(reply "$TMP/clr.out" 3)"

# 2. The first turn, then /save.
repl "$TMP/a.out" "$SYSTEM_TURN" "/save goats"
grep -q "\[Session\] saved 2 messages as 'goats'" "$TMP/a.out" && pass "/save writes the session" ||
    fail "/save: $(grep Session "$TMP/a.out")"
[ -s "$DIR/sessions/goats.json" ] && pass "the session file exists" || fail "no $DIR/sessions/goats.json"
n=$(find "$DIR" -maxdepth 1 -name '*.dvkv' | wc -l)
[ "$n" -ge 1 ] && pass "its KV is a checkpoint ($n files)" || fail "no checkpoint"

# 3. A new REPL: /load, then the second turn.
repl "$TMP/b.out" "/load goats" "$Q2"
grep -q "\[Session\] loaded 'goats': 2 messages" "$TMP/b.out" && pass "/load restores the session" ||
    fail "/load: $(grep Session "$TMP/b.out")"
got=$(reply "$TMP/b.out" 2)
[ "$got" = "$ref" ] && pass "the loaded session's next reply equals the reference" ||
    fail "after /load: '$got' vs '$ref'"
# The uninterrupted REPL reuses its live KV for the second turn; /load must
# bring back at least as much from disk.
reused_of() { sed -n 's/^\[Session\] \([0-9]*\) of [0-9]* prompt tokens reused$/\1/p' "$1" | sed -n "${2}p"; }
want=$(reused_of "$TMP/ref.out.err" 2)
reused=$(reused_of "$TMP/b.out.err" 1)
[ "${want:-0}" -gt 0 ] && [ "${reused:-0}" -ge "$want" ] &&
    pass "its KV came from disk ($reused prompt tokens; one REPL reused $want)" ||
    fail "after /load ${reused:-0} tokens reused, one REPL reused ${want:-0}"

# No full prefill after /load: a fresh REPL fed the saved conversation's
# text cold (--kv-disk-dir pointing elsewhere, one long first turn holding
# both) waits longer for its first token than the /load REPL did.
t_load=$(ttft_of "$TMP/b.out.err" 1)
DIR0=$DIR
DIR="$TMP/empty"
repl "$TMP/cold.out" "$SYSTEM_TURN $(reply "$TMP/a.out" 1) $Q2"
DIR=$DIR0
t_cold=$(ttft_of "$TMP/cold.out.err" 1)
[ -n "$t_load" ] && [ -n "$t_cold" ] && [ "$t_load" -lt "$t_cold" ] &&
    pass "first token after /load: $t_load ms; with the whole conversation prefilled: $t_cold ms" ||
    fail "TTFT after /load ${t_load:-?} ms, cold ${t_cold:-?} ms"

# 3b. A history longer than the context: the oldest turns go, with a notice.
LONG="Tell me about the sea. $(printf 'The sea is wide and deep. %.0s' $(seq 1 25))"
REPL_ARGS="--ctx-size 512" repl "$TMP/ctx.out" "$LONG" "$LONG" "$LONG" "$LONG" "What did I ask about?"
grep -q "\[Session\] left out the [0-9]* oldest messages to fit the 512-token context" "$TMP/ctx.out" &&
    pass "a history over --ctx-size 512 drops its oldest turns with a notice" || fail "no drop notice"
[ -n "$(reply "$TMP/ctx.out" 5)" ] && pass "and the REPL still answers: $(reply "$TMP/ctx.out" 5)" ||
    fail "no reply after the drop"

# 4. Bad names and missing sessions.
repl "$TMP/c.out" "$SYSTEM_TURN" "/save ../../esc1" "/save $TMP/esc2" "/load ../x" "/load nope"
[ "$(grep -c "name: letters" "$TMP/c.out")" -eq 3 ] && pass "relative and absolute paths in a name are refused" ||
    fail "bad names accepted: $(grep -c "name: letters" "$TMP/c.out") of 3 refused"
if find "$TMP" -name 'esc*' | grep -q .; then fail "a session escaped: $(find "$TMP" -name 'esc*')"; else
    pass "nothing written outside $DIR/sessions"; fi
grep -q "no session 'nope'" "$TMP/c.out" && pass "a missing session is reported" || fail "missing session"

echo "=== e2e_repl_session: $n_pass passed, $n_fail failed ==="
[ "$n_fail" -eq 0 ]
