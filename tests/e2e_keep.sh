#!/usr/bin/env bash
# tests/e2e_keep.sh: sourced by an e2e script. With E2E_KEEP_LOGS=<dir>,
# e2e_keep <label> copies the script's $TMP/server.log there at the moment a
# check fails (the next start overwrites it, and the script's exit trap
# deletes $TMP), as <script>-<pid>-<n>.log with the check's label on its
# first line. Unset: does nothing.
E2E_KEEP_N=0
e2e_keep() {
    [ -n "${E2E_KEEP_LOGS:-}" ] && [ -f "$TMP/server.log" ] || return 0
    E2E_KEEP_N=$((E2E_KEEP_N + 1))
    local out
    out="$E2E_KEEP_LOGS/$(basename "$0" .sh)-$$-$E2E_KEEP_N.log"
    mkdir -p "$E2E_KEEP_LOGS" &&
        { echo "FAIL: $*"; cat "$TMP/server.log"; } > "$out" &&
        echo "    (server log kept: $out)"
}
