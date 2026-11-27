# shellcheck shell=bash
# tests/windows/e2e_env.sh: source this in Git Bash on Windows before running
# the tests/e2e_*.sh scripts against a native (MSVC) davros.exe. It handles
# three differences of the platform, not of davros:
#   - python3: Windows Python writes CRLF to pipes, and the scripts compare
#     $(python3 ...) with plain strings; a sitecustomize makes it write LF.
#     PYTHON3 names the interpreter (default: py -3 on PATH).
#   - kill -TERM: Git Bash ends a native process with TerminateProcess (exit
#     143, no handler runs). Here it sends the console Ctrl-C that davros
#     drains on, as it drains on SIGTERM elsewhere (kill -INT does that).
#   - wait <pid>: Git Bash reports 130 for a process that saw a console
#     event; here wait returns the exit code Windows recorded.
# Usage: PYTHON3=/c/Python315/python.exe . tests/windows/e2e_env.sh
E2E_WIN_DIR=$(mktemp -d "${TMPDIR:-/tmp}/e2e-win.XXXXXX")
E2E_WIN_TOOLS=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
mkdir -p "$E2E_WIN_DIR/bin" "$E2E_WIN_DIR/py"
printf '#!/bin/sh\nexec %s "$@"\n' "${PYTHON3:-py -3}" > "$E2E_WIN_DIR/bin/python3"
chmod +x "$E2E_WIN_DIR/bin/python3"
printf 'import sys\nfor s in (sys.stdout, sys.stderr):\n    s.reconfigure(newline="\\n")\n' \
    > "$E2E_WIN_DIR/py/sitecustomize.py"
PATH="$E2E_WIN_DIR/bin:$PATH"
PYTHONPATH=$(cygpath -w "$E2E_WIN_DIR/py")
PYTHONUTF8=1
export E2E_WIN_DIR E2E_WIN_TOOLS PATH PYTHONPATH PYTHONUTF8

kill() {
    if [ "${1:-}" != "-TERM" ] && [ "${1:-}" != "-15" ]; then command kill "$@"; return; fi
    shift
    local p w rc=0
    for p in "$@"; do
        w=$(cat "/proc/$p/winpid" 2>/dev/null) || { command kill -TERM "$p" || rc=1; continue; }
        python3 "$(cygpath -w "$E2E_WIN_TOOLS/native_wait.py")" "$w" "$(cygpath -w "$E2E_WIN_DIR/$p.rc")" &
        for _ in $(seq 1 100); do [ -e "$E2E_WIN_DIR/$p.rc.ready" ] && break; sleep 0.05; done
        command kill -INT "$p" || rc=1
    done
    return $rc
}

wait() {
    if [ $# -ne 1 ] || [ ! -e "$E2E_WIN_DIR/$1.rc.ready" ]; then builtin wait "$@"; return; fi
    local p=$1 rc
    builtin wait "$p"; rc=$?
    for _ in $(seq 1 200); do [ -s "$E2E_WIN_DIR/$p.rc" ] && break; sleep 0.05; done
    [ -s "$E2E_WIN_DIR/$p.rc" ] && rc=$(tr -d '\r\n' < "$E2E_WIN_DIR/$p.rc")
    command rm -f "$E2E_WIN_DIR/$p.rc" "$E2E_WIN_DIR/$p.rc.ready"
    return "$rc"
}
export -f kill wait
