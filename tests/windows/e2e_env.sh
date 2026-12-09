# shellcheck shell=bash
# tests/windows/e2e_env.sh: source this in Git Bash on Windows before running
# the tests/e2e_*.sh scripts against a native (MSVC) davros.exe.
#
# Windows Python writes CRLF to pipes, and the scripts compare $(python3 ...)
# with plain strings: a sitecustomize here makes it write LF. PYTHON3 names
# the interpreter (default: py -3 on PATH).
#
# kill -TERM (or a bare kill) of davros sends it a console Ctrl-Break instead.
# Git Bash's kill -TERM on a native process is TerminateProcess: the server
# ends at once with exit 143, runs no handler, drains nothing and writes no
# shutdown trace or checkpoint. A Windows service manager stops a console
# program with a console control event (NSSM and WinSW: AttachConsole, then
# GenerateConsoleCtrlEvent) and kills it only when that fails, and davros
# drains on Ctrl-C and Ctrl-Break as it drains on SIGTERM elsewhere, so that
# is what the scripts' SIGTERM checks exercise here. Ctrl-Break, because
# Windows turns Ctrl-C off in a process started in a new process group (Git
# starts a background native program so when its shell has job control),
# and Ctrl-Break reaches it either way. Git's
# getprocaddr64.exe (the helper behind its own kill -INT) runs kernel32's
# CtrlRoutine in that one process, so nothing else on the console sees the
# event; Git's kill -INT would then report exit 130 whatever davros
# returned, and the scripts check for exit 0. Every other process and signal
# goes to the real kill.
# Usage: PYTHON3=/c/Python315/python.exe . tests/windows/e2e_env.sh
E2E_WIN_DIR=$(mktemp -d "${TMPDIR:-/tmp}/e2e-win.XXXXXX")
mkdir -p "$E2E_WIN_DIR/bin" "$E2E_WIN_DIR/py"
printf '#!/bin/sh\nexec %s "$@"\n' "${PYTHON3:-py -3}" > "$E2E_WIN_DIR/bin/python3"
chmod +x "$E2E_WIN_DIR/bin/python3"
printf 'import sys\nfor s in (sys.stdout, sys.stderr):\n    s.reconfigure(newline="\\n")\n' \
    > "$E2E_WIN_DIR/py/sitecustomize.py"
PATH="$E2E_WIN_DIR/bin:$PATH"
PYTHONPATH=$(cygpath -w "$E2E_WIN_DIR/py")
PYTHONUTF8=1
export E2E_WIN_DIR PATH PYTHONPATH PYTHONUTF8

# e2e_win_davros <pid>: the Windows pid of davros at <pid> or below it (a
# script may start it under timeout, whose child it is); fails for any other
# process.
e2e_win_davros() {
    local p=$1 e w d pp c
    for _ in 1 2 3; do
        # These files end without a newline: read fails but sets its variable.
        e=; { read -r e < "/proc/$p/exename"; } 2>/dev/null
        [ -n "$e" ] || return 1
        case "${e##*/}" in
            davros | davros.exe) w=; read -r w < "/proc/$p/winpid"; echo "$w"; return ;;
        esac
        c=
        for d in /proc/[0-9]*; do
            pp=; { read -r pp < "$d/ppid"; } 2>/dev/null
            [ "$pp" = "$p" ] && { c=${d#/proc/}; break; }
        done
        [ -n "$c" ] || return 1
        p=$c
    done
    return 1
}

# shortcut: x64 Git's helper only; Windows ARM64 needs getprocaddrarm64.exe,
# pick by the target's machine type when these run on wina.
kill() {
    case "${1:-}" in
        -TERM | -15) shift ;;
        -*) command kill "$@"; return ;;
    esac
    local p w rc=0
    for p in "$@"; do
        if w=$(e2e_win_davros "$p"); then
            /usr/libexec/getprocaddr64.exe CtrlRoutine 1 "$w" || rc=1   # CTRL_BREAK_EVENT
        else
            command kill -TERM "$p" || rc=1
        fi
    done
    return $rc
}
export -f e2e_win_davros kill
