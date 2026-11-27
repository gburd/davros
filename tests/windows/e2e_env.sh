# shellcheck shell=bash
# tests/windows/e2e_env.sh: source this in Git Bash on Windows before running
# the tests/e2e_*.sh scripts against a native (MSVC) davros.exe.
#
# Windows Python writes CRLF to pipes, and the scripts compare $(python3 ...)
# with plain strings: a sitecustomize here makes it write LF. PYTHON3 names
# the interpreter (default: py -3 on PATH).
#
# NB: the checks that stop a server with SIGTERM and expect a graceful drain
# fail under Git Bash, and nothing here can fix them. Git Bash's kill -TERM on
# a native process is TerminateProcess: the server ends at once with exit 143,
# runs no handler, drains nothing and writes no shutdown trace or checkpoint
# (e2e_server_io's SIGTERM, trace-spill and in-flight cases, e2e_kv_disk's
# shutdown checkpoint). davros does drain on Windows: Ctrl-C, Ctrl-Break and
# closing the console stop it as SIGTERM does elsewhere. A script that only
# stops its server at the end (golden_regression, e2e_completions,
# e2e_sampling_api, e2e_utf8, e2e_parallel, e2e_json_mode) passes.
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
