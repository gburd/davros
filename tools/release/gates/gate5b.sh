#!/bin/bash
# gate5b.sh <commit> <Administrator@host>: release-candidate gate 5b on a Windows Server 2022
# builder (gate5b/userdata.ps1 is its user data: OpenSSH with PowerShell as the shell, a
# shutdown after 6 h). It installs Visual Studio 2022 Build Tools with clang-cl
# (gate5b/setup.ps1), then runs gate5b/run5b.bat: fresh MSVC and clang-cl builds with tests at 0
# warnings, ctest twice in each build directory, the golden prompt with each. It has no GPU
# and no NPU: a pass here does not stand in for gate 5. Like gate.sh it launches, leases and
# tears down nothing.
#
# Verdicts are read against the builder's known baseline (gate5b/classify.py: XFAIL lines name
# their row). The first run stands; the gate reruns nothing.
# Result: $GATE_OUT/gate5b-<sha>.out, ending GATE5b-END; evidence in $GATE_OUT/gate5b-<sha>/.
#   setsid nohup bash tools/release/gates/gate5b.sh <commit> Administrator@host > /dev/null 2>&1 &
# Environment:
#   GATE5B_MODELS  a directory with smollm2.gguf (SmolLM2-135M F16) and smollm2-q8_0.gguf: the
#                  golden prompt's model, and the two that ctest's tests read from the tree's
#                  models directory (without them test_server_procs skips its model checks)
#   GATE_OUT, GATE_SSH_OPTS, GATE_MIN (default 90): as gate.sh
# SC2029: the remote commands are meant to expand here. SC2016: PowerShell's own $ in printf.
# SC2015: `a && b || say FAIL` chains, where say cannot fail.
# shellcheck disable=SC2029,SC2016,SC2015
set -u
C=${1:?usage: gate5b.sh <commit> <Administrator@host>}; H=${2:?ssh destination}
G=$(cd "$(dirname "$0")" && pwd); B=$G/gate5b
TOP=$(git -C "$G" rev-parse --show-toplevel) || exit 2
SHA=$(git -C "$TOP" rev-parse --short=9 "$C^{commit}") ||
  { echo "gate5b.sh: no such commit: $C" >&2; exit 2; }
MD=${GATE5B_MODELS:?the directory with smollm2.gguf and smollm2-q8_0.gguf}
EV=${GATE_OUT:-$PWD/gate-logs}/gate5b-$SHA; OUT=$EV.out; S=$EV/ship
mkdir -p "$S" "$EV/winlogs" || exit 2
W='C:\w'
# shellcheck disable=SC2206  # GATE_SSH_OPTS is a list of options
WO=(-o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 -o RequestTTY=no
    ${GATE_SSH_OPTS:-})
ws() { timeout "${WS_T:-90}" ssh -T "${WO[@]}" "$H" "$@"; }
wput() { local n=$#; local dst=${!n}; set -- "${@:1:$((n - 1))}"
         timeout 1200 scp -q "${WO[@]}" "$@" "$H:$dst"; }
say() { echo "$*" >> "$OUT"; }
T0=$(date +%s)
echo "gate 5b of $SHA on $H, started $(date -u +%FT%TZ) (evidence $EV)" > "$OUT"
end() {
  say "WALL $(( $(date +%s) - T0 )) s (ended $(date -u +%FT%TZ))"
  say "GATE5b-END"
  exit "$1"
}
# detached <name> <command line>: start it on the builder outside the ssh session.
detached() {
  printf '$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=%s; CurrentDirectory="%s"}\r\n"started pid=$($r.ProcessId) rc=$($r.ReturnValue)"\r\n' \
    "'$2'" "$W" > "$S/bg-$1.ps1"
  wput "$S/bg-$1.ps1" C:/w/ && ws "powershell -NoProfile -ExecutionPolicy Bypass -File $W\\bg-$1.ps1"
}
# The commit's tree as Windows gets it: symlinks followed (Windows tar cannot make them) and
# without what no Windows build reads.
x=$(git -C "$TOP" rev-parse "$SHA:third_party/libxtc") && t=$(mktemp -d) &&
  git -C "$TOP" archive --prefix=V/ "$SHA^{tree}" | tar xf - -C "$t" &&
  git -C "$TOP/third_party/libxtc" archive --prefix=V/third_party/libxtc/ "$x^{tree}" |
    tar xf - -C "$t" &&
  tar -chf "$S/src.tar" -C "$t/V" --exclude=./benchmark_results --exclude=./webui \
      --exclude='./docs/[!t]*' --exclude=./third_party/libxtc/bench \
      --exclude=./third_party/libxtc/docs --exclude=./third_party/libxtc/examples \
      --exclude=./third_party/libxtc/debian . || { say "FAIL 5b: src.tar of $SHA"; end 1; }
find "$t" -depth -delete
for m in smollm2.gguf smollm2-q8_0.gguf; do
  [ -s "$MD/$m" ] || { say "FAIL 5b: no $MD/$m"; end 1; }
done

# ---- the toolchain ----
t0=$(date +%s)
ws "New-Item -ItemType Directory -Force -Path $W\\models | Out-Null" || { say "FAIL 5b: no ssh"; end 1; }
wput "$B/setup.ps1" C:/w/ &&
  detached setup "powershell -NoProfile -ExecutionPolicy Bypass -File $W\\setup.ps1" ||
  { say "FAIL 5b: setup.ps1 did not start"; end 1; }
ok=0
for _ in $(seq 1 90); do
  sleep 20
  [ "$(ws "Select-String -Path $W\\setup.log -Pattern SETUP_DONE -Quiet" 2> /dev/null |
       tr -d '\r')" = True ] && { ok=1; break; }
done
ws "Select-String -Path $W\\setup.log -Pattern 'exit code|^(vcvars64|cmake|ninja|clang-cl|tar): ' | ForEach-Object { \$_.Line }" |
  tr -d '\r' > "$EV/setup-check.txt"
if [ $ok = 1 ] && [ "$(grep -c ': True$' "$EV/setup-check.txt")" = 5 ]; then
  say "PASS 5b setup: VS 2022 Build Tools, CMake, Ninja, clang-cl and tar present ($(( $(date +%s) - t0 )) s)"
else
  say "FAIL 5b setup: $(paste -sd';' "$EV/setup-check.txt" | cut -c1-200) (after $(( $(date +%s) - t0 )) s)"
  end 1
fi

# ---- the run ----
for f in build.bat ctest.bat golden.bat untar.bat run5b.bat; do
  sed 's/\r$//; s/$/\r/' "$B/$f" > "$S/$f"
done
printf '@echo off\r\ndel /q %s\\gate5b.out 2>nul\r\ncall %s\\run5b.bat > %s\\gate5b.tmp 2>&1\r\necho DONE rc=%%errorlevel%% >> %s\\gate5b.tmp\r\nmove /y %s\\gate5b.tmp %s\\gate5b.out >nul\r\n' \
  "$W" "$W" "$W" "$W" "$W" "$W" > "$S/bg-gate5b.bat"
wput "$S/src.tar" "$S"/*.bat C:/w/ && wput "$MD/smollm2.gguf" "$MD/smollm2-q8_0.gguf" C:/w/models/ ||
  { say "FAIL 5b: copy of the tree, the batch files or the models"; end 1; }
t0=$(date +%s)
detached run "cmd.exe /c $W\\bg-gate5b.bat" || { say "FAIL 5b: run5b.bat did not start"; end 1; }
echo "$(date -u +%T) run5b.bat started"
for _ in $(seq 1 "${GATE_MIN:-90}"); do
  sleep 60
  timeout 120 scp -q "${WO[@]}" "$H:C:/w/gate5b.out" "$EV/win-gate5b.out" 2> /dev/null &&
    grep -q '^DONE rc=' "$EV/win-gate5b.out" && break
done
if ! grep -q '^DONE rc=' "$EV/win-gate5b.out" 2> /dev/null; then
  say "FAIL 5b: run5b.bat did not finish in ${GATE_MIN:-90} min ($W\\gate5b.tmp on the builder)"
  end 1
fi
timeout 300 scp -q "${WO[@]}" "$H:C:/w/gate5b-logs.tar" "$EV/" &&
  tar xf "$EV/gate5b-logs.tar" -C "$EV/winlogs"
tr -d '\r' < "$EV/win-gate5b.out" > "$EV/win-gate5b.txt"
python3 "$B/classify.py" "$EV/win-gate5b.txt" "$EV/winlogs" >> "$OUT"
say "INFO 5b run5b.bat's own output, as it came (the first and only run): $EV/win-gate5b.txt"
say "INFO 5b builds, ctest x2 and golden $(( $(date +%s) - t0 )) s"
end 0
