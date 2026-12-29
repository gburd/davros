#!/bin/bash
# gate5.sh <commit> <user@windows host> <user@linux host>: release-candidate gate 5 on a Windows
# 11 host with MSVC and clang-cl, an Intel Arc GPU and NPU, the OpenVINO runtime, Git for
# Windows and Python (ssh with PowerShell as the shell). gate5/gate5.bat runs there: the plain
# builds (MSVC, clang-cl) with tests, ctest and the golden prompt; the module builds with
# -DDAVROS_VULKAN=ON and the OpenVINO module; test_vk_ops and test_vk_model on the Arc; the
# OpenVINO module's tests; the e2e scripts under Git Bash on the CPU, the Arc and the NPU.
# The Windows host has no glslc and no Vulkan SDK: the Linux host (glslc and the Vulkan headers
# installed) compiles the commit's shaders and packs the headers first. Like gate.sh this
# launches, leases and tears down nothing; make sure the Windows host does not sleep.
#
# Result: $GATE_OUT/gate5-<sha>.out, ending GATE5-END; evidence in $GATE_OUT/gate5-<sha>/.
#   setsid nohup bash tools/release/gates/gate5.sh <commit> me@win me@linux > /dev/null 2>&1 &
# Environment:
#   GATE5_DIR       the gate's directory on the Windows host, as Windows writes it
#                   (default C:\gate5); it and its models\ keep their files between runs
#   GATE5_OPENVINO  the OpenVINO toolkit's runtime directory there (required)
#   GATE5_PYTHON    python.exe there (required); GATE5_BASH (default Git for Windows' bash.exe)
#   GATE5_MODELS    a local directory with smollm2.gguf, smollm2-q8_0.gguf and mla-tiny.gguf
#   GATE5_VK        the Linux host's make variables for its Vulkan toolchain (GLSLC=,
#                   VK_HEADERS=<prefix>); default: /usr
#   GATE_NPU        0 leaves the NPU's serving check out; E2E_PORT (8982)
#   GATE_OUT, GATE_SSH_OPTS, GATE_MIN (default 240): as gate.sh
# SC2029: the remote commands are meant to expand here. SC2016: PowerShell's own $ in printf.
# SC2015: `a && b || say FAIL` chains, where say cannot fail. SC1003: tr's backslash.
# shellcheck disable=SC2029,SC2016,SC2015,SC1003
set -u
C=${1:?usage: gate5.sh <commit> <user@windows host> <user@linux host>}
WH=${2:?the Windows host}; LH=${3:?the Linux host}
G=$(cd "$(dirname "$0")" && pwd); B=$G/gate5
TOP=$(git -C "$G" rev-parse --show-toplevel) || exit 2
SHA=$(git -C "$TOP" rev-parse --short=9 "$C^{commit}") ||
  { echo "gate5.sh: no such commit: $C" >&2; exit 2; }
D=${GATE5_DIR:-C:\\gate5}; OVR=${GATE5_OPENVINO:?the OpenVINO runtime directory on the host}
PYW=${GATE5_PYTHON:?python.exe on the host}
BASHW=${GATE5_BASH:-C:\\Program Files\\Git\\bin\\bash.exe}
MD=${GATE5_MODELS:?the directory with smollm2.gguf, smollm2-q8_0.gguf and mla-tiny.gguf}
EV=${GATE_OUT:-$PWD/gate-logs}/gate5-$SHA; OUT=$EV.out; S=$EV/ship
mkdir -p "$S" "$EV/e2elogs" || exit 2
# shellcheck disable=SC2206  # GATE_SSH_OPTS is a list of options
O=(-o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 ${GATE_SSH_OPTS:-})
WO=("${O[@]}" -o RemoteCommand=none -o RequestTTY=no)
fwd() { printf '%s' "$1" | tr '\\' '/'; }                       # C:\a\b -> C:/a/b
msys() { fwd "$1" | sed 's|^\([A-Za-z]\):|/\L\1|'; }            # C:\a\b -> /c/a/b
DS=$(fwd "$D")                                                  # scp's form of the directory
say() { echo "$*" >> "$OUT"; }
T0=$(date +%s)
echo "gate 5 of $SHA on $WH, started $(date -u +%FT%TZ) (evidence $EV)" > "$OUT"
end() {
  say "WALL $(( $(date +%s) - T0 )) s (ended $(date -u +%FT%TZ))"
  say "GATE5-END"
  exit "$1"
}

# ---- the commit's tree for Windows: symlinks followed, without what no Windows build reads ----
x=$(git -C "$TOP" rev-parse "$SHA:third_party/libxtc") && t=$(mktemp -d) &&
  git -C "$TOP" archive --prefix=V/ "$SHA^{tree}" > "$EV/V.tar" && tar xf "$EV/V.tar" -C "$t" &&
  git -C "$TOP/third_party/libxtc" archive --prefix=V/third_party/libxtc/ "$x^{tree}" |
    tar xf - -C "$t" &&
  tar -chf "$S/src.tar" -C "$t/V" --exclude=./benchmark_results --exclude=./webui \
      --exclude='./docs/[!t]*' --exclude=./third_party/libxtc/bench \
      --exclude=./third_party/libxtc/docs --exclude=./third_party/libxtc/examples \
      --exclude=./third_party/libxtc/debian . || { say "FAIL src.tar of $SHA"; end 1; }
find "$t" -depth -delete
nl=$(tar tvf "$S/src.tar" | grep -c '^l')
say "$([ "$nl" = 0 ] && echo PASS || echo FAIL) src.tar: $(tar tf "$S/src.tar" | wc -l) entries," \
    "$(( $(stat -c %s "$S/src.tar") / 1000000 )) MB, $nl symlinks"

# ---- the commit's embedded shaders and the Vulkan headers, from the Linux host ----
AD=gate5-$SHA
# shellcheck disable=SC2086  # GATE5_VK is a list of make variables
if ssh "${O[@]}" "$LH" "mkdir -p $AD && cd $AD && find V -depth -delete 2> /dev/null; true" &&
   scp -q "${O[@]}" "$EV/V.tar" "$LH:$AD/" &&
   ssh "${O[@]}" "$LH" "cd $AD && tar xf V.tar && cd V &&
       make build/gpu/vk_shaders.c VULKAN=1 ${GATE5_VK:-} -j4 > ../shaders.log 2>&1 &&
       h=\$(printf '%s\n' ${GATE5_VK:-} | sed -n 's/^VK_HEADERS=//p'); h=\${h:-/usr} &&
       tar -chf ../vkh.tar -C \$h include/vulkan include/vk_video" &&
   scp -q "${O[@]}" "$LH:$AD/V/build/gpu/vk_shaders.c" "$LH:$AD/V/build/gpu/gpu/vk_shaders.h" \
       "$LH:$AD/vkh.tar" "$S/"; then
  say "PASS shaders: vk_shaders.c $(( $(stat -c %s "$S/vk_shaders.c") / 1000 )) kB," \
      "$(grep -c '\[\] *=' "$S/vk_shaders.c") SPIR-V arrays, vkh.tar" \
      "$(( $(stat -c %s "$S/vkh.tar") / 1000 )) kB"
else
  say "FAIL shaders on $LH ($AD/shaders.log there)"
fi
ssh "${O[@]}" "$LH" "cd $AD && find V -depth -delete 2> /dev/null; rm -f V.tar"

# ---- what the Windows host gets ----
for f in "$B"/*.bat; do sed 's/\r$//; s/$/\r/' "$f" > "$S/$(basename "$f")"; done
cp "$B/e2e.sh" "$G/rlib.sh" "$B"/*.ps1 "$S/"
printf 'set GATE5_DIR=%s\r\nset GATE5_DIR_FWD=%s\r\nset GATE5_DIR_SH=%s\r\nset GATE5_OPENVINO=%s\r\nset GATE5_OPENVINO_FWD=%s\r\nset GATE5_PYTHON=%s\r\nset GATE5_BASH=%s\r\n' \
  "$D" "$DS" "$(msys "$D")" "$OVR" "$(fwd "$OVR")" "$PYW" "$BASHW" > "$S/gate5-env.bat"
echo "export E2E_PORT=${E2E_PORT:-8982} GATE_NPU=${GATE_NPU:-1} GATE5_PYTHON_SH='$(msys "$PYW")'" \
     "GATE5_OPENVINO_SH='$(msys "$OVR")'" > "$S/gate-env.sh"
for m in smollm2.gguf smollm2-q8_0.gguf mla-tiny.gguf; do
  [ -s "$MD/$m" ] || say "FAIL setup: no $MD/$m"
done
printf '@echo off\r\ndel /q %s\\gate5.out 2>nul\r\ncall %s\\gate5.bat > %s\\gate5.tmp 2>&1\r\necho DONE rc=%%errorlevel%% >> %s\\gate5.tmp\r\nmove /y %s\\gate5.tmp %s\\gate5.out >nul\r\n' \
  "$D" "$D" "$D" "$D" "$D" "$D" > "$S/bg-gate5.bat"
printf '$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine="cmd.exe /c %s\\bg-gate5.bat"; CurrentDirectory="%s"}\r\n"started pid=$($r.ProcessId) rc=$($r.ReturnValue)"\r\n' \
  "$D" "$D" > "$S/bg-gate5.ps1"
bad=$(for f in "$S"/*.bat; do [ "$(grep -c $'\r$' "$f")" = "$(wc -l < "$f")" ] || basename "$f"; done)
say "$([ -z "$bad" ] && echo PASS || echo FAIL) files for the host: $(find "$S" -type f | wc -l)" \
    "files, the batch files CRLF${bad:+ except $bad}"

# ---- the run ----
timeout 60 ssh -T "${WO[@]}" "$WH" \
    "New-Item -ItemType Directory -Force -Path '$D\\models' | Out-Null" ||
  { say "SKIP gate 5: NOT RUN: $WH does not answer; no build, ctest or device leg ran"; end 1; }
ok=0
for _ in 1 2 3 4 5; do
  if timeout 1800 scp -q -C "${WO[@]}" "$S"/* "$WH:$DS/" &&
     timeout 1800 scp -q "${WO[@]}" "$MD/smollm2.gguf" "$MD/smollm2-q8_0.gguf" \
         "$MD/mla-tiny.gguf" "$WH:$DS/models/" &&
     timeout 60 ssh -T "${WO[@]}" "$WH" \
         "powershell -NoProfile -ExecutionPolicy Bypass -File $D\\bg-gate5.ps1"; then ok=1; break; fi
  sleep 20
done
[ $ok = 1 ] || { say "FAIL $WH: copy or start of gate5.bat"; end 1; }
echo "$(date -u +%T) gate5.bat started"
lim=$(( $(date +%s) + ${GATE_MIN:-240} * 60 ))
while [ "$(date +%s)" -lt "$lim" ]; do
  sleep 60
  timeout 120 scp -q "${WO[@]}" "$WH:$DS/gate5.out" "$EV/win-gate5.out" 2> /dev/null &&
    grep -q '^DONE rc=' "$EV/win-gate5.out" && break
  timeout 120 scp -q "${WO[@]}" "$WH:$DS/gate5.tmp" "$EV/win-gate5.partial" 2> /dev/null
done
V='^(PASS|FAIL|SKIP|INFO|XFAIL)( |$)|^  '
if grep -q '^DONE rc=' "$EV/win-gate5.out" 2> /dev/null; then
  tr -d '\r' < "$EV/win-gate5.out" | grep -E "$V" >> "$OUT"
  grep -q '^DONE rc=0' "$EV/win-gate5.out" ||
    say "FAIL gate5.bat ended $(grep '^DONE' "$EV/win-gate5.out" | tr -d '\r')"
else
  if [ -s "$EV/win-gate5.partial" ]; then
    say "INFO gate5.bat did not finish; its lines when last read:"
    tr -d '\r' < "$EV/win-gate5.partial" | grep -E "$V" >> "$OUT"
  fi
  say "FAIL $WH: gate5.bat did not finish in ${GATE_MIN:-240} min ($D\\gate5.tmp there)"
fi
timeout 300 scp -q "${WO[@]}" "$WH:$DS/*.log" "$EV/" 2> /dev/null
timeout 300 scp -q "${WO[@]}" "$WH:$DS/e2elogs/*" "$WH:$DS/golden-*" "$EV/e2elogs/" 2> /dev/null
end 0
