#!/bin/sh
# gate6-leg.sh (started by gate.sh on FreeBSD or illumos; POSIX sh: a fresh host has no bash; W is
# this script's directory): release-candidate gate 6.
#   FreeBSD  for each build of GATE6_BUILDS: gmake release at 0 warnings, the golden prompt,
#            gmake test (clang, ASan and UBSan). "native" is the host's own CPU; "avx2" is the
#            AVX2 code on an AVX-512 host (MARCH_NATIVE=-march=skylake with
#            TN_CPU_DISABLE=avx512f,avxvnni), which a host without AVX-512 leaves out.
#            gmake test stops at the first failing binary: the FAIL line names it. The
#            binaries it ran and their "N/N tests passed" lines are counted against
#            floors.txt: fewer than the floor is a FAIL.
#   illumos  gmake release: PASS, XFAIL while the build stops at the known error (GATE6_KNOWN, a
#            regex), FAIL for any other error.
# Environment: GATE6_BUILDS (default "native avx2"), GATE6_J (8), GATE6_KNOWN.
# Result lines in $W/gate6.out, logs in $W/logs; ends GATE6-LEG-END.
# Checks of absence are written with grep -c: illumos grep has no -a and no -m.
set -u
W=$(cd "$(dirname "$0")" && pwd)
O=$W/gate6.out; L=$W/logs; mkdir -p "$L" "$W/models"; : > "$O"
say() { echo "$*" >> "$O"; }
floor() { awk -v n="$1" '$1 == n { print $2 }' "$W/floors.txt" 2> /dev/null; }
# shellcheck disable=SC3045  # FreeBSD's and illumos's sh have ulimit -c
ulimit -c 0
J=${GATE6_J:-8}
WRE='^[^ :]+:[0-9]+:[0-9]+: warning:'
KNOWN=${GATE6_KNOWN:-static assertion failed|_Static_assert|sockaddr_storage}
HF=https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main
cd "$W" && find V -depth -delete 2> /dev/null
if ! { tar xf V.tar && tar xf Vx.tar && cd V; }; then say "FAIL untar"; say GATE6-LEG-END; exit 1; fi

if [ "$(uname -s)" = SunOS ]; then
  say "INFO $(uname -sv), $(gcc --version | head -1 | cut -c1-40)"
  t0=$(date +%s)
  gmake release -j"$J" > "$L/release.log" 2>&1; rc=$?
  e=$(grep -E 'error:|Error ' "$L/release.log" | head -1 | cut -c1-200)
  if [ $rc = 0 ]; then say "PASS illumos gmake release: it builds"
  elif [ "$(grep -cE "$KNOWN" "$L/release.log")" != 0 ]; then
    say "XFAIL illumos gmake release (the known error): $e (log $L/release.log)"
  else say "FAIL illumos gmake release: $e (log $L/release.log)"; fi
  say "INFO illumos release $(( $(date +%s) - t0 )) s"
  say GATE6-LEG-END
  exit 0
fi

# FreeBSD. A fresh host has neither gmake nor the models.
if ! command -v gmake > /dev/null 2>&1; then
  # shellcheck disable=SC2024  # the log is ours to write; only pkg needs root
  sudo -n env ASSUME_ALWAYS_YES=yes pkg install -y gmake bash python3 curl > "$L/pkg.log" 2>&1 ||
    say "FAIL setup: pkg install (log $L/pkg.log)"
fi
# Without gmake nothing below can run: one line, not a FAIL for every step.
if ! command -v gmake > /dev/null 2>&1; then
  say "FAIL setup: no gmake on this host (does it resolve names? /etc/resolv.conf)"
  say GATE6-LEG-END
  exit 1
fi
for f in smollm2.gguf:SmolLM2-135M-Instruct-f16.gguf \
         smollm2-q8_0.gguf:SmolLM2-135M-Instruct-Q8_0.gguf; do
  [ -s "$W/models/${f%%:*}" ] || fetch -q -o "$W/models/${f%%:*}" "$HF/${f##*:}" ||
    say "FAIL download ${f%%:*}"
done
mkdir -p models; for f in "$W"/models/*.gguf; do ln -sf "$f" models/; done
say "INFO $(uname -sr), $(clang --version | head -1 | cut -c1-40), $(sysctl -n hw.ncpu) CPUs," \
    "$(sysctl -n hw.model | cut -c1-50)"
for b in ${GATE6_BUILDS:-native avx2}; do
  case $b in
    native) flags=; unset TN_CPU_DISABLE;;
    avx2) flags=MARCH_NATIVE=-march=skylake; TN_CPU_DISABLE=avx512f,avxvnni; export TN_CPU_DISABLE;;
    *) say "FAIL unknown build $b in GATE6_BUILDS"; continue;;
  esac
  gmake clean > /dev/null 2>&1
  t0=$(date +%s)
  # shellcheck disable=SC2086  # flags is one optional make variable
  gmake release CC=clang $flags -j"$J" > "$L/$b-release.log" 2>&1; rc=$?
  w=$(grep -cE "$WRE" "$L/$b-release.log")
  if [ $rc = 0 ] && [ "$w" = 0 ]; then say "PASS FreeBSD $b gmake release (clang): 0 warnings"
  else
    say "FAIL FreeBSD $b gmake release (clang): exit $rc, $w warnings (log $L/$b-release.log)"
  fi
  ./davros --model models/smollm2.gguf --prompt "What is the capital of France?" --max-tokens 16 \
      --temperature 0 --threads 1 --no-update-check > "$L/$b-golden.out" 2> "$L/$b-golden.err"
  simd=$(./davros --version 2>&1 | grep 'SIMD backend' | head -1 | cut -c1-60)
  if [ "$(grep -c Paris "$L/$b-golden.out")" != 0 ]; then say "PASS FreeBSD $b golden Paris ($simd)"
  else say "FAIL FreeBSD $b golden Paris ($simd; log $L/$b-golden.err)"; fi
  say "INFO FreeBSD $b release $(( $(date +%s) - t0 )) s"
  t0=$(date +%s)
  # shellcheck disable=SC2086
  gmake test CC=clang $flags -j"$J" > "$L/$b-test.log" 2>&1; rc=$?
  w=$(grep -cE "$WRE" "$L/$b-test.log")
  n=$(grep -c '^--- build/tests/' "$L/$b-test.log")
  r=$(grep -cE '[0-9]+/[0-9]+ tests passed' "$L/$b-test.log")
  all=$(grep -c 'All tests passed' "$L/$b-test.log")
  fn=$(floor "freebsd-$b-binaries"); fr=$(floor "freebsd-$b-results")
  if [ $rc = 0 ] && [ "$w" = 0 ] && [ "$all" != 0 ] && [ "$n" -ge "${fn:-999999}" ] &&
     [ "$r" -ge "${fr:-999999}" ]; then
    say "PASS FreeBSD $b gmake test (clang): $n binaries run (floor $fn), $r 'N/N tests passed'" \
        "lines (floor $fr), 0 warnings"
  elif [ $rc = 0 ] && [ "$w" = 0 ] && [ "$all" != 0 ]; then
    say "FAIL FreeBSD $b gmake test (clang): $n binaries run and $r 'N/N tests passed' lines:" \
        "under the floors of ${fn:-none} and ${fr:-none} (floors.txt; log $L/$b-test.log)"
  else
    say "FAIL FreeBSD $b gmake test (clang): exit $rc, $w warnings, $n binaries run, stopped at" \
        "$(grep '^--- ' "$L/$b-test.log" | tail -1 | cut -c1-60);" \
        "$(grep 'FAIL:' "$L/$b-test.log" | head -1 | cut -c1-120) (log $L/$b-test.log)"
  fi
  say "INFO FreeBSD $b test $(( $(date +%s) - t0 )) s"
done
say GATE6-LEG-END
