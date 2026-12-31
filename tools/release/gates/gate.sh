#!/bin/bash
# gate.sh <gate> <commit> <ssh destination>: run one release-candidate gate's leg on a host and
# fetch its result (docs/RELEASING.md, "Running the gates"). Gates 1, 2, 3, 4, 6, 7 and 8; the
# Windows gates have their own drivers (gate5.sh, gate5b.sh).
#
# The tree a gate tests is `git archive` of the commit and of its libxtc (third_party/libxtc
# must be initialised and hold the commit's libxtc), never a worktree's files. The driver copies
# the tree, rlib.sh and gate<N>-leg.sh to <ssh destination>:$GATE_DIR, starts the leg detached,
# polls its result file for GATE<N>-LEG-END (once a minute; every five while the leg says it is
# timing) and fetches the result and the logs. It launches, leases and tears down nothing: the
# host is the caller's.
#
# Result: $GATE_OUT/gate<N>-<sha>.out, one PASS / FAIL / XFAIL / SKIP / INFO line a step, a WALL
# line, then GATE<N>-END. SKIP means the step did not run: it is not a pass. Evidence (the
# leg's logs) in $GATE_OUT/gate<N>-<sha>/. Run it detached; a gate takes up to four hours:
#   setsid nohup bash tools/release/gates/gate.sh 1 <commit> user@host > /dev/null 2>&1 &
# Environment:
#   GATE_OUT       where results go (default ./gate-logs)
#   GATE_DIR       the leg's directory on the host (default gate<N>-<sha> under the login
#                  directory); the leg keeps its models in $GATE_DIR/models between runs
#   GATE_MODELS    a local directory copied into $GATE_DIR/models first: files the host cannot
#                  download (each leg's header lists what it wants)
#   GATE_FILES     more local files for $GATE_DIR (gate 7 and 8's gate-env.sh)
#   GATE_ENV       NAME=value words handed to the leg (each leg's header lists its own)
#   GATE_SSH_OPTS  more ssh and scp options (-i <key>, -o UserKnownHostsFile=<file>)
#   GATE_MIN       minutes to wait for the leg (default 420)
# SC2029: the remote commands are meant to expand here. SC2015: `a && b || say FAIL` chains,
# where say cannot fail.
# shellcheck disable=SC2029,SC2015
set -u
N=${1:?usage: gate.sh <1|2|3|4|6|7|8> <commit> <ssh destination>}
C=${2:?commit}; H=${3:?ssh destination}
G=$(cd "$(dirname "$0")" && pwd)
[ -f "$G/gate$N-leg.sh" ] || { echo "gate.sh: no gate$N-leg.sh" >&2; exit 2; }
TOP=$(git -C "$G" rev-parse --show-toplevel) || exit 2
SHA=$(git -C "$TOP" rev-parse --short=9 "$C^{commit}") ||
  { echo "gate.sh: no such commit: $C" >&2; exit 2; }
EV=${GATE_OUT:-$PWD/gate-logs}/gate$N-$SHA; OUT=$EV.out
mkdir -p "$EV" || exit 2
RD=${GATE_DIR:-gate$N-$SHA}; MIN=${GATE_MIN:-420}
# shellcheck disable=SC2206  # GATE_SSH_OPTS is a list of options
SO=(-o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 ${GATE_SSH_OPTS:-})
rs() { ssh "${SO[@]}" "$H" "$@"; }
say() { echo "$*" >> "$OUT"; }
T0=$(date +%s)
echo "gate $N of $SHA on $H, started $(date -u +%FT%TZ) (evidence $EV)" > "$OUT"
end() {
  say "WALL $(( $(date +%s) - T0 )) s (ended $(date -u +%FT%TZ))"
  say "GATE$N-END"
  exit "$1"
}
# The trees, not the commits: an archive of a commit starts with a pax global header, which
# illumos tar does not read.
x=$(git -C "$TOP" rev-parse "$SHA:third_party/libxtc") &&
  git -C "$TOP" archive --prefix=V/ "$SHA^{tree}" > "$EV/V.tar" &&
  git -C "$TOP/third_party/libxtc" archive --prefix=V/third_party/libxtc/ "$x^{tree}" \
      > "$EV/Vx.tar" || { say "FAIL git archive of $SHA and its libxtc"; end 1; }
ship=("$EV/V.tar" "$EV/Vx.tar" "$G/rlib.sh" "$G/floors.txt" "$G/gate$N-leg.sh")
case $N in
  1) ship+=("$G/matrix.sh");;
  2) # Packaging builds from a clone: the commit, the release tags and its libxtc as bundles.
    git -C "$TOP" update-ref refs/gate2/commit "$SHA" &&
      git -C "$TOP" for-each-ref --format='%(refname)' --merged "$SHA" 'refs/tags/v[0-9]*' |
        git -C "$TOP" bundle create "$EV/g2.bundle" refs/gate2/commit --stdin &&
      git -C "$TOP/third_party/libxtc" update-ref refs/gate2/xtc "$x" &&
      git -C "$TOP/third_party/libxtc" bundle create "$EV/g2x.bundle" refs/gate2/xtc ||
      say "FAIL git bundle of $SHA"
    git -C "$TOP" update-ref -d refs/gate2/commit
    git -C "$TOP/third_party/libxtc" update-ref -d refs/gate2/xtc
    ship+=("$EV/g2.bundle" "$EV/g2x.bundle");;
  3) ship+=("$G/cuda-leg.sh");;
  7) ship+=("$G/cuda-leg.sh" "$G/greedy.sh" "$G/greedy.py" "$G/greedy-models.txt");;
esac
# shellcheck disable=SC2206  # GATE_FILES is a list of files
ship+=(${GATE_FILES:-})
rs "mkdir -p $RD/models" || { say "FAIL $H: no ssh"; end 1; }
ARD=$(rs "cd $RD && pwd") || { say "FAIL $H: no $RD"; end 1; }
scp -q "${SO[@]}" "${ship[@]}" "$H:$RD/" || { say "FAIL $H: copy of the tree and the leg"; end 1; }
if [ -n "${GATE_MODELS:-}" ]; then
  tar chf - -C "$GATE_MODELS" . | rs "tar xf - -C $RD/models" || say "FAIL $H: copy of $GATE_MODELS"
fi
# A leg is a bash script, or a sh script where a fresh host has no bash (gate 6). FreeBSD has
# no setsid (daemon(8) there); illumos has neither.
ge="GATE_COMMIT=$SHA ${GATE_ENV:-}"
sh="bash"; [ "$(head -n 1 "$G/gate$N-leg.sh")" = "#!/bin/sh" ] && sh="sh"
rs "cd $RD && rm -f gate$N.out
    if command -v setsid > /dev/null 2>&1; then
      setsid nohup env $ge $sh ./gate$N-leg.sh > gate$N-leg.log 2>&1 < /dev/null &
    elif command -v daemon > /dev/null 2>&1; then
      daemon -f -o gate$N-leg.log env $ge $sh ./gate$N-leg.sh
    else (nohup env $ge $sh ./gate$N-leg.sh > gate$N-leg.log 2>&1 < /dev/null &); fi" ||
  { say "FAIL $H: the leg did not start"; end 1; }
echo "$(date -u +%T) leg started in $H:$ARD"
# A login is work on the host, so a timed part (rlib.sh's timing) gets few of them.
nap=60; SECONDS=0
while [ "$SECONDS" -lt $((MIN * 60)) ]; do
  sleep "$nap"
  case $(rs "grep GATE$N-LEG-END $RD/gate$N.out || tail -n 1 $RD/gate$N.out" 2> /dev/null) in
    *"GATE$N-LEG-END"*) break;;
    "") ;;   # no answer: as before
    "INFO timing"*) nap=300;;
    *) nap=60;;
  esac
done
rs "cat $RD/gate$N.out" > "$EV/leg.out"
rs "cd $RD && tar cf - logs gate$N-leg.log" | tar xf - -C "$EV"
if grep -q "^GATE$N-LEG-END" "$EV/leg.out"; then
  grep -v "^GATE$N-LEG-END" "$EV/leg.out" | sed "s|$ARD/logs|$EV/logs|g" >> "$OUT"
else
  say "FAIL gate $N: the leg did not finish in $MIN min (its log: $EV/gate$N-leg.log)"
fi
# Gate 2's AVX-only half (gate2-avx.sh) needs the two tarballs here.
if [ "$N" = 2 ]; then
  rs "cd $RD/out && tar cf - ./*-linux-gnu.tar.gz ./*-linux-musl.tar.gz SHA256SUMS" |
    tar xf - -C "$EV" || say "FAIL fetch of the release tarballs"
fi
end 0
