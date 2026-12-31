#!/bin/bash
# gate2-leg.sh (started by gate.sh on an x86-64 Linux host with podman; W is this script's
# directory; $W/g2.bundle = the commit and the v[0-9]* tags, $W/g2x.bundle = its libxtc):
# release-candidate gate 2, as docs/RELEASING.md's step 2.
#   build   tools/release/build-all.sh, one format a run as the release workflow does (gnu musl
#           deb rpm apk arch brew), so one failing format does not hide the next; the source
#           tarball of each run must be the same bytes
#   check   tools/release/check-all.sh on the directory with SmolLM2-135M F16 (the golden
#           prompt), Q8_0 and Q4_K_M and GPT-OSS-20B MXFP4: every artefact in a fresh container,
#           and the dist leg (row 4-59: the glibc tarball's binary against a `make release`
#           build, same greedy text, decode rate within DIST_MIN_RATIO) on the four models
# Environment: GATE2_TAG, the tag a commit with no release tag of its own gets in the leg's
# clone only (default v0.0.0-rc0; nothing is tagged anywhere else).
# Result lines in $W/gate2.out, logs in $W/logs; ends GATE2-LEG-END.
set -u
W=$(cd "$(dirname "$0")" && pwd)
O=$W/gate2.out; L=$W/logs; mkdir -p "$L" "$W/models"; : > "$O"
. "$W/rlib.sh"
ulimit -c 0
M=$W/models; OUTD=$W/out

# ---- setup ----
t0=$(date +%s)
sudo -n cloud-init status --wait > /dev/null 2>&1
while sudo -n fuser /var/lib/dpkg/lock-frontend > /dev/null 2>&1; do sleep 10; done
{ sudo -n env DEBIAN_FRONTEND=noninteractive apt-get update -q
  sudo -n env DEBIAN_FRONTEND=noninteractive apt-get install -y -q podman uidmap git xz-utils curl
} > "$L/apt.log" 2>&1
podman --version > /dev/null 2>&1 || say "FAIL setup: no podman (log $L/apt.log)"
B=$HF/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main
get smollm2.gguf $B/SmolLM2-135M-Instruct-f16.gguf
get smollm2-q8_0.gguf $B/SmolLM2-135M-Instruct-Q8_0.gguf
get smollm2-q4_k_m.gguf $B/SmolLM2-135M-Instruct-Q4_K_M.gguf
get gpt-oss-20b-MXFP4.gguf $HF/ggml-org/gpt-oss-20b-GGUF/resolve/main/gpt-oss-20b-MXFP4.gguf
cd "$W" && find G -depth -delete 2> /dev/null
git init -q G && cd G &&
  git fetch -q ../g2.bundle 'refs/gate2/commit:refs/heads/gate2' 'refs/tags/*:refs/tags/*' &&
  git checkout -q --detach gate2 &&
  git init -q third_party/libxtc &&
  git -C third_party/libxtc fetch -q ../../../g2x.bundle refs/gate2/xtc &&
  git -C third_party/libxtc checkout -q --detach FETCH_HEAD ||
  { say "FAIL setup: checkout from the bundles"; say GATE2-LEG-END; exit 1; }
SHA=$(git rev-parse HEAD)
# A release candidate is a tagged commit (v0.3.0-rc1). A commit with no tag of its own gets one here, in this
# clone only (GATE2_TAG): build-pkg.sh's rpm, apk and Arch versions are written for a tag's
# "<base>-<pre>", and git describe's "<tag>-<n>-g<sha>" of an untagged commit fails all three.
if ! git describe --tags --exact-match --match 'v[0-9]*' HEAD > /dev/null 2>&1; then
  git tag "${GATE2_TAG:-v0.0.0-rc0}" HEAD
  say "INFO $(git rev-parse --short=9 HEAD) has no release tag: tagged ${GATE2_TAG:-v0.0.0-rc0} in the gate's clone"
fi
say "INFO host $(nproc) vCPU, $(podman --version), commit $(git describe --tags --match 'v[0-9]*' \
    --abbrev=12 --always), libxtc $(git -C third_party/libxtc rev-parse --short HEAD)"
say "INFO setup $(( $(date +%s) - t0 )) s"

# ---- build-all.sh, a format a run ----
mkdir -p "$OUTD"; : > "$L/tarball-sums.txt"
for f in gnu musl deb rpm apk arch brew; do
  t0=$(date +%s)
  if sh tools/release/build-all.sh -f $f "$SHA" "$OUTD" > "$L/build-all-$f.out" 2>&1; then
    say "PASS build-all.sh -f $f ($(( $(date +%s) - t0 )) s)"
  else
    say "FAIL build-all.sh -f $f (log $L/build-all-$f.out and $L/build-$f.log)"
  fi
  sha256sum "$OUTD"/davros-*.tar.xz | cut -d' ' -f1 >> "$L/tarball-sums.txt"
done
n=$(sort -u "$L/tarball-sums.txt" | wc -l)
[ "$n" = 1 ] && say "PASS the source tarball is the same bytes in all 7 runs" ||
  say "FAIL the source tarball differs between runs ($n hashes, $L/tarball-sums.txt)"
say "INFO artefacts: $(find "$OUTD" -maxdepth 1 -type f ! -name '*.log' -printf '%f ' | cut -c1-600)"
(cd "$OUTD" && sha256sum -c --quiet SHA256SUMS > "$L/sha256sums.log" 2>&1) &&
  say "PASS SHA256SUMS lists $(wc -l < "$OUTD/SHA256SUMS") files, all match" ||
  say "FAIL SHA256SUMS (log $L/sha256sums.log)"

# ---- check-all.sh ----
timing "check-all.sh (its dist leg compares decode rates)"
t0=$(date +%s)
sh tools/release/check-all.sh "$OUTD" "$M/smollm2.gguf" "$M/smollm2-q8_0.gguf" \
    "$M/smollm2-q4_k_m.gguf" "$M/gpt-oss-20b-MXFP4.gguf" > "$L/check-all.out" 2>&1; rc=$?
grep -E '^(PASS|FAIL) ' "$L/check-all.out" | sed 's/^\(PASS\|FAIL\) /\1 check-all: /' |
  sed "s|$OUTD/|$L/|g" >> "$O"
np=$(grep -c '^PASS ' "$L/check-all.out")
[ $rc = 0 ] && [ "$np" -ge 11 ] || say "FAIL check-all.sh: exit $rc, $np PASS lines (11 expected:" \
    "SHA256SUMS, deb, rpm, apk, arch, gnu x2, dist, musl x2, src; log $L/check-all.out)"
# The dist leg's own line for each model (the rates): INFO.
for g in "$OUTD"/check-dist-*.log; do
  [ -f "$g" ] && grep -E '^(ok|bad|skip) dist' "$g" | sed 's/^/INFO dist leg: /' >> "$O"
done
nd=$(grep -c '^INFO dist leg: ok dist' "$O")
[ "$nd" = 4 ] && say "PASS dist leg ran on 4 models" ||
  say "FAIL dist leg: $nd of 4 models have an ok line"
say "INFO check-all $(( $(date +%s) - t0 )) s"
cp "$OUTD"/*.log "$L/" 2> /dev/null
say GATE2-LEG-END
