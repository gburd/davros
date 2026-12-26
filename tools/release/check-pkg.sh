#!/bin/sh
# check-pkg.sh <format> <version>
#
# Runs inside a fresh distro container, as root, with the release directory
# mounted read-only at /out and, when there is one, a GGUF model at
# /model.gguf.  tools/release/check-all.sh starts it.  For a package format
# it installs the package with the distro's tool, runs the checks below on
# /usr/bin/davros, removes the package and fails if any of its files is
# left.  For gnu and musl it runs the binary from its tarball; for src it
# builds the source tarball with `make release` and runs that; for dist it
# compares the gnu tarball's binary with that build (dist_compare, models
# under /models).
#
# The checks: `--version` names <version>; `--help` prints the usage (it
# exits 1, as any argument error does); for the packages, `--list-devices`
# says the Vulkan module loaded (a container has no GPU driver, so the
# module reports no Vulkan instance, which still proves it was found and
# accepted); with a model, the golden prompt answers "Paris".
set -eu

[ $# -eq 2 ] || {
    echo "usage: $0 <format> <version>" >&2
    exit 2
}
fmt=$1
ver=$2
# The packages' version forms, as build-pkg.sh writes them (the same rule).
snap=$(printf '%s\n' "$ver" | sed -n 's/^.*-\([0-9][0-9]*\)-g\([0-9a-f][0-9a-f]*\)$/\1.g\2/p')
rel=$ver
[ -z "$snap" ] || rel=${ver%-*-g*}
case $rel in
*-*) base=${rel%%-*} pre=${rel#*-} ;;
*) base=$rel pre= ;;
esac
tilde=$base${pre:+~$pre}${snap:++$snap}
apkver=$base${pre:+_$pre}${snap:+_git${snap%%.*}}
archver=$base$pre${snap:+.r$snap}

fail() {
    echo "CHECK FAIL $fmt: $*"
    exit 1
}

# Runs every check on one davros binary.  $2 is 1 when the Vulkan module
# must be found beside it.
check_binary() {
    bin=$1
    "$bin" --version >/tmp/version.txt 2>&1 || fail "--version exited $?"
    head -1 /tmp/version.txt | grep -qx "davros v$ver" ||
        fail "--version says '$(head -1 /tmp/version.txt)', want 'davros v$ver'"
    echo "ok $fmt --version: $(head -1 /tmp/version.txt)"
    # Each SIMD tier must start on this CPU (a tier the CPU lacks falls back).
    for b in scalar avx2 avx512f vnni; do
        TN_FORCE_BACKEND=$b "$bin" --version >/dev/null 2>&1 || fail "TN_FORCE_BACKEND=$b exited $?"
    done
    rc=0
    "$bin" --help >/tmp/help.txt 2>&1 || rc=$?
    if [ "$rc" -ne 1 ] || ! grep -q -- '--model' /tmp/help.txt; then
        fail "--help exited $rc without the usage"
    fi
    echo "ok $fmt --help: $(wc -l </tmp/help.txt) lines"
    if [ "$2" = 1 ]; then
        "$bin" --list-devices >/tmp/devices.txt 2>&1 || true
        grep -q 'davros-vulkan.so not found' /tmp/devices.txt &&
            fail "--list-devices did not find davros-vulkan.so"
        grep -E -q 'No Vulkan: no Vulkan instance|[0-9]+ Vulkan device' /tmp/devices.txt ||
            fail "--list-devices: $(grep Vulkan /tmp/devices.txt | head -1)"
        echo "ok $fmt Vulkan module: $(grep Vulkan /tmp/devices.txt | head -1)"
    fi
    if [ -f /model.gguf ]; then
        "$bin" --model /model.gguf --prompt "What is the capital of France?" --max-tokens 16 \
            --temperature 0 --threads 2 --no-update-check >/tmp/golden.txt 2>/dev/null ||
            fail "golden run exited $?"
        grep -q Paris /tmp/golden.txt || fail "golden output has no Paris"
        echo "ok $fmt golden Paris"
    else
        echo "skip $fmt golden: no /model.gguf"
    fi
}

# Every file a package owns must be gone after its removal.
check_removed() {
    for f in /usr/bin/davros /usr/lib/davros /usr/lib64/davros /usr/share/doc/davros; do
        if [ -e "$f" ] || [ -L "$f" ]; then
            fail "$f is left after the removal"
        fi
    done
    echo "ok $fmt removed cleanly"
}

# One greedy run of binary $1 on model $2: its text to $3, its decode rate
# (the "[gen] N tok/s" line) on stdout.  The prompt and length are fixed and
# the end-of-sequence token is ignored, so both builds decode the same steps.
dist_run() {
    "$1" --model "$2" --prompt "Write a short story about a lighthouse keeper." \
        --max-tokens "$tokens" --ignore-eos --temperature 0 --threads "$threads" \
        --no-update-check >"$3" 2>/tmp/run.err || fail "$1 on $2 exited $?"
    sed -n 's/^\[gen\] \([0-9.]*\) tok\/s.*/\1/p' /tmp/run.err | tail -n 1
}

# The released binary $1 against the native build $2 on each /models/*.gguf:
# a run of the native build first (both share one HOME, so its calibration
# serves every later run), then DIST_ROUNDS (default 5) rounds that
# alternate which goes first, each build's best rate kept.  DIST_TOKENS
# (default 128) tokens a run on DIST_THREADS (default 4) threads.
dist_compare() {
    min=${DIST_MIN_RATIO:-0.9}
    rounds=${DIST_ROUNDS:-5}
    tokens=${DIST_TOKENS:-128}
    threads=${DIST_THREADS:-4}
    export HOME=/tmp/home
    mkdir -p "$HOME"
    kern=$("$1" --version 2>/dev/null | sed -n 's/^Model kernels: //p')
    found=0 bad=
    for m in /models/*.gguf; do
        [ -f "$m" ] || continue
        found=1
        dist_run "$2" "$m" /tmp/warm.txt >/dev/null
        best_d=0 best_r=0 r=0
        while [ "$r" -lt "$rounds" ]; do
            for b in $([ $((r % 2)) = 0 ] && echo "d n" || echo "n d"); do
                if [ "$b" = d ]; then
                    v=$(dist_run "$1" "$m" /tmp/text-d.txt)
                    best_d=$(echo "$v $best_d" | awk '{print ($1 > $2) ? $1 : $2}')
                else
                    v=$(dist_run "$2" "$m" /tmp/text-n.txt)
                    best_r=$(echo "$v $best_r" | awk '{print ($1 > $2) ? $1 : $2}')
                fi
            done
            r=$((r + 1))
        done
        # The text after the start-up report: stdout past its first blank line
        # (as tests/golden_regression.sh reads it).
        for b in d n; do
            awk 'go {print} NF == 0 && !go {go = 1}' "/tmp/text-$b.txt" >"/tmp/gen-$b.txt"
        done
        [ -s /tmp/gen-n.txt ] || fail "${m##*/}: the native build wrote no text"
        # Every model is reported before the leg fails on any of them.
        why=
        cmp -s /tmp/gen-d.txt /tmp/gen-n.txt || why="its greedy text differs from the native build's"
        slow=$(echo "$best_d $best_r $min" | awk '{print ($2 > 0 && $1 >= $3 * $2) ? 0 : 1}')
        if [ "$slow" = 1 ]; then
            why="${why:+$why, }it decodes under $min of the native build's rate"
        fi
        rates="$best_d tok/s against $best_r"
        if [ -n "$why" ]; then
            echo "bad $fmt ${m##*/}: $why ($rates)"
            bad="${bad:+$bad; }${m##*/}: $why ($rates)"
        else
            echo "ok $fmt ${m##*/}: same text, $rates"
        fi
    done
    [ "$found" = 1 ] || echo "skip $fmt: no /models/*.gguf"
    [ -z "$bad" ] || fail "the released binary ($kern kernels) against the native build: $bad"
}

case $fmt in
deb)
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -q >/dev/null
    apt-get install -y -q "/out/davros_${tilde}_amd64.deb" >/tmp/install.log 2>&1 ||
        fail "apt-get install: $(tail -n 2 /tmp/install.log)"
    check_binary /usr/bin/davros 1
    apt-get purge -y -q davros >/dev/null
    check_removed
    ;;
rpm)
    dnf -y -q install /out/davros-"$tilde"-*.x86_64.rpm >/tmp/install.log 2>&1 ||
        fail "dnf install: $(tail -n 2 /tmp/install.log)"
    check_binary /usr/bin/davros 1
    dnf -y -q remove davros >/dev/null
    check_removed
    ;;
apk)
    apk add --no-cache --allow-untrusted /out/davros-"$apkver"-r0.apk \
        >/tmp/install.log 2>&1 || fail "apk add: $(tail -n 2 /tmp/install.log)"
    check_binary /usr/bin/davros 1
    apk del davros >/dev/null
    check_removed
    ;;
arch)
    pacman -Sy --noconfirm >/dev/null
    pacman -U --noconfirm /out/davros-"$archver"-1-x86_64.pkg.tar.zst >/tmp/install.log 2>&1 ||
        fail "pacman -U: $(tail -n 2 /tmp/install.log)"
    check_binary /usr/bin/davros 1
    pacman -R --noconfirm davros >/dev/null
    check_removed
    ;;
gnu | musl)
    name=davros-$ver-x86_64-unknown-linux-$fmt
    mkdir -p /tmp/x
    tar -C /tmp/x -xzf "/out/$name.tar.gz"
    # The glibc binary links libstdc++ and libgcc in; the musl one is static,
    # which running it on a glibc image (no musl loader) proves.
    if [ "$fmt" = gnu ] && ldd "/tmp/x/$name/davros" | grep -E -q 'libstdc\+\+|libgcc_s'; then
        fail "the binary links libstdc++ or libgcc_s dynamically"
    fi
    check_binary "/tmp/x/$name/davros" 0
    ;;
src)
    # The tarball must build on its own: no git, no network.
    if command -v apk >/dev/null; then
        apk add --no-cache build-base linux-headers python3 xz tar >/dev/null
    else
        export DEBIAN_FRONTEND=noninteractive
        apt-get update -q >/dev/null
        apt-get install -y -q --no-install-recommends gcc g++ make python3 xz-utils >/dev/null
    fi
    mkdir -p /build
    tar -C /build -xJf "/out/davros-$ver.tar.xz"
    cd "/build/davros-$ver"
    [ ! -e .git ] || fail "the tarball has a .git"
    make release -j"$(nproc)" >/tmp/build.log 2>&1 || fail "make release: $(tail -n 3 /tmp/build.log)"
    check_binary ./davros 0
    ;;
dist)
    # The released binary against a -march=native build of the same source
    # on this CPU, in the image that built it (ubuntu:22.04, so one
    # compiler): for each model under /models, the same greedy text, and a
    # decode rate within DIST_MIN_RATIO (default 0.9) of the native build's.
    # A kernel the portable build compiles only at the baseline shows here
    # (row 4-56: GPT-OSS's MXFP4 experts ran scalar, 0.26x).
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -q >/dev/null
    apt-get install -y -q --no-install-recommends gcc g++ make python3 xz-utils >/dev/null
    mkdir -p /build /tmp/x
    tar -C /build -xJf "/out/davros-$ver.tar.xz"
    (cd "/build/davros-$ver" && make release -j"$(nproc)" >/tmp/build.log 2>&1) ||
        fail "make release: $(tail -n 3 /tmp/build.log)"
    name=davros-$ver-x86_64-unknown-linux-gnu
    tar -C /tmp/x -xzf "/out/$name.tar.gz"
    dist_compare "/tmp/x/$name/davros" "/build/davros-$ver/davros"
    ;;
*)
    echo "$0: unknown format $fmt" >&2
    exit 2
    ;;
esac
echo "CHECK PASS $fmt"
