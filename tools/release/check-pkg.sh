#!/bin/sh
# check-pkg.sh <format> <version>
#
# Runs inside a fresh distro container, as root, with the release directory
# mounted read-only at /out and, when there is one, a GGUF model at
# /model.gguf.  tools/release/check-all.sh starts it.  For a package format
# it installs the package with the distro's tool, runs the checks below on
# /usr/bin/davros, removes the package and fails if any of its files is
# left.  For gnu and musl it runs the binary from its tarball; for src it
# builds the source tarball with `make release` and runs that.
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
case $ver in
*-*) base=${ver%%-*} pre=${ver#*-} ;;
*) base=$ver pre= ;;
esac
tilde=$base${pre:+~$pre}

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
    apk add --no-cache --allow-untrusted /out/davros-"$base${pre:+_$pre}"-r0.apk \
        >/tmp/install.log 2>&1 || fail "apk add: $(tail -n 2 /tmp/install.log)"
    check_binary /usr/bin/davros 1
    apk del davros >/dev/null
    check_removed
    ;;
arch)
    pacman -Sy --noconfirm >/dev/null
    pacman -U --noconfirm /out/davros-"$base$pre"-1-x86_64.pkg.tar.zst >/tmp/install.log 2>&1 ||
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
*)
    echo "$0: unknown format $fmt" >&2
    exit 2
    ;;
esac
echo "CHECK PASS $fmt"
