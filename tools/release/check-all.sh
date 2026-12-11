#!/bin/sh
# check-all.sh <outdir> [<model.gguf>]
#
# Checks a release directory that build-all.sh wrote: SHA256SUMS first, then
# each artefact in a fresh container (tools/release/check-pkg.sh has the
# checks).  Each package installs in its own distro's image, the one
# build-all.sh built it in; the glibc tarball runs on Ubuntu 22.04 and Debian
# 13, the static musl tarball on Debian 13 (glibc) and Alpine; the source
# tarball builds with `make release` on Debian 13.  The model, when given,
# is mounted read-only for the golden prompt.  Prints one PASS or FAIL line
# per check and exits 1 if any failed.  CONTAINER=docker uses docker.
set -eu

[ $# -ge 1 ] && [ $# -le 2 ] || {
    echo "usage: $0 <outdir> [<model.gguf>]" >&2
    exit 2
}
out=$(cd "$1" && pwd)
model=${2:-}
ctr=${CONTAINER:-podman}
here=$(cd "$(dirname "$0")" && pwd)

tarball=$(find "$out" -maxdepth 1 -name 'davros-*.tar.xz' | head -n 1)
[ -n "$tarball" ] || {
    echo "$0: no davros-*.tar.xz in $out" >&2
    exit 1
}
ver=${tarball##*/davros-}
ver=${ver%.tar.xz}

failed=0
if (cd "$out" && sha256sum -c --quiet SHA256SUMS); then
    echo "PASS SHA256SUMS"
else
    echo "FAIL SHA256SUMS"
    failed=1
fi

# One check: format, image.  Its full output goes to check-<fmt>-<n>.log.
n=0
check() {
    n=$((n + 1))
    fmt=$1
    img=$2
    log="$out/check-$fmt-$n.log"
    set -- -v "$out:/out:ro,z"
    if [ -n "$model" ]; then
        set -- "$@" -v "$model:/model.gguf:ro,z"
    fi
    if "$ctr" run --rm -i "$@" "$img" sh -s "$fmt" "$ver" <"$here/check-pkg.sh" >"$log" 2>&1; then
        echo "PASS $fmt on $img"
    else
        echo "FAIL $fmt on $img: $(grep 'CHECK FAIL' "$log" | head -n 1) (log $log)"
        failed=1
    fi
}

ubuntu=docker.io/library/ubuntu:22.04
debian=docker.io/library/debian:13
alpine=docker.io/library/alpine:3.22
for f in "$out"/*; do
    case ${f##*/} in
    *_amd64.deb) check deb "$debian" ;;
    *.x86_64.rpm) check rpm registry.fedoraproject.org/fedora:44 ;;
    *.apk) check apk "$alpine" ;;
    *.pkg.tar.zst) check arch docker.io/library/archlinux:latest ;;
    *-linux-gnu.tar.gz)
        check gnu "$ubuntu"
        check gnu "$debian"
        ;;
    *-linux-musl.tar.gz)
        check musl "$debian"
        check musl "$alpine"
        ;;
    *.tar.xz) check src "$debian" ;;
    esac
done
exit "$failed"
