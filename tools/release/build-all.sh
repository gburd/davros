#!/bin/sh
# build-all.sh [-f <format>]... [-j <jobs>] <tag> <outdir>
#
# Builds davros's release artefacts for <tag> into <outdir>: the source
# tarball first (from the tag, on this host), then each package in a fresh
# podman (or docker) container of its distro, from that tarball, then
# SHA256SUMS over everything in <outdir>.  Run it from a davros checkout that
# has <tag> and an initialised third_party/libxtc.  -f picks formats (default:
# all, in the order below); the release workflow runs one format per job.
#
#   gnu musl deb rpm apk arch brew     (packaging/README.md has the matrix)
#
# The container steps come from the tag, not from this checkout: the script
# that runs in each container is tools/release/build-pkg.sh as the tag has
# it, so an artefact is rebuilt the same way from the same tag later.  Set
# CONTAINER=docker to use docker.  Nothing is uploaded or published.
set -eu

# One image per format; check-all.sh installs each package in the same one.
image() {
    case $1 in
    gnu) echo docker.io/library/ubuntu:22.04 ;;
    musl | apk | brew) echo docker.io/library/alpine:3.22 ;;
    deb) echo docker.io/library/debian:13 ;;
    rpm) echo registry.fedoraproject.org/fedora:44 ;;
    arch) echo docker.io/library/archlinux:latest ;;
    *) return 1 ;;
    esac
}
all="gnu musl deb rpm apk arch brew"

usage() {
    echo "usage: $0 [-f <format>]... [-j <jobs>] <tag> <outdir>" >&2
    echo "formats: $all" >&2
    exit 2
}

formats=
jobs=$(nproc 2>/dev/null || echo 4)
while getopts f:j: opt; do
    case $opt in
    f)
        image "$OPTARG" >/dev/null || usage
        formats="$formats $OPTARG"
        ;;
    j) jobs=$OPTARG ;;
    *) usage ;;
    esac
done
shift $((OPTIND - 1))
[ $# -eq 2 ] || usage
tag=$1
out=$2
formats=${formats:-$all}
ctr=${CONTAINER:-podman}
top=$(git rev-parse --show-toplevel)
mkdir -p "$out"
out=$(cd "$out" && pwd)

# Step 1: the source tarball, from the tag's tree.  Its name gives the
# version every package carries.
git -C "$top" rev-parse --verify -q "$tag^{commit}" >/dev/null ||
    {
        echo "$0: no commit for $tag" >&2
        exit 1
    }
script=$(git -C "$top" show "$tag:tools/release/source-tarball.sh")
tarball=$(cd "$top" && printf '%s\n' "$script" | sh -s "$tag" "$out")
ver=${tarball##*/davros-}
ver=${ver%.tar.xz}
epoch=$(git -C "$top" log -1 --format=%ct "$tag^{commit}")
echo "build-all: $tag -> davros $ver in $out"

# Step 2: each format in its own container.  The container sees only <outdir>,
# and gets build-pkg.sh on stdin.  :z relabels the mount for SELinux hosts.
pkgscript=$(git -C "$top" show "$tag:tools/release/build-pkg.sh")
for fmt in $formats; do
    img=$(image "$fmt")
    log="$out/build-$fmt.log"
    echo "build-all: $fmt in $img (log $log)"
    if ! printf '%s\n' "$pkgscript" |
        "$ctr" run --rm -i -v "$out:/out:z" -e SOURCE_DATE_EPOCH="$epoch" "$img" \
            sh -s "$fmt" "$ver" "$jobs" >"$log" 2>&1; then
        echo "build-all: $fmt FAILED; the end of $log:" >&2
        tail -n 15 "$log" >&2
        exit 1
    fi
done

# Step 3: checksums over every artefact present, install.sh included, so a
# run of a few formats still gives a complete SHA256SUMS for what it built.
git -C "$top" show "$tag:install.sh" >"$out/install.sh"
(
    cd "$out"
    sums=$(find . -maxdepth 1 -type f ! -name '*.log' ! -name SHA256SUMS ! -name '*.sha256sum' |
        sed 's|^\./||' | LC_ALL=C sort | xargs sha256sum)
    printf '%s\n' "$sums" >SHA256SUMS
)
echo "build-all: done; $out/SHA256SUMS lists $(wc -l <"$out/SHA256SUMS") files"
