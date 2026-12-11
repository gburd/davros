#!/bin/sh
# source-tarball.sh <ref> <outdir>
#
# Writes davros-<version>.tar.xz and davros-<version>.tar.xz.sha256sum into
# <outdir>: the committed tree at <ref> with the third_party/libxtc submodule
# at the commit <ref> records, plus a VERSION file holding <version>, under
# one directory davros-<version>/.  Run it from a davros checkout whose
# submodule is initialised.  `make dist-src` runs it on HEAD.
#
# <version> is what `git describe --tags --match 'v[0-9]*' --abbrev=12`
# says for <ref>, without the leading v: "1.0.0" on the tag v1.0.0,
# "1.0.0-5-g0123456789ab" between tags.  The VERSION file keeps the v ("v1.0.0"), because that is
# what `davros --version` prints from a git checkout.
#
# The output is reproducible: file order, owners, modes and times come from
# <ref>'s commit alone (git archive's mtime, SOURCE_DATE_EPOCH), not from the
# host, so two runs on one tag give byte-identical files.
set -eu

[ $# -eq 2 ] || {
    echo "usage: $0 <ref> <outdir>" >&2
    exit 2
}
ref=$1
out=$2
top=$(git rev-parse --show-toplevel)
commit=$(git -C "$top" rev-parse --verify "$ref^{commit}")
desc=$(git -C "$top" describe --tags --match 'v[0-9]*' --abbrev=12 --always "$commit")
ver=${desc#v}
name="davros-$ver"
epoch=$(git -C "$top" log -1 --format=%ct "$commit")

# The submodule's commit as <ref> records it, not whatever is checked out.
xtc=$(git -C "$top" rev-parse "$commit:third_party/libxtc")
git -C "$top/third_party/libxtc" cat-file -e "$xtc^{commit}" 2>/dev/null || {
    echo "$0: third_party/libxtc lacks $xtc (git submodule update --init)" >&2
    exit 1
}

mkdir -p "$out"
work=$(mktemp -d "${TMPDIR:-/tmp}/davros-src.XXXXXX")
trap 'find "$work" -mindepth 1 -delete; rmdir "$work"' EXIT

# Two archives at one fixed mtime, then a VERSION file at the same time:
# GNU tar concatenates them into one tarball.
git -C "$top" archive --format=tar --prefix="$name/" --mtime="$epoch" \
    -o "$work/top.tar" "$commit"
git -C "$top/third_party/libxtc" archive --format=tar \
    --prefix="$name/third_party/libxtc/" --mtime="$epoch" -o "$work/xtc.tar" "$xtc"
mkdir "$work/$name"
echo "v$ver" >"$work/$name/VERSION"
tar -C "$work" --format=ustar --owner=0 --group=0 --numeric-owner --mode=0644 \
    --mtime="@$epoch" -cf "$work/version.tar" "$name/VERSION"
tar -Af "$work/top.tar" "$work/xtc.tar"
tar -Af "$work/top.tar" "$work/version.tar"

# One xz thread: a threaded xz splits the stream by thread count, so the
# bytes would depend on the host.
xz -9 -T1 -c "$work/top.tar" >"$out/$name.tar.xz"
(cd "$out" && sha256sum "$name.tar.xz" >"$name.tar.xz.sha256sum")
echo "$out/$name.tar.xz"
