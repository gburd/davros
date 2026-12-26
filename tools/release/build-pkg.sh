#!/bin/sh
# build-pkg.sh <format> <version> [<parallel jobs>]
#
# Runs inside a fresh distro container, as root, with the release directory
# mounted at /out holding davros-<version>.tar.xz and SOURCE_DATE_EPOCH set.
# It installs that distro's build tools, builds one artefact from the source
# tarball and writes it to /out.  tools/release/build-all.sh starts it; it is
# not meant to run on a host directly.
#
#   gnu    davros-<v>-x86_64-unknown-linux-gnu.tar.gz   (ubuntu:22.04, make dist)
#   musl   davros-<v>-x86_64-unknown-linux-musl.tar.gz  (alpine, fully static)
#   deb    davros_<debver>_amd64.deb                    (debian:13, packaging/debian)
#   rpm    davros-<rpmver>.x86_64.rpm                   (fedora:44, packaging/davros.spec)
#   apk    davros-<apkver>.apk                          (alpine, packaging/APKBUILD)
#   arch   davros-<archver>-x86_64.pkg.tar.zst          (archlinux, packaging/PKGBUILD)
#   brew   davros.rb                                    (packaging/Formula/davros.rb, filled in)
#
# <version> drops the tag's v ("1.0.0", "1.0.0-rc1").  The distro version
# forms put a pre-release below its release: 1.0.0~rc1 (deb, rpm), 1.0.0_rc1
# (apk), 1.0.0rc1 (Arch).  A commit past its tag (git describe's
# "0.2.0-2216-g25ca304a0b12", a dry run before the tag exists) sorts above
# the tag: 0.2.0+2216.g25ca304a0b12 (deb, rpm), 0.2.0_git2216 (apk, whose
# grammar has no place for the hash), 0.2.0.r2216.g25ca304a0b12 (Arch).
# `build-pkg.sh versions <version>` prints the three forms and builds
# nothing (make check-pkg-versions).  Every package builds `make dist VULKAN=1
# DIST_TLS=1`: the portable binary, the distro's OpenSSL for --tls-cert, and
# davros-vulkan.so beside the binary in /usr/lib/davros.
set -eu

[ $# -ge 2 ] || {
    echo "usage: $0 <format> <version> [jobs]" >&2
    exit 2
}
fmt=$1
ver=$2
jobs=${3:-4}

# The version's parts, <base>[-<pre>][-<n>-g<hash>], in each grammar.  NB:
# check-pkg.sh names the packages by the same rule; change both together.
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
[ "$fmt" != versions ] || {
    echo "$tilde $apkver $archver"
    exit 0
}

src=davros-$ver
tarball=/out/$src.tar.xz
[ -f "$tarball" ] || {
    echo "$0: $tarball missing" >&2
    exit 1
}
# build-all.sh passes the tag's commit time: the packaging tools stamp it
# instead of the build time.
: "${SOURCE_DATE_EPOCH:?build-all.sh sets SOURCE_DATE_EPOCH}"
export SOURCE_DATE_EPOCH

sha=$(sha256sum "$tarball" | cut -d' ' -f1)
sha512=$(sha512sum "$tarball" | cut -d' ' -f1)

# Fills the @...@ tokens of a recipe template.
fill() {
    sed -e "s|@VERSION@|$ver|g" -e "s|@TILDE@|$tilde|g" -e "s|@APKVER@|$apkver|g" \
        -e "s|@ARCHVER@|$archver|g" -e "s|@SHA256@|$sha|g" -e "s|@SHA512@|$sha512|g" \
        -e "s|@DATE_RFC2822@|$(date -u -R -d "@$SOURCE_DATE_EPOCH")|g" \
        -e "s|@DATE_RPM@|$(LC_ALL=C date -u -d "@$SOURCE_DATE_EPOCH" '+%a %b %d %Y')|g" "$1"
}

# Unpacks the tarball into the working directory and enters it.
unpack() {
    mkdir -p /build
    tar -C /build -xJf "$tarball"
    cd "/build/$src"
}

# The tarball built by `make dist` with the files a binary tarball carries.
binary_tarball() {
    name=davros-$ver-$1
    mkdir -p "/build/$name"
    cp davros LICENSE LICENSE-LGPL-3.0.txt NOTICE README.md CHANGELOG.md "/build/$name/"
    tar -C /build --sort=name --owner=0 --group=0 --numeric-owner --mtime="@$SOURCE_DATE_EPOCH" \
        -czf "/out/$name.tar.gz" "$name"
}

case $fmt in
gnu)
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -q >/dev/null
    apt-get install -y -q --no-install-recommends gcc g++ make xz-utils file python3 >/dev/null
    unpack
    make dist CC=gcc CXX=g++ -j"$jobs"
    binary_tarball x86_64-unknown-linux-gnu
    ;;
musl)
    apk add --no-cache build-base linux-headers xz tar python3 >/dev/null
    unpack
    # Fully static: no libc to share, so it runs on any x86-64 Linux.  No TLS
    # (a static OpenSSL is not worth the size for the one flag) and no GPU
    # module (a static binary cannot dlopen one).
    # shellcheck disable=SC2016 # make expands $(LDFLAGS)
    make dist CC=gcc CXX=g++ -j"$jobs" 'LDFLAGS_DIST=$(LDFLAGS) -static'
    binary_tarball x86_64-unknown-linux-musl
    ;;
deb)
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -q >/dev/null
    apt-get install -y -q --no-install-recommends dpkg-dev xz-utils >/dev/null
    unpack
    cp -R packaging/debian debian
    fill packaging/debian/changelog >debian/changelog
    apt-get build-dep -y -q --no-install-recommends ./ >/dev/null
    DEB_BUILD_OPTIONS="parallel=$jobs" dpkg-buildpackage -b -us -uc
    cp "../davros_${tilde}_amd64.deb" /out/
    ;;
rpm)
    dnf -y -q install rpm-build dnf-plugins-core xz >/dev/null
    mkdir -p /root/rpmbuild/SOURCES /root/rpmbuild/SPECS
    cp "$tarball" /root/rpmbuild/SOURCES/
    tar -xJOf "$tarball" "$src/packaging/davros.spec" >/tmp/davros.spec.in
    fill /tmp/davros.spec.in >/root/rpmbuild/SPECS/davros.spec
    dnf -y -q builddep /root/rpmbuild/SPECS/davros.spec >/dev/null
    rpmbuild -bb --define "_smp_mflags -j$jobs" --define "use_source_date_epoch_as_buildtime 1" \
        --define "clamp_mtime_to_source_date_epoch 1" /root/rpmbuild/SPECS/davros.spec
    cp /root/rpmbuild/RPMS/x86_64/davros-"$tilde"-*.x86_64.rpm /out/
    ;;
apk)
    apk add --no-cache alpine-sdk sudo xz >/dev/null
    # abuild installs the makedepends with a plain apk add, which reads the
    # stored package index; --no-cache above stores none ("no such package").
    apk update >/dev/null
    adduser -D builder
    addgroup builder abuild
    echo 'builder ALL=(ALL) NOPASSWD: ALL' >/etc/sudoers.d/builder
    mkdir -p /build/apk
    tar -xJOf "$tarball" "$src/packaging/APKBUILD" >/tmp/APKBUILD.in
    fill /tmp/APKBUILD.in >/build/apk/APKBUILD
    cp "$tarball" /build/apk/
    chown -R builder /build/apk
    # A throwaway signing key: the owner signs nothing here, and `apk add
    # --allow-untrusted` installs the package in the check.  -i installs its
    # public half in /etc/apk/keys, which abuild -r needs to read its own
    # repository back ("UNTRUSTED signature" without it).
    su builder -c "abuild-keygen -a -i -n >/dev/null 2>&1"
    su builder -c "cd /build/apk && JOBS=$jobs abuild -r -P /build/apk/repo"
    cp /build/apk/repo/*/x86_64/davros-"$apkver"-r0.apk /out/
    ;;
arch)
    pacman -Syu --noconfirm --needed base-devel >/dev/null
    useradd -m builder
    echo 'builder ALL=(ALL) NOPASSWD: ALL' >/etc/sudoers.d/builder
    mkdir -p /build/arch
    tar -xJOf "$tarball" "$src/packaging/PKGBUILD" >/tmp/PKGBUILD.in
    fill /tmp/PKGBUILD.in >/build/arch/PKGBUILD
    cp "$tarball" /build/arch/
    chown -R builder /build/arch
    su builder -c "cd /build/arch && MAKEFLAGS=-j$jobs makepkg -s --noconfirm"
    cp /build/arch/davros-"$archver"-1-x86_64.pkg.tar.zst /out/
    ;;
brew)
    apk add --no-cache xz tar >/dev/null
    tar -xJOf "$tarball" "$src/packaging/Formula/davros.rb" >/tmp/davros.rb.in
    fill /tmp/davros.rb.in >/out/davros.rb
    ;;
*)
    echo "$0: unknown format $fmt" >&2
    exit 2
    ;;
esac
