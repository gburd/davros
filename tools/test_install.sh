#!/bin/sh
# tools/test_install.sh — Phase 40.4 installer test, offline: packages a
# binary the way release.yml does into a file:// mirror (plus a fake release
# list), then checks install, version discovery, checksum refusal, platform
# refusal, upgrade and uninstall -- under dash and bash.
#
# Usage: sh tools/test_install.sh [path/to/davros]   (default ./davros; needs curl)
# shellcheck disable=SC2015  # "cond && ok || bad": ok() always succeeds
set -eu

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${1:-$ROOT/davros}"
[ -x "$BIN" ] || { echo "no binary at $BIN (run make release)"; exit 1; }
command -v curl >/dev/null 2>&1 || { echo "curl is required (file:// mirror)"; exit 1; }

W="$(mktemp -d)"
trap 'rm -rf "$W"' EXIT
TARGET=x86_64-unknown-linux-gnu
pass=0
fail=0
ok()  { pass=$((pass + 1)); echo "  ok   $*"; }
bad() { fail=$((fail + 1)); echo "  FAIL $*"; }

package() {   # package <version> [nomodule]
    v="$1"; name="davros-$v-$TARGET"
    d="$W/mirror/v$v"
    mkdir -p "$d" "$W/pkg/$name"
    cp "$BIN" "$W/pkg/$name/davros"
    cp "$ROOT/LICENSE" "$ROOT/README.md" "$ROOT/CHANGELOG.md" "$W/pkg/$name/"
    # A backend module beside the binary (any file: only the copy is checked).
    [ "${2:-}" = nomodule ] || printf 'module\n' > "$W/pkg/$name/davros-test.so"
    tar -C "$W/pkg" -czf "$d/$name.tar.gz" "$name"
    (cd "$d" && sha256sum "$name.tar.gz" > SHA256SUMS)
}

package 0.0.1-test
package 0.0.2-test
package 0.0.3-nomod nomodule
mkdir -p "$W/api/repos/o/r"
printf '[{"tag_name": "v0.0.2-test", "prerelease": true},\n {"tag_name": "v0.0.1-test"}]\n' \
    > "$W/api/repos/o/r/releases"

export DAVROS_INSTALL_BASE_URL="file://$W/mirror"
export DAVROS_INSTALL_API="file://$W/api"
export DAVROS_INSTALL_REPO=o/r

for SH in dash bash; do
    command -v "$SH" >/dev/null 2>&1 || { echo "($SH not installed, skipped)"; continue; }
    echo "== $SH =="
    P="$W/prefix-$SH"

    if "$SH" "$ROOT/install.sh" --version 0.0.1-test --prefix "$P" --yes > "$W/out" 2>&1 &&
       [ -x "$P/bin/davros" ] && "$P/bin/davros" --version > /dev/null 2>&1; then
        ok "install a given version"
    else bad "install a given version"; cat "$W/out"; fi
    [ -f "$P/share/doc/davros/LICENSE" ] && [ -f "$P/share/davros/install-manifest" ] &&
        ok "docs + manifest installed" || bad "docs + manifest installed"
    [ -f "$P/bin/davros-test.so" ] && grep -q "davros-test.so" "$P/share/davros/install-manifest" &&
        ok "backend module installed beside the binary" || bad "backend module installed beside the binary"
    grep -q "Checksum verified" "$W/out" && ok "checksum reported" || bad "checksum reported"

    if "$SH" "$ROOT/install.sh" --prefix "$P" --yes > "$W/out" 2>&1 &&
       grep -q "Installing davros 0.0.2-test" "$W/out"; then
        ok "newest release (prerelease) discovered and upgraded in place"
    else bad "version discovery / upgrade"; cat "$W/out"; fi
    [ -f "$P/bin/davros-test.so" ] && grep -q "davros-test.so" "$P/share/davros/install-manifest" &&
        ok "update with a module: the module stays installed and listed" ||
        bad "update with a module"

    # An update to a release without the module removes the old one.
    Q="$W/nomod-$SH"
    "$SH" "$ROOT/install.sh" --version 0.0.1-test --prefix "$Q" --yes > "$W/out" 2>&1 || cat "$W/out"
    touch "$Q/bin/davros-mine.so"   # not ours: never removed
    if "$SH" "$ROOT/install.sh" --version 0.0.3-nomod --prefix "$Q" --yes > "$W/out" 2>&1 &&
       [ -x "$Q/bin/davros" ] && [ ! -e "$Q/bin/davros-test.so" ] && [ -e "$Q/bin/davros-mine.so" ] &&
       ! grep -q "davros-test.so" "$Q/share/davros/install-manifest" &&
       [ -f "$Q/share/doc/davros/LICENSE" ]; then
        ok "update without a module: the old module is removed, other files kept"
    else bad "update without a module"; cat "$W/out"; ls "$Q/bin"; fi

    # tampered archive: the checksum no longer matches
    T="$W/tamper-$SH"; cp -r "$W/mirror" "$T"
    printf 'x' >> "$T/v0.0.1-test/davros-0.0.1-test-$TARGET.tar.gz"
    if DAVROS_INSTALL_BASE_URL="file://$T" "$SH" "$ROOT/install.sh" --version 0.0.1-test \
         --prefix "$W/bad-$SH" --yes > "$W/out" 2>&1; then
        bad "tampered archive refused"
    else
        grep -q "checksum mismatch" "$W/out" && [ ! -e "$W/bad-$SH/bin/davros" ] &&
            ok "tampered archive refused, nothing installed" || { bad "tampered archive message"; cat "$W/out"; }
    fi
    # SHA256SUMS without an entry for the archive
    : > "$T/v0.0.2-test/SHA256SUMS"
    if DAVROS_INSTALL_BASE_URL="file://$T" "$SH" "$ROOT/install.sh" --version 0.0.2-test \
         --prefix "$W/bad-$SH" --yes > "$W/out" 2>&1; then
        bad "missing checksum entry refused"
    else grep -q "no entry" "$W/out" && ok "missing checksum entry refused" || bad "missing entry message"; fi

    if DAVROS_INSTALL_ARCH=aarch64 "$SH" "$ROOT/install.sh" --prefix "$W/arm-$SH" --yes > "$W/out" 2>&1; then
        bad "unsupported platform refused"
    else
        [ $? -eq 2 ] && grep -q "Build from source" "$W/out" && ok "unsupported platform: exit 2 + source hint" ||
            bad "unsupported platform message"
    fi
    if "$SH" "$ROOT/install.sh" --version '0.0.1;rm -rf /' --prefix "$W/inj-$SH" --yes > "$W/out" 2>&1; then
        bad "invalid version refused"
    else grep -q "invalid version" "$W/out" && ok "invalid version refused" || bad "invalid version message"; fi

    "$SH" "$ROOT/install.sh" --help > "$W/out" 2>&1 && grep -q "Usage:" "$W/out" &&
        ok "--help" || bad "--help"
    "$SH" -s -- --help < "$ROOT/install.sh" > "$W/out" 2>&1 && grep -q "Usage:" "$W/out" &&
        ok "--help when piped (curl | sh)" || bad "--help when piped"

    touch "$P/bin/other-tool"
    if "$SH" "$ROOT/install.sh" --uninstall --prefix "$P" > "$W/out" 2>&1 &&
       [ ! -e "$P/bin/davros" ] && [ ! -e "$P/bin/davros-test.so" ] && [ ! -e "$P/share/doc/davros/LICENSE" ] &&
       [ -e "$P/bin/other-tool" ]; then
        ok "uninstall removes only what it installed"
    else bad "uninstall"; cat "$W/out"; fi
    if "$SH" "$ROOT/install.sh" --uninstall --prefix "$P" > "$W/out" 2>&1; then
        bad "second uninstall reports nothing to remove"
    else ok "second uninstall reports nothing to remove"; fi
done

echo "=== installer: $pass passed, $fail failed ==="
[ "$fail" -eq 0 ]
