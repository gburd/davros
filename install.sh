#!/bin/sh
# davros installer (Phase 40.4, 2026-10-22).
#
#   curl -fsSL https://codeberg.org/gregburd/davros/raw/branch/master/install.sh | sh
#   sh install.sh [--version X.Y.Z] [--prefix DIR] [--yes] [--no-wizard] [--uninstall]
#
# Downloads the release archive for this machine, verifies it against the
# release's SHA256SUMS (refuses to install on a mismatch or a missing entry),
# and installs `davros` for the current user -- no root needed. Nothing is
# configured here: davros detects the hardware itself. Afterwards it
# offers `davros config` (the optional setup wizard) when run from a terminal.
#
# Options:
#   --version X.Y.Z   install this release (default: the newest, prereleases included)
#   --prefix DIR      install under DIR (default: $HOME/.local; davros goes to DIR/bin)
#   --repo OWNER/NAME release repository (default: gregburd/davros)
#   --yes, -y         no questions (skips the setup wizard offer)
#   --no-wizard       do not offer the setup wizard
#   --uninstall       remove what a previous install put under --prefix
#   --help, -h
# Environment: DAVROS_INSTALL_PREFIX, DAVROS_INSTALL_VERSION, DAVROS_INSTALL_REPO,
#   DAVROS_INSTALL_BASE_URL (download mirror: <base>/v<version>/<asset>),
#   DAVROS_INSTALL_API (release-list API base, default https://codeberg.org/api/v1),
#   DAVROS_INSTALL_WEB (forge web base for downloads, default https://codeberg.org).
# Your settings (~/.config/davros/config.toml) are never touched.
set -eu

REPO="${DAVROS_INSTALL_REPO:-gregburd/davros}"
PREFIX="${DAVROS_INSTALL_PREFIX:-${HOME:-}/.local}"
VERSION="${DAVROS_INSTALL_VERSION:-}"
API="${DAVROS_INSTALL_API:-https://codeberg.org/api/v1}"
WEB="${DAVROS_INSTALL_WEB:-https://codeberg.org}"
BASE_URL="${DAVROS_INSTALL_BASE_URL:-}"
ASSUME_YES=0
WIZARD=1
UNINSTALL=0

say() { printf '%s\n' "$*"; }
err() { printf 'install.sh: %s\n' "$*" >&2; }
die() { err "$*"; exit 1; }

usage() {
    cat <<'EOF_USAGE'
Usage: install.sh [--version X.Y.Z] [--prefix DIR] [--repo OWNER/NAME] [--yes] [--no-wizard]
       install.sh --uninstall [--prefix DIR]
Installs the davros release for this machine (checksum-verified) into
DIR/bin (default ~/.local/bin). Environment: DAVROS_INSTALL_PREFIX, DAVROS_INSTALL_VERSION,
DAVROS_INSTALL_REPO, DAVROS_INSTALL_BASE_URL (download mirror), DAVROS_INSTALL_API,
DAVROS_INSTALL_WEB.
EOF_USAGE
}

while [ $# -gt 0 ]; do
    case "$1" in
        --version)   [ $# -ge 2 ] || die "--version needs a value"; VERSION="$2"; shift ;;
        --version=*) VERSION="${1#*=}" ;;
        --prefix)    [ $# -ge 2 ] || die "--prefix needs a value"; PREFIX="$2"; shift ;;
        --prefix=*)  PREFIX="${1#*=}" ;;
        --repo)      [ $# -ge 2 ] || die "--repo needs a value"; REPO="$2"; shift ;;
        --repo=*)    REPO="${1#*=}" ;;
        -y|--yes)    ASSUME_YES=1 ;;
        --no-wizard) WIZARD=0 ;;
        --uninstall) UNINSTALL=1 ;;
        -h|--help)   usage; exit 0 ;;
        *)           die "unknown option: $1 (see --help)" ;;
    esac
    shift
done

[ -n "$PREFIX" ] || die "no install location: set HOME or pass --prefix"
PREFIX_ARG=""
[ "$PREFIX" = "${HOME:-}/.local" ] || PREFIX_ARG=" --prefix $PREFIX"
VERSION="${VERSION#v}"
BIN_DIR="$PREFIX/bin"
DOC_DIR="$PREFIX/share/doc/davros"
MANIFEST="$PREFIX/share/davros/install-manifest"

# ── uninstall ────────────────────────────────────────────────────────────
if [ "$UNINSTALL" -eq 1 ]; then
    [ -f "$MANIFEST" ] || die "nothing to uninstall under $PREFIX (no $MANIFEST)"
    while IFS= read -r f; do
        case "$f" in "$PREFIX"/*) rm -f "$f" ;; esac   # only ever inside the prefix
    done < "$MANIFEST"
    rm -f "$MANIFEST"
    rmdir "$DOC_DIR" "$PREFIX/share/davros" 2>/dev/null || true
    say "Removed davros from $PREFIX."
    say "Your settings and models were left in place (see: davros config path)."
    exit 0
fi

# ── platform → release target triple ─────────────────────────────────────
OS="${DAVROS_INSTALL_OS:-$(uname -s)}"
ARCH="${DAVROS_INSTALL_ARCH:-$(uname -m)}"
case "$OS/$ARCH" in
    Linux/x86_64|Linux/amd64) TARGET="x86_64-unknown-linux-gnu" ;;
    *)
        err "no pre-built release for $OS/$ARCH yet (Linux x86-64 only)."
        err "Build from source instead (needs a C compiler and make):"
        err "  git clone $WEB/$REPO.git && cd davros && make release"
        exit 2 ;;
esac

# ── tools ────────────────────────────────────────────────────────────────
if command -v curl >/dev/null 2>&1; then
    fetch() { curl -fsSL --retry 3 -o "$2" "$1"; }
elif command -v wget >/dev/null 2>&1; then
    fetch() { wget -q -O "$2" "$1"; }
else
    die "need curl or wget to download"
fi
if command -v sha256sum >/dev/null 2>&1; then
    sha256() { sha256sum "$1" | cut -d' ' -f1; }
elif command -v shasum >/dev/null 2>&1; then
    sha256() { shasum -a 256 "$1" | cut -d' ' -f1; }
else
    die "need sha256sum or shasum to verify the download"
fi
command -v tar >/dev/null 2>&1 || die "need tar"

TMP="$(mktemp -d 2>/dev/null || mktemp -d -t davros-install)"
trap 'rm -rf "$TMP"' EXIT
trap 'exit 130' INT TERM

# ── version ──────────────────────────────────────────────────────────────
# Every release so far is marked "prerelease", which /releases/latest skips,
# so take the newest entry of the release list instead.
if [ -z "$VERSION" ]; then
    fetch "$API/repos/$REPO/releases" "$TMP/releases.json" ||
        die "cannot list releases of $REPO (offline? pass --version X.Y.Z)"
    VERSION="$(sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"v\{0,1\}\([^"]*\)".*/\1/p' "$TMP/releases.json" | head -n 1)"
    [ -n "$VERSION" ] || die "no releases found for $REPO"
fi
case "$VERSION" in
    *[!A-Za-z0-9._+-]*) die "invalid version \"$VERSION\"" ;;
esac

NAME="davros-$VERSION-$TARGET"
URL_BASE="${BASE_URL:-$WEB/$REPO/releases/download}/v$VERSION"

# ── download + verify ────────────────────────────────────────────────────
say "Installing davros $VERSION ($TARGET) into $PREFIX"
if ! fetch "$URL_BASE/$NAME.tar.gz" "$TMP/$NAME.tar.gz"; then
    err "download failed: $URL_BASE/$NAME.tar.gz"
    # 0.2.0 and earlier were released as Project Zero (github.com/shifulegend/project-zero).
    case "$VERSION" in
        0.0.*|0.1.*|0.2.*) err "v$VERSION predates davros (it was released as Project Zero); install a davros release," \
                         "see $WEB/$REPO/releases" ;;
        *) err "check that release v$VERSION exists: $WEB/$REPO/releases" ;;
    esac
    exit 1
fi
fetch "$URL_BASE/SHA256SUMS" "$TMP/SHA256SUMS" ||
    die "download failed: $URL_BASE/SHA256SUMS -- refusing to install unverified"
WANT="$(awk -v f="$NAME.tar.gz" '$2 == f || $2 == "*" f { print $1; exit }' "$TMP/SHA256SUMS")"
[ -n "$WANT" ] || die "SHA256SUMS has no entry for $NAME.tar.gz -- refusing to install"
GOT="$(sha256 "$TMP/$NAME.tar.gz")"
[ "$GOT" = "$WANT" ] || die "checksum mismatch for $NAME.tar.gz (expected $WANT, got $GOT) -- refusing to install"
say "Checksum verified."

mkdir "$TMP/x"
tar -xzf "$TMP/$NAME.tar.gz" -C "$TMP/x"
SRC="$TMP/x/$NAME"
if [ ! -f "$SRC/davros" ] || [ -L "$SRC/davros" ]; then die "archive does not contain $NAME/davros"; fi

# ── install ──────────────────────────────────────────────────────────────
mkdir -p "$BIN_DIR" "$DOC_DIR" "$(dirname "$MANIFEST")"
cp "$SRC/davros" "$BIN_DIR/.davros.new"
chmod 0755 "$BIN_DIR/.davros.new"
mv -f "$BIN_DIR/.davros.new" "$BIN_DIR/davros"          # atomic: a running davros keeps its old file
printf '%s\n' "$BIN_DIR/davros" > "$MANIFEST.new"
# GPU backend modules (davros-<name>.so) load from the binary's directory.
for m in "$SRC"/davros-*.so; do
    [ -f "$m" ] && [ ! -L "$m" ] || continue
    b="$(basename "$m")"
    cp "$m" "$BIN_DIR/.$b.new"
    chmod 0755 "$BIN_DIR/.$b.new"
    mv -f "$BIN_DIR/.$b.new" "$BIN_DIR/$b"
    printf '%s\n' "$BIN_DIR/$b" >> "$MANIFEST.new"
done
for f in LICENSE README.md CHANGELOG.md; do
    if [ -f "$SRC/$f" ]; then
        cp "$SRC/$f" "$DOC_DIR/$f"
        printf '%s\n' "$DOC_DIR/$f" >> "$MANIFEST.new"
    fi
done
# Files the previous install wrote that this one did not (a backend module
# the new release does not ship) would outlive it, unlisted: remove them.
if [ -f "$MANIFEST" ]; then
    while IFS= read -r f; do
        case "$f" in "$PREFIX"/*) ;; *) continue ;; esac   # only ever inside the prefix
        grep -qxF -- "$f" "$MANIFEST.new" || rm -f "$f"
    done < "$MANIFEST"
fi
mv -f "$MANIFEST.new" "$MANIFEST"

"$BIN_DIR/davros" --version >/dev/null 2>&1 || die "installed $BIN_DIR/davros does not run on this machine"
say "Installed $("$BIN_DIR/davros" --version 2>/dev/null | head -n 1) to $BIN_DIR/davros"

case ":${PATH:-}:" in
    *":$BIN_DIR:"*) ;;
    *) say ""
       say "$BIN_DIR is not on your PATH. Add it, e.g.:"
       say "  echo 'export PATH=\"$BIN_DIR:\$PATH\"' >> ~/.profile && . ~/.profile" ;;
esac

say ""
say "Next: get a model (any GGUF file, e.g. from huggingface.co) and run"
say "  davros --model <file.gguf> --prompt \"Hello\"      or      davros --model <file.gguf> --server"
say "Uninstall: sh install.sh --uninstall$PREFIX_ARG"

# ── optional setup wizard (needs a terminal; works under `curl | sh` too) ─
if [ "$WIZARD" -eq 1 ] && [ "$ASSUME_YES" -eq 0 ] && [ -r /dev/tty ] && [ -w /dev/tty ] &&
   { : < /dev/tty; } 2>/dev/null; then
    printf '\nRun the guided setup now? It explains each choice in plain words, can download\n'  > /dev/tty
    printf 'a starter model for you and open the chat page. (About a minute.) [Y/n] ' > /dev/tty
    read -r ans < /dev/tty || ans=n
    case "$ans" in
        ''|y|Y|yes|YES) "$BIN_DIR/davros" config < /dev/tty > /dev/tty 2>&1 || true ;;
        *) say "Skipped. Run \`davros config\` any time." ;;
    esac
fi
