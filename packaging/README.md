# Packaging

The recipes here build davros's release artefacts.  `tools/release/build-all.sh <tag> <outdir>`
builds every one of them for a tag, each in a fresh container of its distro, into one directory;
the release workflow (`.github/workflows/release.yml`) runs the same script, one job per artefact.
[docs/RELEASING.md](../docs/RELEASING.md) has the whole release procedure.

| Artefact | Recipe | Built in | Contents |
|----------|--------|----------|----------|
| `davros-<v>.tar.xz` + `.sha256sum` | `tools/release/source-tarball.sh` (`make dist-src`) | the host (git) | the tag's tree, libxtc included, and a VERSION file |
| `davros-<v>-x86_64-unknown-linux-gnu.tar.gz` | `make dist` | ubuntu:22.04 | the portable binary (glibc 2.35 and later; libstdc++ linked in) |
| `davros-<v>-x86_64-unknown-linux-musl.tar.gz` | `make dist` with `-static` | alpine:3.22 | a fully static binary for any x86-64 Linux; no TLS, no GPU module |
| `davros_<v>_amd64.deb` | `packaging/debian/` | debian:13 | binary, `davros-vulkan.so`, OpenSSL |
| `davros-<v>-1.fc44.x86_64.rpm` | `packaging/davros.spec` | fedora:44 | binary, `davros-vulkan.so`, OpenSSL |
| `davros-<v>-r0.apk` | `packaging/APKBUILD` | alpine:3.22 | binary, `davros-vulkan.so`, OpenSSL |
| `davros-<v>-1-x86_64.pkg.tar.zst` | `packaging/PKGBUILD` | archlinux | binary, `davros-vulkan.so`, OpenSSL |
| `davros.rb` | `packaging/Formula/davros.rb` | the host (filled in) | Homebrew formula: builds the tarball with `make release` |
| `SHA256SUMS` | `tools/release/build-all.sh` | the host | the checksum of every file above and of `install.sh` |

Every package builds the portable binary (`make dist VULKAN=1 DIST_TLS=1`): it runs on any
x86-64-v2 CPU and picks its AVX2, AVX-512 and VNNI kernels at run time.  `make install` puts
the binary and `davros-vulkan.so` in `/usr/lib/davros/` (`/usr/lib64/davros/` in the RPM),
because davros loads its GPU modules from its own directory, and links `/usr/bin/davros` to it.
Licenses and notices go to `/usr/share/doc/davros/` (the RPM puts the license files under
`/usr/share/licenses/davros/`).

The recipes are templates: `tools/release/build-pkg.sh` replaces `@VERSION@` (the tag without its
`v`), the distro forms of a pre-release version, the tarball's checksums and the commit date.
A pre-release sorts below its release in every format: `v1.0.0-rc1` becomes `1.0.0~rc1` (deb, rpm),
`1.0.0_rc1` (apk) and `1.0.0rc1` (Arch).  Alpine accepts only `alpha`, `beta`, `pre`, `rc` and `p`
as the pre-release word, so a tag like `v1.0.0-test` cannot be packaged for Alpine.
A commit past its tag (a dry run before the tag exists) sorts above the tag: `git describe`'s
`0.2.0-2216-g25ca304a0b12` becomes `0.2.0+2216.g25ca304a0b12` (deb, rpm), `0.2.0_git2216` (apk,
whose version grammar has no place for the hash) and `0.2.0.r2216.g25ca304a0b12` (Arch).
`sh tools/release/build-pkg.sh versions <version>` prints the three forms.

## Not packaged

- **CUDA, HIP and OpenVINO modules.** They need the vendor toolkits, which the distros do not
  ship in a form these containers can build against (or not at all).  Build them from the source
  tarball (`make dist CUDA=1`, `HIP=1`; the OpenVINO module through CMake) and copy the
  `davros-<name>.so` beside the packaged binary in `/usr/lib/davros/`.
- **aarch64 and other architectures.** The recipes say `x86_64`; `make dist` builds a portable
  AArch64 binary too, but no release job runs on an ARM host yet.
- **macOS binaries.** The Homebrew formula builds from source on the user's machine.

## Reproducibility

The source tarball is byte-identical for one tag on any host: git archive fixes the file order and
modes, every mtime is the commit's, and xz runs single-threaded.  The packaging tools stamp the
commit time (`SOURCE_DATE_EPOCH`, read from the tarball) rather than the build time.  The
packages are not byte-reproducible across container image updates, because the compiler and the
libraries come from the image.

## Checking a release directory

`tools/release/check-all.sh <outdir> [model.gguf]` installs each package in a fresh container of
its distro, runs `davros --version`, `davros --help`, `davros --list-devices` (the Vulkan module
must load) and, with a model, the golden "capital of France" prompt, then removes the package and
checks that nothing is left; it runs both binary tarballs on a glibc distro and the musl one in
Alpine, builds the source tarball with `make release`, and verifies `SHA256SUMS`.

Homebrew is not checked there.  On a machine with Homebrew: `brew style packaging/Formula/davros.rb`
on the template, and `brew install --build-from-source ./davros.rb` then `brew test davros` on the
filled-in formula.
