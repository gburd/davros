# Homebrew formula for davros (packaging/README.md).  tools/release/build-pkg.sh
# fills the @...@ tokens from the release tag; the result is davros.rb in the
# release directory, for a tap (brew install gregburd/davros/davros) or a
# homebrew-core pull request.
#
# It builds from the source tarball with `make release`: Homebrew compiles on
# the machine that runs the result, so -march=native is right here, and its
# compiler shim passes the Makefile's flags through unchanged (it rewrites
# -march and -O only for formulae that call ENV.refurbish_args).  macOS gets
# the CPU backend (no Metal module yet); Linuxbrew builds the same way.
class Davros < Formula
  desc "LLM inference engine for CPUs with an OpenAI-compatible server"
  homepage "https://codeberg.org/gregburd/davros"
  url "https://codeberg.org/gregburd/davros/releases/download/v@VERSION@/davros-@VERSION@.tar.xz"
  sha256 "@SHA256@"
  license all_of: ["MIT", "LGPL-3.0-or-later", "ISC"]

  depends_on "pkgconf" => :build
  depends_on "openssl@3"

  def install
    system "make", "release", "TLS=1"
    libexec.install "davros"
    bin.install_symlink libexec/"davros"
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/davros --version")
    # --help prints the usage and exits 1, as any argument error does.
    assert_match "--model", shell_output("#{bin}/davros --help", 1)
  end
end
