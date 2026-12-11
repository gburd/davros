# davros RPM (Fedora 44; any RPM distro with glslc, Vulkan and OpenSSL).
# tools/release/build-pkg.sh fills the @...@ tokens from the release tag and
# builds it from the source tarball: rpmbuild -bb davros.spec.
#
# The portable build (make dist): the baseline is x86-64-v2 and the SIMD
# kernels are chosen at run time.  DIST_TLS=1 links the system OpenSSL for
# --tls-cert.  The binary lives beside its Vulkan module in
# %%{_libdir}/davros, where davros looks for modules (the directory of
# /proc/self/exe); %%{_bindir}/davros is a symlink to it.  The CUDA, HIP and
# OpenVINO modules are not packaged (packaging/README.md).
#
# TLS_LIBDIR= keeps the system libdir out of the binary's rpath, which the
# distro's package checks reject.  The Makefile sets its own compiler flags
# (-O3 and the per-file ISA flags), so the distro's %%{optflags} are not used.
%global debug_package %{nil}

Name:           davros
Version:        @TILDE@
Release:        1%{?dist}
Summary:        LLM inference engine for CPUs and Vulkan GPUs
License:        MIT AND LGPL-3.0-or-later AND ISC
URL:            https://codeberg.org/gregburd/davros
Source0:        davros-@VERSION@.tar.xz
ExclusiveArch:  x86_64

BuildRequires:  gcc
BuildRequires:  gcc-c++
BuildRequires:  libstdc++-static
BuildRequires:  make
BuildRequires:  python3
BuildRequires:  pkgconf-pkg-config
BuildRequires:  openssl-devel
BuildRequires:  glslc
BuildRequires:  vulkan-headers
BuildRequires:  vulkan-loader-devel
BuildRequires:  kernel-headers

%description
davros runs GGUF and BitNet ternary language models on the CPU, and dense
models on a GPU through its Vulkan backend (davros-vulkan.so).  It serves an
OpenAI-compatible HTTP API with a web chat, or answers one prompt from the
command line.

%prep
%autosetup -n davros-@VERSION@

%build
make dist VULKAN=1 DIST_TLS=1 TLS_LIBDIR= CC=gcc CXX=g++ %{?_smp_mflags}

%install
make install DESTDIR=%{buildroot} PREFIX=%{_prefix} LIBDIR=%{_libdir} \
    DOCDIR=%{_docdir}/davros
# The license files go to %%{_licensedir} through %%license below.
mv %{buildroot}%{_docdir}/davros/LICENSE* .

%files
%license LICENSE LICENSE-LGPL-3.0.txt LICENSE-libxtc
%{_bindir}/davros
%dir %{_libdir}/davros
%{_libdir}/davros/davros
%{_libdir}/davros/davros-vulkan.so
%{_docdir}/davros/

%changelog
* @DATE_RPM@ Greg Burd <greg@burd.me> - @TILDE@-1
- Release @VERSION@; the release notes are in %%{_docdir}/davros/CHANGELOG.md.
