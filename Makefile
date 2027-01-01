CC      ?= gcc
CXX     ?= g++
# Feature macros per OS. Every TU builds with -D_POSIX_C_SOURCE=200809L, which
# hides the BSD/system extensions some files use (sysconf's _SC_NPROCESSORS_ONLN,
# strcasestr, flock): each OS has its own macro to show them again without
# leaving strict C99.
UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)
ifeq ($(UNAME_S),Darwin)
    OS_DEFS = -D_DARWIN_C_SOURCE
else ifeq ($(UNAME_S),FreeBSD)
    # _XOPEN_SOURCE: libc++ headers use isascii(), an XSI function.
    OS_DEFS = -D__BSD_VISIBLE=1 -D_XOPEN_SOURCE=700
else ifeq ($(UNAME_S),SunOS)
    OS_DEFS = -D__EXTENSIONS__
else
    OS_DEFS =
endif
# The host's ISA.  gcc and clang have no -march=native on RISC-V: build for
# RV64GC, which every riscv64 Linux and FreeBSD runs, and let the vector
# kernels (their own -march below) be chosen at run time.  FreeBSD's
# uname -m says riscv (its hw.machine; uname -p says riscv64).
RISCV64 := $(filter riscv64 riscv,$(UNAME_M))
# AArch64 with clang: its -march=native leaves out extensions the host has
# (clang 18 on a Graviton4: no i8mm; clang 21 on a Cortex-X1C: no dotprod), so
# TN_HAS_ARM_I8MM and TN_HAS_ARM_DOTPROD kernels were left out; -mcpu=native
# turns them on. gcc's -march=native does (gcc 14's -mcpu=native,
# alone, does not), so gcc keeps it (row 4-29). Apple clang (macOS arm64) takes
# the same branch; not run on a Mac.
CC_IS_CLANG := $(if $(findstring clang,$(shell $(CC) --version 2>/dev/null | head -1)),1)
ARM64 := $(filter aarch64 arm64,$(UNAME_M))
MARCH_NATIVE = -march=native
ifneq ($(RISCV64),)
    MARCH_NATIVE = -march=rv64gc
endif
ifneq ($(ARM64),)
ifeq ($(CC_IS_CLANG),1)
    MARCH_NATIVE = -mcpu=native
endif
endif
# Sanitizers for `make debug`/`make test`/check-dst.  illumos gcc and the
# musl toolchains (Alpine's gcc and clang) have no ASan and no UBSan
# runtime: UBSan traps (SIGILL at the faulting instruction, no runtime
# needed) and memory errors go unchecked there.
CC_MUSL := $(findstring musl,$(shell $(CC) -dumpmachine 2>/dev/null))
ifneq ($(filter SunOS,$(UNAME_S))$(CC_MUSL),)
    SAN = -fsanitize=undefined -fsanitize-trap=undefined
else
    SAN = -fsanitize=address -fsanitize=undefined
endif
# FreeBSD's ports gcc: its libasan stops a process that runs with ASLR on
# ("This sanitizer is not compatible with enabled ASLR and binaries compiled
# with PIE", PIE or not); clang's ASan binaries run with it. So with gcc there
# `debug` and `test` run their builds under proccontrol(1), which libxtc's
# configure (it runs what it compiles) and the test binaries inherit. A debug
# ./davros started by hand needs the same prefix.
SAN_RUN :=
ifeq ($(UNAME_S),FreeBSD)
ifneq ($(CC_IS_CLANG),1)
    SAN_RUN := proccontrol -m aslr -s disable
endif
endif
# -MMD -MP: emit build/**.d header-dependency files (included at the bottom)
# so editing a header rebuilds every object that includes it. 2026-10-18:
# without this, adding a field to a struct embedded elsewhere (GenerationParams
# inside ServerConfig) left stale objects with the old layout linked into the
# binary/tests — caught as an ASan SEGV reading a shifted field offset.
DEPFLAGS        = -MMD -MP
CFLAGS_COMMON   = -std=c99 -Wall -Wextra -Wpedantic -Iinclude -D_POSIX_C_SOURCE=200809L $(OS_DEFS) $(DEPFLAGS)
CXXFLAGS_COMMON = -std=c++17 -Wall -Wextra -Iinclude -D_POSIX_C_SOURCE=200809L $(OS_DEFS) $(DEPFLAGS)
# Version string baked into the binary (overridable; derived from git by default).
# Used by --version, the startup banner and the backend build id (DV_BUILD_ID).
# Release and debug both carry it, so a test module built under either agrees
# with the library objects; a #ifndef fallback in main.c covers other builds.
# Passed unquoted; main.c stringifies it (DAVROS_STRINGIFY). This avoids embedding
# quotes that get mangled through the recursive-make CFLAGS="..." layer.
# A source tarball (make dist-src) has no .git and carries the version in a
# VERSION file instead; git never commits one.  --match keeps working tags
# such as w8-models8-pre-63 out of the name, and a fixed --abbrev keeps the
# name the same in every clone (git's default length grows with the repo).
DAVROS_VERSION ?= $(shell cat VERSION 2>/dev/null || \
                    git describe --tags --match 'v[0-9]*' --abbrev=12 --always --dirty \
                    2>/dev/null || echo dev)
DAVROS_VERSION_DEF = -DDAVROS_VERSION=$(DAVROS_VERSION)
# Phase 38: forks/packagers point update notifications at their own releases
# (make DAVROS_UPDATE_REPO=owner/name); default is the upstream repo (update_check.c).
ifdef DAVROS_UPDATE_REPO
DAVROS_VERSION_DEF += -DDAVROS_UPDATE_REPO=$(DAVROS_UPDATE_REPO)
endif

CFLAGS_RELEASE   = $(CFLAGS_COMMON)   -O3 $(MARCH_NATIVE) -DNDEBUG $(DAVROS_VERSION_DEF)
CFLAGS_DEBUG     = $(CFLAGS_COMMON)   -g -O0 $(MARCH_NATIVE) $(SAN) -fno-sanitize-recover=undefined \
                   $(DAVROS_VERSION_DEF)
CXXFLAGS_RELEASE = $(CXXFLAGS_COMMON) -O3 $(MARCH_NATIVE) -DNDEBUG $(DAVROS_VERSION_DEF)
CXXFLAGS_DEBUG   = $(CXXFLAGS_COMMON) -g -O0 $(MARCH_NATIVE) $(SAN) -fno-sanitize-recover=undefined \
                   $(DAVROS_VERSION_DEF)
# TSan is incompatible with ASan/UBSan in the same binary, so it gets its own
# variant (-O1: TSan docs recommend >-O0 for usable performance under load).
CFLAGS_TSAN      = $(CFLAGS_COMMON)   -g -O1 $(MARCH_NATIVE) -fsanitize=thread
CXXFLAGS_TSAN    = $(CXXFLAGS_COMMON) -g -O1 $(MARCH_NATIVE) -fsanitize=thread
LDFLAGS_TSAN     = -pthread -lm -fsanitize=thread $(LDL)
# Coverage: instruments $(LIB_OBJS) only (via `test:`'s own default CFLAGS,
# same trick as TSan) -- the individual tests/*.c driver files still compile
# under CFLAGS_DEBUG (ASan/UBSan; gcov instrumentation and ASan/UBSan are not
# mutually exclusive, unlike TSan), so what gets measured is library code
# coverage exercised by the real ASan/UBSan-checked test binaries.
# -fprofile-update=atomic: this project's thread pool exercises the same
# source lines from multiple threads concurrently; gcov's default
# (non-atomic) counter updates race and corrupt into negative counts under
# real concurrent execution (confirmed: lcov "Unexpected negative count"
# on thread_pool.c without this flag).
CFLAGS_COVERAGE   = $(CFLAGS_COMMON)   -g -O0 $(MARCH_NATIVE) --coverage -fprofile-update=atomic
CXXFLAGS_COVERAGE = $(CXXFLAGS_COMMON) -g -O0 $(MARCH_NATIVE) --coverage -fprofile-update=atomic
LDFLAGS = -pthread -lm
# Function names in libxtc's crash-dump backtrace (backtrace_symbols names
# only symbols in the dynamic table: extern functions; static ones stay
# offsets for addr2line). ELF only; macOS's linker exports them already.
ifneq ($(UNAME_S),Darwin)
LDFLAGS += -rdynamic
endif
# dlopen for backend modules (backend/backend.c): in libc from glibc 2.34,
# in libdl before.
ifeq ($(UNAME_S),Linux)
LDL = -ldl
endif
LDFLAGS += $(LDL)
# POSIX timers (timer_create) live in librt on FreeBSD; illumos puts the
# socket API in libsocket and libnsl, and libxtc's xtc_topology needs
# libkstat and liblgrp there.
ifeq ($(UNAME_S),FreeBSD)
LDFLAGS += -lrt
else ifeq ($(UNAME_S),SunOS)
LDFLAGS += -lrt -lsocket -lnsl -lkstat -llgrp
endif
# musl gives a new thread 128 KiB of stack unless the executable asks for
# more (PT_GNU_STACK's size); glibc gives RLIMIT_STACK, 8 MiB by default.
# The forward pass on a plain thread (the thread pool, a device thread) needs
# more than 128 KiB in a debug build: ask for glibc's default.
ifneq ($(CC_MUSL),)
LDFLAGS += -Wl,-z,stack-size=8388608
endif

# ── Portable distribution build (`make dist`) ──────────────────────────────
# One binary that runs on any x86-64-v2 (~2009+) CPU yet lights up AVX2 /
# AVX-512 / VNNI at RUNTIME via simd_dispatch. The bulk compiles at the
# portable baseline below; the SIMD kernels carry their own ISA via the
# per-file rules further down, and simd_dispatch.c is compiled at the baseline
# with -DTN_FORCE_DISPATCH_ALL so every runtime branch is present without
# emitting SIMD in the always-run startup path. Override DIST_MARCH to raise
# the floor (e.g. -march=x86-64-v3 to require AVX2 everywhere).  On Linux
# AArch64 the floor is ARMv8-A, and the dotprod kernels are built per file.
# -mtune=neoverse-n1 schedules for a current out-of-order core without
# using any instruction above the floor: with gcc 14's generic tuning the
# Q4_K_M prompt ran 13% below the -march=native build on a Cortex-X1C, with
# this tuning 2% below (2026-12-02).
ifeq ($(UNAME_M),aarch64)
DIST_MARCH   ?= -march=armv8-a -mtune=neoverse-n1
endif
DIST_MARCH   ?= -march=x86-64-v2 -mtune=generic
CFLAGS_DIST   = $(CFLAGS_COMMON)   -O3 $(DIST_MARCH) -DNDEBUG $(DAVROS_VERSION_DEF)
CXXFLAGS_DIST = $(CXXFLAGS_COMMON) -O3 $(DIST_MARCH) -DNDEBUG $(DAVROS_VERSION_DEF)
LDFLAGS_DIST  = $(LDFLAGS) -static-libstdc++ -static-libgcc

# Per-TU ISA flag groups (additive: harmless under -march=native, required at
# the portable dist baseline). F16C is needed by matmul_f16; FMA by the AVX2/
# AVX-512 float paths.
# ISA flags are x86-only; leave empty on arm64/aarch64 (source files are
# guarded by TN_HAS_AVX2 / TN_HAS_AVX512 so they compile to empty TUs).
ifeq ($(filter x86_64 i686,$(UNAME_M)),)
  ISA_AVX2   =
  ISA_AVX512 =
else
  ISA_AVX2   = -mavx2 -mfma -mf16c
  ISA_AVX512 = $(ISA_AVX2) -mavx512f -mavx512bw -mavx512vl -mavx512dq
endif
# Linux AArch64: the dotprod extension, for the portable build's dotprod
# kernel copy and ternary kernel.  Unlike the x86 flags it is not additive
# (this -march replaces -march=native), so only `make dist` uses it.
ISA_DOTPROD = $(if $(filter aarch64,$(UNAME_M)),-march=armv8-a+dotprod)

# Default to release
CFLAGS   ?= $(CFLAGS_RELEASE)
CXXFLAGS ?= $(CXXFLAGS_RELEASE)

# Source discovery
# src/gpu/ is the Vulkan module (davros-vulkan.so) and src/cuda/ the CUDA
# module (davros-cuda.so), never part of the binary.
SRCS     := $(filter-out src/gpu/% src/cuda/% src/ov/%,$(shell find src -name '*.c' 2>/dev/null))
CXX_SRCS := $(shell find src -name '*.cpp' 2>/dev/null)
# The model kernels the forward pass calls directly; they choose their SIMD
# path at compile time (see "Portable multiversioning" below). Their
# external functions are listed in include/math/kernel_copies.h.
KERNEL_TUS := math/matmul_q4k math/matmul_q4k_x8 math/matmul_q2k math/matmul_q8_0 \
              math/matmul_q5_0 math/matmul_q5_1 math/matmul_q2_0 math/matmul_f16 \
              math/quantize_i8 math/parallel_matmul math/matmul_q6k math/q8_0_act \
              math/matmul_nvfp4 math/matmul_iq2xxs math/matmul_iq23 math/matmul_kq \
              math/matmul_trellis transformer/mxfp4_dot \
              math/batched_matmul math/batched_matmul_f16 sampling/temperature \
              quant/rht quant/trellis_enc quant/trellis_ldlq
KERNEL_OBJS := $(addprefix build/,$(addsuffix .o,$(KERNEL_TUS)))
# KERNEL_COPIES=1 (set by `make dist` on x86-64 and Linux AArch64): three
# copies of each on x86-64, two on AArch64.
KERNEL_COPIES ?= 0
KCOPY_OBJS_BASE   := $(addprefix build/,$(addsuffix .base.o,$(KERNEL_TUS)))
KCOPY_OBJS_AVX2   := $(addprefix build/,$(addsuffix .avx2.o,$(KERNEL_TUS)))
KCOPY_OBJS_AVX512 := $(addprefix build/,$(addsuffix .avx512.o,$(KERNEL_TUS)))
KCOPY_OBJS_DOTPROD := $(addprefix build/,$(addsuffix .dotprod.o,$(KERNEL_TUS)))
KCOPY_OBJS_MORE := $(if $(ISA_DOTPROD),$(KCOPY_OBJS_DOTPROD),\
                   $(KCOPY_OBJS_AVX2) $(KCOPY_OBJS_AVX512))
OBJS     := $(patsubst src/%.c,   build/%.o, $(SRCS)) \
            $(patsubst src/%.cpp, build/%.o, $(CXX_SRCS))
ifeq ($(KERNEL_COPIES),1)
OBJS     := $(filter-out $(KERNEL_OBJS),$(OBJS)) $(KCOPY_OBJS_BASE) $(KCOPY_OBJS_MORE)
endif

# ── Vulkan backend module (2026-11-11; a module since 2026-11-15) ────────────
# `make VULKAN=1` builds build/davros-vulkan.so beside the binary: src/gpu/,
# -fPIC, every symbol hidden but the entry, linked against
# libvulkan; the binary links no Vulkan (dv_backend_load dlopens the module).
# Shaders (src/gpu/shaders/*.comp) are compiled with glslc to SPIR-V and
# embedded by tools/spv_to_c.py. VK_HEADERS / VK_LOADER may point at a
# vulkan-headers / vulkan-loader prefix (nix), GLSLC at glslc. The oldest
# glslc the shaders build with is Ubuntu 24.04's (shaderc 2023.8, spirv-tools
# 2023.6); its glslang gives only the first declarator of a declaration a
# cooperative matrix's use, so declare one matrix per declaration.
# Cooperative-matrix shaders (*_cm.comp) skip spirv-opt, which has miscompiled
# them (llama.cpp issue 10734).
comma     := ,
# A backend module links nothing of davros (backend/backend.h): what it
# needs of the binary comes through DvHost. Its link fails on any symbol
# left undefined, as a Windows DLL's does, rather than finding the binary's
# own at dlopen (row 4-43: the OpenVINO module called gguf_row_bytes()).
# Not on macOS, whose ld64 already refuses undefined symbols in a -shared
# link, and not with sanitizers: clang's runtime is the executable's, not a
# library the module can name. The HIP module is not checked (no ROCm host
# has built it with this).
MOD_DEFS_LINK = $(if $(filter Darwin,$(UNAME_S)),,-Wl$(comma)-z$(comma)defs)
MOD_DEFS   = $(if $(filter -fsanitize=%,$(CFLAGS)),,$(MOD_DEFS_LINK))
VULKAN    ?= 0
GLSLC     ?= glslc
# FreeBSD's packages (vulkan-headers, vulkan-loader) install under /usr/local,
# which the base compiler does not search.
ifeq ($(UNAME_S),FreeBSD)
VK_HEADERS ?= /usr/local
VK_LOADER  ?= /usr/local
endif
SHADERS   := $(wildcard src/gpu/shaders/*.comp)
VK_CFLAGS  = -DDAVROS_HAS_VULKAN -Ibuild/gpu $(if $(VK_HEADERS),-I$(VK_HEADERS)/include)
VK_LIBS    = $(if $(VK_LOADER),-L$(VK_LOADER)/lib -Wl$(comma)-rpath$(comma)$(VK_LOADER)/lib) -lvulkan
VK_MOD     := build/davros-vulkan.so
VK_MOD_OBJS := $(patsubst src/%.c,build/vkmod/%.o,$(wildcard src/gpu/*.c)) \
               build/vkmod/gpu/vk_shaders.o
# What a test that drives vk_* directly links besides $(LIB_OBJS).
VK_TEST_OBJS := $(VK_MOD_OBJS)

build/gpu/%.spv: src/gpu/shaders/%.comp $(wildcard src/gpu/shaders/*.glsl)
	@mkdir -p $(dir $@)
	$(GLSLC) --target-env=vulkan1.2 $(if $(findstring _cm,$*),,-O) -Isrc/gpu/shaders -o $@ $<

# matvec_kq.comp again with Q5_K's code (KQ_Q5K), for parts that keep Q5_K native; the
# Q4_K and Q6_K pipelines take the module without it.
VK_SPVS := $(patsubst src/gpu/shaders/%.comp,build/gpu/%.spv,$(SHADERS)) build/gpu/matvec_kq5.spv
build/gpu/matvec_kq5.spv: src/gpu/shaders/matvec_kq.comp $(wildcard src/gpu/shaders/*.glsl)
	@mkdir -p $(dir $@)
	$(GLSLC) --target-env=vulkan1.2 -O -DKQ_Q5K -Isrc/gpu/shaders -o $@ $<

# One rule writes both files. A two-target rule ('a.c a.h: ...') is two
# rules to make: under -j it ran twice at once, and one run truncated
# vk_shaders.c while the other compiled it (an empty object, then undefined
# VKS_* symbols at link). The header follows the .c.
build/gpu/vk_shaders.c: $(VK_SPVS) tools/spv_to_c.py
	@mkdir -p build/gpu/gpu
	python3 tools/spv_to_c.py build/gpu/vk_shaders.c build/gpu/gpu/vk_shaders.h $(filter %.spv,$^)

build/gpu/gpu/vk_shaders.h: build/gpu/vk_shaders.c
	@:

build/vkmod/gpu/vk_shaders.o: build/gpu/vk_shaders.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -fPIC -fvisibility=hidden $(VK_CFLAGS) -c -o $@ $<

build/vkmod/gpu/vk_model.o build/vkmod/gpu/vk_backend.o build/vkmod/gpu/vk_encoder.o: build/gpu/gpu/vk_shaders.h

build/vkmod/%.o: src/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -fPIC -fvisibility=hidden $(VK_CFLAGS) -c -o $@ $<

# The sanitizer flags of a debug build go on the link too (the runtime is
# the executable's).
$(VK_MOD): $(VK_MOD_OBJS)
	$(CC) -shared -o $@ $(VK_MOD_OBJS) $(filter -fsanitize=%,$(CFLAGS)) $(VK_LIBS) $(MOD_DEFS) -pthread -lm

# ── CUDA backend module (2026-11-21, ROADMAP 5.5) ───────────────────────────
# `make CUDA=1` builds build/davros-cuda.so beside the binary: src/cuda/*.c
# (-fPIC, every symbol hidden but the entry) and src/cuda/*.cu (nvcc), linked
# against the CUDA runtime and cuBLAS; the binary links neither. CUDA_HOME is
# the toolkit (default /usr/local/cuda), CUDA_ARCH the nvcc -arch (default
# native: the build host's GPU; e.g. sm_89 for an L4; sm_70 or newer). For
# several GPUs set CUDA_ARCH_FLAGS instead, e.g. "-gencode
# arch=compute_75,code=sm_75 -gencode arch=compute_86,code=sm_86" (T4 and
# Ampere); "all-major" does not build (it includes sm_50).
CUDA      ?= 0
CUDA_HOME ?= /usr/local/cuda
CUDA_ARCH ?= native
CUDA_ARCH_FLAGS ?= -arch=$(CUDA_ARCH)
NVCC      ?= $(CUDA_HOME)/bin/nvcc
CU_CFLAGS  = -DDAVROS_HAS_CUDA -isystem $(CUDA_HOME)/include
CU_LIBS    = -L$(CUDA_HOME)/lib64 -Wl$(comma)-rpath$(comma)$(CUDA_HOME)/lib64 -lcublasLt -lcublas -lcudart
CU_MOD     := build/davros-cuda.so
CU_MOD_OBJS := $(patsubst src/%.c,build/cumod/%.o,$(wildcard src/cuda/*.c)) \
               $(patsubst src/%.cu,build/cumod/%.cu.o,$(wildcard src/cuda/*.cu))
# Device code without sanitizers (nvcc's host compiler would need their
# runtime in the module) and at -O3 in every variant.
build/cumod/%.cu.o: src/%.cu include/cuda/cu_kernels.h include/cuda/cu_compat.h
	@mkdir -p $(dir $@)
	$(NVCC) -std=c++17 -O3 $(CUDA_ARCH_FLAGS) -Iinclude -Xcompiler -fPIC,-fvisibility=hidden -c -o $@ $<

build/cumod/%.o: src/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -fPIC -fvisibility=hidden $(CU_CFLAGS) -c -o $@ $<

$(CU_MOD): $(CU_MOD_OBJS)
	$(CXX) -shared -o $@ $(CU_MOD_OBJS) $(filter -fsanitize=%,$(CFLAGS)) $(CU_LIBS) $(MOD_DEFS) -pthread -lm

# ── HIP backend module (2026-11-25, ROADMAP 5.5, 5.14) ──────────────────────
# `make HIP=1` builds build/davros-hip.so (--device hip) for AMD GPUs from
# the CUDA module's sources: hipcc compiles src/cuda/*.cu with DAVROS_HIP,
# and include/cuda/cu_compat.h maps the CUDA runtime and cuBLAS names to
# HIP's and hipBLAS's. ROCM_PATH is ROCm (default /opt/rocm), HIP_ARCH the
# targets, one or more gfx names (default native: the build host's GPU;
# e.g. "gfx90a gfx942" for MI210 and MI300, gfx1100 for an RX 7900).
HIP       ?= 0
ROCM_PATH ?= /opt/rocm
HIP_ARCH  ?= native
HIPCC     ?= $(ROCM_PATH)/bin/hipcc
HIP_CFLAGS  = -DDAVROS_HIP -D__HIP_PLATFORM_AMD__ -isystem $(ROCM_PATH)/include
HIP_LIBS    = -L$(ROCM_PATH)/lib -Wl$(comma)-rpath$(comma)$(ROCM_PATH)/lib -lhipblas -lamdhip64
HIP_MOD     := build/davros-hip.so
HIP_MOD_OBJS := $(patsubst src/%.c,build/hipmod/%.o,$(wildcard src/cuda/*.c)) \
                $(patsubst src/%.cu,build/hipmod/%.cu.o,$(wildcard src/cuda/*.cu))
# As the CUDA rule: device code without sanitizers, -O3 in every variant.
build/hipmod/%.cu.o: src/%.cu include/cuda/cu_kernels.h include/cuda/cu_compat.h
	@mkdir -p $(dir $@)
	$(HIPCC) -x hip -std=c++17 -O3 $(addprefix --offload-arch=,$(HIP_ARCH)) -DDAVROS_HIP -Iinclude \
		-fPIC -fvisibility=hidden -Wall -Wextra -c -o $@ $<

build/hipmod/%.o: src/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -fPIC -fvisibility=hidden $(HIP_CFLAGS) -c -o $@ $<

$(HIP_MOD): $(HIP_MOD_OBJS) src/cuda/hip_module.map
	$(CXX) -shared -o $@ $(HIP_MOD_OBJS) -Wl,--version-script=src/cuda/hip_module.map \
		$(filter -fsanitize=%,$(CFLAGS)) $(HIP_LIBS) -pthread -lm

# Library objects (all sources except cli/main.c)
LIB_OBJS := $(filter-out build/cli/main.o, $(OBJS))

# ── libxtc (concurrency runtime, third_party/libxtc submodule) ──────────────────────
# Built out of source per variant with libxtc's committed dist/configure. It
# lives under build/, so ensure_variant's wipe rebuilds it with the new flags.
# Its CFLAGS are davros's CFLAGS minus the dialect, warning, include, define
# and depfile flags, so sanitizer/arch/optimisation settings match the engine.
XTC_SRC   := third_party/libxtc
XTC_BUILD := build/xtc
XTC_LIB   := $(XTC_BUILD)/libxtc.a
# --with-accel=auto (Linux, FreeBSD): xtc_accel_wait_fence parks the engine's
# fence-waiter proc on the GPU step's sync_file (kqueue polls it on FreeBSD).
# Without it (other OSes) the call is XTC_E_NOSYS and the device thread waits
# for the GPU itself.  illumos stays off: its DRM sync_files poll ready early.
ACCEL_OS  := $(filter Linux FreeBSD,$(UNAME_S))
# make XTC_IO_BACKEND=uring [XTC_LIBURING=<prefix>]: libxtc's io_uring backend
# (Linux, liburing), where xtc_aio submits natively instead of offloading to
# the blocking pool. epoll stays the default until the A/B says otherwise.
XTC_IO_BACKEND ?= epoll
XTC_LIBURING ?=
XTC_CONF  := $(if $(ACCEL_OS),--with-accel=auto,--with-accel=no) \
             $(if $(filter Linux,$(UNAME_S)),--with-io-backend=$(XTC_IO_BACKEND)) \
             $(if $(XTC_LIBURING),--with-liburing=$(XTC_LIBURING))
# HTTPS (--tls-cert/--tls-key): libxtc's xtc_tls on OpenSSL, when pkg-config
# finds it (TLS=auto); TLS=0 builds without it, TLS=1 fails without it. The
# libdir goes in the rpath for hosts (Nix) whose loader does not search it.
TLS ?= auto
ifeq ($(TLS),0)
TLS_ON :=
else
TLS_ON := $(shell pkg-config --exists openssl 2>/dev/null && echo 1)
ifeq ($(TLS)$(TLS_ON),1)
$(error TLS=1 but pkg-config cannot find openssl (set PKG_CONFIG_PATH, or TLS=0))
endif
endif
ifeq ($(TLS_ON),1)
TLS_CPPFLAGS := $(shell pkg-config --cflags openssl)
TLS_LIBDIR   := $(shell pkg-config --variable=libdir openssl)
TLS_LIBS     := $(shell pkg-config --libs openssl) $(if $(TLS_LIBDIR),-Wl$(comma)-rpath$(comma)$(TLS_LIBDIR))
XTC_CONF     += --with-tls=openssl
else
XTC_CONF     += --with-tls=none
endif
# make XTC_SCHED_POLICY=1: libxtc with --enable-sched-policy (xtc_batch,
# xtc_sched lane policies). It changes the run queue's pop path of every
# loop, so it stays off until measured (docs/reports/libxtc-sched-policy-*).
XTC_SCHED_POLICY ?= 0
ifeq ($(XTC_SCHED_POLICY),1)
XTC_CONF  += --enable-sched-policy
endif
# make XTC_STRICT_CONTEXT=1: libxtc with --enable-strict-context, a debugging
# build that logs a WARN line for each call site that calls libxtc outside
# the call's @context tag (docs/upgrading-3.0.md at libxtc's tag). Only a
# process with a default libxtc logger reports (davros_rt_init installs one).
XTC_STRICT_CONTEXT ?= 0
ifeq ($(XTC_STRICT_CONTEXT),1)
XTC_CONF  += --enable-strict-context
endif
XTC_INC   := -isystem $(XTC_SRC)/src/inc -isystem $(XTC_BUILD) \
             $(if $(and $(filter uring,$(XTC_IO_BACKEND)),$(XTC_LIBURING)),-isystem $(XTC_LIBURING)/include)
XTC_CFLAGS = $(filter-out -std=% -W% -I% -D% -MMD -MP -isystem $(XTC_SRC)/src/inc $(XTC_BUILD) $(XTC_LIBURING)/include,$(CFLAGS))
CFLAGS_COMMON += $(XTC_INC)
LDFLAGS_XTC = $(XTC_LIB) $(TLS_LIBS) $(if $(filter uring,$(XTC_IO_BACKEND)),$(if $(XTC_LIBURING),-L$(XTC_LIBURING)/lib -Wl$(comma)-rpath$(comma)$(XTC_LIBURING)/lib) -luring)

$(XTC_SRC)/dist/configure:
	@echo "libxtc sources missing: run  git submodule update --init third_party/libxtc" >&2; exit 1

$(XTC_LIB): $(XTC_SRC)/dist/configure
	@mkdir -p $(XTC_BUILD)
	cd $(XTC_BUILD) && CC="$(CC)" CFLAGS="$(XTC_CFLAGS)" CPPFLAGS="$(TLS_CPPFLAGS)" \
	    LDFLAGS="$(filter -fsanitize=%,$(XTC_CFLAGS)) $(TLS_LIBS)" \
	    $(abspath $(XTC_SRC))/dist/configure $(XTC_CONF) > configure.log 2>&1 || \
	    { tail -20 configure.log >&2; exit 1; }
	$(MAKE) -C $(XTC_BUILD) libxtc.a > $(XTC_BUILD)/make.log 2>&1 || { tail -20 $(XTC_BUILD)/make.log >&2; exit 1; }

# release and debug run this make with CFLAGS=... on its command line, which MAKEFLAGS would
# pass to libxtc's make, replacing the flags its configure chose (-std=c11 -D_DEFAULT_SOURCE
# -fPIC ...) with davros's own: keep this make's command-line variables out of it.
$(XTC_LIB): MAKEOVERRIDES :=

# Every object may include libxtc headers, which need the generated xtc_config.h.
$(OBJS): | $(XTC_LIB)

# Test sources
# tests/dst/ holds the deterministic-simulation tests: they link a libxtc
# built --with-io-backend=sim and run under `make check-dst`, not `make test`.
# tests/modules/ holds backend modules the tests dlopen, not tests.
# tests/portable/ links with make dist's objects (check-dist-vnni).
TEST_SRCS := $(shell find tests -name '*.c' -not -path 'tests/dst/*' -not -path 'tests/modules/*' \
               -not -path 'tests/portable/*' 2>/dev/null)
TEST_BINS := $(patsubst tests/%.c, build/tests/%, $(TEST_SRCS))

TARGET = davros

.PHONY: all clean debug release dist dist-src install test run-tests test-tsan coverage objs demo webui-bundle screenshots npu-roundtrip src-compare fit-proxy-dump fuzz fuzz-bins

all: $(TARGET) $(if $(filter 1,$(VULKAN)),$(VK_MOD)) $(if $(filter 1,$(CUDA)),$(CU_MOD)) $(if $(filter 1,$(HIP)),$(HIP_MOD))

# build/%.o is a shared path across release/debug/dist -- Make only tracks
# file mtimes, not which CFLAGS produced an object, so switching variants
# (e.g. `make release && make debug`) without this check silently links
# stale objects built under the PREVIOUS variant's flags: a "debug" binary
# built right after "release" would carry zero ASan/UBSan instrumentation
# despite exit 0 (confirmed 2026-09-18 via `nm | grep asan` on the result).
# Recorded in build/.variant; a mismatch forces a clean before rebuilding.
#
# 2026-10-21: the stamp also records the compiler and the host's -march=native
# ISA set. Objects are compiled with host-detected ISA flags (_HAS_*VNNI,
# -march=native), so a VM that migrates to a different CPU between builds (seen
# after a container restart: test_simd_vnni failed to link against a stale
# ternary_matmul_packed_avx_vnni.o) or a gcc->clang switch on the same variant
# silently reused objects built for the other configuration.
# 2026-11-26: kcopies= records KERNEL_COPIES; its first appearance also
# rebuilds trees whose kernel objects were built with -mavx2 on every host
# (they SIGILL on a CPU without AVX2, and make would not rebuild them).
# 2026-12-01: accel= records ACCEL_OS, so a FreeBSD tree whose libxtc was
# configured --with-accel=no is rebuilt (the library depends on configure only).
BUILD_STAMP := build/.variant
HOST_ISA := $(shell $(CC) $(MARCH_NATIVE) -dM -E - </dev/null 2>/dev/null | \
	grep -E '__(AVX|SSE|FMA|F16C|BMI|AMX|ARM_FEATURE)' | sort | cksum | cut -d' ' -f1)
VARIANT_ID = $(1) cc=$(notdir $(CC)) cxx=$(notdir $(CXX)) isa=$(HOST_ISA) vnni=$(_HAS_AVX512VNNI)$(_HAS_AVXVNNI) vulkan=$(VULKAN) cuda=$(CUDA) hip=$(HIP) \
	kcopies=$(if $(filter dist,$(1)),$(DIST_KERNEL_COPIES),$(KERNEL_COPIES)) sched=$(XTC_SCHED_POLICY) strict=$(XTC_STRICT_CONTEXT) tls=$(TLS_ON) io=$(XTC_IO_BACKEND) accel=$(ACCEL_OS)
define ensure_variant
	@mkdir -p build
	@if [ -f $(BUILD_STAMP) ] && [ "$$(cat $(BUILD_STAMP))" != "$(call VARIANT_ID,$(1))" ]; then \
		echo "Build configuration changed ($$(cat $(BUILD_STAMP)) -> $(call VARIANT_ID,$(1))); removing stale objects..."; \
		rm -rf build $(TARGET); \
		mkdir -p build; \
	fi
	@echo "$(call VARIANT_ID,$(1))" > $(BUILD_STAMP)
endef

release:
	$(call ensure_variant,release)
	$(MAKE) CFLAGS="$(CFLAGS_RELEASE)" CXXFLAGS="$(CXXFLAGS_RELEASE)" all

debug:
	$(call ensure_variant,debug)
	$(SAN_RUN) $(MAKE) CFLAGS="$(CFLAGS_DEBUG)" CXXFLAGS="$(CXXFLAGS_DEBUG)" LDFLAGS="$(LDFLAGS) $(SAN)" all

# Portable, statically-libstdc++/libgcc-linked x86-64 binary for distribution.
# Forces the VNNI per-file flags ON (the build host may lack VNNI) and compiles
# simd_dispatch.c with all branches present; runtime CPUID dispatch keeps it safe
# on CPUs that lack a given tier. See the per-file ISA rules below.
# TLS=$(DIST_TLS): the released binary does not link libssl by default, so it
# runs on a stock image without OpenSSL (the release's verify-clean job);
# packagers that ship OpenSSL build with DIST_TLS=auto.
DIST_TLS ?= 0
DIST_KERNEL_COPIES := $(if $(ISA_AVX2)$(ISA_DOTPROD),1,0)
ifneq ($(ISA_DOTPROD),)
DIST_ISA = DISPATCH_DEFS=-DTN_FORCE_DISPATCH_DOTPROD
else
DIST_ISA = _HAS_AVXVNNI=1 _HAS_AVX512VNNI=1 DISPATCH_DEFS=-DTN_FORCE_DISPATCH_ALL
endif
# The C++ chat-template engine (tokenizer/chat_template.cpp) puts libstdc++ in
# the binary, so the static link needs libstdc++.a, which Fedora and RHEL ship
# apart from g++: probe the link before compiling anything (row 4-46).
dist:
	$(call ensure_variant,dist)
	@printf 'int main() { return 0; }\n' | $(CXX) -x c++ - $(filter -static%,$(LDFLAGS_DIST)) \
	    -o build/.dist-link-check 2>/dev/null || { \
	    echo "make dist: $(CXX) cannot link $(filter -static%,$(LDFLAGS_DIST))." >&2; \
	    echo "Install libstdc++.a: libstdc++-static on Fedora and RHEL; Debian and Ubuntu" >&2; \
	    echo "(libstdc++-<N>-dev), Alpine (libstdc++-dev) and Arch (gcc) ship it with g++." >&2; \
	    exit 1; }
	$(MAKE) CFLAGS="$(CFLAGS_DIST)" CXXFLAGS="$(CXXFLAGS_DIST)" LDFLAGS="$(LDFLAGS_DIST)" TLS=$(DIST_TLS) \
	        $(DIST_ISA) KERNEL_COPIES=$(DIST_KERNEL_COPIES) all

# Source tarball of HEAD's committed tree, libxtc included, with a VERSION
# file: davros-<version>.tar.xz and its .sha256sum in this directory.
# tools/release/build-all.sh builds it, and every package, from a tag.
dist-src:
	sh tools/release/source-tarball.sh HEAD .

# Installs a built ./davros (and build/davros-vulkan.so when it exists) for a
# distro package: the binary and its module in $(LIBDIR)/davros, where
# davros looks for modules (the directory of /proc/self/exe), an absolute
# $(PREFIX)/bin/davros symlink to it, and the license files and docs in
# $(DOCDIR).  Build first; install compiles nothing.
PREFIX ?= /usr
LIBDIR ?= $(PREFIX)/lib
DOCDIR ?= $(PREFIX)/share/doc/davros
install:
	@[ -f $(TARGET) ] || { echo "make install: build ./$(TARGET) first (make dist)" >&2; exit 1; }
	install -d $(DESTDIR)$(LIBDIR)/davros $(DESTDIR)$(PREFIX)/bin $(DESTDIR)$(DOCDIR)
	install -m755 $(TARGET) $(DESTDIR)$(LIBDIR)/davros/davros
	if [ -f $(VK_MOD) ]; then install -m755 $(VK_MOD) $(DESTDIR)$(LIBDIR)/davros/davros-vulkan.so; fi
	ln -sfn $(LIBDIR)/davros/davros $(DESTDIR)$(PREFIX)/bin/davros
	for f in LICENSE LICENSE-LGPL-3.0.txt NOTICE README.md CHANGELOG.md; do \
	    install -m644 $$f $(DESTDIR)$(DOCDIR)/$$f || exit 1; done
	install -m644 $(XTC_SRC)/LICENSE $(DESTDIR)$(DOCDIR)/LICENSE-libxtc

# Build all object files without linking (useful when main.c doesn't exist yet)
objs: $(OBJS) $(XTC_LIB)

# Skip building engine executable if main.c is missing
$(TARGET): $(OBJS) $(XTC_LIB)
	@if [ -f src/cli/main.c ]; then \
		$(CXX) -o $@ $(OBJS) $(LDFLAGS_XTC) $(LDFLAGS); \
	else \
		echo "Skipping $(TARGET) build (src/cli/main.c not found)"; \
	fi

# main.c carries the version (git describe): rebuild it when that changes,
# or `davros --version` names whichever commit last touched main.c.
VERSION_STAMP := build/.version
$(VERSION_STAMP): FORCE
	@mkdir -p build
	@[ "$$(cat $@ 2>/dev/null)" = "$(DAVROS_VERSION)" ] || echo "$(DAVROS_VERSION)" > $@
build/cli/main.o: $(VERSION_STAMP)
# The host and the Vulkan module compare build ids (DV_BUILD_ID, backend.h):
# both carry the current version, or a module would be refused after an
# incremental build.
build/backend/backend.o build/vkmod/gpu/vk_backend.o build/cumod/cuda/cu_backend.o build/hipmod/cuda/cu_backend.o: $(VERSION_STAMP)
.PHONY: FORCE
FORCE:

# ── C source pattern rule ──────────────────────────────────────────────────
build/%.o: src/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<

# ── C++ source pattern rule ────────────────────────────────────────────────
build/%.o: src/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c -o $@ $<

# ── Per-file SIMD flag overrides (Phase 16-S) ──────────────────────────────
#
# The AVX-VNNI kernel requires -mavxvnni which is NOT implied by -mavx2 alone.
# On Alder Lake / Raptor Lake / Zen3, -march=native includes it automatically.
# For cross-compiled portable builds that use a fixed -march (e.g. -march=haswell),
# we add it explicitly here so the kernel compiles on any GCC ≥ 12.
#
# The ARM dotprod kernel requires -march=armv8.2-a+dotprod (or -march=native
# on any ARMv8.2-A+ target).  It is guarded by #if TN_HAS_ARM_DOTPROD so it
# compiles to an empty object on x86 without error.
#
# -mavx512vnni and -mavxvnni are additive — they do not change any other
# code generation for other files in the project.

# davros_main() also runs on a thread (--isolate-engine's engine process),
# and a process started with a small stack limit must still run: its frame
# stays small. A GGUFHeader, or a struct that holds one, by value there is
# 1.5 MB; such objects are static in that file.
MAIN_FRAME_MAX := 65536
build/cli/main.o: src/cli/main.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -Wframe-larger-than=$(MAIN_FRAME_MAX) -c -o $@ $<

# _GNU_SOURCE is a superset of _POSIX_C_SOURCE so nothing is lost.
build/memory/mapped_file.o: src/memory/mapped_file.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -D_GNU_SOURCE -c -o $@ $<

# http_server.c and http_request.c need _GNU_SOURCE for strcasestr() / strncasecmp() on Linux.
build/api/http_server.o: src/api/http_server.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -D_GNU_SOURCE -c -o $@ $<

build/api/http_request.o: src/api/http_request.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -D_GNU_SOURCE -c -o $@ $<

build/math/ternary_matmul_packed_avx_vnni.o: src/math/ternary_matmul_packed_avx_vnni.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(if $(filter 1,$(_HAS_AVXVNNI)),-mavxvnni) -c -o $@ $<

build/math/ternary_matmul_packed_vnni.o: src/math/ternary_matmul_packed_vnni.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(if $(filter 1,$(_HAS_AVX512VNNI)),-mavx512vnni) -c -o $@ $<

# -mf16c: the optimized row dot uses _mm_cvtph_ps for the block scale; F16C
# exists on every AVX-512VNNI CPU but is not implied by -mavx512vnni at the
# x86-64-v2 dist baseline, so it must be requested explicitly (2026-07-17).
build/math/matmul_q2_0_vnni.o: src/math/matmul_q2_0_vnni.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(if $(filter 1,$(_HAS_AVX512VNNI)),-mavx512vnni -mf16c) -c -o $@ $<

# VNNI-256: EVEX-encoded 256-bit VNNI via AVX-512VNNI — no ZMM, no frequency throttle.
# The 256-bit _mm256_dpbusds_epi32 intrinsic needs avx512vl in addition to
# avx512vnni (clang enforces this strictly; release gets it via -march=native,
# but the debug build has no -march=native so it must be passed explicitly).
build/math/ternary_matmul_packed_vnni256.o: src/math/ternary_matmul_packed_vnni256.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(if $(filter 1,$(_HAS_AVX512VNNI)),-mavx512vnni -mavx512vl) -c -o $@ $<

# ── Portable multiversioning: per-TU ISA flags (x86-64 dist) ───────────────
#
# So the bulk can compile at a portable baseline (DIST_MARCH) while AVX2 /
# AVX-512 / VNNI still light up at runtime, each SIMD kernel TU carries its own
# ISA flag here. The ops behind simd_dispatch's function pointers (ternary
# matmul, rmsnorm, softmax, elementwise, unpack, KV int4, and the tiled GEMM's
# tiles, picked by which tn_vec_dot it chose) are chosen by cpu->* checks, so
# they are only CALLED where supported: their TUs always get the AVX2 /
# AVX-512 flags. These flags are additive and harmless under -march=native.
AVX2_TUS := math/ternary_matmul_avx2 math/ternary_matmul_packed_avx2 \
            math/elementwise_avx2 math/rmsnorm_avx2 math/softmax_avx2 \
            core/unpack_avx2 math/kvq4_avx2 math/kvq8_avx2 math/gemm_tiled_avx2 \
            math/attn_tile_avx2
AVX2_OBJS := $(addprefix build/,$(addsuffix .o,$(AVX2_TUS)))

AVX512_TUS := math/ternary_matmul_packed_avx512 math/ternary_matmul_lut_avx512bw \
              math/elementwise_avx512 math/gemm_tiled_avx512 math/attn_tile_avx512 \
              math/rmsnorm_avx512 math/softmax_avx512 math/kvq4_avx512 math/kvq8_avx512
AVX512_OBJS := $(addprefix build/,$(addsuffix .o,$(AVX512_TUS)))

$(AVX2_OBJS): build/%.o: src/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(ISA_AVX2) -c -o $@ $<

$(AVX512_OBJS): build/%.o: src/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(ISA_AVX512) -c -o $@ $<

# The kernels the forward pass calls directly (KERNEL_TUS, listed with the
# sources above) choose their SIMD path at compile time. A -march=native
# build compiles them once, for the build host's CPU. The portable build
# (KERNEL_COPIES=1) compiles each three times on x86-64, at the baseline,
# with ISA_AVX2 and with ISA_AVX512, and twice on AArch64, at the baseline
# and with ISA_DOTPROD, renamed by math/kernel_copies.h, and
# math/kernel_dispatch.c calls the copy for the CPU it runs on.
KCOPY_DEFS = -include math/kernel_copies.h -DTN_KERNEL_COPY=$(1)
NO_CONTRACT = $(if $(filter $(1),$(NO_FMA_CONTRACT_TUS)),-ffp-contract=off)
ifeq ($(KERNEL_COPIES),1)
$(KCOPY_OBJS_BASE): build/%.base.o: src/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(call NO_CONTRACT,$*) $(call KCOPY_DEFS,1) -c -o $@ $<

$(KCOPY_OBJS_AVX2): build/%.avx2.o: src/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(ISA_AVX2) $(call NO_CONTRACT,$*) $(call KCOPY_DEFS,2) -c -o $@ $<

$(KCOPY_OBJS_AVX512): build/%.avx512.o: src/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(ISA_AVX512) $(call NO_CONTRACT,$*) $(call KCOPY_DEFS,3) -c -o $@ $<

$(KCOPY_OBJS_DOTPROD): build/%.dotprod.o: src/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(ISA_DOTPROD) $(call NO_CONTRACT,$*) $(call KCOPY_DEFS,2) -c -o $@ $<

# The ternary dotprod kernel: simd_dispatch calls it only on a CPU with
# dotprod (cpu->arm_dotprod).
build/math/ternary_matmul_packed_dotprod.o: src/math/ternary_matmul_packed_dotprod.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(ISA_DOTPROD) -c -o $@ $<

build/math/kernel_dispatch.o: src/math/kernel_dispatch.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -DTN_KERNEL_DISPATCH -c -o $@ $<
else
# In the sanitizer variant (CFLAGS with -O0: make test, make debug) the kernels build at -O1,
# ASan's own recommended level: their intrinsics at -O0 made test_batch_core_preempt 2.5
# times slower (row 1-31), and a loaded host held make test for hours. ASan and UBSan check
# them as before.
KERNEL_OPT = $(if $(filter -O0,$(CFLAGS)),-O1)
$(KERNEL_OBJS): build/%.o: src/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(KERNEL_OPT) $(call NO_CONTRACT,$*) -c -o $@ $<
endif

# core/isa_need.c records the ISA the build's global flags allow (every TU
# that gets more checks the CPU first); core/isa_check.c compares it with the
# CPU before main, so it is built for plain x86-64 and runs on any x86 CPU.
ifneq ($(filter x86_64 amd64,$(UNAME_M)),)
build/core/isa_check.o: src/core/isa_check.c
	@mkdir -p $(dir $@)
	$(CC) $(filter-out -march=% -mtune=%,$(CFLAGS)) -march=x86-64 -mtune=generic -mno-avx -c -o $@ $<
endif

# RISC-V vector kernels: this file alone is built for RVV 1.0 with Zvfhmin;
# its callers check tn_cpu_use_rvv() first.  Elsewhere it compiles empty.
ifneq ($(RISCV64),)
build/math/matmul_rvv.o: src/math/matmul_rvv.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -march=rv64gcv_zvfhmin -c -o $@ $<
endif

# The dispatcher stays at the baseline ISA (no SIMD codegen in the always-run
# startup path). In the dist build, DISPATCH_DEFS=-DTN_FORCE_DISPATCH_ALL makes
# every runtime branch present even though this TU is compiled at x86-64-v2;
# the kernels it references are force-compiled above with their ISA flags.
DISPATCH_DEFS ?=
build/math/simd_dispatch.o: src/math/simd_dispatch.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(DISPATCH_DEFS) -c -o $@ $<

# quant/kquant.c must round like llama.cpp's quantizers (bit-identical
# files): no a*b+c fused into an FMA, which -march=native would allow.
# The trellis encoder and decoder must too: the encoder matches
# LookAtMyQuant's Viterbi and LDLQ bit for bit, and the decoder gives a row
# the same bits at any batch size (speculation and --parallel rely on it), as
# the IQ and K-quant prompt units (matmul_iq23, matmul_kq) must. So must the
# routed experts' row dots and activation (matmul_q6k, transformer/moe_experts):
# the MoE split's GPU expert cache reproduces their bits on the device, so a
# pick's output does not depend on which side ran it (row 5-245). math/q6k_amx
# reproduces matmul_q6k's row dot in its own unit, so it takes the same flag.
# -std=c99 (make and CMake alike) already forbids contraction in gcc; clang
# contracts within one expression (-ffp-contract=on) in any mode.
# The kernel TUs among them get the flag from the kernel rules (NO_CONTRACT);
# the others from the rule below. NB: not a target-specific CFLAGS +=, which
# release and debug drop: they run this make with CFLAGS= on its command line.
# check-contract shows each gets it.
NO_FMA_CONTRACT_TUS := math/matmul_trellis quant/rht quant/trellis_enc quant/trellis_ldlq \
                       quant/trellis quant/trellis_hessian math/matmul_iq23 math/matmul_kq \
                       math/matmul_q6k math/q6k_amx quant/kquant transformer/moe_experts
NO_CONTRACT_OBJS := $(addprefix build/,$(addsuffix .o,$(filter-out $(KERNEL_TUS),$(NO_FMA_CONTRACT_TUS))))
$(NO_CONTRACT_OBJS): build/%.o: src/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -ffp-contract=off -c -o $@ $<

# Each NO_FMA_CONTRACT_TUS file is compiled with -ffp-contract=off under
# make release's command-line CFLAGS: a dry run that takes each source as
# new (-W) and libxtc as built (-o: else -n still runs its recursive make).
# Nothing is built, so make test runs it first.
check-contract:
	@bad=0; for t in $(NO_FMA_CONTRACT_TUS); do \
	    line=$$($(MAKE) --no-print-directory -n -o $(XTC_LIB) -W src/$$t.c \
	            CFLAGS="$(CFLAGS_RELEASE)" build/$$t.o 2>/dev/null | grep -F "src/$$t.c"); \
	    case "$$line" in *-ffp-contract=off*) ;; \
	        *) echo "check-contract: build/$$t.o is not compiled with -ffp-contract=off"; bad=1;; esac; \
	 done; [ $$bad = 0 ] && echo "check-contract: $(words $(NO_FMA_CONTRACT_TUS)) files ok"

# The portable build compiles a TU at the baseline unless a rule gives it
# more, so a TU that picks an AVX2 or AVX-512 path at compile time and is in
# none of KERNEL_TUS, AVX2_TUS, AVX512_TUS or the DISPATCH_DEFS rules runs
# its scalar path in every released binary.  A dry run of make dist's rules
# for each such TU (as check-contract does) shows it gets an ISA flag.
# DIST_BASELINE_TUS stay at the baseline on purpose: isa_need records the
# baseline's own flags, gemm_tiled_neon guards NEON code, and the old
# vision path is single-threaded and due to be replaced.  x86-64 only;
# NB: CMake's DAVROS_KERNEL_SRCS must list the same kernel TUs.
DIST_BASELINE_TUS := core/isa_need math/gemm_tiled_neon multimodal/vision_encoder \
                     multimodal/vision_projector
DIST_ISA_MACROS := TN_HAS_(AVX2|AVX512[A-Z0-9]*|AVXVNNI)|__(AVX2|AVX512[A-Z0-9]*|F16C|FMA)__
DIST_ISA_GUARD := ^[[:space:]]*\#[[:space:]]*(el)?if.*($(DIST_ISA_MACROS))
# No copy of a kernel TU is built for these: the AVX-512 copy must run on a CPU without them.
DIST_NOCOPY_GUARD := ^[[:space:]]*\#[[:space:]]*(el)?if.*(AVX512(VNNI|VBMI|BF16|FP16)|AVXVNNI)
# The packages' version forms (tools/release/build-pkg.sh): a tag's names as
# they have always been, and a commit past its tag in a form each format
# accepts and sorts above the tag.
check-pkg-versions:
	@ok=1; chk() { got=$$(sh tools/release/build-pkg.sh versions "$$1"); \
	    [ "$$got" = "$$2" ] || { echo "check-pkg-versions: $$1 -> '$$got', want '$$2'"; ok=0; }; }; \
	 chk 1.0.0 "1.0.0 1.0.0 1.0.0"; \
	 chk 1.0.0-rc1 "1.0.0~rc1 1.0.0_rc1 1.0.0rc1"; \
	 chk 0.2.0-2216-g25ca304a0b12 \
	     "0.2.0+2216.g25ca304a0b12 0.2.0_git2216 0.2.0.r2216.g25ca304a0b12"; \
	 chk 1.0.0-rc1-5-g0123456789ab \
	     "1.0.0~rc1+5.g0123456789ab 1.0.0_rc1_git5 1.0.0rc1.r5.g0123456789ab"; \
	 [ $$ok = 1 ] && echo "check-pkg-versions: ok"

check-dist-isa:
	@[ -n "$(ISA_AVX2)" ] || { echo "check-dist-isa: not an x86-64 build, skipped"; exit 0; }; \
	 tus=$$(find src -name '*.c' ! -path 'src/gpu/*' ! -path 'src/cuda/*' ! -path 'src/ov/*' \
	        -exec grep -lE '$(DIST_ISA_GUARD)' {} + | sed 's,^src/,,; s,\.c$$,,' | sort); \
	 objs=; ws=; for t in $$tus; do \
	    case " $(DIST_BASELINE_TUS) " in *" $$t "*) continue;; esac; \
	    case " $(KERNEL_TUS) " in *" $$t "*) o=build/$$t.avx2.o;; *) o=build/$$t.o;; esac; \
	    objs="$$objs $$o"; ws="$$ws -W src/$$t.c"; done; \
	 lines=$$($(MAKE) --no-print-directory -n -k -o $(XTC_LIB) $$ws CFLAGS="$(CFLAGS_DIST)" \
	          $(DIST_ISA) KERNEL_COPIES=1 $$objs 2>/dev/null); \
	 bad=0; n=0; for o in $$objs; do \
	    t=$${o#build/}; t=$${t%.o}; t=$${t%.avx2}; n=$$((n + 1)); \
	    case "$$(printf '%s\n' "$$lines" | grep -F " src/$$t.c")" in \
	        *-mavx2*|*-mavx512*|*-mavxvnni*|*-DTN_FORCE_DISPATCH*) ;; \
	        *) echo "check-dist-isa: src/$$t.c picks AVX paths at compile time but make dist" \
	                "builds it only at the baseline (add it to KERNEL_TUS)"; bad=1;; esac; \
	 done; \
	 for t in $(KERNEL_TUS); do \
	    ! grep -HnE '$(DIST_NOCOPY_GUARD)' src/$$t.c || { bad=1; \
	        echo "check-dist-isa: src/$$t.c: no kernel copy is built with that ISA, so make dist" \
	             "drops the code (use a target attribute and a run-time check)"; }; done; \
	 [ $$bad = 0 ] && echo "check-dist-isa: $$n files ok"

# The portable build's own answer, on the CPU this runs on: tests/portable/vnni_reach.c linked with
# make dist's objects.  Run it after `make dist`, with the same CC and CXX (CI does).  The second
# run has VNNI turned off, so a VNNI host also checks that the kernels ask the CPU.
check-dist-vnni: dist
	$(MAKE) CFLAGS="$(CFLAGS_DIST)" LDFLAGS="$(LDFLAGS_DIST)" TLS=$(DIST_TLS) \
	        $(DIST_ISA) KERNEL_COPIES=$(DIST_KERNEL_COPIES) build/tests/dist_vnni_reach
	build/tests/dist_vnni_reach
	TN_CPU_DISABLE=avx512vnni build/tests/dist_vnni_reach

build/tests/dist_vnni_reach: tests/portable/vnni_reach.c $(LIB_OBJS) $(XTC_LIB)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@.o $<
	$(CXX) -o $@ $@.o $(LIB_OBJS) $(LDFLAGS_XTC) $(LDFLAGS)

# Calibration decides which backends to benchmark from the same macros.
build/core/calibration.o: src/core/calibration.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(DISPATCH_DEFS) -c -o $@ $<

# The banner's backend name reports the tier simd_dispatch picks.
build/math/cpu_features.o: src/math/cpu_features.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(DISPATCH_DEFS) -c -o $@ $<

# The tiled GEMM picks its AVX2 or AVX-512 tile (their own TUs, above) by
# which tn_vec_dot simd_dispatch chose, from the same macros.
build/math/gemm_tiled.o: src/math/gemm_tiled.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(DISPATCH_DEFS) -c -o $@ $<

# The attention tiles' entry points check for their AVX-512 forms the same way.
build/math/attn_tile.o: src/math/attn_tile.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(DISPATCH_DEFS) -c -o $@ $<

# ── CPU SIMD capability probing (shared by lib rules + test rules) ─────────
#
# Detect VNNI support at build time so we never pass -mavx512vnni or
# -mavxvnni to a CPU that doesn't have them (prevents SIGILL and Clang errors).
ifeq ($(UNAME_S),Linux)
  _HAS_AVX512VNNI := $(shell grep -qw avx512_vnni /proc/cpuinfo && echo 1 || echo 0)
  _HAS_AVXVNNI    := $(shell grep -qw avx_vnni    /proc/cpuinfo && echo 1 || echo 0)
else ifeq ($(UNAME_S),Darwin)
  _HAS_AVX512VNNI := $(shell sysctl -n hw.optional.avx512vnni 2>/dev/null || echo 0)
  _HAS_AVXVNNI    := $(shell sysctl -n hw.optional.avxvnni    2>/dev/null || echo 0)
else
  _HAS_AVX512VNNI := 0
  _HAS_AVXVNNI    := 0
endif

# ── Test binaries ──────────────────────────────────────────────────────────
SIMD_TEST_FLAGS :=
ifeq ($(_HAS_AVX512VNNI),1)
  SIMD_TEST_FLAGS += -mavx512vnni
endif
ifeq ($(_HAS_AVXVNNI),1)
  SIMD_TEST_FLAGS += -mavxvnni
endif

# This rule must appear BEFORE the generic pattern rule to take precedence.
build/tests/test_simd_vnni: tests/test_simd_vnni.c $(LIB_OBJS) $(XTC_LIB)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS_DEBUG) $(SIMD_TEST_FLAGS) -MF $@.d -c -o $@.o $<
	$(CXX) $(filter-out -std=% -MMD -MP,$(CFLAGS_DEBUG)) $(SIMD_TEST_FLAGS) -o $@ $@.o $(LIB_OBJS) $(LDFLAGS_XTC) $(LDFLAGS)

# The OpenVINO module's graph builder needs no OpenVINO runtime: the test
# links its two sources into the test alone (the module is a CMake build).
# The test's link finds davros's symbols in $(LIB_OBJS), so first the two
# sources link as the module links them, without sanitizers
# (MOD_DEFS_LINK): one that calls into davros fails here as the module's
# DLL does on Windows (row 4-43).
OV_GRAPH_OBJS := build/ov/ov_graph.o build/ov/ov_ir.o build/ov/ov_cache.o
build/ov/ov_graph_defs.so: src/ov/ov_graph.c src/ov/ov_ir.c src/ov/ov_cache.c $(OV_GRAPH_OBJS)
	@mkdir -p $(dir $@)
	$(CC) -std=c99 -Iinclude -D_POSIX_C_SOURCE=200809L $(OS_DEFS) -fPIC -shared $(MOD_DEFS_LINK) \
	    -o $@ src/ov/ov_graph.c src/ov/ov_ir.c src/ov/ov_cache.c -lm
build/tests/test_ov_graph: tests/test_ov_graph.c $(LIB_OBJS) $(XTC_LIB) $(OV_GRAPH_OBJS) \
                           build/ov/ov_graph_defs.so
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS_DEBUG) -MF $@.d -c -o $@.o $<
	$(CXX) $(filter-out -std=% -MMD -MP,$(CFLAGS_DEBUG)) -o $@ $@.o $(LIB_OBJS) $(OV_GRAPH_OBJS) $(LDFLAGS_XTC) $(LDFLAGS)

# When the library objects are a sanitizer build (last variant was `debug`),
# links that don't use CFLAGS_DEBUG still need the ASan/UBSan runtime.
# 2026-10-18: without this, `make debug && make test` failed to link
# test_api_server/test_q2k_matvec (undefined __asan_*/__ubsan_*); CI never hit
# it only because it runs release -> test -> debug.
SAN_LINK_FLAGS = $(if $(filter debug,$(shell cat $(BUILD_STAMP) 2>/dev/null)),$(SAN))

# test_api_server links C++ objects (chat_template.o) so must use g++ as linker.
# Compile the C test source with release flags to avoid sanitizer symbol mismatches.
build/tests/test_api_server: tests/test_api_server.c $(LIB_OBJS) $(XTC_LIB)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS_RELEASE) -c -o build/tests/test_api_server.o tests/test_api_server.c
	$(CXX) -o $@ build/tests/test_api_server.o $(LIB_OBJS) $(LDFLAGS_XTC) $(LDFLAGS) $(SAN_LINK_FLAGS)

# test_q2k_matvec: pure C test but links C++ chat_template.o; use CXX linker.
build/tests/test_q2k_matvec: tests/test_q2k_matvec.c $(LIB_OBJS) $(XTC_LIB)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS_RELEASE) -c -o build/tests/test_q2k_matvec.o tests/test_q2k_matvec.c
	$(CXX) -o $@ build/tests/test_q2k_matvec.o $(LIB_OBJS) $(LDFLAGS_XTC) $(LDFLAGS) $(SAN_LINK_FLAGS)

# Backend modules built for another ABI, against another TransformerWeights,
# by another davros version, and one built with this tree, next to the test
# binary that loads them (dv_backend_load looks in the executable's directory
# first). Same version define as the library objects the test links.
FAKE_MODS := $(patsubst %,build/tests/davros-fake%.so,abi size id ok old oldid prev abi11 abi12 abi13 abi16 abi17 abi18 abi19)
build/tests/davros-fake%.so: tests/modules/backend_fake_module.c include/backend/backend.h \
                             include/core/config.h include/core/weights.h include/core/moe_config.h \
                             $(VERSION_STAMP)
	@mkdir -p $(dir $@)
	$(CC) -std=c99 -Wall -Wextra -Iinclude $(filter -DDAVROS_VERSION=%,$(CFLAGS)) -DFAKE_KIND=FAKE_$* \
	    -D_POSIX_C_SOURCE=200809L -fPIC -shared -o $@ $< -pthread
build/tests/test_backend_load: $(FAKE_MODS)

# test_cu_nccl drives cuda/cu_nccl.c (plain C, no CUDA) against stand-in
# NCCL libraries beside it, without a GPU.
NCCL_FAKES := $(patsubst %,build/tests/libnccl-fake-%.so,ok old noabort fail)
build/tests/libnccl-fake-%.so: tests/modules/nccl_fake.c
	@mkdir -p $(dir $@)
	$(CC) -std=c99 -Wall -Wextra -DFAKE_NCCL=FAKE_$* -fPIC -shared -o $@ $<
build/tests/test_cu_nccl: tests/test_cu_nccl.c src/cuda/cu_nccl.c include/cuda/cu_nccl.h \
                          $(NCCL_FAKES) $(LIB_OBJS) $(XTC_LIB)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS_DEBUG) -MF $@.d -c -o $@.o $<
	$(CC) $(CFLAGS_DEBUG) -MF $@.nccl.d -c -o $@.nccl.o src/cuda/cu_nccl.c
	$(CXX) $(filter-out -std=% -MMD -MP,$(CFLAGS_DEBUG)) -o $@ $@.o $@.nccl.o $(LIB_OBJS) \
	    $(LDFLAGS_XTC) $(LDFLAGS)

# The Vulkan tests drive vk/vk_model directly: with VULKAN=1 they link the
# module's objects (and libvulkan) instead of loading the module; without
# it they build from the generic rule and skip.
ifeq ($(VULKAN),1)
VK_DIRECT_TESTS := build/tests/test_vk_model build/tests/test_vk_ops build/tests/test_vk_prefill
$(VK_DIRECT_TESTS): build/tests/%: tests/%.c $(LIB_OBJS) $(XTC_LIB) $(VK_TEST_OBJS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS_DEBUG) $(VK_CFLAGS) -MF $@.d -c -o $@.o $<
	$(CXX) $(filter-out -std=% -MMD -MP,$(CFLAGS_DEBUG)) -o $@ $@.o $(LIB_OBJS) $(VK_TEST_OBJS) $(LDFLAGS_XTC) $(LDFLAGS) $(VK_LIBS)
endif

# The CUDA tests drive cu_model directly: with CUDA=1 they link the module's
# objects (and the CUDA runtime); without it they build from the generic
# rule and skip.
ifeq ($(CUDA),1)
CU_DIRECT_TESTS := build/tests/test_cu_model build/tests/test_cu_ops build/tests/test_cu_prefill
$(CU_DIRECT_TESTS): build/tests/%: tests/%.c $(LIB_OBJS) $(XTC_LIB) $(CU_MOD_OBJS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS_DEBUG) $(CU_CFLAGS) -MF $@.d -c -o $@.o $<
	$(CXX) $(filter-out -std=% -MMD -MP,$(CFLAGS_DEBUG)) -o $@ $@.o $(LIB_OBJS) $(CU_MOD_OBJS) $(LDFLAGS_XTC) $(LDFLAGS) $(CU_LIBS)
else ifeq ($(HIP),1)
# With HIP=1 the same tests drive the HIP build of cu_model.
CU_DIRECT_TESTS := build/tests/test_cu_model build/tests/test_cu_ops build/tests/test_cu_prefill
$(CU_DIRECT_TESTS): build/tests/%: tests/%.c $(LIB_OBJS) $(XTC_LIB) $(HIP_MOD_OBJS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS_DEBUG) -DDAVROS_HAS_CUDA $(HIP_CFLAGS) -MF $@.d -c -o $@.o $<
	$(CXX) $(filter-out -std=% -MMD -MP,$(CFLAGS_DEBUG)) -o $@ $@.o $(LIB_OBJS) $(HIP_MOD_OBJS) $(LDFLAGS_XTC) $(LDFLAGS) $(HIP_LIBS)
endif

# Compiled as C, linked by the C++ driver: chat_template.o is C++, and clang's
# UBSan needs its C++ runtime (vptr checks) linked, which `clang -lstdc++`
# does not do (Ubuntu clang 18; 2026-11-12).
build/tests/%: tests/%.c $(LIB_OBJS) $(XTC_LIB)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS_DEBUG) -MF $@.d -c -o $@.o $<
	$(CXX) $(filter-out -std=% -MMD -MP,$(CFLAGS_DEBUG)) -o $@ $@.o $(LIB_OBJS) $(LDFLAGS_XTC) $(LDFLAGS)

# ── Convenience targets ────────────────────────────────────────────────────

# One-command demo: build, fetch a tiny dense GGUF (SmolLM2-135M-Instruct, F16,
# ~271 MB — tokenizer is embedded in the GGUF, so no separate file is needed),
# and run a deterministic prompt. Golden output: "The capital of France is Paris."
# The model is cached under models/ (gitignored); re-runs skip the download.
DEMO_MODEL = models/smollm2.gguf
DEMO_URL   = https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-f16.gguf

demo: release
	@mkdir -p models
	@if [ ! -f $(DEMO_MODEL) ]; then \
	    echo "=== Downloading SmolLM2-135M-Instruct (F16 GGUF, ~271 MB) ==="; \
	    if command -v curl >/dev/null 2>&1; then \
	        curl -fL --retry 3 -o $(DEMO_MODEL) "$(DEMO_URL)"; \
	    elif command -v wget >/dev/null 2>&1; then \
	        wget -O $(DEMO_MODEL) "$(DEMO_URL)"; \
	    else \
	        echo "ERROR: neither curl nor wget is available to download the demo model"; \
	        exit 1; \
	    fi; \
	else \
	    echo "=== Using cached model $(DEMO_MODEL) ==="; \
	fi
	@echo "=== Running demo: \"What is the capital of France?\" ==="
	@./$(TARGET) --model $(DEMO_MODEL) \
	    --prompt "What is the capital of France?" \
	    --max-tokens 50 --temperature 0 --threads 2

# Phase 22.2 — regenerates src/api/webui_bundle_generated.c from webui/dist/.
# Explicit, opt-in only: never part of `all`/`release`/`test`/`dist`, so
# ordinary builds and CI never need Node — the generated file is committed
# to git as the "prebuilt bundle" fallback. Run this after changing webui/src.
webui-bundle:
	npm --prefix webui ci
	npm --prefix webui run build
	@mkdir -p build/tools
	$(CC) -std=c99 -Wall -Wextra -Iinclude -o build/tools/gen_webui_bundle tools/gen_webui_bundle.c
	build/tools/gen_webui_bundle webui/dist src/api/webui_bundle_generated.c

# Phase 22.4 — regenerates design-QA reference screenshots (web UI via
# Playwright directly, CLI via `script` + xterm.js, see tools/screenshots/).
# Opt-in only: requires `npm install` in tools/screenshots/cli/ once, a
# running server for the webui capture, and the `release` binary for the
# CLI capture. Never part of `all`/`release`/`test`/CI.
screenshots:
	@echo "Run manually — see tools/screenshots/README.md for the exact steps"
	@echo "(starts a real server + drives Playwright; not automatable as a single target)."

test-packed: build/tests/test_packed_weights
	@echo "=== Running Phase 10 Packed Weight Tests ==="
	@build/tests/test_packed_weights
	@echo "=== Phase 10 Tests Passed ==="

# 2026-10-21: `make test` builds the library as the sanitizer (debug) variant.
# It used to link whatever objects existed -- on a fresh tree (CI) the default
# release flags -- so only the test drivers ran under ASan/UBSan, never the
# engine code they exercise. Sharing the `debug` variant means the usual
# release -> test -> debug sequence still rebuilds only once.
test: check-contract check-dist-isa check-pkg-versions
	$(call ensure_variant,debug)
	$(SAN_RUN) $(MAKE) CFLAGS="$(CFLAGS_DEBUG)" CXXFLAGS="$(CXXFLAGS_DEBUG)" \
	        LDFLAGS="$(LDFLAGS) $(SAN)" run-tests

# Each test binary runs under timeout(1) for TEST_TIMEOUT seconds (0: no limit), so one that
# stalls on a loaded host fails the run, named, instead of holding it for hours. Where
# timeout(1) is missing (stock macOS) the binaries run without a limit. An x86 host without
# AVX2 runs the scalar and AVX kernels, several times slower under ASan (meh's Xeon E5-2697 v2:
# test_prefill_dev 1176 s at load 1, past 1200 s at load 16), so its default is 3600 s.
TEST_TIMEOUT_AVX_ONLY := $(and $(filter x86_64,$(UNAME_M)),$(wildcard /proc/cpuinfo),\
                         $(shell grep -m1 -wq avx2 /proc/cpuinfo || echo 1))
TEST_TIMEOUT ?= $(if $(TEST_TIMEOUT_AVX_ONLY),3600,1200)
TEST_RUN := $(if $(filter-out 0,$(TEST_TIMEOUT)),\
                $(if $(shell command -v timeout),timeout $(TEST_TIMEOUT)))
# test_run <command>: runs it under TEST_RUN; a timeout (status 124) names the command.
define test_run
$(if $(TEST_RUN),$(TEST_RUN) $(1); rc=$$?; [ $$rc -ne 124 ] || \
    echo "FAIL: $(1) timed out after $(TEST_TIMEOUT) s (TEST_TIMEOUT)"; [ $$rc -eq 0 ],$(1))
endef

run-tests: $(LIB_OBJS) $(XTC_LIB) $(TEST_BINS) $(if $(filter 1,$(VULKAN)),$(VK_MOD)) $(if $(filter 1,$(CUDA)),$(CU_MOD)) $(if $(filter 1,$(HIP)),$(HIP_MOD))
	@echo "=== Running tests ==="
	@for t in $(TEST_BINS); do echo "--- $$t ---"; \
	    LSAN_OPTIONS="suppressions=$(CURDIR)/tests/lsan.supp:$$LSAN_OPTIONS" \
	    $(call test_run,$$t) || exit 1; done
	@echo "--- build/tests/test_fit_measure (DAVROS_MOE_FUSED=0: the per-row MoE fallback) ---"; \
	    DAVROS_MOE_FUSED=0 LSAN_OPTIONS="suppressions=$(CURDIR)/tests/lsan.supp:$$LSAN_OPTIONS" \
	    $(call test_run,build/tests/test_fit_measure) || exit 1
	@echo "--- tools/test_eval_sets.py ---"; python3 tools/test_eval_sets.py
	@echo "--- tools/test_agent_sessions.py ---"; python3 tools/test_agent_sessions.py
	@echo "=== All tests passed ==="

# TS-5.3: TSan run, scoped to the highest-value concurrency surfaces (thread
# pool, parallel matmul dispatch, the API server's generation_mutex trylock
# semantics) rather than the full suite, since most tests are single-threaded
# and add nothing here. Rebuilds $(LIB_OBJS) under -fsanitize=thread (reusing
# the same per-file ISA rules as release/debug/dist via ensure_variant, since
# they already key off the ambient CFLAGS) then links each target test's
# driver file directly with CFLAGS_TSAN/LDFLAGS_TSAN -- the generic
# build/tests/% rule hardcodes CFLAGS_DEBUG (ASan/UBSan) for the driver file,
# which cannot be linked into a TSan binary.
# ── Deterministic simulation (ROADMAP Stage 2.5) ─────────────────────────────
# `make check-dst [DST_SEEDS=200]`: the engine proc and the device workers
# (src/engine/engine.c and device_worker.c, compiled again against a libxtc
# built --with-io-backend=sim) run under libxtc's single-thread
# deterministic scheduler, the workers' completions at seeded virtual times,
# with seeded requests, kills and cancels; tests/dst/engine.c checks its
# invariants per seed. `make check-dst-bugs` builds each planted engine bug
# (DAVROS_DST_INJECT_BUG=n) and requires the sweep to catch it (bug 8: a
# ROOM message resends nothing, so a hand-back to a full mailbox waits forever; bug 9: a GPU
# stage is collected without waiting for its fence; bug 10: kick_device rotates its first
# group per call, which starves a group in the runs without fences, with two groups only
# (three or more rotate through every group), so it runs with DST_SHAPE=2x2, and the
# sweep's replays (tests/dst/engine.c REPLAYS) catch it at 3x2 and 4x2; bug 11: the queue
# ignores "priority"; bug 12: kick_device tries the first two groups only, so a third group's
# jobs never finish; bug 13: the hang watchdog times an exclusive job
# from its submit and ignores its progress; bug 15: a batched job's checkpoint read comes back
# and the engine drops it, so the job is never added back to the core); bugs 7 and 14 are in
# tests/dst/fake_core.c (a preempted job is dropped; --admission reserve admits as estimate).
DST_SEEDS   ?= 200
# Outside build/: ensure_variant wipes build/ on a variant switch, and the
# sim libxtc does not depend on the variant.
DST_BUILD   := build-dst$(if $(filter 1,$(XTC_SCHED_POLICY)),/sched)
XTC_SIM_BUILD := $(DST_BUILD)/xtc
# The sim build is installed into a prefix of its own (libxtc-sim.a,
# xtc-sim.pc and the public headers only), and the DST compiles and links
# against that prefix alone, as a consumer of an installed libxtc-sim
# would: an include of one of libxtc's internal headers fails to build.
XTC_SIM_PREFIX := $(abspath $(DST_BUILD))/xtc-inst
XTC_SIM_LIB := $(XTC_SIM_PREFIX)/lib/libxtc-sim.a
XTC_SIM_PC  := PKG_CONFIG_PATH=$(XTC_SIM_PREFIX)/lib/pkgconfig pkg-config --static
DST_CFLAGS  := -std=c99 -Wall -Wextra -Wpedantic -Iinclude -D_POSIX_C_SOURCE=200809L $(OS_DEFS) -g -O1 \
               $(SAN)
# The sim libxtc's headers, -isystem as the main build's XTC_INC: they are C11
# (xtc_sync.h and xtc_thread.h both typedef xtc_notify_t), and the DST objects
# build at -std=c99 -Wpedantic.
DST_XTC_CFLAGS = $$($(XTC_SIM_PC) --cflags xtc-sim | sed -E 's/(^| )-I/\1-isystem /g')
# The objects that include libxtc headers are rebuilt against the sim build
# (engine) or left out (server, runtime, the --isolate-engine process's
# transport): the rest never see xtc_config.h.
# The CLI app and the modes that run through it (cli_app.o calls the
# server's api_engine_set_loop) are left out too: only main.o calls them.
DST_OBJS    := $(filter-out build/engine/engine.o build/engine/engine_link.o build/engine/device_worker.o \
               build/api/http_server.o \
               build/api/conn_io.o build/runtime/xtc_rt.o build/engine/batch_core.o build/cli/batch_cmd.o \
               build/api/engine_child.o build/cli/cli_app.o build/cli/repl.o build/cli/eval_cmd.o \
               build/cli/quantize_cmd.o build/agent/agent_loop.o,$(LIB_OBJS))

# Accel support as in the real build (Linux, FreeBSD), so the engine's GPU
# fence waiter parks in xtc_accel_wait_fence on the fake core's fences. A
# change of these options reconfigures (conf.stamp).
XTC_SIM_CONF := --with-tls=none $(if $(ACCEL_OS),--with-accel=auto,--with-accel=no) \
                --with-io-backend=sim $(if $(filter 1,$(XTC_SCHED_POLICY)),--enable-sched-policy)
$(XTC_SIM_BUILD)/conf.stamp: FORCE
	@mkdir -p $(XTC_SIM_BUILD)
	@echo '$(XTC_SIM_CONF)' | cmp -s - $@ || echo '$(XTC_SIM_CONF)' > $@

$(XTC_SIM_LIB): $(XTC_SRC)/dist/configure $(XTC_SIM_BUILD)/conf.stamp
	@mkdir -p $(XTC_SIM_BUILD)
	cd $(XTC_SIM_BUILD) && CC="$(CC)" CFLAGS="-g -O1 $(SAN)" \
	    LDFLAGS="$(SAN)" \
	    $(abspath $(XTC_SRC))/dist/configure $(XTC_SIM_CONF) --prefix=$(XTC_SIM_PREFIX) \
	    > configure.log 2>&1 || { tail -20 configure.log >&2; exit 1; }
	$(MAKE) -C $(XTC_SIM_BUILD) install > $(XTC_SIM_BUILD)/make.log 2>&1 || { tail -20 $(XTC_SIM_BUILD)/make.log >&2; exit 1; }

# tests/dst/fake_core.c stands in for the batch core: 2 to 4 parts on as
# many devices, 2 groups up to one per part, no model.
DST_XTC_SRCS := src/engine/engine.c src/engine/engine_link.c src/engine/device_worker.c \
                src/api/conn_io.c tests/dst/fake_core.c

# Compiled as C, linked by the C++ driver, as the test binaries are: chat_template.o is C++, and
# clang's UBSan needs its C++ runtime (vptr checks), which `clang ... -lstdc++` does not link
# (Ubuntu clang 18, 2026-12-01). g++ would compile .c sources as C++, so each is compiled first.
$(DST_BUILD)/engine_bug%: tests/dst/engine.c $(DST_XTC_SRCS) $(XTC_SIM_LIB) FORCE_DST_OBJS
	@mkdir -p $@.o.d
	for src in tests/dst/engine.c $(DST_XTC_SRCS); do \
	    $(CC) $(DST_CFLAGS) $(DST_XTC_CFLAGS) \
	        $(if $(filter-out 0,$*),-DDAVROS_DST_INJECT_BUG=$*) \
	        -c -o $@.o.d/$$(echo $$src | tr / _).o $$src || exit 1; \
	done
	$(CXX) $(filter-out -std=% -Wpedantic,$(DST_CFLAGS)) -o $@ \
	    $(foreach src,tests/dst/engine.c $(DST_XTC_SRCS),$@.o.d/$(subst /,_,$(src)).o) $(DST_OBJS) \
	    $$($(XTC_SIM_PC) --libs xtc-sim) -pthread -lm $(LDL) $(SAN)

# The disk store's server and writer (src/kv_cache/kvstore.c, kv_disk.c
# and file_io.c, compiled again against the sim libxtc) beside seeded
# clients, writer and server kills (tests/dst/kvstore.c, row 2-33). Bugs 16-21
# are the store's (DAVROS_DST_INJECT_BUG in kvstore.c and kv_disk.c). The
# engine's sources (DST_XTC_SRCS) link in only to resolve DST_OBJS.
DST_KV_SRCS := src/kv_cache/kvstore.c src/kv_cache/kv_disk.c src/runtime/file_io.c $(DST_XTC_SRCS)
DST_KV_OBJS := $(filter-out $(patsubst src/%.c,build/%.o,$(DST_KV_SRCS)),$(DST_OBJS))
$(DST_BUILD)/kvstore_bug%: tests/dst/kvstore.c $(DST_KV_SRCS) $(XTC_SIM_LIB) FORCE_DST_OBJS
	@mkdir -p $@.o.d
	for src in tests/dst/kvstore.c $(DST_KV_SRCS); do \
	    $(CC) $(DST_CFLAGS) $(DST_XTC_CFLAGS) \
	        $(if $(filter-out 0,$*),-DDAVROS_DST_INJECT_BUG=$*) \
	        -c -o $@.o.d/$$(echo $$src | tr / _).o $$src || exit 1; \
	done
	$(CXX) $(filter-out -std=% -Wpedantic,$(DST_CFLAGS)) -o $@ \
	    $(foreach src,tests/dst/kvstore.c $(DST_KV_SRCS),$@.o.d/$(subst /,_,$(src)).o) \
	    $(DST_KV_OBJS) $$($(XTC_SIM_PC) --libs xtc-sim) -pthread -lm $(LDL) $(SAN)

.PHONY: FORCE_DST_OBJS check-dst check-dst-bugs check-eval check-contract check-dist-isa check-dist-vnni check-pkg-versions
FORCE_DST_OBJS:
	@$(MAKE) --no-print-directory test-objs >/dev/null

test-objs:
	$(call ensure_variant,debug)
	$(MAKE) CFLAGS="$(CFLAGS_DEBUG)" CXXFLAGS="$(CXXFLAGS_DEBUG)" $(LIB_OBJS)

check-dst: $(DST_BUILD)/engine_bug0 $(DST_BUILD)/kvstore_bug0
	$(DST_BUILD)/engine_bug0 $(DST_SEEDS)
	DST_LINK=1 $(DST_BUILD)/engine_bug0 $(DST_SEEDS)
	DST_KV_DIR=$(DST_BUILD)/kvstore-dir $(DST_BUILD)/kvstore_bug0 $(DST_SEEDS)

# `make check-eval [EVAL="tests/eval/x.json ..."]` (ROADMAP 1.8): the
# release binary against llama.cpp's top-logprob vectors for every fixture
# whose model is on this host (tests/check_eval.sh, docs/EVAL.md).
check-eval: release
	bash tests/check_eval.sh $(EVAL)

DST_BUGS := 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15
# The disk store's (tests/dst/kvstore.c): 16 a 'D' taken from any sender, 17 the writer's
# DOWN keeps its writes pending, 18 a failed write counted as a put, 19 a load skips the
# chunk hashes (caught in the torn/corrupt I/O runs), 20 a put ignores the budget, 21
# kvstore_put_abort keeps its bytes, 22 a 'P' or 'D' a dead server never saw is freed unread,
# 23 a scan skips the header hash (caught by S6 through the DST's model_key flips, row 3-104).
DST_KV_BUGS := 16 17 18 19 20 21 22 23
# The engine link's (src/engine/engine_link.c, under DST_LINK=1): 24 a job the server saw start
# goes to the next child, 25 held jobs go to the next child newest first, 26 a child's death
# leaves its unstarted jobs in it, 27 a child's death keeps its last snapshot, 28 a refusal
# the engine process queues as a frame's first record is overwritten by the frame's stamp.
DST_LINK_BUGS := 24 25 26 27 28
check-dst-bugs: $(XTC_SIM_LIB)
	@for b in $(DST_BUGS); do \
	    $(MAKE) --no-print-directory $(DST_BUILD)/engine_bug$$b >/dev/null || exit 1; \
	    shape=; [ $$b = 10 ] && shape=2x2; \
	    if DST_SHAPE=$$shape $(DST_BUILD)/engine_bug$$b $(DST_SEEDS) > $(DST_BUILD)/bug$$b.log 2>&1; then \
	        echo "planted bug $$b: NOT caught in $(DST_SEEDS) seeds"; exit 1; \
	    else echo "planted bug $$b: caught -- $$(grep -m1 FAIL $(DST_BUILD)/bug$$b.log)"; fi; \
	done
	@for b in $(DST_LINK_BUGS); do \
	    $(MAKE) --no-print-directory $(DST_BUILD)/engine_bug$$b >/dev/null || exit 1; \
	    if DST_LINK=1 $(DST_BUILD)/engine_bug$$b $(DST_SEEDS) > $(DST_BUILD)/bug$$b.log 2>&1; then \
	        echo "planted bug $$b: NOT caught in $(DST_SEEDS) seeds"; exit 1; \
	    else echo "planted bug $$b: caught -- $$(grep -m1 FAIL $(DST_BUILD)/bug$$b.log)"; fi; \
	done
	@for b in $(DST_KV_BUGS); do \
	    $(MAKE) --no-print-directory $(DST_BUILD)/kvstore_bug$$b >/dev/null || exit 1; \
	    if DST_KV_DIR=$(DST_BUILD)/kvstore-dir $(DST_BUILD)/kvstore_bug$$b $(DST_SEEDS) \
	            > $(DST_BUILD)/kvbug$$b.log 2>&1; then \
	        echo "planted bug $$b: NOT caught in $(DST_SEEDS) seeds"; exit 1; \
	    else echo "planted bug $$b: caught -- $$(grep -m1 -E '^FAIL|^SUMMARY' $(DST_BUILD)/kvbug$$b.log)"; fi; \
	done

TSAN_TESTS = audit_threadpool_stress test_model_registry test_lora_registry test_threading test_moe_experts test_api_server test_q4k_x8_matmul test_q2_0_matmul test_forward test_forward_reentrant test_tensor_rpc test_update_check test_batch_core_preempt test_metrics test_rt_stats test_log test_startup_paths test_mmap

test-tsan:
	$(call ensure_variant,tsan)
	$(MAKE) CFLAGS="$(CFLAGS_TSAN)" CXXFLAGS="$(CXXFLAGS_TSAN)" objs $(XTC_LIB)
	@mkdir -p build/tests
	@status=0; \
	for t in $(TSAN_TESTS); do \
		echo "=== Building $$t under TSan ==="; \
		$(CC) $(CFLAGS_TSAN) -c -o build/tests/$$t.tsan.o tests/$$t.c || exit 1; \
		$(CXX) -o build/tests/$$t.tsan build/tests/$$t.tsan.o $(LIB_OBJS) $(LDFLAGS_XTC) $(LDFLAGS_TSAN) || exit 1; \
		echo "=== Running $$t under TSan ==="; \
		TSAN_OPTIONS="halt_on_error=0 exitcode=1" $(call test_run,./build/tests/$$t.tsan) || status=1; \
	done; \
	if [ $$status -eq 0 ]; then echo "=== TSan: no races reported ==="; \
	else echo "=== TSan: races reported, see output above ==="; fi; \
	exit $$status

# ── Fuzzing (row 1-21) ───────────────────────────────────────────────────────────
# `make fuzz CC=clang` builds a libFuzzer binary per harness of tests/fuzz/
# (build/fuzz/fuzz_<target>), every object instrumented for coverage and
# under ASan and UBSan; tests/fuzz/README.md says how to run a campaign.
# The same harness files build without libFuzzer as replay binaries
# (build/tests/fuzz/fuzz_<target>, part of TEST_BINS), which `make test`
# runs over the committed corpora with gcc or clang. A variant of its own,
# as test-tsan: the fuzzer instrumentation must reach every object.
FUZZ_SRCS := $(wildcard tests/fuzz/fuzz_*.c)
FUZZ_BINS := $(patsubst tests/fuzz/%.c, build/fuzz/%, $(FUZZ_SRCS))
FUZZ_SAN  := -fsanitize=fuzzer-no-link,address,undefined -fno-sanitize-recover=undefined
CFLAGS_FUZZ   = $(CFLAGS_COMMON)   -g -O1 $(MARCH_NATIVE) $(FUZZ_SAN) $(DAVROS_VERSION_DEF)
CXXFLAGS_FUZZ = $(CXXFLAGS_COMMON) -g -O1 $(MARCH_NATIVE) $(FUZZ_SAN) $(DAVROS_VERSION_DEF)
# clang's C++ driver for the link (the C++ objects need its runtime).
FUZZ_CXX ?= $(if $(filter g++,$(CXX)),clang++,$(CXX))

fuzz:
	@$(CC) --version 2>/dev/null | head -1 | grep -q clang || \
	    { echo "make fuzz needs clang (libFuzzer): make fuzz CC=clang" >&2; exit 1; }
	$(call ensure_variant,fuzz)
	$(MAKE) CXX=$(FUZZ_CXX) CFLAGS="$(CFLAGS_FUZZ)" CXXFLAGS="$(CXXFLAGS_FUZZ)" \
	        LDFLAGS="$(LDFLAGS) -fsanitize=address,undefined" fuzz-bins

fuzz-bins: $(FUZZ_BINS)

build/fuzz/%: tests/fuzz/%.c $(LIB_OBJS) $(XTC_LIB)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -DDAVROS_LIBFUZZER -MF $@.d -c -o $@.o $<
	$(CXX) $(filter-out -std=% -MMD -MP,$(CFLAGS)) -fsanitize=fuzzer -o $@ $@.o $(LIB_OBJS) \
	    $(LDFLAGS_XTC) $(LDFLAGS)

# TS-5.5: line/branch coverage of library code, from the real test suite.
# Requires lcov (genhtml). Uses ensure_variant like release/debug/dist/tsan
# so switching from a non-instrumented build doesn't link stale objects.
# 2026-10-21: runs `run-tests`, not `test` -- `test` now switches to the debug
# variant, which would wipe the coverage objects (CI reported 40 lines covered).
# lcov 2.x stops on faults that 1.x passed over: an exclude pattern that matched nothing
# (unused; 1.x rejects that class), and, with gcc 15, lines and branches whose counts do not
# agree, in libstdc++'s headers and in ours (mismatch, inconsistent).
LCOV_IGNORE = $(if $(shell lcov --version 2>/dev/null | grep -E 'version [2-9]'),\
                --ignore-errors unused$(comma)mismatch$(comma)inconsistent)
coverage:
	$(call ensure_variant,coverage)
	$(MAKE) CFLAGS="$(CFLAGS_COVERAGE)" CXXFLAGS="$(CXXFLAGS_COVERAGE)" LDFLAGS="$(LDFLAGS) --coverage" run-tests
	@mkdir -p build/coverage
	lcov --capture --directory build --output-file build/coverage/coverage_raw.info --rc lcov_branch_coverage=1 $(LCOV_IGNORE)
	lcov --remove build/coverage/coverage_raw.info '/usr/*' '*/tests/*' --output-file build/coverage/coverage.info --rc lcov_branch_coverage=1 $(LCOV_IGNORE)
	genhtml build/coverage/coverage.info --output-directory build/coverage/html --rc lcov_branch_coverage=1 $(LCOV_IGNORE)
	@echo "=== Coverage summary ==="
	lcov --summary build/coverage/coverage.info --rc lcov_branch_coverage=1 $(LCOV_IGNORE)
	@echo "=== HTML report: build/coverage/html/index.html ==="

bench: $(LIB_OBJS) $(XTC_LIB) tools/bench_simd.c
	@mkdir -p build/tools
	$(CC) $(CFLAGS_RELEASE) $(SIMD_TEST_FLAGS) -o build/tools/bench_simd \
	    tools/bench_simd.c $(LIB_OBJS) $(LDFLAGS_XTC) $(LDFLAGS) -lstdc++
	@echo "=== Running Phase 16-S SIMD Microbenchmarks ==="
	@build/tools/bench_simd

build/tools/bench_full: $(LIB_OBJS) $(XTC_LIB) tools/bench_full.c
	@mkdir -p build/tools
	$(CC) $(CFLAGS_RELEASE) -mavx512vnni -mavxvnni -o $@ \
	    tools/bench_full.c $(LIB_OBJS) $(LDFLAGS_XTC) $(LDFLAGS)

# Two sources of one model (a .gguf, a Hugging Face directory) load the same
# model: equal token ids, greedy ids and logits within --tol.
#   make src-compare SRC_A=<a> SRC_B=<b>
build/tools/src_compare: $(LIB_OBJS) $(XTC_LIB) tools/src_compare.c
	@mkdir -p build/tools
	$(CC) $(CFLAGS_RELEASE) -o build/tools/src_compare.o -c tools/src_compare.c
	$(CXX) -o $@ build/tools/src_compare.o $(LIB_OBJS) $(LDFLAGS_XTC) $(LDFLAGS)

src-compare: build/tools/src_compare
	build/tools/src_compare $(SRC_A) $(SRC_B)

# Prompt processing and decode speed in process (llama-bench's pp/tg):
#   build/tools/bench_pp <model.gguf> --pp 512 --tg 64 --threads 8
build/tools/bench_pp: $(LIB_OBJS) $(XTC_LIB) tools/bench_pp.c
	@mkdir -p build/tools
	$(CC) $(CFLAGS_RELEASE) -o build/tools/bench_pp.o -c tools/bench_pp.c
	$(CXX) -o $@ build/tools/bench_pp.o $(LIB_OBJS) $(LDFLAGS_XTC) $(LDFLAGS)

# llama-perplexity's --kl-divergence on any backend (tools/kl_divergence.c):
#   build/tools/kl_divergence <model> --text <file> --save <base>
#   build/tools/kl_divergence <model> --device cuda --base <base>
# (DAVROS_BACKEND_PATH=$PWD/build finds a module built with CUDA=1.)
build/tools/kl_divergence: $(LIB_OBJS) $(XTC_LIB) tools/kl_divergence.c
	@mkdir -p build/tools
	$(CC) $(CFLAGS_RELEASE) -o build/tools/kl_divergence.o -c tools/kl_divergence.c
	$(CXX) -o $@ build/tools/kl_divergence.o $(LIB_OBJS) $(LDFLAGS_XTC) $(LDFLAGS)

# The fit mode's proxy per tensor and type (docs/reports/fit-*.md):
#   make fit-proxy-dump FIT_MODEL=<model> [FIT_IMATRIX=<imatrix.gguf>]
build/tools/fit_proxy_dump: $(LIB_OBJS) $(XTC_LIB) tools/fit_proxy_dump.c
	@mkdir -p build/tools
	$(CC) $(CFLAGS_RELEASE) -o build/tools/fit_proxy_dump.o -c tools/fit_proxy_dump.c
	$(CXX) -o $@ build/tools/fit_proxy_dump.o $(LIB_OBJS) $(LDFLAGS_XTC) $(LDFLAGS)

fit-proxy-dump: build/tools/fit_proxy_dump
	build/tools/fit_proxy_dump $(FIT_MODEL) $(FIT_IMATRIX)

# Grammar-mask step time on a real vocabulary (old decode vs trie walk vs
# GBNF): make bench-grammar BENCH_MODEL=models/smollm2.gguf
BENCH_MODEL ?= models/smollm2.gguf
bench-grammar: $(LIB_OBJS) $(XTC_LIB) tools/bench_grammar_mask.c
	@mkdir -p build/tools
	$(CC) $(CFLAGS_RELEASE) -o build/tools/bench_grammar_mask.o -c tools/bench_grammar_mask.c
	$(CXX) -o build/tools/bench_grammar_mask build/tools/bench_grammar_mask.o \
	    $(LIB_OBJS) $(LDFLAGS_XTC) $(LDFLAGS)
	build/tools/bench_grammar_mask $(BENCH_MODEL)

# Q2_0 VNNI kernel A/B micro-benchmark (ref vs optimized row dot in one
# binary — see docs/architecture/CEILING_CALCULATION.md §7 option A)
bench-q2: $(LIB_OBJS) $(XTC_LIB) tools/bench_q2_0.c
	@mkdir -p build/tools
	$(CC) $(CFLAGS_RELEASE) -o build/tools/bench_q2_0 \
	    tools/bench_q2_0.c $(LIB_OBJS) $(LDFLAGS_XTC) $(LDFLAGS) -lstdc++
	@build/tools/bench_q2_0

# NPU (Level Zero VPU) command-queue round trip through a persistent waiter
# and an xtc_future: make npu-roundtrip L0_HEADERS=<prefix with
# include/level_zero>. Loads the L0 loader at run time; exits 77 without
# one or without a VPU.
L0_HEADERS ?= /usr
npu-roundtrip: $(XTC_LIB) tools/npu_roundtrip.c
	@mkdir -p build/tools
	$(CC) -std=c11 -Wall -Wextra -Wpedantic -D_POSIX_C_SOURCE=200809L -O2 -I$(L0_HEADERS)/include \
	    $(XTC_INC) -o build/tools/npu_roundtrip tools/npu_roundtrip.c $(LDFLAGS_XTC) $(LDFLAGS) -ldl
	build/tools/npu_roundtrip; rc=$$?; [ $$rc -eq 0 ] || [ $$rc -eq 77 ]

clean:
	rm -rf build build-dst $(TARGET)

# ── K-2 R-1: LTO + PGO build pipeline ─────────────────────────────────────
#
# Usage (3-step process):
#   make pgo-generate          ← build with -fprofile-generate
#   make pgo-run               ← run 3 warmup inferences to collect .gcda files
#   make pgo-build             ← rebuild with -fprofile-use + -flto=auto
#
# After `make pgo-build`, ./$(TARGET) is the fully optimised binary.
# PGO profile data is written to pgo_profiles/ directory.
# LTO enables cross-module inlining (e.g. quantize_row_to_i8 into matmul).
#
# Note: pgo-run requires models/bitnet-b1.58-2B-4T.bin to be present.

CFLAGS_PGO_GEN  = $(CFLAGS_COMMON) -O3 $(MARCH_NATIVE) -DNDEBUG \
                  -fprofile-generate=pgo_profiles
CFLAGS_PGO_USE  = $(CFLAGS_COMMON) -O3 $(MARCH_NATIVE) -DNDEBUG \
                  -fprofile-use=pgo_profiles -fprofile-correction \
                  -flto=auto -fno-fat-lto-objects
LDFLAGS_LTO     = $(LDFLAGS) -flto=auto

MODEL      = models/bitnet-b1.58-2B-4T.bin
TOKENIZER  = models/bitnet-b1.58-2B-4T_tokenizer_proper.bin
PGO_THREADS = 4
PGO_TOKENS  = 25

.PHONY: pgo-generate pgo-run pgo-build pgo-clean

pgo-generate:
	@echo "=== K-2 R-1: PGO Phase 1 — building with -fprofile-generate ==="
	@mkdir -p pgo_profiles
	$(MAKE) clean
	$(MAKE) CFLAGS="$(CFLAGS_PGO_GEN)" all
	@echo "=== PGO instrumented binary ready — run 'make pgo-run' next ==="

pgo-run:
	@echo "=== K-2 R-1: PGO Phase 2 — running 3 inference passes to collect profile ==="
	@if [ ! -f $(MODEL) ]; then echo "ERROR: $(MODEL) not found"; exit 1; fi
	./$(TARGET) --model $(MODEL) --tokenizer $(TOKENIZER) \
	    --prompt "What is the capital of France?" \
	    --threads $(PGO_THREADS) --max-tokens $(PGO_TOKENS) > /dev/null 2>&1
	./$(TARGET) --model $(MODEL) --tokenizer $(TOKENIZER) \
	    --prompt "Explain how DNA stores genetic information." \
	    --threads $(PGO_THREADS) --max-tokens $(PGO_TOKENS) > /dev/null 2>&1
	./$(TARGET) --model $(MODEL) --tokenizer $(TOKENIZER) \
	    --prompt "Describe the process of photosynthesis." \
	    --threads $(PGO_THREADS) --max-tokens $(PGO_TOKENS) > /dev/null 2>&1
	@echo "=== Profile data written to pgo_profiles/ — run 'make pgo-build' next ==="

pgo-build:
	@echo "=== K-2 R-1: PGO Phase 3 — rebuilding with -fprofile-use + -flto ==="
	$(MAKE) clean
	$(MAKE) CFLAGS="$(CFLAGS_PGO_USE)" LDFLAGS="$(LDFLAGS_LTO)" all
	@echo "=== LTO+PGO optimised binary built: ./$(TARGET) ==="

pgo-clean:
	rm -rf pgo_profiles

# Header dependency files written by $(DEPFLAGS) (absent on a clean tree).
-include $(OBJS:.o=.d) $(TEST_BINS:=.d) $(FUZZ_BINS:=.d) $(VK_MOD_OBJS:.o=.d) $(filter-out %.cu.o,$(CU_MOD_OBJS:.o=.d)) \
	$(filter-out %.cu.o,$(HIP_MOD_OBJS:.o=.d))
