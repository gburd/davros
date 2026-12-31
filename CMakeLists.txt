cmake_minimum_required(VERSION 3.12)
project(davros C CXX)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
# -std=c99, as the Makefile, not gnu99: gcc's GNU modes contract a * b + c
# into an FMA (-ffp-contract=fast) in every file, and the batch-invariant
# kernels (parallel_matmul.c, matmul_f16.c, ...) then give a row other bits
# alone than in a batch. In ISO C mode gcc contracts nothing, as with make.
set(CMAKE_C_EXTENSIONS OFF)
if(MSVC)
    # MSVC has no C99 mode, and libxtc's headers need C11 atomics (VS 17.5+).
    # Set before any target exists: targets copy these when created.
    set(CMAKE_C_STANDARD 11)
    add_compile_options($<$<AND:$<COMPILE_LANGUAGE:C>,$<C_COMPILER_ID:MSVC>>:/experimental:c11atomics>
                        $<$<COMPILE_LANGUAGE:C,CXX>:/utf-8>)
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS _CRT_NONSTDC_NO_DEPRECATE NOMINMAX)
    # Linux gives a thread 8 MiB of stack, Windows 1 MiB, and `davros fit`,
    # `--quantize` and a served model's load each keep a GGUFHeader (1.5 MB:
    # fixed metadata and tensor tables) on it. 8 MiB for every thread of
    # every executable, as on Linux (threads created with stack size 0 take
    # the image's reserve).
    add_link_options(/STACK:8388608)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---------------------------------------------------------------------------
# Architecture auto-detection
# Prevents ARM builds from receiving x86 SIMD flags (and vice versa).
# ---------------------------------------------------------------------------
if(CMAKE_SYSTEM_PROCESSOR MATCHES "(x86_64|AMD64|i[3-6]86)")
    set(DEFAULT_AVX2   ON)
    set(DEFAULT_AVX512 OFF)
    set(DEFAULT_NEON   OFF)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "(arm|aarch64|ARM64)")
    set(DEFAULT_AVX2   OFF)
    set(DEFAULT_AVX512 OFF)
    set(DEFAULT_NEON   ON)
else()
    set(DEFAULT_AVX2   OFF)
    set(DEFAULT_AVX512 OFF)
    set(DEFAULT_NEON   OFF)
endif()

option(ENABLE_AVX2   "Enable AVX2 SIMD kernels"    ${DEFAULT_AVX2})
option(ENABLE_AVX512 "Enable AVX-512 SIMD kernels"  ${DEFAULT_AVX512})
# Portable distribution build — mirrors the Makefile `dist` target: x86-64-v2
# baseline with per-file SIMD ISA so AVX2/AVX-512/VNNI light up at RUNTIME via
# simd_dispatch, plus static libstdc++/libgcc. The Makefile remains canonical
# for releases; this keeps CMake in sync (config rule). OFF by default so the
# security-audit CI (plain cmake) is unaffected.
option(DAVROS_DIST "Portable x86-64 or AArch64 build (static libstdc++, runtime SIMD dispatch)" OFF)

# Version string baked into the binary (parity with the Makefile). main.c
# stringifies it; falls back to "dev" when git is unavailable. A source
# tarball (make dist-src) carries it in a VERSION file instead.
if(EXISTS ${CMAKE_SOURCE_DIR}/VERSION)
    file(STRINGS ${CMAKE_SOURCE_DIR}/VERSION DAVROS_VERSION LIMIT_COUNT 1)
else()
    execute_process(COMMAND git describe --tags --match v[0-9]* --abbrev=12 --always --dirty
                    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
                    OUTPUT_VARIABLE DAVROS_VERSION OUTPUT_STRIP_TRAILING_WHITESPACE
                    ERROR_QUIET)
endif()
if(NOT DAVROS_VERSION)
    set(DAVROS_VERSION "dev")
endif()
add_compile_definitions(DAVROS_VERSION=${DAVROS_VERSION})
# Phase 38: forks/packagers point update notifications at their own releases.
set(DAVROS_UPDATE_REPO "" CACHE STRING "owner/name whose GitHub Releases drive update notices (empty = upstream)")
if(DAVROS_UPDATE_REPO)
    add_compile_definitions(DAVROS_UPDATE_REPO=${DAVROS_UPDATE_REPO})
endif()

# In the portable build the SIMD kernels carry their own ISA per-file, so keep
# the GLOBAL flags at the baseline (no project-wide -mavx2/-mavx512).
if(DAVROS_DIST)
    set(ENABLE_AVX2 OFF)
    set(ENABLE_AVX512 OFF)
endif()
option(ENABLE_NEON   "Enable ARM NEON SIMD kernels"  ${DEFAULT_NEON})
option(ENABLE_TESTS  "Build unit tests"              ON)

# ---------------------------------------------------------------------------
# Platform detection
# ---------------------------------------------------------------------------
if(WIN32)
    add_definitions(-DTN_WIN32=1 -DTN_POSIX=0)
else()
    add_definitions(-DTN_WIN32=0 -DTN_POSIX=1 -D_GNU_SOURCE)
endif()

# ---------------------------------------------------------------------------
# Include directories
# ---------------------------------------------------------------------------
include_directories(${CMAKE_SOURCE_DIR}/include)

# ---------------------------------------------------------------------------
# Threading (portable — works on Linux, macOS, Alpine, MinGW, MSVC)
# ---------------------------------------------------------------------------
find_package(Threads REQUIRED)
if(WIN32)
    set(DAVROS_LIBM "")   # the C runtime holds the math functions
    link_libraries(bcrypt)   # core/os_random.c: BCryptGenRandom
else()
    set(DAVROS_LIBM m)
endif()
# POSIX timers (timer_create, libxtc's preempt.c) live in librt on FreeBSD,
# as in the Makefile; glibc and macOS keep them in libc.
set(DAVROS_LIBRT "")
if(CMAKE_SYSTEM_NAME STREQUAL "FreeBSD")
    set(DAVROS_LIBRT rt)
endif()

# ---------------------------------------------------------------------------
# libxtc (third_party/libxtc submodule), built with its own dist/configure,
# out of source, like the Makefile. The ASan flavour backs the test targets,
# which compile the library sources with -fsanitize=address,undefined.
# ---------------------------------------------------------------------------
include(ExternalProject)
set(XTC_SRC ${CMAKE_SOURCE_DIR}/third_party/libxtc)
if(NOT EXISTS ${XTC_SRC}/dist/configure)
    message(FATAL_ERROR "libxtc sources missing: run  git submodule update --init third_party/libxtc")
endif()
# libxtc builds with GNU make, which is gmake on the BSDs (libxtc tests with
# gmake check there). BSD make also misreads the jobserver option that
# `cmake --build -jN` passes down from gmake, and fails at once.
set(DAVROS_XTC_MAKE make)
if(CMAKE_SYSTEM_NAME MATCHES "BSD$")
    find_program(DAVROS_GMAKE gmake REQUIRED)
    set(DAVROS_XTC_MAKE ${DAVROS_GMAKE})
endif()
# HTTPS (--tls-cert/--tls-key): libxtc's xtc_tls on OpenSSL when pkg-config
# finds it, as the Makefile's TLS=auto; -DDAVROS_TLS=OFF builds without it.
# MSVC's libxtc has no TLS backend.
option(DAVROS_TLS "HTTPS through libxtc xtc_tls on OpenSSL, when pkg-config finds it" ON)
set(XTC_TLS_CPPFLAGS "")
set(XTC_TLS_LDFLAGS "")
if(DAVROS_TLS AND NOT MSVC)
    find_package(PkgConfig QUIET)
    if(PKG_CONFIG_FOUND)
        pkg_check_modules(DAVROS_OPENSSL QUIET openssl)
    endif()
endif()
if(DAVROS_OPENSSL_FOUND)
    set(XTC_CONF --with-tls=openssl)
    foreach(d ${DAVROS_OPENSSL_INCLUDE_DIRS})
        string(APPEND XTC_TLS_CPPFLAGS " -I${d}")
    endforeach()
    foreach(d ${DAVROS_OPENSSL_LIBRARY_DIRS})
        string(APPEND XTC_TLS_LDFLAGS " -L${d}")
    endforeach()
    message(STATUS "davros: HTTPS on OpenSSL ${DAVROS_OPENSSL_VERSION}")
else()
    set(XTC_CONF --with-tls=none)
    message(STATUS "davros: no HTTPS (OpenSSL not found by pkg-config, or DAVROS_TLS=OFF)")
endif()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # xtc_accel_wait_fence for the GPU step's sync_file (engine fence waiter).
    list(APPEND XTC_CONF --with-accel=auto --with-io-backend=epoll)
elseif(CMAKE_SYSTEM_NAME STREQUAL "FreeBSD")
    # The same wait on kqueue; illumos stays off (its DRM sync_files poll ready early).
    list(APPEND XTC_CONF --with-accel=auto)
else()
    list(APPEND XTC_CONF --with-accel=no)
endif()
function(davros_add_libxtc name cflags)
    set(bin ${CMAKE_BINARY_DIR}/${name})
    if(NOT DEFINED XTC_CONF_OVERRIDE)
        set(conf ${XTC_CONF})
    else()
        set(conf ${XTC_CONF_OVERRIDE})
    endif()
    ExternalProject_Add(${name}_build
        SOURCE_DIR ${XTC_SRC}
        BINARY_DIR ${bin}
        CONFIGURE_COMMAND ${CMAKE_COMMAND} -E env CC=${CMAKE_C_COMPILER} "CFLAGS=${cflags}"
                          "CPPFLAGS=${XTC_TLS_CPPFLAGS}" "LDFLAGS=${ARGN}${XTC_TLS_LDFLAGS}"
                          ${XTC_SRC}/dist/configure ${conf}
        BUILD_COMMAND ${DAVROS_XTC_MAKE} libxtc.a
        INSTALL_COMMAND ""
        BUILD_BYPRODUCTS ${bin}/libxtc.a)
    file(MAKE_DIRECTORY ${bin})
    add_library(${name} STATIC IMPORTED GLOBAL)
    set_target_properties(${name} PROPERTIES IMPORTED_LOCATION ${bin}/libxtc.a
        INTERFACE_INCLUDE_DIRECTORIES "${XTC_SRC}/src/inc;${bin}"
        INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${XTC_SRC}/src/inc;${bin}")
    add_dependencies(${name} ${name}_build)
    set_target_properties(${name} PROPERTIES INTERFACE_LINK_LIBRARIES
        "${DAVROS_OPENSSL_LINK_LIBRARIES};${DAVROS_LIBRT}")
endfunction()
if(MSVC)
    # MSVC has no configure/make: the static library from the sources
    # libxtc's dist/build_msvc_libonly.bat compiles, with its hand-written
    # src/inc/compat/xtc_config.h (IOCP, Win32 fibers, no TLS) and its
    # pthread/unistd/sched shims, which davros's own TUs use as well.
    file(GLOB XTC_MSVC_SOURCES ${XTC_SRC}/src/os/*.c ${XTC_SRC}/src/io/*.c ${XTC_SRC}/src/evt/*.c
                               ${XTC_SRC}/src/ptc/*.c ${XTC_SRC}/src/orc/*.c)
    list(FILTER XTC_MSVC_SOURCES EXCLUDE REGEX ".*/os_unsafe_stub\\.c$")
    # ml64 for x64, armasm64 for ARM64 (CMake's ASM_MASM / ASM_MARMASM).
    if(CMAKE_C_COMPILER_ARCHITECTURE_ID MATCHES "ARM64")
        enable_language(ASM_MARMASM)
        set(XTC_FCTX ${XTC_SRC}/src/os/asm/fctx_aarch64_ms_pe.asm)
    else()
        enable_language(ASM_MASM)
        set(XTC_FCTX ${XTC_SRC}/src/os/asm/fctx_x86_64_ms_pe.asm)
    endif()
    # No TLS backend: tls_none.c's NOSYS xtc_tls_* stubs, as configure's
    # --with-tls=none, so the server links and refuses --tls-cert at start.
    add_library(xtc STATIC ${XTC_MSVC_SOURCES} ${XTC_SRC}/src/xtc_version.c
                ${XTC_SRC}/src/xtc_strerror.c ${XTC_FCTX})
    target_include_directories(xtc SYSTEM PUBLIC ${XTC_SRC}/src/inc ${XTC_SRC}/src/inc/compat)
    target_compile_definitions(xtc PRIVATE XTC_BUILDING_DLL XTC_TLS_BACKEND_NONE
                               PUBLIC WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
    target_compile_options(xtc PRIVATE $<$<COMPILE_LANGUAGE:C>:/W3>)
    # advapi32 for the security descriptor xtc_fs_mkdir_mode builds (libxtc 2.4).
    target_link_libraries(xtc PUBLIC ws2_32 ntdll dbghelp advapi32)
elseif(DAVROS_DIST AND CMAKE_SYSTEM_PROCESSOR MATCHES "(aarch64|arm64)")
    davros_add_libxtc(xtc "-O2 -march=armv8-a -mtune=neoverse-n1")
elseif(DAVROS_DIST)
    davros_add_libxtc(xtc "-O2 -march=x86-64-v2 -mtune=generic")
else()
    davros_add_libxtc(xtc "-O2 -g")
endif()

# ---------------------------------------------------------------------------
# Compiler flags
# ---------------------------------------------------------------------------
# quant/kquant.c rounds like llama.cpp's quantizers, and the trellis code
# matches LookAtMyQuant bit for bit and gives a row the same bits at any
# batch size, as the IQ and K-quant prompt units (matmul_iq23.c,
# matmul_kq.c) must too: no FMA contraction (clang contracts within an
# expression in C99 mode too). So must the routed experts' row dots and
# activation (matmul_q6k.c, moe_experts.c): the MoE split's GPU expert
# cache reproduces their bits (row 5-245); q6k_amx.c reproduces
# matmul_q6k.c's row dot, so it goes with it. Applied per
# source below, after the dist build's per-file ISA options, for every
# compiler that contracts by default (gcc, clang and clang-cl).
set(DAVROS_NO_FMA_CONTRACT_SRCS src/quant/kquant.c src/math/matmul_trellis.c src/quant/rht.c
    src/quant/trellis_enc.c src/quant/trellis_ldlq.c src/quant/trellis.c
    src/quant/trellis_hessian.c src/math/matmul_iq23.c src/math/matmul_kq.c
    src/math/matmul_q6k.c src/math/q6k_amx.c src/transformer/moe_experts.c)
if(MSVC)
    set(CMAKE_C_FLAGS_RELEASE "${CMAKE_C_FLAGS_RELEASE} /O2 /DNDEBUG")
    set(CMAKE_C_FLAGS_DEBUG "${CMAKE_C_FLAGS_DEBUG} /Od /Zi")
    if(ENABLE_AVX2)
        set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} /arch:AVX2")
    elseif(ENABLE_AVX512)
        set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} /arch:AVX512")
    endif()
else()
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -Wall -Wextra -Wpedantic")
    # Elara Audit: Added OS-level stack protection, PIE, and Fortify Source
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -fstack-protector-strong -fPIE")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fPIE")   # chat_template.cpp links into the PIE too
    # -z,relro,-z,now are Linux ld-only; macOS ld ignores / rejects them
    if(NOT APPLE)
        set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -pie -Wl,-z,relro,-z,now")
    endif()

    # gcc and clang have no -march=native on RISC-V: RV64GC, as the Makefile.
    # clang on AArch64: -mcpu=native, as the Makefile (its -march=native enables no dotprod
    # or i8mm, row 4-29).
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "riscv64")
        set(CMAKE_C_FLAGS_RELEASE "-O3 -march=rv64gc -DNDEBUG -D_FORTIFY_SOURCE=2")
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$"
           AND CMAKE_C_COMPILER_ID MATCHES "Clang")
        set(CMAKE_C_FLAGS_RELEASE "-O3 -mcpu=native -DNDEBUG -D_FORTIFY_SOURCE=2")
    else()
        set(CMAKE_C_FLAGS_RELEASE "-O3 -march=native -DNDEBUG -D_FORTIFY_SOURCE=2")
    endif()
    set(CMAKE_C_FLAGS_DEBUG "-g -O0 -fsanitize=address -fsanitize=undefined")
    set(CMAKE_EXE_LINKER_FLAGS_DEBUG "-fsanitize=address -fsanitize=undefined")
    if(ENABLE_AVX2)
        set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -mavx2 -mfma -mf16c")
    endif()
    if(ENABLE_AVX512)
        set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -mavx512f -mavx512bw")
    endif()
    # -mfpu=neon is 32-bit ARM only: AArch64 has NEON in its base ISA and its gcc rejects the flag.
    if(ENABLE_NEON AND NOT CMAKE_SYSTEM_PROCESSOR MATCHES "(aarch64|ARM64|arm64)")
        set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -mfpu=neon")
    endif()
    if(DAVROS_DIST AND CMAKE_SYSTEM_PROCESSOR MATCHES "(aarch64|arm64)")
        set(CMAKE_C_FLAGS_RELEASE
            "-O3 -march=armv8-a -mtune=neoverse-n1 -DNDEBUG -D_FORTIFY_SOURCE=2")
    elseif(DAVROS_DIST)
        set(CMAKE_C_FLAGS_RELEASE "-O3 -march=x86-64-v2 -mtune=generic -DNDEBUG -D_FORTIFY_SOURCE=2")
    endif()
endif()

# ---------------------------------------------------------------------------
# Source files — explicit listing
#
# REGISTER: Every time a new .c file is created under src/, it MUST be added
# to the appropriate list below. Failing to do so will cause link errors.
#
# Current count: 55 source files (last updated: Phase 21)
# ---------------------------------------------------------------------------
set(CORE_SOURCES
    src/core/config.c
    src/core/debug.c
    src/core/error.c
    src/core/log.c
    src/core/gguf_quant.c
    src/quant/kquant.c
    src/quant/quant_mix.c
    src/quant/gguf_write.c
    src/quant/imatrix.c
    src/quant/requant.c
    src/quant/fit_plan.c
    src/quant/fit.c
    src/quant/fit_measure.c
    src/quant/fit_proxy.c
    src/quant/fit_sens.c
    src/quant/fit_calib.c
    src/quant/imatrix_collect.c
    src/core/hardware_profile.c
    src/core/bw_cache.c
    src/core/sha256.c
    src/core/sort.c
    src/core/os_random.c
    src/core/text_file.c
    src/core/calibration.c
    src/core/mla_run_state.c
    src/core/moe_config.c
    src/core/moe_weights.c
    src/core/qwen35_run_state.c
    src/core/qwen3moe_run_state.c
    src/core/run_state.c
    src/core/step_timing.c
    src/core/weights.c
    src/core/unpack.c
    src/core/unpack_avx2.c
    src/core/gguf_reader.c
    src/core/gguf_i2s.c
    src/core/gguf_loader.c
    src/core/safetensors.c
    src/core/src_model.c
    src/core/hf_config.c
    src/core/hf_quant.c
    src/core/lora_load.c
    src/core/isa_check.c
    src/core/isa_need.c
)

set(MATH_SOURCES
    src/math/cpu_features.c
    src/math/elementwise.c
    src/math/elementwise_avx2.c
    src/math/elementwise_avx512.c
    src/math/matmul_f16.c
    src/math/matmul_q4k.c
    src/math/matmul_q4k_x8.c
    src/math/matmul_q2k.c
    src/math/matmul_q5_0.c
    src/math/matmul_q5_1.c
    src/math/matmul_q8_0.c
    src/math/matmul_q6k.c
    src/math/matmul_rvv.c
    src/math/matmul_kq.c
    src/math/act_rows.c
    src/math/q8_0_act.c
    src/math/q8_0_amx.c
    src/math/q8_0_r16.c
    src/math/q4k_amx.c
    src/math/q6k_amx.c
    src/math/mxfp4_amx.c
    src/math/matmul_nvfp4.c
    src/math/matmul_iq2xxs.c
    src/math/matmul_iq23.c
    src/math/matmul_trellis.c
    src/math/matmul_q2_0.c
    src/math/matmul_q2_0_vnni.c
    src/math/parallel_matmul.c
    src/math/quantize_i8.c
    src/math/rmsnorm.c
    src/math/rmsnorm_avx2.c
    src/math/rmsnorm_avx512.c
    src/math/rope.c
    src/math/simd_dispatch.c
    src/math/kernel_dispatch.c
    src/math/softmax.c
    src/math/softmax_avx2.c
    src/math/softmax_avx512.c
    src/math/ternary_matmul_avx2.c
    src/math/ternary_matmul_scalar.c
    src/math/ternary_matmul_branchless.c
    src/math/ternary_matmul_packed.c
    src/math/ternary_matmul_packed_avx2.c
    src/math/ternary_matmul_packed_avx512.c
    src/math/ternary_matmul_lut_avx512bw.c
    src/math/ternary_matmul_packed_vnni.c
    src/math/ternary_matmul_packed_avx_vnni.c
    src/math/ternary_matmul_packed_dotprod.c
    src/math/ternary_matmul_packed_vnni256.c
    src/math/ternary_matmul_packed_neon.c
    src/math/batched_matmul.c
    src/math/batched_matmul_f16.c
    src/math/gemm_tiled.c
    src/math/gemm_tiled_avx2.c
    src/math/gemm_tiled_avx512.c
    src/math/gemm_tiled_neon.c
    src/math/attn_tile.c
    src/math/attn_tile_avx2.c
    src/math/attn_tile_avx512.c
    src/math/batched_matmul_classifier.c
    src/math/lora_matmul.c
)

set(MULTIMODAL_SOURCES
    src/multimodal/image_load.c
    src/multimodal/patch_extract.c
    src/multimodal/vision_bridge.c
    src/multimodal/vision_encoder.c
    src/multimodal/vision_projector.c
    src/multimodal/vision_weights_load.c
    src/multimodal/vision_pipeline.c
)

set(MEMORY_SOURCES
    src/memory/aligned_alloc.c
    src/memory/mapped_file.c
    src/memory/expert_cache.c
    src/memory/file_backed.c
    src/memory/safe_alloc.c
    src/memory/thread_buf.c
)

set(THREADING_SOURCES
    src/threading/cpu_probe.c
    src/threading/thread_pool.c
    src/threading/cpu_plan.c
    src/threading/cache_probe.c
    src/runtime/xtc_rt.c
    src/runtime/thread_mask.c
    src/runtime/file_io.c
    src/runtime/rt_stats.c
)

set(TOKENIZER_SOURCES
    src/tokenizer/chat_template.cpp
    src/tokenizer/tokenizer_load.c
    src/tokenizer/tokenizer_encode.c
    src/tokenizer/pretokenize.c
    src/tokenizer/tokenizer_decode.c
    src/tokenizer/tokenizer_gguf.c
    src/tokenizer/hf_tokenizer.c
    src/tokenizer/tokenizer_index.c
    src/tokenizer/tokenizer_ugm.c
    src/tokenizer/tokenizer_rwkv.c
    src/tokenizer/unicode.c
    src/tokenizer/vocab_trie.c
)

set(TRANSFORMER_SOURCES
    src/transformer/embedding.c
    src/transformer/attention.c
    src/transformer/ffn.c
    src/transformer/forward.c
    src/transformer/gemma4.c
    src/transformer/gemma3n.c
    src/transformer/qwen4.c
    src/transformer/qwen4_qsa.c
    src/transformer/nextn.c
    src/transformer/dflash.c
    src/transformer/steering.c
    src/transformer/generate.c
    src/transformer/gen_session.c
    src/transformer/mla_attention.c
    src/transformer/moe_ffn.c
    src/transformer/moe_stream.c
    src/transformer/moe_experts.c
    src/transformer/moe_router.c
    src/transformer/qwen35_attention.c
    src/transformer/qwen3moe_attention.c
    src/transformer/gen_params.c
    src/transformer/stop_seq.c
    src/transformer/attn_tiled.c
    src/transformer/mamba.c
    src/transformer/mamba2.c
    src/transformer/latent_moe.c
    src/transformer/nemotron_h.c
    src/transformer/inkling2.c
    src/transformer/rwkv6.c
    src/transformer/rwkv7.c
    src/transformer/mxfp4_dot.c
    src/transformer/encoder.c
    src/transformer/embed.c
)

set(SAMPLING_SOURCES
    src/sampling/rng.c
    src/sampling/argmax.c
    src/sampling/temperature.c
    src/sampling/top_p.c
    src/sampling/top_k.c
    src/sampling/grammar_json.c
    src/sampling/fsm.c
    src/sampling/gbnf.c
    src/sampling/gbnf_lazy.c
    src/sampling/gbnf_parse.c
    src/sampling/regex_gbnf.c
    src/sampling/constrained_sample.c
    src/sampling/sampler_chain.c
    src/sampling/watermark.c
    src/sampling/watermark_text.c
    src/sampling/logprob.c
)

set(KV_CACHE_SOURCES
    src/kv_cache/kv_compress.c
    src/kv_cache/sliding_window.c
    src/kv_cache/kv_strategy.c
    src/kv_cache/prefix_cache.c
    src/kv_cache/prompt_store.c
    src/kv_cache/kv_disk.c
    src/kv_cache/kvstore.c
    src/kv_cache/kv_pool.c
    src/kv_cache/kv_records.c
    src/kv_cache/kv_quant_ops.c
    src/math/kvq4_avx2.c
    src/math/kvq4_avx512.c
    src/math/kvq8_avx2.c
    src/math/kvq8_avx512.c
    src/math/kvq8_neon.c
)

set(SPECULATIVE_SOURCES
    src/speculative/spec_scratch.c
    src/speculative/draft_model.c
    src/speculative/accept_reject.c
    src/speculative/spec_decode.c
)

set(REASONING_SOURCES
    src/reasoning/thought_filter.c
    src/reasoning/prompt_inject.c
    src/reasoning/reasoning_generate.c
    src/reasoning/best_of.c
    src/reasoning/prm.c
    src/reasoning/mcts.c
    src/reasoning/mcts_options.c
)

set(CLI_SOURCES
    src/cli/args.c
    src/cli/cli_app.c
    src/cli/batch_cmd.c
    src/cli/eval_cmd.c
    src/cli/quantize_cmd.c
    src/cli/fit_cmd.c
    src/cli/config_cmd.c
    src/cli/model_catalog.c
    src/config/davros_config.c
    src/cli/timer.c
    src/cli/repl.c
    src/cli/color.c
    src/cli/progress.c
    src/cli/live_stats.c
    src/cli/md_render.c
    src/cli/banner.c
    src/cli/model_load.c
    src/cli/device_setup.c
    src/cli/device_multi.c
    src/cli/tensor_override.c
)

set(API_SOURCES
    src/api/chat_compile.c
    src/api/http_server.c
    src/api/engine_child.c
    src/api/http_request.c
    src/api/json_parse.c
    src/api/sse_stream.c
    src/api/server_config.c
    src/api/bind_addr.c
    src/api/cors.c
    src/api/auth.c
    src/api/metrics.c
    src/api/otlp.c
    src/api/openapi.c
    src/api/conn_io.c
    src/api/static_assets.c
    src/api/webui_bundle_generated.c
    src/api/data_url.c
    src/api/json_write.c
    src/api/kv_events.c
    src/api/json_value.c
    src/api/json_schema.c
    src/api/grammar_ref.c
    src/api/tool_calls.c
    src/api/tool_replay.c
    src/api/reasoning_split.c
    src/api/api_dialect.c
    src/api/ollama_api.c
    src/api/request_params.c
    src/api/api_info.c
    src/api/watermark_endpoint.c
    src/api/embeddings.c
    src/api/job_wire.c
    src/api/systemone.c
    src/api/rerank.c
    src/api/tokenize_endpoint.c
    src/api/engine_route.c
    src/api/lora_endpoint.c
    src/api/served_model.c
    src/api/debug_endpoints.c
    src/api/req_trace.c
    src/api/config_endpoint.c
    src/api/config_writer.c
    src/api/update_endpoint.c
    src/engine/engine.c
    src/engine/engine_link.c
    src/engine/job_spec.c
    src/engine/batch_core.c
    src/engine/host_ffn.c
    src/engine/lora_registry.c
    src/engine/model_registry.c
    src/engine/placement.c
    src/engine/placement_cache.c
    src/engine/prefill_dev.c
    src/engine/spec_ngram.c
    src/engine/spec_policy.c
    src/engine/device_worker.c
)

# Vulkan backend (--device vulkan): the module davros-vulkan.so, built with
# DAVROS_VULKAN=ON (below); never part of the binary.
set(GPU_SOURCES
    src/gpu/vk.c
    src/gpu/vk_model.c
    src/gpu/vk_encoder.c
    src/gpu/vk_backend.c
)

# Device interface (backend/backend.h): the module loader and the CPU device.
set(BACKEND_SOURCES
    src/backend/backend.c
    src/backend/cpu_backend.c
)

set(RAG_SOURCES
    src/rag/auto_retrieve.c
    src/rag/auto_save.c
    src/rag/embedder.c
    src/rag/memory_search.c
    src/rag/similarity.c
    src/rag/vector_db.c
)

set(DISTRIBUTED_SOURCES
    src/distributed/tensor_rpc.c
    src/distributed/chunk_cost.c
    src/distributed/dist_plan.c
    src/distributed/dist_prefill.c
    src/distributed/dist_worker.c
)

set(EVAL_SOURCES
    src/eval/perplexity.c
    src/eval/logprob_vectors.c
)

set(BRAND_SOURCES
    src/brand/block_font.c
)

set(QUANT_SOURCES
    src/quant/lamq_artifact.c
    src/quant/rht.c
    src/quant/trellis.c
    src/quant/trellis_enc.c
    src/quant/trellis_hessian.c
    src/quant/trellis_ldlq.c
)

set(UPDATE_SOURCES
    src/update/release_links.c
    src/update/semver.c
    src/update/update_check.c
    src/update/update_svr.c
)

set(AGENT_SOURCES
    src/agent/agent_loop.c
    src/agent/cmd_exec.c
    src/agent/output_inject.c
    src/agent/tool_interceptor.c
    src/agent/user_approval.c
)

set(SOURCES
    ${CORE_SOURCES}
    ${MATH_SOURCES}
    ${MULTIMODAL_SOURCES}
    ${MEMORY_SOURCES}
    ${THREADING_SOURCES}
    ${TOKENIZER_SOURCES}
    ${TRANSFORMER_SOURCES}
    ${SAMPLING_SOURCES}
    ${KV_CACHE_SOURCES}
    ${SPECULATIVE_SOURCES}
    ${REASONING_SOURCES}
    ${CLI_SOURCES}
    ${API_SOURCES}
    ${RAG_SOURCES}
    ${AGENT_SOURCES}
    ${DISTRIBUTED_SOURCES}
    ${UPDATE_SOURCES}
    ${BRAND_SOURCES}
    ${QUANT_SOURCES}
    ${EVAL_SOURCES}
    ${BACKEND_SOURCES}
)

# `-DDAVROS_VULKAN=ON` (Makefile: VULKAN=1): the module davros-vulkan.so
# beside the binary, shaders compiled with glslc and embedded as C arrays,
# libvulkan linked by the module only.
option(DAVROS_VULKAN "Build the Vulkan GPU backend (--device vulkan)" OFF)
# The embedded shaders (vk_shaders.c and gpu/vk_shaders.h, the output of
# tools/spv_to_c.py) from another build, for a host without glslc: the
# directory holding both. Empty: compile them here.
set(DAVROS_VK_SHADERS_DIR "" CACHE PATH "Prebuilt vk_shaders.c + gpu/vk_shaders.h (no glslc needed)")
if(DAVROS_VULKAN)
    find_package(Vulkan REQUIRED)
endif()
if(DAVROS_VULKAN AND DAVROS_VK_SHADERS_DIR)
    set(VK_SHADERS_C ${DAVROS_VK_SHADERS_DIR}/vk_shaders.c)
    set(VK_SHADERS_INC ${DAVROS_VK_SHADERS_DIR})
elseif(DAVROS_VULKAN)
    set(VK_SHADERS_C ${CMAKE_BINARY_DIR}/gpu/vk_shaders.c)
    set(VK_SHADERS_INC ${CMAKE_BINARY_DIR}/gpu)
    find_program(GLSLC glslc REQUIRED)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    file(GLOB DAVROS_SHADERS CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/src/gpu/shaders/*.comp")
    file(GLOB DAVROS_SHADER_INCLUDES CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/src/gpu/shaders/*.glsl")
    set(DAVROS_SPVS)
    foreach(SH ${DAVROS_SHADERS})
        get_filename_component(SH_NAME ${SH} NAME_WE)
        set(SPV ${CMAKE_BINARY_DIR}/gpu/${SH_NAME}.spv)
        set(SH_OPT -O)
        if(SH_NAME MATCHES "_cm$")
            set(SH_OPT)   # cooperative-matrix shaders skip spirv-opt (llama.cpp issue 10734)
        endif()
        add_custom_command(OUTPUT ${SPV}
            COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/gpu
            COMMAND ${GLSLC} --target-env=vulkan1.2 ${SH_OPT} -I${CMAKE_SOURCE_DIR}/src/gpu/shaders -o ${SPV} ${SH}
            DEPENDS ${SH} ${DAVROS_SHADER_INCLUDES})
        list(APPEND DAVROS_SPVS ${SPV})
    endforeach()
    # matvec_kq.comp again with Q5_K's code (KQ_Q5K), for parts that keep Q5_K native.
    set(SPV ${CMAKE_BINARY_DIR}/gpu/matvec_kq5.spv)
    add_custom_command(OUTPUT ${SPV}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/gpu
        COMMAND ${GLSLC} --target-env=vulkan1.2 -O -DKQ_Q5K -I${CMAKE_SOURCE_DIR}/src/gpu/shaders
                -o ${SPV} ${CMAKE_SOURCE_DIR}/src/gpu/shaders/matvec_kq.comp
        DEPENDS ${CMAKE_SOURCE_DIR}/src/gpu/shaders/matvec_kq.comp ${DAVROS_SHADER_INCLUDES})
    list(APPEND DAVROS_SPVS ${SPV})
    add_custom_command(OUTPUT ${CMAKE_BINARY_DIR}/gpu/vk_shaders.c ${CMAKE_BINARY_DIR}/gpu/gpu/vk_shaders.h
        COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/gpu/gpu
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/spv_to_c.py
                ${CMAKE_BINARY_DIR}/gpu/vk_shaders.c ${CMAKE_BINARY_DIR}/gpu/gpu/vk_shaders.h ${DAVROS_SPVS}
        DEPENDS ${DAVROS_SPVS} ${CMAKE_SOURCE_DIR}/tools/spv_to_c.py)
endif()
if(DAVROS_VULKAN)
    set(VK_MODULE_SOURCES ${GPU_SOURCES} ${VK_SHADERS_C})
    add_library(davros-vulkan MODULE ${VK_MODULE_SOURCES})
    # davros-vulkan.so; davros-vulkan.dll on Windows (backend.c loads either).
    set_target_properties(davros-vulkan PROPERTIES PREFIX ""
                          C_VISIBILITY_PRESET hidden POSITION_INDEPENDENT_CODE ON
                          LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
    if(NOT WIN32)
        set_target_properties(davros-vulkan PROPERTIES SUFFIX ".so")
    endif()
    target_compile_definitions(davros-vulkan PRIVATE DAVROS_HAS_VULKAN)
    target_include_directories(davros-vulkan PRIVATE ${VK_SHADERS_INC})
    target_link_libraries(davros-vulkan PRIVATE Vulkan::Vulkan Threads::Threads ${DAVROS_LIBM})
endif()

# `-DDAVROS_CUDA=ON` (Makefile: CUDA=1): the module davros-cuda.so beside
# the binary (src/cuda/; never part of the binary), linked against the CUDA runtime and cuBLAS (CMake 3.18+ and a
# CUDA toolkit; CMAKE_CUDA_ARCHITECTURES picks the GPUs, default native, 70
# or newer, e.g. "75;86" for a T4 and Ampere).
option(DAVROS_CUDA "Build the CUDA GPU backend (--device cuda)" OFF)
if(DAVROS_CUDA)
    cmake_minimum_required(VERSION 3.18)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES native)
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    # The device code once, without the tests' sanitizer flags (nvcc's
    # host compiler would need their runtime); the module and the tests
    # that drive cu_model link it.
    add_library(davros-cuda-kernels OBJECT src/cuda/cu_kernels.cu src/cuda/cu_hotexp.cu)
    set_target_properties(davros-cuda-kernels PROPERTIES CUDA_VISIBILITY_PRESET hidden
                          POSITION_INDEPENDENT_CODE ON CUDA_STANDARD 17)
    add_library(davros-cuda MODULE src/cuda/cu_backend.c src/cuda/cu_model.c src/cuda/cu_encoder.c
                src/cuda/cu_nccl.c
                $<TARGET_OBJECTS:davros-cuda-kernels>)
    # davros-cuda.so; davros-cuda.dll on Windows (backend.c loads either).
    set_target_properties(davros-cuda PROPERTIES PREFIX ""
                          C_VISIBILITY_PRESET hidden POSITION_INDEPENDENT_CODE ON
                          LINKER_LANGUAGE CXX LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
    if(NOT WIN32)
        set_target_properties(davros-cuda PROPERTIES SUFFIX ".so")
    endif()
    target_compile_definitions(davros-cuda PRIVATE DAVROS_HAS_CUDA)
    if(MSVC)
        # backend.h reaches <pthread.h> (encoder.h, thread_pool.h): libxtc's shims
        # (include path only; the module links nothing of davros or libxtc).
        target_include_directories(davros-cuda SYSTEM PRIVATE ${XTC_SRC}/src/inc
                                   ${XTC_SRC}/src/inc/compat)
    endif()
    target_link_libraries(davros-cuda PRIVATE CUDA::cudart CUDA::cublas CUDA::cublasLt Threads::Threads ${DAVROS_LIBM})
endif()

# `-DDAVROS_HIP=ON` (Makefile: HIP=1): davros-hip.so for AMD GPUs from the
# CUDA module's sources (include/cuda/cu_compat.h maps the names), linked
# against the HIP runtime and hipBLAS (CMake 3.21+ and ROCm;
# CMAKE_HIP_ARCHITECTURES picks the GPUs, default native, e.g.
# "gfx90a;gfx942;gfx1100").
option(DAVROS_HIP "Build the HIP GPU backend for AMD GPUs (--device hip)" OFF)
if(DAVROS_HIP)
    cmake_minimum_required(VERSION 3.21)
    if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
        set(CMAKE_HIP_ARCHITECTURES native)
    endif()
    enable_language(HIP)
    # The ROCm images install under /opt/rocm, which CMake does not search.
    list(APPEND CMAKE_PREFIX_PATH /opt/rocm $ENV{ROCM_PATH})
    find_package(hip REQUIRED)
    find_package(hipblas REQUIRED)
    set_source_files_properties(src/cuda/cu_kernels.cu src/cuda/cu_hotexp.cu PROPERTIES LANGUAGE HIP)
    add_library(davros-hip-kernels OBJECT src/cuda/cu_kernels.cu src/cuda/cu_hotexp.cu)
    set_target_properties(davros-hip-kernels PROPERTIES HIP_VISIBILITY_PRESET hidden
                          POSITION_INDEPENDENT_CODE ON HIP_STANDARD 17)
    target_compile_definitions(davros-hip-kernels PRIVATE DAVROS_HIP)
    # Device code at -O3 in every build type, as the Makefile does: amdclang has no
    # optimisation default (-O0 spills thousands of registers), nvcc does.
    target_compile_options(davros-hip-kernels PRIVATE -O3)
    target_link_libraries(davros-hip-kernels PRIVATE hip::device)
    add_library(davros-hip MODULE src/cuda/cu_backend.c src/cuda/cu_model.c src/cuda/cu_encoder.c
                src/cuda/cu_nccl.c
                $<TARGET_OBJECTS:davros-hip-kernels>)
    set_target_properties(davros-hip PROPERTIES PREFIX "" SUFFIX ".so"
                          C_VISIBILITY_PRESET hidden POSITION_INDEPENDENT_CODE ON
                          LINKER_LANGUAGE CXX LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
    target_compile_definitions(davros-hip PRIVATE DAVROS_HIP __HIP_PLATFORM_AMD__)
    target_link_options(davros-hip PRIVATE
                        "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/src/cuda/hip_module.map")
    target_link_libraries(davros-hip PRIVATE hip::host roc::hipblas Threads::Threads ${DAVROS_LIBM})
endif()

# tools/npu_roundtrip (make npu-roundtrip): the NPU through Level Zero, a
# command-queue round trip, not inference. Needs only the Level Zero headers;
# the loader is opened at run time.
set(DAVROS_L0_INCLUDE "" CACHE PATH "Directory holding level_zero/ze_api.h (builds npu_roundtrip)")
if(DAVROS_L0_INCLUDE)
    add_executable(npu_roundtrip tools/npu_roundtrip.c)
    set_target_properties(npu_roundtrip PROPERTIES C_STANDARD 11)
    target_include_directories(npu_roundtrip PRIVATE ${DAVROS_L0_INCLUDE})
    target_link_libraries(npu_roundtrip PRIVATE xtc Threads::Threads ${CMAKE_DL_LIBS})
endif()

# The model kernels the forward pass calls directly (the Makefile's
# KERNEL_TUS): the portable build compiles each three times, at the baseline,
# for AVX2 and for AVX-512, renamed by math/kernel_copies.h, and
# math/kernel_dispatch.c calls the copy for the CPU.
set(DAVROS_KERNEL_SRCS
    src/math/matmul_q4k.c src/math/matmul_q4k_x8.c src/math/matmul_q2k.c src/math/matmul_q8_0.c
    src/math/matmul_q5_0.c src/math/matmul_q5_1.c src/math/matmul_q2_0.c src/math/matmul_f16.c
    src/math/quantize_i8.c src/math/parallel_matmul.c src/math/matmul_q6k.c src/math/q8_0_act.c
    src/math/matmul_nvfp4.c src/math/matmul_iq2xxs.c src/math/matmul_iq23.c src/math/matmul_kq.c
    src/math/matmul_trellis.c src/transformer/mxfp4_dot.c
    src/math/batched_matmul.c src/math/batched_matmul_f16.c src/sampling/temperature.c
    src/quant/rht.c src/quant/trellis_enc.c src/quant/trellis_ldlq.c)
set(DAVROS_KCOPY_OBJS "")
set(DAVROS_KCOPY_ARM OFF)
if(DAVROS_DIST AND NOT MSVC AND CMAKE_SYSTEM_PROCESSOR MATCHES "(aarch64|arm64)" AND NOT APPLE)
    set(DAVROS_KCOPY_ARM ON)
endif()
if(DAVROS_DIST AND NOT MSVC AND
   (DAVROS_KCOPY_ARM OR CMAKE_SYSTEM_PROCESSOR MATCHES "(x86_64|AMD64)"))
    list(REMOVE_ITEM SOURCES ${DAVROS_KERNEL_SRCS})
    set(DAVROS_KCOPY_ISA_1 "")
    if(DAVROS_KCOPY_ARM)
        set(DAVROS_KCOPY_ISA_2 -march=armv8-a+dotprod)
        set(DAVROS_KCOPY_LIST 1 2)
    else()
        set(DAVROS_KCOPY_ISA_2 -mavx2 -mfma -mf16c)
        set(DAVROS_KCOPY_ISA_3 -mavx2 -mfma -mf16c -mavx512f -mavx512bw -mavx512vl -mavx512dq)
        set(DAVROS_KCOPY_LIST 1 2 3)
    endif()
    foreach(KC ${DAVROS_KCOPY_LIST})
        add_library(davros_kcopy${KC} OBJECT ${DAVROS_KERNEL_SRCS})
        target_link_libraries(davros_kcopy${KC} PRIVATE xtc)
        target_compile_definitions(davros_kcopy${KC} PRIVATE TN_KERNEL_COPY=${KC})
        target_compile_options(davros_kcopy${KC} PRIVATE ${DAVROS_KCOPY_ISA_${KC}}
                               -include math/kernel_copies.h)
        list(APPEND DAVROS_KCOPY_OBJS $<TARGET_OBJECTS:davros_kcopy${KC}>)
    endforeach()
    set_source_files_properties(src/math/kernel_dispatch.c PROPERTIES
        COMPILE_DEFINITIONS "TN_KERNEL_DISPATCH")
endif()

# The OpenVINO backend (--device openvino, docs/design/npu-openvino.md): the
# module davros-openvino.dll / .so beside the binary (src/ov/; never part of
# the binary), linked against openvino_c, plus the NPU tools ov_probe and
# ov_prefill. DAVROS_OPENVINO_DIR is the runtime directory of an OpenVINO
# archive (include/, lib/intel64/Release/ or lib/intel64/).
set(DAVROS_OPENVINO_DIR "" CACHE PATH "OpenVINO runtime directory (builds davros-openvino)")
if(DAVROS_OPENVINO_DIR)
    find_library(OPENVINO_C_LIB openvino_c PATHS ${DAVROS_OPENVINO_DIR}/lib/intel64/Release
                 ${DAVROS_OPENVINO_DIR}/lib/intel64 ${DAVROS_OPENVINO_DIR}/lib NO_DEFAULT_PATH REQUIRED)
    add_library(davros-openvino MODULE src/ov/ov_backend.c src/ov/ov_graph.c src/ov/ov_ir.c
                src/ov/ov_cache.c)
    set_target_properties(davros-openvino PROPERTIES PREFIX ""
                          C_VISIBILITY_PRESET hidden POSITION_INDEPENDENT_CODE ON
                          LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
    if(NOT WIN32)
        set_target_properties(davros-openvino PROPERTIES SUFFIX ".so")
    endif()
    # backend.h includes transformer/encoder.h, which includes thread_pool.h:
    # on Windows its <pthread.h> is libxtc's compat header (include path
    # only; the module links nothing of davros or libxtc).
    target_include_directories(davros-openvino PRIVATE ${DAVROS_OPENVINO_DIR}/include)
    if(WIN32)
        target_include_directories(davros-openvino PRIVATE ${XTC_SRC}/src/inc ${XTC_SRC}/src/inc/compat)
    endif()
    target_link_libraries(davros-openvino PRIVATE ${OPENVINO_C_LIB} Threads::Threads ${DAVROS_LIBM})
    set(OV_PROBE_LIB_SOURCES ${SOURCES})
    list(FILTER OV_PROBE_LIB_SOURCES EXCLUDE REGEX ".*cli/main\\.c$")
    # ov_probe: one Q4_0 matmul on the NPU against davros's CPU kernel (the
    # go/no-go); ov_prefill: a prompt in two chunks through the module's
    # graph, against the CPU.
    foreach(OV_TOOL ov_probe ov_prefill)
        add_executable(${OV_TOOL} tools/${OV_TOOL}.c src/ov/ov_ir.c src/ov/ov_graph.c ${OV_PROBE_LIB_SOURCES}
                       ${DAVROS_KCOPY_OBJS})
        target_include_directories(${OV_TOOL} PRIVATE ${DAVROS_OPENVINO_DIR}/include)
        target_link_libraries(${OV_TOOL} PRIVATE ${OPENVINO_C_LIB} xtc Threads::Threads
                              ${DAVROS_LIBM} ${CMAKE_DL_LIBS})
    endforeach()
endif()

# ---------------------------------------------------------------------------
# Main target
# ---------------------------------------------------------------------------
add_executable(davros src/cli/main.c ${SOURCES} ${DAVROS_KCOPY_OBJS})
target_link_libraries(davros PRIVATE xtc Threads::Threads ${DAVROS_LIBM} ${CMAKE_DL_LIBS})
# Function names in libxtc's crash-dump backtrace (see the Makefile).
set_target_properties(davros PROPERTIES ENABLE_EXPORTS ON)
if(DAVROS_VULKAN)
    add_dependencies(davros davros-vulkan)   # the module beside the binary
endif()
if(DAVROS_OPENVINO_DIR)
    add_dependencies(davros davros-openvino)
endif()
if(DAVROS_CUDA)
    add_dependencies(davros davros-cuda)
endif()
if(DAVROS_HIP)
    add_dependencies(davros davros-hip)
endif()
# A backend module links nothing of davros (backend/backend.h): its link
# fails on any symbol left undefined, as a Windows DLL's does, rather than
# finding the binary's own at dlopen (row 4-43, the Makefile's MOD_DEFS).
# Linux and the BSDs; not with sanitizers (their runtime is the
# executable's). HIP is not checked (no ROCm host has built it with this).
if(NOT WIN32 AND NOT APPLE AND NOT CMAKE_BUILD_TYPE STREQUAL "Debug")
    foreach(MOD davros-vulkan davros-cuda davros-openvino)
        if(TARGET ${MOD})
            target_link_options(${MOD} PRIVATE "LINKER:-z,defs")
        endif()
    endforeach()
endif()

# tools/bench_pp (prompt and decode speed in process; the Makefile's
# build/tools/bench_pp), with the release's flags: `cmake --build <dir>
# --target bench_pp`. Not built by default.
set(BENCH_PP_SOURCES ${SOURCES})
list(FILTER BENCH_PP_SOURCES EXCLUDE REGEX ".*cli/main\\.c$")
add_executable(bench_pp EXCLUDE_FROM_ALL tools/bench_pp.c ${BENCH_PP_SOURCES} ${DAVROS_KCOPY_OBJS})
target_link_libraries(bench_pp PRIVATE xtc Threads::Threads ${DAVROS_LIBM} ${CMAKE_DL_LIBS})

# Portable multiversioning (mirrors the Makefile `dist` per-file ISA rules):
# each SIMD kernel TU carries its own ISA; simd_dispatch.c stays at the baseline
# but forces all runtime branches present; the binary statically links the C++
# runtime so only libc/libm are needed at run time.  On Linux AArch64 the
# ternary dotprod kernel is built with the extension and the dispatcher and
# banner see it (cpu->arm_dotprod gates the call).
if(DAVROS_KCOPY_ARM)
    set_source_files_properties(src/math/ternary_matmul_packed_dotprod.c PROPERTIES
        COMPILE_OPTIONS "-march=armv8-a+dotprod")
    set_source_files_properties(src/math/simd_dispatch.c src/math/cpu_features.c PROPERTIES
        COMPILE_DEFINITIONS "TN_FORCE_DISPATCH_DOTPROD")
    target_link_options(davros PRIVATE -static-libstdc++ -static-libgcc)
elseif(DAVROS_DIST AND NOT MSVC)
    set(DAVROS_AVX2_SRCS
        src/math/ternary_matmul_avx2.c src/math/ternary_matmul_packed_avx2.c
        src/math/elementwise_avx2.c src/math/rmsnorm_avx2.c src/math/softmax_avx2.c
        src/core/unpack_avx2.c src/math/kvq4_avx2.c src/math/kvq8_avx2.c src/math/gemm_tiled_avx2.c
        src/math/attn_tile_avx2.c)
    set(DAVROS_AVX512_SRCS
        src/math/ternary_matmul_packed_avx512.c src/math/ternary_matmul_lut_avx512bw.c
        src/math/elementwise_avx512.c src/math/gemm_tiled_avx512.c src/math/attn_tile_avx512.c
        src/math/rmsnorm_avx512.c src/math/softmax_avx512.c src/math/kvq4_avx512.c
        src/math/kvq8_avx512.c)
    set_source_files_properties(${DAVROS_AVX2_SRCS} PROPERTIES
        COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
    set_source_files_properties(${DAVROS_AVX512_SRCS} PROPERTIES
        COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq")
    # -mf16c on matmul_q2_0_vnni.c: _mm_cvtph_ps in the optimized row dot
    # (mirrors the Makefile per-file rule, 2026-07-17)
    set_source_files_properties(src/math/ternary_matmul_packed_vnni.c
        src/math/ternary_matmul_packed_vnni256.c PROPERTIES
        COMPILE_OPTIONS "-mavx512vnni;-mavx512vl")
    set_source_files_properties(src/math/matmul_q2_0_vnni.c PROPERTIES
        COMPILE_OPTIONS "-mavx512vnni;-mavx512vl;-mf16c")
    set_source_files_properties(src/math/ternary_matmul_packed_avx_vnni.c PROPERTIES
        COMPILE_OPTIONS "-mavxvnni")
    set_source_files_properties(src/math/simd_dispatch.c src/core/calibration.c src/math/gemm_tiled.c
        src/math/attn_tile.c
        src/math/cpu_features.c PROPERTIES
        COMPILE_DEFINITIONS "TN_FORCE_DISPATCH_ALL")
    target_link_options(davros PRIVATE -static-libstdc++ -static-libgcc)
endif()
# After the dist block's set_source_files_properties, which would replace
# COMPILE_OPTIONS: append, so both the ISA flags and this one apply. CMake
# sets MSVC for clang-cl too, which contracts as clang does; cl.exe makes
# no contractions under /fp:precise.
if(NOT MSVC)
    set_property(SOURCE ${DAVROS_NO_FMA_CONTRACT_SRCS} APPEND PROPERTY COMPILE_OPTIONS -ffp-contract=off)
elseif(CMAKE_C_COMPILER_ID MATCHES "Clang")
    set_property(SOURCE ${DAVROS_NO_FMA_CONTRACT_SRCS} APPEND PROPERTY COMPILE_OPTIONS
                 /clang:-ffp-contract=off)
endif()
# The start-up ISA check runs before main on any x86-64 CPU (core/isa_check.h).
# The -mno-* flags undo what ENABLE_AVX2's global -mavx2 implies, which a
# later -march does not.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "(x86_64|AMD64)" AND NOT MSVC)
    set_property(SOURCE src/core/isa_check.c APPEND PROPERTY COMPILE_OPTIONS
        -march=x86-64 -mtune=generic -mno-avx -mno-sse3 -mno-ssse3 -mno-sse4.1 -mno-sse4.2
        -mno-popcnt)
endif()
# RISC-V: the vector kernels carry RVV 1.0 + Zvfhmin; the callers pick them
# at run time (cpu_features.h tn_cpu_use_rvv).
if(CMAKE_SYSTEM_PROCESSOR MATCHES "riscv64" AND NOT MSVC)
    set_property(SOURCE src/math/matmul_rvv.c APPEND PROPERTY COMPILE_OPTIONS -march=rv64gcv_zvfhmin)
endif()

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
if(ENABLE_TESTS)
    enable_testing()

    # Library sources = all sources minus cli/main.c (no main.c exists yet)
    set(LIB_SOURCES ${SOURCES})
    list(FILTER LIB_SOURCES EXCLUDE REGEX ".*cli/main\\.c$")

    if(NOT MSVC)
        davros_add_libxtc(xtc_asan "-g -O1 -fsanitize=address -fsanitize=undefined -fno-omit-frame-pointer"
                          "-fsanitize=address -fsanitize=undefined")
    endif()
    # Always build tests with debug flags for sanitizer coverage. The
    # build type's flags come first on the command line, so undo the two
    # that a Release build adds and a test must not have: NDEBUG would
    # compile every assert() away, and _FORTIFY_SOURCE needs -O.
    set(TEST_COPTS
        $<$<NOT:$<BOOL:${MSVC}>>:-g -O0 -fsanitize=address -fsanitize=undefined -UNDEBUG -U_FORTIFY_SOURCE>
        $<$<BOOL:${MSVC}>:/UNDEBUG>)
    # The library sources compile once for every test, not once per test
    # (140 tests x 400 sources made the MSVC test build take hours).
    add_library(davros_testlib OBJECT ${LIB_SOURCES})
    target_compile_options(davros_testlib PRIVATE ${TEST_COPTS})
    target_link_libraries(davros_testlib PRIVATE $<IF:$<BOOL:${MSVC}>,xtc,xtc_asan> Threads::Threads)
    file(GLOB TEST_SOURCES CONFIGURE_DEPENDS "tests/*.c")
    foreach(TEST_SRC ${TEST_SOURCES})
        get_filename_component(TEST_NAME ${TEST_SRC} NAME_WE)
        add_executable(${TEST_NAME} ${TEST_SRC} $<TARGET_OBJECTS:davros_testlib> ${DAVROS_KCOPY_OBJS})
        if(TEST_NAME STREQUAL "test_ov_graph")
            # The OpenVINO module's graph builder, which needs no OpenVINO runtime.
            target_sources(${TEST_NAME} PRIVATE src/ov/ov_graph.c src/ov/ov_ir.c src/ov/ov_cache.c)
        endif()
        target_link_libraries(${TEST_NAME} PRIVATE $<IF:$<BOOL:${MSVC}>,xtc,xtc_asan> Threads::Threads ${DAVROS_LIBM} ${CMAKE_DL_LIBS})
        target_compile_options(${TEST_NAME} PRIVATE ${TEST_COPTS})
        target_link_options(${TEST_NAME} PRIVATE
            $<$<NOT:$<BOOL:${MSVC}>>:-fsanitize=address -fsanitize=undefined>
        )
        # Tests read repo-relative assets (README.md, tests/assets/...) exactly like
        # `make test`, which runs from the source root.
        add_test(NAME ${TEST_NAME} COMMAND ${TEST_NAME} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    endforeach()
    # Backend modules the loader must refuse (another ABI, another
    # TransformerWeights, another davros version) and one it must load. Not
    # beside davros (the build dir), which would load them by name: the
    # test finds them through DAVROS_BACKEND_PATH.
    set(FAKE_KINDS abi size id ok old oldid prev abi11 abi12 abi13 abi16 abi17 abi18 abi19)
    foreach(FAKE ${FAKE_KINDS})
        add_library(davros-fake${FAKE} MODULE tests/modules/backend_fake_module.c)
        target_compile_definitions(davros-fake${FAKE} PRIVATE FAKE_KIND=FAKE_${FAKE})
        set_target_properties(davros-fake${FAKE} PROPERTIES PREFIX ""
                              LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/test-modules)
        if(MSVC)
            # backend.h reaches <pthread.h> (encoder.h, thread_pool.h): libxtc's shims.
            target_include_directories(davros-fake${FAKE} SYSTEM PRIVATE ${XTC_SRC}/src/inc
                                       ${XTC_SRC}/src/inc/compat)
        endif()
        if(NOT WIN32)
            set_target_properties(davros-fake${FAKE} PROPERTIES SUFFIX ".so")
            find_package(Threads REQUIRED)
            target_link_libraries(davros-fake${FAKE} PRIVATE Threads::Threads)
            target_compile_definitions(davros-fake${FAKE} PRIVATE _POSIX_C_SOURCE=200809L)
        endif()
        add_dependencies(test_backend_load davros-fake${FAKE})
    endforeach()
    set_tests_properties(test_backend_load PROPERTIES
                         ENVIRONMENT DAVROS_BACKEND_PATH=${CMAKE_BINARY_DIR}/test-modules)
    # test_cu_nccl: cuda/cu_nccl.c (plain C) against stand-in NCCL libraries
    # beside the test binary (the Windows build has the stub and skips).
    target_sources(test_cu_nccl PRIVATE src/cuda/cu_nccl.c)
    if(NOT WIN32)
        foreach(FK ok old noabort fail)
            add_library(nccl-fake-${FK} MODULE tests/modules/nccl_fake.c)
            target_compile_definitions(nccl-fake-${FK} PRIVATE FAKE_NCCL=FAKE_${FK})
            set_target_properties(nccl-fake-${FK} PROPERTIES PREFIX "lib" SUFFIX ".so"
                                  OUTPUT_NAME nccl-fake-${FK}
                                  LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
            add_dependencies(test_cu_nccl nccl-fake-${FK})
        endforeach()
    endif()
    # The Vulkan tests drive vk/vk_model directly: they link the module's
    # sources and libvulkan (without DAVROS_VULKAN they build and skip).
    if(DAVROS_VULKAN)
        foreach(VK_TEST test_vk_model test_vk_ops test_vk_prefill)
            target_sources(${VK_TEST} PRIVATE ${VK_MODULE_SOURCES})
            target_compile_definitions(${VK_TEST} PRIVATE DAVROS_HAS_VULKAN)
            target_include_directories(${VK_TEST} PRIVATE ${VK_SHADERS_INC})
            target_link_libraries(${VK_TEST} PRIVATE Vulkan::Vulkan)
        endforeach()
    endif()
    # The CUDA tests drive cu_model directly, likewise.
    if(DAVROS_CUDA)
        foreach(CU_TEST test_cu_model test_cu_ops test_cu_prefill)
            target_sources(${CU_TEST} PRIVATE src/cuda/cu_backend.c src/cuda/cu_model.c src/cuda/cu_encoder.c
                src/cuda/cu_nccl.c
                           $<TARGET_OBJECTS:davros-cuda-kernels>)
            target_compile_definitions(${CU_TEST} PRIVATE DAVROS_HAS_CUDA)
            target_link_libraries(${CU_TEST} PRIVATE CUDA::cudart CUDA::cublas CUDA::cublasLt)
        endforeach()
    elseif(DAVROS_HIP)
        foreach(CU_TEST test_cu_model test_cu_ops test_cu_prefill)
            target_sources(${CU_TEST} PRIVATE src/cuda/cu_backend.c src/cuda/cu_model.c src/cuda/cu_encoder.c
                src/cuda/cu_nccl.c
                           $<TARGET_OBJECTS:davros-hip-kernels>)
            target_compile_definitions(${CU_TEST} PRIVATE DAVROS_HAS_CUDA DAVROS_HIP __HIP_PLATFORM_AMD__)
            target_link_libraries(${CU_TEST} PRIVATE hip::host roc::hipblas)
            # The host C++ compiler links (as the CUDA tests' does): a HIP
            # link would not pull in UBSan's C++ runtime.
            set_target_properties(${CU_TEST} PROPERTIES LINKER_LANGUAGE CXX)
        endforeach()
    endif()

    # Deterministic simulation of the engine (ROADMAP 2.5; `make check-dst` in
    # the Makefile). The engine sources are compiled against a libxtc built
    # --with-io-backend=sim (accel as in the real build, for the GPU fence
    # path) and installed into a prefix of its own, so only libxtc's public
    # headers are on the include path; tests/dst/fake_core.c stands in for
    # the batch core.
    option(DAVROS_DST "Build tests/dst/engine.c against a simulation libxtc (ctest dst_engine)" OFF)
    if(DAVROS_DST AND NOT MSVC)
        set(XTC_SIM_PREFIX ${CMAKE_BINARY_DIR}/xtc_sim-inst)
        set(XTC_SIM_CONF ${XTC_CONF})
        list(FILTER XTC_SIM_CONF EXCLUDE REGEX "^--with-(io-backend|tls)=")
        list(APPEND XTC_SIM_CONF --with-tls=none)
        ExternalProject_Add(xtc_sim_build
            SOURCE_DIR ${XTC_SRC}
            BINARY_DIR ${CMAKE_BINARY_DIR}/xtc_sim
            CONFIGURE_COMMAND ${CMAKE_COMMAND} -E env CC=${CMAKE_C_COMPILER}
                              "CFLAGS=-g -O1 -fsanitize=address -fsanitize=undefined"
                              "LDFLAGS=-fsanitize=address -fsanitize=undefined"
                              ${XTC_SRC}/dist/configure ${XTC_SIM_CONF} --with-io-backend=sim
                              --prefix=${XTC_SIM_PREFIX}
            BUILD_COMMAND ${DAVROS_XTC_MAKE} libxtc.a
            INSTALL_COMMAND ${DAVROS_XTC_MAKE} install
            BUILD_BYPRODUCTS ${XTC_SIM_PREFIX}/lib/libxtc-sim.a)
        file(MAKE_DIRECTORY ${XTC_SIM_PREFIX}/include)
        add_library(xtc_sim STATIC IMPORTED GLOBAL)
        set_target_properties(xtc_sim PROPERTIES IMPORTED_LOCATION ${XTC_SIM_PREFIX}/lib/libxtc-sim.a
            INTERFACE_INCLUDE_DIRECTORIES ${XTC_SIM_PREFIX}/include
            INTERFACE_SYSTEM_INCLUDE_DIRECTORIES ${XTC_SIM_PREFIX}/include)
        add_dependencies(xtc_sim xtc_sim_build)
        set(DST_LIB_SOURCES ${LIB_SOURCES})
        list(FILTER DST_LIB_SOURCES EXCLUDE REGEX
             ".*/(api/http_server|api/engine_child|runtime/xtc_rt|engine/batch_core|cli/batch_cmd)\\.c$")
        list(FILTER DST_LIB_SOURCES EXCLUDE REGEX
             ".*/(cli/cli_app|cli/repl|cli/eval_cmd|cli/quantize_cmd|agent/agent_loop)\\.c$")
        add_executable(dst_engine tests/dst/engine.c tests/dst/fake_core.c
                       ${DST_LIB_SOURCES}
                       ${DAVROS_KCOPY_OBJS})
        target_link_libraries(dst_engine PRIVATE xtc_sim Threads::Threads m ${DAVROS_LIBRT} ${CMAKE_DL_LIBS})
        target_compile_options(dst_engine PRIVATE -g -O1 -fsanitize=address -fsanitize=undefined)
        target_link_options(dst_engine PRIVATE -fsanitize=address -fsanitize=undefined)
        add_test(NAME dst_engine COMMAND dst_engine 200 WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    endif()
endif()
