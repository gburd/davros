# davros portability audit

Date: 2026-11-08. Tree: branch `rename-davros` at `79f0f91`. libxtc: `/home/gburd/ws/libxtc` (2.x, working tree as of the same date).

Targets: Linux (glibc, musl; x86-64, aarch64), macOS (Apple Silicon, x86-64), Windows (MSVC, MinGW, clang-cl; x86-64, ARM64), FreeBSD, and Solnix (illumos / SunOS 5.11: event ports, Solaris link-editor, gcc; x86-64 first, sparcv9 big-endian later).

Code citations are `path:line` at `79f0f91`, before the rename (`7f5de79`); file names such as `src/config/pz_config.c` are now `davros_config.c` and `PZ_*` names are `DAVROS_*`. The ARM dotprod and XGETBV items (Phase 0.1, 0.2) are fixed in `18e05b8`; the `cmd_exec.c` fork item (0.7) in `310bd71`. The rename itself is out of scope; section 1.11 lists every string the port has to touch anyway.

## Contents

- [0. Summary and what was tested](#0-summary-and-what-was-tested)
- [1. Inventory of non-portable constructs](#1-inventory-of-non-portable-constructs)
- [2. Per-category platform needs and libxtc coverage](#2-per-category-platform-needs-and-libxtc-coverage)
- [3. SIMD / ISA matrix](#3-simd--isa-matrix)
- [4. Build system and CI plan](#4-build-system-and-ci-plan)
- [5. Phased porting plan](#5-phased-porting-plan)
- [Appendix A. Reproducing the test builds](#appendix-a-reproducing-the-test-builds)

---

## 0. Summary and what was tested

### 0.1 Builds run for this audit

Every build ran in `/scratch/davros/port-build` on a copy of the tree (`git archive HEAD`). Nothing in the repo was changed.

| Target | Toolchain | Result |
|---|---|---|
| Linux x86-64 glibc | gcc 14.4, `make release` | builds, 0 warnings |
| Linux x86-64 glibc | clang 21.1, `make release` | builds, 0 warnings |
| Linux x86-64 musl 1.2.5 | `pkgsCross.musl64` gcc 15.3, `make release` | builds, 0 warnings; **92/92** test binaries pass (no sanitizers; `test_vision_e2e` needs `strawberry.jpg` in the working directory) |
| Linux aarch64 glibc | `pkgsCross.aarch64-multiplatform` gcc 15.3 | `make release` fails (`-march=native` is the host's). With `UNAME_M=aarch64 _HAS_AVX512VNNI=0 _HAS_AVXVNNI=0` and `-march=armv8.2-a+dotprod` it builds. Under qemu-user: **90/92** pass. Failures: `test_cmd_exec_rlimits` (RLIMIT_AS not enforced under qemu-user, environment) and `test_forward_batch` (6 asserts, a dispatch bug, see 3.4) |
| Linux s390x glibc (big-endian) | `pkgsCross.s390x` gcc 15.3, scalar | builds. Under qemu-user: 90/92 test binaries pass, **but every GGUF file written by llama.cpp is rejected** (`bad magic: 0x47475546`), see 1.13. `test_gguf_quant_new_formats` fails 6 asserts (IQ2_XXS/IQ3_XXS/IQ1_S byte-aliasing) |
| FreeBSD 15 x86-64 | `pkgsCross.x86_64-freebsd` clang 21.1 | compile only. 178/185 TUs compile as the Makefile invokes them. 7 fail because `-D_POSIX_C_SOURCE=200809L` hides BSD/XSI names. With `-D__BSD_VISIBLE=1` (and `<strings.h>` in `http_server.c`) all 185 compile and a FreeBSD ELF `pz` links. Not run |
| Windows x86-64 | `pkgsCross.mingwW64` gcc 15.3 (MinGW-w64, UCRT) | compile only. 158/185 TUs compile. 27 fail: `pthread.h` (MinGW in nixpkgs uses mcfgthread, no winpthreads), `sys/wait.h`, `sys/mman.h`, `arpa/inet.h`, `clock_gettime`, `nanosleep`, `sigjmp_buf`; `chat_template.cpp` fails on `mcfgthread/gthr.h` (toolchain packaging, not the code). Not linked |
| macOS, MSVC, Windows ARM64 | none available | code reading only; macOS has existing CI (`build-macos` job) |
| illumos x86-64 (headers only) | host gcc 14 with `-nostdinc` and the illumos-gate `usr/src/head` + `uts/common` + `uts/intel` headers from `/scratch/solnix/illumos-gate` (gate HEAD 2026-11-03), `__linux__` undefined, `__sun`/`__illumos__` defined | approximation, syntax only, no illumos libc or link. 182/185 TUs pass with the Makefile flags. 3 fail (`strncasecmp` in `http_server.c`, `flock` in `mapped_file.c`, `madvise` in `moe_ffn.c`). With `-D__EXTENSIONS__` all 185 pass |

Also checked: `-Wvla` over every `src/`, `tests/` and `tools/` TU (no VLAs anywhere); every `#include <immintrin.h>`/`<arm_neon.h>`/`<cpuid.h>` (all sit inside an ISA or arch guard); CMake source list against `find src` (in sync, 185 files).

### 0.2 Biggest blockers per platform

| Platform | Blockers (in order) |
|---|---|
| Linux glibc x86-64 | None. |
| Linux musl | None in the code. Release packaging only (static link, `-static-libstdc++`). |
| Linux aarch64 | Makefile: `-march=native` / `/proc/cpuinfo` VNNI probe / `-mfpu=neon` in CMake are host- or 32-bit-ARM-specific, so cross builds fail. `simd_dispatch.c:290` ignores `TN_FORCE_BACKEND=scalar` for the dotprod tier, which breaks `test_forward_batch` on every ARM host with dotprod (including Apple Silicon). Only the ternary packed matmul has NEON; every GGUF quant kernel (Q4_K, Q8_0, F16, ...) is scalar on ARM. |
| macOS | Works today (CI). `popen("sysctl")`/`popen("vm_stat")` for core count and free RAM; `MADV_ZERO_WIRED_PAGES` is not a prefetch hint; config/cache paths use XDG layout instead of `~/Library`; RLIMIT_AS not enforced (known). x86-64 macOS is not in CI. |
| FreeBSD | `_POSIX_C_SOURCE=200809L` without `__BSD_VISIBLE` hides `flock`, `madvise`, `strcasestr`, `_SC_NPROCESSORS_ONLN`, `INADDR_LOOPBACK` (7 TUs). Makefile is GNU make (`gmake` required). `<asm/hwcap.h>`/`getauxval` on aarch64 FreeBSD (needs `elf_aux_info`). `/proc` and `/sys` absent: physical-core count, cache sizes, free RAM, CPU model fall back to guesses. |
| Solnix / illumos | Same feature-macro class of failure as FreeBSD: under `-D_POSIX_C_SOURCE=200809L` illumos sets `_STRICT_SYMBOLS`/`_STRICT_POSIX` (`sys/feature_tests.h:179-200`) and hides `flock` (`sys/file.h:186`), `strcasestr` (`string.h:113-126`) and `madvise` (`sys/mman.h:265-268`) unless `__EXTENSIONS__` is defined (libxtc documents the same, `configure.ac:883`). All three exist in current illumos-gate (`flock` since 2015, `MSG_NOSIGNAL` since 2017), so `-D__EXTENSIONS__` is the fix. Link needs `-lsocket -lnsl`. `-static-libgcc`/`-static-libstdc++` and `-Wl,-z,relro` are GNU-ld-isms. On sparcv9: GGUF big-endian refusal (every model fails to load), no SIMD, `cpuid.h` excluded already. |
| Windows (all toolchains) | No `pthread` (thread pool is a stub that returns NULL: `thread_pool.c:405`, so the engine cannot start), no sockets (BSD socket code with `int` fds, `write()`/`close()` on sockets), no `fork`/`posix_spawn`/`pipe`/`waitpid` (agent sandbox, update checker, model download, config wizard), `sigaction`/`sigsetjmp` for the VNNI/VBMI SIGILL probe, `clock_gettime`/`nanosleep`, `mmap`/`madvise` outside `mapped_file.c`, `__builtin_*` and `__attribute__` under MSVC, `<stdatomic.h>` under MSVC needs `/experimental:c11atomics`, `<cpuid.h>` is GCC-only. Path handling assumes `/`. |
| Windows ARM64 | All of the above plus: ARM feature detection has no Windows branch (`cpu_features.c:154` is `TN_POSIX && !TN_APPLE` only), so dotprod is never detected; `IsProcessorFeaturePresent(PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE)` is the fix. |

### 0.3 What libxtc can and cannot give davros

libxtc's **public, installed** surface (`xtc_*.h`, exported via `dist/libxtc.map` `XTC_2.0 { global: xtc_*; ... local: *; }`) covers: monotonic/real clocks and thread sleep (`xtc.h`), thread-safe env and strlcpy (`xtc.h`), CPU count with cgroup/affinity awareness and NUMA node count (`xtc.h`, `xtc_runtime.h`), a portable filesystem layer including `$TMPDIR`/`GetTempPath` and directory iteration (`xtc_fs.h`), TCP listen/accept/dial with Winsock init and SIGPIPE suppression (`xtc_net.h`), OS process spawn on POSIX (`xtc_osproc.h`, NOSYS on Windows), TLS client with system trust store on OpenSSL/GnuTLS/mbedTLS/wolfSSL (`xtc_tls.h`; SChannel compiles, no hostname check), fiber-parking sync primitives (`xtc_sync.h`), a blocking offload pool (`xtc_blocking.h`), and a signal-driven graceful drain (`xtc_app_drain_on_signal`, NOSYS on Windows).

The **OS layer that would replace davros's pthread usage one-for-one** (`__os_thread_create`, `__os_mutex_*`, `__os_cond_*`, `__os_thread_set_affinity`, `__os_ncpus_perf`, `__os_mem_max`) lives in `src/inc/os_thread.h`, `os_cpu.h`, `os_time.h`. Those headers are not installed (absent from `LIB_HDRS_PUBLIC` in `dist/Makefile.in:307` and from `install_headers` in `meson.build:531`), and the symbols are `local:` in the version script. davros cannot use them from a shared libxtc. Options: link libxtc statically and include `src/inc` (works today, but against libxtc's ABI policy, `docs/abi-stability.md` [C7]/[C8]), or ask libxtc to promote a small `xtc_thread_*`/`xtc_mutex_*`/`xtc_cond_*`/`xtc_thread_pin` set to public. This is the one decision that changes the shape of the port; it is called out again in section 2.1.

libxtc has nothing for: CPU ISA feature detection (CPUID, HWCAP, `hw.optional.*`, `IsProcessorFeaturePresent`), cache topology, physical vs logical cores, available (not total) memory, read-only file mapping with madvise hints, terminal/TTY/console handling, `dlopen`, byte-order helpers, and an HTTP client or server. davros keeps or adds these itself.

libxtc's public headers also have a C99 problem: `xtc_proc.h:684` uses `sigjmp_buf`, which `<setjmp.h>` only declares with a POSIX feature macro; `xtc.h` + `xtc_proc.h` fails with plain `-std=c11` and passes with `-D_POSIX_C_SOURCE=200809L` (davros already sets that). libxtc is C11 (`_Alignas`, `_Atomic`); davros is C99. Adopting libxtc moves davros to `-std=c11` in practice, which also legitimises the `<stdatomic.h>` use davros already has (`thread_pool.h:6`, `metrics.h:11`, both C11 headers compiled under `-std=c99` today).

---

## 1. Inventory of non-portable constructs

Line numbers are against `79f0f91`. "Linux-only" means the code compiles elsewhere but silently returns a fallback value.

### 1.1 POSIX threads and synchronization

| File:line | Construct | Notes |
|---|---|---|
| `include/threading/thread_pool.h:9,30-33` | `pthread_t *`, `pthread_mutex_t`, 2x `pthread_cond_t` inside `#if TN_POSIX` | Struct layout differs per platform. |
| `src/threading/thread_pool.c:8-399` | worker pool: `pthread_create/join`, mutex/cond, spin with `_mm_pause` | The core parallel-matmul engine. |
| `src/threading/thread_pool.c:403-429` | `#else` Windows stub: `threadpool_create` returns NULL | `main.c:317` then aborts with "Failed to create thread pool". The engine cannot run on Windows at all. |
| `src/threading/thread_pool.c:67-72` | `CPU_RELAX()` = `_mm_pause` on x86, empty elsewhere | ARM should use `yield` (libxtc `__os_cpu_relax`, `os_cpu.h:50`, header-only but not installed). |
| `include/threading/thread_pool.h:6`, `include/api/metrics.h:11` | `<stdatomic.h>` in a `-std=c99` build | Works with gcc/clang as an extension. MSVC needs `/std:c11 /experimental:c11atomics` (libxtc `windows-matrix.md` documents the same flag). |
| `src/api/batch_scheduler.c:12,29,59-66,399-489` | mutex, 2 conds, 1 thread | Parallel serving scheduler. |
| `src/api/gen_queue.c:6-17,73,135` + `include/api/gen_queue.h:25,34-35` | mutex + cond + `pthread_cond_timedwait` against `CLOCK_REALTIME` | Wall-clock deadline: a clock step changes queue timeouts. Use a monotonic condvar or libxtc `xtc_sem_acquire(…, timeout_ns)`. |
| `src/api/cancel.c:13,18` + `include/api/cancel.h:14,25` | mutex | `cancel.h` includes `<pthread.h>`, and ~15 API/CLI TUs include `cancel.h` transitively, which is why so many MinGW compiles failed. |
| `src/api/config_endpoint.c:10,95` | `PTHREAD_MUTEX_INITIALIZER` | static init. |
| `src/api/http_server.c:90,109-113,1104-1110,1137,1196-1205,1285` | static mutex, detached per-connection thread, listener thread stored as `void *` to a malloc'd `pthread_t` | |
| `include/api/api_server.h:33,51,72` | `pthread_mutex_t generation_mutex` in a public struct | |
| `src/update/update_check.c:6,405-516` | static mutex, background thread | |
| `src/core/hardware_profile.c:80,174-204` | up to 8 short-lived threads for the DRAM bandwidth probe | |
| `src/tokenizer/tokenizer_decode.c:108-112` | `__declspec(thread)` on `TN_WIN32`, `__thread` otherwise | MinGW gcc ignores `__declspec(thread)` with a warning (verified), so the buffer becomes a shared static on MinGW: a data race. Use `_Thread_local` (C11) or libxtc's `XTC_THREAD_LOCAL` pattern (`os_thread.h:26`). |
| `src/core/calibration.c:317-318`, `src/cli/main.c:234,243,278,280` | `setenv`/`unsetenv` to pass `TN_FORCE_BACKEND` between modules | Not thread-safe, no `setenv` on Windows. |

### 1.2 Sockets and the HTTP server

| File:line | Construct | Notes |
|---|---|---|
| `src/api/http_server.c:86-88` | `<sys/socket.h>`, `<netinet/in.h>`, `<arpa/inet.h>` | No `#if`. |
| `src/api/http_server.c:1151` | `signal(SIGPIPE, SIG_IGN)` | Process-wide; needs `SO_NOSIGPIPE` on macOS anyway for raw `write()`. No SIGPIPE on Windows. |
| `src/api/http_server.c:1154-1176` | `socket(AF_INET)`, `SO_REUSEADDR`, bind `INADDR_LOOPBACK`, `listen(16)` | IPv4 only. `INADDR_LOOPBACK` hidden on FreeBSD under `_POSIX_C_SOURCE` (verified). |
| `src/api/http_server.c:1088,1097` | `accept`, `inet_ntoa` | `inet_ntoa` is not thread-safe. |
| `src/api/http_server.c:916` | `recv` | |
| `src/api/http_server.c:153,154,172,173,289,290,479,549` | `write(fd, …)` on a socket | Winsock needs `send()`; `write()` on a SOCKET fails. |
| `src/api/sse_stream.c:13,48` | `write()` with EINTR retry | same. |
| `src/api/static_assets.c:11,62,68,108,137` | `write()` | same. |
| `src/api/http_server.c:906-1061` | `close(fd)` on sockets | Winsock needs `closesocket()`. |
| `src/api/http_server.c:1271-1282` | `shutdown(SHUT_RDWR)` + `close` to unblock `accept` | Winsock constant is `SD_BOTH`. |
| `src/api/http_server.c:930` | `strcasestr` | GNU/BSD extension; absent on Windows; hidden on FreeBSD under `_POSIX_C_SOURCE` (verified) and on illumos without `__EXTENSIONS__` (`string.h:113-126`). |
| `src/api/http_server.c:873-885`, `src/api/config_endpoint.c:71,76` | `strncasecmp` | `<strings.h>` on POSIX, `_strnicmp` on MSVC. |
| `src/api/http_server.c:592-605` | `mkstemp("/tmp/pz-vision-upload-XXXXXX")` | Hard-coded `/tmp`. |
| `src/distributed/tensor_rpc.c:2-9` | sockets, `getaddrinfo` (AF_INET only), `TCP_NODELAY` | |
| `src/distributed/tensor_rpc.c:14` | `send(…, MSG_NOSIGNAL)` | Absent on older macOS SDKs (needs `SO_NOSIGPIPE`) and on Windows; illumos has it since 2017 (illumos 8409). See note below. |
| `src/distributed/tensor_rpc.c:89-102` | `RpcHeader` and float payloads sent in host byte order | Two nodes of different endianness exchange garbage. Fine for a homogeneous cluster; must be documented or fixed with explicit LE. |
| `src/agent/cmd_exec.c:205-211` | `select()` on a pipe | `select` on Windows works on sockets only. |

Note on `MSG_NOSIGNAL` and macOS: the macOS CI job builds with the Makefile, which compiles `tensor_rpc.c`. Recent macOS SDKs (13+) do define `MSG_NOSIGNAL`, which is why it builds. Older SDKs do not. libxtc handles both (`src/io/io_net.c:95-110`).

### 1.3 mmap, madvise, mlock, huge pages

| File:line | Construct | Notes |
|---|---|---|
| `src/memory/mapped_file.c:7-120` | `open`/`flock(LOCK_SH|LOCK_NB)`/`fstat`/`mmap(MAP_PRIVATE|MAP_POPULATE)` | `MAP_POPULATE` is `#define`d to 0 off Linux (line 57). `flock` is not POSIX: hidden on FreeBSD under `_POSIX_C_SOURCE` (verified) and on illumos without `__EXTENSIONS__` (`sys/file.h:186`); absent on Windows. |
| `src/memory/mapped_file.c:71-72` | `posix_madvise(RANDOM)` then `posix_madvise(WILLNEED)` | portable POSIX. |
| `src/memory/mapped_file.c:89-93` | `MADV_HUGEPAGE` on Linux; `MADV_ZERO_WIRED_PAGES` on Apple | The Apple branch is not a huge-page or prefetch hint: `MADV_ZERO_WIRED_PAGES` only says "zero wired pages on unmap". It does nothing useful here; remove it. FreeBSD equivalent of populate is `MAP_PREFAULT_READ` (`sys/mman.h:105`, verified); illumos uses `memcntl(MC_HAT_ADVISE)` for large pages. |
| `src/memory/mapped_file.c:122-166` | Win32 `CreateFileA`/`CreateFileMappingA`/`MapViewOfFile` | Exists. ANSI path API (no UTF-8 paths), no `FILE_SHARE_DELETE`, no `PrefetchVirtualMemory`. Untested: no Windows build exists. |
| `src/memory/mapped_file.c:170-183` | `mapped_file_release` uses `MADV_DONTNEED` on Linux only | Elsewhere a no-op; RSS stays high. macOS: `MADV_FREE_REUSABLE` is not valid on file maps; `msync(MS_INVALIDATE)` or `madvise(MADV_DONTNEED)` both work on BSD/illumos for read-only private file maps. |
| `src/memory/aligned_alloc.c:1-4,61-110` | `_DEFAULT_SOURCE`; `MADV_DONTNEED` lazy zeroing and `MADV_POPULATE_WRITE` on Linux only | macOS memsets the whole buffer (known; `mistakes.md` 2026-10-21). Windows path uses `_aligned_malloc` (line 213-224). |
| `src/memory/file_backed.c:1-90` | `mkstemp`, `unlink`, `posix_fallocate`/`F_PREALLOCATE`, `mmap(MAP_SHARED)`, `statvfs`, `posix_madvise` | Windows stub returns `TN_ERR_UNSUPPORTED` (`--kv-offload` unavailable). illumos has `posix_fallocate` (since 2014) and `statvfs`. |
| `src/memory/safe_alloc.c:27-28` | `sysconf(_SC_PHYS_PAGES)` | |
| `src/transformer/moe_ffn.c:20,94-110` | `<sys/mman.h>`, `madvise(MADV_WILLNEED)` with no `#if` | Fails to compile on Windows (verified) and on FreeBSD under `_POSIX_C_SOURCE` (verified). `posix_madvise(POSIX_MADV_WILLNEED)` is the portable spelling; on Windows `PrefetchVirtualMemory`. |
| `src/core/qwen35_run_state.c:71,90` | comments assume `MAP_POPULATE` | RAM budget logic assumes resident weights. |
| No use of `mlock`, `MAP_HUGETLB`, `O_DIRECT` anywhere. | | |

### 1.4 /proc and /sys reads

All of these compile everywhere and return a fallback where the file is missing. The fallbacks are poor.

| File:line | Reads | Fallback off Linux |
|---|---|---|
| `src/threading/thread_pool.c:29-65` | `/proc/cpuinfo` physical id/core id | logical count, so `use_blocking_wait` (n >= 2*phys) is never true off Linux |
| `src/threading/cpu_probe.c:23-57` | `/proc/cpuinfo` (x86 only) | logical/2 |
| `src/core/hardware_profile.c:240-271` | `/proc/cpuinfo` | macOS: `popen("sysctl -n hw.physicalcpu")` (line 281); other POSIX: `ncpu/2` (line 297) |
| `src/core/calibration.c:34-55` | `/proc/cpuinfo` "model name" | empty string, so the calibration fingerprint never distinguishes CPUs |
| `src/core/bw_cache.c:34` | `/proc/cpuinfo` "model name" | empty; bandwidth cache key loses the model |
| `src/core/calibration.c:105-153` | `/proc/stat` background load | -1 (skipped) |
| `src/kv_cache/kv_strategy.c:61-114` | `/proc/meminfo` MemAvailable | `_SC_AVPHYS_PAGES` (free pages, too low on Linux/FreeBSD/illumos) or `_SC_PHYS_PAGES` (total, too high: macOS). Windows: `GlobalMemoryStatusEx().ullAvailPhys` |
| `src/core/hardware_profile.c:438-478` | MemAvailable, then `sysinfo()`/`popen("vm_stat")`/total/2 | |
| `src/threading/cache_probe.c:36-58` | `/sys/devices/system/cpu/cpu0/cache/index*/` | x86: CPUID leaf 4 (Intel only; AMD uses 0x8000001D); ARM: hard-coded fallbacks |
| `src/cli/config_cmd.c:327` | `execv("/proc/self/exe", …)` | falls through to `execvp("pz")` (PATH lookup, wrong after rename) |
| `tools/bench_sweep_seq.py:41,43` | `/proc/cpuinfo` | tooling only |
| `Makefile:280-289` | `grep avx512_vnni /proc/cpuinfo` at build time | Darwin uses `sysctl`; other OSes get 0, so VNNI kernels are not built on FreeBSD/illumos x86 even when the CPU has VNNI |

### 1.5 sysconf

| File:line | Name | Status |
|---|---|---|
| `thread_pool.c:32,63`, `cpu_probe.c:64`, `hardware_profile.c:274,287,292,297,299`, `config_cmd.c:165` | `_SC_NPROCESSORS_ONLN` | Not POSIX; hidden on FreeBSD under `_POSIX_C_SOURCE=200809L` (verified, 3 TUs fail), needs `_DARWIN_C_SOURCE` on macOS (Makefile line 7-11 handles macOS only); visible unconditionally on illumos (`sys/unistd.h`). Ignores cgroup quota and affinity mask; libxtc `xtc_ncpus()` honours both. |
| `hardware_profile.c:361,453,470`, `safe_alloc.c:28`, `kv_strategy.c:95-99`, `aligned_alloc.c:57,87,102`, `file_backed.c:74`, `mapped_file.c:172` | `_SC_PHYS_PAGES`, `_SC_AVPHYS_PAGES`, `_SC_PAGESIZE` | `_SC_PAGESIZE` POSIX; the other two are extensions (present on Linux, FreeBSD, illumos, macOS has only PHYS). |
| `config_cmd.c:165` | `printf("%ld", sysconf(...))` | fine (`long`). |

### 1.6 CPU feature detection

| File:line | Mechanism | Gaps |
|---|---|---|
| `src/math/cpu_features.c:7-50` | `<cpuid.h>` `__get_cpuid_count(7,0)` and `(7,1)` | GCC/Clang header. MSVC needs `<intrin.h>` `__cpuidex`. **No XGETBV/OSXSAVE check**: AVX/AVX-512 bits are trusted without confirming the OS saves YMM/ZMM state. On a kernel or hypervisor with AVX-512 disabled via XCR0 this selects AVX-512 kernels and SIGILLs. The SIGILL probe below covers VNNI/VBMI only, not AVX2/AVX-512F. |
| `src/math/cpu_features.c:52-148` | `sigaction(SIGILL)` + `sigsetjmp/siglongjmp` to execute a VBMI and a VNNI instruction | POSIX only; MinGW fails (`sigjmp_buf` unknown, verified). On Windows use SEH (`__try/__except`) under MSVC/clang-cl, or drop the probe and rely on XGETBV + CPUID. Not thread-safe (global jmpbuf; called once at startup, acceptable). |
| `src/math/cpu_features.c:154-181` | Linux ARM: `<sys/auxv.h>` + `<asm/hwcap.h>`, `getauxval(AT_HWCAP/AT_HWCAP2)` | Guard is `TN_POSIX && !TN_APPLE`, so FreeBSD/aarch64 and illumos/aarch64 try to include `<asm/hwcap.h>` and fail (FreeBSD: verified header missing). FreeBSD: `elf_aux_info(AT_HWCAP, …)` (`sys/auxv.h:36`, verified). illumos: `getisax()` / `AT_SUN_HWCAP`. musl has `getauxval`. |
| `src/math/cpu_features.c:183-199` | Apple: `sysctlbyname("hw.optional.arm.FEAT_DotProd")`, `FEAT_BF16` | Correct. Missing `FEAT_I8MM` (M2+), which is the next useful int8 tier. |
| `src/math/cpu_features.c:231-237` | No Windows ARM branch | Windows ARM64 never detects dotprod. Needs `IsProcessorFeaturePresent(PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE)` (llama.cpp `ggml-feats.h:161` does this). |
| `src/threading/cache_probe.c:8-10,60-84` | CPUID leaf 4 | Intel deterministic cache leaf only. AMD reports via 0x8000001D. macOS: `hw.l1dcachesize`/`hw.l2cachesize`/`hw.l3cachesize` sysctls are unused. Windows: `GetLogicalProcessorInformationEx(RelationCache)` unused. |
| `src/core/hardware_profile.c:280-289` | `popen("sysctl -n hw.physicalcpu")` | The comment says this avoids `sys/sysctl.h` under strict C99; `cpu_features.c:184` already includes `<sys/sysctl.h>` and calls `sysctlbyname` in the same build. Spawning a shell at startup is unnecessary. |
| `src/core/hardware_profile.c:450-466` | `popen("vm_stat")` and parse | Use `host_statistics64(HOST_VM_INFO64)`. |

### 1.7 CPU affinity / pinning

None. No call to `sched_setaffinity`, `pthread_setaffinity_np`, `cpuset_setaffinity`, `processor_bind`, `thread_policy_set` or `SetThreadAffinityMask` anywhere in `src/`. The thread pool relies on the OS scheduler. `tools/*.sh` use `taskset` (2 hits) for benchmarks only. libxtc has an affinity call, but it is internal (`__os_thread_set_affinity`, `os_thread.h:142`; implemented for Linux, FreeBSD, illumos `processor_bind`, macOS affinity tags, Windows `SetThreadAffinityMask`, `os_thread.c:243-300`).

### 1.8 Signals

| File:line | Use | Windows | illumos/BSD |
|---|---|---|---|
| `src/cli/main.c:5,932-947` | `sigaction(SIGINT/SIGTERM)` + `pause()` loop for `--server` | `pause()` and `sigaction` absent; use `SetConsoleCtrlHandler` + an event | fine |
| `src/api/http_server.c:1151` | `signal(SIGPIPE, SIG_IGN)` | not needed | fine |
| `src/math/cpu_features.c:53-147` | SIGILL probe (see 1.6) | SEH | fine |
| `src/agent/cmd_exec.c:235` | `kill(pid, SIGKILL)` | `TerminateProcess` | fine |

### 1.9 fork / exec / popen / posix_spawn

| File:line | Use | Notes |
|---|---|---|
| `src/agent/cmd_exec.c:126-249` | Tool sandbox: `pipe`, `fork`, `dup2`, `setrlimit(RLIMIT_CPU, RLIMIT_AS)`, `execv` from `{"/bin","/usr/bin"}`, non-blocking read + `select` + `waitpid(WNOHANG)` + `kill(SIGKILL)` | `fork()` in a multithreaded process (the thread pool is already running when the agent loop runs): only async-signal-safe calls are allowed in the child. `setrlimit` and `snprintf` (via `resolve_trusted_path`, line 41) run in the child after fork, which is not async-signal-safe. Use `posix_spawn` with the path resolved before spawning, or libxtc `xtc_osproc_spawn` (which already resolves PATH before fork, `xtc_osproc.h` header comment). RLIMIT_AS: not enforced on macOS (known, `mistakes.md` 2026-09-21) and not under qemu-user (seen in this audit). illumos supports both rlimits. Trusted dirs: on NixOS `/bin` and `/usr/bin` hold only `sh`/`env`; on illumos the allow-listed tools are in `/usr/bin` (and `/usr/gnu/bin`, `/usr/xpg4/bin` for POSIX variants, which matters for `date +FMT`); on Windows the concept needs a different design (job objects with `JOB_OBJECT_LIMIT_PROCESS_MEMORY`, or no sandbox and a stricter allow-list). |
| `src/agent/cmd_exec.c:1-5,94-98` | `realpath` + `getcwd` + `PATH_MAX` symlink check | Windows: `_fullpath`/`GetFinalPathNameByHandleW`; `PATH_MAX` is not defined by MSVC. |
| `src/update/update_check.c:271-330` | `posix_spawnp("curl", …)` with file actions, `waitpid` | Windows stub returns -1 (line 331), so update checks silently never work there. `curl` is not installed by default on FreeBSD or many illumos images. |
| `src/cli/model_catalog.c:140-148,151-196` | `posix_spawnp("curl"…)`, fallback `wget` | Same `curl` dependency. Windows stub: "Downloading is not supported". |
| `src/cli/config_cmd.c:303-332` | `posix_spawnp("sh", "-c", "sleep 4; xdg-open URL")` then `execv("/proc/self/exe")`/`execvp("pz")` | Opener: macOS `open`, X11/Wayland `xdg-open`, Windows `ShellExecuteW`, illumos usually `xdg-open` if a desktop exists. Self-exec: Linux `/proc/self/exe`, FreeBSD `/proc` is not mounted by default (`sysctl KERN_PROC_PATHNAME`), macOS `_NSGetExecutablePath`, illumos `getexecname()` or `/proc/self/path/a.out`, Windows `GetModuleFileNameW`. |
| `src/cli/config_cmd.c:14`, `model_catalog.c:17`, `update_check.c:20` | `extern char **environ` | MSVC: `_environ`; macOS shared libs should use `_NSGetEnviron()` (fine in an executable). |

### 1.10 Filesystem paths and config directories

| File:line | Path | Notes |
|---|---|---|
| `src/config/pz_config.c:94-97` | `$PZ_CONFIG`, `$XDG_CONFIG_HOME/project-zero/config.toml`, `$HOME/.config/project-zero/config.toml` | macOS convention: `~/Library/Application Support/davros/`. Windows: `%APPDATA%\davros\`. No `HOME` on Windows: returns -1, so the config subsystem is disabled. |
| `src/core/bw_cache.c:52-56` | `$PZ_CACHE_DIR`, `$XDG_CACHE_HOME/project-zero/membw`, `~/.cache/project-zero/membw` | macOS: `~/Library/Caches/davros/`. Windows: `%LOCALAPPDATA%\davros\cache\`. |
| `src/update/update_check.c:192-200` | same pattern for update cache | |
| `src/cli/model_catalog.c:119-126`, `src/cli/config_cmd.c:356-359` | `$XDG_DATA_HOME/project-zero/models`, `~/.local/share/project-zero/models` | Windows: `%LOCALAPPDATA%\davros\models`. |
| `src/core/calibration.c:72-89` | `$HOME/.project-zero/calibration.bin`, then `getpwuid`, then `/tmp/pz_calibration.bin` | Inconsistent with the XDG cache used by `bw_cache.c`. Non-POSIX: `calibration.bin` in the current directory. `mkdir(path, 0755)` is two-argument POSIX; MSVC `_mkdir` takes one. |
| `src/config/pz_config.c:427-436`, `bw_cache.c:97`, `update_check.c:228-235`, `model_catalog.c:128-139` | four hand-written `mkdir -p` loops splitting on `/` | Duplicated; none handles `\` or drive letters. |
| `src/api/http_server.c:592`, `src/core/calibration.c:84` | hard-coded `/tmp` | `xtc_fs_tmpdir()`. |
| `src/memory/file_backed.c:37-38` | `"%s/pz-kv-XXXXXX"` | separator. |
| `src/api/static_assets.c:37-48,81-84` | `static_assets_path_is_safe` splits on `/` only; `snprintf("%s%s", static_dir, path)` | On Windows `GET /..%5c..%5cfile` style input (after any URL decoding) or a literal `\..\` passes the check and `fopen` accepts `\`. Must reject `\` and `:` on Windows. |
| `src/agent/cmd_exec.c:62-76` | `path_arg_is_safe` treats `/` and `~` as the only absolute markers | Windows: `C:\`, `\\server\`, `\`. |
| `src/cli/config_cmd.c:11,70-73` | `opendir`/`readdir` for model discovery | `xtc_fs_dir_open/next/close`. |
| `src/rag/vector_db.c:74-77`, `src/core/calibration.c:508,541` | binary `fopen(…, "rb"/"wb"/"r+b")` | correct mode flags already. Text-mode writes (`bw_cache.c:111`, `update_check.c:254`, `main.c:183`) produce CRLF on Windows, harmless for the readers here. |
| `src/api/static_assets.c:97-99` | `fseek`/`ftell` returning `long` | 2 GiB limit on Windows (LLP64). Static assets are small; acceptable. |
| Every `fopen(path)` | narrow `char *` path | Windows: non-ASCII paths fail unless the process uses the UTF-8 code page (manifest `activeCodePage=UTF-8`, Windows 10 1903+). libxtc's Windows `xtc_fs_open` also uses the ANSI APIs (`_open`, `FindFirstFileA`, `GetTempPathA`: `os_file.c:50,217,243`), so it does not fix this. |

### 1.11 Product-name strings that the port touches

The port rewrites these paths anyway, so it is the cheapest point to apply the davros names: `PZ_CONFIG`, `PZ_CACHE_DIR`, `PZ_NO_CONFIG`, `PZ_MODEL_CATALOG`, `PZ_BW_REPROBE`, `PZ_NO_UPDATE_CHECK`, `PZ_MOE_FUSED`, `PZ_Q4K_VNNI`, `PZ_Q8A_VNNI`, `PZ_<KEY>` (generated in `pz_config.c:465`), `TN_FORCE_BACKEND`, `TN_PROFILE`, `TN_STEP_TIMING`, `PROJECT_ZERO_AGENT_AUTO_APPROVE`; directories `project-zero`, `.project-zero`; temp prefixes `pz-kv-`, `pz-vision-upload-`; User-Agent `project-zero/%s` (`update_check.c:380`); `execvp("pz")` (`config_cmd.c:328`); binary name `pz` in `Makefile:99`, `CMakeLists.txt:391`, `install.sh`, `release.yml`. 38 string hits in `src/`.

### 1.12 Terminal / TTY

| File:line | Construct | Notes |
|---|---|---|
| `src/cli/main.c:205,839`, `src/cli/repl.c:185`, `src/cli/config_cmd.c:353` | `isatty(fileno(...))` | MSVC: `_isatty(_fileno())`. |
| `include/cli/color.h:27-32`, `src/cli/banner.c:58,61`, `src/cli/live_stats.c:55`, `src/cli/progress.c:17`, `src/agent/user_approval.c:12,15` | raw ANSI escapes, `ESC 7`/`ESC 8` save/restore, `ESC[999;1H` | Windows console needs `SetConsoleMode(…, ENABLE_VIRTUAL_TERMINAL_PROCESSING)` once at startup (Windows 10 1607+); otherwise escapes print literally. `user_approval.c` prints colour unconditionally, ignoring `NO_COLOR` and non-TTY output. |
| `src/cli/repl.c:76`, `src/agent/user_approval.c:18-20`, `src/cli/config_cmd.c:228` | line input with `fgets`/`getchar` | No raw mode, no `termios`, no `ioctl(TIOCGWINSZ)` anywhere. Portable as is. UTF-8 input on Windows consoles needs `SetConsoleCP(CP_UTF8)`/`SetConsoleOutputCP(CP_UTF8)`. |
| `src/cli/main.c:4` | `<unistd.h>` | |

### 1.13 Endianness

GGUF is little-endian by default; llama.cpp also writes big-endian GGUF (`gguf_writer.py:88` `endianess=GGUFEndian.BIG`, and `gguf_convert_endian.py` converts F32/F16/BF16, Q4_0..Q8_0, K-quants, IQ4_NL/IQ4_XS, TQ1_0/TQ2_0 only; it refuses other IQ types).

| File:line | Read | Effect on a big-endian host |
|---|---|---|
| `src/core/gguf_reader.c:9-28` | `read_u64/u32/u16` = `memcpy` into a native integer | All header, metadata, and tensor-info fields are read in host order. On s390x every little-endian GGUF fails at the magic check (verified with llama.cpp vocab GGUFs: `bad magic: 0x47475546`). |
| `include/core/gguf_reader.h:20` | `GGUF_MAGIC 0x46554747u /* "GGUF" LE */` | Compared after a native read. A BE GGUF (written by llama.cpp's converter on a BE host) would pass the magic check on a BE host and then work, since all fields are BE; so BE hosts can only use BE files today, and nothing detects a mismatch other than the magic. |
| `src/cli/main.c:224-227` | 4-byte magic `fread` into `uint32_t` | same. |
| `src/tokenizer/tokenizer_gguf.c:185-200,310` | `memcpy` of float32 scores and int32 token types | host order. |
| `src/core/gguf_quant.c` (37 `memcpy` sites, e.g. lines 57, 140-141, 222, 299) | fp16 `d`/`dmin` scales, `qh` 32-bit masks | host order. |
| `src/core/gguf_quant.c:860-866` | `memcpy(aux32, qs, 8)` then `aux8 = (uint8_t *)aux32` | Mixes byte and word views of the same bytes: correct on LE only, and still wrong on BE even with a BE file because the reference format defines `aux8` as file bytes. `test_gguf_quant_new_formats` fails here on s390x (IQ2_XXS, IQ3_XXS, IQ1_S). |
| `src/core/gguf_quant.c:1296,2232`, `src/core/lora_load.c:50`, `src/core/gguf_loader.c:90,1406,1640` | `(const uint16_t *)` casts over file data | host order (and see 1.14 for alignment). |
| `src/math/*.c` kernels | load fp16 scales and packed nibbles with `memcpy` or SIMD loads | host order; x86/ARM kernels are only built on LE targets anyway. |
| `src/core/config.c:15-28` | native `.bin` format: `memcpy(cfg, ptr, 40)` raw struct | host order and host struct layout. |
| `src/tokenizer/tokenizer_load.c:96-147` | legacy tokenizer `.bin`: `fread(&int)` | host order, assumes `sizeof(int)==4`. |
| `src/core/calibration.c:514-551` | `fwrite(result, sizeof(*result))` | host-local cache; fine as long as the file is not shared across machines. |
| `src/rag/vector_db.c:18,89-178` | vector DB on disk: u32 header, float rows | host order: a DB file is not portable between LE and BE hosts. |
| `src/distributed/tensor_rpc.c:89-102` | wire format in host order | see 1.2. |

Recommendation: refuse, do not swap. davros should read the magic as four bytes (`"GGUF"`), read the version as LE, and if the host is BE (or the version reads as a byte-swapped small number, the same test llama.cpp's reader uses, `gguf_reader.py:148`) fail with a clear message: "big-endian hosts are not supported" or "this GGUF is big-endian; convert it". Swapping every quant block in place on load would double the load path and touch every kernel; the population of BE inference hosts (s390x, sparcv9) is tiny. If BE support is wanted later, the minimum is: LE readers in `gguf_reader.c` (`read_u32` etc. as byte assembly), LE readers for tokenizer arrays, and accepting only BE-converted GGUFs for tensor data (llama.cpp's own BE path). sparcv9 Solnix would then run scalar on BE GGUFs.

### 1.14 Unaligned access

GGUF v2+ aligns the tensor data region and each tensor offset to `general.alignment` (default 32). davros hard-codes 32 (`gguf_reader.c:296`) and ignores a `general.alignment` key; a file with a different alignment loads with wrong tensor pointers. Fix: read the key.

Within that, the code mostly does the right thing: metadata arrays and block scales go through `memcpy` (`tokenizer_gguf.c:192-200` documents why). Remaining direct casts over file bytes:

- `src/core/gguf_quant.c:1296` `(const uint16_t *)(blk + 2)` in IQ2_XS: block size is 74 bytes, so for odd block indices `blk + 2` is only 2-byte aligned (fine for `uint16_t`), but block `b` starts at `74*b` from a 32-aligned base: `74*b + 2` is always even. OK.
- `src/core/lora_load.c:50` `(const uint16_t *)((const char *)base + *off)`: `*off` comes from the LoRA file layout; if an odd offset is ever produced this is UB and a SIGBUS on sparcv9. Use `memcpy`.
- `src/core/gguf_loader.c:90,187,1394,1406,1629,1640`: `(const float *)`/`(const uint16_t *)t->data`. Safe given 32-byte tensor alignment.
- `src/math/ternary_matmul_lut_avx512bw.c:150-186`: aligned loads from `__attribute__((aligned(64)))` stack arrays: correct on GCC/Clang; MSVC needs `__declspec(align(64))` or `_Alignas`.

On SPARC every misaligned scalar load traps (SIGBUS), so the `memcpy` discipline must be kept. Running the test suite under `-fsanitize=alignment` (part of UBSan, already in `make test`) is the cheap guard.

### 1.15 GCC/Clang-only builtins, attributes, intrinsics

| File:line | Construct | MSVC equivalent |
|---|---|---|
| `include/core/platform.h:170` | `TN_PREFETCH_T1` = `__builtin_prefetch(p,0,2)` | `_mm_prefetch((const char*)p, _MM_HINT_T1)` on x64; `__prefetch(p)` on ARM64; no-op otherwise. |
| `src/math/ternary_matmul_packed_dotprod.c:90,122`, `ternary_matmul_packed_neon.c:74`, `matmul_q4k.c:43` | raw `__builtin_prefetch` | use the macro. |
| `src/math/parallel_matmul.c:340,385,397,435` | `__builtin_memcpy` | plain `memcpy`. |
| `src/multimodal/vision_pipeline.c:67,68,80`, `vision_weights_load.c:227` | `__builtin_sqrtf` | `sqrtf` from `<math.h>`. |
| `src/core/hardware_profile.c:625-627` | `__attribute__((format(printf,2,3)))` | already `#if defined(__GNUC__)`. |
| `src/math/ternary_matmul_lut_avx512bw.c:150,151,177,178` | `__attribute__((aligned(64)))` | `_Alignas(64)` (C11) or a `TN_ALIGN(64)` macro. |
| `src/math/ternary_matmul_lut_avx512bw.c:78,383` | `restrict` keyword | C99 keyword; MSVC C mode accepts `restrict` only with `/std:c11`; `__restrict` otherwise. |
| `src/multimodal/image_load.c:10-14` | `#pragma GCC diagnostic` | MSVC ignores unknown pragmas with warning C4068. |
| `src/tokenizer/tokenizer_decode.c:109-111` | `__declspec(thread)` / `__thread` | `_Thread_local`. |
| `src/math/cpu_features.c:8`, `src/threading/cache_probe.c:9` | `<cpuid.h>` | `<intrin.h>` `__cpuidex`, `_xgetbv`. |
| Intrinsics headers (30 sites, listed in 3.1) | `<immintrin.h>` and `<arm_neon.h>`, all inside `TN_HAS_*` guards | MSVC defines `__AVX2__`/`__AVX512F__` only under `/arch:`. MSVC has no per-function `target` attribute and no `-mavx2` per TU in the same sense: per-file `/arch:AVX2` works in CMake via `set_source_files_properties(... COMPILE_OPTIONS /arch:AVX2)`. `/arch:AVX512` sets `__AVX512F__ __AVX512BW__ __AVX512DQ__ __AVX512VL__ __AVX512CD__` but not `__AVX512VNNI__` or `__AVXVNNI__`; MSVC has no flag that defines those macros (as of VS 17.x), so the VNNI kernels need a manual define, or clang-cl. |
| No inline asm, no `__int128`, no `typeof`, no statement expressions, no VLAs, no `_Generic`. | | |
| `src/math/ternary_matmul_lut_avx512bw.c:52-62` | `posix_memalign`/`aligned_alloc`, freed with `free()` (line 399-411) | MSVC has neither; `_aligned_malloc` needs `_aligned_free`. Use `tn_aligned_alloc`/`tn_aligned_free`. |

`-march` handling: `Makefile:33-53` puts `-march=native` in every variant except `dist` (release, debug, tsan, coverage, PGO). Cross builds fail (verified for aarch64). Apple clang accepts `-march=native` on arm64 only from Xcode 15 / clang 15; older Xcode rejects it. `CMakeLists.txt:100` same, plus `-mfpu=neon` at line 110, which aarch64 gcc and clang both reject (verified); that flag is 32-bit ARM only.

### 1.16 Integer sizes and printf formats

- No `long` used to hold sizes or file offsets in engine code. Hits: `http_server.c:110-114` (`unsigned long` counter and `time()` cast, `%lx`; 32-bit on Windows, wraps after 4 G requests, harmless), `thread_pool.c:357` (`long s = (long)k * c->chunk`: on LLP64 this is 32-bit; `k*chunk` is bounded by `total` + one chunk, so it does not overflow before `int` would), `static_assets.c:98` (`ftell`), `md_render.c:49-114` (`long` positions in a small buffer), `semver.c:9,86`, `banner.c:66`, `config_cmd.c:228`, `gen_queue.c:134`. None is a correctness bug on LLP64.
- `getauxval` returns `unsigned long`; fine on LP64 Linux.
- printf: 12 `%zu`/`%zd` and 18 `%ll[dux]` sites in `src/`. MSVC's UCRT (VS 2015+) supports both. MinGW with `-std=c99` uses its own conforming printf (`__USE_MINGW_ANSI_STDIO`) or UCRT; both fine. No `PRIu64` use; no `%I64`.
- `tokenizer_load.c:96-134` reads `int` fields with `sizeof(int)`; assumes 4 bytes (true on every target).
- `RpcHeader` uses fixed-width types (good).

### 1.17 Time functions

| File:line | Use | Windows | Others |
|---|---|---|---|
| `src/cli/timer.c:3-20` | `QueryPerformanceCounter` / `clock_gettime(MONOTONIC)` | the only TU with a Windows branch; `counter*1000000/freq` can overflow after ~10 days of uptime at 10 MHz QPC; use `counter/freq*1e6 + (counter%freq)*1e6/freq` | fine |
| `hardware_profile.c:61-65`, `calibration.c:93-97`, `step_timing.c:55-56`, `perplexity.c:26-27`, `reasoning_generate.c:59-113`, `transformer/forward.c:36-37` | `clock_gettime(CLOCK_MONOTONIC)` | absent in MSVC; MinGW has it only via winpthreads `<pthread_time.h>` (verified failing) | fine (macOS 10.12+) |
| `gen_queue.c:72-73` | `CLOCK_REALTIME` for a condvar deadline | | see 1.1 |
| `calibration.c:139`, `banner.c:67-68`, `http_server.c:1297-1298` | `nanosleep` | absent; `Sleep` | illumos needs `__EXTENSIONS__` under strict C (libxtc `configure.ac:883`) |
| `update_check.c`, `bw_cache` | `time(NULL)` | fine | fine |

Seven separate `now_ns()` helpers exist. One shared helper (or `xtc_clock_mono()`) replaces them.

### 1.18 dlopen

None. davros has no plugin loading. Nothing to port.

### 1.19 C++ chat-template TU

`src/tokenizer/chat_template.cpp` (1456 lines): C++17 STL only (`<algorithm> <map> <memory> <stdexcept> <string> <vector>`), exceptions used internally and caught at the `extern "C"` boundary (lines 1424-1451), `std::isdigit((unsigned char)…)` used correctly. clang++ `-std=c++17 -Wall -Wextra -pedantic` is clean. Portability concerns are about linking, not the code:

- Exceptions must not cross into C frames. They do not (catch-all at the boundary).
- MSVC: needs `/EHsc`; CMake sets that by default for CXX.
- The link step uses `$(CXX)` (`Makefile:160`) and tests add `-lstdc++` (`Makefile:303,327`). On macOS and FreeBSD the C++ runtime is libc++, so `-lstdc++` is wrong there. On macOS `-lstdc++` happens to resolve to a libc++ stub; on FreeBSD it fails. Link with `$(CXX)` everywhere and drop `-lstdc++`.
- `make dist` uses `-static-libstdc++ -static-libgcc` (`Makefile:67`): GNU toolchain only. Apple clang rejects `-static-libgcc`; illumos gcc accepts both but the Solaris link-editor does not support fully static executables (`-static` is not supported for libc on illumos/Solaris).
- The planned port to C (ROADMAP) removes all of this. Until then, keep the TU and link with the C++ driver.

### 1.20 Makefile constructs

- GNU make only: `ifeq`/`ifdef`, `$(shell …)`, `$(filter …)`, `$(patsubst …)`, `define`/`call`, `-include`, pattern rules with `%`. BSD make and illumos `make`/`dmake` cannot run it. FreeBSD and Solnix need `gmake`.
- `UNAME_S := $(shell uname -s)` (line 5) branches only on `Darwin` vs other; `UNAME_M` (line 74) decides x86 ISA flags. FreeBSD reports `amd64` (not `x86_64`), so `ISA_AVX2` is empty on FreeBSD and the AVX2 kernels silently compile to empty TUs. illumos reports `i86pc` from `uname -m` (`uname -p` is `i386`; `isainfo -k` is `amd64`), same effect.
- `SRCS := $(shell find src -name '*.c')` (line 87): fine on POSIX hosts; not on cmd.exe.
- `HOST_ISA := $(shell $(CC) -march=native -dM -E - </dev/null …| cksum)` (line 124-125): host-dependent, `/dev/null`.
- `_HAS_AVX512VNNI := $(shell grep -qw avx512_vnni /proc/cpuinfo …)` (line 281-282): build-host CPU decides which TUs get VNNI flags (see 1.4).
- `-D_POSIX_C_SOURCE=200809L` globally (line 18-19) with per-file `-D_GNU_SOURCE` overrides (lines 191-204) only for `moe_ffn.c`, `mapped_file.c`, `http_server.c`. `_GNU_SOURCE` is a glibc/musl concept; FreeBSD wants `__BSD_VISIBLE`, illumos `__EXTENSIONS__`, macOS `_DARWIN_C_SOURCE` (handled at line 7-11). Verified: 7 TUs fail on FreeBSD; illumos will fail the same way.
- `LDFLAGS = -pthread -lm` (line 54): illumos also needs `-lsocket -lnsl` (libxtc `configure.ac:499`, `meson.build:200`); Windows needs `-lws2_32`.
- `ln -sf $(TARGET) $(LEGACY_TARGET)` (line 160): symlinks on Windows need developer mode.
- Sanitizers in `make test`: ASan/UBSan exist on Linux, macOS, FreeBSD; not on illumos (gcc there has no libasan port); MSVC has ASan only (`/fsanitize=address`), no UBSan; TSan is Linux/macOS/FreeBSD only.
- `test-tsan`, `coverage` (`lcov`), `pgo-*` targets: Linux/GCC-specific, keep them Linux-only.
- `tools/gen_webui_bundle.c` uses `<dirent.h>`; only run via `make webui-bundle` (opt-in). The generated `src/api/webui_bundle_generated.c` (511 KB, 3 byte arrays) is plain C and portable; MSVC handles large initialised arrays fine (no string-literal length limit applies to `{0x..,}` arrays).

### 1.21 CMakeLists.txt gaps

- Source list is in sync with `src/` (checked).
- `add_definitions(-DTN_WIN32=1 -DTN_POSIX=0)` / `-D_GNU_SOURCE` (lines 63-67) redefine macros that `platform.h:9-17` already computes; on non-Linux POSIX `_GNU_SOURCE` does nothing. No `__BSD_VISIBLE`/`__EXTENSIONS__`/`_DARWIN_C_SOURCE`.
- `ENABLE_AVX2` default ON for any x86 (line 13-14) puts `-mavx2 -mfma -mf16c` on every TU (line 104): the default CMake build crashes with SIGILL on pre-Haswell CPUs, and it differs from the Makefile's per-file model.
- `ENABLE_AVX512` adds only `-mavx512f -mavx512bw` (line 107); the Makefile adds `-mavx512vl -mavx512dq` too. VNNI files get no flags outside `PZ_DIST`, so VNNI kernels compile empty in the default CMake build.
- `-mfpu=neon` on ARM (line 110): invalid on aarch64 (verified).
- MSVC branch (lines 82-90): `/arch:AVX2` *or* `/arch:AVX512` globally, no per-file ISA, no `/std:c11 /experimental:c11atomics`, no `/utf-8`, no `/EHsc` check, no `_CRT_SECURE_NO_WARNINGS`, no `ws2_32` link.
- `-Wl,-z,relro,-z,now -pie` (line 97) for every non-Apple OS: the Solaris link-editor accepts `-z relro` only on recent illumos and does not accept `-pie` from gcc in all configurations; MinGW ld ignores `-z`.
- `-D_FORTIFY_SOURCE=2` with `-O0` debug gives warnings on glibc; harmless.
- Tests: link every test against all sources (line 442) instead of a static library; slow but portable. `-fsanitize=…` for non-MSVC (line 446) breaks illumos gcc.
- `find_package(Threads)` is the only dependency probe. No `check_symbol_exists` for `MAP_POPULATE`, `posix_fallocate`, `strcasestr`, `MSG_NOSIGNAL`, `flock`, `getauxval`, `elf_aux_info`.
- No install rules, no `CPack`, no presets.

### 1.22 install.sh, tools/*.sh, Python

- `install.sh`: POSIX `sh` (`set -eu`, shellcheck-clean in CI, tested with dash and bash). Platform mapping (lines 89-98) only knows `Linux/x86_64`. Needs entries for `Linux/aarch64`, `Darwin/arm64`, `Darwin/x86_64`, `FreeBSD/amd64`, `SunOS/i86pc` (map via `isainfo -k`) and musl vs glibc detection on Linux (`ldd --version 2>&1 | grep -q musl`, or check for `/lib/ld-musl-*`). Tools used: `curl`/`wget`, `sha256sum`/`shasum` (macOS has `shasum`; FreeBSD has `sha256 -q`, not handled; illumos has `digest -a sha256`, not handled), `tar -xzf` (illumos `/usr/bin/tar` is not GNU tar but handles `-xzf` on current illumos; older needs `gtar`), `mktemp -d` (present on all). Windows: needs a separate `install.ps1`.
- `tools/*.sh` and `tests/*.sh`: 19 of 20 are `#!/usr/bin/env bash`. They use `perf` (28 hits), `vmstat` (17), `free` (15), `taskset` (2), `lscpu` (1), `/sys/kernel/` (2): Linux benchmark tooling. Leave Linux-only. The CI-relevant ones (`tests/golden_regression.sh`, `tests/e2e_*.sh`) use bash, `curl`, `python3`, `mktemp`, `seq`, `sleep 0.5`: portable to macOS/FreeBSD/illumos with bash installed; not to Windows without Git Bash/MSYS2.
- Python (21 scripts, `#!/usr/bin/env python3`): conversion and bench tools. `tools/fuzz_grammar_json.py:38` hard-codes `/tmp/grammar_json_verdict_fuzz` and calls `$CC` with GCC-style flags. `tools/bench_sweep_seq.py:41,43` reads `/proc/cpuinfo`. `tools/fuzz_config.py` and `tools/changelog.py` are portable.

### 1.23 Update checker transport

`src/update/update_check.c:271-330`: spawns `curl -fsSL --proto =https --proto-redir =https --max-time N --max-filesize N -H … -A UA URL` with `posix_spawnp`, reads stdout through a pipe, checks the exit code. No sockets, no TLS in-process. URL is `https://api.github.com/repos/<repo>/releases?per_page=20` (`update_check.c:40,379`), default repo `shifulegend/project-zero` (`update_check.c:26`).

Per-platform: Linux and macOS ship `curl` (macOS always; most Linux distros; not minimal containers). FreeBSD base has `fetch(1)`, not `curl`. illumos/OmniOS ship `curl` in core; Solnix will have it only if declared. Windows 10 1803+ ships `curl.exe` in `System32`, but `posix_spawnp` does not exist, so the Windows build has no transport at all.

Separately: davros is hosted at codeberg.org (Forgejo). The GitHub Releases API path and JSON shape (`tag_name`, `html_url`, `prerelease`, `published_at`) need a Forgejo variant: `https://codeberg.org/api/v1/repos/gregburd/davros/releases?limit=20` returns the same field names except `html_url` (present) and `published_at` (present); the header `X-GitHub-Api-Version` and `Accept: application/vnd.github+json` should be dropped for Forgejo. This is a product change, not portability, but the transport rewrite is the moment to make the API base and format configurable (it already is: `--update-api`).

Options: keep the `curl` subprocess (works everywhere `curl` exists; needs `CreateProcessW` + pipe on Windows), or use libxtc `xtc_net_dial` + `xtc_tls_*` with a minimal HTTP/1.1 GET. The second removes the `curl` dependency on all platforms with a TLS backend; on Windows the SChannel backend is compile-only and does not check host names (`KNOWN_ISSUES.md:1396-1398`), so Windows would need OpenSSL/wolfSSL linked, or WinHTTP. Recommendation in section 2.10.

### 1.24 Web UI bundling

The UI is built by Node/Vite only on `make webui-bundle` and committed as `src/api/webui_bundle_generated.c`; normal builds need no Node. Portable as is. The generator (`tools/gen_webui_bundle.c`) uses `dirent.h`/`sys/stat.h`; it runs only on developer machines. `--static-dir` serving (`static_assets.c:73-110`) has the Windows path-check gap in 1.10.

---

## 2. Per-category platform needs and libxtc coverage

Legend for "libxtc": **pub** = public installed header and exported symbol, usable from a shared or static libxtc; **int** = exists in `src/inc/os_*.h` / `__os_*`, not installed and not exported (static-link and private-include only); **none** = not provided.

### 2.1 Threads, mutexes, condvars, atomics

| Need | Linux | macOS | FreeBSD | illumos | Windows |
|---|---|---|---|---|---|
| threads, mutex, cond | pthreads | pthreads | pthreads | pthreads (`-pthread` or `-D_REENTRANT -lpthread`) | Win32 `CreateThread`/SRWLOCK/CONDITION_VARIABLE; MinGW winpthreads (Clang64/MSYS2 ship it; nixpkgs' MinGW uses mcfgthread) |
| relative/monotonic condvar timeout | `pthread_condattr_setclock(MONOTONIC)` | absent; use `pthread_cond_timedwait_relative_np` | `setclock` | `setclock` | `SleepConditionVariableSRW(ms)` |
| C11 atomics | yes | yes | yes | gcc yes | MSVC `/experimental:c11atomics` (VS 17.5+) |

libxtc:
- **int** `os_thread.h`: `__os_thread_create/join/detach/yield/setname`, `__os_mutex_*`, `__os_rwlock_*`, `__os_cond_*` (no timed wait), `__os_sem_*`, `__os_call_once`, `__os_tls_*`, `XTC_THREAD_LOCAL`. Portable to all five OS families (Win32 backing in `src/os/os_thread.c`, `os_mutex.c`). This is the exact shape davros's thread pool needs, but it is not public.
- **int** `src/inc/compat/pthread.h`: MSVC-only pthread shim (mutex/cond/once/keys/create/join/rwlock). `#error`s on non-MSVC. Has no `pthread_cond_timedwait`.
- **pub** `xtc_sync.h`: `xtc_amutex_*`, `xtc_rwlock_*`, `xtc_sem_*` (with timeout), `xtc_notify_*`, `xtc_barrier_*`, `xtc_gate_*`. These park fibers on a loop and fall back to a condvar for plain threads (`src/ptc/sync.c:30,795`). Heap-allocated handles. Usable from plain OS threads. Fine for the API server's `generation_mutex`, `gen_queue`, `cancel`, `batch_scheduler`, `update_check` locks. Not for the thread pool's hot path: an extra indirection and a fiber-aware slow path on every dispatch are the wrong cost for a 170 µs matmul cadence.
- **pub** `xtc_blocking.h`: offload pool. Not a substitute for a fork-join compute pool (no slicing, no caller-participates).
- **pub** `xtc_exec.h` / `xtc_tnt.h`: event-loop executors; not a compute pool.

davros must:
1. Keep its own fork-join `ThreadPool`. Back it with libxtc's `__os_thread_*`/`__os_mutex_*`/`__os_cond_*` if libxtc publishes them (preferred; ask libxtc for a public `xtc_thread_create/join`, `xtc_mutex_*`, `xtc_cond_*` with a timed wait, `xtc_thread_pin(cpu)`), or add a ~200-line `src/threading/tn_thread.{h,c}` with pthread and Win32 branches. Same decision applies to the 8-thread bandwidth probe.
2. Move server-side locks (`api_server.h:51`, `gen_queue.h:34-35`, `cancel.h:25`, `batch_scheduler.c:59-60`, `config_endpoint.c:95`, `update_check.c:405`, `http_server.c:109`) to `xtc_amutex_*`/`xtc_sem_*`, which removes `<pthread.h>` from public davros headers.
3. Replace `__declspec(thread)`/`__thread` with `_Thread_local` once the build is C11.
4. Replace the `setenv("TN_FORCE_BACKEND")` hand-off with a function argument (`tn_simd_init_ex(const char *force)`); `xtc_env_set` exists (**pub** `xtc.h`) but the env var is the wrong channel.

### 2.2 Sockets and the HTTP server

| Need | POSIX | Windows |
|---|---|---|
| init | none | `WSAStartup` |
| fd type | `int` | `SOCKET` (UINT_PTR) |
| I/O | `read/write/recv/send` | `recv/send` only |
| close | `close` | `closesocket` |
| SIGPIPE | `MSG_NOSIGNAL` (Linux, BSD, illumos 11.4+ / recent illumos), `SO_NOSIGPIPE` (macOS) | n/a |
| libs | illumos `-lsocket -lnsl` | `ws2_32` |

libxtc:
- **pub** `xtc_net.h`: `xtc_net_listen` / `xtc_net_listen_backlog` (IPv4/IPv6/Unix, `SO_REUSEADDR`, `TCP_NODELAY`), `xtc_net_accept` (non-blocking, CLOEXEC), `xtc_net_dial` (non-blocking connect), `xtc_net_close`, `xtc_net_setnonblock`, `xtc_dns_resolve`, `xtc_net_send_frame`/`xtc_net_recv_frame` (4-byte BE length prefix, `max_len` cap). Windows: `WSAStartup` on first use (`src/io/io_net.c:123`), `close` mapped to `closesocket` (`io_net.c:63`), fds carried as `int` (with `(int)` casts; documented in `windows-matrix.md`). SIGPIPE handled per platform (`io_net.c:83-110`).
- **pub** `xtc_io.h`, `xtc_loop.h`: readiness on epoll/kqueue/event ports/IOCP-AFD/poll.
- There is no plain blocking `xtc_net_send`/`xtc_net_recv` for arbitrary bytes. Sockets from `xtc_net_accept` are non-blocking, so davros's blocking `recv` loop and its per-connection threads would see `EAGAIN`.
- **none**: HTTP parsing, SSE, chunked encoding.

davros must:
1. Wrap socket I/O in a tiny `tn_sock_send/recv/close` (or switch the server to libxtc loop fibers: one proc per connection, `xtc_task_park_on_fd` for readiness). The fiber model is the libxtc-native design and removes the detached-thread-per-connection pattern, but generation runs for seconds on the compute thread pool, so generation would be dispatched off the loop (`xtc_blocking_run`) and stream tokens back through a channel. That is a rewrite of `http_server.c` (1309 lines), `sse_stream.c`, `static_assets.c`. A lower-risk first step: use `xtc_net_listen`/`xtc_net_accept`, clear `O_NONBLOCK` on accepted fds (or poll), and keep the thread-per-connection model with send/recv/close wrappers.
2. `tensor_rpc.c` maps onto `xtc_net_dial`/`xtc_net_listen` + `xtc_net_send_frame`/`recv_frame` directly; that also gives the frame size cap for free. Payload byte order stays davros's job (send LE explicitly).
3. Listen on IPv6 loopback as well (`::1`), since `localhost` resolves to `::1` first on macOS and Windows.
4. Replace `inet_ntoa` (not thread-safe) with `inet_ntop`.

### 2.3 File mapping, madvise, huge pages

| Need | Linux | macOS | FreeBSD | illumos | Windows |
|---|---|---|---|---|---|
| map RO | `mmap` | `mmap` | `mmap` | `mmap` | `CreateFileMappingW`+`MapViewOfFile` |
| prefault | `MAP_POPULATE` | none (`madvise(WILLNEED)`) | `MAP_PREFAULT_READ` | none (`madvise(WILLNEED)`) | `PrefetchVirtualMemory` (Win8+) |
| random access hint | `MADV_RANDOM` | `MADV_RANDOM` | `MADV_RANDOM` | `MADV_RANDOM` | n/a |
| large pages for file map | `MADV_HUGEPAGE` (THP for page cache needs `CONFIG_READ_ONLY_THP_FOR_FS`) | none for file maps | `MAP_ALIGNED_SUPER` (anon only) | `memcntl(MC_HAT_ADVISE)` | `SEC_LARGE_PAGES` (anon, privilege) |
| drop pages | `MADV_DONTNEED` | `MADV_DONTNEED` | `MADV_DONTNEED` | `MADV_DONTNEED` | `VirtualUnlock`/`OfferVirtualMemory` |
| prevent truncation | `flock(LOCK_SH)` | `flock` | `flock` (needs `__BSD_VISIBLE`) | `flock` (needs `__EXTENSIONS__`) or `fcntl(F_SETLK, F_RDLCK)` | `CreateFile` share mode without `FILE_SHARE_WRITE` |
| preallocate | `posix_fallocate` | `F_PREALLOCATE` | `posix_fallocate` | `posix_fallocate` | `SetFileInformationByHandle(FileAllocationInfo)` |

libxtc: **none** for mapping. `xtc_fs.h` (**pub**) gives `xtc_fs_open/close/pread/pwrite/fsize/ftruncate/stat/fsync`, `XTC_FS_DIRECT`, `xtc_fs_mkstemp`, `xtc_fs_tmpdir` but not `mmap`. `xtc_slab` uses mmap internally for its own chunks. `xtc_async.h:108` mentions `madvise` for fiber stacks only.

davros must keep `src/memory/mapped_file.c` and extend it: keep `flock` and fix the feature macros (simplest), or switch to `fcntl(F_SETLK)` (strictly POSIX; note that POSIX record locks are per-process and dropped when *any* fd for the file is closed, and `main.c:219` opens the model file a second time for the magic check, so that `fclose` would drop the lock), add the FreeBSD `MAP_PREFAULT_READ` and Windows `PrefetchVirtualMemory` branches, delete the Apple `MADV_ZERO_WIRED_PAGES` line, add a `mapped_file_willneed(p, n)` helper so `moe_ffn.c` stops calling `madvise` directly, and implement `file_backed.c` on Windows (or keep `--kv-offload` POSIX-only and document it). The Win32 branch must switch to the `W` APIs with UTF-8 to UTF-16 conversion.

### 2.4 CPU topology, memory, cache (the /proc and /sys readers)

| Need | Linux | macOS | FreeBSD | illumos | Windows |
|---|---|---|---|---|---|
| logical CPUs usable | `sched_getaffinity` + cgroup | `hw.logicalcpu` | `cpuset_getaffinity` / `hw.ncpu` | `sysconf(_SC_NPROCESSORS_ONLN)` + pset | `GetActiveProcessorCount(ALL_PROCESSOR_GROUPS)` |
| physical cores | `/sys/devices/system/cpu/cpu*/topology/core_id` | `hw.physicalcpu` | `kern.sched.topology_spec` (XML) | `kstat cpu_info:*:core_id` | `GetLogicalProcessorInformationEx(RelationProcessorCore)` |
| P/E cores | `/sys/devices/cpu_core`, `cpu_atom` (Intel hybrid) | `hw.perflevel*` | none | none | `EfficiencyClass` in `RelationProcessorCore` |
| available RAM | `/proc/meminfo MemAvailable` | `host_statistics64` (free+inactive+purgeable) | `vm.stats.vm.v_free_count`+`v_inactive_count` | `kstat unix:0:system_pages:freemem` or `sysconf(_SC_AVPHYS_PAGES)` | `GlobalMemoryStatusEx().ullAvailPhys` |
| total RAM | `_SC_PHYS_PAGES` | `hw.memsize` | `hw.physmem` | `_SC_PHYS_PAGES` | `ullTotalPhys` |
| cache sizes | sysfs | `hw.l1dcachesize`, `hw.l2cachesize`, `hw.perflevel0.l2cachesize` | CPUID / `kern.sched.topology_spec` | CPUID / kstat | `GetLogicalProcessorInformationEx(RelationCache)` |
| CPU model string | `/proc/cpuinfo` | `machdep.cpu.brand_string` | `hw.model` | `kstat cpu_info:*:brand` | registry `ProcessorNameString` or CPUID 0x80000002-4 |

libxtc:
- **pub** `xtc.h:288-291` `xtc_ncpus()` (honours Linux affinity mask and cgroup quota), `xtc_numa_nnodes()`, `xtc_numa_node_of_cpu()`, `xtc_numa_current_node()`.
- **pub** `xtc_runtime.h` `xtc_runtime_info()`: `n_cpus_online`, `n_cpus_perf`, `n_cpus_effic` (Apple only), `numa_nodes`. `mem_cap_bytes` is always 0 by design (documented in the header).
- **int** `os_cpu.h` `__os_mem_max()`: total RAM or cgroup `memory.max`. That is a cap, not available memory.
- **none**: physical cores, available memory, cache sizes, CPU model string.

davros must: replace the four copies of the `/proc/cpuinfo` physical-core parser (`thread_pool.c:29`, `cpu_probe.c:25`, `hardware_profile.c:241`, and `calibration.c:34` for the model name, plus `bw_cache.c:34`) with one `src/threading/topology.c` providing `tn_topo_physical_cores()`, `tn_topo_cpu_model()`, `tn_topo_avail_ram()`, `tn_topo_cache()`, with per-OS branches listed above. Use `xtc_ncpus()` for logical count (gains cgroup awareness on Linux containers). On x86 the CPUID path (leaf 4 Intel, 0x8000001D AMD, brand string 0x80000002-4) works on every OS and should be the default before OS-specific sources. Remove both `popen` calls.

### 2.5 CPU feature detection

| Need | Linux | macOS | FreeBSD | illumos | Windows |
|---|---|---|---|---|---|
| x86 CPUID | `<cpuid.h>` | `<cpuid.h>` | `<cpuid.h>` | `<cpuid.h>` (gcc) | `<intrin.h>` `__cpuidex` |
| x86 OS XSAVE state | `_xgetbv(0)` | same | same | same | `_xgetbv` |
| ARM features | `getauxval(AT_HWCAP[2])` | `sysctlbyname("hw.optional.arm.FEAT_*")` | `elf_aux_info(AT_HWCAP[2])` | `getisax()` | `IsProcessorFeaturePresent(PF_ARM_V82_DP_…)` |

libxtc: **none** (grep finds CPUID/HWCAP only in the preemption trampolines and `os_pkey.c`).

davros must: add the XGETBV check (bit 1|2 for AVX, bits 5-7 for AVX-512) before trusting AVX/AVX-512 CPUID bits; add `__cpuidex` for MSVC; replace the SIGILL probe with SEH on Windows or skip it there; add FreeBSD `elf_aux_info`, illumos `getisax`, Windows `IsProcessorFeaturePresent` ARM branches; detect AMD caches with 0x8000001D. Detect `FEAT_I8MM` (Apple M2+, Graviton3+, Windows `PF_ARM_V82_I8MM_…`) for future kernels.

### 2.6 Affinity and pinning

| Linux | macOS | FreeBSD | illumos | Windows |
|---|---|---|---|---|
| `pthread_setaffinity_np` / `sched_setaffinity` | advisory `THREAD_AFFINITY_POLICY` (ignored on Apple Silicon); QoS classes matter more | `cpuset_setaffinity` / `pthread_setaffinity_np` | `processor_bind(P_LWPID, P_MYID, cpu)` | `SetThreadAffinityMask` (<64 CPUs) / `SetThreadGroupAffinity` |

libxtc: **int** `__os_thread_set_affinity(int cpu)` implements all five (`os_thread.c:243-300`; Windows limited to cpu < 64). **int** `__os_thread_apply_default_qos()` sets macOS QoS. Neither is public.

davros does not pin today. Nothing is required for a first green build. If pinning is added (it helps NUMA hosts and the AVX-512 HT cliff that `cpu_probe.c:77-99` works around), ask libxtc for a public `xtc_thread_pin(int cpu)`. On Apple Silicon set `QOS_CLASS_USER_INITIATED` on pool threads instead; E-core placement otherwise hurts tok/s.

### 2.7 Signals and shutdown

libxtc: **pub** `xtc_app_drain_on_signal()` (SIGINT/SIGTERM via self-pipe, NOSYS on Windows) needs davros to run as an `xtc_app`. davros's `pause()` loop in `main.c:924-948` is simpler to port directly: POSIX keep `sigaction`; Windows `SetConsoleCtrlHandler` setting the same flag plus an event the main thread waits on. SIGPIPE: drop the process-wide `signal(SIGPIPE, SIG_IGN)` once all socket writes go through a wrapper that uses `MSG_NOSIGNAL`/`SO_NOSIGPIPE` (libxtc's `xtc_net_*` already does this for sockets it creates).

### 2.8 Process spawn (agent sandbox, curl, wizard)

libxtc: **pub** `xtc_osproc.h` `xtc_osproc_spawn(opts{argv})`, `xtc_osproc_pid`, `xtc_osproc_signal`, `xtc_osproc_try_wait`, `xtc_osproc_wait(timeout)`, `xtc_osproc_destroy`. POSIX: `fork`+`execve` with PATH resolved before fork, pidfd on Linux ≥5.3, `waitpid(WNOHANG)` polling elsewhere. Windows: every entry point returns `XTC_E_NOSYS`. It does **not** redirect the child's stdout/stderr to a pipe; the only channel is the AF_UNIX control socket (`XTC_CTRL_FD` env var), which an unmodified `curl`/`ls` will not use. It does not apply rlimits or resolve against a fixed trusted-directory list.

So libxtc does not cover the agent sandbox or the curl transport as they work today. davros must keep a small `tn_spawn_capture(argv, timeout, out_buf)` with two backends: POSIX `posix_spawn` + `posix_spawn_file_actions_adddup2` (pipe) + rlimits (set via a tiny `sh -c 'ulimit …; exec "$@"'` wrapper, or `posix_spawnattr` on illumos/macOS which lack rlimit attrs; or keep fork+exec but make the child path async-signal-safe: resolve the path and build argv before `fork`, call only `setrlimit`, `dup2`, `execv`, `_exit` after), and Windows `CreateProcessW` + anonymous pipes + a Job Object with `JOB_OBJECT_LIMIT_PROCESS_MEMORY` and `JOB_OBJECT_LIMIT_PROCESS_TIME` (which gives Windows an enforced memory cap, which macOS lacks). Use `xtc_osproc_*` only if libxtc adds stdio redirection.

Trusted command directories need a per-platform list: Linux/macOS `/bin`, `/usr/bin`; NixOS `/run/current-system/sw/bin` (no coreutils in `/bin`); FreeBSD `/bin`, `/usr/bin`; illumos `/usr/bin` (and `/usr/gnu/bin` if GNU behaviour is required); Windows: the allow-listed commands are not executables (`echo`, `date`, `cd` are `cmd.exe` built-ins), so the Windows agent either implements them in-process or allows `C:\Windows\System32\` binaries with a different allow-list (`whoami.exe`, `hostname.exe`). Plan: disable the exec tool on Windows in phase 1.

### 2.9 Filesystem layer and config directories

libxtc **pub** `xtc_fs.h` covers: `xtc_fs_mkdir` (single level; no `-p`), `xtc_fs_rename` (atomic replace, `MoveFileEx(REPLACE_EXISTING)` on Windows), `xtc_fs_stat`, `xtc_fs_exists`, `xtc_fs_unlink`, `xtc_fs_tmpdir` (`$TMPDIR`, `GetTempPathA`), `xtc_fs_mkstemp`, `xtc_fs_dir_open/next/close` (`FindFirstFileA` on Windows), `xtc_fs_fsync`. ANSI paths on Windows.

libxtc **none**: per-user config/cache/data directory discovery, recursive mkdir, path joining, path-traversal checks, executable path.

davros must add `src/core/user_dirs.c` with `tn_dir_config()`, `tn_dir_cache()`, `tn_dir_data()`:

| | Linux / FreeBSD / illumos | macOS | Windows |
|---|---|---|---|
| config | `$DAVROS_CONFIG` → `$XDG_CONFIG_HOME/davros` → `~/.config/davros` | `~/Library/Application Support/davros` (also honour `$XDG_CONFIG_HOME` if set, for users who expect it) | `%APPDATA%\davros` (`SHGetKnownFolderPath(FOLDERID_RoamingAppData)`) |
| cache | `$DAVROS_CACHE_DIR` → `$XDG_CACHE_HOME/davros` → `~/.cache/davros` | `~/Library/Caches/davros` | `%LOCALAPPDATA%\davros\cache` |
| data (models) | `$XDG_DATA_HOME/davros` → `~/.local/share/davros` | `~/Library/Application Support/davros/models` | `%LOCALAPPDATA%\davros\models` |
| calibration | cache dir (move from `~/.project-zero`) | cache dir | cache dir |

plus `tn_mkdirs()` (one copy instead of four), `tn_path_join()`, and `tn_self_exe()` (Linux `/proc/self/exe`, FreeBSD `sysctl({CTL_KERN,KERN_PROC,KERN_PROC_PATHNAME,-1})`, macOS `_NSGetExecutablePath`, illumos `getexecname()`, Windows `GetModuleFileNameW`). Fix `static_assets_path_is_safe` and `path_arg_is_safe` to reject `\`, `:` and drive prefixes on Windows. Migration: read the old `project-zero` locations once and say where the new ones are; do not silently move user files.

### 2.10 Update checker transport

| | Linux | macOS | FreeBSD | illumos/Solnix | Windows |
|---|---|---|---|---|---|
| curl subprocess | usually present | always | not in base (`fetch(1)` is) | in core on OmniOS/OI; Solnix only if packaged | `curl.exe` in System32 (1803+), but no spawn code |
| libxtc TLS | OpenSSL/GnuTLS/wolfSSL/mbedTLS, verify + hostname on by default | same (OpenSSL from Homebrew, or none) | same | OpenSSL 3 verified on sparcv9 | SChannel compile-only, no hostname check |

Recommendation: keep `curl` as the default on POSIX (no TLS library in davros, which matches the notify-only security posture), add a Windows `CreateProcessW("curl.exe")` branch in the same spawn helper as 2.8, and add `fetch -qo -` as a fallback on FreeBSD. An in-process client on `xtc_net_dial` + `xtc_tls_create` + `xtc_tls_set_hostname` + 30 lines of HTTP/1.1 is a reasonable phase-4 item for builds that link libxtc with a TLS backend; on Windows it should wait for SChannel hostname verification or use WinHTTP instead.

### 2.11 Terminal

libxtc: **none**. davros adds `tn_console_init()` called first in `main()`: on Windows `SetConsoleOutputCP(CP_UTF8)`, `SetConsoleCP(CP_UTF8)`, `SetConsoleMode(hOut, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING)` and disable colour if that fails; elsewhere nothing. Route `user_approval.c` through `tn_color_resolve`. `isatty`/`fileno` behind a macro for MSVC.

### 2.12 Time

libxtc **pub** `xtc.h:193-204`: `int64_t xtc_clock_mono(void)`, `xtc_clock_real(void)`, `int xtc_sleep_ns(int64_t)`. All platforms. That replaces the seven `clock_gettime` helpers, three `nanosleep` sites, and `cli/timer.c`'s QPC branch (which also has the overflow noted in 1.17). Note the header's warning that `xtc_clock_mono` is virtualised under the libxtc simulator; irrelevant to davros. Without libxtc, a 15-line `tn_now_ns()` in `platform.h`'s companion `.c` does the same.

### 2.13 Endianness, alignment

libxtc: **none** public (it validates its own codecs on sparcv9 but exposes no byte-order helpers). davros adds `tn_le16/32/64_load(const void *)` (byte assembly, compiles to one load on LE) and a `TN_BIG_ENDIAN` compile-time check (`__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__` on GCC/Clang; `_MSC_VER` is always LE). Policy per 1.13: refuse big-endian hosts with a clear error in `gguf_read_header`; read header fields as LE so a LE host reading a BE GGUF also gets a clear error instead of "bad magic".

### 2.14 What libxtc changes for the build

Linking libxtc adds: `-std=c11` (libxtc headers use `_Alignas`, `_Atomic` through `os_thread.h`/`os_atomic.h` only, but `xtc.h`'s public surface is plain C; the `sigjmp_buf` in `xtc_proc.h:684` needs a POSIX feature macro, which davros already sets), `-lxtc -pthread`, and on illumos `-lsocket -lnsl`, on Windows `ws2_32` (+ `ntdll` for AFD poll, `configure.ac:492`). libxtc builds with autotools or meson; neither is in davros. Consume it via `pkg-config xtc` (`meson.build:596`) or as a meson/CMake subproject.

---

## 3. SIMD / ISA matrix

### 3.1 What exists

Columns: kernel TUs present per ISA. "scalar" means a C fallback in the same or a separate TU. "rt" = selected at runtime by `simd_dispatch.c` from `cpu->*`; "ct" = chosen at compile time by `TN_HAS_*` only (the binary uses whatever the TU was compiled for).

| Operation | scalar | AVX2 | AVX-512F/BW | AVX-512 VNNI | AVX-VNNI (256) | NEON | NEON dotprod | Dispatch |
|---|---|---|---|---|---|---|---|---|
| ternary packed matmul (BitNet) | `ternary_matmul_packed.c` | `ternary_matmul_packed_avx2.c` | `…_avx512.c` | `…_vnni.c`, `…_vnni256.c` | `…_avx_vnni.c` | `…_neon.c` | `…_dotprod.c` | rt (`simd_dispatch.c:251-308`) |
| ternary unpacked matmul | `ternary_matmul_branchless.c`, `_scalar.c` | `ternary_matmul_avx2.c` | – | – | – | – | – | rt |
| ternary LUT matmul | – | – | `ternary_matmul_lut_avx512bw.c` | – | – | – | – | ct, test/bench only |
| unpack | `unpack.c` | `unpack_avx2.c` | – | – | – | – | – | rt |
| rmsnorm / softmax / elementwise / kvq4 | `rmsnorm.c`, `softmax.c`, `elementwise.c`, `kv_quant_ops.c` | `*_avx2.c` | `*_avx512.c` | – | – | – | – | rt (`simd_dispatch.c:175-218`) |
| Q4_K matvec | yes | yes | partial | yes (`PZ_Q4K_VNNI`) | – | – | – | ct + rt env |
| Q4_K x8 batched | yes | yes | – | – | – | – | – | ct |
| Q2_K, Q5_0, Q5_1, Q5_K, Q6_K, Q8_0 | yes | yes | Q5_0/Q5_1/Q5_K/Q8_0 partial | – | – | – | – | ct |
| Q2_0 (Qwen3.5 ternary) | yes | yes | – | `matmul_q2_0_vnni.c` | – | – | – | ct + rt |
| F16 matvec | yes | yes (F16C) | yes | – | – | – | – | ct |
| F16 batched / classifier / parallel_matmul | yes | yes | yes | yes (int8 classifier) | – | – | – | ct |
| q8_0 activation quant | yes | yes | – | yes (`PZ_Q8A_VNNI`) | – | – | – | ct + rt env |
| quantize_i8 | yes | yes | yes | – | – | – | – | ct |
| attention dot/axpy | via `tn_vec_*` | yes | yes (`attention.c:20`) | – | – | – | – | rt / ct |
| temperature sampling | yes | – | yes | – | – | – | – | ct |
| vision encoder / projector | yes | `__AVX2__` | – | – | – | – | – | ct |
| rope, mamba, MLA, MoE router | scalar only | – | – | – | – | – | – | – |

"ct" kernels are the important gap for portable binaries: on x86 `make dist` builds them at AVX2 (`Makefile:240-246`), so the dist binary needs AVX2 for any quantized GGUF model and SIGILLs on an x86-64-v2 CPU when it reaches them, which the comment at `Makefile:236-239` acknowledges.

ARM: only the ternary packed matmul has NEON code. Every GGUF dense/quant model (the common case: Q4_K_M, Q8_0, F16) runs scalar C on Apple Silicon, Graviton, Ampere, Windows-on-ARM, Snapdragon. `rmsnorm`/`softmax`/`elementwise` are also scalar on ARM (dispatch only has AVX tiers). That is the single largest performance gap for the ARM targets in this audit. GCC and Clang auto-vectorise some of the scalar loops at `-O3`, which is why macOS numbers are not catastrophic.

### 3.2 Platform notes

- **Apple M-series**: NEON + dotprod (M1+), I8MM and BF16 (M2+), SME/SME2 (M4) but no SVE in streaming-off mode. `cpu_features.c:192-198` detects dotprod and BF16. SME needs `smstart`/`smstop` and is a separate project. AMX (Apple's undocumented one) is not usable.
- **Windows on ARM**: NEON + dotprod on all Snapdragon 8cx/X Elite. MSVC ARM64 has `<arm_neon.h>` and the dotprod intrinsics (`vdotq_s32`) but does not define `__ARM_FEATURE_DOTPROD` unless `/arch:armv8.2` or higher; clang-cl with `-march=armv8.2-a+dotprod` defines `__ARM_NEON`, `__ARM_FEATURE_DOTPROD`, `_M_ARM64`, `_WIN32` (verified with `clang --target=aarch64-pc-windows-msvc -dM -E`). `TN_ARCH_ARM` already checks `_M_ARM64` (`platform.h:157`). `TN_HAS_NEON` checks `__ARM_NEON`, which MSVC ARM64 defines. Runtime detection is missing (2.5).
- **x86 Windows**: AVX2/AVX-512 intrinsics are the same names under MSVC; the VNNI macros are the problem (1.15).
- **FreeBSD/illumos x86**: same kernels; build flags are the problem (`uname -m` = `amd64`/`i86pc`, 1.20). illumos gcc supports `-mavx2 -mavx512*` like Linux gcc.

### 3.3 Missing ISAs

| ISA | Status | Notes |
|---|---|---|
| ARM SVE/SVE2 | not implemented; detected (`arm_sve2`, Linux only) but unused | Graviton3 (SVE 256-bit), Graviton4/Neoverse V2 (SVE2 128-bit), A64FX. NEON dotprod is already near-optimal at 128-bit; SVE2 matters for 256/512-bit implementations. Low priority. |
| ARM I8MM (`vmmlaq_s32`) | not implemented, not detected | 2x int8 throughput over dotprod for batched (prefill) matmul; Apple M2+, Graviton3+, Snapdragon X. Medium priority after basic NEON quant kernels. |
| ARM SME/SME2 | no | Apple M4, future Neoverse. Research. |
| x86 AVX-512 BF16 / FP16 / AMX | detected (`avx512bf16`, `avx512fp16`), unused | AMX-INT8 on Sapphire/Granite Rapids is the large one. Not a portability item. |
| RISC-V V (RVV 1.0) | none; scalar build should work (64-bit LP64, LE) | `TN_ARCH_*` are both 0 on RISC-V, so it falls to scalar. Untested; libxtc has a riscv64 qemu CI recipe that davros can copy. |
| Power VSX (ppc64le) | none; scalar should work | ppc64le is LE. ppc64 (BE) hits 1.13. |
| s390x | none; BE (verified failing on GGUF) | |
| SPARC (sparcv9, Solnix phase 4) | scalar only; BE; strict alignment | VIS is not worth targeting. Needs the BE policy decision (1.13) and an alignment-clean build (UBSan `-fsanitize=alignment` on x86 approximates it). |
| LoongArch LSX/LASX | none; scalar | |

### 3.4 Dispatch bug found on ARM

`src/math/simd_dispatch.c:289-295`:

```c
#if TN_HAS_ARM_DOTPROD
    if (cpu->arm_dotprod) {
```

Every other tier checks `!force_scalar`. On any ARM host with dotprod, `TN_FORCE_BACKEND=scalar` is ignored and the int8 dotprod kernel is used. `tests/test_forward_batch.c:669` forces `avx2` (meaningless on ARM) to get an exact float32 reference; on ARM it gets the int8-quantizing dotprod kernel and the 1e-3 tolerance fails (6 asserts, verified under qemu aarch64). With `!force_scalar &&` added and the test forcing `scalar` on non-x86, all 32 assertions pass (verified in the scratch copy). This also means `--simd scalar` does not work on Apple Silicon today. Apple Silicon CI should be failing `test_forward_batch` if the macOS runner's `cpu->arm_dotprod` is true; `docs/ai/mistakes.md:881` ("`simd_dispatch.c` self-documented a NEON tier ...", 2026-09-21) reports that the macOS runner printed `NEON`, which suggests either the `TN_HAS_ARM_DOTPROD` compile-time macro is 0 on that runner (Apple clang with `-march=native` on older Xcode may not enable `+dotprod`) or detection failed. Either way, M-series dotprod is not being used in CI. Fix both: add `!force_scalar`, and build `ternary_matmul_packed_dotprod.c` with `-march=armv8.2-a+dotprod` per file (the same per-file ISA model x86 uses) so it is present regardless of the global `-march`.

---

## 4. Build system and CI plan

### 4.1 Current CI (`.github/workflows/`)

| Workflow | Jobs | Platforms |
|---|---|---|
| `ci.yml` | changelog, installer (shellcheck + install test), build-and-test (release/test/debug/dist × gcc/clang × ubuntu-latest/ubuntu-22.04), build-macos (release + test on `macos-latest`, Apple Silicon), cmake-build-check, golden-output-regression (SmolLM2 Q8_0), coverage | Linux x86-64, macOS arm64 |
| `security_audit.yml` | CMake ASan/UBSan + fuzzer + ctest subset; TSan | Linux x86-64 |
| `nightly.yml` | grammar fuzz; dequant diff vs ggml | Linux x86-64 |
| `release.yml` | `make dist` → `project-zero-<v>-x86_64-unknown-linux-gnu.tar.gz` on tag | Linux x86-64 |

No Forgejo/Woodpecker config exists (`.forgejo/`, `.woodpecker*` absent). The repo is hosted on Codeberg, so these GitHub workflows only run on a GitHub mirror.

### 4.2 Build system decision

Keep the Makefile as the primary Unix build for now (it encodes the per-TU ISA model and the variant stamps that the project's DoD depends on), and make **CMake the cross-platform build**: it is the only one of the two that can drive MSVC and clang-cl, it already has the source list, and Windows developers expect it. Meson is what libxtc uses and would make libxtc a `subproject()` with one line, but it would be a third build system to keep in sync; not recommended unless the Makefile is retired. If the project wants a single build system long term, CMake with presets replaces the Makefile with the least churn (the Makefile's `ensure_variant` logic becomes separate build directories, which CMake does naturally).

Makefile changes (all small):
1. Replace `-march=native` in `CFLAGS_RELEASE/DEBUG/TSAN/COVERAGE` with `$(MARCH)` defaulting to `-march=native` when `$(CC) -march=native -E` succeeds for the target and to nothing otherwise; cross builds set `MARCH=`.
2. Map `UNAME_M` aliases: `amd64|x86_64|i86pc` → x86 (illumos: use `isainfo -k` = `amd64`); `aarch64|arm64` → ARM.
3. Platform feature macros: `Darwin` → `-D_DARWIN_C_SOURCE`; `FreeBSD` → `-D__BSD_VISIBLE=1`; `SunOS` → `-D__EXTENSIONS__`; Linux keep per-file `_GNU_SOURCE`, or move to `_DEFAULT_SOURCE` globally (libxtc's choice, `configure.ac:875-881`).
4. `LDFLAGS += -lsocket -lnsl` on SunOS.
5. VNNI probe: replace the `/proc/cpuinfo` grep with `$(CC) -mavx512vnni -E -x c /dev/null` (compiler support, not host CPU), since runtime dispatch already guards execution. That makes FreeBSD/illumos/macOS-x86 build the VNNI kernels.
6. ARM per-file flags: `ternary_matmul_packed_dotprod.c` gets `-march=armv8.2-a+dotprod` on aarch64 (Linux, FreeBSD, macOS; illumos-aarch64 later).
7. Drop `-lstdc++` from test links; link with `$(CXX)`.
8. `dist`: only add `-static-libstdc++ -static-libgcc` when `$(CC)` is GCC on Linux.
9. Document `gmake` for FreeBSD and Solnix.

CMakeLists.txt changes:
1. Per-TU ISA groups always (not only `PZ_DIST`), copied from the Makefile lists; drop global `-mavx2`; drop `-mfpu=neon`.
2. MSVC: `/std:c11 /experimental:c11atomics /utf-8 /W4 /D_CRT_SECURE_NO_WARNINGS /DNOMINMAX /DWIN32_LEAN_AND_MEAN`; per-file `/arch:AVX2` and `/arch:AVX512`; VNNI TUs either define `__AVX512VNNI__`/`__AVXVNNI__` manually for MSVC or are built only with clang-cl; link `ws2_32`.
3. `check_symbol_exists`/`check_c_source_compiles` for `MAP_POPULATE`, `MAP_PREFAULT_READ`, `posix_fallocate`, `strcasestr`, `MSG_NOSIGNAL`, `getauxval`, `elf_aux_info`, `getisax`, writing a `davros_config.h`, replacing scattered `#ifdef __linux__`.
4. Platform macros as in Makefile item 3; `-lsocket -lnsl` on illumos.
5. Hardening flags only where supported: `check_linker_flag(C "-Wl,-z,relro")`.
6. `option(DAVROS_WITH_XTC …)` + `find_package(PkgConfig)` `pkg_check_modules(XTC xtc)`.
7. Sanitizer test options gated on compiler and OS.
8. CMake presets for: `linux-gcc`, `linux-clang`, `macos`, `freebsd`, `illumos-gcc`, `windows-msvc-x64`, `windows-clangcl-x64`, `windows-msvc-arm64`, `mingw64`.

### 4.3 CI per platform

| Platform | Runner | How | Gate |
|---|---|---|---|
| Linux glibc x86-64 gcc+clang | GitHub `ubuntu-latest`, `ubuntu-22.04` | existing | yes |
| Linux musl x86-64 | GitHub `ubuntu-latest` + `container: alpine:3.20` | `apk add build-base clang`; `make release test` (ASan works on Alpine with clang; gcc on musl has no libasan) | yes |
| Linux aarch64 glibc | GitHub `ubuntu-24.04-arm` (native, free for public repos; libxtc uses it, `ci.yml:242`) | `make release test` | yes |
| Linux aarch64 musl | `ubuntu-24.04-arm` + `alpine` container | | yes |
| Linux riscv64 / s390x / ppc64le | `ubuntu-latest` + `docker/setup-qemu-action` + `docker run --platform linux/<arch>` (libxtc recipe, `ci.yml:1617-1640`) | scalar build + unit tests; s390x as the BE check (expects the refusal path once 1.13 lands) | advisory |
| macOS arm64 | GitHub `macos-latest` (macOS 15, M1) | existing; add `--simd scalar` vs default output check, and assert `NEON+dotprod` is selected | yes |
| macOS x86-64 | GitHub `macos-13` (last Intel image; GitHub has announced its retirement, so check availability) | `make release test` | advisory |
| FreeBSD 14/15 x86-64 | `vmactions/freebsd-vm@v1` on `ubuntu-latest` (libxtc `ci.yml:1557-1610`); or Cirrus CI `freebsd_instance` | `pkg install gmake`; `gmake release test CC=clang` | yes after phase 2 |
| FreeBSD aarch64 | Cirrus CI (`freebsd_instance` with arm64 images) | | advisory |
| illumos (OmniOS) x86-64 | `vmactions/omnios-vm@v1` on `ubuntu-latest` | `pkg install developer/gcc14 developer/build/gnu-make`; `gmake release test CC=gcc` with `SAN=` (no ASan) | advisory (libxtc found nested illumos VMs too slow/flaky to gate, `KNOWN_ISSUES.md:2044-2054`) |
| Solnix | none hosted | manual run on the Solnix EC2 hosts (`dixi` x86_64, `dixa` aarch64 per Solnix AGENTS.md) | manual release check |
| sparcv9 | none hosted | manual on a T-series host or `qemu-system-sparc64` | manual |
| Windows x64 MSVC | GitHub `windows-latest` + `ilammy/msvc-dev-cmd@v1` | `cmake --preset windows-msvc-x64 && ctest` | yes after phase 3 |
| Windows x64 clang-cl | `windows-latest` | `-T ClangCL` | yes |
| Windows x64 MinGW | `windows-latest` + `msys2/setup-msys2@v2` (UCRT64 or CLANG64; both ship winpthreads) | CMake or Makefile under MSYS2 bash | yes |
| Windows ARM64 | GitHub `windows-11-arm` (public preview runner) | MSVC ARM64 or clang-cl | advisory |

Codeberg / Forgejo options:
- **Forgejo Actions** on Codeberg: workflow syntax is GitHub-compatible (`.forgejo/workflows/*.yml`). Codeberg's hosted runners are Linux x86-64 containers only and capacity is limited; apply for access via Codeberg's CI request process. Good for: changelog lint, shellcheck, Linux gcc/clang build+test, musl (Alpine image), qemu-user cross-arch. Not available: macOS, Windows, nested VMs (no KVM in shared runners, so vmactions-style FreeBSD/OmniOS will not work there).
- **Woodpecker CI** at `ci.codeberg.org`: Linux containers, amd64 and arm64 agents; also by request. Same coverage class as Forgejo Actions plus native arm64.
- **Self-hosted Forgejo runner** (`forgejo-runner`) registered to the Codeberg repo: runs on any machine, including a FreeBSD host, a Solnix/OmniOS host, a Mac, a Windows box. The runner has a host executor (`host` label) that runs shell steps directly, which is how to get native FreeBSD/illumos/Windows coverage on Codeberg.
- **GitHub mirror**: keep a push mirror to GitHub (Codeberg supports push mirrors) and run the macOS/Windows/FreeBSD-VM jobs there. This is what libxtc does in practice (badges point at GitHub Actions).

Recommended split: Forgejo Actions (or Woodpecker) on Codeberg for fast Linux gates on every push; GitHub mirror for macOS, Windows, FreeBSD VM, OmniOS VM; self-hosted Forgejo runners on Solnix hosts for illumos once Solnix boots.

Release artifacts (extends `release.yml` and `install.sh`): `davros-<v>-x86_64-unknown-linux-gnu`, `-x86_64-unknown-linux-musl` (static, the portable Linux binary), `-aarch64-unknown-linux-gnu`, `-aarch64-unknown-linux-musl`, `-aarch64-apple-darwin`, `-x86_64-apple-darwin` (or a universal2 binary via `lipo`), `-x86_64-pc-windows-msvc.zip`, `-aarch64-pc-windows-msvc.zip`, `-x86_64-unknown-freebsd`, `-x86_64-unknown-illumos`. macOS binaries need signing and notarisation or Gatekeeper blocks them when downloaded by a browser (`curl | sh` downloads are not quarantined).

---

## 5. Phased porting plan

Effort: S = under a day, M = 1-3 days, L = a week or more. Each phase ends green on the platforms it names under the project's DoD (gcc and clang, `make release/test/debug`, golden output).

### Phase 0: correctness bugs found by this audit (do first, all platforms benefit)

| # | Item | Files | Effort |
|---|---|---|---|
| 0.1 | Honour `force_scalar` in the dotprod tier; force `scalar` (not `avx2`) in `test_forward_batch.c` on non-x86 | `simd_dispatch.c:290`, `tests/test_forward_batch.c:669` | S |
| 0.2 | XGETBV/OSXSAVE check before trusting AVX/AVX-512 CPUID bits | `cpu_features.c:32-50` | S |
| 0.3 | GGUF: read magic as bytes and header fields as LE; refuse BE hosts and BE files with a clear message; honour `general.alignment` | `gguf_reader.c:9-28,235,296`, `main.c:224` | S |
| 0.4 | Fix IQ2_XXS/IQ3_XXS/IQ1_S byte aliasing (`aux8` over `aux32`) to read bytes from `qs` directly | `gguf_quant.c:860-866` and siblings | S |
| 0.5 | `tokenizer_decode.c` thread-local: `_Thread_local` (MinGW currently makes it a shared static) | `tokenizer_decode.c:108-112` | S |
| 0.6 | `ternary_matmul_lut_avx512bw.c`: use `tn_aligned_alloc/free` | lines 52-62, 399-411 | S |
| 0.7 | `cmd_exec.c`: move path resolution and argv prep before `fork`; only async-signal-safe calls in the child | `cmd_exec.c:139-191` | S |
| 0.8 | Remove `MADV_ZERO_WIRED_PAGES` | `mapped_file.c:91-92` | S |
| 0.9 | Replace `__builtin_memcpy`/`__builtin_sqrtf`/raw `__builtin_prefetch` with `memcpy`/`sqrtf`/`TN_PREFETCH_T1` | 1.15 list | S |

### Phase 1: Unix build hygiene (Linux musl/aarch64, macOS x86-64, FreeBSD compile)

| # | Item | Effort |
|---|---|---|
| 1.1 | Makefile: `MARCH` variable, `UNAME_M` aliases, feature macros per OS, compiler-based VNNI probe, ARM per-file dotprod flags, drop `-lstdc++`, conditional static libgcc | M |
| 1.2 | CMake: per-TU ISA always, drop `-mfpu=neon`, feature macros, `check_symbol_exists` config header | M |
| 1.3 | `madvise` in `moe_ffn.c` → `posix_madvise` via a `mapped_file` helper; `strcasestr` → local `tn_strcasestr` (both also needed for Windows); `flock` stays POSIX-only behind the feature macros | S |
| 1.4 | `src/threading/topology.c`: one physical-core / CPU-model / available-RAM / cache implementation; delete 5 `/proc/cpuinfo` parsers and both `popen`s; Linux, macOS (`sysctlbyname`, `host_statistics64`), FreeBSD (`sysctl`), illumos (`kstat` or `sysconf`), x86 CPUID (AMD leaf) | M |
| 1.5 | ARM HWCAP: FreeBSD `elf_aux_info`, illumos `getisax`, guard `<asm/hwcap.h>` to `__linux__` | S |
| 1.6 | CI: Alpine musl job, `ubuntu-24.04-arm` job, FreeBSD VM job (advisory), qemu s390x refusal test | M |

First green build checklists:

- **Linux musl x86-64**: already green (verified 92/92). Add the CI job. Release: static link (`-static`, musl supports it) for a distro-independent binary.
- **Linux aarch64**: 0.1, 1.1 items `MARCH`/`UNAME_M`/ARM flags, CMake `-mfpu` removal; run on `ubuntu-24.04-arm`; golden SmolLM2 Q8_0 "Paris".
- **macOS arm64**: 0.1, ARM per-file dotprod flag; assert `NEON+dotprod` selected in CI; topology via sysctl. Already builds.
- **macOS x86-64**: `macos-13` runner; AVX2 path; VNNI not present on any Intel Mac except Ice Lake MacBook Air/Pro 13" 2020 (AVX-512 VNNI), so the compiler-based probe matters.
- **FreeBSD 15 x86-64**: 1.1 feature macros, 1.3 (`strcasestr`, `madvise`), `gmake`, `pkg install gmake curl`; `UNAME_M=amd64` mapping; ASan available with clang. Verified compilable with `__BSD_VISIBLE`; needs a run.

### Phase 2: Solnix / illumos x86-64

| # | Item | Effort |
|---|---|---|
| 2.1 | `-D__EXTENSIONS__`, `-lsocket -lnsl`, `isainfo -k`; no `-pie`/`-z relro` unless probed; no sanitizers in `make test` on SunOS (add `SAN=` variable) | S |
| 2.2 | `MSG_NOSIGNAL` probe (illumos has it since 2017, so current Solnix is fine; keep a `SO_NOSIGPIPE`-or-`SIG_IGN` fallback for older macOS), or move the RPC to `xtc_net_send_frame` | S |
| 2.3 | illumos topology: `kstat` (`cpu_info`) for core_id/brand, `sysconf(_SC_AVPHYS_PAGES)` for free memory (ZFS ARC makes this low; read `zfs:0:arcstats:size` and treat ARC as reclaimable, like Linux page cache) | M |
| 2.4 | agent trusted dirs for illumos (`/usr/bin`); check `date +FMT` behaviour of illumos `date` | S |
| 2.5 | `install.sh`: `SunOS` target, `digest -a sha256` fallback | S |
| 2.6 | CI: `vmactions/omnios-vm` advisory; Solnix self-hosted Forgejo runner when available | M |

**Solnix x86-64 first green build**: gcc 14 from Solnix's toolchain, `gmake release CC=gcc`, `gmake test SAN=`, golden output. Linker: the Solaris link-editor accepts the GNU-style `-Wl,-R` for RUNPATH that Nix needs; avoid `--version-script`/`-z relro` probes failing silently. Expect libxtc's experience: feature-macro compile errors first, then `-lsocket`.

**Solnix sparcv9** (Solnix phase 4): blocked on the BE policy (0.3 refuses), so "green" there means "builds scalar, tests pass, model load refuses with a clear message". Loading models there needs BE GGUF reading (L) and an alignment audit under `-fsanitize=alignment` (S).

### Phase 3: Windows

| # | Item | Effort |
|---|---|---|
| 3.1 | Threads: decision on libxtc public `xtc_thread_*`/`xtc_mutex_*`/`xtc_cond_*`; else `src/threading/tn_thread.{h,c}` (pthread + Win32). Port `ThreadPool`, bandwidth probe | M |
| 3.2 | Server locks → `xtc_amutex`/`xtc_sem` or `tn_thread` mutexes; remove `<pthread.h>` from public headers | M |
| 3.3 | Sockets: `xtc_net_listen/accept/close` + `tn_sock_send/recv` wrappers in `http_server.c`, `sse_stream.c`, `static_assets.c`; `tensor_rpc.c` on `xtc_net_*` frames with explicit LE payload | M |
| 3.4 | Time: `xtc_clock_mono`/`xtc_sleep_ns` (or `tn_now_ns`) everywhere; fix QPC overflow | S |
| 3.5 | CPU features: `__cpuidex`, `_xgetbv`, drop SIGILL probe on Windows (or SEH under MSVC/clang-cl), Windows ARM `IsProcessorFeaturePresent` | S |
| 3.6 | Shutdown: `SetConsoleCtrlHandler`; console UTF-8 + VT mode | S |
| 3.7 | Paths: `user_dirs.c` (`SHGetKnownFolderPath`), `tn_mkdirs`, `tn_self_exe`, path-safety checks reject `\`/`:`; `_wfopen`/`CreateFileW` with UTF-8 conversion in `mapped_file.c` and an `tn_fopen` wrapper | M |
| 3.8 | Spawn helper with `CreateProcessW` + pipes + Job Object; update checker via `curl.exe`; model download via `curl.exe`; wizard opener via `ShellExecuteW`; agent exec tool disabled on Windows | M |
| 3.9 | `file_backed.c` Windows implementation or documented `--kv-offload` unsupported | S |
| 3.10 | CMake MSVC/clang-cl/MinGW presets; MSVC VNNI define workaround; `/experimental:c11atomics` | M |
| 3.11 | CI: MSVC x64, clang-cl x64, MSYS2 UCRT64; ARM64 advisory; zip artifacts; `install.ps1` | M |

**Windows x64 first green build checklist** (target: `davros.exe --version`, then `--model smollm2.gguf --prompt` golden output, then `--server` + `curl http://127.0.0.1:8080/health`):
1. CMake configure with MSVC 17.8+ `/std:c11 /experimental:c11atomics`.
2. All 185 TUs compile (27 failing today under MinGW: pthread, sys/wait, sys/mman, arpa/inet, clock_gettime, nanosleep, sigjmp_buf).
3. Thread pool creates threads (today returns NULL).
4. CPUID detection via `__cpuidex` + XGETBV.
5. Model loads via `MapViewOfFile` (existing code, never run).
6. CLI generation golden output.
7. `--server` serves `/health` and a streaming chat completion.
8. Tests: start with the pure-logic tests; 22 of 92 test files use POSIX-only headers or calls (`unistd.h`, `sys/socket.h`, `pthread.h`, `fork`, `mkstemp`, `setenv`, `/tmp`); port or skip those as libxtc did (`windows-matrix.md` lists the same class of fixes).

**Windows ARM64**: after x64 is green; clang-cl `-march=armv8.2-a+dotprod` (MSVC lacks a dotprod macro without `/arch:armv8.2`), runtime detection from 3.5, `windows-11-arm` runner.

### Phase 4: ARM performance and libxtc depth

| # | Item | Effort |
|---|---|---|
| 4.1 | NEON (+dotprod) kernels for Q8_0, Q4_K, F16, rmsnorm/softmax/elementwise, q8_0 activation quant; runtime dispatch entries | L |
| 4.2 | I8MM batched kernels | L |
| 4.3 | Apple QoS for pool threads; optional pinning via libxtc | S (with libxtc public API) |
| 4.4 | HTTP server on libxtc loop fibers + `xtc_blocking_run` for generation | L |
| 4.5 | In-process HTTPS update check via `xtc_net_dial` + `xtc_tls_*` for TLS-enabled builds | M |
| 4.6 | Forgejo API support for the update checker (Codeberg releases) | S |
| 4.7 | Port `chat_template.cpp` to C (ROADMAP item); removes C++ runtime from every platform's link | L |
| 4.8 | Big-endian GGUF support (sparcv9 Solnix): LE readers, accept BE-converted GGUFs, scalar kernels with byte-order-clean loads | L |

### Requests to libxtc (to decide early, since 3.1 depends on them)

1. Public, exported plain-thread API: `xtc_thread_create/join`, `xtc_mutex_*` (static initializer), `xtc_cond_*` with a monotonic timed wait, `xtc_thread_pin(int cpu)`, `xtc_thread_set_qos`. These are wrappers over existing `__os_*` code.
2. `xtc_osproc_opts_t` stdio redirection (child stdout/stderr to a pipe the parent reads) and a Windows `CreateProcessW` backend; would let davros drop its own spawn helper.
3. `xtc_proc.h:684` `sigjmp_buf`: include the feature macro or document that consumers need `_POSIX_C_SOURCE`.
4. Windows path APIs in `xtc_fs` via UTF-8 → UTF-16 (`_wopen`, `FindFirstFileW`, `GetTempPathW`).
5. Optional: available-memory query (`xtc_mem_available()`), physical-core count, cache sizes in `xtc_runtime_info_t`.

---

## Appendix A. Reproducing the test builds

All under `/scratch/davros/port-build` (copy via `git -C /home/gburd/ws/davros archive HEAD | tar -x -C tree`).

```sh
# toolchains
nix build --no-link --print-out-paths nixpkgs#pkgsCross.musl64.stdenv.cc
nix build --no-link --print-out-paths nixpkgs#pkgsCross.aarch64-multiplatform.stdenv.cc
nix build --no-link --print-out-paths nixpkgs#pkgsCross.s390x.stdenv.cc
nix build --no-link --print-out-paths nixpkgs#pkgsCross.x86_64-freebsd.stdenv.cc
nix build --no-link --print-out-paths nixpkgs#pkgsCross.mingwW64.stdenv.cc

# musl: unchanged Makefile
make release CC=$MUSL/x86_64-unknown-linux-musl-gcc CXX=$MUSL/x86_64-unknown-linux-musl-g++

# aarch64 / s390x: override host-derived variables
make all UNAME_M=aarch64 _HAS_AVX512VNNI=0 _HAS_AVXVNNI=0 CC=… CXX=… \
  CFLAGS="-std=c99 -Wall -Wextra -Wpedantic -Iinclude -D_POSIX_C_SOURCE=200809L -O3 -march=armv8.2-a+dotprod -DNDEBUG" \
  CXXFLAGS="-std=c++17 -Wall -Wextra -Iinclude -D_POSIX_C_SOURCE=200809L -O3 -march=armv8.2-a+dotprod -DNDEBUG"
# tests: each tests/*.c linked against build/**/*.o minus cli/main.o, run under qemu-aarch64 (binfmt) or qemu-s390x

# FreeBSD: per-TU compile; add -D__BSD_VISIBLE=1 to get all 185 TUs through
x86_64-unknown-freebsd-cc -std=c99 -Iinclude -D_POSIX_C_SOURCE=200809L [-D__BSD_VISIBLE=1] -c src/…

# Big-endian GGUF probe (s390x): gguf_read_header on any llama.cpp-written GGUF
#   -> "[gguf] bad magic: 0x47475546 (expected 0x46554747)"
```

Not verified in this audit: any run on macOS, FreeBSD, illumos, or Windows; MSVC and clang-cl compiles; Windows ARM64; SPARC hardware; performance of any non-x86 build.
