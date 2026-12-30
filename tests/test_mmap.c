#include "test_harness.h"
#include "memory/mapped_file.h"
#include "core/platform.h"
#include "kv_cache/kv_strategy.h"
#include "core/src_tensor.h"
#include "quant/gguf_write.h"
#include <string.h>
#include <stdint.h>
#if TN_POSIX
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <pthread.h>
#include <stdatomic.h>
#include <sys/wait.h>
#include <unistd.h>
#elif TN_WIN32
#define PSAPI_VERSION 2   /* GetProcessMemoryInfo from kernel32 */
#include <windows.h>
#include <psapi.h>
#endif

/* More mappings than any fixed table of them would hold. */
#define MANY_FILES 70

static void test_mmap_roundtrip(void) {
    /* Write a temp file */
    const char *tmppath = tn_test_tmp("tn_test_mmap.bin");
    FILE *f = fopen(tmppath, "wb");
    TEST_ASSERT(f != NULL, "create temp file");

    tn_u8 data[256];
    for (int i = 0; i < 256; i++) data[i] = (tn_u8)i;
    fwrite(data, 1, 256, f);
    fclose(f);

    /* Map it */
    MappedFile mf;
    TernaryError err = mapped_file_open(&mf, tmppath);
    TEST_ASSERT_EQ(err, TN_OK, "mapped_file_open OK");
    TEST_ASSERT(mf.data != NULL, "data is non-NULL");
    TEST_ASSERT_EQ((int)mf.size, 256, "size is 256");

    /* Read back */
    tn_u8 *mapped = (tn_u8 *)mf.data;
    int match = 1;
    for (int i = 0; i < 256; i++) {
        if (mapped[i] != (tn_u8)i) { match = 0; break; }
    }
    TEST_ASSERT(match, "mapped data matches written data");

    /* Cleanup */
    mapped_file_close(&mf);
    TEST_ASSERT(mf.data == NULL, "data cleared after close");
    remove(tmppath);
}

static void test_mmap_nonexistent(void) {
    MappedFile mf;
    TernaryError err = mapped_file_open(&mf, tn_test_tmp("tn_does_not_exist_12345.bin"));
    TEST_ASSERT_EQ(err, TN_ERR_FILE_OPEN, "nonexistent file returns ERR_FILE_OPEN");
}

/* 2026-09-22: mapped_file_close()'s own doc comment promises it is "safe to
 * call on a zeroed MappedFile", but a plain memset-to-zero struct has
 * fd == 0 (not -1) until mapped_file_open() has run — closing it on a
 * never-opened struct used to hit `if (mf->fd >= 0) close(mf->fd)` and
 * silently close fd 0 (stdin). Found while adding a second caller
 * (cli/model_load.c's loaded_model_free()) that actually exercises this
 * exact zeroed-struct path. Verifies stdin's fd stays open and valid across
 * the call — the only way this bug can actually be observed from outside. */
static void test_mmap_close_on_zeroed_struct_does_not_close_stdin(void) {
#if TN_POSIX
    int before = fcntl(STDIN_FILENO, F_GETFD);
    TEST_ASSERT(before != -1, "stdin is open before the test (sanity check)");

    MappedFile mf;
    memset(&mf, 0, sizeof(mf));
    mapped_file_close(&mf);

    int after = fcntl(STDIN_FILENO, F_GETFD);
    TEST_ASSERT(after != -1, "stdin (fd 0) is still open after closing a zeroed MappedFile");
    TEST_ASSERT(mf.fd == -1, "zeroed MappedFile's fd is normalized to -1 after close");
#else
    TEST_ASSERT(1, "skipped on non-POSIX (Windows path already NULL-checks mf->handle)");
#endif
}

#if TN_POSIX
/* Writes n pseudo-random bytes to path (a file system that compresses,
 * btrfs, reads a compressible file's pages in 128 KiB extents, one fault
 * for 32 pages); 0 on success. */
static int write_file(const char *path, size_t n) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    unsigned x = 2463534242u;
    for (size_t i = 0; i < n; i++) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        fputc((int)(x & 0xff), f);
    }
    return fclose(f);
}

/* Runs fn in a child process: the hint state is process-wide and, once a
 * mapping is open, only ever moves toward "on", so each case starts from a
 * copy of a parent that has mapped nothing. Its asserts print there.
 * Returns its exit status. */
static int in_child(void (*fn)(void)) {
    fflush(stdout);
    pid_t pid = fork();
    if (pid == 0) {
        tn_tests_failed = 0;   /* its status is its own case's, not the parent's earlier ones */
        fn();
        fflush(stdout);
        _exit(tn_tests_failed ? 1 : 0);
    }
    int st = 0;
    if (pid < 0 || waitpid(pid, &st, 0) != pid) return -1;
    return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
}

/* A mapping read in whole at open that fits in 90% of the free memory is
 * resident and turns the per-expert read-ahead hints off; a second one that
 * takes the open mappings past 90% ends both, for good. */
static void hints_fit_child(void) {
    const char *a = tn_test_tmp("tn_test_hints_a.bin"), *b = tn_test_tmp("tn_test_hints_b.bin");
    TEST_ASSERT(write_file(a, 256) == 0 && write_file(b, 4096) == 0, "hints: files written");
    TEST_ASSERT(mapped_file_hints_wanted(), "hints: on before any mapping");
    TEST_ASSERT(!mapped_file_resident(), "hints: nothing is resident before any mapping");
    setenv("DAVROS_TEST_FREE_RAM", "4096", 1);
    MappedFile ma, mb;
    TEST_ASSERT(mapped_file_open(&ma, a) == TN_OK, "hints: first file mapped");
    TEST_ASSERT(mapped_file_resident(), "hints: a mapping that fits is resident");
#if !defined(__linux__)
    TEST_ASSERT(mapped_file_hints_wanted(), "hints: on until the mapping is read in");
#endif
    mapped_file_read_in();
    TEST_ASSERT(!mapped_file_hints_wanted(), "hints: off once a mapping that fits is read in");
    TEST_ASSERT(mapped_file_resident(), "hints: and it is still resident");
    TEST_ASSERT(mapped_file_open(&mb, b) == TN_OK, "hints: second file mapped");
    TEST_ASSERT(mapped_file_hints_wanted(), "hints: on once the mappings pass 90% of the room");
    TEST_ASSERT(!mapped_file_resident(), "hints: and the mappings are no longer resident");
    mapped_file_close(&mb);
    TEST_ASSERT(mapped_file_hints_wanted(), "hints: still on after the large one is closed");
    TEST_ASSERT(!mapped_file_resident(), "hints: still not resident after it is closed");
    mapped_file_close(&ma);
    remove(a);
    remove(b);
}

/* The page faults that reading a byte of each page of [p, p + n) takes. Not
 * instrumented: a sanitizer's first look at a new mapping's shadow faults
 * too (ASan's, and ThreadSanitizer's a page and a half for every page). */
__attribute__((no_sanitize_address, no_sanitize_thread))
static long touch_faults(const void *p, size_t n) {
    volatile const unsigned char *c = (const unsigned char *)p;
    unsigned sum = 0;
    struct rusage r0, r1;
    getrusage(RUSAGE_SELF, &r0);
    for (size_t i = 0; i < n; i += 4096) sum += c[i];
    getrusage(RUSAGE_SELF, &r1);
    (void)sum;
    return (r1.ru_minflt - r0.ru_minflt) + (r1.ru_majflt - r0.ru_majflt);
}

/* "Read in" is what was done, not what a flag says: a resident mapping has
 * every page in the page table after mapped_file_read_in (Linux: after the
 * open, by MAP_POPULATE), so reading it takes no fault. A lazy one (populate
 * off, MADV_RANDOM: no fault-ahead) takes one a page, and off Linux the
 * open alone reads nothing: start-up sizes the KV cache from a free count
 * that would otherwise have lost the file's pages. */
static void populated_child(void) {
    const char *a = tn_test_tmp("tn_test_hints_g.bin"), *b = tn_test_tmp("tn_test_hints_h.bin");
    const size_t n = 4 << 20;
    TEST_ASSERT(write_file(a, n) == 0 && write_file(b, n) == 0, "populated: files written");
    setenv("DAVROS_TEST_FREE_RAM", "1073741824", 1);
    MappedFile ma, mb;
    TEST_ASSERT(mapped_file_open(&ma, a) == TN_OK, "populated: mapped");
    TEST_ASSERT(mapped_file_resident(), "populated: a mapping that fits is resident");
#if !defined(__linux__)
    TEST_ASSERT(mapped_file_pending_bytes() == (long long)n,
                "populated: the whole file waits for the read-in");
#endif
#if defined(__FreeBSD__) || defined(__sun)
    /* A range the loader gave back before the read-in (a converted tensor)
     * is not read in again: the second megabyte. */
    mapped_file_release((const char *)ma.data + (1 << 20), 1 << 20);
    TEST_ASSERT(mapped_file_pending_bytes() == (long long)n - (1 << 20),
                "populated: a released range no longer waits for it");
#endif
    mapped_file_read_in();
    TEST_ASSERT(mapped_file_pending_bytes() == 0, "populated: nothing waits once it has run");
#if defined(__FreeBSD__) || defined(__sun)
    const long gone = touch_faults((const char *)ma.data + (1 << 20), 1 << 20);
#endif
    const long in = touch_faults(ma.data, 1 << 20) +
                    touch_faults((const char *)ma.data + (2 << 20), ma.size - (2 << 20));
    mapped_file_set_populate(0);
    TEST_ASSERT(mapped_file_open(&mb, b) == TN_OK, "populated: a second file, populate off");
    mapped_file_set_populate(1);
    const long lazy = touch_faults(mb.data, mb.size);
    printf("  reading %zu pages: %ld faults after a populated open, %ld after a lazy one\n",
           n / 4096, in, lazy);
    if (lazy < 16)
        printf("  (skipped: a lazy mapping reads %s in %ld faults; the count shows nothing)\n",
               b, lazy);
    else
        TEST_ASSERT(in < 16, "populated: every page of a resident mapping was read in");
#if defined(__FreeBSD__) || defined(__sun)
    printf("  reading the released megabyte after the read-in: %ld faults\n", gone);
    /* As open_reads_nothing_child: FreeBSD maps what is in memory around a
     * fault, so few faults; none would mean the range was read in. */
#if defined(__FreeBSD__)
    TEST_ASSERT(gone > 0, "populated: a released range is not read in again");
#endif
#endif
    mapped_file_close(&mb);
    mapped_file_close(&ma);
    remove(a);
    remove(b);
}

#if !defined(__linux__)
/* Off Linux the open itself reads nothing in: what start-up sizes from the
 * free memory after the open must see the file's pages still unread. */
static void open_reads_nothing_child(void) {
    const char *a = tn_test_tmp("tn_test_hints_i.bin");
    const size_t n = 4 << 20;
    TEST_ASSERT(write_file(a, n) == 0, "open: file written");
    setenv("DAVROS_TEST_FREE_RAM", "1073741824", 1);
    MappedFile ma;
    TEST_ASSERT(mapped_file_open(&ma, a) == TN_OK, "open: mapped");
    TEST_ASSERT(mapped_file_resident(), "open: a mapping that fits is resident");
    const long f = touch_faults(ma.data, ma.size);
    printf("  reading %zu pages after the open alone: %ld faults\n", n / 4096, f);
    /* FreeBSD maps what is already in memory around a fault, so a file
     * just written reads in few faults; none at all means it was read in.
     * illumos reports no faults (the check shows nothing there). */
#if defined(__FreeBSD__)
    TEST_ASSERT(f > 0, "open: the open alone read nothing in");
#endif
    mapped_file_close(&ma);
    remove(a);
}
#endif

#if defined(__FreeBSD__)
/* Maps the file, reads it in and unmaps it: its pages stay in memory,
 * mapped by nobody, as a model's are when it is run a second time. */
static int read_once(const char *path) {
    MappedFile m;
    if (mapped_file_open(&m, path) != TN_OK) return -1;
    mapped_file_read_in();
    mapped_file_close(&m);
    return 0;
}

/* A GGUF of one tensor, for src_model_open. */
static int write_tiny_gguf(const char *path) {
    GgufWriter w;
    const uint64_t dim[1] = { 8 };
    const float v[8] = { 0 };
    if (gw_init(&w, path) != 0) return -1;
    gw_kv_str(&w, "general.architecture", "llama");
    gw_tensor(&w, "a", 1, dim, GGUF_TYPE_F32, 0);
    gw_begin(&w);
    gw_tensor_data(&w, v, sizeof(v));
    return gw_finish(&w);
}

/* The open keeps a file's pages that are already in memory in the free
 * count. They are inactive, which FreeBSD's count holds, and the open's
 * WILLNEED advice activates every one (the page daemon frees an inactive
 * page nobody has touched): without the held bytes the count has back,
 * start-up would size the KV cache as if the file's size were gone from
 * the host. The second file shows what the advice alone costs here; where
 * it costs nothing the count shows nothing. Then what is held: the file's
 * pages in memory, less a released range, each mapping its own, nothing
 * after the close, and nothing when mincore() gives no answer. */
static void open_keeps_free_count_child(void) {
    const char *a = tn_test_tmp("tn_test_hints_j.bin"), *b = tn_test_tmp("tn_test_hints_k.bin");
    const size_t n = 32 << 20;
    TEST_ASSERT(write_file(a, n) == 0 && write_file(b, n) == 0, "count: files written");
    setenv("DAVROS_TEST_FREE_RAM", "1073741824", 1);
    TEST_ASSERT(read_once(a) == 0 && read_once(b) == 0, "count: both files read once");
    MappedFile ma;
    const long long f0 = (long long)tn_get_free_ram();
    TEST_ASSERT(mapped_file_open(&ma, a) == TN_OK, "count: mapped again");
    const long long f1 = (long long)tn_get_free_ram();
    const int fd = open(b, O_RDONLY);
    void *p = fd >= 0 ? mmap(NULL, n, PROT_READ, MAP_PRIVATE, fd, 0) : MAP_FAILED;
    if (p != MAP_FAILED) (void)posix_madvise(p, n, POSIX_MADV_WILLNEED);
    const long long f2 = (long long)tn_get_free_ram();
    printf("  free memory across the open of a %zu MiB file already in memory: %+lld MiB; "
           "across WILLNEED on another: %+lld MiB\n", n >> 20, (f1 - f0) / (1 << 20),
           (f2 - f1) / (1 << 20));
    if (p == MAP_FAILED || f1 - f2 < (long long)(n / 2))
        printf("  (skipped: WILLNEED takes nothing off the free count here)\n");
    else
        TEST_ASSERT(f0 - f1 < (long long)(n / 2),
                    "count: the open leaves the file's pages in the free count");
    if (p != MAP_FAILED) munmap(p, n);
    if (fd >= 0) close(fd);
    const long long ha = mapped_file_held_bytes();
    printf("  held after the open: %lld of %zu bytes\n", ha, n);
    TEST_ASSERT(ha > (long long)(n - n / 8) && ha <= (long long)n,
                "held: the open holds the file's pages that were in memory");
    TEST_ASSERT(f1 - f0 < (long long)(n / 2), "held: and the count has them once, not twice");
    mapped_file_release((const char *)ma.data + (1 << 20), 1 << 20);
    const long long hr = mapped_file_held_bytes();
    TEST_ASSERT(hr < ha && hr >= ha - (1 << 20), "held: a released range is no longer held");
    mapped_file_read_in();
    TEST_ASSERT_EQ(mapped_file_held_bytes(), hr, "held: the read-in changes nothing held");
    /* The page daemon makes an idle process's active pages inactive in
     * time (DONTNEED does it at once): the kernel's count then holds them
     * beside the held bytes, until a model is opened, which counts the
     * mappings already read in again. No other open pays that walk, however
     * large its file: a server opens its vision file at every image. */
    const char *e = tn_test_tmp("tn_test_hints_m.bin"), *g = tn_test_tmp("tn_test_hints_n.gguf");
    TEST_ASSERT(write_file(e, 64 << 20) == 0 && write_tiny_gguf(g) == 0,
                "held: a 64 MiB file and a small model written");
    const long long g0 = (long long)tn_get_free_ram();
    (void)posix_madvise((void *)(uintptr_t)ma.data, n, POSIX_MADV_DONTNEED);
    const long long g1 = (long long)tn_get_free_ram();
    MappedFile me;
    TEST_ASSERT(mapped_file_open(&me, e) == TN_OK, "held: the 64 MiB file mapped");
    const long long g2 = (long long)tn_get_free_ram();
    SrcModel *model = NULL;
    TEST_ASSERT(src_model_open(&model, g) == TN_OK, "held: the small model opened");
    const long long g3 = (long long)tn_get_free_ram();
    printf("  free memory across DONTNEED on the held file: %+lld MiB; across a 64 MiB file's "
           "open: %+lld MiB; across a small model's: %+lld MiB\n", (g1 - g0) / (1 << 20),
           (g2 - g1) / (1 << 20), (g3 - g2) / (1 << 20));
    if (g1 - g0 < (long long)(n / 2)) {
        printf("  (skipped: DONTNEED puts nothing back in the free count here)\n");
    } else {
        TEST_ASSERT(g1 - g2 < (long long)(n / 4), "held: a plain open counts nothing again");
        TEST_ASSERT(g2 - g3 > (long long)(n / 2),
                    "held: a model's open counts an earlier mapping again");
    }
    src_model_close(model);
    mapped_file_close(&me);
    TEST_ASSERT_EQ(mapped_file_held_bytes(), hr,
                   "held: and the earlier mapping holds what it held");
    remove(e);
    remove(g);
    /* A second mapping of the file finds the same pages: held once, and
     * still held when the first mapping is closed before it. */
    MappedFile m2;
    TEST_ASSERT(mapped_file_open(&m2, a) == TN_OK, "held: the first file mapped twice");
    TEST_ASSERT_EQ(mapped_file_held_bytes(), hr, "held: a file mapped twice is held once");
    mapped_file_release((const char *)m2.data + (4 << 20), 1 << 20);
    const long long h2 = mapped_file_held_bytes();
    TEST_ASSERT(h2 < hr && h2 >= hr - (1 << 20), "held: a release through either mapping counts");
    mapped_file_close(&ma);
    TEST_ASSERT_EQ(mapped_file_held_bytes(), h2, "held: the other mapping holds the file's pages");
    ma = m2;
    MappedFile mb;
    TEST_ASSERT(mapped_file_open(&mb, b) == TN_OK, "held: a second file mapped");
    const long long hb = mapped_file_held_bytes() - h2;
    TEST_ASSERT(hb > (long long)(n - n / 8) && hb <= (long long)n,
                "held: a second mapping holds its own pages");
    mapped_file_close(&ma);
    TEST_ASSERT_EQ(mapped_file_held_bytes(), hb, "held: a closed mapping holds nothing");
    mapped_file_close(&mb);
    TEST_ASSERT_EQ(mapped_file_held_bytes(), 0LL, "held: nothing once both are closed");
    /* No answer from mincore(): no advice either, so a third file's pages
     * stay where they were, in the count, and nothing is held. */
    const char *c = tn_test_tmp("tn_test_hints_l.bin");
    TEST_ASSERT(write_file(c, n) == 0 && read_once(c) == 0, "held: a third file read once");
    setenv("DAVROS_TEST_MINCORE_FAIL", "1", 1);
    const long long f3 = (long long)tn_get_free_ram();
    TEST_ASSERT(mapped_file_open(&ma, c) == TN_OK, "held: mapped with mincore() failing");
    const long long f4 = (long long)tn_get_free_ram();
    unsetenv("DAVROS_TEST_MINCORE_FAIL");
    TEST_ASSERT_EQ(mapped_file_held_bytes(), 0LL, "held: no answer from mincore(): nothing held");
    if (f1 - f2 >= (long long)(n / 2))
        TEST_ASSERT(f3 - f4 < (long long)(n / 2), "held: and no advice: the count keeps the file");
    mapped_file_close(&ma);
    remove(a);
    remove(b);
    remove(c);
}
#endif

#if defined(__linux__)
/* Reads n bytes of a mapping of path, one page at a time, after dropping
 * the file from the page cache; MADV_RANDOM, so each page is a fault of its
 * own (no read-ahead). Returns the major faults it took. */
static long read_dropped(const char *path, size_t n) {
    int fd = open(path, O_RDONLY);
    struct rusage r0, r1;
    getrusage(RUSAGE_SELF, &r0);
    if (fd >= 0 && fdatasync(fd) == 0 && posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED) == 0) {
        void *m = mmap(NULL, n, PROT_READ, MAP_PRIVATE, fd, 0);
        if (m != MAP_FAILED) {
            (void)posix_madvise(m, n, POSIX_MADV_RANDOM);
            volatile const unsigned char *p = (const unsigned char *)m;
            unsigned sum = 0;
            for (size_t i = 0; i < n; i += 4096) sum += p[i];
            (void)sum;
            munmap(m, n);
        }
    }
    if (fd >= 0) close(fd);
    getrusage(RUSAGE_SELF, &r1);
    return r1.ru_majflt - r0.ru_majflt;
}
#endif

/* Many pages read from disk in each of two forward passes in a row turn
 * the hints back on; a few (a server start's late library pages), or many
 * in one pass only (a burst read back once), do not. The faults come from
 * a plain mapping of a file dropped from the page cache; a file system that
 * keeps no page cache to drop (tmpfs) gives none, and the check is
 * skipped. */
static void hints_fault_child(void) {
    const char *a = tn_test_tmp("tn_test_hints_c.bin"), *b = tn_test_tmp("tn_test_hints_d.bin");
    const size_t n = 4 << 20;
    TEST_ASSERT(write_file(a, 256) == 0 && write_file(b, n) == 0, "faults: files written");
    setenv("DAVROS_TEST_FREE_RAM", "1073741824", 1);
    MappedFile ma;
    TEST_ASSERT(mapped_file_open(&ma, a) == TN_OK, "faults: model mapped");
#if defined(__linux__)
    TEST_ASSERT(!mapped_file_hints_wanted(), "faults: hints off after the open");
    mapped_file_fault_check();
    mapped_file_fault_check();
    TEST_ASSERT(!mapped_file_hints_wanted(), "faults: no page read from disk keeps them off");
    long few = read_dropped(b, 8 * 4096);
    mapped_file_fault_check();
    TEST_ASSERT(few < 64 && !mapped_file_hints_wanted(),
                "faults: a few pages read from disk keep them off");
    long many = read_dropped(b, n);
    if (many >= 64) {
        mapped_file_fault_check();
        TEST_ASSERT(!mapped_file_hints_wanted(), "faults: one pass of many keeps them off");
        mapped_file_fault_check();
        TEST_ASSERT(!mapped_file_hints_wanted(), "faults: a quiet pass after it keeps them off");
        read_dropped(b, n);
        mapped_file_fault_check();
        TEST_ASSERT(!mapped_file_hints_wanted(),
                    "faults: many again after a quiet pass keeps them off");
        read_dropped(b, n);
        mapped_file_fault_check();
        TEST_ASSERT(mapped_file_hints_wanted(), "faults: two passes of many in a row turn them on");
    } else {
        printf("  (skipped: %ld pages of %s came from disk; a tmpfs keeps it)\n", many, b);
    }
#endif
    mapped_file_close(&ma);
    remove(a);
    remove(b);
}

/* A mapping that was not read in at open (populate off: a streamed model)
 * is not resident and keeps the hints on, however small, and so do later
 * populated ones. */
static void hints_lazy_child(void) {
    const char *a = tn_test_tmp("tn_test_hints_e.bin"), *b = tn_test_tmp("tn_test_hints_f.bin");
    TEST_ASSERT(write_file(a, 256) == 0 && write_file(b, 256) == 0, "lazy: files written");
    setenv("DAVROS_TEST_FREE_RAM", "1073741824", 1);
    mapped_file_set_populate(0);
    MappedFile ma, mb;
    TEST_ASSERT(mapped_file_open(&ma, a) == TN_OK, "lazy: mapped with populate off");
    TEST_ASSERT(mapped_file_hints_wanted(),
                "lazy: a mapping not read in at open keeps the hints on");
    TEST_ASSERT(!mapped_file_resident(), "lazy: a mapping not read in at open is not resident");
    mapped_file_set_populate(1);
    TEST_ASSERT(mapped_file_open(&mb, b) == TN_OK, "lazy: a populated one after it");
    TEST_ASSERT(mapped_file_hints_wanted(), "lazy: the hints stay on");
    TEST_ASSERT(!mapped_file_resident(), "lazy: and nothing is resident again");
    mapped_file_close(&mb);
    mapped_file_close(&ma);
    remove(a);
    remove(b);
}

#if defined(__linux__)
/* The VmFlags of the mapping that starts at addr in /proc/self/smaps
 * (into flags), or -1 when there is no such mapping. */
static int vm_flags(const void *addr, char *flags, size_t cap) {
    FILE *f = fopen("/proc/self/smaps", "r");
    if (!f) return -1;
    char line[512];
    int found = 0, rc = -1;
    while (fgets(line, sizeof(line), f)) {
        unsigned long lo, hi;
        char perms[8];
        if (sscanf(line, "%lx-%lx %7s", &lo, &hi, perms) == 3)
            found = lo == (unsigned long)(uintptr_t)addr;
        else if (found && strncmp(line, "VmFlags:", 8) == 0) {
            snprintf(flags, cap, "%s", line + 8);
            rc = 0;
            break;
        }
    }
    fclose(f);
    return rc;
}

/* Whether the mapping at addr carries VM_RAND_READ ("rr"): -1 unknown. */
static int rand_read(const void *addr) {
    char flags[512], *tok, *save = NULL;   /* vm_flags() copies a 512-byte line */
    if (vm_flags(addr, flags, sizeof(flags)) != 0) return -1;
    for (tok = strtok_r(flags, " \n", &save); tok; tok = strtok_r(NULL, " \n", &save))
        if (strcmp(tok, "rr") == 0) return 1;
    return 0;
}
#endif

/* A populated mapping is not MADV_RANDOM, also once the major-fault check
 * has turned the hints back on: on Linux reclaim ignores the accessed bits
 * of a VM_RAND_READ mapping, so the weights every token reads would age out
 * like cold cache (row 5-177). A lazy mapping (populate off) keeps it. */
static void rand_read_child(void) {
#if defined(__linux__)
    const char *a = tn_test_tmp("tn_test_hints_g.bin"), *b = tn_test_tmp("tn_test_hints_h.bin");
    TEST_ASSERT(write_file(a, 8192) == 0 && write_file(b, 8192) == 0, "rr: files written");
    setenv("DAVROS_TEST_FREE_RAM", "1073741824", 1);
    MappedFile ma, mb;
    TEST_ASSERT(mapped_file_open(&ma, a) == TN_OK, "rr: populated file mapped");
    TEST_ASSERT_EQ(rand_read(ma.data), 0, "rr: a populated mapping is not MADV_RANDOM");
    /* Hints on, as after two passes of heavy faults: the populated mapping
     * keeps its flags. */
    mapped_file_set_populate(0);
    TEST_ASSERT(mapped_file_open(&mb, b) == TN_OK, "rr: lazy file mapped");
    TEST_ASSERT(mapped_file_hints_wanted(), "rr: the hints are on");
    TEST_ASSERT_EQ(rand_read(mb.data), 1, "rr: a lazy mapping is MADV_RANDOM");
    mapped_file_fault_check();
    mapped_file_willneed(ma.data, ma.size);
    TEST_ASSERT_EQ(rand_read(ma.data), 0, "rr: hints on leave the populated mapping alone");
    mapped_file_close(&mb);
    mapped_file_close(&ma);
    remove(a);
    remove(b);
#endif
}

#if !defined(__linux__)
/* Any number of mappings is read in: 70 files (a split GGUF or a Hugging
 * Face directory can have more shards than that), each resident and read
 * in, the last as the first. */
static void many_mappings_child(void) {
    static MappedFile mf[MANY_FILES];
    char path[MANY_FILES][64];
    const size_t n = 1 << 20;
    int ok = 1;
    setenv("DAVROS_TEST_FREE_RAM", "1073741824", 1);
    for (int i = 0; i < MANY_FILES; i++) {
        snprintf(path[i], sizeof(path[i]), "tn_test_many_%02d.bin", i);
        const char *p = tn_test_tmp(path[i]);
        ok = ok && write_file(p, n) == 0 && mapped_file_open(&mf[i], p) == TN_OK;
    }
    TEST_ASSERT(ok, "many: 70 files written and mapped");
    TEST_ASSERT(mapped_file_resident() && mapped_file_hints_wanted(),
                "many: resident, with the hints on until they are read in");
    /* A range released from the last one is not read in again. */
    mapped_file_release((const char *)mf[MANY_FILES - 1].data + (n / 2), n / 2);
    mapped_file_read_in();
    TEST_ASSERT(mapped_file_resident() && !mapped_file_hints_wanted(),
                "many: resident and the hints off once all are read in");
    const long first = touch_faults(mf[0].data, n);
    const long last = touch_faults(mf[MANY_FILES - 1].data, n / 2);
    const long gone = touch_faults((const char *)mf[MANY_FILES - 1].data + (n / 2), n / 2);
    mapped_file_set_populate(0);
    MappedFile lazy;
    TEST_ASSERT(mapped_file_open(&lazy, tn_test_tmp(path[0])) == TN_OK, "many: one more, lazy");
    mapped_file_set_populate(1);
    const long cold = touch_faults(lazy.data, n);
    printf("  reading %zu pages: %ld faults in the first of 70, %ld in half of the last, "
           "%ld in its released half, %ld after a lazy open\n", n / 4096, first, last, gone, cold);
    if (cold < 16)
        printf("  (skipped: a lazy mapping reads in %ld faults; the count shows nothing)\n", cold);
    else
        TEST_ASSERT(first < 16 && last < 16, "many: the last mapping was read in as the first");
#if defined(__FreeBSD__)
    /* FreeBSD maps what is in memory around a fault: a mapping not read in
     * takes a few faults, one read in takes none. */
    TEST_ASSERT(last == 0, "many: no page of the last mapping was left unread");
    TEST_ASSERT(gone > 0, "many: a range released from the last mapping is not read in again");
#endif
    mapped_file_close(&lazy);
    for (int i = 0; i < MANY_FILES; i++) {
        mapped_file_close(&mf[i]);
        remove(tn_test_tmp(path[i]));
    }
}

/* A close while another thread reads the mapping in: the close waits for
 * that read to stop, so no page is touched after the unmap (a fault here
 * is a crash, and ThreadSanitizer sees the table). Opens and closes of
 * other files go on meanwhile. */
#define RACE_ROUNDS 40
static const char *g_race_path;
static atomic_int g_race_go;

static void *race_reader(void *arg) {
    (void)arg;
    while (atomic_load(&g_race_go)) mapped_file_read_in();
    return NULL;
}

static void close_races_read_in_child(void) {
    const char *a = tn_test_tmp("tn_test_race_a.bin"), *b = tn_test_tmp("tn_test_race_b.bin");
    const size_t n = 8 << 20;
    TEST_ASSERT(write_file(a, n) == 0 && write_file(b, 4096) == 0, "race: files written");
    setenv("DAVROS_TEST_FREE_RAM", "1073741824", 1);
    g_race_path = a;
    atomic_store(&g_race_go, 1);
    pthread_t th;
    TEST_ASSERT(pthread_create(&th, NULL, race_reader, NULL) == 0, "race: reader started");
    int ok = 1;
    for (int r = 0; r < RACE_ROUNDS; r++) {
        MappedFile ma, mb;
        ok = ok && mapped_file_open(&ma, g_race_path) == TN_OK;
        ok = ok && mapped_file_open(&mb, b) == TN_OK;
        /* Releases all over the file, beside the reader's look at each chunk. */
        for (size_t o = (size_t)(r % 2) << 16; o + (1 << 16) <= n; o += 2 << 16)
            mapped_file_release((const char *)ma.data + o, 1 << 16);
        mapped_file_close(&mb);
        mapped_file_close(&ma);   /* while the reader may be inside ma */
    }
    atomic_store(&g_race_go, 0);
    pthread_join(th, NULL);
    TEST_ASSERT(ok, "race: 40 opens and closes beside a read-in");
    TEST_ASSERT(mapped_file_resident(), "race: still resident");
    remove(a);
    remove(b);
}
#endif

static void test_mmap_hints(void) {
    TEST_ASSERT(in_child(hints_fit_child) == 0, "hints follow whether the mappings fit");
    TEST_ASSERT(in_child(populated_child) == 0, "a resident mapping is read in");
#if !defined(__linux__)
    TEST_ASSERT(in_child(open_reads_nothing_child) == 0, "the open alone reads nothing in");
#endif
#if defined(__FreeBSD__)
    TEST_ASSERT(in_child(open_keeps_free_count_child) == 0,
                "the open leaves pages already in memory in the free count");
#endif
#if !defined(__linux__)
    TEST_ASSERT(in_child(many_mappings_child) == 0, "70 mappings are all read in");
    TEST_ASSERT(in_child(close_races_read_in_child) == 0,
                "a close waits for a read-in of its file");
#endif
    TEST_ASSERT(in_child(hints_lazy_child) == 0,
                "a mapping opened with populate off keeps them on");
    TEST_ASSERT(in_child(hints_fault_child) == 0, "hints come back on after major faults");
    TEST_ASSERT(in_child(rand_read_child) == 0, "only a lazy mapping is MADV_RANDOM");
}
#endif

#if TN_WIN32
/* The page faults (soft ones too) that reading a byte of each page of
 * [p, p + n) takes. */
static long touch_faults_win(const void *p, size_t n) {
    volatile const unsigned char *c = (const unsigned char *)p;
    unsigned sum = 0;
    PROCESS_MEMORY_COUNTERS m0, m1;
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &m0, sizeof(m0))) return -1;
    for (size_t i = 0; i < n; i += 4096) sum += c[i];
    (void)sum;
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &m1, sizeof(m1))) return -1;
    return (long)(m1.PageFaultCount - m0.PageFaultCount);
}

/* As close_races_read_in_child, in this process: a close while another
 * thread reads the mapping in waits for that read to stop, so no page is
 * touched after the unmap (a fault here is a crash). Releases and opens
 * and closes of another file go on meanwhile. It runs after
 * test_mmap_resident_win, whose last mapping left the hints on. */
#define RACE_ROUNDS_WIN 40
static volatile LONG g_race_go_win;

static DWORD WINAPI race_reader_win(LPVOID arg) {
    (void)arg;
    while (InterlockedCompareExchange(&g_race_go_win, 1, 1)) mapped_file_read_in();
    return 0;
}

static void test_mmap_close_races_read_in_win(void) {
    static char a[512], b[512];
    snprintf(a, sizeof(a), "%s", tn_test_tmp("tn_test_race_a.bin"));
    snprintf(b, sizeof(b), "%s", tn_test_tmp("tn_test_race_b.bin"));
    const size_t n = 8 << 20;
    static char block[1 << 16];
    FILE *f = fopen(a, "wb"), *g = fopen(b, "wb");
    int ok = f && g;
    for (size_t o = 0; ok && o < n; o += sizeof(block))
        ok = fwrite(block, 1, sizeof(block), f) == sizeof(block);
    ok = ok && fwrite(block, 1, 4096, g) == 4096;
    if (f) fclose(f);
    if (g) fclose(g);
    TEST_ASSERT(ok, "race: files written");
    setenv("DAVROS_TEST_FREE_RAM", "1073741824", 1);
    (void)InterlockedExchange(&g_race_go_win, 1);
    HANDLE th = CreateThread(NULL, 0, race_reader_win, NULL, 0, NULL);
    TEST_ASSERT(th != NULL, "race: reader started");
    for (int r = 0; r < RACE_ROUNDS_WIN; r++) {
        MappedFile ma, mb;
        ok = ok && mapped_file_open(&ma, a) == TN_OK;
        ok = ok && mapped_file_open(&mb, b) == TN_OK;
        /* Releases all over the file, beside the reader's look at each chunk. */
        for (size_t o = (size_t)(r % 2) << 16; ok && o + (1 << 16) <= n; o += 2 << 16)
            mapped_file_release((const char *)ma.data + o, 1 << 16);
        if (!ok) break;
        mapped_file_close(&mb);
        mapped_file_close(&ma);   /* while the reader may be inside ma */
    }
    (void)InterlockedExchange(&g_race_go_win, 0);
    if (th) {
        (void)WaitForSingleObject(th, INFINITE);
        CloseHandle(th);
    }
    TEST_ASSERT(ok, "race: 40 opens and closes beside a read-in");
    TEST_ASSERT_EQ(mapped_file_pending_bytes(), 0LL, "race: nothing waits once all are closed");
    unsetenv("DAVROS_TEST_FREE_RAM");
    remove(a);
    remove(b);
}

/* Windows has no fork: the cases of test_mmap_hints that fit one process, in
 * the order the state allows. As populated_child: a resident mapping's
 * pages are in the working set when the open returns, a lazy one's are
 * not. */
static void test_mmap_resident_win(void) {
    /* Copies: tn_test_tmp's four buffers are reused by the 70 files below. */
    static char a[512], b[512];
    snprintf(a, sizeof(a), "%s", tn_test_tmp("tn_test_res_a.bin"));
    snprintf(b, sizeof(b), "%s", tn_test_tmp("tn_test_res_b.bin"));
    const size_t n = 4 << 20;
    FILE *f = fopen(a, "wb"), *g = fopen(b, "wb");
    for (size_t i = 0; f && g && i < n; i++) {
        fputc((int)(i & 0xff), f);
        fputc((int)(i & 0xff), g);
    }
    if (f) fclose(f);
    if (g) fclose(g);
    TEST_ASSERT(!mapped_file_resident() && mapped_file_hints_wanted(),
                "win: nothing resident, hints on before any mapping");
    setenv("DAVROS_TEST_FREE_RAM", "1073741824", 1);
    MappedFile ma, mb;
    TEST_ASSERT(mapped_file_open(&ma, a) == TN_OK, "win: first file mapped");
    TEST_ASSERT(mapped_file_resident(), "win: a mapping that fits is resident");
    TEST_ASSERT(mapped_file_hints_wanted(), "win: the hints are on until it is read in");
    /* The open alone reads nothing in: a page of the mapping faults. */
    TEST_ASSERT(touch_faults_win(ma.data, 4096) >= 1, "win: the open alone read nothing in");
    TEST_ASSERT(mapped_file_pending_bytes() == (long long)n,
                "win: the whole file waits for the read-in");
    const long long asked = mapped_file_prefetch_calls();
    mapped_file_read_in();
    TEST_ASSERT(mapped_file_prefetch_calls() - asked == 1,
                "win: a 4 MiB mapping with nothing released is prefetched in one request");
    TEST_ASSERT(mapped_file_pending_bytes() == 0, "win: nothing waits once it has run");
    TEST_ASSERT(!mapped_file_hints_wanted(), "win: and off once it is");
    const long in = touch_faults_win(ma.data, ma.size);
    /* Any number of mappings is read in: 70 more, the last as the first. */
    static MappedFile many[MANY_FILES];
    static char block[1 << 18];
    char name[64];
    int many_ok = 1;
    for (int i = 0; i < MANY_FILES; i++) {
        snprintf(name, sizeof(name), "tn_test_many_%02d.bin", i);
        FILE *h = fopen(tn_test_tmp(name), "wb");
        many_ok = many_ok && h && fwrite(block, 1, sizeof(block), h) == sizeof(block);
        if (h) fclose(h);
        many_ok = many_ok && mapped_file_open(&many[i], tn_test_tmp(name)) == TN_OK;
    }
    TEST_ASSERT(many_ok && mapped_file_resident() && mapped_file_hints_wanted(),
                "win: 70 more mappings are resident, the hints on until they are read in");
    /* A range released before the read-in is not read in: the second half
     * of the last one. */
    const size_t half = sizeof(block) / 2;
    if (many_ok) mapped_file_release((const char *)many[MANY_FILES - 1].data + half, half);
    TEST_ASSERT(mapped_file_pending_bytes() == (long long)(MANY_FILES * sizeof(block) - half),
                "win: 70 mappings wait for the read-in, less the released half");
    mapped_file_read_in();
    TEST_ASSERT(!mapped_file_hints_wanted(), "win: and off once they are");
    const long last = many_ok ? touch_faults_win(many[MANY_FILES - 1].data, half) : -1;
    const long gone = many_ok
        ? touch_faults_win((const char *)many[MANY_FILES - 1].data + half, half) : -1;
    printf("  reading the last of 70 mappings: %ld faults in its first %zu pages, %ld in its "
           "released half\n", last, half / 4096, gone);
    TEST_ASSERT(last >= 0 && last < 16, "win: the last of them was read in as the first");
    TEST_ASSERT(gone >= 16, "win: a range released before the read-in is not read in");
    for (int i = 0; i < MANY_FILES; i++) {
        snprintf(name, sizeof(name), "tn_test_many_%02d.bin", i);
        mapped_file_close(&many[i]);
        remove(tn_test_tmp(name));
    }
    mapped_file_set_populate(0);
    TEST_ASSERT(mapped_file_open(&mb, b) == TN_OK, "win: mapped with populate off");
    mapped_file_set_populate(1);
    TEST_ASSERT(!mapped_file_resident(), "win: a mapping not read in at open is not resident");
    TEST_ASSERT(mapped_file_hints_wanted(), "win: and the hints are on");
    const long lazy = touch_faults_win(mb.data, mb.size);
    printf("  reading %zu pages: %ld faults after a populated open, %ld after a lazy one\n",
           n / 4096, in, lazy);
    if (lazy < 16)
        printf("  (skipped: a lazy mapping reads in %ld faults; the count shows nothing)\n", lazy);
    else
        TEST_ASSERT(in >= 0 && in < 16, "win: every page of a resident mapping was read in");
    mapped_file_close(&mb);
    TEST_ASSERT(!mapped_file_resident() && mapped_file_hints_wanted(),
                "win: still so after it is closed");
    mapped_file_close(&ma);
    unsetenv("DAVROS_TEST_FREE_RAM");
    remove(a);
    remove(b);
}
#endif

/* mapped_file_make_resident: the range reads the same bytes at the same
 * address, and no longer follows the file (a MAP_PRIVATE mapping shows a
 * rewrite of a page it has not copied; the moved pages are anonymous). */
static void test_mmap_make_resident(void) {
#if defined(__linux__)
    const char *path = tn_test_tmp("tn_test_mmap_resident.bin");
    const size_t n = 3 * 4096 + 100;
    tn_u8 *buf = (tn_u8 *)malloc(n);
    for (size_t i = 0; i < n; i++) buf[i] = (tn_u8)(i * 7);
    FILE *f = fopen(path, "wb");
    TEST_ASSERT(f && fwrite(buf, 1, n, f) == n, "write the file");
    if (f) fclose(f);
    MappedFile mf;
    TEST_ASSERT_EQ(mapped_file_open(&mf, path), TN_OK, "map it");
    const tn_u8 *p = (const tn_u8 *)mf.data + 4096 + 10;
    TEST_ASSERT_EQ(mapped_file_make_resident(p, 4096), 1, "pages moved");
    TEST_ASSERT(memcmp(p, buf + 4096 + 10, 4096) == 0, "same bytes, same address");
    /* Rewrite the file: the moved pages keep the old bytes. */
    f = fopen(path, "r+b");
    memset(buf, 0xAB, n);
    TEST_ASSERT(f && fwrite(buf, 1, n, f) == n, "rewrite the file");
    if (f) fclose(f);
    TEST_ASSERT(p[0] == (tn_u8)((4096 + 10) * 7), "resident pages do not follow the file");
    mapped_file_close(&mf);
    remove(path);
    free(buf);
#endif
}

int main(void) {
#if TN_POSIX
    RUN_TEST(test_mmap_hints);   /* first: its children start from a process that mapped nothing */
#endif
#if TN_WIN32
    RUN_TEST(test_mmap_resident_win);   /* first, for the same reason */
    RUN_TEST(test_mmap_close_races_read_in_win);
#endif
    RUN_TEST(test_mmap_make_resident);
    RUN_TEST(test_mmap_roundtrip);
    RUN_TEST(test_mmap_nonexistent);
    RUN_TEST(test_mmap_close_on_zeroed_struct_does_not_close_stdin);
    TEST_SUMMARY();
}
