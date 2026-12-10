#include "test_harness.h"
#include "memory/mapped_file.h"
#include "core/platform.h"
#include <string.h>
#include <stdint.h>
#if TN_POSIX
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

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

/* A mapping read in whole at open that fits in 90% of the free memory turns
 * the per-expert read-ahead hints off; a second one that takes the open
 * mappings past 90% turns them on, for good. */
static void hints_fit_child(void) {
    const char *a = tn_test_tmp("tn_test_hints_a.bin"), *b = tn_test_tmp("tn_test_hints_b.bin");
    TEST_ASSERT(write_file(a, 256) == 0 && write_file(b, 4096) == 0, "hints: files written");
    TEST_ASSERT(mapped_file_hints_wanted(), "hints: on before any mapping");
    setenv("DAVROS_TEST_FREE_RAM", "4096", 1);
    MappedFile ma, mb;
    TEST_ASSERT(mapped_file_open(&ma, a) == TN_OK, "hints: first file mapped");
#if defined(__linux__)
    TEST_ASSERT(!mapped_file_hints_wanted(), "hints: off once a populated mapping fits");
#else
    TEST_ASSERT(mapped_file_hints_wanted(), "hints: on where nothing reads a mapping in at open");
#endif
    TEST_ASSERT(mapped_file_open(&mb, b) == TN_OK, "hints: second file mapped");
    TEST_ASSERT(mapped_file_hints_wanted(), "hints: on once the mappings pass 90% of the room");
    mapped_file_close(&mb);
    TEST_ASSERT(mapped_file_hints_wanted(), "hints: still on after the large one is closed");
    mapped_file_close(&ma);
    remove(a);
    remove(b);
}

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
 * keeps the hints on, however small, and so do later populated ones. */
static void hints_lazy_child(void) {
    const char *a = tn_test_tmp("tn_test_hints_e.bin"), *b = tn_test_tmp("tn_test_hints_f.bin");
    TEST_ASSERT(write_file(a, 256) == 0 && write_file(b, 256) == 0, "lazy: files written");
    setenv("DAVROS_TEST_FREE_RAM", "1073741824", 1);
    mapped_file_set_populate(0);
    MappedFile ma, mb;
    TEST_ASSERT(mapped_file_open(&ma, a) == TN_OK, "lazy: mapped with populate off");
    TEST_ASSERT(mapped_file_hints_wanted(),
                "lazy: a mapping not read in at open keeps the hints on");
    mapped_file_set_populate(1);
    TEST_ASSERT(mapped_file_open(&mb, b) == TN_OK, "lazy: a populated one after it");
    TEST_ASSERT(mapped_file_hints_wanted(), "lazy: the hints stay on");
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
    char flags[256], *tok, *save = NULL;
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

static void test_mmap_hints(void) {
    TEST_ASSERT(in_child(hints_fit_child) == 0, "hints follow whether the mappings fit");
    TEST_ASSERT(in_child(hints_lazy_child) == 0,
                "a mapping opened with populate off keeps them on");
    TEST_ASSERT(in_child(hints_fault_child) == 0, "hints come back on after major faults");
    TEST_ASSERT(in_child(rand_read_child) == 0, "only a lazy mapping is MADV_RANDOM");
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
    RUN_TEST(test_mmap_make_resident);
    RUN_TEST(test_mmap_roundtrip);
    RUN_TEST(test_mmap_nonexistent);
    RUN_TEST(test_mmap_close_on_zeroed_struct_does_not_close_stdin);
    TEST_SUMMARY();
}
