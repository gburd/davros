/*
 * tests/fuzz/fuzz_main.h — what every fuzz harness shares (row 1-21).
 *
 * A harness defines FUZZ_NAME (its corpus directory under
 * tests/fuzz/corpus/) and LLVMFuzzerTestOneInput(), then includes this
 * file last. Two builds use the same harness file:
 *
 *   make fuzz CC=clang   -DDAVROS_LIBFUZZER, -fsanitize=fuzzer: libFuzzer
 *                        supplies main() and mutates the corpus
 *                        (build/fuzz/fuzz_<name>).
 *   make test            no libFuzzer: the main() below replays every file
 *                        of tests/fuzz/corpus/FUZZ_NAME/ once, under ASan
 *                        and UBSan, with gcc or clang
 *                        (build/tests/fuzz/fuzz_<name>). Each crash a
 *                        campaign found is minimized into that directory,
 *                        so the replay is the regression test of its fix.
 *
 * The replay binary also takes files or directories as arguments
 * (build/tests/fuzz/fuzz_gguf crash-1234 replays one input). A harness may
 * define FUZZ_REPLAY_EXTRA(dir) to run more checks of its own after the
 * corpus (the GGUF harness cuts one seed at every offset there).
 */
#ifndef DAVROS_FUZZ_MAIN_H
#define DAVROS_FUZZ_MAIN_H

#include <stddef.h>
#include <stdint.h>

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size);

#ifndef DAVROS_LIBFUZZER

#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

/* The out-of-memory bound of a campaign (-malloc_limit_mb=2048) in the
 * replay too: ASan fails one allocation above 2 GB, so a reproducer of an
 * unbounded allocation fails the replay instead of mapping it lazily.
 * ASAN_OPTIONS in the environment still overrides it. */
const char *__asan_default_options(void);
const char *__asan_default_options(void) { return "max_allocation_size_mb=2048"; }

/* A campaign's hang bound (-timeout=10) in the replay too, in CPU seconds
 * so a busy host does not fail it. */
#define FUZZ_REPLAY_SECONDS 10.0

/* Reads the whole file at path into a heap buffer (*len its size). NULL
 * when it cannot be read. */
static uint8_t *fuzz_read_file(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    uint8_t *buf = NULL;
    size_t n = 0, cap = 0;
    for (;;) {
        if (n == cap) {
            cap = cap ? cap * 2 : 4096;
            uint8_t *nb = (uint8_t *)realloc(buf, cap);
            if (!nb) { free(buf); fclose(f); return NULL; }
            buf = nb;
        }
        size_t got = fread(buf + n, 1, cap - n, f);
        n += got;
        if (got == 0) break;
    }
    fclose(f);
    *len = n;
    return buf;
}

/* Runs one input the way libFuzzer would: in a buffer of exactly its size,
 * so ASan reports a read one past the end. Returns 0, or -1 when the file
 * cannot be read or took over FUZZ_REPLAY_SECONDS. */
static int fuzz_replay_file(const char *path) {
    size_t n = 0;
    uint8_t *buf = fuzz_read_file(path, &n);
    if (!buf) {
        fprintf(stderr, "fuzz %s: cannot read %s\n", FUZZ_NAME, path);
        return -1;
    }
    uint8_t *exact = (uint8_t *)malloc(n ? n : 1);
    if (!exact) { free(buf); return -1; }
    memcpy(exact, buf, n);
    free(buf);
    clock_t t0 = clock();
    (void)LLVMFuzzerTestOneInput(exact, n);
    double s = (double)(clock() - t0) / CLOCKS_PER_SEC;
    free(exact);
    if (s > FUZZ_REPLAY_SECONDS) {
        fprintf(stderr, "fuzz %s: %s took %.1f s of CPU (at most %.0f)\n", FUZZ_NAME, path, s,
                FUZZ_REPLAY_SECONDS);
        return -1;
    }
    return 0;
}

/* Replays every regular file of dir, or dir itself when it is a file.
 * Returns the number replayed, or -1 when one could not be read or hung. */
static int fuzz_replay_path(const char *path) {
    struct stat st;
    if (stat(path, &st) != 0) {
        fprintf(stderr, "fuzz %s: no such file or directory: %s\n", FUZZ_NAME, path);
        return -1;
    }
    if (!S_ISDIR(st.st_mode)) return fuzz_replay_file(path) == 0 ? 1 : -1;
    DIR *d = opendir(path);
    if (!d) return -1;
    int count = 0;
    struct dirent *e;
    while ((e = readdir(d)) != NULL) {
        if (e->d_name[0] == '.') continue;   /* ., .., and dotfiles */
        char p[1024];
        snprintf(p, sizeof(p), "%s/%s", path, e->d_name);
        if (stat(p, &st) != 0 || !S_ISREG(st.st_mode)) continue;
        if (fuzz_replay_file(p) != 0) { count = -1; break; }
        count++;
    }
    closedir(d);
    return count;
}

int main(int argc, char **argv) {
    clock_t t0 = clock();
    int total = 0;
    if (argc > 1) {
        for (int i = 1; i < argc; i++) {
            int n = fuzz_replay_path(argv[i]);
            if (n < 0) return 1;
            total += n;
        }
    } else {
        const char *dir = "tests/fuzz/corpus/" FUZZ_NAME;
        total = fuzz_replay_path(dir);
        if (total <= 0) {
            fprintf(stderr, "fuzz %s: no corpus at %s (run from the repository root)\n",
                    FUZZ_NAME, dir);
            return 1;
        }
#ifdef FUZZ_REPLAY_EXTRA
        FUZZ_REPLAY_EXTRA(dir);
#endif
    }
    printf("fuzz %s: %d inputs replayed, no failure (%.1f s CPU)\n", FUZZ_NAME, total,
           (double)(clock() - t0) / CLOCKS_PER_SEC);
    return 0;
}

#endif /* !DAVROS_LIBFUZZER */

#endif /* DAVROS_FUZZ_MAIN_H */
