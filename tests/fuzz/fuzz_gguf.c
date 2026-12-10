/*
 * tests/fuzz/fuzz_gguf.c — the GGUF loader on an untrusted file (row 1-21).
 *
 * A model file comes from wherever the operator downloaded it, and the
 * server loads more with POST /v1/models/load, so every byte of the
 * header, the metadata, the tensor infos and the data region is input.
 * The input is the whole file. It is written to a scratch file and loaded
 * the way served_model.c's served_model_load() loads a second model:
 * load_gguf_model() (src_model_open's mapping, gguf_read_header(),
 * config_from_gguf(), moe_config_from_gguf(), weights_from_gguf() and the
 * run state), then tokenizer_load_from_gguf(), the chat stop tokens of
 * its template, and an encode and decode. gguf_read_header() also runs on
 * the bytes in memory, the way the tokenizer tests and the quantizer
 * read a header.
 *
 * The replay binary also cuts the seeds short through their heads and
 * data and loads each cut (FUZZ_REPLAY_EXTRA): a file truncated anywhere
 * must be refused, never read past its end.
 */
#include "cli/model_load.h"
#include "core/gguf_reader.h"
#include "math/simd_dispatch.h"
#include "tokenizer/tokenizer.h"
#include "tokenizer/tokenizer_gguf.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define FUZZ_NAME "gguf"

/* A context the size the server loads a second model at would allocate
 * hundreds of MB per input: a few positions reach the same code. */
#define FUZZ_GGUF_CTX 16

/* The scratch file of this process ($TMPDIR, as the tests' tn_test_tmp). */
static const char *scratch_path(void) {
    static char path[512];
    if (!path[0]) {
        const char *d = getenv("TMPDIR");
        snprintf(path, sizeof(path), "%s/davros-fuzz-gguf-%ld.gguf", d && *d ? d : "/tmp",
                 (long)getpid());
    }
    return path;
}

static void tokenizer_round(const GGUFHeader *h) {
    Tokenizer t;
    memset(&t, 0, sizeof(t));
    if (tokenizer_load_from_gguf(&t, h) != TN_OK) {
        tokenizer_free(&t);
        return;
    }
    free(tokenizer_chat_stops_new(&t, t.chat_template));
    static const char text[] = "Hello, world! 123 \xC3\xA9\xE2\x82\xAC <|im_end|>";
    int ids[64];
    int n = tokenizer_encode(&t, text, strlen(text), ids, 64);
    for (int i = 0; i < n; i++) {
        if (ids[i] < 0 || ids[i] >= t.vocab_size) abort();
        (void)tokenizer_decode(&t, i ? ids[i - 1] : -1, ids[i]);
    }
    tokenizer_free(&t);
}

static void load_file(const uint8_t *data, size_t size) {
    const char *path = scratch_path();
    FILE *f = fopen(path, "wb");
    if (!f) abort();
    if (size && fwrite(data, 1, size, f) != size) abort();
    fclose(f);
    LoadedModel lm;
    if (load_gguf_model(&lm, path, false, FUZZ_GGUF_CTX, NULL, false) == TN_OK) {
        tokenizer_round(&lm.gguf_hdr);
        loaded_model_free(&lm);
    }
    remove(path);
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    static int init;
    if (!init) { tn_simd_init(); init = 1; }
    GGUFHeader h;
    memset(&h, 0, sizeof(h));
    if (gguf_read_header(&h, data, size) == TN_OK) gguf_header_free(&h);
    load_file(data, size);
    return 0;
}

#ifndef DAVROS_LIBFUZZER
static void replay_cuts(const char *dir);
#define FUZZ_REPLAY_EXTRA(dir) replay_cuts(dir)
#endif

#include "fuzz_main.h"

#ifndef DAVROS_LIBFUZZER
/* Every well-formed seed of the corpus (seed-*) cut short, in memory
 * (gguf_read_header) and as a file (load_gguf_model).
 * The loader explains each refusal on stderr: thousands of lines, so
 * stdout and stderr go to a log while it runs, kept when it crashes. */
static void replay_cuts(const char *dir) {
    DIR *d = opendir(dir);
    if (!d) return;
    const char *tmp = getenv("TMPDIR");
    char log[512];
    snprintf(log, sizeof(log), "%s/davros-fuzz-gguf-cuts-%ld.log", tmp && *tmp ? tmp : "/tmp",
             (long)getpid());
    printf("fuzz gguf: cutting the seeds short (output in %s until done)\n", log);
    fflush(stdout);
    fflush(stderr);
    FILE *lf = fopen(log, "w");
    int out = dup(1), err = dup(2);
    if (!lf || out < 0 || err < 0) abort();
    dup2(fileno(lf), 1);
    dup2(fileno(lf), 2);
    long cuts = 0;
    struct dirent *e;
    while ((e = readdir(d)) != NULL) {
        if (strncmp(e->d_name, "seed-", 5) != 0) continue;
        char p[1024];
        snprintf(p, sizeof(p), "%s/%s", dir, e->d_name);
        size_t n = 0;
        uint8_t *buf = fuzz_read_file(p, &n);
        if (!buf) continue;
        /* Every offset of seed-00's head (metadata and tensor infos), and
         * every 7th of the other seeds' heads, which share its layout; in
         * the data region, where every cut meets the same size check,
         * every 97th. That keeps the replay within its time (gcc ASan on
         * meh took 23 s with every offset of every head). */
        GGUFHeader h;
        memset(&h, 0, sizeof(h));
        size_t head = n;
        if (gguf_read_header(&h, buf, n) == TN_OK && h.data_region)
            head = (size_t)((const uint8_t *)h.data_region - buf);
        gguf_header_free(&h);
        const size_t head_step = strcmp(e->d_name, "seed-00") == 0 ? 1 : 7;
        for (size_t cut = 0; cut < n; cut += cut < head ? head_step : 97) {
            uint8_t *exact = (uint8_t *)malloc(cut ? cut : 1);
            if (!exact) abort();
            memcpy(exact, buf, cut);
            (void)LLVMFuzzerTestOneInput(exact, cut);
            free(exact);
            cuts++;
        }
        free(buf);
    }
    closedir(d);
    fflush(stdout);
    fflush(stderr);
    dup2(out, 1);
    dup2(err, 2);
    close(out);
    close(err);
    fclose(lf);
    remove(log);
    printf("fuzz gguf: %ld truncated files replayed, no failure\n", cuts);
}
#endif
