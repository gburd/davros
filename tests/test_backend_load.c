/*
 * tests/test_backend_load.c: dv_backend_load (backend/backend.h,
 * 2026-11-15) and the CPU backend's whole-model part.
 *
 * Checked: "cpu" is the built-in backend and is not a module; an unknown
 * name and a bad name fail with a message naming the module and where it
 * was looked for; modules built for another ABI, against another
 * TransformerWeights size, or by another davros version (build/tests/
 * davros-fake{abi,size,id}.so, next to this binary; CMake puts them in
 * test-modules/ and sets DAVROS_BACKEND_PATH) are refused with a message
 * naming what differs, and one built with this tree (davros-fakeok.so)
 * loads, as does one of the oldest ABI the host loads (davros-fakeold.so,
 * its missing ops absent), and one of the previous ABI with a table as
 * long as this host's (davros-fakeprev.so), and one of ABI 11 without the
 * tensor-parallel ops (davros-fakeabi11.so, the ops past its table
 * absent); one of that ABI from another build
 * (davros-fakeoldid.so) is refused naming the build. The search skips relative DAVROS_BACKEND_PATH entries and goes on
 * past a module that does not load or refuses the host. With a model (DAVROS_TEST_MODEL or
 * models/smollm2-q8_0.gguf), a CPU part holding every layer gives the bits
 * of transformer_forward_multi_ex for the same rows, across two steps that
 * mix two slots. dv_fence_wait_ms gives up at its limit and, with none,
 * waits for a fence that signals late. A module of ABI 12 (davros-
 * fakeabi12.so) hands a step's completion out as a pollable fd, which the
 * host still waits on.
 */
#include "test_harness.h"
#include "backend/backend.h"
#include "backend/cpu_backend.h"
#include "cli/model_load.h"
#include "math/simd_dispatch.h"
#include "speculative/spec_scratch.h"
#include "threading/thread_pool.h"
#include "transformer/forward.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <time.h>
#include <unistd.h>
#include <xtc.h>
#include <xtc_fs.h>

/* The module file suffix and the DAVROS_BACKEND_PATH separator. */
#if defined(_WIN32)
#define MOD_EXT ".dll"
#define SEP ";"
#include <direct.h>
#define getcwd _getcwd
#define chdir _chdir
#else
#define MOD_EXT ".so"
#define SEP ":"
#endif

static void test_loader(void) {
    char err[512] = "";
    const DvBackendOps *cpu = dv_backend_load("cpu", err, sizeof(err));
    TEST_ASSERT(cpu != NULL && cpu == dv_backend_cpu(), "cpu is the built-in backend");
    TEST_ASSERT(cpu && cpu->abi == DV_BACKEND_ABI && cpu->size == sizeof(DvBackendOps) &&
                strcmp(cpu->name, "cpu") == 0, "cpu ops carry this ABI");

    err[0] = '\0';
    TEST_ASSERT(dv_backend_load("nosuch", err, sizeof(err)) == NULL, "unknown backend fails");
    printf("  unknown: %s\n", err);
    TEST_ASSERT(strstr(err, "davros-nosuch" MOD_EXT) && strstr(err, "DAVROS_BACKEND_PATH"),
                "the message names the module and where it was looked for");

    err[0] = '\0';
    TEST_ASSERT(dv_backend_load("../x", err, sizeof(err)) == NULL && err[0], "a path is not a name");

    err[0] = '\0';
    TEST_ASSERT(dv_backend_load("fakeabi", err, sizeof(err)) == NULL, "wrong-ABI module refused");
    printf("  wrong ABI: %s\n", err);
    TEST_ASSERT(strstr(err, "ABI") && strstr(err, "rebuild"), "the message says the ABI and to rebuild");

    /* The module reads the host's model structs: another layout or another
     * build is refused by the module's entry, naming what differs. */
    err[0] = '\0';
    TEST_ASSERT(dv_backend_load("fakesize", err, sizeof(err)) == NULL,
                "a module built against a larger TransformerWeights is refused");
    printf("  other sizeof: %s\n", err);
    TEST_ASSERT(strstr(err, "TransformerWeights") && strstr(err, "rebuild"),
                "the message names the struct and says to rebuild");
    err[0] = '\0';
    TEST_ASSERT(dv_backend_load("fakeid", err, sizeof(err)) == NULL,
                "a module built by another davros version is refused");
    printf("  other build: %s\n", err);
    TEST_ASSERT(strstr(err, "v0.0.1-other-build") && strstr(err, dv_backend_host()->build.id),
                "the message names both versions");
    err[0] = '\0';
    const DvBackendOps *ok = dv_backend_load("fakeok", err, sizeof(err));
    TEST_ASSERT(ok != NULL && strcmp(ok->name, "fake") == 0,
                "a module built with this tree loads");
    if (!ok) printf("  same build: %s\n", err);
    /* A module of the oldest ABI the host loads: its shorter table loads,
     * and an op past its end reads as absent ("unknown" driver), not as
     * whatever follows the table. */
    err[0] = '\0';
    const DvBackendOps *old = dv_backend_load("fakeold", err, sizeof(err));
    TEST_ASSERT(old != NULL && old->abi == DV_BACKEND_ABI_MIN, "a module of an older ABI loads");
    if (!old) printf("  older ABI: %s\n", err);
    char drv[64] = "";
    if (old) dv_device_driver(old, NULL, drv, sizeof(drv));
    TEST_ASSERT(old && !dv_op_has(old, device_driver) && strcmp(drv, "unknown") == 0,
                "its missing device_driver op: unknown");
    TEST_ASSERT(old && dv_device_host_memory(old, NULL) == 0, "its missing device_host_memory op: 0");
    TEST_ASSERT(old && !dv_op_has(old, device_free) && dv_device_free(old, NULL) == 0,
                "its missing device_free op: 0 (not known)");
    TEST_ASSERT(old && !dv_op_has(old, part_fixed_bytes) && !dv_op_has(old, tp_supported) &&
                    !dv_op_has(old, part_create_tp),
                "its table ends before the part_fixed_bytes and tensor-parallel ops");
    /* A module of the previous ABI whose table is as long as this host's
     * (as an ABI 10 module's was under ABI 11, which grew only DvHost): it
     * accepts this host and loads. */
    err[0] = '\0';
    const DvBackendOps *prev = dv_backend_load("fakeprev", err, sizeof(err));
    TEST_ASSERT(prev != NULL && prev->abi == DV_BACKEND_ABI - 1 &&
                prev->size == sizeof(DvBackendOps),
                "a module of the previous ABI with a full-length table loads");
    if (!prev) printf("  previous ABI, full table: %s\n", err);
    /* An ABI 11 module (kv_type, no tensor-parallel ops) gets a host with
     * kv_type, and the ops past its table read as absent, so its devices
     * never form a tensor-parallel group (cli/device_multi.c). */
    err[0] = '\0';
    const DvBackendOps *a11 = dv_backend_load("fakeabi11", err, sizeof(err));
    TEST_ASSERT(a11 != NULL && a11->abi == 11, "an ABI 11 module loads");
    if (!a11) printf("  ABI 11: %s\n", err);
    TEST_ASSERT(a11 && !dv_op_has(a11, part_fixed_bytes) && !dv_op_has(a11, tp_supported) &&
                    !dv_op_has(a11, part_create_tp) && !dv_op_has(a11, tp_fixed_bytes) &&
                    !dv_op_has(a11, tp_kv_bytes_per_pos) && !dv_op_has(a11, host_ffn_supported),
                "its part_fixed_bytes, tensor-parallel and MoE split ops past its table are "
                "absent");
    /* An ABI 12 module (tensor parallel, no MoE split): its
     * host_ffn_supported past the table reads as absent, so it offers no
     * split (cli/device_setup.c), while its ABI 12 ops are there; this
     * ABI's table (fakeok) has the op. */
    err[0] = '\0';
    const DvBackendOps *a12 = dv_backend_load("fakeabi12", err, sizeof(err));
    TEST_ASSERT(a12 != NULL && a12->abi == 12, "an ABI 12 module loads");
    if (!a12) printf("  ABI 12: %s\n", err);
    TEST_ASSERT(a12 && dv_op_has(a12, tp_kv_bytes_per_pos) && !dv_op_has(a12, host_ffn_supported),
                "its MoE split op past its table is absent, its tensor-parallel ops are not");
    /* An ABI 13 module (the MoE split, before DvHost.wait_offload): a table
     * as long as this host's, so it loads with its ops. */
    err[0] = '\0';
    const DvBackendOps *a13 = dv_backend_load("fakeabi13", err, sizeof(err));
    TEST_ASSERT(a13 != NULL && a13->abi == 13 && dv_op_has(a13, host_ffn_supported),
                "an ABI 13 module loads, with its MoE split op");
    if (!a13) printf("  ABI 13: %s\n", err);
    /* Modules of ABI 16 (device_lost) and 17 (the KV ops), before
     * DvHostFfn's expert_get, expert_put and groups_rows (ABI 18): those
     * are host-owned fields at the end of DvHostFfn that neither reads, so
     * each loads with its ops; neither writes groups_rows, so the host
     * caches no decision for them (cli/device_setup.c, moe_groups_save
     * skips -1). ABI 16's table ends before the KV ops. */
    err[0] = '\0';
    const DvBackendOps *a16 = dv_backend_load("fakeabi16", err, sizeof(err));
    TEST_ASSERT(a16 != NULL && a16->abi == 16 && dv_op_has(a16, device_lost) &&
                    a16->device_lost(NULL) == 1 && !dv_op_has(a16, kv_io_info),
                "an ABI 16 module loads, with device_lost and without the KV ops");
    if (!a16) printf("  ABI 16: %s\n", err);
    err[0] = '\0';
    const DvBackendOps *a17 = dv_backend_load("fakeabi17", err, sizeof(err));
    TEST_ASSERT(a17 != NULL && a17->abi == 17 && dv_op_has(a17, kv_io_info) &&
                    !dv_op_has(a17, enc_scratch_bytes),
                "an ABI 17 module loads, with its KV ops and without enc_scratch_bytes");
    if (!a17) printf("  ABI 17: %s\n", err);
    /* An ABI 18 module (before enc_scratch_bytes, ABI 19): its table ends
     * at kv_write, so the op past it reads as absent and --placement auto
     * skips an encoder's room check for it (cli/device_setup.c). */
    err[0] = '\0';
    const DvBackendOps *a18 = dv_backend_load("fakeabi18", err, sizeof(err));
    TEST_ASSERT(a18 != NULL && a18->abi == 18 && dv_op_has(a18, kv_io_info) &&
                    !dv_op_has(a18, enc_scratch_bytes),
                "an ABI 18 module loads, without enc_scratch_bytes");
    if (!a18) printf("  ABI 18: %s\n", err);
    /* An ABI 19 module (before DvPartSpec.attention, ABI 20, and step_failed,
     * ABI 21): its table ends at enc_scratch_bytes, so the op past it reads
     * as absent and a failed prompt chunk of its parts counts as run
     * (batch_core's stage_collect). Its parts are asked for head attention
     * at create, which is what it makes without reading the field; the host
     * switches them after create. This ABI's module (fakeok) is asked for
     * what the flag says. */
    err[0] = '\0';
    const DvBackendOps *a19 = dv_backend_load("fakeabi19", err, sizeof(err));
    TEST_ASSERT(a19 != NULL && a19->abi == 19 && dv_op_has(a19, enc_scratch_bytes) &&
                    !dv_op_has(a19, step_failed),
                "an ABI 19 module loads, with enc_scratch_bytes and without step_failed");
    TEST_ASSERT(a19 != NULL && dv_spec_attention(a19, DV_ATTN_GQA) == DV_ATTN_HEAD,
                "an ABI 19 module's parts take head attention at create");
    if (!a19) printf("  ABI 19: %s\n", err);
    TEST_ASSERT(ok && dv_spec_attention(ok, DV_ATTN_GQA) == DV_ATTN_GQA &&
                    dv_spec_attention(ok, DV_ATTN_HEAD) == DV_ATTN_HEAD,
                "an ABI 21 module's parts take the asked attention at create");
    TEST_ASSERT(ok && dv_op_has(ok, host_ffn_supported), "an ABI 14 table has the MoE split op");
    /* One of that ABI from another build refuses both offers; the reason
     * reported is the build, not "built for backend ABI <min>". */
    err[0] = '\0';
    TEST_ASSERT(dv_backend_load("fakeoldid", err, sizeof(err)) == NULL,
                "an older-ABI module of another build is refused");
    printf("  older ABI, other build: %s\n", err);
    char abi_min[32];
    snprintf(abi_min, sizeof(abi_min), "backend ABI %d", DV_BACKEND_ABI_MIN);
    TEST_ASSERT(strstr(err, "v0.0.1-other-build") && strstr(err, abi_min) && !strstr(err, "this davros has"),
                "the message names the other build");
    TEST_ASSERT(ok && dv_op_has(cpu, device_driver), "this ABI's tables have the op");
    TEST_ASSERT(old && !dv_op_has(old, enc_create) && !dv_op_has(old, enc_run), "its missing encoder ops: absent");
    TEST_ASSERT(old && !dv_op_has(old, prefill_begin), "its missing prefill op is absent");
    TEST_ASSERT(!dv_op_has(dv_backend_cpu(), prefill_begin), "the CPU has no prefill op");
}

/* Copies src to dst (or writes `bytes` there when src is NULL). Returns 0. */
static int put_file(const char *dst, const char *src, const char *bytes) {
    FILE *out = fopen(dst, "wb");
    if (!out) return -1;
    int rc = 0;
    if (!src) {
        rc = fputs(bytes, out) < 0;
    } else {
        FILE *in = fopen(src, "rb");
        char buf[8192];
        size_t n;
        if (!in) rc = -1;
        while (in && (n = fread(buf, 1, sizeof(buf), in)) > 0)
            if (fwrite(buf, 1, n, out) != n) rc = -1;
        if (in) fclose(in);
    }
    return fclose(out) != 0 || rc ? -1 : 0;
}

/* The search order's rules, with copies of the fake modules under a
 * temporary root holding rel/, a/, b/ and c/:
 *   - a relative DAVROS_BACKEND_PATH entry is skipped, even when the
 *     working directory holds the module there;
 *   - a module that would not load (a/: not a shared object) or refuses
 *     the host (b/: another TransformerWeights) does not stop the search:
 *     the next directory's good module (c/) loads;
 *   - with no good module, the error is the first candidate's reason.
 * mods is the directory holding davros-fake*.so. */
static void test_search(const char *mods) {
    char root[512], cwd[4096], p[4096], q[4096 + 64];   /* q: mods and a module's file name */
    snprintf(root, sizeof(root), "%s", tn_test_tmp("davros_backend_XXXXXX"));
    if (!mkdtemp(root) || !getcwd(cwd, sizeof(cwd))) { TEST_ASSERT(0, "temp dir"); return; }
    static const char *const sub[4] = { "rel", "a", "b", "c" };
    for (int i = 0; i < 4; i++) {
        snprintf(p, sizeof(p), "%s/%s", root, sub[i]);
        (void)xtc_fs_mkdir(p);
    }
    struct { const char *dir, *name, *from; } files[] = {
        { "rel", "fakerel",   "fakeok" },
        { "a",   "fakechain", NULL },       /* not a shared object */
        { "b",   "fakechain", "fakesize" }, /* refuses this host */
        { "c",   "fakechain", "fakeok" },
        { "a",   "fakebad",   NULL },
        { "b",   "fakebad",   "fakesize" },
    };
    int nf = (int)(sizeof(files) / sizeof(files[0])), ok = 1;
    for (int i = 0; i < nf; i++) {
        snprintf(p, sizeof(p), "%s/%s/davros-%s" MOD_EXT, root, files[i].dir, files[i].name);
        snprintf(q, sizeof(q), "%s/davros-%s" MOD_EXT, mods, files[i].from ? files[i].from : "");
        ok &= put_file(p, files[i].from ? q : NULL, "not a module\n") == 0;
    }
    TEST_ASSERT(ok, "copies of the fake modules");
    const char *saved = getenv("DAVROS_BACKEND_PATH");
    char saved_copy[4096] = "";
    if (saved) snprintf(saved_copy, sizeof(saved_copy), "%s", saved);
    char err[1024] = "";

    TEST_ASSERT(chdir(root) == 0, "into the temp root");
    setenv("DAVROS_BACKEND_PATH", "rel", 1);
    TEST_ASSERT(dv_backend_load("fakerel", err, sizeof(err)) == NULL && strstr(err, "not found"),
                "a relative DAVROS_BACKEND_PATH entry is skipped");
    TEST_ASSERT(chdir(cwd) == 0, "back to the working directory");

    snprintf(p, sizeof(p), "%s/a" SEP "%s/b" SEP "%s/c", root, root, root);
    setenv("DAVROS_BACKEND_PATH", p, 1);
    err[0] = '\0';
    const DvBackendOps *ops = dv_backend_load("fakechain", err, sizeof(err));
    TEST_ASSERT(ops && strcmp(ops->name, "fake") == 0,
                "a broken and a refused module earlier in the path do not stop the search");
    if (!ops) printf("  chain: %s\n", err);

    snprintf(p, sizeof(p), "%s/a" SEP "%s/b", root, root);
    setenv("DAVROS_BACKEND_PATH", p, 1);
    err[0] = '\0';
    snprintf(q, sizeof(q), "%s/a/davros-fakebad" MOD_EXT, root);
    TEST_ASSERT(dv_backend_load("fakebad", err, sizeof(err)) == NULL && strstr(err, q),
                "nothing loads: the first candidate's reason is reported");
    printf("  none loads: %s\n", err);

    if (saved) setenv("DAVROS_BACKEND_PATH", saved_copy, 1);
    else unsetenv("DAVROS_BACKEND_PATH");
    for (int i = 0; i < nf; i++) {
        snprintf(p, sizeof(p), "%s/%s/davros-%s" MOD_EXT, root, files[i].dir, files[i].name);
        unlink(p);
    }
    for (int i = 0; i < 4; i++) {
        snprintf(p, sizeof(p), "%s/%s", root, sub[i]);
        rmdir(p);
    }
    rmdir(root);
}

/* The whole model as one CPU part vs transformer_forward_multi_ex. */
static void test_cpu_whole_model(void) {
    const char *path = getenv("DAVROS_TEST_MODEL");
    if (!path) path = "models/smollm2-q8_0.gguf";
    FILE *f = fopen(path, "rb");
    if (!f) { printf("  (no model at %s) CPU part skipped\n", path); return; }
    fclose(f);
    ThreadPool *tp = threadpool_create(4);
    static LoadedModel M;
    memset(&M, 0, sizeof(M));
    if (load_gguf_model(&M, path, true, 0, tp, false) != TN_OK) {
        TEST_ASSERT(0, "load model");
        threadpool_destroy(tp);
        return;
    }
    const DvBackendOps *ops = dv_backend_cpu();
    char err[256] = "";
    cpu_backend_set_pool(tp);
    DvDevice *d = ops->open(-1, err, sizeof(err));
    TEST_ASSERT(d != NULL, "open the CPU device");
    const char *why = d ? ops->supported(d, &M.config, &M.weights, &M.moe_config) : "no device";
    if (why) {
        printf("  (model not batchable: %s) CPU part skipped\n", why);
        (ops->close)(d); loaded_model_free(&M); threadpool_destroy(tp);
        return;
    }
    enum { ROWS = 6, SEQ = 64 };
    DvPartSpec spec = { 0, M.config.n_layers, 2, SEQ, ROWS, &M.moe_config, NULL, DV_ATTN_HEAD,
                        NULL, 0, 0 };
    DvPart *p = ops->part_create(d, &M.config, &M.weights, &spec, err, sizeof(err));
    TEST_ASSERT(p != NULL, "whole-model CPU part");
    RunState ref[2];
    memset(ref, 0, sizeof(ref));
    SpecBatchScratch sb;
    memset(&sb, 0, sizeof(sb));
    int V = M.config.vocab_size;
    float *want_l = (float *)malloc((size_t)ROWS * V * sizeof(float));
    const MoEConfig *mc = &M.moe_config;
    int ok = p && want_l && run_state_alloc_model(&ref[0], &M.config, mc, SEQ) == TN_OK &&
             run_state_alloc_model(&ref[1], &M.config, mc, SEQ) == TN_OK &&
             spec_batch_scratch_alloc(&sb, &M.config, ROWS) == TN_OK;
    TEST_ASSERT(ok, "reference state");
    /* Step 1: slot 0 prefills 4 tokens, slot 1 two (last rows want logits).
     * Step 2: one decode row each. */
    static const int t1[ROWS] = { 1, 504, 3458, 314, 260, 3575 }, p1[ROWS] = { 0, 1, 2, 3, 0, 1 },
                     s1[ROWS] = { 0, 0, 0, 0, 1, 1 };
    static const unsigned char w1[ROWS] = { 0, 0, 0, 1, 0, 1 };
    static const int t2[2] = { 282, 4649 }, p2[2] = { 4, 2 }, s2[2] = { 0, 1 };
    for (int step = 0; ok && step < 2; step++) {
        int n = step ? 2 : ROWS;
        const int *tk = step ? t2 : t1, *ps = step ? p2 : p1, *sl = step ? s2 : s1;
        const unsigned char *wt = step ? NULL : w1;
        int n_want = step ? 2 : 2;
        RunState *st[ROWS];
        for (int r = 0; r < n; r++) st[r] = &ref[sl[r]];
        TEST_ASSERT(transformer_forward_multi_ex(tk, ps, st, n, wt, &M.config, &M.weights, &sb,
                                                 &M.moe_config, tp, want_l) == TN_OK, "reference step");
        DvStep s = { n, tk, NULL, ps, sl, wt, NULL, NULL, NULL, NULL };
        int fd = 0;
        TEST_ASSERT(ops->begin(p, &s, &fd) == 0 && fd == -1, "CPU step runs synchronously");
        float *got = ops->end(p);
        TEST_ASSERT(got && memcmp(got, want_l, (size_t)n_want * V * sizeof(float)) == 0,
                    "whole-model CPU part: same bits as transformer_forward_multi_ex");
    }
    unsigned long long busy = 0, steps = 0;
    ops->busy(d, &busy, &steps);
    TEST_ASSERT(steps == 2 && busy > 0, "busy time and steps counted");
    spec_batch_scratch_free(&sb);
    run_state_free_model(&ref[0], &M.config, &M.moe_config);
    run_state_free_model(&ref[1], &M.config, &M.moe_config);
    free(want_l);
    ops->part_free(p);
    (ops->close)(d);
    cpu_backend_set_pool(NULL);
    loaded_model_free(&M);
    threadpool_destroy(tp);
}

#if !defined(_WIN32)
/* Writes one byte to the pipe *arg after 200 ms: a fence signalling late. */
static void *late_signal(void *arg) {
    struct timespec ts = { 0, 200 * 1000 * 1000 };
    nanosleep(&ts, NULL);
    char one = 1;
    if (write(*(int *)arg, &one, 1) != 1) perror("late_signal");
    return NULL;
}

/* A module of ABI 12 (before DvHost.wait_offload; davros-fakeabi12.so) hands
 * a step's completion out as a pollable fd, as the Vulkan and CUDA modules of
 * that ABI did: it loads, and a step through dv_part_begin, the engine's
 * call, comes back as that fd with no module wait, which the host waits on
 * and then collects. */
static void test_abi12_fd_step(void) {
    /* As the server (http_server.c): a write to a fence whose reader is
     * gone fails instead of ending the process. */
    signal(SIGPIPE, SIG_IGN);
    char err[512] = "";
    const DvBackendOps *ops = dv_backend_load("fakeabi12", err, sizeof(err));
    TEST_ASSERT(ops != NULL && ops->abi == 12, "an ABI 12 module loads");
    if (!ops) { printf("  ABI 12: %s\n", err); return; }
    DvDevice *d = ops->open(0, err, sizeof(err));
    DvPart *p = d ? ops->part_create(d, NULL, NULL, NULL, err, sizeof(err)) : NULL;
    int tok = 1, pos = 0, slot = 0;
    DvStep s = { 1, &tok, NULL, &pos, &slot, NULL, NULL, NULL, NULL, NULL };
    DvFence f;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    TEST_ASSERT(p && dv_part_begin(ops, p, &s, &f) == 0 && f.fd >= 0 && !f.fn,
                "its step's completion is an fd, not a module wait");
    TEST_ASSERT(dv_fence_wait_any(&f, 10000) == 0 && f.fd < 0, "the host waits on the fd");
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double ms = (double)(t1.tv_sec - t0.tv_sec) * 1e3 + (double)(t1.tv_nsec - t0.tv_nsec) / 1e6;
    TEST_ASSERT(ms >= 40.0, "until the module signals it (50 ms after begin)");
    TEST_ASSERT(p && ops->end(p) != NULL, "then collects the step");
    if (p) ops->part_free(p);
    if (d) (ops->close)(d);
}

/* dv_fence_wait_ms: a limit shorter than the step gives up (-1), and no
 * limit (-1) waits for the signal, as the batch core's wait on an earlier
 * GPU part needs. */
static void test_fence_wait(void) {
    int fds[2];
    TEST_ASSERT(pipe(fds) == 0, "fence: a pipe");
    TEST_ASSERT(dv_fence_wait_ms(fds[0], 20) == -1, "a fence that has not signalled times out at the limit");
    close(fds[1]);
    TEST_ASSERT(pipe(fds) == 0, "fence: a second pipe");
    pthread_t t;
    TEST_ASSERT(pthread_create(&t, NULL, late_signal, &fds[1]) == 0, "fence: the signalling thread");
    TEST_ASSERT(dv_fence_wait_ms(fds[0], -1) == 0, "with no limit the wait lasts until the fence signals");
    pthread_join(t, NULL);
    close(fds[1]);
}
#endif

/* DvHost.run_par (ABI 22, row 5-186): n calls run at once, each item exactly
 * once, on n different threads where the host has n CPUs; a call made while
 * one runs, and n outside 1 .. DV_TP_MAX, run nothing and return -1. At
 * once means every item waits, up to 10 s, until all n have begun: items run
 * one after another would each see fewer begun than n and give up. On a
 * loaded host a thread may start late, but within that time, where the old
 * bound (4 x 30 ms sleeps within 60 ms) failed at load 16. */
typedef struct {
    atomic_int ran[DV_TP_MAX];
    pthread_t  who[DV_TP_MAX];
    atomic_int nested_rc;
    atomic_int begun;     /* items begun */
    int        n;
    atomic_int met;       /* items that saw all n begun */
} ParProbe;

static void par_item(void *arg, int i) {
    ParProbe *pp = (ParProbe *)arg;
    atomic_fetch_add(&pp->ran[i], 1);
    pp->who[i] = pthread_self();
    if (i == 0) atomic_store(&pp->nested_rc, dv_backend_host()->run_par(par_item, pp, 1));
    atomic_fetch_add(&pp->begun, 1);
    const int64_t give_up = xtc_clock_mono() + 10LL * 1000 * 1000 * 1000;
    while (atomic_load(&pp->begun) < pp->n && xtc_clock_mono() < give_up)
        (void)xtc_thrd_sleep_ns(1000LL * 1000);
    if (atomic_load(&pp->begun) >= pp->n) atomic_fetch_add(&pp->met, 1);
}

static void test_run_par(void) {
    const DvHost *h = dv_backend_host();
    TEST_ASSERT(h->abi >= DV_ABI_RUN_PAR && h->run_par, "the host offers run_par");
    if (!h->run_par) return;
    const int n = 4;
    ParProbe pp;
    memset(&pp, 0, sizeof(pp));
    atomic_store(&pp.nested_rc, 7);
    /* Fewer CPUs than items: the pool has fewer threads, so the items do
     * not wait for each other (pp.n 0) and only their count is checked. */
    pp.n = xtc_ncpus() >= n ? n : 0;
    int64_t t0 = xtc_clock_mono();
    int rc = h->run_par(par_item, &pp, n);
    double ms = (double)(xtc_clock_mono() - t0) / 1e6;
    int once = 1;
    for (int i = 0; i < n; i++) once &= atomic_load(&pp.ran[i]) == 1;
    TEST_ASSERT(rc == 0 && once, "run_par runs each item once");
    TEST_ASSERT(atomic_load(&pp.nested_rc) == -1, "a run_par while one runs is refused");
    if (pp.n) {
        int distinct = 1;
        for (int i = 0; i < n; i++)
            for (int j = 0; j < i; j++) distinct &= !pthread_equal(pp.who[i], pp.who[j]);
        TEST_ASSERT(atomic_load(&pp.met) == n && distinct,
                    "the items run at once, each on its own thread");
        printf("  run_par: 4 items all begun in %.1f ms\n", ms);
    }
    TEST_ASSERT(h->run_par(par_item, &pp, 0) == -1 &&
                    h->run_par(par_item, &pp, DV_TP_MAX + 1) == -1,
                "run_par refuses an item count outside 1 .. DV_TP_MAX");
}

/* DvHost.device_cache_bytes (ABI 23, row 5-50): --device-cache-mb's
 * three states as a module reads them: unset 0 (the module's default),
 * N MiB as N << 20, and 0 (no cap) as UINT64_MAX. */
static void test_device_cache_bytes(void) {
    const DvHost *h = dv_backend_host();
    TEST_ASSERT(h->abi >= DV_ABI_DEVICE_CACHE &&
                h->size >= offsetof(DvHost, device_cache_bytes) + sizeof(h->device_cache_bytes) &&
                h->device_cache_bytes, "the host offers device_cache_bytes");
    if (!h->device_cache_bytes) return;
    TEST_ASSERT(h->device_cache_bytes() == 0, "unset: the module's default");
    dv_backend_set_device_cache_mb(5);
    TEST_ASSERT(h->device_cache_bytes() == 5ull << 20, "5 MiB");
    dv_backend_set_device_cache_mb(0);
    TEST_ASSERT(h->device_cache_bytes() == UINT64_MAX, "0: no cap");
    dv_backend_set_device_cache_mb(-1);
}

int main(int argc, char **argv) {
    (void)argc;
    tn_simd_init();
    test_loader();
#if !defined(_WIN32)
    test_fence_wait();
#endif
    test_run_par();
    test_device_cache_bytes();
    /* The fake modules: in $DAVROS_BACKEND_PATH (CMake), else beside this
     * binary (make). */
    char mods[4096];
    const char *env = getenv("DAVROS_BACKEND_PATH");
    const char *slash = strrchr(argv[0], '/');
    if (env && *env) snprintf(mods, sizeof(mods), "%s", env);
    else if (slash) snprintf(mods, sizeof(mods), "%.*s", (int)(slash - argv[0]), argv[0]);
    else snprintf(mods, sizeof(mods), ".");
    test_search(mods);
#if !defined(_WIN32)
    test_abi12_fd_step();
#endif
    test_cpu_whole_model();
    TEST_SUMMARY();
}
