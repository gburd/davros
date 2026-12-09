/*
 * tests/modules/backend_fake_module.c: backend modules that a host must
 * refuse, and one it must load (2026-11-15). The build compiles this file
 * once per FAKE_KIND into build/tests/davros-fake<kind>.so (next to the
 * test binaries); tests/test_backend_load.c loads each:
 *   abi:  its ops claim DV_BACKEND_ABI + 1, and its entry checks nothing;
 *   size: built against a TransformerWeights with one more field;
 *   id:   built by another davros version;
 *   ok:   built with this tree (its ops are never called);
 *   old:  built for DV_BACKEND_ABI_MIN, the oldest ABI the host loads: a
 *         table that ends at same_kernel_rows and an entry that accepts
 *         only that ABI, as such a module's dv_host_refused did. Its
 *         device_driver and device_free slots hold ops past the table's
 *         size, which the host must not see;
 *   oldid: built for DV_BACKEND_ABI_MIN by another davros version: it
 *         refuses this host's ABI for the ABI, and the older ABI for the
 *         build, which is the reason the host must report;
 *   prev: built for DV_BACKEND_ABI - 1 with a table as long as this
 *         host's, as a module of an ABI whose successor grew only DvHost
 *         (ABI 10 against 11) has; its entry accepts the newer host;
 *   abi11: an ABI 11 module (DvHost.kv_type, a table that ends at
 *         prefill_end): its entry refuses a host without kv_type, and its
 *         part_fixed_bytes, tensor-parallel and host_ffn_supported slots
 *         hold ops past the table's size, which the host must not see;
 *   abi12: an ABI 12 module (a table that ends at tp_kv_bytes_per_pos,
 *         before DvHost.wait_offload): its host_ffn_supported slot holds
 *         an op past the table's size, and its begin hands its completion
 *         out as a pollable fd, as ABI 12's Vulkan and CUDA modules did (an
 *         eventfd their waiter thread wrote): a pipe a thread of the module
 *         writes 50 ms after begin;
 *   abi13: an ABI 13 module (the MoE split op, before DvHost.wait_offload):
 *         a full ABI 13 table, so wait_offload is not something it calls;
 *   abi16: an ABI 16 module (device_lost, before the KV ops and
 *         DvHostFfn's expert_get, expert_put and groups_rows): a table
 *         that ends at device_lost; the host must load it, with
 *         device_lost and without kv_io_info;
 *   abi17: an ABI 17 module (the KV ops, before DvHostFfn's three): a
 *         table that ends at kv_write; the host must load it, with
 *         kv_io_info and without enc_scratch_bytes;
 *   abi18: an ABI 18 module (DvHostFfn's three, before enc_scratch_bytes):
 *         the same table as 17's; the host must load it without
 *         enc_scratch_bytes, which --placement auto then skips.
 *   abi19: an ABI 19 module (enc_scratch_bytes, before DvPartSpec.attention
 *         and step_failed): a table that ends at enc_scratch_bytes; the
 *         host must load it with enc_scratch_bytes and without step_failed,
 *         and give its parts head attention at create (dv_spec_attention).
 * The ok module's table is this ABI's.
 * The size, id and ok modules check the host the way a real module does
 * (dv_host_refused).
 */
#include "backend/backend.h"

/* -DFAKE_KIND=FAKE_<kind> */
#define FAKE_abi  1
#define FAKE_size 2
#define FAKE_id   3
#define FAKE_ok   4
#define FAKE_old  5
#define FAKE_oldid 6
#define FAKE_prev 7
#define FAKE_abi11 8
#define FAKE_abi12 9
#define FAKE_abi13 10
#define FAKE_abi16 11
#define FAKE_abi17 12
#define FAKE_abi18 13
#define FAKE_abi19 14

#if FAKE_KIND == FAKE_abi
static const DvBackendOps g_ops = { .size = sizeof(DvBackendOps), .abi = DV_BACKEND_ABI + 1, .name = "fakeabi" };
#elif FAKE_KIND == FAKE_old || FAKE_KIND == FAKE_oldid
static void past_table(const DvDevice *d, char *buf, size_t cap) {
    (void)d;
    snprintf(buf, cap, "read past the table");
}
static size_t past_table_free(const DvDevice *d) { (void)d; return 12345; }
static const DvBackendOps g_ops = { .size = (uint32_t)DV_BACKEND_OPS_MIN_SIZE, .abi = DV_BACKEND_ABI_MIN,
                                    .name = "fakeold", .device_driver = past_table,
                                    .device_free = past_table_free };
#elif FAKE_KIND == FAKE_prev
static const DvBackendOps g_ops = { .size = sizeof(DvBackendOps), .abi = DV_BACKEND_ABI - 1,
                                    .name = "fakeprev" };
#elif FAKE_KIND == FAKE_abi11
static size_t past_fixed(const DvDevice *d, const Config *c, const TransformerWeights *w,
                         const DvPartSpec *s) {
    (void)d; (void)c; (void)w; (void)s;
    return 12345;
}
static const char *past_tp(const Config *c, const TransformerWeights *w, const MoEConfig *mc,
                           int n) {
    (void)c; (void)w; (void)mc; (void)n;
    return NULL;
}
static DvPart *past_tp_create(DvDevice *const *d, int n, const Config *c,
                              const TransformerWeights *w, const DvPartSpec *s, char *err,
                              size_t cap) {
    (void)d; (void)n; (void)c; (void)w; (void)s; (void)err; (void)cap;
    return NULL;
}
static const char *past_host_ffn(const DvDevice *d, const Config *c, const TransformerWeights *w,
                                 const MoEConfig *mc) {
    (void)d; (void)c; (void)w; (void)mc;
    return NULL;
}
static const DvBackendOps g_ops = {
    .size = (uint32_t)offsetof(DvBackendOps, part_fixed_bytes), .abi = 11, .name = "fakeabi11",
    .part_fixed_bytes = past_fixed, .tp_supported = past_tp, .part_create_tp = past_tp_create,
    .host_ffn_supported = past_host_ffn,
};
#elif FAKE_KIND == FAKE_abi12
#if !defined(_WIN32)
#include <pthread.h>
#include <time.h>
#include <unistd.h>
#endif
static int g_dev, g_part;   /* one device, one part: any address will do */
static DvDevice *a12_open(int index, char *err, size_t cap) {
    (void)index; (void)err; (void)cap;
    return (DvDevice *)(void *)&g_dev;
}
static void a12_close(DvDevice *d) { (void)d; }
static DvPart *a12_part_create(DvDevice *d, const Config *c, const TransformerWeights *w,
                               const DvPartSpec *s, char *err, size_t cap) {
    (void)d; (void)c; (void)w; (void)s; (void)err; (void)cap;
    return (DvPart *)(void *)&g_part;
}
static void a12_part_free(DvPart *p) { (void)p; }
static float g_out[4] = { 1, 2, 3, 4 };
static int g_pending;
#if !defined(_WIN32)
static void *a12_signal(void *arg) {
    struct timespec ts = { 0, 50 * 1000 * 1000 };
    nanosleep(&ts, NULL);
    char one = 1;
    if (write((int)(intptr_t)arg, &one, 1) != 1) { /* the reader is gone */ }
    close((int)(intptr_t)arg);
    return NULL;
}
static int a12_begin(DvPart *p, const DvStep *s, int *fence_fd) {
    (void)p; (void)s;
    int fds[2];
    pthread_t t;
    *fence_fd = -1;
    if (pipe(fds) != 0) return -1;
    if (pthread_create(&t, NULL, a12_signal, (void *)(intptr_t)fds[1]) != 0) {
        close(fds[0]);
        close(fds[1]);
        return -1;
    }
    pthread_detach(t);
    g_pending = 1;
    *fence_fd = fds[0];
    return 0;
}
#else
/* No pipe fence on Windows: test_abi12_fd_step, the one test that steps
 * this module, is POSIX only; the loader checks need no step. */
static int a12_begin(DvPart *p, const DvStep *s, int *fence_fd) {
    (void)p; (void)s;
    *fence_fd = -1;
    return -1;
}
#endif
static float *a12_end(DvPart *p) {
    (void)p;
    int was = g_pending;
    g_pending = 0;
    return was ? g_out : NULL;
}
static size_t past_kv(const Config *c, const MoEConfig *mc, int l0, int l1, int r, int n) {
    (void)c; (void)mc; (void)l0; (void)l1; (void)r; (void)n;
    return 1;
}
static const char *past_host_ffn(const DvDevice *d, const Config *c, const TransformerWeights *w,
                                 const MoEConfig *mc) {
    (void)d; (void)c; (void)w; (void)mc;
    return NULL;
}
static const DvBackendOps g_ops = {
    .size = (uint32_t)offsetof(DvBackendOps, host_ffn_supported), .abi = 12, .name = "fakeabi12",
    .open = a12_open, .close = a12_close, .part_create = a12_part_create,
    .part_free = a12_part_free, .begin = a12_begin, .end = a12_end,
    .tp_kv_bytes_per_pos = past_kv, .host_ffn_supported = past_host_ffn,
};
#elif FAKE_KIND == FAKE_abi13
static const char *a13_host_ffn(const DvDevice *d, const Config *c, const TransformerWeights *w,
                                const MoEConfig *mc) {
    (void)d; (void)c; (void)w; (void)mc;
    return "fake13";
}
static const DvBackendOps g_ops = { .size = sizeof(DvBackendOps), .abi = 13, .name = "fakeabi13",
                                    .host_ffn_supported = a13_host_ffn };
#elif FAKE_KIND == FAKE_abi16
static int a16_lost(const DvPart *p) {
    (void)p;
    return 1;
}
static const DvBackendOps g_ops = {
    .size = (uint32_t)(offsetof(DvBackendOps, device_lost) + sizeof(void (*)(void))), .abi = 16,
    .name = "fakeabi16", .device_lost = a16_lost
};
#elif FAKE_KIND == FAKE_abi17 || FAKE_KIND == FAKE_abi18
static int a17_kv_info(const DvPart *p, DvKvIo *info) {
    (void)p;
    (void)info;
    return 0;
}
static size_t past_enc_scratch(const DvEnc *e, int n) {
    (void)e;
    (void)n;
    return 1;
}
#if FAKE_KIND == FAKE_abi17
#define FAKE_ABI_N 17
#define FAKE_NAME "fakeabi17"
#else
#define FAKE_ABI_N 18
#define FAKE_NAME "fakeabi18"
#endif
/* enc_scratch_bytes sits past the table's size: the host must not see it. */
static const DvBackendOps g_ops = {
    .size = (uint32_t)(offsetof(DvBackendOps, kv_write) + sizeof(void (*)(void))),
    .abi = FAKE_ABI_N, .name = FAKE_NAME, .kv_io_info = a17_kv_info,
    .enc_scratch_bytes = past_enc_scratch
};
#elif FAKE_KIND == FAKE_abi19
static size_t a19_enc_scratch(const DvEnc *e, int n) {
    (void)e;
    (void)n;
    return 1;
}
static int past_step_failed(DvPart *p) {
    (void)p;
    return 1;
}
/* step_failed sits past the table's size: the host must not see it. */
static const DvBackendOps g_ops = {
    .size = (uint32_t)(offsetof(DvBackendOps, enc_scratch_bytes) + sizeof(void (*)(void))),
    .abi = 19, .name = "fakeabi19", .enc_scratch_bytes = a19_enc_scratch,
    .step_failed = past_step_failed
};
#else
static const char *ok_host_ffn(const DvDevice *d, const Config *c, const TransformerWeights *w,
                               const MoEConfig *mc) {
    (void)d; (void)c; (void)w; (void)mc;
    return "fake";
}
static const DvBackendOps g_ops = { .size = sizeof(DvBackendOps), .abi = DV_BACKEND_ABI,
                                    .name = "fake", .host_ffn_supported = ok_host_ffn };
#endif

/* A TransformerWeights with a field added after the host was built. */
struct GrownWeights {
    TransformerWeights w;
    int                added;
};

#if defined(_WIN32)
__declspec(dllexport)
#endif
const DvBackendOps *davros_backend_entry(const DvHost *host, uint32_t abi, char *err, size_t err_cap);

#if defined(_WIN32)
__declspec(dllexport)
#endif
const DvBackendOps *davros_backend_entry(const DvHost *host, uint32_t abi, char *err, size_t err_cap) {
    DvBuild mine = DV_BUILD_THIS;
#if FAKE_KIND == FAKE_abi
    (void)host; (void)abi; (void)err; (void)err_cap; (void)mine;
    return &g_ops;
#elif FAKE_KIND == FAKE_old || FAKE_KIND == FAKE_oldid
    if (abi != DV_BACKEND_ABI_MIN || !host || host->abi != DV_BACKEND_ABI_MIN) {
        snprintf(err, err_cap, "built for backend ABI %d, this davros has %u", DV_BACKEND_ABI_MIN, (unsigned)abi);
        return NULL;
    }
#if FAKE_KIND == FAKE_oldid
    if (strcmp(host->build.id, "v0.0.1-other-build") != 0) {
        snprintf(err, err_cap, "built by davros v0.0.1-other-build, this is davros %s", host->build.id);
        return NULL;
    }
#endif
    (void)mine;
    return &g_ops;
#elif FAKE_KIND == FAKE_prev
    /* That ABI's dv_host_refused: its own ABI or a newer host. */
    if (abi < DV_BACKEND_ABI - 1 || !host || host->abi < DV_BACKEND_ABI - 1) {
        snprintf(err, err_cap, "built for backend ABI %d, this davros has %u", DV_BACKEND_ABI - 1,
                 (unsigned)abi);
        return NULL;
    }
    (void)mine;
    return &g_ops;
#elif FAKE_KIND == FAKE_abi12
    /* ABI 12's dv_host_refused: its own ABI or a newer host. */
    if (abi < 12 || !host || host->abi < 12) {
        snprintf(err, err_cap, "built for backend ABI 12, this davros has %u", (unsigned)abi);
        return NULL;
    }
    (void)mine;
    return &g_ops;
#elif FAKE_KIND == FAKE_abi13
    /* ABI 13's dv_host_refused: its own ABI or a newer host. */
    if (abi < 13 || !host || host->abi < 13) {
        snprintf(err, err_cap, "built for backend ABI 13, this davros has %u", (unsigned)abi);
        return NULL;
    }
    (void)mine;
    return &g_ops;
#elif FAKE_KIND == FAKE_abi16
    /* ABI 16's dv_host_refused: its own ABI or a newer host. */
    if (abi < 16 || !host || host->abi < 16) {
        snprintf(err, err_cap, "built for backend ABI 16, this davros has %u", (unsigned)abi);
        return NULL;
    }
    (void)mine;
    return &g_ops;
#elif FAKE_KIND == FAKE_abi17
    /* ABI 17's dv_host_refused: its own ABI or a newer host. */
    if (abi < 17 || !host || host->abi < 17) {
        snprintf(err, err_cap, "built for backend ABI 17, this davros has %u", (unsigned)abi);
        return NULL;
    }
    (void)mine;
    return &g_ops;
#elif FAKE_KIND == FAKE_abi18
    /* ABI 18's dv_host_refused: its own ABI or a newer host. */
    if (abi < 18 || !host || host->abi < 18) {
        snprintf(err, err_cap, "built for backend ABI 18, this davros has %u", (unsigned)abi);
        return NULL;
    }
    (void)mine;
    return &g_ops;
#elif FAKE_KIND == FAKE_abi19
    /* ABI 19's dv_host_refused: its own ABI or a newer host. */
    if (abi < 19 || !host || host->abi < 19) {
        snprintf(err, err_cap, "built for backend ABI 19, this davros has %u", (unsigned)abi);
        return NULL;
    }
    (void)mine;
    return &g_ops;
#elif FAKE_KIND == FAKE_abi11
    /* ABI 11's dv_host_refused, and the field it was built for. */
    if (abi < 11 || !host || host->abi < 11 || !host->kv_type) {
        snprintf(err, err_cap, "built for backend ABI 11, this davros has %u", (unsigned)abi);
        return NULL;
    }
    (void)mine;
    return &g_ops;
#else
#if FAKE_KIND == FAKE_size
    mine.weights_size = (uint32_t)sizeof(struct GrownWeights);
#elif FAKE_KIND == FAKE_id
    mine.id = "v0.0.1-other-build";
#endif
    return dv_host_refused(host, abi, &mine, err, err_cap) ? NULL : &g_ops;
#endif
}
