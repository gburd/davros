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
 *   abi12: an ABI 12 module (a table that ends at tp_kv_bytes_per_pos):
 *         its host_ffn_supported slot holds an op past the table's size.
 * The ok module's table is this ABI's (13), with host_ffn_supported.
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
#elif FAKE_KIND == FAKE_abi12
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
    .tp_kv_bytes_per_pos = past_kv, .host_ffn_supported = past_host_ffn,
};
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
    /* ABI 12's dv_host_refused. */
    if (abi < 12 || !host || host->abi < 12) {
        snprintf(err, err_cap, "built for backend ABI 12, this davros has %u", (unsigned)abi);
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
