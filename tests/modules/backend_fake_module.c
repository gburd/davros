/*
 * tests/modules/backend_fake_module.c: backend modules that a host must
 * refuse, and one it must load (2026-11-15). The build compiles this file
 * once per FAKE_KIND into build/tests/davros-fake<kind>.so (next to the
 * test binaries); tests/test_backend_load.c loads each:
 *   abi:  its ops claim DV_BACKEND_ABI + 1, and its entry checks nothing;
 *   size: built against a TransformerWeights with one more field;
 *   id:   built by another davros version;
 *   ok:   built with this tree (its ops are never called).
 * The size, id and ok modules check the host the way a real module does
 * (dv_host_refused).
 */
#include "backend/backend.h"

/* -DFAKE_KIND=FAKE_<kind> */
#define FAKE_abi  1
#define FAKE_size 2
#define FAKE_id   3
#define FAKE_ok   4

#if FAKE_KIND == FAKE_abi
static const DvBackendOps g_ops = { .size = sizeof(DvBackendOps), .abi = DV_BACKEND_ABI + 1, .name = "fakeabi" };
#else
static const DvBackendOps g_ops = { .size = sizeof(DvBackendOps), .abi = DV_BACKEND_ABI, .name = "fake" };
#endif

/* A TransformerWeights with a field added after the host was built. */
struct GrownWeights {
    TransformerWeights w;
    int                added;
};

const DvBackendOps *davros_backend_entry(const DvHost *host, uint32_t abi, char *err, size_t err_cap);

const DvBackendOps *davros_backend_entry(const DvHost *host, uint32_t abi, char *err, size_t err_cap) {
    DvBuild mine = DV_BUILD_THIS;
#if FAKE_KIND == FAKE_abi
    (void)host; (void)abi; (void)err; (void)err_cap; (void)mine;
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
