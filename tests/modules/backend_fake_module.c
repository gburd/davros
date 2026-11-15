/*
 * tests/modules/backend_fake_module.c: a backend module built for another
 * ABI (2026-11-15). The build makes it build/tests/davros-fakeabi.so (next
 * to the test binaries); tests/test_backend_load.c checks that
 * dv_backend_load refuses it. Its ops claim DV_BACKEND_ABI + 1.
 */
#include "backend/backend.h"

static const DvBackendOps g_ops = { .size = sizeof(DvBackendOps), .abi = DV_BACKEND_ABI + 1, .name = "fakeabi" };

const DvBackendOps *davros_backend_entry(const DvHost *host, uint32_t abi);

const DvBackendOps *davros_backend_entry(const DvHost *host, uint32_t abi) {
    (void)host; (void)abi;
    return &g_ops;
}
