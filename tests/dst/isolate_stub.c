/*
 * tests/dst/isolate_stub.c: backend/isolate.h for the deterministic
 * simulation (make check-dst), linked in place of src/backend/isolate.c.
 *
 * isolate.c is built against libxtc's real headers and spawns a real child
 * process, which the simulation cannot run, so the DST leaves its object
 * out. Two objects the DST keeps call into it: api_info.o (/v1/config's
 * isolate_engine figures) and device_setup.o (--isolate-engine's start and
 * stop). The simulated engine never sets up a device, so these never run
 * an isolated device: start refuses and the figures are zero.
 */
#include "backend/isolate.h"

#include <stdio.h>

const DvBackendOps *dv_isolate_start(const char *name, const DvIsolateModel *m, char *err,
                                     size_t err_cap) {
    (void)name;
    (void)m;
    if (err && err_cap) snprintf(err, err_cap, "--isolate-engine is not part of the simulation");
    return NULL;
}

void dv_isolate_stop(void) {}

void dv_isolate_stats(int *restarts, int *down) {
    *restarts = 0;
    *down = 0;
}
