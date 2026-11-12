#ifndef TN_UPDATE_ENDPOINT_H
#define TN_UPDATE_ENDPOINT_H

/*
 * update_endpoint.h — Phase 38: JSON for GET /v1/update and
 * POST /v1/update/check, rendered from the state the server's "update"
 * xtc_svr answered with (update/update_svr.h). Never touches the engine.
 */

#include "update/update_check.h"

/* opts NULL = no settings known; checking = a check is running. Heap string. */
char *api_update_render(const UpdateInfo *info, const UpdateOptions *opts, int checking);

#endif /* TN_UPDATE_ENDPOINT_H */
