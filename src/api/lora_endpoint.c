/*
 * api/lora_endpoint.c — see api/lora_endpoint.h.
 */
#include "api/lora_endpoint.h"
#include "api/api_info.h"
#include "api/json_fields.h"
#include "api/json_write.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char *error_body(const char *msg, const char *type) {
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "{\"error\":{\"message\":");
    jb_str(&jb, msg);
    jb_raw(&jb, ",\"type\":");
    jb_str(&jb, type);
    jb_raw(&jb, "}}");
    return jb_finish(&jb);
}

static char *ok_body(const char *name) {
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "{\"id\":");
    jb_str(&jb, name);
    jb_raw(&jb, ",\"object\":\"lora\"}");
    return jb_finish(&jb);
}

int api_lora_resolve(ApiContext *ctx, const ChatRequest *req, const LoRAWeights **out,
                     const char **why) {
    *out = NULL;
    LoraRegistry *r = &ctx->loras;
    /* Step 1: an explicit "lora" must exist. */
    if (req->lora[0]) {
        *out = lora_registry_acquire(r, req->lora);
        if (*out) return 0;
        *why = "no LoRA adapter of that name is loaded (GET /v1/lora lists them)";
        return 404;
    }
    /* Step 2: "model": "<anything>:<name>" or "<name>". The served
     * model's own id is the base model (vLLM's rule), not the default. */
    const char *m = req->model;
    if (strcmp(m, api_model_id(ctx)) == 0) return 0;
    const char *colon = strrchr(m, ':');
    if (colon && colon[1]) *out = lora_registry_acquire(r, colon + 1);
    if (!*out && m[0]) *out = lora_registry_acquire(r, m);
    /* Step 3: any other "model" (clients send what they were configured
     * with) runs the default adapter, if any. */
    if (!*out) *out = lora_registry_acquire(r, NULL);
    return 0;
}

/* A file name --lora-dir may serve: no directory parts. */
static int bare_name(const char *f) {
    return f && f[0] && !strchr(f, '/') && !strchr(f, '\\') && strcmp(f, ".") != 0 &&
           strcmp(f, "..") != 0;
}

char *api_lora_load(ApiContext *ctx, const char *body, int *status) {
    const char *dir = ctx->server_config.lora_dir;
    if (!dir) {
        *status = 403;
        return error_body("loading adapters at run time needs --lora-dir", "permission_error");
    }
    char *name = json_field_string(body, "name");
    char *file = json_field_string(body, "path");
    int replace = 0;
    (void)json_field_bool(body, "replace", &replace);
    char *out = NULL;
    if (!name || !bare_name(file)) {
        *status = 400;
        out = error_body("expected {\"name\": \"...\", \"path\": \"<file in --lora-dir>\"}",
                         "invalid_request_error");
    } else {
        char path[4096], why[160];
        snprintf(path, sizeof(path), "%s/%s", dir, file);
        int rc = lora_registry_load(&ctx->loras, name, path, replace ? LORA_REG_REPLACE : 0, why,
                                    sizeof(why));
        *status = rc == 0 ? 200 : rc == -3 || rc == -4 || rc == -5 ? 409 : rc == -6 ? 404
                : rc == -7 ? 500 : 400;
        out = rc == 0 ? ok_body(name) : error_body(why, "invalid_request_error");
    }
    free(name);
    free(file);
    return out;
}

char *api_lora_unload(ApiContext *ctx, const char *body, int *status) {
    char *name = json_field_string(body, "name");
    char *out;
    int rc = name ? lora_registry_unload(&ctx->loras, name) : 0;
    if (!name) {
        *status = 400;
        out = error_body("expected {\"name\": \"...\"}", "invalid_request_error");
    } else if (rc == -2) {
        *status = 409;
        out = error_body("adapters loaded at startup (--lora) stay loaded", "invalid_request_error");
    } else if (rc != 0) {
        *status = 404;
        out = error_body("no LoRA adapter of that name is loaded", "not_found_error");
    } else {
        *status = 200;
        out = ok_body(name);
    }
    free(name);
    return out;
}

char *api_lora_list(ApiContext *ctx) {
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "{\"object\":\"list\",\"data\":[");
    char name[LORA_NAME_MAX], sha[65];
    int def = 0;
    for (int i = 0; lora_registry_name(&ctx->loras, i, name, sizeof(name), &def, sha) == 0; i++) {
        if (i) jb_raw(&jb, ",");
        jb_raw(&jb, "{\"id\":");
        jb_str(&jb, name);
        jb_raw(&jb, ",\"object\":\"lora\",\"default\":");
        jb_bool(&jb, def);
        jb_raw(&jb, ",\"sha256\":");
        jb_str(&jb, sha);
        jb_raw(&jb, "}");
    }
    jb_raw(&jb, "]}");
    return jb_finish(&jb);
}
