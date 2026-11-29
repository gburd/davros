/*
 * Phase 22 — src/api/server_config.c
 * See include/api/server_config.h for responsibility.
 */

#include "api/server_config.h"
#include "reasoning/best_of.h"
#include <stdlib.h>
#include <string.h>

void server_config_init(ServerConfig *sc) {
    if (!sc) return;
    memset(sc, 0, sizeof(*sc));
    sc->web_ui = WEBUI_MODE_AUTO;
    gen_params_default(&sc->gen_defaults);
    sc->max_tokens_limit = 0; /* 0 = no cap beyond the model context */
    sc->prompt_cache = 1;     /* reuse shared prompt prefixes by default */
    sc->prompt_cache_mb = 0;  /* main.c sets the CLI value (default 256) */
    sc->prompt_cache_min_tokens = 32;
    sc->chat_format = -1;
    sc->allow_request_template = 1;
    sc->mcts_max = 64;
    mcts_options_defaults(&sc->mcts);
    sc->best_of = 1;
    sc->queue_size = 0;
    sc->queue_timeout_s = 120;
    sc->client_timeout_s = DAVROS_CLIENT_TIMEOUT_DEFAULT;
    sc->max_connections = DAVROS_MAX_CONNECTIONS_DEFAULT;
    sc->keepalive_timeout_s = DAVROS_KEEPALIVE_TIMEOUT_DEFAULT;
    sc->keepalive_requests = DAVROS_KEEPALIVE_REQUESTS_DEFAULT;
    sc->step_timeout_s = DAVROS_STEP_TIMEOUT_DEFAULT;
    sc->encoder_max_tokens = DAVROS_ENCODER_MAX_TOKENS_DEFAULT;
    sc->parallel = 1;
    sc->parallel_batch = DAVROS_PARALLEL_BATCH_DEFAULT;
    sc->best_of_max = BEST_OF_MAX_DEFAULT;
    sc->max_n = CHAT_MAX_N_DEFAULT;
    sc->reasoning_format = REASONING_FORMAT_DEEPSEEK;
    sc->reasoning_budget = -1;
    sc->grammar_memory_mb = DAVROS_GRAMMAR_MEMORY_MB_DEFAULT;
}

int server_config_add_cors_origin(ServerConfig *sc, const char *origin) {
    if (!sc || !origin) return -1;
    if (sc->cors.num_origins >= SERVER_CORS_MAX_ORIGINS) return -1;
    char *copy = strdup(origin);
    if (!copy) return -1;
    sc->cors.origins[sc->cors.num_origins++] = copy;
    return 0;
}

void server_config_free(ServerConfig *sc) {
    if (!sc) return;
    for (int i = 0; i < sc->cors.num_origins; i++) {
        free(sc->cors.origins[i]);
        sc->cors.origins[i] = NULL;
    }
    sc->cors.num_origins = 0;
    free(sc->auth.api_key);
    sc->auth.api_key = NULL;
    free(sc->static_dir);
    sc->static_dir = NULL;
    free(sc->tls_cert);
    sc->tls_cert = NULL;
    free(sc->host);
    sc->host = NULL;
    free(sc->tls_key);
    sc->tls_key = NULL;
    free(sc->lora_dir);
    sc->lora_dir = NULL;
    free(sc->vision_path);
    sc->vision_path = NULL;
    free(sc->proj_path);
    sc->proj_path = NULL;
    free(sc->model_id);
    sc->model_id = NULL;
    free(sc->ui_title);
    sc->ui_title = NULL;
}
