/* Phase 18 (speculative decoding) Stage 4: CLI-arg coverage for the new
 * --draft-model / --spec-length flags. No prior test_args.c existed for
 * parse_args() at all -- scoped here to the new flags this stage adds,
 * matching the plan's Stage 4 verification requirement, not a general
 * CLI-arg test sweep (a real but separate coverage gap, out of scope here). */
#include "test_harness.h"
#include "cli/args.h"
#include "api/server_config.h"
#include "engine/batch_core.h"
#include "core/log.h"
#include <string.h>

/* --max-n: default, a value, and the 1..CHAT_MAX_N range. */
static void test_max_n(void) {
    char *a0[] = {"prog", "--model", "m.gguf"};
    char *a1[] = {"prog", "--model", "m.gguf", "--max-n", "16"};
    char *a2[] = {"prog", "--model", "m.gguf", "--max-n", "0"};
    char *a3[] = {"prog", "--model", "m.gguf", "--max-n", "65"};
    CliArgs args;
    TEST_ASSERT(parse_args(&args, 3, a0) == TN_OK && args.max_n == CHAT_MAX_N_DEFAULT, "--max-n default");
    TEST_ASSERT(parse_args(&args, 5, a1) == TN_OK && args.max_n == 16, "--max-n 16");
    TEST_ASSERT_EQ(parse_args(&args, 5, a2), TN_ERR_INVALID_CONFIG, "--max-n 0 is rejected");
    TEST_ASSERT_EQ(parse_args(&args, 5, a3), TN_ERR_INVALID_CONFIG, "--max-n 65 is rejected");
}

/* --encoder-max-tokens: default 8192, 0 (no limit), and negatives refused. */
static void test_encoder_max_tokens(void) {
    char *a0[] = {"prog", "--model", "m.gguf"};
    char *a1[] = {"prog", "--model", "m.gguf", "--encoder-max-tokens", "0"};
    char *a2[] = {"prog", "--model", "m.gguf", "--encoder-max-tokens", "-1"};
    CliArgs args;
    TEST_ASSERT(parse_args(&args, 3, a0) == TN_OK && args.encoder_max_tokens == DAVROS_ENCODER_MAX_TOKENS_DEFAULT,
                "--encoder-max-tokens default");
    TEST_ASSERT(parse_args(&args, 5, a1) == TN_OK && args.encoder_max_tokens == 0, "--encoder-max-tokens 0");
    TEST_ASSERT_EQ(parse_args(&args, 5, a2), TN_ERR_INVALID_CONFIG, "--encoder-max-tokens -1 is rejected");
}

/* Multi-model serving: --serve-model wants name=path; --keep-alive and
 * --models-memory-mb take whole numbers >= 0. */
static void test_served_models(void) {
    char *a0[] = {"prog", "--model", "m.gguf"};
    char *a1[] = {"prog", "--model", "m.gguf", "--serve-model", "q=q.gguf", "--serve-model", "s=s.gguf",
                  "--models-dir", "/m", "--keep-alive", "0", "--models-memory-mb", "512"};
    char *a2[] = {"prog", "--model", "m.gguf", "--serve-model", "q.gguf"};
    char *a3[] = {"prog", "--model", "m.gguf", "--keep-alive", "-1"};
    CliArgs args;
    TEST_ASSERT(parse_args(&args, 3, a0) == TN_OK && args.num_serve_models == 0 && !args.models_dir &&
                args.keep_alive_s == DAVROS_KEEP_ALIVE_DEFAULT_S && args.models_memory_mb == 0,
                "served models: off by default, keep-alive 300 s");
    TEST_ASSERT(parse_args(&args, 13, a1) == TN_OK && args.num_serve_models == 2 &&
                strcmp(args.serve_model[1], "s=s.gguf") == 0 && strcmp(args.models_dir, "/m") == 0 &&
                args.keep_alive_s == 0 && args.models_memory_mb == 512, "--serve-model x2, --models-dir, ...");
    TEST_ASSERT_EQ(parse_args(&args, 5, a2), TN_ERR_INVALID_CONFIG, "--serve-model without a name is rejected");
    TEST_ASSERT_EQ(parse_args(&args, 5, a3), TN_ERR_INVALID_CONFIG, "--keep-alive -1 is rejected");
}

/* ROADMAP 3.6 (2026-11-17): --max-batched-tokens is --parallel-batch's
 * vLLM name; --max-seqs caps the sequences per batched pass. */
static void test_max_batched_tokens_and_max_seqs(void) {
    CliArgs args;
    char *a0[] = {"prog", "--model", "m.gguf"};
    char *a1[] = {"prog", "--model", "m.gguf", "--max-batched-tokens", "64", "--max-seqs", "4"};
    char *a2[] = {"prog", "--model", "m.gguf", "--max-batched-tokens", "0"};
    char *a3[] = {"prog", "--model", "m.gguf", "--max-seqs", "-1"};
    char *a4[] = {"prog", "--model", "m.gguf", "--server", "--device", "vulkan:1"};
    char *a5[] = {"prog", "--model", "m.gguf", "--server", "--device", "vulkan", "--max-batched-tokens", "64"};
    char *a6[] = {"prog", "--model", "m.gguf", "--device", "cpu"};
    char *aov[] = {"prog", "--model", "m.gguf", "--server", "--device", "openvino:NPU"};
    TEST_ASSERT(parse_args(&args, 3, a0) == TN_OK && args_batch_tokens(&args) == DAVROS_PARALLEL_BATCH_DEFAULT &&
                args.max_seqs == 0, "defaults: 128 tokens per pass, every sequence");
    TEST_ASSERT(parse_args(&args, 6, a4) == TN_OK && args_batch_tokens(&args) == DAVROS_PARALLEL_BATCH_GPU_DEFAULT,
                "a GPU device: 512 tokens per pass");
    TEST_ASSERT(parse_args(&args, 8, a5) == TN_OK && args_batch_tokens(&args) == 64,
                "an explicit --max-batched-tokens wins on a GPU");
    TEST_ASSERT(parse_args(&args, 5, a6) == TN_OK && args_batch_tokens(&args) == DAVROS_PARALLEL_BATCH_DEFAULT,
                "--device cpu: 128");
    TEST_ASSERT(parse_args(&args, 6, aov) == TN_OK &&
                args_batch_tokens(&args) == DAVROS_PARALLEL_BATCH_PREFILL_DEFAULT,
                "--device openvino: its 256-row prompt chunk, not the GPU's 512");
    TEST_ASSERT(parse_args(&args, 7, a1) == TN_OK && args.parallel_batch == 64 && args.max_seqs == 4,
                "--max-batched-tokens 64 --max-seqs 4");
    TEST_ASSERT_EQ(parse_args(&args, 5, a2), TN_ERR_INVALID_CONFIG, "--max-batched-tokens 0 is rejected");
    TEST_ASSERT_EQ(parse_args(&args, 5, a3), TN_ERR_INVALID_CONFIG, "--max-seqs -1 is rejected");
    /* --prefill-budget (row 3-52): 64 rows on the CPU, none with a GPU
     * device, an explicit value wins on either. */
    char *a12[] = {"prog", "--model", "m.gguf", "--server", "--device", "cuda",
                   "--prefill-budget", "96"};
    char *a13[] = {"prog", "--model", "m.gguf", "--prefill-budget", "-1"};
    TEST_ASSERT(parse_args(&args, 3, a0) == TN_OK &&
                args_prefill_budget(&args) == DAVROS_PREFILL_BUDGET_CPU_DEFAULT,
                "--prefill-budget: 64 on the CPU");
    TEST_ASSERT(parse_args(&args, 5, a6) == TN_OK &&
                args_prefill_budget(&args) == DAVROS_PREFILL_BUDGET_CPU_DEFAULT,
                "--device cpu: 64");
    TEST_ASSERT(parse_args(&args, 6, a4) == TN_OK && args_prefill_budget(&args) == 0,
                "--prefill-budget: none with a GPU device");
    TEST_ASSERT(parse_args(&args, 8, a12) == TN_OK && args_prefill_budget(&args) == 96,
                "an explicit --prefill-budget wins on a GPU");
    TEST_ASSERT_EQ(parse_args(&args, 5, a13), TN_ERR_INVALID_CONFIG,
                   "--prefill-budget -1 is rejected");
    /* --admission (ROADMAP 3.6): unset is -1 (estimate where the KV is
     * paged); estimate and reserve parse; anything else is refused. */
    char *a7[] = {"prog", "--model", "m.gguf", "--admission", "reserve"};
    char *a8[] = {"prog", "--model", "m.gguf", "--admission", "evict"};
    TEST_ASSERT(parse_args(&args, 3, a0) == TN_OK && args.admission == -1, "--admission unset");
    TEST_ASSERT(parse_args(&args, 5, a7) == TN_OK && args.admission == BATCH_CORE_ADMIT_RESERVE,
                "--admission reserve");
    TEST_ASSERT_EQ(parse_args(&args, 5, a8), TN_ERR_INVALID_CONFIG,
                   "--admission evict is rejected");
    /* --sliding-kv: reuse (0) by default; capacity; anything else is refused. */
    char *a14[] = {"prog", "--model", "m.gguf", "--sliding-kv", "capacity"};
    char *a15[] = {"prog", "--model", "m.gguf", "--sliding-kv", "window"};
    TEST_ASSERT(parse_args(&args, 3, a0) == TN_OK && args.sliding_kv == 0,
                "--sliding-kv reuse by default");
    TEST_ASSERT(parse_args(&args, 5, a14) == TN_OK && args.sliding_kv == 1,
                "--sliding-kv capacity");
    TEST_ASSERT_EQ(parse_args(&args, 5, a15), TN_ERR_INVALID_CONFIG,
                   "--sliding-kv window is rejected");
    /* --max-queued-tokens: 0 (off) by default, a count, not negative or text. */
    char *a9[] = {"prog", "--model", "m.gguf", "--max-queued-tokens", "4096"};
    char *a10[] = {"prog", "--model", "m.gguf", "--max-queued-tokens", "-1"};
    char *a11[] = {"prog", "--model", "m.gguf", "--max-queued-tokens", "4k"};
    TEST_ASSERT(parse_args(&args, 3, a0) == TN_OK && args.max_queued_tokens == 0,
                "--max-queued-tokens off by default");
    TEST_ASSERT(parse_args(&args, 5, a9) == TN_OK && args.max_queued_tokens == 4096,
                "--max-queued-tokens 4096");
    TEST_ASSERT_EQ(parse_args(&args, 5, a10), TN_ERR_INVALID_CONFIG, "--max-queued-tokens -1");
    TEST_ASSERT_EQ(parse_args(&args, 5, a11), TN_ERR_INVALID_CONFIG, "--max-queued-tokens 4k");
}

/* --prompt-cache-admit first|second: the block cache's eviction order. */
static void test_prompt_cache_admit(void) {
    CliArgs args;
    char *a0[] = {"prog", "--model", "m.gguf"};
    char *a1[] = {"prog", "--model", "m.gguf", "--prompt-cache-admit", "second"};
    char *a2[] = {"prog", "--model", "m.gguf", "--prompt-cache-admit", "third"};
    TEST_ASSERT(parse_args(&args, 3, a0) == TN_OK && !args.prompt_cache_admit_second,
                "default: first");
    TEST_ASSERT(parse_args(&args, 5, a1) == TN_OK && args.prompt_cache_admit_second, "second");
    TEST_ASSERT_EQ(parse_args(&args, 5, a2), TN_ERR_INVALID_CONFIG, "another mode is rejected");
}

/* --tls-session-tickets: a number of seconds; a typo is refused, never
 * read as 0 (off). */
static void test_tls_session_tickets(void) {
    CliArgs args;
    char *a1[] = {"prog", "--model", "m.gguf", "--tls-cert", "c.pem", "--tls-key", "k.pem",
                  "--tls-session-tickets", "3600"};
    char *a2[] = {"prog", "--model", "m.gguf", "--tls-cert", "c.pem", "--tls-key", "k.pem",
                  "--tls-session-tickets", "x"};
    char *a3[] = {"prog", "--model", "m.gguf", "--tls-cert", "c.pem", "--tls-key", "k.pem",
                  "--tls-session-tickets", "60s"};
    TEST_ASSERT(parse_args(&args, 9, a1) == TN_OK && args.tls_session_tickets == 3600, "3600");
    TEST_ASSERT_EQ(parse_args(&args, 9, a2), TN_ERR_INVALID_CONFIG, "a word is refused");
    TEST_ASSERT_EQ(parse_args(&args, 9, a3), TN_ERR_INVALID_CONFIG, "a unit suffix is refused");
}

/* --log-level: info by default, the four names, anything else refused. */
static void test_log_level(void) {
    CliArgs args;
    char *a0[] = {"prog", "--model", "m.gguf"};
    char *a1[] = {"prog", "--model", "m.gguf", "--log-level", "debug"};
    char *a2[] = {"prog", "--model", "m.gguf", "--log-level", "loud"};
    TEST_ASSERT(parse_args(&args, 3, a0) == TN_OK && args.log_level == XTC_LOG_INFO, "--log-level default info");
    TEST_ASSERT(parse_args(&args, 5, a1) == TN_OK && args.log_level == XTC_LOG_DEBUG, "--log-level debug");
    TEST_ASSERT_EQ(parse_args(&args, 5, a2), TN_ERR_INVALID_CONFIG, "--log-level loud is rejected");
}

static void test_draft_model_flag_sets_path(void) {
    char *argv[] = {"prog", "--model", "m.gguf", "--draft-model", "draft.gguf"};
    CliArgs args;
    TernaryError err = parse_args(&args, 5, argv);
    TEST_ASSERT_EQ(err, TN_OK, "parse succeeds with --draft-model");
    TEST_ASSERT(args.draft_model_path != NULL, "draft_model_path is set");
    TEST_ASSERT(strcmp(args.draft_model_path, "draft.gguf") == 0, "draft_model_path value matches");
}

static void test_repl_single_turn(void) {
    char *a0[] = {"prog", "--model", "m.gguf"};
    char *a1[] = {"prog", "--model", "m.gguf", "--repl-single-turn"};
    CliArgs args;
    TEST_ASSERT(parse_args(&args, 3, a0) == TN_OK && !args.repl_single_turn, "the REPL keeps one conversation");
    TEST_ASSERT(parse_args(&args, 4, a1) == TN_OK && args.repl_single_turn, "--repl-single-turn");
}

static void test_draft_model_defaults_to_null(void) {
    char *argv[] = {"prog", "--model", "m.gguf"};
    CliArgs args;
    TernaryError err = parse_args(&args, 3, argv);
    TEST_ASSERT_EQ(err, TN_OK, "parse succeeds without --draft-model");
    TEST_ASSERT(args.draft_model_path == NULL,
                "draft_model_path defaults to NULL -- speculative decoding is opt-in only");
}

static void test_spec_length_flag_sets_value(void) {
    char *argv[] = {"prog", "--model", "m.gguf", "--draft-model", "d.gguf", "--spec-length", "8"};
    CliArgs args;
    TernaryError err = parse_args(&args, 7, argv);
    TEST_ASSERT_EQ(err, TN_OK, "parse succeeds with --spec-length");
    TEST_ASSERT_EQ(args.spec_length, 8, "spec_length value matches");
}

/* ROADMAP 3.7: --spec-tokens is --spec-length; --spec ngram|off. */
static void test_spec_ngram_flags(void) {
    char *a1[] = {"prog", "--model", "m.gguf", "--spec", "ngram", "--spec-tokens", "3"};
    char *a2[] = {"prog", "--model", "m.gguf", "--spec", "lookup"};
    char *a3[] = {"prog", "--model", "m.gguf", "--spec-tokens", "65"};
    CliArgs args;
    TEST_ASSERT(parse_args(&args, 7, a1) == TN_OK && args.spec_ngram == 1 && args.spec_length == 3,
                "--spec ngram --spec-tokens 3");
    TEST_ASSERT_EQ(parse_args(&args, 5, a2), TN_ERR_INVALID_CONFIG, "--spec lookup is rejected");
    char *a4[] = {"prog", "--model", "m.gguf"};
    TEST_ASSERT(parse_args(&args, 3, a4) == TN_OK && args.spec_ngram == -1, "--spec defaults to auto");
    TEST_ASSERT_EQ(parse_args(&args, 5, a3), TN_ERR_INVALID_CONFIG, "--spec-tokens 65 is rejected");
}

static void test_spec_length_defaults_to_five(void) {
    char *argv[] = {"prog", "--model", "m.gguf"};
    CliArgs args;
    TernaryError err = parse_args(&args, 3, argv);
    TEST_ASSERT_EQ(err, TN_OK, "parse succeeds without --spec-length");
    TEST_ASSERT_EQ(args.spec_length, 5, "spec_length defaults to 5");
}

static void test_spec_length_zero_rejected(void) {
    char *argv[] = {"prog", "--model", "m.gguf", "--spec-length", "0"};
    CliArgs args;
    TernaryError err = parse_args(&args, 5, argv);
    TEST_ASSERT_EQ(err, TN_ERR_INVALID_CONFIG, "--spec-length 0 is rejected");
}

static void test_spec_length_negative_rejected(void) {
    char *argv[] = {"prog", "--model", "m.gguf", "--spec-length", "-3"};
    CliArgs args;
    TernaryError err = parse_args(&args, 5, argv);
    TEST_ASSERT_EQ(err, TN_ERR_INVALID_CONFIG, "--spec-length -3 is rejected");
}

static void test_spec_length_missing_value_rejected(void) {
    char *argv[] = {"prog", "--model", "m.gguf", "--spec-length"};
    CliArgs args;
    TernaryError err = parse_args(&args, 4, argv);
    TEST_ASSERT_EQ(err, TN_ERR_INVALID_CONFIG, "--spec-length with no value is rejected");
}

static void test_draft_model_missing_value_rejected(void) {
    char *argv[] = {"prog", "--model", "m.gguf", "--draft-model"};
    CliArgs args;
    TernaryError err = parse_args(&args, 4, argv);
    TEST_ASSERT_EQ(err, TN_ERR_INVALID_CONFIG, "--draft-model with no value is rejected");
}

/* --gpu-layers (2026-11-15): a count, all, or an error; unset by default,
 * which is not all: auto may split an unset model, never an explicit all. */
static void test_gpu_layers(void) {
    char *a1[] = {"prog", "--model", "m.gguf", "--gpu-layers", "12"};
    char *a2[] = {"prog", "--model", "m.gguf", "--gpu-layers", "all"};
    char *a3[] = {"prog", "--model", "m.gguf", "--gpu-layers", "12x"};
    char *a4[] = {"prog", "--model", "m.gguf"};
    CliArgs args;
    TEST_ASSERT(parse_args(&args, 5, a1) == TN_OK && args.gpu_layers == 12, "--gpu-layers 12");
    TEST_ASSERT(parse_args(&args, 5, a2) == TN_OK && args.gpu_layers == GPU_LAYERS_ALL, "--gpu-layers all");
    TEST_ASSERT(parse_args(&args, 5, a3) != TN_OK, "--gpu-layers 12x is refused");
    TEST_ASSERT(parse_args(&args, 3, a4) == TN_OK && args.gpu_layers == GPU_LAYERS_UNSET && args.device == NULL,
                "default: not given (not all), no device");
    TEST_ASSERT(GPU_LAYERS_UNSET != GPU_LAYERS_ALL && GPU_LAYERS_UNSET < 0 && GPU_LAYERS_ALL < 0,
                "unset and all are distinct, and neither is a layer count");
}

/* llama.cpp's spellings: --n-gpu-layers and -ngl take --gpu-layers'
 * values, and auto is "not given". */
static void test_n_gpu_layers(void) {
    char *a1[] = {"prog", "--model", "m.gguf", "--n-gpu-layers", "7"};
    char *a2[] = {"prog", "--model", "m.gguf", "-ngl", "all"};
    char *a3[] = {"prog", "--model", "m.gguf", "--gpu-layers", "12", "--n-gpu-layers", "auto"};
    CliArgs args;
    TEST_ASSERT(parse_args(&args, 5, a1) == TN_OK && args.gpu_layers == 7, "--n-gpu-layers 7");
    TEST_ASSERT(parse_args(&args, 5, a2) == TN_OK && args.gpu_layers == GPU_LAYERS_ALL, "-ngl all");
    TEST_ASSERT(parse_args(&args, 7, a3) == TN_OK && args.gpu_layers == GPU_LAYERS_UNSET,
                "auto after a count: not given (auto may split)");
}

/* --override-tensor / -ot: checked against --device at parse time. */
static void test_override_tensor(void) {
    char *ok[] = {"prog", "--model", "m.gguf", "--server", "--device", "vulkan", "-ot",
                  "blk\\.[0-9]\\.ffn_.*_exps=CPU", "--override-tensor", "attn=Vulkan0"};
    char *nodev[] = {"prog", "--model", "m.gguf", "--server", "-ot", "exps=CPU"};
    char *wrong[] = {"prog", "--model", "m.gguf", "--server", "--device", "vulkan", "-ot",
                     "exps=CUDA0"};
    char *bad[] = {"prog", "--model", "m.gguf", "--server", "--device", "cuda", "-ot",
                   "(exps=CPU"};
    char *noeq[] = {"prog", "--model", "m.gguf", "--server", "--device", "cuda", "-ot", "exps"};
    char *moe[] = {"prog", "--model", "m.gguf", "--server", "--device", "cuda", "-ot",
                   "exps=CPU", "--cpu-moe"};
    char *gl[] = {"prog", "--model", "m.gguf", "--server", "--device", "cuda:0", "-ot",
                  "exps=cuda:0", "-ngl", "99"};
    char *data[] = {"prog", "--model", "m.gguf", "--server", "--device", "vulkan", "-ot",
                    "exps=CPU", "--placement", "data"};
    char *lay[] = {"prog", "--model", "m.gguf", "--server", "--device", "vulkan", "-ot",
                   "exps=CPU", "--placement", "layers"};
    CliArgs args;
    TEST_ASSERT(parse_args(&args, 10, ok) == TN_OK && args.n_override_tensor == 2,
                "two overrides, CPU and the device by its llama.cpp name");
    TEST_ASSERT(parse_args(&args, 6, nodev) != TN_OK, "refused without a GPU --device");
    TEST_ASSERT(parse_args(&args, 8, wrong) != TN_OK, "refused: a target that is not the device");
    TEST_ASSERT(parse_args(&args, 8, bad) != TN_OK, "refused: a pattern that does not compile");
    TEST_ASSERT(parse_args(&args, 8, noeq) != TN_OK, "refused: no =TARGET");
    TEST_ASSERT(parse_args(&args, 9, moe) != TN_OK, "refused with --cpu-moe");
    TEST_ASSERT(parse_args(&args, 10, gl) == TN_OK && args.gpu_layers == 99,
                "-ngl 99 -ot (llama.cpp's recipe): the layer count is checked at load");
    TEST_ASSERT(parse_args(&args, 10, data) != TN_OK, "refused with --placement data");
    TEST_ASSERT(parse_args(&args, 10, lay) != TN_OK, "refused with --placement layers");
}

/* --moe-cache-mib N|auto: one CUDA or Vulkan --device; 0 is the default. */
static void test_moe_cache_mib(void) {
    char *a1[] = {"prog", "--model", "m.gguf", "--server", "--device", "vulkan", "--moe-cache-mib",
                  "2048"};
    char *a2[] = {"prog", "--model", "m.gguf", "--server", "--device", "vulkan", "--moe-cache-mib",
                  "auto"};
    char *a3[] = {"prog", "--model", "m.gguf", "--server", "--moe-cache-mib", "512"};
    char *a4[] = {"prog", "--model", "m.gguf", "--server", "--device", "vulkan", "--moe-cache-mib",
                  "-1"};
    char *a5[] = {"prog", "--model", "m.gguf"};
    char *a6[] = {"prog", "--model", "m.gguf", "--server", "--device", "cuda", "--moe-cache-mib",
                  "auto"};
    char *a7[] = {"prog", "--model", "m.gguf", "--server", "--device", "cuda:0,cuda:1",
                  "--moe-cache-mib", "auto"};
    CliArgs args;
    TEST_ASSERT(parse_args(&args, 8, a1) == TN_OK && args.moe_cache_mib == 2048, "2048 MiB");
    TEST_ASSERT(parse_args(&args, 8, a2) == TN_OK && args.moe_cache_mib == MOE_CACHE_AUTO, "auto");
    TEST_ASSERT(parse_args(&args, 6, a3) != TN_OK, "refused without a GPU --device");
    TEST_ASSERT(parse_args(&args, 8, a4) != TN_OK, "refused: a negative size");
    TEST_ASSERT(parse_args(&args, 3, a5) == TN_OK && args.moe_cache_mib == 0, "default: none");
    TEST_ASSERT(parse_args(&args, 8, a6) == TN_OK && args.moe_cache_mib == MOE_CACHE_AUTO,
                "CUDA (row 5-245)");
    TEST_ASSERT(parse_args(&args, 8, a7) != TN_OK, "refused with a device list");
}

/* A --device list and --gpu-layers counts per entry (ROADMAP 5.6). */
static void test_device_list(void) {
    char *a1[] = {"prog", "--model", "m.gguf", "--server", "--device", "vulkan:0,vulkan:1", "--gpu-layers", "20,10"};
    char *a2[] = {"prog", "--model", "m.gguf", "--server", "--device", "vulkan:0,cpu"};
    char *a3[] = {"prog", "--model", "m.gguf", "--server", "--device", "cuda:0,"};
    char *a4[] = {"prog", "--model", "m.gguf", "--server", "--device", "cpu,cuda:0,cuda:1,cuda:2,cuda:3"};
    char *a5[] = {"prog", "--model", "m.gguf", "--gpu-layers", "20,x"};
    char *a6[] = {"prog", "--model", "m.gguf", "--server", "--device", "vulkan:a"};
    char *a7[] = {"prog", "--model", "m.gguf", "--server", "--device", "hip:0,hip:1"};
    char *a8[] = {"prog", "--model", "m.gguf", "--server", "--device", "hip"};
    char *a9[] = {"prog", "--model", "m.gguf", "--server", "--device", "hipx:0"};
    CliArgs args;
    TEST_ASSERT(parse_args(&args, 8, a1) == TN_OK && strcmp(args.device, "vulkan:0,vulkan:1") == 0 &&
                args.gpu_layer_n == 2 && args.gpu_layer_list[0] == 20 && args.gpu_layer_list[1] == 10 &&
                args.gpu_layers == GPU_LAYERS_UNSET, "--device a,b --gpu-layers 20,10");
    TEST_ASSERT(parse_args(&args, 6, a2) != TN_OK, "cpu after a GPU in the list is refused");
    TEST_ASSERT(parse_args(&args, 6, a3) != TN_OK, "an empty entry is refused");
    TEST_ASSERT(parse_args(&args, 6, a4) == TN_OK, "cpu first, then four GPUs");
    TEST_ASSERT(parse_args(&args, 5, a5) != TN_OK, "--gpu-layers 20,x is refused");
    TEST_ASSERT(parse_args(&args, 6, a6) != TN_OK, "vulkan:a is refused");
    TEST_ASSERT(parse_args(&args, 6, a7) == TN_OK && strcmp(args.device, "hip:0,hip:1") == 0,
                "--device hip:0,hip:1");
    TEST_ASSERT(parse_args(&args, 6, a8) == TN_OK, "--device hip");
    TEST_ASSERT(parse_args(&args, 6, a9) != TN_OK, "hipx:0 is refused");
    /* A prefill device stands alone. */
    TEST_ASSERT(device_spec_ok("openvino") && device_spec_ok("openvino:NPU") && device_spec_ok("openvino:1"),
                "openvino, openvino:NPU, openvino:1");
    TEST_ASSERT(!device_spec_ok("openvino:") && !device_spec_ok("openvino:NPU,cuda:0") &&
                !device_spec_ok("cuda:0,openvino") && !device_spec_ok("openvinox"),
                "openvino in a list, an empty name or another word is refused");
    /* A GPU and openvino together get their own refusal (row 5-19). */
    TEST_ASSERT(device_spec_gpu_npu("vulkan,openvino") &&
                device_spec_gpu_npu("openvino:NPU,cuda:0") &&
                device_spec_gpu_npu("vulkan:1,openvino:NPU") &&
                !device_spec_gpu_npu("openvino:NPU") && !device_spec_gpu_npu("cpu,vulkan") &&
                !device_spec_gpu_npu("cpu,openvino"),
                "a GPU beside openvino is recognised; openvino alone or cpu with it is not");
    char *anpu[] = {"prog", "--model", "m.gguf", "--server", "--device", "vulkan,openvino"};
    TEST_ASSERT_EQ(parse_args(&args, 6, anpu), TN_ERR_INVALID_CONFIG,
                   "--device vulkan,openvino is refused (the NPU beside the Arc loses)");
    const char *why = device_spec_refusal("vulkan,openvino");
    TEST_ASSERT(why && strstr(why, "measured to lose") &&
                    strstr(why, "docs/reports/npu-arc-contention-wini-2026-12-10.md") &&
                    !device_spec_refusal("openvino") && !device_spec_refusal("vulkan:0,vulkan:1"),
                "the refusal names the measurement and the report; other lists get none");
    int l[16];
    TEST_ASSERT(layer_list_parse("1,2,3", l, 16) == 3 && l[2] == 3, "layer_list_parse");
    TEST_ASSERT(layer_list_parse("1,2,", l, 16) == -1 && layer_list_parse("1,2", l, 1) == -1,
                "a trailing comma or too many counts: -1");
}

/* --placement (2026-11-16): one of four modes, else an error; NULL by default. */
static void test_placement(void) {
    char *a1[] = {"prog", "--model", "m.gguf", "--placement", "data"};
    char *a2[] = {"prog", "--model", "m.gguf", "--placement", "rows"};
    char *a3[] = {"prog", "--model", "m.gguf"};
    CliArgs args;
    TEST_ASSERT(parse_args(&args, 5, a1) == TN_OK && strcmp(args.placement, "data") == 0, "--placement data");
    TEST_ASSERT(parse_args(&args, 5, a2) != TN_OK, "--placement rows is refused");
    TEST_ASSERT(parse_args(&args, 3, a3) == TN_OK && args.placement == NULL, "default: auto (NULL)");
    TEST_ASSERT(!args.placement_reprobe, "default: the cached auto choice is used");
    char *a4[] = {"prog", "--model", "m.gguf", "--placement-reprobe"};
    TEST_ASSERT(parse_args(&args, 4, a4) == TN_OK && args.placement_reprobe && args.placement == NULL,
                "--placement-reprobe");
}

/* --tensor-parallel (2026-11-30): 1 to 8 GPUs a group, 1 by default; not
 * with --isolate-engine. */
static void test_tensor_parallel(void) {
    char *a1[] = {"prog", "--model", "m.gguf", "--server", "--device",
                  "cuda:0,cuda:1,cuda:2,cuda:3", "--tensor-parallel", "4"};
    char *a2[] = {"prog", "--model", "m.gguf", "--tensor-parallel", "9"};
    char *a3[] = {"prog", "--model", "m.gguf", "--tensor-parallel", "2x"};
    char *a4[] = {"prog", "--model", "m.gguf"};
    char *a5[] = {"prog", "--model", "m.gguf", "--server", "--tensor-parallel", "2"};
    char *a6[] = {"prog", "--model", "m.gguf", "--server", "--device", "cuda:0",
                  "--tensor-parallel", "2"};
    char *a7[] = {"prog", "--model", "m.gguf", "--server", "--tensor-parallel", "1"};
    char *a8[] = {"prog", "--model", "m.gguf", "--server", "--device", "cuda:0,cuda:1",
                  "--tensor-parallel", "2", "--isolate-engine"};
    CliArgs args;
    TEST_ASSERT(parse_args(&args, 8, a1) == TN_OK && args.tensor_parallel == 4,
                "--tensor-parallel 4");
    TEST_ASSERT(parse_args(&args, 5, a2) != TN_OK, "--tensor-parallel 9 is refused");
    TEST_ASSERT(parse_args(&args, 5, a3) != TN_OK, "--tensor-parallel 2x is refused");
    TEST_ASSERT(parse_args(&args, 3, a4) == TN_OK && args.tensor_parallel == 1,
                "default: 1 (layers only)");
    TEST_ASSERT(parse_args(&args, 6, a5) != TN_OK,
                "--tensor-parallel 2 without --device is refused");
    TEST_ASSERT(parse_args(&args, 8, a6) != TN_OK,
                "--tensor-parallel 2 with one device is refused");
    TEST_ASSERT(parse_args(&args, 6, a7) == TN_OK, "--tensor-parallel 1 needs no device list");
    TEST_ASSERT(parse_args(&args, 9, a8) == TN_OK && args.tensor_parallel == 2,
                "--tensor-parallel 2 with --isolate-engine is taken (the ranks run in the engine "
                "process together)");
}

/* --isolate-engine runs the whole engine in a child process (2026-12-19,
 * the owner's ruling of 2026-12-18): every placement runs there as in
 * process, and the flag leaves the placement as given. */
static void test_isolate_placement(void) {
    char *a1[] = {"prog", "--model", "m.gguf", "--server", "--device", "vulkan",
                  "--isolate-engine"};
    char *a2[] = {"prog", "--model", "m.gguf", "--server", "--device", "vulkan",
                  "--isolate-engine", "--placement", "single"};
    char *a3[] = {"prog", "--model", "m.gguf", "--server", "--device", "vulkan",
                  "--isolate-engine", "--placement", "auto"};
    char *a4[] = {"prog", "--model", "m.gguf", "--server", "--device", "vulkan",
                  "--placement", "data", "--isolate-engine"};
    char *a5[] = {"prog", "--model", "m.gguf", "--server", "--device", "vulkan"};
    CliArgs args;
    TEST_ASSERT(parse_args(&args, 7, a1) == TN_OK && args.placement == NULL,
                "--isolate-engine alone: the placement stays unset (auto)");
    TEST_ASSERT(parse_args(&args, 9, a2) == TN_OK && strcmp(args.placement, "single") == 0,
                "--isolate-engine --placement single is taken");
    TEST_ASSERT(parse_args(&args, 9, a3) == TN_OK && strcmp(args.placement, "auto") == 0,
                "--isolate-engine --placement auto is taken");
    TEST_ASSERT(parse_args(&args, 9, a4) == TN_OK && strcmp(args.placement, "data") == 0,
                "--placement data with --isolate-engine is taken");
    TEST_ASSERT(parse_args(&args, 6, a5) == TN_OK && args.placement == NULL,
                "without --isolate-engine the placement stays unset (auto)");
}

int main(void) {
    RUN_TEST(test_encoder_max_tokens);
    RUN_TEST(test_tensor_parallel);
    RUN_TEST(test_isolate_placement);
    RUN_TEST(test_served_models);
    RUN_TEST(test_gpu_layers);
    RUN_TEST(test_n_gpu_layers);
    RUN_TEST(test_override_tensor);
    RUN_TEST(test_moe_cache_mib);
    RUN_TEST(test_placement);
    RUN_TEST(test_device_list);
    RUN_TEST(test_draft_model_flag_sets_path);
    RUN_TEST(test_draft_model_defaults_to_null);
    RUN_TEST(test_spec_length_flag_sets_value);
    RUN_TEST(test_spec_length_defaults_to_five);
    RUN_TEST(test_spec_ngram_flags);
    RUN_TEST(test_spec_length_zero_rejected);
    RUN_TEST(test_spec_length_negative_rejected);
    RUN_TEST(test_spec_length_missing_value_rejected);
    RUN_TEST(test_draft_model_missing_value_rejected);
    RUN_TEST(test_max_n);
    RUN_TEST(test_max_batched_tokens_and_max_seqs);
    RUN_TEST(test_prompt_cache_admit);
    RUN_TEST(test_tls_session_tickets);
    RUN_TEST(test_log_level);
    RUN_TEST(test_repl_single_turn);
    TEST_SUMMARY();
}
