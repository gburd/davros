/*
 * tests/test_tensor_override.c: --override-tensor's matching against a
 * MoE model's tensor names (cli/tensor_override.h), with a GGUFHeader of
 * names only: which layers' routed experts go to the CPU, and what is
 * refused.
 */

#include "test_harness.h"
#include "cli/tensor_override.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { LAYERS = 4 };

static GGUFHeader *H;

/* A Qwen3-MoE-like layout: per layer the attention, the FFN norm, the
 * router and the three expert tensors; then the head. */
static void add(const char *name) {
    snprintf(H->tensors[H->n_tensors++].name, GGUF_MAX_KEY_LEN, "%s", name);
}

static void make_header(void) {
    static const char *const per[] = { "attn_q.weight", "attn_norm.weight", "ffn_norm.weight",
                                       "ffn_gate_inp.weight", "ffn_gate_exps.weight",
                                       "ffn_up_exps.weight", "ffn_down_exps.weight" };
    H = (GGUFHeader *)calloc(1, sizeof(*H));
    add("token_embd.weight");
    for (int l = 0; l < LAYERS; l++)
        for (size_t i = 0; i < sizeof(per) / sizeof(per[0]); i++) {
            char name[64];
            snprintf(name, sizeof(name), "blk.%d.%s", l, per[i]);
            add(name);
        }
    add("output_norm.weight");
    add("output.weight");
}

/* The CPU layers for one spec: their count, mask as a string of 0/1. */
static int run(const char *spec, char *mask_str) {
    const char *specs[1] = { spec };
    unsigned char mask[LAYERS];
    char err[512] = "";
    int n = tensor_override_cpu_experts(specs, 1, H, LAYERS, mask, err, sizeof(err));
    for (int l = 0; l < LAYERS; l++) mask_str[l] = n >= 0 && mask[l] ? '1' : '0';
    mask_str[LAYERS] = '\0';
    if (n < 0) printf("    (%s: %s)\n", spec, err);
    return n;
}

static void test_layers(void) {
    char m[LAYERS + 1];
    TEST_ASSERT(run("exps=CPU", m) == LAYERS && strcmp(m, "1111") == 0,
                "every layer's experts (llama.cpp --cpu-moe)");
    TEST_ASSERT(run("blk\\.[12]\\.ffn_.*_exps=CPU", m) == 2 && strcmp(m, "0110") == 0,
                "layers 1 and 2, not the first ones");
    TEST_ASSERT(run("blk\\.(0|3)\\.ffn_(gate|up|down)_exps\\.weight=CPU", m) == 2 &&
                    strcmp(m, "1001") == 0,
                "alternation, with the full names");
    TEST_ASSERT(run("blk\\.2\\.ffn_=CPU", m) == 1 && strcmp(m, "0010") == 0,
                "a layer's whole FFN: its norm and router go with its experts");
    TEST_ASSERT(run("blk\\.1\\.=Vulkan0,exps=CPU", m) == 3 && strcmp(m, "1011") == 0,
                "the first match wins: layer 1 stays on the device");
    TEST_ASSERT(run("attn=CPU1", m) == 0, "a pattern that matches only device targets: none");
    TEST_ASSERT(run("^blk\\.1\\.ffn_.*_exps=CPU", m) == 1 && strcmp(m, "0100") == 0,
                "a leading ^ anchors to the name's start");
    TEST_ASSERT(run("blk\\.3\\.ffn_.*_exps\\.weight$=CPU", m) == 1 && strcmp(m, "0001") == 0,
                "a trailing $ anchors to the name's end");
    TEST_ASSERT(run("^exps=CPU", m) < 0, "an anchored pattern that no name starts with: refused");
}

static void test_refused(void) {
    char m[LAYERS + 1];
    TEST_ASSERT(run("blk\\.1\\.ffn_up_exps=CPU", m) < 0, "one of a layer's expert tensors");
    TEST_ASSERT(run("attn_q=CPU", m) < 0, "an attention tensor to the CPU");
    TEST_ASSERT(run("output\\.weight=CPU", m) < 0, "the head to the CPU");
    TEST_ASSERT(run("blk\\.0\\.ffn_norm=CPU", m) < 0, "a layer's FFN norm without its experts");
    TEST_ASSERT(run("nothing_here=CPU", m) < 0, "a CPU pattern that matches no tensor");
    TEST_ASSERT(run("blk\\.0\\.ffn_.*_exps=CPU,blk\\.1\\.ffn_.*_exsp=CPU", m) < 0,
                "a typo in the second CPU pattern (the first matches)");
    TEST_ASSERT(run("exps=CPU,blk\\.1\\.ffn_.*_exps=CPU", m) < 0,
                "a CPU pattern whose tensors an earlier pair decides");
    TEST_ASSERT(run("nothing_here=Vulkan0,exps=CPU", m) == LAYERS,
                "a device pattern that matches no tensor: a warning only");
}

static void test_check(void) {
    char err[512];
    const char *ok[2] = { "exps=CPU,attn=cuda:1", "x=CUDA1" };
    const char *bad[1] = { "exps=CPU,=CPU" };
    const char *look[1] = { "(exps)\\1=CPU" };
    TEST_ASSERT(tensor_override_check(ok, 2, "cuda:1", err, sizeof(err)) == 0,
                "CPU and the device as cuda:1 and CUDA1");
    TEST_ASSERT(tensor_override_check(ok, 2, "vulkan", err, sizeof(err)) != 0,
                "a CUDA target with --device vulkan");
    TEST_ASSERT(tensor_override_check(bad, 1, "cuda", err, sizeof(err)) != 0, "an empty pattern");
    TEST_ASSERT(tensor_override_check(look, 1, "cuda", err, sizeof(err)) != 0 &&
                    strstr(err, "backreference") != NULL,
                "an unsupported feature is named");
    TEST_ASSERT(tensor_override_check(ok, 1, NULL, err, sizeof(err)) != 0, "no --device");
}

int main(void) {
    make_header();
    printf("=== test_tensor_override ===\n");
    RUN_TEST(test_layers);
    RUN_TEST(test_refused);
    RUN_TEST(test_check);
    free(H);
    TEST_SUMMARY();
}
