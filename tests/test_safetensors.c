/*
 * test_safetensors.c: the safetensors header parser refuses hostile headers
 * (core/safetensors.h), and a Hugging Face directory reads as the GGUF of it
 * (core/src_tensor.h): GGUF names and keys, dims reversed, norms as F32,
 * llama attn_q/attn_k rows permuted as convert_hf_to_gguf.py does, the
 * tokenizer metadata, shards, and refusal of an unsupported dtype or
 * model_type.
 */
#include "core/safetensors.h"
#include "core/src_tensor.h"
#include "core/src_model_build.h" /* n_owned: what a SrcModel keeps resident */
#include "core/gguf_reader.h"
#include "core/gguf_quant.h"
#include "core/f16.h"
#include "test_harness.h"
#include <xtc_fs.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

/* ── Building safetensors bytes ──────────────────────────────────────────── */

/* 8-byte length, json padded with spaces to a multiple of 8 (as the
 * safetensors writer does), then data_len bytes of data. Heap; *n its size. */
static uint8_t *st_bytes(const char *json, const void *data, size_t data_len, size_t *n) {
    size_t jl = strlen(json), hl = (jl + 7) & ~(size_t)7;
    *n = 8 + hl + data_len;
    uint8_t *b = (uint8_t *)calloc(1, *n + 1);
    for (int i = 0; i < 8; i++) b[i] = (uint8_t)((uint64_t)hl >> (8 * i));
    memset(b + 8, ' ', hl);
    memcpy(b + 8, json, jl);
    if (data_len) memcpy(b + 8 + hl, data, data_len);
    return b;
}

/* st_parse of json + data_len zero bytes; TN_OK or the error. */
static TernaryError parse_json(const char *json, size_t data_len) {
    uint8_t zero[64] = { 0 };
    size_t n;
    uint8_t *b = st_bytes(json, zero, data_len, &n);
    StFile f;
    memset(&f, 0, sizeof(f));
    TernaryError e = st_parse(&f, b, n, "test");
    free(f.e);
    free(b);
    return e;
}

static void test_valid_header(void) {
    float d[6] = { 1, 2, 3, 4, 5, 6 };
    size_t n;
    uint8_t *b = st_bytes("{\"__metadata__\":{\"format\":\"pt\"},"
                          "\"a\":{\"dtype\":\"F32\",\"shape\":[2,3],\"data_offsets\":[0,24]}}",
                          d, sizeof(d), &n);
    StFile f;
    memset(&f, 0, sizeof(f));
    TEST_ASSERT_EQ(st_parse(&f, b, n, "t"), TN_OK, "valid header parses");
    TEST_ASSERT_EQ(f.n, 1, "metadata entry skipped");
    TEST_ASSERT(f.n == 1 && f.e[0].shape[0] == 2 && f.e[0].shape[1] == 3 && f.e[0].n_dims == 2,
                "shape read in file order");
    TEST_ASSERT(f.n == 1 && f.e[0].dtype == GGUF_TYPE_F32 && f.e[0].size_bytes == 24,
                "dtype, size");
    float x;
    if (f.n == 1) memcpy(&x, (const uint8_t *)f.e[0].data + 20, 4);
    TEST_ASSERT(f.n == 1 && x == 6.0f, "data points at the tensor bytes");
    free(f.e);
    free(b);
}

static void test_hostile_headers(void) {
    /* Header length past the file / past the 100 MB cap / too short. */
    uint8_t b[16] = { 0 };
    StFile f;
    memset(&f, 0, sizeof(f));
    b[0] = 0xff;
    b[1] = 0xff;
    b[7] = 0x7f;
    TEST_ASSERT(st_parse(&f, b, sizeof(b), "t") != TN_OK, "huge header length refused");
    b[0] = 100;
    b[1] = 0;
    b[7] = 0;
    TEST_ASSERT(st_parse(&f, b, sizeof(b), "t") != TN_OK, "header past the file refused");
    TEST_ASSERT(st_parse(&f, b, 5, "t") != TN_OK, "file shorter than 8 bytes refused");
    TEST_ASSERT(parse_json("[1,2]", 0) != TN_OK, "non-object header refused");
    TEST_ASSERT(parse_json("{\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]", 8) !=
                    TN_OK,
                "truncated JSON refused");
    TEST_ASSERT(parse_json("{\"a\":{\"dtype\":\"I16\",\"shape\":[1],\"data_offsets\":[0,2]}}", 2) !=
                    TN_OK,
                "unsupported dtype refused");
    TEST_ASSERT(parse_json("{\"a\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,8]}}", 8) !=
                    TN_OK,
                "range shorter than the shape refused");
    TEST_ASSERT(
        parse_json("{\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[8,16]}}", 8) != TN_OK,
        "range past the data refused");
    TEST_ASSERT(parse_json("{\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[8,0]}}", 8) !=
                    TN_OK,
                "reversed range refused");
    /* 2^32 * 2^32 elements wraps a 64-bit count; 2^62 F32 elements wrap the byte size. */
    TEST_ASSERT(parse_json("{\"a\":{\"dtype\":\"F32\",\"shape\":[4294967296,4294967296],"
                           "\"data_offsets\":[0,0]}}",
                           0) != TN_OK,
                "element count overflow refused");
    TEST_ASSERT(parse_json("{\"a\":{\"dtype\":\"F32\",\"shape\":[4611686018427387904],"
                           "\"data_offsets\":[0,0]}}",
                           0) != TN_OK,
                "byte size overflow refused");
    TEST_ASSERT(
        parse_json("{\"a\":{\"dtype\":\"F32\",\"shape\":[1,1,1,1,1],\"data_offsets\":[0,4]}}", 4) !=
            TN_OK,
        "more than 4 dims refused");
    TEST_ASSERT(
        parse_json("{\"a\":{\"dtype\":\"F32\",\"shape\":[-1],\"data_offsets\":[0,4]}}", 4) != TN_OK,
        "negative dim refused");
    TEST_ASSERT(parse_json("{\"a\":{\"dtype\":\"F32\",\"shape\":[1.5],\"data_offsets\":[0,4]}}",
                           4) != TN_OK,
                "fractional dim refused");
    TEST_ASSERT(parse_json("{\"a\":{\"dtype\":\"F32\",\"shape\":[1]}}", 4) != TN_OK,
                "missing data_offsets refused");
    TEST_ASSERT(parse_json("{\"a\":5}", 0) != TN_OK, "non-object entry refused");
}

/* ── A synthetic Hugging Face directory ──────────────────────────────────── */

static void write_file(const char *dir, const char *name, const void *b, size_t n) {
    char p[1024];
    snprintf(p, sizeof(p), "%s/%s", dir, name);
    unlink(p); /* a FIFO left by an interrupted run would block fopen */
    FILE *f = fopen(p, "wb");
    if (f) {
        fwrite(b, 1, n, f);
        fclose(f);
    }
}

static void write_text(const char *dir, const char *name, const char *s) {
    write_file(dir, name, s, strlen(s));
}

/* BF16 of small integers (exact). */
static uint16_t bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return (uint16_t)(u >> 16);
}

/* A llama model: dim 4, 2 heads of 2, 1 KV head, ffn 4, vocab 8, 1 layer;
 * every weight element is its index within the tensor (BF16). */
#define TD 4
static const char *k_names[] = {
    "model.embed_tokens.weight",
    "model.norm.weight",
    "model.layers.0.input_layernorm.weight",
    "model.layers.0.post_attention_layernorm.weight",
    "model.layers.0.self_attn.q_proj.weight",
    "model.layers.0.self_attn.k_proj.weight",
    "model.layers.0.self_attn.v_proj.weight",
    "model.layers.0.self_attn.o_proj.weight",
    "model.layers.0.mlp.gate_proj.weight",
    "model.layers.0.mlp.up_proj.weight",
    "model.layers.0.mlp.down_proj.weight",
};
static const int k_rows[] = { 8, 4, 4, 4, 4, 2, 2, 4, 4, 4, 4 };
static const int k_cols[] = { 4, 0, 0, 0, 4, 4, 4, 4, 4, 4, 4 };

/* Writes the safetensors of tensors [lo, hi) to name; dtype "BF16" unless bad_dtype. */
static void write_shard(const char *dir, const char *name, int lo, int hi, const char *dtype) {
    char json[4096] = "{";
    uint16_t data[512];
    size_t off = 0;
    for (int t = lo; t < hi; t++) {
        int n = k_rows[t] * (k_cols[t] ? k_cols[t] : 1);
        for (int i = 0; i < n; i++) data[off / 2 + (size_t)i] = bf16((float)i);
        char e[256];
        if (k_cols[t])
            snprintf(e, sizeof(e),
                     "%s\"%s\":{\"dtype\":\"%s\",\"shape\":[%d,%d],\"data_offsets\":[%zu,%zu]}",
                     t > lo ? "," : "", k_names[t], dtype, k_rows[t], k_cols[t], off,
                     off + 2 * (size_t)n);
        else
            snprintf(e, sizeof(e),
                     "%s\"%s\":{\"dtype\":\"%s\",\"shape\":[%d],\"data_offsets\":[%zu,%zu]}",
                     t > lo ? "," : "", k_names[t], dtype, k_rows[t], off, off + 2 * (size_t)n);
        strcat(json, e);
        off += 2 * (size_t)n;
    }
    strcat(json, "}");
    size_t n;
    uint8_t *b = st_bytes(json, data, off, &n);
    write_file(dir, name, b, n);
    free(b);
}

static const char *k_config =
    "{\"architectures\":[\"LlamaForCausalLM\"],\"model_type\":\"llama\",\"hidden_size\":4,"
    "\"intermediate_size\":4,\"num_hidden_layers\":1,\"num_attention_heads\":2,"
    "\"num_key_value_heads\":1,\"vocab_size\":8,\"rms_norm_eps\":1e-05,\"rope_theta\":10000,"
    "\"max_position_embeddings\":64,\"tie_word_embeddings\":true,\"bos_token_id\":1,"
    "\"eos_token_id\":2}";

/* A byte-level BPE vocabulary of 6 + 2 added tokens. */
static const char *k_tokenizer =
    "{\"added_tokens\":[{\"id\":6,\"content\":\"<|im_start|>\",\"special\":true},"
    "{\"id\":7,\"content\":\"<|im_end|>\",\"special\":true}],"
    "\"pre_tokenizer\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"use_regex\":true},"
    "\"post_processor\":{\"type\":\"ByteLevel\"},"
    "\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0,\"b\":1,\"ab\":2,\"\\u0120\":3,\"\\u0120a\":4,\"c\":5},"
    "\"merges\":[[\"a\",\"b\"],\"\\u0120 a\"]}}";

static const char *k_tok_config = "{\"bos_token\":\"<|im_start|>\",\"eos_token\":\"<|im_end|>\","
                                  "\"chat_template\":\"{{ messages }}\"}";

/* A fresh directory under $TMPDIR. */
static const char *make_dir(const char *name) {
    const char *d = tn_test_tmp(name);
    (void)xtc_fs_mkdir(d);
    return d;
}

static void test_hf_directory(void) {
    const char *dir = make_dir("davros_st_llama");
    write_text(dir, "config.json", k_config);
    write_text(dir, "tokenizer.json", k_tokenizer);
    write_text(dir, "tokenizer_config.json", k_tok_config);
    write_shard(dir, "model.safetensors", 0, 11, "BF16");
    SrcModel *m = NULL;
    TernaryError e = src_model_open(&m, dir);
    TEST_ASSERT_EQ(e, TN_OK, "HF directory opens");
    if (!m) return;
    const GGUFHeader *h = src_model_header(m);
    TEST_ASSERT_EQ(src_model_kind(m), SRC_KIND_SAFETENSORS, "kind");
    TEST_ASSERT(strcmp(h->arch, "llama") == 0, "arch llama");
    TEST_ASSERT_EQ(gguf_meta_u32(h, "llama.block_count", 0), 1u, "block_count");
    TEST_ASSERT_EQ(gguf_meta_u32(h, "llama.attention.head_count_kv", 0), 1u, "head_count_kv");
    TEST_ASSERT_EQ(gguf_meta_u32(h, "llama.attention.key_length", 0), 2u, "key_length");
    TEST_ASSERT_EQ(gguf_meta_u32(h, "general.file_type", 99), 32u, "file_type BF16");
    TEST_ASSERT_EQ(src_model_n_tensors(m), (size_t)11, "every tensor mapped");

    const GGUFTensor *q = gguf_find_tensor(h, "blk.0.attn_q.weight");
    TEST_ASSERT(q && q->type == GGUF_TYPE_BF16 && q->dims[0] == 4 && q->dims[1] == 4,
                "attn_q: GGUF name, dims reversed, BF16 kept");
    /* Heads 2 rows wide permute to themselves; test_llama_permute checks
     * 4-row heads. */
    const uint16_t *qd = q ? (const uint16_t *)q->data : NULL;
    TEST_ASSERT(qd && qd[5] == bf16(5.0f), "attn_q data");
    const GGUFTensor *up = gguf_find_tensor(h, "blk.0.ffn_up.weight");
    TEST_ASSERT(up && !up->owned && q && q->owned,
                "ffn_up read in place is not marked owned; the permuted attn_q copy is");
    const GGUFTensor *n = gguf_find_tensor(h, "blk.0.attn_norm.weight");
    TEST_ASSERT(n && n->type == GGUF_TYPE_F32 && n->n_dims == 1 &&
                    ((const float *)n->data)[3] == 3.0f,
                "norm stored as F32");
    TEST_ASSERT(!gguf_find_tensor(h, "output.weight"), "tied head: no output.weight");

    SrcTensor st;
    TEST_ASSERT(src_model_tensor(m, 0, &st) == 0 && st.name && st.data, "iterator");
    TEST_ASSERT(src_model_tensor(m, 11, &st) == -1, "iterator end");

    TEST_ASSERT_EQ(gguf_meta_array_count(h, "tokenizer.ggml.tokens"), 8u, "tokens");
    TEST_ASSERT_EQ(gguf_meta_array_count(h, "tokenizer.ggml.merges"), 2u, "merges");
    const char *pre = gguf_meta_str(h, "tokenizer.ggml.pre");
    TEST_ASSERT(pre && strcmp(pre, "gpt-2") == 0, "pre-tokenizer named");
    TEST_ASSERT_EQ(gguf_meta_u32(h, "tokenizer.ggml.bos_token_id", 99), 6u, "bos from added token");
    TEST_ASSERT_EQ(gguf_meta_u32(h, "tokenizer.ggml.eos_token_id", 99), 7u, "eos from added token");
    GGUFValType et;
    const int32_t *tt = (const int32_t *)gguf_meta_array_data(h, "tokenizer.ggml.token_type", &et);
    TEST_ASSERT(tt && et == GGUF_VAL_INT32 && tt[0] == 1 && tt[6] == 3, "token types");
    /* Merge 0 is the [a, b] pair form. */
    const uint8_t *mg = (const uint8_t *)gguf_meta_array_data(h, "tokenizer.ggml.merges", NULL);
    TEST_ASSERT(mg && mg[0] == 3 && memcmp(mg + 8, "a b", 3) == 0, "pair merge joined by a space");
    const GGUFMeta *ct = gguf_meta_find(h, "tokenizer.chat_template");
    TEST_ASSERT(ct && strcmp(ct->val.string.str, "{{ messages }}") == 0, "chat template");
    src_model_close(m);
}

/* Mistral's sliding_window from config.json as llama.attention.sliding_window
 * (MistralConfig's default, 4096, when absent; none when null; MixtralConfig
 * has no default); a window that is not a number is refused. */
static void test_mistral_sliding_window(void) {
    static const struct {
        const char *type, *extra;
        uint32_t want; /* 0: no key */
        int ok;
    } cases[] = {
        { "mistral", ",\"sliding_window\":4096", 4096, 1 },
        { "mistral", ",\"sliding_window\":null", 0, 1 },
        { "mistral", "", 4096, 1 },
        { "mixtral", "", 0, 1 },
        { "mixtral", ",\"sliding_window\":512", 512, 1 },
        { "mistral", ",\"sliding_window\":\"4096\"", 0, 0 },
        { "mistral", ",\"sliding_window\":-1", 0, 0 },
    };
    const char *dir = make_dir("davros_st_mistral");
    write_shard(dir, "model.safetensors", 0, 11, "BF16");
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        char cfg[1024], msg[160];
        const char *at = strstr(k_config, "\"llama\"");
        const char *end = strrchr(k_config, '}');
        snprintf(cfg, sizeof(cfg), "%.*s\"%s\"%.*s%s}", (int)(at - k_config), k_config,
                 cases[i].type, (int)(end - at - 7), at + 7, cases[i].extra);
        write_text(dir, "config.json", cfg);
        SrcModel *m = NULL;
        TernaryError e = src_model_open(&m, dir);
        snprintf(msg, sizeof(msg), "%s%s: %s", cases[i].type, cases[i].extra,
                 cases[i].ok ? "opens" : "refused");
        TEST_ASSERT(cases[i].ok ? e == TN_OK : e != TN_OK && !m, msg);
        if (!m) continue;
        const GGUFHeader *h = src_model_header(m);
        const int has = gguf_meta_find(h, "llama.attention.sliding_window") != NULL;
        snprintf(msg, sizeof(msg), "%s%s: window %u", cases[i].type, cases[i].extra,
                 cases[i].want);
        TEST_ASSERT(has == (cases[i].want != 0) &&
                        gguf_meta_u32(h, "llama.attention.sliding_window", 0) == cases[i].want,
                    msg);
        src_model_close(m);
    }
}

/* A StarCoder2 directory (bigcode's names: LayerNorm biases, mlp.c_fc and
 * mlp.c_proj, model.norm.bias) maps to the names and keys llama.cpp's
 * converter writes, plus config.json's sliding_window as
 * starcoder2.attention.sliding_window (none when absent or null); a window
 * that is not a number, and use_bias false, are refused. */
static void test_starcoder2_directory(void) {
    static const char *const names[] = {
        "model.embed_tokens.weight", "model.norm.weight", "model.norm.bias",
        "model.layers.0.input_layernorm.weight", "model.layers.0.input_layernorm.bias",
        "model.layers.0.post_attention_layernorm.weight",
        "model.layers.0.post_attention_layernorm.bias", "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.q_proj.bias", "model.layers.0.self_attn.k_proj.weight",
        "model.layers.0.self_attn.k_proj.bias", "model.layers.0.self_attn.v_proj.weight",
        "model.layers.0.self_attn.v_proj.bias", "model.layers.0.self_attn.o_proj.weight",
        "model.layers.0.self_attn.o_proj.bias", "model.layers.0.mlp.c_fc.weight",
        "model.layers.0.mlp.c_fc.bias", "model.layers.0.mlp.c_proj.weight",
        "model.layers.0.mlp.c_proj.bias",
    };
    static const int rows[] = { 8, 4, 4, 4, 4, 4, 4, 4, 4, 2, 2, 2, 2, 4, 4, 8, 8, 4, 4 };
    static const int cols[] = { 4, 0, 0, 0, 0, 0, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 8, 0 };
    enum { NT = sizeof(names) / sizeof(names[0]) };
    char json[4096] = "{";
    static uint16_t data[1024];
    size_t off = 0;
    for (int t = 0; t < NT; t++) {
        int n = rows[t] * (cols[t] ? cols[t] : 1);
        for (int i = 0; i < n; i++) data[off / 2 + (size_t)i] = bf16((float)(i % 7));
        char e[256];
        if (cols[t])
            snprintf(e, sizeof(e), "%s\"%s\":{\"dtype\":\"BF16\",\"shape\":[%d,%d],"
                     "\"data_offsets\":[%zu,%zu]}", t ? "," : "", names[t], rows[t], cols[t],
                     off, off + 2 * (size_t)n);
        else
            snprintf(e, sizeof(e), "%s\"%s\":{\"dtype\":\"BF16\",\"shape\":[%d],"
                     "\"data_offsets\":[%zu,%zu]}", t ? "," : "", names[t], rows[t], off,
                     off + 2 * (size_t)n);
        strcat(json, e);
        off += 2 * (size_t)n;
    }
    strcat(json, "}");
    const char *dir = make_dir("davros_st_starcoder2");
    size_t nb;
    uint8_t *b = st_bytes(json, data, off, &nb);
    write_file(dir, "model.safetensors", b, nb);
    free(b);
    static const struct {
        const char *extra;
        uint32_t want; /* 0: no key */
        int ok;
    } cases[] = {
        { ",\"sliding_window\":4096", 4096, 1 },
        { ",\"sliding_window\":null", 0, 1 },
        { "", 0, 1 },
        { ",\"sliding_window\":\"4096\"", 0, 0 },
        { ",\"sliding_window\":4096,\"use_bias\":false", 0, 0 },
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        char cfg[1024], msg[160];
        snprintf(cfg, sizeof(cfg),
                 "{\"architectures\":[\"Starcoder2ForCausalLM\"],\"model_type\":\"starcoder2\","
                 "\"hidden_size\":4,\"intermediate_size\":8,\"num_hidden_layers\":1,"
                 "\"num_attention_heads\":2,\"num_key_value_heads\":1,\"vocab_size\":8,"
                 "\"norm_epsilon\":1e-05,\"rope_theta\":100000,\"max_position_embeddings\":64,"
                 "\"hidden_act\":\"gelu_pytorch_tanh\"%s%s}",
                 strstr(cases[i].extra, "use_bias") ? "" : ",\"use_bias\":true", cases[i].extra);
        write_text(dir, "config.json", cfg);
        SrcModel *m = NULL;
        TernaryError e = src_model_open(&m, dir);
        snprintf(msg, sizeof(msg), "starcoder2%s: %s", cases[i].extra,
                 cases[i].ok ? "opens" : "refused");
        TEST_ASSERT(cases[i].ok ? e == TN_OK : e != TN_OK && !m, msg);
        if (!m) continue;
        const GGUFHeader *h = src_model_header(m);
        const char *const want[] = { "output_norm.bias", "blk.0.attn_norm.bias",
                                     "blk.0.ffn_norm.bias", "blk.0.ffn_up.weight",
                                     "blk.0.ffn_up.bias", "blk.0.ffn_down.weight",
                                     "blk.0.ffn_down.bias", "blk.0.attn_output.bias" };
        int all = 1;
        for (size_t k = 0; k < sizeof(want) / sizeof(want[0]); k++)
            all &= gguf_find_tensor(h, want[k]) != NULL;
        TEST_ASSERT(all && strcmp(h->arch, "starcoder2") == 0,
                    "starcoder2 tensors as the converter names them");
        TEST_ASSERT(gguf_meta_find(h, "starcoder2.attention.layer_norm_epsilon") &&
                        !gguf_meta_find(h, "starcoder2.attention.layer_norm_rms_epsilon") &&
                        !gguf_meta_find(h, "starcoder2.attention.key_length"),
                    "starcoder2: the LayerNorm epsilon, no RMS epsilon, no head width");
        const int has = gguf_meta_find(h, "starcoder2.attention.sliding_window") != NULL;
        snprintf(msg, sizeof(msg), "starcoder2%s: window %u", cases[i].extra, cases[i].want);
        TEST_ASSERT(has == (cases[i].want != 0) &&
                        gguf_meta_u32(h, "starcoder2.attention.sliding_window", 0) ==
                            cases[i].want,
                    msg);
        src_model_close(m);
    }
}

/* attn_q of 1 head of 4 rows: GGUF row 2i+j is HF row j*2+i, i.e. HF rows
 * [0,1,2,3] become [0,2,1,3]. */
/* Zamba2 (modeling_zamba2.py): layer 1 hybrid of 2. Its tensors take
 * davros's zamba2 names (the shared block as shared.*, adapter list entry
 * 0 on the first hybrid layer), A_log becomes -exp(A_log), head_count_kv
 * is per layer (0 on the Mamba layer), and the shapes davros does not run
 * are refused by name. */
static void test_zamba2_directory(void) {
    static const char *const names[] = {
        "model.embed_tokens.weight", "model.final_layernorm.weight",
        "model.layers.0.mamba.A_log", "model.layers.1.mamba_decoder.mamba.A_log",
        "model.layers.1.mamba_decoder.input_layernorm.weight", "model.layers.1.linear.weight",
        "model.layers.1.shared_transformer.self_attn.q_proj.weight",
        "model.layers.1.shared_transformer.self_attn.linear_q_adapter_list.0.0.weight",
        "model.layers.1.shared_transformer.feed_forward.gate_up_proj_adapter_list.0.1.weight",
    };
    static const int rows[] = { 8, 4, 2, 2, 4, 4, 8, 2, 16 };
    static const int cols[] = { 4, 0, 0, 0, 0, 4, 8, 8, 2 };
    enum { NT = sizeof(names) / sizeof(names[0]) };
    char json[4096] = "{";
    static uint16_t data[1024];
    size_t off = 0;
    for (int t = 0; t < NT; t++) {
        int n = rows[t] * (cols[t] ? cols[t] : 1);
        for (int i = 0; i < n; i++) data[off / 2 + (size_t)i] = bf16((float)(i % 3));
        char e[256];
        if (cols[t])
            snprintf(e, sizeof(e), "%s\"%s\":{\"dtype\":\"BF16\",\"shape\":[%d,%d],"
                     "\"data_offsets\":[%zu,%zu]}", t ? "," : "", names[t], rows[t], cols[t],
                     off, off + 2 * (size_t)n);
        else
            snprintf(e, sizeof(e), "%s\"%s\":{\"dtype\":\"BF16\",\"shape\":[%d],"
                     "\"data_offsets\":[%zu,%zu]}", t ? "," : "", names[t], rows[t], off,
                     off + 2 * (size_t)n);
        strcat(json, e);
        off += 2 * (size_t)n;
    }
    strcat(json, "}");
    const char *dir = make_dir("davros_st_zamba2");
    size_t nb;
    uint8_t *b = st_bytes(json, data, off, &nb);
    write_file(dir, "model.safetensors", b, nb);
    free(b);
    static const struct {
        const char *extra, *why;
    } cases[] = {
        { "", NULL },
        { ",\"num_mem_blocks\":2", "several shared blocks refused" },
        { ",\"use_mem_rope\":false", "the shared block without RoPE refused" },
        { ",\"time_step_limit\":[0.0,1.0]", "time_step_limit refused" },
        { ",\"hidden_act\":\"silu\"", "an activation other than GELU refused" },
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        char cfg[1024];
        snprintf(cfg, sizeof(cfg),
                 "{\"model_type\":\"zamba2\",\"hidden_size\":4,\"num_hidden_layers\":2,"
                 "\"num_attention_heads\":1,\"num_key_value_heads\":1,\"vocab_size\":8,"
                 "\"layers_block_type\":[\"mamba\",\"hybrid\"],"
                 "\"use_shared_attention_adapter\":true,"
                 "\"adapter_rank\":2,\"n_mamba_heads\":2,\"mamba_d_state\":4,"
                 "\"time_step_min\":0.001%s%s%s}",
                 strstr(cases[i].extra, "use_mem_rope") ? "" : ",\"use_mem_rope\":true",
                 strstr(cases[i].extra, "hidden_act") ? "" : ",\"hidden_act\":\"gelu\"",
                 cases[i].extra);
        write_text(dir, "config.json", cfg);
        SrcModel *m = NULL;
        TernaryError e = src_model_open(&m, dir);
        if (cases[i].why) {
            TEST_ASSERT(e != TN_OK && !m, cases[i].why);
            continue;
        }
        TEST_ASSERT(e == TN_OK && m, "zamba2 directory opens");
        if (!m) continue;
        const GGUFHeader *h = src_model_header(m);
        const char *const want[] = { "token_embd.weight", "output_norm.weight", "blk.0.ssm_a",
                                     "blk.1.ssm_a", "blk.1.attn_norm.weight",
                                     "blk.1.zamba_linear.weight", "shared.attn_q.weight",
                                     "blk.1.zamba_q_lora_a.weight",
                                     "blk.1.zamba_gate_up_lora_b.weight" };
        int all = 1;
        for (size_t k = 0; k < sizeof(want) / sizeof(want[0]); k++)
            all &= gguf_find_tensor(h, want[k]) != NULL;
        TEST_ASSERT(all && strcmp(h->arch, "zamba2") == 0, "zamba2 tensors take davros's names");
        /* bf16 of i % 3: A_log 0, 1 -> A -1, -e */
        const GGUFTensor *a = gguf_find_tensor(h, "blk.0.ssm_a");
        const float *av = a ? (const float *)a->data : NULL;
        TEST_ASSERT(a && a->type == GGUF_TYPE_F32 && fabsf(av[0] + 1.0f) < 1e-6f &&
                        fabsf(av[1] + expf(1.0f)) < 1e-5f,
                    "zamba2: A = -exp(A_log), F32");
        GGUFValType et;
        const int32_t *kv = (const int32_t *)gguf_meta_array_data(
            h, "zamba2.attention.head_count_kv", &et);
        TEST_ASSERT(kv && et == GGUF_VAL_INT32 && kv[0] == 0 && kv[1] == 1 &&
                        gguf_meta_u32(h, "zamba2.attention.key_length", 0) == 8 &&
                        gguf_meta_u32(h, "zamba2.ssm.inner_size", 0) == 8 &&
                        gguf_meta_u32(h, "zamba2.adapter_rank", 0) == 2 &&
                        fabsf(gguf_meta_f32(h, "zamba2.ssm.dt_min", 0.0f) - 0.001f) < 1e-9f,
                    "zamba2: per-layer KV heads, the 2-hidden head, the Mamba-2 shape, dt_min");
        src_model_close(m);
    }
}

static void test_llama_permute(void) {
    const char *dir = make_dir("davros_st_perm");
    char cfg[1024];
    snprintf(cfg, sizeof(cfg), "%s", k_config);
    /* 1 head of width 4 (q 4 rows), 1 KV head (k 4 rows) */
    char *p = strstr(cfg, "\"num_attention_heads\":2");
    memcpy(p, "\"num_attention_heads\":1", strlen("\"num_attention_heads\":1"));
    write_text(dir, "config.json", cfg);
    char json[512];
    uint16_t data[32];
    for (int i = 0; i < 16; i++) data[i] = bf16((float)i);
    for (int i = 0; i < 16; i++) data[16 + i] = bf16((float)(100 + i));
    snprintf(json, sizeof(json),
             "{\"model.layers.0.self_attn.q_proj.weight\":{\"dtype\":\"BF16\",\"shape\":[4,4],"
             "\"data_offsets\":[0,32]},\"model.layers.0.self_attn.k_proj.weight\":{\"dtype\":"
             "\"BF16\",\"shape\":[4,4],\"data_offsets\":[32,64]}}");
    size_t n;
    uint8_t *b = st_bytes(json, data, sizeof(data), &n);
    write_file(dir, "model.safetensors", b, n);
    free(b);
    char tj[256];
    snprintf(tj, sizeof(tj), "%s/tokenizer.json", dir);
    unlink(tj);
    SrcModel *m = NULL;
    TEST_ASSERT_EQ(src_model_open(&m, dir), TN_OK, "opens without a tokenizer");
    if (!m) return;
    const GGUFHeader *h = src_model_header(m);
    const GGUFTensor *q = gguf_find_tensor(h, "blk.0.attn_q.weight");
    const uint16_t *qd = q ? (const uint16_t *)q->data : NULL;
    static const int want[4] = { 0, 2, 1, 3 };
    int ok = qd != NULL;
    for (int r = 0; ok && r < 4; r++) ok = qd[r * 4] == bf16((float)(want[r] * 4));
    TEST_ASSERT(ok, "attn_q rows permuted [0,2,1,3]");
    const GGUFTensor *k = gguf_find_tensor(h, "blk.0.attn_k.weight");
    const uint16_t *kd = k ? (const uint16_t *)k->data : NULL;
    ok = kd != NULL;
    for (int r = 0; ok && r < 4; r++) ok = kd[r * 4 + 1] == bf16((float)(100 + want[r] * 4 + 1));
    TEST_ASSERT(ok, "attn_k rows permuted by the KV heads");
    src_model_close(m);
}

static void test_shards(void) {
    const char *dir = make_dir("davros_st_shard");
    write_text(dir, "config.json", k_config);
    write_shard(dir, "model-00001-of-00002.safetensors", 0, 5, "BF16");
    write_shard(dir, "model-00002-of-00002.safetensors", 5, 11, "BF16");
    char idx[2048] = "{\"metadata\":{},\"weight_map\":{";
    for (int t = 0; t < 11; t++) {
        char e[160];
        snprintf(e, sizeof(e), "%s\"%s\":\"model-0000%d-of-00002.safetensors\"", t ? "," : "",
                 k_names[t], t < 5 ? 1 : 2);
        strcat(idx, e);
    }
    strcat(idx, "}}");
    write_text(dir, "model.safetensors.index.json", idx);
    SrcModel *m = NULL;
    TEST_ASSERT_EQ(src_model_open(&m, dir), TN_OK, "sharded directory opens");
    TEST_ASSERT(m && src_model_n_tensors(m) == 11, "tensors from both shards");
    /* A consolidated copy beside the shards (Mistral's repos) is not read,
     * so placement must not count it either. */
    size_t shard_bytes = m ? src_model_bytes(m) : 0;
    write_shard(dir, "consolidated.safetensors", 0, 11, "BF16");
    TEST_ASSERT(shard_bytes > 0 && src_path_bytes(dir) == shard_bytes,
                "src_path_bytes counts only the indexed shards");
    src_model_close(m);
    write_text(dir, "model.safetensors.index.json",
               "{\"weight_map\":{\"a\":\"../../etc/passwd\"}}");
    m = NULL;
    TEST_ASSERT(src_model_open(&m, dir) != TN_OK && !m,
                "weight_map path outside the directory refused");
}

/* A SentencePiece ModelProto: pieces (field 1) of {piece 1, score 2, type 3}. */
static size_t sp_piece(uint8_t *o, const char *piece, float score, int type) {
    size_t n = 0, pl = strlen(piece);
    uint8_t m[64];
    m[n++] = 0x0a;
    m[n++] = (uint8_t)pl;
    memcpy(m + n, piece, pl);
    n += pl;
    m[n++] = 0x15;
    memcpy(m + n, &score, 4);
    n += 4;
    m[n++] = 0x18;
    m[n++] = (uint8_t)type;
    o[0] = 0x0a;
    o[1] = (uint8_t)n;
    memcpy(o + 2, m, n);
    return n + 2;
}

/* tokenizer.model is read the converter's way: pieces, scores and types
 * (USER_DEFINED read as NORMAL), padding to vocab_size, then
 * added_tokens_decoder. */
static void test_sentencepiece(void) {
    const char *dir = make_dir("davros_st_spm");
    write_text(dir, "config.json", k_config); /* vocab_size 8 */
    write_shard(dir, "model.safetensors", 0, 11, "BF16");
    write_text(dir, "tokenizer.json",
               "{\"model\":{\"type\":\"BPE\",\"vocab\":{}},\"added_tokens\":[]}");
    write_text(dir, "tokenizer_config.json",
               "{\"bos_token\":\"<s>\",\"added_tokens_decoder\":{\"5\":{\"content\":\"<|x|>\","
               "\"special\":false}}}");
    uint8_t buf[256];
    size_t n = 0;
    n += sp_piece(buf + n, "<unk>", 0.0f, 2);
    n += sp_piece(buf + n, "<s>", 0.0f, 3);
    n += sp_piece(buf + n,
                  "\xe2\x96\x81"
                  "a",
                  -1.5f, 1);
    n += sp_piece(buf + n, "b", -2.0f, 4);
    write_file(dir, "tokenizer.model", buf, n);
    SrcModel *m = NULL;
    TEST_ASSERT_EQ(src_model_open(&m, dir), TN_OK, "SentencePiece directory opens");
    if (!m) return;
    const GGUFHeader *h = src_model_header(m);
    const char *tm = gguf_meta_str(h, "tokenizer.ggml.model");
    TEST_ASSERT(tm && strcmp(tm, "llama") == 0, "model llama");
    TEST_ASSERT_EQ(gguf_meta_array_count(h, "tokenizer.ggml.tokens"), 8u,
                   "tokens padded to vocab_size");
    const float *sc = (const float *)gguf_meta_array_data(h, "tokenizer.ggml.scores", NULL);
    const int32_t *tt = (const int32_t *)gguf_meta_array_data(h, "tokenizer.ggml.token_type", NULL);
    TEST_ASSERT(sc && sc[2] == -1.5f && sc[6] == -10000.0f, "scores, padding -10000");
    TEST_ASSERT(tt && tt[0] == 2 && tt[1] == 3 && tt[2] == 1 && tt[3] == 1 && tt[6] == 5,
                "types: unknown, control, normal, user-defined read as normal, unused");
    TEST_ASSERT(tt && tt[5] == 3, "added <|x|> looks special: control");
    TEST_ASSERT_EQ(gguf_meta_u32(h, "tokenizer.ggml.bos_token_id", 99), 1u, "bos from config.json");
    src_model_close(m);
    /* A truncated protobuf is refused. */
    write_file(dir, "tokenizer.model", buf, n - 3);
    m = NULL;
    TEST_ASSERT(src_model_open(&m, dir) != TN_OK && !m, "truncated tokenizer.model refused");
}

/* GPT-OSS MXFP4 experts: gate_up_proj blocks/scales [E, 2*ff, nb, 16] /
 * [E, 2*ff, nb] become ffn_gate_exps (even rows) and ffn_up_exps (odd)
 * MXFP4 [nb*32, ff, E], each block the E8M0 scale and the 16 code bytes
 * repacked. The expected bytes come from GptOssModel.transform_nibble_layout
 * run in torch on the input below. */
static void test_gpt_oss_mxfp4(void) {
    const char *dir = make_dir("davros_st_gptoss");
    write_text(dir, "config.json",
               "{\"model_type\":\"gpt_oss\",\"hidden_size\":32,\"intermediate_size\":1,"
               "\"num_hidden_layers\":1,\"num_attention_heads\":1,\"num_key_value_heads\":1,"
               "\"head_dim\":32,\"vocab_size\":8,\"num_local_experts\":1,\"num_experts_per_tok\":1,"
               "\"sliding_window\":128}");
    uint8_t data[2 * 16 + 2];
    for (int i = 0; i < 16; i++) data[i] = (uint8_t)((i * 37 + 11) % 256); /* gate row */
    for (int i = 0; i < 16; i++) data[16 + i] = (uint8_t)i; /* up row */
    data[32] = 120;
    data[33] = 127; /* scales */
    size_t n;
    uint8_t *b = st_bytes("{\"model.layers.0.mlp.experts.gate_up_proj_blocks\":{\"dtype\":\"U8\","
                          "\"shape\":[1,2,1,16],\"data_offsets\":[0,32]},"
                          "\"model.layers.0.mlp.experts.gate_up_proj_scales\":{\"dtype\":\"U8\","
                          "\"shape\":[1,2,1],\"data_offsets\":[32,34]}}",
                          data, sizeof(data), &n);
    write_file(dir, "model.safetensors", b, n);
    free(b);
    SrcModel *m = NULL;
    TEST_ASSERT_EQ(src_model_open(&m, dir), TN_OK, "GPT-OSS MXFP4 directory opens");
    if (!m) return;
    const GGUFHeader *h = src_model_header(m);
    const GGUFTensor *g = gguf_find_tensor(h, "blk.0.ffn_gate_exps.weight");
    const GGUFTensor *u = gguf_find_tensor(h, "blk.0.ffn_up_exps.weight");
    static const uint8_t want[16] = { 59,  48,  128, 83,  213, 117, 42,  167,
                                      127, 201, 196, 236, 25,  30,  110, 48 };
    TEST_ASSERT(g && g->type == GGUF_TYPE_MXFP4 && g->dims[0] == 32 && g->dims[1] == 1 &&
                    g->dims[2] == 1 && g->size_bytes == 17,
                "gate: MXFP4 [32, 1, 1], one block");
    const uint8_t *gd = g ? (const uint8_t *)g->data : NULL;
    TEST_ASSERT(gd && gd[0] == 120 && memcmp(gd + 1, want, 16) == 0,
                "gate block: scale, then torch's nibble layout");
    const uint8_t *ud = u ? (const uint8_t *)u->data : NULL;
    TEST_ASSERT(ud && ud[0] == 127, "up: the odd row's scale");
    TEST_ASSERT_EQ(gguf_meta_u32(h, "general.file_type", 0), 38u, "file_type MXFP4");
    src_model_close(m);

    /* A 1-byte gate_up_proj_bias (U8, F8_E4M3), last in the file, is refused:
     * it was read as 2-byte BF16, past its own bytes. */
    static const char *const one_byte[2] = { "U8", "F8_E4M3" };
    for (int i = 0; i < 2; i++) {
        char json[640];
        snprintf(json, sizeof(json),
                 "{\"model.layers.0.mlp.experts.gate_up_proj_blocks\":{\"dtype\":\"U8\","
                 "\"shape\":[1,2,1,16],\"data_offsets\":[0,32]},"
                 "\"model.layers.0.mlp.experts.gate_up_proj_scales\":{\"dtype\":\"U8\","
                 "\"shape\":[1,2,1],\"data_offsets\":[32,34]},"
                 "\"model.layers.0.mlp.experts.gate_up_proj_bias\":{\"dtype\":\"%s\","
                 "\"shape\":[1,2],\"data_offsets\":[34,36]}}",
                 one_byte[i]);
        uint8_t data2[sizeof(data) + 2];
        memcpy(data2, data, sizeof(data));
        data2[sizeof(data)] = data2[sizeof(data) + 1] = 1;
        b = st_bytes(json, data2, sizeof(data2), &n);
        write_file(dir, "model.safetensors", b, n);
        free(b);
        m = NULL;
        TEST_ASSERT(src_model_open(&m, dir) != TN_OK && !m, one_byte[i]);
        src_model_close(m);
    }
}

/* ── AWQ and GPTQ linears (2026-11-29) ───────────────────────────────────── */

/* src_model_open with stderr captured into msg (POSIX; elsewhere msg stays
 * empty). */
static TernaryError open_capture(SrcModel **m, const char *dir, char *msg, size_t cap) {
    msg[0] = '\0';
#if !defined(_WIN32)
    int fds[2];
    if (pipe(fds) != 0) return src_model_open(m, dir);
    fflush(stderr);
    int saved = dup(2);
    dup2(fds[1], 2);
    TernaryError e = src_model_open(m, dir);
    fflush(stderr);
    dup2(saved, 2);
    close(saved);
    close(fds[1]);
    ssize_t r = read(fds[0], msg, cap - 1);
    msg[r > 0 ? r : 0] = '\0';
    close(fds[0]);
    return e;
#else
    return src_model_open(m, dir);
#endif
}

/* A safetensors file of n tensors (name, dtype, shape, bytes) into
 * dir/model.safetensors. */
typedef struct {
    const char *name, *dtype;
    int n_dims;
    int shape[2];
    const void *data;
    size_t bytes;
} StT;

static void write_tensors(const char *dir, const StT *t, int n) {
    char json[4096] = "{";
    uint8_t *data = (uint8_t *)malloc(65536);
    size_t off = 0;
    for (int i = 0; i < n; i++) {
        char e[320];
        if (t[i].n_dims == 2)
            snprintf(e, sizeof(e), "%s\"%s\":{\"dtype\":\"%s\",\"shape\":[%d,%d],\"data_offsets\":[%zu,%zu]}",
                     i ? "," : "", t[i].name, t[i].dtype, t[i].shape[0], t[i].shape[1], off,
                     off + t[i].bytes);
        else
            snprintf(e, sizeof(e), "%s\"%s\":{\"dtype\":\"%s\",\"shape\":[%d],\"data_offsets\":[%zu,%zu]}",
                     i ? "," : "", t[i].name, t[i].dtype, t[i].shape[0], off, off + t[i].bytes);
        strcat(json, e);
        memcpy(data + off, t[i].data, t[i].bytes);
        off += t[i].bytes;
    }
    strcat(json, "}");
    size_t sz;
    uint8_t *b = st_bytes(json, data, off, &sz);
    write_file(dir, "model.safetensors", b, sz);
    free(b);
    free(data);
}

/* The fixture linear: 64 outputs x 64 inputs, 2 groups of 32 inputs; code
 * q(j, k), zero z(g, j) and an f16-exact scale s(g, j) with
 * W[j][k] = (q - z) * s, as AutoAWQ and AutoGPTQ define it. */
enum { QL_N = 64 };
static int ql_code(int j, int k, int bits) { return (j * 13 + k * 7 + 3) % (1 << bits); }
static float ql_scale(int g, int j) { return (float)(1 + (g * 7 + j) % 5) * 0.0625f; }

/* f16 bits of the small multiples of 1/16 ql_scale makes. */
static uint16_t f16_of(float f) {
    static const uint16_t tab[6] = { 0, 0x2c00, 0x3000, 0x3200, 0x3400, 0x3500 };
    return tab[(int)(f * 16.0f + 0.5f)];
}

/* A llama config of hidden 64 (2 heads of 32) with quantization_config qc. */
static void write_quant_config(const char *dir, const char *qc) {
    char cfg[1024];
    snprintf(cfg, sizeof(cfg),
             "{\"model_type\":\"llama\",\"hidden_size\":64,\"intermediate_size\":64,"
             "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":2,"
             "\"vocab_size\":8,\"rms_norm_eps\":1e-05,\"quantization_config\":%s}", qc);
    write_text(dir, "config.json", cfg);
}

/* The repacked tensor gguf as [64][64] floats against want(j, k): max |diff|. */
static float ql_diff(const GGUFTensor *t, float (*want)[QL_N]) {
    static float got[QL_N * QL_N];
    if (!t || gguf_dequant(got, t->data, (int)t->type, QL_N * QL_N) != 0) return INFINITY;
    float d = 0.0f;
    for (int j = 0; j < QL_N; j++)
        for (int k = 0; k < QL_N; k++) d = fmaxf(d, fabsf(got[j * QL_N + k] - want[j][k]));
    return d;
}

/* AutoAWQ WQLinear_GEMM.from_linear: qweight [in, out/8], output
 * 8c + order[i] in nibble i; qzeros [groups, out/8] the same way. */
static void test_awq(void) {
    const char *dir = make_dir("davros_st_awq");
    write_quant_config(dir, "{\"quant_method\":\"awq\",\"bits\":4,\"group_size\":32,"
                            "\"version\":\"gemm\",\"zero_point\":true}");
    static const int order[8] = { 0, 2, 4, 6, 1, 3, 5, 7 };
    static uint32_t qw[QL_N][QL_N / 8], qz[2][QL_N / 8];
    static uint16_t sc[2][QL_N];
    static float want[QL_N][QL_N];
    memset(qw, 0, sizeof(qw));
    memset(qz, 0, sizeof(qz));
    for (int k = 0; k < QL_N; k++)
        for (int c = 0; c < QL_N / 8; c++)
            for (int i = 0; i < 8; i++) qw[k][c] |= (uint32_t)ql_code(c * 8 + order[i], k, 4) << (4 * i);
    for (int g = 0; g < 2; g++)
        for (int c = 0; c < QL_N / 8; c++)
            for (int i = 0; i < 8; i++) qz[g][c] |= (uint32_t)((g * 5 + (c * 8 + order[i]) * 3) % 16) << (4 * i);
    for (int g = 0; g < 2; g++)
        for (int j = 0; j < QL_N; j++) sc[g][j] = f16_of(ql_scale(g, j));
    for (int j = 0; j < QL_N; j++)
        for (int k = 0; k < QL_N; k++)
            want[j][k] = (float)(ql_code(j, k, 4) - (k / 32 * 5 + j * 3) % 16) * ql_scale(k / 32, j);
    const StT t[3] = {
        { "model.layers.0.mlp.down_proj.qweight", "I32", 2, { QL_N, QL_N / 8 }, qw, sizeof(qw) },
        { "model.layers.0.mlp.down_proj.qzeros", "I32", 2, { 2, QL_N / 8 }, qz, sizeof(qz) },
        { "model.layers.0.mlp.down_proj.scales", "F16", 2, { 2, QL_N }, sc, sizeof(sc) },
    };
    write_tensors(dir, t, 3);
    SrcModel *m = NULL;
    TEST_ASSERT_EQ(src_model_open(&m, dir), TN_OK, "AWQ directory opens");
    if (!m) return;
    const GGUFTensor *d = gguf_find_tensor(src_model_header(m), "blk.0.ffn_down.weight");
    TEST_ASSERT(d && d->type == GGUF_TYPE_Q5_0 && d->dims[0] == QL_N && d->dims[1] == QL_N,
                "AWQ down_proj: Q5_0 [64 in, 64 out]");
    TEST_ASSERT(ql_diff(d, want) == 0.0f, "AWQ: the Q5_0 blocks hold (q - z) * s exactly");
    TEST_ASSERT_EQ(src_model_n_tensors(m), (size_t)1, "qzeros and scales consumed");
    src_model_close(m);

    /* The same linear as two qwen3_moe experts' gate, the first with every
     * zero 8 (so Q4_0 on its own): both stack into one ffn_gate_exps of the
     * wider Q5_0, each slice holding its expert's (q - z) * s exactly. The
     * up and down experts are float, a third expert's gate float: refused. */
    write_text(dir, "config.json",
               "{\"model_type\":\"qwen3_moe\",\"hidden_size\":64,\"intermediate_size\":64,"
               "\"moe_intermediate_size\":64,\"num_hidden_layers\":1,\"num_attention_heads\":2,"
               "\"num_key_value_heads\":2,\"vocab_size\":8,\"rms_norm_eps\":1e-05,"
               "\"num_experts\":2,\"num_experts_per_tok\":1,\"quantization_config\":"
               "{\"quant_method\":\"awq\",\"bits\":4,\"group_size\":32,\"version\":\"gemm\"}}");
    static uint32_t qz8[2][QL_N / 8];
    static float want8[QL_N][QL_N];
    for (int g = 0; g < 2; g++)
        for (int c = 0; c < QL_N / 8; c++) qz8[g][c] = 0x88888888u;
    for (int j = 0; j < QL_N; j++)
        for (int k = 0; k < QL_N; k++)
            want8[j][k] = (float)(ql_code(j, k, 4) - 8) * ql_scale(k / 32, j);
    const StT x[6] = {
        { "model.layers.0.mlp.experts.0.gate_proj.qweight", "I32", 2, { QL_N, QL_N / 8 }, qw,
          sizeof(qw) },
        { "model.layers.0.mlp.experts.0.gate_proj.qzeros", "I32", 2, { 2, QL_N / 8 }, qz8,
          sizeof(qz8) },
        { "model.layers.0.mlp.experts.0.gate_proj.scales", "F16", 2, { 2, QL_N }, sc, sizeof(sc) },
        { "model.layers.0.mlp.experts.1.gate_proj.qweight", "I32", 2, { QL_N, QL_N / 8 }, qw,
          sizeof(qw) },
        { "model.layers.0.mlp.experts.1.gate_proj.qzeros", "I32", 2, { 2, QL_N / 8 }, qz,
          sizeof(qz) },
        { "model.layers.0.mlp.experts.1.gate_proj.scales", "F16", 2, { 2, QL_N }, sc, sizeof(sc) },
    };
    write_tensors(dir, x, 6);
    m = NULL;
    TEST_ASSERT_EQ(src_model_open(&m, dir), TN_OK, "AWQ MoE experts open");
    if (m) {
        const GGUFTensor *g = gguf_find_tensor(src_model_header(m), "blk.0.ffn_gate_exps.weight");
        TEST_ASSERT(g && g->type == GGUF_TYPE_Q5_0 && g->n_dims == 3 && g->dims[0] == QL_N &&
                        g->dims[1] == QL_N && g->dims[2] == 2,
                    "AWQ experts: one Q5_0 [64 in, 64 out, 2 experts]");
        GGUFTensor slice = g ? *g : (GGUFTensor){ 0 };
        const size_t one = (size_t)QL_N * (QL_N / 32) * 22;
        TEST_ASSERT(g && ql_diff(&slice, want8) == 0.0f,
                    "AWQ expert 0 (Q4_0 alone), widened to Q5_0: (q - 8) * s exactly");
        slice.data = g ? (const uint8_t *)g->data + one : NULL;
        TEST_ASSERT(g && ql_diff(&slice, want) == 0.0f, "AWQ expert 1: (q - z) * s exactly");
        TEST_ASSERT_EQ(src_model_n_tensors(m), (size_t)1, "the experts' parts consumed");
    }
    const size_t owned2 = m ? m->n_owned : 0;
    src_model_close(m);
    /* Four experts in place of two: the model keeps one stacked buffer per
     * tensor, not a repacked copy of each expert beside it (Qwen3-30B-A3B
     * GPTQ held its experts twice, 36 GB against 19). */
    write_text(dir, "config.json",
               "{\"model_type\":\"qwen3_moe\",\"hidden_size\":64,\"intermediate_size\":64,"
               "\"moe_intermediate_size\":64,\"num_hidden_layers\":1,\"num_attention_heads\":2,"
               "\"num_key_value_heads\":2,\"vocab_size\":8,\"rms_norm_eps\":1e-05,"
               "\"num_experts\":4,\"num_experts_per_tok\":1,\"quantization_config\":"
               "{\"quant_method\":\"awq\",\"bits\":4,\"group_size\":32,\"version\":\"gemm\"}}");
    const StT x4[12] = {
        x[0], x[1], x[2], x[3], x[4], x[5],
        { "model.layers.0.mlp.experts.2.gate_proj.qweight", "I32", 2, { QL_N, QL_N / 8 }, qw,
          sizeof(qw) },
        { "model.layers.0.mlp.experts.2.gate_proj.qzeros", "I32", 2, { 2, QL_N / 8 }, qz,
          sizeof(qz) },
        { "model.layers.0.mlp.experts.2.gate_proj.scales", "F16", 2, { 2, QL_N }, sc, sizeof(sc) },
        { "model.layers.0.mlp.experts.3.gate_proj.qweight", "I32", 2, { QL_N, QL_N / 8 }, qw,
          sizeof(qw) },
        { "model.layers.0.mlp.experts.3.gate_proj.qzeros", "I32", 2, { 2, QL_N / 8 }, qz,
          sizeof(qz) },
        { "model.layers.0.mlp.experts.3.gate_proj.scales", "F16", 2, { 2, QL_N }, sc, sizeof(sc) },
    };
    write_tensors(dir, x4, 12);
    m = NULL;
    TEST_ASSERT_EQ(src_model_open(&m, dir), TN_OK, "four AWQ MoE experts open");
    TEST_ASSERT(m && m->n_owned == owned2,
                "the repacked experts are freed once stacked (owned buffers do not grow with "
                "the expert count)");
    /* Each stack frees its experts before the next one is made: at most
     * the repacked four plus one stack of four (eight experts' worth),
     * never every stack beside every expert. */
    TEST_ASSERT(m && m->experts_live == 4 && m->experts_peak == 8,
                "one stack at a time beside the repacked experts");
    src_model_close(m);
    /* Two layers: a free deferred to the end of the load would hold both
     * stacks beside both layers' experts (16); per stack it is 12. */
    write_text(dir, "config.json",
               "{\"model_type\":\"qwen3_moe\",\"hidden_size\":64,\"intermediate_size\":64,"
               "\"moe_intermediate_size\":64,\"num_hidden_layers\":2,\"num_attention_heads\":2,"
               "\"num_key_value_heads\":2,\"vocab_size\":8,\"rms_norm_eps\":1e-05,"
               "\"num_experts\":4,\"num_experts_per_tok\":1,\"quantization_config\":"
               "{\"quant_method\":\"awq\",\"bits\":4,\"group_size\":32,\"version\":\"gemm\"}}");
    static char nm[12][64];
    StT x8[24];
    for (int i = 0; i < 12; i++) {
        snprintf(nm[i], sizeof(nm[i]), "model.layers.1.%s", x4[i].name + strlen("model.layers.0."));
        x8[i] = x4[i];
        x8[12 + i] = x4[i];
        x8[12 + i].name = nm[i];
    }
    write_tensors(dir, x8, 24);
    m = NULL;
    TEST_ASSERT_EQ(src_model_open(&m, dir), TN_OK, "two layers of four AWQ experts open");
    TEST_ASSERT(m && m->experts_live == 8 && m->experts_peak == 12,
                "two layers: each stack frees its experts as it is made (peak 12, not 16)");
    src_model_close(m);
    write_text(dir, "config.json",
               "{\"model_type\":\"qwen3_moe\",\"hidden_size\":64,\"intermediate_size\":64,"
               "\"moe_intermediate_size\":64,\"num_hidden_layers\":1,\"num_attention_heads\":2,"
               "\"num_key_value_heads\":2,\"vocab_size\":8,\"rms_norm_eps\":1e-05,"
               "\"num_experts\":3,\"num_experts_per_tok\":1,\"quantization_config\":"
               "{\"quant_method\":\"awq\",\"bits\":4,\"group_size\":32,\"version\":\"gemm\"}}");
    static uint16_t fl[QL_N * QL_N];
    const StT xm[7] = {
        x[0], x[1], x[2], x[3], x[4], x[5],
        { "model.layers.0.mlp.experts.2.gate_proj.weight", "BF16", 2, { QL_N, QL_N }, fl,
          sizeof(fl) },
    };
    write_tensors(dir, xm, 7);
    char msg[2048];
    m = NULL;
    TEST_ASSERT(open_capture(&m, dir, msg, sizeof(msg)) != TN_OK && !m,
                "quantized and float experts of one layer refused");
#if !defined(_WIN32)
    TEST_ASSERT(strstr(msg, "mixes quantized and float experts") != NULL,
                "the refusal names the mix");
#endif
    src_model_close(m);
}

/* AutoGPTQ QuantLinear.pack: qweight [in*bits/32, out], 32/bits inputs a
 * word; qzeros [groups, out*bits/32] of zero - 1. */
static void gptq_pack(uint32_t *qw, uint32_t *qz, int bits, const int *zero) {
    const int per = 32 / bits;
    memset(qw, 0, sizeof(uint32_t) * QL_N / (size_t)per * QL_N);
    memset(qz, 0, sizeof(uint32_t) * 2 * QL_N / (size_t)per);
    for (int r = 0; r < QL_N / per; r++)
        for (int j = 0; j < QL_N; j++)
            for (int i = 0; i < per; i++)
                qw[r * QL_N + j] |= (uint32_t)ql_code(j, r * per + i, bits) << (bits * i);
    for (int g = 0; g < 2; g++)
        for (int c = 0; c < QL_N / per; c++)
            for (int i = 0; i < per; i++)
                qz[g * (QL_N / per) + c] |= (uint32_t)(zero[g * QL_N + c * per + i] - 1) << (bits * i);
}

/* GPTQ, 4 and 8 bits, symmetric, groups in order: Q4_0 and Q8_0 exact. */
static void test_gptq(void) {
    const char *dir = make_dir("davros_st_gptq");
    static uint32_t qw[QL_N / 4 * QL_N], qz[2 * QL_N / 4];
    static uint16_t sc[2][QL_N];
    static int32_t gi[QL_N];
    static int zero[2 * QL_N];
    static float want[QL_N][QL_N];
    for (int g = 0; g < 2; g++)
        for (int j = 0; j < QL_N; j++) sc[g][j] = f16_of(ql_scale(g, j));
    for (int k = 0; k < QL_N; k++) gi[k] = k / 32;
    for (int bits = 4; bits <= 8; bits += 4) {
        const int per = 32 / bits, z = 1 << (bits - 1);
        for (int i = 0; i < 2 * QL_N; i++) zero[i] = z;
        gptq_pack(qw, qz, bits, zero);
        for (int j = 0; j < QL_N; j++)
            for (int k = 0; k < QL_N; k++)
                want[j][k] = (float)(ql_code(j, k, bits) - z) * ql_scale(k / 32, j);
        char qc[160];
        snprintf(qc, sizeof(qc), "{\"quant_method\":\"gptq\",\"bits\":%d,\"group_size\":32,"
                                 "\"desc_act\":false,\"sym\":true}", bits);
        write_quant_config(dir, qc);
        const StT t[4] = {
            { "model.layers.0.mlp.down_proj.qweight", "I32", 2, { QL_N / per, QL_N }, qw,
              sizeof(uint32_t) * QL_N / (size_t)per * QL_N },
            { "model.layers.0.mlp.down_proj.qzeros", "I32", 2, { 2, QL_N / per }, qz,
              sizeof(uint32_t) * 2 * QL_N / (size_t)per },
            { "model.layers.0.mlp.down_proj.scales", "F16", 2, { 2, QL_N }, sc, sizeof(sc) },
            { "model.layers.0.mlp.down_proj.g_idx", "I32", 1, { QL_N, 0 }, gi, sizeof(gi) },
        };
        write_tensors(dir, t, 4);
        SrcModel *m = NULL;
        TEST_ASSERT_EQ(src_model_open(&m, dir), TN_OK, "GPTQ directory opens");
        if (!m) return;
        const GGUFTensor *d = gguf_find_tensor(src_model_header(m), "blk.0.ffn_down.weight");
        TEST_ASSERT(d && d->type == (bits == 4 ? GGUF_TYPE_Q4_0 : GGUF_TYPE_Q8_0),
                    bits == 4 ? "GPTQ 4-bit sym: Q4_0" : "GPTQ 8-bit sym: Q8_0");
        TEST_ASSERT(ql_diff(d, want) == 0.0f, "GPTQ: blocks hold (q - z) * s exactly");
        src_model_close(m);
    }
    /* GPTQ-shaped 8-bit tensors of one group under an fp8 config are not
     * read as GPTQ (an FP8 config has no zero offset or group size). */
    write_quant_config(dir, "{\"quant_method\":\"fp8\",\"weight_block_size\":[32,32]}");
    const StT f[3] = {
        { "model.layers.0.mlp.down_proj.qweight", "I32", 2, { QL_N / 4, QL_N }, qw,
          sizeof(uint32_t) * QL_N / 4 * QL_N },
        { "model.layers.0.mlp.down_proj.qzeros", "I32", 2, { 1, QL_N / 4 }, qz,
          sizeof(uint32_t) * QL_N / 4 },
        { "model.layers.0.mlp.down_proj.scales", "F16", 2, { 1, QL_N }, sc, sizeof(sc[0]) },
    };
    write_tensors(dir, f, 3);
    SrcModel *m = NULL;
    TEST_ASSERT(src_model_open(&m, dir) != TN_OK && !m, "qweight under an fp8 config refused");
    src_model_close(m);
}

/* GPTQ act-order (desc_act; TinyLlama's GPTQ): g_idx mixes groups inside a
 * 32-input block, so the linear is requantized to Q8_0 (within one Q8_0
 * step); attn_q's rows get the llama permutation; the zero bias AutoGPTQ
 * writes is dropped; a g_idx past the groups is refused. */
static void test_gptq_act_order(void) {
    const char *dir = make_dir("davros_st_gptq_ao");
    write_quant_config(dir, "{\"quant_method\":\"gptq\",\"bits\":4,\"group_size\":32,"
                            "\"desc_act\":true,\"sym\":false}");
    static uint32_t qw[QL_N / 8 * QL_N], qz[2 * QL_N / 8];
    static uint16_t sc[2][QL_N], bias[QL_N];
    static int32_t gi[QL_N];
    static int zero[2 * QL_N];
    static float want[QL_N][QL_N], perm[QL_N][QL_N];
    for (int g = 0; g < 2; g++)
        for (int j = 0; j < QL_N; j++) {
            sc[g][j] = f16_of(ql_scale(g, j));
            zero[g * QL_N + j] = 1 + (g * 3 + j) % 16;
        }
    for (int k = 0; k < QL_N; k++) gi[k] = (k * 5 / 3) % 2;
    gptq_pack(qw, qz, 4, zero);
    for (int j = 0; j < QL_N; j++)
        for (int k = 0; k < QL_N; k++)
            want[j][k] = (float)(ql_code(j, k, 4) - zero[gi[k] * QL_N + j]) * ql_scale(gi[k], j);
    /* GGUF row h*32 + 2i + p is HF row h*32 + p*16 + i (LlamaModel.permute). */
    for (int h = 0; h < 2; h++)
        for (int i = 0; i < 16; i++)
            for (int p = 0; p < 2; p++) memcpy(perm[h * 32 + 2 * i + p], want[h * 32 + p * 16 + i], sizeof(want[0]));
    memset(bias, 0, sizeof(bias));
    StT t[5] = {
        { "model.layers.0.self_attn.q_proj.qweight", "I32", 2, { QL_N / 8, QL_N }, qw, sizeof(qw) },
        { "model.layers.0.self_attn.q_proj.qzeros", "I32", 2, { 2, QL_N / 8 }, qz, sizeof(qz) },
        { "model.layers.0.self_attn.q_proj.scales", "F16", 2, { 2, QL_N }, sc, sizeof(sc) },
        { "model.layers.0.self_attn.q_proj.g_idx", "I32", 1, { QL_N, 0 }, gi, sizeof(gi) },
        { "model.layers.0.self_attn.q_proj.bias", "F16", 1, { QL_N, 0 }, bias, sizeof(bias) },
    };
    write_tensors(dir, t, 5);
    SrcModel *m = NULL;
    TEST_ASSERT_EQ(src_model_open(&m, dir), TN_OK, "GPTQ act-order directory opens");
    if (!m) return;
    const GGUFHeader *h = src_model_header(m);
    const GGUFTensor *q = gguf_find_tensor(h, "blk.0.attn_q.weight");
    float step = 0.0f;   /* one Q8_0 step: the largest |W| over 127 */
    for (int j = 0; j < QL_N; j++)
        for (int k = 0; k < QL_N; k++) step = fmaxf(step, fabsf(want[j][k]) / 127.0f);
    TEST_ASSERT(q && q->type == GGUF_TYPE_Q8_0, "act-order: requantized to Q8_0");
    TEST_ASSERT(ql_diff(q, perm) <= step, "act-order: values within one Q8_0 step, rows permuted");
    TEST_ASSERT(!gguf_find_tensor(h, "blk.0.attn_q.bias"), "zero bias dropped");
    src_model_close(m);
    gi[5] = 2;
    write_tensors(dir, t, 5);
    m = NULL;
    TEST_ASSERT(src_model_open(&m, dir) != TN_OK && !m, "g_idx past the groups refused");
    src_model_close(m);
    gi[5] = (5 * 5 / 3) % 2;
    /* Configs read as ints would wrap (2^32 + 4 is 4) or take any group
     * size below 1 for GPTQ's -1. */
    static const char *const bad_qc[] = {
        "{\"quant_method\":\"gptq\",\"bits\":4294967300,\"group_size\":32}",
        "{\"quant_method\":\"gptq\",\"bits\":4,\"group_size\":0}",
        "{\"quant_method\":\"gptq\",\"bits\":4,\"group_size\":-2}",
        "{\"quant_method\":\"gptq\",\"bits\":4,\"group_size\":4294967328}",
    };
    write_tensors(dir, t, 5);
    for (size_t i = 0; i < sizeof(bad_qc) / sizeof(bad_qc[0]); i++) {
        write_quant_config(dir, bad_qc[i]);
        m = NULL;
        TEST_ASSERT(src_model_open(&m, dir) != TN_OK && !m, bad_qc[i]);
        src_model_close(m);
    }
}

/* FP8: E4M3 weights times their scale, as F16. Qwen3/DeepSeek-V3 "fp8"
 * with weight_scale_inv per 32x32 block (here; 128x128 in the files), and
 * compressed-tensors with one weight_scale per tensor and an unused
 * input_scale. Codes cover every E4M3 value class: zero, subnormals
 * (0x01-0x07), normals, the largest (0x7E = 448) and negatives. */
static void test_fp8(void) {
    const char *dir = make_dir("davros_st_fp8");
    static uint8_t w[QL_N * QL_N];
    static uint16_t sc[4], one[1], in_s[1];
    static float want[QL_N][QL_N];
    for (int i = 0; i < QL_N * QL_N; i++) w[i] = (uint8_t)((i * 37 + 11) % 256);
    for (int i = 0; i < QL_N * QL_N; i++)
        if ((w[i] & 0x7f) == 0x7f) w[i] = 0x7e;   /* no NaN codes */
    /* E4M3 by hand: (1 + m/8) 2^(e-7), subnormal m 2^-9. */
    float e4m3[256];
    for (int c = 0; c < 256; c++) {
        const int e = (c >> 3) & 15, mm = c & 7;
        float v = e ? (1.0f + mm / 8.0f) * ldexpf(1.0f, e - 7) : mm * ldexpf(1.0f, -9);
        e4m3[c] = (c & 0x80) ? -v : v;
    }
    TEST_ASSERT(e4m3[0x7e] == 448.0f && e4m3[0x01] == ldexpf(1.0f, -9), "E4M3 table by hand");
    static const float bsc[4] = { 0.25f, 0.5f, 0.125f, 1.0f };   /* blocks [r/32][c/32] */
    for (int i = 0; i < 4; i++) sc[i] = bf16(bsc[i]);
    for (int j = 0; j < QL_N; j++)
        for (int k = 0; k < QL_N; k++)
            want[j][k] = e4m3[w[j * QL_N + k]] * bsc[(j / 32) * 2 + k / 32];
    write_quant_config(dir, "{\"quant_method\":\"fp8\",\"fmt\":\"e4m3\",\"activation_scheme\":"
                            "\"dynamic\",\"weight_block_size\":[32,32]}");
    StT t[3] = {
        { "model.layers.0.mlp.down_proj.weight", "F8_E4M3", 2, { QL_N, QL_N }, w, sizeof(w) },
        { "model.layers.0.mlp.down_proj.weight_scale_inv", "BF16", 2, { 2, 2 }, sc, sizeof(sc) },
        { "model.layers.0.mlp.down_proj.input_scale", "BF16", 1, { 1, 0 }, in_s, sizeof(in_s) },
    };
    write_tensors(dir, t, 2);
    SrcModel *m = NULL;
    TEST_ASSERT_EQ(src_model_open(&m, dir), TN_OK, "fp8 block-scaled directory opens");
    if (!m) return;
    const GGUFTensor *d = gguf_find_tensor(src_model_header(m), "blk.0.ffn_down.weight");
    TEST_ASSERT(d && d->type == GGUF_TYPE_F16 && d->dims[0] == QL_N && d->dims[1] == QL_N,
                "fp8: F16 [64 in, 64 out]");
    TEST_ASSERT(d && d->owned, "the F16 copy is marked owned (the loader keeps its pages)");
    /* Every product is a short binary fraction: F16 holds it exactly. */
    TEST_ASSERT(ql_diff(d, want) == 0.0f, "fp8 blocks: e4m3 * block scale exactly");
    src_model_close(m);

    write_quant_config(dir, "{\"quant_method\":\"compressed-tensors\",\"format\":"
                            "\"float-quantized\",\"config_groups\":{\"group_0\":{\"weights\":"
                            "{\"num_bits\":8,\"type\":\"float\",\"strategy\":\"tensor\"}}}}");
    one[0] = bf16(0.5f);
    in_s[0] = bf16(3.0f);
    t[1] = (StT){ "model.layers.0.mlp.down_proj.weight_scale", "BF16", 1, { 1, 0 }, one, sizeof(one) };
    write_tensors(dir, t, 3);
    for (int j = 0; j < QL_N; j++)
        for (int k = 0; k < QL_N; k++) want[j][k] = e4m3[w[j * QL_N + k]] * 0.5f;
    m = NULL;
    TEST_ASSERT_EQ(src_model_open(&m, dir), TN_OK, "compressed-tensors FP8 directory opens");
    if (!m) return;
    d = gguf_find_tensor(src_model_header(m), "blk.0.ffn_down.weight");
    TEST_ASSERT(ql_diff(d, want) == 0.0f, "per-tensor scale; input_scale unused");
    TEST_ASSERT_EQ(src_model_n_tensors(m), (size_t)1, "the scales are consumed");
    src_model_close(m);

    /* A block scale of the wrong shape, and FP8 without a config, are refused. */
    write_quant_config(dir, "{\"quant_method\":\"fp8\",\"weight_block_size\":[16,16]}");
    t[1] = (StT){ "model.layers.0.mlp.down_proj.weight_scale_inv", "BF16", 2, { 2, 2 }, sc, sizeof(sc) };
    write_tensors(dir, t, 2);
    m = NULL;
    TEST_ASSERT(src_model_open(&m, dir) != TN_OK && !m, "block scale shape mismatch refused");
    write_text(dir, "config.json", k_config);
    m = NULL;
    TEST_ASSERT(src_model_open(&m, dir) != TN_OK && !m, "F8_E4M3 without quantization_config refused");

    /* A linear of 4 outputs and no inputs, with one scale per output (fp8's
     * [4] and compressed-tensors' channel [4, 1]), is refused. */
    static const float four[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
    write_quant_config(dir, "{\"quant_method\":\"fp8\",\"weight_block_size\":[32,32]}");
    t[0] = (StT){ "model.layers.0.mlp.down_proj.weight", "F8_E4M3", 2, { 4, 0 }, w, 0 };
    t[1] = (StT){ "model.layers.0.mlp.down_proj.weight_scale_inv", "F32", 1, { 4, 0 }, four,
                  sizeof(four) };
    write_tensors(dir, t, 2);
    m = NULL;
    TEST_ASSERT(src_model_open(&m, dir) != TN_OK && !m, "fp8 linear of 0 inputs refused");
    write_quant_config(dir, "{\"quant_method\":\"compressed-tensors\",\"format\":"
                            "\"float-quantized\",\"config_groups\":{\"group_0\":{\"weights\":"
                            "{\"num_bits\":8,\"type\":\"float\",\"strategy\":\"channel\"}}}}");
    t[1] = (StT){ "model.layers.0.mlp.down_proj.weight_scale", "F32", 2, { 4, 1 }, four,
                  sizeof(four) };
    write_tensors(dir, t, 2);
    m = NULL;
    TEST_ASSERT(src_model_open(&m, dir) != TN_OK && !m,
                "compressed-tensors channel linear of 0 inputs refused");
}

/* src_model_id: the same directory twice gives one id; another model, a
 * changed shard byte, a changed config.json or tokenizer.json each give
 * another (the disk KV store keys checkpoints on it). */
/* compressed-tensors NVFP4 (nvfp4-pack-quantized): weight_packed U8
 * [out, in/2] with input 2i in the low nibble, weight_scale F8_E4M3
 * [out, in/16], weight_global_scale F32. The linear opens as one F16
 * "blk.0.ffn_down.weight" whose every value is code * (scale / global)
 * rounded once to F16 (within half an F16 ulp of the exact product), the
 * three scale tensors consumed; a weight_scale of the wrong shape is
 * refused. */
static void test_nvfp4(void) {
    const char *dir = make_dir("davros_st_nvfp4");
    static const float e2m1[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    static uint8_t pk[QL_N * QL_N / 2], sc[QL_N * QL_N / 16];
    static double want[QL_N][QL_N];
    const float glob = 3.0f;   /* 1/3 is not a power of two: every product rounds */
    for (int i = 0; i < QL_N * QL_N / 2; i++) pk[i] = (uint8_t)((i * 29 + 7) % 256);
    float e4m3[256];
    for (int c = 0; c < 256; c++) {
        const int e = (c >> 3) & 15, mm = c & 7;
        float v = e ? (1.0f + mm / 8.0f) * ldexpf(1.0f, e - 7) : mm * ldexpf(1.0f, -9);
        e4m3[c] = (c & 0x80) ? -v : v;
    }
    for (int i = 0; i < QL_N * QL_N / 16; i++) {
        sc[i] = (uint8_t)(0x30 + (i * 11) % 40);   /* E4M3 0.5 .. 30, finite */
        if (i % 7 == 0) sc[i] |= 0x80;             /* and some negative */
    }
    for (int j = 0; j < QL_N; j++)
        for (int k = 0; k < QL_N; k++) {
            const uint8_t b = pk[(j * QL_N + k) / 2], nib = (uint8_t)(k % 2 ? b >> 4 : b & 15);
            const double code = (nib & 8 ? -1.0 : 1.0) * e2m1[nib & 7];
            want[j][k] = code * ((double)e4m3[sc[j * (QL_N / 16) + k / 16]] / glob);
        }
    write_quant_config(dir, "{\"quant_method\":\"compressed-tensors\",\"format\":"
                            "\"nvfp4-pack-quantized\",\"config_groups\":{\"group_0\":{\"weights\":"
                            "{\"num_bits\":4,\"group_size\":16,\"type\":\"float\",\"strategy\":"
                            "\"tensor_group\",\"symmetric\":true},\"targets\":[\"Linear\"]}}}");
    static float gs[1], is[1];
    gs[0] = glob;
    is[0] = 2.0f;
    StT t[4] = {
        { "model.layers.0.mlp.down_proj.weight_packed", "U8", 2, { QL_N, QL_N / 2 }, pk,
          sizeof(pk) },
        { "model.layers.0.mlp.down_proj.weight_scale", "F8_E4M3", 2, { QL_N, QL_N / 16 }, sc,
          sizeof(sc) },
        { "model.layers.0.mlp.down_proj.weight_global_scale", "F32", 1, { 1, 0 }, gs, sizeof(gs) },
        { "model.layers.0.mlp.down_proj.input_global_scale", "F32", 1, { 1, 0 }, is, sizeof(is) },
    };
    write_tensors(dir, t, 4);
    SrcModel *m = NULL;
    TEST_ASSERT_EQ(src_model_open(&m, dir), TN_OK, "NVFP4 directory opens");
    if (m) {
        const GGUFTensor *d = gguf_find_tensor(src_model_header(m), "blk.0.ffn_down.weight");
        TEST_ASSERT(d && d->type == GGUF_TYPE_F16 && d->dims[0] == QL_N && d->dims[1] == QL_N,
                    "NVFP4 down_proj: F16 [64 in, 64 out]");
        int ok = d != NULL, nonzero = 0;
        for (int j = 0; ok && j < QL_N; j++)
            for (int k = 0; k < QL_N; k++) {
                const double got = tn_f16_to_f32(((const uint16_t *)d->data)[j * QL_N + k]);
                const double w = want[j][k];
                /* half an F16 ulp of w (2^-11 relative; 2^-25 absolute below 2^-14) */
                const double tol = fabs(w) >= 0x1p-14 ? fabs(w) * 0x1p-11 : 0x1p-25;
                ok &= fabs(got - w) <= tol;
                nonzero += got != 0.0;
            }
        TEST_ASSERT(ok && nonzero > QL_N * QL_N / 2,
                    "NVFP4: each F16 is code * scale / global, rounded once");
        TEST_ASSERT_EQ(src_model_n_tensors(m), (size_t)1, "the three scales consumed");
    }
    src_model_close(m);
    t[1].shape[1] = QL_N / 32;
    t[1].bytes = sizeof(sc) / 2;
    write_tensors(dir, t, 4);
    m = NULL;
    TEST_ASSERT(src_model_open(&m, dir) != TN_OK && !m,
                "an NVFP4 scale of the wrong shape refused");
    src_model_close(m);
    write_quant_config(dir, "{\"quant_method\":\"modelopt\",\"quant_algo\":\"NVFP4\"}");
    char msg[2048];
    m = NULL;
    TEST_ASSERT(open_capture(&m, dir, msg, sizeof(msg)) != TN_OK && !m,
                "a ModelOpt checkpoint refused");
#if !defined(_WIN32)
    TEST_ASSERT(strstr(msg, "ModelOpt") != NULL, "the refusal names ModelOpt");
#endif
    src_model_close(m);
}

static uint64_t dir_id(const char *dir) {
    SrcModel *m = NULL;
    uint64_t id = 0;
    if (src_model_open(&m, dir) == TN_OK) id = src_model_id(m);
    src_model_close(m);
    return id;
}

static void test_model_id(void) {
    const char *dir = make_dir("davros_st_id");
    write_text(dir, "config.json", k_config);
    write_text(dir, "tokenizer.json", k_tokenizer);
    write_text(dir, "tokenizer_config.json", k_tok_config);
    write_shard(dir, "model.safetensors", 0, 11, "BF16");
    uint64_t a = dir_id(dir);
    TEST_ASSERT(a != 0 && a == dir_id(dir), "same directory, same id");

    char p[1024];
    snprintf(p, sizeof(p), "%s/model.safetensors", dir);
    FILE *f = fopen(p, "r+b");
    TEST_ASSERT(f != NULL, "shard reopened");
    if (!f) return;
    fseek(f, -2, SEEK_END);
    uint16_t v = bf16(77.0f);
    fwrite(&v, 2, 1, f);
    fclose(f);
    uint64_t b = dir_id(dir);
    TEST_ASSERT(b != 0 && b != a, "a changed shard byte changes the id");

    write_shard(dir, "model.safetensors", 0, 11, "BF16");
    TEST_ASSERT_EQ(dir_id(dir), a, "restored shard, original id");
    char cfg[1024];
    snprintf(cfg, sizeof(cfg), "%s", k_config);
    char *q = strstr(cfg, "\"rope_theta\":10000");
    memcpy(q, "\"rope_theta\":10001", strlen("\"rope_theta\":10001"));
    write_text(dir, "config.json", cfg);
    uint64_t c = dir_id(dir);
    TEST_ASSERT(c != 0 && c != a, "a changed config.json changes the id");
    write_text(dir, "config.json", k_config);
    write_text(dir, "tokenizer_config.json",
               "{\"bos_token\":\"<|im_start|>\",\"eos_token\":\"<|im_end|>\","
               "\"chat_template\":\"{{ messages }}!\"}");
    uint64_t t = dir_id(dir);
    TEST_ASSERT(t != 0 && t != a, "a changed chat template changes the id");

    const char *other = make_dir("davros_st_id2");
    write_text(other, "config.json", k_config);
    write_text(other, "tokenizer.json", k_tokenizer);
    write_text(other, "tokenizer_config.json", k_tok_config);
    write_shard(other, "model.safetensors", 0, 11, "BF16");
    TEST_ASSERT_EQ(dir_id(other), a, "a copy of the files, the same id");
    write_shard(other, "model.safetensors", 0, 11, "F16");
    uint64_t o = dir_id(other);
    TEST_ASSERT(o != 0 && o != a, "another model (F16 weights) gets another id");
}

/* The tokenizer pre-tokenizer pipeline: known pipelines load under their
 * llama.cpp names; one step added, dropped or reconfigured is refused (each
 * of these gave other ids than HF tokenizers 0.22.2 when it loaded). */
#define LLAMA_RX                                                                                   \
    "\"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?\\\\p{L}+|\\\\p{N}{1,3}| "      \
    "?[^\\\\s\\\\p{L}\\\\p{N}]+[\\\\r\\\\n]*|\\\\s*[\\\\r\\\\n]+|\\\\s+(?!\\\\S)|\\\\s+\""
#define BL(aps, rx) "{\"type\":\"ByteLevel\",\"add_prefix_space\":" aps ",\"trim_offsets\":true," \
                    "\"use_regex\":" rx "}"
#define SPLIT(beh) "{\"type\":\"Split\",\"pattern\":{\"Regex\":" LLAMA_RX "},\"behavior\":\"" \
                   beh "\",\"invert\":false}"
#define DIGITS "{\"type\":\"Digits\",\"individual_digits\":true}"
#define SEQ(a) "{\"type\":\"Sequence\",\"pretokenizers\":[" a "]}"

/* src_model_open of the llama directory with pre_tokenizer pre and
 * normalizer norm (JSON text); the tokenizer.ggml.pre it gets, "" when it
 * is refused. */
static const char *pre_of(const char *dir, const char *norm, const char *pre) {
    static char got[64];
    char tj[2048];
    const char *at = strstr(k_tokenizer, "\"pre_tokenizer\"");
    const char *end = strstr(k_tokenizer, ",\"post_processor\"");
    snprintf(tj, sizeof(tj), "%.*s\"normalizer\":%s,\"pre_tokenizer\":%s%s",
             (int)(at - k_tokenizer), k_tokenizer, norm, pre, end);
    write_text(dir, "tokenizer.json", tj);
    SrcModel *m = NULL;
    got[0] = '\0';
    if (src_model_open(&m, dir) == TN_OK) {
        const char *p = gguf_meta_str(src_model_header(m), "tokenizer.ggml.pre");
        snprintf(got, sizeof(got), "%s", p ? p : "(none)");
    }
    src_model_close(m);
    return got;
}

static void test_pretokenizer_pipeline(void) {
    const char *dir = make_dir("davros_st_pre");
    write_text(dir, "config.json", k_config);
    write_text(dir, "tokenizer_config.json", k_tok_config);
    write_shard(dir, "model.safetensors", 0, 11, "BF16");
    TEST_ASSERT(strcmp(pre_of(dir, "null", SEQ(DIGITS "," BL("false", "true"))), "smollm") == 0,
                "SmolLM2 pipeline: smollm");
    TEST_ASSERT(strcmp(pre_of(dir, "null", BL("false", "true")), "gpt-2") == 0,
                "ByteLevel alone: gpt-2");
    TEST_ASSERT(strcmp(pre_of(dir, "null", SEQ(SPLIT("Isolated") "," BL("false", "false"))),
                       "llama-bpe") == 0,
                "Llama 3 pipeline: llama-bpe");
    TEST_ASSERT(strcmp(pre_of(dir, "{\"type\":\"NFC\"}",
                              SEQ(SPLIT("Isolated") "," BL("false", "false"))),
                       "llama-bpe") == 0,
                "NFC normalizer accepted");

    TEST_ASSERT(*pre_of(dir, "null",
                        SEQ("{\"type\":\"Punctuation\",\"behavior\":\"Isolated\"}," DIGITS
                            "," BL("false", "true"))) == '\0',
                "extra Punctuation step refused");
    TEST_ASSERT(*pre_of(dir, "null", SEQ(DIGITS "," BL("true", "true"))) == '\0',
                "ByteLevel add_prefix_space true refused");
    TEST_ASSERT(*pre_of(dir, "null", SEQ(SPLIT("Removed") "," BL("false", "false"))) == '\0',
                "Split behavior Removed refused");
    TEST_ASSERT(*pre_of(dir, "null",
                        SEQ(SPLIT("Isolated") "," DIGITS "," BL("false", "false"))) == '\0',
                "Llama Split + Digits refused");
    TEST_ASSERT(*pre_of(dir, "{\"type\":\"Lowercase\"}", BL("false", "true")) == '\0',
                "a Lowercase normalizer on byte-level BPE refused");
    TEST_ASSERT(*pre_of(dir, "null",
                        SEQ("{\"type\":\"Digits\",\"individual_digits\":true,\"x\":1},"
                            BL("false", "true"))) == '\0',
                "an unknown field refused");
#define PREPEND_NORM(rep) "{\"type\":\"Sequence\",\"normalizers\":[{\"type\":\"Prepend\"," \
    "\"prepend\":\"\u2581\"}," rep "]}"
#define SPACE_REP "{\"type\":\"Replace\",\"pattern\":{\"String\":\" \"},\"content\":\"\u2581\"}"
    TEST_ASSERT(strcmp(pre_of(dir, PREPEND_NORM(SPACE_REP), "null"), "davros-spm-bpe") == 0,
                "no pre-tokenizer, Prepend + Replace normalizer (Zamba2): davros-spm-bpe");
    TEST_ASSERT(*pre_of(dir, "{\"type\":\"Sequence\",\"normalizers\":[" SPACE_REP "]}", "null") ==
                    '\0',
                "the Replace without the Prepend refused");
    TEST_ASSERT(*pre_of(dir, PREPEND_NORM(SPACE_REP), BL("false", "true")) == '\0',
                "the Prepend normalizer before a ByteLevel pre-tokenizer refused");
#undef PREPEND_NORM
#undef SPACE_REP
}

static void test_refusals(void) {
    const char *dir = make_dir("davros_st_bad");
    write_text(dir, "config.json", k_config);
    write_shard(dir, "model.safetensors", 0, 11, "I8");
    SrcModel *m = NULL;
    TEST_ASSERT(src_model_open(&m, dir) != TN_OK && !m, "I8 safetensors refused");
    write_shard(dir, "model.safetensors", 0, 11, "BF16");
    char cfg[1024];
    snprintf(cfg, sizeof(cfg), "%s", k_config);
    char *p = strstr(cfg, "\"llama\"");
    memcpy(p, "\"bloom\"", 7);
    write_text(dir, "config.json", cfg);
    TEST_ASSERT(src_model_open(&m, dir) != TN_OK && !m, "unknown model_type refused");
    /* A config whose expert count exceeds the layer table. */
    snprintf(cfg, sizeof(cfg), "%s", k_config);
    p = strstr(cfg, "\"tie_word_embeddings\"");
    memmove(p + 40, p, strlen(p) + 1);
    memcpy(p, "\"num_experts\":2,\"num_experts_per_tok\":3,", 40);
    write_text(dir, "config.json", cfg);
    TEST_ASSERT(src_model_open(&m, dir) != TN_OK && !m,
                "num_experts_per_tok > num_experts refused");
    /* config.json values that would allocate without bound or divide by zero. */
    static const char *const bad_cfg[][2] = {
        { "\"vocab_size\":8", "\"vocab_size\":2000000000" },
        { "\"vocab_size\":8", "\"vocab_size\":9" }, /* more ids than embedding rows */
        { "\"rope_theta\":10000",
          "\"rope_theta\":10000,\"rope_scaling\":{\"rope_type\":\"llama3\",\"factor\":8,"
          "\"low_freq_factor\":1,\"high_freq_factor\":1}" },
        { "\"rope_theta\":10000",
          "\"rope_theta\":10000,\"rope_scaling\":{\"rope_type\":\"llama3\",\"factor\":-1}" },
        { "\"rope_theta\":10000",
          "\"rope_theta\":10000,\"rope_scaling\":{\"rope_type\":\"linear\",\"factor\":0}" },
    };
    for (size_t i = 0; i < sizeof(bad_cfg) / sizeof(bad_cfg[0]); i++) {
        char c2[1024];
        const char *at = strstr(k_config, bad_cfg[i][0]);
        snprintf(c2, sizeof(c2), "%.*s%s%s", (int)(at - k_config), k_config, bad_cfg[i][1],
                 at + strlen(bad_cfg[i][0]));
        write_text(dir, "config.json", c2);
        m = NULL;
        TEST_ASSERT(src_model_open(&m, dir) != TN_OK && !m, bad_cfg[i][1]);
        src_model_close(m);
    }
#if !defined(_WIN32)   /* Windows has no FIFOs */
    /* A FIFO as a shard or a tokenizer file is refused, not opened (an
     * open would wait for a writer forever). */
    write_text(dir, "config.json", k_config);
    char fp[1024];
    snprintf(fp, sizeof(fp), "%s/model.safetensors", dir);
    unlink(fp);
    TEST_ASSERT(mkfifo(fp, 0600) == 0, "fifo made");
    m = NULL;
    TEST_ASSERT(src_model_open(&m, dir) != TN_OK && !m, "a FIFO shard is refused");
    src_model_close(m);
    unlink(fp);
    write_shard(dir, "model.safetensors", 0, 11, "BF16");
    write_text(dir, "tokenizer.json", k_tokenizer);
    snprintf(fp, sizeof(fp), "%s/tokenizer.model", dir);
    TEST_ASSERT(mkfifo(fp, 0600) == 0, "fifo made");
    m = NULL;
    TEST_ASSERT(src_model_open(&m, dir) != TN_OK && !m, "a FIFO tokenizer.model is refused");
    src_model_close(m);
    unlink(fp);
    snprintf(fp, sizeof(fp), "%s/tokenizer.json", dir);
    unlink(fp);
    TEST_ASSERT(mkfifo(fp, 0600) == 0, "fifo made");
    m = NULL;
    TEST_ASSERT(src_model_open(&m, dir) != TN_OK && !m, "a FIFO tokenizer.json is refused");
    src_model_close(m);
    unlink(fp);
    write_text(dir, "tokenizer.json", k_tokenizer);
    m = NULL;
    TEST_ASSERT_EQ(src_model_open(&m, dir), TN_OK, "loads again once the FIFOs are gone");
    src_model_close(m);
#endif
    m = NULL;

    write_text(dir, "config.json", "{\"model_type\":\"llama\",\"hidden_size\":4}");
    TEST_ASSERT(src_model_open(&m, dir) != TN_OK && !m, "incomplete config refused");
    write_text(dir, "config.json", "[1]");
    TEST_ASSERT(src_model_open(&m, dir) != TN_OK && !m, "non-object config refused");
}

int main(void) {
    printf("=== safetensors / Hugging Face source tests ===\n");
    RUN_TEST(test_valid_header);
    RUN_TEST(test_hostile_headers);
    RUN_TEST(test_hf_directory);
    RUN_TEST(test_llama_permute);
    RUN_TEST(test_mistral_sliding_window);
    RUN_TEST(test_starcoder2_directory);
    RUN_TEST(test_zamba2_directory);
    RUN_TEST(test_shards);
    RUN_TEST(test_sentencepiece);
    RUN_TEST(test_gpt_oss_mxfp4);
    RUN_TEST(test_awq);
    RUN_TEST(test_gptq);
    RUN_TEST(test_gptq_act_order);
    RUN_TEST(test_fp8);
    RUN_TEST(test_nvfp4);
    RUN_TEST(test_model_id);
    RUN_TEST(test_pretokenizer_pipeline);
    RUN_TEST(test_refusals);
    TEST_SUMMARY();
}
