/*
 * tests/test_eval_vectors.c — the logprob-vector checker (ROADMAP 1.8).
 *
 * Without a model: the row score (KL over the reference's top-k plus the
 * rest, top-1 agreement and margin), the limits, and the fixture loader's
 * refusals. With models/smollm2-q8_0.gguf (or DAVROS_TEST_MODEL): a
 * fixture built from davros's own logits passes with KL ~0 on both paths,
 * and one with a single row's top-1 swapped is reported as a disagreement.
 */
#include "test_harness.h"
#include "cli/model_load.h"
#include "eval/logprob_vectors.h"
#include "math/simd_dispatch.h"
#include "sampling/logprob.h"
#include "threading/thread_pool.h"
#include "transformer/forward.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Reference rows as log-softmax of logits, the top k by value. */
static void ref_from_logits(const float *logits, int n, int k, EvalTop *ref) {
    double lse = logprob_logsumexp(logits, n);
    int ids[LOGPROB_TOP_MAX];
    int got = logprob_top_k(logits, n, k, ids);
    for (int j = 0; j < k; j++) {
        ref[j].id = j < got ? ids[j] : -1;
        ref[j].lp = j < got ? (float)((double)logits[ids[j]] - lse) : 0.0f;
    }
}

static void test_row_score(void) {
    float lg[8] = { 2.0f, 1.0f, 0.5f, -1.0f, -2.0f, -3.0f, 0.0f, 1.5f };
    EvalTop ref[4];
    ref_from_logits(lg, 8, 4, ref);
    EvalRowScore r;
    TEST_ASSERT(eval_row_score(lg, 8, ref, 4, &r) == 0, "scores");
    TEST_ASSERT(r.kl < 1e-6 && r.top1 == 0 && r.gap == 0.0,
                "same distribution: KL 0, top-1 agrees");

    /* davros prefers id 7 (the reference's second): KL > 0, margin = lp0 - lp1. */
    float lg2[8];
    memcpy(lg2, lg, sizeof(lg));
    lg2[7] = 3.0f;
    TEST_ASSERT(eval_row_score(lg2, 8, ref, 4, &r) == 0, "scores the shifted row");
    TEST_ASSERT(r.top1 == 7 && r.kl > 0.01, "a different top-1 and a positive KL");
    TEST_ASSERT_FLOAT_EQ(r.gap, (double)ref[0].lp - (double)ref[1].lp, 1e-6,
                         "margin to davros's pick");

    /* The KL over top-k + rest equals the full KL when k covers the vocabulary. */
    EvalTop full[8];
    ref_from_logits(lg, 8, 8, full);
    double lse1 = logprob_logsumexp(lg, 8), lse2 = logprob_logsumexp(lg2, 8), kl = 0.0;
    for (int i = 0; i < 8; i++) {
        double p = exp(lg[i] - lse1), q = exp(lg2[i] - lse2);
        kl += p * log(p / q);
    }
    TEST_ASSERT(eval_row_score(lg2, 8, full, 8, &r) == 0, "scores with k = vocabulary");
    TEST_ASSERT_FLOAT_EQ(r.kl, kl, 1e-6, "top-k KL == full KL when k covers the vocabulary");
    EvalRowScore r4;
    TEST_ASSERT(eval_row_score(lg2, 8, ref, 4, &r4) == 0 && r4.kl <= r.kl + 1e-12,
                "top-4 + rest is a lower bound of the full KL");

    /* k below the vocabulary, worked by hand: the reference puts 0.5 and 0.3
     * on its top 2 (0.2 on the rest), davros 0.5, 0.45 and 0.05 on the rest,
     * so KL = 0.3 ln(0.3/0.45) + 0.2 ln(0.2/0.05) = 0.155619; without the
     * rest bucket it would be negative. */
    EvalTop top2[2] = { { 0, (float)log(0.5) }, { 1, (float)log(0.3) } };
    float q4[4] = { (float)log(0.5), (float)log(0.45), (float)log(0.025), (float)log(0.025) };
    TEST_ASSERT(eval_row_score(q4, 4, top2, 2, &r) == 0, "scores a top-2 row");
    TEST_ASSERT_FLOAT_EQ(r.kl, 0.155619, 1e-5, "the rest of the vocabulary is one outcome");

    /* davros's top-1 outside the reference's top-k: an infinite margin. */
    float lg3[8];
    memcpy(lg3, lg, sizeof(lg));
    lg3[5] = 9.0f;
    TEST_ASSERT(eval_row_score(lg3, 8, ref, 4, &r) == 0 && r.top1 == 5 && isinf(r.gap),
                "a pick outside the reference's top-k");

    float bad[8];
    memcpy(bad, lg, sizeof(lg));
    bad[2] = NAN;
    TEST_ASSERT(eval_row_score(bad, 8, ref, 4, &r) != 0, "a NaN logit is refused");
}

static void test_stats(void) {
    EvalVectors ev;
    memset(&ev, 0, sizeof(ev));
    ev.lim_mean_kl = 0.01;
    ev.lim_max_kl = 0.05;
    ev.lim_top1 = 0.9;
    EvalStats st;
    memset(&st, 0, sizeof(st));
    TEST_ASSERT(!eval_stats_pass(&st, &ev, 1) && !eval_stats_pass(&st, &ev, 0),
                "no rows does not pass");
    EvalRowScore ok = { 0.001, 3, 0.0 }, off = { 0.04, 4, 0.2 }, too_far = { 0.06, 4, 0.2 };
    for (int i = 0; i < 9; i++) eval_stats_add(&st, &ok, i);
    eval_stats_add(&st, &off, 9);
    TEST_ASSERT(st.rows == 10 && st.agree == 9 && st.n_diff == 1 && st.diff_pos[0] == 9, "counted");
    TEST_ASSERT(st.max_kl_pos == 9 && eval_stats_pass(&st, &ev, 1), "9/10 within the limits");
    eval_stats_add(&st, &off, 10);
    TEST_ASSERT(!eval_stats_pass(&st, &ev, 1), "9/11 top-1 is below 90%");
    TEST_ASSERT(eval_stats_pass(&st, &ev, 0), "a case checks only the largest KL");
    EvalCase c;
    memset(&c, 0, sizeof(c));
    TEST_ASSERT(eval_case_pass(&st, &ev, &c), "a case without its own mean limit: max only");
    c.lim_mean_kl = 0.005;   /* the mean is 0.0081 */
    TEST_ASSERT(!eval_case_pass(&st, &ev, &c), "a case over its own mean_kl fails");
    c.lim_mean_kl = 0.02;
    TEST_ASSERT(eval_case_pass(&st, &ev, &c), "a case within its own mean_kl passes");
    eval_stats_add(&st, &too_far, 11);
    TEST_ASSERT(!eval_stats_pass(&st, &ev, 0) && !eval_case_pass(&st, &ev, &c),
                "a case over max_kl fails");
    /* outliers: the rows of largest KL leave the mean and max checks, not
     * the top-1 share. Rows: 9 x 0.001, 2 x 0.04, 0.06; then a second 0.06. */
    ev.lim_outliers = 1;
    TEST_ASSERT(eval_stats_pass(&st, &ev, 0) && eval_case_pass(&st, &ev, &c),
                "outliers 1: the one row over max_kl is left out");
    eval_stats_add(&st, &too_far, 12);
    TEST_ASSERT(!eval_stats_pass(&st, &ev, 0), "outliers 1: a second row over max_kl fails");
    double m, x;
    eval_stats_trimmed(&st, 2, &m, &x);
    TEST_ASSERT(fabs(x - 0.04) < 1e-12 && fabs(m - (9 * 0.001 + 2 * 0.04) / 11) < 1e-12,
                "the trimmed mean and max are those of the other rows");
    EvalStats a, b;
    memset(&a, 0, sizeof(a));
    memset(&b, 0, sizeof(b));
    for (int i = 0; i < 12; i++) {
        const EvalRowScore r = { 0.001 * (double)(i * 7 % 12), 3, 0.0 };
        eval_stats_add(i % 2 ? &a : &b, &r, i);
    }
    eval_stats_merge(&a, &b);
    int sorted = a.n_top == EVAL_MAX_OUTLIERS + 1 && fabs(a.top_kl[0] - 0.011) < 1e-12;
    for (int i = 1; i < a.n_top; i++) sorted &= a.top_kl[i] <= a.top_kl[i - 1];
    TEST_ASSERT(sorted, "merged stats keep the largest KLs, largest first");
}

static const char *write_tmp(const char *name, const char *body) {
    const char *p = tn_test_tmp(name);
    FILE *f = fopen(p, "wb");
    if (f) { fputs(body, f); fclose(f); }
    return p;
}

#define HDR_KEYS "\"format\":\"davros-logprob-vectors/1\",\"family\":\"t\",\"model\":\"m\"," \
                 "\"reference\":\"r\",\"vocab\":10,\"top_k\":2," \
                 "\"limits\":{\"mean_kl\":0.01,\"max_kl\":0.1,\"top1\":0.9},\"cases\":"
#define HDR "{" HDR_KEYS

static void test_loader(void) {
    EvalVectors ev;
    char err[256];
    const char *p = write_tmp("ev_ok.json",
                              HDR "[{\"name\":\"a\",\"text\":\"hi\",\"prompt_tokens\":2,"
                              "\"tokens\":[1,2,3],\"rows\":[[1,3,-0.1,4,-2.5],[2,5,-0.3]]}]}");
    TEST_ASSERT(eval_vectors_load(p, &ev, err, sizeof(err)) == 0, err);
    TEST_ASSERT(ev.n_cases == 1 && ev.cases[0].n_rows == 2 && ev.cases[0].row_pos[1] == 2 &&
                ev.cases[0].top[2].id == 5 && ev.cases[0].top[3].id == -1, "rows padded to top_k");
    TEST_ASSERT(ev.model_sha[0] == '\0', "no model_sha256_16MiB: none recorded");
    eval_vectors_free(&ev);
#define SHA "c0b7b8f052470a7c210b40a59029a540ec0c7488f0d03d916d5b2e3baf43f627"
#define CASE1 "[{\"name\":\"a\",\"text\":\"hi\",\"prompt_tokens\":2,\"tokens\":[1,2,3]," \
              "\"rows\":[[1,3,-0.1]]}]}"
    p = write_tmp("ev_sha.json", "{\"model_sha256_16MiB\":\"" SHA "\"," HDR_KEYS CASE1);
    TEST_ASSERT(eval_vectors_load(p, &ev, err, sizeof(err)) == 0 && strcmp(ev.model_sha, SHA) == 0,
                "the model's head hash is kept");
    eval_vectors_free(&ev);
    p = write_tmp("ev_sha.json", "{\"model_sha256_16MiB\":\"C0B7\"," HDR_KEYS CASE1);
    TEST_ASSERT(eval_vectors_load(p, &ev, err, sizeof(err)) != 0,
                "a malformed head hash is refused");
    p = write_tmp("ev_cm.json", HDR "[{\"name\":\"a\",\"text\":\"hi\",\"mean_kl\":0.002,"
                                "\"prompt_tokens\":2,\"tokens\":[1,2,3],\"rows\":[[1,3,-0.1]]}]}");
    TEST_ASSERT(eval_vectors_load(p, &ev, err, sizeof(err)) == 0 &&
                ev.cases[0].lim_mean_kl == 0.002, "a case's own mean_kl is read");
    eval_vectors_free(&ev);
    p = write_tmp("ev_cm.json", HDR "[{\"name\":\"a\",\"text\":\"hi\",\"mean_kl\":0,"
                                "\"prompt_tokens\":2,\"tokens\":[1,2,3],\"rows\":[[1,3,-0.1]]}]}");
    TEST_ASSERT(eval_vectors_load(p, &ev, err, sizeof(err)) != 0, "a case mean_kl of 0 is refused");
    p = write_tmp("ev_now.json", "{\"now\":\"2026-11-29\"," HDR_KEYS CASE1);
    TEST_ASSERT(eval_vectors_load(p, &ev, err, sizeof(err)) == 0 && ev.now == 1795910400LL,
                "now is the day's 00:00 UTC");
    eval_vectors_free(&ev);
    p = write_tmp("ev_now.json", "{\"now\":\"29 Nov 2026\"," HDR_KEYS CASE1);
    TEST_ASSERT(eval_vectors_load(p, &ev, err, sizeof(err)) != 0, "a now that is not a date");
#define LIM_OUT(n) "{\"format\":\"davros-logprob-vectors/1\",\"family\":\"t\",\"model\":\"m\"," \
                   "\"reference\":\"r\",\"vocab\":10,\"top_k\":2,\"limits\":{\"mean_kl\":0.01," \
                   "\"max_kl\":0.1,\"top1\":0.9,\"outliers\":" n "},\"cases\":" CASE1
    p = write_tmp("ev_out.json", LIM_OUT("2"));
    TEST_ASSERT(eval_vectors_load(p, &ev, err, sizeof(err)) == 0 && ev.lim_outliers == 2,
                "limits.outliers is read");
    eval_vectors_free(&ev);
    p = write_tmp("ev_out.json", LIM_OUT("8"));
    TEST_ASSERT(eval_vectors_load(p, &ev, err, sizeof(err)) != 0, "outliers over 7 is refused");
    p = write_tmp("ev_out.json", LIM_OUT("1.5"));
    TEST_ASSERT(eval_vectors_load(p, &ev, err, sizeof(err)) != 0, "outliers 1.5 is refused");
#undef LIM_OUT
    long long t = 0;
    TEST_ASSERT(eval_parse_day("1970-01-02", &t) == 0 && t == 86400, "the first day after 0");
    TEST_ASSERT(eval_parse_day("2024-02-29", &t) == 0 && t == 1709164800LL, "a leap day");
    TEST_ASSERT(eval_parse_day("2025-12-31", &t) == 0 && t == 1767139200LL, "a year's last day");
    static const char *const bad_days[] = { "2026-02-29", "1900-02-29", "2026-13-01", "2026-04-31",
                                            "1970-01-01", "2026-1-29", "2026-11-29Z", "+026-11-29",
                                            "2026/11/29", "" };
    for (size_t i = 0; i < sizeof(bad_days) / sizeof(bad_days[0]); i++)
        TEST_ASSERT(eval_parse_day(bad_days[i], &t) != 0, bad_days[i]);

    static const struct { const char *body, *why; } bad[] = {
        { HDR "[{\"name\":\"a\",\"text\":\"hi\",\"prompt_tokens\":2,\"tokens\":[1,2,12],"
          "\"rows\":[[1,3,-0.1]]}]}", "a token id past the vocabulary" },
        { HDR "[{\"name\":\"a\",\"text\":\"hi\",\"prompt_tokens\":2,\"tokens\":[1,2,3],"
          "\"rows\":[[2,3,-0.1],[1,3,-0.1]]}]}", "rows out of order" },
        { HDR "[{\"name\":\"a\",\"text\":\"hi\",\"prompt_tokens\":2,\"tokens\":[1,2,3],"
          "\"rows\":[[1,3,0.5]]}]}", "a positive log-probability" },
        { HDR "[{\"name\":\"a\",\"text\":\"hi\",\"messages\":[],\"prompt_tokens\":2,"
          "\"tokens\":[1,2,3],\"rows\":[[1,3,-0.1]]}]}", "both text and messages" },
        { HDR "[{\"name\":\"a\",\"text\":\"hi\",\"prompt_tokens\":2,\"tokens\":[1,2,3],"
          "\"rows\":[[1,3,-0.1,4,-1,5,-2]]}]}", "more alternatives than top_k" },
        { HDR "[{\"name\":\"a\",\"text\":\"hi\",\"reference_bos\":1,\"prompt_tokens\":2,"
          "\"tokens\":[1,2,3],\"rows\":[[1,3,-0.1]]}]}", "reference_bos on a text case" },
        { "{\"format\":\"other\"}", "another format" },
    };
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        p = write_tmp("ev_bad.json", bad[i].body);
        TEST_ASSERT(eval_vectors_load(p, &ev, err, sizeof(err)) != 0, bad[i].why);
    }
}

/* A fixture from davros's own decode logits: both paths agree with it,
 * and swapping one row's top two makes that row a disagreement. */
static void test_self_reference(const char *path) {
    ThreadPool *tp = threadpool_create(4);
    LoadedModel M;
    memset(&M, 0, sizeof(M));
    if (load_gguf_model(&M, path, true, 0, tp, false) != TN_OK) {
        printf("  (could not load %s) skipped\n", path);
        threadpool_destroy(tp);
        return;
    }
    enum { N = 40, K = 8 };
    const int vocab = M.config.vocab_size;
    static int toks[N];
    for (int i = 0; i < N; i++) toks[i] = 100 + (i * 37) % 900;
    EvalCase c;
    memset(&c, 0, sizeof(c));
    c.name = (char *)"self";
    c.tokens = toks;
    c.n_tokens = N;
    c.n_prompt = N / 2;
    c.n_rows = N - 1;
    c.row_pos = (int *)malloc((size_t)c.n_rows * sizeof(int));
    c.top = (EvalTop *)malloc((size_t)c.n_rows * K * sizeof(EvalTop));
    M.state->current_pos = 0;
    for (int p = 0; p < c.n_rows; p++) {
        const float *lg = transformer_forward(toks[p], p, &M.config, &M.weights, M.state,
                                              &M.moe_config, tp);
        c.row_pos[p] = p;
        ref_from_logits(lg, vocab, K, c.top + (size_t)p * K);
    }
    EvalStats st;
    TEST_ASSERT(eval_vectors_run_case(&c, K, EVAL_PATH_DECODE, &M.config, &M.weights, M.state,
                                      &M.moe_config, tp, NULL, &st) == TN_OK, "decode path runs");
    TEST_ASSERT(st.rows == N - 1 && st.agree == N - 1 && st.max_kl < 1e-6,
                "decode: its own vectors");
    TEST_ASSERT(eval_vectors_run_case(&c, K, EVAL_PATH_PREFILL, &M.config, &M.weights, M.state,
                                      &M.moe_config, tp, NULL, &st) == TN_OK, "prefill path runs");
    if (st.max_kl >= 1e-4) printf("  prefill max KL %.3g at %d\n", st.max_kl, st.max_kl_pos);
    TEST_ASSERT(st.rows == N - 1 && st.max_kl < 1e-4, "prefill: within 1e-4 of decode");

    EvalTop *row = c.top + (size_t)7 * K;
    EvalTop t = row[0];
    row[0] = row[1];
    row[1] = t;
    TEST_ASSERT(eval_vectors_run_case(&c, K, EVAL_PATH_DECODE, &M.config, &M.weights, M.state,
                                      &M.moe_config, tp, NULL, &st) == TN_OK,
                "decode path runs again");
    TEST_ASSERT(st.agree == N - 2 && st.n_diff == 1 && st.diff_pos[0] == 7,
                "the swapped row disagrees");
    free(c.row_pos);
    free(c.top);
    loaded_model_free(&M);
    threadpool_destroy(tp);
}

int main(void) {
    printf("=== eval: logprob vectors ===\n");
    RUN_TEST(test_row_score);
    RUN_TEST(test_stats);
    RUN_TEST(test_loader);
    const char *path = getenv("DAVROS_TEST_MODEL");
    if (!path || !*path) path = "models/smollm2-q8_0.gguf";
    FILE *f = fopen(path, "rb");
    if (f) {
        fclose(f);
        tn_simd_init();
        test_self_reference(path);
    } else {
        printf("  (no model at %s; set DAVROS_TEST_MODEL) model part skipped\n", path);
    }
    TEST_SUMMARY();
}
