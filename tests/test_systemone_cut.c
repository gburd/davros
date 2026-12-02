/*
 * tests/test_systemone_cut.c — laya's cut of a decision prompt
 * (api_systemone_laya_cut, ROADMAP 3.22), on hand-made token ids, with no
 * model: the head budget as llama.cpp's fill_task_laya cuts it, then the
 * state at decision.max_len as laya 0.4.15 build_sequence cuts it (its
 * first tokens for a text or object state, its last for a list), the
 * whole sequence to max_len, and a marker past max_len refused.
 */
#include "test_harness.h"
#include "api/systemone.h"
#include "transformer/encoder.h"

#include <stdlib.h>
#include <string.h>

enum { CLS = 1, SEP = 2, MASK = 3 };

/* [cls] question (q tokens) [sep] ([mask] option of len tokens) x n_opt
 * [sep] state (s tokens) [sep], into a heap array; ids of the question,
 * options and state are 100+, 200+ and 1000+ so a test can tell them
 * apart. */
static int *prompt(int q, int n_opt, int len, int s, int *n) {
    int *t = (int *)malloc((size_t)(4 + q + n_opt * (len + 1) + s) * sizeof(int));
    int o = 0;
    t[o++] = CLS;
    for (int i = 0; i < q; i++) t[o++] = 100 + i;
    t[o++] = SEP;
    for (int k = 0; k < n_opt; k++) {
        t[o++] = MASK;
        for (int i = 0; i < len; i++) t[o++] = 200 + k;
    }
    t[o++] = SEP;
    for (int i = 0; i < s; i++) t[o++] = 1000 + i;
    t[o++] = SEP;
    *n = o;
    return t;
}

static EncDecisionHead head(int max_head_tokens, int max_len) {
    EncDecisionHead d;
    memset(&d, 0, sizeof(d));
    d.mask_token_id = MASK;
    d.sep_token_id = SEP;
    d.max_head_tokens = max_head_tokens;
    d.max_len = max_len;
    return d;
}

/* The state ids the cut kept: the run between the options' [sep] and the
 * last [sep]. Returns their count and the first one in *first. */
static int kept_state(const int *t, int n, int *first) {
    int k = 0;
    *first = -1;
    for (int i = 0; i < n; i++)
        if (t[i] >= 1000) { if (*first < 0) *first = t[i]; k++; }
    return k;
}

static void test_no_max_len_keeps_the_state(void) {
    int n, mk[2];
    int *t = prompt(5, 2, 3, 3000, &n);
    const int n0 = n;
    EncDecisionHead d = head(256, 0);
    TEST_ASSERT(api_systemone_laya_cut(&t, &n, 2, mk, &d, 0) == 0, "cut runs");
    int first;
    TEST_ASSERT(n == n0 && kept_state(t, n, &first) == 3000 && first == 1000,
                "max_len 0: the whole state stays, as llama.cpp keeps it");
    TEST_ASSERT(mk[0] == 7 && mk[1] == 11 && t[mk[0]] == MASK && t[mk[1]] == MASK, "markers' rows");
    free(t);
}

static void test_text_state_cut_from_the_end(void) {
    int n, mk[2];
    int *t = prompt(5, 2, 3, 3000, &n);
    EncDecisionHead d = head(256, 1024);
    TEST_ASSERT(api_systemone_laya_cut(&t, &n, 2, mk, &d, 0) == 0, "text state: cut runs");
    /* Head: [cls] 5 [sep] + 2 x 4 + [sep] = 16 tokens, room 1024 - 16 - 1. */
    int first;
    const int kept = kept_state(t, n, &first);
    TEST_ASSERT(n == 1024 && kept == 1024 - 16 - 1 && first == 1000 && t[n - 1] == SEP,
                "text state: its first max_len - head - 1 tokens, then [sep]");
    free(t);
}

static void test_list_state_cut_from_the_start(void) {
    int n, mk[2];
    int *t = prompt(5, 2, 3, 3000, &n);
    EncDecisionHead d = head(256, 1024);
    TEST_ASSERT(api_systemone_laya_cut(&t, &n, 2, mk, &d, 1) == 0, "list state: cut runs");
    int first;
    const int kept = kept_state(t, n, &first);
    TEST_ASSERT(n == 1024 && kept == 1007 && first == 1000 + 3000 - 1007 && t[n - 2] == 1000 + 2999 &&
                    t[n - 1] == SEP,
                "list state: its last max_len - head - 1 tokens (the newest turns), then [sep]");
    free(t);
}

static void test_short_state_unchanged(void) {
    int n, mk[1];
    int *t = prompt(4, 1, 2, 50, &n);
    const int n0 = n;
    EncDecisionHead d = head(256, 1024);
    TEST_ASSERT(api_systemone_laya_cut(&t, &n, 1, mk, &d, 0) == 0 && n == n0,
                "a state that fits is not cut");
    free(t);
}

static void test_marker_past_max_len_refused(void) {
    /* 255 options of 4 tokens after a question cut to 8: the last marker
     * sits at row 10 + 254 x 5 = 1280, past max_len 1024. */
    int n, *mk = (int *)malloc(255 * sizeof(int));
    int *t = prompt(40, 255, 40, 10, &n);
    EncDecisionHead d = head(256, 1024);
    TEST_ASSERT(api_systemone_laya_cut(&t, &n, 255, mk, &d, 0) == 1 && n == 1024,
                "an option marker past max_len is refused (1), the prompt cut to max_len");
    EncDecisionHead d0 = head(256, 0);
    int n2, *t2 = prompt(40, 255, 40, 10, &n2);
    TEST_ASSERT(api_systemone_laya_cut(&t2, &n2, 255, mk, &d0, 0) == 0,
                "without max_len the same question runs");
    free(t);
    free(t2);
    free(mk);
}

static void test_bad_layout_refused(void) {
    int n, mk[2];
    int *t = prompt(3, 2, 2, 5, &n);
    t[n - 1] = 7;   /* no closing [sep] */
    EncDecisionHead d = head(256, 1024);
    int *before = t;
    TEST_ASSERT(api_systemone_laya_cut(&t, &n, 2, mk, &d, 0) == -1 && t == before,
                "a prompt without the layout is refused and left as it was");
    free(t);
}

int main(void) {
    printf("=== laya prompt cut (api/systemone.c) ===\n");
    RUN_TEST(test_no_max_len_keeps_the_state);
    RUN_TEST(test_text_state_cut_from_the_end);
    RUN_TEST(test_list_state_cut_from_the_start);
    RUN_TEST(test_short_state_unchanged);
    RUN_TEST(test_marker_past_max_len_refused);
    RUN_TEST(test_bad_layout_refused);
    TEST_SUMMARY();
}
