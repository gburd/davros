/*
 * tests/test_fit_plan.c: quant/fit_plan.h.  fit_knapsack() makes the same
 * choice as LookAtMyQuant's knapsack() on its published SmolLM2-360M
 * measurements (224 matrices x 8 options, four budgets: tests/
 * fit_knapsack_gen.h, written by tools/fit_knapsack_ref.py from the
 * original function); the plan stays within the budget; a budget below the
 * cheapest plan is refused with the shortfall.
 */
#include "test_harness.h"
#include "quant/fit_plan.h"

#include "fit_knapsack_gen.h"

static FitOption g_opt[FK_ITEMS][FK_OPTS];
static FitGroup g_groups[FK_ITEMS];

static void setup(void) {
    for (int i = 0; i < FK_ITEMS; i++) {
        for (int o = 0; o < FK_OPTS; o++) {
            g_opt[i][o].cost = fk_cost[i][o];
            g_opt[i][o].loss = fk_loss[i][o];
        }
        g_groups[i].opt = g_opt[i];
        g_groups[i].n_opt = FK_OPTS;
    }
}

static void test_same_choice_as_lookatmyquant(void) {
    static int choice[FK_ITEMS];
    for (int b = 0; b < FK_BUDGETS; b++) {
        int rc = fit_knapsack(g_groups, FK_ITEMS, fk_budget[b], FIT_KNAPSACK_CELLS, choice, NULL);
        int same = rc == 0;
        double cost = 0;
        for (int i = 0; i < FK_ITEMS && same; i++) {
            same = choice[i] == fk_choice[b][i];
            cost += fk_cost[i][choice[i]];
        }
        printf("  budget %d: %s, cost %.6g of %.6g\n", b, same ? "same choice" : "DIFFERENT", cost,
               fk_budget[b]);
        TEST_ASSERT(same, "same choice as knapsack()");
        TEST_ASSERT(cost <= fk_budget[b], "within the budget");
    }
}

static void test_too_small(void) {
    int choice[2];
    FitOption a[2] = { { 10, 1 }, { 20, 0 } }, b[1] = { { 5, 0 } };
    FitGroup g[2] = { { a, 2 }, { b, 1 } };
    double short_by = 0;
    TEST_ASSERT(fit_knapsack(g, 2, 14, 1000, choice, &short_by) == -1 && short_by == 1.0,
                "below the cheapest plan: refused, 1 short");
    TEST_ASSERT(fit_knapsack(g, 2, 25, 1000, choice, NULL) == 0 && choice[0] == 1 && choice[1] == 0,
                "room for the better option: taken");
    TEST_ASSERT(fit_knapsack(g, 2, 24.9, 1000, choice, NULL) == 0 && choice[0] == 0,
                "no room: the cheap option");
}

int main(void) {
    printf("=== quant/fit_plan ===\n");
    setup();
    RUN_TEST(test_same_choice_as_lookatmyquant);
    RUN_TEST(test_too_small);
    TEST_SUMMARY();
}
