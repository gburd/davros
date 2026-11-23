#ifndef DAVROS_QUANT_FIT_PLAN_H
#define DAVROS_QUANT_FIT_PLAN_H

/*
 * quant/fit_plan: the fit mode's choice of one option per item under a cost
 * budget (docs/design/fit-quantization.md, "The mode" step 4).
 *
 * The method is LookAtMyQuant's knapsack() (compiler.py; MIT, Copyright (c)
 * 2026 Shin Megami Boson; see NOTICE), ported so the same groups and budget
 * give the same choice: a multiple-choice knapsack solved by dynamic
 * programming over the cost, discretized into `cells` steps of the room the
 * cheapest plan leaves.  Costs are rounded up to whole steps, so the chosen
 * plan never costs more than the budget.
 */

#include <stddef.h>

/* One option of an item: what it costs (bytes, bits: any unit the budget
 * uses) and the loss it adds (a KL, or the proxy's estimate of one). */
typedef struct {
    double cost;
    double loss;
} FitOption;

/* One item: its options (at most FIT_MAX_OPTIONS). */
#define FIT_MAX_OPTIONS 16
typedef struct {
    const FitOption *opt;
    int n_opt;
} FitGroup;

/* LookAtMyQuant's default resolution. */
#define FIT_KNAPSACK_CELLS 100000

/* Picks one option per group (choice[i] indexes groups[i].opt) with the
 * least summed loss whose summed cost is at most budget.  Ties go to the
 * earlier option, as in the original.  Returns 0, -1 when even the cheapest
 * options exceed the budget (*short_by gets by how much, if not NULL), -2 on
 * a bad argument or no memory.  Memory: n * (cells + 1) bytes. */
int fit_knapsack(const FitGroup *groups, int n, double budget, int cells, int *choice,
                 double *short_by);

#endif /* DAVROS_QUANT_FIT_PLAN_H */
