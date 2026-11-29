#ifndef DAVROS_CLI_EVAL_CMD_H
#define DAVROS_CLI_EVAL_CMD_H

/*
 * cli/eval_cmd — `davros --model M --eval-vectors tests/eval/<m>.json`
 * (ROADMAP 1.8, 2026-11-29): checks the loaded model against a reference
 * engine's top-logprob vectors (eval/logprob_vectors.h) and prints, per
 * case and over all of them, whether davros's prompt token ids match and
 * the KL and top-1 agreement of its decode and prefill paths. Exit status
 * 0 when everything is within the fixture's limits, 1 otherwise, 130 when
 * Ctrl-C stopped it. docs/EVAL.md describes the fixtures.
 */

#include "cli/args.h"
#include "cli/cli_app.h"

typedef struct {
    const CliArgs            *args;
    const Config             *cfg;
    const TransformerWeights *w;
    RunState                 *s;
    const MoEConfig          *mc;
    Tokenizer                *t;
    ThreadPool               *tp;
    int                       rc;   /* set by the job */
} EvalVectorsRun;

/* The CliModeFn for cli_app_run; arg is an EvalVectorsRun. */
int eval_vectors_mode(CliApp *app, void *arg);

#endif /* DAVROS_CLI_EVAL_CMD_H */
