#ifndef TN_LOGPROB_VECTORS_H
#define TN_LOGPROB_VECTORS_H

/*
 * eval/logprob_vectors.h — top-logprob vectors against a reference engine
 * (ROADMAP 1.8, 2026-11-29).
 *
 * A fixture (tests/eval/<model>.json, written by tools/eval_vectors.py from
 * llama.cpp) holds a few short cases for one model: the case's text or chat
 * messages, the token ids the reference engine gave them (the prompt, then
 * the reference's own greedy continuation), and at chosen positions the
 * reference's top-k log-probabilities of the next token. davros is checked
 * two ways on it:
 *
 *   - tokens: davros renders and tokenizes the case as its server does (raw
 *     text with the BOS rule of /v1/completions, or the chat template of
 *     /v1/chat/completions) and must give the reference's prompt ids;
 *   - logits: davros runs the reference's ids (so a tokenizer difference
 *     does not spill into the logits) through its decode path (one token a
 *     forward, as generation does) and its prefill path (rows of a prompt in
 *     batched passes), and each stored row is scored against the reference:
 *     KL(reference || davros) and whether the most likely token agrees.
 *
 * The KL is taken over the reference's top-k tokens plus one bucket for the
 * rest of the vocabulary, which is a lower bound of the full KL (merging
 * outcomes never raises a divergence); with k = 10 it misses only what the
 * two engines put on tokens outside the reference's top 10.
 */

#include "core/config.h"
#include "core/error.h"
#include "core/moe_config.h"
#include "core/run_state.h"
#include "core/weights.h"
#include "threading/thread_pool.h"

#include <stdatomic.h>
#include <stddef.h>

/* One alternative of a reference row: id -1 pads a row with fewer. */
typedef struct { int id; float lp; } EvalTop;

typedef struct {
    char   *name;
    char   *text;              /* raw text case, or NULL */
    int     n_messages;        /* chat case: its messages (0 for a text case) */
    char  **roles, **contents;
    int     n_prompt;          /* tokens[0..n_prompt) are the prompt's ids */
    int     reference_bos;     /* the reference put a BOS before a chat prompt whose
                                  template wrote none; davros's ids match tokens[1..) */
    int    *tokens;
    int     n_tokens;
    double  lim_mean_kl;       /* the case's own mean KL limit (0: none; "mean_kl" in the case),
                                  for a case with enough rows that its mean is stable */
    int     n_rows;            /* stored rows: row r follows tokens[0..row_pos[r]] */
    int    *row_pos;
    EvalTop *top;              /* [n_rows][top_k], most likely first */
} EvalCase;

typedef struct {
    char    *family, *model, *reference;
    int      vocab, top_k;
    int      ctx;              /* the reference's context size (0: not recorded); LongRoPE
                                  models pick their factors by it */
    char     model_sha[65];    /* hex SHA-256 of the model file's first 16 MiB ("": none) */
    long long now;             /* "now": the day the reference's chat template rendered
                                  (strftime_now), as Unix seconds of its 00:00 UTC; 0: not
                                  recorded (davros renders today) */
    double   lim_mean_kl, lim_max_kl, lim_top1;   /* the fixture's pass limits */
    int      lim_outliers;     /* "outliers" in limits: the rows of largest KL that the mean
                                  and max checks leave out, 0..EVAL_MAX_OUTLIERS (0: none) */
    EvalCase *cases;
    int      n_cases;
} EvalVectors;

/* Reads and checks a fixture. Returns 0, or -1 with the reason in err. */
int  eval_vectors_load(const char *path, EvalVectors *ev, char *err, size_t err_size);
void eval_vectors_free(EvalVectors *ev);

/* Pure (unit-tested): "YYYY-MM-DD" (1970-01-02 to 9999-12-31) as the Unix
 * seconds of its 00:00 UTC. Returns 0, or -1 for any other string. */
int  eval_parse_day(const char *s, long long *out);

/* One row's score: davros's logits against a reference row of k entries. */
typedef struct {
    double kl;        /* KL(reference || davros) over the top-k and the rest, >= 0 */
    int    top1;      /* davros's most likely token (over the whole vocabulary) */
    double gap;       /* the reference's lp of its own top-1 minus its lp of davros's
                         pick (0 when they agree; +inf when davros's pick is
                         outside the reference's top-k) */
} EvalRowScore;

/* Pure (unit-tested). Returns 0, or -1 on a NULL, empty or non-finite input. */
int eval_row_score(const float *logits, int vocab, const EvalTop *ref, int k, EvalRowScore *out);

/* Accumulated scores of one path over one case (or all of them). */
#define EVAL_MAX_DIFFS 3
#define EVAL_MAX_OUTLIERS 7
typedef struct {
    int    rows, agree;
    double sum_kl, max_kl;
    int    max_kl_pos;
    int    n_diff;                     /* disagreements; the first EVAL_MAX_DIFFS are in diff_* */
    int    diff_pos[EVAL_MAX_DIFFS];
    double diff_gap[EVAL_MAX_DIFFS];
    double top_kl[EVAL_MAX_OUTLIERS + 1];   /* the largest KLs, largest first */
    int    n_top;
} EvalStats;

void eval_stats_add(EvalStats *st, const EvalRowScore *r, int pos);
void eval_stats_merge(EvalStats *into, const EvalStats *from);
/* The mean and the largest KL of st's rows without the k of largest KL
 * (k <= EVAL_MAX_OUTLIERS); both 0 when no row is left. */
void eval_stats_trimmed(const EvalStats *st, int k, double *mean, double *max);
/* 1 when st is within ev's limits: every limit for a whole run (whole != 0),
 * only max_kl for one case (a case's mean and top-1 share over a few dozen
 * rows move with a single near tie). The mean and max checks leave out the
 * ev->lim_outliers rows of largest KL; the top-1 share counts every row. */
int  eval_stats_pass(const EvalStats *st, const EvalVectors *ev, int whole);
/* 1 when case c's stats are within the case's limits: max_kl, and its own
 * mean_kl when the case has one, both without the fixture's outliers. */
int  eval_case_pass(const EvalStats *st, const EvalVectors *ev, const EvalCase *c);

/* The bytes model_sha covers (tools/eval_vectors.py's sha256_head). */
#define EVAL_MODEL_SHA_BYTES ((size_t)16 << 20)

typedef enum { EVAL_PATH_DECODE = 0, EVAL_PATH_PREFILL = 1 } EvalPath;

/* Runs case c's tokens through one path from position 0 of s and scores
 * every stored row into *st. TN_ERR_UNSUPPORTED when the model has no
 * batched prefill path; TN_ERR_SOCKET_CREATE when a --remote-layers worker
 * failed; TN_OK with a partial *st when abort became non-zero. */
TernaryError eval_vectors_run_case(const EvalCase *c, int top_k, EvalPath path, const Config *cfg,
                                   const TransformerWeights *w, RunState *s, const MoEConfig *mc,
                                   ThreadPool *tp, const atomic_int *abort, EvalStats *st);

#endif /* TN_LOGPROB_VECTORS_H */
