#ifndef DAVROS_CLI_FIT_CMD_H
#define DAVROS_CLI_FIT_CMD_H

/*
 * cli/fit_cmd: --fit at load (quant/fit.h).  Before main() loads the
 * model, fit_cmd_prepare turns --model <high-precision source> into the
 * path of a cached GGUF quantized to fit the budget, writing it when the
 * cache has none; main() then loads that file as any --model.
 */

#include "cli/args.h"
#include "threading/thread_pool.h"

#include <stdint.h>

/* What the run's /v1/config reports under features.fit (NULL fields when
 * --fit is off). */
typedef struct {
    int on;
    char budget[128]; /* "auto: 5.21 GB of RAM" or "6.00 GB" */
    const char *target; /* "ram", "vram", "disk" */
    const char *codes;
    const char *sensitivity; /* "proxy", "measured+proxy", "lookatmyquant", "lookatmyquant+proxy" */
    int approximate; /* LookAtMyQuant options mapped to the nearest K-quant */
    int calib; /* the file's trellis tensors were encoded by LDLQ on --fit-calib */
    char source[512]; /* the --model the user gave */
    char file[1400]; /* the cached GGUF that runs */
    int cached; /* 1: found in the cache, 0: written by this run */
    char plan[256]; /* "Q4_K 120, Q6_K 70, ..." */
    double seconds; /* time to plan and write (0 when cached) */
    long long cache_mb; /* what the fitted files may take (--fit-cache-mb) */
} FitInfo;

/* The run's fit, for /v1/config. */
const FitInfo *fit_cmd_info(void);

/* When args->fit is set: plans, writes (or finds) the cached file and
 * points args->model_path at it.  tp: the run's SIMD pool.  0, or -1 with
 * the reason printed (the run must stop). */
int fit_cmd_prepare(CliArgs *args, ThreadPool *tp);

/* --fit-measure <text>: measures every tensor of the high-precision
 * --model (quant/fit_measure.h) and writes the measurement next to the
 * source (davros-sens-<source>-<codes>-<imatrix>-<text>-<chunks>x<ctx>-
 * m<version>.json), where --fit finds it; a stopped run with the same text
 * and chunks resumes from its .partial file.  The process exit code. */
int fit_measure_mode(CliArgs *args, ThreadPool *tp);

/* --fit-show <file> as a command (argv[1]); the exit code.  quantize_cmd-
 * style: runs before the regular flags. */
int fit_show_wanted(int argc, char **argv);
int fit_show_run(int argc, char **argv);

#endif /* DAVROS_CLI_FIT_CMD_H */
