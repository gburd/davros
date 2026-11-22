#ifndef DAVROS_CLI_QUANTIZE_CMD_H
#define DAVROS_CLI_QUANTIZE_CMD_H

/*
 * cli/quantize_cmd: `davros --quantize in.gguf out.gguf --type Q4_K_M
 * [--tensor-type name=TYPE ...] [--imatrix file] [--pure]
 * [--allow-requantize] [--threads N]` (quant/requant.h), and
 * `davros --imatrix-collect` (quant/imatrix_collect.h).  Both run before
 * the regular flags are parsed: they load no model the usual way.
 */

/* 1 when argv asks for --quantize (argv[1]). */
int quantize_cmd_wanted(int argc, char **argv);

/* Runs it; the process exit status. */
int quantize_cmd_run(int argc, char **argv);

#endif /* DAVROS_CLI_QUANTIZE_CMD_H */
