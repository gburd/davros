/*
 * cli/quantize_cmd.c: see cli/quantize_cmd.h.
 */
#include "cli/quantize_cmd.h"
#include "quant/quant_mix.h"
#include "quant/requant.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void usage(void) {
    printf("Usage: davros --quantize <in.gguf> <out.gguf> --type <TYPE> [options]\n"
           "  Writes a GGUF with llama.cpp's quantizers and mixes (byte-identical to\n"
           "  llama-quantize for the same source, type, overrides and imatrix).\n"
           "  --type <TYPE>              Q4_K_M (= Q4_K), Q4_K_S, Q5_K_M (= Q5_K), Q5_K_S, Q6_K,\n"
           "                             Q3_K_S, Q3_K_M (= Q3_K), Q3_K_L, Q2_K, Q2_K_S, Q8_0,\n"
           "                             Q4_0, Q4_1, Q5_0, Q5_1, F16, BF16, F32\n"
           "  --tensor-type <name=TYPE>  tensors whose name contains name get TYPE (repeatable)\n"
           "  --imatrix <file>           importance matrix (llama.cpp GGUF or .dat imatrix)\n"
           "  --pure                     every quantized tensor gets TYPE (no mix)\n"
           "  --allow-requantize         allow a quantized source tensor to be requantized\n"
           "  --threads <N>              quantize on N threads (default: every CPU)\n");
}

int quantize_cmd_wanted(int argc, char **argv) {
    return argc > 1 && strcmp(argv[1], "--quantize") == 0;
}

/* name=TYPE, the name lowercased as llama-quantize stores it. */
static int add_override(RequantOptions *o, char *arg) {
    char *eq = strchr(arg, '=');
    if (!eq || eq == arg || !eq[1]) {
        fprintf(stderr, "Error: --tensor-type wants name=TYPE, got '%s'\n", arg);
        return -1;
    }
    if (o->n_ov == REQUANT_MAX_OVERRIDES) {
        fprintf(stderr, "Error: at most %d --tensor-type overrides\n", REQUANT_MAX_OVERRIDES);
        return -1;
    }
    *eq = '\0';
    int t = qmix_type_parse(eq + 1);
    if (t < 0) {
        fprintf(stderr, "Error: --tensor-type %s: unknown or unsupported type '%s'\n", arg, eq + 1);
        return -1;
    }
    for (char *c = arg; *c; c++) *c = (char)tolower((unsigned char)*c);
    o->ov[o->n_ov].pattern = arg;
    o->ov[o->n_ov].type = t;
    o->n_ov++;
    return 0;
}

static int parse(RequantOptions *o, int argc, char **argv) {
    const char *type = NULL;
    for (int i = 4; i < argc; i++) {
        int more = i + 1 < argc;
        if (strcmp(argv[i], "--type") == 0 && more) type = argv[++i];
        else if (strcmp(argv[i], "--imatrix") == 0 && more) o->imatrix_path = argv[++i];
        else if (strcmp(argv[i], "--threads") == 0 && more) o->threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--pure") == 0) o->pure = 1;
        else if (strcmp(argv[i], "--allow-requantize") == 0) o->allow_requantize = 1;
        else if (strcmp(argv[i], "--tensor-type") == 0 && more) {
            if (add_override(o, argv[++i]) != 0) return -1;
        } else {
            fprintf(stderr, "Error: --quantize: unknown argument %s\n", argv[i]);
            return -1;
        }
    }
    if (!type) {
        fprintf(stderr, "Error: --quantize needs --type\n");
        return -1;
    }
    if (qmix_ftype_parse(type, &o->ftype, NULL) != 0) {
        fprintf(stderr, "Error: --type %s is not a type davros writes\n", type);
        return -1;
    }
    if (o->threads < 0) {
        fprintf(stderr, "Error: --threads must be >= 0\n");
        return -1;
    }
    return 0;
}

int quantize_cmd_run(int argc, char **argv) {
    if (argc < 4 || argv[2][0] == '-' || argv[3][0] == '-') {
        usage();
        return argc > 2 && (strcmp(argv[2], "--help") == 0 || strcmp(argv[2], "-h") == 0) ? 0 : 1;
    }
    RequantOptions o;
    memset(&o, 0, sizeof(o));
    o.in_path = argv[2];
    o.out_path = argv[3];
    if (parse(&o, argc, argv) != 0) return 1;
    return requant_run(&o);
}
