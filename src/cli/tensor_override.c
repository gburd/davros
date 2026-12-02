/*
 * cli/tensor_override.c: --override-tensor (-ot) for the placement (see
 * cli/tensor_override.h). A pattern becomes a GBNF grammar through
 * sampling/regex_gbnf (the regex engine structured output uses), wrapped
 * in .*( ... ).* so that a whole-name match is llama.cpp's regex_search
 * (an end anchored by ^ or $ is not wrapped).
 */

#include "cli/tensor_override.h"

#include "sampling/gbnf.h"
#include "sampling/regex_gbnf.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The most PATTERN=TARGET pairs over every spec. */
#define OT_MAX_PAIRS 64

/* One pair: its grammar, cpu 1 for the CPU, 0 for the device, its text
 * (for messages), and the tensors it decided (first match). */
typedef struct {
    GbnfGrammar *g;
    int          cpu;
    char         text[128];
    int          hits;
} OtPair;

typedef struct {
    OtPair p[OT_MAX_PAIRS];
    int    n;
} OtPairs;

static void pairs_free(OtPairs *ps) {
    for (int i = 0; i < ps->n; i++) gbnf_free(ps->p[i].g);
    ps->n = 0;
}

/* s[0..n) lowercased without colons into out: "CUDA0", "cuda:0" and
 * "Cuda0" are one name. */
static void norm_name(const char *s, size_t n, char *out, size_t cap) {
    size_t k = 0;
    for (size_t i = 0; i < n && k + 1 < cap; i++)
        if (s[i] != ':') out[k++] = (char)tolower((unsigned char)s[i]);
    out[k] = '\0';
}

/* The --device value as a llama.cpp buffer name: "vulkan" is vulkan0. */
static void device_name(const char *device, char *out, size_t cap) {
    norm_name(device, strlen(device), out, cap);
    size_t k = strlen(out);
    if ((k == 0 || !isdigit((unsigned char)out[k - 1])) && k + 1 < cap) {
        out[k] = '0';
        out[k + 1] = '\0';
    }
}

/* The grammar matching every name in which pattern[0..len) occurs, or
 * NULL with the reason in err. A leading ^ (a trailing unescaped $) pins
 * the match to the name's start (end): that side gets no .* wrapping. */
static GbnfGrammar *pattern_grammar(const char *pattern, size_t len, char *err, size_t err_cap) {
    int head = len > 0 && pattern[0] == '^';
    if (head) {
        pattern++;
        len--;
    }
    int tail = len > 0 && pattern[len - 1] == '$' && (len < 2 || pattern[len - 2] != '\\');
    if (tail) len--;
    char *re = (char *)malloc(len + 9);
    if (!re) {
        snprintf(err, err_cap, "out of memory");
        return NULL;
    }
    snprintf(re, len + 9, "%s(%.*s)%s", head ? "" : ".*", (int)len, pattern, tail ? "" : ".*");
    char *text = regex_to_gbnf(re, err, err_cap);
    free(re);
    GbnfGrammar *g = text ? gbnf_compile(text, err, err_cap) : NULL;
    free(text);
    return g;
}

/* Parses one PATTERN=TARGET entry p[0..len) of spec into ps. A target
 * other than CPU must name device; with device NULL (checked before) any
 * other target means the device. 0, or -1 with the reason in err. */
static int parse_pair(const char *spec, const char *p, size_t len, const char *device, OtPairs *ps,
                      char *err, size_t err_cap) {
    const char *eq = (const char *)memchr(p, '=', len);
    if (!eq || eq == p || eq == p + len - 1) {
        snprintf(err, err_cap, "--override-tensor %s: each entry is PATTERN=TARGET", spec);
        return -1;
    }
    if (ps->n == OT_MAX_PAIRS) {
        snprintf(err, err_cap, "--override-tensor: more than %d PATTERN=TARGET entries",
                 OT_MAX_PAIRS);
        return -1;
    }
    char target[64], dev[64] = "";
    size_t tl = (size_t)(p + len - eq - 1);
    norm_name(eq + 1, tl, target, sizeof(target));
    if (device) device_name(device, dev, sizeof(dev));
    int cpu = strcmp(target, "cpu") == 0;
    if (!cpu && device && strcmp(target, dev) != 0) {
        snprintf(err, err_cap, "--override-tensor %s: target %.*s is neither CPU nor the --device "
                 "(%s)", spec, (int)tl, eq + 1, device);
        return -1;
    }
    char why[256] = "";
    GbnfGrammar *g = pattern_grammar(p, (size_t)(eq - p), why, sizeof(why));
    if (!g) {
        snprintf(err, err_cap, "--override-tensor %s: pattern %.*s: %s", spec, (int)(eq - p), p,
                 why);
        return -1;
    }
    ps->p[ps->n].g = g;
    ps->p[ps->n].cpu = cpu;
    snprintf(ps->p[ps->n].text, sizeof(ps->p[ps->n].text), "%.*s", (int)len, p);
    ps->p[ps->n].hits = 0;
    ps->n++;
    return 0;
}

/* Every spec's comma-separated entries into ps; 0, or -1 (ps freed). */
static int parse_specs(const char *const *specs, int n, const char *device, OtPairs *ps,
                       char *err, size_t err_cap) {
    ps->n = 0;
    for (int s = 0; s < n; s++) {
        for (const char *p = specs[s]; p && *p;) {
            const char *end = strchr(p, ',');
            size_t len = end ? (size_t)(end - p) : strlen(p);
            if (parse_pair(specs[s], p, len, device, ps, err, err_cap) != 0) {
                pairs_free(ps);
                return -1;
            }
            p = end ? end + 1 : NULL;
        }
    }
    return 0;
}

/* Whether g matches the whole of name. -1 when the matcher failed. */
static int matches(const GbnfGrammar *g, const char *name) {
    GbnfState *st = gbnf_state_new(g, NULL, 0);
    if (!st) return -1;
    int r = gbnf_state_accept(st, name, strlen(name)) == 0 && gbnf_state_can_end(st);
    gbnf_state_free(st);
    return r;
}

/* The first pair that matches name, counted in its hits: 1 for the CPU,
 * 0 for the device, -1 for none, -2 when the matcher failed. */
static int target_of(OtPairs *ps, const char *name) {
    for (int i = 0; i < ps->n; i++) {
        int m = matches(ps->p[i].g, name);
        if (m < 0) return -2;
        if (m) {
            ps->p[i].hits++;
            return ps->p[i].cpu;
        }
    }
    return -1;
}

/* A pair that decided no tensor (it matches none, or only ones an earlier
 * pair took): a CPU pair is refused (a typo would leave the experts the
 * user meant to move on the GPU), a device pair is warned about. 0, or -1
 * with the reason in err. */
static int unmatched(const OtPairs *ps, char *err, size_t err_cap) {
    for (int i = 0; i < ps->n; i++) {
        if (ps->p[i].hits > 0) continue;
        if (ps->p[i].cpu) {
            snprintf(err, err_cap, "--override-tensor %s matches no tensor of this model (or "
                     "only ones an earlier entry decides)", ps->p[i].text);
            return -1;
        }
        fprintf(stderr, "Warning: --override-tensor %s matches no tensor of this model\n",
                ps->p[i].text);
    }
    return 0;
}

/* blk.N.<rest>: N into *layer and rest into *rest, or 0. */
static int split_name(const char *name, int *layer, const char **rest) {
    if (strncmp(name, "blk.", 4) != 0 || !isdigit((unsigned char)name[4])) return 0;
    char *end = NULL;
    long l = strtol(name + 4, &end, 10);
    if (*end != '.' || l > 1000000) return 0;
    *layer = (int)l;
    *rest = end + 1;
    return 1;
}

/* Whether rest names a routed-expert tensor (gate, up, down, fused gate_up). */
static int is_experts(const char *rest) {
    return strncmp(rest, "ffn_", 4) == 0 && strstr(rest, "_exps") != NULL;
}

int tensor_override_check(const char *const *specs, int n, const char *device, char *err,
                          size_t err_cap) {
    OtPairs ps;
    if (!device || parse_specs(specs, n, device, &ps, err, err_cap) != 0) {
        if (!device) snprintf(err, err_cap, "--override-tensor needs a GPU --device");
        return -1;
    }
    pairs_free(&ps);
    return 0;
}

/* Per layer: the expert tensors seen and how many of them go to the
 * CPU, and the first other FFN tensor sent to the CPU. */
typedef struct {
    int         exps, cpu;
    const char *other;
} OtLayer;

/* Fills ly[0..n_layers) from hdr's names. 0, or -1 with the reason in err
 * (a CPU target on a tensor that is not an FFN tensor of a layer, or a CPU
 * pair that decided no tensor). */
static int scan_tensors(OtPairs *ps, const GGUFHeader *hdr, int n_layers, OtLayer *ly,
                        char *err, size_t err_cap) {
    for (uint64_t i = 0; i < hdr->n_tensors; i++) {
        const char *name = hdr->tensors[i].name, *rest = NULL;
        int layer = -1, t = target_of(ps, name);
        if (t == -2) {
            snprintf(err, err_cap, "--override-tensor: matching %s ran out of memory", name);
            return -1;
        }
        int in_layer = split_name(name, &layer, &rest) && layer < n_layers;
        if (in_layer && is_experts(rest)) {
            ly[layer].exps++;
            ly[layer].cpu += t == 1;
            continue;
        }
        if (t != 1) continue;
        if (!in_layer || strncmp(rest, "ffn_", 4) != 0) {
            snprintf(err, err_cap, "--override-tensor: %s to the CPU: davros moves only a MoE "
                     "layer's routed experts (and that layer's other FFN tensors) to the CPU; use "
                     "--gpu-layers for whole layers", name);
            return -1;
        }
        if (!ly[layer].other) ly[layer].other = name;
    }
    return unmatched(ps, err, err_cap);
}

int tensor_override_cpu_experts(const char *const *specs, int n, const GGUFHeader *hdr,
                                int n_layers, unsigned char *mask, char *err, size_t err_cap) {
    OtPairs ps;
    if (n_layers < 1 || parse_specs(specs, n, NULL, &ps, err, err_cap) != 0) return -1;
    OtLayer *ly = (OtLayer *)calloc((size_t)n_layers, sizeof(OtLayer));
    int count = ly ? scan_tensors(&ps, hdr, n_layers, ly, err, err_cap) : -1;
    if (!ly) snprintf(err, err_cap, "out of memory");
    pairs_free(&ps);
    for (int l = 0; count >= 0 && l < n_layers; l++) {
        if (ly[l].cpu > 0 && ly[l].cpu < ly[l].exps) {
            snprintf(err, err_cap, "--override-tensor: layer %d: %d of its %d expert tensors to "
                     "the CPU; davros moves a layer's experts together", l, ly[l].cpu,
                     ly[l].exps);
            count = -1;
        } else if (ly[l].other && ly[l].cpu == 0) {
            snprintf(err, err_cap, "--override-tensor: %s to the CPU without its layer's routed "
                     "experts: davros runs a layer's FFN on the CPU only with its experts (the "
                     "MoE split)", ly[l].other);
            count = -1;
        } else {
            mask[l] = ly[l].cpu > 0;
            count += mask[l];
        }
    }
    free(ly);
    return count;
}
