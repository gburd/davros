#ifndef DAVROS_CLI_TENSOR_OVERRIDE_H
#define DAVROS_CLI_TENSOR_OVERRIDE_H

/*
 * cli/tensor_override: llama.cpp's --override-tensor (-ot) for davros's
 * placement (ROADMAP 5.4). Each spec is a comma list of PATTERN=TARGET
 * pairs; PATTERN is a regular expression searched in each tensor's GGUF
 * name (as llama.cpp's std::regex_search; a leading ^ and a trailing $
 * anchor it to the name's ends), and the first pair whose
 * pattern matches a tensor decides it. The syntax is sampling/regex_gbnf's
 * (classes, groups, alternation, quantifiers; no lookaround or
 * backreferences), which covers llama.cpp's documented -ot patterns. TARGET is CPU, or the GPU
 * --device by llama.cpp's buffer name (CUDA0, Vulkan0; a colon and any
 * case are accepted, so cuda:0 too), which keeps the tensor where the
 * placement puts it.
 *
 * davros places a model by layer ranges and, for a MoE model, by each
 * layer's routed experts (the MoE split). So a CPU target may match the
 * routed-expert tensors of any set of layers (blk.N.ffn_{gate,up,down}_exps
 * and the fused gate_up), all of a layer's or none, and with them that
 * layer's other FFN tensors (its norm, router and shared expert run on the
 * host with its experts). A CPU target on any other tensor is refused.
 */

#include <stddef.h>

#include "core/gguf_reader.h"

/* Whether specs[0..n) parse: each pair has a non-empty pattern that
 * compiles and a target that is CPU or names device (the --device value,
 * e.g. vulkan, cuda:1). 0, or -1 with the reason in err (also for a NULL
 * device: overrides need a GPU --device). */
int tensor_override_check(const char *const *specs, int n, const char *device, char *err,
                          size_t err_cap);

/* The layers whose routed experts the overrides send to the CPU, as
 * mask[0..n_layers) (1: on the CPU), from the tensor names in hdr.
 * Returns the number of such layers (0: none, only device pairs), or -1
 * with the reason in err when a CPU target matches a tensor davros cannot
 * move (see above) or a CPU pair decides no tensor (matches none, or only
 * tensors an earlier pair decides; a device pair that does is warned
 * about on stderr). specs must have passed
 * tensor_override_check. */
int tensor_override_cpu_experts(const char *const *specs, int n, const GGUFHeader *hdr,
                                int n_layers, unsigned char *mask, char *err, size_t err_cap);

#endif /* DAVROS_CLI_TENSOR_OVERRIDE_H */
