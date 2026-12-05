/*
 * fit_proxy_dump.c: print davros's fit proxy (quant/fit_proxy.h) for every
 * tensor and type of a model, for checking how it ranks tensors against
 * measured KL (docs/reports/fit-*.md).  One line per tensor and type:
 *   <gguf name> <type> <rel> <loss> <file bytes>
 * (rel is the loss over the prior, so after the monotone clamp it can
 * exceed the type's own error).
 * Usage: build/tools/fit_proxy_dump <model> [imatrix.gguf] [threads]
 *        (make fit-proxy-dump)
 */
#include "core/gguf_reader.h"
#include "core/src_tensor.h"
#include "quant/fit.h"
#include "quant/fit_proxy.h"
#include "quant/imatrix.h"
#include "quant/quant_mix.h"
#include "threading/thread_pool.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <model> [imatrix.gguf] [threads]\n", argv[0]);
        return 2;
    }
    SrcModel *m = NULL;
    if (src_model_open(&m, argv[1]) != TN_OK) return 1;
    ImatSet im;
    memset(&im, 0, sizeof(im));
    int have_im = argc > 2 && strcmp(argv[2], "-") != 0;
    if (have_im && imat_load(&im, argv[2]) != 0) return 1;
    ThreadPool *tp = threadpool_create(argc > 3 ? atoi(argv[3]) : 8);
    FitItems it;
    if (fit_items_build(&it, m, "all", FIT_TARGET_DISK, NULL) != 0 ||
        fit_proxy_losses(&it, m, have_im ? &im : NULL, tp) != 0)
        return 1;
    const GGUFHeader *h = src_model_header(m);
    char key[GGUF_MAX_KEY_LEN];
    snprintf(key, sizeof(key), "%s.block_count", h->arch);
    int nl = (int)gguf_meta_u32(h, key, 0);
    for (int i = 0; i < it.n; i++) {
        for (int o = 0; o < it.items[i].n_opt; o++) {
            int t = it.items[i].type[o];
            char tn[16];
            if (qmix_trellis_k(t)) snprintf(tn, sizeof(tn), "TR%d", qmix_trellis_k(t));
            else snprintf(tn, sizeof(tn), "%s", gguf_type_name((GGUFType)t));
            printf("%s %s %.6g %.6g %.0f\n", it.items[i].name, tn,
                   it.items[i].opt[o].loss / fit_proxy_prior_of(it.items[i].name, t, nl),
                   it.items[i].opt[o].loss, it.items[i].opt[o].cost);
        }
    }
    fit_items_free(&it);
    imat_free(&im);
    threadpool_destroy(tp);
    src_model_close(m);
    return 0;
}
