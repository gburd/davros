#ifndef DAVROS_CUDA_CU_NCCL_H
#define DAVROS_CUDA_CU_NCCL_H

/*
 * cuda/cu_nccl: NCCL for the tensor-parallel all-reduce (ROADMAP 5.6, row
 * 5-39), loaded with dlopen like the CUDA runtime's own libraries are
 * found, so the module has no link dependency on it and runs without it.
 * Only the few entry points the all-reduce needs are resolved; their types
 * are declared here (NCCL's C ABI for them is stable since 2.0).
 *
 * The library: DAVROS_NCCL_LIB if set, else libnccl.so.2 on the loader's
 * path. DAVROS_NCCL=0 turns it off. Without it, below CU_NCCL_MIN_VERSION,
 * under NCCL_LAUNCH_MODE=GROUP, or when its init fails, the group keeps
 * the all-reduce through mapped host memory. A collective has no budget of
 * its own: the TP group bounds each step and, past it, aborts the comms
 * (cu_nccl_abort) and continues on the mapped path (cuda/cu_model.c).
 */

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CuNcclGroup CuNcclGroup;

/* A communicator per rank over the CUDA devices dev[0..n) in rank order,
 * or NULL (no library, DAVROS_NCCL=0, or the init failed: why says which,
 * NULL when NCCL was not wanted). */
CuNcclGroup *cu_nccl_group_create(const int *dev, int n, const char **why);
void cu_nccl_group_free(CuNcclGroup *g);

/* Queues the sum over the group of buf[0..count) floats, in place, for
 * rank on stream (a cudaStream_t of rank's device). Every rank of the
 * group must queue it at the same point of its stream. 0, or -1. */
int cu_nccl_allreduce(CuNcclGroup *g, int rank, float *buf, size_t count, void *stream);

/* cu_nccl_allreduce for every rank at once, in one NCCL group (buf[r] and
 * stream[r] rank r's), from one thread. 0, or -1. */
int cu_nccl_allreduce_all(CuNcclGroup *g, float *const *buf, size_t count, void *const *stream);

/* The library's version (e.g. 22809 for 2.28.9) of a created group, 0 if
 * it does not say. */
int cu_nccl_version(const CuNcclGroup *g);

/* Aborts every rank's communicator (ncclCommAbort): NCCL kernels still
 * waiting for a rank that never came quit, and the comms are gone (the
 * group is good only for cu_nccl_group_free). NB: NCCL's reclaim at the
 * last rank waits until no CUDA graph holds a captured all-reduce of the
 * comm, so destroy those graphs' execs first (an exec still running is
 * freed when it completes). 0, or -1 when an abort failed. */
int cu_nccl_abort(CuNcclGroup *g);

/* The oldest NCCL the group takes: davros captures each rank's
 * ncclAllReduce in a CUDA graph, which NCCL supports from 2.9. */
#define CU_NCCL_MIN_VERSION 20900

/* same_kernel_rows for a step whose partial sums NCCL adds over `ranks`
 * ranks (lim: the ranks' own limit for `rows`): rows when ranks > 2, else
 * lim. NCCL's ring all-reduce picks the rank that starts an element's
 * chain by the chunk it falls in, and the chunking follows the element
 * count (rows x dim), so with 3 or more ranks an element's sum, and its
 * bits, change with the step's rows; with 2 the sum is one addition. */
int cu_nccl_same_kernel_rows(int ranks, int rows, int lim);

#ifdef __cplusplus
}
#endif

#endif /* DAVROS_CUDA_CU_NCCL_H */
