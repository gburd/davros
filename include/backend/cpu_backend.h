#ifndef DAVROS_BACKEND_CPU_BACKEND_H
#define DAVROS_BACKEND_CPU_BACKEND_H

/*
 * backend/cpu_backend: the built-in CPU device (dv_backend_cpu(), see
 * backend/backend.h), 2026-11-15.
 *
 * A part runs its layer range through the CPU forward pass
 * (transformer_forward_multi_rows) on the caller's thread: begin finishes
 * the step and returns fence -1. Each slot has a RunState of its own whose
 * KV cache holds only the part's layers: the generic cache of l1 - l0
 * layers, or for a QK-norm model (Qwen3, Gemma 3 and 4) the wide-head
 * cache's buffers of the range's layers at their own indices. A routed-
 * expert model's layers keep their indices too (the generic cache of l1
 * layers for Mixtral). Shared experts, MLA and recurrent layers are
 * refused (supported() says why).
 */

#include "backend/backend.h"
#include "threading/thread_pool.h"

/* The thread pool the next opened CPU device runs its matmuls on (NULL:
 * the device thread alone). A device keeps the pool it was opened with;
 * the pool must outlive it. Set it before ops->open. */
void cpu_backend_set_pool(ThreadPool *tp);

#endif /* DAVROS_BACKEND_CPU_BACKEND_H */
