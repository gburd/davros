#ifndef DAVROS_OV_OV_CACHE_H
#define DAVROS_OV_OV_CACHE_H

/*
 * ov/ov_cache: the size cap on the davros-openvino module's graph cache
 * (row 5-50). The module writes one <16 hex>-<16 hex>.ovblob file per
 * compiled graph (ov_backend.c blob_path) and keeps no index: the
 * directory is the index, and a file's modification time says when it was
 * last used (written, or loaded: ov_cache_touch). Plain C file calls only,
 * so the module and test_ov_cache link it with nothing else of davros.
 */

#include <stddef.h>

/* A graph file's name: 16 hex digits, '-', 16 hex digits, ".ovblob". */
#define OV_CACHE_NAME_LEN 40

/* 1 when name is a file the module writes (ov_cache_evict touches no other
 * file in the directory), else 0. */
int ov_cache_blob_name(const char *name);

/* Marks path used now (its modification time). */
void ov_cache_touch(const char *path);

/* Removes dir's least recently used .ovblob files until they take at most
 * cap bytes, never one named in keep[0 .. n_keep). Prints each file it
 * removes to stderr. Returns the bytes the .ovblob files take after it. */
unsigned long long ov_cache_evict(const char *dir, unsigned long long cap, const char *const *keep,
                                  int n_keep);

#endif /* DAVROS_OV_OV_CACHE_H */
