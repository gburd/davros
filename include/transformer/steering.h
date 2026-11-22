#ifndef TN_STEERING_H
#define TN_STEERING_H

/*
 * transformer/steering — activation steering (ROADMAP 3.16, 2026-11-21).
 *
 * Control vectors in llama.cpp's GGUF format: F32 1-D tensors named
 * "direction.N" (N = 1..n_layers; several for one N add up), each dim
 * floats, added to the residual stream after layer N (0-based, as
 * llama.cpp's build_cvec does; layer 0 never has one). Two ways to apply a
 * layer's direction d to a row y, after the layer:
 *   STEER_ADD      y += scale * d                    (llama.cpp control vectors)
 *   STEER_PROJECT  y -= scale * d * dot(d, y) / dot(d, d)   (ds4's direction
 *                  steering: scale 1 removes y's component along d)
 * The server's --control-vector files form the default every generation
 * uses; a request's "steering" names one of them with its own scale and
 * mode instead. Steering runs in the CPU forward pass (transformer/forward.c):
 * the single-row and batched layer loops apply each row's RunState.steer.
 * A scale of 0, or a layer without a direction, leaves the row untouched,
 * bit for bit.
 */

#include "core/error.h"

#include <stdint.h>

#define STEER_MAX_VECTORS 16
/* Largest |scale| a control vector or a request's steering may use: past it
 * every steered row overflows to inf/NaN. llama.cpp's examples use 0.5..8. */
#define STEER_MAX_SCALE 1000.0f

typedef enum { STEER_ADD = 0, STEER_PROJECT = 1 } SteerMode;

/* One loaded vector (or the default's sum): n_layers rows of dim floats,
 * row l applied after layer l; has[l] 0 for a row with no direction. */
typedef struct {
    char     name[64];      /* the file's base name without .gguf */
    int      n_layers, dim;
    float   *v;             /* [n_layers][dim] */
    uint8_t *has;           /* [n_layers] */
    float   *inv_norm2;     /* [n_layers]: 1 / dot(d, d), 0 for a zero row */
} SteerVec;

/* What a RunState applies (by value: it outlives no job). v NULL or
 * scale 0 = nothing. Layers outside [l0, l1] are skipped. */
typedef struct {
    const SteerVec *v;
    float           scale;
    SteerMode       mode;
    int             l0, l1;
} SteerUse;

/* The server's (or CLI's) vectors: every file as loaded (unscaled), and
 * their scaled sum, the default. */
typedef struct {
    SteerVec  vec[STEER_MAX_VECTORS];
    int       n;
    SteerVec  sum;          /* sum of scale_i * vec[i]; name "" */
    int       l0, l1;       /* --control-vector-layer-range, inclusive */
} SteerSet;

/* Loads one llama.cpp control vector file into v for a model of n_layers
 * layers and width dim. Returns TN_OK, or an error with a message on
 * stderr naming the file: not a GGUF, no direction tensors, a tensor that
 * is not "direction.N" (1 <= N <= n_layers), not F32, not 1-D, or not dim
 * wide. */
TernaryError steer_vec_load(SteerVec *v, const char *path, int n_layers, int dim);
void steer_vec_free(SteerVec *v);

/* Loads each of paths[i] with scales[i] into set and builds the sum; the
 * layer range [l0, l1] (l1 < 0 = the last layer). Names repeat as file
 * name, file name#02 ... Returns TN_OK or the first load error (set freed). */
TernaryError steer_set_load(SteerSet *set, const char *const *paths, const float *scales, int n,
                            int n_layers, int dim, int l0, int l1);
void steer_set_free(SteerSet *set);

/* The vector called name, or NULL. */
const SteerVec *steer_set_find(const SteerSet *set, const char *name);

/* The default: the sum at scale 1 with the set's layer range (v NULL when
 * the set is empty). */
SteerUse steer_set_default(const SteerSet *set);

/* A key for what u changes (vector, scale, mode, layers): 0 when u changes
 * nothing, else a hash for the prefix-cache salt. NB: the vector part is
 * the SteerVec's address, which names one vector only because vectors load
 * once at startup and are never freed (no address is reused). A run-time
 * load or unload of vectors must hash their content instead, and so must
 * any cache kept across restarts (a disk KV store). */
unsigned long long steer_use_key(const SteerUse *u);

/* Applies u to n rows of x ([n][dim]) after layer l. */
void steer_apply(const SteerUse *u, int l, float *x, int n);

#endif /* TN_STEERING_H */
