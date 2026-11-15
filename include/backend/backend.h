#ifndef DAVROS_BACKEND_BACKEND_H
#define DAVROS_BACKEND_BACKEND_H

/*
 * backend/backend: the interface between the engine and a compute device
 * (ROADMAP 5.1, 2026-11-15).
 *
 * The unit of work is a contiguous range of a model's layers, [l0, l1), run
 * for a batch of rows (one token each, from up to n_slots sequences). The
 * range that starts at layer 0 embeds its rows' tokens; the range that ends
 * at the last layer runs the final norm and the classifier and returns
 * logits for the rows that want them. Between ranges, rows travel as hidden
 * states, [n][dim] floats in host memory. A model can therefore run whole on
 * one device, or split across devices (5.4: a GPU takes the layers that fit,
 * the CPU the rest, and both work at once on different rows).
 *
 * Every device keeps the KV cache of its own layers, one region per slot, so
 * a slot's cache never moves between devices.
 *
 * GPU and NPU backends are dlopen modules, `davros-<name>.so` (decision
 * 2026-11-15): the main binary links no vendor runtime and runs on a host
 * that has none. dv_backend_load() finds a module next to the executable or
 * in $DAVROS_BACKEND_PATH, and calls its one exported symbol,
 * DV_BACKEND_ENTRY_SYMBOL, with the host's DvHost table; the module gets
 * everything it needs from the host through that table and links nothing of
 * davros. The CPU backend is part of the binary and has the same interface.
 *
 * Threading: a backend's functions run on the engine's device thread, one
 * caller per DvPart. begin may return a pollable fence (a GPU's sync_file);
 * the caller waits on it (libxtc parks a fiber on it) and then calls end.
 * busy and step_gaps may be read from any thread (metrics).
 */

#include "core/config.h"
#include "core/hist.h"
#include "core/moe_config.h"
#include "core/weights.h"

#include <stddef.h>
#include <stdint.h>

/* Bumped whenever DvHost, DvBackendOps or the structs they pass change
 * layout or meaning; a module built for another ABI is refused. */
#define DV_BACKEND_ABI 1
#define DV_BACKEND_ENTRY_SYMBOL "davros_backend_entry"

typedef struct DvDevice DvDevice;   /* an opened device (backend-private) */
typedef struct DvPart   DvPart;     /* one model layer range on a device (backend-private) */

/* What the host gives a module: the few model-format helpers a device needs
 * to read the host's weights. */
typedef struct {
    uint32_t size;                  /* sizeof(DvHost) */
    uint32_t abi;                   /* DV_BACKEND_ABI */
    /* One embedding row, as transformer/embedding.h embed_token. */
    void (*embed_token)(float *out, int token, const float *embd_f32,
                        const tn_u16 *embedding_table, int dim);
    /* RoPE base frequencies with per-dimension factors (Llama 3.1+; NULL:
     * none), as math/rope.h rope_precompute_freqs_ff. */
    void (*rope_freqs)(float *out, int head_dim, float theta, const float *factors,
                       int n_factors);
} DvHost;

/* The layer range a DvPart holds and the batch shape it serves. */
typedef struct {
    int l0, l1;          /* layers [l0, l1); 0 <= l0 < l1 <= cfg->n_layers */
    int n_slots;         /* sequences with a KV region on this part */
    int max_seq;         /* positions per slot */
    int max_rows;        /* rows per step */
} DvPartSpec;

/* One step's rows. Exactly one of tokens (l0 == 0) and x (l0 > 0) is set. */
typedef struct {
    int                  n;       /* rows, 1..max_rows */
    const int           *tokens;  /* [n] token ids, for the part that embeds */
    const float         *x;       /* [n][dim] hidden states from the previous part */
    const int           *pos;     /* [n] position of each row */
    const int           *slot;    /* [n] KV slot of each row */
    const unsigned char *want;    /* [n] the last part only: rows whose logits are
                                   * returned (NULL: every row) */
} DvStep;

typedef enum { DV_ATTN_HEAD = 0, DV_ATTN_GQA = 1 } DvAttention;

typedef struct {
    uint32_t    size;             /* sizeof(DvBackendOps) */
    uint32_t    abi;              /* DV_BACKEND_ABI */
    const char *name;             /* "cpu", "vulkan" */

    /* Devices this backend sees, one "i: name (type)" line each, into buf.
     * Returns the count, or -1 when the runtime is unusable (reason in buf). */
    int         (*list)(char *buf, size_t cap);
    /* index -1: the backend's default device. NULL with a reason in err. */
    DvDevice   *(*open)(int index, char *err, size_t err_cap);
    void        (*close)(DvDevice *d);
    const char *(*device_name)(const DvDevice *d);
    size_t      (*device_memory)(const DvDevice *d);   /* local memory, bytes; 0 = host RAM */

    /* NULL when the backend can run every layer of this model, else why not
     * (the engine checks first that the model can be served batched). */
    const char *(*supported)(const DvDevice *d, const Config *cfg,
                             const TransformerWeights *w, const MoEConfig *mc);
    /* Places layers [spec->l0, spec->l1) of the model on the device (weights
     * uploaded or mapped, KV and scratch allocated). The weights must
     * outlive the part. NULL with a reason in err. */
    DvPart     *(*part_create)(DvDevice *d, const Config *cfg, const TransformerWeights *w,
                               const DvPartSpec *spec, char *err, size_t err_cap);
    void        (*part_free)(DvPart *p);
    size_t      (*part_memory)(const DvPart *p);       /* device bytes it holds */

    /* Starts one step. Returns 0 with *fence_fd a pollable fd that becomes
     * readable when the step is done (the caller closes it), or -1 in
     * *fence_fd when the step already finished; -1 on failure. One step in
     * flight per part: the next begin needs the previous end. */
    int         (*begin)(DvPart *p, const DvStep *s, int *fence_fd);
    /* After the fence: the step's output, valid until the next begin. The
     * last part: the wanted rows' logits, packed, [n_want][vocab] (NULL when
     * no row wanted logits). Any other part: [n][dim] hidden states. NULL on
     * a device error. */
    float      *(*end)(DvPart *p);

    /* Attention kernel choice; -1 when the part cannot use kind. */
    int         (*set_attention)(DvPart *p, DvAttention kind);
    DvAttention (*attention)(const DvPart *p);

    /* Device time inside steps and the number of steps, since part_create. */
    void        (*busy)(const DvDevice *d, unsigned long long *busy_ns,
                        unsigned long long *steps);
    /* Idle time between consecutive steps (NULL when not measured). */
    const Hist *(*step_gaps)(const DvDevice *d);
} DvBackendOps;

/* The function a module exports under DV_BACKEND_ENTRY_SYMBOL. Returns its
 * ops, or NULL when it cannot serve this host's ABI. */
typedef const DvBackendOps *(*DvBackendEntryFn)(const DvHost *host, uint32_t abi);

/* The backend called name: "cpu" (built in) or a module davros-<name>.so.
 * NULL with a reason in err ("davros-vulkan.so not found next to the
 * binary or in $DAVROS_BACKEND_PATH", or the loader's message). A module
 * stays loaded for the life of the process. */
const DvBackendOps *dv_backend_load(const char *name, char *err, size_t err_cap);

/* The built-in CPU backend. */
const DvBackendOps *dv_backend_cpu(void);

/* One step through parts 0 .. n-1 of a model, in layer order (2026-11-15):
 * part 0 gets s's tokens, each later part the previous part's hidden
 * states, and only the last part sees s->want. Every part but the last is
 * run to its end here (its fence waited for on this thread); the last is
 * begun and its fence returned in *fence_fd, as begin does: the caller
 * waits on it and calls the last part's end. Returns 0, or -1 when a part
 * failed. NB: the parts do not overlap yet (ROADMAP 5.4). */
int dv_parts_begin(const DvBackendOps *const *ops, DvPart *const *part, int n, const DvStep *s,
                   int *fence_fd);

/* The host table dv_backend_load hands a module (for tests that link a
 * backend's objects instead of loading it). */
const DvHost *dv_backend_host(void);

#endif /* DAVROS_BACKEND_BACKEND_H */
