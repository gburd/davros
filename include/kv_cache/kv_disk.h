#ifndef DAVROS_KV_CACHE_KV_DISK_H
#define DAVROS_KV_CACHE_KV_DISK_H

/*
 * kv_cache/kv_disk — the disk KV checkpoint store (ROADMAP 3.15, after
 * ds4's ds4_kvstore; docs/research/ds4-dwarfstar.md §4.3-4.4).
 *
 * A checkpoint is the K and V rows of a token sequence's positions [0, n)
 * for every layer and KV head of the generic dense/GQA cache, with the
 * tokens, in the store's element type (KvDiskModel.kv_type): F32 for the
 * CPU's cache, the device parts' own F16 or 8-bit form for theirs. Each
 * lives in a file of its own, <dir>/<16 hex digits>.dvkv,
 * named by a hash of the model key, the request key and the tokens, and
 * holds:
 *
 *   header (KvDiskHeader, fixed size; the format KV_DISK_ABI)
 *   tokens (n_tokens int32)
 *   chunk hashes (one uint64 per KV_DISK_CHUNK positions of the payload)
 *   payload, from a 64-byte aligned offset: position-major, position p's
 *     K rows ([layer][kv_head][head_dim]) then its V rows, so the first m
 *     positions are one contiguous read.
 *
 * The header's header_hash covers the header up to its hit count, its
 * meta_hash the tokens and the chunk table; each chunk hash covers its
 * positions' rows. A file whose magic, ABI, size, payload offset,
 * header_hash or meta_hash is wrong, or that carries this model's key
 * with another shape or a token id outside its vocabulary, is removed when
 * the directory is scanned; a chunk whose hash is wrong is found when it
 * is loaded, and the file is removed then. Only regular files are opened
 * (never through a symlink, never a FIFO). Files appear only by rename
 * from a temp file of their own (".tmp-" prefix), so a reader never sees a
 * half-written one; a temp file over an hour old is a crashed writer's and
 * is removed. Two stores (two servers) can share a directory: each
 * rescans it when the directory's mtime changes, the byte budget covers
 * every file in it (temp files included), and after each write a store
 * rescans and evicts until the directory fits, so two writers at once do
 * not overshoot it.
 *
 * Each checkpoint counts its hits; a hit count decays with a half-life of
 * KV_DISK_HALF_LIFE_S, and when a new checkpoint needs room the file with
 * the lowest decayed count goes first (the oldest on a tie). A checkpoint
 * whose tokens extend an older one of the same model replaces it.
 *
 * File I/O uses xtc_fs and xtc_aio: on a proc a read or write parks the
 * fiber; off a loop it runs inline. Not thread-safe: one owner (the
 * kvstore proc, kv_cache/kvstore.h) calls every function.
 */

#include <stddef.h>
#include <stdint.h>

#include "core/config.h"
#include "core/run_state.h"

/* The file format (KvDiskHeader.abi). Every checkpoint is written as
 * format 5, whose header carries its own hash; formats 4 (a typed
 * payload) and 3 (F32) have none and a 96-byte header, and are still
 * read. */
#define KV_DISK_ABI         5
#define KV_DISK_ABI_TYPED   4
#define KV_DISK_ABI_F32     3
#define KV_DISK_CHUNK       64            /* positions per chunk hash */
#define KV_DISK_HALF_LIFE_S (6 * 3600)

/* The model a store serves: checkpoints of other models in the directory
 * count against the budget but never match. */
typedef struct {
    uint64_t key;          /* identity of the weights, RoPE settings and shape (kv_disk_model) */
    int      n_layers;
    int      n_kv_heads;
    int      head_dim;
    int      vocab;        /* token ids a checkpoint of this model may hold: [0, vocab) */
    int      kv_type;      /* KvDiskKvType of the payload (kv_disk_model_kv_type) */
} KvDiskModel;

/* A payload's element type, numbered as backend.h's DvKvType (batch_core.c
 * checks): KV_DISK_Q8 is per 32 elements an F16 scale then 32 int8 codes
 * (34 bytes), and needs a head_dim that is a multiple of 32. */
typedef enum { KV_DISK_F32 = 0, KV_DISK_F16 = 1, KV_DISK_Q8 = 2 } KvDiskKvType;

typedef enum {
    KV_DISK_COLD = 1,      /* a cold prompt prefill */
    KV_DISK_EVICT,         /* a prompt snapshot leaving memory */
    KV_DISK_SHUTDOWN,      /* the server stopping */
    KV_DISK_SESSION        /* a REPL turn */
} KvDiskReason;

/* A checkpoint to write. kv holds n_tokens positions in the payload layout
 * (kv_disk_bytes_per_pos bytes each). */
typedef struct {
    int     *tokens;
    int      n_tokens;
    void    *kv;
    int      reason;
    uint64_t kv_key;       /* the request inputs the rows depend on (kvstore_key); 0 = none */
    uint64_t kv_bytes;     /* the bytes kv holds (a reused buffer may be larger); 0: n_tokens' */
} KvDiskCkpt;

typedef struct KvDisk KvDisk;

typedef struct {
    int       entries;     /* checkpoints of this model */
    uint64_t  bytes;       /* every file in the directory but this store's writes in flight */
    uint64_t  replaced;    /* of them, the entries a pending write replaces when it lands */
    long long writes, hits, misses, evictions, corrupt;
} KvDiskStats;

/* Bytes one position takes in the payload (K and V, every layer and head,
 * in m's kv_type). */
size_t kv_disk_bytes_per_pos(const KvDiskModel *m);

/* Sets m's payload type to kv_type (KvDiskKvType) after kv_disk_model. A
 * type other than F32 also goes into m's key, so stores of two types on
 * one directory treat each other's files as another model's: never
 * matched, never removed as invalid, evicted by the budget alone. */
void kv_disk_model_kv_type(KvDiskModel *m, int kv_type);

/* The store's clock in nanoseconds: the wall clock (xtc_clock_real), which
 * the file system stamps mtimes with, so a file's age is its wall age; under
 * libxtc's virtual clock (a deterministic simulation run) the virtual time
 * instead, with no offset from real time, so a run replays from its seed.
 * Any thread. */
int64_t kv_disk_now_ns(void);

/* Opens (creating) dir with a budget of budget_bytes for every file in it,
 * and scans it. Returns 0, or -1 when dir cannot be created or read. */
int  kv_disk_open(KvDisk **out, const char *dir, uint64_t budget_bytes, const KvDiskModel *m);
void kv_disk_close(KvDisk *d);

/* Writes c (now_s: seconds since the epoch), replacing checkpoints it
 * extends and evicting others to fit. Returns 0, or -1 when it does not
 * fit the budget or the write failed (nothing left behind). */
int  kv_disk_put(KvDisk *d, const KvDiskCkpt *c, int64_t now_s);

/* kv_disk_put in three steps, for a store that writes on another thread
 * than the one holding the index (kvstore's writer proc, row 3-68). On
 * the index's thread: kv_disk_put_prepare makes room for c and names its
 * file in w (0), or says it is not written (1: a checkpoint holds it
 * already; -1: it does not fit, and nothing was evicted), and drops the
 * entry it replaces, so no load picks that file while it is rewritten.
 * NB: c is borrowed until the finish: until then the write counts
 * against the budget as a pending one, and the shorter checkpoints c
 * extends count as free, stay on disk and readable (row 3-68 review F2),
 * and are never evicted for a later prepare (row 3-71). On
 * any thread, with no index: kv_disk_write writes w's file whole under w's
 * temporary name, then renames it into place (a reader opens only whole
 * files); 0 or -1. Back on the index's thread: kv_disk_put_finish (c and
 * whether the write landed) counts the write, removes the checkpoints c
 * extends when it landed, and rescans the directory, evicting to the
 * budget, as kv_disk_put does. */
typedef struct {
    char        dir[1024];
    KvDiskModel m;
    char        name[32];
    char        tmp[32];  /* its temp file's name in dir, unique to this write */
    uint64_t    bytes;   /* the file's, counted pending from prepare to finish */
} KvDiskWrite;
int  kv_disk_put_prepare(KvDisk *d, const KvDiskCkpt *c, int64_t now_s, KvDiskWrite *w);
int  kv_disk_write(const KvDiskWrite *w, const KvDiskCkpt *c, int64_t now_s);
void kv_disk_put_finish(KvDisk *d, const KvDiskWrite *w, const KvDiskCkpt *c, int ok,
                        int64_t now_s);
/* The writes prepared and never finished whose file is not in the
 * directory: what an index whose owner was cut short did not get onto the
 * disk. A write that landed without its finish is not one of them. */
int  kv_disk_unwritten(const KvDisk *d);
/* Evicts the oldest, least hit checkpoints until the directory fits the
 * budget, as kv_disk_put_finish does after a write; rescan first when
 * rescan is nonzero (a file may have landed with no put_finish: a write
 * whose store's server died while it was pending, row 3-81), else on the
 * index as it stands (kv_disk_open's own scan). */
void kv_disk_settle(KvDisk *d, int rescan, int64_t now_s);

/* The checkpoint written under kv_key sharing the longest token prefix
 * with tokens[0..n), at most max positions of it: returns the match (0:
 * none) and its id. */
int  kv_disk_match_tokens(KvDisk *d, uint64_t kv_key, const int *tokens, int n, int max, int *id);

/* Reads positions [0, n) of checkpoint id into a malloc'd *kv (payload
 * layout) and counts a hit. Returns 0; -1 when the file is gone or
 * corrupt (it is removed and forgotten). */
int  kv_disk_load(KvDisk *d, int id, int n, void **kv, int64_t now_s);

void kv_disk_stats(const KvDisk *d, KvDiskStats *st);

/* Calls fn for each checkpoint of this model in the index, as of the
 * last scan (any order): its tokens and kv_key. */
typedef void (*KvDiskEntryFn)(void *ud, const int *tokens, int n, uint64_t kv_key);
void kv_disk_each(const KvDisk *d, KvDiskEntryFn fn, void *ud);

/* A number that changes whenever the index (what kv_disk_each lists) may
 * have changed: a scan, a write, a removal. */
unsigned long long kv_disk_generation(const KvDisk *d);

/* Payload rows to and from a RunState's generic F32 KV cache (contiguous
 * or paged: kv_row), positions [from, to): gather fills kv (positions
 * [0, to - from) of the payload), scatter writes them back. An F32
 * store's payload only. */
void kv_disk_gather(const KvDiskModel *m, const RunState *s, int from, int to, float *kv);
void kv_disk_scatter(const KvDiskModel *m, RunState *s, int from, int to, const float *kv);

/* An identity for the model file mapped at data[0..size): a hash of its
 * size, its first head_bytes (a GGUF's header, metadata and tensor infos)
 * and KV_DISK_ID_SAMPLES pages spread over the rest, so a file of another
 * revision, quantization or fine-tune under the same name gets another id
 * without reading the whole file. */
uint64_t kv_disk_file_id(const void *data, size_t size, size_t head_bytes);

/* The model description for cfg. Its key hashes weights_id (the file's
 * kv_disk_file_id), extra (a CLI's --lora adapter id, else 0), the shape
 * and every RoPE setting that changes a K row (theta, scaling, YaRN, the
 * pair layout, partial rotary, frequency factors), so a checkpoint is
 * matched only by the model and settings that would compute its rows. */
void kv_disk_model(KvDiskModel *m, const Config *cfg, uint64_t weights_id, uint64_t extra);

#endif /* DAVROS_KV_CACHE_KV_DISK_H */
