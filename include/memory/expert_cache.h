#ifndef DAVROS_MEMORY_EXPERT_CACHE_H
#define DAVROS_MEMORY_EXPERT_CACHE_H

/*
 * memory/expert_cache: routed MoE experts streamed from the model file into
 * a bounded RAM cache (--expert-stream, ROADMAP 5.8, ds4 §4.1).
 *
 * Without it every routed expert is read through the model's mmap: the
 * kernel faults pages in on first touch (4 KiB at a time, behind the
 * readahead it guesses) and evicts them by its own LRU, which on a model
 * larger than RAM also evicts the attention weights and the KV cache. With
 * it, a fixed set of slots, each one expert's gate, up and down matrices,
 * holds the experts recently used; a miss is read from the model's file (a
 * split GGUF's file that holds the matrix) in one positioned read per
 * matrix, into the slot. The files are opened for direct
 * I/O so the reads bypass the page cache, which takes effect only where
 * the fds report it (expert_cache_fd_direct); where the file system
 * refuses direct I/O (tmpfs), and on Windows, where libxtc's open is
 * buffered, every read goes through the page cache and leaves a second
 * copy of the expert there.
 *
 * Reads run on libxtc: a private loop on one thread ("expert-io") runs one
 * fiber per expert being read, each parked in one xtc_aio_preadn for its
 * three matrices (libxtc 2.5), so the reads of a layer's picks are in flight
 * together (io_uring when davros is built with
 * XTC_IO_BACKEND=uring, the blocking pool otherwise). The forward pass asks
 * for a layer's picks, waits until they are in, computes, and releases them.
 *
 * Eviction is CLOCK with a small use count per slot (a slot used often
 * survives a few sweeps). A slot in use by a forward pass is pinned and never
 * evicted. When every slot is pinned, or a read fails, the expert is
 * served from the mmap instead: the bytes are the same, so the text is too.
 *
 * Any thread may call the acquire and release functions; several forward
 * passes (CPU device threads of several models) can share one cache.
 *
 * NB: a model file truncated or rewritten while the process runs kills it
 * with SIGBUS (as without the cache): the kept tensors and a fallback read
 * go through the mapping.
 */

#include <stddef.h>
#include <stdint.h>

typedef struct ExpertCache ExpertCache;

/* One expert's matrices: where they lie in the files and in the mapping. */
typedef struct {
    int            file[3];  /* index into ExpertCacheOpts.paths of gate, up, down */
    uint64_t       off[3];   /* their offsets in that file */
    size_t         bytes[3]; /* their lengths */
    const uint8_t *mapped[3];/* the same bytes in the mmap (the fallback) */
} ExpertSrc;

/* What a layer's expert table looks like to the cache: the files, offsets and
 * mapped addresses of expert e of layer l (fills *out; 0, or -1 when l or e
 * is out of range). */
typedef int (*ExpertSrcFn)(void *user, int layer, int expert, ExpertSrc *out);

/* The most files a model's experts may lie in (gguf-split writes at most
 * 512, src_model.c's bound). */
#define EXPERT_CACHE_MAX_FILES 512

typedef struct {
    const char *const *paths; /* the model's files, opened read-only (a split GGUF: each) */
    int         n_paths;      /* 1 to EXPERT_CACHE_MAX_FILES */
    int         n_layers;     /* layer count of the model (every layer, MoE or not) */
    int         n_experts;    /* routed experts per MoE layer */
    size_t      budget_bytes; /* RAM for the slots; at least one layer's top-k */
    size_t      slot_bytes;   /* the largest expert's gate + up + down bytes */
    int         min_slots;    /* fewest slots the cache may have (top-k + 1) */
    ExpertSrcFn src;
    void       *src_user;
    int         direct;       /* 1: open for direct I/O (used when the fd reports it) */
    size_t      io_chunk;     /* bytes per read request; 0 = 64 MiB (tests set less) */
} ExpertCacheOpts;

/* Counters since expert_cache_create (expert_cache_stats). */
typedef struct {
    uint64_t hits;        /* acquires served from a slot */
    uint64_t misses;      /* acquires that read the file */
    uint64_t waits;       /* acquires that waited for another caller's read */
    uint64_t fallbacks;   /* acquires served from the mmap (no slot, or a failed read) */
    uint64_t evictions;   /* slots given to another expert */
    uint64_t prefetched;  /* reads started by expert_cache_prefetch */
    uint64_t preloaded;   /* experts expert_cache_preload read in */
    uint64_t read_bytes;  /* bytes read from the file */
    int64_t  read_ns;     /* summed time of the reads (submit to done, per expert) */
    int64_t  wait_ns;     /* time callers spent waiting for reads */
    int      n_slots;
    int      direct;      /* the files' fds read past the page cache (expert_cache_fd_direct) */
} ExpertCacheStats;

/* Opens the files, allocates the slots and starts the read thread. Prints
 * the reason on stderr and returns NULL when the budget cannot hold
 * min_slots slots, a file cannot be opened or the thread cannot start. */
ExpertCache *expert_cache_create(const ExpertCacheOpts *opts);

/* Stops the read thread (after the reads in flight) and frees the slots.
 * No acquire may be outstanding. NULL is a no-op. */
void expert_cache_destroy(ExpertCache *c);

/* One acquired expert: its gate, up and down matrices in RAM (a slot), or
 * in the mapping when it could not be cached. */
typedef struct {
    const uint8_t *p[3];
    int            slot;     /* the pinned slot, or -1 (mapping, or no expert) */
} ExpertRef;

/* Pins experts[0..n) of `layer` and starts reading the ones not cached; a
 * negative expert is skipped (NULL pointers). refs[i] is filled by
 * expert_cache_wait. Returns 0, or -1 for bad arguments (nothing pinned). */
int expert_cache_acquire(ExpertCache *c, int layer, const int *experts, int n, ExpertRef *refs);

/* The longest expert_cache_wait waits for reads, in all (ns). */
#define EXPERT_CACHE_WAIT_NS ((int64_t)2000000000)

/* Waits until every expert of an acquire is readable and fills refs[0..n)
 * with its pointers: the mapping's for an expert that found no free slot,
 * whose read failed, or whose read had not finished EXPERT_CACHE_WAIT_NS
 * after the call began (that slot keeps reading, and serves later acquires
 * once done). Such a ref comes back with slot -1. Any thread or fiber. */
void expert_cache_wait(ExpertCache *c, int layer, const int *experts, int n, ExpertRef *refs);

/* Unpins the slots of an acquire (after the forward pass is done with them). */
void expert_cache_release(ExpertCache *c, const ExpertRef *refs, int n);

/* Starts reading experts[0..n) of `layer` into free slots without waiting
 * and without pinning them (a prediction for a later layer). Experts already
 * cached or being read are skipped, and so is the rest when no slot can be
 * taken without evicting an expert used since the last sweep. */
void expert_cache_prefetch(ExpertCache *c, int layer, const int *experts, int n);

/* Reads experts (layers[i], experts[i]), i in [0, n), in that order into
 * free slots, and waits for them: a list's hottest first (a hotlist). It
 * stops at the first that finds no free slot, so it never evicts, and each
 * expert it reads counts as used once for CLOCK. Waits at most 30 s per
 * batch of 64 reads (a read still running then lands later, uncounted).
 * Returns how many it read in. */
int expert_cache_preload(ExpertCache *c, const int *layers, const int *experts, int n);

/* Copies how many times each expert was acquired since expert_cache_create
 * into out[layer * n_experts + expert] (n_layers * n_experts counts). */
void expert_cache_picks(const ExpertCache *c, uint64_t *out);

void expert_cache_stats(const ExpertCache *c, ExpertCacheStats *out);

/* 1 when reads on fd bypass the page cache: O_DIRECT is in its F_GETFL
 * flags where the platform defines O_DIRECT; 1 elsewhere (macOS, Windows,
 * illumos cannot report it, and the direct open is trusted). The cache reads
 * with direct I/O's alignment only when this says 1. */
int expert_cache_fd_direct(int fd);

/* Slots a budget of `budget_bytes` holds for experts of slot_bytes each
 * (with the alignment padding each slot needs). */
int expert_cache_slots_for(size_t budget_bytes, size_t slot_bytes);

#endif /* DAVROS_MEMORY_EXPERT_CACHE_H */
