#ifndef DAVROS_KV_CACHE_KVSTORE_H
#define DAVROS_KV_CACHE_KVSTORE_H

/*
 * kv_cache/kvstore — the "kvstore" xtc_svr that owns the disk KV checkpoint
 * directory (--kv-disk-dir, --kv-disk-mb; ROADMAP 3.15).
 *
 * One supervised proc owns the KvDisk (kv_cache/kv_disk.h): every scan,
 * read and eviction runs there, one at a time, with xtc_aio, so the loop
 * never blocks on the directory and no lock guards it. The writes run in
 * a second child, the writer (row 3-68): the server makes room for a
 * checkpoint and names its file, the writer writes it whole under a
 * temporary name and renames it, and the server, which counts a pending
 * write as held, keeps answering lookups meanwhile. A request is masked
 * against kills for its whole run (a killed server finishes its read, a
 * killed writer its write), and each incarnation rescans the directory,
 * so a restart loses nothing but the hit counts not yet written and the
 * writes the dead proc held.
 *
 * Clients run on the device threads (plain OS threads: xtc_svr_call parks
 * them on a notify until the reply) or on procs:
 *   - kvstore_put_state: hand a checkpoint over (fire and forget, a cast);
 *     the server frees it after the write;
 *   - kvstore_load: the K/V of the checkpoint sharing the longest token
 *     prefix, read in the server and copied into the caller's RunState by
 *     the caller (it owns the state); in two halves, kvstore_fetch (on a
 *     proc of the engine's, for the batch core) and kvstore_place (the
 *     copy, on the device thread).
 * With no server running (no --kv-disk-dir, or between incarnations) the
 * calls do nothing and report a miss. On the app's drain the server stays
 * until the engine proc is gone, and the writer until the server is, so
 * the engine's shutdown checkpoints are written: add both as static
 * children of the app beside "engine" (kvstore_prepare).
 */

#include "kv_cache/kv_disk.h"
#include "kv_cache/kv_key.h"
#include "kv_cache/kv_pool.h"

#include <xtc_orc.h>
#include <xtc_reg.h>
#include <xtc_svr.h>
#include <stdatomic.h>
#include <stdint.h>

/* Written puts' payload buffers kept for reuse (KvStore.stage). */
#define KVSTORE_STAGE_MAX 4

/* Why a checkpoint was not written (KvStore.drops, /metrics
 * davros_kv_disk_write_drops_total{cause}): inflight_cap was full; the
 * write failed; no writer took it (none started, between incarnations,
 * or one that died holding it); the server was gone; the server's mailbox
 * was full. */
enum { KV_DROP_CAP, KV_DROP_WRITE, KV_DROP_WRITER, KV_DROP_SERVER, KV_DROP_BUSY, KV_DROP_N };

typedef struct KvStore {
    char            dir[1024];
    uint64_t        budget;
    KvDiskModel     model;
    int             min_tokens;   /* shortest sequence worth a checkpoint */
    xtc_reg_t      *reg;          /* where the server is "kvstore" */
    KvDisk         *disk;         /* the incarnation's; NULL between them */
    uint64_t        engine_ref;   /* draining: the monitor on the engine */
    xtc_svr_child_t child;
    /* The writer (row 3-68): a child of the app beside the server
     * (kvstore_writer_main), which hands it each checkpoint to write and
     * keeps answering lookups meanwhile. The server finds it by its name
     * and monitors it (writer_ref); its DOWN drops the writes it held.
     * The server's own state, touched on the server proc only. */
    xtc_pid_t       writer;
    uint64_t        writer_ref;
    struct KvPending *pending;    /* writes handed to the writer, not done */
    atomic_int      n_pending;    /* read by any thread (kvstore_unwritten) */
    int             draining;     /* the engine is gone: stop once idle (pending_settled) */
    struct KvAsk   *asks;         /* deferred 'C' replies, sent when n_pending is 0 */
    uint64_t        write_seq;    /* the last pending write's number (never reused) */
    /* Bytes of puts this incarnation has taken ('P' casts handled) and not
     * yet released: the part of inflight that a dead server's successor
     * gives back (row 3-78). Server proc. */
    uint64_t        held_bytes;
    /* Counters for /metrics and /v1/prompt_cache (any thread). put_drops:
     * checkpoints not written, also by cause in drops[] (KV_DROP_*).
     * demote_missed: block-cache sequences evicted before a demote wrote
     * them (row 3-62; the batch core counts them). */
    atomic_llong    puts, put_drops, loads, load_tokens, demote_missed;
    atomic_llong    drops[KV_DROP_N];
    int             no_writer_warned;   /* server proc: warned since the writer went */
    /* Bytes of checkpoints handed over and not yet written (kvstore_reserve). */
    atomic_llong    inflight;
    uint64_t        inflight_cap;   /* KVSTORE_INFLIGHT_CAP; tests may lower it */
    /* Payload buffers of written puts, kept for the next put so its copy
     * takes no page faults on the caller's thread (kvstore_stage_take):
     * at most KVSTORE_STAGE_MAX of them, inflight_cap bytes together,
     * freed by the writer once the disk has been idle KVSTORE_STAGE_IDLE_S. */
    struct xtc_amutex *stage_mu;
    void           *stage[KVSTORE_STAGE_MAX];
    uint64_t        stage_sz[KVSTORE_STAGE_MAX];
    uint64_t        stage_bytes;
    atomic_llong    stage_hits;     /* puts that took a kept buffer (tests) */
    int64_t         stage_idle_ns;  /* KVSTORE_STAGE_IDLE_S; tests may lower it */
    /* Bytes of read buffers the batch core's jobs hold, from the read's
     * start until the job starts or ends (kvstore_read_reserve). */
    atomic_llong    reading;
    uint64_t        read_cap;       /* KVSTORE_READ_CAP; tests may lower it */
    atomic_int      entries;
    atomic_llong    bytes, evictions, corrupt;
    /* --kv-events (ROADMAP 3.25): the checkpoints as KV block events,
     * from the server proc after each change of the directory's index
     * (kvstore_events). NULL: none. */
    struct KvRecords *events;
    KvPoolEventFn     event_fn;
    void             (*event_commit)(void *ud);
    void             *event_ud;
    unsigned long long events_gen;   /* the index generation last published */
    /* The KvKey of each kv_key this process wrote under, so a salted or
     * adapter checkpoint hashes as its requests do (kvstore_events). */
    struct KvStoreKeys *keys;
} KvStore;

extern const char *const kvstore_drop_cause[KV_DROP_N];
/* One counter per cause. C99 has no static_assert: a negative array size
 * fails the build. */
typedef char kvstore_drops_per_cause[sizeof(((KvStore *)0)->drops) /
                                     sizeof(((KvStore *)0)->drops[0]) == KV_DROP_N ? 1 : -1];

/* Puts beyond this many bytes waiting for the disk are dropped (each one
 * is a heap copy of the prompt's KV until it is written), except that one
 * put is always taken when none waits. */
#define KVSTORE_INFLIGHT_CAP ((uint64_t)1 << 30)

/* The share of inflight_cap the block cache's demotes (row 3-62) may begin
 * into: a demote starts only while the checkpoints waiting for the disk
 * and its own bytes fit in inflight_cap / KVSTORE_DEMOTE_SHARE, so the
 * rest stays free for requests' own checkpoints. Row 3-75 (c7i.4xlarge,
 * SmolLM2-1.7B, 4 rounds against the idle-disk gate): a quarter changed
 * nothing (two waiting prompt checkpoints already fill it); a half ran
 * 50-200% more demotes and cut returning turns' TTFT p99 at 4 clients
 * from 1635 to 1168 ms, with new-prompt TTFT within the A/A spread. */
#define KVSTORE_DEMOTE_SHARE 2

/* Reads beyond this many bytes held wait for one to be freed (each holds
 * its checkpoint's KV on the heap until its job takes a slot), except that
 * one read is always taken when none is held. */
#define KVSTORE_READ_CAP ((uint64_t)1 << 30)

/* Before the app starts; dir NULL or "" leaves the store off (every call a
 * no-op). Returns 0. */
int  kvstore_init(KvStore *k, const char *dir, uint64_t budget_bytes, const KvDiskModel *m,
                  int min_tokens);
int  kvstore_enabled(const KvStore *k);
/* The checkpoints handed to the writer and not known to be on disk (any
 * thread). The write in progress is one of them until the server hears of
 * its end. *busy, when given: 1 while those or a put on its way to the
 * server remain. */
int  kvstore_unwritten(const KvStore *k, int *busy);
/* The log's one line for n > 0 checkpoints a stop cut off. */
void kvstore_warn_unwritten(int n, const char *dir);

/* In the app thread before xtc_app_start; then add the store's two
 * children (kvstore_child_specs) under a supervisor whose registry is reg.
 * The writer does the disk writes; the supervisor restarts it like any
 * child, and the puts handed to an incarnation that died are dropped
 * (counted in put_drops). On the drain it stays until the server ends. */
#define KVSTORE_WRITER "kvstore-writer"

/* Seconds the disk stays idle (no write, none waiting) before the writer
 * frees the put buffers kept for reuse (row 3-77). */
#define KVSTORE_STAGE_IDLE_S 5
void kvstore_prepare(KvStore *k, xtc_reg_t *reg);
void kvstore_writer_main(void *arg);

/* The store's two children for an app whose registry is reg (after
 * kvstore_prepare): out[0] the server "kvstore", out[1] the writer
 * KVSTORE_WRITER, both TRANSIENT, sched_class cls (NULL: the default).
 * Start both: a server without its writer drops every put (KV_DROP_WRITER,
 * warned once). Returns 2. */
int kvstore_child_specs(KvStore *k, xtc_exec_class_t cls, xtc_child_spec_t out[2]);

/* Accounts for a put of `bytes` about to be handed to the server: returns
 * 0 when it fits under inflight_cap (or nothing waits), else -1 with
 * put_drops counted. kvstore_release gives the bytes back once the server
 * has written (or dropped) the checkpoint. Any thread; kvstore_put_state
 * calls both. */
int  kvstore_reserve(KvStore *k, uint64_t bytes);
void kvstore_release(KvStore *k, uint64_t bytes);

/* The same for a read's buffer under read_cap, with no drop counted: a
 * caller refused waits and asks again. kvstore_read_bytes is the most a
 * kvstore_fetch of at most max positions returns. Any thread. */
int      kvstore_read_reserve(KvStore *k, uint64_t bytes);
void     kvstore_read_release(KvStore *k, uint64_t bytes);
uint64_t kvstore_read_bytes(const KvStore *k, int max);

/* The disk key of KV computed under key k (the adapter's file hash, the
 * cache_salt and the prefill device), in *out. Returns 0, or -1 when such KV must not be
 * persisted: steering's key is the vector's address, which another
 * process (or a reloaded vector) can reuse for other directions. */
int  kvstore_key(KvKey k, uint64_t *out);

/* Builds a checkpoint of s's positions [0, n), computed under key (tokens
 * copied) and casts it to the server, which writes it unless it adds fewer
 * than min_tokens positions to the longest prefix a checkpoint already
 * holds, or (KV_DISK_COLD) less than a quarter of n. The
 * caller never waits for the server, except a KV_DISK_SHUTDOWN put, which
 * asks the server first and so waits for the puts before it. Dropped (-1,
 * a put_drop) when the checkpoints waiting for the disk already hold
 * inflight_cap bytes. Returns 0 (put, or not worth one) or -1 (also for
 * a store whose payload is not F32: a device parts' store). */
int  kvstore_put_state(KvStore *k, KvKey key, const RunState *s, const int *tokens, int n,
                       int reason);



/* Loads, into s's positions [have, m), the checkpoint under key sharing
 * the longest prefix m of tokens[0..n) when m > have (at most max positions; s holds
 * positions [0, have) of tokens already). Returns m, or have when nothing
 * longer was loaded (always, for a store whose payload is not F32).
 * Waits for the server's read: kvstore_fetch and kvstore_place (an F32
 * store's) are the same in two halves, for a caller that must not wait
 * (the batch core's device thread). */
int  kvstore_load(KvStore *k, KvKey key, RunState *s, const int *tokens, int n, int have, int max);

/* The read half of kvstore_load. In f: key, tokens[0..n), have and max;
 * out: kv, positions [0, m) of the checkpoint sharing the longest prefix
 * m of tokens (at most max), one heap buffer of
 * kv_disk_bytes_per_pos(&k->model) * m bytes the caller frees, when
 * m > have (else NULL, m = have); and held, the longest prefix of tokens
 * any checkpoint holds (-1: no server asked), which kvstore_worth takes.
 * pays (NULL: always read), when set, is asked in the server between the
 * index match and the file's read whether reading positions [0, m) for
 * [have, m) pays (non-zero: read); a no leaves kv NULL and m = have, and
 * still sets held. It runs on the server proc: it may only read atomics.
 * Waits for the server: from a proc it parks only that proc. */
typedef struct KvFetch {
    KvKey      key;
    const int *tokens;
    int        n, have, max;
    void      *kv;
    int        m, held;
    int      (*pays)(void *ud, int have, int m);
    void      *pays_ud;
} KvFetch;
void kvstore_fetch(KvStore *k, KvFetch *f);

/* The copy half: positions [have, m) of a kvstore_fetch buffer into s, a
 * memcpy per layer and head (kv_disk_scatter), counted as a load. An F32
 * store's buffer only (gen_session's kv_disk_fits keeps the others out). */
void kvstore_place(KvStore *k, RunState *s, const float *kv, int have, int m);

/* Counts a load of m positions a caller copied elsewhere (the batch
 * core's device parts), as kvstore_place counts its own. */
void kvstore_note_load(KvStore *k, int m);

/* Whether a checkpoint of n positions is worth a write (the server's rule,
 * for a caller that can skip the copy): it adds at least min_tokens
 * positions to the held the store holds already and, for reason
 * KV_DISK_COLD, at least a quarter of n. */
int  kvstore_worth(const KvStore *k, int n, int held, int reason);

/* The same without a RunState (a device part's KV, read and written
 * through DvBackendOps kv_read / kv_write).
 *   kvstore_put_begin: *out = a checkpoint of tokens[0..n) to fill (its kv:
 *     n payload rows of kv_disk_bytes_per_pos bytes, kv_disk's layout), or
 *     NULL when the store would not take it (returns 0) or on an error (-1).
 *   kvstore_put_gather: copies s's positions [from, to) into it, in any
 *     order of pieces, for a caller that must not spend the whole copy at
 *     once (the batch core's demote, row 3-62). An F32 store's only (the
 *     paged CPU pool's; a typed store serves device parts).
 *   kvstore_put_end: hands a filled one to the store (kvstore_put_state's
 *     cast); kvstore_put_abort frees one unfilled, uncounted. Either ends it.
 * Neither waits for the server (but a KV_DISK_SHUTDOWN put_begin, as
 * kvstore_put_state). Any one thread per checkpoint. */
int  kvstore_put_begin(KvStore *k, KvKey key, const int *tokens, int n, int reason,
                       KvDiskCkpt **out);
void kvstore_put_gather(KvStore *k, KvDiskCkpt *c, const RunState *s, int from, int to);
int  kvstore_put_end(KvStore *k, KvDiskCkpt *c, KvKey key);
void kvstore_put_abort(KvStore *k, KvDiskCkpt *c);

/* --kv-events: publish the checkpoints of this model, each as the chain
 * of its full blocks of block_size tokens hashed as the paged pool hashes
 * them (kv_cache/kv_records.h), through fn (each event) and commit(ud)
 * (once per change), from the server proc. A checkpoint whose kv_key is
 * neither 0 (the base model, no salt, the CPU's arithmetic) nor one this
 * process wrote has no KvKey to hash with and is not published. Before
 * the app starts. Returns 0, or -1 out of memory. */
int  kvstore_events(KvStore *k, int block_size, KvPoolEventFn fn, void (*commit)(void *ud),
                    void *ud);

/* After the app is gone: frees what the last incarnation left. A server
 * that was ended without its terminate (the app's forced stop) leaves its
 * index: the writes it had prepared whose file is not on disk are named,
 * by their number, in one WARN line. */
void kvstore_fini(KvStore *k);

#endif /* DAVROS_KV_CACHE_KVSTORE_H */
