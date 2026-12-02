#ifndef DAVROS_API_KV_EVENTS_H
#define DAVROS_API_KV_EVENTS_H

/*
 * api/kv_events — KV block events for an external KV-cache router
 * (2026-11-29, ROADMAP 3.17 and 3.25).
 *
 * The paged KV pools (one per engine) record the blocks they cache and
 * drop (kv_cache/kv_pool.h); an engine whose KV is contiguous (--parallel
 * 1, device parts, MLA, recurrent models) describes its prefix records the
 * same way (kv_cache/kv_records.h). Each engine hands its events to this
 * hub between steps (kv_events_add and kv_events_commit, on the engine
 * proc). The hub numbers
 * them in one sequence, keeps the newest KV_EVENTS_KEEP of them for
 * subscribers that reconnect, and keeps the set of blocks every engine
 * holds, so a router that starts late reads a snapshot first and then
 * follows the stream from that snapshot's sequence.
 *
 * Events are vLLM's KVEventBatch shapes (vllm/distributed/kv_events.py), as
 * JSON, so llm-d's and Dynamo's indexers can read them with a JSON decoder
 * in place of msgspec:
 *   {"seq": N, "ts": seconds, "data_parallel_rank": engine,
 *    "events": [{"type": "BlockStored", "block_hashes": [h],
 *                "parent_block_hash": p | null, "token_ids": [...],
 *                "block_size": 16, "lora_id": id | null, "medium": "CPU" | "GPU",
 *                "lora_name": null, "session_id": s | null}
 *             | {"type": "BlockRemoved", "block_hashes": [h], "medium": ...}
 *             | {"type": "AllBlocksCleared"}]}
 * Hashes are kv_pool_hash values, unsigned 64-bit; they chain through the
 * parent and cover the tokens, the LoRA adapter, cache_salt and steering.
 * vLLM sends over ZMQ PUB; davros has no ZMQ, so the stream is SSE on the
 * HTTP server (GET /v1/kv_events), behind --api-key and --tls-cert like
 * every other route.
 *
 * Thread-safe: engines publish and request procs read under one mutex.
 */

#include "kv_cache/kv_pool.h"

#include <stddef.h>
#include <stdint.h>

#define KV_EVENTS_KEEP   4096   /* event batches kept for reconnecting subscribers */
/* And at most this much of their text (the newest always). */
#define KV_EVENTS_KEEP_BYTES (16u << 20)
/* GET /v1/kv_events streams at once (a router needs one or two). */
#define KV_EVENTS_MAX_SUBSCRIBERS 8
#define KV_EVENTS_POOL   4096   /* each engine pool's own ring between drains */

typedef struct KvEvents KvEvents;

/* A hub for n_engines engines whose first batch is seq_base + 1; NULL out
 * of memory. The server passes its start time in microseconds, so the
 * sequence of an earlier process (a subscriber's Last-Event-ID after a
 * restart) is below this one's and gets a gap event, not a silent skip. */
KvEvents *kv_events_new(int n_engines, int block_size, long long seq_base);
void      kv_events_free(KvEvents *h);

/* The engine argument of kv_events_add and kv_events_commit for the disk
 * checkpoints (--kv-disk-dir): one tier the engines share. Its batches say
 * data_parallel_rank 0 and medium "STORAGE" (vLLM's MEDIUM_STORAGE), and
 * its blocks are held apart from the engines' (the same prefix in memory
 * and on disk is two copies: removing one leaves the other), listed in the
 * snapshot's "storage". */
#define KV_EVENTS_STORAGE (-2)

/* The "medium" engine's events name (vLLM's MEDIUM_GPU, MEDIUM_CPU):
 * "CPU" until set; "GPU" for an engine whose KV lives on device parts.
 * The string is borrowed (a literal). Before any event. */
void kv_events_set_medium(KvEvents *h, int engine, const char *medium);

/* Engine `engine` hands over its pool's new events (call with the
 * events batch_core_take_kv_events gives, from inside its callback:
 * kv_events_add for each, then kv_events_commit once). lost: the pool's
 * events_lost so far; when it grew, the batch says so ("lost" field) and
 * a subscriber must take a new snapshot. */
void kv_events_add(KvEvents *h, int engine, const KvPoolEvent *e, const int *tokens);
void kv_events_commit(KvEvents *h, int engine, long long lost);

/* When lost (the pool's events_lost) grew since the last commit, so the
 * hub missed events: replaces engine's set of held blocks with the pool's
 * own, which each(src, fn, ud) lists by calling fn for every block it holds
 * (as batch_core_kv_blocks_each does); otherwise does nothing. Call it on
 * the engine proc, where the pool is quiet, after the events are added and
 * before kv_events_commit sends the lost batch, so a subscriber that reads
 * the snapshot after that batch gets the pool's state. */
void kv_events_resync(KvEvents *h, int engine, long long lost,
                      int (*each)(void *src, KvPoolBlockFn fn, void *ud), void *src);

/* The newest sequence number (seq_base: none yet). */
long long kv_events_seq(KvEvents *h);

/* The batches after `since` (0: from the first), as SSE events ("id:
 * <seq>\ndata: <json>\n\n" each), into a heap string, at most max_bytes of
 * them (0: no limit). *next is the last sequence written (since when
 * none). When `since` is older than the oldest batch kept, or is not a
 * sequence of this hub (below seq_base, or ahead of the newest), the
 * first event is a gap event
 * ("event: gap"), so the subscriber knows to take a snapshot, *next is at
 * least the sequence before the oldest kept, and the oldest kept batch
 * follows the gap whatever its size. NULL out of memory; "" when there is
 * nothing new. */
char *kv_events_since(KvEvents *h, long long since, size_t max_bytes, long long *next);

/* Every block the engines hold now, as JSON: {"seq": N, "block_size": B,
 * "engines": [{"engine": k, "blocks": [[hash, parent | null, lora | null],
 * ...]}], "storage": [[hash, parent | null, lora | null], ...]}. A
 * subscriber that reads this, then the stream from "seq", misses nothing.
 * Heap; NULL out of memory. */
char *kv_events_snapshot(KvEvents *h);

/* Slots in engine's table of held blocks (what the snapshot walks): about
 * four per block held, never fewer than 1024. */
size_t kv_events_table_slots(KvEvents *h, int engine);

#endif /* DAVROS_API_KV_EVENTS_H */
