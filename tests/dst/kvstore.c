/*
 * tests/dst/kvstore.c: the disk KV store's server and writer under
 * libxtc's deterministic simulation (row 2-33). Built only by `make
 * check-dst` against a libxtc configured --with-io-backend=sim; not part
 * of `make test`.
 *
 * What runs is what http_server.c runs: the real kvstore.c server
 * ("kvstore", xtc_svr_child_main) and its writer child (KVSTORE_WRITER)
 * as TRANSIENT static children of an app, over the real kv_disk.c on a
 * real directory (the sim does real file I/O, with its seeded fault
 * models on top). What is simulated:
 *   - the clients: 3 to 8 procs on the app's other loops, each with a
 *     seeded script of puts and lookups over a few token families (so
 *     checkpoints extend, cover and evict one another): a whole put
 *     (kvstore_put_state), a put in pieces as the batch core's demote
 *     makes one (kvstore_put_begin, kvstore_put_gather a seeded piece at
 *     a time with sleeps between, then kvstore_put_end, or
 *     kvstore_put_abort at a seeded point, the demote's cancel), a
 *     shutdown put (KV_DISK_SHUTDOWN, which asks the server first), and
 *     a lookup (kvstore_fetch);
 *   - a slow disk: each write parks the writer a seeded while (the
 *     davros.kvstore.write injection point);
 *   - faults: in some runs the sim's file I/O defers completions and
 *     fails some (EIO, short), and in some it tears writes and corrupts
 *     reads, which the store's chunk hashes must catch, and some writes'
 *     payload or model_key is flipped on disk before their rename
 *     (on_synced), which the chunk and header hashes must catch;
 *   - chaos: the writer is killed at seeded times, often in a write, and
 *     so is the server, either at a lookup with its mailbox empty or from
 *     outside with 'P's and 'D's queued, which their cast destructors
 *     must give back (chaos_main, row 3-83);
 *   - the budget (--kv-disk-mb) is tight (two to five checkpoints) in
 *     half the runs, and the in-flight cap is small in a quarter.
 * The run is a pure function of the seed: same seed, same fingerprint.
 * libxtc's buggify is on (DST_KV_BUGGIFY=0 turns it off): every site,
 * proc.mbox.spurious_full among them, takes its pessimal branch in about
 * half the runs (g_buggify below).
 *
 * Invariants checked per seed:
 *   S1 no write counted twice: puts never exceed the writes the writer
 *      started, and puts + put_drops never exceed the puts handed over;
 *   S2 every reservation is released once: inflight and reading are 0
 *      at quiescence;
 *   S3 a load returns only whole checkpoints of the asked tokens, and
 *      its bytes are those tokens' KV (a torn write or a corrupt read
 *      never reaches a caller);
 *   S4 a dead writer's pending writes are dropped and counted: none is
 *      pending at quiescence, and a write in flight when its writer was
 *      killed is counted as a put or a drop, never neither;
 *   S5 the --kv-disk-mb bound: the directory's files total at most the
 *      budget at quiescence, and at each lookup while writes are pending,
 *      less the checkpoints a pending write replaces (prepare counts every
 *      pending write, row 3-71);
 *   S6 the published index matches the directory: at quiescence the
 *      server's entries and bytes are the files there.
 *   S5 and S6 hold also in a run where a server died with writes pending,
 *   whose writes land after it (the writer asks the next server to settle,
 *   row 3-81); the summary counts those runs.
 *
 * Planted bugs 16-23 (-DDAVROS_DST_INJECT_BUG=n, in kvstore.c and
 * kv_disk.c): 16 a 'D' from any sender is taken, 17 the writer's DOWN
 * keeps its writes pending, 18 a failed write counts as a put, 19 a load
 * skips the chunk hashes, 20 a put ignores the budget, 21
 * kvstore_put_abort keeps its bytes, 22 a 'P' or 'D' queued at a server's
 * death is freed unread (no cast destructor), 23 a scan skips the header
 * hash (caught by S6 through the model_key flips). `make check-dst-bugs`
 * requires the sweep to catch each.
 *
 * Usage: kvstore_bug0 [n_seeds] [base_seed]   (exit 1 on the first
 * failure, printing the seed; rerun with that seed as base and n_seeds 1
 * to replay)
 */
#include "core/f16.h"
#include "kv_cache/kv_disk.h"
#include "kv_cache/kvstore.h"

#include <xtc.h>
#include <xtc_app.h>
#include <xtc_exec.h>
#include <xtc_fs.h>
#include <xtc_inject.h>
#include <xtc_orc.h>
#include <xtc_proc.h>
#include <xtc_sim.h>
#include <xtc_svr.h>

#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define N_LOOPS   3
#define MS        (1000LL * 1000LL)
#define L         2
#define H         2
#define HD        4
#define MAXSEQ    256
#define FAMILIES  3     /* token families: prompts that share prefixes */
#define MAX_CLI   8
#define MAX_OPS   12
#define CHUNK     64    /* KV_DISK_CHUNK: puts are whole chunks or not */

static uint64_t draw(uint64_t bound) { return xtc_sim_rand(bound); }

/* ── The run's fingerprint ──────────────────────────────────────────────── */

static uint64_t g_fp;
static void fp_add(uint64_t a, uint64_t b) {
    g_fp ^= a + 0x9E3779B97F4A7C15ULL + (g_fp << 6) + (g_fp >> 2);
    g_fp ^= b * 0xBF58476D1CE4E5B9ULL;
}

/* ── The model and its KV ───────────────────────────────────────────────── */

/* Token t of family f at position p: families share no token, so a
 * prefix match never crosses one, and a family's prompts are prefixes of
 * one another. */
static int token(int f, int p) { return 100000 * (f + 1) + p; }

/* The KV a position holds is a pure function of its token and the
 * element, so any load can be checked against the tokens it was asked
 * for (S3), whichever put wrote it. Each element of each position of each
 * family has its own F16 bit pattern (finite: below 0x7c00), and its
 * value is that F16's, exact in F32 too, so one check serves both an F32
 * store and an F16 one. */
static uint16_t kv_code(int tok, int l, int h, int d, int v) {
    const int f = tok / 100000 - 1, p = tok % 100000;
    return (uint16_t)(1 + (((f * MAXSEQ + p) * L * H * HD + (l * H + h) * HD + d) * 2 + v));
}

static float kv_val(int tok, int l, int h, int d, int v) {
    return tn_f16_to_f32(kv_code(tok, l, h, d, v));
}

static KvDiskModel g_model;   /* this run's: F32 (format 3) or F16 (format 4), draw_run */
static int g_f16;              /* the store keeps F16 payloads, as a device part's (row 3-66) */

/* A RunState whose positions [0, n) hold family f's KV (contiguous
 * KV_CACHE_IDX layout, as kv_disk_gather reads it). */
typedef struct { float k[L * H * MAXSEQ * HD], v[L * H * MAXSEQ * HD]; RunState s; } Cache;

static void cache_fill(Cache *c, int f, int n) {
    memset(&c->s, 0, sizeof(c->s));
    c->s.key_cache = c->k;
    c->s.value_cache = c->v;
    c->s.max_seq_len = MAXSEQ;
    for (int p = 0; p < n; p++)
        for (int l = 0; l < L; l++)
            for (int h = 0; h < H; h++)
                for (int d = 0; d < HD; d++) {
                    size_t i = KV_CACHE_IDX(l, h, p, d, H, MAXSEQ, HD);
                    c->k[i] = kv_val(token(f, p), l, h, d, 0);
                    c->v[i] = kv_val(token(f, p), l, h, d, 1);
                }
}

/* Element i of a payload (kv_disk's layout: per position its K rows,
 * then its V rows), in this run's type: F16 code h, or its value. */
static void kv_set(void *kv, size_t i, uint16_t h) {
    if (g_f16) {
        memcpy((char *)kv + i * 2, &h, 2);
    } else {
        const float v = tn_f16_to_f32(h);
        memcpy((char *)kv + i * 4, &v, 4);
    }
}

static float kv_get(const void *kv, size_t i) {
    if (g_f16) {
        uint16_t h;
        memcpy(&h, (const char *)kv + i * 2, 2);
        return tn_f16_to_f32(h);
    }
    float v;
    memcpy(&v, (const char *)kv + i * 4, 4);
    return v;
}

/* 1 when payload kv holds family f's KV at positions [0, m). */
static int kv_matches(const void *kv, int f, int m) {
    const size_t half = (size_t)L * H * HD;
    for (int p = 0; p < m; p++)
        for (int l = 0; l < L; l++)
            for (int h = 0; h < H; h++)
                for (int d = 0; d < HD; d++) {
                    const size_t o = (size_t)p * 2 * half + ((size_t)l * H + h) * HD + d;
                    if (kv_get(kv, o) != kv_val(token(f, p), l, h, d, 0) ||
                        kv_get(kv, o + half) != kv_val(token(f, p), l, h, d, 1))
                        return 0;
                }
    return 1;
}

/* Fills positions [from, to) of a checkpoint's payload with family f's KV
 * in this run's type: for an F16 store, as a device part's kv_read does. */
static void kv_fill(void *kv, int f, int from, int to) {
    const size_t half = (size_t)L * H * HD;
    for (int p = from; p < to; p++)
        for (int l = 0; l < L; l++)
            for (int h = 0; h < H; h++)
                for (int d = 0; d < HD; d++) {
                    const size_t o = (size_t)p * 2 * half + ((size_t)l * H + h) * HD + d;
                    kv_set(kv, o, kv_code(token(f, p), l, h, d, 0));
                    kv_set(kv, o + half, kv_code(token(f, p), l, h, d, 1));
                }
}

/* ── The run's shape and its record ─────────────────────────────────────── */

enum { OP_PUT, OP_PIECES, OP_SHUTDOWN, OP_LOOKUP };

typedef struct {
    int     kind, fam, n;
    int     reason;          /* OP_PUT: KV_DISK_COLD or KV_DISK_EVICT */
    int     pieces;          /* OP_PIECES: gathered in this many pieces */
    int     abort_at;        /* OP_PIECES: aborted after this piece (-1: put) */
    int     have;            /* OP_LOOKUP: positions the caller holds */
    int64_t delay_ns;        /* before the op */
    int64_t piece_ns;        /* OP_PIECES: between pieces */
} Op;

typedef struct {
    int   idx, n_ops, at;    /* at: the op running (n_ops: done) */
    Op    ops[MAX_OPS];
    Cache cache;
} Client;

static KvStore    g_ks;
static xtc_app_t *g_app;
static char       g_base[512], g_dir[600];
static Client     g_cli[MAX_CLI];
static int        g_n_cli, g_kills, g_drain, g_faults, g_corrupt, g_tight, g_small_cap;
static int        g_full_cli;   /* clients at their mailbox cap (4), each beside a filler */
static xtc_pid_t  g_cli_pid[MAX_CLI];
static uint64_t   g_budget;
static const KvKey KEY0 = { 0, 0, 0, 0 };

/* libxtc's buggify, on unless DST_KV_BUGGIFY=0. Its
 * proc.mbox.spurious_full refuses ordinary sends at random, which is how
 * a full mailbox looks; since libxtc a3d44713 an xtc_svr_reply to a
 * waiting in-proc caller passes it, as a DOWN does (report 41), so the
 * store's timeout -1 calls (kvstore_fetch, held_prefix) are answered by a
 * live server or ended by its DOWN. Before, a lost reply parked the
 * caller for good (seed 0x8d12e6b77a2c2d1 on libxtc 39e010bb). */
static int g_buggify;

/* What the run saw, from its procs (one OS thread: the simulator's). */
static int  g_clients_done, g_started, g_in_write, g_attempts, g_max_put[FAMILIES];
static int  g_writing;   /* between davros.kvstore.write and .written */
static int  g_kills_hit, g_kills_in_write, g_hits, g_aborts, g_drain_ended;
static int  g_server_kills, g_server_kills_in_write;
static int  g_stopping;      /* the coordinator is stopping the app: no more kills */
static char g_s3[200];       /* the first S3 breach a lookup saw */

/* At quiescence (the coordinator's snapshot). */
static int       g_q_taken, g_q_pending, g_q_entries;
static long long g_q_puts, g_q_drops, g_q_inflight, g_q_reading, g_q_bytes;

/* Totals over the sweep, for the summary. */
static long long g_t_puts, g_t_drops, g_t_started, g_t_hits, g_t_aborts, g_t_kills;
static long long g_t_kills_in_write, g_t_corrupt, g_t_server_kills, g_t_server_kills_in_write;
static int       g_t_drain, g_t_faults, g_t_corrupt_runs, g_t_tight, g_t_small_cap, g_t_orphaned;
static int       g_t_forged, g_t_damaged, g_t_header_flips, g_t_f16, g_t_full_cli, g_t_queued_kill;

/* davros.kvstore.write: the writer starts a write (masked). A slow disk:
 * it parks a seeded 1 to 30 ms, which a chaos kill often lands in. */
static void on_write(const char *name, void *user) {
    (void)name; (void)user;
    g_started++;
    g_writing = 1;
    g_in_write = 1;
    (void)xtc_proc_sleep((int64_t)(1 + draw(30)) * MS);
    g_in_write = 0;
}

/* davros.kvstore.written: the write has ended and its server has been
 * told, or its file left for a successor (write_orphaned). The writer is
 * masked from .write to here, so a kill meanwhile lands after it. */
static void on_written(const char *name, void *user) {
    (void)name; (void)user;
    g_writing = 0;
}

/* davros.kv_disk.synced: a write's temp file is whole and not yet
 * renamed. In a torn/corrupt I/O run, a seeded one in four gets one bit
 * of its payload flipped on disk (the file's last byte is payload): a
 * corruption that only the chunk hashes can see, as the sim's own
 * corrupt reads seldom land on a payload read. S3 then requires that no
 * lookup returns it. */
/* Server deaths with writes pending: each such write lands, if it does,
 * after its server is gone, and no kv_disk_put_finish rescans for it; the
 * writer asks the next server to settle instead (row 3-81), and S5 and S6
 * must hold. g_forged counts the chaos proc's forged 'D' casts. */
static int g_orphaned, g_forged;
static int g_damaged;
static int g_header_flips;     /* model_key bits flipped before a rename (row 3-104) */
static int g_queued_at_kill;   /* server kills from outside with messages queued (row 3-83) */
static uint64_t dir_walk(int *n, int rm);
static char g_s5[200];       /* the first S5 breach while writes were pending */

/* davros.kv_disk.synced: in a torn/corrupt I/O run, once a write's temp
 * file is whole and before its rename, a seeded one in four writes gets
 * one bit of its payload flipped on disk (the file's last byte is
 * payload): a corruption only the chunk hashes can see, as the sim's own
 * corrupt reads seldom land on a payload read. S3 then requires that no
 * lookup returns it. Another one in four gets a bit of its header's
 * model_key flipped (byte 16, ^0x40: 0xd57d57 reads as 0xd57d17), which
 * only the header hash can see (row 3-100): without it the scan indexes
 * the file as another model's, never matches it and counts it, and S6
 * sees the index's entries disagree with the directory. Each write
 * takes one draw, as before the header flips: a run with none runs as it
 * did. */
static void on_synced(const char *name, void *user) {
    (void)name; (void)user;
    const uint64_t r = g_corrupt ? draw(4) : 4;
    if (r > 1) return;
    const int64_t at_payload = -1, at_model_key = 16;   /* KvDiskHeader.model_key's low byte */
    xtc_fs_dir_t *dir = NULL;
    if (xtc_fs_dir_open(g_dir, &dir) != XTC_OK) return;
    const char *e = NULL;
    char path[1200];
    path[0] = 0;
    while (xtc_fs_dir_next(dir, &e) == XTC_OK && e)
        if (strncmp(e, ".tmp-", 5) == 0) {   /* kv_disk.c's KV_DISK_TMP */
            snprintf(path, sizeof(path), "%s/%s", g_dir, e);
            break;
        }
    xtc_fs_dir_close(dir);
    int fd = -1;
    xtc_fs_stat_t st = XTC_FS_STAT_INIT;
    if (!path[0] || xtc_fs_stat(path, &st) != XTC_OK || st.bytes < 1 ||
        xtc_fs_open(path, XTC_FS_READ | XTC_FS_WRITE, &fd) != XTC_OK)
        return;
    unsigned char b = 0;
    size_t done = 0;
    const int64_t off = r == 0 ? (int64_t)st.bytes + at_payload : at_model_key;
    if (off < (int64_t)st.bytes && xtc_fs_pread(fd, &b, 1, off, &done) == XTC_OK && done == 1) {
        b ^= 0x40;
        if (xtc_fs_pwrite(fd, &b, 1, off, &done) == XTC_OK && done == 1) {
            if (r == 0) g_damaged++;
            else g_header_flips++;
        }
    }
    (void)xtc_fs_close(fd);
}

/* davros.kvstore.load: a lookup in the server, which sometimes takes a
 * while, so casts queue behind it. When the chaos proc has asked for a
 * server kill (g_kill_server), the server exits here, at the top of a
 * lookup before it touches the index, once its own mailbox and the
 * writer's are empty. For every other party that equals a kill at the
 * server's recv point (the lookup's caller sees the server's DOWN), and
 * it leaves nothing queued at a death: no 'P' or 'D' in the server's
 * mailbox, and no 'W' of the dead server's in the writer's, which a
 * writer kill would then drop. Nothing runs between the check and the
 * exit (the simulation runs one proc at a time). The kill from outside
 * (kill_server_now) is the other case: xtc_exit_pid lands at the target's
 * next delivery point, with whatever is queued, which the casts'
 * destructors give back (row 3-83). */
static int g_loads_in, g_lookups_out, g_kill_server;

/* Looks up name, waiting up to ns for it to be registered. xtc_reg_get
 * answers a simulated transient miss under buggify (reg.whereis.transient_miss),
 * so a check that reads its miss as "not there" decides on a lie: the
 * coordinator skipped the drain wait and read a put still in hand as a
 * leak (row 3-105). xtc_reg_whereis_wait looks up exactly. Returns 1 with
 * *pid set, or 0. Only the chaos proc's picks of a victim still use
 * xtc_reg_get: a miss there skips one action and decides nothing. */
static int whereis(const char *name, int64_t ns, xtc_pid_t *pid) {
    return xtc_reg_whereis_wait(xtc_app_registry(g_app), name, XTC_PID_NONE, ns, pid) == XTC_OK;
}

static int mailbox_empty(xtc_pid_t p) {
    xtc_mailbox_stats_t ms = XTC_MAILBOX_STATS_INIT;
    return xtc_proc_mailbox_stats(p, &ms) == XTC_OK && ms.depth + ms.saved == 0;
}

/* Also S5 while writes are pending (row 3-71), checked here because a
 * lookup runs on the server between messages, where its index is whole
 * (not mid-rescan, which parks in file I/O): the directory's files must
 * fit the budget, less the checkpoints a pending write replaces when it
 * lands, which stay readable until then (kv_disk.h, prepare). */
static void check_s5_pending(void) {
    if (g_s5[0] || g_ks.n_pending == 0) return;
    int n = 0;
    const uint64_t bytes = dir_walk(&n, 0);
    KvDiskStats ds;
    kv_disk_stats(g_ks.disk, &ds);
    if (bytes > g_budget + ds.replaced)
        snprintf(g_s5, sizeof(g_s5), "S5: %llu bytes over a budget of %llu with %d writes "
                 "pending (%d files; %llu of them to be replaced)", (unsigned long long)bytes,
                 (unsigned long long)g_budget, g_ks.n_pending, n,
                 (unsigned long long)ds.replaced);
}

static void on_load(const char *name, void *user) {
    (void)name; (void)user;
    g_loads_in++;
    check_s5_pending();
    if (draw(3) == 0) (void)xtc_proc_sleep((int64_t)(1 + draw(10)) * MS);
    if (!g_kill_server || g_stopping || !mailbox_empty(xtc_self())) return;
    xtc_pid_t w = XTC_PID_NONE;
    if (whereis(KVSTORE_WRITER, 0, &w) && !mailbox_empty(w))
        return;
    g_kill_server = 0;
    g_kills_hit++;
    g_server_kills++;
    g_kills_in_write += g_in_write;
    g_server_kills_in_write += g_in_write;
    g_orphaned += g_ks.n_pending > 0;
    fp_add(7, (uint64_t)g_kills_hit * 4 + 2 + (uint64_t)g_in_write);
    (void)xtc_exit_self(9);
}

/* A lookup of family f's first n tokens; S3 checks what came back. */
static void lookup(int f, int n, int have) {
    int toks[MAXSEQ];
    for (int p = 0; p < n; p++) toks[p] = token(f, p);
    KvFetch q = { KEY0, toks, n, have, n, NULL, have, -1, NULL, NULL };
    g_lookups_out++;
    kvstore_fetch(&g_ks, &q);
    fp_add(5, (uint64_t)q.m * 1000 + (uint64_t)(q.held + 1));
    if (q.kv) {
        g_hits++;
        if (!g_s3[0] && (q.m <= have || q.m > n || q.m > g_max_put[f] || !kv_matches(q.kv, f, q.m)))
            snprintf(g_s3, sizeof(g_s3),
                     "S3: a lookup of %d tokens (have %d) of family %d got %d positions, "
                     "%s (the longest put %d)", n, have, f, q.m,
                     q.m <= have || q.m > n || q.m > g_max_put[f] ? "out of range"
                                                                  : "not their KV",
                     g_max_put[f]);
    } else if (!g_s3[0] && q.m != have) {
        snprintf(g_s3, sizeof(g_s3), "S3: a miss reported %d positions for have %d", q.m, have);
    }
    free(q.kv);
}

/* A put of family f's first n tokens in pieces, as the batch core's
 * demote makes one: begin, gather a piece per step, then end, or abort
 * after piece abort_at (the demote's cancel). */
static void put_pieces(Client *c, const Op *o) {
    int toks[MAXSEQ];
    for (int p = 0; p < o->n; p++) toks[p] = token(o->fam, p);
    KvDiskCkpt *ck = NULL;
    const int rc = kvstore_put_begin(&g_ks, KEY0, toks, o->n, KV_DISK_EVICT, &ck);
    fp_add(3, (uint64_t)(rc + 2) * 2 + (ck != NULL));
    if (rc != 0 || !ck) return;
    cache_fill(&c->cache, o->fam, o->n);
    int at = 0;
    for (int k = 0; k < o->pieces; k++) {
        const int to = o->n * (k + 1) / o->pieces;
        if (g_f16) kv_fill(ck->kv, o->fam, at, to);
        else kvstore_put_gather(&g_ks, ck, &c->cache.s, at, to);
        at = to;
        if (k == o->abort_at) {
            kvstore_put_abort(&g_ks, ck);
            g_aborts++;
            return;
        }
        (void)xtc_proc_sleep(o->piece_ns);
    }
    fp_add(4, (uint64_t)(kvstore_put_end(&g_ks, ck, KEY0) + 2));
}

/* A whole put to a typed store: begin, fill, end (kvstore_put_state takes
 * F32 RunStates only), as the batch core's kvio_save does for a part. */
static int put_typed(int f, const int *toks, int n, int reason) {
    KvDiskCkpt *ck = NULL;
    if (kvstore_put_begin(&g_ks, KEY0, toks, n, reason, &ck) != 0) return -1;
    if (!ck) return 0;
    kv_fill(ck->kv, f, 0, n);
    return kvstore_put_end(&g_ks, ck, KEY0);
}

static void client_main(void *arg) {
    Client *c = (Client *)arg;
    for (int i = 0; i < c->n_ops; i++) {
        const Op *o = &c->ops[i];
        c->at = i;
        (void)xtc_proc_sleep(o->delay_ns);
        if (o->kind == OP_LOOKUP) {
            lookup(o->fam, o->n, o->have);
            continue;
        }
        g_attempts++;
        if (o->n > g_max_put[o->fam]) g_max_put[o->fam] = o->n;
        if (o->kind == OP_PIECES) {
            put_pieces(c, o);
            continue;
        }
        int toks[MAXSEQ];
        for (int p = 0; p < o->n; p++) toks[p] = token(o->fam, p);
        const int reason = o->kind == OP_SHUTDOWN ? KV_DISK_SHUTDOWN : o->reason;
        if (g_f16) {
            fp_add(2, (uint64_t)(put_typed(o->fam, toks, o->n, reason) + 2));
            continue;
        }
        cache_fill(&c->cache, o->fam, o->n);
        fp_add(2, (uint64_t)(kvstore_put_state(&g_ks, KEY0, &c->cache.s, toks, o->n, reason) + 2));
    }
    c->at = c->n_ops;
    g_clients_done++;
}

/* Keeps client i's 4-message mailbox full of junk until the clients are
 * done, so the store's replies to it meet a full mailbox (row 3-80: a
 * reply to a waiting in-proc caller must pass the cap, report 41). A
 * refused send is the point, not an error. The client never reads junk:
 * its only receives are the store's calls, which take their reply. */
static void filler_main(void *arg) {
    const int i = (int)(intptr_t)arg;
    static const char junk = 'j';
    while (g_clients_done < g_n_cli) {
        (void)xtc_send(g_cli_pid[i], &junk, 1);
        (void)xtc_proc_sleep(1 * MS);
    }
}

/* ── Chaos and the coordinator ──────────────────────────────────────────── */

/* Kills the store's procs at seeded times: the writer (often in a write:
 * the store must finish it, masked, and count it once) and, in a third
 * of the kills, the server (row 3-78: a restart must leave the in-flight
 * count to the puts still open, and a write the dead server handed out
 * ends with the writer's 'D' to a dead pid, freed with no release). The
 * server's kill is asked for here and done by the server itself at its
 * next lookup with nothing queued (on_load), or, in other turns, done
 * from here at once (xtc_exit_pid), with whatever 'P' and 'D' casts are
 * queued: each one's destructor must give its bytes back (row 3-83; S2).
 * Some turns instead cast the server a 'D' from this proc naming its
 * newest write, which the server must ignore (only its writer's word ends
 * a write).
 * NB: this builds kvstore.c's KvDoneMsg by hand, as test_kv_disk does. */
typedef struct { char kind; uint64_t seq; int ok; xtc_pid_t from; void *p; } ForgedDone;

static void forge_done(void) {
    xtc_pid_t s = XTC_PID_NONE;
    if (g_ks.n_pending == 0 || xtc_reg_get(xtc_app_registry(g_app), "kvstore", &s) != XTC_OK)
        return;
    const ForgedDone d = { 'D', g_ks.write_seq, 1, xtc_self(), NULL };
    if (xtc_svr_cast(s, &d, sizeof(d)) == XTC_OK) g_forged++;
}

/* A server kill from outside, whatever its mailbox holds (row 3-83). */
static void kill_server_now(int k) {
    xtc_pid_t s = XTC_PID_NONE;
    if (xtc_reg_get(xtc_app_registry(g_app), "kvstore", &s) != XTC_OK) return;
    xtc_mailbox_stats_t ms = XTC_MAILBOX_STATS_INIT;
    (void)xtc_proc_mailbox_stats(s, &ms);
    const int in_write = g_in_write;
    if (xtc_exit_pid(s, 9) != XTC_OK) return;
    g_kills_hit++;
    g_server_kills++;
    g_kills_in_write += in_write;
    g_server_kills_in_write += in_write;
    g_orphaned += g_ks.n_pending > 0;
    g_queued_at_kill += ms.depth + ms.saved > 0;
    fp_add(7, (uint64_t)k * 4 + 3);
}

static void chaos_main(void *arg) {
    (void)arg;
    for (int k = 0; k < g_kills && !g_stopping; k++) {
        (void)xtc_proc_sleep((int64_t)(5 + draw(120)) * MS);
        for (int i = 0; i < 40 && !g_in_write && draw(4) != 0; i++) (void)xtc_proc_sleep(1 * MS);
        if (g_stopping) return;
        const uint64_t what = draw(7);
        if (what < 2) {
            g_kill_server = 1;
            continue;
        }
        if (what == 6) {
            kill_server_now(k);
            continue;
        }
        if (what == 2) {
            forge_done();
            continue;
        }
        xtc_pid_t p = XTC_PID_NONE;
        if (xtc_reg_get(xtc_app_registry(g_app), KVSTORE_WRITER, &p) != XTC_OK) continue;
        const int in_write = g_in_write;
        if (xtc_exit_pid(p, 9) != XTC_OK) continue;
        g_kills_hit++;
        g_kills_in_write += in_write;
        fp_add(7, (uint64_t)k * 4 + (uint64_t)in_write);
    }
}

/* With every client done: in a quarter of the runs the app's drain (the
 * server stays for the writes, the writer for the server), else a wait
 * for the writes to settle; then the snapshot the invariants read, and
 * the app's stop. */
static void snapshot(void) {
    g_q_puts = atomic_load(&g_ks.puts);
    g_q_drops = atomic_load(&g_ks.put_drops);
    g_q_inflight = atomic_load(&g_ks.inflight);
    g_q_reading = atomic_load(&g_ks.reading);
    g_q_entries = atomic_load(&g_ks.entries);
    g_q_bytes = atomic_load(&g_ks.bytes);
    g_q_taken = 1;
}

/* The run is quiet when the server is up with nothing pending and nothing
 * in flight, and the writer holds no write: none queued, none started and
 * not ended. A write for a killed server is the writer's alone (its
 * successor started with no pending list and gave its bytes back), and
 * its file lands later, with an 'S' that has the successor rescan (row
 * 3-102: seed 0xea33f0ddc54b2ca4 snapshotted the index before that
 * rescan ended). */
static int server_settled(void) {
    xtc_pid_t s, w;
    return whereis("kvstore", 0, &s) && g_ks.n_pending == 0 &&
           atomic_load(&g_ks.inflight) == 0 && !g_writing &&
           (!whereis(KVSTORE_WRITER, 0, &w) || mailbox_empty(w));
}


static void coordinator_main(void *arg) {
    (void)arg;
    for (int i = 0; i < 20000 && g_clients_done < g_n_cli; i++) (void)xtc_proc_sleep(5 * MS);
    g_stopping = 1;
    if (g_drain) {
        xtc_pid_t s, w;
        /* Both are up unless a kill caught one between incarnations, which
         * the supervisor ends within its restart delay. */
        const int have_s = whereis("kvstore", 2000 * MS, &s);
        const int have_w = whereis(KVSTORE_WRITER, 2000 * MS, &w);
        uint64_t sref = 0;
        if (have_s) (void)xtc_monitor(s, &sref);
        if (have_w) (void)xtc_send(w, XTC_APP_SHUTDOWN_MSG, sizeof XTC_APP_SHUTDOWN_MSG);
        if (have_s) (void)xtc_send(s, XTC_APP_SHUTDOWN_MSG, sizeof XTC_APP_SHUTDOWN_MSG);
        /* No "engine" here: the server stops once its writes are done. */
        for (int i = 0; sref && i < 4000; i++) {
            void *m = NULL;
            size_t sz = 0;
            if (xtc_recv(&m, &sz, 5 * MS) != XTC_OK) continue;
            xtc_down_info_t di = XTC_DOWN_INFO_INIT;
            const int down = xtc_down_info(m, sz, &di) == XTC_OK && di.ref == sref;
            xtc_free(m);
            if (down) { g_drain_ended = 1; break; }
        }
        g_q_pending = g_ks.n_pending;
    } else {
        for (int i = 0; i < 4000 && !server_settled(); i++) (void)xtc_proc_sleep(5 * MS);
        /* A lookup the server takes after whatever it is handling: an 'S'
         * from the writer parks in its rescan's file I/O, and the index is
         * whole only once that returns. The tokens are no family's, so it
         * misses (held 0); a call refused for a full mailbox (buggify's
         * spurious_full) leaves held -1 and is sent again. */
        int toks[2] = { token(FAMILIES, 0), token(FAMILIES, 1) };
        KvFetch q = { KEY0, toks, 2, 0, 2, NULL, 0, -1, NULL, NULL };
        for (int i = 0; i < 400 && q.held < 0; i++) {
            if (i) (void)xtc_proc_sleep(5 * MS);
            kvstore_fetch(&g_ks, &q);
            free(q.kv);
        }
        g_q_pending = g_ks.n_pending;
    }
    snapshot();
    (void)xtc_app_stop(g_app);
}

/* ── The directory, outside the run ─────────────────────────────────────── */

/* Every file's bytes in g_dir (the budget counts every file, temp files
 * included); *n the checkpoints (.dvkv) among them. With rm, removes
 * them all and the directory. */
static uint64_t dir_walk(int *n, int rm) {
    uint64_t total = 0;
    *n = 0;
    xtc_fs_dir_t *d = NULL;
    if (xtc_fs_dir_open(g_dir, &d) != XTC_OK) return 0;
    const char *name = NULL;
    while (xtc_fs_dir_next(d, &name) == XTC_OK && name) {
        if (strcmp(name, ".") == 0 || strcmp(name, "..") == 0) continue;
        char p[1200];
        snprintf(p, sizeof(p), "%s/%s", g_dir, name);
        xtc_fs_stat_t st = XTC_FS_STAT_INIT;
        if (xtc_fs_stat(p, &st) != XTC_OK || st.is_dir) continue;
        total += st.bytes > 0 ? (uint64_t)st.bytes : 0;
        const size_t len = strlen(name);
        *n += len > 5 && strcmp(name + len - 5, ".dvkv") == 0;
        if (rm) (void)xtc_fs_unlink(p);
    }
    xtc_fs_dir_close(d);
    if (rm) (void)xtc_fs_rmdir(g_dir);
    return total;
}

/* One checkpoint's file of n positions (kv_disk.c's layout: a 128-byte
 * header, the tokens, a hash per chunk, the payload from a 64-byte
 * aligned offset), for sizing the budget. */
static uint64_t file_bytes(int n) {
    const uint64_t meta = 128 + (uint64_t)n * 4 + (uint64_t)((n + CHUNK - 1) / CHUNK) * 8;
    return (meta + 63) / 64 * 64 + (uint64_t)n * kv_disk_bytes_per_pos(&g_model);
}

/* ── One run ────────────────────────────────────────────────────────────── */

typedef struct { int ok; uint64_t fp; char why[220]; } RunResult;

/* Positions of a put or lookup: whole chunks mostly, sometimes not, up
 * to four chunks, so a family's checkpoints extend one another. */
static int draw_len(void) {
    const int chunks = 1 + (int)draw(4);
    return draw(4) == 0 ? chunks * CHUNK - (int)draw(CHUNK - 1) : chunks * CHUNK;
}

static void draw_ops(Client *c) {
    c->n_ops = 2 + (int)draw(MAX_OPS - 2);
    for (int i = 0; i < c->n_ops; i++) {
        Op *o = &c->ops[i];
        memset(o, 0, sizeof(*o));
        const uint64_t r = draw(20);
        o->kind = r < 7 ? OP_PUT : r < 12 ? OP_PIECES : r < 13 ? OP_SHUTDOWN : OP_LOOKUP;
        o->fam = (int)draw(FAMILIES);
        o->n = draw_len();
        o->reason = draw(2) ? KV_DISK_COLD : KV_DISK_EVICT;
        o->pieces = 1 + (int)draw(4);
        o->abort_at = draw(4) == 0 ? (int)draw((uint64_t)o->pieces) : -1;
        o->have = o->kind == OP_LOOKUP && draw(3) == 0 ? (int)draw((uint64_t)o->n) : 0;
        o->delay_ns = (int64_t)draw(40) * MS;
        o->piece_ns = (int64_t)(1 + draw(8)) * MS;
    }
}

/* The run's shape, from the APP stream after activation. */
static void draw_run(uint64_t seed) {
    g_n_cli = 3 + (int)draw(MAX_CLI - 2);
    g_kills = (int)draw(4);
    g_drain = draw(4) == 0;
    g_tight = (int)draw(2);
    g_small_cap = draw(4) == 0;
    g_faults = draw(3) == 0;
    /* Torn/corrupt I/O at 4% of ops, or 30% so that some payload reads
     * (one per load, behind several scan reads) come back flipped. */
    g_corrupt = draw(4) == 0 ? (draw(2) ? 40 : 300) : 0;
    g_f16 = draw(3) == 0;
    g_full_cli = draw(2) ? 1 + (int)draw((uint64_t)g_n_cli) : 0;
    const KvDiskModel m = { 0xD57D57ULL, L, H, HD, 1 << 30, KV_DISK_F32 };
    g_model = m;
    if (g_f16) kv_disk_model_kv_type(&g_model, KV_DISK_F16);
    g_budget = g_tight ? (uint64_t)(2 + draw(4)) * file_bytes(2 * CHUNK) : (uint64_t)1 << 30;
    for (int i = 0; i < g_n_cli; i++) {
        g_cli[i].idx = i;
        draw_ops(&g_cli[i]);
    }
    fp_add(1, seed);
}

/* The invariants over the run's record (S1-S6). Returns 1, or 0 with
 * why set. */
static int check(RunResult *res, int quiesced, int n_files, uint64_t dir_bytes) {
    char *w = res->why;
    const size_t cap = sizeof(res->why);
    if (!quiesced) { snprintf(w, cap, "run did not quiesce"); return 0; }
    if (g_clients_done != g_n_cli) {
        snprintf(w, cap, "liveness: %d of %d clients finished (a call never answered)",
                 g_clients_done, g_n_cli);
        return 0;
    }
    if (!g_q_taken) { snprintf(w, cap, "the coordinator took no snapshot"); return 0; }
    if (g_s3[0]) { snprintf(w, cap, "%s", g_s3); return 0; }
    if (g_s5[0]) { snprintf(w, cap, "%s", g_s5); return 0; }
    if (g_q_puts > g_started) {
        snprintf(w, cap, "S1: %lld writes counted for %d the writer started", g_q_puts, g_started);
        return 0;
    }
    if (g_q_puts + g_q_drops > g_attempts) {
        snprintf(w, cap, "S1: %lld writes + %lld drops for %d puts handed over", g_q_puts,
                 g_q_drops, g_attempts);
        return 0;
    }
    if (g_q_inflight != 0 || g_q_reading != 0) {
        snprintf(w, cap, "S2: %lld bytes in flight, %lld reading at quiescence (puts %lld, "
                 "drops %lld, aborts %d, kills %d)", g_q_inflight, g_q_reading, g_q_puts,
                 g_q_drops, g_aborts, g_kills_hit);
        return 0;
    }
    if (g_q_pending != 0) {
        snprintf(w, cap, "S4: %d writes still pending at quiescence (kills %d, %d in a write)",
                 g_q_pending, g_kills_hit, g_kills_in_write);
        return 0;
    }
    /* S5 at quiescence (while writes are pending: check_s5_pending). */
    if (dir_bytes > g_budget) {
        snprintf(w, cap, "S5: the directory holds %llu bytes over a budget of %llu (%d files)",
                 (unsigned long long)dir_bytes, (unsigned long long)g_budget, n_files);
        return 0;
    }
    if (!g_drain && (g_q_entries != n_files || (uint64_t)g_q_bytes != dir_bytes)) {
        snprintf(w, cap, "S6: the index says %d entries, %lld bytes; the directory has %d, %llu",
                 g_q_entries, g_q_bytes, n_files, (unsigned long long)dir_bytes);
        return 0;
    }
    return 1;
}

static void reset_run(uint64_t seed) {
    memset(g_cli, 0, sizeof(g_cli));
    memset(g_max_put, 0, sizeof(g_max_put));
    g_clients_done = g_started = g_in_write = g_attempts = 0;
    g_writing = 0;
    g_loads_in = g_lookups_out = 0;
    g_kill_server = g_orphaned = g_forged = g_damaged = g_header_flips = 0;
    g_queued_at_kill = 0;
    g_kills_hit = g_kills_in_write = g_hits = g_aborts = g_drain_ended = 0;
    g_server_kills = g_server_kills_in_write = 0;
    g_q_taken = g_q_pending = g_q_entries = 0;
    g_q_puts = g_q_drops = g_q_inflight = g_q_reading = g_q_bytes = 0;
    g_stopping = 0;
    g_s3[0] = 0;
    g_s5[0] = 0;
    g_fp = seed;
}

/* The app as http_server.c builds it for the store: the server and its
 * writer, TRANSIENT static children, beside the clients, the chaos proc
 * and the coordinator. Returns xtc_sim_exec_run's code, or -1 when the
 * app did not start. */
static int run_app(uint64_t seed) {
    xtc_app_opts_t ao = XTC_APP_OPTS_INIT;
    xtc_sup_opts_t so = XTC_SUP_OPTS_INIT;
    ao.n_loops = N_LOOPS;
    ao.no_tuning_check = 1;
    so.max_restarts = 100;
    so.period_ns = 60LL * 1000 * MS;
    ao.sup = &so;
    if (xtc_app_create(&ao, &g_app) != XTC_OK) return -1;
    kvstore_prepare(&g_ks, xtc_app_registry(g_app));
    xtc_child_spec_t kids[2] = { XTC_CHILD_SPEC_INIT, XTC_CHILD_SPEC_INIT };
    kids[0].name = kids[0].reg_name = "kvstore";
    kids[0].fn = xtc_svr_child_main;
    kids[0].arg = &g_ks.child;
    kids[0].policy = XTC_RESTART_TRANSIENT;
    kids[1].name = kids[1].reg_name = KVSTORE_WRITER;
    kids[1].fn = kvstore_writer_main;
    kids[1].arg = &g_ks;
    kids[1].policy = XTC_RESTART_TRANSIENT;
    if (xtc_app_start(g_app, kids, 2) != XTC_OK) {
        xtc_app_destroy(g_app);
        g_app = NULL;
        return -1;
    }
    xtc_exec_t *ex = xtc_app_exec(g_app);
    for (int i = 0; i < g_n_cli; i++) {
        xtc_proc_opts_t po = XTC_PROC_OPTS_INIT;
        po.mailbox_cap = i < g_full_cli ? 4 : 0;
        g_cli_pid[i] = XTC_PID_NONE;
        (void)xtc_proc_spawn(xtc_exec_loop(ex, 1 + i % 2), client_main, &g_cli[i], &po,
                             &g_cli_pid[i]);
        if (i < g_full_cli)
            (void)xtc_proc_spawn(xtc_exec_loop(ex, 2 - i % 2), filler_main, (void *)(intptr_t)i,
                                 NULL, NULL);
    }
    (void)xtc_proc_spawn(xtc_app_loop(g_app), chaos_main, NULL, NULL, NULL);
    (void)xtc_proc_spawn(xtc_app_loop(g_app), coordinator_main, NULL, NULL, NULL);
    const int rc = xtc_sim_exec_run(ex, seed, 20000000);
    fp_add(11, xtc_sim_state_hash(ex));
    xtc_app_destroy(g_app);
    g_app = NULL;
    return rc;
}

static RunResult run_one(uint64_t seed) {
    RunResult res;
    memset(&res, 0, sizeof(res));
    reset_run(seed);
    (void)xtc_fs_mkdir(g_base);
    snprintf(g_dir, sizeof(g_dir), "%s/run", g_base);
    int left = 0;
    (void)dir_walk(&left, 1);   /* what a run that aborted (ASan) left: every seed starts empty */
    xtc_sim_activate(seed);
    if (g_buggify) xtc_sim_buggify_enable(500);
    draw_run(seed);
    if (g_faults) xtc_sim_io_faults_enable(0, 2 * MS, 20);
    if (g_corrupt) xtc_sim_io_corrupt_enable((unsigned)g_corrupt);
    (void)kvstore_init(&g_ks, g_dir, g_budget, &g_model, 1);
    if (g_small_cap) g_ks.inflight_cap = (uint64_t)3 * CHUNK * kv_disk_bytes_per_pos(&g_model);
    (void)xtc_inject_attach("davros.kvstore.write", on_write, NULL);
    (void)xtc_inject_attach("davros.kvstore.written", on_written, NULL);
    (void)xtc_inject_attach("davros.kvstore.load", on_load, NULL);
    (void)xtc_inject_attach("davros.kv_disk.synced", on_synced, NULL);
    const int rc = run_app(seed);
    (void)xtc_inject_detach("davros.kvstore.write");
    (void)xtc_inject_detach("davros.kvstore.written");
    (void)xtc_inject_detach("davros.kvstore.load");
    (void)xtc_inject_detach("davros.kv_disk.synced");
    if (g_corrupt) xtc_sim_io_corrupt_disable();
    if (g_faults) xtc_sim_io_faults_disable();
    for (int i = 0; getenv("DST_KV_VERBOSE") && i < xtc_sim_buggify_reached_count(); i++) {
        char name[64];
        int on = 0;
        if (xtc_sim_buggify_site(i, name, sizeof(name), &on) == XTC_OK && on)
            printf("  buggify site taken: %s\n", name);
    }
    if (g_buggify) xtc_sim_buggify_disable();
    xtc_sim_deactivate();
    int n_files = 0;
    const uint64_t dir_bytes = dir_walk(&n_files, 0);
    res.ok = rc != -1 && check(&res, rc == XTC_OK, n_files, dir_bytes);
    if (rc == -1) snprintf(res.why, sizeof(res.why), "the app did not start");
    if (!res.ok && getenv("DST_KV_VERBOSE"))
        printf("  run: clients %d/%d, attempts %d, started %d, puts %lld, drops %lld, pending %d, "
               "kills %d, drain %d (ended %d), faults %d, corrupt %d, tight %d, cap %d\n",
               g_clients_done, g_n_cli, g_attempts, g_started, g_q_puts, g_q_drops, g_q_pending,
               g_kills_hit, g_drain, g_drain_ended, g_faults, g_corrupt, g_tight, g_small_cap);
    if (!res.ok && getenv("DST_KV_VERBOSE"))
        printf("  lookups asked %d, handled by the server %d\n", g_lookups_out, g_loads_in);
    for (int i = 0; !res.ok && getenv("DST_KV_VERBOSE") && i < g_n_cli; i++)
        if (g_cli[i].at < g_cli[i].n_ops)
            printf("  client %d stuck in op %d of %d (kind %d, n %d)\n", i, g_cli[i].at,
                   g_cli[i].n_ops, g_cli[i].ops[g_cli[i].at].kind, g_cli[i].ops[g_cli[i].at].n);
    res.fp = g_fp;
    kvstore_fini(&g_ks);
    (void)dir_walk(&n_files, 1);
    g_t_puts += g_q_puts;
    g_t_drops += g_q_drops;
    g_t_started += g_started;
    g_t_hits += g_hits;
    g_t_aborts += g_aborts;
    g_t_kills += g_kills_hit;
    g_t_kills_in_write += g_kills_in_write;
    g_t_server_kills += g_server_kills;
    g_t_server_kills_in_write += g_server_kills_in_write;
    g_t_corrupt += atomic_load(&g_ks.corrupt);
    g_t_drain += g_drain;
    g_t_faults += g_faults;
    g_t_corrupt_runs += g_corrupt > 0;
    g_t_tight += g_tight;
    g_t_small_cap += g_small_cap;
    g_t_f16 += g_f16;
    g_t_orphaned += g_orphaned > 0;
    g_t_forged += g_forged;
    g_t_damaged += g_damaged;
    g_t_header_flips += g_header_flips;
    g_t_full_cli += g_full_cli > 0;
    g_t_queued_kill += g_queued_at_kill;
    return res;
}

int main(int argc, char **argv) {
    const int n = argc > 1 ? atoi(argv[1]) : 200;
    const uint64_t base = argc > 2 ? strtoull(argv[2], NULL, 0) : 0xDA75C0ULL;
    const char *dir = getenv("DST_KV_DIR");
    snprintf(g_base, sizeof(g_base), "%s", dir && *dir ? dir : "build-dst/kvstore-dir");
    const char *bug = getenv("DST_KV_BUGGIFY");
    g_buggify = !(bug && strcmp(bug, "0") == 0);
    setvbuf(stdout, NULL, _IONBF, 0);
    /* Seeds that once failed, run first with libxtc's buggify on, so the
     * schedule that found each bug is in every sweep. 0x93517228625d4d47:
     * the drain's stop marker refused by a full mailbox stopped the server
     * with a write pending (row 3-99). 0xea33f0ddc54b2ca4: the run was
     * called quiet with a killed server's write still in the writer, and
     * its file landed after the snapshot (row 3-102). 0x99c0099aa6d6fdc8,
     * 0xbd04c34881f8320c and 0xadd5d62b210ee7: a simulated registry miss
     * had the coordinator skip the drain wait and read a put still in hand
     * as bytes in flight (row 3-105). 0x344b9addb2edba00: a server killed
     * inside its init's directory scan lost the index it was building,
     * which LSan reports at exit (row 3-116). 0xe6d5c63add66b1da: the
     * chaos proc's forged 'D' names the write the writer is in, and
     * planted bug 16 takes it and frees the record under the writer
     * (ASan); 11 of the default 200 seeds do that, none of the first 50
     * (row 1-60). */
    static const uint64_t pinned[] = { 0x93517228625d4d47ULL, 0xea33f0ddc54b2ca4ULL,
                                       0x99c0099aa6d6fdc8ULL, 0xbd04c34881f8320cULL,
                                       0xadd5d62b210ee7ULL, 0x344b9addb2edba00ULL,
                                       0xe6d5c63add66b1daULL };
    for (size_t i = 0; argc <= 2 && i < sizeof(pinned) / sizeof(pinned[0]); i++) {
        const int was = g_buggify;
        g_buggify = 1;
        RunResult p = run_one(pinned[i]);
        g_buggify = was;
        if (!p.ok) {
            printf("FAIL seed 0x%llx (pinned, buggify on): %s\n  replay: kvstore_bug0 1 0x%llx\n",
                   (unsigned long long)pinned[i], p.why, (unsigned long long)pinned[i]);
            return 1;
        }
    }
    printf("=== kvstore under deterministic simulation: %d seeds from 0x%llx, buggify %s ===\n",
           n, (unsigned long long)base, g_buggify ? "on" : "off (DST_KV_BUGGIFY=0)");
    int distinct = 0;
    uint64_t last = 0;
    for (int i = 0; i < n; i++) {
        const uint64_t seed = base + (uint64_t)i * 0x9E3779B97F4A7C15ULL;
        RunResult a = run_one(seed);
        if (!a.ok) {
            printf("FAIL seed 0x%llx: %s\n  replay: kvstore_bug0 1 0x%llx\n",
                   (unsigned long long)seed, a.why, (unsigned long long)seed);
            return 1;
        }
        if (i < 5 || i % 50 == 0) {   /* replay check on a sample */
            RunResult b = run_one(seed);
            if (!b.ok) {
                printf("FAIL seed 0x%llx: %s (on its replay)\n  replay: kvstore_bug0 1 0x%llx\n",
                       (unsigned long long)seed, b.why, (unsigned long long)seed);
                return 1;
            }
            if (b.fp != a.fp) {
                printf("FAIL seed 0x%llx: replay differs (fingerprint %llx vs %llx)\n",
                       (unsigned long long)seed, (unsigned long long)a.fp,
                       (unsigned long long)b.fp);
                return 1;
            }
        }
        distinct += a.fp != last;
        last = a.fp;
    }
    printf("=== %d seeds passed (S1-S6 hold, replays identical), %d distinct schedules ===\n", n,
           distinct);
    printf("  puts handed over and written: %lld written, %lld dropped, %lld writes started, "
           "%lld aborted in pieces\n", g_t_puts, g_t_drops, g_t_started, g_t_aborts);
    printf("  lookups that loaded: %lld; files dropped as corrupt: %lld\n", g_t_hits, g_t_corrupt);
    printf("  kills: %lld (%lld in a write); of them the server's: %lld (%lld in a write, "
           "so its 'D' crosses the restart)\n", g_t_kills, g_t_kills_in_write, g_t_server_kills,
           g_t_server_kills_in_write);
    printf("  runs: %d drained, %d with I/O faults, %d with torn/corrupt I/O, %d tight budget, "
           "%d small in-flight cap\n", g_t_drain, g_t_faults, g_t_corrupt_runs, g_t_tight,
           g_t_small_cap);
    printf("  runs where a server died with writes pending (they land after it, row 3-81): "
           "%d\n", g_t_orphaned);
    printf("  forged 'D' casts (not from the writer, naming a pending write): %d\n", g_t_forged);
    printf("  payloads damaged on disk before their rename: %d\n", g_t_damaged);
    printf("  model_key bits flipped on disk before their rename: %d\n", g_t_header_flips);
    printf("  runs with an F16 store (a device part's): %d\n", g_t_f16);
    printf("  runs with clients at their mailbox cap beside a filler (row 3-80): %d\n",
           g_t_full_cli);
    printf("  server kills from outside with its mailbox not empty (row 3-83): %d\n",
           g_t_queued_kill);
    return 0;
}
