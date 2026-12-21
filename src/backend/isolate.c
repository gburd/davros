/*
 * backend/isolate.c: --isolate-engine. See backend/isolate.h.
 *
 * Protocol. Every request is one xproc frame from the parent to the child
 * (xtc_xproc_send, from the calling thread: it polls off a fiber), and
 * every reply one frame back (xtc_xproc_parent_send) to the relay proc,
 * which hands it to the caller waiting on an xtc_notify. One request is in
 * flight at a time (a mutex), so the reply needs no id beyond a sequence
 * number that tells a stale reply (from a child that died) from the
 * current one. A step is the exception: its ISO_BEGIN is sent without
 * waiting, and the relay hands its reply to the part and makes the part's
 * step fence (a pipe in the parent) readable, so the engine's device
 * thread is free while the device runs (2-19). A frame starts with IsoHdr;
 * strings and small arrays follow it. A step's rows and outputs go
 * through the part's shared mapping:
 *
 *   [in]  tokens [max_rows] int, x [max_rows][dim] float, pos, slot
 *         [max_rows] int, want [max_rows] byte
 *   [out] the larger of [max_rows][vocab] and [max_rows][dim] floats, and
 *         same_kernel_rows for 0 .. max_rows (written once, at create)
 *
 * Only the ops that set up or run a step cross: the device's name, memory
 * and driver, a part's memory and attention, and the busy time are kept
 * in the parent (cached at open and create, measured around each step),
 * because /metrics reads them on a server fiber, which must not wait for
 * a step in the child.
 *
 * Parts and devices are handles the parent picks (small integers). After
 * the child dies, a handle names nothing: the relay that starts the next
 * child re-opens every device and re-creates every part from the requests
 * it recorded (DvDevice, DvPart here), so the engine's pointers stay valid and
 * the next step runs on the new child with empty KV. The engine restarts
 * (the relay kills it), which empties its slots to match.
 */
/* memfd_create (the step buffers) is declared by glibc only under
 * _GNU_SOURCE, which must come before the first system header. */
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include "backend/isolate.h"

#include "core/gguf_loader.h"
#include "core/hardware_profile.h"
#include "core/config.h"
#include "math/simd_dispatch.h"
#include "transformer/attn_tiled.h"
#include "core/log.h"
#include "core/moe_weights.h"
#include "core/src_tensor.h"
#include "backend/cpu_backend.h"
#include "kv_cache/kv_strategy.h"
#include "threading/thread_pool.h"
#include "runtime/xtc_rt.h"

#include <xtc.h>
#include <xtc_accel.h>
#include <xtc_app.h>
#include <xtc_inject.h>
#include <xtc_loop.h>
#include <xtc_orc.h>
#include <xtc_proc.h>
#include <xtc_sync.h>
#include <xtc_xproc.h>

#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
/* _GNU_SOURCE (above) lets glibc 2.43 define strchr as a C23 _Generic
 * macro, which clang -std=c99 -Wpedantic reports as a C11 extension; the
 * plain function is what this file means (as in http_server.c). */
#undef strchr

#if !defined(_WIN32)
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#define ISO_ENTRY      "davros-isolate"
#define ISO_STOP_MSG   'S'   /* dv_isolate_stop -> the relay: destroy the child and return */
#define ISO_MAX_DEVS   4
#define ISO_MAX_PARTS  8
#define ISO_NAME_MAX   64
#define ISO_ERR_MAX    256
#define ISO_LIST_MAX   4096
/* A reply this late means the child is wedged outside a step (a step has
 * --step-timeout and the hang watchdog): the caller fails the request. */
#define ISO_SETUP_WAIT_NS (600LL * 1000 * 1000 * 1000)
/* The start-up wait: the child loads the model (seconds for gigabytes). */
#define ISO_START_WAIT_NS (600LL * 1000 * 1000 * 1000)
/* A step's reply waits --step-timeout plus this. The hang watchdog acts
 * at --step-timeout (it kills the child, and the death ends the wait), so
 * the bound only ends a wait the kill did not: the step then fails and
 * the child is killed again. */
#define ISO_STEP_SLACK_NS (5LL * 1000 * 1000 * 1000)
/* A child that outlives SIGKILL this long is in a driver's uninterruptible
 * sleep (a GPU process's teardown after SIGKILL takes a second or two), and
 * the device is lost. */
#define ISO_KILL_WAIT_NS (10LL * 1000 * 1000 * 1000)

enum {
    ISO_HELLO = 1,   /* child -> parent: model loaded (or why not) */
    ISO_LIST, ISO_OPEN, ISO_CLOSE, ISO_SUPPORTED, ISO_PART_CREATE, ISO_PART_FREE,
    ISO_KV_BYTES, ISO_BEGIN, ISO_SET_ATTN, ISO_FIXED_BYTES,
};

/* One frame's header. Requests and replies share it: a reply echoes op
 * and seq and carries the result in rc and val. */
typedef struct {
    uint32_t op;
    uint32_t seq;
    int32_t  handle;   /* device or part */
    int32_t  rc;       /* reply: 0, or -1 with the reason in the trailing text */
    int64_t  val[8];   /* arguments and results, by op */
} IsoHdr;

#if !defined(_WIN32)

/* ── The model (child) ───────────────────────────────────────────────── */

/* What the parent sends at spawn: the model, the module, and the Config
 * fields the parent set after loading. */
typedef struct {
    char    model_path[1024];
    char    module[ISO_NAME_MAX];
    int32_t threads;              /* the CPU backend's pool (tests) */
    /* The process-wide kernel choices the parent's main() made, which the
     * CPU forward pass and the modules' host-side code read. simd: the
     * TN_FORCE_BACKEND value main() used (dv_isolate_start's caller). */
    char    simd[32];
    int32_t attn_kernel, attn_tile, attn_par_min, head_dim;
    int32_t classifier_fmt;       /* the parent's TnHardwareProfile choice: */
    int32_t classifier_explicit;  /* the loader keeps or widens the head by it */
    int32_t kv_type;              /* --kv-type: the modules read it (DvHost.kv_type) */
    /* The parent's Config as loaded, to check the child's load gives the
     * same model (a different file at the path between the two loads). */
    int32_t dim, n_layers, vocab_size;
    int32_t gen;                  /* 0 for the first child, then each restart's number */
} IsoSpawn;

/* The model as the child holds it: the parts' weights point into it. */
typedef struct {
    SrcModel          *src;
    GGUFHeader         hdr;
    GGUFWeightStore   *store;
    Config             cfg;
    MoEConfig          mc;
    TransformerWeights w;
} IsoModel;

/* Loads the GGUF (or Hugging Face directory) the way load_gguf_model
 * does, without its run state: the child needs only the weights. */
/* The child's process-wide set-up, as the parent's main() did it: the
 * SIMD backend the parent runs (by name, as TN_FORCE_BACKEND), the
 * hardware profile and its classifier choice, the attention kernel, and
 * --kv-type, which a module's part_create and kv_bytes_per_pos read
 * (Vulkan's 8-bit KV), so the parent's context sizing (the proxy asks the
 * child) and the parts the child builds use the KV the flag asked for.
 * The other KV options (--ctx-size, --kv-ram-fraction, --kv-offload)
 * govern the parent's own memory. */
static void iso_process_init(const IsoSpawn *sp) {
    KVStrategyOptions kv;
    memset(&kv, 0, sizeof(kv));
    kv.kv_type = sp->kv_type;
    kv_strategy_set_options(&kv);
    if (sp->simd[0]) setenv("TN_FORCE_BACKEND", sp->simd, 1);
    (void)tn_simd_init();
    unsetenv("TN_FORCE_BACKEND");
    (void)tn_hardware_profile_init();
    if (sp->classifier_explicit)
        tn_hardware_profile_set_classifier((TnClassifierFormat)sp->classifier_fmt);
    attn_kernel_configure((AttnKernel)sp->attn_kernel, sp->attn_tile, sp->head_dim);
    attn_parallel_min_ctx_set(sp->attn_par_min);
}

static int iso_model_load(IsoModel *m, const IsoSpawn *sp, char *err, size_t cap) {
    memset(m, 0, sizeof(*m));
    moe_config_init_dense(&m->mc);
    if (src_model_open(&m->src, sp->model_path) != TN_OK) {
        snprintf(err, cap, "cannot open the model file the server loaded");
        return -1;
    }
    src_model_take_header(m->src, &m->hdr);
    if (config_from_gguf(&m->cfg, &m->hdr) != TN_OK ||
        moe_config_from_gguf(&m->mc, &m->hdr) != TN_OK) {
        snprintf(err, cap, "cannot read the model's configuration");
        return -1;
    }
    /* The Q8_0 16-row form is for the CPU forward pass: a GPU module's
     * upload turns it back into rows, so the child of a GPU module keeps
     * the file's pages (shared with the parent's) instead of an anonymous
     * copy. The CPU module (--device cpu-isolated) runs it. */
    weights_gguf_set_r16_defer(strcmp(sp->module, "cpu") != 0);
    const int loaded = weights_alloc_pointers(&m->w, &m->cfg) == TN_OK &&
                       (!m->mc.is_moe || moe_weights_alloc(&m->w, &m->cfg, &m->mc) == TN_OK) &&
                       weights_from_gguf(&m->w, &m->cfg, &m->hdr, &m->store) == TN_OK;
    weights_gguf_set_r16_defer(0);
    if (!loaded) {
        snprintf(err, cap, "cannot load the model's weights");
        return -1;
    }
    if (m->cfg.dim != sp->dim || m->cfg.n_layers != sp->n_layers ||
        m->cfg.vocab_size != sp->vocab_size) {
        snprintf(err, cap, "the model file changed since the server loaded it");
        return -1;
    }
    return 0;
}

/* ── Shared step buffers ─────────────────────────────────────────────── */

typedef struct {
    void   *base;
    size_t  bytes;
    /* views into base */
    int           *tokens, *pos, *slot;
    int           *same_rows;   /* [max_rows + 1]: same_kernel_rows(rows), by the child at create */
    float         *x, *out;
    unsigned char *want;
} IsoShm;

/* Lays out a part's step buffers in shm->base (see the header comment). */
static size_t iso_shm_layout(IsoShm *s, int max_rows, int dim, int vocab) {
    size_t rows = (size_t)max_rows, off = 0;
    size_t out_floats = rows * (size_t)(vocab > dim ? vocab : dim);
    char *b = (char *)s->base;
#define ISO_TAKE(field, type, n) do { \
        off = (off + 63) & ~(size_t)63; \
        if (b) s->field = (type *)(void *)(b + off); \
        off += (size_t)(n) * sizeof(type); \
    } while (0)
    ISO_TAKE(tokens, int, rows);
    ISO_TAKE(pos, int, rows);
    ISO_TAKE(slot, int, rows);
    ISO_TAKE(want, unsigned char, rows);
    ISO_TAKE(same_rows, int, rows + 1);
    ISO_TAKE(x, float, rows * (size_t)dim);
    ISO_TAKE(out, float, out_floats);
#undef ISO_TAKE
    return off;
}

/* A shared-memory object both processes map, with no name: its fd goes to
 * the child with the part's create request (xtc_xproc_send_fd, libxtc
 * 2.5), so nothing is ever left in /dev/shm, whichever way the server
 * dies. Linux: a memfd; FreeBSD: SHM_ANON; elsewhere a POSIX object
 * unlinked the moment it is made. The next child gets a new object
 * (iso_shm_renew). */

/* A new object of `bytes`: its fd (close-on-exec), or -1. */
static int iso_shm_fd_new(size_t bytes) {
#if defined(__linux__)
    int fd = memfd_create("davros-iso", MFD_CLOEXEC);
#elif defined(__FreeBSD__)
    int fd = shm_open(SHM_ANON, O_RDWR | O_CLOEXEC, 0600);
#else
    static atomic_int seq;
    char name[64];
    snprintf(name, sizeof(name), "/davros-iso-%ld-%d", (long)getpid(), atomic_fetch_add(&seq, 1));
    int fd = shm_open(name, O_RDWR | O_CREAT | O_EXCL, 0600);
    if (fd >= 0) (void)shm_unlink(name);
    if (fd >= 0) (void)fcntl(fd, F_SETFD, FD_CLOEXEC);
#endif
    if (fd < 0) return -1;
    if (ftruncate(fd, (off_t)bytes) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

/* Maps a new object of `bytes` into s. Returns its fd, for the child's
 * create request (the caller closes it once sent), or -1. */
static int iso_shm_create(IsoShm *s, size_t bytes) {
    int fd = iso_shm_fd_new(bytes);
    if (fd < 0) return -1;
    void *p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) {
        close(fd);
        return -1;
    }
    s->base = p;
    s->bytes = bytes;
    return fd;
}

/* For the next child: a new object holding what s's old one held, mapped
 * where the old one was (MAP_FIXED swaps the pages in one step), so every
 * view into s->base stays valid and reads the same. The copy matters for
 * the output: the batch core may still be reading the last step's logits
 * when a restart gets here; and for the inputs a step wrote just before
 * the death, which the new child then runs. Returns the new object's fd
 * (the caller closes it once sent), or -1. NB: hold g_iso.shm_mu, which
 * px_begin holds while it writes the inputs. */
static int iso_shm_renew(IsoShm *s) {
    int fd = iso_shm_fd_new(s->bytes);
    if (fd < 0) return -1;
    void *tmp = mmap(NULL, s->bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (tmp == MAP_FAILED) {
        close(fd);
        return -1;
    }
    memcpy(tmp, s->base, s->bytes);
    munmap(tmp, s->bytes);
    void *p = mmap(s->base, s->bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd, 0);
    if (p == MAP_FAILED) {
        /* The same fd mapped a moment ago; if it fails now, what is left
         * at s->base is unknown, and the batch core reads it. */
        DLOG_ERROR("[isolate] cannot map the step buffers again: exiting");
        davros_log_flush();
        _exit(70);
    }
    return fd;
}

/* The child's side: maps the object the create request carried. */
static int iso_shm_attach(IsoShm *s, int fd, size_t bytes) {
    if (fd < 0) return -1;
    void *p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) return -1;
    s->base = p;
    s->bytes = bytes;
    return 0;
}

static void iso_shm_free(IsoShm *s) {
    if (s->base) munmap(s->base, s->bytes);
    memset(s, 0, sizeof(*s));
}

/* Removes the objects a server of an earlier davros (which named them
 * until the child had mapped them) left behind when it was killed between
 * a create and its child's open: /davros-iso-<pid>-<n> whose pid is gone.
 * Only where shared memory is a directory (Linux /dev/shm). */
static void iso_shm_sweep(void) {
    DIR *dir = opendir("/dev/shm");
    if (!dir) return;
    int removed = 0;
    struct dirent *e;
    while ((e = readdir(dir)) != NULL) {
        long pid = 0;
        int k = 0;
        char extra;
        if (sscanf(e->d_name, "davros-iso-%ld-%d%c", &pid, &k, &extra) != 2 || pid <= 0) continue;
        if (pid == (long)getpid() || kill((pid_t)pid, 0) == 0 || errno != ESRCH) continue;
        char name[300];
        snprintf(name, sizeof(name), "/%s", e->d_name);
        if (shm_unlink(name) == 0) removed++;
    }
    closedir(dir);
    if (removed)
        DLOG_INFO("[isolate] removed {} shared step buffer{} a stopped server left in /dev/shm",
                  removed, removed == 1 ? "" : "s");
}

/* ── Frames ──────────────────────────────────────────────────────────── */

/* A frame: the header, then `n` bytes of payload (a string, or a small
 * struct). Into buf, which holds cap bytes. Returns the frame's length. */
static size_t iso_frame(char *buf, size_t cap, const IsoHdr *h, const void *payload, size_t n) {
    if (sizeof(*h) + n > cap) n = cap - sizeof(*h);
    memcpy(buf, h, sizeof(*h));
    if (n) memcpy(buf + sizeof(*h), payload, n);
    return sizeof(*h) + n;
}

/* The NUL-terminated text after a reply's header, or "". */
static const char *iso_text(const void *msg, size_t n, char *out, size_t cap) {
    size_t t = n > sizeof(IsoHdr) ? n - sizeof(IsoHdr) : 0;
    if (t >= cap) t = cap - 1;
    if (t) memcpy(out, (const char *)msg + sizeof(IsoHdr), t);
    out[t] = '\0';
    return out;
}

/* A part's create request: the spec (minus the MoEConfig pointer, which
 * the child has from its own load), and the shared mapping's size (its fd
 * travels with the request). */
typedef struct {
    int32_t l0, l1, n_slots, max_seq, max_rows, has_mc;
    /* The parent's Config at create: device_setup may change them. */
    int32_t seq_len, rope_layout;
    int64_t shm_bytes;
    int32_t attention;   /* DvPartSpec.attention */
} IsoPartReq;

/* ── The child ───────────────────────────────────────────────────────── */

/* The child runs every model and device call on one plain OS thread with
 * an OS stack (the drivers' and the forward pass's code expects one, and
 * a fiber's stack is small), and its root fiber only moves frames: it
 * hands each request to the thread, parks until the thread has written the
 * reply, and sends it. */
typedef struct {
    const DvBackendOps *ops;
    IsoModel            model;
    IsoSpawn            spawn;
    ThreadPool         *pool;              /* the CPU backend's (tests), else NULL */
    DvDevice           *dev[ISO_MAX_DEVS];
    DvPart             *part[ISO_MAX_PARTS];
    /* Each part's Config (the model's, with the parent's seq_len and
     * rope_layout): a module keeps the pointer part_create gets (the CUDA
     * and Vulkan models read it at every step), so it lives as the part. */
    Config              part_cfg[ISO_MAX_PARTS];
    IsoShm              shm[ISO_MAX_PARTS];
    int                 max_rows[ISO_MAX_PARTS];
    /* root -> thread: a request; thread -> root: its reply. */
    xtc_notify_t       *go, *done;
    const void         *req;               /* the request, while the thread has it */
    size_t              req_n;
    int                 req_fd;            /* the fd it carried (-1: none); the thread owns it */
    char                reply[sizeof(IsoHdr) + ISO_LIST_MAX];
    size_t              reply_n;
} IsoChild;

/* Writes a reply (the request's op and seq, rc, vals, optional text) for
 * the root to send. */
static void child_reply(IsoChild *c, const IsoHdr *req, int rc, const int64_t *val, int n_val,
                        const char *text) {
    IsoHdr h;
    memset(&h, 0, sizeof(h));
    h.op = req->op;
    h.seq = req->seq;
    h.handle = req->handle;
    h.rc = rc;
    for (int i = 0; i < n_val && i < 8; i++) h.val[i] = val[i];
    c->reply_n = iso_frame(c->reply, sizeof(c->reply), &h, text, text ? strlen(text) : 0);
}

/* DAVROS_TEST_FAULT=child-abort | child-segv | child-hang: the step of a
 * marked request (the parent sets val[7] = 1 on it) aborts, faults on a
 * bad store, or sleeps forever, in the child, right before the module's
 * begin. child-drop: the child runs the step and never sends its reply.
 * child-stuck: the step hangs, and the kill the hang watchdog asks for is
 * not sent, as if the process were in a driver's uninterruptible sleep,
 * which SIGKILL does not end. child-bad-rows: the step's reply claims one
 * output row more than the step has. For tests/e2e_isolate_engine.sh. */
static int child_test_fault_is(int marked, const char *name) {
    const char *tf = getenv("DAVROS_TEST_FAULT");
    return marked && tf && strcmp(tf, name) == 0;
}

static void child_test_fault(int marked) {
    const char *tf = getenv("DAVROS_TEST_FAULT");
    if (!marked || !tf) return;
    if (strcmp(tf, "child-stuck") == 0) tf = "child-hang";
    if (strcmp(tf, "child-abort") == 0) abort();
    if (strcmp(tf, "child-segv") == 0) {
        volatile int *volatile bad = (volatile int *)(uintptr_t)4096;
        *bad = 1;
    }
    if (strcmp(tf, "child-hang") == 0)
        for (;;) (void)xtc_thrd_sleep_ns(1000LL * 1000 * 1000);
}

/* A step of part h failed: -1 for the parent (a step error, the 500), or,
 * when the part's device is lost (DvBackendOps.device_lost, 5-132), the
 * child ends here, so the relay starts a new one on a fresh device and the
 * restarted engine answers the step's requests with its retryable 503. */
static int child_step_failed(IsoChild *c, int h) {
    if (!dv_op_has(c->ops, device_lost) || !c->ops->device_lost(c->part[h])) return -1;
    DLOG_ERROR("[isolate] the GPU device was lost: ending the device process for a new one");
    davros_log_flush();
    _exit(70);
}

/* tests: DAVROS_TEST_ISOLATE_FIRST_STEP_MS makes a restarted child's first
 * step as slow as a GPU's first dispatch in a fresh process can be: with
 * DAVROS_TEST_ISOLATE_START_MS, the restart window of a slow GPU (2-31).
 * On the device thread, the only caller. */
static void child_test_first_step(const IsoChild *c) {
    static int done;
    const char *ms = getenv("DAVROS_TEST_ISOLATE_FIRST_STEP_MS");
    if (done || c->spawn.gen == 0 || !ms || atoi(ms) <= 0) return;
    done = 1;
    (void)xtc_thrd_sleep_ns((int64_t)atoi(ms) * 1000000LL);
}

/* One step on part h: the rows are in the part's mapping; the child waits
 * for its device's fence itself and copies the output into the mapping
 * (the parent waits on the part's own step fence, made readable when this
 * reply arrives). Returns 0 with the output's rows in *out_rows, or -1. */
static int child_step(IsoChild *c, const IsoHdr *req, int64_t *out_rows) {
    int h = req->handle;
    if (h < 0 || h >= ISO_MAX_PARTS || !c->part[h]) return -1;
    IsoShm *s = &c->shm[h];
    int n = (int)req->val[0], first = (int)req->val[1], last = (int)req->val[2];
    if (n < 1 || n > c->max_rows[h]) return -1;
    DvStep st = { n, first ? s->tokens : NULL, first ? NULL : s->x, s->pos, s->slot,
                  req->val[3] ? s->want : NULL, NULL };
    child_test_fault((int)req->val[7]);
    child_test_first_step(c);
    int fd = -1;
    if (c->ops->begin(c->part[h], &st, &fd) != 0) return child_step_failed(c, h);
    if (fd >= 0 && dv_fence_wait_ms(fd, -1) != 0) return child_step_failed(c, h);
    const float *o = c->ops->end(c->part[h]);
    int rows = n;
    if (last) {
        rows = 0;
        for (int r = 0; r < n; r++) rows += !req->val[3] || s->want[r];
    }
    if (!o) {
        *out_rows = 0;
        /* the last part returns NULL when no row wants logits; step_failed
         * says whether such a step ran (the reply's rc carries it) */
        int failed = rows > 0 ||
                     (dv_op_has(c->ops, step_failed) && c->ops->step_failed(c->part[h]));
        return failed ? child_step_failed(c, h) : 0;
    }
    size_t per_row = (size_t)(last ? c->model.cfg.vocab_size : c->model.cfg.dim);
    memcpy(s->out, o, (size_t)rows * per_row * sizeof(float));
    *out_rows = rows + child_test_fault_is((int)req->val[7], "child-bad-rows");
    return 0;
}
static void child_part_create(IsoChild *c, const IsoHdr *req, const IsoPartReq *pr) {
    char err[ISO_ERR_MAX] = "";
    int h = req->handle, d = (int)req->val[0];
    if (h < 0 || h >= ISO_MAX_PARTS || c->part[h] || d < 0 || d >= ISO_MAX_DEVS || !c->dev[d] ||
        pr->max_rows < 1) {
        child_reply(c, req, -1, NULL, 0, "bad part or device handle");
        return;
    }
    IsoShm *s = &c->shm[h];
    const int fd = c->req_fd;
    c->req_fd = -1;
    const int mapped = iso_shm_attach(s, fd, (size_t)pr->shm_bytes);
    if (fd >= 0) close(fd);   /* the mapping keeps the object */
    if (mapped != 0) {
        child_reply(c, req, -1, NULL, 0, "cannot map the step buffers");
        return;
    }
    if (iso_shm_layout(s, pr->max_rows, c->model.cfg.dim, c->model.cfg.vocab_size) > s->bytes) {
        iso_shm_free(s);
        child_reply(c, req, -1, NULL, 0, "the step buffers are too small");
        return;
    }
    DvPartSpec spec = { pr->l0, pr->l1, pr->n_slots, pr->max_seq, pr->max_rows,
                        pr->has_mc ? &c->model.mc : NULL, NULL,
                        dv_spec_attention(c->ops, pr->attention) };
    Config *cfg = &c->part_cfg[h];
    *cfg = c->model.cfg;
    cfg->seq_len = pr->seq_len;
    cfg->rope_layout = pr->rope_layout;
    c->part[h] = c->ops->part_create(c->dev[d], cfg, &c->model.w, &spec, err, sizeof(err));
    if (!c->part[h]) {
        iso_shm_free(s);
        child_reply(c, req, -1, NULL, 0, err);
        return;
    }
    c->max_rows[h] = pr->max_rows;
    for (int r = 0; r <= pr->max_rows; r++)
        s->same_rows[r] = r > 0 ? c->ops->same_kernel_rows(c->part[h], r) : 0;
    int64_t v[2] = { (int64_t)c->ops->part_memory(c->part[h]), c->ops->attention(c->part[h]) };
    child_reply(c, req, 0, v, 2, NULL);
}

/* A device's name and driver (as text) and its memory figures. */
static void child_device_info(IsoChild *c, const IsoHdr *req) {
    DvDevice *d = req->handle >= 0 && req->handle < ISO_MAX_DEVS ? c->dev[req->handle] : NULL;
    if (!d) { child_reply(c, req, -1, NULL, 0, "bad device handle"); return; }
    char drv[256] = "", text[ISO_LIST_MAX];
    dv_device_driver(c->ops, d, drv, sizeof(drv));
    snprintf(text, sizeof(text), "%s\n%s", c->ops->device_name(d), drv);
    int64_t v[3] = { (int64_t)c->ops->device_memory(d), (int64_t)dv_device_free(c->ops, d),
                     dv_device_host_memory(c->ops, d) };
    child_reply(c, req, 0, v, 3, text);
}

/* Handles one request from the parent, on the child's device thread. */
static void child_handle(IsoChild *c, const void *msg, size_t n) {
    IsoHdr req;
    memset(&req, 0, sizeof(req));
    if (n < sizeof(req)) { child_reply(c, &req, -1, NULL, 0, "short request"); return; }
    memcpy(&req, msg, sizeof(req));
    char err[ISO_ERR_MAX] = "", text[ISO_LIST_MAX] = "";
    int h = req.handle;
    DvDevice *dev = h >= 0 && h < ISO_MAX_DEVS ? c->dev[h] : NULL;
    DvPart *part = h >= 0 && h < ISO_MAX_PARTS ? c->part[h] : NULL;
    switch (req.op) {
    case ISO_LIST: {
        int64_t v = c->ops->list(text, sizeof(text));
        child_reply(c, &req, 0, &v, 1, text);
        break;
    }
    case ISO_OPEN:
        if (h < 0 || h >= ISO_MAX_DEVS || c->dev[h]) {
            child_reply(c, &req, -1, NULL, 0, "bad device handle");
            break;
        }
        if (strcmp(c->ops->name, "cpu") == 0) cpu_backend_set_pool(c->pool);
        c->dev[h] = c->ops->open((int)req.val[0], err, sizeof(err));
        if (!c->dev[h]) { child_reply(c, &req, -1, NULL, 0, err); break; }
        child_device_info(c, &req);
        break;
    case ISO_CLOSE:
        if (dev) c->ops->close(dev);
        if (h >= 0 && h < ISO_MAX_DEVS) c->dev[h] = NULL;
        child_reply(c, &req, 0, NULL, 0, NULL);
        break;
    case ISO_SUPPORTED: {
        const char *why = dev ? c->ops->supported(dev, &c->model.cfg, &c->model.w, &c->model.mc)
                              : "bad device handle";
        child_reply(c, &req, why ? -1 : 0, NULL, 0, why);
        break;
    }
    case ISO_KV_BYTES: {
        int64_t v = dev ? (int64_t)c->ops->kv_bytes_per_pos(dev, &c->model.cfg, &c->model.mc,
                                                             (int)req.val[0], (int)req.val[1]) : 0;
        child_reply(c, &req, dev ? 0 : -1, &v, 1, NULL);
        break;
    }
    case ISO_FIXED_BYTES: {
        DvPartSpec spec = { (int)req.val[0], (int)req.val[1], 1, (int)req.val[2], (int)req.val[3],
                            req.val[4] ? &c->model.mc : NULL, NULL,
                            dv_spec_attention(c->ops, (int)req.val[5]) };
        int64_t v = dev && dv_op_has(c->ops, part_fixed_bytes)
                        ? (int64_t)c->ops->part_fixed_bytes(dev, &c->model.cfg, &c->model.w, &spec)
                        : 0;
        child_reply(c, &req, dev ? 0 : -1, &v, 1, NULL);
        break;
    }
    case ISO_PART_CREATE:
        if (n < sizeof(req) + sizeof(IsoPartReq)) {
            child_reply(c, &req, -1, NULL, 0, "short request");
            break;
        }
        {
            IsoPartReq pr;
            memcpy(&pr, (const char *)msg + sizeof(req), sizeof(pr));
            child_part_create(c, &req, &pr);
        }
        break;
    case ISO_PART_FREE:
        if (part) c->ops->part_free(part);
        if (h >= 0 && h < ISO_MAX_PARTS) { c->part[h] = NULL; iso_shm_free(&c->shm[h]); }
        child_reply(c, &req, 0, NULL, 0, NULL);
        break;
    case ISO_BEGIN: {
        int64_t rows = 0;
        int rc = child_step(c, &req, &rows);
        child_reply(c, &req, rc, &rows, 1, NULL);
        break;
    }
    case ISO_SET_ATTN: {
        int rc = part ? c->ops->set_attention(part, (DvAttention)req.val[0]) : -1;
        int64_t v = part ? c->ops->attention(part) : 0;
        child_reply(c, &req, rc, &v, 1, NULL);
        break;
    }
    default:
        child_reply(c, &req, -1, NULL, 0, "unknown request");
    }
}

/* The child's device thread: loads the model and the module, then runs
 * each request the root hands it. Every model and device call runs here. */
static void *child_device_main(void *arg) {
    IsoChild *c = (IsoChild *)arg;
    char err[ISO_ERR_MAX] = "";
    IsoHdr hello;
    memset(&hello, 0, sizeof(hello));
    hello.op = ISO_HELLO;
    iso_process_init(&c->spawn);
    if (iso_model_load(&c->model, &c->spawn, err, sizeof(err)) == 0 &&
        (strcmp(c->spawn.module, "cpu") != 0 ||
         (c->pool = threadpool_create(c->spawn.threads)) != NULL) &&
        (c->ops = dv_backend_load(c->spawn.module, err, sizeof(err))) != NULL) {
        /* The pid, and whether the module counts its parts (part_fixed_bytes). */
        int64_t v[2] = { (int64_t)getpid(), dv_op_has(c->ops, part_fixed_bytes) };
        child_reply(c, &hello, 0, v, 2, c->ops->name);
    } else {
        child_reply(c, &hello, -1, NULL, 0, err[0] ? err : "cannot start the device");
        c->ops = NULL;
    }
    (void)xtc_notify_signal(c->done);
    for (;;) {
        (void)xtc_notify_wait(c->go, -1);
        if (!c->req) break;
        child_handle(c, c->req, c->req_n);
        c->req = NULL;
        (void)xtc_notify_signal(c->done);
    }
    return NULL;
}

/* Waits for the device thread's reply. A parent that dies meanwhile ends
 * the child even when the step hangs in a driver and never answers:
 * libxtc's pump exits when the channel closes and its link kills this
 * root where it is parked, and libxtc's watch thread _exits the process
 * 2 s after the parent is gone if anything still holds it (2.5, report
 * 28). */
static void child_wait_done(IsoChild *c) {
    (void)xtc_notify_wait(c->done, -1);
}

/* The child's root proc: starts the device thread, sends its HELLO, then
 * hands each request to it and sends the reply, until the parent goes
 * away (the pump then ends the child). A failed start ends the child
 * after the HELLO, which carries the reason. */
static void child_root(void *arg) {
    static IsoChild c;
    if (!arg) return;
    c.req_fd = -1;
    memcpy(&c.spawn, arg, sizeof(c.spawn));
    c.spawn.model_path[sizeof(c.spawn.model_path) - 1] = '\0';
    c.spawn.module[sizeof(c.spawn.module) - 1] = '\0';
    (void)davros_rt_init();
    pthread_t th;
    if (xtc_notify_create(NULL, &c.go) != XTC_OK || xtc_notify_create(NULL, &c.done) != XTC_OK ||
        davros_rt_thread_create(&th, child_device_main, &c) != 0)
        return;
    child_wait_done(&c);
    (void)xtc_xproc_parent_send(c.reply, c.reply_n);
    if (!c.ops) return;
    for (;;) {
        void *m = NULL;
        size_t n = 0;
        /* Through out_info, so the fd a part's create request carries is
         * ours (taken any other way, libxtc closes it). */
        xtc_msg_info_t info = XTC_MSG_INFO_INIT;
        if (xtc_recv_match_info(0, NULL, NULL, &m, &n, &info, -1) != XTC_OK) continue;
        if (xtc_app_is_shutdown_msg(m, n)) {
            if (info.fd >= 0) close(info.fd);
            xtc_free(m);
            break;
        }
        IsoHdr rq;
        int drop = 0;
        if (n >= sizeof(rq)) {
            memcpy(&rq, m, sizeof(rq));
            drop = rq.op == ISO_BEGIN && child_test_fault_is((int)rq.val[7], "child-drop");
        }
        c.req = m;
        c.req_n = n;
        c.req_fd = info.fd;
        (void)xtc_notify_signal(c.go);
        child_wait_done(&c);
        if (c.req_fd >= 0) close(c.req_fd);   /* a request that did not use it */
        c.req_fd = -1;
        xtc_free(m);
        if (drop) continue;   /* test only: the reply is lost */
        if (xtc_xproc_parent_send(c.reply, c.reply_n) != XTC_OK) break;   /* the parent is gone */
    }
    _exit(0);   /* the device thread may be inside a driver: no joins, no atexit */
}

void dv_isolate_register(void) {
    (void)xtc_xproc_register_entry(ISO_ENTRY, child_root);
}

/* ── The parent ──────────────────────────────────────────────────────── */

/* A device the parent opened: its index, so a new child opens it again,
 * and what the parent answers without asking the child. */
struct DvDevice {
    int                used, handle, index;
    char               name[ISO_NAME_MAX];
    char               driver[256];
    size_t             memory, free_bytes;
    int                host_memory;
    atomic_ullong      busy_ns, steps;   /* measured around each step, in the parent */
};

/* A part the parent created: its request, so a new child creates it again,
 * and its mapping, which outlives the child. */
struct DvPart {
    int          used, handle, dev;
    int          live;           /* created; a replay re-creates it (table_mu) */
    IsoPartReq   req;
    IsoShm       shm;
    size_t       memory;
    DvAttention  attn;
    int          last, n_rows;   /* the step begun last: whether it was the last part, its rows */
    int          out_rows;
    int         *same_rows;      /* [max_rows + 1]: the child's same_kernel_rows, clamped */
    int          gen;            /* the child it lives on (g_iso.gen) */
    /* The step in flight (CPU/GPU overlap, 2-19): px_begin sends ISO_BEGIN
     * and returns a dup of done_fd[0] as the step's fence; the relay puts
     * the child's reply in `done` and writes done_fd[1], as it also does
     * when the child dies with the step out. px_end takes the reply. A pipe
     * (both ends in the parent, close-on-exec) works on every POSIX host
     * libxtc's xproc runs on. */
    int          done_fd[2];
    int          fence_ok;       /* done_fd is open */
    atomic_uint  step_seq;       /* the ISO_BEGIN in flight's seq; 0: none */
    atomic_uintptr_t done;       /* IsoReply *: its reply, taken by px_end */
    atomic_uint  step_dead;      /* the seq of a step the child died with out; 0: none */
    int64_t      step_t0;        /* when it was sent (busy time) */
    int          want_rows;      /* the rows its reply must carry */
    int          end_failed;     /* the last px_end's step failed (px_step_failed) */
};

/* A reply as the relay hands it over: the frame and its length. */
typedef struct IsoReply {
    size_t n;
    char   data[];
} IsoReply;

/* The one request in flight and its reply. */
typedef struct {
    pthread_mutex_t mu;           /* one request at a time */
    xtc_notify_t   *done;         /* the relay signals it with the reply */
    atomic_uint     seq;          /* the request's seq; the reply must match */
    atomic_uintptr_t reply;       /* IsoReply *: the latest reply, taken by the caller */
    atomic_int      dead;         /* the child died with the request out */
} IsoCall;

/* The next request seq. Never 0: a part's step_seq of 0 means no step in
 * flight, and relay_deliver hands a reply with seq 0 to no one. */
static unsigned iso_next_seq(atomic_uint *seq) {
    unsigned s;
    do {
        s = atomic_fetch_add(seq, 1) + 1;
    } while (s == 0);
    return s;
}

static atomic_int g_iso_fault_armed;   /* a marked request's step runs the test fault */

static struct {
    int                 started;
    IsoSpawn            spawn;
    char                module[ISO_NAME_MAX];
    xtc_loop_t         *loop;     /* the relay's loop, on its own thread */
    pthread_t           thread;
    xtc_supervisor_t   *sup;
    xtc_notify_t       *hello;    /* the first child is up, or failed */
    atomic_int          hello_rc; /* 1 up, -1 failed */
    atomic_int          hello_fixed;   /* the first child's module has part_fixed_bytes */
    /* The first child's HELLO text: its module's name, or why not. */
    char                hello_err[ISO_ERR_MAX];
    atomic_uintptr_t    child;    /* xtc_xproc_t *: the running child, 0 while none */
    xtc_notify_t       *up;       /* a child came up, or the relay gave up */
    atomic_int          stopping;
    xtc_atomic_pid_t    relay;    /* the current relay proc */
    atomic_int          gen;      /* child incarnations */
    atomic_llong        up_at;    /* when the running child was published (mono ns), 0 none */
    atomic_int          first_step_gen;   /* the last gen whose first step was logged */
    atomic_int          restarts;
    atomic_int          down;     /* the supervisor gave up */
    xtc_atomic_pid_t   *engine;   /* killed on a child death */
    /* A step's reply: --step-timeout + slack; -1 without a timeout. */
    int64_t             step_wait_ns;
    atomic_long         killed;   /* the OS pid dv_isolate_kill_child sent SIGKILL first, 0 none */
    atomic_llong        killed_at;   /* when (xtc_clock_mono) */
    /* dv_isolate_kill_child's use of the handle against its clearing. */
    pthread_mutex_t     kill_mu;
    IsoCall             call;
    DvDevice            dev[ISO_MAX_DEVS];
    DvPart              part[ISO_MAX_PARTS];
    pthread_mutex_t     table_mu; /* dev[] and part[] */
    pthread_mutex_t     shm_mu;   /* a step's input writes against a replay's copy of the mapping */
    DvBackendOps        ops;
} g_iso = { .call = { .mu = PTHREAD_MUTEX_INITIALIZER }, .table_mu = PTHREAD_MUTEX_INITIALIZER,
            .shm_mu = PTHREAD_MUTEX_INITIALIZER, .kill_mu = PTHREAD_MUTEX_INITIALIZER };

/* The relay's end of a child: no caller uses its handle after this.
 * dv_isolate_kill_child holds kill_mu while it does; callers of iso_call
 * hold call.mu. Then the relay may destroy it. */
static void relay_unpublish(void) {
    pthread_mutex_lock(&g_iso.kill_mu);
    atomic_store(&g_iso.child, (uintptr_t)0);
    pthread_mutex_unlock(&g_iso.kill_mu);
    pthread_mutex_lock(&g_iso.call.mu);
    pthread_mutex_unlock(&g_iso.call.mu);
}

/* Sends a request and waits for its reply (wait_ns; < 0: until the reply
 * or the child's death), from any thread but the relay's loop. Returns
 * the reply (the caller frees it with free(); its frame is ->data), or
 * NULL when there is no child, the child died, or it did not answer. */
static void *iso_call(IsoHdr *h, const void *payload, size_t n, int fd, int64_t wait_ns,
                      size_t *reply_n) {
    IsoCall *c = &g_iso.call;
    /* Between a death and the next child's set-up (a fraction of a second
     * for the model load and the replay, plus the restart backoff) the
     * engine has already restarted and plans its next step: wait for the
     * child rather than fail a request the new process will run. NB: the
     * wait is outside call.mu: the dead child's relay takes the mutex
     * before it exits, and the next child comes only after that. */
    int64_t up_end = xtc_clock_mono() + ISO_START_WAIT_NS;
    xtc_xproc_t *child;
    for (;;) {
        while (!atomic_load(&g_iso.child) && !atomic_load(&g_iso.down) &&
               !atomic_load(&g_iso.stopping) && xtc_clock_mono() < up_end)
            (void)xtc_notify_wait(g_iso.up, 100LL * 1000 * 1000);
        pthread_mutex_lock(&c->mu);
        /* Leftovers first (a late reply, a stale signal), then `dead`, then
         * the child: the relay clears the child before it sets `dead`, so
         * a child read here that dies later always leaves `dead` set for
         * the wait below to see. */
        while (xtc_notify_wait(c->done, 0) == XTC_OK) {}
        free((void *)atomic_exchange(&c->reply, (uintptr_t)0));
        atomic_store(&c->dead, 0);
        child = (xtc_xproc_t *)atomic_load(&g_iso.child);
        if (child || atomic_load(&g_iso.down) || atomic_load(&g_iso.stopping) ||
            xtc_clock_mono() >= up_end)
            break;
        pthread_mutex_unlock(&c->mu);   /* it died between the wait and the lock */
    }
    void *r = NULL;
    if (child) {
        /* The relay takes call.mu before it destroys the child, so the
         * handle stays valid while this holds the mutex. */
        h->seq = iso_next_seq(&c->seq);
        char buf[sizeof(IsoHdr) + sizeof(IsoPartReq) + 64];
        size_t len = iso_frame(buf, sizeof(buf), h, payload, n);
        const int sent = fd >= 0 ? xtc_xproc_send_fd(child, buf, len, fd)
                                 : xtc_xproc_send(child, buf, len);
        if (sent == XTC_OK) {
            int64_t end = wait_ns < 0 ? 0 : xtc_clock_mono() + wait_ns;
            for (;;) {
                int64_t left = wait_ns < 0 ? -1 : end - xtc_clock_mono();
                if (wait_ns >= 0 && left <= 0) break;
                if (xtc_notify_wait(c->done, left) != XTC_OK) break;
                if (atomic_load(&c->dead)) break;
                IsoReply *m = (IsoReply *)atomic_exchange(&c->reply, (uintptr_t)0);
                if (!m) continue;
                IsoHdr rh;
                if (m->n >= sizeof(rh)) {
                    memcpy(&rh, m->data, sizeof(rh));
                    if (rh.seq == h->seq && rh.op == h->op) { r = m; *reply_n = m->n; break; }
                }
                free(m);   /* a stale reply, or a frame too short to be one */
            }
        }
    }
    pthread_mutex_unlock(&c->mu);
    return r;
}

/* Sends request h without waiting for its reply (an ISO_BEGIN: the relay
 * hands the reply to the part). Sets h->seq before the send, through
 * *seq_out, so a reply that comes back at once finds it. Returns 0, or -1
 * when no child runs (none came up within ISO_START_WAIT_NS) or the send
 * failed. */
static int iso_send(IsoHdr *h, atomic_uint *seq_out) {
    IsoCall *c = &g_iso.call;
    int64_t up_end = xtc_clock_mono() + ISO_START_WAIT_NS;
    while (!atomic_load(&g_iso.child) && !atomic_load(&g_iso.down) &&
           !atomic_load(&g_iso.stopping) && xtc_clock_mono() < up_end)
        (void)xtc_notify_wait(g_iso.up, 100LL * 1000 * 1000);
    /* call.mu keeps the handle alive across the send (the relay takes it
     * before it destroys the child) and orders this frame's seq. The seq
     * is published before the child is read: the relay clears the child
     * before it marks the parts with a step out (step_dead), so a step
     * sent to a child that is dying is always marked (both sides seq_cst). */
    pthread_mutex_lock(&c->mu);
    h->seq = iso_next_seq(&c->seq);
    atomic_store(seq_out, h->seq);
    xtc_xproc_t *child = (xtc_xproc_t *)atomic_load(&g_iso.child);
    int rc = -1;
    if (child) {
        char buf[sizeof(IsoHdr) + 64];
        size_t len = iso_frame(buf, sizeof(buf), h, NULL, 0);
        rc = xtc_xproc_send(child, buf, len) == XTC_OK ? 0 : -1;
    }
    if (rc != 0) atomic_store(seq_out, 0u);
    pthread_mutex_unlock(&c->mu);
    return rc;
}

/* The reply's header into h; returns its rc, with the text in err. -1
 * (and err "the device process ...") when there was none. */
static int iso_result(void *r, size_t n, IsoHdr *h, char *err, size_t cap) {
    if (!r) {
        if (err && cap) snprintf(err, cap, "the device process (--isolate-engine) is not running");
        return -1;
    }
    IsoReply *m = (IsoReply *)r;
    if (m->n < sizeof(*h)) {
        free(m);
        if (err && cap) snprintf(err, cap, "the device process sent a malformed reply");
        return -1;
    }
    memcpy(h, m->data, sizeof(*h));
    if (err && cap) (void)iso_text(m->data, n, err, cap);
    free(m);
    return h->rc;
}

/* A request with no payload and a short wait: rc, results in h. */
static int iso_simple(uint32_t op, int handle, const int64_t *val, int n_val, IsoHdr *h, char *err,
                      size_t cap) {
    memset(h, 0, sizeof(*h));
    h->op = op;
    h->handle = handle;
    for (int i = 0; i < n_val; i++) h->val[i] = val[i];
    size_t rn = 0;
    void *r = iso_call(h, NULL, 0, -1, ISO_SETUP_WAIT_NS, &rn);
    return iso_result(r, rn, h, err, cap);
}

/* ── The relay ───────────────────────────────────────────────────────── */

/* Closes a part's step fence (both pipe ends). */
static void part_fence_close(DvPart *p) {
    if (!p->fence_ok) return;
    p->fence_ok = 0;
    close(p->done_fd[0]);
    close(p->done_fd[1]);
}

/* Makes a part's step fence readable: one byte into its pipe (a second
 * byte for one step is harmless: px_end drains it). Any thread. */
static void part_step_signal(DvPart *p) {
    const char b = 1;
    if (p->fence_ok) {
        ssize_t w;
        do w = write(p->done_fd[1], &b, 1);
        while (w < 0 && errno == EINTR);
    }
}

/* Hands a reply to its part (a step's) or to the caller waiting in iso_call. */
static void relay_deliver(const void *m, size_t n) {
    IsoReply *r = (IsoReply *)malloc(sizeof(IsoReply) + n);
    if (!r) return;
    r->n = n;
    memcpy(r->data, m, n);
    /* A step's reply goes to its part (px_end takes it): the step's
     * caller is not waiting in iso_call. */
    IsoHdr h;
    if (n >= sizeof(h)) {
        memcpy(&h, m, sizeof(h));
        if (h.op == ISO_BEGIN && h.handle >= 0 && h.handle < ISO_MAX_PARTS) {
            DvPart *p = &g_iso.part[h.handle];
            if (h.seq != 0 && atomic_load(&p->step_seq) == h.seq) {
                free((void *)atomic_exchange(&p->done, (uintptr_t)r));
                part_step_signal(p);
            } else {
                free(r);   /* a step whose part already gave up on it */
            }
            return;
        }
    }
    free((void *)atomic_exchange(&g_iso.call.reply, (uintptr_t)r));
    (void)xtc_notify_signal(g_iso.call.done);
}

/* The child's first frame: HELLO, up or failed. Returns 0 when up, with
 * *fixed set to whether its module counts its parts. */
static int relay_wait_hello(char *err, size_t cap, int *fixed) {
    for (;;) {
        void *m = NULL;
        size_t n = 0;
        if (xtc_recv(&m, &n, ISO_START_WAIT_NS) != XTC_OK) {
            snprintf(err, cap, "the device process did not load the model in %lld s",
                     (long long)(ISO_START_WAIT_NS / 1000000000LL));
            return -1;
        }
        xtc_down_info_t di = XTC_DOWN_INFO_INIT;
        if (xtc_down_info(m, n, &di) == XTC_OK) {
            snprintf(err, cap, "the device process exited before it was ready (%s %d)",
                     di.kind == XTC_DOWN_KIND_SIGNAL ? "signal" : "status",
                     di.kind == XTC_DOWN_KIND_SIGNAL ? di.signal : di.exit_code);
            xtc_free(m);
            return -2;
        }
        IsoHdr h;
        int ok = n >= sizeof(h);
        if (ok) memcpy(&h, m, sizeof(h));
        if (ok && h.op == ISO_HELLO) {
            (void)iso_text(m, n, err, cap);
            *fixed = h.val[1] != 0;
            xtc_free(m);
            return h.rc == 0 ? 0 : -1;
        }
        xtc_free(m);
    }
}

/* A request from the relay itself, on its fiber (the replay after a
 * restart): send, then take the reply from the mailbox. */
static int relay_request(xtc_xproc_t *child, IsoHdr *h, const void *payload, size_t n, int fd,
                         char *err, size_t cap) {
    char buf[sizeof(IsoHdr) + sizeof(IsoPartReq) + 64];
    h->seq = iso_next_seq(&g_iso.call.seq);
    size_t len = iso_frame(buf, sizeof(buf), h, payload, n);
    const int sent = fd >= 0 ? xtc_xproc_send_fd(child, buf, len, fd)
                             : xtc_xproc_send(child, buf, len);
    if (sent != XTC_OK) return -1;
    for (;;) {
        void *m = NULL;
        size_t mn = 0;
        if (xtc_recv(&m, &mn, ISO_SETUP_WAIT_NS) != XTC_OK) return -1;
        xtc_down_info_t di = XTC_DOWN_INFO_INIT;
        if (xtc_down_info(m, mn, &di) == XTC_OK) { xtc_free(m); return -2; }
        IsoHdr rh;
        if (mn >= sizeof(rh)) memcpy(&rh, m, sizeof(rh));
        if (mn >= sizeof(rh) && rh.seq == h->seq) {
            (void)iso_text(m, mn, err, cap);
            memcpy(h, &rh, sizeof(rh));
            xtc_free(m);
            return rh.rc;
        }
        xtc_free(m);
    }
}

/* After a restart: open every device and create every part the parent
 * had, on the new child. Returns 0, -1 when the child refused (the device
 * is gone: give up), -2 when it died. */
static int relay_replay(xtc_xproc_t *child) {
    char err[ISO_ERR_MAX] = "";
    pthread_mutex_lock(&g_iso.table_mu);
    int rc = 0;
    for (int d = 0; rc == 0 && d < ISO_MAX_DEVS; d++) {
        if (!g_iso.dev[d].used) continue;
        IsoHdr h;
        memset(&h, 0, sizeof(h));
        h.op = ISO_OPEN;
        h.handle = d;
        h.val[0] = g_iso.dev[d].index;
        rc = relay_request(child, &h, NULL, 0, -1, err, sizeof(err));
    }
    for (int p = 0; rc == 0 && p < ISO_MAX_PARTS; p++) {
        DvPart *pt = &g_iso.part[p];
        if (!pt->live) continue;   /* still being created or freed: not on the new child */
        IsoHdr h;
        memset(&h, 0, sizeof(h));
        h.op = ISO_PART_CREATE;
        h.handle = p;
        h.val[0] = pt->dev;
        pthread_mutex_lock(&g_iso.shm_mu);
        int fd = iso_shm_renew(&pt->shm);
        pthread_mutex_unlock(&g_iso.shm_mu);
        if (fd < 0) {
            snprintf(err, sizeof(err), "cannot create the step buffers again");
            rc = -1;
            break;
        }
        rc = relay_request(child, &h, &pt->req, sizeof(pt->req), fd, err, sizeof(err));
        close(fd);   /* the child has its own, mapped, or never will */
        if (rc == 0 && pt->attn != DV_ATTN_HEAD) {
            memset(&h, 0, sizeof(h));
            h.op = ISO_SET_ATTN;
            h.handle = p;
            h.val[0] = pt->attn;
            rc = relay_request(child, &h, NULL, 0, -1, err, sizeof(err));
        }
    }
    pthread_mutex_unlock(&g_iso.table_mu);
    if (rc != 0) DLOG_ERROR("[isolate] the new device process could not set the model up again: {}",
                            err[0] ? err : "it died");
    return rc;
}

/* tests: DAVROS_TEST_ISOLATE_START_MS holds a restarted device process back
 * until that long after its relay started (since), as a GPU's driver can take
 * that long to come up (the restart window, 2-31). A target time, not a
 * sleep: the real start (model load, replay) varies by seconds on a loaded
 * host, and the case must know when the process comes up. */
static void test_start_hold(int64_t since) {
    const char *ms = getenv("DAVROS_TEST_ISOLATE_START_MS");
    if (!ms || atoi(ms) <= 0) return;
    const int64_t left = since + (int64_t)atoi(ms) * 1000000LL - xtc_clock_mono();
    if (left > 0) (void)xtc_thrd_sleep_ns(left);
}

/* One incarnation: a fresh child process, its devices and parts set up
 * again (after the first), then the child's replies relayed to the caller
 * until it dies. A death fails the request in flight, kills the engine so
 * its restart forgets the dead child's KV, and exits nonzero: the
 * supervisor starts the next incarnation (TRANSIENT, with backoff). */
static void relay_main(void *arg) {
    (void)arg;
    const int64_t started = xtc_clock_mono();
    xtc_atomic_pid_store(&g_iso.relay, xtc_self());
    xtc_xproc_t *child = NULL;
    char err[ISO_ERR_MAX] = "";
    int first = atomic_load(&g_iso.gen) == 0;
    g_iso.spawn.gen = atomic_load(&g_iso.gen);
    if (xtc_xproc_spawn_entry(g_iso.loop, "davros-device", ISO_ENTRY, &g_iso.spawn,
                              sizeof(g_iso.spawn), &child) != XTC_OK) {
        snprintf(err, sizeof(err), "cannot start the device process");
        goto failed;
    }
    uint64_t ref;
    if (xtc_xproc_recv_from(child, XTC_PID_NONE, NULL) != XTC_OK ||
        xtc_xproc_monitor(child, &ref) != XTC_OK) {
        snprintf(err, sizeof(err), "cannot watch the device process");
        xtc_xproc_destroy(child);
        goto failed;
    }
    int fixed = 0;
    int hr = relay_wait_hello(err, sizeof(err), &fixed);
    if (hr == 0 && !first && relay_replay(child) != 0) hr = -1;
    if (hr != 0) {
        xtc_xproc_destroy(child);
        goto failed;
    }
    if (!first) test_start_hold(started);
    atomic_fetch_add(&g_iso.gen, 1);
    atomic_store(&g_iso.killed, 0L);
    atomic_store(&g_iso.up_at, (long long)xtc_clock_mono());
    atomic_store(&g_iso.child, (uintptr_t)child);
    (void)xtc_notify_signal(g_iso.up);
    if (first) {
        snprintf(g_iso.hello_err, sizeof(g_iso.hello_err), "%s", err);
        atomic_store(&g_iso.hello_fixed, fixed);
        atomic_store(&g_iso.hello_rc, 1);
        (void)xtc_notify_signal(g_iso.hello);
    } else {
        DLOG_WARN("[isolate] device process {} is up (pid {})", atomic_load(&g_iso.gen) - 1,
                  (long long)xtc_xproc_os_pid(child));
    }
    for (;;) {
        void *m = NULL;
        size_t n = 0;
        if (xtc_recv(&m, &n, -1) != XTC_OK) continue;
        if (n == 1 && *(const char *)m == ISO_STOP_MSG) {
            xtc_free(m);
            relay_unpublish();
            xtc_xproc_destroy(child);
            return;
        }
        xtc_down_info_t di = XTC_DOWN_INFO_INIT;
        if (xtc_down_info(m, n, &di) != XTC_OK) {
            relay_deliver(m, n);
            xtc_free(m);
            continue;
        }
        xtc_free(m);
        /* The engine's kill goes first: the step in flight fails once
         * `dead` is set below, and its DONE must find the engine already
         * marked to die, or the engine finishes the request as failed
         * (500) instead of rejecting it as restarted (a retryable 503;
         * arnold at load 20, 2026-12-02). A killed proc takes the kill at
         * its next receive, before the DONE. */
        xtc_pid_t eng = g_iso.engine ? xtc_atomic_pid_load(g_iso.engine) : XTC_PID_NONE;
        if (!xtc_pid_is_none(eng)) (void)xtc_exit_pid(eng, 1);
        /* The DOWN comes after every reply the child sent (libxtc 2.4). */
        pthread_mutex_lock(&g_iso.kill_mu);
        atomic_store(&g_iso.child, (uintptr_t)0);
        pthread_mutex_unlock(&g_iso.kill_mu);
        atomic_store(&g_iso.call.dead, 1);
        (void)xtc_notify_signal(g_iso.call.done);
        /* A step in flight has no reply coming: its fence fires, and its
         * end fails the step. The mark names the step (its seq), so a
         * relay slow to get here cannot fail a later step that px_begin
         * has meanwhile sent to the next child. */
        for (int p = 0; p < ISO_MAX_PARTS; p++) {
            const unsigned s = atomic_load(&g_iso.part[p].step_seq);
            if (s) {
                atomic_store(&g_iso.part[p].step_dead, s);
                part_step_signal(&g_iso.part[p]);
            }
        }
        /* The death is announced (the step failed, the engine restarts) and
         * the relay has not let go of the child yet: the window in which
         * the restarted engine's next step arrives. A test may hold or
         * fault the relay here. */
        XTC_INJECTION_POINT("davros.isolate.child_down");
        if (di.kind == XTC_DOWN_KIND_SIGNAL)
            DLOG_ERROR("[isolate] the device process died of signal {}; restarting it and the"
                       " engine", di.signal);
        else
            DLOG_ERROR("[isolate] the device process exited with status {}; restarting it and"
                       " the engine", di.exit_code);
        atomic_fetch_add(&g_iso.restarts, 1);
        (void)xtc_notify_signal(g_iso.up);
        relay_unpublish();   /* the request in flight has seen `dead` and let go of the handle */
        xtc_xproc_destroy(child);
        (void)xtc_exit_self(1);
        return;
    }
failed:
    DLOG_ERROR("[isolate] {}", err);
    if (first) {
        snprintf(g_iso.hello_err, sizeof(g_iso.hello_err), "%s", err);
        atomic_store(&g_iso.hello_rc, -1);
        (void)xtc_notify_signal(g_iso.hello);
        return;   /* a clean exit: TRANSIENT does not retry a start that never worked */
    }
    (void)xtc_exit_self(1);
}

/* The relay's loop. It returns when the supervisor stops (dv_isolate_stop)
 * or gives up: the device process crashed or failed to start more often
 * than its restart budget allows. The second is the hang watchdog's case
 * without isolation: no device is left, so the server exits 70 for the
 * service manager to restart it. */
static void *relay_thread(void *arg) {
    (void)arg;
    (void)xtc_loop_run(g_iso.loop);
    atomic_store(&g_iso.down, 1);
    (void)xtc_notify_signal(g_iso.up);
    if (!atomic_load(&g_iso.stopping) && atomic_load(&g_iso.gen) > 0) {
        DLOG_ERROR("[isolate] the device process failed {} times, more than the 5 restarts a"
                   " minute allows; no device is left: exiting", atomic_load(&g_iso.restarts));
        davros_log_flush();
        _exit(70);
    }
    return NULL;
}

/* ── The proxy ops (parent) ──────────────────────────────────────────── */

static void set_err(char *err, size_t cap, const char *msg) {
    if (err && cap) snprintf(err, cap, "%s", msg);
}

static int px_list(char *buf, size_t cap) {
    IsoHdr h;
    char text[ISO_LIST_MAX] = "";
    if (iso_simple(ISO_LIST, 0, NULL, 0, &h, text, sizeof(text)) != 0) {
        set_err(buf, cap, text);
        return -1;
    }
    set_err(buf, cap, text);
    return (int)h.val[0];
}

static DvDevice *px_open(int index, char *err, size_t err_cap) {
    pthread_mutex_lock(&g_iso.table_mu);
    int d = 0;
    while (d < ISO_MAX_DEVS && g_iso.dev[d].used) d++;
    if (d == ISO_MAX_DEVS) {
        pthread_mutex_unlock(&g_iso.table_mu);
        set_err(err, err_cap, "too many devices for --isolate-engine");
        return NULL;
    }
    DvDevice *dv = &g_iso.dev[d];
    memset(dv, 0, sizeof(*dv));
    dv->used = 1;   /* reserved; the child's open below fills it */
    dv->handle = d;
    dv->index = index;
    pthread_mutex_unlock(&g_iso.table_mu);
    IsoHdr h;
    int64_t v = index;
    char text[ISO_LIST_MAX] = "";
    if (iso_simple(ISO_OPEN, d, &v, 1, &h, text, sizeof(text)) != 0) {
        set_err(err, err_cap, text);
        dv->used = 0;
        return NULL;
    }
    char *nl = strchr(text, '\n');
    if (nl) *nl = '\0';
    snprintf(dv->name, sizeof(dv->name), "%.*s", (int)sizeof(dv->name) - 1, text);
    snprintf(dv->driver, sizeof(dv->driver), "%s", nl ? nl + 1 : "");
    /* The child is the crash domain: a negative size would read as 16 EiB. */
    dv->memory = h.val[0] > 0 ? (size_t)h.val[0] : 0;
    dv->free_bytes = h.val[1] > 0 ? (size_t)h.val[1] : 0;
    dv->host_memory = h.val[2] != 0;
    return dv;
}

static void px_close(DvDevice *d) {
    if (!d) return;
    IsoHdr h;
    (void)iso_simple(ISO_CLOSE, d->handle, NULL, 0, &h, NULL, 0);
    pthread_mutex_lock(&g_iso.table_mu);
    d->used = 0;
    pthread_mutex_unlock(&g_iso.table_mu);
}

static const char *px_device_name(const DvDevice *d) { return d->name; }
static size_t px_device_memory(const DvDevice *d) { return d->memory; }

static const char *px_supported(const DvDevice *d, const Config *cfg, const TransformerWeights *w,
                                const MoEConfig *mc) {
    (void)cfg; (void)w; (void)mc;   /* the child checks its own load of the same model */
    static char why[ISO_ERR_MAX];
    IsoHdr h;
    return iso_simple(ISO_SUPPORTED, d->handle, NULL, 0, &h, why, sizeof(why)) == 0 ? NULL : why;
}

static size_t px_kv_bytes_per_pos(const DvDevice *d, const Config *cfg, const MoEConfig *mc,
                                  int l0, int l1) {
    (void)cfg; (void)mc;
    IsoHdr h;
    int64_t v[2] = { l0, l1 };
    return iso_simple(ISO_KV_BYTES, d->handle, v, 2, &h, NULL, 0) == 0 ? (size_t)h.val[0] : 0;
}

/* The child module's count of a part (part_fixed_bytes), from the child's
 * own load of the model: its weights are the ones the part uploads. No
 * MoE split crosses the process boundary, so a spec with host_ffn is 0. */
static size_t px_part_fixed_bytes(const DvDevice *d, const Config *cfg,
                                  const TransformerWeights *w, const DvPartSpec *spec) {
    (void)cfg; (void)w;
    if (!d || !spec || spec->host_ffn) return 0;
    IsoHdr h;
    int64_t v[6] = { spec->l0, spec->l1, spec->max_seq, spec->max_rows, spec->mc != NULL,
                     spec->attention };
    return iso_simple(ISO_FIXED_BYTES, d->handle, v, 6, &h, NULL, 0) == 0 ? (size_t)h.val[0] : 0;
}

/* Creates the part on the current child; the part's request and mapping
 * stay in the parent, for the next child. */
static int px_part_send(DvPart *p, int shm_fd, char *err, size_t err_cap) {
    IsoHdr h;
    memset(&h, 0, sizeof(h));
    h.op = ISO_PART_CREATE;
    h.handle = p->handle;
    h.val[0] = p->dev;
    size_t rn = 0;
    void *r = iso_call(&h, &p->req, sizeof(p->req), shm_fd, ISO_SETUP_WAIT_NS, &rn);
    char text[ISO_ERR_MAX] = "";
    if (iso_result(r, rn, &h, text, sizeof(text)) != 0) {
        set_err(err, err_cap, text);
        return -1;
    }
    if (h.val[1] != DV_ATTN_HEAD && h.val[1] != DV_ATTN_GQA) {
        set_err(err, err_cap, "the device process named an unknown attention kernel");
        return -1;
    }
    p->memory = h.val[0] > 0 ? (size_t)h.val[0] : 0;
    p->attn = (DvAttention)h.val[1];
    p->gen = atomic_load(&g_iso.gen);
    return 0;
}

/* The part's same_kernel_rows table, copied out of the mapping the child
 * wrote it into, so a live child cannot change the parent's decisions
 * later; each entry within rows .. max_rows, as the op promises. */
static int px_same_rows_copy(DvPart *p) {
    int max = p->req.max_rows;
    p->same_rows = (int *)malloc((size_t)(max + 1) * sizeof(int));
    if (!p->same_rows) return -1;
    p->same_rows[0] = 0;
    for (int r = 1; r <= max; r++) {
        int v = p->shm.same_rows[r];
        p->same_rows[r] = v < r ? r : v > max ? max : v;
    }
    return 0;
}

static DvPart *px_part_create(DvDevice *d, const Config *cfg, const TransformerWeights *w,
                              const DvPartSpec *spec, char *err, size_t err_cap) {
    (void)w;
    if (!d || !cfg || !spec || spec->max_rows < 1) {
        set_err(err, err_cap, "bad part spec");
        return NULL;
    }
    pthread_mutex_lock(&g_iso.table_mu);
    int i = 0;
    while (i < ISO_MAX_PARTS && g_iso.part[i].used) i++;
    if (i == ISO_MAX_PARTS) {
        pthread_mutex_unlock(&g_iso.table_mu);
        set_err(err, err_cap, "too many parts for --isolate-engine");
        return NULL;
    }
    DvPart *p = &g_iso.part[i];
    memset(p, 0, sizeof(*p));
    p->used = 1;
    pthread_mutex_unlock(&g_iso.table_mu);
    p->handle = i;
    p->dev = d->handle;
    if (pipe(p->done_fd) != 0) {
        p->used = 0;
        set_err(err, err_cap, "cannot create the step fence");
        return NULL;
    }
    for (int k = 0; k < 2; k++) {
        (void)fcntl(p->done_fd[k], F_SETFD, FD_CLOEXEC);
        (void)fcntl(p->done_fd[k], F_SETFL, fcntl(p->done_fd[k], F_GETFL) | O_NONBLOCK);
    }
    p->fence_ok = 1;
    IsoPartReq *pr = &p->req;
    *pr = (IsoPartReq){ spec->l0, spec->l1, spec->n_slots, spec->max_seq, spec->max_rows,
                        spec->mc != NULL, cfg->seq_len, cfg->rope_layout, 0, spec->attention };
    size_t bytes = iso_shm_layout(&p->shm, spec->max_rows, cfg->dim, cfg->vocab_size);
    const int shm_fd = iso_shm_create(&p->shm, bytes);
    if (shm_fd < 0) {
        part_fence_close(p);
        p->used = 0;
        set_err(err, err_cap, "cannot create the step buffers");
        return NULL;
    }
    (void)iso_shm_layout(&p->shm, spec->max_rows, cfg->dim, cfg->vocab_size);
    pr->shm_bytes = (int64_t)bytes;
    p->last = spec->l1 == cfg->n_layers;
    p->n_rows = 0;
    int rc = px_part_send(p, shm_fd, err, err_cap);
    close(shm_fd);   /* the child has its own, mapped, or never will */
    if (rc == 0 && px_same_rows_copy(p) != 0) {
        set_err(err, err_cap, "--isolate-engine: out of memory");
        IsoHdr fh;
        (void)iso_simple(ISO_PART_FREE, p->handle, NULL, 0, &fh, NULL, 0);
        rc = -1;
    }
    if (rc != 0) {
        iso_shm_free(&p->shm);
        part_fence_close(p);
        p->used = 0;
        return NULL;
    }
    pthread_mutex_lock(&g_iso.table_mu);
    p->live = 1;
    pthread_mutex_unlock(&g_iso.table_mu);
    return p;
}

static void px_part_free(DvPart *p) {
    if (!p) return;
    IsoHdr h;
    pthread_mutex_lock(&g_iso.table_mu);   /* no replay copies the mapping after this */
    p->live = 0;
    pthread_mutex_unlock(&g_iso.table_mu);
    (void)iso_simple(ISO_PART_FREE, p->handle, NULL, 0, &h, NULL, 0);
    iso_shm_free(&p->shm);
    free((void *)atomic_exchange(&p->done, (uintptr_t)0));
    part_fence_close(p);
    free(p->same_rows);
    p->same_rows = NULL;
    pthread_mutex_lock(&g_iso.table_mu);
    p->used = 0;
    pthread_mutex_unlock(&g_iso.table_mu);
}

static size_t px_part_memory(const DvPart *p) { return p->memory; }

/* Kills the child after a step it did not answer in time, or answered
 * wrongly: its state is unknown (it may still write the mapping). Waits
 * for the relay to see the death, so the step's requests get the engine
 * restart's retryable 503 as after a crash. A child that outlives SIGKILL
 * leaves no device: the server exits 70, as a hung step does without the
 * flag. On the engine's device thread. */
/* Whether the child of generation gen is still the one published (the
 * relay bumps gen before it publishes the next; a handle's address may
 * repeat). */
static int child_still(int gen) {
    return atomic_load(&g_iso.child) && atomic_load(&g_iso.gen) == gen;
}

static void px_kill_failed_child(const char *why) {
    int gen = atomic_load(&g_iso.gen);
    if (!atomic_load(&g_iso.child)) return;
    DLOG_ERROR("[isolate] {}: killing the device process", why);
    int k = dv_isolate_kill_child();
    int64_t end = xtc_clock_mono() + ISO_KILL_WAIT_NS;
    while (k >= 0 && child_still(gen) && xtc_clock_mono() < end)
        (void)xtc_thrd_sleep_ns(10LL * 1000 * 1000);
    if (!child_still(gen)) return;
    DLOG_ERROR("[isolate] the device process did not end after SIGKILL: the device is lost;"
               " exiting");
    davros_log_flush();
    _exit(70);
}

/* Whether the engine can park on a step's fence: libxtc built with accel
 * support (xtc_accel_wait_fence is XTC_E_NOSYS otherwise), probed once as
 * engine.c's fence_path does. */
static int iso_fence_waits(void) {
    static atomic_int waits = -1;
    int w = atomic_load(&waits);
    if (w < 0) {
        w = xtc_accel_wait_fence(-1, 0) != XTC_E_NOSYS;
        atomic_store(&waits, w);
    }
    return w;
}

/* Starts a step: the rows go into the part's mapping and ISO_BEGIN goes to
 * the child, which runs the step to its end and copies the output into the
 * mapping. begin returns at once with *fence_fd a dup of the part's step
 * fence, which the relay makes readable when the child's reply arrives or
 * the child dies, so the caller's device thread is free while the device
 * runs (2-19). end takes the reply. The engine's hang watchdog covers the
 * step from the device job's start until the fence fires (fence_since). */
static int px_begin(DvPart *p, const DvStep *s, int *fence_fd) {
    *fence_fd = -1;
    if (!s || s->n < 1 || s->n > p->req.max_rows) return -1;
    if (!s->tokens && !s->x) return -1;
    if (atomic_load(&p->step_seq)) return -1;   /* one step in flight: end comes first */
    int n = s->n;
    IsoShm *m = &p->shm;
    pthread_mutex_lock(&g_iso.shm_mu);
    if (s->tokens) memcpy(m->tokens, s->tokens, (size_t)n * sizeof(int));
    else memcpy(m->x, s->x, (size_t)n * (size_t)g_iso.spawn.dim * sizeof(float));
    memcpy(m->pos, s->pos, (size_t)n * sizeof(int));
    memcpy(m->slot, s->slot, (size_t)n * sizeof(int));
    if (s->want) memcpy(m->want, s->want, (size_t)n);
    pthread_mutex_unlock(&g_iso.shm_mu);
    /* The output the step must return: every row's hidden state, or after
     * the last part the logits of the rows that want them. */
    int want_rows = n;
    if (p->last && s->want) {
        want_rows = 0;
        for (int r = 0; r < n; r++) want_rows += s->want[r] != 0;
    }
    char drain[16];
    while (read(p->done_fd[0], drain, sizeof(drain)) > 0) {}   /* a stale byte */
    free((void *)atomic_exchange(&p->done, (uintptr_t)0));
    atomic_store(&p->step_dead, 0u);
    /* Where libxtc has no fence waits (macOS by default) the engine waits
     * for a fence with no limit, and a hung child would lose
     * --step-timeout's bound: there the step is returned with no fence,
     * and end waits for its reply, bounded, as a step did before the
     * overlap (2-19). */
    int fd = -1;
    if (iso_fence_waits()) {
        fd = dup(p->done_fd[0]);
        if (fd < 0) return -1;
        (void)fcntl(fd, F_SETFD, FD_CLOEXEC);
    }
    IsoHdr h;
    memset(&h, 0, sizeof(h));
    h.op = ISO_BEGIN;
    h.handle = p->handle;
    h.val[0] = n;
    h.val[1] = s->tokens != NULL;
    h.val[2] = p->last;
    h.val[3] = s->want != NULL;
    h.val[7] = atomic_exchange(&g_iso_fault_armed, 0);
    p->want_rows = want_rows;
    p->step_t0 = xtc_clock_mono();
    if (iso_send(&h, &p->step_seq) != 0) {
        if (fd >= 0) close(fd);
        return -1;
    }
    *fence_fd = fd;
    return 0;
}

/* Takes the part's reply if it is the step `seq`'s; a stale one (a step an
 * earlier end gave up on, delivered late) is dropped. */
static IsoReply *part_take_reply(DvPart *p, unsigned seq) {
    IsoReply *r = (IsoReply *)atomic_exchange(&p->done, (uintptr_t)0);
    if (!r) return NULL;
    IsoHdr h;
    if (r->n >= sizeof(h)) {
        memcpy(&h, r->data, sizeof(h));
        if (h.seq == seq) return r;
    }
    free(r);
    return NULL;
}

/* Waits for the step's reply after its fence (at once when the fence
 * fired; up to --step-timeout plus slack for a caller that did not wait,
 * or a fence waiter that gave up), then checks it as a step's reply. */
static float *px_end(DvPart *p) {
    p->end_failed = 1;   /* until a well-formed reply says the step ran */
    const unsigned seq = atomic_load(&p->step_seq);
    if (!seq) return NULL;   /* no step in flight (a failed begin) */
    IsoReply *r = part_take_reply(p, seq);
    if (!r && atomic_load(&p->step_dead) != seq) {
        struct pollfd pf = { p->done_fd[0], POLLIN, 0 };
        int ms = g_iso.step_wait_ns < 0 ? -1 : (int)(g_iso.step_wait_ns / 1000000);
        int64_t end = xtc_clock_mono() + (int64_t)ms * 1000000;
        while (!(r = part_take_reply(p, seq)) && atomic_load(&p->step_dead) != seq) {
            int left = ms < 0 ? -1 : (int)((end - xtc_clock_mono()) / 1000000);
            if (ms >= 0 && left <= 0) break;
            (void)poll(&pf, 1, left);
            char drain[16];
            while (read(p->done_fd[0], drain, sizeof(drain)) > 0) {}
        }
    }
    const int dead = atomic_load(&p->step_dead) == seq;
    atomic_store(&p->step_seq, 0u);   /* a reply that comes later is dropped */
    DvDevice *d = &g_iso.dev[p->dev];
    atomic_fetch_add(&d->busy_ns, (unsigned long long)(xtc_clock_mono() - p->step_t0));
    atomic_fetch_add(&d->steps, 1);
    if (!r) {
        if (!dead && atomic_load(&g_iso.child))
            px_kill_failed_child("no reply to a step within --step-timeout and the slack");
        return NULL;
    }
    IsoHdr h;
    if (iso_result(r, r->n, &h, NULL, 0) != 0) return NULL;
    if (h.val[0] != p->want_rows) {
        DLOG_ERROR("[isolate] the device process returned {} output rows for a step that wants {}",
                   (long long)h.val[0], p->want_rows);
        px_kill_failed_child("a malformed step reply");
        return NULL;
    }
    p->out_rows = p->want_rows;
    p->end_failed = 0;
    /* A device process's first step is its slowest (a GPU's first dispatch
     * builds its pipelines): logged, to size --step-timeout against it.
     * Timed from when the step reached the process. */
    const int gen = atomic_load(&g_iso.gen);
    if (atomic_exchange(&g_iso.first_step_gen, gen) != gen) {
        int64_t from = p->step_t0;
        const int64_t up = (int64_t)atomic_load(&g_iso.up_at);
        if (up > from) from = up;
        DLOG_INFO("[isolate] device process {}: its first step took {} ms", gen - 1,
                  (long long)((xtc_clock_mono() - from) / 1000000));
    }
    if (p->last && p->out_rows == 0) return NULL;
    return p->shm.out;
}

static int px_set_attention(DvPart *p, DvAttention kind) {
    IsoHdr h;
    int64_t v = kind;
    if (iso_simple(ISO_SET_ATTN, p->handle, &v, 1, &h, NULL, 0) != 0) return -1;
    if (h.val[0] != DV_ATTN_HEAD && h.val[0] != DV_ATTN_GQA) return -1;
    p->attn = (DvAttention)h.val[0];
    return 0;
}

static DvAttention px_attention(const DvPart *p) { return p->attn; }

static void px_busy(const DvDevice *d, unsigned long long *busy_ns, unsigned long long *steps) {
    *busy_ns = atomic_load(&d->busy_ns);
    *steps = atomic_load(&d->steps);
}

static int px_same_kernel_rows(const DvPart *p, int rows) {
    if (rows < 1 || rows > p->req.max_rows) return rows;
    return p->same_rows[rows];
}

static void px_device_driver(const DvDevice *d, char *buf, size_t cap) {
    /* At most 200 characters of the name, so " (isolated)" fits a
     * 256-byte buffer. */
    snprintf(buf, cap, "%.200s (isolated)", d->driver);
}

static int px_device_host_memory(const DvDevice *d) { return d->host_memory; }

/* The device's free memory when it was opened: placement reads it during
 * set-up, before the parts exist, and nothing reads it later. */
static size_t px_device_free(const DvDevice *d) { return d->free_bytes; }

/* ── Start and stop ──────────────────────────────────────────────────── */

int dv_isolate_supported(const char **why) {
    *why = NULL;
    return 1;
}

void dv_isolate_test_fault_arm(void) { atomic_store(&g_iso_fault_armed, 1); }

/* DAVROS_TEST_ISOLATE_DOWN_HOLD_MS: the relay waits this long at
 * davros.isolate.child_down, so the restarted engine's next step always
 * reaches iso_call before the relay lets go (tests/e2e_isolate_engine.sh). */
static void test_down_hold(const char *name, void *user) {
    (void)name;
    (void)xtc_thrd_sleep_ns(*(const int64_t *)user);
}

void dv_isolate_set_engine(xtc_atomic_pid_t *engine_pid, int step_timeout_s) {
    g_iso.step_wait_ns =
        step_timeout_s > 0 ? step_timeout_s * 1000000000LL + ISO_STEP_SLACK_NS : -1;
    g_iso.engine = engine_pid;
}

static int isolate_kill_locked(void) {
    xtc_xproc_t *child = (xtc_xproc_t *)atomic_load(&g_iso.child);
    long pid = child ? xtc_xproc_os_pid(child) : -1;
    if (pid <= 0) return 0;
    /* The same child, killed ISO_KILL_WAIT_NS ago, is still the one
     * running: SIGKILL did not end it (uninterruptible sleep in a driver),
     * and no restart will come. */
    int64_t now = xtc_clock_mono();
    if (atomic_load(&g_iso.killed) != pid) {
        atomic_store(&g_iso.killed_at, now);
        atomic_store(&g_iso.killed, pid);
    } else if (now - atomic_load(&g_iso.killed_at) >= ISO_KILL_WAIT_NS) {
        return -1;
    }
    /* SIGKILL at once: a hung driver call ignores SIGTERM. The relay sees
     * the DOWN and does the rest. DAVROS_TEST_FAULT=child-stuck: the kill
     * is not sent, as if it had no effect. */
    const char *tf = getenv("DAVROS_TEST_FAULT");
    if (!tf || strcmp(tf, "child-stuck") != 0) (void)kill((pid_t)pid, SIGKILL);
    return 1;
}

int dv_isolate_kill_child(void) {
    pthread_mutex_lock(&g_iso.kill_mu);   /* the handle (and the unreaped pid) stay valid */
    int rc = isolate_kill_locked();
    pthread_mutex_unlock(&g_iso.kill_mu);
    return rc;
}

int64_t dv_isolate_live_since(void) {
    return atomic_load(&g_iso.child) ? (int64_t)atomic_load(&g_iso.up_at) : 0;
}

void dv_isolate_stats(int *restarts, int *down) {
    *restarts = atomic_load(&g_iso.restarts);
    *down = atomic_load(&g_iso.down);
}

/* After px_end: whether that step failed, which a NULL end of a step
 * without logits rows cannot show (the child's reply rc carries it). */
static int px_step_failed(DvPart *p) { return p->end_failed; }

static const DvBackendOps g_px_ops = {
    sizeof(DvBackendOps), DV_BACKEND_ABI, NULL,
    px_list, px_open, px_close, px_device_name, px_device_memory,
    px_supported, px_part_create, px_part_free, px_part_memory, px_kv_bytes_per_pos,
    px_begin, px_end, px_set_attention, px_attention, px_busy, px_same_kernel_rows,
    px_device_driver, px_device_host_memory, px_device_free,
    NULL, NULL, NULL, NULL, NULL, NULL,
    px_part_fixed_bytes,   /* NULL in g_iso.ops when the child's module has none */
    NULL, NULL, NULL, NULL,   /* no tensor parallel: --isolate-engine takes one GPU */
    NULL,   /* no MoE split across the process boundary */
    NULL,   /* device_lost: the child ends on a lost device and is started again */
    NULL, NULL, NULL,   /* no KV by position: disk checkpoints stay off with the isolated GPU */
    NULL,   /* enc_scratch_bytes: no encoder across it either */
    px_step_failed,
    NULL,   /* end_ids: the wire carries logits only (greedy rows sample on the host) */
    NULL, NULL,   /* seq_arm, seq_settle: not on the wire (a recurrent model drafts nothing) */
    NULL,   /* part_kernels: not on the wire (unknown) */
};

const DvBackendOps *dv_isolate_start(const char *name, const DvIsolateModel *m, char *err,
                                     size_t err_cap) {
    const char *why;
    if (!dv_isolate_supported(&why)) { set_err(err, err_cap, why); return NULL; }
    if (g_iso.started) {
        set_err(err, err_cap, "--isolate-engine: one isolated device per server");
        return NULL;
    }
    if (!m || !m->model_path || !m->cfg ||
        strlen(m->model_path) >= sizeof(g_iso.spawn.model_path) ||
        strlen(name) >= sizeof(g_iso.spawn.module)) {
        set_err(err, err_cap, "--isolate-engine: bad model or module name");
        return NULL;
    }
    g_iso.started = 1;
    iso_shm_sweep();
    static int64_t hold_ns;
    const char *hold = getenv("DAVROS_TEST_ISOLATE_DOWN_HOLD_MS");
    if (hold && (hold_ns = atoll(hold) * 1000000LL) > 0)
        (void)xtc_inject_attach("davros.isolate.child_down", test_down_hold, &hold_ns);
    IsoSpawn *sp = &g_iso.spawn;
    memset(sp, 0, sizeof(*sp));
    snprintf(sp->model_path, sizeof(sp->model_path), "%s", m->model_path);
    snprintf(sp->module, sizeof(sp->module), "%s", name);
    sp->threads = m->threads > 0 ? m->threads : 1;
    const TnHardwareProfile *hp = tn_hardware_profile_get();
    sp->classifier_fmt = hp ? (int32_t)hp->classifier_fmt : 0;
    sp->classifier_explicit = hp && hp->classifier_explicit;
    snprintf(sp->simd, sizeof(sp->simd), "%s", m->simd_force ? m->simd_force : "");
    sp->attn_kernel = attn_kernel_get();
    sp->attn_tile = attn_tile_get();
    sp->attn_par_min = attn_parallel_min_ctx_get();
    sp->kv_type = kv_strategy_kv_type();
    sp->head_dim = config_head_dim(m->cfg);
    sp->dim = m->cfg->dim;
    sp->n_layers = m->cfg->n_layers;
    sp->vocab_size = m->cfg->vocab_size;
    g_iso.step_wait_ns = -1;   /* until dv_isolate_set_engine */
    /* tests: DAVROS_TEST_ISOLATE_SEQ_FROM starts the request seq there, so a
     * short run crosses the 32-bit wrap (iso_next_seq). */
    const char *seq_from = getenv("DAVROS_TEST_ISOLATE_SEQ_FROM");
    if (seq_from) atomic_store(&g_iso.call.seq, (unsigned)strtoul(seq_from, NULL, 0));
    if (xtc_notify_create(NULL, &g_iso.call.done) != XTC_OK ||
        xtc_notify_create(NULL, &g_iso.hello) != XTC_OK ||
        xtc_notify_create(NULL, &g_iso.up) != XTC_OK || xtc_loop_create(&g_iso.loop) != XTC_OK) {
        set_err(err, err_cap, "--isolate-engine: out of memory");
        return NULL;
    }
    /* TRANSIENT: a relay that ends cleanly (stop, or a first start that
     * failed) stays down; one whose child died is restarted, after
     * 100 ms doubling to 5 s, up to 5 times a minute. */
    static xtc_child_spec_t spec = XTC_CHILD_SPEC_INIT;
    spec.name = "device-process";
    spec.fn = relay_main;
    spec.policy = XTC_RESTART_TRANSIENT;
    spec.restart_delay_ns = 100LL * 1000 * 1000;
    spec.restart_delay_max_ns = 5LL * 1000 * 1000 * 1000;
    xtc_sup_opts_t so = { .size = sizeof(xtc_sup_opts_t) };
    so.strategy = XTC_SUP_ONE_FOR_ONE;
    so.max_restarts = 5;
    so.period_ns = 60LL * 1000 * 1000 * 1000;
    if (xtc_sup_start(g_iso.loop, &so, &spec, 1, &g_iso.sup) != XTC_OK ||
        davros_rt_thread_create(&g_iso.thread, relay_thread, NULL) != 0) {
        set_err(err, err_cap, "--isolate-engine: cannot start the device process's supervisor");
        return NULL;
    }
    if (xtc_notify_wait(g_iso.hello, ISO_START_WAIT_NS + 5LL * 1000 * 1000 * 1000) != XTC_OK ||
        atomic_load(&g_iso.hello_rc) != 1) {
        snprintf(err, err_cap, "--isolate-engine: %s",
                 atomic_load(&g_iso.hello_rc) == -1 ? g_iso.hello_err
                                                    : "the device process did not start");
        return NULL;
    }
    g_iso.ops = g_px_ops;
    if (!atomic_load(&g_iso.hello_fixed)) g_iso.ops.part_fixed_bytes = NULL;
    size_t mn = strlen(g_iso.hello_err);
    if (mn == 0 || mn >= sizeof(g_iso.module)) {
        set_err(err, err_cap, "--isolate-engine: the device process named no module");
        return NULL;
    }
    memcpy(g_iso.module, g_iso.hello_err, mn + 1);
    /* The real module's name, which keys --placement auto's cache and
     * /v1/config's device kind; the CPU backend in a child (tests) is not
     * "cpu" to the batch core, whose CPU parts share the parent's SIMD
     * pool. */
    if (strcmp(g_iso.module, "cpu") == 0)
        snprintf(g_iso.module, sizeof(g_iso.module), "cpu-isolated");
    g_iso.ops.name = g_iso.module;
    xtc_xproc_t *child = (xtc_xproc_t *)atomic_load(&g_iso.child);
    printf("[isolate] the %s device runs in process %ld (--isolate-engine; %s)\n",
           g_iso.ops.name, child ? xtc_xproc_os_pid(child) : -1L,
           iso_fence_waits() ? "steps end on their fence"
                             : "no fence waits: the device thread waits for each step");
    return &g_iso.ops;
}

void dv_isolate_stop(void) {
    if (!g_iso.started || !g_iso.sup) return;
    atomic_store(&g_iso.stopping, 1);
    char stop = ISO_STOP_MSG;
    xtc_pid_t relay = xtc_atomic_pid_load(&g_iso.relay);
    if (!xtc_pid_is_none(relay)) (void)xtc_send(relay, &stop, 1);
    (void)xtc_sup_stop(g_iso.sup);
    pthread_join(g_iso.thread, NULL);
    (void)xtc_sup_join(g_iso.sup, 5LL * 1000 * 1000 * 1000);
    xtc_loop_destroy(g_iso.loop);
    g_iso.sup = NULL;
}

#else /* _WIN32: POSIX shared memory and parent-death polling are not ported. */

int dv_isolate_supported(const char **why) {
    *why = "--isolate-engine runs on Linux, macOS and the BSDs; not on Windows yet";
    return 0;
}
void dv_isolate_register(void) {}
const DvBackendOps *dv_isolate_start(const char *name, const DvIsolateModel *m, char *err,
                                     size_t err_cap) {
    (void)name; (void)m;
    if (err && err_cap) snprintf(err, err_cap, "--isolate-engine is not available on Windows yet");
    return NULL;
}
void dv_isolate_set_engine(xtc_atomic_pid_t *engine_pid, int step_timeout_s) {
    (void)engine_pid;
    (void)step_timeout_s;
}
int dv_isolate_kill_child(void) { return 0; }
int64_t dv_isolate_live_since(void) { return 0; }
void dv_isolate_stats(int *restarts, int *down) { *restarts = 0; *down = 0; }
void dv_isolate_test_fault_arm(void) {}
void dv_isolate_stop(void) {}

#endif
