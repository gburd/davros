/*
 * ov/ov_backend.c: the Intel NPU (or any OpenVINO device) as a prefill
 * backend module, davros-openvino (docs/design/npu-openvino.md, ROADMAP
 * 5.7). Built only into davros-openvino.dll / .so (CMake
 * -DDAVROS_OPENVINO_DIR=<runtime>); its one exported symbol is
 * DV_BACKEND_ENTRY_SYMBOL. It links openvino_c and nothing of davros: the
 * model-format helpers come from DvHost.
 *
 * A part is a prefill part (DvBackendOps.prefill_begin): it keeps no KV and
 * runs prompt chunks of one sequence, C rows at a time, through every layer
 * as one static graph (ov/ov_graph.h). The past a chunk attends to is a
 * graph input of fixed length P, so the part keeps one compiled graph per
 * P: 0 (a chunk at position 0) and the powers of two from C up to the
 * context. A chunk at pos0 runs on the smallest P >= pos0, its unused past
 * masked. The NPU compiles a graph in seconds to minutes (SmolLM2-1.7B:
 * 15 minutes and more the first time), so the graphs are made on a thread
 * of their own and prefill_begin answers 1 (run the chunk elsewhere) for a
 * P that is not ready yet: the server starts at once and serves from the
 * CPU until the NPU is ready. Compiled graphs are kept in the davros cache
 * (blob_path): the thread first loads every graph the cache holds, at
 * normal priority, then compiles the rest at idle priority, smallest P
 * first.
 *
 * Completion: prefill_begin starts the request (ov_infer_request_start_async)
 * and hands the host its wait (chunk_wait, through DvHost.wait_offload):
 * the engine runs it on libxtc's blocking pool while the device thread
 * goes on, and calls prefill_end once it returned, which then only
 * collects. A caller that does not take the wait (tests, a host that
 * cannot) gets the old way: prefill_end waits (ov_infer_request_wait_for)
 * on the device thread. OpenVINO completes on its own thread, with no fd
 * to poll on Windows, so there is no fence fd.
 */
#include "backend/backend.h"
#include "ov/ov_cache.h"
#include "ov/ov_graph.h"

#include <ctype.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include <direct.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/syscall.h>
#endif
#endif

/* Last: on Windows it defines BOOLEAN as its own enumerator, which breaks
 * <windows.h> included after it. */
#include <openvino/c/openvino.h>

#define OVB_MAX_GRAPHS 16
#define OVB_WAIT_MS    (120 * 1000)
#define OVB_CACHE_MB   (32 * 1024)

static const DvHost *g_host;

/* ── Small portable pieces (the module links nothing of davros) ──────── */

static unsigned long long now_ns(void) {
#if defined(_WIN32)
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (unsigned long long)((double)c.QuadPart * 1e9 / (double)f.QuadPart);
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (unsigned long long)ts.tv_sec * 1000000000ull + (unsigned long long)ts.tv_nsec;
#endif
}

/* 1 when a and b are the same name in any case ("npu" is "NPU"). */
static int same_name(const char *a, const char *b) {
    for (; *a && *b; a++, b++)
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) return 0;
    return *a == *b;
}

static void set_err(char *err, size_t cap, const char *what) {
    if (err && cap) snprintf(err, cap, "%s", what);
}

/* what plus OpenVINO's last message into err. */
static void ov_err(char *err, size_t cap, const char *what) {
    const char *m = ov_get_last_err_msg();
    if (err && cap) snprintf(err, cap, "%s: %s", what, m && *m ? m : "failed");
}

static void make_dir(const char *p) {
#if defined(_WIN32)
    (void)_mkdir(p);
#else
    (void)mkdir(p, 0755);
#endif
}

/* The compiled graphs' cache: $DAVROS_CACHE_DIR/openvino, else
 * $XDG_CACHE_HOME/davros/openvino, else ~/.cache/davros/openvino
 * (%LOCALAPPDATA%\davros\openvino on Windows), as the rest of davros
 * places its caches. Creates the directories. "" when none applies.
 * Its size is capped by evict_blobs(). */
static void cache_dir(char *out, size_t cap) {
    const char *d;
    out[0] = '\0';
    if ((d = getenv("DAVROS_CACHE_DIR")) && *d) {
        make_dir(d);
        snprintf(out, cap, "%s/openvino", d);
    } else if ((d = getenv("XDG_CACHE_HOME")) && *d) {
        snprintf(out, cap, "%s/davros", d);
        make_dir(out);
        snprintf(out, cap, "%s/davros/openvino", d);
#if defined(_WIN32)
    } else if ((d = getenv("LOCALAPPDATA")) && *d) {
        snprintf(out, cap, "%s/davros", d);
        make_dir(out);
        snprintf(out, cap, "%s/davros/openvino", d);
#endif
    } else if ((d = getenv("HOME")) && *d) {
        snprintf(out, cap, "%s/.cache", d);
        make_dir(out);
        snprintf(out, cap, "%s/.cache/davros", d);
        make_dir(out);
        snprintf(out, cap, "%s/.cache/davros/openvino", d);
    }
    if (out[0]) make_dir(out);
}

/* A read-only mapping of a whole file. */
typedef struct {
    void  *p;
    size_t n;
#if defined(_WIN32)
    HANDLE file, map;
#endif
} FileMap;

/* Maps path; 0, or -1 when it is absent or cannot be mapped. */
static int map_file(const char *path, FileMap *m) {
    memset(m, 0, sizeof(*m));
#if defined(_WIN32)
    m->file = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, NULL, OPEN_EXISTING,
                          FILE_ATTRIBUTE_NORMAL, NULL);
    if (m->file == INVALID_HANDLE_VALUE) return -1;
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(m->file, &sz) || sz.QuadPart <= 0 ||
        !(m->map = CreateFileMappingA(m->file, NULL, PAGE_READONLY, 0, 0, NULL)) ||
        !(m->p = MapViewOfFile(m->map, FILE_MAP_READ, 0, 0, 0))) {
        if (m->map) CloseHandle(m->map);
        CloseHandle(m->file);
        memset(m, 0, sizeof(*m));
        return -1;
    }
    m->n = (size_t)sz.QuadPart;
#else
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    void *p = fstat(fd, &st) == 0 && st.st_size > 0
            ? mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0) : MAP_FAILED;
    close(fd);
    if (p == MAP_FAILED) return -1;
    m->p = p;
    m->n = (size_t)st.st_size;
#endif
    return 0;
}

static void unmap_file(FileMap *m) {
    if (!m->p) return;
#if defined(_WIN32)
    UnmapViewOfFile(m->p);
    CloseHandle(m->map);
    CloseHandle(m->file);
#else
    munmap(m->p, m->n);
#endif
    memset(m, 0, sizeof(*m));
}

/* Renames tmp over dst. 0, or -1. */
static int replace_file(const char *tmp, const char *dst) {
#if defined(_WIN32)
    return MoveFileExA(tmp, dst, MOVEFILE_REPLACE_EXISTING) ? 0 : -1;
#else
    return rename(tmp, dst);
#endif
}

static int self_pid(void) {
#if defined(_WIN32)
    return (int)GetCurrentProcessId();
#else
    return (int)getpid();
#endif
}

/* 1 when a file can be created in dir. */
static int dir_writable(const char *dir) {
    char probe[1100];
    snprintf(probe, sizeof(probe), "%s/.probe-%d", dir, self_pid());
    FILE *f = fopen(probe, "wb");
    if (!f) return 0;
    int ok = fputc(1, f) != EOF;
    ok &= fclose(f) == 0;
    remove(probe);
    return ok;
}

/* Two 64-bit lanes over n bytes, 8 at a time: the blob key (blob_path).
 * Not a cryptographic hash: it names a cache file, it does not defend one. */
static void hash2(uint64_t h[2], const void *data, size_t n) {
    const unsigned char *b = (const unsigned char *)data;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        memcpy(&w, b + i, 8);
        h[0] = (h[0] ^ w) * 0x9E3779B97F4A7C15ull;
        h[0] ^= h[0] >> 29;
        h[1] = (h[1] + w) * 0xC2B2AE3D27D4EB4Full;
        h[1] ^= h[1] >> 31;
    }
    for (; i < n; i++) {
        h[0] = (h[0] ^ b[i]) * 0x100000001B3ull;
        h[1] = (h[1] + b[i]) * 0x9E3779B97F4A7C15ull;
    }
    h[0] ^= (uint64_t)n;
    h[1] += (uint64_t)n;
}

/* ── Device ──────────────────────────────────────────────────────────── */

struct DvDevice {
    ov_core_t         *core;
    /* 1 while a part's compile thread uses the core past part_free (its
     * compile could not be stopped): close leaves the device to it. */
    atomic_int         orphans;
    atomic_int         closed;
    char               name[64];      /* the OpenVINO device: "NPU", "GPU.0", "CPU" */
    char               full[160];     /* its full name */
    char               cache[1024];
    char               driver[256];       /* ovb_device_driver: part of every blob's key */
    int                cache_ok;          /* cache[] can be written */
    unsigned long long cache_cap;         /* bytes its .ovblob files may take (0: no cap) */
    int                compile_threads;   /* the device takes COMPILATION_NUM_THREADS (the NPU) */
    atomic_ullong      busy_ns, steps;
};

static void ovb_device_driver(const DvDevice *d, char *buf, size_t cap);

/* The OpenVINO devices, in OpenVINO's order; -1 with the reason in buf. */
static int ovb_list(char *buf, size_t cap) {
    ov_core_t *core = NULL;
    if (ov_core_create(&core) != OK) {
        ov_err(buf, cap, "ov_core_create");
        return -1;
    }
    ov_available_devices_t devs = { 0 };
    if (ov_core_get_available_devices(core, &devs) != OK) {
        ov_err(buf, cap, "ov_core_get_available_devices");
        ov_core_free(core);
        return -1;
    }
    size_t len = 0;
    if (buf && cap) buf[0] = '\0';
    for (size_t i = 0; i < devs.size && buf && len < cap; i++) {
        char *full = NULL;
        (void)ov_core_get_property(core, devs.devices[i], ov_property_key_device_full_name, &full);
        int k = snprintf(buf + len, cap - len, "%zu: %s %s (openvino)\n", i, devs.devices[i],
                         full ? full : "");
        if (full) ov_free(full);
        if (k > 0) len += (size_t)k;
    }
    int n = (int)devs.size;
    ov_available_devices_free(&devs);
    ov_core_free(core);
    return n;
}

/* index -1: the NPU (the device this module is for); else OpenVINO's
 * device index (ovb_list). DAVROS_OV_DEVICE=<name> overrides both (CPU, GPU:
 * the same graph on another OpenVINO device, for checking; the name in any
 * case, said at start). */
static DvDevice *ovb_open(int index, char *err, size_t err_cap) {
    DvDevice *d = (DvDevice *)calloc(1, sizeof(*d));
    if (!d) { set_err(err, err_cap, "out of memory"); return NULL; }
    if (ov_core_create(&d->core) != OK) {
        ov_err(err, err_cap, "ov_core_create");
        free(d);
        return NULL;
    }
    ov_available_devices_t devs = { 0 };
    if (ov_core_get_available_devices(d->core, &devs) != OK) {
        ov_err(err, err_cap, "ov_core_get_available_devices");
        ov_core_free(d->core);
        free(d);
        return NULL;
    }
    const char *want = getenv("DAVROS_OV_DEVICE");
    for (size_t i = 0; i < devs.size && !d->name[0]; i++) {
        const char *n = devs.devices[i];
        int pick = want && *want ? same_name(n, want)
                 : index < 0 ? strncmp(n, "NPU", 3) == 0 : (size_t)index == i;
        if (pick) snprintf(d->name, sizeof(d->name), "%s", n);
    }
    ov_available_devices_free(&devs);
    if (!d->name[0]) {
        snprintf(err, err_cap, "OpenVINO lists no %s device (davros --list-devices shows what it has)",
                 want && *want ? want : index < 0 ? "NPU" : "such");
        ov_core_free(d->core);
        free(d);
        return NULL;
    }
    if (want && *want)
        fprintf(stderr, "[openvino] DAVROS_OV_DEVICE=%s: using OpenVINO's %s device, not the one --device "
                "names\n", want, d->name);
    char *full = NULL;
    if (ov_core_get_property(d->core, d->name, ov_property_key_device_full_name, &full) == OK && full) {
        snprintf(d->full, sizeof(d->full), "%s", full);
        ov_free(full);
    } else {
        snprintf(d->full, sizeof(d->full), "%s", d->name);
    }
    cache_dir(d->cache, sizeof(d->cache));
    d->cache_ok = d->cache[0] && dir_writable(d->cache);
    /* The cache's cap (row 5-50): --device-cache-mb through the host
     * (DvHost.device_cache_bytes, ABI 23), else OVB_CACHE_MB, about two
     * SmolLM2-1.7B models with all their graphs (one is 5 graphs of 3.3 GB
     * on the NPU). The checks keep the default where a host has no field:
     * this module's entry refuses a host older than ABI 23
     * (dv_host_refused), so here they only guard a damaged table. */
    uint64_t cap = 0;
    if (g_host->abi >= DV_ABI_DEVICE_CACHE &&
        g_host->size >= offsetof(DvHost, device_cache_bytes) + sizeof(g_host->device_cache_bytes) &&
        g_host->device_cache_bytes)
        cap = g_host->device_cache_bytes();
    d->cache_cap = cap == UINT64_MAX ? 0 : cap ? cap : (unsigned long long)OVB_CACHE_MB << 20;
    ovb_device_driver(d, d->driver, sizeof(d->driver));
    char *sup = NULL;
    if (ov_core_get_property(d->core, d->name, ov_property_key_supported_properties, &sup) == OK && sup) {
        d->compile_threads = strstr(sup, "COMPILATION_NUM_THREADS") != NULL;
        ov_free(sup);
    }
    return d;
}

static void ovb_close(DvDevice *d) {
    if (!d) return;
    atomic_store(&d->closed, 1);
    if (atomic_load(&d->orphans) > 0) return;   /* the last orphaned compile thread frees it */
    ov_core_free(d->core);
    free(d);
}

static const char *ovb_device_name(const DvDevice *d) { return d->full; }

/* The plugin's build and, where the device reports one (the NPU), its
 * driver version: what decides the device's arithmetic, so the server keys
 * the KV the device computes by it (GenerationParams.kv_dev). */
static void ovb_device_driver(const DvDevice *d, char *buf, size_t cap) {
    char plugin[128] = "", drv[64] = "";
    ov_core_version_list_t vl = { 0 };
    if (ov_core_get_versions_by_device_name(d->core, d->name, &vl) == OK && vl.size > 0 &&
        vl.versions[0].version.buildNumber)
        snprintf(plugin, sizeof(plugin), "%s", vl.versions[0].version.buildNumber);
    ov_core_versions_free(&vl);
    char *v = NULL;
    if (ov_core_get_property(d->core, d->name, "NPU_DRIVER_VERSION", &v) == OK && v)
        snprintf(drv, sizeof(drv), "%s", v);
    if (v) ov_free(v);
    snprintf(buf, cap, "OpenVINO %s%s%s", plugin[0] ? plugin : "unknown", drv[0] ? " driver " : "",
             drv);
}
static size_t ovb_device_memory(const DvDevice *d) { (void)d; return 0; }   /* host RAM */

static const char *ovb_supported(const DvDevice *d, const Config *cfg, const TransformerWeights *w,
                                 const MoEConfig *mc) {
    (void)d;
    return ov_graph_supported(cfg, w, mc);
}

/* ── Parts ───────────────────────────────────────────────────────────── */

/* One compiled graph: C rows reading P past positions. */
typedef struct {
    int                  P;
    ov_compiled_model_t *cm;
    ov_infer_request_t  *rq;
    /* The IR's weights buffer. The graph's constants are views of it
     * (ov_tensor_create_from_host_ptr), and OpenVINO's CPU plugin keeps
     * reading them after compiling: on the CPU plugin it lives as long as
     * the graph. Other plugins copy the constants into the compiled model
     * (the NPU's does), so there it is freed once the compile returns; a
     * graph loaded from the cache never holds one. */
    OvIr                 ir;
    /* A graph loaded from the cache: its file, mapped. ov_core_import_model
     * wraps the bytes in an ov::Tensor without copying them, and a plugin
     * may keep reading them (OpenVINO's CPU plugin does: unmapped after the
     * import, every chunk's output was wrong), so the mapping lives as long
     * as the graph. */
    FileMap              blob;
    char                 file[64];   /* its cache file's name (blob_path), "" until known */
    atomic_int           ready;      /* 1 once compiled; 2 when its compile failed */
    double               compile_s;
} Graph;

struct DvPart {
    DvDevice                 *d;
    const Config             *cfg;
    const TransformerWeights *w;
    int                       C, max_seq, n_graphs;
    Graph                     g[OVB_MAX_GRAPHS];
    float                    *freq;           /* RoPE base frequencies [hd / 2] */
    float                    *cq, *sq, *ck, *sk, *mask;   /* input staging */
    float                    *out;            /* [C][dim] the chunk's hidden states */
    Graph                    *run;            /* the graph of the chunk in flight */
    DvPrefill                 cur;
    unsigned long long        t_begin;
    unsigned long long        t_done;         /* when chunk_wait saw the chunk finish */
    int                       host_waits;     /* the host took run's wait (chunk_wait) */
    atomic_int                stop;           /* part_free: the compile thread ends */
    /* The compile thread is inside a graph's compile, which OpenVINO's C
     * API cannot stop; part_free then hands the part to the thread
     * (orphan) instead of waiting, and the thread frees it. */
    atomic_int                compiling;      /* 1 inside a compile; 2 once part_free gave up on it */
#if defined(_WIN32)
    HANDLE                    thr;
#else
    pthread_t                 thr;
#endif
    int                       have_thr;
};

/* Builds graph g's IR into g->ir: its XML into *xml (caller frees). 0, or
 * -1 with the reason in err. */
static int build_ir(DvPart *p, Graph *g, char **xml, size_t *xml_len, char *err, size_t cap) {
    memset(&g->ir, 0, sizeof(g->ir));
    if (ov_graph_build(&g->ir, p->cfg, p->w, p->C, g->P, g_host->dequant, err, cap) != 0) return -1;
    if (!(*xml = ovir_finish(&g->ir, xml_len))) {
        set_err(err, cap, "out of memory");
        return -1;
    }
    return 0;
}

/* Graph g's file in the cache: <cache>/<16 hex>-<16 hex>.ovblob, the key a
 * hash of what decides the compiled graph: the IR (XML and weights), the
 * device and its plugin and driver versions (ovb_device_driver) and the
 * compile properties that change the result (none today; the thread count
 * does not). "" with no cache directory. Records the file's name in g. */
static void blob_path(const DvPart *p, Graph *g, const char *xml, size_t xml_len, char *out,
                      size_t cap) {
    uint64_t h[2] = { 0x243F6A8885A308D3ull, 0x13198A2E03707344ull };
    hash2(h, xml, xml_len);
    hash2(h, g->ir.w, g->ir.w_n);
    hash2(h, p->d->name, strlen(p->d->name));
    hash2(h, p->d->driver, strlen(p->d->driver));
    snprintf(g->file, sizeof(g->file), "%016llx-%016llx.ovblob", (unsigned long long)h[0],
             (unsigned long long)h[1]);
    out[0] = '\0';
    if (p->d->cache[0]) snprintf(out, cap, "%s/%s", p->d->cache, g->file);
}

/* The cache's least recently used graphs out until its .ovblob files take
 * at most the device's cap (ov_cache_evict), never one of part p's own
 * graphs: a loaded graph's file stays mapped, and the next start wants
 * the others again. */
static void evict_blobs(const DvPart *p) {
    const char *keep[OVB_MAX_GRAPHS];
    int n = 0;
    if (!p->d->cache_ok || !p->d->cache_cap) return;
    for (int i = 0; i < p->n_graphs; i++)
        if (p->g[i].file[0]) keep[n++] = p->g[i].file;
    (void)ov_cache_evict(p->d->cache, p->d->cache_cap, keep, n);
}

/* The parts of making graph g after its compiled model g->cm exists: the
 * infer request, and zeros in its past inputs (a masked position still
 * enters the attention; a NaN there would spread). 0, or -1. */
static int graph_finish(DvPart *p, Graph *g, char *err, size_t cap) {
    if (ov_compiled_model_create_infer_request(g->cm, &g->rq) != OK) {
        ov_err(err, cap, "infer request");
        return -1;
    }
    for (int i = 0; g->P && i < 2 * p->cfg->n_layers; i++) {
        ov_tensor_t *t = NULL;
        void *dst = NULL;
        size_t bytes = 0;
        if (ov_infer_request_get_input_tensor_by_index(g->rq, OV_GRAPH_IN_PAST + (size_t)i, &t) != OK ||
            ov_tensor_data(t, &dst) != OK || ov_tensor_get_byte_size(t, &bytes) != OK || !dst) {
            ov_tensor_free(t);
            ov_err(err, cap, "past input");
            return -1;
        }
        memset(dst, 0, bytes);
        ov_tensor_free(t);
    }
    return 0;
}

/* Prints how graph g became ready (how: "from the cache", "compiled") or
 * why it failed, and publishes it. */
static void graph_done(DvPart *p, Graph *g, int rc, const char *how, const char *err) {
    if (rc == 0)
        fprintf(stderr, "[openvino] %s: prompt-chunk graph (%d rows, past %d) ready in %.1f s (%s)\n",
                p->d->name, p->C, g->P, g->compile_s, how);
    else
        fprintf(stderr, "[openvino] %s: prompt-chunk graph (%d rows, past %d) failed: %s\n",
                p->d->name, p->C, g->P, err);
    atomic_store(&g->ready, rc == 0 ? 1 : 2);
}

/* Graph g from its cache file, if the cache has it: 1 when loaded (ready),
 * 0 when not there (or unreadable: compile it then), with g->ir built
 * either way only while it is needed. */
static int load_blob(DvPart *p, Graph *g) {
    char err[256] = "", *xml = NULL, path[1200] = "";
    size_t xml_len = 0;
    unsigned long long t0 = now_ns();
    if (build_ir(p, g, &xml, &xml_len, err, sizeof(err)) != 0) {
        free(xml);
        ovir_free(&g->ir);
        return 0;   /* the compile reports it */
    }
    blob_path(p, g, xml, xml_len, path, sizeof(path));
    free(xml);
    /* The key is computed; the IR is rebuilt if the graph must compile. */
    ovir_free(&g->ir);
    if (!path[0] || map_file(path, &g->blob) != 0) return 0;
    int ok = ov_core_import_model(p->d->core, (const char *)g->blob.p, g->blob.n, p->d->name, &g->cm) == OK;
    if (ok && graph_finish(p, g, err, sizeof(err)) != 0) ok = 0;
    if (!ok) {
        fprintf(stderr, "[openvino] %s: cached graph %s did not load (%s); compiling it\n", p->d->name, path,
                err[0] ? err : ov_get_last_err_msg());
        if (g->rq) ov_infer_request_free(g->rq);
        if (g->cm) ov_compiled_model_free(g->cm);
        g->rq = NULL;
        g->cm = NULL;
        unmap_file(&g->blob);
        return 0;
    }
    g->compile_s = (double)(now_ns() - t0) * 1e-9;
    ov_cache_touch(path);
    graph_done(p, g, 0, "loaded from the cache", NULL);
    return 1;
}

/* Builds and compiles graph g of part p, then writes it to the cache.
 * 0, or -1 (g->ready 2). */
static int compile_graph(DvPart *p, Graph *g) {
    char err[256] = "", *xml = NULL, path[1200] = "";
    size_t xml_len = 0;
    unsigned long long t0 = now_ns();
    ov_model_t *model = NULL;
    ov_tensor_t *wt = NULL;
    int rc = -1;
    if (build_ir(p, g, &xml, &xml_len, err, sizeof(err)) != 0) goto out;
    blob_path(p, g, xml, xml_len, path, sizeof(path));
    int64_t wd = (int64_t)g->ir.w_n;
    ov_shape_t ws;
    if (ov_shape_create(1, &wd, &ws) != OK) { ov_err(err, sizeof(err), "shape"); goto out; }
    ov_status_e st = ov_tensor_create_from_host_ptr(U8, ws, g->ir.w, &wt);
    ov_shape_free(&ws);
    if (st != OK) { ov_err(err, sizeof(err), "weights tensor"); goto out; }
    if (ov_core_read_model_from_memory_buffer(p->d->core, xml, xml_len, wt, &model) != OK) {
        ov_err(err, sizeof(err), "read the graph");
        goto out;
    }
    /* At most COMPILATION_NUM_THREADS threads for the compiler
     * (DAVROS_OV_COMPILE_THREADS, default 1) where the device takes it:
     * the NPU's compiler runs on the CPU's cores, and the CPU serves
     * meanwhile. */
    const char *ct = getenv("DAVROS_OV_COMPILE_THREADS");
    ov_property_t props[1];
    size_t np = 0;
    if (p->d->compile_threads) { props[np].key = "COMPILATION_NUM_THREADS"; props[np++].value = ct && *ct ? ct : "1"; }
    if (ov_core_compile_model_props(p->d->core, model, p->d->name, np, props, &g->cm) != OK) {
        ov_err(err, sizeof(err), "compile");
        goto out;
    }
    if (graph_finish(p, g, err, sizeof(err)) != 0) goto out;
    rc = 0;
    if (strncmp(p->d->name, "CPU", 3) != 0) ovir_free(&g->ir);   /* the plugin made its own copy */
    /* Into the cache, through a temporary file renamed over the name, so
     * a reader never maps half a blob. */
    if (path[0] && p->d->cache_ok) {
        char tmp[1300];
        snprintf(tmp, sizeof(tmp), "%s.%d.tmp", path, self_pid());
        if (ov_compiled_model_export_model(g->cm, tmp) != OK || replace_file(tmp, path) != 0) {
            fprintf(stderr, "[openvino] %s: could not write graph %s to the cache (%s); the next start "
                    "compiles it again\n", p->d->name, path, ov_get_last_err_msg());
            remove(tmp);
        }
        evict_blobs(p);
    }
out:
    ov_model_free(model);
    ov_tensor_free(wt);
    free(xml);
    if (rc != 0) ovir_free(&g->ir);
    g->compile_s = (double)(now_ns() - t0) * 1e-9;
    graph_done(p, g, rc, "compiled", err);
    return rc;
}

static void part_release(DvPart *p);

/* The compile thread. Loading a cached graph is light work, compiling one
 * is heavy (the NPU's compiler runs on the CPU), so the thread first loads
 * every graph the cache holds at normal priority, then drops to the
 * lowest priority and compiles the rest, smallest past first, so the
 * CPU's serving threads win the cores (a 15 minute SmolLM2-1.7B compile
 * at normal priority slowed CPU decode from 8 to 0.12 tok/s on a Core
 * Ultra 7 258V; cached graphs loaded at idle priority took 106-261 s each
 * instead of 0.4 s). */
#if defined(_WIN32)
static DWORD WINAPI compile_main(LPVOID arg) {
#else
static void *compile_main(void *arg) {
#endif
    DvPart *p = (DvPart *)arg;
    for (int i = 0; i < p->n_graphs && !atomic_load(&p->stop); i++) (void)load_blob(p, &p->g[i]);
#if defined(_WIN32)
    (void)SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_IDLE);
#elif defined(__linux__)
    /* Linux nice values are per thread. */
    (void)setpriority(PRIO_PROCESS, (id_t)syscall(SYS_gettid), 19);
#endif
    for (int i = 0; i < p->n_graphs && !atomic_load(&p->stop); i++) {
        if (atomic_load(&p->g[i].ready)) continue;
        atomic_store(&p->compiling, 1);
        int rc = atomic_load(&p->stop) ? 0 : compile_graph(p, &p->g[i]);
        /* part_free may have given up on this thread meanwhile (orphan):
         * the part is then this thread's to free. */
        int expect = 1;
        if (!atomic_compare_exchange_strong(&p->compiling, &expect, 0)) {
            part_release(p);
            break;
        }
        if (rc != 0 && i == 0) break;   /* the first failed: the rest will */
    }
#if defined(_WIN32)
    return 0;
#else
    return NULL;
#endif
}

/* Shutdown (and a server reset) must not wait for a compile: one NPU
 * graph of SmolLM2-1.7B takes 15-35 minutes, and OpenVINO's C API cannot
 * stop it. So a part whose compile thread is inside a compile is handed to
 * that thread, which frees it (and, if the device was closed meanwhile,
 * the device) when the compile returns; the process usually exits first.
 * A thread between graphs, or done, is joined. */
static void ovb_part_free(DvPart *p) {
    if (!p) return;
    atomic_store(&p->stop, 1);
    if (p->have_thr) {
        int expect = 1;
        if (atomic_compare_exchange_strong(&p->compiling, &expect, 2)) {
            atomic_fetch_add(&p->d->orphans, 1);
            fprintf(stderr, "[openvino] %s: not waiting for the graph being compiled; it is dropped\n",
                    p->d->name);
#if defined(_WIN32)
            CloseHandle(p->thr);
#else
            pthread_detach(p->thr);
#endif
            return;
        }
#if defined(_WIN32)
        WaitForSingleObject(p->thr, INFINITE);
        CloseHandle(p->thr);
#else
        pthread_join(p->thr, NULL);
#endif
    }
    part_release(p);
}

/* Frees part p's graphs and buffers (its thread is done or is the caller). */
static void part_release(DvPart *p) {
    for (int i = 0; i < p->n_graphs; i++) {
        if (p->g[i].rq) ov_infer_request_free(p->g[i].rq);
        if (p->g[i].cm) ov_compiled_model_free(p->g[i].cm);
        ovir_free(&p->g[i].ir);
        unmap_file(&p->g[i].blob);
    }
    free(p->freq); free(p->cq); free(p->sq); free(p->ck); free(p->sk); free(p->mask);
    free(p->out);
    DvDevice *d = p->d;
    int orphaned = atomic_load(&p->compiling) == 2;
    free(p);
    /* The last orphaned thread of a closed device frees it (ovb_close). */
    if (orphaned && atomic_fetch_sub(&d->orphans, 1) == 1 && atomic_load(&d->closed)) {
        ov_core_free(d->core);
        free(d);
    }
}

/* A prefill part of every layer: C = spec->max_rows rows a chunk, graphs
 * for past 0, C, 2C, 4C, ... below max_seq, and max_seq. The graphs
 * compile on the part's thread; part_create returns at once. */
static DvPart *ovb_part_create(DvDevice *d, const Config *cfg, const TransformerWeights *w,
                               const DvPartSpec *spec, char *err, size_t err_cap) {
    if (!spec || spec->l0 != 0 || spec->l1 != cfg->n_layers || spec->max_rows < 1 || spec->max_seq < 1) {
        set_err(err, err_cap, "an OpenVINO part holds every layer");
        return NULL;
    }
    const char *why = ov_graph_supported(cfg, w, spec->mc);
    if (why) { set_err(err, err_cap, why); return NULL; }
    DvPart *p = (DvPart *)calloc(1, sizeof(*p));
    if (!p) { set_err(err, err_cap, "out of memory"); return NULL; }
    p->d = d;
    p->cfg = cfg;
    p->w = w;
    p->C = spec->max_rows;
    p->max_seq = spec->max_seq;
    /* Step 1: the graphs' pasts: 0, then C, 2C, 4C, ... below max_seq,
     * then max_seq itself, so a chunk at any position has one (a cached
     * prefix can start a chunk anywhere). */
    p->g[p->n_graphs++].P = 0;
    for (int P = p->C; P < p->max_seq && p->n_graphs < OVB_MAX_GRAPHS - 1; P *= 2) p->g[p->n_graphs++].P = P;
    if (p->max_seq > p->C) p->g[p->n_graphs++].P = p->max_seq;
    int P_max = p->g[p->n_graphs - 1].P;
    /* Step 2: staging for the inputs and the output. */
    const int hd = cfg->dim / cfg->n_heads, half = hd / 2;
    const size_t C = (size_t)p->C, qw = (size_t)cfg->n_heads * hd, kw = (size_t)cfg->n_kv_heads * hd;
    p->freq = (float *)malloc((size_t)half * sizeof(float));
    p->cq = (float *)malloc(C * qw * sizeof(float));
    p->sq = (float *)malloc(C * qw * sizeof(float));
    p->ck = (float *)malloc(C * kw * sizeof(float));
    p->sk = (float *)malloc(C * kw * sizeof(float));
    p->mask = (float *)malloc(C * ((size_t)P_max + C) * sizeof(float));
    p->out = (float *)malloc(C * (size_t)cfg->dim * sizeof(float));
    if (!p->freq || !p->cq || !p->sq || !p->ck || !p->sk || !p->mask || !p->out) {
        set_err(err, err_cap, "out of memory");
        ovb_part_free(p);
        return NULL;
    }
    g_host->rope_freqs(p->freq, hd, cfg->rope_theta, cfg->rope_freq_factors, cfg->rope_n_freq_factors);
    /* Step 3: compile in the background. */
#if defined(_WIN32)
    p->thr = CreateThread(NULL, 0, compile_main, p, 0, NULL);
    p->have_thr = p->thr != NULL;
#else
    p->have_thr = pthread_create(&p->thr, NULL, compile_main, p) == 0;
#endif
    if (!p->have_thr) {
        set_err(err, err_cap, "cannot start the compile thread");
        ovb_part_free(p);
        return NULL;
    }
    fprintf(stderr, "[openvino] %s: compiling %d prompt-chunk graph%s (%d rows; past up to %d) in the "
            "background; cache %s\n", d->name, p->n_graphs, p->n_graphs == 1 ? "" : "s", p->C, P_max,
            d->cache[0] ? d->cache : "(none)");
    if (!d->cache[0] || !d->cache_ok)
        fprintf(stderr, "[openvino] %s: warning: the cache %s%s cannot be written: every start compiles "
                "the graphs again (set DAVROS_CACHE_DIR to a writable directory)\n", d->name,
                d->cache[0] ? d->cache : "directory", d->cache[0] ? "" : " (none found)");
    return p;
}

/* Host bytes the part holds now, as far as the module knows them: its
 * staging, the IR weights it keeps (CPU plugin), the mapped cache files of
 * loaded graphs, and each ready graph's past K and V inputs (2 L n_kv P hd
 * floats). What a plugin allocates inside a compiled model (its own copy
 * of the weights: about one cache file per graph on the NPU) OpenVINO does
 * not report; the start-up line names that part (graph_mem_line). */
static size_t ovb_part_memory(const DvPart *p) {
    if (!p) return 0;
    const Config *c = p->cfg;
    const size_t C = (size_t)p->C, hd = (size_t)(c->dim / c->n_heads);
    size_t b = C * (size_t)c->dim * sizeof(float) * 4;
    for (int i = 0; i < p->n_graphs; i++) {
        const Graph *g = &p->g[i];
        if (atomic_load(&g->ready) != 1) continue;
        b += g->ir.w_n + g->blob.n;
        b += 2 * (size_t)c->n_layers * (size_t)c->n_kv_heads * (size_t)g->P * hd * sizeof(float);
    }
    return b;
}

/* Prefill parts keep no KV. */
static size_t ovb_kv_bytes_per_pos(const DvDevice *d, const Config *cfg, const MoEConfig *mc, int l0, int l1) {
    (void)d; (void)cfg; (void)mc; (void)l0; (void)l1;
    return 0;
}

/* A prefill part runs no DvSteps. */
static int ovb_begin(DvPart *p, const DvStep *s, int *fence_fd) {
    (void)p; (void)s;
    *fence_fd = -1;
    return -1;
}

static float *ovb_end(DvPart *p) { (void)p; return NULL; }

static int ovb_set_attention(DvPart *p, DvAttention kind) {
    (void)p;
    return kind == DV_ATTN_HEAD ? 0 : -1;
}

static DvAttention ovb_attention(const DvPart *p) { (void)p; return DV_ATTN_HEAD; }

static void ovb_busy(const DvDevice *d, unsigned long long *busy_ns, unsigned long long *steps) {
    *busy_ns = d ? atomic_load_explicit(&d->busy_ns, memory_order_relaxed) : 0;
    *steps = d ? atomic_load_explicit(&d->steps, memory_order_relaxed) : 0;
}

static int ovb_same_kernel_rows(const DvPart *p, int rows) { (void)p; return rows; }

/* Copies n floats into request rq's input i. 0, or -1. */
static int put_input(ov_infer_request_t *rq, size_t i, const float *src, size_t n) {
    ov_tensor_t *t = NULL;
    void *dst = NULL;
    if (ov_infer_request_get_input_tensor_by_index(rq, i, &t) != OK) return -1;
    int rc = ov_tensor_data(t, &dst) == OK && dst ? 0 : -1;
    if (rc == 0) memcpy(dst, src, n * sizeof(float));
    ov_tensor_free(t);
    return rc;
}

/* Request rq's output i's data, or NULL. */
static const float *get_output(ov_infer_request_t *rq, size_t i) {
    ov_tensor_t *t = NULL;
    void *p = NULL;
    if (ov_infer_request_get_output_tensor_by_index(rq, i, &t) != OK) return NULL;
    if (ov_tensor_data(t, &p) != OK) p = NULL;
    ov_tensor_free(t);   /* the request keeps the tensor */
    return (const float *)p;
}

/* The chunk's wait the host runs (a DvWaitFn, DvHost.wait_offload), on a
 * thread of its own: 0 when the request finished, 1 while it runs, -1 when
 * it failed or has run OVB_WAIT_MS since begin (prefill_end then reports
 * it and retires the graph, as its own wait did). */
static int chunk_wait(void *arg, int64_t timeout_ns) {
    DvPart *p = (DvPart *)arg;
    const long long ran_ms = (long long)((now_ns() - p->t_begin) / 1000000ULL);
    const long long left_ms = (long long)OVB_WAIT_MS - ran_ms;
    if (left_ms <= 0) return -1;
    long long ms = timeout_ns > 0 ? (timeout_ns + 999999) / 1000000 : 0;
    if (ms > left_ms) ms = left_ms;
    ov_status_e st = ov_infer_request_wait_for(p->run->rq, ms);
    if (st == RESULT_NOT_READY) return 1;
    if (st != OK) return -1;
    p->t_done = now_ns();
    return 0;
}

static int ovb_prefill_begin(DvPart *p, const DvPrefill *s) {
    p->run = NULL;
    p->host_waits = 0;
    if (!s || s->n < 1 || s->n > p->C || s->pos0 < 0 || !s->x || !s->kv_get || !s->kv_put) return -1;
    /* Step 1: the smallest compiled past that holds pos0. */
    Graph *g = NULL;
    for (int i = 0; i < p->n_graphs; i++) {
        if (p->g[i].P < s->pos0 || (p->g[i].P == 0 && s->pos0 > 0)) continue;
        g = &p->g[i];
        break;
    }
    /* Past the part's graphs (the host caps them by memory): the CPU's. */
    if (s->pos0 + s->n > p->max_seq) return 1;
    if (!g || atomic_load(&g->ready) != 1) return 1;   /* none, compiling or failed: run it elsewhere */
    /* Step 2: the inputs. Rows past n are padding: zeros, masked. */
    const Config *cfg = p->cfg;
    const int D = cfg->dim, hd = D / cfg->n_heads, L = cfg->n_layers, C = p->C, P = g->P;
    const size_t qw = (size_t)cfg->n_heads * hd, kw = (size_t)cfg->n_kv_heads * hd;
    ov_infer_request_t *rq = g->rq;
    ov_tensor_t *xt = NULL;
    float *x = NULL;
    if (ov_infer_request_get_input_tensor_by_index(rq, OV_GRAPH_IN_X, &xt) != OK ||
        ov_tensor_data(xt, (void **)&x) != OK || !x) {
        ov_tensor_free(xt);
        return -1;
    }
    memcpy(x, s->x, (size_t)s->n * D * sizeof(float));
    memset(x + (size_t)s->n * D, 0, (size_t)(C - s->n) * D * sizeof(float));
    ov_tensor_free(xt);
    ov_graph_rope(cfg, p->freq, C, s->pos0, s->n, p->cq, p->sq, p->ck, p->sk);
    ov_graph_mask(C, P, s->pos0, s->n, p->mask);
    if (put_input(rq, OV_GRAPH_IN_CQ, p->cq, (size_t)C * qw) || put_input(rq, OV_GRAPH_IN_SQ, p->sq, (size_t)C * qw) ||
        put_input(rq, OV_GRAPH_IN_CK, p->ck, (size_t)C * kw) || put_input(rq, OV_GRAPH_IN_SK, p->sk, (size_t)C * kw) ||
        put_input(rq, OV_GRAPH_IN_MASK, p->mask, (size_t)C * (size_t)(P + C)))
        return -1;
    /* The past K and V straight into the request's input tensors. The
     * positions from pos0 on keep an earlier chunk's rows (or the zeros
     * the graph started with): finite, and masked. */
    for (int i = 0; P && i < 2 * L; i++) {
        ov_tensor_t *t = NULL;
        float *dst = NULL;
        if (ov_infer_request_get_input_tensor_by_index(rq, OV_GRAPH_IN_PAST + (size_t)i, &t) != OK ||
            ov_tensor_data(t, (void **)&dst) != OK || !dst) {
            ov_tensor_free(t);
            return -1;
        }
        s->kv_get(s->ud, i / 2, i % 2, dst, P);
        ov_tensor_free(t);
    }
    /* Step 3: start it, and hand the host its wait (chunk_wait). */
    p->t_begin = now_ns();
    if (ov_infer_request_start_async(rq) != OK) return -1;
    p->run = g;
    p->cur = *s;
    p->t_done = 0;
    p->host_waits = g_host->wait_offload && g_host->wait_offload(chunk_wait, p) == 0;
    return 0;
}

static const float *ovb_prefill_end(DvPart *p) {
    Graph *g = p->run;
    if (!g) return NULL;
    p->run = NULL;
    /* The host's wait returned (done, failed or given up): only ask. */
    const int64_t ms = p->host_waits ? 0 : OVB_WAIT_MS;
    p->host_waits = 0;
    if (ov_infer_request_wait_for(g->rq, ms) != OK) {
        /* The request may still be running: this graph's inputs must not
         * be written again, so its chunks go to the CPU from now on. */
        atomic_store(&g->ready, 2);
        fprintf(stderr, "[openvino] %s: a prompt chunk (past %d) did not finish in %d s (%s); that graph's "
                "chunks run on the CPU from now on\n", p->d->name, g->P, OVB_WAIT_MS / 1000,
                ov_get_last_err_msg());
        return NULL;
    }
    atomic_fetch_add(&p->d->busy_ns, (p->t_done ? p->t_done : now_ns()) - p->t_begin);
    atomic_fetch_add(&p->d->steps, 1);
    const Config *cfg = p->cfg;
    const float *h = get_output(g->rq, 0);
    if (!h) return NULL;
    memcpy(p->out, h, (size_t)p->cur.n * cfg->dim * sizeof(float));
    /* The chunk's K and V, [n_kv][C][hd] per layer: rows past n are padding. */
    for (int i = 0; i < 2 * cfg->n_layers; i++) {
        const float *kv = get_output(g->rq, 1 + (size_t)i);
        if (!kv) return NULL;
        p->cur.kv_put(p->cur.ud, i / 2, i % 2, kv, p->C);
    }
    return p->out;
}

static const DvBackendOps g_ops = {
    sizeof(DvBackendOps), DV_BACKEND_ABI, "openvino",
    ovb_list, ovb_open, ovb_close, ovb_device_name, ovb_device_memory,
    ovb_supported, ovb_part_create, ovb_part_free, ovb_part_memory, ovb_kv_bytes_per_pos,
    ovb_begin, ovb_end, ovb_set_attention, ovb_attention, ovb_busy, ovb_same_kernel_rows,
    ovb_device_driver, NULL, NULL,   /* device_host_memory, device_free: placement's, not used */
    NULL, NULL, NULL, NULL,          /* no encoder models */
    ovb_prefill_begin, ovb_prefill_end,
    NULL,                            /* part_fixed_bytes: a prefill device keeps no KV */
    NULL, NULL, NULL, NULL,          /* no tensor parallel */
    NULL,                            /* no MoE split */
    NULL,                            /* device_lost: none reported yet */
    NULL, NULL, NULL,                /* no KV by position: a prefill device keeps no KV */
    NULL,                            /* enc_scratch_bytes: no encoder models */
    NULL,                            /* step_failed: a prefill part's begin fails, never its end */
    NULL,                            /* end_ids: a prefill part wants no logits */
    NULL, NULL,                      /* seq_arm, seq_settle: no recurrent model */
    NULL,                            /* part_kernels: unknown */
    NULL,                            /* step_extras: no adapter, no steering */
};

#if defined(_WIN32)
__declspec(dllexport)
#else
__attribute__((visibility("default")))
#endif
const DvBackendOps *davros_backend_entry(const DvHost *host, uint32_t abi, char *err, size_t err_cap);

/* Refuses a host of another ABI or another build (the model structs this
 * module reads must be the ones it was compiled against). */
const DvBackendOps *davros_backend_entry(const DvHost *host, uint32_t abi, char *err, size_t err_cap) {
    static const DvBuild mine = DV_BUILD_THIS;
    if (dv_host_refused(host, abi, &mine, err, err_cap)) return NULL;
    if (!host->rope_freqs || !host->dequant) {
        snprintf(err, err_cap, "the host gave no model helpers");
        return NULL;
    }
    g_host = host;
    return &g_ops;
}
