/*
 * gpu/vk.c — see gpu/vk.h.
 */
#include "gpu/vk.h"

#include <vulkan/vulkan.h>
#include <assert.h>
#include <errno.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined(_WIN32)
#include <windows.h>
#else
#include <unistd.h>
#endif
#if defined(__linux__)
#include <fcntl.h>
#include <linux/sync_file.h>
#include <sys/ioctl.h>

/* Reads a sync_file's status.  musl declares ioctl(int, int, ...), where
 * glibc takes an unsigned long, so the request goes through the libc's own
 * type: SYNC_IOC_FILE_INFO (0xc0383e04) overflows an int otherwise. */
static int vk_sync_file_info(int fd, struct sync_file_info *info) {
#if defined(__GLIBC__)
    return ioctl(fd, SYNC_IOC_FILE_INFO, info);
#else
    return ioctl(fd, (int)SYNC_IOC_FILE_INFO, info);
#endif
}
#endif

#define VK_PROF_MAX 4096
#define VK_CMD_CACHE 16

/* The module links nothing of libxtc (and so has no xtc_clock_mono). */
#if defined(_WIN32)
static double now_ns(void) {
    LARGE_INTEGER c, f;
    QueryPerformanceCounter(&c);
    QueryPerformanceFrequency(&f);
    return (double)c.QuadPart * 1e9 / (double)f.QuadPart;
}
#else
static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}
#endif

struct VkCtx {
    VkInstance       inst;
    VkPhysicalDevice phys;
    VkDevice         dev;
    VkQueue          queue;
    uint32_t         qfam;
    VkCommandPool    pool;
    VkCommandBuffer  cmd;           /* one-time recordings (vk_begin) */
    /* Recorded command buffers kept for replay (vk_begin_cached,
     * 2026-11-15): a step's 400 dispatches cost ~350 us to record on the
     * host, and the same shape (rows, logits rows) recurs every decode step. */
    struct {
        VkCommandBuffer cmd;
        uint64_t        key;        /* the caller's id; 0 = empty */
        uint64_t        used;       /* LRU clock */
    } cache[VK_CMD_CACHE];
    uint64_t         cache_clock;
    uint64_t         pending_key;   /* key of the entry being recorded */
    VkCommandBuffer  cur;           /* the buffer being recorded or replayed */
    int              cur_entry;     /* cache entry being recorded, -1 = none */
    int              cur_replay;    /* cur is a finished recording: submit as is */
    int              dispatched;    /* cur records a dispatch (vk_copy's offset check) */
    int              cache_off;     /* DAVROS_VK_CMD_CACHE=0 */
    char            *bar_skip;      /* DAVROS_VK_BARRIER_SKIP (no NDEBUG), NULL: none */
    unsigned long    bar_skipped;   /* barriers it left out */
    atomic_ullong    cmd_replays, cmd_records;
    VkFence          fence;
    /* A dedicated transfer queue (a copy engine beside compute, 2026-11-30):
     * the MoE split's streamed experts cross PCIe there while compute runs.
     * xqueue VK_NULL_HANDLE without one (or without timeline semaphores, or
     * with DAVROS_VK_NO_XFER=1). Copy k signals k on the timeline xsem;
     * xslot[s] is what slot s's last copy signals, and a compute submit
     * waits for xwait (0: nothing). */
    uint32_t         xfam;
    VkQueue          xqueue;
    VkCommandPool    xpool;
    VkCommandBuffer  xcmd[2];
    VkSemaphore      xsem;
    uint64_t         xval, xslot[2], xwait;
    /* VK_KHR_external_fence_fd with SYNC_FD export: vk_submit_async hands
     * the step's completion out as a pollable sync_file fd (libxtc parks a
     * fiber on it: xtc_accel_wait_fence). */
    int              fence_fd_ok;
    PFN_vkGetFenceFdKHR get_fence_fd;
    /* A copy of the submitted step's sync_file (-1: none), so collect can
     * read how its fence signalled: a step the kernel cancelled (i915's
     * request watchdog, a GPU reset) signals with an error, and polling
     * the caller's copy readable cannot tell that from success. */
    int              fence_dup;
    /* DAVROS_TEST_VK_FAIL_FILE (tests/e2e_gpu_step_fail.sh), NULL: none.
     * The first vk_submit_collect that finds this file removes it and
     * fails, as a step whose fence signalled with an error does. */
    char            *test_fail_file;
    char            *test_lost_file;  /* DAVROS_TEST_VK_LOST_FILE: the same, and the device lost */
    /* DAVROS_TEST_VK_SEG_FAIL_FILE (tests/e2e_gpu_step_fail.sh), NULL: none.
     * The first wait of a step's earlier submit (vk_submit_wait,
     * vk_wait_spin) that finds this file removes it and fails, as a submit
     * the kernel cancelled does. */
    char            *test_seg_fail_file;
    int              lost;          /* vk_device_lost found the device lost (sticky) */
    /* Without SYNC_FD export (NVIDIA's datacenter driver on an L4 offers
     * OPAQUE_FD only, which is not pollable; 2026-11-20) the host waits on
     * the fence off the device thread (vk_fence_wait, through DvHost.
     * wait_offload). DAVROS_VK_FENCE_WAITER=1 takes that path where SYNC_FD
     * export works too, =0 never (the step waits in submit). */
    int              wait_offload;
    int              wait_armed;    /* a submitted step's fence is the host's to wait on */
    int              wfailed;       /* its wait failed (device lost): collect fails the step */
    int              wfail_next;    /* the next wait or collect fails (tests; no sync_file copy) */
    VkPhysicalDeviceMemoryProperties mem;
    VkPhysicalDeviceProperties props;
    uint32_t         subgroup;
    int              coopmat;       /* 16x16x16 f16 x f16 -> f32 subgroup matrices, subgroups of 32 */
    int              coopmat_s8;    /* also 16x16x32 s8 x s8 -> s32 (matmul_q8_cm.comp) */
    int              idot;          /* 4x8-bit packed integer dot products (matvec_q8.comp) */
    int              idot_emulated; /* idot on, though the driver does not accelerate them */
    /* Why coopmat, coopmat_s8 and idot are off (vk_kernel_why); NULL: on. */
    const char      *cm_why, *cm8_why, *idot_why;
    int              q5k_env;       /* DAVROS_VK_Q5K at vk_open: 1 native, 0 q8, -1 unset */
    /* The device's buffer limits (buf_limit). max_hard: maxBufferSize, past
     * which buf_new makes no buffer (a larger one is invalid usage); SIZE_MAX
     * without VK_KHR_maintenance4. max_buf: the largest buffer a part plans
     * on (vk_max_buffer, the KV's split), max_hard or the advisory
     * maxMemoryAllocationSize when smaller; buf_new still asks the driver for
     * a buffer between the two. Their _why name them for messages. */
    size_t           max_buf, max_hard;
    char             max_buf_why[96], max_hard_why[64];
    /* The largest buffer refused past max_hard, or failed past max_buf, since
     * vk_buf_too_big last read it; too_big_hard says which. */
    size_t           too_big;
    int              too_big_hard;
    int              rte16;         /* pipelines ask for round-to-nearest-even f16 (spirv_rte16) */
    /* VK_EXT_subgroup_size_control with full compute subgroups (and
     * subgroup shuffles): the range a pipeline can require (vk_pipe_new_sg);
     * 0, 0 without. */
    uint32_t         sg_min, sg_max;
    size_t           local_bytes;
    VkBuf           *staging;       /* reused for uploads/downloads */
    /* DAVROS_VK_PROFILE=1: a timestamp before and after every dispatch. */
    VkQueryPool      qp;
    uint32_t         nq;
    struct VkPipe   *qpipe[VK_PROF_MAX];
    double           prof_gpu_ns, prof_host_ns;
    double           prof_gpu_max_ns;   /* the longest one submit since the last report */
    uint64_t         prof_bad;          /* timestamp pairs whose end read before their start */
    uint64_t         prof_submits;
    /* Always on (2026-11-13): one timestamp at the start and one at the end
     * of every submit, for the device's busy time in /metrics. NULL where
     * the queue has no timestamps. Read and written on the device thread;
     * gpu_busy_ns and gpu_steps are read from any thread. */
    VkQueryPool      busy_qp;
    int              busy_open;     /* the command buffer being recorded has the start stamp */
    int              busy_pending;  /* a submitted step's stamps are not read yet */
    atomic_ullong    gpu_busy_ns, gpu_steps;
    /* The GPU's idle gap between chained steps: a step submitted in the
     * same device job that collected the previous one (the fence path)
     * follows it directly, so the time from the previous step's end stamp
     * to this one's start stamp is the pipeline bubble: fence wake,
     * collect, sampling, planning, recording, submit. */
    int              collected;     /* vk_submit_collect ran since the last vk_begin */
    int              rec_chained;   /* the command buffer being recorded follows a collect */
    int              pend_chained;  /* the submitted, unread step was chained */
    uint64_t         last_end_ts;   /* previous step's end stamp, 0 = none */
};

static void (*g_gap_sink)(double seconds);   /* vk_set_step_gap_sink */

void vk_set_step_gap_sink(void (*fn)(double seconds)) { g_gap_sink = fn; }

struct VkBuf {
    VkBuffer       buf;
    VkDeviceMemory mem;
    size_t         size;
    uint64_t       addr;
    void          *map;
};

struct VkPipe {
    VkShaderModule   mod;
    VkPipelineLayout layout;
    VkPipeline       pipe;
    uint32_t         push_bytes;
    char             name[24];
    double           prof_ns;
    double           prof_max_ns;   /* the longest one dispatch since the last report */
    uint64_t         prof_n;
    struct VkPipe   *prof_next;     /* every pipe of the context, for the report */
};

#define STAGING_BYTES (64u << 20)

static void set_err(char *err, size_t cap, const char *msg, VkResult r) {
    if (err && cap) snprintf(err, cap, "%s (VkResult %d)", msg, (int)r);
}

static int pick_device(VkInstance inst, int index, VkPhysicalDevice *out) {
    uint32_t n = 0;
    if (vkEnumeratePhysicalDevices(inst, &n, NULL) != VK_SUCCESS || n == 0) return -1;
    VkPhysicalDevice *list = (VkPhysicalDevice *)calloc(n, sizeof(*list));
    if (!list) return -1;
    vkEnumeratePhysicalDevices(inst, &n, list);
    int pick = -1;
    if (index >= 0) pick = index < (int)n ? index : -1;
    else {
        int rank_best = -1;
        for (uint32_t i = 0; i < n; i++) {
            VkPhysicalDeviceProperties p;
            vkGetPhysicalDeviceProperties(list[i], &p);
            int rank = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 3
                     : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 2
                     : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU ? 1 : 0;
            if (rank > rank_best) { rank_best = rank; pick = (int)i; }
        }
    }
    if (pick >= 0) *out = list[pick];
    free(list);
    return pick;
}

int vk_list_devices(char *buf, size_t cap) {
    VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO, NULL, "davros", 1, "davros", 1, VK_API_VERSION_1_2 };
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, NULL, 0, &app, 0, NULL, 0, NULL };
    VkInstance inst;
    if (vkCreateInstance(&ici, NULL, &inst) != VK_SUCCESS) return -1;
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(inst, &n, NULL);
    VkPhysicalDevice *list = n ? (VkPhysicalDevice *)calloc(n, sizeof(*list)) : NULL;
    if (list) vkEnumeratePhysicalDevices(inst, &n, list);
    size_t off = 0;
    if (buf && cap) buf[0] = '\0';
    for (uint32_t i = 0; list && i < n; i++) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(list[i], &p);
        const char *t = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? "discrete"
                      : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? "integrated"
                      : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU ? "cpu" : "other";
        if (buf && off < cap) {
            int w = snprintf(buf + off, cap - off, "%u: %s (%s)\n", i, p.deviceName, t);
            if (w > 0) off += (size_t)w;
        }
    }
    free(list);
    vkDestroyInstance(inst, NULL);
    return (int)n;
}

static void xfer_start(VkCtx *c);

static int has_device_ext(VkPhysicalDevice phys, const char *name) {
    uint32_t n = 0;
    if (vkEnumerateDeviceExtensionProperties(phys, NULL, &n, NULL) != VK_SUCCESS || n == 0) return 0;
    VkExtensionProperties *e = (VkExtensionProperties *)calloc(n, sizeof(*e));
    int found = 0;
    if (e && vkEnumerateDeviceExtensionProperties(phys, NULL, &n, e) == VK_SUCCESS)
        for (uint32_t i = 0; i < n && !found; i++) found = strcmp(e[i].extensionName, name) == 0;
    free(e);
    return found;
}

static int find_mem(const VkCtx *c, uint32_t type_bits, VkMemoryPropertyFlags want) {
    for (uint32_t i = 0; i < c->mem.memoryTypeCount; i++)
        if ((type_bits & (1u << i)) && (c->mem.memoryTypes[i].propertyFlags & want) == want) return (int)i;
    return -1;
}

/* Whether this context's fences go to the host (VkCtx.wait_offload):
 * where they cannot be exported as a sync_file (DAVROS_VK_FENCE_WAITER=0:
 * never, the step waits in submit as before; =1: also where they can). */
static void wait_offload_init(VkCtx *c) {
    const char *e = getenv("DAVROS_VK_FENCE_WAITER");
    if (e && e[0] == '0') return;
    if (e && e[0] == '1') c->fence_fd_ok = 0;
    c->wait_offload = !c->fence_fd_ok;
}

#if defined(__linux__)
/* Reads the first line of path into buf (newline dropped). 0, or -1. */
static int read_line(const char *path, char *buf, size_t cap) {
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    char *ok = fgets(buf, (int)cap, f);
    fclose(f);
    if (!ok) return -1;
    buf[strcspn(buf, "\n")] = '\0';
    return 0;
}
#endif

int vk_runtime_pm_risk(const char *sysfs_root, unsigned domain, unsigned bus, unsigned dev,
                       unsigned fn, char *why, size_t why_cap) {
    if (why && why_cap) why[0] = '\0';
#if defined(__linux__)
    /* nouveau keeps its runtime-PM reference only inside each ioctl, and
     * NVK waits on a step with none in flight, so a step that outlives the
     * 5 s autosuspend can be suspended under it (2026-11-25, arnold). */
    char dir[256], path[320], link[256], ctl[32];
    snprintf(dir, sizeof(dir), "%s/bus/pci/devices/%04x:%02x:%02x.%x", sysfs_root, domain, bus, dev, fn);
    snprintf(path, sizeof(path), "%s/driver", dir);
    ssize_t n = readlink(path, link, sizeof(link) - 1);
    if (n <= 0) return 0;
    link[n] = '\0';
    const char *drv = strrchr(link, '/');
    drv = drv ? drv + 1 : link;
    snprintf(path, sizeof(path), "%s/power/control", dir);
    if (strcmp(drv, "nouveau") != 0 || read_line(path, ctl, sizeof(ctl)) != 0 || strcmp(ctl, "auto") != 0)
        return 0;
    if (why && why_cap)
        snprintf(why, why_cap, "nouveau runtime power management is on (%s/power/control is \"auto\"): "
                 "it powers the GPU down after 5 s without a driver call, even during a step, and "
                 "moves its memory to system RAM; steps then run 2.5-7x slower, and nouveau kills "
                 "one that runs past 10 s. Set power/control to \"on\" (as root) or boot with "
                 "nouveau.runpm=0", dir);
    return 1;
#else
    (void)sysfs_root; (void)domain; (void)bus; (void)dev; (void)fn;
    return 0;
#endif
}

/* The device's buffer limits (VkCtx.max_hard, max_buf). maxBufferSize, where
 * VK_KHR_maintenance4 is listed (its struct is core only from 1.3, and the instance asks for
 * 1.2), is a hard limit: a larger vkCreateBuffer is invalid usage, and ANV makes one (a 9.4 GB
 * KV on a UHD 630 whose limit is 4 GiB). maxMemoryAllocationSize (core since 1.1) is advisory:
 * past it vkAllocateMemory "may" fail, and lavapipe allocates up to its 4 GiB maxBufferSize
 * past its 2 GiB. Without maintenance4 no hard limit is known, said on stderr once a process.
 * DAVROS_VK_MAX_BUFFER=bytes lowers the advisory limit and DAVROS_VK_MAX_BUFFER_HARD=bytes
 * the hard one, so tests reach either path on any device. Note that maxStorageBufferRange is
 * not a limit here: it bounds a descriptor's range, and every shader reaches its buffers by
 * device address. */
static void buf_limit(VkCtx *c) {
    static atomic_int warned;
    const int m4 = has_device_ext(c->phys, VK_KHR_MAINTENANCE_4_EXTENSION_NAME);
    VkPhysicalDeviceMaintenance4Properties p4;
    memset(&p4, 0, sizeof(p4));
    p4.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES;
    VkPhysicalDeviceMaintenance3Properties p3;
    memset(&p3, 0, sizeof(p3));
    p3.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES;
    p3.pNext = m4 ? &p4 : NULL;
    VkPhysicalDeviceProperties2 p2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &p3, { 0 } };
    vkGetPhysicalDeviceProperties2(c->phys, &p2);
    c->max_hard = m4 && p4.maxBufferSize > 0 ? (size_t)p4.maxBufferSize : SIZE_MAX;
    snprintf(c->max_hard_why, sizeof(c->max_hard_why), "maxBufferSize");
    const char *eh = getenv("DAVROS_VK_MAX_BUFFER_HARD");
    const unsigned long long hard = eh ? strtoull(eh, NULL, 10) : 0;
    if (hard > 0 && hard < c->max_hard) {
        c->max_hard = (size_t)hard;
        snprintf(c->max_hard_why, sizeof(c->max_hard_why), "DAVROS_VK_MAX_BUFFER_HARD");
    }
    c->max_buf = p3.maxMemoryAllocationSize ? (size_t)p3.maxMemoryAllocationSize : SIZE_MAX;
    snprintf(c->max_buf_why, sizeof(c->max_buf_why), "maxMemoryAllocationSize");
    const char *ea = getenv("DAVROS_VK_MAX_BUFFER");
    const unsigned long long adv = ea ? strtoull(ea, NULL, 10) : 0;
    if (adv > 0 && adv < c->max_buf) {
        c->max_buf = (size_t)adv;
        snprintf(c->max_buf_why, sizeof(c->max_buf_why), "DAVROS_VK_MAX_BUFFER");
    }
    if (c->max_hard < c->max_buf) {
        c->max_buf = c->max_hard;
        snprintf(c->max_buf_why, sizeof(c->max_buf_why), "%s", c->max_hard_why);
    }
    if (!m4 && atomic_exchange(&warned, 1) == 0)
        fprintf(stderr, "[vulkan] %s: no VK_KHR_maintenance4, so no hard buffer limit is known; "
                "a part's KV splits past maxMemoryAllocationSize (%.2f GiB)\n",
                c->props.deviceName, (double)c->max_buf / (double)(1u << 30));
}

/* The warning vk_runtime_pm_risk describes, on stderr, for the device
 * just opened, once a process (--fit auto opens the device twice).
 * VK_EXT_pci_bus_info finds the device in sysfs. */
static void warn_runtime_pm(VkCtx *c) {
    static atomic_int warned;
    if (atomic_load(&warned) || !has_device_ext(c->phys, VK_EXT_PCI_BUS_INFO_EXTENSION_NAME)) return;
    VkPhysicalDevicePCIBusInfoPropertiesEXT pci;
    memset(&pci, 0, sizeof(pci));
    pci.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT;
    VkPhysicalDeviceProperties2 p2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &pci, { 0 } };
    vkGetPhysicalDeviceProperties2(c->phys, &p2);
    char why[512];
    if (vk_runtime_pm_risk("/sys", pci.pciDomain, pci.pciBus, pci.pciDevice, pci.pciFunction, why, sizeof(why)) &&
        atomic_exchange(&warned, 1) == 0)
        fprintf(stderr, "[vulkan] warning: %s: %s\n", c->props.deviceName, why);
}

VkCtx *vk_open(int index, char *err, size_t err_cap) {
    VkCtx *c = (VkCtx *)calloc(1, sizeof(*c));
    if (!c) return NULL;
    c->fence_dup = -1;
    VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO, NULL, "davros", 1, "davros", 1, VK_API_VERSION_1_2 };
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, NULL, 0, &app, 0, NULL, 0, NULL };
    VkResult r = vkCreateInstance(&ici, NULL, &c->inst);
    if (r != VK_SUCCESS) { set_err(err, err_cap, "no Vulkan instance", r); free(c); return NULL; }
    if (pick_device(c->inst, index, &c->phys) < 0) {
        set_err(err, err_cap, "no such Vulkan device", VK_ERROR_INITIALIZATION_FAILED);
        vkDestroyInstance(c->inst, NULL); free(c); return NULL;
    }
    vkGetPhysicalDeviceProperties(c->phys, &c->props);
    vkGetPhysicalDeviceMemoryProperties(c->phys, &c->mem);
    if (VK_API_VERSION_MINOR(c->props.apiVersion) < 2 && VK_API_VERSION_MAJOR(c->props.apiVersion) == 1) {
        set_err(err, err_cap, "device supports Vulkan < 1.2", VK_ERROR_INCOMPATIBLE_DRIVER);
        vkDestroyInstance(c->inst, NULL); free(c); return NULL;
    }
    int has_sgc_ext = has_device_ext(c->phys, VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
    VkPhysicalDeviceSubgroupSizeControlPropertiesEXT sgc;
    memset(&sgc, 0, sizeof(sgc));
    sgc.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES_EXT;
    VkPhysicalDeviceSubgroupProperties sg = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
                                              has_sgc_ext ? &sgc : NULL, 0, 0, 0, 0 };
    VkPhysicalDeviceProperties2 p2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &sg, { 0 } };
    vkGetPhysicalDeviceProperties2(c->phys, &p2);
    c->subgroup = sg.subgroupSize ? sg.subgroupSize : 32;
    buf_limit(c);
    for (uint32_t i = 0; i < c->mem.memoryHeapCount; i++)
        if (c->mem.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) c->local_bytes += c->mem.memoryHeaps[i].size;

    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(c->phys, &nq, NULL);
    VkQueueFamilyProperties *qf = (VkQueueFamilyProperties *)calloc(nq ? nq : 1, sizeof(*qf));
    vkGetPhysicalDeviceQueueFamilyProperties(c->phys, &nq, qf);
    c->qfam = UINT32_MAX;
    for (uint32_t i = 0; i < nq; i++)   /* prefer a compute queue without graphics (async compute) */
        if ((qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && !(qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) { c->qfam = i; break; }
    for (uint32_t i = 0; i < nq && c->qfam == UINT32_MAX; i++)
        if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) c->qfam = i;
    /* A transfer-only family (NVIDIA's copy engines): no compute, graphics
     * or video bits. */
    c->xfam = UINT32_MAX;
    for (uint32_t i = 0; i < nq && c->xfam == UINT32_MAX; i++)
        if ((qf[i].queueFlags &
             ~(VkQueueFlags)(VK_QUEUE_SPARSE_BINDING_BIT | VK_QUEUE_PROTECTED_BIT)) ==
                VK_QUEUE_TRANSFER_BIT && qf[i].queueCount > 0)
            c->xfam = i;
    const char *nx = getenv("DAVROS_VK_NO_XFER");
    if (nx && nx[0] == '1') c->xfam = UINT32_MAX;
    free(qf);
    if (c->qfam == UINT32_MAX) {
        set_err(err, err_cap, "no compute queue", VK_ERROR_INITIALIZATION_FAILED);
        vkDestroyInstance(c->inst, NULL); free(c); return NULL;
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci[2] = {
        { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, NULL, 0, c->qfam, 1, &prio },
        { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, NULL, 0, c->xfam, 1, &prio } };
    VkPhysicalDeviceVulkan12Features f12;
    memset(&f12, 0, sizeof(f12));
    f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    VkPhysicalDeviceVulkan11Features f11;
    memset(&f11, 0, sizeof(f11));
    f11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    f11.pNext = &f12;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR fcm;
    memset(&fcm, 0, sizeof(fcm));
    fcm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    int has_cm_ext = has_device_ext(c->phys, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    if (has_cm_ext) f12.pNext = &fcm;
    VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR fid;
    memset(&fid, 0, sizeof(fid));
    fid.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES_KHR;
    int has_idot_ext = has_device_ext(c->phys, VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME);
    if (has_idot_ext) { fid.pNext = f12.pNext; f12.pNext = &fid; }
    VkPhysicalDeviceSubgroupSizeControlFeaturesEXT fsg;
    memset(&fsg, 0, sizeof(fsg));
    fsg.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT;
    if (has_sgc_ext) { fsg.pNext = f12.pNext; f12.pNext = &fsg; }
    VkPhysicalDeviceFeatures2 f2;
    memset(&f2, 0, sizeof(f2));
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &f11;
    vkGetPhysicalDeviceFeatures2(c->phys, &f2);   /* what the device has */
    /* Cooperative matrices: used when the device lists 16x16x16 f16 x f16 ->
     * f32 at subgroup scope, has the memory model and f16 arithmetic, and
     * runs subgroups of 32 (matmul_cm.comp assumes 8 subgroups of 32). */
    if (has_cm_ext && fcm.cooperativeMatrix && f12.vulkanMemoryModel && f12.shaderFloat16 && c->subgroup == 32) {
        PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR fp = (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)
            vkGetInstanceProcAddr(c->inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
        uint32_t ncm = 0;
        if (fp && fp(c->phys, &ncm, NULL) == VK_SUCCESS && ncm > 0) {
            VkCooperativeMatrixPropertiesKHR *cm = (VkCooperativeMatrixPropertiesKHR *)calloc(ncm, sizeof(*cm));
            for (uint32_t i = 0; cm && i < ncm; i++) cm[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
            if (cm && fp(c->phys, &ncm, cm) != VK_SUCCESS) ncm = 0;
            for (uint32_t i = 0; cm && i < ncm; i++) {
                if (cm[i].MSize != 16 || cm[i].NSize != 16 || cm[i].scope != VK_SCOPE_SUBGROUP_KHR)
                    continue;
                if (cm[i].KSize == 16 && cm[i].AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                    cm[i].BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                    cm[i].CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                    cm[i].ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR)
                    c->coopmat = 1;
                if (cm[i].KSize == 32 && cm[i].AType == VK_COMPONENT_TYPE_SINT8_KHR &&
                    cm[i].BType == VK_COMPONENT_TYPE_SINT8_KHR &&
                    cm[i].CType == VK_COMPONENT_TYPE_SINT32_KHR &&
                    cm[i].ResultType == VK_COMPONENT_TYPE_SINT32_KHR)
                    c->coopmat_s8 = 1;
            }
            free(cm);
        }
    }
    const int s8_dev = c->coopmat && c->coopmat_s8 && f12.shaderInt8;
    c->cm_why = c->coopmat ? NULL : "device";
    const char *nocm = getenv("DAVROS_VK_NO_COOPMAT");
    if (nocm && nocm[0] == '1' && c->coopmat) {
        c->coopmat = 0;
        c->cm_why = "DAVROS_VK_NO_COOPMAT";
    }
    if (!c->coopmat || !f12.shaderInt8) c->coopmat_s8 = 0;
    c->cm8_why = c->coopmat_s8 ? NULL : s8_dev ? c->cm_why : "device";
    /* Integer dot products: used where the driver says signed 4x8-bit packed
     * dots are accelerated (NVIDIA since Pascal, Intel Xe, AMD RDNA).
     * DAVROS_VK_IDOT=1 also uses them where they are only emulated
     * (llvmpipe: the tests), =0 never. */
    if (has_idot_ext && fid.shaderIntegerDotProduct) {
        VkPhysicalDeviceShaderIntegerDotProductPropertiesKHR pid;
        memset(&pid, 0, sizeof(pid));
        pid.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES_KHR;
        VkPhysicalDeviceProperties2 pp = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &pid, { 0 } };
        vkGetPhysicalDeviceProperties2(c->phys, &pp);
        const char *ie = getenv("DAVROS_VK_IDOT");
        const int fast = pid.integerDotProduct4x8BitPackedSignedAccelerated == VK_TRUE;
        c->idot = ie && ie[0] == '0' ? 0 : ie && ie[0] == '1' ? 1 : fast;
        c->idot_emulated = c->idot && !fast;
        if (!c->idot) c->idot_why = ie && ie[0] == '0' ? "DAVROS_VK_IDOT" : "device";
    } else {
        c->idot_why = "device";
    }
    /* Read once here, so every vk_q5k_native() on this context (each upload
     * and each count of a part) gives the same answer. */
    const char *q5 = getenv("DAVROS_VK_Q5K");
    c->q5k_env = q5 && strcmp(q5, "native") == 0 ? 1 : q5 && strcmp(q5, "q8") == 0 ? 0 : -1;
    /* f16 rounding (2026-12-02): a shader's f32 -> f16 conversions round as
     * the driver likes unless the module asks for round-to-nearest-even, and
     * NVIDIA's (a T4, driver 595) truncate: test_vk_ops' f16 matmul_cm
     * checks fail on it at rel L2 4-9e-4, and pass against a reference that
     * truncates. spirv_rte16() asks, where the device can set the f16 mode
     * alone; with INDEPENDENCE_NONE (ANV) it would have to set every width
     * together, which this leaves alone. */
    VkPhysicalDeviceFloatControlsProperties fcp;
    memset(&fcp, 0, sizeof(fcp));
    fcp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES;
    VkPhysicalDeviceProperties2 fp2;
    memset(&fp2, 0, sizeof(fp2));
    fp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    fp2.pNext = &fcp;
    vkGetPhysicalDeviceProperties2(c->phys, &fp2);
    c->rte16 = fcp.shaderRoundingModeRTEFloat16 &&
               fcp.roundingModeIndependence == VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL;
    /* Subgroup size control (2026-11-15): without it a driver may run a
     * compute pipeline in subgroups narrower than gl_SubgroupSize says (ANV
     * on an Iris Xe: 16 live lanes of a reported 32), which breaks kernels
     * that split work by lane (matvec_q8.comp). Those kernels combine the
     * lanes' partials with subgroup shuffles, so a device without them in
     * compute shaders gets no range either. */
    if (has_sgc_ext && fsg.subgroupSizeControl && fsg.computeFullSubgroups &&
        (sgc.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) && sgc.minSubgroupSize > 0 &&
        (sg.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
        (sg.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT)) {
        c->sg_min = sgc.minSubgroupSize;
        c->sg_max = sgc.maxSubgroupSize;
    }
    if (!f12.bufferDeviceAddress) {
        set_err(err, err_cap, "device lacks bufferDeviceAddress", VK_ERROR_FEATURE_NOT_PRESENT);
        vkDestroyInstance(c->inst, NULL); free(c); return NULL;
    }
    /* Enable exactly what the shaders use. */
    VkPhysicalDeviceVulkan12Features e12;
    memset(&e12, 0, sizeof(e12));
    e12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    e12.bufferDeviceAddress = VK_TRUE;
    e12.shaderFloat16 = f12.shaderFloat16;
    e12.shaderInt8 = f12.shaderInt8;
    e12.storageBuffer8BitAccess = f12.storageBuffer8BitAccess;
    e12.scalarBlockLayout = f12.scalarBlockLayout;
    e12.vulkanMemoryModel = c->coopmat ? VK_TRUE : VK_FALSE;
    if (!f12.timelineSemaphore) c->xfam = UINT32_MAX;
    e12.timelineSemaphore = c->xfam != UINT32_MAX ? VK_TRUE : VK_FALSE;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR ecm;
    memset(&ecm, 0, sizeof(ecm));
    ecm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    ecm.cooperativeMatrix = VK_TRUE;
    if (c->coopmat) e12.pNext = &ecm;
    VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR eid;
    memset(&eid, 0, sizeof(eid));
    eid.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES_KHR;
    eid.shaderIntegerDotProduct = VK_TRUE;
    if (c->idot) { eid.pNext = e12.pNext; e12.pNext = &eid; }
    VkPhysicalDeviceSubgroupSizeControlFeaturesEXT esg;
    memset(&esg, 0, sizeof(esg));
    esg.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT;
    esg.subgroupSizeControl = VK_TRUE;
    esg.computeFullSubgroups = VK_TRUE;
    if (c->sg_min) { esg.pNext = e12.pNext; e12.pNext = &esg; }
    VkPhysicalDeviceVulkan11Features e11;
    memset(&e11, 0, sizeof(e11));
    e11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    e11.storageBuffer16BitAccess = f11.storageBuffer16BitAccess;
    e11.pNext = &e12;
    VkPhysicalDeviceFeatures2 e2;
    memset(&e2, 0, sizeof(e2));
    e2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    e2.features.shaderInt64 = f2.features.shaderInt64;
    e2.features.shaderInt16 = f2.features.shaderInt16;
    e2.pNext = &e11;
    if (!f12.storageBuffer8BitAccess || !f11.storageBuffer16BitAccess || !f2.features.shaderInt64) {
        set_err(err, err_cap, "device lacks 8/16-bit storage or int64", VK_ERROR_FEATURE_NOT_PRESENT);
        vkDestroyInstance(c->inst, NULL); free(c); return NULL;
    }
    /* SYNC_FD fence export (Linux drivers: NVIDIA, Mesa); off elsewhere and
     * with DAVROS_VK_NO_FENCE_FD=1 (the step then waits on the device thread). */
    {
        VkPhysicalDeviceExternalFenceInfo fi = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_FENCE_INFO, NULL,
                                                 VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT };
        VkExternalFenceProperties fp = { VK_STRUCTURE_TYPE_EXTERNAL_FENCE_PROPERTIES, NULL, 0, 0, 0 };
        vkGetPhysicalDeviceExternalFenceProperties(c->phys, &fi, &fp);
        const char *nf = getenv("DAVROS_VK_NO_FENCE_FD");
        c->fence_fd_ok = has_device_ext(c->phys, VK_KHR_EXTERNAL_FENCE_FD_EXTENSION_NAME) &&
                         (fp.externalFenceFeatures & VK_EXTERNAL_FENCE_FEATURE_EXPORTABLE_BIT) &&
                         !(nf && nf[0] == '1');
    }
    const char *exts[4];
    uint32_t n_ext = 0;
    if (c->sg_min) exts[n_ext++] = VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME;
    if (c->coopmat) exts[n_ext++] = VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME;
    if (c->idot) exts[n_ext++] = VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME;
    if (c->fence_fd_ok) exts[n_ext++] = VK_KHR_EXTERNAL_FENCE_FD_EXTENSION_NAME;
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &e2, 0,
                               c->xfam != UINT32_MAX ? 2u : 1u, qci, 0, NULL, n_ext,
                               n_ext ? exts : NULL, NULL };
    r = vkCreateDevice(c->phys, &dci, NULL, &c->dev);
    if (r != VK_SUCCESS) { set_err(err, err_cap, "vkCreateDevice failed", r); vkDestroyInstance(c->inst, NULL); free(c); return NULL; }
    vkGetDeviceQueue(c->dev, c->qfam, 0, &c->queue);
    VkCommandPoolCreateInfo pci = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, NULL,
                                    VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, c->qfam };
    vkCreateCommandPool(c->dev, &pci, NULL, &c->pool);
    VkCommandBufferAllocateInfo cai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, c->pool,
                                        VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1 };
    vkAllocateCommandBuffers(c->dev, &cai, &c->cmd);
    c->cur = c->cmd;
    c->cur_entry = -1;
#ifndef NDEBUG
    const char *bs = getenv("DAVROS_VK_BARRIER_SKIP");
    if (bs && bs[0]) {
        c->bar_skip = (char *)malloc(strlen(bs) + 1);
        if (c->bar_skip) strcpy(c->bar_skip, bs);
    }
#endif
    const char *tf = getenv("DAVROS_TEST_VK_FAIL_FILE");
    if (tf && tf[0]) {
        c->test_fail_file = (char *)malloc(strlen(tf) + 1);
        if (c->test_fail_file) strcpy(c->test_fail_file, tf);
    }
    const char *tl = getenv("DAVROS_TEST_VK_LOST_FILE");
    if (tl && tl[0]) {
        c->test_lost_file = (char *)malloc(strlen(tl) + 1);
        if (c->test_lost_file) strcpy(c->test_lost_file, tl);
    }
    const char *ts = getenv("DAVROS_TEST_VK_SEG_FAIL_FILE");
    if (ts && ts[0]) {
        c->test_seg_fail_file = (char *)malloc(strlen(ts) + 1);
        if (c->test_seg_fail_file) strcpy(c->test_seg_fail_file, ts);
    }
    const char *cc = getenv("DAVROS_VK_CMD_CACHE");
    c->cache_off = cc && cc[0] == '0';
    for (int i = 0; i < VK_CMD_CACHE; i++) vkAllocateCommandBuffers(c->dev, &cai, &c->cache[i].cmd);
    VkExportFenceCreateInfo efi = { VK_STRUCTURE_TYPE_EXPORT_FENCE_CREATE_INFO, NULL,
                                    VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT };
    VkFenceCreateInfo fci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, c->fence_fd_ok ? &efi : NULL, 0 };
    vkCreateFence(c->dev, &fci, NULL, &c->fence);
    if (c->fence_fd_ok) {
        c->get_fence_fd = (PFN_vkGetFenceFdKHR)vkGetDeviceProcAddr(c->dev, "vkGetFenceFdKHR");
        if (!c->get_fence_fd) c->fence_fd_ok = 0;
    }
    if (c->xfam != UINT32_MAX) xfer_start(c);
    wait_offload_init(c);
    if (c->props.limits.timestampComputeAndGraphics) {
        VkQueryPoolCreateInfo bqi = { VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, NULL, 0,
                                      VK_QUERY_TYPE_TIMESTAMP, 2, 0 };
        if (vkCreateQueryPool(c->dev, &bqi, NULL, &c->busy_qp) != VK_SUCCESS) c->busy_qp = VK_NULL_HANDLE;
    }
    const char *prof = getenv("DAVROS_VK_PROFILE");
    if (prof && prof[0] == '1' && c->props.limits.timestampComputeAndGraphics) {
        VkQueryPoolCreateInfo qpi = { VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, NULL, 0,
                                      VK_QUERY_TYPE_TIMESTAMP, 2 * VK_PROF_MAX, 0 };
        if (vkCreateQueryPool(c->dev, &qpi, NULL, &c->qp) != VK_SUCCESS) c->qp = VK_NULL_HANDLE;
    }
    c->staging = vk_buf_new(c, STAGING_BYTES, VK_BUF_READBACK);   /* uploads and downloads */
    if (!c->staging) { set_err(err, err_cap, "staging buffer", VK_ERROR_OUT_OF_DEVICE_MEMORY); vk_close(c); return NULL; }
    warn_runtime_pm(c);
    return c;
}

void vk_close(VkCtx *c) {
    if (!c) return;
    if (c->bar_skip)
        fprintf(stderr, "[vk] barrier audit: %lu barrier(s) left out (DAVROS_VK_BARRIER_SKIP=%s)\n",
                c->bar_skipped, c->bar_skip);
    free(c->bar_skip);
    free(c->test_fail_file);
    free(c->test_lost_file);
    free(c->test_seg_fail_file);
    if (c->dev) vkDeviceWaitIdle(c->dev);
    if (c->staging) vk_buf_free(c, c->staging);
    if (c->fence) vkDestroyFence(c->dev, c->fence, NULL);
#if !defined(_WIN32)
    if (c->fence_dup >= 0) close(c->fence_dup);
#endif
    if (c->xsem) vkDestroySemaphore(c->dev, c->xsem, NULL);
    if (c->xpool) vkDestroyCommandPool(c->dev, c->xpool, NULL);
    if (c->qp) vkDestroyQueryPool(c->dev, c->qp, NULL);
    if (c->busy_qp) vkDestroyQueryPool(c->dev, c->busy_qp, NULL);
    if (c->pool) vkDestroyCommandPool(c->dev, c->pool, NULL);
    if (c->dev) vkDestroyDevice(c->dev, NULL);
    if (c->inst) vkDestroyInstance(c->inst, NULL);
    free(c);
}

const char *vk_device_name(const VkCtx *c) { return c ? c->props.deviceName : ""; }
uint32_t vk_vendor_id(const VkCtx *c) { return c ? c->props.vendorID : 0; }
uint32_t vk_device_id(const VkCtx *c) { return c ? c->props.deviceID : 0; }
int vk_q5k_env(const VkCtx *c) { return c ? c->q5k_env : -1; }
void vk_device_driver(const VkCtx *c, char *buf, size_t cap) {
    if (!cap) return;
    buf[0] = '\0';
    if (!c) return;
    VkPhysicalDeviceDriverProperties dp;
    memset(&dp, 0, sizeof(dp));
    dp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
    VkPhysicalDeviceProperties2 p2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &dp, { 0 } };
    vkGetPhysicalDeviceProperties2(c->phys, &p2);
    snprintf(buf, cap, "%s %s %u api %u", dp.driverName, dp.driverInfo, (unsigned)c->props.driverVersion,
             (unsigned)c->props.apiVersion);
}

int vk_is_cpu_device(const VkCtx *c) { return c && c->props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU; }
size_t vk_device_free_bytes(const VkCtx *c) {
    if (!c || !has_device_ext(c->phys, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME)) return 0;
    VkPhysicalDeviceMemoryBudgetPropertiesEXT b;
    memset(&b, 0, sizeof(b));
    b.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
    VkPhysicalDeviceMemoryProperties2 mp;
    memset(&mp, 0, sizeof(mp));
    mp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
    mp.pNext = &b;
    vkGetPhysicalDeviceMemoryProperties2(c->phys, &mp);
    size_t free_bytes = 0;
    for (uint32_t i = 0; i < mp.memoryProperties.memoryHeapCount; i++)
        if ((mp.memoryProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) &&
            b.heapBudget[i] > b.heapUsage[i])
            free_bytes += (size_t)(b.heapBudget[i] - b.heapUsage[i]);
    return free_bytes;
}

int vk_device_is_host_memory(const VkCtx *c) {
    return c && (c->props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
                 c->props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU);
}
uint32_t vk_subgroup_size(const VkCtx *c) { return c ? c->subgroup : 0; }
int vk_has_coopmat(const VkCtx *c) { return c && c->coopmat; }
int vk_has_coopmat_s8(const VkCtx *c) { return c && c->coopmat_s8; }
int vk_has_idot(const VkCtx *c) { return c && c->idot; }
int vk_idot_emulated(const VkCtx *c) { return c && c->idot_emulated; }
const char *vk_kernel_why(const VkCtx *c, int which) {
    if (!c) return "device";
    return which == VK_WHY_COOPMAT ? c->cm_why : which == VK_WHY_COOPMAT_S8 ? c->cm8_why
                                                                            : c->idot_why;
}
void vk_subgroup_range(const VkCtx *c, uint32_t *min, uint32_t *max) {
    *min = c ? c->sg_min : 0;
    *max = c ? c->sg_max : 0;
}
size_t vk_device_local_bytes(const VkCtx *c) { return c ? c->local_bytes : 0; }
uint32_t vk_shared_bytes(const VkCtx *c) { return c ? c->props.limits.maxComputeSharedMemorySize : 0; }
size_t vk_max_buffer(const VkCtx *c, const char **why) {
    if (why) *why = c ? c->max_buf_why : "";
    return c ? c->max_buf : 0;
}
size_t vk_max_buffer_hard(const VkCtx *c, const char **why) {
    if (why) *why = c ? c->max_hard_why : "";
    return c ? c->max_hard : 0;
}
size_t vk_buf_too_big(VkCtx *c, int *hard) {
    if (hard) *hard = c ? c->too_big_hard : 0;
    if (!c) return 0;
    const size_t b = c->too_big;
    c->too_big = 0;
    c->too_big_hard = 0;
    return b;
}

/* buf_new's record of a buffer it could not make: refused past max_hard, or failed past
 * max_buf (the advisory limit is then the likely reason). */
static void note_too_big(VkCtx *c, size_t bytes, int hard) {
    if (bytes <= c->too_big) return;
    c->too_big = bytes;
    c->too_big_hard = hard;
}

static VkBuf *buf_new(VkCtx *c, size_t bytes, int host_visible, int shared);

VkBuf *vk_buf_new(VkCtx *c, size_t bytes, int host_visible) {
    return buf_new(c, bytes, host_visible, 0);
}

VkBuf *vk_buf_new_xfer(VkCtx *c, size_t bytes, int host_visible) {
    return buf_new(c, bytes, host_visible, c && c->xqueue != VK_NULL_HANDLE);
}

/* shared: both queue families use the buffer (concurrent sharing). */
static VkBuf *buf_new(VkCtx *c, size_t bytes, int host_visible, int shared) {
    if (!c || bytes == 0) return NULL;
    /* Past the hard limit the driver is not asked (invalid usage); between the advisory
     * limit and it, as below it, the driver decides. */
    if (bytes > c->max_hard) {
        note_too_big(c, bytes, 1);
        return NULL;
    }
    VkBuf *b = (VkBuf *)calloc(1, sizeof(*b));
    if (!b) return NULL;
    b->size = bytes;
    const uint32_t fams[2] = { c->qfam, c->xfam };
    VkBufferCreateInfo bci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, bytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        shared ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE, shared ? 2u : 0u,
        shared ? fams : NULL };
    if (vkCreateBuffer(c->dev, &bci, NULL, &b->buf) != VK_SUCCESS) {
        if (bytes > c->max_buf) note_too_big(c, bytes, 0);
        free(b);
        return NULL;
    }
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(c->dev, b->buf, &req);
    VkMemoryPropertyFlags want = host_visible
        ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
        : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    int mt = -1;
    /* Readback: host-cached memory. Uncached (write-combined) memory reads
     * at a small fraction of RAM speed: copying 10 MB of logits out of it
     * took 56 ms on an A10G. */
    if (host_visible == VK_BUF_READBACK)
        mt = find_mem(c, req.memoryTypeBits, want | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    /* Host RAM: a host-visible type that is not the device's own memory
     * (a ReBAR window would put it in VRAM). */
    for (uint32_t i = 0; host_visible == VK_BUF_HOST && mt < 0 && i < c->mem.memoryTypeCount; i++) {
        VkMemoryPropertyFlags f = c->mem.memoryTypes[i].propertyFlags;
        if ((req.memoryTypeBits & (1u << i)) && (f & want) == want &&
            !(f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
            mt = (int)i;
    }
    if (mt < 0) mt = find_mem(c, req.memoryTypeBits, want);
    if (mt < 0 && !host_visible) mt = find_mem(c, req.memoryTypeBits, 0);
    if (mt < 0) { vkDestroyBuffer(c->dev, b->buf, NULL); free(b); return NULL; }
    VkMemoryAllocateFlagsInfo fl = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, NULL,
                                     VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0 };
    VkMemoryAllocateInfo mai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &fl, req.size, (uint32_t)mt };
    if (vkAllocateMemory(c->dev, &mai, NULL, &b->mem) != VK_SUCCESS) {
        if (bytes > c->max_buf) note_too_big(c, bytes, 0);
        vkDestroyBuffer(c->dev, b->buf, NULL); free(b); return NULL;
    }
    vkBindBufferMemory(c->dev, b->buf, b->mem, 0);
    VkBufferDeviceAddressInfo ai = { VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, NULL, b->buf };
    b->addr = vkGetBufferDeviceAddress(c->dev, &ai);
    if (host_visible && vkMapMemory(c->dev, b->mem, 0, VK_WHOLE_SIZE, 0, &b->map) != VK_SUCCESS) b->map = NULL;
    return b;
}

void vk_buf_free(VkCtx *c, VkBuf *b) {
    if (!c || !b) return;
    if (b->map) vkUnmapMemory(c->dev, b->mem);
    vkDestroyBuffer(c->dev, b->buf, NULL);
    vkFreeMemory(c->dev, b->mem, NULL);
    free(b);
}

uint64_t vk_buf_addr(const VkBuf *b) { return b ? b->addr : 0; }
size_t vk_buf_size(const VkBuf *b) { return b ? b->size : 0; }
void *vk_buf_map(VkBuf *b) { return b ? b->map : NULL; }

/* Starts recording into cmd (flags: one-time or reusable). */
static int begin_into(VkCtx *c, VkCommandBuffer cmd, VkCommandBufferUsageFlags flags) {
    vkResetCommandBuffer(cmd, 0);
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, flags, NULL };
    if (vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS) return -1;
    c->cur = cmd;
    c->cur_replay = 0;
    c->dispatched = 0;
    if (c->qp) { vkCmdResetQueryPool(cmd, c->qp, 0, 2 * VK_PROF_MAX); c->nq = 0; }
    if (c->busy_qp) {
        vkCmdResetQueryPool(cmd, c->busy_qp, 0, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, c->busy_qp, 0);
    }
    return 0;
}

/* Host bookkeeping every submitted buffer needs, recorded or replayed. */
static void begin_step(VkCtx *c) {
    c->rec_chained = c->collected;
    c->collected = 0;
    c->busy_open = c->busy_qp != VK_NULL_HANDLE;
    c->prof_host_ns -= now_ns();
}

int vk_begin(VkCtx *c) {
    c->cur_entry = -1;
    if (begin_into(c, c->cmd, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT) != 0) return -1;
    begin_step(c);
    return 0;
}

int vk_begin_cached(VkCtx *c, uint64_t key) {
    /* Per-dispatch profiling names each timestamp pair at record time:
     * replays would mislabel them, so it records every time. */
    if (key == 0 || c->qp || c->cache_off) return vk_begin(c) == 0 ? 0 : -1;
    int victim = 0;
    for (int i = 0; i < VK_CMD_CACHE; i++) {
        if (c->cache[i].key == key) {
            c->cache[i].used = ++c->cache_clock;
            c->cur = c->cache[i].cmd;
            c->cur_replay = 1;
            c->cur_entry = -1;
            begin_step(c);
            atomic_fetch_add(&c->cmd_replays, 1);
            return 1;
        }
        if (c->cache[i].used < c->cache[victim].used) victim = i;
    }
    c->cache[victim].key = 0;   /* valid again once its recording ends (submit) */
    c->cache[victim].used = ++c->cache_clock;
    if (begin_into(c, c->cache[victim].cmd, 0) != 0) return -1;
    c->cur_entry = victim;
    c->pending_key = key;
    begin_step(c);
    atomic_fetch_add(&c->cmd_records, 1);
    return 0;
}

void vk_cmd_cache_stats(const VkCtx *c, unsigned long long *replays, unsigned long long *records) {
    *replays = c ? atomic_load(&((VkCtx *)c)->cmd_replays) : 0;
    *records = c ? atomic_load(&((VkCtx *)c)->cmd_records) : 0;
}

void vk_cmd_cache_set(VkCtx *c, int on) {
    if (c) c->cache_off = !on;
}

/* Whether DAVROS_VK_BARRIER_SKIP names site, an exact item of its comma
 * list (so "vk_model.c:12" does not match "vk_model.c:1294"); counts the
 * barriers it leaves out. Never true in a build with NDEBUG. */
static int skip_barrier(VkCtx *c, const char *site) {
    if (!c->bar_skip) return 0;
    size_t n = strlen(site);
    for (const char *p = c->bar_skip; *p; ) {
        const char *e = strchr(p, ',');
        size_t len = e ? (size_t)(e - p) : strlen(p);
        if (len == n && strncmp(p, site, n) == 0) {
            c->bar_skipped++;
            return 1;
        }
        if (!e) break;
        p = e + 1;
    }
    return 0;
}

/* Orders every compute and transfer access before it with every one after:
 * writes before reads, and writes before writes (a later copy into a
 * buffer an earlier copy wrote, as the classifier's passes do). */
void vk_barrier_at(VkCtx *c, const char *site) {
    if (skip_barrier(c, site)) return;
    VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL,
        VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT |
        VK_ACCESS_TRANSFER_WRITE_BIT };
    vkCmdPipelineBarrier(c->cur, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);
}

/* Copies a size that is not a multiple of 16 bytes as two regions, the
 * 16-byte multiple and the rest. Mesa's ANV (UHD 630, Mesa 26.2.7) copies
 * a buffer as a surface whose texel is the largest power of two dividing
 * the offsets and the size, and a copy recorded after a dispatch in the
 * same command buffer with 4-byte texels left some of them unwritten
 * (200-900 of 8 x 32003 logits; synchronization validation finds no
 * hazard). 16-byte texels copy right. NB: offsets that are not multiples
 * of 16 still get the narrow texel for the whole copy, so a copy recorded
 * after a dispatch must start at multiples of 16 bytes (vk_model.c's do:
 * rows of dim floats, LOGIT_ROWS passes of logits); the assert holds new
 * callers to that. */
void vk_copy(VkCtx *c, const VkBuf *src, size_t src_off, VkBuf *dst, size_t dst_off, size_t bytes) {
    assert(!c->dispatched || (src_off % 16 == 0 && dst_off % 16 == 0));
    size_t body = bytes / 16 * 16;
    VkBufferCopy rg[2] = { { src_off, dst_off, body },
                           { src_off + body, dst_off + body, bytes - body } };
    if (body == 0 || body == bytes)
        vkCmdCopyBuffer(c->cur, src->buf, dst->buf, 1, &rg[body == 0]);
    else
        vkCmdCopyBuffer(c->cur, src->buf, dst->buf, 2, rg);
}

/* Makes every write of the recording available to the host: a fence
 * signal's access scope holds device accesses only, so without it the
 * host's reads of logits_host, hidden_host or the staging buffer after the
 * fence wait are not guaranteed to see the copies into them (Vulkan spec,
 * "Fences", the note on host visibility). Host-coherent memory (every
 * mapped buffer here) then needs no vkInvalidateMappedMemoryRanges. */
static void host_read_barrier(VkCtx *c) {
    if (skip_barrier(c, "host_read")) return;
    VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL,
                           VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                           VK_ACCESS_HOST_READ_BIT };
    vkCmdPipelineBarrier(c->cur,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
}

static int submit(VkCtx *c) {
    if (!c->cur_replay) host_read_barrier(c);   /* a replay has it from its recording */
    if (c->busy_open) {
        if (!c->cur_replay) vkCmdWriteTimestamp(c->cur, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, c->busy_qp, 1);
        c->busy_open = 0;
        c->busy_pending = 1;
        c->pend_chained = c->rec_chained;
    }
    if (!c->cur_replay) {
        if (vkEndCommandBuffer(c->cur) != VK_SUCCESS) return -1;
        /* A finished recording for vk_begin_cached: replayable from now on. */
        if (c->cur_entry >= 0) c->cache[c->cur_entry].key = c->pending_key;
        c->cur_entry = -1;
    }
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO, NULL, 0, NULL, NULL, 1, &c->cur, 0, NULL };
    /* After a vk_xfer_after: wait on the device for that copy. */
    const uint64_t wv = c->xwait;
    const VkPipelineStageFlags wst =
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkTimelineSemaphoreSubmitInfo tsi = { VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, NULL, 1,
                                          &wv, 0, NULL };
    if (wv) {
        si.pNext = &tsi;
        si.waitSemaphoreCount = 1;
        si.pWaitSemaphores = &c->xsem;
        si.pWaitDstStageMask = &wst;
    }
    c->xwait = 0;
    /* An armed fence is reset only once its step was collected: a submit
     * before that (vk_upload in a later begin) waits for it first. */
    if (c->wait_armed) {
        VkResult r = vkWaitForFences(c->dev, 1, &c->fence, VK_TRUE, 60ull * 1000 * 1000 * 1000);
        c->wfailed |= r != VK_SUCCESS;
        c->wait_armed = 0;
    }
    vkResetFences(c->dev, 1, &c->fence);
    return vkQueueSubmit(c->queue, 1, &si, c->fence) == VK_SUCCESS ? 0 : -1;
}

/* After the submit completed: GPU timestamps into the per-pipe totals, and
 * the step's start-to-end time into the device's busy total. */
static void collect_profile(VkCtx *c) {
    if (c->busy_pending) {
        uint64_t ts[2];
        c->busy_pending = 0;
        if (vkGetQueryPoolResults(c->dev, c->busy_qp, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT) == VK_SUCCESS && ts[1] >= ts[0]) {
            double per = (double)c->props.limits.timestampPeriod;
            atomic_fetch_add(&c->gpu_busy_ns, (unsigned long long)((double)(ts[1] - ts[0]) * per));
            atomic_fetch_add(&c->gpu_steps, 1);
            if (g_gap_sink && c->pend_chained && c->last_end_ts && ts[0] >= c->last_end_ts)
                g_gap_sink((double)(ts[0] - c->last_end_ts) * per / 1e9);
            c->last_end_ts = ts[1];
        }
    }
    c->prof_host_ns += now_ns();
    if (c->qp && c->nq > 0) {
        static uint64_t ts[2 * VK_PROF_MAX];
        if (vkGetQueryPoolResults(c->dev, c->qp, 0, 2 * c->nq, sizeof(uint64_t) * 2 * c->nq, ts,
                                  sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
            double per = (double)c->props.limits.timestampPeriod;
            for (uint32_t i = 0; i < c->nq; i++) {
                /* An end before its start (a reading the device got wrong, seen on a UHD 630
                 * under load) is counted apart, not as a 2^64 ns dispatch. */
                if (ts[2 * i + 1] < ts[2 * i]) { c->prof_bad++; continue; }
                double ns = (double)(ts[2 * i + 1] - ts[2 * i]) * per;
                c->qpipe[i]->prof_ns += ns;
                if (ns > c->qpipe[i]->prof_max_ns) c->qpipe[i]->prof_max_ns = ns;
                c->qpipe[i]->prof_n++;
            }
            if (ts[2 * c->nq - 1] >= ts[0]) {
                double g = (double)(ts[2 * c->nq - 1] - ts[0]) * per;
                c->prof_gpu_ns += g;
                if (g > c->prof_gpu_max_ns) c->prof_gpu_max_ns = g;
            }
        }
        c->prof_submits++;
    }
}

/* After a synchronous wait saw the fence signal (VK_SUCCESS): 1 when the
 * kernel signalled it with an error, as for a step's last submit
 * (fence_failed). A Vulkan fence reports only a lost device (ANV: the
 * context's reset stats), so a submit that i915's request watchdog
 * cancelled, with no reset, waits VK_SUCCESS though its work never ran
 * (row 5-143, arnold's UHD 630). Its sync_file carries the error: export
 * one and read its status. The export resets the fence (copy
 * transference), which submit() does before the next submit anyway. 0
 * where the fence cannot be exported (no SYNC_FD: an NVIDIA datacenter
 * driver, Windows), where a wait is all there is. */
static int sync_status_failed(VkCtx *c) {
    if (c->test_seg_fail_file && unlink(c->test_seg_fail_file) == 0) return 1;
#if defined(__linux__)
    if (!c->fence_fd_ok) return 0;
    VkFenceGetFdInfoKHR gi = { VK_STRUCTURE_TYPE_FENCE_GET_FD_INFO_KHR, NULL, c->fence,
                               VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT };
    int fd = -1;
    if (c->get_fence_fd(c->dev, &gi, &fd) != VK_SUCCESS) return 1;
    if (fd < 0) return 0;   /* already signalled without error: no sync_file to read */
    struct sync_file_info info;
    memset(&info, 0, sizeof(info));
    int failed = vk_sync_file_info(fd, &info) != 0 || info.status < 0;
    close(fd);
    return failed;
#else
    return 0;
#endif
}

int vk_submit_wait(VkCtx *c) {
    if (submit(c) != 0) return -1;
    VkResult r = vkWaitForFences(c->dev, 1, &c->fence, VK_TRUE, 60ull * 1000 * 1000 * 1000);
    if (r == VK_SUCCESS && sync_status_failed(c)) r = VK_ERROR_UNKNOWN;
    if (r == VK_SUCCESS) collect_profile(c);
    return r == VK_SUCCESS ? 0 : -1;
}

int vk_submit_wait_spin(VkCtx *c, long long spin_ns) {
    if (vk_submit_nowait(c) != 0) return -1;
    return vk_wait_spin(c, spin_ns);
}

int vk_submit_nowait(VkCtx *c) { return submit(c); }

double vk_now_ns(void) { return now_ns(); }

/* The transfer queue's pool, two command buffers and the timeline; on
 * any failure the context has no transfer queue. */
static void xfer_start(VkCtx *c) {
    vkGetDeviceQueue(c->dev, c->xfam, 0, &c->xqueue);
    VkCommandPoolCreateInfo pci = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, NULL,
                                    VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, c->xfam };
    VkCommandBufferAllocateInfo cai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL,
                                        VK_NULL_HANDLE, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 2 };
    VkSemaphoreTypeCreateInfo sti = { VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, NULL,
                                      VK_SEMAPHORE_TYPE_TIMELINE, 0 };
    VkSemaphoreCreateInfo sci = { VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &sti, 0 };
    int ok = c->xqueue != VK_NULL_HANDLE &&
             vkCreateCommandPool(c->dev, &pci, NULL, &c->xpool) == VK_SUCCESS;
    cai.commandPool = c->xpool;
    ok = ok && vkAllocateCommandBuffers(c->dev, &cai, c->xcmd) == VK_SUCCESS &&
         vkCreateSemaphore(c->dev, &sci, NULL, &c->xsem) == VK_SUCCESS;
    if (!ok) c->xqueue = VK_NULL_HANDLE;
}

int vk_has_xfer(const VkCtx *c) { return c && c->xqueue != VK_NULL_HANDLE; }

int vk_xfer_wait(VkCtx *c, int slot) {
    uint64_t want = c->xslot[slot & 1], now = 0;
    if (!want) return 0;
    /* Poll first: a blocking wait returns late on NVIDIA (vk_submit_wait_spin). */
    for (double t0 = now_ns(); now_ns() - t0 < 1e9;)
        if (vkGetSemaphoreCounterValue(c->dev, c->xsem, &now) != VK_SUCCESS || now >= want) break;
    if (now >= want) return 0;
    VkSemaphoreWaitInfo wi = { VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, NULL, 0, 1, &c->xsem, &want };
    return vkWaitSemaphores(c->dev, &wi, 60ull * 1000 * 1000 * 1000) == VK_SUCCESS ? 0 : -1;
}

int vk_xfer_copy(VkCtx *c, int slot, const VkBuf *src, VkBuf *dst, size_t bytes) {
    slot &= 1;
    if (!vk_has_xfer(c) || vk_xfer_wait(c, slot) != 0) return -1;
    VkCommandBuffer cb = c->xcmd[slot];
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL,
                                    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, NULL };
    VkBufferCopy rg = { 0, 0, bytes };
    if (vkResetCommandBuffer(cb, 0) != VK_SUCCESS || vkBeginCommandBuffer(cb, &bi) != VK_SUCCESS)
        return -1;
    vkCmdCopyBuffer(cb, src->buf, dst->buf, 1, &rg);
    if (vkEndCommandBuffer(cb) != VK_SUCCESS) return -1;
    uint64_t v = c->xval + 1;
    VkTimelineSemaphoreSubmitInfo tsi = { VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, NULL, 0,
                                          NULL, 1, &v };
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO, &tsi, 0, NULL, NULL, 1, &cb, 1, &c->xsem };
    if (vkQueueSubmit(c->xqueue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS) return -1;
    c->xval = v;
    c->xslot[slot] = v;
    return 0;
}

void vk_xfer_after(VkCtx *c, int slot) { c->xwait = c->xslot[slot & 1]; }

/* NB: only a step's last submit arms the fence for the host's wait
 * (vk_submit_async on a wait-offload context); segment spins never see an
 * armed one, since every caller submits first and submit() clears an armed
 * fence. A new caller must keep that order. */
int vk_wait_spin(VkCtx *c, long long spin_ns) {
    VkResult r = VK_NOT_READY;
    for (double t0 = now_ns(); r == VK_NOT_READY && now_ns() - t0 < (double)spin_ns;)
        r = vkGetFenceStatus(c->dev, c->fence);
    if (r == VK_NOT_READY)
        r = vkWaitForFences(c->dev, 1, &c->fence, VK_TRUE, 60ull * 1000 * 1000 * 1000);
    if (r == VK_SUCCESS && sync_status_failed(c)) r = VK_ERROR_UNKNOWN;
    if (r == VK_SUCCESS) collect_profile(c);
    return r == VK_SUCCESS ? 0 : -1;
}

int vk_has_fence_fd(const VkCtx *c) { return c && c->fence_fd_ok; }

int vk_has_wait_offload(const VkCtx *c) { return c && c->wait_offload; }

int vk_fence_wait(VkCtx *c, int64_t timeout_ns) {
    if (!c->wait_armed) return c->wfailed ? -1 : 0;
    VkResult r = vkWaitForFences(c->dev, 1, &c->fence, VK_TRUE,
                                 timeout_ns < 0 ? UINT64_MAX : (uint64_t)timeout_ns);
    if (r == VK_TIMEOUT) return 1;
    if (c->wfail_next) { c->wfail_next = 0; r = VK_ERROR_DEVICE_LOST; }
    c->wfailed = r != VK_SUCCESS;
    c->wait_armed = 0;
    return c->wfailed ? -1 : 0;
}

int vk_submit_async(VkCtx *c, int *fence_fd) {
    *fence_fd = -1;
    if (c->wait_offload) {
        if (submit(c) != 0) return -1;
        c->wait_armed = 1;
        c->wfailed = 0;
        return 0;
    }
    if (!c->fence_fd_ok) return vk_submit_wait(c);
    if (submit(c) != 0) return -1;
    /* SYNC_FD export has copy transference: the VkFence is reset by the
     * export, and the completion lives in the fd from here on. -1 with
     * VK_SUCCESS means the work had already finished. */
    VkFenceGetFdInfoKHR gi = { VK_STRUCTURE_TYPE_FENCE_GET_FD_INFO_KHR, NULL, c->fence,
                               VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT };
    int fd = -1;
    if (c->get_fence_fd(c->dev, &gi, &fd) != VK_SUCCESS) {
        /* Export failed: fall back to waiting here. The fence is still armed. */
        VkResult r = vkWaitForFences(c->dev, 1, &c->fence, VK_TRUE, 60ull * 1000 * 1000 * 1000);
        if (r == VK_SUCCESS) collect_profile(c);
        return r == VK_SUCCESS ? 0 : -1;
    }
    *fence_fd = fd;
    if (fd < 0) collect_profile(c);
#if defined(__linux__)
    else if ((c->fence_dup = fcntl(fd, F_DUPFD_CLOEXEC, 0)) < 0) c->wfail_next = 1;
#endif
    return 0;
}

/* Whether the step whose sync_file copy collect holds ended in an error,
 * and drops the copy. A fence the kernel cancelled signals with a negative
 * status (i915 cancels a request still running after its request timeout,
 * 20 s in Fedora's kernel, and resets the engine; a GPU hang does the
 * same): the sync_file polls readable as on success, and the step's
 * outputs were never written (2026-12-04, arnold's UHD 630: Gemma 3's
 * prompt steps returned all-zero logits). A copy that could not be made or
 * read counts as failed. */
static int fence_failed(VkCtx *c) {
    if (!c->fence_fd_ok) return 0;   /* wait-offload contexts: vk_fence_wait has the status */
    int failed = c->wfail_next;
    c->wfail_next = 0;
#if defined(__linux__)
    if (c->fence_dup >= 0) {
        struct sync_file_info info;
        memset(&info, 0, sizeof(info));
        failed |= vk_sync_file_info(c->fence_dup, &info) != 0 || info.status < 0;
        close(c->fence_dup);
        c->fence_dup = -1;
    }
#endif
    return failed;
}

int vk_submit_collect(VkCtx *c) {
    c->collected = 1;
    if (fence_failed(c)) return -1;
    if (c->wait_offload) {
        /* Nobody took the wait (begin's caller was not the engine): the
         * step is waited for here, as a synchronous one is. */
        while (vk_fence_wait(c, -1) == 1) {}
        int failed = c->wfailed;
        c->wfailed = 0;
        if (failed) return -1;
    }
    if (c->test_fail_file && unlink(c->test_fail_file) == 0) return -1;
    if (c->test_lost_file && unlink(c->test_lost_file) == 0) {
        c->lost = 1;
        return -1;
    }
    collect_profile(c);
    return 0;
}

/* After a failed step only (it waits for the queue): a device the driver
 * lost (an i915 reset leaves ANV's queue answering VK_ERROR_DEVICE_LOST,
 * while the step's exported fence reads VK_NOT_READY; arnold's UHD 630,
 * 2026-12-04) stays lost, and every later submit fails. */
int vk_device_lost(VkCtx *c) {
    if (!c) return 0;
    if (!c->lost) c->lost = vkQueueWaitIdle(c->queue) == VK_ERROR_DEVICE_LOST;
    return c->lost;
}

void vk_test_fail_next_wait(VkCtx *c) {
    if (c->wait_offload || c->fence_fd_ok) c->wfail_next = 1;
}

int vk_upload(VkCtx *c, VkBuf *dst, size_t dst_off, const void *src, size_t bytes) {
    const char *p = (const char *)src;
    while (bytes > 0) {
        size_t n = bytes < STAGING_BYTES ? bytes : STAGING_BYTES;
        memcpy(c->staging->map, p, n);
        if (vk_begin(c) != 0) return -1;
        vk_copy(c, c->staging, 0, dst, dst_off, n);
        if (vk_submit_wait(c) != 0) return -1;
        p += n; dst_off += n; bytes -= n;
    }
    return 0;
}

/* The regions of one vkCmdCopyBuffer in vk_runs_io; a staging fill with
 * more runs records several. */
#define RUNS_REGIONS 512

int vk_runs_io(VkCtx *c, VkBuf *buf, const VkRun *runs, size_t n, void *host, int up) {
    unsigned char *h = (unsigned char *)host;
    VkBufferCopy rg[RUNS_REGIONS];
    size_t i = 0, part = 0;   /* the next run, and the bytes of it already moved */
    while (i < n) {
        /* Step 1: one staging buffer's worth, recorded as copy regions, a copy command for
         * each stretch of runs in one buffer. */
        if (vk_begin(c) != 0) return -1;
        size_t fill = 0;
        uint32_t nr = 0;
        VkBuf *cb = runs[i].buf ? runs[i].buf : buf;   /* the regions' buffer */
        while (i < n && fill < STAGING_BYTES) {
            VkBuf *rb = runs[i].buf ? runs[i].buf : buf;
            if (rb != cb && nr) {
                vkCmdCopyBuffer(c->cur, up ? c->staging->buf : cb->buf,
                                up ? cb->buf : c->staging->buf, nr, rg);
                nr = 0;
            }
            cb = rb;
            size_t len = runs[i].bytes - part;
            if (len > STAGING_BYTES - fill) len = STAGING_BYTES - fill;
            const size_t dev = runs[i].off + part;
            rg[nr].srcOffset = up ? fill : dev;
            rg[nr].dstOffset = up ? dev : fill;
            rg[nr].size = len;
            fill += len;
            part += len;
            if (part == runs[i].bytes) {
                i++;
                part = 0;
            }
            if (++nr == RUNS_REGIONS) {
                vkCmdCopyBuffer(c->cur, up ? c->staging->buf : cb->buf,
                                up ? cb->buf : c->staging->buf, nr, rg);
                nr = 0;
            }
        }
        if (nr) vkCmdCopyBuffer(c->cur, up ? c->staging->buf : cb->buf,
                                up ? cb->buf : c->staging->buf, nr, rg);
        /* Step 2: the host side, before the submit (up) or after it. */
        if (up) memcpy(c->staging->map, h, fill);
        if (vk_submit_wait(c) != 0) return -1;
        if (!up) memcpy(h, c->staging->map, fill);
        h += fill;
    }
    return 0;
}

int vk_download(VkCtx *c, const VkBuf *src, size_t src_off, void *dst, size_t bytes) {
    char *p = (char *)dst;
    while (bytes > 0) {
        size_t n = bytes < STAGING_BYTES ? bytes : STAGING_BYTES;
        if (vk_begin(c) != 0) return -1;
        vk_copy(c, src, src_off, c->staging, 0, n);
        if (vk_submit_wait(c) != 0) return -1;
        memcpy(p, c->staging->map, n);
        p += n; src_off += n; bytes -= n;
    }
    return 0;
}

/* A copy of SPIR-V module m (n words) that asks for round-to-nearest-even
 * f16 conversions: the RoundingModeRTE capability, the SPV_KHR_float_controls
 * extension (core in Vulkan 1.2, declared all the same), and the execution
 * mode RoundingModeRTE 16 on its first entry point (each davros shader has
 * one), as llama.cpp patches its
 * shaders where the device allows it. The module's layout fixes where each
 * goes: capabilities first, then extensions, then (after the imports and
 * the memory model) the entry point and its execution modes. *out_words is
 * the copy's length; NULL on a module it cannot read (no entry point) or
 * without memory, and the caller then uses m as it is. Words are counted,
 * never trusted past n. */
static uint32_t *spirv_rte16(const uint32_t *m, size_t n, size_t *out_words) {
    enum { OP_EXTENSION = 10, OP_ENTRY_POINT = 15, OP_EXECUTION_MODE = 16, OP_CAPABILITY = 17,
           CAP_RTE = 4467, MODE_RTE = 4462 };
    static const char ext[] = "SPV_KHR_float_controls";   /* 23 bytes with its NUL: 6 words */
    enum { EXT_WORDS = 1 + (sizeof(ext) + 3) / 4 };
    size_t cap_end = 5, ext_end = 0, entry_end = 0, entry_id = 0;
    for (size_t i = 5; i < n; ) {
        uint32_t op = m[i] & 0xffffu, len = m[i] >> 16;
        if (len == 0 || i + len > n) return NULL;
        if (op == OP_CAPABILITY) cap_end = i + len;
        if (op == OP_EXTENSION) ext_end = i + len;
        if (op == OP_ENTRY_POINT && len >= 3) {
            if (!entry_end) entry_id = m[i + 2];
            entry_end = i + len;
        } else if (entry_end) {
            break;   /* the execution modes follow the last entry point */
        }
        i += len;
    }
    if (!entry_end) return NULL;
    if (!ext_end) ext_end = cap_end;
    size_t add = 2 + EXT_WORDS + 4;
    uint32_t *o = (uint32_t *)malloc((n + add) * sizeof(uint32_t));
    if (!o) return NULL;
    uint32_t ext_op[EXT_WORDS];
    memset(ext_op, 0, sizeof(ext_op));
    ext_op[0] = (uint32_t)EXT_WORDS << 16 | OP_EXTENSION;
    memcpy(&ext_op[1], ext, sizeof(ext));
    const uint32_t cap_op[2] = { 2u << 16 | OP_CAPABILITY, CAP_RTE };
    const uint32_t mode_op[4] = { 4u << 16 | OP_EXECUTION_MODE, (uint32_t)entry_id, MODE_RTE, 16 };
    /* Copy in order, each insertion at its place (cap_end <= ext_end < entry_end). */
    size_t w = 0;
    memcpy(o + w, m, cap_end * 4); w += cap_end;
    memcpy(o + w, cap_op, sizeof(cap_op)); w += 2;
    memcpy(o + w, m + cap_end, (ext_end - cap_end) * 4); w += ext_end - cap_end;
    memcpy(o + w, ext_op, sizeof(ext_op)); w += EXT_WORDS;
    memcpy(o + w, m + ext_end, (entry_end - ext_end) * 4); w += entry_end - ext_end;
    memcpy(o + w, mode_op, sizeof(mode_op)); w += 4;
    memcpy(o + w, m + entry_end, (n - entry_end) * 4); w += n - entry_end;
    *out_words = w;
    return o;
}

VkPipe *vk_pipe_new(VkCtx *c, const uint32_t *spirv, size_t spirv_bytes, uint32_t push_bytes,
                    const uint32_t *spec, uint32_t n_spec) {
    return vk_pipe_new_sg(c, spirv, spirv_bytes, push_bytes, spec, n_spec, 0);
}

VkPipe *vk_pipe_new_sg(VkCtx *c, const uint32_t *spirv, size_t spirv_bytes, uint32_t push_bytes,
                       const uint32_t *spec, uint32_t n_spec, uint32_t subgroup) {
    if (subgroup && (subgroup < c->sg_min || subgroup > c->sg_max)) return NULL;
    if (n_spec > VK_PIPE_MAX_SPEC) {
        fprintf(stderr,
                "[vulkan] error: a pipeline with %u specialization constants (at most %d)\n",
                n_spec, VK_PIPE_MAX_SPEC);
        return NULL;
    }
    VkPipe *p = (VkPipe *)calloc(1, sizeof(*p));
    if (!p) return NULL;
    p->push_bytes = push_bytes;
    size_t rte_words = 0;
    uint32_t *rte = c->rte16 ? spirv_rte16(spirv, spirv_bytes / 4, &rte_words) : NULL;
    VkShaderModuleCreateInfo smi = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0,
                                     rte ? rte_words * 4 : spirv_bytes, rte ? rte : spirv };
    VkResult mr = vkCreateShaderModule(c->dev, &smi, NULL, &p->mod);
    free(rte);
    if (mr != VK_SUCCESS) { free(p); return NULL; }
    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes };
    VkPipelineLayoutCreateInfo pli = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 0, NULL,
                                       push_bytes ? 1u : 0u, push_bytes ? &pcr : NULL };
    vkCreatePipelineLayout(c->dev, &pli, NULL, &p->layout);
    VkSpecializationMapEntry me[VK_PIPE_MAX_SPEC];
    for (uint32_t i = 0; i < n_spec; i++) {
        me[i].constantID = i;
        me[i].offset = i * (uint32_t)sizeof(uint32_t);
        me[i].size = sizeof(uint32_t);
    }
    VkSpecializationInfo si = { n_spec, me, n_spec * sizeof(uint32_t), spec };
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT rs = {
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT, NULL, subgroup };
    VkPipelineShaderStageCreateInfo st = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, subgroup ? &rs : NULL,
                                           subgroup ? VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT_EXT : 0,
                                           VK_SHADER_STAGE_COMPUTE_BIT, p->mod, "main", n_spec ? &si : NULL };
    VkComputePipelineCreateInfo cpi = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, NULL, 0, st,
                                        p->layout, VK_NULL_HANDLE, 0 };
    if (vkCreateComputePipelines(c->dev, VK_NULL_HANDLE, 1, &cpi, NULL, &p->pipe) != VK_SUCCESS) {
        vkDestroyPipelineLayout(c->dev, p->layout, NULL);
        vkDestroyShaderModule(c->dev, p->mod, NULL);
        free(p);
        return NULL;
    }
    return p;
}

void vk_pipe_free(VkCtx *c, VkPipe *p) {
    if (!c || !p) return;
    vkDestroyPipeline(c->dev, p->pipe, NULL);
    vkDestroyPipelineLayout(c->dev, p->layout, NULL);
    vkDestroyShaderModule(c->dev, p->mod, NULL);
    free(p);
}

void vk_dispatch(VkCtx *c, const VkPipe *p, const void *push, uint32_t gx, uint32_t gy, uint32_t gz) {
    int q = c->qp && c->nq < VK_PROF_MAX;
    if (q) vkCmdWriteTimestamp(c->cur, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, c->qp, 2 * c->nq);
    vkCmdBindPipeline(c->cur, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
    if (p->push_bytes && push)
        vkCmdPushConstants(c->cur, p->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, p->push_bytes, push);
    vkCmdDispatch(c->cur, gx, gy, gz);
    c->dispatched = 1;
    if (q) {
        vkCmdWriteTimestamp(c->cur, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, c->qp, 2 * c->nq + 1);
        c->qpipe[c->nq++] = (struct VkPipe *)p;
    }
}

int vk_profiling(const VkCtx *c) { return c && c->qp; }

void vk_busy(const VkCtx *c, unsigned long long *busy_ns, unsigned long long *steps) {
    *busy_ns = c ? atomic_load(&((VkCtx *)c)->gpu_busy_ns) : 0;
    *steps = c ? atomic_load(&((VkCtx *)c)->gpu_steps) : 0;
}

void vk_busy_reset(VkCtx *c) {
    if (!c) return;
    atomic_store(&c->gpu_busy_ns, 0);
    atomic_store(&c->gpu_steps, 0);
    c->last_end_ts = 0;
}

void vk_pipe_set_name(VkPipe *p, const char *name) {
    if (p) snprintf(p->name, sizeof(p->name), "%s", name);
}

const char *vk_pipe_name(const VkPipe *p) { return p ? p->name : ""; }

void vk_profile_report(VkCtx *c, VkPipe *const *pipes, int n, FILE *f) {
    if (!c || !c->qp || c->prof_submits == 0) return;
    double sub = (double)c->prof_submits;
    fprintf(f, "[vk profile] %llu submits: host %.3f ms, gpu %.3f ms per submit, max %.3f ms, %llu "
            "bad timestamp pairs\n", (unsigned long long)c->prof_submits,
            c->prof_host_ns / sub / 1e6, c->prof_gpu_ns / sub / 1e6, c->prof_gpu_max_ns / 1e6,
            (unsigned long long)c->prof_bad);
    for (int i = 0; i < n; i++) {
        VkPipe *p = pipes[i];
        if (!p || p->prof_n == 0) continue;
        fprintf(f, "  %-12s %8.3f ms/submit  %7.1f us/dispatch  %6.1f dispatches/submit  max %.1f "
                "us\n",
                p->name, p->prof_ns / sub / 1e6, p->prof_ns / (double)p->prof_n / 1e3,
                (double)p->prof_n / sub, p->prof_max_ns / 1e3);
        p->prof_ns = 0; p->prof_max_ns = 0; p->prof_n = 0;
    }
    c->prof_gpu_ns = c->prof_host_ns = c->prof_gpu_max_ns = 0; c->prof_submits = 0; c->prof_bad = 0;
}
