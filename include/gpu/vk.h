#ifndef DAVROS_GPU_VK_H
#define DAVROS_GPU_VK_H

/*
 * gpu/vk — a small Vulkan compute runtime for davros (2026-11-11, ROADMAP
 * Stage 5: Vulkan is the first GPU backend).
 *
 * Deliberately narrow: one physical device, one compute queue, device-local
 * buffers addressed by 64-bit device addresses (VK_KHR_buffer_device_address,
 * core in 1.2), so a dispatch is "pipeline + push constants holding buffer
 * addresses and sizes" and there are no descriptor sets to manage. Work is
 * recorded into a command buffer, submitted, and waited on with a fence, on
 * the calling thread (the engine's device worker; never a libxtc fiber).
 *
 * Built only with `make VULKAN=1` (CMake -DDAVROS_VULKAN=ON), into the module
 * davros-vulkan.so (gpu/vk_backend.c, 2026-11-15); nothing outside src/gpu/
 * includes it but the Vulkan tests, which link the module's objects.
 */


#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

typedef struct VkCtx VkCtx;
typedef struct VkBuf VkBuf;
typedef struct VkPipe VkPipe;

/* Opens the Vulkan instance and device. index -1 picks the first discrete
 * GPU, else the first integrated GPU, else any device (llvmpipe in tests).
 * Returns NULL with a reason in err (may be NULL). */
VkCtx *vk_open(int index, char *err, size_t err_cap);
void   vk_close(VkCtx *c);
/* 1 when the PCI device domain:bus:dev.fn under sysfs_root ("/sys") is
 * bound to nouveau with runtime power management on (power/control
 * "auto"), with the warning and its fix in why; else 0 (also off Linux).
 * vk_open prints that warning on stderr for the device it opens. */
int    vk_runtime_pm_risk(const char *sysfs_root, unsigned domain, unsigned bus, unsigned dev,
                          unsigned fn, char *why, size_t why_cap);
const char *vk_device_name(const VkCtx *c);
/* The device's PCI vendor and device IDs (VkPhysicalDeviceProperties); 0 without one. */
uint32_t vk_vendor_id(const VkCtx *c);
uint32_t vk_device_id(const VkCtx *c);
/* DAVROS_VK_Q5K as vk_open read it: 1 native, 0 q8, -1 unset (vk_q5k_native). */
int vk_q5k_env(const VkCtx *c);
/* "<driver name> <driver info> <driverVersion> api <apiVersion>" of the
 * device (VkPhysicalDeviceDriverProperties, Vulkan 1.2) into buf. */
void   vk_device_driver(const VkCtx *c, char *buf, size_t cap);
int    vk_is_cpu_device(const VkCtx *c);   /* llvmpipe / SwiftShader */
/* An integrated or software device: its device-local heap is host RAM. */
int    vk_device_is_host_memory(const VkCtx *c);
/* Bytes free now on the device-local heaps (VK_EXT_memory_budget: budget
 * less usage, summed), 0 without the extension. */
size_t vk_device_free_bytes(const VkCtx *c);
uint32_t vk_subgroup_size(const VkCtx *c);
/* 1 when matmul_cm.comp can run: VK_KHR_cooperative_matrix with 16x16x16
 * f16 x f16 -> f32 at subgroup scope, subgroups of 32. DAVROS_VK_NO_COOPMAT=1
 * turns it off. */
int    vk_has_coopmat(const VkCtx *c);
/* matmul_cm.comp's large tile, its specialization constants {LOCAL, WM, WN, TM, TN, BK}:
 * 128 x 128 (input rows x weight rows) in k slices of 48. NB: with k slices of 64 this
 * tile loses the device on NVIDIA's driver 620.70.10 (an A10G and an L4, Xid 109) 4 to 17 s
 * after its first use, and tests/test_vk_ops.c's last case runs the tile for 30 s to show it. */
#define VK_CM_BIG { 256, 4, 2, 2, 4, 48 }
/* 1 when matmul_q8_cm.comp can run as well (2026-11-30): the device also
 * lists 16x16x32 s8 x s8 -> s32 at subgroup scope, and has int8
 * arithmetic. */
int    vk_has_coopmat_s8(const VkCtx *c);
/* 1 when matvec_q8.comp runs: VK_KHR_shader_integer_dot_product, and the
 * driver reports 4x8-bit signed dots as accelerated (DAVROS_VK_IDOT=1: also
 * where they are not; =0: off). */
int    vk_has_idot(const VkCtx *c);
/* 1 when vk_has_idot is 1 only by DAVROS_VK_IDOT=1: the driver emulates
 * the dots (llvmpipe, i915 on a UHD 630), several times slower. */
int    vk_idot_emulated(const VkCtx *c);
/* Why vk_has_coopmat, vk_has_coopmat_s8 or vk_has_idot (which: VK_WHY_*)
 * is 0: "device" (the device or driver lacks it) or the environment
 * variable that turned it off; NULL when it is 1. */
enum { VK_WHY_COOPMAT, VK_WHY_COOPMAT_S8, VK_WHY_IDOT };
const char *vk_kernel_why(const VkCtx *c, int which);
/* The subgroup sizes a pipeline can require with vk_pipe_new_sg
 * (VK_EXT_subgroup_size_control with full compute subgroups, on a device
 * with subgroup shuffles in compute shaders, which the kernels that split
 * work by lane use); 0, 0 where the device cannot (2026-11-15). */
void   vk_subgroup_range(const VkCtx *c, uint32_t *min, uint32_t *max);
size_t vk_device_local_bytes(const VkCtx *c);
/* maxComputeSharedMemorySize: bytes of shared memory a workgroup may use. */
uint32_t vk_shared_bytes(const VkCtx *c);
/* The largest buffer a part on c plans on (its KV splits past it): the smaller of the
 * advisory maxMemoryAllocationSize and the hard maxBufferSize, and in *why that limit's name.
 * NB: vk_buf_new still asks the driver for a buffer between the two (lavapipe makes them). */
size_t vk_max_buffer(const VkCtx *c, const char **why);
/* The hard limit: vk_buf_new returns NULL past it without asking the driver (maxBufferSize;
 * SIZE_MAX without VK_KHR_maintenance4), and in *why its name. */
size_t vk_max_buffer_hard(const VkCtx *c, const char **why);
/* The largest buffer vk_buf_new could not make on c since the last call, refused past
 * vk_max_buffer_hard (*hard 1) or failed by the driver past vk_max_buffer (*hard 0), or 0;
 * clears it. A failure below vk_max_buffer is not counted: free memory is then the reason. */
size_t vk_buf_too_big(VkCtx *c, int *hard);

/* Lists devices on stderr-style lines into buf: "i: name (type)". */
int    vk_list_devices(char *buf, size_t cap);

/* A buffer of `bytes`. host_visible 0: device-local. VK_BUF_UPLOAD (1):
 * mappable, for data the host writes and the device reads (may be
 * write-combined: slow for the host to read). VK_BUF_READBACK (2): mappable
 * and host-cached where the device offers it, for results the host reads. */
#define VK_BUF_UPLOAD   1
#define VK_BUF_READBACK 2
/* VK_BUF_HOST (3): as VK_BUF_UPLOAD, in host RAM where the device offers
 * a host-visible type outside its own memory (large staging). */
#define VK_BUF_HOST     3
VkBuf *vk_buf_new(VkCtx *c, size_t bytes, int host_visible);
void   vk_buf_free(VkCtx *c, VkBuf *b);
uint64_t vk_buf_addr(const VkBuf *b);
size_t vk_buf_size(const VkBuf *b);
void  *vk_buf_map(VkBuf *b);               /* host_visible buffers only */

/* Copies through a staging buffer (blocking; for weights and tests). */
int vk_upload(VkCtx *c, VkBuf *dst, size_t dst_off, const void *src, size_t bytes);
int vk_download(VkCtx *c, const VkBuf *src, size_t src_off, void *dst, size_t bytes);

/* A run of bytes of a device buffer: [off, off + bytes) of buf, or of
 * vk_runs_io's buf when buf is NULL. */
typedef struct {
    size_t off, bytes;
    VkBuf *buf;
} VkRun;

/* Moves runs[0 .. n) of buf (or each run's own buffer) from or to host,
 * where they lie packed in run order (run i at the sum of the earlier
 * runs' bytes): down (up 0) into host, or up from it. Blocking, through the
 * staging buffer, one submit per staging buffer's worth of runs however
 * many there are. Returns 0 or -1. */
int vk_runs_io(VkCtx *c, VkBuf *buf, const VkRun *runs, size_t n, void *host, int up);

/* A compute pipeline from SPIR-V words; push_bytes is the push-constant size
 * (<= 128); spec[i] is the value of specialization constant id i (by
 * convention id 0 is the workgroup width). NULL, with a message, for n_spec
 * above VK_PIPE_MAX_SPEC: a constant is never dropped. */
#define VK_PIPE_MAX_SPEC 16
VkPipe *vk_pipe_new(VkCtx *c, const uint32_t *spirv, size_t spirv_bytes, uint32_t push_bytes,
                    const uint32_t *spec, uint32_t n_spec);
/* vk_pipe_new whose invocations run in full subgroups of exactly subgroup
 * lanes (0: whatever the driver picks, as vk_pipe_new). NULL when subgroup
 * is outside vk_subgroup_range. NB: without a required size a driver may
 * run partial subgroups narrower than gl_SubgroupSize (ANV does). */
VkPipe *vk_pipe_new_sg(VkCtx *c, const uint32_t *spirv, size_t spirv_bytes, uint32_t push_bytes,
                       const uint32_t *spec, uint32_t n_spec, uint32_t subgroup);
void    vk_pipe_free(VkCtx *c, VkPipe *p);

/* Command recording on the context's one command buffer. begin -> dispatch /
 * barrier ... -> submit_wait. Not thread-safe; one recorder at a time. */
int  vk_begin(VkCtx *c);
/* Like vk_begin, for a recording that recurs (2026-11-15): key (non-zero)
 * names everything the recording depends on besides buffer contents. On a
 * key seen before, returns 1: the stored recording is the one to submit,
 * and the caller records nothing (no dispatch, barrier or copy) before
 * vk_submit_*. Otherwise returns 0 and the caller records as after
 * vk_begin; the submit keeps the recording under key (the 16 most recent
 * keys are kept). -1 on failure. key 0, DAVROS_VK_PROFILE=1 and
 * DAVROS_VK_CMD_CACHE=0 always record. NB: a recording replays the push
 * constants and dispatch sizes it was made with: anything that varies per
 * step must be in key or in a buffer the shaders read. */
int  vk_begin_cached(VkCtx *c, uint64_t key);
/* Replayed and recorded vk_begin_cached steps since vk_open. */
void vk_cmd_cache_stats(const VkCtx *c, unsigned long long *replays, unsigned long long *records);
/* on 0: vk_begin_cached records every time (as DAVROS_VK_CMD_CACHE=0). */
void vk_cmd_cache_set(VkCtx *c, int on);
void vk_dispatch(VkCtx *c, const VkPipe *p, const void *push, uint32_t gx, uint32_t gy, uint32_t gz);
/* Compute and transfer writes -> later reads and writes. vk_barrier()
 * passes its call site ("src/gpu/vk_model.c:1294") for the barrier audit,
 * tests/vk_barrier_audit.sh: in a build without NDEBUG,
 * DAVROS_VK_BARRIER_SKIP=<site>[,<site>...] leaves those sites' barriers
 * out ("host_read" names the one each submit ends with), so a test can
 * show that a barrier matters; vk_close() prints how many it left out. */
void vk_barrier_at(VkCtx *c, const char *site);
#define VK_SITE_STR2(x) #x
#define VK_SITE_STR(x) VK_SITE_STR2(x)
#define vk_barrier(c) vk_barrier_at((c), __FILE__ ":" VK_SITE_STR(__LINE__))
void vk_copy(VkCtx *c, const VkBuf *src, size_t src_off, VkBuf *dst, size_t dst_off, size_t bytes);
int  vk_submit_wait(VkCtx *c);              /* returns 0, or -1 on device loss / timeout */
/* vk_submit_wait that polls the fence for up to spin_ns before blocking
 * in vkWaitForFences. For short submits a thread waits for in a loop (the
 * MoE split's per-layer segments): NVIDIA's blocking wait took about 10 ms
 * to return for a 0.3 ms segment (floki, RTX 3070 Ti, driver 595). */
int  vk_submit_wait_spin(VkCtx *c, long long spin_ns);
/* vk_submit_wait_spin in two halves, so the thread can work while the
 * device runs: submit, then (before the next vk_begin) wait. */
int  vk_submit_nowait(VkCtx *c);
int  vk_wait_spin(VkCtx *c, long long spin_ns);
/* The monotonic clock in ns (the module links nothing of libxtc). */
double vk_now_ns(void);

/* A dedicated transfer queue (2026-11-30): copies that run while the
 * compute queue works, on devices with a transfer-only queue family
 * (NVIDIA's copy engines) and timeline semaphores; DAVROS_VK_NO_XFER=1
 * turns it off. Two copy slots. Buffers both queues use come from
 * vk_buf_new_xfer (as vk_buf_new without a transfer queue). */
int    vk_has_xfer(const VkCtx *c);
VkBuf *vk_buf_new_xfer(VkCtx *c, size_t bytes, int host_visible);
/* Submits a copy of bytes from src to dst on the transfer queue in slot
 * (0 or 1), after the slot's previous copy finished. 0, or -1 (no
 * transfer queue, or a failure). */
int    vk_xfer_copy(VkCtx *c, int slot, const VkBuf *src, VkBuf *dst, size_t bytes);
/* Waits on the host for slot's last copy (before its source is rewritten). */
int    vk_xfer_wait(VkCtx *c, int slot);
/* The next compute submit waits on the device for slot's last copy. */
void   vk_xfer_after(VkCtx *c, int slot);

/* Submit without waiting (2026-11-12). With SYNC_FD fence export
 * (vk_has_fence_fd) *fence_fd is a sync_file that becomes readable when the
 * work is done; the caller owns it (close it after the wait) and calls
 * vk_submit_collect after it signalled and before the next vk_begin.
 * Without it, on a context with vk_has_wait_offload, *fence_fd is -1 and
 * the step is still running: vk_fence_wait waits for it (on any one
 * thread, while the device thread leaves the context alone), and
 * vk_submit_collect waits for whatever is left. Otherwise *fence_fd == -1
 * means the work is already done (no export, or it finished before the
 * export): collect was done here. Returns 0, or -1 on a submit failure
 * (no fd). */
int  vk_has_fence_fd(const VkCtx *c);
int  vk_has_wait_offload(const VkCtx *c);
int  vk_submit_async(VkCtx *c, int *fence_fd);
/* Waits at most timeout_ns (-1: no limit) for the step vk_submit_async
 * left running on a wait-offload context: 0 done, 1 not yet, -1 the fence
 * wait failed (device lost). A DvWaitFn (backend/backend.h). */
int  vk_fence_wait(VkCtx *c, int64_t timeout_ns);
/* Returns 0, or -1 when the step's fence wait failed (device lost) or its
 * sync_file signalled with an error (the kernel cancelled it): its outputs
 * are not valid. */
int  vk_submit_collect(VkCtx *c);
/* After a failed step: 1 when the device is lost (VK_ERROR_DEVICE_LOST,
 * sticky: no later step on it succeeds), 0 when the failure was the
 * step's alone. It waits for the queue, so call it only after a failure,
 * with no step in flight. DAVROS_TEST_VK_LOST_FILE=<path>: the first
 * collect that finds <path> removes it, fails, and marks the device lost
 * (tests/e2e_gpu_step_fail.sh). */
int  vk_device_lost(VkCtx *c);
/* Tests: the next fence wait of a wait-offload context reports failure,
 * or on a sync_file context the next collect (as a fence that signalled
 * with an error does); a no-op on others. */
void vk_test_fail_next_wait(VkCtx *c);

/* DAVROS_VK_PROFILE=1 at vk_open: every dispatch is timed with GPU
 * timestamps. vk_profile_report prints per-pipeline time per submit (and the
 * host's begin-to-fence time) for the named pipes, then resets the totals. */
int  vk_profiling(const VkCtx *c);
/* GPU time of every submit since the last vk_busy_reset (timestamps at its
 * start and end, always on where the queue supports them) and the number
 * of submits measured. Any thread. */
void vk_busy(const VkCtx *c, unsigned long long *busy_ns, unsigned long long *steps);
/* Zeroes the busy totals (vk_model_create calls it after the weight upload,
 * so uploads do not count). Device thread. */
void vk_busy_reset(VkCtx *c);
/* Where each chained step's gap goes (NULL: nowhere, the default): the
 * seconds the GPU sat idle between the previous step's end and this step's
 * start, on the GPU's clock, for a step submitted in the device job that
 * collected the one before (a SYNC_FD fence). Called on the device thread.
 * Set once, before any device is opened (the module's entry). */
void vk_set_step_gap_sink(void (*fn)(double seconds));
void vk_pipe_set_name(VkPipe *p, const char *name);
/* The name vk_pipe_set_name gave p ("" for none or NULL). */
const char *vk_pipe_name(const VkPipe *p);
void vk_profile_report(VkCtx *c, VkPipe *const *pipes, int n, FILE *f);

#endif /* DAVROS_GPU_VK_H */
