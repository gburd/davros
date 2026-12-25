#ifndef DAVROS_CUDA_CU_COMPAT_H
#define DAVROS_CUDA_CU_COMPAT_H

/*
 * cuda/cu_compat.h: the CUDA module's sources built for CUDA or for HIP
 * (ROCm) (2026-11-25, ROADMAP 5.5). One set of sources, src/cuda/, makes
 * davros-cuda.so (make CUDA=1, nvcc) and davros-hip.so (make HIP=1,
 * hipcc, DAVROS_HIP defined). They are written against the CUDA runtime
 * and cuBLAS; under DAVROS_HIP this header maps each name they use to the
 * HIP runtime's and hipBLAS's. A mapping instead of a hipify-perl copy:
 * a copy would be a second tree of kernels to keep in step with the first.
 *
 * What differs on HIP beyond names:
 *   - Lane primitives: CU_SHFL_XOR and CU_SHFL always work on 32-lane
 *     groups. AMD's waves are 64 lanes (CDNA) or 32 (RDNA); the kernels
 *     use 32-lane "warps" (lane = threadIdx.x & 31), so a shuffle's width
 *     is 32, never warpSize: a wave64 then holds two independent warps.
 *     HIP's _sync forms want a 64-bit mask equal to the active wave, so
 *     HIP uses the unmasked forms (every caller has its 32 lanes active).
 *     NB: so a shuffle must run with all 32 lanes of its warp active:
 *     HIP's ds_bpermute reads an inactive lane as undefined and nothing
 *     checks a mask, where CUDA's 0xffffffff would fail. Every early exit
 *     before a reduction in cu_kernels.cu is warp-uniform (gemv_kernel's
 *     j, tr_gemv_kernel's j0, gemv_q8_kernel's continue); keep it so.
 *   - cu_dp4a: the 4 x int8 dot as one instruction where the target has
 *     it (sdot4 on gfx906/908/90a/942/950, sudot4 on RDNA3/4), else four
 *     multiplies. The integer result is exact either way.
 *   - CU_NO_HOIST: a compiler barrier against one register blow-up of
 *     LLVM's (see below).
 *   - CU_TENSOR_CORES is 0: the int8 mma.sync GEMV and the mma.sync
 *     prompt attention are PTX, so cu_gemv_q8_mma_usable and
 *     cu_attn_rows_setup report them unusable and their helpers trap.
 *
 * Included by src/cuda/ and tests/test_cu_*.c only.
 */

#if defined(DAVROS_HIP)

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#else
#include <hip/hip_runtime_api.h>
#endif
#include <hipblas/hipblas.h>

#define CU_API "HIP"
#define CU_TAG "[hip]"
#define CU_BACKEND_NAME "hip"
#define CU_ARCH_VAR "HIP_ARCH"
#define CU_TENSOR_CORES 0

/* Runtime. */
#define cudaDevAttrComputeCapabilityMajor hipDeviceAttributeComputeCapabilityMajor
#define cudaDevAttrComputeCapabilityMinor hipDeviceAttributeComputeCapabilityMinor
#define cudaDevAttrIntegrated hipDeviceAttributeIntegrated
#define cudaDevAttrMaxSharedMemoryPerBlockOptin hipDeviceAttributeSharedMemPerBlockOptin
#define cudaDeviceGetAttribute hipDeviceGetAttribute
#define cudaDeviceGetPCIBusId hipDeviceGetPCIBusId
#define cudaDeviceProp hipDeviceProp_t
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaDriverGetVersion hipDriverGetVersion
#define cudaError_t hipError_t
#define cudaEventBlockingSync hipEventBlockingSync
#define cudaEventCreate hipEventCreate
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventDestroy hipEventDestroy
#define cudaEventDisableTiming hipEventDisableTiming
#define cudaEventElapsedTime hipEventElapsedTime
#define cudaEventQuery hipEventQuery
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize
#define cudaEvent_t hipEvent_t
#define cudaErrorNotReady hipErrorNotReady
#define cudaFree hipFree
#define cudaFreeHost hipHostFree
#define cudaFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize
#define cudaFuncAttributes hipFuncAttributes
/* CUDA's C++ API takes the kernel itself; HIP's takes its address. */
#define cudaFuncGetAttributes(attr, fn) hipFuncGetAttributes((attr), reinterpret_cast<const void *>(fn))
#define cudaFuncSetAttribute(fn, a, v) hipFuncSetAttribute(reinterpret_cast<const void *>(fn), (a), (v))
#define cudaGetDevice hipGetDevice
#define cudaGetDeviceCount hipGetDeviceCount
#define cudaLaunchHostFunc hipLaunchHostFunc
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaGetErrorString hipGetErrorString
#define cudaGetLastError hipGetLastError
#define cudaGraphDestroy hipGraphDestroy
#define cudaGraphExecDestroy hipGraphExecDestroy
#define cudaGraphExec_t hipGraphExec_t
/* CUDA 12's three-argument form; HIP's hipGraphInstantiate has five. */
#define cudaGraphInstantiate hipGraphInstantiateWithFlags
#define cudaGraphLaunch hipGraphLaunch
#define cudaGraph_t hipGraph_t
#define cudaMalloc hipMalloc
#define cudaMallocHost(p, n) hipHostMalloc((p), (n), 0)
#define cudaHostAlloc(p, n, f) hipHostMalloc((p), (n), (f))
#define cudaHostAllocMapped hipHostMallocMapped
#define cudaHostAllocPortable hipHostMallocPortable
#define cudaHostGetDevicePointer hipHostGetDevicePointer
#define cudaDevAttrClockRate hipDeviceAttributeClockRate
#define cudaMemcpy2DAsync hipMemcpy2DAsync
#define cudaMemset hipMemset
#define cudaMemsetAsync hipMemsetAsync
#define cudaStreamWaitEvent hipStreamWaitEvent
#define cudaMemGetInfo hipMemGetInfo
#define cudaMemcpy hipMemcpy
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaMemcpyKind hipMemcpyKind
#define cudaPeekAtLastError hipPeekAtLastError
#define cudaRuntimeGetVersion hipRuntimeGetVersion
#define cudaSetDevice hipSetDevice
#define cudaStreamBeginCapture hipStreamBeginCapture
#define cudaStreamCaptureModeThreadLocal hipStreamCaptureModeThreadLocal
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamDestroy hipStreamDestroy
#define cudaStreamEndCapture hipStreamEndCapture
#define cudaStreamNonBlocking hipStreamNonBlocking
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStream_t hipStream_t
#define cudaSuccess hipSuccess
#define CUDART_CB
/* hipProfilerStart is deprecated (rocprofv3 marks ranges its own way). */
#define cudaProfilerStart() ((void)0)
#define cudaProfilerStop() ((void)0)

/* BLAS. */
#define CUBLAS_COMPUTE_32F HIPBLAS_COMPUTE_32F
#define CUBLAS_GEMM_DEFAULT HIPBLAS_GEMM_DEFAULT
#define CUBLAS_OP_N HIPBLAS_OP_N
#define CUBLAS_OP_T HIPBLAS_OP_T
#define CUBLAS_STATUS_SUCCESS HIPBLAS_STATUS_SUCCESS
#define CUDA_R_16F HIP_R_16F
#define CUDA_R_32F HIP_R_32F
#define cublasCreate hipblasCreate
#define cublasDestroy hipblasDestroy
#define cublasGemmEx hipblasGemmEx
#define cublasHandle_t hipblasHandle_t
#define cublasSgemm hipblasSgemm
#define cublasStatus_t hipblasStatus_t
#define cublasSetStream hipblasSetStream
#define cublasSetWorkspace hipblasSetWorkspace

#if defined(__HIPCC__)
#define CU_SHFL_XOR(v, o) __shfl_xor((v), (o), 32)
#define CU_SHFL(v, src) __shfl((v), (src), 32)
#define cu_trap() __builtin_trap()
/* XXX: an empty asm with a memory clobber, so LLVM does not hoist a loop's
 * loop-invariant shared-memory reads into registers (attn_kernel<64, 8>
 * took 512 VGPRs and spilled 156 on gfx90a, 408 on gfx1100). nvcc does not
 * do this: nothing on CUDA. */
#define CU_NO_HOIST() __asm__ volatile("" ::: "memory")

static __device__ __forceinline__ int cu_dp4a(int a, int b, int c) {
#if defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx942__) || \
    defined(__gfx950__)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#elif defined(__GFX11__) || defined(__GFX12__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    for (int i = 0; i < 32; i += 8) c += (int)(int8_t)(a >> i) * (int)(int8_t)(b >> i);
    return c;
#endif
}
#endif /* __HIPCC__ */

#else /* CUDA */

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#else
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_profiler_api.h>
#include <cuda_runtime_api.h>
#endif

#define CU_API "CUDA"
#define CU_TAG "[cuda]"
#define CU_BACKEND_NAME "cuda"
#define CU_ARCH_VAR "CUDA_ARCH"
#define CU_TENSOR_CORES 1

#if defined(__CUDACC__)
#define CU_SHFL_XOR(v, o) __shfl_xor_sync(0xffffffffu, (v), (o), 32)
#define CU_SHFL(v, src) __shfl_sync(0xffffffffu, (v), (src), 32)
#define cu_trap() __trap()
#define cu_dp4a(a, b, c) __dp4a((a), (b), (c))
#define CU_NO_HOIST() ((void)0)
#endif

#endif /* DAVROS_HIP */

#endif /* DAVROS_CUDA_CU_COMPAT_H */
