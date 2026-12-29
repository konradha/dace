// Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
// Direct BLAS benchmark; use the installed toolkit's types, not hard-coded enum values in Python.
#ifdef LOWP_HIP
#include <hip/hip_runtime.h>
#define HIPBLAS_V2
#if __has_include(<hipblas/hipblas.h>)
#include <hipblas/hipblas.h>
#else
#include <hipblas.h>
#endif
using Handle = hipblasHandle_t;
using Stream = hipStream_t;
#else
#include <cuda_runtime.h>
#include <cublas_v2.h>
using Handle = cublasHandle_t;
using Stream = cudaStream_t;
#endif

extern "C" int direct_create(Handle *handle) {
#ifdef LOWP_HIP
    return hipblasCreate(handle);
#else
    return cublasCreate(handle);
#endif
}

extern "C" int direct_setup(Handle handle, Stream stream) {
#ifdef LOWP_HIP
    const auto status = hipblasSetStream(handle, stream);
    if (status != HIPBLAS_STATUS_SUCCESS)
        return status;
    return hipblasSetPointerMode(handle, HIPBLAS_POINTER_MODE_DEVICE);
#else
    const auto status = cublasSetStream(handle, stream);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    return cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_DEVICE);
#endif
}

// C is row-major. Form C^T = op(B)^T A^T on the same buffers as the DaCe expansion.
// scales is the device-resident FP32 pair {alpha = 1, beta = 0}.
extern "C" int direct_gemm(Handle handle, int n, int bf16, int trans_b, const float *scales, const void *a,
                           const void *b, float *c) {
#ifdef LOWP_HIP
    const auto type = bf16 ? HIP_R_16BF : HIP_R_32F;
    const auto op_b = trans_b ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    return hipblasGemmEx(handle, op_b, HIPBLAS_OP_N, n, n, n, scales, b, type, n, a, type, n, scales + 1, c, HIP_R_32F,
                         n, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
#else
    const auto type = bf16 ? CUDA_R_16BF : CUDA_R_32F;
    const auto op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    return cublasGemmEx(handle, op_b, CUBLAS_OP_N, n, n, n, scales, b, type, n, a, type, n, scales + 1, c, CUDA_R_32F,
                        n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
#endif
}

extern "C" int direct_destroy(Handle handle) {
#ifdef LOWP_HIP
    return hipblasDestroy(handle);
#else
    return cublasDestroy(handle);
#endif
}
