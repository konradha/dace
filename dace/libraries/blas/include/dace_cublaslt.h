// Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
#pragma once

#include <cuda_runtime.h>
#include <cublasLt.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

#if CUDART_VERSION < 12080 || CUBLAS_VERSION < 120800
#error "Block-scaled cuBLASLt requires CUDA and cuBLAS 12.8 or later; select dequant for older toolkits."
#endif

namespace dace {

    namespace blas {

        // Program-state cache. Each CUDA stream owns a handle and a growable workspace.
        class CublasLt {
            // Report the caller's row-major dimensions, not the transposed cuBLASLt problem.
            struct Call {
                const char *preset;
                std::int64_t M, N, K;

                [[noreturn]] void fail(const char *operation, const char *status) const {
                    throw std::runtime_error(std::string("cuBLASLt ") + preset + " M=" + std::to_string(M) +
                                             ", N=" + std::to_string(N) + ", K=" + std::to_string(K) + ": " +
                                             operation + ": status=" + status + "; select dequant explicitly instead");
                }

                void check(cublasStatus_t status, const char *operation) const {
                    if (status != CUBLAS_STATUS_SUCCESS)
                        fail(operation, cublasLtGetStatusName(status));
                }

                void check(cudaError_t status, const char *operation) const {
                    if (status != cudaSuccess)
                        fail(operation, cudaGetErrorName(status));
                }
            };

            struct Resources {
                std::mutex mutex;
                int device, major, minor;
                cublasLtHandle_t handle;
                void *workspace = nullptr;
                std::size_t capacity = 0;

                Resources(int device, const Call &call) : device(device) {
                    call.check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device),
                               "cudaDeviceGetAttribute(major)");
                    call.check(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device),
                               "cudaDeviceGetAttribute(minor)");
                    call.check(cublasLtCreate(&handle), "cublasLtCreate");
                }

                ~Resources() {
                    // Finalization may run on another device. Restore it without throwing from teardown.
                    int previous;
                    const bool restore = cudaGetDevice(&previous) == cudaSuccess && previous != device;
                    if (restore)
                        cudaSetDevice(device);
                    if (workspace)
                        cudaFree(workspace);
                    cublasLtDestroy(handle);
                    if (restore)
                        cudaSetDevice(previous);
                }

                void reserve(std::size_t bytes, const Call &call) {
                    if (bytes <= capacity)
                        return;
                    if (workspace) {
                        // A failed resize must leave the next call with an empty workspace.
                        capacity = 0;
                        call.check(cudaFree(std::exchange(workspace, nullptr)), "cudaFree(workspace)");
                    }
                    void *buffer;
                    // cudaMalloc guarantees the 256-byte alignment required by cuBLASLt.
                    call.check(cudaMalloc(&buffer, bytes), "cudaMalloc(workspace)");
                    workspace = buffer;
                    capacity = bytes;
                }
            };

            std::mutex mutex_;
            std::map<std::pair<int, unsigned long long>, Resources> streams_;

            Resources &resources(cudaStream_t stream, const Call &call) {
                int device;
                unsigned long long id;
                call.check(cudaGetDevice(&device), "cudaGetDevice");
                // Unlike a stream pointer, the ID also distinguishes per-thread default streams.
                call.check(cudaStreamGetId(stream, &id), "cudaStreamGetId");
                // Insertions into std::map keep the returned reference valid after we release the lock.
                std::lock_guard<std::mutex> lock(mutex_);
                return streams_.try_emplace({device, id}, device, call).first->second;
            }

        public:
            void matmul(const char *preset, std::int64_t M, std::int64_t N, std::int64_t K, const void *a,
                        const void *sa, const void *b, const void *sb, void *c, cudaDataType_t input_type,
                        cudaDataType_t output_type, cublasLtMatmulMatrixScale_t scale_mode, float alpha,
                        std::size_t workspace_bytes, cudaStream_t stream) {
                const Call call{preset, M, N, K};
                const bool fp4 = input_type == CUDA_R_4F_E2M1;
                const bool fp8 = input_type == CUDA_R_8F_E4M3 || input_type == CUDA_R_8F_E5M2;
                const bool mx = scale_mode == CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
                const bool nvfp4 = fp4 && scale_mode == CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
                if (!nvfp4 && !(mx && (fp4 || fp8)))
                    call.fail("input type and scale mode", "NOT_SUPPORTED");
                if (output_type != CUDA_R_32F && output_type != CUDA_R_16F && output_type != CUDA_R_16BF)
                    call.fail("output type", "NOT_SUPPORTED");

                // MX needs complete 32-element blocks; a 16-byte NVFP4 row holds two 16-element blocks.
                constexpr std::uint32_t alignment = 16;
                const int output_bytes = output_type == CUDA_R_32F ? 4 : 2;
                if (M <= 0 || N <= 0 || K <= 0 || K % 32 || N % (alignment / output_bytes))
                    call.fail("shape",
                              "INVALID_VALUE (expected positive dimensions, K divisible by 32 and "
                              "a 16-byte aligned output row pitch)");
                for (const void *ptr : {a, sa, b, sb, static_cast<const void *>(c)}) {
                    if (!ptr || reinterpret_cast<std::uintptr_t>(ptr) % alignment)
                        call.fail("pointer alignment", "INVALID_VALUE (A, B, C and scales require 16-byte alignment)");
                }

                auto &current = resources(stream, call);
                if (fp4 && mx) {
                    if (current.major != 10 || current.minor != 7)
                        call.fail("compute capability", "NOT_SUPPORTED (native MXFP4 requires 10.7)");
                    if (cublasLtGetVersion() < 131100)
                        call.fail("cuBLASLt version", "NOT_SUPPORTED (native MXFP4 requires cuBLAS 13.11 or later)");
                } else if (current.major < 10) {
                    call.fail("compute capability", "NOT_SUPPORTED (block scaling requires 10.0 or later)");
                }

                // In-place descriptors need no cleanup if any of the calls below fail.
                cublasLtMatmulDescOpaque_t op;
                call.check(cublasLtMatmulDescInit(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "cublasLtMatmulDescInit");
                auto set = [&](cublasLtMatmulDescAttributes_t attr, auto value) {
                    call.check(cublasLtMatmulDescSetAttribute(&op, attr, &value, sizeof(value)),
                               "cublasLtMatmulDescSetAttribute");
                };
                // Column-major C^T = B A^T: swap the operands and their scales. Leading dimensions
                // count logical elements, even for packed FP4.
                set(CUBLASLT_MATMUL_DESC_TRANSA, CUBLAS_OP_T);
                set(CUBLASLT_MATMUL_DESC_TRANSB, CUBLAS_OP_N);
                set(CUBLASLT_MATMUL_DESC_A_SCALE_MODE, scale_mode);
                set(CUBLASLT_MATMUL_DESC_B_SCALE_MODE, scale_mode);
                set(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, sb);
                set(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, sa);
                cublasLtMatrixLayoutOpaque_t lhs, rhs, out;
                call.check(cublasLtMatrixLayoutInit(&lhs, input_type, K, N, K), "cublasLtMatrixLayoutInit(B)");
                call.check(cublasLtMatrixLayoutInit(&rhs, input_type, K, M, K), "cublasLtMatrixLayoutInit(A)");
                call.check(cublasLtMatrixLayoutInit(&out, output_type, N, M, N), "cublasLtMatrixLayoutInit(C)");

                cublasLtMatmulPreferenceOpaque_t pref;
                call.check(cublasLtMatmulPreferenceInit(&pref), "cublasLtMatmulPreferenceInit");
                const std::uint64_t limit = workspace_bytes;
                call.check(cublasLtMatmulPreferenceSetAttribute(&pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &limit,
                                                                sizeof(limit)),
                           "cublasLtMatmulPreferenceSetAttribute(workspace)");
                for (auto attr :
                     {CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
                      CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES}) {
                    call.check(cublasLtMatmulPreferenceSetAttribute(&pref, attr, &alignment, sizeof(alignment)),
                               "cublasLtMatmulPreferenceSetAttribute(alignment)");
                }

                // Serialize submissions sharing a workspace. Stream ordering protects its asynchronous use.
                std::lock_guard<std::mutex> lock(current.mutex);
                cublasLtMatmulHeuristicResult_t candidate;
                int count;
                call.check(cublasLtMatmulAlgoGetHeuristic(current.handle, &op, &lhs, &rhs, &out, &out, &pref, 1,
                                                          &candidate, &count),
                           "cublasLtMatmulAlgoGetHeuristic");
                if (count != 1)
                    call.fail("cublasLtMatmulAlgoGetHeuristic", "NO_ALGORITHM");
                call.check(candidate.state, "cublasLtMatmulAlgoGetHeuristic candidate");
                if (candidate.workspaceSize > limit)
                    call.fail("cublasLtMatmulAlgoGetHeuristic candidate", "WORKSPACE_LIMIT_EXCEEDED");
                current.reserve(candidate.workspaceSize, call);

                // With beta = 0, C and D share the output descriptor and buffer.
                const float beta = 0;
                call.check(cublasLtMatmul(current.handle, &op, &alpha, b, &lhs, a, &rhs, &beta, c, &out, c, &out,
                                          &candidate.algo, current.workspace, candidate.workspaceSize, stream),
                           "cublasLtMatmul");
            }
        };

    }  // namespace blas

}  // namespace dace
