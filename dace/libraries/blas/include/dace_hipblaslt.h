// Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
#pragma once

#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#if HIP_VERSION_MAJOR < 7 || HIPBLASLT_VERSION_MAJOR < 1
#error "Block-scaled hipBLASLt requires ROCm 7 and hipBLASLt 1 or later; select dequant for older toolkits."
#endif

namespace dace {

    namespace blas {

        /// Block-scaled products share a handle and workspace per device and stream.
        class HipblasLt {
            struct Call {
                const char *preset;
                std::int64_t M, N, K;

                [[noreturn]] void fail(const char *operation, const std::string &status) const {
                    throw std::runtime_error(std::string("hipBLASLt ") + preset + " M=" + std::to_string(M) +
                                             ", N=" + std::to_string(N) + ", K=" + std::to_string(K) + ": " +
                                             operation + ": status=" + status + "; select dequant explicitly instead");
                }

                void check(hipblasStatus_t status, const char *operation) const {
                    // hipblasStatusToString would require linking hipBLAS as well.
                    switch (status) {
                        case HIPBLAS_STATUS_SUCCESS:
                            return;
                        case HIPBLAS_STATUS_NOT_SUPPORTED:
                            fail(operation, "HIPBLAS_STATUS_NOT_SUPPORTED");
                        case HIPBLAS_STATUS_INVALID_VALUE:
                            fail(operation, "HIPBLAS_STATUS_INVALID_VALUE");
                        case HIPBLAS_STATUS_ALLOC_FAILED:
                            fail(operation, "HIPBLAS_STATUS_ALLOC_FAILED");
                        case HIPBLAS_STATUS_ARCH_MISMATCH:
                            fail(operation, "HIPBLAS_STATUS_ARCH_MISMATCH");
                        case HIPBLAS_STATUS_EXECUTION_FAILED:
                            fail(operation, "HIPBLAS_STATUS_EXECUTION_FAILED");
                        default:
                            fail(operation, "hipblasStatus_t(" + std::to_string(status) + ")");
                    }
                }

                void check(hipError_t status, const char *operation) const {
                    if (status != hipSuccess)
                        fail(operation, hipGetErrorName(status));
                }

                void validate(hipDataType input_type, hipDataType output_type,
                              hipblasLtMatmulMatrixScale_t scale_mode) const {
                    const bool fp4 = input_type == static_cast<hipDataType>(HIP_R_4F_E2M1_EXT);
                    const bool fp8 = input_type == HIP_R_8F_E4M3 || input_type == HIP_R_8F_E5M2;
                    if (scale_mode != HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0 || !(fp4 || fp8))
                        fail("input type and scale mode", "NOT_SUPPORTED");
                    if (output_type != HIP_R_32F && output_type != HIP_R_16F && output_type != HIP_R_16BF)
                        fail("output type", "NOT_SUPPORTED");
                    if (M <= 0 || N <= 0 || K <= 0 || M % 16 || N % 16 || K % 128)
                        fail("shape",
                             "INVALID_VALUE (expected positive dimensions, M and N divisible by 16 and K by 128)");

                    // Divide before multiplying to avoid overflow. K/32 scale bytes fit within either row size.
                    constexpr std::int64_t max_bytes = UINT32_MAX;
                    const auto max_rows = max_bytes / (fp4 ? K / 2 : K);
                    const auto max_outputs = max_bytes / (output_type == HIP_R_32F ? 4 : 2);
                    if (M > max_rows || N > max_rows || M > max_outputs / N)
                        fail("buffer size", "INVALID_VALUE (each input and output must be smaller than 4 GiB)");
                }
            };

            // Explicit reset reports destruction errors. During unwinding, preserve the original error.
            template <typename T, hipblasStatus_t (*Destroy)(T)>
            struct Object {
                T ptr = nullptr;

                Object() = default;
                Object(const Object &) = delete;
                Object &operator=(const Object &) = delete;
                ~Object() { reset(); }

                hipblasStatus_t reset() noexcept {
                    return ptr ? Destroy(std::exchange(ptr, nullptr)) : HIPBLAS_STATUS_SUCCESS;
                }
            };

            struct Resources {
                std::mutex mutex;
                int device;
                Object<hipblasLtHandle_t, hipblasLtDestroy> handle;
                void *workspace = nullptr;
                std::size_t capacity = 0;

                Resources(int device, const Call &call) : device(device) {
                    hipDeviceProp_t properties;
                    call.check(hipGetDeviceProperties(&properties, device), "hipGetDeviceProperties");
                    // HIP can append target features, e.g. gfx950:sramecc+:xnack-.
                    const std::string_view arch(properties.gcnArchName);
                    if (arch.substr(0, arch.find(':')) != "gfx950")
                        call.fail("device architecture",
                                  "NOT_SUPPORTED (expected gfx950, got " + std::string(arch) + ")");
                    call.check(hipblasLtCreate(&handle.ptr), "hipblasLtCreate");
                }

                ~Resources() {
                    // Free on the owning device even if the caller switched devices.
                    int previous;
                    bool restore = hipGetDevice(&previous) == hipSuccess && previous != device;
                    if (restore)
                        hipSetDevice(device);
                    if (workspace)
                        hipFree(workspace);
                    handle.reset();
                    if (restore)
                        hipSetDevice(previous);
                }

                void reserve(std::size_t bytes, const Call &call) {
                    if (bytes <= capacity)
                        return;
                    if (workspace) {
                        capacity = 0;
                        call.check(hipFree(std::exchange(workspace, nullptr)), "hipFree(workspace)");
                    }
                    void *buffer;
                    call.check(hipMalloc(&buffer, bytes), "hipMalloc(workspace)");
                    workspace = buffer;
                    capacity = bytes;
                }
            };

            std::mutex mutex_;
            std::map<std::pair<int, unsigned long long>, Resources> streams_;

            Resources &resources(hipStream_t stream, const Call &call) {
                int device;
                unsigned long long id;
                call.check(hipGetDevice(&device), "hipGetDevice");
                call.check(hipStreamGetId(stream, &id), "hipStreamGetId");
                std::lock_guard<std::mutex> lock(mutex_);
                return streams_.try_emplace(std::make_pair(device, id), device, call).first->second;
            }

        public:
            void matmul(const char *preset, std::int64_t M, std::int64_t N, std::int64_t K, const void *a,
                        const void *sa, const void *b, const void *sb, void *c, hipDataType input_type,
                        hipDataType output_type, hipblasLtMatmulMatrixScale_t scale_mode, float alpha,
                        std::size_t workspace_bytes, hipStream_t stream) {
                const Call call{preset, M, N, K};
                call.validate(input_type, output_type, scale_mode);
                for (const void *ptr : {a, sa, b, sb, static_cast<const void *>(c)})
                    if (!ptr || reinterpret_cast<std::uintptr_t>(ptr) % 16)
                        call.fail("pointer alignment", "INVALID_VALUE (A, B, C and scales require 16-byte alignment)");

                Resources &r = resources(stream, call);
                Object<hipblasLtMatmulDesc_t, hipblasLtMatmulDescDestroy> op;
                call.check(hipblasLtMatmulDescCreate(&op.ptr, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                           "hipblasLtMatmulDescCreate");
                auto set = [&](hipblasLtMatmulDescAttributes_t attr, auto value) {
                    call.check(hipblasLtMatmulDescSetAttribute(op.ptr, attr, &value, sizeof(value)),
                               "hipblasLtMatmulDescSetAttribute");
                };
                // Column-major C^T = B A^T: swap both operands and their plain [R,K/32] scales.
                // LD counts logical elements even for packed FP4. C and D share a descriptor and buffer.
                set(HIPBLASLT_MATMUL_DESC_TRANSA, HIPBLAS_OP_T);
                set(HIPBLASLT_MATMUL_DESC_TRANSB, HIPBLAS_OP_N);
                set(HIPBLASLT_MATMUL_DESC_A_SCALE_MODE, scale_mode);
                set(HIPBLASLT_MATMUL_DESC_B_SCALE_MODE, scale_mode);
                set(HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, sb);
                set(HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER, sa);
                Object<hipblasLtMatrixLayout_t, hipblasLtMatrixLayoutDestroy> lhs, rhs, out;
                call.check(hipblasLtMatrixLayoutCreate(&lhs.ptr, input_type, K, N, K),
                           "hipblasLtMatrixLayoutCreate(B)");
                call.check(hipblasLtMatrixLayoutCreate(&rhs.ptr, input_type, K, M, K),
                           "hipblasLtMatrixLayoutCreate(A)");
                call.check(hipblasLtMatrixLayoutCreate(&out.ptr, output_type, N, M, N),
                           "hipblasLtMatrixLayoutCreate(C)");

                Object<hipblasLtMatmulPreference_t, hipblasLtMatmulPreferenceDestroy> pref;
                call.check(hipblasLtMatmulPreferenceCreate(&pref.ptr), "hipblasLtMatmulPreferenceCreate");
                const std::uint64_t limit = workspace_bytes;
                call.check(hipblasLtMatmulPreferenceSetAttribute(pref.ptr, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                                 &limit, sizeof(limit)),
                           "hipblasLtMatmulPreferenceSetAttribute(workspace)");

                // Serialize submissions sharing a workspace. Stream ordering protects its asynchronous use.
                {
                    std::lock_guard<std::mutex> lock(r.mutex);
                    hipblasLtMatmulHeuristicResult_t candidate;
                    int count;
                    call.check(hipblasLtMatmulAlgoGetHeuristic(r.handle.ptr, op.ptr, lhs.ptr, rhs.ptr, out.ptr, out.ptr,
                                                               pref.ptr, 1, &candidate, &count),
                               "hipblasLtMatmulAlgoGetHeuristic");
                    if (count != 1)
                        call.fail("hipblasLtMatmulAlgoGetHeuristic", "NO_ALGORITHM");
                    call.check(candidate.state, "hipblasLtMatmulAlgoGetHeuristic candidate");
                    if (candidate.workspaceSize > limit)
                        call.fail("hipblasLtMatmulAlgoGetHeuristic candidate", "WORKSPACE_LIMIT_EXCEEDED");
                    r.reserve(candidate.workspaceSize, call);
                    const float beta = 0;
                    call.check(
                        hipblasLtMatmul(r.handle.ptr, op.ptr, &alpha, b, lhs.ptr, a, rhs.ptr, &beta, c, out.ptr, c,
                                        out.ptr, &candidate.algo, r.workspace, candidate.workspaceSize, stream),
                        "hipblasLtMatmul");
                }
                call.check(pref.reset(), "hipblasLtMatmulPreferenceDestroy");
                call.check(out.reset(), "hipblasLtMatrixLayoutDestroy(C)");
                call.check(rhs.reset(), "hipblasLtMatrixLayoutDestroy(A)");
                call.check(lhs.reset(), "hipblasLtMatrixLayoutDestroy(B)");
                call.check(op.reset(), "hipblasLtMatmulDescDestroy");
            }
        };

    }  // namespace blas

}  // namespace dace
