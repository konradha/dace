// Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
// Direct Lt baseline: bind the effective format and resident buffers once, not in the timed call.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <stdexcept>

#ifdef LOWP_HIP
#include <dace_hipblaslt.h>
#else
#include <dace_cublaslt.h>
#endif

namespace {
#ifdef LOWP_HIP
    using Lt = dace::blas::HipblasLt;
    using Stream = hipStream_t;
    using DataType = hipDataType;
    using ScaleMode = hipblasLtMatmulMatrixScale_t;
    constexpr auto output_type = HIP_R_32F;
#else
    using Lt = dace::blas::CublasLt;
    using Stream = cudaStream_t;
    using DataType = cudaDataType_t;
    using ScaleMode = cublasLtMatmulMatrixScale_t;
    constexpr auto output_type = CUDA_R_32F;
#endif

    struct Format {
        const char *name;
        DataType input_type;
        ScaleMode mode;
    };

    const Format formats[] = {
#ifdef LOWP_HIP
        {"mxfp8_e4m3", HIP_R_8F_E4M3, HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0},
        {"mxfp8_e5m2", HIP_R_8F_E5M2, HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0},
        {"mxfp4", static_cast<hipDataType>(HIP_R_4F_E2M1_EXT), HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0},
#else
        {"mxfp8_e4m3", CUDA_R_8F_E4M3, CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0},
        {"mxfp8_e5m2", CUDA_R_8F_E5M2, CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0},
        {"mxfp4", CUDA_R_4F_E2M1, CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0},
        {"nvfp4", CUDA_R_4F_E2M1, CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3},
#endif
    };

    struct Product {
        Format format;
        std::int64_t m, n, k;
        const void *a, *sa, *b, *sb;
        void *c;
        float alpha;
        std::size_t workspace_bytes;
        Stream stream;
        Lt lt;

        void matmul() {
            lt.matmul(format.name, m, n, k, a, sa, b, sb, c, format.input_type, output_type, format.mode, alpha,
                      workspace_bytes, stream);
        }
    };

    // ctypes copies the message before returning to Python. Avoid allocating while handling exceptions.
    template <typename Operation>
    const char *checked(Operation operation) noexcept {
        try {
            operation();
            return nullptr;
        } catch (const std::exception &error) {
            static thread_local char message[4096];
            std::snprintf(message, sizeof(message), "%s", error.what());
            return message;
        } catch (...) {
            return "Unknown native exception in direct Lt benchmark";
        }
    }
}  // namespace

extern "C" const char *direct_create(Product **out, const char *preset, std::int64_t m, std::int64_t n, std::int64_t k,
                                     const void *a, const void *sa, const void *b, const void *sb, void *c, float alpha,
                                     std::size_t workspace_bytes, Stream stream) noexcept {
    return checked([&] {
        for (const auto &format : formats) {
            if (std::strcmp(preset, format.name) == 0) {
                *out = new Product{format, m, n, k, a, sa, b, sb, c, alpha, workspace_bytes, stream, {}};
                return;
            }
        }
        throw std::invalid_argument("Direct Lt requires a supported native preset; no implicit conversion");
    });
}

extern "C" const char *direct_matmul(Product *p) noexcept {
    return checked([&] { p->matmul(); });
}

extern "C" const char *direct_destroy(Product *p) noexcept {
    return checked([&] { delete p; });
}
