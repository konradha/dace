<!-- Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved. -->
# Block-scaled matrix multiplication PR drafts

## [1](https://github.com/spcl/dace/compare/main...konradha:block-scaled-matmul) — Add block-scaled matrix multiplication and a CPU reference

Ordinary GEMM cannot express a different scale for every block along each input row. Add `blas.block_scaled_matmul` and a `BlockScaledMatMul` node for already quantized operands. The operation writes `alpha * A @ B.T`, with B stored as `[N, K]`.

MXFP8 (E4M3 or E5M2), MXFP6 (E2M3 or E3M2) and MXFP4 use one E8M0 scale per 32 elements. NVFP4 uses one unsigned UE4M3 scale per 16 elements, ignoring the sign bit. Pass the product of its tensor scales as `alpha`.

The `pure` CPU expansion accumulates each block dot product in FP32, applies the scales and sums blocks in order. It rounds once to FP32, BF16 or FP16. `widen` converts MXFP6 and MXFP4 exactly to E4M3 in explicit maps, preserving scales and `alpha`. The two temporaries add `(M+N)K` bytes: the same size as the byte-stored MXFP6 inputs or twice the packed MXFP4 inputs, excluding scales.

**Tests:** All 41 CPU cases passed in both dependency environments. They cover all six presets against an FP64 reference, bitwise agreement after widening, both nibble orders, scale extremes, frontend serialization and invalid layouts. Quantization helpers are test-only. This branch does not target GPU execution.

## [2](https://github.com/konradha/dace/compare/block-scaled-matmul...block-scaled-matmul-cublaslt) — Run block-scaled products through cuBLASLt

The CPU reference cannot use NVIDIA block-scaled kernels. Add `cuBLASLt` for MXFP8 and NVFP4. Both MXFP6 formats and, by default, MXFP4 widen exactly to E4M3 before calling cuBLASLt. GPU maps repack high-first FP4 and tile plain scales. With `scale_layout='native'`, supply prepacked, zero-padded 128-row by four-block tiles instead.

Reuse handles and workspace per device and stream. Each call requests one heuristic candidate and checks status, count, candidate state and workspace size. Descriptors carry the current scale pointers, so rebuilding them avoids stale bindings. A future algorithm cache could follow `dace::fft::PlanCache` and rebind those pointers. Generated code catches C++ exceptions before they cross the C boundary. Python receives a `RuntimeError` with preset, dimensions, operation and status, not a silent fallback.

**Tests:** 22 CPU layout, dispatch and error cases passed. In an integrated NVIDIA B200 run, 15 Lt tests and four GPU error-reporting tests passed, including pre-tiled scales, alignment failures and two streams. Native MXFP4 requires compute capability 10.7 and library support; only rejection was tested on B200.

E5M2 × E5M2 is undocumented. On B200 (cuBLASLt 13.2.1.1, driver 620.70.10), the heuristic returned `CUBLAS_STATUS_NOT_SUPPORTED` for square sizes 4096, 8192 and 16384. With the [dequant branch](https://github.com/konradha/dace/tree/block-scaled-matmul-dequant), use plain scales and set `node.implementation = 'dequant'`. That route succeeded at all three sizes without narrowing E5M2.

## [3](https://github.com/konradha/dace/compare/block-scaled-matmul-cublaslt...block-scaled-matmul-hipblaslt) — Generate hipBLASLt block-scaled products for gfx950

The CUDA scale tiles and format choices do not carry over to AMD. Add a `hipBLASLt` expansion targeting gfx950. Both `plain` and `native` use contiguous `[R, K/32]` E8M0 scales in row order, not CUDA tiles or pre-swizzled AMD buffers.

Request native OCP MXFP8 and MXFP4. Repack high-first FP4 on the GPU. Both MXFP6 formats widen exactly to E4M3, adding one temporary byte per input element. Reject NVFP4: its 16-element UE4M3 scales require the separate `dequant` implementation.

Require M and N divisible by 16, K divisible by 128 and each matrix smaller than 4 GiB. Check the heuristic's status, result count, candidate state and workspace requirement. A missing algorithm raises a Python error. Descriptors are released even if setup fails partway through.

**Tests:** 94 CPU tests passed, including the node, routing and HIP dialect cases. With ROCm 7.2.4 and hipBLASLt 1.2.2 headers, generated host code passed syntax checks and all five native or widened routes compiled to gfx950 device objects. HIP's software packer placed the first element in the low nibble for all 256 FP4 pairs on CPU.

No AMD linking or GPU execution was performed. The software check cannot establish hardware nibble order, numerical agreement or whether the installed hipBLASLt and rocRoller configuration offers a plain-scale algorithm.

## [4](https://github.com/konradha/dace/compare/block-scaled-matmul...block-scaled-matmul-dequant) — Decode block-scaled inputs for ordinary FP32 GEMM

Some devices lack block scaling, and even a capable GPU may have no native algorithm for a format pair. Add an explicit `dequant` implementation independent of either Lt branch. Supply plain scales and set `node.implementation = 'dequant'` before automatic optimization.

Two maps decode and scale the operands in FP32. An ordinary `Gemm` computes `A @ B.T`, using the CPU BLAS default, cuBLAS with TF32 disabled, or hipBLAS. Apply `alpha` in FP32 and cast once if needed.

Decoded inputs add `4(M+N)K` bytes, eight times the packed FP4 element storage or four times the byte-stored FP6 or FP8 elements. BF16 and FP16 outputs also need a `4MN`-byte FP32 product buffer. Finite NVFP4 elements times finite UE4M3 scales decode exactly. Extreme MX scales can overflow during decoding, and individual products can overflow before cancellation even when the blockwise reference remains finite.

**Tests:** Four CPU and code-generation cases passed, including all six presets against FP64, high-first FP4 decoding and rejection of native scales. In an integrated NVIDIA B200 run, one compiled GPU graph passed for all six presets, including E5M2 × E5M2. Generated HIP host code passed syntax checks and all six routes compiled to device objects for gfx942 and gfx950. No AMD linking or GPU execution was performed.
