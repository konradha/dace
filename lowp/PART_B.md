<!-- Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved. -->
# Low-precision PR drafts

## [A](https://github.com/konradha/dace/compare/master...fix-lowp-arith) — Preserve BF16 and FP8 results in elementwise arithmetic

Multiplication, negation and floor division can silently store BF16 or FP8 results in integer temporaries. Remainder fails to compile, and division and several math functions unnecessarily produce doubles.

Use the registered floating types for inference. Compute `//` and `%` in FP32 and round each result independently: in E4M3FN, `64 // 3` rounds to 20, but `64 % 3` must still be 1. The device math overloads also cover BF16 `exp`.

**Tests:** All six new CPU cases passed in both dependency environments. They check descriptors and result bits against NumPy with `ml_dtypes`, including negative divisors, signed zero and supported infinities. Generated CUDA and HIP code compiled. All six GPU cases passed in a combined run on a Modal NVIDIA B200 (CUDA 13.1.1, driver 620.70.10). FP8 device tests cover copies, not arithmetic. AMD execution was not tested.

## [B](https://github.com/konradha/dace/compare/master...fix-lowp-reductions) — Use format-specific identities for BF16 and FP8 min/max reductions

`np.min` and `np.max` reject BF16 and FP8 arrays during parsing. OpenMP also initializes private accumulators with infinity, which becomes NaN in E4M3FN.

Use `ml_dtypes.finfo` for finite bounds and define C++ numeric limits for both FP8 formats. Seed reductions with finite extrema for E4M3FN and infinities for BF16 and E5M2. This preserves results such as `min([+inf])`.

**Tests:** All 20 CPU tests passed in each dependency environment. Default and forced OpenMP reductions matched NumPy with 1, 2 and 4 threads on all-positive, all-negative and, where representable, all-infinite inputs. Compile-time checks cover FP8 limits and subnormal encodings. GPU reductions were not tested. This does not change NaN propagation or elementwise `maximum`.

## [C](https://github.com/konradha/dace/compare/master...fix-lowp-blas-pure) — Accumulate pure BF16 and FP8 BLAS products in FP32

BF16 and FP8 `@` and vector `np.dot` fail to expand because the pure implementations pass scalar classes instead of DaCe typeclasses. Fixing the descriptors alone would still round every partial sum to the output type.

Use the actual connector types in `Gemm`, `BatchedMatMul`, `Gemv` and `Dot`. Multiply, accumulate and apply scales in FP32, then cast once. DaCe deliberately keeps the operand dtype for same-type `@`, unlike NumPy with `ml_dtypes`, which returns FP32. Should that inference policy change separately?

The implementation exceeds 150 changed lines outside tests to cover the separate alpha, beta and strided-subset paths, including both GEMV branches.

**Tests:** Six CPU cases passed in each dependency environment against FP32 NumPy references, covering cancellation, 320-term sums, batches, transposed slices and padded outputs. All 79 selected caller tests passed. This covers pure CPU expansions, not vendor BLAS.

## [D](https://github.com/konradha/dace/compare/master...fix-where-weak-scalar) — Keep float32 in `np.where` with Python scalar literals

`np.where(x > 0, x, 0.0)` creates a double temporary for float32 `x`. The integer literal `0` has the same effect. NumPy 2 keeps float32.

Pass literal values to the existing type resolver and emit the conditional in the resolved type. Explicitly typed scalars retain their declared precision. This also fixes the implicit default of `np.select`.

**Tests:** All eight CPU tests in `searching_test.py` passed in both dependency environments. Regression cases check both branch orders, generated C++ conditionals, descriptor types and NumPy values. A typed float64 fallback preserves bits that float32 would lose. This does not change how local variables or explicit `float()` calls are typed. GPU code generation was not tested.

## [H](https://github.com/konradha/dace/compare/master...fix-lowp-result-type) — Make low-precision scalar promotion independent of argument order

`dtypes.result_type_of(float16, bfloat16)` can change when the arguments are reversed. Fixing only equal-width pairs still makes a fold over both FP8 formats and FP16 depend on iteration order.

Promote any two distinct formats among FP16, BF16, E4M3FN and E5M2 to FP32. Equal formats stay unchanged, and a boolean no longer displaces FP8. This conservative rule also widens FP8 with FP16, even though FP16 can represent both FP8 formats exactly.

Integer mixing intentionally stays unchanged: BF16 with int32 remains BF16, unlike NumPy's wider result. This is DaCe's scalar helper, not the NumPy frontend promotion path.

**Tests:** All ten `result_type_of` tests passed in each dependency environment, including pairwise symmetry, every permutation of distinct scalar triples and explicit expectations for low floats, booleans and integers.

## [I](https://github.com/konradha/dace/compare/master...onnx-lowp-types) — Map ONNX BF16 and FP8 tensor types without enabling unsupported casts

ONNX tensor type lookup raises `KeyError` for DaCe's BF16 and FP8 types. Unconditionally adding FP8 enum names would break reverse lookup even for FP32 on older ONNX releases.

Map `BFLOAT16` (16), `FLOAT8E4M3FN` (17) and `FLOAT8E5M2` (19) when available. FP8 enums require ONNX 1.14 or newer. FNUZ encodings remain distinct and unsupported. The pure `Cast` expansion declines nonidentity conversions to FP8 because plain assignment cannot implement Cast-19 saturation semantics.

**Tests:** Ten tests passed with ONNX 1.23.2, checking enum IDs, schema strings, both mapping directions, FNUZ rejection and both `saturate` settings. With ONNX 1.13.1, four passed and four Cast-19 cases skipped because the schema is unavailable. This covers type maps and cast eligibility only, not model import, export or execution.

## [J](https://github.com/konradha/dace/compare/master...doc-lowp-types) — Document BF16 and FP8 arrays in DaCe programs

The frontend guide does not explain which NumPy arrays match DaCe's BF16 and FP8 annotations or how result precision differs from accumulation precision.

Add an E4M3FN input/output example using `ml_dtypes` and describe the tested CPU operations. Explain why assigning `a @ b` to an FP32 array cannot undo rounding to the inferred operand type, even though pure BLAS accumulates in FP32. Distinguish GPU copies of all three formats from BF16 device arithmetic.

**Validation:** The focused Sphinx HTML build succeeded. Unrelated autodoc warnings and an incomplete search-index warning remain. This is documentation only; the CPU guidance depends on the arithmetic, reduction and pure BLAS fixes. It does not claim general GPU FP8 arithmetic or vendor GEMM support.

## [E](https://github.com/konradha/dace/compare/master...bf16-gpu-gemm) — Route 2-D BF16 GEMM through cuBLAS and hipBLAS GemmEx

GPU BLAS expansion rejects BF16 inputs while looking up a conventional BLAS type prefix. Use `GemmEx` directly for BF16 inputs with BF16 or FP32 output. Compute and pass alpha and beta in FP32, including the default device constants.

Frontend `a @ b` still returns BF16. To avoid rounding the result to BF16, connect an FP32 output directly to `Gemm` rather than assigning a BF16 product to an FP32 array.

**Tests:** Eight expansion cases passed for both dialects, output types and scalar pointer modes. Generated CUDA and HIP code compiled. All three execution cases passed against FP32 references in a combined run on a Modal NVIDIA B200 (CUDA 13.1.1, driver 620.70.10), including nontrivial scales and a BF16 rounding midpoint. AMD execution was not tested. This does not add batched GEMM, GEMV or FP8 support.

## [F](https://github.com/konradha/dace/compare/master...narrow-storage-pass) — Narrow selected read-only inputs without changing compute precision

Changing an input descriptor alone leaves invalid mixed-type copies. Replacing dtypes throughout an SDFG also changes the arithmetic.

`NarrowReadOnlyStorage` changes only named read-only FP32/FP64 arrays to FP16 by default or BF16 on request. Callers supply the narrowed arrays. Explicit casts widen each supported element-to-scalar read to its original type. Apply the pass before GPU transformation so the device stores narrow inputs. Widening cannot recover precision lost during storage conversion.

The pass checks all targets before modifying the graph. It rejects writes, aliases, nested consumers, control-flow reads and unsupported direct reads.

**Tests:** Twenty CPU cases passed in each dependency environment, including NumPy comparisons and rejection without partial edits. The FP16 GPU case checked device storage and arithmetic in a combined run on a Modal NVIDIA B200 (CUDA 13.1.1, driver 620.70.10). AMD execution was not tested. Stencil benchmarks are separate from these correctness tests.
