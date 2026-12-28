<!-- Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved. -->
# Low-precision review guide

Review **13 proposed changes**, not the combined diff. The fourteenth branch, `lowp-hardware`, integrates them for [reproduction](README.md) and carries the measurements. The fork's `master` is upstream `spcl/dace` `main` at `164994523b`.

## Review order and bases

1. [Part B: nine drafts and comparisons](PART_B.md). Each branches independently from `master`. Start with A → B → C → D (arithmetic, reductions, pure BLAS, `where`), then H → I → J (promotion, ONNX, docs). Publish J after A–C so the examples hold. E (BF16 GPU GEMM) and F (read-only storage) can proceed alongside Part A.
2. [Part A: four drafts and comparisons](PART_A.md). Review the node first. Follow the Lt stack for the vendor backends; review `dequant` directly against the node, **not** against either Lt branch.

| Package | Branch and tip | Compare against |
| --- | --- | --- |
| 1 · reference and widening | `block-scaled-matmul` · `bf456a9530` | `master` · `164994523b` |
| 2 · CUDA | `block-scaled-matmul-cublaslt` · `dd5f911e33` | 1 · `bf456a9530` |
| 3 · ROCm | `block-scaled-matmul-hipblaslt` · `a3d9893ddc` | 2 · `dd5f911e33` |
| 4 · FP32 decode + GEMM | `block-scaled-matmul-dequant` · `8e061e5478` | 1 · `bf456a9530` |

## B200 evidence by source revision

Only NVIDIA B200 (`sm_100`) ran GPU workloads: CUDA SDK 13.1.115, cuBLAS/cuBLASLt 13.2.1.1, driver 620.70.10. Before timing, 10 Part B GPU cases passed, as did 20 block/error cases (one graph test covering six `dequant` presets, 15 Lt tests and four error-reporting tests). Full timings below predate the shared HIP dispatch.

After integrating HIP (`738e94b871`), `bash lowp/run.sh b200 /tmp/results all --smoke` passed [26 GPU tests with no skips](results/b200-conformance/conformance.xml) on the [B200 configuration](results/b200-conformance/metadata.json) and completed all three smoke workloads. This reruns the ten Part B and sixteen product tests, not the four separate runtime-error tests. The E5M2 test accepts a precise unsupported-heuristic error, not a substituted result.

The integrated CPU and code-generation checks passed 227 cases with NumPy 2.5.2 / ml_dtypes 0.6.0 and 186 in a narrower selection with NumPy 2.5.3 / ml_dtypes 0.7.0. All pre-commit hooks passed. The two changed Sphinx pages built with no page warnings; a strict build also reported existing unrelated autodoc warnings.

Figures below are synchronized host medians at the largest size: square GEMM with M = N = K = 16,384, or 16,384 planes of 128 × 128 points.

- **`2db3ae368c` · [GEMM](results/b200/gemm/report.md).** With FP32 output, BF16 inputs took 5.913 ms versus 131 ms for FP32. Host conversion alone took 147 ms. Direct BF16 cuBLAS took 6.238 ms; a lower DaCe median does not establish negative overhead. One DaCe program selects vendor kernels; DaCe does not implement the tensor-core GEMM.
- **`2db3ae368c` · [Synthetic stencils](results/b200/stencil/report.md).** Narrowing seven coefficients to FP16 reduced the FP32 stencil from 1.598 to 1.430 ms (1.12×), despite modeled traffic falling from 36 to 22 B/point. Effective GB/s divides modeled bytes by time, not measured HBM traffic. Shares above 100% compare against the measured same-size triad, not a hardware ceiling.
- **`20b0ac73d6` · [Regional ICON metrics](results/b200-metrics/stencil/report.md).** Two real Swiss regional metric fields were repeated to size; velocities remained synthetic. Mixed precision took 1.102 ms versus 1.093 ms with FP16 metrics (1.01×). Host conversion took 3,224 ms and rounded 15,860,109 nonzero entries to zero across the repeated fields. This is one favorable stencil, `compute_contravariant_correction`, not an end-to-end ICON speedup.
- **`20b0ac73d6` · [Block products](results/b200-block/block/report.md).** Including scale tiling, E4M3 took 3.574 ms and NVFP4 2.533 ms (Q1–Q3: 2.516–3.901 ms). MXFP4 took 12.60 ms; widening alone took 8.677 ms and expanded 256 MiB of codes to 512 MiB. Both MXFP6 formats also used E4M3. Compare `kernel` with `direct` on prepared operands, not `end_to_end`; isolated phase medians do not add. Explicit FP32 `dequant` materialized 2 GiB of operands and took 143.4–147.7 ms including GEMM.

**[E5M2 × E5M2 diagnostics](results/b200-block/block_unsupported.csv).** The cuBLASLt heuristic returned `CUBLAS_STATUS_NOT_SUPPORTED` at 4,096, 8,192 and 16,384. No native timing or silent substitution: explicit `dequant` succeeded. E5M2 cannot widen losslessly to E4M3.

## Audit the numbers

Each report links its configuration and summary. In the corresponding raw CSV ([GEMM](results/b200/gemm.csv), [synthetic](results/b200/stencil.csv), [regional](results/b200-metrics/stencil.csv), [block](results/b200-block/block.csv)), group by kernel, size, variant, preset where applicable, route and phase. After three warmups, each case has 30 synchronized `time_ms` samples. Compare their linearly interpolated 25th, 50th and 75th percentiles with `q1_ms`, `median_ms` and `q3_ms`; IQR = Q3 − Q1. `event_ms` is a separate pass where available, not a paired measurement. Compilation and transfers are excluded; block timing starts with resident quantized inputs.

Separate input quantization from implementation error. For NVFP4, relative L2 was 0.134 against the original-input FP64 product but `decoded_relative_l2` was 2.54e−8 against the FP64 product of decoded inputs. These finite cases do not establish vendor NaN or infinity behavior.

**Coverage limits.** ROCm 7.2.4 / hipBLASLt 1.2.2 checks covered generated host syntax and device-only objects, not linking or execution. The HIP software packer was checked on CPU, not on AMD hardware. No gfx950 or MI300A timings; MI300A uses explicit `dequant` only. No native MXFP4 execution on compute capability 10.7 or block execution on 12.x.
