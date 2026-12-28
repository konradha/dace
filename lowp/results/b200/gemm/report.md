# GEMM with FP32 output — NVIDIA B200 (CUDA) — full-size GPU measurements

**Setup.** sm_100; driver 620.70.10; CUDA SDK 13.1.115; core 1965 MHz at capture; memory 3996 MHz at capture; cuBLAS 130201; cuBLASLt 130201; DaCe 2.0.0b4; 3 warmups; 30 timed repetitions per case; [run configuration](../metadata.json). Times are medians [Q1–Q3, the IQR] in ms (synchronized host; compilation and transfers excluded). Device events use a separate pass. Conversion is timed separately from execution.

Largest measured size per case (M = N = K). [Recorded rows](../gemm_summary.csv) may be partial; check the run log for completion and test status.

Case / route / phase | Size | Host ms | Event ms | TFLOP/s | Element B | Rel. L2 | Max error
:--- | ---: | ---: | ---: | ---: | ---: | ---: | ---:
gemm / fp32 / cuBLAS / kernel | 16384 | 131 [131–131] | 131 [131–131] | 67.2 | 2,147,483,648 | 2.29e-06 | 0.00483
gemm / fp32 / cuBLAS / direct | 16384 | 131 [131–131] | 131 [131–131] | 67.2 | 2,147,483,648 | 2.29e-06 | 0.00483
gemm / bf16 / numpy / conversion | 16384 | 147 [146.9–147.1] | — | — | — | — | —
gemm / bf16 / cuBLAS / kernel | 16384 | 5.913 [5.904–5.94] | 5.981 [5.979–6.014] | 1.49e+03 | 1,073,741,824 | 0.00235 | 1.72
gemm / bf16 / cuBLAS / direct | 16384 | 6.238 [6.036–6.598] | 6.329 [6.301–6.476] | 1.41e+03 | 1,073,741,824 | 0.00235 | 1.72

![TFLOP/s by measured case and size](measurements.png)

**Accuracy.** Relative L2 and maximum absolute error are against FP64.

**Limits.** GPU BLAS performance comes from vendor kernels, not DaCe. DaCe lets one program call them on either vendor.

**DaCe minus direct BLAS** (host medians, including wrapper costs): fp32 at N=16384: +0.000585 ms; bf16 at N=16384: -0.325 ms.
