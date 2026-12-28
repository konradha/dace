# Read-only storage — NVIDIA B200 (CUDA) — full-size GPU measurements

**Setup.** sm_100; driver 620.70.10; CUDA SDK 13.1.115; core 1965 MHz at capture; memory 3996 MHz at capture; cuBLAS 130201; cuBLASLt 130201; DaCe 2.0.0b4; 3 warmups; 30 timed repetitions per case; [run configuration](../metadata.json). Times are medians [Q1–Q3, the IQR] in ms (synchronized host; compilation and transfers excluded). Conversion is timed separately from execution.

Largest measured size per case (number of 128 × 128 planes). [Recorded rows](../stencil_summary.csv) may be partial; check the run log for completion and test status.

Case / route / phase | Size | Host ms | B/point | GB/s | Triad share | Speedup | Range counts | Rel. L2 | Max error
:--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---:
triad / fp32 / dace / kernel | 16384 | 1.09 [1.089–1.09] | 12 | 2.96e+03 | 100.0% | 1× | — | 2.67e-08 | 1.19e-07
7-point / fp64 / dace / kernel | 16384 | 2.667 [2.666–2.667] | 72 | 7.25e+03 | 245.2% | 1× | — | 1.16e-16 | 1.78e-15
7-point / fp32 / dace / kernel | 16384 | 1.598 [1.597–1.6] | 36 | 6.05e+03 | 204.6% | 1× | — | 5.97e-08 | 6.67e-07
7-point / fp32_float16 / numpy_host / conversion | 16384 | 2364 [2357–2372] | — | — | — | — | 115016/0/114905/57/0 | — | —
7-point / fp32_float16 / dace / kernel | 16384 | 1.43 [1.429–1.43] | 22 | 4.13e+03 | 139.7% | 1.12× | — | 0.000185 | 0.00109
7-point / fp32_bfloat16 / numpy_host / conversion | 16384 | 519 [517.6–523] | — | — | — | — | 0/0/0/0/0 | — | —
7-point / fp32_bfloat16 / dace / kernel | 16384 | 1.429 [1.428–1.429] | 22 | 4.13e+03 | 139.8% | 1.12× | — | 0.00148 | 0.00895
ICON / fp64 / dace / kernel | 16384 | 1.48 [1.48–1.48] | 40 | 7.26e+03 | 245.4% | 1× | — | 6.8e-17 | 2.22e-16
ICON / fp32 / dace / kernel | 16384 | 1.092 [1.092–1.093] | 20 | 4.92e+03 | 166.3% | 1× | — | 4.45e-08 | 1.76e-07
ICON / fp32_float16 / numpy_host / conversion | 16384 | 676.3 [672.8–687.8] | — | — | — | — | 16415/0/16399/10/0 | — | —
ICON / fp32_float16 / dace / kernel | 16384 | 1.091 [1.09–1.091] | 16 | 3.94e+03 | 133.2% | 1× | — | 0.000185 | 0.00048
ICON / fp32_bfloat16 / numpy_host / conversion | 16384 | 149.3 [149–149.5] | — | — | — | — | 0/0/0/0/0 | — | —
ICON / fp32_bfloat16 / dace / kernel | 16384 | 1.091 [1.091–1.092] | 16 | 3.94e+03 | 133.2% | 1× | — | 0.00148 | 0.00388
ICON / mixed / dace / kernel | 16384 | 1.106 [1.106–1.107] | 24 | 5.82e+03 | 197.0% | 1× | — | 4.17e-08 | 1.63e-07
ICON / mixed_float16 / numpy_host / conversion | 16384 | 675.4 [673.3–689] | — | — | — | — | 16415/0/16399/10/0 | — | —
ICON / mixed_float16 / dace / kernel | 16384 | 1.093 [1.092–1.093] | 20 | 4.91e+03 | 166.2% | 1.01× | — | 0.000185 | 0.00048
ICON / mixed_bfloat16 / numpy_host / conversion | 16384 | 152 [151.9–152.4] | — | — | — | — | 0/0/0/0/0 | — | —
ICON / mixed_bfloat16 / dace / kernel | 16384 | 1.093 [1.092–1.093] | 20 | 4.91e+03 | 166.2% | 1.01× | — | 0.00148 | 0.00388

![Effective GB/s by measured case and size](measurements.png)

**Accuracy.** Relative L2 and maximum absolute error are against FP64 (FP32 NumPy for triad).

Range counts total the narrowed fields per conversion: nonzero magnitudes below normal / above maximum / stored subnormals / rounded to zero / overflow. See CSV for each field.

**Limits.** Bandwidth uses modeled bytes per point, not measured memory traffic. Triad share compares effective bandwidth with the measured triad at the same size. Narrowed variants are compared with the same computation using unnarrowed inputs.

ICON `compute_contravariant_correction` is one favorable stencil with two static metric fields; this is not an ICON speedup. Data: synthetic.
