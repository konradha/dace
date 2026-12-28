# Read-only storage — NVIDIA B200 (CUDA) — full-size GPU measurements

**Setup.** sm_100; driver 620.70.10; CUDA SDK 13.1.115; core 1965 MHz at capture; memory 3996 MHz at capture; cuBLAS 130201; cuBLASLt 130201; DaCe 2.0.0b4; 3 warmups; 30 timed repetitions per case; [run configuration](../metadata.json). Times are medians [Q1–Q3, the IQR] in ms (synchronized host; compilation and transfers excluded). Conversion is timed separately from execution.

Largest measured size per case (number of 128 × 128 planes). [Recorded rows](../stencil_summary.csv) may be partial; check the run log for completion and test status.

Case / route / phase | Size | Host ms | B/point | GB/s | Triad share | Speedup | Range counts | Rel. L2 | Max error
:--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---:
triad / fp32 / dace / kernel | 16384 | 1.09 [1.09–1.09] | 12 | 2.96e+03 | 100.0% | 1× | — | 2.67e-08 | 1.19e-07
7-point / fp64 / dace / kernel | 16384 | 2.677 [2.676–2.677] | 72 | 7.22e+03 | 244.3% | 1× | — | 1.16e-16 | 1.78e-15
7-point / fp32 / dace / kernel | 16384 | 1.59 [1.589–1.594] | 36 | 6.08e+03 | 205.7% | 1× | — | 5.97e-08 | 6.67e-07
7-point / fp32_float16 / numpy_host / conversion | 16384 | 2305 [2299–2327] | — | — | — | — | 115016/0/114905/57/0 | — | —
7-point / fp32_float16 / dace / kernel | 16384 | 1.4 [1.399–1.401] | 22 | 4.22e+03 | 142.7% | 1.14× | — | 0.000185 | 0.00109
7-point / fp32_bfloat16 / numpy_host / conversion | 16384 | 508.5 [508.3–508.8] | — | — | — | — | 0/0/0/0/0 | — | —
7-point / fp32_bfloat16 / dace / kernel | 16384 | 1.4 [1.399–1.4] | 22 | 4.22e+03 | 142.7% | 1.14× | — | 0.00148 | 0.00895
ICON / fp64 / dace / kernel | 16384 | 1.483 [1.483–1.483] | 40 | 7.24e+03 | 245.0% | 1× | — | 7.36e-17 | 1.11e-16
ICON / fp32 / dace / kernel | 16384 | 1.093 [1.092–1.093] | 20 | 4.91e+03 | 166.2% | 1× | — | 4.43e-08 | 5.28e-08
ICON / fp32_float16 / numpy_host / conversion | 16384 | 3211 [3209–3218] | — | — | — | — | 47058585/0/31188413/15860109/0 | — | —
ICON / fp32_float16 / dace / kernel | 16384 | 1.091 [1.091–1.092] | 16 | 3.94e+03 | 133.2% | 1× | — | 0.000207 | 0.00017
ICON / fp32_bfloat16 / numpy_host / conversion | 16384 | 146.3 [146.2–146.4] | — | — | — | — | 0/0/0/0/0 | — | —
ICON / fp32_bfloat16 / dace / kernel | 16384 | 1.092 [1.091–1.092] | 16 | 3.93e+03 | 133.1% | 1× | — | 0.00166 | 0.00136
ICON / mixed / dace / kernel | 16384 | 1.102 [1.102–1.102] | 24 | 5.85e+03 | 197.8% | 1× | — | 3.98e-08 | 4.57e-08
ICON / mixed_float16 / numpy_host / conversion | 16384 | 3224 [3220–3226] | — | — | — | — | 47058585/0/31188413/15860109/0 | — | —
ICON / mixed_float16 / dace / kernel | 16384 | 1.093 [1.093–1.094] | 20 | 4.91e+03 | 166.2% | 1.01× | — | 0.000207 | 0.00017
ICON / mixed_bfloat16 / numpy_host / conversion | 16384 | 146.3 [146.3–146.4] | — | — | — | — | 0/0/0/0/0 | — | —
ICON / mixed_bfloat16 / dace / kernel | 16384 | 1.093 [1.093–1.093] | 20 | 4.91e+03 | 166.2% | 1.01× | — | 0.00166 | 0.00136

![Effective GB/s by measured case and size](measurements.png)

**Accuracy.** Relative L2 and maximum absolute error are against FP64 (FP32 NumPy for triad).

Range counts total the narrowed fields per conversion: nonzero magnitudes below normal / above maximum / stored subnormals / rounded to zero / overflow. See CSV for each field.

**Limits.** Bandwidth uses modeled bytes per point, not measured memory traffic. Triad share compares effective bandwidth with the measured triad at the same size. Narrowed variants are compared with the same computation using unnarrowed inputs.

ICON `compute_contravariant_correction` is one favorable stencil with two static metric fields; this is not an ICON speedup. Data: local metrics /work/icon_metrics.npz shape=(31584, 65) (cyclic prefix), synthetic velocities.
