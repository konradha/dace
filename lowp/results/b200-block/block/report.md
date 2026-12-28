# Block-scaled GEMM — NVIDIA B200 (CUDA) — full-size GPU measurements

**Setup.** sm_100; driver 620.70.10; CUDA SDK 13.1.115; core 1965 MHz at capture; memory 3996 MHz at capture; cuBLAS 130201; cuBLASLt 130201; DaCe 2.0.0b4; 3 warmups; 30 timed repetitions per case; [run configuration](../metadata.json). Times are medians [Q1–Q3, the IQR] in ms (synchronized host; compilation and transfers excluded). Device events use a separate pass. Conversion is timed separately from execution.

Largest measured size per case (M = N = K). [Recorded rows](../block_summary.csv) may be partial; check the run log for completion and test status.

Case / route / phase | Size | Host ms | Event ms | TFLOP/s | GB/s | Element B | Scale B | Physical B | Rel. L2 | Max error
:--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---:
gemm / fp32 / cuBLAS / kernel | 16384 | 133.1 [133.1–133.1] | 133.1 [133.1–133.1] | 66.1 | — | 2,147,483,648 | — | — | 2.29e-06 | 0.0047
gemm / fp32 / cuBLAS / direct | 16384 | 133.1 [133.1–133.1] | 133.1 [133.1–133.1] | 66.1 | — | 2,147,483,648 | — | — | 2.29e-06 | 0.0047
gemm / bf16 / numpy / conversion | 16384 | 146.7 [146.7–146.7] | — | — | — | — | — | — | — | —
gemm / bf16 / cuBLAS / kernel | 16384 | 5.749 [5.729–6.241] | 6.158 [6.158–6.159] | 1.53e+03 | — | 1,073,741,824 | — | — | 0.00235 | 1.83
gemm / bf16 / cuBLAS / direct | 16384 | 6.157 [6.119–6.453] | 6.305 [6.304–6.307] | 1.43e+03 | — | 1,073,741,824 | — | — | 0.00235 | 1.83
block / mxfp8_e4m3 / maps / dequantization | 16384 | 8.676 [8.676–8.676] | 8.675 [8.675–8.676] | — | 311 | 536,870,912 | 16,777,216 | 2,147,483,648 | — | —
block / mxfp8_e4m3 / dequant / dequant->cuBLAS:fp32 / end_to_end | 16384 | 143.4 [143.4–143.8] | 143.4 [143.3–145] | 61.3 | — | 536,870,912 | 16,777,216 | 2,147,483,648 | 0.0416 | 31.9
block / mxfp8_e4m3 / cuBLASLt / tile->cuBLASLt:mxfp8_e4m3 / end_to_end | 16384 | 3.574 [3.552–3.667] | 3.673 [3.659–3.82] | 2.46e+03 | — | 536,870,912 | 16,777,216 | 553,648,128 | 0.0416 | 31.9
block / mxfp8_e4m3 / maps / tiling | 16384 | 0.3382 [0.3379–0.3384] | 0.3378 [0.3375–0.338] | — | 99.2 | 536,870,912 | 16,777,216 | 16,777,216 | — | —
block / mxfp8_e4m3 / cuBLASLt / cuBLASLt:mxfp8_e4m3 / kernel | 16384 | 3.343 [2.958–3.354] | 3.658 [3.357–3.66] | 2.63e+03 | — | 536,870,912 | 16,777,216 | 553,648,128 | 0.0416 | 31.9
block / mxfp8_e4m3 / cuBLASLt / cuBLASLt:mxfp8_e4m3 / direct | 16384 | 3.566 [3.398–3.649] | 3.497 [3.432–3.54] | 2.47e+03 | — | 536,870,912 | 16,777,216 | 553,648,128 | 0.0416 | 31.9
block / mxfp8_e5m2 / maps / dequantization | 16384 | 8.675 [8.675–8.676] | 8.675 [8.675–8.675] | — | 311 | 536,870,912 | 16,777,216 | 2,147,483,648 | — | —
block / mxfp8_e5m2 / dequant / dequant->cuBLAS:fp32 / end_to_end | 16384 | 143.4 [143.4–144.6] | 143.4 [143.4–143.5] | 61.3 | — | 536,870,912 | 16,777,216 | 2,147,483,648 | 0.0763 | 60.4
block / mxfp6_e2m3 / maps / dequantization | 16384 | 8.676 [8.676–8.676] | 8.675 [8.675–8.676] | — | 311 | 536,870,912 | 16,777,216 | 2,147,483,648 | — | —
block / mxfp6_e2m3 / dequant / dequant->cuBLAS:fp32 / end_to_end | 16384 | 143.4 [143.3–144.1] | 143.4 [143.3–144.2] | 61.4 | — | 536,870,912 | 16,777,216 | 2,147,483,648 | 0.0401 | 30.8
block / mxfp6_e2m3 / cuBLASLt / widen->tile->cuBLASLt:mxfp8_e4m3 / end_to_end | 16384 | 12.78 [12.77–12.79] | 12.81 [12.79–14.65] | 688 | — | 536,870,912 | 16,777,216 | 553,648,128 | 0.0401 | 30.8
block / mxfp6_e2m3 / maps / widening | 16384 | 8.685 [8.684–8.685] | 8.684 [8.684–8.684] | — | 124 | 536,870,912 | 16,777,216 | 536,870,912 | — | —
block / mxfp6_e2m3 / maps / tiling | 16384 | 0.2854 [0.2852–0.2859] | 0.2848 [0.2843–0.2851] | — | 118 | 536,870,912 | 16,777,216 | 16,777,216 | — | —
block / mxfp6_e2m3 / cuBLASLt / cuBLASLt:mxfp8_e4m3 / kernel | 16384 | 2.854 [2.846–2.868] | 3.835 [3.756–3.836] | 3.08e+03 | — | 536,870,912 | 16,777,216 | 553,648,128 | 0.0401 | 30.8
block / mxfp6_e2m3 / cuBLASLt / cuBLASLt:mxfp8_e4m3 / direct | 16384 | 3.437 [3.419–3.439] | 3.375 [3.374–3.497] | 2.56e+03 | — | 536,870,912 | 16,777,216 | 553,648,128 | 0.0401 | 30.8
block / mxfp6_e3m2 / maps / dequantization | 16384 | 8.676 [8.676–8.677] | 8.676 [8.675–8.676] | — | 311 | 536,870,912 | 16,777,216 | 2,147,483,648 | — | —
block / mxfp6_e3m2 / dequant / dequant->cuBLAS:fp32 / end_to_end | 16384 | 143.4 [143.4–143.8] | 143.6 [143.4–144.3] | 61.3 | — | 536,870,912 | 16,777,216 | 2,147,483,648 | 0.0763 | 60.4
block / mxfp6_e3m2 / cuBLASLt / widen->tile->cuBLASLt:mxfp8_e4m3 / end_to_end | 16384 | 12.68 [12.67–12.69] | 12.7 [12.68–13.33] | 694 | — | 536,870,912 | 16,777,216 | 553,648,128 | 0.0763 | 60.4
block / mxfp6_e3m2 / maps / widening | 16384 | 8.684 [8.663–8.684] | 8.684 [8.683–8.684] | — | 124 | 536,870,912 | 16,777,216 | 536,870,912 | — | —
block / mxfp6_e3m2 / maps / tiling | 16384 | 0.2854 [0.2849–0.2857] | 0.2848 [0.2845–0.2852] | — | 118 | 536,870,912 | 16,777,216 | 16,777,216 | — | —
block / mxfp6_e3m2 / cuBLASLt / cuBLASLt:mxfp8_e4m3 / kernel | 16384 | 2.887 [2.866–2.928] | 3.334 [3.332–3.335] | 3.05e+03 | — | 536,870,912 | 16,777,216 | 553,648,128 | 0.0763 | 60.4
block / mxfp6_e3m2 / cuBLASLt / cuBLASLt:mxfp8_e4m3 / direct | 16384 | 2.96 [2.959–3.324] | 3.335 [2.956–3.337] | 2.97e+03 | — | 536,870,912 | 16,777,216 | 553,648,128 | 0.0763 | 60.4
block / mxfp4 / maps / dequantization | 16384 | 8.676 [8.676–8.676] | 8.675 [8.675–8.676] | — | 280 | 268,435,456 | 16,777,216 | 2,147,483,648 | — | —
block / mxfp4 / dequant / dequant->cuBLAS:fp32 / end_to_end | 16384 | 143.4 [143.4–143.6] | 143.4 [143.4–144.3] | 61.3 | — | 268,435,456 | 16,777,216 | 2,147,483,648 | 0.162 | 120
block / mxfp4 / cuBLASLt / widen->tile->cuBLASLt:mxfp8_e4m3 / end_to_end | 16384 | 12.6 [12.57–12.7] | 12.74 [12.66–13.34] | 698 | — | 268,435,456 | 16,777,216 | 553,648,128 | 0.162 | 120
block / mxfp4 / maps / widening | 16384 | 8.677 [8.677–8.677] | 8.676 [8.676–8.676] | — | 92.8 | 268,435,456 | 16,777,216 | 536,870,912 | — | —
block / mxfp4 / maps / tiling | 16384 | 0.2855 [0.2853–0.2857] | 0.2847 [0.2844–0.2849] | — | 118 | 268,435,456 | 16,777,216 | 16,777,216 | — | —
block / mxfp4 / cuBLASLt / cuBLASLt:mxfp8_e4m3 / kernel | 16384 | 2.719 [2.711–2.726] | 3.445 [3.438–3.504] | 3.24e+03 | — | 268,435,456 | 16,777,216 | 553,648,128 | 0.162 | 120
block / mxfp4 / cuBLASLt / cuBLASLt:mxfp8_e4m3 / direct | 16384 | 3.144 [2.76–3.147] | 3.155 [3.104–3.321] | 2.8e+03 | — | 268,435,456 | 16,777,216 | 553,648,128 | 0.162 | 120
block / nvfp4 / maps / dequantization | 16384 | 8.675 [8.675–8.676] | 8.675 [8.674–8.675] | — | 282 | 268,435,456 | 33,554,432 | 2,147,483,648 | — | —
block / nvfp4 / dequant / dequant->cuBLAS:fp32 / end_to_end | 16384 | 147.7 [147.6–148.5] | 147.7 [147.6–147.9] | 59.6 | — | 268,435,456 | 33,554,432 | 2,147,483,648 | 0.134 | 107
block / nvfp4 / cuBLASLt / tile->cuBLASLt:nvfp4 / end_to_end | 16384 | 2.533 [2.516–3.901] | 2.53 [2.517–2.64] | 3.47e+03 | — | 268,435,456 | 33,554,432 | 301,989,888 | 0.134 | 107
block / nvfp4 / maps / tiling | 16384 | 0.5557 [0.5553–0.5561] | 0.5535 [0.5516–0.5539] | — | 121 | 268,435,456 | 33,554,432 | 33,554,432 | — | —
block / nvfp4 / cuBLASLt / cuBLASLt:nvfp4 / kernel | 16384 | 1.646 [1.638–1.693] | 1.77 [1.702–1.782] | 5.34e+03 | — | 268,435,456 | 33,554,432 | 301,989,888 | 0.134 | 107
block / nvfp4 / cuBLASLt / cuBLASLt:nvfp4 / direct | 16384 | 1.859 [1.858–1.861] | 1.743 [1.739–1.853] | 4.73e+03 | — | 268,435,456 | 33,554,432 | 301,989,888 | 0.134 | 107

![TFLOP/s by measured case and size](measurements.png)

**Accuracy.** Relative L2 and maximum absolute error are against FP64.

**Limits.** GPU BLAS performance comes from vendor kernels, not DaCe. DaCe lets one program call them on either vendor.

The preset describes inputs, not necessarily native arithmetic. Use the actual route; isolated phase medians do not sum to an end-to-end measurement.
