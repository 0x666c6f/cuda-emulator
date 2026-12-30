# Relocated Scalar E3M2 Free-Conversion Halfway-Neighbor and Saturation Boundaries

Verifies all six scalar E3M2 free conversion functions in `cuda_fp6.h` from a
relocated `find_package(cuda_emulator CONFIG REQUIRED)` installation:

- `__nv_cvt_float_to_fp6(..., __NV_E3M2, mode)`
- `__nv_cvt_double_to_fp6(..., __NV_E3M2, mode)`
- `__nv_cvt_halfraw_to_fp6(..., __NV_E3M2, mode)`
- `__nv_cvt_bfloat16raw_to_fp6(..., __NV_E3M2, mode)`
- `__nv_cvt_fp6_to_halfraw(..., __NV_E3M2)`
- `__nv_cvt_fp6_to_bf16raw(..., __NV_E3M2)`

Tests all four `cudaRoundMode` values and both signs across ten E3M2 regime
midpoints (`0.03125`, `0.21875`, `0.28125`, `0.5625`, `1.125`, `1.875`, `3.75`,
`7.5`, `15.0`, `26.0`) plus the `28.0` MAXNORM saturation boundary at `(val -
1 ULP, val, val + 1 ULP)`, and exhaustive widening over all 64 6-bit E3M2
codes.

`golden.json` records a CPU-first toolkit host reference captured from local
CUDA 13.5.1 (13.5.79) host `cuda_fp6.h` (`evidence_kind: toolkit_host_reference`),
distinct from GB10 hardware captures.

Three negative controls mutate the disposable relocated `small_float.h` and
verify that swapped directed rounding modes (`cudaRoundMinInf`/`cudaRoundPosInf`),
broken tie-to-even rounding, and wrong MAXNORM saturation cap are each detected.
