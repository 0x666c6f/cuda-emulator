# Relocated Scalar E2M3 Free-Conversion Halfway-Neighbor and Saturation Boundaries

Verifies all six scalar E2M3 free conversion functions in `cuda_fp6.h` from a
relocated `find_package(cuda_emulator CONFIG REQUIRED)` installation:

- `__nv_cvt_float_to_fp6(..., __NV_E2M3, mode)`
- `__nv_cvt_double_to_fp6(..., __NV_E2M3, mode)`
- `__nv_cvt_halfraw_to_fp6(..., __NV_E2M3, mode)`
- `__nv_cvt_bfloat16raw_to_fp6(..., __NV_E2M3, mode)`
- `__nv_cvt_fp6_to_halfraw(..., __NV_E2M3)`
- `__nv_cvt_fp6_to_bf16raw(..., __NV_E2M3)`

Tests all four `cudaRoundMode` values and both signs across nine E2M3 regime
midpoints (`0.0625`, `0.9375`, `1.0625`, `1.1875`, `1.9375`, `2.125`, `3.875`,
`4.25`, `7.25`) plus the `7.5` MAXNORM saturation boundary at `(val - 1 ULP,
val, val + 1 ULP)`, and exhaustive widening over all 64 6-bit E2M3 codes.

`golden.json` records a CPU-first toolkit host reference captured from local
CUDA 13.5.1 (13.5.79) host `cuda_fp6.h` (`evidence_kind: toolkit_host_reference`),
distinct from GB10 hardware captures.

Three negative controls mutate the disposable relocated `small_float.h` and
verify that swapped directed rounding modes (`cudaRoundMinInf`/`cudaRoundPosInf`),
broken tie-to-even rounding, and wrong MAXNORM saturation cap are each detected.
