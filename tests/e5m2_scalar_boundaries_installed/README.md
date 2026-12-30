# Relocated Scalar E5M2 Free-Conversion Rounding and Saturation Boundaries

Verifies all six scalar E5M2 free conversion functions in `cuda_fp8.h` from a
relocated `find_package(cuda_emulator CONFIG REQUIRED)` installation:

- `__nv_cvt_float_to_fp8(..., __NV_E5M2)`
- `__nv_cvt_double_to_fp8(..., __NV_E5M2)`
- `__nv_cvt_halfraw_to_fp8(..., __NV_E5M2)`
- `__nv_cvt_bfloat16raw_to_fp8(..., __NV_E5M2)`
- `__nv_cvt_fp8_to_halfraw(..., __NV_E5M2)`
- `__nv_cvt_fp8_to_bf16raw(..., __NV_E5M2)`

Tests both saturation modes (`__NV_NOSAT`, `__NV_SATFINITE`) and both signs
across subnormal and subnormal-to-normal tie-to-even midpoints (`2^-17`,
`7*2^-17`), normal tie-to-even midpoints (`1.125`, `1.375`, `1.875`), the
`61440.0` MAXNORM/infinity saturation cliff (`57344.0`, `61440.0 - 1 ULP`,
`61440.0`, `61440.0 + 1 ULP`, `65536.0`, `MAX`, `±Inf`), and exhaustive
widening over all 256 E5M2 codes.

`golden.json` records a CPU-first toolkit host reference captured from local
CUDA 13.5.1 (13.5.79) host `cuda_fp8.h` (`evidence_kind: toolkit_host_reference`),
distinct from GB10 hardware captures.

Three negative controls mutate the disposable relocated headers and verify that
wrong saturation mode, wrong rounding mode (`cudaRoundNearest` ->
`cudaRoundZero`), and broken tie-to-even rounding are each detected.
