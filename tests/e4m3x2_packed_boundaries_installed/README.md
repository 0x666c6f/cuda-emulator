# Relocated Packed E4M3x2 Free-Conversion Lane-Order, Rounding, and Saturation Boundaries

Verifies all six packed E4M3x2 free conversion functions in `cuda_fp8.h` from
a relocated `find_package(cuda_emulator CONFIG REQUIRED)` installation:

- `__nv_cvt_float2_to_fp8x2(..., __NV_E4M3)`
- `__nv_cvt_double2_to_fp8x2(..., __NV_E4M3)`
- `__nv_cvt_halfraw2_to_fp8x2(..., __NV_E4M3)`
- `__nv_cvt_bfloat16raw2_to_fp8x2(..., __NV_E4M3)`
- `__nv_cvt_fp8x2_to_halfraw2(..., __NV_E4M3)`
- `__nv_cvt_fp8x2_to_bf162raw(..., __NV_E4M3)`

Uses asymmetric lane pairs across `__NV_NOSAT`/`__NV_SATFINITE` covering signed
zeros, subnormal/normal tie-to-even midpoints (`2^-10`, `15*2^-10`, `1.0625`,
`1.1875`, `1.9375`), the `464.0` MAXNORM/overflow saturation cliff (`448.0`,
`464.0`, `464.0 + 1 ULP`, `480.0`, `512.0`, `±MAX`, `±Inf`), signed NaNs
(including `double2` sign preservation), and all 256 widening codes paired
asymmetrically plus explicit special pairs.

`golden.json` records a CPU-first toolkit host reference captured from local
CUDA 13.5.1 (13.5.79) host `cuda_fp8.h` (`evidence_kind: toolkit_host_reference`),
distinct from GB10 hardware captures.

Four negative controls mutate the disposable relocated `cuda_fp8.h` and verify
that narrowing lane swap, widening lane swap, wrong saturation mode, and wrong
rounding mode (`cudaRoundNearest` -> `cudaRoundZero`) are each detected.
