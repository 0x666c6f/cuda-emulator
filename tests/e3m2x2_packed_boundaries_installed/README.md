# Relocated Packed E3M2x2 Free-Conversion Lane-Order, Halfway-Neighbor, and Saturation Boundaries

Verifies all six packed E3M2x2 free conversion functions in `cuda_fp6.h` from
a relocated `find_package(cuda_emulator CONFIG REQUIRED)` installation:

- `__nv_cvt_float2_to_fp6x2(..., __NV_E3M2, mode)`
- `__nv_cvt_double2_to_fp6x2(..., __NV_E3M2, mode)`
- `__nv_cvt_halfraw2_to_fp6x2(..., __NV_E3M2, mode)`
- `__nv_cvt_bfloat16raw2_to_fp6x2(..., __NV_E3M2, mode)`
- `__nv_cvt_fp6x2_to_halfraw2(..., __NV_E3M2)`
- `__nv_cvt_fp6x2_to_bf162raw(..., __NV_E3M2)`

Uses asymmetric lane pairs across all four `cudaRoundMode` values covering
E3M2's regime halfway midpoints (`0.03125`, `0.21875`, `0.28125`, `0.5625`,
`1.125`, `1.875`, `3.75`, `7.5`, `15.0`, `26.0`), `±1 ULP` neighbors, the
`28.0` MAXNORM saturation boundary, and all 64 valid 6-bit widening codes
paired asymmetrically.

`golden.json` records a CPU-first toolkit host reference captured from local
CUDA 13.5.1 (13.5.79) host `cuda_fp6.h` (`evidence_kind: toolkit_host_reference`),
distinct from GB10 hardware captures.

Four negative controls mutate the disposable relocated headers and verify that
narrowing lane swap, widening lane swap, swapped directed rounding modes
(`cudaRoundMinInf`/`cudaRoundPosInf`), and broken tie-to-even rounding are each
detected.
