# Relocated Packed E2M1x2 Free-Conversion Asymmetric Halfway-Neighbor and Saturation Boundaries

Verifies all six packed E2M1x2 free conversion functions in `cuda_fp4.h` from
a relocated `find_package(cuda_emulator CONFIG REQUIRED)` installation:

- `__nv_cvt_float2_to_fp4x2(..., __NV_E2M1, mode)`
- `__nv_cvt_double2_to_fp4x2(..., __NV_E2M1, mode)`
- `__nv_cvt_halfraw2_to_fp4x2(..., __NV_E2M1, mode)`
- `__nv_cvt_bfloat16raw2_to_fp4x2(..., __NV_E2M1, mode)`
- `__nv_cvt_fp4x2_to_halfraw2(..., __NV_E2M1)`
- `__nv_cvt_fp4x2_to_bf162raw(..., __NV_E2M1)`

Uses asymmetric nibble lane pairs across all four `cudaRoundMode` values
covering all seven E2M1 halfway midpoints (`0.25`, `0.75`, `1.25`, `1.75`,
`2.5`, `3.5`, `5.0`) with `±1 ULP` neighbors in both signs, the `6.0` MAXNORM
saturation boundary (`6.0 - 1 ULP`, `6.0 + 1 ULP`), and exhaustive widening
over all 256 possible packed E2M1x2 bytes.

`golden.json` records a CPU-first toolkit host reference captured from local
CUDA 13.5.1 (13.5.79) host `cuda_fp4.h` (`evidence_kind: toolkit_host_reference`),
distinct from GB10 hardware captures.

Four negative controls mutate the disposable relocated headers and verify that
narrowing lane swap, widening lane swap, swapped directed rounding modes
(`cudaRoundMinInf`/`cudaRoundPosInf`), and broken tie-to-even rounding are each
detected.
