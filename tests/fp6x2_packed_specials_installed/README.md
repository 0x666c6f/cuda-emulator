# Relocated Packed FP6x2 Lane-Order, Signed-Zero, and Special-Value Conversions

Verifies all six packed `fp6x2` free conversion functions in `cuda_fp6.h` from
a relocated `find_package(cuda_emulator CONFIG REQUIRED)` installation:

- `__nv_cvt_float2_to_fp6x2`
- `__nv_cvt_double2_to_fp6x2`
- `__nv_cvt_halfraw2_to_fp6x2`
- `__nv_cvt_bfloat16raw2_to_fp6x2`
- `__nv_cvt_fp6x2_to_halfraw2`
- `__nv_cvt_fp6x2_to_bf162raw`

Uses asymmetric lane pairs across `__NV_E2M3` and `__NV_E3M2`, all four
`cudaRoundMode` values, signed zeros, underflowing subnormals, saturation
boundaries, infinities, signed qNaN/sNaN payloads (mapped to positive `MAXNORM`
`0x1f`), and all 64 6-bit widening codes plus explicit special pairs, comparing
word-for-word against CUDA 13.5.1 (13.5.79) via `golden.json`.

Four negative controls mutate the disposable relocated headers and verify that
narrowing lane swap, widening lane swap, wrong NaN representation, and lost
zero sign are each detected.
