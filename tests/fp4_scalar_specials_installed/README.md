# Relocated Scalar FP4 Signed-Zero, Halfway-Neighbor, and Special-Value Conversions

Verifies all six scalar free conversion functions in `cuda_fp4.h` from a
relocated `find_package(cuda_emulator CONFIG REQUIRED)` installation:

- `__nv_cvt_float_to_fp4`
- `__nv_cvt_double_to_fp4`
- `__nv_cvt_halfraw_to_fp4`
- `__nv_cvt_bfloat16raw_to_fp4`
- `__nv_cvt_fp4_to_halfraw`
- `__nv_cvt_fp4_to_bf16raw`

Across all four `cudaRoundMode` values, tests signed zeros, smallest
subnormals, all seven E2M1 halfway midpoints (`0.25, 0.75, 1.25, 1.75, 2.5,
3.5, 5.0`) with `±1 ULP` neighbors in both signs, saturation boundaries,
infinities, signed qNaN/sNaN payloads (mapped to positive `MAXNORM` `0x7`),
and exhaustive widening over all 16 4-bit FP4 codes, comparing word-for-word
against CUDA 13.5.1 (13.5.79) via `golden.json`.

Four negative controls mutate the disposable relocated `small_float.h` and
verify that wrong tie-to-even rounding, wrong NaN representation, lost
narrowing zero sign, and lost widening zero sign are each detected.
