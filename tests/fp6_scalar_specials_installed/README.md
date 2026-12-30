# Relocated Scalar FP6 Special-Value and Signed-Zero Conversions

Verifies all six scalar free conversion functions in `cuda_fp6.h` from a
relocated `find_package(cuda_emulator CONFIG REQUIRED)` installation:

- `__nv_cvt_float_to_fp6`
- `__nv_cvt_double_to_fp6`
- `__nv_cvt_halfraw_to_fp6`
- `__nv_cvt_bfloat16raw_to_fp6`
- `__nv_cvt_fp6_to_halfraw`
- `__nv_cvt_fp6_to_bf16raw`

Across `__NV_E2M3` and `__NV_E3M2`, all four `cudaRoundMode` values, signed
zeros, underflowing subnormals, saturation boundaries, infinities, signed
qNaN/sNaN payloads (which must map to positive `MAXNORM` `0x1f`), and all 64
6-bit FP6 widening codes, outputs are compared word-for-word against CUDA
13.5.1 (13.5.79) via `golden.json`.

Three negative controls mutate the disposable relocated `small_float.h` and
verify that wrong NaN representation, lost narrowing zero sign, and lost
widening zero sign are each detected.
