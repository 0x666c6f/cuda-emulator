# Relocated Packed E8M0x2 Free-Conversion Lane-Order, Saturation, and Special-Value Boundaries

Verifies all four packed `e8m0x2` free conversion functions in `cuda_fp8.h`
from a relocated `find_package(cuda_emulator CONFIG REQUIRED)` installation:

- `__nv_cvt_float2_to_e8m0x2`
- `__nv_cvt_double2_to_e8m0x2`
- `__nv_cvt_bfloat162raw_to_e8m0x2`
- `__nv_cvt_e8m0x2_to_bf162raw`

Uses asymmetric lane pairs across both saturation modes (`__NV_NOSAT`,
`__NV_SATFINITE`), all four `cudaRoundMode` values, lower subnormal/midpoint
boundaries, normal midpoints, upper saturation boundaries, infinities, signed
qNaN/sNaN payloads, and all 256 widening codes paired asymmetrically plus
explicit special pairs, comparing word-for-word against CUDA 13.5.1 (13.5.79)
via `golden.json`.

Four negative controls mutate the disposable relocated `cuda_fp8.h` and verify
that narrowing lane swap, widening lane swap, wrong rounding mode, and wrong
saturation mode are each detected.

The separate midpoint consumer pairs a quiet NaN with the top rounding midpoint
(`1.5 * 2^127`) in both lane orders for double, float, and BF16. With no
saturation, nearest and upward produce `0xffff`. With finite saturation, or
when rounding down or toward zero, only the finite lane becomes `0xfe`.
The lane-swap, rounding, and saturation controls must change exactly the
expected midpoint words.

`top-midpoint-gb10.hex` records 48 little-endian words from CUDA 13.5.1 on
GB10 (`sm_121a`). The CUDA 13.5.1 host returns the same bytes. Capture by compiling
`top-midpoint.cu` with `nvcc -std=c++17 -arch=sm_121a` and running through the
GPU queue. The SHA-256 of the raw bytes is
`089093c95cf5e6d60adb5f8f6bab3b3513822ce50071ece981f91c411a4aac1d`.
