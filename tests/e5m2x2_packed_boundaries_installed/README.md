# Relocated Packed E5M2x2 Free-Conversion Lane-Order, Rounding, and Saturation Boundaries

Verifies all six packed E5M2x2 free conversion functions in `cuda_fp8.h` from
a relocated `find_package(cuda_emulator CONFIG REQUIRED)` installation:

- `__nv_cvt_float2_to_fp8x2(..., __NV_E5M2)`
- `__nv_cvt_double2_to_fp8x2(..., __NV_E5M2)`
- `__nv_cvt_halfraw2_to_fp8x2(..., __NV_E5M2)`
- `__nv_cvt_bfloat16raw2_to_fp8x2(..., __NV_E5M2)`
- `__nv_cvt_fp8x2_to_halfraw2(..., __NV_E5M2)`
- `__nv_cvt_fp8x2_to_bf162raw(..., __NV_E5M2)`

Uses asymmetric lane pairs across `__NV_NOSAT`/`__NV_SATFINITE` covering signed
zeros, subnormal/normal tie-to-even midpoints (`2^-17`, `7*2^-17`, `1.125`,
`1.375`, `1.875`), the `61440.0` MAXNORM/infinity saturation cliff (`57344.0`,
`61440.0 - 1 ULP`, `61440.0`, `61440.0 + 1 ULP`, `65536.0`, `±MAX`, `±Inf`),
signed NaNs (including `double2` sign and bit 50 preservation), and all 256
widening codes paired asymmetrically plus explicit special pairs.

`golden.json` records a CPU-first toolkit host reference captured from local
CUDA 13.5.1 (13.5.79) host `cuda_fp8.h` (`evidence_kind: toolkit_host_reference`),
distinct from GB10 hardware captures.

The exact E5M2 subnormal-to-normal midpoint `7 * 2^-17` is paired
with its negative in both lane orders for double, float, half, and BF16.
The API uses nearest-even for both saturation settings. The packed words
are `0x8404` with the positive input first and `0x0484` with it second.
The deliberate round-toward-zero fault gives `0x8303` and `0x0383`.

The host digest includes those 16 words. They match the 32 little-endian
bytes from `normal-transition.cu` built with CUDA 13.5.1
`nvcc -std=c++17 -arch=sm_121a` and run on GB10. The capture SHA-256 is
`e9e41e5dbbcf1d15152d0252b452b2a009453ec609d26de6c74fa47c2c6e5eef`.

Four negative controls mutate the disposable relocated `cuda_fp8.h` and verify
that narrowing lane swap, widening lane swap, wrong saturation mode, and wrong
rounding mode (`cudaRoundNearest` -> `cudaRoundZero`) are each detected.

The signed-zero probe pairs both zero signs with the smallest positive midpoint
(`2^-17`) and with the next representable input above it. It checks both lane
orders, both saturation settings, and double, float, half, and BF16 inputs.
Nearest-even gives `0x0080` and `0x8000` with negative zero at the midpoint.
The positive-zero control gives `0x0000` in both orders. One source ULP above
the midpoint sets just the midpoint lane to `0x01`. The test checks the exact
effects of a float lane swap, clearing zero signs, and rounding toward zero.

Compile `zero-tie.cu` with CUDA 13.5.1 `nvcc -std=c++17 -arch=sm_121a` and run
on GB10 to regenerate `zero-tie-gb10.hex`. The unchanged CUDA 13.5.1 host
source produces the same 128 little-endian bytes. Their SHA-256 is
`9e9357f5ac1ef299e013578636c5adab057db1e45fe013d07c5700abbedf5e1e`.
