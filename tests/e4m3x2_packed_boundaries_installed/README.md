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

The exact E4M3 subnormal-to-normal midpoint `15 * 2^-10` is paired
with its negative in both lane orders for double, float, half, and BF16.
The API uses nearest-even for both saturation settings. The packed words
are `0x8808` with the positive input first and `0x0888` with it second.
The deliberate round-toward-zero fault gives `0x8707` and `0x0787`.

The host digest includes those 16 words. They match the 32 little-endian
bytes from `normal-transition.cu` built with CUDA 13.5.1
`nvcc -std=c++17 -arch=sm_121a` and run on GB10. The capture SHA-256 is
`cbb23bdd530404a9c94ff6544b553faee9b2e7612ca04d5d2452316ee2f56c4e`.

Four negative controls mutate the disposable relocated `cuda_fp8.h` and verify
that narrowing lane swap, widening lane swap, wrong saturation mode, and wrong
rounding mode (`cudaRoundNearest` -> `cudaRoundZero`) are each detected.

The signed-zero probe pairs both zero signs with the smallest positive midpoint
(`2^-10`) and with the next representable input above it. It checks both lane
orders, both saturation settings, and double, float, half, and BF16 inputs.
Nearest-even gives `0x0080` and `0x8000` with negative zero at the midpoint.
The positive-zero control gives `0x0000` in both orders. One source ULP above
the midpoint sets just the midpoint lane to `0x01`. The test checks the exact
effects of a float lane swap, clearing zero signs, and rounding toward zero.

Compile `zero-tie.cu` with CUDA 13.5.1 `nvcc -std=c++17 -arch=sm_121a` and run
on GB10 to regenerate `zero-tie-gb10.hex`. The unchanged CUDA 13.5.1 host
source produces the same 128 little-endian bytes. Their SHA-256 is
`9e9357f5ac1ef299e013578636c5adab057db1e45fe013d07c5700abbedf5e1e`.
