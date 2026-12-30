# Relocated Packed E2M3x2 Free-Conversion Lane-Order, Halfway-Neighbor, and Saturation Boundaries

Verifies all six packed E2M3x2 free conversion functions in `cuda_fp6.h` from
a relocated `find_package(cuda_emulator CONFIG REQUIRED)` installation:

- `__nv_cvt_float2_to_fp6x2(..., __NV_E2M3, mode)`
- `__nv_cvt_double2_to_fp6x2(..., __NV_E2M3, mode)`
- `__nv_cvt_halfraw2_to_fp6x2(..., __NV_E2M3, mode)`
- `__nv_cvt_bfloat16raw2_to_fp6x2(..., __NV_E2M3, mode)`
- `__nv_cvt_fp6x2_to_halfraw2(..., __NV_E2M3)`
- `__nv_cvt_fp6x2_to_bf162raw(..., __NV_E2M3)`

Uses asymmetric lane pairs across all four `cudaRoundMode` values covering
E2M3's regime halfway midpoints (`0.0625`, `0.9375`, `1.0625`, `1.1875`,
`1.9375`, `2.125`, `3.875`, `4.25`, `7.25`), `±1 ULP` neighbors, the `7.5`
MAXNORM saturation boundary, and all 64 valid 6-bit widening codes paired
asymmetrically.

`golden.json` records a CPU-first toolkit host reference captured from local
CUDA 13.5.1 (13.5.79) host `cuda_fp6.h` (`evidence_kind: toolkit_host_reference`),
distinct from GB10 hardware captures.

The exact E2M3 subnormal-to-normal midpoint `0.9375` is paired with
`-0.9375` in both lane orders, for double, float, half, and BF16. With the
positive input in the low lane, nearest-even gives `0x2808`, toward zero
gives `0x2707`, upward gives `0x2708`, and downward gives `0x2807`.

The host digest includes those 32 packed words. They match the 64
little-endian bytes from `normal-transition.cu` built with CUDA 13.5.1
`nvcc -std=c++17 -arch=sm_121a` and run on GB10. The capture SHA-256 is
`963d23ffd409e29315e71752eec9816bd37ea9de2be49051b30c41d049e793c7`. Reversing directed rounding exchanges the upward and downward
results for both lane orders.

Four negative controls mutate the disposable relocated headers and verify that
narrowing lane swap, widening lane swap, swapped directed rounding modes
(`cudaRoundMinInf`/`cudaRoundPosInf`), and broken tie-to-even rounding are each
detected.
