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

The opposite-sign probe pairs `+0.21875` and `-0.21875`, the midpoints
between the largest subnormal and the smallest normal E3M2 values. It reverses
the lanes and tests double, float, half, and BF16 under all four rounding modes.
With the positive input in the low lane, nearest-even produces `0x2404`,
toward zero produces `0x2303`, upward produces `0x2304`, and downward
produces `0x2403`. The wrong-mode control exchanges only the upward and
downward blocks of the capture.

Compile `opposite-ties.cu` with CUDA 13.5.1 `nvcc -std=c++17 -arch=sm_121a` and
run on GB10 to regenerate `opposite-ties-gb10.hex`. The CUDA host produced
the same 64 little-endian bytes. Their SHA-256 is `379133c9b1656f91d64ee287b58afb4251c184f4635f09f8ada3c0b35ec73d89`.
