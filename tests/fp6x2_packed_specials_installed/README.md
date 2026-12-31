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

The separate signed-zero probe pairs the E3M2 midpoint `1.125` with negative
zero in both lane orders, then repeats the matrix with positive zero. It covers
double, float, half, and BF16 under all four rounding modes. Nearest-even
returns `0x0c20` and `0x200c` for negative zero, and `0x0c00` and `0x000c`
for positive zero. The lost-sign control changes only the negative-zero sign,
and the narrowing lane-swap control reverses only the float lanes.

Compile `zero-tie.cu` with CUDA 13.5.1 `nvcc -std=c++17 -arch=sm_121a` and run
the executable through the GPU queue on GB10 to regenerate `zero-tie-gb10.hex`.
The CUDA 13.5.1 host returns the same 128 bytes. The raw SHA-256 is
`e5be2d30fb9c2fb06780c49cb9a483b1e6d478b3c314deedf3cefda27921745a`.
