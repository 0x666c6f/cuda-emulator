# Relocated Packed FP4x2 Lane-Order, Signed-Zero, and Special-Value Conversions

Verifies all six packed `fp4x2` free conversion functions in `cuda_fp4.h` from
a relocated `find_package(cuda_emulator CONFIG REQUIRED)` installation:

- `__nv_cvt_float2_to_fp4x2`
- `__nv_cvt_double2_to_fp4x2`
- `__nv_cvt_halfraw2_to_fp4x2`
- `__nv_cvt_bfloat16raw2_to_fp4x2`
- `__nv_cvt_fp4x2_to_halfraw2`
- `__nv_cvt_fp4x2_to_bf162raw`

Uses asymmetric lane pairs across all four `cudaRoundMode` values, signed
zeros, underflowing subnormals, tie boundaries, saturation boundaries,
infinities, signed qNaN/sNaN payloads (mapped to positive `MAXNORM` `0x7`),
and exhaustive widening across all 256 possible packed FP4x2 bytes, comparing
word-for-word against CUDA 13.5.1 (13.5.79) via `golden.json`.

Four negative controls mutate the disposable relocated headers and verify that
narrowing lane swap, widening lane swap, wrong NaN representation, and lost
zero sign are each detected.

The separate signed-zero probe pairs the exact `0.75` midpoint with negative
zero in both lane orders, then repeats the matrix with positive zero. It covers
double, float, half, and BF16 under all four rounding modes. Nearest-even
returns `0x28` and `0x82` for negative zero, and `0x20` and `0x02` for positive
zero. The lost-sign control changes only the negative-zero nibble, and the
narrowing lane-swap control reverses only the float nibbles.

Compile `zero-tie.cu` with CUDA 13.5.1 `nvcc -std=c++17 -arch=sm_121a` and run
the executable through the GPU queue on GB10 to regenerate `zero-tie-gb10.hex`.
The CUDA 13.5.1 host returns the same 64 bytes. The raw SHA-256 is
`54a75a2849cba7d1a379fa5c151db40343274201078aae0e972cbd9d65f80271`.
