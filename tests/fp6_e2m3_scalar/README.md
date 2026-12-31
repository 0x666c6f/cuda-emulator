# Scalar FP6 E2M3

Include `<cuda_fp6.h>` to use `__nv_fp6_e2m3`. Its low six bits encode
signed magnitudes from `0` to `7.5` (1 sign bit, 2 exponent bits with
bias 1, 3 mantissa bits, no Inf/NaN). Numeric constructors round to
nearest even and saturate out-of-range values to `±7.5` (`0x1F`/`0x3F`),
mapping all NaNs to `+7.5` (`0x1F`). Integer conversions truncate toward
zero and clamp negative inputs to zero for unsigned targets. Both zero
codes (`0x00` and `0x20`) convert to `false`. Plain `char` follows the
target's signedness. Unused high bits (`0x40..0xFF`) are ignored on
conversion out of FP6, matching GB10 hardware.

The class has a default constructor, 12 explicit numeric constructors and
16 explicit conversion operators. `__CUDA_NO_FP6_CONVERSIONS__` disables
both numeric directions. `__CUDA_NO_FP6_CONVERSION_OPERATORS__` disables
only conversions out of FP6. Scalar E3M2, packed FP6, and FP8 classes are
separate.

## CPU replay

Build with testing enabled. From the repository root run:

```sh
cmake --build build --target fp6_e2m3_scalar fp6_e2m3_scalar_specials
ctest --test-dir build -R '^fp6_e2m3_scalar$' --output-on-failure
```

The test compiles `types.cpp` under all three configurations, checks the
input and output digests against [gb10.json](gb10.json), and rejects 29
independent one-bit errors.

## GB10 reference

The CPU executable and the GB10 kernel share [scalar.cu](scalar.cu).
To reproduce the reference from this directory, compile with CUDA 13.5.79
and run the executable in a GB10 job, using the generated input as stdin:

```sh
nvcc -std=c++17 -arch=sm_121a -O3 scalar.cu -o "$OUT/scalar"
python3 -IB ../small_float/finite.py --generate > "$OUT/finite.in"
"$OUT/scalar" < "$OUT/finite.in" > "$OUT/scalar.gb10"
sha256sum "$OUT/finite.in" "$OUT/scalar.gb10"
```

[gb10.json](gb10.json) records the GB10 `sm_121a` digests for `scalar.cu`
(65,536 constructor rows across 12 constructors and 64 canonical codes
across 16 conversion operators), the 256-byte high-bit probe (`0x00..0xFF`),
and the 33,554,432 FP32 special-value run table from `../small_float/specials.cu`.
