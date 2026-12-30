# Scalar FP6 E3M2

Include `<cuda_fp6.h>` to use `__nv_fp6_e3m2`. Its low six bits encode
signed magnitudes from `0` to `28.0` (1 sign bit, 3 exponent bits with
bias 3, 2 mantissa bits, no Inf/NaN). Numeric constructors round to
nearest even and saturate out-of-range values to `±28.0` (`0x1F`/`0x3F`),
mapping all NaNs to `+28.0` (`0x1F`). Integer conversions truncate toward
zero and clamp negative inputs to zero for unsigned targets. Both zero
codes (`0x00` and `0x20`) convert to `false`. Plain `char` follows the
target's signedness.

The class has a default constructor, 12 explicit numeric constructors and
16 explicit conversion operators. `__CUDA_NO_FP6_CONVERSIONS__` disables
both numeric directions. `__CUDA_NO_FP6_CONVERSION_OPERATORS__` disables
only conversions out of FP6. Scalar E2M3 and packed FP6 classes are
separate.

## CPU replay

```sh
cmake --build build --target fp6_e3m2_scalar fp6_e3m2_scalar_specials
ctest --test-dir build -R '^fp6_e3m2_scalar$' --output-on-failure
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
(65,536 constructor rows across 12 constructors and all 64 canonical codes
across 16 conversion operators) and the 33,554,432 FP32 special-value run
table from `../small_float/specials.cu`.
