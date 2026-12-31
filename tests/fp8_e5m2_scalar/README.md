# Scalar FP8 E5M2

Include `<cuda_fp8.h>` to use `__nv_fp8_e5m2`. All eight bits are active
(1 sign bit, 5 exponent bits with bias 15, 2 mantissa bits, max finite
magnitude `57344.0` at `0x7B`/`0xFB`, `±inf` at `0x7C`/`0xFC`, and six
NaN payloads at `0x7D..0x7F` and `0xFD..0xFF`). Numeric constructors round
to nearest even with `__NV_SATFINITE` saturation (`±inf` and out-of-range
finite values saturate to `±57344.0`).

Conversion operators widen to `__half`, `__nv_bfloat16`, `float`, and
`double`. Both zero codes (`0x00`, `0x80`) convert to `false`; all other
codes including `±inf` and NaNs convert to `true`. Integer conversions
truncate toward zero, clamp out-of-range finite and infinite inputs to the
target integer range, and map NaNs (`0x7D..0x7F`, `0xFD..0xFF`) to `0` for
8/16/32-bit integers and `0x8000000000000000` for 64-bit integers.

The class has a default constructor, 12 explicit numeric constructors and
16 explicit conversion operators. `__CUDA_NO_FP8_CONVERSIONS__` disables
both numeric directions. `__CUDA_NO_FP8_CONVERSION_OPERATORS__` disables
only conversions out of FP8. E4M3, E8M0, UE5M3, and packed FP8 classes are
separate.

## CPU replay

```sh
cmake --build build --target fp8_e5m2_scalar fp8_e5m2_scalar_specials
ctest --test-dir build -R '^fp8_e5m2_scalar$' --output-on-failure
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
python3 -IB ../small_float/narrow.py --generate > "$OUT/narrow.in"
"$OUT/scalar" < "$OUT/narrow.in" > "$OUT/scalar.gb10"
sha256sum "$OUT/narrow.in" "$OUT/scalar.gb10"
```

[gb10.json](gb10.json) records the GB10 `sm_121a` digests for `scalar.cu`
(65,536 constructor rows across 12 constructors and all 256 payloads
across 16 conversion operators) and the 33,554,432 FP32 special-value run
table from `../small_float/specials.cu`.
