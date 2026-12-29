# Scalar FP8 E8M0

Include `<cuda_fp8.h>` to use `__nv_fp8_e8m0`. One byte (`uint8_t`) stores
an unsigned exponent-only E8M0 scale factor: codes `0..254` represent
`2^-127..2^127` and `0xFF` is NaN. The class has a default constructor,
12 explicit numeric constructors (`__half`, `__nv_bfloat16`, `float`,
`double`, and signed/unsigned `short`, `int`, `long`, `long long`) using
`__NV_SATFINITE` with `cudaRoundPosInf`, and 16 explicit conversion
operators (`float`, `__nv_bfloat16`, `double`, `__half`, `bool` which always
returns `true`, and signed/unsigned/plain `char`, `short`, `int`, `long`,
`long long`). `__CUDA_NO_FP8_CONVERSIONS__` disables all constructors and
operators; `__CUDA_NO_FP8_CONVERSION_OPERATORS__` disables only the
conversion operators.

## CPU replay

```sh
cmake --build build --target fp8_e8m0_scalar fp8_e8m0_scalar_specials
ctest --test-dir build -R '^fp8_e8m0_scalar$' --output-on-failure
```

The test compiles `types.cpp` under all three guard configurations, checks
all 65,536 constructor rows and all 256 encoded bytes (`0x00..0xFF`) against
the GB10 digest in [gb10.json](gb10.json), and rejects 29 one-bit faults plus
6 wrong-rounding controls. It also checks all `2^25` FP32
subnormals/zeros/infinities/NaNs against runs recorded from the CUDA 13.5.79
host headers. That class-level sweep was not captured on GB10; the free
`__nv_cvt_float_to_e8m0` it calls is held to GB10 over the same inputs by
`small_specials`.

## GB10 reference

The CPU executable and the GB10 kernel share [scalar.cu](scalar.cu).
To reproduce the GB10 reference from this directory, compile with CUDA 13.5.79
and run the executable in a GB10 job, using the generated input as stdin:

```sh
nvcc -std=c++17 -arch=sm_121a -O3 scalar.cu -o "$OUT/scalar"
python3 -IB ../small_float/narrow.py --generate > "$OUT/narrow.in"
"$OUT/scalar" < "$OUT/narrow.in" > "$OUT/scalar.gb10"
sha256sum "$OUT/narrow.in" "$OUT/scalar.gb10"
```
