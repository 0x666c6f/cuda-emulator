# Scalar FP4 E2M1

Include `<cuda_fp4.h>` to use `__nv_fp4_e2m1`. Its low four bits encode
signed magnitudes 0, 0.5, 1, 1.5, 2, 3, 4 and 6. Numeric constructors round
to nearest even. Integer conversions truncate toward zero and clamp
negative inputs to zero for unsigned targets. Both zero codes convert to
false. Plain `char` follows the target's signedness.

The class has a default constructor, 12 explicit numeric constructors and
16 explicit conversion operators. `__CUDA_NO_FP4_CONVERSIONS__` disables
both numeric directions. `__CUDA_NO_FP4_CONVERSION_OPERATORS__` disables
only conversions out of FP4. Packed FP4 and FP6/FP8 classes are separate.

## CPU replay

Build with testing enabled. From the repository root run

```sh
cmake --build build --target fp4_scalar fp4_scalar_specials
ctest --test-dir build -R '^fp4_scalar$' --output-on-failure
```

The test compiles `types.cpp` under all three configurations, checks the
input and output digests and rejects 29 independent one-bit errors.
To check the same declarations against CUDA 13.5, compile `types.cpp`
with `g++ -std=c++17 -fsyntax-only -I"$CUDA/include"` in each configuration.

## GB10 reference

The CPU executable and the GB10 kernel share [scalar.cu](scalar.cu).
To reproduce the reference from this directory, compile with CUDA 13.5.79
and run the executable in a GB10 job, using the generated input as stdin.

```sh
nvcc -std=c++17 -arch=sm_121a -O3 scalar.cu -o "$OUT/scalar"
python3 -IB ../small_float/finite.py --generate > "$OUT/finite.in"
"$OUT/scalar" < "$OUT/finite.in" > "$OUT/scalar.gb10"
sha256sum "$OUT/finite.in" "$OUT/scalar.gb10"
```

The 65,536 inputs include every half and BF16 code. For each of half,
BF16, float and double, both signs of all seven midpoints and each
immediately adjacent pair are present, giving 168 boundary cases.
Integer inputs cover all 16-bit values and the extrema of wider types.

[gb10.json](gb10.json) records the digests. Each constructor row contains
12 bytes in probe order. Then each of the 16 FP4 codes has 18 little-endian
64-bit words for value initialization, 16 conversion results and the
signedness of plain char. The capture machine uses unsigned char by
default. On signed-char targets the test first requires plain char to
match signed char, then maps just the last two words to the capture ABI.

For the 33,554,432 FP32 zero, subnormal, infinity and NaN patterns, the
test reuses the [raw GB10 reference](../small_float/README.md).
`fp32_runs` lists the index and code each time the low byte of the first
word changes in the output of `../small_float/specials.cu`. The final
entry is the total count. The CPU sweep calls the class constructor for
each pattern and compares all transitions and the count.
