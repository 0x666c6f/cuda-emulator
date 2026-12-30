# Packed FP4 E2M1x4

Include `<cuda_fp4.h>` to use `__nv_fp4x4_e2m1`. Two bytes (`uint16_t`)
store four E2M1 values: nibbles 0..3 hold lanes `x`, `y`, `z`, `w`.
The class has a default constructor, 6 explicit numeric constructors
(`(__half2, __half2)`, `(__nv_bfloat162, __nv_bfloat162)`, `float4`,
`double4`, `double4_16a`, `double4_32a`) rounding to nearest even, and
1 explicit conversion operator (`float4`). `__CUDA_NO_FP4_CONVERSIONS__`
disables all constructors and operators; `__CUDA_NO_FP4_CONVERSION_OPERATORS__`
disables only the conversion operator.

## CPU replay

```sh
cmake --build build --target fp4x4_packed
ctest --test-dir build -R '^fp4x4_packed$' --output-on-failure
```

The test compiles `types.cpp` under both vector modes and all three guard
configurations, checks all 65,536 quad rows and all 65,536 16-bit stored
encodings (`0x0000..0xFFFF`) against [gb10.json](gb10.json), and rejects
8 independent one-bit faults plus 15 swapped-lane controls (byte-swap and
nibble-swap per constructor, plus xy/zw/pair swaps on `operator float4()`).

## GB10 reference

The CPU executable and the GB10 kernel share [packed.cu](packed.cu).
To reproduce the reference from this directory, compile with CUDA 13.5.79
and run the executable in a GB10 job, using the generated input as stdin:

```sh
nvcc -std=c++17 -arch=sm_121a -O3 packed.cu -o "$OUT/packed"
python3 -IB ../small_float/finite.py --generate > "$OUT/finite.in"
"$OUT/packed" < "$OUT/finite.in" > "$OUT/packed.gb10"
sha256sum "$OUT/finite.in" "$OUT/packed.gb10"
```
