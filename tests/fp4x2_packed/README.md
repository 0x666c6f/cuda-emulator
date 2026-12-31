# Packed FP4 E2M1x2

Include `<cuda_fp4.h>` to use `__nv_fp4x2_e2m1`. One byte stores two E2M1
values: the low nibble is lane `x` and the high nibble is lane `y`.
The class has a default constructor, 4 explicit numeric constructors
(`__half2`, `__nv_bfloat162`, `float2`, `double2`) rounding to nearest even,
and 3 explicit conversion operators (`__half2`, `__nv_bfloat162`, `float2`).
`__CUDA_NO_FP4_CONVERSIONS__` disables all constructors and operators;
`__CUDA_NO_FP4_CONVERSION_OPERATORS__` disables only the conversion operators.

## CPU replay

```sh
cmake --build build --target fp4x2_packed
ctest --test-dir build -R '^fp4x2_packed$' --output-on-failure
```

The test compiles `types.cpp` under all three configurations, checks all
65,536 pair rows and all 256 packed encodings (`0x00..0xFF`) against
[gb10.json](gb10.json), and rejects 8 independent one-bit faults plus
7 swapped-lane controls (one per constructor and conversion operator).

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
