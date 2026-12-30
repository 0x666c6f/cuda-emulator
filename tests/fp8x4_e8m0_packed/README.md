# Packed FP8 E8M0x4

Include `<cuda_fp8.h>` to use `__nv_fp8x4_e8m0`. Four bytes (`uint32_t`)
store four unsigned exponent-only E8M0 scale factors: bytes 0 through 3 hold
lanes `x`, `y`, `z`, and `w`. The class has a default constructor, 6 explicit
numeric constructors (`(__half2, __half2)`, `(__nv_bfloat162, __nv_bfloat162)`,
`float4`, `double4`, `double4_16a`, `double4_32a`) using `__NV_SATFINITE`
with `cudaRoundPosInf`, and 1 explicit conversion operator
(`operator float4() const`, flowing BF16 -> float).
`__CUDA_NO_FP8_CONVERSIONS__` disables all constructors and operators;
`__CUDA_NO_FP8_CONVERSION_OPERATORS__` disables only `operator float4() const`.

## CPU replay

```sh
cmake --build build --target fp8x4_e8m0_packed
ctest --test-dir build -R '^fp8x4_e8m0_packed$' --output-on-failure
```

The test compiles `types.cpp` under all six vector/guard configurations,
checks all 65,536 4-lane quad rows and 65,536 32-bit packed encodings
(sweeping all 65,536 `(x,y)` and `(z,w)` pairs) against
[gb10.json](gb10.json), and rejects 8 independent one-bit faults
plus 15 swapped-lane controls.

## GB10 reference

The CPU executable and the GB10 kernel share [packed.cu](packed.cu).
To reproduce the reference from this directory, compile with CUDA 13.5.79
and run the executable in a GB10 job, using the generated input as stdin:

```sh
nvcc -std=c++17 -arch=sm_121a -O3 packed.cu -o "$OUT/packed"
python3 -IB ../small_float/narrow.py --generate > "$OUT/narrow.in"
"$OUT/packed" < "$OUT/narrow.in" > "$OUT/packed.gb10"
sha256sum "$OUT/narrow.in" "$OUT/packed.gb10"
```
