# Packed FP6 E2M3x2

Include `<cuda_fp6.h>` to use `__nv_fp6x2_e2m3`. Two bytes (`uint16_t`)
store two E2M3 values: the low byte holds lane `x` (bits 0..5) and the
high byte holds lane `y` (bits 8..13). The class has a default constructor,
4 explicit numeric constructors (`__half2`, `__nv_bfloat162`, `float2`,
`double2`) rounding to nearest even, and 3 explicit conversion operators
(`__half2`, `__nv_bfloat162`, `float2`). `__CUDA_NO_FP6_CONVERSIONS__`
disables all constructors and operators; `__CUDA_NO_FP6_CONVERSION_OPERATORS__`
disables only the conversion operators.

## CPU replay

```sh
cmake --build build --target fp6x2_e2m3_packed
ctest --test-dir build -R '^fp6x2_e2m3_packed$' --output-on-failure
```

The test compiles `types.cpp` under all three guard configurations, checks
all 65,536 pair rows and all 65,536 16-bit packed words (covering all
4,096 valid canonical lane pairs plus all 61,440 high-bit combinations)
against [gb10.json](gb10.json), and rejects 8 independent one-bit faults
plus 7 swapped-lane controls.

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
