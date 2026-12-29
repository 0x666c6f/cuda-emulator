# Packed FP6 E3M2x4 and E2M3x4

Include `<cuda_fp6.h>` to use `__nv_fp6x4_e3m2` and `__nv_fp6x4_e2m3`. Four
bytes (`uint32_t`) store four 6-bit FP6 values: bytes 0 through 3 hold lanes
`x`, `y`, `z`, and `w` (bits 0..5 per byte). Each class has a default
constructor, 6 explicit numeric constructors (`(__half2, __half2)`,
`(__nv_bfloat162, __nv_bfloat162)`, `float4`, `double4`, `double4_16a`,
`double4_32a`) with finite saturation and `cudaRoundNearest`, and 1 explicit
conversion operator (`operator float4() const`).
`__CUDA_NO_FP6_CONVERSIONS__` disables all constructors and operators;
`__CUDA_NO_FP6_CONVERSION_OPERATORS__` disables only `operator float4() const`.

## CPU replay

```sh
cmake --build build --target fp6x4_packed
ctest --test-dir build -R '^fp6x4_packed$' --output-on-failure
```

The test compiles `types.cpp` under all six vector/guard configurations,
checks both formats across all 65,536 4-lane quad rows and 65,536 32-bit
packed encodings (sweeping all 65,536 `(x,y)` and `(z,w)` pairs, including all
4,096 canonical lane pairs and high-bit combinations `0x40..0xFF`) against
[gb10.json](gb10.json), and rejects 16 independent one-bit faults plus 30
swapped-lane controls.
