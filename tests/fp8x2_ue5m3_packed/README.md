# Packed FP8 UE5M3x2

Include `<cuda_fp8.h>` to use `__nv_fp8x2_ue5m3`. Two bytes (`uint16_t`) store
two unsigned UE5M3 values: low byte holds lane `x`, high byte holds lane `y`.
All four constructors (`__half2`, `__nv_bfloat162`, `float2`, `double2`) use
`__NV_SATFINITE` and `cudaRoundNearest`; widening provides `operator __nv_bfloat162() const`,
`operator float2() const`, and `operator __half2() const`.
`__CUDA_NO_FP8_CONVERSIONS__` disables all constructors and operators;
`__CUDA_NO_FP8_CONVERSION_OPERATORS__` disables only conversion operators.
