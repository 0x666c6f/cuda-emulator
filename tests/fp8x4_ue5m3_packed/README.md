# Packed FP8 UE5M3x4

Include `<cuda_fp8.h>` to use `__nv_fp8x4_ue5m3`. Four bytes (`uint32_t`) store
four unsigned UE5M3 values: bytes 0 through 3 hold lanes `x`, `y`, `z`, and `w`.
All six constructors (`(__half2, __half2)`, `(__nv_bfloat162, __nv_bfloat162)`,
`float4`, `double4`, `double4_16a`, `double4_32a`) use `__NV_SATFINITE` and
`cudaRoundNearest`; widening provides `explicit operator float4() const`.
