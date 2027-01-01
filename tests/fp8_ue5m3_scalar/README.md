# Scalar FP8 UE5M3

Include `<cuda_fp8.h>` to use `__nv_fp8_ue5m3`. One unsigned byte stores an
UE5M3 value (5 exponent bits, 3 mantissa bits, no sign bit, no infinity,
`0x00` = `+0.0`, `0xFE` = `114688.0`, `0xFF` = NaN). The class has a default
constructor, 12 explicit constructors (`__half`, `__nv_bfloat16`, `float`,
`double`, signed and unsigned `short`, `int`, `long`, `long long`) with
`__NV_SATFINITE` and `cudaRoundNearest`, and 16 explicit `const` conversion
operators. `__CUDA_NO_FP8_CONVERSIONS__` disables all constructors and
operators; `__CUDA_NO_FP8_CONVERSION_OPERATORS__` disables only conversion
operators.

`fp8_ue5m3_scalar_installed` builds an external consumer against a relocated
CMake package in Debug or Release. It replays the retained GB10 constructor
and cast corpus with both `-fsigned-char` and `-funsigned-char`, explicitly
checking the plain `char` result for all 256 storage codes in both modes.
The same package replays the FP32 specials. Two mutations to the installed
scalar class must produce a replay mismatch: rounding the float constructor
toward zero and forcing the signed cast when plain `char` is unsigned.
