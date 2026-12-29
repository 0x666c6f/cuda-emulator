# Relocated Cross-TU Exchange Check for Merged Packed FP4, FP6, and FP8 Types

`small_float_cross_tu_installed` installs `cuda-emulator` into a disposable
prefix, relocates it to a fresh directory, and builds a standalone two-TU
consumer via `find_package(cuda_emulator CONFIG REQUIRED)`:

- `tu_pack.cpp` includes `<cuda_fp4.h>`, `<cuda_fp6.h>`, `<cuda_fp8.h>` and
  packs all 11 merged packed classes (`__nv_fp4x4_e2m1`, `__nv_fp6x2_e2m3`,
  `__nv_fp6x4_{e3m2,e2m3}`, `__nv_fp8x2_{e4m3,e8m0,ue5m3}`, and
  `__nv_fp8x4_{e4m3,e8m0,e5m2,ue5m3}`).
- `tu_unpack.cpp` includes `<cuda_fp8.h>`, `<cuda_fp6.h>`, `<cuda_fp4.h>` in
  reverse order, receives all 11 packed values across the ABI boundary, and
  checks both raw storage bits and widened `float2`/`float4` lanes against the
  CUDA 13.5.79 golden (`golden.json`) in Debug and Release (default and
  `CUDA_EMU_ENABLE_VECTORS`).
- Negative controls on the disposable relocated installation reject both a
  constructor lane swap (`__nv_fp6x4_e3m2(float4)`) and a widening lane swap
  (`__nv_fp8x4_e5m2::operator float4() const`).
