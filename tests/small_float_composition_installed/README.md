# Relocated Mixed FP4, FP6, and FP8 Header Include-Order Composition Check

`small_float_composition_installed` installs `cuda-emulator` into a disposable
prefix, relocates it to a fresh directory, and verifies all 16 merged
small-float classes across `cuda_fp4.h`, `cuda_fp6.h`, and `cuda_fp8.h`
(233 merged declarations) when included individually and in both mixed orders:

- Mode 0: `<cuda_fp4.h>` alone (`__nv_fp4_e2m1`, `__nv_fp4x4_e2m1`)
- Mode 1: `<cuda_fp6.h>` alone (`__nv_fp6_e3m2`, `__nv_fp6x2_e2m3`,
  `__nv_fp6x4_e3m2`, `__nv_fp6x4_e2m3`)
- Mode 2: `<cuda_fp8.h>` alone (all 10 merged FP8 classes)
- Mode 3: `<cuda_fp4.h>` -> `<cuda_fp6.h>` -> `<cuda_fp8.h>`
- Mode 4: `<cuda_fp8.h>` -> `<cuda_fp6.h>` -> `<cuda_fp4.h>`

All 5 modes match CUDA 13.5.79 type layouts and bit-exact conversion outputs
(`golden.json`) in Debug and Release, and negative controls on the disposable
relocated installation reject both a definition/layout fault (`alignas(4)` ->
`alignas(8)` on `__nv_fp6x4_e3m2`) and a lane-layout fault (`f.x <-> f.y` in
`__nv_fp4x4_e2m1(float4)`).
