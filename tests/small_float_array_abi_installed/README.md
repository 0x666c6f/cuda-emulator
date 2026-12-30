# Relocated Packed Array-Stride & Byte-Copy ABI Check

`small_float_array_abi_installed` installs `cuda-emulator` into a disposable
prefix, relocates it to a fresh directory, and builds a standalone consumer via
`find_package(cuda_emulator CONFIG REQUIRED)`:

- Verifies C-array stride (`&arr[1] - &arr[0] == sizeof(T)`), `std::array<T, 4>`
  size, `alignof(T)`, struct-member `offsetof`, and `memcpy` byte-copy
  preservation + widening across all 11 merged packed FP4, FP6, and FP8 classes
  (`__nv_fp4x4_e2m1`, `__nv_fp6x2_e2m3`, `__nv_fp6x4_{e3m2,e2m3}`,
  `__nv_fp8x2_{e4m3,e8m0,ue5m3}`, and `__nv_fp8x4_{e4m3,e8m0,e5m2,ue5m3}`).
- Matches the CUDA 13.5.79 golden (`golden.json`) bit for bit in Debug and
  Release (both default and `CUDA_EMU_ENABLE_VECTORS` modes).
- Rejects both a wrong-stride/alignment fault (`alignas(4)` -> `alignas(8)` on
  `__nv_fp6x4_e3m2`) and a lane-mutation fault (`f.x <-> f.y` in
  `__nv_fp8x4_e4m3(float4)`) on the disposable relocated installation.
