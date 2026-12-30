# Relocated Scalar By-Value Cross-TU ABI Check

`small_float_scalar_abi_installed` installs `cuda-emulator` into a disposable
prefix, relocates it to a fresh directory, and builds a standalone two-TU
consumer via `find_package(cuda_emulator CONFIG REQUIRED)`:

- `tu_scalar_make.cpp` (`fp4 -> fp6 -> fp8`) constructs and echoes all 5 merged
  scalar classes (`__nv_fp4_e2m1`, `__nv_fp6_e3m2`, `__nv_fp8_e4m3`,
  `__nv_fp8_e8m0`, and `__nv_fp8_ue5m3`) by value across the ABI boundary.
- `tu_scalar_check.cpp` (`fp8 -> fp6 -> fp4`) receives each scalar by value,
  round-trips it back through the producer TU, and verifies raw storage bytes
  plus `float`, `bool`, and `int` conversions against the CUDA 13.5.79 golden
  (`golden.json`) in Debug and Release (default and `CUDA_EMU_ENABLE_VECTORS`).
- Rejects 2 end-to-end injected wrong-value controls on the disposable
  relocated installation (`cudaRoundNearest` -> `cudaRoundZero` in
  `__nv_fp6_e3m2(float)` and `operator bool()` returning `__x != 0u` in
  `__nv_fp8_e8m0`).
