# Relocated Installed-Consumer Check for `cuda_fp8.h` Classes

`fp8_classes_installed` installs `cuda-emulator` into a disposable prefix,
relocates it to a fresh directory, and verifies all 143 merged `cuda_fp8.h`
class declarations across 10 classes (`__nv_fp8_e4m3`, `__nv_fp8_e8m0`,
`__nv_fp8_ue5m3`, `__nv_fp8x2_e4m3`, `__nv_fp8x2_e8m0`, `__nv_fp8x2_ue5m3`,
`__nv_fp8x4_e4m3`, `__nv_fp8x4_e8m0`, `__nv_fp8x4_e5m2`, and
`__nv_fp8x4_ue5m3`):

- Exact CUDA 13.5 signatures in all 6 vector x guard modes (`-Wall -Wextra -Werror`).
- Standalone `find_package(cuda_emulator CONFIG REQUIRED)` consumer replaying
  retained GB10 goldens for scalar (`fp8_ue5m3_scalar`, including 33,554,432
  FP32 specials), packed 2-lane (`fp8x2_ue5m3_packed`), and packed 4-lane
  (`fp8x4_ue5m3_packed`) bit for bit.
- Negative controls on the disposable relocated installation rejecting 3
  wrong-signature mutations (`__nv_fp8_e4m3`, `__nv_fp8x2_e8m0`,
  `__nv_fp8x4_e5m2`) and 2 end-to-end swapped-lane mutations
  (`__nv_fp8x2_ue5m3`, `__nv_fp8x4_ue5m3`).
