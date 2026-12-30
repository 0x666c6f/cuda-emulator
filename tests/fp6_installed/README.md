# Relocated Installed-Consumer Check for `cuda_fp6.h` Classes

`fp6_classes_installed` installs `cuda-emulator` into a disposable prefix,
relocates it to a fresh directory, and verifies all 53 merged `cuda_fp6.h`
class declarations (`__nv_fp6_e3m2` 29, `__nv_fp6x2_e2m3` 8, `__nv_fp6x4_e3m2` 8,
and `__nv_fp6x4_e2m3` 8):

- Exact CUDA 13.5 signatures in all 6 vector x guard modes (`-Wall -Wextra -Werror`).
- Standalone `find_package(cuda_emulator CONFIG REQUIRED)` consumer replaying
  the retained GB10 goldens (`fp6_e3m2_scalar`, `fp6x2_e2m3_packed`, and
  `fp6x4_packed`, plus 33,554,432 FP32 specials) bit for bit.
- Negative controls on the disposable relocated installation rejecting 3
  wrong-signature mutations and 2 end-to-end swapped-lane mutations.
