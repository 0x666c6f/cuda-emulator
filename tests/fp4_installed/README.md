# Relocated Installed-Consumer Check for `cuda_fp4.h` Classes

Installs `cuda-emulator` into a disposable prefix, relocates the installation
to a fresh directory, and verifies all 37 merged `cuda_fp4.h` class
declarations (`__nv_fp4_e2m1` 29 + `__nv_fp4x4_e2m1` 8) from an external
CMake consumer using `find_package(cuda_emulator CONFIG REQUIRED)`.

- Compiles `types.cpp` in all 6 vector/guard configurations with
  `-Wall -Wextra -Werror`.
- Replays both scalar `__nv_fp4_e2m1` (`tests/fp4_scalar/gb10.json`) and
  packed 4-lane `__nv_fp4x4_e2m1` (`tests/fp4x4_packed/gb10.json`) bit for bit.
- Rejects two wrong-signature controls and one end-to-end swapped-lane control
  on the disposable relocated installation.
