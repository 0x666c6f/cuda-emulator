# Non-Mipmapped 3D High-X Trap Replay (GB10 Job 948)

Standalone installed-consumer fixture (`surface_3d_trap_x_high_installed`) replaying GB10 job 948 for the non-mipmapped `cudaSurfaceType3D` aligned high-X (`x = 12` B, one past `width * sizeof(uint32_t)`, `y = 0`, `z = 2` strictly in bounds on `3x2x3` `uint32_t`) `cudaBoundaryModeTrap` coverage gap.

## What Is Verified

1. **All 18 baseline words + both guard regions:** Writes and reads 18 `uint32_t` cells (72 bytes, `SHA-256 bdcc4dacfb84a4f49e79db9622dcea66c170bff7b8f2f5f4046b1090a2bd127b`, including last legal `x = 8` B) via pointer-out `surf3Dread` and value-return `surf3Dread<uint32_t>`, matching GB10 job 948 with intact 16-byte prefix (`0xD6`) and suffix (`0x6D`) guard regions.
2. **All 6 isolated aligned high-X (`x = 12` B, `y = 0`, `z = 2` in bounds) Trap cases:** `trap_write_explicit`, `trap_read_ptr_explicit`, `trap_read_val_explicit`, `trap_write_default`, `trap_read_ptr_default`, and `trap_read_val_default` each run in an independent process and abort with `SIGABRT` + `cuda_emu: surface boundary trap` (matching GB10 job 948 `cudaErrorIllegalAddress (700)`).
3. **Guard & clean controls:**
   - `corrupt_suffix_guard`: flips 1 bit in `suffix[0]`; caught with exit code `4`.
   - `wrong_boundary_clamp_write`, `wrong_boundary_zero_read`, and `wrong_axis_last_legal_x`: exit `0`, match GB10 job 948 non-trapping outputs (`Clamp` and wrong-axis `x = 8` B mutate `(2, 0, 2)` to `d00d0789`; `Zero` returns `00000000`), keep guards intact, and are rejected by the Trap expectation.

## Replay

```sh
ctest --test-dir <build-dir> -R '^surface_3d_trap_x_high_installed$' --output-on-failure
```
