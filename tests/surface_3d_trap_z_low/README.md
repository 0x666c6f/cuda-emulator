# Non-Mipmapped 3D Low-Z Trap Replay (GB10 Job 882)

Standalone installed-consumer fixture (`surface_3d_trap_z_low_installed`) replaying GB10 job 882 for the non-mipmapped `cudaSurfaceType3D` negative-Z (`z = -1`, `x = 8` B / col 2, `y = 0` strictly in bounds on `3x2x3` `uint32_t`) `cudaBoundaryModeTrap` coverage gap.

## What Is Verified

1. **All 18 baseline words + both guard regions:** Writes and reads 18 `uint32_t` cells (72 bytes, `SHA-256 cbe0721279d593f336f9fd15f935e97afef8fabd9892acba6f0e2d8b95a6f070`, including first legal `z = 0`) via pointer-out `surf3Dread` and value-return `surf3Dread<uint32_t>`, matching GB10 job 882 with intact 16-byte prefix (`0xF6`) and suffix (`0x6F`) guard regions.
2. **All 6 isolated negative-Z (`z = -1`, `x = 8`, `y = 0` in bounds) Trap cases:** `trap_write_explicit`, `trap_read_ptr_explicit`, `trap_read_val_explicit`, `trap_write_default`, `trap_read_ptr_default`, and `trap_read_val_default` each run in an independent process and abort with `SIGABRT` + `cuda_emu: surface boundary trap` (matching GB10 job 882 `cudaErrorIllegalAddress (700)`).
3. **Guard & clean controls:**
   - `corrupt_prefix_guard`: flips 1 bit in `prefix[15]` right before slice `z = 0`; caught with exit code `4`.
   - `wrong_boundary_clamp_write`, `wrong_boundary_zero_read`, and `wrong_axis_first_legal_z`: exit `0`, match GB10 job 882 non-trapping outputs (`Clamp` and wrong-axis `z = 0` mutate `(2, 0, 0)` to `feedface`; `Zero` returns `00000000`), keep guards intact, and are rejected by the Trap expectation.

## Replay

```sh
ctest --test-dir <build-dir> -R '^surface_3d_trap_z_low_installed$' --output-on-failure
```
