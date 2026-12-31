# Non-Mipmapped 3D Low-X Trap Replay (GB10 Job 933)

Standalone installed-consumer fixture (`surface_3d_trap_x_low_installed`) replaying GB10 job 933 for the non-mipmapped `cudaSurfaceType3D` aligned negative-X (`x = -4` B, `y = 1`, `z = 1` strictly in bounds on `3x2x3` `uint32_t`) `cudaBoundaryModeTrap` coverage gap.

## What Is Verified

1. **All 18 baseline words + both guard regions:** Writes and reads 18 `uint32_t` cells (72 bytes, `SHA-256 03f01635d384801268db115585a5cd28c837919d2f5509b7a799427ef393945f`, including first legal `x = 0` B) via pointer-out `surf3Dread` and value-return `surf3Dread<uint32_t>`, matching GB10 job 933 with intact 16-byte prefix (`0xC7`) and suffix (`0x7C`) guard regions.
2. **All 6 isolated aligned negative-X (`x = -4` B, `y = 1`, `z = 1` in bounds) Trap cases:** `trap_write_explicit`, `trap_read_ptr_explicit`, `trap_read_val_explicit`, `trap_write_default`, `trap_read_ptr_default`, and `trap_read_val_default` each run in an independent process and abort with `SIGABRT` + `cuda_emu: surface boundary trap` (matching GB10 job 933 `cudaErrorIllegalAddress (700)`).
3. **Guard & clean controls:**
   - `corrupt_prefix_guard`: flips 1 bit in `prefix[15]`; caught with exit code `4`.
   - `wrong_boundary_clamp_write`, `wrong_boundary_zero_read`, and `wrong_axis_first_legal_x`: exit `0`, match GB10 job 933 non-trapping outputs (`Clamp` and wrong-axis `x = 0` B mutate `(0, 1, 1)` to `beef0456`; `Zero` returns `00000000`), keep guards intact, and are rejected by the Trap expectation.

## Replay

```sh
ctest --test-dir <build-dir> -R '^surface_3d_trap_x_low_installed$' --output-on-failure
```
