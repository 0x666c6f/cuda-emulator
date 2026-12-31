# Non-Mipmapped 3D High-Y Trap Replay (GB10 Job 919)

Standalone installed-consumer fixture (`surface_3d_trap_y_high_installed`) replaying GB10 job 919 for the non-mipmapped `cudaSurfaceType3D` high-Y (`y = height = 2`, `x = 8` B / col 2, `z = 1` strictly in bounds on `3x2x3` `uint32_t`) `cudaBoundaryModeTrap` coverage gap.

## What Is Verified

1. **All 18 baseline words + both guard regions:** Writes and reads 18 `uint32_t` cells (72 bytes, `SHA-256 b4402b6e042603354ca7ae790ff328d87c0d8a1db36a2abec8ec0f9bdab6b264`, including last legal `y = 1`) via pointer-out `surf3Dread` and value-return `surf3Dread<uint32_t>`, matching GB10 job 919 with intact 16-byte prefix (`0xB8`) and suffix (`0x8B`) guard regions.
2. **All 6 isolated high-Y (`y = 2`, `x = 8`, `z = 1` in bounds) Trap cases:** `trap_write_explicit`, `trap_read_ptr_explicit`, `trap_read_val_explicit`, `trap_write_default`, `trap_read_ptr_default`, and `trap_read_val_default` each run in an independent process and abort with `SIGABRT` + `cuda_emu: surface boundary trap` (matching GB10 job 919 `cudaErrorIllegalAddress (700)`).
3. **Guard & clean controls:**
   - `corrupt_suffix_guard`: flips 1 bit in `suffix[0]`; caught with exit code `4`.
   - `wrong_boundary_clamp_write`, `wrong_boundary_zero_read`, and `wrong_axis_last_legal_y`: exit `0`, match GB10 job 919 non-trapping outputs (`Clamp` and wrong-axis `y = 1` mutate `(2, 1, 1)` to `cafe0123`; `Zero` returns `00000000`), keep guards intact, and are rejected by the Trap expectation.

## Replay

```sh
ctest --test-dir <build-dir> -R '^surface_3d_trap_y_high_installed$' --output-on-failure
```
