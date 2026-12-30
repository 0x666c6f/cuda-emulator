# Non-Mipmapped 3D Low-Y Trap Replay (GB10 Job 903)

Standalone installed-consumer fixture (`surface_3d_trap_y_low_installed`) replaying GB10 job 903 for the non-mipmapped `cudaSurfaceType3D` negative-Y (`y = -1`, `x = 4` B / col 1, `z = 1` strictly in bounds on `3x2x3` `uint32_t`) `cudaBoundaryModeTrap` coverage gap.

## What Is Verified

1. **All 18 baseline words + both guard regions:** Writes and reads 18 `uint32_t` cells (72 bytes, `SHA-256 0fe893afd5245c2eb2dc334299e4efb5a1d9e0fef30938f10158525b81709daa`, including first legal `y = 0`) via pointer-out `surf3Dread` and value-return `surf3Dread<uint32_t>`, matching GB10 job 903 with intact 16-byte prefix (`0xA9`) and suffix (`0x9A`) guard regions.
2. **All 6 isolated negative-Y (`y = -1`, `x = 4`, `z = 1` in bounds) Trap cases:** `trap_write_explicit`, `trap_read_ptr_explicit`, `trap_read_val_explicit`, `trap_write_default`, `trap_read_ptr_default`, and `trap_read_val_default` each run in an independent process and abort with `SIGABRT` + `cuda_emu: surface boundary trap` (matching GB10 job 903 `cudaErrorIllegalAddress (700)`).
3. **Guard & clean controls:**
   - `corrupt_prefix_guard`: flips 1 bit in `prefix[15]`; caught with exit code `4`.
   - `wrong_boundary_clamp_write`, `wrong_boundary_zero_read`, and `wrong_axis_first_legal_y`: exit `0`, match GB10 job 903 non-trapping outputs (`Clamp` and wrong-axis `y = 0` mutate `(1, 0, 1)` to `faceb00c`; `Zero` returns `00000000`), keep guards intact, and are rejected by the Trap expectation.

## Replay

```sh
ctest --test-dir <build-dir> -R '^surface_3d_trap_y_low_installed$' --output-on-failure
```
