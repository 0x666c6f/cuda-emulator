# Non-Mipmapped 3D High-Z Trap Replay (GB10 Job 863)

Standalone installed-consumer fixture (`surface_3d_trap_z_high_installed`) replaying GB10 job 863 for the non-mipmapped `cudaSurfaceType3D` high-Z (`z = depth = 3`, `x = 4` B / col 1, `y = 1` strictly in bounds on `3x2x3` `uint32_t`) `cudaBoundaryModeTrap` coverage gap.

## What Is Verified

1. **All 18 baseline words + both guard regions:** Writes and reads 18 `uint32_t` cells (72 bytes, `SHA-256 987703eb4d332ebbd6b61ab9d5a309ebc512da4a0a9a0aa1da7e6487b19783bb`, including last legal `z = 2`) via pointer-out `surf3Dread` and value-return `surf3Dread<uint32_t>`, matching GB10 job 863 with intact 16-byte prefix (`0xE5`) and suffix (`0x5E`) guard regions.
2. **All 6 isolated high-Z (`z = 3`, `x = 4`, `y = 1` in bounds) Trap cases:** `trap_write_explicit`, `trap_read_ptr_explicit`, `trap_read_val_explicit`, `trap_write_default`, `trap_read_ptr_default`, and `trap_read_val_default` each run in an independent process and abort with `SIGABRT` + `cuda_emu: surface boundary trap` (matching GB10 job 863 `cudaErrorIllegalAddress (700)`).
3. **Guard & clean controls:**
   - `corrupt_suffix_guard`: flips 1 bit in `suffix[0]` right past slice `z = 2`; caught with exit code `4`.
   - `wrong_boundary_clamp_write`, `wrong_boundary_zero_read`, and `wrong_axis_last_legal_z`: exit `0`, match GB10 job 863 non-trapping outputs (`Clamp` and wrong-axis `z = 2` mutate `(1, 1, 2)` to `c0def00d`; `Zero` returns `00000000`), keep guards intact, and are rejected by the Trap expectation.

## Replay

```sh
ctest --test-dir <build-dir> -R '^surface_3d_trap_z_high_installed$' --output-on-failure
```
