# Non-Mipmapped 3D In-Bounds Misaligned-X Fail-Closed Contract Replay (Emulator-Only; GB10 Unmeasured)

Standalone installed-consumer fixture (`surface_3d_trap_x_misaligned_inbounds_installed`) verifying the emulator's fail-closed alignment contract (`emu/surface.cpp`: `if (x % v.element) stop("misaligned surface byte offset")`) for an in-bounds misaligned byte offset (`x = 5` B on a `3x2x3` `uint32_t` 3D surface, `0 <= 5 < 12`, `5 % 4 == 1`, with `y = 1` and `z = 1` strictly in bounds).

> **Evidence scope:** Emulator-only fail-closed CPU contract. GB10 hardware behavior for misaligned surface byte offsets is **unmeasured** and not claimed here.

## What Is Verified

1. **All 18 baseline words + both guard regions:** Writes and reads 18 `uint32_t` cells (72 bytes, `SHA-256 d4512f002c8bbb2b7b1f098a3f90b2e136052124d78637a6f3339d87dbbfdb85`, aligned `x = 4` B) via pointer-out `surf3Dread` and value-return `surf3Dread<uint32_t>`, with intact 16-byte prefix (`0xE5`) and suffix (`0x5E`) guard regions.
2. **All 8 isolated in-bounds misaligned (`x = 5` B, `y = 1`, `z = 1`) fail-closed aborts:** Explicit and default `surf3Dwrite`, pointer-out `surf3Dread`, value-return `surf3Dread<uint32_t>`, plus `cudaBoundaryModeClamp` write and `cudaBoundaryModeZero` read each run in an independent process and abort with `SIGABRT` + `cuda_emu: misaligned surface byte offset`.
3. **Guard & aligned controls:**
   - `corrupt_prefix_guard`: flips 1 bit in `prefix[15]`; caught with exit code `4`.
   - `aligned_control_write` and `aligned_control_read` (`x = 4` B, `y = 1`, `z = 1`, `cudaBoundaryModeTrap`): exit `0`, preserve guards, mutate/read `(1, 1, 1)` (index 10) cleanly (`c0de0321` / `b9010101`), and do not trigger the misaligned abort.

## Replay

```sh
ctest --test-dir <build-dir> -R '^surface_3d_trap_x_misaligned_inbounds_installed$' --output-on-failure
```
