# Non-Mipmapped 2D Layered Trap Negative-X Write Installed Replay

Standalone installed-consumer fixture (`surface_2d_layered_trap_x_neg_write_installed`) replaying negative-X byte offset `cudaBoundaryModeTrap` **writes** (`surf2DLayeredwrite` at `x = -4` B, `y = 1`, `layer = 2` on a `3x2x3` `uint32_t` `cudaSurfaceType2DLayered` surface) against a relocated `cuda_emulator::cuda_emulator` package and comparing bit-for-bit against the committed GB10 capture (`gb10_results.txt`, `nvcc -std=c++17 -arch=sm_121a`).

## What Is Verified

1. **Bit-exact valid write baseline vs GB10:** `surf2DLayeredwrite(0x4E29A1C5, surf, x = 0 B, y = 1, layer = 2, cudaBoundaryModeTrap)` updates only cell `(0, 1, 2)` to `0x4e29a1c5`, matching GB10 on all 18/18 backing words (`72/72` B, `SHA-256 ce5eafcb12895d09`) with 17/17 neighbors and both 16-byte prefix (`0x5B`) and suffix (`0xB5`) guards intact.
2. **Isolated negative-X trap write:** `trap_write` at `(x = -4 B, y = 1, layer = 2, cudaBoundaryModeTrap)` aborts with `SIGABRT` (`surface boundary trap`), matching GB10 `cudaErrorIllegalAddress (700, rc = 70)`.
3. **Guard and write substitution controls:**
   - `corrupt_prefix_guard`: flips 1 bit in `prefix[15]`; caught with exit code `4`.
   - `clamp_write_control` (`cudaBoundaryModeClamp` at `x = -4` B): cleanly non-trapping, bit-exact clamped write `0x4e29a1c5` (`18/18` words `SHA-256 ce5eafcb12895d09`) vs GB10 with intact guards.
   - `zero_write_control` (`cudaBoundaryModeZero` at `x = -4` B): cleanly non-trapping, drops the OOB write leaving bit-exact `18/18` seed words (`SHA-256 9c8745dfdd291c8f`, target stays `0x73020100`) vs GB10 with intact guards.

## Replay

```sh
ctest --test-dir <build-dir> -R '^surface_2d_layered_trap_x_neg_write_installed$' --output-on-failure
```
