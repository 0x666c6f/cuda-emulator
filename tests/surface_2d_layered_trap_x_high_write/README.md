# Non-Mipmapped 2D Layered Trap High-X Write Installed Replay

Standalone installed-consumer fixture (`surface_2d_layered_trap_x_high_write_installed`) replaying high-X byte-boundary `cudaBoundaryModeTrap` **writes** (`surf2DLayeredwrite` at `x = 12` B, `y = 0`, `layer = 1` on a `3x2x3` `uint32_t` `cudaSurfaceType2DLayered` surface) against a relocated `cuda_emulator::cuda_emulator` package and comparing bit-for-bit against the committed GB10 capture (`gb10_results.txt`, `nvcc -std=c++17 -arch=sm_121a`).

## What Is Verified

1. **Bit-exact valid write baseline vs GB10:** `surf2DLayeredwrite(0x3D18B0E6, surf, x = 8 B, y = 0, layer = 1, cudaBoundaryModeTrap)` updates only cell `(2, 0, 1)` to `0x3d18b0e6`, matching GB10 on all 18/18 backing words (`72/72` B, `SHA-256 568ed1de42bf1f89`) with 17/17 neighbors and both 16-byte prefix (`0x4A`) and suffix (`0xA4`) guards intact.
2. **Isolated high-X trap write:** `trap_write` at `(x = 12 B, y = 0, layer = 1, cudaBoundaryModeTrap)` aborts with `SIGABRT` (`surface boundary trap`), matching GB10 `cudaErrorIllegalAddress (700, rc = 70)`.
3. **Guard and write substitution controls:**
   - `corrupt_suffix_guard`: flips 1 bit in `suffix[0]`; caught with exit code `4`.
   - `clamp_write_control` (`cudaBoundaryModeClamp` at `x = 12` B): cleanly non-trapping, bit-exact clamped write `0x3d18b0e6` (`18/18` words `SHA-256 568ed1de42bf1f89`) vs GB10 with intact guards.
   - `zero_write_control` (`cudaBoundaryModeZero` at `x = 12` B): cleanly non-trapping, drops the OOB write leaving bit-exact `18/18` seed words (`SHA-256 cbe0721279d593f3`, target stays `0x64010002`) vs GB10 with intact guards.

## Replay

```sh
ctest --test-dir <build-dir> -R '^surface_2d_layered_trap_x_high_write_installed$' --output-on-failure
```
