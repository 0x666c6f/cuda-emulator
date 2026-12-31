# Non-Mipmapped 2D Layered Zero-Mode Negative-Y Write Installed Replay

Standalone installed-consumer fixture (`surface_2d_layered_zero_y_low_write_installed`) replaying negative-Y `cudaBoundaryModeZero` **writes** (`surf2DLayeredwrite` at `y = -1` and `y = -2`, `x = 4` B, `layer = 1` on a `3x2x3` `uint32_t` `cudaSurfaceType2DLayered` surface) against a relocated `cuda_emulator::cuda_emulator` package and comparing bit-for-bit against the committed GB10 capture (`gb10_results.txt`, `nvcc -std=c++17 -arch=sm_121a`).

## What Is Verified

1. **Bit-exact valid & rejected Zero-mode writes vs GB10:** Valid `surf2DLayeredwrite(0x9A41E307, surf, x = 4 B, y = 0, layer = 1, cudaBoundaryModeZero)` updates only cell `(1, 0, 1)`; subsequent negative-Y writes at `y = -1` and `y = -2` with sentinel `0xF1E2D3C4` are dropped, leaving destination `0x9a41e307`, all 17/17 neighbors (including neighboring layers `0` and `2`), and all 18/18 backing words (`72/72` B, `SHA-256 e6433b2d6bbc8044`) bit-exact vs GB10.
2. **Untouched backing guards:** Both 16-byte prefix (`0x2D`) and suffix (`0xD2`) guards remain intact.
3. **Controls:**
   - `corrupt_prefix_guard`: flips 1 bit in `prefix[0]`; caught with exit code `4`.
   - `clamp_substitution` (`cudaBoundaryModeClamp` at `y = -1`): overwrites clamped destination `(1, 0, 1)` to `0xf1e2d3c4` (`18/18` words `SHA-256 ab280811de61b163`), bit-exact vs GB10 and distinct from Zero mode.

## Replay

```sh
ctest --test-dir <build-dir> -R '^surface_2d_layered_zero_y_low_write_installed$' --output-on-failure
```
