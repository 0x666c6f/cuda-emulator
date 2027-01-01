# Non-Mipmapped 2D Layered Zero-Mode High-Y Write Installed Replay

Standalone installed-consumer fixture (`surface_2d_layered_zero_y_high_write_installed`) replaying high-Y (`y == height` and `y > height`) `cudaBoundaryModeZero` **writes** (`surf2DLayeredwrite` at `y = 2` and `y = 3`, `x = 8` B, `layer = 1` on a `3x2x3` `uint32_t` `cudaSurfaceType2DLayered` surface) against a relocated `cuda_emulator::cuda_emulator` package and comparing bit-for-bit against the committed GB10 capture (`gb10_results.txt`, `nvcc -std=c++17 -arch=sm_121a`).

## What Is Verified

1. **Bit-exact valid last-row & rejected Zero-mode high-Y writes vs GB10:** Valid `surf2DLayeredwrite(0xB724C913, surf, x = 8 B, y = 1, layer = 1, cudaBoundaryModeZero)` updates only cell `(2, 1, 1)`; subsequent high-Y writes at `y = 2 == height` and `y = 3 > height` with sentinel `0xE8D7C6B5` are dropped, leaving destination `0xb724c913`, all 17/17 neighbors (including neighboring layers `0` and `2`), and all 18/18 backing words (`72/72` B, `SHA-256 c4271399c3d87c47`) bit-exact vs GB10.
2. **Untouched backing guards:** Both 16-byte prefix (`0x3B`) and suffix (`0xB3`) guards remain intact.
3. **Controls:**
   - `corrupt_suffix_guard`: flips 1 bit in `suffix[0]`; caught with exit code `4`.
   - `clamp_substitution` (`cudaBoundaryModeClamp` at `y = 2`): overwrites clamped last-row destination `(2, 1, 1)` to `0xe8d7c6b5` (`18/18` words `SHA-256 7c9a28a86fc0fa1d`), bit-exact vs GB10 and distinct from Zero mode.

## Replay

```sh
ctest --test-dir <build-dir> -R '^surface_2d_layered_zero_y_high_write_installed$' --output-on-failure
```
