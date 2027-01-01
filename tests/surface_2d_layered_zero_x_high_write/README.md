# Non-Mipmapped 2D Layered Zero-Mode High-X Write Installed Replay

Standalone installed-consumer fixture (`surface_2d_layered_zero_x_high_write_installed`) replaying high-X (`x = 12` B first aligned offset beyond right edge, and `x = 16` B one offset farther) `cudaBoundaryModeZero` **writes** (`surf2DLayeredwrite` at `y = 0`, `layer = 1` on a `3x2x3` `uint32_t` `cudaSurfaceType2DLayered` surface) against a relocated `cuda_emulator::cuda_emulator` package and comparing bit-for-bit against the committed GB10 capture (`gb10_results.txt`, `nvcc -std=c++17 -arch=sm_121a`).

## What Is Verified

1. **Bit-exact valid last-column & rejected Zero-mode high-X writes vs GB10:** Valid `surf2DLayeredwrite(0x4E81A27D, surf, x = 8 B, y = 0, layer = 1, cudaBoundaryModeZero)` updates only cell `(2, 0, 1)`; subsequent high-X writes at `x = 12` B and `x = 16` B with sentinel `0xD5C4B3A2` are dropped, leaving destination `0x4e81a27d`, all 17/17 neighbors (including neighboring layers `0` and `2`), and all 18/18 backing words (`72/72` B, `SHA-256 7e12c07bddb8132b`) bit-exact vs GB10.
2. **Untouched backing guards:** Both 16-byte prefix (`0x8C`) and suffix (`0xC8`) guards remain intact.
3. **Controls:**
   - `corrupt_suffix_guard`: flips 1 bit in `suffix[0]`; caught with exit code `4`.
   - `clamp_substitution` (`cudaBoundaryModeClamp` at `x = 12` B): overwrites clamped last-column destination `(2, 0, 1)` to `0xd5c4b3a2` (`18/18` words `SHA-256 87335b5cc21fac8f`), bit-exact vs GB10 and explicitly rejected by the Zero expectation.

## Replay

```sh
ctest --test-dir <build-dir> -R '^surface_2d_layered_zero_x_high_write_installed$' --output-on-failure
```
