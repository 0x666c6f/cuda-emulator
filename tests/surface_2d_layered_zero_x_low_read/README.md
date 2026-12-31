# Non-Mipmapped 2D Layered Zero-Mode Negative Aligned X Read Installed Replay

Standalone installed-consumer fixture (`surface_2d_layered_zero_x_low_read_installed`) replaying negative aligned X byte-offset `cudaBoundaryModeZero` **reads** (`surf2DLayeredread` pointer-out and value-return at `x = -4` B and `x = -8` B, `y = 0`, `layer = 2` on a `3x2x3` `uint32_t` `cudaSurfaceType2DLayered` surface) against a relocated `cuda_emulator::cuda_emulator` package and comparing bit-for-bit against the committed GB10 capture (`gb10_results.txt`, `nvcc -std=c++17 -arch=sm_121a`).

## What Is Verified

1. **Bit-exact valid & Zero-mode reads vs GB10:** Both pointer-out and value-return `surf2DLayeredread` at `(x = 0 B, y = 0, layer = 2)` return `0x7e020000`, while negative aligned X reads at `x = -4` B and `x = -8` B return exact `0x00000000` (with pre-seeded non-zero `0xDEADBEEF` output registers), matching GB10 bit-for-bit.
2. **Untouched backing array & guards:** All 18/18 backing words (`72/72` B, `SHA-256 f79a8a12a759265c`) remain unchanged and both 16-byte prefix (`0x6C`) and suffix (`0xC6`) guards remain intact.
3. **Controls:**
   - `corrupt_prefix_guard`: flips 1 bit in `prefix[0]`; caught with exit code `4`.
   - `clamp_substitution` (`cudaBoundaryModeClamp` at `x = -4` B and `x = -8` B): returns `0x7e020000` (bit-exact vs GB10, distinct from Zero mode and rejected by the Zero expectation).

## Replay

```sh
ctest --test-dir <build-dir> -R '^surface_2d_layered_zero_x_low_read_installed$' --output-on-failure
```
