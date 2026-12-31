# Non-Mipmapped 2D Layered Zero-Mode High-Y Read Installed Replay

Standalone installed-consumer fixture (`surface_2d_layered_zero_y_high_read_installed`) replaying high-Y (`y == height` and `y > height`) `cudaBoundaryModeZero` **reads** (`surf2DLayeredread` pointer-out and value-return at `y = 2` and `y = 3`, `x = 4` B, `layer = 2` on a `3x2x3` `uint32_t` `cudaSurfaceType2DLayered` surface) against a relocated `cuda_emulator::cuda_emulator` package and comparing bit-for-bit against the committed GB10 capture (`gb10_results.txt`, `nvcc -std=c++17 -arch=sm_121a`).

## What Is Verified

1. **Bit-exact adjacent last-row & Zero-mode high-Y reads vs GB10:** Both pointer-out and value-return `surf2DLayeredread` at `(x = 4 B, y = 1, layer = 2)` return `0xa3020101`, while high-Y reads at `y = 2 == height` and `y = 3 > height` return exact `0x00000000` (with pre-seeded non-zero `0xDEADBEEF` output registers), matching GB10 bit-for-bit.
2. **Untouched backing array & guards:** All 18/18 backing words (`72/72` B, `SHA-256 4898e4515ad78aed`) remain unchanged and both 16-byte prefix (`0x4F`) and suffix (`0xF4`) guards remain intact.
3. **Controls:**
   - `corrupt_suffix_guard`: flips 1 bit in `suffix[0]`; caught with exit code `4`.
   - `clamp_substitution` (`cudaBoundaryModeClamp` at `y = 2` and `y = 3`): returns adjacent last-row word `0xa3020101` (bit-exact vs GB10, distinct from Zero mode and rejected by the Zero expectation).

## Replay

```sh
ctest --test-dir <build-dir> -R '^surface_2d_layered_zero_y_high_read_installed$' --output-on-failure
```
