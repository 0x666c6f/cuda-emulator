# Non-Mipmapped 2D Layered Zero-Mode Negative-Y Read Installed Replay

Standalone installed-consumer fixture (`surface_2d_layered_zero_y_low_read_installed`) replaying negative-Y `cudaBoundaryModeZero` **reads** (`surf2DLayeredread` pointer-out and value-return at `y = -1` and `y = -2`, `x = 8` B, `layer = 1` on a `3x2x3` `uint32_t` `cudaSurfaceType2DLayered` surface) against a relocated `cuda_emulator::cuda_emulator` package and comparing bit-for-bit against the committed GB10 capture (`gb10_results.txt`, `nvcc -std=c++17 -arch=sm_121a`).

## What Is Verified

1. **Bit-exact valid & Zero-mode reads vs GB10:** Both pointer-out and value-return `surf2DLayeredread` at `(x = 8 B, y = 0, layer = 1)` return `0x9d010002`, while negative-Y reads at `y = -1` and `y = -2` return exact `0x00000000` (with pre-seeded non-zero `0xDEADBEEF` output registers), matching GB10 bit-for-bit.
2. **Untouched backing array & guards:** All 18/18 backing words (`72/72` B, `SHA-256 2a7fb45d452c98fa`) remain unchanged and both 16-byte prefix (`0x5E`) and suffix (`0xE5`) guards remain intact.
3. **Controls:**
   - `corrupt_suffix_guard`: flips 1 bit in `suffix[0]`; caught with exit code `4`.
   - `clamp_substitution` (`cudaBoundaryModeClamp` at `y = -1` and `y = -2`): returns positive-edge word `0x9d010002` (bit-exact vs GB10, distinct from Zero mode and rejected by the Zero expectation).

## Replay

```sh
ctest --test-dir <build-dir> -R '^surface_2d_layered_zero_y_low_read_installed$' --output-on-failure
```
