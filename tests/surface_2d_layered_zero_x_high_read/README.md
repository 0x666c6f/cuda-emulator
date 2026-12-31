# Non-Mipmapped 2D Layered Zero-Mode High-X Read Installed Replay

Standalone installed-consumer fixture (`surface_2d_layered_zero_x_high_read_installed`) replaying high-X (`x = 12` B first aligned offset beyond row, and `x = 16` B one offset farther) `cudaBoundaryModeZero` **reads** (`surf2DLayeredread` pointer-out and value-return at `y = 1`, `layer = 0` on a `3x2x3` `uint32_t` `cudaSurfaceType2DLayered` surface) against a relocated `cuda_emulator::cuda_emulator` package and comparing bit-for-bit against the committed GB10 capture (`gb10_results.txt`, `nvcc -std=c++17 -arch=sm_121a`).

## What Is Verified

1. **Bit-exact adjacent last-column & Zero-mode high-X reads vs GB10:** Both pointer-out and value-return `surf2DLayeredread` at `(x = 8 B, y = 1, layer = 0)` return `0xd4000102`, while high-X reads at `x = 12` B and `x = 16` B return exact `0x00000000` (with pre-seeded non-zero `0xDEADBEEF` output registers), matching GB10 bit-for-bit.
2. **Untouched backing array & guards:** All 18/18 backing words (`72/72` B, `SHA-256 0938c1f379e6f1f0`) remain unchanged and both 16-byte prefix (`0x7A`) and suffix (`0xA7`) guards remain intact.
3. **Controls:**
   - `corrupt_suffix_guard`: flips 1 bit in `suffix[0]`; caught with exit code `4`.
   - `clamp_substitution` (`cudaBoundaryModeClamp` at `x = 12` B and `x = 16` B): returns adjacent last-column word `0xd4000102` (bit-exact vs GB10, distinct from Zero mode and rejected by the Zero expectation).

## Replay

```sh
ctest --test-dir <build-dir> -R '^surface_2d_layered_zero_x_high_read_installed$' --output-on-failure
```
