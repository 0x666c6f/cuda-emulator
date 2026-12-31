# Non-Mipmapped 2D Layered Clamp First-Negative-X Installed Replay

Standalone installed-consumer fixture (`surface_2d_layered_clamp_x_low_installed`) replaying first-negative-aligned-X `cudaBoundaryModeClamp` reads (`x = -4` B, `y = 1`, `layer = 2` on a `3x2x3` `uint32_t` `cudaSurfaceType2DLayered` surface) against a relocated `cuda_emulator::cuda_emulator` package.

> **GB10 evidence basis:** Reuses the retained in-tree GB10 `cudaSurfaceType2DLayered` `Clamp` negative-X coverage in `tests/surface/run.cpp:139` (`surface_gb10`).

## What Is Verified

1. **Exact clamped `x = 0` word across both read forms:** Both pointer-out `surf2DLayeredread` and value-return `surf2DLayeredread<uint32_t>` at `(x = -4 B, y = 1, layer = 2)` return `0xa8020100`.
2. **Unchanged backing data and guard regions:** All 18 `uint32_t` backing words (72 bytes, `SHA-256 bdcc4dacfb84a4f4`, distinct per-cell words `0xA8000000 | (layer << 16) | (y << 8) | x`) and both 16-byte prefix (`0xB3`) and suffix (`0x3B`) guards remain intact.
3. **Guard and substitution controls:**
   - `corrupt_prefix_guard`: flips 1 bit in `prefix[15]`; caught with exit code `4`.
   - `wrong_axis_control` (`x = 4` B, col 1): returns `0xa8020101` (`!= 0xa8020100`), rejected by the clamped `x = 0` expectation.
   - `zero_substitution` (`cudaBoundaryModeZero`): returns `0x00000000` (`!= 0xa8020100`), rejected by the Clamp expectation.

## Replay

```sh
ctest --test-dir <build-dir> -R '^surface_2d_layered_clamp_x_low_installed$' --output-on-failure
```
