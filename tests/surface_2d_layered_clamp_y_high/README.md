# Non-Mipmapped 2D Layered Clamp First-Illegal-Positive-Y Installed Replay

Standalone installed-consumer fixture (`surface_2d_layered_clamp_y_high_installed`) replaying first-illegal-positive-Y `cudaBoundaryModeClamp` reads (`y = 2`, `x = 4` B, `layer = 2` on a `3x2x3` `uint32_t` `cudaSurfaceType2DLayered` surface) against a relocated `cuda_emulator::cuda_emulator` package.

> **GB10 evidence basis:** Reuses the retained in-tree GB10 `cudaSurfaceType2DLayered` `Clamp` positive-Y coverage in `tests/surface/run.cpp:142` (`surface_gb10`).

## What Is Verified

1. **Exact clamped `y = 1` word across both read forms:** Both pointer-out `surf2DLayeredread` and value-return `surf2DLayeredread<uint32_t>` at `(x = 4 B, y = 2, layer = 2)` return `0xf7020101`.
2. **Unchanged backing data and guard regions:** All 18 `uint32_t` backing words (72 bytes, `SHA-256 052cca78e8ee2169`, distinct per-cell words `0xF7000000 | (layer << 16) | (y << 8) | x`) and both 16-byte prefix (`0xC9`) and suffix (`0x9C`) guards remain intact.
3. **Guard and substitution controls:**
   - `corrupt_suffix_guard`: flips 1 bit in `suffix[0]`; caught with exit code `4`.
   - `wrong_axis_control` (`y = 0`): returns `0xf7020001` (`!= 0xf7020101`), rejected by the clamped `y = 1` expectation.
   - `zero_substitution` (`cudaBoundaryModeZero`): returns `0x00000000` (`!= 0xf7020101`), rejected by the Clamp expectation.

## Replay

```sh
ctest --test-dir <build-dir> -R '^surface_2d_layered_clamp_y_high_installed$' --output-on-failure
```
