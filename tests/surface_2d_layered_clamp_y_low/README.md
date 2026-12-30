# Non-Mipmapped 2D Layered Clamp First-Negative-Y Installed Replay

Standalone installed-consumer fixture (`surface_2d_layered_clamp_y_low_installed`) replaying first-negative-Y `cudaBoundaryModeClamp` reads (`y = -1`, `x = 8` B, `layer = 1` on a `3x2x3` `uint32_t` `cudaSurfaceType2DLayered` surface) against a relocated `cuda_emulator::cuda_emulator` package.

> **GB10 evidence basis:** Reuses the retained in-tree GB10 `cudaSurfaceType2DLayered` `Clamp` negative-Y coverage in `tests/surface/run.cpp:142` (`surface_gb10`).

## What Is Verified

1. **Exact clamped `y = 0` word across both read forms:** Both pointer-out `surf2DLayeredread` and value-return `surf2DLayeredread<uint32_t>` at `(x = 8 B, y = -1, layer = 1)` return `0xe6010002`.
2. **Unchanged backing data and guard regions:** All 18 `uint32_t` backing words (72 bytes, `SHA-256 4b60a1c0361542e9`, distinct per-layer words `0xE6000000 | (layer << 16) | (y << 8) | x`) and both 16-byte prefix (`0xD1`) and suffix (`0x1D`) guards remain intact.
3. **Guard and substitution controls:**
   - `corrupt_prefix_guard`: flips 1 bit in `prefix[15]`; caught with exit code `4`.
   - `wrong_axis_control` (`y = 1`): returns `0xe6010102` (`!= 0xe6010002`), rejected by the clamped `y = 0` expectation.
   - `zero_substitution` (`cudaBoundaryModeZero`): returns `0x00000000` (`!= 0xe6010002`), rejected by the Clamp expectation.

## Replay

```sh
ctest --test-dir <build-dir> -R '^surface_2d_layered_clamp_y_low_installed$' --output-on-failure
```
