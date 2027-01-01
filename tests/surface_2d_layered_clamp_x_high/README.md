# Non-Mipmapped 2D Layered Clamp High-X Installed Replay

Standalone installed-consumer fixture (`surface_2d_layered_clamp_x_high_installed`) replaying aligned one-past-width X `cudaBoundaryModeClamp` reads (`x = 12` B, `y = 1`, `layer = 1` on a `3x2x3` `uint32_t` `cudaSurfaceType2DLayered` surface) against a relocated `cuda_emulator::cuda_emulator` package.

> **GB10 evidence basis:** Reuses the already merged GB10 `cudaSurfaceType2DLayered` `Clamp` one-past-width coverage in `tests/surface/run.cpp:139` (`surface_gb10`).

## What Is Verified

1. **Exact clamped edge word across both read forms:** Both pointer-out `surf2DLayeredread` and value-return `surf2DLayeredread<uint32_t>` at `(x = 12 B, y = 1, layer = 1)` return `0xc4010102`.
2. **Unchanged backing data and guard regions:** All 18 `uint32_t` backing words (72 bytes, `SHA-256 6b1da273c1aae46c`, distinct per-layer words `0xC4000000 | (layer << 16) | (y << 8) | x`) and both 16-byte prefix (`0xF3`) and suffix (`0x3F`) guards remain intact.
3. **Guard and substitution controls:**
   - `corrupt_suffix_guard`: flips 1 bit in `suffix[0]`; caught with exit code `4`.
   - `wrong_layer_clamp` (`layer = 2`): returns `0xc4020102` (`!= 0xc4010102`), rejected by the layer-1 edge expectation.
   - `zero_substitution` (`cudaBoundaryModeZero`): returns `0x00000000` (`!= 0xc4010102`), rejected by the Clamp edge expectation.

## Replay

```sh
ctest --test-dir <build-dir> -R '^surface_2d_layered_clamp_x_high_installed$' --output-on-failure
```
