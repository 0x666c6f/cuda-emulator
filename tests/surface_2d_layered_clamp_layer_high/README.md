# Non-Mipmapped 2D Layered Clamp First-Illegal-Layer Installed Replay

Standalone installed-consumer fixture (`surface_2d_layered_clamp_layer_high_installed`) replaying first-illegal-layer `cudaBoundaryModeClamp` reads (`layer = 3`, `x = 4` B, `y = 1` on a `3x2x3` `uint32_t` `cudaSurfaceType2DLayered` surface) against a relocated `cuda_emulator::cuda_emulator` package.

> **GB10 evidence basis:** Reuses the retained in-tree GB10 `cudaSurfaceType2DLayered` `Clamp` first-illegal-layer coverage in `tests/surface/run.cpp:143` (`surface_gb10`).

## What Is Verified

1. **Exact clamped last-layer word across both read forms:** Both pointer-out `surf2DLayeredread` and value-return `surf2DLayeredread<uint32_t>` at `(x = 4 B, y = 1, layer = 3)` return `0xd5020101`.
2. **Unchanged backing data and guard regions:** All 18 `uint32_t` backing words (72 bytes, `SHA-256 37f948757b3352df`, distinct per-layer words `0xD5000000 | (layer << 16) | (y << 8) | x`) and both 16-byte prefix (`0xE2`) and suffix (`0x2E`) guards remain intact.
3. **Guard and substitution controls:**
   - `corrupt_suffix_guard`: flips 1 bit in `suffix[0]`; caught with exit code `4`.
   - `wrong_layer_control` (`layer = 1`): returns `0xd5010101` (`!= 0xd5020101`), rejected by the last-layer expectation.
   - `zero_substitution` (`cudaBoundaryModeZero`): returns `0x00000000` (`!= 0xd5020101`), rejected by the Clamp expectation.

## Replay

```sh
ctest --test-dir <build-dir> -R '^surface_2d_layered_clamp_layer_high_installed$' --output-on-failure
```
