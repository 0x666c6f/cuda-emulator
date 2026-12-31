# Non-Mipmapped 2D Layered Trap First-Negative-X Installed Replay

Standalone installed-consumer fixture (`surface_2d_layered_trap_x_low_installed`) replaying first-negative-aligned-X `cudaBoundaryModeTrap` reads (`x = -4` B, `y = 1`, `layer = 2` on a `3x2x3` `uint32_t` `cudaSurfaceType2DLayered` surface) against a relocated `cuda_emulator::cuda_emulator` package and comparing bit-for-bit against the committed GB10 capture (`gb10_results.txt`, `nvcc -std=c++17 -arch=sm_121a`).

## What Is Verified

1. **Bit-exact in-bounds baseline vs GB10:** Both pointer-out `surf2DLayeredread` and value-return `surf2DLayeredread<uint32_t>` at `(x = 0 B, y = 1, layer = 2)` return `0xb9020100`, and all 18 `uint32_t` backing words (72 bytes, `SHA-256 d4512f002c8bbb2b`, distinct per-cell words `0xB9000000 | (layer << 16) | (y << 8) | x`) and both 16-byte prefix (`0xA5`) and suffix (`0x5A`) guards remain intact.
2. **Isolated negative-X trap outcomes (2/2):** Both `trap_read_ptr` and `trap_read_val` at `(x = -4 B, y = 1, layer = 2, cudaBoundaryModeTrap)` abort with `SIGABRT` (`surface boundary trap`), matching GB10 `cudaErrorIllegalAddress (700, rc = 70)`.
3. **Guard and substitution controls:**
   - `corrupt_prefix_guard`: flips 1 bit in `prefix[15]`; caught with exit code `4`.
   - `clamp_substitution` (`cudaBoundaryModeClamp` at `x = -4` B): cleanly non-trapping, bit-exact `0xb9020100` + 18/18 backing words vs GB10 with intact guards.
   - `zero_substitution` (`cudaBoundaryModeZero` at `x = -4` B): cleanly non-trapping, bit-exact `0x00000000` + 18/18 backing words vs GB10 with intact guards.

## Replay

```sh
ctest --test-dir <build-dir> -R '^surface_2d_layered_trap_x_low_installed$' --output-on-failure
```
