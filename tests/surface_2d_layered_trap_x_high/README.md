# Non-Mipmapped 2D Layered Trap Aligned One-Past-Width X Installed Replay

Standalone installed-consumer fixture (`surface_2d_layered_trap_x_high_installed`) replaying aligned one-past-width X `cudaBoundaryModeTrap` reads (`x = 12` B, `y = 0`, `layer = 1` on a `3x2x3` `uint32_t` `cudaSurfaceType2DLayered` surface) against a relocated `cuda_emulator::cuda_emulator` package and comparing bit-for-bit against the committed GB10 capture (`gb10_results.txt`, `nvcc -std=c++17 -arch=sm_121a`).

## What Is Verified

1. **Bit-exact in-bounds baseline vs GB10:** Both pointer-out `surf2DLayeredread` and value-return `surf2DLayeredread<uint32_t>` at `(x = 8 B, y = 0, layer = 1)` return `0xca010002`, and all 18 `uint32_t` backing words (72 bytes, `SHA-256 86b5edc94b513e30`, distinct per-cell words `0xCA000000 | (layer << 16) | (y << 8) | x`) and both 16-byte prefix (`0xD4`) and suffix (`0x4D`) guards remain intact.
2. **Isolated one-past-width X trap outcomes (2/2):** Both `trap_read_ptr` and `trap_read_val` at `(x = 12 B, y = 0, layer = 1, cudaBoundaryModeTrap)` abort with `SIGABRT` (`surface boundary trap`), matching GB10 `cudaErrorIllegalAddress (700, rc = 70)`.
3. **Guard and substitution controls:**
   - `corrupt_suffix_guard`: flips 1 bit in `suffix[0]`; caught with exit code `4`.
   - `clamp_substitution` (`cudaBoundaryModeClamp` at `x = 12` B): cleanly non-trapping, bit-exact `0xca010002` + 18/18 backing words vs GB10 with intact guards.
   - `zero_substitution` (`cudaBoundaryModeZero` at `x = 12` B): cleanly non-trapping, bit-exact `0x00000000` + 18/18 backing words vs GB10 with intact guards.

## Replay

```sh
ctest --test-dir <build-dir> -R '^surface_2d_layered_trap_x_high_installed$' --output-on-failure
```
