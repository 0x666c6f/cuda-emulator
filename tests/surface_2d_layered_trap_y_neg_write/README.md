# Non-Mipmapped 2D Layered Trap Negative-Y Write Installed Replay

Standalone installed-consumer fixture (`surface_2d_layered_trap_y_neg_write_installed`) replaying negative-Y `cudaBoundaryModeTrap` **writes** (`surf2DLayeredwrite` at `y = -1`, `x = 8` B, `layer = 1` on a `3x2x3` `uint32_t` `cudaSurfaceType2DLayered` surface) against a relocated `cuda_emulator::cuda_emulator` package and comparing bit-for-bit against the committed GB10 capture (`gb10_results.txt`, `nvcc -std=c++17 -arch=sm_121a`).

## What Is Verified

1. **Bit-exact valid write baseline vs GB10:** `surf2DLayeredwrite(0x6B4D8F2A, surf, x = 8 B, y = 0, layer = 1, cudaBoundaryModeTrap)` updates only cell `(2, 0, 1)` to `0x6b4d8f2a`, matching GB10 on all 18/18 backing words (`72/72` B, `SHA-256 741c41569b1876f9`) with 17/17 neighbors and both 16-byte prefix (`0x6C`) and suffix (`0xC6`) guards intact.
2. **Isolated negative-Y trap write:** `trap_write` at `(x = 8 B, y = -1, layer = 1, cudaBoundaryModeTrap)` aborts with `SIGABRT` (`surface boundary trap`), matching GB10 `cudaErrorIllegalAddress (700, rc = 70)`.
3. **Guard and write substitution controls:**
   - `corrupt_prefix_guard`: flips 1 bit in `prefix[15]`; caught with exit code `4`.
   - `clamp_write_control` (`cudaBoundaryModeClamp` at `y = -1`): cleanly non-trapping, bit-exact clamped write `0x6b4d8f2a` (`18/18` words `SHA-256 741c41569b1876f9`) vs GB10 with intact guards.
   - `zero_write_control` (`cudaBoundaryModeZero` at `y = -1`): cleanly non-trapping, drops the OOB write leaving bit-exact `18/18` seed words (`SHA-256 3513cf87460fba6d`, target stays `0x82010002`) vs GB10 with intact guards.

## Replay

```sh
ctest --test-dir <build-dir> -R '^surface_2d_layered_trap_y_neg_write_installed$' --output-on-failure
```
