# Non-Mipmapped 2D Layered Trap One-Past-Height Y Write Installed Replay

Standalone installed-consumer fixture (`surface_2d_layered_trap_y_high_write_installed`) replaying one-past-height Y `cudaBoundaryModeTrap` **writes** (`surf2DLayeredwrite` at `y = 2`, `x = 4` B, `layer = 2` on a `3x2x3` `uint32_t` `cudaSurfaceType2DLayered` surface) against a relocated `cuda_emulator::cuda_emulator` package and comparing bit-for-bit against the committed GB10 capture (`gb10_results.txt`, `nvcc -std=c++17 -arch=sm_121a`).

## What Is Verified

1. **Bit-exact valid write baseline vs GB10:** `surf2DLayeredwrite(0x5A3C7E19, surf, x = 4 B, y = 1, layer = 2, cudaBoundaryModeTrap)` updates only cell `(1, 1, 2)` to `0x5a3c7e19`, matching GB10 on all 18/18 backing words (`72/72` B, `SHA-256 3159b882d38320ec`) with 17/17 neighbors and both 16-byte prefix (`0x7D`) and suffix (`0xD7`) guards intact.
2. **Isolated one-past-height Y trap write:** `trap_write` at `(x = 4 B, y = 2, layer = 2, cudaBoundaryModeTrap)` aborts with `SIGABRT` (`surface boundary trap`), matching GB10 `cudaErrorIllegalAddress (700, rc = 70)`.
3. **Guard and write substitution controls:**
   - `corrupt_suffix_guard`: flips 1 bit in `suffix[0]`; caught with exit code `4`.
   - `clamp_write_control` (`cudaBoundaryModeClamp` at `y = 2`): cleanly non-trapping, bit-exact clamped write `0x5a3c7e19` (`18/18` words `SHA-256 3159b882d38320ec`) vs GB10 with intact guards.
   - `zero_write_control` (`cudaBoundaryModeZero` at `y = 2`): cleanly non-trapping, drops the OOB write leaving bit-exact `18/18` seed words (`SHA-256 210e9bd47f36b92d`, target stays `0x91020101`) vs GB10 with intact guards.

## Replay

```sh
ctest --test-dir <build-dir> -R '^surface_2d_layered_trap_y_high_write_installed$' --output-on-failure
```
