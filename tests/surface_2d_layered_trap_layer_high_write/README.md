# Non-Mipmapped 2D Layered Trap High-Layer Write Installed Replay

Standalone installed-consumer fixture (`surface_2d_layered_trap_layer_high_write_installed`) replaying high-layer boundary `cudaBoundaryModeTrap` **writes** (`surf2DLayeredwrite` at `layer = 3`, `x = 4` B, `y = 1` on a `3x2x3` `uint32_t` `cudaSurfaceType2DLayered` surface) against a relocated `cuda_emulator::cuda_emulator` package and comparing bit-for-bit against the committed GB10 capture (`gb10_results.txt`, `nvcc -std=c++17 -arch=sm_121a`).

## What Is Verified

1. **Bit-exact valid write baseline vs GB10:** `surf2DLayeredwrite(0x2C07DF91, surf, x = 4 B, y = 1, layer = 2, cudaBoundaryModeTrap)` updates only cell `(1, 1, 2)` to `0x2c07df91`, matching GB10 on all 18/18 backing words (`72/72` B, `SHA-256 ee3da107fcf99898`) with 17/17 neighbors and both 16-byte prefix (`0x39`) and suffix (`0x93`) guards intact.
2. **Isolated high-layer trap write:** `trap_write` at `(x = 4 B, y = 1, layer = 3, cudaBoundaryModeTrap)` aborts with `SIGABRT` (`surface boundary trap`), matching GB10 `cudaErrorIllegalAddress (700, rc = 70)`.
3. **Guard and write substitution controls:**
   - `corrupt_suffix_guard`: flips 1 bit in `suffix[0]`; caught with exit code `4`.
   - `clamp_write_control` (`cudaBoundaryModeClamp` at `layer = 3`): cleanly non-trapping, bit-exact clamped write `0x2c07df91` (`18/18` words `SHA-256 ee3da107fcf99898`) vs GB10 with intact guards.
   - `zero_write_control` (`cudaBoundaryModeZero` at `layer = 3`): cleanly non-trapping, drops the OOB write leaving bit-exact `18/18` seed words (`SHA-256 eb864990962b670e`, target stays `0x55020101`) vs GB10 with intact guards.

## Replay

```sh
ctest --test-dir <build-dir> -R '^surface_2d_layered_trap_layer_high_write_installed$' --output-on-failure
```
