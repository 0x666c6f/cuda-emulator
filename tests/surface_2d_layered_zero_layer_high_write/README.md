# 2D Layered Surface Zero-Mode High-Layer Write Installed Replay (GB10 Job 1276)

Relocated installed-package replay for `surf2DLayeredwrite` on a `3x2x3` `uint32_t` `cudaSurfaceType2DLayered` surface with `cudaBoundaryModeZero` when the layer index exceeds the allocation (`layer = 3` and `layer = 4` at `x = 4` B, `y = 0`).

- **GB10 hardware reference:** `gb10_results.txt` (Spark A `gpuq: job 1276`, `nvcc -std=c++17 -arch=sm_121a`).
- **Checks:**
  1. `valid_write`: Final valid layer (`layer = 2`, `x = 4` B, `y = 0`) stores `0x5b92c34e` bit-exact vs GB10; 17/17 neighbors (including layers 0 & 1) and both 16 B prefix (`0x6E`) / suffix (`0xE6`) guards remain intact (`18/18` words `SHA-256 6a15869dac2e6667`).
  2. `zero_high_layer_write`: Out-of-range `cudaBoundaryModeZero` writes (`layer = 3` and `layer = 4`) of `0xc6b5a493` are silently dropped bit-exact vs GB10, preserving `0x5b92c34e` at `(1, 0, 2)`, 17/17 neighbors, and both 16 B guards.
  3. `corrupt_suffix_guard`: 1-bit flip in `suffix[0]` caught with `rc = 4`.
  4. `clamp_substitution`: `cudaBoundaryModeClamp` write of `0xc6b5a493` at `layer = 3` overwrites `(1, 0, 2)` to `0xc6b5a493` (bit-exact vs GB10, `SHA-256 3c4761ef8f0008b8`, rejected against Zero-mode expectation).
