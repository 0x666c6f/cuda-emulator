# 2D Layered Surface Zero-Mode Negative-X Write Installed Replay (GB10 Job 1318)

Relocated installed-package replay for `surf2DLayeredwrite` on a `3x2x3` `uint32_t` `cudaSurfaceType2DLayered` surface with `cudaBoundaryModeZero` at negative X byte offsets (`x = -4` B and `x = -8` B at `y = 1`, `layer = 1`).

- **GB10 hardware reference:** `gb10_results.txt` (Spark A `gpuq: job 1318`, `nvcc -std=c++17 -arch=sm_121a`).
- **GB10 hardware parity (opaque GPU array; 18/18 backing words only):**
  1. `valid_write`: Valid first-column write (`x = 0` B, `y = 1`, `layer = 1`) stores `0x6c73d45f` bit-exact vs GB10 (`18/18` words `SHA-256 935eeb88072443a4`).
  2. `zero_neg_x_write`: Negative-X Zero-mode writes (`x = -4` B and `x = -8` B) of `0xb7a69584` are silently dropped bit-exact vs GB10, preserving `0x6c73d45f` at `(0, 1, 1)` and all 17/17 neighbor words (including layers 0 & 2).
  3. `clamp_substitution`: `cudaBoundaryModeClamp` write of `0xb7a69584` at `x = -4` B overwrites `(0, 1, 1)` to `0xb7a69584` bit-exact vs GB10 (`SHA-256 a4807279f58debf6`, rejected against Zero-mode expectation).
- **CPU-side guard & reachability checks (emulator host buffer only; not observed on GPU):**
  - Unpadded 64 B prefix (`0x5B`) and suffix (`0xB5`) guards adjacent to the 72 B payload with `static_assert` proving zero struct padding and that raw linear byte offsets for `x = -1` and `x = -2` (`32` B and `28` B) lie strictly inside the checked 72 B payload.
  - `corrupt_prefix_guard`: 1-bit flip in `prefix[0]` caught with `rc = 4`.
