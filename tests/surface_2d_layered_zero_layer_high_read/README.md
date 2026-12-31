# 2D Layered Surface Zero-Mode High-Layer Read Installed Replay (GB10 Job 1260)

Relocated installed-package replay for `surf2DLayeredread` (both pointer-out and value-return forms) on a `3x2x3` `uint32_t` `cudaSurfaceType2DLayered` surface with `cudaBoundaryModeZero` when the layer index exceeds the allocation (`layer = 3` and `layer = 4` at `x = 4` B, `y = 1`).

- **GB10 hardware reference:** `gb10_results.txt` (Spark A `gpuq: job 1260`, `nvcc -std=c++17 -arch=sm_121a`).
- **Checks:**
  1. Last valid layer (`layer = 2`, `x = 4` B, `y = 1`) returns `0xe5020101` bit-exact vs GB10 in both read forms.
  2. High-layer Zero-mode reads (`layer = 3` and `layer = 4`, with `0xDEADBEEF`-seeded outputs) return exact `0x00000000` bit-exact vs GB10 in both read forms, leaving all 18/18 backing words (`SHA-256 f65c0f9d2b60a940`) and both 16 B prefix (`0x9D`) / suffix (`0xD9`) guards intact.
  3. `corrupt_suffix_guard`: 1-bit flip in `suffix[0]` caught with `rc = 4`.
  4. `clamp_substitution`: `cudaBoundaryModeClamp` returns `0xe5020101` at `layer = 3` and `layer = 4` (bit-exact vs GB10 and rejected against Zero-mode expectation).
