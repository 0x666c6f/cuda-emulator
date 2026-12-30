# 2D Layered Surface Trap-Mode Negative-Layer Write Installed Replay (GB10 Job 1294)

Relocated installed-package replay for `surf2DLayeredwrite` on a `3x2x3` `uint32_t` `cudaSurfaceType2DLayered` surface with `cudaBoundaryModeTrap` when the layer index is negative (`layer = -1` at `x = 4` B, `y = 1`).

- **GB10 hardware reference:** `gb10_results.txt` (Spark A `gpuq: job 1294`, `nvcc -std=c++17 -arch=sm_121a`, isolated processes per case).
- **GB10 hardware parity (opaque GPU array; 18/18 backing words only):**
  1. `baseline`: Valid `layer = 0` write (`x = 4` B, `y = 1`, `cudaBoundaryModeTrap`) stores `0x3f82e4a5` at `(1, 1, 0)` bit-exact vs GB10 (`18/18` words `SHA-256 0e964b39c5c6582b`).
  2. `trap_write`: Negative-layer Trap write (`layer = -1`, `cudaBoundaryModeTrap`) fails on GB10 with `cudaErrorIllegalAddress` (`cuda_err = 700`, `rc = 70`); the CPU emulator terminates the process via `SIGABRT` (`surface boundary trap`).
  3. `clamp_write_control`: `cudaBoundaryModeClamp` at `layer = -1` converts `uint16_t(-1) = 65535` and clamps to `layer = 2`, writing `0x3f82e4a5` at `(1, 1, 2)` bit-exact vs GB10 (`SHA-256 dc3675386ee76392`, distinct from `baseline`).
  4. `zero_write_control`: `cudaBoundaryModeZero` at `layer = -1` drops the write bit-exact vs GB10, preserving all `18/18` seed words (`SHA-256 4898e4515ad78aed`).
- **CPU-side guard checks (emulator host buffer only; not observed on GPU):**
  - Unpadded 64 B prefix (`0x4D`) and suffix (`0xD4`) guards adjacent to the 72 B payload, with `static_assert` checks proving zero struct padding and that the raw negative-layer byte offset (`-8` B) lies inside `prefix`.
  - `corrupt_prefix_guard`: 1-bit flip in `prefix[0]` caught with `rc = 4`.
