# Cluster launch-geometry rejection fixture (merged ordinary and preferred subset)

Standalone CPU fixture (`cluster_geometry_reject`, registered under `CUDA_EMULATOR_FIXTURES` with label `standalone_fixture`) verifying invalid grids, incompatible preferred shapes, accepted controls, and `mmap`-backed callback suppression (`callbacks == 0` on every rejection) using only the merged ordinary and preferred cluster launch interfaces on `main`.

## Separation from PR #239 (`__cluster_dims__`)

- **Included here (20 cases, runs independently on `main`):**
  - **Retained GB10 rejections (11 rows, status 912):**
    - 1 row from [tests/cluster_occupancy/gb10.txt](../cluster_occupancy/gb10.txt): `case portable width=2 mode=-1 threads=32 grid=3 smem=0 ... launch=912,912`.
    - All 10 status-912 rows from [tests/cluster/preferred.json](../cluster/preferred.json): `16x1x1 c=2x1x1 p=3x1x1`, `6x1x1 c=2x1x1 p=4x1x1`, `8x1x1 c=none p=4x1x1`, `8x1x1 c=0x0x0 p=4x1x1`, `8x1x1 c=4x1x1 p=2x1x1`, `8x1x1 c=2x1x1 p=4x0x1`, `4x4x2 c=2x1x1 p=2x1x2`, `4x4x1 c=1x1x1 p=1x3x1`, `4x4x1 c=1x2x1 p=1x3x1`, and `32x1x1 c=16x1x1 p=16x1x1 allowed`.
  - **Retained GB10 accepted controls (2 rows, status 0):**
    - 1 ordinary row from [tests/cluster_occupancy/gb10.txt](../cluster_occupancy/gb10.txt): `case portable width=2 mode=-1 threads=32 grid=4 smem=0 ... launch=0,0` (4 callbacks, `cluster_size=2`).
    - 1 preferred row from [tests/cluster/preferred.json](../cluster/preferred.json): `grid 12x1x1, cluster 2x1x1, preferred 4x1x1` (12 callbacks, `cluster_size=4`).
  - **CPU-only checks (7 cases):**
    - 6 rejections: empty grids (`x=0` regular, `z=0` preferred), oversized grids (`x > 2^31 - 1` regular, `z > 65535` preferred), 2D non-divisible `2x3x1` by `2x2x1`, and preferred `34x1x1` driver-580 safety cap (`> 32` blocks).
    - 1 premature-callback control proving a leaked callback before abort is caught.
- **Relocated installed replay (`cluster_geometry_reject_installed`, `EMU-CLUSTER-INSTALLED-INCOMPATIBLE-SHAPE-01`):** `installed.py` installs `cuda_emulator` into a relocated temporary prefix, builds and moves a standalone consumer of `check.cpp` out of the build tree, verifies all 20 cases (distinguishing invalid non-divisible `grid=3` with `cluster=2x1x1` and `callbacks == 0` from adjacent valid `grid=4` with `callbacks == 4`, plus all 10 preferred rejections and premature-callback control), and verifies a mutated retained `grid=3` row (`launch=912,912` -> `launch=0,0`) is rejected (`rc != 0`). Kept separate from the multi-TU qualifier request.
- **Deferred until PR #239 merges (20 fixed-qualifier cases):**
  - 4 `fixed width={0,1,3,4}` override rejections from `tests/cluster_occupancy/gb10.txt`, 13 `fixed2_*` rows (9 rejected + 4 accepted) from `gpuq` job 441 (`fixed_pref_gb10.txt`), and 3 CPU-only fixed-qualifier cases (`empty grid y=0`, `oversized grid y > 65535`, `fixed(0,1,1)`).
