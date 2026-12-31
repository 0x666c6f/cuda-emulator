# Duplicate preferred cluster-dimension launch attribute fixture

CPU-first standalone fixture (`cluster_launch_duplicate_preferred`) and relocated installed-package consumer (`cluster_launch_duplicate_preferred_installed`) verifying `cudaLaunchKernelEx` with a regular cluster shape (`2x1x1`) and duplicate `cudaLaunchAttributePreferredClusterDimension` attributes in both orders, matching direct GB10 hardware behavior (CUDA 13.5, driver 580.196.07, `gpuq` job 1212).

## GB10 hardware semantics (last-wins)
- `single_pref4`: `cudaSuccess`, 8 callbacks, effective `cdim=(4,1,1)` (single-preference control).
- `dup_same_4_4`: `cudaSuccess`, 8 callbacks, effective `cdim=(4,1,1)` (bit-identical to single control).
- `dup_conflict_4_then_8`: `cudaSuccess`, 8 callbacks, effective `cdim=(8,1,1)` (last wins).
- `dup_conflict_8_then_4`: `cudaSuccess`, 8 callbacks, effective `cdim=(4,1,1)` (last wins, bit-identical to single control).
- `dup_bad3_then_4`: `cudaSuccess`, 8 callbacks, effective `cdim=(4,1,1)` (last valid preference overrides earlier non-multiple `3x1x1`).
- `dup_4_then_bad3`: `cudaErrorInvalidClusterSize` (912), `0` callbacks, untouched guards/outputs (last non-multiple preference refuses).
- `--wrong-first-wins-control`: asserts first-wins `(4,1,1)` on `[4x1x1, 8x1x1]` and must fail non-zero.
