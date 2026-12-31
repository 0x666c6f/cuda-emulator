# Duplicate cluster-dimension launch attribute fixture

CPU-first standalone fixture (`cluster_launch_duplicate_dim`) and relocated installed-package consumer (`cluster_launch_duplicate_dim_installed`) verifying `cudaLaunchKernelEx` with duplicate `cudaLaunchAttributeClusterDimension` attributes (same and conflicting), matching direct GB10 hardware behavior (CUDA 13.5, driver 580.196.07, `gpuq` job 1201).

## GB10 hardware semantics (last-wins)
- `single_2x1x1`: `cudaSuccess`, 4 callbacks, effective `cdim=(2,1,1)` (adjacent single-attribute control).
- `dup_same_2x1x1_2x1x1`: `cudaSuccess`, 4 callbacks, effective `cdim=(2,1,1)` (bit-identical to `single_2x1x1`).
- `dup_conflict_2_then_4`: `cudaSuccess`, 4 callbacks, effective `cdim=(4,1,1)` (last wins).
- `dup_conflict_4_then_2`: `cudaSuccess`, 4 callbacks, effective `cdim=(2,1,1)` (last wins, bit-identical to `single_2x1x1`).
- `dup_conflict_bad3_then_2`: `cudaSuccess`, 4 callbacks, effective `cdim=(2,1,1)` (last valid dim overrides earlier invalid `3x1x1`).
- `dup_conflict_2_then_bad3`: `cudaErrorInvalidClusterSize` (912), `0` callbacks, untouched guards/outputs (last invalid dim refuses).
- `--wrong-first-wins-control`: asserts first-wins `(2,1,1)` on `[2x1x1, 4x1x1]` and must fail non-zero.
