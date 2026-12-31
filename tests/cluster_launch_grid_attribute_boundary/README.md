# Multidimensional Y/Z-only cluster grid-boundary fixture

CPU-first standalone fixture (`cluster_launch_grid_attribute_boundary`) and relocated installed-package consumer (`cluster_launch_grid_attribute_boundary_installed`) verifying `cudaLaunchKernelEx` on multidimensional grids where ONLY the Y or Z axis is incompatible with a regular cluster shape, paired with adjacent valid 3D shapes.

## Coverage
- **2 Y-only incompatible refusals:** `grid 2x3x2 / cluster 2x2x2` and `grid 4x5x1 / cluster 2x2x1` -> abort diagnostic, `0` leaked callbacks, untouched guards and backing words.
- **2 Z-only incompatible refusals:** `grid 2x2x3 / cluster 2x2x2` and `grid 4x2x5 / cluster 2x2x2` -> abort diagnostic, `0` leaked callbacks, untouched guards and backing words.
- **2 adjacent valid 3D shapes:** `grid 2x4x2 / cluster 2x2x2` and `grid 2x2x4 / cluster 2x2x2` -> `rc == 0`, exact 16 block / 512 thread callbacks, exact 3D cluster geometry/ranks/DSMEM exchange, untouched sentinel guards.
- **Wrong control (`--wrong-z-boundary-control`):** expects Z-only incompatible `2x2x3 / 2x2x2` to succeed and must fail non-zero.
