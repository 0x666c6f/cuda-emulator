# Noncubic unequal-Y/Z cluster grid-incompatibility fixture

CPU-first standalone fixture (`cluster_launch_grid_incompatible_yz_noncubic`) and relocated installed-package consumer (`cluster_launch_grid_incompatible_yz_noncubic_installed`) verifying `cudaLaunchKernelEx` for noncubic cluster shapes with unequal Y and Z dimensions (`1x2x4` and `1x4x2`) where ONLY Y and Z fail grid divisibility (X stays valid), paired with valid noncubic neighbors.

## Coverage
- **2 noncubic unequal-Y/Z refusals:** `2x3x5 / 1x2x4` and `2x5x3 / 1x4x2` -> exact refusal diagnostic, untouched dispatch marker (`0xC0FFEE42`), `0` callbacks, untouched sentinel guards and output words.
- **2 valid noncubic neighbors:** `2x4x4 / 1x2x4` and `2x4x4 / 1x4x2` -> `rc == 0`, exact 32 block / 1024 thread callbacks, exact noncubic 3D geometry/ranks/peer DSMEM exchange, untouched guards.
- **Wrong control (`--wrong-noncubic-yz-control`):** expects `2x3x5 / 1x2x4` to succeed and must fail non-zero.
