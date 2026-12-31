# Swapped regular and preferred cluster-dimension attribute order fixture

CPU-first standalone fixture (`cluster_launch_regular_preferred_order`) and relocated installed-package consumer (`cluster_launch_regular_preferred_order_installed`) verifying `cudaLaunchKernelEx` with swapped order of `cudaLaunchAttributeClusterDimension` and `cudaLaunchAttributePreferredClusterDimension` (`regular-first` vs `preferred-first`) across both compatible and incompatible preferred geometries.

## Coverage
- **4 compatible swapped-order launches:** `16x1x1 / reg 2x1x1 / pref 4x1x1` and `4x4x2 / reg 1x1x2 / pref 2x2x2` in both orders, checking exact status, reported preferred geometry, ranks, peer DSMEM exchange, exact block/thread callback counts, bit-exact order parity, and untouched sentinel guards.
- **6 incompatible swapped-order refusals:** non-divisible grid (`6x1x1 / reg 2 / pref 4`), non-multiple preferred (`16x1x1 / reg 2 / pref 3`), and smaller-than-regular preferred (`8x1x1 / reg 4 / pref 2`) in both `regular-first` and `preferred-first` orders, verifying abort diagnostic, `0` leaked callbacks, and untouched guards and output slots.
- **Wrong control (`--wrong-swapped-incompatible-control`):** expects `preferred-first` on incompatible `6x1x1 / reg 2 / pref 4` to succeed and must fail non-zero.
