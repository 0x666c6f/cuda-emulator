# Mixed preferred cluster geometry and unsupported attribute rejection fixture

CPU-first standalone fixture (`cluster_launch_preferred_multiattribute_rejection`) and relocated installed-package consumer (`cluster_launch_preferred_multiattribute_rejection_installed`) verifying `cudaLaunchKernelEx` with mixed regular (`2x1x1`) + preferred (`4x1x1`) cluster geometry and an unsupported launch attribute in both orders (`preferred-before-extra` and `extra-before-preferred`).

## Coverage
- **2 valid neighbor controls (both orders):** replaces the unsupported attribute with `cudaLaunchAttributePriority`, confirming exact preferred geometry `(4,1,1)`, peer DSMEM exchange, exact 8 block / 256 thread callbacks, bit-exact order parity, and untouched sentinel guards.
- **6 unsupported-attribute refusals (both orders):** `cudaLaunchAttributeLaunchCompletionEvent`, `cudaLaunchAttributeSharedMemoryMode`, and `cudaLaunchAttributePortableClusterSizeMode` in both attribute orders, verifying exact failure diagnostic, `0` leaked callbacks, preserved backing output words, and untouched guards.
- **Wrong control (`--wrong-unsupported-control`):** expects `LaunchCompletionEvent` before preferred geometry to succeed and must fail non-zero.
