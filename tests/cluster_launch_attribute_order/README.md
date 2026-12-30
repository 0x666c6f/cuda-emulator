# Extended cluster launch attribute-order fixture

CPU-first standalone fixture (`cluster_launch_attribute_order`) and relocated installed-package consumer (`cluster_launch_attribute_order_installed`) verifying `cudaLaunchKernelEx` with both `cudaLaunchAttributeClusterDimension` and `cudaLaunchAttributeClusterSchedulingPolicyPreference` in forward (`dim-then-policy`) and reversed (`policy-then-dim`) attribute orders.

## Coverage
- **18 valid reversed-order launches:** 3 scheduling policies (`Default`, `Spread`, `LoadBalancing`) × 3 3D geometries (`4x2x1 / 2x2x1`, `2x2x2 / 2x1x2`, `3x2x2 / 1x2x2`) × 2 attribute orders, checking:
  - `__clusterDimIsSpecified()`, `__clusterDim()`, `__clusterIdx()`, `__clusterRelativeBlockIdx()`, `__clusterRelativeBlockRank()`, `__clusterSizeInBlocks()`, `__clusterGridDimInClusters()`.
  - Peer distributed shared-memory exchange via `__cluster_map_shared_rank`, `__cluster_barrier_arrive`, and `__cluster_barrier_wait`.
  - Exact block and thread callback counts, bit-exact identity between forward and reversed attribute orders, and untouched leading/trailing sentinel guards.
- **8 refusal controls (both attribute orders):**
  - Incompatible non-divisible grid/cluster (`3x2x1` by `2x1x1`), zero cluster dimension (`0x1x1`), non-portable `9x1x1` cluster without opt-in, and unsupported `cudaClusterSchedulingPolicyRubinDsmemLocality`, each verified in a forked child for abort diagnostic, `0` leaked callbacks, and untouched guards/output slots.
- **Deliberately wrong control (`--wrong-control`):** Verifies the relocated consumer fails non-zero if an incompatible-dimension launch in `policy-then-dim` order is expected to succeed.
