# Mixed preferred cluster geometry and scheduling-policy order fixture

CPU-first standalone fixture (`cluster_launch_preferred_policy_order`) and relocated installed-package consumer (`cluster_launch_preferred_policy_order_installed`) verifying `cudaLaunchKernelEx` with regular cluster dimension, preferred cluster dimension, and cluster scheduling policy in both orders:
- `preferred-before-policy`: `[ClusterDim, PreferredClusterDim, Policy]`
- `policy-before-preferred`: `[Policy, PreferredClusterDim, ClusterDim]`

## Coverage
- **18 valid launches:** 3 policies (`Default=0`, `Spread=1`, `LoadBalancing=2`) x 3 3D geometries (`8x1x1 / 2x1x1 / 4x1x1`, `4x4x1 / 2x1x1 / 2x2x1`, `2x2x2 / 1x1x2 / 2x2x2`) x 2 attribute orders, checking exact status, reported preferred geometry, ranks, peer DSMEM exchange, exact block/thread callback counts, bit-exact order parity, and untouched sentinel guards.
- **4 invalid-policy refusals:** `RubinDsmemLocality=3` and `99` in both attribute orders, verifying abort diagnostic, `0` leaked callbacks, and untouched guards/output slots.
- **Wrong control (`--wrong-invalid-policy-control`):** expects `policy=3` in `policy-before-preferred` order to succeed and must fail non-zero.
