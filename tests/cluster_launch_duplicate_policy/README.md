# Duplicate cluster scheduling-policy launch attribute fixture

CPU-first standalone fixture (`cluster_launch_duplicate_policy`) and relocated installed-package consumer (`cluster_launch_duplicate_policy_installed`) verifying `cudaLaunchKernelEx` with duplicate `cudaLaunchAttributeClusterSchedulingPolicyPreference` attributes in both valid orders and with an invalid entry adjacent to a valid one, matching direct GB10 hardware behavior (CUDA 13.5, driver 580.196.07, `gpuq` job 1205).

## GB10 hardware semantics
- Single valid policies (`Default=0`, `Spread=1`, `LoadBalancing=2`) and all 6 duplicate valid pairs in both orders succeed (`cudaSuccess`, exact 4 block / 128 thread callbacks, bit-identical outputs, untouched guards).
- Any invalid policy (`RubinDsmemLocality=3` or `99`) adjacent to a valid one in **either** order (`[invalid, valid]` or `[valid, invalid]`) is refused (`cudaErrorInvalidValue` = 1 on GB10; abort diagnostic on emulator) with `0` leaked callbacks and untouched guards/output slots.
- `--wrong-invalid-before-valid-control` asserts `[3, LoadBalancing]` succeeds and must fail non-zero.
