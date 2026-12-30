# All 6 permutations of the three supported cluster launch attributes

CPU-first standalone fixture (`cluster_launch_preferred_3attr_permutations`) and relocated installed-package consumer (`cluster_launch_preferred_3attr_permutations_installed`) verifying all 6 input orders (`3!`) of `(cudaLaunchAttributeClusterDimension, cudaLaunchAttributePreferredClusterDimension, cudaLaunchAttributeClusterSchedulingPolicyPreference)`.

## Coverage
- **12 valid permutation launches:** all 6 orders across 2 3D geometries (`8x1x1 / reg 2x1x1 / pref 4x1x1` and `4x4x2 / reg 1x1x2 / pref 2x2x2`), verifying exact status, reported preferred geometry, ranks, peer DSMEM exchange, exact block/thread callback counts, bit-exact parity across all 6 orders, and untouched leading/trailing sentinel guards.
- **3 incompatible final-value refusals (one per attribute role in slot 2):**
  - Final invalid `Policy` (`3`), final incompatible `Preferred` (`3x1x1`), and final incompatible `Regular` (`3x1x1`), each verified for exact refusal diagnostic, `0` leaked callbacks, and untouched guards/backing words.
- **Wrong control (`--wrong-final-value-control`):** expects `[Reg(2,1,1), Pol(2), Pref(3,1,1)]` to succeed and must fail non-zero.
