# `cluster_qualifier_tu_installed`

Standalone CPU-first direct and relocated installed-package acceptance fixture comparing `__cluster_dims__` qualifier metadata across 4 separate translation units against observed in-kernel dimensions, relative coordinates, ranks, and `__cluster_query_shared_rank` (`EMU-CLUSTER-QUALIFIER-INSTALLED-TU-METADATA-01`).

- **Audit note:** Existing `tests/cluster_dims/` (`tu_a/b/c/control.cpp`) only checks `__clusterDim()` and `__clusterDimIsSpecified()` on `2x1x1`, `2x2x1`, `1x2x2` without relocating the installed prefix or verifying `__clusterRelativeBlockIdx()`, `__clusterRelativeBlockRank()`, `__cluster_query_shared_rank()`, or 1-arg / 2-arg / 3D `2x2x2` `__cluster_dims__` across separate TUs.
- **4 separate translation units (`numAttrs = 0` no-attribute launcher handoff):**
  - `tu_1d.cpp`: 1-arg `__cluster_dims__(4)` (`4x1x1`, `SIZE=4`) on `8x1x1` grid.
  - `tu_2d.cpp`: 2-arg `__cluster_dims__(2, 3)` (`2x3x1`, `SIZE=6`) on `4x6x1` grid.
  - `tu_3d.cpp`: 3-arg `__cluster_dims__(2, 2, 2)` (`2x2x2`, `SIZE=8`) on `4x2x2` grid.
  - `tu_plain.cpp`: unqualified control (`1x1x1`, `specified=0`) on `4x1x1` grid.
- **Retained GB10 evidence reused:** Cross-checks `tests/cluster_geometry_fixed/gb10.txt` (`ctrl_fixed2_grid4_noattr`) and `tests/cluster/gb10.json` (`place 4x6x2 by 2x3x1`, `place 4x4x2 by 2x2x2`).
- **Negative controls:**
  - Wrong-axis controls: y-major on `2x3x1` and z-major on `2x2x2` both produce non-zero mismatches across all 4 schedules.
  - Stale-metadata control: comparing unqualified `tu_plain` output against `tu_1d`'s `4x1x1` metadata fails across all 4 schedules.
  - Metadata mutation control (`installed.py`): mutating `cluster_size=2 -> 3` in retained `fixed_gb10.txt` is rejected (`rc != 0`) by the relocated installed consumer.
- Kept separate from existing qualifier and multicast PRs.
