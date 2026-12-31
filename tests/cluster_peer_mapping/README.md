# `cluster_peer_mapping` (direct & relocated installed replay)

Standalone CPU-first direct and relocated installed-package acceptance fixture for portable 1D, 2D, and 3D thread-block cluster peer shared-memory mapping (`EMU-CLUSTER-INSTALLED-GAP-CENSUS-01`).

- **Census finding:** At `origin/main` (`bbfe8da`), accounting for outstanding signed PRs (including `#647` fence ordering installed, `#658` two-epoch barrier reuse, `#711` and `#733` packed byte isolation), `cluster_peer_mapping` was the highest-impact documented peer-mapping behavior lacking a relocated `_installed` consumer replay.
- **Covered peer-mapping semantics (8 portable 1D/2D/3D layouts, `<= 8` blocks):**
  - Layouts: `1D X` (`6x1x1 by 2x1x1`, `16x1x1 by 8x1x1`), `1D Y` (`1x6x1 by 1x3x1`), `1D Z` (`3x1x8 by 1x1x4`), `2D XY` (`4x6x2 by 2x3x1`), `2D YZ` (`3x2x2 by 1x2x2`), `2D XZ` (`4x2x4 by 2x1x2`), and `3D XYZ` (`4x4x2 by 2x2x2`).
  - Exercises `__cluster_map_shared_rank`, round-trip and multi-hop peer-to-peer remapping, `__cluster_query_shared_rank`, `__isClusterShared`, and `__isCtaShared` across both dynamic (`smem`) and static (`__shared__ static_smem`) shared memory at aligned and unaligned in-range offsets.
- **Retained GB10 evidence reused:** Cross-checks 6 layouts against `tests/cluster/gb10.json` and 2 layouts (`1x6x1 by 1x3x1`, `4x2x4 by 2x1x2`) bit-for-bit against retained `tests/cluster_peer_mapping/extra_gb10.txt` (`GB10 sm_121 runtime=13050`).
- **Negative controls:**
  - Swapped-axis controls inside `check.cpp`: `y`-major rank mapping on 2D XY (`2x3x1`) and `z`-major rank mapping on 3D XYZ (`2x2x2`) must both produce non-zero mismatches.
  - 1-bit GB10 hash mutation control inside `installed.py`: flipping 1 bit in retained `extra_gb10.txt` (`0:bae7d4a6` -> `0:bae7d4a7`) is rejected (`rc != 0`) by the relocated installed consumer.
