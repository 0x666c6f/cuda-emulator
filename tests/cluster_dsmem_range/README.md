# Peer shared-memory (DSMEM) address range fixture

Standalone CPU fixture on merged #213 verifying peer shared-memory address boundaries, rank round trips, and fail-closed rejections.

With `-DCUDA_EMULATOR_FIXTURES=ON`, CTest runs this executable as `cluster_dsmem_range` (`standalone_fixture` label).

## What it checks

- **First and last valid bytes:** dynamic shared memory of 1, 63, 256 and 4,096 bytes and an odd-sized static `__shared__` array (97 bytes) across 1D, 2D and 3D clusters, including peer reads, peer writes, `__isClusterShared`, `__isCtaShared`, `__cluster_query_shared_rank`, and multicast encoding parity with the retained GB10 layout (`rank * 16 MiB + 0x400 + offset` in [tests/cluster/gb10.json](../cluster/gb10.json)).
- **Multidimensional rank round trips:** single-hop (`mine -> r -> RANK`) and full-cluster transitive cycles across the retained GB10 geometries (`2x3x1`, `2x2x2`, `1x2x2`, `1x1x4`, and non-portable `3x4x1` and `5x1x2`).
- **Invalid rank rejection:** fail-closed aborts for `rank == SIZE`, `SIZE + 1`, `UINT32_MAX`, and multicast rank/mask bits at or past `SIZE`.
- **Out-of-range address rejection:** `false` from `__isClusterShared`/`__isCtaShared` and fail-closed aborts for `base - 1`, `base + cap`, `nullptr`, global/local addresses, multicast offsets before `0x400` or at `0x400 + smem`, and peer writes to the guard byte at `base + smem`.
- **Fault control:** verifies that a 1-bit flip at the last valid byte is detected.
