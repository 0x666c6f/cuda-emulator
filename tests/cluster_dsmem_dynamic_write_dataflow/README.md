# cluster_dsmem_dynamic_write_dataflow

Isolated CPU-first and relocated installed-package fixture for cross-rank
dynamic shared-memory (DSMEM) remote-WRITE / local-READ ring dataflow launched
through `cudaLaunchKernelEx` with `cudaLaunchAttributeClusterDimension` and
`dynamicSmemBytes > 0`.

## Coverage

- Noncubic multi-cluster grids:
  - `cluster=(1,2,4)` on `grid=(2,2,4)` (16 blocks, 2 clusters)
  - `cluster=(4,2,1)` on `grid=(4,4,1)` (16 blocks, 2 clusters)
  - `cluster=(1,3,2)` on `grid=(2,3,2)` (12 blocks, 2 clusters)
- Cross-rank remote WRITE via `__cluster_map_shared_rank` into peer
  `(rank + 1) % size`'s dynamic shared memory, verified with
  `__isClusterShared` and `__cluster_query_shared_rank`, synchronized by
  `__cluster_barrier_arrive()` / `__cluster_barrier_wait()`.
- Local READ verification of the exact 64-bit `(tag_lo, tag_hi)` payload from
  `(rank + size - 1) % size` within the same cluster, untouched adjacent
  dynamic shared-memory guard words, untouched independent static `__shared__`
  local control, exact callback count, and untouched leading/trailing output
  buffer guards.
- Deliberately wrong negative control (`--wrong-dataflow-control`) checking
  that a flipped expected source rank fails non-zero.
