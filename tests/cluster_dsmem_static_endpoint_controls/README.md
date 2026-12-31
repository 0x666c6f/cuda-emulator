# cluster_dsmem_static_endpoint_controls

Isolated CPU-first and relocated installed-package fixture for
local-versus-remote static `__shared__` endpoint write/read controls launched
via `cudaLaunchKernelEx` with `cudaLaunchAttributeClusterDimension` and
`dynamicSmemBytes = 0`.

## Coverage

- Frozen job 1329 noncubic multi-cluster grids:
  - `cluster=(1,2,4)` on `grid=(2,2,4)` (16 blocks, 2 clusters)
  - `cluster=(4,2,1)` on `grid=(4,4,1)` (16 blocks, 2 clusters)
  - `cluster=(1,3,2)` on `grid=(2,3,2)` (12 blocks, 2 clusters)
- Local static `__shared__` predicate check (`__cluster_map_shared_rank(p, rank) == p`,
  `__isCtaShared`, `__isClusterShared`, `__cluster_query_shared_rank == rank`) vs
  remote endpoint predicate check (`!= p`, `!__isCtaShared`, `__isClusterShared`,
  `__cluster_query_shared_rank == dst_rank`).
- Cross-rank remote static `__shared__` WRITE between endpoints `rank 0` and
  `rank size - 1` with exact 64-bit payload verification, untouched interior
  ranks (`0 < rank < size - 1`), untouched static neighbor words on all 44
  blocks, exact callback count, and guarded output buffers.
- Intentional wrong-rank negative control (`--wrong-rank-control`, non-zero exit).
