# cluster_dsmem_static_interior_load

Isolated CPU-first and relocated installed-package fixture for pure-static
`__shared__` remote LOAD from interior remote ranks
(`0 < src_rank < size - 1`, `src_rank != rank`) launched via
`cudaLaunchKernelEx` with `cudaLaunchAttributeClusterDimension` and
`dynamicSmemBytes = 0`.

## Coverage

- Frozen noncubic multi-cluster grids:
  - `cluster=(1,2,4)` on `grid=(2,2,4)` (16 blocks, 2 clusters, interior ranks `1..6`)
  - `cluster=(4,2,1)` on `grid=(4,4,1)` (16 blocks, 2 clusters, interior ranks `1..6`)
  - `cluster=(1,3,2)` on `grid=(2,3,2)` (12 blocks, 2 clusters, interior ranks `1..4`)
- Every block verifies local static `__shared__` identity and values, maps and
  loads a 64-bit `(lo, hi)` payload from a strictly interior remote rank
  `1 + ((rank + 1) % (size - 2))`, checks remote address predicates
  (`!= local`, `!__isCtaShared`, `__isClusterShared`, `__cluster_query_shared_rank == src_rank`),
  and verifies all 6 neighboring static words remain untouched.
- Intentional wrong-rank negative control (`--wrong-rank-control`, non-zero exit).
