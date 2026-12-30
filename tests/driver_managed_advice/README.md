# Advice and prefetches for managed memory

Spark A GB10 gate 2093 captured two identical 51,330-byte traces under CUDA 13.5.79. Allocations are 64 and 128 KB. The driver and the
runtime functions answer alike.

- Read-mostly advice takes any device number. A preferred location and an accessing processor take device 0, the host, and no other device
  (INVALID_VALUE, not INVALID_DEVICE). Only cudaMemPrefetchAsync and cuMemPrefetchAsync answer INVALID_DEVICE; the batches do not.
- Advice for a NUMA node of the host succeeds for any range, also of no bytes or of null, and has no effect. An accessing processor cannot
  be a NUMA node. A prefetch to a NUMA node counts as one to the host, and its type and number are kept.
- The device and the host can both access a range. The query lists them, and fills the rest with -2.
- Device memory, page-locked and registered host memory are refused, and ranges past the end of an allocation. Pageable memory is taken, and
  nothing is kept for it.
- A query takes 4 bytes, or a multiple for the accessing processors. A list with one bad entry writes nothing, and an empty list is an error.
- Advice is kept for pages of 4 KB. Neighbours with equal advice are one piece. Updates and queries go from piece to piece, and move on by the
  length of the piece, not to its end. So a range that starts inside a piece can miss pages after that piece: with a preferred location on
  pages 6 to 11, a query of pages 8 to 13 gives that location, and one of pages 8 to 14 gives none. 400 pseudo-random steps hold this.

The base kept one value for a whole allocation, refused NUMA nodes, and took all memory.

Not here: small managed allocations share a page on a GB10, and so its advice; the emulator keeps them apart. Managed memory pools and
reserved address ranges are not measured.
